#!/usr/bin/env python3
"""Wave 110/111 Official `10,485,760`-Token FineWeb Shard-0 & `Rep64K` CUDA Evaluator.

When to Use This Script:
- Evaluate any Wave 105–110 JAX or CUDA `.pt` checkpoint (`wave106_a2_s2`, `wave109_a2_s2`,
  `wave110_additive`, `wave110_su2_cayley`, `wave110_cuda_a2_s2`, `L_cuda_6l512_800m`, etc.)
  on Official `10,485,760` (`10 * 2^20`) FineWeb Shard-0 tokens and stratified `Rep64K`
  natively on CUDA (`RTX 5060 Ti`, `H100`, `G4`, `A100`), reporting exact `A2+S2` CE, PPL,
  Top-1 accuracy, `int8_reload_max_delta`, and parameter counts.

Why It Was Built & Provenance (`Wave 111` / `EXPERIMENT_PLAN_131.md` / Rule 6):
- Reuses `load_quantum_checkpoint_for_cuda` from `scripts/diagnose_wave110_loss_surface.py`
  with hoisted `prepare_step_weights`, zero-data-peek `_TrainingShardReadSpy`, and bounded-VRAM
  `256`-token Top-1 scoring to match `eval_wave109_jax_tpu.py` without touching frozen models.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
    _load_source_slice,
    _open_token_source,
)
from qdlblocks.benchmarks.shard0_representative_slice_calibrator import (  # noqa: E402
    SHARD0_OFFICIAL_BLOCK_LEN_2048,
    load_representative_shard0_64k_eval_pack,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.layers.wave110_cuda_primitives import (  # noqa: E402
    W110_CUDA_HOMODYNE_NEG_CUTOFF,
    W110_CUDA_HOMODYNE_RAMP_EPS,
    W110_CUDA_HOMODYNE_UP_SWITCH,
    W110_CUDA_NORM_EPS,
    W110_CUDA_SINGLE_FOCK_SCALE,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import (  # noqa: E402
    Wave110CudaQuantumGPT,
    measure_wave110_cuda_int8_reload_delta,
)
from scripts.diagnose_wave110_loss_surface import (  # noqa: E402
    LoaderSpec,
    load_quantum_checkpoint_for_cuda,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_131.md Constants & Calibration Ledger
# ==============================================================================
W110_CUDA_EVAL_DEFAULT_BATCH_SIZE: int = 4
W110_CUDA_EVAL_DEFAULT_SEQ_LEN: int = 2048
W110_CUDA_EVAL_TOP1_CHUNK: int = 256
W110_CUDA_EVAL_INT8_SEQ_LEN: int = 512
W110_CUDA_EVAL_PPL_CAP: float = 20.0


@dataclass(frozen=True)
class CudaEvalConfig:
    """Configuration for Wave 110/111 CUDA `Rep64K` and Official `10.49M` validation (`<= 8` fields)."""

    val_path: Path = DEFAULT_FINEWEB_VAL_PATH
    max_eval_tokens: int = DEFAULT_SHARD0_VAL_TOKENS
    batch_size: int = W110_CUDA_EVAL_DEFAULT_BATCH_SIZE
    seq_len: int = W110_CUDA_EVAL_DEFAULT_SEQ_LEN
    rep64k_only: bool = False
    skip_int8_check: bool = False


def compute_wave110_param_counts(model: Wave110CudaQuantumGPT) -> dict[str, int]:
    """Compute exact parameter counts across total, active non-phase, trunk, read-in, VE, and readout."""
    total = 0
    phase_tbl = 0
    trunk = 0
    readin = 0
    ve = 0
    readout = 0
    mtp = 0
    for name, p in model.named_parameters():
        n = int(p.numel())
        total += n
        if "phase_fp32" in name:
            phase_tbl += n
        if name.startswith("read_in."):
            readin += n
        elif name.startswith("ve_banks."):
            ve += n
        elif name.startswith("readout."):
            readout += n
        elif name.startswith("mtp_unitary."):
            mtp += n
        else:
            trunk += n
    return {
        "total_params": total,
        "active_non_phase_params": total - phase_tbl,
        "phase_table_params": phase_tbl,
        "trunk_params": trunk,
        "readin_params": readin,
        "ve_params": ve,
        "readout_params": readout,
        "mtp_params": mtp,
    }


@torch.no_grad()
def _compute_a2s2_top1_hits_chunked(
    model: Wave110CudaQuantumGPT,
    xc_norm: Tensor,
    ctrl_pair: tuple[Tensor, Tensor],
    targets: Tensor,
    ro_h: dict[str, Tensor],
) -> int:
    """Compute exact `A2+S2` Top-1 hits in bounded `256`-token chunks (`5` args <= 8)."""
    rc = model.cfg.readout_cfg
    v_valid, v_head = int(rc.vocab_size), int(rc.head_vocab)
    xc_flat = xc_norm.reshape(-1, int(rc.d_model_ri))
    y_flat = targets.reshape(-1).to(torch.long)
    s_flat, d_flat = ctrl_pair
    w_root_eff, w_root_pos = ro_h["w_root_eff"], ro_h["w_root_pos"]
    w_fine_eff, w_fine_pos = ro_h["w_fine_eff"], ro_h["w_fine_pos"]
    p_tail = ro_h["p_tail"]
    gam_r, gam_f = ro_h["gamma_coinc"], ro_h["gamma_fine"]
    bf_rat = ro_h["beta_fine_ratio"]
    lo_bias_fine = model.readout.lo_bias_fine.float()
    aux_cl, aux_sl = model.readout.aux_tok_cluster, model.readout.aux_tok_slot

    n_tok = int(xc_flat.size(0))
    hits = 0
    for c0 in range(0, n_tok, W110_CUDA_EVAL_TOP1_CHUNK):
        c1 = min(n_tok, c0 + W110_CUDA_EVAL_TOP1_CHUNK)
        xc_c = xc_flat[c0:c1]
        s_c, d_c = s_flat[c0:c1], d_flat[c0:c1]
        y_c = y_flat[c0:c1]
        valid_c = (y_c >= 0) & (y_c < v_valid)
        y_safe = torch.where(valid_c, y_c, y_c.new_zeros(()))
        y_cl_true = aux_cl[y_safe].to(torch.long)
        y_sl_true = aux_sl[y_safe].to(torch.long)
        y_is_tail = valid_c & (y_c >= v_head)
        y_root = torch.where(y_is_tail, v_head + y_cl_true, y_safe)

        r_raw = torch.matmul(xc_c, w_root_eff.transpose(-1, -2)).float()
        r_eff = r_raw + gam_r * (r_raw * r_raw * r_raw)
        u = 1.0 + W110_CUDA_SINGLE_FOCK_SCALE * (s_c.unsqueeze(-1) * r_eff - d_c.unsqueeze(-1))
        up = torch.where(
            u >= W110_CUDA_HOMODYNE_NEG_CUTOFF,
            0.5 * (u + torch.sqrt(u * u + W110_CUDA_HOMODYNE_RAMP_EPS)),
            u.new_zeros(()),
        )
        up_s = torch.minimum(up, up.new_full((), W110_CUDA_HOMODYNE_UP_SWITCH))
        u2 = up_s * up_s
        u4 = u2 * u2
        intens_r = w_root_pos.unsqueeze(0) * (u4 * u4)
        pred_root = torch.argmax(intens_r, dim=-1)

        head_hit = valid_c & (pred_root < v_head) & (pred_root == y_root)
        tail_cl_hit = valid_c & (pred_root >= v_head) & y_is_tail & ((pred_root - v_head) == y_cl_true)
        hits += int(head_hit.sum().item())

        tail_idx = torch.nonzero(tail_cl_hit, as_tuple=False).squeeze(-1)
        if tail_idx.numel() > 0:
            z_proj = torch.matmul(xc_c[tail_idx], p_tail).float()
            z_fine = (z_proj * torch.rsqrt((z_proj * z_proj).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(xc_c.dtype)
            pred_cl = pred_root[tail_idx] - v_head
            w_f_sel = w_fine_eff[pred_cl]
            wp_f_sel = w_fine_pos[pred_cl]
            s_fine = s_c[tail_idx] * bf_rat
            d_fine = d_c[tail_idx] + lo_bias_fine
            rf_raw = torch.bmm(w_f_sel.to(z_fine.dtype), z_fine.unsqueeze(-1)).squeeze(-1).float()
            rf_eff = rf_raw + gam_f * (rf_raw * rf_raw * rf_raw)
            uf = 1.0 + W110_CUDA_SINGLE_FOCK_SCALE * (s_fine.unsqueeze(-1) * rf_eff - d_fine.unsqueeze(-1))
            upf = torch.where(
                uf >= W110_CUDA_HOMODYNE_NEG_CUTOFF,
                0.5 * (uf + torch.sqrt(uf * uf + W110_CUDA_HOMODYNE_RAMP_EPS)),
                uf.new_zeros(()),
            )
            upf_s = torch.minimum(upf, upf.new_full((), W110_CUDA_HOMODYNE_UP_SWITCH))
            uf2 = upf_s * upf_s
            uf4 = uf2 * uf2
            intens_f = wp_f_sel * (uf4 * uf4)
            pred_slot = torch.argmax(intens_f, dim=-1)
            hits += int((pred_slot == y_sl_true[tail_idx]).sum().item())
    return hits


@torch.no_grad()
def _eval_batch_ce_and_top1(
    model: Wave110CudaQuantumGPT,
    xb: Tensor,
    yb: Tensor,
    precomputed_ro: dict[str, Tensor],
) -> tuple[float, int, int]:
    """Evaluate one `(B, T)` batch with hoisted readout weights, returning `(nll_sum, top1_hits, n_valid)`."""
    h_ri, _ = model.forward_features(xb, eval_mode=True)
    hf = h_ri.float()
    xc_norm = (hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(h_ri.dtype)
    loss_ar, ro_h, ctrl_pair = model.readout.forward_loss(
        xc_norm, yb, eval_mode=True, precomputed_ro=precomputed_ro
    )
    v_valid = int(model.cfg.readout_cfg.vocab_size)
    n_valid = int(((yb >= 0) & (yb < v_valid)).sum().item())
    nll_sum = float(loss_ar.item()) * float(max(1, n_valid))
    hits = _compute_a2s2_top1_hits_chunked(model, xc_norm, ctrl_pair, yb, ro_h)
    return nll_sum, hits, n_valid


@torch.no_grad()
def evaluate_rep64k_cuda(
    model: Wave110CudaQuantumGPT,
    precomputed_ro: dict[str, Tensor],
    seq_len: int,
    batch_size: int,
) -> dict[str, float]:
    """Evaluate exact stratified `Rep64K` (`65,536`-token) CE, PPL, and Top-1 accuracy."""
    dev = next(model.parameters()).device
    eff_seq = int(seq_len) if (SHARD0_OFFICIAL_BLOCK_LEN_2048 % int(seq_len) == 0) else 1024
    x_all, y_all = load_representative_shard0_64k_eval_pack(seq_len=eff_seq)
    v_eff = int(model.cfg.readout_cfg.vocab_size)
    n_seqs = int(x_all.size(0))
    b_step = max(1, int(batch_size))

    t0 = time.perf_counter()
    tot_nll, tot_hits, tot_tok = 0.0, 0, 0
    for b0 in range(0, n_seqs, b_step):
        b1 = min(n_seqs, b0 + b_step)
        xb = x_all[b0:b1].to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
        yb = y_all[b0:b1].to(device=dev, dtype=torch.long).clamp(0, max(0, v_eff - 1))
        nll_c, hits_c, tok_c = _eval_batch_ce_and_top1(model, xb, yb, precomputed_ro)
        tot_nll += nll_c
        tot_hits += hits_c
        tot_tok += tok_c
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_s = max(1.0e-6, time.perf_counter() - t0)
    ce = tot_nll / float(max(1, tot_tok))
    return {
        "ce": round(ce, 6),
        "ppl": round(math.exp(min(W110_CUDA_EVAL_PPL_CAP, ce)), 4),
        "top1": round(100.0 * float(tot_hits) / float(max(1, tot_tok)), 4),
        "tokens": int(tot_tok),
        "wall_s": round(wall_s, 3),
        "tok_per_s": round(float(tot_tok) / wall_s, 1),
    }


@torch.no_grad()
def evaluate_official_10m_cuda(
    model: Wave110CudaQuantumGPT,
    precomputed_ro: dict[str, Tensor],
    eval_cfg: CudaEvalConfig,
) -> dict[str, float]:
    """Evaluate Official `10,485,760`-token (`fineweb_val_000000.bin`) CE, PPL, and Top-1 on CUDA."""
    dev = next(model.parameters()).device
    v_eff = int(model.cfg.readout_cfg.vocab_size)
    opened = _open_token_source(eval_cfg.val_path)
    n_avail = (int(opened.size) if isinstance(opened, np.ndarray) else int(opened.numel())) - 1
    t_fixed = min(max(1, int(eval_cfg.seq_len)), n_avail)
    b_max = max(1, int(eval_cfg.batch_size))
    tokens_per_batch = b_max * t_fixed
    n_target = min(int(eval_cfg.max_eval_tokens), (n_avail // t_fixed) * t_fixed)
    if n_target < t_fixed:
        n_target = min(n_avail, int(eval_cfg.max_eval_tokens))

    t0 = time.perf_counter()
    tot_nll, tot_hits, tot_tok = 0.0, 0, 0
    for offset in range(0, n_target, tokens_per_batch):
        take = min(tokens_per_batch, n_target - offset)
        b_cur, t_cur = (max(1, take // t_fixed), t_fixed) if take >= t_fixed else (1, take)
        span = b_cur * t_cur
        if span < 1:
            break
        seq = _load_source_slice(opened, offset, offset + span + 1, v_eff, dev)
        xb = seq[:-1].view(b_cur, t_cur).contiguous()
        yb = seq[1:].view(b_cur, t_cur).contiguous()
        nll_c, hits_c, tok_c = _eval_batch_ce_and_top1(model, xb, yb, precomputed_ro)
        tot_nll += nll_c
        tot_hits += hits_c
        tot_tok += tok_c
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_s = max(1.0e-6, time.perf_counter() - t0)
    ce = tot_nll / float(max(1, tot_tok))
    return {
        "ce": round(ce, 6),
        "ppl": round(math.exp(min(W110_CUDA_EVAL_PPL_CAP, ce)), 4),
        "top1": round(100.0 * float(tot_hits) / float(max(1, tot_tok)), 4),
        "tokens": int(tot_tok),
        "wall_s": round(wall_s, 3),
        "tok_per_s": round(float(tot_tok) / wall_s, 1),
    }


def evaluate_single_checkpoint(
    ckpt_path: Path,
    loader_cfg: LoaderSpec,
    eval_cfg: CudaEvalConfig,
) -> dict[str, Any]:
    """Load one `.pt` checkpoint onto CUDA/CPU and run `Rep64K`, Official `10.49M`, & `INT8_DELTA`."""
    model, meta = load_quantum_checkpoint_for_cuda(ckpt_path, loader_cfg)
    model.eval()
    dev = next(model.parameters()).device
    work_dt = model.readout.w_root.dtype
    precomputed_ro = model.readout.prepare_step_weights(work_dt, use_ste=False)
    param_counts = compute_wave110_param_counts(model)

    rep_res = evaluate_rep64k_cuda(model, precomputed_ro, eval_cfg.seq_len, eval_cfg.batch_size)
    off_res: dict[str, float] | None = None
    if not bool(eval_cfg.rep64k_only):
        off_res = evaluate_official_10m_cuda(model, precomputed_ro, eval_cfg)

    int8_delta: float | None = None
    if not bool(eval_cfg.skip_int8_check):
        v_eff = max(1, int(model.cfg.readout_cfg.vocab_size))
        eff_seq = min(int(eval_cfg.seq_len), W110_CUDA_EVAL_INT8_SEQ_LEN)
        x_p, y_p = load_representative_shard0_64k_eval_pack(
            seq_len=(eff_seq if SHARD0_OFFICIAL_BLOCK_LEN_2048 % eff_seq == 0 else 512)
        )
        int8_out = measure_wave110_cuda_int8_reload_delta(
            model,
            x_p[:1].to(dev).clamp(0, v_eff - 1),
            y_p[:1].to(dev).clamp(0, v_eff - 1),
        )
        int8_delta = float(int8_out["int8_reload_max_delta"])

    vram_gb = (float(torch.cuda.max_memory_allocated(dev)) / 1.0e9) if dev.type == "cuda" else 0.0
    out: dict[str, Any] = {
        "meta": meta,
        "param_counts": param_counts,
        "rep64k_ce": rep_res["ce"],
        "rep64k_ppl": rep_res["ppl"],
        "rep64k_top1": rep_res["top1"],
        "rep64k_tokens": rep_res["tokens"],
        "rep64k_wall_s": rep_res["wall_s"],
        "rep64k_tok_per_s": rep_res["tok_per_s"],
        "official_10m_ce": off_res["ce"] if off_res is not None else None,
        "official_10m_ppl": off_res["ppl"] if off_res is not None else None,
        "official_10m_top1": off_res["top1"] if off_res is not None else None,
        "official_10m_tokens": off_res["tokens"] if off_res is not None else None,
        "official_10m_wall_s": off_res["wall_s"] if off_res is not None else None,
        "official_10m_tok_per_s": off_res["tok_per_s"] if off_res is not None else None,
        "int8_reload_max_delta": int8_delta,
        "peak_vram_gb": round(vram_gb, 3),
    }
    return out


def _print_eval_row(res: dict[str, Any]) -> None:
    m = res["meta"]
    pc = res["param_counts"]
    off_str = (
        f"Off10M={res['official_10m_ce']:.6f} (PPL={res['official_10m_ppl']:.2f}, Top1={res['official_10m_top1']:.2f}%, {res['official_10m_tok_per_s']:.0f} tok/s)"
        if res["official_10m_ce"] is not None
        else "Off10M=SKIPPED"
    )
    int8_s = f"{res['int8_reload_max_delta']:.2e}" if res["int8_reload_max_delta"] is not None else "SKIPPED"
    print(
        f"[W110 CUDA Eval] {Path(m['ckpt_path']).name} | {m['num_layers']}Lx{m['d_c']} "
        f"N_act={pc['active_non_phase_params']/1e6:.2f}M | skip={m['skip_mode']} W={m['window_size']}:{m['window_pattern']} | "
        f"Rep64K={res['rep64k_ce']:.6f} (PPL={res['rep64k_ppl']:.2f}, Top1={res['rep64k_top1']:.2f}%) | "
        f"{off_str} | INT8_DELTA={int8_s} | VRAM={res['peak_vram_gb']:.2f}GB",
        flush=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Wave 110/111 Official `10.49M` + `Rep64K` CUDA evaluation."""
    p = argparse.ArgumentParser(description="Wave 110/111 Official 10.49M + Rep64K CUDA Evaluator")
    p.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch-size", type=int, default=W110_CUDA_EVAL_DEFAULT_BATCH_SIZE)
    p.add_argument("--seq-len", type=int, default=W110_CUDA_EVAL_DEFAULT_SEQ_LEN)
    p.add_argument("--val-path", type=Path, default=DEFAULT_FINEWEB_VAL_PATH)
    p.add_argument("--max-eval-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    p.add_argument("--rep64k-only", action="store_true")
    p.add_argument("--skip-int8-check", action="store_true")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--no-triton", action="store_true")
    p.add_argument("--final-w109-override", action="store_true")
    p.add_argument("--no-final-w109-override", action="store_true")
    p.add_argument("--window-size", type=int, default=None)
    p.add_argument("--window-pattern", type=str, default=None)
    p.add_argument("--json-out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Evaluate checkpoints on `Rep64K` and Official `10,485,760` FineWeb Shard-0 tokens on CUDA."""
    args = parse_args(argv)
    use_cuda = str(args.device).startswith("cuda") and torch.cuda.is_available()
    fin_ov: bool | None = None
    if bool(args.final_w109_override):
        fin_ov = True
    elif bool(args.no_final_w109_override):
        fin_ov = False

    loader_cfg = LoaderSpec(
        device=str(args.device),
        bfloat16_weights=use_cuda and (not bool(args.fp32)),
        use_triton_attn=not bool(args.no_triton),
        grad_checkpoint_blocks=False,
        final_w109_override=fin_ov,
        window_size_override=args.window_size,
        window_pattern_override=args.window_pattern,
    )
    eval_cfg = CudaEvalConfig(
        val_path=Path(args.val_path),
        max_eval_tokens=int(args.max_eval_tokens),
        batch_size=int(args.batch_size),
        seq_len=int(args.seq_len),
        rep64k_only=bool(args.rep64k_only),
        skip_int8_check=bool(args.skip_int8_check),
    )

    with _TrainingShardReadSpy() as spy:
        results: list[dict[str, Any]] = []
        for ckpt in args.checkpoints:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            res = evaluate_single_checkpoint(ckpt, loader_cfg, eval_cfg)
            _print_eval_row(res)
            results.append(res)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if spy.violations:
            raise RuntimeError(f"Training-shard read violations detected: {spy.violations}")

    payload = {
        "eval_config": {**asdict(eval_cfg), "val_path": str(eval_cfg.val_path)},
        "checkpoints": results,
        "training_shard_read_violations": spy.violations,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved CUDA evaluation report -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
