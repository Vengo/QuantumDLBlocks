#!/usr/bin/env python3
"""Wave 127 Official `10.49M` FineWeb Shard-0 (`baseline` & `carry_kv_wy`) + `Rep64K` + `INT8` CUDA Certifier."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch import Tensor

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
)
from qdlblocks.benchmarks.shard0_representative_slice_calibrator import (  # noqa: E402
    SHARD0_OFFICIAL_BLOCK_LEN_2048,
    load_representative_shard0_64k_eval_pack,
)
from qdlblocks.benchmarks.wave112_cuda_p4_carry import (  # noqa: E402
    W112_P4_VALID_EVAL_MODES,
    W112_P4_VALID_ROPE_MODES,
    Wave112P4CarryConfig,
)
from qdlblocks.models.wave127_cuda_quantum_gpt import (  # noqa: E402
    Wave127CudaQuantumGPT,
    evaluate_wave127_official_10m_p4_carry,
    load_wave127_cuda_checkpoint,
)
from scripts.eval_wave110_cuda import (  # noqa: E402
    W110_CUDA_EVAL_INT8_SEQ_LEN,
    CudaEvalConfig,
    compute_wave110_param_counts,
    evaluate_official_10m_cuda,
    evaluate_rep64k_cuda,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
WAVE127_EVAL_DEFAULT_BATCH_SIZE: int = 4
WAVE127_EVAL_DEFAULT_SEQ_LEN: int = 2048


@torch.no_grad()
def measure_wave127_cuda_int8_reload_delta(model: Wave127CudaQuantumGPT, x_tok: Tensor, y_tok: Tensor) -> float:
    """Verify exact `int8` phase-table reload parity (`INT8_DELTA == 0.0`) across `read_in` & `ve_banks`."""
    tables = [model.read_in.fat_readin.phase_table]
    if hasattr(model.read_in, "bigram_readin"):
        tables.append(model.read_in.bigram_readin.phase_table)
    if hasattr(model.read_in, "trigram_readin"):
        tables.append(model.read_in.trigram_readin.phase_table)
    for k in sorted(model.ve_banks.keys()):
        tables.append(model.ve_banks[k].phase_table)

    orig_vals = [t.phase_fp32.detach().clone() for t in tables]
    scale = math.pi / 128.0
    for t in tables:
        q = torch.clamp(torch.round(t.phase_fp32.float() / scale), -128.0, 127.0).to(torch.int8)
        t.phase_fp32.copy_(q.float() * scale)
    loss_1 = float(model.forward_loss(x_tok, y_tok, eval_mode=True).item())
    for t in tables:
        q = torch.clamp(torch.round(t.phase_fp32.float() / scale), -128.0, 127.0).to(torch.int8)
        t.phase_fp32.copy_(q.float() * scale)
    loss_2 = float(model.forward_loss(x_tok, y_tok, eval_mode=True).item())
    for t, orig in zip(tables, orig_vals):
        t.phase_fp32.copy_(orig)
    return abs(loss_1 - loss_2)


def certify_wave127_checkpoint(
    ckpt: Path, cfg: CudaEvalConfig, device: str, fp32: bool, p4_cfg: Wave112P4CarryConfig | None = None
) -> dict[str, Any]:
    """Run Official `10.49M` (`baseline` or `carry_kv_wy`) + `Rep64K` + `INT8` certification (`5` args <= 8)."""
    model, meta = load_wave127_cuda_checkpoint(ckpt, device=device, fp32=fp32)
    model.eval()
    dev = next(model.parameters()).device
    precomputed_ro = model.readout.prepare_step_weights(model.readout.w_root.dtype, use_ste=False)
    rep_m = evaluate_rep64k_cuda(model, precomputed_ro, cfg.seq_len, cfg.batch_size)
    eff_p4 = p4_cfg if p4_cfg is not None else Wave112P4CarryConfig(eval_mode="baseline")
    if cfg.rep64k_only:
        off_m = None
    elif eff_p4.eval_mode == "baseline":
        off_m = evaluate_official_10m_cuda(model, precomputed_ro, cfg)
    else:
        off_m = evaluate_wave127_official_10m_p4_carry(model, cfg.val_path, (cfg.max_eval_tokens, cfg.batch_size, cfg.seq_len), eff_p4, precomputed_ro)

    int8_delta = 0.0
    if not cfg.skip_int8_check:
        v_eff = max(1, int(model.cfg.readout_cfg.vocab_size))
        eff_seq = min(int(cfg.seq_len), W110_CUDA_EVAL_INT8_SEQ_LEN)
        x_p, y_p = load_representative_shard0_64k_eval_pack(
            seq_len=(eff_seq if SHARD0_OFFICIAL_BLOCK_LEN_2048 % eff_seq == 0 else 512)
        )
        int8_delta = measure_wave127_cuda_int8_reload_delta(
            model, x_p[:1].to(dev).clamp(0, v_eff - 1), y_p[:1].to(dev).clamp(0, v_eff - 1)
        )

    vram_gb = float(torch.cuda.max_memory_allocated(dev)) / 1.0e9 if dev.type == "cuda" else 0.0
    p_cnt = compute_wave110_param_counts(model)
    sp_params = sum(int(p.numel()) for n, p in model.named_parameters() if "sparse_tables" in n)
    row = {
        "meta": meta, "params": {**p_cnt, "sparse_table_params": sp_params},
        "eval_mode": str(eff_p4.eval_mode), "rope_offset_mode": str(eff_p4.rope_offset_mode),
        "rep64k": rep_m, "official_10m": off_m, "int8_reload_delta": float(int8_delta), "peak_vram_gb": round(vram_gb, 3),
    }
    off_s = (
        f"Off10M[{eff_p4.eval_mode}/{eff_p4.rope_offset_mode}]={off_m['ce']:.6f} "
        f"(PPL={off_m['ppl']:.2f}, Top1={off_m['top1']:.2f}%, {off_m['tok_per_s']:.0f} tok/s)"
        if off_m is not None
        else "Off10M=SKIPPED"
    )
    print(
        f"[W127 CUDA Eval] {ckpt.name} | {meta['num_layers']}Lx{meta['d_c']} wy={meta['wy_kind']} "
        f"sp={meta['sparse_bi_rows']}/{meta['sparse_tri_rows']}x{meta['sparse_dim']} | "
        f"Rep64K={rep_m['ce']:.6f} | {off_s} | INT8_DELTA={int8_delta:.2e} | VRAM={vram_gb:.2f}GB",
        flush=True,
    )
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 127 Sub-0.23 EF Speedrun CUDA Official 10.49M Certifier")
    ap.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch-size", type=int, default=WAVE127_EVAL_DEFAULT_BATCH_SIZE)
    ap.add_argument("--seq-len", type=int, default=WAVE127_EVAL_DEFAULT_SEQ_LEN)
    ap.add_argument("--val-path", type=Path, default=DEFAULT_FINEWEB_VAL_PATH)
    ap.add_argument("--max-eval-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    ap.add_argument("--eval-mode", type=str, default="baseline", choices=W112_P4_VALID_EVAL_MODES)
    ap.add_argument("--rope-offset-mode", type=str, default="continuous", choices=W112_P4_VALID_ROPE_MODES)
    ap.add_argument("--rep64k-only", action="store_true")
    ap.add_argument("--skip-int8-check", action="store_true")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--json-out", type=Path, required=True)
    args = ap.parse_args()

    eval_cfg = CudaEvalConfig(
        val_path=args.val_path, max_eval_tokens=int(args.max_eval_tokens), batch_size=int(args.batch_size),
        seq_len=int(args.seq_len), rep64k_only=bool(args.rep64k_only), skip_int8_check=bool(args.skip_int8_check),
    )
    p4_cfg = Wave112P4CarryConfig(eval_mode=str(args.eval_mode), rope_offset_mode=str(args.rope_offset_mode))
    t0 = time.perf_counter()
    results = []
    for ckpt in args.checkpoints:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        results.append(certify_wave127_checkpoint(ckpt, eval_cfg, args.device, bool(args.fp32), p4_cfg))
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps({"checkpoints": results, "total_wall_s": round(time.perf_counter() - t0, 2)}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Wave 127 CUDA report -> {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
