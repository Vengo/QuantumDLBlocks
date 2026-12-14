"""5-Bucket Target-Rank CE Calibration, Grad-Norm Balance, & GPU Power-Cap Telemetry for Option 2.6.

When to Use This Building Block:
- Use `evaluate_option26_calibration_rep64k` or `evaluate_option26_calibration_shard0` to compute
  exact 5-bucket Target-Rank CE decompositions (`Rank 1`, `Ranks 2-5`, `Ranks 6-50`, `Ranks 51-1000`,
  `Ranks > 1000`) across all `V = 50,257` tokens for both flat readouts (`2b_r1_homodyne`,
  `2b_r1_homodyne_plus`, `1a`, `1b`, `2a`, `0a`, `0b`) and hierarchical `A2+S2` readouts
  (`3c_a2s2_r1_tied`, `3a`, `3b`).
- Use `compute_grad_norm_balance(model)` right before `opt.step()` to log
  `GradNorm(Embed+Readout) / GradNorm(Backbone)` balance ratios.
- Use `query_gpu_power_limit_w(device)` to record the exact RTX 3090 power cap (`250W` or `350W`)
  in every run summary.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ..kernels.option26_readout_triton import OP26_RO_EPS_BORN, OP26_RO_EPS_RAMP, OP26_RO_IGNORE_INDEX
from ..kernels.option26_s2_flat_triton import (
    OP26_S2F_FLOOR,
    OP26_S2F_FOCK_SCALE,
    OP26_S2F_IGNORE_INDEX,
    OP26_S2F_NEG_CUTOFF,
    OP26_S2F_RAMP_EPS,
    OP26_S2F_SAFE_DIV,
    OP26_S2F_UP_SWITCH,
)
from ..layers.option25_purified_highway import alg_ramp
from ..layers.option26_a2s2_readout import Option26A2S2Readout, _s2_eval_probs_fp32
from ..layers.option26_fast_readouts import (
    Option26FastBachHermitianReadout,
    Option26R1TiedHomodyneBornReadout,
)
from ..layers.option26_homodyne_plus import Option26R1HomodynePlusReadout
from ..layers.wave110_cuda_primitives import W110_CUDA_SAFE_DIV_FLOOR

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
CALIB_BUCKET_SPECS: tuple[tuple[str, int, int], ...] = (
    ("rank_1", 1, 1),
    ("ranks_2_5", 2, 5),
    ("ranks_6_50", 6, 50),
    ("ranks_51_1000", 51, 1000),
    ("ranks_gt_1000", 1001, 10_000_000),
)
CALIB_RANK_CAP: int = 1001
CALIB_A2_CHUNK_TOKS: int = 512
CALIB_FLAT_SLICE_TOKS: int = 2048
CALIB_GRAD_RATIO_ALERT: float = 10.0
CALIB_NVIDIA_SMI_PATHS: tuple[str, ...] = ("/usr/lib/wsl/lib/nvidia-smi", "nvidia-smi")


def query_gpu_power_limit_w(device: torch.device | str | int = 0) -> float | None:
    """Query exact NVIDIA GPU `power.limit` (Watts) for `device` (`250.0` or `350.0` on RTX 3090)."""
    dev_idx = 0
    if isinstance(device, int):
        dev_idx = int(device)
    elif isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        dev_idx = int(device.index) if device.index is not None else int(torch.cuda.current_device())
    elif isinstance(device, str):
        if "cuda" not in device:
            return None
        dev_idx = int(device.split(":")[1]) if ":" in device else int(torch.cuda.current_device())

    smi_bin = next((p for p in CALIB_NVIDIA_SMI_PATHS if Path(p).exists() or shutil.which(p)), None)
    if smi_bin is None:
        return None
    try:
        out = subprocess.check_output(
            [smi_bin, f"--id={dev_idx}", "--query-gpu=power.limit", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5.0,
        ).strip()
        return round(float(out.splitlines()[0].strip()), 2)
    except Exception:
        return None


@torch.no_grad()
def compute_grad_norm_balance(model: torch.nn.Module) -> dict[str, float | bool]:
    """Compute 3-group grad norms (`Embed+Readout`, `Backbone`, `Ngram`), ratios, and `>10.0` alert."""
    bb_grads: list[Tensor] = []
    er_grads: list[Tensor] = []
    ng_grads: list[Tensor] = []
    for name, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        if "ngram" in name.lower():
            ng_grads.append(p.grad)
        elif name.startswith("embed.") or name.startswith("readout."):
            er_grads.append(p.grad)
        else:
            bb_grads.append(p.grad)
    all_grads = bb_grads + er_grads + ng_grads
    if not all_grads:
        return {
            "grad_norm_embed_readout": 0.0,
            "grad_norm_backbone": 0.0,
            "grad_norm_ngram": 0.0,
            "grad_norm_ratio_er_over_bb": 0.0,
            "grad_norm_ratio_ng_over_bb": 0.0,
            "grad_norm_ratio_alert": False,
        }
    on_cuda = all(g.is_cuda for g in all_grads)
    if on_cuda:
        vals = torch._foreach_norm([g.detach().float() for g in all_grads])
        raw_list = torch.stack(vals).tolist() if len({v.device for v in vals}) == 1 else [float(v.item()) for v in vals]
        sq_list = [v * v for v in raw_list]
    else:
        vals = [g.detach().float().square().sum() for g in all_grads]
        sq_list = torch.stack(vals).tolist() if len({v.device for v in vals}) == 1 else [float(v.item()) for v in vals]
    if not all(math.isfinite(x) for x in sq_list):
        return {
            "grad_norm_embed_readout": float("nan"),
            "grad_norm_backbone": float("nan"),
            "grad_norm_ngram": float("nan"),
            "grad_norm_ratio_er_over_bb": float("nan"),
            "grad_norm_ratio_ng_over_bb": float("nan"),
            "grad_norm_ratio_alert": True,
        }
    n_bb, n_er = len(bb_grads), len(er_grads)
    bb_norm = math.sqrt(sum(sq_list[:n_bb]))
    er_norm = math.sqrt(sum(sq_list[n_bb : n_bb + n_er]))
    ng_norm = math.sqrt(sum(sq_list[n_bb + n_er :]))
    ratio_er_bb = er_norm / max(1.0e-12, bb_norm)
    ratio_ng_bb = ng_norm / max(1.0e-12, bb_norm)
    return {
        "grad_norm_embed_readout": er_norm,
        "grad_norm_backbone": bb_norm,
        "grad_norm_ngram": ng_norm,
        "grad_norm_ratio_er_over_bb": ratio_er_bb,
        "grad_norm_ratio_ng_over_bb": ratio_ng_bb,
        "grad_norm_ratio_alert": bool(
            ratio_er_bb > CALIB_GRAD_RATIO_ALERT or ratio_ng_bb > CALIB_GRAD_RATIO_ALERT
        ),
    }


class _FiveBucketAccumulator:
    """Streaming exact 5-bucket Target-Rank CE accumulator across arbitrarily many batches."""

    def __init__(self) -> None:
        self.counts: list[int] = [0] * len(CALIB_BUCKET_SPECS)
        self.nll_sums: list[float] = [0.0] * len(CALIB_BUCKET_SPECS)
        self.total_tokens: int = 0
        self.total_nll: float = 0.0

    def update(self, nll_tok: Tensor, rank_tok: Tensor, valid_mask: Tensor) -> None:
        """Accumulate valid per-token `(nll, exact_1based_rank)` vectors on GPU/CPU."""
        if not bool(valid_mask.any().item()):
            return
        n_v = nll_tok[valid_mask].to(torch.float64)
        r_v = rank_tok[valid_mask].to(torch.int64)
        self.total_tokens += int(r_v.numel())
        self.total_nll += float(n_v.sum().item())
        for idx, (_, lo, hi) in enumerate(CALIB_BUCKET_SPECS):
            m = (r_v >= lo) & (r_v <= hi)
            cnt = int(m.sum().item())
            if cnt > 0:
                self.counts[idx] += cnt
                self.nll_sums[idx] += float(n_v[m].sum().item())

    def summarize(self, eval_wall_s: float) -> dict[str, Any]:
        """Return structured 5-bucket CE decomposition + cumulative recalls & `Top-5 - Top-1` gap."""
        n_tot = max(1, self.total_tokens)
        val_ce = self.total_nll / float(n_tot)
        buckets: dict[str, dict[str, float]] = {}
        cum_frac = 0.0
        recalls: dict[str, float] = {}
        raw_top1_pct = 0.0
        raw_top5_pct = 0.0
        for idx, (b_name, _, hi) in enumerate(CALIB_BUCKET_SPECS):
            cnt = self.counts[idx]
            f_b = float(cnt) / float(n_tot)
            cond_nll = (self.nll_sums[idx] / float(cnt)) if cnt > 0 else 0.0
            ce_contrib = self.nll_sums[idx] / float(n_tot)
            cum_frac += f_b
            buckets[b_name] = {
                "count": float(cnt),
                "freq": round(f_b, 8),
                "freq_pct": round(100.0 * f_b, 6),
                "cond_nll": round(cond_nll, 8),
                "ce_contrib": round(ce_contrib, 8),
            }
            if hi == 1:
                raw_top1_pct = 100.0 * cum_frac
                recalls["top1_pct"] = round(raw_top1_pct, 6)
            elif hi == 5:
                raw_top5_pct = 100.0 * cum_frac
                recalls["top5_pct"] = round(raw_top5_pct, 6)
            elif hi == 50:
                recalls["top50_pct"] = round(100.0 * cum_frac, 6)
            elif hi == 1000:
                recalls["top1000_pct"] = round(100.0 * cum_frac, 6)
        top5_minus_top1 = round(raw_top5_pct - raw_top1_pct, 6)
        return {
            "val_ce": round(val_ce, 8),
            "val_ppl": round(math.exp(min(20.0, val_ce)), 4),
            "eval_tokens": int(self.total_tokens),
            "eval_wall_s": round(float(eval_wall_s), 3),
            "top1_acc_pct": recalls.get("top1_pct", 0.0),
            "top5_recall_pct": recalls.get("top5_pct", 0.0),
            "top50_recall_pct": recalls.get("top50_pct", 0.0),
            "top1000_recall_pct": recalls.get("top1000_pct", 0.0),
            "top5_minus_top1_pct": top5_minus_top1,
            "buckets": buckets,
        }


@torch.no_grad()
def _batch_nll_and_rank_a2s2(
    ro: Option26A2S2Readout,
    x_beam: Tensor,
    targets: Tensor,
    embed: Any,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact per-token `(nll, rank_1based, valid)` for `Option26A2S2Readout` via exact cluster pruning."""
    z_flat = ro._extract_unit_features(x_beam)
    work_dt = z_flat.dtype
    ro_h = ro._eval_ro_cache if ro._eval_ro_cache is not None else ro._prepare_weights(work_dt, embed=embed)
    s_root, d_root = ro._compute_ctrl(z_flat, ro_h["beta_eff"])
    s_fine = s_root * ro_h["beta_fine_ratio"]
    d_fine = d_root + ro.lo_bias_fine.float()
    if ro_h["p_tail"] is not None:
        z_proj = torch.matmul(z_flat, ro_h["p_tail"]).float()
        z_fine = (z_proj * torch.rsqrt((z_proj * z_proj).sum(dim=-1, keepdim=True) + 1.0e-6)).to(work_dt)
    else:
        z_fine = z_flat

    y_flat = targets.reshape(-1).to(torch.long)
    n_tok, v_valid, v_head, k_cl = int(z_flat.size(0)), ro.valid_vocab_size, ro.head_vocab, ro.num_clusters
    valid = (y_flat >= 0) & (y_flat < v_valid)
    y_safe = torch.where(valid, y_flat, y_flat.new_zeros(()))
    is_tail = valid & (y_flat >= v_head)
    cl_y = torch.where(is_tail, ro.aux_tok_cluster[y_safe].to(torch.long), y_flat.new_full((), k_cl))
    sl_y = torch.where(is_tail, ro.aux_tok_slot[y_safe].to(torch.long), y_flat.new_zeros(()))
    y_root = torch.where(valid, torch.where(is_tail, v_head + cl_y, y_safe), y_flat.new_zeros(()))

    w_root_t = ro_h["w_root_eff"].t()
    w_fine_t = ro_h["w_fine_eff"].transpose(-1, -2)
    w_fine_pos = ro_h["w_fine_pos"]
    slot_mask = ro.aux_slot_mask.float()

    p_tgt = torch.zeros((n_tok,), device=z_flat.device, dtype=torch.float32)
    gt_cnt = torch.zeros((n_tok,), device=z_flat.device, dtype=torch.int32)
    p_cl_all = torch.empty((n_tok, k_cl), device=z_flat.device, dtype=torch.float32)

    # Pass 1: Root probabilities, p_target for head tokens, and exact head > p_target counts after tail p_target.
    for s0 in range(0, n_tok, CALIB_A2_CHUNK_TOKS):
        s1 = min(n_tok, s0 + CALIB_A2_CHUNK_TOKS)
        r_root = torch.mm(z_flat[s0:s1], w_root_t).float()
        p_root = _s2_eval_probs_fp32(r_root, ro_h["w_root_pos"], s_root[s0:s1], d_root[s0:s1], ro_h["gamma_coinc"])
        p_cl_all[s0:s1] = p_root[:, v_head:]
        p_yr = p_root.gather(dim=-1, index=y_root[s0:s1].unsqueeze(-1)).squeeze(-1)
        p_tgt[s0:s1] = p_yr

    # Multiply by exact Stage-2 conditional prob for tail targets (cluster-grouped, zero per-token copies).
    for c in range(k_cl):
        idx_c = torch.nonzero(cl_y == c, as_tuple=False).squeeze(-1)
        if idx_c.numel() == 0:
            continue
        r_f = torch.mm(z_fine[idx_c], w_fine_t[c]).float()
        p_f = _s2_eval_probs_fp32(
            r_f,
            w_fine_pos[c].unsqueeze(0),
            s_fine[idx_c],
            d_fine[idx_c],
            ro_h["gamma_fine"],
            mask=slot_mask[c].unsqueeze(0),
        )
        p_sl = p_f.gather(dim=-1, index=sl_y[idx_c].unsqueeze(-1)).squeeze(-1)
        p_tgt[idx_c] = p_tgt[idx_c] * p_sl

    # Pass 2: Exact head count > p_target.
    for s0 in range(0, n_tok, CALIB_A2_CHUNK_TOKS):
        s1 = min(n_tok, s0 + CALIB_A2_CHUNK_TOKS)
        r_root = torch.mm(z_flat[s0:s1], w_root_t).float()
        p_root = _s2_eval_probs_fp32(r_root, ro_h["w_root_pos"], s_root[s0:s1], d_root[s0:s1], ro_h["gamma_coinc"])
        gt_cnt[s0:s1] = (p_root[:, :v_head] > p_tgt[s0:s1].unsqueeze(-1)).sum(dim=-1, dtype=torch.int32)

    # Pass 3: Exact tail cluster count with exact mathematical pruning (p_cl[c] > p_tgt AND gt_cnt < CALIB_RANK_CAP).
    for c in range(k_cl):
        need = valid & (gt_cnt < CALIB_RANK_CAP) & (p_cl_all[:, c] > p_tgt)
        idx_c = torch.nonzero(need, as_tuple=False).squeeze(-1)
        if idx_c.numel() == 0:
            continue
        for m0 in range(0, int(idx_c.numel()), CALIB_A2_CHUNK_TOKS):
            sub = idx_c[m0 : m0 + CALIB_A2_CHUNK_TOKS]
            r_f = torch.mm(z_fine[sub], w_fine_t[c]).float()
            p_f = _s2_eval_probs_fp32(
                r_f,
                w_fine_pos[c].unsqueeze(0),
                s_fine[sub],
                d_fine[sub],
                ro_h["gamma_fine"],
                mask=slot_mask[c].unsqueeze(0),
            )
            p_joint = p_cl_all[sub, c].unsqueeze(-1) * p_f
            gt_cnt[sub] += (p_joint > p_tgt[sub].unsqueeze(-1)).sum(dim=-1, dtype=torch.int32)

    nll_tok = -torch.log(torch.maximum(p_tgt, p_tgt.new_full((), W110_CUDA_SAFE_DIV_FLOOR)))
    rank_tok = gt_cnt.to(torch.int64) + 1
    return nll_tok, rank_tok, valid


@torch.no_grad()
def _batch_nll_and_rank_flat(
    ro: Any,
    x_beam: Tensor,
    targets: Tensor,
    embed: Any,
    chunk_size: int = CALIB_FLAT_SLICE_TOKS,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact per-token `(nll, rank_1based, valid)` for flat `V = 50,257` Option 2.6 readouts."""
    t_flat = targets.reshape(-1).to(torch.long)
    dev = x_beam.device
    v_val = int(ro.valid_vocab_size)
    valid = (t_flat != OP26_RO_IGNORE_INDEX) & (t_flat >= 0) & (t_flat < v_val)
    safe_t = torch.where(valid, t_flat, t_flat.new_zeros(()))

    step_tok = max(1, int(chunk_size))
    if hasattr(ro, "compute_exact_nll_and_rank"):
        sig_params = inspect.signature(ro.compute_exact_nll_and_rank).parameters
        has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        call_kw: dict[str, Any] = {}
        if has_kw or "chunk_size" in sig_params:
            call_kw["chunk_size"] = step_tok
        if has_kw or "embed" in sig_params:
            call_kw["embed"] = embed
        res = ro.compute_exact_nll_and_rank(x_beam, t_flat, **call_kw)
        if isinstance(res, tuple) and len(res) == 3:
            nll_out, rank_out, valid_ro = res
            return nll_out.to(torch.float32), rank_out.to(torch.int64), valid_ro.to(torch.bool)
        nll_out, rank_out = res
        return nll_out.to(torch.float32), rank_out.to(torch.int64), valid

    if isinstance(ro, Option26R1HomodynePlusReadout):
        z_flat = ro.compressor(x_beam)
        w_vocab = ro._eval_w_vocab
        if w_vocab is None or w_vocab.device != dev:
            ro.prepare_eval_cache(embed)
            w_vocab = ro._eval_w_vocab
        assert w_vocab is not None
        w_t = w_vocab[:v_val].to(dtype=z_flat.dtype).t()
        s_row, d_row, gamma_c, povm_live, _ = ro._compute_ctrl_and_scalars(z_flat)
        povm_w = ro._eval_povm_w if (ro._eval_povm_w is not None and ro._eval_povm_w.device == dev) else povm_live
        n_tok = int(z_flat.size(0))
        nll_out = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        rank_out = torch.empty((n_tok,), device=dev, dtype=torch.int64)
        for s0 in range(0, n_tok, step_tok):
            s1 = min(n_tok, s0 + step_tok)
            r_raw = torch.mm(z_flat[s0:s1], w_t).float()
            r_eff = r_raw + gamma_c * (r_raw * r_raw * r_raw)
            u = 1.0 + OP26_S2F_FOCK_SCALE * (s_row[s0:s1].unsqueeze(-1) * r_eff - d_row[s0:s1].unsqueeze(-1))
            rad = torch.sqrt(u * u + OP26_S2F_RAMP_EPS)
            up = torch.where(u >= OP26_S2F_NEG_CUTOFF, 0.5 * (u + rad), u.new_zeros(()))
            up_max = up.amax(dim=-1)
            inv_u = 1.0 / torch.where(up_max > OP26_S2F_UP_SWITCH, up_max, up_max.new_ones(()))
            u_s = up * inv_u.unsqueeze(-1)
            u2 = u_s * u_s
            u4 = u2 * u2
            phi_s = u4 * u4
            iu2 = inv_u * inv_u
            iu4 = iu2 * iu2
            iu8 = iu4 * iu4
            intens = povm_w.unsqueeze(0) * phi_s + OP26_S2F_FLOOR * iu8.unsqueeze(-1)
            z_sum = torch.maximum(intens.sum(dim=-1), intens.new_full((), OP26_S2F_SAFE_DIV))
            st_s = safe_t[s0:s1]
            u_y = u.gather(dim=-1, index=st_s.unsqueeze(-1)).squeeze(-1)
            rad_y = torch.sqrt(u_y * u_y + OP26_S2F_RAMP_EPS)
            up_y = torch.where(
                u_y >= 0.0,
                0.5 * (u_y + rad_y),
                0.5 * OP26_S2F_RAMP_EPS / torch.maximum(rad_y + u_y.abs(), u_y.new_full((), OP26_S2F_SAFE_DIV)),
            )
            us_y = up_y * inv_u
            uy2 = us_y * us_y
            uy4 = uy2 * uy2
            i_tgt = torch.maximum(
                povm_w.gather(dim=0, index=st_s) * (uy4 * uy4) + OP26_S2F_FLOOR * iu8,
                z_sum.new_full((), OP26_S2F_SAFE_DIV),
            )
            nll_out[s0:s1] = torch.log(z_sum) - torch.log(i_tgt)
            rank_out[s0:s1] = (intens > i_tgt.unsqueeze(-1)).sum(dim=-1, dtype=torch.int64) + 1
        return nll_out, rank_out, valid

    if isinstance(ro, Option26R1TiedHomodyneBornReadout):
        h_flat = ro.compressor(x_beam)
        w_vocab = ro._eval_w_vocab
        if w_vocab is None or w_vocab.device != dev:
            ro.prepare_eval_cache(embed)
            w_vocab = ro._eval_w_vocab
        assert w_vocab is not None
        w_t = w_vocab[:v_val].to(dtype=h_flat.dtype).t()
        povm_w = (
            ro._eval_povm_w
            if (ro._eval_povm_w is not None and ro._eval_povm_w.device == dev)
            else ro.strategy.povm_weights_from_theta(ro.povm_theta).float()
        )
        gamma_eff = ro._effective_gamma() if ro.use_cubic_coinc else h_flat.new_zeros((), dtype=torch.float32)
        alpha_read = ro.strategy.effective_readout_scale(ro.alpha_raw).float()
        n_tok = int(h_flat.size(0))
        nll_out = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        rank_out = torch.empty((n_tok,), device=dev, dtype=torch.int64)
        for s0 in range(0, n_tok, step_tok):
            s1 = min(n_tok, s0 + step_tok)
            sc = torch.mm(h_flat[s0:s1], w_t).float()
            if ro.use_cubic_coinc:
                sc = sc + gamma_eff * (sc * sc * sc)
            intens = alg_ramp(1.0 + alpha_read * sc, OP26_RO_EPS_RAMP).square().square() * povm_w.unsqueeze(0) + OP26_RO_EPS_BORN
            z_sum = intens.sum(dim=-1)
            i_tgt = intens.gather(dim=-1, index=safe_t[s0:s1].unsqueeze(-1)).squeeze(-1)
            nll_out[s0:s1] = torch.log(z_sum) - torch.log(i_tgt)
            rank_out[s0:s1] = (intens > i_tgt.unsqueeze(-1)).sum(dim=-1, dtype=torch.int64) + 1
        return nll_out, rank_out, valid

    if isinstance(ro, Option26FastBachHermitianReadout):
        h_flat = ro.compute_features(x_beam)
        w_t = ro.w_vocab[:v_val].to(dtype=h_flat.dtype).t()
        povm_w = (
            ro._eval_povm_w
            if (ro._eval_povm_w is not None and ro._eval_povm_w.device == dev)
            else ro.strategy.povm_weights_from_theta(ro.povm_theta).float()
        )
        alpha_read = ro.strategy.effective_readout_scale(ro.alpha_raw).float()
        n_tok = int(h_flat.size(0))
        nll_out = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        rank_out = torch.empty((n_tok,), device=dev, dtype=torch.int64)
        for s0 in range(0, n_tok, step_tok):
            s1 = min(n_tok, s0 + step_tok)
            sc = torch.mm(h_flat[s0:s1], w_t).float()
            intens = alg_ramp(1.0 + alpha_read * sc, OP26_RO_EPS_RAMP).square().square() * povm_w.unsqueeze(0) + OP26_RO_EPS_BORN
            z_sum = intens.sum(dim=-1)
            i_tgt = intens.gather(dim=-1, index=safe_t[s0:s1].unsqueeze(-1)).squeeze(-1)
            nll_out[s0:s1] = torch.log(z_sum) - torch.log(i_tgt)
            rank_out[s0:s1] = (intens > i_tgt.unsqueeze(-1)).sum(dim=-1, dtype=torch.int64) + 1
        return nll_out, rank_out, valid

    raise TypeError(f"Unsupported readout type for 5-bucket calibration: {type(ro).__name__}")


@torch.no_grad()
def evaluate_option26_calibration_rep64k(
    model: Any,
    eval_pack: tuple[Tensor, Tensor],
    batch_size: int = 8,
    chunk_size: int = CALIB_FLAT_SLICE_TOKS,
) -> dict[str, Any]:
    """Run exact 5-bucket Target-Rank CE decomposition on `Rep64K` (`65,536` tokens)."""
    was_train = bool(model.training)
    model.eval()
    model.prepare_eval_cache()
    dev = next(model.parameters()).device
    x_all, y_all = eval_pack
    n_seq = int(x_all.size(0))
    acc = _FiveBucketAccumulator()
    t0 = time.perf_counter()
    try:
        for i0 in range(0, n_seq, int(batch_size)):
            i1 = min(n_seq, i0 + int(batch_size))
            xb = x_all[i0:i1].to(device=dev, dtype=torch.long)
            yb = y_all[i0:i1].to(device=dev, dtype=torch.long)
            x_beam = model.forward_backbone(xb)
            if hasattr(model.readout, "compute_exact_nll_and_rank"):
                nll_t, rk_t, val_t = _batch_nll_and_rank_flat(
                    model.readout, x_beam, yb, model.embed, chunk_size=chunk_size
                )
            elif isinstance(model.readout, Option26A2S2Readout):
                nll_t, rk_t, val_t = _batch_nll_and_rank_a2s2(model.readout, x_beam, yb, model.embed)
            else:
                nll_t, rk_t, val_t = _batch_nll_and_rank_flat(
                    model.readout, x_beam, yb, model.embed, chunk_size=chunk_size
                )
            acc.update(nll_t, rk_t, val_t)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    finally:
        if was_train:
            model.train()
    return acc.summarize(time.perf_counter() - t0)


@torch.no_grad()
def evaluate_option26_calibration_shard0(
    model: Any,
    val_tokens_path: Path,
    max_eval_tokens: int = 1_048_576,
    batch_size: int = 8,
    seq_len: int = 2048,
    chunk_size: int = CALIB_FLAT_SLICE_TOKS,
) -> dict[str, Any]:
    """Run exact 5-bucket Target-Rank CE decomposition on Official Shard-0 (`max_eval_tokens`, default `1M` or `10.49M`)."""
    hdr = np.fromfile(val_tokens_path, dtype=np.int32, count=256)
    if hdr.size == 256 and int(hdr[0]) == 20240520:
        toks = np.fromfile(val_tokens_path, dtype=np.uint16, offset=256 * 4)
    else:
        toks = np.fromfile(val_tokens_path, dtype=np.uint16)
    n_seqs = min(int(max_eval_tokens) // int(seq_len), (int(toks.size) - 1) // int(seq_len))
    n_use = n_seqs * int(seq_len)
    x_np = toks[:n_use].reshape(n_seqs, int(seq_len)).astype(np.int64, copy=False)
    y_np = toks[1 : n_use + 1].reshape(n_seqs, int(seq_len)).astype(np.int64, copy=False)
    eval_pack = (torch.from_numpy(x_np), torch.from_numpy(y_np))
    return evaluate_option26_calibration_rep64k(model, eval_pack=eval_pack, batch_size=batch_size, chunk_size=chunk_size)


__all__ = [
    "CALIB_BUCKET_SPECS",
    "compute_grad_norm_balance",
    "evaluate_option26_calibration_rep64k",
    "evaluate_option26_calibration_shard0",
    "query_gpu_power_limit_w",
]
