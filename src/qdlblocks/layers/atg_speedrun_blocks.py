r"""ATG Speedrun Building Blocks (`MUDD` Pure-Quantum Dense Skips & 1-Step CUDA Stage Profiler).

When to Use This Building Block:
- Use `AtgMuddSkip` for `SR-1` (`MUDD` dense cross-layer input mixing across all prior layer states
  `[x_0, ..., x_{l-1}]`, 100% Gate-G4 `pure_quantum` compliant with `0` `exp`/`gelu`/`tanh`/`sigmoid`).
- Use `profile_atg_one_step_cuda` to measure exact per-stage CUDA event timings (`ReadIn+VE`,
  `QKV/O+Attn`, `WY/MUDD/Skips`, `MLP`, `Readout`, `Backward`, `Optimizer/Polar`) on local RTX 3090s.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn

from qdlblocks.layers.wave110_cuda_primitives import (
    W110_CUDA_NORM_EPS,
    apply_su2_cayley_mirror_skip_torch,
    complex_rms_norm_torch,
    psi0_highway_torch,
    rational_sigmoid_01_torch,
    resolve_w110_window_schedule,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
ATG_MUDD_HIDDEN_DIM: int = 32
ATG_MUDD_DYN_SCALE: float = 0.15


class AtgMuddSkip(nn.Module):
    """Gate-G4 `pure_quantum` Multi-Way Dynamic Dense (`MUDD`, arXiv:2502.12170) cross-layer input mixer.

    Computes `x_in = mu_0(x) * x + sum_{j=1..K} mu_j(x) * prior_states[j-1]` using purely algebraic
    nonlinearities (`u * rational_sigmoid_01(u)` and `x / sqrt(1 + x^2)`) and zero-initialized dynamic
    heads (`base_mu = [1, 0, ..., 0]`) so Step-0 matches the non-MUDD anchor bit-for-bit.
    """

    def __init__(
        self,
        d_real: int,
        num_sources: int,
        hidden_dim: int = ATG_MUDD_HIDDEN_DIM,
        scale: float = ATG_MUDD_DYN_SCALE,
        dtype: torch.dtype = torch.bfloat16,
        norm_preserve: bool = False,
    ) -> None:
        super().__init__()
        self.d_real = int(d_real)
        self.num_sources = max(1, int(num_sources))
        self.hidden_dim = max(4, int(hidden_dim))
        self.scale = float(scale)
        self.norm_preserve = bool(norm_preserve)
        # "mudd_gate" prefix routes cleanly to dedicated 1x-LR mild-WD AdamW bucket (0 Polar Express overhead).
        self.mudd_gate_w1 = nn.Linear(self.d_real, self.hidden_dim, bias=False, dtype=dtype)
        self.mudd_gate_w2 = nn.Linear(self.hidden_dim, 1 + self.num_sources, bias=False, dtype=dtype)
        base = torch.zeros((1 + self.num_sources,), dtype=torch.float32)
        base[0] = 1.0
        self.mudd_gate_base_mu = nn.Parameter(base)

    @torch.no_grad()
    def reset_mudd_parameters(self, rng: Any) -> None:
        """Deterministic unit-variance init for `w1` and exact-identity zero init for `w2`."""
        std = 1.0 / math.sqrt(float(max(1, self.d_real)))
        w1_np = rng.standard_normal(self.mudd_gate_w1.weight.shape).astype("float32") * std
        self.mudd_gate_w1.weight.copy_(torch.from_numpy(w1_np).to(self.mudd_gate_w1.weight.dtype))
        self.mudd_gate_w2.weight.zero_()
        self.mudd_gate_base_mu.zero_()
        self.mudd_gate_base_mu[0] = 1.0

    def forward(self, x: Tensor, prior_states: list[Tensor] | tuple[Tensor, ...]) -> Tensor:
        """Dynamically mix current `x` with all `prior_states` (`[x_0, ..., x_{l-1}]`)."""
        if not prior_states:
            return x
        k = min(len(prior_states), self.num_sources)
        x_norm = complex_rms_norm_torch(x)
        u = self.mudd_gate_w1(x_norm.to(self.mudd_gate_w1.weight.dtype)).float()
        u_act = u * rational_sigmoid_01_torch(u)
        raw_d = self.mudd_gate_w2(u_act.to(self.mudd_gate_w2.weight.dtype)).float()
        dyn = self.scale * (raw_d * torch.rsqrt(1.0 + raw_d * raw_d))
        mu = (self.mudd_gate_base_mu.float().view(1, 1, -1) + dyn).to(x.dtype)
        y = mu[..., 0:1] * x
        for i in range(k):
            y = y + mu[..., i + 1 : i + 2] * prior_states[i].to(x.dtype)
        if self.norm_preserve:
            xf, yf = x.float(), y.float()
            rms_x = torch.sqrt((xf * xf).mean(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
            inv_rms_y = torch.rsqrt((yf * yf).mean(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
            return (yf * (rms_x * inv_rms_y)).to(x.dtype)
        return y

    @torch.no_grad()
    def inspect_state(self) -> dict[str, Any]:
        """Return compact diagnostics for learned static `base_mu` and dynamic head norm."""
        bm = [round(float(v), 5) for v in self.mudd_gate_base_mu.detach().float().cpu().tolist()]
        prior_abs = [abs(v) for v in bm[1:]]
        return {
            "self_mu": bm[0],
            "prior_abs_mean": round(sum(prior_abs) / max(1, len(prior_abs)), 5),
            "prior_abs_max": round(max(prior_abs, default=0.0), 5),
            "w2_frob": round(float(self.mudd_gate_w2.weight.detach().float().norm().item()), 5),
            "base_mu": bm,
        }


def _profile_atg_timed_step(model: Any, opt: Any, xb: Tensor, yb: Tensor) -> dict[str, float]:
    """Run one CUDA-event-timed step returning per-stage millisecond breakdown (`4` args <= 8)."""
    dev = xb.device
    cfg = model.cfg
    ev = lambda: torch.cuda.Event(enable_timing=True)
    e_start, e_readin, e_ro_end, e_bwd_end, e_opt_end = ev(), ev(), ev(), ev(), ev()
    attn_ms, wy_ms, mlp_ms = 0.0, 0.0, 0.0
    opt.zero_grad()
    sp_tbl = getattr(model, "sparse_table", None)
    if sp_tbl is not None:
        sp_tbl.clear_pending_grads()
    e_start.record()

    doc_ids = torch.cumsum((xb == int(cfg.bos_token_id)).to(torch.int32), dim=1)
    x0 = model._readin_forward(xb, doc_ids, False)
    if sp_tbl is not None:
        x0 = x0 + sp_tbl(xb, doc_ids, eval_mode=False)
    dt = x0.dtype
    ves = [model._ve_forward(model.ve_banks[str(i)], xb, False) for i in range(len(model.ve_banks))]
    cos_4d, sin_4d = model._rope_cos_sin(xb.size(1), dev, dt)
    win_sched = resolve_w110_window_schedule(cfg.num_layers, cfg.window_size, cfg.window_pattern)
    x0_f = x0.float()
    x0_unit = x0_f * torch.rsqrt((x0_f * x0_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
    e_readin.record()

    x, n_tot, n_half, enc_states = x0, int(cfg.num_layers), int(cfg.num_layers) // 2, []
    prior_states: list[Tensor] = [x0]
    mudd_skips = getattr(model, "mudd_skips", None)
    layer_ev: list[tuple[Any, Any, Any, Any]] = []
    for idx_l_i in range(n_tot):
        ea0, ea1, ew1, em1 = ev(), ev(), ev(), ev()
        ea0.record()
        if idx_l_i >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l_i - n_half
            x = apply_su2_cayley_mirror_skip_torch(x, enc_x, model.su2_skip_t[dec_i], model.su2_skip_p[dec_i], cfg.n_heads)
        x = psi0_highway_torch(x, x0_unit, model.psi0_highway.theta_x0[idx_l_i])
        if mudd_skips is not None and str(idx_l_i) in mudd_skips:
            x = mudd_skips[str(idx_l_i)](x, prior_states)
        ew_pre = ev()
        ew_pre.record()
        ve_l = ves[idx_l_i] if idx_l_i < len(ves) else (ves[n_tot - 1 - idx_l_i] if (n_tot - 1 - idx_l_i) < len(ves) else None)
        blk = model.blocks[str(idx_l_i)]
        x = blk.forward_attn_stage(x, x0, (cos_4d, sin_4d, doc_ids, ve_l), (win_sched[idx_l_i], float(cfg.resid_scale)))
        ea1.record()
        x = blk._apply_compact_wy_damped(x, doc_ids)
        ew1.record()
        x = blk.forward_mlp_stage(x, float(cfg.resid_scale))
        em1.record()
        if idx_l_i < n_half:
            enc_states.append(x)
        if mudd_skips is not None:
            prior_states.append(x)
        layer_ev.append((ea0, ew_pre, ea1, (ew1, em1)))

    h_ri = complex_rms_norm_torch(x)
    hf = h_ri.float()
    xc_norm = (hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(h_ri.dtype)
    if getattr(model, "copy_head", None) is not None:
        loss = model.copy_head.forward_blended_loss(model.readout, xc_norm, xb, yb, doc_ids, eval_mode=False)
    else:
        loss = model._forward_readout_loss(xc_norm, yb, eval_mode=False)
    e_ro_end.record()
    loss.backward()
    e_bwd_end.record()
    opt.step(lr_mult=1.0)
    if sp_tbl is not None:
        sp_tbl.apply_pending_step(1.0)
    e_opt_end.record()
    torch.cuda.synchronize(dev)

    for ea0, ew_pre, ea1, (ew1, em1) in layer_ev:
        wy_ms += float(ea0.elapsed_time(ew_pre)) + float(ea1.elapsed_time(ew1))
        attn_ms += float(ew_pre.elapsed_time(ea1))
        mlp_ms += float(ew1.elapsed_time(em1))
    e_last_mlp = layer_ev[-1][3][1]
    return {
        "readin_ve_fwd_ms": float(e_start.elapsed_time(e_readin)),
        "qkv_o_attn_fwd_ms": attn_ms,
        "wy_skips_fwd_ms": wy_ms,
        "mlp_fwd_ms": mlp_ms,
        "readout_fwd_ms": float(e_last_mlp.elapsed_time(e_ro_end)),
        "backward_total_ms": float(e_ro_end.elapsed_time(e_bwd_end)),
        "optimizer_polar_ms": float(e_bwd_end.elapsed_time(e_opt_end)),
        "step_total_ms": float(e_start.elapsed_time(e_opt_end)),
    }


def profile_atg_one_step_cuda(
    model: Any,
    opt: Any,
    xb: Tensor,
    yb: Tensor,
    n_warmup: int = 3,
    n_measure: int = 5,
) -> dict[str, Any]:
    """Measure 1-step CUDA stage-time breakdown (`ReadIn+VE`, `QKV/O+Attn`, `WY/Skips`, `MLP`, `Readout`, `Bwd`, `Opt`)."""
    model.train()
    for _ in range(max(1, int(n_warmup))):
        _profile_atg_timed_step(model, opt, xb, yb)
    runs = [_profile_atg_timed_step(model, opt, xb, yb) for _ in range(max(1, int(n_measure)))]
    avg = {k: round(sum(r[k] for r in runs) / float(len(runs)), 3) for k in runs[0]}
    tot = max(1.0e-6, avg["step_total_ms"])
    avg["pct_of_step"] = {k: round(100.0 * v / tot, 2) for k, v in avg.items() if k.endswith("_ms") and k != "step_total_ms"}
    return avg


@torch.no_grad()
def measure_mudd_rms_ratios(model: Any, xb: Tensor) -> dict[str, dict[str, float]]:
    """Measure per-layer `rms(y_out)/rms(x_in)` across `AtgMuddSkip` layers on a sample `(B, T)` batch."""
    mudd_skips = getattr(model, "mudd_skips", None)
    if mudd_skips is None:
        return {}
    cfg = model.cfg
    doc_ids = torch.cumsum((xb == int(cfg.bos_token_id)).to(torch.int32), dim=1)
    x0 = model._readin_forward(xb, doc_ids, False)
    ves = [model._ve_forward(model.ve_banks[str(i)], xb, False) for i in range(len(model.ve_banks))]
    cos_4d, sin_4d = model._rope_cos_sin(xb.size(1), xb.device, x0.dtype)
    win_sched = resolve_w110_window_schedule(cfg.num_layers, cfg.window_size, cfg.window_pattern)
    x0_f = x0.float()
    x0_unit = x0_f * torch.rsqrt((x0_f * x0_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
    x, n_tot, n_half, enc_states = x0, int(cfg.num_layers), int(cfg.num_layers) // 2, []
    prior_states: list[Tensor] = [x0]
    ratios: dict[str, dict[str, float]] = {}
    for idx_l_i in range(n_tot):
        if idx_l_i >= n_half and enc_states:
            enc_x = enc_states.pop()
            dec_i = idx_l_i - n_half
            x = apply_su2_cayley_mirror_skip_torch(x, enc_x, model.su2_skip_t[dec_i], model.su2_skip_p[dec_i], cfg.n_heads)
        x = psi0_highway_torch(x, x0_unit, model.psi0_highway.theta_x0[idx_l_i])
        k_str = str(idx_l_i)
        if k_str in mudd_skips:
            x_in_rms = float(x.float().pow(2).mean(dim=-1).sqrt().mean().item())
            x = mudd_skips[k_str](x, prior_states)
            y_out_rms = float(x.float().pow(2).mean(dim=-1).sqrt().mean().item())
            ratios[f"L{idx_l_i}"] = {
                "x_in_rms": round(x_in_rms, 5),
                "y_out_rms": round(y_out_rms, 5),
                "rms_ratio": round(y_out_rms / max(1.0e-12, x_in_rms), 6),
            }
        ve_l = ves[idx_l_i] if idx_l_i < len(ves) else (ves[n_tot - 1 - idx_l_i] if (n_tot - 1 - idx_l_i) < len(ves) else None)
        x = model.blocks[k_str](x, x0, (cos_4d, sin_4d, doc_ids, ve_l), (win_sched[idx_l_i], float(cfg.resid_scale)))
        if idx_l_i < n_half:
            enc_states.append(x)
        prior_states.append(x)
    return ratios


__all__ = [
    "ATG_MUDD_DYN_SCALE",
    "ATG_MUDD_HIDDEN_DIM",
    "AtgMuddSkip",
    "measure_mudd_rms_ratios",
    "profile_atg_one_step_cuda",
]
