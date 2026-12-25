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

from qdlblocks.kernels.atg_real_born_triton import (
    TritonRealBornConfig,
    _eager_real_born_attn,
    _eager_real_born_attn_unnorm,
    triton_real_born_attn,
    triton_real_born_attn_unnorm,
)
from qdlblocks.layers.atg_pass7_modules import AtgRealGQAProj, AtgUncappedSplitGatedSparseTable
from qdlblocks.layers.atg_pass9_modules import (
    SR9_ENGRAM_INJECT_AFTER_LAYER,
    AtgEngramL2FourOrderSparseTable,
    forward_tst_s2_cplm_blended_loss,
)
from qdlblocks.layers.atg_pass15_modules import AtgEngram3DepthFullProjSparseTable
from qdlblocks.layers.option26_homodyne_plus import (
    OP26_HPLUS_SLICE_TOKENS,
    _FastS2FlatCEFn,
    _S2FlatCEMeta,
    _s2_flat_slice_eval_compiled,
    _s2_flat_slice_eval_eager,
)
from qdlblocks.layers.wave110_cuda_primitives import (
    W110_CUDA_NORM_EPS,
    apply_su2_cayley_mirror_skip_torch,
    complex_rms_norm_torch,
    compute_capped_beta_eff_torch,
    int8_phase_ste_torch,
    packed_complex_linear_torch,
    positive_povm_weights_torch,
    psi0_highway_torch,
    rational_sigmoid_01_torch,
    resolve_w110_window_schedule,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import (
    W110_CUDA_LO_DETUNE_MAX,
    W110_CUDA_VACUUM_DIM,
    Wave110CudaReadoutConfig,
    _FatReadIn,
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
    eng_l2: tuple[Tensor, ...] | None = None
    if sp_tbl is not None:
        if isinstance(sp_tbl, AtgEngram3DepthFullProjSparseTable):
            r_bi, r_tri, r_4g, r_sk = sp_tbl.gather_four_orders(xb, doc_ids, eval_mode=False)
            sp_x0, _ = sp_tbl.build_x0_engram3d(r_bi, x0, doc_ids)
            x0 = complex_rms_norm_torch(x0 + sp_x0)
            eng_l2 = (r_tri, r_4g, r_sk)
        elif isinstance(sp_tbl, AtgEngramL2FourOrderSparseTable):
            r_bi, r_tri, r_4g, r_sk = sp_tbl.gather_four_orders(xb, doc_ids, eval_mode=False)
            x0 = complex_rms_norm_torch(x0 + sp_tbl.build_x0_injection(r_bi, r_tri, x0))
            eng_l2 = (r_4g, r_sk)
        else:
            x0 = x0 + (sp_tbl(xb, doc_ids, eval_mode=False, x0_base=x0) if hasattr(sp_tbl, "gate_proj") else sp_tbl(xb, doc_ids, eval_mode=False))
            if getattr(sp_tbl, "opt_mode", "") == "raw_sgd":
                x0 = complex_rms_norm_torch(x0)
    dt = x0.dtype
    ves = [model._ve_forward(model.ve_banks[str(i)], xb, False) for i in range(len(model.ve_banks))]
    win_sched = resolve_w110_window_schedule(cfg.num_layers, cfg.window_size, cfg.window_pattern)
    is_s2 = bool(getattr(model, "tst_s2_active", False))
    if is_s2:
        from qdlblocks.layers.atg_pass7_modules import pair_tst_s2_tensor, slice_tst_s2_causal_targets

        off_s2 = int(getattr(model, "tst_s2_offset", 0))
        x0, doc_run = pair_tst_s2_tensor(x0, doc_ids, off_s2)
        ves = [pair_tst_s2_tensor(v_i, doc_ids, off_s2)[0] for v_i in ves]
        cos_4d, sin_4d = model._rope_cos_sin(x0.size(1), dev, dt, pos_stride=2)
        win_sched = [w // 2 if w > 0 else 0 for w in win_sched]
    else:
        doc_run = doc_ids
        cos_4d, sin_4d = model._rope_cos_sin(xb.size(1), dev, dt)
    x0_f = x0.float()
    x0_unit = x0_f * torch.rsqrt((x0_f * x0_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
    e_readin.record()

    x, n_tot, n_half, enc_states = x0, int(cfg.num_layers), int(cfg.num_layers) // 2, []
    v0_ctx: Tensor | None = None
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
        if getattr(blk, "export_v0_ctx", False):
            x, v0_ctx = blk.forward_attn_stage(x, x0, (cos_4d, sin_4d, doc_run, ve_l), (win_sched[idx_l_i], float(cfg.resid_scale)))
        else:
            x = blk.forward_attn_stage(x, x0, (cos_4d, sin_4d, doc_run, ve_l), (win_sched[idx_l_i], float(cfg.resid_scale)), v0_ctx=v0_ctx)
        ea1.record()
        x = blk._apply_compact_wy_damped(x, doc_run)
        ew1.record()
        x = blk.forward_mlp_stage(x, float(cfg.resid_scale), doc_ids=doc_run)
        if eng_l2 is not None and idx_l_i == min(SR9_ENGRAM_INJECT_AFTER_LAYER, max(0, n_tot - 2)):
            if isinstance(sp_tbl, AtgEngram3DepthFullProjSparseTable):
                x, _ = sp_tbl.inject_l2_engram3d(x, eng_l2[2], doc_run)
            elif isinstance(sp_tbl, AtgEngramL2FourOrderSparseTable):
                x = sp_tbl.inject_l2(x, eng_l2[0], eng_l2[1], doc_ids=doc_run)
        em1.record()
        if idx_l_i < n_half:
            enc_states.append(x)
        if mudd_skips is not None:
            prior_states.append(x)
        layer_ev.append((ea0, ew_pre, ea1, (ew1, em1)))

    if eng_l2 is not None and isinstance(sp_tbl, AtgEngram3DepthFullProjSparseTable):
        x, _ = sp_tbl.inject_l7_engram3d(x, eng_l2[0], eng_l2[1], doc_run)
    h_ri = complex_rms_norm_torch(x)
    hf = h_ri.float()
    xc_norm = (hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(h_ri.dtype)
    if is_s2:
        off_s2 = int(getattr(model, "tst_s2_offset", 0))
        y_p1, y_p2 = slice_tst_s2_causal_targets(yb, doc_ids, off_s2)
        if str(cfg.arm) == "sr9b_tst_s2_active_cplm" and getattr(model, "copy_head", None) is not None:
            l_p1 = forward_tst_s2_cplm_blended_loss(model.copy_head, model.readout, xc_norm, (xb, y_p1, doc_ids, off_s2))
        else:
            l_p1 = model.readout.forward_loss(xc_norm, y_p1, eval_mode=False)
        loss = 0.5 * (l_p1 + model.readout.forward_loss(model.mtp_unitary(xc_norm), y_p2, eval_mode=False))
    elif getattr(model, "copy_head", None) is not None:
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


class AtgTiedHomodynePlusReadout(nn.Module):
    """Flat tied `2b_r1_homodyne_plus` (`u^8` + `vac_proj`/`lo_proj`) readout tied to `_FatReadIn` via exact adjoint lift."""

    def __init__(self, rc: Wave110CudaReadoutConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.rc = rc
        self.d_ri = int(rc.d_model_ri)
        self.valid_vocab = int(rc.vocab_size)
        self.slice_tokens = min(int(rc.chunk_tokens), OP26_HPLUS_SLICE_TOKENS)
        self.b_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.lo_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.coinc_raw = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.vac_proj = nn.Linear(self.d_ri, W110_CUDA_VACUUM_DIM, bias=False, dtype=dtype)
        self.lo_proj = nn.Linear(self.d_ri, 1, bias=False, dtype=dtype)
        self.povm_theta = nn.Parameter(torch.zeros((self.valid_vocab,), dtype=torch.float32))

    def _compute_ctrl_and_scalars(self, z_flat: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        rc = self.rc
        beta_eff = compute_capped_beta_eff_torch(self.b_raw, self.d_ri, rc.beta_floor_ratio, rc.beta_slope, rc.beta_max)
        zp = z_flat.to(self.vac_proj.weight.dtype)
        vac_amp = self.vac_proj(zp).float()
        s_row = beta_eff * torch.rsqrt(1.0 + (vac_amp * vac_amp).sum(dim=-1))
        lo_raw = self.lo_proj(zp).float().squeeze(-1) + self.lo_bias.float()
        d_row = W110_CUDA_LO_DETUNE_MAX * (lo_raw * torch.rsqrt(1.0 + lo_raw * lo_raw))
        g_r = self.coinc_raw.float()
        gamma_c = float(rc.coinc_max) * ((g_r * g_r) / (1.0 + g_r * g_r))
        povm_w = positive_povm_weights_torch(self.povm_theta, torch.ones((self.valid_vocab,), device=z_flat.device, dtype=torch.float32))
        return s_row, d_row, gamma_c, povm_w

    def _build_tied_cs(self, fat_readin: _FatReadIn, work_dt: torch.dtype, use_ste: bool) -> Tensor:
        phi = fat_readin.phase_table.phase_fp32
        ph_tbl = int8_phase_ste_torch(phi) if use_ste else phi
        p_scale = 1.0 / math.sqrt(float(max(1, int(ph_tbl.size(-1)))))
        return torch.cat((torch.cos(ph_tbl) * p_scale, torch.sin(ph_tbl) * p_scale), dim=-1).to(work_dt)

    def _project_adjoint(self, z_flat: Tensor, fat_readin: _FatReadIn) -> Tensor:
        lp = fat_readin.lift_proj
        return packed_complex_linear_torch(z_flat, lp.weight_im.transpose(0, 1), lp.weight_re.transpose(0, 1))

    @torch.no_grad()
    def prepare_tied_eval_weights(self, fat_readin: _FatReadIn, work_dt: torch.dtype) -> dict[str, Tensor]:
        w_cs = self._build_tied_cs(fat_readin, work_dt, use_ste=False)
        povm_w = positive_povm_weights_torch(self.povm_theta, torch.ones((self.valid_vocab,), device=self.povm_theta.device, dtype=torch.float32))
        return {"w_cs_t": w_cs[: self.valid_vocab].t().contiguous(), "povm_w": povm_w}

    def forward_loss(self, xc_norm: Tensor, targets: Tensor, fat_readin: _FatReadIn, eval_mode: bool = False) -> Tensor:
        z_flat = xc_norm.reshape(-1, self.d_ri)
        z_proj = self._project_adjoint(z_flat, fat_readin)
        w_cs = self._build_tied_cs(fat_readin, z_proj.dtype, use_ste=(bool(self.rc.enable_int8_ste) and (not bool(eval_mode))))
        s_row, d_row, gamma_c, povm_w = self._compute_ctrl_and_scalars(z_flat)
        meta = _S2FlatCEMeta(slice_tokens=self.slice_tokens, valid_vocab=self.valid_vocab, save_scores_bf16=True, bf16_grad_w_accum=True)
        return _FastS2FlatCEFn.apply(z_proj, w_cs, torch.stack((s_row, d_row), dim=0), gamma_c, povm_w, targets.reshape(-1), meta)

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(
        self, xc_norm: Tensor, targets: Tensor, fat_readin: _FatReadIn, precomputed_ro: dict[str, Tensor] | None = None
    ) -> tuple[float, int, int]:
        z_flat = xc_norm.reshape(-1, self.d_ri)
        z_proj = self._project_adjoint(z_flat, fat_readin)
        s_row, d_row, gamma_c, povm_live = self._compute_ctrl_and_scalars(z_flat)
        if precomputed_ro is not None and "w_cs_t" in precomputed_ro:
            w_t, povm_w = precomputed_ro["w_cs_t"].to(dtype=z_proj.dtype), precomputed_ro["povm_w"]
        else:
            w_t, povm_w = self._build_tied_cs(fat_readin, z_proj.dtype, use_ste=False)[: self.valid_vocab].t().contiguous(), povm_live
        t_flat, n_tok = targets.reshape(-1), int(z_proj.size(0))
        use_c = bool(z_proj.is_cuda and torch._C._len_torch_dispatch_stack() == 0)
        nll_acc, hits_acc, tok_acc = z_proj.new_zeros((), dtype=torch.float32), z_proj.new_zeros((), dtype=torch.int64), z_proj.new_zeros((), dtype=torch.int64)
        for s0 in range(0, n_tok, self.slice_tokens):
            s1 = min(n_tok, s0 + self.slice_tokens)
            fn = _s2_flat_slice_eval_compiled if (use_c and (s1 - s0) == self.slice_tokens) else _s2_flat_slice_eval_eager
            nll_s, h_s, c_s = fn(z_proj[s0:s1], w_t, t_flat[s0:s1], s_row[s0:s1], d_row[s0:s1], gamma_c, povm_w)
            nll_acc, hits_acc, tok_acc = nll_acc + nll_s, hits_acc + h_s, tok_acc + c_s
        return float(nll_acc.item()), int(hits_acc.item()), int(tok_acc.item())


def check_real_kernel_parity(dev: torch.device) -> dict[str, Any]:
    """Verify Triton vs eager FP32 forward & backward parity for `pure_r2`, `poly_aa`, and `poly_aa_unnorm`."""
    torch.manual_seed(42)
    out: dict[str, Any] = {}
    for sm in ("pure_r2", "poly_aa"):
        q = torch.randn(2, 4, 128, 128, device=dev, dtype=torch.float32)
        q = q / (q.norm(dim=-1, keepdim=True) + 1.0e-6)
        k = torch.randn(2, 4, 128, 128, device=dev, dtype=torch.float32)
        k = k / (k.norm(dim=-1, keepdim=True) + 1.0e-6)
        v = torch.randn(2, 4, 128, 128, device=dev, dtype=torch.float32)
        doc = torch.zeros((2, 128), device=dev, dtype=torch.int32)
        doc[:, 64:] = 1
        vac = torch.full((4,), 2.9e-4 if sm == "poly_aa" else 4.0e-3, device=dev, dtype=torch.float32)
        gam = torch.full((4,), 10.0, device=dev, dtype=torch.float32)
        g_o = torch.randn_like(v)
        q0, k0, v0, vac0, gam0 = [t.clone().requires_grad_(True) for t in (q, k, v, vac, gam)]
        (_eager_real_born_attn(q0, k0, v0, (doc, vac0, gam0), TritonRealBornConfig(score_mode=sm, window_size=64, use_triton=False)) * g_o).sum().backward()
        q1, k1, v1, vac1, gam1 = [t.clone().requires_grad_(True) for t in (q, k, v, vac, gam)]
        o_tri = triton_real_born_attn(q1, k1, v1, (doc, vac1, gam1), TritonRealBornConfig(score_mode=sm, window_size=64, use_triton=True))
        (o_tri * g_o).sum().backward()
        o_ref = _eager_real_born_attn(q, k, v, (doc, vac, gam), TritonRealBornConfig(score_mode=sm, window_size=64, use_triton=False))
        out[sm] = {
            "fwd_max_abs": round(float((o_ref - o_tri).abs().max().item()), 8),
            "dq_rel_err": round(float((q0.grad - q1.grad).norm().item() / (q0.grad.norm().item() + 1e-12)), 8),
            "dk_rel_err": round(float((k0.grad - k1.grad).norm().item() / (k0.grad.norm().item() + 1e-12)), 8),
            "dv_rel_err": round(float((v0.grad - v1.grad).norm().item() / (v0.grad.norm().item() + 1e-12)), 8),
            "dvac_rel_err": round(float((vac0.grad - vac1.grad).norm().item() / (vac0.grad.norm().item() + 1e-12)), 8),
            "dgam_rel_err": round(float((gam0.grad - gam1.grad).norm().item() / (gam0.grad.norm().item() + 1e-12)), 8),
        }
    vv = torch.randn(1, 4, 1, 128, device=dev, dtype=torch.float32)
    vv = vv / (vv.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1.0e-8)
    q0, k0, v0, vac0, gam0, vv0 = [t.clone().requires_grad_(True) for t in (q, k, v, vac, gam, vv)]
    o_ref_u = _eager_real_born_attn_unnorm(q0, k0, v0, (doc, vac0, gam0, vv0), TritonRealBornConfig(score_mode="poly_aa", window_size=64, eps=1.0e-12, use_triton=False))
    (o_ref_u * g_o).sum().backward()
    q1, k1, v1, vac1, gam1, vv1 = [t.clone().requires_grad_(True) for t in (q, k, v, vac, gam, vv)]
    o_tri_u = triton_real_born_attn_unnorm(q1, k1, v1, (doc, vac1, gam1, vv1), TritonRealBornConfig(score_mode="poly_aa", window_size=64, eps=1.0e-12, use_triton=True))
    (o_tri_u * g_o).sum().backward()
    out["poly_aa_unnorm"] = {
        "fwd_max_abs": round(float((o_ref_u - o_tri_u).abs().max().item()), 8),
        "dq_rel_err": round(float((q0.grad - q1.grad).norm().item() / (q0.grad.norm().item() + 1e-12)), 8),
        "dk_rel_err": round(float((k0.grad - k1.grad).norm().item() / (k0.grad.norm().item() + 1e-12)), 8),
        "dv_rel_err": round(float((v0.grad - v1.grad).norm().item() / (v0.grad.norm().item() + 1e-12)), 8),
        "dvac_rel_err": round(float((vac0.grad - vac1.grad).norm().item() / (vac0.grad.norm().item() + 1e-12)), 8),
        "dgam_rel_err": round(float((gam0.grad - gam1.grad).norm().item() / (gam0.grad.norm().item() + 1e-12)), 8),
        "dvv_rel_err": round(float((vv0.grad - vv1.grad).norm().item() / (vv0.grad.norm().item() + 1e-12)), 8),
    }
    return out


def measure_qk_grad_norms(model: Any, opt: Any, xb: Tensor, yb: Tensor) -> dict[str, Any]:
    """Measure Step-1 & Step-2 Q/K/V/copy/sparse grad norms (Guardrail #1 vacuum damping audit)."""
    stats: dict[str, Any] = {}
    model.train()
    for step_k in (1, 2):
        if getattr(model, "tst_s2_active", False):
            model.tst_s2_offset = step_k & 1
        opt.zero_grad()
        loss = model.forward_loss(xb, yb, eval_mode=False)
        loss.backward()
        q_ns, k_ns, v_ns, g_ns, a_ns, vac_ns, vv_ns, bv_ns = [], [], [], [], [], [], [], []
        for i in range(int(model.cfg.num_layers)):
            blk = model.blocks[str(i)]
            if isinstance(blk.qkv_proj, AtgRealGQAProj):
                gn_t = blk.qkv_proj.qkv_grad_norms()
                if gn_t is not None:
                    q_ns.append(gn_t[0])
                    k_ns.append(gn_t[1])
                    v_ns.append(gn_t[2])
            else:
                g = blk.qkv_proj.weight.grad
                if g is not None:
                    q_ns.append(float(g[0].float().norm().item()))
                    k_ns.append(float(g[1].float().norm().item()))
                    v_ns.append(float(g[2].float().norm().item()))
                    if g.size(0) >= 4:
                        g_ns.append(float(g[3].float().norm().item()))
            if blk.vac_raw.grad is not None:
                vac_ns.append(float(blk.vac_raw.grad.float().norm().item()))
            vv = getattr(blk, "vac_vec", None)
            if vv is not None and vv.grad is not None:
                vv_ns.append(float(vv.grad.float().norm().item()))
            ha = getattr(blk, "hadamard_alpha", None)
            if ha is not None and ha.grad is not None:
                a_ns.append(float(ha.grad.float().norm().item()))
            bv = getattr(blk, "bilinear_v_gamma", None)
            if bv is not None and bv.grad is not None:
                bv_ns.append(float(bv.grad.float().norm().item()))
        row_s: dict[str, Any] = {
            "loss": round(float(loss.item()), 4),
            "q_grad_mean": round(sum(q_ns) / max(1, len(q_ns)), 6),
            "k_grad_mean": round(sum(k_ns) / max(1, len(k_ns)), 6),
            "v_grad_mean": round(sum(v_ns) / max(1, len(v_ns)), 6),
            "vac_raw_grad_mean": round(sum(vac_ns) / max(1, len(vac_ns)), 6),
        }
        if vv_ns:
            row_s["vac_vec_grad_mean"] = round(sum(vv_ns) / len(vv_ns), 6)
        if g_ns:
            row_s["g_grad_mean"] = round(sum(g_ns) / len(g_ns), 6)
        if a_ns:
            row_s["hadamard_alpha_grad_mean"] = round(sum(a_ns) / len(a_ns), 6)
        if bv_ns:
            row_s["bilinear_v_gamma_grad_mean"] = round(sum(bv_ns) / len(bv_ns), 6)
        for sk in ("canon_a", "canon_bq", "canon_bk", "canon_bv", "canon_c"):
            vals = [float(getattr(model.blocks[str(i)], sk).weight.grad.float().norm().item()) for i in range(int(model.cfg.num_layers)) if getattr(model.blocks[str(i)], sk, None) is not None and getattr(model.blocks[str(i)], sk).weight.grad is not None]
            if vals:
                row_s[f"{sk}_grad_mean"] = round(sum(vals) / len(vals), 6)
        cd_ns = [float(model.blocks[str(i)].mlp.canon_d.weight.grad.float().norm().item()) for i in range(int(model.cfg.num_layers)) if getattr(model.blocks[str(i)].mlp, "canon_d", None) is not None and model.blocks[str(i)].mlp.canon_d.weight.grad is not None]
        if cd_ns:
            row_s["canon_d_grad_mean"] = round(sum(cd_ns) / len(cd_ns), 6)
        for gk in ("w1", "w2", "bias"):
            gv = [float(getattr(model.blocks[str(i)].g1_attn_gate, gk).grad.float().norm().item()) for i in range(int(model.cfg.num_layers)) if getattr(model.blocks[str(i)], "g1_attn_gate", None) is not None and getattr(model.blocks[str(i)].g1_attn_gate, gk).grad is not None]
            if gv:
                row_s[f"g1_{gk}_grad_mean"] = round(sum(gv) / len(gv), 6)
        rf_ns = [float(model.blocks[str(i)].resformer_v0_logit.grad.float().norm().item()) for i in range(int(model.cfg.num_layers)) if getattr(model.blocks[str(i)], "resformer_v0_logit", None) is not None and model.blocks[str(i)].resformer_v0_logit.grad is not None]
        if rf_ns:
            row_s["resformer_v0_grad_mean"] = round(sum(rf_ns) / len(rf_ns), 6)
        ro_sp = getattr(getattr(model, "readout", None), "sharpness_proj", None)
        if ro_sp is not None and ro_sp.weight.grad is not None:
            row_s["sharpness_w_grad"] = round(float(ro_sp.weight.grad.float().norm().item()), 6)
            row_s["sharpness_b_grad"] = round(float(ro_sp.bias.grad.float().norm().item()), 6)
        sp_t = getattr(model, "sparse_table", None)
        if sp_t is not None and getattr(sp_t, "engram_proj_e0", None) is not None:
            for en_k in ("engram_proj_e0", "engram_proj_e2", "engram_proj_e7"):
                p_e = getattr(sp_t, en_k).weight
                if p_e.grad is not None:
                    row_s[f"{en_k}_grad"] = round(float(p_e.grad.float().norm().item()), 6)
        cp_h = getattr(model, "copy_head", None)
        if cp_h is not None:
            for ck_nm in ("canon_cq", "canon_ck"):
                cm = getattr(cp_h, ck_nm, None)
                if cm is not None and cm.weight.grad is not None:
                    row_s[f"{ck_nm}_grad"] = round(float(cm.weight.grad.float().norm().item()), 6)
            if getattr(cp_h, "walsh_a_raw", None) is not None and cp_h.walsh_a_raw.grad is not None:
                row_s["walsh_a_grad"] = round(float(cp_h.walsh_a_raw.grad.float().norm().item()), 6)
            if cp_h.copy_gate_bias.grad is not None:
                row_s["copy_gate_bias_grad"] = round(float(cp_h.copy_gate_bias.grad.float().norm().item()), 6)
            cs_b = getattr(cp_h, "copy_split_bias", None)
            if cs_b is not None and cs_b.grad is not None:
                row_s["copy_split_bias_grad"] = round(float(cs_b.grad.float().norm().item()), 6)
            q_p = cp_h.q_copy_proj.weight if hasattr(cp_h.q_copy_proj, "weight") else cp_h.q_copy_proj
            k_p = cp_h.k_copy_proj.weight if hasattr(cp_h.k_copy_proj, "weight") else cp_h.k_copy_proj
            if q_p.grad is not None:
                row_s["copy_q_grad_norm"] = round(float(q_p.grad.float().norm().item()), 6)
            if k_p.grad is not None:
                row_s["copy_k_grad_norm"] = round(float(k_p.grad.float().norm().item()), 6)
        sp_t = getattr(model, "sparse_table", None)
        if sp_t is not None:
            if isinstance(sp_t, AtgEngramL2FourOrderSparseTable):
                for nm_l in ("bi", "tri", "4g", "skip"):
                    lp = getattr(sp_t, f"in_lambda_{nm_l}")
                    if lp.grad is not None:
                        row_s[f"sparse_in_lambda_{nm_l}_grad"] = round(float(lp.grad.abs().item()), 6)
                if sp_t.gate_proj_x0.weight.grad is not None:
                    row_s["sparse_gate_x0_w_grad"] = round(float(sp_t.gate_proj_x0.weight.grad.float().norm().item()), 6)
                if sp_t.gate_proj_l2.weight.grad is not None:
                    row_s["sparse_gate_l2_w_grad"] = round(float(sp_t.gate_proj_l2.weight.grad.float().norm().item()), 6)
                if getattr(sp_t, "canon_e0", None) is not None and sp_t.canon_e0.weight.grad is not None:
                    row_s["canon_e0_grad_norm"] = round(float(sp_t.canon_e0.weight.grad.float().norm().item()), 6)
                if getattr(sp_t, "canon_e", None) is not None and sp_t.canon_e.weight.grad is not None:
                    row_s["canon_e_grad_norm"] = round(float(sp_t.canon_e.weight.grad.float().norm().item()), 6)
            elif isinstance(sp_t, AtgUncappedSplitGatedSparseTable):
                if sp_t.in_lambda_bi.grad is not None:
                    row_s["sparse_in_lambda_bi_grad"] = round(float(sp_t.in_lambda_bi.grad.abs().item()), 6)
                if sp_t.in_lambda_tri.grad is not None:
                    row_s["sparse_in_lambda_tri_grad"] = round(float(sp_t.in_lambda_tri.grad.abs().item()), 6)
                if sp_t.gate_proj.weight.grad is not None:
                    row_s["sparse_gate_w_grad"] = round(float(sp_t.gate_proj.weight.grad.float().norm().item()), 6)
            elif sp_t.in_lambda.grad is not None:
                row_s["sparse_in_lambda_grad"] = round(float(sp_t.in_lambda.grad.abs().item()), 6)
            sp_st = sp_t.apply_pending_step(1.0)
            row_s["sparse_unique_rows"] = int(sp_st["unique_rows"])
            row_s["sparse_nonzero_upd_frac"] = round(float(sp_st["nonzero_upd_frac"]), 5)
        stats[f"step{step_k}"] = row_s
        opt.step(lr_mult=1.0)
    return stats


__all__ = [
    "ATG_MUDD_DYN_SCALE",
    "ATG_MUDD_HIDDEN_DIM",
    "AtgMuddSkip",
    "AtgTiedHomodynePlusReadout",
    "check_real_kernel_parity",
    "measure_mudd_rms_ratios",
    "measure_qk_grad_norms",
    "profile_atg_one_step_cuda",
]
