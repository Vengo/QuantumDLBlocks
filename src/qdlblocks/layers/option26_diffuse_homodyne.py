"""Arm A Non-Normalized Low-Rank Diffuse Kraus Readout Bath on `2b_r1_homodyne_plus`.

When to Use This Building Block:
- Use `Option26DiffuseHomodynePlusReadout` (`diffuse_homodyne_plus`, Arm A) to reduce
  Option 2.6's `Ranks > 50` / `Ranks > 1000` validation tail over-sharpening while keeping
  flat `V = 50,257` (`V_pad = 50,304`) tied homodyne readout throughput (`>= 28k tok/s`).
- Alongside `BeamToKetReadoutCompressor` (`|psi_sharp>`), extracts the orthogonal
  complementary beam `|psi_diff>` from the Layer-5 `r = 2` bundle, projects it and
  `w_vocab` via non-normalized Stiefel matrices `U_diff, V_diff in St(2*D, r_diff)` with
  variance-matched `sqrt(2*D / r_diff)` scaling, routes per-token `lambda_diff(t)` in
  `[lambda_min, lambda_max] = [0.05, 0.35]` from `1 - Tr(rho_t^2)`, floors `vac_sq >= 0.05`,
  and evaluates exact `S2` (`u^8`) CE via `option26_s2_diffuse_triton`.

Why It Was Built & Compliance Provenance (`Option 2.6` Tail Arm A / Rules 1-9 / Gate G4):
- Rule-9 R4 compliant: `_FastS2DiffuseFlatCEFn.forward` packs saved tensors into `9 <= 10`
  tensors and uses a single slice loop in forward and backward (recomputing rank-`r_diff`
  `sc_diff` in backward to save `1.535 GiB` VRAM).
- 100% `pure_quantum` compliant (`0` `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`/`complex64`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn

from ..kernels.option26_readout_triton import (
    OP26_RO_VALID_VOCAB,
    align_vocab_size,
    fast_pack_vocab_padded_bf16,
)
from ..kernels.option26_s2_diffuse_triton import (
    OP26_S2D_DIFF_RAMP_EPS,
    OP26_S2D_FLOOR,
    OP26_S2D_FOCK_SCALE,
    OP26_S2D_IGNORE_INDEX,
    OP26_S2D_NEG_CUTOFF,
    OP26_S2D_RAMP_EPS,
    OP26_S2D_SAFE_DIV,
    OP26_S2D_UP_SWITCH,
    Op26S2DiffuseParams,
    can_use_s2_diffuse_triton,
    fallback_s2_diffuse_u8_ce_bwd,
    fallback_s2_diffuse_u8_ce_fwd,
    triton_s2_diffuse_u8_ce_bwd,
    triton_s2_diffuse_u8_ce_fwd,
)
from .option25_purified_highway import alg_ramp, init_real_ortho_2d, rational_sigmoid_01
from .option26_a2s2_readout import (
    OP26_A2_COINC_INIT_RAW,
    OP26_A2_COINC_MAX,
    OP26_A2_LO_DETUNE_MAX,
    OP26_A2_SLICE_TOKENS,
    OP26_A2_VAC_DIM,
)
from .option26_fast_readouts import BeamToKetReadoutCompressor
from .wave110_cuda_primitives import (
    W110_CUDA_BETA_FLOOR_FRAC,
    W110_CUDA_BETA_MAX,
    W110_CUDA_BETA_SLOPE,
    compute_capped_beta_eff_torch,
    positive_povm_weights_torch,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
OP26_DIFF_SLICE_TOKENS: int = OP26_A2_SLICE_TOKENS
OP26_DIFF_R_DEFAULT: int = 32
OP26_DIFF_LAM_MIN_DEFAULT: float = 0.05
OP26_DIFF_LAM_MAX_DEFAULT: float = 0.35
OP26_DIFF_VAC_FLOOR_DEFAULT: float = 0.05
OP26_DIFF_VAC_PROJ_INIT_STD: float = 0.02
OP26_DIFF_ALPHA_QUAD_INIT: float = 0.50
OP26_DIFF_LAM_BIAS_INIT: float = -0.50
OP26_DIFF_LAM_BASE_GAIN: float = 4.0
OP26_DIFF_EPS_NORM: float = 1.0e-7
OP26_DIFF_EPS_GRAM: float = 1.0e-12


@dataclass(frozen=True)
class Option26DiffuseHomodynePlusConfig:
    """Configuration for `Option26DiffuseHomodynePlusReadout` (`<= 8` init args compliance)."""

    d_model: int = 512
    num_heads: int = 8
    rank: int = 2
    valid_vocab_size: int = OP26_RO_VALID_VOCAB
    padded_vocab_size: int | None = None
    r_diff: int = OP26_DIFF_R_DEFAULT
    lambda_min: float = OP26_DIFF_LAM_MIN_DEFAULT
    lambda_max: float = OP26_DIFF_LAM_MAX_DEFAULT
    vac_proj_floor: float = OP26_DIFF_VAC_FLOOR_DEFAULT
    alpha_quad_init: float = OP26_DIFF_ALPHA_QUAD_INIT
    slice_tokens: int = OP26_DIFF_SLICE_TOKENS
    save_scores_bf16: bool = True
    quadrature_init: bool = True

    def __post_init__(self) -> None:
        if int(self.d_model) < 1 or int(self.num_heads) < 1 or (int(self.d_model) % int(self.num_heads)) != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by num_heads={self.num_heads}")
        if int(self.rank) < 1:
            raise ValueError(f"rank must be >= 1, got {self.rank}")
        if int(self.r_diff) < 1:
            raise ValueError(f"r_diff must be >= 1, got {self.r_diff}")
        if not (0.0 <= float(self.lambda_min) <= float(self.lambda_max) <= 1.0):
            raise ValueError(
                f"Expected 0 <= lambda_min <= lambda_max <= 1, got ({self.lambda_min}, {self.lambda_max})"
            )
        if float(self.vac_proj_floor) < 0.0:
            raise ValueError(f"vac_proj_floor must be >= 0, got {self.vac_proj_floor}")
        if int(self.valid_vocab_size) < 1:
            raise ValueError(f"valid_vocab_size must be >= 1, got {self.valid_vocab_size}")
        if self.padded_vocab_size is not None and int(self.padded_vocab_size) < int(self.valid_vocab_size):
            raise ValueError(
                f"padded_vocab_size={self.padded_vocab_size} < valid_vocab_size={self.valid_vocab_size}"
            )


@dataclass(frozen=True)
class _S2DiffuseFlatCEMeta:
    """Metadata bundle for `_FastS2DiffuseFlatCEFn` autograd (`<= 8` args)."""

    slice_tokens: int
    valid_vocab: int
    d_ri: int
    r_diff: int
    save_scores_bf16: bool
    bf16_grad_w_accum: bool


class _FastS2DiffuseFlatCEFn(torch.autograd.Function):
    """Chunked flat `V_pad = 50,304` diffuse `S2` (`u^8`) CE (`<= 10` saved tensors, Rule 9 R4)."""

    @staticmethod
    def forward(
        ctx: Any,
        zq_cat: Tensor,
        w_vocab: Tensor,
        p_vocab: Tensor,
        ctrl_3xn: Tensor,
        sp_1d: Tensor,
        targets_flat: Tensor,
        meta: _S2DiffuseFlatCEMeta,
    ) -> Tensor:
        n_tok = int(zq_cat.size(0))
        v_pad = int(w_vocab.size(0))
        v_val = int(meta.valid_vocab)
        d_ri = int(meta.d_ri)
        slice_sz = max(1, int(meta.slice_tokens))
        dev = zq_cat.device
        orig_w_dt = w_vocab.dtype
        orig_p_dt = p_vocab.dtype

        w_use = w_vocab.to(dtype=zq_cat.dtype)
        p_use = p_vocab.to(dtype=zq_cat.dtype)
        w_t = w_use.t()
        p_t = p_use.t()
        z_sharp = zq_cat[:, :d_ri]
        q_diff = zq_cat[:, d_ri:]

        ctrl_f = ctrl_3xn.float()
        s_f, d_f, lam_f = ctrl_f[0], ctrl_f[1], ctrl_f[2]
        sp_f = sp_1d.float()
        pw_f = sp_f[:v_val]
        g_f = sp_f[v_val]
        aq_f = sp_f[v_val + 1]

        params = Op26S2DiffuseParams(valid_vocab=v_val)
        use_triton = can_use_s2_diffuse_triton(zq_cat)

        z_all = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        i_all = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        iu_all = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        sc_cache = (
            torch.empty((n_tok, v_pad), device=dev, dtype=zq_cat.dtype)
            if meta.save_scores_bf16
            else zq_cat.new_empty((0,))
        )
        total_nll = zq_cat.new_zeros((), dtype=torch.float32)
        valid_cnt = zq_cat.new_zeros((), dtype=torch.int64)

        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            sc_sharp_s = torch.mm(z_sharp[s0:s1], w_t)
            sc_diff_s = torch.mm(q_diff[s0:s1], p_t)
            if meta.save_scores_bf16:
                sc_cache[s0:s1] = sc_sharp_s
            ctrl_s = (s_f[s0:s1], d_f[s0:s1], lam_f[s0:s1], g_f, aq_f)
            if use_triton:
                nll_s, cnt_s, z_s, i_s, iu_s = triton_s2_diffuse_u8_ce_fwd(
                    sc_sharp_s, sc_diff_s, pw_f, ctrl_s, targets_flat[s0:s1], params
                )
            else:
                nll_s, cnt_s, z_s, i_s, iu_s = fallback_s2_diffuse_u8_ce_fwd(
                    sc_sharp_s, sc_diff_s, pw_f, ctrl_s, targets_flat[s0:s1], params
                )
            z_all[s0:s1], i_all[s0:s1], iu_all[s0:s1] = z_s, i_s, iu_s
            total_nll = total_nll + nll_s
            valid_cnt = valid_cnt + cnt_s

        denom = torch.maximum(valid_cnt.float(), zq_cat.new_ones((), dtype=torch.float32))
        stats_3xn = torch.stack((z_all, i_all, iu_all), dim=0)
        # 9 saved tensors <= 10 (Rule 9 R4 compliant)
        ctx.save_for_backward(zq_cat, w_use, p_use, ctrl_f, sp_f, targets_flat, denom, stats_3xn, sc_cache)
        ctx.meta = meta
        ctx.orig_w_dtype = orig_w_dt
        ctx.orig_p_dtype = orig_p_dt
        return total_nll / denom

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor | None, ...]:
        zq_cat, w_use, p_use, ctrl_f, sp_f, targets_flat, denom, stats_3xn, sc_cache = ctx.saved_tensors
        meta: _S2DiffuseFlatCEMeta = ctx.meta
        n_tok = int(zq_cat.size(0))
        d_ri = int(meta.d_ri)
        v_pad = int(w_use.size(0))
        v_val = int(meta.valid_vocab)
        slice_sz = max(1, int(meta.slice_tokens))

        need_zq = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_p = bool(ctx.needs_input_grad[2])
        need_ctrl = bool(ctx.needs_input_grad[3])
        need_sp = bool(ctx.needs_input_grad[4])

        z_sharp = zq_cat[:, :d_ri]
        q_diff = zq_cat[:, d_ri:]
        s_f, d_f, lam_f = ctrl_f[0], ctrl_f[1], ctrl_f[2]
        pw_f = sp_f[:v_val]
        g_f = sp_f[v_val]
        aq_f = sp_f[v_val + 1]
        z_all, i_all, iu_all = stats_3xn[0], stats_3xn[1], stats_3xn[2]

        grad_per_tok = grad_output.float() / denom
        grad_zq = torch.empty_like(zq_cat) if need_zq else None
        gw_dt = w_use.dtype if (meta.bf16_grad_w_accum and w_use.dtype == torch.bfloat16) else torch.float32
        grad_w = torch.zeros((v_pad, d_ri), device=w_use.device, dtype=gw_dt) if need_w else None
        grad_p = torch.zeros((v_pad, meta.r_diff), device=p_use.device, dtype=torch.float32) if need_p else None
        grad_s = torch.zeros_like(s_f)
        grad_d = torch.zeros_like(d_f)
        grad_lam = torch.zeros_like(lam_f)
        grad_g = torch.zeros((), device=g_f.device, dtype=torch.float32)
        grad_aq = torch.zeros((), device=aq_f.device, dtype=torch.float32)
        grad_pw = torch.zeros_like(pw_f)

        params = Op26S2DiffuseParams(valid_vocab=v_val)
        use_triton = can_use_s2_diffuse_triton(zq_cat)
        w_t = w_use.t()
        p_t = p_use.t()

        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            z_s = z_sharp[s0:s1]
            q_s = q_diff[s0:s1]
            sc_sharp_s = sc_cache[s0:s1] if meta.save_scores_bf16 else torch.mm(z_s, w_t)
            sc_diff_s = torch.mm(q_s, p_t)
            ctrl_t = (s_f[s0:s1], d_f[s0:s1], lam_f[s0:s1], g_f, aq_f, targets_flat[s0:s1])
            stats = (z_all[s0:s1], i_all[s0:s1], iu_all[s0:s1], grad_per_tok)
            if use_triton:
                d_sharp_s, d_diff_s = triton_s2_diffuse_u8_ce_bwd(
                    sc_sharp_s,
                    sc_diff_s,
                    pw_f,
                    ctrl_t,
                    stats,
                    (grad_s[s0:s1], grad_d[s0:s1], grad_lam[s0:s1], grad_g, grad_aq, grad_pw),
                    (need_ctrl, need_ctrl, need_ctrl, need_sp, need_sp, need_sp),
                    params,
                )
            else:
                d_sharp_s, d_diff_s, gs_s, gd_s, glam_s, gg_s, gaq_s, gpw_s = fallback_s2_diffuse_u8_ce_bwd(
                    sc_sharp_s, sc_diff_s, pw_f, ctrl_t, stats, params
                )
                if need_ctrl:
                    grad_s[s0:s1] = gs_s
                    grad_d[s0:s1] = gd_s
                    grad_lam[s0:s1] = glam_s
                if need_sp:
                    grad_g.add_(gg_s)
                    grad_aq.add_(gaq_s)
                    grad_pw.add_(gpw_s)

            if grad_zq is not None:
                grad_zq[s0:s1, :d_ri] = torch.mm(d_sharp_s, w_use)
                grad_zq[s0:s1, d_ri:] = torch.mm(d_diff_s, p_use)
            if grad_w is not None:
                if gw_dt == w_use.dtype:
                    grad_w.addmm_(d_sharp_s.t(), z_s)
                else:
                    grad_w.add_(torch.mm(d_sharp_s.t(), z_s).float())
            if grad_p is not None:
                grad_p.addmm_(d_diff_s.t().float(), q_s.float())

        grad_ctrl = torch.stack((grad_s, grad_d, grad_lam), dim=0) if need_ctrl else None
        grad_sp = torch.cat((grad_pw, grad_g.unsqueeze(0), grad_aq.unsqueeze(0)), dim=0) if need_sp else None
        return (
            grad_zq,
            grad_w.to(dtype=ctx.orig_w_dtype) if grad_w is not None else None,
            grad_p.to(dtype=ctx.orig_p_dtype) if grad_p is not None else None,
            grad_ctrl,
            grad_sp,
            None,
            None,
        )


def _s2_diffuse_slice_eval_eager(
    z_s: Tensor,
    w_t_pad: Tensor,
    q_s: Tensor,
    p_t_pad: Tensor,
    t_s: Tensor,
    ctrl_tuple: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute exact per-token NLL, 1-based rank, top-1 hits, and valid mask for one slice."""
    s_s, d_s, lam_s, gamma_c, alpha_quad, povm_w = ctrl_tuple
    v_val = int(povm_w.size(0))
    c_s = torch.mm(z_s, w_t_pad)[:, :v_val].float()
    c_d = torch.mm(q_s, p_t_pad)[:, :v_val].float()
    diff_eps_sq = OP26_S2D_DIFF_RAMP_EPS * OP26_S2D_DIFF_RAMP_EPS
    rad_d = torch.sqrt(c_d * c_d + diff_eps_sq)
    c_d_ramp = 0.5 * (c_d + rad_d)
    g_diff = c_d + alpha_quad.float() * (c_d_ramp * c_d_ramp)
    lam_col = lam_s.float().unsqueeze(-1)
    r_raw = (1.0 - lam_col) * c_s + lam_col * g_diff

    r_eff = r_raw + gamma_c.float() * (r_raw * r_raw * r_raw)
    u = 1.0 + OP26_S2D_FOCK_SCALE * (s_s.float().unsqueeze(-1) * r_eff - d_s.float().unsqueeze(-1))
    rad = torch.sqrt(u * u + OP26_S2D_RAMP_EPS)
    up = torch.where(u >= OP26_S2D_NEG_CUTOFF, 0.5 * (u + rad), u.new_zeros(()))
    up_max = up.amax(dim=-1)
    inv_u = 1.0 / torch.where(up_max > OP26_S2D_UP_SWITCH, up_max, up_max.new_ones(()))
    u_s = up * inv_u.unsqueeze(-1)
    u2 = u_s * u_s
    u4 = u2 * u2
    phi_s = u4 * u4
    iu2 = inv_u * inv_u
    iu4 = iu2 * iu2
    iu8 = iu4 * iu4
    intens = povm_w.float().unsqueeze(0) * phi_s + OP26_S2D_FLOOR * iu8.unsqueeze(-1)
    z_sum = torch.maximum(intens.sum(dim=-1), intens.new_full((), OP26_S2D_SAFE_DIV))

    t_l = t_s.to(torch.long)
    valid = (t_l != OP26_S2D_IGNORE_INDEX) & (t_l >= 0) & (t_l < v_val)
    safe_t = torch.where(valid, t_l, t_l.new_zeros(()))
    u_y = u.gather(dim=-1, index=safe_t.unsqueeze(-1)).squeeze(-1)
    rad_y = torch.sqrt(u_y * u_y + OP26_S2D_RAMP_EPS)
    up_y = torch.where(
        u_y >= 0.0,
        0.5 * (u_y + rad_y),
        0.5 * OP26_S2D_RAMP_EPS / torch.maximum(rad_y + u_y.abs(), u_y.new_full((), OP26_S2D_SAFE_DIV)),
    )
    us_y = up_y * inv_u
    uy2 = us_y * us_y
    uy4 = uy2 * uy2
    wp_y = povm_w.float().gather(dim=0, index=safe_t)
    i_tgt = torch.maximum(wp_y * (uy4 * uy4) + OP26_S2D_FLOOR * iu8, z_sum.new_full((), OP26_S2D_SAFE_DIV))
    nll_tok = torch.where(valid, torch.log(z_sum) - torch.log(i_tgt), z_sum.new_zeros(()))
    rank_tok = (intens > i_tgt.unsqueeze(-1)).sum(dim=-1, dtype=torch.int64) + 1
    hits_s = ((intens.argmax(dim=-1) == safe_t) & valid).sum(dtype=torch.int64)
    return nll_tok, rank_tok, hits_s, valid


_s2_diffuse_slice_eval_compiled = torch.compile(_s2_diffuse_slice_eval_eager, dynamic=False)


def _resolve_diffuse_cfg(
    cfg: Option26DiffuseHomodynePlusConfig | int | None,
    num_heads: int | None,
    rank: int | None,
    valid_vocab_size: int | None,
    slice_tokens: int | None,
    quadrature_init: bool | None,
    d_model: int | None,
) -> Option26DiffuseHomodynePlusConfig:
    """Resolve `Option26DiffuseHomodynePlusConfig` from config or positional/kw overrides (`<= 8` args)."""
    if isinstance(cfg, Option26DiffuseHomodynePlusConfig):
        base = cfg
    else:
        base = Option26DiffuseHomodynePlusConfig(
            d_model=int(cfg) if isinstance(cfg, int) else 512,
        )
    return Option26DiffuseHomodynePlusConfig(
        d_model=int(d_model) if d_model is not None else base.d_model,
        num_heads=int(num_heads) if num_heads is not None else base.num_heads,
        rank=int(rank) if rank is not None else base.rank,
        valid_vocab_size=int(valid_vocab_size) if valid_vocab_size is not None else base.valid_vocab_size,
        padded_vocab_size=base.padded_vocab_size,
        r_diff=base.r_diff,
        lambda_min=base.lambda_min,
        lambda_max=base.lambda_max,
        vac_proj_floor=base.vac_proj_floor,
        alpha_quad_init=base.alpha_quad_init,
        slice_tokens=int(slice_tokens) if slice_tokens is not None else base.slice_tokens,
        save_scores_bf16=base.save_scores_bf16,
        quadrature_init=bool(quadrature_init) if quadrature_init is not None else base.quadrature_init,
    )


class Option26DiffuseHomodynePlusReadout(nn.Module):
    """Arm A readout: `2b_r1_homodyne_plus` + orthogonal `|psi_diff>` + non-normalized rank-32 Kraus bath."""

    def __init__(
        self,
        cfg: Option26DiffuseHomodynePlusConfig | int | None = None,
        num_heads: int | None = None,
        rank: int | None = None,
        valid_vocab_size: int | None = None,
        w_vocab_ref: Any = None,
        slice_tokens: int | None = None,
        quadrature_init: bool | None = None,
        *,
        d_model: int | None = None,
    ) -> None:
        super().__init__()
        resolved = _resolve_diffuse_cfg(
            cfg, num_heads, rank, valid_vocab_size, slice_tokens, quadrature_init, d_model
        )
        self.cfg = resolved
        self.d_model = int(resolved.d_model)
        self.num_heads = int(resolved.num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.rank = int(resolved.rank)
        self.d_ri = 2 * self.d_model
        self.r_diff = int(resolved.r_diff)
        self.valid_vocab_size = int(resolved.valid_vocab_size)
        self.padded_vocab_size = (
            int(resolved.padded_vocab_size)
            if resolved.padded_vocab_size is not None
            else align_vocab_size(self.valid_vocab_size)
        )
        self.lambda_min = float(resolved.lambda_min)
        self.lambda_max = float(resolved.lambda_max)
        self.vac_proj_floor = float(resolved.vac_proj_floor)
        self.slice_tokens = int(resolved.slice_tokens)
        self.save_scores_bf16 = bool(resolved.save_scores_bf16)
        self.diff_scale = math.sqrt(float(self.d_ri) / float(self.r_diff))

        dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.compressor = BeamToKetReadoutCompressor(
            d_model=self.d_model,
            num_heads=self.num_heads,
            rank=self.rank,
            quadrature_init=bool(resolved.quadrature_init),
        )
        self.b_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.lo_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.coinc_raw = nn.Parameter(torch.tensor(OP26_A2_COINC_INIT_RAW, dtype=torch.float32))
        self.vac_proj = nn.Linear(self.d_ri, OP26_A2_VAC_DIM, bias=False, dtype=dt)
        self.lo_proj = nn.Linear(self.d_ri, 1, bias=False, dtype=dt)
        nn.init.normal_(self.vac_proj.weight, mean=0.0, std=OP26_DIFF_VAC_PROJ_INIT_STD)
        nn.init.zeros_(self.lo_proj.weight)
        self.povm_theta = nn.Parameter(torch.zeros((self.valid_vocab_size,), dtype=torch.float32))

        self.u_diff = nn.Parameter(init_real_ortho_2d(self.d_ri, self.r_diff, torch.float32))
        self.v_diff = nn.Parameter(init_real_ortho_2d(self.d_ri, self.r_diff, torch.float32))
        self.lam_bias = nn.Parameter(torch.tensor(OP26_DIFF_LAM_BIAS_INIT, dtype=torch.float32))
        self.lam_gain_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.alpha_quad_raw = nn.Parameter(torch.tensor(float(resolved.alpha_quad_init), dtype=torch.float32))

        # Store optional external vocab/embed reference without double-registering child nn.Module params.
        self._w_vocab_ref_box: tuple[Any, ...] = (w_vocab_ref,) if w_vocab_ref is not None else ()
        self._eval_w_vocab: Tensor | None = None
        self._eval_p_vocab: Tensor | None = None
        self._eval_povm_w: Tensor | None = None
        self._last_lam_t: Tensor | None = None
        self._last_vac_sq_t: Tensor | None = None

    def _resolve_w_vocab(self, embed: Any, target_dtype: torch.dtype) -> Tensor:
        src = embed if embed is not None else (self._w_vocab_ref_box[0] if self._w_vocab_ref_box else None)
        if src is None:
            raise ValueError("Option26DiffuseHomodynePlusReadout requires `embed` or `w_vocab_ref`.")
        if isinstance(src, Tensor):
            w_t = src.to(dtype=target_dtype)
            if int(w_t.size(0)) == self.padded_vocab_size:
                return w_t
            if int(w_t.size(0)) < self.valid_vocab_size:
                raise ValueError(f"w_vocab_ref rows {w_t.size(0)} < valid_vocab_size {self.valid_vocab_size}")
            out = w_t.new_zeros((self.padded_vocab_size, self.d_ri))
            out[: self.valid_vocab_size] = w_t[: self.valid_vocab_size]
            return out
        return fast_pack_vocab_padded_bf16(
            src.psi_re, src.psi_im, self.valid_vocab_size, self.padded_vocab_size, target_dtype=target_dtype
        )

    def _compute_complement_weights(self) -> tuple[Tensor, Tensor]:
        wr = self.compressor.h_ro_re.float()
        wi = self.compressor.h_ro_im.float()
        if self.rank == 2:
            wr_p = torch.stack((-wr[:, 1], wr[:, 0]), dim=1)
            wi_p = torch.stack((wi[:, 1], -wi[:, 0]), dim=1)
            return wr_p, wi_p
        w_cand = wr.new_zeros((self.num_heads, self.rank))
        w_cand[:, 1:] = 1.0 / math.sqrt(float(max(1, self.rank - 1)))
        wn_sq = (wr * wr + wi * wi).sum(dim=-1, keepdim=True) + OP26_DIFF_EPS_GRAM
        dot_r = (wr * w_cand).sum(dim=-1, keepdim=True) / wn_sq
        dot_i = (-wi * w_cand).sum(dim=-1, keepdim=True) / wn_sq
        wr_p = w_cand - (dot_r * wr - dot_i * wi)
        wi_p = -(dot_r * wi + dot_i * wr)
        return wr_p, wi_p

    def _extract_diffuse_beam_and_lambda(self, x_beam: Tensor, z_sharp: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Extract `fp32` `|psi_diff>` (Gram-Schmidt orthogonal to `|psi_sharp>`) and purity-routed `lambda_diff(t)`."""
        x_f = x_beam.reshape(-1, self.rank, self.d_ri).float()
        n_tok = int(x_f.size(0))
        pr = x_f[..., : self.d_model]
        pi = x_f[..., self.d_model :]

        g_re = torch.bmm(pr, pr.transpose(-1, -2)) + torch.bmm(pi, pi.transpose(-1, -2))
        g_im = torch.bmm(pr, pi.transpose(-1, -2)) - torch.bmm(pi, pr.transpose(-1, -2))
        tr_g = g_re.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        tr_g2 = (g_re.square() + g_im.square()).sum(dim=(-2, -1))
        purity_t = tr_g2 / (tr_g.square() + OP26_DIFF_EPS_GRAM)

        center = 0.5 * (1.0 - 1.0 / float(max(2, self.rank)))
        gain = OP26_DIFF_LAM_BASE_GAIN + alg_ramp(self.lam_gain_raw.float(), OP26_S2D_DIFF_RAMP_EPS)
        u_lam = gain * ((1.0 - purity_t) - center) + self.lam_bias.float()
        lam_row = self.lambda_min + (self.lambda_max - self.lambda_min) * rational_sigmoid_01(u_lam)

        if self.rank == 1:
            return z_sharp.new_zeros((n_tok, self.d_ri), dtype=torch.float32), lam_row, purity_t

        xr = pr.view(n_tok, self.rank, self.num_heads, self.head_dim)
        xi = pi.view(n_tok, self.rank, self.num_heads, self.head_dim)
        wr_p, wi_p = self._compute_complement_weights()
        wr_v = wr_p.transpose(0, 1).view(1, self.rank, self.num_heads, 1)
        wi_v = wi_p.transpose(0, 1).view(1, self.rank, self.num_heads, 1)
        k2_r = (wr_v * xr - wi_v * xi).sum(dim=1).reshape(n_tok, self.d_model)
        k2_i = (wr_v * xi + wi_v * xr).sum(dim=1).reshape(n_tok, self.d_model)

        zf = z_sharp.float()
        zr_s, zi_s = zf[:, : self.d_model], zf[:, self.d_model :]
        zs_sq = zr_s.square().sum(dim=-1, keepdim=True) + zi_s.square().sum(dim=-1, keepdim=True) + OP26_DIFF_EPS_GRAM
        dot_re = (zr_s * k2_r + zi_s * k2_i).sum(dim=-1, keepdim=True) / zs_sq
        dot_im = (zr_s * k2_i - zi_s * k2_r).sum(dim=-1, keepdim=True) / zs_sq
        perp_r = k2_r - (dot_re * zr_s - dot_im * zi_s)
        perp_i = k2_i - (dot_re * zi_s + dot_im * zr_s)
        perp = torch.cat((perp_r, perp_i), dim=-1)
        psi_diff = perp * torch.rsqrt(perp.square().sum(dim=-1, keepdim=True) + OP26_DIFF_EPS_NORM)
        return psi_diff, lam_row, purity_t

    def _compute_ctrl_and_scalars(
        self, z_sharp: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        beta_eff = compute_capped_beta_eff_torch(
            self.b_raw, self.d_ri, W110_CUDA_BETA_FLOOR_FRAC, W110_CUDA_BETA_SLOPE, W110_CUDA_BETA_MAX
        )
        zp = z_sharp.to(self.vac_proj.weight.dtype)
        vac_amp = self.vac_proj(zp).float()
        vac_sq = self.vac_proj_floor + (vac_amp * vac_amp).sum(dim=-1)
        s_row = beta_eff * torch.rsqrt(1.0 + vac_sq)
        lo_raw = self.lo_proj(zp).float().squeeze(-1) + self.lo_bias.float()
        d_row = OP26_A2_LO_DETUNE_MAX * (lo_raw * torch.rsqrt(1.0 + lo_raw * lo_raw))
        g_r = self.coinc_raw.float()
        gamma_c = OP26_A2_COINC_MAX * ((g_r * g_r) / (1.0 + g_r * g_r))
        alpha_quad = alg_ramp(self.alpha_quad_raw.float(), OP26_S2D_DIFF_RAMP_EPS)
        povm_w = positive_povm_weights_torch(
            self.povm_theta, torch.ones((self.valid_vocab_size,), device=z_sharp.device, dtype=torch.float32)
        )
        return s_row, d_row, gamma_c, alpha_quad, povm_w, beta_eff, vac_sq

    def _project_diffuse_features(self, psi_diff: Tensor, w_vocab: Tensor, work_dt: torch.dtype) -> tuple[Tensor, Tensor]:
        """Project `w_vocab` and `psi_diff` into non-normalized `R^{r_diff}` with `sqrt(2*D/r_diff)` scaling."""
        p_vocab = torch.mm(w_vocab, self.u_diff.to(dtype=work_dt))
        q_diff = self.diff_scale * torch.mm(psi_diff.to(dtype=work_dt), self.v_diff.to(dtype=work_dt))
        return q_diff, p_vocab

    @torch.no_grad()
    def prepare_eval_cache(self, embed: Any = None) -> None:
        """Hoist padded `w_vocab`, non-normalized `p_vocab`, and `povm_w` once before eval."""
        dt = torch.bfloat16 if self.b_raw.is_cuda else torch.float32
        w_vocab = self._resolve_w_vocab(embed, target_dtype=dt)
        self._eval_w_vocab = w_vocab
        self._eval_p_vocab = torch.mm(w_vocab, self.u_diff.to(dtype=dt))
        self._eval_povm_w = positive_povm_weights_torch(
            self.povm_theta, torch.ones((self.valid_vocab_size,), device=self.povm_theta.device, dtype=torch.float32)
        )

    @torch.no_grad()
    def invalidate_eval_cache(self) -> None:
        """Clear cached eval tables after optimizer updates."""
        self._eval_w_vocab = None
        self._eval_p_vocab = None
        self._eval_povm_w = None

    def forward_loss(
        self, x_beam: Tensor, targets: Tensor, embed: Any = None
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute fused flat diffuse `S2` (`u^8`) CE loss returning `(loss, aux)`."""
        z_sharp = self.compressor(x_beam)
        work_dt = z_sharp.dtype
        w_vocab = self._resolve_w_vocab(embed, target_dtype=work_dt)
        psi_diff, lam_row, _ = self._extract_diffuse_beam_and_lambda(x_beam, z_sharp)
        q_diff, p_vocab = self._project_diffuse_features(psi_diff, w_vocab, work_dt)
        s_row, d_row, gamma_c, alpha_quad, povm_w, beta_eff, vac_sq = self._compute_ctrl_and_scalars(z_sharp)

        self._last_lam_t = lam_row.detach()
        self._last_vac_sq_t = vac_sq.detach()

        meta = _S2DiffuseFlatCEMeta(
            slice_tokens=self.slice_tokens,
            valid_vocab=self.valid_vocab_size,
            d_ri=self.d_ri,
            r_diff=self.r_diff,
            save_scores_bf16=self.save_scores_bf16,
            bf16_grad_w_accum=True,
        )
        zq_cat = torch.cat((z_sharp, q_diff), dim=-1)
        ctrl_3xn = torch.stack((s_row, d_row, lam_row), dim=0)
        sp_1d = torch.cat((povm_w, gamma_c.unsqueeze(0), alpha_quad.unsqueeze(0)), dim=0)
        loss = _FastS2DiffuseFlatCEFn.apply(zq_cat, w_vocab, p_vocab, ctrl_3xn, sp_1d, targets.reshape(-1), meta)
        return loss, {
            "readout_scale": beta_eff.detach(),
            "lambda_diff_mean": lam_row.detach().mean(),
            "vac_proj_mean": vac_sq.detach().mean(),
        }

    def forward(self, x_beam: Tensor, targets: Tensor, embed: Any = None) -> Tensor:
        """Compute scalar diffuse `S2` CE loss (M2 Contract wrapper around `forward_loss`)."""
        loss, _ = self.forward_loss(x_beam, targets, embed=embed)
        return loss

    @torch.no_grad()
    def _eval_nll_and_rank_tensors(
        self,
        x_beam: Tensor,
        targets_flat: Tensor,
        embed: Any = None,
        chunk_size: int | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        z_sharp = self.compressor(x_beam)
        work_dt = z_sharp.dtype
        dev = z_sharp.device
        w_vocab = self._eval_w_vocab
        p_vocab = self._eval_p_vocab
        if w_vocab is not None and p_vocab is not None and w_vocab.device == dev and p_vocab.device == dev:
            if w_vocab.dtype != work_dt:
                w_vocab = w_vocab.to(dtype=work_dt)
            if p_vocab.dtype != work_dt:
                p_vocab = torch.mm(w_vocab, self.u_diff.to(dtype=work_dt))
        else:
            w_vocab = self._resolve_w_vocab(embed, target_dtype=work_dt)
            p_vocab = torch.mm(w_vocab, self.u_diff.to(dtype=work_dt))
        w_t_pad = w_vocab.t()
        p_t_pad = p_vocab.t()

        psi_diff, lam_row, _ = self._extract_diffuse_beam_and_lambda(x_beam, z_sharp)
        q_diff = self.diff_scale * torch.mm(psi_diff.to(dtype=work_dt), self.v_diff.to(dtype=work_dt))
        s_row, d_row, gamma_c, alpha_quad, povm_live, _, vac_sq = self._compute_ctrl_and_scalars(z_sharp)
        povm_w = (
            self._eval_povm_w
            if (self._eval_povm_w is not None and self._eval_povm_w.device == dev)
            else povm_live
        )
        self._last_lam_t = lam_row.detach()
        self._last_vac_sq_t = vac_sq.detach()

        t_flat = targets_flat.reshape(-1)
        n_tok = int(z_sharp.size(0))
        step = max(1, int(chunk_size) if chunk_size is not None else self.slice_tokens)
        use_c = bool(z_sharp.is_cuda and torch._C._len_torch_dispatch_stack() == 0)
        nll_out = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        rank_out = torch.empty((n_tok,), device=dev, dtype=torch.int64)
        valid_out = torch.empty((n_tok,), device=dev, dtype=torch.bool)
        hits_acc = z_sharp.new_zeros((), dtype=torch.int64)

        for s0 in range(0, n_tok, step):
            s1 = min(n_tok, s0 + step)
            fn = _s2_diffuse_slice_eval_compiled if (use_c and (s1 - s0) == step) else _s2_diffuse_slice_eval_eager
            ctrl_s = (s_row[s0:s1], d_row[s0:s1], lam_row[s0:s1], gamma_c, alpha_quad, povm_w)
            nll_s, rk_s, h_s, val_s = fn(z_sharp[s0:s1], w_t_pad, q_diff[s0:s1], p_t_pad, t_flat[s0:s1], ctrl_s)
            nll_out[s0:s1] = nll_s
            rank_out[s0:s1] = rk_s
            valid_out[s0:s1] = val_s
            hits_acc = hits_acc + h_s
        return nll_out, rank_out, hits_acc, valid_out

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(
        self,
        x_beam: Tensor,
        targets: Tensor,
        embed: Any = None,
        chunk_size: int | None = None,
    ) -> tuple[float, float, int]:
        """Return `(nll_sum, top1_correct, total_valid_tokens)` matching `forward_loss` exactly."""
        nll_out, _, hits_acc, valid_out = self._eval_nll_and_rank_tensors(
            x_beam, targets.reshape(-1), embed=embed, chunk_size=chunk_size
        )
        return float(nll_out.sum().item()), float(hits_acc.item()), int(valid_out.sum().item())

    @torch.no_grad()
    def compute_exact_nll_and_rank(
        self,
        x_beam: Tensor,
        targets_flat: Tensor,
        chunk_size: int = OP26_DIFF_SLICE_TOKENS,
        embed: Any = None,
    ) -> tuple[Tensor, Tensor]:
        """Contract M1/M2: return `(nll_per_tok_fp32, ranks_1based_int64)` for 5-bucket calibration."""
        if not isinstance(chunk_size, int):
            embed = chunk_size
            chunk_size = OP26_DIFF_SLICE_TOKENS
        nll_out, rank_out, _, _ = self._eval_nll_and_rank_tensors(
            x_beam, targets_flat.reshape(-1), embed=embed, chunk_size=chunk_size
        )
        return nll_out, rank_out

    @torch.no_grad()
    def get_diffuse_telemetry(self) -> dict[str, float]:
        """Return `lambda_diff`, `vac_proj`, `alpha_quad`, and `U_diff/V_diff` Stiefel orthogonality telemetry."""
        eye_r = torch.eye(self.r_diff, device=self.u_diff.device, dtype=torch.float32)
        uf = self.u_diff.detach().float()
        vf = self.v_diff.detach().float()
        u_err = float((uf.t() @ uf - eye_r).norm().item())
        v_err = float((vf.t() @ vf - eye_r).norm().item())
        aq_val = float(alg_ramp(self.alpha_quad_raw.detach().float(), OP26_S2D_DIFF_RAMP_EPS).item())

        if self._last_lam_t is not None and self._last_lam_t.numel() > 0:
            lam_mean = float(self._last_lam_t.mean().item())
            lam_min = float(self._last_lam_t.amin().item())
            lam_max = float(self._last_lam_t.amax().item())
        else:
            lam_0 = float(
                (self.lambda_min + (self.lambda_max - self.lambda_min) * rational_sigmoid_01(self.lam_bias.detach().float())).item()
            )
            lam_mean, lam_min, lam_max = lam_0, lam_0, lam_0

        if self._last_vac_sq_t is not None and self._last_vac_sq_t.numel() > 0:
            vac_mean = float(self._last_vac_sq_t.mean().item())
            vac_min = float(self._last_vac_sq_t.amin().item())
        else:
            vac_mean, vac_min = self.vac_proj_floor, self.vac_proj_floor

        return {
            "lambda_diff_mean": lam_mean,
            "lambda_diff_min": lam_min,
            "lambda_diff_max": lam_max,
            "vac_proj_mean": vac_mean,
            "vac_proj_min": vac_min,
            "u_diff_orth_err": u_err,
            "v_diff_orth_err": v_err,
            "alpha_quad": aq_val,
        }


__all__ = [
    "OP26_DIFF_ALPHA_QUAD_INIT",
    "OP26_DIFF_LAM_MAX_DEFAULT",
    "OP26_DIFF_LAM_MIN_DEFAULT",
    "OP26_DIFF_R_DEFAULT",
    "OP26_DIFF_SLICE_TOKENS",
    "OP26_DIFF_VAC_FLOOR_DEFAULT",
    "Option26DiffuseHomodynePlusConfig",
    "Option26DiffuseHomodynePlusReadout",
]
