"""Systems-Optimized & Low-FLOP Pure-Quantum Readouts for Option 2.6.

When to Use This Building Block:
- Drop-in replacements for `Option25ChunkedFlatBornReadout` and `Option26BachHermitianReadout`
  designed to eliminate the `54%–67%` vocab-readout bottleneck measured in Option 2.6 Stage 1:
  1. `Option26FastChunkedFlatBornReadout` (Approach 1a): exact math parity with
     `Option25ChunkedFlatBornReadout`, adding `V_pad = 50,304` alignment, single-pass
     `fast_pack_vocab_padded_bf16`, fused Triton complex Born-CE, saved `(z_sum, i_tgt)`,
     and in-place `addmm_` `grad_w` accumulation.
  2. `Option26FastBachHermitianReadout` (Approach 1b): exact math parity with
     `Option26BachHermitianReadout`, adding `V_pad = 50,304`, fused Triton scalar Born-CE,
     and `save_scores_bf16=True` (`1.53 GiB`, eliminating the backward recompute GEMM).
  3. `Option26R1TiedComplexBornReadout` (Approach 2a): `r -> 1` learned beam compressor
     into `1x` tied complex Born (`2x` FLOP cut + `save_ov_bf16=True` no-recompute).
  4. `Option26R1TiedHomodyneBornReadout` (Approach 2b): `r -> 1` learned beam compressor
     into `1x` tied real homodyne Born with optional cubic coincidence `S2` (`4x` FLOP cut +
     `save_scores_bf16=True` no-recompute = `5.33x` fewer readout GEMM FLOPs).
  5. `Option26A2S2Readout` (Approaches 3a/3b/3c): exact two-stage hierarchical `A2+S2`
     homodyne Born readout (`8,192` head + `32 x 1,344` tail, pure-PyTorch zero-data-peek
     static partitioning) supporting `frontend in ("r1_ket", "bach_hermitian", "r1_tied")`.

Why It Was Built & Compliance Provenance (`Option 2.6 Readout Systems` / Rules 1-9 / Gate G4):
- Composes `option26_readout_triton` and `wave110_cuda_primitives` without mutating any
  frozen or verified Option 2.5 / Option 2.6 / Wave 114 files (`git diff --name-only` clean).
- 100% `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`/`complex64`-free.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..kernels.option26_readout_triton import (
    OP26_RO_EPS_BORN,
    OP26_RO_EPS_NORM,
    OP26_RO_EPS_RAMP,
    OP26_RO_IGNORE_INDEX,
    OP26_RO_PADDED_VOCAB,
    OP26_RO_VALID_VOCAB,
    Op26BornCEParams,
    align_vocab_size,
    can_use_readout_triton,
    fast_pack_vocab_padded_bf16,
    triton_born_ce_complex_bwd,
    triton_born_ce_complex_fwd,
    triton_born_ce_scalar_bwd,
    triton_born_ce_scalar_fwd,
)
from .option25_purified_highway import (
    OPTION25_CENTER_OFFSET,
    OPTION25_PURE_ALPHA_RAW_INIT,
    Option25PureQuantumNonlinearityStrategy,
    alg_ramp,
    init_real_ortho_2d,
)
from .option25_readout import _build_beam_complex_pair, _reduce_beam_complex_pair_grad
from .option26_readout import (
    OPTION26_BACH_DEFAULT_D_MODEL,
    OPTION26_BACH_PACKET_DIM,
    OPTION26_BACH_PROJ_DIM,
    OPTION26_BACH_VOCAB_INIT_STD,
)
from .option2_density_highway import build_isometric_mask_tensors, pack_hermitian_isometric_with_masks
from .option26_a2s2_readout import (
    A2S2Frontend,
    OP26_A2_CLUSTER_CAP as OP26_FAST_A2_CLUSTER_CAP,
    OP26_A2_HEAD_VOCAB as OP26_FAST_A2_HEAD_VOCAB,
    OP26_A2_NUM_CLUSTERS as OP26_FAST_A2_NUM_CLUSTERS,
    Option26A2S2Readout,
    build_static_a2s2_tables,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
OP26_FAST_SLICE_TOKENS: int = 2048
OP26_FAST_PAIR_MULT: int = 2
OP26_FAST_COINC_INIT_RAW: float = 0.25
OP26_FAST_COINC_MAX: float = 12.0


@dataclass(frozen=True)
class _FastComplexMeta:
    """Bundled non-tensor metadata for `_FastComplexBornCEFn` (`<= 8` args)."""

    strategy: Any
    slice_tokens: int
    valid_vocab: int
    has_povm: bool
    save_ov_bf16: bool
    bf16_grad_w_accum: bool


@dataclass(frozen=True)
class _FastScalarMeta:
    """Bundled non-tensor metadata for `_FastScalarBornCEFn` (`<= 8` args)."""

    strategy: Any
    slice_tokens: int
    valid_vocab: int
    center_offset: float
    has_povm: bool
    use_cubic_coinc: bool
    save_scores_bf16: bool
    bf16_grad_w_accum: bool


def _fallback_scalar_fwd(
    score_s: Tensor, povm_w: Tensor, t_s: Tensor, alpha_read: Tensor, gamma_c: Tensor, params: Op26BornCEParams
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    sc = score_s[:, : params.valid_vocab].float()
    if params.use_cubic_coinc:
        sc = sc + gamma_c * (sc * sc * sc)
    z = 1.0 + alpha_read * (sc - params.center_offset)
    r = alg_ramp(z, params.eps_ramp)
    p = r.square().square()
    w_row = povm_w[: params.valid_vocab].unsqueeze(0) if params.has_povm else 1.0
    intens = p * w_row + params.eps_born
    z_sum = intens.sum(dim=-1)
    valid = (t_s != params.ignore_index) & (t_s >= 0) & (t_s < params.valid_vocab)
    safe_t = torch.where(valid, t_s, 0)
    i_tgt = intens.gather(dim=-1, index=safe_t.unsqueeze(-1)).squeeze(-1)
    nll = torch.where(valid, torch.log(z_sum) - torch.log(i_tgt), 0.0).sum()
    return nll, valid.sum(dtype=torch.int64), z_sum, i_tgt


def _fallback_scalar_bwd(
    score_s: Tensor,
    povm_w: Tensor,
    t_s: Tensor,
    saved_stats: tuple[Tensor, Tensor],
    scalars: tuple[Tensor, Tensor, Tensor],
    params: Op26BornCEParams,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    z_sum, i_tgt = saved_stats
    alpha_read, gamma_c, grad_per_tok = scalars
    v_val, v_pad = params.valid_vocab, int(score_s.size(1))
    sc_raw = score_s[:, :v_val].float()
    sc_sq = sc_raw.square()
    sc_eff = sc_raw + gamma_c * sc_sq * sc_raw if params.use_cubic_coinc else sc_raw
    centered = sc_eff - params.center_offset
    z = 1.0 + alpha_read * centered
    rad = torch.sqrt(z.square() + params.eps_ramp * params.eps_ramp)
    r = 0.5 * (z + rad)
    r2 = r.square()
    p = r2.square()
    valid = (t_s != params.ignore_index) & (t_s >= 0) & (t_s < v_val)
    safe_t = torch.where(valid, t_s, 0)
    tok_w = torch.where(valid, grad_per_tok, 0.0)
    d_intens = (tok_w / z_sum).unsqueeze(-1).expand_as(p).clone()
    d_intens.scatter_add_(-1, safe_t.unsqueeze(-1), (-tok_w / i_tgt).unsqueeze(-1))
    w_row = povm_w[:v_val].unsqueeze(0) if params.has_povm else 1.0
    d_pw = (d_intens * p).sum(dim=0) if params.has_povm else score_s.new_zeros((1,), dtype=torch.float32)
    d_r = d_intens * (4.0 * r * r2 * w_row)
    d_z = d_r * (0.5 * (1.0 + z / rad))
    d_sc_eff = d_z * alpha_read
    d_sc_raw = d_sc_eff * (1.0 + 3.0 * gamma_c * sc_sq) if params.use_cubic_coinc else d_sc_eff
    d_alpha = (d_z * centered).sum()
    d_gamma = (d_sc_eff * sc_sq * sc_raw).sum() if params.use_cubic_coinc else score_s.new_zeros((), dtype=torch.float32)
    if v_pad > v_val:
        d_score = torch.cat((d_sc_raw.to(dtype=score_s.dtype), score_s.new_zeros((score_s.size(0), v_pad - v_val))), dim=-1)
    else:
        d_score = d_sc_raw.to(dtype=score_s.dtype)
    return d_score, d_alpha, d_gamma, d_pw


def _fallback_complex_fwd(
    ov_4d: Tensor, povm_w: Tensor, t_s: Tensor, alpha_read: Tensor, params: Op26BornCEParams
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    ov_v = ov_4d[..., : params.valid_vocab].float()
    sc = (ov_v[:, :, 0, :].square() + ov_v[:, :, 1, :].square()).sum(dim=1)
    z = 1.0 + alpha_read * (sc - params.center_offset)
    r = alg_ramp(z, params.eps_ramp)
    p = r.square().square()
    w_row = povm_w[: params.valid_vocab].unsqueeze(0) if params.has_povm else 1.0
    intens = p * w_row + params.eps_born
    z_sum = intens.sum(dim=-1)
    valid = (t_s != params.ignore_index) & (t_s >= 0) & (t_s < params.valid_vocab)
    safe_t = torch.where(valid, t_s, 0)
    i_tgt = intens.gather(dim=-1, index=safe_t.unsqueeze(-1)).squeeze(-1)
    nll = torch.where(valid, torch.log(z_sum) - torch.log(i_tgt), 0.0).sum()
    return nll, valid.sum(dtype=torch.int64), z_sum, i_tgt


def _fallback_complex_bwd(
    ov_4d: Tensor,
    povm_w: Tensor,
    t_s: Tensor,
    saved_stats: tuple[Tensor, Tensor],
    scalars: tuple[Tensor, Tensor],
    params: Op26BornCEParams,
) -> tuple[Tensor, Tensor, Tensor]:
    z_sum, i_tgt = saved_stats
    alpha_read, grad_per_tok = scalars
    v_val, v_pad = params.valid_vocab, int(ov_4d.size(-1))
    ov_v = ov_4d[..., :v_val].float()
    ov_re, ov_im = ov_v[:, :, 0, :], ov_v[:, :, 1, :]
    sc = (ov_re.square() + ov_im.square()).sum(dim=1)
    centered = sc - params.center_offset
    z = 1.0 + alpha_read * centered
    rad = torch.sqrt(z.square() + params.eps_ramp * params.eps_ramp)
    r = 0.5 * (z + rad)
    r2 = r.square()
    p = r2.square()
    valid = (t_s != params.ignore_index) & (t_s >= 0) & (t_s < v_val)
    safe_t = torch.where(valid, t_s, 0)
    tok_w = torch.where(valid, grad_per_tok, 0.0)
    d_intens = (tok_w / z_sum).unsqueeze(-1).expand_as(p).clone()
    d_intens.scatter_add_(-1, safe_t.unsqueeze(-1), (-tok_w / i_tgt).unsqueeze(-1))
    w_row = povm_w[:v_val].unsqueeze(0) if params.has_povm else 1.0
    d_pw = (d_intens * p).sum(dim=0) if params.has_povm else ov_4d.new_zeros((1,), dtype=torch.float32)
    d_r = d_intens * (4.0 * r * r2 * w_row)
    d_z = d_r * (0.5 * (1.0 + z / rad))
    two_d_sc = (2.0 * d_z * alpha_read).unsqueeze(1)
    d_ov_re = (two_d_sc * ov_re).to(dtype=ov_4d.dtype)
    d_ov_im = (two_d_sc * ov_im).to(dtype=ov_4d.dtype)
    d_ov_v = torch.stack((d_ov_re, d_ov_im), dim=2)
    if v_pad > v_val:
        pad = ov_4d.new_zeros((ov_4d.size(0), ov_4d.size(1), OP26_FAST_PAIR_MULT, v_pad - v_val))
        d_ov = torch.cat((d_ov_v, pad), dim=-1)
    else:
        d_ov = d_ov_v
    return d_ov, (d_z * centered).sum(), d_pw


class _FastComplexBornCEFn(torch.autograd.Function):
    """64-aligned Triton-fused chunked complex Born CE (`<= 8` saved tensors, Rule 9)."""

    @staticmethod
    def forward(
        ctx: Any,
        x_beam: Tensor,
        w_vocab_pad: Tensor,
        targets_flat: Tensor,
        scale_param: Tensor,
        povm_theta: Tensor,
        meta: _FastComplexMeta,
    ) -> Tensor:
        n_tok, rank, two_d = x_beam.shape
        v_pad = int(w_vocab_pad.size(0))
        orig_w_dtype = w_vocab_pad.dtype
        w_use = w_vocab_pad if w_vocab_pad.dtype == x_beam.dtype else w_vocab_pad.to(dtype=x_beam.dtype)
        w_t = w_use.t()
        alpha_read = meta.strategy.effective_readout_scale(scale_param).float()
        povm_w = meta.strategy.povm_weights_from_theta(povm_theta).float() if meta.has_povm else scale_param.new_ones((1,))
        params = Op26BornCEParams(
            valid_vocab=meta.valid_vocab,
            center_offset=OPTION25_CENTER_OFFSET,
            eps_ramp=OP26_RO_EPS_RAMP,
            eps_born=OP26_RO_EPS_BORN,
            ignore_index=OP26_RO_IGNORE_INDEX,
            has_povm=meta.has_povm,
            use_cubic_coinc=False,
        )
        use_triton = can_use_readout_triton(x_beam)
        slice_sz = max(1, int(meta.slice_tokens))
        z_all = torch.empty((n_tok,), device=x_beam.device, dtype=torch.float32)
        i_all = torch.empty((n_tok,), device=x_beam.device, dtype=torch.float32)
        ov_cache = (
            torch.empty((n_tok, rank, OP26_FAST_PAIR_MULT, v_pad), device=x_beam.device, dtype=x_beam.dtype)
            if meta.save_ov_bf16
            else x_beam.new_empty(0)
        )
        total_nll = x_beam.new_zeros((), dtype=torch.float32)
        valid_cnt = x_beam.new_zeros((), dtype=torch.int64)

        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            n_s = s1 - s0
            x_pair = _build_beam_complex_pair(x_beam[s0:s1]).reshape(OP26_FAST_PAIR_MULT * n_s * rank, two_d)
            ov_4d = torch.mm(x_pair, w_t).view(n_s, rank, OP26_FAST_PAIR_MULT, v_pad)
            if meta.save_ov_bf16:
                ov_cache[s0:s1] = ov_4d
            if use_triton:
                nll_s, cnt_s, z_s, i_s = triton_born_ce_complex_fwd(ov_4d, povm_w, targets_flat[s0:s1], alpha_read, params)
            else:
                nll_s, cnt_s, z_s, i_s = _fallback_complex_fwd(ov_4d, povm_w, targets_flat[s0:s1], alpha_read, params)
            z_all[s0:s1] = z_s
            i_all[s0:s1] = i_s
            total_nll = total_nll + nll_s
            valid_cnt = valid_cnt + cnt_s

        denom = torch.maximum(valid_cnt.float(), x_beam.new_ones((), dtype=torch.float32))
        ctx.save_for_backward(x_beam, w_use, targets_flat, scale_param, povm_theta, denom, z_all, i_all, ov_cache)
        ctx.meta = meta
        ctx.orig_w_dtype = orig_w_dtype
        return total_nll / denom

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor | None, ...]:
        x_beam, w_use, targets_flat, scale_param, povm_theta, denom, z_all, i_all, ov_cache = ctx.saved_tensors
        meta: _FastComplexMeta = ctx.meta
        n_tok, rank, two_d = x_beam.shape
        v_pad = int(w_use.size(0))
        slice_sz = max(1, int(meta.slice_tokens))
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_scale = bool(ctx.needs_input_grad[3])
        need_povm = bool(meta.has_povm and ctx.needs_input_grad[4])

        grad_per_tok = grad_output.float() / denom
        alpha_read = meta.strategy.effective_readout_scale(scale_param).float()
        if meta.has_povm:
            povm_w, dw_dtheta = meta.strategy.povm_weights_and_grad(povm_theta)
        else:
            povm_w, dw_dtheta = scale_param.new_ones((1,)), None

        grad_x = torch.empty_like(x_beam) if need_x else None
        gw_dt = w_use.dtype if (meta.bf16_grad_w_accum and w_use.dtype == torch.bfloat16) else torch.float32
        grad_w = torch.zeros((v_pad, two_d), device=w_use.device, dtype=gw_dt) if need_w else None
        grad_alpha = torch.zeros((), device=scale_param.device, dtype=torch.float32)
        grad_povm_w = torch.zeros((meta.valid_vocab,), device=w_use.device, dtype=torch.float32)
        params = Op26BornCEParams(
            valid_vocab=meta.valid_vocab,
            center_offset=OPTION25_CENTER_OFFSET,
            eps_ramp=OP26_RO_EPS_RAMP,
            eps_born=OP26_RO_EPS_BORN,
            ignore_index=OP26_RO_IGNORE_INDEX,
            has_povm=meta.has_povm,
            use_cubic_coinc=False,
        )
        use_triton = can_use_readout_triton(x_beam)
        w_t = w_use.t()

        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            n_s = s1 - s0
            x_pair = _build_beam_complex_pair(x_beam[s0:s1]).reshape(OP26_FAST_PAIR_MULT * n_s * rank, two_d)
            ov_4d = ov_cache[s0:s1] if meta.save_ov_bf16 else torch.mm(x_pair, w_t).view(n_s, rank, OP26_FAST_PAIR_MULT, v_pad)
            if use_triton:
                d_ov_4d = triton_born_ce_complex_bwd(
                    ov_4d,
                    povm_w,
                    targets_flat[s0:s1],
                    (z_all[s0:s1], i_all[s0:s1]),
                    (alpha_read, grad_per_tok),
                    (grad_alpha, grad_povm_w),
                    (need_scale, need_povm),
                    params,
                )
            else:
                d_ov_4d, g_al_s, g_pw_s = _fallback_complex_bwd(
                    ov_4d, povm_w, targets_flat[s0:s1], (z_all[s0:s1], i_all[s0:s1]), (alpha_read, grad_per_tok), params
                )
                if need_scale:
                    grad_alpha.add_(g_al_s)
                if need_povm:
                    grad_povm_w.add_(g_pw_s)

            d_ov_2d = d_ov_4d.reshape(OP26_FAST_PAIR_MULT * n_s * rank, v_pad)
            if grad_x is not None:
                gx_pair = torch.mm(d_ov_2d, w_use).view(n_s, rank, OP26_FAST_PAIR_MULT, two_d)
                grad_x[s0:s1] = _reduce_beam_complex_pair_grad(gx_pair)
            if grad_w is not None:
                if gw_dt == w_use.dtype:
                    grad_w.addmm_(d_ov_2d.t(), x_pair)
                else:
                    grad_w.add_(torch.mm(d_ov_2d.t(), x_pair).float())

        grad_scale_out = (
            (grad_alpha * meta.strategy.effective_readout_scale_grad_factor(scale_param)).to(dtype=scale_param.dtype)
            if need_scale
            else None
        )
        grad_povm_out = (
            (grad_povm_w * dw_dtheta).to(dtype=povm_theta.dtype)
            if (need_povm and dw_dtheta is not None)
            else None
        )
        grad_w_out = grad_w.to(dtype=ctx.orig_w_dtype) if grad_w is not None else None
        return grad_x, grad_w_out, None, grad_scale_out, grad_povm_out, None


class _FastScalarBornCEFn(torch.autograd.Function):
    """64-aligned Triton-fused chunked real-score Born CE (`<= 9` saved, `2x` bwd mm when cached)."""

    @staticmethod
    def forward(
        ctx: Any,
        h_flat: Tensor,
        w_vocab_pad: Tensor,
        targets_flat: Tensor,
        scale_param: Tensor,
        gamma_eff: Tensor,
        povm_theta: Tensor,
        meta: _FastScalarMeta,
    ) -> Tensor:
        n_tok, feat_d = h_flat.shape
        v_pad = int(w_vocab_pad.size(0))
        orig_w_dtype = w_vocab_pad.dtype
        w_use = w_vocab_pad if w_vocab_pad.dtype == h_flat.dtype else w_vocab_pad.to(dtype=h_flat.dtype)
        w_t = w_use.t()
        alpha_read = meta.strategy.effective_readout_scale(scale_param).float()
        gamma_f = gamma_eff.float()
        povm_w = meta.strategy.povm_weights_from_theta(povm_theta).float() if meta.has_povm else scale_param.new_ones((1,))
        params = Op26BornCEParams(
            valid_vocab=meta.valid_vocab,
            center_offset=meta.center_offset,
            eps_ramp=OP26_RO_EPS_RAMP,
            eps_born=OP26_RO_EPS_BORN,
            ignore_index=OP26_RO_IGNORE_INDEX,
            has_povm=meta.has_povm,
            use_cubic_coinc=meta.use_cubic_coinc,
        )
        use_triton = can_use_readout_triton(h_flat)
        slice_sz = max(1, int(meta.slice_tokens))
        z_all = torch.empty((n_tok,), device=h_flat.device, dtype=torch.float32)
        i_all = torch.empty((n_tok,), device=h_flat.device, dtype=torch.float32)
        sc_cache = (
            torch.empty((n_tok, v_pad), device=h_flat.device, dtype=h_flat.dtype)
            if meta.save_scores_bf16
            else h_flat.new_empty(0)
        )
        total_nll = h_flat.new_zeros((), dtype=torch.float32)
        valid_cnt = h_flat.new_zeros((), dtype=torch.int64)

        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            sc_s = torch.mm(h_flat[s0:s1], w_t)
            if meta.save_scores_bf16:
                sc_cache[s0:s1] = sc_s
            if use_triton:
                nll_s, cnt_s, z_s, i_s = triton_born_ce_scalar_fwd(sc_s, povm_w, targets_flat[s0:s1], alpha_read, gamma_f, params)
            else:
                nll_s, cnt_s, z_s, i_s = _fallback_scalar_fwd(sc_s, povm_w, targets_flat[s0:s1], alpha_read, gamma_f, params)
            z_all[s0:s1] = z_s
            i_all[s0:s1] = i_s
            total_nll = total_nll + nll_s
            valid_cnt = valid_cnt + cnt_s

        denom = torch.maximum(valid_cnt.float(), h_flat.new_ones((), dtype=torch.float32))
        ctx.save_for_backward(h_flat, w_use, targets_flat, scale_param, gamma_f, povm_theta, denom, z_all, i_all, sc_cache)
        ctx.meta = meta
        ctx.orig_w_dtype = orig_w_dtype
        return total_nll / denom

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor | None, ...]:
        h_flat, w_use, targets_flat, scale_param, gamma_f, povm_theta, denom, z_all, i_all, sc_cache = ctx.saved_tensors
        meta: _FastScalarMeta = ctx.meta
        n_tok, feat_d = h_flat.shape
        v_pad = int(w_use.size(0))
        slice_sz = max(1, int(meta.slice_tokens))
        need_h = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_scale = bool(ctx.needs_input_grad[3])
        need_gamma = bool(meta.use_cubic_coinc and ctx.needs_input_grad[4])
        need_povm = bool(meta.has_povm and ctx.needs_input_grad[5])

        grad_per_tok = grad_output.float() / denom
        alpha_read = meta.strategy.effective_readout_scale(scale_param).float()
        if meta.has_povm:
            povm_w, dw_dtheta = meta.strategy.povm_weights_and_grad(povm_theta)
        else:
            povm_w, dw_dtheta = scale_param.new_ones((1,)), None

        grad_h = torch.empty_like(h_flat) if need_h else None
        gw_dt = w_use.dtype if (meta.bf16_grad_w_accum and w_use.dtype == torch.bfloat16) else torch.float32
        grad_w = torch.zeros((v_pad, feat_d), device=w_use.device, dtype=gw_dt) if need_w else None
        grad_alpha = torch.zeros((), device=scale_param.device, dtype=torch.float32)
        grad_gamma = torch.zeros((), device=scale_param.device, dtype=torch.float32)
        grad_povm_w = torch.zeros((meta.valid_vocab,), device=w_use.device, dtype=torch.float32)
        params = Op26BornCEParams(
            valid_vocab=meta.valid_vocab,
            center_offset=meta.center_offset,
            eps_ramp=OP26_RO_EPS_RAMP,
            eps_born=OP26_RO_EPS_BORN,
            ignore_index=OP26_RO_IGNORE_INDEX,
            has_povm=meta.has_povm,
            use_cubic_coinc=meta.use_cubic_coinc,
        )
        use_triton = can_use_readout_triton(h_flat)
        w_t = w_use.t()

        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            h_s = h_flat[s0:s1]
            sc_s = sc_cache[s0:s1] if meta.save_scores_bf16 else torch.mm(h_s, w_t)
            if use_triton:
                d_sc_s = triton_born_ce_scalar_bwd(
                    sc_s,
                    povm_w,
                    targets_flat[s0:s1],
                    (z_all[s0:s1], i_all[s0:s1]),
                    (alpha_read, gamma_f, grad_per_tok),
                    (grad_alpha, grad_gamma, grad_povm_w),
                    (need_scale, need_gamma, need_povm),
                    params,
                )
            else:
                d_sc_s, g_al_s, g_ga_s, g_pw_s = _fallback_scalar_bwd(
                    sc_s, povm_w, targets_flat[s0:s1], (z_all[s0:s1], i_all[s0:s1]), (alpha_read, gamma_f, grad_per_tok), params
                )
                if need_scale:
                    grad_alpha.add_(g_al_s)
                if need_gamma:
                    grad_gamma.add_(g_ga_s)
                if need_povm:
                    grad_povm_w.add_(g_pw_s)

            if grad_h is not None:
                grad_h[s0:s1] = torch.mm(d_sc_s, w_use)
            if grad_w is not None:
                if gw_dt == w_use.dtype:
                    grad_w.addmm_(d_sc_s.t(), h_s)
                else:
                    grad_w.add_(torch.mm(d_sc_s.t(), h_s).float())

        grad_scale_out = (
            (grad_alpha * meta.strategy.effective_readout_scale_grad_factor(scale_param)).to(dtype=scale_param.dtype)
            if need_scale
            else None
        )
        grad_gamma_out = grad_gamma.to(dtype=gamma_f.dtype) if need_gamma else None
        grad_povm_out = (
            (grad_povm_w * dw_dtheta).to(dtype=povm_theta.dtype)
            if (need_povm and dw_dtheta is not None)
            else None
        )
        grad_w_out = grad_w.to(dtype=ctx.orig_w_dtype) if grad_w is not None else None
        return grad_h, grad_w_out, None, grad_scale_out, grad_gamma_out, grad_povm_out, None


class BeamToKetReadoutCompressor(nn.Module):
    """Lightweight `O(rD)` learned per-head `r -> 1` complex unit-norm beam compressor."""

    def __init__(
        self, d_model: int = 512, num_heads: int = 8, rank: int = 2, quadrature_init: bool = False
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.rank = int(rank)
        init_mag = torch.zeros((self.num_heads, self.rank), dtype=torch.float32)
        init_mag[:, 0] = 0.95
        if self.rank > 1:
            init_mag[:, 1:] = 0.25 / math.sqrt(float(self.rank - 1))
        if quadrature_init:
            # Pure pi/2 U(1) phase init: Re(<e_{x_t}, i*z_t>) = 0 eliminates Step-0 tied self-repeat spike.
            self.h_ro_re = nn.Parameter(torch.zeros((self.num_heads, self.rank), dtype=torch.float32))
            self.h_ro_im = nn.Parameter(init_mag)
        else:
            self.h_ro_re = nn.Parameter(init_mag)
            self.h_ro_im = nn.Parameter(torch.zeros((self.num_heads, self.rank), dtype=torch.float32))

    def forward(self, x_beam: Tensor) -> Tensor:
        """Compress `(B, T, r, 2*D)` into unit-norm `(B*T, 2*D)` in `x_beam.dtype`."""
        x_flat = x_beam.reshape(-1, self.rank, 2 * self.d_model).float()
        n_tok = int(x_flat.size(0))
        xr = x_flat[..., : self.d_model].view(n_tok, self.rank, self.num_heads, self.head_dim)
        xi = x_flat[..., self.d_model :].view(n_tok, self.rank, self.num_heads, self.head_dim)
        wr = self.h_ro_re.float().transpose(0, 1).view(1, self.rank, self.num_heads, 1)
        wi = self.h_ro_im.float().transpose(0, 1).view(1, self.rank, self.num_heads, 1)
        kr = (wr * xr - wi * xi).sum(dim=1).reshape(n_tok, self.d_model)
        ki = (wr * xi + wi * xr).sum(dim=1).reshape(n_tok, self.d_model)
        ket = torch.cat((kr, ki), dim=-1)
        inv_n = torch.rsqrt(ket.square().sum(dim=-1, keepdim=True) + OP26_RO_EPS_NORM)
        return (ket * inv_n).to(dtype=x_beam.dtype)


class Option26FastChunkedFlatBornReadout(nn.Module):
    """Approach 1a: exact systems-optimized `r`-beam tied complex Born (`V_pad=50,304`, Triton)."""

    def __init__(
        self,
        strategy: Any = None,
        valid_vocab_size: int = OP26_RO_VALID_VOCAB,
        slice_tokens: int = OP26_FAST_SLICE_TOKENS,
        save_ov_bf16: bool = False,
        bf16_grad_w_accum: bool = True,
    ) -> None:
        super().__init__()
        self.strategy = strategy if strategy is not None else Option25PureQuantumNonlinearityStrategy()
        self.valid_vocab_size = int(valid_vocab_size)
        self.padded_vocab_size = align_vocab_size(self.valid_vocab_size)
        self.slice_tokens = int(slice_tokens)
        self.save_ov_bf16 = bool(save_ov_bf16)
        self.bf16_grad_w_accum = bool(bf16_grad_w_accum)
        self._eval_w_vocab: Tensor | None = None
        self._eval_povm_w: Tensor | None = None
        self.alpha_raw = nn.Parameter(torch.tensor(OPTION25_PURE_ALPHA_RAW_INIT, dtype=torch.float32))
        self.povm_theta = nn.Parameter(torch.zeros(self.valid_vocab_size, dtype=torch.float32))

    @torch.no_grad()
    def prepare_eval_cache(self, embed: Any) -> None:
        self._eval_w_vocab = fast_pack_vocab_padded_bf16(
            embed.psi_re, embed.psi_im, self.valid_vocab_size, self.padded_vocab_size, target_dtype=torch.bfloat16
        )
        self._eval_povm_w = self.strategy.povm_weights_from_theta(self.povm_theta).float()

    @torch.no_grad()
    def invalidate_eval_cache(self) -> None:
        self._eval_w_vocab = None
        self._eval_povm_w = None

    def forward_loss(self, x_beam: Tensor, targets: Tensor, embed: Any) -> tuple[Tensor, dict[str, Tensor]]:
        w_vocab = fast_pack_vocab_padded_bf16(
            embed.psi_re, embed.psi_im, self.valid_vocab_size, self.padded_vocab_size, target_dtype=x_beam.dtype
        )
        x_flat = x_beam.reshape(-1, x_beam.size(-2), x_beam.size(-1))
        meta = _FastComplexMeta(
            strategy=self.strategy,
            slice_tokens=self.slice_tokens,
            valid_vocab=self.valid_vocab_size,
            has_povm=True,
            save_ov_bf16=self.save_ov_bf16,
            bf16_grad_w_accum=self.bf16_grad_w_accum,
        )
        loss = _FastComplexBornCEFn.apply(x_flat, w_vocab, targets.reshape(-1), self.alpha_raw, self.povm_theta, meta)
        return loss, {"readout_scale": self.strategy.effective_readout_scale(self.alpha_raw.detach())}

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(self, x_beam: Tensor, targets: Tensor, embed: Any) -> tuple[float, float, int]:
        w_vocab = self._eval_w_vocab
        if w_vocab is None or w_vocab.device != x_beam.device:
            w_vocab = fast_pack_vocab_padded_bf16(
                embed.psi_re, embed.psi_im, self.valid_vocab_size, self.padded_vocab_size, target_dtype=x_beam.dtype
            )
        w_t = w_vocab[: self.valid_vocab_size].to(dtype=x_beam.dtype).t()
        povm_w = self._eval_povm_w if self._eval_povm_w is not None else self.strategy.povm_weights_from_theta(self.povm_theta).float()
        x_flat = x_beam.reshape(-1, x_beam.size(-2), x_beam.size(-1))
        t_flat = targets.reshape(-1)
        n_tok, rank, two_d = x_flat.shape
        nll_tot, hits_tot, tok_tot = 0.0, 0.0, 0
        for s0 in range(0, n_tok, self.slice_tokens):
            s1 = min(n_tok, s0 + self.slice_tokens)
            x_pair = _build_beam_complex_pair(x_flat[s0:s1]).reshape(OP26_FAST_PAIR_MULT * (s1 - s0) * rank, two_d)
            ov = torch.mm(x_pair, w_t).float().view(s1 - s0, rank, OP26_FAST_PAIR_MULT, self.valid_vocab_size)
            sc = (ov[:, :, 0, :].square() + ov[:, :, 1, :].square()).sum(dim=1)
            nll_s, h_s, c_s = self.strategy.chunked_readout_slice_eval(sc, t_flat[s0:s1], self.alpha_raw, povm_w)
            nll_tot += float(nll_s.item())
            hits_tot += float(h_s.item())
            tok_tot += int(c_s.item())
        return nll_tot, hits_tot, tok_tot


def _bach_pack_features_eager(
    x_beam: Tensor,
    pack_re: Tensor,
    pack_im_t: Tensor,
    eye_pkt: Tensor,
    w_proj: Tensor | None,
    num_packets: int,
    packet_dim: int,
) -> Tensor:
    x_flat = x_beam.reshape(-1, x_beam.size(-2), x_beam.size(-1)).float()
    n_tok, rank, two_d = x_flat.shape
    d_m = two_d // 2
    pr = x_flat[..., :d_m].view(n_tok, rank, num_packets, packet_dim).permute(0, 2, 3, 1)
    pi = x_flat[..., d_m:].view(n_tok, rank, num_packets, packet_dim).permute(0, 2, 3, 1)
    rho_re = (pr.unsqueeze(-2) * pr.unsqueeze(-3) + pi.unsqueeze(-2) * pi.unsqueeze(-3)).sum(dim=-1)
    rho_im = (pi.unsqueeze(-2) * pr.unsqueeze(-3) - pr.unsqueeze(-2) * pi.unsqueeze(-3)).sum(dim=-1)
    tr_val = (pr * pr + pi * pi).sum(dim=(-2, -1), keepdim=True)
    rho_tilde_re = rho_re - (tr_val / float(packet_dim)) * eye_pkt
    packed = pack_hermitian_isometric_with_masks(rho_tilde_re, rho_im, pack_re, pack_im_t)
    p = (packed.reshape(n_tok, num_packets * packet_dim * packet_dim) * math.sqrt(float(num_packets))).to(dtype=x_beam.dtype)
    return F.linear(p, w_proj.to(dtype=x_beam.dtype)) if w_proj is not None else p


_bach_pack_features_compiled = torch.compile(_bach_pack_features_eager, dynamic=False)


class Option26FastBachHermitianReadout(nn.Module):
    """Approach 1b: exact systems-optimized Bach Hermitian (`V_pad=50,304`, Triton, cached `bf16` scores)."""

    def __init__(
        self,
        strategy: Any = None,
        d_model: int = OPTION26_BACH_DEFAULT_D_MODEL,
        valid_vocab_size: int = OP26_RO_VALID_VOCAB,
        packet_dim: int = OPTION26_BACH_PACKET_DIM,
        proj_dim: int = OPTION26_BACH_PROJ_DIM,
        slice_tokens: int = OP26_FAST_SLICE_TOKENS,
        save_scores_bf16: bool = True,
        bf16_grad_w_accum: bool = True,
    ) -> None:
        super().__init__()
        self.strategy = strategy if strategy is not None else Option25PureQuantumNonlinearityStrategy()
        self.d_model = int(d_model)
        self.valid_vocab_size = int(valid_vocab_size)
        self.padded_vocab_size = align_vocab_size(self.valid_vocab_size)
        self.packet_dim = int(packet_dim)
        self.proj_dim = int(proj_dim)
        self.slice_tokens = int(slice_tokens)
        self.save_scores_bf16 = bool(save_scores_bf16)
        self.bf16_grad_w_accum = bool(bf16_grad_w_accum)
        self.num_packets = self.d_model // self.packet_dim
        self.packed_total_dim = self.num_packets * self.packet_dim * self.packet_dim
        self.feat_dim = self.proj_dim if self.proj_dim > 0 else self.packed_total_dim

        pack_re, pack_im_t, _, _, _ = build_isometric_mask_tensors(self.packet_dim)
        self.register_buffer("pack_re", pack_re, persistent=False)
        self.register_buffer("pack_im_t", pack_im_t, persistent=False)
        self.register_buffer(
            "eye_pkt",
            torch.eye(self.packet_dim, dtype=torch.float32).view(1, 1, self.packet_dim, self.packet_dim),
            persistent=False,
        )
        dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.w_proj: nn.Parameter | None = (
            nn.Parameter(init_real_ortho_2d(self.proj_dim, self.packed_total_dim, dt, gain=1.0)) if self.proj_dim > 0 else None
        )
        w_init = torch.zeros(self.padded_vocab_size, self.feat_dim, dtype=dt)
        w_init[: self.valid_vocab_size].normal_(mean=0.0, std=OPTION26_BACH_VOCAB_INIT_STD)
        self.w_vocab = nn.Parameter(w_init)
        self.alpha_raw = nn.Parameter(torch.tensor(OPTION25_PURE_ALPHA_RAW_INIT, dtype=torch.float32))
        self.povm_theta = nn.Parameter(torch.zeros(self.valid_vocab_size, dtype=torch.float32))
        self._eval_povm_w: Tensor | None = None

    def compute_features(self, x_beam: Tensor) -> Tensor:
        """Compute `(B*T, feat_dim)` `U(r)`-invariant traceless block-density features (compiled)."""
        use_c = bool(x_beam.is_cuda and torch._C._len_torch_dispatch_stack() == 0)
        fn = _bach_pack_features_compiled if use_c else _bach_pack_features_eager
        return fn(x_beam, self.pack_re, self.pack_im_t, self.eye_pkt, self.w_proj, self.num_packets, self.packet_dim)

    @torch.no_grad()
    def prepare_eval_cache(self, embed: Any = None) -> None:
        del embed
        self._eval_povm_w = self.strategy.povm_weights_from_theta(self.povm_theta).float()

    @torch.no_grad()
    def invalidate_eval_cache(self) -> None:
        self._eval_povm_w = None

    def forward_loss(self, x_beam: Tensor, targets: Tensor, embed: Any = None) -> tuple[Tensor, dict[str, Tensor]]:
        del embed
        h_flat = self.compute_features(x_beam)
        meta = _FastScalarMeta(
            strategy=self.strategy,
            slice_tokens=self.slice_tokens,
            valid_vocab=self.valid_vocab_size,
            center_offset=0.0,
            has_povm=True,
            use_cubic_coinc=False,
            save_scores_bf16=self.save_scores_bf16,
            bf16_grad_w_accum=self.bf16_grad_w_accum,
        )
        zero_g = h_flat.new_zeros((), dtype=torch.float32)
        loss = _FastScalarBornCEFn.apply(h_flat, self.w_vocab, targets.reshape(-1), self.alpha_raw, zero_g, self.povm_theta, meta)
        return loss, {"readout_scale": self.strategy.effective_readout_scale(self.alpha_raw.detach())}

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(self, x_beam: Tensor, targets: Tensor, embed: Any = None) -> tuple[float, float, int]:
        del embed
        h_flat = self.compute_features(x_beam)
        w_t = self.w_vocab[: self.valid_vocab_size].to(dtype=h_flat.dtype).t()
        povm_w = self._eval_povm_w if self._eval_povm_w is not None else self.strategy.povm_weights_from_theta(self.povm_theta).float()
        t_flat = targets.reshape(-1)
        n_tok = int(h_flat.size(0))
        nll_tot, hits_tot, tok_tot = 0.0, 0.0, 0
        for s0 in range(0, n_tok, self.slice_tokens):
            s1 = min(n_tok, s0 + self.slice_tokens)
            sc = torch.mm(h_flat[s0:s1], w_t).float()
            alpha_read = self.strategy.effective_readout_scale(self.alpha_raw).float()
            z = 1.0 + alpha_read * sc
            intens = alg_ramp(z, OP26_RO_EPS_RAMP).square().square() * povm_w.unsqueeze(0) + OP26_RO_EPS_BORN
            z_sum = intens.sum(dim=-1)
            t_s = t_flat[s0:s1]
            valid = t_s != OP26_RO_IGNORE_INDEX
            safe_t = torch.where(valid, t_s, 0)
            i_tgt = intens.gather(dim=-1, index=safe_t.unsqueeze(-1)).squeeze(-1)
            nll_tot += float(torch.where(valid, torch.log(z_sum) - torch.log(i_tgt), 0.0).sum().item())
            hits_tot += float(((intens.argmax(dim=-1) == safe_t) & valid).sum().item())
            tok_tot += int(valid.sum().item())
        return nll_tot, hits_tot, tok_tot


class Option26R1TiedComplexBornReadout(nn.Module):
    """Approach 2a: `r -> 1` learned ket compressor + `1x` tied complex Born (`2.67x` FLOP cut)."""

    def __init__(
        self,
        strategy: Any = None,
        d_model: int = 512,
        num_heads: int = 8,
        rank: int = 2,
        valid_vocab_size: int = OP26_RO_VALID_VOCAB,
        slice_tokens: int = OP26_FAST_SLICE_TOKENS,
        save_ov_bf16: bool = True,
    ) -> None:
        super().__init__()
        self.compressor = BeamToKetReadoutCompressor(d_model=d_model, num_heads=num_heads, rank=rank)
        self.born = Option26FastChunkedFlatBornReadout(
            strategy=strategy,
            valid_vocab_size=valid_vocab_size,
            slice_tokens=slice_tokens,
            save_ov_bf16=save_ov_bf16,
            bf16_grad_w_accum=True,
        )

    @torch.no_grad()
    def prepare_eval_cache(self, embed: Any) -> None:
        self.born.prepare_eval_cache(embed)

    @torch.no_grad()
    def invalidate_eval_cache(self) -> None:
        self.born.invalidate_eval_cache()

    def forward_loss(self, x_beam: Tensor, targets: Tensor, embed: Any) -> tuple[Tensor, dict[str, Tensor]]:
        ket_1 = self.compressor(x_beam).unsqueeze(1)
        return self.born.forward_loss(ket_1, targets, embed)

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(self, x_beam: Tensor, targets: Tensor, embed: Any) -> tuple[float, float, int]:
        ket_1 = self.compressor(x_beam).unsqueeze(1)
        return self.born.evaluate_chunked_nll_and_top1(ket_1, targets, embed)


def _homodyne_slice_eval_eager(
    h_s: Tensor,
    w_t: Tensor,
    t_s: Tensor,
    alpha_read: Tensor,
    gamma_eff: Tensor,
    povm_w: Tensor,
    use_cubic_coinc: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    sc = torch.mm(h_s, w_t).float()
    if use_cubic_coinc:
        sc = sc + gamma_eff * (sc * sc * sc)
    intens = alg_ramp(1.0 + alpha_read * sc, OP26_RO_EPS_RAMP).square().square() * povm_w.unsqueeze(0) + OP26_RO_EPS_BORN
    z_sum = intens.sum(dim=-1)
    valid = t_s != OP26_RO_IGNORE_INDEX
    safe_t = torch.where(valid, t_s, 0)
    i_tgt = intens.gather(dim=-1, index=safe_t.unsqueeze(-1)).squeeze(-1)
    nll_s = torch.where(valid, torch.log(z_sum) - torch.log(i_tgt), 0.0).sum()
    hits_s = ((intens.argmax(dim=-1) == safe_t) & valid).sum(dtype=torch.int64)
    return nll_s, hits_s, valid.sum(dtype=torch.int64)


_homodyne_slice_eval_compiled = torch.compile(_homodyne_slice_eval_eager, dynamic=False)


class Option26R1TiedHomodyneBornReadout(nn.Module):
    """Approach 2b: `r -> 1` ket + tied real homodyne Born w/ cubic `S2` (`5.33x` FLOP cut)."""

    def __init__(
        self,
        strategy: Any = None,
        d_model: int = 512,
        num_heads: int = 8,
        rank: int = 2,
        valid_vocab_size: int = OP26_RO_VALID_VOCAB,
        slice_tokens: int = OP26_FAST_SLICE_TOKENS,
        use_cubic_coinc: bool = True,
        save_scores_bf16: bool = True,
    ) -> None:
        super().__init__()
        self.strategy = strategy if strategy is not None else Option25PureQuantumNonlinearityStrategy()
        self.valid_vocab_size = int(valid_vocab_size)
        self.padded_vocab_size = align_vocab_size(self.valid_vocab_size)
        self.slice_tokens = int(slice_tokens)
        self.use_cubic_coinc = bool(use_cubic_coinc)
        self.save_scores_bf16 = bool(save_scores_bf16)
        self.compressor = BeamToKetReadoutCompressor(d_model=d_model, num_heads=num_heads, rank=rank)
        self.alpha_raw = nn.Parameter(torch.tensor(OPTION25_PURE_ALPHA_RAW_INIT, dtype=torch.float32))
        self.coinc_raw = nn.Parameter(torch.tensor(OP26_FAST_COINC_INIT_RAW, dtype=torch.float32))
        self.povm_theta = nn.Parameter(torch.zeros(self.valid_vocab_size, dtype=torch.float32))
        self._eval_w_vocab: Tensor | None = None
        self._eval_povm_w: Tensor | None = None

    def _effective_gamma(self) -> Tensor:
        g = self.coinc_raw.float()
        return OP26_FAST_COINC_MAX * ((g * g) / (1.0 + g * g))

    @torch.no_grad()
    def prepare_eval_cache(self, embed: Any) -> None:
        self._eval_w_vocab = fast_pack_vocab_padded_bf16(
            embed.psi_re, embed.psi_im, self.valid_vocab_size, self.padded_vocab_size, target_dtype=torch.bfloat16
        )
        self._eval_povm_w = self.strategy.povm_weights_from_theta(self.povm_theta).float()

    @torch.no_grad()
    def invalidate_eval_cache(self) -> None:
        self._eval_w_vocab = None
        self._eval_povm_w = None

    def forward_loss(self, x_beam: Tensor, targets: Tensor, embed: Any) -> tuple[Tensor, dict[str, Tensor]]:
        h_flat = self.compressor(x_beam)
        w_vocab = fast_pack_vocab_padded_bf16(
            embed.psi_re, embed.psi_im, self.valid_vocab_size, self.padded_vocab_size, target_dtype=h_flat.dtype
        )
        gamma_eff = self._effective_gamma() if self.use_cubic_coinc else h_flat.new_zeros((), dtype=torch.float32)
        meta = _FastScalarMeta(
            strategy=self.strategy,
            slice_tokens=self.slice_tokens,
            valid_vocab=self.valid_vocab_size,
            center_offset=0.0,
            has_povm=True,
            use_cubic_coinc=self.use_cubic_coinc,
            save_scores_bf16=self.save_scores_bf16,
            bf16_grad_w_accum=True,
        )
        loss = _FastScalarBornCEFn.apply(h_flat, w_vocab, targets.reshape(-1), self.alpha_raw, gamma_eff, self.povm_theta, meta)
        return loss, {"readout_scale": self.strategy.effective_readout_scale(self.alpha_raw.detach())}

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(self, x_beam: Tensor, targets: Tensor, embed: Any) -> tuple[float, float, int]:
        h_flat = self.compressor(x_beam)
        w_vocab = self._eval_w_vocab
        if w_vocab is None or w_vocab.device != h_flat.device:
            w_vocab = fast_pack_vocab_padded_bf16(
                embed.psi_re, embed.psi_im, self.valid_vocab_size, self.padded_vocab_size, target_dtype=h_flat.dtype
            )
        w_t = w_vocab[: self.valid_vocab_size].to(dtype=h_flat.dtype).t()
        povm_w = self._eval_povm_w if self._eval_povm_w is not None else self.strategy.povm_weights_from_theta(self.povm_theta).float()
        gamma_eff = self._effective_gamma() if self.use_cubic_coinc else h_flat.new_zeros((), dtype=torch.float32)
        alpha_read = self.strategy.effective_readout_scale(self.alpha_raw).float()
        t_flat = targets.reshape(-1)
        n_tok = int(h_flat.size(0))
        use_c = bool(h_flat.is_cuda and torch._C._len_torch_dispatch_stack() == 0)
        nll_acc = h_flat.new_zeros((), dtype=torch.float32)
        hits_acc = h_flat.new_zeros((), dtype=torch.int64)
        tok_acc = h_flat.new_zeros((), dtype=torch.int64)
        for s0 in range(0, n_tok, self.slice_tokens):
            s1 = min(n_tok, s0 + self.slice_tokens)
            fn = _homodyne_slice_eval_compiled if (use_c and (s1 - s0) == self.slice_tokens) else _homodyne_slice_eval_eager
            nll_s, h_s, c_s = fn(h_flat[s0:s1], w_t, t_flat[s0:s1], alpha_read, gamma_eff, povm_w, self.use_cubic_coinc)
            nll_acc = nll_acc + nll_s
            hits_acc = hits_acc + h_s
            tok_acc = tok_acc + c_s
        return float(nll_acc.item()), float(hits_acc.item()), int(tok_acc.item())


__all__ = [
    "A2S2Frontend",
    "BeamToKetReadoutCompressor",
    "OP26_FAST_A2_CLUSTER_CAP",
    "OP26_FAST_A2_HEAD_VOCAB",
    "OP26_FAST_A2_NUM_CLUSTERS",
    "OP26_FAST_SLICE_TOKENS",
    "Option26A2S2Readout",
    "Option26FastBachHermitianReadout",
    "Option26FastChunkedFlatBornReadout",
    "Option26R1TiedComplexBornReadout",
    "Option26R1TiedHomodyneBornReadout",
    "build_static_a2s2_tables",
]
