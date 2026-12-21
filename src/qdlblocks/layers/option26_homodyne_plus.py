"""Upgraded Flat `2b_r1_homodyne_plus` (`u^8` + `vac_proj`/`lo_proj`) Pure-Quantum Readout.

When to Use This Building Block:
- Use `Option26R1HomodynePlusReadout` (`2b_r1_homodyne_plus`) in Option 2.6 R3 Pair B to
  de-confound flat `V = 50,257` tied homodyne readout vs. hierarchical `3c_a2s2_r1_tied`:
  it adds `3c`'s exact `u^8` sharpening (`W110_CUDA_SINGLE_FOCK_SCALE = 0.125`, `compute_capped_beta_eff_torch`,
  `positive_povm_weights_torch`) and per-token `vac_proj`/`lo_proj` control directly onto flat
  `V_pad = 50,304` tied `embed` via the fused Triton `S2` (`u^8`) kernel (`option26_s2_flat_triton`).

Why It Was Built & Compliance Provenance (`Option 2.6` R3 Pair B / Rules 1-9 / Gate G4):
- Isolates whether `3c_a2s2_r1_tied`'s `-0.061` EMA lead over `2b_r1_homodyne` (`4.3368` vs `4.3981`)
  arises from `u^8` sharpening + per-token control or from the `A2+S2` head/tail tree.
- 100% `pure_quantum` compliant (`0` `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`/`complex64`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from ..kernels.option26_readout_triton import (
    OP26_RO_VALID_VOCAB,
    align_vocab_size,
    fast_pack_vocab_padded_bf16,
)
from ..kernels.option26_s2_flat_triton import (
    OP26_S2F_FLOOR,
    OP26_S2F_FOCK_SCALE,
    OP26_S2F_IGNORE_INDEX,
    OP26_S2F_NEG_CUTOFF,
    OP26_S2F_RAMP_EPS,
    OP26_S2F_SAFE_DIV,
    OP26_S2F_UP_SWITCH,
    Op26S2FlatParams,
    can_use_s2_flat_triton,
    fallback_s2_u8_ce_bwd,
    fallback_s2_u8_ce_fwd,
    triton_s2_u8_ce_bwd,
    triton_s2_u8_ce_fwd,
)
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
OP26_HPLUS_SLICE_TOKENS: int = OP26_A2_SLICE_TOKENS


@dataclass(frozen=True)
class _S2FlatCEMeta:
    """Metadata bundle for `_FastS2FlatCEFn` autograd (`<= 8` args)."""

    slice_tokens: int
    valid_vocab: int
    save_scores_bf16: bool
    bf16_grad_w_accum: bool


class _FastS2FlatCEFn(torch.autograd.Function):
    """Chunked flat `V_pad = 50,304` `S2` (`u^8`) Homodyne CE backed by fused Triton kernels."""

    @staticmethod
    def forward(
        ctx: Any,
        z_flat: Tensor,
        w_vocab: Tensor,
        sd_flat: Tensor,
        gamma_c: Tensor,
        povm_w: Tensor,
        targets_flat: Tensor,
        meta: _S2FlatCEMeta,
    ) -> Tensor:
        n_tok = int(z_flat.size(0))
        v_pad = int(w_vocab.size(0))
        slice_sz = max(1, int(meta.slice_tokens))
        dev = z_flat.device
        orig_w_dt = w_vocab.dtype
        w_use = w_vocab.to(dtype=z_flat.dtype)
        w_t = w_use.t()
        s_f, d_f, g_f, pw_f = sd_flat[0].float(), sd_flat[1].float(), gamma_c.float(), povm_w.float()
        params = Op26S2FlatParams(valid_vocab=meta.valid_vocab)
        use_triton = can_use_s2_flat_triton(z_flat)

        z_all = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        i_all = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        iu_all = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        sc_cache = torch.empty((n_tok, v_pad), device=dev, dtype=z_flat.dtype) if meta.save_scores_bf16 else z_flat.new_empty((0,))
        total_nll = z_flat.new_zeros((), dtype=torch.float32)
        valid_cnt = z_flat.new_zeros((), dtype=torch.int64)

        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            sc_s = torch.mm(z_flat[s0:s1], w_t)
            if meta.save_scores_bf16:
                sc_cache[s0:s1] = sc_s
            ctrl_s = (s_f[s0:s1], d_f[s0:s1], g_f)
            if use_triton:
                nll_s, cnt_s, z_s, i_s, iu_s = triton_s2_u8_ce_fwd(sc_s, pw_f, ctrl_s, targets_flat[s0:s1], params)
            else:
                nll_s, cnt_s, z_s, i_s, iu_s = fallback_s2_u8_ce_fwd(sc_s, pw_f, ctrl_s, targets_flat[s0:s1], params)
            z_all[s0:s1], i_all[s0:s1], iu_all[s0:s1] = z_s, i_s, iu_s
            total_nll = total_nll + nll_s
            valid_cnt = valid_cnt + cnt_s

        denom = torch.maximum(valid_cnt.float(), z_flat.new_ones((), dtype=torch.float32))
        ctx.save_for_backward(z_flat, w_use, s_f, d_f, g_f, pw_f, targets_flat, denom, z_all, i_all, iu_all, sc_cache)
        ctx.meta = meta
        ctx.orig_w_dtype = orig_w_dt
        return total_nll / denom

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor | None, ...]:
        z_flat, w_use, s_f, d_f, g_f, pw_f, targets_flat, denom, z_all, i_all, iu_all, sc_cache = ctx.saved_tensors
        meta: _S2FlatCEMeta = ctx.meta
        n_tok, feat_d = z_flat.shape
        v_pad = int(w_use.size(0))
        slice_sz = max(1, int(meta.slice_tokens))
        need_z, need_w = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        need_sd = bool(ctx.needs_input_grad[2])
        need_g, need_pw = bool(ctx.needs_input_grad[3]), bool(ctx.needs_input_grad[4])

        grad_per_tok = grad_output.float() / denom
        grad_z = torch.empty_like(z_flat) if need_z else None
        gw_dt = w_use.dtype if (meta.bf16_grad_w_accum and w_use.dtype == torch.bfloat16) else torch.float32
        grad_w = torch.zeros((v_pad, feat_d), device=w_use.device, dtype=gw_dt) if need_w else None
        grad_s = torch.zeros_like(s_f)
        grad_d = torch.zeros_like(d_f)
        grad_g = torch.zeros((), device=g_f.device, dtype=torch.float32)
        grad_pw = torch.zeros_like(pw_f)
        params = Op26S2FlatParams(valid_vocab=meta.valid_vocab)
        use_triton = can_use_s2_flat_triton(z_flat)
        w_t = w_use.t()

        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            z_s = z_flat[s0:s1]
            sc_s = sc_cache[s0:s1] if meta.save_scores_bf16 else torch.mm(z_s, w_t)
            ctrl_t = (s_f[s0:s1], d_f[s0:s1], g_f, targets_flat[s0:s1])
            stats = (z_all[s0:s1], i_all[s0:s1], iu_all[s0:s1], grad_per_tok)
            if use_triton:
                d_sc_s = triton_s2_u8_ce_bwd(
                    sc_s,
                    pw_f,
                    ctrl_t,
                    stats,
                    (grad_s[s0:s1], grad_d[s0:s1], grad_g, grad_pw),
                    (need_sd, need_sd, need_g, need_pw),
                    params,
                )
            else:
                d_sc_s, gs_s, gd_s, gg_s, gpw_s = fallback_s2_u8_ce_bwd(sc_s, pw_f, ctrl_t, stats, params)
                if need_sd:
                    grad_s[s0:s1] = gs_s
                    grad_d[s0:s1] = gd_s
                if need_g:
                    grad_g.add_(gg_s)
                if need_pw:
                    grad_pw.add_(gpw_s)

            if grad_z is not None:
                if z_flat.dtype == torch.float16:
                    grad_z[s0:s1] = torch.mm(d_sc_s.float(), w_use.float()).to(dtype=z_flat.dtype)
                else:
                    grad_z[s0:s1] = torch.mm(d_sc_s, w_use)
            if grad_w is not None:
                if z_flat.dtype == torch.float16:
                    grad_w.add_(torch.mm(d_sc_s.float().t(), z_s.float()))
                elif gw_dt == w_use.dtype:
                    grad_w.addmm_(d_sc_s.t(), z_s)
                else:
                    grad_w.add_(torch.mm(d_sc_s.t(), z_s).float())

        return (
            grad_z,
            grad_w.to(dtype=ctx.orig_w_dtype) if grad_w is not None else None,
            torch.stack((grad_s, grad_d), dim=0) if need_sd else None,
            grad_g if need_g else None,
            grad_pw if need_pw else None,
            None,
            None,
        )


class _FastS2FlatPerTokCEFn(torch.autograd.Function):
    """Per-token flat `V_pad = 50,304` `S2` (`u^8`) CE returning `(nll_tok, p_vocab_det)` with fused Triton bwd."""

    @staticmethod
    def forward(
        ctx: Any,
        z_flat: Tensor,
        w_vocab: Tensor,
        sd_flat: Tensor,
        gamma_c: Tensor,
        povm_w: Tensor,
        targets_flat: Tensor,
        meta: _S2FlatCEMeta,
    ) -> tuple[Tensor, Tensor]:
        n_tok, v_pad = int(z_flat.size(0)), int(w_vocab.size(0))
        slice_sz = max(1, int(meta.slice_tokens))
        dev = z_flat.device
        orig_w_dt = w_vocab.dtype
        w_use = w_vocab.to(dtype=z_flat.dtype)
        w_t = w_use.t()
        s_f, d_f, g_f, pw_f = sd_flat[0].float(), sd_flat[1].float(), gamma_c.float(), povm_w.float()
        params = Op26S2FlatParams(valid_vocab=meta.valid_vocab)
        use_triton = can_use_s2_flat_triton(z_flat)

        z_all = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        i_all = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        iu_all = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        sc_cache = torch.empty((n_tok, v_pad), device=dev, dtype=z_flat.dtype) if meta.save_scores_bf16 else z_flat.new_empty((0,))

        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            sc_s = torch.mm(z_flat[s0:s1], w_t)
            if meta.save_scores_bf16:
                sc_cache[s0:s1] = sc_s
            ctrl_s = (s_f[s0:s1], d_f[s0:s1], g_f)
            if use_triton:
                _, _, z_s, i_s, iu_s = triton_s2_u8_ce_fwd(sc_s, pw_f, ctrl_s, targets_flat[s0:s1], params)
            else:
                _, _, z_s, i_s, iu_s = fallback_s2_u8_ce_fwd(sc_s, pw_f, ctrl_s, targets_flat[s0:s1], params)
            z_all[s0:s1], i_all[s0:s1], iu_all[s0:s1] = z_s, i_s, iu_s

        t_l = targets_flat.to(torch.long)
        valid = (t_l != params.ignore_index) & (t_l >= 0) & (t_l < int(params.valid_vocab))
        nll_all = torch.where(valid, torch.log(z_all) - torch.log(i_all), z_all.new_zeros(()))
        p_det = torch.where(
            valid,
            torch.maximum(i_all / torch.maximum(z_all, z_all.new_full((), params.safe_div)), z_all.new_full((), 1.0e-30)),
            z_all.new_ones(()),
        )
        ctx.save_for_backward(z_flat, w_use, s_f, d_f, g_f, pw_f, targets_flat, z_all, i_all, iu_all, sc_cache)
        ctx.meta = meta
        ctx.orig_w_dtype = orig_w_dt
        return nll_all, p_det

    @staticmethod
    def backward(ctx: Any, grad_nll_all: Tensor, _grad_p_det: Tensor | None) -> tuple[Tensor | None, ...]:
        z_flat, w_use, s_f, d_f, g_f, pw_f, targets_flat, z_all, i_all, iu_all, sc_cache = ctx.saved_tensors
        meta: _S2FlatCEMeta = ctx.meta
        n_tok, feat_d = z_flat.shape
        v_pad = int(w_use.size(0))
        slice_sz = max(1, int(meta.slice_tokens))
        need_z, need_w = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        need_sd = bool(ctx.needs_input_grad[2])
        need_g, need_pw = bool(ctx.needs_input_grad[3]), bool(ctx.needs_input_grad[4])

        g_all = grad_nll_all.float().contiguous()
        grad_z = torch.empty_like(z_flat) if need_z else None
        gw_dt = w_use.dtype if (meta.bf16_grad_w_accum and w_use.dtype == torch.bfloat16) else torch.float32
        grad_w = torch.zeros((v_pad, feat_d), device=w_use.device, dtype=gw_dt) if need_w else None
        grad_s = torch.zeros_like(s_f)
        grad_d = torch.zeros_like(d_f)
        grad_g = torch.zeros((), device=g_f.device, dtype=torch.float32)
        grad_pw = torch.zeros_like(pw_f)
        params = Op26S2FlatParams(valid_vocab=meta.valid_vocab)
        use_triton = can_use_s2_flat_triton(z_flat)
        w_t = w_use.t()

        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            z_s = z_flat[s0:s1]
            sc_s = sc_cache[s0:s1] if meta.save_scores_bf16 else torch.mm(z_s, w_t)
            ctrl_t = (s_f[s0:s1], d_f[s0:s1], g_f, targets_flat[s0:s1])
            stats = (z_all[s0:s1], i_all[s0:s1], iu_all[s0:s1], g_all[s0:s1])
            if use_triton:
                d_sc_s = triton_s2_u8_ce_bwd(
                    sc_s, pw_f, ctrl_t, stats,
                    (grad_s[s0:s1], grad_d[s0:s1], grad_g, grad_pw),
                    (need_sd, need_sd, need_g, need_pw),
                    params,
                )
            else:
                d_sc_s, gs_s, gd_s, gg_s, gpw_s = fallback_s2_u8_ce_bwd(sc_s, pw_f, ctrl_t, stats, params)
                if need_sd:
                    grad_s[s0:s1], grad_d[s0:s1] = gs_s, gd_s
                if need_g:
                    grad_g.add_(gg_s)
                if need_pw:
                    grad_pw.add_(gpw_s)
            if grad_z is not None:
                grad_z[s0:s1] = torch.mm(d_sc_s.float(), w_use.float()).to(dtype=z_flat.dtype) if z_flat.dtype == torch.float16 else torch.mm(d_sc_s, w_use)
            if grad_w is not None:
                if z_flat.dtype == torch.float16:
                    grad_w.add_(torch.mm(d_sc_s.float().t(), z_s.float()))
                elif gw_dt == w_use.dtype:
                    grad_w.addmm_(d_sc_s.t(), z_s)
                else:
                    grad_w.add_(torch.mm(d_sc_s.t(), z_s).float())

        return (
            grad_z,
            grad_w.to(dtype=ctx.orig_w_dtype) if grad_w is not None else None,
            torch.stack((grad_s, grad_d), dim=0) if need_sd else None,
            grad_g if need_g else None,
            grad_pw if need_pw else None,
            None,
            None,
        )


def _s2_flat_slice_eval_eager(
    z_s: Tensor,
    w_t: Tensor,
    t_s: Tensor,
    s_s: Tensor,
    d_s: Tensor,
    gamma_c: Tensor,
    povm_w: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    r_raw = torch.mm(z_s, w_t).float()
    r_eff = r_raw + gamma_c * (r_raw * r_raw * r_raw)
    u = 1.0 + OP26_S2F_FOCK_SCALE * (s_s.unsqueeze(-1) * r_eff - d_s.unsqueeze(-1))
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

    t_l = t_s.to(torch.long)
    valid = (t_l != OP26_S2F_IGNORE_INDEX) & (t_l >= 0) & (t_l < w_t.size(1))
    safe_t = torch.where(valid, t_l, t_l.new_zeros(()))
    u_y = u.gather(dim=-1, index=safe_t.unsqueeze(-1)).squeeze(-1)
    rad_y = torch.sqrt(u_y * u_y + OP26_S2F_RAMP_EPS)
    up_y = torch.where(
        u_y >= 0.0,
        0.5 * (u_y + rad_y),
        0.5 * OP26_S2F_RAMP_EPS / torch.maximum(rad_y + u_y.abs(), u_y.new_full((), OP26_S2F_SAFE_DIV)),
    )
    us_y = up_y * inv_u
    uy2 = us_y * us_y
    uy4 = uy2 * uy2
    wp_y = povm_w.gather(dim=0, index=safe_t)
    i_tgt = torch.maximum(wp_y * (uy4 * uy4) + OP26_S2F_FLOOR * iu8, z_sum.new_full((), OP26_S2F_SAFE_DIV))
    nll_s = torch.where(valid, torch.log(z_sum) - torch.log(i_tgt), z_sum.new_zeros(())).sum()
    hits_s = ((intens.argmax(dim=-1) == safe_t) & valid).sum(dtype=torch.int64)
    return nll_s, hits_s, valid.sum(dtype=torch.int64)


_s2_flat_slice_eval_compiled = torch.compile(_s2_flat_slice_eval_eager, dynamic=False)


class Option26R1HomodynePlusReadout(nn.Module):
    """Upgraded flat `2b_r1_homodyne_plus`: `r -> 1` ket + tied flat `S2` (`u^8`) + `vac_proj`/`lo_proj`."""

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        rank: int = 2,
        valid_vocab_size: int = OP26_RO_VALID_VOCAB,
        slice_tokens: int = OP26_HPLUS_SLICE_TOKENS,
        save_scores_bf16: bool = True,
        quadrature_init: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ri = 2 * self.d_model
        self.valid_vocab_size = int(valid_vocab_size)
        self.padded_vocab_size = align_vocab_size(self.valid_vocab_size)
        self.slice_tokens = int(slice_tokens)
        self.save_scores_bf16 = bool(save_scores_bf16)
        dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        self.compressor = BeamToKetReadoutCompressor(
            d_model=d_model, num_heads=num_heads, rank=rank, quadrature_init=bool(quadrature_init)
        )
        self.b_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.lo_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.coinc_raw = nn.Parameter(torch.tensor(OP26_A2_COINC_INIT_RAW, dtype=torch.float32))
        self.vac_proj = nn.Linear(self.d_ri, OP26_A2_VAC_DIM, bias=False, dtype=dt)
        self.lo_proj = nn.Linear(self.d_ri, 1, bias=False, dtype=dt)
        nn.init.zeros_(self.vac_proj.weight)
        nn.init.zeros_(self.lo_proj.weight)
        self.povm_theta = nn.Parameter(torch.zeros((self.valid_vocab_size,), dtype=torch.float32))
        self._eval_w_vocab: Tensor | None = None
        self._eval_povm_w: Tensor | None = None

    def _compute_ctrl_and_scalars(self, z_flat: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        beta_eff = compute_capped_beta_eff_torch(
            self.b_raw, self.d_ri, W110_CUDA_BETA_FLOOR_FRAC, W110_CUDA_BETA_SLOPE, W110_CUDA_BETA_MAX
        )
        zp = z_flat.to(self.vac_proj.weight.dtype)
        vac_amp = self.vac_proj(zp).float()
        s_row = beta_eff * torch.rsqrt(1.0 + (vac_amp * vac_amp).sum(dim=-1))
        lo_raw = self.lo_proj(zp).float().squeeze(-1) + self.lo_bias.float()
        d_row = OP26_A2_LO_DETUNE_MAX * (lo_raw * torch.rsqrt(1.0 + lo_raw * lo_raw))
        g_r = self.coinc_raw.float()
        gamma_c = OP26_A2_COINC_MAX * ((g_r * g_r) / (1.0 + g_r * g_r))
        povm_w = positive_povm_weights_torch(
            self.povm_theta, torch.ones((self.valid_vocab_size,), device=z_flat.device, dtype=torch.float32)
        )
        return s_row, d_row, gamma_c, povm_w, beta_eff

    @torch.no_grad()
    def prepare_eval_cache(self, embed: Any) -> None:
        dt = torch.bfloat16 if self.b_raw.is_cuda else torch.float32
        self._eval_w_vocab = fast_pack_vocab_padded_bf16(
            embed.psi_re, embed.psi_im, self.valid_vocab_size, self.padded_vocab_size, target_dtype=dt
        )
        self._eval_povm_w = positive_povm_weights_torch(
            self.povm_theta, torch.ones((self.valid_vocab_size,), device=self.povm_theta.device, dtype=torch.float32)
        )

    @torch.no_grad()
    def invalidate_eval_cache(self) -> None:
        self._eval_w_vocab = None
        self._eval_povm_w = None

    def forward_loss(self, x_beam: Tensor, targets: Tensor, embed: Any) -> tuple[Tensor, dict[str, Tensor]]:
        z_flat = self.compressor(x_beam)
        w_vocab = fast_pack_vocab_padded_bf16(
            embed.psi_re, embed.psi_im, self.valid_vocab_size, self.padded_vocab_size, target_dtype=z_flat.dtype
        )
        s_row, d_row, gamma_c, povm_w, beta_eff = self._compute_ctrl_and_scalars(z_flat)
        meta = _S2FlatCEMeta(
            slice_tokens=self.slice_tokens,
            valid_vocab=self.valid_vocab_size,
            save_scores_bf16=self.save_scores_bf16,
            bf16_grad_w_accum=True,
        )
        sd_flat = torch.stack((s_row, d_row), dim=0)
        loss = _FastS2FlatCEFn.apply(z_flat, w_vocab, sd_flat, gamma_c, povm_w, targets.reshape(-1), meta)
        return loss, {"readout_scale": beta_eff.detach()}

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(self, x_beam: Tensor, targets: Tensor, embed: Any) -> tuple[float, float, int]:
        z_flat = self.compressor(x_beam)
        w_vocab = self._eval_w_vocab
        if w_vocab is None or w_vocab.device != z_flat.device:
            w_vocab = fast_pack_vocab_padded_bf16(
                embed.psi_re, embed.psi_im, self.valid_vocab_size, self.padded_vocab_size, target_dtype=z_flat.dtype
            )
        w_t = w_vocab[: self.valid_vocab_size].to(dtype=z_flat.dtype).t()
        s_row, d_row, gamma_c, povm_w_live, _ = self._compute_ctrl_and_scalars(z_flat)
        povm_w = self._eval_povm_w if self._eval_povm_w is not None else povm_w_live
        t_flat = targets.reshape(-1)
        n_tok = int(z_flat.size(0))
        use_c = bool(z_flat.is_cuda and torch._C._len_torch_dispatch_stack() == 0)
        nll_acc = z_flat.new_zeros((), dtype=torch.float32)
        hits_acc = z_flat.new_zeros((), dtype=torch.int64)
        tok_acc = z_flat.new_zeros((), dtype=torch.int64)
        for s0 in range(0, n_tok, self.slice_tokens):
            s1 = min(n_tok, s0 + self.slice_tokens)
            fn = _s2_flat_slice_eval_compiled if (use_c and (s1 - s0) == self.slice_tokens) else _s2_flat_slice_eval_eager
            nll_s, h_s, c_s = fn(z_flat[s0:s1], w_t, t_flat[s0:s1], s_row[s0:s1], d_row[s0:s1], gamma_c, povm_w)
            nll_acc = nll_acc + nll_s
            hits_acc = hits_acc + h_s
            tok_acc = tok_acc + c_s
        return float(nll_acc.item()), float(hits_acc.item()), int(tok_acc.item())


__all__ = [
    "OP26_HPLUS_SLICE_TOKENS",
    "Option26R1HomodynePlusReadout",
]
