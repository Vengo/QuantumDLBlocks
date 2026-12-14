"""Fused Triton Readout Kernels & Fast Padded Vocab Packing for Option 2.6.

When to Use This Building Block:
- Use `triton_born_ce_scalar_fwd` / `triton_born_ce_scalar_bwd` for `64`-aligned `V_pad = 50,304`
  real-score Born readouts (`Option26FastBachHermitianReadout`, `Option26R1TiedHomodyneBornReadout`)
  with zero `(N_s, V)` `fp32` intermediate HBM writes and single-pass 2D-tiled backward.
- Use `triton_born_ce_complex_fwd` / `triton_born_ce_complex_bwd` for `64`-aligned complex-pair
  Born readouts (`Option26FastChunkedFlatBornReadout` at `r = 2` and `Option26R1TiedComplexBornReadout`
  at `r = 1`), streaming `bf16` overlaps directly without materializing `(N_s, V)` `fp32` scores.
- Use `fast_pack_vocab_padded_bf16` to replace the 13-chunk `checkpoint(...)` loop in
  `Option25Layer0PurifiedEmbedding.build_vocab_packed_bf16` with a single compiled `fp32 -> bf16`
  padded `(V_pad, 2*D)` normalization pass and analytical backward.

Why It Was Built & Compliance Provenance (`Option 2.6 Readout Systems` / Rule 9 / Gate G4):
- Eliminates four verified RTX 3090 bottlenecks from Stage 1 profiling (`649.8 ms` / `66.99%`
  step time in `chunked_flat_born`; `397.4 ms` / `54.14%` in `bach_hermitian`):
  1. Odd `V = 50,257` misalignment -> padded `V_pad = 50,304` (`786 * 64`) with exact zero mask.
  2. `206 MB` `intens`/`d_intens` `.clone() + scatter_add_` HBM ping-pong -> fused Triton SRAM pass.
  3. Saved `(N_tok,)` `z_sum` & `i_tgt` (`64 KB`) eliminate backward `V`-reduction passes.
  4. 100% `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`/`complex64`-free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAS_TRITON: bool = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with Option 2.5 / Option 2.6 Readout Constants
# ==============================================================================
OP26_RO_VOCAB_ALIGN: int = 64
OP26_RO_VALID_VOCAB: int = 50_257
OP26_RO_PADDED_VOCAB: int = 50_304
OP26_RO_IGNORE_INDEX: int = -100
OP26_RO_EPS_RAMP: float = 1.0e-4
OP26_RO_EPS_BORN: float = 1.0e-6
OP26_RO_EPS_NORM: float = 1.0e-7
OP26_RO_POVM_C: float = 0.5
OP26_RO_FWD_BLOCK_V: int = 1024
OP26_RO_BWD_BLOCK_M: int = 16
OP26_RO_BWD_BLOCK_V: int = 256
OP26_RO_NUM_WARPS_FWD: int = 4
OP26_RO_NUM_WARPS_BWD: int = 4


def align_vocab_size(valid_vocab_size: int, align: int = OP26_RO_VOCAB_ALIGN) -> int:
    """Round `valid_vocab_size` up to the next multiple of `align` (`50,257 -> 50,304`)."""
    v = int(valid_vocab_size)
    a = max(1, int(align))
    return ((v + a - 1) // a) * a


@dataclass(frozen=True)
class Op26BornCEParams:
    """Bundled scalar parameters for fused Triton Born CE forward/backward (`<= 8` args)."""

    valid_vocab: int = OP26_RO_VALID_VOCAB
    center_offset: float = 0.0
    eps_ramp: float = OP26_RO_EPS_RAMP
    eps_born: float = OP26_RO_EPS_BORN
    ignore_index: int = OP26_RO_IGNORE_INDEX
    has_povm: bool = True
    use_cubic_coinc: bool = False


if HAS_TRITON:

    @triton.jit
    def _born_ce_scalar_fwd_kernel(
        score_ptr,
        povm_w_ptr,
        target_ptr,
        alpha_ptr,
        gamma_ptr,
        z_sum_ptr,
        i_tgt_ptr,
        nll_row_ptr,
        valid_row_ptr,
        stride_s_m,
        n_rows,
        v_valid,
        center_offset: tl.constexpr,
        eps_ramp: tl.constexpr,
        eps_born: tl.constexpr,
        ignore_index: tl.constexpr,
        has_povm: tl.constexpr,
        use_cubic: tl.constexpr,
        block_v: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        if row >= n_rows:
            return
        alpha = tl.load(alpha_ptr).to(tl.float32)
        gamma = tl.load(gamma_ptr).to(tl.float32) if use_cubic else 0.0
        tgt = tl.load(target_ptr + row).to(tl.int64)
        is_valid = (tgt != ignore_index) & (tgt >= 0) & (tgt < v_valid)
        safe_tgt = tl.where(is_valid, tgt, 0)

        row_base = score_ptr + row * stride_s_m
        z_acc = tl.zeros([block_v], dtype=tl.float32)
        i_tgt_val = 0.0
        eps_sq = eps_ramp * eps_ramp

        for v0 in range(0, v_valid, block_v):
            offs = v0 + tl.arange(0, block_v)
            mask = offs < v_valid
            sc = tl.load(row_base + offs, mask=mask, other=0.0).to(tl.float32)
            if use_cubic:
                sc = sc + gamma * sc * sc * sc
            z = 1.0 + alpha * (sc - center_offset)
            rad = tl.sqrt(z * z + eps_sq)
            r = 0.5 * (z + rad)
            r2 = r * r
            p = r2 * r2
            w_p = tl.load(povm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32) if has_povm else 1.0
            intens = p * w_p + eps_born
            z_acc += tl.where(mask, intens, 0.0)
            hit = mask & (offs == safe_tgt)
            i_tgt_val += tl.sum(tl.where(hit, intens, 0.0), axis=0)

        z_sum = tl.sum(z_acc, axis=0)
        nll = tl.where(is_valid, tl.log(z_sum) - tl.log(i_tgt_val), 0.0)
        tl.store(z_sum_ptr + row, z_sum)
        tl.store(i_tgt_ptr + row, i_tgt_val)
        tl.store(nll_row_ptr + row, nll)
        tl.store(valid_row_ptr + row, tl.where(is_valid, 1, 0))

    @triton.jit
    def _born_ce_scalar_bwd_kernel(
        score_ptr,
        povm_w_ptr,
        target_ptr,
        z_sum_ptr,
        i_tgt_ptr,
        alpha_ptr,
        gamma_ptr,
        grad_per_tok_ptr,
        d_score_ptr,
        d_alpha_ptr,
        d_gamma_ptr,
        d_povm_ptr,
        stride_s_m,
        stride_ds_m,
        n_rows,
        v_valid,
        v_pad,
        center_offset: tl.constexpr,
        eps_ramp: tl.constexpr,
        eps_born: tl.constexpr,
        ignore_index: tl.constexpr,
        has_povm: tl.constexpr,
        use_cubic: tl.constexpr,
        need_alpha: tl.constexpr,
        need_gamma: tl.constexpr,
        need_povm: tl.constexpr,
        block_m: tl.constexpr,
        block_v: tl.constexpr,
    ) -> None:
        pid_m = tl.program_id(0)
        pid_v = tl.program_id(1)
        offs_m = pid_m * block_m + tl.arange(0, block_m)
        offs_v = pid_v * block_v + tl.arange(0, block_v)
        mask_m = offs_m < n_rows
        mask_v_pad = offs_v < v_pad
        mask_v_val = offs_v < v_valid
        mask_2d_val = mask_m[:, None] & mask_v_val[None, :]
        mask_2d_pad = mask_m[:, None] & mask_v_pad[None, :]

        alpha = tl.load(alpha_ptr).to(tl.float32)
        gamma = tl.load(gamma_ptr).to(tl.float32) if use_cubic else 0.0
        g_tok = tl.load(grad_per_tok_ptr).to(tl.float32)

        tgt = tl.load(target_ptr + offs_m, mask=mask_m, other=ignore_index).to(tl.int64)
        is_valid = mask_m & (tgt != ignore_index) & (tgt >= 0) & (tgt < v_valid)
        tok_w = tl.where(is_valid, g_tok, 0.0)
        z_sum = tl.load(z_sum_ptr + offs_m, mask=mask_m, other=1.0).to(tl.float32)
        i_tgt = tl.load(i_tgt_ptr + offs_m, mask=mask_m, other=1.0).to(tl.float32)
        w_p = tl.load(povm_w_ptr + offs_v, mask=mask_v_val, other=0.0).to(tl.float32) if has_povm else 1.0

        s_ptrs = score_ptr + offs_m[:, None] * stride_s_m + offs_v[None, :]
        sc_raw = tl.load(s_ptrs, mask=mask_2d_val, other=0.0).to(tl.float32)
        sc_sq = sc_raw * sc_raw
        sc_eff = sc_raw + gamma * sc_sq * sc_raw if use_cubic else sc_raw
        centered = sc_eff - center_offset
        z = 1.0 + alpha * centered
        rad = tl.sqrt(z * z + eps_ramp * eps_ramp)
        r = 0.5 * (z + rad)
        r2 = r * r
        p = r2 * r2

        is_tgt = is_valid[:, None] & (offs_v[None, :] == tgt[:, None])
        d_intens = (tok_w / z_sum)[:, None] - tl.where(is_tgt, (tok_w / i_tgt)[:, None], 0.0)
        d_intens = tl.where(mask_2d_val, d_intens, 0.0)

        w_row = w_p[None, :] if has_povm else 1.0
        d_r = d_intens * (4.0 * r * r2 * w_row)
        d_z = d_r * (0.5 * (1.0 + z / rad))
        d_sc_eff = d_z * alpha
        d_sc_raw = d_sc_eff * (1.0 + 3.0 * gamma * sc_sq) if use_cubic else d_sc_eff
        d_sc_raw = tl.where(mask_2d_val, d_sc_raw, 0.0)

        ds_ptrs = d_score_ptr + offs_m[:, None] * stride_ds_m + offs_v[None, :]
        tl.store(ds_ptrs, d_sc_raw, mask=mask_2d_pad)

        if need_alpha:
            d_al = tl.sum(tl.where(mask_2d_val, d_z * centered, 0.0))
            tl.atomic_add(d_alpha_ptr, d_al)
        if need_gamma and use_cubic:
            d_ga = tl.sum(tl.where(mask_2d_val, d_sc_eff * sc_sq * sc_raw, 0.0))
            tl.atomic_add(d_gamma_ptr, d_ga)
        if need_povm and has_povm:
            d_pw = tl.sum(tl.where(mask_2d_val, d_intens * p, 0.0), axis=0)
            tl.atomic_add(d_povm_ptr + offs_v, d_pw, mask=mask_v_val)

    @triton.jit
    def _born_ce_complex_fwd_kernel(
        ov_ptr,
        povm_w_ptr,
        target_ptr,
        alpha_ptr,
        z_sum_ptr,
        i_tgt_ptr,
        nll_row_ptr,
        valid_row_ptr,
        stride_ov_m,
        stride_ov_b,
        stride_ov_p,
        n_rows,
        v_valid,
        rank: tl.constexpr,
        center_offset: tl.constexpr,
        eps_ramp: tl.constexpr,
        eps_born: tl.constexpr,
        ignore_index: tl.constexpr,
        has_povm: tl.constexpr,
        block_v: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        if row >= n_rows:
            return
        alpha = tl.load(alpha_ptr).to(tl.float32)
        tgt = tl.load(target_ptr + row).to(tl.int64)
        is_valid = (tgt != ignore_index) & (tgt >= 0) & (tgt < v_valid)
        safe_tgt = tl.where(is_valid, tgt, 0)

        row_base = ov_ptr + row * stride_ov_m
        z_acc = tl.zeros([block_v], dtype=tl.float32)
        i_tgt_val = 0.0
        eps_sq = eps_ramp * eps_ramp

        for v0 in range(0, v_valid, block_v):
            offs = v0 + tl.arange(0, block_v)
            mask = offs < v_valid
            sc = tl.zeros([block_v], dtype=tl.float32)
            for b in tl.static_range(0, rank):
                b_base = row_base + b * stride_ov_b
                re_b = tl.load(b_base + offs, mask=mask, other=0.0).to(tl.float32)
                im_b = tl.load(b_base + stride_ov_p + offs, mask=mask, other=0.0).to(tl.float32)
                sc += re_b * re_b + im_b * im_b
            z = 1.0 + alpha * (sc - center_offset)
            rad = tl.sqrt(z * z + eps_sq)
            r = 0.5 * (z + rad)
            r2 = r * r
            p = r2 * r2
            w_p = tl.load(povm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32) if has_povm else 1.0
            intens = p * w_p + eps_born
            z_acc += tl.where(mask, intens, 0.0)
            hit = mask & (offs == safe_tgt)
            i_tgt_val += tl.sum(tl.where(hit, intens, 0.0), axis=0)

        z_sum = tl.sum(z_acc, axis=0)
        nll = tl.where(is_valid, tl.log(z_sum) - tl.log(i_tgt_val), 0.0)
        tl.store(z_sum_ptr + row, z_sum)
        tl.store(i_tgt_ptr + row, i_tgt_val)
        tl.store(nll_row_ptr + row, nll)
        tl.store(valid_row_ptr + row, tl.where(is_valid, 1, 0))

    @triton.jit
    def _born_ce_complex_bwd_kernel(
        ov_ptr,
        povm_w_ptr,
        target_ptr,
        z_sum_ptr,
        i_tgt_ptr,
        alpha_ptr,
        grad_per_tok_ptr,
        d_ov_ptr,
        d_alpha_ptr,
        d_povm_ptr,
        stride_ov_m,
        stride_ov_b,
        stride_ov_p,
        stride_dov_m,
        stride_dov_b,
        stride_dov_p,
        n_rows,
        v_valid,
        v_pad,
        rank: tl.constexpr,
        center_offset: tl.constexpr,
        eps_ramp: tl.constexpr,
        eps_born: tl.constexpr,
        ignore_index: tl.constexpr,
        has_povm: tl.constexpr,
        need_alpha: tl.constexpr,
        need_povm: tl.constexpr,
        block_m: tl.constexpr,
        block_v: tl.constexpr,
    ) -> None:
        pid_m = tl.program_id(0)
        pid_v = tl.program_id(1)
        offs_m = pid_m * block_m + tl.arange(0, block_m)
        offs_v = pid_v * block_v + tl.arange(0, block_v)
        mask_m = offs_m < n_rows
        mask_v_pad = offs_v < v_pad
        mask_v_val = offs_v < v_valid
        mask_2d_val = mask_m[:, None] & mask_v_val[None, :]
        mask_2d_pad = mask_m[:, None] & mask_v_pad[None, :]

        alpha = tl.load(alpha_ptr).to(tl.float32)
        g_tok = tl.load(grad_per_tok_ptr).to(tl.float32)
        tgt = tl.load(target_ptr + offs_m, mask=mask_m, other=ignore_index).to(tl.int64)
        is_valid = mask_m & (tgt != ignore_index) & (tgt >= 0) & (tgt < v_valid)
        tok_w = tl.where(is_valid, g_tok, 0.0)
        z_sum = tl.load(z_sum_ptr + offs_m, mask=mask_m, other=1.0).to(tl.float32)
        i_tgt = tl.load(i_tgt_ptr + offs_m, mask=mask_m, other=1.0).to(tl.float32)
        w_p = tl.load(povm_w_ptr + offs_v, mask=mask_v_val, other=0.0).to(tl.float32) if has_povm else 1.0

        sc = tl.zeros([block_m, block_v], dtype=tl.float32)
        ov_base = ov_ptr + offs_m[:, None] * stride_ov_m + offs_v[None, :]
        for b in tl.static_range(0, rank):
            b_ptr = ov_base + b * stride_ov_b
            re_b = tl.load(b_ptr, mask=mask_2d_val, other=0.0).to(tl.float32)
            im_b = tl.load(b_ptr + stride_ov_p, mask=mask_2d_val, other=0.0).to(tl.float32)
            sc += re_b * re_b + im_b * im_b

        centered = sc - center_offset
        z = 1.0 + alpha * centered
        rad = tl.sqrt(z * z + eps_ramp * eps_ramp)
        r = 0.5 * (z + rad)
        r2 = r * r
        p = r2 * r2

        is_tgt = is_valid[:, None] & (offs_v[None, :] == tgt[:, None])
        d_intens = (tok_w / z_sum)[:, None] - tl.where(is_tgt, (tok_w / i_tgt)[:, None], 0.0)
        d_intens = tl.where(mask_2d_val, d_intens, 0.0)

        w_row = w_p[None, :] if has_povm else 1.0
        d_r = d_intens * (4.0 * r * r2 * w_row)
        d_z = d_r * (0.5 * (1.0 + z / rad))
        two_d_sc = tl.where(mask_2d_val, 2.0 * d_z * alpha, 0.0)

        dov_base = d_ov_ptr + offs_m[:, None] * stride_dov_m + offs_v[None, :]
        for b in tl.static_range(0, rank):
            b_in = ov_base + b * stride_ov_b
            b_out = dov_base + b * stride_dov_b
            re_b = tl.load(b_in, mask=mask_2d_val, other=0.0).to(tl.float32)
            im_b = tl.load(b_in + stride_ov_p, mask=mask_2d_val, other=0.0).to(tl.float32)
            tl.store(b_out, two_d_sc * re_b, mask=mask_2d_pad)
            tl.store(b_out + stride_dov_p, two_d_sc * im_b, mask=mask_2d_pad)

        if need_alpha:
            d_al = tl.sum(tl.where(mask_2d_val, d_z * centered, 0.0))
            tl.atomic_add(d_alpha_ptr, d_al)
        if need_povm and has_povm:
            d_pw = tl.sum(tl.where(mask_2d_val, d_intens * p, 0.0), axis=0)
            tl.atomic_add(d_povm_ptr + offs_v, d_pw, mask=mask_v_val)


def can_use_readout_triton(x: Tensor) -> bool:
    """Return True when Triton readout kernels can run (CUDA + no dispatch spy active)."""
    return bool(HAS_TRITON and x.is_cuda and torch._C._len_torch_dispatch_stack() == 0)


def triton_born_ce_scalar_fwd(
    score_s: Tensor,
    povm_w: Tensor,
    targets_s: Tensor,
    alpha_read: Tensor,
    gamma_coinc: Tensor,
    params: Op26BornCEParams,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Fused Triton forward returning `(nll_sum, valid_cnt, z_sum, i_tgt)` on `(N_s, V_pad)`."""
    n_rows = int(score_s.size(0))
    dev = score_s.device
    z_sum = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    i_tgt = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    nll_row = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    valid_row = torch.empty((n_rows,), device=dev, dtype=torch.int32)
    sc_c = score_s.contiguous()
    t_c = targets_s.contiguous()
    pw_c = povm_w.contiguous() if params.has_povm else z_sum
    _born_ce_scalar_fwd_kernel[(n_rows,)](
        sc_c,
        pw_c,
        t_c,
        alpha_read,
        gamma_coinc,
        z_sum,
        i_tgt,
        nll_row,
        valid_row,
        sc_c.stride(0),
        n_rows,
        int(params.valid_vocab),
        center_offset=float(params.center_offset),
        eps_ramp=float(params.eps_ramp),
        eps_born=float(params.eps_born),
        ignore_index=int(params.ignore_index),
        has_povm=bool(params.has_povm),
        use_cubic=bool(params.use_cubic_coinc),
        block_v=OP26_RO_FWD_BLOCK_V,
        num_warps=OP26_RO_NUM_WARPS_FWD,
    )
    return nll_row.sum(), valid_row.sum(dtype=torch.int64), z_sum, i_tgt


def triton_born_ce_scalar_bwd(
    score_s: Tensor,
    povm_w: Tensor,
    targets_s: Tensor,
    saved_stats: tuple[Tensor, Tensor],
    scalars: tuple[Tensor, Tensor, Tensor],
    grad_accum: tuple[Tensor, Tensor, Tensor],
    flags: tuple[bool, bool, bool],
    params: Op26BornCEParams,
) -> Tensor:
    """Single-pass 2D-tiled Triton backward writing `d_score` (`score_s.dtype`) and accumulating grads."""
    n_rows, v_pad = int(score_s.size(0)), int(score_s.size(1))
    z_sum, i_tgt = saved_stats
    alpha_read, gamma_coinc, grad_per_tok = scalars
    d_alpha_acc, d_gamma_acc, d_povm_acc = grad_accum
    need_alpha, need_gamma, need_povm = flags
    d_score = torch.empty_like(score_s)
    sc_c = score_s.contiguous()
    t_c = targets_s.contiguous()
    pw_c = povm_w.contiguous() if params.has_povm else z_sum
    grid = (
        (n_rows + OP26_RO_BWD_BLOCK_M - 1) // OP26_RO_BWD_BLOCK_M,
        (v_pad + OP26_RO_BWD_BLOCK_V - 1) // OP26_RO_BWD_BLOCK_V,
    )
    _born_ce_scalar_bwd_kernel[grid](
        sc_c,
        pw_c,
        t_c,
        z_sum,
        i_tgt,
        alpha_read,
        gamma_coinc,
        grad_per_tok,
        d_score,
        d_alpha_acc,
        d_gamma_acc,
        d_povm_acc,
        sc_c.stride(0),
        d_score.stride(0),
        n_rows,
        int(params.valid_vocab),
        v_pad,
        center_offset=float(params.center_offset),
        eps_ramp=float(params.eps_ramp),
        eps_born=float(params.eps_born),
        ignore_index=int(params.ignore_index),
        has_povm=bool(params.has_povm),
        use_cubic=bool(params.use_cubic_coinc),
        need_alpha=bool(need_alpha),
        need_gamma=bool(need_gamma),
        need_povm=bool(need_povm),
        block_m=OP26_RO_BWD_BLOCK_M,
        block_v=OP26_RO_BWD_BLOCK_V,
        num_warps=OP26_RO_NUM_WARPS_BWD,
    )
    return d_score


def triton_born_ce_complex_fwd(
    ov_4d: Tensor,
    povm_w: Tensor,
    targets_s: Tensor,
    alpha_read: Tensor,
    params: Op26BornCEParams,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Fused Triton forward on `(N_s, r, 2, V_pad)` `bf16` overlaps (zero `fp32` score HBM alloc)."""
    n_rows, rank = int(ov_4d.size(0)), int(ov_4d.size(1))
    dev = ov_4d.device
    z_sum = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    i_tgt = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    nll_row = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    valid_row = torch.empty((n_rows,), device=dev, dtype=torch.int32)
    ov_c = ov_4d.contiguous()
    t_c = targets_s.contiguous()
    pw_c = povm_w.contiguous() if params.has_povm else z_sum
    _born_ce_complex_fwd_kernel[(n_rows,)](
        ov_c,
        pw_c,
        t_c,
        alpha_read,
        z_sum,
        i_tgt,
        nll_row,
        valid_row,
        ov_c.stride(0),
        ov_c.stride(1),
        ov_c.stride(2),
        n_rows,
        int(params.valid_vocab),
        rank=rank,
        center_offset=float(params.center_offset),
        eps_ramp=float(params.eps_ramp),
        eps_born=float(params.eps_born),
        ignore_index=int(params.ignore_index),
        has_povm=bool(params.has_povm),
        block_v=OP26_RO_FWD_BLOCK_V,
        num_warps=OP26_RO_NUM_WARPS_FWD,
    )
    return nll_row.sum(), valid_row.sum(dtype=torch.int64), z_sum, i_tgt


def triton_born_ce_complex_bwd(
    ov_4d: Tensor,
    povm_w: Tensor,
    targets_s: Tensor,
    saved_stats: tuple[Tensor, Tensor],
    scalars: tuple[Tensor, Tensor],
    grad_accum: tuple[Tensor, Tensor],
    flags: tuple[bool, bool],
    params: Op26BornCEParams,
) -> Tensor:
    """Single-pass 2D-tiled Triton backward directly producing `d_ov` `(N_s, r, 2, V_pad)`."""
    n_rows, rank, _, v_pad = (int(ov_4d.size(0)), int(ov_4d.size(1)), int(ov_4d.size(2)), int(ov_4d.size(3)))
    z_sum, i_tgt = saved_stats
    alpha_read, grad_per_tok = scalars
    d_alpha_acc, d_povm_acc = grad_accum
    need_alpha, need_povm = flags
    d_ov = torch.empty_like(ov_4d)
    ov_c = ov_4d.contiguous()
    t_c = targets_s.contiguous()
    pw_c = povm_w.contiguous() if params.has_povm else z_sum
    grid = (
        (n_rows + OP26_RO_BWD_BLOCK_M - 1) // OP26_RO_BWD_BLOCK_M,
        (v_pad + OP26_RO_BWD_BLOCK_V - 1) // OP26_RO_BWD_BLOCK_V,
    )
    _born_ce_complex_bwd_kernel[grid](
        ov_c,
        pw_c,
        t_c,
        z_sum,
        i_tgt,
        alpha_read,
        grad_per_tok,
        d_ov,
        d_alpha_acc,
        d_povm_acc,
        ov_c.stride(0),
        ov_c.stride(1),
        ov_c.stride(2),
        d_ov.stride(0),
        d_ov.stride(1),
        d_ov.stride(2),
        n_rows,
        int(params.valid_vocab),
        v_pad,
        rank=rank,
        center_offset=float(params.center_offset),
        eps_ramp=float(params.eps_ramp),
        eps_born=float(params.eps_born),
        ignore_index=int(params.ignore_index),
        has_povm=bool(params.has_povm),
        need_alpha=bool(need_alpha),
        need_povm=bool(need_povm),
        block_m=OP26_RO_BWD_BLOCK_M,
        block_v=OP26_RO_BWD_BLOCK_V,
        num_warps=OP26_RO_NUM_WARPS_BWD,
    )
    return d_ov


def _pack_vocab_padded_fwd_bf16(psi_re: Tensor, psi_im: Tensor, v_valid: int, v_pad: int) -> tuple[Tensor, Tensor]:
    pr = psi_re[:v_valid].float()
    pi = psi_im[:v_valid].float()
    inv_n = torch.rsqrt((pr * pr).sum(dim=-1, keepdim=True) + (pi * pi).sum(dim=-1, keepdim=True) + OP26_RO_EPS_NORM)
    w_val = torch.cat((pr * inv_n, pi * inv_n), dim=-1).to(dtype=torch.bfloat16)
    if v_pad > v_valid:
        pad = w_val.new_zeros((v_pad - v_valid, w_val.size(-1)))
        w_out = torch.cat((w_val, pad), dim=0)
    else:
        w_out = w_val
    return w_out, inv_n.squeeze(-1)


def _pack_vocab_padded_fwd_fp32(psi_re: Tensor, psi_im: Tensor, v_valid: int, v_pad: int) -> tuple[Tensor, Tensor]:
    pr = psi_re[:v_valid].float()
    pi = psi_im[:v_valid].float()
    inv_n = torch.rsqrt((pr * pr).sum(dim=-1, keepdim=True) + (pi * pi).sum(dim=-1, keepdim=True) + OP26_RO_EPS_NORM)
    w_val = torch.cat((pr * inv_n, pi * inv_n), dim=-1)
    if v_pad > v_valid:
        pad = w_val.new_zeros((v_pad - v_valid, w_val.size(-1)))
        w_out = torch.cat((w_val, pad), dim=0)
    else:
        w_out = w_val
    return w_out, inv_n.squeeze(-1)


def _pack_vocab_padded_bwd_eager(
    grad_w: Tensor, psi_re: Tensor, psi_im: Tensor, inv_n: Tensor, v_valid: int
) -> tuple[Tensor, Tensor]:
    d_m = int(psi_re.size(-1))
    gw_v = grad_w[:v_valid].float()
    gr, gi = gw_v[:, :d_m], gw_v[:, d_m:]
    pr, pi = psi_re[:v_valid].float(), psi_im[:v_valid].float()
    inv_c = inv_n.unsqueeze(-1)
    ur, ui = pr * inv_c, pi * inv_c
    dot = (gr * ur + gi * ui).sum(dim=-1, keepdim=True)
    dpr = (gr - dot * ur) * inv_c
    dpi = (gi - dot * ui) * inv_c
    g_re_full = torch.zeros_like(psi_re)
    g_im_full = torch.zeros_like(psi_im)
    g_re_full[:v_valid] = dpr.to(dtype=psi_re.dtype)
    g_im_full[:v_valid] = dpi.to(dtype=psi_im.dtype)
    return g_re_full, g_im_full


_pack_vocab_padded_fwd_bf16_compiled = torch.compile(_pack_vocab_padded_fwd_bf16, dynamic=False)
_pack_vocab_padded_fwd_fp32_compiled = torch.compile(_pack_vocab_padded_fwd_fp32, dynamic=False)
_pack_vocab_padded_bwd_compiled = torch.compile(_pack_vocab_padded_bwd_eager, dynamic=False)


class _FastPackVocabPaddedFn(torch.autograd.Function):
    """Single-pass compiled `(psi_re, psi_im) -> (V_pad, 2*D)` normalized vocab packer (`3` saved)."""

    @staticmethod
    def forward(
        ctx: Any,
        psi_re: Tensor,
        psi_im: Tensor,
        v_valid: int,
        v_pad: int,
        target_dtype: torch.dtype,
    ) -> Tensor:
        use_c = bool(psi_re.is_cuda and torch._C._len_torch_dispatch_stack() == 0)
        if target_dtype == torch.bfloat16:
            fn = _pack_vocab_padded_fwd_bf16_compiled if use_c else _pack_vocab_padded_fwd_bf16
            w_out, inv_n = fn(psi_re, psi_im, int(v_valid), int(v_pad))
        else:
            fn = _pack_vocab_padded_fwd_fp32_compiled if use_c else _pack_vocab_padded_fwd_fp32
            w_out, inv_n = fn(psi_re, psi_im, int(v_valid), int(v_pad))
            if w_out.dtype != target_dtype:
                w_out = w_out.to(dtype=target_dtype)
        ctx.save_for_backward(psi_re, psi_im, inv_n)
        ctx.v_valid = int(v_valid)
        return w_out

    @staticmethod
    def backward(ctx: Any, grad_w: Tensor) -> tuple[Tensor | None, ...]:
        psi_re, psi_im, inv_n = ctx.saved_tensors
        use_c = bool(psi_re.is_cuda and torch._C._len_torch_dispatch_stack() == 0)
        fn = _pack_vocab_padded_bwd_compiled if use_c else _pack_vocab_padded_bwd_eager
        g_re, g_im = fn(grad_w, psi_re, psi_im, inv_n, int(ctx.v_valid))
        return g_re, g_im, None, None, None


def fast_pack_vocab_padded_bf16(
    psi_re: Tensor,
    psi_im: Tensor,
    valid_vocab_size: int = OP26_RO_VALID_VOCAB,
    padded_vocab_size: int = OP26_RO_PADDED_VOCAB,
    target_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Normalize `(psi_re, psi_im)[:V_valid]` into `64`-aligned `(V_pad, 2*D)` `target_dtype`."""
    return _FastPackVocabPaddedFn.apply(
        psi_re, psi_im, int(valid_vocab_size), int(padded_vocab_size), target_dtype
    )


__all__ = [
    "HAS_TRITON",
    "OP26_RO_EPS_BORN",
    "OP26_RO_EPS_NORM",
    "OP26_RO_EPS_RAMP",
    "OP26_RO_IGNORE_INDEX",
    "OP26_RO_PADDED_VOCAB",
    "OP26_RO_POVM_C",
    "OP26_RO_VALID_VOCAB",
    "OP26_RO_VOCAB_ALIGN",
    "Op26BornCEParams",
    "align_vocab_size",
    "can_use_readout_triton",
    "fast_pack_vocab_padded_bf16",
    "triton_born_ce_complex_bwd",
    "triton_born_ce_complex_fwd",
    "triton_born_ce_scalar_bwd",
    "triton_born_ce_scalar_fwd",
]
