"""Fused Triton Flat `S2` (`u^8`) Homodyne Born-CE Kernel for Option 2.6 (`2b_r1_homodyne_plus`).

When to Use This Building Block:
- Use `triton_s2_u8_ce_fwd` and `triton_s2_u8_ce_bwd` inside `Option26R1HomodynePlusReadout`
  (`2b_r1_homodyne_plus`) to compute exact flat `V = 50,257` (`V_pad = 50,304`) `S2` (`u^8`)
  homodyne Born cross-entropy with per-token `s_row` (`vac_proj`), per-token `d_row` (`lo_proj`),
  cubic coincidence `gamma_c`, strictly-positive `povm_w`, and online `m_run` overflow-safe rescaling.
- Use `fallback_s2_u8_ce_fwd` and `fallback_s2_u8_ce_bwd` on CPU or inside `StrictQuantumDispatchMode`.

Why It Was Built & Compliance Provenance (`Option 2.6` R3 Pair B / Rule 9 / Gate G4):
- Isolates whether `3c_a2s2_r1_tied`'s `-0.061` EMA lead over `2b_r1_homodyne` comes from `u^8`
  sharpening + per-token `vac_proj`/`lo_proj` control or from the `A2+S2` head/tail cluster tree,
  at matching RTX 3090 throughput (`~33-38k tok/s`).
- 100% `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`/`complex64`-free.
"""

from __future__ import annotations

from dataclasses import dataclass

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
# Synchronized with wave110_cuda_primitives.py S2 Homodyne Constants
# ==============================================================================
OP26_S2F_VALID_VOCAB: int = 50_257
OP26_S2F_IGNORE_INDEX: int = -100
OP26_S2F_FOCK_SCALE: float = 0.125
OP26_S2F_RAMP_EPS: float = 1.0e-4
OP26_S2F_NEG_CUTOFF: float = -12.0
OP26_S2F_UP_SWITCH: float = 16.0
OP26_S2F_FLOOR: float = 1.0e-12
OP26_S2F_SAFE_DIV: float = 1.0e-30
OP26_S2F_FWD_BLOCK_V: int = 1024
OP26_S2F_BWD_BLOCK_M: int = 16
OP26_S2F_BWD_BLOCK_V: int = 256
OP26_S2F_NUM_WARPS: int = 4


@dataclass(frozen=True)
class Op26S2FlatParams:
    """Bundled scalar constants for flat `S2` (`u^8`) Triton forward/backward (`<= 8` args)."""

    valid_vocab: int = OP26_S2F_VALID_VOCAB
    fock_scale: float = OP26_S2F_FOCK_SCALE
    ramp_eps: float = OP26_S2F_RAMP_EPS
    neg_cutoff: float = OP26_S2F_NEG_CUTOFF
    up_switch: float = OP26_S2F_UP_SWITCH
    floor_val: float = OP26_S2F_FLOOR
    safe_div: float = OP26_S2F_SAFE_DIV
    ignore_index: int = OP26_S2F_IGNORE_INDEX


def can_use_s2_flat_triton(x: Tensor) -> bool:
    """Return True when Triton flat `S2` kernels can execute safely (CUDA outside dispatch spies)."""
    return bool(HAS_TRITON and x.is_cuda and torch._C._len_torch_dispatch_stack() == 0)


if HAS_TRITON:

    @triton.jit
    def _s2_u8_ce_fwd_kernel(
        score_ptr,
        povm_w_ptr,
        s_row_ptr,
        d_row_ptr,
        gamma_ptr,
        target_ptr,
        z_sum_ptr,
        i_tgt_ptr,
        inv_u_ptr,
        nll_row_ptr,
        valid_row_ptr,
        stride_s_m,
        n_rows,
        v_valid,
        fock_scale: tl.constexpr,
        ramp_eps: tl.constexpr,
        neg_cutoff: tl.constexpr,
        up_switch: tl.constexpr,
        floor_val: tl.constexpr,
        safe_div: tl.constexpr,
        ignore_index: tl.constexpr,
        block_v: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        if row >= n_rows:
            return
        s_val = tl.load(s_row_ptr + row).to(tl.float32)
        d_val = tl.load(d_row_ptr + row).to(tl.float32)
        gamma = tl.load(gamma_ptr).to(tl.float32)
        tgt = tl.load(target_ptr + row).to(tl.int64)
        is_valid = (tgt != ignore_index) & (tgt >= 0) & (tgt < v_valid)
        safe_tgt = tl.where(is_valid, tgt, 0)

        row_base = score_ptr + row * stride_s_m
        m_run = 1.0
        z_acc = tl.zeros([block_v], dtype=tl.float32)
        i_tgt_val = 0.0

        for v0 in range(0, v_valid, block_v):
            offs = v0 + tl.arange(0, block_v)
            mask = offs < v_valid
            r_raw = tl.load(row_base + offs, mask=mask, other=0.0).to(tl.float32)
            r_eff = r_raw + gamma * r_raw * r_raw * r_raw
            u = 1.0 + fock_scale * (s_val * r_eff - d_val)
            rad = tl.sqrt(u * u + ramp_eps)
            up = tl.where(mask & (u >= neg_cutoff), 0.5 * (u + rad), 0.0)

            blk_max = tl.max(up, axis=0)
            m_new = tl.where(blk_max > up_switch, tl.maximum(m_run, blk_max), m_run)
            if m_new > m_run:
                rat = m_run / m_new
                r2 = rat * rat
                r4 = r2 * r2
                r8 = r4 * r4
                z_acc = z_acc * r8
                i_tgt_val = i_tgt_val * r8
                m_run = m_new

            inv_u = 1.0 / m_run
            u_s = up * inv_u
            u2 = u_s * u_s
            u4 = u2 * u2
            phi_s = u4 * u4
            iu2 = inv_u * inv_u
            iu4 = iu2 * iu2
            iu8 = iu4 * iu4
            w_p = tl.load(povm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            intens = w_p * phi_s + floor_val * iu8
            z_acc += tl.where(mask, intens, 0.0)

            hit = mask & (offs == safe_tgt)
            up_y = tl.where(
                u >= 0.0,
                0.5 * (u + rad),
                0.5 * ramp_eps / tl.maximum(rad + tl.abs(u), safe_div),
            )
            us_y = up_y * inv_u
            uy2 = us_y * us_y
            uy4 = uy2 * uy2
            phi_y = uy4 * uy4
            i_y = w_p * phi_y + floor_val * iu8
            i_tgt_val += tl.sum(tl.where(hit, i_y, 0.0), axis=0)

        inv_u_fin = 1.0 / m_run
        z_sum = tl.maximum(tl.sum(z_acc, axis=0), safe_div)
        i_tgt_safe = tl.maximum(i_tgt_val, safe_div)
        nll = tl.where(is_valid, tl.log(z_sum) - tl.log(i_tgt_safe), 0.0)
        tl.store(z_sum_ptr + row, z_sum)
        tl.store(i_tgt_ptr + row, i_tgt_safe)
        tl.store(inv_u_ptr + row, inv_u_fin)
        tl.store(nll_row_ptr + row, nll)
        tl.store(valid_row_ptr + row, tl.where(is_valid, 1, 0))

    @triton.jit
    def _s2_u8_ce_bwd_kernel(
        score_ptr,
        povm_w_ptr,
        s_row_ptr,
        d_row_ptr,
        gamma_ptr,
        target_ptr,
        z_sum_ptr,
        i_tgt_ptr,
        inv_u_ptr,
        grad_per_tok_ptr,
        d_score_ptr,
        d_s_row_ptr,
        d_d_row_ptr,
        d_gamma_ptr,
        d_povm_ptr,
        stride_s_m,
        stride_ds_m,
        n_rows,
        v_valid,
        v_pad,
        fock_scale: tl.constexpr,
        ramp_eps: tl.constexpr,
        neg_cutoff: tl.constexpr,
        safe_div: tl.constexpr,
        ignore_index: tl.constexpr,
        need_s: tl.constexpr,
        need_d: tl.constexpr,
        need_gamma: tl.constexpr,
        need_povm: tl.constexpr,
        per_tok_grad: tl.constexpr,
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

        gamma = tl.load(gamma_ptr).to(tl.float32)
        if per_tok_grad:
            g_tok = tl.load(grad_per_tok_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        else:
            g_tok = tl.load(grad_per_tok_ptr).to(tl.float32)
        s_val = tl.load(s_row_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        d_val = tl.load(d_row_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        tgt = tl.load(target_ptr + offs_m, mask=mask_m, other=ignore_index).to(tl.int64)
        is_valid = mask_m & (tgt != ignore_index) & (tgt >= 0) & (tgt < v_valid)
        tok_w = tl.where(is_valid, g_tok, 0.0)
        z_sum = tl.load(z_sum_ptr + offs_m, mask=mask_m, other=1.0).to(tl.float32)
        i_tgt = tl.load(i_tgt_ptr + offs_m, mask=mask_m, other=1.0).to(tl.float32)
        inv_u = tl.load(inv_u_ptr + offs_m, mask=mask_m, other=1.0).to(tl.float32)
        w_p = tl.load(povm_w_ptr + offs_v, mask=mask_v_val, other=0.0).to(tl.float32)

        s_ptrs = score_ptr + offs_m[:, None] * stride_s_m + offs_v[None, :]
        r_raw = tl.load(s_ptrs, mask=mask_2d_val, other=0.0).to(tl.float32)
        r2 = r_raw * r_raw
        r3 = r2 * r_raw
        r_eff = r_raw + gamma * r3
        u = 1.0 + fock_scale * (s_val[:, None] * r_eff - d_val[:, None])
        u2_e = u * u + ramp_eps
        rad = tl.sqrt(u2_e)
        inv_rad = 1.0 / rad

        is_tgt = is_valid[:, None] & (offs_v[None, :] == tgt[:, None])
        up_gen = tl.where(u >= neg_cutoff, 0.5 * (u + rad), 0.0)
        up_tgt = tl.where(
            u >= 0.0,
            0.5 * (u + rad),
            0.5 * ramp_eps / tl.maximum(rad + tl.abs(u), safe_div),
        )
        up = tl.where(is_tgt, up_tgt, up_gen)
        u_s = up * inv_u[:, None]
        u2 = u_s * u_s
        u4 = u2 * u2
        phi_s = u4 * u4

        inv_z = tok_w / z_sum
        inv_iy = tok_w / i_tgt
        di_phi = inv_z[:, None] * phi_s - tl.where(is_tgt, inv_iy[:, None] * phi_s, 0.0)
        di_phi = tl.where(mask_2d_val, di_phi, 0.0)

        if need_povm:
            d_pw_v = tl.sum(di_phi, axis=0)
            tl.atomic_add(d_povm_ptr + offs_v, d_pw_v, mask=mask_v_val)

        # Exact derivative: 8 * fock_scale = 8 * 0.125 = 1.0, and d(up)/du = up / rad identically.
        dz_v = di_phi * w_p[None, :] * (8.0 * fock_scale * inv_rad)
        if need_s:
            d_s_m = tl.sum(dz_v * r_eff, axis=1)
            tl.atomic_add(d_s_row_ptr + offs_m, d_s_m, mask=mask_m)
        if need_d:
            d_d_m = tl.sum(-dz_v, axis=1)
            tl.atomic_add(d_d_row_ptr + offs_m, d_d_m, mask=mask_m)

        dr_eff = dz_v * s_val[:, None]
        if need_gamma:
            d_gam_tile = tl.sum(dr_eff * r3)
            tl.atomic_add(d_gamma_ptr, d_gam_tile)

        d_r_raw = tl.where(mask_2d_val, dr_eff * (1.0 + 3.0 * gamma * r2), 0.0)
        ds_ptrs = d_score_ptr + offs_m[:, None] * stride_ds_m + offs_v[None, :]
        tl.store(ds_ptrs, d_r_raw.to(d_score_ptr.dtype.element_ty), mask=mask_2d_pad)


def triton_s2_u8_ce_fwd(
    score_s: Tensor,
    povm_w: Tensor,
    ctrl: tuple[Tensor, Tensor, Tensor],
    targets_s: Tensor,
    params: Op26S2FlatParams,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Run fused single-pass Triton flat `S2` (`u^8`) CE forward on `(N_s, V_pad)`."""
    n_rows = int(score_s.size(0))
    dev = score_s.device
    s_row, d_row, gamma_c = ctrl
    z_sum = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    i_tgt = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    inv_u = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    nll_row = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    valid_row = torch.empty((n_rows,), device=dev, dtype=torch.int32)
    sc_c = score_s.contiguous()
    _s2_u8_ce_fwd_kernel[(n_rows,)](
        sc_c,
        povm_w.contiguous(),
        s_row.contiguous(),
        d_row.contiguous(),
        gamma_c,
        targets_s.contiguous(),
        z_sum,
        i_tgt,
        inv_u,
        nll_row,
        valid_row,
        sc_c.stride(0),
        n_rows,
        int(params.valid_vocab),
        fock_scale=float(params.fock_scale),
        ramp_eps=float(params.ramp_eps),
        neg_cutoff=float(params.neg_cutoff),
        up_switch=float(params.up_switch),
        floor_val=float(params.floor_val),
        safe_div=float(params.safe_div),
        ignore_index=int(params.ignore_index),
        block_v=OP26_S2F_FWD_BLOCK_V,
        num_warps=OP26_S2F_NUM_WARPS,
    )
    return nll_row.sum(), valid_row.sum(dtype=torch.int64), z_sum, i_tgt, inv_u


def triton_s2_u8_ce_bwd(
    score_s: Tensor,
    povm_w: Tensor,
    ctrl_and_tgt: tuple[Tensor, Tensor, Tensor, Tensor],
    saved_stats: tuple[Tensor, Tensor, Tensor, Tensor],
    grad_accum: tuple[Tensor, Tensor, Tensor, Tensor],
    flags: tuple[bool, bool, bool, bool],
    params: Op26S2FlatParams,
) -> Tensor:
    """Run single-pass 2D-tiled Triton flat `S2` (`u^8`) CE backward producing `d_score`."""
    n_rows, v_pad = int(score_s.size(0)), int(score_s.size(1))
    s_row, d_row, gamma_c, targets_s = ctrl_and_tgt
    z_sum, i_tgt, inv_u, grad_per_tok = saved_stats
    d_s_row, d_d_row, d_gamma, d_povm = grad_accum
    need_s, need_d, need_gamma, need_povm = flags
    d_score = torch.empty_like(score_s)
    sc_c = score_s.contiguous()
    grid = (
        (n_rows + OP26_S2F_BWD_BLOCK_M - 1) // OP26_S2F_BWD_BLOCK_M,
        (v_pad + OP26_S2F_BWD_BLOCK_V - 1) // OP26_S2F_BWD_BLOCK_V,
    )
    _s2_u8_ce_bwd_kernel[grid](
        sc_c,
        povm_w.contiguous(),
        s_row.contiguous(),
        d_row.contiguous(),
        gamma_c,
        targets_s.contiguous(),
        z_sum,
        i_tgt,
        inv_u,
        grad_per_tok.contiguous(),
        d_score,
        d_s_row,
        d_d_row,
        d_gamma,
        d_povm,
        sc_c.stride(0),
        d_score.stride(0),
        n_rows,
        int(params.valid_vocab),
        v_pad,
        fock_scale=float(params.fock_scale),
        ramp_eps=float(params.ramp_eps),
        neg_cutoff=float(params.neg_cutoff),
        safe_div=float(params.safe_div),
        ignore_index=int(params.ignore_index),
        need_s=bool(need_s),
        need_d=bool(need_d),
        need_gamma=bool(need_gamma),
        need_povm=bool(need_povm),
        per_tok_grad=bool(grad_per_tok.ndim > 0),
        block_m=OP26_S2F_BWD_BLOCK_M,
        block_v=OP26_S2F_BWD_BLOCK_V,
        num_warps=OP26_S2F_NUM_WARPS,
    )
    return d_score


def fallback_s2_u8_ce_fwd(
    score_s: Tensor,
    povm_w: Tensor,
    ctrl: tuple[Tensor, Tensor, Tensor],
    targets_s: Tensor,
    params: Op26S2FlatParams,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Pure-PyTorch Gate-G4 fallback for flat `S2` (`u^8`) CE forward."""
    s_row, d_row, gamma_c = ctrl
    v_val = int(params.valid_vocab)
    r_raw = score_s[:, :v_val].float()
    r_eff = r_raw + gamma_c * (r_raw * r_raw * r_raw)
    u = 1.0 + params.fock_scale * (s_row.unsqueeze(-1) * r_eff - d_row.unsqueeze(-1))
    rad = torch.sqrt(u * u + params.ramp_eps)
    up = torch.where(u >= params.neg_cutoff, 0.5 * (u + rad), u.new_zeros(()))
    up_max = up.amax(dim=-1)
    m_run = torch.where(up_max > params.up_switch, up_max, up_max.new_ones(()))
    inv_u = 1.0 / m_run
    u_s = up * inv_u.unsqueeze(-1)
    u2 = u_s * u_s
    u4 = u2 * u2
    phi_s = u4 * u4
    iu2 = inv_u * inv_u
    iu4 = iu2 * iu2
    iu8 = iu4 * iu4
    intens = povm_w.unsqueeze(0) * phi_s + params.floor_val * iu8.unsqueeze(-1)
    z_sum = torch.maximum(intens.sum(dim=-1), intens.new_full((), params.safe_div))

    t_l = targets_s.to(torch.long)
    valid = (t_l != params.ignore_index) & (t_l >= 0) & (t_l < v_val)
    safe_t = torch.where(valid, t_l, t_l.new_zeros(()))
    u_y = u.gather(dim=-1, index=safe_t.unsqueeze(-1)).squeeze(-1)
    rad_y = torch.sqrt(u_y * u_y + params.ramp_eps)
    up_y = torch.where(
        u_y >= 0.0,
        0.5 * (u_y + rad_y),
        0.5 * params.ramp_eps / torch.maximum(rad_y + u_y.abs(), u_y.new_full((), params.safe_div)),
    )
    us_y = up_y * inv_u
    uy2 = us_y * us_y
    uy4 = uy2 * uy2
    wp_y = povm_w.gather(dim=0, index=safe_t)
    i_tgt = torch.maximum(wp_y * (uy4 * uy4) + params.floor_val * iu8, z_sum.new_full((), params.safe_div))
    nll = torch.where(valid, torch.log(z_sum) - torch.log(i_tgt), z_sum.new_zeros(())).sum()
    return nll, valid.sum(dtype=torch.int64), z_sum, i_tgt, inv_u


def fallback_s2_u8_ce_bwd(
    score_s: Tensor,
    povm_w: Tensor,
    ctrl_and_tgt: tuple[Tensor, Tensor, Tensor, Tensor],
    saved_stats: tuple[Tensor, Tensor, Tensor, Tensor],
    params: Op26S2FlatParams,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Pure-PyTorch Gate-G4 fallback for flat `S2` (`u^8`) CE backward."""
    s_row, d_row, gamma_c, targets_s = ctrl_and_tgt
    z_sum, i_tgt, inv_u, grad_per_tok = saved_stats
    v_val, v_pad = int(params.valid_vocab), int(score_s.size(1))
    r_raw = score_s[:, :v_val].float()
    r2 = r_raw * r_raw
    r3 = r2 * r_raw
    r_eff = r_raw + gamma_c * r3
    u = 1.0 + params.fock_scale * (s_row.unsqueeze(-1) * r_eff - d_row.unsqueeze(-1))
    rad = torch.sqrt(u * u + params.ramp_eps)
    inv_rad = 1.0 / rad

    t_l = targets_s.to(torch.long)
    valid = (t_l != params.ignore_index) & (t_l >= 0) & (t_l < v_val)
    safe_t = torch.where(valid, t_l, t_l.new_zeros(()))
    tok_w = torch.where(valid, grad_per_tok, s_row.new_zeros(()))

    up = torch.where(u >= params.neg_cutoff, 0.5 * (u + rad), u.new_zeros(()))
    u_s = up * inv_u.unsqueeze(-1)
    u2 = u_s * u_s
    u4 = u2 * u2
    phi_s = u4 * u4

    u_y = u.gather(dim=-1, index=safe_t.unsqueeze(-1)).squeeze(-1)
    rad_y = torch.sqrt(u_y * u_y + params.ramp_eps)
    up_y = torch.where(
        u_y >= 0.0,
        0.5 * (u_y + rad_y),
        0.5 * params.ramp_eps / torch.maximum(rad_y + u_y.abs(), u_y.new_full((), params.safe_div)),
    )
    us_y = up_y * inv_u
    uy2 = us_y * us_y
    uy4 = uy2 * uy2
    phi_y = uy4 * uy4

    di_phi = (tok_w / z_sum).unsqueeze(-1) * phi_s
    di_phi = di_phi.scatter_add(1, safe_t.unsqueeze(-1), (-(tok_w / i_tgt) * phi_y).unsqueeze(-1))
    d_povm = di_phi.sum(dim=0)
    dz_v = di_phi * povm_w.unsqueeze(0) * (8.0 * params.fock_scale * inv_rad)
    d_s_row = (dz_v * r_eff).sum(dim=-1)
    d_d_row = (-dz_v).sum(dim=-1)
    dr_eff = dz_v * s_row.unsqueeze(-1)
    d_gamma = (dr_eff * r3).sum()
    d_r_val = (dr_eff * (1.0 + 3.0 * gamma_c * r2)).to(dtype=score_s.dtype)
    if v_pad > v_val:
        d_score = torch.cat((d_r_val, d_r_val.new_zeros((score_s.size(0), v_pad - v_val))), dim=-1)
    else:
        d_score = d_r_val
    return d_score, d_s_row, d_d_row, d_gamma, d_povm


__all__ = [
    "OP26_S2F_FLOOR",
    "OP26_S2F_FOCK_SCALE",
    "OP26_S2F_IGNORE_INDEX",
    "OP26_S2F_NEG_CUTOFF",
    "OP26_S2F_RAMP_EPS",
    "OP26_S2F_SAFE_DIV",
    "OP26_S2F_UP_SWITCH",
    "OP26_S2F_VALID_VOCAB",
    "Op26S2FlatParams",
    "can_use_s2_flat_triton",
    "fallback_s2_u8_ce_bwd",
    "fallback_s2_u8_ce_fwd",
    "triton_s2_u8_ce_bwd",
    "triton_s2_u8_ce_fwd",
]
