r"""Multi-Fock Photon-Number-Resolved Vacuum-Homodyne Readout (`Wave 98` / `EXPERIMENT_PLAN_118.md`).

When to Use This Building Block:
- Use `Wave98MultiFockReadout` (`Wave98ReadoutMode.SINGLE_FOCK_P4` or `MULTI_FOCK_P124`) as a
  `0`-`exp`/`softmax`/`tanh`/`relu`/`clamp_min`, single-GEMM Tensor-Core quantum readout:
  1. Executes ONE `128`-aligned `50,304`-column GEMM `(c_len, 2*d_c) @ (2*d_c, 50304)` for
     $r_{t,v} = \operatorname{Re}\langle w_v | \psi_t \rangle$.
  2. Raises Parseval $\mu\text{P}$ sharpness range to $\beta_{\text{eff}} \in (0, 48)$ (removing
     Wave 97's `30.0` cap) with symmetry-breaking orthogonal vacuum projection (`std = 0.02`) for
     active $\cos\theta_{\text{vac}}(t)$ and smooth local-oscillator detuning $\delta_{\text{LO}}(t)$.
  3. In `MULTI_FOCK_P124` mode, extracts all three repeat-squared boson orders ALREADY computed in
     registers (`u_+^2` for $p=1$, `u_+^4` for $p=2$, `u_+^8` for $p=4$) via a per-token algebraic
     Born simplex $\pi_t \in \Delta^2$ (`0` `softmax`), enabling adaptive heavy-tail vs. sharp-peak
     readout per token at zero extra GEMM cost.
  4. Enforces Rule-9 single-pass custom autograd (`1` forward chunk loop, `6` saved tensors, `0`
     chunk loops in `backward()`, `0` `.item()` syncs) and per-token `born_floor` preventing collapse.

Why It Was Built & Provenance (`EXPERIMENT_PLAN_118.md` / `Wave 98` / Rule 6):
- Extends Wave 97's winning `p=4` Vacuum-Homodyne readout cleanly into a dedicated Wave 98 module
  without modifying Wave 95, Wave 96, Wave 97, or any frozen legacy file.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any

import torch
from torch import Tensor, nn

from ..benchmarks.zero_ppmi_byte_pair_cholesky_lab import OnlineCausalZipfTracker
from .fat_quantum_blocks import FAT_QUANTUM_NORM_EPS

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_118.md Section 3
# ==============================================================================
WAVE98_VALID_VOCAB_SIZE: int = 50_257
WAVE98_PADDED_VOCAB_SIZE: int = 50_304
WAVE98_VACUUM_DIM: int = 4
WAVE98_PARSEVAL_C_STAR: float = 0.50
WAVE98_BETA_SPAN: float = 32.0
WAVE98_LO_DETUNE_MAX: float = 12.0
WAVE98_HOMODYNE_RAMP_EPS: float = 1.0e-3
WAVE98_HOMODYNE_FLOOR: float = 1.0e-12
WAVE98_POVM_WEIGHT_FLOOR: float = 1.0e-7
WAVE98_VAC_PROJ_INIT_STD: float = 0.02
WAVE98_FOCK_BIAS_INIT: tuple[float, float, float] = (-0.5, 0.0, 0.8)
WAVE98_FOCK_WEIGHT_FLOOR: float = 1.0e-5
WAVE98_READOUT_CHUNK_TOKENS: int = 4096
WAVE98_TRITON_BLOCK_T: int = 16
WAVE98_TRITON_BLOCK_V: int = 1024


class Wave98ReadoutMode(str, Enum):
    """Explicit Wave 98 readout strategy (`SINGLE_FOCK_P4` vs `MULTI_FOCK_P124`, Rule 3)."""

    SINGLE_FOCK_P4 = "single_fock_p4"
    MULTI_FOCK_P124 = "multi_fock_p124"


@dataclass(frozen=True)
class Wave98MultiFockConfig:
    """Configuration for `Wave98MultiFockReadout` (`<= 8` fields, Rule 2)."""

    d_c: int = 512
    mode: Wave98ReadoutMode = Wave98ReadoutMode.MULTI_FOCK_P124
    vocab_size: int = WAVE98_PADDED_VOCAB_SIZE
    valid_vocab_size: int = WAVE98_VALID_VOCAB_SIZE
    vacuum_dim: int = WAVE98_VACUUM_DIM
    chunk_tokens: int = WAVE98_READOUT_CHUNK_TOKENS
    bfloat16_weights: bool = True


if HAS_TRITON:

    @triton.jit
    def _wave98_multi_fock_ce_inplace_kernel(
        r_ptr,
        w_pos_ptr,
        row_scale_ptr,
        row_detune_ptr,
        pi_ptr,
        target_ptr,
        loss_ptr,
        dw_pos_ptr,
        dscale_ptr,
        ddetune_ptr,
        dpi_ptr,
        inv_denom_ptr,
        stride_row,
        c_len: int,
        padded_vocab: int,
        valid_vocab: int,
        ramp_eps: float,
        born_floor: float,
        NEED_DW_POS: tl.constexpr,
        NEED_DSCALE: tl.constexpr,
        NEED_DDETUNE: tl.constexpr,
        NEED_DPI: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Fused in-place Multi-Fock (`pi_1*u^2 + pi_2*u^4 + pi_4*u^8`) CE + exact backward (`0` `exp`)."""
        pid_t = tl.program_id(0)
        rows = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        row_mask = rows < c_len

        y_t = tl.load(target_ptr + rows, mask=row_mask, other=-1)
        s_row = tl.load(row_scale_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
        d_row = tl.load(row_detune_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
        pi0 = tl.load(pi_ptr + rows * 3 + 0, mask=row_mask, other=0.0).to(tl.float32)
        pi1 = tl.load(pi_ptr + rows * 3 + 1, mask=row_mask, other=0.0).to(tl.float32)
        pi2 = tl.load(pi_ptr + rows * 3 + 2, mask=row_mask, other=1.0).to(tl.float32)
        inv_denom = tl.load(inv_denom_ptr).to(tl.float32)
        is_valid_row = row_mask & (y_t >= 0) & (y_t < valid_vocab)
        eff_scale = tl.where(is_valid_row, inv_denom, 0.0)

        z_t = tl.zeros((BLOCK_T,), dtype=tl.float32)
        for v_off in range(0, valid_vocab, BLOCK_V):
            cols = v_off + tl.arange(0, BLOCK_V)
            col_mask = cols < valid_vocab
            mask_2d = row_mask[:, None] & col_mask[None, :]
            r_val = tl.load(r_ptr + rows[:, None] * stride_row + cols[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            wp = tl.load(w_pos_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            z_val = s_row[:, None] * r_val - d_row[:, None]
            u = 1.0 + 0.125 * z_val
            rad = tl.sqrt(u * u + ramp_eps)
            up = 0.5 * (u + rad)
            u2 = up * up
            u4 = u2 * u2
            u8 = u4 * u4
            phi = pi0[:, None] * u2 + pi1[:, None] * u4 + pi2[:, None] * u8
            intens = tl.where(col_mask[None, :], wp[None, :] * phi + born_floor, 0.0)
            z_t += tl.sum(intens, axis=1)

        y_safe = tl.where(is_valid_row, y_t, 0)
        r_y = tl.load(r_ptr + rows * stride_row + y_safe, mask=is_valid_row, other=0.0).to(tl.float32)
        wp_y = tl.load(w_pos_ptr + y_safe, mask=is_valid_row, other=0.0).to(tl.float32)
        z_y = s_row * r_y - d_row
        u_y = 1.0 + 0.125 * z_y
        up_y = 0.5 * (u_y + tl.sqrt(u_y * u_y + ramp_eps))
        u2_y = up_y * up_y
        u4_y = u2_y * u2_y
        u8_y = u4_y * u4_y
        phi_y = pi0 * u2_y + pi1 * u4_y + pi2 * u8_y
        i_y = wp_y * phi_y + born_floor
        row_loss = tl.where(is_valid_row, eff_scale * (tl.log(z_t) - tl.log(i_y)), 0.0)
        tl.store(loss_ptr + rows, row_loss, mask=row_mask)

        inv_z = tl.where(is_valid_row, 1.0 / z_t, 0.0)
        inv_iy = tl.where(is_valid_row, 1.0 / i_y, 0.0)
        ds_acc = tl.zeros((BLOCK_T,), dtype=tl.float32)
        dd_acc = tl.zeros((BLOCK_T,), dtype=tl.float32)
        dpi0_acc = tl.zeros((BLOCK_T,), dtype=tl.float32)
        dpi1_acc = tl.zeros((BLOCK_T,), dtype=tl.float32)
        dpi2_acc = tl.zeros((BLOCK_T,), dtype=tl.float32)

        for v_off in range(0, padded_vocab, BLOCK_V):
            cols = v_off + tl.arange(0, BLOCK_V)
            in_pad = cols < padded_vocab
            in_val = cols < valid_vocab
            mask_pad = row_mask[:, None] & in_pad[None, :]
            mask_val = row_mask[:, None] & in_val[None, :]
            r_val = tl.load(r_ptr + rows[:, None] * stride_row + cols[None, :], mask=mask_val, other=0.0).to(tl.float32)
            wp = tl.load(w_pos_ptr + cols, mask=in_val, other=0.0).to(tl.float32)
            z_val = s_row[:, None] * r_val - d_row[:, None]
            u = 1.0 + 0.125 * z_val
            rad = tl.sqrt(u * u + ramp_eps)
            up = 0.5 * (u + rad)
            u2 = up * up
            u4 = u2 * u2
            u8 = u4 * u4
            phi = pi0[:, None] * u2 + pi1[:, None] * u4 + pi2[:, None] * u8
            # Exact algebraic identity: d(u_+^m)/dz = (m/8) * u_+^m / rad
            dphi_dz = (0.25 * pi0[:, None] * u2 + 0.50 * pi1[:, None] * u4 + pi2[:, None] * u8) / rad

            is_tgt = (cols[None, :] == y_t[:, None]) & is_valid_row[:, None]
            delta = eff_scale[:, None] * (inv_z[:, None] - tl.where(is_tgt, inv_iy[:, None], 0.0))
            delta = tl.where(mask_val, delta, 0.0)
            if NEED_DW_POS:
                tl.atomic_add(dw_pos_ptr + cols, tl.sum(delta * phi, axis=0), mask=in_val)
            dwp = delta * wp[None, :]
            if NEED_DPI:
                dpi0_acc += tl.sum(dwp * u2, axis=1)
                dpi1_acc += tl.sum(dwp * u4, axis=1)
                dpi2_acc += tl.sum(dwp * u8, axis=1)
            g_z = dwp * dphi_dz
            if NEED_DSCALE:
                ds_acc += tl.sum(g_z * r_val, axis=1)
            if NEED_DDETUNE:
                dd_acc -= tl.sum(g_z, axis=1)
            g_r = tl.where(mask_val, g_z * s_row[:, None], 0.0)
            tl.store(r_ptr + rows[:, None] * stride_row + cols[None, :], g_r, mask=mask_pad)

        if NEED_DSCALE:
            tl.store(dscale_ptr + rows, ds_acc, mask=row_mask)
        if NEED_DDETUNE:
            tl.store(ddetune_ptr + rows, dd_acc, mask=row_mask)
        if NEED_DPI:
            tl.store(dpi_ptr + rows * 3 + 0, dpi0_acc, mask=row_mask)
            tl.store(dpi_ptr + rows * 3 + 1, dpi1_acc, mask=row_mask)
            tl.store(dpi_ptr + rows * 3 + 2, dpi2_acc, mask=row_mask)


def _eager_multi_fock_ce_chunk(
    r_chunk: Tensor,
    w_pos: Tensor,
    row_ctrl: tuple[Tensor, Tensor, Tensor],
    yc: Tensor,
    inv_denom: Tensor,
    meta: tuple[int, float, float],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Exact PyTorch fallback matching `_wave98_multi_fock_ce_inplace_kernel` (`<= 8` args)."""
    valid_vocab, ramp_eps, born_floor = meta
    s_c, d_c_row, pi_c = row_ctrl
    v_pad = r_chunk.size(1)
    acc_dt = torch.float64 if r_chunk.dtype == torch.float64 else torch.float32
    r_f = r_chunk.to(acc_dt)
    s_f = s_c.to(acc_dt).unsqueeze(1)
    d_f = d_c_row.to(acc_dt).unsqueeze(1)
    pi_f = pi_c.to(acc_dt)
    p0, p1, p2 = pi_f[:, 0:1], pi_f[:, 1:2], pi_f[:, 2:3]

    col_idx = torch.arange(v_pad, device=r_f.device)
    col_valid = col_idx < int(valid_vocab)
    wp = torch.where(col_valid, w_pos.to(acc_dt), w_pos.new_zeros((), dtype=acc_dt))

    z_val = s_f * r_f - d_f
    u = 1.0 + 0.125 * z_val
    rad = torch.sqrt(u.square() + float(ramp_eps))
    up = 0.5 * (u + rad)
    u2 = up.square()
    u4 = u2.square()
    u8 = u4.square()
    phi = p0 * u2 + p1 * u4 + p2 * u8
    intens = torch.where(col_valid.unsqueeze(0), wp.unsqueeze(0) * phi + float(born_floor), phi.new_zeros(()))
    z_t = intens.sum(dim=-1, keepdim=True)

    valid_row = (yc >= 0) & (yc < int(valid_vocab))
    eff_scale = valid_row.to(acc_dt) * inv_denom.to(acc_dt)
    yc_safe = torch.where(valid_row, yc, yc.new_zeros(()))
    i_y = intens.gather(1, yc_safe.unsqueeze(1))
    c_loss = ((torch.log(z_t) - torch.log(i_y)).squeeze(1) * eff_scale).sum()

    is_tgt = (col_idx.unsqueeze(0) == yc_safe.unsqueeze(1)) & valid_row.unsqueeze(1)
    delta = eff_scale.unsqueeze(1) * ((1.0 / z_t) - torch.where(is_tgt, 1.0 / i_y, z_t.new_zeros(())))
    delta = torch.where(col_valid.unsqueeze(0), delta, delta.new_zeros(()))

    dwp_c = (delta * phi).sum(dim=0)
    dwp = delta * wp.unsqueeze(0)
    dpi_c = torch.stack(((dwp * u2).sum(dim=-1), (dwp * u4).sum(dim=-1), (dwp * u8).sum(dim=-1)), dim=-1)
    dphi_dz = (0.25 * p0 * u2 + 0.50 * p1 * u4 + p2 * u8) / rad
    g_z = dwp * dphi_dz
    ds_c = (g_z * r_f).sum(dim=-1)
    dd_c = -g_z.sum(dim=-1)
    g_r = (g_z * s_f).to(r_chunk.dtype)
    return c_loss, g_r, dwp_c, ds_c, dd_c, dpi_c


class Wave98MultiFockCEFn(torch.autograd.Function):
    """Rule-9 single-pass Multi-Fock Vacuum-Homodyne CE (`1` loop, `4` saved tensors, `0` `.item()`)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        xc_norm: Tensor,
        w_eff: Tensor,
        w_pos: Tensor,
        row_ctrl: Tensor,
        targets: Tensor,
        meta: tuple[int, int, float, float, bool],
    ) -> Tensor:
        valid_vocab, chunk_tokens, ramp_eps, born_floor, use_triton_ce = meta
        with torch.no_grad():
            orig_shape = xc_norm.shape
            d_real = xc_norm.size(-1)
            x_flat = xc_norm.reshape(-1, d_real)
            ctrl_flat = row_ctrl.reshape(-1, 5)
            y_flat = targets.reshape(-1).long()
            acc_dt = torch.float64 if x_flat.dtype == torch.float64 else torch.float32
            n_tok = x_flat.size(0)
            chunk_sz = max(1, min(int(chunk_tokens), n_tok))

            work_dt = (
                torch.bfloat16
                if (x_flat.is_cuda and (x_flat.dtype == torch.bfloat16 or torch.is_autocast_enabled()))
                else x_flat.dtype
            )
            x_work = x_flat if x_flat.dtype == work_dt else x_flat.to(work_dt)
            w_work = w_eff if w_eff.dtype == work_dt else w_eff.to(work_dt)
            w_pos_f = w_pos.to(acc_dt).contiguous()
            ctrl_acc = ctrl_flat.to(acc_dt)
            s_acc = ctrl_acc[:, 0].contiguous()
            d_acc = ctrl_acc[:, 1].contiguous()
            pi_acc = ctrl_acc[:, 2:5].contiguous()

            valid_mask = (y_flat >= 0) & (y_flat < int(valid_vocab))
            denom_t = valid_mask.to(acc_dt).sum()
            inv_denom = 1.0 / torch.maximum(denom_t, denom_t.new_tensor(1.0))

            need_dx = bool(ctx.needs_input_grad[0])
            need_dw = bool(ctx.needs_input_grad[1])
            need_dwp = bool(ctx.needs_input_grad[2])
            need_dctrl = bool(ctx.needs_input_grad[3])

            dx_work = torch.empty_like(x_work) if need_dx else None
            dw_work = torch.zeros_like(w_work) if need_dw else None
            dwp_work = torch.zeros((w_work.size(0),), device=x_flat.device, dtype=acc_dt)
            ds_work = torch.zeros((n_tok,), device=x_flat.device, dtype=acc_dt)
            dd_work = torch.zeros((n_tok,), device=x_flat.device, dtype=acc_dt)
            dpi_work = torch.zeros((n_tok, 3), device=x_flat.device, dtype=acc_dt)
            total_loss = torch.zeros((), device=x_flat.device, dtype=acc_dt)

            v_pad = w_work.size(0)
            dispatch_active = torch._C._len_torch_dispatch_stack() > 0
            triton_ok = bool(
                HAS_TRITON
                and x_flat.is_cuda
                and x_flat.dtype != torch.float64
                and use_triton_ce
                and not dispatch_active
            )
            r_buf = torch.empty((chunk_sz, v_pad), device=x_flat.device, dtype=work_dt)
            row_losses = torch.empty((chunk_sz,), device=x_flat.device, dtype=torch.float32) if triton_ok else None
            w_t = w_work.t()
            eager_meta = (int(valid_vocab), float(ramp_eps), float(born_floor))

            for start in range(0, n_tok, chunk_sz):
                end = min(start + chunk_sz, n_tok)
                c_len = end - start
                xc = x_work[start:end]
                yc = y_flat[start:end]
                r_slice = r_buf[:c_len]
                torch.mm(xc, w_t, out=r_slice)

                if triton_ok and row_losses is not None:
                    r_loss = row_losses[:c_len]
                    grid = (triton.cdiv(c_len, WAVE98_TRITON_BLOCK_T),)
                    _wave98_multi_fock_ce_inplace_kernel[grid](
                        r_slice,
                        w_pos_f,
                        s_acc[start:end],
                        d_acc[start:end],
                        pi_acc[start:end],
                        yc,
                        r_loss,
                        dwp_work,
                        ds_work[start:end],
                        dd_work[start:end],
                        dpi_work[start:end],
                        inv_denom,
                        r_slice.stride(0),
                        c_len,
                        v_pad,
                        int(valid_vocab),
                        float(ramp_eps),
                        float(born_floor),
                        NEED_DW_POS=need_dwp,
                        NEED_DSCALE=need_dctrl,
                        NEED_DDETUNE=need_dctrl,
                        NEED_DPI=need_dctrl,
                        BLOCK_T=WAVE98_TRITON_BLOCK_T,
                        BLOCK_V=WAVE98_TRITON_BLOCK_V,
                        num_warps=8,
                    )
                    total_loss.add_(r_loss.sum())
                    g_r = r_slice
                else:
                    c_loss, g_r, dwp_c, ds_c, dd_c, dpi_c = _eager_multi_fock_ce_chunk(
                        r_slice,
                        w_pos_f,
                        (s_acc[start:end], d_acc[start:end], pi_acc[start:end]),
                        yc,
                        inv_denom,
                        eager_meta,
                    )
                    total_loss.add_(c_loss)
                    if need_dwp:
                        dwp_work.add_(dwp_c)
                    if need_dctrl:
                        ds_work[start:end].copy_(ds_c)
                        dd_work[start:end].copy_(dd_c)
                        dpi_work[start:end].copy_(dpi_c)

                if need_dx and dx_work is not None:
                    torch.mm(g_r, w_work, out=dx_work[start:end])
                if need_dw and dw_work is not None:
                    dw_work.addmm_(g_r.t(), xc)

            dx_s = dx_work.to(xc_norm.dtype).view(orig_shape) if dx_work is not None else x_flat.new_empty(0)
            dw_s = dw_work.to(w_eff.dtype) if dw_work is not None else w_eff.new_empty(0)
            dwp_s = dwp_work.to(w_pos.dtype) if need_dwp else w_pos.new_empty(0)
            if need_dctrl:
                dctrl_s = torch.cat((ds_work.unsqueeze(-1), dd_work.unsqueeze(-1), dpi_work), dim=-1).to(row_ctrl.dtype).view(row_ctrl.shape)
            else:
                dctrl_s = row_ctrl.new_empty(0)
            ctx.save_for_backward(dx_s, dw_s, dwp_s, dctrl_s)
            ctx.needs_flags = (need_dx, need_dw, need_dwp, need_dctrl)
            return total_loss

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:  # type: ignore[override]
        dx_s, dw_s, dwp_s, dctrl_s = ctx.saved_tensors
        need_dx, need_dw, need_dwp, need_dctrl = ctx.needs_flags
        use_f64 = any(
            t.dtype == torch.float64
            for t, need in ((dx_s, need_dx), (dw_s, need_dw), (dwp_s, need_dwp), (dctrl_s, need_dctrl))
            if need
        )
        g_dt = torch.float64 if use_f64 else torch.float32
        g = grad_out.to(g_dt)
        dx = (dx_s.to(g_dt) * g).to(dx_s.dtype) if need_dx else None
        dw = (dw_s.to(g_dt) * g).to(dw_s.dtype) if need_dw else None
        dwp = (dwp_s.to(g_dt) * g).to(dwp_s.dtype) if need_dwp else None
        dctrl = (dctrl_s.to(g_dt) * g).to(dctrl_s.dtype) if need_dctrl else None
        return dx, dw, dwp, dctrl, None, None


def _algebraic_positive_weights(theta: Tensor, floor: float) -> Tensor:
    """Strictly positive `0`-`exp` algebraic map `((theta + sqrt(theta^2 + 1)) / 2)^2 + floor`."""
    hp = 0.5 * (theta + torch.sqrt(theta.square() + 1.0))
    return hp.square() + float(floor)


class Wave98MultiFockReadout(nn.Module):
    """Single-GEMM Multi-Fock (`p=1,2,4`) & Single-Fock (`p=4`) Vacuum-Homodyne Readout (`Wave 98`)."""

    def __init__(self, cfg: Wave98MultiFockConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mode = cfg.mode
        self.complex_dim = int(cfg.d_c)
        self.real_dim = 2 * self.complex_dim
        self.vocab_size = int(cfg.vocab_size)
        self.valid_vocab_size = min(int(cfg.valid_vocab_size), self.vocab_size)
        self.chunk_tokens = int(cfg.chunk_tokens)
        self.vacuum_dim = max(1, int(cfg.vacuum_dim))
        self.beta_0 = WAVE98_PARSEVAL_C_STAR * math.sqrt(float(self.real_dim))
        self.beta_span = WAVE98_BETA_SPAN
        self.ramp_eps = WAVE98_HOMODYNE_RAMP_EPS
        self.born_floor = WAVE98_HOMODYNE_FLOOR
        w_dt = torch.bfloat16 if cfg.bfloat16_weights else torch.float32

        w_init = torch.randn((self.vocab_size, self.real_dim), dtype=torch.float32)
        w_init = w_init * torch.rsqrt(w_init.square().sum(dim=-1, keepdim=True) + FAT_QUANTUM_NORM_EPS)
        w_init[self.valid_vocab_size :] = 0.0
        self.w_vocab = nn.Parameter(w_init.to(w_dt))

        self.zipf_tracker = OnlineCausalZipfTracker(
            vocab_size=self.valid_vocab_size,
            valid_vocab_size=self.valid_vocab_size,
        )
        p_zipf = self.zipf_tracker.p_zipf.float()
        p_rel = p_zipf / torch.maximum(p_zipf.mean(), p_zipf.new_full((), 1.0e-12))
        s_rel = torch.sqrt(torch.maximum(p_rel, p_rel.new_full((), 1.0e-6)))
        full_theta = torch.zeros((self.vocab_size,), dtype=torch.float32)
        full_theta[: self.valid_vocab_size] = s_rel - (1.0 / s_rel)
        self.povm_theta = nn.Parameter(full_theta)

        self.beta_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.lo_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.vac_proj = nn.Linear(self.real_dim, self.vacuum_dim, bias=False)
        self.lo_proj = nn.Linear(self.real_dim, 1, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.vac_proj.weight, mean=0.0, std=WAVE98_VAC_PROJ_INIT_STD)
            self.lo_proj.weight.zero_()
        if cfg.bfloat16_weights:
            self.vac_proj.to(dtype=torch.bfloat16)
            self.lo_proj.to(dtype=torch.bfloat16)

        if self.mode == Wave98ReadoutMode.MULTI_FOCK_P124:
            self.fock_proj: nn.Linear | None = nn.Linear(self.real_dim, 3, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.fock_proj.weight, mean=0.0, std=WAVE98_VAC_PROJ_INIT_STD)
            if cfg.bfloat16_weights:
                self.fock_proj.to(dtype=torch.bfloat16)
            self.fock_bias: nn.Parameter | None = nn.Parameter(torch.tensor(WAVE98_FOCK_BIAS_INIT, dtype=torch.float32))
        else:
            self.fock_proj = None
            self.register_parameter("fock_bias", None)

        v_mask = (torch.arange(self.vocab_size, dtype=torch.long) < self.valid_vocab_size).to(torch.float32)
        self.register_buffer("valid_vocab_mask", v_mask, persistent=False)
        self._eval_w_cache: Tensor | None = None

    def _prepare_inputs(
        self,
        h_3d: Tensor,
        use_eval_cache: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute `(xc_norm, w_eff, w_pos, row_scale, row_detune, row_pi)` (`0` forbidden ops)."""
        acc_dt = torch.float64 if h_3d.dtype == torch.float64 else torch.float32
        work_dt = (
            torch.bfloat16
            if (h_3d.is_cuda and (h_3d.dtype == torch.bfloat16 or torch.is_autocast_enabled()))
            else h_3d.dtype
        )
        h_f = h_3d.to(acc_dt)
        xc_norm = (h_f * torch.rsqrt(h_f.square().sum(dim=-1, keepdim=True) + FAT_QUANTUM_NORM_EPS)).to(dtype=work_dt)

        if use_eval_cache and not self.training and self._eval_w_cache is not None:
            w_eff = self._eval_w_cache if self._eval_w_cache.dtype == work_dt else self._eval_w_cache.to(dtype=work_dt)
        else:
            w_f = self.w_vocab.to(acc_dt)
            w_inv = torch.rsqrt(w_f.square().sum(dim=-1, keepdim=True) + FAT_QUANTUM_NORM_EPS)
            w_eff = (w_f * w_inv * self.valid_vocab_mask.to(acc_dt).unsqueeze(-1)).to(dtype=work_dt)

        w_pos = _algebraic_positive_weights(self.povm_theta.to(acc_dt), WAVE98_POVM_WEIGHT_FLOOR) * self.valid_vocab_mask.to(acc_dt)
        b_raw = self.beta_raw.to(acc_dt)
        # Smooth algebraic sharpness in `(0, beta_0 + beta_span)` = `(0, 48)` with beta(0) = beta_0 = 16
        b_pos = b_raw * torch.rsqrt(1.0 + b_raw.square())
        beta_eff = torch.where(
            b_raw >= 0.0,
            self.beta_0 + self.beta_span * b_pos,
            self.beta_0 * (1.0 + 0.875 * b_pos),
        )

        xc_proj = xc_norm if xc_norm.dtype == self.vac_proj.weight.dtype else xc_norm.to(self.vac_proj.weight.dtype)
        vac_amp = self.vac_proj(xc_proj).to(acc_dt)
        cos_vac = torch.rsqrt(1.0 + vac_amp.square().sum(dim=-1))
        row_scale = beta_eff * cos_vac

        lo_raw = self.lo_proj(xc_proj).to(acc_dt).squeeze(-1) + self.lo_bias.to(acc_dt)
        row_detune = WAVE98_LO_DETUNE_MAX * (lo_raw * torch.rsqrt(1.0 + lo_raw.square()))

        if self.fock_proj is not None and self.fock_bias is not None:
            f_raw = self.fock_proj(xc_proj).to(acc_dt) + self.fock_bias.to(acc_dt)
            f_w = _algebraic_positive_weights(f_raw, WAVE98_FOCK_WEIGHT_FLOOR)
            row_pi = f_w / f_w.sum(dim=-1, keepdim=True)
        else:
            row_pi = torch.zeros((*h_3d.shape[:-1], 3), device=h_3d.device, dtype=acc_dt)
            row_pi[..., 2] = 1.0
        return xc_norm, w_eff, w_pos, row_scale, row_detune, row_pi

    @torch.no_grad()
    def prepare_eval_cache(self, read_in: Any | None = None) -> None:
        _ = read_in
        dt = torch.bfloat16 if self.w_vocab.is_cuda else torch.float32
        w_f = self.w_vocab.float()
        w_inv = torch.rsqrt(w_f.square().sum(dim=-1, keepdim=True) + FAT_QUANTUM_NORM_EPS)
        self._eval_w_cache = (w_f * w_inv * self.valid_vocab_mask.unsqueeze(-1)).to(dtype=dt).detach()

    def clear_eval_cache(self) -> None:
        self._eval_w_cache = None

    @torch.no_grad()
    def update_zipf_from_targets_(self, targets: Tensor) -> None:
        self.zipf_tracker.update_from_training_batch_(targets)

    @torch.no_grad()
    def inspect_readout_telemetry(self, h_3d: Tensor) -> dict[str, float]:
        """Return eval-only vacuum angle, detuning, sharpness, and Multi-Fock photon-order telemetry."""
        _, _, _, row_scale, row_detune, row_pi = self._prepare_inputs(h_3d, use_eval_cache=True)
        b_raw = float(self.beta_raw.float())
        b_pos = b_raw / math.sqrt(1.0 + b_raw * b_raw)
        beta_eff = (self.beta_0 + self.beta_span * b_pos) if b_raw >= 0.0 else (self.beta_0 * (1.0 + 0.875 * b_pos))
        cos_vac = row_scale.float() / max(beta_eff, 1.0e-8)
        pi_f = row_pi.float()
        p_eff = pi_f[..., 0] * 1.0 + pi_f[..., 1] * 2.0 + pi_f[..., 2] * 4.0
        return {
            "beta_eff": float(beta_eff),
            "cos_theta_vac_mean": float(cos_vac.mean()),
            "cos_theta_vac_std": float(cos_vac.std()),
            "lo_detune_mean": float(row_detune.float().mean()),
            "lo_detune_std": float(row_detune.float().std()),
            "pi_p1_mean": float(pi_f[..., 0].mean()),
            "pi_p2_mean": float(pi_f[..., 1].mean()),
            "pi_p4_mean": float(pi_f[..., 2].mean()),
            "effective_photon_order_mean": float(p_eff.mean()),
            "effective_photon_order_std": float(p_eff.std()),
        }

    def forward_loss(
        self,
        h_3d: Tensor,
        targets: Tensor,
        read_in: Any | None = None,
        ignore_index: int = -100,
        use_triton_ce: bool = True,
    ) -> Tensor:
        """Compute single-GEMM Multi-Fock Vacuum-Homodyne CE (`<= 8` args, `0` forbidden ops)."""
        _ = read_in
        xc_norm, w_eff, w_pos, row_scale, row_detune, row_pi = self._prepare_inputs(h_3d, use_eval_cache=False)
        tgt_eff = targets
        if int(ignore_index) != -100:
            tgt_eff = torch.where(targets == int(ignore_index), targets.new_full((), -100), targets)
        row_ctrl = torch.cat((row_scale.unsqueeze(-1), row_detune.unsqueeze(-1), row_pi), dim=-1)
        meta = (self.valid_vocab_size, self.chunk_tokens, self.ramp_eps, self.born_floor, bool(use_triton_ce))
        return Wave98MultiFockCEFn.apply(
            xc_norm, w_eff, w_pos, row_ctrl, tgt_eff, meta
        )  # type: ignore[return-value]

    def _chunk_intensities(
        self,
        xc_chunk: Tensor,
        w_t: Tensor,
        w_pos: Tensor,
        s_chunk: Tensor,
        d_chunk: Tensor,
        pi_chunk: Tensor,
    ) -> Tensor:
        r_val = torch.mm(xc_chunk, w_t).float()
        z_val = s_chunk.float().unsqueeze(1) * r_val - d_chunk.float().unsqueeze(1)
        u = 1.0 + 0.125 * z_val
        up = 0.5 * (u + torch.sqrt(u.square() + self.ramp_eps))
        u2 = up.square()
        u4 = u2.square()
        u8 = u4.square()
        pf = pi_chunk.float()
        phi = pf[:, 0:1] * u2 + pf[:, 1:2] * u4 + pf[:, 2:3] * u8
        v_mask = self.valid_vocab_mask.float().unsqueeze(0)
        return torch.where(v_mask > 0.0, w_pos.float().unsqueeze(0) * phi + self.born_floor, phi.new_zeros(()))

    @torch.no_grad()
    def eval_chunked_logits_loss_top1(
        self,
        h_read: Tensor,
        targets: Tensor,
        eval_chunk_size: int = WAVE98_READOUT_CHUNK_TOKENS,
        read_in: Any | None = None,
    ) -> tuple[float, float, int]:
        """Evaluate exact `(nll_sum, top1_hits, valid_count)` matching official Shard-0 evaluator."""
        _ = read_in
        xc_norm, w_eff, w_pos, row_scale, row_detune, row_pi = self._prepare_inputs(h_read, use_eval_cache=True)
        x_flat = xc_norm.reshape(-1, self.real_dim)
        s_flat = row_scale.reshape(-1)
        d_flat = row_detune.reshape(-1)
        pi_flat = row_pi.reshape(-1, 3)
        y_flat = targets.reshape(-1).long()
        n_tok = x_flat.size(0)
        c_sz = max(1, min(int(eval_chunk_size), n_tok))
        w_t = w_eff.t()

        tot_nll = 0.0
        tot_ok = 0.0
        tot_cnt = 0
        for s0 in range(0, n_tok, c_sz):
            s1 = min(n_tok, s0 + c_sz)
            yc = y_flat[s0:s1]
            valid = (yc >= 0) & (yc < self.valid_vocab_size)
            cnt_c = int(valid.sum())
            if cnt_c == 0:
                continue
            intens = self._chunk_intensities(
                x_flat[s0:s1], w_t, w_pos, s_flat[s0:s1], d_flat[s0:s1], pi_flat[s0:s1]
            )
            z_t = intens.sum(dim=-1, keepdim=True)
            yc_safe = torch.where(valid, yc, yc.new_zeros(()))
            i_y = intens.gather(1, yc_safe.unsqueeze(1))
            nll_c = torch.where(valid, (torch.log(z_t) - torch.log(i_y)).squeeze(1), z_t.new_zeros(()).squeeze(-1))
            preds = intens[:, : self.valid_vocab_size].argmax(dim=-1)
            hits_c = ((preds == yc_safe) & valid).sum()
            tot_nll += float(nll_c.sum())
            tot_ok += float(hits_c)
            tot_cnt += cnt_c
        return tot_nll, tot_ok, tot_cnt


__all__ = [
    "WAVE98_BETA_SPAN",
    "WAVE98_FOCK_BIAS_INIT",
    "WAVE98_FOCK_WEIGHT_FLOOR",
    "WAVE98_HOMODYNE_FLOOR",
    "WAVE98_HOMODYNE_RAMP_EPS",
    "WAVE98_LO_DETUNE_MAX",
    "WAVE98_PADDED_VOCAB_SIZE",
    "WAVE98_PARSEVAL_C_STAR",
    "WAVE98_POVM_WEIGHT_FLOOR",
    "WAVE98_READOUT_CHUNK_TOKENS",
    "WAVE98_VACUUM_DIM",
    "WAVE98_VAC_PROJ_INIT_STD",
    "WAVE98_VALID_VOCAB_SIZE",
    "Wave98MultiFockCEFn",
    "Wave98MultiFockConfig",
    "Wave98MultiFockReadout",
    "Wave98ReadoutMode",
]
