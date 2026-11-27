r"""Vacuum-Augmented Coherent Homodyne $2p$-Boson Readout (`Wave 97` / `EXPERIMENT_PLAN_117.md`).

When to Use This Building Block:
- Use `Wave97VacuumHomodyneReadout` and `Wave97ReadoutMode` to compare genuine low-order
  coherent homodyne Born readouts (`2p in {2, 4, 8, 16}`, i.e. `p in {1, 2, 4, 8}` bosons)
  directly against an explicit `SOFTMAX_REFERENCE` readout on the identical Wave 96 quantum trunk:
  1. Executes **ONE** `128`-aligned `50,304`-column Tensor-Core GEMM `(c_len, 2*d_c) @ (2*d_c, 50304)`
     for $r_{t,v} = \operatorname{Re}\langle w_v | \psi_t \rangle$ (half the GEMM FLOPs of Wave 96's
     phase-blind `(a, b)` readout).
  2. Embeds each ket in $\mathcal{H}_{\text{vocab}} \oplus \mathcal{H}_{\text{vac}}$ (`d_vac = 4`)
     to compute the exact vacuum angle $\cos\theta_{\text{vac}}(t) = (1 + \|v_t\|_2^2)^{-1/2}$ and
     smooth local-oscillator detuning $\delta_{\text{LO}}(t)$, eliminating Wave 96's `alpha_born`
     cancellation and `0.383` Parseval noise floor.
  3. Evaluates $\Phi_n(z) = u_+^n$ via repeated squaring with the smooth algebraic positive ramp
     $u_+ = \frac{1}{2}(u + \sqrt{u^2 + \varepsilon_{\text{ramp}}})$ (`0` `exp`/`softmax`/`tanh`/
     `relu`/`clamp_min`) and exact derivative identity $\partial\Phi_n/\partial z = \Phi_n / d$.
  4. Adds `born_floor` per token before summing $Z_t = \sum_v I_{t,v}$, making floor collapse
     strictly yield $\ln(50,257) = 10.825$ nats (immune to floor reward-hacking).
  5. Enforces Rule-9 single-pass custom autograd (`1` forward chunk loop, `5` saved tensors, `0`
     chunk loops in `backward()`, `0` `.item()` syncs).

Why It Was Built & Provenance (`EXPERIMENT_PLAN_117.md` / `Wave 97` / Rule 6):
- Directly diagnoses and closes the `+0.72`-nat AR convergence gap between Wave 96 (`4.72` @ `65.5M`)
  and Wave 95 (`3.99` @ `65.5M`) without modifying Wave 95, Wave 96, or any frozen legacy file.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any

import torch
from torch import Tensor, nn

from ..benchmarks.zero_ppmi_byte_pair_cholesky_lab import OnlineCausalZipfTracker
from .fat_quantum_blocks import (
    FAT_QUANTUM_NORM_EPS,
    FAT_QUANTUM_READOUT_SOFTCAP,
    FusedAlignedReadoutConfig,
    FusedAlignedVocabReadout,
    ReadoutWeightMode,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_117.md Section 3
# ==============================================================================
WAVE97_VALID_VOCAB_SIZE: int = 50_257
WAVE97_PADDED_VOCAB_SIZE: int = 50_304
WAVE97_VACUUM_DIM: int = 4
WAVE97_PARSEVAL_C_STAR: float = 0.50
WAVE97_BETA_SPAN_FRAC: float = 0.875
WAVE97_LO_DETUNE_MAX: float = 12.0
WAVE97_HOMODYNE_RAMP_EPS: float = 1.0e-3
WAVE97_HOMODYNE_FLOOR: float = 1.0e-12
WAVE97_POVM_WEIGHT_FLOOR: float = 1.0e-7
WAVE97_VAC_PROJ_INIT_STD: float = 0.02
WAVE97_READOUT_CHUNK_TOKENS: int = 4096
WAVE97_TRITON_BLOCK_T: int = 16
WAVE97_TRITON_BLOCK_V: int = 1024


class Wave97ReadoutMode(str, Enum):
    """Explicit readout strategy enum spanning boson orders `p in {1, 2, 4, 8}` and `softmax` (Rule 3)."""

    VACUUM_HOMODYNE_P1 = "vacuum_homodyne_p1"
    VACUUM_HOMODYNE_P2 = "vacuum_homodyne_p2"
    VACUUM_HOMODYNE_P4 = "vacuum_homodyne_p4"
    VACUUM_HOMODYNE_P8 = "vacuum_homodyne_p8"
    SOFTMAX_REFERENCE = "softmax_reference"

    @property
    def poly_degree(self) -> int:
        """Return polynomial intensity degree `n = 2p` (`0` for `SOFTMAX_REFERENCE`)."""
        mapping = {
            Wave97ReadoutMode.VACUUM_HOMODYNE_P1: 2,
            Wave97ReadoutMode.VACUUM_HOMODYNE_P2: 4,
            Wave97ReadoutMode.VACUUM_HOMODYNE_P4: 8,
            Wave97ReadoutMode.VACUUM_HOMODYNE_P8: 16,
            Wave97ReadoutMode.SOFTMAX_REFERENCE: 0,
        }
        return mapping[self]

    @property
    def is_softmax_reference(self) -> bool:
        return self == Wave97ReadoutMode.SOFTMAX_REFERENCE


@dataclass(frozen=True)
class Wave97HomodyneReadoutConfig:
    """Configuration for `Wave97VacuumHomodyneReadout` (`<= 8` fields, Rule 2)."""

    d_c: int = 512
    mode: Wave97ReadoutMode = Wave97ReadoutMode.VACUUM_HOMODYNE_P2
    vocab_size: int = WAVE97_PADDED_VOCAB_SIZE
    valid_vocab_size: int = WAVE97_VALID_VOCAB_SIZE
    vacuum_dim: int = WAVE97_VACUUM_DIM
    chunk_tokens: int = WAVE97_READOUT_CHUNK_TOKENS
    weight_mode: ReadoutWeightMode = "untied"
    bfloat16_weights: bool = True


if HAS_TRITON:

    @triton.jit
    def _wave97_vacuum_homodyne_ce_inplace_kernel(
        r_ptr,
        w_pos_ptr,
        row_scale_ptr,
        row_detune_ptr,
        target_ptr,
        loss_ptr,
        dw_pos_ptr,
        dscale_ptr,
        ddetune_ptr,
        inv_denom_ptr,
        stride_row,
        c_len: int,
        padded_vocab: int,
        valid_vocab: int,
        ramp_eps: float,
        born_floor: float,
        POLY_DEGREE: tl.constexpr,
        NEED_DW_POS: tl.constexpr,
        NEED_DSCALE: tl.constexpr,
        NEED_DDETUNE: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Fused in-place single-GEMM vacuum homodyne CE + exact backward (`0` `tl.exp`/`tanh`/`relu`)."""
        pid_t = tl.program_id(0)
        rows = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        row_mask = rows < c_len

        y_t = tl.load(target_ptr + rows, mask=row_mask, other=-1)
        s_row = tl.load(row_scale_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
        d_row = tl.load(row_detune_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
        inv_denom = tl.load(inv_denom_ptr).to(tl.float32)
        is_valid_row = row_mask & (y_t >= 0) & (y_t < valid_vocab)
        eff_scale = tl.where(is_valid_row, inv_denom, 0.0)
        inv_deg = 1.0 / float(POLY_DEGREE)

        z_t = tl.zeros((BLOCK_T,), dtype=tl.float32)
        for v_off in range(0, valid_vocab, BLOCK_V):
            cols = v_off + tl.arange(0, BLOCK_V)
            col_mask = cols < valid_vocab
            mask_2d = row_mask[:, None] & col_mask[None, :]
            r_val = tl.load(r_ptr + rows[:, None] * stride_row + cols[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            wp = tl.load(w_pos_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            z_val = s_row[:, None] * r_val - d_row[:, None]
            u = 1.0 + z_val * inv_deg
            rad = tl.sqrt(u * u + ramp_eps)
            up = 0.5 * (u + rad)
            u2 = up * up
            if POLY_DEGREE == 2:
                phi = u2
            elif POLY_DEGREE == 4:
                phi = u2 * u2
            elif POLY_DEGREE == 8:
                u4 = u2 * u2
                phi = u4 * u4
            else:
                u4 = u2 * u2
                u8 = u4 * u4
                phi = u8 * u8
            intens = tl.where(col_mask[None, :], wp[None, :] * phi + born_floor, 0.0)
            z_t += tl.sum(intens, axis=1)

        y_safe = tl.where(is_valid_row, y_t, 0)
        r_y = tl.load(r_ptr + rows * stride_row + y_safe, mask=is_valid_row, other=0.0).to(tl.float32)
        wp_y = tl.load(w_pos_ptr + y_safe, mask=is_valid_row, other=0.0).to(tl.float32)
        z_y = s_row * r_y - d_row
        u_y = 1.0 + z_y * inv_deg
        up_y = 0.5 * (u_y + tl.sqrt(u_y * u_y + ramp_eps))
        u2_y = up_y * up_y
        if POLY_DEGREE == 2:
            phi_y = u2_y
        elif POLY_DEGREE == 4:
            phi_y = u2_y * u2_y
        elif POLY_DEGREE == 8:
            u4_y = u2_y * u2_y
            phi_y = u4_y * u4_y
        else:
            u4_y = u2_y * u2_y
            u8_y = u4_y * u4_y
            phi_y = u8_y * u8_y
        i_y = wp_y * phi_y + born_floor
        row_loss = tl.where(is_valid_row, eff_scale * (tl.log(z_t) - tl.log(i_y)), 0.0)
        tl.store(loss_ptr + rows, row_loss, mask=row_mask)

        inv_z = tl.where(is_valid_row, 1.0 / z_t, 0.0)
        inv_iy = tl.where(is_valid_row, 1.0 / i_y, 0.0)
        ds_acc = tl.zeros((BLOCK_T,), dtype=tl.float32)
        dd_acc = tl.zeros((BLOCK_T,), dtype=tl.float32)

        for v_off in range(0, padded_vocab, BLOCK_V):
            cols = v_off + tl.arange(0, BLOCK_V)
            in_pad = cols < padded_vocab
            in_val = cols < valid_vocab
            mask_pad = row_mask[:, None] & in_pad[None, :]
            mask_val = row_mask[:, None] & in_val[None, :]
            r_val = tl.load(r_ptr + rows[:, None] * stride_row + cols[None, :], mask=mask_val, other=0.0).to(tl.float32)
            wp = tl.load(w_pos_ptr + cols, mask=in_val, other=0.0).to(tl.float32)
            z_val = s_row[:, None] * r_val - d_row[:, None]
            u = 1.0 + z_val * inv_deg
            rad = tl.sqrt(u * u + ramp_eps)
            up = 0.5 * (u + rad)
            u2 = up * up
            if POLY_DEGREE == 2:
                phi = u2
            elif POLY_DEGREE == 4:
                phi = u2 * u2
            elif POLY_DEGREE == 8:
                u4 = u2 * u2
                phi = u4 * u4
            else:
                u4 = u2 * u2
                u8 = u4 * u4
                phi = u8 * u8

            is_tgt = (cols[None, :] == y_t[:, None]) & is_valid_row[:, None]
            delta = eff_scale[:, None] * (inv_z[:, None] - tl.where(is_tgt, inv_iy[:, None], 0.0))
            delta = tl.where(mask_val, delta, 0.0)
            if NEED_DW_POS:
                tl.atomic_add(dw_pos_ptr + cols, tl.sum(delta * phi, axis=0), mask=in_val)
            # Exact algebraic identity: d(u_+^n)/dz = u_+^n / sqrt(u^2 + ramp_eps) = phi / rad
            g_z = delta * wp[None, :] * (phi / rad)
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


def _poly_power_from_u_pos(u_pos: Tensor, degree: int) -> Tensor:
    """Compute `u_pos ** degree` for `degree in {2, 4, 8, 16}` via repeated squaring."""
    u2 = u_pos.square()
    if degree == 2:
        return u2
    u4 = u2.square()
    if degree == 4:
        return u4
    u8 = u4.square()
    if degree == 8:
        return u8
    return u8.square()


def _eager_vacuum_homodyne_ce_chunk(
    r_chunk: Tensor,
    w_pos: Tensor,
    s_c: Tensor,
    d_c_row: Tensor,
    yc: Tensor,
    inv_denom: Tensor,
    meta: tuple[int, int, float, float],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Exact PyTorch fallback matching `_wave97_vacuum_homodyne_ce_inplace_kernel` (`<= 8` args)."""
    valid_vocab, poly_degree, ramp_eps, born_floor = meta
    v_pad = r_chunk.size(1)
    acc_dt = torch.float64 if r_chunk.dtype == torch.float64 else torch.float32
    r_f = r_chunk.to(acc_dt)
    s_f = s_c.to(acc_dt).unsqueeze(1)
    d_f = d_c_row.to(acc_dt).unsqueeze(1)

    col_idx = torch.arange(v_pad, device=r_f.device)
    col_valid = col_idx < int(valid_vocab)
    wp = torch.where(col_valid, w_pos.to(acc_dt), w_pos.new_zeros((), dtype=acc_dt))

    z_val = s_f * r_f - d_f
    u = 1.0 + z_val * (1.0 / float(poly_degree))
    rad = torch.sqrt(u.square() + float(ramp_eps))
    u_pos = 0.5 * (u + rad)
    phi = _poly_power_from_u_pos(u_pos, int(poly_degree))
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
    g_z = delta * wp.unsqueeze(0) * (phi / rad)
    ds_c = (g_z * r_f).sum(dim=-1)
    dd_c = -g_z.sum(dim=-1)
    g_r = (g_z * s_f).to(r_chunk.dtype)
    return c_loss, g_r, dwp_c, ds_c, dd_c


class Wave97VacuumHomodyneCEFn(torch.autograd.Function):
    """Rule-9 single-pass Vacuum Homodyne Born CE (`1` forward loop, `5` saved tensors, `0` `.item()`)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        xc_norm: Tensor,
        w_eff: Tensor,
        w_pos: Tensor,
        row_scale: Tensor,
        row_detune: Tensor,
        targets: Tensor,
        meta: tuple[int, int, int, float, float, bool],
    ) -> Tensor:
        valid_vocab, poly_degree, chunk_tokens, ramp_eps, born_floor, use_triton_ce = meta
        with torch.no_grad():
            orig_shape = xc_norm.shape
            d_real = xc_norm.size(-1)
            x_flat = xc_norm.reshape(-1, d_real)
            s_flat = row_scale.reshape(-1)
            d_flat = row_detune.reshape(-1)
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
            s_acc = s_flat.to(acc_dt).contiguous()
            d_acc = d_flat.to(acc_dt).contiguous()

            valid_mask = (y_flat >= 0) & (y_flat < int(valid_vocab))
            denom_t = valid_mask.to(acc_dt).sum()
            inv_denom = 1.0 / torch.maximum(denom_t, denom_t.new_tensor(1.0))

            need_dx = bool(ctx.needs_input_grad[0])
            need_dw = bool(ctx.needs_input_grad[1])
            need_dwp = bool(ctx.needs_input_grad[2])
            need_ds = bool(ctx.needs_input_grad[3])
            need_dd = bool(ctx.needs_input_grad[4])

            dx_work = torch.empty_like(x_work) if need_dx else None
            dw_work = torch.zeros_like(w_work) if need_dw else None
            dwp_work = torch.zeros((w_work.size(0),), device=x_flat.device, dtype=acc_dt)
            ds_work = torch.zeros((n_tok,), device=x_flat.device, dtype=acc_dt)
            dd_work = torch.zeros((n_tok,), device=x_flat.device, dtype=acc_dt)
            total_loss = torch.zeros((), device=x_flat.device, dtype=acc_dt)

            v_pad = w_work.size(0)
            dispatch_active = torch._C._len_torch_dispatch_stack() > 0
            triton_ok = bool(
                HAS_TRITON
                and x_flat.is_cuda
                and x_flat.dtype != torch.float64
                and use_triton_ce
                and not dispatch_active
                and int(poly_degree) in (2, 4, 8, 16)
            )
            r_buf = torch.empty((chunk_sz, v_pad), device=x_flat.device, dtype=work_dt)
            row_losses = torch.empty((chunk_sz,), device=x_flat.device, dtype=torch.float32) if triton_ok else None
            w_t = w_work.t()
            eager_meta = (int(valid_vocab), int(poly_degree), float(ramp_eps), float(born_floor))

            for start in range(0, n_tok, chunk_sz):
                end = min(start + chunk_sz, n_tok)
                c_len = end - start
                xc = x_work[start:end]
                yc = y_flat[start:end]
                r_slice = r_buf[:c_len]
                torch.mm(xc, w_t, out=r_slice)

                if triton_ok and row_losses is not None:
                    r_loss = row_losses[:c_len]
                    grid = (triton.cdiv(c_len, WAVE97_TRITON_BLOCK_T),)
                    _wave97_vacuum_homodyne_ce_inplace_kernel[grid](
                        r_slice,
                        w_pos_f,
                        s_acc[start:end],
                        d_acc[start:end],
                        yc,
                        r_loss,
                        dwp_work,
                        ds_work[start:end],
                        dd_work[start:end],
                        inv_denom,
                        r_slice.stride(0),
                        c_len,
                        v_pad,
                        int(valid_vocab),
                        float(ramp_eps),
                        float(born_floor),
                        POLY_DEGREE=int(poly_degree),
                        NEED_DW_POS=need_dwp,
                        NEED_DSCALE=need_ds,
                        NEED_DDETUNE=need_dd,
                        BLOCK_T=WAVE97_TRITON_BLOCK_T,
                        BLOCK_V=WAVE97_TRITON_BLOCK_V,
                        num_warps=8,
                    )
                    total_loss.add_(r_loss.sum())
                    g_r = r_slice
                else:
                    c_loss, g_r, dwp_c, ds_c, dd_c = _eager_vacuum_homodyne_ce_chunk(
                        r_slice, w_pos_f, s_acc[start:end], d_acc[start:end], yc, inv_denom, eager_meta
                    )
                    total_loss.add_(c_loss)
                    if need_dwp:
                        dwp_work.add_(dwp_c)
                    if need_ds:
                        ds_work[start:end].copy_(ds_c)
                    if need_dd:
                        dd_work[start:end].copy_(dd_c)

                if need_dx and dx_work is not None:
                    torch.mm(g_r, w_work, out=dx_work[start:end])
                if need_dw and dw_work is not None:
                    dw_work.addmm_(g_r.t(), xc)

            dx_s = dx_work.to(xc_norm.dtype).view(orig_shape) if dx_work is not None else x_flat.new_empty(0)
            dw_s = dw_work.to(w_eff.dtype) if dw_work is not None else w_eff.new_empty(0)
            dwp_s = dwp_work.to(w_pos.dtype) if need_dwp else w_pos.new_empty(0)
            ds_s = ds_work.to(row_scale.dtype).view(row_scale.shape) if need_ds else row_scale.new_empty(0)
            dd_s = dd_work.to(row_detune.dtype).view(row_detune.shape) if need_dd else row_detune.new_empty(0)
            ctx.save_for_backward(dx_s, dw_s, dwp_s, ds_s, dd_s)
            ctx.needs_flags = (need_dx, need_dw, need_dwp, need_ds, need_dd)
            return total_loss

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:  # type: ignore[override]
        dx_s, dw_s, dwp_s, ds_s, dd_s = ctx.saved_tensors
        need_dx, need_dw, need_dwp, need_ds, need_dd = ctx.needs_flags
        use_f64 = any(
            t.dtype == torch.float64
            for t, need in ((dx_s, need_dx), (dw_s, need_dw), (dwp_s, need_dwp), (ds_s, need_ds), (dd_s, need_dd))
            if need
        )
        g_dt = torch.float64 if use_f64 else torch.float32
        g = grad_out.to(g_dt)
        dx = (dx_s.to(g_dt) * g).to(dx_s.dtype) if need_dx else None
        dw = (dw_s.to(g_dt) * g).to(dw_s.dtype) if need_dw else None
        dwp = (dwp_s.to(g_dt) * g).to(dwp_s.dtype) if need_dwp else None
        ds = (ds_s.to(g_dt) * g).to(ds_s.dtype) if need_ds else None
        dd = (dd_s.to(g_dt) * g).to(dd_s.dtype) if need_dd else None
        return dx, dw, dwp, ds, dd, None, None


def _algebraic_positive_povm_weights(povm_theta: Tensor, valid_vocab_mask: Tensor) -> Tensor:
    """Unbounded algebraic positive POVM map `((theta + sqrt(theta^2 + 1)) / 2)^2 + eps` (`0` `exp`)."""
    th = povm_theta.to(torch.float64 if povm_theta.dtype == torch.float64 else torch.float32)
    half_pos = 0.5 * (th + torch.sqrt(th.square() + 1.0))
    return (half_pos.square() + WAVE97_POVM_WEIGHT_FLOOR) * valid_vocab_mask.to(th.dtype)


class Wave97VacuumHomodyneReadout(nn.Module):
    """Single-GEMM Vacuum-Augmented Homodyne `2p`-Boson Readout & Softmax Reference (`Wave 97`)."""

    def __init__(self, cfg: Wave97HomodyneReadoutConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mode = cfg.mode
        self.complex_dim = int(cfg.d_c)
        self.real_dim = 2 * self.complex_dim
        self.vocab_size = int(cfg.vocab_size)
        self.valid_vocab_size = min(int(cfg.valid_vocab_size), self.vocab_size)
        self.poly_degree = int(cfg.mode.poly_degree)
        self.chunk_tokens = int(cfg.chunk_tokens)
        self.vacuum_dim = max(1, int(cfg.vacuum_dim))
        self.beta_0 = WAVE97_PARSEVAL_C_STAR * math.sqrt(float(self.real_dim))
        self.beta_span = WAVE97_BETA_SPAN_FRAC * self.beta_0
        self.ramp_eps = WAVE97_HOMODYNE_RAMP_EPS
        self.born_floor = WAVE97_HOMODYNE_FLOOR

        self.zipf_tracker = OnlineCausalZipfTracker(
            vocab_size=self.valid_vocab_size,
            valid_vocab_size=self.valid_vocab_size,
        )

        if self.mode.is_softmax_reference:
            ref_cfg = FusedAlignedReadoutConfig(
                real_dim=self.real_dim,
                vocab_size=self.vocab_size,
                valid_vocab_size=self.valid_vocab_size,
                softcap=FAT_QUANTUM_READOUT_SOFTCAP,
                chunk_tokens=self.chunk_tokens,
                weight_mode=cfg.weight_mode,
                use_fp8=False,
                bfloat16_weights=cfg.bfloat16_weights,
            )
            self.softmax_ref: FusedAlignedVocabReadout | None = FusedAlignedVocabReadout(ref_cfg)
            self.register_parameter("w_vocab", None)
            self.register_parameter("povm_theta", None)
            self.register_parameter("beta_raw", None)
            self.register_parameter("lo_bias", None)
            self.vac_proj: nn.Linear | None = None
            self.lo_proj: nn.Linear | None = None
        else:
            self.softmax_ref = None
            w_dt = torch.bfloat16 if cfg.bfloat16_weights else torch.float32
            w_init = torch.randn((self.vocab_size, self.real_dim), dtype=torch.float32)
            w_init = w_init * torch.rsqrt(w_init.square().sum(dim=-1, keepdim=True) + FAT_QUANTUM_NORM_EPS)
            w_init[self.valid_vocab_size :] = 0.0
            self.w_vocab = nn.Parameter(w_init.to(w_dt))

            p_zipf = self.zipf_tracker.p_zipf.float()
            p_rel = p_zipf / torch.maximum(p_zipf.mean(), p_zipf.new_full((), 1.0e-12))
            s_rel = torch.sqrt(torch.maximum(p_rel, p_rel.new_full((), 1.0e-6)))
            theta_init = s_rel - (1.0 / s_rel)
            full_theta = torch.zeros((self.vocab_size,), dtype=torch.float32)
            full_theta[: self.valid_vocab_size] = theta_init
            self.povm_theta = nn.Parameter(full_theta)

            self.beta_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.lo_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.vac_proj = nn.Linear(self.real_dim, self.vacuum_dim, bias=False)
            self.lo_proj = nn.Linear(self.real_dim, 1, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.vac_proj.weight, mean=0.0, std=WAVE97_VAC_PROJ_INIT_STD)
                self.lo_proj.weight.zero_()
            if cfg.bfloat16_weights:
                self.vac_proj.to(dtype=torch.bfloat16)
                self.lo_proj.to(dtype=torch.bfloat16)

        v_mask = (torch.arange(self.vocab_size, dtype=torch.long) < self.valid_vocab_size).to(torch.float32)
        self.register_buffer("valid_vocab_mask", v_mask, persistent=False)
        self._eval_w_cache: Tensor | None = None

    def _prepare_homodyne_inputs(
        self,
        h_3d: Tensor,
        use_eval_cache: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute `(xc_norm, w_eff, w_pos, row_scale, row_detune)` (`0` forbidden ops)."""
        assert self.w_vocab is not None and self.povm_theta is not None
        assert self.beta_raw is not None and self.lo_bias is not None
        assert self.vac_proj is not None and self.lo_proj is not None

        acc_dt = torch.float64 if h_3d.dtype == torch.float64 else torch.float32
        work_dt = (
            torch.bfloat16
            if (h_3d.is_cuda and (h_3d.dtype == torch.bfloat16 or torch.is_autocast_enabled()))
            else h_3d.dtype
        )
        h_f = h_3d.to(acc_dt)
        xc_norm_f = h_f * torch.rsqrt(h_f.square().sum(dim=-1, keepdim=True) + FAT_QUANTUM_NORM_EPS)
        xc_norm = xc_norm_f.to(dtype=work_dt)

        if use_eval_cache and not self.training and self._eval_w_cache is not None:
            w_eff = self._eval_w_cache if self._eval_w_cache.dtype == work_dt else self._eval_w_cache.to(dtype=work_dt)
        else:
            w_f = self.w_vocab.to(acc_dt)
            w_inv = torch.rsqrt(w_f.square().sum(dim=-1, keepdim=True) + FAT_QUANTUM_NORM_EPS)
            w_eff = (w_f * w_inv * self.valid_vocab_mask.to(acc_dt).unsqueeze(-1)).to(dtype=work_dt)

        w_pos = _algebraic_positive_povm_weights(self.povm_theta.to(acc_dt), self.valid_vocab_mask)
        b_raw = self.beta_raw.to(acc_dt)
        beta_eff = self.beta_0 + self.beta_span * (b_raw * torch.rsqrt(1.0 + b_raw.square()))

        xc_proj = xc_norm if xc_norm.dtype == self.vac_proj.weight.dtype else xc_norm.to(self.vac_proj.weight.dtype)
        vac_amp = self.vac_proj(xc_proj).to(acc_dt)
        cos_vac = torch.rsqrt(1.0 + vac_amp.square().sum(dim=-1))
        row_scale = beta_eff * cos_vac

        lo_raw = self.lo_proj(xc_proj).to(acc_dt).squeeze(-1) + self.lo_bias.to(acc_dt)
        row_detune = WAVE97_LO_DETUNE_MAX * (lo_raw * torch.rsqrt(1.0 + lo_raw.square()))
        return xc_norm, w_eff, w_pos, row_scale, row_detune

    @torch.no_grad()
    def prepare_eval_cache(self, read_in: Any | None = None) -> None:
        if self.softmax_ref is not None:
            self.softmax_ref.prepare_eval_cache(read_in=read_in)
            return
        assert self.w_vocab is not None
        dt = torch.bfloat16 if self.w_vocab.is_cuda else torch.float32
        w_f = self.w_vocab.float()
        w_inv = torch.rsqrt(w_f.square().sum(dim=-1, keepdim=True) + FAT_QUANTUM_NORM_EPS)
        self._eval_w_cache = (w_f * w_inv * self.valid_vocab_mask.unsqueeze(-1)).to(dtype=dt).detach()

    def clear_eval_cache(self) -> None:
        if self.softmax_ref is not None:
            self.softmax_ref.clear_eval_cache()
        self._eval_w_cache = None

    @torch.no_grad()
    def update_zipf_from_targets_(self, targets: Tensor) -> None:
        self.zipf_tracker.update_from_training_batch_(targets)
        if self.softmax_ref is not None:
            self.softmax_ref.update_zipf_from_targets_(targets)

    @torch.no_grad()
    def inspect_readout_telemetry(self, h_3d: Tensor) -> dict[str, float]:
        """Return eval-only vacuum angle, local-oscillator detuning, and Parseval scale telemetry."""
        if self.softmax_ref is not None:
            return {"mode": 0.0, "beta_eff": float(FAT_QUANTUM_READOUT_SOFTCAP), "cos_theta_vac_mean": 1.0, "lo_detune_mean": 0.0}
        assert self.beta_raw is not None
        _, _, _, row_scale, row_detune = self._prepare_homodyne_inputs(h_3d, use_eval_cache=True)
        b_raw = float(self.beta_raw.float())
        beta_eff = self.beta_0 + self.beta_span * (b_raw / math.sqrt(1.0 + b_raw * b_raw))
        cos_vac = row_scale.float() / max(beta_eff, 1.0e-8)
        return {
            "beta_eff": float(beta_eff),
            "cos_theta_vac_mean": float(cos_vac.mean()),
            "cos_theta_vac_std": float(cos_vac.std()),
            "lo_detune_mean": float(row_detune.float().mean()),
            "lo_detune_std": float(row_detune.float().std()),
        }

    def forward_loss(
        self,
        h_3d: Tensor,
        targets: Tensor,
        read_in: Any | None = None,
        ignore_index: int = -100,
        use_triton_ce: bool = True,
    ) -> Tensor:
        """Compute single-GEMM vacuum homodyne Born CE (or `softmax_ref` CE) (`<= 8` args)."""
        if self.softmax_ref is not None:
            tgt_eff = targets
            if int(ignore_index) != -100:
                tgt_eff = torch.where(targets == int(ignore_index), targets.new_full((), -100), targets)
            return self.softmax_ref.forward_loss(h_3d, tgt_eff, read_in=read_in, use_triton_ce=use_triton_ce)
        xc_norm, w_eff, w_pos, row_scale, row_detune = self._prepare_homodyne_inputs(h_3d, use_eval_cache=False)
        tgt_eff = targets
        if int(ignore_index) != -100:
            tgt_eff = torch.where(targets == int(ignore_index), targets.new_full((), -100), targets)
        meta = (
            self.valid_vocab_size,
            self.poly_degree,
            self.chunk_tokens,
            self.ramp_eps,
            self.born_floor,
            bool(use_triton_ce),
        )
        return Wave97VacuumHomodyneCEFn.apply(
            xc_norm, w_eff, w_pos, row_scale, row_detune, tgt_eff, meta
        )  # type: ignore[return-value]

    def _chunk_intensities(
        self,
        xc_chunk: Tensor,
        w_t: Tensor,
        w_pos: Tensor,
        s_chunk: Tensor,
        d_chunk: Tensor,
    ) -> Tensor:
        """Compute valid vacuum-homodyne Born intensities `(c_len, vocab_size)` (`0` forbidden ops)."""
        r_val = torch.mm(xc_chunk, w_t).float()
        z_val = s_chunk.float().unsqueeze(1) * r_val - d_chunk.float().unsqueeze(1)
        u = 1.0 + z_val * (1.0 / float(self.poly_degree))
        u_pos = 0.5 * (u + torch.sqrt(u.square() + self.ramp_eps))
        phi = _poly_power_from_u_pos(u_pos, self.poly_degree)
        v_mask = self.valid_vocab_mask.float().unsqueeze(0)
        return torch.where(v_mask > 0.0, w_pos.float().unsqueeze(0) * phi + self.born_floor, phi.new_zeros(()))

    @torch.no_grad()
    def compute_valid_probs(
        self,
        h_3d: Tensor,
        read_in: Any | None = None,
    ) -> Tensor:
        """Return `(..., vocab_size)` normalized probabilities (`[..., valid_vocab:] == 0.0`)."""
        if self.softmax_ref is not None:
            raise RuntimeError("compute_valid_probs on SOFTMAX_REFERENCE should use FusedAlignedVocabReadout directly.")

        orig_shape = h_3d.shape[:-1]
        xc_norm, w_eff, w_pos, row_scale, row_detune = self._prepare_homodyne_inputs(h_3d, use_eval_cache=True)
        x_flat = xc_norm.reshape(-1, self.real_dim)
        s_flat = row_scale.reshape(-1)
        d_flat = row_detune.reshape(-1)
        n_tok = x_flat.size(0)
        c_sz = max(1, min(self.chunk_tokens, n_tok))
        w_t = w_eff.t()
        chunks: list[Tensor] = []
        for s0 in range(0, n_tok, c_sz):
            s1 = min(n_tok, s0 + c_sz)
            intens = self._chunk_intensities(x_flat[s0:s1], w_t, w_pos, s_flat[s0:s1], d_flat[s0:s1])
            z_t = intens.sum(dim=-1, keepdim=True)
            chunks.append(intens / z_t)
        probs = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
        return probs.view(*orig_shape, self.vocab_size)

    @torch.no_grad()
    def eval_chunked_logits_loss_top1(
        self,
        h_read: Tensor,
        targets: Tensor,
        eval_chunk_size: int = WAVE97_READOUT_CHUNK_TOKENS,
        read_in: Any | None = None,
    ) -> tuple[float, float, int]:
        """Evaluate exact `(nll_sum, top1_hits, valid_count)` matching official Shard-0 evaluator."""
        if self.softmax_ref is not None:
            return self.softmax_ref.eval_chunked_loss_top1(
                h_read, targets, read_in=read_in, chunk_tokens=eval_chunk_size
            )

        xc_norm, w_eff, w_pos, row_scale, row_detune = self._prepare_homodyne_inputs(h_read, use_eval_cache=True)
        x_flat = xc_norm.reshape(-1, self.real_dim)
        s_flat = row_scale.reshape(-1)
        d_flat = row_detune.reshape(-1)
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
            intens = self._chunk_intensities(x_flat[s0:s1], w_t, w_pos, s_flat[s0:s1], d_flat[s0:s1])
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
    "WAVE97_BETA_SPAN_FRAC",
    "WAVE97_HOMODYNE_FLOOR",
    "WAVE97_HOMODYNE_RAMP_EPS",
    "WAVE97_LO_DETUNE_MAX",
    "WAVE97_PADDED_VOCAB_SIZE",
    "WAVE97_PARSEVAL_C_STAR",
    "WAVE97_POVM_WEIGHT_FLOOR",
    "WAVE97_READOUT_CHUNK_TOKENS",
    "WAVE97_VACUUM_DIM",
    "WAVE97_VALID_VOCAB_SIZE",
    "Wave97HomodyneReadoutConfig",
    "Wave97ReadoutMode",
    "Wave97VacuumHomodyneCEFn",
    "Wave97VacuumHomodyneReadout",
]
