r"""`128`-Aligned `50,304`-Column Complex Born POVM Readout (`Wave 96` / `EXPERIMENT_PLAN_116.md`).

When to Use This Building Block:
- Use `Wave96BornPOVMReadout` and `Wave96BornPOVMCEFn` as the drop-in `0`-`exp`/`tanh`/`softmax`
  readout and Born-POVM decoder for `Wave96QuantumSpeedrunGPT`:
  1. Executes a `128`-aligned `50,304`-column Tensor-Core complex inner product
     `<v | psi_t> = a_{t,v} + i b_{t,v}` via 1 packed GEMM `(2*c_len, 2*d_c) @ (2*d_c, 50304)`.
  2. Computes polynomial Born-power POVM intensities
     `I_{t,v} = w_pos[v] * (alpha_born * (a_{t,v}^2 + b_{t,v}^2) + born_floor)^p`
     for `v < 50,257` (columns `>= 50,257` strictly masked to `0.0`) with `0` `exp`, `0` `tanh`,
     `0` `softmax`, `0` `clamp_min`, and `0` blocking `.item()` syncs.
  3. Enforces Rule-9 single-pass custom autograd (`1` forward vocabulary-chunk loop, `4` saved
     tensors, `0` chunk loops in `backward()`).
  4. Provides Born-POVM `compute_valid_probs` (`0` `torch.softmax`) for AR & block decoding.

Why It Was Built & Provenance (`EXPERIMENT_PLAN_116.md` / `Wave 96`):
- Replaces Wave 95's classical `tanh` softcap + `tl.exp` softmax readout (`FusedAlignedVocabReadout`)
  while keeping `128`-aligned Tensor-Core saturation and `>= 50%` BF16 MFU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from ..benchmarks.zero_ppmi_byte_pair_cholesky_lab import OnlineCausalZipfTracker
from .fat_quantum_blocks import FAT_QUANTUM_NORM_EPS, PackedComplexLinear, ReadoutWeightMode

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_116.md Section 3
# ==============================================================================
WAVE96_VALID_VOCAB_SIZE: int = 50_257
WAVE96_PADDED_VOCAB_SIZE: int = 50_304
WAVE96_BORN_POVM_POWER: int = 2
WAVE96_BORN_POVM_FLOOR: float = 1.0e-12
WAVE96_BORN_POVM_WEIGHT_FLOOR: float = 1.0e-7
WAVE96_BORN_POVM_CHUNK_TOKENS: int = 4096
WAVE96_BORN_POVM_THETA_MIN: float = -3.9
WAVE96_BORN_POVM_THETA_MAX: float = 12.0
WAVE96_BORN_POVM_TRITON_BLOCK_T: int = 16
WAVE96_BORN_POVM_TRITON_BLOCK_V: int = 1024


@dataclass(frozen=True)
class Wave96BornPOVMConfig:
    """Configuration for `Wave96BornPOVMReadout` (`<= 8` fields, Rule 2)."""

    d_c: int = 512
    vocab_size: int = WAVE96_PADDED_VOCAB_SIZE
    valid_vocab_size: int = WAVE96_VALID_VOCAB_SIZE
    boson_power: int = WAVE96_BORN_POVM_POWER
    chunk_tokens: int = WAVE96_BORN_POVM_CHUNK_TOKENS
    born_floor: float = WAVE96_BORN_POVM_FLOOR
    weight_mode: ReadoutWeightMode = "untied"
    bfloat16_weights: bool = True


if HAS_TRITON:

    @triton.jit
    def _wave96_born_povm_ce_inplace_kernel(
        a_ptr,
        b_ptr,
        w_pos_ptr,
        target_ptr,
        weight_ptr,
        loss_ptr,
        dw_pos_ptr,
        dalpha_ptr,
        inv_denom_ptr,
        alpha_ptr,
        stride_row,
        c_len: int,
        padded_vocab: int,
        valid_vocab: int,
        born_floor: float,
        BOSON_POWER: tl.constexpr,
        HAS_WEIGHTS: tl.constexpr,
        NEED_DW_POS: tl.constexpr,
        NEED_DALPHA: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Fused in-place Born-POVM CE forward + `(g_a, g_b, dw_pos, dalpha)` kernel (`0` `tl.exp`/`tanh`)."""
        pid_t = tl.program_id(0)
        rows = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        row_mask = rows < c_len

        y_t = tl.load(target_ptr + rows, mask=row_mask, other=-1)
        w_row = tl.load(weight_ptr + rows, mask=row_mask, other=0.0).to(tl.float32) if HAS_WEIGHTS else 1.0
        inv_denom = tl.load(inv_denom_ptr).to(tl.float32)
        alpha_b = tl.load(alpha_ptr).to(tl.float32)
        is_valid_row = row_mask & (y_t >= 0) & (y_t < valid_vocab) & (w_row > 0.0)
        eff_scale = tl.where(is_valid_row, w_row * inv_denom, 0.0)

        z_t = tl.zeros((BLOCK_T,), dtype=tl.float32)
        for v_off in range(0, valid_vocab, BLOCK_V):
            cols = v_off + tl.arange(0, BLOCK_V)
            col_mask = cols < valid_vocab
            mask_2d = row_mask[:, None] & col_mask[None, :]
            a = tl.load(a_ptr + rows[:, None] * stride_row + cols[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + rows[:, None] * stride_row + cols[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            wp = tl.load(w_pos_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            q = alpha_b * (a * a + b * b) + born_floor
            q_p = q * q if BOSON_POWER == 2 else q
            intens = tl.where(col_mask[None, :], wp[None, :] * q_p, 0.0)
            z_t += tl.sum(intens, axis=1)
        z_t = z_t + born_floor

        y_safe = tl.where(is_valid_row, y_t, 0)
        a_y = tl.load(a_ptr + rows * stride_row + y_safe, mask=is_valid_row, other=0.0).to(tl.float32)
        b_y = tl.load(b_ptr + rows * stride_row + y_safe, mask=is_valid_row, other=0.0).to(tl.float32)
        wp_y = tl.load(w_pos_ptr + y_safe, mask=is_valid_row, other=0.0).to(tl.float32)
        q_y = alpha_b * (a_y * a_y + b_y * b_y) + born_floor
        q_y_p = q_y * q_y if BOSON_POWER == 2 else q_y
        i_y = wp_y * q_y_p + born_floor
        row_loss = tl.where(is_valid_row, eff_scale * (tl.log(z_t) - tl.log(i_y)), 0.0)
        tl.store(loss_ptr + rows, row_loss, mask=row_mask)

        inv_z = tl.where(is_valid_row, 1.0 / z_t, 0.0)
        inv_iy = tl.where(is_valid_row, 1.0 / i_y, 0.0)
        dalpha_acc = 0.0

        for v_off in range(0, padded_vocab, BLOCK_V):
            cols = v_off + tl.arange(0, BLOCK_V)
            in_pad = cols < padded_vocab
            in_val = cols < valid_vocab
            mask_pad = row_mask[:, None] & in_pad[None, :]
            mask_val = row_mask[:, None] & in_val[None, :]
            a = tl.load(a_ptr + rows[:, None] * stride_row + cols[None, :], mask=mask_val, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + rows[:, None] * stride_row + cols[None, :], mask=mask_val, other=0.0).to(tl.float32)
            wp = tl.load(w_pos_ptr + cols, mask=in_val, other=0.0).to(tl.float32)
            m2 = a * a + b * b
            q = alpha_b * m2 + born_floor
            q_p = q * q if BOSON_POWER == 2 else q
            q_pm1 = q if BOSON_POWER == 2 else 1.0
            is_tgt = (cols[None, :] == y_t[:, None]) & is_valid_row[:, None]
            delta = eff_scale[:, None] * (inv_z[:, None] - tl.where(is_tgt, inv_iy[:, None], 0.0))
            delta = tl.where(mask_val, delta, 0.0)
            if NEED_DW_POS:
                dwp_col = tl.sum(delta * q_p, axis=0)
                tl.atomic_add(dw_pos_ptr + cols, dwp_col, mask=in_val)
            p_coeff = float(BOSON_POWER) * wp[None, :] * q_pm1
            if NEED_DALPHA:
                dalpha_acc += tl.sum(delta * p_coeff * m2)
            s_tv = 2.0 * alpha_b * p_coeff * delta
            g_a = tl.where(mask_val, s_tv * a, 0.0)
            g_b = tl.where(mask_val, s_tv * b, 0.0)
            tl.store(a_ptr + rows[:, None] * stride_row + cols[None, :], g_a, mask=mask_pad)
            tl.store(b_ptr + rows[:, None] * stride_row + cols[None, :], g_b, mask=mask_pad)

        if NEED_DALPHA:
            tl.atomic_add(dalpha_ptr, dalpha_acc)


def _eager_born_povm_ce_chunk(
    ab_chunk: Tensor,
    w_pos: Tensor,
    yc: Tensor,
    wc: Tensor | None,
    inv_denom: Tensor,
    alpha_born: Tensor,
    meta: tuple[int, int, float],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pure-PyTorch fallback matching `_wave96_born_povm_ce_inplace_kernel` (`<= 8` args)."""
    valid_vocab, boson_power, born_floor = meta
    c_len = yc.size(0)
    v_pad = ab_chunk.size(1)
    acc_dt = torch.float64 if ab_chunk.dtype == torch.float64 else torch.float32
    a = ab_chunk[:c_len].to(acc_dt)
    b = ab_chunk[c_len:].to(acc_dt)
    alpha_b = alpha_born.to(acc_dt)

    col_idx = torch.arange(v_pad, device=a.device)
    col_valid = col_idx < int(valid_vocab)
    wp = torch.where(col_valid, w_pos.to(acc_dt), w_pos.new_zeros((), dtype=acc_dt))

    m2 = a * a + b * b
    q = alpha_b * m2 + float(born_floor)
    q_p = q * q if int(boson_power) == 2 else q
    q_pm1 = q if int(boson_power) == 2 else q.new_ones(())

    intens = wp.unsqueeze(0) * q_p
    z_t = intens.sum(dim=-1, keepdim=True) + float(born_floor)

    valid_row = (yc >= 0) & (yc < int(valid_vocab))
    row_w = wc.to(acc_dt) if wc is not None else torch.ones_like(yc, dtype=acc_dt)
    eff_scale = torch.where(valid_row & (row_w > 0.0), row_w, row_w.new_zeros(())) * inv_denom.to(acc_dt)
    yc_safe = torch.where(valid_row, yc, yc.new_zeros(()))

    i_y = intens.gather(1, yc_safe.unsqueeze(1)) + float(born_floor)
    tok_nll = torch.log(z_t) - torch.log(i_y)
    c_loss = (tok_nll.squeeze(1) * eff_scale).sum()

    is_tgt = (col_idx.unsqueeze(0) == yc_safe.unsqueeze(1)) & (eff_scale > 0.0).unsqueeze(1)
    inv_z = 1.0 / z_t
    inv_iy = 1.0 / i_y
    delta = eff_scale.unsqueeze(1) * (inv_z - torch.where(is_tgt, inv_iy, inv_z.new_zeros(())))
    delta = torch.where(col_valid.unsqueeze(0), delta, delta.new_zeros(()))

    dwp_c = (delta * q_p).sum(dim=0)
    p_coeff = float(boson_power) * wp.unsqueeze(0) * q_pm1
    dalpha_c = (delta * p_coeff * m2).sum()
    s_tv = 2.0 * alpha_b * p_coeff * delta
    g_both = torch.cat(((s_tv * a).to(ab_chunk.dtype), (s_tv * b).to(ab_chunk.dtype)), dim=0)
    return c_loss, g_both, dwp_c, dalpha_c


class Wave96BornPOVMCEFn(torch.autograd.Function):
    """Rule-9 single-pass Born-POVM CE (`1` forward chunk loop, `4` saved tensors, `0` `.item()`)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        xc_norm: Tensor,
        w_eff: Tensor,
        w_pos: Tensor,
        alpha_born: Tensor,
        targets: Tensor,
        token_weights: Tensor | None,
        meta: tuple[int, int, int, float, bool],
    ) -> Tensor:
        valid_vocab, boson_power, chunk_tokens, born_floor, use_triton_ce = meta
        with torch.no_grad():
            orig_shape = xc_norm.shape
            d_real = xc_norm.size(-1)
            x_flat = xc_norm.reshape(-1, d_real)
            y_flat = targets.reshape(-1).long()
            acc_dt = torch.float64 if x_flat.dtype == torch.float64 else torch.float32
            w_flat = token_weights.reshape(-1).to(acc_dt) if token_weights is not None else None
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
            alpha_acc = alpha_born.to(acc_dt).contiguous()
            alpha_tri = alpha_born.to(torch.float32).contiguous()

            valid_mask = (y_flat >= 0) & (y_flat < int(valid_vocab))
            if w_flat is not None:
                valid_mask = valid_mask & (w_flat > 0.0)
            denom_t = valid_mask.to(acc_dt).sum()
            inv_denom = 1.0 / torch.maximum(denom_t, denom_t.new_tensor(1.0))

            need_dx = bool(ctx.needs_input_grad[0])
            need_dw = bool(ctx.needs_input_grad[1])
            need_dwp = bool(ctx.needs_input_grad[2])
            need_da = bool(ctx.needs_input_grad[3])

            dx_work = torch.empty_like(x_work) if need_dx else None
            dw_work = torch.zeros_like(w_work) if need_dw else None
            dwp_work = torch.zeros((w_work.size(0),), device=x_flat.device, dtype=acc_dt)
            da_work = torch.zeros((), device=x_flat.device, dtype=acc_dt)
            total_loss = torch.zeros((), device=x_flat.device, dtype=acc_dt)

            v_pad = w_work.size(0)
            dispatch_active = torch._C._len_torch_dispatch_stack() > 0
            triton_ok = bool(
                HAS_TRITON
                and x_flat.is_cuda
                and x_flat.dtype != torch.float64
                and use_triton_ce
                and not dispatch_active
                and int(boson_power) in (1, 2)
            )
            ab_buf = torch.empty((2 * chunk_sz, v_pad), device=x_flat.device, dtype=work_dt)
            row_losses = torch.empty((chunk_sz,), device=x_flat.device, dtype=torch.float32) if triton_ok else None
            w_t = w_work.t()
            eager_meta = (int(valid_vocab), int(boson_power), float(born_floor))

            for start in range(0, n_tok, chunk_sz):
                end = min(start + chunk_sz, n_tok)
                c_len = end - start
                xc = x_work[start:end]
                yc = y_flat[start:end]
                wc = w_flat[start:end] if w_flat is not None else None

                xr_c, xi_c = xc.chunk(2, dim=-1)
                x_both = torch.cat((xc, torch.cat((xi_c, -xr_c), dim=-1)), dim=0)
                ab_slice = ab_buf[: 2 * c_len]
                torch.mm(x_both, w_t, out=ab_slice)

                if triton_ok and row_losses is not None:
                    r_loss = row_losses[:c_len]
                    w_ptr = wc if wc is not None else r_loss
                    grid = (triton.cdiv(c_len, WAVE96_BORN_POVM_TRITON_BLOCK_T),)
                    _wave96_born_povm_ce_inplace_kernel[grid](
                        ab_slice[:c_len],
                        ab_slice[c_len:],
                        w_pos_f,
                        yc,
                        w_ptr,
                        r_loss,
                        dwp_work,
                        da_work,
                        inv_denom,
                        alpha_tri,
                        ab_slice.stride(0),
                        c_len,
                        v_pad,
                        int(valid_vocab),
                        float(born_floor),
                        BOSON_POWER=int(boson_power),
                        HAS_WEIGHTS=(wc is not None),
                        NEED_DW_POS=need_dwp,
                        NEED_DALPHA=need_da,
                        BLOCK_T=WAVE96_BORN_POVM_TRITON_BLOCK_T,
                        BLOCK_V=WAVE96_BORN_POVM_TRITON_BLOCK_V,
                        num_warps=8,
                    )
                    total_loss.add_(r_loss.sum())
                    g_both = ab_slice
                else:
                    c_loss, g_both, dwp_c, da_c = _eager_born_povm_ce_chunk(
                        ab_slice, w_pos_f, yc, wc, inv_denom, alpha_acc, eager_meta
                    )
                    total_loss.add_(c_loss)
                    if need_dwp:
                        dwp_work.add_(dwp_c)
                    if need_da:
                        da_work.add_(da_c)

                if need_dx and dx_work is not None:
                    u_both = torch.mm(g_both, w_work)
                    du_a = u_both[:c_len]
                    u_r, u_i = u_both[c_len:].chunk(2, dim=-1)
                    dx_work[start:end].copy_(du_a + torch.cat((-u_i, u_r), dim=-1))
                if need_dw and dw_work is not None:
                    dw_work.addmm_(g_both.t(), x_both)

            dx_s = dx_work.to(xc_norm.dtype).view(orig_shape) if dx_work is not None else x_flat.new_empty(0)
            dw_s = dw_work.to(w_eff.dtype) if dw_work is not None else w_eff.new_empty(0)
            dwp_s = dwp_work.to(w_pos.dtype) if need_dwp else w_pos.new_empty(0)
            da_s = da_work.to(alpha_born.dtype) if need_da else alpha_born.new_empty(0)
            ctx.save_for_backward(dx_s, dw_s, dwp_s, da_s)
            ctx.needs_flags = (need_dx, need_dw, need_dwp, need_da)
            return total_loss

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:  # type: ignore[override]
        dx_s, dw_s, dwp_s, da_s = ctx.saved_tensors
        need_dx, need_dw, need_dwp, need_da = ctx.needs_flags
        use_f64 = any(
            t.dtype == torch.float64 for t, need in ((dx_s, need_dx), (dw_s, need_dw), (dwp_s, need_dwp), (da_s, need_da)) if need
        )
        g_dt = torch.float64 if use_f64 else torch.float32
        g = grad_out.to(g_dt)
        dx = (dx_s.to(g_dt) * g).to(dx_s.dtype) if need_dx else None
        dw = (dw_s.to(g_dt) * g).to(dw_s.dtype) if need_dw else None
        dwp = (dwp_s.to(g_dt) * g).to(dwp_s.dtype) if need_dwp else None
        da = (da_s.to(g_dt) * g).to(da_s.dtype) if need_da else None
        return dx, dw, dwp, da, None, None, None


_COMPILED_NORM_INPUTS_FN: Any = None


def _normalize_povm_inputs_eager(
    h_3d: Tensor,
    w_src: Tensor,
    valid_vocab_mask: Tensor,
    povm_theta: Tensor,
    alpha_raw: Tensor,
    work_dt: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Normalize ket features & vocab basis and compute quartic positive POVM weights."""
    acc_dt = torch.float64 if h_3d.dtype == torch.float64 else torch.float32
    v_mask = valid_vocab_mask.to(acc_dt)
    h_f = h_3d.to(acc_dt)
    xc_norm = (h_f * torch.rsqrt(h_f.square().sum(dim=-1, keepdim=True) + FAT_QUANTUM_NORM_EPS)).to(dtype=work_dt)
    w_f = w_src.to(acc_dt)
    w_inv = torch.rsqrt(w_f.square().sum(dim=-1, keepdim=True) + FAT_QUANTUM_NORM_EPS)
    w_eff = (w_f * w_inv * v_mask.unsqueeze(-1)).to(dtype=work_dt)
    th = povm_theta.to(acc_dt)
    th_c = torch.minimum(
        torch.maximum(th, th.new_full((), WAVE96_BORN_POVM_THETA_MIN)),
        th.new_full((), WAVE96_BORN_POVM_THETA_MAX),
    )
    base = 1.0 + 0.25 * th_c
    w_pos = (base.square().square() + WAVE96_BORN_POVM_WEIGHT_FLOOR) * v_mask
    alpha_born = 1.0 + alpha_raw.to(acc_dt).square()
    return xc_norm, w_eff, w_pos, alpha_born


class Wave96BornPOVMReadout(nn.Module):
    """`128`-aligned `50,304`-col Born-POVM readout & `0`-softmax Born decoder (`Wave 96`)."""

    def __init__(
        self,
        cfg_or_dc: Wave96BornPOVMConfig | int,
        vocab_size: int = WAVE96_PADDED_VOCAB_SIZE,
        valid_vocab_size: int = WAVE96_VALID_VOCAB_SIZE,
        weight_mode: ReadoutWeightMode = "untied",
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(cfg_or_dc, Wave96BornPOVMConfig):
            cfg = cfg_or_dc
        else:
            cfg = Wave96BornPOVMConfig(
                d_c=int(cfg_or_dc),
                vocab_size=int(vocab_size),
                valid_vocab_size=int(valid_vocab_size),
                weight_mode=weight_mode,
                bfloat16_weights=bfloat16_weights,
            )
        self.cfg = cfg
        self.complex_dim = int(cfg.d_c)
        self.real_dim = 2 * self.complex_dim
        self.vocab_size = int(cfg.vocab_size)
        self.valid_vocab_size = min(int(cfg.valid_vocab_size), self.vocab_size)
        self.boson_power = int(cfg.boson_power)
        self.chunk_tokens = int(cfg.chunk_tokens)
        self.born_floor = float(cfg.born_floor)
        self.weight_mode: ReadoutWeightMode = cfg.weight_mode
        w_dt = torch.bfloat16 if cfg.bfloat16_weights else torch.float32

        if self.weight_mode == "untied":
            w_init = torch.randn((self.vocab_size, self.real_dim), dtype=torch.float32)
            w_init = w_init * torch.rsqrt(w_init.square().sum(dim=-1, keepdim=True) + FAT_QUANTUM_NORM_EPS)
            w_init[self.valid_vocab_size :] = 0.0
            self.w_vocab: nn.Parameter | None = nn.Parameter(w_init.to(w_dt))
            self.tie_proj: PackedComplexLinear | None = None
        else:
            self.register_parameter("w_vocab", None)
            self.tie_proj = PackedComplexLinear(
                self.complex_dim, self.complex_dim, zero_init=False, bfloat16_weights=cfg.bfloat16_weights
            )
            with torch.no_grad():
                nn.init.eye_(self.tie_proj.weight_re)
                self.tie_proj.weight_im.zero_()

        self.zipf_tracker = OnlineCausalZipfTracker(
            vocab_size=self.valid_vocab_size,
            valid_vocab_size=self.valid_vocab_size,
        )
        p_zipf = self.zipf_tracker.p_zipf.float()
        p_rel = p_zipf / torch.maximum(p_zipf.mean(), p_zipf.new_full((), 1.0e-12))
        theta_init = 4.0 * (torch.minimum(torch.pow(p_rel, 0.25), p_rel.new_full((), 3.0)) - 1.0)
        theta_init = torch.minimum(
            torch.maximum(theta_init, theta_init.new_full((), WAVE96_BORN_POVM_THETA_MIN)),
            theta_init.new_full((), WAVE96_BORN_POVM_THETA_MAX),
        )
        full_theta = torch.zeros((self.vocab_size,), dtype=torch.float32)
        full_theta[: self.valid_vocab_size] = theta_init
        self.povm_theta = nn.Parameter(full_theta)
        self.alpha_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))

        v_mask = (torch.arange(self.vocab_size, dtype=torch.long) < self.valid_vocab_size).to(torch.float32)
        self.register_buffer("valid_vocab_mask", v_mask, persistent=False)
        self._eval_w_cache: Tensor | None = None

    def resolve_vocab_weight(self, read_in: Any | None, dtype: torch.dtype) -> Tensor:
        """Return `(vocab_size, 2*d_c)` vocab basis (untied or `int8`-tied)."""
        if self.w_vocab is not None:
            return self.w_vocab if self.w_vocab.dtype == dtype else self.w_vocab.to(dtype)
        if read_in is None or self.tie_proj is None:
            raise ValueError("int8_tied readout requires `read_in` and `tie_proj`.")
        basis = read_in.materialize_int8_vocab_basis(dtype=dtype)
        return self.tie_proj(basis)

    def _prepare_normalized_inputs(
        self,
        h_3d: Tensor,
        read_in: Any | None,
        use_eval_cache: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Normalize ket features & vocab basis and compute quartic positive POVM weights."""
        global _COMPILED_NORM_INPUTS_FN
        work_dt = (
            torch.bfloat16
            if (h_3d.is_cuda and (h_3d.dtype == torch.bfloat16 or torch.is_autocast_enabled()))
            else h_3d.dtype
        )
        if not (use_eval_cache and not self.training and self._eval_w_cache is not None):
            w_src = self.resolve_vocab_weight(read_in, dtype=work_dt)
            can_compile = bool(
                h_3d.is_cuda
                and h_3d.dtype != torch.float64
                and torch._C._len_torch_dispatch_stack() == 0
                and not torch.compiler.is_compiling()
            )
            if can_compile:
                if _COMPILED_NORM_INPUTS_FN is None:
                    _COMPILED_NORM_INPUTS_FN = torch.compile(_normalize_povm_inputs_eager, dynamic=False)
                return _COMPILED_NORM_INPUTS_FN(
                    h_3d, w_src, self.valid_vocab_mask, self.povm_theta, self.alpha_raw, work_dt
                )
            return _normalize_povm_inputs_eager(
                h_3d, w_src, self.valid_vocab_mask, self.povm_theta, self.alpha_raw, work_dt
            )

        h_f = h_3d.float()
        xc_norm = (h_f * torch.rsqrt(h_f.square().sum(dim=-1, keepdim=True) + FAT_QUANTUM_NORM_EPS)).to(dtype=work_dt)
        w_eff = self._eval_w_cache if self._eval_w_cache.dtype == work_dt else self._eval_w_cache.to(dtype=work_dt)
        th = self.povm_theta.float()
        th_c = torch.minimum(
            torch.maximum(th, th.new_full((), WAVE96_BORN_POVM_THETA_MIN)),
            th.new_full((), WAVE96_BORN_POVM_THETA_MAX),
        )
        base = 1.0 + 0.25 * th_c
        w_pos = (base.square().square() + WAVE96_BORN_POVM_WEIGHT_FLOOR) * self.valid_vocab_mask
        alpha_born = 1.0 + self.alpha_raw.float().square()
        return xc_norm, w_eff, w_pos, alpha_born

    @torch.no_grad()
    def prepare_eval_cache(self, read_in: Any | None = None) -> None:
        """Pre-normalize aligned vocab weights once prior to validation or decoding."""
        dt = torch.bfloat16 if self.povm_theta.is_cuda else torch.float32
        w_src = self.resolve_vocab_weight(read_in, dtype=dt)
        w_f = w_src.float()
        w_inv = torch.rsqrt(w_f.square().sum(dim=-1, keepdim=True) + FAT_QUANTUM_NORM_EPS)
        self._eval_w_cache = (w_f * w_inv * self.valid_vocab_mask.unsqueeze(-1)).to(dtype=dt).detach()

    def clear_eval_cache(self) -> None:
        self._eval_w_cache = None

    @torch.no_grad()
    def update_zipf_from_targets_(self, targets: Tensor) -> None:
        """Update zero-data-peek online causal Zipf tracker strictly post-step."""
        self.zipf_tracker.update_from_training_batch_(targets)

    def forward_ce(
        self,
        xc: Tensor,
        targets: Tensor,
        ignore_index: int = -100,
        token_weights: Tensor | None = None,
        read_in: Any | None = None,
        use_triton_ce: bool = True,
    ) -> Tensor:
        """Compute `128`-aligned Born-POVM CE loss (`0` `exp`/`tanh`/`softmax`, `<= 8` args)."""
        xc_norm, w_eff, w_pos, alpha_born = self._prepare_normalized_inputs(xc, read_in, use_eval_cache=False)
        tgt_eff = targets
        if int(ignore_index) != -100:
            tgt_eff = torch.where(targets == int(ignore_index), targets.new_full((), -100), targets)
        meta = (self.valid_vocab_size, self.boson_power, self.chunk_tokens, self.born_floor, bool(use_triton_ce))
        return Wave96BornPOVMCEFn.apply(xc_norm, w_eff, w_pos, alpha_born, tgt_eff, token_weights, meta)  # type: ignore[return-value]

    def forward_loss(
        self,
        h_3d: Tensor,
        targets: Tensor,
        read_in: Any | None = None,
        ignore_index: int = -100,
        token_weights: Tensor | None = None,
        use_triton_ce: bool = True,
    ) -> Tensor:
        """Alias for `forward_ce` matching `Wave96QuantumSpeedrunGPT` (`<= 8` args)."""
        return self.forward_ce(
            h_3d,
            targets,
            ignore_index=ignore_index,
            token_weights=token_weights,
            read_in=read_in,
            use_triton_ce=use_triton_ce,
        )

    def _chunk_intensities(
        self,
        xc_chunk: Tensor,
        w_t: Tensor,
        w_pos: Tensor,
        alpha_born: Tensor,
    ) -> Tensor:
        """Compute Born-POVM intensities `(c_len, vocab_size)` with `0` forbidden ops."""
        xr_c, xi_c = xc_chunk.chunk(2, dim=-1)
        x_both = torch.cat((xc_chunk, torch.cat((xi_c, -xr_c), dim=-1)), dim=0)
        ab = torch.mm(x_both, w_t)
        c_len = xc_chunk.size(0)
        a = ab[:c_len].float()
        b = ab[c_len:].float()
        q = alpha_born.float() * (a * a + b * b) + self.born_floor
        q_p = q * q if self.boson_power == 2 else q
        return w_pos.float().unsqueeze(0) * q_p

    @torch.no_grad()
    def compute_valid_probs(
        self,
        h_3d: Tensor,
        read_in: Any | None = None,
        temperature: float = 1.0,
    ) -> Tensor:
        """Return `(..., vocab_size)` normalized Born-POVM probs (`[..., valid_vocab:] == 0.0`)."""
        orig_shape = h_3d.shape[:-1]
        xc_norm, w_eff, w_pos, alpha_born = self._prepare_normalized_inputs(h_3d, read_in, use_eval_cache=True)
        x_flat = xc_norm.reshape(-1, self.real_dim)
        n_tok = x_flat.size(0)
        c_sz = max(1, min(self.chunk_tokens, n_tok))
        w_t = w_eff.t()
        uniform_valid = self.valid_vocab_mask.float().unsqueeze(0) / float(max(1, self.valid_vocab_size))
        chunks: list[Tensor] = []
        for s0 in range(0, n_tok, c_sz):
            s1 = min(n_tok, s0 + c_sz)
            intens = self._chunk_intensities(x_flat[s0:s1], w_t, w_pos, alpha_born)
            if float(temperature) > 0.0 and abs(float(temperature) - 1.0) > 1.0e-6:
                intens = torch.pow(torch.maximum(intens, intens.new_full((), self.born_floor)), 1.0 / float(temperature))
            intens = intens * self.valid_vocab_mask.float().unsqueeze(0)
            raw_sum = intens.sum(dim=-1, keepdim=True)
            has_mass = raw_sum > 0.0
            safe_denom = torch.where(has_mass, raw_sum, raw_sum.new_ones(()))
            probs_c = torch.where(has_mass, intens / safe_denom, uniform_valid)
            chunks.append(probs_c)
        probs = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
        return probs.view(*orig_shape, self.vocab_size)

    @torch.no_grad()
    def per_token_nll_detached(
        self,
        h_3d: Tensor,
        targets: Tensor,
        read_in: Any | None = None,
        ignore_index: int = -100,
    ) -> Tensor:
        """Return detached `(B, T)` `float32` Born-POVM NLL (`0.0` at ignored/invalid targets)."""
        bsz, seq_t = targets.shape
        xc_norm, w_eff, w_pos, alpha_born = self._prepare_normalized_inputs(h_3d, read_in, use_eval_cache=True)
        x_flat = xc_norm.reshape(-1, self.real_dim)
        y_flat = targets.reshape(-1).long()
        n_tok = x_flat.size(0)
        c_sz = max(1, min(self.chunk_tokens, n_tok))
        w_t = w_eff.t()
        out_nll = torch.zeros((n_tok,), device=h_3d.device, dtype=torch.float32)

        for s0 in range(0, n_tok, c_sz):
            s1 = min(n_tok, s0 + c_sz)
            intens = self._chunk_intensities(x_flat[s0:s1], w_t, w_pos, alpha_born)
            z_t = intens.sum(dim=-1, keepdim=True) + self.born_floor
            yc = y_flat[s0:s1]
            valid = (yc != int(ignore_index)) & (yc >= 0) & (yc < self.valid_vocab_size)
            yc_safe = torch.where(valid, yc, yc.new_zeros(()))
            i_y = intens.gather(1, yc_safe.unsqueeze(1)) + self.born_floor
            nll_c = (torch.log(z_t) - torch.log(i_y)).squeeze(1)
            out_nll[s0:s1] = torch.where(valid, nll_c, nll_c.new_zeros(()))
        return out_nll.view(bsz, seq_t)

    @torch.no_grad()
    def eval_chunked_logits_loss_top1(
        self,
        h_read: Tensor,
        targets: Tensor,
        eval_chunk_size: int = WAVE96_BORN_POVM_CHUNK_TOKENS,
        read_in: Any | None = None,
    ) -> tuple[float, float, int]:
        """Evaluate exact `(nll_sum, top1_hits, valid_count)` with `0` `.item()` calls."""
        xc_norm, w_eff, w_pos, alpha_born = self._prepare_normalized_inputs(h_read, read_in, use_eval_cache=True)
        x_flat = xc_norm.reshape(-1, self.real_dim)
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
            intens = self._chunk_intensities(x_flat[s0:s1], w_t, w_pos, alpha_born)
            z_t = intens.sum(dim=-1, keepdim=True) + self.born_floor
            yc_safe = torch.where(valid, yc, yc.new_zeros(()))
            i_y = intens.gather(1, yc_safe.unsqueeze(1)) + self.born_floor
            nll_c = torch.where(valid, (torch.log(z_t) - torch.log(i_y)).squeeze(1), z_t.new_zeros(()).squeeze(-1))
            preds = intens[:, : self.valid_vocab_size].argmax(dim=-1)
            hits_c = ((preds == yc_safe) & valid).sum()
            tot_nll += float(nll_c.sum())
            tot_ok += float(hits_c)
            tot_cnt += cnt_c
        return tot_nll, tot_ok, tot_cnt


__all__ = [
    "WAVE96_BORN_POVM_CHUNK_TOKENS",
    "WAVE96_BORN_POVM_FLOOR",
    "WAVE96_BORN_POVM_POWER",
    "WAVE96_BORN_POVM_THETA_MAX",
    "WAVE96_BORN_POVM_THETA_MIN",
    "WAVE96_BORN_POVM_WEIGHT_FLOOR",
    "WAVE96_PADDED_VOCAB_SIZE",
    "WAVE96_VALID_VOCAB_SIZE",
    "Wave96BornPOVMCEFn",
    "Wave96BornPOVMConfig",
    "Wave96BornPOVMReadout",
]
