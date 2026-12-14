"""Zero-Graph-Break CUDA Triton Kernels for Option 2.6 Asymmetric Multi-Beam Highway.

When to Use This Building Block:
- Use `op26_gdn2_chunk64` for Option A Asymmetric Gated DeltaNet-2 (`d_k = d_v = 64`,
  chunk-64 WY + UT-transform parallel scan, scalar per-head decay `lam` with zero `1e-4`
  `Gamma_i` floor, zero `Gamma_i / Gamma_j` division, zero `tl.exp`/`tl.exp2`, zero `sqrt`,
  channel-wise erase `e_t = b_t * k_t` and write `z_t = w_t * v_t`, `BV=32` column tiling
  for SM86 occupancy, and BF16 Tensor-Core `tl.dot(..., input_precision="ieee")`).
- Use `op26_causal_conv4_btd` for transpose-free causal 4-tap QKV shift directly from
  `(2, B, T, 3*D)` into `(q_ri, k_ri, v_ri)` of shape `(2, B, H, T, d_h)` with `<BOS>`
  `doc_ids` masking (`0` `nn.Conv1d`, `0` `(B, D, T)` transposes).

Why It Was Built & Mathematical Provenance (Option 2.6 / `PROJECT_OPT26.md` Adjustments #5 & #6):
- Both kernels expose `torch.library.custom_op` + `register_fake` + `register_autograd` (`<= 8` args)
  for `0` Dynamo graph breaks (`TORCH_LOGS="graph_breaks"`) and automatically dispatch via
  `_is_dispatch_active()` to `exp`/`softmax`/`relu`/`clamp_min`/`complex64`-free pure-PyTorch
  reference paths when `StrictQuantumDispatchMode` or `FlopCounterMode` is active.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with PROJECT_OPT26.md Adjustments #5 and #6
# ==============================================================================
OP26_GDN_CHUNK_SIZE: int = 64
OP26_GDN_BLOCK_SUB: int = 16
OP26_GDN_DEFAULT_BV: int = 32
OP26_HEAD_DIM: int = 64
OP26_CONV4_TAPS: int = 4
OP26_CONV4_BLOCK_T: int = 64


@dataclass(frozen=True)
class Op26GDN2Config:
    """Configuration for `op26_gdn2_chunk64` (`<= 8` fields, Rule 2)."""

    chunk_size: int = OP26_GDN_CHUNK_SIZE
    use_triton: bool = True


@dataclass(frozen=True)
class Op26CausalConv4Config:
    """Configuration for `op26_causal_conv4_btd` (`<= 8` fields, Rule 2)."""

    head_dim: int = OP26_HEAD_DIM
    use_triton: bool = True


def _is_dispatch_active() -> bool:
    return (not torch.compiler.is_compiling()) and (torch._C._len_torch_dispatch_stack() > 0)


def _resolve_op26_autocast_dtype(ref: Tensor) -> torch.dtype:
    """Resolve CUDA autocast dtype at Python/Dynamo trace time, else preserve `ref.dtype`."""
    if ref.is_cuda and ref.dtype != torch.float64 and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return ref.dtype


def _unpack_ri_5d(t: Tensor) -> tuple[Tensor, bool]:
    """Normalize `(B, H, T, 2*d_h)` or `(2, B, H, T, d_h)` into `(2, B, H, T, d_h)`."""
    if t.ndim == 5 and t.size(0) == 2:
        return t, False
    if t.ndim == 4:
        b_sz, h_num, seq_t, two_d = t.shape
        d_h = two_d // 2
        return torch.stack((t[..., :d_h], t[..., d_h:]), dim=0).reshape(2, b_sz, h_num, seq_t, d_h), True
    raise ValueError(f"Expected shape (2, B, H, T, d_h) or (B, H, T, 2*d_h), got {tuple(t.shape)}")


def _repack_ri_output(out_5d: Tensor, was_4d: bool) -> Tensor:
    """Restore `(B, H, T, 2*d_h)` layout when input was packed 4D, else `(2, B, H, T, d_h)`."""
    return torch.cat((out_5d[0], out_5d[1]), dim=-1) if was_4d else out_5d


def _gdn_to_chunks(t: Tensor, c_sz: int) -> Tensor:
    _, b_sz, h_num, seq_t, d_h = t.shape
    return t.reshape(2, b_sz * h_num * (seq_t // c_sz), c_sz, d_h).contiguous()


if HAS_TRITON:

    @triton.jit
    def _cplx_dot_ab(ar, ai, br, bi):
        cr = tl.dot(ar, br, input_precision="ieee") - tl.dot(ai, bi, input_precision="ieee")
        ci = tl.dot(ar, bi, input_precision="ieee") + tl.dot(ai, br, input_precision="ieee")
        return cr, ci

    @triton.jit
    def _cplx_dot_ahb(ar, ai, br, bi):
        atr, ati = tl.trans(ar), tl.trans(ai)
        cr = tl.dot(atr, br, input_precision="ieee") + tl.dot(ati, bi, input_precision="ieee")
        ci = tl.dot(atr, bi, input_precision="ieee") - tl.dot(ati, br, input_precision="ieee")
        return cr, ci

    @triton.jit
    def _cplx_dot_abh(ar, ai, br, bi):
        btr, bti = tl.trans(br), tl.trans(bi)
        cr = tl.dot(ar, btr, input_precision="ieee") + tl.dot(ai, bti, input_precision="ieee")
        ci = tl.dot(ai, btr, input_precision="ieee") - tl.dot(ar, bti, input_precision="ieee")
        return cr, ci

    @triton.jit
    def _cplx_dot_asbt(ar, ai, br, bi):
        btr, bti = tl.trans(br), tl.trans(bi)
        cr = tl.dot(ar, btr, input_precision="ieee") + tl.dot(ai, bti, input_precision="ieee")
        ci = tl.dot(ar, bti, input_precision="ieee") - tl.dot(ai, btr, input_precision="ieee")
        return cr, ci

    @triton.jit
    def _mul_combine(a, b):
        return a * b

    @triton.jit
    def _op26_gdn_chunk_decay(lam):
        offs = tl.arange(0, 64)
        delta = tl.associative_scan(lam, axis=0, combine_fn=_mul_combine)
        alpha = tl.sum(tl.where(offs == 63, delta, 0.0), axis=0)
        step_mat = tl.where(offs[:, None] > offs[None, :], lam[:, None], 1.0)
        gamma_full = tl.associative_scan(step_mat, axis=0, combine_fn=_mul_combine)
        gamma_mat = tl.where(offs[:, None] >= offs[None, :], gamma_full, 0.0)
        zeta = tl.sum(tl.where(offs[:, None] == 63, gamma_mat, 0.0), axis=0)
        return delta, zeta, alpha, gamma_mat

    @triton.jit
    def _load_16x16(ptr, base, bi, bj):
        r, c = bi * 16 + tl.arange(0, 16), bj * 16 + tl.arange(0, 16)
        return tl.load(ptr + base + r[:, None] * 64 + c[None, :]).to(tl.float32)

    @triton.jit
    def _store_16x16(ptr, base, bi, bj, val):
        r, c = bi * 16 + tl.arange(0, 16), bj * 16 + tl.arange(0, 16)
        tl.store(ptr + base + r[:, None] * 64 + c[None, :], val.to(ptr.dtype.element_ty))

    @triton.jit
    def _op26_gdn_build_l_kernel(k_re_ptr, k_im_ptr, e_re_ptr, e_im_ptr, lam_ptr, l_re_ptr, l_im_ptr):
        pid = tl.program_id(0)
        offs = tl.arange(0, 64)
        mat_ptrs, vec_ptrs = pid * 4096 + offs[:, None] * 64 + offs[None, :], pid * 64 + offs
        kr, ki = tl.load(k_re_ptr + mat_ptrs), tl.load(k_im_ptr + mat_ptrs)
        er, ei = tl.load(e_re_ptr + mat_ptrs), tl.load(e_im_ptr + mat_ptrs)
        lam = tl.load(lam_ptr + vec_ptrs).to(tl.float32)
        _, _, _, gamma_mat = _op26_gdn_chunk_decay(lam)
        ek_re, ek_im = _cplx_dot_asbt(er, ei, kr, ki)
        scale_l = tl.where(offs[:, None] > offs[None, :], gamma_mat, 0.0)
        tl.store(l_re_ptr + mat_ptrs, ek_re * scale_l)
        tl.store(l_im_ptr + mat_ptrs, ek_im * scale_l)

    @triton.jit
    def _op26_gdn_solve_diag16_kernel(l_re_ptr, l_im_ptr, twy_re_ptr, twy_im_ptr):
        pid = tl.program_id(0)
        chunk_id, blk = pid // 4, pid % 4
        r_idx = tl.arange(0, 16)
        rc = blk * 16 + r_idx
        ptrs = chunk_id * 4096 + rc[:, None] * 64 + rc[None, :]
        l_r, l_i = tl.load(l_re_ptr + ptrs).to(tl.float32), tl.load(l_im_ptr + ptrs).to(tl.float32)
        t_r = tl.where(r_idx[:, None] == r_idx[None, :], 1.0, 0.0)
        t_i = tl.zeros((16, 16), dtype=tl.float32)
        for row in range(1, 16):
            mask_row = (r_idx == row)[:, None]
            lr_vec = tl.sum(tl.where(mask_row, l_r, 0.0), axis=0)
            li_vec = tl.sum(tl.where(mask_row, l_i, 0.0), axis=0)
            mask_lt = (r_idx < row)[:, None]
            ur = -tl.sum(tl.where(mask_lt, lr_vec[:, None] * t_r - li_vec[:, None] * t_i, 0.0), axis=0)
            ui = -tl.sum(tl.where(mask_lt, lr_vec[:, None] * t_i + li_vec[:, None] * t_r, 0.0), axis=0)
            t_r = tl.where(mask_row, ur[None, :] + (r_idx[None, :] == row), t_r)
            t_i = tl.where(mask_row, ui[None, :], t_i)
        tl.store(twy_re_ptr + ptrs, t_r)
        tl.store(twy_im_ptr + ptrs, t_i)

    @triton.jit
    def _op26_gdn_merge_tril_kernel(l_re_ptr, l_im_ptr, twy_re_ptr, twy_im_ptr):
        base = tl.program_id(0) * 4096
        t00_r, t00_i = _load_16x16(twy_re_ptr, base, 0, 0), _load_16x16(twy_im_ptr, base, 0, 0)
        t11_r, t11_i = _load_16x16(twy_re_ptr, base, 1, 1), _load_16x16(twy_im_ptr, base, 1, 1)
        t22_r, t22_i = _load_16x16(twy_re_ptr, base, 2, 2), _load_16x16(twy_im_ptr, base, 2, 2)
        t33_r, t33_i = _load_16x16(twy_re_ptr, base, 3, 3), _load_16x16(twy_im_ptr, base, 3, 3)

        l10_r, l10_i = _load_16x16(l_re_ptr, base, 1, 0), _load_16x16(l_im_ptr, base, 1, 0)
        l20_r, l20_i = _load_16x16(l_re_ptr, base, 2, 0), _load_16x16(l_im_ptr, base, 2, 0)
        l21_r, l21_i = _load_16x16(l_re_ptr, base, 2, 1), _load_16x16(l_im_ptr, base, 2, 1)
        l30_r, l30_i = _load_16x16(l_re_ptr, base, 3, 0), _load_16x16(l_im_ptr, base, 3, 0)
        l31_r, l31_i = _load_16x16(l_re_ptr, base, 3, 1), _load_16x16(l_im_ptr, base, 3, 1)
        l32_r, l32_i = _load_16x16(l_re_ptr, base, 3, 2), _load_16x16(l_im_ptr, base, 3, 2)

        s10_r, s10_i = _cplx_dot_ab(l10_r, l10_i, t00_r, t00_i)
        t10_r, t10_i = _cplx_dot_ab(-t11_r, -t11_i, s10_r, s10_i)
        s21_r, s21_i = _cplx_dot_ab(l21_r, l21_i, t11_r, t11_i)
        t21_r, t21_i = _cplx_dot_ab(-t22_r, -t22_i, s21_r, s21_i)
        s32_r, s32_i = _cplx_dot_ab(l32_r, l32_i, t22_r, t22_i)
        t32_r, t32_i = _cplx_dot_ab(-t33_r, -t33_i, s32_r, s32_i)

        p20a_r, p20a_i = _cplx_dot_ab(l20_r, l20_i, t00_r, t00_i)
        p20b_r, p20b_i = _cplx_dot_ab(l21_r, l21_i, t10_r, t10_i)
        t20_r, t20_i = _cplx_dot_ab(-t22_r, -t22_i, p20a_r + p20b_r, p20a_i + p20b_i)

        p31a_r, p31a_i = _cplx_dot_ab(l31_r, l31_i, t11_r, t11_i)
        p31b_r, p31b_i = _cplx_dot_ab(l32_r, l32_i, t21_r, t21_i)
        t31_r, t31_i = _cplx_dot_ab(-t33_r, -t33_i, p31a_r + p31b_r, p31a_i + p31b_i)

        p30a_r, p30a_i = _cplx_dot_ab(l30_r, l30_i, t00_r, t00_i)
        p30b_r, p30b_i = _cplx_dot_ab(l31_r, l31_i, t10_r, t10_i)
        p30c_r, p30c_i = _cplx_dot_ab(l32_r, l32_i, t20_r, t20_i)
        t30_r, t30_i = _cplx_dot_ab(-t33_r, -t33_i, p30a_r + p30b_r + p30c_r, p30a_i + p30b_i + p30c_i)

        _store_16x16(twy_re_ptr, base, 1, 0, t10_r)
        _store_16x16(twy_im_ptr, base, 1, 0, t10_i)
        _store_16x16(twy_re_ptr, base, 2, 0, t20_r)
        _store_16x16(twy_im_ptr, base, 2, 0, t20_i)
        _store_16x16(twy_re_ptr, base, 2, 1, t21_r)
        _store_16x16(twy_im_ptr, base, 2, 1, t21_i)
        _store_16x16(twy_re_ptr, base, 3, 0, t30_r)
        _store_16x16(twy_im_ptr, base, 3, 0, t30_i)
        _store_16x16(twy_re_ptr, base, 3, 1, t31_r)
        _store_16x16(twy_im_ptr, base, 3, 1, t31_i)
        _store_16x16(twy_re_ptr, base, 3, 2, t32_r)
        _store_16x16(twy_im_ptr, base, 3, 2, t32_i)

    @triton.jit
    def _op26_gdn_fwd_uw_kernel(
        e_re_ptr, e_im_ptr, z_re_ptr, z_im_ptr, lam_ptr,
        twy_re_ptr, twy_im_ptr, u_re_ptr, u_im_ptr, w_re_ptr, w_im_ptr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, 64)
        mat_ptrs, vec_ptrs = pid * 4096 + offs[:, None] * 64 + offs[None, :], pid * 64 + offs
        er, ei = tl.load(e_re_ptr + mat_ptrs), tl.load(e_im_ptr + mat_ptrs)
        zr, zi = tl.load(z_re_ptr + mat_ptrs), tl.load(z_im_ptr + mat_ptrs)
        dt = er.dtype
        twy_r, twy_i = tl.load(twy_re_ptr + mat_ptrs).to(dt), tl.load(twy_im_ptr + mat_ptrs).to(dt)
        lam = tl.load(lam_ptr + vec_ptrs).to(tl.float32)
        delta, _, _, _ = _op26_gdn_chunk_decay(lam)

        ed_r, ed_i = (er.to(tl.float32) * delta[:, None]).to(dt), (-ei.to(tl.float32) * delta[:, None]).to(dt)
        ur, ui = _cplx_dot_ab(twy_r, twy_i, zr, zi)
        wr, wi = _cplx_dot_ab(twy_r, twy_i, ed_r, ed_i)
        tl.store(u_re_ptr + mat_ptrs, ur.to(u_re_ptr.dtype.element_ty))
        tl.store(u_im_ptr + mat_ptrs, ui.to(u_im_ptr.dtype.element_ty))
        tl.store(w_re_ptr + mat_ptrs, wr.to(w_re_ptr.dtype.element_ty))
        tl.store(w_im_ptr + mat_ptrs, wi.to(w_im_ptr.dtype.element_ty))

    @triton.jit
    def _op26_gdn_fwd_h_kernel(
        k_re_ptr, k_im_ptr, lam_ptr, u_re_ptr, u_im_ptr, w_re_ptr, w_im_ptr,
        h_re_ptr, h_im_ptr, ut_re_ptr, ut_im_ptr, n_chunks: int, BV: tl.constexpr,
    ):
        bh, bv_id = tl.program_id(0), tl.program_id(1)
        offs_r = tl.arange(0, 64)
        offs_v = bv_id * BV + tl.arange(0, BV)
        s_re, s_im = tl.zeros((64, BV), dtype=tl.float32), tl.zeros((64, BV), dtype=tl.float32)
        dt = k_re_ptr.dtype.element_ty
        out_dt = h_re_ptr.dtype.element_ty
        for c in range(n_chunks):
            cid = bh * n_chunks + c
            mat_ptrs = cid * 4096 + offs_r[:, None] * 64 + offs_r[None, :]
            tile_ptrs = cid * 4096 + offs_r[:, None] * 64 + offs_v[None, :]
            vec_ptrs = cid * 64 + offs_r
            tl.store(h_re_ptr + tile_ptrs, s_re.to(out_dt))
            tl.store(h_im_ptr + tile_ptrs, s_im.to(out_dt))
            ws_r, ws_i = _cplx_dot_ab(tl.load(w_re_ptr + mat_ptrs), tl.load(w_im_ptr + mat_ptrs), s_re.to(dt), s_im.to(dt))
            ut_r = tl.load(u_re_ptr + tile_ptrs).to(tl.float32) - ws_r
            ut_i = tl.load(u_im_ptr + tile_ptrs).to(tl.float32) - ws_i
            tl.store(ut_re_ptr + tile_ptrs, ut_r.to(out_dt))
            tl.store(ut_im_ptr + tile_ptrs, ut_i.to(out_dt))
            _, zeta, alpha, _ = _op26_gdn_chunk_decay(tl.load(lam_ptr + vec_ptrs).to(tl.float32))
            krt = tl.trans((tl.load(k_re_ptr + mat_ptrs).to(tl.float32) * zeta[:, None]).to(dt))
            kit = tl.trans((tl.load(k_im_ptr + mat_ptrs).to(tl.float32) * zeta[:, None]).to(dt))
            ku_r, ku_i = _cplx_dot_ab(krt, kit, ut_r.to(dt), ut_i.to(dt))
            s_re, s_im = alpha * s_re + ku_r, alpha * s_im + ku_i

    @triton.jit
    def _op26_gdn_fwd_o_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, lam_ptr,
        h_re_ptr, h_im_ptr, ut_re_ptr, ut_im_ptr, o_re_ptr, o_im_ptr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, 64)
        mat_ptrs, vec_ptrs = pid * 4096 + offs[:, None] * 64 + offs[None, :], pid * 64 + offs
        qr, qi = tl.load(q_re_ptr + mat_ptrs), tl.load(q_im_ptr + mat_ptrs)
        kr, ki = tl.load(k_re_ptr + mat_ptrs), tl.load(k_im_ptr + mat_ptrs)
        hr, hi = tl.load(h_re_ptr + mat_ptrs), tl.load(h_im_ptr + mat_ptrs)
        utr, uti = tl.load(ut_re_ptr + mat_ptrs), tl.load(ut_im_ptr + mat_ptrs)
        dt = qr.dtype
        delta, _, _, gamma_mat = _op26_gdn_chunk_decay(tl.load(lam_ptr + vec_ptrs).to(tl.float32))
        qk_re, qk_im = _cplx_dot_asbt(qr, qi, kr, ki)
        qd_r, qd_i = (qr.to(tl.float32) * delta[:, None]).to(dt), (-qi.to(tl.float32) * delta[:, None]).to(dt)
        os_r, os_i = _cplx_dot_ab(qd_r, qd_i, hr, hi)
        oa_r, oa_i = _cplx_dot_ab((qk_re * gamma_mat).to(dt), (qk_im * gamma_mat).to(dt), utr, uti)
        tl.store(o_re_ptr + mat_ptrs, (os_r + oa_r).to(o_re_ptr.dtype.element_ty))
        tl.store(o_im_ptr + mat_ptrs, (os_i + oa_i).to(o_im_ptr.dtype.element_ty))

    @triton.jit
    def _op26_gdn_bwd_a_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, lam_ptr, ut_re_ptr, ut_im_ptr,
        do_re_ptr, do_im_ptr, dut_a_re_ptr, dut_a_im_ptr,
        dq_a_re_ptr, dq_a_im_ptr, dk_a_re_ptr, dk_a_im_ptr, dgam_a_ptr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, 64)
        mat_ptrs, vec_ptrs = pid * 4096 + offs[:, None] * 64 + offs[None, :], pid * 64 + offs
        qr, qi = tl.load(q_re_ptr + mat_ptrs), tl.load(q_im_ptr + mat_ptrs)
        kr, ki = tl.load(k_re_ptr + mat_ptrs), tl.load(k_im_ptr + mat_ptrs)
        utr, uti = tl.load(ut_re_ptr + mat_ptrs), tl.load(ut_im_ptr + mat_ptrs)
        dor, doi = tl.load(do_re_ptr + mat_ptrs), tl.load(do_im_ptr + mat_ptrs)
        dt = qr.dtype
        _, _, _, gamma_mat = _op26_gdn_chunk_decay(tl.load(lam_ptr + vec_ptrs).to(tl.float32))
        qk_re, qk_im = _cplx_dot_asbt(qr, qi, kr, ki)
        dut_r, dut_i = _cplx_dot_ahb((qk_re * gamma_mat).to(dt), (qk_im * gamma_mat).to(dt), dor, doi)
        tl.store(dut_a_re_ptr + mat_ptrs, dut_r.to(dut_a_re_ptr.dtype.element_ty))
        tl.store(dut_a_im_ptr + mat_ptrs, dut_i.to(dut_a_im_ptr.dtype.element_ty))

        mask_ge = offs[:, None] >= offs[None, :]
        da_r_raw, da_i_raw = _cplx_dot_abh(dor, doi, utr, uti)
        da_r, da_i = tl.where(mask_ge, da_r_raw, 0.0), tl.where(mask_ge, da_i_raw, 0.0)
        tl.store(dgam_a_ptr + mat_ptrs, da_r * qk_re + da_i * qk_im)
        m_r, m_i = (da_r * gamma_mat).to(dt), (da_i * gamma_mat).to(dt)
        dq_r, dq_i = _cplx_dot_ab(m_r, -m_i, kr, ki)
        dk_r, dk_i = _cplx_dot_ab(tl.trans(m_r), tl.trans(m_i), qr, qi)
        tl.store(dq_a_re_ptr + mat_ptrs, dq_r.to(dq_a_re_ptr.dtype.element_ty))
        tl.store(dq_a_im_ptr + mat_ptrs, dq_i.to(dq_a_im_ptr.dtype.element_ty))
        tl.store(dk_a_re_ptr + mat_ptrs, dk_r.to(dk_a_re_ptr.dtype.element_ty))
        tl.store(dk_a_im_ptr + mat_ptrs, dk_i.to(dk_a_im_ptr.dtype.element_ty))

    @triton.jit
    def _op26_gdn_bwd_dh_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, lam_ptr, w_re_ptr, w_im_ptr,
        h_re_ptr, h_im_ptr, do_re_ptr, do_im_ptr, dut_a_re_ptr, dut_a_im_ptr,
        dh_next_re_ptr, dh_next_im_ptr, dut_re_ptr, dut_im_ptr, dalpha_part_ptr,
        n_chunks: int, n_tot: int, BV: tl.constexpr,
    ):
        bh, bv_id = tl.program_id(0), tl.program_id(1)
        offs_r = tl.arange(0, 64)
        offs_v = bv_id * BV + tl.arange(0, BV)
        ds_r, ds_i = tl.zeros((64, BV), dtype=tl.float32), tl.zeros((64, BV), dtype=tl.float32)
        dt = q_re_ptr.dtype.element_ty
        out_dt = dh_next_re_ptr.dtype.element_ty
        for step in range(n_chunks):
            c = n_chunks - 1 - step
            cid = bh * n_chunks + c
            mat_ptrs = cid * 4096 + offs_r[:, None] * 64 + offs_r[None, :]
            tile_ptrs = cid * 4096 + offs_r[:, None] * 64 + offs_v[None, :]
            vec_ptrs = cid * 64 + offs_r
            tl.store(dh_next_re_ptr + tile_ptrs, ds_r.to(out_dt))
            tl.store(dh_next_im_ptr + tile_ptrs, ds_i.to(out_dt))
            hr = tl.load(h_re_ptr + tile_ptrs).to(tl.float32)
            hi = tl.load(h_im_ptr + tile_ptrs).to(tl.float32)
            tl.store(dalpha_part_ptr + bv_id * n_tot + cid, tl.sum(ds_r * hr + ds_i * hi))

            delta, zeta, alpha, _ = _op26_gdn_chunk_decay(tl.load(lam_ptr + vec_ptrs).to(tl.float32))
            kr_z = (tl.load(k_re_ptr + mat_ptrs).to(tl.float32) * zeta[:, None]).to(dt)
            ki_z = (-tl.load(k_im_ptr + mat_ptrs).to(tl.float32) * zeta[:, None]).to(dt)
            kds_r, kds_i = _cplx_dot_ab(kr_z, ki_z, ds_r.to(dt), ds_i.to(dt))
            dut_r = tl.load(dut_a_re_ptr + tile_ptrs).to(tl.float32) + kds_r
            dut_i = tl.load(dut_a_im_ptr + tile_ptrs).to(tl.float32) + kds_i
            tl.store(dut_re_ptr + tile_ptrs, dut_r.to(out_dt))
            tl.store(dut_im_ptr + tile_ptrs, dut_i.to(out_dt))

            qr_d = (tl.load(q_re_ptr + mat_ptrs).to(tl.float32) * delta[:, None]).to(dt)
            qi_d = (tl.load(q_im_ptr + mat_ptrs).to(tl.float32) * delta[:, None]).to(dt)
            dor, doi = tl.load(do_re_ptr + tile_ptrs), tl.load(do_im_ptr + tile_ptrs)
            ds_q_r = tl.dot(tl.trans(qr_d), dor, input_precision="ieee") - tl.dot(tl.trans(qi_d), doi, input_precision="ieee")
            ds_q_i = tl.dot(tl.trans(qr_d), doi, input_precision="ieee") + tl.dot(tl.trans(qi_d), dor, input_precision="ieee")
            ds_w_r, ds_w_i = _cplx_dot_ahb(tl.load(w_re_ptr + mat_ptrs), tl.load(w_im_ptr + mat_ptrs), dut_r.to(dt), dut_i.to(dt))
            ds_r, ds_i = alpha * ds_r + ds_q_r - ds_w_r, alpha * ds_i + ds_q_i - ds_w_i

    @triton.jit
    def _op26_gdn_bwd_wy_kernel(
        k_re_ptr, k_im_ptr, e_re_ptr, e_im_ptr, lam_ptr,
        twy_re_ptr, twy_im_ptr, u_re_ptr, u_im_ptr, w_re_ptr, w_im_ptr,
        h_re_ptr, h_im_ptr, dut_re_ptr, dut_im_ptr,
        dz_re_ptr, dz_im_ptr, de_re_ptr, de_im_ptr,
        dk_wy_re_ptr, dk_wy_im_ptr, dgam_wy_ptr, d_delta_wy_ptr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, 64)
        mat_ptrs, vec_ptrs = pid * 4096 + offs[:, None] * 64 + offs[None, :], pid * 64 + offs
        kr, ki = tl.load(k_re_ptr + mat_ptrs), tl.load(k_im_ptr + mat_ptrs)
        er, ei = tl.load(e_re_ptr + mat_ptrs), tl.load(e_im_ptr + mat_ptrs)
        dt = kr.dtype
        twy_r, twy_i = tl.load(twy_re_ptr + mat_ptrs).to(dt), tl.load(twy_im_ptr + mat_ptrs).to(dt)
        dut_r, dut_i = tl.load(dut_re_ptr + mat_ptrs), tl.load(dut_im_ptr + mat_ptrs)
        hr, hi = tl.load(h_re_ptr + mat_ptrs), tl.load(h_im_ptr + mat_ptrs)

        dw_r_f, dw_i_f = _cplx_dot_abh(dut_r, dut_i, hr, hi)
        dw_r, dw_i = (-dw_r_f).to(dt), (-dw_i_f).to(dt)
        dz_r, dz_i = _cplx_dot_ahb(twy_r, twy_i, dut_r, dut_i)
        ded_r, ded_i = _cplx_dot_ahb(twy_r, twy_i, dw_r, dw_i)
        tl.store(dz_re_ptr + mat_ptrs, dz_r.to(dz_re_ptr.dtype.element_ty))
        tl.store(dz_im_ptr + mat_ptrs, dz_i.to(dz_im_ptr.dtype.element_ty))

        lam = tl.load(lam_ptr + vec_ptrs).to(tl.float32)
        delta, _, _, gamma_mat = _op26_gdn_chunk_decay(lam)

        de_d_r, de_d_i = ded_r, -ded_i
        tl.store(d_delta_wy_ptr + vec_ptrs, tl.sum(de_d_r * er.to(tl.float32) + de_d_i * ei.to(tl.float32), axis=1))

        ur, ui = tl.load(u_re_ptr + mat_ptrs), tl.load(u_im_ptr + mat_ptrs)
        wr, wi = tl.load(w_re_ptr + mat_ptrs), tl.load(w_im_ptr + mat_ptrs)
        dl1_r, dl1_i = _cplx_dot_abh(dz_r.to(dt), dz_i.to(dt), ur, ui)
        dl2_r, dl2_i = _cplx_dot_abh(ded_r.to(dt), ded_i.to(dt), wr, wi)
        mask_lt = offs[:, None] > offs[None, :]
        dl_r, dl_i = tl.where(mask_lt, -(dl1_r + dl2_r), 0.0), tl.where(mask_lt, -(dl1_i + dl2_i), 0.0)

        ek_re, ek_im = _cplx_dot_asbt(er, ei, kr, ki)
        tl.store(dgam_wy_ptr + mat_ptrs, dl_r * ek_re + dl_i * ek_im)

        p_r, p_i = (dl_r * gamma_mat).to(dt), (dl_i * gamma_mat).to(dt)
        de_l_r, de_l_i = _cplx_dot_ab(p_r, -p_i, kr, ki)
        dk_l_r, dk_l_i = _cplx_dot_ab(tl.trans(p_r), tl.trans(p_i), er, ei)
        tl.store(de_re_ptr + mat_ptrs, (de_d_r * delta[:, None] + de_l_r).to(de_re_ptr.dtype.element_ty))
        tl.store(de_im_ptr + mat_ptrs, (de_d_i * delta[:, None] + de_l_i).to(de_im_ptr.dtype.element_ty))
        tl.store(dk_wy_re_ptr + mat_ptrs, dk_l_r.to(dk_wy_re_ptr.dtype.element_ty))
        tl.store(dk_wy_im_ptr + mat_ptrs, dk_l_i.to(dk_wy_im_ptr.dtype.element_ty))

    @triton.jit
    def _op26_gdn_bwd_final_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, lam_ptr, ut_re_ptr, ut_im_ptr,
        h_re_ptr, h_im_ptr, do_re_ptr, do_im_ptr, dh_next_re_ptr, dh_next_im_ptr,
        dq_a_re_ptr, dq_a_im_ptr, dk_a_re_ptr, dk_a_im_ptr,
        dk_wy_re_ptr, dk_wy_im_ptr, dgam_a_ptr, dgam_wy_ptr,
        d_delta_wy_ptr, dalpha_ptr,
        dq_out_re_ptr, dq_out_im_ptr, dk_out_re_ptr, dk_out_im_ptr, d_lam_ptr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, 64)
        mat_ptrs, vec_ptrs = pid * 4096 + offs[:, None] * 64 + offs[None, :], pid * 64 + offs
        qr, qi = tl.load(q_re_ptr + mat_ptrs), tl.load(q_im_ptr + mat_ptrs)
        kr, ki = tl.load(k_re_ptr + mat_ptrs), tl.load(k_im_ptr + mat_ptrs)
        hr, hi = tl.load(h_re_ptr + mat_ptrs), tl.load(h_im_ptr + mat_ptrs)
        dor, doi = tl.load(do_re_ptr + mat_ptrs), tl.load(do_im_ptr + mat_ptrs)
        dhnr, dhni = tl.load(dh_next_re_ptr + mat_ptrs), tl.load(dh_next_im_ptr + mat_ptrs)
        utr, uti = tl.load(ut_re_ptr + mat_ptrs), tl.load(ut_im_ptr + mat_ptrs)
        lam = tl.load(lam_ptr + vec_ptrs).to(tl.float32)
        delta, zeta, _, gamma_mat = _op26_gdn_chunk_decay(lam)

        dq_s_r, dq_s_i = _cplx_dot_abh(dor, doi, hr, hi)
        dq_s_i = -dq_s_i
        tl.store(dq_out_re_ptr + mat_ptrs, (tl.load(dq_a_re_ptr + mat_ptrs).to(tl.float32) + dq_s_r * delta[:, None]).to(dq_out_re_ptr.dtype.element_ty))
        tl.store(dq_out_im_ptr + mat_ptrs, (tl.load(dq_a_im_ptr + mat_ptrs).to(tl.float32) + dq_s_i * delta[:, None]).to(dq_out_im_ptr.dtype.element_ty))

        dk_z_r, dk_z_i = _cplx_dot_abh(utr, uti, dhnr, dhni)
        dk_z_i = -dk_z_i
        dk_r = tl.load(dk_a_re_ptr + mat_ptrs).to(tl.float32) + tl.load(dk_wy_re_ptr + mat_ptrs).to(tl.float32) + dk_z_r * zeta[:, None]
        dk_i = tl.load(dk_a_im_ptr + mat_ptrs).to(tl.float32) + tl.load(dk_wy_im_ptr + mat_ptrs).to(tl.float32) + dk_z_i * zeta[:, None]
        tl.store(dk_out_re_ptr + mat_ptrs, dk_r.to(dk_out_re_ptr.dtype.element_ty))
        tl.store(dk_out_im_ptr + mat_ptrs, dk_i.to(dk_out_im_ptr.dtype.element_ty))

        d_delta = tl.load(d_delta_wy_ptr + vec_ptrs).to(tl.float32) + tl.sum(dq_s_r * qr.to(tl.float32) + dq_s_i * qi.to(tl.float32), axis=1)
        d_zeta = tl.sum(dk_z_r * kr.to(tl.float32) + dk_z_i * ki.to(tl.float32), axis=1)
        d_alpha = tl.load(dalpha_ptr + pid).to(tl.float32)
        d_gam_mat = tl.load(dgam_a_ptr + mat_ptrs).to(tl.float32) + tl.load(dgam_wy_ptr + mat_ptrs).to(tl.float32)

        lam_prev = tl.where(offs > 0, tl.load(lam_ptr + pid * 64 + tl.maximum(offs - 1, 0)).to(tl.float32), 1.0)
        delta_prev = tl.associative_scan(lam_prev, axis=0, combine_fn=_mul_combine)
        shift_mat = tl.where(offs[:, None] > (offs[None, :] + 1), lam_prev[:, None], 1.0)
        gamma_shift = tl.where(offs[:, None] > offs[None, :], tl.associative_scan(shift_mat, axis=0, combine_fn=_mul_combine), 0.0)

        m_right = tl.dot(tl.trans(d_gam_mat), gamma_mat, input_precision="ieee")
        d_lam_gam = tl.sum(gamma_shift * tl.trans(m_right), axis=1)
        d_lam_delta = delta_prev * tl.sum(d_delta[:, None] * gamma_mat, axis=0)
        d_lam_zeta = zeta * tl.sum(gamma_shift * d_zeta[None, :], axis=1)
        tl.store(d_lam_ptr + vec_ptrs, d_lam_gam + d_lam_delta + d_lam_zeta + d_alpha * delta_prev * zeta)

    @triton.jit
    def _op26_causal_conv4_fwd_kernel(
        qkv_re_ptr, qkv_im_ptr, w_ptr, doc_ids_ptr, q_out_ptr, k_out_ptr, v_out_ptr,
        b_sz: int, h_num: int, seq_t: int, d_h: int,
        HAS_DOC_IDS: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_t, pid_c, pid_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_d = tl.arange(0, BLOCK_D)
        mask_t = offs_t < seq_t
        three_d = 3 * h_num * d_h
        c_base = pid_c * BLOCK_D + offs_d
        mask_d = c_base < three_d

        doc_cur = tl.load(doc_ids_ptr + pid_b * seq_t + offs_t, mask=mask_t, other=-1) if HAS_DOC_IDS else offs_t
        acc_re = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
        acc_im = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
        for lag in tl.static_range(4):
            w_lag = tl.load(w_ptr + (3 - lag) * three_d + c_base, mask=mask_d, other=0.0).to(tl.float32)
            t_src = offs_t - lag
            valid = mask_t & (t_src >= 0)
            if HAS_DOC_IDS and lag > 0:
                doc_src = tl.load(doc_ids_ptr + pid_b * seq_t + tl.maximum(t_src, 0), mask=valid, other=-2)
                valid = valid & (doc_cur == doc_src)
            in_ptrs = (pid_b * seq_t + tl.maximum(t_src, 0))[:, None] * three_d + c_base[None, :]
            mask_in = valid[:, None] & mask_d[None, :]
            xr = tl.load(qkv_re_ptr + in_ptrs, mask=mask_in, other=0.0).to(tl.float32)
            xi = tl.load(qkv_im_ptr + in_ptrs, mask=mask_in, other=0.0).to(tl.float32)
            acc_re += xr * w_lag[None, :]
            acc_im += xi * w_lag[None, :]

        qkv_idx, head_h = pid_c // h_num, pid_c % h_num
        plane_stride = b_sz * h_num * seq_t * d_h
        bh_off = ((pid_b * h_num + head_h) * seq_t + offs_t)[:, None] * d_h + offs_d[None, :]
        mask_out = mask_t[:, None] & (offs_d[None, :] < d_h)
        if qkv_idx == 0:
            tl.store(q_out_ptr + bh_off, acc_re.to(q_out_ptr.dtype.element_ty), mask=mask_out)
            tl.store(q_out_ptr + plane_stride + bh_off, acc_im.to(q_out_ptr.dtype.element_ty), mask=mask_out)
        elif qkv_idx == 1:
            tl.store(k_out_ptr + bh_off, acc_re.to(k_out_ptr.dtype.element_ty), mask=mask_out)
            tl.store(k_out_ptr + plane_stride + bh_off, acc_im.to(k_out_ptr.dtype.element_ty), mask=mask_out)
        else:
            tl.store(v_out_ptr + bh_off, acc_re.to(v_out_ptr.dtype.element_ty), mask=mask_out)
            tl.store(v_out_ptr + plane_stride + bh_off, acc_im.to(v_out_ptr.dtype.element_ty), mask=mask_out)

    @triton.jit
    def _op26_causal_conv4_bwd_kernel(
        grad_ptr, qkv_re_ptr, qkv_im_ptr, w_ptr, doc_ids_ptr,
        dqkv_re_ptr, dqkv_im_ptr, dw_part_ptr,
        b_sz: int, h_num: int, seq_t: int, d_h: int, grid_t: int,
        HAS_DOC_IDS: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_t, pid_c, pid_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_d = tl.arange(0, BLOCK_D)
        mask_t = offs_t < seq_t
        three_d = 3 * h_num * d_h
        c_base = pid_c * BLOCK_D + offs_d
        mask_d = (c_base < three_d) & (offs_d < d_h)
        qkv_idx, head_h = pid_c // h_num, pid_c % h_num
        plane_stride = b_sz * h_num * seq_t * d_h
        g_re_base = (qkv_idx * 2) * plane_stride
        g_im_base = (qkv_idx * 2 + 1) * plane_stride
        safe_max_t = tl.maximum(seq_t - 1, 0)

        doc_s = tl.load(doc_ids_ptr + pid_b * seq_t + offs_t, mask=mask_t, other=-1) if HAS_DOC_IDS else offs_t
        dx_re = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
        dx_im = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
        for lag in tl.static_range(4):
            w_lag = tl.load(w_ptr + (3 - lag) * three_d + c_base, mask=mask_d, other=0.0).to(tl.float32)
            t_dst = offs_t + lag
            valid = mask_t & (t_dst < seq_t)
            if HAS_DOC_IDS and lag > 0:
                doc_dst = tl.load(doc_ids_ptr + pid_b * seq_t + tl.minimum(t_dst, safe_max_t), mask=valid, other=-2)
                valid = valid & (doc_s == doc_dst)
            g_off = ((pid_b * h_num + head_h) * seq_t + tl.minimum(t_dst, safe_max_t))[:, None] * d_h + offs_d[None, :]
            mask_g = valid[:, None] & mask_d[None, :]
            gy_r = tl.load(grad_ptr + g_re_base + g_off, mask=mask_g, other=0.0).to(tl.float32)
            gy_i = tl.load(grad_ptr + g_im_base + g_off, mask=mask_g, other=0.0).to(tl.float32)
            dx_re += gy_r * w_lag[None, :]
            dx_im += gy_i * w_lag[None, :]

        out_x_ptrs = (pid_b * seq_t + offs_t)[:, None] * three_d + c_base[None, :]
        mask_x = mask_t[:, None] & mask_d[None, :]
        tl.store(dqkv_re_ptr + out_x_ptrs, dx_re.to(dqkv_re_ptr.dtype.element_ty), mask=mask_x)
        tl.store(dqkv_im_ptr + out_x_ptrs, dx_im.to(dqkv_im_ptr.dtype.element_ty), mask=mask_x)

        cur_g_off = ((pid_b * h_num + head_h) * seq_t + tl.minimum(offs_t, safe_max_t))[:, None] * d_h + offs_d[None, :]
        mask_cur = mask_t[:, None] & mask_d[None, :]
        cur_gy_r = tl.load(grad_ptr + g_re_base + cur_g_off, mask=mask_cur, other=0.0).to(tl.float32)
        cur_gy_i = tl.load(grad_ptr + g_im_base + cur_g_off, mask=mask_cur, other=0.0).to(tl.float32)
        for lag in tl.static_range(4):
            t_src = offs_t - lag
            valid_w = mask_t & (t_src >= 0)
            if HAS_DOC_IDS and lag > 0:
                doc_src = tl.load(doc_ids_ptr + pid_b * seq_t + tl.maximum(t_src, 0), mask=valid_w, other=-2)
                valid_w = valid_w & (doc_s == doc_src)
            x_ptrs = (pid_b * seq_t + tl.maximum(t_src, 0))[:, None] * three_d + c_base[None, :]
            mask_in = valid_w[:, None] & mask_d[None, :]
            xr = tl.load(qkv_re_ptr + x_ptrs, mask=mask_in, other=0.0).to(tl.float32)
            xi = tl.load(qkv_im_ptr + x_ptrs, mask=mask_in, other=0.0).to(tl.float32)
            dw_vec = tl.sum(cur_gy_r * xr + cur_gy_i * xi, axis=0)
            dw_ptrs = ((pid_b * grid_t + pid_t) * 4 + (3 - lag)) * three_d + c_base
            tl.store(dw_part_ptr + dw_ptrs, dw_vec, mask=mask_d)


# ==============================================================================
# Option A Asymmetric GDN-2 Custom Ops & Eager Reference (Adjustment #5)
# ==============================================================================
def _eager_chunk_decay_exp_free(lam_c: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Division-free, `exp`-free doubling product for chunk-local `(delta, zeta, alpha, Gamma)`."""
    n_tot, c_sz = lam_c.shape
    off = torch.arange(c_sz, device=lam_c.device)
    n_bits = max(1, (c_sz - 1).bit_length())
    bits = [lam_c]
    for b in range(1, n_bits):
        sh = 1 << (b - 1)
        prev = bits[-1]
        shifted = torch.cat((torch.ones((n_tot, sh), device=lam_c.device, dtype=torch.float32), prev[:, :-sh]), dim=1)
        bits.append(prev * shifted)
    d_idx = off[:, None] - off[None, :]
    gamma_out = torch.ones((n_tot, c_sz, c_sz), device=lam_c.device, dtype=torch.float32)
    cur_t = off[:, None].expand(c_sz, c_sz)
    for b in range(n_bits - 1, -1, -1):
        bit_val = 1 << b
        has_bit = (d_idx >= bit_val) & ((d_idx & bit_val) != 0)
        safe_t = torch.where(has_bit, cur_t, 0)
        gathered = bits[b].gather(1, safe_t.reshape(1, -1).expand(n_tot, -1)).reshape(n_tot, c_sz, c_sz)
        gamma_out = torch.where(has_bit.unsqueeze(0), gamma_out * gathered, gamma_out)
        cur_t = torch.where(has_bit, cur_t - bit_val, cur_t)
    gamma_out = torch.where((d_idx >= 0).unsqueeze(0), gamma_out, 0.0)
    delta = gamma_out[:, :, 0] * lam_c[:, :1]
    return delta, gamma_out[:, -1, :], delta[:, -1], gamma_out


def _eager_op26_gdn2_chunk64(
    q_ri: Tensor,
    k_ri: Tensor,
    e_ri: Tensor,
    z_ri: Tensor,
    lam: Tensor,
    chunk_size: int = OP26_GDN_CHUNK_SIZE,
) -> Tensor:
    """Exact `exp`-free, `sqrt`-free, floor-free Option A GDN-2 reference in `fp32`."""
    q_5d, was_4d = _unpack_ri_5d(q_ri)
    k_5d, _ = _unpack_ri_5d(k_ri)
    e_5d, _ = _unpack_ri_5d(e_ri)
    z_5d, _ = _unpack_ri_5d(z_ri)
    seq_orig = q_5d.size(3)
    c_sz = int(chunk_size)
    pad = (c_sz - (seq_orig % c_sz)) % c_sz
    if pad > 0:
        q_5d = torch.nn.functional.pad(q_5d, (0, 0, 0, pad))
        k_5d = torch.nn.functional.pad(k_5d, (0, 0, 0, pad))
        e_5d = torch.nn.functional.pad(e_5d, (0, 0, 0, pad))
        z_5d = torch.nn.functional.pad(z_5d, (0, 0, 0, pad))
        lam = torch.nn.functional.pad(lam, (0, pad))

    _, b_sz, h_num, seq_t, d_h = q_5d.shape
    n_c, bh_tot = seq_t // c_sz, b_sz * h_num
    n_tot = bh_tot * n_c
    qf, kf, ef, zf = q_5d.float(), k_5d.float(), e_5d.float(), z_5d.float()
    qc_r, qc_i = qf[0].reshape(bh_tot, n_c, c_sz, d_h), qf[1].reshape(bh_tot, n_c, c_sz, d_h)
    kc_r, kc_i = kf[0].reshape(bh_tot, n_c, c_sz, d_h), kf[1].reshape(bh_tot, n_c, c_sz, d_h)
    ec_r, ec_i = ef[0].reshape(bh_tot, n_c, c_sz, d_h), ef[1].reshape(bh_tot, n_c, c_sz, d_h)
    zc_r, zc_i = zf[0].reshape(bh_tot, n_c, c_sz, d_h), zf[1].reshape(bh_tot, n_c, c_sz, d_h)

    delta, zeta, alpha, gamma_mat = _eager_chunk_decay_exp_free(lam.float().reshape(n_tot, c_sz))
    delta, zeta = delta.reshape(bh_tot, n_c, c_sz), zeta.reshape(bh_tot, n_c, c_sz)
    alpha, gamma_mat = alpha.reshape(bh_tot, n_c), gamma_mat.reshape(bh_tot, n_c, c_sz, c_sz)

    eye_c = torch.eye(c_sz, device=q_ri.device, dtype=torch.float32)
    off = torch.arange(c_sz, device=q_ri.device)
    ek_r = torch.matmul(ec_r, kc_r.transpose(-2, -1)) + torch.matmul(ec_i, kc_i.transpose(-2, -1))
    ek_i = torch.matmul(ec_r, kc_i.transpose(-2, -1)) - torch.matmul(ec_i, kc_r.transpose(-2, -1))
    sc_l = gamma_mat * (off[:, None] > off[None, :]).to(torch.float32)
    l_r, l_i = ek_r * sc_l, ek_i * sc_l

    # `(I + L_r) + i L_i` is unit lower-triangular; solve_triangular uses cuBLAS
    # instead of MAGMA's batched LU (which hits illegal memory access on sm_75 / CUDA 13).
    l_cplx = torch.complex(eye_c + l_r, l_i)
    eye_cplx = torch.complex(eye_c, torch.zeros_like(eye_c)).expand(bh_tot, n_c, c_sz, c_sz).contiguous()
    twy_cplx = torch.linalg.solve_triangular(l_cplx, eye_cplx, upper=False, unitriangular=True)
    twy_r, twy_i = twy_cplx.real, twy_cplx.imag

    ed_r, ed_i = ec_r * delta.unsqueeze(-1), -ec_i * delta.unsqueeze(-1)
    u_r = torch.matmul(twy_r, zc_r) - torch.matmul(twy_i, zc_i)
    u_i = torch.matmul(twy_r, zc_i) + torch.matmul(twy_i, zc_r)
    w_r = torch.matmul(twy_r, ed_r) - torch.matmul(twy_i, ed_i)
    w_i = torch.matmul(twy_r, ed_i) + torch.matmul(twy_i, ed_r)

    qk_r = torch.matmul(qc_r, kc_r.transpose(-2, -1)) + torch.matmul(qc_i, kc_i.transpose(-2, -1))
    qk_i = torch.matmul(qc_r, kc_i.transpose(-2, -1)) - torch.matmul(qc_i, kc_r.transpose(-2, -1))
    a_r, a_i = qk_r * gamma_mat, qk_i * gamma_mat

    s_r = torch.zeros((bh_tot, d_h, d_h), device=q_ri.device, dtype=torch.float32)
    s_i = torch.zeros((bh_tot, d_h, d_h), device=q_ri.device, dtype=torch.float32)
    o_r_list, o_i_list = [], []
    for c in range(n_c):
        ut_r = u_r[:, c] - (torch.matmul(w_r[:, c], s_r) - torch.matmul(w_i[:, c], s_i))
        ut_i = u_i[:, c] - (torch.matmul(w_r[:, c], s_i) + torch.matmul(w_i[:, c], s_r))
        qd_r, qd_i = qc_r[:, c] * delta[:, c].unsqueeze(-1), -qc_i[:, c] * delta[:, c].unsqueeze(-1)
        o_r_list.append(torch.matmul(qd_r, s_r) - torch.matmul(qd_i, s_i) + torch.matmul(a_r[:, c], ut_r) - torch.matmul(a_i[:, c], ut_i))
        o_i_list.append(torch.matmul(qd_r, s_i) + torch.matmul(qd_i, s_r) + torch.matmul(a_r[:, c], ut_i) + torch.matmul(a_i[:, c], ut_r))
        kz_r, kz_i = kc_r[:, c] * zeta[:, c].unsqueeze(-1), kc_i[:, c] * zeta[:, c].unsqueeze(-1)
        al = alpha[:, c].view(bh_tot, 1, 1)
        s_r = al * s_r + torch.matmul(kz_r.transpose(-2, -1), ut_r) - torch.matmul(kz_i.transpose(-2, -1), ut_i)
        s_i = al * s_i + torch.matmul(kz_r.transpose(-2, -1), ut_i) + torch.matmul(kz_i.transpose(-2, -1), ut_r)

    out_5d = torch.stack((torch.stack(o_r_list, dim=1), torch.stack(o_i_list, dim=1)), dim=0).reshape(2, b_sz, h_num, seq_t, d_h)
    if pad > 0:
        out_5d = out_5d[:, :, :, :seq_orig, :]
    return _repack_ri_output(out_5d, was_4d)


def _run_op26_gdn_fwd_kernels(
    q_ri: Tensor, k_ri: Tensor, e_ri: Tensor, z_ri: Tensor, lam: Tensor, chunk_size: int, bv_tile: int
) -> tuple[Tensor, Tensor, Tensor]:
    _, b_sz, h_num, seq_t, d_h = q_ri.shape
    c_sz = int(chunk_size)
    n_c, bh_tot = seq_t // c_sz, b_sz * h_num
    n_tot = bh_tot * n_c
    work_dt = torch.bfloat16 if q_ri.is_cuda else q_ri.dtype
    n_bv = d_h // int(bv_tile)

    q_c = _gdn_to_chunks(q_ri.to(work_dt), c_sz)
    k_c = _gdn_to_chunks(k_ri.to(work_dt), c_sz)
    e_c = _gdn_to_chunks(e_ri.to(work_dt), c_sz)
    z_c = _gdn_to_chunks(z_ri.to(work_dt), c_sz)
    lam_c = lam.float().reshape(n_tot, c_sz).contiguous()

    l_re = torch.empty((n_tot, c_sz, c_sz), device=q_ri.device, dtype=torch.float32)
    l_im = torch.empty((n_tot, c_sz, c_sz), device=q_ri.device, dtype=torch.float32)
    _op26_gdn_build_l_kernel[(n_tot,)](k_c[0], k_c[1], e_c[0], e_c[1], lam_c, l_re, l_im, num_warps=4, num_stages=1)

    twy_ri = torch.zeros((2, n_tot, c_sz, c_sz), device=q_ri.device, dtype=torch.float32)
    _op26_gdn_solve_diag16_kernel[(n_tot * 4,)](l_re, l_im, twy_ri[0], twy_ri[1], num_warps=4, num_stages=1)
    _op26_gdn_merge_tril_kernel[(n_tot,)](l_re, l_im, twy_ri[0], twy_ri[1], num_warps=4, num_stages=1)
    del l_re, l_im

    uw_ri = torch.empty((4, n_tot, c_sz, d_h), device=q_ri.device, dtype=work_dt)
    _op26_gdn_fwd_uw_kernel[(n_tot,)](
        e_c[0], e_c[1], z_c[0], z_c[1], lam_c,
        twy_ri[0], twy_ri[1], uw_ri[0], uw_ri[1], uw_ri[2], uw_ri[3], num_warps=4, num_stages=1,
    )

    h_ri = torch.empty((2, n_tot, d_h, d_h), device=q_ri.device, dtype=work_dt)
    ut_ri = torch.empty((2, n_tot, c_sz, d_h), device=q_ri.device, dtype=work_dt)
    _op26_gdn_fwd_h_kernel[(bh_tot, n_bv)](
        k_c[0], k_c[1], lam_c, uw_ri[0], uw_ri[1], uw_ri[2], uw_ri[3],
        h_ri[0], h_ri[1], ut_ri[0], ut_ri[1], n_chunks=n_c, BV=int(bv_tile), num_warps=4, num_stages=1,
    )

    o_c = torch.empty((2, n_tot, c_sz, d_h), device=q_ri.device, dtype=work_dt)
    _op26_gdn_fwd_o_kernel[(n_tot,)](
        q_c[0], q_c[1], k_c[0], k_c[1], lam_c, h_ri[0], h_ri[1], ut_ri[0], ut_ri[1],
        o_c[0], o_c[1], num_warps=4, num_stages=1,
    )
    return o_c.reshape(2, b_sz, h_num, seq_t, d_h), torch.cat((h_ri, ut_ri, uw_ri), dim=0), twy_ri


def _run_op26_gdn_bwd_kernels(
    grad_o_ri: Tensor, q_ri: Tensor, k_ri: Tensor, e_ri: Tensor,
    lam: Tensor, saved_hu: Tensor, twy_ri: Tensor, chunk_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    _, b_sz, h_num, seq_t, d_h = q_ri.shape
    c_sz = int(chunk_size)
    n_c, bh_tot = seq_t // c_sz, b_sz * h_num
    n_tot = bh_tot * n_c
    bv_tile = OP26_GDN_DEFAULT_BV
    n_bv = d_h // bv_tile

    work_dt = saved_hu.dtype
    q_c = _gdn_to_chunks(q_ri.to(work_dt), c_sz)
    k_c = _gdn_to_chunks(k_ri.to(work_dt), c_sz)
    e_c = _gdn_to_chunks(e_ri.to(work_dt), c_sz)
    do_c = _gdn_to_chunks(grad_o_ri.to(work_dt), c_sz)
    lam_c = lam.float().reshape(n_tot, c_sz).contiguous()
    h_ri, ut_ri = saved_hu[0:2].contiguous(), saved_hu[2:4].contiguous()
    u_ri, w_ri = saved_hu[4:6].contiguous(), saved_hu[6:8].contiguous()
    twy_c = twy_ri.contiguous()

    dut_a_ri, dq_a_ri, dk_a_ri = torch.empty_like(ut_ri), torch.empty_like(q_c), torch.empty_like(k_c)
    dgam_a = torch.empty((n_tot, c_sz, c_sz), device=q_ri.device, dtype=torch.float32)
    _op26_gdn_bwd_a_kernel[(n_tot,)](
        q_c[0], q_c[1], k_c[0], k_c[1], lam_c, ut_ri[0], ut_ri[1], do_c[0], do_c[1],
        dut_a_ri[0], dut_a_ri[1], dq_a_ri[0], dq_a_ri[1], dk_a_ri[0], dk_a_ri[1], dgam_a, num_warps=4, num_stages=1,
    )

    dh_next_ri, dut_ri = torch.empty_like(h_ri), torch.empty_like(ut_ri)
    dalpha_part = torch.empty((n_bv, n_tot), device=q_ri.device, dtype=torch.float32)
    _op26_gdn_bwd_dh_kernel[(bh_tot, n_bv)](
        q_c[0], q_c[1], k_c[0], k_c[1], lam_c, w_ri[0], w_ri[1], h_ri[0], h_ri[1], do_c[0], do_c[1],
        dut_a_ri[0], dut_a_ri[1], dh_next_ri[0], dh_next_ri[1], dut_ri[0], dut_ri[1],
        dalpha_part, n_chunks=n_c, n_tot=n_tot, BV=bv_tile, num_warps=4, num_stages=1,
    )
    dalpha = dalpha_part.sum(dim=0)

    dz_c, de_c, dk_wy_ri = torch.empty_like(q_c), torch.empty_like(e_c), torch.empty_like(k_c)
    dgam_wy = torch.empty((n_tot, c_sz, c_sz), device=q_ri.device, dtype=torch.float32)
    d_delta_wy = torch.empty((n_tot, c_sz), device=q_ri.device, dtype=torch.float32)
    _op26_gdn_bwd_wy_kernel[(n_tot,)](
        k_c[0], k_c[1], e_c[0], e_c[1], lam_c, twy_c[0], twy_c[1],
        u_ri[0], u_ri[1], w_ri[0], w_ri[1], h_ri[0], h_ri[1], dut_ri[0], dut_ri[1],
        dz_c[0], dz_c[1], de_c[0], de_c[1], dk_wy_ri[0], dk_wy_ri[1],
        dgam_wy, d_delta_wy, num_warps=4, num_stages=1,
    )

    dq_c, dk_c = torch.empty_like(q_c), torch.empty_like(k_c)
    d_lam = torch.empty((n_tot, c_sz), device=q_ri.device, dtype=torch.float32)
    _op26_gdn_bwd_final_kernel[(n_tot,)](
        q_c[0], q_c[1], k_c[0], k_c[1], lam_c, ut_ri[0], ut_ri[1], h_ri[0], h_ri[1],
        do_c[0], do_c[1], dh_next_ri[0], dh_next_ri[1], dq_a_ri[0], dq_a_ri[1], dk_a_ri[0], dk_a_ri[1],
        dk_wy_ri[0], dk_wy_ri[1], dgam_a, dgam_wy, d_delta_wy, dalpha,
        dq_c[0], dq_c[1], dk_c[0], dk_c[1], d_lam, num_warps=4, num_stages=1,
    )
    out_shape = (2, b_sz, h_num, seq_t, d_h)
    return dq_c.reshape(out_shape), dk_c.reshape(out_shape), de_c.reshape(out_shape), dz_c.reshape(out_shape), d_lam.reshape(b_sz, h_num, seq_t)


@torch.library.custom_op("qdlblocks::op26_gdn_fwd", mutates_args=())
def _op26_gdn_fwd_op(
    q_ri: Tensor, k_ri: Tensor, e_ri: Tensor, z_ri: Tensor, lam: Tensor, chunk_size: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Triton chunk-64 Option A GDN-2 forward (`6` args <= 8, 0 graph breaks)."""
    return _run_op26_gdn_fwd_kernels(q_ri, k_ri, e_ri, z_ri, lam, chunk_size, OP26_GDN_DEFAULT_BV)


@_op26_gdn_fwd_op.register_fake
def _op26_gdn_fwd_fake(
    q_ri: Tensor, k_ri: Tensor, e_ri: Tensor, z_ri: Tensor, lam: Tensor, chunk_size: int
) -> tuple[Tensor, Tensor, Tensor]:
    _ = (k_ri, e_ri, z_ri, lam)
    _, b_sz, h_num, seq_t, d_h = q_ri.shape
    c_sz = int(chunk_size)
    n_tot = b_sz * h_num * (seq_t // c_sz)
    work_dt = torch.bfloat16 if q_ri.device.type == "cuda" else q_ri.dtype
    return (
        torch.empty(q_ri.shape, device=q_ri.device, dtype=work_dt),
        torch.empty((8, n_tot, c_sz, d_h), device=q_ri.device, dtype=work_dt),
        torch.empty((2, n_tot, c_sz, c_sz), device=q_ri.device, dtype=torch.float32),
    )


@torch.library.custom_op("qdlblocks::op26_gdn_bwd", mutates_args=())
def _op26_gdn_bwd_op(
    grad_o_ri: Tensor, q_ri: Tensor, k_ri: Tensor, e_ri: Tensor,
    lam: Tensor, saved_hu: Tensor, twy_ri: Tensor, chunk_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Triton chunk-64 Option A GDN-2 backward (`8` args <= 8, zero `Z`/`V` loads)."""
    return _run_op26_gdn_bwd_kernels(grad_o_ri, q_ri, k_ri, e_ri, lam, saved_hu, twy_ri, chunk_size)


@_op26_gdn_bwd_op.register_fake
def _op26_gdn_bwd_fake(
    grad_o_ri: Tensor, q_ri: Tensor, k_ri: Tensor, e_ri: Tensor,
    lam: Tensor, saved_hu: Tensor, twy_ri: Tensor, chunk_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    _ = (grad_o_ri, twy_ri, chunk_size)
    work_dt = saved_hu.dtype
    return (
        torch.empty(q_ri.shape, device=q_ri.device, dtype=work_dt),
        torch.empty(k_ri.shape, device=k_ri.device, dtype=work_dt),
        torch.empty(e_ri.shape, device=e_ri.device, dtype=work_dt),
        torch.empty(q_ri.shape, device=q_ri.device, dtype=work_dt),
        torch.empty(lam.shape, device=lam.device, dtype=torch.float32),
    )


def _op26_gdn_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor]) -> None:
    q_ri, k_ri, e_ri, z_ri, lam, chunk_size = inputs
    _, saved_hu, twy_ri = output
    ctx.save_for_backward(q_ri, k_ri, e_ri, lam, saved_hu, twy_ri)
    ctx.chunk_size = int(chunk_size)
    ctx.in_dtypes = (q_ri.dtype, k_ri.dtype, e_ri.dtype, z_ri.dtype, lam.dtype)


def _op26_gdn_backward(ctx: Any, grad_o_ri: Tensor, _g_hu: Tensor, _g_twy: Tensor) -> tuple[Any, ...]:
    q_c, k_c, e_c, lam, saved_hu, twy_ri = ctx.saved_tensors
    q_dt, k_dt, e_dt, z_dt, l_dt = ctx.in_dtypes
    w_dt = saved_hu.dtype
    dq, dk, de, dz, dlam = _op26_gdn_bwd_op(
        grad_o_ri.to(w_dt), q_c.to(w_dt), k_c.to(w_dt), e_c.to(w_dt),
        lam.float(), saved_hu, twy_ri, ctx.chunk_size,
    )
    return (
        dq.to(q_dt) if ctx.needs_input_grad[0] else None,
        dk.to(k_dt) if ctx.needs_input_grad[1] else None,
        de.to(e_dt) if ctx.needs_input_grad[2] else None,
        dz.to(z_dt) if ctx.needs_input_grad[3] else None,
        dlam.to(l_dt) if ctx.needs_input_grad[4] else None,
        None,
    )


_op26_gdn_fwd_op.register_autograd(_op26_gdn_backward, setup_context=_op26_gdn_setup_context)


def op26_gdn2_chunk64(
    q_ri: Tensor,
    k_ri: Tensor,
    e_ri: Tensor,
    z_ri: Tensor,
    lam: Tensor,
    chunk_size: int = OP26_GDN_CHUNK_SIZE,
    cfg: Op26GDN2Config | None = None,
) -> Tensor:
    """Execute zero-graph-break Option A Asymmetric Chunk-64 WY Gated DeltaNet-2 (`7` args <= 8)."""
    c = cfg if cfg is not None else Op26GDN2Config(chunk_size=int(chunk_size))
    c_sz = int(c.chunk_size)
    q_5d, was_4d = _unpack_ri_5d(q_ri)
    k_5d, _ = _unpack_ri_5d(k_ri)
    e_5d, _ = _unpack_ri_5d(e_ri)
    z_5d, _ = _unpack_ri_5d(z_ri)
    seq_orig = q_5d.size(3)
    pad = (c_sz - (seq_orig % c_sz)) % c_sz
    if pad > 0:
        q_5d = torch.nn.functional.pad(q_5d, (0, 0, 0, pad))
        k_5d = torch.nn.functional.pad(k_5d, (0, 0, 0, pad))
        e_5d = torch.nn.functional.pad(e_5d, (0, 0, 0, pad))
        z_5d = torch.nn.functional.pad(z_5d, (0, 0, 0, pad))
        lam = torch.nn.functional.pad(lam, (0, pad))

    target_dt = _resolve_op26_autocast_dtype(q_5d)
    q_in = q_5d if q_5d.dtype == target_dt else q_5d.to(dtype=target_dt)
    k_in = k_5d if k_5d.dtype == target_dt else k_5d.to(dtype=target_dt)
    e_in = e_5d if e_5d.dtype == target_dt else e_5d.to(dtype=target_dt)
    z_in = z_5d if z_5d.dtype == target_dt else z_5d.to(dtype=target_dt)
    can_triton = (
        HAS_TRITON and bool(c.use_triton) and q_in.is_cuda and q_in.dtype != torch.float64
        and q_in.size(-1) == OP26_HEAD_DIM and c_sz == OP26_GDN_CHUNK_SIZE and (not _is_dispatch_active())
    )
    if can_triton:
        out_5d, _, _ = _op26_gdn_fwd_op(q_in, k_in, e_in, z_in, lam, c_sz)
        if out_5d.dtype != target_dt:
            out_5d = out_5d.to(dtype=target_dt)
    else:
        out_5d = _eager_op26_gdn2_chunk64(q_in, k_in, e_in, z_in, lam, chunk_size=c_sz).to(dtype=target_dt)
    if pad > 0:
        out_5d = out_5d[:, :, :, :seq_orig, :]
    return _repack_ri_output(out_5d, was_4d)


# ==============================================================================
# Transpose-Free Causal 4-Tap QKV Shift Custom Ops & Eager Reference (Adj #6)
# ==============================================================================
def _eager_op26_causal_conv4_btd(
    qkv_ri: Tensor,
    conv_w: Tensor,
    doc_ids: Tensor | None,
    head_dim: int = OP26_HEAD_DIM,
) -> tuple[Tensor, Tensor, Tensor]:
    """Transpose-free `fp32` causal 4-tap QKV shift fallback (`0` `nn.Conv1d`, `0` `(B, D, T)` transposes)."""
    _, b_sz, seq_t, three_d = qkv_ri.shape
    d_model = three_d // 3
    h_num = d_model // int(head_dim)
    x_f = qkv_ri.float()
    w_f = conv_w.float()
    has_doc = doc_ids is not None and doc_ids.numel() > 0
    acc = x_f * w_f[3].view(1, 1, 1, three_d)
    for lag in range(1, OP26_CONV4_TAPS):
        if seq_t <= lag:
            break
        src = x_f[:, :, :-lag, :]
        if has_doc:
            assert doc_ids is not None
            same = (doc_ids[:, lag:] == doc_ids[:, :-lag]).view(1, b_sz, seq_t - lag, 1)
            src = torch.where(same, src, 0.0)
        z_pad = x_f.new_zeros((2, b_sz, lag, three_d))
        acc = acc + torch.cat((z_pad, src * w_f[3 - lag].view(1, 1, 1, three_d)), dim=2)
    acc_out = acc.to(dtype=qkv_ri.dtype)
    q_ri = acc_out[..., :d_model].view(2, b_sz, seq_t, h_num, int(head_dim)).permute(0, 1, 3, 2, 4).contiguous()
    k_ri = acc_out[..., d_model : 2 * d_model].view(2, b_sz, seq_t, h_num, int(head_dim)).permute(0, 1, 3, 2, 4).contiguous()
    v_ri = acc_out[..., 2 * d_model :].view(2, b_sz, seq_t, h_num, int(head_dim)).permute(0, 1, 3, 2, 4).contiguous()
    return q_ri, k_ri, v_ri


@torch.library.custom_op("qdlblocks::op26_causal_conv4_btd", mutates_args=())
def _op26_causal_conv4_btd_op(
    qkv_ri: Tensor, conv_w: Tensor, doc_ids: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Triton transpose-free causal 4-tap QKV shift (`3` args <= 8, `(2, B, T, 3*D) -> 3x (2, B, H, T, d_h)`)."""
    if (not HAS_TRITON) or (not qkv_ri.is_cuda) or qkv_ri.dtype == torch.float64:
        return _eager_op26_causal_conv4_btd(qkv_ri, conv_w, doc_ids if doc_ids.numel() > 0 else None)
    _, b_sz, seq_t, three_d = qkv_ri.shape
    d_h = OP26_HEAD_DIM
    h_num = (three_d // 3) // d_h
    work_dt = qkv_ri.dtype
    qkv_c = qkv_ri.contiguous()
    w_c = conv_w.float().contiguous()
    has_doc = doc_ids.numel() > 0
    doc_c = doc_ids.to(torch.int32).contiguous() if has_doc else qkv_c
    out_shape = (2, b_sz, h_num, seq_t, d_h)
    q_out = torch.empty(out_shape, device=qkv_ri.device, dtype=work_dt)
    k_out = torch.empty(out_shape, device=qkv_ri.device, dtype=work_dt)
    v_out = torch.empty(out_shape, device=qkv_ri.device, dtype=work_dt)
    grid = (triton.cdiv(seq_t, OP26_CONV4_BLOCK_T), 3 * h_num, b_sz)
    _op26_causal_conv4_fwd_kernel[grid](
        qkv_c[0], qkv_c[1], w_c, doc_c, q_out, k_out, v_out,
        b_sz=b_sz, h_num=h_num, seq_t=seq_t, d_h=d_h,
        HAS_DOC_IDS=has_doc, BLOCK_T=OP26_CONV4_BLOCK_T, BLOCK_D=d_h, num_warps=4, num_stages=1,
    )
    return q_out, k_out, v_out


@_op26_causal_conv4_btd_op.register_fake
def _op26_causal_conv4_btd_fake(
    qkv_ri: Tensor, conv_w: Tensor, doc_ids: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    _ = (conv_w, doc_ids)
    _, b_sz, seq_t, three_d = qkv_ri.shape
    d_h = OP26_HEAD_DIM
    h_num = (three_d // 3) // d_h
    out_shape = (2, b_sz, h_num, seq_t, d_h)
    work_dt = qkv_ri.dtype
    return (
        torch.empty(out_shape, device=qkv_ri.device, dtype=work_dt),
        torch.empty(out_shape, device=qkv_ri.device, dtype=work_dt),
        torch.empty(out_shape, device=qkv_ri.device, dtype=work_dt),
    )


@torch.library.custom_op("qdlblocks::op26_causal_conv4_btd_bwd", mutates_args=())
def _op26_causal_conv4_btd_bwd_op(
    dq_ri: Tensor, dk_ri: Tensor, dv_ri: Tensor, qkv_ri: Tensor, conv_w: Tensor, doc_ids: Tensor
) -> tuple[Tensor, Tensor]:
    """Triton backward for transpose-free causal 4-tap QKV shift (`6` args <= 8)."""
    _, b_sz, seq_t, three_d = qkv_ri.shape
    d_h = OP26_HEAD_DIM
    h_num = (three_d // 3) // d_h
    qkv_c = qkv_ri.contiguous()
    w_c = conv_w.float().contiguous()
    grad_packed = torch.stack((dq_ri.to(qkv_c.dtype), dk_ri.to(qkv_c.dtype), dv_ri.to(qkv_c.dtype)), dim=0).contiguous()
    has_doc = doc_ids.numel() > 0
    doc_c = doc_ids.to(torch.int32).contiguous() if has_doc else qkv_c
    dqkv_ri = torch.empty_like(qkv_c)
    grid_t = triton.cdiv(seq_t, OP26_CONV4_BLOCK_T)
    dw_part = torch.zeros((b_sz * grid_t, OP26_CONV4_TAPS, three_d), device=qkv_ri.device, dtype=torch.float32)
    _op26_causal_conv4_bwd_kernel[(grid_t, 3 * h_num, b_sz)](
        grad_packed, qkv_c[0], qkv_c[1], w_c, doc_c, dqkv_ri[0], dqkv_ri[1], dw_part,
        b_sz=b_sz, h_num=h_num, seq_t=seq_t, d_h=d_h, grid_t=grid_t,
        HAS_DOC_IDS=has_doc, BLOCK_T=OP26_CONV4_BLOCK_T, BLOCK_D=d_h, num_warps=4, num_stages=1,
    )
    return dqkv_ri, dw_part.sum(dim=0)


@_op26_causal_conv4_btd_bwd_op.register_fake
def _op26_causal_conv4_btd_bwd_fake(
    dq_ri: Tensor, dk_ri: Tensor, dv_ri: Tensor, qkv_ri: Tensor, conv_w: Tensor, doc_ids: Tensor
) -> tuple[Tensor, Tensor]:
    _ = (dq_ri, dk_ri, dv_ri, doc_ids)
    return (
        torch.empty(qkv_ri.shape, device=qkv_ri.device, dtype=qkv_ri.dtype),
        torch.empty(conv_w.shape, device=conv_w.device, dtype=torch.float32),
    )


def _op26_conv4_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor]) -> None:
    _ = output
    qkv_ri, conv_w, doc_ids = inputs
    ctx.save_for_backward(qkv_ri, conv_w, doc_ids)
    ctx.in_dtypes = (qkv_ri.dtype, conv_w.dtype)


def _op26_conv4_backward(ctx: Any, dq_ri: Tensor, dk_ri: Tensor, dv_ri: Tensor) -> tuple[Any, ...]:
    qkv_c, w_c, doc_ids = ctx.saved_tensors
    qkv_dt, w_dt = ctx.in_dtypes
    w_f = w_c if w_c.dtype == torch.float32 else w_c.float()
    dqkv, dw = _op26_causal_conv4_btd_bwd_op(
        dq_ri.to(qkv_c.dtype), dk_ri.to(qkv_c.dtype), dv_ri.to(qkv_c.dtype), qkv_c, w_f, doc_ids
    )
    return (
        dqkv.to(qkv_dt) if ctx.needs_input_grad[0] else None,
        dw.to(w_dt) if ctx.needs_input_grad[1] else None,
        None,
    )


_op26_causal_conv4_btd_op.register_autograd(_op26_conv4_backward, setup_context=_op26_conv4_setup_context)


def op26_causal_conv4_btd(
    qkv_ri: Tensor,
    conv_w: Tensor,
    doc_ids: Tensor | None = None,
    cfg: Op26CausalConv4Config | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Execute zero-graph-break transpose-free causal 4-tap QKV shift (`4` args <= 8)."""
    c = cfg if cfg is not None else Op26CausalConv4Config()
    d_h = int(c.head_dim)
    three_d = qkv_ri.size(-1)
    target_dt = _resolve_op26_autocast_dtype(qkv_ri)
    qkv_in = qkv_ri if qkv_ri.dtype == target_dt else qkv_ri.to(dtype=target_dt)
    can_triton = (
        HAS_TRITON and bool(c.use_triton) and qkv_in.is_cuda and qkv_in.dtype != torch.float64
        and d_h == OP26_HEAD_DIM and (three_d % (3 * d_h) == 0) and (not _is_dispatch_active())
    )
    if not can_triton:
        return _eager_op26_causal_conv4_btd(qkv_in, conv_w, doc_ids, head_dim=d_h)
    doc_t = doc_ids.to(dtype=torch.int32) if doc_ids is not None else qkv_in.new_empty((0,), dtype=torch.int32)
    return _op26_causal_conv4_btd_op(qkv_in, conv_w.float(), doc_t)


__all__ = [
    "OP26_CONV4_BLOCK_T",
    "OP26_CONV4_TAPS",
    "OP26_GDN_BLOCK_SUB",
    "OP26_GDN_CHUNK_SIZE",
    "OP26_GDN_DEFAULT_BV",
    "OP26_HEAD_DIM",
    "Op26CausalConv4Config",
    "Op26GDN2Config",
    "_eager_op26_causal_conv4_btd",
    "_eager_op26_gdn2_chunk64",
    "op26_causal_conv4_btd",
    "op26_gdn2_chunk64",
]
