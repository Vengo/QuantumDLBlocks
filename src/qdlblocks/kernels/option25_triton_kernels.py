"""Zero-Graph-Break CUDA Triton Kernels for Option 2.5 Purified Rank-r Highway.

When to Use This Building Block:
- Use `op25_traceless_born_attn` for `<BOS>`-document-isolated causal Traceless `alg_ramp`
  (`pure_quantum`) or `ReLU^2` (`hybrid`) Born attention (`d_head = 64`, `fp32` accumulation,
  `eps_self = 1e-4` causal floor, zero `exp`/`softmax`/`relu` AST calls).
- Use `op25_gdn_chunk64` for Chunk-64 WY parallel scan Gated Kraus-DeltaNet (`d_k = d_v = 64`,
  decoupled `beta_t` erase and `gamma_t` write gates, `<BOS>` reset via `lambda_t = 0`,
  `fp32` 16x16 block forward-substitution `solve_tril`, register-resident `fp32` `S_c` recurrence,
  and BF16 Tensor-Core `tl.dot` contractions).

Why It Was Built & Mathematical Provenance (Option 2.5 / `teamwork_explorer_m1_3/handoff.md`):
- Both kernels expose `torch.library.custom_op` + `register_fake` + `register_autograd` (`<= 8` args)
  for zero Dynamo graph breaks (`TORCH_LOGS="graph_breaks"`) and automatically dispatch to
  `exp`/`softmax`/`relu`-free eager PyTorch fallbacks when `StrictQuantumDispatchMode` is active.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
    from triton.runtime.errors import OutOfResources

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False
    OutOfResources = RuntimeError  # type: ignore[misc, assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with Option 2.5 Purified Rank-r Highway Design Spec
# ==============================================================================
OP25_TRITON_ATTN_EPS_NORM: float = 1.0e-7
OP25_TRITON_ATTN_EPS_RAMP: float = 1.0e-3
OP25_TRITON_ATTN_EPS_SELF: float = 1.0e-4
OP25_TRITON_MIN_BLOCK: int = 16
OP25_TRITON_FWD_BLOCK_M: int = 64
OP25_TRITON_FWD_BLOCK_N: int = 32
OP25_TRITON_BWD_BLOCK_M: int = 32
OP25_TRITON_BWD_BLOCK_N: int = 32
OP25_TRITON_EAGER_CHUNK: int = 256
OP25_GDN_CHUNK_SIZE: int = 64
OP25_GDN_BLOCK_SUB: int = 16
OP25_GDN_LOG_FLOOR: float = 1.0e-12

_OP25_TILE_CACHE: dict[tuple[int, int, int, int, bool, bool, int], tuple[int, int, int, int]] = {}


@dataclass(frozen=True)
class Op25TracelessAttnConfig:
    """Configuration for `op25_traceless_born_attn` (`<= 8` fields, Rule 2)."""

    use_relu_sq: bool = False
    ramp_power: int = 2
    eps_self: float = OP25_TRITON_ATTN_EPS_SELF
    eps_ramp: float = OP25_TRITON_ATTN_EPS_RAMP
    eps_norm: float = OP25_TRITON_ATTN_EPS_NORM
    use_triton: bool = True
    query_chunk_size: int = OP25_TRITON_EAGER_CHUNK


@dataclass(frozen=True)
class Op25GDNConfig:
    """Configuration for `op25_gdn_chunk64` (`<= 8` fields, Rule 2)."""

    chunk_size: int = OP25_GDN_CHUNK_SIZE
    use_triton: bool = True


def _is_dispatch_active() -> bool:
    return (not torch.compiler.is_compiling()) and (torch._C._len_torch_dispatch_stack() > 0)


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
    def _op25_traceless_born_fwd_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, tau_h_ptr, out_re_ptr, out_im_ptr, denom_ptr,
        h_num: int, seq_t: int, d_h: int, inv_dk: float,
        eps_self: float, eps_ramp: float, eps_norm: float,
        USE_RELU_SQ: tl.constexpr, RAMP_POWER: tl.constexpr, HAS_DOC_IDS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_m, pid_b, pid_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m, mask_d = offs_m < seq_t, offs_d < d_h
        mask_md = mask_m[:, None] & mask_d[None, :]
        bh_idx = pid_b * h_num + pid_h
        bh_base = bh_idx * seq_t * d_h
        q_ptrs = bh_base + offs_m[:, None] * d_h + offs_d[None, :]
        qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0)
        qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
        dot_dtype = qr.dtype
        tau_h = tl.load(tau_h_ptr + pid_h).to(tl.float32)
        beta_h = tl.load(tau_h_ptr + h_num + pid_h).to(tl.float32)
        doc_base = pid_b * seq_t
        doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m

        acc_re = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        acc_im = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        z_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start_n in range(0, tl.minimum(seq_t, start_m + BLOCK_M), BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_t
            mask_nd = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = bh_base + offs_n[:, None] * d_h + offs_d[None, :]
            kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)

            c_re, c_im = _cplx_dot_abh(qr, qi, kr, ki)
            u_ex = beta_h * (c_re * c_re + c_im * c_im - inv_dk - tau_h)
            r = tl.maximum(u_ex, 0.0) if USE_RELU_SQ else 0.5 * (u_ex + tl.sqrt(u_ex * u_ex + eps_ramp * eps_ramp))
            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            if HAS_DOC_IDS:
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2)
                valid = valid & (doc_m[:, None] == doc_n[None, :])
            is_self = (offs_m[:, None] == offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]
            u = tl.where(valid, (r * r * r if RAMP_POWER == 3 else r * r), 0.0) + tl.where(is_self, eps_self, 0.0)
            z_acc += tl.sum(u, axis=1)
            u_d = u.to(dot_dtype)
            acc_re += tl.dot(u_d, vr, input_precision="ieee")
            acc_im += tl.dot(u_d, vi, input_precision="ieee")

        denom = tl.where(z_acc > eps_norm, z_acc, eps_norm)
        inv_d = 1.0 / denom[:, None]
        tl.store(out_re_ptr + q_ptrs, acc_re * inv_d, mask=mask_md)
        tl.store(out_im_ptr + q_ptrs, acc_im * inv_d, mask=mask_md)
        tl.store(denom_ptr + bh_idx * seq_t + offs_m, denom, mask=mask_m)

    @triton.jit
    def _op25_traceless_born_bwd_q_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, go_re_ptr, go_im_ptr, denom_ptr, dot_gw_ptr, tau_h_ptr,
        dq_re_ptr, dq_im_ptr, dtau_part_ptr,
        h_num: int, seq_t: int, d_h: int, grid_m: int, inv_dk: float, eps_ramp: float,
        USE_RELU_SQ: tl.constexpr, RAMP_POWER: tl.constexpr, HAS_DOC_IDS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_m, pid_b, pid_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        start_m = pid_m * BLOCK_M
        offs_m, offs_d = start_m + tl.arange(0, BLOCK_M), tl.arange(0, BLOCK_D)
        mask_m, mask_d = offs_m < seq_t, offs_d < d_h
        mask_md = mask_m[:, None] & mask_d[None, :]
        bh_idx = pid_b * h_num + pid_h
        bh_base = bh_idx * seq_t * d_h
        q_ptrs = bh_base + offs_m[:, None] * d_h + offs_d[None, :]
        qr, qi = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0), tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
        gv_r, gv_i = tl.load(go_re_ptr + q_ptrs, mask=mask_md, other=0.0), tl.load(go_im_ptr + q_ptrs, mask=mask_md, other=0.0)
        dot_dtype = qr.dtype
        tau_h = tl.load(tau_h_ptr + pid_h).to(tl.float32)
        beta_h = tl.load(tau_h_ptr + h_num + pid_h).to(tl.float32)
        row_ptrs = bh_idx * seq_t + offs_m
        inv_denom = 1.0 / tl.load(denom_ptr + row_ptrs, mask=mask_m, other=1.0).to(tl.float32)[:, None]
        dot_gw = tl.load(dot_gw_ptr + row_ptrs, mask=mask_m, other=0.0).to(tl.float32)[:, None]
        doc_base = pid_b * seq_t
        doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m

        dq_r, dq_i = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32), tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        dtau_acc, dbeta_acc = tl.zeros((BLOCK_M,), dtype=tl.float32), tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start_n in range(0, tl.minimum(seq_t, start_m + BLOCK_M), BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_t
            mask_nd = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = bh_base + offs_n[:, None] * d_h + offs_d[None, :]
            kr, ki = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0), tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            vr, vi = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0), tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            c_re, c_im = _cplx_dot_abh(qr, qi, kr, ki)
            diff = c_re * c_re + c_im * c_im - inv_dk - tau_h
            u_ex = beta_h * diff
            if USE_RELU_SQ:
                r = tl.maximum(u_ex, 0.0)
                dw_du = 3.0 * r * r if RAMP_POWER == 3 else 2.0 * r
            else:
                rad = tl.sqrt(u_ex * u_ex + eps_ramp * eps_ramp)
                r = 0.5 * (u_ex + rad)
                dw_du = (3.0 * r * r * r if RAMP_POWER == 3 else 2.0 * r * r) / rad
            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            if HAS_DOC_IDS:
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2)
                valid = valid & (doc_m[:, None] == doc_n[None, :])
            dw = tl.dot(gv_r, tl.trans(vr), input_precision="ieee") + tl.dot(gv_i, tl.trans(vi), input_precision="ieee")
            ds = tl.where(valid, (dw - dot_gw) * inv_denom, 0.0) * dw_du
            dtau_acc -= tl.sum(ds * beta_h, axis=1)
            dbeta_acc += tl.sum(ds * diff, axis=1)
            sc = 2.0 * ds * beta_h
            dc_r, dc_i = (sc * c_re).to(dot_dtype), (sc * c_im).to(dot_dtype)
            dq_r += tl.dot(dc_r, kr, input_precision="ieee") - tl.dot(dc_i, ki, input_precision="ieee")
            dq_i += tl.dot(dc_r, ki, input_precision="ieee") + tl.dot(dc_i, kr, input_precision="ieee")

        out_dt = dq_re_ptr.dtype.element_ty
        tl.store(dq_re_ptr + q_ptrs, dq_r.to(out_dt), mask=mask_md)
        tl.store(dq_im_ptr + q_ptrs, dq_i.to(out_dt), mask=mask_md)
        tl.store(dtau_part_ptr + bh_idx * grid_m + pid_m, tl.sum(dtau_acc, axis=0))
        tl.store(dtau_part_ptr + (tl.num_programs(1) * h_num + bh_idx) * grid_m + pid_m, tl.sum(dbeta_acc, axis=0))

    @triton.jit
    def _op25_traceless_born_bwd_kv_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, go_re_ptr, go_im_ptr, denom_ptr, dot_gw_ptr, tau_h_ptr,
        dk_re_ptr, dk_im_ptr, dv_re_ptr, dv_im_ptr,
        h_num: int, seq_t: int, d_h: int, inv_dk: float, eps_self: float, eps_ramp: float,
        USE_RELU_SQ: tl.constexpr, RAMP_POWER: tl.constexpr, HAS_DOC_IDS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_n, pid_b, pid_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        start_n = pid_n * BLOCK_N
        offs_n, offs_d = start_n + tl.arange(0, BLOCK_N), tl.arange(0, BLOCK_D)
        mask_n, mask_d = offs_n < seq_t, offs_d < d_h
        mask_nd = mask_n[:, None] & mask_d[None, :]
        bh_idx = pid_b * h_num + pid_h
        bh_base = bh_idx * seq_t * d_h
        kv_ptrs = bh_base + offs_n[:, None] * d_h + offs_d[None, :]
        kr, ki = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0), tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
        vr, vi = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0), tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
        dot_dtype = kr.dtype
        tau_h = tl.load(tau_h_ptr + pid_h).to(tl.float32)
        beta_h = tl.load(tau_h_ptr + h_num + pid_h).to(tl.float32)
        doc_base = pid_b * seq_t
        doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n

        dk_r, dk_i = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32), tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv_r, dv_i = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32), tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        for start_m in range((start_n // BLOCK_M) * BLOCK_M, seq_t, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < seq_t
            mask_md = mask_m[:, None] & mask_d[None, :]
            q_ptrs = bh_base + offs_m[:, None] * d_h + offs_d[None, :]
            qr, qi = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0), tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
            gv_r, gv_i = tl.load(go_re_ptr + q_ptrs, mask=mask_md, other=0.0), tl.load(go_im_ptr + q_ptrs, mask=mask_md, other=0.0)
            row_ptrs = bh_idx * seq_t + offs_m
            inv_denom = 1.0 / tl.load(denom_ptr + row_ptrs, mask=mask_m, other=1.0).to(tl.float32)[:, None]
            dot_gw = tl.load(dot_gw_ptr + row_ptrs, mask=mask_m, other=0.0).to(tl.float32)[:, None]

            c_re, c_im = _cplx_dot_abh(qr, qi, kr, ki)
            u_ex = beta_h * (c_re * c_re + c_im * c_im - inv_dk - tau_h)
            if USE_RELU_SQ:
                r = tl.maximum(u_ex, 0.0)
                dw_du = 3.0 * r * r if RAMP_POWER == 3 else 2.0 * r
            else:
                rad = tl.sqrt(u_ex * u_ex + eps_ramp * eps_ramp)
                r = 0.5 * (u_ex + rad)
                dw_du = (3.0 * r * r * r if RAMP_POWER == 3 else 2.0 * r * r) / rad
            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            if HAS_DOC_IDS:
                doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1)
                valid = valid & (doc_m[:, None] == doc_n[None, :])
            is_self = (offs_m[:, None] == offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]

            w_d = ((tl.where(valid, (r * r * r if RAMP_POWER == 3 else r * r), 0.0) + tl.where(is_self, eps_self, 0.0)) * inv_denom).to(dot_dtype)
            dv_r += tl.dot(tl.trans(w_d), gv_r, input_precision="ieee")
            dv_i += tl.dot(tl.trans(w_d), gv_i, input_precision="ieee")

            dw = tl.dot(gv_r, tl.trans(vr), input_precision="ieee") + tl.dot(gv_i, tl.trans(vi), input_precision="ieee")
            sc = 2.0 * beta_h * tl.where(valid, (dw - dot_gw) * inv_denom, 0.0) * dw_du
            dc_r, dc_i = (sc * c_re).to(dot_dtype), (sc * c_im).to(dot_dtype)
            dk_r += tl.dot(tl.trans(dc_r), qr, input_precision="ieee") + tl.dot(tl.trans(dc_i), qi, input_precision="ieee")
            dk_i += tl.dot(tl.trans(dc_r), qi, input_precision="ieee") - tl.dot(tl.trans(dc_i), qr, input_precision="ieee")

        out_dt = dk_re_ptr.dtype.element_ty
        tl.store(dk_re_ptr + kv_ptrs, dk_r.to(out_dt), mask=mask_nd)
        tl.store(dk_im_ptr + kv_ptrs, dk_i.to(out_dt), mask=mask_nd)
        tl.store(dv_re_ptr + kv_ptrs, dv_r.to(out_dt), mask=mask_nd)
        tl.store(dv_im_ptr + kv_ptrs, dv_i.to(out_dt), mask=mask_nd)

    @triton.jit
    def _mul_combine(a, b):
        return a * b

    @triton.jit
    def _op25_gdn_chunk_decay(lam):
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
    def _op25_gdn_build_l_kernel(k_re_ptr, k_im_ptr, lam_ptr, beta_ptr, l_re_ptr, l_im_ptr):
        pid = tl.program_id(0)
        offs = tl.arange(0, 64)
        mat_ptrs, vec_ptrs = pid * 4096 + offs[:, None] * 64 + offs[None, :], pid * 64 + offs
        kr, ki = tl.load(k_re_ptr + mat_ptrs), tl.load(k_im_ptr + mat_ptrs)
        lam, beta = tl.load(lam_ptr + vec_ptrs).to(tl.float32), tl.load(beta_ptr + vec_ptrs).to(tl.float32)
        _, _, _, gamma_mat = _op25_gdn_chunk_decay(lam)
        kk_re, kk_im = _cplx_dot_asbt(kr, ki, kr, ki)
        scale_l = tl.where(offs[:, None] > offs[None, :], beta[:, None] * gamma_mat, 0.0)
        tl.store(l_re_ptr + mat_ptrs, kk_re * scale_l)
        tl.store(l_im_ptr + mat_ptrs, kk_im * scale_l)

    @triton.jit
    def _op25_gdn_solve_diag16_kernel(l_re_ptr, l_im_ptr, twy_re_ptr, twy_im_ptr):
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
            lr_vec, li_vec = tl.sum(tl.where(mask_row, l_r, 0.0), axis=0), tl.sum(tl.where(mask_row, l_i, 0.0), axis=0)
            mask_lt = (r_idx < row)[:, None]
            ur = -tl.sum(tl.where(mask_lt, lr_vec[:, None] * t_r - li_vec[:, None] * t_i, 0.0), axis=0)
            ui = -tl.sum(tl.where(mask_lt, lr_vec[:, None] * t_i + li_vec[:, None] * t_r, 0.0), axis=0)
            t_r, t_i = tl.where(mask_row, ur[None, :] + (r_idx[None, :] == row), t_r), tl.where(mask_row, ui[None, :], t_i)
        tl.store(twy_re_ptr + ptrs, t_r)
        tl.store(twy_im_ptr + ptrs, t_i)

    @triton.jit
    def _op25_gdn_merge_tril_kernel(l_re_ptr, l_im_ptr, twy_re_ptr, twy_im_ptr):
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
    def _op25_gdn_fwd_uw_kernel(
        k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr, lam_ptr, beta_ptr, gamma_ptr,
        twy_re_ptr, twy_im_ptr, u_re_ptr, u_im_ptr, w_re_ptr, w_im_ptr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, 64)
        mat_ptrs, vec_ptrs = pid * 4096 + offs[:, None] * 64 + offs[None, :], pid * 64 + offs
        kr, ki = tl.load(k_re_ptr + mat_ptrs), tl.load(k_im_ptr + mat_ptrs)
        vr, vi = tl.load(v_re_ptr + mat_ptrs), tl.load(v_im_ptr + mat_ptrs)
        dt = kr.dtype
        twy_r, twy_i = tl.load(twy_re_ptr + mat_ptrs).to(dt), tl.load(twy_im_ptr + mat_ptrs).to(dt)
        lam, beta, gam = tl.load(lam_ptr + vec_ptrs).to(tl.float32), tl.load(beta_ptr + vec_ptrs).to(tl.float32), tl.load(gamma_ptr + vec_ptrs).to(tl.float32)
        delta, _, _, _ = _op25_gdn_chunk_decay(lam)

        vg_r, vg_i = (vr.to(tl.float32) * gam[:, None]).to(dt), (vi.to(tl.float32) * gam[:, None]).to(dt)
        bd = (beta * delta)[:, None]
        kb_r, kb_i = (kr.to(tl.float32) * bd).to(dt), (-ki.to(tl.float32) * bd).to(dt)
        ur, ui = _cplx_dot_ab(twy_r, twy_i, vg_r, vg_i)
        wr, wi = _cplx_dot_ab(twy_r, twy_i, kb_r, kb_i)
        tl.store(u_re_ptr + mat_ptrs, ur.to(u_re_ptr.dtype.element_ty))
        tl.store(u_im_ptr + mat_ptrs, ui.to(u_im_ptr.dtype.element_ty))
        tl.store(w_re_ptr + mat_ptrs, wr.to(w_re_ptr.dtype.element_ty))
        tl.store(w_im_ptr + mat_ptrs, wi.to(w_im_ptr.dtype.element_ty))

    @triton.jit
    def _op25_gdn_fwd_h_kernel(
        k_re_ptr, k_im_ptr, lam_ptr, u_re_ptr, u_im_ptr, w_re_ptr, w_im_ptr,
        h_re_ptr, h_im_ptr, ut_re_ptr, ut_im_ptr, n_chunks: int,
    ):
        bh = tl.program_id(0)
        offs = tl.arange(0, 64)
        s_re, s_im = tl.zeros((64, 64), dtype=tl.float32), tl.zeros((64, 64), dtype=tl.float32)
        dt = k_re_ptr.dtype.element_ty
        out_dt = h_re_ptr.dtype.element_ty
        for c in range(n_chunks):
            cid = bh * n_chunks + c
            mat_ptrs, vec_ptrs = cid * 4096 + offs[:, None] * 64 + offs[None, :], cid * 64 + offs
            tl.store(h_re_ptr + mat_ptrs, s_re.to(out_dt))
            tl.store(h_im_ptr + mat_ptrs, s_im.to(out_dt))
            ws_r, ws_i = _cplx_dot_ab(tl.load(w_re_ptr + mat_ptrs), tl.load(w_im_ptr + mat_ptrs), s_re.to(dt), s_im.to(dt))
            ut_r, ut_i = tl.load(u_re_ptr + mat_ptrs).to(tl.float32) - ws_r, tl.load(u_im_ptr + mat_ptrs).to(tl.float32) - ws_i
            tl.store(ut_re_ptr + mat_ptrs, ut_r.to(out_dt))
            tl.store(ut_im_ptr + mat_ptrs, ut_i.to(out_dt))
            _, zeta, alpha, _ = _op25_gdn_chunk_decay(tl.load(lam_ptr + vec_ptrs).to(tl.float32))
            krt = tl.trans((tl.load(k_re_ptr + mat_ptrs).to(tl.float32) * zeta[:, None]).to(dt))
            kit = tl.trans((tl.load(k_im_ptr + mat_ptrs).to(tl.float32) * zeta[:, None]).to(dt))
            ku_r, ku_i = _cplx_dot_ab(krt, kit, ut_r.to(dt), ut_i.to(dt))
            s_re, s_im = alpha * s_re + ku_r, alpha * s_im + ku_i

    @triton.jit
    def _op25_gdn_fwd_o_kernel(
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
        delta, _, _, gamma_mat = _op25_gdn_chunk_decay(tl.load(lam_ptr + vec_ptrs).to(tl.float32))
        qk_re, qk_im = _cplx_dot_asbt(qr, qi, kr, ki)
        qd_r, qd_i = (qr.to(tl.float32) * delta[:, None]).to(dt), (-qi.to(tl.float32) * delta[:, None]).to(dt)
        os_r, os_i = _cplx_dot_ab(qd_r, qd_i, hr, hi)
        oa_r, oa_i = _cplx_dot_ab((qk_re * gamma_mat).to(dt), (qk_im * gamma_mat).to(dt), utr, uti)
        tl.store(o_re_ptr + mat_ptrs, (os_r + oa_r).to(o_re_ptr.dtype.element_ty))
        tl.store(o_im_ptr + mat_ptrs, (os_i + oa_i).to(o_im_ptr.dtype.element_ty))

    @triton.jit
    def _op25_gdn_bwd_a_kernel(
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
        _, _, _, gamma_mat = _op25_gdn_chunk_decay(tl.load(lam_ptr + vec_ptrs).to(tl.float32))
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
    def _op25_gdn_bwd_dh_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, lam_ptr, w_re_ptr, w_im_ptr,
        h_re_ptr, h_im_ptr, do_re_ptr, do_im_ptr, dut_a_re_ptr, dut_a_im_ptr,
        dh_next_re_ptr, dh_next_im_ptr, dut_re_ptr, dut_im_ptr, dalpha_ptr, n_chunks: int,
    ):
        bh = tl.program_id(0)
        offs = tl.arange(0, 64)
        ds_r, ds_i = tl.zeros((64, 64), dtype=tl.float32), tl.zeros((64, 64), dtype=tl.float32)
        dt = q_re_ptr.dtype.element_ty
        out_dt = dh_next_re_ptr.dtype.element_ty
        for step in range(n_chunks):
            c = n_chunks - 1 - step
            cid = bh * n_chunks + c
            mat_ptrs, vec_ptrs = cid * 4096 + offs[:, None] * 64 + offs[None, :], cid * 64 + offs
            tl.store(dh_next_re_ptr + mat_ptrs, ds_r.to(out_dt))
            tl.store(dh_next_im_ptr + mat_ptrs, ds_i.to(out_dt))
            tl.store(dalpha_ptr + cid, tl.sum(ds_r * tl.load(h_re_ptr + mat_ptrs).to(tl.float32) + ds_i * tl.load(h_im_ptr + mat_ptrs).to(tl.float32)))

            delta, zeta, alpha, _ = _op25_gdn_chunk_decay(tl.load(lam_ptr + vec_ptrs).to(tl.float32))
            kr_z = (tl.load(k_re_ptr + mat_ptrs).to(tl.float32) * zeta[:, None]).to(dt)
            ki_z = (-tl.load(k_im_ptr + mat_ptrs).to(tl.float32) * zeta[:, None]).to(dt)
            kds_r, kds_i = _cplx_dot_ab(kr_z, ki_z, ds_r.to(dt), ds_i.to(dt))
            dut_r, dut_i = tl.load(dut_a_re_ptr + mat_ptrs).to(tl.float32) + kds_r, tl.load(dut_a_im_ptr + mat_ptrs).to(tl.float32) + kds_i
            tl.store(dut_re_ptr + mat_ptrs, dut_r.to(out_dt))
            tl.store(dut_im_ptr + mat_ptrs, dut_i.to(out_dt))

            qr_d, qi_d = (tl.load(q_re_ptr + mat_ptrs).to(tl.float32) * delta[:, None]).to(dt), (tl.load(q_im_ptr + mat_ptrs).to(tl.float32) * delta[:, None]).to(dt)
            dor, doi = tl.load(do_re_ptr + mat_ptrs), tl.load(do_im_ptr + mat_ptrs)
            ds_q_r = tl.dot(tl.trans(qr_d), dor, input_precision="ieee") - tl.dot(tl.trans(qi_d), doi, input_precision="ieee")
            ds_q_i = tl.dot(tl.trans(qr_d), doi, input_precision="ieee") + tl.dot(tl.trans(qi_d), dor, input_precision="ieee")
            ds_w_r, ds_w_i = _cplx_dot_ahb(tl.load(w_re_ptr + mat_ptrs), tl.load(w_im_ptr + mat_ptrs), dut_r.to(dt), dut_i.to(dt))
            ds_r, ds_i = alpha * ds_r + ds_q_r - ds_w_r, alpha * ds_i + ds_q_i - ds_w_i

    @triton.jit
    def _op25_gdn_bwd_wy_kernel(
        k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr, lam_ptr, beta_ptr, gamma_ptr,
        twy_re_ptr, twy_im_ptr, u_re_ptr, u_im_ptr, w_re_ptr, w_im_ptr,
        h_re_ptr, h_im_ptr, dut_re_ptr, dut_im_ptr,
        dv_re_ptr, dv_im_ptr, dk_wy_re_ptr, dk_wy_im_ptr,
        dgam_wy_ptr, d_beta_ptr, d_gam_ptr, d_delta_wy_ptr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, 64)
        mat_ptrs, vec_ptrs = pid * 4096 + offs[:, None] * 64 + offs[None, :], pid * 64 + offs
        kr, ki = tl.load(k_re_ptr + mat_ptrs), tl.load(k_im_ptr + mat_ptrs)
        vr, vi = tl.load(v_re_ptr + mat_ptrs), tl.load(v_im_ptr + mat_ptrs)
        dt = kr.dtype
        twy_r, twy_i = tl.load(twy_re_ptr + mat_ptrs).to(dt), tl.load(twy_im_ptr + mat_ptrs).to(dt)
        dut_r, dut_i = tl.load(dut_re_ptr + mat_ptrs), tl.load(dut_im_ptr + mat_ptrs)
        hr, hi = tl.load(h_re_ptr + mat_ptrs), tl.load(h_im_ptr + mat_ptrs)

        dw_r_f, dw_i_f = _cplx_dot_abh(dut_r, dut_i, hr, hi)
        dw_r, dw_i = (-dw_r_f).to(dt), (-dw_i_f).to(dt)
        dvg_r, dvg_i = _cplx_dot_ahb(twy_r, twy_i, dut_r, dut_i)
        dkb_r, dkb_i = _cplx_dot_ahb(twy_r, twy_i, dw_r, dw_i)

        lam, beta, gam = tl.load(lam_ptr + vec_ptrs).to(tl.float32), tl.load(beta_ptr + vec_ptrs).to(tl.float32), tl.load(gamma_ptr + vec_ptrs).to(tl.float32)
        delta, _, _, gamma_mat = _op25_gdn_chunk_decay(lam)
        tl.store(dv_re_ptr + mat_ptrs, (dvg_r * gam[:, None]).to(dv_re_ptr.dtype.element_ty))
        tl.store(dv_im_ptr + mat_ptrs, (dvg_i * gam[:, None]).to(dv_im_ptr.dtype.element_ty))
        tl.store(d_gam_ptr + vec_ptrs, tl.sum(dvg_r * vr.to(tl.float32) + dvg_i * vi.to(tl.float32), axis=1))

        dk_bd_r, dk_bd_i = dkb_r, -dkb_i
        dk_bd_dot_k = tl.sum(dk_bd_r * kr.to(tl.float32) + dk_bd_i * ki.to(tl.float32), axis=1)
        ur, ui = tl.load(u_re_ptr + mat_ptrs), tl.load(u_im_ptr + mat_ptrs)
        wr, wi = tl.load(w_re_ptr + mat_ptrs), tl.load(w_im_ptr + mat_ptrs)
        dl1_r, dl1_i = _cplx_dot_abh(dvg_r.to(dt), dvg_i.to(dt), ur, ui)
        dl2_r, dl2_i = _cplx_dot_abh(dkb_r.to(dt), dkb_i.to(dt), wr, wi)
        mask_lt = offs[:, None] > offs[None, :]
        dl_r, dl_i = tl.where(mask_lt, -(dl1_r + dl2_r), 0.0), tl.where(mask_lt, -(dl1_i + dl2_i), 0.0)

        kk_re, kk_im = _cplx_dot_asbt(kr, ki, kr, ki)
        tl.store(d_beta_ptr + vec_ptrs, dk_bd_dot_k * delta + tl.sum((dl_r * kk_re + dl_i * kk_im) * gamma_mat, axis=1))
        tl.store(d_delta_wy_ptr + vec_ptrs, dk_bd_dot_k * beta)
        tl.store(dgam_wy_ptr + mat_ptrs, beta[:, None] * (dl_r * kk_re + dl_i * kk_im))

        bg = beta[:, None] * gamma_mat
        p_r, p_i = (dl_r * bg).to(dt), (dl_i * bg).to(dt)
        dk_p1_r, dk_p1_i = _cplx_dot_ab(p_r, -p_i, kr, ki)
        dk_p2_r, dk_p2_i = _cplx_dot_ab(tl.trans(p_r), tl.trans(p_i), kr, ki)
        bd = (beta * delta)[:, None]
        tl.store(dk_wy_re_ptr + mat_ptrs, (dk_bd_r * bd + dk_p1_r + dk_p2_r).to(dk_wy_re_ptr.dtype.element_ty))
        tl.store(dk_wy_im_ptr + mat_ptrs, (dk_bd_i * bd + dk_p1_i + dk_p2_i).to(dk_wy_im_ptr.dtype.element_ty))

    @triton.jit
    def _op25_gdn_bwd_final_kernel(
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
        delta, zeta, _, gamma_mat = _op25_gdn_chunk_decay(lam)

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


# ==============================================================================
# Traceless Born Attention Helpers, Custom Ops & Eager Reference
# ==============================================================================
def _select_op25_attn_tiles(seq_t: int, block_d: int, is_bwd: bool) -> tuple[int, int, int, int]:
    cap_m, cap_n, nw, ns = (
        (OP25_TRITON_BWD_BLOCK_M, OP25_TRITON_BWD_BLOCK_N, 4, 2)
        if is_bwd
        else (OP25_TRITON_FWD_BLOCK_M, OP25_TRITON_FWD_BLOCK_N, 4, 2)
    )
    if block_d >= 128 and is_bwd:
        ns = 1
    bm = min(cap_m, max(OP25_TRITON_MIN_BLOCK, triton.next_power_of_2(seq_t)))
    bn = min(cap_n, max(OP25_TRITON_MIN_BLOCK, triton.next_power_of_2(seq_t)))
    return bm, bn, nw, ns


def _launch_op25_attn_with_fallback(
    kernel: Any, grid_fn: Any, args: tuple[Any, ...], kwargs: dict[str, Any], warps: int, stages: int
) -> tuple[int, int]:
    key = (
        id(kernel), int(kwargs["BLOCK_D"]), int(kwargs["BLOCK_M"]), int(kwargs["BLOCK_N"]),
        bool(kwargs.get("HAS_DOC_IDS", False)), bool(kwargs.get("USE_RELU_SQ", False)), int(kwargs.get("RAMP_POWER", 2)),
    )
    cached = _OP25_TILE_CACHE.get(key)
    if cached is not None:
        bm, bn, nw, ns = cached
        kernel[grid_fn(bm, bn)](*args, **{**kwargs, "BLOCK_M": bm, "BLOCK_N": bn, "num_warps": nw, "num_stages": ns})
        return bm, bn
    attempts = (
        (kwargs["BLOCK_M"], kwargs["BLOCK_N"], warps, stages),
        (min(32, kwargs["BLOCK_M"]), min(32, kwargs["BLOCK_N"]), 4, 1),
        (OP25_TRITON_MIN_BLOCK, OP25_TRITON_MIN_BLOCK, 4, 1),
    )
    last_exc: Exception | None = None
    for bm, bn, nw, ns in attempts:
        try:
            kernel[grid_fn(bm, bn)](*args, **{**kwargs, "BLOCK_M": bm, "BLOCK_N": bn, "num_warps": nw, "num_stages": ns})
            _OP25_TILE_CACHE[key] = (bm, bn, nw, ns)
            return bm, bn
        except OutOfResources as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


@torch.library.custom_op("qdlblocks::op25_traceless_born_fwd", mutates_args=())
def _op25_traceless_born_fwd_op(
    q_ri: Tensor, k_ri: Tensor, v_ri: Tensor, doc_ids: Tensor,
    tau_h: Tensor, attn_mode: int, eps_self: float,
) -> tuple[Tensor, Tensor]:
    """Triton forward custom op returning `(out_ri_fp32, denom)` (`7` args <= 8, 0 graph breaks)."""
    _, b_sz, h_num, seq_t, d_h = q_ri.shape
    work_dt = torch.bfloat16 if (q_ri.is_cuda and (q_ri.dtype == torch.bfloat16 or torch.is_autocast_enabled())) else q_ri.dtype
    q_c, k_c, v_c = q_ri.to(work_dt).contiguous(), k_ri.to(work_dt).contiguous(), v_ri.to(work_dt).contiguous()
    tau_c = (tau_h.float() if tau_h.ndim == 2 else torch.stack((tau_h.float(), torch.ones_like(tau_h, dtype=torch.float32)), dim=0)).reshape(-1).contiguous()
    has_doc = doc_ids.numel() > 0
    doc_c = doc_ids.contiguous() if has_doc else q_c
    out_ri = torch.empty(q_c.shape, device=q_ri.device, dtype=torch.float32)
    denom = torch.empty((b_sz * h_num, seq_t), device=q_ri.device, dtype=torch.float32)
    block_d = max(OP25_TRITON_MIN_BLOCK, triton.next_power_of_2(d_h))
    bm, bn, nw, ns = _select_op25_attn_tiles(seq_t, block_d, is_bwd=False)
    _launch_op25_attn_with_fallback(
        _op25_traceless_born_fwd_kernel,
        lambda m_t, _n_t: (triton.cdiv(seq_t, m_t), b_sz, h_num),
        (q_c[0], q_c[1], k_c[0], k_c[1], v_c[0], v_c[1], doc_c, tau_c, out_ri[0], out_ri[1], denom),
        {
            "h_num": h_num, "seq_t": seq_t, "d_h": d_h, "inv_dk": 1.0 / float(d_h),
            "eps_self": float(eps_self), "eps_ramp": OP25_TRITON_ATTN_EPS_RAMP,
            "eps_norm": OP25_TRITON_ATTN_EPS_NORM,
            "USE_RELU_SQ": bool(attn_mode & 1), "RAMP_POWER": (3 if (attn_mode & 2) else 2),
            "HAS_DOC_IDS": has_doc, "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d,
        },
        nw, ns,
    )
    return out_ri, denom


@_op25_traceless_born_fwd_op.register_fake
def _op25_traceless_born_fwd_fake(
    q_ri: Tensor, k_ri: Tensor, v_ri: Tensor, doc_ids: Tensor,
    tau_h: Tensor, attn_mode: int, eps_self: float,
) -> tuple[Tensor, Tensor]:
    _ = (k_ri, v_ri, doc_ids, tau_h, attn_mode, eps_self)
    _, b_sz, h_num, seq_t, _ = q_ri.shape
    return torch.empty(q_ri.shape, device=q_ri.device, dtype=torch.float32), torch.empty(
        (b_sz * h_num, seq_t), device=q_ri.device, dtype=torch.float32
    )


@torch.library.custom_op("qdlblocks::op25_traceless_born_bwd", mutates_args=())
def _op25_traceless_born_bwd_op(
    grad_out_ri: Tensor, q_ri: Tensor, k_ri: Tensor, v_ri: Tensor,
    aux_packed: Tensor, doc_ids: Tensor, attn_mode: int, eps_self: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Triton backward custom op returning `(dq_ri, dk_ri, dv_ri, dtau_beta)` (`8` args <= 8)."""
    _, b_sz, h_num, seq_t, d_h = q_ri.shape
    q_c, k_c, v_c = q_ri.contiguous(), k_ri.contiguous(), v_ri.contiguous()
    go_c = grad_out_ri.to(q_ri.dtype).contiguous()
    den_c, dgw_c = aux_packed[0].float().contiguous(), aux_packed[1].float().contiguous()
    tau_c = aux_packed[2:4, :h_num, 0].float().contiguous()
    has_doc = doc_ids.numel() > 0
    doc_c = doc_ids.contiguous() if has_doc else q_c
    dq_ri, dk_ri, dv_ri = torch.empty_like(q_c), torch.empty_like(k_c), torch.empty_like(v_c)
    block_d = max(OP25_TRITON_MIN_BLOCK, triton.next_power_of_2(d_h))
    bm, bn, nw, ns = _select_op25_attn_tiles(seq_t, block_d, is_bwd=True)
    max_grid_m = triton.cdiv(seq_t, OP25_TRITON_MIN_BLOCK)
    dtau_part = torch.zeros((2, b_sz * h_num, max_grid_m), device=q_ri.device, dtype=torch.float32)

    used_bm, _ = _launch_op25_attn_with_fallback(
        _op25_traceless_born_bwd_q_kernel,
        lambda m_t, _n_t: (triton.cdiv(seq_t, m_t), b_sz, h_num),
        (q_c[0], q_c[1], k_c[0], k_c[1], v_c[0], v_c[1], doc_c, go_c[0], go_c[1],
         den_c, dgw_c, tau_c, dq_ri[0], dq_ri[1], dtau_part),
        {
            "h_num": h_num, "seq_t": seq_t, "d_h": d_h, "grid_m": max_grid_m,
            "inv_dk": 1.0 / float(d_h), "eps_ramp": OP25_TRITON_ATTN_EPS_RAMP,
            "USE_RELU_SQ": bool(attn_mode & 1), "RAMP_POWER": (3 if (attn_mode & 2) else 2),
            "HAS_DOC_IDS": has_doc, "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d,
        },
        nw, ns,
    )
    used_gm = triton.cdiv(seq_t, used_bm)
    dtau_h = dtau_part[:, :, :used_gm].view(2, b_sz, h_num, used_gm).sum(dim=(1, 3))
    _launch_op25_attn_with_fallback(
        _op25_traceless_born_bwd_kv_kernel,
        lambda _m_t, n_t: (triton.cdiv(seq_t, n_t), b_sz, h_num),
        (q_c[0], q_c[1], k_c[0], k_c[1], v_c[0], v_c[1], doc_c, go_c[0], go_c[1],
         den_c, dgw_c, tau_c, dk_ri[0], dk_ri[1], dv_ri[0], dv_ri[1]),
        {
            "h_num": h_num, "seq_t": seq_t, "d_h": d_h, "inv_dk": 1.0 / float(d_h),
            "eps_self": float(eps_self), "eps_ramp": OP25_TRITON_ATTN_EPS_RAMP,
            "USE_RELU_SQ": bool(attn_mode & 1), "RAMP_POWER": (3 if (attn_mode & 2) else 2),
            "HAS_DOC_IDS": has_doc, "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d,
        },
        nw, ns,
    )
    return dq_ri, dk_ri, dv_ri, dtau_h


@_op25_traceless_born_bwd_op.register_fake
def _op25_traceless_born_bwd_fake(
    grad_out_ri: Tensor, q_ri: Tensor, k_ri: Tensor, v_ri: Tensor,
    aux_packed: Tensor, doc_ids: Tensor, attn_mode: int, eps_self: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _ = (grad_out_ri, doc_ids, attn_mode, eps_self)
    return (
        torch.empty_like(q_ri), torch.empty_like(k_ri), torch.empty_like(v_ri),
        torch.empty((2, q_ri.size(2)), device=aux_packed.device, dtype=torch.float32),
    )


def _op25_attn_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]) -> None:
    q_ri, k_ri, v_ri, doc_ids, tau_h, attn_mode, eps_self = inputs
    out_ri, denom = output
    work_dt = torch.bfloat16 if (q_ri.is_cuda and (q_ri.dtype == torch.bfloat16 or torch.is_autocast_enabled())) else q_ri.dtype
    ctx.save_for_backward(q_ri.to(work_dt), k_ri.to(work_dt), v_ri.to(work_dt), out_ri, denom, doc_ids, tau_h)
    ctx.attn_mode, ctx.eps_self = int(attn_mode), float(eps_self)
    ctx.in_dtypes = (q_ri.dtype, k_ri.dtype, v_ri.dtype, tau_h.dtype)


def _op25_attn_backward(ctx: Any, grad_out_ri: Tensor, _grad_denom: Tensor) -> tuple[Any, ...]:
    q_c, k_c, v_c, out_ri, denom, doc_ids, tau_h = ctx.saved_tensors
    q_dt, k_dt, v_dt, tau_dt = ctx.in_dtypes
    _, b_sz, h_num, seq_t, _ = q_c.shape
    dot_gw = (grad_out_ri.float() * out_ri.float()).sum(dim=(0, -1)).reshape(b_sz * h_num, seq_t)
    tb_2d = tau_h.float() if tau_h.ndim == 2 else torch.stack((tau_h.float(), torch.ones_like(tau_h, dtype=torch.float32)), dim=0)
    tau_pad = tb_2d[0].view(1, h_num, 1).expand(b_sz, h_num, seq_t).reshape(b_sz * h_num, seq_t)
    beta_pad = tb_2d[1].view(1, h_num, 1).expand(b_sz, h_num, seq_t).reshape(b_sz * h_num, seq_t)
    dq_ri, dk_ri, dv_ri, dtau = _op25_traceless_born_bwd_op(
        grad_out_ri, q_c, k_c, v_c, torch.stack((denom, dot_gw, tau_pad, beta_pad), dim=0),
        doc_ids, ctx.attn_mode, ctx.eps_self,
    )
    grad_tau = (dtau if tau_h.ndim == 2 else dtau[0]).to(tau_dt) if ctx.needs_input_grad[4] else None
    return dq_ri.to(q_dt), dk_ri.to(k_dt), dv_ri.to(v_dt), None, grad_tau, None, None


_op25_traceless_born_fwd_op.register_autograd(_op25_attn_backward, setup_context=_op25_attn_setup_context)


def _eager_traceless_born_attn(
    q_pair: tuple[Tensor, Tensor], k_pair: tuple[Tensor, Tensor], v_pair: tuple[Tensor, Tensor],
    aux: tuple[Tensor | None, Tensor, Callable[[Tensor], Tensor]], cfg: Op25TracelessAttnConfig,
) -> tuple[Tensor, Tensor]:
    """Exact split-`(re, im)` `fp32`-accumulating reference (`0` `relu` AST, `0` `complex64`)."""
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    doc_ids, tau_h, score_weight_fn = aux
    _, h_num, seq_t, d_h = q_re.shape
    acc_dt = torch.float64 if q_re.dtype == torch.float64 else torch.float32
    tau_v = tau_h[0] if tau_h.ndim == 2 else tau_h
    beta_v = tau_h[1] if tau_h.ndim == 2 else tau_h.new_ones((h_num,))
    inv_dk, tau_4d, beta_4d = 1.0 / float(d_h), tau_v.to(dtype=acc_dt).view(1, h_num, 1, 1), beta_v.to(dtype=acc_dt).view(1, h_num, 1, 1)
    q_chunk = max(1, min(seq_t, int(cfg.query_chunk_size)))
    t_idx = torch.arange(seq_t, device=q_re.device)
    out_r_l, out_i_l = [], []
    for q0 in range(0, seq_t, q_chunk):
        q1 = min(seq_t, q0 + q_chunk)
        qr_c, qi_c = q_re[:, :, q0:q1].to(dtype=acc_dt), q_im[:, :, q0:q1].to(dtype=acc_dt)
        kr_t, ki_t = k_re[:, :, :q1].to(dtype=acc_dt).transpose(-1, -2), k_im[:, :, :q1].to(dtype=acc_dt).transpose(-1, -2)
        vr_c, vi_c = v_re[:, :, :q1].to(dtype=acc_dt), v_im[:, :, :q1].to(dtype=acc_dt)
        c_re = torch.matmul(qr_c, kr_t) + torch.matmul(qi_c, ki_t)
        c_im = torch.matmul(qi_c, kr_t) - torch.matmul(qr_c, ki_t)
        w_unnorm = score_weight_fn(beta_4d * (c_re * c_re + c_im * c_im - inv_dk - tau_4d))
        qp, kp = t_idx[q0:q1].view(1, 1, -1, 1), t_idx[:q1].view(1, 1, 1, -1)
        valid = kp <= qp
        if doc_ids is not None:
            valid = valid & (doc_ids[:, q0:q1].view(-1, 1, q1 - q0, 1) == doc_ids[:, :q1].view(-1, 1, 1, q1))
        u = torch.where(valid, w_unnorm, w_unnorm.new_zeros(())) + float(cfg.eps_self) * (kp == qp).to(dtype=acc_dt)
        raw_d = u.sum(dim=-1, keepdim=True)
        w = u / torch.where(raw_d > float(cfg.eps_norm), raw_d, raw_d.new_full((), float(cfg.eps_norm)))
        out_r_l.append(torch.matmul(w, vr_c))
        out_i_l.append(torch.matmul(w, vi_c))
    return (out_r_l[0], out_i_l[0]) if len(out_r_l) == 1 else (torch.cat(out_r_l, dim=2), torch.cat(out_i_l, dim=2))


def op25_traceless_born_attn(
    q_pair: tuple[Tensor, Tensor], k_pair: tuple[Tensor, Tensor], v_pair: tuple[Tensor, Tensor],
    aux: tuple[Tensor | None, Tensor, Callable[[Tensor], Tensor]], cfg: Op25TracelessAttnConfig | None = None,
) -> tuple[Tensor, Tensor]:
    """Execute zero-graph-break Traceless `alg_ramp`/`ReLU^2` Born attention (`fp32` output, `5` args <= 8)."""
    c = cfg if cfg is not None else Op25TracelessAttnConfig()
    if int(c.ramp_power) not in (2, 3):
        raise ValueError(f"Unsupported ramp_power={c.ramp_power}")
    q_re, q_im = q_pair
    doc_ids, tau_h, _ = aux
    can_triton = HAS_TRITON and bool(c.use_triton) and q_re.is_cuda and q_re.dtype != torch.float64 and (not _is_dispatch_active())
    if not can_triton:
        return _eager_traceless_born_attn(q_pair, k_pair, v_pair, aux, c)
    doc_t = doc_ids.to(dtype=torch.int32) if doc_ids is not None else q_re.new_empty((0,), dtype=torch.int32)
    attn_mode = int(bool(c.use_relu_sq)) | (2 if int(c.ramp_power) == 3 else 0)
    out_ri, _ = _op25_traceless_born_fwd_op(
        torch.stack((q_re, q_im), dim=0), torch.stack(k_pair, dim=0), torch.stack(v_pair, dim=0),
        doc_t, tau_h.float(), attn_mode, float(c.eps_self),
    )
    return out_ri[0], out_ri[1]


# ==============================================================================
# Chunk-64 WY Gated Kraus-DeltaNet Custom Ops & Eager Reference
# ==============================================================================
def _gdn_to_chunks(t: Tensor, c_sz: int) -> Tensor:
    _, b_sz, h_num, seq_t, d_h = t.shape
    return t.reshape(2, b_sz * h_num * (seq_t // c_sz), c_sz, d_h).contiguous()


@torch.library.custom_op("qdlblocks::op25_gdn_fwd", mutates_args=())
def _op25_gdn_fwd_op(
    q_ri: Tensor, k_ri: Tensor, v_ri: Tensor, gates: Tensor, chunk_size: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Triton chunk-64 WY Gated Kraus-DeltaNet forward (`5` args <= 8, 0 graph breaks)."""
    _, b_sz, h_num, seq_t, d_h = q_ri.shape
    c_sz = int(chunk_size)
    n_c, bh_tot = seq_t // c_sz, b_sz * h_num
    n_tot = bh_tot * n_c
    work_dt = torch.bfloat16 if q_ri.is_cuda else q_ri.dtype

    q_c, k_c, v_c = _gdn_to_chunks(q_ri.to(work_dt), c_sz), _gdn_to_chunks(k_ri.to(work_dt), c_sz), _gdn_to_chunks(v_ri.to(work_dt), c_sz)
    g_c = gates.float().reshape(3, n_tot, c_sz).contiguous()
    lam_c, beta_c, gamma_c = g_c[0], g_c[1], g_c[2]

    l_re = torch.empty((n_tot, c_sz, c_sz), device=q_ri.device, dtype=torch.float32)
    l_im = torch.empty((n_tot, c_sz, c_sz), device=q_ri.device, dtype=torch.float32)
    _op25_gdn_build_l_kernel[(n_tot,)](k_c[0], k_c[1], lam_c, beta_c, l_re, l_im, num_warps=4, num_stages=1)

    twy_ri = torch.zeros((2, n_tot, c_sz, c_sz), device=q_ri.device, dtype=torch.float32)
    _op25_gdn_solve_diag16_kernel[(n_tot * 4,)](l_re, l_im, twy_ri[0], twy_ri[1], num_warps=4, num_stages=1)
    _op25_gdn_merge_tril_kernel[(n_tot,)](l_re, l_im, twy_ri[0], twy_ri[1], num_warps=4, num_stages=1)
    del l_re, l_im

    uw_ri = torch.empty((4, n_tot, c_sz, d_h), device=q_ri.device, dtype=work_dt)
    _op25_gdn_fwd_uw_kernel[(n_tot,)](
        k_c[0], k_c[1], v_c[0], v_c[1], lam_c, beta_c, gamma_c,
        twy_ri[0], twy_ri[1], uw_ri[0], uw_ri[1], uw_ri[2], uw_ri[3], num_warps=4, num_stages=1,
    )

    h_ri = torch.empty((2, n_tot, d_h, d_h), device=q_ri.device, dtype=work_dt)
    ut_ri = torch.empty((2, n_tot, c_sz, d_h), device=q_ri.device, dtype=work_dt)
    _op25_gdn_fwd_h_kernel[(bh_tot,)](
        k_c[0], k_c[1], lam_c, uw_ri[0], uw_ri[1], uw_ri[2], uw_ri[3],
        h_ri[0], h_ri[1], ut_ri[0], ut_ri[1], n_chunks=n_c, num_warps=4, num_stages=1,
    )

    o_c = torch.empty((2, n_tot, c_sz, d_h), device=q_ri.device, dtype=work_dt)
    _op25_gdn_fwd_o_kernel[(n_tot,)](
        q_c[0], q_c[1], k_c[0], k_c[1], lam_c, h_ri[0], h_ri[1], ut_ri[0], ut_ri[1],
        o_c[0], o_c[1], num_warps=4, num_stages=1,
    )
    return o_c.reshape(2, b_sz, h_num, seq_t, d_h), torch.cat((h_ri, ut_ri, uw_ri), dim=0), twy_ri


@_op25_gdn_fwd_op.register_fake
def _op25_gdn_fwd_fake(
    q_ri: Tensor, k_ri: Tensor, v_ri: Tensor, gates: Tensor, chunk_size: int
) -> tuple[Tensor, Tensor, Tensor]:
    _ = (k_ri, v_ri, gates)
    _, b_sz, h_num, seq_t, d_h = q_ri.shape
    c_sz = int(chunk_size)
    n_tot = b_sz * h_num * (seq_t // c_sz)
    work_dt = torch.bfloat16 if q_ri.device.type == "cuda" else q_ri.dtype
    return (
        torch.empty_like(q_ri, dtype=work_dt),
        torch.empty((8, n_tot, c_sz, d_h), device=q_ri.device, dtype=work_dt),
        torch.empty((2, n_tot, c_sz, c_sz), device=q_ri.device, dtype=torch.float32),
    )


@torch.library.custom_op("qdlblocks::op25_gdn_bwd", mutates_args=())
def _op25_gdn_bwd_op(
    grad_o_ri: Tensor, q_ri: Tensor, k_ri: Tensor, v_ri: Tensor,
    gates: Tensor, saved_hu: Tensor, twy_ri: Tensor, chunk_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Triton chunk-64 WY Gated Kraus-DeltaNet backward (`8` args <= 8)."""
    _, b_sz, h_num, seq_t, d_h = q_ri.shape
    c_sz = int(chunk_size)
    n_c, bh_tot = seq_t // c_sz, b_sz * h_num
    n_tot = bh_tot * n_c
    q_c, k_c, v_c = _gdn_to_chunks(q_ri, c_sz), _gdn_to_chunks(k_ri, c_sz), _gdn_to_chunks(v_ri, c_sz)
    do_c = _gdn_to_chunks(grad_o_ri.to(q_ri.dtype), c_sz)
    g_c = gates.float().reshape(3, n_tot, c_sz).contiguous()
    lam_c, beta_c, gamma_c = g_c[0], g_c[1], g_c[2]
    h_ri, ut_ri = saved_hu[0:2].contiguous(), saved_hu[2:4].contiguous()
    u_ri, w_ri = saved_hu[4:6].contiguous(), saved_hu[6:8].contiguous()
    twy_c = twy_ri.contiguous()

    dut_a_ri, dq_a_ri, dk_a_ri = torch.empty_like(ut_ri), torch.empty_like(q_c), torch.empty_like(k_c)
    dgam_a = torch.empty((n_tot, c_sz, c_sz), device=q_ri.device, dtype=torch.float32)
    _op25_gdn_bwd_a_kernel[(n_tot,)](
        q_c[0], q_c[1], k_c[0], k_c[1], lam_c, ut_ri[0], ut_ri[1], do_c[0], do_c[1],
        dut_a_ri[0], dut_a_ri[1], dq_a_ri[0], dq_a_ri[1], dk_a_ri[0], dk_a_ri[1], dgam_a, num_warps=4, num_stages=1,
    )
    dh_next_ri, dut_ri = torch.empty_like(h_ri), torch.empty_like(ut_ri)
    dalpha = torch.empty((n_tot,), device=q_ri.device, dtype=torch.float32)
    _op25_gdn_bwd_dh_kernel[(bh_tot,)](
        q_c[0], q_c[1], k_c[0], k_c[1], lam_c, w_ri[0], w_ri[1], h_ri[0], h_ri[1], do_c[0], do_c[1],
        dut_a_ri[0], dut_a_ri[1], dh_next_ri[0], dh_next_ri[1], dut_ri[0], dut_ri[1], dalpha, n_chunks=n_c, num_warps=4, num_stages=1,
    )
    dv_c, dk_wy_ri = torch.empty_like(v_c), torch.empty_like(k_c)
    dgam_wy = torch.empty((n_tot, c_sz, c_sz), device=q_ri.device, dtype=torch.float32)
    d_beta, d_gam, d_delta_wy = (
        torch.empty((n_tot, c_sz), device=q_ri.device, dtype=torch.float32),
        torch.empty((n_tot, c_sz), device=q_ri.device, dtype=torch.float32),
        torch.empty((n_tot, c_sz), device=q_ri.device, dtype=torch.float32),
    )
    _op25_gdn_bwd_wy_kernel[(n_tot,)](
        k_c[0], k_c[1], v_c[0], v_c[1], lam_c, beta_c, gamma_c, twy_c[0], twy_c[1],
        u_ri[0], u_ri[1], w_ri[0], w_ri[1], h_ri[0], h_ri[1], dut_ri[0], dut_ri[1],
        dv_c[0], dv_c[1], dk_wy_ri[0], dk_wy_ri[1], dgam_wy, d_beta, d_gam, d_delta_wy, num_warps=4, num_stages=1,
    )
    dq_c, dk_c = torch.empty_like(q_c), torch.empty_like(k_c)
    d_lam = torch.empty((n_tot, c_sz), device=q_ri.device, dtype=torch.float32)
    _op25_gdn_bwd_final_kernel[(n_tot,)](
        q_c[0], q_c[1], k_c[0], k_c[1], lam_c, ut_ri[0], ut_ri[1], h_ri[0], h_ri[1],
        do_c[0], do_c[1], dh_next_ri[0], dh_next_ri[1], dq_a_ri[0], dq_a_ri[1], dk_a_ri[0], dk_a_ri[1],
        dk_wy_ri[0], dk_wy_ri[1], dgam_a, dgam_wy, d_delta_wy, dalpha, dq_c[0], dq_c[1], dk_c[0], dk_c[1], d_lam,
        num_warps=4, num_stages=1,
    )
    dgates = torch.stack((d_lam, d_beta, d_gam), dim=0).reshape(3, b_sz, h_num, seq_t)
    return dq_c.reshape(2, b_sz, h_num, seq_t, d_h), dk_c.reshape(2, b_sz, h_num, seq_t, d_h), dv_c.reshape(2, b_sz, h_num, seq_t, d_h), dgates


@_op25_gdn_bwd_op.register_fake
def _op25_gdn_bwd_fake(
    grad_o_ri: Tensor, q_ri: Tensor, k_ri: Tensor, v_ri: Tensor,
    gates: Tensor, saved_hu: Tensor, twy_ri: Tensor, chunk_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _ = (grad_o_ri, saved_hu, twy_ri, chunk_size)
    return torch.empty_like(q_ri), torch.empty_like(k_ri), torch.empty_like(v_ri), torch.empty_like(gates, dtype=torch.float32)


def _op25_gdn_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor]) -> None:
    q_ri, k_ri, v_ri, gates, chunk_size = inputs
    _, saved_hu, twy_ri = output
    work_dt = torch.bfloat16 if q_ri.is_cuda else q_ri.dtype
    ctx.save_for_backward(q_ri.to(work_dt), k_ri.to(work_dt), v_ri.to(work_dt), gates.float(), saved_hu, twy_ri)
    ctx.chunk_size = int(chunk_size)
    ctx.in_dtypes = (q_ri.dtype, k_ri.dtype, v_ri.dtype, gates.dtype)


def _op25_gdn_backward(ctx: Any, grad_o_ri: Tensor, _g_hu: Tensor, _g_twy: Tensor) -> tuple[Any, ...]:
    q_c, k_c, v_c, gates, saved_hu, twy_ri = ctx.saved_tensors
    q_dt, k_dt, v_dt, g_dt = ctx.in_dtypes
    dq, dk, dv, dgates = _op25_gdn_bwd_op(grad_o_ri, q_c, k_c, v_c, gates, saved_hu, twy_ri, ctx.chunk_size)
    return dq.to(q_dt), dk.to(k_dt), dv.to(v_dt), dgates.to(g_dt), None


_op25_gdn_fwd_op.register_autograd(_op25_gdn_backward, setup_context=_op25_gdn_setup_context)


def _eager_chunk_decay_exp_free(lam_c: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Division-free, `exp`-free 6-step `fp32` doubling product for chunk-local `(delta, zeta, alpha, Gamma)`."""
    n_tot, c_sz = lam_c.shape
    off = torch.arange(c_sz, device=lam_c.device)
    bits = [lam_c]
    for b in range(1, 6):
        sh = 1 << (b - 1)
        prev = bits[-1]
        shifted = torch.cat((torch.ones((n_tot, sh), device=lam_c.device, dtype=torch.float32), prev[:, :-sh]), dim=1)
        bits.append(prev * shifted)
    d_idx = off[:, None] - off[None, :]
    gamma_out = torch.ones((n_tot, c_sz, c_sz), device=lam_c.device, dtype=torch.float32)
    cur_t = off[:, None].expand(c_sz, c_sz)
    for b in range(5, -1, -1):
        bit_val = 1 << b
        has_bit = (d_idx >= bit_val) & ((d_idx & bit_val) != 0)
        safe_t = torch.where(has_bit, cur_t, 0)
        gathered = bits[b].gather(1, safe_t.reshape(1, -1).expand(n_tot, -1)).reshape(n_tot, c_sz, c_sz)
        gamma_out = torch.where(has_bit.unsqueeze(0), gamma_out * gathered, gamma_out)
        cur_t = torch.where(has_bit, cur_t - bit_val, cur_t)
    gamma_out = torch.where((d_idx >= 0).unsqueeze(0), gamma_out, 0.0)
    delta = gamma_out[:, :, 0] * lam_c[:, :1]
    return delta, gamma_out[:, -1, :], delta[:, -1], gamma_out


def _eager_op25_gdn_chunk64(
    q_pair: tuple[Tensor, Tensor], k_pair: tuple[Tensor, Tensor], v_pair: tuple[Tensor, Tensor],
    gates: Tensor, chunk_size: int = OP25_GDN_CHUNK_SIZE,
) -> tuple[Tensor, Tensor]:
    """Exact `exp`-free, `complex64`-free Chunk-64 WY Gated Kraus-DeltaNet reference in `fp32`."""
    q_re, q_im = q_pair[0].float(), q_pair[1].float()
    k_re, k_im = k_pair[0].float(), k_pair[1].float()
    v_re, v_im = v_pair[0].float(), v_pair[1].float()
    b_sz, h_num, seq_t, d_h = q_re.shape
    c_sz = int(chunk_size)
    n_c, bh_tot = seq_t // c_sz, b_sz * h_num
    n_tot = bh_tot * n_c

    qc_r, qc_i = q_re.reshape(bh_tot, n_c, c_sz, d_h), q_im.reshape(bh_tot, n_c, c_sz, d_h)
    kc_r, kc_i = k_re.reshape(bh_tot, n_c, c_sz, d_h), k_im.reshape(bh_tot, n_c, c_sz, d_h)
    vc_r, vc_i = v_re.reshape(bh_tot, n_c, c_sz, d_h), v_im.reshape(bh_tot, n_c, c_sz, d_h)
    g_c = gates.float().reshape(3, n_tot, c_sz)
    delta, zeta, alpha, gamma_mat = _eager_chunk_decay_exp_free(g_c[0])
    delta, zeta = delta.reshape(bh_tot, n_c, c_sz), zeta.reshape(bh_tot, n_c, c_sz)
    alpha, gamma_mat = alpha.reshape(bh_tot, n_c), gamma_mat.reshape(bh_tot, n_c, c_sz, c_sz)
    beta_c, gam_c = g_c[1].reshape(bh_tot, n_c, c_sz), g_c[2].reshape(bh_tot, n_c, c_sz)

    eye_c = torch.eye(c_sz, device=q_re.device, dtype=torch.float32)
    off = torch.arange(c_sz, device=q_re.device)
    kk_r = torch.matmul(kc_r, kc_r.transpose(-2, -1)) + torch.matmul(kc_i, kc_i.transpose(-2, -1))
    kk_i = torch.matmul(kc_r, kc_i.transpose(-2, -1)) - torch.matmul(kc_i, kc_r.transpose(-2, -1))
    sc_l = beta_c.unsqueeze(-1) * gamma_mat * (off[:, None] > off[None, :]).to(torch.float32)
    l_r, l_i = kk_r * sc_l, kk_i * sc_l

    top, bot = torch.cat((eye_c + l_r, -l_i), dim=-1), torch.cat((l_i, eye_c + l_r), dim=-1)
    eye_2c = torch.eye(2 * c_sz, device=q_re.device, dtype=torch.float32)
    twy_2c = torch.linalg.solve(torch.cat((top, bot), dim=-2), eye_2c.expand(bh_tot, n_c, 2 * c_sz, 2 * c_sz))
    twy_r, twy_i = twy_2c[:, :, :c_sz, :c_sz], twy_2c[:, :, c_sz:, :c_sz]

    vg_r, vg_i = vc_r * gam_c.unsqueeze(-1), vc_i * gam_c.unsqueeze(-1)
    bd = (beta_c * delta).unsqueeze(-1)
    kb_r, kb_i = kc_r * bd, -kc_i * bd
    u_r, u_i = torch.matmul(twy_r, vg_r) - torch.matmul(twy_i, vg_i), torch.matmul(twy_r, vg_i) + torch.matmul(twy_i, vg_r)
    w_r, w_i = torch.matmul(twy_r, kb_r) - torch.matmul(twy_i, kb_i), torch.matmul(twy_r, kb_i) + torch.matmul(twy_i, kb_r)
    qk_r = torch.matmul(qc_r, kc_r.transpose(-2, -1)) + torch.matmul(qc_i, kc_i.transpose(-2, -1))
    qk_i = torch.matmul(qc_r, kc_i.transpose(-2, -1)) - torch.matmul(qc_i, kc_r.transpose(-2, -1))
    a_r, a_i = qk_r * gamma_mat, qk_i * gamma_mat

    s_r = torch.zeros((bh_tot, d_h, d_h), device=q_re.device, dtype=torch.float32)
    s_i = torch.zeros((bh_tot, d_h, d_h), device=q_re.device, dtype=torch.float32)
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

    return torch.stack(o_r_list, dim=1).reshape(b_sz, h_num, seq_t, d_h), torch.stack(o_i_list, dim=1).reshape(b_sz, h_num, seq_t, d_h)


def op25_gdn_chunk64(
    q_pair: tuple[Tensor, Tensor], k_pair: tuple[Tensor, Tensor], v_pair: tuple[Tensor, Tensor],
    gates: Tensor, cfg: Op25GDNConfig | None = None,
) -> tuple[Tensor, Tensor]:
    """Execute zero-graph-break Chunk-64 WY Gated Kraus-DeltaNet (`5` args <= 8)."""
    c = cfg if cfg is not None else Op25GDNConfig()
    c_sz = int(c.chunk_size)
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    seq_t = q_re.size(2)
    pad = (c_sz - (seq_t % c_sz)) % c_sz
    if pad > 0:
        q_re, q_im = torch.nn.functional.pad(q_re, (0, 0, 0, pad)), torch.nn.functional.pad(q_im, (0, 0, 0, pad))
        k_re, k_im = torch.nn.functional.pad(k_re, (0, 0, 0, pad)), torch.nn.functional.pad(k_im, (0, 0, 0, pad))
        v_re, v_im = torch.nn.functional.pad(v_re, (0, 0, 0, pad)), torch.nn.functional.pad(v_im, (0, 0, 0, pad))
        gates = torch.nn.functional.pad(gates, (0, pad))

    can_triton = (
        HAS_TRITON and bool(c.use_triton) and q_re.is_cuda and q_re.dtype != torch.float64
        and q_re.size(-1) == 64 and c_sz == 64 and (not _is_dispatch_active())
    )
    if can_triton:
        o_ri, _, _ = _op25_gdn_fwd_op(
            torch.stack((q_re, q_im), dim=0), torch.stack((k_re, k_im), dim=0),
            torch.stack((v_re, v_im), dim=0), gates, c_sz,
        )
        out_r, out_i = o_ri[0], o_ri[1]
    else:
        out_r, out_i = _eager_op25_gdn_chunk64((q_re, q_im), (k_re, k_im), (v_re, v_im), gates, chunk_size=c_sz)
    return (out_r[:, :, :seq_t, :], out_i[:, :, :seq_t, :]) if pad > 0 else (out_r, out_i)


__all__ = [
    "OP25_GDN_CHUNK_SIZE",
    "OP25_TRITON_ATTN_EPS_NORM",
    "OP25_TRITON_ATTN_EPS_RAMP",
    "OP25_TRITON_ATTN_EPS_SELF",
    "Op25GDNConfig",
    "Op25TracelessAttnConfig",
    "_eager_op25_gdn_chunk64",
    "_eager_traceless_born_attn",
    "op25_gdn_chunk64",
    "op25_traceless_born_attn",
]
