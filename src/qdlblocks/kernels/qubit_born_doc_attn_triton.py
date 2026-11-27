r"""Document-Isolated Sliding-Window Flash `p=2` Complex Born Triton Attention (`Wave 91` / `M3`).

When to Use This Building Block:
- Use `flash_causal_pboson_doc_sw_attn_triton` and `BornDocSWAttnConfig` inside `QuantumConditioningBlock`
  whenever evaluating `<BOS>`-document-isolated, causal sliding-window (`W = 256 / 512`) or global
  (`W = 0`) `p=2` complex Born attention (`u = |<q|k>_C|^4`) in contiguous split `(re, im)` `bfloat16`:
  1. Zero `(B, H, T, T)` HBM allocation in both Triton CUDA and chunked eager CPU/float64 fallbacks.
  2. `<BOS>` document boundary isolation (`HAS_DOC_IDS`) prevents cross-document leakage.
  3. Sliding-window tile-skipping reduces both `fwd`/`bwd_q` and `bwd_kv` from $O(T^2)$ to $O(T \cdot W)$.
  4. `normalize_out=False` (default) preserves vacuum damping `||out||_2 <= 1` and exact non-zero
     gradient `d_vac_floor` in a single reduction with zero extra kernel launches.
  5. `100%` `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`-free and zero `torch.complex64`.

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_112.md` / `Wave 91`):
- Extends `flash_causal_pboson_complex_attn_triton` (`fused_kronecker_mixed_state_kernels.py`) with
  `<BOS>` `doc_ids`, sliding-window `O(T*W)` forward+backward tile skipping, differentiable
  `vac_floor`, and an `8`-arg `autograd.Function.forward` (packing `v_ri` and `doc_meta`).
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
# Synchronized with EXPERIMENT_PLAN_112.md & PROJECT.md
# ==============================================================================
TRITON_DOC_SW_BLOCK_M: int = 64
TRITON_DOC_SW_BLOCK_N: int = 64
TRITON_DOC_SW_MIN_BLOCK: int = 16
TRITON_DOC_SW_LARGE_HEAD_DIM: int = 32
TRITON_DOC_SW_LARGE_HEAD_TILE: int = 32
DEFAULT_BORN_ATTN_EPS: float = 1.0e-6
DEFAULT_EAGER_QUERY_CHUNK_SIZE: int = 256
INV_VNORM_SAFE_FLOOR: float = 1.0e-12


@dataclass(frozen=True)
class BornDocSWAttnConfig:
    """Configuration for `flash_causal_pboson_doc_sw_attn_triton` (`<= 8` fields)."""

    window_size: int = 0
    eps: float = DEFAULT_BORN_ATTN_EPS
    normalize_out: bool = False
    query_chunk_size: int = DEFAULT_EAGER_QUERY_CHUNK_SIZE
    return_p_noclick: bool = False


if HAS_TRITON:

    @triton.jit
    def _flash_causal_pboson_doc_sw_fwd_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, vac_ptr, out_re_ptr, out_im_ptr, denom_ptr, inv_vnorm_ptr,
        h_num: int, seq_t: int, d_h: int, eps: float,
        PREC: tl.constexpr, WINDOW_SIZE: tl.constexpr, HAS_DOC_IDS: tl.constexpr,
        HAS_VAC_FLOOR: tl.constexpr, PER_HEAD_VAC: tl.constexpr, NORMALIZE_OUT: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_b = tl.program_id(1)
        pid_h = tl.program_id(2)

        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < seq_t
        mask_d = offs_d < d_h
        mask_md = mask_m[:, None] & mask_d[None, :]

        bh_idx = pid_b * h_num + pid_h
        bh_base = bh_idx * seq_t * d_h
        q_ptrs = bh_base + offs_m[:, None] * d_h + offs_d[None, :]
        qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
        qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)

        if HAS_DOC_IDS:
            doc_base = pid_b * seq_t
            doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1)

        acc_re = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        acc_im = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        z_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
        max_n = tl.minimum(seq_t, (pid_m + 1) * BLOCK_M)

        for start_n in range(lo_n, max_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_t
            mask_nd = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = bh_base + offs_n[:, None] * d_h + offs_d[None, :]

            kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
            ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
            vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
            vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)

            c_re = tl.dot(qr, tl.trans(kr), input_precision=PREC) + tl.dot(qi, tl.trans(ki), input_precision=PREC)
            c_im = tl.dot(qi, tl.trans(kr), input_precision=PREC) - tl.dot(qr, tl.trans(ki), input_precision=PREC)
            mag_sq = c_re * c_re + c_im * c_im

            valid = (offs_n[None, :] <= offs_m[:, None]) & (mask_m[:, None] & mask_n[None, :])
            if WINDOW_SIZE > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
            if HAS_DOC_IDS:
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2)
                valid = valid & (doc_m[:, None] == doc_n[None, :])

            u = tl.where(valid, mag_sq * mag_sq, 0.0)
            z_acc += tl.sum(u, axis=1)
            acc_re += tl.dot(u, vr, input_precision=PREC)
            acc_im += tl.dot(u, vi, input_precision=PREC)

        if HAS_VAC_FLOOR:
            vac_h = tl.load(vac_ptr + pid_h).to(tl.float32) if PER_HEAD_VAC else tl.load(vac_ptr).to(tl.float32)
        else:
            vac_h = eps

        denom = tl.maximum(z_acc + vac_h, eps)
        vb_re = acc_re / denom[:, None]
        vb_im = acc_im / denom[:, None]

        if NORMALIZE_OUT:
            vnorm_sq = tl.sum(vb_re * vb_re + vb_im * vb_im, axis=1)
            inv_vn = tl.rsqrt(vnorm_sq + eps)
            or_val, oi_val = vb_re * inv_vn[:, None], vb_im * inv_vn[:, None]
        else:
            inv_vn = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
            or_val, oi_val = vb_re, vb_im

        out_dtype = out_re_ptr.dtype.element_ty
        tl.store(out_re_ptr + q_ptrs, or_val.to(out_dtype), mask=mask_md)
        tl.store(out_im_ptr + q_ptrs, oi_val.to(out_dtype), mask=mask_md)

        row_ptrs = bh_idx * seq_t + offs_m
        tl.store(denom_ptr + row_ptrs, denom, mask=mask_m)
        tl.store(inv_vnorm_ptr + row_ptrs, inv_vn, mask=mask_m)

    @triton.jit
    def _flash_causal_pboson_doc_sw_bwd_q_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, g_vb_re_ptr, g_vb_im_ptr, denom_ptr, dot_gw_ptr, dq_re_ptr, dq_im_ptr,
        h_num: int, seq_t: int, d_h: int,
        PREC: tl.constexpr, WINDOW_SIZE: tl.constexpr, HAS_DOC_IDS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_b = tl.program_id(1)
        pid_h = tl.program_id(2)

        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < seq_t
        mask_d = offs_d < d_h
        mask_md = mask_m[:, None] & mask_d[None, :]

        bh_idx = pid_b * h_num + pid_h
        bh_base = bh_idx * seq_t * d_h
        q_ptrs = bh_base + offs_m[:, None] * d_h + offs_d[None, :]
        qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
        qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
        gv_r = tl.load(g_vb_re_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
        gv_i = tl.load(g_vb_im_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
        row_ptrs = bh_idx * seq_t + offs_m
        denom = tl.load(denom_ptr + row_ptrs, mask=mask_m, other=1.0).to(tl.float32)[:, None]
        dot_gw = tl.load(dot_gw_ptr + row_ptrs, mask=mask_m, other=0.0).to(tl.float32)[:, None]

        if HAS_DOC_IDS:
            doc_base = pid_b * seq_t
            doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1)

        dq_r = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        dq_i = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
        max_n = tl.minimum(seq_t, (pid_m + 1) * BLOCK_M)

        for start_n in range(lo_n, max_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_t
            mask_nd = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = bh_base + offs_n[:, None] * d_h + offs_d[None, :]

            kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
            ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
            vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
            vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)

            c_re = tl.dot(qr, tl.trans(kr), input_precision=PREC) + tl.dot(qi, tl.trans(ki), input_precision=PREC)
            c_im = tl.dot(qi, tl.trans(kr), input_precision=PREC) - tl.dot(qr, tl.trans(ki), input_precision=PREC)
            mag_sq = c_re * c_re + c_im * c_im

            valid = (offs_n[None, :] <= offs_m[:, None]) & (mask_m[:, None] & mask_n[None, :])
            if WINDOW_SIZE > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
            if HAS_DOC_IDS:
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2)
                valid = valid & (doc_m[:, None] == doc_n[None, :])

            dw = tl.dot(gv_r, tl.trans(vr), input_precision=PREC) + tl.dot(gv_i, tl.trans(vi), input_precision=PREC)
            du = tl.where(valid, (dw - dot_gw) / denom, 0.0)
            scale = 4.0 * du * mag_sq
            dc_re, dc_im = scale * c_re, scale * c_im

            dq_r += tl.dot(dc_re, kr, input_precision=PREC) - tl.dot(dc_im, ki, input_precision=PREC)
            dq_i += tl.dot(dc_re, ki, input_precision=PREC) + tl.dot(dc_im, kr, input_precision=PREC)

        out_dtype = dq_re_ptr.dtype.element_ty
        tl.store(dq_re_ptr + q_ptrs, dq_r.to(out_dtype), mask=mask_md)
        tl.store(dq_im_ptr + q_ptrs, dq_i.to(out_dtype), mask=mask_md)

    @triton.jit
    def _flash_causal_pboson_doc_sw_bwd_kv_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, g_vb_re_ptr, g_vb_im_ptr, denom_ptr, dot_gw_ptr,
        dk_re_ptr, dk_im_ptr, dv_re_ptr, dv_im_ptr,
        h_num: int, seq_t: int, d_h: int,
        PREC: tl.constexpr, WINDOW_SIZE: tl.constexpr, HAS_DOC_IDS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_b = tl.program_id(1)
        pid_h = tl.program_id(2)

        start_n = pid_n * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_n = offs_n < seq_t
        mask_d = offs_d < d_h
        mask_nd = mask_n[:, None] & mask_d[None, :]

        bh_idx = pid_b * h_num + pid_h
        bh_base = bh_idx * seq_t * d_h
        kv_ptrs = bh_base + offs_n[:, None] * d_h + offs_d[None, :]
        kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
        ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
        vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
        vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)

        if HAS_DOC_IDS:
            doc_base = pid_b * seq_t
            doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2)

        dk_r = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dk_i = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv_r = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv_i = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

        start_m_init = (start_n // BLOCK_M) * BLOCK_M
        max_m = seq_t if WINDOW_SIZE <= 0 else tl.minimum(seq_t, start_n + BLOCK_N + WINDOW_SIZE - 1)

        for start_m in range(start_m_init, max_m, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < seq_t
            mask_md = mask_m[:, None] & mask_d[None, :]
            q_ptrs = bh_base + offs_m[:, None] * d_h + offs_d[None, :]

            qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
            qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
            gv_r = tl.load(g_vb_re_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
            gv_i = tl.load(g_vb_im_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
            row_ptrs = bh_idx * seq_t + offs_m
            denom = tl.load(denom_ptr + row_ptrs, mask=mask_m, other=1.0).to(tl.float32)[:, None]
            dot_gw = tl.load(dot_gw_ptr + row_ptrs, mask=mask_m, other=0.0).to(tl.float32)[:, None]

            c_re = tl.dot(qr, tl.trans(kr), input_precision=PREC) + tl.dot(qi, tl.trans(ki), input_precision=PREC)
            c_im = tl.dot(qi, tl.trans(kr), input_precision=PREC) - tl.dot(qr, tl.trans(ki), input_precision=PREC)
            mag_sq = c_re * c_re + c_im * c_im

            valid = (offs_n[None, :] <= offs_m[:, None]) & (mask_m[:, None] & mask_n[None, :])
            if WINDOW_SIZE > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
            if HAS_DOC_IDS:
                doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1)
                valid = valid & (doc_m[:, None] == doc_n[None, :])

            u = tl.where(valid, mag_sq * mag_sq, 0.0)
            w = u / denom

            dv_r += tl.dot(tl.trans(w), gv_r, input_precision=PREC)
            dv_i += tl.dot(tl.trans(w), gv_i, input_precision=PREC)

            dw = tl.dot(gv_r, tl.trans(vr), input_precision=PREC) + tl.dot(gv_i, tl.trans(vi), input_precision=PREC)
            du = tl.where(valid, (dw - dot_gw) / denom, 0.0)
            scale = 4.0 * du * mag_sq
            dc_re, dc_im = scale * c_re, scale * c_im

            dk_r += tl.dot(tl.trans(dc_re), qr, input_precision=PREC) + tl.dot(tl.trans(dc_im), qi, input_precision=PREC)
            dk_i += tl.dot(tl.trans(dc_re), qi, input_precision=PREC) - tl.dot(tl.trans(dc_im), qr, input_precision=PREC)

        out_dtype = dk_re_ptr.dtype.element_ty
        tl.store(dk_re_ptr + kv_ptrs, dk_r.to(out_dtype), mask=mask_nd)
        tl.store(dk_im_ptr + kv_ptrs, dk_i.to(out_dtype), mask=mask_nd)
        tl.store(dv_re_ptr + kv_ptrs, dv_r.to(out_dtype), mask=mask_nd)
        tl.store(dv_im_ptr + kv_ptrs, dv_i.to(out_dtype), mask=mask_nd)


class _FlashCausalPBosonDocSWAttnFn(torch.autograd.Function):
    """SRAM-tiled `<BOS>` + sliding-window Flash `p=2` Born Attention (`8` args incl. `ctx`, `9` saved)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q_re: Tensor,
        q_im: Tensor,
        k_re: Tensor,
        k_im: Tensor,
        v_ri: Tensor,
        vac_floor: Tensor | None,
        doc_meta: tuple[Any, ...],
    ) -> tuple[Tensor, ...]:
        doc_ids, window_size, eps, normalize_out = doc_meta[:4]
        return_p_noclick = bool(doc_meta[4]) if len(doc_meta) >= 5 else False
        b_sz, h_num, seq_t, d_h = q_re.shape
        bh_tot = b_sz * h_num
        block_d = max(TRITON_DOC_SW_MIN_BLOCK, triton.next_power_of_2(d_h))
        tile_m_cap = TRITON_DOC_SW_LARGE_HEAD_TILE if block_d >= TRITON_DOC_SW_LARGE_HEAD_DIM else TRITON_DOC_SW_BLOCK_M
        tile_n_cap = TRITON_DOC_SW_LARGE_HEAD_TILE if block_d >= TRITON_DOC_SW_LARGE_HEAD_DIM else TRITON_DOC_SW_BLOCK_N
        block_m = min(tile_m_cap, max(TRITON_DOC_SW_MIN_BLOCK, triton.next_power_of_2(seq_t)))
        block_n = min(tile_n_cap, max(TRITON_DOC_SW_MIN_BLOCK, triton.next_power_of_2(seq_t)))

        out_dtype = torch.get_autocast_dtype("cuda") if (q_re.is_cuda and torch.is_autocast_enabled()) else q_re.dtype
        prec = "ieee" if (out_dtype == torch.float32 and not torch.is_autocast_enabled()) else "tf32"

        qr_c, qi_c = q_re.to(dtype=out_dtype).contiguous(), q_im.to(dtype=out_dtype).contiguous()
        kr_c, ki_c = k_re.to(dtype=out_dtype).contiguous(), k_im.to(dtype=out_dtype).contiguous()
        v_ri_c = v_ri.to(dtype=out_dtype).contiguous()

        has_doc_ids = doc_ids is not None
        doc_c = doc_ids.contiguous() if doc_ids is not None else qr_c
        has_vac = vac_floor is not None
        vac_c = vac_floor.float().reshape(-1).contiguous() if vac_floor is not None else qr_c
        per_head_vac = bool(has_vac and vac_c.numel() > 1)

        out_re, out_im = torch.empty_like(qr_c), torch.empty_like(qi_c)
        denom = torch.empty((bh_tot, seq_t), device=q_re.device, dtype=torch.float32)
        inv_vnorm = torch.empty((bh_tot, seq_t), device=q_re.device, dtype=torch.float32)

        grid = (triton.cdiv(seq_t, block_m), b_sz, h_num)
        _flash_causal_pboson_doc_sw_fwd_kernel[grid](
            qr_c, qi_c, kr_c, ki_c, v_ri_c[0], v_ri_c[1],
            doc_c, vac_c, out_re, out_im, denom, inv_vnorm,
            h_num=h_num, seq_t=seq_t, d_h=d_h, eps=float(eps),
            PREC=prec, WINDOW_SIZE=int(window_size), HAS_DOC_IDS=has_doc_ids,
            HAS_VAC_FLOOR=has_vac, PER_HEAD_VAC=per_head_vac, NORMALIZE_OUT=bool(normalize_out),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=block_d,
        )
        ctx.save_for_backward(qr_c, qi_c, kr_c, ki_c, v_ri_c, out_re, out_im, denom, inv_vnorm)
        ctx.doc_ids = doc_c if has_doc_ids else None
        ctx.in_dtypes = (q_re.dtype, k_re.dtype, v_ri.dtype)
        ctx.vac_meta = (
            has_vac,
            vac_floor.numel() if vac_floor is not None else 0,
            tuple(vac_floor.shape) if vac_floor is not None else (),
            vac_floor.dtype if vac_floor is not None else torch.float32,
        )
        ctx.block_meta = (block_m, block_n, block_d, prec, int(window_size), has_doc_ids, bool(normalize_out))
        if return_p_noclick:
            vac_num = (vac_c.view(1, h_num, 1) if per_head_vac else vac_c.view(1, 1, 1)) if has_vac else denom.new_full((1, 1, 1), float(eps))
            p_noclick = (vac_num / denom.view(b_sz, h_num, seq_t)).detach()
            ctx.mark_non_differentiable(p_noclick)
            return out_re, out_im, p_noclick
        return out_re, out_im

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out_re: Tensor,
        grad_out_im: Tensor,
        *unused_grad_extra: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None, None]:
        del unused_grad_extra
        qr_c, qi_c, kr_c, ki_c, v_ri_c, out_re, out_im, denom, inv_vnorm = ctx.saved_tensors
        block_m, block_n, block_d, prec, window_size, has_doc_ids, normalize_out = ctx.block_meta
        has_vac, vac_numel, vac_shape, vac_dtype = ctx.vac_meta
        q_dt, k_dt, v_dt = ctx.in_dtypes
        b_sz, h_num, seq_t, d_h = qr_c.shape

        gor_f, goi_f = grad_out_re.float().contiguous(), grad_out_im.float().contiguous()
        or_f, oi_f = out_re.float(), out_im.float()

        if normalize_out:
            dot_og = (or_f * gor_f + oi_f * goi_f).sum(dim=-1, keepdim=True)
            inv_vn_4d = inv_vnorm.view(b_sz, h_num, seq_t, 1)
            g_vb_re = (inv_vn_4d * (gor_f - dot_og * or_f)).contiguous()
            g_vb_im = (inv_vn_4d * (goi_f - dot_og * oi_f)).contiguous()
            safe_inv = torch.maximum(inv_vnorm.view(b_sz, h_num, seq_t), inv_vnorm.new_tensor(INV_VNORM_SAFE_FLOOR))
            dot_gw_3d = (g_vb_re * or_f + g_vb_im * oi_f).sum(dim=-1) / safe_inv
        else:
            g_vb_re, g_vb_im = gor_f, goi_f
            dot_gw_3d = (g_vb_re * or_f + g_vb_im * oi_f).sum(dim=-1)

        dot_gw = dot_gw_3d.reshape(b_sz * h_num, seq_t).contiguous()
        grad_vac: Tensor | None = None
        if has_vac:
            d_vac_bhm = -(dot_gw_3d / denom.view(b_sz, h_num, seq_t))
            raw_gvac = d_vac_bhm.sum().view(vac_shape) if vac_numel == 1 else d_vac_bhm.sum(dim=(0, 2)).view(vac_shape)
            grad_vac = raw_gvac.to(dtype=vac_dtype)

        doc_ptr = ctx.doc_ids if has_doc_ids else qr_c
        dq_re, dq_im = torch.empty_like(qr_c), torch.empty_like(qi_c)
        dk_re, dk_im = torch.empty_like(kr_c), torch.empty_like(ki_c)
        dv_ri = torch.empty_like(v_ri_c)

        grid_q = (triton.cdiv(seq_t, block_m), b_sz, h_num)
        _flash_causal_pboson_doc_sw_bwd_q_kernel[grid_q](
            qr_c, qi_c, kr_c, ki_c, v_ri_c[0], v_ri_c[1],
            doc_ptr, g_vb_re, g_vb_im, denom, dot_gw, dq_re, dq_im,
            h_num=h_num, seq_t=seq_t, d_h=d_h, PREC=prec,
            WINDOW_SIZE=window_size, HAS_DOC_IDS=has_doc_ids,
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=block_d,
        )

        grid_kv = (triton.cdiv(seq_t, block_n), b_sz, h_num)
        _flash_causal_pboson_doc_sw_bwd_kv_kernel[grid_kv](
            qr_c, qi_c, kr_c, ki_c, v_ri_c[0], v_ri_c[1],
            doc_ptr, g_vb_re, g_vb_im, denom, dot_gw, dk_re, dk_im, dv_ri[0], dv_ri[1],
            h_num=h_num, seq_t=seq_t, d_h=d_h, PREC=prec,
            WINDOW_SIZE=window_size, HAS_DOC_IDS=has_doc_ids,
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=block_d,
        )
        return dq_re.to(dtype=q_dt), dq_im.to(dtype=q_dt), dk_re.to(dtype=k_dt), dk_im.to(dtype=k_dt), dv_ri.to(dtype=v_dt), grad_vac, None


def _eager_causal_pboson_doc_sw_attn(
    q_pair: tuple[Tensor, Tensor],
    k_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    doc_ids: Tensor | None = None,
    vac_floor: Tensor | None = None,
    cfg: BornDocSWAttnConfig | None = None,
) -> tuple[Tensor, ...]:
    """Query-chunked exact CPU/`float64` fallback for `<BOS>` + sliding-window `p=2` Born attention (`<= 8` args)."""
    c = cfg if cfg is not None else BornDocSWAttnConfig()
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    _, h_num, seq_t, _ = q_re.shape

    acc_dt = torch.float64 if q_re.dtype == torch.float64 else torch.float32
    out_dt = torch.get_autocast_dtype("cuda") if (q_re.is_cuda and torch.is_autocast_enabled()) else q_re.dtype

    qr_f, qi_f = q_re.to(dtype=acc_dt), q_im.to(dtype=acc_dt)
    kr_f, ki_f = k_re.to(dtype=acc_dt), k_im.to(dtype=acc_dt)
    vr_f, vi_f = v_re.to(dtype=acc_dt), v_im.to(dtype=acc_dt)

    if vac_floor is not None:
        vf = vac_floor.to(dtype=acc_dt)
        vac_term = vf.view(1, h_num, 1, 1) if (vf.numel() == h_num and vf.ndim >= 1) else vf.view(1, 1, 1, 1)
    else:
        vac_term = qr_f.new_full((1, 1, 1, 1), float(c.eps))

    q_chunk = max(1, min(seq_t, int(c.query_chunk_size)))
    t_all = torch.arange(seq_t, device=q_re.device, dtype=torch.long)
    out_re_chunks: list[Tensor] = []
    out_im_chunks: list[Tensor] = []
    pnc_chunks: list[Tensor] = []

    for t0 in range(0, seq_t, q_chunk):
        t1 = min(seq_t, t0 + q_chunk)
        k_lo = 0 if c.window_size <= 0 else max(0, t0 - int(c.window_size) + 1)

        qr_c, qi_c = qr_f[:, :, t0:t1, :], qi_f[:, :, t0:t1, :]
        kr_t, ki_t = kr_f[:, :, k_lo:t1, :].transpose(-1, -2), ki_f[:, :, k_lo:t1, :].transpose(-1, -2)
        vr_c, vi_c = vr_f[:, :, k_lo:t1, :], vi_f[:, :, k_lo:t1, :]

        c_re = torch.matmul(qr_c, kr_t) + torch.matmul(qi_c, ki_t)
        c_im = torch.matmul(qi_c, kr_t) - torch.matmul(qr_c, ki_t)
        mag_sq = c_re * c_re + c_im * c_im

        t_pos = t_all[t0:t1].view(1, 1, t1 - t0, 1)
        s_pos = t_all[k_lo:t1].view(1, 1, 1, t1 - k_lo)
        valid = s_pos <= t_pos
        if c.window_size > 0:
            valid = valid & ((t_pos - s_pos) < int(c.window_size))
        if doc_ids is not None:
            valid = valid & (doc_ids[:, None, t0:t1, None] == doc_ids[:, None, None, k_lo:t1])

        u = torch.where(valid, mag_sq * mag_sq, mag_sq.new_zeros(()))
        denom = torch.maximum(u.sum(dim=-1, keepdim=True) + vac_term, u.new_tensor(float(c.eps)))

        vb_re = torch.matmul(u, vr_c) / denom
        vb_im = torch.matmul(u, vi_c) / denom
        if c.normalize_out:
            inv_vn = torch.rsqrt((vb_re * vb_re + vb_im * vb_im).sum(dim=-1, keepdim=True) + float(c.eps))
            vb_re, vb_im = vb_re * inv_vn, vb_im * inv_vn

        out_re_chunks.append(vb_re.to(dtype=out_dt))
        out_im_chunks.append(vb_im.to(dtype=out_dt))
        if c.return_p_noclick:
            pnc_chunks.append((vac_term / denom).squeeze(-1).float().detach())

    out_re = out_re_chunks[0] if len(out_re_chunks) == 1 else torch.cat(out_re_chunks, dim=2)
    out_im = out_im_chunks[0] if len(out_im_chunks) == 1 else torch.cat(out_im_chunks, dim=2)
    if c.return_p_noclick:
        pnc = pnc_chunks[0] if len(pnc_chunks) == 1 else torch.cat(pnc_chunks, dim=2)
        return out_re, out_im, pnc
    return out_re, out_im


def flash_causal_pboson_doc_sw_attn_triton(
    q_pair: tuple[Tensor, Tensor],
    k_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    doc_ids: Tensor | None = None,
    vac_floor: Tensor | None = None,
    cfg: BornDocSWAttnConfig | None = None,
) -> tuple[Tensor, ...]:
    """Execute `<BOS>` + sliding-window Flash `p=2` complex Born attention (`<= 8` args)."""
    c = cfg if cfg is not None else BornDocSWAttnConfig()
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    if HAS_TRITON and q_re.is_cuda and q_re.dtype != torch.float64 and not torch.compiler.is_compiling():
        doc_meta = (doc_ids, int(c.window_size), float(c.eps), bool(c.normalize_out), bool(c.return_p_noclick))
        v_ri = torch.stack([v_re, v_im], dim=0)
        return _FlashCausalPBosonDocSWAttnFn.apply(  # type: ignore[return-value]
            q_re, q_im, k_re, k_im, v_ri, vac_floor, doc_meta
        )
    return _eager_causal_pboson_doc_sw_attn(
        (q_re, q_im), (k_re, k_im), (v_re, v_im), doc_ids=doc_ids, vac_floor=vac_floor, cfg=c
    )


__all__ = [
    "BornDocSWAttnConfig",
    "_eager_causal_pboson_doc_sw_attn",
    "flash_causal_pboson_doc_sw_attn_triton",
]
