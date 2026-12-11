r"""Zero-Graph-Break CUDA Triton BF16 Tensor-Core `w(s) = s^2 + gamma_h * s^4` Born Attention (`Wave 110`).

When to Use This Building Block:
- Use `triton_quartic_born_attn` and `TritonQuarticBornConfig` for `H100`, `G4` (RTX PRO 6000 Blackwell),
  `A100`, or local `RTX 5060 Ti` GPU training & evaluation of Wave 109 / Wave 110 pure-quantum models
  with `<BOS>`-document-isolated causal AR sliding-window or global quartic Born attention:
  $$s = |\langle k_j \mid q_i \rangle_{\mathbb{C}}|^2, \qquad w_h(s) = s^2 + \gamma_h s^4, \qquad \gamma_h = g_{\text{raw}, h}^2 \ge 0.$$

Why It Was Built & Mathematical Provenance (`Wave 110` / `EXPERIMENT_PLAN_130.md` / Rule 6):
- Unblocks `H100` (`989 TF` BF16, `80 GB`) and `G4` (`96 GB` Blackwell) GPU scaling when TPU `v6e-1` is
  unavailable on Colab, providing exact numerical parity (`<= 1e-4` fp32 / `<= 5e-3` bf16) with
  `qdlblocks_jax.wave109_pallas_kernels.wave109_pallas_flash_born_attention`.
- Zero Dynamo graph breaks (`torch.library.custom_op` + `register_fake` + `register_autograd`),
  native BF16 Tensor-Core `tl.dot` with `float32` score/normalizer accumulation, zero atomic ops
  for `dgamma_h` (per-query-block reduction), `0` `complex64`, and `0` forbidden ops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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
# Synchronized with EXPERIMENT_PLAN_130.md Section 3
# ==============================================================================
W110_TRITON_BORN_EPS: float = 1.0e-6
W110_TRITON_MIN_BLOCK: int = 16
W110_TRITON_FWD_BLOCK_M: int = 64
W110_TRITON_FWD_BLOCK_N: int = 32
W110_TRITON_BWD_BLOCK_M: int = 32
W110_TRITON_BWD_BLOCK_N: int = 32
W110_TRITON_EAGER_CHUNK: int = 256
W110_TRITON_P2_COEFF: float = 4.0
W110_TRITON_P4_COEFF: float = 2.0

_W110_TILE_CACHE: dict[tuple[int, int, int, int, bool], tuple[int, int, int, int]] = {}


@dataclass(frozen=True)
class TritonQuarticBornConfig:
    """Configuration for `triton_quartic_born_attn` (`4` fields <= 8, Rule 2)."""

    window_size: int = 0
    eps: float = W110_TRITON_BORN_EPS
    use_triton: bool = True
    query_chunk_size: int = W110_TRITON_EAGER_CHUNK


if HAS_TRITON:

    @triton.jit
    def _w110_quartic_born_fwd_kernel(
        q_re_ptr,
        q_im_ptr,
        k_re_ptr,
        k_im_ptr,
        v_re_ptr,
        v_im_ptr,
        doc_ids_ptr,
        hparams_ptr,
        out_re_ptr,
        out_im_ptr,
        denom_ptr,
        h_num: int,
        seq_t: int,
        d_h: int,
        eps: float,
        WINDOW_SIZE: tl.constexpr,
        HAS_DOC_IDS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m, pid_b, pid_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        start_m = pid_m * BLOCK_M
        end_m = tl.minimum(seq_t, start_m + BLOCK_M)
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < seq_t
        mask_d = offs_d < d_h
        mask_md = mask_m[:, None] & mask_d[None, :]

        bh_idx = pid_b * h_num + pid_h
        bh_base = bh_idx * seq_t * d_h
        q_ptrs = bh_base + offs_m[:, None] * d_h + offs_d[None, :]
        qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0)
        qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
        dot_dtype = qr.dtype

        vac_h = tl.load(hparams_ptr + pid_h).to(tl.float32)
        gam_h = tl.load(hparams_ptr + h_num + pid_h).to(tl.float32)

        doc_base = pid_b * seq_t
        doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m

        acc_re = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        acc_im = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        z_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
        hi_n = tl.minimum(seq_t, end_m)
        for start_n in range(lo_n, hi_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_t
            mask_nd = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = bh_base + offs_n[:, None] * d_h + offs_d[None, :]
            kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)

            c_re = tl.dot(qr, tl.trans(kr), input_precision="ieee") + tl.dot(qi, tl.trans(ki), input_precision="ieee")
            c_im = tl.dot(qi, tl.trans(kr), input_precision="ieee") - tl.dot(qr, tl.trans(ki), input_precision="ieee")
            mag_sq = c_re * c_re + c_im * c_im
            s2 = mag_sq * mag_sq
            poly_w = s2 + gam_h * (s2 * s2)

            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            if WINDOW_SIZE > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
            if HAS_DOC_IDS:
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2)
                valid = valid & (doc_m[:, None] == doc_n[None, :])

            u = tl.where(valid, poly_w, 0.0)
            z_acc += tl.sum(u, axis=1)
            u_d = u.to(dot_dtype)
            acc_re += tl.dot(u_d, vr, input_precision="ieee")
            acc_im += tl.dot(u_d, vi, input_precision="ieee")

        raw_denom = z_acc + vac_h
        denom = tl.where(raw_denom > eps, raw_denom, eps)
        inv_denom = 1.0 / denom[:, None]
        out_dtype = out_re_ptr.dtype.element_ty
        tl.store(out_re_ptr + q_ptrs, (acc_re * inv_denom).to(out_dtype), mask=mask_md)
        tl.store(out_im_ptr + q_ptrs, (acc_im * inv_denom).to(out_dtype), mask=mask_md)
        tl.store(denom_ptr + bh_idx * seq_t + offs_m, denom, mask=mask_m)

    @triton.jit
    def _w110_quartic_born_bwd_q_kernel(
        q_re_ptr,
        q_im_ptr,
        k_re_ptr,
        k_im_ptr,
        v_re_ptr,
        v_im_ptr,
        doc_ids_ptr,
        go_re_ptr,
        go_im_ptr,
        denom_ptr,
        dot_gw_ptr,
        gamma_ptr,
        dq_re_ptr,
        dq_im_ptr,
        dgam_part_ptr,
        h_num: int,
        seq_t: int,
        d_h: int,
        grid_m: int,
        WINDOW_SIZE: tl.constexpr,
        HAS_DOC_IDS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m, pid_b, pid_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        start_m = pid_m * BLOCK_M
        end_m = tl.minimum(seq_t, start_m + BLOCK_M)
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < seq_t
        mask_d = offs_d < d_h
        mask_md = mask_m[:, None] & mask_d[None, :]

        bh_idx = pid_b * h_num + pid_h
        bh_base = bh_idx * seq_t * d_h
        q_ptrs = bh_base + offs_m[:, None] * d_h + offs_d[None, :]
        qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0)
        qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
        gv_r = tl.load(go_re_ptr + q_ptrs, mask=mask_md, other=0.0)
        gv_i = tl.load(go_im_ptr + q_ptrs, mask=mask_md, other=0.0)
        dot_dtype = qr.dtype

        gam_h = tl.load(gamma_ptr + pid_h).to(tl.float32)
        row_ptrs = bh_idx * seq_t + offs_m
        inv_denom = 1.0 / tl.load(denom_ptr + row_ptrs, mask=mask_m, other=1.0).to(tl.float32)[:, None]
        dot_gw = tl.load(dot_gw_ptr + row_ptrs, mask=mask_m, other=0.0).to(tl.float32)[:, None]

        doc_base = pid_b * seq_t
        doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m

        dq_r = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        dq_i = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        dgam_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
        hi_n = tl.minimum(seq_t, end_m)
        for start_n in range(lo_n, hi_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_t
            mask_nd = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = bh_base + offs_n[:, None] * d_h + offs_d[None, :]
            kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)

            c_re = tl.dot(qr, tl.trans(kr), input_precision="ieee") + tl.dot(qi, tl.trans(ki), input_precision="ieee")
            c_im = tl.dot(qi, tl.trans(kr), input_precision="ieee") - tl.dot(qr, tl.trans(ki), input_precision="ieee")
            mag_sq = c_re * c_re + c_im * c_im
            s2 = mag_sq * mag_sq

            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            if WINDOW_SIZE > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
            if HAS_DOC_IDS:
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2)
                valid = valid & (doc_m[:, None] == doc_n[None, :])

            dw = tl.dot(gv_r, tl.trans(vr), input_precision="ieee") + tl.dot(gv_i, tl.trans(vi), input_precision="ieee")
            du = tl.where(valid, (dw - dot_gw) * inv_denom, 0.0)
            dgam_acc += tl.sum(du * (s2 * s2), axis=1)
            sc = 4.0 * du * mag_sq * (1.0 + 2.0 * gam_h * s2)
            dc_re = (sc * c_re).to(dot_dtype)
            dc_im = (sc * c_im).to(dot_dtype)
            dq_r += tl.dot(dc_re, kr, input_precision="ieee") - tl.dot(dc_im, ki, input_precision="ieee")
            dq_i += tl.dot(dc_re, ki, input_precision="ieee") + tl.dot(dc_im, kr, input_precision="ieee")

        out_dtype = dq_re_ptr.dtype.element_ty
        tl.store(dq_re_ptr + q_ptrs, dq_r.to(out_dtype), mask=mask_md)
        tl.store(dq_im_ptr + q_ptrs, dq_i.to(out_dtype), mask=mask_md)
        tl.store(dgam_part_ptr + bh_idx * grid_m + pid_m, tl.sum(dgam_acc, axis=0))

    @triton.jit
    def _w110_quartic_born_bwd_kv_kernel(
        q_re_ptr,
        q_im_ptr,
        k_re_ptr,
        k_im_ptr,
        v_re_ptr,
        v_im_ptr,
        doc_ids_ptr,
        go_re_ptr,
        go_im_ptr,
        denom_ptr,
        dot_gw_ptr,
        gamma_ptr,
        dk_re_ptr,
        dk_im_ptr,
        dv_re_ptr,
        dv_im_ptr,
        h_num: int,
        seq_t: int,
        d_h: int,
        WINDOW_SIZE: tl.constexpr,
        HAS_DOC_IDS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n, pid_b, pid_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        start_n = pid_n * BLOCK_N
        end_n = tl.minimum(seq_t, start_n + BLOCK_N)
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_n = offs_n < seq_t
        mask_d = offs_d < d_h
        mask_nd = mask_n[:, None] & mask_d[None, :]

        bh_idx = pid_b * h_num + pid_h
        bh_base = bh_idx * seq_t * d_h
        kv_ptrs = bh_base + offs_n[:, None] * d_h + offs_d[None, :]
        kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
        ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
        vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
        vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
        dot_dtype = kr.dtype

        gam_h = tl.load(gamma_ptr + pid_h).to(tl.float32)
        doc_base = pid_b * seq_t
        doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n

        dk_r = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dk_i = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv_r = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv_i = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

        m_lo = (start_n // BLOCK_M) * BLOCK_M
        m_hi = seq_t if WINDOW_SIZE <= 0 else tl.minimum(seq_t, end_n + WINDOW_SIZE - 1)
        for start_m in range(m_lo, m_hi, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < seq_t
            mask_md = mask_m[:, None] & mask_d[None, :]
            q_ptrs = bh_base + offs_m[:, None] * d_h + offs_d[None, :]
            qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0)
            qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
            gv_r = tl.load(go_re_ptr + q_ptrs, mask=mask_md, other=0.0)
            gv_i = tl.load(go_im_ptr + q_ptrs, mask=mask_md, other=0.0)

            row_ptrs = bh_idx * seq_t + offs_m
            inv_denom = 1.0 / tl.load(denom_ptr + row_ptrs, mask=mask_m, other=1.0).to(tl.float32)[:, None]
            dot_gw = tl.load(dot_gw_ptr + row_ptrs, mask=mask_m, other=0.0).to(tl.float32)[:, None]

            c_re = tl.dot(qr, tl.trans(kr), input_precision="ieee") + tl.dot(qi, tl.trans(ki), input_precision="ieee")
            c_im = tl.dot(qi, tl.trans(kr), input_precision="ieee") - tl.dot(qr, tl.trans(ki), input_precision="ieee")
            mag_sq = c_re * c_re + c_im * c_im
            s2 = mag_sq * mag_sq
            poly_w = s2 + gam_h * (s2 * s2)

            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            if WINDOW_SIZE > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
            if HAS_DOC_IDS:
                doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1)
                valid = valid & (doc_m[:, None] == doc_n[None, :])

            u = tl.where(valid, poly_w, 0.0)
            w_d = (u * inv_denom).to(dot_dtype)
            dv_r += tl.dot(tl.trans(w_d), gv_r, input_precision="ieee")
            dv_i += tl.dot(tl.trans(w_d), gv_i, input_precision="ieee")

            dw = tl.dot(gv_r, tl.trans(vr), input_precision="ieee") + tl.dot(gv_i, tl.trans(vi), input_precision="ieee")
            du = tl.where(valid, (dw - dot_gw) * inv_denom, 0.0)
            sc = 4.0 * du * mag_sq * (1.0 + 2.0 * gam_h * s2)
            dc_re = (sc * c_re).to(dot_dtype)
            dc_im = (sc * c_im).to(dot_dtype)
            dk_r += tl.dot(tl.trans(dc_re), qr, input_precision="ieee") + tl.dot(tl.trans(dc_im), qi, input_precision="ieee")
            dk_i += tl.dot(tl.trans(dc_re), qi, input_precision="ieee") - tl.dot(tl.trans(dc_im), qr, input_precision="ieee")

        out_dtype = dk_re_ptr.dtype.element_ty
        tl.store(dk_re_ptr + kv_ptrs, dk_r.to(out_dtype), mask=mask_nd)
        tl.store(dk_im_ptr + kv_ptrs, dk_i.to(out_dtype), mask=mask_nd)
        tl.store(dv_re_ptr + kv_ptrs, dv_r.to(out_dtype), mask=mask_nd)
        tl.store(dv_im_ptr + kv_ptrs, dv_i.to(out_dtype), mask=mask_nd)


def _select_w110_tiles(seq_t: int, block_d: int, is_bwd: bool) -> tuple[int, int, int, int]:
    cap_m, cap_n, nw, ns = (
        (W110_TRITON_BWD_BLOCK_M, W110_TRITON_BWD_BLOCK_N, 4, 2)
        if is_bwd
        else (W110_TRITON_FWD_BLOCK_M, W110_TRITON_FWD_BLOCK_N, 4, 2)
    )
    if block_d >= 128 and is_bwd:
        ns = 1
    bm = min(cap_m, max(W110_TRITON_MIN_BLOCK, triton.next_power_of_2(seq_t)))
    bn = min(cap_n, max(W110_TRITON_MIN_BLOCK, triton.next_power_of_2(seq_t)))
    return bm, bn, nw, ns


def _launch_w110_with_fallback(
    kernel: Any, grid_fn: Any, args: tuple[Any, ...], kwargs: dict[str, Any], warps: int, stages: int
) -> tuple[int, int]:
    key = (id(kernel), int(kwargs["BLOCK_D"]), int(kwargs["BLOCK_M"]), int(kwargs["BLOCK_N"]), bool(kwargs.get("HAS_DOC_IDS", False)))
    cached = _W110_TILE_CACHE.get(key)
    if cached is not None:
        bm, bn, nw, ns = cached
        kw = {**kwargs, "BLOCK_M": bm, "BLOCK_N": bn, "num_warps": nw, "num_stages": ns}
        kernel[grid_fn(bm, bn)](*args, **kw)
        return bm, bn
    attempts = (
        (kwargs["BLOCK_M"], kwargs["BLOCK_N"], warps, stages),
        (min(32, kwargs["BLOCK_M"]), min(32, kwargs["BLOCK_N"]), 4, 1),
        (W110_TRITON_MIN_BLOCK, W110_TRITON_MIN_BLOCK, 4, 1),
    )
    last_exc: Exception | None = None
    for bm, bn, nw, ns in attempts:
        kw = {**kwargs, "BLOCK_M": bm, "BLOCK_N": bn, "num_warps": nw, "num_stages": ns}
        try:
            kernel[grid_fn(bm, bn)](*args, **kw)
            _W110_TILE_CACHE[key] = (bm, bn, nw, ns)
            return bm, bn
        except OutOfResources as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


@torch.library.custom_op("qdlblocks::w110_quartic_born_attn_fwd", mutates_args=())
def _w110_quartic_born_fwd_op(
    q_ri: Tensor,
    k_ri: Tensor,
    v_ri: Tensor,
    doc_ids: Tensor,
    hparams: Tensor,
    window_size: int,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Triton forward custom op returning `(out_ri, denom)` (`7` args <= 8, 0 graph breaks)."""
    _, b_sz, h_num, seq_t, d_h = q_ri.shape
    work_dt = torch.bfloat16 if (q_ri.is_cuda and (q_ri.dtype == torch.bfloat16 or torch.is_autocast_enabled())) else q_ri.dtype
    q_c, k_c, v_c = q_ri.to(work_dt).contiguous(), k_ri.to(work_dt).contiguous(), v_ri.to(work_dt).contiguous()
    hp_c = hparams.float().contiguous()
    has_doc = doc_ids.numel() > 0
    doc_c = doc_ids.contiguous() if has_doc else q_c
    out_ri = torch.empty_like(q_c)
    denom = torch.empty((b_sz * h_num, seq_t), device=q_ri.device, dtype=torch.float32)

    block_d = max(W110_TRITON_MIN_BLOCK, triton.next_power_of_2(d_h))
    bm, bn, nw, ns = _select_w110_tiles(seq_t, block_d, is_bwd=False)
    _launch_w110_with_fallback(
        _w110_quartic_born_fwd_kernel,
        lambda m_t, _n_t: (triton.cdiv(seq_t, m_t), b_sz, h_num),
        (q_c[0], q_c[1], k_c[0], k_c[1], v_c[0], v_c[1], doc_c, hp_c, out_ri[0], out_ri[1], denom),
        {
            "h_num": h_num, "seq_t": seq_t, "d_h": d_h, "eps": float(eps),
            "WINDOW_SIZE": int(window_size), "HAS_DOC_IDS": has_doc,
            "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d,
        },
        nw,
        ns,
    )
    return out_ri, denom


@_w110_quartic_born_fwd_op.register_fake
def _w110_quartic_born_fwd_fake(
    q_ri: Tensor, k_ri: Tensor, v_ri: Tensor, doc_ids: Tensor, hparams: Tensor, window_size: int, eps: float
) -> tuple[Tensor, Tensor]:
    _ = (k_ri, v_ri, doc_ids, hparams, window_size, eps)
    _, b_sz, h_num, seq_t, _ = q_ri.shape
    out_dt = torch.bfloat16 if (q_ri.device.type == "cuda" and (q_ri.dtype == torch.bfloat16 or torch.is_autocast_enabled())) else q_ri.dtype
    return torch.empty_like(q_ri, dtype=out_dt), torch.empty((b_sz * h_num, seq_t), device=q_ri.device, dtype=torch.float32)


@torch.library.custom_op("qdlblocks::w110_quartic_born_attn_bwd", mutates_args=())
def _w110_quartic_born_bwd_op(
    grad_out_ri: Tensor,
    q_ri: Tensor,
    k_ri: Tensor,
    v_ri: Tensor,
    row_aux: Tensor,
    doc_ids: Tensor,
    gamma_h: Tensor,
    window_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Triton backward custom op returning `(dq_ri, dk_ri, dv_ri, dgamma_h)` (`8` args <= 8)."""
    _, b_sz, h_num, seq_t, d_h = q_ri.shape
    work_dt = q_ri.dtype
    q_c, k_c, v_c = q_ri.contiguous(), k_ri.contiguous(), v_ri.contiguous()
    go_c = grad_out_ri.to(work_dt).contiguous()
    den_c = row_aux[0].float().contiguous()
    dgw_c = row_aux[1].float().contiguous()
    gam_c = gamma_h.float().reshape(-1).contiguous()
    has_doc = doc_ids.numel() > 0
    doc_c = doc_ids.contiguous() if has_doc else q_c

    dq_ri, dk_ri, dv_ri = torch.empty_like(q_c), torch.empty_like(k_c), torch.empty_like(v_c)
    block_d = max(W110_TRITON_MIN_BLOCK, triton.next_power_of_2(d_h))
    bm, bn, nw, ns = _select_w110_tiles(seq_t, block_d, is_bwd=True)
    max_grid_m = triton.cdiv(seq_t, W110_TRITON_MIN_BLOCK)
    dgam_part = torch.zeros((b_sz * h_num, max_grid_m), device=q_ri.device, dtype=torch.float32)

    used_bm, _ = _launch_w110_with_fallback(
        _w110_quartic_born_bwd_q_kernel,
        lambda m_t, _n_t: (triton.cdiv(seq_t, m_t), b_sz, h_num),
        (q_c[0], q_c[1], k_c[0], k_c[1], v_c[0], v_c[1], doc_c, go_c[0], go_c[1], den_c, dgw_c, gam_c, dq_ri[0], dq_ri[1], dgam_part),
        {
            "h_num": h_num, "seq_t": seq_t, "d_h": d_h, "grid_m": max_grid_m,
            "WINDOW_SIZE": int(window_size), "HAS_DOC_IDS": has_doc,
            "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d,
        },
        nw,
        ns,
    )
    used_gm = triton.cdiv(seq_t, used_bm)
    dgamma_h = dgam_part[:, :used_gm].view(b_sz, h_num, used_gm).sum(dim=(0, 2))

    _launch_w110_with_fallback(
        _w110_quartic_born_bwd_kv_kernel,
        lambda _m_t, n_t: (triton.cdiv(seq_t, n_t), b_sz, h_num),
        (q_c[0], q_c[1], k_c[0], k_c[1], v_c[0], v_c[1], doc_c, go_c[0], go_c[1], den_c, dgw_c, gam_c, dk_ri[0], dk_ri[1], dv_ri[0], dv_ri[1]),
        {
            "h_num": h_num, "seq_t": seq_t, "d_h": d_h,
            "WINDOW_SIZE": int(window_size), "HAS_DOC_IDS": has_doc,
            "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d,
        },
        nw,
        ns,
    )
    return dq_ri, dk_ri, dv_ri, dgamma_h


@_w110_quartic_born_bwd_op.register_fake
def _w110_quartic_born_bwd_fake(
    grad_out_ri: Tensor, q_ri: Tensor, k_ri: Tensor, v_ri: Tensor, row_aux: Tensor, doc_ids: Tensor, gamma_h: Tensor, window_size: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _ = (grad_out_ri, row_aux, doc_ids, window_size)
    return torch.empty_like(q_ri), torch.empty_like(k_ri), torch.empty_like(v_ri), torch.empty_like(gamma_h, dtype=torch.float32)


def _w110_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]) -> None:
    q_ri, k_ri, v_ri, doc_ids, hparams, window_size, eps = inputs
    out_ri, denom = output
    work_dt = out_ri.dtype
    ctx.save_for_backward(q_ri.to(work_dt), k_ri.to(work_dt), v_ri.to(work_dt), out_ri, denom, doc_ids, hparams)
    ctx.window_size = int(window_size)
    ctx.eps = float(eps)
    ctx.in_dtypes = (q_ri.dtype, k_ri.dtype, v_ri.dtype, hparams.dtype)


def _w110_backward(ctx: Any, grad_out_ri: Tensor, _grad_denom: Tensor) -> tuple[Any, ...]:
    q_c, k_c, v_c, out_ri, denom, doc_ids, hparams = ctx.saved_tensors
    q_dt, k_dt, v_dt, hp_dt = ctx.in_dtypes
    _, b_sz, h_num, seq_t, _ = q_c.shape

    dot_gw = (grad_out_ri.float() * out_ri.float()).sum(dim=(0, -1))
    row_aux = torch.stack((denom, dot_gw.reshape(b_sz * h_num, seq_t)), dim=0)
    dq_ri, dk_ri, dv_ri, dgam = _w110_quartic_born_bwd_op(
        grad_out_ri, q_c, k_c, v_c, row_aux, doc_ids, hparams[1], ctx.window_size
    )
    grad_hp: Tensor | None = None
    if ctx.needs_input_grad[4]:
        den_3d = denom.view(b_sz, h_num, seq_t)
        active = (den_3d > ctx.eps).to(torch.float32)
        dvac = (-(dot_gw / den_3d) * active).sum(dim=(0, 2))
        grad_hp = torch.stack((dvac, dgam), dim=0).to(hp_dt)
    return dq_ri.to(q_dt), dk_ri.to(k_dt), dv_ri.to(v_dt), None, grad_hp, None, None


_w110_quartic_born_fwd_op.register_autograd(_w110_backward, setup_context=_w110_setup_context)


def _eager_quartic_born_attn(
    q_pair: tuple[Tensor, Tensor],
    k_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    aux: tuple[Tensor | None, Tensor, Tensor],
    cfg: TritonQuarticBornConfig,
) -> tuple[Tensor, Tensor]:
    """Exact split-`(re, im)` PyTorch reference (`0` forbidden ops, `0` `complex64`)."""
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    doc_ids, vac_floor, gamma_h = aux
    _, h_num, seq_t, _ = q_re.shape
    acc_dt = torch.float64 if q_re.dtype == torch.float64 else torch.float32
    out_dt = (
        torch.bfloat16
        if (q_re.is_cuda and (q_re.dtype == torch.bfloat16 or torch.is_autocast_enabled()))
        else q_re.dtype
    )
    win, eps = int(cfg.window_size), float(cfg.eps)
    vac_4d = vac_floor.to(dtype=acc_dt).view(1, h_num, 1, 1)
    gam_4d = gamma_h.to(dtype=acc_dt).view(1, h_num, 1, 1)
    q_chunk = max(1, min(seq_t, int(cfg.query_chunk_size)))
    t_idx = torch.arange(seq_t, device=q_re.device)
    out_r_l, out_i_l = [], []
    for q0 in range(0, seq_t, q_chunk):
        q1 = min(seq_t, q0 + q_chunk)
        k0 = 0 if win <= 0 else max(0, q0 - win + 1)
        qr_c, qi_c = q_re[:, :, q0:q1].to(dtype=acc_dt), q_im[:, :, q0:q1].to(dtype=acc_dt)
        kr_t = k_re[:, :, k0:q1].to(dtype=acc_dt).transpose(-1, -2)
        ki_t = k_im[:, :, k0:q1].to(dtype=acc_dt).transpose(-1, -2)
        vr_c, vi_c = v_re[:, :, k0:q1].to(dtype=acc_dt), v_im[:, :, k0:q1].to(dtype=acc_dt)
        c_re = torch.matmul(qr_c, kr_t) + torch.matmul(qi_c, ki_t)
        c_im = torch.matmul(qi_c, kr_t) - torch.matmul(qr_c, ki_t)
        mag_sq = c_re * c_re + c_im * c_im
        s2 = mag_sq * mag_sq
        poly_w = s2 + gam_4d * (s2 * s2)
        qp = t_idx[q0:q1].view(1, 1, -1, 1)
        kp = t_idx[k0:q1].view(1, 1, 1, -1)
        valid = kp <= qp
        if win > 0:
            valid = valid & ((qp - kp) < win)
        if doc_ids is not None:
            valid = valid & (doc_ids[:, q0:q1].view(-1, 1, q1 - q0, 1) == doc_ids[:, k0:q1].view(-1, 1, 1, q1 - k0))
        u = torch.where(valid, poly_w, poly_w.new_zeros(()))
        raw_d = u.sum(dim=-1, keepdim=True) + vac_4d
        denom = torch.where(raw_d > eps, raw_d, raw_d.new_full((), eps))
        w = u / denom
        out_r_l.append(torch.matmul(w, vr_c).to(dtype=out_dt))
        out_i_l.append(torch.matmul(w, vi_c).to(dtype=out_dt))
    return (out_r_l[0], out_i_l[0]) if len(out_r_l) == 1 else (torch.cat(out_r_l, dim=2), torch.cat(out_i_l, dim=2))


def triton_quartic_born_attn(
    q_pair: tuple[Tensor, Tensor],
    k_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    aux: tuple[Tensor | None, Tensor | None, Tensor | None],
    cfg: TritonQuarticBornConfig | None = None,
) -> tuple[Tensor, Tensor]:
    """Execute zero-graph-break CUDA Triton `w(s) = s^2 + gamma_h * s^4` Born attention (`5` args <= 8)."""
    c = cfg if cfg is not None else TritonQuarticBornConfig()
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    doc_ids, vac_in, gam_in = aux
    h_num = int(q_re.size(1))
    hp_dt = torch.float64 if q_re.dtype == torch.float64 else torch.float32
    vac_h = (
        torch.full((h_num,), float(c.eps), device=q_re.device, dtype=hp_dt)
        if vac_in is None
        else vac_in.to(dtype=hp_dt).reshape(-1).expand(h_num)
    )
    gam_h = (
        torch.zeros((h_num,), device=q_re.device, dtype=hp_dt)
        if gam_in is None
        else gam_in.to(dtype=hp_dt).reshape(-1).expand(h_num)
    )
    dispatch_active = (not torch.compiler.is_compiling()) and (torch._C._len_torch_dispatch_stack() > 0)
    can_triton = HAS_TRITON and bool(c.use_triton) and q_re.is_cuda and q_re.dtype != torch.float64 and (not dispatch_active)
    if not can_triton:
        return _eager_quartic_born_attn(q_pair, k_pair, v_pair, (doc_ids, vac_h, gam_h), c)
    q_ri = torch.stack((q_re, q_im), dim=0)
    k_ri = torch.stack((k_re, k_im), dim=0)
    v_ri = torch.stack((v_re, v_im), dim=0)
    doc_t = doc_ids.to(dtype=torch.int32) if doc_ids is not None else q_re.new_empty((0,), dtype=torch.int32)
    hparams = torch.stack((vac_h, gam_h), dim=0)
    out_ri, _ = _w110_quartic_born_fwd_op(q_ri, k_ri, v_ri, doc_t, hparams, int(c.window_size), float(c.eps))
    return out_ri[0], out_ri[1]


__all__ = [
    "TritonQuarticBornConfig",
    "W110_TRITON_BORN_EPS",
    "W110_TRITON_BWD_BLOCK_M",
    "W110_TRITON_BWD_BLOCK_N",
    "W110_TRITON_EAGER_CHUNK",
    "W110_TRITON_FWD_BLOCK_M",
    "W110_TRITON_FWD_BLOCK_N",
    "W110_TRITON_MIN_BLOCK",
    "W110_TRITON_P2_COEFF",
    "W110_TRITON_P4_COEFF",
    "_eager_quartic_born_attn",
    "triton_quartic_born_attn",
]
