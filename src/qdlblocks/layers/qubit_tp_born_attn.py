r"""Document-Isolated Sliding-Window Multi-Register `TP-Born` Complex Attention (`Wave 91 H3` / `EXPERIMENT_PLAN_112.md`).

When to Use This Building Block:
- Use `flash_causal_tp_born_complex_attn` and `TPBornAttnConfig` inside `QuantumConditioningBlock`
  when `attn_tp_k >= 1` (e.g., `attn_tp_k=2` with `H=6` heads, `M_h=4` registers/head,
  `d_sub=16`, and per-register `ComplexRoPE` onto $\mathbb{C}\mathbb{S}^{d_{\text{sub}}-1}$):
  1. Computes the exact multi-register Tensor-Product Born kernel without materializing
     $O(d_{\text{sub}}^2) = 256$-D Bloch matrices or $(B, H, T, T)$ attention matrices:
     $$S_{t,s}^{(h,r)} = |\langle q_{t,h,r} \mid k_{s,h,r} \rangle_{\mathbb{C}}|^2 - \frac{1}{d_{\text{sub}}}, \qquad f_{t,s}^{(h,r)} = 1 + \gamma_{h,r} S_{t,s}^{(h,r)}, \qquad W_{t,s}^{(h)} = \left(\prod_{r=0}^{M_h-1} f_{t,s}^{(h,r)}\right)^k.$$
     For unit-ket registers, $S_{t,s}^{(h,r)} \equiv \operatorname{Tr}(\mathring{\rho}_{Q,t}^{(h,r)} \mathring{\rho}_{K,s}^{(h,r)})$
     is mathematically identical to `v7`'s traceless Bloch Tensor-Product Born (`k=2` $\implies$
     degree $2 M_h = 8$ in Bloch overlaps, `16x` smaller dot width $d_{\text{sub}}=16$ vs $256$).
  2. When $\gamma_{h,r} \in (0, d_{\text{sub}})$, $f_{t,s}^{(h,r)} \ge 1 - \gamma_{h,r}/d_{\text{sub}} > 0$ strictly
     (`0` `exp`/`softmax`/`relu`/`clamp_min`, `0` `torch.complex64`).
  3. Window- and `<BOS>`-document-count invariant vacuum sink (`eps_vac = vac_floor * N_valid(b,t) + eps`)
     with differentiable `p_noclick` output for readout `(1 - p_vac)` damping.

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_112.md` / `Wave 91 H3`):
- Addresses `explorer_h3_gap2`'s diagnosis that single-ket `p=2` Born (`H=12, M_h=2`, degree `4`)
  lacked multi-register tensor-product selectivity compared to `v6d`/`v7`'s `H=6, M_h=4, k=2`
  (degree `8`) attention, while keeping `qubit_born_doc_attn_triton.py` and `qubit_conditioning_block.py`
  cleanly under `1,000` SLOC (Rule 1 & Rule 6) and passing Rule-9 autograd efficiency checks.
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
# Synchronized with EXPERIMENT_PLAN_112.md (Wave 91 H3)
# ==============================================================================
DEFAULT_TP_BORN_EPS: float = 1.0e-6
MIN_TP_FACTOR_CLAMP: float = 1.0e-6
DEFAULT_TP_QUERY_CHUNK_SIZE: int = 256
TP_TRITON_FWD_BLOCK_M: int = 64
TP_TRITON_FWD_BLOCK_N: int = 64
TP_TRITON_BWD_BLOCK_M: int = 32
TP_TRITON_BWD_BLOCK_N: int = 32
TP_TRITON_MIN_BLOCK: int = 16
TP_TRITON_MAX_D_SUB: int = 64
TP_TRITON_MAX_D_V: int = 128
TP_TRITON_LARGE_DV_CAP: int = 64
TP_TRITON_MAX_M_H: int = 8
TP_DOC_SENTINEL_MAX = tl.constexpr(2147483647) if HAS_TRITON else 2147483647
TP_DOC_SENTINEL_MIN = tl.constexpr(-2) if HAS_TRITON else -2


@dataclass(frozen=True)
class TPBornAttnConfig:
    """Configuration for `flash_causal_tp_born_complex_attn` (`<= 8` fields)."""

    boson_k: int = 2
    window_size: int = 0
    eps: float = DEFAULT_TP_BORN_EPS
    query_chunk_size: int = DEFAULT_TP_QUERY_CHUNK_SIZE
    return_p_noclick: bool = True
    scale_vac_by_nvalid: bool = True


def compute_windowed_doc_token_counts(
    seq_t: int,
    batch_size: int,
    device: torch.device,
    doc_ids: Tensor | None = None,
    window_size: int | None = 0,
) -> Tensor:
    """Compute intra-document valid key counts `N_valid(b, t) = min(N_doc(b, t), W)` in `O(B * T)`."""
    if doc_ids is not None:
        pos_idx = torch.arange(seq_t, device=doc_ids.device, dtype=torch.int32).unsqueeze(0)
        is_new_doc = torch.zeros_like(doc_ids, dtype=torch.bool)
        if seq_t > 1:
            is_new_doc[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
        start_pos = torch.where(is_new_doc, pos_idx, torch.zeros_like(pos_idx))
        last_doc_start = torch.cummax(start_pos, dim=1).values
        n_valid = (pos_idx - last_doc_start + 1).to(torch.float32)
    else:
        n_valid = torch.arange(1, seq_t + 1, device=device, dtype=torch.float32).unsqueeze(0).expand(batch_size, seq_t)
    if window_size is not None and int(window_size) > 0:
        n_valid = torch.minimum(n_valid, n_valid.new_tensor(float(int(window_size))))
    return n_valid


def _build_eps_vac_bht(
    vac_floor: Tensor | None,
    batch_size: int,
    h_num: int,
    seq_t: int,
    doc_ids: Tensor | None,
    cfg: TPBornAttnConfig,
) -> Tensor:
    """Build `(B, H, T)` vacuum floor tensor scaled by `N_valid(b, t)` when configured."""
    dev = vac_floor.device if vac_floor is not None else (doc_ids.device if doc_ids is not None else torch.device("cpu"))
    calc_dt = torch.float64 if (vac_floor is not None and vac_floor.dtype == torch.float64) else torch.float32
    if vac_floor is None:
        base = torch.full((1, h_num, 1), float(cfg.eps), device=dev, dtype=calc_dt)
    elif vac_floor.ndim == 3 and tuple(vac_floor.shape) == (batch_size, h_num, seq_t):
        return torch.maximum(vac_floor.to(dtype=calc_dt), vac_floor.new_tensor(float(cfg.eps), dtype=calc_dt))
    elif vac_floor.numel() == h_num:
        base = vac_floor.to(dtype=calc_dt).view(1, h_num, 1)
    else:
        base = vac_floor.to(dtype=calc_dt).view(1, 1, 1).expand(1, h_num, 1)

    if cfg.scale_vac_by_nvalid:
        n_val = compute_windowed_doc_token_counts(seq_t, batch_size, dev, doc_ids=doc_ids, window_size=cfg.window_size).to(dtype=calc_dt)
        return torch.maximum(base * n_val.unsqueeze(1) + float(cfg.eps), base.new_tensor(float(cfg.eps)))
    return torch.maximum(base.expand(batch_size, h_num, seq_t), base.new_tensor(float(cfg.eps)))


if HAS_TRITON:

    @triton.jit
    def _tp_born_complex_fwd_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, gam_ptr, eps_bht_ptr, out_re_ptr, out_im_ptr, denom_ptr,
        h_num: int, seq_t: int, m_h: tl.constexpr, d_sub: tl.constexpr, d_v: tl.constexpr,
        tp_k: tl.constexpr, window_size: tl.constexpr, has_doc_ids: tl.constexpr,
        min_clamp: tl.constexpr, qk_prec: tl.constexpr, pv_prec: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_DV: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        bh64 = pid_bh.to(tl.int64)
        b_idx = pid_bh // h_num
        h_idx = pid_bh % h_num

        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        offs_dv = tl.arange(0, BLOCK_DV)
        mask_m = offs_m < seq_t
        mask_d = offs_d < d_sub
        mask_dv = offs_dv < d_v
        mask_md = mask_m[:, None] & mask_d[None, :]
        mask_mdv = mask_m[:, None] & mask_dv[None, :]

        qk_bh = bh64 * seq_t * m_h * d_sub
        v_bh = bh64 * seq_t * d_v
        gam_h = gam_ptr + h_idx * m_h
        inv_d_sub = 1.0 / d_sub

        if has_doc_ids:
            doc_b = doc_ids_ptr + b_idx.to(tl.int64) * seq_t
            doc_m = tl.load(doc_b + offs_m, mask=mask_m, other=-1)
            min_doc_m = tl.min(tl.where(mask_m, doc_m, TP_DOC_SENTINEL_MAX), axis=0)
            max_doc_m = tl.max(tl.where(mask_m, doc_m, TP_DOC_SENTINEL_MIN), axis=0)

        acc_re = tl.zeros((BLOCK_M, BLOCK_DV), dtype=tl.float32)
        acc_im = tl.zeros((BLOCK_M, BLOCK_DV), dtype=tl.float32)
        z_acc = tl.load(eps_bht_ptr + bh64 * seq_t + offs_m, mask=mask_m, other=min_clamp).to(tl.float32)

        lo_n = 0 if window_size <= 0 else tl.maximum(0, ((start_m - window_size + 1) // BLOCK_N) * BLOCK_N)
        max_n = tl.minimum(seq_t, (pid_m + 1) * BLOCK_M)

        for start_n in range(lo_n, max_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_t
            skip_tile = False
            if has_doc_ids:
                doc_n = tl.load(doc_b + offs_n, mask=mask_n, other=TP_DOC_SENTINEL_MIN)
                min_doc_n = tl.min(tl.where(mask_n, doc_n, TP_DOC_SENTINEL_MAX), axis=0)
                max_doc_n = tl.max(tl.where(mask_n, doc_n, TP_DOC_SENTINEL_MIN), axis=0)
                skip_tile = (max_doc_n < min_doc_m) | (min_doc_n > max_doc_m)

            if not skip_tile:
                mask_nd = mask_n[:, None] & mask_d[None, :]
                w_prod = tl.full((BLOCK_M, BLOCK_N), 1.0, dtype=tl.float32)
                for r_idx in range(0, m_h):
                    q_ptrs = qk_bh + (offs_m[:, None] * m_h + r_idx) * d_sub + offs_d[None, :]
                    k_ptrs = qk_bh + (offs_n[:, None] * m_h + r_idx) * d_sub + offs_d[None, :]
                    qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0)
                    qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
                    kr = tl.load(k_re_ptr + k_ptrs, mask=mask_nd, other=0.0)
                    ki = tl.load(k_im_ptr + k_ptrs, mask=mask_nd, other=0.0)
                    c_re = tl.dot(qr, tl.trans(kr), input_precision=qk_prec) + tl.dot(qi, tl.trans(ki), input_precision=qk_prec)
                    c_im = tl.dot(qi, tl.trans(kr), input_precision=qk_prec) - tl.dot(qr, tl.trans(ki), input_precision=qk_prec)
                    s_r = (c_re * c_re + c_im * c_im) - inv_d_sub
                    gam_r = tl.load(gam_h + r_idx).to(tl.float32)
                    w_prod = w_prod * tl.maximum(min_clamp, 1.0 + gam_r * s_r)

                if tp_k == 2:
                    u = w_prod * w_prod
                elif tp_k == 1:
                    u = w_prod
                else:
                    u = w_prod
                    for _ in range(1, tp_k):
                        u = u * w_prod

                valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
                if window_size > 0:
                    valid = valid & ((offs_m[:, None] - offs_n[None, :]) < window_size)
                if has_doc_ids:
                    valid = valid & (doc_m[:, None] == doc_n[None, :])

                u = tl.where(valid, u, 0.0)
                z_acc += tl.sum(u, axis=1)

                v_ptrs = v_bh + offs_n[:, None] * d_v + offs_dv[None, :]
                mask_ndv = mask_n[:, None] & mask_dv[None, :]
                vr = tl.load(v_re_ptr + v_ptrs, mask=mask_ndv, other=0.0).to(tl.float32)
                vi = tl.load(v_im_ptr + v_ptrs, mask=mask_ndv, other=0.0).to(tl.float32)
                acc_re += tl.dot(u, vr, input_precision=pv_prec)
                acc_im += tl.dot(u, vi, input_precision=pv_prec)

        denom = tl.maximum(z_acc, min_clamp)
        tl.store(denom_ptr + bh64 * seq_t + offs_m, denom, mask=mask_m)
        o_ptrs = v_bh + offs_m[:, None] * d_v + offs_dv[None, :]
        out_dt = out_re_ptr.dtype.element_ty
        tl.store(out_re_ptr + o_ptrs, (acc_re / denom[:, None]).to(out_dt), mask=mask_mdv)
        tl.store(out_im_ptr + o_ptrs, (acc_im / denom[:, None]).to(out_dt), mask=mask_mdv)

    @triton.jit
    def _tp_born_complex_bwd_q_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, gam_ptr, go_re_ptr, go_im_ptr, denom_ptr, dot_gw_ptr,
        dq_re_ptr, dq_im_ptr,
        h_num: int, seq_t: int, m_h: tl.constexpr, d_sub: tl.constexpr, d_v: tl.constexpr,
        tp_k: tl.constexpr, window_size: tl.constexpr, has_doc_ids: tl.constexpr,
        min_clamp: tl.constexpr, qk_prec: tl.constexpr, pv_prec: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_DV: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        bh64 = pid_bh.to(tl.int64)
        b_idx = pid_bh // h_num
        h_idx = pid_bh % h_num

        start_m = pid_m * BLOCK_M
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        offs_dv = tl.arange(0, BLOCK_DV)
        mask_m = offs_m < seq_t
        mask_d = offs_d < d_sub
        mask_dv = offs_dv < d_v
        mask_md = mask_m[:, None] & mask_d[None, :]
        mask_mdv = mask_m[:, None] & mask_dv[None, :]

        qk_bh = bh64 * seq_t * m_h * d_sub
        v_bh = bh64 * seq_t * d_v
        gam_h = gam_ptr + h_idx * m_h
        inv_d_sub = 1.0 / d_sub

        o_ptrs = v_bh + offs_m[:, None] * d_v + offs_dv[None, :]
        gor = tl.load(go_re_ptr + o_ptrs, mask=mask_mdv, other=0.0).to(tl.float32)
        goi = tl.load(go_im_ptr + o_ptrs, mask=mask_mdv, other=0.0).to(tl.float32)
        denom = tl.load(denom_ptr + bh64 * seq_t + offs_m, mask=mask_m, other=1.0).to(tl.float32)[:, None]
        dot_gw = tl.load(dot_gw_ptr + bh64 * seq_t + offs_m, mask=mask_m, other=0.0).to(tl.float32)[:, None]

        if has_doc_ids:
            doc_b = doc_ids_ptr + b_idx.to(tl.int64) * seq_t
            doc_m = tl.load(doc_b + offs_m, mask=mask_m, other=-1)
            min_doc_m = tl.min(tl.where(mask_m, doc_m, TP_DOC_SENTINEL_MAX), axis=0)
            max_doc_m = tl.max(tl.where(mask_m, doc_m, TP_DOC_SENTINEL_MIN), axis=0)

        lo_n = 0 if window_size <= 0 else tl.maximum(0, ((start_m - window_size + 1) // BLOCK_N) * BLOCK_N)
        max_n = tl.minimum(seq_t, (pid_m + 1) * BLOCK_M)

        for start_n in range(lo_n, max_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_t
            skip_tile = False
            if has_doc_ids:
                doc_n = tl.load(doc_b + offs_n, mask=mask_n, other=TP_DOC_SENTINEL_MIN)
                min_doc_n = tl.min(tl.where(mask_n, doc_n, TP_DOC_SENTINEL_MAX), axis=0)
                max_doc_n = tl.max(tl.where(mask_n, doc_n, TP_DOC_SENTINEL_MIN), axis=0)
                skip_tile = (max_doc_n < min_doc_m) | (min_doc_n > max_doc_m)

            if not skip_tile:
                mask_nd = mask_n[:, None] & mask_d[None, :]
                w_prod = tl.full((BLOCK_M, BLOCK_N), 1.0, dtype=tl.float32)
                for r_idx in range(0, m_h):
                    q_ptrs = qk_bh + (offs_m[:, None] * m_h + r_idx) * d_sub + offs_d[None, :]
                    k_ptrs = qk_bh + (offs_n[:, None] * m_h + r_idx) * d_sub + offs_d[None, :]
                    qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0)
                    qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
                    kr = tl.load(k_re_ptr + k_ptrs, mask=mask_nd, other=0.0)
                    ki = tl.load(k_im_ptr + k_ptrs, mask=mask_nd, other=0.0)
                    c_re = tl.dot(qr, tl.trans(kr), input_precision=qk_prec) + tl.dot(qi, tl.trans(ki), input_precision=qk_prec)
                    c_im = tl.dot(qi, tl.trans(kr), input_precision=qk_prec) - tl.dot(qr, tl.trans(ki), input_precision=qk_prec)
                    s_r = (c_re * c_re + c_im * c_im) - inv_d_sub
                    gam_r = tl.load(gam_h + r_idx).to(tl.float32)
                    w_prod = w_prod * tl.maximum(min_clamp, 1.0 + gam_r * s_r)

                if tp_k == 2:
                    w_raw = w_prod * w_prod
                elif tp_k == 1:
                    w_raw = w_prod
                else:
                    w_raw = w_prod
                    for _ in range(1, tp_k):
                        w_raw = w_raw * w_prod

                valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
                if window_size > 0:
                    valid = valid & ((offs_m[:, None] - offs_n[None, :]) < window_size)
                if has_doc_ids:
                    valid = valid & (doc_m[:, None] == doc_n[None, :])

                v_ptrs = v_bh + offs_n[:, None] * d_v + offs_dv[None, :]
                mask_ndv = mask_n[:, None] & mask_dv[None, :]
                vr = tl.load(v_re_ptr + v_ptrs, mask=mask_ndv, other=0.0).to(tl.float32)
                vi = tl.load(v_im_ptr + v_ptrs, mask=mask_ndv, other=0.0).to(tl.float32)
                dw = tl.dot(gor, tl.trans(vr), input_precision=pv_prec) + tl.dot(goi, tl.trans(vi), input_precision=pv_prec)
                du = tl.where(valid, (dw - dot_gw) / denom, 0.0)

                if tp_k == 2:
                    dp_prod = 2.0 * w_prod * du
                elif tp_k == 1:
                    dp_prod = du
                else:
                    dp_prod = tp_k * (w_raw / tl.maximum(w_prod, 1.0e-12)) * du

                for r_idx in range(0, m_h):
                    q_ptrs = qk_bh + (offs_m[:, None] * m_h + r_idx) * d_sub + offs_d[None, :]
                    k_ptrs = qk_bh + (offs_n[:, None] * m_h + r_idx) * d_sub + offs_d[None, :]
                    qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0)
                    qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
                    kr = tl.load(k_re_ptr + k_ptrs, mask=mask_nd, other=0.0)
                    ki = tl.load(k_im_ptr + k_ptrs, mask=mask_nd, other=0.0)
                    c_re = tl.dot(qr, tl.trans(kr), input_precision=qk_prec) + tl.dot(qi, tl.trans(ki), input_precision=qk_prec)
                    c_im = tl.dot(qi, tl.trans(kr), input_precision=qk_prec) - tl.dot(qr, tl.trans(ki), input_precision=qk_prec)
                    gam_r = tl.load(gam_h + r_idx).to(tl.float32)
                    u_r = 1.0 + gam_r * ((c_re * c_re + c_im * c_im) - inv_d_sub)
                    f_r = tl.maximum(min_clamp, u_r)
                    du_r = tl.where(valid & (u_r > min_clamp), dp_prod * (w_prod / f_r), 0.0)
                    scale = 2.0 * du_r * gam_r
                    dc_re = scale * c_re
                    dc_im = scale * c_im
                    kr_f = kr.to(tl.float32)
                    ki_f = ki.to(tl.float32)
                    dq_r = tl.dot(dc_re, kr_f, input_precision=pv_prec) - tl.dot(dc_im, ki_f, input_precision=pv_prec)
                    dq_i = tl.dot(dc_re, ki_f, input_precision=pv_prec) + tl.dot(dc_im, kr_f, input_precision=pv_prec)
                    cur_r = tl.load(dq_re_ptr + q_ptrs, mask=mask_md, other=0.0)
                    cur_i = tl.load(dq_im_ptr + q_ptrs, mask=mask_md, other=0.0)
                    tl.store(dq_re_ptr + q_ptrs, cur_r + dq_r, mask=mask_md)
                    tl.store(dq_im_ptr + q_ptrs, cur_i + dq_i, mask=mask_md)

    @triton.jit
    def _tp_born_complex_bwd_kv_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, gam_ptr, go_re_ptr, go_im_ptr, denom_ptr, dot_gw_ptr,
        dk_re_ptr, dk_im_ptr, dv_re_ptr, dv_im_ptr, dgam_ptr,
        h_num: int, seq_t: int, m_h: tl.constexpr, d_sub: tl.constexpr, d_v: tl.constexpr,
        tp_k: tl.constexpr, window_size: tl.constexpr, has_doc_ids: tl.constexpr,
        min_clamp: tl.constexpr, qk_prec: tl.constexpr, pv_prec: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_DV: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        bh64 = pid_bh.to(tl.int64)
        b_idx = pid_bh // h_num
        h_idx = pid_bh % h_num

        start_n = pid_n * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        offs_dv = tl.arange(0, BLOCK_DV)
        mask_n = offs_n < seq_t
        mask_d = offs_d < d_sub
        mask_dv = offs_dv < d_v
        mask_nd = mask_n[:, None] & mask_d[None, :]
        mask_ndv = mask_n[:, None] & mask_dv[None, :]

        qk_bh = bh64 * seq_t * m_h * d_sub
        v_bh = bh64 * seq_t * d_v
        gam_h = gam_ptr + h_idx * m_h
        dgam_h = dgam_ptr + h_idx * m_h
        inv_d_sub = 1.0 / d_sub

        v_ptrs = v_bh + offs_n[:, None] * d_v + offs_dv[None, :]
        vr = tl.load(v_re_ptr + v_ptrs, mask=mask_ndv, other=0.0).to(tl.float32)
        vi = tl.load(v_im_ptr + v_ptrs, mask=mask_ndv, other=0.0).to(tl.float32)

        if has_doc_ids:
            doc_b = doc_ids_ptr + b_idx.to(tl.int64) * seq_t
            doc_n = tl.load(doc_b + offs_n, mask=mask_n, other=TP_DOC_SENTINEL_MIN)
            min_doc_n = tl.min(tl.where(mask_n, doc_n, TP_DOC_SENTINEL_MAX), axis=0)
            max_doc_n = tl.max(tl.where(mask_n, doc_n, TP_DOC_SENTINEL_MIN), axis=0)

        dv_r = tl.zeros((BLOCK_N, BLOCK_DV), dtype=tl.float32)
        dv_i = tl.zeros((BLOCK_N, BLOCK_DV), dtype=tl.float32)

        start_m_init = (start_n // BLOCK_M) * BLOCK_M
        max_m = seq_t if window_size <= 0 else tl.minimum(seq_t, start_n + BLOCK_N + window_size - 1)

        for start_m in range(start_m_init, max_m, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < seq_t
            skip_tile = False
            if has_doc_ids:
                doc_m = tl.load(doc_b + offs_m, mask=mask_m, other=-1)
                min_doc_m = tl.min(tl.where(mask_m, doc_m, TP_DOC_SENTINEL_MAX), axis=0)
                max_doc_m = tl.max(tl.where(mask_m, doc_m, TP_DOC_SENTINEL_MIN), axis=0)
                skip_tile = (max_doc_n < min_doc_m) | (min_doc_n > max_doc_m)

            if not skip_tile:
                mask_md = mask_m[:, None] & mask_d[None, :]
                w_prod = tl.full((BLOCK_M, BLOCK_N), 1.0, dtype=tl.float32)
                for r_idx in range(0, m_h):
                    q_ptrs = qk_bh + (offs_m[:, None] * m_h + r_idx) * d_sub + offs_d[None, :]
                    k_ptrs = qk_bh + (offs_n[:, None] * m_h + r_idx) * d_sub + offs_d[None, :]
                    qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0)
                    qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
                    kr = tl.load(k_re_ptr + k_ptrs, mask=mask_nd, other=0.0)
                    ki = tl.load(k_im_ptr + k_ptrs, mask=mask_nd, other=0.0)
                    c_re = tl.dot(qr, tl.trans(kr), input_precision=qk_prec) + tl.dot(qi, tl.trans(ki), input_precision=qk_prec)
                    c_im = tl.dot(qi, tl.trans(kr), input_precision=qk_prec) - tl.dot(qr, tl.trans(ki), input_precision=qk_prec)
                    s_r = (c_re * c_re + c_im * c_im) - inv_d_sub
                    gam_r = tl.load(gam_h + r_idx).to(tl.float32)
                    w_prod = w_prod * tl.maximum(min_clamp, 1.0 + gam_r * s_r)

                if tp_k == 2:
                    w_raw = w_prod * w_prod
                elif tp_k == 1:
                    w_raw = w_prod
                else:
                    w_raw = w_prod
                    for _ in range(1, tp_k):
                        w_raw = w_raw * w_prod

                valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
                if window_size > 0:
                    valid = valid & ((offs_m[:, None] - offs_n[None, :]) < window_size)
                if has_doc_ids:
                    valid = valid & (doc_m[:, None] == doc_n[None, :])

                o_ptrs = v_bh + offs_m[:, None] * d_v + offs_dv[None, :]
                mask_mdv = mask_m[:, None] & mask_dv[None, :]
                gor = tl.load(go_re_ptr + o_ptrs, mask=mask_mdv, other=0.0).to(tl.float32)
                goi = tl.load(go_im_ptr + o_ptrs, mask=mask_mdv, other=0.0).to(tl.float32)
                denom = tl.load(denom_ptr + bh64 * seq_t + offs_m, mask=mask_m, other=1.0).to(tl.float32)[:, None]
                dot_gw = tl.load(dot_gw_ptr + bh64 * seq_t + offs_m, mask=mask_m, other=0.0).to(tl.float32)[:, None]

                w = tl.where(valid, w_raw / denom, 0.0)
                w_t = tl.trans(w)
                dv_r += tl.dot(w_t, gor, input_precision=pv_prec)
                dv_i += tl.dot(w_t, goi, input_precision=pv_prec)

                dw = tl.dot(gor, tl.trans(vr), input_precision=pv_prec) + tl.dot(goi, tl.trans(vi), input_precision=pv_prec)
                du = tl.where(valid, (dw - dot_gw) / denom, 0.0)

                if tp_k == 2:
                    dp_prod = 2.0 * w_prod * du
                elif tp_k == 1:
                    dp_prod = du
                else:
                    dp_prod = tp_k * (w_raw / tl.maximum(w_prod, 1.0e-12)) * du

                for r_idx in range(0, m_h):
                    q_ptrs = qk_bh + (offs_m[:, None] * m_h + r_idx) * d_sub + offs_d[None, :]
                    k_ptrs = qk_bh + (offs_n[:, None] * m_h + r_idx) * d_sub + offs_d[None, :]
                    qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0)
                    qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
                    kr = tl.load(k_re_ptr + k_ptrs, mask=mask_nd, other=0.0)
                    ki = tl.load(k_im_ptr + k_ptrs, mask=mask_nd, other=0.0)
                    c_re = tl.dot(qr, tl.trans(kr), input_precision=qk_prec) + tl.dot(qi, tl.trans(ki), input_precision=qk_prec)
                    c_im = tl.dot(qi, tl.trans(kr), input_precision=qk_prec) - tl.dot(qr, tl.trans(ki), input_precision=qk_prec)
                    s_r = (c_re * c_re + c_im * c_im) - inv_d_sub
                    gam_r = tl.load(gam_h + r_idx).to(tl.float32)
                    u_r = 1.0 + gam_r * s_r
                    f_r = tl.maximum(min_clamp, u_r)
                    du_r = tl.where(valid & (u_r > min_clamp), dp_prod * (w_prod / f_r), 0.0)
                    tl.atomic_add(dgam_h + r_idx, tl.sum(du_r * s_r))
                    scale = 2.0 * du_r * gam_r
                    dc_re = scale * c_re
                    dc_im = scale * c_im
                    qr_f = qr.to(tl.float32)
                    qi_f = qi.to(tl.float32)
                    dk_r = tl.dot(tl.trans(dc_re), qr_f, input_precision=pv_prec) + tl.dot(tl.trans(dc_im), qi_f, input_precision=pv_prec)
                    dk_i = tl.dot(tl.trans(dc_re), qi_f, input_precision=pv_prec) - tl.dot(tl.trans(dc_im), qr_f, input_precision=pv_prec)
                    cur_kr = tl.load(dk_re_ptr + k_ptrs, mask=mask_nd, other=0.0)
                    cur_ki = tl.load(dk_im_ptr + k_ptrs, mask=mask_nd, other=0.0)
                    tl.store(dk_re_ptr + k_ptrs, cur_kr + dk_r, mask=mask_nd)
                    tl.store(dk_im_ptr + k_ptrs, cur_ki + dk_i, mask=mask_nd)

        out_dt = dv_re_ptr.dtype.element_ty
        tl.store(dv_re_ptr + v_ptrs, dv_r.to(out_dt), mask=mask_ndv)
        tl.store(dv_im_ptr + v_ptrs, dv_i.to(out_dt), mask=mask_ndv)


class _FusedTPBornAttnFn(torch.autograd.Function):
    """Rule-9 single-loop multi-register `TP-Born` complex attention (`7` args incl. `ctx`, `8` saved)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q_ri: Tensor,
        k_ri: Tensor,
        v_ri: Tensor,
        gamma: Tensor,
        eps_bht: Tensor,
        doc_meta: tuple[Any, ...],
    ) -> tuple[Tensor, ...]:
        doc_ids, boson_k, window_size, eps, return_p_noclick = doc_meta
        _, b_sz, h_num, seq_t, m_h, d_sub = q_ri.shape
        d_v = int(v_ri.shape[-1])
        out_dt = torch.get_autocast_dtype("cuda") if (q_ri.is_cuda and torch.is_autocast_enabled()) else v_ri.dtype
        qk_prec = "ieee" if (out_dt == torch.float32 and not torch.is_autocast_enabled()) else "tf32"
        pv_prec = "ieee"

        q_c = q_ri.to(dtype=out_dt).contiguous()
        k_c = k_ri.to(dtype=out_dt).contiguous()
        v_c = v_ri.to(dtype=out_dt).contiguous()
        gam_f = gamma.float().contiguous()
        eps_f = eps_bht.float().contiguous()

        has_doc = doc_ids is not None
        doc_c = doc_ids.to(device=q_ri.device, dtype=torch.int32).contiguous() if has_doc else q_c
        out_re = torch.empty((b_sz, h_num, seq_t, d_v), device=q_ri.device, dtype=out_dt)
        out_im = torch.empty((b_sz, h_num, seq_t, d_v), device=q_ri.device, dtype=out_dt)
        denom = torch.empty((b_sz, h_num, seq_t), device=q_ri.device, dtype=torch.float32)

        block_d = max(TP_TRITON_MIN_BLOCK, triton.next_power_of_2(d_sub))
        block_dv = max(TP_TRITON_MIN_BLOCK, triton.next_power_of_2(d_v))
        fwd_bm = min(TP_TRITON_FWD_BLOCK_M if block_dv <= TP_TRITON_LARGE_DV_CAP else TP_TRITON_BWD_BLOCK_M, max(TP_TRITON_MIN_BLOCK, triton.next_power_of_2(seq_t)))
        fwd_bn = min(TP_TRITON_FWD_BLOCK_N if block_dv <= TP_TRITON_LARGE_DV_CAP else TP_TRITON_BWD_BLOCK_N, max(TP_TRITON_MIN_BLOCK, triton.next_power_of_2(seq_t)))
        grid = (triton.cdiv(seq_t, fwd_bm), b_sz * h_num)

        _tp_born_complex_fwd_kernel[grid](
            q_c[0], q_c[1], k_c[0], k_c[1], v_c[0], v_c[1],
            doc_c, gam_f, eps_f, out_re, out_im, denom,
            h_num=h_num, seq_t=seq_t, m_h=m_h, d_sub=d_sub, d_v=d_v,
            tp_k=int(boson_k), window_size=int(window_size), has_doc_ids=has_doc,
            min_clamp=float(MIN_TP_FACTOR_CLAMP), qk_prec=qk_prec, pv_prec=pv_prec,
            BLOCK_M=fwd_bm, BLOCK_N=fwd_bn, BLOCK_D=block_d, BLOCK_DV=block_dv,
        )

        p_noclick = eps_f / denom
        ctx.save_for_backward(q_c, k_c, v_c, out_re, out_im, denom, gam_f, eps_f)
        ctx.doc_ids = doc_c if has_doc else None
        ctx.meta = (int(boson_k), int(window_size), has_doc, qk_prec, pv_prec, block_d, block_dv)
        ctx.in_dtypes = (q_ri.dtype, k_ri.dtype, v_ri.dtype, gamma.dtype)
        if return_p_noclick:
            return out_re, out_im, p_noclick
        ctx.mark_non_differentiable(p_noclick)
        return out_re, out_im

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out_re: Tensor,
        grad_out_im: Tensor,
        *extra_grads: Tensor,
    ) -> tuple[Tensor | None, ...]:
        q_c, k_c, v_c, out_re, out_im, denom, gam_f, eps_f = ctx.saved_tensors
        boson_k, window_size, has_doc, qk_prec, pv_prec, block_d, block_dv = ctx.meta
        q_dt, k_dt, v_dt, gam_dt = ctx.in_dtypes
        _, b_sz, h_num, seq_t, m_h, d_sub = q_c.shape
        d_v = int(v_c.shape[-1])

        gor_f = grad_out_re.float().contiguous()
        goi_f = grad_out_im.float().contiguous()
        dp_nc = extra_grads[0].float().contiguous() if (len(extra_grads) > 0 and extra_grads[0] is not None) else torch.zeros_like(denom)
        p_noclick = eps_f / denom
        dot_gw = ((gor_f * out_re.float() + goi_f * out_im.float()).sum(dim=-1) + dp_nc * p_noclick).contiguous()
        d_eps_bht = (dp_nc - dot_gw) / denom

        dq_f = torch.zeros_like(q_c, dtype=torch.float32)
        dk_f = torch.zeros_like(k_c, dtype=torch.float32)
        dv_c = torch.empty_like(v_c)
        d_gam = torch.zeros_like(gam_f, dtype=torch.float32)

        bwd_bm = min(TP_TRITON_BWD_BLOCK_M, max(TP_TRITON_MIN_BLOCK, triton.next_power_of_2(seq_t)))
        bwd_bn = min(TP_TRITON_BWD_BLOCK_N, max(TP_TRITON_MIN_BLOCK, triton.next_power_of_2(seq_t)))
        doc_ptr = ctx.doc_ids if has_doc else q_c

        grid_q = (triton.cdiv(seq_t, bwd_bm), b_sz * h_num)
        _tp_born_complex_bwd_q_kernel[grid_q](
            q_c[0], q_c[1], k_c[0], k_c[1], v_c[0], v_c[1],
            doc_ptr, gam_f, gor_f, goi_f, denom, dot_gw, dq_f[0], dq_f[1],
            h_num=h_num, seq_t=seq_t, m_h=m_h, d_sub=d_sub, d_v=d_v,
            tp_k=boson_k, window_size=window_size, has_doc_ids=has_doc,
            min_clamp=float(MIN_TP_FACTOR_CLAMP), qk_prec=qk_prec, pv_prec=pv_prec,
            BLOCK_M=bwd_bm, BLOCK_N=bwd_bn, BLOCK_D=block_d, BLOCK_DV=block_dv,
        )

        grid_kv = (triton.cdiv(seq_t, bwd_bn), b_sz * h_num)
        _tp_born_complex_bwd_kv_kernel[grid_kv](
            q_c[0], q_c[1], k_c[0], k_c[1], v_c[0], v_c[1],
            doc_ptr, gam_f, gor_f, goi_f, denom, dot_gw, dk_f[0], dk_f[1], dv_c[0], dv_c[1], d_gam,
            h_num=h_num, seq_t=seq_t, m_h=m_h, d_sub=d_sub, d_v=d_v,
            tp_k=boson_k, window_size=window_size, has_doc_ids=has_doc,
            min_clamp=float(MIN_TP_FACTOR_CLAMP), qk_prec=qk_prec, pv_prec=pv_prec,
            BLOCK_M=bwd_bm, BLOCK_N=bwd_bn, BLOCK_D=block_d, BLOCK_DV=block_dv,
        )

        return (
            dq_f.to(dtype=q_dt) if ctx.needs_input_grad[0] else None,
            dk_f.to(dtype=k_dt) if ctx.needs_input_grad[1] else None,
            dv_c.to(dtype=v_dt) if ctx.needs_input_grad[2] else None,
            d_gam.to(dtype=gam_dt) if ctx.needs_input_grad[3] else None,
            d_eps_bht if ctx.needs_input_grad[4] else None,
            None,
        )


def _eager_tp_born_complex_attn(
    q_pair: tuple[Tensor, Tensor],
    k_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    gamma: Tensor,
    eps_bht: Tensor,
    doc_ids: Tensor | None = None,
    cfg: TPBornAttnConfig | None = None,
) -> tuple[Tensor, ...]:
    """Query-chunked exact CPU/`float64` reference for multi-register `TP-Born` attention (`<= 8` args)."""
    c = cfg if cfg is not None else TPBornAttnConfig()
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    _, h_num, seq_t, m_h, d_sub = q_re.shape

    acc_dt = torch.float64 if q_re.dtype == torch.float64 else torch.float32
    out_dt = torch.get_autocast_dtype("cuda") if (q_re.is_cuda and torch.is_autocast_enabled()) else v_re.dtype

    qr_f = q_re.permute(0, 1, 3, 2, 4).to(dtype=acc_dt)
    qi_f = q_im.permute(0, 1, 3, 2, 4).to(dtype=acc_dt)
    kr_f = k_re.permute(0, 1, 3, 2, 4).to(dtype=acc_dt)
    ki_f = k_im.permute(0, 1, 3, 2, 4).to(dtype=acc_dt)
    vr_f, vi_f = v_re.to(dtype=acc_dt), v_im.to(dtype=acc_dt)
    gam_f = gamma.to(dtype=acc_dt).view(1, h_num, m_h, 1, 1)
    eps_f = eps_bht.to(dtype=acc_dt).unsqueeze(-1)
    inv_d = 1.0 / float(d_sub)

    q_chunk = max(1, min(seq_t, int(c.query_chunk_size)))
    t_all = torch.arange(seq_t, device=q_re.device, dtype=torch.long)
    k_int = int(c.boson_k)
    out_re_chunks: list[Tensor] = []
    out_im_chunks: list[Tensor] = []
    pnc_chunks: list[Tensor] = []

    for t0 in range(0, seq_t, q_chunk):
        t1 = min(seq_t, t0 + q_chunk)
        k_lo = 0 if c.window_size <= 0 else max(0, t0 - int(c.window_size) + 1)

        qr_c, qi_c = qr_f[:, :, :, t0:t1, :], qi_f[:, :, :, t0:t1, :]
        kr_t, ki_t = kr_f[:, :, :, k_lo:t1, :].transpose(-1, -2), ki_f[:, :, :, k_lo:t1, :].transpose(-1, -2)
        vr_c, vi_c = vr_f[:, :, k_lo:t1, :], vi_f[:, :, k_lo:t1, :]

        c_re = torch.matmul(qr_c, kr_t) + torch.matmul(qi_c, ki_t)
        c_im = torch.matmul(qi_c, kr_t) - torch.matmul(qr_c, ki_t)
        s_reg = (c_re * c_re + c_im * c_im) - inv_d
        f_reg = torch.maximum(1.0 + gam_f * s_reg, s_reg.new_tensor(MIN_TP_FACTOR_CLAMP))
        w_prod = f_reg.prod(dim=2)

        if k_int == 2:
            w_raw = w_prod * w_prod
        elif k_int == 1:
            w_raw = w_prod
        else:
            w_raw = w_prod
            for _ in range(1, k_int):
                w_raw = w_raw * w_prod

        t_pos = t_all[t0:t1].view(1, 1, t1 - t0, 1)
        s_pos = t_all[k_lo:t1].view(1, 1, 1, t1 - k_lo)
        valid = s_pos <= t_pos
        if c.window_size > 0:
            valid = valid & ((t_pos - s_pos) < int(c.window_size))
        if doc_ids is not None:
            valid = valid & (doc_ids[:, None, t0:t1, None] == doc_ids[:, None, None, k_lo:t1])

        u = torch.where(valid, w_raw, w_raw.new_zeros(()))
        denom = torch.maximum(u.sum(dim=-1, keepdim=True) + eps_f[:, :, t0:t1, :], u.new_tensor(float(c.eps)))
        out_re_chunks.append((torch.matmul(u, vr_c) / denom).to(dtype=out_dt))
        out_im_chunks.append((torch.matmul(u, vi_c) / denom).to(dtype=out_dt))
        if c.return_p_noclick:
            pnc_chunks.append((eps_f[:, :, t0:t1, :] / denom).squeeze(-1).to(dtype=acc_dt))

    out_re = out_re_chunks[0] if len(out_re_chunks) == 1 else torch.cat(out_re_chunks, dim=2)
    out_im = out_im_chunks[0] if len(out_im_chunks) == 1 else torch.cat(out_im_chunks, dim=2)
    if c.return_p_noclick:
        pnc = pnc_chunks[0] if len(pnc_chunks) == 1 else torch.cat(pnc_chunks, dim=2)
        return out_re, out_im, pnc
    return out_re, out_im


def flash_causal_tp_born_complex_attn(
    q_pair: tuple[Tensor, Tensor],
    k_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    gamma: Tensor,
    doc_ids: Tensor | None = None,
    vac_floor: Tensor | None = None,
    cfg: TPBornAttnConfig | None = None,
) -> tuple[Tensor, ...]:
    """Execute `<BOS>` + sliding-window multi-register `TP-Born` complex attention (`<= 8` args)."""
    c = cfg if cfg is not None else TPBornAttnConfig()
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    b_sz, h_num, seq_t, m_h, d_sub = q_re.shape
    d_v = int(v_re.shape[-1])
    gam_hm = gamma.expand(h_num, m_h)
    eps_bht = _build_eps_vac_bht(vac_floor, b_sz, h_num, seq_t, doc_ids, c)

    use_triton = (
        HAS_TRITON
        and q_re.is_cuda
        and q_re.dtype != torch.float64
        and not torch.compiler.is_compiling()
        and 1 <= m_h <= TP_TRITON_MAX_M_H
        and d_sub <= TP_TRITON_MAX_D_SUB
        and d_v <= TP_TRITON_MAX_D_V
    )
    if use_triton:
        q_ri = torch.stack([q_re, q_im], dim=0)
        k_ri = torch.stack([k_re, k_im], dim=0)
        v_ri = torch.stack([v_re, v_im], dim=0)
        doc_meta = (doc_ids, int(c.boson_k), int(c.window_size), float(c.eps), bool(c.return_p_noclick))
        return _FusedTPBornAttnFn.apply(q_ri, k_ri, v_ri, gam_hm, eps_bht, doc_meta)  # type: ignore[return-value]

    return _eager_tp_born_complex_attn(
        (q_re, q_im), (k_re, k_im), (v_re, v_im), gam_hm, eps_bht, doc_ids=doc_ids, cfg=c
    )


__all__ = [
    "DEFAULT_TP_BORN_EPS",
    "MIN_TP_FACTOR_CLAMP",
    "TPBornAttnConfig",
    "_eager_tp_born_complex_attn",
    "compute_windowed_doc_token_counts",
    "flash_causal_tp_born_complex_attn",
]
