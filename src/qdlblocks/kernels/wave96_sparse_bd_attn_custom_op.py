r"""Zero-Graph-Break `torch.library.custom_op` Sparse Hard-Block Born Attention (`Wave 96` / `Plan 116`).

When to Use This Building Block:
- Use `wave96_sparse_bd_attn` and `Wave96SparseBDAttnConfig` inside `Wave96QuantumBlock` /
  `Wave96QuantumSpeedrunGPT` whenever training or evaluating sparse hard-block Joint AR+BD
  (`mode="sparse_joint"` on `[x_0 || z_t]` of length `L + K_hard * block_size` in `1.25xL–1.50xL`).
- Non-`sparse_joint` modes (`pure_ar`, `joint_2l`, `kv_cached_block`, `kv_cached_ar`) delegate
  directly to Wave 95's `fat_born_attn`, keeping Wave 95 files completely unmodified (Rule 6).

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_116.md` / `Wave 96` M3):
- Extends `fat_born_attn` to arbitrary non-contiguous packed noisy block indices
  `z_block_orig_idx` `(B, K_hard)`:
  1. Clean queries `0 <= q < L` attend causally (`k <= q`) within `x_0` (`0` attention to `z_t`).
  2. Noisy queries `L <= q < L + K_hard * B_blk` belonging to original block
     `b_orig = z_block_orig_idx[b, (q - L) // B_blk]` attend strictly causally to clean prefix
     `x_0` (`0 <= k < b_orig * B_blk`, `M_OBC`) and bidirectionally within their own slot
     (`slot_q == slot_k`, `M_BD`), subject to `<BOS>` document isolation (`doc_q == doc_k`) and
     `3:1` hybrid sliding-window `pos_q - pos_k < window_size`.
- Packs `(denom, dot_gw)` into `denom_dot_gw` so `_wave96_sparse_bd_attn_bwd_op` stays within
  the `<= 8` argument ceiling (Rule 2), uses native BF16 Tensor-Core `tl.dot` with `float32`
  accumulation, and falls back cleanly to exact split-`(re, im)` `torch.matmul` under CPU,
  `float64` gradcheck, or `StrictQuantumDispatchMode` / `FlopCounterMode`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor

from .fat_born_attn_custom_op import FatBornAttnConfig, FatCleanMaskMode, fat_born_attn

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
# Synchronized with EXPERIMENT_PLAN_116.md Section 3
# ==============================================================================
SPARSE_BD_ATTN_EPS: float = 1.0e-6
SPARSE_BD_EAGER_QUERY_CHUNK: int = 256
SPARSE_BD_TRITON_MIN_BLOCK: int = 16
SPARSE_BD_FWD_BLOCK_M: int = 64
SPARSE_BD_FWD_BLOCK_N: int = 32
SPARSE_BD_BWD_BLOCK_M: int = 32
SPARSE_BD_BWD_BLOCK_N: int = 32
SPARSE_BD_XL_HEAD_DIM: int = 128
SPARSE_BD_SLOT_LOAD_WIDTH: int = 32
SPARSE_BD_MODE_SPARSE_JOINT: int = 4

_TILE_CACHE: dict[tuple[int, int, int, int, bool], tuple[int, int, int, int]] = {}

Wave96SparseBDMode = Literal["pure_ar", "joint_2l", "kv_cached_block", "kv_cached_ar", "sparse_joint"]


@dataclass(frozen=True)
class Wave96SparseBDAttnConfig:
    """Configuration for `wave96_sparse_bd_attn` (`<= 8` fields, Rule 2)."""

    mode: Wave96SparseBDMode = "sparse_joint"
    window_size: int = 0
    block_size: int = 16
    clean_mask_mode: FatCleanMaskMode = "token_causal"
    base_seq_len: int = 0
    eps: float = SPARSE_BD_ATTN_EPS
    use_triton: bool = True
    query_chunk_size: int = SPARSE_BD_EAGER_QUERY_CHUNK


def _resolve_sparse_bd_meta(
    seq_q: int,
    seq_k: int,
    z_block_orig_idx: Tensor | None,
    cfg: Wave96SparseBDAttnConfig,
) -> list[int]:
    """Validate geometry and pack `[mode, window, block_size, clean_bc, base_len, 0, k_hard]`."""
    if seq_q != seq_k:
        raise ValueError(f"sparse_joint requires seq_q == seq_k, got {seq_q} vs {seq_k}")
    if z_block_orig_idx is None or z_block_orig_idx.ndim != 2:
        raise ValueError("sparse_joint requires z_block_orig_idx with shape (B, K_hard)")
    base_len = int(cfg.base_seq_len)
    block_size = int(cfg.block_size)
    k_hard = int(z_block_orig_idx.size(1))
    if base_len < 1 or block_size < 1 or k_hard < 1:
        raise ValueError(f"Invalid sparse_joint dimensions: base_len={base_len}, block_size={block_size}, k_hard={k_hard}")
    expected_len = base_len + k_hard * block_size
    if seq_q != expected_len:
        raise ValueError(f"sparse_joint seq_len ({seq_q}) != base_len ({base_len}) + k_hard*block_size ({k_hard*block_size})")
    clean_bc = 1 if cfg.clean_mask_mode == "block_causal" else 0
    return [SPARSE_BD_MODE_SPARSE_JOINT, int(cfg.window_size), block_size, clean_bc, base_len, 0, k_hard]


if HAS_TRITON:

    @triton.jit
    def _sparse_pos_blk_slot(
        offs,
        mask,
        z_orig_ptr,
        pid_b: int,
        base_len: int,
        k_hard: int,
        BLOCK_DIFF_SIZE: tl.constexpr,
    ):
        """Map canvas indices `offs` to `(pos, blk, slot_id, is_noisy)` via `z_block_orig_idx`."""
        is_noisy = offs >= base_len
        slot_raw = (offs - base_len) // BLOCK_DIFF_SIZE
        slot_clamped = tl.minimum(tl.maximum(slot_raw, 0), k_hard - 1)
        b_orig = tl.load(z_orig_ptr + pid_b * k_hard + slot_clamped, mask=is_noisy & mask, other=0).to(tl.int32)
        pos = tl.where(is_noisy, b_orig * BLOCK_DIFF_SIZE + ((offs - base_len) % BLOCK_DIFF_SIZE), offs)
        blk = tl.where(is_noisy, b_orig, offs // BLOCK_DIFF_SIZE)
        slot_id = tl.where(is_noisy, slot_raw, -1)
        return pos, blk, slot_id, is_noisy

    @triton.jit
    def _sparse_valid_mask_tile(
        mask_m,
        mask_n,
        doc_m,
        doc_n,
        pos_m,
        blk_m,
        slot_m,
        q_noisy,
        pos_n,
        blk_n,
        slot_n,
        k_noisy,
        CLEAN_BLOCK_CAUSAL: tl.constexpr,
        WINDOW_SIZE: tl.constexpr,
        HAS_DOC_IDS: tl.constexpr,
    ):
        """Evaluate exact sparse hard-block causal/OBC/BD + sliding-window + `<BOS>` doc mask."""
        if CLEAN_BLOCK_CAUSAL:
            clean_ok = (~q_noisy[:, None]) & (~k_noisy[None, :]) & (blk_n[None, :] <= blk_m[:, None])
            clean_bidir = (~q_noisy[:, None]) & (~k_noisy[None, :]) & (blk_n[None, :] == blk_m[:, None])
        else:
            clean_ok = (~q_noisy[:, None]) & (~k_noisy[None, :]) & (pos_n[None, :] <= pos_m[:, None])
            clean_bidir = False
        obc_ok = q_noisy[:, None] & (~k_noisy[None, :]) & (blk_n[None, :] < blk_m[:, None])
        bd_ok = q_noisy[:, None] & k_noisy[None, :] & (slot_n[None, :] == slot_m[:, None])
        valid = clean_ok | obc_ok | bd_ok
        if WINDOW_SIZE > 0:
            if CLEAN_BLOCK_CAUSAL:
                valid = valid & (((pos_m[:, None] - pos_n[None, :]) < WINDOW_SIZE) | (bd_ok | clean_bidir))
            else:
                valid = valid & (((pos_m[:, None] - pos_n[None, :]) < WINDOW_SIZE) | bd_ok)
        valid = valid & (mask_m[:, None] & mask_n[None, :])
        if HAS_DOC_IDS:
            valid = valid & (doc_m[:, None] == doc_n[None, :])
        return valid

    @triton.jit
    def _sparse_joint_key_ranges(
        start_m: int,
        end_m: int,
        base_len: int,
        seq_k: int,
        k_hard: int,
        z_orig_ptr,
        pid_b: int,
        BLOCK_DIFF_SIZE: tl.constexpr,
        CLEAN_BLOCK_CAUSAL: tl.constexpr,
        WINDOW_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SLOT_WIDTH: tl.constexpr,
    ):
        """Compute clean `[c_lo, c_hi)` and noisy `[n_lo, n_hi)` key tile bounds for query tile."""
        has_clean_q = start_m < base_len
        c_end = tl.minimum(tl.maximum(end_m, start_m + 1), base_len)
        c_b_min = start_m // BLOCK_DIFF_SIZE
        c_b_max = (c_end - 1) // BLOCK_DIFF_SIZE
        if CLEAN_BLOCK_CAUSAL:
            hi_clean_q = tl.minimum(base_len, (c_b_max + 1) * BLOCK_DIFF_SIZE)
            lo_clean_q = (
                0
                if WINDOW_SIZE <= 0
                else tl.minimum(c_b_min * BLOCK_DIFF_SIZE, tl.maximum(0, start_m - WINDOW_SIZE + 1))
            )
        else:
            hi_clean_q = c_end
            lo_clean_q = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, start_m - WINDOW_SIZE + 1)

        has_noisy_q = end_m > base_len
        n_q_start = tl.maximum(start_m, base_len) - base_len
        n_q_end = tl.maximum(end_m, base_len + 1) - base_len
        s_min = n_q_start // BLOCK_DIFF_SIZE
        s_max = (n_q_end - 1) // BLOCK_DIFF_SIZE

        s_offs = s_min + tl.arange(0, SLOT_WIDTH)
        s_valid = has_noisy_q & (s_offs <= s_max) & (s_offs < k_hard)
        s_safe = tl.where(s_valid, s_offs, 0)
        b_vals = tl.load(z_orig_ptr + pid_b * k_hard + s_safe, mask=s_valid, other=0).to(tl.int32)
        b_min_tile = tl.min(tl.where(s_valid, b_vals, base_len), axis=0)
        b_max_tile = tl.max(tl.where(s_valid, b_vals, 0), axis=0)

        hi_obc = tl.minimum(base_len, b_max_tile * BLOCK_DIFF_SIZE)
        lo_obc = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, b_min_tile * BLOCK_DIFF_SIZE - WINDOW_SIZE + 1)
        obc_active = has_noisy_q & (hi_obc > lo_obc)

        eff_lo_c = tl.where(has_clean_q, lo_clean_q, base_len)
        eff_hi_c = tl.where(has_clean_q, hi_clean_q, 0)
        eff_lo_o = tl.where(obc_active, lo_obc, base_len)
        eff_hi_o = tl.where(obc_active, hi_obc, 0)
        c_lo_raw = tl.minimum(eff_lo_c, eff_lo_o)
        c_hi = tl.maximum(eff_hi_c, eff_hi_o)
        c_lo = tl.minimum(c_hi, (c_lo_raw // BLOCK_N) * BLOCK_N)

        n_lo_raw = base_len + s_min * BLOCK_DIFF_SIZE
        n_hi = tl.where(has_noisy_q, tl.minimum(seq_k, base_len + (s_max + 1) * BLOCK_DIFF_SIZE), 0)
        n_lo = tl.where(has_noisy_q, tl.minimum(n_hi, (n_lo_raw // BLOCK_N) * BLOCK_N), 0)
        return c_lo, c_hi, n_lo, n_hi

    @triton.jit
    def _sparse_joint_query_ranges(
        start_n: int,
        end_n: int,
        base_len: int,
        seq_q: int,
        BLOCK_DIFF_SIZE: tl.constexpr,
        CLEAN_BLOCK_CAUSAL: tl.constexpr,
        WINDOW_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Compute clean `[mc_lo, mc_hi)` and noisy `[mn_lo, mn_hi)` query tile bounds for key tile."""
        has_clean_k = start_n < base_len
        kc_start = tl.minimum(start_n, base_len - 1)
        kc_end = tl.minimum(tl.maximum(end_n, start_n + 1), base_len)
        kcb_min = kc_start // BLOCK_DIFF_SIZE
        kcb_max = (kc_end - 1) // BLOCK_DIFF_SIZE
        if CLEAN_BLOCK_CAUSAL:
            mc_lo_raw = kcb_min * BLOCK_DIFF_SIZE
            mc_hi_raw = (
                base_len
                if WINDOW_SIZE <= 0
                else tl.minimum(base_len, tl.maximum(kc_end + WINDOW_SIZE - 1, (kcb_max + 1) * BLOCK_DIFF_SIZE))
            )
        else:
            mc_lo_raw = kc_start
            mc_hi_raw = base_len if WINDOW_SIZE <= 0 else tl.minimum(base_len, kc_end + WINDOW_SIZE - 1)
        mc_hi = tl.where(has_clean_k, mc_hi_raw, 0)
        mc_lo = tl.where(has_clean_k, tl.minimum(mc_hi, (mc_lo_raw // BLOCK_M) * BLOCK_M), 0)

        obc_active = has_clean_k & (base_len < seq_q)
        has_noisy_k = end_n > base_len
        kn_start = tl.maximum(start_n, base_len) - base_len
        kn_end = tl.maximum(end_n, base_len + 1) - base_len
        knb_min = kn_start // BLOCK_DIFF_SIZE
        knb_max = (kn_end - 1) // BLOCK_DIFF_SIZE
        mn_bd_lo = base_len + knb_min * BLOCK_DIFF_SIZE
        mn_bd_hi = tl.minimum(seq_q, base_len + (knb_max + 1) * BLOCK_DIFF_SIZE)
        bd_active = has_noisy_k & (mn_bd_lo < mn_bd_hi)

        mn_lo_raw = tl.minimum(tl.where(obc_active, base_len, seq_q), tl.where(bd_active, mn_bd_lo, seq_q))
        mn_hi = tl.maximum(tl.where(obc_active, seq_q, 0), tl.where(bd_active, mn_bd_hi, 0))
        mn_lo = tl.minimum(mn_hi, (mn_lo_raw // BLOCK_M) * BLOCK_M)
        return mc_lo, mc_hi, mn_lo, mn_hi

    @triton.jit
    def _sparse_bd_attn_fwd_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, z_orig_ptr, vac_ptr, out_re_ptr, out_im_ptr, denom_ptr,
        h_num: int, seq_q: int, seq_k: int, base_len: int, k_hard: int, d_h: int, eps: float,
        BLOCK_DIFF_SIZE: tl.constexpr, CLEAN_BLOCK_CAUSAL: tl.constexpr,
        WINDOW_SIZE: tl.constexpr, HAS_DOC_IDS: tl.constexpr, PER_HEAD_VAC: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, SLOT_WIDTH: tl.constexpr,
    ):
        pid_m, pid_b, pid_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        start_m = pid_m * BLOCK_M
        end_m = tl.minimum(seq_q, start_m + BLOCK_M)
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < seq_q
        mask_d = offs_d < d_h
        mask_md = mask_m[:, None] & mask_d[None, :]

        bh_idx = pid_b * h_num + pid_h
        q_bh_base = bh_idx * seq_q * d_h
        k_bh_base = bh_idx * seq_k * d_h
        q_ptrs = q_bh_base + offs_m[:, None] * d_h + offs_d[None, :]
        qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0)
        qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
        dot_dtype = qr.dtype

        doc_base = pid_b * seq_k
        doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m
        pos_m, blk_m, slot_m, q_noisy = _sparse_pos_blk_slot(
            offs_m, mask_m, z_orig_ptr, pid_b, base_len, k_hard, BLOCK_DIFF_SIZE
        )

        acc_re = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        acc_im = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        z_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        c_lo, c_hi, n_lo, n_hi = _sparse_joint_key_ranges(
            start_m, end_m, base_len, seq_k, k_hard, z_orig_ptr, pid_b,
            BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, BLOCK_N, SLOT_WIDTH,
        )
        clean_lim = tl.minimum(seq_k, base_len)
        for start_n in range(c_lo, c_hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < clean_lim
            mask_nd = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = k_bh_base + offs_n[:, None] * d_h + offs_d[None, :]
            kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            c_re = tl.dot(qr, tl.trans(kr)) + tl.dot(qi, tl.trans(ki))
            c_im = tl.dot(qi, tl.trans(kr)) - tl.dot(qr, tl.trans(ki))
            mag_sq = c_re * c_re + c_im * c_im
            doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n
            valid = _sparse_valid_mask_tile(
                mask_m, mask_n, doc_m, doc_n,
                pos_m, blk_m, slot_m, q_noisy,
                offs_n, offs_n // BLOCK_DIFF_SIZE, offs_n - offs_n - 1, offs_n >= base_len,
                CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
            )
            u = tl.where(valid, mag_sq * mag_sq, 0.0)
            z_acc += tl.sum(u, axis=1)
            u_d = u.to(dot_dtype)
            acc_re += tl.dot(u_d, vr)
            acc_im += tl.dot(u_d, vi)

        for start_n in range(n_lo, n_hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = (offs_n >= base_len) & (offs_n < seq_k)
            mask_nd = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = k_bh_base + offs_n[:, None] * d_h + offs_d[None, :]
            kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            c_re = tl.dot(qr, tl.trans(kr)) + tl.dot(qi, tl.trans(ki))
            c_im = tl.dot(qi, tl.trans(kr)) - tl.dot(qr, tl.trans(ki))
            mag_sq = c_re * c_re + c_im * c_im
            doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n
            pos_n, blk_n, slot_n, k_noisy = _sparse_pos_blk_slot(
                offs_n, mask_n, z_orig_ptr, pid_b, base_len, k_hard, BLOCK_DIFF_SIZE
            )
            valid = _sparse_valid_mask_tile(
                mask_m, mask_n, doc_m, doc_n,
                pos_m, blk_m, slot_m, q_noisy,
                pos_n, blk_n, slot_n, k_noisy,
                CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
            )
            u = tl.where(valid, mag_sq * mag_sq, 0.0)
            z_acc += tl.sum(u, axis=1)
            u_d = u.to(dot_dtype)
            acc_re += tl.dot(u_d, vr)
            acc_im += tl.dot(u_d, vi)

        vac_h = tl.load(vac_ptr + pid_h).to(tl.float32) if PER_HEAD_VAC else tl.load(vac_ptr).to(tl.float32)
        denom = tl.maximum(z_acc + vac_h, eps)
        inv_denom = 1.0 / denom[:, None]
        out_dtype = out_re_ptr.dtype.element_ty
        tl.store(out_re_ptr + q_ptrs, (acc_re * inv_denom).to(out_dtype), mask=mask_md)
        tl.store(out_im_ptr + q_ptrs, (acc_im * inv_denom).to(out_dtype), mask=mask_md)
        tl.store(denom_ptr + bh_idx * seq_q + offs_m, denom, mask=mask_m)

    @triton.jit
    def _sparse_bd_attn_bwd_q_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, z_orig_ptr, go_re_ptr, go_im_ptr, denom_ptr, dot_gw_ptr, dq_re_ptr, dq_im_ptr,
        h_num: int, seq_q: int, seq_k: int, base_len: int, k_hard: int, d_h: int,
        BLOCK_DIFF_SIZE: tl.constexpr, CLEAN_BLOCK_CAUSAL: tl.constexpr,
        WINDOW_SIZE: tl.constexpr, HAS_DOC_IDS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, SLOT_WIDTH: tl.constexpr,
    ):
        pid_m, pid_b, pid_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        start_m = pid_m * BLOCK_M
        end_m = tl.minimum(seq_q, start_m + BLOCK_M)
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < seq_q
        mask_d = offs_d < d_h
        mask_md = mask_m[:, None] & mask_d[None, :]

        bh_idx = pid_b * h_num + pid_h
        q_bh_base, k_bh_base = bh_idx * seq_q * d_h, bh_idx * seq_k * d_h
        q_ptrs = q_bh_base + offs_m[:, None] * d_h + offs_d[None, :]
        qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0)
        qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
        gv_r = tl.load(go_re_ptr + q_ptrs, mask=mask_md, other=0.0)
        gv_i = tl.load(go_im_ptr + q_ptrs, mask=mask_md, other=0.0)
        dot_dtype = qr.dtype

        row_ptrs = bh_idx * seq_q + offs_m
        inv_denom = 1.0 / tl.load(denom_ptr + row_ptrs, mask=mask_m, other=1.0).to(tl.float32)[:, None]
        dot_gw = tl.load(dot_gw_ptr + row_ptrs, mask=mask_m, other=0.0).to(tl.float32)[:, None]

        doc_base = pid_b * seq_k
        doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m
        pos_m, blk_m, slot_m, q_noisy = _sparse_pos_blk_slot(
            offs_m, mask_m, z_orig_ptr, pid_b, base_len, k_hard, BLOCK_DIFF_SIZE
        )
        dq_r = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        dq_i = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        c_lo, c_hi, n_lo, n_hi = _sparse_joint_key_ranges(
            start_m, end_m, base_len, seq_k, k_hard, z_orig_ptr, pid_b,
            BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, BLOCK_N, SLOT_WIDTH,
        )
        clean_lim = tl.minimum(seq_k, base_len)
        for start_n in range(c_lo, c_hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < clean_lim
            mask_nd = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = k_bh_base + offs_n[:, None] * d_h + offs_d[None, :]
            kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            c_re = tl.dot(qr, tl.trans(kr)) + tl.dot(qi, tl.trans(ki))
            c_im = tl.dot(qi, tl.trans(kr)) - tl.dot(qr, tl.trans(ki))
            mag_sq = c_re * c_re + c_im * c_im
            doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n
            valid = _sparse_valid_mask_tile(
                mask_m, mask_n, doc_m, doc_n,
                pos_m, blk_m, slot_m, q_noisy,
                offs_n, offs_n // BLOCK_DIFF_SIZE, offs_n - offs_n - 1, offs_n >= base_len,
                CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
            )
            dw = tl.dot(gv_r, tl.trans(vr)) + tl.dot(gv_i, tl.trans(vi))
            du = tl.where(valid, (dw - dot_gw) * inv_denom, 0.0)
            sc = 4.0 * du * mag_sq
            dc_re = (sc * c_re).to(dot_dtype)
            dc_im = (sc * c_im).to(dot_dtype)
            dq_r += tl.dot(dc_re, kr) - tl.dot(dc_im, ki)
            dq_i += tl.dot(dc_re, ki) + tl.dot(dc_im, kr)

        for start_n in range(n_lo, n_hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = (offs_n >= base_len) & (offs_n < seq_k)
            mask_nd = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = k_bh_base + offs_n[:, None] * d_h + offs_d[None, :]
            kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            c_re = tl.dot(qr, tl.trans(kr)) + tl.dot(qi, tl.trans(ki))
            c_im = tl.dot(qi, tl.trans(kr)) - tl.dot(qr, tl.trans(ki))
            mag_sq = c_re * c_re + c_im * c_im
            doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n
            pos_n, blk_n, slot_n, k_noisy = _sparse_pos_blk_slot(
                offs_n, mask_n, z_orig_ptr, pid_b, base_len, k_hard, BLOCK_DIFF_SIZE
            )
            valid = _sparse_valid_mask_tile(
                mask_m, mask_n, doc_m, doc_n,
                pos_m, blk_m, slot_m, q_noisy,
                pos_n, blk_n, slot_n, k_noisy,
                CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
            )
            dw = tl.dot(gv_r, tl.trans(vr)) + tl.dot(gv_i, tl.trans(vi))
            du = tl.where(valid, (dw - dot_gw) * inv_denom, 0.0)
            sc = 4.0 * du * mag_sq
            dc_re = (sc * c_re).to(dot_dtype)
            dc_im = (sc * c_im).to(dot_dtype)
            dq_r += tl.dot(dc_re, kr) - tl.dot(dc_im, ki)
            dq_i += tl.dot(dc_re, ki) + tl.dot(dc_im, kr)

        out_dtype = dq_re_ptr.dtype.element_ty
        tl.store(dq_re_ptr + q_ptrs, dq_r.to(out_dtype), mask=mask_md)
        tl.store(dq_im_ptr + q_ptrs, dq_i.to(out_dtype), mask=mask_md)

    @triton.jit
    def _sparse_bd_attn_bwd_kv_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, z_orig_ptr, go_re_ptr, go_im_ptr, denom_ptr, dot_gw_ptr,
        dk_re_ptr, dk_im_ptr, dv_re_ptr, dv_im_ptr,
        h_num: int, seq_q: int, seq_k: int, base_len: int, k_hard: int, d_h: int,
        BLOCK_DIFF_SIZE: tl.constexpr, CLEAN_BLOCK_CAUSAL: tl.constexpr,
        WINDOW_SIZE: tl.constexpr, HAS_DOC_IDS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_n, pid_b, pid_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        start_n = pid_n * BLOCK_N
        end_n = tl.minimum(seq_k, start_n + BLOCK_N)
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_n = offs_n < seq_k
        mask_d = offs_d < d_h
        mask_nd = mask_n[:, None] & mask_d[None, :]

        bh_idx = pid_b * h_num + pid_h
        q_bh_base, k_bh_base = bh_idx * seq_q * d_h, bh_idx * seq_k * d_h
        kv_ptrs = k_bh_base + offs_n[:, None] * d_h + offs_d[None, :]
        kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
        ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
        vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0)
        vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0)
        dot_dtype = kr.dtype

        doc_base = pid_b * seq_k
        doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n
        pos_n, blk_n, slot_n, k_noisy = _sparse_pos_blk_slot(
            offs_n, mask_n, z_orig_ptr, pid_b, base_len, k_hard, BLOCK_DIFF_SIZE
        )
        dk_r = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dk_i = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv_r = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv_i = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

        mc_lo, mc_hi, mn_lo, mn_hi = _sparse_joint_query_ranges(
            start_n, end_n, base_len, seq_q, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, BLOCK_M
        )
        clean_q_lim = tl.minimum(seq_q, base_len)
        for start_m in range(mc_lo, mc_hi, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < clean_q_lim
            mask_md = mask_m[:, None] & mask_d[None, :]
            q_ptrs = q_bh_base + offs_m[:, None] * d_h + offs_d[None, :]
            qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0)
            qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
            gv_r = tl.load(go_re_ptr + q_ptrs, mask=mask_md, other=0.0)
            gv_i = tl.load(go_im_ptr + q_ptrs, mask=mask_md, other=0.0)
            row_ptrs = bh_idx * seq_q + offs_m
            inv_denom = 1.0 / tl.load(denom_ptr + row_ptrs, mask=mask_m, other=1.0).to(tl.float32)[:, None]
            dot_gw = tl.load(dot_gw_ptr + row_ptrs, mask=mask_m, other=0.0).to(tl.float32)[:, None]
            c_re = tl.dot(qr, tl.trans(kr)) + tl.dot(qi, tl.trans(ki))
            c_im = tl.dot(qi, tl.trans(kr)) - tl.dot(qr, tl.trans(ki))
            mag_sq = c_re * c_re + c_im * c_im
            doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m
            valid = _sparse_valid_mask_tile(
                mask_m, mask_n, doc_m, doc_n,
                offs_m, offs_m // BLOCK_DIFF_SIZE, offs_m - offs_m - 1, offs_m >= base_len,
                pos_n, blk_n, slot_n, k_noisy,
                CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
            )
            u = tl.where(valid, mag_sq * mag_sq, 0.0)
            w_d = (u * inv_denom).to(dot_dtype)
            dv_r += tl.dot(tl.trans(w_d), gv_r)
            dv_i += tl.dot(tl.trans(w_d), gv_i)
            dw = tl.dot(gv_r, tl.trans(vr)) + tl.dot(gv_i, tl.trans(vi))
            du = tl.where(valid, (dw - dot_gw) * inv_denom, 0.0)
            sc = 4.0 * du * mag_sq
            dc_re = (sc * c_re).to(dot_dtype)
            dc_im = (sc * c_im).to(dot_dtype)
            dk_r += tl.dot(tl.trans(dc_re), qr) + tl.dot(tl.trans(dc_im), qi)
            dk_i += tl.dot(tl.trans(dc_re), qi) - tl.dot(tl.trans(dc_im), qr)

        for start_m in range(mn_lo, mn_hi, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = (offs_m >= base_len) & (offs_m < seq_q)
            mask_md = mask_m[:, None] & mask_d[None, :]
            q_ptrs = q_bh_base + offs_m[:, None] * d_h + offs_d[None, :]
            qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0)
            qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
            gv_r = tl.load(go_re_ptr + q_ptrs, mask=mask_md, other=0.0)
            gv_i = tl.load(go_im_ptr + q_ptrs, mask=mask_md, other=0.0)
            row_ptrs = bh_idx * seq_q + offs_m
            inv_denom = 1.0 / tl.load(denom_ptr + row_ptrs, mask=mask_m, other=1.0).to(tl.float32)[:, None]
            dot_gw = tl.load(dot_gw_ptr + row_ptrs, mask=mask_m, other=0.0).to(tl.float32)[:, None]
            c_re = tl.dot(qr, tl.trans(kr)) + tl.dot(qi, tl.trans(ki))
            c_im = tl.dot(qi, tl.trans(kr)) - tl.dot(qr, tl.trans(ki))
            mag_sq = c_re * c_re + c_im * c_im
            doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m
            pos_m, blk_m, slot_m, q_noisy = _sparse_pos_blk_slot(
                offs_m, mask_m, z_orig_ptr, pid_b, base_len, k_hard, BLOCK_DIFF_SIZE
            )
            valid = _sparse_valid_mask_tile(
                mask_m, mask_n, doc_m, doc_n,
                pos_m, blk_m, slot_m, q_noisy,
                pos_n, blk_n, slot_n, k_noisy,
                CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
            )
            u = tl.where(valid, mag_sq * mag_sq, 0.0)
            w_d = (u * inv_denom).to(dot_dtype)
            dv_r += tl.dot(tl.trans(w_d), gv_r)
            dv_i += tl.dot(tl.trans(w_d), gv_i)
            dw = tl.dot(gv_r, tl.trans(vr)) + tl.dot(gv_i, tl.trans(vi))
            du = tl.where(valid, (dw - dot_gw) * inv_denom, 0.0)
            sc = 4.0 * du * mag_sq
            dc_re = (sc * c_re).to(dot_dtype)
            dc_im = (sc * c_im).to(dot_dtype)
            dk_r += tl.dot(tl.trans(dc_re), qr) + tl.dot(tl.trans(dc_im), qi)
            dk_i += tl.dot(tl.trans(dc_re), qi) - tl.dot(tl.trans(dc_im), qr)

        out_dtype = dk_re_ptr.dtype.element_ty
        tl.store(dk_re_ptr + kv_ptrs, dk_r.to(out_dtype), mask=mask_nd)
        tl.store(dk_im_ptr + kv_ptrs, dk_i.to(out_dtype), mask=mask_nd)
        tl.store(dv_re_ptr + kv_ptrs, dv_r.to(out_dtype), mask=mask_nd)
        tl.store(dv_im_ptr + kv_ptrs, dv_i.to(out_dtype), mask=mask_nd)


def _select_tiles(seq_q: int, seq_k: int, block_d: int, is_bwd: bool) -> tuple[int, int, int, int]:
    """Select `(BLOCK_M, BLOCK_N, num_warps, num_stages)` optimized for native BF16 MMA."""
    if block_d >= SPARSE_BD_XL_HEAD_DIM:
        cap_m, cap_n, warps, stages = (32, 32, 4, 1) if is_bwd else (64, 32, 4, 2)
    elif is_bwd:
        cap_m, cap_n, warps, stages = SPARSE_BD_BWD_BLOCK_M, SPARSE_BD_BWD_BLOCK_N, 4, 2
    else:
        cap_m, cap_n, warps, stages = SPARSE_BD_FWD_BLOCK_M, SPARSE_BD_FWD_BLOCK_N, 4, 2
    bm = min(cap_m, max(SPARSE_BD_TRITON_MIN_BLOCK, triton.next_power_of_2(seq_q)))
    bn = min(cap_n, max(SPARSE_BD_TRITON_MIN_BLOCK, triton.next_power_of_2(seq_k)))
    return bm, bn, warps, stages


def _launch_with_smem_fallback(
    kernel: Any,
    grid_fn: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    warps: int,
    stages: int,
) -> None:
    """Launch Triton kernel with cached SMEM tile selection (`0` repeated fallback exceptions)."""
    cache_key = (
        id(kernel),
        int(kwargs["BLOCK_D"]),
        int(kwargs["BLOCK_M"]),
        int(kwargs["BLOCK_N"]),
        bool(kwargs.get("HAS_DOC_IDS", False)),
    )
    cached = _TILE_CACHE.get(cache_key)
    if cached is not None:
        bm, bn, nw, ns = cached
        kw = dict(kwargs)
        kw["BLOCK_M"] = bm
        kw["BLOCK_N"] = bn
        kw["num_warps"] = nw
        kw["num_stages"] = ns
        kernel[grid_fn(bm, bn)](*args, **kw)
        return

    attempts = (
        (kwargs["BLOCK_M"], kwargs["BLOCK_N"], warps, stages),
        (min(32, kwargs["BLOCK_M"]), min(32, kwargs["BLOCK_N"]), 4, 1),
        (SPARSE_BD_TRITON_MIN_BLOCK, SPARSE_BD_TRITON_MIN_BLOCK, 4, 1),
    )
    last_exc: Exception | None = None
    for bm, bn, nw, ns in attempts:
        kw = dict(kwargs)
        kw["BLOCK_M"] = bm
        kw["BLOCK_N"] = bn
        kw["num_warps"] = nw
        kw["num_stages"] = ns
        try:
            kernel[grid_fn(bm, bn)](*args, **kw)
            _TILE_CACHE[cache_key] = (bm, bn, nw, ns)
            return
        except OutOfResources as exc:
            last_exc = exc
    if last_exc is not None:
        raise last_exc


@torch.library.custom_op("qdlblocks::wave96_sparse_bd_attn_fwd", mutates_args=())
def _wave96_sparse_bd_attn_fwd_op(
    q_ri: Tensor,
    k_ri: Tensor,
    v_ri: Tensor,
    doc_ids: Tensor,
    z_block_orig_idx: Tensor,
    vac_floor: Tensor,
    meta: list[int],
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Triton sparse-BD forward custom op returning `(out_ri, denom)` (`8` args `<= 8`)."""
    _, window_size, block_size, clean_bc, base_len, _, k_hard = meta
    _, b_sz, h_num, seq_q, d_h = q_ri.shape
    seq_k = k_ri.size(3)
    work_dt = torch.bfloat16 if (q_ri.is_cuda and (q_ri.dtype == torch.bfloat16 or torch.is_autocast_enabled())) else q_ri.dtype

    q_c = q_ri.to(dtype=work_dt).contiguous()
    k_c = k_ri.to(dtype=work_dt).contiguous()
    v_c = v_ri.to(dtype=work_dt).contiguous()
    vac_c = vac_floor.float().reshape(-1).contiguous()
    has_doc = doc_ids.numel() > 0
    doc_c = doc_ids.contiguous() if has_doc else q_c
    z_orig_c = z_block_orig_idx.to(dtype=torch.int64).contiguous()
    per_head_vac = vac_c.numel() > 1

    out_ri = torch.empty_like(q_c)
    denom = torch.empty((b_sz * h_num, seq_q), device=q_ri.device, dtype=torch.float32)

    block_d = max(SPARSE_BD_TRITON_MIN_BLOCK, triton.next_power_of_2(d_h))
    bm, bn, nw, ns = _select_tiles(seq_q, seq_k, block_d, is_bwd=False)
    _launch_with_smem_fallback(
        _sparse_bd_attn_fwd_kernel,
        lambda m_t, n_t: (triton.cdiv(seq_q, m_t), b_sz, h_num),
        (q_c[0], q_c[1], k_c[0], k_c[1], v_c[0], v_c[1], doc_c, z_orig_c, vac_c, out_ri[0], out_ri[1], denom),
        {
            "h_num": h_num, "seq_q": seq_q, "seq_k": seq_k, "base_len": base_len, "k_hard": k_hard,
            "d_h": d_h, "eps": float(eps), "BLOCK_DIFF_SIZE": block_size, "CLEAN_BLOCK_CAUSAL": clean_bc,
            "WINDOW_SIZE": window_size, "HAS_DOC_IDS": has_doc, "PER_HEAD_VAC": per_head_vac,
            "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d, "SLOT_WIDTH": SPARSE_BD_SLOT_LOAD_WIDTH,
        },
        nw,
        ns,
    )
    return out_ri, denom


@_wave96_sparse_bd_attn_fwd_op.register_fake
def _wave96_sparse_bd_attn_fwd_fake(
    q_ri: Tensor,
    k_ri: Tensor,
    v_ri: Tensor,
    doc_ids: Tensor,
    z_block_orig_idx: Tensor,
    vac_floor: Tensor,
    meta: list[int],
    eps: float,
) -> tuple[Tensor, Tensor]:
    _ = (k_ri, v_ri, doc_ids, z_block_orig_idx, vac_floor, meta, eps)
    _, b_sz, h_num, seq_q, _ = q_ri.shape
    out_dt = torch.bfloat16 if (q_ri.device.type == "cuda" and (q_ri.dtype == torch.bfloat16 or torch.is_autocast_enabled())) else q_ri.dtype
    return (
        torch.empty_like(q_ri, dtype=out_dt),
        torch.empty((b_sz * h_num, seq_q), device=q_ri.device, dtype=torch.float32),
    )


@torch.library.custom_op("qdlblocks::wave96_sparse_bd_attn_bwd", mutates_args=())
def _wave96_sparse_bd_attn_bwd_op(
    grad_out_ri: Tensor,
    q_ri: Tensor,
    k_ri: Tensor,
    v_ri: Tensor,
    denom_dot_gw: Tensor,
    doc_ids: Tensor,
    z_block_orig_idx: Tensor,
    meta: list[int],
) -> tuple[Tensor, Tensor, Tensor]:
    """Triton sparse-BD backward custom op returning `(dq_ri, dk_ri, dv_ri)` (`8` args `<= 8`)."""
    _, window_size, block_size, clean_bc, base_len, _, k_hard = meta
    _, b_sz, h_num, seq_q, d_h = q_ri.shape
    seq_k = k_ri.size(3)
    work_dt = q_ri.dtype

    q_c = q_ri.contiguous()
    k_c = k_ri.contiguous()
    v_c = v_ri.contiguous()
    go_c = grad_out_ri.to(dtype=work_dt).contiguous()
    den_c = denom_dot_gw[0].float().reshape(b_sz * h_num, seq_q).contiguous()
    dgw_c = denom_dot_gw[1].float().reshape(b_sz * h_num, seq_q).contiguous()
    has_doc = doc_ids.numel() > 0
    doc_c = doc_ids.contiguous() if has_doc else q_c
    z_orig_c = z_block_orig_idx.to(dtype=torch.int64).contiguous()

    dq_ri = torch.empty_like(q_c)
    dk_ri = torch.empty_like(k_c)
    dv_ri = torch.empty_like(v_c)

    block_d = max(SPARSE_BD_TRITON_MIN_BLOCK, triton.next_power_of_2(d_h))
    bm, bn, nw, ns = _select_tiles(seq_q, seq_k, block_d, is_bwd=True)
    common_kw = {
        "h_num": h_num, "seq_q": seq_q, "seq_k": seq_k, "base_len": base_len, "k_hard": k_hard,
        "d_h": d_h, "BLOCK_DIFF_SIZE": block_size, "CLEAN_BLOCK_CAUSAL": clean_bc,
        "WINDOW_SIZE": window_size, "HAS_DOC_IDS": has_doc, "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d,
    }
    _launch_with_smem_fallback(
        _sparse_bd_attn_bwd_q_kernel,
        lambda m_t, n_t: (triton.cdiv(seq_q, m_t), b_sz, h_num),
        (
            q_c[0], q_c[1], k_c[0], k_c[1], v_c[0], v_c[1], doc_c, z_orig_c,
            go_c[0], go_c[1], den_c, dgw_c, dq_ri[0], dq_ri[1],
        ),
        {**common_kw, "SLOT_WIDTH": SPARSE_BD_SLOT_LOAD_WIDTH},
        nw,
        ns,
    )
    _launch_with_smem_fallback(
        _sparse_bd_attn_bwd_kv_kernel,
        lambda m_t, n_t: (triton.cdiv(seq_k, n_t), b_sz, h_num),
        (
            q_c[0], q_c[1], k_c[0], k_c[1], v_c[0], v_c[1], doc_c, z_orig_c,
            go_c[0], go_c[1], den_c, dgw_c, dk_ri[0], dk_ri[1], dv_ri[0], dv_ri[1],
        ),
        common_kw,
        nw,
        ns,
    )
    return dq_ri, dk_ri, dv_ri


@_wave96_sparse_bd_attn_bwd_op.register_fake
def _wave96_sparse_bd_attn_bwd_fake(
    grad_out_ri: Tensor,
    q_ri: Tensor,
    k_ri: Tensor,
    v_ri: Tensor,
    denom_dot_gw: Tensor,
    doc_ids: Tensor,
    z_block_orig_idx: Tensor,
    meta: list[int],
) -> tuple[Tensor, Tensor, Tensor]:
    _ = (grad_out_ri, denom_dot_gw, doc_ids, z_block_orig_idx, meta)
    return torch.empty_like(q_ri), torch.empty_like(k_ri), torch.empty_like(v_ri)


def _sparse_bd_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]) -> None:
    """Save `8 <= 10` forward tensors for zero-graph-break sparse BD autograd."""
    q_ri, k_ri, v_ri, doc_ids, z_block_orig_idx, vac_floor, meta, _eps = inputs
    out_ri, denom = output
    work_dt = out_ri.dtype
    ctx.save_for_backward(
        q_ri.to(dtype=work_dt), k_ri.to(dtype=work_dt), v_ri.to(dtype=work_dt),
        out_ri, denom, doc_ids, z_block_orig_idx, vac_floor,
    )
    ctx.meta = meta
    ctx.in_dtypes = (q_ri.dtype, k_ri.dtype, v_ri.dtype, vac_floor.dtype)


def _sparse_bd_backward(ctx: Any, grad_out_ri: Tensor, _grad_denom: Tensor) -> tuple[Any, ...]:
    """Compute `(dq_ri, dk_ri, dv_ri, None, None, grad_vac, None, None)` inside Inductor graph."""
    q_c, k_c, v_c, out_ri, denom, doc_ids, z_block_orig_idx, vac_floor = ctx.saved_tensors
    q_dt, k_dt, v_dt, vac_dt = ctx.in_dtypes
    _, b_sz, h_num, seq_q, _ = q_c.shape

    dot_gw_3d = (grad_out_ri.float() * out_ri.float()).sum(dim=(0, -1))
    denom_dot_gw = torch.stack((denom.float(), dot_gw_3d.reshape(b_sz * h_num, seq_q)), dim=0)
    dq_ri, dk_ri, dv_ri = _wave96_sparse_bd_attn_bwd_op(
        grad_out_ri, q_c, k_c, v_c, denom_dot_gw, doc_ids, z_block_orig_idx, ctx.meta
    )
    grad_vac: Tensor | None = None
    if ctx.needs_input_grad[5]:
        d_vac_bht = -(dot_gw_3d / denom.view(b_sz, h_num, seq_q))
        raw_gvac = (
            d_vac_bht.sum().view_as(vac_floor)
            if vac_floor.numel() == 1
            else d_vac_bht.sum(dim=(0, 2)).view_as(vac_floor)
        )
        grad_vac = raw_gvac.to(dtype=vac_dt)
    return dq_ri.to(dtype=q_dt), dk_ri.to(dtype=k_dt), dv_ri.to(dtype=v_dt), None, None, grad_vac, None, None


_wave96_sparse_bd_attn_fwd_op.register_autograd(_sparse_bd_backward, setup_context=_sparse_bd_setup_context)


def _eager_sparse_mask_chunk(
    q_idx: Tensor,
    k_idx: Tensor,
    pos_blk_slot: tuple[Tensor, Tensor, Tensor],
    doc_ids: Tensor | None,
    meta: list[int],
) -> Tensor:
    """Exact boolean mask matching `_sparse_valid_mask_tile` for eager/CPU/FlopCounter fallback."""
    orig_pos, orig_blk, slot_idx = pos_blk_slot
    _, win, _, clean_bc, _, _, _ = meta
    bsz = orig_pos.size(0)
    q_len = int(q_idx.numel())
    k_len = int(k_idx.numel())

    pos_q = orig_pos[:, q_idx].view(bsz, 1, q_len, 1)
    pos_k = orig_pos[:, k_idx].view(bsz, 1, 1, k_len)
    blk_q = orig_blk[:, q_idx].view(bsz, 1, q_len, 1)
    blk_k = orig_blk[:, k_idx].view(bsz, 1, 1, k_len)
    slot_q = slot_idx[:, q_idx].view(bsz, 1, q_len, 1)
    slot_k = slot_idx[:, k_idx].view(bsz, 1, 1, k_len)

    q_noisy = slot_q >= 0
    k_noisy = slot_k >= 0
    if clean_bc:
        clean_ok = (~q_noisy) & (~k_noisy) & (blk_k <= blk_q)
        clean_bidir = (~q_noisy) & (~k_noisy) & (blk_k == blk_q)
    else:
        clean_ok = (~q_noisy) & (~k_noisy) & (pos_k <= pos_q)
        clean_bidir = pos_q.new_zeros((), dtype=torch.bool)
    obc_ok = q_noisy & (~k_noisy) & (blk_k < blk_q)
    bd_ok = q_noisy & k_noisy & (slot_k == slot_q)
    valid = clean_ok | obc_ok | bd_ok
    if win > 0:
        valid = valid & (((pos_q - pos_k) < win) | bd_ok | clean_bidir)
    if doc_ids is not None:
        doc_q = doc_ids[:, q_idx].view(bsz, 1, q_len, 1)
        doc_k = doc_ids[:, k_idx].view(bsz, 1, 1, k_len)
        valid = valid & (doc_q == doc_k)
    return valid


def _eager_sparse_bd_attn(
    q_pair: tuple[Tensor, Tensor],
    k_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    doc_ids: Tensor | None,
    z_block_orig_idx: Tensor | None,
    vac_floor: Tensor | None,
    cfg: Wave96SparseBDAttnConfig,
) -> tuple[Tensor, Tensor]:
    """Exact split-`(re, im)` `torch.matmul` fallback (`0` forbidden ops, `0` `complex64`)."""
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    bsz, h_num, seq_q, _ = q_re.shape
    seq_k = k_re.size(2)
    meta = _resolve_sparse_bd_meta(seq_q, seq_k, z_block_orig_idx, cfg)
    _, _, b_blk, _, base_len, _, k_hard = meta
    assert z_block_orig_idx is not None

    dev = q_re.device
    idx_clean = torch.arange(base_len, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, base_len)
    z_off = torch.arange(b_blk, device=dev, dtype=torch.int64).view(1, 1, b_blk)
    z_blk_pos = (z_block_orig_idx.to(device=dev, dtype=torch.int64).unsqueeze(-1) * b_blk + z_off).reshape(bsz, k_hard * b_blk)
    orig_pos = torch.cat((idx_clean, z_blk_pos), dim=1)
    orig_blk = torch.cat((idx_clean // b_blk, z_block_orig_idx.to(device=dev, dtype=torch.int64).repeat_interleave(b_blk, dim=1)), dim=1)
    slot_clean = torch.full((bsz, base_len), -1, device=dev, dtype=torch.int64)
    slot_z = torch.arange(k_hard, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, k_hard).repeat_interleave(b_blk, dim=1)
    slot_idx = torch.cat((slot_clean, slot_z), dim=1)
    pos_blk_slot = (orig_pos, orig_blk, slot_idx)

    acc_dt = torch.float64 if q_re.dtype == torch.float64 else torch.float32
    out_dt = torch.bfloat16 if (q_re.is_cuda and (q_re.dtype == torch.bfloat16 or torch.is_autocast_enabled())) else q_re.dtype
    qr_f, qi_f = q_re.to(dtype=acc_dt), q_im.to(dtype=acc_dt)
    kr_t, ki_t = k_re.to(dtype=acc_dt).transpose(-1, -2), k_im.to(dtype=acc_dt).transpose(-1, -2)
    vr_f, vi_f = v_re.to(dtype=acc_dt), v_im.to(dtype=acc_dt)

    if vac_floor is not None:
        vf = vac_floor.to(dtype=acc_dt)
        vac_term = vf.view(1, h_num, 1, 1) if vf.numel() == h_num else vf.view(1, 1, 1, 1)
    else:
        vac_term = qr_f.new_full((1, 1, 1, 1), float(cfg.eps))

    q_chunk = max(1, min(seq_q, int(cfg.query_chunk_size)))
    q_all = torch.arange(seq_q, device=dev, dtype=torch.long)
    k_all = torch.arange(seq_k, device=dev, dtype=torch.long)
    eps_t = qr_f.new_tensor(float(cfg.eps))
    out_re_chunks, out_im_chunks = [], []

    for q0 in range(0, seq_q, q_chunk):
        q1 = min(seq_q, q0 + q_chunk)
        qr_c, qi_c = qr_f[:, :, q0:q1, :], qi_f[:, :, q0:q1, :]
        c_re = torch.matmul(qr_c, kr_t) + torch.matmul(qi_c, ki_t)
        c_im = torch.matmul(qi_c, kr_t) - torch.matmul(qr_c, ki_t)
        mag_sq = c_re * c_re + c_im * c_im
        valid = _eager_sparse_mask_chunk(q_all[q0:q1], k_all, pos_blk_slot, doc_ids, meta)
        u = torch.where(valid, mag_sq * mag_sq, mag_sq.new_zeros(()))
        denom = torch.maximum(u.sum(dim=-1, keepdim=True) + vac_term, eps_t)
        out_re_chunks.append((torch.matmul(u, vr_f) / denom).to(dtype=out_dt))
        out_im_chunks.append((torch.matmul(u, vi_f) / denom).to(dtype=out_dt))

    if len(out_re_chunks) == 1:
        return out_re_chunks[0], out_im_chunks[0]
    return torch.cat(out_re_chunks, dim=2), torch.cat(out_im_chunks, dim=2)


def wave96_sparse_bd_attn(
    q_pair: tuple[Tensor, Tensor],
    k_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    doc_ids: Tensor | None = None,
    z_block_orig_idx: Tensor | None = None,
    vac_floor: Tensor | None = None,
    cfg: Wave96SparseBDAttnConfig | None = None,
) -> tuple[Tensor, Tensor]:
    """Execute zero-graph-break BF16 Flash `p=2` sparse hard-block Born attention (`<= 8` args)."""
    c = cfg if cfg is not None else Wave96SparseBDAttnConfig()
    if c.mode != "sparse_joint":
        fat_cfg = FatBornAttnConfig(
            mode=c.mode,  # type: ignore[arg-type]
            window_size=c.window_size,
            block_size=c.block_size,
            clean_mask_mode=c.clean_mask_mode,
            base_seq_len=c.base_seq_len,
            eps=c.eps,
            use_triton=c.use_triton,
            query_chunk_size=c.query_chunk_size,
        )
        return fat_born_attn(q_pair, k_pair, v_pair, doc_ids=doc_ids, vac_floor=vac_floor, cfg=fat_cfg)

    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    dispatch_active = (not torch.compiler.is_compiling()) and (torch._C._len_torch_dispatch_stack() > 0)
    use_triton_now = bool(HAS_TRITON and c.use_triton and q_re.is_cuda and q_re.dtype != torch.float64 and not dispatch_active)
    if not use_triton_now:
        return _eager_sparse_bd_attn((q_re, q_im), (k_re, k_im), (v_re, v_im), doc_ids, z_block_orig_idx, vac_floor, c)

    meta = _resolve_sparse_bd_meta(q_re.size(2), k_re.size(2), z_block_orig_idx, c)
    assert z_block_orig_idx is not None
    doc_t = doc_ids if doc_ids is not None else q_re.new_empty((0,), dtype=torch.int64)
    z_orig_t = z_block_orig_idx.to(device=q_re.device, dtype=torch.int64)
    vac_t = vac_floor if vac_floor is not None else q_re.new_full((1,), float(c.eps), dtype=torch.float32)

    q_ri = torch.stack((q_re, q_im), dim=0)
    k_ri = torch.stack((k_re, k_im), dim=0)
    v_ri = torch.stack((v_re, v_im), dim=0)
    out_ri, _ = _wave96_sparse_bd_attn_fwd_op(q_ri, k_ri, v_ri, doc_t, z_orig_t, vac_t, meta, float(c.eps))
    return out_ri[0], out_ri[1]


__all__ = [
    "SPARSE_BD_ATTN_EPS",
    "SPARSE_BD_BWD_BLOCK_M",
    "SPARSE_BD_BWD_BLOCK_N",
    "SPARSE_BD_EAGER_QUERY_CHUNK",
    "SPARSE_BD_FWD_BLOCK_M",
    "SPARSE_BD_FWD_BLOCK_N",
    "SPARSE_BD_MODE_SPARSE_JOINT",
    "SPARSE_BD_SLOT_LOAD_WIDTH",
    "SPARSE_BD_TRITON_MIN_BLOCK",
    "SPARSE_BD_XL_HEAD_DIM",
    "Wave96SparseBDAttnConfig",
    "Wave96SparseBDMode",
    "_eager_sparse_bd_attn",
    "wave96_sparse_bd_attn",
]
