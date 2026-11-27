r"""Zero-Graph-Break `torch.library.custom_op` BF16 Tensor-Core Flash `p=2` Born Attention (`Wave 95` / `Plan 115`).

When to Use This Building Block:
- Use `fat_born_attn` and `FatBornAttnConfig` inside `FatQuantumSpeedrunGPT` (and any future
  high-MFU quantum backbone) whenever running `<BOS>`-document-isolated causal AR (`mode="pure_ar"`),
  DiffusionGemma `[x_0 || z_t]` `2L` joint block-diffusion (`mode="joint_2l"`), or KV-cached
  parallel/sequential decoding (`mode="kv_cached_block"`, `mode="kv_cached_ar"`) under full-trunk
  `torch.compile(..., dynamic=False)` with **0 Dynamo graph breaks**.

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_115.md` / `Wave 95`):
1. **Zero Dynamo Graph Breaks (`torch.library.custom_op`)**:
   - Existing `qubit_born_doc_attn_triton.py` and `block_diffusion_born_attn_triton.py` wrap Triton
     kernels in `torch.autograd.Function` and guard on `not torch.compiler.is_compiling()`, forcing
     either eager fallback or graph breaks. Registering `qdlblocks::fat_born_attn_fwd` and
     `qdlblocks::fat_born_attn_bwd` via `torch.library.custom_op` + `register_fake` +
     `register_autograd` lets `torch.compile(..., dynamic=False)` trace straight through attention.
2. **Native BF16 Tensor-Core `tl.dot` (2x Peak Throughput & Larger Tiles at `d_h = 64`)**:
   - Prior Born Triton kernels upcast `Q, K, V` to `tl.float32` before `tl.dot(..., "tf32")`,
     halving Blackwell/Hopper/Ampere MMA peak and doubling SMEM/register pressure (shrinking
     `d_h = 64` backward tiles to `16x16`). Keeping `Q, K, V, dO, u, w, dc` in `bfloat16` for
     Tensor-Core `tl.dot` with `float32` accumulation preserves the full FP32 exponent range
     (`1e-38..3e38`) while running `64x64` tiles at native BF16 MMA throughput.
3. **Strict Quantum & Dispatch Invariants**:
   - `0` `torch.complex64`/`complex128` allocations; `0` `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/
     `softplus`/`clamp_min` ops. Automatically routes to exact split-`(re, im)` `torch.matmul`
     eager fallback under `FlopCounterMode` / `StrictQuantumDispatchMode` (`_len_torch_dispatch_stack > 0`),
     CPU, or `float64` gradcheck.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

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
# Synchronized with EXPERIMENT_PLAN_115.md Section 3
# ==============================================================================
FAT_BORN_ATTN_EPS: float = 1.0e-6
FAT_BORN_EAGER_QUERY_CHUNK: int = 256
FAT_BORN_TRITON_MIN_BLOCK: int = 16
FAT_BORN_TRITON_FWD_BLOCK_M: int = 64
FAT_BORN_TRITON_FWD_BLOCK_N: int = 32
FAT_BORN_TRITON_BWD_BLOCK_M: int = 32
FAT_BORN_TRITON_BWD_BLOCK_N: int = 32
FAT_BORN_TRITON_XL_HEAD_DIM: int = 128

_TILE_CACHE: dict[tuple[int, int, int, int, bool], tuple[int, int, int, int]] = {}

FAT_MODE_PURE_AR: int = 0
FAT_MODE_JOINT_2L: int = 1
FAT_MODE_KV_CACHED_BLOCK: int = 2
FAT_MODE_KV_CACHED_AR: int = 3

FatBornAttnMode = Literal["pure_ar", "joint_2l", "kv_cached_block", "kv_cached_ar"]
FatCleanMaskMode = Literal["token_causal", "block_causal"]


@dataclass(frozen=True)
class FatBornAttnConfig:
    """Configuration for `fat_born_attn` (`<= 8` fields, Rule 2)."""

    mode: FatBornAttnMode = "pure_ar"
    window_size: int = 0
    block_size: int = 32
    clean_mask_mode: FatCleanMaskMode = "token_causal"
    base_seq_len: int = 0
    eps: float = FAT_BORN_ATTN_EPS
    use_triton: bool = True
    query_chunk_size: int = FAT_BORN_EAGER_QUERY_CHUNK


def _resolve_fat_meta(
    seq_q: int,
    seq_k: int,
    cfg: FatBornAttnConfig,
) -> list[int]:
    """Pack geometry ints `[mode, window, block_size, clean_bc, base_len, prefix_len]`."""
    clean_bc = 1 if cfg.clean_mask_mode == "block_causal" else 0
    if cfg.mode == "pure_ar":
        if seq_q != seq_k:
            raise ValueError(f"pure_ar requires seq_q == seq_k, got {seq_q} vs {seq_k}")
        return [FAT_MODE_PURE_AR, int(cfg.window_size), int(cfg.block_size), clean_bc, seq_q, 0]
    if cfg.mode == "joint_2l":
        if seq_q != seq_k:
            raise ValueError(f"joint_2l requires seq_q == seq_k, got {seq_q} vs {seq_k}")
        base_len = int(cfg.base_seq_len) if int(cfg.base_seq_len) > 0 else (seq_q // 2)
        if base_len < 1 or seq_q != 2 * base_len:
            raise ValueError(f"joint_2l requires seq_q == 2 * base_len, got {seq_q} vs 2*{base_len}")
        return [FAT_MODE_JOINT_2L, int(cfg.window_size), int(cfg.block_size), clean_bc, base_len, 0]
    if seq_k < seq_q:
        raise ValueError(f"{cfg.mode} requires seq_k >= seq_q, got {seq_k} < {seq_q}")
    m_code = FAT_MODE_KV_CACHED_BLOCK if cfg.mode == "kv_cached_block" else FAT_MODE_KV_CACHED_AR
    return [m_code, int(cfg.window_size), int(cfg.block_size), clean_bc, seq_k, seq_k - seq_q]


if HAS_TRITON:

    @triton.jit
    def _fat_valid_mask_tile(
        offs_m,
        offs_n,
        mask_m,
        mask_n,
        doc_m,
        doc_n,
        base_len: int,
        prefix_len: int,
        MODE: tl.constexpr,
        BLOCK_DIFF_SIZE: tl.constexpr,
        CLEAN_BLOCK_CAUSAL: tl.constexpr,
        WINDOW_SIZE: tl.constexpr,
        HAS_DOC_IDS: tl.constexpr,
    ):
        if MODE == 0:
            valid = offs_n[None, :] <= offs_m[:, None]
            if WINDOW_SIZE > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
        elif MODE == 1:
            q_noisy = offs_m >= base_len
            k_noisy = offs_n >= base_len
            pos_m = tl.where(q_noisy, offs_m - base_len, offs_m)
            pos_n = tl.where(k_noisy, offs_n - base_len, offs_n)
            blk_m = pos_m // BLOCK_DIFF_SIZE
            blk_n = pos_n // BLOCK_DIFF_SIZE
            if CLEAN_BLOCK_CAUSAL:
                clean_ok = (~q_noisy[:, None]) & (~k_noisy[None, :]) & (blk_n[None, :] <= blk_m[:, None])
                clean_bidir = (~q_noisy[:, None]) & (~k_noisy[None, :]) & (blk_n[None, :] == blk_m[:, None])
            else:
                clean_ok = (~q_noisy[:, None]) & (~k_noisy[None, :]) & (pos_n[None, :] <= pos_m[:, None])
                clean_bidir = False
            obc_ok = q_noisy[:, None] & (~k_noisy[None, :]) & (blk_n[None, :] < blk_m[:, None])
            bd_ok = q_noisy[:, None] & k_noisy[None, :] & (blk_n[None, :] == blk_m[:, None])
            valid = clean_ok | obc_ok | bd_ok
            if WINDOW_SIZE > 0:
                if CLEAN_BLOCK_CAUSAL:
                    valid = valid & (((pos_m[:, None] - pos_n[None, :]) < WINDOW_SIZE) | (bd_ok | clean_bidir))
                else:
                    valid = valid & (((pos_m[:, None] - pos_n[None, :]) < WINDOW_SIZE) | bd_ok)
        elif MODE == 2:
            g_m = prefix_len + offs_m
            if WINDOW_SIZE > 0:
                valid = ((g_m[:, None] - offs_n[None, :]) < WINDOW_SIZE) | (offs_n[None, :] >= prefix_len)
            else:
                valid = mask_m[:, None] & mask_n[None, :]
        else:
            g_m = prefix_len + offs_m
            valid = offs_n[None, :] <= g_m[:, None]
            if WINDOW_SIZE > 0:
                valid = valid & ((g_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)

        valid = valid & (mask_m[:, None] & mask_n[None, :])
        if HAS_DOC_IDS:
            valid = valid & (doc_m[:, None] == doc_n[None, :])
        return valid

    @triton.jit
    def _fat_joint_key_ranges(
        start_m: int,
        end_m: int,
        base_len: int,
        seq_k: int,
        BLOCK_DIFF_SIZE: tl.constexpr,
        CLEAN_BLOCK_CAUSAL: tl.constexpr,
        WINDOW_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        has_clean_q = start_m < base_len
        c_end = tl.minimum(tl.maximum(end_m, start_m + 1), base_len)
        c_b_min = start_m // BLOCK_DIFF_SIZE
        c_b_max = (c_end - 1) // BLOCK_DIFF_SIZE
        if CLEAN_BLOCK_CAUSAL:
            hi_clean_q = tl.minimum(base_len, (c_b_max + 1) * BLOCK_DIFF_SIZE)
            lo_clean_q = 0 if WINDOW_SIZE <= 0 else tl.minimum(c_b_min * BLOCK_DIFF_SIZE, tl.maximum(0, start_m - WINDOW_SIZE + 1))
        else:
            hi_clean_q = c_end
            lo_clean_q = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, start_m - WINDOW_SIZE + 1)

        has_noisy_q = end_m > base_len
        n_start = tl.maximum(start_m, base_len) - base_len
        n_end = tl.maximum(end_m, base_len + 1) - base_len
        b_min = n_start // BLOCK_DIFF_SIZE
        b_max = (n_end - 1) // BLOCK_DIFF_SIZE
        hi_obc = tl.minimum(base_len, b_max * BLOCK_DIFF_SIZE)
        lo_obc = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, n_start - WINDOW_SIZE + 1)

        eff_lo_c = tl.where(has_clean_q, lo_clean_q, base_len)
        eff_hi_c = tl.where(has_clean_q, hi_clean_q, 0)
        eff_lo_o = tl.where(has_noisy_q & (hi_obc > lo_obc), lo_obc, base_len)
        eff_hi_o = tl.where(has_noisy_q, hi_obc, 0)
        c_lo_raw = tl.minimum(eff_lo_c, eff_lo_o)
        c_hi = tl.maximum(eff_hi_c, eff_hi_o)
        c_lo = tl.minimum(c_hi, (c_lo_raw // BLOCK_N) * BLOCK_N)

        n_lo_raw = base_len + b_min * BLOCK_DIFF_SIZE
        n_hi = tl.where(has_noisy_q, tl.minimum(seq_k, base_len + (b_max + 1) * BLOCK_DIFF_SIZE), 0)
        n_lo = tl.where(has_noisy_q, tl.minimum(n_hi, (n_lo_raw // BLOCK_N) * BLOCK_N), 0)
        return c_lo, c_hi, n_lo, n_hi

    @triton.jit
    def _fat_joint_query_ranges(
        start_n: int,
        end_n: int,
        base_len: int,
        seq_q: int,
        BLOCK_DIFF_SIZE: tl.constexpr,
        CLEAN_BLOCK_CAUSAL: tl.constexpr,
        WINDOW_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        has_clean_k = start_n < base_len
        kc_start = tl.minimum(start_n, base_len - 1)
        kc_end = tl.minimum(tl.maximum(end_n, start_n + 1), base_len)
        kcb_min = kc_start // BLOCK_DIFF_SIZE
        kcb_max = (kc_end - 1) // BLOCK_DIFF_SIZE
        if CLEAN_BLOCK_CAUSAL:
            mc_lo_raw = kcb_min * BLOCK_DIFF_SIZE
            mc_hi_raw = base_len if WINDOW_SIZE <= 0 else tl.minimum(base_len, tl.maximum(kc_end + WINDOW_SIZE - 1, (kcb_max + 1) * BLOCK_DIFF_SIZE))
        else:
            mc_lo_raw = kc_start
            mc_hi_raw = base_len if WINDOW_SIZE <= 0 else tl.minimum(base_len, kc_end + WINDOW_SIZE - 1)
        mc_hi = tl.where(has_clean_k, mc_hi_raw, 0)
        mc_lo = tl.where(has_clean_k, tl.minimum(mc_hi, (mc_lo_raw // BLOCK_M) * BLOCK_M), 0)

        mn_obc_lo = base_len + (kcb_min + 1) * BLOCK_DIFF_SIZE
        mn_obc_hi = seq_q if WINDOW_SIZE <= 0 else tl.minimum(seq_q, base_len + kc_end + WINDOW_SIZE - 1)
        obc_active = has_clean_k & (mn_obc_lo < mn_obc_hi)

        has_noisy_k = end_n > base_len
        kn_start = tl.maximum(start_n, base_len) - base_len
        kn_end = tl.maximum(end_n, base_len + 1) - base_len
        knb_min = kn_start // BLOCK_DIFF_SIZE
        knb_max = (kn_end - 1) // BLOCK_DIFF_SIZE
        mn_bd_lo = base_len + knb_min * BLOCK_DIFF_SIZE
        mn_bd_hi = tl.minimum(seq_q, base_len + (knb_max + 1) * BLOCK_DIFF_SIZE)
        bd_active = has_noisy_k & (mn_bd_lo < mn_bd_hi)

        mn_lo_raw = tl.minimum(tl.where(obc_active, mn_obc_lo, seq_q), tl.where(bd_active, mn_bd_lo, seq_q))
        mn_hi = tl.maximum(tl.where(obc_active, mn_obc_hi, 0), tl.where(bd_active, mn_bd_hi, 0))
        mn_lo = tl.minimum(mn_hi, (mn_lo_raw // BLOCK_M) * BLOCK_M)
        return mc_lo, mc_hi, mn_lo, mn_hi

    @triton.jit
    def _fat_born_attn_fwd_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, vac_ptr, out_re_ptr, out_im_ptr, denom_ptr,
        h_num: int, seq_q: int, seq_k: int, base_len: int, prefix_len: int, d_h: int, eps: float,
        MODE: tl.constexpr, BLOCK_DIFF_SIZE: tl.constexpr, CLEAN_BLOCK_CAUSAL: tl.constexpr,
        WINDOW_SIZE: tl.constexpr, HAS_DOC_IDS: tl.constexpr, PER_HEAD_VAC: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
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
        # Keep Q/K/V in native bf16/fp32 input dtype for native Tensor-Core tl.dot -> fp32 acc!
        qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0)
        qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0)
        dot_dtype = qr.dtype

        doc_base = pid_b * seq_k
        doc_m = tl.load(doc_ids_ptr + doc_base + prefix_len + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m

        acc_re = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        acc_im = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        z_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        if MODE == 1:
            c_lo, c_hi, n_lo, n_hi = _fat_joint_key_ranges(
                start_m, end_m, base_len, seq_k, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, BLOCK_N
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
                valid = _fat_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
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
                valid = _fat_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
                )
                u = tl.where(valid, mag_sq * mag_sq, 0.0)
                z_acc += tl.sum(u, axis=1)
                u_d = u.to(dot_dtype)
                acc_re += tl.dot(u_d, vr)
                acc_im += tl.dot(u_d, vi)
        else:
            if MODE == 0:
                lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
                hi_n = tl.minimum(seq_k, end_m)
            elif MODE == 2:
                lo_raw = tl.minimum(prefix_len, prefix_len + start_m - WINDOW_SIZE + 1)
                lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, (lo_raw // BLOCK_N) * BLOCK_N)
                hi_n = seq_k
            else:
                lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((prefix_len + start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
                hi_n = tl.minimum(seq_k, prefix_len + end_m)

            for start_n in range(lo_n, hi_n, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)
                mask_n = offs_n < seq_k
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
                valid = _fat_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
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
    def _fat_born_attn_bwd_q_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, go_re_ptr, go_im_ptr, denom_ptr, dot_gw_ptr, dq_re_ptr, dq_im_ptr,
        h_num: int, seq_q: int, seq_k: int, base_len: int, prefix_len: int, d_h: int,
        MODE: tl.constexpr, BLOCK_DIFF_SIZE: tl.constexpr, CLEAN_BLOCK_CAUSAL: tl.constexpr,
        WINDOW_SIZE: tl.constexpr, HAS_DOC_IDS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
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
        doc_m = tl.load(doc_ids_ptr + doc_base + prefix_len + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m
        dq_r = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        dq_i = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        if MODE == 1:
            c_lo, c_hi, n_lo, n_hi = _fat_joint_key_ranges(
                start_m, end_m, base_len, seq_k, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, BLOCK_N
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
                valid = _fat_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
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
                valid = _fat_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
                )
                dw = tl.dot(gv_r, tl.trans(vr)) + tl.dot(gv_i, tl.trans(vi))
                du = tl.where(valid, (dw - dot_gw) * inv_denom, 0.0)
                sc = 4.0 * du * mag_sq
                dc_re = (sc * c_re).to(dot_dtype)
                dc_im = (sc * c_im).to(dot_dtype)
                dq_r += tl.dot(dc_re, kr) - tl.dot(dc_im, ki)
                dq_i += tl.dot(dc_re, ki) + tl.dot(dc_im, kr)
        else:
            if MODE == 0:
                lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
                hi_n = tl.minimum(seq_k, end_m)
            elif MODE == 2:
                lo_raw = tl.minimum(prefix_len, prefix_len + start_m - WINDOW_SIZE + 1)
                lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, (lo_raw // BLOCK_N) * BLOCK_N)
                hi_n = seq_k
            else:
                lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((prefix_len + start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
                hi_n = tl.minimum(seq_k, prefix_len + end_m)

            for start_n in range(lo_n, hi_n, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)
                mask_n = offs_n < seq_k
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
                valid = _fat_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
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
    def _fat_born_attn_bwd_kv_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, go_re_ptr, go_im_ptr, denom_ptr, dot_gw_ptr,
        dk_re_ptr, dk_im_ptr, dv_re_ptr, dv_im_ptr,
        h_num: int, seq_q: int, seq_k: int, base_len: int, prefix_len: int, d_h: int,
        MODE: tl.constexpr, BLOCK_DIFF_SIZE: tl.constexpr, CLEAN_BLOCK_CAUSAL: tl.constexpr,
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
        dk_r = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dk_i = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv_r = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv_i = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

        if MODE == 1:
            mc_lo, mc_hi, mn_lo, mn_hi = _fat_joint_query_ranges(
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
                doc_m = tl.load(doc_ids_ptr + doc_base + prefix_len + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m
                valid = _fat_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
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
                doc_m = tl.load(doc_ids_ptr + doc_base + prefix_len + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m
                valid = _fat_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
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
        else:
            if MODE == 0:
                m_lo = (start_n // BLOCK_M) * BLOCK_M
                m_hi = seq_q if WINDOW_SIZE <= 0 else tl.minimum(seq_q, end_n + WINDOW_SIZE - 1)
            elif MODE == 2:
                m_lo = 0
                m_hi = seq_q if (WINDOW_SIZE <= 0 or end_n > prefix_len) else tl.maximum(0, tl.minimum(seq_q, end_n + WINDOW_SIZE - 1 - prefix_len))
            else:
                m_lo = (tl.maximum(0, start_n - prefix_len) // BLOCK_M) * BLOCK_M
                m_hi = seq_q if WINDOW_SIZE <= 0 else tl.maximum(0, tl.minimum(seq_q, end_n + WINDOW_SIZE - 1 - prefix_len))

            for start_m in range(m_lo, m_hi, BLOCK_M):
                offs_m = start_m + tl.arange(0, BLOCK_M)
                mask_m = offs_m < seq_q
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
                doc_m = tl.load(doc_ids_ptr + doc_base + prefix_len + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m
                valid = _fat_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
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
    if block_d >= FAT_BORN_TRITON_XL_HEAD_DIM:
        cap_m, cap_n, warps, stages = (32, 32, 4, 1) if is_bwd else (64, 32, 4, 2)
    elif is_bwd:
        cap_m, cap_n, warps, stages = FAT_BORN_TRITON_BWD_BLOCK_M, FAT_BORN_TRITON_BWD_BLOCK_N, 4, 2
    else:
        cap_m, cap_n, warps, stages = FAT_BORN_TRITON_FWD_BLOCK_M, FAT_BORN_TRITON_FWD_BLOCK_N, 4, 2
    bm = min(cap_m, max(FAT_BORN_TRITON_MIN_BLOCK, triton.next_power_of_2(seq_q)))
    bn = min(cap_n, max(FAT_BORN_TRITON_MIN_BLOCK, triton.next_power_of_2(seq_k)))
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
    cache_key = (id(kernel), int(kwargs["BLOCK_D"]), int(kwargs["BLOCK_M"]), int(kwargs["BLOCK_N"]), bool(kwargs.get("HAS_DOC_IDS", False)))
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
        (FAT_BORN_TRITON_MIN_BLOCK, FAT_BORN_TRITON_MIN_BLOCK, 4, 1),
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


@torch.library.custom_op("qdlblocks::fat_born_attn_fwd", mutates_args=())
def _fat_born_attn_fwd_op(
    q_ri: Tensor,
    k_ri: Tensor,
    v_ri: Tensor,
    doc_ids: Tensor,
    vac_floor: Tensor,
    meta: list[int],
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Triton forward custom op returning `(out_ri, denom)` (`7` args `<= 8`, zero graph breaks)."""
    mode_code, window_size, block_size, clean_bc, base_len, prefix_len = meta
    _, b_sz, h_num, seq_q, d_h = q_ri.shape
    seq_k = k_ri.size(3)
    work_dt = torch.bfloat16 if (q_ri.is_cuda and (q_ri.dtype == torch.bfloat16 or torch.is_autocast_enabled())) else q_ri.dtype

    q_c = q_ri.to(dtype=work_dt).contiguous()
    k_c = k_ri.to(dtype=work_dt).contiguous()
    v_c = v_ri.to(dtype=work_dt).contiguous()
    vac_c = vac_floor.float().reshape(-1).contiguous()
    has_doc = doc_ids.numel() > 0
    doc_c = doc_ids.contiguous() if has_doc else q_c
    per_head_vac = vac_c.numel() > 1

    out_ri = torch.empty_like(q_c)
    denom = torch.empty((b_sz * h_num, seq_q), device=q_ri.device, dtype=torch.float32)

    block_d = max(FAT_BORN_TRITON_MIN_BLOCK, triton.next_power_of_2(d_h))
    bm, bn, nw, ns = _select_tiles(seq_q, seq_k, block_d, is_bwd=False)
    _launch_with_smem_fallback(
        _fat_born_attn_fwd_kernel,
        lambda m_t, n_t: (triton.cdiv(seq_q, m_t), b_sz, h_num),
        (q_c[0], q_c[1], k_c[0], k_c[1], v_c[0], v_c[1], doc_c, vac_c, out_ri[0], out_ri[1], denom),
        {
            "h_num": h_num, "seq_q": seq_q, "seq_k": seq_k, "base_len": base_len, "prefix_len": prefix_len,
            "d_h": d_h, "eps": float(eps), "MODE": mode_code, "BLOCK_DIFF_SIZE": block_size,
            "CLEAN_BLOCK_CAUSAL": clean_bc, "WINDOW_SIZE": window_size, "HAS_DOC_IDS": has_doc,
            "PER_HEAD_VAC": per_head_vac, "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d,
        },
        nw,
        ns,
    )
    return out_ri, denom


@_fat_born_attn_fwd_op.register_fake
def _fat_born_attn_fwd_fake(
    q_ri: Tensor,
    k_ri: Tensor,
    v_ri: Tensor,
    doc_ids: Tensor,
    vac_floor: Tensor,
    meta: list[int],
    eps: float,
) -> tuple[Tensor, Tensor]:
    _ = (k_ri, v_ri, doc_ids, vac_floor, meta, eps)
    _, b_sz, h_num, seq_q, _ = q_ri.shape
    out_dt = torch.bfloat16 if (q_ri.device.type == "cuda" and (q_ri.dtype == torch.bfloat16 or torch.is_autocast_enabled())) else q_ri.dtype
    return (
        torch.empty_like(q_ri, dtype=out_dt),
        torch.empty((b_sz * h_num, seq_q), device=q_ri.device, dtype=torch.float32),
    )


@torch.library.custom_op("qdlblocks::fat_born_attn_bwd", mutates_args=())
def _fat_born_attn_bwd_op(
    grad_out_ri: Tensor,
    q_ri: Tensor,
    k_ri: Tensor,
    v_ri: Tensor,
    dot_gw: Tensor,
    denom: Tensor,
    doc_ids: Tensor,
    meta: list[int],
) -> tuple[Tensor, Tensor, Tensor]:
    """Triton backward custom op returning `(dq_ri, dk_ri, dv_ri)` (`8` args `<= 8`)."""
    mode_code, window_size, block_size, clean_bc, base_len, prefix_len = meta
    _, b_sz, h_num, seq_q, d_h = q_ri.shape
    seq_k = k_ri.size(3)
    work_dt = q_ri.dtype

    q_c = q_ri.contiguous()
    k_c = k_ri.contiguous()
    v_c = v_ri.contiguous()
    go_c = grad_out_ri.to(dtype=work_dt).contiguous()
    dgw_c = dot_gw.float().reshape(b_sz * h_num, seq_q).contiguous()
    den_c = denom.float().contiguous()
    has_doc = doc_ids.numel() > 0
    doc_c = doc_ids.contiguous() if has_doc else q_c

    dq_ri = torch.empty_like(q_c)
    dk_ri = torch.empty_like(k_c)
    dv_ri = torch.empty_like(v_c)

    block_d = max(FAT_BORN_TRITON_MIN_BLOCK, triton.next_power_of_2(d_h))
    bm, bn, nw, ns = _select_tiles(seq_q, seq_k, block_d, is_bwd=True)
    common_kw = {
        "h_num": h_num, "seq_q": seq_q, "seq_k": seq_k, "base_len": base_len, "prefix_len": prefix_len,
        "d_h": d_h, "MODE": mode_code, "BLOCK_DIFF_SIZE": block_size, "CLEAN_BLOCK_CAUSAL": clean_bc,
        "WINDOW_SIZE": window_size, "HAS_DOC_IDS": has_doc, "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d,
    }
    _launch_with_smem_fallback(
        _fat_born_attn_bwd_q_kernel,
        lambda m_t, n_t: (triton.cdiv(seq_q, m_t), b_sz, h_num),
        (q_c[0], q_c[1], k_c[0], k_c[1], v_c[0], v_c[1], doc_c, go_c[0], go_c[1], den_c, dgw_c, dq_ri[0], dq_ri[1]),
        common_kw,
        nw,
        ns,
    )
    _launch_with_smem_fallback(
        _fat_born_attn_bwd_kv_kernel,
        lambda m_t, n_t: (triton.cdiv(seq_k, n_t), b_sz, h_num),
        (
            q_c[0], q_c[1], k_c[0], k_c[1], v_c[0], v_c[1], doc_c, go_c[0], go_c[1],
            den_c, dgw_c, dk_ri[0], dk_ri[1], dv_ri[0], dv_ri[1],
        ),
        common_kw,
        nw,
        ns,
    )
    return dq_ri, dk_ri, dv_ri


@_fat_born_attn_bwd_op.register_fake
def _fat_born_attn_bwd_fake(
    grad_out_ri: Tensor,
    q_ri: Tensor,
    k_ri: Tensor,
    v_ri: Tensor,
    dot_gw: Tensor,
    denom: Tensor,
    doc_ids: Tensor,
    meta: list[int],
) -> tuple[Tensor, Tensor, Tensor]:
    _ = (grad_out_ri, dot_gw, denom, doc_ids, meta)
    return torch.empty_like(q_ri), torch.empty_like(k_ri), torch.empty_like(v_ri)


def _fat_born_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]) -> None:
    """Save minimal forward tensors (`7 <= 10`) for zero-graph-break autograd."""
    q_ri, k_ri, v_ri, doc_ids, vac_floor, meta, _eps = inputs
    out_ri, denom = output
    work_dt = out_ri.dtype
    ctx.save_for_backward(
        q_ri.to(dtype=work_dt), k_ri.to(dtype=work_dt), v_ri.to(dtype=work_dt),
        out_ri, denom, doc_ids, vac_floor,
    )
    ctx.meta = meta
    ctx.in_dtypes = (q_ri.dtype, k_ri.dtype, v_ri.dtype, vac_floor.dtype)


def _fat_born_backward(ctx: Any, grad_out_ri: Tensor, _grad_denom: Tensor) -> tuple[Any, ...]:
    """Compute exact `(dq_ri, dk_ri, dv_ri, None, grad_vac, None, None)` inside Inductor graph."""
    q_c, k_c, v_c, out_ri, denom, doc_ids, vac_floor = ctx.saved_tensors
    q_dt, k_dt, v_dt, vac_dt = ctx.in_dtypes
    _, b_sz, h_num, seq_q, _ = q_c.shape

    dot_gw_3d = (grad_out_ri.float() * out_ri.float()).sum(dim=(0, -1))
    dq_ri, dk_ri, dv_ri = _fat_born_attn_bwd_op(
        grad_out_ri, q_c, k_c, v_c, dot_gw_3d, denom, doc_ids, ctx.meta
    )
    grad_vac: Tensor | None = None
    if ctx.needs_input_grad[4]:
        d_vac_bht = -(dot_gw_3d / denom.view(b_sz, h_num, seq_q))
        raw_gvac = d_vac_bht.sum().view_as(vac_floor) if vac_floor.numel() == 1 else d_vac_bht.sum(dim=(0, 2)).view_as(vac_floor)
        grad_vac = raw_gvac.to(dtype=vac_dt)
    return dq_ri.to(dtype=q_dt), dk_ri.to(dtype=k_dt), dv_ri.to(dtype=v_dt), None, grad_vac, None, None


_fat_born_attn_fwd_op.register_autograd(_fat_born_backward, setup_context=_fat_born_setup_context)


def _eager_mask_chunk(
    q_idx: Tensor,
    k_idx: Tensor,
    doc_ids: Tensor | None,
    meta: list[int],
) -> Tensor:
    """Exact boolean mask matching `_fat_valid_mask_tile` for eager/CPU/FlopCounter fallback."""
    mode_code, win, b_blk, clean_bc, base_len, prefix_len = meta
    q_col = q_idx.view(1, 1, -1, 1)
    k_row = k_idx.view(1, 1, 1, -1)
    if mode_code == FAT_MODE_PURE_AR:
        valid = k_row <= q_col
        if win > 0:
            valid = valid & ((q_col - k_row) < win)
    elif mode_code == FAT_MODE_JOINT_2L:
        q_noisy = q_col >= base_len
        k_noisy = k_row >= base_len
        pos_q = torch.where(q_noisy, q_col - base_len, q_col)
        pos_k = torch.where(k_noisy, k_row - base_len, k_row)
        blk_q = pos_q // b_blk
        blk_k = pos_k // b_blk
        if clean_bc:
            clean_ok = (~q_noisy) & (~k_noisy) & (blk_k <= blk_q)
            clean_bidir = (~q_noisy) & (~k_noisy) & (blk_k == blk_q)
        else:
            clean_ok = (~q_noisy) & (~k_noisy) & (pos_k <= pos_q)
            clean_bidir = q_col.new_zeros((), dtype=torch.bool)
        obc_ok = q_noisy & (~k_noisy) & (blk_k < blk_q)
        bd_ok = q_noisy & k_noisy & (blk_k == blk_q)
        valid = clean_ok | obc_ok | bd_ok
        if win > 0:
            valid = valid & (((pos_q - pos_k) < win) | bd_ok | clean_bidir)
    elif mode_code == FAT_MODE_KV_CACHED_BLOCK:
        g_q = prefix_len + q_col
        if win > 0:
            valid = ((g_q - k_row) < win) | (k_row >= prefix_len)
        else:
            valid = torch.ones((1, 1, int(q_idx.numel()), int(k_idx.numel())), device=q_idx.device, dtype=torch.bool)
    else:
        g_q = prefix_len + q_col
        valid = k_row <= g_q
        if win > 0:
            valid = valid & ((g_q - k_row) < win)

    if doc_ids is not None:
        doc_q = doc_ids[:, prefix_len:][:, q_idx].unsqueeze(1).unsqueeze(-1)
        doc_k = doc_ids[:, k_idx].unsqueeze(1).unsqueeze(2)
        valid = valid & (doc_q == doc_k)
    return valid


def _eager_fat_born_attn(
    q_pair: tuple[Tensor, Tensor],
    k_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    doc_ids: Tensor | None,
    vac_floor: Tensor | None,
    cfg: FatBornAttnConfig,
) -> tuple[Tensor, Tensor]:
    """Exact split-`(re, im)` `torch.matmul` fallback (`0` forbidden ops, `0` `complex64`)."""
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    _, h_num, seq_q, _ = q_re.shape
    seq_k = k_re.size(2)
    meta = _resolve_fat_meta(seq_q, seq_k, cfg)

    res_docs = doc_ids
    if meta[0] == FAT_MODE_JOINT_2L and doc_ids is not None and doc_ids.size(1) == meta[4]:
        res_docs = torch.cat((doc_ids, doc_ids), dim=1)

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
    q_all = torch.arange(seq_q, device=q_re.device, dtype=torch.long)
    k_all = torch.arange(seq_k, device=q_re.device, dtype=torch.long)
    eps_t = qr_f.new_tensor(float(cfg.eps))
    out_re_chunks, out_im_chunks = [], []

    for q0 in range(0, seq_q, q_chunk):
        q1 = min(seq_q, q0 + q_chunk)
        qr_c, qi_c = qr_f[:, :, q0:q1, :], qi_f[:, :, q0:q1, :]
        c_re = torch.matmul(qr_c, kr_t) + torch.matmul(qi_c, ki_t)
        c_im = torch.matmul(qi_c, kr_t) - torch.matmul(qr_c, ki_t)
        mag_sq = c_re * c_re + c_im * c_im
        valid = _eager_mask_chunk(q_all[q0:q1], k_all, res_docs, meta)
        u = torch.where(valid, mag_sq * mag_sq, mag_sq.new_zeros(()))
        denom = torch.maximum(u.sum(dim=-1, keepdim=True) + vac_term, eps_t)
        out_re_chunks.append((torch.matmul(u, vr_f) / denom).to(dtype=out_dt))
        out_im_chunks.append((torch.matmul(u, vi_f) / denom).to(dtype=out_dt))

    if len(out_re_chunks) == 1:
        return out_re_chunks[0], out_im_chunks[0]
    return torch.cat(out_re_chunks, dim=2), torch.cat(out_im_chunks, dim=2)


def fat_born_attn(
    q_pair: tuple[Tensor, Tensor],
    k_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    doc_ids: Tensor | None = None,
    vac_floor: Tensor | None = None,
    cfg: FatBornAttnConfig | None = None,
) -> tuple[Tensor, Tensor]:
    """Execute zero-graph-break BF16 Flash `p=2` complex Born attention (`<= 8` args)."""
    c = cfg if cfg is not None else FatBornAttnConfig()
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair

    dispatch_active = (not torch.compiler.is_compiling()) and (torch._C._len_torch_dispatch_stack() > 0)
    use_triton_now = bool(HAS_TRITON and c.use_triton and q_re.is_cuda and q_re.dtype != torch.float64 and not dispatch_active)
    if not use_triton_now:
        return _eager_fat_born_attn((q_re, q_im), (k_re, k_im), (v_re, v_im), doc_ids, vac_floor, c)

    meta = _resolve_fat_meta(q_re.size(2), k_re.size(2), c)
    res_docs = doc_ids
    if meta[0] == FAT_MODE_JOINT_2L and doc_ids is not None and doc_ids.size(1) == meta[4]:
        res_docs = torch.cat((doc_ids, doc_ids), dim=1)
    doc_t = res_docs if res_docs is not None else q_re.new_empty((0,), dtype=torch.int64)
    vac_t = vac_floor if vac_floor is not None else q_re.new_full((1,), float(c.eps), dtype=torch.float32)

    q_ri = torch.stack((q_re, q_im), dim=0)
    k_ri = torch.stack((k_re, k_im), dim=0)
    v_ri = torch.stack((v_re, v_im), dim=0)
    out_ri, _ = _fat_born_attn_fwd_op(q_ri, k_ri, v_ri, doc_t, vac_t, meta, float(c.eps))
    return out_ri[0], out_ri[1]


__all__ = [
    "FAT_BORN_ATTN_EPS",
    "FAT_MODE_JOINT_2L",
    "FAT_MODE_KV_CACHED_AR",
    "FAT_MODE_KV_CACHED_BLOCK",
    "FAT_MODE_PURE_AR",
    "FatBornAttnConfig",
    "FatBornAttnMode",
    "FatCleanMaskMode",
    "_eager_fat_born_attn",
    "fat_born_attn",
]
