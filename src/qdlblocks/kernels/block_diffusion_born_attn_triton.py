r"""Block-Diffusion + Autoregressive Split-`(re, im)` `bfloat16` Flash `p=2` Born Triton Attention (`EXPERIMENT_PLAN_114.md` / `Track B` / `F11`).

When to Use This Building Block:
- Use `flash_block_diffusion_pboson_attn_triton` and `BlockDiffMaskConfig` inside
  `BlockDiffusionConditioningBlock` (`BlockDiffusionQuantumGPT`) for all four Track B regimes:
  1. `"pure_ar"`: Standard `<BOS>`-document-isolated causal $p=2$ Born attention ($\mathcal{M}_{\text{AR}}$).
  2. `"joint_2l"`: Vectorized DiffusionGemma / `BD3-LM` `[x_0 || z_t]` $2L$ sequence attention
     enforcing $\mathcal{M}_{\text{AR}}$ (or block-causal $\mathcal{M}_{\text{BC}}$) on clean $x_0$,
     offset block-causal $\mathcal{M}_{\text{OBC}}$ ($z_t^b \to x_0^{<b}$) and intra-block bidirectional
     $\mathcal{M}_{\text{BD}}$ ($z_t^b \leftrightarrow z_t^b$) with exact zero future-block or clean-target leakage.
  3. `"kv_cached_block"`: Parallel block denoising queries ($Q = B_{\text{blk}}$) attending bidirectionally
     to committed clean prefix cache $[0, P)$ plus active noisy block $[P, P+Q)$.
  4. `"kv_cached_ar"`: Sequential AR decoding queries ($Q = 1$) attending causally to prefix cache $[0, P+Q)$.

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_114.md` / `M4`):
- Extends `qubit_born_doc_attn_triton.py`'s `9`-saved-tensor, `0`-`complex64`, `0`-`exp`/`softmax`/`relu`/`clamp_min`
  design to `2L` block-diffusion and KV-cached modes.
- Splits `joint_2l` Triton loops in `_fwd`, `_bwd_q`, and `_bwd_kv` into strictly **domain-disjoint** clean
  (`offs < L`) and noisy (`offs >= L`) tile scans so `L % BLOCK != 0` can never leak or double-count.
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
# Synchronized with EXPERIMENT_PLAN_114.md §3
# ==============================================================================
TRITON_BD_BLOCK_M: int = 64
TRITON_BD_BLOCK_N: int = 64
TRITON_BD_MIN_BLOCK: int = 16
TRITON_BD_LARGE_HEAD_DIM: int = 32
TRITON_BD_LARGE_HEAD_TILE: int = 32
TRITON_BD_XL_HEAD_DIM: int = 64
TRITON_BD_XL_HEAD_TILE: int = 16
TRITON_BD_BWD_XL_STAGES: int = 1
DEFAULT_BD_ATTN_EPS: float = 1.0e-6
DEFAULT_BD_EAGER_QUERY_CHUNK_SIZE: int = 256
BD_INV_VNORM_SAFE_FLOOR: float = 1.0e-12

BD_MODE_PURE_AR: int = 0
BD_MODE_JOINT_2L: int = 1
BD_MODE_KV_CACHED_BLOCK: int = 2
BD_MODE_KV_CACHED_AR: int = 3
BD_MODE_BLOCK_ANNEALED: int = 4

BlockDiffAttnMode = Literal["pure_ar", "joint_2l", "kv_cached_block", "kv_cached_ar", "block_annealed"]
CleanPrefixMaskMode = Literal["token_causal", "block_causal"]


@dataclass(frozen=True)
class BlockDiffMaskConfig:
    """Configuration for `flash_block_diffusion_pboson_attn_triton` and `BlockMaskedAxis2Entangler`."""

    mode: BlockDiffAttnMode = "joint_2l"
    block_size: int = 32
    clean_mask_mode: CleanPrefixMaskMode = "token_causal"
    window_size: int = 0
    base_seq_len: int | None = None
    eps: float = DEFAULT_BD_ATTN_EPS
    normalize_out: bool = False
    query_chunk_size: int = DEFAULT_BD_EAGER_QUERY_CHUNK_SIZE
    return_p_noclick: bool = False
    future_alpha: float = 1.0

    def __post_init__(self) -> None:
        if self.mode not in ("pure_ar", "joint_2l", "kv_cached_block", "kv_cached_ar", "block_annealed"):
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if self.clean_mask_mode not in ("token_causal", "block_causal"):
            raise ValueError(f"Unsupported clean_mask_mode: {self.clean_mask_mode!r}")
        if int(self.block_size) < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")
        if int(self.window_size) < 0:
            raise ValueError(f"window_size must be >= 0, got {self.window_size}")
        if float(self.eps) <= 0.0:
            raise ValueError(f"eps must be > 0, got {self.eps}")
        if int(self.query_chunk_size) < 1:
            raise ValueError(f"query_chunk_size must be >= 1, got {self.query_chunk_size}")
        if self.base_seq_len is not None and int(self.base_seq_len) < 1:
            raise ValueError(f"base_seq_len must be >= 1, got {self.base_seq_len}")
        if not (0.0 <= float(self.future_alpha) <= 1.0):
            raise ValueError(f"future_alpha must be in [0, 1], got {self.future_alpha}")


def _resolve_mask_geometry(
    seq_q: int,
    seq_k: int,
    doc_ids: Tensor | None,
    cfg: BlockDiffMaskConfig,
) -> tuple[int, int, int, Tensor | None]:
    """Resolve `(mode_code, base_len, prefix_len, resolved_doc_ids)` validating tensor lengths."""
    if cfg.mode in ("pure_ar", "block_annealed"):
        if seq_q != seq_k:
            raise ValueError(f"{cfg.mode} requires seq_q == seq_k, got {seq_q} vs {seq_k}")
        if doc_ids is not None and doc_ids.size(1) != seq_k:
            raise ValueError(f"{cfg.mode} doc_ids length {doc_ids.size(1)} != seq_k {seq_k}")
        mc = BD_MODE_PURE_AR if cfg.mode == "pure_ar" else BD_MODE_BLOCK_ANNEALED
        return mc, seq_q, 0, doc_ids

    if cfg.mode == "joint_2l":
        if seq_q != seq_k:
            raise ValueError(f"joint_2l requires seq_q == seq_k, got {seq_q} vs {seq_k}")
        base_len = (seq_q // 2) if cfg.base_seq_len is None else int(cfg.base_seq_len)
        if base_len < 1 or seq_q != 2 * base_len:
            raise ValueError(f"joint_2l requires seq_q == 2 * base_len, got seq_q={seq_q}, base_len={base_len}")
        resolved_docs = doc_ids
        if doc_ids is not None:
            if doc_ids.size(1) == base_len:
                resolved_docs = torch.cat([doc_ids, doc_ids], dim=1)
            elif doc_ids.size(1) != seq_k:
                raise ValueError(f"joint_2l doc_ids length {doc_ids.size(1)} != {base_len} or {seq_k}")
        return BD_MODE_JOINT_2L, base_len, 0, resolved_docs

    if seq_k < seq_q:
        raise ValueError(f"{cfg.mode} requires seq_k >= seq_q, got {seq_k} < {seq_q}")
    if doc_ids is not None and doc_ids.size(1) != seq_k:
        raise ValueError(f"{cfg.mode} doc_ids length {doc_ids.size(1)} != seq_k {seq_k}")
    mode_code = BD_MODE_KV_CACHED_BLOCK if cfg.mode == "kv_cached_block" else BD_MODE_KV_CACHED_AR
    return mode_code, seq_k, seq_k - seq_q, doc_ids


def compute_block_diffusion_valid_mask(
    q_idx: Tensor,
    k_idx: Tensor,
    doc_ids: Tensor | None,
    mask_cfg: BlockDiffMaskConfig,
    seq_lens: tuple[int, int] | None = None,
) -> Tensor:
    """Canonical PyTorch mask predicate `M(q, k)` shared across eager attention and Axis-2 (`<= 8` args)."""
    seq_q = int(q_idx.numel()) if seq_lens is None else int(seq_lens[0])
    seq_k = int(k_idx.numel()) if seq_lens is None else int(seq_lens[1])
    mode_code, base_len, prefix_len, res_docs = _resolve_mask_geometry(seq_q, seq_k, doc_ids, mask_cfg)
    b_blk = int(mask_cfg.block_size)
    win = int(mask_cfg.window_size)
    q_col = q_idx.view(1, 1, -1, 1)
    k_row = k_idx.view(1, 1, 1, -1)

    if mode_code == BD_MODE_PURE_AR:
        valid = k_row <= q_col
        if win > 0:
            valid = valid & ((q_col - k_row) < win)
    elif mode_code == BD_MODE_BLOCK_ANNEALED:
        causal = k_row <= q_col
        if win > 0:
            causal = causal & ((q_col - k_row) < win)
        if float(mask_cfg.future_alpha) > 0.0:
            intra = (k_row > q_col) & ((k_row // b_blk) == (q_col // b_blk))
            if win > 0:
                intra = intra & ((k_row - q_col) < win)
            valid = causal | intra
        else:
            valid = causal
    elif mode_code == BD_MODE_JOINT_2L:
        q_noisy = q_col >= base_len
        k_noisy = k_row >= base_len
        pos_q = torch.where(q_noisy, q_col - base_len, q_col)
        pos_k = torch.where(k_noisy, k_row - base_len, k_row)
        blk_q = pos_q // b_blk
        blk_k = pos_k // b_blk
        if mask_cfg.clean_mask_mode == "block_causal":
            clean_ok = (~q_noisy) & (~k_noisy) & (blk_k <= blk_q)
            clean_bidir = (~q_noisy) & (~k_noisy) & (blk_k == blk_q)
        else:
            clean_ok = (~q_noisy) & (~k_noisy) & (pos_k <= pos_q)
            clean_bidir = q_col.new_zeros((), dtype=torch.bool)
        obc_ok = q_noisy & (~k_noisy) & (blk_k < blk_q)
        bd_ok = q_noisy & k_noisy & (blk_k == blk_q)
        valid = clean_ok | obc_ok | bd_ok
        if win > 0:
            same_bidir = bd_ok | clean_bidir
            valid = valid & (((pos_q - pos_k) < win) | same_bidir)
    elif mode_code == BD_MODE_KV_CACHED_BLOCK:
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

    if res_docs is not None:
        doc_q = res_docs[:, prefix_len:][:, q_idx].unsqueeze(1).unsqueeze(-1)
        doc_k = res_docs[:, k_idx].unsqueeze(1).unsqueeze(2)
        valid = valid & (doc_q == doc_k)
    return valid


def compute_block_diffusion_attn_weights(
    q_idx: Tensor,
    k_idx: Tensor,
    doc_ids: Tensor | None,
    mask_cfg: BlockDiffMaskConfig,
    seq_lens: tuple[int, int] | None = None,
) -> Tensor:
    """Return non-negative attention weights `[0, 1]` supporting annealed intra-block future (`<= 8` args)."""
    valid = compute_block_diffusion_valid_mask(q_idx, k_idx, doc_ids, mask_cfg, seq_lens=seq_lens)
    if mask_cfg.mode != "block_annealed":
        return valid.float()
    fut = k_idx.view(1, 1, 1, -1) > q_idx.view(1, 1, -1, 1)
    w = torch.where(fut, valid.new_full((), float(mask_cfg.future_alpha), dtype=torch.float32), 1.0)
    return torch.where(valid, w, w.new_zeros(()))


if HAS_TRITON:

    @triton.jit
    def _bd_valid_mask_tile(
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
        elif MODE == 4:
            causal = offs_n[None, :] <= offs_m[:, None]
            intra = (offs_n[None, :] > offs_m[:, None]) & ((offs_n[None, :] // BLOCK_DIFF_SIZE) == (offs_m[:, None] // BLOCK_DIFF_SIZE))
            if WINDOW_SIZE > 0:
                causal = causal & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
                intra = intra & ((offs_n[None, :] - offs_m[:, None]) < WINDOW_SIZE)
            valid = causal | intra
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
    def _bd_tile_weight(offs_m, offs_n, valid, MODE: tl.constexpr, future_alpha: float):
        if MODE == 4:
            is_fut = offs_n[None, :] > offs_m[:, None]
            return tl.where(valid, tl.where(is_fut, future_alpha, 1.0), 0.0)
        return tl.where(valid, 1.0, 0.0)

    @triton.jit
    def _bd_joint_key_ranges(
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
    def _bd_joint_query_ranges(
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
    def _flash_bd_pboson_fwd_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, vac_ptr, out_re_ptr, out_im_ptr, denom_ptr, inv_vnorm_ptr,
        h_num: int, seq_q: int, seq_k: int, base_len: int, prefix_len: int, d_h: int, eps: float, future_alpha: float,
        PREC: tl.constexpr, MODE: tl.constexpr, BLOCK_DIFF_SIZE: tl.constexpr,
        CLEAN_BLOCK_CAUSAL: tl.constexpr, WINDOW_SIZE: tl.constexpr, HAS_DOC_IDS: tl.constexpr,
        HAS_VAC_FLOOR: tl.constexpr, PER_HEAD_VAC: tl.constexpr, NORMALIZE_OUT: tl.constexpr,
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
        qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
        qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)

        doc_base = pid_b * seq_k
        if HAS_DOC_IDS:
            doc_m = tl.load(doc_ids_ptr + doc_base + prefix_len + offs_m, mask=mask_m, other=-1)
        else:
            doc_m = offs_m

        acc_re = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        acc_im = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        z_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        if MODE == 1:
            c_lo, c_hi, n_lo, n_hi = _bd_joint_key_ranges(
                start_m, end_m, base_len, seq_k, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, BLOCK_N
            )
            clean_lim = tl.minimum(seq_k, base_len)
            for start_n in range(c_lo, c_hi, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)
                mask_n = offs_n < clean_lim
                mask_nd = mask_n[:, None] & mask_d[None, :]
                kv_ptrs = k_bh_base + offs_n[:, None] * d_h + offs_d[None, :]
                kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                c_re = tl.dot(qr, tl.trans(kr), input_precision=PREC) + tl.dot(qi, tl.trans(ki), input_precision=PREC)
                c_im = tl.dot(qi, tl.trans(kr), input_precision=PREC) - tl.dot(qr, tl.trans(ki), input_precision=PREC)
                mag_sq = c_re * c_re + c_im * c_im
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n
                valid = _bd_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
                )
                u = tl.where(valid, mag_sq * mag_sq, 0.0)
                z_acc += tl.sum(u, axis=1)
                acc_re += tl.dot(u, vr, input_precision=PREC)
                acc_im += tl.dot(u, vi, input_precision=PREC)

            for start_n in range(n_lo, n_hi, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)
                mask_n = (offs_n >= base_len) & (offs_n < seq_k)
                mask_nd = mask_n[:, None] & mask_d[None, :]
                kv_ptrs = k_bh_base + offs_n[:, None] * d_h + offs_d[None, :]
                kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                c_re = tl.dot(qr, tl.trans(kr), input_precision=PREC) + tl.dot(qi, tl.trans(ki), input_precision=PREC)
                c_im = tl.dot(qi, tl.trans(kr), input_precision=PREC) - tl.dot(qr, tl.trans(ki), input_precision=PREC)
                mag_sq = c_re * c_re + c_im * c_im
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n
                valid = _bd_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
                )
                u = tl.where(valid, mag_sq * mag_sq, 0.0)
                z_acc += tl.sum(u, axis=1)
                acc_re += tl.dot(u, vr, input_precision=PREC)
                acc_im += tl.dot(u, vi, input_precision=PREC)
        else:
            if MODE == 0:
                lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
                hi_n = tl.minimum(seq_k, end_m)
            elif MODE == 4:
                lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
                hi_n = tl.minimum(seq_k, ((end_m - 1) // BLOCK_DIFF_SIZE + 1) * BLOCK_DIFF_SIZE)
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
                kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                c_re = tl.dot(qr, tl.trans(kr), input_precision=PREC) + tl.dot(qi, tl.trans(ki), input_precision=PREC)
                c_im = tl.dot(qi, tl.trans(kr), input_precision=PREC) - tl.dot(qr, tl.trans(ki), input_precision=PREC)
                mag_sq = c_re * c_re + c_im * c_im
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n
                valid = _bd_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
                )
                u = _bd_tile_weight(offs_m, offs_n, valid, MODE, future_alpha) * (mag_sq * mag_sq)
                z_acc += tl.sum(u, axis=1)
                acc_re += tl.dot(u, vr, input_precision=PREC)
                acc_im += tl.dot(u, vi, input_precision=PREC)

        if HAS_VAC_FLOOR:
            vac_h = tl.load(vac_ptr + pid_h).to(tl.float32) if PER_HEAD_VAC else tl.load(vac_ptr).to(tl.float32)
        else:
            vac_h = eps
        denom = tl.maximum(z_acc + vac_h, eps)
        vb_re, vb_im = acc_re / denom[:, None], acc_im / denom[:, None]
        if NORMALIZE_OUT:
            inv_vn = tl.rsqrt(tl.sum(vb_re * vb_re + vb_im * vb_im, axis=1) + eps)
            or_val, oi_val = vb_re * inv_vn[:, None], vb_im * inv_vn[:, None]
        else:
            inv_vn = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
            or_val, oi_val = vb_re, vb_im

        out_dtype = out_re_ptr.dtype.element_ty
        tl.store(out_re_ptr + q_ptrs, or_val.to(out_dtype), mask=mask_md)
        tl.store(out_im_ptr + q_ptrs, oi_val.to(out_dtype), mask=mask_md)
        row_ptrs = bh_idx * seq_q + offs_m
        tl.store(denom_ptr + row_ptrs, denom, mask=mask_m)
        tl.store(inv_vnorm_ptr + row_ptrs, inv_vn, mask=mask_m)

    @triton.jit
    def _flash_bd_pboson_bwd_q_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, g_vb_re_ptr, g_vb_im_ptr, denom_ptr, dot_gw_ptr, dq_re_ptr, dq_im_ptr,
        h_num: int, seq_q: int, seq_k: int, base_len: int, prefix_len: int, d_h: int, future_alpha: float,
        PREC: tl.constexpr, MODE: tl.constexpr, BLOCK_DIFF_SIZE: tl.constexpr,
        CLEAN_BLOCK_CAUSAL: tl.constexpr, WINDOW_SIZE: tl.constexpr, HAS_DOC_IDS: tl.constexpr,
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
        qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
        qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
        gv_r = tl.load(g_vb_re_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
        gv_i = tl.load(g_vb_im_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
        row_ptrs = bh_idx * seq_q + offs_m
        denom = tl.load(denom_ptr + row_ptrs, mask=mask_m, other=1.0).to(tl.float32)[:, None]
        dot_gw = tl.load(dot_gw_ptr + row_ptrs, mask=mask_m, other=0.0).to(tl.float32)[:, None]

        doc_base = pid_b * seq_k
        doc_m = tl.load(doc_ids_ptr + doc_base + prefix_len + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m
        dq_r = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        dq_i = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        if MODE == 1:
            c_lo, c_hi, n_lo, n_hi = _bd_joint_key_ranges(
                start_m, end_m, base_len, seq_k, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, BLOCK_N
            )
            clean_lim = tl.minimum(seq_k, base_len)
            for start_n in range(c_lo, c_hi, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)
                mask_n = offs_n < clean_lim
                mask_nd = mask_n[:, None] & mask_d[None, :]
                kv_ptrs = k_bh_base + offs_n[:, None] * d_h + offs_d[None, :]
                kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                c_re = tl.dot(qr, tl.trans(kr), input_precision=PREC) + tl.dot(qi, tl.trans(ki), input_precision=PREC)
                c_im = tl.dot(qi, tl.trans(kr), input_precision=PREC) - tl.dot(qr, tl.trans(ki), input_precision=PREC)
                mag_sq = c_re * c_re + c_im * c_im
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n
                valid = _bd_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
                )
                dw = tl.dot(gv_r, tl.trans(vr), input_precision=PREC) + tl.dot(gv_i, tl.trans(vi), input_precision=PREC)
                du = tl.where(valid, (dw - dot_gw) / denom, 0.0)
                scale = 4.0 * du * mag_sq
                dc_re, dc_im = scale * c_re, scale * c_im
                dq_r += tl.dot(dc_re, kr, input_precision=PREC) - tl.dot(dc_im, ki, input_precision=PREC)
                dq_i += tl.dot(dc_re, ki, input_precision=PREC) + tl.dot(dc_im, kr, input_precision=PREC)

            for start_n in range(n_lo, n_hi, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)
                mask_n = (offs_n >= base_len) & (offs_n < seq_k)
                mask_nd = mask_n[:, None] & mask_d[None, :]
                kv_ptrs = k_bh_base + offs_n[:, None] * d_h + offs_d[None, :]
                kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                c_re = tl.dot(qr, tl.trans(kr), input_precision=PREC) + tl.dot(qi, tl.trans(ki), input_precision=PREC)
                c_im = tl.dot(qi, tl.trans(kr), input_precision=PREC) - tl.dot(qr, tl.trans(ki), input_precision=PREC)
                mag_sq = c_re * c_re + c_im * c_im
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n
                valid = _bd_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
                )
                dw = tl.dot(gv_r, tl.trans(vr), input_precision=PREC) + tl.dot(gv_i, tl.trans(vi), input_precision=PREC)
                du = tl.where(valid, (dw - dot_gw) / denom, 0.0)
                scale = 4.0 * du * mag_sq
                dc_re, dc_im = scale * c_re, scale * c_im
                dq_r += tl.dot(dc_re, kr, input_precision=PREC) - tl.dot(dc_im, ki, input_precision=PREC)
                dq_i += tl.dot(dc_re, ki, input_precision=PREC) + tl.dot(dc_im, kr, input_precision=PREC)
        else:
            if MODE == 0:
                lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
                hi_n = tl.minimum(seq_k, end_m)
            elif MODE == 4:
                lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
                hi_n = tl.minimum(seq_k, ((end_m - 1) // BLOCK_DIFF_SIZE + 1) * BLOCK_DIFF_SIZE)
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
                kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
                c_re = tl.dot(qr, tl.trans(kr), input_precision=PREC) + tl.dot(qi, tl.trans(ki), input_precision=PREC)
                c_im = tl.dot(qi, tl.trans(kr), input_precision=PREC) - tl.dot(qr, tl.trans(ki), input_precision=PREC)
                mag_sq = c_re * c_re + c_im * c_im
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n
                valid = _bd_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
                )
                dw = tl.dot(gv_r, tl.trans(vr), input_precision=PREC) + tl.dot(gv_i, tl.trans(vi), input_precision=PREC)
                du = _bd_tile_weight(offs_m, offs_n, valid, MODE, future_alpha) * ((dw - dot_gw) / denom)
                scale = 4.0 * du * mag_sq
                dc_re, dc_im = scale * c_re, scale * c_im
                dq_r += tl.dot(dc_re, kr, input_precision=PREC) - tl.dot(dc_im, ki, input_precision=PREC)
                dq_i += tl.dot(dc_re, ki, input_precision=PREC) + tl.dot(dc_im, kr, input_precision=PREC)

        out_dtype = dq_re_ptr.dtype.element_ty
        tl.store(dq_re_ptr + q_ptrs, dq_r.to(out_dtype), mask=mask_md)
        tl.store(dq_im_ptr + q_ptrs, dq_i.to(out_dtype), mask=mask_md)

    @triton.jit
    def _flash_bd_pboson_bwd_kv_kernel(
        q_re_ptr, q_im_ptr, k_re_ptr, k_im_ptr, v_re_ptr, v_im_ptr,
        doc_ids_ptr, g_vb_re_ptr, g_vb_im_ptr, denom_ptr, dot_gw_ptr,
        dk_re_ptr, dk_im_ptr, dv_re_ptr, dv_im_ptr,
        h_num: int, seq_q: int, seq_k: int, base_len: int, prefix_len: int, d_h: int, future_alpha: float,
        PREC: tl.constexpr, MODE: tl.constexpr, BLOCK_DIFF_SIZE: tl.constexpr,
        CLEAN_BLOCK_CAUSAL: tl.constexpr, WINDOW_SIZE: tl.constexpr, HAS_DOC_IDS: tl.constexpr,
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
        kr = tl.load(k_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
        ki = tl.load(k_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
        vr = tl.load(v_re_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
        vi = tl.load(v_im_ptr + kv_ptrs, mask=mask_nd, other=0.0).to(tl.float32)

        doc_base = pid_b * seq_k
        doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n
        dk_r = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dk_i = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv_r = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv_i = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

        if MODE == 1:
            mc_lo, mc_hi, mn_lo, mn_hi = _bd_joint_query_ranges(
                start_n, end_n, base_len, seq_q, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, BLOCK_M
            )
            clean_q_lim = tl.minimum(seq_q, base_len)
            for start_m in range(mc_lo, mc_hi, BLOCK_M):
                offs_m = start_m + tl.arange(0, BLOCK_M)
                mask_m = offs_m < clean_q_lim
                mask_md = mask_m[:, None] & mask_d[None, :]
                q_ptrs = q_bh_base + offs_m[:, None] * d_h + offs_d[None, :]
                qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
                qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
                gv_r = tl.load(g_vb_re_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
                gv_i = tl.load(g_vb_im_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
                row_ptrs = bh_idx * seq_q + offs_m
                denom = tl.load(denom_ptr + row_ptrs, mask=mask_m, other=1.0).to(tl.float32)[:, None]
                dot_gw = tl.load(dot_gw_ptr + row_ptrs, mask=mask_m, other=0.0).to(tl.float32)[:, None]
                c_re = tl.dot(qr, tl.trans(kr), input_precision=PREC) + tl.dot(qi, tl.trans(ki), input_precision=PREC)
                c_im = tl.dot(qi, tl.trans(kr), input_precision=PREC) - tl.dot(qr, tl.trans(ki), input_precision=PREC)
                mag_sq = c_re * c_re + c_im * c_im
                doc_m = tl.load(doc_ids_ptr + doc_base + prefix_len + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m
                valid = _bd_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
                )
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

            for start_m in range(mn_lo, mn_hi, BLOCK_M):
                offs_m = start_m + tl.arange(0, BLOCK_M)
                mask_m = (offs_m >= base_len) & (offs_m < seq_q)
                mask_md = mask_m[:, None] & mask_d[None, :]
                q_ptrs = q_bh_base + offs_m[:, None] * d_h + offs_d[None, :]
                qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
                qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
                gv_r = tl.load(g_vb_re_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
                gv_i = tl.load(g_vb_im_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
                row_ptrs = bh_idx * seq_q + offs_m
                denom = tl.load(denom_ptr + row_ptrs, mask=mask_m, other=1.0).to(tl.float32)[:, None]
                dot_gw = tl.load(dot_gw_ptr + row_ptrs, mask=mask_m, other=0.0).to(tl.float32)[:, None]
                c_re = tl.dot(qr, tl.trans(kr), input_precision=PREC) + tl.dot(qi, tl.trans(ki), input_precision=PREC)
                c_im = tl.dot(qi, tl.trans(kr), input_precision=PREC) - tl.dot(qr, tl.trans(ki), input_precision=PREC)
                mag_sq = c_re * c_re + c_im * c_im
                doc_m = tl.load(doc_ids_ptr + doc_base + prefix_len + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m
                valid = _bd_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
                )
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
        else:
            if MODE == 0:
                m_lo = (start_n // BLOCK_M) * BLOCK_M
                m_hi = seq_q if WINDOW_SIZE <= 0 else tl.minimum(seq_q, end_n + WINDOW_SIZE - 1)
            elif MODE == 4:
                blk_lo = (start_n // BLOCK_DIFF_SIZE) * BLOCK_DIFF_SIZE
                blk_hi = ((end_n - 1) // BLOCK_DIFF_SIZE + 1) * BLOCK_DIFF_SIZE
                m_lo = (blk_lo // BLOCK_M) * BLOCK_M
                m_hi = seq_q if WINDOW_SIZE <= 0 else tl.minimum(seq_q, tl.maximum(end_n + WINDOW_SIZE - 1, blk_hi))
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
                qr = tl.load(q_re_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
                qi = tl.load(q_im_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
                gv_r = tl.load(g_vb_re_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
                gv_i = tl.load(g_vb_im_ptr + q_ptrs, mask=mask_md, other=0.0).to(tl.float32)
                row_ptrs = bh_idx * seq_q + offs_m
                denom = tl.load(denom_ptr + row_ptrs, mask=mask_m, other=1.0).to(tl.float32)[:, None]
                dot_gw = tl.load(dot_gw_ptr + row_ptrs, mask=mask_m, other=0.0).to(tl.float32)[:, None]
                c_re = tl.dot(qr, tl.trans(kr), input_precision=PREC) + tl.dot(qi, tl.trans(ki), input_precision=PREC)
                c_im = tl.dot(qi, tl.trans(kr), input_precision=PREC) - tl.dot(qr, tl.trans(ki), input_precision=PREC)
                mag_sq = c_re * c_re + c_im * c_im
                doc_m = tl.load(doc_ids_ptr + doc_base + prefix_len + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m
                valid = _bd_valid_mask_tile(
                    offs_m, offs_n, mask_m, mask_n, doc_m, doc_n, base_len, prefix_len,
                    MODE, BLOCK_DIFF_SIZE, CLEAN_BLOCK_CAUSAL, WINDOW_SIZE, HAS_DOC_IDS,
                )
                tw = _bd_tile_weight(offs_m, offs_n, valid, MODE, future_alpha)
                u = tw * (mag_sq * mag_sq)
                w = u / denom
                dv_r += tl.dot(tl.trans(w), gv_r, input_precision=PREC)
                dv_i += tl.dot(tl.trans(w), gv_i, input_precision=PREC)
                dw = tl.dot(gv_r, tl.trans(vr), input_precision=PREC) + tl.dot(gv_i, tl.trans(vi), input_precision=PREC)
                du = tw * ((dw - dot_gw) / denom)
                scale = 4.0 * du * mag_sq
                dc_re, dc_im = scale * c_re, scale * c_im
                dk_r += tl.dot(tl.trans(dc_re), qr, input_precision=PREC) + tl.dot(tl.trans(dc_im), qi, input_precision=PREC)
                dk_i += tl.dot(tl.trans(dc_re), qi, input_precision=PREC) - tl.dot(tl.trans(dc_im), qr, input_precision=PREC)

        out_dtype = dk_re_ptr.dtype.element_ty
        tl.store(dk_re_ptr + kv_ptrs, dk_r.to(out_dtype), mask=mask_nd)
        tl.store(dk_im_ptr + kv_ptrs, dk_i.to(out_dtype), mask=mask_nd)
        tl.store(dv_re_ptr + kv_ptrs, dv_r.to(out_dtype), mask=mask_nd)
        tl.store(dv_im_ptr + kv_ptrs, dv_i.to(out_dtype), mask=mask_nd)


def _select_triton_bd_tiles(
    seq_q: int,
    seq_k: int,
    block_d: int,
    is_backward: bool,
) -> tuple[int, int, int | None]:
    """Select SMEM-safe `(BLOCK_M, BLOCK_N, num_stages)` caps for head dimension `block_d` (`<= 8` args)."""
    if block_d >= TRITON_BD_XL_HEAD_DIM:
        tile_cap = TRITON_BD_XL_HEAD_TILE if is_backward else TRITON_BD_LARGE_HEAD_TILE
        stages: int | None = TRITON_BD_BWD_XL_STAGES
    elif block_d >= TRITON_BD_LARGE_HEAD_DIM:
        tile_cap = TRITON_BD_LARGE_HEAD_TILE
        stages = None
    else:
        tile_cap = TRITON_BD_BLOCK_M
        stages = None
    bm = min(tile_cap, max(TRITON_BD_MIN_BLOCK, triton.next_power_of_2(seq_q)))
    bn = min(tile_cap if block_d >= TRITON_BD_LARGE_HEAD_DIM else TRITON_BD_BLOCK_N, max(TRITON_BD_MIN_BLOCK, triton.next_power_of_2(seq_k)))
    return bm, bn, stages


def _launch_triton_with_smem_fallback(
    kernel: Any,
    grid_fn: Any,
    kernel_args: tuple[Any, ...],
    kernel_kwargs: dict[str, Any],
    num_stages: int | None,
) -> None:
    """Launch Triton kernel and fall back to `(16, 16, num_stages=1)` on `OutOfResources`."""
    kw = dict(kernel_kwargs)
    if num_stages is not None:
        kw["num_stages"] = num_stages
    try:
        kernel[grid_fn(kw["BLOCK_M"], kw["BLOCK_N"])](*kernel_args, **kw)
    except OutOfResources:
        kw["BLOCK_M"] = TRITON_BD_MIN_BLOCK
        kw["BLOCK_N"] = TRITON_BD_MIN_BLOCK
        kw["num_stages"] = TRITON_BD_BWD_XL_STAGES
        kernel[grid_fn(TRITON_BD_MIN_BLOCK, TRITON_BD_MIN_BLOCK)](*kernel_args, **kw)


class _FlashBlockDiffusionBornAttnFn(torch.autograd.Function):
    """Rule-9 SRAM-tiled Block-Diffusion + AR `p=2` Born Attention (`8` args incl. `ctx`, `9` saved)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q_re: Tensor,
        q_im: Tensor,
        k_re: Tensor,
        k_im: Tensor,
        v_ri: Tensor,
        vac_floor: Tensor | None,
        attn_meta: tuple[Any, ...],
    ) -> tuple[Tensor, ...]:
        doc_ids, cfg = attn_meta
        b_sz, h_num, seq_q, d_h = q_re.shape
        seq_k = k_re.size(2)
        bh_tot = b_sz * h_num
        mode_code, base_len, prefix_len, res_docs = _resolve_mask_geometry(seq_q, seq_k, doc_ids, cfg)

        block_d = max(TRITON_BD_MIN_BLOCK, triton.next_power_of_2(d_h))
        block_m, block_n, fwd_stages = _select_triton_bd_tiles(seq_q, seq_k, block_d, is_backward=False)

        out_dtype = torch.get_autocast_dtype("cuda") if (q_re.is_cuda and torch.is_autocast_enabled()) else q_re.dtype
        prec = "ieee" if (out_dtype == torch.float32 and not torch.is_autocast_enabled()) else "tf32"

        qr_c, qi_c = q_re.to(dtype=out_dtype).contiguous(), q_im.to(dtype=out_dtype).contiguous()
        kr_c, ki_c = k_re.to(dtype=out_dtype).contiguous(), k_im.to(dtype=out_dtype).contiguous()
        v_ri_c = v_ri.to(dtype=out_dtype).contiguous()

        has_doc_ids = res_docs is not None
        doc_c = res_docs.contiguous() if res_docs is not None else qr_c
        has_vac = vac_floor is not None
        vac_c = vac_floor.float().reshape(-1).contiguous() if vac_floor is not None else qr_c
        per_head_vac = bool(has_vac and vac_c.numel() > 1)

        out_re, out_im = torch.empty_like(qr_c), torch.empty_like(qi_c)
        denom = torch.empty((bh_tot, seq_q), device=q_re.device, dtype=torch.float32)
        inv_vnorm = torch.empty((bh_tot, seq_q), device=q_re.device, dtype=torch.float32)

        clean_bc = 1 if cfg.clean_mask_mode == "block_causal" else 0
        _launch_triton_with_smem_fallback(
            _flash_bd_pboson_fwd_kernel,
            lambda bm, bn: (triton.cdiv(seq_q, bm), b_sz, h_num),
            (qr_c, qi_c, kr_c, ki_c, v_ri_c[0], v_ri_c[1], doc_c, vac_c, out_re, out_im, denom, inv_vnorm),
            {
                "h_num": h_num, "seq_q": seq_q, "seq_k": seq_k, "base_len": base_len, "prefix_len": prefix_len,
                "d_h": d_h, "eps": float(cfg.eps), "future_alpha": float(cfg.future_alpha),
                "PREC": prec, "MODE": mode_code,
                "BLOCK_DIFF_SIZE": int(cfg.block_size), "CLEAN_BLOCK_CAUSAL": clean_bc,
                "WINDOW_SIZE": int(cfg.window_size), "HAS_DOC_IDS": has_doc_ids,
                "HAS_VAC_FLOOR": has_vac, "PER_HEAD_VAC": per_head_vac, "NORMALIZE_OUT": bool(cfg.normalize_out),
                "BLOCK_M": block_m, "BLOCK_N": block_n, "BLOCK_D": block_d,
            },
            fwd_stages,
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
        ctx.block_meta = (
            block_m, block_n, block_d, prec, mode_code, base_len, prefix_len,
            int(cfg.block_size), clean_bc, int(cfg.window_size), has_doc_ids, bool(cfg.normalize_out),
            float(cfg.future_alpha),
        )
        if cfg.return_p_noclick:
            vac_num = (vac_c.view(1, h_num, 1) if per_head_vac else vac_c.view(1, 1, 1)) if has_vac else denom.new_full((1, 1, 1), float(cfg.eps))
            p_noclick = (vac_num / denom.view(b_sz, h_num, seq_q)).detach()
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
        (
            block_m, block_n, block_d, prec, mode_code, base_len, prefix_len,
            b_blk, clean_bc, window_size, has_doc_ids, normalize_out, future_alpha,
        ) = ctx.block_meta
        has_vac, vac_numel, vac_shape, vac_dtype = ctx.vac_meta
        q_dt, k_dt, v_dt = ctx.in_dtypes
        b_sz, h_num, seq_q, d_h = qr_c.shape
        seq_k = kr_c.size(2)

        gor_f, goi_f = grad_out_re.float().contiguous(), grad_out_im.float().contiguous()
        or_f, oi_f = out_re.float(), out_im.float()
        if normalize_out:
            dot_og = (or_f * gor_f + oi_f * goi_f).sum(dim=-1, keepdim=True)
            inv_vn_4d = inv_vnorm.view(b_sz, h_num, seq_q, 1)
            g_vb_re = (inv_vn_4d * (gor_f - dot_og * or_f)).contiguous()
            g_vb_im = (inv_vn_4d * (goi_f - dot_og * oi_f)).contiguous()
            safe_inv = torch.maximum(inv_vnorm.view(b_sz, h_num, seq_q), inv_vnorm.new_tensor(BD_INV_VNORM_SAFE_FLOOR))
            dot_gw_3d = (g_vb_re * or_f + g_vb_im * oi_f).sum(dim=-1) / safe_inv
        else:
            g_vb_re, g_vb_im = gor_f, goi_f
            dot_gw_3d = (g_vb_re * or_f + g_vb_im * oi_f).sum(dim=-1)

        dot_gw = dot_gw_3d.reshape(b_sz * h_num, seq_q).contiguous()
        grad_vac: Tensor | None = None
        if has_vac:
            d_vac_bhm = -(dot_gw_3d / denom.view(b_sz, h_num, seq_q))
            raw_gvac = d_vac_bhm.sum().view(vac_shape) if vac_numel == 1 else d_vac_bhm.sum(dim=(0, 2)).view(vac_shape)
            grad_vac = raw_gvac.to(dtype=vac_dtype)

        doc_ptr = ctx.doc_ids if has_doc_ids else qr_c
        dq_re, dq_im = torch.empty_like(qr_c), torch.empty_like(qi_c)
        dk_re, dk_im = torch.empty_like(kr_c), torch.empty_like(ki_c)
        dv_ri = torch.empty_like(v_ri_c)

        bwd_m, bwd_n, bwd_stages = _select_triton_bd_tiles(seq_q, seq_k, block_d, is_backward=True)
        bwd_kw = {
            "h_num": h_num, "seq_q": seq_q, "seq_k": seq_k, "base_len": base_len, "prefix_len": prefix_len, "d_h": d_h,
            "future_alpha": float(future_alpha), "PREC": prec, "MODE": mode_code, "BLOCK_DIFF_SIZE": b_blk,
            "CLEAN_BLOCK_CAUSAL": clean_bc, "WINDOW_SIZE": window_size, "HAS_DOC_IDS": has_doc_ids,
            "BLOCK_M": bwd_m, "BLOCK_N": bwd_n, "BLOCK_D": block_d,
        }
        _launch_triton_with_smem_fallback(
            _flash_bd_pboson_bwd_q_kernel,
            lambda bm, bn: (triton.cdiv(seq_q, bm), b_sz, h_num),
            (qr_c, qi_c, kr_c, ki_c, v_ri_c[0], v_ri_c[1], doc_ptr, g_vb_re, g_vb_im, denom, dot_gw, dq_re, dq_im),
            bwd_kw,
            bwd_stages,
        )
        _launch_triton_with_smem_fallback(
            _flash_bd_pboson_bwd_kv_kernel,
            lambda bm, bn: (triton.cdiv(seq_k, bn), b_sz, h_num),
            (qr_c, qi_c, kr_c, ki_c, v_ri_c[0], v_ri_c[1], doc_ptr, g_vb_re, g_vb_im, denom, dot_gw, dk_re, dk_im, dv_ri[0], dv_ri[1]),
            bwd_kw,
            bwd_stages,
        )
        return dq_re.to(dtype=q_dt), dq_im.to(dtype=q_dt), dk_re.to(dtype=k_dt), dk_im.to(dtype=k_dt), dv_ri.to(dtype=v_dt), grad_vac, None


def _eager_block_diffusion_pboson_attn(
    q_pair: tuple[Tensor, Tensor],
    k_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    doc_ids: Tensor | None = None,
    mask_cfg: BlockDiffMaskConfig | None = None,
    vac_floor: Tensor | None = None,
) -> tuple[Tensor, ...]:
    """Query-chunked exact CPU/`float64` fallback for block-diffusion + AR `p=2` Born attention (`<= 8` args)."""
    c = mask_cfg if mask_cfg is not None else BlockDiffMaskConfig()
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    _, h_num, seq_q, _ = q_re.shape
    seq_k = k_re.size(2)
    _, _, _, res_docs = _resolve_mask_geometry(seq_q, seq_k, doc_ids, c)

    acc_dt = torch.float64 if q_re.dtype == torch.float64 else torch.float32
    out_dt = torch.get_autocast_dtype("cuda") if (q_re.is_cuda and torch.is_autocast_enabled()) else q_re.dtype
    qr_f, qi_f = q_re.to(dtype=acc_dt), q_im.to(dtype=acc_dt)
    kr_t, ki_t = k_re.to(dtype=acc_dt).transpose(-1, -2), k_im.to(dtype=acc_dt).transpose(-1, -2)
    vr_f, vi_f = v_re.to(dtype=acc_dt), v_im.to(dtype=acc_dt)

    if vac_floor is not None:
        vf = vac_floor.to(dtype=acc_dt)
        vac_term = vf.view(1, h_num, 1, 1) if (vf.numel() == h_num and vf.ndim >= 1) else vf.view(1, 1, 1, 1)
    else:
        vac_term = qr_f.new_full((1, 1, 1, 1), float(c.eps))

    q_chunk = max(1, min(seq_q, int(c.query_chunk_size)))
    q_all = torch.arange(seq_q, device=q_re.device, dtype=torch.long)
    k_all = torch.arange(seq_k, device=q_re.device, dtype=torch.long)
    out_re_chunks, out_im_chunks, pnc_chunks = [], [], []

    for q0 in range(0, seq_q, q_chunk):
        q1 = min(seq_q, q0 + q_chunk)
        qr_c, qi_c = qr_f[:, :, q0:q1, :], qi_f[:, :, q0:q1, :]
        c_re = torch.matmul(qr_c, kr_t) + torch.matmul(qi_c, ki_t)
        c_im = torch.matmul(qi_c, kr_t) - torch.matmul(qr_c, ki_t)
        mag_sq = c_re * c_re + c_im * c_im

        if c.mode == "block_annealed":
            attn_w = compute_block_diffusion_attn_weights(
                q_all[q0:q1], k_all, res_docs, c, seq_lens=(seq_q, seq_k)
            ).to(dtype=acc_dt)
            u = attn_w * (mag_sq * mag_sq)
        else:
            valid = compute_block_diffusion_valid_mask(
                q_all[q0:q1], k_all, res_docs, c, seq_lens=(seq_q, seq_k)
            )
            u = torch.where(valid, mag_sq * mag_sq, mag_sq.new_zeros(()))
        denom = torch.maximum(u.sum(dim=-1, keepdim=True) + vac_term, u.new_tensor(float(c.eps)))

        vb_re = torch.matmul(u, vr_f) / denom
        vb_im = torch.matmul(u, vi_f) / denom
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


def flash_block_diffusion_pboson_attn_triton(
    q_pair: tuple[Tensor, Tensor],
    k_pair: tuple[Tensor, Tensor],
    v_pair: tuple[Tensor, Tensor],
    doc_ids: Tensor | None = None,
    mask_cfg: BlockDiffMaskConfig | None = None,
    vac_floor: Tensor | None = None,
) -> tuple[Tensor, ...]:
    """Execute block-diffusion + AR Flash `p=2` complex Born attention (`<= 8` args)."""
    c = mask_cfg if mask_cfg is not None else BlockDiffMaskConfig()
    q_re, q_im = q_pair
    k_re, k_im = k_pair
    v_re, v_im = v_pair
    if HAS_TRITON and q_re.is_cuda and q_re.dtype != torch.float64 and not torch.compiler.is_compiling():
        v_ri = torch.stack([v_re, v_im], dim=0)
        return _FlashBlockDiffusionBornAttnFn.apply(  # type: ignore[return-value]
            q_re, q_im, k_re, k_im, v_ri, vac_floor, (doc_ids, c)
        )
    return _eager_block_diffusion_pboson_attn(
        (q_re, q_im), (k_re, k_im), (v_re, v_im), doc_ids=doc_ids, mask_cfg=c, vac_floor=vac_floor
    )


__all__ = [
    "BD_MODE_BLOCK_ANNEALED",
    "BD_MODE_JOINT_2L",
    "BD_MODE_KV_CACHED_AR",
    "BD_MODE_KV_CACHED_BLOCK",
    "BD_MODE_PURE_AR",
    "BlockDiffAttnMode",
    "BlockDiffMaskConfig",
    "CleanPrefixMaskMode",
    "_eager_block_diffusion_pboson_attn",
    "_resolve_mask_geometry",
    "compute_block_diffusion_attn_weights",
    "compute_block_diffusion_valid_mask",
    "flash_block_diffusion_pboson_attn_triton",
]
