r"""Zero-Graph-Break CUDA Triton BF16 Tensor-Core Real Hilbert Born Attention (`B1-pure` & `B1-poly`).

When to Use This Building Block:
- Use `triton_real_born_attn` and `TritonRealBornConfig` for ATG Step 1 Real Hilbert Space
  attention ablations (`H = 8, d_real = 128`, `0` `exp`/`softmax`/`relu`/`complex64`, `0` Dynamo
  graph breaks via `torch.library.custom_op` + `register_fake` + `register_autograd`):
  - `score_mode="pure_r2"` (`Arm B1-pure`):
    $$r = \langle q_i, k_j \rangle_{\mathbb{R}}, \quad s = r^2, \quad w_h(s) = s^2 + \gamma_h s^4.$$
  - `score_mode="poly_aa"` (`Arm B1-poly`, anti-aliased real polynomial suppressing `180°` RoPE echo):
    $$r = \langle q_i, k_j \rangle_{\mathbb{R}}, \quad s = \bigl(\tfrac{1}{2} r (1 + r)\bigr)^2, \quad w_h(s) = s^2 + \gamma_h s^4.$$

Why It Was Built & Mathematical Provenance (ATG Step 1 / Rule 9 / Gate G4):
- Eliminates complex `2×2` Cauchy-Riemann `QK^T` & `PV` tiling (`1` BF16 Tensor-Core `tl.dot` per
  `QK^T` tile instead of `4`, `1` for `PV` instead of `2`) while keeping `Z_t = \sum_j w_h + \varepsilon_h`
  strictly matched to `Wave 114 / Arm B2` for clean kernel isolation.
- Falls back automatically to exact pure-quantum PyTorch when on CPU, FP64, or inside
  `StrictQuantumDispatchMode`.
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
# ==============================================================================
ATG_REAL_BORN_EPS: float = 1.0e-8
ATG_REAL_MIN_BLOCK: int = 16
ATG_REAL_FWD_BLOCK_M: int = 64
ATG_REAL_FWD_BLOCK_N: int = 32
ATG_REAL_BWD_BLOCK_M: int = 32
ATG_REAL_BWD_BLOCK_N: int = 32
ATG_REAL_EAGER_CHUNK: int = 256
ATG_SCORE_MODE_PURE_R2: int = 0
ATG_SCORE_MODE_POLY_AA: int = 1
ATG_VALID_SCORE_MODES: tuple[str, ...] = ("pure_r2", "poly_aa")

_ATG_TILE_CACHE: dict[tuple[int, int, int, int, bool], tuple[int, int, int, int]] = {}


def resolve_real_score_mode_id(score_mode: str) -> int:
    """Map `'pure_r2'` -> `0` and `'poly_aa'` -> `1`."""
    sm = str(score_mode).strip().lower()
    if sm == "pure_r2":
        return ATG_SCORE_MODE_PURE_R2
    if sm == "poly_aa":
        return ATG_SCORE_MODE_POLY_AA
    raise ValueError(f"Unsupported real Born score_mode={score_mode!r}; expected {ATG_VALID_SCORE_MODES}")


@dataclass(frozen=True)
class TritonRealBornConfig:
    """Configuration for `triton_real_born_attn` (`5` fields <= 8, Rule 2)."""

    score_mode: str = "poly_aa"
    window_size: int = 0
    eps: float = ATG_REAL_BORN_EPS
    use_triton: bool = True
    query_chunk_size: int = ATG_REAL_EAGER_CHUNK

    def __post_init__(self) -> None:
        resolve_real_score_mode_id(self.score_mode)


if HAS_TRITON:

    @triton.jit
    def _atg_real_born_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        doc_ids_ptr,
        hparams_ptr,
        out_ptr,
        denom_ptr,
        h_num: int,
        seq_t: int,
        d_h: int,
        eps: float,
        SCORE_MODE: tl.constexpr,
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
        q = tl.load(q_ptr + q_ptrs, mask=mask_md, other=0.0)
        dot_dtype = q.dtype

        vac_h = tl.load(hparams_ptr + pid_h).to(tl.float32)
        gam_h = tl.load(hparams_ptr + h_num + pid_h).to(tl.float32)

        doc_base = pid_b * seq_t
        doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m

        acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        z_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
        hi_n = tl.minimum(seq_t, end_m)
        for start_n in range(lo_n, hi_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_t
            mask_nd = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = bh_base + offs_n[:, None] * d_h + offs_d[None, :]
            k = tl.load(k_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            v = tl.load(v_ptr + kv_ptrs, mask=mask_nd, other=0.0)

            r = tl.dot(q, tl.trans(k), input_precision="ieee")
            if SCORE_MODE == 1:
                u_aa = 0.5 * r * (1.0 + r)
                s = u_aa * u_aa
            else:
                s = r * r
            s2 = s * s
            poly_w = s2 + gam_h * (s2 * s2)

            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            if WINDOW_SIZE > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
            if HAS_DOC_IDS:
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2)
                valid = valid & (doc_m[:, None] == doc_n[None, :])

            u = tl.where(valid, poly_w, 0.0)
            z_acc += tl.sum(u, axis=1)
            acc += tl.dot(u.to(dot_dtype), v, input_precision="ieee")

        raw_denom = z_acc + vac_h
        denom = tl.where(raw_denom > eps, raw_denom, eps)
        inv_denom = 1.0 / denom[:, None]
        out_dtype = out_ptr.dtype.element_ty
        tl.store(out_ptr + q_ptrs, (acc * inv_denom).to(out_dtype), mask=mask_md)
        tl.store(denom_ptr + bh_idx * seq_t + offs_m, denom, mask=mask_m)

    @triton.jit
    def _atg_real_born_bwd_q_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        doc_ids_ptr,
        go_ptr,
        denom_ptr,
        dot_gw_ptr,
        gamma_ptr,
        dq_ptr,
        dgam_part_ptr,
        h_num: int,
        seq_t: int,
        d_h: int,
        grid_m: int,
        SCORE_MODE: tl.constexpr,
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
        q = tl.load(q_ptr + q_ptrs, mask=mask_md, other=0.0)
        gv = tl.load(go_ptr + q_ptrs, mask=mask_md, other=0.0)
        dot_dtype = q.dtype

        gam_h = tl.load(gamma_ptr + pid_h).to(tl.float32)
        row_ptrs = bh_idx * seq_t + offs_m
        inv_denom = 1.0 / tl.load(denom_ptr + row_ptrs, mask=mask_m, other=1.0).to(tl.float32)[:, None]
        dot_gw = tl.load(dot_gw_ptr + row_ptrs, mask=mask_m, other=0.0).to(tl.float32)[:, None]

        doc_base = pid_b * seq_t
        doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m

        dq = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        dgam_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
        hi_n = tl.minimum(seq_t, end_m)
        for start_n in range(lo_n, hi_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_t
            mask_nd = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = bh_base + offs_n[:, None] * d_h + offs_d[None, :]
            k = tl.load(k_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            v = tl.load(v_ptr + kv_ptrs, mask=mask_nd, other=0.0)

            r = tl.dot(q, tl.trans(k), input_precision="ieee")
            if SCORE_MODE == 1:
                u_aa = 0.5 * r * (1.0 + r)
                s = u_aa * u_aa
                ds_dr = r * (1.0 + r) * (0.5 + r)
            else:
                s = r * r
                ds_dr = 2.0 * r
            s2 = s * s

            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            if WINDOW_SIZE > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
            if HAS_DOC_IDS:
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2)
                valid = valid & (doc_m[:, None] == doc_n[None, :])

            dw = tl.dot(gv, tl.trans(v), input_precision="ieee")
            du = tl.where(valid, (dw - dot_gw) * inv_denom, 0.0)
            dgam_acc += tl.sum(du * (s2 * s2), axis=1)
            dw_ds = 2.0 * s * (1.0 + 2.0 * gam_h * s2)
            dr = (du * dw_ds * ds_dr).to(dot_dtype)
            dq += tl.dot(dr, k, input_precision="ieee")

        out_dtype = dq_ptr.dtype.element_ty
        tl.store(dq_ptr + q_ptrs, dq.to(out_dtype), mask=mask_md)
        tl.store(dgam_part_ptr + bh_idx * grid_m + pid_m, tl.sum(dgam_acc, axis=0))

    @triton.jit
    def _atg_real_born_bwd_kv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        doc_ids_ptr,
        go_ptr,
        denom_ptr,
        dot_gw_ptr,
        gamma_ptr,
        dk_ptr,
        dv_ptr,
        h_num: int,
        seq_t: int,
        d_h: int,
        SCORE_MODE: tl.constexpr,
        WINDOW_SIZE: tl.constexpr,
        HAS_DOC_IDS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n, pid_b, pid_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        start_n = pid_n * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_n = offs_n < seq_t
        mask_d = offs_d < d_h
        mask_nd = mask_n[:, None] & mask_d[None, :]

        bh_idx = pid_b * h_num + pid_h
        bh_base = bh_idx * seq_t * d_h
        kv_ptrs = bh_base + offs_n[:, None] * d_h + offs_d[None, :]
        k = tl.load(k_ptr + kv_ptrs, mask=mask_nd, other=0.0)
        v = tl.load(v_ptr + kv_ptrs, mask=mask_nd, other=0.0)
        dot_dtype = k.dtype

        gam_h = tl.load(gamma_ptr + pid_h).to(tl.float32)
        doc_base = pid_b * seq_t
        doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n

        dk = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

        lo_m = (start_n // BLOCK_M) * BLOCK_M
        hi_m = seq_t if WINDOW_SIZE <= 0 else tl.minimum(seq_t, start_n + BLOCK_N + WINDOW_SIZE)
        for start_m in range(lo_m, hi_m, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < seq_t
            mask_md = mask_m[:, None] & mask_d[None, :]
            q_ptrs = bh_base + offs_m[:, None] * d_h + offs_d[None, :]
            q = tl.load(q_ptr + q_ptrs, mask=mask_md, other=0.0)
            gv = tl.load(go_ptr + q_ptrs, mask=mask_md, other=0.0)

            row_ptrs = bh_idx * seq_t + offs_m
            inv_denom = 1.0 / tl.load(denom_ptr + row_ptrs, mask=mask_m, other=1.0).to(tl.float32)[:, None]
            dot_gw = tl.load(dot_gw_ptr + row_ptrs, mask=mask_m, other=0.0).to(tl.float32)[:, None]

            r = tl.dot(q, tl.trans(k), input_precision="ieee")
            if SCORE_MODE == 1:
                u_aa = 0.5 * r * (1.0 + r)
                s = u_aa * u_aa
                ds_dr = r * (1.0 + r) * (0.5 + r)
            else:
                s = r * r
                ds_dr = 2.0 * r
            s2 = s * s
            poly_w = s2 + gam_h * (s2 * s2)

            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            if WINDOW_SIZE > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
            if HAS_DOC_IDS:
                doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1)
                valid = valid & (doc_m[:, None] == doc_n[None, :])

            p_w = tl.where(valid, poly_w * inv_denom, 0.0).to(dot_dtype)
            dv += tl.dot(tl.trans(p_w), gv, input_precision="ieee")

            dw = tl.dot(gv, tl.trans(v), input_precision="ieee")
            du = tl.where(valid, (dw - dot_gw) * inv_denom, 0.0)
            dw_ds = 2.0 * s * (1.0 + 2.0 * gam_h * s2)
            dr = (du * dw_ds * ds_dr).to(dot_dtype)
            dk += tl.dot(tl.trans(dr), q, input_precision="ieee")

        out_dtype = dk_ptr.dtype.element_ty
        tl.store(dk_ptr + kv_ptrs, dk.to(out_dtype), mask=mask_nd)
        tl.store(dv_ptr + kv_ptrs, dv.to(out_dtype), mask=mask_nd)

    @triton.jit
    def _atg_real_born_unnorm_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        doc_ids_ptr,
        hparams_ptr,
        vac_vec_ptr,
        out_ptr,
        inv_rms_ptr,
        h_num: int,
        seq_t: int,
        d_h: int,
        eps_rms: float,
        SCORE_MODE: tl.constexpr,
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
        q = tl.load(q_ptr + q_ptrs, mask=mask_md, other=0.0)
        dot_dtype = q.dtype
        vac_h = tl.load(hparams_ptr + pid_h).to(tl.float32)
        gam_h = tl.load(hparams_ptr + h_num + pid_h).to(tl.float32)

        doc_base = pid_b * seq_t
        doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m
        acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
        hi_n = tl.minimum(seq_t, end_m)
        for start_n in range(lo_n, hi_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_t
            mask_nd = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = bh_base + offs_n[:, None] * d_h + offs_d[None, :]
            k = tl.load(k_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            v = tl.load(v_ptr + kv_ptrs, mask=mask_nd, other=0.0)

            r = tl.dot(q, tl.trans(k), input_precision="ieee")
            if SCORE_MODE == 1:
                u_aa = 0.5 * r * (1.0 + r)
                s = u_aa * u_aa
            else:
                s = r * r
            s2 = s * s
            poly_w = s2 + gam_h * (s2 * s2)

            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            if WINDOW_SIZE > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
            if HAS_DOC_IDS:
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2)
                valid = valid & (doc_m[:, None] == doc_n[None, :])

            u = tl.where(valid, poly_w, 0.0)
            acc += tl.dot(u.to(dot_dtype), v, input_precision="ieee")

        vv = tl.load(vac_vec_ptr + pid_h * d_h + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        u_f = tl.where(mask_d[None, :], acc + vac_h * vv[None, :], 0.0)
        inv_rms = 1.0 / tl.sqrt(tl.sum(u_f * u_f, axis=1) / d_h + eps_rms)
        out_dtype = out_ptr.dtype.element_ty
        tl.store(out_ptr + q_ptrs, (u_f * inv_rms[:, None]).to(out_dtype), mask=mask_md)
        tl.store(inv_rms_ptr + bh_idx * seq_t + offs_m, inv_rms, mask=mask_m)

    @triton.jit
    def _atg_real_born_unnorm_bwd_q_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        doc_ids_ptr,
        go_ptr,
        gamma_ptr,
        dq_ptr,
        dgam_part_ptr,
        h_num: int,
        seq_t: int,
        d_h: int,
        grid_m: int,
        SCORE_MODE: tl.constexpr,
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
        q = tl.load(q_ptr + q_ptrs, mask=mask_md, other=0.0)
        gv = tl.load(go_ptr + q_ptrs, mask=mask_md, other=0.0)
        dot_dtype = q.dtype
        gam_h = tl.load(gamma_ptr + pid_h).to(tl.float32)

        doc_base = pid_b * seq_t
        doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1) if HAS_DOC_IDS else offs_m
        dq = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        dgam_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        lo_n = 0 if WINDOW_SIZE <= 0 else tl.maximum(0, ((start_m - WINDOW_SIZE + 1) // BLOCK_N) * BLOCK_N)
        hi_n = tl.minimum(seq_t, end_m)
        for start_n in range(lo_n, hi_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_t
            mask_nd = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = bh_base + offs_n[:, None] * d_h + offs_d[None, :]
            k = tl.load(k_ptr + kv_ptrs, mask=mask_nd, other=0.0)
            v = tl.load(v_ptr + kv_ptrs, mask=mask_nd, other=0.0)

            r = tl.dot(q, tl.trans(k), input_precision="ieee")
            if SCORE_MODE == 1:
                u_aa = 0.5 * r * (1.0 + r)
                s = u_aa * u_aa
                ds_dr = r * (1.0 + r) * (0.5 + r)
            else:
                s = r * r
                ds_dr = 2.0 * r
            s2 = s * s

            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            if WINDOW_SIZE > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
            if HAS_DOC_IDS:
                doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2)
                valid = valid & (doc_m[:, None] == doc_n[None, :])

            du = tl.where(valid, tl.dot(gv, tl.trans(v), input_precision="ieee"), 0.0)
            dgam_acc += tl.sum(du * (s2 * s2), axis=1)
            dw_ds = 2.0 * s * (1.0 + 2.0 * gam_h * s2)
            dr = (du * dw_ds * ds_dr).to(dot_dtype)
            dq += tl.dot(dr, k, input_precision="ieee")

        out_dtype = dq_ptr.dtype.element_ty
        tl.store(dq_ptr + q_ptrs, dq.to(out_dtype), mask=mask_md)
        tl.store(dgam_part_ptr + bh_idx * grid_m + pid_m, tl.sum(dgam_acc, axis=0))

    @triton.jit
    def _atg_real_born_unnorm_bwd_kv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        doc_ids_ptr,
        go_ptr,
        gamma_ptr,
        dk_ptr,
        dv_ptr,
        h_num: int,
        seq_t: int,
        d_h: int,
        SCORE_MODE: tl.constexpr,
        WINDOW_SIZE: tl.constexpr,
        HAS_DOC_IDS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n, pid_b, pid_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        start_n = pid_n * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_n = offs_n < seq_t
        mask_d = offs_d < d_h
        mask_nd = mask_n[:, None] & mask_d[None, :]

        bh_idx = pid_b * h_num + pid_h
        bh_base = bh_idx * seq_t * d_h
        kv_ptrs = bh_base + offs_n[:, None] * d_h + offs_d[None, :]
        k = tl.load(k_ptr + kv_ptrs, mask=mask_nd, other=0.0)
        v = tl.load(v_ptr + kv_ptrs, mask=mask_nd, other=0.0)
        dot_dtype = k.dtype
        gam_h = tl.load(gamma_ptr + pid_h).to(tl.float32)

        doc_base = pid_b * seq_t
        doc_n = tl.load(doc_ids_ptr + doc_base + offs_n, mask=mask_n, other=-2) if HAS_DOC_IDS else offs_n
        dk = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

        lo_m = (start_n // BLOCK_M) * BLOCK_M
        hi_m = seq_t if WINDOW_SIZE <= 0 else tl.minimum(seq_t, start_n + BLOCK_N + WINDOW_SIZE)
        for start_m in range(lo_m, hi_m, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < seq_t
            mask_md = mask_m[:, None] & mask_d[None, :]
            q_ptrs = bh_base + offs_m[:, None] * d_h + offs_d[None, :]
            q = tl.load(q_ptr + q_ptrs, mask=mask_md, other=0.0)
            gv = tl.load(go_ptr + q_ptrs, mask=mask_md, other=0.0)

            r = tl.dot(q, tl.trans(k), input_precision="ieee")
            if SCORE_MODE == 1:
                u_aa = 0.5 * r * (1.0 + r)
                s = u_aa * u_aa
                ds_dr = r * (1.0 + r) * (0.5 + r)
            else:
                s = r * r
                ds_dr = 2.0 * r
            s2 = s * s
            poly_w = s2 + gam_h * (s2 * s2)

            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            if WINDOW_SIZE > 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) < WINDOW_SIZE)
            if HAS_DOC_IDS:
                doc_m = tl.load(doc_ids_ptr + doc_base + offs_m, mask=mask_m, other=-1)
                valid = valid & (doc_m[:, None] == doc_n[None, :])

            p_w = tl.where(valid, poly_w, 0.0).to(dot_dtype)
            dv += tl.dot(tl.trans(p_w), gv, input_precision="ieee")

            du = tl.where(valid, tl.dot(gv, tl.trans(v), input_precision="ieee"), 0.0)
            dw_ds = 2.0 * s * (1.0 + 2.0 * gam_h * s2)
            dr = (du * dw_ds * ds_dr).to(dot_dtype)
            dk += tl.dot(tl.trans(dr), q, input_precision="ieee")

        out_dtype = dk_ptr.dtype.element_ty
        tl.store(dk_ptr + kv_ptrs, dk.to(out_dtype), mask=mask_nd)
        tl.store(dv_ptr + kv_ptrs, dv.to(out_dtype), mask=mask_nd)


def _select_atg_tiles(seq_t: int, block_d: int, is_bwd: bool) -> tuple[int, int, int, int]:
    if not is_bwd:
        bm = min(ATG_REAL_FWD_BLOCK_M, max(ATG_REAL_MIN_BLOCK, triton.next_power_of_2(seq_t)))
        bn = min(ATG_REAL_FWD_BLOCK_N, max(ATG_REAL_MIN_BLOCK, triton.next_power_of_2(seq_t)))
        return bm, bn, 4, (2 if block_d <= 128 else 1)
    bm = min(ATG_REAL_BWD_BLOCK_M, max(ATG_REAL_MIN_BLOCK, triton.next_power_of_2(seq_t)))
    bn = min(ATG_REAL_BWD_BLOCK_N, max(ATG_REAL_MIN_BLOCK, triton.next_power_of_2(seq_t)))
    return bm, bn, 4, (2 if block_d <= 128 else 1)


def _launch_atg_with_fallback(
    kernel: Any,
    grid_fn: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    num_warps: int,
    num_stages: int,
) -> tuple[int, int]:
    key = (id(kernel), int(kwargs["BLOCK_D"]), int(kwargs["WINDOW_SIZE"]), int(kwargs["SCORE_MODE"]), bool(kwargs["HAS_DOC_IDS"]))
    if key in _ATG_TILE_CACHE:
        bm, bn, nw, ns = _ATG_TILE_CACHE[key]
        kw = {**kwargs, "BLOCK_M": bm, "BLOCK_N": bn}
        kernel[grid_fn(bm, bn)](*args, **kw, num_warps=nw, num_stages=ns)
        return bm, bn

    bm0, bn0 = int(kwargs["BLOCK_M"]), int(kwargs["BLOCK_N"])
    cands = [(bm0, bn0, num_warps, num_stages), (32, 32, 4, 1), (32, 16, 4, 1), (16, 16, 2, 1)]
    last_err: Exception | None = None
    for bm, bn, nw, ns in cands:
        try:
            kw = {**kwargs, "BLOCK_M": bm, "BLOCK_N": bn}
            kernel[grid_fn(bm, bn)](*args, **kw, num_warps=nw, num_stages=ns)
            _ATG_TILE_CACHE[key] = (bm, bn, nw, ns)
            return bm, bn
        except OutOfResources as err:
            last_err = err
    assert last_err is not None
    raise last_err


@torch.library.custom_op("qdlblocks::atg_real_born_fwd", mutates_args=())
def _atg_real_born_fwd_op(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    doc_ids: Tensor,
    hparams: Tensor,
    score_mode_id: int,
    window_size: int,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Triton forward custom op returning `(out, denom)` (`8` args <= 8)."""
    b_sz, h_num, seq_t, d_h = q.shape
    work_dt = torch.bfloat16 if (q.dtype == torch.bfloat16 or torch.is_autocast_enabled()) else q.dtype
    q_c, k_c, v_c = q.to(work_dt).contiguous(), k.to(work_dt).contiguous(), v.to(work_dt).contiguous()
    hp_c = hparams.float().contiguous()
    has_doc = doc_ids.numel() > 0
    doc_c = doc_ids.contiguous() if has_doc else q_c

    out = torch.empty_like(q_c)
    denom = torch.empty((b_sz * h_num, seq_t), device=q.device, dtype=torch.float32)
    block_d = max(ATG_REAL_MIN_BLOCK, triton.next_power_of_2(d_h))
    bm, bn, nw, ns = _select_atg_tiles(seq_t, block_d, is_bwd=False)
    _launch_atg_with_fallback(
        _atg_real_born_fwd_kernel,
        lambda m_t, _n_t: (triton.cdiv(seq_t, m_t), b_sz, h_num),
        (q_c, k_c, v_c, doc_c, hp_c, out, denom),
        {
            "h_num": h_num, "seq_t": seq_t, "d_h": d_h, "eps": float(eps),
            "SCORE_MODE": int(score_mode_id), "WINDOW_SIZE": int(window_size), "HAS_DOC_IDS": has_doc,
            "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d,
        },
        nw,
        ns,
    )
    return out, denom


@_atg_real_born_fwd_op.register_fake
def _atg_real_born_fwd_fake(
    q: Tensor, k: Tensor, v: Tensor, doc_ids: Tensor, hparams: Tensor, score_mode_id: int, window_size: int, eps: float
) -> tuple[Tensor, Tensor]:
    _ = (k, v, doc_ids, hparams, score_mode_id, window_size, eps)
    b_sz, h_num, seq_t, _ = q.shape
    work_dt = torch.bfloat16 if (q.dtype == torch.bfloat16 or torch.is_autocast_enabled()) else q.dtype
    return torch.empty_like(q, dtype=work_dt), torch.empty((b_sz * h_num, seq_t), device=q.device, dtype=torch.float32)


@torch.library.custom_op("qdlblocks::atg_real_born_bwd", mutates_args=())
def _atg_real_born_bwd_op(
    grad_out: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    row_aux: Tensor,
    doc_ids: Tensor,
    gamma_h: Tensor,
    mode_and_win: list[int],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Triton backward custom op returning `(dq, dk, dv, dgamma_h)` (`8` args <= 8)."""
    score_mode_id, window_size = int(mode_and_win[0]), int(mode_and_win[1])
    b_sz, h_num, seq_t, d_h = q.shape
    work_dt = q.dtype
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    go_c = grad_out.to(work_dt).contiguous()
    den_c = row_aux[0].float().contiguous()
    dgw_c = row_aux[1].float().contiguous()
    gam_c = gamma_h.float().reshape(-1).contiguous()
    has_doc = doc_ids.numel() > 0
    doc_c = doc_ids.contiguous() if has_doc else q_c

    dq, dk, dv = torch.empty_like(q_c), torch.empty_like(k_c), torch.empty_like(v_c)
    block_d = max(ATG_REAL_MIN_BLOCK, triton.next_power_of_2(d_h))
    bm, bn, nw, ns = _select_atg_tiles(seq_t, block_d, is_bwd=True)
    max_grid_m = triton.cdiv(seq_t, ATG_REAL_MIN_BLOCK)
    dgam_part = torch.zeros((b_sz * h_num, max_grid_m), device=q.device, dtype=torch.float32)

    used_bm, _ = _launch_atg_with_fallback(
        _atg_real_born_bwd_q_kernel,
        lambda m_t, _n_t: (triton.cdiv(seq_t, m_t), b_sz, h_num),
        (q_c, k_c, v_c, doc_c, go_c, den_c, dgw_c, gam_c, dq, dgam_part),
        {
            "h_num": h_num, "seq_t": seq_t, "d_h": d_h, "grid_m": max_grid_m,
            "SCORE_MODE": score_mode_id, "WINDOW_SIZE": window_size, "HAS_DOC_IDS": has_doc,
            "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d,
        },
        nw,
        ns,
    )
    used_gm = triton.cdiv(seq_t, used_bm)
    dgamma_h = dgam_part[:, :used_gm].view(b_sz, h_num, used_gm).sum(dim=(0, 2))

    _launch_atg_with_fallback(
        _atg_real_born_bwd_kv_kernel,
        lambda _m_t, n_t: (triton.cdiv(seq_t, n_t), b_sz, h_num),
        (q_c, k_c, v_c, doc_c, go_c, den_c, dgw_c, gam_c, dk, dv),
        {
            "h_num": h_num, "seq_t": seq_t, "d_h": d_h,
            "SCORE_MODE": score_mode_id, "WINDOW_SIZE": window_size, "HAS_DOC_IDS": has_doc,
            "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d,
        },
        nw,
        ns,
    )
    return dq, dk, dv, dgamma_h


@_atg_real_born_bwd_op.register_fake
def _atg_real_born_bwd_fake(
    grad_out: Tensor, q: Tensor, k: Tensor, v: Tensor, row_aux: Tensor, doc_ids: Tensor, gamma_h: Tensor, mode_and_win: list[int]
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _ = (grad_out, row_aux, doc_ids, mode_and_win)
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v), torch.empty_like(gamma_h, dtype=torch.float32)


def _atg_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]) -> None:
    q, k, v, doc_ids, hparams, score_mode_id, window_size, eps = inputs
    out, denom = output
    work_dt = out.dtype
    ctx.save_for_backward(q.to(work_dt), k.to(work_dt), v.to(work_dt), out, denom, doc_ids, hparams)
    ctx.score_mode_id = int(score_mode_id)
    ctx.window_size = int(window_size)
    ctx.eps = float(eps)
    ctx.in_dtypes = (q.dtype, k.dtype, v.dtype, hparams.dtype)


def _atg_backward(ctx: Any, grad_out: Tensor, _grad_denom: Tensor) -> tuple[Any, ...]:
    q_c, k_c, v_c, out, denom, doc_ids, hparams = ctx.saved_tensors
    q_dt, k_dt, v_dt, hp_dt = ctx.in_dtypes
    b_sz, h_num, seq_t, _ = q_c.shape

    dot_gw = (grad_out.float() * out.float()).sum(dim=-1)
    row_aux = torch.stack((denom, dot_gw.reshape(b_sz * h_num, seq_t)), dim=0)
    dq, dk, dv, dgam = _atg_real_born_bwd_op(
        grad_out, q_c, k_c, v_c, row_aux, doc_ids, hparams[1], [int(ctx.score_mode_id), int(ctx.window_size)]
    )
    grad_hp: Tensor | None = None
    if ctx.needs_input_grad[4]:
        den_3d = denom.view(b_sz, h_num, seq_t)
        active = (den_3d > ctx.eps).to(torch.float32)
        dvac = (-(dot_gw / den_3d) * active).sum(dim=(0, 2))
        grad_hp = torch.stack((dvac, dgam), dim=0).to(hp_dt)
    return dq.to(q_dt), dk.to(k_dt), dv.to(v_dt), None, grad_hp, None, None, None


_atg_real_born_fwd_op.register_autograd(_atg_backward, setup_context=_atg_setup_context)


@torch.library.custom_op("qdlblocks::atg_real_born_unnorm_fwd", mutates_args=())
def _atg_real_born_unnorm_fwd_op(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    doc_ids: Tensor,
    hparams: Tensor,
    vac_vec: Tensor,
    mode_and_win: list[int],
    eps_rms: float,
) -> tuple[Tensor, Tensor]:
    """Zero-`Z_t` fused Triton forward (`RMSNorm(sum_n w_h v_n + eps_h vac_vec)`) returning `(out, inv_rms)` (`8` args <= 8)."""
    score_mode_id, window_size = int(mode_and_win[0]), int(mode_and_win[1])
    b_sz, h_num, seq_t, d_h = q.shape
    work_dt = torch.bfloat16 if (q.dtype == torch.bfloat16 or torch.is_autocast_enabled()) else q.dtype
    q_c, k_c, v_c = q.to(work_dt).contiguous(), k.to(work_dt).contiguous(), v.to(work_dt).contiguous()
    hp_c = hparams.float().contiguous()
    vv_c = vac_vec.float().reshape(h_num, d_h).contiguous()
    has_doc = doc_ids.numel() > 0
    doc_c = doc_ids.contiguous() if has_doc else q_c
    out = torch.empty_like(q_c)
    inv_rms = torch.empty((b_sz * h_num, seq_t), device=q.device, dtype=torch.float32)
    block_d = max(ATG_REAL_MIN_BLOCK, triton.next_power_of_2(d_h))
    bm, bn, nw, ns = _select_atg_tiles(seq_t, block_d, is_bwd=False)
    _launch_atg_with_fallback(
        _atg_real_born_unnorm_fwd_kernel,
        lambda m_t, _n_t: (triton.cdiv(seq_t, m_t), b_sz, h_num),
        (q_c, k_c, v_c, doc_c, hp_c, vv_c, out, inv_rms),
        {
            "h_num": h_num, "seq_t": seq_t, "d_h": d_h, "eps_rms": float(eps_rms),
            "SCORE_MODE": score_mode_id, "WINDOW_SIZE": window_size, "HAS_DOC_IDS": has_doc,
            "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d,
        },
        nw,
        ns,
    )
    return out, inv_rms


@_atg_real_born_unnorm_fwd_op.register_fake
def _atg_real_born_unnorm_fwd_fake(
    q: Tensor, k: Tensor, v: Tensor, doc_ids: Tensor, hparams: Tensor, vac_vec: Tensor, mode_and_win: list[int], eps_rms: float
) -> tuple[Tensor, Tensor]:
    _ = (k, v, doc_ids, hparams, vac_vec, mode_and_win, eps_rms)
    b_sz, h_num, seq_t, _ = q.shape
    work_dt = torch.bfloat16 if (q.dtype == torch.bfloat16 or torch.is_autocast_enabled()) else q.dtype
    return torch.empty_like(q, dtype=work_dt), torch.empty((b_sz * h_num, seq_t), device=q.device, dtype=torch.float32)


@torch.library.custom_op("qdlblocks::atg_real_born_unnorm_bwd", mutates_args=())
def _atg_real_born_unnorm_bwd_op(
    grad_out: Tensor, q: Tensor, k: Tensor, v: Tensor, doc_ids: Tensor, gamma_h: Tensor, mode_and_win: list[int]
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Zero-`Z_t`/zero-`dZ` Triton backward returning `(dq, dk, dv, dgamma_h)` (`7` args <= 8)."""
    score_mode_id, window_size = int(mode_and_win[0]), int(mode_and_win[1])
    b_sz, h_num, seq_t, d_h = q.shape
    work_dt = q.dtype
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    go_c = grad_out.to(work_dt).contiguous()
    gam_c = gamma_h.float().reshape(-1).contiguous()
    has_doc = doc_ids.numel() > 0
    doc_c = doc_ids.contiguous() if has_doc else q_c
    dq, dk, dv = torch.empty_like(q_c), torch.empty_like(k_c), torch.empty_like(v_c)
    block_d = max(ATG_REAL_MIN_BLOCK, triton.next_power_of_2(d_h))
    bm, bn, nw, ns = _select_atg_tiles(seq_t, block_d, is_bwd=True)
    max_grid_m = triton.cdiv(seq_t, ATG_REAL_MIN_BLOCK)
    dgam_part = torch.zeros((b_sz * h_num, max_grid_m), device=q.device, dtype=torch.float32)

    used_bm, _ = _launch_atg_with_fallback(
        _atg_real_born_unnorm_bwd_q_kernel,
        lambda m_t, _n_t: (triton.cdiv(seq_t, m_t), b_sz, h_num),
        (q_c, k_c, v_c, doc_c, go_c, gam_c, dq, dgam_part),
        {
            "h_num": h_num, "seq_t": seq_t, "d_h": d_h, "grid_m": max_grid_m,
            "SCORE_MODE": score_mode_id, "WINDOW_SIZE": window_size, "HAS_DOC_IDS": has_doc,
            "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d,
        },
        nw,
        ns,
    )
    used_gm = triton.cdiv(seq_t, used_bm)
    dgamma_h = dgam_part[:, :used_gm].view(b_sz, h_num, used_gm).sum(dim=(0, 2))
    _launch_atg_with_fallback(
        _atg_real_born_unnorm_bwd_kv_kernel,
        lambda _m_t, n_t: (triton.cdiv(seq_t, n_t), b_sz, h_num),
        (q_c, k_c, v_c, doc_c, go_c, gam_c, dk, dv),
        {
            "h_num": h_num, "seq_t": seq_t, "d_h": d_h,
            "SCORE_MODE": score_mode_id, "WINDOW_SIZE": window_size, "HAS_DOC_IDS": has_doc,
            "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_D": block_d,
        },
        nw,
        ns,
    )
    return dq, dk, dv, dgamma_h


@_atg_real_born_unnorm_bwd_op.register_fake
def _atg_real_born_unnorm_bwd_fake(
    grad_out: Tensor, q: Tensor, k: Tensor, v: Tensor, doc_ids: Tensor, gamma_h: Tensor, mode_and_win: list[int]
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _ = (grad_out, doc_ids, mode_and_win)
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v), torch.empty_like(gamma_h, dtype=torch.float32)


def _atg_unnorm_setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]) -> None:
    q, k, v, doc_ids, hparams, vac_vec, mode_and_win, _eps_rms = inputs
    out, inv_rms = output
    work_dt = out.dtype
    ctx.save_for_backward(q.to(work_dt), k.to(work_dt), v.to(work_dt), out, inv_rms, doc_ids, hparams, vac_vec)
    ctx.score_mode_id = int(mode_and_win[0])
    ctx.window_size = int(mode_and_win[1])
    ctx.in_dtypes = (q.dtype, k.dtype, v.dtype, hparams.dtype, vac_vec.dtype)


def _atg_unnorm_backward(ctx: Any, grad_out: Tensor, _grad_inv_rms: Tensor) -> tuple[Any, ...]:
    q_c, k_c, v_c, out, inv_rms, doc_ids, hparams, vac_vec = ctx.saved_tensors
    q_dt, k_dt, v_dt, hp_dt, vv_dt = ctx.in_dtypes
    b_sz, h_num, seq_t, d_h = q_c.shape
    go_f, o_f = grad_out.float(), out.float()
    dot_go = (go_f * o_f).mean(dim=-1, keepdim=True)
    du_f = (go_f - o_f * dot_go) * inv_rms.view(b_sz, h_num, seq_t, 1)
    dq, dk, dv, dgam = _atg_real_born_unnorm_bwd_op(
        du_f, q_c, k_c, v_c, doc_ids, hparams[1], [int(ctx.score_mode_id), int(ctx.window_size)]
    )
    grad_hp: Tensor | None = None
    if ctx.needs_input_grad[4]:
        dvac = (du_f * vac_vec.float().view(1, h_num, 1, d_h)).sum(dim=(0, 2, 3))
        grad_hp = torch.stack((dvac, dgam), dim=0).to(hp_dt)
    grad_vv: Tensor | None = None
    if ctx.needs_input_grad[5]:
        grad_vv = (du_f * hparams[0].float().view(1, h_num, 1, 1)).sum(dim=(0, 2)).reshape(vac_vec.shape).to(vv_dt)
    return dq.to(q_dt), dk.to(k_dt), dv.to(v_dt), None, grad_hp, grad_vv, None, None


_atg_real_born_unnorm_fwd_op.register_autograd(_atg_unnorm_backward, setup_context=_atg_unnorm_setup_context)


def _eager_real_born_attn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    aux: tuple[Tensor | None, Tensor, Tensor],
    cfg: TritonRealBornConfig,
) -> Tensor:
    """Exact pure-quantum PyTorch reference (`0` forbidden ops, `0` `complex64`)."""
    doc_ids, vac_floor, gamma_h = aux
    _, h_num, seq_t, _ = q.shape
    acc_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    out_dt = (
        torch.bfloat16
        if (q.is_cuda and (q.dtype == torch.bfloat16 or torch.is_autocast_enabled()))
        else q.dtype
    )
    sm_id = resolve_real_score_mode_id(cfg.score_mode)
    win, eps = int(cfg.window_size), float(cfg.eps)
    vac_4d = vac_floor.to(dtype=acc_dt).view(1, h_num, 1, 1)
    gam_4d = gamma_h.to(dtype=acc_dt).view(1, h_num, 1, 1)
    q_chunk = max(1, min(seq_t, int(cfg.query_chunk_size)))
    t_idx = torch.arange(seq_t, device=q.device)
    outs: list[Tensor] = []
    for q0 in range(0, seq_t, q_chunk):
        q1 = min(seq_t, q0 + q_chunk)
        k0 = 0 if win <= 0 else max(0, q0 - win + 1)
        q_c = q[:, :, q0:q1].to(dtype=acc_dt)
        k_t = k[:, :, k0:q1].to(dtype=acc_dt).transpose(-1, -2)
        v_c = v[:, :, k0:q1].to(dtype=acc_dt)
        r = torch.matmul(q_c, k_t)
        if sm_id == ATG_SCORE_MODE_POLY_AA:
            u_aa = 0.5 * r * (1.0 + r)
            s = u_aa * u_aa
        else:
            s = r * r
        s2 = s * s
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
        outs.append(torch.matmul(w, v_c).to(dtype=out_dt))
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)


def triton_real_born_attn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    aux: tuple[Tensor | None, Tensor | None, Tensor | None],
    cfg: TritonRealBornConfig | None = None,
) -> Tensor:
    """Execute zero-graph-break CUDA Triton Real Hilbert Born attention (`5` args <= 8)."""
    c = cfg if cfg is not None else TritonRealBornConfig()
    doc_ids, vac_in, gam_in = aux
    h_num = int(q.size(1))
    hp_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    vac_h = (
        torch.full((h_num,), float(c.eps), device=q.device, dtype=hp_dt)
        if vac_in is None
        else vac_in.to(dtype=hp_dt).reshape(-1).expand(h_num)
    )
    gam_h = (
        torch.zeros((h_num,), device=q.device, dtype=hp_dt)
        if gam_in is None
        else gam_in.to(dtype=hp_dt).reshape(-1).expand(h_num)
    )
    dispatch_active = (not torch.compiler.is_compiling()) and (torch._C._len_torch_dispatch_stack() > 0)
    can_triton = HAS_TRITON and bool(c.use_triton) and q.is_cuda and q.dtype != torch.float64 and (not dispatch_active)
    if not can_triton:
        return _eager_real_born_attn(q, k, v, (doc_ids, vac_h, gam_h), c)
    doc_t = doc_ids.to(dtype=torch.int32) if doc_ids is not None else q.new_empty((0,), dtype=torch.int32)
    hparams = torch.stack((vac_h, gam_h), dim=0)
    out, _ = _atg_real_born_fwd_op(
        q, k, v, doc_t, hparams, resolve_real_score_mode_id(c.score_mode), int(c.window_size), float(c.eps)
    )
    return out


def _eager_real_born_attn_unnorm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    aux: tuple[Tensor | None, Tensor, Tensor, Tensor],
    cfg: TritonRealBornConfig,
) -> Tensor:
    """Exact pure-quantum PyTorch reference for fused zero-`Z_t` `RMSNorm(sum_n w_h v_n + eps_h vac_vec)`."""
    doc_ids, vac_floor, gamma_h, vac_vec = aux
    _, h_num, seq_t, d_h = q.shape
    acc_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    out_dt = (
        torch.bfloat16
        if (q.is_cuda and (q.dtype == torch.bfloat16 or torch.is_autocast_enabled()))
        else q.dtype
    )
    sm_id = resolve_real_score_mode_id(cfg.score_mode)
    win, eps_rms = int(cfg.window_size), float(cfg.eps)
    vac_4d = vac_floor.to(dtype=acc_dt).view(1, h_num, 1, 1)
    gam_4d = gamma_h.to(dtype=acc_dt).view(1, h_num, 1, 1)
    vv_4d = vac_vec.to(dtype=acc_dt).reshape(1, h_num, 1, d_h)
    q_chunk = max(1, min(seq_t, int(cfg.query_chunk_size)))
    t_idx = torch.arange(seq_t, device=q.device)
    outs: list[Tensor] = []
    for q0 in range(0, seq_t, q_chunk):
        q1 = min(seq_t, q0 + q_chunk)
        k0 = 0 if win <= 0 else max(0, q0 - win + 1)
        q_c = q[:, :, q0:q1].to(dtype=acc_dt)
        k_t = k[:, :, k0:q1].to(dtype=acc_dt).transpose(-1, -2)
        v_c = v[:, :, k0:q1].to(dtype=acc_dt)
        r = torch.matmul(q_c, k_t)
        if sm_id == ATG_SCORE_MODE_POLY_AA:
            u_aa = 0.5 * r * (1.0 + r)
            s = u_aa * u_aa
        else:
            s = r * r
        s2 = s * s
        poly_w = s2 + gam_4d * (s2 * s2)
        qp = t_idx[q0:q1].view(1, 1, -1, 1)
        kp = t_idx[k0:q1].view(1, 1, 1, -1)
        valid = kp <= qp
        if win > 0:
            valid = valid & ((qp - kp) < win)
        if doc_ids is not None:
            valid = valid & (doc_ids[:, q0:q1].view(-1, 1, q1 - q0, 1) == doc_ids[:, k0:q1].view(-1, 1, 1, q1 - k0))
        u = torch.where(valid, poly_w, poly_w.new_zeros(()))
        y_c = torch.matmul(u, v_c) + vac_4d * vv_4d
        o_c = y_c * torch.rsqrt((y_c * y_c).mean(dim=-1, keepdim=True) + eps_rms)
        outs.append(o_c.to(dtype=out_dt))
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)


def triton_real_born_attn_unnorm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    aux: tuple[Tensor | None, Tensor | None, Tensor | None, Tensor],
    cfg: TritonRealBornConfig | None = None,
) -> Tensor:
    """Execute zero-`Z_t` fused Triton Real Born attention (`RMSNorm(sum_n w_h v_n + eps_h vac_vec)`)."""
    c = cfg if cfg is not None else TritonRealBornConfig()
    doc_ids, vac_in, gam_in, vac_vec = aux
    h_num = int(q.size(1))
    hp_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    vac_h = (
        torch.full((h_num,), float(c.eps), device=q.device, dtype=hp_dt)
        if vac_in is None
        else vac_in.to(dtype=hp_dt).reshape(-1).expand(h_num)
    )
    gam_h = (
        torch.zeros((h_num,), device=q.device, dtype=hp_dt)
        if gam_in is None
        else gam_in.to(dtype=hp_dt).reshape(-1).expand(h_num)
    )
    dispatch_active = (not torch.compiler.is_compiling()) and (torch._C._len_torch_dispatch_stack() > 0)
    can_triton = HAS_TRITON and bool(c.use_triton) and q.is_cuda and q.dtype != torch.float64 and (not dispatch_active)
    if not can_triton:
        return _eager_real_born_attn_unnorm(q, k, v, (doc_ids, vac_h, gam_h, vac_vec), c)
    doc_t = doc_ids.to(dtype=torch.int32) if doc_ids is not None else q.new_empty((0,), dtype=torch.int32)
    hparams = torch.stack((vac_h, gam_h), dim=0)
    out, _ = _atg_real_born_unnorm_fwd_op(
        q, k, v, doc_t, hparams, vac_vec, [resolve_real_score_mode_id(c.score_mode), int(c.window_size)], float(c.eps)
    )
    return out


__all__ = [
    "ATG_REAL_BORN_EPS",
    "ATG_SCORE_MODE_POLY_AA",
    "ATG_SCORE_MODE_PURE_R2",
    "ATG_VALID_SCORE_MODES",
    "TritonRealBornConfig",
    "_eager_real_born_attn",
    "_eager_real_born_attn_unnorm",
    "resolve_real_score_mode_id",
    "triton_real_born_attn",
    "triton_real_born_attn_unnorm",
]
