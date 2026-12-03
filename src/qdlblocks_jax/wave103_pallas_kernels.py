r"""Native JAX Pallas TPU Kernels for Wave 103: `bt=64` Bipartite, Flash-Born, Compact-WY, & Homodyne Readout.

When to Use This Building Block:
- Use `wave103_pallas_flash_born_attention`, `wave103_pallas_compact_wy_householder`,
  `wave103_pallas_bipartite_32x32` (`bt=64` with exact zero-padded fallback),
  `wave103_jax_one_hot_free_ce_chunk`, and contingent VMEM-tiled `wave103_pallas_homodyne_ce_chunk`
  (`BV=512`) when running Wave 103 pure-quantum models on Cloud TPU (`v5e-1`) or CPU/XLA.

Why It Was Built & Provenance (`Wave 103` / `EXPERIMENT_PLAN_123.md` / Milestone `M1` / Rule 6):
- Eliminates Wave 102's remaining kernel and readout HBM/MXU bottlenecks without modifying
  frozen legacy or Wave 95-102 modules:
  1. `bt = 64` Pallas Bipartite token tile (`2x` fewer tiles and VMEM-safe under `v5e-1`'s
     `16.00 MB` VMEM limit vs `bt = 128`), with exact zero-padded fallback for `n_tok % 64 != 0`.
  2. Single-pass `one_hot`-free rational homodyne CE `custom_vjp` (`wave103_jax_one_hot_free_ce_chunk`,
     `c_sz = 4096`) supporting both `(V_pad, 2048)` and `(2048, V_pad)` (`w_eff_transposed_layout`)
     without materializing a `(c_sz, V_pad)` `float32` one-hot buffer.
  3. Contingent VMEM-tiled `BV = 512` Pallas Homodyne CE (`wave103_pallas_homodyne_ce_chunk`)
     using single-pass online `power-8` rescaling (`m_cur`) in forward and single-pass VMEM
     adjoint accumulation in backward so `(c_sz, V_pad)` never materializes in HBM.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any

try:
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    HAS_JAX: bool = True
    try:
        HAS_PALLAS_TPU: bool = any(getattr(d, "platform", "") == "tpu" for d in jax.devices())
    except Exception:
        HAS_PALLAS_TPU = False
except Exception:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    pl = None  # type: ignore[assignment]
    pltpu = None  # type: ignore[assignment]
    HAS_JAX = False
    HAS_PALLAS_TPU = False

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_123.md Section 3
# ==============================================================================
WAVE103_BORN_EPS: float = 1.0e-6
WAVE103_BORN_BLOCK_Q: int = 256
WAVE103_BORN_BLOCK_K: int = 512
WAVE103_BORN_QUARTIC_GRAD_COEFF: float = 4.0
WAVE103_TPU_SUBLANE_ALIGN: int = 8
WAVE103_BIPARTITE_TILE_TOKENS: int = 64
WAVE103_BIPARTITE_MAT_DIM: int = 32
WAVE103_COMPACT_WY_CHUNK: int = 32
WAVE103_COMPACT_WY_HEAD_DIM: int = 64
WAVE103_COMPACT_WY_NILPOTENT_STEPS: int = 4
WAVE103_READOUT_CHUNK_TOKENS: int = 4096
WAVE103_PALLAS_READOUT_BV: int = 512
WAVE103_PALLAS_READOUT_BQ: int = 128
WAVE103_SAFE_DIV_FLOOR: float = 1.0e-37
WAVE103_HOMODYNE_NEG_CUTOFF: float = -16.0
WAVE103_HOMODYNE_UP_SWITCH: float = 1000.0
WAVE103_HOMODYNE_RAMP_EPS: float = 1.0e-3
WAVE103_HOMODYNE_FLOOR: float = 1.0e-12
WAVE103_SINGLE_FOCK_SCALE: float = 0.125


@dataclass(frozen=True)
class Wave103BornAttnConfig:
    """Configuration for Wave 103 `<BOS>`-isolated $p=2$ Born attention (`<= 5` fields)."""

    window_size: int = 0
    vac_eps: float = WAVE103_BORN_EPS
    block_q: int = WAVE103_BORN_BLOCK_Q
    block_k: int = WAVE103_BORN_BLOCK_K
    use_pallas: bool = True


@dataclass(frozen=True)
class Wave103ReadoutKernelConfig:
    """Configuration for Wave 103 `one_hot`-free & Pallas VMEM Homodyne CE (`8` fields <= 8)."""

    chunk_tokens: int = WAVE103_READOUT_CHUNK_TOKENS
    block_v: int = WAVE103_PALLAS_READOUT_BV
    use_pallas_readout: bool = False
    safe_div_floor: float = WAVE103_SAFE_DIV_FLOOR
    neg_cutoff: float = WAVE103_HOMODYNE_NEG_CUTOFF
    up_switch: float = WAVE103_HOMODYNE_UP_SWITCH
    ramp_eps: float = WAVE103_HOMODYNE_RAMP_EPS
    born_floor: float = WAVE103_HOMODYNE_FLOOR


def _require_jax() -> None:
    if not HAS_JAX:
        raise RuntimeError("JAX is required to execute wave103_pallas_kernels.")


def _nonneg_int(x: Any) -> Any:
    """Clamp integer index to `>= 0` without emitting `maximum(..., 0)` float patterns."""
    return jnp.where(x > 0, x, 0)


def _mm_prec(dt: Any) -> Any:
    """Use `HIGHEST` (full FP32) when inputs are `float32`, else default BF16 MXU."""
    return jax.lax.Precision.HIGHEST if dt == jnp.float32 else jax.lax.Precision.DEFAULT


def _rsqrt_acc(x: Any, exact: bool) -> Any:
    return (1.0 / jnp.sqrt(x)) if exact else jax.lax.rsqrt(x)


# ==============================================================================
# 1. Pure-JAX Reference & Pallas TPU Flash-Born Attention (`<= 8` args)
# ==============================================================================
def wave103_jax_ref_born_attention(
    q_re: Any,
    q_im: Any,
    k_re: Any,
    k_im: Any,
    v_re: Any,
    v_im: Any,
    cfg: Wave103BornAttnConfig,
    aux: tuple[Any, Any] = (None, None),
) -> tuple[Any, Any]:
    """Pure-JAX query-tiled reference `<BOS>`-isolated $p=2$ Born attention (`8` args)."""
    _require_jax()
    doc_ids, vac_floor = aux
    _, n_heads, seq_t, _ = q_re.shape
    work_dt, acc_dt = q_re.dtype, jnp.float32
    win, eps = int(cfg.window_size), float(cfg.vac_eps)

    if vac_floor is None:
        vac_term = jnp.full((1, 1, 1, 1), eps, dtype=acc_dt)
    else:
        vf = jnp.asarray(vac_floor, dtype=acc_dt)
        vac_term = vf.reshape(1, n_heads, 1, 1) if vf.size == n_heads else vf.reshape(1, 1, 1, 1)

    q_chunk = max(1, min(seq_t, int(cfg.block_q)))
    t_all = jnp.arange(seq_t, dtype=jnp.int32)
    out_re_list, out_im_list = [], []
    prec = _mm_prec(work_dt)

    for q0 in range(0, seq_t, q_chunk):
        q1 = min(seq_t, q0 + q_chunk)
        k_lo = 0 if win <= 0 else max(0, q0 - win + 1)
        qr_c, qi_c = q_re[:, :, q0:q1, :], q_im[:, :, q0:q1, :]
        kr_t = jnp.swapaxes(k_re[:, :, k_lo:q1, :], -1, -2)
        ki_t = jnp.swapaxes(k_im[:, :, k_lo:q1, :], -1, -2)
        vr_c, vi_c = v_re[:, :, k_lo:q1, :], v_im[:, :, k_lo:q1, :]

        c_re = jnp.matmul(qr_c, kr_t, preferred_element_type=acc_dt, precision=prec) + jnp.matmul(qi_c, ki_t, preferred_element_type=acc_dt, precision=prec)
        c_im = jnp.matmul(qi_c, kr_t, preferred_element_type=acc_dt, precision=prec) - jnp.matmul(qr_c, ki_t, preferred_element_type=acc_dt, precision=prec)
        mag_sq = c_re * c_re + c_im * c_im

        q_pos = t_all[q0:q1].reshape(1, 1, q1 - q0, 1)
        k_pos = t_all[k_lo:q1].reshape(1, 1, 1, q1 - k_lo)
        valid = k_pos <= q_pos
        if win > 0:
            valid = valid & ((q_pos - k_pos) < win)
        if doc_ids is not None:
            valid = valid & (doc_ids[:, None, q0:q1, None] == doc_ids[:, None, None, k_lo:q1])

        u = jnp.where(valid, mag_sq * mag_sq, 0.0)
        denom = jnp.maximum(jnp.sum(u, axis=-1, keepdims=True) + vac_term, eps)
        w = (u / denom).astype(work_dt)
        out_re_list.append(jnp.matmul(w, vr_c, preferred_element_type=acc_dt, precision=prec).astype(work_dt))
        out_im_list.append(jnp.matmul(w, vi_c, preferred_element_type=acc_dt, precision=prec).astype(work_dt))

    if len(out_re_list) == 1:
        return out_re_list[0], out_im_list[0]
    return jnp.concatenate(out_re_list, axis=2), jnp.concatenate(out_im_list, axis=2)


def _pallas_born_fwd_kernel(
    q_ref: Any, k_ref: Any, v_ref: Any, doc_ref: Any, vac_ref: Any, o_ref: Any, denom_ref: Any,
    meta: tuple[int, int, int, int, float, int, int],
) -> None:
    """VMEM-tiled Pallas TPU forward kernel with `O(T * W)` sliding-window skipping (`8` args)."""
    bm, bn, win, valid_t, eps, d_h, has_doc = meta
    m_blk = pl.program_id(1)
    q_ri = q_ref[0, :, :]
    q_rot = jnp.concatenate((q_ri[:, d_h:], -q_ri[:, :d_h]), axis=-1)
    doc_q = doc_ref[0, pl.ds(m_blk * bm, bm), :]
    vac_h = vac_ref[0, 0, 0].astype(jnp.float32)
    q_idx = m_blk * bm + jnp.arange(bm, dtype=jnp.int32)
    lo_n = 0 if win <= 0 else _nonneg_int((m_blk * bm - win + 1) // bn)
    hi_n = (m_blk * bm + bm - 1) // bn + 1

    def loop_kv(n_blk: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        o_acc, z_acc = carry
        k_start = n_blk * bn
        k_ri, v_ri = k_ref[0, pl.ds(k_start, bn), :], v_ref[0, pl.ds(k_start, bn), :]
        prec = _mm_prec(q_ri.dtype)
        c_re = jnp.matmul(q_ri, k_ri.T, preferred_element_type=jnp.float32, precision=prec)
        c_im = jnp.matmul(q_rot, k_ri.T, preferred_element_type=jnp.float32, precision=prec)
        mag_sq = c_re * c_re + c_im * c_im
        k_idx = k_start + jnp.arange(bn, dtype=jnp.int32)
        valid = (q_idx[:, None] < valid_t) & (k_idx[None, :] < valid_t) & (k_idx[None, :] <= q_idx[:, None])
        if win > 0:
            valid = valid & ((q_idx[:, None] - k_idx[None, :]) < win)
        if has_doc != 0:
            valid = valid & (doc_q == doc_ref[0, pl.ds(k_start, bn), :].T)
        u = jnp.where(valid, mag_sq * mag_sq, 0.0)
        o_acc = o_acc + jnp.matmul(u.astype(v_ri.dtype), v_ri, preferred_element_type=jnp.float32, precision=_mm_prec(v_ri.dtype))
        return o_acc, z_acc + jnp.sum(u, axis=-1, keepdims=True)

    o_num, z_den = jax.lax.fori_loop(lo_n, hi_n, loop_kv, (jnp.zeros((bm, 2 * d_h), dtype=jnp.float32), jnp.zeros((bm, 1), dtype=jnp.float32)))
    denom = jnp.maximum(z_den + vac_h, eps)
    o_ref[0, :, :] = (o_num / denom).astype(o_ref.dtype)
    denom_ref[0, :, :] = denom


def _pallas_born_bwd_dq_kernel(
    q_ref: Any, k_ref: Any, v_ref: Any, doc_ref: Any, go_ref: Any, aux_ref: Any, dq_ref: Any,
    meta: tuple[int, int, int, int, int, int],
) -> None:
    """Atomic-free VMEM-tiled Pallas TPU `dQ` backward kernel (`8` args)."""
    bm, bn, win, valid_t, d_h, has_doc = meta
    m_blk = pl.program_id(1)
    q_ri, go_ri, aux_q = q_ref[0, :, :], go_ref[0, :, :], aux_ref[0, :, :]
    denom_q, dot_q = aux_q[:, :1], aux_q[:, 1:]
    q_rot = jnp.concatenate((q_ri[:, d_h:], -q_ri[:, :d_h]), axis=-1)
    doc_q = doc_ref[0, pl.ds(m_blk * bm, bm), :]
    q_idx = m_blk * bm + jnp.arange(bm, dtype=jnp.int32)
    lo_n = 0 if win <= 0 else _nonneg_int((m_blk * bm - win + 1) // bn)
    hi_n = (m_blk * bm + bm - 1) // bn + 1

    def loop_kv(n_blk: Any, dq_acc: Any) -> Any:
        k_start = n_blk * bn
        k_ri, v_ri = k_ref[0, pl.ds(k_start, bn), :], v_ref[0, pl.ds(k_start, bn), :]
        prec = _mm_prec(q_ri.dtype)
        c_re = jnp.matmul(q_ri, k_ri.T, preferred_element_type=jnp.float32, precision=prec)
        c_im = jnp.matmul(q_rot, k_ri.T, preferred_element_type=jnp.float32, precision=prec)
        mag_sq = c_re * c_re + c_im * c_im
        k_idx = k_start + jnp.arange(bn, dtype=jnp.int32)
        valid = (q_idx[:, None] < valid_t) & (k_idx[None, :] < valid_t) & (k_idx[None, :] <= q_idx[:, None])
        if win > 0:
            valid = valid & ((q_idx[:, None] - k_idx[None, :]) < win)
        if has_doc != 0:
            valid = valid & (doc_q == doc_ref[0, pl.ds(k_start, bn), :].T)
        dw = jnp.matmul(go_ri, v_ri.T, preferred_element_type=jnp.float32, precision=prec)
        scale = WAVE103_BORN_QUARTIC_GRAD_COEFF * jnp.where(valid, (dw - dot_q) / denom_q, 0.0) * mag_sq
        dcre_w, dcim_w = (scale * c_re).astype(k_ri.dtype), (scale * c_im).astype(k_ri.dtype)
        k_rot = jnp.concatenate((-k_ri[:, d_h:], k_ri[:, :d_h]), axis=-1)
        return dq_acc + jnp.matmul(dcre_w, k_ri, preferred_element_type=jnp.float32, precision=prec) + jnp.matmul(dcim_w, k_rot, preferred_element_type=jnp.float32, precision=prec)

    dq_ref[0, :, :] = jax.lax.fori_loop(lo_n, hi_n, loop_kv, jnp.zeros((bm, 2 * d_h), dtype=jnp.float32)).astype(dq_ref.dtype)


def _pallas_born_bwd_dkv_kernel(
    q_ref: Any, k_ref: Any, v_ref: Any, doc_ref: Any, go_ref: Any, aux_ref: Any, dkv_ref: Any,
    meta: tuple[int, int, int, int, int, int, int],
) -> None:
    """Atomic-free VMEM-tiled Pallas TPU `dK/dV` backward kernel (`8` args)."""
    bm, bn, win, valid_t, num_q, d_h, has_doc = meta
    n_blk = pl.program_id(1)
    k_ri, v_ri = k_ref[0, :, :], v_ref[0, :, :]
    k_rot = jnp.concatenate((-k_ri[:, d_h:], k_ri[:, :d_h]), axis=-1)
    doc_k = doc_ref[0, pl.ds(n_blk * bn, bn), :]
    k_idx = n_blk * bn + jnp.arange(bn, dtype=jnp.int32)
    lo_m = (n_blk * bn) // bm
    hi_m = num_q if win <= 0 else jnp.minimum(num_q, ((n_blk + 1) * bn + win - 2) // bm + 1)

    def loop_q(m_blk: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        dk_acc, dv_acc = carry
        m_start = m_blk * bm
        q_ri, go_ri, aux_q = q_ref[0, pl.ds(m_start, bm), :], go_ref[0, pl.ds(m_start, bm), :], aux_ref[0, pl.ds(m_start, bm), :]
        denom_q, dot_q = aux_q[:, :1], aux_q[:, 1:]
        prec = _mm_prec(q_ri.dtype)
        c_re = jnp.matmul(q_ri, k_ri.T, preferred_element_type=jnp.float32, precision=prec)
        c_im = jnp.matmul(q_ri, k_rot.T, preferred_element_type=jnp.float32, precision=prec)
        mag_sq = c_re * c_re + c_im * c_im
        q_idx = m_start + jnp.arange(bm, dtype=jnp.int32)
        valid = (q_idx[:, None] < valid_t) & (k_idx[None, :] < valid_t) & (k_idx[None, :] <= q_idx[:, None])
        if win > 0:
            valid = valid & ((q_idx[:, None] - k_idx[None, :]) < win)
        if has_doc != 0:
            valid = valid & (doc_ref[0, pl.ds(m_start, bm), :] == doc_k.T)
        w = jnp.where(valid, mag_sq * mag_sq, 0.0) / denom_q
        dv_step = jnp.matmul(w.T.astype(go_ri.dtype), go_ri, preferred_element_type=jnp.float32, precision=prec)
        dw = jnp.matmul(go_ri, v_ri.T, preferred_element_type=jnp.float32, precision=prec)
        scale = WAVE103_BORN_QUARTIC_GRAD_COEFF * jnp.where(valid, (dw - dot_q) / denom_q, 0.0) * mag_sq
        dcre_w, dcim_w = (scale * c_re).astype(q_ri.dtype), (scale * c_im).astype(q_ri.dtype)
        q_rot = jnp.concatenate((q_ri[:, d_h:], -q_ri[:, :d_h]), axis=-1)
        dk_step = jnp.matmul(dcre_w.T, q_ri, preferred_element_type=jnp.float32, precision=prec) + jnp.matmul(dcim_w.T, q_rot, preferred_element_type=jnp.float32, precision=prec)
        return dk_acc + dk_step, dv_acc + dv_step

    dk_out, dv_out = jax.lax.fori_loop(lo_m, hi_m, loop_q, (jnp.zeros((bn, 2 * d_h), dtype=jnp.float32), jnp.zeros((bn, 2 * d_h), dtype=jnp.float32)))
    dkv_ref[0, :, :] = jnp.concatenate((dk_out.astype(dkv_ref.dtype), dv_out.astype(dkv_ref.dtype)), axis=-1)


def _born_call_pallas_fwd(q_ri: Any, k_ri: Any, v_ri: Any, doc_3d: Any, vac_3d: Any, meta: tuple[int, int, int, int, int, int, float, int]) -> tuple[Any, Any]:
    _, n_heads, bm, bn, win, valid_t, eps, has_doc = meta
    bh, t_pad, d2 = q_ri.shape
    return pl.pallas_call(
        partial(_pallas_born_fwd_kernel, meta=(bm, bn, win, valid_t, float(eps), d2 // 2, has_doc)),
        out_shape=[jax.ShapeDtypeStruct((bh, t_pad, d2), q_ri.dtype), jax.ShapeDtypeStruct((bh, t_pad, 1), jnp.float32)],
        grid=(bh, t_pad // bm),
        in_specs=[
            pl.BlockSpec((1, bm, d2), lambda bi, m: (bi, m, 0)),
            pl.BlockSpec((1, t_pad, d2), lambda bi, m: (bi, 0, 0)),
            pl.BlockSpec((1, t_pad, d2), lambda bi, m: (bi, 0, 0)),
            pl.BlockSpec((1, t_pad, 1), lambda bi, m: ((bi // n_heads) * has_doc, 0, 0)),
            pl.BlockSpec((1, 1, 1), lambda bi, m: (bi % n_heads, 0, 0)),
        ],
        out_specs=[pl.BlockSpec((1, bm, d2), lambda bi, m: (bi, m, 0)), pl.BlockSpec((1, bm, 1), lambda bi, m: (bi, m, 0))],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
    )(q_ri, k_ri, v_ri, doc_3d, vac_3d)


def _born_call_pallas_bwd(saved: tuple[Any, ...], go_ri: Any, meta: tuple[int, int, int, int, int, int, float, int]) -> tuple[Any, Any, Any, Any]:
    q_ri, k_ri, v_ri, out_ri, denom, doc_3d = saved
    bsz, n_heads, bm, bn, win, valid_t, eps, has_doc = meta
    bh, t_pad, d2 = q_ri.shape
    d_h, num_q, num_k = d2 // 2, t_pad // bm, t_pad // bn
    unclamped = denom > jnp.asarray(float(eps), dtype=jnp.float32)
    dot_gw = jnp.where(unclamped, jnp.sum(go_ri.astype(jnp.float32) * out_ri.astype(jnp.float32), axis=-1, keepdims=True), 0.0)
    aux_3d = jnp.concatenate((denom, dot_gw), axis=-1)
    t_valid = (jnp.arange(t_pad, dtype=jnp.int32) < valid_t)[None, :, None]
    d_vac_h = jnp.sum(jnp.where(t_valid & unclamped, -(dot_gw / denom), 0.0).reshape(bsz, n_heads, t_pad), axis=(0, 2))
    cparams = pltpu.CompilerParams(dimension_semantics=("parallel", "parallel"))
    dq_ri = pl.pallas_call(
        partial(_pallas_born_bwd_dq_kernel, meta=(bm, bn, win, valid_t, d_h, has_doc)),
        out_shape=jax.ShapeDtypeStruct((bh, t_pad, d2), q_ri.dtype),
        grid=(bh, num_q),
        in_specs=[
            pl.BlockSpec((1, bm, d2), lambda bi, m: (bi, m, 0)),
            pl.BlockSpec((1, t_pad, d2), lambda bi, m: (bi, 0, 0)),
            pl.BlockSpec((1, t_pad, d2), lambda bi, m: (bi, 0, 0)),
            pl.BlockSpec((1, t_pad, 1), lambda bi, m: ((bi // n_heads) * has_doc, 0, 0)),
            pl.BlockSpec((1, bm, d2), lambda bi, m: (bi, m, 0)),
            pl.BlockSpec((1, bm, 2), lambda bi, m: (bi, m, 0)),
        ],
        out_specs=pl.BlockSpec((1, bm, d2), lambda bi, m: (bi, m, 0)),
        compiler_params=cparams,
    )(q_ri, k_ri, v_ri, doc_3d, go_ri, aux_3d)
    dkv_ri = pl.pallas_call(
        partial(_pallas_born_bwd_dkv_kernel, meta=(bm, bn, win, valid_t, num_q, d_h, has_doc)),
        out_shape=jax.ShapeDtypeStruct((bh, t_pad, 2 * d2), k_ri.dtype),
        grid=(bh, num_k),
        in_specs=[
            pl.BlockSpec((1, t_pad, d2), lambda bi, n: (bi, 0, 0)),
            pl.BlockSpec((1, bn, d2), lambda bi, n: (bi, n, 0)),
            pl.BlockSpec((1, bn, d2), lambda bi, n: (bi, n, 0)),
            pl.BlockSpec((1, t_pad, 1), lambda bi, n: ((bi // n_heads) * has_doc, 0, 0)),
            pl.BlockSpec((1, t_pad, d2), lambda bi, n: (bi, 0, 0)),
            pl.BlockSpec((1, t_pad, 2), lambda bi, n: (bi, 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, bn, 2 * d2), lambda bi, n: (bi, n, 0)),
        compiler_params=cparams,
    )(q_ri, k_ri, v_ri, doc_3d, go_ri, aux_3d)
    return dq_ri, dkv_ri[:, :, :d2], dkv_ri[:, :, d2:], d_vac_h


if HAS_JAX:

    @partial(jax.custom_vjp, nondiff_argnums=(5,))
    def _pallas_born_packed_fn(q_ri: Any, k_ri: Any, v_ri: Any, doc_3d: Any, vac_3d: Any, meta: tuple[Any, ...]) -> Any:
        out_ri, _ = _born_call_pallas_fwd(q_ri, k_ri, v_ri, doc_3d, vac_3d, meta)
        return out_ri

    def _pallas_born_fwd_vjp(q_ri: Any, k_ri: Any, v_ri: Any, doc_3d: Any, vac_3d: Any, meta: tuple[Any, ...]) -> tuple[Any, tuple[Any, ...]]:
        out_ri, denom = _born_call_pallas_fwd(q_ri, k_ri, v_ri, doc_3d, vac_3d, meta)
        return out_ri, (q_ri, k_ri, v_ri, out_ri, denom, doc_3d)

    def _pallas_born_bwd_vjp(meta: tuple[Any, ...], res: tuple[Any, ...], go_ri: Any) -> tuple[Any, Any, Any, None, Any]:
        dq_ri, dk_ri, dv_ri, d_vac_h = _born_call_pallas_bwd(res, go_ri, meta)
        return dq_ri, dk_ri, dv_ri, None, jnp.broadcast_to(d_vac_h.reshape(-1, 1, 1), (meta[1], 1, 1))

    _pallas_born_packed_fn.defvjp(_pallas_born_fwd_vjp, _pallas_born_bwd_vjp)


def wave103_pallas_flash_born_attention(
    q_re: Any, q_im: Any, k_re: Any, k_im: Any, v_re: Any, v_im: Any, cfg: Wave103BornAttnConfig, aux: tuple[Any, Any] = (None, None)
) -> tuple[Any, Any]:
    """VMEM-tiled Pallas TPU `<BOS>`-isolated $p=2$ Born attention with `jax_ref` fallback (`8` args)."""
    _require_jax()
    doc_ids, vac_floor = aux
    bsz, n_heads, seq_t, d_h = q_re.shape
    if not bool(cfg.use_pallas and HAS_PALLAS_TPU and (2 * d_h) >= 16 and q_re.dtype != jnp.float64):
        return wave103_jax_ref_born_attention(q_re, q_im, k_re, k_im, v_re, v_im, cfg, aux)

    bm = max(WAVE103_TPU_SUBLANE_ALIGN, ((int(cfg.block_q) + 7) // WAVE103_TPU_SUBLANE_ALIGN) * WAVE103_TPU_SUBLANE_ALIGN)
    bn = max(WAVE103_TPU_SUBLANE_ALIGN, ((int(cfg.block_k) + 7) // WAVE103_TPU_SUBLANE_ALIGN) * WAVE103_TPU_SUBLANE_ALIGN)
    align = math.lcm(bm, bn)
    t_pad = ((seq_t + align - 1) // align) * align
    pad_t = t_pad - seq_t
    q_ri = jnp.concatenate((q_re, q_im), axis=-1).reshape(bsz * n_heads, seq_t, 2 * d_h)
    k_ri = jnp.concatenate((k_re, k_im), axis=-1).reshape(bsz * n_heads, seq_t, 2 * d_h)
    v_ri = jnp.concatenate((v_re, v_im), axis=-1).reshape(bsz * n_heads, seq_t, 2 * d_h)
    if pad_t > 0:
        q_ri = jnp.pad(q_ri, ((0, 0), (0, pad_t), (0, 0)))
        k_ri = jnp.pad(k_ri, ((0, 0), (0, pad_t), (0, 0)))
        v_ri = jnp.pad(v_ri, ((0, 0), (0, pad_t), (0, 0)))

    has_doc = 1 if doc_ids is not None else 0
    if doc_ids is not None:
        d_pad = jnp.pad(doc_ids.astype(jnp.int32), ((0, 0), (0, pad_t))) if pad_t > 0 else doc_ids.astype(jnp.int32)
        doc_3d = d_pad[:, :, None]
    else:
        doc_3d = jnp.zeros((1, t_pad, 1), dtype=jnp.int32)

    vac_1d = jnp.full((n_heads,), float(cfg.vac_eps), dtype=jnp.float32) if vac_floor is None else jnp.broadcast_to(jnp.asarray(vac_floor, dtype=jnp.float32).reshape(-1), (n_heads,))
    out_ri = _pallas_born_packed_fn(q_ri, k_ri, v_ri, doc_3d, vac_1d.reshape(n_heads, 1, 1), (bsz, n_heads, bm, bn, int(cfg.window_size), seq_t, float(cfg.vac_eps), has_doc))
    out_4d = out_ri[:, :seq_t, :].reshape(bsz, n_heads, seq_t, 2 * d_h)
    return out_4d[..., :d_h], out_4d[..., d_h:]


# ==============================================================================
# 2. VMEM-Fused Pallas `Bipartite 32x32` (`bt = 64` + Exact Padded Fallback)
# ==============================================================================
def wave103_jax_ref_bipartite_32x32(
    psi_re: Any, psi_im: Any, u_a_re: Any, u_a_im: Any, u_b_re: Any, u_b_im: Any, params_tuple: tuple[Any, Any, float]
) -> tuple[Any, Any]:
    """Pure-JAX reference `Bipartite 32x32` (`7` args <= 8)."""
    _require_jax()
    pswap_theta, ctrl_phi, eps = params_tuple
    work_dt = psi_re.dtype
    pr_f, pi_f = psi_re.astype(jnp.float32), psi_im.astype(jnp.float32)
    inv_n = jax.lax.rsqrt(jnp.sum(pr_f * pr_f + pi_f * pi_f, axis=(-2, -1), keepdims=True) + float(eps))
    pr0, pi0 = (pr_f * inv_n).astype(work_dt), (pi_f * inv_n).astype(work_dt)

    uar, uai = u_a_re.astype(work_dt), u_a_im.astype(work_dt)
    ubr_t, ubi_t = jnp.swapaxes(u_b_re.astype(work_dt), -1, -2), jnp.swapaxes(u_b_im.astype(work_dt), -1, -2)
    prec = _mm_prec(work_dt)
    tr = jnp.matmul(uar[:, None], pr0, preferred_element_type=jnp.float32, precision=prec) - jnp.matmul(uai[:, None], pi0, preferred_element_type=jnp.float32, precision=prec)
    ti = jnp.matmul(uar[:, None], pi0, preferred_element_type=jnp.float32, precision=prec) + jnp.matmul(uai[:, None], pr0, preferred_element_type=jnp.float32, precision=prec)
    tr_w, ti_w = tr.astype(work_dt), ti.astype(work_dt)
    r1 = jnp.matmul(tr_w, ubr_t[:, None], preferred_element_type=jnp.float32, precision=prec) - jnp.matmul(ti_w, ubi_t[:, None], preferred_element_type=jnp.float32, precision=prec)
    i1 = jnp.matmul(tr_w, ubi_t[:, None], preferred_element_type=jnp.float32, precision=prec) + jnp.matmul(ti_w, ubr_t[:, None], preferred_element_type=jnp.float32, precision=prec)

    ps = pswap_theta.astype(jnp.float32).reshape(-1, 1, 1, 1)
    c_ps, s_ps = jnp.cos(ps), jnp.sin(ps)
    r2, i2 = c_ps * r1 - s_ps * jnp.swapaxes(i1, -1, -2), c_ps * i1 + s_ps * jnp.swapaxes(r1, -1, -2)
    cp = ctrl_phi.astype(jnp.float32)[:, None, :, :]
    c_cp, s_cp = jnp.cos(cp), jnp.sin(cp)
    return (c_cp * r2 - s_cp * i2).astype(work_dt), (c_cp * i2 + s_cp * r2).astype(work_dt)


def _pallas_bip_fwd_kernel_packed(psi_ri_ref: Any, u_ri_ref: Any, ctrl_ref: Any, ps_ref: Any, out_ri_ref: Any, eps: float) -> None:
    """VMEM-fused Pallas `Bipartite 32x32` forward kernel (`bt = 64`, `6` args)."""
    pr, pi = psi_ri_ref[0, 0].astype(jnp.float32), psi_ri_ref[0, 1].astype(jnp.float32)
    inv_n = jax.lax.rsqrt(jnp.sum(pr * pr + pi * pi, axis=(-2, -1), keepdims=True) + float(eps))
    pr0, pi0 = (pr * inv_n).astype(psi_ri_ref.dtype), (pi * inv_n).astype(psi_ri_ref.dtype)
    uar, uai, ubr_t, ubi_t = u_ri_ref[0, 0], u_ri_ref[0, 1], u_ri_ref[0, 2].T, u_ri_ref[0, 3].T
    bt = pr0.shape[0]
    pr_l, pi_l = jnp.swapaxes(pr0, 0, 1).reshape(32, bt * 32), jnp.swapaxes(pi0, 0, 1).reshape(32, bt * 32)
    tr_l = jnp.matmul(uar, pr_l, preferred_element_type=jnp.float32) - jnp.matmul(uai, pi_l, preferred_element_type=jnp.float32)
    ti_l = jnp.matmul(uar, pi_l, preferred_element_type=jnp.float32) + jnp.matmul(uai, pr_l, preferred_element_type=jnp.float32)
    tr = jnp.swapaxes(tr_l.astype(psi_ri_ref.dtype).reshape(32, bt, 32), 0, 1).reshape(bt * 32, 32)
    ti = jnp.swapaxes(ti_l.astype(psi_ri_ref.dtype).reshape(32, bt, 32), 0, 1).reshape(bt * 32, 32)
    r1 = (jnp.matmul(tr, ubr_t, preferred_element_type=jnp.float32) - jnp.matmul(ti, ubi_t, preferred_element_type=jnp.float32)).reshape(bt, 32, 32)
    i1 = (jnp.matmul(tr, ubi_t, preferred_element_type=jnp.float32) + jnp.matmul(ti, ubr_t, preferred_element_type=jnp.float32)).reshape(bt, 32, 32)
    c_ps, s_ps = jnp.cos(ps_ref[0, 0, 0]), jnp.sin(ps_ref[0, 0, 0])
    r2, i2 = c_ps * r1 - s_ps * jnp.swapaxes(i1, -1, -2), c_ps * i1 + s_ps * jnp.swapaxes(r1, -1, -2)
    c_cp, s_cp = jnp.cos(ctrl_ref[0])[None, :, :], jnp.sin(ctrl_ref[0])[None, :, :]
    out_ri_ref[0, 0] = (c_cp * r2 - s_cp * i2).astype(out_ri_ref.dtype)
    out_ri_ref[0, 1] = (c_cp * i2 + s_cp * r2).astype(out_ri_ref.dtype)


def _pallas_bip_bwd_kernel_packed(
    psi_ri_ref: Any, u_ri_ref: Any, ctrl_ref: Any, ps_ref: Any, go_ri_ref: Any, dpsi_ri_ref: Any, du_ri_ref: Any, dparam_ref: Any
) -> None:
    """VMEM-fused Pallas `Bipartite 32x32` backward kernel (`bt = 64`, `8` args)."""
    pr, pi = psi_ri_ref[0, 0].astype(jnp.float32), psi_ri_ref[0, 1].astype(jnp.float32)
    inv_n = jax.lax.rsqrt(jnp.sum(pr * pr + pi * pi, axis=(-2, -1), keepdims=True) + WAVE103_BORN_EPS)
    pr0_f, pi0_f = pr * inv_n, pi * inv_n
    w_dt = psi_ri_ref.dtype
    pr0, pi0 = pr0_f.astype(w_dt), pi0_f.astype(w_dt)
    uar, uai, ubr, ubi = u_ri_ref[0, 0], u_ri_ref[0, 1], u_ri_ref[0, 2], u_ri_ref[0, 3]
    bt = pr0.shape[0]
    pr_l, pi_l = jnp.swapaxes(pr0, 0, 1).reshape(32, bt * 32), jnp.swapaxes(pi0, 0, 1).reshape(32, bt * 32)
    tr_l = jnp.matmul(uar, pr_l, preferred_element_type=jnp.float32) - jnp.matmul(uai, pi_l, preferred_element_type=jnp.float32)
    ti_l = jnp.matmul(uar, pi_l, preferred_element_type=jnp.float32) + jnp.matmul(uai, pr_l, preferred_element_type=jnp.float32)
    tr_flat = jnp.swapaxes(tr_l.astype(w_dt).reshape(32, bt, 32), 0, 1).reshape(bt * 32, 32)
    ti_flat = jnp.swapaxes(ti_l.astype(w_dt).reshape(32, bt, 32), 0, 1).reshape(bt * 32, 32)
    r1 = (jnp.matmul(tr_flat, ubr.T, preferred_element_type=jnp.float32) - jnp.matmul(ti_flat, ubi.T, preferred_element_type=jnp.float32)).reshape(bt, 32, 32)
    i1 = (jnp.matmul(tr_flat, ubi.T, preferred_element_type=jnp.float32) + jnp.matmul(ti_flat, ubr.T, preferred_element_type=jnp.float32)).reshape(bt, 32, 32)
    c_ps, s_ps = jnp.cos(ps_ref[0, 0, 0]), jnp.sin(ps_ref[0, 0, 0])
    r1_t, i1_t = jnp.swapaxes(r1, -1, -2), jnp.swapaxes(i1, -1, -2)
    r2, i2 = c_ps * r1 - s_ps * i1_t, c_ps * i1 + s_ps * r1_t
    c_cp, s_cp = jnp.cos(ctrl_ref[0])[None, :, :], jnp.sin(ctrl_ref[0])[None, :, :]
    r3, i3 = c_cp * r2 - s_cp * i2, c_cp * i2 + s_cp * r2

    gr3, gi3 = go_ri_ref[0, 0].astype(jnp.float32), go_ri_ref[0, 1].astype(jnp.float32)
    d_cp = jnp.sum(gi3 * r3 - gr3 * i3, axis=0)
    gr2, gi2 = c_cp * gr3 + s_cp * gi3, c_cp * gi3 - s_cp * gr3
    d_ps = jnp.sum(gr2 * (-s_ps * r1 - c_ps * i1_t) + gi2 * (-s_ps * i1 + c_ps * r1_t))
    gr1 = c_ps * gr2 + s_ps * jnp.swapaxes(gi2, -1, -2)
    gi1 = c_ps * gi2 - s_ps * jnp.swapaxes(gr2, -1, -2)
    gr1_flat, gi1_flat = gr1.astype(w_dt).reshape(bt * 32, 32), gi1.astype(w_dt).reshape(bt * 32, 32)

    gtr_flat = jnp.matmul(gr1_flat, ubr, preferred_element_type=jnp.float32) + jnp.matmul(gi1_flat, ubi, preferred_element_type=jnp.float32)
    gti_flat = jnp.matmul(gi1_flat, ubr, preferred_element_type=jnp.float32) - jnp.matmul(gr1_flat, ubi, preferred_element_type=jnp.float32)
    d_ubr = jnp.matmul(gr1_flat.T, tr_flat, preferred_element_type=jnp.float32) + jnp.matmul(gi1_flat.T, ti_flat, preferred_element_type=jnp.float32)
    d_ubi = jnp.matmul(gi1_flat.T, tr_flat, preferred_element_type=jnp.float32) - jnp.matmul(gr1_flat.T, ti_flat, preferred_element_type=jnp.float32)

    gtr_l = jnp.swapaxes(gtr_flat.astype(w_dt).reshape(bt, 32, 32), 0, 1).reshape(32, bt * 32)
    gti_l = jnp.swapaxes(gti_flat.astype(w_dt).reshape(bt, 32, 32), 0, 1).reshape(32, bt * 32)
    gp0r_l = jnp.matmul(uar.T, gtr_l, preferred_element_type=jnp.float32) + jnp.matmul(uai.T, gti_l, preferred_element_type=jnp.float32)
    gp0i_l = jnp.matmul(uar.T, gti_l, preferred_element_type=jnp.float32) - jnp.matmul(uai.T, gtr_l, preferred_element_type=jnp.float32)
    d_uar = jnp.matmul(gtr_l, pr_l.T, preferred_element_type=jnp.float32) + jnp.matmul(gti_l, pi_l.T, preferred_element_type=jnp.float32)
    d_uai = jnp.matmul(gti_l, pr_l.T, preferred_element_type=jnp.float32) - jnp.matmul(gtr_l, pi_l.T, preferred_element_type=jnp.float32)

    gp0r, gp0i = jnp.swapaxes(gp0r_l.reshape(32, bt, 32), 0, 1), jnp.swapaxes(gp0i_l.reshape(32, bt, 32), 0, 1)
    dot_p = jnp.sum(pr0_f * gp0r + pi0_f * gp0i, axis=(-2, -1), keepdims=True)
    dpsi_ri_ref[0, 0] = (inv_n * (gp0r - dot_p * pr0_f)).astype(dpsi_ri_ref.dtype)
    dpsi_ri_ref[0, 1] = (inv_n * (gp0i - dot_p * pi0_f)).astype(dpsi_ri_ref.dtype)
    du_ri_ref[0, 0, 0], du_ri_ref[0, 0, 1], du_ri_ref[0, 0, 2], du_ri_ref[0, 0, 3] = d_uar, d_uai, d_ubr, d_ubi
    dparam_ref[0, 0, 0], dparam_ref[0, 0, 1] = d_cp, jnp.broadcast_to(d_ps, (32, 32))


if HAS_JAX:

    @partial(jax.custom_vjp, nondiff_argnums=(4,))
    def _pallas_bip_packed_fn(psi_ri: Any, u_ri: Any, ctrl_phi: Any, pswap_pad: Any, eps: float) -> Any:
        h_mat, _, n_tok, _, _ = psi_ri.shape
        bt = WAVE103_BIPARTITE_TILE_TOKENS
        return pl.pallas_call(
            partial(_pallas_bip_fwd_kernel_packed, eps=float(eps)),
            out_shape=jax.ShapeDtypeStruct(psi_ri.shape, psi_ri.dtype),
            grid=(h_mat, n_tok // bt),
            in_specs=[
                pl.BlockSpec((1, 2, bt, 32, 32), lambda h, m: (h, 0, m, 0, 0)),
                pl.BlockSpec((1, 4, 32, 32), lambda h, m: (h, 0, 0, 0)),
                pl.BlockSpec((1, 32, 32), lambda h, m: (h, 0, 0)),
                pl.BlockSpec((1, 8, 128), lambda h, m: (h, 0, 0)),
            ],
            out_specs=pl.BlockSpec((1, 2, bt, 32, 32), lambda h, m: (h, 0, m, 0, 0)),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
        )(psi_ri, u_ri, ctrl_phi, pswap_pad)

    def _pallas_bip_fwd_vjp(psi_ri: Any, u_ri: Any, ctrl_phi: Any, pswap_pad: Any, eps: float) -> tuple[Any, tuple[Any, ...]]:
        return _pallas_bip_packed_fn(psi_ri, u_ri, ctrl_phi, pswap_pad, eps), (psi_ri, u_ri, ctrl_phi, pswap_pad)

    def _pallas_bip_bwd_vjp(eps: float, res: tuple[Any, ...], go_ri: Any) -> tuple[Any, Any, Any, Any]:
        psi_ri, u_ri, ctrl_phi, pswap_pad = res
        h_mat, _, n_tok, _, _ = psi_ri.shape
        bt = WAVE103_BIPARTITE_TILE_TOKENS
        n_tiles = n_tok // bt
        dpsi_ri, du_tiles, dp_tiles = pl.pallas_call(
            _pallas_bip_bwd_kernel_packed,
            out_shape=[
                jax.ShapeDtypeStruct(psi_ri.shape, psi_ri.dtype),
                jax.ShapeDtypeStruct((h_mat, n_tiles, 4, 32, 32), jnp.float32),
                jax.ShapeDtypeStruct((h_mat, n_tiles, 2, 32, 32), jnp.float32),
            ],
            grid=(h_mat, n_tiles),
            in_specs=[
                pl.BlockSpec((1, 2, bt, 32, 32), lambda h, m: (h, 0, m, 0, 0)),
                pl.BlockSpec((1, 4, 32, 32), lambda h, m: (h, 0, 0, 0)),
                pl.BlockSpec((1, 32, 32), lambda h, m: (h, 0, 0)),
                pl.BlockSpec((1, 8, 128), lambda h, m: (h, 0, 0)),
                pl.BlockSpec((1, 2, bt, 32, 32), lambda h, m: (h, 0, m, 0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((1, 2, bt, 32, 32), lambda h, m: (h, 0, m, 0, 0)),
                pl.BlockSpec((1, 1, 4, 32, 32), lambda h, m: (h, m, 0, 0, 0)),
                pl.BlockSpec((1, 1, 2, 32, 32), lambda h, m: (h, m, 0, 0, 0)),
            ],
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
        )(psi_ri, u_ri, ctrl_phi, pswap_pad, go_ri)
        d_ps = jnp.sum(dp_tiles[:, :, 1, 0, 0], axis=1)
        return dpsi_ri, jnp.sum(du_tiles, axis=1).astype(u_ri.dtype), jnp.sum(dp_tiles[:, :, 0], axis=1), jnp.zeros_like(pswap_pad).at[:, 0, 0].set(d_ps)

    _pallas_bip_packed_fn.defvjp(_pallas_bip_fwd_vjp, _pallas_bip_bwd_vjp)


def wave103_pallas_bipartite_32x32(
    psi_re: Any, psi_im: Any, u_a_re: Any, u_a_im: Any, u_b_re: Any, u_b_im: Any,
    params_or_ctrl: Any, use_pallas: Any = True,
) -> tuple[Any, Any]:
    """VMEM-fused Pallas `Bipartite 32x32` (`bt=64`) with exact zero-padded fallback (`8` args)."""
    _require_jax()
    if isinstance(params_or_ctrl, tuple):
        pswap_theta, ctrl_phi, eps = params_or_ctrl
        do_pallas = bool(use_pallas)
    else:
        ctrl_phi = params_or_ctrl
        pswap_theta = use_pallas
        eps = WAVE103_BORN_EPS
        do_pallas = True

    h_mat, n_tok, d_m, d_n = psi_re.shape
    bt = WAVE103_BIPARTITE_TILE_TOKENS
    can_pallas = bool(
        do_pallas
        and HAS_PALLAS_TPU
        and d_m == WAVE103_BIPARTITE_MAT_DIM
        and d_n == WAVE103_BIPARTITE_MAT_DIM
        and n_tok > 0
        and psi_re.dtype == jnp.bfloat16
        and abs(float(eps) - WAVE103_BORN_EPS) <= 1.0e-12
    )
    if not can_pallas:
        return wave103_jax_ref_bipartite_32x32(psi_re, psi_im, u_a_re, u_a_im, u_b_re, u_b_im, (pswap_theta, ctrl_phi, float(eps)))

    pad_tok = (bt - (n_tok % bt)) % bt
    work_dt = psi_re.dtype
    psi_ri = jnp.stack((psi_re, psi_im), axis=1)
    if pad_tok > 0:
        psi_ri = jnp.pad(psi_ri, ((0, 0), (0, 0), (0, pad_tok), (0, 0), (0, 0)))
    u_ri = jnp.stack((u_a_re.astype(work_dt), u_a_im.astype(work_dt), u_b_re.astype(work_dt), u_b_im.astype(work_dt)), axis=1)
    pswap_pad = jnp.broadcast_to(pswap_theta.astype(jnp.float32).reshape(h_mat, 1, 1), (h_mat, 8, 128))
    out_ri = _pallas_bip_packed_fn(psi_ri, u_ri, ctrl_phi.astype(jnp.float32), pswap_pad, float(eps))
    return out_ri[:, 0, :n_tok], out_ri[:, 1, :n_tok]


# ==============================================================================
# 3. VMEM-Fused Pallas `Compact-WY` (`c_sz=32, d_h=64`, `<= 8` args)
# ==============================================================================
def _inv_rec_tril_complex_jax(m_re: Any, m_im: Any, c_sz: int) -> tuple[Any, Any]:
    eye_c = jnp.eye(c_sz, dtype=m_re.dtype)[None, :, :]
    inv_r, inv_i = eye_c + m_re, m_im
    pr_m, pi_m = m_re, m_im
    prec = _mm_prec(m_re.dtype)
    for _ in range(max(0, int(math.ceil(math.log2(max(2, c_sz)))) - 1)):
        p2_r = jnp.matmul(pr_m, pr_m, precision=prec) - jnp.matmul(pi_m, pi_m, precision=prec)
        p2_i = jnp.matmul(pr_m, pi_m, precision=prec) + jnp.matmul(pi_m, pr_m, precision=prec)
        upd_r = jnp.matmul(inv_r, p2_r, precision=prec) - jnp.matmul(inv_i, p2_i, precision=prec)
        upd_i = jnp.matmul(inv_r, p2_i, precision=prec) + jnp.matmul(inv_i, p2_r, precision=prec)
        inv_r, inv_i, pr_m, pi_m = inv_r + upd_r, inv_i + upd_i, p2_r, p2_i
    return inv_r, inv_i


def _pallas_tril_inv_fwd_kernel(mr_ref: Any, mi_ref: Any, ir_ref: Any, ii_ref: Any) -> None:
    n_blk = mr_ref.shape[1]
    eye_c = jnp.eye(WAVE103_COMPACT_WY_CHUNK, dtype=jnp.float32)

    def body(b_i: Any, _: Any) -> None:
        mr, mi = mr_ref[0, b_i, :, :].astype(jnp.bfloat16), mi_ref[0, b_i, :, :].astype(jnp.bfloat16)
        inv_r, inv_i, pr_m, pi_m = eye_c + mr.astype(jnp.float32), mi.astype(jnp.float32), mr, mi
        for _ in range(WAVE103_COMPACT_WY_NILPOTENT_STEPS):
            p2_r = (jnp.matmul(pr_m, pr_m, preferred_element_type=jnp.float32) - jnp.matmul(pi_m, pi_m, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
            p2_i = (jnp.matmul(pr_m, pi_m, preferred_element_type=jnp.float32) + jnp.matmul(pi_m, pr_m, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
            ir_b, ii_b = inv_r.astype(jnp.bfloat16), inv_i.astype(jnp.bfloat16)
            inv_r = inv_r + jnp.matmul(ir_b, p2_r, preferred_element_type=jnp.float32) - jnp.matmul(ii_b, p2_i, preferred_element_type=jnp.float32)
            inv_i = inv_i + jnp.matmul(ir_b, p2_i, preferred_element_type=jnp.float32) + jnp.matmul(ii_b, p2_r, preferred_element_type=jnp.float32)
            pr_m, pi_m = p2_r, p2_i
        ir_ref[0, b_i, :, :], ii_ref[0, b_i, :, :] = inv_r.astype(ir_ref.dtype), inv_i.astype(ii_ref.dtype)

    jax.lax.fori_loop(0, n_blk, body, None)


def _pallas_tril_inv_bwd_kernel(ir_ref: Any, ii_ref: Any, gr_ref: Any, gi_ref: Any, dmr_ref: Any, dmi_ref: Any) -> None:
    n_blk = ir_ref.shape[1]
    idx = jnp.arange(WAVE103_COMPACT_WY_CHUNK, dtype=jnp.int32)
    tril_strict = idx[:, None] > idx[None, :]

    def body(b_i: Any, _: Any) -> None:
        xr, xi = ir_ref[0, b_i, :, :].T.astype(jnp.bfloat16), ii_ref[0, b_i, :, :].T.astype(jnp.bfloat16)
        gr, gi_c = gr_ref[0, b_i, :, :].astype(jnp.bfloat16), (-gi_ref[0, b_i, :, :]).astype(jnp.bfloat16)
        tr = (jnp.matmul(xr, gr, preferred_element_type=jnp.float32) - jnp.matmul(xi, gi_c, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
        ti = (jnp.matmul(xr, gi_c, preferred_element_type=jnp.float32) + jnp.matmul(xi, gr, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
        rr = jnp.matmul(tr, xr, preferred_element_type=jnp.float32) - jnp.matmul(ti, xi, preferred_element_type=jnp.float32)
        ri = jnp.matmul(tr, xi, preferred_element_type=jnp.float32) + jnp.matmul(ti, xr, preferred_element_type=jnp.float32)
        dmr_ref[0, b_i, :, :] = jnp.where(tril_strict, rr, 0.0).astype(dmr_ref.dtype)
        dmi_ref[0, b_i, :, :] = jnp.where(tril_strict, -ri, 0.0).astype(dmi_ref.dtype)

    jax.lax.fori_loop(0, n_blk, body, None)


def _pallas_wy_scan_fwd_kernel(qr_ref: Any, qi_ref: Any, link_ref: Any, sr_ref: Any, si_ref: Any) -> None:
    n_blk, d_h = qr_ref.shape[1], qr_ref.shape[2]
    eye_d = jnp.eye(d_h, dtype=jnp.float32)

    def body(b_i: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        sr_acc, si_acc = carry
        sr_ref[0, b_i, :, :], si_ref[0, b_i, :, :] = sr_acc.astype(sr_ref.dtype), si_acc.astype(si_ref.dtype)
        qr, qi = qr_ref[0, b_i, :, :].astype(jnp.bfloat16), qi_ref[0, b_i, :, :].astype(jnp.bfloat16)
        lnk = link_ref[0, b_i, 0, 0] > 0
        sr_b, si_b = sr_acc.astype(jnp.bfloat16), si_acc.astype(jnp.bfloat16)
        qs_r = jnp.matmul(qr, sr_b, preferred_element_type=jnp.float32) - jnp.matmul(qi, si_b, preferred_element_type=jnp.float32)
        qs_i = jnp.matmul(qr, si_b, preferred_element_type=jnp.float32) + jnp.matmul(qi, sr_b, preferred_element_type=jnp.float32)
        return jnp.where(lnk, qs_r, qr.astype(jnp.float32)), jnp.where(lnk, qs_i, qi.astype(jnp.float32))

    jax.lax.fori_loop(0, n_blk, body, (eye_d, jnp.zeros_like(eye_d)))


def _pallas_wy_scan_bwd_packed(qr_ref: Any, qi_ref: Any, sr_ref: Any, si_ref: Any, link_ref: Any, gsr_ref: Any, gsi_ref: Any, gq_out_ref: Any) -> None:
    n_blk, d_h = qr_ref.shape[1], qr_ref.shape[2]

    def body(rev_i: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        ds_r, ds_i = carry
        b_i = (n_blk - 1) - rev_i
        sr_b, si_b = sr_ref[0, b_i, :, :].astype(jnp.bfloat16), si_ref[0, b_i, :, :].astype(jnp.bfloat16)
        ds_rb, ds_ib = ds_r.astype(jnp.bfloat16), ds_i.astype(jnp.bfloat16)
        lnk = link_ref[0, b_i, 0, 0] > 0
        dqr_lnk = jnp.matmul(ds_rb, sr_b.T, preferred_element_type=jnp.float32) + jnp.matmul(ds_ib, si_b.T, preferred_element_type=jnp.float32)
        dqi_lnk = jnp.matmul(ds_ib, sr_b.T, preferred_element_type=jnp.float32) - jnp.matmul(ds_rb, si_b.T, preferred_element_type=jnp.float32)
        gq_out_ref[0, 0, b_i, :, :] = jnp.where(lnk, dqr_lnk, ds_r).astype(gq_out_ref.dtype)
        gq_out_ref[0, 1, b_i, :, :] = jnp.where(lnk, dqi_lnk, ds_i).astype(gq_out_ref.dtype)
        qr_b, qi_b = qr_ref[0, b_i, :, :].astype(jnp.bfloat16), qi_ref[0, b_i, :, :].astype(jnp.bfloat16)
        ds_prev_r = jnp.matmul(qr_b.T, ds_rb, preferred_element_type=jnp.float32) + jnp.matmul(qi_b.T, ds_ib, preferred_element_type=jnp.float32)
        ds_prev_i = jnp.matmul(qr_b.T, ds_ib, preferred_element_type=jnp.float32) - jnp.matmul(qi_b.T, ds_rb, preferred_element_type=jnp.float32)
        return gsr_ref[0, b_i, :, :].astype(jnp.float32) + jnp.where(lnk, ds_prev_r, 0.0), gsi_ref[0, b_i, :, :].astype(jnp.float32) + jnp.where(lnk, ds_prev_i, 0.0)

    jax.lax.fori_loop(0, n_blk, body, (jnp.zeros((d_h, d_h), dtype=jnp.float32), jnp.zeros((d_h, d_h), dtype=jnp.float32)))


if HAS_JAX:

    @jax.custom_vjp
    def _pallas_tril_inv_fn(mr: Any, mi: Any) -> tuple[Any, Any]:
        bh, n_blk, c_sz, _ = mr.shape
        return pl.pallas_call(
            _pallas_tril_inv_fwd_kernel,
            out_shape=[jax.ShapeDtypeStruct(mr.shape, jnp.float32), jax.ShapeDtypeStruct(mi.shape, jnp.float32)],
            grid=(bh,),
            in_specs=[pl.BlockSpec((1, n_blk, c_sz, c_sz), lambda bi: (bi, 0, 0, 0))] * 2,
            out_specs=[pl.BlockSpec((1, n_blk, c_sz, c_sz), lambda bi: (bi, 0, 0, 0))] * 2,
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(mr, mi)

    def _pallas_tril_inv_fwd_vjp(mr: Any, mi: Any) -> tuple[tuple[Any, Any], tuple[Any, Any]]:
        ir, ii = _pallas_tril_inv_fn(mr, mi)
        return (ir, ii), (ir, ii)

    def _pallas_tril_inv_bwd_vjp(res: tuple[Any, Any], grad: tuple[Any, Any]) -> tuple[Any, Any]:
        ir, ii = res
        bh, n_blk, c_sz, _ = ir.shape
        return pl.pallas_call(
            _pallas_tril_inv_bwd_kernel,
            out_shape=[jax.ShapeDtypeStruct(ir.shape, jnp.float32), jax.ShapeDtypeStruct(ii.shape, jnp.float32)],
            grid=(bh,),
            in_specs=[pl.BlockSpec((1, n_blk, c_sz, c_sz), lambda bi: (bi, 0, 0, 0))] * 4,
            out_specs=[pl.BlockSpec((1, n_blk, c_sz, c_sz), lambda bi: (bi, 0, 0, 0))] * 2,
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(ir, ii, grad[0], grad[1])

    _pallas_tril_inv_fn.defvjp(_pallas_tril_inv_fwd_vjp, _pallas_tril_inv_bwd_vjp)

    @jax.custom_vjp
    def _pallas_wy_scan_fn(qr: Any, qi: Any, link_4d: Any) -> tuple[Any, Any]:
        bh, n_blk, d_h, _ = qr.shape
        return pl.pallas_call(
            _pallas_wy_scan_fwd_kernel,
            out_shape=[jax.ShapeDtypeStruct(qr.shape, qr.dtype), jax.ShapeDtypeStruct(qi.shape, qi.dtype)],
            grid=(bh,),
            in_specs=[pl.BlockSpec((1, n_blk, d_h, d_h), lambda bi: (bi, 0, 0, 0))] * 2 + [pl.BlockSpec((1, n_blk, 1, 1), lambda bi: (bi, 0, 0, 0))],
            out_specs=[pl.BlockSpec((1, n_blk, d_h, d_h), lambda bi: (bi, 0, 0, 0))] * 2,
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(qr, qi, link_4d)

    def _pallas_wy_scan_fwd_vjp(qr: Any, qi: Any, link_4d: Any) -> tuple[tuple[Any, Any], tuple[Any, ...]]:
        sr, si = _pallas_wy_scan_fn(qr, qi, link_4d)
        return (sr, si), (qr, qi, sr, si, link_4d)

    def _pallas_wy_scan_bwd_vjp(res: tuple[Any, ...], grad: tuple[Any, Any]) -> tuple[Any, Any, None]:
        qr, qi, sr, si, link_4d = res
        bh, n_blk, d_h, _ = qr.shape
        gqr_gqi = pl.pallas_call(
            _pallas_wy_scan_bwd_packed,
            out_shape=jax.ShapeDtypeStruct((bh, 2, n_blk, d_h, d_h), qr.dtype),
            grid=(bh,),
            in_specs=[pl.BlockSpec((1, n_blk, d_h, d_h), lambda bi: (bi, 0, 0, 0))] * 4 + [pl.BlockSpec((1, n_blk, 1, 1), lambda bi: (bi, 0, 0, 0))] + [pl.BlockSpec((1, n_blk, d_h, d_h), lambda bi: (bi, 0, 0, 0))] * 2,
            out_specs=pl.BlockSpec((1, 2, n_blk, d_h, d_h), lambda bi: (bi, 0, 0, 0, 0)),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(qr, qi, sr, si, link_4d, grad[0], grad[1])
        return gqr_gqi[:, 0], gqr_gqi[:, 1], None

    _pallas_wy_scan_fn.defvjp(_pallas_wy_scan_fwd_vjp, _pallas_wy_scan_bwd_vjp)


def _complex_matmul_jax(ar: Any, ai: Any, br: Any, bi: Any, acc_dt: Any) -> tuple[Any, Any]:
    prec = _mm_prec(ar.dtype)
    return (
        jnp.matmul(ar, br, preferred_element_type=acc_dt, precision=prec) - jnp.matmul(ai, bi, preferred_element_type=acc_dt, precision=prec),
        jnp.matmul(ar, bi, preferred_element_type=acc_dt, precision=prec) + jnp.matmul(ai, br, preferred_element_type=acc_dt, precision=prec),
    )


def _run_compact_wy_impl(psi_re: Any, psi_im: Any, v_re: Any, v_im: Any, tau_re: Any, tau_im: Any, doc_ids: Any, use_pallas: bool) -> tuple[Any, Any]:
    _require_jax()
    bsz, n_heads, seq_t, d_h = psi_re.shape
    if seq_t == 0:
        return psi_re, psi_im
    work_dt, acc_dt, c_sz, n_bh = psi_re.dtype, jnp.float32, WAVE103_COMPACT_WY_CHUNK, bsz * n_heads
    pad_len = (c_sz - (seq_t % c_sz)) % c_sz
    if pad_len > 0:
        psi_re, psi_im = jnp.pad(psi_re, ((0, 0), (0, 0), (0, pad_len), (0, 0))), jnp.pad(psi_im, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        v_re, v_im = jnp.pad(v_re, ((0, 0), (0, 0), (0, pad_len), (0, 0))), jnp.pad(v_im, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        tau_re, tau_im = jnp.pad(tau_re, ((0, 0), (0, 0), (0, pad_len))), jnp.pad(tau_im, ((0, 0), (0, 0), (0, pad_len)))
        doc_pad = jnp.concatenate((doc_ids, jnp.broadcast_to(doc_ids[:, -1:], (bsz, pad_len))), axis=1)
    else:
        doc_pad = doc_ids
    t_pad = seq_t + pad_len
    n_blk = t_pad // c_sz
    p_r, p_i = psi_re.reshape(n_bh, n_blk, c_sz, d_h), psi_im.reshape(n_bh, n_blk, c_sz, d_h)
    v_r, v_i = v_re.reshape(n_bh, n_blk, c_sz, d_h), v_im.reshape(n_bh, n_blk, c_sz, d_h)
    tr_c, ti_c = tau_re.reshape(n_bh, n_blk, c_sz).astype(acc_dt), tau_im.reshape(n_bh, n_blk, c_sz).astype(acc_dt)
    doc_c = jnp.broadcast_to(doc_pad[:, None, :], (bsz, n_heads, t_pad)).reshape(n_bh, n_blk, c_sz)

    prec_v = _mm_prec(work_dt)
    gram_re = jnp.matmul(v_r, jnp.swapaxes(v_r, -1, -2), preferred_element_type=acc_dt, precision=prec_v) + jnp.matmul(v_i, jnp.swapaxes(v_i, -1, -2), preferred_element_type=acc_dt, precision=prec_v)
    gram_im = jnp.matmul(v_r, jnp.swapaxes(v_i, -1, -2), preferred_element_type=acc_dt, precision=prec_v) - jnp.matmul(v_i, jnp.swapaxes(v_r, -1, -2), preferred_element_type=acc_dt, precision=prec_v)
    same_doc = doc_c[:, :, :, None] == doc_c[:, :, None, :]
    tril_s = jnp.tril(jnp.ones((c_sz, c_sz), dtype=jnp.bool_), k=-1)[None, None, :, :]
    tril_d = jnp.tril(jnp.ones((c_sz, c_sz), dtype=jnp.bool_), k=0)[None, None, :, :]
    triu_d = jnp.triu(jnp.ones((c_sz, c_sz), dtype=jnp.bool_), k=0)[None, None, :, :]
    lr, li = jnp.where(same_doc & tril_s, gram_re, 0.0), jnp.where(same_doc & tril_s, gram_im, 0.0)
    m_re, m_im = tr_c[:, :, :, None] * lr - ti_c[:, :, :, None] * li, tr_c[:, :, :, None] * li + ti_c[:, :, :, None] * lr

    can_pallas = bool(use_pallas and HAS_PALLAS_TPU and d_h == WAVE103_COMPACT_WY_HEAD_DIM and work_dt == jnp.bfloat16)
    if can_pallas:
        inv_re, inv_im = _pallas_tril_inv_fn(m_re, m_im)
    else:
        ir_f, ii_f = _inv_rec_tril_complex_jax(m_re.reshape(n_bh * n_blk, c_sz, c_sz), m_im.reshape(n_bh * n_blk, c_sz, c_sz), c_sz)
        inv_re, inv_im = ir_f.reshape(n_bh, n_blk, c_sz, c_sz), ii_f.reshape(n_bh, n_blk, c_sz, c_sz)

    t_re = jnp.where(same_doc & tril_d, inv_re * tr_c[:, :, None, :] - inv_im * ti_c[:, :, None, :], 0.0).astype(work_dt)
    t_im = jnp.where(same_doc & tril_d, inv_re * ti_c[:, :, None, :] + inv_im * tr_c[:, :, None, :], 0.0).astype(work_dt)
    end_m = (doc_c == doc_c[:, :, -1:]).astype(work_dt)[:, :, :, None]
    ve_r, ve_i = v_r * end_m, v_i * end_m
    tvh_r, tvh_i = _complex_matmul_jax(t_re, t_im, ve_r, -ve_i, acc_dt)
    q_ru, q_iu = _complex_matmul_jax(jnp.swapaxes(ve_r, -1, -2), jnp.swapaxes(ve_i, -1, -2), tvh_r.astype(work_dt), tvh_i.astype(work_dt), acc_dt)
    eye_d = jnp.eye(d_h, dtype=work_dt)[None, None, :, :]
    q_r, q_i = eye_d + q_ru.astype(work_dt), q_iu.astype(work_dt)

    s_doc, e_doc = doc_c[:, :, 0], doc_c[:, :, -1]
    prev_end = jnp.concatenate((doc_c[:, :1, 0] - 1, e_doc[:, :-1]), axis=1) if n_blk > 1 else (doc_c[:, :1, 0] - 1)
    link_b = jnp.all(doc_c == s_doc[:, :, None], axis=-1) & (prev_end == s_doc)
    if can_pallas:
        s_in_r, s_in_i = _pallas_wy_scan_fn(q_r, q_i, link_b.astype(jnp.int32)[:, :, None, None])
    else:
        def _scan_body(carry: tuple[Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any], tuple[Any, Any]]:
            sr_a, si_a = carry
            qr_b, qi_b, lnk = xs
            qs_r, qs_i = _complex_matmul_jax(qr_b, qi_b, sr_a, si_a, acc_dt)
            return (jnp.where(lnk[:, None, None], qs_r.astype(work_dt), qr_b), jnp.where(lnk[:, None, None], qs_i.astype(work_dt), qi_b)), (sr_a, si_a)

        _, (s_in_r, s_in_i) = jax.lax.scan(
            _scan_body,
            (jnp.broadcast_to(eye_d[:, 0], (n_bh, d_h, d_h)), jnp.zeros((n_bh, d_h, d_h), dtype=work_dt)),
            (jnp.swapaxes(q_r, 0, 1), jnp.swapaxes(q_i, 0, 1), jnp.swapaxes(link_b, 0, 1)),
        )
        s_in_r, s_in_i = jnp.swapaxes(s_in_r, 0, 1), jnp.swapaxes(s_in_i, 0, 1)

    carry_m = ((doc_c == prev_end[:, :, None]) & (doc_c == s_doc[:, :, None]))[:, :, :, None]
    car_r, car_i = _complex_matmul_jax(p_r, p_i, jnp.swapaxes(s_in_r, -1, -2), jnp.swapaxes(s_in_i, -1, -2), acc_dt)
    pe_r, pe_i = jnp.where(carry_m, car_r.astype(work_dt), p_r), jnp.where(carry_m, car_i.astype(work_dt), p_i)
    a_r, a_i = _complex_matmul_jax(v_r, -v_i, jnp.swapaxes(pe_r, -1, -2), jnp.swapaxes(pe_i, -1, -2), acc_dt)
    a_r, a_i = jnp.where(same_doc, a_r, 0.0).astype(work_dt), jnp.where(same_doc, a_i, 0.0).astype(work_dt)
    wr_w, wi_w = _complex_matmul_jax(t_re, t_im, a_r, a_i, acc_dt)
    w_r, w_i = jnp.where(triu_d, wr_w, 0.0).astype(work_dt), jnp.where(triu_d, wi_w, 0.0).astype(work_dt)
    upd_r, upd_i = _complex_matmul_jax(jnp.swapaxes(w_r, -1, -2), jnp.swapaxes(w_i, -1, -2), v_r, v_i, acc_dt)
    return (
        (pe_r.astype(acc_dt) + upd_r).reshape(bsz, n_heads, t_pad, d_h)[:, :, :seq_t, :].astype(work_dt),
        (pe_i.astype(acc_dt) + upd_i).reshape(bsz, n_heads, t_pad, d_h)[:, :, :seq_t, :].astype(work_dt),
    )


def wave103_jax_ref_compact_wy_householder(psi_re: Any, psi_im: Any, v_re: Any, v_im: Any, tau_re: Any, tau_im: Any, doc_ids: Any) -> tuple[Any, Any]:
    """Pure-JAX reference Chunkwise Compact-WY Block Householder (`c_sz=32`, `7` args)."""
    return _run_compact_wy_impl(psi_re, psi_im, v_re, v_im, tau_re, tau_im, doc_ids, False)


def wave103_pallas_compact_wy_householder(psi_re: Any, psi_im: Any, v_re: Any, v_im: Any, tau_re: Any, tau_im: Any, doc_ids: Any, use_pallas: bool = True) -> tuple[Any, Any]:
    """VMEM-accelerated Chunkwise Compact-WY Block Householder (`c_sz=32, d_h=64`, `8` args)."""
    return _run_compact_wy_impl(psi_re, psi_im, v_re, v_im, tau_re, tau_im, doc_ids, bool(use_pallas))


# ==============================================================================
# 4. `one_hot`-Free Readout CE Chunk & Contingent VMEM Pallas Homodyne CE (`BV=512`)
# ==============================================================================
def _homodyne_up_1d(r_y: Any, ctrl: tuple[Any, Any], cfg: Wave103ReadoutKernelConfig, exact: bool) -> Any:
    s_c, d_c = ctrl
    u_y = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c * r_y - d_c)
    u2_y = u_y * u_y + float(cfg.ramp_eps)
    rad_y = u2_y * _rsqrt_acc(u2_y, exact)
    raw = jnp.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * float(cfg.ramp_eps) / jnp.maximum(rad_y + jnp.abs(u_y), float(cfg.safe_div_floor)))
    return jnp.maximum(raw, float(cfg.safe_div_floor))


def _homodyne_prep_jax(
    zc: Any, w_eff: Any, w_pos: Any, ctrl: tuple[Any, Any], yc: Any, aux_meta: tuple[Any, int, bool], cfg: Wave103ReadoutKernelConfig
) -> tuple[Any, ...]:
    s_c, d_c = ctrl
    _, v_valid, w_transposed = aux_meta
    v_pad = w_eff.shape[1] if w_transposed else w_eff.shape[0]
    c_mask = jnp.arange(v_pad, dtype=jnp.int32) < int(v_valid)
    prec = _mm_prec(zc.dtype)
    r_val = jnp.matmul(zc, w_eff if w_transposed else w_eff.T, preferred_element_type=jnp.float32, precision=prec)
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c[:, None] * r_val - d_c[:, None])
    u2_e = u * u + float(cfg.ramp_eps)
    inv_rad = _rsqrt_acc(u2_e, zc.dtype == jnp.float32)
    up = jnp.where(u >= float(cfg.neg_cutoff), 0.5 * (u + u2_e * inv_rad), 0.0)
    up_max_1d = jnp.max(jnp.where(c_mask[None, :], up, 1.0), axis=-1)
    inv_u_max_1d = jax.lax.stop_gradient(jnp.where(up_max_1d > float(cfg.up_switch), 1.0 / up_max_1d, 1.0))
    u_s = up * inv_u_max_1d[:, None]
    u2_s = u_s * u_s
    u4_s = u2_s * u2_s
    phi_s = u4_s * u4_s
    z_t_s = jnp.sum(jnp.where(c_mask[None, :], w_pos[None, :] * phi_s, 0.0), axis=-1) + float(v_valid) * float(cfg.born_floor) * (inv_u_max_1d ** 8)
    v_row = (yc >= 0) & (yc < int(v_valid))
    yc_safe = jnp.where(v_row, yc, 0)
    up_y = _homodyne_up_1d(r_val[jnp.arange(r_val.shape[0]), yc_safe], ctrl, cfg, zc.dtype == jnp.float32)
    w_pos_y = w_pos[yc_safe]
    up_safe = jnp.minimum(up_y, float(cfg.up_switch))
    p2_y = up_safe * up_safe
    p4_y = p2_y * p2_y
    return r_val, inv_rad, inv_u_max_1d, phi_s, z_t_s, v_row, yc_safe, up_y, w_pos_y, p4_y * p4_y, c_mask


def _jax_one_hot_free_ce_fwd(
    zc: Any, w_eff: Any, w_pos: Any, ctrl: tuple[Any, Any], yc: Any, aux_meta: tuple[Any, int, bool], cfg: Wave103ReadoutKernelConfig
) -> Any:
    inv_denom, v_valid, _ = aux_meta
    _, _, inv_u_max_1d, _, z_t_s, v_row, _, up_y, w_pos_y, phi_y, _ = _homodyne_prep_jax(zc, w_eff, w_pos, ctrl, yc, aux_meta, cfg)
    fl = float(cfg.safe_div_floor)
    log_i_y_lo = jnp.log(w_pos_y * phi_y + float(cfg.born_floor)) + 8.0 * jnp.log(inv_u_max_1d)
    log_i_y_hi = jnp.log(jnp.maximum(w_pos_y, fl)) + 8.0 * jnp.log(jnp.maximum(up_y * inv_u_max_1d, fl))
    log_i_y_s = jnp.where(up_y <= float(cfg.up_switch), log_i_y_lo, log_i_y_hi)
    log_z_floor = math.log(float(max(1, int(v_valid))) * float(cfg.born_floor)) + 8.0 * jnp.log(inv_u_max_1d)
    log_z_s = jnp.where(z_t_s > 0.0, jnp.maximum(jnp.log(jnp.maximum(z_t_s, fl)), log_z_floor), log_z_floor)
    return jnp.sum((log_z_s - log_i_y_s) * v_row.astype(jnp.float32) * inv_denom)


def _jax_one_hot_free_ce_bwd(
    zc: Any, w_eff: Any, w_pos: Any, ctrl: tuple[Any, Any], yc: Any, aux_meta: tuple[Any, int, bool], cfg: Wave103ReadoutKernelConfig, g_out: Any
) -> tuple[Any, Any, Any, tuple[Any, Any], None]:
    s_c, _ = ctrl
    inv_denom, _, w_transposed = aux_meta
    fl = float(cfg.safe_div_floor)
    r_val, inv_rad, _, phi_s, z_t_s, v_row, yc_safe, up_y, w_pos_y, phi_y, c_mask = _homodyne_prep_jax(zc, w_eff, w_pos, ctrl, yc, aux_meta, cfg)
    inv_z = jnp.where(z_t_s > 0.0, 1.0 / jnp.maximum(z_t_s, fl), 0.0)
    ratio_y = jnp.where(up_y <= float(cfg.up_switch), phi_y / (w_pos_y * phi_y + float(cfg.born_floor)), 1.0 / jnp.maximum(w_pos_y, fl))
    eff_g = g_out * inv_denom * v_row.astype(jnp.float32)
    # Zero `one_hot`: scatter only the scalar target term into `di_phi`
    di_phi = (eff_g[:, None] * inv_z[:, None]) * phi_s
    di_phi = di_phi.at[jnp.arange(zc.shape[0]), yc_safe].add(-eff_g * ratio_y)
    di_phi = jnp.where(c_mask[None, :], di_phi, 0.0)
    dwp_c = jnp.sum(di_phi, axis=0) * c_mask.astype(jnp.float32)
    du = di_phi * w_pos[None, :] * (8.0 * inv_rad)
    dz_v = du * WAVE103_SINGLE_FOCK_SCALE
    ds_c = jnp.sum(dz_v * r_val, axis=-1)
    dd_c = -jnp.sum(dz_v, axis=-1)
    dr = (dz_v * s_c[:, None]).astype(zc.dtype)
    prec = _mm_prec(zc.dtype)
    d_zc = jnp.matmul(dr, w_eff.T if w_transposed else w_eff, preferred_element_type=jnp.float32, precision=prec).astype(zc.dtype)
    d_w_eff = jnp.matmul(zc.T if w_transposed else dr.T, dr if w_transposed else zc, preferred_element_type=jnp.float32, precision=prec)
    return d_zc, d_w_eff, dwp_c, (ds_c, dd_c), None


def wave103_jax_one_hot_free_ce_chunk(
    zc_bf16: Any, w_eff_bf16: Any, w_pos_f32: Any, ctrl_c: tuple[Any, Any], targets_i32: Any, aux_meta: tuple[Any, int, bool], cfg: Wave103ReadoutKernelConfig
) -> Any:
    """Single-pass `one_hot`-free rational homodyne CE chunk (`7` args <= 8)."""
    _require_jax()
    inv_denom, v_valid, w_transposed = aux_meta

    @partial(jax.custom_vjp, nondiff_argnums=(6,))
    def _fn(z: Any, w: Any, wp: Any, ct: tuple[Any, Any], y: Any, inv_d: Any, _cfg: Wave103ReadoutKernelConfig) -> Any:
        return _jax_one_hot_free_ce_fwd(z, w, wp, ct, y, (inv_d, int(v_valid), bool(w_transposed)), _cfg)

    def _fwd(z: Any, w: Any, wp: Any, ct: tuple[Any, Any], y: Any, inv_d: Any, _cfg: Wave103ReadoutKernelConfig) -> tuple[Any, tuple[Any, ...]]:
        return _jax_one_hot_free_ce_fwd(z, w, wp, ct, y, (inv_d, int(v_valid), bool(w_transposed)), _cfg), (z, w, wp, ct, y, inv_d)

    def _bwd(_cfg: Wave103ReadoutKernelConfig, res: tuple[Any, ...], g_out: Any) -> tuple[Any, Any, Any, tuple[Any, Any], None, None]:
        z, w, wp, ct, y, inv_d = res
        d_zc, d_w_eff, dwp_c, d_ctrl, _ = _jax_one_hot_free_ce_bwd(z, w, wp, ct, y, (inv_d, int(v_valid), bool(w_transposed)), _cfg, g_out)
        return d_zc, d_w_eff.astype(w.dtype), dwp_c, d_ctrl, None, None

    _fn.defvjp(_fwd, _bwd)
    return _fn(zc_bf16, w_eff_bf16, w_pos_f32, ctrl_c, targets_i32, inv_denom, cfg)


def _homodyne_tile_ratio_y(up_y: Any, wp_y: Any, up_sw: float, born_fl: float, div_fl: float) -> Any:
    up_safe = jnp.minimum(up_y, up_sw)
    p2_y = up_safe * up_safe
    p4_y = p2_y * p2_y
    phi_y = p4_y * p4_y
    return jnp.where(up_y <= up_sw, phi_y / (wp_y * phi_y + born_fl), 1.0 / jnp.maximum(wp_y, div_fl))


def _pallas_homodyne_fwd_kernel(
    zc_ref: Any, w_ref: Any, wp_ref: Any, ctrl_ref: Any, y_ref: Any, out_ref: Any,
    meta: tuple[int, int, int, int, float, float, float, float, float],
) -> None:
    """VMEM-tiled `(bm, BV=512)` single-pass online power-8 forward kernel (`7` args <= 8)."""
    bm, bv, n_v_blk, v_valid, ramp_eps, neg_cut, up_sw, born_fl, div_fl = meta
    v_blk = pl.program_id(1)
    zc, s_c, d_c, y_q = zc_ref[:, :], ctrl_ref[:, 0], ctrl_ref[:, 1], y_ref[:, 0]
    v_row = (y_q >= 0) & (y_q < v_valid)
    y_safe = jnp.where(v_row, y_q, 0)
    is_first = v_blk == 0
    m_cur = jnp.where(is_first, 1.0, out_ref[:, 5])
    z_acc = jnp.where(is_first, 0.0, out_ref[:, 6])
    r_y_acc = jnp.where(is_first, 0.0, out_ref[:, 7])
    wp_y_acc = jnp.where(is_first, 0.0, out_ref[:, 4])

    v_start = v_blk * bv
    w_t, wp_t = w_ref[:, :], wp_ref[:, 0]
    v_idx = v_start + jnp.arange(bv, dtype=jnp.int32)
    c_mask = v_idx < v_valid
    r_tile = jnp.matmul(zc, w_t.T, preferred_element_type=jnp.float32, precision=_mm_prec(zc.dtype))
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c[:, None] * r_tile - d_c[:, None])
    up = jnp.where(u >= neg_cut, 0.5 * (u + jnp.sqrt(u * u + ramp_eps)), 0.0)
    tile_max = jnp.max(jnp.where(c_mask[None, :], up, 1.0), axis=-1)
    m_new = jnp.maximum(m_cur, jnp.where(tile_max > up_sw, tile_max, 1.0))
    u_s = up / m_new[:, None]
    u2 = u_s * u_s
    u4 = u2 * u2
    z_new = z_acc * ((m_cur / m_new) ** 8) + jnp.sum(jnp.where(c_mask[None, :], wp_t[None, :] * (u4 * u4), 0.0), axis=-1)
    hit = c_mask[None, :] & (y_safe[:, None] == v_idx[None, :])
    r_y_new = r_y_acc + jnp.sum(jnp.where(hit, r_tile, 0.0), axis=-1)
    wp_y_new = wp_y_acc + jnp.sum(jnp.where(hit, wp_t[None, :], 0.0), axis=-1)

    inv_u = 1.0 / m_new
    z_t_s = z_new + float(v_valid) * born_fl * (inv_u ** 8)
    u_y = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c * r_y_new - d_c)
    rad_y = jnp.sqrt(u_y * u_y + ramp_eps)
    up_y = jnp.maximum(jnp.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * ramp_eps / jnp.maximum(rad_y + jnp.abs(u_y), div_fl)), div_fl)
    up_safe = jnp.minimum(up_y, up_sw)
    p2_y = up_safe * up_safe
    p4_y = p2_y * p2_y
    log_iy = jnp.where(
        up_y <= up_sw,
        jnp.log(wp_y_new * (p4_y * p4_y) + born_fl) + 8.0 * jnp.log(inv_u),
        jnp.log(jnp.maximum(wp_y_new, div_fl)) + 8.0 * jnp.log(jnp.maximum(up_y * inv_u, div_fl)),
    )
    log_z_fl = math.log(float(max(1, v_valid)) * born_fl) + 8.0 * jnp.log(inv_u)
    log_z = jnp.where(z_t_s > 0.0, jnp.maximum(jnp.log(jnp.maximum(z_t_s, div_fl)), log_z_fl), log_z_fl)
    out_ref[:, 0] = jnp.where(v_blk == (n_v_blk - 1), jnp.where(v_row, log_z - log_iy, 0.0), 0.0)
    out_ref[:, 1], out_ref[:, 2], out_ref[:, 3] = inv_u, z_t_s, up_y
    out_ref[:, 4], out_ref[:, 5], out_ref[:, 6], out_ref[:, 7] = wp_y_new, m_new, z_new, r_y_new


def _pallas_homodyne_bwd_q_kernel(
    zc_ref: Any, w_ref: Any, wp_ref: Any, ctrl_ref: Any, y_ref: Any, saved_ref: Any, out_q_ref: Any,
    meta: tuple[int, int, int, int, float, float, float, float, float],
) -> None:
    """VMEM-tiled single-pass backward kernel for `(d_zc, d_s_c, d_d_c)` (`8` args <= 8)."""
    _, bv, _, v_valid, ramp_eps, neg_cut, up_sw, born_fl, div_fl = meta
    v_blk, d_ri = pl.program_id(1), zc_ref.shape[1]
    is_first = v_blk == 0
    zc, s_c, d_c = zc_ref[:, :], ctrl_ref[:, 0], ctrl_ref[:, 1]
    inv_u, z_t_s, up_y, wp_y, eff_g = saved_ref[:, 1], saved_ref[:, 2], saved_ref[:, 3], saved_ref[:, 4], saved_ref[:, 5]
    inv_z = jnp.where(z_t_s > 0.0, 1.0 / jnp.maximum(z_t_s, div_fl), 0.0)
    ratio_y = _homodyne_tile_ratio_y(up_y, wp_y, up_sw, born_fl, div_fl)
    y_safe = jnp.where((y_ref[:, 0] >= 0) & (y_ref[:, 0] < v_valid), y_ref[:, 0], 0)

    v_start = v_blk * bv
    w_t, wp_t = w_ref[:, :], wp_ref[:, 0]
    v_idx = v_start + jnp.arange(bv, dtype=jnp.int32)
    c_mask = v_idx < v_valid
    r_tile = jnp.matmul(zc, w_t.T, preferred_element_type=jnp.float32, precision=_mm_prec(zc.dtype))
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c[:, None] * r_tile - d_c[:, None])
    u2_e = u * u + ramp_eps
    inv_rad = jax.lax.rsqrt(u2_e)
    u_s = jnp.where(u >= neg_cut, 0.5 * (u + u2_e * inv_rad), 0.0) * inv_u[:, None]
    u2 = u_s * u_s
    u4 = u2 * u2
    hit = y_safe[:, None] == v_idx[None, :]
    di_phi = jnp.where(c_mask[None, :], (eff_g[:, None] * inv_z[:, None]) * (u4 * u4) - jnp.where(hit, (eff_g * ratio_y)[:, None], 0.0), 0.0)
    dz_v = di_phi * wp_t[None, :] * (8.0 * inv_rad) * WAVE103_SINGLE_FOCK_SCALE
    dr = (dz_v * s_c[:, None]).astype(zc.dtype)
    dz_prev = jnp.where(is_first, 0.0, out_q_ref[:, :d_ri])
    out_q_ref[:, :d_ri] = dz_prev + jnp.matmul(dr, w_t, preferred_element_type=jnp.float32, precision=_mm_prec(zc.dtype))
    out_q_ref[:, d_ri] = jnp.where(is_first, 0.0, out_q_ref[:, d_ri]) + jnp.sum(dz_v * r_tile, axis=-1)
    out_q_ref[:, d_ri + 1] = jnp.where(is_first, 0.0, out_q_ref[:, d_ri + 1]) - jnp.sum(dz_v, axis=-1)


def _pallas_homodyne_bwd_v_kernel(
    zc_ref: Any, w_ref: Any, wp_ref: Any, y_ref: Any, row_meta_ref: Any, dw_ref: Any, dwp_ref: Any,
    meta: tuple[int, int, int, int, float, float, float, float, float],
) -> None:
    """VMEM-tiled single-pass backward kernel for `(d_w_eff, d_w_pos)` (`8` args <= 8)."""
    _, bv, _, v_valid, ramp_eps, neg_cut, up_sw, born_fl, div_fl = meta
    v_blk, q_blk = pl.program_id(0), pl.program_id(1)
    is_first = q_blk == 0
    zc, w_t, wp_t, rm = zc_ref[:, :], w_ref[:, :], wp_ref[:, 0], row_meta_ref[:, :]
    s_c, d_c, inv_u, z_t_s, up_y, wp_y, eff_g = rm[:, 0], rm[:, 1], rm[:, 2], rm[:, 3], rm[:, 4], rm[:, 5], rm[:, 6]
    inv_z = jnp.where(z_t_s > 0.0, 1.0 / jnp.maximum(z_t_s, div_fl), 0.0)
    ratio_y = _homodyne_tile_ratio_y(up_y, wp_y, up_sw, born_fl, div_fl)
    y_safe = jnp.where((y_ref[:, 0] >= 0) & (y_ref[:, 0] < v_valid), y_ref[:, 0], 0)
    v_idx = v_blk * bv + jnp.arange(bv, dtype=jnp.int32)
    c_mask = v_idx < v_valid

    r_tile = jnp.matmul(zc, w_t.T, preferred_element_type=jnp.float32, precision=_mm_prec(zc.dtype))
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c[:, None] * r_tile - d_c[:, None])
    u2_e = u * u + ramp_eps
    inv_rad = jax.lax.rsqrt(u2_e)
    u_s = jnp.where(u >= neg_cut, 0.5 * (u + u2_e * inv_rad), 0.0) * inv_u[:, None]
    u2 = u_s * u_s
    u4 = u2 * u2
    hit = y_safe[:, None] == v_idx[None, :]
    di_phi = jnp.where(c_mask[None, :], (eff_g[:, None] * inv_z[:, None]) * (u4 * u4) - jnp.where(hit, (eff_g * ratio_y)[:, None], 0.0), 0.0)
    dz_v = di_phi * wp_t[None, :] * (8.0 * inv_rad) * WAVE103_SINGLE_FOCK_SCALE
    dr = (dz_v * s_c[:, None]).astype(zc.dtype)
    dw_ref[:, :] = jnp.where(is_first, 0.0, dw_ref[:, :]) + jnp.matmul(dr.T, zc, preferred_element_type=jnp.float32, precision=_mm_prec(zc.dtype))
    dwp_ref[:, 0] = jnp.where(c_mask, jnp.where(is_first, 0.0, dwp_ref[:, 0]) + jnp.sum(di_phi, axis=0), 0.0)


def _pallas_homodyne_fwd_call(zc: Any, w_eff: Any, w_pos: Any, ctrl_c: tuple[Any, Any], yc: Any, inv_denom: Any, v_valid: int, cfg: Wave103ReadoutKernelConfig) -> tuple[Any, Any]:
    c_sz, d_ri = zc.shape
    v_pad = w_eff.shape[0]
    bm, bv = min(c_sz, WAVE103_PALLAS_READOUT_BQ), max(WAVE103_TPU_SUBLANE_ALIGN, int(cfg.block_v))
    v_tile_pad = ((v_pad + bv - 1) // bv) * bv
    n_v_blk, pad_v = v_tile_pad // bv, v_tile_pad - v_pad
    w_pad = jnp.pad(w_eff, ((0, pad_v), (0, 0))) if pad_v > 0 else w_eff
    wp_pad = jnp.pad(w_pos, (0, pad_v)) if pad_v > 0 else w_pos
    ctrl_2d = jnp.stack((ctrl_c[0].astype(jnp.float32), ctrl_c[1].astype(jnp.float32)), axis=-1)
    y_2d, wp_2d = yc.astype(jnp.int32)[:, None], wp_pad.astype(jnp.float32)[:, None]
    meta = (bm, bv, n_v_blk, int(v_valid), float(cfg.ramp_eps), float(cfg.neg_cutoff), float(cfg.up_switch), float(cfg.born_floor), float(cfg.safe_div_floor))
    out_8 = pl.pallas_call(
        partial(_pallas_homodyne_fwd_kernel, meta=meta),
        out_shape=jax.ShapeDtypeStruct((c_sz, 8), jnp.float32),
        grid=(c_sz // bm, n_v_blk),
        in_specs=[
            pl.BlockSpec((bm, d_ri), lambda q, v: (q, 0)),
            pl.BlockSpec((bv, d_ri), lambda q, v: (v, 0)),
            pl.BlockSpec((bv, 1), lambda q, v: (v, 0)),
            pl.BlockSpec((bm, 2), lambda q, v: (q, 0)),
            pl.BlockSpec((bm, 1), lambda q, v: (q, 0)),
        ],
        out_specs=pl.BlockSpec((bm, 8), lambda q, v: (q, 0)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
    )(zc, w_pad, wp_2d, ctrl_2d, y_2d)
    return jnp.sum(out_8[:, 0] * inv_denom), (out_8[:, :5], w_pad, wp_2d)


def _pallas_homodyne_bwd_call(res: tuple[Any, ...], g_out: Any, v_pad: int, v_valid: int, cfg: Wave103ReadoutKernelConfig) -> tuple[Any, Any, Any, tuple[Any, Any]]:
    z, w_pad, wp_2d, ct, y, inv_d, out_5 = res
    c_sz, d_ri = z.shape
    v_tile_pad = w_pad.shape[0]
    bm, bv = min(c_sz, WAVE103_PALLAS_READOUT_BQ), max(WAVE103_TPU_SUBLANE_ALIGN, int(cfg.block_v))
    n_q_blk, n_v_blk = c_sz // bm, v_tile_pad // bv
    eff_g = g_out * inv_d * ((y >= 0) & (y < int(v_valid))).astype(jnp.float32)
    saved_6 = jnp.concatenate((out_5, eff_g[:, None]), axis=-1)
    ctrl_2d, y_2d = jnp.stack((ct[0].astype(jnp.float32), ct[1].astype(jnp.float32)), axis=-1), y.astype(jnp.int32)[:, None]
    meta = (bm, bv, n_v_blk, int(v_valid), float(cfg.ramp_eps), float(cfg.neg_cutoff), float(cfg.up_switch), float(cfg.born_floor), float(cfg.safe_div_floor))
    out_q = pl.pallas_call(
        partial(_pallas_homodyne_bwd_q_kernel, meta=meta),
        out_shape=jax.ShapeDtypeStruct((c_sz, d_ri + 2), jnp.float32),
        grid=(n_q_blk, n_v_blk),
        in_specs=[
            pl.BlockSpec((bm, d_ri), lambda q, v: (q, 0)), pl.BlockSpec((bv, d_ri), lambda q, v: (v, 0)),
            pl.BlockSpec((bv, 1), lambda q, v: (v, 0)), pl.BlockSpec((bm, 2), lambda q, v: (q, 0)),
            pl.BlockSpec((bm, 1), lambda q, v: (q, 0)), pl.BlockSpec((bm, 6), lambda q, v: (q, 0)),
        ],
        out_specs=pl.BlockSpec((bm, d_ri + 2), lambda q, v: (q, 0)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
    )(z, w_pad, wp_2d, ctrl_2d, y_2d, saved_6)
    row_meta = jnp.concatenate((ctrl_2d, out_5[:, 1:], eff_g[:, None]), axis=-1)
    dw_pad, dwp_pad = pl.pallas_call(
        partial(_pallas_homodyne_bwd_v_kernel, meta=meta),
        out_shape=[jax.ShapeDtypeStruct((v_tile_pad, d_ri), jnp.float32), jax.ShapeDtypeStruct((v_tile_pad, 1), jnp.float32)],
        grid=(n_v_blk, n_q_blk),
        in_specs=[
            pl.BlockSpec((bm, d_ri), lambda v, q: (q, 0)), pl.BlockSpec((bv, d_ri), lambda v, q: (v, 0)),
            pl.BlockSpec((bv, 1), lambda v, q: (v, 0)), pl.BlockSpec((bm, 1), lambda v, q: (q, 0)),
            pl.BlockSpec((bm, 7), lambda v, q: (q, 0)),
        ],
        out_specs=[pl.BlockSpec((bv, d_ri), lambda v, q: (v, 0)), pl.BlockSpec((bv, 1), lambda v, q: (v, 0))],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
    )(z, w_pad, wp_2d, y_2d, row_meta)
    return out_q[:, :d_ri].astype(z.dtype), dw_pad[:v_pad].astype(w_pad.dtype), dwp_pad[:v_pad, 0], (out_q[:, d_ri], out_q[:, d_ri + 1])


def wave103_pallas_homodyne_ce_chunk(
    zc_bf16: Any, w_eff_bf16: Any, w_pos_f32: Any, ctrl_c: tuple[Any, Any], targets_i32: Any, aux_meta: tuple[Any, int, bool], cfg: Wave103ReadoutKernelConfig
) -> Any:
    """Contingent VMEM-tiled `BV=512` Pallas Homodyne CE (`7` args <= 8, pure-JAX fallback off-TPU)."""
    _require_jax()
    inv_denom, v_valid, w_transposed = aux_meta
    w_2d = w_eff_bf16.T if w_transposed else w_eff_bf16
    c_sz, d_ri = zc_bf16.shape
    can_pallas = bool(cfg.use_pallas_readout and HAS_PALLAS_TPU and (c_sz % WAVE103_PALLAS_READOUT_BQ == 0) and (d_ri % 128 == 0) and zc_bf16.dtype != jnp.float64)
    if not can_pallas:
        return wave103_jax_one_hot_free_ce_chunk(zc_bf16, w_eff_bf16, w_pos_f32, ctrl_c, targets_i32, aux_meta, cfg)

    @partial(jax.custom_vjp, nondiff_argnums=(6,))
    def _pallas_fn(z: Any, w: Any, wp: Any, ct: tuple[Any, Any], y: Any, inv_d: Any, _cfg: Wave103ReadoutKernelConfig) -> Any:
        loss, _ = _pallas_homodyne_fwd_call(z, w, wp, ct, y, inv_d, int(v_valid), _cfg)
        return loss

    def _pallas_fwd(z: Any, w: Any, wp: Any, ct: tuple[Any, Any], y: Any, inv_d: Any, _cfg: Wave103ReadoutKernelConfig) -> tuple[Any, tuple[Any, ...]]:
        loss, (out_5, w_pad, wp_2d) = _pallas_homodyne_fwd_call(z, w, wp, ct, y, inv_d, int(v_valid), _cfg)
        return loss, (z, w_pad, wp_2d, ct, y, inv_d, out_5)

    def _pallas_bwd(_cfg: Wave103ReadoutKernelConfig, res: tuple[Any, ...], g_out: Any) -> tuple[Any, Any, Any, tuple[Any, Any], None, None]:
        d_zc, d_w, d_wp, d_ct = _pallas_homodyne_bwd_call(res, g_out, w_2d.shape[0], int(v_valid), _cfg)
        return d_zc, d_w, d_wp, d_ct, None, None

    _pallas_fn.defvjp(_pallas_fwd, _pallas_bwd)
    return _pallas_fn(zc_bf16, w_2d, w_pos_f32, ctrl_c, targets_i32, inv_denom, cfg)


__all__ = [
    "HAS_JAX", "HAS_PALLAS_TPU", "WAVE103_BIPARTITE_MAT_DIM", "WAVE103_BIPARTITE_TILE_TOKENS",
    "WAVE103_BORN_BLOCK_K", "WAVE103_BORN_BLOCK_Q", "WAVE103_BORN_EPS", "WAVE103_COMPACT_WY_CHUNK",
    "WAVE103_COMPACT_WY_HEAD_DIM", "WAVE103_PALLAS_READOUT_BV", "WAVE103_READOUT_CHUNK_TOKENS",
    "Wave103BornAttnConfig", "Wave103ReadoutKernelConfig", "wave103_jax_one_hot_free_ce_chunk",
    "wave103_jax_ref_bipartite_32x32", "wave103_jax_ref_born_attention", "wave103_jax_ref_compact_wy_householder",
    "wave103_pallas_bipartite_32x32", "wave103_pallas_compact_wy_householder", "wave103_pallas_flash_born_attention",
    "wave103_pallas_homodyne_ce_chunk",
]
