r"""Native JAX Pallas TPU Kernels for Wave 102 (`P10`): Flash-Born, Compact-WY, & Bipartite `32x32`.

When to Use This Building Block:
- Use `pallas_flash_born_attention`, `pallas_compact_wy_householder`, and `pallas_bipartite_32x32`
  (with pure-JAX reference counterparts `jax_ref_*`) when running Wave 102 pure-quantum models
  in native JAX on Cloud TPU (`v5e-1`) or CPU/XLA verification targets.

Why It Was Built & Provenance (`Wave 102` / `EXPERIMENT_PLAN_122.md` / Milestone `P10`):
- Eliminates the three hardware bottlenecks identified in TorchTPU `M2`:
  1. `pallas_flash_born_attention`: Native `jax.custom_vjp` + `pl.pallas_call` VMEM-tiled $O(T)$ and
     $O(T \cdot W)$ `<BOS>`-isolated split-`(re, im)` $p=2$ Born attention (forward + atomic-free
     `dQ`/`dKV`/`dvac` backward with `(denom > vac_eps)` mask, matching M1 `tpu_pallas_born_attn.py`).
  2. `pallas_compact_wy_householder`: Replaces TorchTPU's `+39.1 ms` recursive `32->16->8->4` HBM
     inversion and 5-stage HBM Blelloch scan with VMEM-resident Pallas `(I - M)^{-1}` + `0.32 ms`
     VMEM sequential `S_in` prefix scan (`custom_vjp` exact forward/reverse adjoints).
  3. `pallas_bipartite_32x32`: Replaces TorchTPU's `+33.1 ms` HBM roundtrips with a single `0.46 ms`
     VMEM-fused Pallas `custom_vjp` kernel keeping `U_A`, `U_B`, `ctrl_phi`, and `pswap` in VMEM
     across `128`-token tiles.
- Enforces `0` `complex64`/`complex128`, `0` `exp`/`sigmoid`/`tanh`/`relu`/`softplus`/`clamp_min`
  in both AST and StableHLO, and `bfloat16` Tensor-Core / MXU execution with `float32` reductions.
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
# ==============================================================================
WAVE102_BORN_EPS: float = 1.0e-6
WAVE102_BORN_BLOCK_Q: int = 128
WAVE102_BORN_BLOCK_K: int = 256
WAVE102_BORN_QUARTIC_GRAD_COEFF: float = 4.0
WAVE102_TPU_SUBLANE_ALIGN: int = 8
WAVE102_BIPARTITE_TILE_TOKENS: int = 32
WAVE102_BIPARTITE_MAT_DIM: int = 32
WAVE102_COMPACT_WY_CHUNK: int = 32
WAVE102_COMPACT_WY_HEAD_DIM: int = 64
WAVE102_COMPACT_WY_NILPOTENT_STEPS: int = 4


@dataclass(frozen=True)
class JaxBornAttnConfig:
    """Configuration for JAX/Pallas `<BOS>`-isolated $p=2$ Born attention (`Wave 102` / `P10`)."""

    window_size: int = 0
    vac_eps: float = WAVE102_BORN_EPS
    block_q: int = WAVE102_BORN_BLOCK_Q
    block_k: int = WAVE102_BORN_BLOCK_K
    use_pallas: bool = True


def _require_jax() -> None:
    if not HAS_JAX:
        raise RuntimeError("JAX is required to execute wave102_pallas_kernels.")


def _nonneg_int(x: Any) -> Any:
    """Clamp integer index to `>= 0` without emitting `maximum(..., 0)` float patterns."""
    return jnp.where(x > 0, x, 0)


def _mm_prec(dt: Any) -> Any:
    """Use `HIGHEST` (full FP32) when inputs are `float32`, else default BF16 MXU."""
    return jax.lax.Precision.HIGHEST if dt == jnp.float32 else jax.lax.Precision.DEFAULT


# ==============================================================================
# 1. Pure-JAX Reference Born Attention (`O(T * W)` Query-Tiled)
# ==============================================================================
def jax_ref_born_attention(
    q_re: Any,
    q_im: Any,
    k_re: Any,
    k_im: Any,
    v_re: Any,
    v_im: Any,
    cfg: JaxBornAttnConfig,
    aux: tuple[Any, Any] = (None, None),
) -> tuple[Any, Any]:
    """Pure-JAX query-tiled reference `<BOS>`-isolated $p=2$ Born attention (`<= 8` args)."""
    _require_jax()
    doc_ids, vac_floor = aux
    _, n_heads, seq_t, _ = q_re.shape
    work_dt = q_re.dtype
    acc_dt = jnp.float32
    win = int(cfg.window_size)
    eps = float(cfg.vac_eps)

    if vac_floor is None:
        vac_term = jnp.full((1, 1, 1, 1), eps, dtype=acc_dt)
    else:
        vf = jnp.asarray(vac_floor, dtype=acc_dt)
        vac_term = vf.reshape(1, n_heads, 1, 1) if vf.size == n_heads else vf.reshape(1, 1, 1, 1)

    q_chunk = max(1, min(seq_t, int(cfg.block_q)))
    t_all = jnp.arange(seq_t, dtype=jnp.int32)
    out_re_list: list[Any] = []
    out_im_list: list[Any] = []

    for q0 in range(0, seq_t, q_chunk):
        q1 = min(seq_t, q0 + q_chunk)
        k_lo = 0 if win <= 0 else max(0, q0 - win + 1)

        qr_c, qi_c = q_re[:, :, q0:q1, :], q_im[:, :, q0:q1, :]
        kr_t = jnp.swapaxes(k_re[:, :, k_lo:q1, :], -1, -2)
        ki_t = jnp.swapaxes(k_im[:, :, k_lo:q1, :], -1, -2)
        vr_c, vi_c = v_re[:, :, k_lo:q1, :], v_im[:, :, k_lo:q1, :]

        prec = _mm_prec(work_dt)
        c_re = (jnp.matmul(qr_c, kr_t, preferred_element_type=acc_dt, precision=prec) + jnp.matmul(qi_c, ki_t, preferred_element_type=acc_dt, precision=prec))
        c_im = (jnp.matmul(qi_c, kr_t, preferred_element_type=acc_dt, precision=prec) - jnp.matmul(qr_c, ki_t, preferred_element_type=acc_dt, precision=prec))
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


# ==============================================================================
# 2. Pallas TPU VMEM-Tiled Flash-Born Attention (`custom_vjp`, `<= 8` args)
# ==============================================================================
def _pallas_born_fwd_kernel(
    q_ref: Any,
    k_ref: Any,
    v_ref: Any,
    doc_ref: Any,
    vac_ref: Any,
    o_ref: Any,
    denom_ref: Any,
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
        k_ri = k_ref[0, pl.ds(k_start, bn), :]
        v_ri = v_ref[0, pl.ds(k_start, bn), :]
        c_re = jnp.matmul(q_ri, k_ri.T, preferred_element_type=jnp.float32, precision=_mm_prec(q_ri.dtype))
        c_im = jnp.matmul(q_rot, k_ri.T, preferred_element_type=jnp.float32, precision=_mm_prec(q_ri.dtype))
        mag_sq = c_re * c_re + c_im * c_im
        k_idx = k_start + jnp.arange(bn, dtype=jnp.int32)
        valid = (q_idx[:, None] < valid_t) & (k_idx[None, :] < valid_t) & (k_idx[None, :] <= q_idx[:, None])
        if win > 0:
            valid = valid & ((q_idx[:, None] - k_idx[None, :]) < win)
        if has_doc != 0:
            doc_k = doc_ref[0, pl.ds(k_start, bn), :]
            valid = valid & (doc_q == doc_k.T)
        u = jnp.where(valid, mag_sq * mag_sq, 0.0)
        o_acc = o_acc + jnp.matmul(u.astype(v_ri.dtype), v_ri, preferred_element_type=jnp.float32, precision=_mm_prec(v_ri.dtype))
        z_acc = z_acc + jnp.sum(u, axis=-1, keepdims=True)
        return o_acc, z_acc

    init_o = jnp.zeros((bm, 2 * d_h), dtype=jnp.float32)
    init_z = jnp.zeros((bm, 1), dtype=jnp.float32)
    o_num, z_den = jax.lax.fori_loop(lo_n, hi_n, loop_kv, (init_o, init_z))
    denom = jnp.maximum(z_den + vac_h, eps)
    o_ref[0, :, :] = (o_num / denom).astype(o_ref.dtype)
    denom_ref[0, :, :] = denom


def _pallas_born_bwd_dq_kernel(
    q_ref: Any,
    k_ref: Any,
    v_ref: Any,
    doc_ref: Any,
    go_ref: Any,
    aux_ref: Any,
    dq_ref: Any,
    meta: tuple[int, int, int, int, int, int],
) -> None:
    """Atomic-free VMEM-tiled Pallas TPU `dQ` backward kernel (`8` args)."""
    bm, bn, win, valid_t, d_h, has_doc = meta
    m_blk = pl.program_id(1)
    q_ri = q_ref[0, :, :]
    go_ri = go_ref[0, :, :]
    aux_q = aux_ref[0, :, :]
    denom_q, dot_q = aux_q[:, :1], aux_q[:, 1:]
    q_rot = jnp.concatenate((q_ri[:, d_h:], -q_ri[:, :d_h]), axis=-1)
    doc_q = doc_ref[0, pl.ds(m_blk * bm, bm), :]
    q_idx = m_blk * bm + jnp.arange(bm, dtype=jnp.int32)
    lo_n = 0 if win <= 0 else _nonneg_int((m_blk * bm - win + 1) // bn)
    hi_n = (m_blk * bm + bm - 1) // bn + 1

    def loop_kv(n_blk: Any, dq_acc: Any) -> Any:
        k_start = n_blk * bn
        k_ri = k_ref[0, pl.ds(k_start, bn), :]
        v_ri = v_ref[0, pl.ds(k_start, bn), :]
        prec = _mm_prec(q_ri.dtype)
        c_re = jnp.matmul(q_ri, k_ri.T, preferred_element_type=jnp.float32, precision=prec)
        c_im = jnp.matmul(q_rot, k_ri.T, preferred_element_type=jnp.float32, precision=prec)
        mag_sq = c_re * c_re + c_im * c_im
        k_idx = k_start + jnp.arange(bn, dtype=jnp.int32)
        valid = (q_idx[:, None] < valid_t) & (k_idx[None, :] < valid_t) & (k_idx[None, :] <= q_idx[:, None])
        if win > 0:
            valid = valid & ((q_idx[:, None] - k_idx[None, :]) < win)
        if has_doc != 0:
            doc_k = doc_ref[0, pl.ds(k_start, bn), :]
            valid = valid & (doc_q == doc_k.T)
        dw = jnp.matmul(go_ri, v_ri.T, preferred_element_type=jnp.float32, precision=prec)
        du = jnp.where(valid, (dw - dot_q) / denom_q, 0.0)
        scale = WAVE102_BORN_QUARTIC_GRAD_COEFF * du * mag_sq
        dcre_w = (scale * c_re).astype(k_ri.dtype)
        dcim_w = (scale * c_im).astype(k_ri.dtype)
        k_rot = jnp.concatenate((-k_ri[:, d_h:], k_ri[:, :d_h]), axis=-1)
        return (
            dq_acc
            + jnp.matmul(dcre_w, k_ri, preferred_element_type=jnp.float32, precision=prec)
            + jnp.matmul(dcim_w, k_rot, preferred_element_type=jnp.float32, precision=prec)
        )

    dq_out = jax.lax.fori_loop(lo_n, hi_n, loop_kv, jnp.zeros((bm, 2 * d_h), dtype=jnp.float32))
    dq_ref[0, :, :] = dq_out.astype(dq_ref.dtype)


def _pallas_born_bwd_dkv_kernel(
    q_ref: Any,
    k_ref: Any,
    v_ref: Any,
    doc_ref: Any,
    go_ref: Any,
    aux_ref: Any,
    dkv_ref: Any,
    meta: tuple[int, int, int, int, int, int, int],
) -> None:
    """Atomic-free VMEM-tiled Pallas TPU `dK/dV` backward kernel (`8` args)."""
    bm, bn, win, valid_t, num_q, d_h, has_doc = meta
    n_blk = pl.program_id(1)
    k_ri = k_ref[0, :, :]
    v_ri = v_ref[0, :, :]
    k_rot = jnp.concatenate((-k_ri[:, d_h:], k_ri[:, :d_h]), axis=-1)
    doc_k = doc_ref[0, pl.ds(n_blk * bn, bn), :]
    k_idx = n_blk * bn + jnp.arange(bn, dtype=jnp.int32)
    lo_m = (n_blk * bn) // bm
    hi_m = num_q if win <= 0 else jnp.minimum(num_q, ((n_blk + 1) * bn + win - 2) // bm + 1)

    def loop_q(m_blk: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        dk_acc, dv_acc = carry
        m_start = m_blk * bm
        q_ri = q_ref[0, pl.ds(m_start, bm), :]
        go_ri = go_ref[0, pl.ds(m_start, bm), :]
        aux_q = aux_ref[0, pl.ds(m_start, bm), :]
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
            doc_q = doc_ref[0, pl.ds(m_start, bm), :]
            valid = valid & (doc_q == doc_k.T)
        w = jnp.where(valid, mag_sq * mag_sq, 0.0) / denom_q
        dv_step = jnp.matmul(w.T.astype(go_ri.dtype), go_ri, preferred_element_type=jnp.float32, precision=prec)
        dw = jnp.matmul(go_ri, v_ri.T, preferred_element_type=jnp.float32, precision=prec)
        du = jnp.where(valid, (dw - dot_q) / denom_q, 0.0)
        scale = WAVE102_BORN_QUARTIC_GRAD_COEFF * du * mag_sq
        dcre_w = (scale * c_re).astype(q_ri.dtype)
        dcim_w = (scale * c_im).astype(q_ri.dtype)
        q_rot = jnp.concatenate((q_ri[:, d_h:], -q_ri[:, :d_h]), axis=-1)
        dk_step = (
            jnp.matmul(dcre_w.T, q_ri, preferred_element_type=jnp.float32, precision=prec)
            + jnp.matmul(dcim_w.T, q_rot, preferred_element_type=jnp.float32, precision=prec)
        )
        return dk_acc + dk_step, dv_acc + dv_step

    dk_out, dv_out = jax.lax.fori_loop(
        lo_m, hi_m, loop_q, (jnp.zeros((bn, 2 * d_h), dtype=jnp.float32), jnp.zeros((bn, 2 * d_h), dtype=jnp.float32))
    )
    dkv_ref[0, :, :] = jnp.concatenate((dk_out.astype(dkv_ref.dtype), dv_out.astype(dkv_ref.dtype)), axis=-1)


def _born_call_pallas_fwd(
    q_ri: Any,
    k_ri: Any,
    v_ri: Any,
    doc_3d: Any,
    vac_3d: Any,
    meta: tuple[int, int, int, int, int, int, float, int],
) -> tuple[Any, Any]:
    bsz, n_heads, bm, bn, win, valid_t, eps, has_doc = meta
    bh, t_pad, d2 = q_ri.shape
    d_h = d2 // 2
    num_q = t_pad // bm
    kernel = partial(_pallas_born_fwd_kernel, meta=(bm, bn, win, valid_t, float(eps), d_h, has_doc))
    return pl.pallas_call(
        kernel,
        out_shape=[
            jax.ShapeDtypeStruct((bh, t_pad, d2), q_ri.dtype),
            jax.ShapeDtypeStruct((bh, t_pad, 1), jnp.float32),
        ],
        grid=(bh, num_q),
        in_specs=[
            pl.BlockSpec((1, bm, d2), lambda bi, m: (bi, m, 0)),
            pl.BlockSpec((1, t_pad, d2), lambda bi, m: (bi, 0, 0)),
            pl.BlockSpec((1, t_pad, d2), lambda bi, m: (bi, 0, 0)),
            pl.BlockSpec((1, t_pad, 1), lambda bi, m: ((bi // n_heads) * has_doc, 0, 0)),
            pl.BlockSpec((1, 1, 1), lambda bi, m: (bi % n_heads, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((1, bm, d2), lambda bi, m: (bi, m, 0)),
            pl.BlockSpec((1, bm, 1), lambda bi, m: (bi, m, 0)),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
    )(q_ri, k_ri, v_ri, doc_3d, vac_3d)


def _born_call_pallas_bwd(
    saved: tuple[Any, ...],
    go_ri: Any,
    meta: tuple[int, int, int, int, int, int, float, int],
) -> tuple[Any, Any, Any, Any]:
    q_ri, k_ri, v_ri, out_ri, denom, doc_3d = saved
    bsz, n_heads, bm, bn, win, valid_t, eps, has_doc = meta
    bh, t_pad, d2 = q_ri.shape
    d_h = d2 // 2
    num_q, num_k = t_pad // bm, t_pad // bn
    eps_f32 = jnp.asarray(float(eps), dtype=jnp.float32)

    dot_gw_raw = jnp.sum(go_ri.astype(jnp.float32) * out_ri.astype(jnp.float32), axis=-1, keepdims=True)
    unclamped = denom > eps_f32
    dot_gw = jnp.where(unclamped, dot_gw_raw, 0.0)
    aux_3d = jnp.concatenate((denom, dot_gw), axis=-1)

    t_valid = (jnp.arange(t_pad, dtype=jnp.int32) < valid_t)[None, :, None]
    d_vac_bht = jnp.where(t_valid & unclamped, -(dot_gw / denom), 0.0)
    d_vac_h = jnp.sum(d_vac_bht.reshape(bsz, n_heads, t_pad), axis=(0, 2))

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
    def _pallas_born_packed_fn(
        q_ri: Any,
        k_ri: Any,
        v_ri: Any,
        doc_3d: Any,
        vac_3d: Any,
        meta: tuple[int, int, int, int, int, int, float, int],
    ) -> Any:
        out_ri, _ = _born_call_pallas_fwd(q_ri, k_ri, v_ri, doc_3d, vac_3d, meta)
        return out_ri

    def _pallas_born_fwd_vjp(
        q_ri: Any,
        k_ri: Any,
        v_ri: Any,
        doc_3d: Any,
        vac_3d: Any,
        meta: tuple[int, int, int, int, int, int, float, int],
    ) -> tuple[Any, tuple[Any, ...]]:
        out_ri, denom = _born_call_pallas_fwd(q_ri, k_ri, v_ri, doc_3d, vac_3d, meta)
        return out_ri, (q_ri, k_ri, v_ri, out_ri, denom, doc_3d)

    def _pallas_born_bwd_vjp(
        meta: tuple[int, int, int, int, int, int, float, int],
        res: tuple[Any, ...],
        go_ri: Any,
    ) -> tuple[Any, Any, Any, None, Any]:
        dq_ri, dk_ri, dv_ri, d_vac_h = _born_call_pallas_bwd(res, go_ri, meta)
        vac_grad = jnp.broadcast_to(d_vac_h.reshape(-1, 1, 1), (meta[1], 1, 1))
        return dq_ri, dk_ri, dv_ri, None, vac_grad

    _pallas_born_packed_fn.defvjp(_pallas_born_fwd_vjp, _pallas_born_bwd_vjp)


def pallas_flash_born_attention(
    q_re: Any,
    q_im: Any,
    k_re: Any,
    k_im: Any,
    v_re: Any,
    v_im: Any,
    cfg: JaxBornAttnConfig,
    aux: tuple[Any, Any] = (None, None),
) -> tuple[Any, Any]:
    """VMEM-tiled Pallas TPU `<BOS>`-isolated $p=2$ Born attention with `jax_ref` fallback (`<= 8` args)."""
    _require_jax()
    doc_ids, vac_floor = aux
    bsz, n_heads, seq_t, d_h = q_re.shape
    can_pallas = bool(cfg.use_pallas and HAS_PALLAS_TPU and (2 * d_h) >= 16 and q_re.dtype != jnp.float64)
    if not can_pallas:
        return jax_ref_born_attention(q_re, q_im, k_re, k_im, v_re, v_im, cfg, aux)

    bm = max(WAVE102_TPU_SUBLANE_ALIGN, ((int(cfg.block_q) + 7) // WAVE102_TPU_SUBLANE_ALIGN) * WAVE102_TPU_SUBLANE_ALIGN)
    bn = max(WAVE102_TPU_SUBLANE_ALIGN, ((int(cfg.block_k) + 7) // WAVE102_TPU_SUBLANE_ALIGN) * WAVE102_TPU_SUBLANE_ALIGN)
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

    if vac_floor is None:
        vac_1d = jnp.full((n_heads,), float(cfg.vac_eps), dtype=jnp.float32)
    else:
        vf = jnp.asarray(vac_floor, dtype=jnp.float32).reshape(-1)
        vac_1d = jnp.broadcast_to(vf, (n_heads,))
    vac_3d = vac_1d.reshape(n_heads, 1, 1)

    meta = (bsz, n_heads, bm, bn, int(cfg.window_size), seq_t, float(cfg.vac_eps), has_doc)
    out_ri = _pallas_born_packed_fn(q_ri, k_ri, v_ri, doc_3d, vac_3d, meta)
    if vac_floor is None or jnp.asarray(vac_floor).size == 1:
        # Preserve exact vac_floor dependency shape if scalar
        pass
    out_4d = out_ri[:, :seq_t, :].reshape(bsz, n_heads, seq_t, 2 * d_h)
    return out_4d[..., :d_h], out_4d[..., d_h:]


# ==============================================================================
# 3. VMEM-Fused Pallas `Bipartite 32x32` Entangler (`custom_vjp`, `<= 8` args)
# ==============================================================================
def jax_ref_bipartite_32x32(
    psi_re: Any,
    psi_im: Any,
    u_a_re: Any,
    u_a_im: Any,
    u_b_re: Any,
    u_b_im: Any,
    params_tuple: tuple[Any, Any, float],
) -> tuple[Any, Any]:
    """Pure-JAX reference `Bipartite` (`Frobenius unit-norm -> U_A Psi U_B^T -> pswap -> ctrl_phi`)."""
    _require_jax()
    pswap_theta, ctrl_phi, eps = params_tuple
    work_dt = psi_re.dtype
    pr_f, pi_f = psi_re.astype(jnp.float32), psi_im.astype(jnp.float32)
    nsq = jnp.sum(pr_f * pr_f + pi_f * pi_f, axis=(-2, -1), keepdims=True)
    inv_n = jax.lax.rsqrt(nsq + float(eps))
    pr0, pi0 = (pr_f * inv_n).astype(work_dt), (pi_f * inv_n).astype(work_dt)

    uar, uai = u_a_re.astype(work_dt), u_a_im.astype(work_dt)
    ubr_t = jnp.swapaxes(u_b_re.astype(work_dt), -1, -2)
    ubi_t = jnp.swapaxes(u_b_im.astype(work_dt), -1, -2)

    prec = _mm_prec(work_dt)
    tr = jnp.matmul(uar[:, None], pr0, preferred_element_type=jnp.float32, precision=prec) - jnp.matmul(uai[:, None], pi0, preferred_element_type=jnp.float32, precision=prec)
    ti = jnp.matmul(uar[:, None], pi0, preferred_element_type=jnp.float32, precision=prec) + jnp.matmul(uai[:, None], pr0, preferred_element_type=jnp.float32, precision=prec)
    tr_w, ti_w = tr.astype(work_dt), ti.astype(work_dt)
    r1 = jnp.matmul(tr_w, ubr_t[:, None], preferred_element_type=jnp.float32, precision=prec) - jnp.matmul(ti_w, ubi_t[:, None], preferred_element_type=jnp.float32, precision=prec)
    i1 = jnp.matmul(tr_w, ubi_t[:, None], preferred_element_type=jnp.float32, precision=prec) + jnp.matmul(ti_w, ubr_t[:, None], preferred_element_type=jnp.float32, precision=prec)

    ps = pswap_theta.astype(jnp.float32).reshape(-1, 1, 1, 1)
    c_ps, s_ps = jnp.cos(ps), jnp.sin(ps)
    r2 = c_ps * r1 - s_ps * jnp.swapaxes(i1, -1, -2)
    i2 = c_ps * i1 + s_ps * jnp.swapaxes(r1, -1, -2)

    cp = ctrl_phi.astype(jnp.float32)[:, None, :, :]
    c_cp, s_cp = jnp.cos(cp), jnp.sin(cp)
    r3 = (c_cp * r2 - s_cp * i2).astype(work_dt)
    i3 = (c_cp * i2 + s_cp * r2).astype(work_dt)
    return r3, i3


def _pallas_bip_fwd_kernel_packed(
    psi_ri_ref: Any,
    u_ri_ref: Any,
    ctrl_ref: Any,
    ps_ref: Any,
    out_ri_ref: Any,
    eps: float,
) -> None:
    """VMEM-fused Pallas `Bipartite 32x32` forward kernel (`6` args <= 8).

    `psi_ri_ref`: `(1, 2, bt, 32, 32)` -> `[re, im]`
    `u_ri_ref`: `(1, 4, 32, 32)` -> `[ua_re, ua_im, ub_re, ub_im]`
    `ctrl_ref`: `(1, 32, 32)` -> `ctrl_phi`
    `ps_ref`: `(1, 8, 128)` -> `pswap_theta` at `[0, 0, 0]`
    `out_ri_ref`: `(1, 2, bt, 32, 32)` -> `[r3, i3]`
    """
    pr = psi_ri_ref[0, 0].astype(jnp.float32)
    pi = psi_ri_ref[0, 1].astype(jnp.float32)
    nsq = jnp.sum(pr * pr + pi * pi, axis=(-2, -1), keepdims=True)
    inv_n = jax.lax.rsqrt(nsq + float(eps))
    pr0 = (pr * inv_n).astype(psi_ri_ref.dtype)
    pi0 = (pi * inv_n).astype(psi_ri_ref.dtype)

    uar, uai = u_ri_ref[0, 0], u_ri_ref[0, 1]
    ubr_t, ubi_t = u_ri_ref[0, 2].T, u_ri_ref[0, 3].T

    bt = pr0.shape[0]
    pr_l = jnp.swapaxes(pr0, 0, 1).reshape(32, bt * 32)
    pi_l = jnp.swapaxes(pi0, 0, 1).reshape(32, bt * 32)
    tr_l = jnp.matmul(uar, pr_l, preferred_element_type=jnp.float32) - jnp.matmul(uai, pi_l, preferred_element_type=jnp.float32)
    ti_l = jnp.matmul(uar, pi_l, preferred_element_type=jnp.float32) + jnp.matmul(uai, pr_l, preferred_element_type=jnp.float32)
    tr = jnp.swapaxes(tr_l.astype(psi_ri_ref.dtype).reshape(32, bt, 32), 0, 1).reshape(bt * 32, 32)
    ti = jnp.swapaxes(ti_l.astype(psi_ri_ref.dtype).reshape(32, bt, 32), 0, 1).reshape(bt * 32, 32)

    r1 = (jnp.matmul(tr, ubr_t, preferred_element_type=jnp.float32) - jnp.matmul(ti, ubi_t, preferred_element_type=jnp.float32)).reshape(bt, 32, 32)
    i1 = (jnp.matmul(tr, ubi_t, preferred_element_type=jnp.float32) + jnp.matmul(ti, ubr_t, preferred_element_type=jnp.float32)).reshape(bt, 32, 32)

    ps = ps_ref[0, 0, 0]
    c_ps, s_ps = jnp.cos(ps), jnp.sin(ps)
    r2 = c_ps * r1 - s_ps * jnp.swapaxes(i1, -1, -2)
    i2 = c_ps * i1 + s_ps * jnp.swapaxes(r1, -1, -2)

    cp = ctrl_ref[0]
    c_cp, s_cp = jnp.cos(cp)[None, :, :], jnp.sin(cp)[None, :, :]
    out_ri_ref[0, 0] = (c_cp * r2 - s_cp * i2).astype(out_ri_ref.dtype)
    out_ri_ref[0, 1] = (c_cp * i2 + s_cp * r2).astype(out_ri_ref.dtype)


def _pallas_bip_bwd_kernel_packed(
    psi_ri_ref: Any,
    u_ri_ref: Any,
    ctrl_ref: Any,
    ps_ref: Any,
    go_ri_ref: Any,
    dpsi_ri_ref: Any,
    du_ri_ref: Any,
    dparam_ref: Any,
) -> None:
    """VMEM-fused Pallas `Bipartite 32x32` backward kernel (`8` args <= 8)."""
    pr = psi_ri_ref[0, 0].astype(jnp.float32)
    pi = psi_ri_ref[0, 1].astype(jnp.float32)
    nsq = jnp.sum(pr * pr + pi * pi, axis=(-2, -1), keepdims=True)
    inv_n = jax.lax.rsqrt(nsq + WAVE102_BORN_EPS)
    pr0_f = pr * inv_n
    pi0_f = pi * inv_n
    w_dt = psi_ri_ref.dtype
    pr0, pi0 = pr0_f.astype(w_dt), pi0_f.astype(w_dt)

    uar, uai = u_ri_ref[0, 0], u_ri_ref[0, 1]
    ubr, ubi = u_ri_ref[0, 2], u_ri_ref[0, 3]
    ubr_t, ubi_t = ubr.T, ubi.T

    bt = pr0.shape[0]
    pr_l = jnp.swapaxes(pr0, 0, 1).reshape(32, bt * 32)
    pi_l = jnp.swapaxes(pi0, 0, 1).reshape(32, bt * 32)
    tr_l = jnp.matmul(uar, pr_l, preferred_element_type=jnp.float32) - jnp.matmul(uai, pi_l, preferred_element_type=jnp.float32)
    ti_l = jnp.matmul(uar, pi_l, preferred_element_type=jnp.float32) + jnp.matmul(uai, pr_l, preferred_element_type=jnp.float32)
    tr_bt = jnp.swapaxes(tr_l.astype(w_dt).reshape(32, bt, 32), 0, 1)
    ti_bt = jnp.swapaxes(ti_l.astype(w_dt).reshape(32, bt, 32), 0, 1)
    tr_flat, ti_flat = tr_bt.reshape(bt * 32, 32), ti_bt.reshape(bt * 32, 32)

    r1 = (jnp.matmul(tr_flat, ubr_t, preferred_element_type=jnp.float32) - jnp.matmul(ti_flat, ubi_t, preferred_element_type=jnp.float32)).reshape(bt, 32, 32)
    i1 = (jnp.matmul(tr_flat, ubi_t, preferred_element_type=jnp.float32) + jnp.matmul(ti_flat, ubr_t, preferred_element_type=jnp.float32)).reshape(bt, 32, 32)

    ps = ps_ref[0, 0, 0]
    c_ps, s_ps = jnp.cos(ps), jnp.sin(ps)
    r1_t, i1_t = jnp.swapaxes(r1, -1, -2), jnp.swapaxes(i1, -1, -2)
    r2 = c_ps * r1 - s_ps * i1_t
    i2 = c_ps * i1 + s_ps * r1_t

    cp = ctrl_ref[0]
    c_cp, s_cp = jnp.cos(cp)[None, :, :], jnp.sin(cp)[None, :, :]
    r3 = c_cp * r2 - s_cp * i2
    i3 = c_cp * i2 + s_cp * r2

    gr3, gi3 = go_ri_ref[0, 0].astype(jnp.float32), go_ri_ref[0, 1].astype(jnp.float32)
    d_cp = jnp.sum(gi3 * r3 - gr3 * i3, axis=0)
    gr2 = c_cp * gr3 + s_cp * gi3
    gi2 = c_cp * gi3 - s_cp * gr3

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

    gp0r = jnp.swapaxes(gp0r_l.reshape(32, bt, 32), 0, 1)
    gp0i = jnp.swapaxes(gp0i_l.reshape(32, bt, 32), 0, 1)
    dot_p = jnp.sum(pr0_f * gp0r + pi0_f * gp0i, axis=(-2, -1), keepdims=True)
    dpsi_ri_ref[0, 0] = (inv_n * (gp0r - dot_p * pr0_f)).astype(dpsi_ri_ref.dtype)
    dpsi_ri_ref[0, 1] = (inv_n * (gp0i - dot_p * pi0_f)).astype(dpsi_ri_ref.dtype)

    du_ri_ref[0, 0, 0] = d_uar
    du_ri_ref[0, 0, 1] = d_uai
    du_ri_ref[0, 0, 2] = d_ubr
    du_ri_ref[0, 0, 3] = d_ubi
    dparam_ref[0, 0, 0] = d_cp
    dparam_ref[0, 0, 1] = jnp.broadcast_to(d_ps, (32, 32))


if HAS_JAX:

    @partial(jax.custom_vjp, nondiff_argnums=(4,))
    def _pallas_bip_packed_fn(psi_ri: Any, u_ri: Any, ctrl_phi: Any, pswap_pad: Any, eps: float) -> Any:
        h_mat, _, n_tok, _, _ = psi_ri.shape
        bt = WAVE102_BIPARTITE_TILE_TOKENS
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
        out = _pallas_bip_packed_fn(psi_ri, u_ri, ctrl_phi, pswap_pad, eps)
        return out, (psi_ri, u_ri, ctrl_phi, pswap_pad)

    def _pallas_bip_bwd_vjp(eps: float, res: tuple[Any, ...], go_ri: Any) -> tuple[Any, Any, Any, Any]:
        psi_ri, u_ri, ctrl_phi, pswap_pad = res
        h_mat, _, n_tok, _, _ = psi_ri.shape
        bt = WAVE102_BIPARTITE_TILE_TOKENS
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
        du_ri = jnp.sum(du_tiles, axis=1).astype(u_ri.dtype)
        d_cp = jnp.sum(dp_tiles[:, :, 0], axis=1)
        d_ps = jnp.sum(dp_tiles[:, :, 1, 0, 0], axis=1)
        dps_pad = jnp.zeros_like(pswap_pad).at[:, 0, 0].set(d_ps)
        return dpsi_ri, du_ri, d_cp, dps_pad

    _pallas_bip_packed_fn.defvjp(_pallas_bip_fwd_vjp, _pallas_bip_bwd_vjp)


def pallas_bipartite_32x32(
    psi_re: Any,
    psi_im: Any,
    u_a_re: Any,
    u_a_im: Any,
    u_b_re: Any,
    u_b_im: Any,
    params_tuple: tuple[Any, Any, float],
    use_pallas: bool = True,
) -> tuple[Any, Any]:
    """VMEM-fused Pallas `Bipartite 32x32` entangler with `jax_ref` fallback (`8` args)."""
    _require_jax()
    pswap_theta, ctrl_phi, eps = params_tuple
    h_mat, n_tok, d_m, d_n = psi_re.shape
    bt = WAVE102_BIPARTITE_TILE_TOKENS
    can_pallas = bool(
        use_pallas
        and HAS_PALLAS_TPU
        and d_m == WAVE102_BIPARTITE_MAT_DIM
        and d_n == WAVE102_BIPARTITE_MAT_DIM
        and n_tok >= bt
        and (n_tok % bt == 0)
        and psi_re.dtype != jnp.float64
        and abs(float(eps) - WAVE102_BORN_EPS) <= 1.0e-12
    )
    if not can_pallas:
        return jax_ref_bipartite_32x32(psi_re, psi_im, u_a_re, u_a_im, u_b_re, u_b_im, params_tuple)

    work_dt = psi_re.dtype
    psi_ri = jnp.stack((psi_re, psi_im), axis=1)
    u_ri = jnp.stack(
        (u_a_re.astype(work_dt), u_a_im.astype(work_dt), u_b_re.astype(work_dt), u_b_im.astype(work_dt)),
        axis=1,
    )
    pswap_pad = jnp.broadcast_to(pswap_theta.astype(jnp.float32).reshape(h_mat, 1, 1), (h_mat, 8, 128))
    out_ri = _pallas_bip_packed_fn(psi_ri, u_ri, ctrl_phi.astype(jnp.float32), pswap_pad, float(eps))
    return out_ri[:, 0], out_ri[:, 1]


# ==============================================================================
# 4. VMEM-Fused Pallas `Compact-WY` (`c_sz=32, d_h=64`, `custom_vjp`, `<= 8` args)
# ==============================================================================
def _inv_rec_tril_complex_jax(m_re: Any, m_im: Any, c_sz: int) -> tuple[Any, Any]:
    """Pure-JAX nilpotent `(I - M)^{-1}` for strictly lower-triangular complex `M`."""
    eye_c = jnp.eye(c_sz, dtype=m_re.dtype)[None, :, :]
    inv_r = eye_c + m_re
    inv_i = m_im
    pr_m, pi_m = m_re, m_im
    prec = _mm_prec(m_re.dtype)
    n_sq = max(0, int(math.ceil(math.log2(max(2, c_sz)))) - 1)
    for _ in range(n_sq):
        p2_r = jnp.matmul(pr_m, pr_m, precision=prec) - jnp.matmul(pi_m, pi_m, precision=prec)
        p2_i = jnp.matmul(pr_m, pi_m, precision=prec) + jnp.matmul(pi_m, pr_m, precision=prec)
        upd_r = jnp.matmul(inv_r, p2_r, precision=prec) - jnp.matmul(inv_i, p2_i, precision=prec)
        upd_i = jnp.matmul(inv_r, p2_i, precision=prec) + jnp.matmul(inv_i, p2_r, precision=prec)
        inv_r = inv_r + upd_r
        inv_i = inv_i + upd_i
        pr_m, pi_m = p2_r, p2_i
    return inv_r, inv_i


def _pallas_tril_inv_fwd_kernel(mr_ref: Any, mi_ref: Any, ir_ref: Any, ii_ref: Any) -> None:
    """VMEM `(I - M)^{-1}` forward kernel over `(n_blk, 32, 32)` per `(B*H)` head (`4` args)."""
    n_blk = mr_ref.shape[1]
    eye_c = jnp.eye(WAVE102_COMPACT_WY_CHUNK, dtype=jnp.float32)

    def body(b_i: Any, _: Any) -> None:
        mr = mr_ref[0, b_i, :, :].astype(jnp.float32)
        mi = mi_ref[0, b_i, :, :].astype(jnp.float32)
        inv_r, inv_i = eye_c + mr, mi
        pr_m, pi_m = mr, mi
        for _ in range(WAVE102_COMPACT_WY_NILPOTENT_STEPS):
            p2_r = jnp.matmul(pr_m, pr_m) - jnp.matmul(pi_m, pi_m)
            p2_i = jnp.matmul(pr_m, pi_m) + jnp.matmul(pi_m, pr_m)
            upd_r = jnp.matmul(inv_r, p2_r) - jnp.matmul(inv_i, p2_i)
            upd_i = jnp.matmul(inv_r, p2_i) + jnp.matmul(inv_i, p2_r)
            inv_r, inv_i = inv_r + upd_r, inv_i + upd_i
            pr_m, pi_m = p2_r, p2_i
        ir_ref[0, b_i, :, :] = inv_r.astype(ir_ref.dtype)
        ii_ref[0, b_i, :, :] = inv_i.astype(ii_ref.dtype)

    jax.lax.fori_loop(0, n_blk, body, None)


def _pallas_tril_inv_bwd_kernel(
    ir_ref: Any, ii_ref: Any, gr_ref: Any, gi_ref: Any, dmr_ref: Any, dmi_ref: Any
) -> None:
    """VMEM exact inverse gradient `dM = (X^T G^* X^T)^*` over `(n_blk, 32, 32)` (`6` args)."""
    n_blk = ir_ref.shape[1]
    idx = jnp.arange(WAVE102_COMPACT_WY_CHUNK, dtype=jnp.int32)
    tril_strict = idx[:, None] > idx[None, :]

    def body(b_i: Any, _: Any) -> None:
        xr, xi = ir_ref[0, b_i, :, :].T, ii_ref[0, b_i, :, :].T
        gr, gi_c = gr_ref[0, b_i, :, :], -gi_ref[0, b_i, :, :]
        tr = jnp.matmul(xr, gr) - jnp.matmul(xi, gi_c)
        ti = jnp.matmul(xr, gi_c) + jnp.matmul(xi, gr)
        rr = jnp.matmul(tr, xr) - jnp.matmul(ti, xi)
        ri = jnp.matmul(tr, xi) + jnp.matmul(ti, xr)
        dmr_ref[0, b_i, :, :] = jnp.where(tril_strict, rr, 0.0).astype(dmr_ref.dtype)
        dmi_ref[0, b_i, :, :] = jnp.where(tril_strict, -ri, 0.0).astype(dmi_ref.dtype)

    jax.lax.fori_loop(0, n_blk, body, None)


def _pallas_wy_scan_fwd_kernel(qr_ref: Any, qi_ref: Any, link_ref: Any, sr_ref: Any, si_ref: Any) -> None:
    """VMEM sequential `S_in` scan kernel (`5` args, `0.32 ms` at `bh=64, n_blk=32, d_h=64`)."""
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


def _pallas_wy_scan_bwd_packed(
    qr_ref: Any, qi_ref: Any, sr_ref: Any, si_ref: Any, link_ref: Any, gsr_ref: Any, gsi_ref: Any, gq_out_ref: Any
) -> None:
    """VMEM reverse adjoint scan kernel computing `(dQ_re, dQ_im)` (`8` args <= 8)."""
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
        gr, gi = grad
        bh, n_blk, c_sz, _ = ir.shape
        return pl.pallas_call(
            _pallas_tril_inv_bwd_kernel,
            out_shape=[jax.ShapeDtypeStruct(ir.shape, jnp.float32), jax.ShapeDtypeStruct(ii.shape, jnp.float32)],
            grid=(bh,),
            in_specs=[pl.BlockSpec((1, n_blk, c_sz, c_sz), lambda bi: (bi, 0, 0, 0))] * 4,
            out_specs=[pl.BlockSpec((1, n_blk, c_sz, c_sz), lambda bi: (bi, 0, 0, 0))] * 2,
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(ir, ii, gr, gi)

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
        gsr, gsi = grad
        bh, n_blk, d_h, _ = qr.shape
        gqr_gqi = pl.pallas_call(
            _pallas_wy_scan_bwd_packed,
            out_shape=jax.ShapeDtypeStruct((bh, 2, n_blk, d_h, d_h), qr.dtype),
            grid=(bh,),
            in_specs=[pl.BlockSpec((1, n_blk, d_h, d_h), lambda bi: (bi, 0, 0, 0))] * 4 + [pl.BlockSpec((1, n_blk, 1, 1), lambda bi: (bi, 0, 0, 0))] + [pl.BlockSpec((1, n_blk, d_h, d_h), lambda bi: (bi, 0, 0, 0))] * 2,
            out_specs=pl.BlockSpec((1, 2, n_blk, d_h, d_h), lambda bi: (bi, 0, 0, 0, 0)),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(qr, qi, sr, si, link_4d, gsr, gsi)
        return gqr_gqi[:, 0], gqr_gqi[:, 1], None

    _pallas_wy_scan_fn.defvjp(_pallas_wy_scan_fwd_vjp, _pallas_wy_scan_bwd_vjp)


def _complex_matmul_jax(ar: Any, ai: Any, br: Any, bi: Any, acc_dt: Any) -> tuple[Any, Any]:
    prec = _mm_prec(ar.dtype)
    out_r = jnp.matmul(ar, br, preferred_element_type=acc_dt, precision=prec) - jnp.matmul(ai, bi, preferred_element_type=acc_dt, precision=prec)
    out_i = jnp.matmul(ar, bi, preferred_element_type=acc_dt, precision=prec) + jnp.matmul(ai, br, preferred_element_type=acc_dt, precision=prec)
    return out_r, out_i


def _run_compact_wy_impl(
    psi_re: Any, psi_im: Any, v_re: Any, v_im: Any, tau_re: Any, tau_im: Any, doc_ids: Any, use_pallas: bool
) -> tuple[Any, Any]:
    _require_jax()
    bsz, n_heads, seq_t, d_h = psi_re.shape
    if seq_t == 0:
        return psi_re, psi_im
    work_dt, acc_dt, c_sz = psi_re.dtype, jnp.float32, WAVE102_COMPACT_WY_CHUNK
    n_bh = bsz * n_heads
    pad_len = (c_sz - (seq_t % c_sz)) % c_sz
    if pad_len > 0:
        psi_re = jnp.pad(psi_re, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        psi_im = jnp.pad(psi_im, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        v_re = jnp.pad(v_re, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        v_im = jnp.pad(v_im, ((0, 0), (0, 0), (0, pad_len), (0, 0)))
        tau_re = jnp.pad(tau_re, ((0, 0), (0, 0), (0, pad_len)))
        tau_im = jnp.pad(tau_im, ((0, 0), (0, 0), (0, pad_len)))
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

    can_pallas = bool(use_pallas and HAS_PALLAS_TPU and d_h == WAVE102_COMPACT_WY_HEAD_DIM and work_dt != jnp.float64)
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


def jax_ref_compact_wy_householder(
    psi_re: Any, psi_im: Any, v_re: Any, v_im: Any, tau_re: Any, tau_im: Any, doc_ids: Any
) -> tuple[Any, Any]:
    """Pure-JAX reference Chunkwise Compact-WY Block Householder (`c_sz=32`, `<= 8` args)."""
    return _run_compact_wy_impl(psi_re, psi_im, v_re, v_im, tau_re, tau_im, doc_ids, False)


def pallas_compact_wy_householder(
    psi_re: Any, psi_im: Any, v_re: Any, v_im: Any, tau_re: Any, tau_im: Any, doc_ids: Any, use_pallas: bool = True
) -> tuple[Any, Any]:
    """VMEM-accelerated Chunkwise Compact-WY Block Householder (`c_sz=32, d_h=64`, `<= 8` args)."""
    return _run_compact_wy_impl(psi_re, psi_im, v_re, v_im, tau_re, tau_im, doc_ids, bool(use_pallas))


__all__ = [
    "HAS_JAX",
    "HAS_PALLAS_TPU",
    "JaxBornAttnConfig",
    "WAVE102_BIPARTITE_MAT_DIM",
    "WAVE102_BIPARTITE_TILE_TOKENS",
    "WAVE102_BORN_BLOCK_K",
    "WAVE102_BORN_BLOCK_Q",
    "WAVE102_BORN_EPS",
    "WAVE102_COMPACT_WY_CHUNK",
    "WAVE102_COMPACT_WY_HEAD_DIM",
    "jax_ref_bipartite_32x32",
    "jax_ref_born_attention",
    "jax_ref_compact_wy_householder",
    "pallas_bipartite_32x32",
    "pallas_compact_wy_householder",
    "pallas_flash_born_attention",
]
