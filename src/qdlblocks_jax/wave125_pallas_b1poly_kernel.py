r"""Wave 125 Pure-Quantum Pallas TPU & Reference Kernels: `B1-poly` Real Anti-Aliased Born Attention.

When to Use This Building Block:
- Use `wave125_pallas_b1poly_flash_attention` (TPU Mosaic Pallas, `H = 8`, `d_real = 128`),
  `wave125_jax_ref_b1poly_attention` (pure-JAX reference), and `wave125_torch_b1poly_attention` /
  `wave125_torch_b1poly_kv_cached_attention` (PyTorch CUDA/CPU) for Wave 125 (`EXPERIMENT_PLAN_144.md`).
- Computes strictly real, `<BOS>`-document-isolated, anti-aliased polynomial Born attention on unit-sphere
  real queries/keys `q, k ∈ S^{d_real - 1}` (`r = q^T k ∈ [-1, 1]`):
      t = 0.5 * r * (1 + r)
      s = t^2 = 0.25 * r^2 * (1 + r)^2
      w_h(s) = s^2 + gamma_h * s^4
- `100%` `exp` / `softmax` / `relu` / `sqrt`-free (Gate G4 PASS), executing a SINGLE `128`-lane real MXU
  matmul for `Q @ K^T`, `dQ`, `dK`, and `dV` (`2x` fewer score/grad matmuls than complex `B2` with zero
  `64 -> 128` lane padding).

Why It Was Built & Provenance (`Wave 125` / `EXPERIMENT_PLAN_144.md` / Rule 6):
- Leaves frozen `wave109_pallas_kernels.py` untouched while porting the 2xRTX 3090 `Arm B1-poly` winner
  (`-19.5` mnats vs `B2` and `-23.6` mnats vs real `r^2` on 150M Official 10.49M, `vac_scale = 0.005`) to TPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch import Tensor

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, HAS_PALLAS_TPU

if HAS_JAX:
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    pl = None  # type: ignore[assignment]
    pltpu = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_144.md Section 3
# ==============================================================================
WAVE125_B1POLY_EPS: float = 1.0e-6
WAVE125_B1POLY_BLOCK_Q: int = 256
WAVE125_B1POLY_BLOCK_K: int = 512
WAVE125_TPU_VREG_SUBLANE_MULTIPLE: int = 128
WAVE125_B1POLY_HALF_COEFF: float = 0.5
WAVE125_B1POLY_DR_COEFF: float = 2.0
WAVE125_B1POLY_P4_DERIV_COEFF: float = 2.0
WAVE125_B1POLY_TORCH_Q_CHUNK: int = 512


@dataclass(frozen=True)
class Wave125B1PolyAttnConfig:
    """Configuration for Wave 125 `B1-poly` real anti-aliased Born attention (`5` fields <= 8)."""

    window_size: int = 0
    vac_eps: float = WAVE125_B1POLY_EPS
    block_q: int = WAVE125_B1POLY_BLOCK_Q
    block_k: int = WAVE125_B1POLY_BLOCK_K
    use_pallas: bool = True


def can_use_wave125_pallas_b1poly(d_real: int, dtype_obj: Any, use_pallas: bool = True) -> bool:
    """Enforce TPU availability and Mosaic `d_real % 128 == 0` alignment guard (`3` args <= 8)."""
    if not bool(use_pallas) or not HAS_PALLAS_TPU:
        return False
    if int(d_real) < WAVE125_TPU_VREG_SUBLANE_MULTIPLE or (int(d_real) % WAVE125_TPU_VREG_SUBLANE_MULTIPLE) != 0:
        return False
    if HAS_JAX and dtype_obj == jnp.float64:
        return False
    return True


def _nonneg_int(x: Any) -> Any:
    return jnp.where(x > 0, x, 0)


def _mm_prec(dt: Any) -> Any:
    return jax.lax.Precision.HIGHEST if dt == jnp.float32 else jax.lax.Precision.DEFAULT


def wave125_jax_ref_b1poly_attention(
    q: Any,
    k: Any,
    v: Any,
    cfg: Wave125B1PolyAttnConfig,
    aux: tuple[Any, Any, Any] = (None, None, None),
) -> Any:
    """Pure-JAX query-tiled reference `<BOS>`-isolated `B1-poly` real attention (`5` args <= 8)."""
    if not HAS_JAX:
        raise RuntimeError("JAX is required to execute Wave 125 JAX attention.")
    doc_ids, vac_floor, gamma_h = aux
    _, n_heads, seq_t, _ = q.shape
    work_dt, acc_dt = q.dtype, jnp.float32
    win, eps = int(cfg.window_size), float(cfg.vac_eps)

    if vac_floor is None:
        vac_term = jnp.full((1, 1, 1, 1), eps, dtype=acc_dt)
    else:
        vf = jnp.asarray(vac_floor, dtype=acc_dt)
        vac_term = vf.reshape(1, n_heads, 1, 1) if vf.size == n_heads else vf.reshape(1, 1, 1, 1)
    if gamma_h is None:
        gam_4d = jnp.zeros((1, n_heads, 1, 1), dtype=acc_dt)
    else:
        gf = jnp.asarray(gamma_h, dtype=acc_dt).reshape(-1)
        gam_4d = (jnp.broadcast_to(gf, (n_heads,)) if gf.size == 1 else gf).reshape(1, n_heads, 1, 1)

    q_chunk = max(1, min(seq_t, int(cfg.block_q)))
    t_all = jnp.arange(seq_t, dtype=jnp.int32)
    prec = _mm_prec(work_dt)
    out_list = []
    for q0 in range(0, seq_t, q_chunk):
        q1 = min(seq_t, q0 + q_chunk)
        k_lo = 0 if win <= 0 else max(0, q0 - win + 1)
        r = jnp.matmul(q[:, :, q0:q1, :], jnp.swapaxes(k[:, :, k_lo:q1, :], -1, -2), preferred_element_type=acc_dt, precision=prec)
        t_val = WAVE125_B1POLY_HALF_COEFF * r * (1.0 + r)
        s = t_val * t_val
        s2 = s * s
        poly_w = s2 + gam_4d * (s2 * s2)

        q_pos = t_all[q0:q1].reshape(1, 1, q1 - q0, 1)
        k_pos = t_all[k_lo:q1].reshape(1, 1, 1, q1 - k_lo)
        valid = k_pos <= q_pos
        if win > 0:
            valid = valid & ((q_pos - k_pos) < win)
        if doc_ids is not None:
            valid = valid & (doc_ids[:, None, q0:q1, None] == doc_ids[:, None, None, k_lo:q1])
        u = jnp.where(valid, poly_w, 0.0)
        denom = jnp.maximum(jnp.sum(u, axis=-1, keepdims=True) + vac_term, eps)
        w = (u / denom).astype(work_dt)
        out_list.append(jnp.matmul(w, v[:, :, k_lo:q1, :], preferred_element_type=acc_dt, precision=prec).astype(work_dt))
    return out_list[0] if len(out_list) == 1 else jnp.concatenate(out_list, axis=2)


def _pallas_w125_b1poly_fwd_kernel(
    q_ref: Any,
    k_ref: Any,
    v_ref: Any,
    doc_ref: Any,
    hparam_ref: Any,
    o_ref: Any,
    denom_ref: Any,
    meta: tuple[int, int, int, int, float, int, int],
) -> None:
    """VMEM-tiled Pallas TPU forward kernel for `B1-poly` single-matmul `128`-lane real attention (`8` args)."""
    bm, bn, win, valid_t, eps, d_real, has_doc = meta
    m_blk = pl.program_id(1)
    q_blk = q_ref[0, :, :]
    doc_q = doc_ref[0, pl.ds(m_blk * bm, bm), :]
    vac_h = hparam_ref[0, 0, 0].astype(jnp.float32)
    gam_h = hparam_ref[0, 0, 1].astype(jnp.float32)
    q_idx = m_blk * bm + jnp.arange(bm, dtype=jnp.int32)
    lo_n = 0 if win <= 0 else _nonneg_int((m_blk * bm - win + 1) // bn)
    hi_n = (m_blk * bm + bm - 1) // bn + 1
    prec = _mm_prec(q_blk.dtype)

    def loop_kv(n_blk: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        o_acc, z_acc = carry
        k_start = n_blk * bn
        k_blk, v_blk = k_ref[0, pl.ds(k_start, bn), :], v_ref[0, pl.ds(k_start, bn), :]
        r = jnp.matmul(q_blk, k_blk.T, preferred_element_type=jnp.float32, precision=prec)
        t_val = WAVE125_B1POLY_HALF_COEFF * r * (1.0 + r)
        s = t_val * t_val
        s2 = s * s
        poly_w = s2 + gam_h * (s2 * s2)
        k_idx = k_start + jnp.arange(bn, dtype=jnp.int32)
        valid = (q_idx[:, None] < valid_t) & (k_idx[None, :] < valid_t) & (k_idx[None, :] <= q_idx[:, None])
        if win > 0:
            valid = valid & ((q_idx[:, None] - k_idx[None, :]) < win)
        if has_doc != 0:
            valid = valid & (doc_q == doc_ref[0, pl.ds(k_start, bn), :].T)
        u = jnp.where(valid, poly_w, 0.0)
        o_acc = o_acc + jnp.matmul(u.astype(v_blk.dtype), v_blk, preferred_element_type=jnp.float32, precision=_mm_prec(v_blk.dtype))
        return o_acc, z_acc + jnp.sum(u, axis=-1, keepdims=True)

    init_acc = (jnp.zeros((bm, d_real), dtype=jnp.float32), jnp.zeros((bm, 1), dtype=jnp.float32))
    o_num, z_den = jax.lax.fori_loop(lo_n, hi_n, loop_kv, init_acc)
    denom = jnp.maximum(z_den + vac_h, eps)
    o_ref[0, :, :] = (o_num / denom).astype(o_ref.dtype)
    denom_ref[0, :, :] = denom


def _pallas_w125_b1poly_bwd_dq_kernel(
    qgo_ref: Any,
    kv_ref: Any,
    doc_ref: Any,
    aux_ref: Any,
    hparam_ref: Any,
    dq_ref: Any,
    dgamma_row_ref: Any,
    meta: tuple[int, int, int, int, int, int],
) -> None:
    """Atomic-free Pallas TPU `dQ` + row-wise `d_gamma_h` backward kernel for `B1-poly` (`8` args)."""
    bm, bn, win, valid_t, d_real, has_doc = meta
    m_blk = pl.program_id(1)
    qgo_blk, aux_q = qgo_ref[0, :, :], aux_ref[0, :, :]
    q_blk, go_blk = qgo_blk[:, :d_real], qgo_blk[:, d_real:]
    denom_q, dot_q = aux_q[:, :1], aux_q[:, 1:]
    gam_h = hparam_ref[0, 0, 1].astype(jnp.float32)
    doc_q = doc_ref[0, pl.ds(m_blk * bm, bm), :]
    q_idx = m_blk * bm + jnp.arange(bm, dtype=jnp.int32)
    lo_n = 0 if win <= 0 else _nonneg_int((m_blk * bm - win + 1) // bn)
    hi_n = (m_blk * bm + bm - 1) // bn + 1
    prec = _mm_prec(q_blk.dtype)

    def loop_kv(n_blk: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        dq_acc, dgam_acc = carry
        k_start = n_blk * bn
        kv_blk = kv_ref[0, pl.ds(k_start, bn), :]
        k_blk, v_blk = kv_blk[:, :d_real], kv_blk[:, d_real:]
        r = jnp.matmul(q_blk, k_blk.T, preferred_element_type=jnp.float32, precision=prec)
        t_val = WAVE125_B1POLY_HALF_COEFF * r * (1.0 + r)
        s = t_val * t_val
        s2 = s * s
        s4 = s2 * s2
        k_idx = k_start + jnp.arange(bn, dtype=jnp.int32)
        valid = (q_idx[:, None] < valid_t) & (k_idx[None, :] < valid_t) & (k_idx[None, :] <= q_idx[:, None])
        if win > 0:
            valid = valid & ((q_idx[:, None] - k_idx[None, :]) < win)
        if has_doc != 0:
            valid = valid & (doc_q == doc_ref[0, pl.ds(k_start, bn), :].T)
        dw = jnp.matmul(go_blk, v_blk.T, preferred_element_type=jnp.float32, precision=prec)
        delta = jnp.where(valid, (dw - dot_q) / denom_q, 0.0)
        dgam_acc = dgam_acc + jnp.sum(delta * s4, axis=-1, keepdims=True)
        dr = (
            WAVE125_B1POLY_DR_COEFF
            * delta
            * t_val
            * s
            * (1.0 + 2.0 * r)
            * (1.0 + WAVE125_B1POLY_P4_DERIV_COEFF * gam_h * s2)
        ).astype(k_blk.dtype)
        return dq_acc + jnp.matmul(dr, k_blk, preferred_element_type=jnp.float32, precision=prec), dgam_acc

    init_b = (jnp.zeros((bm, d_real), dtype=jnp.float32), jnp.zeros((bm, 1), dtype=jnp.float32))
    dq_out, dgam_row = jax.lax.fori_loop(lo_n, hi_n, loop_kv, init_b)
    dq_ref[0, :, :] = dq_out.astype(dq_ref.dtype)
    dgamma_row_ref[0, :, :] = dgam_row


def _pallas_w125_b1poly_bwd_dkv_kernel(
    qgo_ref: Any,
    kv_ref: Any,
    doc_ref: Any,
    aux_ref: Any,
    hparam_ref: Any,
    dkv_ref: Any,
    meta: tuple[int, int, int, int, int, int, int],
) -> None:
    """Atomic-free Pallas TPU `dK/dV` backward kernel for `B1-poly` (`7` args)."""
    bm, bn, win, valid_t, num_q, d_real, has_doc = meta
    n_blk = pl.program_id(1)
    kv_blk = kv_ref[0, :, :]
    k_blk, v_blk = kv_blk[:, :d_real], kv_blk[:, d_real:]
    doc_k = doc_ref[0, pl.ds(n_blk * bn, bn), :]
    gam_h = hparam_ref[0, 0, 1].astype(jnp.float32)
    k_idx = n_blk * bn + jnp.arange(bn, dtype=jnp.int32)
    lo_m = (n_blk * bn) // bm
    hi_m = num_q if win <= 0 else jnp.minimum(num_q, ((n_blk + 1) * bn + win - 2) // bm + 1)
    prec = _mm_prec(k_blk.dtype)

    def loop_q(m_blk: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        dk_acc, dv_acc = carry
        m_start = m_blk * bm
        qgo_blk, aux_q = qgo_ref[0, pl.ds(m_start, bm), :], aux_ref[0, pl.ds(m_start, bm), :]
        q_blk, go_blk = qgo_blk[:, :d_real], qgo_blk[:, d_real:]
        denom_q, dot_q = aux_q[:, :1], aux_q[:, 1:]
        r = jnp.matmul(q_blk, k_blk.T, preferred_element_type=jnp.float32, precision=prec)
        t_val = WAVE125_B1POLY_HALF_COEFF * r * (1.0 + r)
        s = t_val * t_val
        s2 = s * s
        q_idx = m_start + jnp.arange(bm, dtype=jnp.int32)
        valid = (q_idx[:, None] < valid_t) & (k_idx[None, :] < valid_t) & (k_idx[None, :] <= q_idx[:, None])
        if win > 0:
            valid = valid & ((q_idx[:, None] - k_idx[None, :]) < win)
        if has_doc != 0:
            valid = valid & (doc_ref[0, pl.ds(m_start, bm), :] == doc_k.T)
        w = jnp.where(valid, s2 + gam_h * (s2 * s2), 0.0) / denom_q
        dv_step = jnp.matmul(w.T.astype(go_blk.dtype), go_blk, preferred_element_type=jnp.float32, precision=prec)
        dw = jnp.matmul(go_blk, v_blk.T, preferred_element_type=jnp.float32, precision=prec)
        delta = jnp.where(valid, (dw - dot_q) / denom_q, 0.0)
        dr = (
            WAVE125_B1POLY_DR_COEFF
            * delta
            * t_val
            * s
            * (1.0 + 2.0 * r)
            * (1.0 + WAVE125_B1POLY_P4_DERIV_COEFF * gam_h * s2)
        ).astype(q_blk.dtype)
        dk_step = jnp.matmul(dr.T, q_blk, preferred_element_type=jnp.float32, precision=prec)
        return dk_acc + dk_step, dv_acc + dv_step

    init_kv = (jnp.zeros((bn, d_real), dtype=jnp.float32), jnp.zeros((bn, d_real), dtype=jnp.float32))
    dk_out, dv_out = jax.lax.fori_loop(lo_m, hi_m, loop_q, init_kv)
    dkv_ref[0, :, :] = jnp.concatenate((dk_out.astype(dkv_ref.dtype), dv_out.astype(dkv_ref.dtype)), axis=-1)


def _w125_b1poly_call_fwd(
    q_3d: Any, k_3d: Any, v_3d: Any, doc_3d: Any, hparam_3d: Any, meta: tuple[int, int, int, int, int, int, float, int]
) -> tuple[Any, Any]:
    _, n_heads, bm, bn, win, valid_t, eps, has_doc = meta
    bh, t_pad, d_real = q_3d.shape
    return pl.pallas_call(
        partial(_pallas_w125_b1poly_fwd_kernel, meta=(bm, bn, win, valid_t, float(eps), d_real, has_doc)),
        out_shape=[jax.ShapeDtypeStruct((bh, t_pad, d_real), q_3d.dtype), jax.ShapeDtypeStruct((bh, t_pad, 1), jnp.float32)],
        grid=(bh, t_pad // bm),
        in_specs=[
            pl.BlockSpec((1, bm, d_real), lambda bi, m: (bi, m, 0)),
            pl.BlockSpec((1, t_pad, d_real), lambda bi, m: (bi, 0, 0)),
            pl.BlockSpec((1, t_pad, d_real), lambda bi, m: (bi, 0, 0)),
            pl.BlockSpec((1, t_pad, 1), lambda bi, m: ((bi // n_heads) * has_doc, 0, 0)),
            pl.BlockSpec((1, 1, 2), lambda bi, m: (bi % n_heads, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((1, bm, d_real), lambda bi, m: (bi, m, 0)),
            pl.BlockSpec((1, bm, 1), lambda bi, m: (bi, m, 0)),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
    )(q_3d, k_3d, v_3d, doc_3d, hparam_3d)


def _w125_b1poly_call_bwd(
    saved: tuple[Any, ...], go_3d: Any, meta: tuple[int, int, int, int, int, int, float, int]
) -> tuple[Any, Any, Any, Any]:
    q_3d, k_3d, v_3d, out_3d, denom, doc_3d, hparam_3d = saved
    bsz, n_heads, bm, bn, win, valid_t, eps, has_doc = meta
    bh, t_pad, d_real = q_3d.shape
    num_q, num_k = t_pad // bm, t_pad // bn
    unclamped = denom > jnp.asarray(float(eps), dtype=jnp.float32)
    dot_gw = jnp.where(unclamped, jnp.sum(go_3d.astype(jnp.float32) * out_3d.astype(jnp.float32), axis=-1, keepdims=True), 0.0)
    aux_3d = jnp.concatenate((denom, dot_gw), axis=-1)
    t_valid = (jnp.arange(t_pad, dtype=jnp.int32) < valid_t)[None, :, None]
    d_vac_h = jnp.sum(jnp.where(t_valid & unclamped, -(dot_gw / denom), 0.0).reshape(bsz, n_heads, t_pad), axis=(0, 2))
    qgo_3d = jnp.concatenate((q_3d, go_3d.astype(q_3d.dtype)), axis=-1)
    kv_3d = jnp.concatenate((k_3d, v_3d.astype(k_3d.dtype)), axis=-1)
    cparams = pltpu.CompilerParams(dimension_semantics=("parallel", "parallel"))

    dq_3d, dgam_rows = pl.pallas_call(
        partial(_pallas_w125_b1poly_bwd_dq_kernel, meta=(bm, bn, win, valid_t, d_real, has_doc)),
        out_shape=[jax.ShapeDtypeStruct((bh, t_pad, d_real), q_3d.dtype), jax.ShapeDtypeStruct((bh, t_pad, 1), jnp.float32)],
        grid=(bh, num_q),
        in_specs=[
            pl.BlockSpec((1, bm, 2 * d_real), lambda bi, m: (bi, m, 0)),
            pl.BlockSpec((1, t_pad, 2 * d_real), lambda bi, m: (bi, 0, 0)),
            pl.BlockSpec((1, t_pad, 1), lambda bi, m: ((bi // n_heads) * has_doc, 0, 0)),
            pl.BlockSpec((1, bm, 2), lambda bi, m: (bi, m, 0)),
            pl.BlockSpec((1, 1, 2), lambda bi, m: (bi % n_heads, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((1, bm, d_real), lambda bi, m: (bi, m, 0)),
            pl.BlockSpec((1, bm, 1), lambda bi, m: (bi, m, 0)),
        ],
        compiler_params=cparams,
    )(qgo_3d, kv_3d, doc_3d, aux_3d, hparam_3d)
    d_gam_h = jnp.sum(jnp.where(t_valid, dgam_rows, 0.0).reshape(bsz, n_heads, t_pad), axis=(0, 2))

    dkv_3d = pl.pallas_call(
        partial(_pallas_w125_b1poly_bwd_dkv_kernel, meta=(bm, bn, win, valid_t, num_q, d_real, has_doc)),
        out_shape=jax.ShapeDtypeStruct((bh, t_pad, 2 * d_real), k_3d.dtype),
        grid=(bh, num_k),
        in_specs=[
            pl.BlockSpec((1, t_pad, 2 * d_real), lambda bi, n: (bi, 0, 0)),
            pl.BlockSpec((1, bn, 2 * d_real), lambda bi, n: (bi, n, 0)),
            pl.BlockSpec((1, t_pad, 1), lambda bi, n: ((bi // n_heads) * has_doc, 0, 0)),
            pl.BlockSpec((1, t_pad, 2), lambda bi, n: (bi, 0, 0)),
            pl.BlockSpec((1, 1, 2), lambda bi, n: (bi % n_heads, 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, bn, 2 * d_real), lambda bi, n: (bi, n, 0)),
        compiler_params=cparams,
    )(qgo_3d, kv_3d, doc_3d, aux_3d, hparam_3d)
    return dq_3d, dkv_3d[:, :, :d_real], dkv_3d[:, :, d_real:], jnp.stack((d_vac_h, d_gam_h), axis=-1)[:, None, :]


def _make_w125_b1poly_custom_vjp(meta: tuple[int, int, int, int, int, int, float, int]) -> Any:
    @jax.custom_vjp
    def _fn(q_3d: Any, k_3d: Any, v_3d: Any, doc_3d: Any, hparam_3d: Any) -> Any:
        out_3d, _ = _w125_b1poly_call_fwd(q_3d, k_3d, v_3d, doc_3d, hparam_3d, meta)
        return out_3d

    def _fwd(q_3d: Any, k_3d: Any, v_3d: Any, doc_3d: Any, hparam_3d: Any) -> tuple[Any, tuple[Any, ...]]:
        out_3d, denom = _w125_b1poly_call_fwd(q_3d, k_3d, v_3d, doc_3d, hparam_3d, meta)
        return out_3d, (q_3d, k_3d, v_3d, out_3d, denom, doc_3d, hparam_3d)

    def _bwd(saved: tuple[Any, ...], go_3d: Any) -> tuple[Any, Any, Any, None, Any]:
        dq_3d, dk_3d, dv_3d, d_hp = _w125_b1poly_call_bwd(saved, go_3d, meta)
        return dq_3d, dk_3d, dv_3d, None, d_hp

    _fn.defvjp(_fwd, _bwd)
    return _fn


def wave125_pallas_b1poly_flash_attention(
    q: Any,
    k: Any,
    v: Any,
    cfg: Wave125B1PolyAttnConfig,
    aux: tuple[Any, Any, Any] = (None, None, None),
) -> Any:
    """TPU Mosaic Pallas `B1-poly` single-matmul real attention (`5` args <= 8; falls back to JAX ref off-TPU)."""
    if not HAS_JAX:
        raise RuntimeError("JAX is required to execute Wave 125 JAX/Pallas attention.")
    bsz, n_heads, seq_t, d_real = q.shape
    if not can_use_wave125_pallas_b1poly(d_real, q.dtype, cfg.use_pallas):
        return wave125_jax_ref_b1poly_attention(q, k, v, cfg, aux)

    doc_ids, vac_floor, gamma_h = aux
    bm = min(int(cfg.block_q), max(8, 1 << (int(seq_t).bit_length() - 1)))
    bn = min(int(cfg.block_k), max(8, 1 << (int(seq_t).bit_length() - 1)))
    bm = max(8, (bm // 8) * 8)
    bn = max(8, (bn // 8) * 8)
    lcm = max(bm, bn)
    pad_t = (lcm - (seq_t % lcm)) % lcm
    t_pad = seq_t + pad_t
    q_3d = q.reshape(bsz * n_heads, seq_t, d_real)
    k_3d = k.reshape(bsz * n_heads, seq_t, d_real)
    v_3d = v.reshape(bsz * n_heads, seq_t, d_real)
    if pad_t > 0:
        q_3d = jnp.pad(q_3d, ((0, 0), (0, pad_t), (0, 0)))
        k_3d = jnp.pad(k_3d, ((0, 0), (0, pad_t), (0, 0)))
        v_3d = jnp.pad(v_3d, ((0, 0), (0, pad_t), (0, 0)))
    has_doc = 1 if doc_ids is not None else 0
    if doc_ids is not None:
        doc_p = jnp.pad(doc_ids.astype(jnp.int32), ((0, 0), (0, pad_t)), constant_values=-1)
        doc_3d = doc_p[:, :, None]
    else:
        doc_3d = jnp.zeros((1, t_pad, 1), dtype=jnp.int32)
    vac_v = (
        jnp.full((n_heads,), float(cfg.vac_eps), dtype=jnp.float32)
        if vac_floor is None
        else jnp.broadcast_to(jnp.asarray(vac_floor, dtype=jnp.float32).reshape(-1), (n_heads,))
    )
    gam_v = (
        jnp.zeros((n_heads,), dtype=jnp.float32)
        if gamma_h is None
        else jnp.broadcast_to(jnp.asarray(gamma_h, dtype=jnp.float32).reshape(-1), (n_heads,))
    )
    hparam_3d = jnp.stack((vac_v, gam_v), axis=-1)[:, None, :]
    meta = (bsz, n_heads, bm, bn, int(cfg.window_size), int(seq_t), float(cfg.vac_eps), has_doc)
    out_3d = _make_w125_b1poly_custom_vjp(meta)(q_3d, k_3d, v_3d, doc_3d, hparam_3d)
    return out_3d[:, :seq_t, :].reshape(bsz, n_heads, seq_t, d_real)


def wave125_torch_b1poly_kv_cached_attention(
    q: Tensor,
    k_full: Tensor,
    v_full: Tensor,
    aux: tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None],
    meta: tuple[int, float, int] = (0, WAVE125_B1POLY_EPS, WAVE125_B1POLY_TORCH_Q_CHUNK),
) -> Tensor:
    """PyTorch query-chunked `B1-poly` real attention supporting both `baseline` (`T_k == T_q`) and `P4` KV carry (`5` args)."""
    doc_q, doc_k, vac_floor, gamma_h = aux
    win, eps, q_chunk = int(meta[0]), float(meta[1]), max(1, int(meta[2]))
    _, n_heads, t_q, _ = q.shape
    t_k = int(k_full.size(2))
    k_offset = t_k - t_q
    dev, work_dt = q.device, q.dtype
    vac_t = (
        torch.full((1, n_heads, 1, 1), eps, device=dev, dtype=torch.float32)
        if vac_floor is None
        else vac_floor.float().reshape(-1).expand(n_heads).view(1, n_heads, 1, 1)
    )
    gam_t = (
        torch.zeros((1, n_heads, 1, 1), device=dev, dtype=torch.float32)
        if gamma_h is None
        else gamma_h.float().reshape(-1).expand(n_heads).view(1, n_heads, 1, 1)
    )
    k_pos_all = torch.arange(t_k, device=dev, dtype=torch.int32)
    out_chunks: list[Tensor] = []
    for q0 in range(0, t_q, q_chunk):
        q1 = min(t_q, q0 + q_chunk)
        q_abs_0, q_abs_1 = k_offset + q0, k_offset + q1
        k_lo = 0 if win <= 0 else max(0, q_abs_0 - win + 1)
        r = torch.matmul(q[:, :, q0:q1, :].float(), k_full[:, :, k_lo:q_abs_1, :].float().transpose(-1, -2))
        t_val = WAVE125_B1POLY_HALF_COEFF * r * (1.0 + r)
        s = t_val * t_val
        s2 = s * s
        poly_w = s2 + gam_t * (s2 * s2)
        q_pos = torch.arange(q_abs_0, q_abs_1, device=dev, dtype=torch.int32).view(1, 1, q1 - q0, 1)
        k_pos = k_pos_all[k_lo:q_abs_1].view(1, 1, 1, q_abs_1 - k_lo)
        valid = k_pos <= q_pos
        if win > 0:
            valid = valid & ((q_pos - k_pos) < win)
        if doc_q is not None and doc_k is not None:
            valid = valid & (doc_q[:, None, q0:q1, None] == doc_k[:, None, None, k_lo:q_abs_1])
        u = torch.where(valid, poly_w, torch.zeros_like(poly_w))
        denom = torch.clamp(u.sum(dim=-1, keepdim=True) + vac_t, min=eps)
        w = (u / denom).to(work_dt)
        out_chunks.append(torch.matmul(w, v_full[:, :, k_lo:q_abs_1, :]).to(work_dt))
    return out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=2)


__all__ = [
    "WAVE125_B1POLY_BLOCK_K",
    "WAVE125_B1POLY_BLOCK_Q",
    "WAVE125_B1POLY_DR_COEFF",
    "WAVE125_B1POLY_EPS",
    "WAVE125_B1POLY_HALF_COEFF",
    "WAVE125_B1POLY_P4_DERIV_COEFF",
    "WAVE125_B1POLY_TORCH_Q_CHUNK",
    "WAVE125_TPU_VREG_SUBLANE_MULTIPLE",
    "Wave125B1PolyAttnConfig",
    "can_use_wave125_pallas_b1poly",
    "wave125_jax_ref_b1poly_attention",
    "wave125_pallas_b1poly_flash_attention",
    "wave125_torch_b1poly_kv_cached_attention",
]
