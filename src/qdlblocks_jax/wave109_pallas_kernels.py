r"""Wave 109 Pure-Quantum JAX/Pallas & PyTorch Reference Kernels: `w(s) = s^2 + gamma_h * s^4` Born Attention.

When to Use This Building Block:
- Use `wave109_pallas_flash_born_attention`, `wave109_jax_ref_born_attention`, and
  `wave109_torch_ref_born_attention` in Wave 109 (`EXPERIMENT_PLAN_129.md`) to execute `<BOS>`-document-isolated
  sliding-window or global Born attention with optional learnable quartic sharpening
  $w_h(s) = s^2 + \gamma_h s^4$, where $s = |\langle k_j \mid q_i \rangle_{\mathbb{C}}|^2 \ge 0$ and
  $\gamma_h = g_{\text{raw}, h}^2 \ge 0$ is strictly non-negative by algebra (`0` `exp`/`relu`/`softplus`).
- Use `resolve_wave109_window_schedule` and `resolve_wave109_compact_wy_layers` for progressive
  `3:1` -> `1:1` global-layer schedules across `6L`/`8L`/`10L`/`12L` topologies.

Why It Was Built & Provenance (`Wave 109` / `EXPERIMENT_PLAN_129.md` / Rule 6):
- Leaves `wave103_pallas_kernels.py` untouched while:
  1. Adding per-head learnable quartic Born sharpening (`attn_mode="p2_p4"`, `g_raw=0.1` init so
     $\gamma_h = 0.01$ and Step-0 $\partial\mathcal{L}/\partial g_{\text{raw}} \ne 0$, avoiding the
     $g_{\text{raw}} = 0$ zero-gradient trap) with strict `float32` score & normalizer accumulation.
  2. Enforcing TPU Mosaic VREG alignment `(2 * d_h) % 128 == 0` in `can_use_wave109_pallas_attn`
     before dispatching Pallas kernels, preventing Mosaic crashes on non-128-aligned head dims
     (`n_heads=16` or `8` at `d_c=768`).
  3. Keeping every Pallas kernel and helper strictly `<= 8` arguments (Rule 2) and `0` forbidden ops.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import torch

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
# Synchronized with EXPERIMENT_PLAN_129.md Section 3
# ==============================================================================
WAVE109_BORN_EPS: float = 1.0e-6
WAVE109_BORN_BLOCK_Q: int = 256
WAVE109_BORN_BLOCK_K: int = 512
WAVE109_TPU_VREG_SUBLANE_MULTIPLE: int = 128
WAVE109_GAMMA_RAW_INIT: float = 0.1
WAVE109_ATTN_P2_SCALE_COEFF: float = 4.0
WAVE109_ATTN_P4_SCALE_COEFF: float = 2.0
WAVE109_VALID_ATTN_MODES: tuple[str, ...] = ("p2", "p2_p4")
WAVE109_VALID_WINDOW_PATTERNS: tuple[str, ...] = ("3:1", "1:1", "all_global")


@dataclass(frozen=True)
class Wave109BornAttnConfig:
    """Configuration for Wave 109 pure-quantum `s^2 + gamma_h * s^4` Born attention (`6` fields <= 8)."""

    window_size: int = 0
    vac_eps: float = WAVE109_BORN_EPS
    block_q: int = WAVE109_BORN_BLOCK_Q
    block_k: int = WAVE109_BORN_BLOCK_K
    use_pallas: bool = True
    attn_mode: str = "p2_p4"

    def __post_init__(self) -> None:
        if str(self.attn_mode) not in WAVE109_VALID_ATTN_MODES:
            raise ValueError(f"Unsupported attn_mode={self.attn_mode!r}; expected {WAVE109_VALID_ATTN_MODES}")


def resolve_wave109_window_schedule(
    num_layers: int, window_size: int, window_pattern: str = "3:1"
) -> tuple[int, ...]:
    """Resolve per-layer sliding-window schedule (`0` = global) for `3:1`, `1:1`, or `all_global`."""
    pat = str(window_pattern).strip().lower()
    if pat not in WAVE109_VALID_WINDOW_PATTERNS:
        raise ValueError(f"Unsupported window_pattern={window_pattern!r}")
    n_l, w_sz = int(num_layers), int(window_size)
    if pat == "all_global" or w_sz <= 0:
        return (0,) * n_l
    if pat == "1:1":
        return tuple(0 if (i % 2 == 1 or i == n_l - 1) else w_sz for i in range(n_l))
    return tuple(0 if (i % 4 == 3 or i == n_l - 1) else w_sz for i in range(n_l))


def resolve_wave109_compact_wy_layers(num_layers: int, window_pattern: str = "3:1") -> tuple[int, ...]:
    """Return layer indices holding `compact_wy` weights (always `3:1` anchors so PyTree stays invariant)."""
    n_l = int(num_layers)
    if str(window_pattern).strip().lower() == "all_global":
        return tuple(range(n_l))
    return tuple(i for i in range(n_l) if (i % 4 == 3 or i == n_l - 1))


def can_use_wave109_pallas_attn(d_h: int, dtype_obj: Any, use_pallas: bool = True) -> bool:
    """Enforce TPU availability and Mosaic `(2 * d_h) % 128 == 0` alignment guard."""
    if not bool(use_pallas) or not HAS_PALLAS_TPU:
        return False
    d2 = 2 * int(d_h)
    if d2 < WAVE109_TPU_VREG_SUBLANE_MULTIPLE or (d2 % WAVE109_TPU_VREG_SUBLANE_MULTIPLE) != 0:
        return False
    if HAS_JAX and dtype_obj == jnp.float64:
        return False
    return True


def _require_jax() -> None:
    if not HAS_JAX:
        raise RuntimeError("JAX is required to execute Wave 109 JAX/Pallas attention.")


def _nonneg_int(x: Any) -> Any:
    return jnp.where(x > 0, x, 0)


def _mm_prec(dt: Any) -> Any:
    return jax.lax.Precision.HIGHEST if dt == jnp.float32 else jax.lax.Precision.DEFAULT


def _resolve_head_gamma_jax(gamma_h: Any, n_heads: int, attn_mode: str) -> Any:
    """Return strictly non-negative `float32` `(n_heads,)` vector (`0` if `attn_mode == 'p2'`)."""
    if str(attn_mode) == "p2" or gamma_h is None:
        return jnp.zeros((n_heads,), dtype=jnp.float32)
    gf = jnp.asarray(gamma_h, dtype=jnp.float32).reshape(-1)
    if gf.size == 1:
        return jnp.broadcast_to(gf, (n_heads,))
    return gf


def wave109_jax_ref_born_attention(
    q_re: Any,
    q_im: Any,
    k_re: Any,
    k_im: Any,
    v_re: Any,
    v_im: Any,
    cfg: Wave109BornAttnConfig,
    aux: tuple[Any, Any, Any] = (None, None, None),
) -> tuple[Any, Any]:
    """Pure-JAX query-tiled reference `<BOS>`-isolated `w(s) = s^2 + gamma_h * s^4` attention (`8` args)."""
    _require_jax()
    doc_ids, vac_floor, gamma_h = aux
    _, n_heads, seq_t, _ = q_re.shape
    work_dt, acc_dt = q_re.dtype, jnp.float32
    win, eps = int(cfg.window_size), float(cfg.vac_eps)

    if vac_floor is None:
        vac_term = jnp.full((1, 1, 1, 1), eps, dtype=acc_dt)
    else:
        vf = jnp.asarray(vac_floor, dtype=acc_dt)
        vac_term = vf.reshape(1, n_heads, 1, 1) if vf.size == n_heads else vf.reshape(1, 1, 1, 1)

    gam_4d = _resolve_head_gamma_jax(gamma_h, n_heads, cfg.attn_mode).reshape(1, n_heads, 1, 1)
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

        c_re = jnp.matmul(qr_c, kr_t, preferred_element_type=acc_dt, precision=prec) + jnp.matmul(
            qi_c, ki_t, preferred_element_type=acc_dt, precision=prec
        )
        c_im = jnp.matmul(qi_c, kr_t, preferred_element_type=acc_dt, precision=prec) - jnp.matmul(
            qr_c, ki_t, preferred_element_type=acc_dt, precision=prec
        )
        mag_sq = c_re * c_re + c_im * c_im
        s2 = mag_sq * mag_sq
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
        out_re_list.append(jnp.matmul(w, vr_c, preferred_element_type=acc_dt, precision=prec).astype(work_dt))
        out_im_list.append(jnp.matmul(w, vi_c, preferred_element_type=acc_dt, precision=prec).astype(work_dt))

    if len(out_re_list) == 1:
        return out_re_list[0], out_im_list[0]
    return jnp.concatenate(out_re_list, axis=2), jnp.concatenate(out_im_list, axis=2)


def _pallas_w109_born_fwd_kernel(
    q_ref: Any,
    k_ref: Any,
    v_ref: Any,
    doc_ref: Any,
    hparam_ref: Any,
    o_ref: Any,
    denom_ref: Any,
    meta: tuple[int, int, int, int, float, int, int],
) -> None:
    """VMEM-tiled Pallas TPU forward kernel for `w(s) = s^2 + gamma_h * s^4` (`8` args <= 8)."""
    bm, bn, win, valid_t, eps, d_h, has_doc = meta
    m_blk = pl.program_id(1)
    q_ri = q_ref[0, :, :]
    q_rot = jnp.concatenate((q_ri[:, d_h:], -q_ri[:, :d_h]), axis=-1)
    doc_q = doc_ref[0, pl.ds(m_blk * bm, bm), :]
    vac_h = hparam_ref[0, 0, 0].astype(jnp.float32)
    gam_h = hparam_ref[0, 0, 1].astype(jnp.float32)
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
        s2 = mag_sq * mag_sq
        poly_w = s2 + gam_h * (s2 * s2)
        k_idx = k_start + jnp.arange(bn, dtype=jnp.int32)
        valid = (q_idx[:, None] < valid_t) & (k_idx[None, :] < valid_t) & (k_idx[None, :] <= q_idx[:, None])
        if win > 0:
            valid = valid & ((q_idx[:, None] - k_idx[None, :]) < win)
        if has_doc != 0:
            valid = valid & (doc_q == doc_ref[0, pl.ds(k_start, bn), :].T)
        u = jnp.where(valid, poly_w, 0.0)
        o_acc = o_acc + jnp.matmul(
            u.astype(v_ri.dtype), v_ri, preferred_element_type=jnp.float32, precision=_mm_prec(v_ri.dtype)
        )
        return o_acc, z_acc + jnp.sum(u, axis=-1, keepdims=True)

    init_acc = (jnp.zeros((bm, 2 * d_h), dtype=jnp.float32), jnp.zeros((bm, 1), dtype=jnp.float32))
    o_num, z_den = jax.lax.fori_loop(lo_n, hi_n, loop_kv, init_acc)
    denom = jnp.maximum(z_den + vac_h, eps)
    o_ref[0, :, :] = (o_num / denom).astype(o_ref.dtype)
    denom_ref[0, :, :] = denom


def _pallas_w109_born_bwd_dq_kernel(
    qgo_ref: Any,
    kv_ref: Any,
    doc_ref: Any,
    aux_ref: Any,
    hparam_ref: Any,
    dq_ref: Any,
    dgamma_row_ref: Any,
    meta: tuple[int, int, int, int, int, int],
) -> None:
    """Atomic-free Pallas TPU `dQ` + row-wise `d_gamma_h` backward kernel (`8` args <= 8)."""
    bm, bn, win, valid_t, d_h, has_doc = meta
    d2 = 2 * d_h
    m_blk = pl.program_id(1)
    qgo_blk, aux_q = qgo_ref[0, :, :], aux_ref[0, :, :]
    q_ri, go_ri = qgo_blk[:, :d2], qgo_blk[:, d2:]
    denom_q, dot_q = aux_q[:, :1], aux_q[:, 1:]
    gam_h = hparam_ref[0, 0, 1].astype(jnp.float32)
    q_rot = jnp.concatenate((q_ri[:, d_h:], -q_ri[:, :d_h]), axis=-1)
    doc_q = doc_ref[0, pl.ds(m_blk * bm, bm), :]
    q_idx = m_blk * bm + jnp.arange(bm, dtype=jnp.int32)
    lo_n = 0 if win <= 0 else _nonneg_int((m_blk * bm - win + 1) // bn)
    hi_n = (m_blk * bm + bm - 1) // bn + 1

    def loop_kv(n_blk: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        dq_acc, dgam_acc = carry
        k_start = n_blk * bn
        kv_blk = kv_ref[0, pl.ds(k_start, bn), :]
        k_ri, v_ri = kv_blk[:, :d2], kv_blk[:, d2:]
        prec = _mm_prec(q_ri.dtype)
        c_re = jnp.matmul(q_ri, k_ri.T, preferred_element_type=jnp.float32, precision=prec)
        c_im = jnp.matmul(q_rot, k_ri.T, preferred_element_type=jnp.float32, precision=prec)
        mag_sq = c_re * c_re + c_im * c_im
        s2 = mag_sq * mag_sq
        s4 = s2 * s2
        k_idx = k_start + jnp.arange(bn, dtype=jnp.int32)
        valid = (q_idx[:, None] < valid_t) & (k_idx[None, :] < valid_t) & (k_idx[None, :] <= q_idx[:, None])
        if win > 0:
            valid = valid & ((q_idx[:, None] - k_idx[None, :]) < win)
        if has_doc != 0:
            valid = valid & (doc_q == doc_ref[0, pl.ds(k_start, bn), :].T)
        dw = jnp.matmul(go_ri, v_ri.T, preferred_element_type=jnp.float32, precision=prec)
        delta = jnp.where(valid, (dw - dot_q) / denom_q, 0.0)
        dgam_acc = dgam_acc + jnp.sum(delta * s4, axis=-1, keepdims=True)
        scale = WAVE109_ATTN_P2_SCALE_COEFF * delta * mag_sq * (1.0 + WAVE109_ATTN_P4_SCALE_COEFF * gam_h * s2)
        dcre_w, dcim_w = (scale * c_re).astype(k_ri.dtype), (scale * c_im).astype(k_ri.dtype)
        k_rot = jnp.concatenate((-k_ri[:, d_h:], k_ri[:, :d_h]), axis=-1)
        dq_step = jnp.matmul(dcre_w, k_ri, preferred_element_type=jnp.float32, precision=prec) + jnp.matmul(
            dcim_w, k_rot, preferred_element_type=jnp.float32, precision=prec
        )
        return dq_acc + dq_step, dgam_acc

    init_b = (jnp.zeros((bm, d2), dtype=jnp.float32), jnp.zeros((bm, 1), dtype=jnp.float32))
    dq_out, dgam_row = jax.lax.fori_loop(lo_n, hi_n, loop_kv, init_b)
    dq_ref[0, :, :] = dq_out.astype(dq_ref.dtype)
    dgamma_row_ref[0, :, :] = dgam_row


def _pallas_w109_born_bwd_dkv_kernel(
    qgo_ref: Any,
    kv_ref: Any,
    doc_ref: Any,
    aux_ref: Any,
    hparam_ref: Any,
    dkv_ref: Any,
    meta: tuple[int, int, int, int, int, int, int],
) -> None:
    """Atomic-free Pallas TPU `dK/dV` backward kernel for `w(s) = s^2 + gamma_h * s^4` (`7` args <= 8)."""
    bm, bn, win, valid_t, num_q, d_h, has_doc = meta
    d2 = 2 * d_h
    n_blk = pl.program_id(1)
    kv_blk = kv_ref[0, :, :]
    k_ri, v_ri = kv_blk[:, :d2], kv_blk[:, d2:]
    k_rot = jnp.concatenate((-k_ri[:, d_h:], k_ri[:, :d_h]), axis=-1)
    doc_k = doc_ref[0, pl.ds(n_blk * bn, bn), :]
    gam_h = hparam_ref[0, 0, 1].astype(jnp.float32)
    k_idx = n_blk * bn + jnp.arange(bn, dtype=jnp.int32)
    lo_m = (n_blk * bn) // bm
    hi_m = num_q if win <= 0 else jnp.minimum(num_q, ((n_blk + 1) * bn + win - 2) // bm + 1)

    def loop_q(m_blk: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        dk_acc, dv_acc = carry
        m_start = m_blk * bm
        qgo_blk, aux_q = qgo_ref[0, pl.ds(m_start, bm), :], aux_ref[0, pl.ds(m_start, bm), :]
        q_ri, go_ri = qgo_blk[:, :d2], qgo_blk[:, d2:]
        denom_q, dot_q = aux_q[:, :1], aux_q[:, 1:]
        prec = _mm_prec(q_ri.dtype)
        c_re = jnp.matmul(q_ri, k_ri.T, preferred_element_type=jnp.float32, precision=prec)
        c_im = jnp.matmul(q_ri, k_rot.T, preferred_element_type=jnp.float32, precision=prec)
        mag_sq = c_re * c_re + c_im * c_im
        s2 = mag_sq * mag_sq
        q_idx = m_start + jnp.arange(bm, dtype=jnp.int32)
        valid = (q_idx[:, None] < valid_t) & (k_idx[None, :] < valid_t) & (k_idx[None, :] <= q_idx[:, None])
        if win > 0:
            valid = valid & ((q_idx[:, None] - k_idx[None, :]) < win)
        if has_doc != 0:
            valid = valid & (doc_ref[0, pl.ds(m_start, bm), :] == doc_k.T)
        w = jnp.where(valid, s2 + gam_h * (s2 * s2), 0.0) / denom_q
        dv_step = jnp.matmul(w.T.astype(go_ri.dtype), go_ri, preferred_element_type=jnp.float32, precision=prec)
        dw = jnp.matmul(go_ri, v_ri.T, preferred_element_type=jnp.float32, precision=prec)
        delta = jnp.where(valid, (dw - dot_q) / denom_q, 0.0)
        scale = WAVE109_ATTN_P2_SCALE_COEFF * delta * mag_sq * (1.0 + WAVE109_ATTN_P4_SCALE_COEFF * gam_h * s2)
        dcre_w, dcim_w = (scale * c_re).astype(q_ri.dtype), (scale * c_im).astype(q_ri.dtype)
        q_rot = jnp.concatenate((q_ri[:, d_h:], -q_ri[:, :d_h]), axis=-1)
        dk_step = jnp.matmul(dcre_w.T, q_ri, preferred_element_type=jnp.float32, precision=prec) + jnp.matmul(
            dcim_w.T, q_rot, preferred_element_type=jnp.float32, precision=prec
        )
        return dk_acc + dk_step, dv_acc + dv_step

    init_kv = (jnp.zeros((bn, d2), dtype=jnp.float32), jnp.zeros((bn, d2), dtype=jnp.float32))
    dk_out, dv_out = jax.lax.fori_loop(lo_m, hi_m, loop_q, init_kv)
    dkv_ref[0, :, :] = jnp.concatenate((dk_out.astype(dkv_ref.dtype), dv_out.astype(dkv_ref.dtype)), axis=-1)


def _w109_born_call_pallas_fwd(
    q_ri: Any,
    k_ri: Any,
    v_ri: Any,
    doc_3d: Any,
    hparam_3d: Any,
    meta: tuple[int, int, int, int, int, int, float, int],
) -> tuple[Any, Any]:
    _, n_heads, bm, bn, win, valid_t, eps, has_doc = meta
    bh, t_pad, d2 = q_ri.shape
    return pl.pallas_call(
        partial(_pallas_w109_born_fwd_kernel, meta=(bm, bn, win, valid_t, float(eps), d2 // 2, has_doc)),
        out_shape=[jax.ShapeDtypeStruct((bh, t_pad, d2), q_ri.dtype), jax.ShapeDtypeStruct((bh, t_pad, 1), jnp.float32)],
        grid=(bh, t_pad // bm),
        in_specs=[
            pl.BlockSpec((1, bm, d2), lambda bi, m: (bi, m, 0)),
            pl.BlockSpec((1, t_pad, d2), lambda bi, m: (bi, 0, 0)),
            pl.BlockSpec((1, t_pad, d2), lambda bi, m: (bi, 0, 0)),
            pl.BlockSpec((1, t_pad, 1), lambda bi, m: ((bi // n_heads) * has_doc, 0, 0)),
            pl.BlockSpec((1, 1, 2), lambda bi, m: (bi % n_heads, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((1, bm, d2), lambda bi, m: (bi, m, 0)),
            pl.BlockSpec((1, bm, 1), lambda bi, m: (bi, m, 0)),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
    )(q_ri, k_ri, v_ri, doc_3d, hparam_3d)


def _w109_born_call_pallas_bwd(
    saved: tuple[Any, ...], go_ri: Any, meta: tuple[int, int, int, int, int, int, float, int]
) -> tuple[Any, Any, Any, Any]:
    q_ri, k_ri, v_ri, out_ri, denom, doc_3d, hparam_3d = saved
    bsz, n_heads, bm, bn, win, valid_t, eps, has_doc = meta
    bh, t_pad, d2 = q_ri.shape
    d_h, num_q, num_k = d2 // 2, t_pad // bm, t_pad // bn
    unclamped = denom > jnp.asarray(float(eps), dtype=jnp.float32)
    dot_gw = jnp.where(
        unclamped, jnp.sum(go_ri.astype(jnp.float32) * out_ri.astype(jnp.float32), axis=-1, keepdims=True), 0.0
    )
    aux_3d = jnp.concatenate((denom, dot_gw), axis=-1)
    t_valid = (jnp.arange(t_pad, dtype=jnp.int32) < valid_t)[None, :, None]
    d_vac_h = jnp.sum(jnp.where(t_valid & unclamped, -(dot_gw / denom), 0.0).reshape(bsz, n_heads, t_pad), axis=(0, 2))
    qgo_ri = jnp.concatenate((q_ri, go_ri.astype(q_ri.dtype)), axis=-1)
    kv_ri = jnp.concatenate((k_ri, v_ri.astype(k_ri.dtype)), axis=-1)
    cparams = pltpu.CompilerParams(dimension_semantics=("parallel", "parallel"))

    dq_ri, dgam_rows = pl.pallas_call(
        partial(_pallas_w109_born_bwd_dq_kernel, meta=(bm, bn, win, valid_t, d_h, has_doc)),
        out_shape=[jax.ShapeDtypeStruct((bh, t_pad, d2), q_ri.dtype), jax.ShapeDtypeStruct((bh, t_pad, 1), jnp.float32)],
        grid=(bh, num_q),
        in_specs=[
            pl.BlockSpec((1, bm, 2 * d2), lambda bi, m: (bi, m, 0)),
            pl.BlockSpec((1, t_pad, 2 * d2), lambda bi, m: (bi, 0, 0)),
            pl.BlockSpec((1, t_pad, 1), lambda bi, m: ((bi // n_heads) * has_doc, 0, 0)),
            pl.BlockSpec((1, bm, 2), lambda bi, m: (bi, m, 0)),
            pl.BlockSpec((1, 1, 2), lambda bi, m: (bi % n_heads, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((1, bm, d2), lambda bi, m: (bi, m, 0)),
            pl.BlockSpec((1, bm, 1), lambda bi, m: (bi, m, 0)),
        ],
        compiler_params=cparams,
    )(qgo_ri, kv_ri, doc_3d, aux_3d, hparam_3d)

    dkv_ri = pl.pallas_call(
        partial(_pallas_w109_born_bwd_dkv_kernel, meta=(bm, bn, win, valid_t, num_q, d_h, has_doc)),
        out_shape=jax.ShapeDtypeStruct((bh, t_pad, 2 * d2), k_ri.dtype),
        grid=(bh, num_k),
        in_specs=[
            pl.BlockSpec((1, t_pad, 2 * d2), lambda bi, n: (bi, 0, 0)),
            pl.BlockSpec((1, bn, 2 * d2), lambda bi, n: (bi, n, 0)),
            pl.BlockSpec((1, t_pad, 1), lambda bi, n: ((bi // n_heads) * has_doc, 0, 0)),
            pl.BlockSpec((1, t_pad, 2), lambda bi, n: (bi, 0, 0)),
            pl.BlockSpec((1, 1, 2), lambda bi, n: (bi % n_heads, 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, bn, 2 * d2), lambda bi, n: (bi, n, 0)),
        compiler_params=cparams,
    )(qgo_ri, kv_ri, doc_3d, aux_3d, hparam_3d)

    d_gam_h = jnp.sum(jnp.where(t_valid, dgam_rows, 0.0).reshape(bsz, n_heads, t_pad), axis=(0, 2))
    d_hparam = jnp.stack((d_vac_h, d_gam_h), axis=-1).reshape(n_heads, 1, 2)
    return dq_ri, dkv_ri[:, :, :d2], dkv_ri[:, :, d2:], d_hparam


if HAS_JAX:

    @partial(jax.custom_vjp, nondiff_argnums=(5,))
    def _pallas_w109_born_packed_fn(
        q_ri: Any, k_ri: Any, v_ri: Any, doc_3d: Any, hparam_3d: Any, meta: tuple[Any, ...]
    ) -> Any:
        out_ri, _ = _w109_born_call_pallas_fwd(q_ri, k_ri, v_ri, doc_3d, hparam_3d, meta)
        return out_ri

    def _pallas_w109_born_fwd_vjp(
        q_ri: Any, k_ri: Any, v_ri: Any, doc_3d: Any, hparam_3d: Any, meta: tuple[Any, ...]
    ) -> tuple[Any, tuple[Any, ...]]:
        out_ri, denom = _w109_born_call_pallas_fwd(q_ri, k_ri, v_ri, doc_3d, hparam_3d, meta)
        return out_ri, (q_ri, k_ri, v_ri, out_ri, denom, doc_3d, hparam_3d)

    def _pallas_w109_born_bwd_vjp(
        meta: tuple[Any, ...], res: tuple[Any, ...], go_ri: Any
    ) -> tuple[Any, Any, Any, None, Any]:
        dq_ri, dk_ri, dv_ri, d_hparam = _w109_born_call_pallas_bwd(res, go_ri, meta)
        return dq_ri, dk_ri, dv_ri, None, d_hparam

    _pallas_w109_born_packed_fn.defvjp(_pallas_w109_born_fwd_vjp, _pallas_w109_born_bwd_vjp)


def wave109_pallas_flash_born_attention(
    q_re: Any,
    q_im: Any,
    k_re: Any,
    k_im: Any,
    v_re: Any,
    v_im: Any,
    cfg: Wave109BornAttnConfig,
    aux: tuple[Any, Any, Any] = (None, None, None),
) -> tuple[Any, Any]:
    """VMEM-tiled Pallas TPU `<BOS>`-isolated `w(s) = s^2 + gamma_h * s^4` attention (`8` args)."""
    _require_jax()
    doc_ids, vac_floor, gamma_h = aux
    bsz, n_heads, seq_t, d_h = q_re.shape
    if not can_use_wave109_pallas_attn(d_h, q_re.dtype, use_pallas=cfg.use_pallas):
        return wave109_jax_ref_born_attention(q_re, q_im, k_re, k_im, v_re, v_im, cfg, aux)

    bm = max(8, ((int(cfg.block_q) + 7) // 8) * 8)
    bn = max(8, ((int(cfg.block_k) + 7) // 8) * 8)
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

    vac_1d = (
        jnp.full((n_heads,), float(cfg.vac_eps), dtype=jnp.float32)
        if vac_floor is None
        else jnp.broadcast_to(jnp.asarray(vac_floor, dtype=jnp.float32).reshape(-1), (n_heads,))
    )
    gam_1d = _resolve_head_gamma_jax(gamma_h, n_heads, cfg.attn_mode)
    hparam_3d = jnp.stack((vac_1d, gam_1d), axis=-1).reshape(n_heads, 1, 2)
    meta = (bsz, n_heads, bm, bn, int(cfg.window_size), seq_t, float(cfg.vac_eps), has_doc)
    out_ri = _pallas_w109_born_packed_fn(q_ri, k_ri, v_ri, doc_3d, hparam_3d, meta)
    out_4d = out_ri[:, :seq_t, :].reshape(bsz, n_heads, seq_t, 2 * d_h)
    return out_4d[..., :d_h], out_4d[..., d_h:]


# ==============================================================================
# Pure-PyTorch Reference (`0`-Skip Local Parity & StrictQuantumDispatchMode)
# ==============================================================================
def wave109_torch_ref_born_attention(
    q_re: torch.Tensor,
    q_im: torch.Tensor,
    k_re: torch.Tensor,
    k_im: torch.Tensor,
    v_re: torch.Tensor,
    v_im: torch.Tensor,
    cfg: Wave109BornAttnConfig,
    aux: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] = (None, None, None),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch `float32`-accumulated `<BOS>`-isolated `w(s) = s^2 + gamma_h * s^4` attention (`8` args)."""
    doc_ids, vac_floor, gamma_raw = aux
    _, n_heads, seq_t, _ = q_re.shape
    work_dt = q_re.dtype
    eps = float(cfg.vac_eps)
    win = int(cfg.window_size)

    qr, qi = q_re.float(), q_im.float()
    kr_t, ki_t = k_re.float().transpose(-1, -2), k_im.float().transpose(-1, -2)
    vr, vi = v_re.float(), v_im.float()

    c_re = torch.matmul(qr, kr_t) + torch.matmul(qi, ki_t)
    c_im = torch.matmul(qi, kr_t) - torch.matmul(qr, ki_t)
    mag_sq = c_re.square() + c_im.square()
    s2 = mag_sq.square()

    if str(cfg.attn_mode) == "p2" or gamma_raw is None:
        gam_4d = mag_sq.new_zeros((1, n_heads, 1, 1))
    else:
        g_sq = gamma_raw.float().square()
        gam_4d = g_sq.reshape(1, n_heads, 1, 1) if g_sq.numel() == n_heads else g_sq.reshape(1, 1, 1, 1)

    poly_w = s2 + gam_4d * s2.square()
    pos = torch.arange(seq_t, device=q_re.device, dtype=torch.int64)
    valid = pos[None, :] <= pos[:, None]
    if win > 0:
        valid = valid & ((pos[:, None] - pos[None, :]) < win)
    valid_4d = valid.reshape(1, 1, seq_t, seq_t)
    if doc_ids is not None:
        valid_4d = valid_4d & (doc_ids[:, None, :, None] == doc_ids[:, None, None, :])

    u = torch.where(valid_4d, poly_w, poly_w.new_zeros(()))
    if vac_floor is None:
        vac_term = u.new_full((1, 1, 1, 1), eps)
    else:
        vf = vac_floor.float()
        vac_term = vf.reshape(1, n_heads, 1, 1) if vf.numel() == n_heads else vf.reshape(1, 1, 1, 1)

    denom_raw = u.sum(dim=-1, keepdim=True) + vac_term
    denom = torch.maximum(denom_raw, denom_raw.new_full((), eps))
    w = u / denom
    return torch.matmul(w, vr).to(work_dt), torch.matmul(w, vi).to(work_dt)


def compliance_g4_probe() -> dict[str, Any]:
    """Return a pure-quantum `poly_born` PyTorch probe for `verify_agent_compliance.py` G4."""
    torch.manual_seed(109)
    bsz, n_heads, seq_t, d_h = 1, 4, 8, 16
    q_re = torch.randn(bsz, n_heads, seq_t, d_h, dtype=torch.bfloat16, requires_grad=True)
    q_im = torch.randn(bsz, n_heads, seq_t, d_h, dtype=torch.bfloat16, requires_grad=True)
    k_re = torch.randn(bsz, n_heads, seq_t, d_h, dtype=torch.bfloat16, requires_grad=True)
    k_im = torch.randn(bsz, n_heads, seq_t, d_h, dtype=torch.bfloat16, requires_grad=True)
    v_re = torch.randn(bsz, n_heads, seq_t, d_h, dtype=torch.bfloat16, requires_grad=True)
    v_im = torch.randn(bsz, n_heads, seq_t, d_h, dtype=torch.bfloat16, requires_grad=True)
    g_raw = torch.full((n_heads,), WAVE109_GAMMA_RAW_INIT, dtype=torch.float32, requires_grad=True)
    cfg = Wave109BornAttnConfig(window_size=4, use_pallas=False, attn_mode="p2_p4")

    def _trunk_fn() -> tuple[torch.Tensor, torch.Tensor]:
        return wave109_torch_ref_born_attention(q_re, q_im, k_re, k_im, v_re, v_im, cfg, (None, None, g_raw))

    return {"trunk_fn": _trunk_fn, "poly_born": True}
