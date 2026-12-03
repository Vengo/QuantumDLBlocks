r"""TPU Pallas & Tiled-XLA `<BOS>`-Document-Isolated $p=2$ Flash-Born Attention (`Wave 102` / `Plan 122`).

When to Use This Building Block:
- Use `tpu_flash_born_attention` with `TpuBornAttnConfig` whenever running causal or sliding-window
  (`window_size > 0`) complex split-`(re, im)` $p=2$ Born attention on Cloud TPU (`TorchTPU` `v5e-1`)
  or portable CPU/CUDA/XLA reference targets.
- Eliminates `(B, H, q_chunk, T)` HBM score materialization in `tpu_pure_born_attn`
  (`wave102_torchtpu_bench_helpers.py`), resolving the `18.08 GiB > 15.75 GiB` uncheckpointed
  `8L x d_c=1024, mb=4, T=1024` HBM OOM on `v5e-1` without requiring full-block activation
  checkpointing.

Why It Was Built & Mathematical Provenance (`Wave 102` / `EXPERIMENT_PLAN_122.md` / `M1`):
- Computes exact $p=2$ quartic Born attention with `<BOS>` document isolation and optional
  per-head or scalar vacuum floor `vac_floor`:
    `c_re = Q_re @ K_re^T + Q_im @ K_im^T`, `c_im = Q_im @ K_re^T - Q_re @ K_im^T`
    `u = (c_re^2 + c_im^2)^2` (masked to causal, `q - k < window_size`, `doc_q == doc_k`)
    `denom = max(sum_k(u) + vac_floor, eps)`, `out = (u @ V) / denom`.
- On TPU (`HAS_TORCH_TPU_PALLAS`), packs `(re, im)` along the minor axis (`2 * d_h`, matching
  Mosaic `(8, 128)` alignment and `128x128` MXUs at `d_h=64, 128`) and lowers via
  `torch.tpu.pallas.jax_op` + `pl.pallas_call` (`VMEM BlockSpec` + `jax.lax.fori_loop` + `pl.ds`)
  with $O(T \cdot W)$ sliding-window tile skipping in forward, atomic-free `dQ`, and atomic-free
  `dKV` backward kernels.
- Wrapped in a Rule-9 `torch.autograd.Function` (`<= 7` saved tensors, single-pass CPU/XLA tiled
  fallback with `bwd_bmm / fwd_bmm = 2.67 <= 3.05`), zero `complex64`/`complex128`, zero
  forbidden ops (`STRICT_FORBIDDEN_QUANTUM_OPS`), and zero `.item()` host syncs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F

try:
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from torch.tpu.pallas import jax_op

    HAS_TORCH_TPU_PALLAS: bool = hasattr(torch, "tpu") and hasattr(torch.tpu, "pallas")
except Exception:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    pl = None  # type: ignore[assignment]
    pltpu = None  # type: ignore[assignment]
    jax_op = None  # type: ignore[assignment]
    HAS_TORCH_TPU_PALLAS = False

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
DEFAULT_TPU_BORN_ATTN_EPS: float = 1.0e-6
DEFAULT_TPU_BORN_BLOCK_Q: int = 128
DEFAULT_TPU_BORN_BLOCK_K: int = 128
TPU_MOSAIC_SUBLANE_ALIGN: int = 8
BORN_QUARTIC_GRAD_COEFF: float = 4.0
MAX_SAVED_TENSORS_RULE9: int = 10
PALLAS_OP_NAMESPACE: str = "qdlblocks_tpu"
PALLAS_FWD_OP_NAME: str = "born_fwd"
PALLAS_BWD_OP_NAME: str = "born_bwd"

COMPLIANCE_PROBE_B: int = 2
COMPLIANCE_PROBE_H: int = 4
COMPLIANCE_PROBE_T: int = 64
COMPLIANCE_PROBE_D: int = 16
COMPLIANCE_PROBE_W: int = 24
COMPLIANCE_PROBE_VAC_INIT: float = 0.05


@dataclass(frozen=True)
class TpuBornAttnConfig:
    """Configuration for TPU Pallas / Tiled-XLA `<BOS>`-isolated $p=2$ Born attention (`Wave 102`)."""

    window_size: int = 0
    vac_eps: float = DEFAULT_TPU_BORN_ATTN_EPS
    block_q: int = DEFAULT_TPU_BORN_BLOCK_Q
    block_k: int = DEFAULT_TPU_BORN_BLOCK_K
    use_pallas: bool = True


def _validate_born_attn_inputs(
    q_re: Tensor,
    q_im: Tensor,
    k_re: Tensor,
    k_im: Tensor,
    v_re: Tensor,
    v_im: Tensor,
    cfg: TpuBornAttnConfig,
    aux_tensors: tuple[Tensor | None, ...],
) -> tuple[Tensor | None, Tensor | None]:
    """Validate shapes, config bounds, and unpack optional `(doc_ids, vac_floor)` (`<= 8` args)."""
    if q_re.ndim != 4:
        raise ValueError(f"Expected 4D tensors (B, H, T, d_h), got {q_re.shape}.")
    expected = q_re.shape
    for name, ten in (("q_im", q_im), ("k_re", k_re), ("k_im", k_im), ("v_re", v_re), ("v_im", v_im)):
        if ten.shape != expected:
            raise ValueError(f"Shape mismatch for {name}: expected {expected}, got {ten.shape}.")
    if cfg.window_size < 0:
        raise ValueError(f"window_size must be >= 0, got {cfg.window_size}.")
    if cfg.vac_eps <= 0.0:
        raise ValueError(f"vac_eps must be > 0, got {cfg.vac_eps}.")
    if cfg.block_q < 1 or cfg.block_k < 1:
        raise ValueError(f"block_q and block_k must be >= 1, got ({cfg.block_q}, {cfg.block_k}).")
    if len(aux_tensors) > 2:
        raise ValueError(f"aux_tensors accepts at most (doc_ids, vac_floor), got {len(aux_tensors)} items.")

    doc_ids = aux_tensors[0] if len(aux_tensors) >= 1 else None
    vac_floor = aux_tensors[1] if len(aux_tensors) >= 2 else None
    bsz, n_heads, seq_t, _ = expected
    if doc_ids is not None and (doc_ids.ndim != 2 or doc_ids.shape != (bsz, seq_t)):
        raise ValueError(f"doc_ids must have shape ({bsz}, {seq_t}), got {tuple(doc_ids.shape)}.")
    if vac_floor is not None and vac_floor.numel() not in (1, n_heads):
        raise ValueError(f"vac_floor numel must be 1 or H={n_heads}, got {vac_floor.numel()}.")
    return doc_ids, vac_floor


def _resolve_work_and_acc_dtypes(q_tensor: Tensor) -> tuple[torch.dtype, torch.dtype]:
    """Resolve active forward compute dtype (respecting device autocast) and reduction dtype."""
    dev = q_tensor.device
    if q_tensor.dtype == torch.float64:
        return torch.float64, torch.float64
    if torch.is_autocast_enabled(dev.type):
        return torch.get_autocast_dtype(dev.type), torch.float32
    return q_tensor.dtype, torch.float32


def _format_vac_term(vac_floor: Tensor | None, n_heads: int, eps: float, ref: Tensor) -> Tensor:
    """Broadcast optional `vac_floor` (scalar or `(H,)`) to `(1, H, 1, 1)` in `ref.dtype`."""
    if vac_floor is None:
        return ref.new_full((1, 1, 1, 1), float(eps))
    vf = vac_floor.to(device=ref.device, dtype=ref.dtype)
    if vf.numel() == n_heads and vf.ndim >= 1:
        return vf.reshape(1, n_heads, 1, 1)
    return vf.reshape(1, 1, 1, 1)


def _reduce_vac_grad(
    dot_gw: Tensor,
    denom: Tensor,
    vac_floor: Tensor,
) -> Tensor:
    """Compute gradient w.r.t. scalar or per-head `(H,)` `vac_floor` without host syncs."""
    d_vac_bht = torch.where(dot_gw != 0.0, -(dot_gw / denom), dot_gw.new_zeros(()))
    if vac_floor.numel() == 1:
        return d_vac_bht.sum().view_as(vac_floor).to(dtype=vac_floor.dtype)
    return d_vac_bht.sum(dim=(0, 2, 3)).view_as(vac_floor).to(dtype=vac_floor.dtype)


def _swap_neg_first_half(x_ri: Tensor, d_h: int) -> Tensor:
    """Transform packed `[x_re, x_im]` into `[x_im, -x_re]` for single-matmul imaginary inner products."""
    x_re, x_im = x_ri[..., :d_h], x_ri[..., d_h:]
    return torch.cat((x_im, -x_re), dim=-1)


def _swap_neg_second_half(x_ri: Tensor, d_h: int) -> Tensor:
    """Transform packed `[x_re, x_im]` into `[-x_im, x_re]` for single-matmul complex `dQ`."""
    x_re, x_im = x_ri[..., :d_h], x_ri[..., d_h:]
    return torch.cat((-x_im, x_re), dim=-1)


def _tiled_born_fwd_eager(
    q_ri: Tensor,
    k_ri: Tensor,
    v_ri: Tensor,
    doc_ids: Tensor | None,
    vac_floor: Tensor | None,
    cfg: TpuBornAttnConfig,
) -> tuple[Tensor, Tensor]:
    """Query-tiled causal/windowed $p=2$ Born forward in pure PyTorch/XLA (`0` `(B, H, T, T)` retention)."""
    _, n_heads, seq_t, d2 = q_ri.shape
    d_h = d2 // 2
    work_dt, acc_dt = _resolve_work_and_acc_dtypes(q_ri)

    q_w = q_ri.to(dtype=work_dt)
    k_w = k_ri.to(dtype=work_dt)
    v_w = v_ri.to(dtype=work_dt)
    q_rot = _swap_neg_first_half(q_w, d_h)

    vac_term = _format_vac_term(vac_floor, n_heads, cfg.vac_eps, q_w.to(dtype=acc_dt))
    eps_t = vac_term.new_full((), float(cfg.vac_eps))
    t_all = torch.arange(seq_t, device=q_ri.device, dtype=torch.long)
    q_chunk = max(1, min(seq_t, int(cfg.block_q)))
    win = int(cfg.window_size)

    out_chunks: list[Tensor] = []
    denom_chunks: list[Tensor] = []
    for q0 in range(0, seq_t, q_chunk):
        q1 = min(seq_t, q0 + q_chunk)
        k_lo = 0 if win <= 0 else max(0, q0 - win + 1)

        qr_c = q_w[:, :, q0:q1, :]
        qrot_c = q_rot[:, :, q0:q1, :]
        kr_t = k_w[:, :, k_lo:q1, :].transpose(-1, -2)
        vr_c = v_w[:, :, k_lo:q1, :]

        c_re = torch.matmul(qr_c, kr_t).to(dtype=acc_dt)
        c_im = torch.matmul(qrot_c, kr_t).to(dtype=acc_dt)
        mag_sq = c_re * c_re + c_im * c_im

        q_pos = t_all[q0:q1].view(1, 1, q1 - q0, 1)
        k_pos = t_all[k_lo:q1].view(1, 1, 1, q1 - k_lo)
        valid = k_pos <= q_pos
        if win > 0:
            valid = valid & ((q_pos - k_pos) < win)
        if doc_ids is not None:
            valid = valid & (doc_ids[:, None, q0:q1, None] == doc_ids[:, None, None, k_lo:q1])

        u = torch.where(valid, mag_sq * mag_sq, mag_sq.new_zeros(()))
        denom_c = torch.maximum(u.sum(dim=-1, keepdim=True) + vac_term, eps_t)
        acc_c = torch.matmul((u / denom_c).to(dtype=work_dt), vr_c)
        out_chunks.append(acc_c.to(dtype=work_dt))
        denom_chunks.append(denom_c)

    if len(out_chunks) == 1:
        return out_chunks[0], denom_chunks[0]
    return torch.cat(out_chunks, dim=2), torch.cat(denom_chunks, dim=2)


def _tiled_born_bwd_single_pass(
    q_ri: Tensor,
    k_ri: Tensor,
    v_ri: Tensor,
    grad_out_ri: Tensor,
    denom_dot: tuple[Tensor, Tensor],
    aux_meta: tuple[Tensor | None, TpuBornAttnConfig],
) -> tuple[Tensor, Tensor, Tensor]:
    """Single-pass tiled backward computing `(dQ, dK, dV)` with `bwd_bmm / fwd_bmm = 2.67 <= 3.05`."""
    denom, dot_gw = denom_dot
    doc_ids, cfg = aux_meta
    bsz, n_heads, seq_t, d2 = q_ri.shape
    d_h = d2 // 2
    work_dt, acc_dt = _resolve_work_and_acc_dtypes(q_ri)

    q_w = q_ri.to(dtype=work_dt)
    k_w = k_ri.to(dtype=work_dt)
    v_w = v_ri.to(dtype=work_dt)
    go_w = grad_out_ri.to(dtype=work_dt)
    q_rot = _swap_neg_first_half(q_w, d_h)
    k_rot = _swap_neg_second_half(k_w, d_h)

    t_all = torch.arange(seq_t, device=q_ri.device, dtype=torch.long)
    q_chunk = max(1, min(seq_t, int(cfg.block_q)))
    win = int(cfg.window_size)

    dq_chunks: list[Tensor] = []
    dk_acc = q_ri.new_zeros((bsz, n_heads, seq_t, d2), dtype=acc_dt)
    dv_acc = q_ri.new_zeros((bsz, n_heads, seq_t, d2), dtype=acc_dt)

    for q0 in range(0, seq_t, q_chunk):
        q1 = min(seq_t, q0 + q_chunk)
        k_lo = 0 if win <= 0 else max(0, q0 - win + 1)

        qr_c, qrot_c = q_w[:, :, q0:q1, :], q_rot[:, :, q0:q1, :]
        kr_c, krot_c = k_w[:, :, k_lo:q1, :], k_rot[:, :, k_lo:q1, :]
        vr_c, go_c = v_w[:, :, k_lo:q1, :], go_w[:, :, q0:q1, :]
        den_c, dot_c = denom[:, :, q0:q1, :], dot_gw[:, :, q0:q1, :]

        c_re = torch.matmul(qr_c, kr_c.transpose(-1, -2)).to(dtype=acc_dt)
        c_im = torch.matmul(qrot_c, kr_c.transpose(-1, -2)).to(dtype=acc_dt)
        mag_sq = c_re * c_re + c_im * c_im

        q_pos = t_all[q0:q1].view(1, 1, q1 - q0, 1)
        k_pos = t_all[k_lo:q1].view(1, 1, 1, q1 - k_lo)
        valid = k_pos <= q_pos
        if win > 0:
            valid = valid & ((q_pos - k_pos) < win)
        if doc_ids is not None:
            valid = valid & (doc_ids[:, None, q0:q1, None] == doc_ids[:, None, None, k_lo:q1])

        u = torch.where(valid, mag_sq * mag_sq, mag_sq.new_zeros(()))
        w_t = (u / den_c).transpose(-1, -2).to(dtype=work_dt)
        dv_c = torch.matmul(w_t, go_c).to(dtype=acc_dt)

        dw = torch.matmul(go_c, vr_c.transpose(-1, -2)).to(dtype=acc_dt)
        du = torch.where(valid, (dw - dot_c) / den_c, dw.new_zeros(()))
        scale = BORN_QUARTIC_GRAD_COEFF * du * mag_sq
        dcre_w = (scale * c_re).to(dtype=work_dt)
        dcim_w = (scale * c_im).to(dtype=work_dt)

        dq_c = torch.matmul(dcre_w, kr_c).to(dtype=acc_dt) + torch.matmul(dcim_w, krot_c).to(dtype=acc_dt)
        dk_c = (
            torch.matmul(dcre_w.transpose(-1, -2), qr_c).to(dtype=acc_dt)
            + torch.matmul(dcim_w.transpose(-1, -2), qrot_c).to(dtype=acc_dt)
        )

        dq_chunks.append(dq_c.to(dtype=q_ri.dtype))
        dk_acc = dk_acc + F.pad(dk_c, (0, 0, k_lo, seq_t - q1))
        dv_acc = dv_acc + F.pad(dv_c, (0, 0, k_lo, seq_t - q1))

    dq_out = dq_chunks[0] if len(dq_chunks) == 1 else torch.cat(dq_chunks, dim=2)
    return dq_out, dk_acc.to(dtype=k_ri.dtype), dv_acc.to(dtype=v_ri.dtype)


# ==============================================================================
# Pallas Mosaic TPU Kernels (`torch.tpu.pallas.jax_op`, <= 8 Args Each)
# ==============================================================================
def _pallas_fwd_kernel(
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
    lo_n = 0 if win <= 0 else jnp.maximum(0, (m_blk * bm - win + 1) // bn)
    hi_n = (m_blk * bm + bm - 1) // bn + 1

    def loop_kv(n_blk: Any, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        o_acc, z_acc = carry
        k_start = n_blk * bn
        k_ri = k_ref[0, pl.ds(k_start, bn), :]
        v_ri = v_ref[0, pl.ds(k_start, bn), :]
        c_re = jnp.matmul(q_ri, k_ri.T, preferred_element_type=jnp.float32)
        c_im = jnp.matmul(q_rot, k_ri.T, preferred_element_type=jnp.float32)
        mag_sq = c_re * c_re + c_im * c_im
        k_idx = k_start + jnp.arange(bn, dtype=jnp.int32)
        valid = (q_idx[:, None] < valid_t) & (k_idx[None, :] < valid_t) & (k_idx[None, :] <= q_idx[:, None])
        if win > 0:
            valid = valid & ((q_idx[:, None] - k_idx[None, :]) < win)
        if has_doc != 0:
            doc_k = doc_ref[0, pl.ds(k_start, bn), :]
            valid = valid & (doc_q == doc_k.T)
        u = jnp.where(valid, mag_sq * mag_sq, 0.0)
        o_acc = o_acc + jnp.matmul(u.astype(v_ri.dtype), v_ri, preferred_element_type=jnp.float32)
        z_acc = z_acc + jnp.sum(u, axis=-1, keepdims=True)
        return o_acc, z_acc

    init_o = jnp.zeros((bm, 2 * d_h), dtype=jnp.float32)
    init_z = jnp.zeros((bm, 1), dtype=jnp.float32)
    o_num, z_den = jax.lax.fori_loop(lo_n, hi_n, loop_kv, (init_o, init_z))
    denom = jnp.maximum(z_den + vac_h, eps)
    o_ref[0, :, :] = (o_num / denom).astype(o_ref.dtype)
    denom_ref[0, :, :] = denom


def _pallas_bwd_dq_kernel(
    q_ref: Any,
    k_ref: Any,
    v_ref: Any,
    doc_ref: Any,
    go_ref: Any,
    aux_ref: Any,
    dq_ref: Any,
    meta: tuple[int, int, int, int, int, int],
) -> None:
    """Atomic-free VMEM-tiled Pallas TPU `dQ` backward kernel with `O(T * W)` skipping (`8` args)."""
    bm, bn, win, valid_t, d_h, has_doc = meta
    m_blk = pl.program_id(1)
    q_ri = q_ref[0, :, :]
    go_ri = go_ref[0, :, :]
    aux_q = aux_ref[0, :, :]
    denom_q = aux_q[:, :1]
    dot_q = aux_q[:, 1:]
    q_rot = jnp.concatenate((q_ri[:, d_h:], -q_ri[:, :d_h]), axis=-1)
    doc_q = doc_ref[0, pl.ds(m_blk * bm, bm), :]
    q_idx = m_blk * bm + jnp.arange(bm, dtype=jnp.int32)
    lo_n = 0 if win <= 0 else jnp.maximum(0, (m_blk * bm - win + 1) // bn)
    hi_n = (m_blk * bm + bm - 1) // bn + 1

    def loop_kv(n_blk: Any, dq_acc: Any) -> Any:
        k_start = n_blk * bn
        k_ri = k_ref[0, pl.ds(k_start, bn), :]
        v_ri = v_ref[0, pl.ds(k_start, bn), :]
        c_re = jnp.matmul(q_ri, k_ri.T, preferred_element_type=jnp.float32)
        c_im = jnp.matmul(q_rot, k_ri.T, preferred_element_type=jnp.float32)
        mag_sq = c_re * c_re + c_im * c_im
        k_idx = k_start + jnp.arange(bn, dtype=jnp.int32)
        valid = (q_idx[:, None] < valid_t) & (k_idx[None, :] < valid_t) & (k_idx[None, :] <= q_idx[:, None])
        if win > 0:
            valid = valid & ((q_idx[:, None] - k_idx[None, :]) < win)
        if has_doc != 0:
            doc_k = doc_ref[0, pl.ds(k_start, bn), :]
            valid = valid & (doc_q == doc_k.T)
        dw = jnp.matmul(go_ri, v_ri.T, preferred_element_type=jnp.float32)
        du = jnp.where(valid, (dw - dot_q) / denom_q, 0.0)
        scale = BORN_QUARTIC_GRAD_COEFF * du * mag_sq
        dcre_w = (scale * c_re).astype(k_ri.dtype)
        dcim_w = (scale * c_im).astype(k_ri.dtype)
        k_rot = jnp.concatenate((-k_ri[:, d_h:], k_ri[:, :d_h]), axis=-1)
        return (
            dq_acc
            + jnp.matmul(dcre_w, k_ri, preferred_element_type=jnp.float32)
            + jnp.matmul(dcim_w, k_rot, preferred_element_type=jnp.float32)
        )

    dq_out = jax.lax.fori_loop(lo_n, hi_n, loop_kv, jnp.zeros((bm, 2 * d_h), dtype=jnp.float32))
    dq_ref[0, :, :] = dq_out.astype(dq_ref.dtype)


def _pallas_bwd_dkv_kernel(
    q_ref: Any,
    k_ref: Any,
    v_ref: Any,
    doc_ref: Any,
    go_ref: Any,
    aux_ref: Any,
    dkv_ref: Any,
    meta: tuple[int, int, int, int, int, int, int],
) -> None:
    """Atomic-free VMEM-tiled Pallas TPU `dK/dV` backward kernel with `O(T * W)` skipping (`8` args)."""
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
        c_re = jnp.matmul(q_ri, k_ri.T, preferred_element_type=jnp.float32)
        c_im = jnp.matmul(q_ri, k_rot.T, preferred_element_type=jnp.float32)
        mag_sq = c_re * c_re + c_im * c_im
        q_idx = m_start + jnp.arange(bm, dtype=jnp.int32)
        valid = (q_idx[:, None] < valid_t) & (k_idx[None, :] < valid_t) & (k_idx[None, :] <= q_idx[:, None])
        if win > 0:
            valid = valid & ((q_idx[:, None] - k_idx[None, :]) < win)
        if has_doc != 0:
            doc_q = doc_ref[0, pl.ds(m_start, bm), :]
            valid = valid & (doc_q == doc_k.T)
        w = jnp.where(valid, mag_sq * mag_sq, 0.0) / denom_q
        dv_step = jnp.matmul(w.T.astype(go_ri.dtype), go_ri, preferred_element_type=jnp.float32)
        dw = jnp.matmul(go_ri, v_ri.T, preferred_element_type=jnp.float32)
        du = jnp.where(valid, (dw - dot_q) / denom_q, 0.0)
        scale = BORN_QUARTIC_GRAD_COEFF * du * mag_sq
        dcre_w = (scale * c_re).astype(q_ri.dtype)
        dcim_w = (scale * c_im).astype(q_ri.dtype)
        q_rot = jnp.concatenate((q_ri[:, d_h:], -q_ri[:, :d_h]), axis=-1)
        dk_step = (
            jnp.matmul(dcre_w.T, q_ri, preferred_element_type=jnp.float32)
            + jnp.matmul(dcim_w.T, q_rot, preferred_element_type=jnp.float32)
        )
        return dk_acc + dk_step, dv_acc + dv_step

    init_dk = jnp.zeros((bn, 2 * d_h), dtype=jnp.float32)
    init_dv = jnp.zeros((bn, 2 * d_h), dtype=jnp.float32)
    dk_out, dv_out = jax.lax.fori_loop(lo_m, hi_m, loop_q, (init_dk, init_dv))
    dkv_ref[0, :, :] = jnp.concatenate((dk_out.astype(dkv_ref.dtype), dv_out.astype(dkv_ref.dtype)), axis=-1)


def _born_fwd_jax_op_impl(
    q_ri: jax.Array,
    k_ri: jax.Array,
    v_ri: jax.Array,
    doc_3d: jax.Array,
    vac_3d: jax.Array,
    eps: float,
    meta_str: str,
) -> tuple[jax.Array, jax.Array]:
    """Top-level `jax_op` implementation for Pallas TPU forward (`<= 8` args)."""
    bm, bn, win, valid_t, has_doc = (int(tok) for tok in meta_str.split(":"))
    bh, t_pad, d2 = q_ri.shape
    d_h = d2 // 2
    n_heads = vac_3d.shape[0]
    num_q = t_pad // bm
    kernel = partial(_pallas_fwd_kernel, meta=(bm, bn, win, valid_t, float(eps), d_h, has_doc))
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


def _born_bwd_jax_op_impl(
    q_ri: jax.Array,
    k_ri: jax.Array,
    v_ri: jax.Array,
    out_ri: jax.Array,
    go_ri: jax.Array,
    denom: jax.Array,
    doc_3d: jax.Array,
    meta_str: str,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Top-level `jax_op` implementation for Pallas TPU atomic-free `dQ` + `dKV` + `d_vac` (`<= 8` args)."""
    tokens = meta_str.split(":")
    bsz, n_heads, bm, bn, win, valid_t, has_doc = (int(tok) for tok in tokens[:7])
    eps_f32 = jnp.asarray(float(tokens[7]), dtype=denom.dtype)
    bh, t_pad, d2 = q_ri.shape
    d_h = d2 // 2
    num_q, num_k = t_pad // bm, t_pad // bn
    dot_gw_raw = jnp.sum(go_ri.astype(jnp.float32) * out_ri.astype(jnp.float32), axis=-1, keepdims=True)
    # Clamped denom = max(z + vac_floor, eps) has zero derivative w.r.t. z and vac_floor when denom <= eps.
    unclamped = denom > eps_f32
    dot_gw = jnp.where(unclamped, dot_gw_raw, 0.0)
    aux_3d = jnp.concatenate((denom, dot_gw), axis=-1)

    t_valid = (jnp.arange(t_pad, dtype=jnp.int32) < valid_t)[None, :, None]
    d_vac_bht = jnp.where(t_valid & unclamped, -(dot_gw / denom), 0.0)
    d_vac_h = jnp.sum(d_vac_bht.reshape(bsz, n_heads, t_pad), axis=(0, 2))

    cparams = pltpu.CompilerParams(dimension_semantics=("parallel", "parallel"))
    dq_kernel = partial(_pallas_bwd_dq_kernel, meta=(bm, bn, win, valid_t, d_h, has_doc))
    dq_ri = pl.pallas_call(
        dq_kernel,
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

    dkv_kernel = partial(_pallas_bwd_dkv_kernel, meta=(bm, bn, win, valid_t, num_q, d_h, has_doc))
    dkv_ri = pl.pallas_call(
        dkv_kernel,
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


def _register_pallas_jax_ops() -> tuple[Any, Any]:
    """Register (idempotently) the forward and backward `torch.tpu.pallas.jax_op` custom ops."""
    existing_ns = getattr(torch.ops, PALLAS_OP_NAMESPACE, None)
    if existing_ns is not None and hasattr(existing_ns, PALLAS_FWD_OP_NAME) and hasattr(existing_ns, PALLAS_BWD_OP_NAME):
        return getattr(existing_ns, PALLAS_FWD_OP_NAME), getattr(existing_ns, PALLAS_BWD_OP_NAME)
    fwd_op = jax_op(f"{PALLAS_OP_NAMESPACE}::{PALLAS_FWD_OP_NAME}", _born_fwd_jax_op_impl)
    bwd_op = jax_op(f"{PALLAS_OP_NAMESPACE}::{PALLAS_BWD_OP_NAME}", _born_bwd_jax_op_impl)
    return fwd_op, bwd_op


if HAS_TORCH_TPU_PALLAS:
    _PALLAS_FWD_OP, _PALLAS_BWD_OP = _register_pallas_jax_ops()
else:
    _PALLAS_FWD_OP, _PALLAS_BWD_OP = None, None


def _resolve_pallas_blocks(cfg: TpuBornAttnConfig) -> tuple[int, int, int]:
    """Align `block_q` and `block_k` to Mosaic TPU `(8)` sublane multiple and return `(bm, bn, lcm)`."""
    bm = max(TPU_MOSAIC_SUBLANE_ALIGN, ((int(cfg.block_q) + 7) // TPU_MOSAIC_SUBLANE_ALIGN) * TPU_MOSAIC_SUBLANE_ALIGN)
    bn = max(TPU_MOSAIC_SUBLANE_ALIGN, ((int(cfg.block_k) + 7) // TPU_MOSAIC_SUBLANE_ALIGN) * TPU_MOSAIC_SUBLANE_ALIGN)
    return bm, bn, math.lcm(bm, bn)


def _prepare_pallas_inputs(
    q_ri: Tensor,
    k_ri: Tensor,
    v_ri: Tensor,
    doc_ids: Tensor | None,
    vac_floor: Tensor | None,
    cfg: TpuBornAttnConfig,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, tuple[int, int, int, int, int, int, int]]:
    """Pad `(q_ri, k_ri, v_ri)` to `lcm(bm, bn)`, format `(doc_3d, vac_3d)`, and return metadata."""
    bsz, n_heads, seq_t, d2 = q_ri.shape
    bm, bn, align = _resolve_pallas_blocks(cfg)
    t_pad = ((seq_t + align - 1) // align) * align
    pad_t = t_pad - seq_t

    q_flat = (F.pad(q_ri, (0, 0, 0, pad_t)) if pad_t > 0 else q_ri).reshape(bsz * n_heads, t_pad, d2)
    k_flat = (F.pad(k_ri, (0, 0, 0, pad_t)) if pad_t > 0 else k_ri).reshape(bsz * n_heads, t_pad, d2)
    v_flat = (F.pad(v_ri, (0, 0, 0, pad_t)) if pad_t > 0 else v_ri).reshape(bsz * n_heads, t_pad, d2)

    if doc_ids is not None:
        d_int = doc_ids.to(dtype=torch.int32)
        doc_3d = (F.pad(d_int, (0, pad_t), value=-1) if pad_t > 0 else d_int).unsqueeze(-1)
        has_doc = 1
    else:
        doc_3d = torch.zeros((1, t_pad, 1), device=q_ri.device, dtype=torch.int32)
        has_doc = 0

    if vac_floor is not None:
        vf = vac_floor.to(device=q_ri.device, dtype=torch.float32).reshape(-1)
        vac_3d = (vf.expand(n_heads).contiguous() if vf.numel() == 1 else vf).reshape(n_heads, 1, 1)
    else:
        vac_3d = torch.full((n_heads, 1, 1), float(cfg.vac_eps), device=q_ri.device, dtype=torch.float32)

    return q_flat, k_flat, v_flat, doc_3d, vac_3d, (bsz, n_heads, seq_t, t_pad, bm, bn, has_doc)


def _should_use_pallas(q_ri: Tensor, cfg: TpuBornAttnConfig) -> bool:
    """Return True iff live TorchTPU Pallas kernels are available and safe for this invocation."""
    if not (cfg.use_pallas and HAS_TORCH_TPU_PALLAS and _PALLAS_FWD_OP is not None and _PALLAS_BWD_OP is not None):
        return False
    if q_ri.device.type != "tpu" or q_ri.dtype not in (torch.bfloat16, torch.float32):
        return False
    dispatch_active = (not torch.compiler.is_compiling()) and (torch._C._len_torch_dispatch_stack() > 0)
    return not dispatch_active


class _TpuFlashBornAttnFn(torch.autograd.Function):
    """Rule-9 `torch.autograd.Function` for `<BOS>`-isolated $p=2$ Born attention (`<= 7` saved tensors)."""

    @staticmethod
    def forward(
        ctx: Any,
        q_ri: Tensor,
        k_ri: Tensor,
        v_ri: Tensor,
        doc_ids: Tensor | None,
        vac_floor: Tensor | None,
        cfg: TpuBornAttnConfig,
    ) -> Tensor:
        """Forward pass saving `<= 7` packed tensors (`ctx` + 6 args <= 8)."""
        work_dt, _ = _resolve_work_and_acc_dtypes(q_ri)
        q_w = q_ri.to(dtype=work_dt)
        k_w = k_ri.to(dtype=work_dt)
        v_w = v_ri.to(dtype=work_dt)
        use_pallas = _should_use_pallas(q_w, cfg)

        if use_pallas:
            q_f, k_f, v_f, doc_3d, vac_3d, meta = _prepare_pallas_inputs(q_w, k_w, v_w, doc_ids, vac_floor, cfg)
            bsz, n_heads, seq_t, t_pad, bm, bn, has_doc = meta
            meta_str = f"{bm}:{bn}:{int(cfg.window_size)}:{seq_t}:{has_doc}"
            out_f, denom_f = _PALLAS_FWD_OP(q_f, k_f, v_f, doc_3d, vac_3d, float(cfg.vac_eps), meta_str)
            out_ri = out_f.reshape(bsz, n_heads, t_pad, q_w.size(-1))[:, :, :seq_t, :]
            denom = denom_f.reshape(bsz, n_heads, t_pad, 1)[:, :, :seq_t, :]
        else:
            out_ri, denom = _tiled_born_fwd_eager(q_w, k_w, v_w, doc_ids, vac_floor, cfg)

        ctx.save_for_backward(q_w, k_w, v_w, out_ri, denom, doc_ids, vac_floor)
        ctx.meta = (q_ri.dtype, k_ri.dtype, v_ri.dtype, cfg, use_pallas)
        return out_ri

    @staticmethod
    def backward(ctx: Any, grad_out_ri: Tensor) -> tuple[Tensor | None, ...]:
        """Single-pass backward returning `(dQ, dK, dV, None, d_vac, None)` (`0` duplicate chunk loops)."""
        q_w, k_w, v_w, out_ri, denom, doc_ids, vac_floor = ctx.saved_tensors
        q_in_dt, k_in_dt, v_in_dt, cfg, use_pallas = ctx.meta
        bsz, n_heads, seq_t, d2 = q_w.shape
        go_w = grad_out_ri.to(dtype=out_ri.dtype)

        if use_pallas:
            bm, bn, align = _resolve_pallas_blocks(cfg)
            t_pad = ((seq_t + align - 1) // align) * align
            pad_t = t_pad - seq_t
            q_f = (F.pad(q_w, (0, 0, 0, pad_t)) if pad_t > 0 else q_w).reshape(bsz * n_heads, t_pad, d2)
            k_f = (F.pad(k_w, (0, 0, 0, pad_t)) if pad_t > 0 else k_w).reshape(bsz * n_heads, t_pad, d2)
            v_f = (F.pad(v_w, (0, 0, 0, pad_t)) if pad_t > 0 else v_w).reshape(bsz * n_heads, t_pad, d2)
            o_f = (F.pad(out_ri, (0, 0, 0, pad_t)) if pad_t > 0 else out_ri).reshape(bsz * n_heads, t_pad, d2)
            go_f = (F.pad(go_w, (0, 0, 0, pad_t)) if pad_t > 0 else go_w).reshape(bsz * n_heads, t_pad, d2)
            den_f = (F.pad(denom, (0, 0, 0, pad_t), value=float(cfg.vac_eps)) if pad_t > 0 else denom).reshape(
                bsz * n_heads, t_pad, 1
            )
            if doc_ids is not None:
                d_int = doc_ids.to(dtype=torch.int32)
                doc_3d = (F.pad(d_int, (0, pad_t), value=-1) if pad_t > 0 else d_int).unsqueeze(-1)
                has_doc = 1
            else:
                doc_3d = torch.zeros((1, t_pad, 1), device=q_w.device, dtype=torch.int32)
                has_doc = 0
            meta_str = f"{bsz}:{n_heads}:{bm}:{bn}:{int(cfg.window_size)}:{seq_t}:{has_doc}:{repr(float(cfg.vac_eps))}"
            dq_f, dk_f, dv_f, d_vac_h = _PALLAS_BWD_OP(q_f, k_f, v_f, o_f, go_f, den_f, doc_3d, meta_str)
            dq_out = dq_f.reshape(bsz, n_heads, t_pad, d2)[:, :, :seq_t, :].to(dtype=q_in_dt)
            dk_out = dk_f.reshape(bsz, n_heads, t_pad, d2)[:, :, :seq_t, :].to(dtype=k_in_dt)
            dv_out = dv_f.reshape(bsz, n_heads, t_pad, d2)[:, :, :seq_t, :].to(dtype=v_in_dt)
            if vac_floor is not None and ctx.needs_input_grad[4]:
                grad_vac: Tensor | None = (
                    d_vac_h.sum().view_as(vac_floor).to(dtype=vac_floor.dtype)
                    if vac_floor.numel() == 1
                    else d_vac_h.view_as(vac_floor).to(dtype=vac_floor.dtype)
                )
            else:
                grad_vac = None
            return dq_out, dk_out, dv_out, None, grad_vac, None

        acc_dt = torch.float64 if q_w.dtype == torch.float64 else torch.float32
        eps_t = denom.new_full((), float(cfg.vac_eps))
        dot_gw_raw = (go_w.to(dtype=acc_dt) * out_ri.to(dtype=acc_dt)).sum(dim=-1, keepdim=True)
        # Zero dot_gw when denom was clamped at vac_eps so d_vac=0 and du = dw / denom.
        dot_gw = torch.where(denom > eps_t, dot_gw_raw, dot_gw_raw.new_zeros(()))
        grad_vac = _reduce_vac_grad(dot_gw, denom, vac_floor) if (vac_floor is not None and ctx.needs_input_grad[4]) else None
        dq_w, dk_w, dv_w = _tiled_born_bwd_single_pass(q_w, k_w, v_w, go_w, (denom, dot_gw), (doc_ids, cfg))
        return dq_w.to(dtype=q_in_dt), dk_w.to(dtype=k_in_dt), dv_w.to(dtype=v_in_dt), None, grad_vac, None


def tpu_flash_born_attention(
    q_re: Tensor,
    q_im: Tensor,
    k_re: Tensor,
    k_im: Tensor,
    v_re: Tensor,
    v_im: Tensor,
    cfg: TpuBornAttnConfig,
    aux_tensors: tuple[Tensor | None, ...] = (),
) -> tuple[Tensor, Tensor]:
    """Execute $O(T)$/$O(T \\cdot W)$ TPU Pallas / Tiled-XLA `<BOS>`-isolated $p=2$ Born attention (`<= 8` args)."""
    doc_ids, vac_floor = _validate_born_attn_inputs(q_re, q_im, k_re, k_im, v_re, v_im, cfg, aux_tensors)
    d_h = q_re.size(-1)
    q_ri = torch.cat((q_re, q_im), dim=-1)
    k_ri = torch.cat((k_re, k_im), dim=-1)
    v_ri = torch.cat((v_re, v_im), dim=-1)
    out_ri: Tensor = _TpuFlashBornAttnFn.apply(q_ri, k_ri, v_ri, doc_ids, vac_floor, cfg)  # type: ignore[assignment]
    # Return independent contiguous tensors (avoid AOTAutograd view-alias NaN on direct torch.compile).
    return out_ri[..., :d_h].contiguous(), out_ri[..., d_h:].contiguous()


def _unit_norm_bf16(shape: tuple[int, int, int, int]) -> Tensor:
    """Create unit-normalized `bfloat16` tensor without `F.normalize` (`0` `clamp_min` ops)."""
    raw = torch.randn(shape, dtype=torch.float32)
    normed = raw * torch.rsqrt((raw * raw).sum(dim=-1, keepdim=True) + DEFAULT_TPU_BORN_ATTN_EPS)
    return normed.to(dtype=torch.bfloat16).detach().requires_grad_(True)


def compliance_g4_probe() -> dict[str, Tensor]:
    """Differentiable `bfloat16` G4 op-purity runtime probe for `scripts/verify_agent_compliance.py`."""
    torch.manual_seed(0)
    shape = (COMPLIANCE_PROBE_B, COMPLIANCE_PROBE_H, COMPLIANCE_PROBE_T, COMPLIANCE_PROBE_D)
    q_re = _unit_norm_bf16(shape)
    q_im = _unit_norm_bf16(shape)
    k_re = _unit_norm_bf16(shape)
    k_im = _unit_norm_bf16(shape)
    v_re = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    v_im = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    doc_ids = torch.zeros((COMPLIANCE_PROBE_B, COMPLIANCE_PROBE_T), dtype=torch.int64)
    doc_ids[:, COMPLIANCE_PROBE_T // 2 :] = 1
    vac_floor = torch.full((COMPLIANCE_PROBE_H,), COMPLIANCE_PROBE_VAC_INIT, dtype=torch.float32, requires_grad=True)
    cfg = TpuBornAttnConfig(window_size=COMPLIANCE_PROBE_W, block_q=32, block_k=32, use_pallas=False)
    out_re, out_im = tpu_flash_born_attention(
        q_re, q_im, k_re, k_im, v_re, v_im, cfg, aux_tensors=(doc_ids, vac_floor)
    )
    return {"out_re": out_re, "out_im": out_im}


__all__ = [
    "BORN_QUARTIC_GRAD_COEFF",
    "DEFAULT_TPU_BORN_ATTN_EPS",
    "DEFAULT_TPU_BORN_BLOCK_K",
    "DEFAULT_TPU_BORN_BLOCK_Q",
    "HAS_TORCH_TPU_PALLAS",
    "MAX_SAVED_TENSORS_RULE9",
    "TPU_MOSAIC_SUBLANE_ALIGN",
    "TpuBornAttnConfig",
    "compliance_g4_probe",
    "tpu_flash_born_attention",
]
