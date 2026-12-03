r"""Single-`jax.jit` Hoisted `grad_accum` + Batched `StiefelMuon` + `AdamW` + CPU $S^1$ EMA (`Wave 103`).

When to Use This Building Block:
- Use `build_wave103_jax_train_state`, `make_wave103_jax_train_step`,
  `apply_b1_anchor_and_mask_step`, `compute_wave103_beta_lr_multiplier`, and
  `Wave103JaxCPUEmaOffloader` to train Wave 103 `8L x d_c=1024` models on Cloud TPU (`v5e-1`)
  and CPU/XLA.

Why It Was Built & Provenance (`Wave 103` / `EXPERIMENT_PLAN_123.md` / Milestone `M1` / Rule 6):
- Implements Wave 103's optimizer and host-offload speedups cleanly without touching Wave 102:
  1. `jax.vjp(prepare_wave103_step_weights, ...)` executes once per optimizer step outside
     `lax.scan(_micro_body)`, hoisting `2x2` real-block GEMM assembly and `w_eff` normalization
     across all `grad_accum` microbatches (`8x` fewer `w_vocab` HBM normalizations).
  2. Canonicalizes `(M, N)` complex pairs via `.conj().T` when `M > N` so `stiefel_up.conj().T`
     and `w_down` share one `(16, 1024, 4096)` PolarExpress call, `out_proj + compact_wy.proj_k +
     lift_proj + qkv_proj` share `(35, 1024, 1024)`, and `u_a + u_b` share `(16, 32, 32)`.
  3. On-device `opt_state["step"]` scalar counter + `head_adam_fp32_mv` toggle (`fp32` vs `bf16`
     moments for `w_vocab`/`dict_m`/`r_vocab`) + `donate_argnums=(0, 1)`.
  4. Single batched `bf16` `jax.device_get(params)` CPU EMA offloader (`0` per-leaf D2H syncs)
     with `B2` post-recluster snapshot & Stiefel `P_res` re-orthogonalization.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import math
from typing import Any

import numpy as np

from .wave103_pallas_kernels import HAS_JAX
from .wave103_pallas_quantum_gpt import (
    WAVE103_NORM_EPS,
    WAVE103_POLAR_FROB_MARGIN,
    WAVE103_POLAR_INIT_STEPS,
    WAVE103_POLAR_QUINTIC_MAPS,
    WAVE103_TWO_PI,
    Wave103JaxModelConfig,
    prepare_wave103_step_weights,
    wave103_forward_loss_from_hoisted,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
    try:
        import optax
        HAS_OPTAX: bool = True
    except ImportError:
        optax = None  # type: ignore[assignment]
        HAS_OPTAX = False
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    optax = None  # type: ignore[assignment]
    HAS_OPTAX = False

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_123.md Section 3
# ==============================================================================
WAVE103_MUON_DEFAULT_LR: float = 0.02
WAVE103_ADAM_DEFAULT_LR: float = 3.0e-4
WAVE103_BETA_DEFAULT_LR: float = 0.01
WAVE103_BETA_FREEZE_STEPS: int = 100
WAVE103_BETA_RAMP_END: int = 400
WAVE103_BETA_RAMP_MIN_MULT: float = 0.25
WAVE103_MUON_MOMENTUM: float = 0.95
WAVE103_MUON_MOMENTUM_INIT: float = 0.85
WAVE103_MUON_MOMENTUM_WARMUP: int = 300
WAVE103_MUON_WD: float = 0.01
WAVE103_STIEFEL_PENALTY: float = 0.02
WAVE103_POLAR_OP_MARGIN: float = 1.05
WAVE103_ADAM_BETA1: float = 0.80
WAVE103_ADAM_BETA2: float = 0.95
WAVE103_ADAM_EPS: float = 1.0e-8
WAVE103_ADAM_PHASE_LR_MULT: float = 200.0
WAVE103_ADAM_HEAD_LR_MULT: float = 25.0
WAVE103_ADAM_POVM_LR_MULT: float = 60.0
WAVE103_ADAM_SCALAR_LR_MULT: float = 60.0
WAVE103_REAL_MUON_MIN_DIM: int = 8
WAVE103_BASE_WIDTH_REF: int = 512
WAVE103_EMA_UPDATE_EVERY: int = 16
WAVE103_EMA_FAST_TAU_TOKENS: float = 8_000_000.0
WAVE103_EMA_SLOW_TAU_TOKENS: float = 32_000_000.0
WAVE103_EMA_DEFAULT_TOKENS_PER_STEP: float = 65_536.0
WAVE103_S1_ANTIPODAL_EPS: float = 1.0e-12


@dataclass(frozen=True)
class Wave103JaxOptimConfig:
    """Optimizer configuration for JAX Wave 103 (`9` fields)."""

    muon_lr: float = WAVE103_MUON_DEFAULT_LR
    adam_lr: float = WAVE103_ADAM_DEFAULT_LR
    beta_lr: float = WAVE103_BETA_DEFAULT_LR
    beta_freeze_steps: int = WAVE103_BETA_FREEZE_STEPS
    beta_ramp_end_step: int = WAVE103_BETA_RAMP_END
    stiefel_penalty: float = WAVE103_STIEFEL_PENALTY
    ema_update_every: int = WAVE103_EMA_UPDATE_EVERY
    grad_accum_steps: int = 8
    head_adam_fp32_mv: bool = True


def compute_wave103_beta_lr_multiplier(step_idx: int, cfg: Wave103JaxOptimConfig) -> float:
    """Return `0.0` for `step <= beta_freeze_steps`, linear `0.25 -> 1.0` ramp, then `1.0`."""
    s, f_end, r_end = int(step_idx), int(cfg.beta_freeze_steps), int(cfg.beta_ramp_end_step)
    if s <= f_end:
        return 0.0
    if r_end <= f_end or s >= r_end:
        return 1.0
    frac = float(s - f_end) / float(r_end - f_end)
    return WAVE103_BETA_RAMP_MIN_MULT + (1.0 - WAVE103_BETA_RAMP_MIN_MULT) * frac


def _compute_beta_lr_mult_jax(step_f: Any, cfg: Wave103JaxOptimConfig) -> Any:
    f_end, r_end = float(cfg.beta_freeze_steps), float(cfg.beta_ramp_end_step)
    span = max(1.0, r_end - f_end)
    frac = jnp.minimum(jnp.maximum((step_f - f_end) / span, 0.0), 1.0)
    ramp = WAVE103_BETA_RAMP_MIN_MULT + (1.0 - WAVE103_BETA_RAMP_MIN_MULT) * frac
    return jnp.where(step_f <= f_end, 0.0, jnp.where(r_end <= f_end, 1.0, ramp))


def _classify_leaf_path(path: str, arr_shape: tuple[int, ...], all_paths: set[str]) -> str:
    low = path.lower()
    if "phase_fp32" in low:
        return "phase"
    if low.endswith("b_raw") or low.endswith("beta_raw") or ".b_raw" in low or ".beta_raw" in low:
        return "beta"
    if any(k in low for k in ("w_vocab", "dict_m", "r_vocab")):
        return "head"
    if (low.endswith("p_res") or ".p_res" in low or low.endswith("u_out") or ".u_out" in low) and len(arr_shape) == 2:
        return "real_unitary"
    if any(k in low for k in ("povm_theta", "lo_bias", "vac_proj", "lo_proj")):
        return "povm"
    if path.endswith("_re") and (path[:-3] + "_im") in all_paths and len(arr_shape) in (2, 3):
        is_unitary = any(k in low for k in ("u_a", "u_b", "compact_wy", "stiefel_up", "lift_proj", "unitary"))
        return "complex_unitary_re" if is_unitary else "complex_free_re"
    if path.endswith("_im") and (path[:-3] + "_re") in all_paths and len(arr_shape) in (2, 3):
        is_unitary = any(k in low for k in ("u_a", "u_b", "compact_wy", "stiefel_up", "lift_proj", "unitary"))
        return "complex_unitary_im" if is_unitary else "complex_free_im"
    if len(arr_shape) >= 2 and min(arr_shape[-2], arr_shape[-1]) >= WAVE103_REAL_MUON_MIN_DIM and "gate" not in low:
        return "real_muon"
    return "scalar"


def partition_wave103_jax_params(params: dict[str, Any]) -> dict[str, str]:
    """Return `{dotted_path: bucket_name}` covering `100%` of `params` leaves."""
    flat_paths: dict[str, tuple[int, ...]] = {}

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for k in sorted(node.keys()):
                _walk(node[k], f"{prefix}.{k}" if prefix else str(k))
        else:
            flat_paths[prefix] = tuple(node.shape) if HAS_JAX else tuple(np.asarray(node).shape)

    _walk(params, "")
    all_set = set(flat_paths.keys())
    return {p: _classify_leaf_path(p, shp, all_set) for p, shp in flat_paths.items()}


def _polar_express_real_jax(g_stack: Any) -> Any:
    work_dt = jnp.bfloat16
    x_f = g_stack.astype(jnp.float32)
    norms = jnp.sqrt(jnp.sum(x_f * x_f, axis=(-2, -1), keepdims=True)) * WAVE103_POLAR_OP_MARGIN + WAVE103_NORM_EPS
    x = (x_f / norms).astype(work_dt)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = jnp.swapaxes(x, -2, -1)
    for a, b, c in WAVE103_POLAR_QUINTIC_MAPS:
        gram = jnp.matmul(x, jnp.swapaxes(x, -2, -1), preferred_element_type=work_dt)
        poly = b * gram + c * jnp.matmul(gram, gram, preferred_element_type=work_dt)
        x = a * x + jnp.matmul(poly, x, preferred_element_type=work_dt)
    if transposed:
        x = jnp.swapaxes(x, -2, -1)
    return x.astype(g_stack.dtype)


def _polar_express_complex_jax(g_re: Any, g_im: Any) -> tuple[Any, Any]:
    work_dt = jnp.bfloat16
    gr_f, gi_f = g_re.astype(jnp.float32), g_im.astype(jnp.float32)
    frob_c = jnp.sqrt(jnp.sum(gr_f * gr_f, axis=(-2, -1), keepdims=True) + jnp.sum(gi_f * gi_f, axis=(-2, -1), keepdims=True))
    denom = WAVE103_POLAR_OP_MARGIN * frob_c + WAVE103_NORM_EPS
    xr, xi = (gr_f / denom).astype(work_dt), (gi_f / denom).astype(work_dt)
    transposed = xr.shape[-2] > xr.shape[-1]
    if transposed:
        xr, xi = jnp.swapaxes(xr, -2, -1), -jnp.swapaxes(xi, -2, -1)
    for a, b, c in WAVE103_POLAR_QUINTIC_MAPS:
        xrt, xit = jnp.swapaxes(xr, -2, -1), jnp.swapaxes(xi, -2, -1)
        ar = jnp.matmul(xr, xrt, preferred_element_type=work_dt) + jnp.matmul(xi, xit, preferred_element_type=work_dt)
        ai = jnp.matmul(xi, xrt, preferred_element_type=work_dt) - jnp.matmul(xr, xit, preferred_element_type=work_dt)
        a2r = jnp.matmul(ar, ar, preferred_element_type=work_dt) - jnp.matmul(ai, ai, preferred_element_type=work_dt)
        a2i = jnp.matmul(ar, ai, preferred_element_type=work_dt) + jnp.matmul(ai, ar, preferred_element_type=work_dt)
        pr, pi = b * ar + c * a2r, b * ai + c * a2i
        xr, xi = a * xr + jnp.matmul(pr, xr, preferred_element_type=work_dt) - jnp.matmul(pi, xi, preferred_element_type=work_dt), a * xi + jnp.matmul(pr, xi, preferred_element_type=work_dt) + jnp.matmul(pi, xr, preferred_element_type=work_dt)
    if transposed:
        xr, xi = jnp.swapaxes(xr, -2, -1), -jnp.swapaxes(xi, -2, -1)
    return xr.astype(g_re.dtype), xi.astype(g_im.dtype)


def _real_stiefel_retract_jax(w_stack: Any, alpha: float) -> Any:
    work_dt = jnp.bfloat16
    wf = w_stack.astype(work_dt)
    m_dim, n_dim = wf.shape[-2], wf.shape[-1]
    wt = jnp.swapaxes(wf, -2, -1)
    if m_dim >= n_dim:
        gram = jnp.matmul(wt, wf, preferred_element_type=jnp.float32) - jnp.eye(n_dim, dtype=jnp.float32)[None, :, :]
        frob = jnp.sqrt(jnp.sum(gram * gram, axis=(-2, -1), keepdims=True))
        upd = jnp.matmul(wf, (gram / (1.0 + frob / math.sqrt(float(n_dim)))).astype(work_dt), preferred_element_type=jnp.float32)
    else:
        gram = jnp.matmul(wf, wt, preferred_element_type=jnp.float32) - jnp.eye(m_dim, dtype=jnp.float32)[None, :, :]
        frob = jnp.sqrt(jnp.sum(gram * gram, axis=(-2, -1), keepdims=True))
        upd = jnp.matmul((gram / (1.0 + frob / math.sqrt(float(m_dim)))).astype(work_dt), wf, preferred_element_type=jnp.float32)
    return (w_stack.astype(jnp.float32) - float(alpha) * upd).astype(w_stack.dtype)


def _complex_stiefel_retract_jax(w_re: Any, w_im: Any, alpha: float) -> tuple[Any, Any]:
    work_dt = jnp.bfloat16
    wr, wi = w_re.astype(work_dt), w_im.astype(work_dt)
    m_dim, n_dim = wr.shape[-2], wr.shape[-1]
    wrt, wit = jnp.swapaxes(wr, -2, -1), jnp.swapaxes(wi, -2, -1)
    if m_dim >= n_dim:
        eye = jnp.eye(n_dim, dtype=jnp.float32)[None, :, :]
        gr = jnp.matmul(wrt, wr, preferred_element_type=jnp.float32) + jnp.matmul(wit, wi, preferred_element_type=jnp.float32) - eye
        gi = jnp.matmul(wrt, wi, preferred_element_type=jnp.float32) - jnp.matmul(wit, wr, preferred_element_type=jnp.float32)
        den = 1.0 + jnp.sqrt(jnp.sum(gr * gr + gi * gi, axis=(-2, -1), keepdims=True)) / math.sqrt(float(n_dim))
        dr, di = (gr / den).astype(work_dt), (gi / den).astype(work_dt)
        sr = jnp.matmul(wr, dr, preferred_element_type=jnp.float32) - jnp.matmul(wi, di, preferred_element_type=jnp.float32)
        si = jnp.matmul(wr, di, preferred_element_type=jnp.float32) + jnp.matmul(wi, dr, preferred_element_type=jnp.float32)
    else:
        eye = jnp.eye(m_dim, dtype=jnp.float32)[None, :, :]
        gr = jnp.matmul(wr, wrt, preferred_element_type=jnp.float32) + jnp.matmul(wi, wit, preferred_element_type=jnp.float32) - eye
        gi = jnp.matmul(wi, wrt, preferred_element_type=jnp.float32) - jnp.matmul(wr, wit, preferred_element_type=jnp.float32)
        den = 1.0 + jnp.sqrt(jnp.sum(gr * gr + gi * gi, axis=(-2, -1), keepdims=True)) / math.sqrt(float(m_dim))
        dr, di = (gr / den).astype(work_dt), (gi / den).astype(work_dt)
        sr = jnp.matmul(dr, wr, preferred_element_type=jnp.float32) - jnp.matmul(di, wi, preferred_element_type=jnp.float32)
        si = jnp.matmul(dr, wi, preferred_element_type=jnp.float32) + jnp.matmul(di, wr, preferred_element_type=jnp.float32)
    return (w_re.astype(jnp.float32) - float(alpha) * sr).astype(w_re.dtype), (w_im.astype(jnp.float32) - float(alpha) * si).astype(w_im.dtype)


def _adamw_update_leaf(p: Any, g: Any, m: Any, v: Any, step_f: Any, lr_f: Any) -> tuple[Any, Any, Any]:
    b1, b2, eps = WAVE103_ADAM_BETA1, WAVE103_ADAM_BETA2, WAVE103_ADAM_EPS
    g_f = g.astype(m.dtype)
    m_new = jnp.asarray(b1, dtype=m.dtype) * m + jnp.asarray(1.0 - b1, dtype=m.dtype) * g_f
    v_new = jnp.asarray(b2, dtype=v.dtype) * v + jnp.asarray(1.0 - b2, dtype=v.dtype) * (g_f * g_f)
    bc1 = 1.0 - (b1 ** step_f)
    bc2 = 1.0 - (b2 ** step_f)
    step_sz = lr_f / jnp.maximum(bc1, 1.0e-12)
    denom = jnp.sqrt(v_new.astype(jnp.float32)) * jax.lax.rsqrt(jnp.maximum(bc2, 1.0e-12)) + eps
    p_new = (p.astype(jnp.float32) - step_sz * (m_new.astype(jnp.float32) / denom)).astype(p.dtype)
    return p_new, m_new, v_new


def build_wave103_jax_train_state(
    params: dict[str, Any], model_cfg: Wave103JaxModelConfig, optim_cfg: Wave103JaxOptimConfig | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize Wave 103 optimizer state (`step`, `muon_buf`, `adam_m/v`) and metadata."""
    c = optim_cfg if optim_cfg is not None else Wave103JaxOptimConfig()
    buckets = partition_wave103_jax_params(params)
    path_leaves, _ = jax.tree_util.tree_flatten_with_path(params)
    muon_bufs, adam_ms, adam_vs = {}, {}, {}
    muon_bkts = ("complex_free_re", "complex_free_im", "complex_unitary_re", "complex_unitary_im", "real_unitary", "real_muon")
    for kp_tuple, leaf in path_leaves:
        path = ".".join(str(getattr(kp, "key", kp)) for kp in kp_tuple)
        bkt = buckets[path]
        if bkt in muon_bkts:
            muon_bufs[path] = jnp.zeros_like(leaf)
        else:
            mv_dt = jnp.float32 if (bkt != "head" or bool(c.head_adam_fp32_mv)) else leaf.dtype
            adam_ms[path] = jnp.zeros(leaf.shape, dtype=mv_dt)
            adam_vs[path] = jnp.zeros(leaf.shape, dtype=mv_dt)
    d_c = int(model_cfg.d_c)
    ws = math.sqrt(float(WAVE103_BASE_WIDTH_REF) / float(max(WAVE103_BASE_WIDTH_REF, d_c)))
    opt_state = {"step": jnp.array(0, dtype=jnp.int32), "muon_buf": muon_bufs, "adam_m": adam_ms, "adam_v": adam_vs}
    meta = {
        "buckets": buckets,
        "muon_lr": float(c.muon_lr) * ws,
        "phase": float(c.adam_lr) * WAVE103_ADAM_PHASE_LR_MULT,
        "head": float(c.adam_lr) * WAVE103_ADAM_HEAD_LR_MULT * ws,
        "povm": float(c.adam_lr) * WAVE103_ADAM_POVM_LR_MULT,
        "scalar": float(c.adam_lr) * WAVE103_ADAM_SCALAR_LR_MULT,
        "beta": float(c.beta_lr),
        "stiefel_penalty": float(c.stiefel_penalty),
    }
    return opt_state, meta


def _apply_batched_muon_updates(
    leaves: list[Any], grads: list[Any], muon_buf_dict: dict[str, Any], paths: list[str],
    buckets: dict[str, str], lr_muon: Any, sp_pen: float, mom: Any,
) -> tuple[list[Any], dict[str, Any]]:
    """Stack `PolarExpress` across `(stiefel_up.conj().T + w_down)`, `(out+wy+lift+qkv)`, `(u_a+u_b)`."""
    new_leaves, new_bufs = list(leaves), dict(muon_buf_dict)
    path_to_idx = {p: i for i, p in enumerate(paths)}
    c_groups: dict[tuple[int, int], list[tuple[int, int, str, str, int, bool, bool]]] = {}
    r_groups: dict[tuple[str, tuple[int, ...]], list[tuple[int, str, int]]] = {}

    for idx, p in enumerate(paths):
        bkt, arr = buckets[p], leaves[idx]
        if bkt in ("complex_free_re", "complex_unitary_re"):
            p_im = p[:-3] + "_im"
            im_idx = path_to_idx[p_im]
            m_d, n_d = int(arr.shape[-2]), int(arr.shape[-1])
            flip_t = m_d > n_d
            canon_shp = (n_d, m_d) if flip_t else (m_d, n_d)
            n_sl = arr.shape[0] if arr.ndim == 3 else 0
            c_groups.setdefault(canon_shp, []).append((idx, im_idx, p, p_im, n_sl, bkt == "complex_unitary_re", flip_t))
        elif bkt in ("real_unitary", "real_muon"):
            grp_kind = "unitary" if bkt == "real_unitary" else "free"
            r_groups.setdefault((grp_kind, tuple(arr.shape[-2:])), []).append((idx, p, arr.shape[0] if arr.ndim == 3 else 0))

    one_m = 1.0 - mom
    for canon_shp, items in c_groups.items():
        gr_l, gi_l, splits = [], [], []
        for ir, ii, pr_p, pi_p, n_sl, _, flip_t in items:
            br, bi = new_bufs[pr_p], new_bufs[pi_p]
            gr, gi = grads[ir], grads[ii]
            br_n = mom.astype(br.dtype) * br + one_m.astype(br.dtype) * gr.astype(br.dtype)
            bi_n = mom.astype(bi.dtype) * bi + one_m.astype(bi.dtype) * gi.astype(bi.dtype)
            new_bufs[pr_p], new_bufs[pi_p] = br_n, bi_n
            gnr = one_m.astype(gr.dtype) * gr + mom.astype(gr.dtype) * br_n
            gni = one_m.astype(gi.dtype) * gi + mom.astype(gi.dtype) * bi_n
            if n_sl == 0:
                gnr, gni = gnr[None], gni[None]
            if flip_t:
                gnr, gni = jnp.swapaxes(gnr, -2, -1), -jnp.swapaxes(gni, -2, -1)
            gr_l.append(gnr)
            gi_l.append(gni)
            splits.append(max(1, n_sl))

        ur_b, ui_b = _polar_express_complex_jax(jnp.concatenate(gr_l, 0), jnp.concatenate(gi_l, 0))
        off = 0
        for (ir, ii, _, _, n_sl, is_unit, flip_t), k_sz in zip(items, splits):
            ur_i, ui_i = ur_b[off : off + k_sz], ui_b[off : off + k_sz]
            if flip_t:
                ur_i, ui_i = jnp.swapaxes(ur_i, -2, -1), -jnp.swapaxes(ui_i, -2, -1)
            pr_i, pi_i = new_leaves[ir], new_leaves[ii]
            if n_sl == 0:
                pr_i, pi_i = pr_i[None], pi_i[None]
            m_orig, n_orig = pr_i.shape[-2], pr_i.shape[-1]
            scale = math.sqrt(max(1.0, float(m_orig) / float(max(1, n_orig))))
            if not is_unit:
                decay_dt = jnp.asarray(1.0, dtype=pr_i.dtype) - jnp.asarray(lr_muon, dtype=pr_i.dtype) * WAVE103_MUON_WD
                pr_i, pi_i = pr_i * decay_dt, pi_i * decay_dt
            lr_step = jnp.asarray(lr_muon * scale, dtype=pr_i.dtype)
            pr_i, pi_i = pr_i - lr_step * ur_i.astype(pr_i.dtype), pi_i - lr_step * ui_i.astype(pi_i.dtype)
            if is_unit and sp_pen > 0.0:
                pr_i, pi_i = _complex_stiefel_retract_jax(pr_i, pi_i, sp_pen)
            new_leaves[ir] = pr_i[0] if n_sl == 0 else pr_i
            new_leaves[ii] = pi_i[0] if n_sl == 0 else pi_i
            off += k_sz

    for (kind, shp), items in r_groups.items():
        wd = 0.0 if kind == "unitary" else WAVE103_MUON_WD
        pen = sp_pen if kind == "unitary" else 0.0
        scale = math.sqrt(max(1.0, float(shp[0]) / float(max(1, shp[1]))))
        p_l, g_l, splits = [], [], []
        for idx, p_name, n_sl in items:
            p, b, g = new_leaves[idx], new_bufs[p_name], grads[idx]
            b_n = mom.astype(b.dtype) * b + one_m.astype(b.dtype) * g.astype(b.dtype)
            new_bufs[p_name] = b_n
            gn = one_m.astype(g.dtype) * g + mom.astype(g.dtype) * b_n
            if n_sl == 0:
                p, gn = p[None], gn[None]
            p_l.append(p)
            g_l.append(gn)
            splits.append(max(1, n_sl))
        u_b = _polar_express_real_jax(jnp.concatenate(g_l, 0))
        p_b = jnp.concatenate(p_l, 0)
        if wd > 0.0:
            p_b = p_b * (jnp.asarray(1.0, dtype=p_b.dtype) - jnp.asarray(lr_muon, dtype=p_b.dtype) * wd)
        p_b = p_b - jnp.asarray(lr_muon * scale, dtype=p_b.dtype) * u_b
        if pen > 0.0:
            p_b = _real_stiefel_retract_jax(p_b, pen)
        off = 0
        for (idx, _, n_sl), k_sz in zip(items, splits):
            sp = p_b[off : off + k_sz]
            new_leaves[idx] = sp[0] if n_sl == 0 else sp
            off += k_sz

    return new_leaves, new_bufs


def _train_step_core(
    params: dict[str, Any], opt_state: dict[str, Any], batch_xy: tuple[Any, Any], aux_state: dict[str, Any] | None,
    lr_mult: Any, static_cfg: tuple[Wave103JaxModelConfig, Wave103JaxOptimConfig, dict[str, str] | None, bool, float, dict[str, float], bool, int | None],
) -> tuple[Any, ...]:
    """Hoisted `jax.vjp(prepare_wave103_step_weights)` + `lax.scan` + batched Muon/AdamW (`6` args <= 8)."""
    x_micro, y_micro = batch_xy
    model_cfg, c, buckets, include_opt, lr_muon, lr_map, return_cbow, k_cbow = static_cfg
    k_acc = x_micro.shape[0]
    lr_mult_f = jnp.asarray(lr_mult, dtype=jnp.float32)

    hoisted_w, prep_vjp = jax.vjp(lambda p: prepare_wave103_step_weights(p, aux_state, model_cfg, False), params)
    zero_hw = jax.tree_util.tree_map(jnp.zeros_like, hoisted_w)

    def _micro_body(carry: tuple[Any, Any], xy: tuple[Any, Any]) -> tuple[tuple[Any, Any], Any]:
        l_sum, hw_g_sum = carry
        xb, yb = xy
        if return_cbow:
            (loss_val, xc_aux), g_hw = jax.value_and_grad(
                lambda hw: wave103_forward_loss_from_hoisted(hw, xb, yb, model_cfg, return_aux=True), has_aux=True
            )(hoisted_w)
        else:
            loss_val, g_hw = jax.value_and_grad(
                lambda hw: wave103_forward_loss_from_hoisted(hw, xb, yb, model_cfg, return_aux=False)
            )(hoisted_w)
            xc_aux = None
        hw_g_next = jax.tree_util.tree_map(lambda a, b: a + b.astype(a.dtype), hw_g_sum, g_hw)
        return (l_sum + loss_val, hw_g_next), xc_aux

    (loss_sum, hw_grad_sum), xc_all = jax.lax.scan(_micro_body, (jnp.array(0.0, dtype=jnp.float32), zero_hw), (x_micro, y_micro))
    mean_loss = loss_sum / float(max(1, k_acc))
    cbow_out = xc_all[: int(k_cbow)] if (return_cbow and k_cbow is not None) else xc_all

    if not include_opt:
        return (params, opt_state, mean_loss, cbow_out) if return_cbow else (params, opt_state, mean_loss)

    inv_k = 1.0 / float(max(1, k_acc))
    mean_hw_grad = jax.tree_util.tree_map(lambda g: g * inv_k, hw_grad_sum)
    (mean_grads,) = prep_vjp(mean_hw_grad)

    step_next = opt_state["step"] + 1
    step_f = step_next.astype(jnp.float32)
    beta_mult = _compute_beta_lr_mult_jax(step_f, c)
    raw_frac = (step_f - 1.0) / float(max(1, WAVE103_MUON_MOMENTUM_WARMUP - 1))
    mom = WAVE103_MUON_MOMENTUM_INIT + (WAVE103_MUON_MOMENTUM - WAVE103_MUON_MOMENTUM_INIT) * jnp.minimum(jnp.maximum(raw_frac, 0.0), 1.0)

    bkt_map = buckets if buckets is not None else partition_wave103_jax_params(params)
    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(params)
    paths = [".".join(str(getattr(kp, "key", kp)) for kp in kp_tuple) for kp_tuple, _ in path_leaves]
    leaves = [v for _, v in path_leaves]
    g_leaves = jax.tree_util.tree_leaves(mean_grads)

    eff_lr_muon = jnp.asarray(lr_muon, dtype=jnp.float32) * lr_mult_f
    new_leaves, new_mb = _apply_batched_muon_updates(leaves, g_leaves, opt_state["muon_buf"], paths, bkt_map, eff_lr_muon, float(c.stiefel_penalty), mom)

    new_am, new_av = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for idx, p_name in enumerate(paths):
        bkt = bkt_map[p_name]
        if bkt in lr_map:
            if bkt == "beta":
                active = beta_mult > 0.0
                pn, mn, vn = _adamw_update_leaf(new_leaves[idx], g_leaves[idx], new_am[p_name], new_av[p_name], step_f, lr_map[bkt] * beta_mult * lr_mult_f)
                new_leaves[idx] = jnp.where(active, pn, new_leaves[idx])
                new_am[p_name] = jnp.where(active, mn, new_am[p_name])
                new_av[p_name] = jnp.where(active, vn, new_av[p_name])
            else:
                pn, mn, vn = _adamw_update_leaf(new_leaves[idx], g_leaves[idx], new_am[p_name], new_av[p_name], step_f, lr_map[bkt] * lr_mult_f)
                if bkt == "phase":
                    pn = jnp.mod(pn + math.pi, WAVE103_TWO_PI) - math.pi
                new_leaves[idx], new_am[p_name], new_av[p_name] = pn, mn, vn

    new_params = jax.tree_util.tree_unflatten(treedef, new_leaves)
    new_state = {"step": step_next, "muon_buf": new_mb, "adam_m": new_am, "adam_v": new_av}
    return (new_params, new_state, mean_loss, cbow_out) if return_cbow else (new_params, new_state, mean_loss)


def make_wave103_jax_train_step(
    model_cfg: Wave103JaxModelConfig,
    optim_cfg: Wave103JaxOptimConfig | None = None,
    buckets: dict[str, str] | None = None,
    include_opt: bool = True,
    int8_ste_active: bool | None = None,
    return_cbow_states: bool = False,
    k_cbow: int | None = None,
) -> Any:
    """Compile a donated single-`jax.jit` Wave 103 step (`7` args <= 8)."""
    c = optim_cfg if optim_cfg is not None else Wave103JaxOptimConfig()
    eff_cfg = (
        model_cfg
        if int8_ste_active is None
        else replace(model_cfg, readout_cfg=replace(model_cfg.readout_cfg, enable_int8_ste=bool(int8_ste_active)))
    )
    d_c = int(eff_cfg.d_c)
    ws = math.sqrt(float(WAVE103_BASE_WIDTH_REF) / float(max(WAVE103_BASE_WIDTH_REF, d_c)))
    lr_muon = float(c.muon_lr) * ws
    lr_map = {
        "phase": float(c.adam_lr) * WAVE103_ADAM_PHASE_LR_MULT,
        "head": float(c.adam_lr) * WAVE103_ADAM_HEAD_LR_MULT * ws,
        "povm": float(c.adam_lr) * WAVE103_ADAM_POVM_LR_MULT,
        "scalar": float(c.adam_lr) * WAVE103_ADAM_SCALAR_LR_MULT,
        "beta": float(c.beta_lr),
    }
    static_cfg = (eff_cfg, c, buckets, include_opt, lr_muon, lr_map, bool(return_cbow_states), k_cbow)

    def _step_impl(
        params: dict[str, Any], opt_state: dict[str, Any], x_micro: Any, y_micro: Any,
        lr_mult: Any = 1.0, aux_state: dict[str, Any] | None = None,
    ) -> tuple[Any, ...]:
        return _train_step_core(params, opt_state, (x_micro, y_micro), aux_state, lr_mult, static_cfg)

    return jax.jit(_step_impl, donate_argnums=(0, 1)) if include_opt else jax.jit(_step_impl)


if HAS_JAX:

    @partial(jax.jit, donate_argnums=(0, 1))
    def apply_b1_anchor_and_mask_step(
        params: dict[str, Any], opt_state: dict[str, Any], w_new_bf16: Any, first_sight_mask: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """On-device `B1` anchor write & `first_sight_mask` `adam_m/v` row zeroing (`donate_argnums=(0, 1)`)."""
        new_ro = {**params["readout"], "w_vocab": w_new_bf16.astype(params["readout"]["w_vocab"].dtype)}
        new_params = {**params, "readout": new_ro}
        mask_2d = first_sight_mask[:, None]
        new_am = dict(opt_state["adam_m"])
        new_av = dict(opt_state["adam_v"])
        if "readout.w_vocab" in new_am:
            z_m = jnp.asarray(0.0, dtype=new_am["readout.w_vocab"].dtype)
            z_v = jnp.asarray(0.0, dtype=new_av["readout.w_vocab"].dtype)
            new_am["readout.w_vocab"] = jnp.where(mask_2d, z_m, new_am["readout.w_vocab"])
            new_av["readout.w_vocab"] = jnp.where(mask_2d, z_v, new_av["readout.w_vocab"])
        return new_params, {**opt_state, "adam_m": new_am, "adam_v": new_av}
else:

    def apply_b1_anchor_and_mask_step(
        params: dict[str, Any], opt_state: dict[str, Any], w_new_bf16: Any, first_sight_mask: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        raise RuntimeError("JAX is required for apply_b1_anchor_and_mask_step.")


# ==============================================================================
# Host CPU `bfloat16`-Batched Fast/Slow + $S^1$ Circular EMA (`0` `jnp.exp`)
# ==============================================================================
def _np_f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    return (np.where(is_nan, u32 | np.uint32(0x00400000), u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)


def _np_polar_real_2d(mat: np.ndarray) -> np.ndarray:
    frob = float(np.sqrt(np.sum(mat * mat))) * WAVE103_POLAR_FROB_MARGIN + WAVE103_NORM_EPS
    x = (mat.astype(np.float32) / frob).T.copy()
    for _ in range(WAVE103_POLAR_INIT_STEPS):
        x = 1.5 * x - 0.5 * ((x @ x.T) @ x)
    return x.T.copy().astype(np.float32)


class Wave103JaxCPUEmaOffloader:
    """Single-batched `bf16` D2H Fast/Slow + $S^1$ circular `(cos, sin) -> atan2` CPU EMA offloader."""

    def __init__(
        self, cfg: Wave103JaxOptimConfig | None = None, tokens_per_step: float = WAVE103_EMA_DEFAULT_TOKENS_PER_STEP
    ) -> None:
        c = cfg if cfg is not None else Wave103JaxOptimConfig()
        self.update_every: int = max(1, int(c.ema_update_every))
        self.tau_fast: float = WAVE103_EMA_FAST_TAU_TOKENS
        self.tau_slow: float = WAVE103_EMA_SLOW_TAU_TOKENS
        self.tokens_per_step: float = float(max(1.0, tokens_per_step))
        self.last_update_step: int = 0
        self._phase_paths: set[str] = set()
        self._fast_lin: dict[str, np.ndarray] = {}
        self._slow_lin: dict[str, np.ndarray] = {}
        self._fast_cos: dict[str, np.ndarray] = {}
        self._fast_sin: dict[str, np.ndarray] = {}
        self._slow_cos: dict[str, np.ndarray] = {}
        self._slow_sin: dict[str, np.ndarray] = {}
        self._initialized: bool = False

    def _host_val_to_f32(self, val: Any) -> np.ndarray:
        if HAS_JAX and isinstance(val, jax.Array):
            val = jax.device_get(val)
        arr = np.asarray(val)
        if arr.dtype == np.uint16:
            return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return np.asarray(arr, dtype=np.float32)

    def update(self, params: dict[str, Any], step: int, total_steps: int = 0) -> bool:
        """Stage entire `params` pytree in a single batched `jax.device_get` call and update CPU EMA."""
        s, tot = int(step), int(total_steps)
        if s <= 0 or not ((s % self.update_every == 0) or (tot > 0 and s == tot)):
            return False
        dt_steps = max(1, s - self.last_update_step) if self._initialized else 1
        dt_tok = float(dt_steps) * self.tokens_per_step
        decay_f = math.exp(-dt_tok / self.tau_fast) if self._initialized else 0.0
        decay_s = math.exp(-dt_tok / self.tau_slow) if self._initialized else 0.0

        # Single batched D2H transfer (retains bfloat16 on wire, upcasts on CPU)
        host_params = jax.device_get(params) if HAS_JAX else params
        flat: dict[str, Any] = {}

        def _walk(node: Any, prefix: str) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    _walk(v, f"{prefix}.{k}" if prefix else str(k))
            else:
                flat[prefix] = node

        _walk(host_params, "")
        for name, val in flat.items():
            host_f = self._host_val_to_f32(val)
            if "phase_fp32" in name.lower():
                self._phase_paths.add(name)
                c_v, s_v = np.cos(host_f), np.sin(host_f)
                if not self._initialized or name not in self._fast_cos:
                    self._fast_cos[name], self._fast_sin[name] = c_v.copy(), s_v.copy()
                    self._slow_cos[name], self._slow_sin[name] = c_v.copy(), s_v.copy()
                else:
                    self._fast_cos[name] = decay_f * self._fast_cos[name] + (1.0 - decay_f) * c_v
                    self._fast_sin[name] = decay_f * self._fast_sin[name] + (1.0 - decay_f) * s_v
                    self._slow_cos[name] = decay_s * self._slow_cos[name] + (1.0 - decay_s) * c_v
                    self._slow_sin[name] = decay_s * self._slow_sin[name] + (1.0 - decay_s) * s_v
            else:
                if not self._initialized or name not in self._fast_lin:
                    self._fast_lin[name], self._slow_lin[name] = host_f.copy(), host_f.copy()
                else:
                    self._fast_lin[name] = decay_f * self._fast_lin[name] + (1.0 - decay_f) * host_f
                    self._slow_lin[name] = decay_s * self._slow_lin[name] + (1.0 - decay_s) * host_f
        self._initialized = True
        self.last_update_step = s
        return True

    def snap_b2_recluster_(self, dict_m_new: Any, r_vocab_new: Any, p_res_live: Any = None) -> None:
        """Immediately snap `dict_m` & `r_vocab` EMA after `B2` re-clustering and re-orthogonalize `p_res`."""
        dm_f = self._host_val_to_f32(dict_m_new)
        rv_f = self._host_val_to_f32(r_vocab_new)
        self._fast_lin["readout.dict_m"] = dm_f.copy()
        self._slow_lin["readout.dict_m"] = dm_f.copy()
        self._fast_lin["readout.r_vocab"] = rv_f.copy()
        self._slow_lin["readout.r_vocab"] = rv_f.copy()
        if "readout.p_res" in self._fast_lin:
            self._fast_lin["readout.p_res"] = _np_polar_real_2d(self._fast_lin["readout.p_res"])
            self._slow_lin["readout.p_res"] = _np_polar_real_2d(self._slow_lin["readout.p_res"])
        elif p_res_live is not None:
            pr_f = _np_polar_real_2d(self._host_val_to_f32(p_res_live))
            self._fast_lin["readout.p_res"] = pr_f.copy()
            self._slow_lin["readout.p_res"] = pr_f.copy()

    def resolve_ema_params(self, live_params: dict[str, Any], slot: str = "fast", blend_alpha: float = 0.5) -> dict[str, Any]:
        """Materialize EMA parameter pytree (`St(2048, 128)` re-orthogonalization for `p_res` if needed)."""
        if not self._initialized:
            return live_params

        def _resolve_node(node: Any, prefix: str) -> Any:
            if isinstance(node, dict):
                return {k: _resolve_node(v, f"{prefix}.{k}" if prefix else str(k)) for k, v in node.items()}
            if prefix in self._phase_paths and prefix in self._fast_cos:
                if slot == "slow":
                    c_t, s_t = self._slow_cos[prefix], self._slow_sin[prefix]
                elif slot == "blend":
                    c_t = (1.0 - blend_alpha) * self._fast_cos[prefix] + blend_alpha * self._slow_cos[prefix]
                    s_t = (1.0 - blend_alpha) * self._fast_sin[prefix] + blend_alpha * self._slow_sin[prefix]
                else:
                    c_t, s_t = self._fast_cos[prefix], self._fast_sin[prefix]
                r2 = c_t * c_t + s_t * s_t
                live_f = self._host_val_to_f32(node)
                ang = np.mod(np.where(r2 > WAVE103_S1_ANTIPODAL_EPS, np.arctan2(s_t, c_t), live_f) + math.pi, WAVE103_TWO_PI) - math.pi
                if HAS_JAX:
                    return jnp.asarray(ang, dtype=node.dtype)
                return _np_f32_to_bf16_u16(ang) if (isinstance(node, np.ndarray) and node.dtype == np.uint16) else ang.astype(np.float32)
            if prefix in self._fast_lin:
                val = self._slow_lin[prefix] if slot == "slow" else (
                    (1.0 - blend_alpha) * self._fast_lin[prefix] + blend_alpha * self._slow_lin[prefix]
                    if slot == "blend" else self._fast_lin[prefix]
                )
                if prefix == "readout.p_res" and val.ndim == 2:
                    val = _np_polar_real_2d(val)
                if HAS_JAX:
                    return jnp.asarray(val, dtype=node.dtype)
                return _np_f32_to_bf16_u16(val) if (isinstance(node, np.ndarray) and node.dtype == np.uint16) else val.astype(np.float32)
            return node

        return _resolve_node(live_params, "")


__all__ = [
    "HAS_OPTAX",
    "Wave103JaxCPUEmaOffloader",
    "Wave103JaxOptimConfig",
    "apply_b1_anchor_and_mask_step",
    "build_wave103_jax_train_state",
    "compute_wave103_beta_lr_multiplier",
    "make_wave103_jax_train_step",
    "partition_wave103_jax_params",
]
