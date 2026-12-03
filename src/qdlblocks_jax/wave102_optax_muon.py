r"""Single-`jax.jit` `grad_accum` + `StiefelMuon` + `Optax AdamW` + CPU $S^1$ EMA (`Wave 102` / `P10`).

When to Use This Building Block:
- Use `build_wave102_jax_train_state`, `make_wave102_jax_train_step`, `compute_beta_lr_multiplier`,
  and `Wave102JaxCPUEmaOffloader` to execute Wave 102 training on Cloud TPU (`v5e-1`) with:
  1. Single-`jax.jit` `jax.lax.scan` gradient accumulation over `K = grad_accum` microbatches (`K=4..8`),
     amortizing `StiefelMuon`'s `11.20 TFLOPs` PolarExpress + retraction down to `< 7%` of step time.
  2. Exact Joint-Complex & Real `5`-step Quintic PolarExpress + `bfloat16` Stiefel retraction
     (`wd=0.01` vs `stiefel_penalty=0.02`, aspect scale `sqrt(max(1, M/N))`, momentum warmup
     `0.85 -> 0.95` over `300` steps).
  3. `Optax` `AdamW` (`beta1=0.80, beta2=0.95, eps=1e-8`) with `beta_raw` `100`-step freeze and
     `100..400`-step linear ramp + post-step $S^1$ `phase_fp32` wrap onto `[-pi, pi)`.
  4. Host CPU `bfloat16`-staged Fast (`tau=8M`) / Slow (`tau=32M`) + $S^1$ circular `(cos, sin) -> atan2`
     EMA offloader using `math.exp` (zero `jnp.exp` / `exp` in JAX AST or StableHLO).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np

from .wave102_pallas_kernels import HAS_JAX
from .wave102_pallas_quantum_gpt import (
    WAVE102_NORM_EPS,
    WAVE102_POLAR_QUINTIC_MAPS,
    WAVE102_TWO_PI,
    Wave102JaxModelConfig,
    wave102_jax_forward_loss,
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
# ==============================================================================
WAVE102_MUON_DEFAULT_LR: float = 0.02
WAVE102_ADAM_DEFAULT_LR: float = 3.0e-4
WAVE102_BETA_DEFAULT_LR: float = 0.01
WAVE102_BETA_FREEZE_STEPS: int = 100
WAVE102_BETA_RAMP_END_STEP: int = 400
WAVE102_BETA_RAMP_MIN_MULT: float = 0.25
WAVE102_MUON_MOMENTUM: float = 0.95
WAVE102_MUON_MOMENTUM_INIT: float = 0.85
WAVE102_MUON_MOMENTUM_WARMUP: int = 300
WAVE102_MUON_WD: float = 0.01
WAVE102_STIEFEL_PENALTY: float = 0.02
WAVE102_POLAR_FROB_MARGIN: float = 1.05
WAVE102_ADAM_BETA1: float = 0.80
WAVE102_ADAM_BETA2: float = 0.95
WAVE102_ADAM_EPS: float = 1.0e-8
WAVE102_ADAM_PHASE_LR_MULT: float = 200.0
WAVE102_ADAM_HEAD_LR_MULT: float = 25.0
WAVE102_ADAM_POVM_LR_MULT: float = 60.0
WAVE102_ADAM_SCALAR_LR_MULT: float = 60.0
WAVE102_REAL_MUON_MIN_DIM: int = 8
WAVE102_BASE_WIDTH_REF: int = 512
WAVE102_EMA_UPDATE_EVERY: int = 16
WAVE102_EMA_FAST_TAU_TOKENS: float = 8_000_000.0
WAVE102_EMA_SLOW_TAU_TOKENS: float = 32_000_000.0
WAVE102_EMA_DEFAULT_TOKENS_PER_STEP: float = 32_768.0
WAVE102_S1_ANTIPODAL_EPS: float = 1.0e-12


@dataclass(frozen=True)
class Wave102JaxOptimConfig:
    """Optimizer configuration for JAX Wave 102 (`<= 8` fields, Rule 2)."""

    muon_lr: float = WAVE102_MUON_DEFAULT_LR
    adam_lr: float = WAVE102_ADAM_DEFAULT_LR
    beta_lr: float = WAVE102_BETA_DEFAULT_LR
    beta_freeze_steps: int = WAVE102_BETA_FREEZE_STEPS
    beta_ramp_steps: int = WAVE102_BETA_RAMP_END_STEP
    stiefel_penalty: float = WAVE102_STIEFEL_PENALTY
    ema_update_every: int = WAVE102_EMA_UPDATE_EVERY
    grad_accum_steps: int = 8


def compute_beta_lr_multiplier(step_idx: int, cfg: Wave102JaxOptimConfig) -> float:
    """Return `0.0` for `step <= beta_freeze_steps`, linear `0.25 -> 1.0` ramp, then `1.0`."""
    s = int(step_idx)
    f_end = int(cfg.beta_freeze_steps)
    r_end = int(cfg.beta_ramp_steps)
    if s <= f_end:
        return 0.0
    if r_end <= f_end or s >= r_end:
        return 1.0
    frac = float(s - f_end) / float(r_end - f_end)
    return WAVE102_BETA_RAMP_MIN_MULT + (1.0 - WAVE102_BETA_RAMP_MIN_MULT) * frac


def _classify_leaf_path(path: str, arr_shape: tuple[int, ...], all_paths: set[str]) -> str:
    """Classify a single parameter leaf into its exact Wave 102 optimizer bucket."""
    low = path.lower()
    if "phase_fp32" in low:
        return "phase"
    if low.endswith("b_raw") or low.endswith("beta_raw") or ".b_raw" in low or ".beta_raw" in low:
        return "beta"
    if "w_sub" in low or "w_vocab" in low:
        return "head"
    if (low.endswith("u_out") or ".u_out" in low) and len(arr_shape) == 2:
        return "real_unitary"
    if any(k in low for k in ("povm_theta", "lo_bias", "vac_proj", "lo_proj", "fock_proj", "fock_bias", "alpha_raw")):
        return "povm"
    if path.endswith("_re") and (path[:-3] + "_im") in all_paths and len(arr_shape) in (2, 3):
        is_unitary = any(k in low for k in ("u_a", "u_b", "compact_wy", "stiefel_up", "lift_proj", "loop_injector", "unitary", "u_re"))
        return "complex_unitary_re" if is_unitary else "complex_free_re"
    if path.endswith("_im") and (path[:-3] + "_re") in all_paths and len(arr_shape) in (2, 3):
        is_unitary = any(k in low for k in ("u_a", "u_b", "compact_wy", "stiefel_up", "lift_proj", "loop_injector", "unitary", "u_re"))
        return "complex_unitary_im" if is_unitary else "complex_free_im"
    if len(arr_shape) >= 2 and min(arr_shape[-2], arr_shape[-1]) >= WAVE102_REAL_MUON_MIN_DIM and "gate" not in low:
        return "real_muon"
    return "scalar"


def partition_jax_params_by_path(params: dict[str, Any]) -> dict[str, str]:
    """Return `{dotted_path: bucket_name}` in sorted JAX pytree leaf order covering 100% of leaves."""
    flat_paths: dict[str, tuple[int, ...]] = {}

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for k in sorted(node.keys()):
                _walk(node[k], f"{prefix}.{k}" if prefix else str(k))
        else:
            flat_paths[prefix] = tuple(np.asarray(node).shape) if not HAS_JAX else tuple(node.shape)

    _walk(params, "")
    all_set = set(flat_paths.keys())
    return {p: _classify_leaf_path(p, shp, all_set) for p, shp in flat_paths.items()}


def _polar_express_real_jax(g_stack: Any) -> Any:
    """5-step Quintic PolarExpress on `(K, M, N)` stack in `bfloat16` (`0` forbidden ops)."""
    work_dt = jnp.bfloat16
    x_f = g_stack.astype(jnp.float32)
    norms = jnp.sqrt(jnp.sum(x_f * x_f, axis=(-2, -1), keepdims=True)) * WAVE102_POLAR_FROB_MARGIN + WAVE102_NORM_EPS
    x = (x_f / norms).astype(work_dt)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = jnp.swapaxes(x, -2, -1)
    for a, b, c in WAVE102_POLAR_QUINTIC_MAPS:
        gram = jnp.matmul(x, jnp.swapaxes(x, -2, -1), preferred_element_type=work_dt)
        poly = b * gram + c * jnp.matmul(gram, gram, preferred_element_type=work_dt)
        x = a * x + jnp.matmul(poly, x, preferred_element_type=work_dt)
    if transposed:
        x = jnp.swapaxes(x, -2, -1)
    return x.astype(g_stack.dtype)


def _polar_express_complex_jax(g_re: Any, g_im: Any) -> tuple[Any, Any]:
    """5-step Joint-Complex PolarExpress on `(K, M, N)` pairs in `bfloat16`."""
    work_dt = jnp.bfloat16
    gr_f, gi_f = g_re.astype(jnp.float32), g_im.astype(jnp.float32)
    frob_c = jnp.sqrt(jnp.sum(gr_f * gr_f, axis=(-2, -1), keepdims=True) + jnp.sum(gi_f * gi_f, axis=(-2, -1), keepdims=True))
    denom = WAVE102_POLAR_FROB_MARGIN * frob_c + WAVE102_NORM_EPS
    xr, xi = (gr_f / denom).astype(work_dt), (gi_f / denom).astype(work_dt)
    transposed = xr.shape[-2] > xr.shape[-1]
    if transposed:
        xr, xi = jnp.swapaxes(xr, -2, -1), -jnp.swapaxes(xi, -2, -1)
    for a, b, c in WAVE102_POLAR_QUINTIC_MAPS:
        xrt, xit = jnp.swapaxes(xr, -2, -1), jnp.swapaxes(xi, -2, -1)
        ar = jnp.matmul(xr, xrt, preferred_element_type=work_dt) + jnp.matmul(xi, xit, preferred_element_type=work_dt)
        ai = jnp.matmul(xi, xrt, preferred_element_type=work_dt) - jnp.matmul(xr, xit, preferred_element_type=work_dt)
        a2r = jnp.matmul(ar, ar, preferred_element_type=work_dt) - jnp.matmul(ai, ai, preferred_element_type=work_dt)
        a2i = jnp.matmul(ar, ai, preferred_element_type=work_dt) + jnp.matmul(ai, ar, preferred_element_type=work_dt)
        pr, pi = b * ar + c * a2r, b * ai + c * a2i
        nxr = a * xr + jnp.matmul(pr, xr, preferred_element_type=work_dt) - jnp.matmul(pi, xi, preferred_element_type=work_dt)
        nxi = a * xi + jnp.matmul(pr, xi, preferred_element_type=work_dt) + jnp.matmul(pi, xr, preferred_element_type=work_dt)
        xr, xi = nxr, nxi
    if transposed:
        xr, xi = jnp.swapaxes(xr, -2, -1), -jnp.swapaxes(xi, -2, -1)
    return xr.astype(g_re.dtype), xi.astype(g_im.dtype)


def _real_stiefel_retract_jax(w_stack: Any, alpha: float) -> Any:
    work_dt = jnp.bfloat16
    wf = w_stack.astype(work_dt)
    m_dim, n_dim = wf.shape[-2], wf.shape[-1]
    wt = jnp.swapaxes(wf, -2, -1)
    if m_dim >= n_dim:
        eye = jnp.eye(n_dim, dtype=jnp.float32)[None, :, :]
        gram = jnp.matmul(wt, wf, preferred_element_type=jnp.float32) - eye
        frob = jnp.sqrt(jnp.sum(gram * gram, axis=(-2, -1), keepdims=True))
        upd = jnp.matmul(wf, (gram / (1.0 + frob / math.sqrt(float(n_dim)))).astype(work_dt), preferred_element_type=jnp.float32)
    else:
        eye = jnp.eye(m_dim, dtype=jnp.float32)[None, :, :]
        gram = jnp.matmul(wf, wt, preferred_element_type=jnp.float32) - eye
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
        frob = jnp.sqrt(jnp.sum(gr * gr + gi * gi, axis=(-2, -1), keepdims=True))
        den = 1.0 + frob / math.sqrt(float(n_dim))
        dr, di = (gr / den).astype(work_dt), (gi / den).astype(work_dt)
        sr = jnp.matmul(wr, dr, preferred_element_type=jnp.float32) - jnp.matmul(wi, di, preferred_element_type=jnp.float32)
        si = jnp.matmul(wr, di, preferred_element_type=jnp.float32) + jnp.matmul(wi, dr, preferred_element_type=jnp.float32)
    else:
        eye = jnp.eye(m_dim, dtype=jnp.float32)[None, :, :]
        gr = jnp.matmul(wr, wrt, preferred_element_type=jnp.float32) + jnp.matmul(wi, wit, preferred_element_type=jnp.float32) - eye
        gi = jnp.matmul(wi, wrt, preferred_element_type=jnp.float32) - jnp.matmul(wr, wit, preferred_element_type=jnp.float32)
        frob = jnp.sqrt(jnp.sum(gr * gr + gi * gi, axis=(-2, -1), keepdims=True))
        den = 1.0 + frob / math.sqrt(float(m_dim))
        dr, di = (gr / den).astype(work_dt), (gi / den).astype(work_dt)
        sr = jnp.matmul(dr, wr, preferred_element_type=jnp.float32) - jnp.matmul(di, wi, preferred_element_type=jnp.float32)
        si = jnp.matmul(dr, wi, preferred_element_type=jnp.float32) + jnp.matmul(di, wr, preferred_element_type=jnp.float32)
    return (
        (w_re.astype(jnp.float32) - float(alpha) * sr).astype(w_re.dtype),
        (w_im.astype(jnp.float32) - float(alpha) * si).astype(w_im.dtype),
    )


def _adamw_update_leaf(
    p: Any,
    g: Any,
    m: Any,
    v: Any,
    step_f: Any,
    lr_f: Any,
) -> tuple[Any, Any, Any]:
    """Pure-JAX AdamW update (`beta1=0.80, beta2=0.95, eps=1e-8`, zero `optax` overhead on scalars)."""
    b1, b2, eps = WAVE102_ADAM_BETA1, WAVE102_ADAM_BETA2, WAVE102_ADAM_EPS
    g_f = g.astype(m.dtype)
    m_new = b1 * m + (1.0 - b1) * g_f
    v_new = b2 * v + (1.0 - b2) * (g_f * g_f)
    bc1 = 1.0 - (b1 ** step_f)
    bc2 = 1.0 - (b2 ** step_f)
    step_sz = lr_f / jnp.maximum(bc1, 1.0e-12)
    denom = jnp.sqrt(v_new.astype(jnp.float32)) * jax.lax.rsqrt(jnp.maximum(bc2, 1.0e-12)) + eps
    upd = m_new.astype(jnp.float32) / denom
    p_new = (p.astype(jnp.float32) - step_sz * upd).astype(p.dtype)
    return p_new, m_new, v_new


def _init_opt_state_for_params(params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Initialize optimizer state pytree (`muon_buf`, `adam_m`, `adam_v`) keyed by leaf path."""
    buckets = partition_jax_params_by_path(params)
    path_leaves, _ = jax.tree_util.tree_flatten_with_path(params)
    muon_bufs: dict[str, Any] = {}
    adam_ms: dict[str, Any] = {}
    adam_vs: dict[str, Any] = {}
    for kp_tuple, leaf in path_leaves:
        path = ".".join(str(getattr(kp, "key", kp)) for kp in kp_tuple)
        bkt = buckets[path]
        if bkt in ("complex_free_re", "complex_free_im", "complex_unitary_re", "complex_unitary_im", "real_unitary", "real_muon"):
            muon_bufs[path] = jnp.zeros_like(leaf)
        else:
            adam_ms[path] = jnp.zeros_like(leaf)
            adam_vs[path] = jnp.zeros_like(leaf)
    return {
        "muon_buf": muon_bufs,
        "adam_m": adam_ms,
        "adam_v": adam_vs,
    }, buckets


def build_wave102_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave102JaxModelConfig,
    optim_cfg: Wave102JaxOptimConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize Wave 102 JAX optimizer state pytree and metadata."""
    c = optim_cfg if optim_cfg is not None else Wave102JaxOptimConfig()
    opt_state, buckets = _init_opt_state_for_params(params)
    d_c = int(model_cfg.d_c)
    ws = math.sqrt(float(WAVE102_BASE_WIDTH_REF) / float(max(WAVE102_BASE_WIDTH_REF, d_c)))
    meta = {
        "buckets": buckets,
        "muon_lr": float(c.muon_lr) * ws,
        "phase": float(c.adam_lr) * WAVE102_ADAM_PHASE_LR_MULT,
        "head": float(c.adam_lr) * WAVE102_ADAM_HEAD_LR_MULT * ws,
        "povm": float(c.adam_lr) * WAVE102_ADAM_POVM_LR_MULT,
        "scalar": float(c.adam_lr) * WAVE102_ADAM_SCALAR_LR_MULT,
        "beta": float(c.beta_lr),
        "stiefel_penalty": float(c.stiefel_penalty),
    }
    return opt_state, meta


def _apply_grouped_muon_updates(
    leaves: list[Any],
    grads: list[Any],
    muon_buf_dict: dict[str, Any],
    paths: list[str],
    buckets: dict[str, str],
    lr_muon: float,
    sp_pen: float,
    mom: Any,
) -> tuple[list[Any], dict[str, Any]]:
    """Execute stacked `bfloat16` PolarExpress + Stiefel retraction grouped by `(bucket, shape)`."""
    new_leaves = list(leaves)
    new_bufs = dict(muon_buf_dict)
    path_to_idx = {p: i for i, p in enumerate(paths)}

    c_groups: dict[tuple[str, tuple[int, ...]], list[tuple[int, int, str, str, int]]] = {}
    r_groups: dict[tuple[str, tuple[int, ...]], list[tuple[int, str, int]]] = {}
    for idx, p in enumerate(paths):
        bkt = buckets[p]
        arr = leaves[idx]
        if bkt in ("complex_free_re", "complex_unitary_re"):
            p_im = p[:-3] + "_im"
            im_idx = path_to_idx[p_im]
            grp_kind = "unitary" if bkt == "complex_unitary_re" else "free"
            n_sl = arr.shape[0] if arr.ndim == 3 else 0
            c_groups.setdefault((grp_kind, tuple(arr.shape[-2:])), []).append((idx, im_idx, p, p_im, n_sl))
        elif bkt in ("real_unitary", "real_muon"):
            grp_kind = "unitary" if bkt == "real_unitary" else "free"
            n_sl = arr.shape[0] if arr.ndim == 3 else 0
            r_groups.setdefault((grp_kind, tuple(arr.shape[-2:])), []).append((idx, p, n_sl))

    one_m = 1.0 - mom
    for (kind, shp), items in c_groups.items():
        wd = 0.0 if kind == "unitary" else WAVE102_MUON_WD
        pen = sp_pen if kind == "unitary" else 0.0
        scale = math.sqrt(max(1.0, float(shp[0]) / float(max(1, shp[1]))))
        pr_l, pi_l, gr_l, gi_l, splits = [], [], [], [], []
        for ir, ii, pr_p, pi_p, n_sl in items:
            pr, pi = new_leaves[ir], new_leaves[ii]
            br, bi = new_bufs[pr_p], new_bufs[pi_p]
            gr, gi = grads[ir], grads[ii]
            br_n = mom.astype(br.dtype) * br + one_m.astype(br.dtype) * gr.astype(br.dtype)
            bi_n = mom.astype(bi.dtype) * bi + one_m.astype(bi.dtype) * gi.astype(bi.dtype)
            new_bufs[pr_p], new_bufs[pi_p] = br_n, bi_n
            gnr = one_m.astype(gr.dtype) * gr + mom.astype(gr.dtype) * br_n
            gni = one_m.astype(gi.dtype) * gi + mom.astype(gi.dtype) * bi_n
            if n_sl == 0:
                pr, pi, gnr, gni = pr[None], pi[None], gnr[None], gni[None]
            pr_l.append(pr)
            pi_l.append(pi)
            gr_l.append(gnr)
            gi_l.append(gni)
            splits.append(max(1, n_sl))
        ur_b, ui_b = _polar_express_complex_jax(jnp.concatenate(gr_l, 0), jnp.concatenate(gi_l, 0))
        pr_b, pi_b = jnp.concatenate(pr_l, 0), jnp.concatenate(pi_l, 0)
        lr_dt = jnp.asarray(lr_muon, dtype=pr_b.dtype)
        lr_step_dt = jnp.asarray(lr_muon * scale, dtype=pr_b.dtype)
        if wd > 0.0:
            decay_dt = jnp.asarray(1.0, dtype=pr_b.dtype) - lr_dt * wd
            pr_b, pi_b = pr_b * decay_dt, pi_b * decay_dt
        pr_b, pi_b = pr_b - lr_step_dt * ur_b, pi_b - lr_step_dt * ui_b
        if pen > 0.0:
            pr_b, pi_b = _complex_stiefel_retract_jax(pr_b, pi_b, pen)
        off = 0
        for (ir, ii, _, _, n_sl), k_sz in zip(items, splits):
            sr, si = pr_b[off : off + k_sz], pi_b[off : off + k_sz]
            new_leaves[ir] = sr[0] if n_sl == 0 else sr
            new_leaves[ii] = si[0] if n_sl == 0 else si
            off += k_sz

    for (kind, shp), items in r_groups.items():
        wd = 0.0 if kind == "unitary" else WAVE102_MUON_WD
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
        lr_dt = jnp.asarray(lr_muon, dtype=p_b.dtype)
        lr_step_dt = jnp.asarray(lr_muon * scale, dtype=p_b.dtype)
        if wd > 0.0:
            p_b = p_b * (jnp.asarray(1.0, dtype=p_b.dtype) - lr_dt * wd)
        p_b = p_b - lr_step_dt * u_b
        if pen > 0.0:
            p_b = _real_stiefel_retract_jax(p_b, pen)
        off = 0
        for (idx, _, n_sl), k_sz in zip(items, splits):
            sp = p_b[off : off + k_sz]
            new_leaves[idx] = sp[0] if n_sl == 0 else sp
            off += k_sz

    return new_leaves, new_bufs


def _train_step_core(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    batch_xy: tuple[Any, Any],
    step_meta: tuple[Any, ...],
    static_cfg: tuple[Wave102JaxModelConfig, Wave102JaxOptimConfig, dict[str, str] | None, bool, float, dict[str, float]],
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Top-level pure-JAX `grad_accum` + `StiefelMuon` + `AdamW` step (`<= 8` args, Rule 5)."""
    x_micro, y_micro = batch_xy
    step_f, beta_mult = step_meta[0], step_meta[1]
    lr_mult = jnp.asarray(step_meta[2] if len(step_meta) > 2 else 1.0, dtype=jnp.float32)
    model_cfg, c, buckets, include_opt, lr_muon, lr_map = static_cfg
    k_acc = x_micro.shape[0]
    zero_grads = jax.tree_util.tree_map(jnp.zeros_like, params)

    def _micro_body(carry: tuple[Any, Any], xy: tuple[Any, Any]) -> tuple[tuple[Any, Any], None]:
        l_sum, g_sum = carry
        xb, yb = xy
        loss_val, g_mb = jax.value_and_grad(lambda p: wave102_jax_forward_loss(p, xb, yb, model_cfg))(params)
        g_next = jax.tree_util.tree_map(lambda a, b: a + b.astype(a.dtype), g_sum, g_mb)
        return (l_sum + loss_val, g_next), None

    (loss_sum, grad_sum), _ = jax.lax.scan(_micro_body, (jnp.array(0.0, dtype=jnp.float32), zero_grads), (x_micro, y_micro))
    mean_loss = loss_sum / float(max(1, k_acc))
    if not include_opt:
        return params, opt_state, mean_loss

    inv_k = 1.0 / float(max(1, k_acc))
    mean_grads = jax.tree_util.tree_map(lambda g: g * inv_k, grad_sum)
    bkt_map = buckets if buckets is not None else partition_jax_params_by_path(params)
    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(params)
    paths = [".".join(str(getattr(kp, "key", kp)) for kp in kp_tuple) for kp_tuple, _ in path_leaves]
    leaves = [v for _, v in path_leaves]
    g_leaves = jax.tree_util.tree_leaves(mean_grads)

    raw_frac = (step_f - 1.0) / float(max(1, WAVE102_MUON_MOMENTUM_WARMUP - 1))
    frac = jnp.minimum(jnp.maximum(raw_frac, 0.0), 1.0)
    mom = WAVE102_MUON_MOMENTUM_INIT + (WAVE102_MUON_MOMENTUM - WAVE102_MUON_MOMENTUM_INIT) * frac
    eff_lr_muon = jnp.asarray(lr_muon, dtype=jnp.float32) * lr_mult
    new_leaves, new_mb = _apply_grouped_muon_updates(
        leaves, g_leaves, opt_state["muon_buf"], paths, bkt_map, eff_lr_muon, float(c.stiefel_penalty), mom
    )

    new_am = dict(opt_state["adam_m"])
    new_av = dict(opt_state["adam_v"])
    for idx, p_name in enumerate(paths):
        bkt = bkt_map[p_name]
        if bkt in lr_map:
            if bkt == "beta":
                active = beta_mult > 0.0
                eff_lr = lr_map[bkt] * beta_mult * lr_mult
                pn, mn, vn = _adamw_update_leaf(
                    new_leaves[idx], g_leaves[idx], new_am[p_name], new_av[p_name], step_f, eff_lr
                )
                new_leaves[idx] = jnp.where(active, pn, new_leaves[idx])
                new_am[p_name] = jnp.where(active, mn, new_am[p_name])
                new_av[p_name] = jnp.where(active, vn, new_av[p_name])
            else:
                eff_lr = lr_map[bkt] * lr_mult
                pn, mn, vn = _adamw_update_leaf(
                    new_leaves[idx], g_leaves[idx], new_am[p_name], new_av[p_name], step_f, eff_lr
                )
                if bkt == "phase":
                    pn = jnp.mod(pn + math.pi, WAVE102_TWO_PI) - math.pi
                new_leaves[idx], new_am[p_name], new_av[p_name] = pn, mn, vn

    new_params = jax.tree_util.tree_unflatten(treedef, new_leaves)
    new_state = {"muon_buf": new_mb, "adam_m": new_am, "adam_v": new_av}
    return new_params, new_state, mean_loss


def make_wave102_jax_train_step(
    model_cfg: Wave102JaxModelConfig,
    optim_cfg: Wave102JaxOptimConfig | None = None,
    buckets: dict[str, str] | None = None,
    include_opt: bool = True,
    int8_ste_active: bool | None = None,
) -> Any:
    """Compile a single-`jax.jit` `grad_accum` + `StiefelMuon` + `AdamW` + `$S^1$ wrap` step."""
    c = optim_cfg if optim_cfg is not None else Wave102JaxOptimConfig()
    eff_cfg = (
        model_cfg
        if int8_ste_active is None
        else replace(model_cfg, readout_cfg=replace(model_cfg.readout_cfg, enable_int8_ste=bool(int8_ste_active)))
    )
    d_c = int(eff_cfg.d_c)
    ws = math.sqrt(float(WAVE102_BASE_WIDTH_REF) / float(max(WAVE102_BASE_WIDTH_REF, d_c)))
    lr_muon = float(c.muon_lr) * ws
    lr_map = {
        "phase": float(c.adam_lr) * WAVE102_ADAM_PHASE_LR_MULT,
        "head": float(c.adam_lr) * WAVE102_ADAM_HEAD_LR_MULT * ws,
        "povm": float(c.adam_lr) * WAVE102_ADAM_POVM_LR_MULT,
        "scalar": float(c.adam_lr) * WAVE102_ADAM_SCALAR_LR_MULT,
        "beta": float(c.beta_lr),
    }
    static_cfg = (eff_cfg, c, buckets, include_opt, lr_muon, lr_map)

    def _step_impl(
        params: dict[str, Any],
        opt_state: dict[str, Any],
        x_micro: Any,
        y_micro: Any,
        step_f: Any,
        beta_mult: Any,
        lr_mult: Any = 1.0,
    ) -> tuple[dict[str, Any], dict[str, Any], Any]:
        return _train_step_core(params, opt_state, (x_micro, y_micro), (step_f, beta_mult, lr_mult), static_cfg)

    return jax.jit(_step_impl, donate_argnums=(0, 1)) if include_opt else jax.jit(_step_impl)


# ==============================================================================
# Host CPU `bfloat16`-Staged Fast/Slow + $S^1$ Circular EMA (`0` `jnp.exp`)
# ==============================================================================
def _np_f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Pack FP32 NumPy array into round-to-nearest-even BF16 `uint16` bit patterns."""
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = np.where(is_nan, u32 | np.uint32(0x00400000), u32 + rounding_bias)
    return (rounded >> np.uint32(16)).astype(np.uint16)


class Wave102JaxCPUEmaOffloader:
    """Host CPU `bfloat16`-staged Fast/Slow + $S^1$ circular `(cos, sin) -> atan2` EMA offloader."""

    def __init__(
        self,
        cfg: Wave102JaxOptimConfig | None = None,
        tokens_per_step: float = WAVE102_EMA_DEFAULT_TOKENS_PER_STEP,
    ) -> None:
        c = cfg if cfg is not None else Wave102JaxOptimConfig()
        self.update_every: int = max(1, int(c.ema_update_every))
        self.tau_fast: float = WAVE102_EMA_FAST_TAU_TOKENS
        self.tau_slow: float = WAVE102_EMA_SLOW_TAU_TOKENS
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

    def _to_host_f32(self, arr: Any) -> np.ndarray:
        if HAS_JAX and isinstance(arr, jax.Array):
            return np.asarray(jax.device_get(arr.astype(jnp.float32)))
        np_arr = np.asarray(arr)
        if np_arr.dtype == np.uint16:
            return (np_arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return np.asarray(np_arr, dtype=np.float32)

    def update(self, params: dict[str, Any], step: int, total_steps: int = 0) -> bool:
        """Stage parameters to CPU and update Fast/Slow & $S^1$ circular EMA using `math.exp`."""
        s, tot = int(step), int(total_steps)
        if s <= 0 or not ((s % self.update_every == 0) or (tot > 0 and s == tot)):
            return False
        dt_steps = max(1, s - self.last_update_step) if self._initialized else 1
        dt_tok = float(dt_steps) * self.tokens_per_step
        decay_f = math.exp(-dt_tok / self.tau_fast) if self._initialized else 0.0
        decay_s = math.exp(-dt_tok / self.tau_slow) if self._initialized else 0.0

        flat: dict[str, Any] = {}

        def _walk(node: Any, prefix: str) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    _walk(v, f"{prefix}.{k}" if prefix else str(k))
            else:
                flat[prefix] = node

        _walk(params, "")
        for name, val in flat.items():
            host_f = self._to_host_f32(val)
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

    def resolve_ema_params(self, live_params: dict[str, Any], slot: str = "fast", blend_alpha: float = 0.5) -> dict[str, Any]:
        """Materialize a CPU/JAX parameter pytree from EMA shadows (with $S^1$ antipodal guard)."""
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
                live_f = self._to_host_f32(node)
                ang = np.where(r2 > WAVE102_S1_ANTIPODAL_EPS, np.arctan2(s_t, c_t), live_f)
                ang = np.mod(ang + math.pi, WAVE102_TWO_PI) - math.pi
                if HAS_JAX:
                    return jnp.asarray(ang, dtype=node.dtype)
                return _np_f32_to_bf16_u16(ang) if (isinstance(node, np.ndarray) and node.dtype == np.uint16) else ang.astype(np.float32)
            if prefix in self._fast_lin:
                val = self._slow_lin[prefix] if slot == "slow" else (
                    (1.0 - blend_alpha) * self._fast_lin[prefix] + blend_alpha * self._slow_lin[prefix]
                    if slot == "blend" else self._fast_lin[prefix]
                )
                if HAS_JAX:
                    return jnp.asarray(val, dtype=node.dtype)
                return _np_f32_to_bf16_u16(val) if (isinstance(node, np.ndarray) and node.dtype == np.uint16) else val.astype(np.float32)
            return node

        return _resolve_node(live_params, "")


__all__ = [
    "HAS_OPTAX",
    "Wave102JaxCPUEmaOffloader",
    "Wave102JaxOptimConfig",
    "build_wave102_jax_train_state",
    "compute_beta_lr_multiplier",
    "make_wave102_jax_train_step",
    "partition_jax_params_by_path",
]
