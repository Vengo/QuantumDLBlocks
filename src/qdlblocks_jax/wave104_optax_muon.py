r"""Wave 104 Hoisted `grad_accum` + Batched `StiefelMuon` + `AdamW` + Lossless `A2` `e-means` Permutation.

When to Use This Building Block:
- Use `build_wave104_jax_train_state`, `make_wave104_jax_train_step`, and
  `apply_a2_emeans_assignment_step` to train all Wave 104 modes (`full_rank`, `12L`,
  `adaptive_povm` [`A2`], `s1_squeeze`, `s2_coinc`) on Cloud TPU `v5e-1` and CPU/XLA.

Why It Was Built & Provenance (`Wave 104` / `EXPERIMENT_PLAN_124.md` / Rule 6):
- Composes Wave 103's frozen batched `PolarExpress` & `AdamW` primitives (`wave103_optax_muon.py`)
  without modifying Wave 103, adding clean parameter routing for `w_root`/`w_fine` (`head`),
  `p_tail` (`real_unitary`), `sq_proj`/`povm_theta_*` (`povm`), `coinc_raw`/`beta_fine_raw` (`beta`),
  and exact lossless fine-row + AdamW-moment permutation on the single post-warmup `e-means` assignment.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import numpy as np

from .wave103_optax_muon import (
    WAVE103_ADAM_DEFAULT_LR,
    WAVE103_ADAM_HEAD_LR_MULT,
    WAVE103_ADAM_PHASE_LR_MULT,
    WAVE103_ADAM_POVM_LR_MULT,
    WAVE103_ADAM_SCALAR_LR_MULT,
    WAVE103_BASE_WIDTH_REF,
    WAVE103_BETA_DEFAULT_LR,
    WAVE103_BETA_FREEZE_STEPS,
    WAVE103_BETA_RAMP_END,
    WAVE103_EMA_UPDATE_EVERY,
    WAVE103_MUON_DEFAULT_LR,
    WAVE103_MUON_MOMENTUM,
    WAVE103_MUON_MOMENTUM_INIT,
    WAVE103_MUON_MOMENTUM_WARMUP,
    WAVE103_REAL_MUON_MIN_DIM,
    WAVE103_STIEFEL_PENALTY,
    Wave103JaxCPUEmaOffloader,
    Wave103JaxOptimConfig,
    _adamw_update_leaf,
    _apply_batched_muon_updates,
    _compute_beta_lr_mult_jax,
)
from .wave103_pallas_kernels import HAS_JAX
from .wave103_pallas_quantum_gpt import WAVE103_TWO_PI, _leaf_to_torch_tensor, _torch_tensor_to_leaf
from .wave104_emeans_adaptive_povm import (
    Wave104SphericalEMeansTracker,
    permute_fine_table_lossless_np,
)
from .wave104_sharpening_and_model import (
    Wave104JaxModelConfig,
    prepare_wave104_step_weights,
    wave104_forward_loss_from_hoisted,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_124.md Section 3
# ==============================================================================
WAVE104_MUON_DEFAULT_LR: float = WAVE103_MUON_DEFAULT_LR
WAVE104_ADAM_DEFAULT_LR: float = WAVE103_ADAM_DEFAULT_LR
WAVE104_BETA_DEFAULT_LR: float = WAVE103_BETA_DEFAULT_LR
WAVE104_BETA_FREEZE_STEPS: int = WAVE103_BETA_FREEZE_STEPS
WAVE104_BETA_RAMP_END: int = WAVE103_BETA_RAMP_END
WAVE104_EMA_UPDATE_EVERY: int = WAVE103_EMA_UPDATE_EVERY


@dataclass(frozen=True)
class Wave104JaxOptimConfig:
    """Wave 104 optimizer configuration (`9` fields)."""

    muon_lr: float = WAVE104_MUON_DEFAULT_LR
    adam_lr: float = WAVE104_ADAM_DEFAULT_LR
    beta_lr: float = WAVE104_BETA_DEFAULT_LR
    beta_freeze_steps: int = WAVE104_BETA_FREEZE_STEPS
    beta_ramp_end_step: int = WAVE104_BETA_RAMP_END
    stiefel_penalty: float = WAVE103_STIEFEL_PENALTY
    ema_update_every: int = WAVE104_EMA_UPDATE_EVERY
    grad_accum_steps: int = 16
    head_adam_fp32_mv: bool = True


def _classify_w104_leaf(path: str, arr_shape: tuple[int, ...], all_paths: set[str]) -> str:
    low = path.lower()
    if "phase_fp32" in low:
        return "phase"
    if any(low.endswith(k) or f".{k}" in low for k in ("b_raw", "beta_raw", "coinc_raw", "beta_fine_raw")):
        return "beta"
    if any(k in low for k in ("w_vocab", "w_root", "w_fine")):
        return "head"
    if (low.endswith("p_tail") or ".p_tail" in low) and len(arr_shape) == 2:
        return "real_unitary"
    if any(k in low for k in ("povm_theta", "lo_bias", "vac_proj", "lo_proj", "sq_proj")):
        return "povm"
    if path.endswith("_re") and (path[:-3] + "_im") in all_paths and len(arr_shape) in (2, 3):
        is_unit = any(k in low for k in ("u_a", "u_b", "compact_wy", "stiefel_up", "lift_proj", "unitary"))
        return "complex_unitary_re" if is_unit else "complex_free_re"
    if path.endswith("_im") and (path[:-3] + "_re") in all_paths and len(arr_shape) in (2, 3):
        is_unit = any(k in low for k in ("u_a", "u_b", "compact_wy", "stiefel_up", "lift_proj", "unitary"))
        return "complex_unitary_im" if is_unit else "complex_free_im"
    if len(arr_shape) >= 2 and min(arr_shape[-2], arr_shape[-1]) >= WAVE103_REAL_MUON_MIN_DIM and "gate" not in low:
        return "real_muon"
    return "scalar"


def partition_wave104_jax_params(params: dict[str, Any]) -> dict[str, str]:
    """Return `{dotted_path: bucket_name}` covering `100%` of Wave 104 parameter leaves."""
    flat_paths: dict[str, tuple[int, ...]] = {}

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for k in sorted(node.keys()):
                _walk(node[k], f"{prefix}.{k}" if prefix else str(k))
        else:
            flat_paths[prefix] = tuple(node.shape) if HAS_JAX else tuple(np.asarray(node).shape)

    _walk(params, "")
    all_set = set(flat_paths.keys())
    return {p: _classify_w104_leaf(p, shp, all_set) for p, shp in flat_paths.items()}


def build_wave104_jax_train_state(
    params: dict[str, Any], model_cfg: Wave104JaxModelConfig, optim_cfg: Wave104JaxOptimConfig | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize Wave 104 optimizer state (`step`, `muon_buf`, `adam_m/v`) and LR metadata."""
    c = optim_cfg if optim_cfg is not None else Wave104JaxOptimConfig()
    buckets = partition_wave104_jax_params(params)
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


def _wave104_grad_accum_and_update(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any] | None,
    batch_pair: tuple[Any, Any],
    lr_mult: Any,
    static_bundle: tuple[Wave104JaxModelConfig, Wave103JaxOptimConfig, dict[str, Any], int],
) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    """Top-level pure step body (`6` args <= 8, Rule 5) for `make_wave104_jax_train_step`."""
    model_cfg, w103_ocfg, opt_meta, cap_k = static_bundle
    x_micro, y_micro = batch_pair
    buckets = opt_meta["buckets"]
    inv_ga = 1.0 / float(max(1, int(x_micro.shape[0])))
    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave104_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave104_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, return_aux=True)
        return wave104_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, return_aux=False), None

    vg_fn = jax.value_and_grad(_micro_loss, has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)

    def _scan_body(carry: tuple[Any, Any], xs: tuple[Any, Any]) -> tuple[tuple[Any, Any], Any]:
        (loss_m, xc_m), g_m = vg_fn(hoisted_w, xs[0], xs[1])
        return (carry[0] + loss_m, jax.tree_util.tree_map(lambda ga, gm: ga + gm.astype(jnp.float32), carry[1], g_m)), xc_m

    (loss_sum, g_hoist_sum), xc_all = jax.lax.scan(_scan_body, (jnp.array(0.0, dtype=jnp.float32), init_g), (x_micro, y_micro))
    g_hoist_avg = jax.tree_util.tree_map(lambda g, w: (g * inv_ga).astype(w.dtype), g_hoist_sum, hoisted_w)
    (grads,) = hoist_vjp(g_hoist_avg)

    step_i = opt_state["step"] + jnp.array(1, dtype=jnp.int32)
    step_f = step_i.astype(jnp.float32)
    beta_mult = _compute_beta_lr_mult_jax(step_f, w103_ocfg)
    m_frac = jnp.minimum(1.0, jnp.maximum(0.0, step_f / float(max(1, WAVE103_MUON_MOMENTUM_WARMUP))))
    mom = jnp.asarray(WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32) + m_frac * jnp.asarray(
        WAVE103_MUON_MOMENTUM - WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32
    )

    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(params)
    grad_leaves = jax.tree_util.tree_leaves(grads)
    paths = [".".join(str(getattr(kp, "key", kp)) for kp in kpt) for kpt, _ in path_leaves]
    leaves = [lf for _, lf in path_leaves]

    new_leaves, new_muon = _apply_batched_muon_updates(
        leaves, grad_leaves, opt_state["muon_buf"], paths, buckets,
        lr_mult * opt_meta["muon_lr"], float(opt_meta["stiefel_penalty"]), mom,
    )
    new_adam_m, new_adam_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for idx_i, p in enumerate(paths):
        bkt = buckets[p]
        if bkt in ("phase", "head", "povm", "scalar", "beta"):
            lr_leaf = (lr_mult * beta_mult * opt_meta["beta"]) if bkt == "beta" else (lr_mult * opt_meta[bkt])
            pn, mn, vn = _adamw_update_leaf(new_leaves[idx_i], grad_leaves[idx_i], new_adam_m[p], new_adam_v[p], step_f, lr_leaf)
            if bkt == "phase":
                pn = jnp.remainder(pn + math.pi, WAVE103_TWO_PI) - math.pi
            new_leaves[idx_i], new_adam_m[p], new_adam_v[p] = pn, mn, vn

    new_params = jax.tree_util.tree_unflatten(treedef, new_leaves)
    new_opt = {"step": step_i, "muon_buf": new_muon, "adam_m": new_adam_m, "adam_v": new_adam_v}
    xc_cap = xc_all[:cap_k] if (cap_k > 0 and xc_all is not None) else jnp.zeros((1,), dtype=jnp.float32)
    return new_params, new_opt, loss_sum * inv_ga, xc_cap


def make_wave104_jax_train_step(
    model_cfg: Wave104JaxModelConfig,
    optim_cfg: Wave104JaxOptimConfig,
    opt_meta: dict[str, Any],
    k_capture: int = 0,
) -> Any:
    """Build single-`jax.jit` hoisted-`w_eff` `grad_accum` + optimizer step (`4` args <= 8)."""
    w103_ocfg = Wave103JaxOptimConfig(
        muon_lr=optim_cfg.muon_lr,
        adam_lr=optim_cfg.adam_lr,
        beta_lr=optim_cfg.beta_lr,
        beta_freeze_steps=optim_cfg.beta_freeze_steps,
        beta_ramp_end_step=optim_cfg.beta_ramp_end_step,
        stiefel_penalty=optim_cfg.stiefel_penalty,
        ema_update_every=optim_cfg.ema_update_every,
        grad_accum_steps=optim_cfg.grad_accum_steps,
        head_adam_fp32_mv=optim_cfg.head_adam_fp32_mv,
    )
    bundle = (model_cfg, w103_ocfg, opt_meta, max(0, int(k_capture)))

    @partial(jax.jit, donate_argnums=(0, 1))
    def _train_step(
        params: dict[str, Any], opt_state: dict[str, Any], aux_state: dict[str, Any] | None, x_micro: Any, y_micro: Any, lr_mult: Any
    ) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
        return _wave104_grad_accum_and_update(params, opt_state, aux_state, (x_micro, y_micro), lr_mult, bundle)

    return _train_step


def apply_a2_emeans_assignment_step(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any],
    tracker: Wave104SphericalEMeansTracker,
    ema_offloader: Wave103JaxCPUEmaOffloader | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, float]]:
    """Run single post-warmup `e-means` balanced assignment with exact lossless fine-row + AdamW copy."""
    old_tc = np.asarray(aux_state["tok_cluster"], dtype=np.int32)
    old_ts = np.asarray(aux_state["tok_slot"], dtype=np.int32)
    new_tc, new_ts, new_mask, new_s2t, metrics = tracker.compute_balanced_assignment()

    v_head = int(tracker.v_head)
    ro = dict(params["readout"])
    w_fine_old = _leaf_to_torch_tensor(ro["w_fine"]).float().numpy()
    th_fine_old = _leaf_to_torch_tensor(ro["povm_theta_fine"]).float().numpy()
    want_bf16 = _leaf_to_torch_tensor(ro["w_fine"]).dtype == np.dtype("object") or str(_leaf_to_torch_tensor(ro["w_fine"]).dtype) == "torch.bfloat16"

    w_fine_new = permute_fine_table_lossless_np(w_fine_old, old_tc, old_ts, new_tc, new_ts, v_head)
    th_fine_new = permute_fine_table_lossless_np(th_fine_old, old_tc, old_ts, new_tc, new_ts, v_head)

    # Align the K cluster root detectors smoothly to the converged e-means centroids
    w_root_np = _leaf_to_torch_tensor(ro["w_root"]).float().numpy()
    w_root_np[v_head : v_head + tracker.k_cl] = tracker.centroids.astype(np.float32)

    import torch

    def _arr_to_leaf(arr: np.ndarray, as_bf16: bool) -> Any:
        t = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True))
        return _torch_tensor_to_leaf(t.to(torch.bfloat16) if as_bf16 else t)

    ro["w_fine"] = _arr_to_leaf(w_fine_new, want_bf16)
    ro["povm_theta_fine"] = _arr_to_leaf(th_fine_new, False)
    ro["w_root"] = _arr_to_leaf(w_root_np, want_bf16)
    new_params = {**params, "readout": ro}

    new_m, new_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for key in ("readout.w_fine", "readout.povm_theta_fine"):
        if key in new_m:
            m_old = _leaf_to_torch_tensor(new_m[key]).float().numpy()
            v_old = _leaf_to_torch_tensor(new_v[key]).float().numpy()
            m_bf16 = str(_leaf_to_torch_tensor(new_m[key]).dtype) == "torch.bfloat16"
            new_m[key] = _arr_to_leaf(permute_fine_table_lossless_np(m_old, old_tc, old_ts, new_tc, new_ts, v_head), m_bf16)
            new_v[key] = _arr_to_leaf(permute_fine_table_lossless_np(v_old, old_tc, old_ts, new_tc, new_ts, v_head), m_bf16)
    if "readout.w_root" in new_m:
        mr = _leaf_to_torch_tensor(new_m["readout.w_root"]).float().numpy()
        vr = _leaf_to_torch_tensor(new_v["readout.w_root"]).float().numpy()
        r_bf16 = str(_leaf_to_torch_tensor(new_m["readout.w_root"]).dtype) == "torch.bfloat16"
        mr[v_head : v_head + tracker.k_cl] = 0.0
        vr[v_head : v_head + tracker.k_cl] = 0.0
        new_m["readout.w_root"] = _arr_to_leaf(mr, r_bf16)
        new_v["readout.w_root"] = _arr_to_leaf(vr, r_bf16)
    new_opt = {**opt_state, "adam_m": new_m, "adam_v": new_v}

    new_aux = {
        "tok_cluster": jnp.asarray(new_tc, dtype=jnp.int32) if HAS_JAX else new_tc,
        "tok_slot": jnp.asarray(new_ts, dtype=jnp.int32) if HAS_JAX else new_ts,
        "slot_mask": jnp.asarray(new_mask, dtype=jnp.float32) if HAS_JAX else new_mask,
        "slot_to_tok": jnp.asarray(new_s2t, dtype=jnp.int32) if HAS_JAX else new_s2t,
    }

    # Snap EMA offloader fine/root entries cleanly so EMA never blends incompatible slot indices
    if ema_offloader is not None and getattr(ema_offloader, "_initialized", False):
        for k, arr in (("readout.w_fine", w_fine_new), ("readout.povm_theta_fine", th_fine_new), ("readout.w_root", w_root_np)):
            if k in ema_offloader._fast_lin:
                ema_offloader._fast_lin[k] = arr.astype(np.float32).copy()
                ema_offloader._slow_lin[k] = arr.astype(np.float32).copy()

    return new_params, new_opt, new_aux, metrics


__all__ = [
    "WAVE104_ADAM_DEFAULT_LR",
    "WAVE104_BETA_DEFAULT_LR",
    "WAVE104_BETA_FREEZE_STEPS",
    "WAVE104_BETA_RAMP_END",
    "WAVE104_EMA_UPDATE_EVERY",
    "WAVE104_MUON_DEFAULT_LR",
    "Wave103JaxCPUEmaOffloader",
    "Wave104JaxOptimConfig",
    "apply_a2_emeans_assignment_step",
    "build_wave104_jax_train_state",
    "make_wave104_jax_train_step",
    "partition_wave104_jax_params",
]
