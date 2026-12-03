r"""Wave 105 Token-Invariant Optimizer, `p_tail`-Retracted CPU $S^1$ EMA, & Critical-Batch Ramp Step.

When to Use This Building Block:
- Use `Wave105TokenInvariantCPUEmaOffloader`, `build_wave105_jax_train_state`,
  `make_wave105_jax_train_step`, and `apply_a2s2_emeans_assignment_step` for Wave 105
  `32K -> 64K -> 128K` progressive-batch runs across `s2_coinc` and `a2_s2`.

Why It Was Built & Provenance (`Wave 105` / `EXPERIMENT_PLAN_125.md` / Rule 6):
- Fixes two concrete Wave 104 gaps without touching frozen/Wave 95-104 files:
  1. Token-invariant EMA decay & token-indexed `b_raw` freeze/ramp across changing batch sizes (`32K/64K/128K`).
  2. Exact Stiefel polar retraction of `readout.p_tail` inside CPU EMA export (fixing W104 `A2` EMA lagging raw).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import numpy as np
import torch

from .wave103_optax_muon import (
    WAVE103_ADAM_DEFAULT_LR,
    WAVE103_ADAM_HEAD_LR_MULT,
    WAVE103_ADAM_PHASE_LR_MULT,
    WAVE103_ADAM_POVM_LR_MULT,
    WAVE103_ADAM_SCALAR_LR_MULT,
    WAVE103_BASE_WIDTH_REF,
    WAVE103_BETA_DEFAULT_LR,
    WAVE103_MUON_DEFAULT_LR,
    WAVE103_MUON_MOMENTUM,
    WAVE103_MUON_MOMENTUM_INIT,
    WAVE103_MUON_MOMENTUM_WARMUP,
    WAVE103_REAL_MUON_MIN_DIM,
    WAVE103_STIEFEL_PENALTY,
    _adamw_update_leaf,
    _apply_batched_muon_updates,
)
from .wave103_pallas_kernels import HAS_JAX
from .wave103_pallas_quantum_gpt import (
    WAVE103_TWO_PI,
    _flatten_params,
    _leaf_to_torch_tensor,
    _torch_tensor_to_leaf,
    _unflatten_params,
)
from .wave104_emeans_adaptive_povm import (
    Wave104SphericalEMeansTracker,
    permute_fine_table_lossless_np,
)
from .wave105_a2s2_and_capped_beta import (
    Wave105JaxModelConfig,
    prepare_wave105_step_weights,
    wave105_forward_loss_from_hoisted,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_125.md Section 3
# ==============================================================================
WAVE105_MUON_DEFAULT_LR: float = WAVE103_MUON_DEFAULT_LR
WAVE105_ADAM_DEFAULT_LR: float = WAVE103_ADAM_DEFAULT_LR
WAVE105_BETA_DEFAULT_LR: float = WAVE103_BETA_DEFAULT_LR
WAVE105_BETA_FREEZE_TOKENS: int = 6_553_600
WAVE105_BETA_RAMP_END_TOKENS: int = 26_214_400
WAVE105_EMA_HORIZON_TOKENS: int = 16_384_000
WAVE105_EMA_UPDATE_EVERY_TOKENS: int = 262_144


@dataclass(frozen=True)
class Wave105JaxOptimConfig:
    """Wave 105 token-invariant optimizer config (`<= 10` fields)."""

    muon_lr: float = WAVE105_MUON_DEFAULT_LR
    adam_lr: float = WAVE105_ADAM_DEFAULT_LR
    beta_lr: float = WAVE105_BETA_DEFAULT_LR
    beta_freeze_tokens: int = WAVE105_BETA_FREEZE_TOKENS
    beta_ramp_end_tokens: int = WAVE105_BETA_RAMP_END_TOKENS
    stiefel_penalty: float = WAVE103_STIEFEL_PENALTY
    ema_horizon_tokens: int = WAVE105_EMA_HORIZON_TOKENS
    ema_update_every_tokens: int = WAVE105_EMA_UPDATE_EVERY_TOKENS
    head_adam_fp32_mv: bool = True


def _polar_retract_2d_np(mat: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(mat.astype(np.float32), full_matrices=False)
    return (u @ vt).astype(np.float32)


class Wave105TokenInvariantCPUEmaOffloader:
    """Token-invariant CPU $S^1$ circular + Stiefel `p_tail`-retracted EMA offloader (`0` TPU HBM)."""

    def __init__(self, horizon_tokens: int = WAVE105_EMA_HORIZON_TOKENS) -> None:
        self.horizon_tokens = max(1, int(horizon_tokens))
        self.last_tokens_seen: int = 0
        self._initialized: bool = False
        self._lin: dict[str, np.ndarray] = {}
        self._ph_cos: dict[str, np.ndarray] = {}
        self._ph_sin: dict[str, np.ndarray] = {}
        self._orig_bf16: dict[str, bool] = {}

    def update(self, params: dict[str, Any], tokens_seen: int) -> None:
        """Update CPU EMA shadows using algebraic token-invariant decay `1 / (1 + d_tok / horizon)`."""
        flat = _flatten_params(params)
        d_tok = max(1, int(tokens_seen) - int(self.last_tokens_seen))
        decay = 1.0 / (1.0 + float(d_tok) / float(self.horizon_tokens))
        alpha = 1.0 - decay
        self.last_tokens_seen = int(tokens_seen)

        if not self._initialized:
            for k, v in flat.items():
                t = _leaf_to_torch_tensor(v)
                self._orig_bf16[k] = t.dtype == torch.bfloat16
                arr = t.float().numpy()
                if "phase_fp32" in k.lower():
                    self._ph_cos[k] = np.cos(arr).astype(np.float32)
                    self._ph_sin[k] = np.sin(arr).astype(np.float32)
                else:
                    self._lin[k] = np.array(arr, dtype=np.float32, copy=True)
            self._initialized = True
            return

        for k, v in flat.items():
            arr = _leaf_to_torch_tensor(v).float().numpy()
            if "phase_fp32" in k.lower():
                self._ph_cos[k] = decay * self._ph_cos[k] + alpha * np.cos(arr).astype(np.float32)
                self._ph_sin[k] = decay * self._ph_sin[k] + alpha * np.sin(arr).astype(np.float32)
            else:
                self._lin[k] = decay * self._lin[k] + alpha * arr

    def export_params(self) -> dict[str, Any]:
        """Reconstruct JAX/NumPy parameter pytree with exact $S^1$ phases and Stiefel-retracted `p_tail`."""
        flat_out: dict[str, Any] = {}
        for k, arr in self._lin.items():
            out_arr = _polar_retract_2d_np(arr) if (k.endswith("p_tail") and arr.ndim == 2) else arr
            t = torch.from_numpy(np.asarray(out_arr, dtype=np.float32))
            flat_out[k] = _torch_tensor_to_leaf(t.to(torch.bfloat16) if self._orig_bf16.get(k, False) else t)
        for k in self._ph_cos:
            ang = np.arctan2(self._ph_sin[k], self._ph_cos[k]).astype(np.float32)
            ang = np.mod(ang + math.pi, WAVE103_TWO_PI) - math.pi
            flat_out[k] = _torch_tensor_to_leaf(torch.from_numpy(np.asarray(ang, dtype=np.float32)))
        return _unflatten_params(flat_out)

    def pack_as_torch_tensors(self) -> dict[str, Any]:
        """Zero-OOM `bf16` `torch.Tensor` serialization (safe for 0-D scalars on `47 GB` VMs)."""
        def _pack(d: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
            out: dict[str, torch.Tensor] = {}
            for k, v in d.items():
                t = torch.from_numpy(np.asarray(v, dtype=np.float32))
                out[k] = t.to(torch.bfloat16) if t.ndim >= 2 else t.clone()
            return out

        return {
            "initialized": self._initialized,
            "horizon_tokens": self.horizon_tokens,
            "last_tokens_seen": self.last_tokens_seen,
            "orig_bf16": dict(self._orig_bf16),
            "lin": _pack(self._lin),
            "ph_cos": _pack(self._ph_cos),
            "ph_sin": _pack(self._ph_sin),
        }

    def unpack_from_torch_tensors_(self, blob: dict[str, Any]) -> None:
        """Restore CPU EMA state from `pack_as_torch_tensors` payload."""
        self._initialized = bool(blob.get("initialized", False))
        self.horizon_tokens = int(blob.get("horizon_tokens", self.horizon_tokens))
        self.last_tokens_seen = int(blob.get("last_tokens_seen", 0))
        self._orig_bf16 = dict(blob.get("orig_bf16", {}))
        self._lin = {k: v.float().cpu().numpy().copy() for k, v in blob.get("lin", {}).items()}
        self._ph_cos = {k: v.float().cpu().numpy().copy() for k, v in blob.get("ph_cos", {}).items()}
        self._ph_sin = {k: v.float().cpu().numpy().copy() for k, v in blob.get("ph_sin", {}).items()}


def _classify_w105_leaf(path: str, arr_shape: tuple[int, ...], all_paths: set[str]) -> str:
    low = path.lower()
    if "phase_fp32" in low:
        return "phase"
    if any(low.endswith(k) or f".{k}" in low for k in ("b_raw", "beta_raw", "coinc_raw", "coinc_fine_raw", "beta_fine_raw")):
        return "beta"
    if any(k in low for k in ("w_vocab", "w_root", "w_fine")):
        return "head"
    if (low.endswith("p_tail") or ".p_tail" in low) and len(arr_shape) == 2:
        return "real_unitary"
    if any(k in low for k in ("povm_theta", "lo_bias", "vac_proj", "lo_proj")):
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


def partition_wave105_jax_params(params: dict[str, Any]) -> dict[str, str]:
    """Return `{dotted_path: bucket_name}` covering `100%` of Wave 105 parameter leaves."""
    flat_paths: dict[str, tuple[int, ...]] = {}

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for k in sorted(node.keys()):
                _walk(node[k], f"{prefix}.{k}" if prefix else str(k))
        else:
            flat_paths[prefix] = tuple(node.shape) if HAS_JAX else tuple(np.asarray(node).shape)

    _walk(params, "")
    all_set = set(flat_paths.keys())
    return {p: _classify_w105_leaf(p, shp, all_set) for p, shp in flat_paths.items()}


def build_wave105_jax_train_state(
    params: dict[str, Any], model_cfg: Wave105JaxModelConfig, optim_cfg: Wave105JaxOptimConfig | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize Wave 105 optimizer state (`step`, `muon_buf`, `adam_m/v`) and LR metadata."""
    c = optim_cfg if optim_cfg is not None else Wave105JaxOptimConfig()
    buckets = partition_wave105_jax_params(params)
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


def _wave105_grad_accum_and_update(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any] | None,
    batch_pair: tuple[Any, Any],
    sched_pair: tuple[Any, Any],
    static_bundle: tuple[Wave105JaxModelConfig, dict[str, Any], int],
) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    """Top-level pure step body (`6` args <= 8, Rule 5) supporting token-indexed `beta_mult` & ramp `lr_mult`."""
    model_cfg, opt_meta, cap_k = static_bundle
    x_micro, y_micro = batch_pair
    lr_mult, beta_mult = sched_pair
    buckets = opt_meta["buckets"]
    inv_ga = 1.0 / float(max(1, int(x_micro.shape[0])))
    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave105_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave105_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, return_aux=True)
        return wave105_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, return_aux=False), None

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


def compute_token_beta_mult(tokens_seen: int, optim_cfg: Wave105JaxOptimConfig) -> float:
    """Token-invariant `b_raw`/`coinc_raw` freeze (`<= 6.55M`) & linear ramp (`6.55M..26.21M`)."""
    frz = int(optim_cfg.beta_freeze_tokens)
    end = max(frz + 1, int(optim_cfg.beta_ramp_end_tokens))
    if int(tokens_seen) <= frz:
        return 0.0
    if int(tokens_seen) >= end:
        return 1.0
    return float(int(tokens_seen) - frz) / float(end - frz)


def make_wave105_jax_train_step(
    model_cfg: Wave105JaxModelConfig, opt_meta: dict[str, Any], k_capture: int = 0
) -> Any:
    """Build single-`jax.jit` hoisted-weight `grad_accum` + optimizer step (`3` args <= 8)."""
    bundle = (model_cfg, opt_meta, max(0, int(k_capture)))

    @partial(jax.jit, donate_argnums=(0, 1))
    def _train_step(
        params: dict[str, Any],
        opt_state: dict[str, Any],
        aux_state: dict[str, Any] | None,
        x_micro: Any,
        y_micro: Any,
        lr_mult: Any,
        beta_mult: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
        return _wave105_grad_accum_and_update(params, opt_state, aux_state, (x_micro, y_micro), (lr_mult, beta_mult), bundle)

    return _train_step


def apply_a2s2_emeans_assignment_step(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any],
    tracker: Wave104SphericalEMeansTracker,
    ema_offloader: Wave105TokenInvariantCPUEmaOffloader | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, float]]:
    """Run single post-warmup `e-means` balanced assignment with lossless fine-row + AdamW + EMA snap."""
    old_tc = np.asarray(aux_state["tok_cluster"], dtype=np.int32)
    old_ts = np.asarray(aux_state["tok_slot"], dtype=np.int32)
    new_tc, new_ts, new_mask, new_s2t, metrics = tracker.compute_balanced_assignment()

    v_head = int(tracker.v_head)
    ro = dict(params["readout"])
    w_fine_t = _leaf_to_torch_tensor(ro["w_fine"])
    want_bf16 = w_fine_t.dtype == torch.bfloat16
    w_fine_new = permute_fine_table_lossless_np(w_fine_t.float().numpy(), old_tc, old_ts, new_tc, new_ts, v_head)
    th_fine_new = permute_fine_table_lossless_np(_leaf_to_torch_tensor(ro["povm_theta_fine"]).float().numpy(), old_tc, old_ts, new_tc, new_ts, v_head)

    w_root_np = _leaf_to_torch_tensor(ro["w_root"]).float().numpy()
    w_root_np[v_head : v_head + tracker.k_cl] = tracker.centroids.astype(np.float32)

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
            mt = _leaf_to_torch_tensor(new_m[key])
            vt = _leaf_to_torch_tensor(new_v[key])
            new_m[key] = _arr_to_leaf(permute_fine_table_lossless_np(mt.float().numpy(), old_tc, old_ts, new_tc, new_ts, v_head), mt.dtype == torch.bfloat16)
            new_v[key] = _arr_to_leaf(permute_fine_table_lossless_np(vt.float().numpy(), old_tc, old_ts, new_tc, new_ts, v_head), vt.dtype == torch.bfloat16)
    if "readout.w_root" in new_m:
        mt = _leaf_to_torch_tensor(new_m["readout.w_root"])
        vt = _leaf_to_torch_tensor(new_v["readout.w_root"])
        mr, vr = mt.float().numpy(), vt.float().numpy()
        mr[v_head : v_head + tracker.k_cl] = 0.0
        vr[v_head : v_head + tracker.k_cl] = 0.0
        new_m["readout.w_root"] = _arr_to_leaf(mr, mt.dtype == torch.bfloat16)
        new_v["readout.w_root"] = _arr_to_leaf(vr, vt.dtype == torch.bfloat16)
    new_opt = {**opt_state, "adam_m": new_m, "adam_v": new_v}

    new_aux = {
        "tok_cluster": jnp.asarray(new_tc, dtype=jnp.int32) if HAS_JAX else new_tc,
        "tok_slot": jnp.asarray(new_ts, dtype=jnp.int32) if HAS_JAX else new_ts,
        "slot_mask": jnp.asarray(new_mask, dtype=jnp.float32) if HAS_JAX else new_mask,
        "slot_to_tok": jnp.asarray(new_s2t, dtype=jnp.int32) if HAS_JAX else new_s2t,
    }
    if ema_offloader is not None and ema_offloader._initialized:
        for k, arr in (("readout.w_fine", w_fine_new), ("readout.povm_theta_fine", th_fine_new), ("readout.w_root", w_root_np)):
            if k in ema_offloader._lin:
                ema_offloader._lin[k] = arr.astype(np.float32).copy()
    return new_params, new_opt, new_aux, metrics


__all__ = [
    "WAVE105_ADAM_DEFAULT_LR",
    "WAVE105_BETA_DEFAULT_LR",
    "WAVE105_BETA_FREEZE_TOKENS",
    "WAVE105_BETA_RAMP_END_TOKENS",
    "WAVE105_EMA_HORIZON_TOKENS",
    "WAVE105_EMA_UPDATE_EVERY_TOKENS",
    "WAVE105_MUON_DEFAULT_LR",
    "Wave105JaxOptimConfig",
    "Wave105TokenInvariantCPUEmaOffloader",
    "apply_a2s2_emeans_assignment_step",
    "build_wave105_jax_train_state",
    "compute_token_beta_mult",
    "make_wave105_jax_train_step",
    "partition_wave105_jax_params",
]
