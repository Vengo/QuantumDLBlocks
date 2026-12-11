r"""Wave 114 Pure-Quantum Speed-to-`3.280` JAX Model Composition: Gate & Highway Damping.

When to Use This Building Block:
- Compose Wave 112/113 (`su2_cayley` entangler + `wy_mode="damped"` Compact-WY + dynamic linear MTP cooldown)
  with `gate_mode="damped"` to eliminate the final three zero-WD `scalar`-Adam blowups uncovered by Wave 113's
  FP32 loss-surface audits (`attn_gate.weight` max 5.75, `ve_gate.weight` max 5.72, `psi0_highway.theta_x0`
  max 57.18):
  1. Scales `attn_gate` and `ve_gate` projections by `1 / sqrt(gate_ch)` (`0.25` at `gate_ch=16`) inside
     `prepare_wave114_step_weights` (hoisted once per optimizer step via `jax.vjp`) so pre-activations stay
     `O(1)` before `2 * rational_sigmoid_01`.
  2. Promotes `blocks.*.attn_gate.weight` and `blocks.*.ve_gate.weight` out of `60x` zero-WD `scalar` Adam
     into `real_muon` (`wd=0.01`, Polar Express), mirroring Wave 112's `756x` Compact-WY curvature fix.
  3. Moves `psi0_highway.theta_x0` out of `60x` zero-WD `scalar` Adam (`lr=0.018`) into calmer `head_root`
     (`25x`, `lr=0.0075`, with cautious weight decay).

Why It Was Built & Provenance (`Wave 114` / `EXPERIMENT_PLAN_133.md` / Rule 4 & Rule 6):
- Composes frozen `src/qdlblocks_jax/wave112_entangler_and_wy.py` without mutating any Wave 95–112 file
  (`0` forbidden ops, `0` `complex64`, exact `bfloat16`/`float32` parity with `wave114_cuda_quantum_gpt.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from qdlblocks_jax.wave103_optax_muon import (
    WAVE103_MUON_MOMENTUM,
    WAVE103_MUON_MOMENTUM_INIT,
    WAVE103_MUON_MOMENTUM_WARMUP,
    WAVE103_REAL_MUON_MIN_DIM,
)
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX
from qdlblocks_jax.wave103_pallas_quantum_gpt import WAVE103_TWO_PI, _flatten_params

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
from qdlblocks_jax.wave107_riemannian_stiefel_muon import (
    WAVE107_GLOBAL_GRAD_CLIP_NORM,
    _clip_and_sanitize_grads_jax,
)
from qdlblocks_jax.wave109_optax_muon import (
    Wave109JaxOptimConfig,
    _adamw_w109_update_leaf,
    _apply_w109_riemannian_muon_updates,
)
from qdlblocks_jax.wave112_entangler_and_wy import (
    Wave112JaxModelConfig,
    build_wave112_jax_train_state,
    init_wave112_aux_state,
    init_wave112_jax_params,
    partition_wave112_jax_params,
    prepare_wave112_step_weights,
    save_wave112_checkpoint_as_torch_pt,
    wave112_forward_loss_from_hoisted,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_133.md Section 3
# ==============================================================================
WAVE114_VALID_GATE_MODES: tuple[str, ...] = ("legacy", "damped")
WAVE114_GATE_CH_MAX: int = 16


@dataclass(frozen=True)
class Wave114JaxModelConfig:
    """Wave 114 JAX model config composing `Wave112JaxModelConfig` with `gate_mode` (`2` fields <= 8)."""

    base: Wave112JaxModelConfig = Wave112JaxModelConfig()
    gate_mode: str = "damped"

    def __post_init__(self) -> None:
        if str(self.gate_mode) not in WAVE114_VALID_GATE_MODES:
            raise ValueError(f"Unsupported gate_mode={self.gate_mode!r}")


def init_wave114_aux_state(cfg: Wave114JaxModelConfig) -> dict[str, Any] | None:
    """Initialize Wave 114 `A2+S2` `aux_state` via Wave 112."""
    return init_wave112_aux_state(cfg.base)


def init_wave114_jax_params(cfg: Wave114JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    """Initialize Wave 114 parameter pytree via Wave 112."""
    return init_wave112_jax_params(cfg.base, seed=int(seed))


def partition_wave114_jax_params(
    params: dict[str, Any], wy_mode: str = "damped", gate_mode: str = "damped"
) -> dict[str, str]:
    """Partition Wave 114 leaves; under `gate_mode='damped'`, promote `attn_gate`/`ve_gate` & calm `theta_x0`."""
    buckets = partition_wave112_jax_params(params, wy_mode=wy_mode)
    if str(gate_mode) != "damped":
        return buckets
    flat = _flatten_params(params)
    for p, arr in flat.items():
        low = p.lower()
        shp = tuple(int(s) for s in arr.shape)
        if (low.endswith(".attn_gate.weight") or low.endswith(".ve_gate.weight")) and len(shp) == 2 and min(shp) >= WAVE103_REAL_MUON_MIN_DIM:
            buckets[p] = "real_muon"
        elif low == "psi0_highway.theta_x0":
            buckets[p] = "head_root"
    return buckets


def build_wave114_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave114JaxModelConfig,
    opt_cfg: Wave109JaxOptimConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize Wave 114 optimizer state & metadata (`real_muon` for `attn_gate`/`ve_gate`, `head_root` for `theta_x0`)."""
    opt_state, opt_meta = build_wave112_jax_train_state(params, model_cfg.base, opt_cfg)
    if str(model_cfg.gate_mode) != "damped":
        return opt_state, opt_meta
    new_buckets = partition_wave114_jax_params(params, wy_mode=model_cfg.base.wy_mode, gate_mode=model_cfg.gate_mode)
    old_buckets = opt_meta["buckets"]
    promoted_muon = [p for p, b in new_buckets.items() if b == "real_muon" and old_buckets.get(p) != "real_muon"]
    flat = _flatten_params(params)
    muon_buf = dict(opt_state["muon_buf"])
    adam_m = dict(opt_state["adam_m"])
    adam_v = dict(opt_state["adam_v"])
    for p in promoted_muon:
        adam_m.pop(p, None)
        adam_v.pop(p, None)
        arr = flat[p]
        muon_buf[p] = jnp.zeros_like(arr) if HAS_JAX else np.zeros_like(arr)
    new_opt_state = {
        "step": opt_state["step"],
        "skipped_steps": opt_state["skipped_steps"],
        "muon_buf": muon_buf,
        "adam_m": adam_m,
        "adam_v": adam_v,
    }
    new_opt_meta = dict(opt_meta)
    new_opt_meta["buckets"] = new_buckets
    return new_opt_state, new_opt_meta


def prepare_wave114_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave114JaxModelConfig,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 114 weights; under `gate_mode='damped'`, scale `attn_gate`/`ve_gate` weights by `1/sqrt(gate_ch)`."""
    hw = prepare_wave112_step_weights(params, aux_state, cfg.base, eval_mode=eval_mode)
    if str(cfg.gate_mode) != "damped":
        return hw
    new_blocks: dict[str, Any] = {}
    for idx_k, blk_w in hw["blocks"].items():
        b_copy = dict(blk_w)
        ag_w = b_copy["attn_gate"]["weight"]
        g_scale = 1.0 / math.sqrt(float(max(1, int(ag_w.shape[1]))))
        b_copy["attn_gate"] = {"weight": (ag_w.astype(jnp.float32) * g_scale).astype(ag_w.dtype)}
        if "ve_gate" in b_copy:
            vg_w = b_copy["ve_gate"]["weight"]
            vg_scale = 1.0 / math.sqrt(float(max(1, int(vg_w.shape[1]))))
            b_copy["ve_gate"] = {"weight": (vg_w.astype(jnp.float32) * vg_scale).astype(vg_w.dtype)}
        new_blocks[idx_k] = b_copy
    return {**hw, "blocks": new_blocks}


def wave114_forward_loss_from_hoisted(
    hoisted_w: dict[str, Any],
    tokens: Any,
    targets: Any,
    cfg: Wave114JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    eval_mode: bool = False,
    return_aux: bool = False,
    mtp_weight_override: Any = None,
) -> Any:
    """Compute scalar Wave 114 CE loss via hoisted Wave 114 weights (`8` args <= 8)."""
    return wave112_forward_loss_from_hoisted(
        hoisted_w,
        tokens,
        targets,
        cfg.base,
        aux_state=aux_state,
        eval_mode=eval_mode,
        return_aux=return_aux,
        mtp_weight_override=mtp_weight_override,
    )


def _w114_train_step_core(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any] | None,
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any],
    model_cfg: Wave114JaxModelConfig,
    opt_meta: dict[str, Any],
    cap_k: int,
) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    """Top-level pure Wave 114 hoisted-VJP grad-accum + Riemannian Muon + AdamW step (`8` args <= 8)."""
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars = sched_args
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_mult = ss if ss.ndim == 0 else ss[0]
    mtp_w_eff = None if ss.ndim == 0 else ss[1]
    buckets = opt_meta["buckets"]
    inv_ga = jnp.asarray(1.0 / float(max(1, int(x_micro.shape[0]))), dtype=jnp.float32)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave114_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave114_forward_loss_from_hoisted(
                hw, xm, ym, model_cfg, aux_state=aux_state, eval_mode=False, return_aux=True, mtp_weight_override=mtp_w_eff
            )
        return (
            wave114_forward_loss_from_hoisted(
                hw, xm, ym, model_cfg, aux_state=aux_state, eval_mode=False, return_aux=False, mtp_weight_override=mtp_w_eff
            ),
            None,
        )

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
    clip_n = float(opt_meta.get("grad_clip_norm", WAVE107_GLOBAL_GRAD_CLIP_NORM))
    grad_leaves, grads_finite = _clip_and_sanitize_grads_jax(jax.tree_util.tree_leaves(grads), clip_n)
    paths = [".".join(str(getattr(kp, "key", kp)) for kp in kpt) for kpt, _ in path_leaves]
    leaves = [lf for _, lf in path_leaves]

    muon_s, phase_s, hroot_s, hfine_s, other_s = lr_scales_5d[0], lr_scales_5d[1], lr_scales_5d[2], lr_scales_5d[3], lr_scales_5d[4]
    new_leaves, new_muon = _apply_w109_riemannian_muon_updates(
        leaves, grad_leaves, opt_state["muon_buf"], paths, opt_meta, lr_mult * muon_s * opt_meta["muon_lr"], mom
    )

    wd_mode = str(opt_meta.get("wd_mode", "cautious"))
    head_wd = float(opt_meta.get("head_wd", 0.0))
    new_adam_m, new_adam_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    adam_bkts = ("phase", "head_root", "head_fine", "povm", "scalar", "beta", "coinc", "attn_gamma")
    for idx_i, p in enumerate(paths):
        bkt = buckets[p]
        if bkt not in adam_bkts:
            continue
        if bkt == "phase":
            lr_leaf, wd_leaf = lr_mult * phase_s * opt_meta["phase"], 0.0
        elif bkt == "head_root":
            lr_leaf, wd_leaf = lr_mult * hroot_s * opt_meta["head_root"], head_wd
        elif bkt == "head_fine":
            lr_leaf, wd_leaf = lr_mult * hfine_s * opt_meta["head_fine"], head_wd
        elif bkt == "beta":
            lr_leaf, wd_leaf = lr_mult * other_s * beta_mult * opt_meta["beta"], 0.0
        else:
            lr_leaf, wd_leaf = lr_mult * other_s * opt_meta[bkt], 0.0
        pn, mn, vn = _adamw_w109_update_leaf(
            new_leaves[idx_i], grad_leaves[idx_i], (new_adam_m[p], new_adam_v[p]), step_f, lr_leaf, (wd_leaf, wd_mode)
        )
        if bkt == "phase":
            pn = jnp.remainder(pn + np.pi, WAVE103_TWO_PI) - np.pi
        new_leaves[idx_i], new_adam_m[p], new_adam_v[p] = pn, mn, vn

    all_new_finite = jnp.array(True)
    for lf in new_leaves:
        all_new_finite = all_new_finite & jnp.all(jnp.isfinite(lf))
    all_ok = jnp.isfinite(loss_sum) & grads_finite & all_new_finite
    safe_leaves = [jnp.where(all_ok, n_lf, o_lf) for n_lf, o_lf in zip(new_leaves, leaves)]
    safe_muon = {k: jnp.where(all_ok, new_muon[k], opt_state["muon_buf"][k]) for k in new_muon}
    safe_adam_m = {k: jnp.where(all_ok, new_adam_m[k], opt_state["adam_m"][k]) for k in new_adam_m}
    safe_adam_v = {k: jnp.where(all_ok, new_adam_v[k], opt_state["adam_v"][k]) for k in new_adam_v}
    step_out = jnp.where(all_ok, step_i, opt_state["step"])
    skip_out = opt_state["skipped_steps"] + jnp.where(all_ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32))
    new_params = jax.tree_util.tree_unflatten(treedef, safe_leaves)
    new_opt = {"step": step_out, "skipped_steps": skip_out, "muon_buf": safe_muon, "adam_m": safe_adam_m, "adam_v": safe_adam_v}
    xc_raw = xc_all[:cap_k] if (cap_k > 0 and xc_all is not None) else jnp.zeros((1,), dtype=jnp.float32)
    xc_cap = jnp.where(all_ok, xc_raw, jnp.zeros_like(xc_raw))
    loss_out = jnp.where(all_ok, loss_sum * inv_ga, jnp.array(0.0, dtype=jnp.float32))
    return new_params, new_opt, loss_out, xc_cap


def make_wave114_jax_train_step(
    model_cfg: Wave114JaxModelConfig,
    opt_meta: dict[str, Any],
    k_capture: int = 0,
) -> Any:
    """Compile ONE `jax.jit` Wave 114 step with `donate_argnums=(0, 1)` (`3` args <= 8)."""
    if not HAS_JAX:
        raise RuntimeError("JAX is required for make_wave114_jax_train_step.")
    cap_k = max(0, int(k_capture))

    @partial(jax.jit, donate_argnums=(0, 1))
    def _train_step(
        params: dict[str, Any],
        opt_state: dict[str, Any],
        aux_state: dict[str, Any] | None,
        x_micro: Any,
        y_micro: Any,
        lr_mult: Any,
        lr_scales_5d: Any,
        step_scalars: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
        return _w114_train_step_core(
            params, opt_state, aux_state, (x_micro, y_micro), (lr_mult, lr_scales_5d, step_scalars), model_cfg, opt_meta, cap_k
        )

    return _train_step


def save_wave114_checkpoint_as_torch_pt(
    params: dict[str, Any],
    cfg: Wave114JaxModelConfig,
    ckpt_path: Path,
    aux_state: dict[str, Any] | None = None,
) -> Path:
    """Save Wave 114 checkpoint as PyTorch `.pt` with `gate_mode` metadata (`4` args <= 8)."""
    out_p = save_wave112_checkpoint_as_torch_pt(params, cfg.base, ckpt_path, aux_state)
    blob = torch.load(str(out_p), map_location="cpu", weights_only=False)
    blob["arch"] = f"wave114_{cfg.base.entangler_mode}_{cfg.base.wy_mode}_{cfg.gate_mode}"
    blob["cfg"]["gate_mode"] = str(cfg.gate_mode)
    torch.save(blob, str(out_p))
    return out_p
