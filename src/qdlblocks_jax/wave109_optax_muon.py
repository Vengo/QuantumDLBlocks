r"""Wave 109 Optimizer & Async Manifold EMA: Decoupled Buckets, Cautious WD, Unitary `NS-2`, & Coalesced CPU EMA.

When to Use This Building Block:
- Use `partition_wave109_jax_params`, `build_wave109_jax_train_state`, `make_wave109_jax_train_step`,
  and `Wave109AsyncManifoldCPUEmaOffloader` for all Wave 109 (`EXPERIMENT_PLAN_129.md`) Track B
  and Track A training runs without modifying frozen `wave103_optax_muon.py`, `wave105_optax_muon.py`,
  or `wave107_riemannian_stiefel_muon.py`.

Why It Was Built & Provenance (`Wave 109` / `EXPERIMENT_PLAN_129.md` / Rule 6):
- Solves the optimizer, MFU, and geometry bottlenecks audited in Wave 108:
  1. **Decoupled Parameter Buckets (Arm c)**: Separates `coinc` (`coinc_raw`, `coinc_fine_raw`,
     `beta_fine_raw` — unfrozen from Step 0) from `beta` (`b_raw`, `beta_raw`), separates
     `attn_gamma` (`attn_gamma_raw`, `wd=0.0`, unfrozen from Step 0), and splits `head_root`
     (`w_root`/`w_vocab`) vs `head_fine` (`w_fine`) and `phase` (`wd=0.0` always).
  2. **Unitary Manifold Protection**: Keeps `compact_wy.proj_k` and `ve_banks.*.lift_proj` strictly
     inside `complex_unitary` with exact tangent projection + `NS-2` polar retraction, with
     optional tangent-projected unitary anchor decay $\Pi_{T_W}(W - W_0)$.
  3. **Cautious Weight Decay & Module-Decoupled Batch-Ramp `lr_scales_5d`**: Applies cautious WD
     (`mask = (p * u > 0)`) on `complex_free`, `real_muon`, `head_root`, `head_fine` while
     enforcing `0.0` WD on `phase_tables`, `1d_scalar`, and `g_raw`.
  4. **Async Coalesced CPU EMA (`Wave109AsyncManifoldCPUEmaOffloader`)**: Eliminates Wave 108's
     `-27.1%` live MFU drop by replacing ~120 synchronous per-leaf `device_get` calls with ONE
     coalesced `jax.device_get` + background `ThreadPoolExecutor(1)` CPU accumulation at
     `>= 2,097,152`-token cadence, performing SVD polar retraction cleanly at eval/export.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import numpy as np
import torch

from qdlblocks.optim.muon import StiefelMuon

from .wave103_optax_muon import (
    WAVE103_ADAM_BETA1,
    WAVE103_ADAM_BETA2,
    WAVE103_ADAM_EPS,
    WAVE103_ADAM_HEAD_LR_MULT,
    WAVE103_ADAM_PHASE_LR_MULT,
    WAVE103_ADAM_POVM_LR_MULT,
    WAVE103_ADAM_SCALAR_LR_MULT,
    WAVE103_BASE_WIDTH_REF,
    WAVE103_MUON_MOMENTUM,
    WAVE103_MUON_MOMENTUM_INIT,
    WAVE103_MUON_MOMENTUM_WARMUP,
    WAVE103_MUON_WD,
    WAVE103_REAL_MUON_MIN_DIM,
    _polar_express_complex_jax,
    _polar_express_real_jax,
)
from .wave103_pallas_kernels import HAS_JAX
from .wave103_pallas_quantum_gpt import (
    WAVE103_TWO_PI,
    _flatten_params,
    _leaf_to_torch_tensor,
    _torch_tensor_to_leaf,
    _unflatten_params,
)
from .wave105_optax_muon import (
    WAVE105_BETA_FREEZE_TOKENS,
    WAVE105_BETA_RAMP_END_TOKENS,
    WAVE105_EMA_HORIZON_TOKENS,
)
from .wave106_muon_lr_and_a2s2 import WAVE106_DEFAULT_ADAM_LR, WAVE106_DEFAULT_BETA_LR, WAVE106_DEFAULT_MUON_LR
from .wave107_riemannian_stiefel_muon import (
    WAVE107_GLOBAL_GRAD_CLIP_NORM,
    WAVE107_STIEFEL_NS_RETRACT_STEPS,
    WAVE107_STIEFEL_UNIT_SCALE,
    _clip_and_sanitize_grads_jax,
    _polar_retract_complex_ns2_jax,
    _polar_retract_complex_np,
    _polar_retract_real_np,
    _polar_retract_real_ns2_jax,
    _project_complex_tangent_jax,
    _project_real_tangent_jax,
)
from .wave109_pallas_model import (
    Wave109JaxModelConfig,
    prepare_wave109_step_weights,
    wave109_forward_loss_from_hoisted,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_129.md Section 3
# ==============================================================================
WAVE109_EMA_UPDATE_EVERY_TOKENS: int = 2_097_152
WAVE109_EMA_HORIZON_TOKENS: int = WAVE105_EMA_HORIZON_TOKENS
WAVE109_INT8_DELTA_TOL: float = 0.0
WAVE109_DEFAULT_CAUTIOUS_WD: float = WAVE103_MUON_WD
WAVE109_DEFAULT_HEAD_WD: float = 0.0
WAVE109_DEFAULT_UNITARY_ANCHOR_DECAY: float = 0.0
WAVE109_VALID_WD_MODES: tuple[str, ...] = ("standard", "cautious")
WAVE109_UNITARY_LEAF_MARKERS: tuple[str, ...] = (
    "u_a",
    "u_b",
    "compact_wy",
    "stiefel_up",
    "lift_proj",
    "unitary",
)


@dataclass(frozen=True)
class Wave109JaxOptimConfig:
    """Decoupled Wave 109 optimizer config (`0` WD on phase/scalars/g_raw, cautious WD on free/head)."""

    muon_lr: float = WAVE106_DEFAULT_MUON_LR
    adam_lr: float = WAVE106_DEFAULT_ADAM_LR
    phase_lr: float = 0.0
    head_root_lr: float = 0.0
    head_fine_lr: float = 0.0
    beta_lr: float = WAVE106_DEFAULT_BETA_LR
    coinc_lr: float = 0.0
    attn_gamma_lr: float = 0.0
    beta_freeze_tokens: int = WAVE105_BETA_FREEZE_TOKENS
    beta_ramp_end_tokens: int = WAVE105_BETA_RAMP_END_TOKENS
    ema_horizon_tokens: int = WAVE109_EMA_HORIZON_TOKENS
    ema_update_every_tokens: int = WAVE109_EMA_UPDATE_EVERY_TOKENS
    wd_mode: str = "cautious"
    muon_wd: float = WAVE109_DEFAULT_CAUTIOUS_WD
    head_wd: float = WAVE109_DEFAULT_HEAD_WD
    unitary_anchor_decay: float = WAVE109_DEFAULT_UNITARY_ANCHOR_DECAY
    grad_clip_norm: float = WAVE107_GLOBAL_GRAD_CLIP_NORM

    def __post_init__(self) -> None:
        if str(self.wd_mode) not in WAVE109_VALID_WD_MODES:
            raise ValueError(f"Unsupported wd_mode={self.wd_mode!r}")


def _classify_w109_leaf(path: str, arr_shape: tuple[int, ...], all_paths: set[str]) -> str:
    """Classify every Wave 109 leaf (`compact_wy.proj_k` & `lift_proj` stay in `complex_unitary`)."""
    low = path.lower()
    if "phase_fp32" in low:
        return "phase"
    if any(low.endswith(k) or f".{k}" in low for k in ("b_raw", "beta_raw")):
        return "beta"
    if any(low.endswith(k) or f".{k}" in low for k in ("coinc_raw", "coinc_fine_raw", "beta_fine_raw")):
        return "coinc"
    if low.endswith("attn_gamma_raw") or ".attn_gamma_raw" in low:
        return "attn_gamma"
    if any(k in low for k in ("w_vocab", "w_root")):
        return "head_root"
    if "w_fine" in low:
        return "head_fine"
    if (low.endswith("p_tail") or ".p_tail" in low) and len(arr_shape) == 2:
        return "real_unitary"
    if any(k in low for k in ("povm_theta", "lo_bias", "vac_proj", "lo_proj")):
        return "povm"
    if path.endswith("_re") and (path[:-3] + "_im") in all_paths and len(arr_shape) in (2, 3):
        is_unit = any(k in low for k in WAVE109_UNITARY_LEAF_MARKERS)
        return "complex_unitary_re" if is_unit else "complex_free_re"
    if path.endswith("_im") and (path[:-3] + "_re") in all_paths and len(arr_shape) in (2, 3):
        is_unit = any(k in low for k in WAVE109_UNITARY_LEAF_MARKERS)
        return "complex_unitary_im" if is_unit else "complex_free_im"
    if len(arr_shape) >= 2 and min(arr_shape[-2], arr_shape[-1]) >= WAVE103_REAL_MUON_MIN_DIM and "gate" not in low:
        return "real_muon"
    return "scalar"


def partition_wave109_jax_params(params: dict[str, Any]) -> dict[str, str]:
    """Return `{dotted_path: bucket_name}` covering 100% of Wave 109 parameter leaves."""
    flat_paths: dict[str, tuple[int, ...]] = {}

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for k in sorted(node.keys()):
                _walk(node[k], f"{prefix}.{k}" if prefix else str(k))
        else:
            flat_paths[prefix] = tuple(node.shape) if HAS_JAX else tuple(np.asarray(node).shape)

    _walk(params, "")
    all_set = set(flat_paths.keys())
    return {p: _classify_w109_leaf(p, shp, all_set) for p, shp in flat_paths.items()}


def resolve_wave109_effective_lrs(model_cfg: Wave109JaxModelConfig, optim_cfg: Wave109JaxOptimConfig) -> dict[str, float]:
    """Compute width-scaled decoupled plateau LRs and WD policy (`0` JAX required)."""
    d_c = int(model_cfg.d_c)
    ws = math.sqrt(float(WAVE103_BASE_WIDTH_REF) / float(max(WAVE103_BASE_WIDTH_REF, d_c)))
    adam_base = float(optim_cfg.adam_lr)
    beta_base = float(optim_cfg.beta_lr)
    return {
        "width_scale": ws,
        "muon_lr": float(optim_cfg.muon_lr) * ws,
        "phase": float(optim_cfg.phase_lr) if float(optim_cfg.phase_lr) > 0.0 else adam_base * WAVE103_ADAM_PHASE_LR_MULT,
        "head_root": float(optim_cfg.head_root_lr)
        if float(optim_cfg.head_root_lr) > 0.0
        else adam_base * WAVE103_ADAM_HEAD_LR_MULT * ws,
        "head_fine": float(optim_cfg.head_fine_lr)
        if float(optim_cfg.head_fine_lr) > 0.0
        else adam_base * WAVE103_ADAM_HEAD_LR_MULT * ws,
        "povm": adam_base * WAVE103_ADAM_POVM_LR_MULT,
        "scalar": adam_base * WAVE103_ADAM_SCALAR_LR_MULT,
        "beta": beta_base,
        "coinc": float(optim_cfg.coinc_lr) if float(optim_cfg.coinc_lr) > 0.0 else beta_base,
        "attn_gamma": float(optim_cfg.attn_gamma_lr) if float(optim_cfg.attn_gamma_lr) > 0.0 else beta_base,
        "muon_wd": float(optim_cfg.muon_wd),
        "head_wd": float(optim_cfg.head_wd),
        "unitary_anchor_decay": float(optim_cfg.unitary_anchor_decay),
    }


def _host_or_jax_zeros_like(arr: Any, want_f32: bool = False) -> Any:
    shp = tuple(arr.shape) if HAS_JAX else tuple(np.asarray(arr).shape)
    if HAS_JAX:
        dt = jnp.float32 if want_f32 else jnp.asarray(arr).dtype
        return jnp.zeros(shp, dtype=dt)
    np_dt = np.float32 if want_f32 else np.asarray(arr).dtype
    return np.zeros(shp, dtype=np_dt)


def build_wave109_jax_train_state(
    params: dict[str, Any], model_cfg: Wave109JaxModelConfig, optim_cfg: Wave109JaxOptimConfig | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize Wave 109 optimizer state (`step`, `skipped_steps`, `muon_buf`, `adam_m/v`) & metadata."""
    c = optim_cfg if optim_cfg is not None else Wave109JaxOptimConfig()
    buckets = partition_wave109_jax_params(params)
    flat = _flatten_params(params)
    muon_bufs: dict[str, Any] = {}
    adam_ms: dict[str, Any] = {}
    adam_vs: dict[str, Any] = {}
    muon_bkts = {
        "complex_free_re",
        "complex_free_im",
        "complex_unitary_re",
        "complex_unitary_im",
        "real_unitary",
        "real_muon",
    }
    adam_bkts = {"phase", "head_root", "head_fine", "povm", "scalar", "beta", "coinc", "attn_gamma"}
    for p, leaf in flat.items():
        bkt = buckets[p]
        if bkt in muon_bkts:
            muon_bufs[p] = _host_or_jax_zeros_like(leaf, want_f32=False)
        elif bkt in adam_bkts:
            adam_ms[p] = _host_or_jax_zeros_like(leaf, want_f32=True)
            adam_vs[p] = _host_or_jax_zeros_like(leaf, want_f32=True)
        else:
            raise ValueError(f"Unassigned Wave 109 bucket {bkt!r} for leaf {p!r}")

    lrs = resolve_wave109_effective_lrs(model_cfg, c)
    step_z = jnp.array(0, dtype=jnp.int32) if HAS_JAX else np.array(0, dtype=np.int32)
    skip_z = jnp.array(0, dtype=jnp.int32) if HAS_JAX else np.array(0, dtype=np.int32)
    opt_state = {"step": step_z, "skipped_steps": skip_z, "muon_buf": muon_bufs, "adam_m": adam_ms, "adam_v": adam_vs}
    opt_meta = {
        "buckets": buckets,
        "wd_mode": str(c.wd_mode),
        "grad_clip_norm": float(c.grad_clip_norm),
        **lrs,
    }
    return opt_state, opt_meta


def _apply_cautious_or_standard_wd_jax(p: Any, upd: Any, lr_step: Any, wd: float, wd_mode: str) -> Any:
    """Apply `0` WD when `wd <= 0`, standard decoupled WD, or cautious `(p * upd > 0)` WD."""
    if float(wd) <= 0.0:
        return (p.astype(jnp.float32) - lr_step * upd.astype(jnp.float32)).astype(p.dtype)
    p_f, u_f = p.astype(jnp.float32), upd.astype(jnp.float32)
    if str(wd_mode) == "cautious":
        mask = (p_f * u_f) > 0.0
        dec = jnp.where(mask, float(wd) * p_f, 0.0)
        return (p_f - lr_step * (u_f + dec)).astype(p.dtype)
    decay = 1.0 - lr_step * float(wd)
    return (p_f * decay - lr_step * u_f).astype(p.dtype)


def _adamw_w109_update_leaf(
    p: Any, g: Any, mv: tuple[Any, Any], step_f: Any, lr_f: Any, wd_spec: tuple[float, str]
) -> tuple[Any, Any, Any]:
    """AdamW leaf update with `0.0` WD for `phase`/`scalar`/`g_raw` and optional cautious WD on heads."""
    m, v = mv
    wd_val, wd_mode = wd_spec
    b1, b2, eps = WAVE103_ADAM_BETA1, WAVE103_ADAM_BETA2, WAVE103_ADAM_EPS
    g_f = g.astype(m.dtype)
    m_new = jnp.asarray(b1, dtype=m.dtype) * m + jnp.asarray(1.0 - b1, dtype=m.dtype) * g_f
    v_new = jnp.asarray(b2, dtype=v.dtype) * v + jnp.asarray(1.0 - b2, dtype=v.dtype) * (g_f * g_f)
    bc1 = 1.0 - (b1 ** step_f)
    bc2 = 1.0 - (b2 ** step_f)
    step_sz = lr_f / jnp.maximum(bc1, 1.0e-12)
    denom = jnp.sqrt(v_new.astype(jnp.float32)) * jax.lax.rsqrt(jnp.maximum(bc2, 1.0e-12)) + eps
    upd = m_new.astype(jnp.float32) / denom
    p_new = _apply_cautious_or_standard_wd_jax(p, upd, step_sz, float(wd_val), wd_mode)
    return p_new, m_new, v_new


def _apply_w109_complex_unitary_jax(
    leaves: list[Any],
    grads: list[Any],
    new_bufs: dict[str, Any],
    items: list[tuple[int, int, str, str, int]],
    lr_muon: Any,
    sched_pair: tuple[Any, float],
) -> None:
    """Stacked tangent-space Riemannian `StiefelMuon` + `NS-2` polar retraction (`6` args <= 8)."""
    mom, anchor_decay = sched_pair
    one_m = 1.0 - mom
    wr_l, wi_l, gr_l, gi_l, br_l, bi_l, splits = [], [], [], [], [], [], []
    for ir, ii, pr_p, pi_p, n_sl in items:
        wr, wi = leaves[ir], leaves[ii]
        gr, gi = grads[ir], grads[ii]
        br, bi = new_bufs[pr_p], new_bufs[pi_p]
        if n_sl == 0:
            wr, wi, gr, gi, br, bi = wr[None], wi[None], gr[None], gi[None], br[None], bi[None]
        wr_l.append(wr)
        wi_l.append(wi)
        gr_l.append(gr)
        gi_l.append(gi)
        br_l.append(br)
        bi_l.append(bi)
        splits.append(max(1, n_sl))

    wr_s, wi_s = jnp.concatenate(wr_l, 0), jnp.concatenate(wi_l, 0)
    gr_s, gi_s = jnp.concatenate(gr_l, 0), jnp.concatenate(gi_l, 0)
    br_s, bi_s = jnp.concatenate(br_l, 0), jnp.concatenate(bi_l, 0)
    flipped = int(wr_s.shape[-2]) < int(wr_s.shape[-1])
    if flipped:
        wr_s, wi_s = jnp.swapaxes(wr_s, -2, -1), -jnp.swapaxes(wi_s, -2, -1)
        gr_s, gi_s = jnp.swapaxes(gr_s, -2, -1), -jnp.swapaxes(gi_s, -2, -1)
        br_s, bi_s = jnp.swapaxes(br_s, -2, -1), -jnp.swapaxes(bi_s, -2, -1)

    b_raw_r = mom.astype(br_s.dtype) * br_s + one_m.astype(br_s.dtype) * gr_s.astype(br_s.dtype)
    b_raw_i = mom.astype(bi_s.dtype) * bi_s + one_m.astype(bi_s.dtype) * gi_s.astype(bi_s.dtype)
    bt_r, bt_i = _project_complex_tangent_jax(wr_s, wi_s, b_raw_r, b_raw_i)
    g_raw_r = one_m.astype(gr_s.dtype) * gr_s + mom.astype(gr_s.dtype) * bt_r
    g_raw_i = one_m.astype(gi_s.dtype) * gi_s + mom.astype(gi_s.dtype) * bt_i
    gt_r, gt_i = _project_complex_tangent_jax(wr_s, wi_s, g_raw_r, g_raw_i)

    u0_r, u0_i = _polar_express_complex_jax(gt_r, gt_i)
    ut_r, ut_i = _project_complex_tangent_jax(wr_s, wi_s, u0_r, u0_i)
    if float(anchor_decay) > 0.0:
        n_c = int(wr_s.shape[-1])
        eye_r = jnp.eye(n_c, dtype=wr_s.dtype)[None, :, :]
        pad_rows = int(wr_s.shape[-2]) - n_c
        w0_r = jnp.pad(eye_r, ((0, 0), (0, pad_rows), (0, 0))) if pad_rows > 0 else eye_r
        w0_r = jnp.broadcast_to(w0_r, wr_s.shape)
        anc_r, anc_i = _project_complex_tangent_jax(wr_s, wi_s, wr_s - w0_r, wi_s)
        ut_r = ut_r + float(anchor_decay) * anc_r.astype(ut_r.dtype)
        ut_i = ut_i + float(anchor_decay) * anc_i.astype(ut_i.dtype)

    lr_dt = jnp.asarray(lr_muon * WAVE107_STIEFEL_UNIT_SCALE, dtype=wr_s.dtype)
    x0_r = wr_s - lr_dt * ut_r.astype(wr_s.dtype)
    x0_i = wi_s - lr_dt * ut_i.astype(wi_s.dtype)
    wn_r, wn_i = _polar_retract_complex_ns2_jax(x0_r, x0_i, WAVE107_STIEFEL_NS_RETRACT_STEPS)
    bt_r, bt_i = _project_complex_tangent_jax(wn_r, wn_i, bt_r, bt_i)
    if flipped:
        wn_r, wn_i = jnp.swapaxes(wn_r, -2, -1), -jnp.swapaxes(wn_i, -2, -1)
        bt_r, bt_i = jnp.swapaxes(bt_r, -2, -1), -jnp.swapaxes(bt_i, -2, -1)

    off = 0
    for (ir, ii, pr_p, pi_p, n_sl), k_sz in zip(items, splits):
        wr_o, wi_o = wn_r[off : off + k_sz], wn_i[off : off + k_sz]
        br_o, bi_o = bt_r[off : off + k_sz], bt_i[off : off + k_sz]
        leaves[ir] = wr_o[0] if n_sl == 0 else wr_o
        leaves[ii] = wi_o[0] if n_sl == 0 else wi_o
        new_bufs[pr_p] = br_o[0] if n_sl == 0 else br_o
        new_bufs[pi_p] = bi_o[0] if n_sl == 0 else bi_o
        off += k_sz


def _apply_w109_complex_free_jax(
    leaves: list[Any],
    grads: list[Any],
    new_bufs: dict[str, Any],
    items: list[tuple[int, int, str, str, int, bool]],
    lr_muon: Any,
    wd_bundle: tuple[Any, float, str],
) -> None:
    """Stacked Joint-Complex Polar Express Muon with cautious/standard WD (`6` args <= 8)."""
    mom, wd_val, wd_mode = wd_bundle
    one_m = 1.0 - mom
    gr_l, gi_l, splits = [], [], []
    for ir, ii, pr_p, pi_p, n_sl, flip_t in items:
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
    for (ir, ii, _, _, n_sl, flip_t), k_sz in zip(items, splits):
        ur_i, ui_i = ur_b[off : off + k_sz], ui_b[off : off + k_sz]
        if flip_t:
            ur_i, ui_i = jnp.swapaxes(ur_i, -2, -1), -jnp.swapaxes(ui_i, -2, -1)
        pr_i, pi_i = leaves[ir], leaves[ii]
        if n_sl == 0:
            pr_i, pi_i = pr_i[None], pi_i[None]
        m_orig, n_orig = int(pr_i.shape[-2]), int(pr_i.shape[-1])
        scale = math.sqrt(max(1.0, float(m_orig) / float(max(1, n_orig))))
        lr_step = jnp.asarray(lr_muon * scale, dtype=jnp.float32)
        pr_i = _apply_cautious_or_standard_wd_jax(pr_i, ur_i, lr_step, float(wd_val), wd_mode)
        pi_i = _apply_cautious_or_standard_wd_jax(pi_i, ui_i, lr_step, float(wd_val), wd_mode)
        leaves[ir] = pr_i[0] if n_sl == 0 else pr_i
        leaves[ii] = pi_i[0] if n_sl == 0 else pi_i
        off += k_sz


def _apply_w109_riemannian_muon_updates(
    leaves: list[Any],
    grads: list[Any],
    muon_buf_dict: dict[str, Any],
    paths: list[str],
    opt_meta: dict[str, Any],
    lr_muon: Any,
    mom: Any,
) -> tuple[list[Any], dict[str, Any]]:
    """Apply Wave 109 Riemannian `StiefelMuon` (`unitary`) & cautious-WD Muon (`free`) (`7` args <= 8)."""
    buckets = opt_meta["buckets"]
    wd_val = float(opt_meta.get("muon_wd", WAVE109_DEFAULT_CAUTIOUS_WD))
    wd_mode = str(opt_meta.get("wd_mode", "cautious"))
    anchor_decay = float(opt_meta.get("unitary_anchor_decay", 0.0))

    new_leaves, new_bufs = list(leaves), dict(muon_buf_dict)
    path_to_idx = {p: i for i, p in enumerate(paths)}
    cu_groups: dict[tuple[int, int], list[tuple[int, int, str, str, int]]] = {}
    cf_groups: dict[tuple[int, int], list[tuple[int, int, str, str, int, bool]]] = {}
    r_groups: dict[tuple[str, tuple[int, ...]], list[tuple[int, str, int]]] = {}

    for idx, p in enumerate(paths):
        bkt, arr = buckets[p], leaves[idx]
        if bkt == "complex_unitary_re":
            p_im = p[:-3] + "_im"
            shp = (int(arr.shape[-2]), int(arr.shape[-1]))
            cu_groups.setdefault(shp, []).append((idx, path_to_idx[p_im], p, p_im, arr.shape[0] if arr.ndim == 3 else 0))
        elif bkt == "complex_free_re":
            p_im = p[:-3] + "_im"
            m_d, n_d = int(arr.shape[-2]), int(arr.shape[-1])
            flip_t = m_d > n_d
            canon = (n_d, m_d) if flip_t else (m_d, n_d)
            cf_groups.setdefault(canon, []).append((idx, path_to_idx[p_im], p, p_im, arr.shape[0] if arr.ndim == 3 else 0, flip_t))
        elif bkt in ("real_unitary", "real_muon"):
            kind = "unitary" if bkt == "real_unitary" else "free"
            r_groups.setdefault((kind, tuple(arr.shape[-2:])), []).append((idx, p, arr.shape[0] if arr.ndim == 3 else 0))

    for items in cu_groups.values():
        _apply_w109_complex_unitary_jax(new_leaves, grads, new_bufs, items, lr_muon, (mom, anchor_decay))
    for items in cf_groups.values():
        _apply_w109_complex_free_jax(new_leaves, grads, new_bufs, items, lr_muon, (mom, wd_val, wd_mode))

    one_m = 1.0 - mom
    for (kind, shp), items in r_groups.items():
        p_l, g_l, b_l, splits = [], [], [], []
        for idx, p_name, n_sl in items:
            p_a, b_a, g_a = new_leaves[idx], new_bufs[p_name], grads[idx]
            if n_sl == 0:
                p_a, b_a, g_a = p_a[None], b_a[None], g_a[None]
            p_l.append(p_a)
            b_l.append(b_a)
            g_l.append(g_a)
            splits.append(max(1, n_sl))
        p_s, b_s, g_s = jnp.concatenate(p_l, 0), jnp.concatenate(b_l, 0), jnp.concatenate(g_l, 0)
        b_raw = mom.astype(b_s.dtype) * b_s + one_m.astype(b_s.dtype) * g_s.astype(b_s.dtype)
        if kind == "unitary":
            flipped = int(p_s.shape[-2]) < int(p_s.shape[-1])
            if flipped:
                p_s, b_raw, g_s = jnp.swapaxes(p_s, -2, -1), jnp.swapaxes(b_raw, -2, -1), jnp.swapaxes(g_s, -2, -1)
            bt = _project_real_tangent_jax(p_s, b_raw)
            gt = _project_real_tangent_jax(p_s, one_m.astype(g_s.dtype) * g_s + mom.astype(g_s.dtype) * bt)
            ut = _project_real_tangent_jax(p_s, _polar_express_real_jax(gt))
            x0 = p_s - jnp.asarray(lr_muon * WAVE107_STIEFEL_UNIT_SCALE, dtype=p_s.dtype) * ut.astype(p_s.dtype)
            pn = _polar_retract_real_ns2_jax(x0, WAVE107_STIEFEL_NS_RETRACT_STEPS)
            bt = _project_real_tangent_jax(pn, bt)
            if flipped:
                pn, bt = jnp.swapaxes(pn, -2, -1), jnp.swapaxes(bt, -2, -1)
        else:
            bt = b_raw
            u_b = _polar_express_real_jax(one_m.astype(g_s.dtype) * g_s + mom.astype(g_s.dtype) * bt)
            scale = math.sqrt(max(1.0, float(shp[0]) / float(max(1, shp[1]))))
            pn = _apply_cautious_or_standard_wd_jax(
                p_s, u_b, jnp.asarray(lr_muon * scale, dtype=jnp.float32), wd_val, wd_mode
            )
        off = 0
        for (idx, p_name, n_sl), k_sz in zip(items, splits):
            po, bo = pn[off : off + k_sz], bt[off : off + k_sz]
            new_leaves[idx] = po[0] if n_sl == 0 else po
            new_bufs[p_name] = bo[0] if n_sl == 0 else bo
            off += k_sz
    return new_leaves, new_bufs


def _wave109_grad_accum_and_update(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any] | None,
    batch_pair: tuple[Any, Any],
    sched_pair: tuple[Any, Any, Any],
    static_bundle: tuple[Wave109JaxModelConfig, dict[str, Any], int],
) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    """Wave 109 Riemannian step body with decoupled `lr_scales_5d`, cautious WD, & `isfinite` (`6` args)."""
    model_cfg, opt_meta, cap_k = static_bundle
    x_micro, y_micro = batch_pair
    lr_mult, lr_scales_5d, beta_mult = sched_pair
    buckets = opt_meta["buckets"]
    inv_ga = 1.0 / float(max(1, int(x_micro.shape[0])))
    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave109_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave109_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, return_aux=True)
        return wave109_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, return_aux=False), None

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

    muon_s, phase_s, hroot_s, hfine_s, other_s = (
        lr_scales_5d[0],
        lr_scales_5d[1],
        lr_scales_5d[2],
        lr_scales_5d[3],
        lr_scales_5d[4],
    )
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
            pn = jnp.remainder(pn + math.pi, WAVE103_TWO_PI) - math.pi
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


def make_wave109_jax_train_step(model_cfg: Wave109JaxModelConfig, opt_meta: dict[str, Any], k_capture: int = 0) -> Any:
    """Compile ONE `jax.jit` Wave 109 step with `donate_argnums=(0, 1)` (`<= 8` args)."""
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
        beta_mult: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
        return _wave109_grad_accum_and_update(
            params,
            opt_state,
            aux_state,
            (x_micro, y_micro),
            (lr_mult, lr_scales_5d, beta_mult),
            (model_cfg, opt_meta, cap_k),
        )

    return _train_step


# ==============================================================================
# Async Coalesced CPU Manifold EMA Offloader (Fixes Live MFU Drop!)
# ==============================================================================
def _coalesced_snapshot_to_host(params: dict[str, Any]) -> tuple[list[str], list[np.ndarray], list[bool]]:
    """Fetch ALL parameter leaves in ONE single `jax.device_get` call (`0` per-leaf D2H round-trips)."""
    flat = _flatten_params(params)
    keys = list(flat.keys())
    orig_bf16: list[bool] = []

    if HAS_JAX:
        packed: list[Any] = []
        for k in keys:
            v = flat[k]
            is_bf16 = isinstance(v, jax.Array) and v.dtype == jnp.bfloat16
            if not is_bf16 and isinstance(v, np.ndarray) and v.dtype == np.uint16:
                is_bf16 = True
            orig_bf16.append(is_bf16)
            if isinstance(v, jax.Array) and v.dtype == jnp.bfloat16:
                packed.append(jax.lax.bitcast_convert_type(v, jnp.uint16))
            else:
                packed.append(v)
        host_vals = jax.device_get(packed)
        arrs = [np.array(x, copy=True) for x in host_vals]
        return keys, arrs, orig_bf16

    arrs_np: list[np.ndarray] = []
    for k in keys:
        t = _leaf_to_torch_tensor(flat[k])
        is_bf16 = t.dtype == torch.bfloat16
        orig_bf16.append(is_bf16)
        arrs_np.append(t.view(torch.uint16).numpy().copy() if is_bf16 else t.numpy().copy())
    return keys, arrs_np, orig_bf16


def _host_raw_to_f32(raw_arr: np.ndarray, is_bf16: bool) -> np.ndarray:
    if is_bf16 and raw_arr.dtype == np.uint16:
        return torch.from_numpy(np.ascontiguousarray(raw_arr)).view(torch.bfloat16).float().numpy()
    return np.asarray(raw_arr, dtype=np.float32)


class Wave109AsyncManifoldCPUEmaOffloader:
    """Async coalesced CPU EMA with $S^1$ phase averaging & polar retraction at eval/export."""

    def __init__(self, horizon_tokens: int = WAVE109_EMA_HORIZON_TOKENS, async_enabled: bool = True) -> None:
        self.horizon_tokens = max(1, int(horizon_tokens))
        self.async_enabled = bool(async_enabled)
        self.last_tokens_seen: int = 0
        self._initialized: bool = False
        self._lin: dict[str, np.ndarray] = {}
        self._ph_cos: dict[str, np.ndarray] = {}
        self._ph_sin: dict[str, np.ndarray] = {}
        self._orig_bf16: dict[str, bool] = {}
        self._pool: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=1) if self.async_enabled else None
        self._pending: Future[None] | None = None

    def _accumulate_snapshot(self, keys: list[str], raw_arrs: list[np.ndarray], bf16_flags: list[bool], tokens_seen: int) -> None:
        d_tok = max(1, int(tokens_seen) - int(self.last_tokens_seen))
        decay = 1.0 / (1.0 + float(d_tok) / float(self.horizon_tokens))
        alpha = 1.0 - decay
        self.last_tokens_seen = int(tokens_seen)

        if not self._initialized:
            for k, raw_a, is_b in zip(keys, raw_arrs, bf16_flags):
                self._orig_bf16[k] = bool(is_b)
                arr = _host_raw_to_f32(raw_a, is_b)
                if "phase_fp32" in k.lower():
                    self._ph_cos[k] = np.cos(arr).astype(np.float32)
                    self._ph_sin[k] = np.sin(arr).astype(np.float32)
                else:
                    self._lin[k] = np.array(arr, dtype=np.float32, copy=True)
            self._initialized = True
            return

        for k, raw_a, is_b in zip(keys, raw_arrs, bf16_flags):
            arr = _host_raw_to_f32(raw_a, is_b)
            if "phase_fp32" in k.lower():
                self._ph_cos[k] = decay * self._ph_cos[k] + alpha * np.cos(arr).astype(np.float32)
                self._ph_sin[k] = decay * self._ph_sin[k] + alpha * np.sin(arr).astype(np.float32)
            else:
                self._lin[k] = decay * self._lin[k] + alpha * arr

    def update(self, params: dict[str, Any], tokens_seen: int) -> bool:
        """Snapshot params in ONE `device_get`; return False if prior background step still running."""
        if self._pending is not None:
            if not self._pending.done():
                return False
            self._pending.result()
            self._pending = None

        keys, raw_arrs, bf16_flags = _coalesced_snapshot_to_host(params)
        if self._pool is not None and self._initialized:
            self._pending = self._pool.submit(self._accumulate_snapshot, keys, raw_arrs, bf16_flags, int(tokens_seen))
        else:
            self._accumulate_snapshot(keys, raw_arrs, bf16_flags, int(tokens_seen))
        return True

    def wait_pending(self) -> None:
        """Drain any in-flight CPU EMA update before eval, checkpointing, or shutdown."""
        if self._pending is not None:
            self._pending.result()
            self._pending = None

    def close(self) -> None:
        """Wait for pending EMA work and shut down the background worker cleanly."""
        self.wait_pending()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def export_params(self) -> dict[str, Any]:
        """Export JAX/NumPy pytree strictly on $S^1 \\times \\prod U(d_i) \\times \\prod \\mathrm{St}(m_j, n_j)$."""
        self.wait_pending()
        all_keys = set(self._lin.keys()) | set(self._ph_cos.keys())
        buckets = {k: _classify_w109_leaf(k, tuple(v.shape), all_keys) for k, v in self._lin.items()}
        flat_out: dict[str, Any] = {}
        handled: set[str] = set()

        for k, arr in self._lin.items():
            if k in handled:
                continue
            bkt = buckets[k]
            if bkt == "complex_unitary_re":
                k_im = k[:-3] + "_im"
                qr, qi = _polar_retract_complex_np(arr, self._lin[k_im])
                tr, ti = torch.from_numpy(qr), torch.from_numpy(qi)
                flat_out[k] = _torch_tensor_to_leaf(tr.to(torch.bfloat16) if self._orig_bf16.get(k, False) else tr)
                flat_out[k_im] = _torch_tensor_to_leaf(ti.to(torch.bfloat16) if self._orig_bf16.get(k_im, False) else ti)
                handled.update((k, k_im))
            elif bkt == "complex_unitary_im":
                continue
            elif bkt == "real_unitary" and arr.ndim == 2:
                t = torch.from_numpy(_polar_retract_real_np(arr))
                flat_out[k] = _torch_tensor_to_leaf(t.to(torch.bfloat16) if self._orig_bf16.get(k, False) else t)
                handled.add(k)
            else:
                t = torch.from_numpy(np.asarray(arr, dtype=np.float32))
                flat_out[k] = _torch_tensor_to_leaf(t.to(torch.bfloat16) if self._orig_bf16.get(k, False) else t)
                handled.add(k)

        for k in self._ph_cos:
            ang = np.arctan2(self._ph_sin[k], self._ph_cos[k]).astype(np.float32)
            ang = np.mod(ang + math.pi, WAVE103_TWO_PI) - math.pi
            flat_out[k] = _torch_tensor_to_leaf(torch.from_numpy(np.asarray(ang, dtype=np.float32)))
        return _unflatten_params(flat_out)

    def pack_as_torch_tensors(self) -> dict[str, Any]:
        """Wait for pending async work and pack zero-OOM `bf16`/`fp32` state for `.resume.pt`."""
        self.wait_pending()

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
        self.wait_pending()
        self._initialized = bool(blob.get("initialized", False))
        self.horizon_tokens = int(blob.get("horizon_tokens", self.horizon_tokens))
        self.last_tokens_seen = int(blob.get("last_tokens_seen", 0))
        self._orig_bf16 = dict(blob.get("orig_bf16", {}))
        self._lin = {k: v.float().cpu().numpy().copy() for k, v in blob.get("lin", {}).items()}
        self._ph_cos = {k: v.float().cpu().numpy().copy() for k, v in blob.get("ph_cos", {}).items()}
        self._ph_sin = {k: v.float().cpu().numpy().copy() for k, v in blob.get("ph_sin", {}).items()}


def verify_wave109_stiefel_retraction_torch(
    w_re: torch.Tensor, w_im: torch.Tensor, g_re: torch.Tensor, g_im: torch.Tensor, lr: float = 0.01
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Run one PyTorch `StiefelMuon` polar step on `(w_re, w_im)` and return Frobenius orthogonality error."""
    p_re = torch.nn.Parameter(w_re.detach().clone().float())
    p_im = torch.nn.Parameter(w_im.detach().clone().float())
    p_re.grad = g_re.detach().clone().float()
    p_im.grad = g_im.detach().clone().float()
    opt = StiefelMuon(
        [
            {
                "params": [p_re, p_im],
                "is_complex_pair_group": True,
                "polar_stiefel_retract": True,
                "stiefel_penalty": 0.02,
                "ns_steps": 5,
                "lr": float(lr),
                "weight_decay": 0.0,
            }
        ],
        lr=float(lr),
    )
    opt.step()
    wr, wi = p_re.detach(), p_im.detach()
    gram_re = wr.T @ wr + wi.T @ wi - torch.eye(wr.shape[1], dtype=wr.dtype)
    gram_im = wr.T @ wi - wi.T @ wr
    iso_err = float(torch.sqrt((gram_re.square() + gram_im.square()).sum()) / math.sqrt(float(wr.shape[1])))
    return wr, wi, iso_err
