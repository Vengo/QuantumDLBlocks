r"""Wave 129 Decoupled Per-Group LR + Indexed `sign(grad)` Sparse Optimizer (`EXPERIMENT_PLAN_148.md`).

When to Use This Building Block:
- Extend frozen Wave 128 (`10M x 1024` BF16 sign-trick table + unbiased sampled->full `flat_homodyne`) with:
  1. **Strategy-Dispatched Indexed Sparse Update (`sparse_opt_mode in {"raw_sgd", "sign_sgd"}`)**:
     - `raw_sgd`: Wave 128 zero-state indexed SGD with configurable `sparse_lr` and `sparse_step_clip`.
     - `sign_sgd`: Zero-state indexed `sign(grad)` (`{-1, 0, +1}`, `0` forbidden ops, Gate G4 PASS) completely
       immune to BF16 ULP underflow (`half-ULP ~ 2.4e-4` at `|w| >= 0.06`) on rare 1-hit trigrams.
  2. **Explicit Decoupled Per-Group LRs (`head_root_lr`, `phase_lr`, `povm_lr`, `scalar_lr`, `muon_lr`)**:
     - Avoids silently multiplying `phase` (`200x`) or `povm/scalar` (`60x`) into instability when heating up
       `w_vocab` (`head_root`) for sampled `flat_homodyne` (`~8%` negative hit rate).
  3. **Zero-OOM Sparse Health Telemetry (`probe_wave129_sparse_table_stats`)**:
     - Measures exact strided `rms(sparse_table)` (`625K x 1024` slice = `2.5 GB` peak, NEVER casting the full
       `20.48 GB` table to `40.96 GB` FP32!) and active-batch `nonzero_upd_frac = mean(after != before)` to
       directly detect BF16 ULP rounding starvation at Step 500.

Why It Was Built & Provenance (`Wave 129` / `EXPERIMENT_PLAN_148.md` / Rule 3, Rule 4, & Rule 6):
- Composes frozen Wave 103–128 primitives cleanly with zero edits to any legacy wave file (`0` forbidden ops).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import numpy as np

from qdlblocks_jax.wave103_optax_muon import (
    WAVE103_MUON_MOMENTUM,
    WAVE103_MUON_MOMENTUM_INIT,
    WAVE103_MUON_MOMENTUM_WARMUP,
)
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX
from qdlblocks_jax.wave103_pallas_quantum_gpt import WAVE103_TWO_PI
from qdlblocks_jax.wave107_riemannian_stiefel_muon import (
    WAVE107_GLOBAL_GRAD_CLIP_NORM,
    _clip_and_sanitize_grads_jax,
)
from qdlblocks_jax.wave109_optax_muon import (
    Wave109JaxOptimConfig,
    _adamw_w109_update_leaf,
    _apply_w109_riemannian_muon_updates,
)
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_SPARSE_REF_BATCH_TOK,
    WAVE128_SPARSE_STEP_CLIP,
    Wave128JaxModelConfig,
    _apply_zero_state_indexed_sgd_jax,
    build_wave128_jax_train_state,
    compute_wave128_sign_hashes_jax,
    prepare_wave128_step_weights,
    unwrap_w128_to_w109_cfg,
    wave128_forward_loss_from_sp_sum,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_148.md Section 3
# ==============================================================================
WAVE129_VALID_SPARSE_OPT_MODES: tuple[str, ...] = ("raw_sgd", "sign_sgd")
WAVE129_DEFAULT_SPARSE_OPT_MODE: str = "raw_sgd"
WAVE129_SIGN_SPARSE_LR_DEFAULT: float = 0.015
WAVE129_SIGN_SPARSE_WD_DEFAULT: float = 1.0e-3
WAVE129_RAW_SPARSE_STEP_CLIP_HOT: float = 0.25
WAVE129_SPARSE_RMS_STRIDE: int = 16


@dataclass(frozen=True)
class Wave129OptimScheduleSpec:
    """Explicit decoupled per-group LR + sparse optimizer spec (`<= 8` fields, Rule 2 & Rule 3)."""

    arm_name: str = "L0"
    muon_lr: float = 0.015
    head_root_lr: float = 0.01125
    phase_lr: float = 0.090
    povm_scalar_lr: float = 0.027
    sparse_lr: float = 0.15
    sparse_opt_mode: str = WAVE129_DEFAULT_SPARSE_OPT_MODE
    sparse_step_clip: float = WAVE128_SPARSE_STEP_CLIP

    def __post_init__(self) -> None:
        if str(self.sparse_opt_mode) not in WAVE129_VALID_SPARSE_OPT_MODES:
            raise ValueError(f"Unsupported sparse_opt_mode={self.sparse_opt_mode!r}")


# Canonical Stage-1 4-arm LR sweep specs (synchronized with EXPERIMENT_PLAN_148.md Section 2)
WAVE129_STAGE1_ARMS: dict[str, Wave129OptimScheduleSpec] = {
    "L0": Wave129OptimScheduleSpec(
        arm_name="L0", muon_lr=0.015, head_root_lr=0.01125, phase_lr=0.090, povm_scalar_lr=0.027,
        sparse_lr=0.15, sparse_opt_mode="raw_sgd", sparse_step_clip=WAVE128_SPARSE_STEP_CLIP,
    ),
    "L1": Wave129OptimScheduleSpec(
        arm_name="L1", muon_lr=0.025, head_root_lr=0.030, phase_lr=0.150, povm_scalar_lr=0.035,
        sparse_lr=0.80, sparse_opt_mode="raw_sgd", sparse_step_clip=WAVE129_RAW_SPARSE_STEP_CLIP_HOT,
    ),
    "L2": Wave129OptimScheduleSpec(
        arm_name="L2", muon_lr=0.035, head_root_lr=0.060, phase_lr=0.220, povm_scalar_lr=0.045,
        sparse_lr=2.00, sparse_opt_mode="raw_sgd", sparse_step_clip=WAVE129_RAW_SPARSE_STEP_CLIP_HOT,
    ),
    "L3": Wave129OptimScheduleSpec(
        arm_name="L3", muon_lr=0.025, head_root_lr=0.030, phase_lr=0.150, povm_scalar_lr=0.035,
        sparse_lr=WAVE129_SIGN_SPARSE_LR_DEFAULT, sparse_opt_mode="sign_sgd", sparse_step_clip=0.05,
    ),
}


def build_wave129_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 129 optimizer state with exact decoupled per-group LRs (`4` args <= 8)."""
    opt_cfg = Wave109JaxOptimConfig(
        muon_lr=float(lr_spec.muon_lr),
        adam_lr=float(lr_spec.povm_scalar_lr) / 60.0,
        phase_lr=float(lr_spec.phase_lr),
        head_root_lr=float(lr_spec.head_root_lr),
        head_fine_lr=float(lr_spec.head_root_lr),
        muon_wd=float(muon_wd),
    )
    opt_state, opt_meta = build_wave128_jax_train_state(params, model_cfg, opt_cfg)
    opt_meta = {
        **opt_meta,
        "povm": float(lr_spec.povm_scalar_lr),
        "scalar": float(lr_spec.povm_scalar_lr),
        "sparse_lr": float(lr_spec.sparse_lr),
        "sparse_opt_mode": str(lr_spec.sparse_opt_mode),
        "sparse_step_clip": float(lr_spec.sparse_step_clip),
    }
    return opt_state, opt_meta


def _apply_zero_state_indexed_sign_sgd_jax(
    table: Any,
    hashes_and_signs: tuple[Any, Any, Any, Any],
    g_sp_all: Any,
    lr_sp: Any,
    ok: Any,
) -> Any:
    """In-place zero-state indexed `sign(grad)` on donated `bf16[10M, 1024]` table (`5` args <= 8, 0 forbidden ops).

    Completely immune to BF16 ULP underflow on rare 1-hit trigrams because every active coordinate moves by
    `+-lr_eff` (`~0.0075–0.015`, >30x BF16 half-ULP) with gentle active-row decay preventing common-bigram drift.
    """
    h_bi_all, s_bi_all, h_tri_all, s_tri_all = hashes_and_signs
    b_tok_total = float(max(1, int(g_sp_all.shape[0]) * int(g_sp_all.shape[1]) * int(g_sp_all.shape[2])))
    lr_eff = lr_sp * jnp.asarray(1.0 / math.sqrt(max(1.0, b_tok_total / WAVE128_SPARSE_REF_BATCH_TOK)), dtype=jnp.float32)
    g_flat = g_sp_all.reshape(-1, table.shape[-1]).astype(jnp.float32)

    hb = h_bi_all.reshape(-1)
    sb = s_bi_all.reshape(-1).astype(jnp.float32)
    gb = g_flat * sb[:, None]
    sgn_b = jnp.where(gb > 0.0, 1.0, jnp.where(gb < 0.0, -1.0, 0.0))
    cur_b = table[hb].astype(jnp.float32)
    db = -lr_eff * (sgn_b + WAVE129_SIGN_SPARSE_WD_DEFAULT * cur_b)
    db = jnp.where(ok & (hb > 0)[:, None], db, 0.0).astype(table.dtype)
    table = table.at[hb].add(db)

    ht = h_tri_all.reshape(-1)
    st = s_tri_all.reshape(-1).astype(jnp.float32)
    gt = g_flat * st[:, None]
    sgn_t = jnp.where(gt > 0.0, 1.0, jnp.where(gt < 0.0, -1.0, 0.0))
    cur_t = table[ht].astype(jnp.float32)
    dt = -lr_eff * (sgn_t + WAVE129_SIGN_SPARSE_WD_DEFAULT * cur_t)
    dt = jnp.where(ok & (ht > 0)[:, None], dt, 0.0).astype(table.dtype)
    return table.at[ht].add(dt)


def _apply_w129_sparse_update_dispatch(
    table: Any,
    hashes_and_signs: tuple[Any, Any, Any, Any],
    g_sp_all: Any,
    lr_sp: Any,
    ok: Any,
    opt_spec: tuple[str, float],
) -> tuple[Any, Any]:
    """Dispatch `raw_sgd` vs `sign_sgd` and return `(updated_table, active_nonzero_upd_frac)` (`6` args <= 8)."""
    mode, clip_v = str(opt_spec[0]), float(opt_spec[1])
    h_bi_all = hashes_and_signs[0]
    hb_probe = h_bi_all.reshape(-1)[:2048]
    before_probe = table[hb_probe]
    if mode == "sign_sgd":
        out_tbl = _apply_zero_state_indexed_sign_sgd_jax(table, hashes_and_signs, g_sp_all, lr_sp, ok)
    else:
        # Apply raw_sgd with configurable step clip
        h_bi, s_bi, h_tri, s_tri = hashes_and_signs
        toks_per_micro = float(max(1, int(g_sp_all.shape[1]) * int(g_sp_all.shape[2])))
        b_tok_total = float(max(1, int(g_sp_all.shape[0]) * int(g_sp_all.shape[1]) * int(g_sp_all.shape[2])))
        lr_eff = lr_sp * jnp.asarray(toks_per_micro / math.sqrt(max(1.0, b_tok_total / WAVE128_SPARSE_REF_BATCH_TOK)), dtype=jnp.float32)
        g_flat = g_sp_all.reshape(-1, table.shape[-1]).astype(jnp.float32)
        hb_f, sb_f = h_bi.reshape(-1), s_bi.reshape(-1).astype(jnp.float32)
        db = jnp.clip((-lr_eff * g_flat) * sb_f[:, None], -clip_v, clip_v)
        db = jnp.where(ok & (hb_f > 0)[:, None], db, 0.0).astype(table.dtype)
        out_tbl = table.at[hb_f].add(db)
        ht_f, st_f = h_tri.reshape(-1), s_tri.reshape(-1).astype(jnp.float32)
        dt = jnp.clip((-lr_eff * g_flat) * st_f[:, None], -clip_v, clip_v)
        dt = jnp.where(ok & (ht_f > 0)[:, None], dt, 0.0).astype(table.dtype)
        out_tbl = out_tbl.at[ht_f].add(dt)
    after_probe = out_tbl[hb_probe]
    active_m = (hb_probe > 0)[:, None]
    changed = (after_probe != before_probe) & active_m
    nz_frac = jnp.sum(changed.astype(jnp.float32)) / jnp.maximum(1.0, jnp.sum(active_m.astype(jnp.float32)) * float(table.shape[-1]))
    return out_tbl, nz_frac


def probe_wave129_sparse_table_rms(sparse_table: Any) -> float:
    """Compute strided `rms(sparse_table)` without casting full `20.48 GB` table to `40.96 GB` FP32."""
    sub = sparse_table[::WAVE129_SPARSE_RMS_STRIDE]
    if HAS_JAX:
        val = float(jnp.mean(sub.astype(jnp.float32) ** 2))
        return math.sqrt(max(0.0, val))
    arr = np.asarray(sub, dtype=np.float32)
    return float(math.sqrt(max(0.0, float(np.mean(arr * arr)))))


def _w129_train_step_core(
    state_in: tuple[dict[str, Any], Any, dict[str, Any]],
    aux_state: dict[str, Any] | None,
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    model_cfg: Wave128JaxModelConfig,
    opt_meta: dict[str, Any],
    step_flags: tuple[int, bool, bool],
) -> tuple[dict[str, Any], Any, dict[str, Any], Any, Any]:
    """Top-level pure Wave 129 hoisted-VJP + dispatched `raw_sgd`/`sign_sgd` sparse step (`7` args <= 8)."""
    params, sparse_table, opt_state = state_in
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars, rng_key = sched_args
    cap_k, enable_mtp, use_sampled_ro = int(step_flags[0]), bool(step_flags[1]), bool(step_flags[2])
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m, mtp_w = (ss, None) if ss.ndim == 0 else (ss[0], ss[1])
    buckets = opt_meta["buckets"]
    ga_n = max(1, int(x_micro.shape[0]))
    inv_ga = jnp.asarray(1.0 / float(ga_n), dtype=jnp.float32)
    bos_id = int(unwrap_w128_to_w109_cfg(model_cfg).bos_token_id)
    sp_rows = int(model_cfg.sparse_rows)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave128_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave128_forward_loss_from_sp_sum(hw, sp_sum, (xm, ym), model_cfg, aux_state=aux_state, flags=(False, True, enable_mtp, use_sampled_ro), step_extra=(mtp_w, rkey))
        return wave128_forward_loss_from_sp_sum(hw, sp_sum, (xm, ym), model_cfg, aux_state=aux_state, flags=(False, False, enable_mtp, use_sampled_ro), step_extra=(mtp_w, rkey)), None

    vg_fn = jax.value_and_grad(_micro_loss, argnums=(0, 1), has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)
    subkeys = jax.random.split(rng_key, ga_n)

    def _scan_body(carry: tuple[Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any], tuple[Any, Any, Any, Any, Any, Any]]:
        xm, ym, rk = xs
        doc_ids = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
        h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(xm, doc_ids, sp_rows)
        sp_sum = sparse_table[h_bi] * s_bi[..., None] + sparse_table[h_tri] * s_tri[..., None]
        (lm, xcm), (gm, g_sp) = vg_fn(hoisted_w, sp_sum, xm, ym, rk)
        return (carry[0] + lm, jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[1], gm)), (xcm, h_bi, s_bi, h_tri, s_tri, g_sp.astype(jnp.bfloat16))

    (loss_sum, g_sum), (xc_all, h_bi_all, s_bi_all, h_tri_all, s_tri_all, g_sp_all) = jax.lax.scan(
        _scan_body, (jnp.array(0.0, dtype=jnp.float32), init_g), (x_micro, y_micro, subkeys)
    )
    (grads,) = hoist_vjp(jax.tree_util.tree_map(lambda g, w: (g * inv_ga).astype(w.dtype), g_sum, hoisted_w))

    step_i = opt_state["step"] + jnp.array(1, dtype=jnp.int32)
    step_f = step_i.astype(jnp.float32)
    mom = jnp.asarray(WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32) + jnp.minimum(1.0, jnp.maximum(0.0, step_f / float(max(1, WAVE103_MUON_MOMENTUM_WARMUP)))) * jnp.asarray(WAVE103_MUON_MOMENTUM - WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32)
    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(params)
    grad_leaves, grads_finite = _clip_and_sanitize_grads_jax(jax.tree_util.tree_leaves(grads), float(opt_meta.get("grad_clip_norm", WAVE107_GLOBAL_GRAD_CLIP_NORM)))
    paths = [".".join(str(getattr(kp, "key", kp)) for kp in kpt) for kpt, _ in path_leaves]
    leaves = [lf for _, lf in path_leaves]
    ms, ps, hrs, hfs, os_ = lr_scales_5d[0], lr_scales_5d[1], lr_scales_5d[2], lr_scales_5d[3], lr_scales_5d[4]
    new_leaves, new_muon = _apply_w109_riemannian_muon_updates(leaves, grad_leaves, opt_state["muon_buf"], paths, opt_meta, lr_mult * ms * opt_meta["muon_lr"], mom)

    wd_mode, head_wd = str(opt_meta.get("wd_mode", "cautious")), float(opt_meta.get("head_wd", 0.0))
    new_m, new_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    adam_bkts = ("phase", "head_root", "head_fine", "povm", "scalar", "beta", "coinc", "attn_gamma")
    for idx_i, p in enumerate(paths):
        bkt = buckets[p]
        if bkt not in adam_bkts:
            continue
        if bkt == "phase":
            lr_l, wd_l = lr_mult * ps * opt_meta["phase"], 0.0
        elif bkt == "head_root":
            lr_l, wd_l = lr_mult * hrs * opt_meta["head_root"], head_wd
        elif bkt == "head_fine":
            lr_l, wd_l = lr_mult * hfs * opt_meta["head_fine"], head_wd
        elif bkt == "beta":
            lr_l, wd_l = lr_mult * os_ * beta_m * opt_meta["beta"], 0.0
        else:
            lr_l, wd_l = lr_mult * os_ * opt_meta[bkt], 0.0
        pn, mn, vn = _adamw_w109_update_leaf(new_leaves[idx_i], grad_leaves[idx_i], (new_m[p], new_v[p]), step_f, lr_l, (wd_l, wd_mode))
        if bkt == "phase":
            pn = jnp.remainder(pn + np.pi, WAVE103_TWO_PI) - np.pi
        new_leaves[idx_i], new_m[p], new_v[p] = pn, mn, vn

    loss_avg = loss_sum * inv_ga
    ok = grads_finite & jnp.isfinite(loss_avg)
    lr_sp = lr_mult * ps * jnp.asarray(float(opt_meta.get("sparse_lr", model_cfg.sparse_lr)), dtype=jnp.float32)
    sp_opt = (str(opt_meta.get("sparse_opt_mode", WAVE129_DEFAULT_SPARSE_OPT_MODE)), float(opt_meta.get("sparse_step_clip", WAVE128_SPARSE_STEP_CLIP)))
    if sp_rows > 0:
        out_table, nz_frac = _apply_w129_sparse_update_dispatch(sparse_table, (h_bi_all, s_bi_all, h_tri_all, s_tri_all), g_sp_all, lr_sp, ok, sp_opt)
    else:
        out_table, nz_frac = sparse_table, jnp.array(0.0, dtype=jnp.float32)

    cand_p = jax.tree_util.tree_unflatten(treedef, new_leaves)
    out_p = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), cand_p, params)
    out_o = {
        "step": jnp.where(ok, step_i, opt_state["step"]),
        "skipped_steps": opt_state["skipped_steps"] + jnp.where(ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32)),
        "muon_buf": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon, opt_state["muon_buf"]),
        "adam_m": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_m, opt_state["adam_m"]),
        "adam_v": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_v, opt_state["adam_v"]),
    }
    return out_p, out_table, out_o, (loss_avg, nz_frac), (xc_all[:cap_k] if cap_k > 0 else jnp.zeros((1,), dtype=jnp.bfloat16))


def make_wave129_jax_train_step(
    model_cfg: Wave128JaxModelConfig, opt_meta: dict[str, Any], k_capture: int = 0, enable_mtp: bool = True, use_sampled_ro: bool = True
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 129 step returning `(params, table, opt, (loss, nz_frac), xc)` (`5` args)."""
    flags = (int(k_capture), bool(enable_mtp), bool(use_sampled_ro))

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def _step(
        params: dict[str, Any],
        sparse_table: Any,
        opt_state: dict[str, Any],
        aux_state: dict[str, Any] | None,
        batch_xy: tuple[Any, Any],
        sched_args: tuple[Any, Any, Any, Any],
    ) -> tuple[dict[str, Any], Any, dict[str, Any], Any, Any]:
        return _w129_train_step_core((params, sparse_table, opt_state), aux_state, batch_xy, sched_args, model_cfg, opt_meta, flags)

    return _step


__all__ = [
    "WAVE129_DEFAULT_SPARSE_OPT_MODE",
    "WAVE129_RAW_SPARSE_STEP_CLIP_HOT",
    "WAVE129_SIGN_SPARSE_LR_DEFAULT",
    "WAVE129_STAGE1_ARMS",
    "WAVE129_VALID_SPARSE_OPT_MODES",
    "Wave129OptimScheduleSpec",
    "_apply_w129_sparse_update_dispatch",
    "_apply_zero_state_indexed_sign_sgd_jax",
    "build_wave129_jax_train_state",
    "make_wave129_jax_train_step",
    "probe_wave129_sparse_table_rms",
]
