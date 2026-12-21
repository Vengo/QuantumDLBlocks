r"""Wave 130 `ANVIL2` Twin-Rail Riemannian Muon, Calibration Autopsy, & `x0`-Only Sparse/WSD Module (`EXPERIMENT_PLAN_149.md`).

When to Use This Building Block:
- **Exact `SR-1a` `ANVIL2` Twin-Rail Real-Muon (`_apply_w130_anvil2_muon_updates`, `build_wave130_jax_train_state`)**:
  - Dual momentum rails (`beta_fast = 0.85`, `beta_slow = 0.98`, `w_rail = 0.4385` engaged after step `64`).
  - Stiefel/Unitary leaves (`real_unitary`, `complex_unitary`) project BOTH rails onto $T_W\mathrm{St}$ before
    blending and vector-transport BOTH rails onto $T_{W_{\text{new}}}\mathrm{St}$ after `NS-2` polar retraction.
  - Free Muon leaves (`real_muon`, `complex_free`) gate cautious weight decay directly on the slow rail `b_slow`
    (`mask = (p * b_slow > 0)`), suppressing step-to-step WD chatter (`~0.13 GiB` extra BF16 state on `8L x 1024`).
- **Calibration Autopsy (`run_wave130_calibration_autopsy`)**:
  - 100% Gate-G4 pure (`0` `exp`/`softmax`/`logsumexp`/`relu`/`complex64` — uses exact power-scaling
    `P_T(v) = (P(v) / P_max)^(1/T) / Z_T`!) measuring post-hoc `T_opt`, `calib_bleed_mnats`, 4-bucket target-rank
    NLL (`rank 1`, `2-10`, `11-100`, `>100`), `mean_p_max`, `ece_top1`, learned `in_lambda`/`out_lambda`,
    `out_lambda=0` counterfactual CE, and `train_ce - val_ce`.
- **Calibration Fix (`x0_only` + optional per-hit sparse WD & Born floor) & Raised Sparse Floor (`sparse_min_mult`)**:
  - Disables the 1-hop `x_final` sparse bypass via `prepare_wave130_step_weights` without editing frozen Wave 128.
  - Supports explicit `lr_mult_sparse` (e.g. `min_mult = 0.35`) so BF16 `nonzero_upd_frac` stays `> 0.85` through `tau = 1.0`.

Why It Was Built & Provenance (`Wave 130` / `EXPERIMENT_PLAN_149.md` / Rules 1–9):
- Composes frozen Wave 103–129 primitives cleanly with zero edits to any legacy wave file (`0` forbidden ops).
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
    _polar_express_complex_jax,
    _polar_express_real_jax,
)
from qdlblocks_jax.wave103_pallas_kernels import (
    HAS_JAX,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_HOMODYNE_UP_SWITCH,
    WAVE103_SAFE_DIV_FLOOR,
    WAVE103_SINGLE_FOCK_SCALE,
    Wave103ReadoutKernelConfig,
)
from qdlblocks_jax.wave103_pallas_quantum_gpt import WAVE103_TWO_PI
from qdlblocks_jax.wave104_sharpening_and_model import _s2_coinc_fwd
from qdlblocks_jax.wave107_riemannian_stiefel_muon import (
    WAVE107_GLOBAL_GRAD_CLIP_NORM,
    WAVE107_STIEFEL_NS_RETRACT_STEPS,
    WAVE107_STIEFEL_UNIT_SCALE,
    _clip_and_sanitize_grads_jax,
    _polar_retract_complex_ns2_jax,
    _polar_retract_real_ns2_jax,
    _project_complex_tangent_jax,
    _project_real_tangent_jax,
)
from qdlblocks_jax.wave109_optax_muon import (
    WAVE109_DEFAULT_CAUTIOUS_WD,
    _adamw_w109_update_leaf,
    _apply_w109_riemannian_muon_updates,
)
from qdlblocks_jax.wave128_sampled_readout_and_eval import (
    WAVE128_EVAL_TOP1_CHUNK,
    build_shared_sampled_candidates_jax,
)
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_SPARSE_REF_BATCH_TOK,
    WAVE128_SPARSE_STEP_CLIP,
    Wave128JaxModelConfig,
    _forward_trunk_w128_jax,
    _w128_carry_step_core,
    compute_wave128_sign_hashes_jax,
    make_wave128_tpu_eval_fns,
    prepare_wave128_step_weights,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import (
    Wave129OptimScheduleSpec,
    build_wave129_jax_train_state,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
    from qdlblocks_jax.wave104_sharpening_and_model import _w104_ro_scan_fn
    from qdlblocks_jax.wave128_sampled_readout_and_eval import _w128_sub_s2_vjp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    _w104_ro_scan_fn = None  # type: ignore[assignment]
    _w128_sub_s2_vjp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_149.md Section 3
# ==============================================================================
WAVE130_ANVIL2_BETA_FAST: float = 0.85
WAVE130_ANVIL2_BETA_SLOW: float = 0.98
WAVE130_ANVIL2_W_RAIL: float = 0.4385
WAVE130_ANVIL2_ENGAGE_STEP: int = 64
WAVE130_VALID_MUON_VARIANTS: tuple[str, ...] = ("single_rail", "anvil2")
WAVE130_VALID_SPARSE_MODES: tuple[str, ...] = ("x0_and_xfinal", "x0_only")
WAVE130_TAIL_EMA_START_TAU: float = 0.70
WAVE130_E3_COOLDOWN_FRAC: float = 0.20
WAVE130_E3_SPARSE_MIN_MULT: float = 0.35
WAVE130_E3_FIXED_COOLDOWN_BATCH_STAGES: str = "0.0:16384,0.25:32768"
WAVE130_TEMP_GRID: tuple[float, ...] = (0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.35, 1.50)
WAVE130_AUTOPSY_CHUNK_TOKENS: int = 128
WAVE130_GOLDEN_ITERS: int = 10
WAVE130_GOLDEN_PHI: float = 0.6180339887498949


@dataclass(frozen=True)
class Wave130Anvil2Spec:
    """`ANVIL2` twin-rail Muon hyperparameters (`5` fields <= 8, Rule 2 & Rule 3)."""

    muon_variant: str = "anvil2"
    beta_fast: float = WAVE130_ANVIL2_BETA_FAST
    beta_slow: float = WAVE130_ANVIL2_BETA_SLOW
    w_rail: float = WAVE130_ANVIL2_W_RAIL
    rail_engage_step: int = WAVE130_ANVIL2_ENGAGE_STEP

    def __post_init__(self) -> None:
        if str(self.muon_variant) not in WAVE130_VALID_MUON_VARIANTS:
            raise ValueError(f"Unsupported muon_variant={self.muon_variant!r}; expected {WAVE130_VALID_MUON_VARIANTS}")


@dataclass(frozen=True)
class Wave130CalibSpec:
    """Wave 130 calibration & sparse-floor controls (`5` fields <= 8, Rule 2 & Rule 3)."""

    sparse_bypass_mode: str = "x0_and_xfinal"
    sparse_per_hit_wd: float = 0.0
    born_floor_mult: float = 1.0
    sparse_min_mult: float = 0.0
    ema_start_tau: float = WAVE130_TAIL_EMA_START_TAU

    def __post_init__(self) -> None:
        if str(self.sparse_bypass_mode) not in WAVE130_VALID_SPARSE_MODES:
            raise ValueError(f"Unsupported sparse_bypass_mode={self.sparse_bypass_mode!r}")
        if float(self.born_floor_mult) <= 0.0:
            raise ValueError("born_floor_mult must be > 0")


def _w130_ro_kcfg(chunk_tokens: int, born_floor_mult: float = 1.0) -> Wave103ReadoutKernelConfig:
    return Wave103ReadoutKernelConfig(
        chunk_tokens=int(chunk_tokens),
        block_v=512,
        use_pallas_readout=False,
        safe_div_floor=WAVE103_SAFE_DIV_FLOOR,
        neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF,
        up_switch=WAVE103_HOMODYNE_UP_SWITCH,
        ramp_eps=WAVE103_HOMODYNE_RAMP_EPS,
        born_floor=WAVE103_HOMODYNE_FLOOR * float(born_floor_mult),
    )


def prepare_wave130_step_weights(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    eval_mode: bool = False,
) -> dict[str, Any]:
    """Hoist Wave 130 step weights; detaches `out_lambda = 0.0` cleanly when `sparse_bypass_mode == 'x0_only'`."""
    hoisted = prepare_wave128_step_weights(params, aux_state, cfg, eval_mode=eval_mode)
    if str(calib_spec.sparse_bypass_mode) == "x0_only":
        zero_out = jnp.array(0.0, dtype=jnp.float32) if HAS_JAX else np.array(0.0, dtype=np.float32)
        hoisted["sparse_scalars"] = {"in_lambda": params["sparse_scalars"]["in_lambda"], "out_lambda": zero_out}
    return hoisted


def build_wave130_jax_train_state(
    params: dict[str, Any],
    model_cfg: Wave128JaxModelConfig,
    lr_spec: Wave129OptimScheduleSpec,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    muon_wd: float = 0.01,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Wave 130 train state adding BF16 `muon_buf_slow` (`~0.13 GiB` on `8L x 1024`) when `anvil2` (`6` args)."""
    opt_state, opt_meta = build_wave129_jax_train_state(params, model_cfg, lr_spec, muon_wd=float(muon_wd))
    if str(anvil_spec.muon_variant) == "anvil2":
        opt_state = {
            **opt_state,
            "muon_buf_slow": {
                k: (jnp.zeros_like(v) if HAS_JAX else np.zeros_like(v)) for k, v in opt_state["muon_buf"].items()
            },
        }
    opt_meta = {
        **opt_meta,
        "muon_variant": str(anvil_spec.muon_variant),
        "anvil_beta_fast": float(anvil_spec.beta_fast),
        "anvil_beta_slow": float(anvil_spec.beta_slow),
        "anvil_w_rail": float(anvil_spec.w_rail),
        "anvil_engage_step": int(anvil_spec.rail_engage_step),
        "sparse_bypass_mode": str(calib_spec.sparse_bypass_mode),
        "sparse_per_hit_wd": float(calib_spec.sparse_per_hit_wd),
        "born_floor_mult": float(calib_spec.born_floor_mult),
    }
    return opt_state, opt_meta


def _apply_slow_rail_cautious_wd_jax(p: Any, upd: Any, slow_gate: Any, lr_step: Any, wd: float, wd_mode: str) -> Any:
    """Apply cautious WD gated on slow rail `b_slow` (`mask = (p * b_slow) > 0`), or standard WD (`6` args)."""
    p_f, u_f = p.astype(jnp.float32), upd.astype(jnp.float32)
    if float(wd) <= 0.0:
        return (p_f - lr_step * u_f).astype(p.dtype)
    if str(wd_mode) == "cautious":
        mask = (p_f * slow_gate.astype(jnp.float32)) > 0.0
        dec = jnp.where(mask, float(wd) * p_f, 0.0)
        return (p_f - lr_step * (u_f + dec)).astype(p.dtype)
    return (p_f * (1.0 - lr_step * float(wd)) - lr_step * u_f).astype(p.dtype)


def _apply_w130_anvil2_complex_unitary_jax(
    leaves: list[Any],
    grads: list[Any],
    buf_pair: tuple[dict[str, Any], dict[str, Any]],
    items: list[tuple[int, int, str, str, int]],
    lr_muon: Any,
    rail_cfg: tuple[Any, Any, float, float, float],
) -> None:
    """Twin-rail Stiefel `ANVIL2` for complex unitary pairs with tangent proj + vector transport on BOTH rails (`6` args)."""
    new_fast, new_slow = buf_pair
    mom, w_rail, b_fast, b_slow, anchor_decay = rail_cfg
    bf_a, bs_a = 1.0 - float(b_fast), 1.0 - float(b_slow)
    wr_l, wi_l, gr_l, gi_l, fr_l, fi_l, sr_l, si_l, splits = [], [], [], [], [], [], [], [], []
    for ir, ii, pr_p, pi_p, n_sl in items:
        wr, wi, gr, gi = leaves[ir], leaves[ii], grads[ir], grads[ii]
        fr, fi, sr, si = new_fast[pr_p], new_fast[pi_p], new_slow[pr_p], new_slow[pi_p]
        if n_sl == 0:
            wr, wi, gr, gi = wr[None], wi[None], gr[None], gi[None]
            fr, fi, sr, si = fr[None], fi[None], sr[None], si[None]
        wr_l.append(wr)
        wi_l.append(wi)
        gr_l.append(gr)
        gi_l.append(gi)
        fr_l.append(fr)
        fi_l.append(fi)
        sr_l.append(sr)
        si_l.append(si)
        splits.append(max(1, n_sl))

    wr_s, wi_s = jnp.concatenate(wr_l, 0), jnp.concatenate(wi_l, 0)
    gr_s, gi_s = jnp.concatenate(gr_l, 0), jnp.concatenate(gi_l, 0)
    fr_s, fi_s = jnp.concatenate(fr_l, 0), jnp.concatenate(fi_l, 0)
    sr_s, si_s = jnp.concatenate(sr_l, 0), jnp.concatenate(si_l, 0)
    flipped = int(wr_s.shape[-2]) < int(wr_s.shape[-1])
    if flipped:
        wr_s, wi_s = jnp.swapaxes(wr_s, -2, -1), -jnp.swapaxes(wi_s, -2, -1)
        gr_s, gi_s = jnp.swapaxes(gr_s, -2, -1), -jnp.swapaxes(gi_s, -2, -1)
        fr_s, fi_s = jnp.swapaxes(fr_s, -2, -1), -jnp.swapaxes(fi_s, -2, -1)
        sr_s, si_s = jnp.swapaxes(sr_s, -2, -1), -jnp.swapaxes(si_s, -2, -1)

    dt = fr_s.dtype
    fr_raw = (float(b_fast) * fr_s.astype(jnp.float32) + bf_a * gr_s.astype(jnp.float32)).astype(dt)
    fi_raw = (float(b_fast) * fi_s.astype(jnp.float32) + bf_a * gi_s.astype(jnp.float32)).astype(dt)
    sr_raw = (float(b_slow) * sr_s.astype(jnp.float32) + bs_a * gr_s.astype(jnp.float32)).astype(dt)
    si_raw = (float(b_slow) * si_s.astype(jnp.float32) + bs_a * gi_s.astype(jnp.float32)).astype(dt)
    ft_r, ft_i = _project_complex_tangent_jax(wr_s, wi_s, fr_raw, fi_raw)
    st_r, st_i = _project_complex_tangent_jax(wr_s, wi_s, sr_raw, si_raw)

    one_w = 1.0 - w_rail
    bl_r = w_rail * ft_r.astype(jnp.float32) + one_w * st_r.astype(jnp.float32)
    bl_i = w_rail * ft_i.astype(jnp.float32) + one_w * st_i.astype(jnp.float32)
    one_m = 1.0 - mom
    g_raw_r = (one_m * gr_s.astype(jnp.float32) + mom * bl_r).astype(gr_s.dtype)
    g_raw_i = (one_m * gi_s.astype(jnp.float32) + mom * bl_i).astype(gi_s.dtype)
    gt_r, gt_i = _project_complex_tangent_jax(wr_s, wi_s, g_raw_r, g_raw_i)
    u0_r, u0_i = _polar_express_complex_jax(gt_r, gt_i)
    ut_r, ut_i = _project_complex_tangent_jax(wr_s, wi_s, u0_r, u0_i)
    if float(anchor_decay) > 0.0:
        n_c = int(wr_s.shape[-1])
        eye_r = jnp.eye(n_c, dtype=wr_s.dtype)[None, :, :]
        pad_r = int(wr_s.shape[-2]) - n_c
        w0_r = jnp.broadcast_to(jnp.pad(eye_r, ((0, 0), (0, pad_r), (0, 0))) if pad_r > 0 else eye_r, wr_s.shape)
        ar, ai = _project_complex_tangent_jax(wr_s, wi_s, wr_s - w0_r, wi_s)
        ut_r = ut_r + float(anchor_decay) * ar.astype(ut_r.dtype)
        ut_i = ut_i + float(anchor_decay) * ai.astype(ut_i.dtype)

    lr_dt = jnp.asarray(lr_muon * WAVE107_STIEFEL_UNIT_SCALE, dtype=wr_s.dtype)
    wn_r, wn_i = _polar_retract_complex_ns2_jax(wr_s - lr_dt * ut_r.astype(wr_s.dtype), wi_s - lr_dt * ut_i.astype(wi_s.dtype), WAVE107_STIEFEL_NS_RETRACT_STEPS)
    ft_r, ft_i = _project_complex_tangent_jax(wn_r, wn_i, ft_r, ft_i)
    st_r, st_i = _project_complex_tangent_jax(wn_r, wn_i, st_r, st_i)
    if flipped:
        wn_r, wn_i = jnp.swapaxes(wn_r, -2, -1), -jnp.swapaxes(wn_i, -2, -1)
        ft_r, ft_i = jnp.swapaxes(ft_r, -2, -1), -jnp.swapaxes(ft_i, -2, -1)
        st_r, st_i = jnp.swapaxes(st_r, -2, -1), -jnp.swapaxes(st_i, -2, -1)

    off = 0
    for (ir, ii, pr_p, pi_p, n_sl), k_sz in zip(items, splits):
        leaves[ir] = wn_r[off] if n_sl == 0 else wn_r[off : off + k_sz]
        leaves[ii] = wn_i[off] if n_sl == 0 else wn_i[off : off + k_sz]
        new_fast[pr_p] = ft_r[off] if n_sl == 0 else ft_r[off : off + k_sz]
        new_fast[pi_p] = ft_i[off] if n_sl == 0 else ft_i[off : off + k_sz]
        new_slow[pr_p] = st_r[off] if n_sl == 0 else st_r[off : off + k_sz]
        new_slow[pi_p] = st_i[off] if n_sl == 0 else st_i[off : off + k_sz]
        off += k_sz


def _apply_w130_anvil2_real_group_jax(
    leaves: list[Any],
    grads: list[Any],
    buf_pair: tuple[dict[str, Any], dict[str, Any]],
    group_spec: tuple[str, tuple[int, ...], list[tuple[int, str, int]]],
    lr_muon: Any,
    rail_wd_cfg: tuple[Any, Any, float, float, float, str],
) -> None:
    """Twin-rail `ANVIL2` for real Stiefel (`real_unitary`) & free (`real_muon`) leaves (`6` args <= 8)."""
    new_fast, new_slow = buf_pair
    kind, shp, items = group_spec
    mom, w_rail, b_fast, b_slow, wd_val, wd_mode = rail_wd_cfg
    bf_a, bs_a = 1.0 - float(b_fast), 1.0 - float(b_slow)

    p_l, g_l, f_l, s_l, splits = [], [], [], [], []
    for idx, p_name, n_sl in items:
        p_a, f_a, s_a, g_a = leaves[idx], new_fast[p_name], new_slow[p_name], grads[idx]
        if n_sl == 0:
            p_a, f_a, s_a, g_a = p_a[None], f_a[None], s_a[None], g_a[None]
        p_l.append(p_a)
        f_l.append(f_a)
        s_l.append(s_a)
        g_l.append(g_a)
        splits.append(max(1, n_sl))

    p_s = jnp.concatenate(p_l, 0)
    f_s, s_s, g_s = jnp.concatenate(f_l, 0), jnp.concatenate(s_l, 0), jnp.concatenate(g_l, 0)
    dt = f_s.dtype
    f_raw = (float(b_fast) * f_s.astype(jnp.float32) + bf_a * g_s.astype(jnp.float32)).astype(dt)
    s_raw = (float(b_slow) * s_s.astype(jnp.float32) + bs_a * g_s.astype(jnp.float32)).astype(dt)
    one_w = 1.0 - w_rail
    one_m = 1.0 - mom

    if kind == "unitary":
        flipped = int(p_s.shape[-2]) < int(p_s.shape[-1])
        if flipped:
            p_s, g_s = jnp.swapaxes(p_s, -2, -1), jnp.swapaxes(g_s, -2, -1)
            f_raw, s_raw = jnp.swapaxes(f_raw, -2, -1), jnp.swapaxes(s_raw, -2, -1)
        ft = _project_real_tangent_jax(p_s, f_raw)
        st = _project_real_tangent_jax(p_s, s_raw)
        blend = w_rail * ft.astype(jnp.float32) + one_w * st.astype(jnp.float32)
        g_raw = (one_m * g_s.astype(jnp.float32) + mom * blend).astype(g_s.dtype)
        gt = _project_real_tangent_jax(p_s, g_raw)
        ut = _project_real_tangent_jax(p_s, _polar_express_real_jax(gt))
        x0 = (p_s.astype(jnp.float32) - (lr_muon * WAVE107_STIEFEL_UNIT_SCALE) * ut.astype(jnp.float32)).astype(p_s.dtype)
        pn = _polar_retract_real_ns2_jax(x0, WAVE107_STIEFEL_NS_RETRACT_STEPS)
        ft = _project_real_tangent_jax(pn, ft)
        st = _project_real_tangent_jax(pn, st)
        if flipped:
            pn, ft, st = jnp.swapaxes(pn, -2, -1), jnp.swapaxes(ft, -2, -1), jnp.swapaxes(st, -2, -1)
    else:
        ft, st = f_raw, s_raw
        blend = w_rail * ft.astype(jnp.float32) + one_w * st.astype(jnp.float32)
        g_in = (one_m * g_s.astype(jnp.float32) + mom * blend).astype(g_s.dtype)
        u_b = _polar_express_real_jax(g_in)
        scale = math.sqrt(max(1.0, float(shp[0]) / float(max(1, shp[1]))))
        pn = _apply_slow_rail_cautious_wd_jax(p_s, u_b, st, jnp.asarray(lr_muon * scale, dtype=jnp.float32), wd_val, wd_mode)

    off = 0
    for (idx, p_name, n_sl), k_sz in zip(items, splits):
        leaves[idx] = pn[off] if n_sl == 0 else pn[off : off + k_sz]
        new_fast[p_name] = ft[off] if n_sl == 0 else ft[off : off + k_sz]
        new_slow[p_name] = st[off] if n_sl == 0 else st[off : off + k_sz]
        off += k_sz


def _apply_w130_anvil2_muon_updates(
    leaves: list[Any],
    grads: list[Any],
    buf_pair: tuple[dict[str, Any], dict[str, Any]],
    paths: list[str],
    opt_meta: dict[str, Any],
    lr_muon: Any,
    sched_pair: tuple[Any, Any],
) -> tuple[list[Any], dict[str, Any], dict[str, Any]]:
    """Apply `ANVIL2` twin-rail Riemannian `StiefelMuon` (`unitary`) & slow-rail cautious-WD Muon (`free`) (`7` args)."""
    mom, step_i = sched_pair
    buckets = opt_meta["buckets"]
    wd_val = float(opt_meta.get("muon_wd", WAVE109_DEFAULT_CAUTIOUS_WD))
    wd_mode = str(opt_meta.get("wd_mode", "cautious"))
    anchor_decay = float(opt_meta.get("unitary_anchor_decay", 0.0))
    b_fast = float(opt_meta.get("anvil_beta_fast", WAVE130_ANVIL2_BETA_FAST))
    b_slow = float(opt_meta.get("anvil_beta_slow", WAVE130_ANVIL2_BETA_SLOW))
    w_rail_val = float(opt_meta.get("anvil_w_rail", WAVE130_ANVIL2_W_RAIL))
    engage_step = int(opt_meta.get("anvil_engage_step", WAVE130_ANVIL2_ENGAGE_STEP))
    w_rail = jnp.where(step_i < engage_step, jnp.array(1.0, dtype=jnp.float32), jnp.array(w_rail_val, dtype=jnp.float32))

    new_leaves = list(leaves)
    new_fast, new_slow = dict(buf_pair[0]), dict(buf_pair[1])
    path_to_idx = {p: i for i, p in enumerate(paths)}
    cu_groups: dict[tuple[int, int], list[tuple[int, int, str, str, int]]] = {}
    cf_groups: dict[tuple[int, int], list[tuple[int, int, str, str, int, bool]]] = {}
    r_groups: dict[tuple[str, tuple[int, ...]], list[tuple[int, str, int]]] = {}

    for idx, p in enumerate(paths):
        bkt, arr = buckets[p], leaves[idx]
        if bkt == "complex_unitary_re":
            p_im = p[:-3] + "_im"
            cu_groups.setdefault((int(arr.shape[-2]), int(arr.shape[-1])), []).append((idx, path_to_idx[p_im], p, p_im, arr.shape[0] if arr.ndim == 3 else 0))
        elif bkt == "complex_free_re":
            p_im = p[:-3] + "_im"
            m_d, n_d = int(arr.shape[-2]), int(arr.shape[-1])
            flip_t = m_d > n_d
            cf_groups.setdefault((n_d, m_d) if flip_t else (m_d, n_d), []).append((idx, path_to_idx[p_im], p, p_im, arr.shape[0] if arr.ndim == 3 else 0, flip_t))
        elif bkt in ("real_unitary", "real_muon"):
            kind = "unitary" if bkt == "real_unitary" else "free"
            r_groups.setdefault((kind, tuple(arr.shape[-2:])), []).append((idx, p, arr.shape[0] if arr.ndim == 3 else 0))

    for items in cu_groups.values():
        _apply_w130_anvil2_complex_unitary_jax(new_leaves, grads, (new_fast, new_slow), items, lr_muon, (mom, w_rail, b_fast, b_slow, anchor_decay))

    # Complex free leaves (none in Wave 128/129 B1-poly, handled cleanly for full generality)
    if cf_groups:
        bf_a, bs_a = 1.0 - b_fast, 1.0 - b_slow
        one_m, m_dt = 1.0 - mom, mom
        for items in cf_groups.values():
            gr_l, gi_l, splits = [], [], []
            for ir, ii, pr_p, pi_p, n_sl, flip_t in items:
                gr, gi = grads[ir], grads[ii]
                fr_n = jnp.asarray(b_fast, dtype=new_fast[pr_p].dtype) * new_fast[pr_p] + jnp.asarray(bf_a, dtype=new_fast[pr_p].dtype) * gr.astype(new_fast[pr_p].dtype)
                fi_n = jnp.asarray(b_fast, dtype=new_fast[pi_p].dtype) * new_fast[pi_p] + jnp.asarray(bf_a, dtype=new_fast[pi_p].dtype) * gi.astype(new_fast[pi_p].dtype)
                sr_n = jnp.asarray(b_slow, dtype=new_slow[pr_p].dtype) * new_slow[pr_p] + jnp.asarray(bs_a, dtype=new_slow[pr_p].dtype) * gr.astype(new_slow[pr_p].dtype)
                si_n = jnp.asarray(b_slow, dtype=new_slow[pi_p].dtype) * new_slow[pi_p] + jnp.asarray(bs_a, dtype=new_slow[pi_p].dtype) * gi.astype(new_slow[pi_p].dtype)
                new_fast[pr_p], new_fast[pi_p], new_slow[pr_p], new_slow[pi_p] = fr_n, fi_n, sr_n, si_n
                w_dt = w_rail.astype(fr_n.dtype)
                bl_r, bl_i = w_dt * fr_n + (1.0 - w_dt) * sr_n, w_dt * fi_n + (1.0 - w_dt) * si_n
                gnr, gni = one_m.astype(gr.dtype) * gr + m_dt.astype(gr.dtype) * bl_r.astype(gr.dtype), one_m.astype(gi.dtype) * gi + m_dt.astype(gi.dtype) * bl_i.astype(gi.dtype)
                if n_sl == 0:
                    gnr, gni = gnr[None], gni[None]
                if flip_t:
                    gnr, gni = jnp.swapaxes(gnr, -2, -1), -jnp.swapaxes(gni, -2, -1)
                gr_l.append(gnr)
                gi_l.append(gni)
                splits.append(max(1, n_sl))
            ur_b, ui_b = _polar_express_complex_jax(jnp.concatenate(gr_l, 0), jnp.concatenate(gi_l, 0))
            off = 0
            for (ir, ii, pr_p, pi_p, n_sl, flip_t), k_sz in zip(items, splits):
                ur_i, ui_i = ur_b[off : off + k_sz], ui_b[off : off + k_sz]
                if flip_t:
                    ur_i, ui_i = jnp.swapaxes(ur_i, -2, -1), -jnp.swapaxes(ui_i, -2, -1)
                pr_i, pi_i = (new_leaves[ir][None], new_leaves[ii][None]) if n_sl == 0 else (new_leaves[ir], new_leaves[ii])
                sr_i, si_i = (new_slow[pr_p][None], new_slow[pi_p][None]) if n_sl == 0 else (new_slow[pr_p], new_slow[pi_p])
                sc = math.sqrt(max(1.0, float(pr_i.shape[-2]) / float(max(1, pr_i.shape[-1]))))
                lr_st = jnp.asarray(lr_muon * sc, dtype=jnp.float32)
                pr_i = _apply_slow_rail_cautious_wd_jax(pr_i, ur_i, sr_i, lr_st, wd_val, wd_mode)
                pi_i = _apply_slow_rail_cautious_wd_jax(pi_i, ui_i, si_i, lr_st, wd_val, wd_mode)
                new_leaves[ir] = pr_i[0] if n_sl == 0 else pr_i
                new_leaves[ii] = pi_i[0] if n_sl == 0 else pi_i
                off += k_sz

    for (kind, shp), items in r_groups.items():
        _apply_w130_anvil2_real_group_jax(new_leaves, grads, (new_fast, new_slow), (kind, shp, items), lr_muon, (mom, w_rail, b_fast, b_slow, wd_val, wd_mode))

    return new_leaves, new_fast, new_slow


def _w130_forward_loss_from_sp_sum(
    hoisted_w: dict[str, Any],
    sp_sum: Any,
    batch_xy: tuple[Any, Any],
    cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    flags: tuple[bool, bool, bool],
    step_extra: tuple[Any | None, Any | None],
) -> Any:
    """Flat `2b_r1_homodyne_plus` forward loss with configurable `born_floor_mult` (`7` args <= 8)."""
    tokens, targets = batch_xy
    eval_mode, enable_mtp, use_sampled_ro = bool(flags[0]), bool(flags[1]), bool(flags[2])
    mtp_w_ovr, rng_key = step_extra
    b110 = cfg.base.base.base.base.base.base.base
    b109 = b110.base
    rc = b109.readout_cfg
    d_ri, v_valid = int(rc.d_model_ri), int(rc.vocab_size)
    idx = tokens[None, :] if tokens.ndim == 1 else tokens
    tgt = targets[None, :] if targets.ndim == 1 else targets
    bf_mult = float(calib_spec.born_floor_mult)

    xc_norm, doc_ids, (row_scale, row_detune) = _forward_trunk_w128_jax(hoisted_w, sp_sum, idx, cfg, eval_mode)
    ro_h = hoisted_w["readout"]
    xc_2d, y_1d = xc_norm.reshape(-1, d_ri), tgt.reshape(-1).astype(jnp.int32)

    if use_sampled_ro and (not eval_mode):
        cand_ids, w_pos_sub, y_local, _ = build_shared_sampled_candidates_jax(y_1d, ro_h["w_pos"], rng_key, v_valid, int(cfg.sampled_neg_k))
        w_sub = ro_h["w_eff"][cand_ids]
        v_mask = ((y_1d >= 0) & (y_1d < v_valid)).astype(jnp.float32)
        kcfg = _w130_ro_kcfg(int(xc_2d.shape[0]), bf_mult)
        loss_ar = _w128_sub_s2_vjp(xc_2d, w_sub, w_pos_sub, row_scale, row_detune, ro_h["gamma_coinc"], (y_local, v_mask), (v_valid, kcfg))
        loss_tot = loss_ar
        if enable_mtp and float(b110.mtp_weight) > 0.0 and "mtp_unitary" in hoisted_w and int(idx.shape[1]) >= 2:
            d_c = d_ri // 2
            wr, wi = hoisted_w["mtp_unitary"]["weight_re"], hoisted_w["mtp_unitary"]["weight_im"]
            xr, xi = xc_norm[:, :-1, :d_c], xc_norm[:, :-1, d_c:]
            pr = jnp.matmul(xr, wr.T, preferred_element_type=jnp.float32) - jnp.matmul(xi, wi.T, preferred_element_type=jnp.float32)
            pi = jnp.matmul(xr, wi.T, preferred_element_type=jnp.float32) + jnp.matmul(xi, wr.T, preferred_element_type=jnp.float32)
            z_m = jnp.concatenate((pr, pi), axis=-1).astype(xc_norm.dtype).reshape(-1, d_ri)
            y_t2 = tgt[:, 1:].reshape(-1).astype(jnp.int32)
            same_d = (doc_ids[:, 1:] == doc_ids[:, :-1]).reshape(-1)
            vm2 = (same_d & (y_t2 >= 0) & (y_t2 < v_valid)).astype(jnp.float32)
            y_t2_loc = jnp.searchsorted(cand_ids, jnp.where(vm2 > 0.5, y_t2, 0), side="left").astype(jnp.int32)
            bsz, seq_t = idx.shape
            s_m = row_scale.reshape(bsz, seq_t)[:, :-1].reshape(-1)
            d_m = row_detune.reshape(bsz, seq_t)[:, :-1].reshape(-1)
            kcfg_m = _w130_ro_kcfg(int(z_m.shape[0]), bf_mult)
            loss_t2 = _w128_sub_s2_vjp(z_m, w_sub, w_pos_sub, s_m, d_m, ro_h["gamma_coinc"], (y_t2_loc, vm2), (v_valid, kcfg_m))
            mtp_w = jnp.asarray(b110.mtp_weight, dtype=jnp.float32) if mtp_w_ovr is None else jnp.asarray(mtp_w_ovr, dtype=jnp.float32)
            loss_tot = loss_ar + mtp_w * loss_t2
        return loss_tot

    n_tok = int(xc_2d.shape[0])
    ch = min(int(rc.chunk_tokens), n_tok) if (n_tok % min(int(rc.chunk_tokens), n_tok) == 0) else n_tok
    n_ch = n_tok // ch
    kcfg_f = _w130_ro_kcfg(ch, bf_mult)
    return _w104_ro_scan_fn(
        xc_2d.reshape(n_ch, ch, -1), ro_h["w_eff"], ro_h["w_pos"],
        row_scale.reshape(n_ch, ch), row_detune.reshape(n_ch, ch),
        ro_h["gamma_coinc"], y_1d.reshape(n_ch, ch), (v_valid, False, True, kcfg_f),
    )


def _apply_w130_sparse_sgd_with_wd_jax(
    table: Any,
    hashes_and_signs: tuple[Any, Any, Any, Any],
    g_sp_all: Any,
    lr_sp: Any,
    ok: Any,
    wd_clip_pair: tuple[float, float],
) -> tuple[Any, Any]:
    """In-place donated `bf16[10M, 1024]` zero-state SGD with optional active-row per-hit decay (`6` args <= 8)."""
    per_hit_wd, clip_v = float(wd_clip_pair[0]), float(wd_clip_pair[1])
    h_bi, s_bi, h_tri, s_tri = hashes_and_signs
    hb_probe = h_bi.reshape(-1)[:2048]
    before_probe = table[hb_probe]

    toks_per_micro = float(max(1, int(g_sp_all.shape[1]) * int(g_sp_all.shape[2])))
    b_tok_total = float(max(1, int(g_sp_all.shape[0]) * int(g_sp_all.shape[1]) * int(g_sp_all.shape[2])))
    lr_eff = lr_sp * jnp.asarray(toks_per_micro / math.sqrt(max(1.0, b_tok_total / WAVE128_SPARSE_REF_BATCH_TOK)), dtype=jnp.float32)
    g_flat = g_sp_all.reshape(-1, table.shape[-1]).astype(jnp.float32)

    hb_f, sb_f = h_bi.reshape(-1), s_bi.reshape(-1).astype(jnp.float32)
    db = jnp.clip((-lr_eff * g_flat) * sb_f[:, None], -clip_v, clip_v)
    if per_hit_wd > 0.0:
        db = db - jnp.asarray(per_hit_wd, dtype=jnp.float32) * table[hb_f].astype(jnp.float32)
    db = jnp.where(ok & (hb_f > 0)[:, None], db, 0.0).astype(table.dtype)
    out_tbl = table.at[hb_f].add(db)

    ht_f, st_f = h_tri.reshape(-1), s_tri.reshape(-1).astype(jnp.float32)
    dt = jnp.clip((-lr_eff * g_flat) * st_f[:, None], -clip_v, clip_v)
    if per_hit_wd > 0.0:
        dt = dt - jnp.asarray(per_hit_wd, dtype=jnp.float32) * out_tbl[ht_f].astype(jnp.float32)
    dt = jnp.where(ok & (ht_f > 0)[:, None], dt, 0.0).astype(table.dtype)
    out_tbl = out_tbl.at[ht_f].add(dt)

    after_probe = out_tbl[hb_probe]
    active_m = (hb_probe > 0)[:, None]
    changed = (after_probe != before_probe) & active_m
    nz_frac = jnp.sum(changed.astype(jnp.float32)) / jnp.maximum(1.0, jnp.sum(active_m.astype(jnp.float32)) * float(table.shape[-1]))
    return out_tbl, nz_frac


def _w130_train_step_core(
    state_in: tuple[dict[str, Any], Any, dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool],
) -> tuple[dict[str, Any], Any, dict[str, Any], tuple[Any, Any]]:
    """Top-level pure Wave 130 `ANVIL2` + Calibration + Raised-Sparse-Floor train step (`7` args <= 8)."""
    params, sparse_table, opt_state = state_in
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars, rng_key = sched_args
    enable_mtp, use_sampled_ro = bool(step_flags[0]), bool(step_flags[1])
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m, mtp_w, lr_mult_sp = ss[0], ss[1], ss[2]
    buckets = opt_meta["buckets"]
    ga_n = max(1, int(x_micro.shape[0]))
    inv_ga = jnp.asarray(1.0 / float(ga_n), dtype=jnp.float32)
    bos_id = int(unwrap_w128_to_w109_cfg(model_cfg).bos_token_id)
    sp_rows = int(model_cfg.sparse_rows)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave130_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> Any:
        return _w130_forward_loss_from_sp_sum(hw, sp_sum, (xm, ym), model_cfg, calib_spec, (False, enable_mtp, use_sampled_ro), (mtp_w, rkey))

    vg_fn = jax.value_and_grad(_micro_loss, argnums=(0, 1))
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)
    subkeys = jax.random.split(rng_key, ga_n)

    def _scan_body(carry: tuple[Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any], tuple[Any, Any, Any, Any, Any]]:
        xm, ym, rk = xs
        doc_ids = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
        h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(xm, doc_ids, sp_rows)
        sp_sum = sparse_table[h_bi] * s_bi[..., None] + sparse_table[h_tri] * s_tri[..., None]
        lm, (gm, g_sp) = vg_fn(hoisted_w, sp_sum, xm, ym, rk)
        return (carry[0] + lm, jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[1], gm)), (h_bi, s_bi, h_tri, s_tri, g_sp.astype(jnp.bfloat16))

    (loss_sum, g_sum), (h_bi_all, s_bi_all, h_tri_all, s_tri_all, g_sp_all) = jax.lax.scan(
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

    is_anvil2 = str(opt_meta.get("muon_variant", "anvil2")) == "anvil2"
    if is_anvil2:
        new_leaves, new_muon, new_muon_slow = _apply_w130_anvil2_muon_updates(
            leaves, grad_leaves, (opt_state["muon_buf"], opt_state["muon_buf_slow"]), paths, opt_meta, lr_mult * ms * opt_meta["muon_lr"], (mom, step_i)
        )
    else:
        new_leaves, new_muon = _apply_w109_riemannian_muon_updates(leaves, grad_leaves, opt_state["muon_buf"], paths, opt_meta, lr_mult * ms * opt_meta["muon_lr"], mom)
        new_muon_slow = None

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
    lr_sp = lr_mult_sp * ps * jnp.asarray(float(opt_meta.get("sparse_lr", model_cfg.sparse_lr)), dtype=jnp.float32)
    wd_clip = (float(calib_spec.sparse_per_hit_wd), float(opt_meta.get("sparse_step_clip", WAVE128_SPARSE_STEP_CLIP)))
    if sp_rows > 0:
        out_table, nz_frac = _apply_w130_sparse_sgd_with_wd_jax(sparse_table, (h_bi_all, s_bi_all, h_tri_all, s_tri_all), g_sp_all, lr_sp, ok, wd_clip)
    else:
        out_table, nz_frac = sparse_table, jnp.array(0.0, dtype=jnp.float32)

    cand_p = jax.tree_util.tree_unflatten(treedef, new_leaves)
    out_p = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), cand_p, params)
    out_o: dict[str, Any] = {
        "step": jnp.where(ok, step_i, opt_state["step"]),
        "skipped_steps": opt_state["skipped_steps"] + jnp.where(ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32)),
        "muon_buf": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon, opt_state["muon_buf"]),
        "adam_m": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_m, opt_state["adam_m"]),
        "adam_v": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_v, opt_state["adam_v"]),
    }
    if is_anvil2 and new_muon_slow is not None:
        out_o["muon_buf_slow"] = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon_slow, opt_state["muon_buf_slow"])
    return out_p, out_table, out_o, (loss_avg, nz_frac)


def make_wave130_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    opt_meta: dict[str, Any],
    enable_mtp: bool = True,
    use_sampled_ro: bool = False,
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 130 step donating `(params, sparse_table, opt_state)` (`5` args)."""
    flags = (bool(enable_mtp), bool(use_sampled_ro))

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def _step(
        params: dict[str, Any],
        sparse_table: Any,
        opt_state: dict[str, Any],
        batch_xy: tuple[Any, Any],
        sched_args: tuple[Any, Any, Any, Any],
    ) -> tuple[dict[str, Any], Any, dict[str, Any], tuple[Any, Any]]:
        return _w130_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, model_cfg, calib_spec, opt_meta, flags)

    return _step


def make_wave130_tpu_eval_fns(cfg: Wave128JaxModelConfig, calib_spec: Wave130CalibSpec) -> tuple[Any, Any, Any]:
    """Build `(baseline_fn, carry_kv_fn, init_carry_fn)` respecting `born_floor_mult` & `x0_only` (`2` args)."""
    if abs(float(calib_spec.born_floor_mult) - 1.0) <= 1.0e-9:
        return make_wave128_tpu_eval_fns(cfg)

    b109 = unwrap_w128_to_w109_cfg(cfg)
    bos_id, sp_rows, v_valid = int(b109.bos_token_id), int(cfg.sparse_rows), int(b109.readout_cfg.vocab_size)
    bf_mult = float(calib_spec.born_floor_mult)
    _, carry_base_fn, init_c_fn = make_wave128_tpu_eval_fns(cfg)

    def _flat_eval_nll_top1(xc_2d: Any, y_1d: Any, ro_h: dict[str, Any], ctrl: tuple[Any, Any]) -> tuple[Any, Any]:
        s_1d, d_1d = ctrl
        n_tok = int(xc_2d.shape[0])
        ch = min(WAVE128_EVAL_TOP1_CHUNK, n_tok) if (n_tok % min(WAVE128_EVAL_TOP1_CHUNK, n_tok) == 0) else n_tok
        n_ch = n_tok // ch
        w_eff, w_pos, gamma_c = ro_h["w_eff"], ro_h["w_pos"], ro_h["gamma_coinc"]
        c_mask = jnp.arange(w_eff.shape[0], dtype=jnp.int32) < v_valid
        kcfg = _w130_ro_kcfg(ch, bf_mult)

        def _chunk_fn(acc: tuple[Any, Any], xs: tuple[Any, Any, Any, Any]) -> tuple[tuple[Any, Any], None]:
            zc, sc, dc, yc = xs
            nll_c = _s2_coinc_fwd(zc, w_eff, w_pos, (sc, dc, gamma_c), yc, (jnp.array(1.0, dtype=jnp.float32), v_valid, False), kcfg)
            r_v = jnp.matmul(zc, w_eff.T, preferred_element_type=jnp.float32)
            r_e = r_v + gamma_c * (r_v * r_v * r_v)
            u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sc[:, None] * r_e - dc[:, None])
            u2_e = u * u + WAVE103_HOMODYNE_RAMP_EPS
            up = jnp.where(u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * jax.lax.rsqrt(u2_e)), 0.0)
            sc_rk = jnp.where(c_mask[None, :], jnp.log(jnp.maximum(w_pos[None, :], WAVE103_SAFE_DIV_FLOOR)) + 8.0 * jnp.log(jnp.maximum(up, WAVE103_SAFE_DIV_FLOOR)), -1.0e30)
            hits_c = jnp.sum(((yc >= 0) & (yc < v_valid) & (jnp.argmax(sc_rk, axis=-1).astype(jnp.int32) == yc)).astype(jnp.int32))
            return (acc[0] + nll_c, acc[1] + hits_c), None

        (nll_s, hit_s), _ = jax.lax.scan(
            _chunk_fn, (jnp.array(0.0, dtype=jnp.float32), jnp.array(0, dtype=jnp.int32)),
            (xc_2d.reshape(n_ch, ch, -1), s_1d.reshape(n_ch, ch), d_1d.reshape(n_ch, ch), y_1d.reshape(n_ch, ch).astype(jnp.int32)),
        )
        return nll_s, hit_s

    @jax.jit
    def _baseline_step(hoisted_w: dict[str, Any], sparse_table: Any, aux_state: dict[str, Any] | None, xb: Any, yb: Any) -> tuple[Any, Any]:
        _ = aux_state
        doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
        h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(xb, doc_ids, sp_rows)
        sp_sum = sparse_table[h_bi] * s_bi[..., None] + sparse_table[h_tri] * s_tri[..., None]
        xc_norm, _, ctrl = _forward_trunk_w128_jax(hoisted_w, sp_sum, xb, cfg, True)
        return _flat_eval_nll_top1(xc_norm.reshape(-1, int(xc_norm.shape[-1])), yb.reshape(-1), hoisted_w["readout"], ctrl)

    return _baseline_step, carry_base_fn, init_c_fn


# ==============================================================================
# Gate-G4 Pure (`0` exp/softmax/logsumexp) Calibration Autopsy Engine
# ==============================================================================
def _compute_born_temp_grid_and_ranks_chunk(
    zc: Any,
    sc: Any,
    dc: Any,
    yc: Any,
    ro_h: dict[str, Any],
    meta: tuple[int, float, Any],
) -> tuple[Any, Any, Any, Any, Any]:
    """Compute exact Born probabilities, `T`-grid NLLs via `(P/P_max)^(1/T)`, & 4-bucket target ranks (`6` args)."""
    v_valid, born_floor, inv_temps = meta
    w_eff, w_pos, gamma_c = ro_h["w_eff"], ro_h["w_pos"], ro_h["gamma_coinc"]
    c_mask = jnp.arange(w_eff.shape[0], dtype=jnp.int32) < int(v_valid)

    r_v = jnp.matmul(zc, w_eff.T, preferred_element_type=jnp.float32)
    r_e = r_v + gamma_c * (r_v * r_v * r_v)
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sc[:, None] * r_e - dc[:, None])
    u2_e = u * u + WAVE103_HOMODYNE_RAMP_EPS
    up = jnp.where(u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * jax.lax.rsqrt(u2_e)), 0.0)
    up_max = jnp.maximum(jnp.max(jnp.where(c_mask[None, :], up, 1.0), axis=-1, keepdims=True), 1.0)
    us = up / up_max
    u2 = us * us
    u4 = u2 * u2
    fl_s = float(born_floor) * ((1.0 / up_max) ** 8)
    raw_p = jnp.where(c_mask[None, :], w_pos[None, :] * (u4 * u4) + fl_s, 0.0)
    z_sum = jnp.maximum(jnp.sum(raw_p, axis=-1, keepdims=True), WAVE103_SAFE_DIV_FLOOR)
    probs = raw_p / z_sum

    n_tok = int(zc.shape[0])
    rows = jnp.arange(n_tok, dtype=jnp.int32)
    valid = (yc >= 0) & (yc < int(v_valid))
    yc_safe = jnp.where(valid, yc, 0)
    p_y = jnp.maximum(probs[rows, yc_safe], 1.0e-30)
    p_max = jnp.maximum(jnp.max(probs, axis=-1), 1.0e-30)
    nll_t1 = jnp.where(valid, -jnp.log(p_y), 0.0)

    # Exact 1-indexed target rank (ties broken conservatively)
    rank = 1 + jnp.sum(jnp.where(c_mask[None, :], (raw_p > raw_p[rows, yc_safe][:, None]).astype(jnp.int32), 0), axis=-1)
    m_r1 = valid & (rank == 1)
    m_r2_10 = valid & (rank >= 2) & (rank <= 10)
    m_r11_100 = valid & (rank >= 11) & (rank <= 100)
    m_r100p = valid & (rank > 100)
    bkt_cnt = jnp.stack([jnp.sum(m_r1), jnp.sum(m_r2_10), jnp.sum(m_r11_100), jnp.sum(m_r100p)]).astype(jnp.float32)
    bkt_nll = jnp.stack([
        jnp.sum(jnp.where(m_r1, nll_t1, 0.0)),
        jnp.sum(jnp.where(m_r2_10, nll_t1, 0.0)),
        jnp.sum(jnp.where(m_r11_100, nll_t1, 0.0)),
        jnp.sum(jnp.where(m_r100p, nll_t1, 0.0)),
    ])

    # Exact temperature scaling P_T(v) = (P(v)/P_max)^(1/T) / Z_T (ZERO exp/softmax/logsumexp!)
    p_rel = jnp.where(c_mask[None, :], jnp.maximum(probs / p_max[:, None], 1.0e-30), 0.0)
    py_rel = jnp.maximum(p_y / p_max, 1.0e-30)

    def _one_inv_t(inv_t: Any) -> Any:
        q_scaled = jnp.where(c_mask[None, :], p_rel ** inv_t, 0.0)
        z_t = jnp.maximum(jnp.sum(q_scaled, axis=-1), WAVE103_SAFE_DIV_FLOOR)
        nll_t = jnp.log(z_t) - inv_t * jnp.log(py_rel)
        return jnp.sum(jnp.where(valid, nll_t, 0.0))

    temp_nlls = jax.lax.map(_one_inv_t, inv_temps)
    pmax_sum = jnp.sum(jnp.where(valid, p_max, 0.0))
    tok_sum = jnp.sum(valid.astype(jnp.float32))
    return temp_nlls, bkt_cnt, bkt_nll, pmax_sum, tok_sum


def _eval_temp_nll_only_jax(
    xc_2d: Any,
    ctrl: tuple[Any, Any],
    y_1d: Any,
    ro_h: dict[str, Any],
    meta: tuple[int, float, Any],
) -> tuple[Any, Any]:
    """Evaluate exact temperature-scaled NLL for a vector of `inv_temps` over `(xc_2d, y_1d)` (`5` args)."""
    s_1d, d_1d = ctrl
    n_tok = int(xc_2d.shape[0])
    ch = min(WAVE130_AUTOPSY_CHUNK_TOKENS, n_tok) if (n_tok % min(WAVE130_AUTOPSY_CHUNK_TOKENS, n_tok) == 0) else n_tok
    n_ch = n_tok // ch
    n_t = int(meta[2].shape[0])

    def _body(acc: tuple[Any, Any], xs: tuple[Any, Any, Any, Any]) -> tuple[tuple[Any, Any], None]:
        t_nll, _, _, _, n_v = _compute_born_temp_grid_and_ranks_chunk(xs[0], xs[1], xs[2], xs[3], ro_h, meta)
        return (acc[0] + t_nll, acc[1] + n_v), None

    (t_sum, tok_s), _ = jax.lax.scan(
        _body,
        (jnp.zeros((n_t,), dtype=jnp.float32), jnp.array(0.0, dtype=jnp.float32)),
        (xc_2d.reshape(n_ch, ch, -1), s_1d.reshape(n_ch, ch), d_1d.reshape(n_ch, ch), y_1d.reshape(n_ch, ch).astype(jnp.int32)),
    )
    return t_sum, tok_s


def _golden_refine_temperature_np(
    eval_inv_t_fn: Any,
    t_lo: float,
    t_hi: float,
) -> tuple[float, float]:
    """1D golden-section refinement of optimal temperature `T_opt` in `[t_lo, t_hi]` (`3` args)."""
    a, b = float(t_lo), float(t_hi)
    c = b - WAVE130_GOLDEN_PHI * (b - a)
    d = a + WAVE130_GOLDEN_PHI * (b - a)
    fc, fd = float(eval_inv_t_fn(1.0 / c)), float(eval_inv_t_fn(1.0 / d))
    for _ in range(WAVE130_GOLDEN_ITERS):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - WAVE130_GOLDEN_PHI * (b - a)
            fc = float(eval_inv_t_fn(1.0 / c))
        else:
            a, c, fc = c, d, fd
            d = a + WAVE130_GOLDEN_PHI * (b - a)
            fd = float(eval_inv_t_fn(1.0 / d))
    return (c, fc) if fc <= fd else (d, fd)


def run_wave130_calibration_autopsy(
    params: dict[str, Any],
    sparse_table: Any,
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    val_pack: tuple[Any, Any],
    train_pack: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Run full Gate-G4 pure calibration autopsy on `(val_pack, optional train_pack)` (`6` args <= 8)."""
    b109 = unwrap_w128_to_w109_cfg(model_cfg)
    bos_id, sp_rows, v_valid = int(b109.bos_token_id), int(model_cfg.sparse_rows), int(b109.readout_cfg.vocab_size)
    bf_val = WAVE103_HOMODYNE_FLOOR * float(calib_spec.born_floor_mult)
    hw = prepare_wave130_step_weights(params, None, model_cfg, calib_spec, eval_mode=True)
    ro_h = hw["readout"]
    inv_grid = jnp.asarray([1.0 / float(t) for t in WAVE130_TEMP_GRID], dtype=jnp.float32)

    @jax.jit
    def _autopsy_batch(hw_i: dict[str, Any], sp_i: Any, xb: Any, yb: Any) -> tuple[Any, Any, Any, Any, Any]:
        doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
        h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(xb, doc_ids, sp_rows)
        sp_sum = sp_i[h_bi] * s_bi[..., None] + sp_i[h_tri] * s_tri[..., None]
        xc_n, _, (s_1d, d_1d) = _forward_trunk_w128_jax(hw_i, sp_sum, xb, model_cfg, True)
        xc_2d, y_1d = xc_n.reshape(-1, int(xc_n.shape[-1])), yb.reshape(-1).astype(jnp.int32)
        n_tok = int(xc_2d.shape[0])
        ch = min(WAVE130_AUTOPSY_CHUNK_TOKENS, n_tok) if (n_tok % min(WAVE130_AUTOPSY_CHUNK_TOKENS, n_tok) == 0) else n_tok
        n_ch = n_tok // ch
        meta = (v_valid, bf_val, inv_grid)

        def _scan(acc: tuple[Any, ...], xs: tuple[Any, Any, Any, Any]) -> tuple[tuple[Any, ...], None]:
            tn, bc, bn, pm, tv = _compute_born_temp_grid_and_ranks_chunk(xs[0], xs[1], xs[2], xs[3], hw_i["readout"], meta)
            return (acc[0] + tn, acc[1] + bc, acc[2] + bn, acc[3] + pm, acc[4] + tv), None

        init_acc = (
            jnp.zeros((len(WAVE130_TEMP_GRID),), dtype=jnp.float32),
            jnp.zeros((4,), dtype=jnp.float32),
            jnp.zeros((4,), dtype=jnp.float32),
            jnp.array(0.0, dtype=jnp.float32),
            jnp.array(0.0, dtype=jnp.float32),
        )
        out_acc, _ = jax.lax.scan(
            _scan, init_acc, (xc_2d.reshape(n_ch, ch, -1), s_1d.reshape(n_ch, ch), d_1d.reshape(n_ch, ch), y_1d.reshape(n_ch, ch))
        )
        return out_acc

    def _run_pack(hw_use: dict[str, Any], pack_xy: tuple[Any, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        x_np, y_np = np.asarray(pack_xy[0], dtype=np.int32), np.asarray(pack_xy[1], dtype=np.int32)
        t_tot = np.zeros((len(WAVE130_TEMP_GRID),), dtype=np.float64)
        bc_tot, bn_tot = np.zeros((4,), dtype=np.float64), np.zeros((4,), dtype=np.float64)
        pm_tot, tok_tot = 0.0, 0.0
        bsz_e = 4
        for off in range(0, int(x_np.shape[0]), bsz_e):
            xb = jnp.asarray(x_np[off : off + bsz_e], dtype=jnp.int32)
            yb = jnp.asarray(y_np[off : off + bsz_e], dtype=jnp.int32)
            tn, bc, bn, pm, tv = _autopsy_batch(hw_use, sparse_table, xb, yb)
            t_tot += np.asarray(tn, dtype=np.float64)
            bc_tot += np.asarray(bc, dtype=np.float64)
            bn_tot += np.asarray(bn, dtype=np.float64)
            pm_tot += float(pm)
            tok_tot += float(tv)
        return t_tot, bc_tot, bn_tot, pm_tot, max(1.0, tok_tot)

    t_tot, bc_tot, bn_tot, pm_tot, tok_tot = _run_pack(hw, val_pack)
    grid_ces = [float(t_tot[i] / tok_tot) for i in range(len(WAVE130_TEMP_GRID))]
    idx_t1 = WAVE130_TEMP_GRID.index(1.00)
    val_ce_t1 = grid_ces[idx_t1]
    best_i = int(np.argmin(grid_ces))
    t_lo = WAVE130_TEMP_GRID[max(0, best_i - 1)]
    t_hi = WAVE130_TEMP_GRID[min(len(WAVE130_TEMP_GRID) - 1, best_i + 1)]

    # Golden-section refinement on exact 1-temp JIT (re-uses compiled trunk only across val_pack)
    @jax.jit
    def _single_inv_t_batch(hw_i: dict[str, Any], sp_i: Any, xb: Any, yb: Any, inv_t_1d: Any) -> tuple[Any, Any]:
        doc_ids = jnp.cumsum((xb == bos_id).astype(jnp.int32), axis=1)
        h_bi, s_bi, h_tri, s_tri = compute_wave128_sign_hashes_jax(xb, doc_ids, sp_rows)
        sp_sum = sp_i[h_bi] * s_bi[..., None] + sp_i[h_tri] * s_tri[..., None]
        xc_n, _, ctrl = _forward_trunk_w128_jax(hw_i, sp_sum, xb, model_cfg, True)
        return _eval_temp_nll_only_jax(xc_n.reshape(-1, int(xc_n.shape[-1])), ctrl, yb.reshape(-1), hw_i["readout"], (v_valid, bf_val, inv_t_1d))

    x_v_np, y_v_np = np.asarray(val_pack[0], dtype=np.int32), np.asarray(val_pack[1], dtype=np.int32)

    def _eval_one_inv_t(inv_t_val: float) -> float:
        it_arr = jnp.asarray([inv_t_val], dtype=jnp.float32)
        nsum, ntok = 0.0, 0.0
        for off in range(0, int(x_v_np.shape[0]), 4):
            s_c, t_c = _single_inv_t_batch(hw, sparse_table, jnp.asarray(x_v_np[off : off + 4]), jnp.asarray(y_v_np[off : off + 4]), it_arr)
            nsum += float(s_c[0])
            ntok += float(t_c)
        return nsum / max(1.0, ntok)

    t_opt, val_ce_topt = _golden_refine_temperature_np(_eval_one_inv_t, t_lo, t_hi)
    if grid_ces[best_i] < val_ce_topt:
        t_opt, val_ce_topt = float(WAVE130_TEMP_GRID[best_i]), float(grid_ces[best_i])

    # Counterfactual out_lambda = 0.0 check when bypass was active
    out_lam_zero_ce: float | None = None
    if str(calib_spec.sparse_bypass_mode) == "x0_and_xfinal":
        hw_no_out = {**hw, "sparse_scalars": {"in_lambda": hw["sparse_scalars"]["in_lambda"], "out_lambda": jnp.array(0.0, dtype=jnp.float32)}}
        t_no, _, _, _, tok_no = _run_pack(hw_no_out, val_pack)
        out_lam_zero_ce = round(float(t_no[idx_t1] / tok_no), 6)

    train_ce_t1: float | None = None
    if train_pack is not None:
        t_tr, _, _, _, tok_tr = _run_pack(hw, train_pack)
        train_ce_t1 = round(float(t_tr[idx_t1] / tok_tr), 6)

    bkt_names = ("rank_1", "rank_2_10", "rank_11_100", "rank_gt_100")
    rank_buckets = {
        nm: {
            "token_frac": round(float(bc_tot[i] / tok_tot), 5),
            "mean_nll": round(float(bn_tot[i] / max(1.0, bc_tot[i])), 5),
            "ce_contrib": round(float(bn_tot[i] / tok_tot), 5),
        }
        for i, nm in enumerate(bkt_names)
    }
    top1_frac = float(bc_tot[0] / tok_tot)
    mean_p_max = float(pm_tot / tok_tot)
    return {
        "val_ce_t1": round(val_ce_t1, 6),
        "t_opt": round(float(t_opt), 5),
        "val_ce_topt": round(float(val_ce_topt), 6),
        "calib_bleed_mnats": round((val_ce_t1 - float(val_ce_topt)) * 1000.0, 2),
        "top1_pct": round(100.0 * top1_frac, 4),
        "mean_p_max_pct": round(100.0 * mean_p_max, 4),
        "ece_top1_pct": round(100.0 * (mean_p_max - top1_frac), 4),
        "in_lambda": round(float(params["sparse_scalars"]["in_lambda"]), 5),
        "out_lambda": round(float(hw["sparse_scalars"]["out_lambda"]), 5),
        "out_lambda_zero_counterfactual_ce": out_lam_zero_ce,
        "beta_eff": round(float(ro_h["beta_eff"]), 4),
        "gamma_coinc": round(float(ro_h["gamma_coinc"]), 4),
        "train_ce_t1": train_ce_t1,
        "train_minus_val_ce": round(float(train_ce_t1 - val_ce_t1), 6) if train_ce_t1 is not None else None,
        "rank_buckets": rank_buckets,
        "temp_grid_ce": {f"{t:.2f}": round(c, 5) for t, c in zip(WAVE130_TEMP_GRID, grid_ces)},
    }


__all__ = [
    "WAVE130_ANVIL2_BETA_FAST",
    "WAVE130_ANVIL2_BETA_SLOW",
    "WAVE130_ANVIL2_ENGAGE_STEP",
    "WAVE130_ANVIL2_W_RAIL",
    "WAVE130_E3_COOLDOWN_FRAC",
    "WAVE130_E3_FIXED_COOLDOWN_BATCH_STAGES",
    "WAVE130_E3_SPARSE_MIN_MULT",
    "WAVE130_TAIL_EMA_START_TAU",
    "WAVE130_TEMP_GRID",
    "Wave130Anvil2Spec",
    "Wave130CalibSpec",
    "_apply_w130_anvil2_muon_updates",
    "build_wave130_jax_train_state",
    "make_wave130_jax_train_step",
    "make_wave130_tpu_eval_fns",
    "prepare_wave130_step_weights",
    "run_wave130_calibration_autopsy",
]
