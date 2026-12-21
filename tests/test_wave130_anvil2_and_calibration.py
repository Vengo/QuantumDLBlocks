"""Unit tests for Wave 130 `ANVIL2` twin-rail Muon, calibration autopsy, `x0_only`, & WSD `1-sqrt` (`EXPERIMENT_PLAN_149.md`)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX
from qdlblocks_jax.wave109_schedules import Wave109ScheduleConfig
from qdlblocks_jax.wave116_schedules import Wave116ScheduleConfig, compute_wave116_lr_mult, parse_wave116_batch_stages, resolve_wave116_step_bucket
from qdlblocks_jax.wave128_speedrun_model import init_wave128_jax_params, init_wave128_sparse_table
from qdlblocks_jax.wave129_lr_and_sign_sparse import WAVE129_STAGE1_ARMS
from qdlblocks_jax.wave130_anvil2_and_calibration import (
    WAVE130_ANVIL2_BETA_FAST,
    WAVE130_ANVIL2_BETA_SLOW,
    WAVE130_ANVIL2_ENGAGE_STEP,
    WAVE130_ANVIL2_W_RAIL,
    WAVE130_E3_COOLDOWN_FRAC,
    WAVE130_E3_FIXED_COOLDOWN_BATCH_STAGES,
    WAVE130_E3_SPARSE_MIN_MULT,
    Wave130Anvil2Spec,
    Wave130CalibSpec,
    _golden_refine_temperature_np,
    build_wave130_jax_train_state,
    make_wave130_jax_train_step,
    prepare_wave130_step_weights,
    run_wave130_calibration_autopsy,
)
from scripts.run_wave130_anvil2_and_calib import resolve_wave130_arm_configs
from tests.test_wave128_speedrun_model import _make_tiny_w128_cfg


def test_wave130_arm_configs_and_e3_wsd_inv_sqrt_schedule() -> None:
    p1, a1, c1 = resolve_wave130_arm_configs("E1")
    p2, a2, c2 = resolve_wave130_arm_configs("E2", e2_sparse_wd=1.0e-3, e2_born_floor_mult=2.0)
    p3, a3, c3 = resolve_wave130_arm_configs("E3", e2_sparse_wd=1.0e-3, e2_born_floor_mult=2.0)

    assert a1.muon_variant == "anvil2" and a1.beta_fast == WAVE130_ANVIL2_BETA_FAST and a1.beta_slow == WAVE130_ANVIL2_BETA_SLOW
    assert a1.w_rail == WAVE130_ANVIL2_W_RAIL and a1.rail_engage_step == WAVE130_ANVIL2_ENGAGE_STEP
    assert c1.sparse_bypass_mode == "x0_and_xfinal" and c2.sparse_bypass_mode == "x0_only" and c3.sparse_bypass_mode == "x0_only"
    assert c2.sparse_per_hit_wd == pytest.approx(1.0e-3) and c2.born_floor_mult == pytest.approx(2.0)
    assert p3.decay_shape == "inv_sqrt" and p3.cooldown_frac == pytest.approx(WAVE130_E3_COOLDOWN_FRAC)
    assert c3.sparse_min_mult == pytest.approx(WAVE130_E3_SPARSE_MIN_MULT)

    s_cfg = Wave109ScheduleConfig(schedule_mode="wsd_ramp", batch_schedule_mode="wsd_ramp", wsd_cooldown_frac=p3.cooldown_frac, min_lr_ratio=0.10, base_batch_tokens=65_536, base_micro_batch=2)
    w116 = Wave116ScheduleConfig(base=s_cfg, decay_shape="inv_sqrt", lr_scale_mode="coupled", batch_stages=parse_wave116_batch_stages(WAVE130_E3_FIXED_COOLDOWN_BATCH_STAGES))
    # Peak LR held through tau = 0.80, then 1 - sqrt(u) decay
    assert compute_wave116_lr_mult(260_000_000, 330_000_000, w116) == pytest.approx(1.0)
    mid_lr = compute_wave116_lr_mult(297_000_000, 330_000_000, w116)  # u = 0.5 -> 0.1 + 0.9*(1 - sqrt(0.5))
    assert mid_lr == pytest.approx(0.10 + 0.90 * (1.0 - math.sqrt(0.5)), rel=1e-3)
    # Fixed B = 32K through cooldown (tau = 0.40 and tau = 0.95 both give 32,768 tokens/step)
    mb_a, t_a, ga_a, _ = resolve_wave116_step_bucket(132_000_000, 330_000_000, w116)
    mb_b, t_b, ga_b, _ = resolve_wave116_step_bucket(313_500_000, 330_000_000, w116)
    assert mb_a * t_a * ga_a == 32_768 and mb_b * t_b * ga_b == 32_768


def test_wave130_anvil2_stiefel_step_x0_only_and_calibration_autopsy() -> None:
    cfg = _make_tiny_w128_cfg("flat_homodyne")
    params = init_wave128_jax_params(cfg, seed=130)
    sp_tbl = init_wave128_sparse_table(cfg)
    anv = Wave130Anvil2Spec(muon_variant="anvil2", rail_engage_step=1)
    cal_x0 = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=1.0e-3, born_floor_mult=2.0)

    opt_state, opt_meta = build_wave130_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS["L0"], anv, cal_x0)
    assert "muon_buf_slow" in opt_state
    assert set(opt_state["muon_buf_slow"].keys()) == set(opt_state["muon_buf"].keys())
    assert opt_meta["muon_variant"] == "anvil2" and opt_meta["sparse_bypass_mode"] == "x0_only"

    # Synthetic golden-section temperature recovery (runs on CPU even when JAX is absent)
    t_rec, f_rec = _golden_refine_temperature_np(lambda inv_t: (1.0 / inv_t - 1.234) ** 2, 1.0, 1.5)
    assert t_rec == pytest.approx(1.234, abs=1.0e-2) and f_rec < 1.0e-4

    if not HAS_JAX:
        return

    import jax
    import jax.numpy as jnp

    # Verify x0_only detaches out_lambda strictly to 0.0
    hw_x0 = prepare_wave130_step_weights(params, None, cfg, cal_x0, eval_mode=False)
    assert float(hw_x0["sparse_scalars"]["out_lambda"]) == 0.0

    step_fn = make_wave130_jax_train_step(cfg, cal_x0, opt_meta, enable_mtp=True, use_sampled_ro=True)
    rng = np.random.default_rng(7)
    xm = jnp.asarray(rng.integers(0, 127, size=(1, 2, 16)), dtype=jnp.int32)
    ym = jnp.asarray(rng.integers(0, 127, size=(1, 2, 16)), dtype=jnp.int32)
    out_lam_before = float(params["sparse_scalars"]["out_lambda"])

    for st in range(3):
        sched = (jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.2, 0.35], dtype=jnp.float32), jax.random.PRNGKey(10 + st))
        params, sp_tbl, opt_state, (loss_v, nz_v) = step_fn(params, sp_tbl, opt_state, (xm, ym), sched)
        assert math.isfinite(float(loss_v)) and float(nz_v) >= 0.0

    # out_lambda received zero gradient under x0_only
    assert float(params["sparse_scalars"]["out_lambda"]) == pytest.approx(out_lam_before)
    # Slow rail populated and differs from fast rail after 3 steps
    for k in opt_state["muon_buf"]:
        diff = float(jnp.max(jnp.abs(opt_state["muon_buf"][k] - opt_state["muon_buf_slow"][k])))
        assert diff > 0.0
        # Real Stiefel unitary leaves stay orthonormal (W^T W == I) after twin-rail NS-2
        if opt_meta["buckets"][k] == "real_unitary":
            w_leaf = params
            for part in k.split("."):
                w_leaf = w_leaf[part]
            w_np = np.asarray(w_leaf, dtype=np.float32)
            if w_np.shape[-2] < w_np.shape[-1]:
                w_np = np.swapaxes(w_np, -2, -1)
            gram = np.matmul(np.swapaxes(w_np, -2, -1), w_np)
            eye = np.eye(gram.shape[-1], dtype=np.float32)
            assert float(np.max(np.abs(gram - eye))) < 5.0e-2

    # Calibration autopsy conservation & T_opt <= CE(1.0)
    val_pack = (rng.integers(0, 127, size=(4, 16), dtype=np.int32), rng.integers(0, 127, size=(4, 16), dtype=np.int32))
    cal_both = Wave130CalibSpec(sparse_bypass_mode="x0_and_xfinal")
    aut = run_wave130_calibration_autopsy(params, sp_tbl, cfg, cal_both, val_pack, val_pack)
    bkt_sum_ce = sum(float(v["ce_contrib"]) for v in aut["rank_buckets"].values())
    bkt_sum_frac = sum(float(v["token_frac"]) for v in aut["rank_buckets"].values())
    assert bkt_sum_frac == pytest.approx(1.0, abs=1e-4)
    assert bkt_sum_ce == pytest.approx(float(aut["val_ce_t1"]), abs=1e-3)
    assert float(aut["val_ce_topt"]) <= float(aut["val_ce_t1"]) + 1e-5
    assert aut["out_lambda_zero_counterfactual_ce"] is not None
    assert float(aut["train_minus_val_ce"]) == pytest.approx(0.0, abs=1e-5)
