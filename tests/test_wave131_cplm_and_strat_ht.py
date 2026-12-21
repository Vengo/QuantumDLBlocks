"""Unit tests for Wave 131 `SR-2a` Born `CPLM`, `SR-2b` Stratified-HT, Case-Canon, Group-Clip, & 5-Bucket / $R_{\\text{PR}}$ Autopsy."""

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
from qdlblocks_jax.wave128_speedrun_model import init_wave128_sparse_table
from qdlblocks_jax.wave129_lr_and_sign_sparse import WAVE129_STAGE1_ARMS
from qdlblocks_jax.wave130_anvil2_and_calibration import Wave130Anvil2Spec, Wave130CalibSpec
from qdlblocks_jax.wave131_cplm_and_stratified_ht import (
    WAVE131_CASE_CANON_BOS_ID,
    Wave131VariantSpec,
    build_gpt2_case_canonical_lut,
    build_stratified_ht_candidates_jax,
    build_wave131_jax_train_state,
    compute_cplm_copy_probs_jax,
    compute_cplm_qk_and_gate_jax,
    init_wave131_jax_params,
    make_wave131_jax_train_step,
    prepare_wave131_step_weights,
)
from qdlblocks_jax.wave131_eval_and_autopsy import make_wave131_tpu_eval_fns, run_wave131_5bucket_and_pr_autopsy
from scripts.run_wave131_cplm_and_strat_ht import resolve_wave131_arm_configs
from tests.test_wave128_speedrun_model import _make_tiny_w128_cfg


def test_wave131_arm_plans_params_and_case_canon_lut() -> None:
    p1, a1, c1, v1 = resolve_wave131_arm_configs("F1")
    p2, a2, c2, v2 = resolve_wave131_arm_configs("F2")
    assert p1.num_layers == 8 and (not v1.case_insensitive_sparse) and (not v1.separate_group_grad_clip)
    assert p2.num_layers == 10 and v2.case_insensitive_sparse and v2.separate_group_grad_clip
    assert a1.muon_variant == "anvil2" and c1.sparse_bypass_mode == "x0_only" and c2.sparse_per_hit_wd == pytest.approx(0.001)

    cfg = _make_tiny_w128_cfg("flat_homodyne")
    var_t = Wave131VariantSpec(enable_cplm=True, d_copy=16, stratified_head_k=16, sampled_slice_tokens=16, sampled_k=64)
    params = init_wave131_jax_params(cfg, var_t, seed=131)
    assert "copy_head" in params
    opt_state, opt_meta = build_wave131_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS["L0"], a1, c1)
    assert opt_meta["buckets"]["copy_head.q_copy_proj"] == "real_muon"
    assert opt_meta["buckets"]["copy_head.copy_gamma_raw"] == "attn_gamma"
    assert "copy_head.q_copy_proj" in opt_state["muon_buf_slow"]

    lut, n_map = build_gpt2_case_canonical_lut(50_304, 50_257)
    assert lut.shape == (50_304,) and int(lut[WAVE131_CASE_CANON_BOS_ID]) == WAVE131_CASE_CANON_BOS_ID
    assert n_map >= 0


def test_wave131_cplm_strict_causality_strat_ht_and_5bucket_autopsy() -> None:
    if not HAS_JAX:
        return
    import jax
    import jax.numpy as jnp

    cfg = _make_tiny_w128_cfg("flat_homodyne")
    var_t = Wave131VariantSpec(enable_cplm=True, d_copy=16, stratified_head_k=16, sampled_slice_tokens=16, sampled_k=64, separate_group_grad_clip=True)
    anv = Wave130Anvil2Spec(muon_variant="anvil2", rail_engage_step=1)
    cal = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    params = init_wave131_jax_params(cfg, var_t, seed=131)
    sp_tbl = init_wave128_sparse_table(cfg)

    # 1. Exact strict causality (s < t) & same-doc <BOS> isolation on CPLM pointer
    rng = np.random.default_rng(131)
    xc = jnp.asarray(rng.standard_normal((2, 16, 64)).astype(np.float32))
    toks = jnp.asarray(rng.integers(1, 120, size=(2, 16)), dtype=jnp.int32).at[:, 8].set(127)
    tgts = jnp.asarray(rng.integers(1, 120, size=(2, 16)), dtype=jnp.int32)
    docs = jnp.cumsum((toks == 127).astype(jnp.int32), axis=1)
    q1, k1, g1, gm1, ep1, _ = compute_cplm_qk_and_gate_jax(xc, docs, params["copy_head"])
    pc1, hit1, al1 = compute_cplm_copy_probs_jax(q1, k1, toks, tgts, docs, (gm1, ep1))
    # Mutating future position t=10 must have ZERO effect on positions 0..10 (strictly s < t!)
    xc_mut = xc.at[:, 10, :].set(xc[:, 10, :] + 5.0)
    toks_mut = toks.at[:, 10].set(42)
    q2, k2, _, _, _, _ = compute_cplm_qk_and_gate_jax(xc_mut, docs, params["copy_head"])
    pc2, _, _ = compute_cplm_copy_probs_jax(q2, k2, toks_mut, tgts, docs, (gm1, ep1))
    assert float(jnp.max(jnp.abs(pc1[:, :10] - pc2[:, :10]))) == 0.0
    # Position 8 is a new <BOS> doc -> strictly zero copy attention to positions < 8
    assert float(jnp.max(jnp.abs(al1[:, 8, :8]))) == 0.0
    assert float(jnp.max(jnp.abs(al1[:, 0, :]))) == 0.0

    # 2. Stratified-HT exactness: all slice targets + top-16 povm_w fixed with ht_mult == 1.0, sum(ht_mult) == V_valid
    w_pos_syn = jnp.linspace(0.1, 10.0, 128, dtype=jnp.float32)
    y_sl = jnp.array([3, 7, 11, 3, 19, 25, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49], dtype=jnp.int32)
    c_ids, ht_m, loc_t, v_m = build_stratified_ht_candidates_jax(y_sl, w_pos_syn, jax.random.PRNGKey(5), 127, (64, 16))
    assert float(jnp.sum(ht_m)) == pytest.approx(127.0, rel=1e-4)
    assert bool(jnp.all(loc_t[v_m] >= 0))
    assert float(jnp.max(jnp.abs(ht_m[loc_t[v_m]] - 1.0))) == 0.0

    # 3. End-to-end Wave 131 train step (sampled + full) + separate group grad clip + ratio telemetry
    opt_state, opt_meta = build_wave131_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS["L0"], anv, cal)
    xm = jnp.asarray(rng.integers(0, 127, size=(1, 2, 16)), dtype=jnp.int32)
    ym = jnp.asarray(rng.integers(0, 127, size=(1, 2, 16)), dtype=jnp.int32)
    for use_samp in (True, False):
        step_fn = make_wave131_jax_train_step(cfg, cal, var_t, opt_meta, step_flags=(use_samp, use_samp))
        sched = (jnp.array(1.0), jnp.ones((5,)), jnp.array([1.0, 0.2, 1.0]), jax.random.PRNGKey(77))
        params, sp_tbl, opt_state, (lv, nz, ges, gbb, grat) = step_fn(params, sp_tbl, opt_state, (xm, ym), sched, None)
        assert math.isfinite(float(lv)) and float(gbb) > 0.0 and float(grat) >= 0.0

    # 4. Exact blended 5-bucket Target-Rank CE + Top-5-Top-1 + R_PR autopsy + TPU eval fns
    val_pack = (rng.integers(0, 127, size=(4, 16), dtype=np.int32), rng.integers(0, 127, size=(4, 16), dtype=np.int32))
    aut = run_wave131_5bucket_and_pr_autopsy(params, sp_tbl, cfg, (cal, var_t), val_pack, None)
    bkt_ce = sum(float(v["ce_contrib"]) for v in aut["rank_buckets_5"].values())
    bkt_fr = sum(float(v["token_frac"]) for v in aut["rank_buckets_5"].values())
    assert bkt_fr == pytest.approx(1.0, abs=1e-4)
    assert bkt_ce == pytest.approx(float(aut["val_ce_t1"]), abs=1e-3)
    assert float(aut["hidden_r_pr"]) >= 1.0 and float(aut["top5_minus_top1_pct"]) >= 0.0

    base_fn, carry_fn, init_c_fn = make_wave131_tpu_eval_fns(cfg, cal, var_t, None)
    hw = prepare_wave131_step_weights(params, None, cfg, cal, eval_mode=True)
    nll_b, hit_b = base_fn(hw, sp_tbl, None, jnp.asarray(val_pack[0]), jnp.asarray(val_pack[1]))
    assert float(nll_b) / 64.0 == pytest.approx(float(aut["val_ce_t1"]), abs=1e-3)
    c0 = init_c_fn(4)
    nll_c, hit_c, _ = carry_fn(hw, sp_tbl, None, jnp.asarray(val_pack[0]), jnp.asarray(val_pack[1]), c0, jnp.array(0, dtype=jnp.int32))
    assert math.isfinite(float(nll_c)) and int(hit_c) >= 0 and int(hit_b) >= 0
