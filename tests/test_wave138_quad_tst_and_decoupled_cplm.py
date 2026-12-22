"""Unit tests for Wave 138 Quadrature `TST` zero-leakage, decoupled `CPLM` freeze/plateau, `1x` gate LR, & EF budgets."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX  # noqa: E402
from qdlblocks_jax.wave109_pallas_model import Wave109JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave128_speedrun_model import Wave128JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave129_lr_and_sign_sparse import WAVE129_STAGE1_ARMS  # noqa: E402
from qdlblocks_jax.wave130_anvil2_and_calibration import Wave130Anvil2Spec, Wave130CalibSpec  # noqa: E402
from qdlblocks_jax.wave137_moe8_and_engram import (  # noqa: E402
    build_gf2_walsh128_codebook_np,
    init_wave137_jax_params,
    init_wave137_sparse_table,
)
from qdlblocks_jax.wave138_quad_tst_and_decoupled_cplm import (  # noqa: E402
    WAVE138_SPARSE_GATE_BASE_ADAM_LR,
    Wave138TstSpec,
    build_wave138_jax_train_state,
    compute_wave138_copy_lr_mult,
    make_wave138_jax_train_step,
    partition_wave138_jax_params,
    verify_wave138_tst_zero_leakage_jax,
)
from scripts.run_wave128_speedrun import _build_w128_cfg  # noqa: E402
from scripts.run_wave138_engram_and_quad_tst import (  # noqa: E402
    WAVE138_TARGET_STRAT_HT_EF,
    _make_w138_ns,
    resolve_wave138_arm_configs,
    select_wave138_auto_m3_arm,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp


def _replace_inner_w109(cfg: Wave128JaxModelConfig, new_w109: Wave109JaxModelConfig) -> Wave128JaxModelConfig:
    b110 = cfg.base.base.base.base.base.base.base
    b111 = cfg.base.base.base.base.base.base
    b112 = cfg.base.base.base.base.base
    b123 = cfg.base.base.base.base
    b124 = cfg.base.base.base
    b125 = cfg.base.base
    b126 = cfg.base
    n110 = replace(b110, base=new_w109)
    n111 = replace(b111, base=n110)
    n112 = replace(b112, base=n111)
    n123 = replace(b123, base=n112)
    n124 = replace(b124, base=n123)
    n125 = replace(b125, base=n124)
    n126 = replace(b126, base=n125)
    return replace(cfg, base=n126)


def _tiny_w138_cfg() -> Wave128JaxModelConfig:
    import argparse

    plan, lr_s, _, _, tst, _ = resolve_wave138_arm_configs("M1")
    ns = _make_w138_ns(plan, tst, lr_s, argparse.Namespace(log_every=200, smoke_steps=0, out_dir=Path("/tmp")))
    ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim, ns.num_ve_banks = (
        4, 32, 2, 64, 4, 96, 2
    )
    ns.sparse_rows, ns.sampled_neg_k, ns.block_q, ns.block_k, ns.mlp_qt_mode = 256, 32, 32, 32, "bf16"
    w128 = _build_w128_cfg(ns, (False, 2, 64, 16, "3:1"), 0.25)
    b109 = w128.base.base.base.base.base.base.base.base
    rc_s = replace(b109.readout_cfg, vocab_size=128, vocab_pad=128, d_model_ri=64, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
    ac_s = replace(b109.attn_cfg, use_pallas=False)
    return _replace_inner_w109(w128, replace(b109, readout_cfg=rc_s, attn_cfg=ac_s, ve_num_phases=16, bfloat16_weights=False, bos_token_id=127))


def test_wave138_ef_budgets_and_auto_m3_selector() -> None:
    """Verify all 5 Wave 138 arms land on exact `0.2250 +/- 0.002` Strat-HT EF and Auto-M3 routes cleanly."""
    for aid in ("M1", "M2", "M3_A", "M3_B", "M3_C"):
        plan, _, _, _, tst_spec, f_info = resolve_wave138_arm_configs(aid)
        ef = float(f_info["exact_strat_ht_flops_per_tok"]) * float(plan.target_tokens) / 1.0e18
        assert abs(ef - WAVE138_TARGET_STRAT_HT_EF) <= 0.002, f"{aid} EF={ef:.4f} drifted from 0.2250"
        if tst_spec.tst_enabled:
            assert compute_wave138_copy_lr_mult(0, 1000, 1.0, tst_spec) == 0.0
            mid_plat = int((0.5 * (tst_spec.tau_tst + tst_spec.copy_cd_start)) * 1000)
            assert abs(compute_wave138_copy_lr_mult(mid_plat, 1000, 0.7, tst_spec) - 1.0) < 1e-6
            assert abs(compute_wave138_copy_lr_mult(1000, 1000, 0.1, tst_spec) - 0.1) < 1e-6

    m1_win = {"official_10m_baseline": {"ce": 3.389}}
    m2_win_hi_cp = {"official_10m_baseline": {"ce": 3.380}, "calibration_autopsy": {"cplm_ce_gain_mnats": 212.0}}
    m2_win_lo_cp = {"official_10m_baseline": {"ce": 3.385}, "calibration_autopsy": {"cplm_ce_gain_mnats": 195.0}}
    m1_flat = {"official_10m_baseline": {"ce": 3.393}}
    assert select_wave138_auto_m3_arm(m1_win, m2_win_hi_cp)[0] == "M3_A"
    assert select_wave138_auto_m3_arm(m1_flat, m2_win_hi_cp)[0] == "M3_B"
    assert select_wave138_auto_m3_arm(m1_flat, m2_win_lo_cp)[0] == "M3_C"


@pytest.mark.parametrize("sparse_mode", ("split2_x0", "engram4_x0_l2"))
def test_wave138_tst_zero_leakage_and_j_orthogonality(sparse_mode: str) -> None:
    """Verify exact `0.0` target leakage, `0.0` cross-`<BOS>` leakage, & `<1e-5` `J` ortho/norm err on both modes."""
    cfg = _tiny_w138_cfg()
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    tst = Wave138TstSpec(tst_enabled=True, tau_tst=0.35, copy_cd_start=0.50, sparse_mode=sparse_mode)
    var = tst.to_w137_spec()
    params = init_wave137_jax_params(cfg, var, seed=42)
    if not HAS_JAX:
        v = np.random.default_rng(777).standard_normal((2, 16, 64)).astype(np.float32)
        jv = np.stack((-v[..., 1::2], v[..., 0::2]), axis=-1).reshape(v.shape)
        assert float(np.max(np.abs(np.sum(v * jv, axis=-1)))) < 1.0e-5
        assert float(np.max(np.abs(np.linalg.norm(jv, axis=-1) - np.linalg.norm(v, axis=-1)))) < 1.0e-5
        return
    rng = np.random.default_rng(138)
    sp_tbl = tuple(jnp.asarray(rng.normal(0.0, 0.15, size=t.shape).astype(np.float32)) for t in init_wave137_sparse_table(cfg, var))
    rep = verify_wave138_tst_zero_leakage_jax(params, sp_tbl, cfg, calib, var)
    assert rep["tst_target_leak_max"] == 0.0, f"Target leak detected: {rep}"
    assert rep["tst_bos_leak_max"] == 0.0, f"Cross-BOS leak detected: {rep}"
    assert rep["quadrature_j_ortho_err"] < 1.0e-5, f"J ortho error: {rep}"
    assert rep["quadrature_j_norm_err"] < 1.0e-5, f"J norm error: {rep}"


def test_wave138_1x_gate_lr_and_decoupled_copy_freeze() -> None:
    """Verify `1x` `sparse_gate_proj` routing AND bit-for-bit `copy_head` freeze during `s=2` -> wakeup in `s=1`."""
    cfg = _tiny_w138_cfg()
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    anvil = Wave130Anvil2Spec(muon_variant="anvil2")
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    tst = Wave138TstSpec(tst_enabled=True, tau_tst=0.35, copy_cd_start=0.50, sparse_mode="engram4_x0_l2")
    var = tst.to_w137_spec()

    params = init_wave137_jax_params(cfg, var, seed=7)
    bkts = partition_wave138_jax_params(params, cfg)
    assert bkts["sparse_gate.weight"] == "sparse_gate_proj"
    assert bkts["sparse_gate.bias"] == "sparse_gate_proj"
    assert bkts["engram_l2_gate.weight"] == "sparse_gate_proj"
    assert bkts["engram_l2_gate.bias"] == "sparse_gate_proj"
    assert bkts["sparse_gate.in_lambda_bi"] == "scalar"
    assert bkts["engram_l2_gate.in_lambda_tri"] == "scalar"

    sp_tbl = init_wave137_sparse_table(cfg, var)
    opt_state, opt_meta = build_wave138_jax_train_state(params, cfg, lr_spec, anvil, calib, tst, muon_wd=0.01)
    assert abs(float(opt_meta["sparse_gate_proj"]) - WAVE138_SPARSE_GATE_BASE_ADAM_LR) < 1.0e-9
    assert int(opt_state["copy_step"]) == 0
    if not HAS_JAX:
        return

    q_copy_init = np.asarray(params["copy_head"]["q_copy_proj"], dtype=np.float32).copy()
    g_bias_init = np.asarray(params["copy_head"]["copy_gate_bias"], dtype=np.float32).copy()
    wh_dev = jnp.asarray(build_gf2_walsh128_codebook_np(128), dtype=jnp.float32)
    rng = np.random.default_rng(1381)
    xb = jnp.asarray(rng.integers(0, 126, size=(2, 2, 64), dtype=np.int32))
    yb = jnp.asarray(rng.integers(0, 126, size=(2, 2, 64), dtype=np.int32))

    # Step 1: s=2 with copy_lr_mult=0.0 -> copy_head MUST stay bit-for-bit frozen and copy_step == 0
    step_s2 = make_wave138_jax_train_step(cfg, calib, var, opt_meta, step_flags=(False, True, True))
    sc_s2 = (jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.0, 1.0, 0.0], dtype=jnp.float32), jax.random.PRNGKey(1))
    params, sp_tbl, opt_state, out1 = step_s2(params, sp_tbl, opt_state, (xb, yb), sc_s2, (None, wh_dev))
    assert np.isfinite(float(out1[0]))
    assert int(opt_state["copy_step"]) == 0
    assert float(np.max(np.abs(np.asarray(params["copy_head"]["q_copy_proj"]) - q_copy_init))) == 0.0
    assert float(np.max(np.abs(np.asarray(params["copy_head"]["copy_gate_bias"]) - g_bias_init))) == 0.0

    # Step 2: s=1 with copy_lr_mult=1.0 -> copy_head MUST wake up and copy_step == 1
    step_s1 = make_wave138_jax_train_step(cfg, calib, var, opt_meta, step_flags=(False, True, False))
    sc_s1 = (jnp.array(0.8, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.0, 0.8, 1.0], dtype=jnp.float32), jax.random.PRNGKey(2))
    params, sp_tbl, opt_state, out2 = step_s1(params, sp_tbl, opt_state, (xb, yb), sc_s1, (None, wh_dev))
    assert np.isfinite(float(out2[0]))
    assert int(opt_state["copy_step"]) == 1
    assert float(np.max(np.abs(np.asarray(params["copy_head"]["q_copy_proj"]) - q_copy_init))) > 0.0
