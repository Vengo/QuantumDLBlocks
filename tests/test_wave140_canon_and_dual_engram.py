"""Unit tests for Wave 140 `<BOS>`-isolated `Canon-k4` convs, Dual-View `6×128d` Multi-Hash Engram, & Update-Cautious WD."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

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
from qdlblocks_jax.wave137_moe8_and_engram import build_gf2_walsh128_codebook_np  # noqa: E402
from qdlblocks_jax.wave138_quad_tst_and_decoupled_cplm import WAVE138_SPARSE_GATE_BASE_ADAM_LR  # noqa: E402
from qdlblocks_jax.wave140_canon_and_dual_engram import (  # noqa: E402
    WAVE140_DUAL6_DIMS_768,
    Wave140Spec,
    apply_wave140_causal_canon_k4_jax,
    apply_wave140_update_cautious_wd_jax,
    build_wave140_jax_train_state,
    compute_wave140_order_sign_hashes_jax,
    init_wave140_jax_params,
    init_wave140_sparse_table,
    make_wave140_jax_train_step,
    partition_wave140_jax_params,
    prepare_wave140_step_weights,
    resolve_wave140_sparse_dims,
)
from qdlblocks_jax.wave140_eval_and_autopsy import make_wave140_tpu_eval_fns  # noqa: E402
from scripts.run_wave128_speedrun import _build_w128_cfg  # noqa: E402
from scripts.run_wave140_canon_and_dual_suite import (  # noqa: E402
    WAVE140_TARGET_STRAT_HT_EF,
    _make_w140_ns,
    resolve_wave140_arm_configs,
    select_wave140_auto_o3,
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
    return replace(
        cfg,
        base=replace(
            b126,
            base=replace(
                b125,
                base=replace(
                    b124,
                    base=replace(b123, base=replace(b112, base=replace(b111, base=replace(b110, base=new_w109)))),
                ),
            ),
        ),
    )


def _tiny_w140_cfg(num_layers: int = 4) -> Wave128JaxModelConfig:
    plan, lr_s, _, _, sp, _ = resolve_wave140_arm_configs("O1")
    ns = _make_w140_ns(plan, sp, lr_s, argparse.Namespace(log_every=200, smoke_steps=0, out_dir=Path("/tmp")))
    ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim, ns.num_ve_banks = (
        int(num_layers), 36, 2, 64, 4, 96, 2
    )
    ns.sparse_rows, ns.sampled_neg_k, ns.block_q, ns.block_k, ns.mlp_qt_mode = 256, 32, 32, 32, "bf16"
    w128 = _build_w128_cfg(ns, (False, 2, 64, 16, "3:1"), 0.25)
    b109 = w128.base.base.base.base.base.base.base.base
    rc_s = replace(b109.readout_cfg, vocab_size=128, vocab_pad=128, d_model_ri=72, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
    ac_s = replace(b109.attn_cfg, use_pallas=False)
    return _replace_inner_w109(w128, replace(b109, readout_cfg=rc_s, attn_cfg=ac_s, ve_num_phases=16, bfloat16_weights=False, bos_token_id=127))


def test_wave140_ef_budgets_dims_and_auto_o3_selector() -> None:
    """Verify `128`-lane alignment, `0.2250 +/- 0.002` Strat-HT EF budgets, & Auto-O3 Branch A/B logic."""
    assert resolve_wave140_sparse_dims(768, "engram4_x0_l2") == (256, 128, 128, 256)
    assert resolve_wave140_sparse_dims(768, "dual6_x0_l2") == WAVE140_DUAL6_DIMS_768
    assert all((w % 128) == 0 for w in resolve_wave140_sparse_dims(768, "dual6_x0_l2"))

    for aid in ("O1", "O2", "O3_A", "O3_B_N1", "O3_B_O1", "O3_B_O2"):
        plan, _, _, _, _, f_info = resolve_wave140_arm_configs(aid)
        ef = float(f_info["exact_strat_ht_flops_per_tok"]) * float(plan.target_tokens) / 1.0e18
        assert abs(ef - WAVE140_TARGET_STRAT_HT_EF) <= 0.002, f"{aid} EF={ef:.4f} out of range"

    o1_win = {"official_10m_baseline": {"ce": 3.3780}, "official_10m_carry_kv": {"ce": 3.3470}}
    o2_win = {"official_10m_baseline": {"ce": 3.3775}, "official_10m_carry_kv": {"ce": 3.3475}}
    o2_flat = {"official_10m_baseline": {"ce": 3.3815}, "official_10m_carry_kv": {"ce": 3.3508}}
    o1_flat = {"official_10m_baseline": {"ce": 3.3820}, "official_10m_carry_kv": {"ce": 3.3510}}
    assert select_wave140_auto_o3(o1_win, o2_win)[0] == "O3_A"
    assert select_wave140_auto_o3(o1_win, o2_flat)[0] == "O3_B_O1"
    assert select_wave140_auto_o3(o1_flat, o2_win)[0] == "O3_B_O2"
    assert select_wave140_auto_o3(o1_flat, o2_flat)[0] == "O3_B_N1"


def test_wave140_canon_bos_isolation_1x_lr_routing_and_cautious_wd() -> None:
    """Verify zero-init `Canon` identity, `0.0` `<BOS>` leakage, `1×` LR routing, & `u*p > 0` cautious WD."""
    cfg = _tiny_w140_cfg()
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    anvil = Wave130Anvil2Spec(muon_variant="anvil2")
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    spec = Wave140Spec(sparse_mode="dual6_x0_l2", norm_invar_fusion=True, enable_canon=True, anvil_wd_mode="update_cautious_1p5x")
    params = init_wave140_jax_params(cfg, spec, seed=140)
    bkts = partition_wave140_jax_params(params, cfg)
    assert bkts["canon_e"] == "sparse_gate_proj"
    for idx_l in range(4):
        assert bkts[f"blocks.{idx_l}.canon_a"] == "sparse_gate_proj"
        assert bkts[f"blocks.{idx_l}.canon_c"] == "sparse_gate_proj"
    for gk in ("sparse_gate", "engram_l2_gate"):
        assert bkts[f"{gk}.weight"] == "sparse_gate_proj"
        assert bkts[f"{gk}.bias"] == "sparse_gate_proj"
        assert bkts[f"{gk}.in_lambda"] == "scalar"
    _, opt_meta = build_wave140_jax_train_state(params, cfg, lr_spec, anvil, calib, spec, muon_wd=0.01)
    assert abs(float(opt_meta["sparse_gate_proj"]) - WAVE138_SPARSE_GATE_BASE_ADAM_LR) < 1.0e-9
    assert opt_meta["anvil_wd_mode"] == "update_cautious_1p5x"

    if not HAS_JAX:
        p = np.array([2.0, -2.0, 2.0, -2.0], dtype=np.float32)
        u = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float32)
        dec = np.where((u * p) > 0.0, 0.015 * p, 0.0)
        assert dec[0] > 0.0 and dec[1] < 0.0 and dec[2] == 0.0 and dec[3] == 0.0
        return

    rng = np.random.default_rng(140)
    h1 = jnp.asarray(rng.standard_normal((2, 16, 72)).astype(np.float32))
    h2 = h1.at[:, :8, :].set(jnp.asarray(rng.standard_normal((2, 8, 72)).astype(np.float32) * 5.0))
    doc_ids = jnp.asarray([[0] * 8 + [1] * 8, [0] * 8 + [1] * 8], dtype=jnp.int32)
    w_zero = jnp.zeros((4, 72), dtype=jnp.float32)
    assert float(jnp.max(jnp.abs(apply_wave140_causal_canon_k4_jax(h1, doc_ids, w_zero) - h1))) == 0.0
    w_nz = jnp.asarray(rng.standard_normal((4, 72)).astype(np.float32) * 0.25)
    y1 = apply_wave140_causal_canon_k4_jax(h1, doc_ids, w_nz)
    y2 = apply_wave140_causal_canon_k4_jax(h2, doc_ids, w_nz)
    assert float(jnp.max(jnp.abs(y1[:, 8:, :] - y2[:, 8:, :]))) == 0.0  # exact 0.0 cross-BOS leakage!
    # Exact carry_kv boundary parity for Canon-k4
    y_part2 = apply_wave140_causal_canon_k4_jax(h1[:, 8:, :], doc_ids[:, 8:], w_nz, (h1[:, 5:8, :], doc_ids[:, 5:8]))
    assert float(jnp.max(jnp.abs(y1[:, 8:, :] - y_part2))) < 1.0e-5
    # Exact update * param > 0 cautious WD check (1.5x)
    p_j = jnp.array([2.0, -2.0, 2.0, -2.0], dtype=jnp.float32)
    u_j = jnp.array([1.0, -1.0, -1.0, 1.0], dtype=jnp.float32)
    pn_j = apply_wave140_update_cautious_wd_jax(p_j, u_j, jnp.array(0.1, dtype=jnp.float32), 0.01, 1.5)
    expected = jnp.array([2.0 - 0.1 * (1.0 + 0.03), -2.0 - 0.1 * (-1.0 - 0.03), 2.0 + 0.1, -2.0 - 0.1], dtype=jnp.float32)
    assert float(jnp.max(jnp.abs(pn_j - expected))) < 1.0e-6


@pytest.mark.parametrize(
    "arm_cfg",
    [
        ("engram4_x0_l2", True, "slow_rail"),
        ("dual6_x0_l2", False, "slow_rail"),
        ("dual6_x0_l2", True, "update_cautious_1p5x"),
    ],
)
def test_wave140_dual6_hashes_carry_kv_parity_and_train_step(arm_cfg: tuple[str, bool, str]) -> None:
    """Verify `dual6` hash continuity + distinct raw/canon hashes, `2×32` vs `1×64` `carry_kv` parity, & 1 train step."""
    sp_mode, en_canon, wd_mode = arm_cfg
    cfg = _tiny_w140_cfg(num_layers=4)
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    anvil = Wave130Anvil2Spec(muon_variant="anvil2")
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    spec = Wave140Spec(sparse_mode=sp_mode, norm_invar_fusion=True, enable_canon=en_canon, anvil_wd_mode=wd_mode)

    params = init_wave140_jax_params(cfg, spec, seed=140)
    sp_tbl = init_wave140_sparse_table(cfg, spec)
    assert len(sp_tbl) == (6 if sp_mode == "dual6_x0_l2" else 4)
    if not HAS_JAX:
        return

    rng = np.random.default_rng(140)
    # Give Canon non-zero weights during carry parity check so carry buffers are genuinely exercised!
    if en_canon:
        params["canon_e"] = jnp.asarray(rng.normal(0.0, 0.15, size=params["canon_e"].shape).astype(np.float32))
        for idx_l in range(4):
            params["blocks"][str(idx_l)]["canon_a"] = jnp.asarray(rng.normal(0.0, 0.15, size=params["blocks"][str(idx_l)]["canon_a"].shape).astype(np.float32))
            params["blocks"][str(idx_l)]["canon_c"] = jnp.asarray(rng.normal(0.0, 0.15, size=params["blocks"][str(idx_l)]["canon_c"].shape).astype(np.float32))

    sp_tbl = tuple(jnp.asarray(rng.normal(0.0, 0.2, size=t.shape).astype(np.float32)) for t in sp_tbl)
    xb = jnp.asarray(rng.integers(0, 126, size=(2, 64), dtype=np.int32))
    yb = jnp.asarray(rng.integers(0, 126, size=(2, 64), dtype=np.int32))
    doc_ids = jnp.cumsum((xb == 127).astype(jnp.int32), axis=1)
    case_lut_np = np.arange(128, dtype=np.int32)
    case_lut_np[10:20] = case_lut_np[0:10]
    x_can = jnp.asarray(case_lut_np)[xb]

    hs_full = compute_wave140_order_sign_hashes_jax(xb, x_can, doc_ids, 256, sp_mode)
    hs_c2 = compute_wave140_order_sign_hashes_jax(
        xb[:, 32:], x_can[:, 32:], doc_ids[:, 32:], 256, sp_mode, (xb[:, 29:32], x_can[:, 29:32], doc_ids[:, 29:32])
    )
    for i in range(len(hs_full)):
        assert float(jnp.max(jnp.abs(hs_full[i][:, 32:].astype(jnp.float32) - hs_c2[i].astype(jnp.float32)))) == 0.0
    if sp_mode == "dual6_x0_l2":
        # Distinct primes ensure bi_raw != bi_canon and skip_raw != skip_canon even on identical tokens!
        assert not bool(jnp.all(hs_full[0][:, 1:] == hs_full[2][:, 1:]))
        assert not bool(jnp.all(hs_full[8][:, 2:] == hs_full[10][:, 2:]))

    wh_np = build_gf2_walsh128_codebook_np(128)
    _, carry_fn, init_carry = make_wave140_tpu_eval_fns(cfg, calib, spec, (case_lut_np, wh_np))
    hw = prepare_wave140_step_weights(params, None, cfg, calib, eval_mode=True)
    nll_1, _, _, _, _ = carry_fn(hw, sp_tbl, None, xb, yb, init_carry(2), jnp.array(0, dtype=jnp.int32))
    c_a = init_carry(2)
    nll_a, _, _, _, c_a = carry_fn(hw, sp_tbl, None, xb[:, :32], yb[:, :32], c_a, jnp.array(0, dtype=jnp.int32))
    nll_b, _, _, _, _ = carry_fn(hw, sp_tbl, None, xb[:, 32:], yb[:, 32:], c_a, jnp.array(32, dtype=jnp.int32))
    assert abs((float(nll_a) + float(nll_b)) - float(nll_1)) / 128.0 < 1.5e-3

    opt_state, opt_meta = build_wave140_jax_train_state(params, cfg, lr_spec, anvil, calib, spec, muon_wd=0.01)
    step_fn = make_wave140_jax_train_step(cfg, calib, spec, opt_meta, step_flags=(True, True))
    sc = (jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.25, 1.0], dtype=jnp.float32), jax.random.PRNGKey(140))
    params, sp_tbl, opt_state, out = step_fn(
        params, sp_tbl, opt_state, (xb[None, ...], yb[None, ...]), sc, (jnp.asarray(case_lut_np), jnp.asarray(wh_np, dtype=jnp.float32))
    )
    assert np.isfinite(float(out[0]))
    assert int(opt_state["step"]) == 1
