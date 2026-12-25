"""Unit tests for Wave 141 `Canon-ABCDE`, `G1` Low-Rank Gated Attention, & `n=2` Exact Birkhoff `mHC`."""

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
from qdlblocks_jax.wave140_canon_and_dual_engram import init_wave140_sparse_table  # noqa: E402
from qdlblocks_jax.wave141_canon_g1_and_mhc import (  # noqa: E402
    Wave141Spec,
    apply_wave141_mhc_update_jax,
    build_wave141_jax_train_state,
    compute_wave141_g1_gate_jax,
    compute_wave141_mhc_read_and_mix_jax,
    init_wave141_jax_params,
    make_wave141_jax_train_step,
    partition_wave141_jax_params,
    prepare_wave141_step_weights,
)
from qdlblocks_jax.wave141_eval_and_autopsy import make_wave141_tpu_eval_fns  # noqa: E402
from scripts.run_wave128_speedrun import _build_w128_cfg  # noqa: E402
from scripts.run_wave141_canon_g1_mhc_suite import (  # noqa: E402
    WAVE141_TARGET_STRAT_HT_EF,
    _make_w141_ns,
    resolve_wave141_arm_configs,
    select_wave141_auto_p3,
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


def _tiny_w141_cfg(num_layers: int = 4) -> Wave128JaxModelConfig:
    plan, lr_s, _, _, sp, _ = resolve_wave141_arm_configs("P1")
    ns = _make_w141_ns(plan, sp, lr_s, argparse.Namespace(log_every=200, smoke_steps=0, out_dir=Path("/tmp")))
    ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim, ns.num_ve_banks = (
        int(num_layers), 36, 2, 64, 4, 96, 2
    )
    ns.sparse_rows, ns.sampled_neg_k, ns.block_q, ns.block_k, ns.mlp_qt_mode = 256, 32, 32, 32, "bf16"
    w128 = _build_w128_cfg(ns, (False, 2, 64, 16, "3:1"), 0.25)
    b109 = w128.base.base.base.base.base.base.base.base
    rc_s = replace(b109.readout_cfg, vocab_size=128, vocab_pad=128, d_model_ri=72, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
    ac_s = replace(b109.attn_cfg, use_pallas=False)
    return _replace_inner_w109(w128, replace(b109, readout_cfg=rc_s, attn_cfg=ac_s, ve_num_phases=16, bfloat16_weights=False, bos_token_id=127))


def test_wave141_dual_ef_budgets_and_auto_p3_selector() -> None:
    """Verify exact `0.2250 +/- 0.002` Strat-HT EF, transparent `all_in_ef`, & Auto-P3 Branch A/B logic."""
    for aid in ("P1", "P2", "P3_A", "P3_B_O3", "P3_B_P1", "P3_B_P2"):
        plan, _, _, _, _, f_info = resolve_wave141_arm_configs(aid)
        ef_s = float(f_info["exact_strat_ht_flops_per_tok"]) * float(plan.target_tokens) / 1.0e18
        ef_a = float(f_info["all_in_flops_per_tok"]) * float(plan.target_tokens) / 1.0e18
        assert abs(ef_s - WAVE141_TARGET_STRAT_HT_EF) <= 0.002, f"{aid} StratHT EF={ef_s:.4f}"
        assert ef_a > ef_s, f"{aid} all_in_ef={ef_a:.4f} must include MTP"

    p1_win = {"official_10m_baseline": {"ce": 3.3695}, "official_10m_carry_kv": {"ce": 3.3405}}
    p2_win = {"official_10m_baseline": {"ce": 3.3690}, "official_10m_carry_kv": {"ce": 3.3400}}
    p1_flat = {"official_10m_baseline": {"ce": 3.3735}, "official_10m_carry_kv": {"ce": 3.3440}}
    p2_flat = {"official_10m_baseline": {"ce": 3.3730}, "official_10m_carry_kv": {"ce": 3.3438}}
    assert select_wave141_auto_p3(p1_win, p2_win)[0] == "P3_A"
    assert select_wave141_auto_p3(p1_win, p2_flat)[0] == "P3_B_P1"
    assert select_wave141_auto_p3(p1_flat, p2_win)[0] == "P3_B_P2"
    assert select_wave141_auto_p3(p1_flat, p2_flat)[0] == "P3_B_O3"


def test_wave141_1x_lr_routing_g1_step0_identity_and_birkhoff_mhc() -> None:
    """Verify `1×` `4.5e-4` routing for ALL `Canon-ABCDE`, `G1`, & `mHC` leaves, `G1 == 1.0` init, & Birkhoff bounds."""
    cfg = _tiny_w141_cfg()
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    anvil = Wave130Anvil2Spec(muon_variant="anvil2")
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    spec = Wave141Spec(canon_mode="abcde", enable_g1_gate=True, g1_rank=16, enable_mhc_n2=True)
    params = init_wave141_jax_params(cfg, spec, seed=141)
    bkts = partition_wave141_jax_params(params, cfg)
    assert bkts["canon_e0"] == "sparse_gate_proj"
    assert bkts["mhc_out_w"] == "sparse_gate_proj"
    for idx_l in range(4):
        for suf in ("canon_a", "canon_bq", "canon_bk", "canon_bv", "canon_c", "canon_d", "g1_gate.w1", "g1_gate.w2", "g1_gate.bias", "mhc_attn.w_pre", "mhc_attn.b_res", "mhc_mlp.w_post"):
            assert bkts[f"blocks.{idx_l}.{suf}"] == "sparse_gate_proj"
    _, opt_meta = build_wave141_jax_train_state(params, cfg, lr_spec, anvil, calib, spec, muon_wd=0.01)
    assert abs(float(opt_meta["sparse_gate_proj"]) - WAVE138_SPARSE_GATE_BASE_ADAM_LR) < 1.0e-9

    if not HAS_JAX:
        a_init = 0.5 + 0.5 * (-3.0 / np.sqrt(1.0 + 9.0))
        assert 0.0 < a_init < 0.05
        return

    hw = prepare_wave141_step_weights(params, None, cfg, calib, eval_mode=True)
    rng = np.random.default_rng(141)
    h_j = jnp.asarray(rng.standard_normal((2, 16, 72)).astype(np.float32))
    g1_0 = compute_wave141_g1_gate_jax(h_j, hw["blocks"]["0"]["g1_gate"])
    assert float(jnp.max(jnp.abs(g1_0 - 1.0))) < 1.0e-6

    x0_j = jnp.asarray(rng.standard_normal((2, 16, 72)).astype(np.float32))
    x1_j = jnp.asarray(rng.standard_normal((2, 16, 72)).astype(np.float32))
    h_in, al, w_pre, w_post = compute_wave141_mhc_read_and_mix_jax((x0_j, x1_j), hw["blocks"]["0"]["mhc_attn"])
    assert float(jnp.max(jnp.abs(jnp.sum(w_pre, axis=-1) - 1.0))) < 1.0e-5
    assert float(jnp.min(al)) > 0.0 and float(jnp.max(al)) < 0.05
    assert float(jnp.max(jnp.abs(w_post - 1.0))) < 1.0e-6
    y_z = jnp.zeros_like(x0_j)
    xn0, xn1 = apply_wave141_mhc_update_jax((x0_j, x1_j), y_z, al, w_post)
    # Doubly stochastic sum conservation: X0_next + X1_next == X0 + X1 identically!
    assert float(jnp.max(jnp.abs((xn0 + xn1) - (x0_j + x1_j)))) < 1.0e-5


@pytest.mark.parametrize(
    "arm_cfg",
    [
        ("abcde", False, False),
        ("ace", True, False),
        ("abcde", True, False),
        ("ace", False, True),
    ],
)
def test_wave141_carry_kv_parity_and_donated_train_step(arm_cfg: tuple[str, bool, bool]) -> None:
    """Verify `2×32` vs `1×64` `carry_kv` parity & 1 finite donated-buffer train step across `P1, P2, P3_A, P3_B`."""
    c_mode, en_g1, en_mhc = arm_cfg
    cfg = _tiny_w141_cfg(num_layers=4)
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    anvil = Wave130Anvil2Spec(muon_variant="anvil2")
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    spec = Wave141Spec(canon_mode=c_mode, enable_g1_gate=en_g1, g1_rank=16, enable_mhc_n2=en_mhc)

    params = init_wave141_jax_params(cfg, spec, seed=141)
    sp_tbl = init_wave140_sparse_table(cfg, spec.to_w140_spec())
    if not HAS_JAX:
        return

    rng = np.random.default_rng(141)
    # Populate non-zero Canon/G1/mHC weights so carry buffers & stream mixing are genuinely exercised!
    params["canon_e"] = jnp.asarray(rng.normal(0.0, 0.12, size=params["canon_e"].shape).astype(np.float32))
    if c_mode == "abcde":
        params["canon_e0"] = jnp.asarray(rng.normal(0.0, 0.12, size=params["canon_e0"].shape).astype(np.float32))
    for idx_l in range(4):
        blk = params["blocks"][str(idx_l)]
        for ck in ("canon_a", "canon_bq", "canon_bk", "canon_bv", "canon_c", "canon_d"):
            if ck in blk:
                blk[ck] = jnp.asarray(rng.normal(0.0, 0.12, size=blk[ck].shape).astype(np.float32))
        if en_g1:
            blk["g1_gate"]["w2"] = jnp.asarray(rng.normal(0.0, 0.1, size=blk["g1_gate"]["w2"].shape).astype(np.float32))
        if en_mhc:
            for mk in ("mhc_attn", "mhc_mlp"):
                blk[mk]["w_res"] = jnp.asarray(rng.normal(0.0, 0.1, size=blk[mk]["w_res"].shape).astype(np.float32))

    sp_tbl = tuple(jnp.asarray(rng.normal(0.0, 0.2, size=t.shape).astype(np.float32)) for t in sp_tbl)
    xb = jnp.asarray(rng.integers(0, 126, size=(2, 64), dtype=np.int32))
    yb = jnp.asarray(rng.integers(0, 126, size=(2, 64), dtype=np.int32))
    wh_np = build_gf2_walsh128_codebook_np(128)
    _, carry_fn, init_carry = make_wave141_tpu_eval_fns(cfg, calib, spec, (None, wh_np))
    hw = prepare_wave141_step_weights(params, None, cfg, calib, eval_mode=True)
    nll_1, _, _, _, _ = carry_fn(hw, sp_tbl, None, xb, yb, init_carry(2), jnp.array(0, dtype=jnp.int32))
    c_a = init_carry(2)
    nll_a, _, _, _, c_a = carry_fn(hw, sp_tbl, None, xb[:, :32], yb[:, :32], c_a, jnp.array(0, dtype=jnp.int32))
    nll_b, _, _, _, _ = carry_fn(hw, sp_tbl, None, xb[:, 32:], yb[:, 32:], c_a, jnp.array(32, dtype=jnp.int32))
    assert abs((float(nll_a) + float(nll_b)) - float(nll_1)) / 128.0 < 1.5e-3

    opt_state, opt_meta = build_wave141_jax_train_state(params, cfg, lr_spec, anvil, calib, spec, muon_wd=0.01)
    step_fn = make_wave141_jax_train_step(cfg, calib, spec, opt_meta, step_flags=(True, True))
    sc = (jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.25, 1.0], dtype=jnp.float32), jax.random.PRNGKey(141))
    params, sp_tbl, opt_state, out = step_fn(params, sp_tbl, opt_state, (xb[None, ...], yb[None, ...]), sc, (None, jnp.asarray(wh_np, dtype=jnp.float32)))
    assert np.isfinite(float(out[0]))
    assert int(opt_state["step"]) == 1
