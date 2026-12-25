"""Unit tests for Wave 142 (`ANVIL2 2.5x`, Dense `AdamW` Cautious WD, `n=2` `mHC`, & Iso-FLOP `GLU-QuadKerr`)."""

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
from qdlblocks_jax.wave103_pallas_quantum_gpt import _flatten_params  # noqa: E402
from qdlblocks_jax.wave109_pallas_model import Wave109JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave128_speedrun_model import Wave128JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave129_lr_and_sign_sparse import WAVE129_STAGE1_ARMS  # noqa: E402
from qdlblocks_jax.wave130_anvil2_and_calibration import Wave130Anvil2Spec, Wave130CalibSpec  # noqa: E402
from qdlblocks_jax.wave137_moe8_and_engram import build_gf2_walsh128_codebook_np  # noqa: E402
from qdlblocks_jax.wave140_canon_and_dual_engram import init_wave140_sparse_table  # noqa: E402
from qdlblocks_jax.wave142_cwd25_mhc_and_glu import (  # noqa: E402
    WAVE142_ADAMW_TABLE_WD,
    WAVE142_ANVIL_WD_MULT_2P5X,
    WAVE142_GLU_MLP_REAL_DIM,
    WAVE142_UNGATED_MLP_REAL_DIM,
    Wave142Spec,
    apply_wave142_adamw_cautious_wd_leaf_jax,
    build_wave142_jax_train_state,
    compute_wave142_param_rms_breakdown,
    init_wave142_jax_params,
    is_wave142_adamw_cautious_wd_leaf,
    make_wave142_jax_train_step,
    partition_wave142_jax_params,
    prepare_wave142_step_weights,
)
from qdlblocks_jax.wave142_eval_and_autopsy import make_wave142_tpu_eval_fns  # noqa: E402
from scripts.run_wave128_speedrun import _build_w128_cfg  # noqa: E402
from scripts.run_wave142_cwd25_mhc_glu_suite import (  # noqa: E402
    WAVE142_TARGET_STRAT_HT_EF,
    _make_w142_ns,
    resolve_wave142_arm_configs,
    select_wave142_q2_arm,
    select_wave142_q3_arm,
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


def _tiny_w142_cfg(num_layers: int = 4, mlp_real_dim: int = 96) -> Wave128JaxModelConfig:
    plan, lr_s, _, _, sp, _ = resolve_wave142_arm_configs("Q1")
    ns = _make_w142_ns(plan, sp, lr_s, argparse.Namespace(log_every=200, smoke_steps=0, out_dir=Path("/tmp")))
    ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim, ns.num_ve_banks = (
        int(num_layers), 36, 2, 64, 4, int(mlp_real_dim), 2,
    )
    ns.sparse_rows, ns.sampled_neg_k, ns.block_q, ns.block_k, ns.mlp_qt_mode = 256, 32, 32, 32, "bf16"
    w128 = _build_w128_cfg(ns, (False, 2, 64, 16, "3:1"), 0.25)
    b109 = w128.base.base.base.base.base.base.base.base
    rc_s = replace(b109.readout_cfg, vocab_size=128, vocab_pad=128, d_model_ri=72, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
    ac_s = replace(b109.attn_cfg, use_pallas=False)
    return _replace_inner_w109(w128, replace(b109, readout_cfg=rc_s, attn_cfg=ac_s, ve_num_phases=16, bfloat16_weights=False, bos_token_id=127))


def test_wave142_gate_g4_static_purity() -> None:
    """Confirm Wave 142 modules contain zero forbidden Gate-G4 ops (`exp`/`softmax`/`relu`/`sqrt`)."""
    root = Path(__file__).resolve().parents[1]
    for rel in ("src/qdlblocks_jax/wave142_cwd25_mhc_and_glu.py", "src/qdlblocks_jax/wave142_eval_and_autopsy.py"):
        src = (root / rel).read_text(encoding="utf-8")
        for tok in ("jnp.exp(", "jax.nn.softmax", "jax.nn.relu", "jnp.sqrt(", "jax.lax.sqrt("):
            assert tok not in src, f"Forbidden op {tok} found in {rel}"


def test_wave142_glu_quadkerr_exact_isoflop_isoparam_and_routing() -> None:
    """Verify `1024r` `GLU-QuadKerr` has exact `0` FLOP & MLP-matrix param diff vs `1536r` `QuadKerr` & routes `w_gate_real` -> `real_muon`."""
    p_q1, _, _, _, _, f_q1 = resolve_wave142_arm_configs("Q1")
    p_q3, _, _, _, _, f_q3 = resolve_wave142_arm_configs("Q3_CWD25")
    assert p_q1.mlp_real_dim == WAVE142_UNGATED_MLP_REAL_DIM == 1536
    assert p_q3.mlp_real_dim == WAVE142_GLU_MLP_REAL_DIM == 1024
    assert float(f_q1["mlp_fb_flops_per_tok"]) == float(f_q3["mlp_fb_flops_per_tok"]) == 113_246_208.0
    assert float(f_q3["glu_gate_fb_flops_per_tok"]) == 37_748_736.0
    for aid in ("Q1", "Q2_CWD25", "Q2_BASE", "Q3_BASE", "Q3_CWD25", "Q3_MHC", "Q3_CWD25_MHC"):
        pl, _, _, _, _, fi = resolve_wave142_arm_configs(aid)
        ef_s = float(fi["exact_strat_ht_flops_per_tok"]) * float(pl.target_tokens) / 1.0e18
        assert abs(ef_s - WAVE142_TARGET_STRAT_HT_EF) <= 0.002, f"{aid} StratHT EF={ef_s:.4f}"

    # Tiny model exact MLP matrix param parity: 2*72*96 == 3*72*64 == 13,824 params/layer
    c_u = _tiny_w142_cfg(num_layers=4, mlp_real_dim=96)
    c_g = _tiny_w142_cfg(num_layers=4, mlp_real_dim=64)
    pu = init_wave142_jax_params(c_u, Wave142Spec(mlp_mode="quadkerr"), seed=142)
    pg = init_wave142_jax_params(c_g, Wave142Spec(mlp_mode="glu_quadkerr"), seed=142)
    mat_u = sum(pu["blocks"][str(i)]["mlp"][k].size for i in range(4) for k in ("stiefel_up_real", "w_down_real"))
    mat_g = sum(pg["blocks"][str(i)]["mlp"][k].size for i in range(4) for k in ("stiefel_up_real", "w_gate_real", "w_down_real"))
    assert mat_u == mat_g == 4 * 3 * 72 * 64

    bkts = partition_wave142_jax_params(pg, c_g)
    assert bkts["blocks.0.mlp.w_gate_real"] == "real_muon"
    assert bkts["blocks.0.mlp.w_down_real"] == "real_muon"
    assert bkts["blocks.0.mlp.stiefel_up_real"] == "real_unitary"
    assert bkts["blocks.0.canon_d"] == "sparse_gate_proj"
    rms = compute_wave142_param_rms_breakdown(pg, bkts)
    assert all(k in rms and rms[k] >= 0.0 for k in ("trunk_anvil2_free_rms", "w_vocab_rms", "w_embed_rms", "ve_8x_rms", "stiefel_up_rms"))


def test_wave142_adamw_cautious_wd_leaf_and_mask() -> None:
    """Verify exact `(u_adam * p) > 0` mask and strict leaf scoping (`w_vocab`, `w_embed`, `VE` ONLY)."""
    cfg = _tiny_w142_cfg(num_layers=4, mlp_real_dim=64)
    sp = Wave142Spec(enable_mhc_n2=True, mlp_mode="glu_quadkerr", anvil_wd_mult=WAVE142_ANVIL_WD_MULT_2P5X, adamw_table_wd=WAVE142_ADAMW_TABLE_WD)
    params = init_wave142_jax_params(cfg, sp, seed=142)
    flat = _flatten_params(params)
    wd_leaves = sorted(k for k in flat if is_wave142_adamw_cautious_wd_leaf(k))
    assert "readout.w_vocab" in wd_leaves
    assert "read_in.fat_readin.phase_table.phase_fp32" in wd_leaves
    assert all(f"ve_banks.{i}.phase_table.phase_fp32" in wd_leaves for i in range(2))
    assert len(wd_leaves) == 1 + 1 + 2
    for forbidden in ("psi0_highway.theta_x0", "blocks.0.canon_a", "blocks.0.g1_gate.w1", "blocks.0.mhc_attn.w_res", "blocks.0.mlp.kerr_thresh", "readout.lo_bias"):
        assert not is_wave142_adamw_cautious_wd_leaf(forbidden)

    if HAS_JAX:
        p = jnp.asarray([2.0, 2.0, -2.0, -2.0], dtype=jnp.float32)
        g = jnp.asarray([0.5, -0.5, -0.5, 0.5], dtype=jnp.float32)
        z = jnp.zeros_like(p)
        p_wd, _, _ = apply_wave142_adamw_cautious_wd_leaf_jax(p, g, (z, z), jnp.array(1.0), jnp.array(0.1), 0.2)
        p_no, _, _ = apply_wave142_adamw_cautious_wd_leaf_jax(p, g, (z, z), jnp.array(1.0), jnp.array(0.1), 0.0)
        diff = np.asarray(p_wd - p_no, dtype=np.float64)
        assert abs(diff[0] - (-0.04)) < 1e-6
        assert abs(diff[1]) < 1e-7
        assert abs(diff[2] - (+0.04)) < 1e-6
        assert abs(diff[3]) < 1e-7


def test_wave142_auto_inheritance_logic() -> None:
    """Verify all 4 `{Q1 win/loss} x {Q2 win/loss}` auto-inheritance paths for `Q2` and `Q3`."""
    r_q1_win = {"official_10m_baseline": {"ce": 3.3560}, "official_10m_carry_kv": {"ce": 3.3180}}
    r_q1_tie = {"official_10m_baseline": {"ce": 3.3645}, "official_10m_carry_kv": {"ce": 3.3270}}
    r_q2_win_q1 = {"official_10m_baseline": {"ce": 3.3530}, "official_10m_carry_kv": {"ce": 3.3150}}
    r_q2_lose_q1 = {"official_10m_baseline": {"ce": 3.3570}, "official_10m_carry_kv": {"ce": 3.3190}}
    r_q2_win_p3 = {"official_10m_baseline": {"ce": 3.3620}, "official_10m_carry_kv": {"ce": 3.3240}}

    q2_a, w1_a, _ = select_wave142_q2_arm(r_q1_win)
    assert q2_a == "Q2_CWD25" and w1_a is True
    assert select_wave142_q3_arm(r_q1_win, r_q2_win_q1, True)[0] == "Q3_CWD25_MHC"
    assert select_wave142_q3_arm(r_q1_win, r_q2_lose_q1, True)[0] == "Q3_CWD25"

    q2_b, w1_b, _ = select_wave142_q2_arm(r_q1_tie)
    assert q2_b == "Q2_BASE" and w1_b is False
    assert select_wave142_q3_arm(r_q1_tie, r_q2_win_p3, False)[0] == "Q3_MHC"
    assert select_wave142_q3_arm(r_q1_tie, r_q1_tie, False)[0] == "Q3_BASE"


@pytest.mark.parametrize(
    "arm_cfg",
    [
        (False, "quadkerr", 96),
        (True, "quadkerr", 96),
        (False, "glu_quadkerr", 64),
        (True, "glu_quadkerr", 64),
    ],
)
def test_wave142_carry_kv_parity_and_donated_train_step(arm_cfg: tuple[bool, str, int]) -> None:
    """Verify `< 2e-5` FP32 `2x32` vs `1x64` `carry_kv` parity & 1 finite donated-buffer train step across `Q1/Q2/Q3`."""
    en_mhc, mlp_m, mlp_d = arm_cfg
    cfg = _tiny_w142_cfg(num_layers=4, mlp_real_dim=mlp_d)
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    anvil = Wave130Anvil2Spec(muon_variant="anvil2")
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    spec = Wave142Spec(enable_mhc_n2=en_mhc, mlp_mode=mlp_m, g1_rank=16, anvil_wd_mult=2.5, adamw_table_wd=0.02)

    params = init_wave142_jax_params(cfg, spec, seed=142)
    sp_tbl = init_wave140_sparse_table(cfg, spec.to_w141_spec().to_w140_spec())
    if not HAS_JAX:
        return

    rng = np.random.default_rng(142)
    params["canon_e"] = jnp.asarray(rng.normal(0.0, 0.12, size=params["canon_e"].shape).astype(np.float32))
    params["canon_e0"] = jnp.asarray(rng.normal(0.0, 0.12, size=params["canon_e0"].shape).astype(np.float32))
    for idx_l in range(4):
        blk = params["blocks"][str(idx_l)]
        for ck in ("canon_a", "canon_bq", "canon_bk", "canon_bv", "canon_c", "canon_d"):
            blk[ck] = jnp.asarray(rng.normal(0.0, 0.12, size=blk[ck].shape).astype(np.float32))
        blk["g1_gate"]["w2"] = jnp.asarray(rng.normal(0.0, 0.1, size=blk["g1_gate"]["w2"].shape).astype(np.float32))
        if en_mhc:
            for mk in ("mhc_attn", "mhc_mlp"):
                blk[mk]["w_res"] = jnp.asarray(rng.normal(0.0, 0.1, size=blk[mk]["w_res"].shape).astype(np.float32))

    sp_tbl = tuple(jnp.asarray(rng.normal(0.0, 0.2, size=t.shape).astype(np.float32)) for t in sp_tbl)
    xb = jnp.asarray(rng.integers(0, 126, size=(2, 64), dtype=np.int32))
    yb = jnp.asarray(rng.integers(0, 126, size=(2, 64), dtype=np.int32))
    wh_np = build_gf2_walsh128_codebook_np(128)
    _, carry_fn, init_carry = make_wave142_tpu_eval_fns(cfg, calib, spec, (None, wh_np))
    hw = prepare_wave142_step_weights(params, None, cfg, calib, eval_mode=True)
    nll_1, _, _, _, _ = carry_fn(hw, sp_tbl, None, xb, yb, init_carry(2), jnp.array(0, dtype=jnp.int32))
    c_a = init_carry(2)
    nll_a, _, _, _, c_a = carry_fn(hw, sp_tbl, None, xb[:, :32], yb[:, :32], c_a, jnp.array(0, dtype=jnp.int32))
    nll_b, _, _, _, _ = carry_fn(hw, sp_tbl, None, xb[:, 32:], yb[:, 32:], c_a, jnp.array(32, dtype=jnp.int32))
    assert abs((float(nll_a) + float(nll_b)) - float(nll_1)) / 128.0 < 2.0e-5

    opt_state, opt_meta = build_wave142_jax_train_state(params, cfg, lr_spec, anvil, calib, spec, muon_wd=0.01)
    step_fn = make_wave142_jax_train_step(cfg, calib, spec, opt_meta, step_flags=(True, True))
    sc = (jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.25, 1.0], dtype=jnp.float32), jax.random.PRNGKey(142))
    params, sp_tbl, opt_state, out = step_fn(params, sp_tbl, opt_state, (xb[None, ...], yb[None, ...]), sc, (None, jnp.asarray(wh_np, dtype=jnp.float32)))
    assert np.isfinite(float(out[0]))
    assert int(opt_state["skipped_steps"]) == 0
    assert int(out[5].shape[0]) == 16
