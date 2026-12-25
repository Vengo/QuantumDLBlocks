"""Unit tests for Wave 144 (`G1-MLP r=16`, `Engram-L7`, `12L × 640`, & `Auto-S3` branching)."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
from typing import Any

import numpy as np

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
from qdlblocks_jax.wave143_kraus2_and_minlr0 import resolve_wave143_adamw_leaf_wd  # noqa: E402
from qdlblocks_jax.wave144_eval_and_autopsy import make_wave144_tpu_eval_fns  # noqa: E402
from qdlblocks_jax.wave144_g1mlp_engraml7_12l640 import (  # noqa: E402
    WAVE144_ENGRAM4_DIMS_640,
    WAVE144_ENGRAM4_DIMS_768,
    Wave144Spec,
    build_wave144_jax_train_state,
    forward_trunk_w144_jax,
    init_wave144_jax_params,
    init_wave144_sparse_table,
    make_wave144_jax_train_step,
    partition_wave144_jax_params,
    prepare_wave144_step_weights,
    resolve_wave144_engram4_dims,
    wave144_forward_blended_loss_from_sp_sum,
)
from scripts.run_wave128_speedrun import _build_w128_cfg  # noqa: E402
from scripts.run_wave144_arch_suite import (  # noqa: E402
    WAVE144_Q1_BASE_CE,
    WAVE144_Q1_CARRY_CE,
    WAVE144_TARGET_STRAT_HT_EF,
    _make_w144_ns,
    resolve_wave144_arm_configs,
    select_wave144_s3_arm,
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


def _tiny_w144_cfg(num_layers: int = 4, d_c: int = 36, num_ve: int = 2) -> Wave128JaxModelConfig:
    plan, lr_s, _, _, _, _ = resolve_wave144_arm_configs("S1")
    ns = _make_w144_ns(plan, lr_s, argparse.Namespace(log_every=200, smoke_steps=0, out_dir=Path("/tmp")))
    ns.num_layers = int(num_layers)
    ns.d_c = int(d_c)
    ns.n_heads = 2
    ns.attn_real_dim = 64
    ns.attn_complex_heads = 4
    ns.mlp_real_dim = 96
    ns.num_ve_banks = int(num_ve)
    ns.sparse_rows = 256
    ns.sampled_neg_k = 32
    ns.block_q = 32
    ns.block_k = 32
    ns.mlp_qt_mode = "bf16"
    w128 = _build_w128_cfg(ns, (False, 2, 64, 16, "3:1"), 0.25)
    b109 = w128.base.base.base.base.base.base.base.base
    rc_s = replace(b109.readout_cfg, vocab_size=128, vocab_pad=128, d_model_ri=2 * int(d_c), head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
    ac_s = replace(b109.attn_cfg, use_pallas=False)
    return _replace_inner_w109(w128, replace(b109, readout_cfg=rc_s, attn_cfg=ac_s, ve_num_phases=16, bfloat16_weights=False, bos_token_id=127))


def test_wave144_gate_g4_static_purity() -> None:
    """Confirm Wave 144 modules contain zero forbidden Gate-G4 ops (`exp`/`softmax`/`relu`/`sqrt`/`complex64`)."""
    root = Path(__file__).resolve().parents[1]
    for rel in ("src/qdlblocks_jax/wave144_g1mlp_engraml7_12l640.py", "src/qdlblocks_jax/wave144_eval_and_autopsy.py"):
        src = (root / rel).read_text(encoding="utf-8")
        for tok in ("jnp.exp(", "jax.nn.softmax", "jax.nn.relu", "jnp.sqrt(", "jax.lax.sqrt(", "complex64"):
            assert tok not in src, f"Forbidden token {tok} found in {rel}"


def test_wave144_engram4_dims_128_lane_alignment() -> None:
    """Verify exact 128-lane TPU alignment and iso-HBM budgets at both `768d` (`20.43 GB`) and `640d` (`20.48 GB`)."""
    d768 = resolve_wave144_engram4_dims(768)
    d640 = resolve_wave144_engram4_dims(640)
    assert d768 == WAVE144_ENGRAM4_DIMS_768
    assert d640 == WAVE144_ENGRAM4_DIMS_640
    assert sum(d768) == 768 and all(w % 128 == 0 for w in d768)
    assert sum(d640) == 640 and all(w % 128 == 0 for w in d640)
    gb_768 = 13_300_000 * sum(d768) * 2 / 1.0e9
    gb_640 = 16_000_000 * sum(d640) * 2 / 1.0e9
    assert abs(gb_768 - 20.4288) < 1.0e-3
    assert abs(gb_640 - 20.4800) < 1.0e-3


def test_wave144_step0_identity_and_step1_l7_nonzero_grad() -> None:
    """Verify Step-0 identity (`S1`, `S2`, `S3_A` == `Q1`) AND non-zero Step-1 gradient into `4-gram` via `W_e7`."""
    if not HAS_JAX:
        return
    cfg = _tiny_w144_cfg(num_layers=4, d_c=36, num_ve=2)
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    sp_q1 = Wave144Spec(enable_g1_mlp=False, enable_engram_l7=False)
    sp_s1 = Wave144Spec(enable_g1_mlp=True, g1_mlp_rank=8, enable_engram_l7=False)
    sp_s2 = Wave144Spec(enable_g1_mlp=False, enable_engram_l7=True)
    sp_s3a = Wave144Spec(enable_g1_mlp=True, g1_mlp_rank=8, enable_engram_l7=True)

    p_q1 = init_wave144_jax_params(cfg, sp_q1, seed=144)
    p_s1 = init_wave144_jax_params(cfg, sp_s1, seed=144)
    p_s2 = init_wave144_jax_params(cfg, sp_s2, seed=144)
    p_s3a = init_wave144_jax_params(cfg, sp_s3a, seed=144)

    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.integers(0, 120, size=(2, 16), dtype=np.int32))
    y = jnp.asarray(rng.integers(0, 120, size=(2, 16), dtype=np.int32))
    sp_zero = jnp.zeros((2, 16, 72), dtype=jnp.float32)

    hw_q1 = prepare_wave144_step_weights(p_q1, None, cfg, calib, eval_mode=True)
    _, xc_q1, _, _, _ = forward_trunk_w144_jax(hw_q1, sp_zero, x, cfg, sp_q1, True)
    for sp_v, pv in ((sp_s1, p_s1), (sp_s2, p_s2), (sp_s3a, p_s3a)):
        hw_v = prepare_wave144_step_weights(pv, None, cfg, calib, eval_mode=True)
        _, xc_v, _, _, _ = forward_trunk_w144_jax(hw_v, sp_zero, x, cfg, sp_v, True)
        assert float(jnp.max(jnp.abs(xc_v - xc_q1))) < 1.0e-5

    # Step-1 gradient into 4-gram slice [36:54] through W_e7 MUST be non-zero even when sp_sum == 0!
    wh_b = jnp.asarray(build_gf2_walsh128_codebook_np(128), dtype=jnp.float32)
    hw_s2 = prepare_wave144_step_weights(p_s2, None, cfg, calib, eval_mode=False)

    def _loss_sp(sp_in: Any) -> Any:
        loss_v, _ = wave144_forward_blended_loss_from_sp_sum(
            hw_s2, sp_in, (x, y), wh_b, cfg, (calib, sp_s2), (False, False, False), (None, jax.random.PRNGKey(1))
        )
        return loss_v

    g_sp = jax.grad(_loss_sp)(sp_zero)
    g_4g_norm = float(jnp.linalg.norm(g_sp[..., 36:54]))
    assert g_4g_norm > 1.0e-5, f"4-gram slice received zero Step-1 gradient through W_e7 (norm={g_4g_norm})"


def test_wave144_adamw_cwd_leaf_scoping_and_12l640_routing() -> None:
    """Verify `g1_mlp`/`engram_l7` route to `sparse_gate_proj` (`0` WD) & `12×VE` / `w_vocab` get `0.02` CWD."""
    cfg12 = _tiny_w144_cfg(num_layers=12, d_c=32, num_ve=12)
    spec = Wave144Spec(enable_g1_mlp=True, g1_mlp_rank=8, enable_engram_l7=True, vocab_wd=0.02, phase_wd=0.02)
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    params = init_wave144_jax_params(cfg12, spec, seed=144)
    _, opt_meta = build_wave144_jax_train_state(params, cfg12, WAVE129_STAGE1_ARMS["L0"], Wave130Anvil2Spec(), calib, spec)
    bkts = partition_wave144_jax_params(params, cfg12)

    assert len(params["blocks"]) == 12
    assert len(params["ve_banks"]) == 12
    for key in ("canon_e7", "engram_l7_proj", "engram_l7_gate.weight", "engram_l7_gate.bias", "engram_l7_gate.in_lambda", "blocks.0.g1_mlp.w1", "blocks.11.g1_mlp.w2"):
        assert bkts[key] == "sparse_gate_proj"
        assert resolve_wave143_adamw_leaf_wd(key, opt_meta) == 0.0
    assert resolve_wave143_adamw_leaf_wd("readout.w_vocab", opt_meta) == 0.02
    assert resolve_wave143_adamw_leaf_wd("read_in.fat_readin.phase_table.phase_fp32", opt_meta) == 0.02
    for ve_i in range(12):
        ve_k = f"ve_banks.{ve_i}.phase_table.phase_fp32"
        assert resolve_wave143_adamw_leaf_wd(ve_k, opt_meta) == 0.02
    assert resolve_wave143_adamw_leaf_wd("psi0_highway.theta_x0", opt_meta) == 0.0


def test_wave144_carry_kv_parity_all_four_configs() -> None:
    """Verify `< 2e-5` `2×16 == 1×32` `carry_kv` parity across `S1`, `S2`, `S3_A`, and `12L` `S3_B`."""
    if not HAS_JAX:
        return
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    wh_np = build_gf2_walsh128_codebook_np(128)
    rng = np.random.default_rng(1449)
    x_full = rng.integers(0, 120, size=(2, 32), dtype=np.int32)
    x_full[0, 10] = 127
    x_full[1, 18] = 127
    y_full = rng.integers(0, 120, size=(2, 32), dtype=np.int32)

    cases = [
        ("S1", _tiny_w144_cfg(4, 36, 2), Wave144Spec(enable_g1_mlp=True, g1_mlp_rank=8, enable_engram_l7=False)),
        ("S2", _tiny_w144_cfg(4, 36, 2), Wave144Spec(enable_g1_mlp=False, enable_engram_l7=True)),
        ("S3_A", _tiny_w144_cfg(4, 36, 2), Wave144Spec(enable_g1_mlp=True, g1_mlp_rank=8, enable_engram_l7=True)),
        ("S3_B_12L", _tiny_w144_cfg(12, 32, 12), Wave144Spec(enable_g1_mlp=True, g1_mlp_rank=8, enable_engram_l7=True)),
    ]
    for label, cfg, sp in cases:
        params = init_wave144_jax_params(cfg, sp, seed=144)
        # Perturb all Canon weights & G1-MLP w2 & sparse tables to non-zero so carry buffers are strictly exercised!
        params["canon_e0"] = jnp.asarray(rng.normal(0.0, 0.08, size=params["canon_e0"].shape).astype(np.float32))
        params["canon_e"] = jnp.asarray(rng.normal(0.0, 0.08, size=params["canon_e"].shape).astype(np.float32))
        if "canon_e7" in params:
            params["canon_e7"] = jnp.asarray(rng.normal(0.0, 0.08, size=params["canon_e7"].shape).astype(np.float32))
        blocks = dict(params["blocks"])
        for kb, blk in blocks.items():
            b2 = dict(blk)
            for ck in ("canon_a", "canon_c", "canon_bq", "canon_bk", "canon_bv", "canon_d"):
                b2[ck] = jnp.asarray(rng.normal(0.0, 0.06, size=b2[ck].shape).astype(np.float32))
            if "g1_mlp" in b2:
                gm = dict(b2["g1_mlp"])
                gm["w2"] = jnp.asarray(rng.normal(0.0, 0.10, size=gm["w2"].shape).astype(np.float32))
                b2["g1_mlp"] = gm
            blocks[kb] = b2
        params["blocks"] = blocks

        sp_tbl = tuple(jnp.asarray(rng.normal(0.0, 0.05, size=t.shape).astype(np.float32)) for t in init_wave144_sparse_table(cfg))
        hw = prepare_wave144_step_weights(params, None, cfg, calib, eval_mode=True)
        _, carry_fn, init_c = make_wave144_tpu_eval_fns(cfg, calib, sp, (None, wh_np))

        nll_1, hits_1, _, _, _ = carry_fn(hw, sp_tbl, None, jnp.asarray(x_full), jnp.asarray(y_full), init_c(2), jnp.int32(0))
        c0 = init_c(2)
        nll_a, hits_a, _, _, c1 = carry_fn(hw, sp_tbl, None, jnp.asarray(x_full[:, :16]), jnp.asarray(y_full[:, :16]), c0, jnp.int32(0))
        nll_b, hits_b, _, _, _ = carry_fn(hw, sp_tbl, None, jnp.asarray(x_full[:, 16:]), jnp.asarray(y_full[:, 16:]), c1, jnp.int32(16))

        diff = abs(float(nll_1) - float(nll_a + nll_b)) / float(y_full.size)
        assert diff < 2.0e-5, f"{label} carry_kv parity diff={diff:.2e}"
        assert int(hits_1) == int(hits_a + hits_b), f"{label} carry_kv top1 hits mismatch"


def test_wave144_train_step_s3a_and_12l_finite() -> None:
    """Verify 1 donated Wave 144 train step on `S3_A` & `12L` produces finite loss, `skip=0`, & non-zero `4g` updates."""
    if not HAS_JAX:
        return
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    wh_dev = jnp.asarray(build_gf2_walsh128_codebook_np(128), dtype=jnp.float32)
    rng = np.random.default_rng(44)
    xm = jnp.asarray(rng.integers(0, 120, size=(2, 2, 16), dtype=np.int32))
    ym = jnp.asarray(rng.integers(0, 120, size=(2, 2, 16), dtype=np.int32))
    sched = (jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.25, 1.0], dtype=jnp.float32), jax.random.PRNGKey(144))

    for cfg, sp in (
        (_tiny_w144_cfg(4, 36, 2), Wave144Spec(enable_g1_mlp=True, g1_mlp_rank=8, enable_engram_l7=True)),
        (_tiny_w144_cfg(12, 32, 12), Wave144Spec(enable_g1_mlp=False, enable_engram_l7=False)),
    ):
        params = init_wave144_jax_params(cfg, sp, seed=144)
        sp_tbl = init_wave144_sparse_table(cfg)
        opt_st, opt_meta = build_wave144_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS["L0"], Wave130Anvil2Spec(), calib, sp)
        step_fn = make_wave144_jax_train_step(cfg, calib, sp, opt_meta, step_flags=(True, True))
        _, sp_out, st_out, (loss_v, nz_v, _, _, _, diag16) = step_fn(params, sp_tbl, opt_st, (xm, ym), sched, (None, wh_dev))
        assert np.isfinite(float(loss_v)) and float(loss_v) > 0.0
        assert int(st_out["skipped_steps"]) == 0
        assert float(nz_v) > 0.0
        assert tuple(diag16.shape) == (16,)
        assert float(jnp.max(jnp.abs(sp_out[2]))) > 0.0, "4-gram sparse table did not update on Step 1"


def test_wave144_flop_budgets_exact_iso_ef() -> None:
    """Confirm all 6 Wave 144 arm configs land strictly inside `0.2250 +/- 0.002` exact Strat-HT EF."""
    for aid in ("S1", "S2", "S3_A_STACK", "S3_B_12L640_Q1", "S3_B_12L640_S1", "S3_B_12L640_S2"):
        plan, _, _, _, _, f_info = resolve_wave144_arm_configs(aid)
        ef_s = float(plan.target_tokens) * float(f_info["exact_strat_ht_flops_per_tok"]) / 1.0e18
        assert abs(ef_s - WAVE144_TARGET_STRAT_HT_EF) <= 0.002, f"{aid} Strat-HT EF={ef_s:.4f}"


def test_wave144_s3_selector_logic() -> None:
    """Verify all 5 decision branches of `select_wave144_s3_arm` including the `> 1.5m` regression guard."""
    def _mk(base_ce: float, carry_ce: float) -> dict[str, Any]:
        return {"official_10m_baseline": {"ce": base_ce}, "official_10m_carry_kv": {"ce": carry_ce}}

    win_s1 = _mk(WAVE144_Q1_BASE_CE - 0.0030, WAVE144_Q1_CARRY_CE - 0.0025)
    win_s2 = _mk(WAVE144_Q1_BASE_CE - 0.0025, WAVE144_Q1_CARRY_CE - 0.0030)
    tie_arm = _mk(WAVE144_Q1_BASE_CE - 0.0010, WAVE144_Q1_CARRY_CE - 0.0010)
    reg_arm = _mk(WAVE144_Q1_BASE_CE - 0.0030, WAVE144_Q1_CARRY_CE + 0.0020)  # regresses carry by +2.0m > 1.5m

    assert select_wave144_s3_arm(win_s1, win_s2)[0] == "S3_A_STACK"
    assert select_wave144_s3_arm(win_s1, tie_arm)[0] == "S3_B_12L640_S1"
    assert select_wave144_s3_arm(tie_arm, win_s2)[0] == "S3_B_12L640_S2"
    assert select_wave144_s3_arm(tie_arm, tie_arm)[0] == "S3_B_12L640_Q1"
    assert select_wave144_s3_arm(reg_arm, tie_arm)[0] == "S3_B_12L640_Q1"
