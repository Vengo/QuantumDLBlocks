"""Unit tests for Wave 139 RMS-invariant fusion, Gate-G4 bilinear content-gate, 3-stage `6×128d` Engram, & `pos 0..255` eval."""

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
from qdlblocks_jax.wave139_engram_fusion_and_3stage import (  # noqa: E402
    WAVE139_ENGRAM6_DIMS_768,
    WAVE139_STAGE2_AFTER_LAYER_6,
    WAVE139_STAGE3_AFTER_LAYER_6,
    Wave139EngramSpec,
    build_wave139_jax_train_state,
    compute_wave139_order_sign_hashes_jax,
    compute_wave139_stage_gate_jax,
    fuse_wave139_engram_residual_jax,
    init_wave139_jax_params,
    init_wave139_sparse_table,
    make_wave139_jax_train_step,
    partition_wave139_jax_params,
    prepare_wave139_step_weights,
    resolve_wave139_engram_dims,
)
from qdlblocks_jax.wave139_eval_and_autopsy import (  # noqa: E402
    WAVE139_EARLY_CHUNK_POS_CUTOFF,
    make_wave139_tpu_eval_fns,
)
from scripts.run_wave128_speedrun import _build_w128_cfg  # noqa: E402
from scripts.run_wave139_engram_suite import (  # noqa: E402
    WAVE139_TARGET_STRAT_HT_EF,
    _make_w139_ns,
    resolve_wave139_arm_configs,
    select_wave139_n3_flags,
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


def _tiny_w139_cfg(num_layers: int = 6) -> Wave128JaxModelConfig:
    plan, lr_s, _, _, eng, _ = resolve_wave139_arm_configs("N1")
    ns = _make_w139_ns(plan, eng, lr_s, argparse.Namespace(log_every=200, smoke_steps=0, out_dir=Path("/tmp")))
    ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim, ns.num_ve_banks = (
        int(num_layers), 36, 2, 64, 4, 96, 2
    )
    ns.sparse_rows, ns.sampled_neg_k, ns.block_q, ns.block_k, ns.mlp_qt_mode = 256, 32, 32, 32, "bf16"
    w128 = _build_w128_cfg(ns, (False, 2, 64, 16, "3:1"), 0.25)
    b109 = w128.base.base.base.base.base.base.base.base
    rc_s = replace(b109.readout_cfg, vocab_size=128, vocab_pad=128, d_model_ri=72, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
    ac_s = replace(b109.attn_cfg, use_pallas=False)
    return _replace_inner_w109(w128, replace(b109, readout_cfg=rc_s, attn_cfg=ac_s, ve_num_phases=16, bfloat16_weights=False, bos_token_id=127))


def test_wave139_ef_budgets_dims_and_auto_n3_inheritance() -> None:
    """Verify `128`-lane alignment, `0.2250 +/- 0.002` Strat-HT EF budgets, & Auto-N3 inheritance logic."""
    assert resolve_wave139_engram_dims(768, "engram4_x0_l2") == (256, 128, 128, 256)
    assert resolve_wave139_engram_dims(768, "engram6_x0_l1_l4") == WAVE139_ENGRAM6_DIMS_768
    assert all((w % 128) == 0 for w in resolve_wave139_engram_dims(768, "engram6_x0_l1_l4"))

    for aid in ("N1", "N2", "N3", "N3_NI", "N3_BI", "N3_NIBI"):
        plan, _, _, _, _, f_info = resolve_wave139_arm_configs(aid)
        ef = float(f_info["exact_strat_ht_flops_per_tok"]) * float(plan.target_tokens) / 1.0e18
        assert abs(ef - WAVE139_TARGET_STRAT_HT_EF) <= 0.002, f"{aid} EF={ef:.4f} out of range"

    n1_win = {"official_10m_baseline": {"ce": 3.3810}, "official_10m_carry_kv": {"ce": 3.3480}}
    n1_reg = {"official_10m_baseline": {"ce": 3.3840}, "official_10m_carry_kv": {"ce": 3.3480}}
    n2_win = {"official_10m_baseline": {"ce": 3.3770}}
    n2_flat = {"official_10m_baseline": {"ce": 3.3800}}
    assert select_wave139_n3_flags(n1_win, n2_win)[:2] == (True, True)
    assert select_wave139_n3_flags(n1_reg, n2_win)[:2] == (False, True)
    assert select_wave139_n3_flags(n1_win, n2_flat)[:2] == (True, False)


def test_wave139_norm_invar_bilinear_and_1x_gate_routing() -> None:
    """Verify RMS-invariant fusion (`0` delta on zero rows, `<1e-5` RMS invariance), `0.0` zero-row `sim`, & `1×` LR routing."""
    cfg = _tiny_w139_cfg()
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    anvil = Wave130Anvil2Spec(muon_variant="anvil2")
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    eng = Wave139EngramSpec(
        sparse_mode="engram6_x0_l1_l4", norm_invar_fusion=True, content_bilinear_gate=True,
        stage_layers=(WAVE139_STAGE2_AFTER_LAYER_6, WAVE139_STAGE3_AFTER_LAYER_6),
    )
    params = init_wave139_jax_params(cfg, eng, seed=139)
    bkts = partition_wave139_jax_params(params, cfg)
    for gk in ("sparse_gate", "engram_l2_gate", "engram_l4_gate"):
        assert bkts[f"{gk}.weight"] == "sparse_gate_proj"
        assert bkts[f"{gk}.bias"] == "sparse_gate_proj"
        assert bkts[f"{gk}.q_proj"] == "sparse_gate_proj"
        assert bkts[f"{gk}.sim_beta"] == "sparse_gate_proj"
        assert bkts[f"{gk}.in_lambda_bi"] == "scalar"
        assert bkts[f"{gk}.in_lambda_tri"] == "scalar"
    _, opt_meta = build_wave139_jax_train_state(params, cfg, lr_spec, anvil, calib, eng, muon_wd=0.01)
    assert abs(float(opt_meta["sparse_gate_proj"]) - WAVE138_SPARSE_GATE_BASE_ADAM_LR) < 1.0e-9

    if not HAS_JAX:
        x_np = np.random.default_rng(139).standard_normal((2, 16, 72)).astype(np.float32) * 2.5
        sp_np = np.random.default_rng(140).standard_normal((2, 16, 72)).astype(np.float32) * 10.0
        rms_x = np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + 1.0e-6)
        y_np = (x_np + sp_np) / np.sqrt(np.mean((x_np + sp_np) ** 2, axis=-1, keepdims=True) + 1.0e-6) * rms_x
        rms_y = np.sqrt(np.mean(y_np * y_np, axis=-1, keepdims=True) + 1.0e-6)
        assert float(np.max(np.abs(rms_y - rms_x))) < 1.0e-5
        return

    rng = np.random.default_rng(139)
    x_j = jnp.asarray(rng.standard_normal((2, 16, 72)).astype(np.float32) * 2.5)
    z_j = jnp.zeros_like(x_j)
    sp_j = jnp.asarray(rng.standard_normal((2, 16, 72)).astype(np.float32) * 15.0)
    y_zero = fuse_wave139_engram_residual_jax(x_j, z_j, True)
    assert float(jnp.max(jnp.abs(y_zero - x_j))) < 1.0e-5
    y_big = fuse_wave139_engram_residual_jax(x_j, sp_j, True)
    rms_x = jnp.sqrt(jnp.mean(x_j * x_j, axis=-1))
    rms_y = jnp.sqrt(jnp.mean(y_big * y_big, axis=-1))
    assert float(jnp.max(jnp.abs(rms_y - rms_x))) < 1.0e-5

    hw = prepare_wave139_step_weights(params, None, cfg, calib, eval_mode=True)
    _, _, _, sim_zero = compute_wave139_stage_gate_jax(x_j, jnp.zeros((2, 16, 24), dtype=jnp.float32), hw["sparse_gate"], (12, 12), True)
    assert float(jnp.max(jnp.abs(sim_zero))) == 0.0


@pytest.mark.parametrize("arm_cfg", [("engram4_x0_l2", True, False), ("engram4_x0_l2", False, True), ("engram6_x0_l1_l4", True, True)])
def test_wave139_carry_kv_parity_6order_hashes_and_train_step(arm_cfg: tuple[str, bool, bool]) -> None:
    """Verify `prev_tok3` 6-order hash continuity, `2×32` vs `1×64` `carry_kv` parity, `pos 0..255` identity, & 1 train step."""
    sp_mode, use_ni, use_bi = arm_cfg
    cfg = _tiny_w139_cfg(num_layers=6)
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    anvil = Wave130Anvil2Spec(muon_variant="anvil2")
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    st_layers = (WAVE139_STAGE2_AFTER_LAYER_6, WAVE139_STAGE3_AFTER_LAYER_6) if sp_mode == "engram6_x0_l1_l4" else (1, -1)
    eng = Wave139EngramSpec(sparse_mode=sp_mode, norm_invar_fusion=use_ni, content_bilinear_gate=use_bi, stage_layers=st_layers)

    params = init_wave139_jax_params(cfg, eng, seed=77)
    sp_tbl = init_wave139_sparse_table(cfg, eng)
    assert len(sp_tbl) == (6 if sp_mode == "engram6_x0_l1_l4" else 4)
    if not HAS_JAX:
        return

    rng = np.random.default_rng(77)
    sp_tbl = tuple(jnp.asarray(rng.normal(0.0, 0.2, size=t.shape).astype(np.float32)) for t in sp_tbl)
    xb = jnp.asarray(rng.integers(0, 126, size=(2, 64), dtype=np.int32))
    yb = jnp.asarray(rng.integers(0, 126, size=(2, 64), dtype=np.int32))
    doc_ids = jnp.cumsum((xb == 127).astype(jnp.int32), axis=1)

    # Exact prev_tok3 hash continuity across chunk boundary (0..31 | 32..63)
    hs_full = compute_wave139_order_sign_hashes_jax(xb, doc_ids, 256, sp_mode)
    hs_c2 = compute_wave139_order_sign_hashes_jax(xb[:, 32:], doc_ids[:, 32:], 256, sp_mode, (xb[:, 29:32], doc_ids[:, 29:32]))
    for i in range(len(hs_full)):
        assert float(jnp.max(jnp.abs(hs_full[i][:, 32:].astype(jnp.float32) - hs_c2[i].astype(jnp.float32)))) == 0.0

    # Carry parity (2×32 vs 1×64) & pos-cutoff exact token sum identity
    wh_np = build_gf2_walsh128_codebook_np(128)
    base_fn, carry_fn, init_carry = make_wave139_tpu_eval_fns(cfg, calib, eng, (None, wh_np))
    hw = prepare_wave139_step_weights(params, None, cfg, calib, eval_mode=True)
    nll_b, hits_b, enll_b, etok_b = base_fn(hw, sp_tbl, None, xb, yb)
    assert int(etok_b) == min(WAVE139_EARLY_CHUNK_POS_CUTOFF, 64) * 2
    assert abs(float(enll_b) - float(nll_b)) < 1.0e-4

    c0 = init_carry(2)
    nll_1, _, _, _, _ = carry_fn(hw, sp_tbl, None, xb, yb, c0, jnp.array(0, dtype=jnp.int32))
    c_a = init_carry(2)
    nll_a, _, _, _, c_a = carry_fn(hw, sp_tbl, None, xb[:, :32], yb[:, :32], c_a, jnp.array(0, dtype=jnp.int32))
    nll_b2, _, _, _, _ = carry_fn(hw, sp_tbl, None, xb[:, 32:], yb[:, 32:], c_a, jnp.array(32, dtype=jnp.int32))
    assert abs((float(nll_a) + float(nll_b2)) - float(nll_1)) / 128.0 < 1.5e-3

    # 1 finite train step with donated buffers
    opt_state, opt_meta = build_wave139_jax_train_state(params, cfg, lr_spec, anvil, calib, eng, muon_wd=0.01)
    step_fn = make_wave139_jax_train_step(cfg, calib, eng, opt_meta, step_flags=(True, True))
    sc = (jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.25, 1.0], dtype=jnp.float32), jax.random.PRNGKey(9))
    params, sp_tbl, opt_state, out = step_fn(params, sp_tbl, opt_state, (xb[None, ...], yb[None, ...]), sc, (None, jnp.asarray(wh_np, dtype=jnp.float32)))
    assert np.isfinite(float(out[0]))
    assert int(opt_state["step"]) == 1
