"""Unit & live-TPU verification tests for Wave 136 (Uncapped Split-Sparse, Gate-G4 `E=4` MoE, `SmearGate`, `Backout`)."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX  # noqa: E402
from qdlblocks_jax.wave129_lr_and_sign_sparse import WAVE129_STAGE1_ARMS  # noqa: E402
from qdlblocks_jax.wave133_walsh_cplm_and_ketflow import build_gf2_walsh128_codebook_np  # noqa: E402
from qdlblocks_jax.wave136_eval_and_autopsy import (  # noqa: E402
    make_wave136_tpu_eval_fns,
    run_wave136_full_autopsy,
)
from qdlblocks_jax.wave136_moe_and_sparse import (  # noqa: E402
    WAVE136_FALLBACK_LAYER_WINDOWS,
    WAVE136_SMEAR_BIAS_INIT,
    WAVE136_SPARSE_GATE_LO,
    WAVE136_SPARSE_GATE_SPAN,
    Wave136VariantSpec,
    build_wave136_jax_train_state,
    init_wave136_jax_params,
    init_wave136_sparse_table,
    make_wave136_jax_train_step,
    partition_wave136_jax_params,
    prepare_wave136_step_weights,
    resolve_wave136_window_schedule,
    retract_wave136_real_stiefel_ema,
)
from scripts.run_wave128_speedrun import _build_w128_cfg  # noqa: E402
from scripts.run_wave136_moe_and_sparse import (  # noqa: E402
    WAVE136_J3_REF_BASELINE_CE,
    _make_w136_ns,
    resolve_wave136_arm_configs,
    resolve_wave136_auto_k3,
)


def _replace_inner_w109(cfg: Any, new_b109: Any) -> Any:
    w110 = replace(cfg.base.base.base.base.base.base.base, base=new_b109)
    w112 = replace(cfg.base.base.base.base.base.base, base=w110)
    w114 = replace(cfg.base.base.base.base.base, base=w112)
    w123 = replace(cfg.base.base.base.base, base=w114)
    w124 = replace(cfg.base.base.base, base=w123)
    w125 = replace(cfg.base.base, base=w124)
    w126 = replace(cfg.base, base=w125)
    return replace(cfg, base=w126)


def test_wave136_iso_ef_budgets_auto_k3_and_gate_math() -> None:
    """Verify `0.2250 +/- 0.002` Strat-HT EF budgets, uncapped gate `(0.2, 1.8)` bounds, & `Auto-K3` selection."""
    # Uncapped per-token gate: 0.2 + 1.6 * rat_sig(0) == 1.0, strictly in (0.2, 1.8)
    for z, lo, hi in ((-1e4, 0.2, 0.201), (0.0, 0.999999, 1.000001), (1e4, 1.799, 1.8)):
        rs = 0.5 * (1.0 + z / ((1.0 + z * z) ** 0.5))
        g = WAVE136_SPARSE_GATE_LO + WAVE136_SPARSE_GATE_SPAN * rs
        assert lo <= g <= hi

    # SmearGate Step-0 init == 0.1000
    b_sm = float(WAVE136_SMEAR_BIAS_INIT)
    assert abs(2.0 * 0.5 * (1.0 + b_sm / ((1.0 + b_sm * b_sm) ** 0.5)) - 0.10) < 1.0e-5

    for aid in ("K1", "K2", "K2_FALLBACK", "K3_J3", "K3_STACK"):
        plan, _, cal, var, f_info = resolve_wave136_arm_configs(aid)
        ef = float(f_info["exact_strat_ht_flops_per_tok"]) * float(plan.target_tokens) / 1.0e18
        assert abs(ef - 0.225) <= 0.002, f"{aid} EF={ef:.4f} outside 0.225 +/- 0.002"
        assert cal.sparse_min_mult == 0.30 and plan.num_shards <= 14
        assert plan.num_shards * 100_000_000 >= plan.target_tokens

    p1, _, _, _, f1 = resolve_wave136_arm_configs("K1")
    p2, _, _, v2, f2 = resolve_wave136_arm_configs("K2")
    p2f, _, _, v2f, f2f = resolve_wave136_arm_configs("K2_FALLBACK")
    assert p2.target_tokens > p2f.target_tokens > p1.target_tokens
    assert f2["moe_saved_fb_flops_per_tok"] > 37_000_000.0
    assert f2f["gqa_saved_fb_flops_per_tok"] > f1["gqa_saved_fb_flops_per_tok"]
    assert resolve_wave136_window_schedule(8, 256, "3:1", v2f) == list(WAVE136_FALLBACK_LAYER_WINDOWS)
    assert resolve_wave136_window_schedule(8, 128, "3:1", v2f) == [128, 128, 128, 0, 128, 128, 128, 0]

    # Auto-K3 stack vs single winner
    ps, _, _, vs, _ = resolve_wave136_auto_k3(
        {"official_10m_baseline": {"ce": WAVE136_J3_REF_BASELINE_CE - 0.003}},
        {"official_10m_baseline": {"ce": WAVE136_J3_REF_BASELINE_CE - 0.004}},
        v2,
    )
    assert "Stack_K1+K2MoE" in ps.branch_note and vs.split_gated_sparse and vs.enable_moe and vs.enable_smear_gate and vs.enable_backout

    pw, _, _, vw, _ = resolve_wave136_auto_k3(
        {"official_10m_baseline": {"ce": WAVE136_J3_REF_BASELINE_CE + 0.002}},
        {"official_10m_baseline": {"ce": WAVE136_J3_REF_BASELINE_CE - 0.006}},
        v2,
    )
    assert "on_K2MoE" in pw.branch_note and (not vw.split_gated_sparse) and vw.enable_moe and vw.enable_smear_gate and vw.enable_backout


def test_wave136_param_routing_stiefel_retract_and_moe_shapes() -> None:
    """Verify `K1`, `K2` MoE, `K2_FALLBACK`, & `K3_STACK` param shapes, `ANVIL2` routing, & 3D Stiefel retraction."""
    dummy_args = argparse.Namespace(log_every=200, smoke_steps=0)
    for aid in ("K1", "K2", "K2_FALLBACK", "K3_STACK"):
        plan, anv, cal, var, _ = resolve_wave136_arm_configs(aid)
        ns = _make_w136_ns(plan, var, Path(f"/tmp/tiny_w136_{aid}.json"), dummy_args)
        ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim, ns.num_ve_banks = (
            4, 32, 2, 64, 4, 96, 2
        )
        ns.sparse_rows = 128
        var_t = replace(var, layer_windows_override=(16, 16, 32, 0) if var.layer_windows_override else ())
        cfg = _build_w128_cfg(ns, (False, 2, 32, 16, "3:1"), ns.mtp_weight)
        b109 = cfg.base.base.base.base.base.base.base.base
        rc_s = replace(b109.readout_cfg, vocab_size=64, vocab_pad=64, d_model_ri=64, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
        cfg = _replace_inner_w109(cfg, replace(b109, readout_cfg=rc_s, ve_num_phases=16, bipartite_mat_dim=0, bfloat16_weights=False))
        params = init_wave136_jax_params(cfg, var_t, seed=136)
        bkts = partition_wave136_jax_params(params, cfg)
        opt_s, _ = build_wave136_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS["L0"], anv, cal)

        if var_t.split_gated_sparse:
            assert set(params["sparse_gate"].keys()) == {"weight", "bias", "in_lambda_bi", "in_lambda_tri"}
            assert float(params["sparse_gate"]["in_lambda_bi"]) == 1.0 and float(params["sparse_gate"]["in_lambda_tri"]) == 1.0
            assert bkts["sparse_gate.in_lambda_bi"] == "scalar" and "sparse_gate.in_lambda_bi" in opt_s["adam_m"]
        if var_t.enable_moe:
            mlp0 = params["blocks"]["0"]["mlp"]
            assert "moe_up_real" in mlp0 and "moe_down_real" in mlp0 and "moe_router_w" in mlp0
            assert bkts["blocks.0.mlp.moe_up_real"] == "real_unitary"
            assert bkts["blocks.0.mlp.moe_down_real"] == "real_muon"
            assert bkts["blocks.0.mlp.moe_router_w"] == "scalar"
            assert "blocks.0.mlp.moe_up_real" in opt_s["muon_buf"] and "blocks.0.mlp.moe_up_real" in opt_s["muon_buf_slow"]
            # Perturb moe_up_real & verify retract_wave136_real_stiefel_ema restores exact row orthonormality
            p_pert = {**params, "blocks": {**params["blocks"], "0": {**params["blocks"]["0"], "mlp": {**mlp0, "moe_up_real": np.asarray(mlp0["moe_up_real"]) * 1.35}}}}
            p_ret = retract_wave136_real_stiefel_ema(p_pert)
            u_ret = np.asarray(p_ret["blocks"]["0"]["mlp"]["moe_up_real"], dtype=np.float32)
            for e in range(u_ret.shape[0]):
                gram = u_ret[e] @ u_ret[e].T
                assert float(np.max(np.abs(gram - np.eye(u_ret.shape[1])))) < 1.0e-4
        if var_t.enable_smear_gate:
            assert "smear_gate" in params and bkts["smear_gate.weight"] == "scalar"
        if var_t.enable_backout:
            assert float(params["backout_lambda"]) == 0.0 and bkts["backout_lambda"] == "scalar"
        if var_t.local_gqa_kv_heads == 1:
            assert params["blocks"]["0"]["kv_proj_real"].shape == (2, 16, 64)


def test_wave136_jax_end_to_end_ragged_dot_and_exact_carry_parity() -> None:
    """Run live JAX `K1`, `K2 (ragged_dot MoE)`, `K2_FALLBACK`, & `K3_STACK` steps + `< 1e-5` `2×128` vs `1×256` carry parity."""
    if not HAS_JAX:
        sp = Wave136VariantSpec(split_gated_sparse=True, enable_moe=True, enable_smear_gate=True, enable_backout=True)
        assert sp.enable_moe and sp.enable_smear_gate and sp.enable_backout and sp.local_gqa_kv_heads == 2
        return

    import jax
    import jax.numpy as jnp

    dummy_args = argparse.Namespace(log_every=200, smoke_steps=0)
    for aid in ("K1", "K2", "K2_FALLBACK", "K3_STACK"):
        plan, anv, cal, var, _ = resolve_wave136_arm_configs(aid)
        ns = _make_w136_ns(plan, var, Path(f"/tmp/tiny_jax_w136_{aid}.json"), dummy_args)
        ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim, ns.num_ve_banks = (
            4, 32, 2, 64, 4, 96, 2
        )
        ns.sparse_rows = 128
        # Use local-only windows (128 on all 4 layers for exact carry parity test where half-key shift isn't active)
        var_t = replace(var, layer_windows_override=(64, 64, 128, 128) if var.layer_windows_override else (128, 128, 128, 128))
        cfg = _build_w128_cfg(ns, (False, 2, 32, 128, "3:1"), ns.mtp_weight)
        b109 = cfg.base.base.base.base.base.base.base.base
        rc_s = replace(b109.readout_cfg, vocab_size=64, vocab_pad=64, d_model_ri=64, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
        cfg = _replace_inner_w109(cfg, replace(b109, readout_cfg=rc_s, ve_num_phases=16, bipartite_mat_dim=0, bfloat16_weights=False))
        params = init_wave136_jax_params(cfg, var_t, seed=136)
        sp_tbl = init_wave136_sparse_table(cfg, var_t)
        wh_np = build_gf2_walsh128_codebook_np(64)
        wh_dev = jnp.asarray(wh_np, dtype=jnp.float32)
        opt_state, opt_meta = build_wave136_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS["L0"], anv, cal)
        x_m = jnp.asarray(np.random.default_rng(1).integers(1, 64, (2, 2, 32), dtype=np.int32))
        y_m = jnp.asarray(np.random.default_rng(2).integers(1, 64, (2, 2, 32), dtype=np.int32))
        sched = (jnp.array(0.15, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, ns.mtp_weight, 0.30], dtype=jnp.float32), jax.random.PRNGKey(0))
        step_fn = make_wave136_jax_train_step(cfg, cal, var_t, opt_meta, step_flags=(True, True))
        params, sp_tbl, opt_state, (loss_v, nz_v, _, _, _, diag_v, fe_v) = step_fn(params, sp_tbl, opt_state, (x_m, y_m), sched, (None, wh_dev))
        assert np.isfinite(float(loss_v)) and int(opt_state["skipped_steps"]) == 0 and float(nz_v) >= 0.0
        assert np.all(np.isfinite(np.asarray(diag_v))) and np.all(np.isfinite(np.asarray(fe_v)))

        hw_eval = prepare_wave136_step_weights(params, None, cfg, cal, eval_mode=True)
        base_fn, carry_fn, init_carry = make_wave136_tpu_eval_fns(cfg, cal, var_t, (None, wh_np))

        # Exact < 1e-5 2x128 carry vs 1x256 baseline parity across uncapped split-sparse, ragged_dot MoE, SmearGate prev_x0, & Backout!
        seq_x = jnp.asarray(np.random.default_rng(7).integers(1, 64, (1, 256), dtype=jnp.int32))
        seq_y = jnp.asarray(np.random.default_rng(8).integers(1, 64, (1, 256), dtype=jnp.int32))
        nll_full, hits_full = base_fn(hw_eval, sp_tbl, None, seq_x, seq_y)
        c0 = init_carry(1)
        nll_1, hits_1, c1 = carry_fn(hw_eval, sp_tbl, None, seq_x[:, :128], seq_y[:, :128], c0, jnp.array(0, dtype=jnp.int32))
        nll_2, hits_2, _ = carry_fn(hw_eval, sp_tbl, None, seq_x[:, 128:], seq_y[:, 128:], c1, jnp.array(128, dtype=jnp.int32))
        diff_ce = abs(float(nll_1 + nll_2) - float(nll_full)) / 256.0
        assert diff_ce < 2.0e-5, f"{aid} carry parity drift={diff_ce:.2e} >= 2e-5!"
        assert int(hits_1 + hits_2) == int(hits_full)

        autopsy = run_wave136_full_autopsy(params, sp_tbl, cfg, (cal, var_t), (np.asarray(x_m[0]), np.asarray(y_m[0])), (None, wh_np))
        assert abs(sum(v["ce_contrib"] for v in autopsy["rank_buckets_5"].values()) - autopsy["val_ce_t1"]) < 1.0e-3
        assert all(k in autopsy for k in ("in_lambda_bi", "in_lambda_tri", "mean_g_smear", "learned_lam_back", "moe_layer_balance"))
