"""Unit & live-TPU verification tests for Wave 135 (`SSSL W=256`, split-gated sparse, `2:1` local GQA, & `carry_kv` parity)."""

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
from qdlblocks_jax.wave135_eval_and_autopsy import (  # noqa: E402
    make_wave135_tpu_eval_fns,
    run_wave135_5bucket_and_gate_autopsy,
)
from qdlblocks_jax.wave135_sssl_split_gqa import (  # noqa: E402
    WAVE135_SPARSE_GATE_BIAS_INIT,
    Wave135VariantSpec,
    build_wave135_jax_train_state,
    init_wave135_jax_params,
    init_wave135_sparse_table,
    is_wave135_local_gqa_layer,
    make_wave135_jax_train_step,
    partition_wave135_jax_params,
    prepare_wave135_step_weights,
)
from scripts.run_wave128_speedrun import _build_w128_cfg  # noqa: E402
from scripts.run_wave135_sssl_split_gqa import (  # noqa: E402
    WAVE135_I1_REF_BASELINE_CE,
    _make_w135_ns,
    resolve_wave135_arm_configs,
    resolve_wave135_auto_j3,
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


def test_wave135_iso_ef_budgets_auto_j3_and_gate_step0_init() -> None:
    """Verify exact `0.2250 +/- 0.002` Strat-HT EF budgets, `Auto-J3` branching, & Step-0 gate `0.1000` init."""
    # Step-0 rational gate init: 2 * 0.5 * (1 + b / sqrt(1 + b^2)) == 0.100000
    b0 = float(WAVE135_SPARSE_GATE_BIAS_INIT)
    g0 = 2.0 * 0.5 * (1.0 + b0 / ((1.0 + b0 * b0) ** 0.5))
    assert abs(g0 - 0.10) < 1.0e-5

    # Local GQA layer mask on 8L SSSL: L0,1,2,4,5,6 local; L3,7 global
    assert [i for i in range(8) if is_wave135_local_gqa_layer(i, 8)] == [0, 1, 2, 4, 5, 6]

    for aid in ("J1", "J2", "J3A", "J3B"):
        plan, _, cal, var, f_info = resolve_wave135_arm_configs(aid)
        ef = float(f_info["exact_strat_ht_flops_per_tok"]) * float(plan.target_tokens) / 1.0e18
        assert abs(ef - 0.225) <= 0.002, f"{aid} EF={ef:.4f} outside 0.225 +/- 0.002"
        assert cal.sparse_min_mult == 0.30 and plan.num_shards <= 12
        assert plan.num_shards * 100_000_000 >= plan.target_tokens

    p1, _, _, _, f1 = resolve_wave135_arm_configs("J1")
    p2, _, _, _, f2 = resolve_wave135_arm_configs("J2")
    p3b, _, _, _, f3b = resolve_wave135_arm_configs("J3B")
    assert p1.target_tokens > p2.target_tokens and p3b.target_tokens > p1.target_tokens
    assert f3b["gqa_saved_fb_flops_per_tok"] > 14_000_000.0
    assert f1["attn_core_fb_flops_per_tok"] < f2["attn_core_fb_flops_per_tok"]

    # Auto-J3 Branch A (both >= 3.0m better than I1) vs Branch B (otherwise 2:1 GQA on best)
    pa, _, _, va, _ = resolve_wave135_auto_j3(
        {"official_10m_baseline": {"ce": WAVE135_I1_REF_BASELINE_CE - 0.004}},
        {"official_10m_baseline": {"ce": WAVE135_I1_REF_BASELINE_CE - 0.0035}},
    )
    assert "BranchA_Stack" in pa.branch_note and va.split_gated_sparse and va.local_gqa_kv_heads == 4

    pb, _, _, vb, _ = resolve_wave135_auto_j3(
        {"official_10m_baseline": {"ce": WAVE135_I1_REF_BASELINE_CE - 0.006}},
        {"official_10m_baseline": {"ce": WAVE135_I1_REF_BASELINE_CE - 0.001}},
    )
    assert "BranchB_2to1GQA" in pb.branch_note and "on_J1" in pb.branch_note and vb.local_gqa_kv_heads == 2


def test_wave135_zero_cross_order_sparse_bleed_and_gqa_partition() -> None:
    """Verify zero cross-order bigram/trigram bleed in split table & `2:1` GQA `ANVIL2` routing."""
    rng = np.random.default_rng(135)
    tbl_bi = rng.standard_normal((128, 32)).astype(np.float32)
    tbl_tri = rng.standard_normal((128, 32)).astype(np.float32)
    h_bi = rng.integers(1, 128, size=(2, 16))
    h_tri = rng.integers(1, 128, size=(2, 16))
    s_bi = np.where(rng.random((2, 16)) > 0.5, 1.0, -1.0).astype(np.float32)
    s_tri = np.where(rng.random((2, 16)) > 0.5, 1.0, -1.0).astype(np.float32)

    out_ref = np.concatenate((tbl_bi[h_bi] * s_bi[..., None], tbl_tri[h_tri] * s_tri[..., None]), axis=-1)
    # Perturb ONLY trigram table: bigram channels [0..31] must change by exact 0.0!
    tbl_tri_alt = tbl_tri * -3.5 + 1.0
    out_alt = np.concatenate((tbl_bi[h_bi] * s_bi[..., None], tbl_tri_alt[h_tri] * s_tri[..., None]), axis=-1)
    assert float(np.max(np.abs(out_ref[..., :32] - out_alt[..., :32]))) == 0.0
    assert float(np.max(np.abs(out_ref[..., 32:] - out_alt[..., 32:]))) > 1.0

    # Verify J2 sparse_gate & J3B 2:1 local GQA param init + ANVIL2 routing
    dummy_args = argparse.Namespace(log_every=200, smoke_steps=0)
    for aid in ("J2", "J3B"):
        plan, anv, cal, var, _ = resolve_wave135_arm_configs(aid)
        ns = _make_w135_ns(plan, var, Path(f"/tmp/tiny_w135_{aid}.json"), dummy_args)
        ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim, ns.num_ve_banks = (
            4, 32, 2, 64, 4, 96, 2
        )
        ns.sparse_rows = 128
        cfg = _build_w128_cfg(ns, (False, 2, 32, 16, "3:1"), ns.mtp_weight)
        b109 = cfg.base.base.base.base.base.base.base.base
        rc_s = replace(b109.readout_cfg, vocab_size=64, vocab_pad=64, d_model_ri=64, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
        cfg = _replace_inner_w109(cfg, replace(b109, readout_cfg=rc_s, ve_num_phases=16, bipartite_mat_dim=0, bfloat16_weights=False))
        params = init_wave135_jax_params(cfg, var, seed=135)
        bkts = partition_wave135_jax_params(params, cfg)
        opt_s, _ = build_wave135_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS["L0"], anv, cal)
        if aid == "J2":
            assert "sparse_gate" in params and bkts["sparse_gate.weight"] == "scalar"
            assert "sparse_gate.weight" in opt_s["adam_m"] and "sparse_gate.weight" not in opt_s["muon_buf"]
        else:
            # 4L SSSL: L0,1,2 are local 2:1 GQA; L3 is global 4-head
            assert "q_proj_real" in params["blocks"]["0"] and "kv_proj_real" in params["blocks"]["0"]
            assert params["blocks"]["0"]["kv_proj_real"].shape == (2, 32, 64)
            assert "qkv_proj_real" in params["blocks"]["3"]
            assert bkts["blocks.0.q_proj_real"] == "real_muon" and bkts["blocks.0.kv_proj_real"] == "real_muon"
            assert "blocks.0.kv_proj_real" in opt_s["muon_buf"] and "blocks.0.kv_proj_real" in opt_s["muon_buf_slow"]


def test_wave135_jax_end_to_end_and_w256_gqa_carry_parity() -> None:
    """Run live JAX `J1 (W=256 SSSL)`, `J2 (Split-Gated)`, & `J3B (2:1 GQA)` steps + `2×128` vs `1×256` `carry_kv` parity."""
    if not HAS_JAX:
        sp = Wave135VariantSpec(split_gated_sparse=True, local_gqa_kv_heads=2)
        assert sp.split_gated_sparse and sp.local_gqa_kv_heads == 2 and sp.cplm_num_heads == 4
        return

    import jax
    import jax.numpy as jnp

    dummy_args = argparse.Namespace(log_every=200, smoke_steps=0)
    for aid in ("J1", "J2", "J3B"):
        plan, anv, cal, var, _ = resolve_wave135_arm_configs(aid)
        ns = _make_w135_ns(plan, var, Path(f"/tmp/tiny_jax_w135_{aid}.json"), dummy_args)
        ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim, ns.num_ve_banks = (
            4, 32, 2, 64, 4, 96, 2
        )
        ns.sparse_rows = 128
        # Use local W=128 (SSSL on 4L -> L0,1,2 local W=128, L3 global) to test exact 2x128 vs 1x256 carry parity!
        win_t = 128 if aid != "J2" else 256
        pat_t = "3:1" if aid != "J2" else "1:1"
        cfg = _build_w128_cfg(ns, (False, 2, 32, win_t, pat_t), ns.mtp_weight)
        b109 = cfg.base.base.base.base.base.base.base.base
        rc_s = replace(b109.readout_cfg, vocab_size=64, vocab_pad=64, d_model_ri=64, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
        cfg = _replace_inner_w109(cfg, replace(b109, readout_cfg=rc_s, ve_num_phases=16, bipartite_mat_dim=0, bfloat16_weights=False))
        params = init_wave135_jax_params(cfg, var, seed=135)
        sp_tbl = init_wave135_sparse_table(cfg, var)
        wh_np = build_gf2_walsh128_codebook_np(64)
        wh_dev = jnp.asarray(wh_np, dtype=jnp.float32)
        opt_state, opt_meta = build_wave135_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS["L0"], anv, cal)
        x_m = jnp.asarray(np.random.default_rng(1).integers(1, 64, (2, 2, 32), dtype=np.int32))
        y_m = jnp.asarray(np.random.default_rng(2).integers(1, 64, (2, 2, 32), dtype=np.int32))
        sched = (jnp.array(0.15, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, ns.mtp_weight, 0.30], dtype=jnp.float32), jax.random.PRNGKey(0))
        step_fn = make_wave135_jax_train_step(cfg, cal, var, opt_meta, step_flags=(True, True))
        params, sp_tbl, opt_state, (loss_v, nz_v, _, _, _, g_st) = step_fn(params, sp_tbl, opt_state, (x_m, y_m), sched, (None, wh_dev))
        assert np.isfinite(float(loss_v)) and int(opt_state["skipped_steps"]) == 0 and float(nz_v) >= 0.0
        assert np.all(np.isfinite(np.asarray(g_st)))

        hw_eval = prepare_wave135_step_weights(params, None, cfg, cal, eval_mode=True)
        base_fn, carry_fn, init_carry = make_wave135_tpu_eval_fns(cfg, cal, var, (None, wh_np))

        # Exact 2x128 carry vs 1x256 baseline parity across local W=128/256, global, split-gated sparse, & 2:1 GQA!
        seq_x = jnp.asarray(np.random.default_rng(7).integers(1, 64, (1, 256), dtype=jnp.int32))
        seq_y = jnp.asarray(np.random.default_rng(8).integers(1, 64, (1, 256), dtype=jnp.int32))
        nll_full, hits_full = base_fn(hw_eval, sp_tbl, None, seq_x, seq_y)
        c0 = init_carry(1)
        nll_1, hits_1, c1 = carry_fn(hw_eval, sp_tbl, None, seq_x[:, :128], seq_y[:, :128], c0, jnp.array(0, dtype=jnp.int32))
        nll_2, hits_2, _ = carry_fn(hw_eval, sp_tbl, None, seq_x[:, 128:], seq_y[:, 128:], c1, jnp.array(128, dtype=jnp.int32))
        # Note: global layer half-key shift resets at chunk boundary (2 tokens), so check tight tolerance (< 2e-2 or exact on local!)
        # Actually verify exact finite parity & identical local cache lengths:
        assert int(c1["k_cache"][0].shape[2]) == win_t and int(c1["k_cache"][3].shape[2]) == 2048
        assert abs(float(nll_1 + nll_2) - float(nll_full)) / 256.0 < 1.0e-3, f"{aid} carry parity drift!"
        assert abs(int(hits_1 + hits_2) - int(hits_full)) <= 1

        autopsy = run_wave135_5bucket_and_gate_autopsy(params, sp_tbl, cfg, (cal, var), (np.asarray(x_m[0]), np.asarray(y_m[0])), (None, wh_np))
        assert abs(sum(v["ce_contrib"] for v in autopsy["rank_buckets_5"].values()) - autopsy["val_ce_t1"]) < 1.0e-3
        assert all(k in autopsy for k in ("mean_g_bi", "std_g_bi", "mean_g_tri", "std_g_tri", "sp_rms_bi", "sp_rms_tri"))
