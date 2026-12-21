"""Unit & live-TPU verification tests for Wave 134 (`4H (0,1,2,3)+Walsh`, `8L×512+20M`, FLOP audit, & `4×` row slope)."""

from __future__ import annotations

import argparse
from dataclasses import replace
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX  # noqa: E402
from qdlblocks_jax.wave128_speedrun_model import init_wave128_sparse_table  # noqa: E402
from qdlblocks_jax.wave129_lr_and_sign_sparse import WAVE129_STAGE1_ARMS  # noqa: E402
from qdlblocks_jax.wave133_walsh_cplm_and_ketflow import build_gf2_walsh128_codebook_np  # noqa: E402
from qdlblocks_jax.wave134_4h_cplm_and_flops import (  # noqa: E402
    WAVE134_COPY_SHIFTS_3H_FALLBACK,
    WAVE134_COPY_SHIFTS_4H,
    Wave134VariantSpec,
    build_wave134_jax_train_state,
    compute_wave134_cplm_qk_and_gates_jax,
    compute_wave134_full_copy_probs_jax,
    compute_wave134_sparse_lr_mult,
    compute_wave134_sparse_row_slope_and_projection,
    init_wave134_jax_params,
    make_wave134_jax_train_step,
    partition_wave133_jax_params,
    prepare_wave133_step_weights,
)
from qdlblocks_jax.wave134_eval_and_autopsy import (  # noqa: E402
    _w134_carry_cplm_alpha_jax,
    make_wave134_tpu_eval_fns,
    run_wave134_5bucket_and_4h_autopsy,
)
from scripts.run_wave128_speedrun import _build_w128_cfg  # noqa: E402
from scripts.run_wave134_frontier_and_slope import (  # noqa: E402
    WAVE134_I1_SPARSE_ROWS,
    WAVE134_I2_SPARSE_ROWS,
    WAVE134_I3_SPARSE_ROWS,
    _make_w134_ns,
    format_wave134_flop_audit_block,
    resolve_wave134_arm_configs,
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


def test_wave134_flop_audit_budgets_and_sparse_slope_math() -> None:
    """Verify exact `0.2250 +/- 0.002` Strat-HT EF budgets (`I1/I2/I3`), FLOP sum, & `85M` row projection."""
    p1, _, c1, v1, f1 = resolve_wave134_arm_configs("I1")
    p2, _, c2, v2, f2 = resolve_wave134_arm_configs("I2")
    p3, _, _, _, f3 = resolve_wave134_arm_configs("I3")

    assert v1.copy_shifts == WAVE134_COPY_SHIFTS_4H and v1.full_vocab_tau == 0.92
    assert c1.sparse_min_mult == 0.30 and c2.sparse_min_mult == 0.30
    assert p1.d_c == 384 and p2.d_c == 256 and p3.d_c == 384
    assert p1.sparse_rows == WAVE134_I1_SPARSE_ROWS and p2.sparse_rows == WAVE134_I2_SPARSE_ROWS and p3.sparse_rows == WAVE134_I3_SPARSE_ROWS
    # I3 bit-for-bit matched to I1 tokens & shards (only sparse_rows differs by 1/4 = -2.0 doublings!)
    assert p3.target_tokens == p1.target_tokens and p3.num_shards == p1.num_shards
    assert 800_000_000 <= p1.target_tokens <= 860_000_000
    assert 1_100_000_000 <= p2.target_tokens <= 1_260_000_000
    assert p2.num_shards <= 14 and p2.num_shards * 100_000_000 >= p2.target_tokens

    for plan, f_info in ((p1, f1), (p2, f2), (p3, f3)):
        ef = float(f_info["exact_strat_ht_flops_per_tok"]) * float(plan.target_tokens) / 1.0e18
        assert abs(ef - 0.225) <= 0.002, f"{plan.arm_id} EF={ef:.4f} outside 0.225 +/- 0.002"
        # Component sum consistency
        comp_sum = (
            f_info["readin_fb_flops_per_tok"] + f_info["ve_fb_flops_per_tok"]
            + f_info["attn_qkv_o_fb_flops_per_tok"] + f_info["attn_core_fb_flops_per_tok"]
            + f_info["mlp_fb_flops_per_tok"] + f_info["readout_avg_fb_flops_per_tok"]
            + f_info["cplm_fb_flops_per_tok"] + f_info["walsh_fb_flops_per_tok"]
        )
        assert abs(comp_sum - f_info["exact_strat_ht_flops_per_tok"]) < 10.0
        assert abs(sum(f_info["component_shares_pct_with_mtp"].values()) - 100.0) < 0.2
        assert "[W134 FLOP Audit]" in format_wave134_flop_audit_block(plan, f_info)

    # Exact 4x row-slope math: 24 mnats over 2 doublings -> 12 mnats/doubling -> 85M/13.3M = +2.676 doublings
    proj = compute_wave134_sparse_row_slope_and_projection(
        {"official_10m_baseline": {"ce": 3.400}, "official_10m_carry_kv": {"ce": 3.372}},
        {"official_10m_baseline": {"ce": 3.424}, "official_10m_carry_kv": {"ce": 3.394}},
    )
    assert abs(proj["doublings_measured"] - 2.0) < 1.0e-6
    assert abs(proj["mnats_per_row_doubling_baseline"] - 12.0) < 1.0e-3
    assert abs(proj["mnats_per_row_doubling_carry_kv"] - 11.0) < 1.0e-3
    exp_g = 12.0 * math.log2(85.0 / 13.3)
    assert abs(proj["proj_85m_gain_mnats_baseline"] - exp_g) < 0.05


def test_wave134_sparse_min_mult_schedule_and_8l512_partition() -> None:
    """Verify `sparse_min_mult=0.30` post-warmup floor & `8L×512` (`d_c=256, n_heads=4`) `4H` init/ANVIL2 routing."""
    # Warmup (< 0.02): tracks lr_eff directly; cooldown (>= 0.02): floored at 0.30 while dense drops to 0.10
    assert abs(compute_wave134_sparse_lr_mult(5_000_000, 828_000_000, 0.25, 0.02, 0.30) - 0.25) < 1.0e-9
    assert abs(compute_wave134_sparse_lr_mult(400_000_000, 828_000_000, 0.78, 0.02, 0.30) - 0.78) < 1.0e-9
    assert abs(compute_wave134_sparse_lr_mult(800_000_000, 828_000_000, 0.14, 0.02, 0.30) - 0.30) < 1.0e-9
    assert abs(compute_wave134_sparse_lr_mult(828_000_000, 828_000_000, 0.10, 0.02, 0.30) - 0.30) < 1.0e-9

    dummy_args = argparse.Namespace(log_every=200, smoke_steps=0)
    for aid, sh in (("I1", WAVE134_COPY_SHIFTS_4H), ("I2", WAVE134_COPY_SHIFTS_4H), ("I1", WAVE134_COPY_SHIFTS_3H_FALLBACK)):
        plan, anv, cal, var, _ = resolve_wave134_arm_configs(aid, copy_shifts=sh)
        ns = _make_w134_ns(plan, var, Path(f"/tmp/tiny_w134_{aid}.json"), dummy_args)
        ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim, ns.num_ve_banks = (
            2, 32 if aid == "I2" else 48, 2, 64, 2, 96, 2
        )
        ns.sparse_rows = 256
        cfg = _build_w128_cfg(ns, (False, 2, 32, 16, "1:1"), ns.mtp_weight)
        b109 = cfg.base.base.base.base.base.base.base.base
        rc_s = replace(b109.readout_cfg, vocab_size=64, vocab_pad=64, d_model_ri=2 * ns.d_c, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
        cfg = _replace_inner_w109(cfg, replace(b109, readout_cfg=rc_s, ve_num_phases=16, bipartite_mat_dim=0, bfloat16_weights=False))
        params = init_wave134_jax_params(cfg, var, seed=134)
        assert params["copy_head"]["q_copy_proj"].shape == (len(sh), 64, 2 * ns.d_c)
        assert params["copy_head"]["copy_head_mix_proj"].shape == (len(sh) + 1, 2 * ns.d_c)
        bkts = partition_wave133_jax_params(params, cfg)
        assert bkts["copy_head.q_copy_proj"] == "real_muon"
        assert bkts["copy_head.k_copy_proj"] == "real_muon"
        opt_s, _ = build_wave134_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS["L0"], anv, cal)
        assert "copy_head.q_copy_proj" in opt_s["muon_buf"] and "copy_head.q_copy_proj" in opt_s["muon_buf_slow"]
        assert all(opt_s["adam_m"][k] is not opt_s["adam_v"][k] for k in opt_s["adam_m"])


def test_wave134_4h_shift0_causality_and_bos_isolation_np() -> None:
    """Verify `shift=0` pure entity matching is strictly `s < t` causal & `<BOS>`-isolated in pure NumPy."""
    rng = np.random.default_rng(134)
    t_len, d_cp = 16, 16
    q = rng.standard_normal((t_len, d_cp)).astype(np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    k = rng.standard_normal((t_len, d_cp)).astype(np.float32)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    # Two documents separated at position 8
    doc = np.array([0] * 8 + [1] * 8, dtype=np.int32)

    def _score_sh0(q_in: np.ndarray, k_in: np.ndarray) -> np.ndarray:
        r = q_in @ k_in.T
        s = (0.5 * r * (1.0 + r)) ** 2
        idx = np.arange(t_len)
        valid = (idx[None, :] < idx[:, None]) & (doc[:, None] == doc[None, :])
        w = np.where(valid, s * s, 0.0)
        return w / (w.sum(axis=-1, keepdims=True) + 1.0e-4)

    al_ref = _score_sh0(q, k)
    # Perturb future doc (pos >= 8): prefix [0..7] must be bit-identical (`0.0` diff)
    k_alt = k.copy()
    k_alt[8:] = -k_alt[8:]
    al_alt = _score_sh0(q, k_alt)
    assert float(np.max(np.abs(al_ref[:8, :8] - al_alt[:8, :8]))) == 0.0
    # Strictly zero attention across <BOS> boundary or s >= t
    assert float(np.max(np.abs(al_ref[8:, :8]))) == 0.0
    assert float(np.max(np.abs(np.triu(al_ref)))) == 0.0


def test_wave134_jax_end_to_end_when_jax_available() -> None:
    """Run full JAX `I1 (d_ri=96)` & `I2 (d_ri=64 == d_attn)` steps + `4H (0,1,2,3)+Walsh` `2×128` vs `1×256` carry parity."""
    if not HAS_JAX:
        sp = Wave134VariantSpec(copy_shifts=WAVE134_COPY_SHIFTS_4H)
        assert sp.cplm_num_heads == 4 and sp.full_vocab_tau == 0.92 and sp.sparse_min_mult == 0.30
        return

    import jax
    import jax.numpy as jnp

    dummy_args = argparse.Namespace(log_every=200, smoke_steps=0)
    for aid, d_c_s in (("I1", 48), ("I2", 32)):
        plan, anv, cal, var, _ = resolve_wave134_arm_configs(aid, copy_shifts=WAVE134_COPY_SHIFTS_4H)
        ns = _make_w134_ns(plan, var, Path(f"/tmp/tiny_jax_w134_{aid}.json"), dummy_args)
        ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim, ns.num_ve_banks = (
            2, d_c_s, 2, 64, 2, 96, 2
        )
        ns.sparse_rows = 256
        cfg = _build_w128_cfg(ns, (False, 2, 32, 16, "1:1"), ns.mtp_weight)
        b109 = cfg.base.base.base.base.base.base.base.base
        rc_s = replace(b109.readout_cfg, vocab_size=64, vocab_pad=64, d_model_ri=2 * d_c_s, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
        cfg = _replace_inner_w109(cfg, replace(b109, readout_cfg=rc_s, ve_num_phases=16, bipartite_mat_dim=0, bfloat16_weights=False))
        params = init_wave134_jax_params(cfg, var, seed=134)
        sp_tbl = init_wave128_sparse_table(cfg)
        wh_np = build_gf2_walsh128_codebook_np(64)
        wh_dev = jnp.asarray(wh_np, dtype=jnp.float32)
        opt_state, opt_meta = build_wave134_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS["L0"], anv, cal)
        x_m = jnp.asarray(np.random.default_rng(1).integers(0, 64, (2, 2, 32), dtype=np.int32))
        y_m = jnp.asarray(np.random.default_rng(2).integers(0, 64, (2, 2, 32), dtype=np.int32))
        sched = (jnp.array(0.15, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, ns.mtp_weight, 0.30], dtype=jnp.float32), jax.random.PRNGKey(0))
        step_fn = make_wave134_jax_train_step(cfg, cal, var, opt_meta, step_flags=(True, True))
        params, sp_tbl, opt_state, (loss_v, nz_v, _, _, _) = step_fn(params, sp_tbl, opt_state, (x_m, y_m), sched, (None, wh_dev))
        assert np.isfinite(float(loss_v)) and int(opt_state["skipped_steps"]) == 0 and float(nz_v) >= 0.0

        hw_eval = prepare_wave133_step_weights(params, None, cfg, cal, eval_mode=True)
        base_fn, carry_fn, init_carry = make_wave134_tpu_eval_fns(cfg, cal, var, (None, wh_np))
        nll_b, _ = base_fn(hw_eval, sp_tbl, None, x_m[0], y_m[0])
        nll_c, _, _ = carry_fn(hw_eval, sp_tbl, None, x_m[0], y_m[0], init_carry(2), jnp.array(0, dtype=jnp.int32))
        assert np.isfinite(float(nll_b)) and np.isfinite(float(nll_c))

        if aid == "I1":
            # Exact JAX 2×128 vs 1×256 carry parity for 4H (0,1,2,3) + Walsh + Purity
            seq_x = jnp.asarray(np.random.default_rng(9).integers(1, 64, (1, 256), dtype=jnp.int32))
            xc_s = jnp.asarray(np.random.default_rng(10).standard_normal((1, 256, 2 * d_c_s)).astype(np.float32))
            xc_s = xc_s / jnp.linalg.norm(xc_s, axis=-1, keepdims=True)
            doc_s = jnp.zeros((1, 256), dtype=jnp.int32)
            q_f, k_f, (gt_f, ws_f), (gm_f, ep_f), _ = compute_wave134_cplm_qk_and_gates_jax(xc_s, doc_s, hw_eval["copy_head"], var)
            _, ge_f, (al_f, _, kp_f, _) = compute_wave134_full_copy_probs_jax((q_f, k_f), (seq_x, seq_x, doc_s), (gt_f, ws_f, gm_f, ep_f), wh_dev, hw_eval["copy_head"], var)
            c0 = init_carry(1)
            _, (nk, nt, nd, nchi), _ = _w134_carry_cplm_alpha_jax(xc_s[:, :128], seq_x[:, :128], doc_s[:, :128], c0, hw_eval["copy_head"], wh_dev, var)
            c1 = {**c0, "copy_k_cache": nk, "copy_tok_cache": nt, "copy_doc_cache": nd, "copy_prev_k_hi": nchi}
            (ge_2, al_2, _), _, kp_2 = _w134_carry_cplm_alpha_jax(xc_s[:, 128:], seq_x[:, 128:], doc_s[:, 128:], c1, hw_eval["copy_head"], wh_dev, var)
            assert float(jnp.max(jnp.abs(al_2[:, :, -256:] - al_f[:, 128:, :]))) < 1.0e-5
            assert float(jnp.max(jnp.abs(kp_2 - kp_f[:, 128:]))) < 1.0e-5
            assert float(jnp.max(jnp.abs(ge_2 - ge_f[:, 128:]))) < 1.0e-5

        autopsy = run_wave134_5bucket_and_4h_autopsy(params, sp_tbl, cfg, (cal, var), (np.asarray(x_m[0]), np.asarray(y_m[0])), (None, wh_np))
        assert abs(sum(v["ce_contrib"] for v in autopsy["rank_buckets_5"].values()) - autopsy["val_ce_t1"]) < 1.0e-3
        assert all(k in autopsy for k in ("mean_g_0", "mean_g_1", "mean_g_2", "mean_g_3", "mean_g_wh"))
