"""Unit tests for Wave 146 (`U1` BornSharp isolation, `U2` 4H Canon-CPLM + Walsh-m4, `U3` Iso-HBM Non-Uniform L7 Rows)."""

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
from qdlblocks_jax.wave137_moe8_and_engram import (  # noqa: E402
    build_gf2_walsh128_codebook_np,
    compute_wave137_4order_sign_hashes_jax,
)
from qdlblocks_jax.wave144_g1mlp_engraml7_12l640 import resolve_wave144_engram4_dims  # noqa: E402
from qdlblocks_jax.wave145_fullproj_engram_and_suite import (  # noqa: E402
    Wave145Spec,
    build_wave145_jax_train_state,
    init_wave145_jax_params,
    prepare_wave145_step_weights,
)
from qdlblocks_jax.wave146_eval_and_autopsy import make_wave146_tpu_eval_fns  # noqa: E402
from qdlblocks_jax.wave146_nonuniform_engram import (  # noqa: E402
    WAVE146_NONUNIFORM_ROWS_13P3M,
    Wave146Spec,
    compute_wave146_4order_sign_hashes_jax,
    init_wave146_sparse_table,
    make_wave146_jax_train_step,
    probe_wave146_sparse_stats,
    resolve_wave146_sparse_row_counts,
)
from scripts.run_wave128_speedrun import _build_w128_cfg  # noqa: E402
from scripts.run_wave146_lock_suite import (  # noqa: E402
    WAVE146_T1_BASE_CE,
    WAVE146_T1_CARRY_CE,
    WAVE146_TARGET_STRAT_HT_EF,
    WAVE146_VALID_ARMS,
    _make_w146_ns,
    resolve_wave146_arm_configs,
    select_wave146_u2_arm,
    select_wave146_u3_arm,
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


def _tiny_w146_cfg() -> Wave128JaxModelConfig:
    plan, lr_s, _, _, _, _ = resolve_wave146_arm_configs("U1")
    ns = _make_w146_ns(plan, lr_s, argparse.Namespace(log_every=200, smoke_steps=0, out_dir=Path("/tmp")))
    ns.num_layers = 4
    ns.d_c = 36
    ns.n_heads = 2
    ns.attn_real_dim = 64
    ns.attn_complex_heads = 4
    ns.mlp_real_dim = 96
    ns.num_ve_banks = 2
    ns.sparse_rows = 256
    ns.sampled_neg_k = 32
    ns.block_q = 32
    ns.block_k = 32
    ns.mlp_qt_mode = "bf16"
    w128 = _build_w128_cfg(ns, (False, 2, 64, 16, "3:1"), 0.25)
    b109 = w128.base.base.base.base.base.base.base.base
    rc_s = replace(b109.readout_cfg, vocab_size=128, vocab_pad=128, d_model_ri=72, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
    ac_s = replace(b109.attn_cfg, use_pallas=False)
    return _replace_inner_w109(w128, replace(b109, readout_cfg=rc_s, attn_cfg=ac_s, ve_num_phases=16, bfloat16_weights=False, bos_token_id=127))


def test_wave146_gate_g4_static_purity() -> None:
    """Confirm Wave 146 modules contain zero forbidden Gate-G4 ops (`exp`/`softmax`/`relu`/`sqrt`/`complex64`)."""
    root = Path(__file__).resolve().parents[1]
    for rel in ("src/qdlblocks_jax/wave146_nonuniform_engram.py", "src/qdlblocks_jax/wave146_eval_and_autopsy.py"):
        src = (root / rel).read_text(encoding="utf-8")
        for tok in ("jnp.exp(", "jax.nn.softmax", "jax.nn.relu", "jnp.sqrt(", "jax.lax.sqrt(", "complex64"):
            assert tok not in src, f"Forbidden token {tok} found in {rel}"


def test_wave146_exact_iso_hbm_bytes_and_128_lane_alignment() -> None:
    """Verify bit-for-bit identical `20.4288 GB` BF16 sparse table bytes between uniform `13.3M` & non-uniform `U3`."""
    dims = resolve_wave144_engram4_dims(768)
    assert dims == (256, 128, 128, 256)
    rows_u = resolve_wave146_sparse_row_counts(13_300_000, False)
    rows_nu = resolve_wave146_sparse_row_counts(13_300_000, True)
    assert rows_nu == WAVE146_NONUNIFORM_ROWS_13P3M
    bytes_u = sum(r * w * 2 for r, w in zip(rows_u, dims))
    bytes_nu = sum(r * w * 2 for r, w in zip(rows_nu, dims))
    assert bytes_u == bytes_nu == 20_428_800_000, f"Byte mismatch: uniform={bytes_u}, nonuniform={bytes_nu}"


def test_wave146_nonuniform_hash_parity_and_zero_bos_leak() -> None:
    """Verify uniform bit-parity vs Wave 137, per-order row bounds, and exact `0.0` `<BOS>` leak on non-uniform hashes."""
    if not HAS_JAX:
        return
    rng = np.random.default_rng(1461)
    tok = rng.integers(0, 120, size=(2, 20), dtype=np.int32)
    tok[0, 10] = 127
    tok[1, 6] = 127
    docs = jnp.cumsum((jnp.asarray(tok) == 127).astype(jnp.int32), axis=1)

    hs_w137 = compute_wave137_4order_sign_hashes_jax(jnp.asarray(tok), docs, 256)
    hs_w146_u = compute_wave146_4order_sign_hashes_jax(jnp.asarray(tok), docs, (256, 256, 256, 256))
    for a, b in zip(hs_w137, hs_w146_u):
        assert np.array_equal(np.asarray(a), np.asarray(b))

    rows_nu = (128, 384, 512, 192)
    hs_nu = compute_wave146_4order_sign_hashes_jax(jnp.asarray(tok), docs, rows_nu)
    for i, r_max in enumerate(rows_nu):
        h_i, s_i = np.asarray(hs_nu[2 * i]), np.asarray(hs_nu[2 * i + 1])
        assert int(h_i.min()) >= 0 and int(h_i.max()) < r_max
        assert int(h_i[0, 10]) == 0 and float(s_i[0, 10]) == 0.0
        assert int(h_i[1, 6]) == 0 and float(s_i[1, 6]) == 0.0
    # Verify 4-gram cannot cross BOS even 2 tokens after BOS
    assert int(np.asarray(hs_nu[4])[0, 12]) == 0 and float(np.asarray(hs_nu[5])[0, 12]) == 0.0


def test_wave146_carry_kv_parity_all_three_arms() -> None:
    """Verify `< 2e-5` `2×16 == 1×32` `carry_kv` parity across `U1`, `U2_ON_U1`, and non-uniform `U3_ON_U2_U1`."""
    if not HAS_JAX:
        return
    cfg = _tiny_w146_cfg()
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    wh_np = build_gf2_walsh128_codebook_np(128)
    rng = np.random.default_rng(1469)
    x_full = rng.integers(0, 120, size=(2, 32), dtype=np.int32)
    x_full[0, 10] = 127
    x_full[1, 18] = 127
    y_full = rng.integers(0, 120, size=(2, 32), dtype=np.int32)

    cases = [
        ("U1", Wave146Spec(Wave145Spec(engram_mode="fullproj_3depth", cplm_num_heads=4, enable_canon_cplm=False, walsh_max_order=3, enable_g1_mlp=False, enable_born_sharpness=True), False)),
        ("U2_ON_U1", Wave146Spec(Wave145Spec(engram_mode="fullproj_3depth", cplm_num_heads=4, enable_canon_cplm=True, walsh_max_order=4, enable_g1_mlp=False, enable_born_sharpness=True), False)),
        ("U3_NONUNIF", Wave146Spec(Wave145Spec(engram_mode="fullproj_3depth", cplm_num_heads=4, enable_canon_cplm=True, walsh_max_order=4, enable_g1_mlp=False, enable_born_sharpness=True), True)),
    ]
    for label, sp146 in cases:
        params = init_wave145_jax_params(cfg, sp146.base, seed=146)
        for ck in ("canon_e0", "canon_e", "canon_e7"):
            params[ck] = jnp.asarray(rng.normal(0.0, 0.08, size=params[ck].shape).astype(np.float32))
        cp = dict(params["copy_head"])
        for ck in ("canon_cq", "canon_ck"):
            if ck in cp:
                cp[ck] = jnp.asarray(rng.normal(0.0, 0.08, size=cp[ck].shape).astype(np.float32))
        params["copy_head"] = cp
        ro = dict(params["readout"])
        ro["sharp_proj"] = {"weight": jnp.asarray(rng.normal(0.0, 0.2, size=ro["sharp_proj"]["weight"].shape).astype(np.float32))}
        ro["sharp_bias"] = jnp.array(0.5, dtype=jnp.float32)
        params["readout"] = ro
        blocks = dict(params["blocks"])
        for kb, blk in blocks.items():
            b2 = dict(blk)
            for ck in ("canon_a", "canon_c", "canon_bq", "canon_bk", "canon_bv", "canon_d"):
                b2[ck] = jnp.asarray(rng.normal(0.0, 0.06, size=b2[ck].shape).astype(np.float32))
            blocks[kb] = b2
        params["blocks"] = blocks

        sp_tbl = tuple(jnp.asarray(rng.normal(0.0, 0.05, size=t.shape).astype(np.float32)) for t in init_wave146_sparse_table(cfg, sp146.nonuniform_rows))
        hw = prepare_wave145_step_weights(params, None, cfg, calib, eval_mode=True)
        _, carry_fn, init_c = make_wave146_tpu_eval_fns(cfg, calib, sp146, (None, wh_np))

        nll_1, hits_1, _, _, _ = carry_fn(hw, sp_tbl, None, jnp.asarray(x_full), jnp.asarray(y_full), init_c(2), jnp.int32(0))
        c0 = init_c(2)
        nll_a, hits_a, _, _, c1 = carry_fn(hw, sp_tbl, None, jnp.asarray(x_full[:, :16]), jnp.asarray(y_full[:, :16]), c0, jnp.int32(0))
        nll_b, hits_b, _, _, _ = carry_fn(hw, sp_tbl, None, jnp.asarray(x_full[:, 16:]), jnp.asarray(y_full[:, 16:]), c1, jnp.int32(16))

        diff = abs(float(nll_1) - float(nll_a + nll_b)) / float(y_full.size)
        assert diff < 2.0e-5, f"{label} carry_kv parity diff={diff:.2e}"
        assert int(hits_1) == int(hits_a + hits_b), f"{label} carry_kv top1 hits mismatch"


def test_wave146_donated_step_and_touched_row_stats() -> None:
    """Verify finite donated step on non-uniform `U3` and exact `probe_wave146_sparse_stats` touch fractions."""
    if not HAS_JAX:
        return
    cfg = _tiny_w146_cfg()
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    wh_dev = jnp.asarray(build_gf2_walsh128_codebook_np(128), dtype=jnp.float32)
    rng = np.random.default_rng(46)
    xm = jnp.asarray(rng.integers(0, 120, size=(2, 2, 16), dtype=np.int32))
    ym = jnp.asarray(rng.integers(0, 120, size=(2, 2, 16), dtype=np.int32))
    sched = (jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.25, 1.0], dtype=jnp.float32), jax.random.PRNGKey(146))

    sp146 = Wave146Spec(Wave145Spec(engram_mode="fullproj_3depth", cplm_num_heads=4, enable_canon_cplm=True, walsh_max_order=4, enable_g1_mlp=False, enable_born_sharpness=True), True)
    pv = init_wave145_jax_params(cfg, sp146.base, seed=146)
    sp_tbl = init_wave146_sparse_table(cfg, True)
    assert [int(t.shape[0]) for t in sp_tbl] == [128, 384, 512, 192]
    opt_st, ometa = build_wave145_jax_train_state(pv, cfg, WAVE129_STAGE1_ARMS["L0"], Wave130Anvil2Spec(), calib, sp146.base)
    step_fn = make_wave146_jax_train_step(cfg, calib, sp146, ometa, step_flags=(True, True))
    _, sp_out, st_out, (loss_v, nz_v, _, _, _, diag18) = step_fn(pv, sp_tbl, opt_st, (xm, ym), sched, (None, wh_dev))
    assert np.isfinite(float(loss_v)) and float(loss_v) > 0.0
    assert int(st_out["skipped_steps"]) == 0
    assert float(nz_v) > 0.0 and tuple(diag18.shape) == (18,)
    stats = probe_wave146_sparse_stats(sp_out)
    for nm in ("bi_canon", "tri", "4g", "skip_canon"):
        assert 0.0 < float(stats[f"touched_row_frac_{nm}"]) <= 1.0
        assert float(stats[f"sp_rms_{nm}"]) > 0.0


def test_wave146_flop_budgets_and_auto_selectors() -> None:
    """Confirm all 8 Wave 146 arms land inside `0.2250 +/- 0.002` Strat-HT EF & verify `Auto-U2` / `Auto-U3` selectors."""
    for aid in WAVE146_VALID_ARMS:
        plan, _, _, _, _, f_info = resolve_wave146_arm_configs(aid)
        ef_s = float(plan.target_tokens) * float(f_info["exact_strat_ht_flops_per_tok"]) / 1.0e18
        assert abs(ef_s - WAVE146_TARGET_STRAT_HT_EF) <= 0.002, f"{aid} Strat-HT EF={ef_s:.4f}"

    def _mk(base_ce: float, carry_ce: float) -> dict[str, Any]:
        return {"official_10m_baseline": {"ce": base_ce}, "official_10m_carry_kv": {"ce": carry_ce}}

    u1_win = _mk(WAVE146_T1_BASE_CE - 0.0030, WAVE146_T1_CARRY_CE - 0.0025)
    u1_tie = _mk(WAVE146_T1_BASE_CE - 0.0005, WAVE146_T1_CARRY_CE - 0.0005)
    u1_reg = _mk(WAVE146_T1_BASE_CE - 0.0030, WAVE146_T1_CARRY_CE + 0.0020)
    assert select_wave146_u2_arm(u1_win)[0] == "U2_ON_U1"
    assert select_wave146_u2_arm(u1_tie)[0] == "U2_ON_T1"
    assert select_wave146_u2_arm(u1_reg)[0] == "U2_ON_T1"

    u2_best = _mk(WAVE146_T1_BASE_CE - 0.0045, WAVE146_T1_CARRY_CE - 0.0040)
    assert select_wave146_u3_arm(u1_win, u2_best, "U2_ON_U1")[0] == "U3_ON_U2_U1"
    assert select_wave146_u3_arm(u1_win, u1_tie, "U2_ON_U1")[0] == "U3_ON_U1"
    assert select_wave146_u3_arm(u1_tie, u1_tie, "U2_ON_T1")[0] == "U3_ON_T3B"
