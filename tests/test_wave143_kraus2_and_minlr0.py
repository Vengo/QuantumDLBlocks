"""Unit tests for Wave 143 (`min_lr=0`, `K=2` Kraus Born Readout, `G1-MLP` fallback, & `CWD 3.5x/0.04`)."""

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

from qdlblocks_jax.wave103_pallas_kernels import (  # noqa: E402
    HAS_JAX,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_SAFE_DIV_FLOOR,
    Wave103ReadoutKernelConfig,
)
from qdlblocks_jax.wave109_pallas_model import Wave109JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave109_schedules import Wave109ScheduleConfig  # noqa: E402
from qdlblocks_jax.wave116_schedules import Wave116ScheduleConfig, compute_wave116_lr_mult  # noqa: E402
from qdlblocks_jax.wave128_speedrun_model import Wave128JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave129_lr_and_sign_sparse import WAVE129_STAGE1_ARMS  # noqa: E402
from qdlblocks_jax.wave130_anvil2_and_calibration import Wave130Anvil2Spec, Wave130CalibSpec  # noqa: E402
from qdlblocks_jax.wave131_cplm_and_stratified_ht import (  # noqa: E402
    _s2_per_tok_fwd_core,
    build_stratified_ht_candidates_jax,
)
from qdlblocks_jax.wave134_4h_cplm_and_flops import compute_wave134_sparse_lr_mult  # noqa: E402
from qdlblocks_jax.wave137_moe8_and_engram import build_gf2_walsh128_codebook_np  # noqa: E402
from qdlblocks_jax.wave140_canon_and_dual_engram import init_wave140_sparse_table  # noqa: E402
from qdlblocks_jax.wave143_eval_and_autopsy import make_wave143_tpu_eval_fns  # noqa: E402
from qdlblocks_jax.wave143_kraus2_and_minlr0 import (  # noqa: E402
    WAVE143_ANVIL_WD_MULT_3P5X,
    WAVE143_VOCAB_WD_0P04,
    Wave143Spec,
    _kraus2_per_tok_fwd_core,
    _w143_kraus2_per_tok_vjp,
    build_wave143_jax_train_state,
    compute_wave143_kraus2_probs_chunk_jax,
    init_wave143_jax_params,
    make_wave143_jax_train_step,
    partition_wave143_jax_params,
    prepare_wave143_step_weights,
    resolve_wave143_adamw_leaf_wd,
)
from scripts.run_wave128_speedrun import _build_w128_cfg  # noqa: E402
from scripts.run_wave143_minlr0_kraus2_suite import (  # noqa: E402
    WAVE143_TARGET_STRAT_HT_EF,
    _make_w143_ns,
    resolve_wave143_arm_configs,
    select_wave143_r2_arm,
    select_wave143_r3_arm,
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


def _tiny_w143_cfg(num_layers: int = 4) -> Wave128JaxModelConfig:
    plan, lr_s, _, _, sp, _ = resolve_wave143_arm_configs("R1")
    ns = _make_w143_ns(plan, sp, lr_s, argparse.Namespace(log_every=200, smoke_steps=0, out_dir=Path("/tmp")))
    ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim, ns.num_ve_banks = (
        int(num_layers), 36, 2, 64, 4, 96, 2,
    )
    ns.sparse_rows, ns.sampled_neg_k, ns.block_q, ns.block_k, ns.mlp_qt_mode = 256, 32, 32, 32, "bf16"
    w128 = _build_w128_cfg(ns, (False, 2, 64, 16, "3:1"), 0.25)
    b109 = w128.base.base.base.base.base.base.base.base
    rc_s = replace(b109.readout_cfg, vocab_size=128, vocab_pad=128, d_model_ri=72, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
    ac_s = replace(b109.attn_cfg, use_pallas=False)
    return _replace_inner_w109(w128, replace(b109, readout_cfg=rc_s, attn_cfg=ac_s, ve_num_phases=16, bfloat16_weights=False, bos_token_id=127))


def test_wave143_gate_g4_static_purity() -> None:
    """Confirm Wave 143 modules contain zero forbidden Gate-G4 ops (`exp`/`softmax`/`relu`/`sqrt`)."""
    root = Path(__file__).resolve().parents[1]
    for rel in ("src/qdlblocks_jax/wave143_kraus2_and_minlr0.py", "src/qdlblocks_jax/wave143_eval_and_autopsy.py"):
        src = (root / rel).read_text(encoding="utf-8")
        for tok in ("jnp.exp(", "jax.nn.softmax", "jax.nn.relu", "jnp.sqrt(", "jax.lax.sqrt("):
            assert tok not in src, f"Forbidden op {tok} found in {rel}"


def test_wave143_kraus2_vjp_exact_k1_reduction_and_ht_unbiased() -> None:
    """Verify `K=2` Kraus: (1) `alpha=(1,0)` == `K=1`, (2) Rule-9 VJP == `jax.grad`, (3) Stratified-HT `E[Z_hat]==Z_full`."""
    if not HAS_JAX:
        return
    rng = np.random.default_rng(143)
    c_sz, v_sz, d_ri = 8, 96, 16
    z1 = jnp.asarray(rng.normal(0.0, 0.25, size=(c_sz, d_ri)).astype(np.float32))
    z2 = jnp.asarray(rng.normal(0.0, 0.25, size=(c_sz, d_ri)).astype(np.float32))
    al = jnp.asarray(np.stack([np.full(c_sz, 0.72), np.full(c_sz, 0.28)], axis=-1).astype(np.float32))
    al_k1 = jnp.asarray(np.stack([np.ones(c_sz), np.zeros(c_sz)], axis=-1).astype(np.float32))
    w_eff = jnp.asarray(rng.normal(0.0, 0.25, size=(v_sz, d_ri)).astype(np.float32))
    w_pos = jnp.asarray(rng.uniform(0.5, 2.0, size=(v_sz,)).astype(np.float32))
    s_c = jnp.asarray(rng.uniform(8.0, 14.0, size=(c_sz,)).astype(np.float32))
    d_c = jnp.asarray(rng.uniform(-0.2, 0.2, size=(c_sz,)).astype(np.float32))
    gam = jnp.array(1.5, dtype=jnp.float32)
    yc = jnp.asarray(rng.integers(0, v_sz, size=(c_sz,), dtype=np.int32))
    kcfg = Wave103ReadoutKernelConfig(
        chunk_tokens=c_sz, block_v=32, use_pallas_readout=False, safe_div_floor=WAVE103_SAFE_DIV_FLOOR,
        neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF, ramp_eps=WAVE103_HOMODYNE_RAMP_EPS, born_floor=WAVE103_HOMODYNE_FLOOR,
    )
    meta = (v_sz, v_sz, kcfg)

    # 1. Exact alpha=(1, 0) reduction to K=1 flat_homodyne & eval prob parity
    nll_k2_pure, p_k2_pure = _kraus2_per_tok_fwd_core((z1, z2, al_k1), (w_eff, w_pos), (s_c, d_c, gam), yc, meta)
    nll_k1, p_k1 = _s2_per_tok_fwd_core(z1, w_eff, w_pos, (s_c, d_c, gam), yc, meta)
    assert float(jnp.max(jnp.abs(nll_k2_pure - nll_k1))) < 1.0e-5
    assert float(jnp.max(jnp.abs(p_k2_pure - p_k1))) < 1.0e-5

    ro_h = {"w_eff": w_eff, "w_pos": w_pos, "gamma_coinc": gam}
    p_mat = compute_wave143_kraus2_probs_chunk_jax((z1, z2, al), (s_c, d_c), ro_h, v_sz, WAVE103_HOMODYNE_FLOOR)
    nll_k2, p_k2 = _kraus2_per_tok_fwd_core((z1, z2, al), (w_eff, w_pos), (s_c, d_c, gam), yc, meta)
    assert float(jnp.max(jnp.abs(p_mat[jnp.arange(c_sz), yc] - p_k2))) < 1.0e-5
    assert float(jnp.max(jnp.abs(-jnp.log(p_mat[jnp.arange(c_sz), yc]) - nll_k2))) < 1.0e-5

    # 2. Exact Rule-9 custom-VJP vs jax.grad across ALL 8 differentiated inputs
    def _loss_vjp(zp: tuple, wp: tuple, ct: tuple) -> Any:
        return jnp.mean(_w143_kraus2_per_tok_vjp(zp, wp, ct, yc, meta)[0])

    def _loss_ref(zp: tuple, wp: tuple, ct: tuple) -> Any:
        return jnp.mean(_kraus2_per_tok_fwd_core(zp, wp, ct, yc, meta)[0])

    g_vjp = jax.grad(_loss_vjp, argnums=(0, 1, 2))((z1, z2, al), (w_eff, w_pos), (s_c, d_c, gam))
    g_ref = jax.grad(_loss_ref, argnums=(0, 1, 2))((z1, z2, al), (w_eff, w_pos), (s_c, d_c, gam))
    for a, b in zip(jax.tree_util.tree_leaves(g_vjp), jax.tree_util.tree_leaves(g_ref)):
        rel = float(jnp.max(jnp.abs(a - b)) / jnp.maximum(jnp.max(jnp.abs(b)), 1.0e-6))
        assert rel < 1.0e-4, f"Kraus K=2 VJP grad mismatch rel={rel:.2e}"

    # 3. Monte-Carlo Stratified-HT unbiasedness: E[Z_hat] == Z_full for K=2 linear Born mixture
    # Compute exact unnormalized target intensity i_y and Z_full = i_y / p_k2
    z_full_exact = np.asarray(1.0 / p_k2, dtype=np.float64)
    z_hat_acc = np.zeros((c_sz,), dtype=np.float64)
    n_mc = 160
    for mi in range(n_mc):
        c_ids, ht_m, loc_t, _ = build_stratified_ht_candidates_jax(yc, w_pos, jax.random.PRNGKey(1000 + mi), v_sz, (48, 16))
        _, p_s = _kraus2_per_tok_fwd_core((z1, z2, al), (w_eff[c_ids], w_pos[c_ids] * ht_m), (s_c, d_c, gam), loc_t, (48, v_sz, kcfg))
        z_hat_acc += np.asarray(1.0 / p_s, dtype=np.float64)
    rel_bias = float(np.mean(np.abs((z_hat_acc / float(n_mc)) - z_full_exact) / z_full_exact))
    assert rel_bias < 0.02, f"Stratified-HT K=2 mean relative bias too high: {rel_bias:.4f}"


def test_wave143_minlr0_decoupled_sparse_and_split_wd_scoping() -> None:
    """Verify `min_lr=0.00` dense + `0.30` sparse floor, split `vocab_wd`/`phase_wd`, & `U_2 -> complex_unitary`."""
    sc_base = Wave109ScheduleConfig(schedule_mode="wsd_ramp", wsd_cooldown_frac=0.65, min_lr_ratio=0.0, warmup_frac=0.02)
    w116 = Wave116ScheduleConfig(base=sc_base, decay_shape="linear", lr_scale_mode="coupled")
    lr_end = compute_wave116_lr_mult(946_000_000, 946_000_000, w116)
    sp_end = compute_wave134_sparse_lr_mult(946_000_000, 946_000_000, lr_end, 0.02, 0.30)
    assert lr_end == 0.0 and sp_end == 0.30

    cfg = _tiny_w143_cfg(num_layers=4)
    sp = Wave143Spec(kraus_k=2, enable_g1_mlp=True, anvil_wd_mult=WAVE143_ANVIL_WD_MULT_3P5X, vocab_wd=WAVE143_VOCAB_WD_0P04, phase_wd=0.02)
    params = init_wave143_jax_params(cfg, sp, seed=143)
    bkts = partition_wave143_jax_params(params, cfg)
    assert bkts["kraus_head.u2_unitary.weight_re"] == "complex_unitary_re"
    assert bkts["kraus_head.u2_unitary.weight_im"] == "complex_unitary_im"
    assert bkts["kraus_head.mix_w"] == "sparse_gate_proj"
    assert bkts["kraus_head.mix_b"] == "sparse_gate_proj"
    assert bkts["blocks.0.g1_mlp.w1"] == "sparse_gate_proj"
    opt_meta = {"vocab_wd": 0.04, "phase_wd": 0.02}
    assert resolve_wave143_adamw_leaf_wd("readout.w_vocab", opt_meta) == 0.04
    assert resolve_wave143_adamw_leaf_wd("read_in.fat_readin.phase_table.phase_fp32", opt_meta) == 0.02
    assert resolve_wave143_adamw_leaf_wd("ve_banks.0.phase_table.phase_fp32", opt_meta) == 0.02
    for z_leaf in ("psi0_highway.theta_x0", "kraus_head.mix_w", "blocks.0.g1_mlp.w1", "blocks.0.canon_a"):
        assert resolve_wave143_adamw_leaf_wd(z_leaf, opt_meta) == 0.0


def test_wave143_auto_inheritance_and_ef_budgets() -> None:
    """Verify exact `0.2250 +/- 0.002` Strat-HT EF across all Wave 143 arms & `R2`/`R3` auto-inheritance."""
    for aid in ("R1", "R2_K2_MIN0", "R2_K2_MIN10", "R2_FB_MIN0", "R3_BASE_MIN0", "R3_K2_MIN0", "R3_FB_MIN10"):
        pl, _, _, _, _, fi = resolve_wave143_arm_configs(aid)
        ef_s = float(fi["exact_strat_ht_flops_per_tok"]) * float(pl.target_tokens) / 1.0e18
        assert abs(ef_s - WAVE143_TARGET_STRAT_HT_EF) <= 0.002, f"{aid} StratHT EF={ef_s:.4f}"

    r1_win = {"official_10m_baseline": {"ce": 3.3500}, "official_10m_carry_kv": {"ce": 3.3100}}
    r1_tie = {"official_10m_baseline": {"ce": 3.3555}, "official_10m_carry_kv": {"ce": 3.3155}}
    r2_win = {"official_10m_baseline": {"ce": 3.3460}, "official_10m_carry_kv": {"ce": 3.3060}}
    r2_tie = {"official_10m_baseline": {"ce": 3.3510}, "official_10m_carry_kv": {"ce": 3.3110}}

    a2, w1, m2, _ = select_wave143_r2_arm(r1_win, True)
    assert (a2, w1, m2) == ("R2_K2_MIN0", True, "K2")
    assert select_wave143_r3_arm(r1_win, r2_win, True, "K2")[0] == "R3_K2_MIN0"
    assert select_wave143_r3_arm(r1_win, r2_tie, True, "K2")[0] == "R3_BASE_MIN0"

    a2_fb, w1_b, m2_fb, _ = select_wave143_r2_arm(r1_tie, False)
    assert (a2_fb, w1_b, m2_fb) == ("R2_FB_MIN10", False, "FB")
    assert select_wave143_r3_arm(r1_tie, r2_win, False, "FB")[0] == "R3_FB_MIN10"


@pytest.mark.parametrize(
    "arm_cfg",
    [
        (1, False, 2.5, 0.02),
        (2, False, 2.5, 0.02),
        (1, True, 2.5, 0.02),
        (2, False, 3.5, 0.04),
    ],
)
def test_wave143_carry_kv_parity_and_donated_train_step(arm_cfg: tuple[int, bool, float, float]) -> None:
    """Verify `< 2e-5` FP32 `2x32` vs `1x64` `carry_kv` parity & 1 finite donated-buffer train step across `R1/R2/R2_FB/R3`."""
    kk, g1m, awd, vwd = arm_cfg
    cfg = _tiny_w143_cfg(num_layers=4)
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    anvil = Wave130Anvil2Spec(muon_variant="anvil2")
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    spec = Wave143Spec(kraus_k=kk, enable_g1_mlp=g1m, g1_mlp_rank=8, anvil_wd_mult=awd, vocab_wd=vwd, phase_wd=0.02)

    params = init_wave143_jax_params(cfg, spec, seed=143)
    sp_tbl = init_wave140_sparse_table(cfg, spec.to_w142_spec().to_w141_spec().to_w140_spec())
    if not HAS_JAX:
        return

    rng = np.random.default_rng(143)
    params["canon_e"] = jnp.asarray(rng.normal(0.0, 0.12, size=params["canon_e"].shape).astype(np.float32))
    params["canon_e0"] = jnp.asarray(rng.normal(0.0, 0.12, size=params["canon_e0"].shape).astype(np.float32))
    if kk == 2:
        params["kraus_head"]["mix_w"] = jnp.asarray(rng.normal(0.0, 0.1, size=params["kraus_head"]["mix_w"].shape).astype(np.float32))
    for idx_l in range(4):
        blk = params["blocks"][str(idx_l)]
        for ck in ("canon_a", "canon_bq", "canon_bk", "canon_bv", "canon_c", "canon_d"):
            blk[ck] = jnp.asarray(rng.normal(0.0, 0.12, size=blk[ck].shape).astype(np.float32))
        blk["g1_gate"]["w2"] = jnp.asarray(rng.normal(0.0, 0.1, size=blk["g1_gate"]["w2"].shape).astype(np.float32))
        if g1m:
            blk["g1_mlp"]["w2"] = jnp.asarray(rng.normal(0.0, 0.1, size=blk["g1_mlp"]["w2"].shape).astype(np.float32))

    sp_tbl = tuple(jnp.asarray(rng.normal(0.0, 0.2, size=t.shape).astype(np.float32)) for t in sp_tbl)
    xb = jnp.asarray(rng.integers(0, 126, size=(2, 64), dtype=np.int32))
    yb = jnp.asarray(rng.integers(0, 126, size=(2, 64), dtype=np.int32))
    wh_np = build_gf2_walsh128_codebook_np(128)
    _, carry_fn, init_carry = make_wave143_tpu_eval_fns(cfg, calib, spec, (None, wh_np))
    hw = prepare_wave143_step_weights(params, None, cfg, calib, eval_mode=True)
    nll_1, _, _, _, _ = carry_fn(hw, sp_tbl, None, xb, yb, init_carry(2), jnp.array(0, dtype=jnp.int32))
    c_a = init_carry(2)
    nll_a, _, _, _, c_a = carry_fn(hw, sp_tbl, None, xb[:, :32], yb[:, :32], c_a, jnp.array(0, dtype=jnp.int32))
    nll_b, _, _, _, _ = carry_fn(hw, sp_tbl, None, xb[:, 32:], yb[:, 32:], c_a, jnp.array(32, dtype=jnp.int32))
    assert abs((float(nll_a) + float(nll_b)) - float(nll_1)) / 128.0 < 2.0e-5

    opt_state, opt_meta = build_wave143_jax_train_state(params, cfg, lr_spec, anvil, calib, spec, muon_wd=0.01)
    step_fn = make_wave143_jax_train_step(cfg, calib, spec, opt_meta, step_flags=(True, True))
    sc = (jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.25, 1.0], dtype=jnp.float32), jax.random.PRNGKey(143))
    params, sp_tbl, opt_state, out = step_fn(params, sp_tbl, opt_state, (xb[None, ...], yb[None, ...]), sc, (None, jnp.asarray(wh_np, dtype=jnp.float32)))
    assert np.isfinite(float(out[0]))
    assert int(opt_state["skipped_steps"]) == 0
    assert int(out[5].shape[0]) == 16
