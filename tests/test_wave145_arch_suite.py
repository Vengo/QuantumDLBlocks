"""Unit tests for Wave 145 (`T1` 3-Depth Engram, `T2` 8H Canon-CPLM + Walsh-m4, `T3` Sharpness & Auto-Branch)."""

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

from qdlblocks_jax.wave103_pallas_kernels import (  # noqa: E402
    HAS_JAX,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_HOMODYNE_UP_SWITCH,
    WAVE103_SAFE_DIV_FLOOR,
    Wave103ReadoutKernelConfig,
)
from qdlblocks_jax.wave109_pallas_model import Wave109JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave128_speedrun_model import Wave128JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave129_lr_and_sign_sparse import WAVE129_STAGE1_ARMS  # noqa: E402
from qdlblocks_jax.wave130_anvil2_and_calibration import Wave130Anvil2Spec, Wave130CalibSpec  # noqa: E402
from qdlblocks_jax.wave131_cplm_and_stratified_ht import build_stratified_ht_candidates_jax  # noqa: E402
from qdlblocks_jax.wave137_moe8_and_engram import build_gf2_walsh128_codebook_np  # noqa: E402
from qdlblocks_jax.wave143_kraus2_and_minlr0 import resolve_wave143_adamw_leaf_wd  # noqa: E402
from qdlblocks_jax.wave144_g1mlp_engraml7_12l640 import init_wave144_sparse_table  # noqa: E402
from qdlblocks_jax.wave145_cplm8_and_sharp_born import (  # noqa: E402
    _w145_sharp_per_tok_fwd_core,
    _w145_sharp_per_tok_vjp,
    _w145_sharp_prep,
    compute_walsh_exact_id_m4_alpha_jax,
    compute_wave145_cplm_qk_and_gates_jax,
)
from qdlblocks_jax.wave145_eval_and_autopsy import make_wave145_tpu_eval_fns  # noqa: E402
from qdlblocks_jax.wave145_fullproj_engram_and_suite import (  # noqa: E402
    Wave145Spec,
    build_wave145_jax_train_state,
    forward_trunk_w145_jax,
    init_wave145_jax_params,
    make_wave145_jax_train_step,
    partition_wave145_jax_params,
    prepare_wave145_step_weights,
    wave145_forward_blended_loss_from_sp_sum,
)
from scripts.run_wave128_speedrun import _build_w128_cfg  # noqa: E402
from scripts.run_wave145_arch_suite import (  # noqa: E402
    WAVE145_S2_BASE_CE,
    WAVE145_S2_CARRY_CE,
    WAVE145_TARGET_STRAT_HT_EF,
    WAVE145_VALID_ARMS,
    _make_w145_ns,
    resolve_wave145_arm_configs,
    select_wave145_t3_arm,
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


def _tiny_w145_cfg() -> Wave128JaxModelConfig:
    plan, lr_s, _, _, _, _ = resolve_wave145_arm_configs("T1")
    ns = _make_w145_ns(plan, lr_s, argparse.Namespace(log_every=200, smoke_steps=0, out_dir=Path("/tmp")))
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


def test_wave145_gate_g4_static_purity() -> None:
    """Confirm Wave 145 modules contain zero forbidden Gate-G4 ops (`exp`/`softmax`/`relu`/`sqrt`/`complex64`)."""
    root = Path(__file__).resolve().parents[1]
    rels = (
        "src/qdlblocks_jax/wave145_cplm8_and_sharp_born.py",
        "src/qdlblocks_jax/wave145_fullproj_engram_and_suite.py",
        "src/qdlblocks_jax/wave145_eval_and_autopsy.py",
    )
    for rel in rels:
        src = (root / rel).read_text(encoding="utf-8")
        for tok in ("jnp.exp(", "jax.nn.softmax", "jax.nn.relu", "jnp.sqrt(", "jax.lax.sqrt(", "complex64"):
            assert tok not in src, f"Forbidden token {tok} found in {rel}"


def test_wave145_t1_step0_identity_and_all4_table_step1_grads() -> None:
    """Verify `T1` Step-0 identity vs `S2` AND non-zero Step-1 gradients into ALL 4 sparse tables via `W_e0/e2/e7`."""
    if not HAS_JAX:
        return
    cfg = _tiny_w145_cfg()
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    sp_s2 = Wave145Spec(engram_mode="s2_l7_4g")
    sp_t1 = Wave145Spec(engram_mode="fullproj_3depth")
    p_s2 = init_wave145_jax_params(cfg, sp_s2, seed=145)
    p_t1 = init_wave145_jax_params(cfg, sp_t1, seed=145)

    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.integers(0, 120, size=(2, 16), dtype=np.int32))
    y = jnp.asarray(rng.integers(0, 120, size=(2, 16), dtype=np.int32))
    sp_zero = jnp.zeros((2, 16, 72), dtype=jnp.float32)

    _, xc_s2, _, _, _ = forward_trunk_w145_jax(prepare_wave145_step_weights(p_s2, None, cfg, calib, eval_mode=True), sp_zero, x, cfg, sp_s2, True)
    _, xc_t1, _, _, _ = forward_trunk_w145_jax(prepare_wave145_step_weights(p_t1, None, cfg, calib, eval_mode=True), sp_zero, x, cfg, sp_t1, True)
    assert float(jnp.max(jnp.abs(xc_t1 - xc_s2))) < 1.0e-5

    wh_b = jnp.asarray(build_gf2_walsh128_codebook_np(128), dtype=jnp.float32)
    hw_t1 = prepare_wave145_step_weights(p_t1, None, cfg, calib, eval_mode=False)

    def _loss_sp(sp_in: Any) -> Any:
        loss_v, _ = wave145_forward_blended_loss_from_sp_sum(
            hw_t1, sp_in, (x, y), wh_b, cfg, (calib, sp_t1), (False, False, False), (None, jax.random.PRNGKey(1))
        )
        return loss_v

    g_sp = jax.grad(_loss_sp)(sp_zero)
    for name, a, b in (("bi", 0, 18), ("tri", 18, 36), ("4g", 36, 54), ("skip", 54, 72)):
        gn = float(jnp.linalg.norm(g_sp[..., a:b]))
        assert gn > 1.0e-5, f"T1 order {name} received zero Step-1 gradient (norm={gn})"


def test_wave145_zero_bos_leakage_canon_cplm_and_walsh_m4() -> None:
    """Verify exact `0.0` `<BOS>` leakage on `Canon-Cq`, `Canon-Ck`, and `Walsh-128 m4` (`m1..m4`)."""
    if not HAS_JAX:
        return
    cfg = _tiny_w145_cfg()
    sp_t2 = Wave145Spec(cplm_num_heads=8, enable_canon_cplm=True, walsh_max_order=4)
    params = init_wave145_jax_params(cfg, sp_t2, seed=145)
    rng = np.random.default_rng(1451)
    cp = dict(params["copy_head"])
    cp["canon_cq"] = jnp.asarray(rng.normal(0.0, 0.25, size=cp["canon_cq"].shape).astype(np.float32))
    cp["canon_ck"] = jnp.asarray(rng.normal(0.0, 0.25, size=cp["canon_ck"].shape).astype(np.float32))

    # Two sequences identical AFTER BOS at index 8, completely different BEFORE index 8
    xc_a = rng.normal(0.0, 1.0, size=(1, 16, 72)).astype(np.float32)
    xc_b = xc_a.copy()
    xc_b[:, :8, :] = rng.normal(0.0, 1.0, size=(1, 8, 72)).astype(np.float32)
    docs = jnp.asarray([[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=jnp.int32)
    qa, ka, _, _, _ = compute_wave145_cplm_qk_and_gates_jax(jnp.asarray(xc_a), docs, cp, sp_t2.copy_shifts)
    qb, kb, _, _, _ = compute_wave145_cplm_qk_and_gates_jax(jnp.asarray(xc_b), docs, cp, sp_t2.copy_shifts)
    assert float(jnp.max(jnp.abs(qa[:, 8:] - qb[:, 8:]))) == 0.0, "Canon-Cq leaked across <BOS>!"
    assert float(jnp.max(jnp.abs(ka[:, 8:] - kb[:, 8:]))) == 0.0, "Canon-Ck leaked across <BOS>!"

    # Walsh-m4: modify pre-BOS tokens [0..7] -> post-BOS alpha_wh[:, 8:, 8:] must be bit-identical
    tok_a = np.array([[5, 6, 7, 8, 9, 10, 11, 12, 127, 20, 21, 22, 23, 20, 21, 22]], dtype=np.int32)
    tok_b = tok_a.copy()
    tok_b[0, :8] = np.array([99, 98, 97, 20, 21, 22, 23, 96], dtype=np.int32)
    t_idx = jnp.arange(16, dtype=jnp.int32)
    valid = (t_idx[None, :] < t_idx[:, None])[None, :, :] & (docs[:, :, None] == docs[:, None, :])
    wh_b = jnp.asarray(build_gf2_walsh128_codebook_np(128), dtype=jnp.float32)
    al_a = compute_walsh_exact_id_m4_alpha_jax((jnp.asarray(tok_a), docs), (jnp.asarray(tok_a), docs), valid, wh_b, cp, None)
    al_b = compute_walsh_exact_id_m4_alpha_jax((jnp.asarray(tok_b), docs), (jnp.asarray(tok_b), docs), valid, wh_b, cp, None)
    assert float(jnp.max(jnp.abs(al_a[:, 8:, 8:] - al_b[:, 8:, 8:]))) == 0.0, "Walsh-m4 leaked across <BOS>!"
    assert float(jnp.max(jnp.abs(al_a[:, 8:, :8]))) == 0.0, "Walsh-m4 attended to pre-BOS tokens!"


def test_wave145_sharp_born_vjp_exact_and_strat_ht_unbiased() -> None:
    """Verify exact single-pass `custom_vjp` gradient parity (`< 1e-4`) AND unbiased Stratified-HT `E[Z_hat]==Z_full`."""
    if not HAS_JAX:
        return
    rng = np.random.default_rng(1452)
    c_n, d_ri, v_sz = 16, 32, 96
    zc = jnp.asarray(rng.normal(0.0, 0.25, size=(c_n, d_ri)).astype(np.float32))
    w_eff = jnp.asarray(rng.normal(0.0, 0.25, size=(v_sz, d_ri)).astype(np.float32))
    w_eff = w_eff / jnp.linalg.norm(w_eff, axis=-1, keepdims=True)
    w_pos = jnp.asarray(rng.uniform(0.2, 3.0, size=(v_sz,)).astype(np.float32))
    s_1d = jnp.asarray(rng.uniform(6.0, 12.0, size=(c_n,)).astype(np.float32))
    d_1d = jnp.asarray(rng.uniform(-0.5, 0.5, size=(c_n,)).astype(np.float32))
    gam_c = jnp.array(0.35, dtype=jnp.float32)
    g_tok = jnp.asarray(rng.uniform(0.3, 3.2, size=(c_n,)).astype(np.float32))
    yc = jnp.asarray(rng.integers(0, v_sz, size=(c_n,), dtype=np.int32))
    w_loss = jnp.asarray(rng.uniform(0.5, 1.5, size=(c_n,)).astype(np.float32))
    kcfg = Wave103ReadoutKernelConfig(
        chunk_tokens=c_n, block_v=32, use_pallas_readout=False, safe_div_floor=WAVE103_SAFE_DIV_FLOOR,
        neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF, up_switch=WAVE103_HOMODYNE_UP_SWITCH,
        ramp_eps=WAVE103_HOMODYNE_RAMP_EPS, born_floor=WAVE103_HOMODYNE_FLOOR,
    )
    meta = (v_sz, v_sz, kcfg)

    def _f_ref(z: Any, w: Any, wp: Any, s: Any, d: Any, gc: Any, gt: Any) -> Any:
        nll, _ = _w145_sharp_per_tok_fwd_core(z, w, wp, (s, d, gc, gt), yc, meta)
        return jnp.sum(w_loss * nll)

    def _f_vjp(z: Any, w: Any, wp: Any, s: Any, d: Any, gc: Any, gt: Any) -> Any:
        nll, _ = _w145_sharp_per_tok_vjp(z, w, wp, (s, d, gc, gt), yc, meta)
        return jnp.sum(w_loss * nll)

    g_ref = jax.grad(_f_ref, argnums=(0, 1, 2, 3, 4, 5, 6))(zc, w_eff, w_pos, s_1d, d_1d, gam_c, g_tok)
    g_vjp = jax.grad(_f_vjp, argnums=(0, 1, 2, 3, 4, 5, 6))(zc, w_eff, w_pos, s_1d, d_1d, gam_c, g_tok)
    for name, a, b in zip(("z", "w_eff", "w_pos", "s", "d", "gamma_c", "g_tok"), g_ref, g_vjp):
        rel = float(jnp.max(jnp.abs(a - b))) / max(1.0, float(jnp.max(jnp.abs(a))))
        assert rel < 1.0e-4, f"Sharp Born VJP grad mismatch on {name}: rel={rel:.2e}"

    # Verify exact Stratified-HT unbiasedness: (1) candidate-set invariance of score(i,v), (2) 2048-draw MC E[Z_hat]==Z_full
    _, _, _, _, inv_u_f, _, _, _, _, sc_full_s, z_full_s, *_ = _w145_sharp_prep(zc, w_eff, w_pos, (s_1d, d_1d, gam_c, g_tok), yc, meta)
    sc_full = np.asarray(sc_full_s / (inv_u_f[:, None] ** 8), dtype=np.float64)
    z_full = np.asarray(z_full_s / (inv_u_f ** 8), dtype=np.float64)
    k_samp = 48
    c0, ht0, lt0, _ = build_stratified_ht_candidates_jax(yc, w_pos, jax.random.PRNGKey(2000), v_sz, (k_samp, 12))
    _, _, _, _, inv_u_0, _, _, _, _, sc_sub_s, _, *_ = _w145_sharp_prep(
        zc, w_eff[c0], w_pos[c0] * ht0, (s_1d, d_1d, gam_c, g_tok), lt0, (k_samp, v_sz, kcfg)
    )
    sc_sub = np.asarray(sc_sub_s / (inv_u_0[:, None] ** 8), dtype=np.float64)
    c0_np = np.asarray(c0, dtype=np.int32)
    inv_err = float(np.max(np.abs(sc_sub - sc_full[:, c0_np]) / np.maximum(sc_full[:, c0_np], 1.0)))
    assert inv_err < 1.0e-5, f"Sharp Born score depended on candidate set (inv_err={inv_err:.2e})"

    @jax.jit
    def _one_mc(rk: Any) -> Any:
        ci, hm, lt, _ = build_stratified_ht_candidates_jax(yc, w_pos, rk, v_sz, (k_samp, 12))
        _, _, _, _, iui, _, _, _, _, _, zis, *_ = _w145_sharp_prep(
            zc, w_eff[ci], w_pos[ci] * hm, (s_1d, d_1d, gam_c, g_tok), lt, (k_samp, v_sz, kcfg)
        )
        return zis / (iui ** 8)

    z_draws = np.asarray(jax.vmap(_one_mc)(jax.random.split(jax.random.PRNGKey(2025), 4096)), dtype=np.float64)
    z_mean = np.mean(z_draws, axis=0)
    z_se = np.std(z_draws, axis=0, ddof=1) / np.sqrt(float(z_draws.shape[0]))
    z_score = float(np.max(np.abs(z_mean - z_full) / np.maximum(z_se, 1.0e-9)))
    assert z_score < 4.5, f"Stratified-HT Z_hat biased under Bounded Rational Born Sharpness (max |z|={z_score:.2f})"


def test_wave145_carry_kv_parity_all_four_configs() -> None:
    """Verify `< 2e-5` `2×16 == 1×32` `carry_kv` parity across `T1`, `T2`, `T3_A`, and `T3_B`."""
    if not HAS_JAX:
        return
    cfg = _tiny_w145_cfg()
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    wh_np = build_gf2_walsh128_codebook_np(128)
    rng = np.random.default_rng(1459)
    x_full = rng.integers(0, 120, size=(2, 32), dtype=np.int32)
    x_full[0, 10] = 127
    x_full[1, 18] = 127
    y_full = rng.integers(0, 120, size=(2, 32), dtype=np.int32)

    cases = [
        ("T1", Wave145Spec(engram_mode="fullproj_3depth")),
        ("T2", Wave145Spec(engram_mode="s2_l7_4g", cplm_num_heads=8, enable_canon_cplm=True, walsh_max_order=4)),
        ("T3_A", Wave145Spec(engram_mode="fullproj_3depth", cplm_num_heads=8, enable_canon_cplm=True, walsh_max_order=4, enable_g1_mlp=True, g1_mlp_rank=8)),
        ("T3_B", Wave145Spec(engram_mode="fullproj_3depth", cplm_num_heads=8, enable_canon_cplm=True, walsh_max_order=4, enable_g1_mlp=True, g1_mlp_rank=8, enable_born_sharpness=True)),
    ]
    for label, sp in cases:
        params = init_wave145_jax_params(cfg, sp, seed=145)
        for ck in ("canon_e0", "canon_e", "canon_e7"):
            params[ck] = jnp.asarray(rng.normal(0.0, 0.08, size=params[ck].shape).astype(np.float32))
        cp = dict(params["copy_head"])
        for ck in ("canon_cq", "canon_ck"):
            if ck in cp:
                cp[ck] = jnp.asarray(rng.normal(0.0, 0.08, size=cp[ck].shape).astype(np.float32))
        params["copy_head"] = cp
        if "sharp_proj" in params["readout"]:
            ro = dict(params["readout"])
            ro["sharp_proj"] = {"weight": jnp.asarray(rng.normal(0.0, 0.2, size=ro["sharp_proj"]["weight"].shape).astype(np.float32))}
            ro["sharp_bias"] = jnp.array(0.5, dtype=jnp.float32)
            params["readout"] = ro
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
        hw = prepare_wave145_step_weights(params, None, cfg, calib, eval_mode=True)
        _, carry_fn, init_c = make_wave145_tpu_eval_fns(cfg, calib, sp, (None, wh_np))

        nll_1, hits_1, _, _, _ = carry_fn(hw, sp_tbl, None, jnp.asarray(x_full), jnp.asarray(y_full), init_c(2), jnp.int32(0))
        c0 = init_c(2)
        nll_a, hits_a, _, _, c1 = carry_fn(hw, sp_tbl, None, jnp.asarray(x_full[:, :16]), jnp.asarray(y_full[:, :16]), c0, jnp.int32(0))
        nll_b, hits_b, _, _, _ = carry_fn(hw, sp_tbl, None, jnp.asarray(x_full[:, 16:]), jnp.asarray(y_full[:, 16:]), c1, jnp.int32(16))

        diff = abs(float(nll_1) - float(nll_a + nll_b)) / float(y_full.size)
        assert diff < 2.0e-5, f"{label} carry_kv parity diff={diff:.2e}"
        assert int(hits_1) == int(hits_a + hits_b), f"{label} carry_kv top1 hits mismatch"


def test_wave145_routing_and_donated_train_step() -> None:
    """Verify `1×` LR/`0` WD routing, `8H` `ANVIL2` Grams, & finite donated train steps on `T3_A` and `T3_B`."""
    if not HAS_JAX:
        return
    cfg = _tiny_w145_cfg()
    calib = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=0.001)
    wh_dev = jnp.asarray(build_gf2_walsh128_codebook_np(128), dtype=jnp.float32)
    rng = np.random.default_rng(45)
    xm = jnp.asarray(rng.integers(0, 120, size=(2, 2, 16), dtype=np.int32))
    ym = jnp.asarray(rng.integers(0, 120, size=(2, 2, 16), dtype=np.int32))
    sched = (jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.25, 1.0], dtype=jnp.float32), jax.random.PRNGKey(145))

    sp_full = Wave145Spec(engram_mode="fullproj_3depth", cplm_num_heads=8, enable_canon_cplm=True, walsh_max_order=4, enable_g1_mlp=True, g1_mlp_rank=8, enable_born_sharpness=True)
    params = init_wave145_jax_params(cfg, sp_full, seed=145)
    bkts = partition_wave145_jax_params(params, cfg)
    _, opt_meta = build_wave145_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS["L0"], Wave130Anvil2Spec(), calib, sp_full)
    for key in ("engram_x0_proj", "engram_l2_proj", "engram_l7_proj", "copy_head.canon_cq", "copy_head.canon_ck", "readout.sharp_proj.weight", "readout.sharp_bias"):
        assert bkts[key] == "sparse_gate_proj", f"{key} misrouted to {bkts[key]}"
        assert resolve_wave143_adamw_leaf_wd(key, opt_meta) == 0.0
    assert bkts["copy_head.q_copy_proj"] == "real_muon"
    assert tuple(params["copy_head"]["q_copy_proj"].shape) == (8, 64, 72)

    for use_sharp in (False, True):
        sp_v = Wave145Spec(engram_mode="fullproj_3depth", cplm_num_heads=8, enable_canon_cplm=True, walsh_max_order=4, enable_g1_mlp=True, g1_mlp_rank=8, enable_born_sharpness=use_sharp)
        pv = init_wave145_jax_params(cfg, sp_v, seed=145)
        sp_tbl = init_wave144_sparse_table(cfg)
        opt_st, ometa = build_wave145_jax_train_state(pv, cfg, WAVE129_STAGE1_ARMS["L0"], Wave130Anvil2Spec(), calib, sp_v)
        step_fn = make_wave145_jax_train_step(cfg, calib, sp_v, ometa, step_flags=(True, True))
        _, sp_out, st_out, (loss_v, nz_v, _, _, _, diag18) = step_fn(pv, sp_tbl, opt_st, (xm, ym), sched, (None, wh_dev))
        assert np.isfinite(float(loss_v)) and float(loss_v) > 0.0
        assert int(st_out["skipped_steps"]) == 0
        assert float(nz_v) > 0.0
        assert tuple(diag18.shape) == (18,)
        for ti in range(4):
            assert float(jnp.max(jnp.abs(sp_out[ti]))) > 0.0, f"Table {ti} did not update on Step 1"


def test_wave145_flop_budgets_and_t3_selector() -> None:
    """Confirm all 6 Wave 145 arms land inside `0.2250 +/- 0.002` Strat-HT EF & verify all `select_wave145_t3_arm` branches."""
    for aid in WAVE145_VALID_ARMS:
        plan, _, _, _, _, f_info = resolve_wave145_arm_configs(aid)
        ef_s = float(plan.target_tokens) * float(f_info["exact_strat_ht_flops_per_tok"]) / 1.0e18
        assert abs(ef_s - WAVE145_TARGET_STRAT_HT_EF) <= 0.002, f"{aid} Strat-HT EF={ef_s:.4f}"

    def _mk(base_ce: float, carry_ce: float) -> dict[str, Any]:
        return {"official_10m_baseline": {"ce": base_ce}, "official_10m_carry_kv": {"ce": carry_ce}}

    win_t1 = _mk(WAVE145_S2_BASE_CE - 0.0020, WAVE145_S2_CARRY_CE - 0.0018)
    win_t2 = _mk(WAVE145_S2_BASE_CE - 0.0016, WAVE145_S2_CARRY_CE - 0.0022)
    tie = _mk(WAVE145_S2_BASE_CE - 0.0008, WAVE145_S2_CARRY_CE - 0.0009)
    reg = _mk(WAVE145_S2_BASE_CE - 0.0025, WAVE145_S2_CARRY_CE + 0.0020)

    assert select_wave145_t3_arm(win_t1, win_t2)[0] == "T3_A_TRIPLE_STACK"
    assert select_wave145_t3_arm(win_t1, tie)[0] == "T3_B_G1MLP_SHARP_T1"
    assert select_wave145_t3_arm(tie, win_t2)[0] == "T3_B_G1MLP_SHARP_T2"
    assert select_wave145_t3_arm(tie, tie)[0] == "T3_B_G1MLP_SHARP_S2"
    assert select_wave145_t3_arm(reg, tie)[0] == "T3_B_G1MLP_SHARP_S2"
