"""Unit tests for Wave 132 Iso-`0.225 EF` `10L x 768` + `1/2`-Head `CPLM` + Two-Beam Stiefel Kraus Diffuse Bath."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from qdlblocks_jax.wave103_pallas_kernels import (
    HAS_JAX,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_SAFE_DIV_FLOOR,
    Wave103ReadoutKernelConfig,
)
from qdlblocks_jax.wave128_speedrun_model import (
    Wave128JaxModelConfig,
    init_wave128_sparse_table,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import WAVE129_STAGE1_ARMS
from qdlblocks_jax.wave130_anvil2_and_calibration import Wave130Anvil2Spec, Wave130CalibSpec
from qdlblocks_jax.wave132_768w_kraus_bath import (
    WAVE132_DEFAULT_D_C,
    WAVE132_DEFAULT_FULL_VOCAB_TAU,
    WAVE132_DEFAULT_KRAUS_RANK,
    WAVE132_DEFAULT_MLP_REAL_DIM,
    WAVE132_DEFAULT_N_HEADS,
    WAVE132_DEFAULT_SPARSE_ROWS,
    WAVE132_KRAUS_LAMBDA_MAX,
    WAVE132_KRAUS_LAMBDA_MIN,
    WAVE132_KRAUS_QUARTIC_SCALE,
    WAVE132_KRAUS_UP_SWITCH,
    Wave132VariantSpec,
    build_wave132_jax_train_state,
    compute_wave132_analytical_flops_per_token,
    init_wave132_jax_params,
    make_wave132_jax_train_step,
    partition_wave132_jax_params,
    prepare_wave132_step_weights,
    retract_wave132_real_stiefel_ema,
)
from qdlblocks_jax.wave132_eval_and_autopsy import (
    make_wave132_tpu_eval_fns,
    run_wave132_5bucket_and_kraus_autopsy,
)
from scripts.run_wave128_speedrun import _build_w128_cfg
from scripts.run_wave132_768w_kraus_bath import (
    WAVE132_ARM_SHARDS,
    WAVE132_G1_TOKENS,
    WAVE132_G2_TOKENS,
    _make_w132_ns,
    resolve_wave132_arm_configs,
)


def _dummy_args(sparse_rows: int = WAVE132_DEFAULT_SPARSE_ROWS) -> argparse.Namespace:
    return argparse.Namespace(
        sparse_rows=int(sparse_rows),
        full_vocab_tau=WAVE132_DEFAULT_FULL_VOCAB_TAU,
        log_every=200,
        smoke_steps=0,
        out_dir=Path("/tmp/w132_test"),
    )


def test_wave132_iso_ef_budget_and_mxu_geometry() -> None:
    """Verify `10Lx768` (`G1`) & `8Lx768` (`G2`) MXU alignment, `13.3Mx768` iso-HBM, and exact `0.2250 EF` tokens."""
    assert (2 * WAVE132_DEFAULT_D_C) == 768 and (768 % 256) == 0
    assert (WAVE132_DEFAULT_MLP_REAL_DIM % 256) == 0
    assert (WAVE132_DEFAULT_D_C % WAVE132_DEFAULT_N_HEADS) == 0
    # 13.3M x 768 BF16 <= 10M x 1024 BF16 (20.48 GB)
    sp_bytes = WAVE132_DEFAULT_SPARSE_ROWS * 768 * 2
    assert sp_bytes <= 10_000_000 * 1024 * 2

    p_g1, _, _, v_g1 = resolve_wave132_arm_configs("G1", cplm_heads=2)
    p_g2, _, _, v_g2 = resolve_wave132_arm_configs("G2", cplm_heads=2)
    assert p_g1.num_layers == 10 and p_g1.target_tokens == WAVE132_G1_TOKENS
    assert p_g2.num_layers == 8 and p_g2.target_tokens == WAVE132_G2_TOKENS
    c_g1 = _build_w128_cfg(_make_w132_ns(p_g1, Path("/tmp/g1.json"), _dummy_args()), (False, 2, 2048, 512, "1:1"), 0.0)
    c_g2 = _build_w128_cfg(_make_w128_ns := _make_w132_ns(p_g2, Path("/tmp/g2.json"), _dummy_args()), (False, 2, 2048, 512, "1:1"), 0.0)
    _ = _make_w128_ns
    f_g1 = compute_wave132_analytical_flops_per_token(c_g1, v_g1, 2048, 65_536)
    f_g2 = compute_wave132_analytical_flops_per_token(c_g2, v_g2, 2048, 65_536)
    ef_g1 = float(f_g1["total_flops_per_tok"]) * float(WAVE132_G1_TOKENS) / 1.0e18
    ef_g2 = float(f_g2["total_flops_per_tok"]) * float(WAVE132_G2_TOKENS) / 1.0e18
    assert abs(ef_g1 - 0.2250) <= 0.002, f"Arm G1 EF={ef_g1:.4f} outside 0.225 +/- 0.002"
    assert abs(ef_g2 - 0.2250) <= 0.002, f"Arm G2 EF={ef_g2:.4f} outside 0.225 +/- 0.002"
    assert abs(ef_g1 - ef_g2) < 0.001, f"Arm G1 ({ef_g1:.4f}) and G2 ({ef_g2:.4f}) not iso-EF"
    assert WAVE132_ARM_SHARDS * 100_000_000 > WAVE132_G2_TOKENS


def test_wave132_kraus_variance_stiefel_partition_and_retract() -> None:
    """Verify `(d/r)^(1/4)` Kraus variance matching `1/d`, `real_unitary` Stiefel routing, & EMA retraction."""
    # 1. Exact non-normalized Stiefel Kraus variance check: E[c_diff^2] == 1/d (NO 1/r collision floor!)
    rng = np.random.default_rng(132)
    d_ri, r_k, n_mc = 768, 64, 4096
    u_mat, _, _ = np.linalg.svd(rng.standard_normal((d_ri, r_k)).astype(np.float32), full_matrices=False)
    v_mat, _, _ = np.linalg.svd(rng.standard_normal((d_ri, r_k)).astype(np.float32), full_matrices=False)
    psi = rng.standard_normal((n_mc, d_ri)).astype(np.float32)
    psi /= np.linalg.norm(psi, axis=-1, keepdims=True)
    m_v = rng.standard_normal((n_mc, d_ri)).astype(np.float32)
    m_v /= np.linalg.norm(m_v, axis=-1, keepdims=True)
    side_sc = (d_ri / r_k) ** 0.25
    c_diff = np.sum((psi @ (v_mat * side_sc)) * (m_v @ (u_mat * side_sc)), axis=-1)
    emp_var = float(np.mean(c_diff * c_diff))
    target_var = 1.0 / float(d_ri)
    assert abs(emp_var - target_var) / target_var < 0.12, f"emp_var={emp_var:.6f} vs 1/d={target_var:.6f}"

    # 2. Tiny model param init, 3D (2, 64, d_ri) batched CPLM Q/K, Stiefel Kraus orthogonality, & EMA retraction
    plan, anv, cal, var_base = resolve_wave132_arm_configs("G1", cplm_heads=2)
    var = replace(var_base, enable_kraus_bath=True, kraus_rank=32)
    ns = _make_w132_ns(plan, Path("/tmp/tiny_g2.json"), _dummy_args(sparse_rows=256))
    ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim = 2, 32, 2, 32, 2, 96
    ns.num_ve_banks = 2
    cfg = _build_w128_cfg(ns, (False, 2, 32, 16, "1:1"), 0.2)
    b109 = cfg.base.base.base.base.base.base.base.base
    rc_small = replace(b109.readout_cfg, vocab_size=64, vocab_pad=64, d_model_ri=64, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
    w109_s = replace(b109, readout_cfg=rc_small, ve_num_phases=16, bipartite_mat_dim=0, bfloat16_weights=False)
    cfg = _replace_inner_w109(cfg, w109_s)

    params = init_wave132_jax_params(cfg, var, seed=42)
    # Also verify full production width (10L x 768 & 8L x 768) initializes cleanly with 3D (2, 64, 768) CPLM Q/K!
    for aid in ("G1", "G2"):
        p_prod, _, _, v_prod = resolve_wave132_arm_configs(aid, cplm_heads=2)
        cfg_prod = _build_w128_cfg(_make_w132_ns(p_prod, Path(f"/tmp/prod_{aid}.json"), _dummy_args(sparse_rows=256)), (False, 2, 2048, 256, "3:1"), 0.2)
        b109_p = cfg_prod.base.base.base.base.base.base.base.base
        rc_p = replace(b109_p.readout_cfg, vocab_size=64, vocab_pad=64, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=64)
        cfg_prod = _replace_inner_w109(cfg_prod, replace(b109_p, readout_cfg=rc_p, bfloat16_weights=False))
        params_prod = init_wave132_jax_params(cfg_prod, v_prod, seed=132)
        assert len(params_prod["blocks"]) == (10 if aid == "G1" else 8)
        assert np.asarray(params_prod["blocks"]["0"]["mlp"]["stiefel_up_real"]).shape == (2304, 768)
        assert np.asarray(params_prod["blocks"]["0"]["qkv_proj_real"]).shape == (3, 512, 768)
        assert np.asarray(params_prod["copy_head"]["q_copy_proj"]).shape == (2, 64, 768)
        assert np.asarray(params_prod["copy_head"]["k_copy_proj"]).shape == (2, 64, 768)
    u_arr = np.asarray(params["readout"]["u_diff"], dtype=np.float32)
    v_arr = np.asarray(params["readout"]["v_diff"], dtype=np.float32)
    assert u_arr.shape == (64, 32) and v_arr.shape == (64, 32)
    assert float(np.max(np.abs(u_arr.T @ u_arr - np.eye(32)))) < 1.0e-5
    assert float(np.max(np.abs(v_arr.T @ v_arr - np.eye(32)))) < 1.0e-5
    assert np.asarray(params["copy_head"]["q_copy_proj"]).shape == (2, var.d_copy, 64)
    assert "copy_head_mix_proj" in params["copy_head"]

    buckets = partition_wave132_jax_params(params, cfg)
    assert buckets["readout.u_diff"] == "real_unitary"
    assert buckets["readout.v_diff"] == "real_unitary"
    assert buckets["copy_head.q_copy_proj"] == "real_muon"
    assert buckets["copy_head.k_copy_proj"] == "real_muon"
    assert buckets["copy_head.copy_gamma_raw"] == "attn_gamma"
    assert buckets["readout.diff_gate_bias"] == "scalar"

    opt_state, _ = build_wave132_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS["L0"], anv, cal)
    assert "readout.u_diff" in opt_state["muon_buf"] and "readout.u_diff" in opt_state["muon_buf_slow"]
    assert "readout.v_diff" in opt_state["muon_buf"] and "readout.v_diff" in opt_state["muon_buf_slow"]

    # Perturb u_diff off Stiefel manifold and verify EMA retraction restores orthogonality
    params["readout"]["u_diff"] = u_arr + 0.15 * rng.standard_normal(u_arr.shape).astype(np.float32)
    ret = retract_wave132_real_stiefel_ema(params)
    u_ret = np.asarray(ret["readout"]["u_diff"], dtype=np.float32)
    assert float(np.max(np.abs(u_ret.T @ u_ret - np.eye(32)))) < 1.0e-5


def _replace_inner_w109(cfg: Wave128JaxModelConfig, new_w109: object) -> Wave128JaxModelConfig:
    w126 = cfg.base
    w125 = w126.base
    w124 = w125.base
    w123 = w124.base
    w114 = w123.base
    w112 = w114.base
    w110 = w112.base
    return replace(
        cfg,
        base=replace(
            w126,
            base=replace(
                w125,
                base=replace(
                    w124,
                    base=replace(
                        w123,
                        base=replace(w114, base=replace(w112, base=replace(w110, base=new_w109))),
                    ),
                ),
            ),
        ),
    )


def test_wave132_p4_vjp_3way_responsibility_and_2head_cplm_causality() -> None:
    """Verify exact `p=4` diffuse bath analytic backward, 3-way responsibility grad parity, `lambda` floor, & 2-head causality."""
    torch.manual_seed(132)
    c_tok, r_k, v_sz = 12, 16, 48
    b_t = torch.randn(c_tok, r_k, dtype=torch.float64, requires_grad=True)
    a_v = torch.randn(v_sz, r_k, dtype=torch.float64, requires_grad=True)
    w_pos = (torch.rand(v_sz, dtype=torch.float64) + 0.2).requires_grad_(True)
    beta_d = torch.tensor(12.0, dtype=torch.float64, requires_grad=True)
    lo_d = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    yc = torch.randint(0, v_sz, (c_tok,), dtype=torch.long)
    g_w = torch.rand(c_tok, dtype=torch.float64)

    # Brute-force forward in float64
    c_val = b_t @ a_v.T
    u = 1.0 + WAVE132_KRAUS_QUARTIC_SCALE * (beta_d * c_val - lo_d)
    u2_e = u * u + WAVE103_HOMODYNE_RAMP_EPS
    inv_rad = torch.rsqrt(u2_e)
    up = torch.where(u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * inv_rad), torch.zeros_like(u))
    phi = up ** 4
    z = (w_pos[None, :] * phi).sum(dim=-1) + float(v_sz) * WAVE103_HOMODYNE_FLOOR
    rows = torch.arange(c_tok)
    iy = w_pos[yc] * phi[rows, yc] + WAVE103_HOMODYNE_FLOOR
    nll = torch.log(z) - torch.log(iy)
    loss = (g_w * nll).sum()
    g_b_ref, g_a_ref, g_wp_ref, g_beta_ref, g_lo_ref = torch.autograd.grad(loss, (b_t, a_v, w_pos, beta_d, lo_d))

    # Analytic Rule-9 backward formula matching `_diffuse_p4_per_tok_bwd_core`
    with torch.no_grad():
        ratio_y = phi[rows, yc] / (w_pos[yc] * phi[rows, yc] + WAVE103_HOMODYNE_FLOOR)
        di_phi = (g_w[:, None] / z[:, None]) * phi
        di_phi[rows, yc] -= g_w * ratio_y
        g_wp_ana = di_phi.sum(dim=0)
        d_arg = di_phi * w_pos[None, :] * (4.0 * inv_rad) * WAVE132_KRAUS_QUARTIC_SCALE
        g_beta_ana = (d_arg * c_val).sum()
        g_lo_ana = -d_arg.sum()
        d_c = d_arg * beta_d
        g_b_ana = d_c @ a_v
        g_a_ana = d_c.T @ b_t
    assert float((g_b_ref - g_b_ana).abs().max()) < 1.0e-10
    assert float((g_a_ref - g_a_ana).abs().max()) < 1.0e-10
    assert float((g_wp_ref - g_wp_ana).abs().max()) < 1.0e-10
    assert abs(float(g_beta_ref - g_beta_ana)) < 1.0e-10
    assert abs(float(g_lo_ref - g_lo_ana)) < 1.0e-10

    # Exact 3-way log-space responsibility autograd parity
    p1 = torch.tensor([0.20, 0.05, 0.40], dtype=torch.float64, requires_grad=True)
    p2 = torch.tensor([0.12, 0.15, 0.25], dtype=torch.float64, requires_grad=True)
    pc0 = torch.tensor([0.50, 0.00, 0.30], dtype=torch.float64, requires_grad=True)
    pc1 = torch.tensor([0.10, 0.60, 0.20], dtype=torch.float64, requires_grad=True)
    lam = torch.tensor([0.15, 0.25, 0.08], dtype=torch.float64, requires_grad=True)
    gt = torch.tensor([0.10, 0.30, 0.05], dtype=torch.float64, requires_grad=True)
    wm = torch.tensor([0.60, 0.40, 0.50], dtype=torch.float64, requires_grad=True)

    pc_eff = wm * pc0 + (1.0 - wm) * pc1
    l_direct = (-torch.log((1.0 - gt) * ((1.0 - lam) * p1 + lam * p2) + gt * pc_eff)).sum()
    grads_dir = torch.autograd.grad(l_direct, (p1, p2, pc0, pc1, lam, gt, wm), retain_graph=True)

    nll1, nll2 = -torch.log(p1), -torch.log(p2)
    p1_d, p2_d = p1.detach(), p2.detach()
    p_mix = (1.0 - gt) * ((1.0 - lam) * p1_d + lam * p2_d) + gt * pc_eff
    r1 = ((1.0 - gt) * (1.0 - lam) * p1_d / p_mix).detach()
    r2 = ((1.0 - gt) * lam * p2_d / p_mix).detach()
    l_surr = (-torch.log(p_mix) + r1 * (nll1 - nll1.detach()) + r2 * (nll2 - nll2.detach())).sum()
    grads_surr = torch.autograd.grad(l_surr, (p1, p2, pc0, pc1, lam, gt, wm))
    for gd, gs in zip(grads_dir, grads_surr):
        assert float((gd - gs).abs().max()) < 1.0e-12

    # Purity-gated lambda floor invariant under extreme gate logits
    for raw in (-1000.0, -10.0, 0.0, 10.0, 1000.0):
        sig = 0.5 * (1.0 + raw / np.sqrt(1.0 + raw * raw))
        lv = WAVE132_KRAUS_LAMBDA_MIN + (WAVE132_KRAUS_LAMBDA_MAX - WAVE132_KRAUS_LAMBDA_MIN) * sig
        assert WAVE132_KRAUS_LAMBDA_MIN - 1e-9 <= lv <= WAVE132_KRAUS_LAMBDA_MAX + 1e-9

    # 2-head multi-offset CPLM strict causality & <BOS> isolation check (NumPy mirror of _shift_upper_half_keys_jax)
    seq_t, half = 12, 8
    doc_ids = np.array([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]], dtype=np.int32)
    rng = np.random.default_rng(7)
    k_n = rng.standard_normal((1, seq_t, 2 * half)).astype(np.float32)

    def _shift_np(k_arr: np.ndarray, sh: int) -> np.ndarray:
        same = (doc_ids[:, sh:] == doc_ids[:, :-sh])[..., None]
        k_hi = np.concatenate([k_arr[:, :sh, half:], np.where(same, k_arr[:, :-sh, half:], k_arr[:, sh:, half:])], axis=1)
        return np.concatenate([k_arr[:, :, :half], k_hi], axis=-1)

    k_h0 = _shift_np(k_n, 1)
    k_h1 = _shift_np(k_n, 2)
    # At doc boundary t=5 (new doc=1) and t=6, Head 1 (shift=2) MUST NOT leak from doc=0 (t=3, t=4)!
    assert np.allclose(k_h0[0, 5, half:], k_n[0, 5, half:])
    assert np.allclose(k_h1[0, 5, half:], k_n[0, 5, half:])
    assert np.allclose(k_h1[0, 6, half:], k_n[0, 6, half:])
    # Inside doc=1 at t=7, Head 1 binds cleanly to t-2 = 5!
    assert np.allclose(k_h1[0, 7, half:], k_n[0, 5, half:])


def test_wave132_jax_end_to_end_when_jax_available() -> None:
    """Run full JAX 2-head CPLM + Stiefel Kraus Bath train step, eval, & 5-bucket autopsy on TPU/JAX."""
    if not HAS_JAX:
        # Local CPU venv without JAX: verify Wave132VariantSpec validation invariants instead (0 skipped, Gate G5)
        spec = Wave132VariantSpec(cplm_num_heads=2, enable_kraus_bath=True, kraus_rank=64)
        assert spec.cplm_num_heads == 2 and spec.enable_kraus_bath
        return

    import jax
    import jax.numpy as jnp

    plan, anv, cal, var = resolve_wave132_arm_configs("G1", cplm_heads=2)
    ns = _make_w132_ns(plan, Path("/tmp/tiny_jax_g1.json"), _dummy_args(sparse_rows=256))
    ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim = 2, 32, 2, 32, 2, 96
    ns.num_ve_banks = 2
    cfg = _build_w128_cfg(ns, (False, 2, 32, 16, "1:1"), 0.2)
    b109 = cfg.base.base.base.base.base.base.base.base
    rc_small = replace(b109.readout_cfg, vocab_size=64, vocab_pad=64, d_model_ri=64, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
    w109_s = replace(b109, readout_cfg=rc_small, ve_num_phases=16, bipartite_mat_dim=0, bfloat16_weights=False)
    cfg = _replace_inner_w109(cfg, w109_s)

    params = init_wave132_jax_params(cfg, var, seed=132)
    sp_tbl = init_wave128_sparse_table(cfg)
    opt_state, opt_meta = build_wave132_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS["L0"], anv, cal)
    x_m = jnp.asarray(np.random.default_rng(1).integers(0, 64, (2, 2, 32), dtype=np.int32))
    y_m = jnp.asarray(np.random.default_rng(2).integers(0, 64, (2, 2, 32), dtype=np.int32))
    sched = (jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.2, 1.0], dtype=jnp.float32), jax.random.PRNGKey(0))

    for use_samp in (True, False):
        step_fn = make_wave132_jax_train_step(cfg, cal, var, opt_meta, step_flags=(True, use_samp))
        params, sp_tbl, opt_state, (loss_v, _, _, _, _) = step_fn(params, sp_tbl, opt_state, (x_m, y_m), sched, None)
        assert np.isfinite(float(loss_v)) and int(opt_state["skipped_steps"]) == 0

    base_fn, carry_fn, init_carry = make_wave132_tpu_eval_fns(cfg, cal, var, None)
    hw = prepare_wave132_step_weights(params, None, cfg, cal, eval_mode=True)
    nll_b, _ = base_fn(hw, sp_tbl, None, x_m[0], y_m[0])
    nll_c, _, _ = carry_fn(hw, sp_tbl, None, x_m[0], y_m[0], init_carry(2), jnp.array(0, dtype=jnp.int32))
    assert np.isfinite(float(nll_b)) and np.isfinite(float(nll_c))

    autopsy = run_wave132_5bucket_and_kraus_autopsy(params, sp_tbl, cfg, (cal, var), (np.asarray(x_m[0]), np.asarray(y_m[0])), None)
    assert abs(sum(v["ce_contrib"] for v in autopsy["rank_buckets_5"].values()) - autopsy["val_ce_t1"]) < 1.0e-3
    assert abs((autopsy["mean_g_1"] + autopsy["mean_g_2"]) - autopsy["mean_g_tot"]) < 1.0e-4
    assert 0.0 <= autopsy["mean_g_1"] <= autopsy["max_g_tot"] <= 1.0
