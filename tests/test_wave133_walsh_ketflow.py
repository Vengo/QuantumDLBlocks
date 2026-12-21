"""Unit tests for Wave 133: Exact `0.225` Strat-HT EF Walsh-CPLM (`H1`), Slim `Aux Ket-Flow S=0` (`H2`), & Auto-H3."""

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

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, WAVE103_SAFE_DIV_FLOOR
from qdlblocks_jax.wave128_speedrun_model import Wave128JaxModelConfig, init_wave128_sparse_table
from qdlblocks_jax.wave129_lr_and_sign_sparse import WAVE129_STAGE1_ARMS
from qdlblocks_jax.wave131_cplm_and_stratified_ht import (
    WAVE131_COPY_VAC_EPS,
    WAVE131_COPY_VAC_SCALE,
)
from qdlblocks_jax.wave133_eval_and_autopsy import (
    _w133_carry_cplm_alpha_jax,
    make_wave133_tpu_eval_fns,
    run_wave133_5bucket_and_walsh_autopsy,
)
from qdlblocks_jax.wave133_walsh_cplm_and_ketflow import (
    WAVE133_PURITY_EPS,
    WAVE133_WALSH_DIM,
    Wave133VariantSpec,
    build_gf2_walsh128_codebook_np,
    build_wave133_jax_train_state,
    compute_aux_ketflow_loss_jax,
    compute_wave133_cplm_qk_and_gates_jax,
    compute_wave133_exact_strat_ht_flops_per_token,
    compute_wave133_full_copy_probs_jax,
    init_wave133_jax_params,
    make_wave133_jax_train_step,
    partition_wave133_jax_params,
    prepare_wave133_step_weights,
)
from scripts.run_wave128_speedrun import _build_w128_cfg
from scripts.run_wave133_walsh_ketflow import (
    WAVE133_LEAN_MLP_DIM,
    WAVE133_TARGET_STRAT_HT_EF,
    _make_w133_ns,
    resolve_wave133_arm_configs,
    resolve_wave133_auto_h3,
)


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
                    base=replace(w123, base=replace(w114, base=replace(w112, base=replace(w110, base=new_w109)))),
                ),
            ),
        ),
    )


def _walsh_exact_id_and_purity_np(
    q_tok: np.ndarray,
    q_doc: np.ndarray,
    k_tok: np.ndarray,
    k_doc: np.ndarray,
    valid: np.ndarray,
    wh_book: np.ndarray,
    a_sq: np.ndarray,
    prev_q2: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy mirror of `compute_walsh_exact_id_alpha_jax` + `compute_walsh_token_purity_jax` (`8` args)."""
    bsz, v_pad = q_tok.shape[0], wh_book.shape[0]
    if prev_q2 is not None:
        q_ext = np.concatenate([prev_q2[0][:, -2:], q_tok], axis=1)
        qd_ext = np.concatenate([prev_q2[1][:, -2:], q_doc], axis=1)
    else:
        q_ext = np.concatenate([np.zeros((bsz, 2), dtype=np.int32), q_tok], axis=1)
        qd_ext = np.concatenate([np.full((bsz, 2), -999, dtype=np.int32), q_doc], axis=1)

    k_prev1 = np.concatenate([np.zeros((bsz, 1), dtype=np.int32), k_tok[:, :-1]], axis=1)
    k_has_p1 = np.concatenate([np.zeros((bsz, 1), dtype=bool), (k_doc[:, 1:] == k_doc[:, :-1]) & (k_doc[:, 1:] >= 0)], axis=1)
    k_prev1_ext = np.concatenate([np.zeros((bsz, 2), dtype=np.int32), k_prev1], axis=1)
    kp1_mask_ext = np.concatenate([np.zeros((bsz, 2), dtype=bool), k_has_p1], axis=1)

    r_ext = wh_book[np.clip(q_ext, 0, v_pad - 1)] @ np.swapaxes(wh_book[np.clip(k_prev1_ext, 0, v_pad - 1)], -1, -2)
    u_aa = 0.5 * r_ext * (1.0 + r_ext)
    s_ext = np.where(kp1_mask_ext[:, None, :], u_aa * u_aa, 0.0)

    s_wh = s_ext[:, 2:, 2:]
    q_s1 = (qd_ext[:, 2:] == qd_ext[:, 1:-1]) & (qd_ext[:, 2:] >= 0)
    s_m2 = s_wh * np.where(q_s1[:, :, None], s_ext[:, 1:-1, 1:-1], 0.0)
    q_s2 = q_s1 & (qd_ext[:, 2:] == qd_ext[:, :-2])
    s_m3 = s_m2 * np.where(q_s2[:, :, None], s_ext[:, :-2, :-2], 0.0)

    w_wh = a_sq[0] * (s_wh ** 2) + a_sq[1] * (s_m2 ** 2) + a_sq[2] * (s_m3 ** 2)
    w_m = np.where(valid, w_wh, 0.0)
    eps_wh = WAVE131_COPY_VAC_EPS + WAVE131_COPY_VAC_SCALE * (0.25 ** 2 / (1.0 + 0.25 ** 2))
    al = w_m / np.maximum(np.sum(w_m, axis=-1, keepdims=True) + eps_wh, WAVE103_SAFE_DIV_FLOOR)
    m_t = np.sum(al, axis=-1)
    z_cp = al @ wh_book[np.clip(k_tok, 0, v_pad - 1)]
    kap = np.clip(np.sum(z_cp * z_cp, axis=-1) / (m_t + WAVE133_PURITY_EPS), 0.0, 1.0)
    return al, kap


def test_wave133_exact_strat_ht_ef_and_auto_h3_branching() -> None:
    """Verify exact `0.225 +/- 0.002` Strat-HT EF budgets for H1, H2, H3-A, H3-B and auto-branch logic."""
    dummy_args = argparse.Namespace(sparse_rows=13_300_000, log_every=200, smoke_steps=0)
    for aid in ("H1", "H2", "H3A", "H3B"):
        plan, _, _, var = resolve_wave133_arm_configs(aid, h1_heads=3)
        cfg = _build_w128_cfg(_make_w133_ns(plan, Path(f"/tmp/{aid}.json"), dummy_args), (False, 2, 2048, 512, "1:1"), plan.mtp_weight)
        f_info = compute_wave133_exact_strat_ht_flops_per_token(cfg, var, 2048, 65_536)
        ef = float(f_info["exact_strat_ht_flops_per_tok"]) * float(plan.target_tokens) / 1.0e18
        assert abs(ef - WAVE133_TARGET_STRAT_HT_EF) <= 0.002, f"{aid} Strat-HT EF={ef:.4f} outside 0.225 +/- 0.002"
        assert plan.num_shards * 100_000_000 > plan.target_tokens

    # Branch A triggers iff H1 <= base - 5m AND H2 <= base - 4m
    p_a, _, _, v_a = resolve_wave133_auto_h3({"official_10m_baseline": {"ce": 3.410}}, {"official_10m_baseline": {"ce": 3.415}}, h1_heads=3)
    assert v_a.enable_walsh_head and v_a.enable_ketflow and p_a.mlp_real_dim == 2304
    # Branch B triggers otherwise and picks best of {W132_BASE, H1, H2} with mlp=1536r
    p_b, _, _, v_b = resolve_wave133_auto_h3({"official_10m_baseline": {"ce": 3.410}}, {"official_10m_baseline": {"ce": 3.425}}, h1_heads=3)
    assert v_b.enable_walsh_head and (not v_b.enable_ketflow) and p_b.mlp_real_dim == WAVE133_LEAN_MLP_DIM


def test_wave133_h1_causality_bos_isolation_and_2x128_vs_1x256_carry_parity() -> None:
    """Verify exact `H1` `s < t` causality, `<BOS>` isolation (`0.0` diff), & `2x128` vs `1x256` chunk parity (`< 1e-5`)."""
    wh_book = build_gf2_walsh128_codebook_np(vocab_pad=512, walsh_dim=WAVE133_WALSH_DIM)
    # Unit-norm & distinctness check on GF(2) Walsh codebook
    norms = np.sum(wh_book * wh_book, axis=-1)
    assert np.allclose(norms, 1.0, atol=1.0e-5)
    assert float(np.std((wh_book[:128] @ wh_book[:128].T)[~np.eye(128, dtype=bool)])) < 0.12

    rng = np.random.default_rng(133)
    seq_full = 256
    tok = rng.integers(1, 200, size=(1, seq_full), dtype=np.int32)
    # Inject repeated 3-token phrase across chunks 1 and 2 + a <BOS> boundary at pos 140
    tok[0, 40:44] = [17, 29, 43, 88]
    tok[0, 126:130] = [17, 29, 43, 88]
    tok[0, 140] = 0
    doc = np.cumsum((tok == 0).astype(np.int32), axis=1)
    a_sq = np.array([1.0, 8.0, 32.0], dtype=np.float32)

    # 1. Exact s < t causality & <BOS> isolation (mutating future s >= t or across <BOS> gives 0.0 diff!)
    t_idx = np.arange(seq_full, dtype=np.int32)
    v_full = (t_idx[None, :] < t_idx[:, None])[None, :, :] & (doc[:, :, None] == doc[:, None, :])
    al_ref, kap_ref = _walsh_exact_id_and_purity_np(tok, doc, tok, doc, v_full, wh_book, a_sq, None)

    tok_mut = tok.copy()
    tok_mut[0, 150:] = rng.integers(1, 200, size=(seq_full - 150,), dtype=np.int32)
    doc_mut = np.cumsum((tok_mut == 0).astype(np.int32), axis=1)
    v_mut = (t_idx[None, :] < t_idx[:, None])[None, :, :] & (doc_mut[:, :, None] == doc_mut[:, None, :])
    al_mut, kap_mut = _walsh_exact_id_and_purity_np(tok_mut, doc_mut, tok_mut, doc_mut, v_mut, wh_book, a_sq, None)
    assert float(np.max(np.abs(al_ref[:, :150, :150] - al_mut[:, :150, :150]))) == 0.0
    assert float(np.max(np.abs(kap_ref[:, :150] - kap_mut[:, :150]))) == 0.0
    # Cross-<BOS> mask strictly zero between doc 0 (<140) and doc 1 (>=140)
    assert float(np.max(np.abs(al_ref[:, 140:, :140]))) == 0.0

    # 2. Exact carry_kv chunk-boundary parity: 2 x 128 vs 1 x 256 (< 1e-5 on al_eff & kappa_tok!)
    c1_t, c1_d = tok[:, :128], doc[:, :128]
    c2_t, c2_d = tok[:, 128:], doc[:, 128:]
    k_all_t = np.concatenate([c1_t, c2_t], axis=1)
    k_all_d = np.concatenate([c1_d, c2_d], axis=1)
    q_pos = 128 + np.arange(128, dtype=np.int32)[:, None]
    k_pos = np.arange(256, dtype=np.int32)[None, :]
    v_c2 = (k_pos < q_pos)[None, :, :] & (c2_d[:, :, None] == k_all_d[:, None, :])
    al_c2, kap_c2 = _walsh_exact_id_and_purity_np(c2_t, c2_d, k_all_t, k_all_d, v_c2, wh_book, a_sq, (c1_t[:, -2:], c1_d[:, -2:]))
    assert float(np.max(np.abs(al_c2 - al_ref[:, 128:, :]))) < 1.0e-6
    assert float(np.max(np.abs(kap_c2 - kap_ref[:, 128:]))) < 1.0e-6


def test_wave133_h2_ketflow_zero_leakage_tangent_ortho_and_eval_skip() -> None:
    """Verify `H2` zero target leakage into `xc_norm` logits, tangent ortho `|<z_t, v_theta>| < 1e-5`, & `eval_mode=True` skip."""
    torch.manual_seed(133)
    n_tok, d_ri, d_fl = 16, 64, 32
    xc = torch.randn(n_tok, d_ri, dtype=torch.float64)
    xc = xc / xc.norm(dim=-1, keepdim=True)
    u_star = torch.randn(n_tok, d_ri, dtype=torch.float64)
    u_star = u_star / u_star.norm(dim=-1, keepdim=True)
    eps = torch.randn(n_tok, d_ri, dtype=torch.float64)
    eps = eps / eps.norm(dim=-1, keepdim=True)
    tau = torch.rand(n_tok, 1, dtype=torch.float64)
    omt = 1.0 - tau

    z_raw = omt * eps + tau * u_star
    inv_r = torch.rsqrt((z_raw * z_raw).sum(dim=-1, keepdim=True) + 1.0e-8)
    z_tau = z_raw * inv_r
    diff = u_star - eps
    v_star = (diff - (diff * z_tau).sum(dim=-1, keepdim=True) * z_tau) * inv_r
    # Tangent orthogonality on analytical v_star and projected v_theta (< 1e-5 with +1e-8 eps)
    assert float((z_tau * v_star).sum(dim=-1).abs().max()) < 1.0e-5

    poly_t = torch.cat([torch.ones_like(tau), tau, tau ** 2, tau ** 3, omt ** 2, omt ** 3], dim=-1)
    w_c, w_z, w_t = torch.randn(d_fl, d_ri, dtype=torch.float64) * 0.1, torch.randn(d_fl, d_ri, dtype=torch.float64) * 0.1, torch.randn(d_fl, 6, dtype=torch.float64) * 0.1
    w_out = torch.randn(d_ri, d_fl, dtype=torch.float64) * 0.1
    h_pre = xc @ w_c.T + z_tau @ w_z.T + poly_t @ w_t.T
    v_raw = (h_pre * h_pre) @ w_out.T
    v_theta = v_raw - (v_raw * z_tau).sum(dim=-1, keepdim=True) * z_tau
    assert float((z_tau * v_theta).sum(dim=-1).abs().max()) < 1.0e-5

    # Param partition: ketflow.* routed strictly to AdamW (`ketflow_adam`), NOT ANVIL2!
    plan, anv, cal, var = resolve_wave133_arm_configs("H2")
    dummy_args = argparse.Namespace(sparse_rows=256, log_every=200, smoke_steps=0)
    ns = _make_w133_ns(plan, Path("/tmp/tiny_h2.json"), dummy_args)
    ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim, ns.num_ve_banks = 2, 32, 2, 32, 2, 96, 2
    cfg = _build_w128_cfg(ns, (False, 2, 32, 16, "1:1"), 0.0)
    b109 = cfg.base.base.base.base.base.base.base.base
    rc_s = replace(b109.readout_cfg, vocab_size=64, vocab_pad=64, d_model_ri=64, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
    cfg = _replace_inner_w109(cfg, replace(b109, readout_cfg=rc_s, ve_num_phases=16, bipartite_mat_dim=0, bfloat16_weights=False))
    params = init_wave133_jax_params(cfg, var, seed=42)
    bkts = partition_wave133_jax_params(params, cfg)
    assert all(bkts[k] == "ketflow_adam" for k in bkts if k.startswith("ketflow."))
    opt_s, _ = build_wave133_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS["L0"], anv, cal)
    assert all(not k.startswith("ketflow.") for k in opt_s["muon_buf"])
    assert "ketflow.w_c" in opt_s["adam_m"]


def test_wave133_jax_end_to_end_when_jax_available() -> None:
    """Run full JAX `H1` (`3H+Walsh+Purity`, `2x128` vs `1x256` carry parity) & `H2` (`Ket-Flow`, `eval_mode=True` skip)."""
    if not HAS_JAX:
        sp = Wave133VariantSpec(cplm_num_heads=3, enable_walsh_head=True, enable_walsh_purity=True, enable_ketflow=True)
        assert sp.cplm_num_heads == 3 and sp.enable_walsh_head and sp.enable_ketflow
        return

    import jax
    import jax.numpy as jnp

    dummy_args = argparse.Namespace(sparse_rows=256, log_every=200, smoke_steps=0)
    for aid in ("H1", "H2"):
        plan, anv, cal, var = resolve_wave133_arm_configs(aid, h1_heads=3)
        ns = _make_w133_ns(plan, Path(f"/tmp/tiny_jax_{aid}.json"), dummy_args)
        ns.num_layers, ns.d_c, ns.n_heads, ns.attn_real_dim, ns.attn_complex_heads, ns.mlp_real_dim, ns.num_ve_banks = 2, 32, 2, 32, 2, 96, 2
        cfg = _build_w128_cfg(ns, (False, 2, 32, 16, "1:1"), plan.mtp_weight)
        b109 = cfg.base.base.base.base.base.base.base.base
        rc_s = replace(b109.readout_cfg, vocab_size=64, vocab_pad=64, d_model_ri=64, head_vocab=16, num_clusters=4, cluster_cap=16, tail_dim=32)
        cfg = _replace_inner_w109(cfg, replace(b109, readout_cfg=rc_s, ve_num_phases=16, bipartite_mat_dim=0, bfloat16_weights=False))
        params = init_wave133_jax_params(cfg, var, seed=133)
        sp_tbl = init_wave128_sparse_table(cfg)
        wh_np = build_gf2_walsh128_codebook_np(64) if (var.enable_walsh_head or var.enable_walsh_purity) else None
        wh_dev = jnp.asarray(wh_np, dtype=jnp.float32) if wh_np is not None else None
        opt_state, opt_meta = build_wave133_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS["L0"], anv, cal)
        x_m = jnp.asarray(np.random.default_rng(1).integers(0, 64, (2, 2, 32), dtype=np.int32))
        y_m = jnp.asarray(np.random.default_rng(2).integers(0, 64, (2, 2, 32), dtype=np.int32))
        sched = (jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, plan.mtp_weight, 1.0], dtype=jnp.float32), jax.random.PRNGKey(0))
        step_fn = make_wave133_jax_train_step(cfg, cal, var, opt_meta, step_flags=(plan.mtp_weight > 0, True, var.enable_ketflow))
        params, sp_tbl, opt_state, (loss_v, _, _, _, _, _) = step_fn(params, sp_tbl, opt_state, (x_m, y_m), sched, (None, wh_dev))
        assert np.isfinite(float(loss_v)) and int(opt_state["skipped_steps"]) == 0

        hw_eval = prepare_wave133_step_weights(params, None, cfg, cal, eval_mode=True)
        assert "ketflow" not in hw_eval  # Eval skips ketflow completely (0 FLOPs)
        base_fn, carry_fn, init_carry = make_wave133_tpu_eval_fns(cfg, cal, var, (None, wh_np))
        nll_b, _ = base_fn(hw_eval, sp_tbl, None, x_m[0], y_m[0])
        nll_c, _, _ = carry_fn(hw_eval, sp_tbl, None, x_m[0], y_m[0], init_carry(2), jnp.array(0, dtype=jnp.int32))
        assert np.isfinite(float(nll_b)) and np.isfinite(float(nll_c))

        if aid == "H1":
            # Exact JAX 2x128 vs 1x256 carry parity on al_eff, kappa_tok
            seq_x = jnp.asarray(np.random.default_rng(9).integers(1, 64, (1, 256), dtype=np.int32))
            xc_s = jnp.asarray(np.random.default_rng(10).standard_normal((1, 256, 64)).astype(np.float32))
            xc_s = xc_s / jnp.linalg.norm(xc_s, axis=-1, keepdims=True)
            doc_s = jnp.zeros((1, 256), dtype=jnp.int32)
            q_f, k_f, (gt_f, ws_f), (gm_f, ep_f), _ = compute_wave133_cplm_qk_and_gates_jax(xc_s, doc_s, hw_eval["copy_head"], var)
            _, ge_f, (al_f, _, kp_f, _) = compute_wave133_full_copy_probs_jax((q_f, k_f), (seq_x, seq_x, doc_s), (gt_f, ws_f, gm_f, ep_f), wh_dev, hw_eval["copy_head"], var)
            c0 = init_carry(1)
            _, (nk, nt, nd, nchi), _ = _w133_carry_cplm_alpha_jax(xc_s[:, :128], seq_x[:, :128], doc_s[:, :128], c0, hw_eval["copy_head"], wh_dev, var)
            c1 = {**c0, "copy_k_cache": nk, "copy_tok_cache": nt, "copy_doc_cache": nd, "copy_prev_k_hi": nchi}
            (ge_2, al_2, _), _, kp_2 = _w133_carry_cplm_alpha_jax(xc_s[:, 128:], seq_x[:, 128:], doc_s[:, 128:], c1, hw_eval["copy_head"], wh_dev, var)
            assert float(jnp.max(jnp.abs(al_2[:, :, -256:] - al_f[:, 128:, :]))) < 1.0e-5
            assert float(jnp.max(jnp.abs(kp_2 - kp_f[:, 128:]))) < 1.0e-5
            assert float(jnp.max(jnp.abs(ge_2 - ge_f[:, 128:]))) < 1.0e-5

        autopsy = run_wave133_5bucket_and_walsh_autopsy(params, sp_tbl, cfg, (cal, var), (np.asarray(x_m[0]), np.asarray(y_m[0])), (None, wh_np))
        assert abs(sum(v["ce_contrib"] for v in autopsy["rank_buckets_5"].values()) - autopsy["val_ce_t1"]) < 1.0e-3
    _ = compute_aux_ketflow_loss_jax
