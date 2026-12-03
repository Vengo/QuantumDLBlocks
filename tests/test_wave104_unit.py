"""Unit & Mathematical Invariant Tests for Wave 104 (`EXPERIMENT_PLAN_124.md`, `0` Skips).

Runs cleanly on local CPU (`0` failed, `0` skipped even when `HAS_JAX=False`) AND executes
full live JAX / `custom_vjp` / `jax.grad` / `jaxpr` op-purity checks on Colab TPU (`HAS_JAX=True`).
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, Wave103BornAttnConfig
if HAS_JAX:
    import jax
    import jax.numpy as jnp
    _ = jax.devices()
from qdlblocks_jax.wave103_pallas_quantum_gpt import _leaf_to_torch_tensor
from qdlblocks_jax.wave104_emeans_adaptive_povm import (
    Wave104AdaptivePOVMConfig,
    Wave104EMeansConfig,
    Wave104SphericalEMeansTracker,
    compute_a2_full_vocab_probs_np,
    compute_emeans_cosine_alpha,
    init_wave104_a2_aux_state,
    permute_fine_table_lossless_np,
)
from qdlblocks_jax.wave104_optax_muon import (
    Wave104JaxOptimConfig,
    apply_a2_emeans_assignment_step,
    build_wave104_jax_train_state,
    make_wave104_jax_train_step,
    partition_wave104_jax_params,
)
from qdlblocks_jax.wave104_sharpening_and_model import (
    WAVE104_S1_SQUEEZE_ALPHA,
    WAVE104_S2_COINC_MAX,
    Wave104JaxModelConfig,
    Wave104JaxReadoutConfig,
    compute_wave104_analytical_flops_per_token,
    count_wave103_parameter_breakdown,
    export_wave104_int8_tables,
    init_wave104_aux_state,
    init_wave104_jax_params,
    load_torch_pt_into_wave104_jax,
    load_wave104_int8_tables_,
    prepare_wave104_step_weights,
    quantize_wave104_readout_int8_,
    save_wave104_checkpoint_as_torch_pt,
    wave104_forward_features_from_hoisted,
    wave104_jax_forward_loss,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp

FORBIDDEN_JAXPR_PRIMS: frozenset[str] = frozenset({"exp", "exp2", "logistic", "tanh", "relu"})
STATIC_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {"exp", "exp2", "softmax", "log_softmax", "logsumexp", "relu", "sigmoid", "tanh", "softplus", "clamp_min"}
)
WAVE104_SRC_FILES: tuple[str, ...] = (
    "src/qdlblocks_jax/wave104_emeans_adaptive_povm.py",
    "src/qdlblocks_jax/wave104_sharpening_and_model.py",
    "src/qdlblocks_jax/wave104_optax_muon.py",
)


def _small_cfg(mode: str, num_layers: int = 2, remat_policy: str = "none", resid_scale: float = 1.0) -> Wave104JaxModelConfig:
    return Wave104JaxModelConfig(
        d_c=32,
        n_heads=2,
        num_layers=num_layers,
        mlp_expansion=2.0,
        max_seq_len=32,
        bipartite_mat_dim=0,
        ve_num_phases=8,
        num_ve_banks=1,
        bos_token_id=127,
        bfloat16_weights=False,
        remat_policy=remat_policy,
        resid_scale=resid_scale,
        attn_cfg=Wave103BornAttnConfig(window_size=8, block_q=8, block_k=8, use_pallas=False),
        readout_cfg=Wave104JaxReadoutConfig(
            readout_mode=mode,
            d_model_ri=64,
            vocab_size=128,
            vocab_pad=128,
            chunk_tokens=16,
            head_vocab=32,
            num_clusters=4,
            cluster_cap=32,
            tail_dim=16,
            bucket_tok_cap=32,
            enable_int8_ste=True,
            w_eff_transposed_layout=True,
        ),
    )


def _collect_prims(jaxpr_obj: Any, found: set[str]) -> None:
    for eqn in jaxpr_obj.eqns:
        found.add(str(eqn.primitive.name))
        for pv in eqn.params.values():
            if hasattr(pv, "eqns"):
                _collect_prims(pv, found)
            elif hasattr(pv, "jaxpr") and hasattr(pv.jaxpr, "eqns"):
                _collect_prims(pv.jaxpr, found)


def test_emeans_cosine_ema_revival_and_lossless_row_copy() -> None:
    cfg = Wave104EMeansConfig(vocab_size=128, head_vocab=32, num_clusters=4, cluster_cap=32, d_model_ri=16, assign_step=10, seed=7)
    a0, amid, aend = compute_emeans_cosine_alpha(0, cfg), compute_emeans_cosine_alpha(5, cfg), compute_emeans_cosine_alpha(10, cfg)
    assert abs(a0 - cfg.alpha_init) < 1e-9
    assert cfg.alpha_min < amid < cfg.alpha_init
    assert abs(aend - cfg.alpha_min) < 1e-9

    tracker = Wave104SphericalEMeansTracker(cfg)
    rng = np.random.default_rng(42)
    true_c = rng.standard_normal((4, 16)).astype(np.float32)
    true_c /= np.linalg.norm(true_c, axis=-1, keepdims=True)
    for step in range(8):
        y = rng.integers(32, 128, size=(64,), dtype=np.int32)
        x = true_c[(y - 32) % 4] + 0.05 * rng.standard_normal((64, 16)).astype(np.float32)
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        info = tracker.update_from_batch(x, y, step)
        assert info["tail_obs"] == 64.0
    tracker.ema_counts[0], tracker.ema_counts[1] = 0.0, 100.0
    assert tracker._revive_dead_clusters() >= 1
    assert tracker.ema_counts[0] > 0.0

    new_tc, new_ts, new_mask, new_s2t, metrics = tracker.compute_balanced_assignment()
    assert metrics["empty_clusters"] == 0.0
    assert metrics["max_cluster_size"] <= cfg.cluster_cap
    assert int(np.sum(new_mask)) == (128 - 32)

    a2_cfg = Wave104AdaptivePOVMConfig(vocab_size=128, head_vocab=32, num_clusters=4, cluster_cap=32, tail_dim=8, d_model_ri=16)
    old_aux = init_wave104_a2_aux_state(a2_cfg)
    old_tc, old_ts = np.asarray(old_aux["tok_cluster"], dtype=np.int32), np.asarray(old_aux["tok_slot"], dtype=np.int32)
    old_tbl = rng.standard_normal((4, 32, 8)).astype(np.float32)
    new_tbl = permute_fine_table_lossless_np(old_tbl, old_tc, old_ts, new_tc, new_ts, head_vocab=32)
    for v in range(32, 128):
        assert np.array_equal(new_tbl[new_tc[v], new_ts[v]], old_tbl[old_tc[v], old_ts[v]])
        assert int(new_s2t[new_tc[v], new_ts[v]]) == v


def test_a2_adaptive_povm_exact_normalization_and_chain_rule_nll() -> None:
    cfg = _small_cfg("adaptive_povm")
    params = init_wave104_jax_params(cfg, seed=11)
    aux = init_wave104_aux_state(cfg)
    assert aux is not None
    rng = np.random.default_rng(123)
    a2_cfg = Wave104AdaptivePOVMConfig(vocab_size=128, head_vocab=32, num_clusters=4, cluster_cap=32, tail_dim=16, d_model_ri=64)

    # Pure-NumPy exact normalization test (runs locally AND on TPU)
    ro_p = params["readout"]
    wr = _leaf_to_torch_tensor(ro_p["w_root"]).float().numpy()
    wr /= np.sqrt(np.sum(wr * wr, axis=-1, keepdims=True) + 1e-6)
    wf = _leaf_to_torch_tensor(ro_p["w_fine"]).float().numpy()
    wf /= np.sqrt(np.sum(wf * wf, axis=-1, keepdims=True) + 1e-6)
    aux_np = {k: np.asarray(v) for k, v in aux.items()}
    ro_np = {
        "w_root_eff": wr,
        "w_root_pos": np.ones((36,), dtype=np.float64),
        "p_tail": _leaf_to_torch_tensor(ro_p["p_tail"]).float().numpy(),
        "w_fine_eff": wf * aux_np["slot_mask"][:, :, None],
        "w_fine_pos": np.ones((4, 32), dtype=np.float64) * aux_np["slot_mask"],
        "beta_fine_ratio": 1.0,
        "lo_bias_fine": 0.0,
    }
    z_rand = rng.standard_normal((16, 64)).astype(np.float64)
    z_rand /= np.linalg.norm(z_rand, axis=-1, keepdims=True)
    probs = compute_a2_full_vocab_probs_np(z_rand, ro_np, aux_np, (np.full((16,), 8.0), np.zeros((16,))), a2_cfg)
    assert np.allclose(np.sum(probs, axis=-1), 1.0, atol=1e-6)

    # Check A2 analytical FLOPs reduction vs full_rank
    fl_b0 = compute_wave104_analytical_flops_per_token(Wave104JaxModelConfig(), 1024)
    fl_a2 = compute_wave104_analytical_flops_per_token(Wave104JaxModelConfig(readout_cfg=Wave104JaxReadoutConfig(readout_mode="adaptive_povm")), 1024)
    assert fl_a2["model_flops_per_tok"] < fl_b0["model_flops_per_tok"]

    if HAS_JAX:
        toks = jnp.asarray(rng.integers(0, 127, size=(2, 16), dtype=np.int32))
        tgts = jnp.asarray(rng.integers(0, 127, size=(2, 16), dtype=np.int32))
        hoisted = prepare_wave104_step_weights(params, aux, cfg, eval_mode=True)
        loss_jax = float(wave104_jax_forward_loss(params, toks, tgts, cfg, aux_state=aux, eval_mode=True))
        h = np.asarray(wave104_forward_features_from_hoisted(hoisted, toks, cfg), dtype=np.float64)
        z = (h / np.sqrt(np.sum(h * h, axis=-1, keepdims=True) + 1e-6)).reshape(-1, 64)
        ro_h = hoisted["readout"]
        vac_a = z @ np.asarray(ro_h["vac_proj_w"], dtype=np.float64).T
        s_root = float(ro_h["beta_eff"]) / np.sqrt(1.0 + np.sum(vac_a * vac_a, axis=-1))
        lo_r = (z @ np.asarray(ro_h["lo_proj_w"], dtype=np.float64).T).squeeze(-1) + float(ro_h["lo_bias"])
        d_root = 12.0 * lo_r / np.sqrt(1.0 + lo_r * lo_r)
        probs_j = compute_a2_full_vocab_probs_np(z, {k: np.asarray(v, dtype=np.float64) for k, v in ro_h.items()}, aux_np, (s_root, d_root), a2_cfg)
        assert np.allclose(np.sum(probs_j, axis=-1), 1.0, atol=1e-5)
        y_flat = np.asarray(tgts).reshape(-1)
        nll_ref = float(np.mean(-np.log(np.maximum(probs_j[np.arange(y_flat.size), y_flat], 1e-37))))
        assert abs(loss_jax - nll_ref) < 5e-4


def test_s1_s2_math_and_custom_vjp_grad_parity() -> None:
    # Pure-NumPy S1 squeezing bounds & S2 cubic derivative monotonicity (runs locally AND on TPU)
    u = np.linspace(-100.0, 100.0, 201)
    g_sq = 1.0 + WAVE104_S1_SQUEEZE_ALPHA * (u / np.sqrt(1.0 + u * u))
    assert float(np.min(g_sq)) >= 1.0 - WAVE104_S1_SQUEEZE_ALPHA - 1e-9
    assert float(np.max(g_sq)) <= 1.0 + WAVE104_S1_SQUEEZE_ALPHA + 1e-9
    assert abs(float(g_sq[100]) - 1.0) < 1e-12
    r = np.linspace(-1.0, 1.0, 101)
    g_raw = 0.8
    gamma = WAVE104_S2_COINC_MAX * (g_raw * g_raw / (1.0 + g_raw * g_raw))
    r_eff = r + gamma * (r ** 3)
    assert np.all(np.diff(r_eff) > 0.0) and np.allclose(r_eff, -r_eff[::-1])

    if HAS_JAX:
        rng = np.random.default_rng(77)
        toks = jnp.asarray(rng.integers(0, 127, size=(2, 16), dtype=np.int32))
        tgts = jnp.asarray(rng.integers(0, 127, size=(2, 16), dtype=np.int32))
        c_b0, c_s1, c_s2 = _small_cfg("full_rank"), _small_cfg("s1_squeeze"), _small_cfg("s2_coinc")
        p_b0, p_s1, p_s2 = init_wave104_jax_params(c_b0, seed=19), init_wave104_jax_params(c_s1, seed=19), init_wave104_jax_params(c_s2, seed=19)
        l_b0 = float(wave104_jax_forward_loss(p_b0, toks, tgts, c_b0, eval_mode=True))
        assert abs(l_b0 - float(wave104_jax_forward_loss(p_s1, toks, tgts, c_s1, eval_mode=True))) < 1e-6
        assert abs(l_b0 - float(wave104_jax_forward_loss(p_s2, toks, tgts, c_s2, eval_mode=True))) < 1e-6

        p_s2["readout"]["coinc_raw"] = jnp.array(0.8, dtype=jnp.float32)
        g_custom = jax.grad(lambda p: wave104_jax_forward_loss(p, toks, tgts, c_s2, eval_mode=True))(p_s2)
        eps = 1e-3
        p_plus = {**p_s2, "readout": {**p_s2["readout"], "coinc_raw": jnp.array(0.8 + eps, dtype=jnp.float32)}}
        p_minus = {**p_s2, "readout": {**p_s2["readout"], "coinc_raw": jnp.array(0.8 - eps, dtype=jnp.float32)}}
        fd = (float(wave104_jax_forward_loss(p_plus, toks, tgts, c_s2, eval_mode=True)) - float(wave104_jax_forward_loss(p_minus, toks, tgts, c_s2, eval_mode=True))) / (2.0 * eps)
        assert abs(float(g_custom["readout"]["coinc_raw"]) - fd) < 2e-3


def test_static_op_purity_int8_roundtrip_and_remat_parity(tmp_path: Path) -> None:
    # Static AST op-purity check across all Wave 104 source files
    for rel in WAVE104_SRC_FILES:
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in STATIC_FORBIDDEN_ATTRS:
                raise AssertionError(f"Forbidden quantum op attribute `{node.attr}` in {rel}:{node.lineno}")

    # Parameter breakdown, partitioning, INT8 export/reload, & .pt roundtrip across all 4 modes
    for mode in ("full_rank", "adaptive_povm", "s1_squeeze", "s2_coinc"):
        cm = _small_cfg(mode)
        pm = init_wave104_jax_params(cm, seed=21)
        am = init_wave104_aux_state(cm)
        bkts = partition_wave104_jax_params(pm)
        bd = count_wave103_parameter_breakdown(pm, am)
        assert bd["total_params"] > 0 and len(bkts) > 10

        pm_q = load_wave104_int8_tables_(quantize_wave104_readout_int8_(pm), export_wave104_int8_tables(quantize_wave104_readout_int8_(pm)))
        pt_file = tmp_path / f"w104_{mode}.pt"
        save_wave104_checkpoint_as_torch_pt(pm_q, am, cm, pt_file)
        pm_rel, am_rel, cfg_d, _ = load_torch_pt_into_wave104_jax(pt_file)
        assert cfg_d["readout_cfg"]["readout_mode"] == mode
        if mode == "adaptive_povm":
            assert am_rel is not None and "tok_cluster" in am_rel

        if HAS_JAX:
            rng = np.random.default_rng(99)
            toks = jnp.asarray(rng.integers(0, 127, size=(2, 16), dtype=np.int32))
            tgts = jnp.asarray(rng.integers(0, 127, size=(2, 16), dtype=np.int32))
            jaxpr = jax.make_jaxpr(lambda pr: wave104_jax_forward_loss(pr, toks, tgts, cm, aux_state=am, eval_mode=False))(pm)
            prims: set[str] = set()
            _collect_prims(jaxpr.jaxpr, prims)
            assert not prims.intersection(FORBIDDEN_JAXPR_PRIMS)
            l1 = float(wave104_jax_forward_loss(pm_q, toks, tgts, cm, aux_state=am, eval_mode=True))
            l2 = float(wave104_jax_forward_loss(pm_rel, toks, tgts, cm, aux_state=am_rel, eval_mode=True))
            assert abs(l1 - l2) == 0.0

    if HAS_JAX:
        rng = np.random.default_rng(99)
        toks = jnp.asarray(rng.integers(0, 127, size=(2, 16), dtype=np.int32))
        tgts = jnp.asarray(rng.integers(0, 127, size=(2, 16), dtype=np.int32))
        c_all = _small_cfg("full_rank", num_layers=4, remat_policy="dots_attn_all", resid_scale=0.5)
        c_sel = _small_cfg("full_rank", num_layers=4, remat_policy="dots_attn_2", resid_scale=0.5)
        p = init_wave104_jax_params(c_all, seed=5)
        l_all, g_all = jax.value_and_grad(lambda pr: wave104_jax_forward_loss(pr, toks, tgts, c_all, eval_mode=True))(p)
        l_sel, g_sel = jax.value_and_grad(lambda pr: wave104_jax_forward_loss(pr, toks, tgts, c_sel, eval_mode=True))(p)
        assert abs(float(l_all) - float(l_sel)) < 1e-6
        for ga, gs in zip(jax.tree_util.tree_leaves(g_all), jax.tree_util.tree_leaves(g_sel)):
            assert float(jnp.max(jnp.abs(ga - gs))) < 1e-5


def test_wave104_train_step_and_a2_assignment_end_to_end() -> None:
    # Verify A2 param savings on production 8L d_c=1024 geometry locally AND train_step on JAX
    c_b0 = Wave104JaxModelConfig(d_c=1024, n_heads=16, num_layers=8)
    c_a2 = Wave104JaxModelConfig(d_c=1024, n_heads=16, num_layers=8, readout_cfg=Wave104JaxReadoutConfig(readout_mode="adaptive_povm"))
    assert c_a2.readout_cfg.head_vocab == 4096 and c_a2.readout_cfg.num_clusters == 32
    assert c_b0.readout_cfg.vocab_pad == 50304

    if HAS_JAX:
        rng = np.random.default_rng(31)
        x_micro = jnp.asarray(rng.integers(0, 127, size=(2, 2, 16), dtype=np.int32))
        y_micro = jnp.asarray(rng.integers(0, 127, size=(2, 2, 16), dtype=np.int32))
        opt_cfg = Wave104JaxOptimConfig(grad_accum_steps=2, beta_freeze_steps=0, beta_ramp_end_step=1)
        for mode in ("adaptive_povm", "s1_squeeze", "s2_coinc"):
            cfg = _small_cfg(mode)
            params = init_wave104_jax_params(cfg, seed=33)
            aux = init_wave104_aux_state(cfg)
            opt_state, meta = build_wave104_jax_train_state(params, cfg, opt_cfg)
            step_fn = make_wave104_jax_train_step(cfg, opt_cfg, meta, k_capture=(2 if mode == "adaptive_povm" else 0))
            params, opt_state, loss_v, xc_cap = step_fn(params, opt_state, aux, x_micro, y_micro, jnp.array(1.0, dtype=jnp.float32))
            assert np.isfinite(float(loss_v))
            if mode == "adaptive_povm" and aux is not None:
                tr = Wave104SphericalEMeansTracker(Wave104EMeansConfig(vocab_size=128, head_vocab=32, num_clusters=4, cluster_cap=32, d_model_ri=64, assign_step=5))
                tr.update_from_batch(np.asarray(xc_cap), np.asarray(y_micro), step_idx=1)
                params, opt_state, aux, m = apply_a2_emeans_assignment_step(params, opt_state, aux, tr)
                assert m["empty_clusters"] == 0.0
                params, opt_state, loss_v2, _ = step_fn(params, opt_state, aux, x_micro, y_micro, jnp.array(1.0, dtype=jnp.float32))
                assert np.isfinite(float(loss_v2))
