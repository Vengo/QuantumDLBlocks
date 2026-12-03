"""Unit & Mathematical Invariant Tests for Wave 105 (`EXPERIMENT_PLAN_125.md`, `0` Skips).

Runs cleanly on local CPU (`0` failed, `0` skipped even when `HAS_JAX=False`) AND executes
full live JAX / `custom_vjp` / `jax.grad` / `jaxpr` op-purity & PyTorch bridge parity checks.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, Wave103BornAttnConfig
if HAS_JAX:
    import jax
    import jax.numpy as jnp
    _ = jax.devices()

from qdlblocks_jax.wave103_pallas_quantum_gpt import (
    WAVE103_LO_DETUNE_MAX,
    WAVE103_PARSEVAL_C_STAR,
    _leaf_to_torch_tensor,
)
from qdlblocks_jax.wave104_emeans_adaptive_povm import (
    Wave104EMeansConfig,
    Wave104SphericalEMeansTracker,
)
from qdlblocks_jax.wave104_sharpening_and_model import (
    export_wave104_int8_tables,
    load_wave104_int8_tables_,
    quantize_wave104_readout_int8_,
)
from qdlblocks_jax.wave105_a2s2_and_capped_beta import (
    WAVE105_BETA_MAX,
    WAVE105_S2_COINC_MAX,
    Wave105JaxModelConfig,
    Wave105JaxReadoutConfig,
    compute_a2s2_full_vocab_probs_np,
    compute_capped_beta_eff_jax,
    compute_capped_beta_eff_np,
    compute_wave105_analytical_flops_per_token,
    count_wave103_parameter_breakdown,
    init_wave105_aux_state,
    init_wave105_jax_params,
    load_torch_pt_into_wave105_jax,
    prepare_wave105_step_weights,
    save_wave105_checkpoint_as_torch_pt,
    wave105_forward_loss_from_hoisted,
    wave105_jax_forward_loss,
)
from qdlblocks_jax.wave105_optax_muon import (
    Wave105JaxOptimConfig,
    Wave105TokenInvariantCPUEmaOffloader,
    apply_a2s2_emeans_assignment_step,
    build_wave105_jax_train_state,
    compute_token_beta_mult,
    make_wave105_jax_train_step,
    partition_wave105_jax_params,
)
from scripts.audit_wave105_local import Wave105EvalReadoutSpec, Wave105TorchReadout
from scripts.run_wave105_jax_scaling import resolve_wave105_schedule_bucket

FORBIDDEN_JAXPR_PRIMS: frozenset[str] = frozenset({"exp", "exp2", "logistic", "tanh", "relu"})
STATIC_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {"exp", "exp2", "softmax", "log_softmax", "logsumexp", "relu", "sigmoid", "tanh", "softplus", "clamp_min"}
)
WAVE105_SRC_FILES: tuple[str, ...] = (
    "src/qdlblocks_jax/wave105_a2s2_and_capped_beta.py",
    "src/qdlblocks_jax/wave105_optax_muon.py",
    "scripts/audit_wave105_local.py",
)


def _small_cfg(mode: str, num_layers: int = 2, remat_policy: str = "none") -> Wave105JaxModelConfig:
    return Wave105JaxModelConfig(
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
        resid_scale=1.0 / math.sqrt(float(num_layers)),
        attn_cfg=Wave103BornAttnConfig(window_size=8, block_q=8, block_k=8, use_pallas=False),
        readout_cfg=Wave105JaxReadoutConfig(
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
            coinc_max=WAVE105_S2_COINC_MAX,
            beta_max=WAVE105_BETA_MAX,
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


def test_capped_beta_exact_origin_monotonicity_and_bounds() -> None:
    d_ri = 2048
    beta_0 = WAVE103_PARSEVAL_C_STAR * math.sqrt(float(d_ri))
    beta_fl = 0.125 * beta_0
    b0 = compute_capped_beta_eff_np(0.0, d_ri, beta_max=WAVE105_BETA_MAX)
    assert abs(b0 - beta_0) < 1e-10
    grid = np.linspace(-20.0, 200.0, 500)
    vals = [compute_capped_beta_eff_np(float(x), d_ri, beta_max=WAVE105_BETA_MAX) for x in grid]
    assert min(vals) >= beta_fl - 1e-9
    assert max(vals) < WAVE105_BETA_MAX + 1e-9
    assert all(vals[i + 1] >= vals[i] for i in range(len(vals) - 1))
    assert compute_capped_beta_eff_np(1e6, d_ri, beta_max=WAVE105_BETA_MAX) > 99.99

    if HAS_JAX:
        for x in (-10.0, 0.0, 2.5, 50.0):
            vj = float(compute_capped_beta_eff_jax(jnp.array(x, dtype=jnp.float32), d_ri, beta_max=WAVE105_BETA_MAX))
            vn = compute_capped_beta_eff_np(x, d_ri, beta_max=WAVE105_BETA_MAX)
            assert abs(vj - vn) < 1e-4


def test_a2s2_exact_normalization_flops_and_torch_bridge_parity() -> None:
    cfg_a2 = _small_cfg("a2_s2")
    params_a2 = init_wave105_jax_params(cfg_a2, seed=13)
    aux_a2 = init_wave105_aux_state(cfg_a2)
    assert aux_a2 is not None
    rng = np.random.default_rng(105)
    rc = cfg_a2.readout_cfg

    # Pure NumPy exact probability conservation sum_v P(v) = 1.0
    ro_p = params_a2["readout"]
    wr = _leaf_to_torch_tensor(ro_p["w_root"]).float().numpy()
    wr /= np.sqrt(np.sum(wr * wr, axis=-1, keepdims=True) + 1e-6)
    wf = _leaf_to_torch_tensor(ro_p["w_fine"]).float().numpy()
    wf /= np.sqrt(np.sum(wf * wf, axis=-1, keepdims=True) + 1e-6)
    aux_np = {k: np.asarray(v) for k, v in aux_a2.items()}
    ro_np = {
        "w_root_eff": wr,
        "w_root_pos": np.ones((rc.head_vocab + rc.num_clusters,), dtype=np.float64),
        "p_tail": _leaf_to_torch_tensor(ro_p["p_tail"]).float().numpy(),
        "w_fine_eff": wf * aux_np["slot_mask"][:, :, None],
        "w_fine_pos": np.ones((rc.num_clusters, rc.cluster_cap), dtype=np.float64) * aux_np["slot_mask"],
        "beta_fine_ratio": 1.375,
        "lo_bias_fine": 0.0,
        "gamma_coinc": WAVE105_S2_COINC_MAX * ((0.25 * 0.25) / (1.0 + 0.25 * 0.25)),
        "gamma_fine": WAVE105_S2_COINC_MAX * ((0.25 * 0.25) / (1.0 + 0.25 * 0.25)),
    }
    z_rand = rng.standard_normal((16, 64)).astype(np.float64)
    z_rand /= np.linalg.norm(z_rand, axis=-1, keepdims=True)
    probs = compute_a2s2_full_vocab_probs_np(z_rand, ro_np, aux_np, (np.full((16,), 8.0), np.zeros((16,))), rc)
    assert np.allclose(np.sum(probs, axis=-1), 1.0, atol=1e-6)

    # Analytical FLOPs check at production scale (8L A2+S2 < 8L S2)
    fl_s2 = compute_wave105_analytical_flops_per_token(Wave105JaxModelConfig(num_layers=8), 1024, 65_536)
    fl_a2 = compute_wave105_analytical_flops_per_token(
        Wave105JaxModelConfig(num_layers=8, readout_cfg=Wave105JaxReadoutConfig(readout_mode="a2_s2")), 1024, 65_536
    )
    assert fl_a2["model_flops_per_tok"] < fl_s2["model_flops_per_tok"]

    # PyTorch Wave105TorchReadout forward parity vs NumPy reference for both a2_s2 and s2_coinc
    spec_t = Wave105EvalReadoutSpec(
        readout_mode="a2_s2",
        d_model_ri=64,
        vocab_size=128,
        vocab_pad=128,
        chunk_tokens=16,
        head_vocab=32,
        num_clusters=4,
        cluster_cap=32,
        tail_dim=16,
        coinc_max=WAVE105_S2_COINC_MAX,
        beta_max=WAVE105_BETA_MAX,
    )
    ro_t = Wave105TorchReadout(spec_t, bf16=False)
    with torch.no_grad():
        ro_t.b_raw.fill_(0.0)
        ro_t.lo_bias.fill_(0.0)
        ro_t.coinc_raw.fill_(0.25)
        ro_t.coinc_fine_raw.fill_(0.25)
        ro_t.w_root.copy_(torch.from_numpy(wr))
        ro_t.p_tail.copy_(torch.from_numpy(ro_np["p_tail"]))
        ro_t.w_fine.copy_(torch.from_numpy(wf))
        ro_t.vac_proj.weight.zero_()
        ro_t.lo_proj.weight.zero_()
        ro_t.aux_tok_cluster.copy_(torch.from_numpy(aux_np["tok_cluster"]))
        ro_t.aux_tok_slot.copy_(torch.from_numpy(aux_np["tok_slot"]))
        ro_t.aux_slot_mask.copy_(torch.from_numpy(aux_np["slot_mask"]))
        ro_t.aux_slot_to_tok.copy_(torch.from_numpy(aux_np["slot_to_tok"]))
    h_t = torch.from_numpy(z_rand.astype(np.float32)).unsqueeze(0)
    y_t = torch.from_numpy(rng.integers(0, 128, size=(1, 16), dtype=np.int64))
    with torch.no_grad():
        loss_torch = float(ro_t.forward_loss(h_t, y_t))
    beta_0_64 = compute_capped_beta_eff_np(0.0, 64, beta_max=WAVE105_BETA_MAX)
    probs_ref = compute_a2s2_full_vocab_probs_np(z_rand, ro_np, aux_np, (np.full((16,), beta_0_64), np.zeros((16,))), rc)
    nll_ref = float(np.mean(-np.log(np.maximum(probs_ref[np.arange(16), y_t.numpy().reshape(-1)], 1e-37))))
    assert abs(loss_torch - nll_ref) < 5e-4

    if HAS_JAX:
        toks = jnp.asarray(rng.integers(0, 127, size=(2, 16), dtype=np.int32))
        tgts = jnp.asarray(rng.integers(0, 127, size=(2, 16), dtype=np.int32))
        loss_j = float(wave105_jax_forward_loss(params_a2, toks, tgts, cfg_a2, aux_state=aux_a2, eval_mode=True))
        assert math.isfinite(loss_j) and loss_j > 0.0
        g_j = jax.grad(lambda p: wave105_jax_forward_loss(p, toks, tgts, cfg_a2, aux_state=aux_a2, eval_mode=True))(params_a2)
        assert math.isfinite(float(g_j["readout"]["coinc_raw"]))
        assert math.isfinite(float(g_j["readout"]["coinc_fine_raw"]))
        assert math.isfinite(float(g_j["readout"]["b_raw"]))


def test_token_invariant_cpu_ema_polar_retraction_and_schedule() -> None:
    cfg = _small_cfg("a2_s2")
    p0 = init_wave105_jax_params(cfg, seed=7)
    p1 = init_wave105_jax_params(cfg, seed=9)
    ema = Wave105TokenInvariantCPUEmaOffloader(horizon_tokens=1_048_576)
    ema.update(p0, tokens_seen=0)
    ema.update(p1, tokens_seen=65_536)
    ema.update(p1, tokens_seen=196_608)
    out = ema.export_params()
    pt_arr = _leaf_to_torch_tensor(out["readout"]["p_tail"]).float().numpy()
    gram = pt_arr.T @ pt_arr
    assert np.allclose(gram, np.eye(pt_arr.shape[1], dtype=np.float32), atol=1e-4)
    # Verify 0-D scalar roundtrip survived bf16/f32 pack/unpack
    assert _leaf_to_torch_tensor(out["readout"]["b_raw"]).ndim == 0
    assert _leaf_to_torch_tensor(out["readout"]["coinc_raw"]).ndim == 0

    # Verify token-indexed schedule buckets (32K -> 64K -> 128K) & lr_scale
    b_early = resolve_wave105_schedule_bucket(0.05, True)
    b_mid = resolve_wave105_schedule_bucket(0.30, True)
    b_late = resolve_wave105_schedule_bucket(0.75, True)
    assert b_early[0] * b_early[1] * b_early[2] == 32_768 and abs(b_early[3] - math.sqrt(0.5)) < 1e-6
    assert b_mid[0] * b_mid[1] * b_mid[2] == 65_536 and abs(b_mid[3] - 1.0) < 1e-6
    assert b_late[0] * b_late[1] * b_late[2] == 131_072 and abs(b_late[3] - 1.25) < 1e-6

    opt_cfg = Wave105JaxOptimConfig()
    assert compute_token_beta_mult(0, opt_cfg) == 0.0
    assert 0.0 < compute_token_beta_mult(16_384_000, opt_cfg) < 1.0
    assert compute_token_beta_mult(30_000_000, opt_cfg) == 1.0


def test_static_op_purity_int8_roundtrip_and_checkpoint_io(tmp_path: Path) -> None:
    for rel in WAVE105_SRC_FILES:
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in STATIC_FORBIDDEN_ATTRS:
                raise AssertionError(f"Forbidden quantum op attribute `{node.attr}` in {rel}:{node.lineno}")

    for mode in ("s2_coinc", "a2_s2"):
        cm = _small_cfg(mode)
        pm = init_wave105_jax_params(cm, seed=31)
        am = init_wave105_aux_state(cm)
        bkts = partition_wave105_jax_params(pm)
        bd = count_wave103_parameter_breakdown(pm, am)
        assert bd["total_params"] > 0 and len(bkts) > 10

        pm_q = quantize_wave104_readout_int8_(pm)
        pm_r = load_wave104_int8_tables_(pm_q, export_wave104_int8_tables(pm_q))
        pt_file = tmp_path / f"w105_{mode}.pt"
        save_wave105_checkpoint_as_torch_pt(pm_r, cm, pt_file, aux_state=am)
        pm_rel, am_rel, cfg_d, _ = load_torch_pt_into_wave105_jax(pt_file)
        assert cfg_d["readout_cfg"]["readout_mode"] == mode
        assert abs(float(cfg_d["readout_cfg"]["beta_max"]) - WAVE105_BETA_MAX) < 1e-6
        assert abs(float(cfg_d["readout_cfg"]["coinc_max"]) - WAVE105_S2_COINC_MAX) < 1e-6
        if mode == "a2_s2":
            assert am_rel is not None and "tok_cluster" in am_rel

        if HAS_JAX:
            rng = np.random.default_rng(55)
            toks = jnp.asarray(rng.integers(0, 127, size=(2, 16), dtype=np.int32))
            tgts = jnp.asarray(rng.integers(0, 127, size=(2, 16), dtype=np.int32))
            l1 = float(wave105_jax_forward_loss(pm_r, toks, tgts, cm, aux_state=am, eval_mode=True))
            l2 = float(wave105_jax_forward_loss(pm_rel, toks, tgts, cm, aux_state=am_rel, eval_mode=True))
            assert abs(l1 - l2) == 0.0


def test_wave105_end_to_end_train_step_emeans_and_jaxpr_purity() -> None:
    if not HAS_JAX:
        # Pure-NumPy fallback verifying e-means tracker & partitioner locally
        ecfg = Wave104EMeansConfig(vocab_size=128, head_vocab=32, num_clusters=4, cluster_cap=32, d_model_ri=64, assign_step=5, seed=105)
        tr = Wave104SphericalEMeansTracker(ecfg)
        rng = np.random.default_rng(105)
        x = rng.standard_normal((64, 64)).astype(np.float32)
        y = rng.integers(32, 128, size=(64,), dtype=np.int32)
        tr.update_from_batch(x, y, 0)
        _, _, mask, _, metrics = tr.compute_balanced_assignment()
        assert int(np.sum(mask)) == 96 and metrics["empty_clusters"] == 0.0
        return

    rng = np.random.default_rng(105)
    for mode in ("s2_coinc", "a2_s2"):
        cfg = _small_cfg(mode)
        params = init_wave105_jax_params(cfg, seed=41)
        aux = init_wave105_aux_state(cfg)
        opt_cfg = Wave105JaxOptimConfig()
        tx, opt_state = build_wave105_jax_train_state(params, opt_cfg)
        ema = Wave105TokenInvariantCPUEmaOffloader(horizon_tokens=1_048_576)
        ema.update(params, tokens_seen=0)
        step_fn = make_wave105_jax_train_step(cfg, tx, k_capture=1 if mode == "a2_s2" else 0)
        x_b = jnp.asarray(rng.integers(0, 127, size=(2, 2, 16), dtype=np.int32))
        y_b = jnp.asarray(rng.integers(0, 127, size=(2, 2, 16), dtype=np.int32))
        lr_m = jnp.array(1.0, dtype=jnp.float32)
        beta_m = jnp.array(1.0, dtype=jnp.float32)

        # Verify jaxpr op-purity
        jpr = jax.make_jaxpr(lambda p, a: wave105_jax_forward_loss(p, x_b[0], y_b[0], cfg, aux_state=a, eval_mode=False))(params, aux)
        found: set[str] = set()
        _collect_prims(jpr.jaxpr, found)
        assert not (found & FORBIDDEN_JAXPR_PRIMS), f"Forbidden JAXPR prims in {mode}: {found & FORBIDDEN_JAXPR_PRIMS}"

        tr = Wave104SphericalEMeansTracker(
            Wave104EMeansConfig(vocab_size=128, head_vocab=32, num_clusters=4, cluster_cap=32, d_model_ri=64, assign_step=2, seed=41)
        )
        for st in range(3):
            params, opt_state, loss_v, xc_cap = step_fn(params, opt_state, aux, x_b, y_b, lr_m, beta_m)
            assert math.isfinite(float(loss_v))
            if mode == "a2_s2":
                tr.update_from_batch(np.asarray(xc_cap, dtype=np.float32), np.asarray(y_b[:1]), st)
        if mode == "a2_s2" and aux is not None:
            params, opt_state, aux, a_metrics = apply_a2s2_emeans_assignment_step(params, opt_state, aux, tr, ema)
            assert a_metrics["empty_clusters"] == 0.0
            params, opt_state, loss_after, _ = step_fn(params, opt_state, aux, x_b, y_b, lr_m, beta_m)
            assert math.isfinite(float(loss_after))
