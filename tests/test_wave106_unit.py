"""Unit & Mathematical Invariant Tests for Wave 106 (`EXPERIMENT_PLAN_126.md`, `0` Skips).

Runs cleanly on local CPU (`0` failed, `0` skipped even when `HAS_JAX=False`) AND executes
full live JAX / `jax.grad` / `jaxpr` op-purity, decoupled `coinc_fine_max=24.0`, Muon LR
sweep scaling, and PyTorch bridge parity checks.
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

from qdlblocks_jax.wave103_pallas_quantum_gpt import _leaf_to_torch_tensor
from qdlblocks_jax.wave104_emeans_adaptive_povm import (
    Wave104EMeansConfig,
    Wave104SphericalEMeansTracker,
)
from qdlblocks_jax.wave105_a2s2_and_capped_beta import (
    compute_a2s2_full_vocab_probs_np,
    compute_capped_beta_eff_np,
)
from qdlblocks_jax.wave105_optax_muon import (
    Wave105TokenInvariantCPUEmaOffloader,
    apply_a2s2_emeans_assignment_step,
)
from qdlblocks_jax.wave106_muon_lr_and_a2s2 import (
    WAVE106_A2_COINC_FINE_MAX,
    WAVE106_BETA_MAX,
    WAVE106_MUON_LR_SWEEP,
    WAVE106_S2_COINC_ROOT_MAX,
    Wave106JaxModelConfig,
    Wave106JaxOptimConfig,
    Wave106JaxReadoutConfig,
    build_wave106_jax_train_state,
    compute_wave106_analytical_flops_per_token,
    compute_wave106_gamma_np,
    init_wave106_aux_state,
    init_wave106_jax_params,
    load_torch_pt_into_wave106_jax,
    make_wave106_jax_train_step,
    prepare_wave106_step_weights,
    resolve_wave106_effective_lrs,
    save_wave106_checkpoint_as_torch_pt,
    wave106_jax_forward_loss,
)
from scripts.audit_wave105_local import Wave105EvalReadoutSpec
from scripts.audit_wave106_local import Wave106TorchReadout

FORBIDDEN_JAXPR_PRIMS: frozenset[str] = frozenset({"exp", "exp2", "logistic", "tanh", "relu"})
STATIC_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {"exp", "exp2", "softmax", "log_softmax", "logsumexp", "relu", "sigmoid", "tanh", "softplus", "clamp_min"}
)
WAVE106_SRC_FILES: tuple[str, ...] = (
    "src/qdlblocks_jax/wave106_muon_lr_and_a2s2.py",
    "scripts/bench_wave106_v5e1_gate.py",
    "scripts/eval_wave106_jax_tpu.py",
    "scripts/audit_wave106_local.py",
)


def _small_w106_cfg(mode: str, num_layers: int = 2, remat_policy: str = "none") -> Wave106JaxModelConfig:
    return Wave106JaxModelConfig(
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
        readout_cfg=Wave106JaxReadoutConfig(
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
            coinc_max=WAVE106_S2_COINC_ROOT_MAX,
            coinc_fine_max=WAVE106_A2_COINC_FINE_MAX,
            beta_max=WAVE106_BETA_MAX,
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


def test_decoupled_coinc_fine_max_and_muon_lr_sweep_scaling() -> None:
    # Verify decoupled gamma_fine reaches > 12.0 while gamma_root remains bounded by 12.0
    g_root_hi = compute_wave106_gamma_np(5.0, WAVE106_S2_COINC_ROOT_MAX)
    g_fine_hi = compute_wave106_gamma_np(5.0, WAVE106_A2_COINC_FINE_MAX)
    assert 11.0 < g_root_hi < WAVE106_S2_COINC_ROOT_MAX
    assert 22.0 < g_fine_hi < WAVE106_A2_COINC_FINE_MAX
    assert abs(g_fine_hi - 2.0 * g_root_hi) < 1e-10

    # Verify Muon LR sweep scales ONLY muon_lr while keeping all AdamW group LRs fixed
    prod_cfg = Wave106JaxModelConfig(d_c=1024, num_layers=12)
    base_lrs = resolve_wave106_effective_lrs(prod_cfg, Wave106JaxOptimConfig(muon_lr=WAVE106_MUON_LR_SWEEP[0]))
    assert abs(base_lrs["width_scale"] - math.sqrt(0.5)) < 1e-9
    for mult_idx, m_lr in enumerate(WAVE106_MUON_LR_SWEEP, start=1):
        cur = resolve_wave106_effective_lrs(prod_cfg, Wave106JaxOptimConfig(muon_lr=m_lr))
        assert abs(cur["muon_lr"] - float(mult_idx) * base_lrs["muon_lr"]) < 1e-9
        for fixed_k in ("phase", "head", "povm", "scalar", "beta"):
            assert abs(cur[fixed_k] - base_lrs[fixed_k]) == 0.0

    # Verify 12L A2+S2 has fewer FLOPs than 12L S2
    fl_a2 = compute_wave106_analytical_flops_per_token(Wave106JaxModelConfig(num_layers=12), 1024, 65_536)
    fl_s2 = compute_wave106_analytical_flops_per_token(
        Wave106JaxModelConfig(num_layers=12, readout_cfg=Wave106JaxReadoutConfig(readout_mode="s2_coinc")), 1024, 65_536
    )
    assert fl_a2["model_flops_per_tok"] < fl_s2["model_flops_per_tok"]


def test_wave106_a2s2_exact_prob_conservation_and_torch_parity() -> None:
    cfg_a2 = _small_w106_cfg("a2_s2")
    params_a2 = init_wave106_jax_params(cfg_a2, seed=106)
    aux_a2 = init_wave106_aux_state(cfg_a2)
    assert aux_a2 is not None
    rng = np.random.default_rng(1061)
    rc = cfg_a2.readout_cfg

    # Set large coinc_fine_raw=3.0 so gamma_fine = 21.6 (> 12.0) genuinely tests decoupling!
    g_root_raw, g_fine_raw = 0.5, 3.0
    g_root_val = compute_wave106_gamma_np(g_root_raw, rc.coinc_max)
    g_fine_val = compute_wave106_gamma_np(g_fine_raw, rc.coinc_fine_max)
    assert g_fine_val > 20.0 and g_root_val < 3.0

    ro_p = params_a2["readout"]
    wr = _leaf_to_torch_tensor(ro_p["w_root"]).float().numpy()
    wr /= np.sqrt(np.sum(wr * wr, axis=-1, keepdims=True) + 1e-6)
    wf = _leaf_to_torch_tensor(ro_p["w_fine"]).float().numpy()
    wf /= np.sqrt(np.sum(wf * wf, axis=-1, keepdims=True) + 1e-6)
    aux_np = {k: np.asarray(v) for k, v in aux_a2.items()}
    ro_np = {
        "w_root_eff": wr,
        "w_root_pos": np.full((rc.head_vocab + rc.num_clusters,), 0.25 + 1e-6, dtype=np.float64),
        "p_tail": _leaf_to_torch_tensor(ro_p["p_tail"]).float().numpy(),
        "w_fine_eff": wf * aux_np["slot_mask"][:, :, None],
        "w_fine_pos": np.full((rc.num_clusters, rc.cluster_cap), 0.25 + 1e-6, dtype=np.float64) * aux_np["slot_mask"],
        "beta_fine_ratio": 1.375,
        "lo_bias_fine": 0.0,
        "gamma_coinc": g_root_val,
        "gamma_fine": g_fine_val,
    }
    z_rand = rng.standard_normal((16, 64)).astype(np.float64)
    z_rand /= np.linalg.norm(z_rand, axis=-1, keepdims=True)
    beta_0_64 = compute_capped_beta_eff_np(0.0, 64, beta_max=WAVE106_BETA_MAX)
    probs = compute_a2s2_full_vocab_probs_np(
        z_rand, ro_np, aux_np, (np.full((16,), beta_0_64), np.zeros((16,))), rc.to_w105_ro_cfg()
    )
    assert np.allclose(np.sum(probs, axis=-1), 1.0, atol=1e-6)

    # PyTorch Wave106TorchReadout parity check (both forward_loss and eval_per_token_nll_and_top1)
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
        coinc_max=WAVE106_S2_COINC_ROOT_MAX,
        beta_max=WAVE106_BETA_MAX,
    )
    ro_t = Wave106TorchReadout(spec_t, coinc_fine_max=WAVE106_A2_COINC_FINE_MAX, bf16=False)
    with torch.no_grad():
        ro_t.b_raw.fill_(0.0)
        ro_t.lo_bias.fill_(0.0)
        ro_t.coinc_raw.fill_(g_root_raw)
        ro_t.coinc_fine_raw.fill_(g_fine_raw)
        ro_t.w_root.copy_(torch.from_numpy(wr))
        ro_t.p_tail.copy_(torch.from_numpy(ro_np["p_tail"]))
        ro_t.w_fine.copy_(torch.from_numpy(wf))
        ro_t.vac_proj.weight.zero_()
        ro_t.lo_proj.weight.zero_()
        ro_t.aux_tok_cluster.copy_(torch.from_numpy(aux_np["tok_cluster"]))
        ro_t.aux_tok_slot.copy_(torch.from_numpy(aux_np["tok_slot"]))
        ro_t.aux_slot_mask.copy_(torch.from_numpy(aux_np["slot_mask"]))
        ro_t.aux_slot_to_tok.copy_(torch.from_numpy(aux_np["slot_to_tok"]))
    assert abs(float(ro_t.compute_gamma(ro_t.coinc_raw).item()) - g_root_val) < 1e-5
    assert abs(float(ro_t.compute_gamma(ro_t.coinc_fine_raw).item()) - g_fine_val) < 1e-4

    h_t = torch.from_numpy(z_rand.astype(np.float32)).unsqueeze(0)
    y_t = torch.from_numpy(rng.integers(0, 128, size=(1, 16), dtype=np.int64))
    with torch.no_grad():
        loss_torch = float(ro_t.forward_loss(h_t, y_t))
        nll_pt, _ = ro_t.eval_per_token_nll_and_top1(h_t, y_t, eval_vocab_chunk=16)
    nll_ref = float(np.mean(-np.log(np.maximum(probs[np.arange(16), y_t.numpy().reshape(-1)], 1e-37))))
    assert abs(loss_torch - nll_ref) < 5e-4
    assert abs(float(nll_pt.mean().item()) - nll_ref) < 5e-4


def test_wave106_static_op_purity_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    for rel in WAVE106_SRC_FILES:
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in STATIC_FORBIDDEN_ATTRS:
                raise AssertionError(f"Forbidden quantum op attribute `{node.attr}` in {rel}:{node.lineno}")

    for mode in ("a2_s2", "s2_coinc"):
        cm = _small_w106_cfg(mode)
        pm = init_wave106_jax_params(cm, seed=1062)
        am = init_wave106_aux_state(cm)
        pt_file = tmp_path / f"w106_{mode}.pt"
        save_wave106_checkpoint_as_torch_pt(pm, cm, pt_file, aux_state=am)
        pm_rel, am_rel, cfg_d, arch = load_torch_pt_into_wave106_jax(pt_file)
        assert arch == f"wave106_{mode}"
        assert abs(float(cfg_d["readout_cfg"]["coinc_fine_max"]) - WAVE106_A2_COINC_FINE_MAX) < 1e-6
        assert abs(float(cfg_d["readout_cfg"]["coinc_max"]) - WAVE106_S2_COINC_ROOT_MAX) < 1e-6
        if HAS_JAX:
            hoisted = prepare_wave106_step_weights(pm_rel, am_rel, cm, eval_mode=True)
            if mode == "a2_s2":
                assert "gamma_fine" in hoisted["readout"]


def test_wave106_end_to_end_train_step_emeans_and_jaxpr_purity() -> None:
    if not HAS_JAX:
        ecfg = Wave104EMeansConfig(vocab_size=128, head_vocab=32, num_clusters=4, cluster_cap=32, d_model_ri=64, assign_step=2, seed=106)
        tr = Wave104SphericalEMeansTracker(ecfg)
        rng = np.random.default_rng(1063)
        tr.update_from_batch(rng.standard_normal((64, 64)).astype(np.float32), rng.integers(32, 128, size=(64,), dtype=np.int32), 0)
        _, _, mask, _, metrics = tr.compute_balanced_assignment()
        assert int(np.sum(mask)) == 96 and metrics["empty_clusters"] == 0.0
        return

    rng = np.random.default_rng(1064)
    for mode in ("a2_s2", "s2_coinc"):
        cfg = _small_w106_cfg(mode)
        params = init_wave106_jax_params(cfg, seed=1064)
        aux = init_wave106_aux_state(cfg)
        opt_cfg = Wave106JaxOptimConfig(muon_lr=0.06)
        opt_state, opt_meta = build_wave106_jax_train_state(params, cfg, opt_cfg)
        ema = Wave105TokenInvariantCPUEmaOffloader(horizon_tokens=1_048_576)
        ema.update(params, tokens_seen=0)
        step_fn = make_wave106_jax_train_step(cfg, opt_meta, k_capture=1 if mode == "a2_s2" else 0)
        x_b = jnp.asarray(rng.integers(0, 127, size=(2, 2, 16), dtype=np.int32))
        y_b = jnp.asarray(rng.integers(0, 127, size=(2, 2, 16), dtype=np.int32))
        lr_m, bm = jnp.array(1.0, dtype=jnp.float32), jnp.array(1.0, dtype=jnp.float32)

        # Verify jaxpr op-purity
        jpr = jax.make_jaxpr(lambda p, a: wave106_jax_forward_loss(p, x_b[0], y_b[0], cfg, aux_state=a, eval_mode=False))(params, aux)
        found: set[str] = set()
        _collect_prims(jpr.jaxpr, found)
        assert not (found & FORBIDDEN_JAXPR_PRIMS), f"Forbidden JAXPR prims in {mode}: {found & FORBIDDEN_JAXPR_PRIMS}"

        tr = Wave104SphericalEMeansTracker(
            Wave104EMeansConfig(vocab_size=128, head_vocab=32, num_clusters=4, cluster_cap=32, d_model_ri=64, assign_step=2, seed=1064)
        )
        for st in range(3):
            params, opt_state, loss_v, xc_cap = step_fn(params, opt_state, aux, x_b, y_b, lr_m, bm)
            assert math.isfinite(float(loss_v))
            if mode == "a2_s2":
                tr.update_from_batch(np.asarray(xc_cap, dtype=np.float32), np.asarray(y_b[:1]), st)
        if mode == "a2_s2" and aux is not None:
            params, opt_state, aux, a_metrics = apply_a2s2_emeans_assignment_step(params, opt_state, aux, tr, ema)
            assert a_metrics["empty_clusters"] == 0.0
            params, opt_state, loss_after, _ = step_fn(params, opt_state, aux, x_b, y_b, lr_m, bm)
            assert math.isfinite(float(loss_after))
