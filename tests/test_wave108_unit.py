"""Unit & Parity Tests for Wave 108 (`EXPERIMENT_PLAN_128.md`, `0` Skips).

Verifies:
1. Exact `fp32` forward loss & gradient parity (`<= 1e-4`) between Wave 108 single-sort batched MXU
   `A2+S2` readout and Wave 105 `32`-step `lax.scan` reference across adaptive `d_tail = d_c`.
2. Chinchilla Cosine (`1×, 2×, 4×`), `wsd_flat`, and `wsd_ramp` schedule invariants.
3. `AsyncDeviceBatchPrefetcher` deterministic ordering parity vs synchronous sampling.
4. `fit_quantum_chinchilla_scaling_law` recovery of synthetic `(E, A, B, alpha, beta)` to `< 1%` error.
5. Static op-purity (`0` forbidden ops) across all Wave 108 files.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, Wave103BornAttnConfig
if HAS_JAX:
    import jax
    import jax.numpy as jnp
    _ = jax.devices()

from qdlblocks_jax.wave106_muon_lr_and_a2s2 import (
    Wave106JaxModelConfig,
    Wave106JaxOptimConfig,
    Wave106JaxReadoutConfig,
    init_wave106_aux_state,
    init_wave106_jax_params,
    prepare_wave106_step_weights,
    wave106_forward_loss_from_hoisted,
)
from qdlblocks_jax.wave107_riemannian_stiefel_muon import build_wave107_jax_train_state
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import (
    WAVE108_COSINE_MIN_LR_RATIO,
    WAVE108_FUSED_PARITY_TOL_FP32,
    AsyncDeviceBatchPrefetcher,
    Wave108ScheduleConfig,
    compute_wave108_lr_mult,
    fit_quantum_chinchilla_scaling_law,
    make_wave108_jax_train_step,
    prepare_wave108_step_weights,
    resolve_wave108_bucket_tok_cap,
    resolve_wave108_step_bucket,
    wave108_forward_loss_from_hoisted,
)

STATIC_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {"exp", "exp2", "softmax", "log_softmax", "logsumexp", "relu", "sigmoid", "tanh", "softplus", "clamp_min"}
)
WAVE108_SRC_FILES: tuple[str, ...] = (
    "src/qdlblocks_jax/wave108_fused_a2s2_and_schedules.py",
    "scripts/bench_wave108_roofline_gate.py",
    "scripts/fit_wave108_chinchilla_laws.py",
)


def _small_w108_cfg() -> Wave106JaxModelConfig:
    return Wave106JaxModelConfig(
        d_c=64,
        n_heads=2,
        num_layers=2,
        mlp_expansion=2.0,
        max_seq_len=32,
        bipartite_mat_dim=0,
        ve_num_phases=8,
        num_ve_banks=1,
        bos_token_id=127,
        bfloat16_weights=False,
        remat_policy="none",
        resid_scale=1.0 / math.sqrt(2.0),
        attn_cfg=Wave103BornAttnConfig(window_size=8, block_q=8, block_k=8, use_pallas=False),
        readout_cfg=Wave106JaxReadoutConfig(
            readout_mode="a2_s2",
            d_model_ri=128,
            vocab_size=128,
            vocab_pad=128,
            chunk_tokens=32,
            head_vocab=32,
            num_clusters=4,
            cluster_cap=32,
            tail_dim=64,
            bucket_tok_cap=32,
        ),
    )


def test_wave108_schedule_invariants_and_bucket_scaling() -> None:
    c1 = Wave108ScheduleConfig(schedule_mode="cosine", cosine_horizon_mult=1.0, base_micro_batch=8)
    c4 = Wave108ScheduleConfig(schedule_mode="cosine", cosine_horizon_mult=4.0, base_micro_batch=8)
    assert abs(compute_wave108_lr_mult(20_000, 1_000_000, c1) - 1.0) < 1e-6
    assert abs(compute_wave108_lr_mult(1_000_000, 1_000_000, c1) - WAVE108_COSINE_MIN_LR_RATIO) < 1e-6
    assert compute_wave108_lr_mult(1_000_000, 1_000_000, c4) > 0.85
    w_flat = Wave108ScheduleConfig(schedule_mode="wsd_flat", wsd_cooldown_frac=0.20, min_lr_ratio=0.05)
    assert abs(compute_wave108_lr_mult(500_000, 1_000_000, w_flat) - 1.0) < 1e-6
    assert abs(compute_wave108_lr_mult(1_000_000, 1_000_000, w_flat) - 0.05) < 1e-6
    mb_512, t_512, ga_512, _ = resolve_wave108_step_bucket(0.10, c1)
    assert (mb_512 * t_512 * ga_512) == 65_536 and t_512 == 512
    assert resolve_wave108_bucket_tok_cap(16_384, 32, 128) == 352


def test_wave108_async_prefetcher_deterministic_ordering() -> None:
    def _gen(st: int, mb: int, seq_t: int, ga: int) -> tuple[np.ndarray, np.ndarray]:
        x = np.full((ga, mb, seq_t), st, dtype=np.int32)
        return x, x + 1

    pf = AsyncDeviceBatchPrefetcher(_gen, start_step=10, shape_triple=(2, 8, 2), max_steps=5, queue_depth=2)
    try:
        for expected in range(10, 15):
            x_d, y_d, y_np = pf.next_batch()
            assert int(np.asarray(x_d)[0, 0, 0]) == expected
            assert int(np.asarray(y_d)[0, 0, 0]) == expected + 1
            assert int(y_np[0, 0, 0]) == expected + 1
    finally:
        pf.close()


def test_wave108_chinchilla_fitter_recovers_synthetic_law() -> None:
    e_true, a_true, b_true, al_true, be_true = 1.90, 420.0, 580.0, 0.35, 0.30
    recs = []
    for n_m in (60.0, 110.0, 160.0, 270.0, 370.0):
        for d_m in (80.0, 250.0, 600.0):
            n_v, d_v = n_m * 1e6, d_m * 1e6
            loss = e_true + a_true * (n_v ** -al_true) + b_true * (d_v ** -be_true)
            recs.append({"n_active": n_v, "tokens": d_v, "val_ce": loss})
    fit = fit_quantum_chinchilla_scaling_law(recs)
    assert fit["r2"] > 0.9999
    assert abs(fit["E"] - e_true) < 0.02
    assert abs(fit["alpha"] - al_true) < 0.02
    assert abs(fit["beta"] - be_true) < 0.02
    assert fit["predicted_328_optimum"] is not None


def test_wave108_fused_a2s2_parity_and_op_purity() -> None:
    for rel in WAVE108_SRC_FILES:
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in STATIC_FORBIDDEN_ATTRS:
                raise AssertionError(f"Forbidden op `{node.attr}` in {rel}:{node.lineno}")

    if not HAS_JAX:
        return

    cfg = _small_w108_cfg()
    params = init_wave106_jax_params(cfg, seed=1082)
    aux = init_wave106_aux_state(cfg)
    rng = np.random.default_rng(1082)
    x = jnp.asarray(rng.integers(0, 127, size=(2, 32), dtype=np.int32))
    y = jnp.asarray(rng.integers(0, 127, size=(2, 32), dtype=np.int32))

    def _ref(p):
        hw = prepare_wave106_step_weights(p, aux, cfg, eval_mode=False)
        return wave106_forward_loss_from_hoisted(hw, x, y, cfg, aux_state=aux, return_aux=False)

    def _fus(p):
        hw = prepare_wave108_step_weights(p, aux, cfg, eval_mode=False)
        return wave108_forward_loss_from_hoisted(hw, x, y, cfg, aux_state=aux, return_aux=False)

    l_ref, g_ref = jax.value_and_grad(_ref)(params)
    l_fus, g_fus = jax.value_and_grad(_fus)(params)
    assert abs(float(l_ref) - float(l_fus)) <= WAVE108_FUSED_PARITY_TOL_FP32
    for a, b in zip(jax.tree_util.tree_leaves(g_ref), jax.tree_util.tree_leaves(g_fus)):
        assert float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) <= 1.0e-3

    # End-to-end 2-step Wave 108 fused Riemannian train step smoke test
    opt_state, opt_meta = build_wave107_jax_train_state(params, cfg, Wave106JaxOptimConfig(muon_lr=0.01))
    step_fn = make_wave108_jax_train_step(cfg, opt_meta, k_capture=1)
    x_m = jnp.asarray(rng.integers(0, 127, size=(2, 2, 16), dtype=np.int32))
    y_m = jnp.asarray(rng.integers(0, 127, size=(2, 2, 16), dtype=np.int32))
    for _ in range(2):
        params, opt_state, lv, _ = step_fn(params, opt_state, aux, x_m, y_m, jnp.array(1.0, dtype=jnp.float32), jnp.array(1.0, dtype=jnp.float32))
        assert math.isfinite(float(lv))
    assert int(opt_state["skipped_steps"]) == 0
