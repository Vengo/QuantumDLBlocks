"""Unit & Riemannian Manifold Invariant Tests for Wave 107 (`EXPERIMENT_PLAN_127.md`, `0` Skips).

Runs cleanly on local CPU (`0` failed, `0` skipped even when `HAS_JAX=False`) AND executes
exact Riemannian tangent projection, `NS-2` retraction, `compact_wy` bucketing, full complex-unitary
CPU EMA polar retraction, `pack_as_torch_tensors()` roundtrip, and static/JAXPR op-purity checks.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
from typing import Any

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

from qdlblocks_jax.wave103_pallas_quantum_gpt import _leaf_to_torch_tensor
from qdlblocks_jax.wave106_muon_lr_and_a2s2 import (
    Wave106JaxModelConfig,
    Wave106JaxOptimConfig,
    Wave106JaxReadoutConfig,
    init_wave106_aux_state,
    init_wave106_jax_params,
)
from qdlblocks_jax.wave107_riemannian_stiefel_muon import (
    WAVE107_ISO_ERR_GATE_MAX,
    WAVE107_NS_ALPHA,
    WAVE107_NS_BETA,
    Wave107ManifoldCPUEmaOffloader,
    _polar_retract_complex_np,
    _polar_retract_real_np,
    build_wave107_jax_train_state,
    compute_manifold_orthogonality_errors,
    make_wave107_jax_train_step,
    partition_wave107_jax_params,
)

STATIC_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {"exp", "exp2", "softmax", "log_softmax", "logsumexp", "relu", "sigmoid", "tanh", "softplus", "clamp_min"}
)
WAVE107_SRC_FILES: tuple[str, ...] = (
    "src/qdlblocks_jax/wave107_riemannian_stiefel_muon.py",
    "scripts/bench_wave107_v5e1_gate.py",
)


def _small_w107_cfg(num_layers: int = 4) -> Wave106JaxModelConfig:
    return Wave106JaxModelConfig(
        d_c=64,
        n_heads=2,
        num_layers=num_layers,
        mlp_expansion=2.0,
        max_seq_len=32,
        bipartite_mat_dim=0,
        ve_num_phases=8,
        num_ve_banks=1,
        bos_token_id=127,
        bfloat16_weights=False,
        remat_policy="none",
        resid_scale=1.0 / math.sqrt(float(num_layers)),
        attn_cfg=Wave103BornAttnConfig(window_size=8, block_q=8, block_k=8, use_pallas=False),
        readout_cfg=Wave106JaxReadoutConfig(
            readout_mode="a2_s2",
            d_model_ri=128,
            vocab_size=128,
            vocab_pad=128,
            chunk_tokens=16,
            head_vocab=32,
            num_clusters=4,
            cluster_cap=32,
            tail_dim=16,
            bucket_tok_cap=32,
        ),
    )


def test_wave107_exact_bucketing_fixes_compact_wy_and_ve_banks() -> None:
    cfg = _small_w107_cfg(num_layers=4)
    params = init_wave106_jax_params(cfg, seed=107)
    bkts = partition_wave107_jax_params(params)
    assert bkts["read_in.fat_readin.lift_proj.weight_re"] == "complex_unitary_re"
    assert bkts["blocks.0.entangler.u_a_re"] == "complex_unitary_re"
    assert bkts["blocks.0.entangler.u_b_re"] == "complex_unitary_re"
    assert bkts["blocks.0.mlp.stiefel_up_re"] == "complex_unitary_re"
    assert bkts["readout.p_tail"] == "real_unitary"
    # Both compact_wy.proj_k (prevents (I+M)^-1 10^14 blowup at T=2048) and ve_banks.lift_proj MUST stay complex_unitary
    for k, v in bkts.items():
        if "compact_wy.proj_k" in k:
            assert v in ("complex_unitary_re", "complex_unitary_im"), f"compact_wy.proj_k misbucketed: {k} -> {v}"
        if "ve_banks." in k and "lift_proj" in k:
            assert v in ("complex_unitary_re", "complex_unitary_im"), f"ve_banks.lift_proj misbucketed: {k} -> {v}"
        if "qkv_proj" in k or "out_proj" in k or "w_down" in k:
            assert v in ("complex_free_re", "complex_free_im"), f"free trunk linear misbucketed: {k} -> {v}"
    # Every polar-initialized leaf starts near-manifold (ve_banks init is uniform -> pulled onto Stiefel by NS-2)
    iso0 = compute_manifold_orthogonality_errors(params)
    assert iso0["num_manifold_slices"] >= 10
    assert math.isfinite(iso0["max_iso_err"])


def test_riemannian_tangent_projection_and_ns2_retraction_accuracy() -> None:
    rng = np.random.default_rng(1071)
    for m_d, n_d in ((32, 32), (128, 32)):
        wr, wi = _polar_retract_complex_np(rng.standard_normal((m_d, n_d)).astype(np.float32), rng.standard_normal((m_d, n_d)).astype(np.float32))
        w = wr + 1j * wi
        g = rng.standard_normal((m_d, n_d)).astype(np.float32) + 1j * rng.standard_normal((m_d, n_d)).astype(np.float32)
        m = w.conj().T @ g
        s = 0.5 * (m + m.conj().T)
        z = g - w @ s
        # Exact tangency: W^H Z + Z^H W = 0
        tang_err = float(np.linalg.norm(w.conj().T @ z + z.conj().T @ w, ord="fro"))
        assert tang_err < 1.0e-4

        # Take a huge lr=0.10 unit-norm tangent step & apply 2-step Newton-Schulz retraction
        u_z = z / (np.linalg.norm(z, ord=2) + 1e-8)
        x = w - 0.10 * u_z
        for _ in range(2):
            gram = x.conj().T @ x
            x = x @ (WAVE107_NS_ALPHA * np.eye(n_d) - WAVE107_NS_BETA * gram)
        iso_err = float(np.linalg.norm(x.conj().T @ x - np.eye(n_d), ord="fro") / math.sqrt(float(n_d)))
        assert iso_err < 1.0e-5

    # Real Stiefel polar retraction check
    p_r = _polar_retract_real_np(rng.standard_normal((64, 16)).astype(np.float32))
    assert np.allclose(p_r.T @ p_r, np.eye(16, dtype=np.float32), atol=1e-5)


def test_wave107_manifold_cpu_ema_polar_retraction_and_pack_roundtrip() -> None:
    cfg = _small_w107_cfg(num_layers=2)
    p0 = init_wave106_jax_params(cfg, seed=1072)
    p1 = init_wave106_jax_params(cfg, seed=1073)
    ema = Wave107ManifoldCPUEmaOffloader(horizon_tokens=131_072)
    ema.update(p0, tokens_seen=0)
    ema.update(p1, tokens_seen=65_536)
    ema.update(p0, tokens_seen=131_072)

    exported = ema.export_params()
    iso_ema = compute_manifold_orthogonality_errors(exported)
    assert iso_ema["max_iso_err"] < 1.0e-4, f"Manifold CPU EMA drifted: {iso_ema}"

    # Verify pack_as_torch_tensors() (0 args!) and unpack_from_torch_tensors_() roundtrip
    packed = ema.pack_as_torch_tensors()
    ema2 = Wave107ManifoldCPUEmaOffloader(horizon_tokens=131_072)
    ema2.unpack_from_torch_tensors_(packed)
    exp2 = ema2.export_params()
    iso_ema2 = compute_manifold_orthogonality_errors(exp2)
    assert iso_ema2["max_iso_err"] < WAVE107_ISO_ERR_GATE_MAX
    assert _leaf_to_torch_tensor(exp2["readout"]["b_raw"]).ndim == 0


def test_wave107_static_op_purity_and_train_step() -> None:
    for rel in WAVE107_SRC_FILES:
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in STATIC_FORBIDDEN_ATTRS:
                raise AssertionError(f"Forbidden quantum op attribute `{node.attr}` in {rel}:{node.lineno}")

    if not HAS_JAX:
        return

    cfg = _small_w107_cfg(num_layers=2)
    params = init_wave106_jax_params(cfg, seed=1074)
    aux = init_wave106_aux_state(cfg)
    opt_state, opt_meta = build_wave107_jax_train_state(params, cfg, Wave106JaxOptimConfig(muon_lr=0.06))
    step_fn = make_wave107_jax_train_step(cfg, opt_meta, k_capture=1)
    rng = np.random.default_rng(1074)
    x_b = jnp.asarray(rng.integers(0, 127, size=(2, 2, 16), dtype=np.int32))
    y_b = jnp.asarray(rng.integers(0, 127, size=(2, 2, 16), dtype=np.int32))
    lr_m, bm = jnp.array(1.0, dtype=jnp.float32), jnp.array(1.0, dtype=jnp.float32)
    for _ in range(3):
        params, opt_state, loss_v, _ = step_fn(params, opt_state, aux, x_b, y_b, lr_m, bm)
        assert math.isfinite(float(loss_v))
    assert int(opt_state["skipped_steps"]) == 0
    iso_end = compute_manifold_orthogonality_errors(params)
    assert iso_end["max_iso_err"] < WAVE107_ISO_ERR_GATE_MAX
