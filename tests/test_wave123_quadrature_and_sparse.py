"""Unit & parity tests for Wave 123 Real-Quadrature `O(2 d_c)` Stiefel MLP & Zero-FLOP `BigramPhaseLift`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from qdlblocks.models.wave123_cuda_quantum_gpt import (
    Wave123CudaQuantumGPT,
    load_wave123_cuda_checkpoint,
)
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX
from qdlblocks_jax.wave109_pallas_kernels import Wave109BornAttnConfig
from qdlblocks_jax.wave109_pallas_model import Wave109JaxModelConfig, Wave109JaxReadoutConfig, count_wave109_parameter_breakdown
from qdlblocks_jax.wave110_unet_mtp_and_emeans import Wave110JaxModelConfig
from qdlblocks_jax.wave112_entangler_and_wy import Wave112JaxModelConfig
from qdlblocks_jax.wave114_speed_model import Wave114JaxModelConfig
from qdlblocks_jax.wave123_quadrature_and_sparse import (
    Wave123JaxModelConfig,
    build_wave123_jax_train_state,
    compute_wave123_analytical_flops_per_token,
    init_wave123_aux_state,
    init_wave123_jax_params,
    make_wave123_jax_train_step,
    partition_wave123_jax_params,
    prepare_wave123_step_weights,
    retract_wave123_real_stiefel_ema,
    save_wave123_checkpoint_as_torch_pt,
    wave123_forward_loss_from_hoisted,
)
from scripts.eval_wave123_cuda import measure_wave123_cuda_int8_reload_delta

if HAS_JAX:
    import jax.numpy as jnp


def _tiny_w123_cfg(
    mlp_mode: str = "complex",
    bigram_buckets: int = 0,
    bigram_phases: int = 16,
    num_ve_banks: int = 2,
    bfloat16: bool = False,
) -> Wave123JaxModelConfig:
    d_c, n_h, n_l = 32, 4, 4
    ro = Wave109JaxReadoutConfig(
        readout_mode="a2_s2",
        d_model_ri=2 * d_c,
        vocab_size=128,
        vocab_pad=128,
        chunk_tokens=32,
        head_vocab=32,
        num_clusters=4,
        cluster_cap=32,
        tail_dim=d_c,
        bucket_tok_cap=64,
    )
    w109 = Wave109JaxModelConfig(
        d_c=d_c,
        n_heads=n_h,
        num_layers=n_l,
        mlp_expansion=3.0,
        max_seq_len=32,
        bipartite_mat_dim=0,
        ve_num_phases=16,
        num_ve_banks=num_ve_banks,
        bos_token_id=127,
        bfloat16_weights=bfloat16,
        window_pattern="1:1",
        attn_cfg=Wave109BornAttnConfig(window_size=16, use_pallas=False, attn_mode="p2_p4"),
        readout_cfg=ro,
    )
    return Wave123JaxModelConfig(
        base=Wave114JaxModelConfig(
            base=Wave112JaxModelConfig(
                base=Wave110JaxModelConfig(base=w109, skip_mode="su2_cayley", mtp_weight=0.0),
                entangler_mode="none",
                wy_mode="damped",
            ),
            gate_mode="damped",
        ),
        mlp_mode=mlp_mode,
        bigram_buckets=bigram_buckets,
        bigram_phases=bigram_phases,
    )


def test_wave123_param_counts_and_flops_ratios() -> None:
    """Verify exact iso-param, iso-FLOP, and zero-FLOP sparse scaling on `8L x 1024 (mlp=3.0)`."""
    def _prod_cfg(mlp_mode: str, bi: int = 0, ve: int = 4) -> Wave123JaxModelConfig:
        ro = Wave109JaxReadoutConfig(d_model_ri=2048, tail_dim=1024)
        w109 = Wave109JaxModelConfig(
            d_c=1024, n_heads=16, num_layers=8, mlp_expansion=3.0, num_ve_banks=ve,
            attn_cfg=Wave109BornAttnConfig(window_size=512, use_pallas=False, attn_mode="p2_p4"),
            readout_cfg=ro,
        )
        return Wave123JaxModelConfig(
            base=Wave114JaxModelConfig(
                base=Wave112JaxModelConfig(base=Wave110JaxModelConfig(base=w109, skip_mode="su2_cayley"), entangler_mode="none", wy_mode="damped"),
                gate_mode="damped",
            ),
            mlp_mode=mlp_mode,
            bigram_buckets=bi,
            bigram_phases=256,
        )

    fl_ctrl = compute_wave123_analytical_flops_per_token(_prod_cfg("complex"), 2048)
    fl_isop = compute_wave123_analytical_flops_per_token(_prod_cfg("real_iso_param"), 2048)
    fl_isof = compute_wave123_analytical_flops_per_token(_prod_cfg("real_iso_flop"), 2048)
    fl_bi = compute_wave123_analytical_flops_per_token(_prod_cfg("complex", bi=262_144, ve=8), 2048)

    assert abs(fl_isop["mlp_fwd_flops_per_tok"] / fl_ctrl["mlp_fwd_flops_per_tok"] - 0.5) < 1e-6
    assert abs(fl_isof["mlp_fwd_flops_per_tok"] / fl_ctrl["mlp_fwd_flops_per_tok"] - 1.0) < 1e-6
    assert 0.65 < (fl_isop["model_flops_per_tok"] / fl_ctrl["model_flops_per_tok"]) < 0.78
    assert abs(fl_isof["model_flops_per_tok"] - fl_ctrl["model_flops_per_tok"]) < 1.0
    assert (fl_bi["model_flops_per_tok"] / fl_ctrl["model_flops_per_tok"]) < 1.03

    # Tiny exact parameter count check: real_iso_param trunk == complex trunk (minus 1x kerr_thresh),
    # real_iso_flop adds 1x full complex MLP block worth of params.
    c0, c1, c2 = _tiny_w123_cfg("complex"), _tiny_w123_cfg("real_iso_param"), _tiny_w123_cfg("real_iso_flop")
    p0 = count_wave109_parameter_breakdown(init_wave123_jax_params(c0, 7))
    p1 = count_wave109_parameter_breakdown(init_wave123_jax_params(c1, 7))
    p2 = count_wave109_parameter_breakdown(init_wave123_jax_params(c2, 7))
    # 4 layers * 96 fewer kerr_thresh scalars in iso_param (96 vs 192), exact same matrix params!
    assert p0["trunk_params"] - p1["trunk_params"] == 4 * 96
    assert p2["trunk_params"] > p0["trunk_params"]


def test_wave123_bucket_routing_and_stiefel_orthogonality() -> None:
    """Verify `stiefel_up_real -> real_unitary`, `w_down_real -> real_muon`, & `bigram` buckets."""
    cfg = _tiny_w123_cfg("real_iso_param", bigram_buckets=256, bigram_phases=16, num_ve_banks=4)
    params = init_wave123_jax_params(cfg, seed=11)
    buckets = partition_wave123_jax_params(params, cfg)
    assert buckets["blocks.0.mlp.stiefel_up_real"] == "real_unitary"
    assert buckets["blocks.0.mlp.w_down_real"] == "real_muon"
    assert buckets["read_in.bigram_readin.phase_table.phase_fp32"] == "phase"
    assert buckets["read_in.bigram_readin.lift_proj.weight_re"] == "complex_unitary_re"
    assert buckets["read_in.bigram_readin.bigram_lambda"] == "head_root"

    w_up = np.asarray(params["blocks"]["0"]["mlp"]["stiefel_up_real"], dtype=np.float32)
    gram = w_up.T @ w_up
    assert float(np.max(np.abs(gram - np.eye(gram.shape[0])))) < 1e-5

    ema_r = retract_wave123_real_stiefel_ema(params)
    w_up_r = np.asarray(ema_r["blocks"]["0"]["mlp"]["stiefel_up_real"], dtype=np.float32)
    assert float(np.max(np.abs(w_up_r.T @ w_up_r - np.eye(gram.shape[0])))) < 1e-5


@pytest.mark.parametrize(
    ("mlp_mode", "bigram_buckets", "num_ve_banks"),
    [
        ("complex", 0, 2),
        ("real_iso_param", 0, 2),
        ("real_iso_flop", 0, 2),
        ("complex", 256, 4),
        ("real_iso_param", 256, 4),
    ],
)
def test_wave123_jax_cuda_parity_and_bos_isolation(
    tmp_path: Path, mlp_mode: str, bigram_buckets: int, num_ve_banks: int
) -> None:
    """Verify PyTorch forward, `<BOS>` bigram isolation, `INT8_DELTA == 0.0`, & FP32 JAX <-> PyTorch parity."""
    cfg = _tiny_w123_cfg(mlp_mode=mlp_mode, bigram_buckets=bigram_buckets, num_ve_banks=num_ve_banks, bfloat16=False)
    params = init_wave123_jax_params(cfg, seed=42)
    aux_state = init_wave123_aux_state(cfg)
    ckpt_p = save_wave123_checkpoint_as_torch_pt(params, cfg, tmp_path / f"w123_{mlp_mode}_{bigram_buckets}.pt", aux_state)

    model, meta = load_wave123_cuda_checkpoint(ckpt_p, device="cpu", fp32=True, use_triton=False)
    model.eval()
    assert isinstance(model, Wave123CudaQuantumGPT)
    assert meta["mlp_mode"] == mlp_mode
    assert meta["bigram_buckets"] == bigram_buckets
    assert meta["num_ve_banks"] == num_ve_banks

    rng = np.random.default_rng(123)
    x_np = rng.integers(1, 120, size=(2, 16), dtype=np.int32)
    x_np[:, 0] = 127
    x_np[:, 8] = 127
    y_np = rng.integers(1, 120, size=(2, 16), dtype=np.int32)

    with torch.no_grad():
        loss_pt = float(model.forward_loss(torch.from_numpy(x_np).long(), torch.from_numpy(y_np).long(), eval_mode=True).item())
    assert np.isfinite(loss_pt) and loss_pt > 0.0
    if HAS_JAX:
        hw = prepare_wave123_step_weights(params, aux_state, cfg, eval_mode=True)
        loss_jax = float(wave123_forward_loss_from_hoisted(hw, jnp.asarray(x_np), jnp.asarray(y_np), cfg, aux_state=aux_state, eval_mode=True))
        assert abs(loss_jax - loss_pt) < 1e-4, f"JAX={loss_jax} vs PyTorch={loss_pt}"

    # Verify strict <BOS> isolation: mutating doc 0 (positions 0..7) must not change doc 1 (positions 8..15) features.
    x_mut = x_np.copy()
    x_mut[:, 1:8] = (x_mut[:, 1:8] + 17) % 120 + 1
    with torch.no_grad():
        f_base, _ = model.forward_features(torch.from_numpy(x_np).long(), eval_mode=True)
        f_mut, _ = model.forward_features(torch.from_numpy(x_mut).long(), eval_mode=True)
    assert float((f_base[:, 8:] - f_mut[:, 8:]).abs().max().item()) < 1e-5

    # Verify INT8 phase-table reload delta == 0.0 (including bigram_readin).
    delta = measure_wave123_cuda_int8_reload_delta(model, torch.from_numpy(x_np).long(), torch.from_numpy(y_np).long())
    assert delta == 0.0


def test_wave123_jax_train_step_finite() -> None:
    """Verify 2 compiled Wave 123 train steps execute cleanly with finite loss & 0 NaN skips."""
    if not HAS_JAX:
        pytest.skip("JAX not installed")
    cfg = _tiny_w123_cfg("real_iso_param", bigram_buckets=256, bigram_phases=16, num_ve_banks=4, bfloat16=False)
    params = init_wave123_jax_params(cfg, seed=99)
    aux_state = init_wave123_aux_state(cfg)
    opt_state, opt_meta = build_wave123_jax_train_state(params, cfg)
    step_fn = make_wave123_jax_train_step(cfg, opt_meta, k_capture=0)
    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.integers(1, 120, size=(2, 2, 16), dtype=np.int32))
    y = jnp.asarray(rng.integers(1, 120, size=(2, 2, 16), dtype=np.int32))
    for _ in range(2):
        params, opt_state, loss_v, _ = step_fn(
            params, opt_state, aux_state, x, y,
            jnp.array(1.0, dtype=jnp.float32),
            jnp.ones((5,), dtype=jnp.float32),
            jnp.asarray([1.0, 0.0], dtype=jnp.float32),
        )
        assert np.isfinite(float(loss_v))
    assert int(opt_state["skipped_steps"]) == 0
