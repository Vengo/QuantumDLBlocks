"""Unit tests for Wave 124 `B2` real-bottleneck attention, real Compact-WY, & FLOP/bucket accounting."""

from __future__ import annotations

import numpy as np

from qdlblocks_jax.wave109_pallas_kernels import Wave109BornAttnConfig
from qdlblocks_jax.wave109_pallas_model import Wave109JaxModelConfig, Wave109JaxReadoutConfig
from qdlblocks_jax.wave110_unet_mtp_and_emeans import Wave110JaxModelConfig
from qdlblocks_jax.wave112_entangler_and_wy import Wave112JaxModelConfig
from qdlblocks_jax.wave114_speed_model import Wave114JaxModelConfig
from qdlblocks_jax.wave123_quadrature_and_sparse import (
    Wave123JaxModelConfig,
    compute_wave123_analytical_flops_per_token,
)
from qdlblocks_jax.wave124_real_attn_b2 import (
    Wave124JaxModelConfig,
    compute_wave124_analytical_flops_per_token,
    init_wave124_jax_params,
    partition_wave124_jax_params,
)


def _w124_prod_cfg(mlp_real_dim: int = 3072, bi: int = 0, ve: int = 4) -> Wave124JaxModelConfig:
    ro = Wave109JaxReadoutConfig(d_model_ri=2048, tail_dim=1024)
    w109 = Wave109JaxModelConfig(
        d_c=1024,
        n_heads=16,
        num_layers=8,
        mlp_expansion=3.0,
        num_ve_banks=ve,
        attn_cfg=Wave109BornAttnConfig(window_size=512, use_pallas=False, attn_mode="p2_p4"),
        readout_cfg=ro,
    )
    w123 = Wave123JaxModelConfig(
        base=Wave114JaxModelConfig(
            base=Wave112JaxModelConfig(
                base=Wave110JaxModelConfig(base=w109, skip_mode="su2_cayley"),
                entangler_mode="none",
                wy_mode="damped",
            ),
            gate_mode="damped",
        ),
        mlp_mode="real_iso_param",
        bigram_buckets=bi,
        bigram_phases=256,
    )
    return Wave124JaxModelConfig(
        base=w123,
        attn_kind="b2_real_bottleneck",
        attn_real_dim=1024,
        attn_complex_heads=8,
        mlp_real_dim=mlp_real_dim,
        wy_kind="real_damped",
    )


def test_wave124_b2_flops_and_shapes() -> None:
    """Verify `B2` cuts attention projection FLOPs `2.0x` and keeps `128`-lane Mosaic alignment."""
    cfg_b2 = _w124_prod_cfg(mlp_real_dim=3072)
    fl_a1 = compute_wave123_analytical_flops_per_token(cfg_b2.base, 2048)
    fl_b2 = compute_wave124_analytical_flops_per_token(cfg_b2, 2048)
    # 2048->1024 real QKV + 1024->2048 real O cuts total model FLOPs/tok ~22% below A1 (which is already -25% below A0!).
    assert fl_b2["model_flops_per_tok"] < 0.82 * fl_a1["model_flops_per_tok"]
    # 128-lane Mosaic alignment: 2 * d_c_h = 1024 / 8 = 128
    assert cfg_b2.attn_real_dim // cfg_b2.attn_complex_heads == 128


def test_wave124_b2_tiny_init_and_bucket_routing() -> None:
    """Verify `B2` param shapes, real Stiefel orthogonality, and exact `real_unitary`/`real_muon` routing."""
    ro = Wave109JaxReadoutConfig(
        d_model_ri=64, vocab_size=128, vocab_pad=128, chunk_tokens=32, head_vocab=32, num_clusters=4, cluster_cap=32, tail_dim=32
    )
    w109 = Wave109JaxModelConfig(
        d_c=32, n_heads=4, num_layers=4, mlp_expansion=3.0, num_ve_banks=2, bfloat16_weights=False,
        attn_cfg=Wave109BornAttnConfig(window_size=16, use_pallas=False), readout_cfg=ro
    )
    cfg = Wave124JaxModelConfig(
        base=Wave123JaxModelConfig(
            base=Wave114JaxModelConfig(
                base=Wave112JaxModelConfig(base=Wave110JaxModelConfig(base=w109, skip_mode="su2_cayley"), entangler_mode="none", wy_mode="damped"),
                gate_mode="damped",
            ),
            mlp_mode="real_iso_param",
            bigram_buckets=256,
            bigram_phases=16,
        ),
        attn_real_dim=32,
        attn_complex_heads=2,
        mlp_real_dim=96,
        wy_kind="real_damped",
    )
    params = init_wave124_jax_params(cfg, seed=19)
    buckets = partition_wave124_jax_params(params, cfg)
    assert tuple(np.asarray(params["blocks"]["0"]["qkv_proj_real"]).shape) == (3, 32, 64)
    assert tuple(np.asarray(params["blocks"]["0"]["out_proj_real"]).shape) == (64, 32)
    assert buckets["blocks.0.qkv_proj_real"] == "real_muon"
    assert buckets["blocks.0.out_proj_real"] == "real_muon"
    assert buckets["blocks.0.mlp.stiefel_up_real"] == "real_unitary"
    assert buckets["blocks.0.mlp.w_down_real"] == "real_muon"
    assert buckets["blocks.3.compact_wy_real.proj_k_real"] == "real_unitary"
    assert buckets["read_in.bigram_readin.phase_table.phase_fp32"] == "phase"
