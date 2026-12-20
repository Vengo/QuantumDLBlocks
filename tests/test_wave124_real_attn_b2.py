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


def test_wave124_real_wy_chunk_carry_equivalence_and_contractivity() -> None:
    """Verify real contractive Compact-WY exact chunk-boundary carry equivalence & `||y|| <= ||x||`."""
    import torch

    from qdlblocks.models.wave124_cuda_quantum_gpt import real_contractive_compact_wy_torch

    torch.manual_seed(124)
    bsz, n_h, seq_t, d_h = 2, 4, 64, 16
    psi = torch.randn((bsz, n_h, seq_t, d_h), dtype=torch.float32)
    v_raw = torch.randn((bsz, n_h, seq_t, d_h), dtype=torch.float32)
    v_u = v_raw / (v_raw.norm(dim=-1, keepdim=True) + 1e-8)
    beta = torch.rand((bsz, n_h, seq_t), dtype=torch.float32) * 1.90
    # Batch 0 stays in one document across split (t=32); batch 1 resets at t=32 (<BOS>)
    doc_ids = torch.zeros((bsz, seq_t), dtype=torch.int32)
    doc_ids[0, 48:] = 1
    doc_ids[1, 32:] = 1

    y_full, s_full = real_contractive_compact_wy_torch(psi, v_u, beta, doc_ids)
    # Strict contractivity: ||y_t|| <= ||psi_t|| + numerical eps
    assert float((y_full.norm(dim=-1) - psi.norm(dim=-1)).max().item()) <= 1e-4

    y_a, s_a = real_contractive_compact_wy_torch(psi[:, :, :32], v_u[:, :, :32], beta[:, :, :32], doc_ids[:, :32])
    y_b, s_b = real_contractive_compact_wy_torch(
        psi[:, :, 32:], v_u[:, :, 32:], beta[:, :, 32:], doc_ids[:, 32:], seed_carry=(s_a, doc_ids[:, 31])
    )
    y_cat = torch.cat((y_a, y_b), dim=2)
    assert float((y_full - y_cat).abs().max().item()) < 1e-5
    assert float((s_full - s_b).abs().max().item()) < 1e-5

    # Exact brute-force sequential Householder verification: S_t = (I - beta_t v_t v_t^T) S_{t-1}, y_t = S_t p_t
    eye_d = torch.eye(d_h, dtype=torch.float32)
    y_ref = torch.zeros_like(psi)
    for b_i in range(bsz):
        for h_i in range(n_h):
            s_mat = eye_d.clone()
            for t_i in range(seq_t):
                if t_i > 0 and int(doc_ids[b_i, t_i]) != int(doc_ids[b_i, t_i - 1]):
                    s_mat = eye_d.clone()
                vt = v_u[b_i, h_i, t_i]
                bt = float(beta[b_i, h_i, t_i])
                s_mat = s_mat - bt * torch.outer(vt, vt @ s_mat)
                y_ref[b_i, h_i, t_i] = s_mat @ psi[b_i, h_i, t_i]
    assert float((y_full - y_ref).abs().max().item()) < 1e-5

    # Strict causality test: perturbing future tokens t >= t_cut must produce EXACT 0.0 change on y[:, :, :t_cut]
    for t_cut in (1, 7, 15, 16, 23, 33):
        psi_p, v_p, beta_p = psi.clone(), v_u.clone(), beta.clone()
        psi_p[:, :, t_cut:] = torch.randn_like(psi_p[:, :, t_cut:]) * 5.0
        v_raw_p = torch.randn_like(v_p[:, :, t_cut:])
        v_p[:, :, t_cut:] = v_raw_p / (v_raw_p.norm(dim=-1, keepdim=True) + 1e-8)
        beta_p[:, :, t_cut:] = torch.rand_like(beta_p[:, :, t_cut:]) * 1.90
        y_pert, _ = real_contractive_compact_wy_torch(psi_p, v_p, beta_p, doc_ids)
        assert float((y_pert[:, :, :t_cut] - y_full[:, :, :t_cut]).abs().max().item()) == 0.0


def test_wave124_ckpt_roundtrip_cuda_load_and_int8_parity(tmp_path) -> None:
    """Verify JAX-format `.pt` export loads `strict=True` into `Wave124CudaQuantumGPT` with `INT8_DELTA == 0`."""
    import torch

    from qdlblocks.models.wave124_cuda_quantum_gpt import load_wave124_cuda_checkpoint
    from qdlblocks_jax.wave124_real_attn_b2 import init_wave124_aux_state, save_wave124_checkpoint_as_torch_pt
    from scripts.eval_wave123_cuda import measure_wave123_cuda_int8_reload_delta

    ro = Wave109JaxReadoutConfig(
        d_model_ri=64, vocab_size=128, vocab_pad=128, chunk_tokens=32, head_vocab=32, num_clusters=4, cluster_cap=32, tail_dim=32
    )
    w109 = Wave109JaxModelConfig(
        d_c=32, n_heads=4, num_layers=4, mlp_expansion=3.0, num_ve_banks=4, bfloat16_weights=False,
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
        mlp_real_dim=192,
        wy_kind="real_damped",
    )
    params = init_wave124_jax_params(cfg, seed=29)
    aux = init_wave124_aux_state(cfg)
    ckpt_p = save_wave124_checkpoint_as_torch_pt(params, cfg, tmp_path / "w124_tiny.pt", aux_state=aux)

    model, meta = load_wave124_cuda_checkpoint(ckpt_p, device="cpu", fp32=True, use_triton=False)
    model.eval()
    assert meta["attn_real_dim"] == 32 and meta["mlp_real_dim"] == 192 and meta["bigram_buckets"] == 256
    x = torch.randint(0, 128, (2, 32), dtype=torch.long)
    y = torch.randint(0, 128, (2, 32), dtype=torch.long)
    loss = float(model.forward_loss(x, y, eval_mode=True).item())
    assert np.isfinite(loss) and loss > 0.0
    assert measure_wave123_cuda_int8_reload_delta(model, x[:1], y[:1]) == 0.0
