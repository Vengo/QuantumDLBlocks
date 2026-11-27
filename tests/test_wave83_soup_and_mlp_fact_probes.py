"""Unit tests for `Wave 83A` Riemannian Checkpoint Soup, Zero-Shock Quench, & MLP Fact Probes."""

from __future__ import annotations

from pathlib import Path

import torch

from qdlblocks.benchmarks import (
    FactRecallProbeConfig,
    FusedUnifiedBatonConfig,
    VALID_FINEWEB_VOCAB_SIZE,
    Wave81AcceleratedConfig,
    Wave82CompiledEpilogueBatonLM,
    audit_boson_mlp_svd_spectrum,
    audit_mlp_activation_sparsity_and_layer_ablation,
    audit_unet_skip_and_v0_highway_gates,
    audit_vocab_zipf_decile_norm_and_alignment,
    interpolate_state_dicts_riemannian_or_linear,
    load_quantum_baton_checkpoint_polymorphic,
    precondition_optimizers_zero_shock,
    probe_value_embedding_and_skip_headroom,
    sweep_posthoc_softcap_and_temperature,
)


def _random_stiefel(rows: int, cols: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randn((rows, cols), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q


def test_riemannian_spectral_soup_preserves_stiefel_and_row_norms() -> None:
    """Verify `riemannian_spectral` eliminates chordal singular-value shrinkage vs `linear`."""
    d = 64
    q_a = _random_stiefel(d, d, seed=11)
    q_b = _random_stiefel(d, d, seed=29)
    qkv_a = torch.cat([_random_stiefel(d, d, seed=30 + i) for i in range(3)], dim=0)
    qkv_b = torch.cat([_random_stiefel(d, d, seed=40 + i) for i in range(3)], dim=0)

    gen = torch.Generator().manual_seed(7)
    emb_a = torch.randn((4200, 32), generator=gen)
    emb_b = torch.randn((4200, 32), generator=gen)
    uni_a = torch.softmax(torch.randn(128, generator=gen), dim=0)
    uni_b = torch.softmax(torch.randn(128, generator=gen), dim=0)

    sd_a = {
        "blocks.0.out_proj.weight": q_a,
        "blocks.0.qkv_proj.weight": qkv_a,
        "wte_ket.weight": emb_a,
        "online_uni_token_probs": uni_a,
        "online_ingested_tokens": torch.tensor(100, dtype=torch.long),
    }
    sd_b = {
        "blocks.0.out_proj.weight": q_b,
        "blocks.0.qkv_proj.weight": qkv_b,
        "wte_ket.weight": emb_b,
        "online_uni_token_probs": uni_b,
        "online_ingested_tokens": torch.tensor(300, dtype=torch.long),
    }

    lin_sd, _ = interpolate_state_dicts_riemannian_or_linear(sd_a, sd_b, alpha=0.5, mode="linear")
    riem_sd, stats = interpolate_state_dicts_riemannian_or_linear(
        sd_a, sd_b, alpha=0.5, mode="riemannian_spectral"
    )

    eye = torch.eye(d)
    lin_stiefel_err = float((lin_sd["blocks.0.out_proj.weight"].t() @ lin_sd["blocks.0.out_proj.weight"] - eye).norm().item())
    riem_stiefel_err = float((riem_sd["blocks.0.out_proj.weight"].t() @ riem_sd["blocks.0.out_proj.weight"] - eye).norm().item())
    assert lin_stiefel_err > 0.5
    assert riem_stiefel_err < 2.5e-5
    assert stats["mean_trunk_sv_shrinkage_rescued"] > 0.05

    for s_idx in range(3):
        sl = riem_sd["blocks.0.qkv_proj.weight"][s_idx * d : (s_idx + 1) * d]
        assert float((sl.t() @ sl - eye).norm().item()) < 2.5e-5

    target_row_norms = 0.5 * emb_a.norm(dim=-1) + 0.5 * emb_b.norm(dim=-1)
    actual_row_norms = riem_sd["wte_ket.weight"].norm(dim=-1)
    assert torch.allclose(actual_row_norms, target_row_norms, atol=1.0e-5)
    assert abs(float(riem_sd["online_uni_token_probs"].sum().item()) - 1.0) < 1.0e-6
    assert int(riem_sd["online_ingested_tokens"].item()) == 200


class _DummyBatchStreamer:
    """Deterministic in-memory streamer for fast CPU unit tests without disk memmaps."""

    def sample_sequential_batch(
        self,
        step_idx: int,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        gen = torch.Generator().manual_seed(100 + int(step_idx))
        x = torch.randint(0, 512, (batch_size, seq_len), generator=gen).to(device)
        y = torch.randint(0, 512, (batch_size, seq_len), generator=gen).to(device)
        return x, y, 0


def test_polymorphic_loader_zero_shock_precond_and_5axis_probes(tmp_path: Path) -> None:
    """Verify round-trip checkpoint loading, zero-shock preconditioning, and all 5 MLP/fact probes."""
    torch.manual_seed(42)
    cfg = FusedUnifiedBatonConfig(
        vocab_size=VALID_FINEWEB_VOCAB_SIZE,
        complex_dim=64,
        num_layers=4,
        schur_mode="in_attn_head_pair",
        use_horizon_mtp_mps=True,
        attn_backend="sdpa_dense",
        compile_backbone=False,
    )
    w81_cfg = Wave81AcceleratedConfig(
        precision_mode="bf16_padded",
        rms_matched_schur=True,
        compile_backbone=False,
        num_layers_override=4,
    )
    orig_model = Wave82CompiledEpilogueBatonLM(cfg, w81_cfg, compile_epilogue=False)
    for blk in orig_model.blocks:
        torch.nn.init.normal_(blk.mlp_down.weight, std=0.02)
        torch.nn.init.normal_(blk.out_proj.weight, std=0.02)
    torch.nn.init.normal_(orig_model.lm_head.weight[:VALID_FINEWEB_VOCAB_SIZE], std=0.02)

    ckpt_file = tmp_path / "w82_unit_test.pt"
    torch.save(
        {
            "run_key": "w82_test_4l_d64",
            "variant": "w82_s4_d512_8l_t1024",
            "precision_mode": "bf16_padded",
            "rms_matched_schur": True,
            "complex_dim": 64,
            "num_layers": 4,
            "seq_len": 32,
            "tokens_consumed": 1_000_000,
            "model_state_dict": orig_model.state_dict(),
        },
        ckpt_file,
    )

    loaded_model, adapter, meta = load_quantum_baton_checkpoint_polymorphic(
        ckpt_file, device=torch.device("cpu"), compile_backbone=False, compile_epilogue=False
    )
    assert meta["model_class"] == "Wave82CompiledEpilogueBatonLM"
    assert meta["num_layers"] == 4

    streamer = _DummyBatchStreamer()
    max_diff = precondition_optimizers_zero_shock(
        adapter, streamer, precond_steps=2, batch_seqs=2, seq_len=32  # type: ignore[arg-type]
    )
    assert max_diff == 0.0
    assert any(len(opt.state) > 0 for opt in adapter.optimizers)

    x_eval = torch.randint(0, 2000, (4, 32))
    y_eval = torch.randint(0, 2000, (4, 32))
    y_eval[:, 8:16] = x_eval[:, :8]
    decile_map = torch.arange(VALID_FINEWEB_VOCAB_SIZE) % 10

    calib = sweep_posthoc_softcap_and_temperature(
        loaded_model, x_eval, y_eval, softcaps=(18.0, 20.0), logit_scales=(0.98, 1.0), micro_batch=2
    )
    assert calib["default_softcap20_scale1_val_ce"] > 0.0

    p_cfg = FactRecallProbeConfig(micro_batch=2, ridge_lambda=50.0)
    svd_rep = audit_boson_mlp_svd_spectrum(loaded_model)
    assert len(svd_rep["per_layer_svd"]) == 4
    assert svd_rep["mean_mlp_up_eff_rank_utilization"] > 0.5

    act_rep = audit_mlp_activation_sparsity_and_layer_ablation(
        loaded_model, x_eval, y_eval, decile_map, p_cfg
    )
    assert len(act_rep["per_layer_activation_and_ablation"]) == 4
    assert "leave_one_mlp_out_delta_ce" in act_rep["per_layer_activation_and_ablation"][0]

    hwy_rep = audit_unet_skip_and_v0_highway_gates(
        loaded_model, x_eval, y_eval, decile_map, p_cfg
    )
    assert "zero_unet_decoder_skips_delta_ce" in hwy_rep["highway_ablations"]
    assert "zero_v0_value_residual_delta_ce" in hwy_rep["highway_ablations"]

    voc_rep = audit_vocab_zipf_decile_norm_and_alignment(loaded_model, decile_map)
    assert len(voc_rep["per_decile_vocab_geometry"]) == 10
    assert voc_rep["padded_ghost_max_l2_norm"] == 0.0

    rdg_rep = probe_value_embedding_and_skip_headroom(
        loaded_model, x_eval, y_eval, decile_map, p_cfg
    )
    assert "joint_ve_plus_unet_skip" in rdg_rep["families"]
