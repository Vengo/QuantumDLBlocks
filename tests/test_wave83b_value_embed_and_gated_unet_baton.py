"""Unit tests for `Wave 83B` Leaky Boson, Mirror `value_embeds`, & Gated U-Net Baton (`EXPERIMENT_PLAN_104.md`)."""

from __future__ import annotations

from pathlib import Path

import torch

from qdlblocks.benchmarks import (
    BosonActivationKind,
    FactRecallProbeConfig,
    FusedUnifiedBatonConfig,
    UNetSkipRoutingKind,
    VALID_FINEWEB_VOCAB_SIZE,
    W83B_BOSON_NEG_LIN_LEAK,
    W83B_UNET_SKIP_INIT_LOGIT,
    Wave80ScaleVariantKind,
    Wave81AcceleratedConfig,
    Wave82ScaleVariantKind,
    Wave83BAblationArmKind,
    Wave83BArchSpec,
    Wave83BValueEmbedGatedUNetBatonLM,
    Wave83BZeroAllocEMATracker,
    Wave83BZeroSyncDeepAdapter,
    apply_boson_mlp_envelope,
    audit_mlp_activation_sparsity_and_layer_ablation,
    audit_unet_skip_and_v0_highway_gates,
    build_wave83b_mup_optimizers,
    eval_wave83b_chunked_ce_and_top1,
    evaluate_checkpoint_soup_grid,
    get_wave83b_ablation_arm_spec,
    interpolate_state_dicts_riemannian_or_linear,
    load_quantum_baton_checkpoint_polymorphic,
    resolve_mirror_symmetric_ve_bank_map,
)
from qdlblocks.optim.muon import StiefelMuon


def _make_tiny_w83b_model(
    boson_mode: BosonActivationKind = BosonActivationKind.MONOTONE_LEAKY_BOSON,
    skip_mode: UNetSkipRoutingKind = UNetSkipRoutingKind.RMS_MATCHED_HEAD_GATED,
    num_ve_banks: int = 3,
) -> tuple[Wave83BValueEmbedGatedUNetBatonLM, Wave83BArchSpec]:
    """Build a compact CPU-friendly `8L, d=64` (`D=128`) `Wave 83B` model (`<= 8` args)."""
    cfg = FusedUnifiedBatonConfig(
        vocab_size=VALID_FINEWEB_VOCAB_SIZE,
        complex_dim=64,
        num_layers=8,
        schur_mode="in_attn_head_pair",
        use_horizon_mtp_mps=True,
        attn_backend="sdpa_dense",
        compile_backbone=False,
    )
    w81_cfg = Wave81AcceleratedConfig(
        base_variant=Wave80ScaleVariantKind.S2_D384_6L_T1024,
        precision_mode="bf16_unpadded",
        rms_matched_schur=True,
        compile_backbone=False,
        num_layers_override=8,
    )
    arch_spec = Wave83BArchSpec(
        scale_variant=Wave82ScaleVariantKind.S4_D512_8L_T1024,
        boson_activation=boson_mode,
        unet_skip_mode=skip_mode,
        num_ve_banks=num_ve_banks,
        precision_mode="bf16_unpadded",
        compile_backbone=False,
        compile_epilogue=False,
    )
    return Wave83BValueEmbedGatedUNetBatonLM(cfg, w81_cfg, arch_spec), arch_spec


def test_monotone_leaky_boson_strictly_positive_derivative() -> None:
    """Verify exact `u^2` on `u > 0` and strictly positive gradient `>= 0.01` everywhere on `u < 0`."""
    u = torch.tensor([-5.0, -1.0, -0.01, 0.25, 2.0], dtype=torch.float32, requires_grad=True)
    y_leaky = apply_boson_mlp_envelope(u, BosonActivationKind.MONOTONE_LEAKY_BOSON)
    y_relu2 = apply_boson_mlp_envelope(u.detach(), BosonActivationKind.RELU_SQUARED)

    assert torch.allclose(y_leaky[3:], y_relu2[3:], atol=1.0e-6)
    assert bool((y_leaky[:3] < 0.0).all().item())
    y_leaky.sum().backward()
    assert u.grad is not None
    assert bool((u.grad[:3] >= W83B_BOSON_NEG_LIN_LEAK - 1.0e-6).all().item())
    assert bool(torch.all(u[1:] > u[:-1]).item()) and bool(
        torch.all(y_leaky.detach()[1:] > y_leaky.detach()[:-1]).item()
    )


def test_mirror_symmetric_ve_bank_mapping() -> None:
    """Verify U-Net mirror bank assignment across `K_ve in {0, 2, 3, 5}` on `L = 8`."""
    assert resolve_mirror_symmetric_ve_bank_map(8, 0) == (None,) * 8
    assert resolve_mirror_symmetric_ve_bank_map(8, 2) == (0, 1, None, None, None, None, 1, 0)
    assert resolve_mirror_symmetric_ve_bank_map(8, 3) == (0, 1, 2, None, None, 2, 1, 0)
    assert resolve_mirror_symmetric_ve_bank_map(8, 5) == (0, 1, 2, 3, 3, 2, 1, 0)


def test_optimizer_partition_excludes_value_embeds_and_zero_init_gates_from_muon() -> None:
    """Ensure `StiefelMuon` never receives `value_embeds` or zero-init `ve_gate` / `skip_gate_proj`."""
    model, _ = _make_tiny_w83b_model(num_ve_banks=3)
    opts = build_wave83b_mup_optimizers(model, warmup_steps=10)
    assert len(opts) == 2 and isinstance(opts[0], StiefelMuon)
    muon_ids = {id(p) for pg in opts[0].param_groups for p in pg["params"]}
    adam_ids = {id(p) for pg in opts[1].param_groups for p in pg["params"]}

    all_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert muon_ids.isdisjoint(adam_ids)
    assert (muon_ids | adam_ids) == all_ids

    for ve in model.value_embeds:
        assert id(ve.weight) in adam_ids and id(ve.weight) not in muon_ids
    for name, p in model.named_parameters():
        if "ve_gate." in name or "skip_gate_proj." in name:
            assert id(p) in adam_ids and id(p) not in muon_ids


def test_wave83b_forward_backward_telemetry_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Verify training step, telemetry, Wave 83A compatibility, and polymorphic checkpoint reload."""
    for arm in (
        Wave83BAblationArmKind.A0_W82_BASELINE,
        Wave83BAblationArmKind.A4_FULL_VE3_BATON,
    ):
        arm_spec = get_wave83b_ablation_arm_spec(arm, compile_enabled=False)
        model, arch_spec = _make_tiny_w83b_model(
            boson_mode=arm_spec.boson_activation,
            skip_mode=arm_spec.unet_skip_mode,
            num_ve_banks=arm_spec.num_ve_banks,
        )
        opts = build_wave83b_mup_optimizers(model, warmup_steps=4)
        adapter = Wave83BZeroSyncDeepAdapter(
            key=f"test_{arm.value}",
            label=arm.value,
            model=model,
            optimizers=opts,
            device=torch.device("cpu"),
            micro_batch_size=2,
            wsd_min_lr_floor=arm_spec.wsd_min_lr_floor,
        )
        adapter.warmup_steps = 2
        p_break = adapter.parameter_breakdown()
        if arm_spec.num_ve_banks > 0:
            assert p_break["vocab_params"] >= (1 + arm_spec.num_ve_banks) * VALID_FINEWEB_VOCAB_SIZE * 128

        xb = torch.randint(1, 200, (4, 32), dtype=torch.long)
        yb = torch.randint(1, 200, (4, 32), dtype=torch.long)
        loss1, _ = adapter.train_step_at_tau(xb, yb, step=1, tau_progress=0.10)
        loss2, mult_q = adapter.train_step_at_tau(xb, yb, step=5, tau_progress=1.0)
        assert loss1 > 0.0 and loss2 > 0.0
        assert abs(mult_q - arm_spec.wsd_min_lr_floor) < 1.0e-6

        telem = model.inspect_wave83b_boson_ve_and_skip_telemetry(xb, micro_batch=2)
        assert len(telem["per_layer"]) == 8
        routing = model.inspect_routing_telemetry_on_sample(xb)
        assert len(routing["per_layer_schur"]) == 8

        if arm == Wave83BAblationArmKind.A4_FULL_VE3_BATON:
            assert model.gated_unet_skips is not None
            g0 = model.gated_unet_skips[0].compute_head_gates(torch.randn(2, 16, 128))
            assert abs(float(g0.mean().item()) - float(torch.sigmoid(torch.tensor(W83B_UNET_SKIP_INIT_LOGIT)).item())) < 0.05

            decile_map = torch.arange(VALID_FINEWEB_VOCAB_SIZE, dtype=torch.long) % 10
            probe_cfg = FactRecallProbeConfig(
                micro_batch=2,
                run_per_layer_mlp_ablation=False,
                run_highway_ablations=True,
                run_ridge_headroom_probe=False,
            )
            sp_rep = audit_mlp_activation_sparsity_and_layer_ablation(
                model, xb, yb, decile_map, probe_cfg
            )
            hw_rep = audit_unet_skip_and_v0_highway_gates(model, xb, yb, decile_map, probe_cfg)
            assert "zero_value_embeds_delta_ce" in hw_rep["highway_ablations"]
            assert sp_rep["baseline_stratified_ce"]["overall_ce"] > 0.0

            sd_a = {k: v.detach().clone() for k, v in model.state_dict().items()}
            sd_b = {k: (v.detach().clone() * 1.02 if v.is_floating_point() else v.clone()) for k, v in sd_a.items()}
            blended, _ = interpolate_state_dicts_riemannian_or_linear(
                sd_a, sd_b, alpha=0.5, mode="riemannian_spectral"
            )
            assert set(blended.keys()) == set(sd_a.keys())

            ckpt_file = tmp_path / "w83b_roundtrip.pt"
            torch.save(
                {
                    "run_key": "w83b_test_roundtrip",
                    "variant": arch_spec.scale_variant.value,
                    "precision_mode": "bf16_unpadded",
                    "rms_matched_schur": True,
                    "w83b_arch_spec": {
                        "scale_variant": arch_spec.scale_variant.value,
                        "boson_activation": arch_spec.boson_activation.value,
                        "unet_skip_mode": arch_spec.unet_skip_mode.value,
                        "num_ve_banks": arch_spec.num_ve_banks,
                        "wsd_min_lr_floor": arch_spec.wsd_min_lr_floor,
                    },
                    "complex_dim": 64,
                    "num_layers": 8,
                    "seq_len": 32,
                    "tokens_consumed": 256,
                    "model_state_dict": sd_a,
                },
                ckpt_file,
            )
            loaded_m, _, meta = load_quantum_baton_checkpoint_polymorphic(
                ckpt_file, device=torch.device("cpu")
            )
            assert isinstance(loaded_m, Wave83BValueEmbedGatedUNetBatonLM)
            assert meta["model_class"] == "Wave83BValueEmbedGatedUNetBatonLM"


def test_zero_alloc_ema_tracker_and_chunked_eval_parity() -> None:
    """Verify `Wave83BZeroAllocEMATracker` CPU backups, hot restoration, & custom-alpha soup grid."""
    model, _ = _make_tiny_w83b_model(num_ve_banks=2)
    opts = build_wave83b_mup_optimizers(model, warmup_steps=4)
    adapter = Wave83BZeroSyncDeepAdapter(
        key="test_zero_alloc_ema",
        label="zero_alloc_ema",
        model=model,
        optimizers=opts,
        device=torch.device("cpu"),
        micro_batch_size=2,
    )
    ema = Wave83BZeroAllocEMATracker(model, shadow_dtype=torch.float32)
    xb = torch.randint(1, 200, (4, 32), dtype=torch.long)
    yb = torch.randint(1, 200, (4, 32), dtype=torch.long)

    adapter.train_step_at_tau(xb, yb, step=1, tau_progress=0.25)
    ema.update(step_tokens=128, in_quench=False)
    pre_w = model.wte_ket.weight.detach().clone()

    snap = ema.evaluate_hot_fast_slow(adapter, xb, yb, micro_batch=2)
    assert snap["hot_val_ce"] > 0.0 and snap["slow_ema_val_ce"] > 0.0
    assert torch.allclose(model.wte_ket.weight, pre_w, atol=1.0e-7)

    ce_chk, top1_chk = eval_wave83b_chunked_ce_and_top1(
        adapter, xb, yb, micro_batch=2, max_chunk_tokens=32
    )
    assert abs(ce_chk - snap["hot_val_ce"]) < 1.0e-4
    assert abs(top1_chk - snap["hot_top1_acc"]) < 1.0e-4

    sd_a = ema.export_shadow_state_dict(model, shadow_kind="slow")
    sd_b = {k: v.detach().clone() for k, v in model.state_dict().items()}
    grid = evaluate_checkpoint_soup_grid(
        adapter, sd_a, sd_b, xb, yb, alphas=(0.88, 1.00), modes=("linear",)
    )
    assert grid["best_soup_candidate"]["val_ce"] > 0.0

