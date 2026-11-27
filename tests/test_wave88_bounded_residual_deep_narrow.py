"""Unit tests for Wave 88 ODE-Bounded Residual Highway, Norm-Preserving U-Net Skip, & Peri-Norm Envelopes (`EXPERIMENT_PLAN_109.md`)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from qdlblocks.benchmarks.historical_rep64k_backfill_and_comparability import (
    load_any_quantum_or_classical_checkpoint,
)
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import FINEWEB_CACHE_DIR_900M
from qdlblocks.benchmarks.wave84_lindblad_denoiser_and_riemannian_flow import (
    LexicalHashPriorKind,
    LindbladCorruptionKind,
    RiemannianRefinementKind,
    Wave84DiffusionSpec,
)
from qdlblocks.benchmarks.wave87_depth_aspect_and_jacobian_lab import (
    Wave87LocalRuntimeSpec,
    inspect_model_skip_gates_and_jacobians,
)
from qdlblocks.benchmarks.wave88_bounded_residual_deep_narrow_lab import (
    DEFAULT_W88_CKPT_DIR,
    W88_MAX_HEALTHY_OUT_RMS,
    NormPreservingHeadGatedUNetSkip,
    Wave88AspectArmSpec,
    Wave88AspectVariant,
    Wave88ResidualEnvelopeMode,
    build_wave88_bounded_ketflow_adapter,
    compute_depth_scaled_max_skip_gate,
    run_wave88_bounded_arm,
)


def test_norm_preserving_unet_skip_exact_rms_conservation() -> None:
    """`NormPreservingHeadGatedUNetSkip` preserves exact tokenwise RMS at both rho=1 and rho=0."""
    torch.manual_seed(42)
    skip_24l = NormPreservingHeadGatedUNetSkip(real_dim=128, num_layers=24, unit_sphere_output=False)
    assert abs(compute_depth_scaled_max_skip_gate(24) - (2.0 / 12.0)) < 1.0e-7
    assert abs(compute_depth_scaled_max_skip_gate(6) - 0.50) < 1.0e-7

    # Case 1: Bottleneck correlation rho = 1.0 (x_dec == x_enc) with arbitrary incoming scale 37.5
    x_dec = 37.5 * torch.randn(2, 16, 128, dtype=torch.float32)
    rms_before = x_dec.square().mean(dim=-1).sqrt()
    out_identical = skip_24l(x_dec, x_dec.clone())
    rms_identical = out_identical.square().mean(dim=-1).sqrt()
    assert torch.allclose(rms_before, rms_identical, rtol=1.0e-4, atol=1.0e-4)

    # Case 2: Uncorrelated / orthogonal encoder state with wildly different norm (e.g. 0.05x)
    x_enc = 1.8 * torch.randn(2, 16, 128, dtype=torch.float32)
    out_uncorr = skip_24l(x_dec, x_enc)
    rms_uncorr = out_uncorr.square().mean(dim=-1).sqrt()
    assert torch.allclose(rms_before, rms_uncorr, rtol=1.0e-4, atol=1.0e-4)

    # Case 3: Unit-sphere Ket mode (R2) outputs exact unit tokenwise RMS = 1.0 even in bfloat16
    skip_sphere = NormPreservingHeadGatedUNetSkip(
        real_dim=128, num_layers=24, unit_sphere_output=True
    )
    out_sphere = skip_sphere(x_dec.to(torch.bfloat16), x_enc.to(torch.bfloat16))
    rms_sphere = out_sphere.float().square().mean(dim=-1).sqrt()
    assert torch.allclose(rms_sphere, torch.ones_like(rms_sphere), rtol=2.0e-2, atol=2.0e-2)


@pytest.mark.parametrize("mode", list(Wave88ResidualEnvelopeMode))
def test_all_three_envelope_modes_eliminate_24l_bf16_swamping(
    mode: Wave88ResidualEnvelopeMode,
) -> None:
    """All 3 `Wave88ResidualEnvelopeMode` strategies prevent 24L swamping even under extreme logits."""
    diff_spec = Wave84DiffusionSpec(
        num_layers=24,
        complex_dim=64,
        seq_len=32,
        num_ve_banks=4,
        hash_prior_mode=LexicalHashPriorKind.NONE,
        lindblad_mode=LindbladCorruptionKind.NONE,
        refinement_mode=RiemannianRefinementKind.AUX_SCORE_ONLY_S0,
    )
    adapter, _ = build_wave88_bounded_ketflow_adapter(
        diff_spec=diff_spec,
        envelope_mode=mode,
        device=torch.device("cpu"),
        run_key=f"pytest_24l_{mode.value}",
        micro_batch_size=2,
        warmup_steps=2,
    )
    assert adapter.model.blocks[0].block_lambdas is None

    gen = torch.Generator().manual_seed(88)
    x_eval = torch.randint(0, 2048, (2, 32), generator=gen, dtype=torch.long)
    y_eval = torch.randint(0, 2048, (2, 32), generator=gen, dtype=torch.long)

    # Step 1 populates zero-initialized lm_head.weight so CE gradients propagate end-to-end
    adapter.train_step_at_tau(x_eval, y_eval, step=1, tau_progress=0.05)

    # Stress-test highway logits at extreme (+8 / -8) values (which caused 1.31e15 out_rms in W87B)
    with torch.no_grad():
        for idx, blk in enumerate(adapter.model.blocks[1:], start=1):
            assert blk.block_lambdas is not None
            sign = 1.0 if (idx % 2 == 0) else -1.0
            blk.block_lambdas.copy_(torch.tensor([8.0 * sign, -8.0 * sign], dtype=torch.float32))
            lam_x, lam_x0 = blk.effective_highway_scalars()
            assert (1.0 - 1.0 / 24.0 - 1.0e-6) <= lam_x <= 1.0 + 1.0e-6
            assert abs(lam_x0) <= (2.0 / 24.0 + 1.0e-6)

    jac = inspect_model_skip_gates_and_jacobians(
        model=adapter.model,
        x_eval=x_eval,
        y_eval=y_eval,
        label=f"pytest_{mode.value}",
        hutchinson_probes=2,
    )
    max_out_rms = max(float(r["out_rms"]) for r in jac["per_layer"])
    assert max_out_rms <= W88_MAX_HEALTHY_OUT_RMS
    assert jac["finite_gradients"] is True
    assert jac["passes_non_vanishing_gate"] is True
    assert float(jac["grad_rms_min_over_max"]) >= 0.10


def test_wave88_checkpoint_roundtrip_in_script1_and_script2(tmp_path: Path) -> None:
    """Saved `Wave 88` checkpoints load cleanly in `Script 1` and pass `Script 2` Jacobian audit."""
    diff_spec = Wave84DiffusionSpec(
        num_layers=6,
        complex_dim=64,
        seq_len=32,
        num_ve_banks=2,
        hash_prior_mode=LexicalHashPriorKind.NONE,
        lindblad_mode=LindbladCorruptionKind.NONE,
        refinement_mode=RiemannianRefinementKind.AUX_SCORE_ONLY_S0,
    )
    adapter, mup_info = build_wave88_bounded_ketflow_adapter(
        diff_spec=diff_spec,
        envelope_mode=Wave88ResidualEnvelopeMode.PERI_NORM_ODE_HIGHWAY,
        device=torch.device("cpu"),
        run_key="w88_pytest_roundtrip",
        micro_batch_size=2,
        warmup_steps=2,
    )
    gen = torch.Generator().manual_seed(9)
    xb = torch.randint(0, 2048, (2, 32), generator=gen, dtype=torch.long)
    yb = torch.randint(0, 2048, (2, 32), generator=gen, dtype=torch.long)
    adapter.train_step_at_tau(xb, yb, step=1, tau_progress=0.05)

    ckpt_file = tmp_path / "w88_pytest_roundtrip.pt"
    torch.save(
        {
            "run_key": "w88_pytest_roundtrip",
            "w88_envelope_mode": Wave88ResidualEnvelopeMode.PERI_NORM_ODE_HIGHWAY.value,
            "w84_diffusion_spec": asdict(diff_spec),
            "depth_mup_info": mup_info,
            "tokens_consumed": 65_536,
            "official_10m_shard0_primary": {"official_shard0_val_ce": 4.51234},
            "state_dict": adapter.model.state_dict(),
        },
        ckpt_file,
    )
    bundle = load_any_quantum_or_classical_checkpoint(ckpt_file, device=torch.device("cpu"))
    assert bundle.family == "wave88_r3_peri_norm_ode_highway"
    assert bundle.num_layers == 6
    assert bundle.complex_dim == 64
    assert bundle.saved_official_10m_ce is not None
    assert abs(bundle.saved_official_10m_ce - 4.51234) < 1.0e-5

    audit = inspect_model_skip_gates_and_jacobians(
        model=bundle.model,
        x_eval=xb,
        y_eval=yb,
        label="w88_pytest_roundtrip",
        hutchinson_probes=2,
    )
    assert audit["passes_non_vanishing_gate"] is True
    assert abs(float(audit["per_layer"][0]["lambda_x"]) - 1.0) < 1.0e-6
    assert 0.80 <= float(audit["per_layer"][1]["lambda_x"]) <= 1.0


def test_wave88_short_arm_smoke_cleanup() -> None:
    """Smoke-test `run_wave88_bounded_arm` on cached FineWeb tokens and clean up temporary artifacts."""
    if not (FINEWEB_CACHE_DIR_900M / "fineweb_train_000001.bin").is_file():
        pytest.skip("FineWeb cache not present")
    arm_spec = Wave88AspectArmSpec(
        variant=Wave88AspectVariant.W88D_6L_D256,
        num_layers=4,
        complex_dim=64,
        num_ve_banks=2,
        matched_w87_key="w87c_6l_d256_ve2_ketflow_t1024_local_wsd",
        role_description="Fast CPU pytest smoke arm (4L, d=64)",
        default_micro_batch=2,
    )
    smoke_key = "w88_pytest_smoke_arm"
    runtime = Wave87LocalRuntimeSpec(
        target_tokens=128,
        seq_len=32,
        max_batch_tokens=64,
        eval_interval_tokens=64,
        shard0_val_tokens=128,
        compile_cuda=False,
        ensure_shards=False,
    )
    repo_root = FINEWEB_CACHE_DIR_900M.parents[1]
    try:
        out = run_wave88_bounded_arm(
            arm_spec=arm_spec,
            envelope_mode=Wave88ResidualEnvelopeMode.PERI_NORM_ODE_HIGHWAY,
            runtime=runtime,
            device=torch.device("cpu"),
            run_key_override=smoke_key,
            certify_official_10m=False,
        )
        assert out["passes_anti_swamping_gate"] is True
        assert out["max_layer_out_rms"] <= W88_MAX_HEALTHY_OUT_RMS
    finally:
        for p in (
            DEFAULT_W88_CKPT_DIR / f"{smoke_key}_best_certified.pt",
            DEFAULT_W88_CKPT_DIR / f"{smoke_key}_arm_summary.json",
            repo_root / ".cache" / "live_logs" / f"{smoke_key}.log",
            repo_root / ".cache" / "live_logs" / f"{smoke_key}_results.json",
            repo_root / ".cache" / "model_cards" / f"{smoke_key}.json",
        ):
            p.unlink(missing_ok=True)
