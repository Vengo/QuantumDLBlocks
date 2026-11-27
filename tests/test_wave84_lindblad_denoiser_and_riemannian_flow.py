"""CPU unit tests for `Wave 84` Quantum Lindblad Denoiser & Riemannian Flow (`EXPERIMENT_PLAN_105.md`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from qdlblocks.benchmarks.architecture_xray_diagnostics import (
    FINEWEB_BOS_TOKEN_ID,
    VALID_FINEWEB_VOCAB_SIZE,
)
from qdlblocks.benchmarks.wave84_ablation_and_speedrun_runner import (
    Wave84AblationArmKind,
    resolve_wave84_ablation_arm_spec,
)
from qdlblocks.benchmarks.wave84_lindblad_denoiser_and_riemannian_flow import (
    MultiHashBigramKetBank,
    RiemannianRefinementKind,
    SphericalRiemannianScoreRefiner,
    apply_orthogonal_lindblad_ket_channel,
    build_wave84_denoiser_adapter,
    project_onto_ket_tangent_space,
)


def test_orthogonal_lindblad_channel_unit_rms_and_bos_invariance() -> None:
    """Verify exact unit RMS, `<BOS>` cleanliness, and `tau_max=0` identity of Lindblad channel."""
    torch.manual_seed(42)
    bsz, seq_len, d_real = 2, 16, 128
    psi_raw = torch.randn(bsz, seq_len, d_real)
    idx = torch.randint(0, 1000, (bsz, seq_len))
    idx[0, 0] = FINEWEB_BOS_TOKEN_ID
    idx[1, 7] = FINEWEB_BOS_TOKEN_ID

    psi_clean = F.rms_norm(psi_raw, (d_real,), eps=1.0e-6)
    psi_zero = apply_orthogonal_lindblad_ket_channel(psi_raw, idx, tau_max=0.0)
    assert torch.allclose(psi_zero, psi_clean, atol=1.0e-6)

    psi_noisy = apply_orthogonal_lindblad_ket_channel(psi_raw, idx, tau_max=0.25)
    rms = psi_noisy.pow(2).mean(dim=-1).sqrt()
    assert float((rms - 1.0).abs().max().item()) < 1.0e-5
    assert torch.allclose(psi_noisy[0, 0], psi_clean[0, 0], atol=1.0e-6)
    assert torch.allclose(psi_noisy[1, 7], psi_clean[1, 7], atol=1.0e-6)
    assert float((psi_noisy[0, 3] - psi_clean[0, 3]).abs().max().item()) > 1.0e-3


def test_multi_hash_bigram_ket_bank_zero_cross_bos_leakage() -> None:
    """Verify `MultiHashBigramKetBank` isolates bigrams strictly across `<BOS>` document boundaries."""
    torch.manual_seed(7)
    d_real = 128
    bank = MultiHashBigramKetBank(real_dim=d_real, num_buckets=1024, lowrank_dim=64)
    idx_a = torch.tensor([[10, 20, 30, FINEWEB_BOS_TOKEN_ID, 40, 50]], dtype=torch.long)
    idx_b = torch.tensor([[99, 88, 77, FINEWEB_BOS_TOKEN_ID, 40, 50]], dtype=torch.long)

    x_base = torch.randn(1, 6, d_real)
    out_a = bank(idx_a, x_base)
    out_b = bank(idx_b, x_base)

    # Tokens at `<BOS>` (pos 3) and immediately after `<BOS>` (pos 4) + intra-doc2 (pos 5) must match 100%
    max_doc2_diff = float((out_a[:, 3:] - out_b[:, 3:]).abs().max().item())
    assert max_doc2_diff == 0.0
    assert float((out_a[:, 1:3] - out_b[:, 1:3]).abs().max().item()) > 1.0e-4


def test_spherical_riemannian_score_refiner_tangent_orthogonality() -> None:
    """Verify tangent velocity orthogonality `<z, V(z, c, tau)> == 0` and unit-RMS Euler steps."""
    torch.manual_seed(11)
    d_real = 128
    refiner = SphericalRiemannianScoreRefiner(
        real_dim=d_real,
        mode=RiemannianRefinementKind.PREDICTOR_CORRECTOR_S2,
    )
    z = F.rms_norm(torch.randn(2, 12, d_real), (d_real,), eps=1.0e-6)
    ctx = F.rms_norm(torch.randn(2, 12, d_real), (d_real,), eps=1.0e-6)
    tau = torch.full((2, 12, 1), 0.35)

    v_tan = refiner.velocity_fields[0](z, ctx, tau)
    dot = (z.float() * v_tan.float()).mean(dim=-1).abs().max().item()
    assert float(dot) < 1.0e-5

    z_out = refiner.transport_ket_deterministically(ctx)
    rms_out = z_out.pow(2).mean(dim=-1).sqrt()
    assert float((rms_out - 1.0).abs().max().item()) < 1.0e-5

    v_proj = project_onto_ket_tangent_space(z, torch.randn_like(z))
    assert float((z.float() * v_proj.float()).mean(dim=-1).abs().max().item()) < 1.0e-5


def test_wave84_1l_and_2l_all_arms_zero_unused_params_and_zero_eval_leakage() -> None:
    """Verify `1L` and `2L` across `D0..D5` have `0` unused parameters and `0.0` eval target leakage."""
    cpu = torch.device("cpu")
    xb = torch.randint(0, VALID_FINEWEB_VOCAB_SIZE - 1, (2, 32), dtype=torch.long)
    xb[:, 0] = FINEWEB_BOS_TOKEN_ID
    yb = torch.randint(0, VALID_FINEWEB_VOCAB_SIZE - 1, (2, 32), dtype=torch.long)

    for n_layers in (1, 2):
        for arm in Wave84AblationArmKind:
            spec = resolve_wave84_ablation_arm_spec(
                arm=arm,
                num_layers=n_layers,
                complex_dim=64,
                seq_len=32,
            )
            adapter = build_wave84_denoiser_adapter(
                diff_spec=spec,
                precision_mode="bf16_padded",
                device=cpu,
                micro_batch_size=2,
                warmup_steps=4,
                wsd_cooldown_fraction=0.30,
                compile_cuda=False,
                seed=123,
            )
            # Check strict optimizer parameter partition (every trainable param in exactly 1 group)
            opt_param_ids: list[int] = []
            for opt in adapter.optimizers:
                for grp in opt.param_groups:
                    for p in grp["params"]:
                        opt_param_ids.append(id(p))
            trainable_ids = [id(p) for p in adapter.model.parameters() if p.requires_grad]
            assert len(opt_param_ids) == len(set(opt_param_ids))
            assert set(opt_param_ids) == set(trainable_ids)

            # Check forward+backward finite gradients and zero unused parameters
            adapter.model.train()
            for opt in adapter.optimizers:
                opt.zero_grad(set_to_none=True)
            _, loss = adapter.model(xb, targets=yb)
            assert loss is not None and torch.isfinite(loss)
            loss.backward()
            unused = [
                n for n, p in adapter.model.named_parameters() if p.requires_grad and p.grad is None
            ]
            assert unused == [], f"Unused params in {n_layers}L {arm.value}: {unused}"
            non_finite = [
                n
                for n, p in adapter.model.named_parameters()
                if p.grad is not None and not torch.isfinite(p.grad).all()
            ]
            assert non_finite == [], f"Non-finite grads in {n_layers}L {arm.value}: {non_finite}"

            # Check strict causal invariance on evaluation (modifying future token t>=16 cannot alter t<16)
            if arm == Wave84AblationArmKind.D5_UNIFIED_A_PLUS_B:
                adapter.model.eval()
                xb_mut = xb.clone()
                xb_mut[:, 16:] = (xb_mut[:, 16:] + 137) % 1000
                with torch.no_grad():
                    logits_a, _ = adapter.model(xb, return_logits=True)
                    logits_b, _ = adapter.model(xb_mut, return_logits=True)
                assert logits_a is not None and logits_b is not None
                causal_diff = float((logits_a[:, :16] - logits_b[:, :16]).abs().max().item())
                assert causal_diff == 0.0


def test_wave84_ablation_screen_and_speedrun_end_to_end_cpu_smoke(tmp_path) -> None:
    """Smoke-test full `run_wave84_diffusion_ablation_screen` + `run_wave84_quantum_denoiser_speedrun`."""
    from qdlblocks.benchmarks.wave84_ablation_and_speedrun_runner import (
        Wave84AblationScreenConfig,
        Wave84SpeedrunConfig,
        run_wave84_diffusion_ablation_screen,
        run_wave84_quantum_denoiser_speedrun,
    )

    cpu = torch.device("cpu")
    scr_cfg = Wave84AblationScreenConfig(
        arms=(
            Wave84AblationArmKind.D0_W83B_BASELINE,
            Wave84AblationArmKind.D5_UNIFIED_A_PLUS_B,
        ),
        num_layers=2,
        complex_dim=64,
        seq_len=64,
        ablation_tokens=1024,
        batch_tokens=256,
        micro_batch_size=2,
        seed=77,
    )
    scr_json = tmp_path / "screen.json"
    rep = run_wave84_diffusion_ablation_screen(scr_cfg, device=cpu, json_out=scr_json)
    assert rep["status"] == "ok"
    assert scr_json.exists()

    spec_d5 = resolve_wave84_ablation_arm_spec(
        Wave84AblationArmKind.D5_UNIFIED_A_PLUS_B,
        num_layers=2,
        complex_dim=64,
        seq_len=64,
    )
    spd_cfg = Wave84SpeedrunConfig(
        run_key="w84_cpu_smoke_test",
        diff_spec=spec_d5,
        target_tokens=1024,
        max_batch_tokens=512,
        micro_batch_size=2,
        eval_interval_tokens=512,
        wsd_cooldown_fraction=0.40,
        seed=77,
    )
    out_j = tmp_path / "results.json"
    sum_j = tmp_path / "summary.json"
    summary = run_wave84_quantum_denoiser_speedrun(
        cfg=spd_cfg,
        device=cpu,
        out_json_path=out_j,
        summary_json_path=sum_j,
        shard0_val_tokens=1024,
    )
    assert summary["completed"] is True
    assert out_j.exists() and sum_j.exists()

