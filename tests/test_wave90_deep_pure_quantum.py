"""Unit, Quantum Invariant, & Rule-9 Two-Layer Autograd Suite for Wave 90 (`EXPERIMENT_PLAN_111.md`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from qdlblocks.benchmarks.autograd_efficiency_auditor import (
     DEFAULT_FORBIDDEN_POLYNOMIAL_OPS,
    OpCountingDispatchMode,
    audit_chunked_nll_autograd_efficiency,
)
from qdlblocks.benchmarks.wave90_deep_pure_quantum_lab import (
    Wave90ArmSpec,
    Wave90ArmVariant,
    Wave90DeepQuantumAdapter,
    Wave90DeepQuantumLM,
    Wave90QuantumParadigmMode,
    audit_quantum_conservation_and_layer_gradients,
    audit_right_unitary_gauge_invariance,
    build_wave90_quantum_optimizers,
    get_wave90_arm_spec,
    vacuum_polynomial_born_chunked_ce,
)


def test_rule9_two_layer_vacuum_polynomial_born_ce_gate() -> None:
    """Verify Layer-1 `gradcheck` (`float64`) + Layer-2 `OpCountingDispatchMode` on `_SinglePassVacuumPolynomialBornCEFn`."""
    torch.manual_seed(42)
    n_tok, d_voc, v_sz = 12, 16, 48
    psi64 = F.normalize(torch.randn(n_tok, d_voc, dtype=torch.float64), dim=-1).detach().requires_grad_(True)
    w64 = (F.normalize(torch.randn(v_sz, d_voc, dtype=torch.float64), dim=-1) * 4.0).detach().requires_grad_(True)
    theta64 = (0.2 * torch.randn(v_sz, dtype=torch.float64)).detach().requires_grad_(True)
    targets = torch.randint(0, v_sz, (n_tok,), dtype=torch.long)
    targets[3] = -100

    assert torch.autograd.gradcheck(
        lambda p, w, th: vacuum_polynomial_born_chunked_ce(p, w, th, targets, chunk_tokens=5),
        (psi64, w64, theta64),
        eps=1.0e-6,
        atol=1.0e-4,
        rtol=1.0e-3,
    )

    psi32 = F.normalize(torch.randn(16, 32, dtype=torch.float32), dim=-1).detach().requires_grad_(True)
    w32 = (F.normalize(torch.randn(96, 32, dtype=torch.float32), dim=-1) * 5.0).detach().requires_grad_(True)
    th32 = torch.zeros(96, dtype=torch.float32, requires_grad=True)
    y32 = torch.randint(0, 96, (16,), dtype=torch.long)

    report = audit_chunked_nll_autograd_efficiency(
        lambda: vacuum_polynomial_born_chunked_ce(psi32, w32, th32, y32, chunk_tokens=8),
        fn_name="SinglePassVacuumPolynomialBornCEFn",
        num_chunks=2,
    )
    assert report.passed, f"Rule 9 efficiency audit failed: {report}"
    assert report.bwd_to_fwd_bmm_ratio <= 3.05
    assert report.bwd_to_fwd_pow_ratio <= 1.05
    assert report.forbidden_ops_detected == ()


def test_end_to_end_24l_q2_zero_exponential_ops() -> None:
    """Verify full `24L` `Q2` (`W90D` micro-vocab) forward + backward dispatches ZERO `exp`/`softmax`/`logsumexp`."""
    torch.manual_seed(101)
    spec = Wave90ArmSpec(
        variant=Wave90ArmVariant.W90D_24L_Q2_E2E_POLY_BORN,
        paradigm=Wave90QuantumParadigmMode.Q2_END_TO_END_POLY_BORN_VACUUM,
        num_layers=24,
        complex_dim=32,
        num_ve_banks=4,
        role_description="24L Q2 micro-vocab zero-exp test",
        default_micro_batch=2,
    )
    model = Wave90DeepQuantumLM(spec, vocab_size=128)
    model.calibrate_empirical_unigram_povm(torch.randint(0, 128, (512,)))
    idx = torch.randint(0, 128, (2, 16), dtype=torch.long)
    yb = torch.randint(0, 128, (2, 16), dtype=torch.long)

    with OpCountingDispatchMode() as fwd_mode:
        loss = model.forward_loss(idx, yb)
    with OpCountingDispatchMode() as bwd_mode:
        loss.backward()

    for op in DEFAULT_FORBIDDEN_POLYNOMIAL_OPS:
        assert fwd_mode.op_counts.get(op, 0) == 0, f"Forbidden op {op} in 24L Q2 forward: {fwd_mode.op_counts}"
        assert bwd_mode.op_counts.get(op, 0) == 0, f"Forbidden op {op} in 24L Q2 backward: {bwd_mode.op_counts}"


def test_24l_quantum_conservation_gradients_gauge_and_stiefel_step() -> None:
    """Verify `24L` `Q1`, `Q2`, `Q3` conservation, non-vanishing gradients, $U(R)$ gauge invariance, & Stiefel step."""
    gauge = audit_right_unitary_gauge_invariance(num_heads=4, head_dim=16, purif_rank=4, seq_len=12)
    assert gauge["max_density_gauge_diff"] < 1.0e-5, f"Right-U(R) gauge broken: {gauge}"
    assert gauge["max_trace_err"] < 1.0e-5, f"Density trace broken: {gauge}"

    # Check all 6 canonical arm specs resolve cleanly
    for var in Wave90ArmVariant:
        arm = get_wave90_arm_spec(var)
        assert arm.num_layers in (6, 24)

    idx = torch.randint(0, 96, (2, 12), dtype=torch.long)
    yb = torch.randint(0, 96, (2, 12), dtype=torch.long)

    for paradigm, var in (
        (Wave90QuantumParadigmMode.Q1_UNITARY_BORN_TRUNK_PARSEVAL, Wave90ArmVariant.W90B_24L_Q1_UNITARY_BORN),
        (Wave90QuantumParadigmMode.Q2_END_TO_END_POLY_BORN_VACUUM, Wave90ArmVariant.W90D_24L_Q2_E2E_POLY_BORN),
        (Wave90QuantumParadigmMode.Q3_PURE_DENSITY_MATRIX_CHANNEL, Wave90ArmVariant.W90F_24L_Q3_PURE_DENSITY),
    ):
        torch.manual_seed(77)
        spec = Wave90ArmSpec(
            variant=var,
            paradigm=paradigm,
            num_layers=24,
            complex_dim=32,
            num_ve_banks=4,
            role_description=f"24L {paradigm.value} conservation test",
            default_micro_batch=2,
        )
        model = Wave90DeepQuantumLM(spec, vocab_size=96)
        audit = audit_quantum_conservation_and_layer_gradients(model, idx, yb)
        assert audit["max_layer_state_norm_or_trace_err"] <= 0.02, f"{paradigm}: {audit}"
        assert audit["grad_rms_min_over_max"] >= 0.08, f"{paradigm} vanishing grad: {audit}"
        assert audit["passes_quantum_conservation_and_grad_gate"] is True

        opts, mup_meta = build_wave90_quantum_optimizers(model)
        assert abs(mup_meta["depth_mup_multiplier"] - (12.0 / 24.0) ** 0.5) < 1.0e-4
        adapter = Wave90DeepQuantumAdapter(
            key=var.value, model=model, optimizers=opts, device=torch.device("cpu"), micro_batch_size=2, warmup_steps=4
        )
        tr_loss, _ = adapter.train_step_at_tau(idx, yb, step=1, tau_progress=0.25)
        assert torch.isfinite(torch.tensor(tr_loss))
        nll, ok, tot = model.evaluate_chunked_nll_and_top1(idx, yb, max_chunk_tokens=16)
        assert tot == idx.numel() and nll > 0.0 and 0 <= ok <= tot
        log_p, span = adapter.predict_log_probs_and_span(idx)
        assert log_p.shape == (2, 12, 96) and span.shape == (2, 12)
        assert torch.allclose(torch.exp(log_p).sum(dim=-1), torch.ones_like(span), atol=1.0e-3)
