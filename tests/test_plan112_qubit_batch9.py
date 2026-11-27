"""Unit, algebraic bound, and multi-step Q4-lock tests for Wave 91 Batch 9 (`EXPERIMENT_PLAN_112.md` §3.6)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qdlblocks.benchmarks.entanglement_impurity_auditor import (
    QUADRANT_Q4_HEALTHY_ENTANGLED,
    audit_model_entanglement_and_impurity,
    meets_winning_q4_acceptance,
)
from qdlblocks.benchmarks.qubit_ensemble_runner import (
    QubitEnsembleOptConfig,
    _extract_readout_beta_telemetry,
    build_qubit_ensemble_optimizers,
    compute_qubit_ensemble_unitary_errors,
    partition_qubit_ensemble_parameters,
    wrap_all_phase_tables_,
)
from qdlblocks.layers.qubit_tebd_brickwork import from_product_registers
from qdlblocks.layers.qubit_unconstrained_ops import (
    DEFAULT_PSI0_HIGHWAY_THETA,
    PSI0_HW_MAX_THETA,
    Psi0HighwayGate,
)
from qdlblocks.models.qubit_ensemble_entangled_gpt import (
    TEBD_BRIDGE_THETA_MAX,
    TEBD_BRIDGE_THETA_MIN,
    QuantumCoherentBlock,
    QubitEnsembleEntangledGPT,
    QubitEnsembleModelConfig,
)
from tests.test_plan112_qubit_batch7 import (
    FORBIDDEN_CHANNEL_OPS,
    FORBIDDEN_READOUT_GATE_OPS,
    _OpAndDtypeGuard,
)

# ==============================================================================
# Top-of-File Test Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
B9_TEST_VOCAB: int = 256
B9_TEST_VALID_VOCAB: int = 240
B9_TEST_BOS_ID: int = 239
B9_TEST_BATCH: int = 2
B9_TEST_SEQ: int = 24
B9_BRIDGE_THETA_8L: float = 0.785
B9_BRIDGE_THETA_MIN_8L: float = 0.70
B9_MULTISTEP_ITERS: int = 10
B9_MAX_PURITY_Q4: float = 0.90
B9_MAX_ISO_ERR: float = 0.015
B9_INT8_DELTA_TOL: float = 1.0e-6
B9_HW_ADV_RAWS: tuple[float, ...] = (-50.0, -10.0, -1.0, -0.5, 0.5, 1.0, 10.0, 50.0)
B9_FORBIDDEN_HW_OPS: frozenset[str] = FORBIDDEN_CHANNEL_OPS | frozenset({"aten.clamp"})


def _b9_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_qe_cli() -> ModuleType:
    script_path = _REPO_ROOT / "scripts" / "run_qubit_ensemble_ablation.py"
    spec = importlib.util.spec_from_file_location("run_qubit_ensemble_ablation_b9", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_guard_clean(guard: _OpAndDtypeGuard, forbidden: frozenset[str], label: str) -> None:
    bad = sorted({op for op in guard.op_names if op in forbidden})
    assert not bad, f"Forbidden ops detected in {label}: {bad}"
    assert not guard.complex_ops, f"complex64/complex128 ops detected in {label}: {guard.complex_ops}"


def _make_b9_kron_cfg(**overrides: Any) -> QubitEnsembleModelConfig:
    kw: dict[str, Any] = dict(
        vocab_size=B9_TEST_VOCAB,
        valid_vocab_size=B9_TEST_VALID_VOCAB,
        bos_token_id=B9_TEST_BOS_ID,
        num_phases=48,
        num_registers=12,
        qubits_per_register=4,
        subspace_dim=16,
        bond_dim=2,
        num_attn_heads=6,
        num_layers=4,
        macro_schedule="1:1",
        lift_mode="kronecker",
        pairing_mode="even_odd",
        readout_mode="parseval_proto",
        readout_norm_mode="free_004",
        qkv_proj_mode="c_linear",
        rays_per_register=16,
        num_prototypes=32,
        use_coincidence_gate=True,
        log_gain_min=-1.0,
        use_channel_mlp=True,
        mlp_expansion=2.0,
        channel_mlp_mode="v8_active",
        tebd_bridge_theta=B9_BRIDGE_THETA_8L,
        freeze_tebd_bridge=True,
        tebd_bridge_theta_min=B9_BRIDGE_THETA_MIN_8L,
        use_xsa=True,
        cond_vac_init=0.10,
        cond_inject_eta_max=1.10,
        use_bigram_smear=True,
        ve_mode="continuous_bottleneck",
        ve_bottleneck_dim=32,
        shared_ve_banks=True,
        num_ve_banks=2,
        use_ve_proj=True,
        use_copy_gate=True,
        use_psi0_highway=True,
    )
    kw.update(overrides)
    return QubitEnsembleModelConfig(**kw)


def test_b9_freeze_tebd_bridge_and_theta_min_contract() -> None:
    """Verify `--freeze-tebd-bridge`, `--tebd-bridge-theta-min`, defaults, validation, and CLI parsing."""
    device = _b9_device()
    torch.manual_seed(901)

    default_cfg = QubitEnsembleModelConfig(
        vocab_size=B9_TEST_VOCAB,
        valid_vocab_size=B9_TEST_VALID_VOCAB,
        bos_token_id=B9_TEST_BOS_ID,
    )
    assert default_cfg.freeze_tebd_bridge is False
    assert default_cfg.tebd_bridge_theta_min == pytest.approx(TEBD_BRIDGE_THETA_MIN)

    with pytest.raises(ValueError, match="tebd_bridge_theta_min"):
        QubitEnsembleModelConfig(tebd_bridge_theta_min=-0.05)
    with pytest.raises(ValueError, match="tebd_bridge_theta_min"):
        QubitEnsembleModelConfig(tebd_bridge_theta_min=TEBD_BRIDGE_THETA_MAX)

    frozen_cfg = _make_b9_kron_cfg(num_layers=2, freeze_tebd_bridge=True)
    frozen_model = QubitEnsembleEntangledGPT(frozen_cfg).to(device=device)
    coh_blocks = [b for b in frozen_model.blocks if isinstance(b, QuantumCoherentBlock)]
    assert len(coh_blocks) == 1
    cb = coh_blocks[0]
    assert cb.bridge_theta_raw is not None
    assert cb.bridge_theta_raw.requires_grad is False
    assert cb.bridge_theta_min == pytest.approx(B9_BRIDGE_THETA_MIN_8L)
    assert float(cb.effective_bridge_theta().item()) == pytest.approx(B9_BRIDGE_THETA_8L, abs=1.0e-4)

    part = partition_qubit_ensemble_parameters(frozen_model)
    assert all(p is not cb.bridge_theta_raw for p in part.adamw_scalar_gates)

    ro_tel = _extract_readout_beta_telemetry(frozen_model)
    assert ro_tel["tebd_bridge_theta"] == pytest.approx(B9_BRIDGE_THETA_8L, abs=1.0e-4)

    bundle = build_qubit_ensemble_optimizers(
        frozen_model,
        QubitEnsembleOptConfig(stiefel_penalty=0.02, polar_stiefel_retract=True, rays_stiefel_muon=True, rays_lr=0.012),
    )
    idx = torch.randint(0, B9_TEST_VALID_VOCAB - 1, (B9_TEST_BATCH, B9_TEST_SEQ), device=device)
    tgt = torch.roll(idx, shifts=-1, dims=1)
    raw_before = float(cb.bridge_theta_raw.detach().item())
    loss, _ = frozen_model(idx, tgt)
    loss.backward()
    assert cb.bridge_theta_raw.grad is None
    if bundle.muon_opt is not None:
        bundle.muon_opt.step()
    if bundle.adam_opt is not None:
        bundle.adam_opt.step()
    assert float(cb.bridge_theta_raw.detach().item()) == pytest.approx(raw_before, abs=0.0)
    assert float(cb.effective_bridge_theta().item()) == pytest.approx(B9_BRIDGE_THETA_8L, abs=1.0e-4)

    unfrozen_cfg = _make_b9_kron_cfg(num_layers=2, freeze_tebd_bridge=False, tebd_bridge_theta_min=B9_BRIDGE_THETA_MIN_8L)
    unfrozen_model = QubitEnsembleEntangledGPT(unfrozen_cfg).to(device=device)
    ucb = [b for b in unfrozen_model.blocks if isinstance(b, QuantumCoherentBlock)][0]
    assert ucb.bridge_theta_raw is not None and ucb.bridge_theta_raw.requires_grad is True
    upart = partition_qubit_ensemble_parameters(unfrozen_model)
    assert any(p is ucb.bridge_theta_raw for p in upart.adamw_scalar_gates)
    with torch.no_grad():
        ucb.bridge_theta_raw.zero_()
    assert float(ucb.effective_bridge_theta().item()) == pytest.approx(B9_BRIDGE_THETA_MIN_8L, abs=1.0e-5)

    qe_cli = _load_qe_cli()
    args = qe_cli.build_arg_parser().parse_args(
        [
            "--readout-mode",
            "parseval_proto",
            "--readout-norm-mode",
            "free_004",
            "--mlp-expansion",
            "2.0",
            "--tebd-bridge-theta",
            str(B9_BRIDGE_THETA_8L),
            "--freeze-tebd-bridge",
            "--tebd-bridge-theta-min",
            str(B9_BRIDGE_THETA_MIN_8L),
        ]
    )
    resolved = qe_cli.resolve_model_cfg_from_args(args)
    assert resolved.readout_mode == "parseval_proto"
    assert resolved.readout_norm_mode == "free_004"
    assert resolved.mlp_expansion == pytest.approx(2.0)
    assert resolved.tebd_bridge_theta == pytest.approx(B9_BRIDGE_THETA_8L)
    assert resolved.freeze_tebd_bridge is True
    assert resolved.tebd_bridge_theta_min == pytest.approx(B9_BRIDGE_THETA_MIN_8L)


def test_b9_psi0_highway_algebraic_bound_and_zero_forbidden_ops() -> None:
    """Verify `Psi0HighwayGate` algebraic `(-0.25, +0.25)` bound, norm preservation, & 0 forbidden ops."""
    device = _b9_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(902)

    assert PSI0_HW_MAX_THETA == pytest.approx(0.25)
    hw = Psi0HighwayGate(num_layers=4, num_registers=8).to(device=device)

    # Near-linear behavior at DEFAULT_PSI0_HIGHWAY_THETA (0.08)
    eff_init = hw.effective_theta(0)
    assert torch.all(eff_init > 0.07) and torch.all(eff_init < DEFAULT_PSI0_HIGHWAY_THETA)

    # Strict |theta| < 0.25 under large positive/negative raw drifts & odd symmetry
    with torch.no_grad():
        for raw_val in B9_HW_ADV_RAWS:
            hw.theta_x0.fill_(raw_val)
            eff = hw.effective_theta()
            assert torch.all(eff.abs() < PSI0_HW_MAX_THETA), f"theta escaped (-0.25, 0.25) at raw={raw_val}: {eff.max().item()}"
            hw.theta_x0.fill_(-raw_val)
            eff_neg = hw.effective_theta()
            assert torch.allclose(eff_neg, -eff, atol=1.0e-6)
        hw.theta_x0.fill_(DEFAULT_PSI0_HIGHWAY_THETA)

    x_r = F.normalize(torch.randn(B9_TEST_BATCH, B9_TEST_SEQ, 8, 4, device=device), dim=-1).to(dtype=dtype)
    x_i = torch.zeros_like(x_r)
    mps_hw = from_product_registers(x_r, x_i, bond_dim=2)
    sites_re = [s.detach().clone().requires_grad_(True) for s in mps_hw.sites_re]
    sites_im = [s.detach().clone().requires_grad_(True) for s in mps_hw.sites_im]
    p_r = F.normalize(torch.randn(B9_TEST_BATCH, B9_TEST_SEQ, 8, 4, device=device), dim=-1).to(dtype=dtype)
    p_i = torch.zeros_like(p_r)

    guard = _OpAndDtypeGuard()
    with guard:
        out_re, out_im = hw(1, sites_re, sites_im, p_r, p_i)
        sum(r.float().square().mean() + i.float().square().mean() for r, i in zip(out_re, out_im)).backward()

    _assert_guard_clean(guard, B9_FORBIDDEN_HW_OPS, "Psi0HighwayGate")
    assert hw.theta_x0.grad is not None and torch.isfinite(hw.theta_x0.grad).all()
    assert float(hw.theta_x0.grad[1].abs().max().item()) > 1.0e-7

    for sr, si, or_, oi in zip(sites_re, sites_im, out_re, out_im):
        in_norm = (sr.detach().float().square() + si.detach().float().square()).sum(dim=(-3, -2, -1))
        out_norm = (or_.detach().float().square() + oi.detach().float().square()).sum(dim=(-3, -2, -1))
        assert torch.allclose(out_norm, in_norm, atol=2.0e-2, rtol=2.0e-2)


def test_b9_parseval_free004_mlp2_int8_lossless_and_zero_complex64() -> None:
    """Verify `parseval_proto + free_004 + mlp=2.0` has 0 complex64, 0 forbidden ops, & 0.000 int8 delta."""
    device = _b9_device()
    torch.manual_seed(903)

    cfg = _make_b9_kron_cfg(num_layers=4)
    model = QubitEnsembleEntangledGPT(cfg).to(device=device)
    assert model.channel_mlps[0].hidden_dim == 2 * model.complex_dim
    assert getattr(model.readout.strategy, "is_free_004", False) is True

    idx = torch.randint(0, B9_TEST_VALID_VOCAB - 1, (B9_TEST_BATCH, B9_TEST_SEQ), device=device)
    idx[:, 8] = B9_TEST_BOS_ID
    tgt = torch.roll(idx, shifts=-1, dims=1)

    model.train()
    bb_guard = _OpAndDtypeGuard()
    with bb_guard:
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            psi_re, psi_im = model.forward_backbone(idx)
            (psi_re.float().square().mean() + psi_im.float().square().mean()).backward()
    _assert_guard_clean(bb_guard, B9_FORBIDDEN_HW_OPS, "Batch 9 backbone")
    model.zero_grad(set_to_none=True)

    ro_guard = _OpAndDtypeGuard()
    with ro_guard:
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h_ro = model.extract_readout_features(idx)
            h_ro.float().square().mean().backward()
    _assert_guard_clean(ro_guard, FORBIDDEN_READOUT_GATE_OPS, "Batch 9 extract_readout_features")
    model.zero_grad(set_to_none=True)

    full_guard = _OpAndDtypeGuard()
    with full_guard:
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss, _ = model(idx, tgt)
        loss.backward()
    assert not full_guard.complex_ops, f"complex64/complex128 ops in forward_loss: {full_guard.complex_ops}"
    assert torch.isfinite(loss)
    model.zero_grad(set_to_none=True)

    model.eval()
    model.prepare_eval_cache()
    with torch.no_grad():
        h_before = model.extract_readout_features(idx)
        loss_b, hits_b, n_b = model.eval_chunked_logits_loss_top1(h_before, tgt, eval_chunk_size=64)
        exported = model.export_int8_phases()
        assert "read_in" in exported
        model.read_in.phase_table.load_int8_(exported["read_in"])
        model.prepare_eval_cache()
        h_after = model.extract_readout_features(idx)
        loss_a, hits_a, n_a = model.eval_chunked_logits_loss_top1(h_after, tgt, eval_chunk_size=64)
    assert abs((loss_b / max(1, n_b)) - (loss_a / max(1, n_a))) < B9_INT8_DELTA_TOL
    assert hits_b == hits_a


def test_b9_multistep_s0_to_s10_q4_healthy_entangled_invariance() -> None:
    """Verify S0 -> S10 multi-step Q4 lock, frozen bridge, IsoErr <= 0.015, and highway perturbation safety."""
    device = _b9_device()
    torch.manual_seed(904)

    cfg = _make_b9_kron_cfg(num_layers=8)
    model = QubitEnsembleEntangledGPT(cfg).to(device=device)
    bundle = build_qubit_ensemble_optimizers(
        model,
        QubitEnsembleOptConfig(
            muon_lr=0.030,
            stiefel_lr=0.012,
            phase_lr=0.08,
            rays_lr=0.012,
            rays_stiefel_muon=True,
            scalar_lr=0.003,
            ve_lr=0.06,
            stiefel_penalty=0.02,
            stiefel_retract_every=1,
            polar_stiefel_retract=True,
            vocab_wd=0.01,
        ),
    )

    audit_toks = torch.randint(0, B9_TEST_VALID_VOCAB - 1, (B9_TEST_BATCH, B9_TEST_SEQ), device=device)
    audit_toks[:, B9_TEST_SEQ // 2] = B9_TEST_BOS_ID

    with torch.no_grad():
        ent_s0 = audit_model_entanglement_and_impurity(model, audit_toks, bos_token_id=B9_TEST_BOS_ID)
    assert ent_s0.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED
    assert meets_winning_q4_acceptance(ent_s0, subspace_dim=16)
    assert ent_s0.marginal_purity_mean < B9_MAX_PURITY_Q4

    model.train()
    for step in range(B9_MULTISTEP_ITERS):
        xb = torch.randint(0, B9_TEST_VALID_VOCAB - 1, (B9_TEST_BATCH, B9_TEST_SEQ), device=device)
        xb[:, 0] = B9_TEST_BOS_ID
        yb = torch.roll(xb, shifts=-1, dims=1)
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss, _ = model(xb, yb)
        assert torch.isfinite(loss)
        loss.backward()
        if bundle.muon_opt is not None:
            bundle.muon_opt.step()
        if bundle.adam_opt is not None:
            bundle.adam_opt.step()
        wrap_all_phase_tables_(model)

    model.eval()
    with torch.no_grad():
        ent_s10 = audit_model_entanglement_and_impurity(model, audit_toks, bos_token_id=B9_TEST_BOS_ID)
    assert ent_s10.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED, f"Drifted out of Q4 at S10: {ent_s10}"
    assert meets_winning_q4_acceptance(ent_s10, subspace_dim=16)
    assert ent_s10.marginal_purity_mean < B9_MAX_PURITY_Q4
    assert compute_qubit_ensemble_unitary_errors(model) <= B9_MAX_ISO_ERR

    coh_blocks = [b for b in model.blocks if isinstance(b, QuantumCoherentBlock)]
    for cb in coh_blocks:
        assert float(cb.effective_bridge_theta().item()) == pytest.approx(B9_BRIDGE_THETA_8L, abs=1.0e-4)

    # Even if optimizer pushes Psi0HighwayGate.theta_x0 to +5.0, algebraic cap prevents purity >= 0.95 collapse
    assert model.psi0_highway is not None
    with torch.no_grad():
        model.psi0_highway.theta_x0.fill_(5.0)
        ent_adv = audit_model_entanglement_and_impurity(model, audit_toks, bos_token_id=B9_TEST_BOS_ID)
    assert ent_adv.marginal_purity_mean < 0.95, f"Adversarial theta_x0=5.0 collapsed purity: {ent_adv}"
    assert ent_adv.shared_entropy_fraction >= 0.30
    assert ent_adv.axis2_noncommutativity > 0.05


def test_b9_int8_ste_ulp_roundtrip_seed905_exact_parity() -> None:
    """Regression test for IEEE-754 float32 ULP STE rounding on seed=905 (`diff == 0.0`, `grad == 1.0`)."""
    from qdlblocks.layers.qubit_phase_lift import INT8_PHASE_STEP_RAD, _quantize_wrap_int8

    device = _b9_device()
    torch.manual_seed(905)

    cfg = _make_b9_kron_cfg(num_layers=4)
    model = QubitEnsembleEntangledGPT(cfg).to(device=device)
    idx = torch.randint(0, B9_TEST_VALID_VOCAB - 1, (B9_TEST_BATCH, B9_TEST_SEQ), device=device)
    tgt = torch.roll(idx, shifts=-1, dims=1)

    table = model.read_in.phase_table
    phi_ste = table(idx)
    with torch.no_grad():
        raw_phi = F.embedding(idx.to(torch.long), table.phase_fp32)
        expected_phi_q = _quantize_wrap_int8(raw_phi).to(torch.float32) * INT8_PHASE_STEP_RAD
        assert float((phi_ste - expected_phi_q).abs().max().item()) == 0.0
    phi_ste.sum().backward()
    assert table.phase_fp32.grad is not None
    counts = torch.bincount(idx.reshape(-1), minlength=table.vocab_size).to(dtype=torch.float32)
    assert torch.equal(table.phase_fp32.grad, counts.unsqueeze(-1).expand_as(table.phase_fp32.grad))
    model.zero_grad(set_to_none=True)

    model.eval()
    model.prepare_eval_cache()
    with torch.no_grad():
        h_before = model.extract_readout_features(idx)
        loss_b, hits_b, n_b = model.eval_chunked_logits_loss_top1(h_before, tgt, eval_chunk_size=64)
        exported = model.export_int8_phases()
        model.read_in.phase_table.load_int8_(exported["read_in"])
        model.prepare_eval_cache()
        h_after = model.extract_readout_features(idx)
        loss_a, hits_a, n_a = model.eval_chunked_logits_loss_top1(h_after, tgt, eval_chunk_size=64)
    assert float((h_before - h_after).abs().max().item()) == 0.0
    assert abs((loss_b / max(1, n_b)) - (loss_a / max(1, n_a))) == 0.0
    assert hits_b == hits_a

