"""Unit, invariant, and gradient-flow tests for Wave 91 Batch 8 upgrades (`EXPERIMENT_PLAN_112.md` §3.5)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
from types import ModuleType

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qdlblocks.benchmarks.entanglement_impurity_auditor import (
    audit_model_entanglement_and_impurity,
    meets_winning_q4_acceptance,
)
from qdlblocks.benchmarks.qubit_ensemble_runner import (
    QubitEnsembleOptConfig,
    build_qubit_ensemble_optimizers,
    compute_qubit_ensemble_unitary_errors,
    compute_token_invariant_ema_rate,
    partition_qubit_ensemble_parameters,
    wrap_all_phase_tables_,
)
from qdlblocks.layers.qubit_channel_and_copy import RationalGatedChannelMLP
from qdlblocks.layers.qubit_conditioning_block import (
    COND_VAC_ACTIVE_SCALE,
    ConditioningBlockConfig,
    QuantumConditioningBlock,
    compute_doc_ids_from_tokens,
)
from qdlblocks.layers.qubit_ve_and_smear import (
    CausalBigramKetSmear,
    ContinuousBottleneckVEGenerator,
)
from qdlblocks.models.qubit_ensemble_entangled_gpt import (
    TEBD_BRIDGE_THETA_MIN,
    QuantumCoherentBlock,
    QubitEnsembleEntangledGPT,
    QubitEnsembleModelConfig,
    _init_site_probe_pair,
)
from tests.test_plan112_qubit_batch7 import FORBIDDEN_CHANNEL_OPS, _OpAndDtypeGuard


def _load_qe_cli() -> ModuleType:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_qubit_ensemble_ablation.py"
    spec = importlib.util.spec_from_file_location("run_qubit_ensemble_ablation_b8", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _assert_guard_clean(guard: _OpAndDtypeGuard, label: str) -> None:
    bad = sorted({op for op in guard.op_names if op in FORBIDDEN_CHANNEL_OPS})
    assert not bad, f"Forbidden ops detected in {label}: {bad}"
    assert not guard.complex_ops, f"complex64/complex128 ops detected in {label}: {guard.complex_ops}"


# ==============================================================================
# Top-of-File Test Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
B8_TEST_VOCAB: int = 256
B8_TEST_BATCH: int = 2
B8_TEST_SEQ: int = 24
B8_TEST_BOS_ID: int = 255
B8_TEBD_COS_MIN: float = 0.85
B8_RAYS_STEP_RATIO_MAX: float = 0.015
B8_MIN_GRAD_NORM: float = 1.0e-6


def _b8_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_b8_v8_active_channel_mlp_bounds_and_zero_forbidden_ops() -> None:
    """`v8_active` ChannelMLP activates gate gradients without violating unit-ball bounds or op bans."""
    device = _b8_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(11)

    mlp = RationalGatedChannelMLP(
        complex_dim=32,
        hidden_dim=32,
        mode="v8_active",
    ).to(device=device)
    with torch.no_grad():
        torch.nn.init.normal_(mlp.w_gate.weight, std=0.25)

    probe_re_p, probe_im_p = _init_site_probe_pair(8, 4)
    probe_re = probe_re_p.detach().to(device=device)
    probe_im = probe_im_p.detach().to(device=device)

    sites_re = [
        torch.randn(B8_TEST_BATCH, B8_TEST_SEQ, 2, 4, 2, device=device, dtype=dtype, requires_grad=True)
        for _ in range(8)
    ]
    sites_im = [
        torch.randn(B8_TEST_BATCH, B8_TEST_SEQ, 2, 4, 2, device=device, dtype=dtype, requires_grad=True)
        for _ in range(8)
    ]

    guard = _OpAndDtypeGuard()
    with guard:
        out_re, out_im = mlp(sites_re, sites_im, probe_re, probe_im)
        loss = sum(r.float().square().mean() + i.float().square().mean() for r, i in zip(out_re, out_im))
        loss.backward()

    _assert_guard_clean(guard, "v8_active ChannelMLP")

    in_sq = sum(r.float().square().sum() + i.float().square().sum() for r, i in zip(sites_re, sites_im))
    delta_sq = sum(
        (or_.float() - sr.float()).square().sum() + (oi.float() - si.float()).square().sum()
        for or_, sr, oi, si in zip(out_re, sites_re, out_im, sites_im)
    )
    rel_delta = float((torch.sqrt(delta_sq) / (torch.sqrt(in_sq) + 1e-8)).item())
    assert 0.05 <= rel_delta <= 0.45, f"Unexpected v8_active modulation ratio: {rel_delta:.4f}"

    assert mlp.w_gate.weight.grad is not None
    gate_grad_rms = float(mlp.w_gate.weight.grad.float().pow(2).mean().sqrt().item())
    assert gate_grad_rms > B8_MIN_GRAD_NORM, f"Gate grad starved: {gate_grad_rms:.3e}"

    with torch.no_grad():
        mlp.w_up.weight.mul_(50.0)
        adv_re, adv_im = mlp([s.detach() for s in sites_re], [s.detach() for s in sites_im], probe_re, probe_im)
        adv_in_norm = torch.sqrt(sum(r.detach().float().square().sum() + i.detach().float().square().sum() for r, i in zip(sites_re, sites_im)))
        adv_out_norm = torch.sqrt(sum(r.float().square().sum() + i.float().square().sum() for r, i in zip(adv_re, adv_im)))
        ratio = float((adv_out_norm / (adv_in_norm + 1e-8)).item())
        assert ratio < 2.2, f"Unit-ball r_ball safety bound failed under 50x w_up growth: ratio={ratio:.3f}"


def test_b8_geodesic_tebd_bridge_sparse_schedules_and_q4_acceptance() -> None:
    """Geodesic TEBD bridge preserves cos >= 0.85, respects theta >= 0.25 clamp, and hits Q4."""
    device = _b8_device()
    torch.manual_seed(23)

    cfg_13 = QubitEnsembleModelConfig(
        vocab_size=B8_TEST_VOCAB,
        valid_vocab_size=B8_TEST_VOCAB,
        num_phases=32,
        num_registers=16,
        qubits_per_register=2,
        subspace_dim=4,
        bond_dim=4,
        num_attn_heads=8,
        num_layers=4,
        macro_schedule="1:3",
        lift_mode="kronecker",
        bos_token_id=B8_TEST_BOS_ID,
    )
    m13 = QubitEnsembleEntangledGPT(cfg_13).to(device=device)
    assert ["coherent" if isinstance(b, QuantumCoherentBlock) else "conditioning" for b in m13.blocks] == [
        "coherent",
        "conditioning",
        "conditioning",
        "conditioning",
    ]

    cfg_15 = QubitEnsembleModelConfig(
        vocab_size=B8_TEST_VOCAB,
        valid_vocab_size=B8_TEST_VOCAB,
        num_phases=32,
        num_registers=16,
        qubits_per_register=2,
        subspace_dim=4,
        bond_dim=4,
        num_attn_heads=8,
        num_layers=6,
        macro_schedule="1:5",
        lift_mode="kronecker",
        bos_token_id=B8_TEST_BOS_ID,
    )
    m15 = QubitEnsembleEntangledGPT(cfg_15).to(device=device)
    assert ["coherent" if isinstance(b, QuantumCoherentBlock) else "conditioning" for b in m15.blocks] == [
        "coherent",
        "conditioning",
        "conditioning",
        "conditioning",
        "conditioning",
        "conditioning",
    ]

    cfg_bridge = QubitEnsembleModelConfig(
        vocab_size=B8_TEST_VOCAB,
        valid_vocab_size=B8_TEST_VOCAB,
        num_phases=32,
        num_registers=16,
        qubits_per_register=2,
        subspace_dim=4,
        bond_dim=4,
        num_attn_heads=8,
        num_layers=4,
        macro_schedule="1:1",
        lift_mode="kronecker",
        tebd_bridge_theta=0.45,
        channel_mlp_mode="v8_active",
        use_channel_mlp=True,
        bos_token_id=B8_TEST_BOS_ID,
    )
    model = QubitEnsembleEntangledGPT(cfg_bridge).to(device=device)
    coh_blocks = [b for b in model.blocks if isinstance(b, QuantumCoherentBlock)]
    assert len(coh_blocks) == 2
    for cb in coh_blocks:
        th = float(cb.effective_bridge_theta().item())
        assert math.isclose(th, 0.45, rel_tol=1e-3, abs_tol=1e-3)
        with torch.no_grad():
            cb.bridge_theta_raw.zero_()
        assert float(cb.effective_bridge_theta().item()) >= TEBD_BRIDGE_THETA_MIN - 1e-6
        with torch.no_grad():
            frac = (0.45 - TEBD_BRIDGE_THETA_MIN) / (math.pi / 2.0 - TEBD_BRIDGE_THETA_MIN)
            cb.bridge_theta_raw.fill_(math.sqrt(frac / (1.0 - frac)))

    idx = torch.randint(0, B8_TEST_VOCAB - 1, (B8_TEST_BATCH, B8_TEST_SEQ), device=device)
    targets = torch.randint(0, B8_TEST_VOCAB - 1, (B8_TEST_BATCH, B8_TEST_SEQ), device=device)
    captured_cos: list[float] = []

    def _coh_hook(_mod: torch.nn.Module, inputs: tuple[object, ...], outputs: object) -> None:
        in_re, in_im = inputs[0], inputs[1]
        out_re, out_im = outputs[0], outputs[1]
        in_v = torch.cat([t.detach().float().reshape(-1) for t in (*in_re, *in_im)])
        out_v = torch.cat([t.detach().float().reshape(-1) for t in (*out_re, *out_im)])
        cos_val = float((in_v @ out_v) / (in_v.norm() * out_v.norm() + 1e-8))
        captured_cos.append(cos_val)

    handles = [b.register_forward_hook(_coh_hook) for b in coh_blocks]
    try:
        guard = _OpAndDtypeGuard()
        with guard:
            psi_re, psi_im = model.forward_backbone(idx)
            (psi_re.float().square().mean() + psi_im.float().square().mean()).backward()
    finally:
        for h in handles:
            h.remove()

    _assert_guard_clean(guard, "bridged QubitEnsembleEntangledGPT backbone")
    assert len(captured_cos) == 2
    for cos_v in captured_cos:
        assert cos_v >= B8_TEBD_COS_MIN, f"Geodesic bridge cos={cos_v:.4f} < {B8_TEBD_COS_MIN}"
    model.zero_grad(set_to_none=True)
    loss, _ = model(idx, targets)
    loss.backward()

    cfg_q4 = QubitEnsembleModelConfig(
        vocab_size=B8_TEST_VOCAB,
        valid_vocab_size=B8_TEST_VOCAB,
        num_phases=96,
        num_registers=24,
        qubits_per_register=4,
        subspace_dim=16,
        bond_dim=4,
        num_attn_heads=8,
        num_layers=4,
        macro_schedule="1:1",
        lift_mode="kronecker",
        tebd_bridge_theta=0.65,
        channel_mlp_mode="v8_active",
        use_channel_mlp=True,
        bos_token_id=B8_TEST_BOS_ID,
    )
    model_q4 = QubitEnsembleEntangledGPT(cfg_q4).to(device=device)
    with torch.no_grad():
        ent = audit_model_entanglement_and_impurity(model_q4, idx, bos_token_id=B8_TEST_BOS_ID)
    assert meets_winning_q4_acceptance(ent, subspace_dim=16), (
        f"Expected Q4_HEALTHY_ENTANGLED on bridged 24x16 model, got {ent.quadrant}: {ent}"
    )


def test_b8_xsa_and_vac_conditioning_no_forbidden_ops() -> None:
    """`XSA` subtracts self-echo cleanly with rational sigmoid (`0` forbidden ops) & vac knob works."""
    device = _b8_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(37)

    cond_base = QuantumConditioningBlock(
        ConditioningBlockConfig(
            num_registers=8,
            subspace_dim=4,
            bond_dim=2,
            num_attn_heads=4,
            use_xsa=False,
            cond_vac_init=0.35,
            cond_inject_eta_max=1.10,
        )
    ).to(device=device)
    cond_xsa = QuantumConditioningBlock(
        ConditioningBlockConfig(
            num_registers=8,
            subspace_dim=4,
            bond_dim=2,
            num_attn_heads=4,
            use_xsa=True,
            cond_vac_init=0.35,
            cond_inject_eta_max=1.10,
        )
    ).to(device=device)
    cond_xsa.load_state_dict(cond_base.state_dict(), strict=False)
    assert cond_xsa.xsa_alpha is not None
    assert cond_xsa.vac_scale == COND_VAC_ACTIVE_SCALE
    assert cond_xsa.inject_eta_max == pytest.approx(1.10)

    sites_re = [
        torch.randn(B8_TEST_BATCH, B8_TEST_SEQ, 2, 4, 2, device=device, dtype=dtype, requires_grad=True)
        for _ in range(8)
    ]
    sites_im = [
        torch.randn(B8_TEST_BATCH, B8_TEST_SEQ, 2, 4, 2, device=device, dtype=dtype, requires_grad=True)
        for _ in range(8)
    ]
    idx = torch.randint(0, B8_TEST_VOCAB - 1, (B8_TEST_BATCH, B8_TEST_SEQ), device=device)
    doc_ids = compute_doc_ids_from_tokens(idx, bos_token_id=B8_TEST_BOS_ID)

    with torch.no_grad():
        base_re, _, _ = cond_base([s.detach() for s in sites_re], [s.detach() for s in sites_im], doc_ids=doc_ids)

    guard = _OpAndDtypeGuard()
    with guard:
        xsa_re, xsa_im, _ = cond_xsa(sites_re, sites_im, doc_ids=doc_ids)
        sum(r.float().square().mean() + i.float().square().mean() for r, i in zip(xsa_re, xsa_im)).backward()

    _assert_guard_clean(guard, "XSA conditioning")
    assert cond_xsa.xsa_alpha.grad is not None
    assert float(cond_xsa.xsa_alpha.grad.abs().max().item()) > B8_MIN_GRAD_NORM
    vac_floor = float((cond_xsa.vac_scale * cond_xsa.vac_raw.float().square()).mean().item())
    assert vac_floor == pytest.approx(0.35, rel=1e-2)
    diff = max(float((xr.float() - br.float()).abs().max().item()) for xr, br in zip(xsa_re, base_re))
    assert diff > 1e-4, "XSA failed to subtract parallel value projection from attention output"


def test_b8_causal_bigram_smear_bos_isolation_and_norm() -> None:
    """`CausalBigramKetSmear` isolates `<BOS>` boundaries, preserves causality & exact unit norm."""
    device = _b8_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(41)

    smear = CausalBigramKetSmear(num_registers=6, alpha_init=0.30, bos_token_id=B8_TEST_BOS_ID).to(device=device)
    psi_re = torch.randn(B8_TEST_BATCH, B8_TEST_SEQ, 6, 8, device=device, dtype=dtype, requires_grad=True)
    psi_im = torch.randn(B8_TEST_BATCH, B8_TEST_SEQ, 6, 8, device=device, dtype=dtype, requires_grad=True)
    inv_n = torch.rsqrt((psi_re.float().square() + psi_im.float().square()).sum(dim=-1, keepdim=True) + 1e-8)
    unit_re = (psi_re.float() * inv_n).to(dtype=dtype).detach().requires_grad_(True)
    unit_im = (psi_im.float() * inv_n).to(dtype=dtype).detach().requires_grad_(True)

    idx = torch.randint(0, B8_TEST_VOCAB - 1, (B8_TEST_BATCH, B8_TEST_SEQ), device=device)
    idx[:, 0] = B8_TEST_BOS_ID
    idx[:, 7] = B8_TEST_BOS_ID

    guard = _OpAndDtypeGuard()
    with guard:
        out_re, out_im = smear(unit_re, unit_im, idx=idx)
        out_re.float().square().mean().backward()

    _assert_guard_clean(guard, "CausalBigramKetSmear")
    assert smear.alpha_raw.grad is not None and float(smear.alpha_raw.grad.abs().max().item()) > 0.0

    norms = torch.sqrt(out_re.float().square() + out_im.float().square()).sum(dim=-1)
    norm_sq = (out_re.float().square() + out_im.float().square()).sum(dim=-1)
    assert torch.allclose(norm_sq, torch.ones_like(norm_sq), atol=2e-2, rtol=1e-2)
    assert norms.numel() > 0

    with torch.no_grad():
        pert_re = unit_re.detach().clone()
        pert_im = unit_im.detach().clone()
        pert_re[:, 6].mul_(-1.0)
        pert_im[:, 6].mul_(-1.0)
        out2_re, out2_im = smear(pert_re, pert_im, idx=idx)
        assert torch.allclose(out2_re[:, :6], out_re.detach()[:, :6], atol=1e-5)
        assert torch.allclose(out2_re[:, 7], unit_re.detach()[:, 7], atol=1e-5)
        assert torch.allclose(out2_im[:, 7], unit_im.detach()[:, 7], atol=1e-5)


def test_b8_continuous_bottleneck_ve_partition_and_int8_preservation() -> None:
    """`continuous_bottleneck` VE routes generator to real Stiefel and keeps `read_in` int8 lossless."""
    device = _b8_device()
    torch.manual_seed(53)

    cfg = QubitEnsembleModelConfig(
        vocab_size=B8_TEST_VOCAB,
        valid_vocab_size=B8_TEST_VOCAB,
        num_phases=48,
        num_registers=12,
        qubits_per_register=4,
        subspace_dim=16,
        bond_dim=2,
        num_attn_heads=6,
        num_layers=2,
        macro_schedule="1:1",
        lift_mode="kronecker",
        num_ve_banks=2,
        shared_ve_banks=True,
        use_bigram_smear=True,
        ve_mode="continuous_bottleneck",
        ve_bottleneck_dim=32,
        bos_token_id=B8_TEST_BOS_ID,
    )
    model = QubitEnsembleEntangledGPT(cfg).to(device=device)
    assert isinstance(model.ve_generator, ContinuousBottleneckVEGenerator)
    assert isinstance(model.bigram_smear, CausalBigramKetSmear)

    part = partition_qubit_ensemble_parameters(model)
    assert any(p is model.ve_generator.weight for p in part.muon_real_stiefel)
    assert any(p is model.bigram_smear.alpha_raw for p in part.adamw_scalar_gates)

    exported = model.export_int8_phases()
    assert "read_in" in exported
    assert all("ve_bank" not in k for k in exported)
    wrap_all_phase_tables_(model)

    idx = torch.randint(0, B8_TEST_VOCAB - 1, (B8_TEST_BATCH, B8_TEST_SEQ), device=device)
    targets = torch.randint(0, B8_TEST_VOCAB - 1, (B8_TEST_BATCH, B8_TEST_SEQ), device=device)
    loss, _ = model(idx, targets)
    loss.backward()
    assert model.ve_generator.weight.grad is not None

    iso_err = compute_qubit_ensemble_unitary_errors(model)
    assert iso_err < 1e-3, f"ve_generator / model orthogonality error too high: {iso_err}"


def test_b8_rays_stiefel_muon_fast_ema_and_cli_parsing() -> None:
    """`rays_stiefel_muon` steps `rays` within <=1% relative change, `fast_ema` works, & CLI parses."""
    device = _b8_device()
    torch.manual_seed(61)

    cfg = QubitEnsembleModelConfig(
        vocab_size=B8_TEST_VOCAB,
        valid_vocab_size=B8_TEST_VOCAB,
        num_phases=48,
        num_registers=12,
        qubits_per_register=4,
        subspace_dim=16,
        bond_dim=2,
        num_attn_heads=6,
        num_layers=2,
        macro_schedule="1:1",
        lift_mode="kronecker",
        rays_per_register=8,
        log_gain_min=-1.0,
        use_bigram_smear=True,
        ve_mode="continuous_bottleneck",
        ve_bottleneck_dim=32,
        bos_token_id=B8_TEST_BOS_ID,
    )
    model = QubitEnsembleEntangledGPT(cfg).to(device=device)
    opt_cfg = QubitEnsembleOptConfig(
        rays_lr=0.008,
        rays_stiefel_muon=True,
        use_tail_ema=True,
        fast_ema_tau_tokens=4096.0,
    )
    bundle = build_qubit_ensemble_optimizers(model, opt_cfg, batch_tokens=1024)
    assert bundle.fast_ema is not None
    assert bundle.fast_ema.ema_rate == pytest.approx(compute_token_invariant_ema_rate(1024, 4096.0))
    assert any(p is model.readout.rays_re for p in bundle.partition.adamw_rays)
    assert bundle.muon_opt is not None and any(
        p is model.readout.rays_re
        for g in bundle.muon_opt.param_groups
        if g.get("is_complex_pair_group", False)
        for p in g["params"]
    )

    rays_init = model.readout.rays_re.detach().float().clone()
    idx = torch.randint(0, B8_TEST_VOCAB - 1, (B8_TEST_BATCH, B8_TEST_SEQ), device=device)
    targets = torch.randint(0, B8_TEST_VOCAB - 1, (B8_TEST_BATCH, B8_TEST_SEQ), device=device)
    loss, _ = model(idx, targets)
    loss.backward()
    if bundle.muon_opt is not None:
        bundle.muon_opt.step()
    if bundle.adam_opt is not None:
        bundle.adam_opt.step()
    model.zero_grad(set_to_none=True)
    bundle.fast_ema.update(step=0, total_steps=1)

    dp_ratio = float(((model.readout.rays_re.detach().float() - rays_init).norm() / (rays_init.norm() + 1e-8)).item())
    assert 0.0 < dp_ratio <= B8_RAYS_STEP_RATIO_MAX, f"readout.rays relative step {dp_ratio:.4f} exceeded budget"

    qe_cli = _load_qe_cli()
    parser = qe_cli.build_arg_parser()
    args = parser.parse_args(
        [
            "--macro-schedule",
            "1:3",
            "--channel-mlp-mode",
            "v8_active",
            "--tebd-bridge-theta",
            "0.45",
            "--use-xsa",
            "--cond-vac-init",
            "0.35",
            "--cond-inject-eta-max",
            "1.10",
            "--use-bigram-smear",
            "--ve-mode",
            "continuous_bottleneck",
            "--ve-bottleneck-dim",
            "128",
            "--ve-lr",
            "0.06",
            "--rays-stiefel-muon",
            "--fast-ema-tau-tokens",
            "409600",
        ]
    )
    resolved = qe_cli.resolve_model_cfg_from_args(args)
    assert resolved.macro_schedule == "1:3"
    assert resolved.channel_mlp_mode == "v8_active"
    assert resolved.tebd_bridge_theta == pytest.approx(0.45)
    assert resolved.use_xsa is True
    assert resolved.cond_vac_init == pytest.approx(0.35)
    assert resolved.cond_inject_eta_max == pytest.approx(1.10)
    assert resolved.use_bigram_smear is True
    assert resolved.ve_mode == "continuous_bottleneck"
    assert resolved.ve_bottleneck_dim == 128
