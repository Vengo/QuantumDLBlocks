"""Unit tests for Wave 91 `H3 V6` purity-bound levers (`--psi0-hw-max-theta` & `--channel-mlp-schur-max`).

Verifies:
1. `Psi0HighwayGate(max_theta=...)` strict algebraic bound `(-max_theta, +max_theta)`, odd symmetry,
   default `0.25` legacy parity, `ValueError` on `max_theta <= 0`, Frobenius norm preservation, and
   `0` forbidden ops / `0` `complex64`.
2. `RationalGatedChannelMLP(schur_max=...)` smooth rational cap `smax * sc * rsqrt(smax^2 + sc^2)`,
   exact `None` legacy parity, `ValueError` on `schur_max <= 0`, Frobenius norm preservation, and
   gradient flow to `schur_scale`.
3. End-to-end `QubitEnsembleModelConfig`, `QubitEnsembleEntangledGPT`, and `scripts/run_qubit_ensemble_ablation.py`
   CLI wiring for both `Arm 1` (`cayley_unitary`, `hw_max=0.15`) and `Arm 2` (`v8_active`, `schur_max=0.25`,
   `hw_max=0.12`), plus all-layer `< 0.95` purity trace.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qdlblocks.benchmarks.entanglement_impurity_auditor import (  # noqa: E402
    audit_model_entanglement_and_impurity,
    compute_marginal_purity_and_entropy,
    meets_winning_q4_acceptance,
)
from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    _open_token_source,
)
from qdlblocks.layers.qubit_channel_and_copy import RationalGatedChannelMLP  # noqa: E402
from qdlblocks.layers.qubit_conditioning_block import (  # noqa: E402
    ConditioningBlockConfig,
    QuantumConditioningBlock,
    _orthogonalize_bond_probes,
    compute_doc_ids_from_tokens,
    inject_purified_to_mps_sites,
    run_purity_bounded_post_block_steps,
)
from qdlblocks.layers.qubit_h3_upgrades import (  # noqa: E402
    DEFAULT_COND_INJECT_PURITY_CEIL,
    DEFAULT_MPS_RDM_PURITY_CEIL,
    blend_purity_bounded_mps_sites,
    blend_purity_bounded_site_group,
    compute_mps_rdm_purities_fast,
    compute_mps_site_gram_purity,
    compute_purity_headroom_gate,
)
from qdlblocks.layers.qubit_tebd_brickwork import to_single_site_purifications  # noqa: E402
from qdlblocks.layers.qubit_unconstrained_ops import (  # noqa: E402
    DEFAULT_PSI0_HIGHWAY_THETA,
    PSI0_HW_MAX_THETA,
    Psi0HighwayGate,
    from_multi_fiber_registers,
)
from qdlblocks.models.qubit_ensemble_entangled_gpt import (  # noqa: E402
    DEFAULT_COND_TAIL_SCALE,
    DEFAULT_COND_TAIL_START_OFFSET,
    QubitEnsembleEntangledGPT,
    QubitEnsembleModelConfig,
    _init_site_probe_pair,
    _resolve_cond_tail_schedules,
)
from scripts.run_qubit_ensemble_ablation import build_arg_parser, resolve_model_cfg_from_args  # noqa: E402
from tests.test_plan112_qubit_batch7 import FORBIDDEN_CHANNEL_OPS, FORBIDDEN_READOUT_GATE_OPS, _OpAndDtypeGuard  # noqa: E402
from tests.test_plan112_qubit_h3 import _trace_all_layer_purities  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
V6_TEST_BATCH: int = 2
V6_TEST_SEQ: int = 16
V6_TEST_REGS: int = 8
V6_TEST_SUBSPACE: int = 16
V6_TEST_VOCAB: int = 128
V6_TEST_VALID_VOCAB: int = 120
V6_TEST_BOS_ID: int = 119
V6_ARM1_HW_MAX: float = 0.15
V6_ARM2_HW_MAX: float = 0.12
V6_ARM2_SCHUR_MAX: float = 0.25
V6_TAIL_HW_SCALE: float = 0.33
V6_TAIL_ETA_SCALE: float = 0.80
V6_TAIL_ETA_BASE: float = 0.65
V7_PURITY_CEIL_074: float = DEFAULT_COND_INJECT_PURITY_CEIL
V7_INJECT_RDM_CEIL_050: float = 0.50
V7_ALL10_PURITY_LIMIT: float = 0.95
V8_RDM_PURITY_CEIL: float = DEFAULT_MPS_RDM_PURITY_CEIL
V8_CF_MAX_PURITY_LIMIT: float = 0.93
V8_SCAN_MAX_MS: float = 5.0
V8_RDM_PARITY_ATOL: float = 1.0e-4
V7_V6_CKPT_REL_PATH: Path = Path(".cache/checkpoints/wave91/w91_h3_v6_10l_1_4_opt_final.pt")
V6_INT8_MEAN_NLL_TOL: float = 1.0e-6
V6_ADVERSARIAL_RAW_VALS: tuple[float, ...] = (0.5, 2.0, 10.0, 100.0)
V6_FORBIDDEN_OPS: frozenset[str] = FORBIDDEN_CHANNEL_OPS | FORBIDDEN_READOUT_GATE_OPS


def _v6_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_v6_psi0_highway_configurable_max_theta_bounds_and_parity() -> None:
    """Verify `Psi0HighwayGate(max_theta=...)` bounds, default legacy parity, validation, & zero forbidden ops."""
    device = _v6_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(601)

    with pytest.raises(ValueError, match="max_theta"):
        Psi0HighwayGate(num_layers=2, num_registers=4, max_theta=0.0)
    with pytest.raises(ValueError, match="max_theta"):
        Psi0HighwayGate(num_layers=2, num_registers=4, max_theta=-0.1)

    hw_default = Psi0HighwayGate(num_layers=4, num_registers=V6_TEST_REGS).to(device)
    hw_explicit = Psi0HighwayGate(num_layers=4, num_registers=V6_TEST_REGS, max_theta=PSI0_HW_MAX_THETA).to(device)
    assert hw_default.max_theta == pytest.approx(PSI0_HW_MAX_THETA)
    assert torch.allclose(hw_default.effective_theta(), hw_explicit.effective_theta(), atol=1.0e-7)

    hw_arm1 = Psi0HighwayGate(num_layers=4, num_registers=V6_TEST_REGS, max_theta=V6_ARM1_HW_MAX).to(device)
    with torch.no_grad():
        for raw_val in V6_ADVERSARIAL_RAW_VALS:
            hw_arm1.theta_x0.fill_(raw_val)
            eff = hw_arm1.effective_theta()
            assert torch.all(eff.abs() < V6_ARM1_HW_MAX)
            hw_arm1.theta_x0.fill_(-raw_val)
            assert torch.allclose(hw_arm1.effective_theta(), -eff, atol=1.0e-6)
        hw_arm1.theta_x0.fill_(DEFAULT_PSI0_HIGHWAY_THETA)

    x_r = F.normalize(torch.randn(V6_TEST_BATCH, V6_TEST_SEQ, V6_TEST_REGS, 4, device=device), dim=-1).to(dtype)
    x_i = torch.zeros_like(x_r)
    mps = from_multi_fiber_registers(x_r, x_i, bond_dim=2)
    sites_re = [s.detach().clone().requires_grad_(True) for s in mps.sites_re]
    sites_im = [s.detach().clone().requires_grad_(True) for s in mps.sites_im]
    p_r = F.normalize(torch.randn(V6_TEST_BATCH, V6_TEST_SEQ, V6_TEST_REGS, 4, device=device), dim=-1).to(dtype)
    p_i = torch.zeros_like(p_r)

    guard = _OpAndDtypeGuard()
    with guard:
        out_re, out_im = hw_arm1(1, sites_re, sites_im, p_r, p_i)
        sum(r.float().square().mean() + i.float().square().mean() for r, i in zip(out_re, out_im)).backward()
    assert not guard.complex_ops
    assert not (set(guard.op_names) & V6_FORBIDDEN_OPS)
    assert hw_arm1.theta_x0.grad is not None and torch.isfinite(hw_arm1.theta_x0.grad).all()
    for sr, si, or_, oi_ in zip(sites_re, sites_im, out_re, out_im):
        norm_in = torch.sqrt(sr.float().square().sum(dim=(-3, -2, -1)) + si.float().square().sum(dim=(-3, -2, -1)))
        norm_out = torch.sqrt(or_.float().square().sum(dim=(-3, -2, -1)) + oi_.float().square().sum(dim=(-3, -2, -1)))
        assert torch.allclose(norm_in, norm_out, atol=2.0e-2 if dtype == torch.bfloat16 else 1.0e-5)


def test_v6_channel_mlp_schur_max_cap_and_legacy_none_parity() -> None:
    """Verify `RationalGatedChannelMLP(schur_max=...)` smooth rational cap, `None` parity, & norm preservation."""
    device = _v6_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(602)

    with pytest.raises(ValueError, match="schur_max"):
        RationalGatedChannelMLP(complex_dim=32, mode="v8_active", schur_max=0.0)
    with pytest.raises(ValueError, match="schur_max"):
        RationalGatedChannelMLP(complex_dim=32, mode="v8_active", schur_max=-0.25)

    mlp_none = RationalGatedChannelMLP(complex_dim=32, mode="v8_active", add_scale=0.20, schur_max=None).to(device)
    assert mlp_none.schur_max is None
    assert mlp_none.effective_schur_scale() is mlp_none.schur_scale

    mlp_cap = RationalGatedChannelMLP(
        complex_dim=32, mode="v8_active", add_scale=0.20, schur_max=V6_ARM2_SCHUR_MAX
    ).to(device)
    with torch.no_grad():
        for raw_val in V6_ADVERSARIAL_RAW_VALS:
            mlp_cap.schur_scale.fill_(raw_val)
            eff = mlp_cap.effective_schur_scale()
            expected = V6_ARM2_SCHUR_MAX * raw_val / (V6_ARM2_SCHUR_MAX**2 + raw_val**2) ** 0.5
            assert eff.item() == pytest.approx(expected, rel=1.0e-5, abs=1.0e-6)
            assert abs(eff.item()) < V6_ARM2_SCHUR_MAX
            mlp_cap.schur_scale.fill_(-raw_val)
            assert mlp_cap.effective_schur_scale().item() == pytest.approx(-expected, rel=1.0e-5, abs=1.0e-6)
        mlp_cap.schur_scale.fill_(1.0)

    x_r = F.normalize(torch.randn(V6_TEST_BATCH, V6_TEST_SEQ, 8, 4, device=device), dim=-1).to(dtype)
    x_i = torch.zeros_like(x_r)
    mps = from_multi_fiber_registers(x_r, x_i, bond_dim=2)
    sites_re = [s.detach().clone().requires_grad_(True) for s in mps.sites_re]
    sites_im = [s.detach().clone().requires_grad_(True) for s in mps.sites_im]

    probe_re, probe_im = _init_site_probe_pair(V6_TEST_REGS, 4)
    probe_re = probe_re.to(device)
    probe_im = probe_im.to(device)

    guard = _OpAndDtypeGuard()
    with guard:
        out_re, out_im = mlp_cap(sites_re, sites_im, probe_re, probe_im)
        sum(r.float().square().mean() + i.float().square().mean() for r, i in zip(out_re, out_im)).backward()
    assert not guard.complex_ops
    assert not (set(guard.op_names) & V6_FORBIDDEN_OPS)
    assert mlp_cap.schur_scale.grad is not None and torch.isfinite(mlp_cap.schur_scale.grad).all()
    for sr, si, or_, oi_ in zip(sites_re, sites_im, out_re, out_im):
        norm_in = torch.sqrt(sr.float().square().sum(dim=(-3, -2, -1)) + si.float().square().sum(dim=(-3, -2, -1)))
        norm_out = torch.sqrt(or_.float().square().sum(dim=(-3, -2, -1)) + oi_.float().square().sum(dim=(-3, -2, -1)))
        assert torch.allclose(norm_in, norm_out, atol=2.0e-2 if dtype == torch.bfloat16 else 1.0e-5)


def test_v6_cli_wiring_and_model_purity_trace() -> None:
    """Verify `--psi0-hw-max-theta` and `--channel-mlp-schur-max` CLI parsing, model wiring, & `<0.95` purity."""
    parser = build_arg_parser()
    default_cfg = resolve_model_cfg_from_args(parser.parse_args([]))
    assert default_cfg.psi0_hw_max_theta == pytest.approx(PSI0_HW_MAX_THETA)
    assert default_cfg.channel_mlp_schur_max is None

    with pytest.raises(ValueError, match="psi0_hw_max_theta"):
        QubitEnsembleModelConfig(psi0_hw_max_theta=0.0)
    with pytest.raises(ValueError, match="channel_mlp_schur_max"):
        QubitEnsembleModelConfig(channel_mlp_schur_max=-0.5)

    arm1_args = parser.parse_args(
        [
            "--use-psi0-highway",
            "--psi0-hw-max-theta",
            str(V6_ARM1_HW_MAX),
            "--use-channel-mlp",
            "--channel-mlp-mode",
            "cayley_unitary",
            "--channel-mlp-add-scale",
            "0.25",
            "--channel-mlp-placement",
            "conditioning_only",
        ]
    )
    arm1_cfg = resolve_model_cfg_from_args(arm1_args)
    assert arm1_cfg.psi0_hw_max_theta == pytest.approx(V6_ARM1_HW_MAX)
    assert arm1_cfg.channel_mlp_schur_max is None

    arm2_args = parser.parse_args(
        [
            "--use-psi0-highway",
            "--psi0-hw-max-theta",
            str(V6_ARM2_HW_MAX),
            "--use-channel-mlp",
            "--channel-mlp-mode",
            "v8_active",
            "--channel-mlp-schur-max",
            str(V6_ARM2_SCHUR_MAX),
            "--channel-mlp-add-scale",
            "0.20",
            "--channel-mlp-placement",
            "conditioning_only",
        ]
    )
    arm2_cfg = resolve_model_cfg_from_args(arm2_args)
    assert arm2_cfg.psi0_hw_max_theta == pytest.approx(V6_ARM2_HW_MAX)
    assert arm2_cfg.channel_mlp_schur_max == pytest.approx(V6_ARM2_SCHUR_MAX)

    device = _v6_device()
    torch.manual_seed(603)
    small_arm2 = QubitEnsembleModelConfig(
        vocab_size=V6_TEST_VOCAB,
        valid_vocab_size=V6_TEST_VALID_VOCAB,
        bos_token_id=V6_TEST_BOS_ID,
        num_phases=32,
        num_registers=V6_TEST_REGS,
        qubits_per_register=4,
        subspace_dim=V6_TEST_SUBSPACE,
        bond_dim=2,
        num_attn_heads=4,
        num_layers=6,
        macro_schedule="1:2",
        lift_mode="kronecker",
        readout_mode="coupled_proto",
        readout_norm_mode="free_004",
        pairing_mode="born_butterfly",
        window_size=8,
        num_ve_banks=2,
        max_seq_len=32,
        eval_vocab_chunk_size=64,
        train_chunk_size=16,
        num_prototypes=64,
        use_channel_mlp=True,
        mlp_expansion=1.5,
        channel_mlp_mode="v8_active",
        channel_mlp_placement="conditioning_only",
        channel_mlp_add_scale=0.20,
        channel_mlp_schur_max=V6_ARM2_SCHUR_MAX,
        use_psi0_highway=True,
        psi0_hw_max_theta=V6_ARM2_HW_MAX,
        cond_inject_eta_max=0.35,
        cond_schur_mode="light",
        shared_ve_banks=True,
    )
    model = QubitEnsembleEntangledGPT(small_arm2).to(device)
    assert model.psi0_highway is not None and model.psi0_highway.max_theta == pytest.approx(V6_ARM2_HW_MAX)
    assert len(model.channel_mlps) == 4
    assert all(m.schur_max == pytest.approx(V6_ARM2_SCHUR_MAX) for m in model.channel_mlps)

    idx = torch.randint(0, V6_TEST_VALID_VOCAB - 1, (V6_TEST_BATCH, V6_TEST_SEQ), device=device)
    idx[:, 5] = V6_TEST_BOS_ID
    tgt = torch.roll(idx, shifts=-1, dims=1)
    model.train()
    loss, _ = model.forward_loss(idx, tgt)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.psi0_highway.theta_x0.grad is not None and torch.isfinite(model.psi0_highway.theta_x0.grad).all()

    model.eval()
    with torch.no_grad():
        purities = _trace_all_layer_purities(model, idx)
    assert len(purities) == 6
    assert all(p < 0.95 for p in purities), f"Expected all-layer purity < 0.95, got {purities}"


def test_v6_cond_bond_ortho_math_norms_and_backward() -> None:
    """Verify Gram-Schmidt `(C_0, C_1)` orthogonality, `||C_1||=||C_0||`, `chi=1` safety, & zero forbidden ops."""
    device = _v6_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(604)

    # 1. Exact orthogonality & norm matching on (B, T, M, chi_l, 1, chi_r)
    c0_re = torch.randn(2, 4, 3, 2, 1, 2, dtype=torch.float32, device=device)
    c0_im = torch.randn(2, 4, 3, 2, 1, 2, dtype=torch.float32, device=device)
    c1_re = 0.6 * c0_re + 0.3 * torch.randn_like(c0_re)
    c1_im = 0.6 * c0_im + 0.3 * torch.randn_like(c0_im)
    c1o_re, c1o_im = _orthogonalize_bond_probes(c0_re, c0_im, c1_re, c1_im, eps=1.0e-7)
    dot_re = (c0_re * c1o_re + c0_im * c1o_im).sum(dim=(-3, -2, -1))
    dot_im = (c0_re * c1o_im - c0_im * c1o_re).sum(dim=(-3, -2, -1))
    assert float(dot_re.abs().max().item()) < 1.0e-5
    assert float(dot_im.abs().max().item()) < 1.0e-5
    n0 = torch.sqrt((c0_re.square() + c0_im.square()).sum(dim=(-3, -2, -1)))
    n1 = torch.sqrt((c1o_re.square() + c1o_im.square()).sum(dim=(-3, -2, -1)))
    assert torch.allclose(n0, n1, rtol=1.0e-5, atol=1.0e-5)

    # Collinear C_1 == C_0 remains finite
    col_re, col_im = _orthogonalize_bond_probes(c0_re, c0_im, c0_re.clone(), c0_im.clone(), eps=1.0e-7)
    assert torch.isfinite(col_re).all() and torch.isfinite(col_im).all()

    # 2. inject_purified_to_mps_sites parity (default vs False), Frobenius norm, & OpAndDtypeGuard
    m_num, d_sub = 4, 8
    sites_re = [
        torch.randn(V6_TEST_BATCH, V6_TEST_SEQ, 1 if m == 0 else 2, d_sub, 1 if m == m_num - 1 else 2, device=device, dtype=dtype)
        for m in range(m_num)
    ]
    sites_im = [torch.randn_like(s) for s in sites_re]
    pur_raw = torch.randn(V6_TEST_BATCH, V6_TEST_SEQ, m_num, d_sub, 2, device=device, dtype=torch.float32)
    pur_re = F.normalize(pur_raw, dim=-2).to(dtype).detach().clone().requires_grad_(True)
    pur_im = torch.zeros_like(pur_re, requires_grad=True)
    bp_re = torch.randn(2, m_num, d_sub, device=device, dtype=torch.float32)
    bp_re[1] = bp_re[0] * 0.95 + 0.05 * torch.randn_like(bp_re[0])  # highly correlated probes
    bp_re = bp_re.detach().clone().requires_grad_(True)
    bp_im = (0.1 * torch.randn(2, m_num, d_sub, device=device, dtype=torch.float32)).detach().clone().requires_grad_(True)
    eta_raw = torch.full((m_num,), 0.91, device=device, dtype=torch.float32, requires_grad=True)

    sr_in = [s.detach().clone().requires_grad_(True) for s in sites_re]
    si_in = [s.detach().clone().requires_grad_(True) for s in sites_im]
    out_def_r, out_def_i = inject_purified_to_mps_sites((sr_in, si_in), (pur_re, pur_im), (bp_re, bp_im), eta_raw)
    out_f_r, out_f_i = inject_purified_to_mps_sites(
        (sr_in, si_in), (pur_re, pur_im), (bp_re, bp_im), eta_raw, bond_ortho=False
    )
    for dr, fr, di, fi in zip(out_def_r, out_f_r, out_def_i, out_f_i):
        assert torch.allclose(dr, fr, atol=1.0e-7)
        assert torch.allclose(di, fi, atol=1.0e-7)

    guard = _OpAndDtypeGuard()
    with guard:
        out_o_r, out_o_i = inject_purified_to_mps_sites(
            (sr_in, si_in), (pur_re, pur_im), (bp_re, bp_im), eta_raw, bond_ortho=True
        )
        sum(r.float().square().mean() + i.float().square().mean() for r, i in zip(out_o_r, out_o_i)).backward()
    assert not guard.complex_ops
    assert not (set(guard.op_names) & V6_FORBIDDEN_OPS)
    assert bp_re.grad is not None and torch.isfinite(bp_re.grad).all()
    assert pur_re.grad is not None and torch.isfinite(pur_re.grad).all()
    assert eta_raw.grad is not None and torch.isfinite(eta_raw.grad).all()
    for sr, si, or_, oi_ in zip(sites_re, sites_im, out_o_r, out_o_i):
        norm_in = torch.sqrt(sr.float().square().sum(dim=(-3, -2, -1)) + si.float().square().sum(dim=(-3, -2, -1)))
        norm_out = torch.sqrt(or_.float().square().sum(dim=(-3, -2, -1)) + oi_.float().square().sum(dim=(-3, -2, -1)))
        assert torch.allclose(norm_in, norm_out, atol=2.0e-2 if dtype == torch.bfloat16 else 1.0e-5)

    # 3. chi=1 (pure_conditioning) safety check: no zero-collapse / NaN
    chi1_r = [torch.randn(2, 4, 1, d_sub, 1, device=device, dtype=dtype) for _ in range(m_num)]
    chi1_i = [torch.randn_like(s) for s in chi1_r]
    c1_out_r, c1_out_i = inject_purified_to_mps_sites(
        (chi1_r, chi1_i),
        (pur_re[:2, :4].detach(), pur_im[:2, :4].detach()),
        (bp_re.detach(), bp_im.detach()),
        eta_raw.detach(),
        bond_ortho=True,
    )
    assert all(torch.isfinite(r).all() and torch.isfinite(i).all() for r, i in zip(c1_out_r, c1_out_i))


def test_v6_cond_bond_ortho_cli_and_model_wiring() -> None:
    """Verify `--cond-bond-ortho` CLI default/override, `QubitEnsembleModelConfig`, & conditioning block wiring."""
    parser = build_arg_parser()
    def_cfg = resolve_model_cfg_from_args(parser.parse_args([]))
    assert def_cfg.cond_bond_ortho is False

    on_cfg = resolve_model_cfg_from_args(parser.parse_args(["--cond-bond-ortho", "--cond-inject-eta-max", "0.45"]))
    assert on_cfg.cond_bond_ortho is True
    assert on_cfg.cond_inject_eta_max == pytest.approx(0.45)

    device = _v6_device()
    torch.manual_seed(605)
    small_cfg = QubitEnsembleModelConfig(
        vocab_size=V6_TEST_VOCAB,
        valid_vocab_size=V6_TEST_VALID_VOCAB,
        bos_token_id=V6_TEST_BOS_ID,
        num_phases=32,
        num_registers=V6_TEST_REGS,
        qubits_per_register=4,
        subspace_dim=V6_TEST_SUBSPACE,
        bond_dim=2,
        num_attn_heads=4,
        num_layers=5,
        macro_schedule="1:4",
        lift_mode="kronecker",
        readout_mode="coupled_proto",
        readout_norm_mode="free_004",
        pairing_mode="born_butterfly",
        window_size=8,
        num_ve_banks=2,
        max_seq_len=32,
        eval_vocab_chunk_size=64,
        train_chunk_size=16,
        num_prototypes=64,
        use_channel_mlp=True,
        mlp_expansion=2.0,
        channel_mlp_mode="cayley_unitary",
        channel_mlp_placement="conditioning_only",
        channel_mlp_add_scale=0.25,
        use_psi0_highway=True,
        psi0_hw_max_theta=0.08,
        cond_inject_eta_max=0.45,
        cond_bond_ortho=True,
        cond_schur_mode="light",
        shared_ve_banks=True,
    )
    model = QubitEnsembleEntangledGPT(small_cfg).to(device)
    assert all(getattr(model.blocks[i], "cond_bond_ortho", False) is True for i in range(1, 5))
    idx = torch.randint(0, V6_TEST_VALID_VOCAB - 1, (V6_TEST_BATCH, V6_TEST_SEQ), device=device)
    idx[:, 5] = V6_TEST_BOS_ID
    tgt = torch.roll(idx, shifts=-1, dims=1)
    model.train()
    loss, _ = model.forward_loss(idx, tgt)
    assert torch.isfinite(loss)
    loss.backward()
    model.eval()
    with torch.no_grad():
        purities = _trace_all_layer_purities(model, idx)
    assert len(purities) == 5
    assert all(p < 0.95 for p in purities), f"Expected all-layer purity < 0.95, got {purities}"


def test_v6_psi0_highway_layer_max_theta_and_noop_parity() -> None:
    """Verify `Psi0HighwayGate(layer_max_theta=...)` bounds, validation, & bit-exact default no-op."""
    device = _v6_device()
    torch.manual_seed(606)

    with pytest.raises(ValueError, match="layer_max_theta"):
        Psi0HighwayGate(num_layers=3, num_registers=4, layer_max_theta=[0.1, 0.2])
    with pytest.raises(ValueError, match="layer_max_theta"):
        Psi0HighwayGate(num_layers=3, num_registers=4, layer_max_theta=[0.1, 0.0, 0.1])

    per_layer = (0.15, 0.15, 0.05, 0.05)
    hw_default = Psi0HighwayGate(num_layers=4, num_registers=V6_TEST_REGS, max_theta=V6_ARM1_HW_MAX).to(device)
    hw_taper = Psi0HighwayGate(
        num_layers=4, num_registers=V6_TEST_REGS, max_theta=V6_ARM1_HW_MAX, layer_max_theta=per_layer
    ).to(device)
    assert hw_default.layer_max_thetas is None
    assert hw_taper.layer_max_thetas == per_layer
    assert list(hw_default.state_dict().keys()) == list(hw_taper.state_dict().keys()) == ["theta_x0"]

    with torch.no_grad():
        hw_taper.theta_x0.fill_(10.0)
        eff_all = hw_taper.effective_theta(None)
        assert eff_all.shape == (4, V6_TEST_REGS)
        for li, cap in enumerate(per_layer):
            eff_l = hw_taper.effective_theta(li)
            assert torch.allclose(eff_all[li], eff_l, atol=1.0e-7)
            assert torch.all(eff_l.abs() < cap)
            assert float(eff_l.mean().item()) > 0.99 * cap


def test_v6_macro_tail_taper_schedule_cli_q4_int8_and_backward() -> None:
    """Verify `10L 1:4` macro-tail taper schedule, default bit-exact parity, CLI flags, `Q4`, `int8=0.0`, & `<0.95`."""
    parser = build_arg_parser()
    def_cfg = resolve_model_cfg_from_args(parser.parse_args([]))
    assert def_cfg.cond_tail_start_offset == DEFAULT_COND_TAIL_START_OFFSET
    assert def_cfg.cond_tail_hw_scale == pytest.approx(DEFAULT_COND_TAIL_SCALE)
    assert def_cfg.cond_tail_eta_scale == pytest.approx(DEFAULT_COND_TAIL_SCALE)
    assert def_cfg.cond_tail_bond_ortho is False

    with pytest.raises(ValueError, match="cond_tail_start_offset"):
        QubitEnsembleModelConfig(cond_tail_start_offset=-1)
    with pytest.raises(ValueError, match="cond_tail_hw_scale"):
        QubitEnsembleModelConfig(cond_tail_hw_scale=0.0)
    with pytest.raises(ValueError, match="cond_tail_eta_scale"):
        QubitEnsembleModelConfig(cond_tail_eta_scale=1.2)

    taper_args = parser.parse_args(
        [
            "--num-layers",
            "10",
            "--macro-schedule",
            "1:4",
            "--use-psi0-highway",
            "--psi0-hw-max-theta",
            str(V6_ARM1_HW_MAX),
            "--cond-inject-eta-max",
            str(V6_TAIL_ETA_BASE),
            "--cond-tail-start-offset",
            "2",
            "--cond-tail-hw-scale",
            str(V6_TAIL_HW_SCALE),
            "--cond-tail-eta-scale",
            str(V6_TAIL_ETA_SCALE),
            "--cond-tail-bond-ortho",
        ]
    )
    taper_cli_cfg = resolve_model_cfg_from_args(taper_args)
    assert taper_cli_cfg.cond_tail_start_offset == 2
    assert taper_cli_cfg.cond_tail_hw_scale == pytest.approx(V6_TAIL_HW_SCALE)
    assert taper_cli_cfg.cond_tail_eta_scale == pytest.approx(V6_TAIL_ETA_SCALE)
    assert taper_cli_cfg.cond_tail_bond_ortho is True

    device = _v6_device()
    base_kw = dict(
        vocab_size=V6_TEST_VOCAB,
        valid_vocab_size=V6_TEST_VALID_VOCAB,
        bos_token_id=V6_TEST_BOS_ID,
        num_phases=32,
        num_registers=V6_TEST_REGS,
        qubits_per_register=4,
        subspace_dim=V6_TEST_SUBSPACE,
        bond_dim=2,
        num_attn_heads=4,
        num_layers=10,
        macro_schedule="1:4",
        lift_mode="kronecker",
        readout_mode="coupled_proto",
        readout_norm_mode="free_004",
        pairing_mode="born_butterfly",
        window_size=8,
        num_ve_banks=2,
        max_seq_len=32,
        eval_vocab_chunk_size=64,
        train_chunk_size=16,
        num_prototypes=64,
        use_channel_mlp=True,
        mlp_expansion=2.0,
        channel_mlp_mode="cayley_unitary",
        channel_mlp_placement="conditioning_only",
        channel_mlp_add_scale=0.25,
        use_psi0_highway=True,
        psi0_hw_max_theta=V6_ARM1_HW_MAX,
        cond_inject_eta_max=V6_TAIL_ETA_BASE,
        cond_bond_ortho=False,
        cond_schur_mode="light",
        shared_ve_banks=True,
        tebd_bridge_theta=1.05,
        tebd_bridge_theta_min=0.85,
        freeze_tebd_bridge=True,
    )
    cfg_base = QubitEnsembleModelConfig(**base_kw)
    cfg_taper = QubitEnsembleModelConfig(
        **base_kw,
        cond_tail_start_offset=2,
        cond_tail_hw_scale=V6_TAIL_HW_SCALE,
        cond_tail_eta_scale=V6_TAIL_ETA_SCALE,
        cond_tail_bond_ortho=True,
    )

    torch.manual_seed(607)
    m_base = QubitEnsembleEntangledGPT(cfg_base).to(device)
    torch.manual_seed(607)
    m_taper = QubitEnsembleEntangledGPT(cfg_taper).to(device)
    m_taper.load_state_dict(m_base.state_dict(), strict=True)

    assert m_base.psi0_highway is not None and m_base.psi0_highway.layer_max_thetas is None
    assert m_taper.psi0_highway is not None and m_taper.psi0_highway.layer_max_thetas is not None
    tail_indices = {3, 4, 8, 9}
    head_cond_indices = {1, 2, 6, 7}
    for li in range(10):
        expected_hw = V6_ARM1_HW_MAX * (V6_TAIL_HW_SCALE if li in tail_indices else 1.0)
        assert m_taper.psi0_highway.layer_max_thetas[li] == pytest.approx(expected_hw)
        if li in head_cond_indices:
            assert m_taper.blocks[li].cfg.cond_inject_eta_max == pytest.approx(V6_TAIL_ETA_BASE)
            assert m_taper.blocks[li].cond_bond_ortho is False
        elif li in tail_indices:
            assert m_taper.blocks[li].cfg.cond_inject_eta_max == pytest.approx(V6_TAIL_ETA_BASE * V6_TAIL_ETA_SCALE)
            assert m_taper.blocks[li].cond_bond_ortho is True

    # Default config is bit-exact against explicit scale=1.0
    hw_none, eta_none, bo_none = _resolve_cond_tail_schedules(m_base.layer_kinds, cfg_base)
    assert hw_none is None
    assert all(v == pytest.approx(V6_TAIL_ETA_BASE) for v in eta_none.values())
    assert all(v is False for v in bo_none.values())

    idx = torch.randint(0, V6_TEST_VALID_VOCAB - 1, (V6_TEST_BATCH, V6_TEST_SEQ), device=device)
    idx[:, 5] = V6_TEST_BOS_ID
    tgt = torch.roll(idx, shifts=-1, dims=1)

    m_base.eval()
    m_taper.eval()
    m_taper.prepare_eval_cache()
    with torch.no_grad():
        h_base = m_base.extract_readout_features(idx)
        h_taper = m_taper.extract_readout_features(idx)
        purities = _trace_all_layer_purities(m_taper, idx)
        audit = audit_model_entanglement_and_impurity(m_taper, idx, bos_token_id=V6_TEST_BOS_ID)
        loss_fp, hits_fp, n_fp = m_taper.eval_chunked_logits_loss_top1(h_taper, tgt)
        codes = m_taper.export_int8_phases()
        m_taper.read_in.phase_table.load_int8_(codes["read_in"])
        for bi, bank in enumerate(m_taper.ve_banks):
            bank.phase_table.load_int8_(codes[f"ve_{bi}"])
        m_taper.prepare_eval_cache()
        h_i8 = m_taper.extract_readout_features(idx)
        loss_i8, hits_i8, n_i8 = m_taper.eval_chunked_logits_loss_top1(h_i8, tgt)

    assert not torch.allclose(h_base, h_taper, atol=1.0e-5)
    assert len(purities) == 10
    assert all(p < 0.95 for p in purities), f"Expected all 10 layer purities < 0.95, got {purities}"
    assert meets_winning_q4_acceptance(audit, subspace_dim=V6_TEST_SUBSPACE, require_axis2=True)
    assert abs((loss_fp / max(1, n_fp)) - (loss_i8 / max(1, n_i8))) < V6_INT8_MEAN_NLL_TOL
    assert hits_fp == hits_i8

    m_taper.train()
    loss_tr, _ = m_taper.forward_loss(idx, tgt)
    assert torch.isfinite(loss_tr)
    loss_tr.backward()
    assert m_taper.psi0_highway.theta_x0.grad is not None
    assert torch.isfinite(m_taper.psi0_highway.theta_x0.grad).all()


def test_v7_bounded_cond_inject_purity_ceil_math_grads_and_zero_forbidden_ops() -> None:
    """Verify `compute_mps_site_gram_purity`, `blend_purity_bounded_site_group`, nonzero grads, & 0 forbidden ops."""
    device = _v6_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(701)

    m_num, d_sub, chi = 4, 8, 2
    sites_re = [
        torch.randn(V6_TEST_BATCH, V6_TEST_SEQ, 1 if m == 0 else chi, d_sub, 1 if m == m_num - 1 else chi, device=device, dtype=dtype)
        for m in range(m_num)
    ]
    sites_im = [torch.randn_like(s) for s in sites_re]
    # Exact ||A^dagger A||_F^2 check & U(1) phase invariance on interior site
    mid_sr, mid_si = sites_re[1], sites_im[1]
    gram_p = compute_mps_site_gram_purity(mid_sr, mid_si)
    a_c = torch.complex(mid_sr.float().permute(0, 1, 3, 2, 4).reshape(V6_TEST_BATCH, V6_TEST_SEQ, d_sub, chi * chi),
                        mid_si.float().permute(0, 1, 3, 2, 4).reshape(V6_TEST_BATCH, V6_TEST_SEQ, d_sub, chi * chi))
    a_c = a_c / torch.linalg.norm(a_c, dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    g_c = torch.matmul(a_c.mH, a_c)
    exact_p = (g_c.real.square() + g_c.imag.square()).sum(dim=(-2, -1))
    assert torch.allclose(gram_p, exact_p, atol=1.0e-5, rtol=1.0e-5)
    # Phase rotation invariance (exact in float32, bf16-rounded tolerance on CUDA bf16)
    mid_f_r, mid_f_i = mid_sr.float(), mid_si.float()
    assert torch.allclose(
        compute_mps_site_gram_purity(mid_f_r, mid_f_i),
        compute_mps_site_gram_purity(mid_f_r * 0.6 - mid_f_i * 0.8, mid_f_r * 0.8 + mid_f_i * 0.6),
        atol=1.0e-5,
    )
    rot_r = (mid_sr.float() * 0.6 - mid_si.float() * 0.8).to(dtype)
    rot_i = (mid_sr.float() * 0.8 + mid_si.float() * 0.6).to(dtype)
    assert torch.allclose(gram_p, compute_mps_site_gram_purity(rot_r, rot_i), atol=5.0e-3 if dtype == torch.bfloat16 else 1.0e-5)

    # Pure rank-1 purified state pushes purity up unless damped by inject_purity_ceil=0.74
    pur_v = F.normalize(torch.randn(V6_TEST_BATCH, V6_TEST_SEQ, m_num, d_sub, device=device, dtype=torch.float32), dim=-1)
    pur_raw = torch.stack([pur_v, 0.05 * pur_v], dim=-1)
    pur_re = pur_raw.to(dtype).detach().clone().requires_grad_(True)
    pur_im = torch.zeros_like(pur_re, requires_grad=True)
    bp_re = torch.randn(2, m_num, d_sub, device=device, dtype=torch.float32, requires_grad=True)
    bp_im = (0.1 * torch.randn(2, m_num, d_sub, device=device, dtype=torch.float32)).detach().clone().requires_grad_(True)
    eta_raw = torch.full((m_num,), 2.0, device=device, dtype=torch.float32, requires_grad=True)
    sr_in = [s.detach().clone().requires_grad_(True) for s in sites_re]
    si_in = [s.detach().clone().requires_grad_(True) for s in sites_im]

    # Default (0.0) parity check
    out0_r, out0_i = inject_purified_to_mps_sites((sr_in, si_in), (pur_re, pur_im), (bp_re, bp_im), eta_raw)
    out_zero_r, out_zero_i = inject_purified_to_mps_sites(
        (sr_in, si_in), (pur_re, pur_im), (bp_re, bp_im), eta_raw, inject_purity_ceil=0.0
    )
    for a, b in zip(out0_r + out0_i, out_zero_r + out_zero_i):
        assert torch.allclose(a, b, atol=1.0e-7)

    # Guarded bounded injection check (0 forbidden ops, 0 complex64, nonzero grads, lower purity)
    guard = _OpAndDtypeGuard()
    with guard:
        out_b_r, out_b_i = inject_purified_to_mps_sites(
            (sr_in, si_in),
            (pur_re, pur_im),
            (bp_re, bp_im),
            eta_raw,
            inject_purity_ceil=V7_INJECT_RDM_CEIL_050,
        )
        loss_inj = sum(r.float().square().mean() + i.float().square().mean() for r, i in zip(out_b_r, out_b_i))
        loss_inj.backward()
    assert not guard.complex_ops
    assert not (set(guard.op_names) & V6_FORBIDDEN_OPS)
    assert eta_raw.grad is not None and torch.isfinite(eta_raw.grad).all() and float(eta_raw.grad.abs().max()) > 0.0
    assert pur_re.grad is not None and torch.isfinite(pur_re.grad).all() and float(pur_re.grad.abs().max()) > 0.0
    assert all(s.grad is not None and torch.isfinite(s.grad).all() and float(s.grad.abs().max()) > 0.0 for s in sr_in + si_in)

    with torch.no_grad():
        rho0_r, rho0_i = to_single_site_purifications(out0_r, out0_i)
        rhob_r, rhob_i = to_single_site_purifications(out_b_r, out_b_i)
        pur_unbounded, _ = compute_marginal_purity_and_entropy(rho0_r, rho0_i)
        pur_bounded, _ = compute_marginal_purity_and_entropy(rhob_r, rhob_i)
        assert float(pur_bounded) < float(pur_unbounded)
        for sr, si, or_, oi_ in zip(sr_in, si_in, out_b_r, out_b_i):
            n_in = torch.sqrt(sr.float().square().sum(dim=(-3, -2, -1)) + si.float().square().sum(dim=(-3, -2, -1)))
            n_out = torch.sqrt(or_.float().square().sum(dim=(-3, -2, -1)) + oi_.float().square().sum(dim=(-3, -2, -1)))
            assert torch.allclose(n_in, n_out, atol=2.0e-2 if dtype == torch.bfloat16 else 1.0e-5)

    # Full QuantumConditioningBlock guard check with inject_purity_ceil=0.74
    cond_cfg = ConditioningBlockConfig(
        num_registers=m_num,
        subspace_dim=d_sub,
        bond_dim=chi,
        num_attn_heads=2,
        window_size=8,
        cond_schur_mode="light",
        inject_purity_ceil=V7_PURITY_CEIL_074,
    )
    cond_blk = QuantumConditioningBlock(cond_cfg).to(device=device, dtype=dtype)
    sr_c = [s.detach().clone().requires_grad_(True) for s in sites_re]
    si_c = [s.detach().clone().requires_grad_(True) for s in sites_im]
    guard_blk = _OpAndDtypeGuard()
    with guard_blk:
        nr, ni, (xcr, xci), _ = cond_blk.forward_with_vac(sr_c, si_c)
        (sum(r.float().square().mean() + i.float().square().mean() for r, i in zip(nr, ni)) + xcr.float().square().mean() + xci.float().square().mean()).backward()
    assert not guard_blk.complex_ops
    assert not (set(guard_blk.op_names) & V6_FORBIDDEN_OPS)
    assert cond_blk.inject_eta_raw.grad is not None and torch.isfinite(cond_blk.inject_eta_raw.grad).all()
    assert float(cond_blk.inject_eta_raw.grad.abs().max()) > 0.0

    # blend_purity_bounded_site_group norm check when direct called
    br, bi = blend_purity_bounded_site_group(mid_sr, mid_si, out0_r[1], out0_i[1], p_ceil=V7_PURITY_CEIL_074)
    assert torch.isfinite(br).all() and torch.isfinite(bi).all()


def test_v7_cli_wiring_all10_purity_q4_and_int8_roundtrip() -> None:
    """Verify `--cond-inject-purity-ceil` CLI wiring, `Q4`, `int8=0.0`, and `<0.95` all-10L purity (incl. V6 ckpt)."""
    parser = build_arg_parser()
    def_cfg = resolve_model_cfg_from_args(parser.parse_args([]))
    assert def_cfg.cond_inject_purity_ceil == pytest.approx(0.0)

    with pytest.raises(ValueError, match="inject_purity_ceil"):
        ConditioningBlockConfig(inject_purity_ceil=-0.1)

    cli_cfg = resolve_model_cfg_from_args(parser.parse_args(["--cond-inject-purity-ceil", str(V7_PURITY_CEIL_074)]))
    assert cli_cfg.cond_inject_purity_ceil == pytest.approx(V7_PURITY_CEIL_074)

    device = _v6_device()
    torch.manual_seed(702)
    v7_cfg = QubitEnsembleModelConfig(
        vocab_size=V6_TEST_VOCAB,
        valid_vocab_size=V6_TEST_VALID_VOCAB,
        bos_token_id=V6_TEST_BOS_ID,
        num_phases=32,
        num_registers=V6_TEST_REGS,
        qubits_per_register=4,
        subspace_dim=V6_TEST_SUBSPACE,
        bond_dim=2,
        num_attn_heads=4,
        num_layers=10,
        macro_schedule="1:4",
        lift_mode="kronecker",
        readout_mode="coupled_proto",
        readout_norm_mode="free_004",
        pairing_mode="born_butterfly",
        window_size=8,
        num_ve_banks=2,
        max_seq_len=32,
        eval_vocab_chunk_size=64,
        train_chunk_size=16,
        num_prototypes=64,
        proto_log_tau_max=5.0,
        log_gain_min=-1.0,
        use_channel_mlp=True,
        mlp_expansion=2.0,
        channel_mlp_mode="cayley_unitary",
        channel_mlp_placement="conditioning_only",
        channel_mlp_add_scale=0.0,
        use_psi0_highway=True,
        psi0_hw_max_theta=V6_ARM1_HW_MAX,
        cond_inject_eta_max=V6_TAIL_ETA_BASE,
        cond_inject_purity_ceil=V7_PURITY_CEIL_074,
        cond_bond_ortho=False,
        cond_schur_mode="light",
        shared_ve_banks=True,
        tebd_bridge_theta=1.05,
        tebd_bridge_theta_min=0.85,
        freeze_tebd_bridge=True,
    )
    model = QubitEnsembleEntangledGPT(v7_cfg).to(device)
    assert all(pytest.approx(V7_PURITY_CEIL_074) == model.blocks[i].cfg.inject_purity_ceil for i in (3, 4, 8, 9))

    idx = torch.randint(0, V6_TEST_VALID_VOCAB - 1, (V6_TEST_BATCH, V6_TEST_SEQ), device=device)
    idx[:, 5] = V6_TEST_BOS_ID
    tgt = torch.roll(idx, shifts=-1, dims=1)
    model.train()
    loss, _ = model.forward_loss(idx, tgt)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.blocks[3].inject_eta_raw.grad is not None and torch.isfinite(model.blocks[3].inject_eta_raw.grad).all()

    model.eval()
    model.prepare_eval_cache()
    with torch.no_grad():
        purities = _trace_all_layer_purities(model, idx)
        audit = audit_model_entanglement_and_impurity(model, idx, bos_token_id=V6_TEST_BOS_ID)
        h_fp = model.extract_readout_features(idx)
        loss_fp, hits_fp, n_fp = model.eval_chunked_logits_loss_top1(h_fp, tgt)
        codes = model.export_int8_phases()
        model.read_in.phase_table.load_int8_(codes["read_in"])
        for bi, bank in enumerate(model.ve_banks):
            bank.phase_table.load_int8_(codes[f"ve_{bi}"])
        model.prepare_eval_cache()
        h_i8 = model.extract_readout_features(idx)
        loss_i8, hits_i8, n_i8 = model.eval_chunked_logits_loss_top1(h_i8, tgt)
    assert len(purities) == 10
    assert max(purities) < V7_ALL10_PURITY_LIMIT, f"Expected all-10L purity < 0.95, got {purities}"
    assert meets_winning_q4_acceptance(audit, subspace_dim=V6_TEST_SUBSPACE, require_axis2=True)
    assert abs((loss_fp / max(1, n_fp)) - (loss_i8 / max(1, n_i8))) < V6_INT8_MEAN_NLL_TOL
    assert hits_fp == hits_i8

    ckpt_path = _REPO_ROOT / V7_V6_CKPT_REL_PATH
    if ckpt_path.exists():
        v6_args = parser.parse_args(
            [
                "--variant", "deep_12l_dp_stiefel", "--num-layers", "10", "--macro-schedule", "1:4",
                "--lift-mode", "kronecker", "--pairing-mode", "born_butterfly", "--readout-mode", "coupled_proto",
                "--readout-norm-mode", "free_004", "--multi-fiber-readout", "--use-coincidence-gate",
                "--log-gain-min", "-1.5", "--clean-ema-zero-peek", "--center-unigram-prior",
                "--num-prototypes", "384", "--proto-log-tau-max", "2.7", "--qkv-mode", "unconstrained_split",
                "--num-registers", "24", "--subspace-dim", "16", "--num-phases", "96", "--rays-per-register", "16",
                "--bond-dim", "2", "--num-attn-heads", "12", "--window-size", "0",
                "--cond-window-pattern", "hybrid_3_1_w256", "--cond-schur-mode", "light",
                "--use-channel-mlp", "--mlp-expansion", "2.0", "--channel-mlp-mode", "cayley_unitary",
                "--channel-mlp-add-scale", "0.0", "--channel-mlp-placement", "conditioning_only",
                "--tebd-bridge-theta", "1.05", "--tebd-bridge-theta-min", "0.85", "--freeze-tebd-bridge",
                "--use-xsa", "--cond-vac-init", "0.10", "--cond-inject-eta-max", "0.62",
                "--cond-inject-purity-ceil", str(V7_PURITY_CEIL_074), "--use-bigram-smear",
                "--ve-mode", "continuous_bottleneck", "--ve-bottleneck-dim", "128",
                "--shared-ve-banks", "--num-ve-banks", "4", "--use-ve-proj", "--use-copy-gate",
                "--use-psi0-highway", "--psi0-hw-max-theta", "0.075",
            ]
        )
        v6_cf_cfg = resolve_model_cfg_from_args(v6_args)
        v6_cf = QubitEnsembleEntangledGPT(v6_cf_cfg).to(device)
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        v6_cf.load_state_dict(ck["model_state_dict"], strict=True)
        v6_cf.eval()
        if DEFAULT_FINEWEB_VAL_PATH.exists():
            val_arr = _open_token_source(DEFAULT_FINEWEB_VAL_PATH)
            fw_idx = torch.from_numpy(val_arr[: 2 * 256].astype("int64")).view(2, 256).to(device)
        else:
            fw_idx = torch.randint(0, 50257, (2, 256), device=device)
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cf_purities = _trace_all_layer_purities_full(v6_cf, fw_idx)
        assert len(cf_purities) == 10
        assert max(cf_purities) < V7_ALL10_PURITY_LIMIT, f"Expected V6_final counterfactual < 0.95, got {cf_purities}"


def _trace_all_layer_purities_full(model: QubitEnsembleEntangledGPT, idx: torch.Tensor) -> list[float]:
    """Trace per-layer 1-site RDM purity across all layers supporting `ve_generator` (`2` args)."""
    doc_ids = compute_doc_ids_from_tokens(idx, bos_token_id=model.bos_token_id)
    psi0_re, psi0_im, _, _ = model.read_in(idx)
    bsz, seq_t = psi0_re.shape[:2]
    v0_pair = (psi0_re.reshape(bsz, seq_t, model.complex_dim), psi0_im.reshape(bsz, seq_t, model.complex_dim))
    if model.ve_generator is not None:
        ve_outputs = [
            model.ve_proj(*model.ve_generator(bank(idx))) if model.ve_proj is not None else model.ve_generator(bank(idx))
            for bank in model.ve_banks
        ]
    else:
        ve_outputs = [model.ve_proj(*bank(idx)) if model.ve_proj is not None else bank(idx) for bank in model.ve_banks]
    mps = from_multi_fiber_registers(psi0_re, psi0_im, bond_dim=model.bond_dim)
    sites_re, sites_im = mps.sites_re, mps.sites_im
    enc_kets: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    half_l = model.cfg.num_layers // 2
    psi0_pair = (psi0_re, psi0_im)
    layer_purities: list[float] = []
    for layer_idx in range(model.cfg.num_layers):
        ve_pair = ve_outputs[model.cond_ve_map[layer_idx]] if layer_idx in model.cond_ve_map else None
        enc_pair = enc_kets.get(model.cfg.num_layers - 1 - layer_idx) if layer_idx in model.unet_pair_map else None
        sites_re, sites_im, x_pair, _, _ = model._run_layer(
            layer_idx, sites_re, sites_im, (doc_ids, v0_pair, ve_pair, enc_pair, psi0_pair), False
        )
        if layer_idx < half_l:
            enc_kets[layer_idx] = x_pair
        rho_re, rho_im = to_single_site_purifications(sites_re, sites_im)
        pur, _ = compute_marginal_purity_and_entropy(rho_re, rho_im)
        layer_purities.append(float(pur))
    return layer_purities


def test_v8_mps_rdm_purities_fast_parity_grads_and_speed() -> None:
    """Verify `compute_mps_rdm_purities_fast` matches `to_single_site_purifications` `< 1e-4`, grads, & `< 5ms`."""
    device = _v6_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(801)

    m_num, d_sub, chi = 24, 16, 2
    sites_re_f32 = []
    sites_im_f32 = []
    for m in range(m_num):
        cl = 1 if m == 0 else chi
        cr = 1 if m == m_num - 1 else chi
        sr = torch.randn(V6_TEST_BATCH, V6_TEST_SEQ, cl, d_sub, cr, device=device, dtype=torch.float32)
        si = torch.randn_like(sr)
        inv_n = torch.rsqrt((sr * sr + si * si).sum(dim=(-2, -1), keepdim=True).clamp_min(1.0e-12)) * (1.0 / math.sqrt(float(cl)))
        sites_re_f32.append(sr * inv_n)
        sites_im_f32.append(si * inv_n)
    sites_re = [s.to(dtype) for s in sites_re_f32]
    sites_im = [s.to(dtype) for s in sites_im_f32]

    with torch.no_grad():
        fast_p_f32 = compute_mps_rdm_purities_fast(sites_re_f32, sites_im_f32)
        rho_f_r, rho_f_i = to_single_site_purifications(sites_re_f32, sites_im_f32)
        ref_mean_f32, _ = compute_marginal_purity_and_entropy(rho_f_r, rho_f_i)
        pr_n = rho_f_r * torch.rsqrt((rho_f_r.square() + rho_f_i.square()).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12))
        pi_n = rho_f_i * torch.rsqrt((rho_f_r.square() + rho_f_i.square()).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12))
        gr = torch.matmul(pr_n.transpose(-1, -2), pr_n) + torch.matmul(pi_n.transpose(-1, -2), pi_n)
        gi = torch.matmul(pr_n.transpose(-1, -2), pi_n) - torch.matmul(pi_n.transpose(-1, -2), pr_n)
        ref_site_f32 = (gr * gr + gi * gi).sum(dim=(-2, -1))
        fast_p = compute_mps_rdm_purities_fast(sites_re, sites_im)
        rho_re, rho_im = to_single_site_purifications(sites_re, sites_im)
        ref_mean_p, _ = compute_marginal_purity_and_entropy(rho_re, rho_im)
    assert fast_p_f32.shape == (V6_TEST_BATCH, V6_TEST_SEQ, m_num)
    assert abs(float(fast_p_f32.mean().item()) - float(ref_mean_f32)) < V8_RDM_PARITY_ATOL
    assert float((fast_p_f32 - ref_site_f32).abs().max().item()) < V8_RDM_PARITY_ATOL
    assert abs(float(fast_p.mean().item()) - float(ref_mean_p)) < V8_RDM_PARITY_ATOL

    # Product-state chi=1 and 2-site general fallback parity
    prod_re = [torch.randn(V6_TEST_BATCH, 4, 1, d_sub, 1, device=device, dtype=dtype) for _ in range(4)]
    prod_im = [torch.randn_like(s) for s in prod_re]
    assert torch.allclose(compute_mps_rdm_purities_fast(prod_re, prod_im), torch.ones((V6_TEST_BATCH, 4, 4), device=device))

    two_re = [torch.randn(V6_TEST_BATCH, 4, 1, d_sub, 2, device=device, dtype=dtype), torch.randn(V6_TEST_BATCH, 4, 2, d_sub, 1, device=device, dtype=dtype)]
    two_im = [torch.randn_like(s) for s in two_re]
    p2_fast = compute_mps_rdm_purities_fast(two_re, two_im)
    r2_re, r2_im = to_single_site_purifications(two_re, two_im)
    p2_ref, _ = compute_marginal_purity_and_entropy(r2_re, r2_im)
    assert abs(float(p2_fast.mean().item()) - float(p2_ref)) < V8_RDM_PARITY_ATOL

    # Gradient flow & zero forbidden ops
    sr_g = [s.detach().clone().requires_grad_(True) for s in sites_re]
    si_g = [s.detach().clone().requires_grad_(True) for s in sites_im]
    guard = _OpAndDtypeGuard()
    with guard:
        p_grad = compute_mps_rdm_purities_fast(sr_g, si_g)
        p_grad.mean().backward()
    assert not guard.complex_ops
    assert not (set(guard.op_names) & V6_FORBIDDEN_OPS)
    assert all(s.grad is not None and torch.isfinite(s.grad).all() and float(s.grad.abs().max()) > 0.0 for s in sr_g + si_g)

    # Micro-benchmark on (2, 1024, M=24, d_sub=16, chi=2)
    if device.type == "cuda":
        big_re = [torch.randn(2, 1024, 1 if m == 0 else 2, 16, 1 if m == 23 else 2, device=device, dtype=torch.bfloat16) for m in range(24)]
        big_im = [torch.randn_like(s) for s in big_re]
        with torch.no_grad():
            for _ in range(3):
                _ = compute_mps_rdm_purities_fast(big_re, big_im)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(10):
                _ = compute_mps_rdm_purities_fast(big_re, big_im)
            torch.cuda.synchronize(device)
            ms_per_call = (time.perf_counter() - t0) * 100.0
        assert ms_per_call < V8_SCAN_MAX_MS, f"Expected < {V8_SCAN_MAX_MS} ms, got {ms_per_call:.2f} ms"


def test_v8_three_way_purity_headroom_gating_and_v6_counterfactual() -> None:
    """Verify 3-way purity-headroom gating is unthrottled below ceiling and caps `V6_final.pt` (`add=0.25`) < 0.93."""
    device = _v6_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(802)

    p_vals = torch.tensor([0.50, 0.885, 0.8925, 0.90, 0.95], device=device, dtype=torch.float32)
    hr = compute_purity_headroom_gate(p_vals, p_ceil=V8_RDM_PURITY_CEIL)
    assert float(hr[0]) == pytest.approx(1.0, abs=1.0e-5)
    assert float(hr[1]) == pytest.approx(1.0, abs=1.0e-5)
    assert 0.3 < float(hr[2]) < 0.7
    assert float(hr[3]) < 1.0e-4
    assert float(hr[4]) < 1.0e-5

    # Below ceiling: bit-exact unthrottled ChannelMLP(add_scale=0.25) + Psi0HighwayGate
    m_num, d_sub, chi = 8, 16, 2
    sites_re = [
        torch.randn(V6_TEST_BATCH, 8, 1 if m == 0 else chi, d_sub, 1 if m == m_num - 1 else chi, device=device, dtype=dtype)
        for m in range(m_num)
    ]
    sites_im = [torch.randn_like(s) for s in sites_re]
    p_low = compute_mps_rdm_purities_fast(sites_re, sites_im)
    assert float(p_low.max().item()) < 0.80

    mlp = RationalGatedChannelMLP(m_num * d_sub, hidden_dim=2 * m_num * d_sub, mode="cayley_unitary", add_scale=0.25).to(device)
    hw = Psi0HighwayGate(num_layers=4, num_registers=m_num, max_theta=0.20).to(device)
    psi0_r = F.normalize(torch.randn(V6_TEST_BATCH, 8, m_num, d_sub, device=device, dtype=torch.float32), dim=-1).to(dtype)
    psi0_i = torch.zeros_like(psi0_r)
    sp_r, sp_i = _init_site_probe_pair(m_num, chi * chi)
    sp_r, sp_i = sp_r.to(device), sp_i.to(device)

    ref_r, ref_i = mlp(sites_re, sites_im, sp_r, sp_i)
    ref_r, ref_i = hw(1, ref_r, ref_i, psi0_r, psi0_i)
    gate_r, gate_i = run_purity_bounded_post_block_steps(
        (sites_re, sites_im), mlp, hw, (1, "cond", (psi0_r, psi0_i)), (sp_r, sp_i), p_ceil=V8_RDM_PURITY_CEIL
    )
    for a, b in zip(ref_r + ref_i, gate_r + gate_i):
        assert torch.allclose(a, b, atol=2.0e-2 if dtype == torch.bfloat16 else 1.0e-5)

    # Above ceiling: pure-ish input stays bounded while keeping nonzero finite grads & 0 forbidden ops
    pure_k = F.normalize(torch.randn(V6_TEST_BATCH, 8, m_num, d_sub, device=device, dtype=torch.float32), dim=-1).to(dtype)
    high_mps = from_multi_fiber_registers(pure_k, torch.zeros_like(pure_k), bond_dim=chi)
    sr_h = [s.detach().clone().requires_grad_(True) for s in high_mps.sites_re]
    si_h = [s.detach().clone().requires_grad_(True) for s in high_mps.sites_im]
    guard = _OpAndDtypeGuard()
    with guard:
        bounded_r, bounded_i = run_purity_bounded_post_block_steps(
            (sr_h, si_h), mlp, hw, (1, "cond", (psi0_r, psi0_i)), (sp_r, sp_i), p_ceil=V8_RDM_PURITY_CEIL
        )
        loss_h = sum(r.float().square().mean() + i.float().square().mean() for r, i in zip(bounded_r, bounded_i))
        loss_h.backward()
    assert not guard.complex_ops
    assert not (set(guard.op_names) & V6_FORBIDDEN_OPS)
    assert mlp.w_up.weight.grad is not None and torch.isfinite(mlp.w_up.weight.grad).all()
    assert hw.theta_x0.grad is not None and torch.isfinite(hw.theta_x0.grad).all()

    # Check blend_purity_bounded_mps_sites reduces excess purity without starving siteL
    p_before = compute_mps_rdm_purities_fast(sites_re, sites_im)
    pure_mps = from_multi_fiber_registers(pure_k, torch.zeros_like(pure_k), bond_dim=chi)
    bnd_r, bnd_i = blend_purity_bounded_mps_sites((sites_re, sites_im), (pure_mps.sites_re, pure_mps.sites_im), p_ceil=0.80)
    p_after = compute_mps_rdm_purities_fast(bnd_r, bnd_i)
    assert float(p_after.mean().item()) > float(p_before.mean().item())
    assert float(p_after.max().item()) < 0.85

    # V6_final.pt counterfactual WITH add_scale=0.25 active below ceiling
    ckpt_path = _REPO_ROOT / V7_V6_CKPT_REL_PATH
    if ckpt_path.exists():
        parser = build_arg_parser()
        v6_args = parser.parse_args(
            [
                "--variant", "deep_12l_dp_stiefel", "--num-layers", "10", "--macro-schedule", "1:4",
                "--lift-mode", "kronecker", "--pairing-mode", "born_butterfly", "--readout-mode", "coupled_proto",
                "--readout-norm-mode", "free_004", "--multi-fiber-readout", "--use-coincidence-gate",
                "--log-gain-min", "-1.5", "--clean-ema-zero-peek", "--center-unigram-prior",
                "--num-prototypes", "384", "--proto-log-tau-max", "2.7", "--qkv-mode", "unconstrained_split",
                "--num-registers", "24", "--subspace-dim", "16", "--num-phases", "96", "--rays-per-register", "16",
                "--bond-dim", "2", "--num-attn-heads", "12", "--window-size", "0",
                "--cond-window-pattern", "hybrid_3_1_w256", "--cond-schur-mode", "light",
                "--use-channel-mlp", "--mlp-expansion", "2.0", "--channel-mlp-mode", "cayley_unitary",
                "--channel-mlp-add-scale", "0.25", "--channel-mlp-placement", "conditioning_only",
                "--tebd-bridge-theta", "1.05", "--tebd-bridge-theta-min", "0.85", "--freeze-tebd-bridge",
                "--use-xsa", "--cond-vac-init", "0.10", "--cond-inject-eta-max", "0.62",
                "--cond-inject-purity-ceil", str(V8_RDM_PURITY_CEIL), "--use-bigram-smear",
                "--ve-mode", "continuous_bottleneck", "--ve-bottleneck-dim", "128",
                "--shared-ve-banks", "--num-ve-banks", "4", "--use-ve-proj", "--use-copy-gate",
                "--use-psi0-highway", "--psi0-hw-max-theta", "0.075",
            ]
        )
        v6_cf = QubitEnsembleEntangledGPT(resolve_model_cfg_from_args(v6_args)).to(device)
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        v6_cf.load_state_dict(ck["model_state_dict"], strict=True)
        v6_cf.eval()
        if DEFAULT_FINEWEB_VAL_PATH.exists():
            val_arr = _open_token_source(DEFAULT_FINEWEB_VAL_PATH)
            fw_idx = torch.from_numpy(val_arr[: 2 * 256].astype("int64")).view(2, 256).to(device)
        else:
            fw_idx = torch.randint(0, 50257, (2, 256), device=device)
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cf_purities = _trace_all_layer_purities_full(v6_cf, fw_idx)
        assert len(cf_purities) == 10
        assert max(cf_purities) < V8_CF_MAX_PURITY_LIMIT, (
            f"Expected V6_final counterfactual (add_scale=0.25, p_ceil={V8_RDM_PURITY_CEIL}) < {V8_CF_MAX_PURITY_LIMIT}, got {cf_purities}"
        )



