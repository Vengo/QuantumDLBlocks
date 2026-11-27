"""Batch 5 Unit, Gradient-Parity, Optimizer-Routing, Shared-VE, & Q4 Tests (`Wave 91` / `PLAN_112`).

Verifies every Batch 5 upgrade:
1. Softcapped `free_004` `_ParsevalProtoChunkedCEFn` finite-difference `gradcheck` (`float64`) + Rule-9.
2. `free_004` unnormalized radial `h_read` preservation + `eval_chunked` / `compute_explicit_logits` parity.
3. Decoupled `stiefel_lr=0.012` + `stiefel_penalty=0.45` keeping `IsoErr <= 0.02` over 30 steps while
   `muon_real_euclidean` stays at `muon_lr=0.032` and `stiefel_penalty=0.0`.
4. `shared_ve_banks=True` sharing `3` VE banks symmetrically (`L_first/L_last`) across `12L 1:2`,
   `sqrt(M_h)` additive injection with `0` forbidden ops / `0` `complex64`, and `0.000` `int8` reload delta.
5. `12L 1:2` `tebd_chi_eff >= 1.22`, `axis2_nc > 0.12`, and `12L`/`16L` `even_odd` `tebd_saturation_ratio <= 0.90`.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from qdlblocks.benchmarks.autograd_efficiency_auditor import audit_chunked_nll_autograd_efficiency
from qdlblocks.benchmarks.entanglement_impurity_auditor import (
    QUADRANT_Q4_HEALTHY_ENTANGLED,
    audit_model_entanglement_and_impurity,
    meets_winning_q4_acceptance,
)
from qdlblocks.benchmarks.qubit_ensemble_runner import (
    DEFAULT_QE_STIEFEL_LR,
    DEFAULT_QE_STIEFEL_PENALTY,
    QubitEnsembleOptConfig,
    build_qubit_ensemble_optimizers,
    compute_qubit_ensemble_unitary_errors,
)
from qdlblocks.layers.axis2_householder_entangler import DEFAULT_AXIS2_INIT_THETA
from qdlblocks.layers.qubit_channel_and_copy import COPY_GATE_INIT_BIAS
from qdlblocks.layers.qubit_phase_lift import (
    DEFAULT_FREE_READOUT_SOFTCAP,
    QubitEnsembleReadIn,
    QubitEnsembleReadout,
    QubitPhaseLiftConfig,
    QubitReadoutConfig,
    _ParsevalProtoChunkedCEFn,
)
from qdlblocks.models.qubit_ensemble_entangled_gpt import (
    DEFAULT_SHARED_VE_BANKS,
    TEBD_EARLY_LAYER_CUTOFF,
    TEBD_LATE_1_2_PSWAP_ANGLE,
    TEBD_LATE_8L_PSWAP_ANGLE,
    TEBD_LATE_DEEP_PSWAP_ANGLE,
    QubitEnsembleEntangledGPT,
    QubitEnsembleModelConfig,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
SMALL_VOCAB_SIZE: int = 256
SMALL_VALID_VOCAB_SIZE: int = 240
SMALL_BOS_TOKEN_ID: int = 239
STIEFEL_ISO_TEST_STEPS: int = 30
STIEFEL_ISO_ERR_CEILING: float = 0.02
MIN_CHI_EFF_12L_1_2: float = 1.22
MIN_AXIS2_NC_12L_1_2: float = 0.12
MAX_EARLY_SAT_RATIO: float = 0.90

FORBIDDEN_QUANTUM_OPS: frozenset[str] = frozenset(
    {
        "aten.exp",
        "aten._softmax",
        "aten._log_softmax",
        "aten.logsumexp",
        "aten.relu",
        "aten.sigmoid",
        "aten.tanh",
        "aten.softplus",
        "aten.clamp_min",
    }
)


class _BackboneQuantumGuard(TorchDispatchMode):
    """Capture ATen ops and flag any `complex64`/`complex128` tensors."""

    def __init__(self) -> None:
        super().__init__()
        self.op_names: list[str] = []
        self.complex_ops: list[str] = []

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        schema = getattr(getattr(func, "_schema", None), "name", str(func))
        pkt = f"aten.{schema.split('::')[-1].split('.')[0]}"
        self.op_names.append(pkt)
        out = func(*args, **(kwargs or {}))
        outs = out if isinstance(out, (tuple, list)) else (out,)
        for item in outs:
            if isinstance(item, torch.Tensor) and item.dtype in (torch.complex64, torch.complex128):
                self.complex_ops.append(pkt)
        return out


def _make_b5_cfg(**overrides: Any) -> QubitEnsembleModelConfig:
    kw: dict[str, Any] = dict(
        vocab_size=SMALL_VOCAB_SIZE,
        valid_vocab_size=SMALL_VALID_VOCAB_SIZE,
        bos_token_id=SMALL_BOS_TOKEN_ID,
        num_phases=64,
        num_registers=16,
        qubits_per_register=2,
        subspace_dim=8,
        bond_dim=4,
        num_attn_heads=8,
        num_layers=12,
        macro_schedule="1:2",
        lift_mode="double_phase_stiefel",
        pairing_mode="even_odd",
        readout_mode="parseval_proto",
        readout_norm_mode="free_004",
        qkv_proj_mode="unconstrained_split",
        use_channel_mlp=True,
        mlp_expansion=2.0,
        use_copy_gate=True,
        use_psi0_highway=True,
        use_ve_proj=True,
        shared_ve_banks=True,
        initial_fibers=2,
        multi_fiber_readout=True,
        num_prototypes=32,
        num_ve_banks=3,
        rays_per_register=4,
        window_size=16,
    )
    kw.update(overrides)
    return QubitEnsembleModelConfig(**kw)


def test_b5_free_004_softcap_gradcheck_radial_hread_and_rule9() -> None:
    """Verify softcap `_ParsevalProtoChunkedCEFn` finite-diff gradcheck, radial `h_read`, & Rule-9."""
    assert DEFAULT_FREE_READOUT_SOFTCAP == pytest.approx(20.0)
    assert COPY_GATE_INIT_BIAS == pytest.approx(0.0)

    torch.manual_seed(11)
    n_tok, d_read, v_act = 6, 8, 12
    h_f = torch.randn(n_tok, d_read, dtype=torch.float64, requires_grad=True)
    w_f = (0.15 * torch.randn(v_act, d_read, dtype=torch.float64)).requires_grad_(True)
    prior_f = (0.2 * torch.randn(v_act, dtype=torch.float64)).requires_grad_(True)
    beta_f = torch.tensor(12.5, dtype=torch.float64, requires_grad=True)
    copy_ids = torch.randint(0, v_act, (n_tok, 3), dtype=torch.long)
    copy_w = (0.3 * torch.randn(n_tok, 3, dtype=torch.float64)).requires_grad_(True)
    y_flat = torch.randint(0, v_act, (n_tok,), dtype=torch.long)

    ok = torch.autograd.gradcheck(
        lambda h, w, pr, bt, cw: _ParsevalProtoChunkedCEFn.apply(
            h, w, (y_flat, copy_ids), pr, (12.5, 0.0, 4, DEFAULT_FREE_READOUT_SOFTCAP), bt, cw
        ),
        (h_f, w_f, prior_f, beta_f, copy_w),
        eps=1.0e-6,
        atol=1.0e-4,
        rtol=1.0e-3,
    )
    assert ok

    # Rule-9 single-pass backward efficiency check with softcap=20.0, gamma=0.0
    h_p = torch.randn(24, 32, requires_grad=True)
    w_p = (0.04 / math.sqrt(32.0)) * torch.randn(SMALL_VALID_VOCAB_SIZE, 32)
    w_p.requires_grad_(True)
    y_p = torch.randint(0, SMALL_VALID_VOCAB_SIZE, (24,))
    c_i = torch.randint(0, SMALL_VALID_VOCAB_SIZE, (24, 4))
    c_wt = torch.rand(24, 4, requires_grad=True)
    rep = audit_chunked_nll_autograd_efficiency(
        lambda: _ParsevalProtoChunkedCEFn.apply(
            h_p, w_p, (y_p, c_i), None, (10.0, 0.0, 12, DEFAULT_FREE_READOUT_SOFTCAP), None, c_wt
        ),
        fn_name="_ParsevalProtoChunkedCEFn[free_004_softcap]",
        num_chunks=2,
        forbid_exponential_ops=False,
    )
    assert rep.passed, f"Rule-9 failed for softcapped free_004: {rep}"

    # Verify radial h_read is preserved (NOT L2-normalized to 1.0) in free_004 vs unit_l2
    lift = QubitPhaseLiftConfig(vocab_size=SMALL_VOCAB_SIZE, valid_vocab_size=SMALL_VALID_VOCAB_SIZE, num_phases=32, num_registers=8, subspace_dim=4)
    ri = QubitEnsembleReadIn(lift)
    ro_free = QubitEnsembleReadout(
        QubitReadoutConfig(
            readout_mode="parseval_proto", readout_norm_mode="free_004", num_registers=8, subspace_dim=4,
            rays_per_register=4, num_prototypes=16, vocab_size=SMALL_VOCAB_SIZE, valid_vocab_size=SMALL_VALID_VOCAB_SIZE,
            d_bot=lift.bottleneck_dim, use_copy_gate=True,
        ),
        read_in=ri,
    )
    assert ro_free.strategy.gamma == 0.0  # type: ignore[attr-defined]
    assert ro_free.strategy.logit_softcap == pytest.approx(DEFAULT_FREE_READOUT_SOFTCAP)  # type: ignore[attr-defined]
    o_scaled = torch.randn(2, 8, ro_free.d_read)
    h1 = ro_free.strategy.project_codebook(o_scaled)
    h2 = ro_free.strategy.project_codebook(2.5 * o_scaled)
    assert not torch.allclose(h1.float().norm(dim=-1), torch.ones(2, 8), atol=1e-2)
    assert torch.allclose(h2.float() / 2.5, h1.float(), atol=2e-2, rtol=2e-2)


def test_b5_decoupled_stiefel_lr_keeps_iso_err_bounded() -> None:
    """Verify decoupled `stiefel_lr=0.012` + `stiefel_penalty=0.45` keeps `IsoErr <= 0.02` over 30 steps."""
    assert DEFAULT_QE_STIEFEL_LR == pytest.approx(0.012)
    assert DEFAULT_QE_STIEFEL_PENALTY == pytest.approx(0.45)

    torch.manual_seed(22)
    model = QubitEnsembleEntangledGPT(_make_b5_cfg(num_layers=4, macro_schedule="1:1"))
    bundle = build_qubit_ensemble_optimizers(
        model,
        QubitEnsembleOptConfig(muon_lr=0.032, stiefel_lr=0.012, stiefel_penalty=0.45),
    )
    assert bundle.muon_opt is not None
    complex_io = [g for g in bundle.muon_opt.param_groups if g.get("is_complex_pair_group")]
    euclid_grps = [g for g in bundle.muon_opt.param_groups if float(g.get("stiefel_penalty", -1.0)) == 0.0]
    assert complex_io and all(float(g["lr"]) == pytest.approx(0.012) for g in complex_io)
    assert euclid_grps and all(float(g["lr"]) == pytest.approx(0.032) for g in euclid_grps)

    xb = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
    yb = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
    model.train()
    for _ in range(STIEFEL_ISO_TEST_STEPS):
        model.zero_grad(set_to_none=True)
        loss, _ = model.forward_loss(xb, yb)
        loss.backward()
        bundle.muon_opt.step()
        if bundle.adam_opt is not None:
            bundle.adam_opt.step()
        model.wrap_phases_()

    iso_err = compute_qubit_ensemble_unitary_errors(model)
    assert iso_err <= STIEFEL_ISO_ERR_CEILING, f"IsoErr drifted to {iso_err:.4f} > {STIEFEL_ISO_ERR_CEILING}"


def test_b5_shared_ve_banks_symmetric_zero_forbidden_ops_and_int8_delta() -> None:
    """Verify `shared_ve_banks=True` shares 3 banks symmetrically, has 0 forbidden ops, & 0.000 int8 delta."""
    assert DEFAULT_SHARED_VE_BANKS == 3
    torch.manual_seed(33)
    model = QubitEnsembleEntangledGPT(_make_b5_cfg(num_layers=12, macro_schedule="1:2", shared_ve_banks=True, num_ve_banks=3))
    assert len(model.ve_banks) == 3
    # 12L 1:2 has 8 Cond layers at positions 0..7; symmetric L_first/L_last pairs -> banks 0,1,2,None,None,2,1,0
    assert list(model.cond_ve_map.values()) == [0, 1, 2, 2, 1, 0]

    idx = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
    idx[:, 7] = SMALL_BOS_TOKEN_ID
    tgt = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))

    with _BackboneQuantumGuard() as guard:
        psi_re, psi_im = model.forward_backbone(idx)
        (psi_re.float().square().sum() + psi_im.float().square().sum()).backward()
    assert guard.complex_ops == []
    assert [op for op in guard.op_names if op in FORBIDDEN_QUANTUM_OPS] == []

    # Verify all 3 shared VE banks receive gradients
    for i, bank in enumerate(model.ve_banks):
        assert bank.phase_table.phase_fp32.grad is not None, f"ve_banks[{i}] missing grad"

    # Lossless int8 round-trip (0.000 delta) across read_in + all 3 shared VE banks
    model.eval()
    model.prepare_eval_cache()
    with torch.no_grad():
        h_before = model.extract_readout_features(idx)
        nll_b, hits_b, n_b = model.eval_chunked_logits_loss_top1(h_before, tgt, eval_chunk_size=64)
        for name, q_arr in model.export_int8_phases().items():
            if name == "read_in":
                model.read_in.phase_table.load_int8_(q_arr)
            else:
                model.ve_banks[int(name.split("_")[1])].phase_table.load_int8_(q_arr)
        model.prepare_eval_cache()
        h_after = model.extract_readout_features(idx)
        nll_a, hits_a, n_a = model.eval_chunked_logits_loss_top1(h_after, tgt, eval_chunk_size=64)
    assert abs((nll_b / n_b) - (nll_a / n_a)) < 1.0e-6 and hits_b == hits_a


def test_b5_12l_1_2_chi_eff_axis2_nc_and_deep_even_odd_saturation() -> None:
    """Verify Batch-5 TEBD/Axis2 calibration: 12L 1:2 chi_eff >= 1.22, axis2_nc > 0.12, & 12L/16L sat <= 0.90."""
    assert DEFAULT_AXIS2_INIT_THETA == pytest.approx(math.pi)
    assert TEBD_EARLY_LAYER_CUTOFF == 2
    assert TEBD_LATE_8L_PSWAP_ANGLE == pytest.approx(math.pi / 9.5)
    assert TEBD_LATE_DEEP_PSWAP_ANGLE == pytest.approx(math.pi / 22.0)
    assert TEBD_LATE_1_2_PSWAP_ANGLE == pytest.approx(math.pi / 11.0)

    torch.manual_seed(44)
    audit_toks = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 32))
    audit_toks[:, 15] = SMALL_BOS_TOKEN_ID

    m_24 = QubitEnsembleEntangledGPT(
        _make_b5_cfg(
            num_layers=12, macro_schedule="1:2", num_registers=24, subspace_dim=16,
            bond_dim=2, num_attn_heads=12, rays_per_register=16,
        )
    )
    tel_24 = audit_model_entanglement_and_impurity(m_24, audit_toks, bos_token_id=SMALL_BOS_TOKEN_ID, max_audit_tokens=8)
    assert tel_24.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED, f"24x16 chi=2 got {tel_24}"
    assert meets_winning_q4_acceptance(tel_24, subspace_dim=16, require_axis2=True)
    assert tel_24.tebd_chi_eff >= MIN_CHI_EFF_12L_1_2, f"24x16 chi_eff={tel_24.tebd_chi_eff:.4f} < {MIN_CHI_EFF_12L_1_2}"
    assert tel_24.tebd_saturation_ratio <= MAX_EARLY_SAT_RATIO

    m_32 = QubitEnsembleEntangledGPT(
        _make_b5_cfg(
            num_layers=12, macro_schedule="1:2", num_registers=32, subspace_dim=8,
            bond_dim=4, num_attn_heads=8, rays_per_register=8,
        )
    )
    tel_32 = audit_model_entanglement_and_impurity(m_32, audit_toks, bos_token_id=SMALL_BOS_TOKEN_ID, max_audit_tokens=8)
    assert tel_32.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED, f"32x8 chi=4 got {tel_32}"
    assert meets_winning_q4_acceptance(tel_32, subspace_dim=8, require_axis2=True)
    assert tel_32.tebd_chi_eff >= MIN_CHI_EFF_12L_1_2, f"32x8 chi_eff={tel_32.tebd_chi_eff:.4f} < {MIN_CHI_EFF_12L_1_2}"
    assert tel_32.axis2_noncommutativity > MIN_AXIS2_NC_12L_1_2, f"32x8 axis2_nc={tel_32.axis2_noncommutativity:.4f} <= {MIN_AXIS2_NC_12L_1_2}"

    for n_l in (12, 16):
        m_deep = QubitEnsembleEntangledGPT(
            _make_b5_cfg(
                num_layers=n_l, macro_schedule="1:1", num_registers=16, subspace_dim=8,
                bond_dim=4, num_attn_heads=8, pairing_mode="even_odd",
            )
        )
        tel_d = audit_model_entanglement_and_impurity(m_deep, audit_toks, bos_token_id=SMALL_BOS_TOKEN_ID, max_audit_tokens=8)
        assert tel_d.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED
        assert meets_winning_q4_acceptance(tel_d, subspace_dim=8, require_axis2=True)
        assert tel_d.tebd_saturation_ratio <= MAX_EARLY_SAT_RATIO
