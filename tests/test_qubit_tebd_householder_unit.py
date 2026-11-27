"""Unit & CUDA Tests for Milestone M2: TEBD Brickwork, Axis-2 Householder, & 4-Quadrant Auditor."""

from __future__ import annotations

import math
import time
from typing import Callable

import pytest
import torch
from torch import Tensor, nn
from torch.utils._python_dispatch import TorchDispatchMode

from qdlblocks.benchmarks.autograd_efficiency_auditor import OpCountingDispatchMode
from qdlblocks.benchmarks.entanglement_impurity_auditor import (
    QUADRANT_Q1_FACTORIZED_PURE,
    QUADRANT_Q2_DECOHERENT_MUSH,
    QUADRANT_Q3_VOLUME_LAW_BARREN,
    QUADRANT_Q4_HEALTHY_ENTANGLED,
    EntanglementTelemetry,
    _hermitian_eigvalsh_fp32,
    audit_model_entanglement_and_impurity,
    classify_entanglement_quadrant,
    compute_axis2_noncommutativity,
    compute_bipartite_entropy_from_gram,
    compute_marginal_purity_and_entropy,
    compute_pair_mutual_info_gram,
    compute_tebd_bond_metrics,
    meets_winning_q4_acceptance,
)
from qdlblocks.benchmarks.wave77_quantum_routing_primitives import build_bos_anchor_sink_doc_masks
from qdlblocks.layers.axis2_householder_entangler import (
    Axis2HouseholderConfig,
    Axis2HouseholderEntangler,
    _SequentialHouseholderAdjointFn,
    apply_compact_wy_householder,
)
from qdlblocks.layers.qubit_tebd_brickwork import (
    TEBDBrickworkConfig,
    TEBDBrickworkLayer,
    _cayley_unitaries_from_raw,
    apply_factorized_two_body_unitary,
    from_product_registers,
    mgs2_truncated_schmidt_split,
    to_single_site_purifications,
)
from qdlblocks.optim.muon import StiefelMuon, collect_named_complex_muon_pairs

# ==============================================================================
# Top-of-File Named Constants (Rule 7)
# ==============================================================================
UNITARITY_TOL_FP32: float = 1.0e-5
PARITY_TOL_FP32: float = 1.0e-4
SVD_SUBSPACE_TOL_FP32: float = 5.0e-4
ENTROPY_GRAM_TOL_FP32: float = 1.0e-5
TEBD_LARGE_SUBSPACE_MAX_VRAM_GIB: float = 6.0
AUDITOR_MAX_LATENCY_MS: float = 50.0

FORBIDDEN_NON_QUANTUM_OPS: frozenset[str] = frozenset(
    {
        "aten.exp",
        "aten._softmax",
        "aten._log_softmax",
        "aten.logsumexp",
        "aten.relu",
        "aten.sigmoid",
        "aten.tanh",
        "aten.softplus",
        "aten.linalg_svd",
        "aten._linalg_svd",
        "aten.linalg_qr",
        "aten.geqrf",
    }
)


class _StrictQuantumDispatchGuard(TorchDispatchMode):
    """Verify zero forbidden nonlinearities, zero SVD/QR, and zero complex64/128 tensor outputs."""

    def __init__(self) -> None:
        super().__init__()
        self.forbidden_ops: list[str] = []
        self.complex_alloc_ops: list[str] = []

    def __torch_dispatch__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        schema_name = getattr(getattr(func, "_schema", None), "name", "")
        base = schema_name.split("::")[-1].split(".")[0] if schema_name else str(func)
        pkt = f"aten.{base}"
        if pkt in FORBIDDEN_NON_QUANTUM_OPS:
            self.forbidden_ops.append(pkt)
        out = func(*args, **(kwargs or {}))
        outs = out if isinstance(out, (tuple, list)) else (out,)
        for item in outs:
            if isinstance(item, Tensor) and item.is_complex():
                self.complex_alloc_ops.append(f"{pkt}:{item.dtype}")
        return out


def _explicit_dense_two_body_unitary(
    u_l_re: Tensor,
    u_l_im: Tensor,
    u_r_re: Tensor,
    u_r_im: Tensor,
    phi_diag: Tensor,
    pswap_theta: float,
) -> Tensor:
    """Construct explicit `(d^2, d^2)` complex64 matrix for independent reference verification only."""
    d = u_l_re.size(0)
    u_l = torch.complex(u_l_re.float(), u_l_im.float())
    u_r = torch.complex(u_r_re.float(), u_r_im.float())
    kron_u = torch.kron(u_l, u_r)

    idx = torch.arange(d)
    a_idx, b_idx = torch.meshgrid(idx, idx, indexing="ij")
    flat_swap = (b_idx * d + a_idx).reshape(-1)
    swap_mat = torch.eye(d * d, dtype=torch.complex64)[flat_swap]
    eye_d2 = torch.eye(d * d, dtype=torch.complex64)
    u_pswap = math.cos(pswap_theta) * eye_d2 + 1j * math.sin(pswap_theta) * swap_mat
    diag_phi = torch.diag(torch.exp(1j * phi_diag.float().reshape(-1)).to(torch.complex64))
    return kron_u @ diag_phi @ u_pswap


def _assert_unitary_error_below(u_mat: Tensor, tol: float = UNITARITY_TOL_FP32) -> None:
    """Assert `||U^H U - I||_F / sqrt(d) < tol`."""
    d = u_mat.size(-1)
    gram = u_mat.mH @ u_mat
    eye = torch.eye(d, dtype=u_mat.dtype, device=u_mat.device)
    err = (gram - eye).norm(dim=(-2, -1)) / math.sqrt(float(d))
    assert float(err.max().item()) < tol


def test_factorized_two_body_unitary_parity_and_unitarity_stiefel_and_cayley() -> None:
    torch.manual_seed(7)
    d_sub = 4
    chi_l, chi_r = 2, 3
    theta_re = torch.randn(2, chi_l, d_sub, d_sub, chi_r)
    theta_im = torch.randn(2, chi_l, d_sub, d_sub, chi_r)
    phi_diag = 0.4 * torch.randn(d_sub, d_sub)
    pswap_ang = math.pi / 4.0

    for mode in ("stiefel", "cayley"):
        layer = TEBDBrickworkLayer(
            TEBDBrickworkConfig(num_registers=4, subspace_dim=d_sub, bond_dim=4, unitary_mode=mode)
        )
        ul_r, ul_i, ur_r, ur_i = layer._resolve_gate_unitaries(torch.float32)
        ul_0 = torch.complex(ul_r[0], ul_i[0])
        ur_0 = torch.complex(ur_r[0], ur_i[0])
        _assert_unitary_error_below(ul_0)
        _assert_unitary_error_below(ur_0)

        u_dense = _explicit_dense_two_body_unitary(ul_r[0], ul_i[0], ur_r[0], ur_i[0], phi_diag, pswap_ang)
        _assert_unitary_error_below(u_dense)

        out_re, out_im = apply_factorized_two_body_unitary(
            theta_re, theta_im, ul_r[0], ul_i[0], ur_r[0], ur_i[0], phi_diag, pswap_ang
        )
        th_c = torch.complex(theta_re, theta_im).permute(0, 1, 4, 2, 3).reshape(-1, d_sub * d_sub)
        ref_c = (th_c @ u_dense.T).reshape(2, chi_l, chi_r, d_sub, d_sub).permute(0, 1, 3, 4, 2)
        max_diff = (torch.complex(out_re, out_im) - ref_c).abs().max().item()
        assert max_diff < PARITY_TOL_FP32

        # Exact norm preservation
        in_norm = (theta_re.square() + theta_im.square()).sum(dim=(-3, -2))
        out_norm = (out_re.square() + out_im.square()).sum(dim=(-3, -2))
        assert (in_norm - out_norm).abs().max().item() < 1e-5


def test_tebd_stiefel_muon_pairing_preserves_unitarity() -> None:
    torch.manual_seed(11)
    layer = TEBDBrickworkLayer(
        TEBDBrickworkConfig(num_registers=6, subspace_dim=4, bond_dim=4, unitary_mode="stiefel")
    )
    pairs, assigned = collect_named_complex_muon_pairs(layer, as_tuples=False)
    assert len(pairs) == 4  # 2 pairs (u_l, u_r) = 4 parameter tensors
    assert len(assigned) == 4
    opt = StiefelMuon(
        [{"params": pairs, "is_complex_pair_group": True}],
        lr=0.002,
        polar_method="polar_express",
        stiefel_penalty=0.5,
        retract_every=1,
    )
    mps = from_product_registers(torch.randn(1, 4, 6, 4), torch.randn(1, 4, 6, 4), bond_dim=4)
    out_re, out_im, _ = layer(mps.sites_re, mps.sites_im)
    loss = sum((s.square().sum() for s in out_re)) + sum((s.square().sum() for s in out_im))
    loss.backward()
    opt.step()
    ul = torch.complex(layer.u_l_re.detach(), layer.u_l_im.detach())
    ur = torch.complex(layer.u_r_re.detach(), layer.u_r_im.detach())
    _assert_unitary_error_below(ul, tol=5e-3)
    _assert_unitary_error_below(ur, tol=5e-3)


def test_mgs2_vs_svd_parity_and_degenerate_spectrum_finite_grads() -> None:
    torch.manual_seed(19)
    # 1a. Decaying Schmidt spectrum (MPS-like): un-warm-started iters=4 matches SVD to < 5e-4
    u_raw = torch.linalg.qr(torch.complex(torch.randn(3, 16, 16), torch.randn(3, 16, 16)))[0]
    v_raw = torch.linalg.qr(torch.complex(torch.randn(3, 16, 16), torch.randn(3, 16, 16)))[0]
    decay_s = torch.exp(-0.8 * torch.arange(16, dtype=torch.float32))
    m_decay = u_raw @ torch.diag_embed(decay_s.to(torch.complex64)) @ v_raw
    chi = 4
    q_d_re, q_d_im, b_d_re, b_d_im = mgs2_truncated_schmidt_split(m_decay.real, m_decay.imag, chi=chi, iters=4)
    _assert_unitary_error_below(torch.complex(q_d_re, q_d_im), tol=1e-5)
    s_decay_b = torch.linalg.svdvals(torch.complex(b_d_re, b_d_im))
    s_decay_ref = decay_s[:chi] / decay_s[:chi].norm()
    assert (s_decay_ref.unsqueeze(0) - s_decay_b).abs().max().item() < SVD_SUBSPACE_TOL_FP32

    # 1b. Flat full-rank Gaussian convergence check (iters=40 due to ~1.03 random spectral gap)
    m_re = torch.randn(3, 16, 16)
    m_im = torch.randn(3, 16, 16)
    q_re, q_im, b_re, b_im = mgs2_truncated_schmidt_split(m_re, m_im, chi=6, iters=40)
    _assert_unitary_error_below(torch.complex(q_re, q_im), tol=1e-5)
    _, s_svd, _ = torch.linalg.svd(torch.complex(m_re, m_im))
    s_b = torch.linalg.svdvals(torch.complex(b_re, b_im))
    s_svd_top = s_svd[:, :6] / s_svd[:, :6].norm(dim=-1, keepdim=True)
    assert (s_svd_top - s_b).abs().max().item() < SVD_SUBSPACE_TOL_FP32

    # 2. Degenerate Schmidt spectra: theta=0 (rank-1 product) & theta=pi/4 (degenerate Bell pair)
    for angle in (0.0, math.pi / 4.0):
        psi_re = torch.randn(2, 4, 4, 4, requires_grad=True)
        psi_im = torch.randn(2, 4, 4, 4, requires_grad=True)
        layer = TEBDBrickworkLayer(
            TEBDBrickworkConfig(
                num_registers=4, subspace_dim=4, bond_dim=4, init_pswap_angle=angle, unitary_mode="cayley"
            )
        )
        if angle == 0.0:
            with torch.no_grad():
                layer.phi_diag.zero_()
                layer.cayley_l_re.zero_()
                layer.cayley_l_im.zero_()
                layer.cayley_r_re.zero_()
                layer.cayley_r_im.zero_()
        mps = from_product_registers(psi_re, psi_im, bond_dim=4)
        out_re, out_im, _ = layer(mps.sites_re, mps.sites_im)
        pur_re, pur_im = to_single_site_purifications(out_re, out_im)
        loss = (pur_re.square() + pur_im.square()).sum() + out_re[1].square().sum()
        loss.backward()
        assert torch.isfinite(psi_re.grad).all()
        assert torch.isfinite(psi_im.grad).all()
        assert torch.isfinite(layer.pswap_angles.grad).all()
        for p in layer.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()


@pytest.mark.parametrize("geom", [(32, 4, 4), (16, 16, 4)])
def test_mps_conversion_and_pair_chunking_geometries(geom: tuple[int, int, int]) -> None:
    torch.manual_seed(23)
    num_m, d_sub, chi = geom
    psi_re = torch.randn(1, 3, num_m, d_sub)
    psi_im = torch.randn(1, 3, num_m, d_sub)
    mps = from_product_registers(psi_re, psi_im, bond_dim=chi)
    pur_re, pur_im = to_single_site_purifications(mps.sites_re, mps.sites_im)
    assert pur_re.shape == (1, 3, num_m, d_sub, chi * chi)

    # Verify exact product-state density recovery at r=0
    psi_norm = torch.complex(psi_re, psi_im)
    psi_norm = psi_norm / psi_norm.norm(dim=-1, keepdim=True)
    pur_c = torch.complex(pur_re, pur_im)
    rho_rec = pur_c @ pur_c.mH
    rho_ref = psi_norm.unsqueeze(-1) @ psi_norm.unsqueeze(-2).conj()
    assert (rho_rec - rho_ref).abs().max().item() < 1e-5

    if num_m == 16:
        # Pair-chunking parity: pair_chunk_size=2 vs pair_chunk_size=8 must match identically
        torch.manual_seed(99)
        l_chunk2 = TEBDBrickworkLayer(
            TEBDBrickworkConfig(num_registers=16, subspace_dim=16, bond_dim=4, pair_chunk_size=2)
        )
        torch.manual_seed(99)
        l_chunk8 = TEBDBrickworkLayer(
            TEBDBrickworkConfig(num_registers=16, subspace_dim=16, bond_dim=4, pair_chunk_size=8)
        )
        o2_r, o2_i, _ = l_chunk2(mps.sites_re, mps.sites_im)
        o8_r, o8_i, _ = l_chunk8(mps.sites_re, mps.sites_im)
        for a, b in zip(o2_r, o8_r):
            assert (a - b).abs().max().item() < 1e-5
        for a, b in zip(o2_i, o8_i):
            assert (a - b).abs().max().item() < 1e-5


def test_tebd_born_butterfly_and_zero_forbidden_ops_zero_complex64() -> None:
    torch.manual_seed(31)
    for pairing in ("even_odd", "born_butterfly"):
        layer = TEBDBrickworkLayer(
            TEBDBrickworkConfig(num_registers=8, subspace_dim=4, bond_dim=4, pairing_mode=pairing)
        )
        psi_re = torch.randn(2, 4, 8, 4, requires_grad=True)
        psi_im = torch.randn(2, 4, 8, 4, requires_grad=True)
        with _StrictQuantumDispatchGuard() as guard:
            mps = from_product_registers(psi_re, psi_im, bond_dim=4)
            out_re, out_im, _ = layer(mps.sites_re, mps.sites_im)
            pur_re, pur_im = to_single_site_purifications(out_re, out_im)
            loss = (pur_re[..., 0].square() + pur_im[..., 0].square()).sum()
            loss.backward()
        assert guard.forbidden_ops == [], f"Forbidden ops in {pairing}: {guard.forbidden_ops}"
        assert guard.complex_alloc_ops == [], f"Complex allocs in {pairing}: {guard.complex_alloc_ops}"


def test_axis2_compact_wy_unitarity_and_gradcheck() -> None:
    torch.manual_seed(41)
    n_items, d_h, k_steps, r_env = 4, 8, 4, 2
    psi_re = torch.randn(n_items, d_h, r_env, dtype=torch.float64, requires_grad=True)
    psi_im = torch.randn(n_items, d_h, r_env, dtype=torch.float64, requires_grad=True)
    phi_raw_re = torch.randn(n_items, k_steps, d_h, dtype=torch.float64)
    phi_raw_im = torch.randn(n_items, k_steps, d_h, dtype=torch.float64)
    norm = torch.sqrt(phi_raw_re.square().sum(-1, keepdim=True) + phi_raw_im.square().sum(-1, keepdim=True))
    phi_re = (phi_raw_re / norm).requires_grad_(True)
    phi_im = (phi_raw_im / norm).requires_grad_(True)

    angles = 0.6 * torch.randn(n_items, k_steps, dtype=torch.float64)
    tau_re = (torch.cos(angles) - 1.0).requires_grad_(True)
    tau_im = (-torch.sin(angles)).requires_grad_(True)

    seq_re, seq_im = _SequentialHouseholderAdjointFn.apply(psi_re, psi_im, phi_re, phi_im, tau_re, tau_im)
    wy_re, wy_im = apply_compact_wy_householder(psi_re, psi_im, phi_re, phi_im, tau_re, tau_im)
    assert (seq_re - wy_re).abs().max().item() < 1e-12
    assert (seq_im - wy_im).abs().max().item() < 1e-12

    # Unitarity check of full operator on identity matrix
    eye_re = torch.eye(d_h, dtype=torch.float64).unsqueeze(0).expand(n_items, d_h, d_h)
    eye_im = torch.zeros_like(eye_re)
    u_re, u_im = _SequentialHouseholderAdjointFn.apply(eye_re, eye_im, phi_re, phi_im, tau_re, tau_im)
    _assert_unitary_error_below(torch.complex(u_re, u_im), tol=1e-12)

    # Analytical vs finite-difference gradcheck in float64
    assert torch.autograd.gradcheck(
        _SequentialHouseholderAdjointFn.apply,
        (psi_re, psi_im, phi_re, phi_im, tau_re, tau_im),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_axis2_entangler_bos_isolation_noncommutativity_and_rule9() -> None:
    torch.manual_seed(53)
    bsz, n_heads, seq_t, d_h = 2, 4, 16, 8
    for gate_mode in ("trig", "cayley"):
        ent = Axis2HouseholderEntangler(
            Axis2HouseholderConfig(num_heads=n_heads, head_dim=d_h, top_k=4, query_chunk_size=6, gate_mode=gate_mode)
        )
        psi_re = torch.randn(bsz, n_heads, seq_t, d_h, requires_grad=True)
        psi_im = torch.randn(bsz, n_heads, seq_t, d_h, requires_grad=True)
        q_re = torch.randn(bsz, n_heads, seq_t, d_h, requires_grad=True)
        q_im = torch.randn(bsz, n_heads, seq_t, d_h, requires_grad=True)
        k_re = torch.randn(bsz, n_heads, seq_t, d_h, requires_grad=True)
        k_im = torch.randn(bsz, n_heads, seq_t, d_h, requires_grad=True)

        # <BOS> document boundary isolation
        tokens = torch.randint(0, 1000, (bsz, seq_t))
        tokens[:, 0] = 50256
        tokens[:, 8] = 50256
        doc_ids = build_bos_anchor_sink_doc_masks(tokens, bos_token_id=50256).doc_ids

        out1_re, out1_im = ent(psi_re, psi_im, q_re, q_im, k_re, k_im, doc_ids=doc_ids)
        k2_re = k_re.clone()
        k2_re[:, :, :8, :] = k2_re[:, :, :8, :] + 3.0
        out2_re, out2_im = ent(psi_re, psi_im, q_re, q_im, k2_re, k_im, doc_ids=doc_ids)
        # Document 2 (tokens 8..15) must be 100% invariant to edits in Document 1 (tokens 0..7)
        assert (out1_re[:, :, 8:, :] - out2_re[:, :, 8:, :]).abs().max().item() < 1e-6
        assert (out1_im[:, :, 8:, :] - out2_im[:, :, 8:, :]).abs().max().item() < 1e-6

        # Non-commutativity check
        dist = compute_axis2_noncommutativity(ent, psi_re, psi_im, q_re, q_im, k_re, k_im, doc_ids=doc_ids)
        assert dist > 0.05

        # Norm preservation & finite grads to Q, K, Psi, theta_head
        in_norm = psi_re.square().sum(-1) + psi_im.square().sum(-1)
        out_norm = out1_re.square().sum(-1) + out1_im.square().sum(-1)
        assert (in_norm - out_norm).abs().max().item() < 1e-5
        loss = (out1_re[:, :, 4:, 0].square() + out1_im[:, :, 4:, 1].square()).sum()
        loss.backward()
        for g in (psi_re.grad, q_re.grad, k_re.grad, ent.theta_head.grad):
            assert g is not None and torch.isfinite(g).all() and g.abs().sum().item() > 0.0

    # Strict forbidden-op and complex64-alloc check + Rule 9 OpCountingDispatchMode
    ent_check = Axis2HouseholderEntangler(
        Axis2HouseholderConfig(num_heads=4, head_dim=8, top_k=4, query_chunk_size=8, gate_mode="cayley")
    )
    p_r = torch.randn(1, 4, 16, 8, 2, requires_grad=True)
    p_i = torch.randn(1, 4, 16, 8, 2, requires_grad=True)
    q_r = torch.randn(1, 4, 16, 8, requires_grad=True)
    q_i = torch.randn(1, 4, 16, 8, requires_grad=True)
    k_r = torch.randn(1, 4, 16, 8, requires_grad=True)
    k_i = torch.randn(1, 4, 16, 8, requires_grad=True)

    with _StrictQuantumDispatchGuard() as guard:
        o_r, o_i = ent_check(p_r, p_i, q_r, q_i, k_r, k_i)
        loss = (o_r[..., 0, 0].square() + o_i[..., 1, 0].square()).sum()
    with _StrictQuantumDispatchGuard() as guard_bwd:
        loss.backward()
    assert guard.forbidden_ops == [] and guard_bwd.forbidden_ops == []
    assert guard.complex_alloc_ops == [] and guard_bwd.complex_alloc_ops == []

    # Rule-9 OpCountingDispatchMode on _SequentialHouseholderAdjointFn (0 pow, 0 exp, single reverse pass)
    fn_p_r = torch.randn(8, 8, 2, requires_grad=True)
    fn_p_i = torch.randn(8, 8, 2, requires_grad=True)
    fn_v_r = torch.randn(8, 4, 8, requires_grad=True)
    fn_v_i = torch.randn(8, 4, 8, requires_grad=True)
    fn_t_r = torch.full((8, 4), -0.1, requires_grad=True)
    fn_t_i = torch.full((8, 4), -0.4, requires_grad=True)
    with OpCountingDispatchMode() as fwd_ops:
        fn_o_r, fn_o_i = _SequentialHouseholderAdjointFn.apply(fn_p_r, fn_p_i, fn_v_r, fn_v_i, fn_t_r, fn_t_i)
        fn_loss = (fn_o_r * fn_o_r + fn_o_i * fn_o_i).sum()
    with OpCountingDispatchMode() as bwd_ops:
        fn_loss.backward()
    assert bwd_ops.op_counts.get("aten.pow", 0) <= fwd_ops.op_counts.get("aten.pow", 0)
    assert bwd_ops.op_counts.get("aten.bmm", 0) <= 3 * max(1, fwd_ops.op_counts.get("aten.bmm", 0))
    for op in ("aten.exp", "aten._softmax", "aten._log_softmax", "aten.logsumexp"):
        assert fwd_ops.op_counts.get(op, 0) == 0 and bwd_ops.op_counts.get(op, 0) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for bfloat16 Tensor-Core test")
def test_cuda_bfloat16_tebd_and_axis2_zero_complex64() -> None:
    torch.manual_seed(61)
    device = torch.device("cuda")
    tebd = TEBDBrickworkLayer(
        TEBDBrickworkConfig(num_registers=8, subspace_dim=4, bond_dim=4, pairing_mode="born_butterfly")
    ).to(device)
    axis2 = Axis2HouseholderEntangler(
        Axis2HouseholderConfig(num_heads=2, head_dim=16, top_k=4, query_chunk_size=16)
    ).to(device)

    psi_re = torch.randn(2, 16, 8, 4, device=device, dtype=torch.bfloat16, requires_grad=True)
    psi_im = torch.randn(2, 16, 8, 4, device=device, dtype=torch.bfloat16, requires_grad=True)
    q_re = torch.randn(2, 2, 16, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
    q_im = torch.randn(2, 2, 16, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
    k_re = torch.randn(2, 2, 16, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
    k_im = torch.randn(2, 2, 16, 16, device=device, dtype=torch.bfloat16, requires_grad=True)

    with _StrictQuantumDispatchGuard() as guard, torch.amp.autocast("cuda", dtype=torch.bfloat16):
        mps = from_product_registers(psi_re, psi_im, bond_dim=4)
        s_re, s_im, _ = tebd(mps.sites_re, mps.sites_im)
        pur_re, pur_im = to_single_site_purifications(s_re, s_im)
        # Group 8 registers of d=4 into 2 heads of d=16
        h_re = pur_re.reshape(2, 16, 2, 16, -1).permute(0, 2, 1, 3, 4)
        h_im = pur_im.reshape(2, 16, 2, 16, -1).permute(0, 2, 1, 3, 4)
        out_re, out_im = axis2(h_re, h_im, q_re, q_im, k_re, k_im)
        assert out_re.dtype == torch.bfloat16
        loss = (out_re.float().square() + out_im.float().square()).sum()
        loss.backward()

    assert guard.forbidden_ops == []
    assert guard.complex_alloc_ops == []
    assert torch.isfinite(psi_re.grad).all()
    assert torch.isfinite(q_re.grad).all()


def test_auditor_gram_duality_exact_match_and_quadrants() -> None:
    torch.manual_seed(73)
    # 1. Chi^2 x Chi^2 Gram duality exact match vs dense d_sub^2 x d_sub^2 (256 x 256!)
    psi_ab_re = torch.randn(3, 256, 16)
    psi_ab_im = torch.randn(3, 256, 16)
    s_gram = compute_bipartite_entropy_from_gram(psi_ab_re, psi_ab_im)
    psi_c = torch.complex(psi_ab_re, psi_ab_im)
    psi_c = psi_c / psi_c.norm(dim=(-2, -1), keepdim=True)
    rho_dense = psi_c @ psi_c.mH  # (3, 256, 256)
    eigs_dense = torch.linalg.eigvalsh(rho_dense).clamp_min(0.0)
    s_dense = -torch.where(eigs_dense > 1e-12, eigs_dense * torch.log(eigs_dense.clamp_min(1e-12)), 0.0).sum(-1)
    assert (s_gram - s_dense).abs().max().item() < ENTROPY_GRAM_TOL_FP32

    # 2. Marginal purity & entropy with p_vac vs dense rho_eff
    psi_1_re = torch.randn(4, 16, 4)
    psi_1_im = torch.randn(4, 16, 4)
    p_vac = torch.tensor([0.0, 0.2, 0.5, 0.9])
    pur_gram, ent_gram = compute_marginal_purity_and_entropy(psi_1_re, psi_1_im, p_vac=p_vac)
    p1_c = torch.complex(psi_1_re, psi_1_im)
    p1_c = p1_c / p1_c.norm(dim=(-2, -1), keepdim=True)
    rho_1 = (1.0 - p_vac.view(4, 1, 1)) * (p1_c @ p1_c.mH) + (p_vac / 16.0).view(4, 1, 1) * torch.eye(16)
    pur_dense = torch.real(torch.einsum("bij,bji->b", rho_1, rho_1)).mean().item()
    e1 = torch.linalg.eigvalsh(rho_1).clamp_min(0.0)
    ent_dense = -torch.where(e1 > 1e-12, e1 * torch.log(e1.clamp_min(1e-12)), 0.0).sum(-1).mean().item()
    assert abs(pur_gram - pur_dense) < 1e-5
    assert abs(ent_gram - ent_dense) < 1e-5

    # 3. Classify all 4 quadrants Q1..Q4
    assert classify_entanglement_quadrant(0.98, 1.02, 0.05, 0.05, 0.20, subspace_dim=4) == QUADRANT_Q1_FACTORIZED_PURE
    assert classify_entanglement_quadrant(0.255, 1.80, 0.40, 0.12, 0.20, subspace_dim=4) == QUADRANT_Q2_DECOHERENT_MUSH
    assert classify_entanglement_quadrant(0.45, 3.60, 0.94, 0.50, 0.20, subspace_dim=4) == QUADRANT_Q3_VOLUME_LAW_BARREN
    assert classify_entanglement_quadrant(0.55, 2.20, 0.60, 0.42, 0.18, subspace_dim=4) == QUADRANT_Q4_HEALTHY_ENTANGLED


def test_auditor_end_to_end_q4_and_q1_on_composed_model() -> None:
    torch.manual_seed(89)

    class _MiniEntangledModel(nn.Module):
        def __init__(self, pswap_angle: float, theta_axis2: float) -> None:
            super().__init__()
            self.tebd = TEBDBrickworkLayer(
                TEBDBrickworkConfig(
                    num_registers=8,
                    subspace_dim=4,
                    bond_dim=4,
                    num_sweeps=2,
                    init_pswap_angle=pswap_angle,
                    unitary_mode="cayley",
                )
            )
            if pswap_angle == 0.0:
                with torch.no_grad():
                    self.tebd.phi_diag.zero_()
            self.axis2 = Axis2HouseholderEntangler(
                Axis2HouseholderConfig(num_heads=2, head_dim=16, top_k=4, query_chunk_size=16)
            )
            with torch.no_grad():
                self.axis2.theta_head.fill_(theta_axis2)
            self.emb_re = nn.Embedding(64, 32)
            self.emb_im = nn.Embedding(64, 32)
            self.q_re = nn.Embedding(64, 32)
            self.q_im = nn.Embedding(64, 32)
            self.k_re = nn.Embedding(64, 32)
            self.k_im = nn.Embedding(64, 32)

        def forward(self, tokens: Tensor) -> Tensor:
            bsz, seq_t = tokens.shape
            psi_r = self.emb_re(tokens).view(bsz, seq_t, 8, 4)
            psi_i = self.emb_im(tokens).view(bsz, seq_t, 8, 4)
            mps = from_product_registers(psi_r, psi_i, bond_dim=4)
            s_r, s_i, _ = self.tebd(mps.sites_re, mps.sites_im)
            pur_r, pur_i = to_single_site_purifications(s_r, s_i)
            h_r = pur_r.reshape(bsz, seq_t, 2, 16, -1).permute(0, 2, 1, 3, 4)
            h_i = pur_i.reshape(bsz, seq_t, 2, 16, -1).permute(0, 2, 1, 3, 4)
            qr = self.q_re(tokens).view(bsz, seq_t, 2, 16).permute(0, 2, 1, 3)
            qi = self.q_im(tokens).view(bsz, seq_t, 2, 16).permute(0, 2, 1, 3)
            kr = self.k_re(tokens).view(bsz, seq_t, 2, 16).permute(0, 2, 1, 3)
            ki = self.k_im(tokens).view(bsz, seq_t, 2, 16).permute(0, 2, 1, 3)
            doc_ids = build_bos_anchor_sink_doc_masks(tokens, bos_token_id=63).doc_ids
            out_r, out_i = self.axis2(h_r, h_i, qr, qi, kr, ki, doc_ids=doc_ids)
            return out_r.square().sum() + out_i.square().sum()

    tokens = torch.randint(0, 62, (2, 16))
    tokens[:, 0] = 63

    # Factorized product-state control -> Q1
    m_q1 = _MiniEntangledModel(pswap_angle=0.0, theta_axis2=0.0)
    tel_q1 = audit_model_entanglement_and_impurity(m_q1, tokens, bos_token_id=63)
    assert tel_q1.quadrant == QUADRANT_Q1_FACTORIZED_PURE
    assert tel_q1.tebd_chi_eff <= 1.05

    # Entangled model -> Q4
    m_q4 = _MiniEntangledModel(pswap_angle=math.pi / 4.0, theta_axis2=math.pi)
    tel_q4 = audit_model_entanglement_and_impurity(m_q4, tokens, bos_token_id=63)
    assert tel_q4.tebd_chi_eff > 1.15
    assert tel_q4.shared_entropy_fraction >= 0.30
    assert tel_q4.axis2_noncommutativity > 0.05
    assert tel_q4.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED


def test_tebd_born_butterfly_batched_parity_and_4n_plus_2() -> None:
    """Verify `M=6` (`4n+2`) `born_butterfly` runs cleanly and batched chunks match `pair_chunk_size=1`."""
    torch.manual_seed(113)
    # 1. M = 6 (4n + 2) must not raise a gate-count mismatch in born_butterfly
    layer_m6 = TEBDBrickworkLayer(
        TEBDBrickworkConfig(num_registers=6, subspace_dim=4, bond_dim=4, pairing_mode="born_butterfly")
    )
    assert layer_m6.num_butterfly == 2
    pr6 = torch.randn(2, 5, 6, 4, requires_grad=True)
    pi6 = torch.randn(2, 5, 6, 4, requires_grad=True)
    mps6 = from_product_registers(pr6, pi6, bond_dim=4)
    or6, oi6, _ = layer_m6(mps6.sites_re, mps6.sites_im)
    loss6 = sum((r.square() + i.square()).sum() for r, i in zip(or6, oi6))
    loss6.backward()
    assert pr6.grad is not None and bool(torch.isfinite(pr6.grad).all())
    assert layer_m6.pswap_angles.grad is not None and bool(torch.isfinite(layer_m6.pswap_angles.grad).all())

    # 2. Batched pair_chunk_size=8 vs pair_chunk_size=1 parity in born_butterfly at M=16
    pr16 = torch.randn(2, 4, 16, 4)
    pi16 = torch.randn(2, 4, 16, 4)
    mps16 = from_product_registers(pr16, pi16, bond_dim=4)
    torch.manual_seed(117)
    l_bf1 = TEBDBrickworkLayer(
        TEBDBrickworkConfig(num_registers=16, subspace_dim=4, bond_dim=4, pairing_mode="born_butterfly", pair_chunk_size=1)
    )
    torch.manual_seed(117)
    l_bf8 = TEBDBrickworkLayer(
        TEBDBrickworkConfig(num_registers=16, subspace_dim=4, bond_dim=4, pairing_mode="born_butterfly", pair_chunk_size=8)
    )
    o1_r, o1_i, _ = l_bf1(mps16.sites_re, mps16.sites_im)
    o8_r, o8_i, _ = l_bf8(mps16.sites_re, mps16.sites_im)
    for a, b in zip(o1_r, o8_r):
        assert float((a - b).abs().max().item()) < 1e-5
    for a, b in zip(o1_i, o8_i):
        assert float((a - b).abs().max().item()) < 1e-5


def test_axis2_small_query_chunk_below_top_k() -> None:
    """Verify `query_chunk_size=2 < top_k=4` matches `query_chunk_size=10` and preserves finite grads."""
    torch.manual_seed(127)
    bsz, n_heads, seq_t, d_h = 2, 3, 10, 8
    torch.manual_seed(128)
    ent_small = Axis2HouseholderEntangler(
        Axis2HouseholderConfig(num_heads=n_heads, head_dim=d_h, top_k=4, query_chunk_size=2)
    )
    torch.manual_seed(128)
    ent_full = Axis2HouseholderEntangler(
        Axis2HouseholderConfig(num_heads=n_heads, head_dim=d_h, top_k=4, query_chunk_size=seq_t)
    )
    psi_r = torch.randn(bsz, n_heads, seq_t, d_h, requires_grad=True)
    psi_i = torch.randn(bsz, n_heads, seq_t, d_h, requires_grad=True)
    q_r = torch.randn(bsz, n_heads, seq_t, d_h, requires_grad=True)
    q_i = torch.randn(bsz, n_heads, seq_t, d_h, requires_grad=True)
    k_r = torch.randn(bsz, n_heads, seq_t, d_h, requires_grad=True)
    k_i = torch.randn(bsz, n_heads, seq_t, d_h, requires_grad=True)

    o_s_r, o_s_i = ent_small(psi_r, psi_i, q_r, q_i, k_r, k_i)
    o_f_r, o_f_i = ent_full(psi_r.detach(), psi_i.detach(), q_r.detach(), q_i.detach(), k_r.detach(), k_i.detach())
    assert float((o_s_r - o_f_r).abs().max().item()) < 1e-6
    assert float((o_s_i - o_f_i).abs().max().item()) < 1e-6
    (o_s_r.square().sum() + o_s_i.square().sum()).backward()
    for g in (psi_r.grad, q_r.grad, k_r.grad, ent_small.theta_head.grad):
        assert g is not None and bool(torch.isfinite(g).all())


def test_auditor_q4_nonlocal_multilayer_not_mislabeled_q2() -> None:
    """Verify multi-layer high-purity entangled MPS (`shared=0.24..0.28`) stays Q4 while mush stays Q2."""
    assert classify_entanglement_quadrant(0.56, 2.51, 0.76, 0.25, 0.33, subspace_dim=4) == QUADRANT_Q4_HEALTHY_ENTANGLED
    assert classify_entanglement_quadrant(0.58, 2.83, 0.83, 0.24, 0.34, subspace_dim=4) == QUADRANT_Q4_HEALTHY_ENTANGLED
    assert classify_entanglement_quadrant(0.26, 1.80, 0.50, 0.35, 0.20, subspace_dim=4) == QUADRANT_Q2_DECOHERENT_MUSH
    assert classify_entanglement_quadrant(0.38, 1.80, 0.50, 0.15, 0.20, subspace_dim=4) == QUADRANT_Q2_DECOHERENT_MUSH


def test_auditor_zero_mi_high_purity_is_q2_and_winning_acceptance_gate() -> None:
    """Verify zero-MI purity>=0.45 is Q2 while 4L/8L stay Q4 and winning gate enforces >=0.30."""
    assert classify_entanglement_quadrant(0.50, 1.50, 0.50, 0.00, 0.20, subspace_dim=4) == QUADRANT_Q2_DECOHERENT_MUSH
    assert classify_entanglement_quadrant(0.65, 1.80, 0.50, 0.19, 0.20, subspace_dim=4) == QUADRANT_Q2_DECOHERENT_MUSH
    assert classify_entanglement_quadrant(0.56, 2.51, 0.76, 0.283, 0.33, subspace_dim=4) == QUADRANT_Q4_HEALTHY_ENTANGLED
    assert classify_entanglement_quadrant(0.58, 2.83, 0.83, 0.245, 0.34, subspace_dim=4) == QUADRANT_Q4_HEALTHY_ENTANGLED

    tel_sub_target = EntanglementTelemetry(
        marginal_purity_mean=0.56,
        local_entropy_mean=0.80,
        tebd_bond_entropy=0.90,
        tebd_chi_eff=2.51,
        tebd_saturation_ratio=0.76,
        mutual_info_mean=0.40,
        shared_entropy_fraction=0.283,
        axis2_noncommutativity=0.33,
        quadrant=QUADRANT_Q4_HEALTHY_ENTANGLED,
        layer_metrics=[{"layer": 0.0, "tebd_saturation_ratio": 0.76}],
    )
    assert not meets_winning_q4_acceptance(tel_sub_target, subspace_dim=4)

    tel_barren_early = EntanglementTelemetry(
        marginal_purity_mean=0.56,
        local_entropy_mean=0.80,
        tebd_bond_entropy=0.90,
        tebd_chi_eff=2.51,
        tebd_saturation_ratio=0.85,
        mutual_info_mean=0.55,
        shared_entropy_fraction=0.35,
        axis2_noncommutativity=0.33,
        quadrant=QUADRANT_Q4_HEALTHY_ENTANGLED,
        layer_metrics=[{"layer": 0.0, "tebd_saturation_ratio": 0.92}],
    )
    assert not meets_winning_q4_acceptance(tel_barren_early, subspace_dim=4)

    tel_winner = EntanglementTelemetry(
        marginal_purity_mean=0.55,
        local_entropy_mean=0.85,
        tebd_bond_entropy=0.95,
        tebd_chi_eff=2.40,
        tebd_saturation_ratio=0.72,
        mutual_info_mean=0.55,
        shared_entropy_fraction=0.30,
        axis2_noncommutativity=0.18,
        quadrant=QUADRANT_Q4_HEALTHY_ENTANGLED,
        layer_metrics=[{"layer": 0.0, "tebd_saturation_ratio": 0.72}],
    )
    assert meets_winning_q4_acceptance(tel_winner, subspace_dim=4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for large-subspace VRAM regression")
def test_cuda_bf16_tebd_large_subspace_vram_under_6gib() -> None:
    """Verify `(16, 16, 4)` `B=4, T=1024` CUDA `bf16` fwd+bwd uses `< 6 GiB` peak VRAM."""
    torch.manual_seed(131)
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    layer = TEBDBrickworkLayer(
        TEBDBrickworkConfig(num_registers=16, subspace_dim=16, bond_dim=4, unitary_mode="cayley", pair_chunk_size=8)
    ).to(device)
    pr = torch.randn(4, 1024, 16, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
    pi = torch.randn(4, 1024, 16, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        mps = from_product_registers(pr, pi, bond_dim=4)
        or_, oi_, _ = layer(mps.sites_re, mps.sites_im)
        loss = sum((r.float().square() + i.float().square()).sum() for r, i in zip(or_, oi_))
    loss.backward()
    torch.cuda.synchronize()
    peak_gib = torch.cuda.max_memory_allocated() / float(1024 ** 3)
    assert peak_gib < TEBD_LARGE_SUBSPACE_MAX_VRAM_GIB, f"Peak VRAM {peak_gib:.2f} GiB >= 6.0 GiB"
    assert pr.grad is not None and bool(torch.isfinite(pr.grad).all())
    assert pi.grad is not None and bool(torch.isfinite(pi.grad).all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for <50 ms auditor latency regression")
def test_cuda_auditor_latency_under_50ms() -> None:
    """Verify `compute_pair_mutual_info_gram` and `1L` audit overhead run in `< 50 ms` on `B=2, T=256`."""
    torch.manual_seed(137)
    device = torch.device("cuda")
    for num_m, d_sub in ((32, 4), (16, 16)):
        tebd = TEBDBrickworkLayer(
            TEBDBrickworkConfig(num_registers=num_m, subspace_dim=d_sub, bond_dim=4, unitary_mode="cayley")
        ).to(device)
        pr = torch.randn(2, 256, num_m, d_sub, device=device, dtype=torch.bfloat16)
        pi = torch.randn(2, 256, num_m, d_sub, device=device, dtype=torch.bfloat16)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mps = from_product_registers(pr, pi, bond_dim=4)
            sr, si, _ = tebd(mps.sites_re, mps.sites_im)
            compute_pair_mutual_info_gram(sr, si)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            mi, frac = compute_pair_mutual_info_gram(sr, si)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert dt_ms < AUDITOR_MAX_LATENCY_MS, f"MI ({num_m},{d_sub}) took {dt_ms:.2f} ms >= 50 ms"
        assert mi > 0.0 and frac > 0.0


def test_hermitian_eigvalsh_fp32_degenerate_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_hermitian_eigvalsh_fp32` handles zero-padded/repeated spectra and `LinAlgError` fallbacks."""
    torch.manual_seed(149)
    # 1. Rank-1 Hermitian matrix zero-padded to 16x16 (15 exact zero eigenvalues + 1 unit eigenvalue)
    v_re = torch.randn(4, 4, 1)
    v_im = torch.randn(4, 4, 1)
    v_norm = torch.sqrt((v_re.square() + v_im.square()).sum(dim=-2, keepdim=True))
    v_re, v_im = v_re / v_norm, v_im / v_norm
    g_re = v_re @ v_re.transpose(-1, -2) + v_im @ v_im.transpose(-1, -2)
    g_im = v_im @ v_re.transpose(-1, -2) - v_re @ v_im.transpose(-1, -2)
    pad_re = torch.nn.functional.pad(g_re, (0, 12, 0, 12))
    pad_im = torch.nn.functional.pad(g_im, (0, 12, 0, 12))
    eigs_pad = _hermitian_eigvalsh_fp32(pad_re, pad_im)
    expected_pad = torch.zeros(4, 16, dtype=torch.float32)
    expected_pad[:, -1] = 1.0
    assert eigs_pad.dtype == torch.float32
    assert torch.isfinite(eigs_pad).all()
    assert (eigs_pad - expected_pad).abs().max().item() < 1e-5

    # 2. Exact repeated eigenvalues: scaled identity + exact zero matrix
    eye_re = 2.5 * torch.eye(8, dtype=torch.float32).unsqueeze(0).expand(2, 8, 8).clone()
    zero_im = torch.zeros_like(eye_re)
    eigs_eye = _hermitian_eigvalsh_fp32(eye_re, zero_im)
    assert (eigs_eye - 2.5).abs().max().item() < 1e-5
    eigs_zero = _hermitian_eigvalsh_fp32(torch.zeros_like(eye_re), zero_im)
    assert eigs_zero.abs().max().item() < 1e-6

    # 3. Mocked CUDA path: fallback 1 (float32 LinAlgError -> float64) and fallback 2 (double RuntimeError -> cpu double)
    orig_eigvalsh = torch.linalg.eigvalsh
    small_re = pad_re[:2, :4, :4].contiguous()
    small_im = pad_im[:2, :4, :4].contiguous()
    expected_small = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
        seen_dtypes_fb1: list[torch.dtype] = []

        def _fail_fp32_eigvalsh(mat: Tensor) -> Tensor:
            seen_dtypes_fb1.append(mat.dtype)
            if mat.dtype == torch.float32:
                raise torch._C._LinAlgError("mocked cuSOLVER syevjBatched error code 1")
            return orig_eigvalsh(mat)

        mp.setattr(torch.linalg, "eigvalsh", _fail_fp32_eigvalsh)
        eigs_fb1 = _hermitian_eigvalsh_fp32(small_re, small_im)
        assert seen_dtypes_fb1 == [torch.float32, torch.float64]
        assert eigs_fb1.dtype == torch.float32
        assert (eigs_fb1 - expected_small).abs().max().item() < 1e-5

        seen_dtypes_fb2: list[torch.dtype] = []

        def _fail_cuda_fp32_and_fp64(mat: Tensor) -> Tensor:
            seen_dtypes_fb2.append(mat.dtype)
            if len(seen_dtypes_fb2) == 1:
                raise torch._C._LinAlgError("mocked cuSOLVER fp32 failure")
            if len(seen_dtypes_fb2) == 2:
                raise RuntimeError("mocked CUDA double Jacobi failure")
            return orig_eigvalsh(mat)

        mp.setattr(torch.linalg, "eigvalsh", _fail_cuda_fp32_and_fp64)
        eigs_fb2 = _hermitian_eigvalsh_fp32(small_re, small_im)
        assert seen_dtypes_fb2 == [torch.float32, torch.float64, torch.float64]
        assert eigs_fb2.dtype == torch.float32
        assert (eigs_fb2 - expected_small).abs().max().item() < 1e-5

    # 4. Non-CUDA else path fallback (double RuntimeError -> cpu double)
    seen_cpu_calls: list[torch.dtype] = []

    def _fail_first_double(mat: Tensor) -> Tensor:
        seen_cpu_calls.append(mat.dtype)
        if len(seen_cpu_calls) == 1:
            raise RuntimeError("mocked first double failure")
        return orig_eigvalsh(mat)

    monkeypatch.setattr(torch.linalg, "eigvalsh", _fail_first_double)
    eigs_cpu_fb = _hermitian_eigvalsh_fp32(small_re, small_im)
    assert seen_cpu_calls == [torch.float64, torch.float64]
    assert eigs_cpu_fb.dtype == torch.float32
    assert (eigs_cpu_fb - expected_small).abs().max().item() < 1e-5


