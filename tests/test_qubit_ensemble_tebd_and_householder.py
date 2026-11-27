"""Unitarity, MGS2 vs SVD, Axis-2 Householder, and 4-Quadrant Auditor Tests (`M2`).

Verifies `PROJECT.md §4.2–4.4` and `ORIGINAL_REQUEST.md` (`2026-11-20T17:16:46Z`) acceptance criteria:
- Exact unitarity (`||U^H U - I||_F / sqrt(d) < 1e-5` in FP32) for `apply_factorized_two_body_unitary`
  (`stiefel` after retraction/QR & `cayley`), `TEBDBrickworkLayer`, and `Axis2HouseholderEntangler`
  via orthonormal basis probing.
- `mgs2_truncated_schmidt_split` vs exact SVD subspace accuracy (`< 1e-3`) on non-degenerate spectra
  and strictly finite gradients (`0` NaN/Inf) on degenerate spectra (`theta = 0`, `theta = pi/4`).
- `Axis2HouseholderEntangler` chronological order non-commutativity (`> 0.05`) and `<BOS>` (`50256`) isolation.
- `compute_pair_mutual_info_gram` (`chi^2 x chi^2` Gram duality) parity (`< 1e-5`) vs dense
  `d_sub^2 x d_sub^2` `eigvalsh` and synthetic `Q1`, `Q2`, `Q3`, `Q4` quadrant separation.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path
import sys

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qdlblocks.benchmarks.entanglement_impurity_auditor import (
    classify_entanglement_quadrant,
    compute_axis2_noncommutativity,
    compute_bipartite_entropy_from_gram,
    compute_marginal_purity_and_entropy,
    compute_pair_mutual_info_gram,
    compute_tebd_bond_metrics,
)
from qdlblocks.layers.axis2_householder_entangler import (
    Axis2HouseholderConfig,
    Axis2HouseholderEntangler,
)
from qdlblocks.layers.qubit_tebd_brickwork import (
    TEBDBrickworkConfig,
    TEBDBrickworkLayer,
    apply_factorized_two_body_unitary,
    from_product_registers,
    mgs2_truncated_schmidt_split,
    to_single_site_purifications,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
UNITARITY_ATOL_FP32: float = 1.0e-5
MGS2_SVD_RECON_ATOL: float = 1.0e-3
MGS2_SUBSPACE_COS_MIN: float = 1.0 - 1.0e-3
GRAM_MI_PARITY_ATOL: float = 1.0e-5
BOS_ISOLATION_ATOL: float = 1.0e-6
MIN_AXIS2_NONCOMMUTATIVITY: float = 0.05
BOS_TOKEN_ID: int = 50256
ENTROPY_LOG_EPS: float = 1.0e-12


def _unitarity_defect(u_re: torch.Tensor, u_im: torch.Tensor) -> float:
    """Compute `||U^H U - I||_F / sqrt(d)` in float64 for `(..., d, d)` split complex matrices."""
    u_c = u_re.to(torch.float64) + 1j * u_im.to(torch.float64)
    d = u_c.shape[-1]
    eye = torch.eye(d, dtype=torch.complex128, device=u_c.device)
    gram = u_c.mH @ u_c
    diff = gram - eye
    return float((diff.abs().square().sum(dim=(-2, -1)).sqrt() / math.sqrt(float(d))).max().item())


def _make_qr_unitary(d: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a Haar-like `U(d)` unitary via complex QR decomposition."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    z = torch.randn((d, d), generator=gen, dtype=torch.float32) + 1j * torch.randn(
        (d, d), generator=gen, dtype=torch.float32
    )
    q, r = torch.linalg.qr(z)
    diag_r = torch.diagonal(r)
    phase = diag_r / diag_r.abs().clamp_min(1.0e-8)
    q = q * phase.unsqueeze(-2)
    return q.real.contiguous(), q.imag.contiguous()


def _make_cayley_unitary(d: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate an exact `U(d)` unitary via Cayley transform `(I - A)(I + A)^{-1}` with `A = -A^H`."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    x = torch.randn((d, d), generator=gen, dtype=torch.float32) + 1j * torch.randn(
        (d, d), generator=gen, dtype=torch.float32
    )
    a = 0.5 * (x - x.mH)
    eye = torch.eye(d, dtype=torch.complex64)
    u = torch.linalg.solve(eye + a, eye - a)
    return u.real.contiguous(), u.imag.contiguous()


def _make_unit_kets(shape: tuple[int, ...], seed: int, requires_grad: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Create unit-L2 split `(re, im)` complex kets in `float32`."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    re = torch.randn(shape, generator=gen, dtype=torch.float32)
    im = torch.randn(shape, generator=gen, dtype=torch.float32)
    inv = torch.rsqrt(re.square().sum(dim=-1, keepdim=True) + im.square().sum(dim=-1, keepdim=True) + 1.0e-8)
    return (
        (re * inv).detach().requires_grad_(requires_grad),
        (im * inv).detach().requires_grad_(requires_grad),
    )


def _call_two_body_unitary_basis_probe(
    d_sub: int,
    u_l_re: torch.Tensor,
    u_l_im: torch.Tensor,
    u_r_re: torch.Tensor,
    u_r_im: torch.Tensor,
    phi_diag: torch.Tensor,
    pswap_theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Probe `apply_factorized_two_body_unitary` over all `d_sub^2` basis vectors of `C^{d_sub x d_sub}`."""
    dim = d_sub * d_sub
    basis = torch.eye(dim, dtype=torch.float32).view(d_sub, d_sub, dim)
    theta_re = basis.unsqueeze(0).unsqueeze(0).contiguous()
    theta_im = torch.zeros_like(theta_re)
    pswap_t = torch.tensor([pswap_theta], dtype=torch.float32)

    sig = inspect.signature(apply_factorized_two_body_unitary)
    if u_l_re.ndim == 2:
        ul_r, ul_i = u_l_re.unsqueeze(0), u_l_im.unsqueeze(0)
        ur_r, ur_i = u_r_re.unsqueeze(0), u_r_im.unsqueeze(0)
        phi_t = phi_diag.unsqueeze(0)
    else:
        ul_r, ul_i, ur_r, ur_i, phi_t = u_l_re, u_l_im, u_r_re, u_r_im, phi_diag

    out_re, out_im = apply_factorized_two_body_unitary(
        theta_re, theta_im, ul_r, ul_i, ur_r, ur_i, phi_t, pswap_t
    )
    assert len(sig.parameters) == 8
    return out_re.reshape(dim, dim), out_im.reshape(dim, dim)


def test_factorized_two_body_and_tebd_exact_unitarity_fp32() -> None:
    """Verify `apply_factorized_two_body_unitary` (Stiefel/QR & Cayley) and `TEBDBrickworkLayer` unitarity `< 1e-5`."""
    d_sub = 4
    torch.manual_seed(201)
    phi_diag = torch.randn((d_sub, d_sub), dtype=torch.float32)

    ul_qr_r, ul_qr_i = _make_qr_unitary(d_sub, seed=11)
    ur_qr_r, ur_qr_i = _make_qr_unitary(d_sub, seed=12)
    ul_cay_r, ul_cay_i = _make_cayley_unitary(d_sub, seed=13)
    ur_cay_r, ur_cay_i = _make_cayley_unitary(d_sub, seed=14)

    stiefel_tebd = TEBDBrickworkLayer(
        TEBDBrickworkConfig(num_registers=4, subspace_dim=d_sub, bond_dim=4, unitary_mode="stiefel")
    )
    ul_st_r, ul_st_i, ur_st_r, ur_st_i = stiefel_tebd._resolve_gate_unitaries(torch.float32)

    for label, ul_r, ul_i, ur_r, ur_i, angle in (
        ("qr_pswap_pi4", ul_qr_r, ul_qr_i, ur_qr_r, ur_qr_i, math.pi / 4.0),
        ("tebd_stiefel_gate0", ul_st_r[:1], ul_st_i[:1], ur_st_r[:1], ur_st_i[:1], math.pi / 5.0),
        ("cayley_pswap_pi3", ul_cay_r, ul_cay_i, ur_cay_r, ur_cay_i, math.pi / 3.0),
    ):
        u_re, u_im = _call_two_body_unitary_basis_probe(d_sub, ul_r, ul_i, ur_r, ur_i, phi_diag, angle)
        defect = _unitarity_defect(u_re, u_im)
        assert defect < UNITARITY_ATOL_FP32, f"{label} U_AB unitarity defect {defect:.3e} >= {UNITARITY_ATOL_FP32}"

    # TEBDBrickworkLayer exact trace-1 conservation when bond_dim >= max exact Schmidt rank (M=4, d_sub=2, chi=4)
    for u_mode in ("cayley", "stiefel"):
        cfg = TEBDBrickworkConfig(
            num_registers=4,
            subspace_dim=2,
            bond_dim=4,
            num_sweeps=1,
            mgs_iters=2,
            unitary_mode=u_mode,  # type: ignore[arg-type]
            pairing_mode="even_odd",
            pair_chunk_size=2,
        )
        layer = TEBDBrickworkLayer(cfg)
        pr, pi = _make_unit_kets((2, 3, 4, 2), seed=31)
        mps = from_product_registers(pr, pi, cfg.bond_dim)
        out_re, out_im, _ = layer(mps.sites_re, mps.sites_im)
        pur_re, pur_im = to_single_site_purifications(out_re, out_im)
        site_traces = pur_re.square().sum(dim=(-2, -1)) + pur_im.square().sum(dim=(-2, -1))
        trace_err = float((site_traces - 1.0).abs().max().item())
        assert trace_err < UNITARITY_ATOL_FP32, f"TEBD({u_mode}) trace error {trace_err:.3e}"


def test_axis2_householder_exact_unitarity_fp32() -> None:
    """Verify `Axis2HouseholderEntangler` (`trig` & `cayley`) yields exact `||U^H U - I||_F / sqrt(d) < 1e-5`."""
    d_h, n_heads, seq_len = 8, 3, 6
    for g_mode in ("trig", "cayley"):
        cfg = Axis2HouseholderConfig(
            num_heads=n_heads,
            head_dim=d_h,
            top_k=3,
            boson_power=2,
            query_chunk_size=4,
            gate_mode=g_mode,  # type: ignore[arg-type]
            bos_token_id=BOS_TOKEN_ID,
        )
        ent = Axis2HouseholderEntangler(cfg)
        q_base_r, q_base_i = _make_unit_kets((1, n_heads, seq_len, d_h), seed=51)
        k_base_r, k_base_i = _make_unit_kets((1, n_heads, seq_len, d_h), seed=52)
        p_pref_r, p_pref_i = _make_unit_kets((1, n_heads, seq_len - 1, d_h), seed=53)

        q_r = q_base_r.expand(d_h, -1, -1, -1).contiguous()
        q_i = q_base_i.expand(d_h, -1, -1, -1).contiguous()
        k_r = k_base_r.expand(d_h, -1, -1, -1).contiguous()
        k_i = k_base_i.expand(d_h, -1, -1, -1).contiguous()
        eye_d = torch.eye(d_h, dtype=torch.float32).view(d_h, 1, 1, d_h).expand(-1, n_heads, 1, -1)
        psi_r = torch.cat([p_pref_r.expand(d_h, -1, -1, -1), eye_d], dim=2).contiguous()
        psi_i = torch.cat([p_pref_i.expand(d_h, -1, -1, -1), torch.zeros_like(eye_d)], dim=2).contiguous()

        out_r, out_i = ent(psi_r, psi_i, q_r, q_i, k_r, k_i, reverse_order=False)
        u_re = out_r[:, :, seq_len - 1, :].permute(1, 2, 0).contiguous()
        u_im = out_i[:, :, seq_len - 1, :].permute(1, 2, 0).contiguous()
        defect = _unitarity_defect(u_re, u_im)
        assert defect < UNITARITY_ATOL_FP32, f"Householder({g_mode}) unitarity defect {defect:.3e} >= 1e-5"


def test_mgs2_vs_svd_and_degenerate_spectrum_stability() -> None:
    """Verify MGS2 matches SVD on non-degenerate spectra and yields finite gradients at `theta=0, pi/4`."""
    n_p, m_dim, n_dim, chi = 4, 16, 16, 4
    s_vals = torch.tensor(
        [1.0, 0.55, 0.30, 0.18, 0.008, 0.004, 0.002, 0.001] + [0.0002] * (m_dim - 8),
        dtype=torch.float32,
    )
    s_vals = s_vals / s_vals.norm()
    m_list: list[torch.Tensor] = []
    u_ref_list: list[torch.Tensor] = []
    v_ref_list: list[torch.Tensor] = []
    for p in range(n_p):
        u_r, u_i = _make_qr_unitary(m_dim, seed=100 + 2 * p)
        v_r, v_i = _make_qr_unitary(n_dim, seed=101 + 2 * p)
        u_c = u_r + 1j * u_i
        v_c = v_r + 1j * v_i
        m_list.append(u_c @ torch.diag(s_vals.to(torch.complex64)) @ v_c.mH)
        u_ref_list.append(u_c[:, :chi])
        v_ref_list.append(v_c[:, :chi])
    m_c = torch.stack(m_list, dim=0)
    u_ref = torch.stack(u_ref_list, dim=0)
    v_ref = torch.stack(v_ref_list, dim=0)
    m_trunc_ref = u_ref @ torch.diag(s_vals[:chi].to(torch.complex64)) @ v_ref.mH

    q_re, q_im, b_re, b_im = mgs2_truncated_schmidt_split(
        m_c.real.contiguous(), m_c.imag.contiguous(), chi=chi, iters=2
    )
    assert _unitarity_defect(q_re, q_im) < UNITARITY_ATOL_FP32
    q_c = q_re + 1j * q_im
    b_c = b_re + 1j * b_im
    recon_err = float(((q_c @ b_c) - m_trunc_ref).abs().square().sum().sqrt().item()) / float(
        m_c.abs().square().sum().sqrt().item()
    )
    assert recon_err < MGS2_SVD_RECON_ATOL, f"MGS2 vs SVD reconstruction error {recon_err:.4e} >= 1e-3"
    subspace_sv = torch.linalg.svdvals(u_ref.mH @ q_c)
    assert float(subspace_sv.min().item()) > MGS2_SUBSPACE_COS_MIN

    # Degenerate spectrum gradient finiteness (exact repeated singular values)
    s_deg = torch.tensor([0.5, 0.5, 0.5, 0.5] + [0.0] * (m_dim - 4), dtype=torch.float32)
    m_deg = (u_ref @ torch.diag(s_deg[:chi].to(torch.complex64)) @ v_ref.mH).detach()
    m_deg_re = m_deg.real.clone().requires_grad_(True)
    m_deg_im = m_deg.imag.clone().requires_grad_(True)
    qd_r, qd_i, bd_r, bd_i = mgs2_truncated_schmidt_split(m_deg_re, m_deg_im, chi=chi, iters=2)
    loss_deg = (qd_r.square() + qd_i.square()).sum() + (bd_r.square() + bd_i.square()).sum() + (qd_r @ bd_r).sum()
    loss_deg.backward()
    assert m_deg_re.grad is not None and m_deg_im.grad is not None
    assert bool(torch.isfinite(m_deg_re.grad).all()) and bool(torch.isfinite(m_deg_im.grad).all())

    # End-to-end TEBD degenerate initialization at theta=0 and theta=pi/4
    for init_angle in (0.0, math.pi / 4.0):
        cfg = TEBDBrickworkConfig(
            num_registers=8,
            subspace_dim=4,
            bond_dim=4,
            num_sweeps=1,
            mgs_iters=2,
            unitary_mode="cayley",
            init_pswap_angle=init_angle,
            pair_chunk_size=4,
        )
        layer = TEBDBrickworkLayer(cfg)
        one_ket_r, one_ket_i = _make_unit_kets((1, 1, 1, 4), seed=77)
        pr = one_ket_r.expand(2, 4, 8, 4).clone().detach().requires_grad_(True)
        pi = one_ket_i.expand(2, 4, 8, 4).clone().detach().requires_grad_(True)
        mps = from_product_registers(pr, pi, cfg.bond_dim)
        out_re, out_im, _ = layer(mps.sites_re, mps.sites_im)
        loss_tebd = sum(r.float().square().sum() + 0.5 * (r.float() * i.float()).sum() for r, i in zip(out_re, out_im))
        loss_tebd.backward()
        assert pr.grad is not None and bool(torch.isfinite(pr.grad).all())
        assert pi.grad is not None and bool(torch.isfinite(pi.grad).all())
        for name, param in layer.named_parameters():
            if param.grad is not None:
                assert bool(torch.isfinite(param.grad).all()), f"Non-finite grad in {name} at angle={init_angle}"


def _hilbert_schmidt_noncommutativity(
    fwd_re: torch.Tensor,
    fwd_im: torch.Tensor,
    rev_re: torch.Tensor,
    rev_im: torch.Tensor,
) -> torch.Tensor:
    """Compute per-(B, H, T) gauge-invariant ket distance `sqrt(1 - |<fwd|rev>|^2)`."""
    ov_re = (fwd_re * rev_re + fwd_im * rev_im).sum(dim=-1)
    ov_im = (fwd_re * rev_im - fwd_im * rev_re).sum(dim=-1)
    norm_f = (fwd_re.square() + fwd_im.square()).sum(dim=-1)
    norm_r = (rev_re.square() + rev_im.square()).sum(dim=-1)
    num = (norm_f.square() + norm_r.square() - 2.0 * (ov_re.square() + ov_im.square())).clamp(min=0.0)
    den = 2.0 * norm_f.square() + 1.0e-8
    return torch.sqrt(num / den)


def test_axis2_noncommutativity_and_bos_isolation() -> None:
    """Verify `reverse_order` sensitivity (`> 0.05`) and strict zero cross-`<BOS>` (`50256`) leakage."""
    bsz, n_heads, seq_len, d_h = 2, 4, 16, 4
    cfg = Axis2HouseholderConfig(
        num_heads=n_heads,
        head_dim=d_h,
        top_k=4,
        boson_power=2,
        query_chunk_size=4,
        gate_mode="trig",
        bos_token_id=BOS_TOKEN_ID,
    )
    ent = Axis2HouseholderEntangler(cfg)
    psi_r, psi_i = _make_unit_kets((bsz, n_heads, seq_len, d_h), seed=151)
    q_r, q_i = _make_unit_kets((bsz, n_heads, seq_len, d_h), seed=152)
    k_r, k_i = _make_unit_kets((bsz, n_heads, seq_len, d_h), seed=153)

    fwd_r, fwd_i = ent(psi_r, psi_i, q_r, q_i, k_r, k_i, reverse_order=False)
    rev_r, rev_i = ent(psi_r, psi_i, q_r, q_i, k_r, k_i, reverse_order=True)
    nc_per_tok = _hilbert_schmidt_noncommutativity(fwd_r, fwd_i, rev_r, rev_i)
    assert float(nc_per_tok[:, :, :2].max().item()) < 1.0e-5
    nc_tail = float(nc_per_tok[:, :, 3:].mean().item())
    assert nc_tail > MIN_AXIS2_NONCOMMUTATIVITY, f"axis2_noncommutativity={nc_tail:.4f} <= 0.05"
    auditor_nc = float(compute_axis2_noncommutativity(ent, psi_r, psi_i, q_r, q_i, k_r, k_i))
    assert auditor_nc > MIN_AXIS2_NONCOMMUTATIVITY, f"auditor nc={auditor_nc:.4f} <= 0.05"

    tokens = torch.tensor(
        [
            [11, 22, 33, 44, BOS_TOKEN_ID, 55, 66, 77, 88, 99, 10, 20, 30, 40, 50, 60],
            [12, 23, 34, BOS_TOKEN_ID, 45, 56, 67, 78, 89, 90, 15, 25, 35, 45, 55, 65],
        ],
        dtype=torch.long,
    )
    doc_ids = (tokens == BOS_TOKEN_ID).cumsum(dim=-1)
    psi_pert_r, psi_pert_i = psi_r.clone(), psi_i.clone()
    q_pert_r, q_pert_i = q_r.clone(), q_i.clone()
    k_pert_r, k_pert_i = k_r.clone(), k_i.clone()
    alt_r, alt_i = _make_unit_kets((bsz, n_heads, 4, d_h), seed=999)
    psi_pert_r[0, :, :4], psi_pert_i[0, :, :4] = alt_r[0], alt_i[0]
    q_pert_r[0, :, :4], q_pert_i[0, :, :4] = alt_r[0], alt_i[0]
    k_pert_r[0, :, :4], k_pert_i[0, :, :4] = alt_r[0], alt_i[0]
    psi_pert_r[1, :, :3], psi_pert_i[1, :, :3] = alt_r[1, :, :3], alt_i[1, :, :3]
    q_pert_r[1, :, :3], q_pert_i[1, :, :3] = alt_r[1, :, :3], alt_i[1, :, :3]
    k_pert_r[1, :, :3], k_pert_i[1, :, :3] = alt_r[1, :, :3], alt_i[1, :, :3]

    out_orig_r, out_orig_i = ent(psi_r, psi_i, q_r, q_i, k_r, k_i, doc_ids=doc_ids)
    out_pert_r, out_pert_i = ent(psi_pert_r, psi_pert_i, q_pert_r, q_pert_i, k_pert_r, k_pert_i, doc_ids=doc_ids)

    assert float((out_orig_r[0, :, 4:] - out_pert_r[0, :, 4:]).abs().max().item()) < BOS_ISOLATION_ATOL
    assert float((out_orig_i[0, :, 4:] - out_pert_i[0, :, 4:]).abs().max().item()) < BOS_ISOLATION_ATOL
    assert float((out_orig_r[1, :, 3:] - out_pert_r[1, :, 3:]).abs().max().item()) < BOS_ISOLATION_ATOL
    assert float((out_orig_i[1, :, 3:] - out_pert_i[1, :, 3:]).abs().max().item()) < BOS_ISOLATION_ATOL
    assert float((out_orig_r[0, :, 4] - psi_r[0, :, 4]).abs().max().item()) < BOS_ISOLATION_ATOL
    assert float((out_orig_r[1, :, 3] - psi_r[1, :, 3]).abs().max().item()) < BOS_ISOLATION_ATOL


def _dense_mps_pair_mutual_info_ref(sites_re: list[torch.Tensor], sites_im: list[torch.Tensor]) -> tuple[float, float]:
    """Contract full 4-site MPS into `(B, T, d_sub^4)` and compute dense `d_sub^2 x d_sub^2` `eigvalsh` MI."""
    bsz, seq_t, _, d_sub, _ = sites_re[0].shape
    psi = (sites_re[0].to(torch.float64) + 1j * sites_im[0].to(torch.float64)).squeeze(2)  # (B, T, d0, chi1)
    for m in range(1, len(sites_re)):
        site_c = sites_re[m].to(torch.float64) + 1j * sites_im[m].to(torch.float64)  # (B, T, chi_l, dm, chi_r)
        psi = torch.einsum("btac,btcdr->btadr", psi, site_c).reshape(bsz, seq_t, -1, site_c.size(-1))
    psi = psi.squeeze(-1)
    psi = psi / psi.abs().square().sum(dim=-1, keepdim=True).sqrt()
    psi_4 = psi.reshape(bsz, seq_t, d_sub, d_sub, d_sub, d_sub)

    def _vn_from_rho(rho: torch.Tensor) -> torch.Tensor:
        ev = torch.linalg.eigvalsh(rho).real.clamp(min=0.0)
        safe = torch.where(ev > ENTROPY_LOG_EPS, ev, torch.ones_like(ev))
        return torch.where(ev > ENTROPY_LOG_EPS, -ev * safe.log(), torch.zeros_like(ev)).sum(dim=-1)

    site_ents: list[torch.Tensor] = []
    for m in range(4):
        perm = [0, 1, 2 + m] + [2 + j for j in range(4) if j != m]
        mat = psi_4.permute(*perm).reshape(bsz, seq_t, d_sub, d_sub**3)
        site_ents.append(_vn_from_rho(mat @ mat.mH))

    mi_list: list[torch.Tensor] = []
    frac_list: list[torch.Tensor] = []
    for a in range(3):
        b = a + 1
        perm = [0, 1, 2 + a, 2 + b] + [2 + j for j in range(4) if j not in (a, b)]
        mat = psi_4.permute(*perm).reshape(bsz, seq_t, d_sub * d_sub, d_sub * d_sub)
        s_ab = _vn_from_rho(mat @ mat.mH)
        s_sum = site_ents[a] + site_ents[b]
        i_ab = (s_sum - s_ab).clamp(min=0.0)
        mi_list.append(i_ab.reshape(-1))
        frac_list.append((i_ab / s_sum.clamp(min=ENTROPY_LOG_EPS)).reshape(-1))

    return float(torch.cat(mi_list).mean().item()), float(torch.cat(frac_list).mean().item())


def _build_two_bell_decoherent_mps(d_sub: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Build 4-site MPS with Bell pairs `(0, 2)` and `(1, 3)` so `rho_0=I/d, rho_1=I/d, rho_01=rho_0 x rho_1`."""
    chi_mid = d_sub * d_sub
    inv_sqrt_d = 1.0 / math.sqrt(float(d_sub))
    s0 = torch.zeros((1, 1, 1, d_sub, d_sub), dtype=torch.float32)
    for k in range(d_sub):
        s0[0, 0, 0, k, k] = inv_sqrt_d
    s1 = torch.zeros((1, 1, d_sub, d_sub, chi_mid), dtype=torch.float32)
    for k0 in range(d_sub):
        for k1 in range(d_sub):
            s1[0, 0, k0, k1, k0 * d_sub + k1] = inv_sqrt_d
    s2 = torch.zeros((1, 1, chi_mid, d_sub, d_sub), dtype=torch.float32)
    for k0 in range(d_sub):
        for k1 in range(d_sub):
            s2[0, 0, k0 * d_sub + k1, k0, k1] = 1.0
    s3 = torch.zeros((1, 1, d_sub, d_sub, 1), dtype=torch.float32)
    for k1 in range(d_sub):
        s3[0, 0, k1, k1, 0] = 1.0
    sites_re = [s0, s1, s2, s3]
    sites_im = [torch.zeros_like(s) for s in sites_re]
    return sites_re, sites_im


def test_auditor_mutual_info_gram_parity_and_four_quadrant_separation() -> None:
    """Verify `compute_pair_mutual_info_gram` matches dense `eigvalsh` `< 1e-5` and classifies Q1–Q4 cleanly."""
    torch.manual_seed(307)
    d_sub, chi = 4, 4

    # 1. Parity between chi^2 x chi^2 Gram duality and exact dense 4-site MPS partial-trace eigvalsh
    pr, pi = _make_unit_kets((2, 3, 4, d_sub), seed=308)
    mps_init = from_product_registers(pr, pi, bond_dim=chi)
    tebd = TEBDBrickworkLayer(
        TEBDBrickworkConfig(num_registers=4, subspace_dim=d_sub, bond_dim=chi, unitary_mode="cayley", pair_chunk_size=4)
    )
    sites_re, sites_im, _ = tebd(mps_init.sites_re, mps_init.sites_im)
    mi_gram, frac_gram = compute_pair_mutual_info_gram(sites_re, sites_im)
    mi_dense, frac_dense = _dense_mps_pair_mutual_info_ref(sites_re, sites_im)
    assert abs(mi_gram - mi_dense) < GRAM_MI_PARITY_ATOL, f"MI Gram {mi_gram} vs dense {mi_dense}"
    assert abs(frac_gram - frac_dense) < GRAM_MI_PARITY_ATOL, f"Frac Gram {frac_gram} vs dense {frac_dense}"

    # Also check direct compute_bipartite_entropy_from_gram vs dense d_sub^2 x d_sub^2 eigvalsh(Psi_AB @ Psi_AB^H)
    raw_r = torch.randn((6, d_sub * d_sub, chi), dtype=torch.float32)
    raw_i = torch.randn((6, d_sub * d_sub, chi), dtype=torch.float32)
    s_gram = compute_bipartite_entropy_from_gram(raw_r, raw_i)
    psi_c = raw_r.to(torch.float64) + 1j * raw_i.to(torch.float64)
    psi_c = psi_c / psi_c.abs().square().sum(dim=(-2, -1), keepdim=True).sqrt()
    ev_dense = torch.linalg.eigvalsh(psi_c @ psi_c.mH).real.clamp(min=0.0)
    safe_dense = torch.where(ev_dense > ENTROPY_LOG_EPS, ev_dense, torch.ones_like(ev_dense))
    s_dense = torch.where(ev_dense > ENTROPY_LOG_EPS, -ev_dense * safe_dense.log(), torch.zeros_like(ev_dense)).sum(dim=-1)
    assert float((s_gram.to(torch.float64) - s_dense).abs().max().item()) < GRAM_MI_PARITY_ATOL

    # 2. Q1: Factorized pure product state
    q1_mps = from_product_registers(pr, pi, bond_dim=chi)
    q1_pur_r, q1_pur_i = to_single_site_purifications(q1_mps.sites_re, q1_mps.sites_im)
    q1_pur, _ = compute_marginal_purity_and_entropy(q1_pur_r, q1_pur_i)
    _, q1_chi, q1_sat = compute_tebd_bond_metrics(
        torch.tensor([[[1.0], [0.0], [0.0], [0.0]]], dtype=torch.float32),
        torch.zeros((1, 4, 1), dtype=torch.float32),
    )
    _, q1_frac = compute_pair_mutual_info_gram(q1_mps.sites_re, q1_mps.sites_im)
    assert q1_pur > 0.95 and abs(q1_chi - 1.0) < 1e-4 and q1_frac < 0.15
    assert classify_entanglement_quadrant(q1_pur, q1_chi, q1_sat, q1_frac, 0.0, d_sub).startswith("Q1")

    # 3. Q2: Maximally mixed independent marginals (rho_0 = I/4, rho_1 = I/4, I(0:1) = 0)
    q2_re, q2_im = _build_two_bell_decoherent_mps(d_sub)
    q2_pur_r, q2_pur_i = to_single_site_purifications(q2_re, q2_im)
    q2_pur, _ = compute_marginal_purity_and_entropy(q2_pur_r, q2_pur_i)
    _, q2_frac = compute_pair_mutual_info_gram(q2_re, q2_im, pair_indices=[(0, 1)])
    assert abs(q2_pur - 1.0 / d_sub) < 1e-4 and q2_frac < 0.25
    assert classify_entanglement_quadrant(q2_pur, 1.8, 0.5, q2_frac, 0.0, d_sub).startswith("Q2")

    # 4. Q3: Volume-law barren plateau (Haar/Ginibre random 16x16 MPS bond truncated to chi=4)
    gin_r = torch.randn((8, 16, 16), dtype=torch.float32)
    gin_i = torch.randn((8, 16, 16), dtype=torch.float32)
    _, _, q3_b_r, q3_b_i = mgs2_truncated_schmidt_split(gin_r, gin_i, chi=4, iters=4)
    _, q3_chi, q3_sat = compute_tebd_bond_metrics(q3_b_r, q3_b_i)
    assert q3_sat > 0.90, f"Expected Haar/Ginibre saturation > 0.90, got {q3_sat:.4f}"
    assert classify_entanglement_quadrant(0.45, q3_chi, q3_sat, 0.40, 0.10, d_sub).startswith("Q3")

    # 5. Q4: Controlled entangled MPS + non-commuting Householder context gates
    schmidt_p = torch.tensor([0.68, 0.22, 0.08, 0.02], dtype=torch.float32)
    schmidt_w = schmidt_p.sqrt()
    u_a_r, u_a_i = _make_qr_unitary(d_sub, seed=501)
    u_b_r, u_b_i = _make_qr_unitary(d_sub, seed=502)
    # 2-site entangled MPS with exact Schmidt spectrum schmidt_p
    a0_r = (u_a_r * schmidt_w.unsqueeze(0)).reshape(1, 1, 1, d_sub, chi)
    a0_i = (u_a_i * schmidt_w.unsqueeze(0)).reshape(1, 1, 1, d_sub, chi)
    a1_r = u_b_r.t().reshape(1, 1, chi, d_sub, 1)
    a1_i = u_b_i.t().reshape(1, 1, chi, d_sub, 1)
    q4_sites_r = [a0_r, a1_r]
    q4_sites_i = [a0_i, a1_i]
    q4_pur_r, q4_pur_i = to_single_site_purifications(q4_sites_r, q4_sites_i)
    q4_pur, _ = compute_marginal_purity_and_entropy(q4_pur_r, q4_pur_i)
    _, q4_chi, q4_sat = compute_tebd_bond_metrics(torch.diag(schmidt_w).unsqueeze(0), torch.zeros((1, chi, chi)))
    _, q4_frac = compute_pair_mutual_info_gram(q4_sites_r, q4_sites_i)

    ent = Axis2HouseholderEntangler(Axis2HouseholderConfig(num_heads=2, head_dim=4, top_k=3, query_chunk_size=4))
    hp_r, hp_i = _make_unit_kets((1, 2, 16, 4), seed=601)
    hq_r, hq_i = _make_unit_kets((1, 2, 16, 4), seed=602)
    hk_r, hk_i = _make_unit_kets((1, 2, 16, 4), seed=603)
    q4_nc = compute_axis2_noncommutativity(ent, hp_r, hp_i, hq_r, hq_i, hk_r, hk_i)

    assert (1.0 / d_sub + 0.02) < q4_pur < 0.95
    assert q4_chi > 1.15 and q4_sat <= 0.90 and q4_frac >= 0.30 and q4_nc > MIN_AXIS2_NONCOMMUTATIVITY
    assert classify_entanglement_quadrant(q4_pur, q4_chi, q4_sat, q4_frac, q4_nc, d_sub).startswith("Q4")
