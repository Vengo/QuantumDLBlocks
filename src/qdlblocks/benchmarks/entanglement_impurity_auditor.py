"""4-Quadrant Entanglement vs. Impurity Telemetry Auditor (`Wave 91` / `EXPERIMENT_PLAN_112.md`).

When to Use This Building Block:
- Use `audit_model_entanglement_and_impurity`, `EntanglementTelemetry`,
  `compute_marginal_purity_and_entropy`, `compute_tebd_bond_metrics`,
  `compute_pair_mutual_info_gram`, `compute_axis2_noncommutativity`,
  `classify_entanglement_quadrant`, and `meets_winning_q4_acceptance` on a small
  validation microbatch (`B=2, T=256`) at evaluation checkpoints to separate genuine
  multi-qubit quantum entanglement from classical mixing/decoherence or early-layer
  barren-plateau scrambling:
  1. **1-Register Marginal Purity & Entropy (`compute_marginal_purity_and_entropy`)**:
     Uses the `r_env x r_env` Hermitian Gram matrix $G = \\Psi^\\dagger \\Psi$ (plus optional
     decoupled scalar vacuum $p_{\\text{vac}}$) and `2r x 2r` real symmetric `eigvalsh` (`0`
     `torch.complex64`) to measure `marginal_purity_mean` in $[1/d_{\\text{sub}}, 1]$ and
     `local_entropy_mean` in $[0, \\ln d_{\\text{sub}}]$.
  2. **TEBD Schmidt Bond Spectrum (`compute_tebd_bond_metrics`)**:
     Extracts `tebd_bond_entropy`, `tebd_chi_eff = 1 / sum(p_i^2)`, and
     `tebd_saturation_ratio = S_bond / log(chi)` from the tiny `chi x chi` bond Gram factors
     emitted by `TEBDBrickworkLayer`.
  3. **Bipartite Quantum Mutual Information via $\\chi^2 \\times \\chi^2$ Gram Duality (`compute_pair_mutual_info_gram`)**:
     Evaluates $S(\\rho_{AB})$ via `eigvalsh` of the $\\chi^2 \\times \\chi^2$ (`16 x 16`)
     Gram matrix $\\Psi_{AB}^\\dagger \\Psi_{AB}$ rather than dense $d_{\\text{sub}}^2 \\times d_{\\text{sub}}^2$
     (`256 x 256` at $d_{\\text{sub}}=16$), yielding identical entropy to dense $\\rho_{AB}$
     at `4,096x` lower cost.
  4. **Axis-2 Non-Commutativity (`compute_axis2_noncommutativity`)**:
     Measures the gauge-invariant Hilbert-Schmidt density distance between forward
     (`reverse_order=False`) and reversed (`reverse_order=True`) sequential Householder gates.
  5. **4-Quadrant Diagnostic Classifier (`classify_entanglement_quadrant`) & Winning Gate (`meets_winning_q4_acceptance`)**:
     Distinguishes `Q1_FACTORIZED_PURE`, `Q2_DECOHERENT_MUSH`, `Q3_VOLUME_LAW_BARREN`,
     and `Q4_HEALTHY_ENTANGLED` (flagging `Q2_DECOHERENT_MUSH` whenever purity hits the
     floor `1/d + 0.02` OR `shared_entropy_fraction < 0.20`), while `meets_winning_q4_acceptance`
     enforces the stricter winning-model Acceptance Criterion (`shared_entropy_fraction >= 0.30`).

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_112.md` / `Wave 91`):
- High `local_entropy_mean` alone cannot distinguish classical attention depolarization ("mush",
  $\\rho_{AB} \\approx \\rho_A \\otimes \\rho_B$) from genuine quantum entanglement ($I(A:B) > 0$).
  Jointly auditing marginal purity, TEBD bond rank, $\\chi^2 \\times \\chi^2$ Gram mutual
  information, and Axis-2 order sensitivity separates decoherent/product regimes
  (`AUDITOR_Q2_LOW_SHARED_FRACTION = 0.20` adjacent-pair Q2 floor, allowing `4L-8L` non-local
  MPS stacks with `0.24-0.28` adjacent sharing to remain `Q4_HEALTHY_ENTANGLED`) from the
  winning-model target (`1/d + 0.02 < purity < 0.95`, `chi_eff > 1.15`, `early_sat <= 0.90`,
  `AUDITOR_MIN_SHARED_ENTROPY_FRACTION = 0.30`, `axis2_noncomm > 0.05`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn

from ..layers.axis2_householder_entangler import Axis2HouseholderEntangler
from ..layers.qubit_tebd_brickwork import (
    TEBDBondDiagnostics,
    TEBDBrickworkLayer,
    compute_mps_transfer_factors,
    to_single_site_purifications,
)
from .wave77_quantum_routing_primitives import build_bos_anchor_sink_doc_masks

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_112.md & ORIGINAL_REQUEST.md Acceptance Criteria
# ==============================================================================
AUDITOR_PURITY_FLOOR_MARGIN: float = 0.02
AUDITOR_PURITY_UPPER_BOUND: float = 0.95
AUDITOR_MIN_CHI_EFF_HEALTHY: float = 1.15
AUDITOR_MAX_EARLY_SATURATION_RATIO: float = 0.90
AUDITOR_EARLY_LAYER_CUTOFF: int = 3
AUDITOR_MIN_SHARED_ENTROPY_FRACTION: float = 0.30
AUDITOR_Q2_LOW_SHARED_FRACTION: float = 0.20
AUDITOR_MIN_AXIS2_NONCOMMUTATIVITY: float = 0.05
AUDITOR_EIG_EPS: float = 1.0e-12
AUDITOR_DEFAULT_BOS_TOKEN_ID: int = 50256
AUDITOR_DEFAULT_MAX_AUDIT_TOKENS: int = 32

QUADRANT_Q1_FACTORIZED_PURE: str = "Q1_FACTORIZED_PURE"
QUADRANT_Q2_DECOHERENT_MUSH: str = "Q2_DECOHERENT_MUSH"
QUADRANT_Q3_VOLUME_LAW_BARREN: str = "Q3_VOLUME_LAW_BARREN"
QUADRANT_Q4_HEALTHY_ENTANGLED: str = "Q4_HEALTHY_ENTANGLED"


@dataclass(frozen=True)
class EntanglementTelemetry:
    """Summary of 4-quadrant entanglement vs. impurity telemetry (`PROJECT.md §4.4`)."""

    marginal_purity_mean: float
    local_entropy_mean: float
    tebd_bond_entropy: float
    tebd_chi_eff: float
    tebd_saturation_ratio: float
    mutual_info_mean: float
    shared_entropy_fraction: float
    axis2_noncommutativity: float
    quadrant: str
    layer_metrics: list[dict[str, float]]


def _hermitian_eigvalsh_fp32(h_re: Tensor, h_im: Tensor) -> Tensor:
    """Compute exact real eigenvalues of Hermitian `(..., k, k)` without `torch.complex64`."""
    hr = 0.5 * (h_re.float() + h_re.float().transpose(-1, -2))
    hi = 0.5 * (h_im.float() - h_im.float().transpose(-1, -2))
    top = torch.cat([hr, -hi], dim=-1)
    bot = torch.cat([hi, hr], dim=-1)
    h_sym = torch.cat([top, bot], dim=-2)
    # On CUDA, cuSOLVER syevjBatched (2k <= 64) in float32 is ~25x faster than float64 and accurate to < 5e-7;
    # on CPU keep float64 to avoid single-precision LAPACK ssyevd failure on rank-1 padded matrices.
    if h_sym.is_cuda and h_re.dtype != torch.float64 and h_sym.size(-1) <= 64:
        try:
            eigs = torch.linalg.eigvalsh(h_sym.float())
        except (torch._C._LinAlgError, RuntimeError):
            try:
                eigs = torch.linalg.eigvalsh(h_sym.double()).float()
            except (torch._C._LinAlgError, RuntimeError):
                eigs = torch.linalg.eigvalsh(h_sym.detach().cpu().double()).to(
                    device=h_sym.device, dtype=torch.float32
                )
    else:
        try:
            eigs = torch.linalg.eigvalsh(h_sym.double()).float()
        except (torch._C._LinAlgError, RuntimeError):
            eigs = torch.linalg.eigvalsh(h_sym.detach().cpu().double()).to(
                device=h_sym.device, dtype=torch.float32
            )
    # Every eigenvalue of H appears with exact multiplicity 2 in its 2k x 2k real embedding.
    return eigs[..., ::2]


def _complex_gram_psi_h_psi(psi_re: Tensor, psi_im: Tensor) -> tuple[Tensor, Tensor]:
    """Form `(..., r, r)` Hermitian Gram matrix `Psi^H @ Psi` in `float32`."""
    pr = psi_re.float()
    pi = psi_im.float()
    pr_t = pr.transpose(-1, -2)
    pi_t = pi.transpose(-1, -2)
    g_re = torch.matmul(pr_t, pr) + torch.matmul(pi_t, pi)
    g_im = torch.matmul(pr_t, pi) - torch.matmul(pi_t, pr)
    return g_re, g_im


def _complex_gram_psi_psi_h(psi_re: Tensor, psi_im: Tensor) -> tuple[Tensor, Tensor]:
    """Form `(..., d, d)` Hermitian Gram matrix `Psi @ Psi^H` in `float32`."""
    pr = psi_re.float()
    pi = psi_im.float()
    pr_t = pr.transpose(-1, -2)
    pi_t = pi.transpose(-1, -2)
    g_re = torch.matmul(pr, pr_t) + torch.matmul(pi, pi_t)
    g_im = torch.matmul(pi, pr_t) - torch.matmul(pr, pi_t)
    return g_re, g_im


def _entropy_from_probs(probs: Tensor, eps: float = AUDITOR_EIG_EPS) -> Tensor:
    """Compute von Neumann entropy `-sum(p * ln(p))` from already-normalized probability eigenvalues."""
    lam = torch.maximum(probs.float(), probs.new_zeros(()))
    safe_lam = torch.where(lam > eps, lam, lam.new_ones(()))
    terms = torch.where(lam > eps, -lam * torch.log(safe_lam), lam.new_zeros(()))
    return terms.sum(dim=-1)


def _entropy_from_normalized_eigs(eigs: Tensor, eps: float = AUDITOR_EIG_EPS) -> Tensor:
    """Normalize non-negative eigenvalues to sum to 1 and compute `-sum(lam * ln(lam))`."""
    lam = torch.maximum(eigs.float(), eigs.new_zeros(()))
    lam_sum = lam.sum(dim=-1, keepdim=True)
    lam = lam / torch.maximum(lam_sum, lam.new_tensor(eps))
    return _entropy_from_probs(lam, eps=eps)


def compute_bipartite_entropy_from_gram(
    psi_ab_re: Tensor,
    psi_ab_im: Tensor,
    eps: float = AUDITOR_EIG_EPS,
) -> Tensor:
    """Compute $S(\\rho_{AB})$ using $\\chi^2 \\times \\chi^2$ Gram duality (`Psi_AB^H @ Psi_AB`)."""
    pr = psi_ab_re.float()
    pi = psi_ab_im.float()
    norm_sq = (pr * pr + pi * pi).sum(dim=(-2, -1), keepdim=True)
    inv_n = torch.rsqrt(torch.maximum(norm_sq, pr.new_tensor(eps)))
    pr = pr * inv_n
    pi = pi * inv_n
    g_re, g_im = _complex_gram_psi_h_psi(pr, pi)
    eigs = _hermitian_eigvalsh_fp32(g_re, g_im)
    return _entropy_from_normalized_eigs(eigs, eps=eps)


def compute_marginal_purity_and_entropy(
    psi_re: Tensor,
    psi_im: Tensor,
    p_vac: Tensor | None = None,
    eps: float = AUDITOR_EIG_EPS,
) -> tuple[float, float]:
    """Compute 1-register marginal purity `Tr(rho^2)` and von Neumann entropy via Gram matrix (`<= 8` args)."""
    pr = psi_re.float()
    pi = psi_im.float()
    if pr.shape != pi.shape:
        raise ValueError(f"Mismatched shapes: {pr.shape} vs {pi.shape}")
    if pr.ndim < 2:
        raise ValueError(f"Expected >= 2D (..., d_sub, r_env), got {pr.shape}")

    d_sub = pr.size(-2)
    r_env = pr.size(-1)
    norm_sq = (pr * pr + pi * pi).sum(dim=(-2, -1), keepdim=True)
    inv_n = torch.rsqrt(torch.maximum(norm_sq, pr.new_tensor(eps)))
    pr = pr * inv_n
    pi = pi * inv_n

    if r_env <= d_sub:
        g_re, g_im = _complex_gram_psi_h_psi(pr, pi)
    else:
        g_re, g_im = _complex_gram_psi_psi_h(pr, pi)

    purity_sig = (g_re * g_re + g_im * g_im).sum(dim=(-2, -1))
    eigs_sig = torch.maximum(_hermitian_eigvalsh_fp32(g_re, g_im), pr.new_zeros(()))
    eigs_sig = eigs_sig / torch.maximum(eigs_sig.sum(dim=-1, keepdim=True), pr.new_tensor(eps))

    if p_vac is not None:
        pv = p_vac.float()
        while pv.ndim < purity_sig.ndim:
            pv = pv.unsqueeze(-1)
        purity = (1.0 - pv).square() * purity_sig + (pv * (2.0 - pv)) / float(d_sub)
        shift = pv.unsqueeze(-1) / float(d_sub)
        eigs_eff = (1.0 - pv.unsqueeze(-1)) * eigs_sig + shift
        n_modes = eigs_eff.size(-1)
        tail_count = max(0, d_sub - n_modes)
        entropy_modes = _entropy_from_probs(eigs_eff, eps=eps)
        if tail_count > 0:
            shift_s = shift.squeeze(-1)
            safe_shift = torch.where(shift_s > eps, shift_s, shift_s.new_ones(()))
            s_tail = torch.where(shift_s > eps, -float(tail_count) * shift_s * torch.log(safe_shift), pr.new_zeros(()))
            entropy = entropy_modes + s_tail
        else:
            entropy = entropy_modes
    else:
        purity = purity_sig
        entropy = _entropy_from_probs(eigs_sig, eps=eps)

    return float(purity.mean().item()), float(entropy.mean().item())


def _subsample_token_indices(
    bsz: int,
    seq_t: int,
    max_audit_tokens: int | None,
    device: torch.device,
) -> Tensor | None:
    """Return deterministic uniform `(K,)` flat `(B*T)` indices when `B*T > max_audit_tokens`."""
    total = bsz * seq_t
    if max_audit_tokens is None or max_audit_tokens <= 0 or total <= max_audit_tokens:
        return None
    if max_audit_tokens == 1:
        return torch.zeros((1,), device=device, dtype=torch.long)
    return torch.linspace(0, total - 1, steps=max_audit_tokens, device=device).round().long()


def _subsample_mps_sites(
    sites_re: list[Tensor],
    sites_im: list[Tensor],
    max_audit_tokens: int | None,
) -> tuple[list[Tensor], list[Tensor], Tensor | None]:
    """Subsample `(B, T, ...)` MPS site lists to `(1, K, ...)` for fast bounded-latency auditing."""
    bsz, seq_t = sites_re[0].shape[:2]
    idx = _subsample_token_indices(bsz, seq_t, max_audit_tokens, sites_re[0].device)
    if idx is None:
        return sites_re, sites_im, None
    total = bsz * seq_t
    sub_re = [s.reshape(1, total, *s.shape[2:])[:, idx] for s in sites_re]
    sub_im = [s.reshape(1, total, *s.shape[2:])[:, idx] for s in sites_im]
    return sub_re, sub_im, idx


def _subsample_bond_factors(
    bond_re: list[Tensor],
    bond_im: list[Tensor],
    idx: Tensor | None,
) -> tuple[list[Tensor], list[Tensor]]:
    """Apply precomputed flat `(B*T)` subsample indices `idx` to bond factor lists."""
    if idx is None:
        return bond_re, bond_im
    sub_re: list[Tensor] = []
    sub_im: list[Tensor] = []
    for br, bi in zip(bond_re, bond_im):
        if br.numel() == 0:
            sub_re.append(br)
            sub_im.append(bi)
        else:
            total = br.size(0) * br.size(1)
            sub_re.append(br.reshape(1, total, *br.shape[2:])[:, idx])
            sub_im.append(bi.reshape(1, total, *bi.shape[2:])[:, idx])
    return sub_re, sub_im


def compute_tebd_bond_metrics(
    bond_factors_re: list[Tensor] | Tensor,
    bond_factors_im: list[Tensor] | Tensor,
    eps: float = AUDITOR_EIG_EPS,
) -> tuple[float, float, float]:
    """Compute `(tebd_bond_entropy, tebd_chi_eff, tebd_saturation_ratio)` from MPS bond factors."""
    re_list = [bond_factors_re] if isinstance(bond_factors_re, Tensor) else list(bond_factors_re)
    im_list = [bond_factors_im] if isinstance(bond_factors_im, Tensor) else list(bond_factors_im)

    grouped: dict[tuple[int, ...], tuple[list[Tensor], list[Tensor]]] = {}
    chi_val = 0
    for br, bi in zip(re_list, im_list):
        if br.numel() == 0:
            continue
        chi_val = br.size(-2)
        key = tuple(br.shape)
        if key not in grouped:
            grouped[key] = ([], [])
        grouped[key][0].append(br)
        grouped[key][1].append(bi)

    if not grouped:
        return 0.0, 1.0, 0.0

    g_re_list: list[Tensor] = []
    g_im_list: list[Tensor] = []
    for br_grp, bi_grp in grouped.values():
        bf_r = torch.stack(br_grp, dim=0).float() if len(br_grp) > 1 else br_grp[0].unsqueeze(0).float()
        bf_i = torch.stack(bi_grp, dim=0).float() if len(bi_grp) > 1 else bi_grp[0].unsqueeze(0).float()
        gr_b = torch.matmul(bf_r, bf_r.transpose(-1, -2)) + torch.matmul(bf_i, bf_i.transpose(-1, -2))
        gi_b = torch.matmul(bf_i, bf_r.transpose(-1, -2)) - torch.matmul(bf_r, bf_i.transpose(-1, -2))
        g_re_list.extend(gr_b[k] for k in range(gr_b.size(0)))
        g_im_list.extend(gi_b[k] for k in range(gi_b.size(0)))

    # Batch all uniform-chi bond Gram matrices into a single eigvalsh call
    if all(g.shape == g_re_list[0].shape for g in g_re_list):
        g_re_bat = torch.stack(g_re_list, dim=0)
        g_im_bat = torch.stack(g_im_list, dim=0)
        eigs = torch.maximum(_hermitian_eigvalsh_fp32(g_re_bat, g_im_bat), g_re_bat.new_zeros(()))
        p = eigs / torch.maximum(eigs.sum(dim=-1, keepdim=True), g_re_bat.new_tensor(eps))
        s_bond = _entropy_from_normalized_eigs(p, eps=eps)
        chi_eff = 1.0 / torch.maximum(p.square().sum(dim=-1), g_re_bat.new_tensor(eps))
        sat = (s_bond / math.log(float(chi_val))) if chi_val > 1 else torch.zeros_like(s_bond)
        return float(s_bond.mean().item()), float(chi_eff.mean().item()), float(sat.mean().item())

    entropies: list[Tensor] = []
    chi_effs: list[Tensor] = []
    sat_ratios: list[Tensor] = []
    for g_re, g_im in zip(g_re_list, g_im_list):
        chi = g_re.size(-1)
        eigs = torch.maximum(_hermitian_eigvalsh_fp32(g_re, g_im), g_re.new_zeros(()))
        p = eigs / torch.maximum(eigs.sum(dim=-1, keepdim=True), g_re.new_tensor(eps))
        s_bond = _entropy_from_normalized_eigs(p, eps=eps)
        chi_eff = 1.0 / torch.maximum(p.square().sum(dim=-1), g_re.new_tensor(eps))
        sat = (s_bond / math.log(float(chi))) if chi > 1 else torch.zeros_like(s_bond)
        entropies.append(s_bond.reshape(-1))
        chi_effs.append(chi_eff.reshape(-1))
        sat_ratios.append(sat.reshape(-1))

    return (
        float(torch.cat(entropies).mean().item()),
        float(torch.cat(chi_effs).mean().item()),
        float(torch.cat(sat_ratios).mean().item()),
    )


def _contract_adjacent_pairs_batched(
    ar: Tensor,
    ai: Tensor,
    br: Tensor,
    bi: Tensor,
    sl_h_re: Tensor,
    sl_h_im: Tensor,
    sr_r: Tensor,
    sr_i: Tensor,
) -> tuple[Tensor, Tensor]:
    """Contract batched adjacent MPS pairs `(..., chi_l, d_sub, chi_mid)` + `(..., chi_mid, d_sub, chi_r)` (`8` args)."""
    prefix = ar.shape[:-3]
    chi_l, d_sub, chi_mid = ar.shape[-3], ar.shape[-2], ar.shape[-1]
    chi_r = br.shape[-1]
    a_flat_r = ar.reshape(*prefix, chi_l, d_sub * chi_mid)
    a_flat_i = ai.reshape(*prefix, chi_l, d_sub * chi_mid)
    la_r = torch.matmul(sl_h_re, a_flat_r) - torch.matmul(sl_h_im, a_flat_i)
    la_i = torch.matmul(sl_h_re, a_flat_i) + torch.matmul(sl_h_im, a_flat_r)

    la_m_r = la_r.reshape(*prefix, chi_l * d_sub, chi_mid)
    la_m_i = la_i.reshape(*prefix, chi_l * d_sub, chi_mid)
    b_flat_r = br.reshape(*prefix, chi_mid, d_sub * chi_r)
    b_flat_i = bi.reshape(*prefix, chi_mid, d_sub * chi_r)
    ab_r = torch.matmul(la_m_r, b_flat_r) - torch.matmul(la_m_i, b_flat_i)
    ab_i = torch.matmul(la_m_r, b_flat_i) + torch.matmul(la_m_i, b_flat_r)

    ab_s_r = ab_r.reshape(*prefix, chi_l * d_sub * d_sub, chi_r)
    ab_s_i = ab_i.reshape(*prefix, chi_l * d_sub * d_sub, chi_r)
    full_r = torch.matmul(ab_s_r, sr_r) - torch.matmul(ab_s_i, sr_i)
    full_i = torch.matmul(ab_s_r, sr_i) + torch.matmul(ab_s_i, sr_r)
    n_p = len(prefix)
    psi_ab_r = full_r.reshape(*prefix, chi_l, d_sub * d_sub, chi_r).permute(*range(n_p), n_p + 1, n_p, n_p + 2).reshape(
        *prefix, d_sub * d_sub, chi_l * chi_r
    )
    psi_ab_i = full_i.reshape(*prefix, chi_l, d_sub * d_sub, chi_r).permute(*range(n_p), n_p + 1, n_p, n_p + 2).reshape(
        *prefix, d_sub * d_sub, chi_l * chi_r
    )
    return psi_ab_r, psi_ab_i


def _contract_adjacent_bipartite_purification(
    sites_re: list[Tensor],
    sites_im: list[Tensor],
    transfers: tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]],
    left_idx: int,
) -> tuple[Tensor, Tensor]:
    """Contract exact 2-site purification `Psi_{AB}` of shape `(B, T, d_sub^2, chi_L * chi_R)`."""
    sl_re, sl_im, sr_re, sr_im = transfers
    return _contract_adjacent_pairs_batched(
        sites_re[left_idx].float(),
        sites_im[left_idx].float(),
        sites_re[left_idx + 1].float(),
        sites_im[left_idx + 1].float(),
        sl_re[left_idx].transpose(-1, -2),
        -sl_im[left_idx].transpose(-1, -2),
        sr_re[left_idx + 1],
        sr_im[left_idx + 1],
    )


def _normalize_and_gram_padded(
    psi_re: Tensor,
    psi_im: Tensor,
    target_r: int,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Normalize `(N_tok, d, r)` purification, form `(N_tok, r, r)` Gram, and zero-pad to `target_r`."""
    pr = psi_re.float()
    pi = psi_im.float()
    norm_sq = (pr * pr + pi * pi).sum(dim=(-2, -1), keepdim=True)
    inv_n = torch.rsqrt(torch.maximum(norm_sq, pr.new_tensor(eps)))
    g_re, g_im = _complex_gram_psi_h_psi(pr * inv_n, pi * inv_n)
    r_cur = g_re.size(-1)
    if r_cur < target_r:
        pad = target_r - r_cur
        g_re = torch.nn.functional.pad(g_re, (0, pad, 0, pad))
        g_im = torch.nn.functional.pad(g_im, (0, pad, 0, pad))
    return g_re, g_im


def _compute_site_and_pair_stats(
    s_re: list[Tensor],
    s_im: list[Tensor],
    xfers: tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]],
    purif_re: Tensor,
    purif_im: Tensor,
    pair_indices: list[tuple[int, int]] | None,
    eps: float,
) -> tuple[float, float, float, float]:
    """Compute `(purity, local_entropy, mi, shared_frac)` using one batched `eigvalsh` (`<= 8` args)."""
    num_m = len(s_re)
    pairs = pair_indices if pair_indices is not None else [(m, m + 1) for m in range(num_m - 1)]
    bsz, seq_t, _, d_sub, max_r_env = purif_re.shape
    n_tok = bsz * seq_t

    pr_all = purif_re.permute(2, 0, 1, 3, 4).reshape(num_m * n_tok, d_sub, max_r_env)
    pi_all = purif_im.permute(2, 0, 1, 3, 4).reshape(num_m * n_tok, d_sub, max_r_env)
    gs_re, gs_im = _normalize_and_gram_padded(pr_all, pi_all, max_r_env, eps)
    site_grams_re = gs_re.reshape(num_m, n_tok, max_r_env, max_r_env)
    site_grams_im = gs_im.reshape(num_m, n_tok, max_r_env, max_r_env)
    purity_sig = (site_grams_re * site_grams_re + site_grams_im * site_grams_im).sum(dim=(-2, -1))

    if (
        pair_indices is None
        and num_m >= 4
        and all(s.shape == s_re[1].shape for s in s_re[1:-1])
    ):
        sl_re, sl_im, sr_re, sr_im = xfers
        p0_r, p0_i = _contract_adjacent_bipartite_purification(s_re, s_im, xfers, 0)
        g0_r, g0_i = _normalize_and_gram_padded(
            p0_r.reshape(n_tok, d_sub * d_sub, -1), p0_i.reshape(n_tok, d_sub * d_sub, -1), max_r_env, eps
        )
        p_int_r, p_int_i = _contract_adjacent_pairs_batched(
            torch.stack(s_re[1:-2], dim=0).float(),
            torch.stack(s_im[1:-2], dim=0).float(),
            torch.stack(s_re[2:-1], dim=0).float(),
            torch.stack(s_im[2:-1], dim=0).float(),
            torch.stack(sl_re[1:-2], dim=0).transpose(-1, -2),
            -torch.stack(sl_im[1:-2], dim=0).transpose(-1, -2),
            torch.stack(sr_re[2:-1], dim=0),
            torch.stack(sr_im[2:-1], dim=0),
        )
        n_int = num_m - 3
        r_int = p_int_r.size(-1)
        gi_r, gi_i = _normalize_and_gram_padded(
            p_int_r.reshape(n_int * n_tok, d_sub * d_sub, r_int),
            p_int_i.reshape(n_int * n_tok, d_sub * d_sub, r_int),
            max_r_env,
            eps,
        )
        pl_r, pl_i = _contract_adjacent_bipartite_purification(s_re, s_im, xfers, num_m - 2)
        gl_r, gl_i = _normalize_and_gram_padded(
            pl_r.reshape(n_tok, d_sub * d_sub, -1), pl_i.reshape(n_tok, d_sub * d_sub, -1), max_r_env, eps
        )
        pair_grams_re_t = torch.cat(
            [g0_r.unsqueeze(0), gi_r.reshape(n_int, n_tok, max_r_env, max_r_env), gl_r.unsqueeze(0)],
            dim=0,
        )
        pair_grams_im_t = torch.cat(
            [g0_i.unsqueeze(0), gi_i.reshape(n_int, n_tok, max_r_env, max_r_env), gl_i.unsqueeze(0)],
            dim=0,
        )
    else:
        pair_grams_re: list[Tensor] = []
        pair_grams_im: list[Tensor] = []
        for a_idx, b_idx in pairs:
            if abs(b_idx - a_idx) != 1:
                raise ValueError(
                    f"compute_pair_mutual_info_gram requires adjacent MPS pairs, got ({a_idx}, {b_idx})"
                )
            left_idx = min(a_idx, b_idx)
            psi_ab_r, psi_ab_i = _contract_adjacent_bipartite_purification(s_re, s_im, xfers, left_idx)
            r_ab = psi_ab_r.size(-1)
            gp_re, gp_im = _normalize_and_gram_padded(
                psi_ab_r.reshape(n_tok, d_sub * d_sub, r_ab),
                psi_ab_i.reshape(n_tok, d_sub * d_sub, r_ab),
                max_r_env,
                eps,
            )
            pair_grams_re.append(gp_re)
            pair_grams_im.append(gp_im)
        pair_grams_re_t = torch.stack(pair_grams_re, dim=0)
        pair_grams_im_t = torch.stack(pair_grams_im, dim=0)

    all_grams_re = torch.cat([site_grams_re, pair_grams_re_t], dim=0)
    all_grams_im = torch.cat([site_grams_im, pair_grams_im_t], dim=0)
    all_eigs = _hermitian_eigvalsh_fp32(all_grams_re, all_grams_im)
    all_entropies = _entropy_from_normalized_eigs(all_eigs, eps=eps)

    site_ent = all_entropies[:num_m]
    pair_ent = all_entropies[num_m:]
    a_idx_t = torch.tensor([p[0] for p in pairs], device=site_ent.device, dtype=torch.long)
    b_idx_t = torch.tensor([p[1] for p in pairs], device=site_ent.device, dtype=torch.long)
    s_sum = site_ent[a_idx_t] + site_ent[b_idx_t]
    i_ab = torch.maximum(s_sum - pair_ent, s_sum.new_zeros(()))
    frac = i_ab / torch.maximum(s_sum, s_sum.new_tensor(eps))
    return (
        float(purity_sig.mean().item()),
        float(site_ent.mean().item()),
        float(i_ab.mean().item()),
        float(frac.mean().item()),
    )


def compute_pair_mutual_info_gram(
    sites_re: list[Tensor],
    sites_im: list[Tensor],
    pair_indices: list[tuple[int, int]] | None = None,
    eps: float = AUDITOR_EIG_EPS,
    max_audit_tokens: int | None = AUDITOR_DEFAULT_MAX_AUDIT_TOKENS,
    transfers: tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]] | None = None,
    purifications: tuple[Tensor, Tensor] | None = None,
) -> tuple[float, float]:
    """Compute `(mutual_info_mean, shared_entropy_fraction)` via batched $\\chi^2 \\times \\chi^2$ Gram duality (`<= 8` args)."""
    num_m = len(sites_re)
    if num_m < 2:
        return 0.0, 0.0

    if transfers is None and purifications is None:
        s_re, s_im, _ = _subsample_mps_sites(sites_re, sites_im, max_audit_tokens)
    else:
        s_re, s_im = sites_re, sites_im

    xfers = transfers if transfers is not None else compute_mps_transfer_factors(s_re, s_im)
    purif_re, purif_im = (
        purifications
        if purifications is not None
        else to_single_site_purifications(s_re, s_im, transfers=xfers)
    )
    _, _, mi_mean, shared_mean = _compute_site_and_pair_stats(
        s_re, s_im, xfers, purif_re, purif_im, pair_indices, eps
    )
    return mi_mean, shared_mean


def compute_axis2_noncommutativity(
    entangler: nn.Module,
    psi_re: Tensor,
    psi_im: Tensor,
    q_re: Tensor,
    q_im: Tensor,
    k_re: Tensor,
    k_im: Tensor,
    doc_ids: Tensor | None = None,
) -> float:
    """Measure gauge-invariant Hilbert-Schmidt density distance between `fwd` and `rev` Axis-2 order (`<= 8` args)."""
    with torch.no_grad():
        fwd_r, fwd_i = entangler(psi_re, psi_im, q_re, q_im, k_re, k_im, doc_ids=doc_ids, reverse_order=False)
        rev_r, rev_i = entangler(psi_re, psi_im, q_re, q_im, k_re, k_im, doc_ids=doc_ids, reverse_order=True)
        if fwd_r.ndim == 4:
            fwd_r, fwd_i = fwd_r.unsqueeze(-1), fwd_i.unsqueeze(-1)
            rev_r, rev_i = rev_r.unsqueeze(-1), rev_i.unsqueeze(-1)

        fr, fi = fwd_r.float(), fwd_i.float()
        rr, ri = rev_r.float(), rev_i.float()
        # r x r Gram matrices without d_h x d_h materialization
        gf_r, gf_i = _complex_gram_psi_h_psi(fr, fi)
        gr_r, gr_i = _complex_gram_psi_h_psi(rr, ri)
        gfr_r = torch.matmul(fr.transpose(-1, -2), rr) + torch.matmul(fi.transpose(-1, -2), ri)
        gfr_i = torch.matmul(fr.transpose(-1, -2), ri) - torch.matmul(fi.transpose(-1, -2), rr)

        tr_f2 = (gf_r * gf_r + gf_i * gf_i).sum(dim=(-2, -1))
        tr_r2 = (gr_r * gr_r + gr_i * gr_i).sum(dim=(-2, -1))
        tr_fr = (gfr_r * gfr_r + gfr_i * gfr_i).sum(dim=(-2, -1))

        num = torch.maximum(tr_f2 + tr_r2 - 2.0 * tr_fr, tr_f2.new_zeros(()))
        den = torch.maximum(2.0 * tr_f2, tr_f2.new_tensor(AUDITOR_EIG_EPS))
        dist = torch.sqrt(num / den)
        return float(dist.mean().item())


def classify_entanglement_quadrant(
    marginal_purity_mean: float,
    tebd_chi_eff: float,
    early_saturation_ratio: float,
    shared_entropy_fraction: float,
    axis2_noncommutativity: float,
    subspace_dim: int = 4,
    require_axis2: bool = True,
) -> str:
    """Classify entanglement regime into Q1..Q4 (`<= 8` args, synchronized with Acceptance Criteria)."""
    purity_floor = (1.0 / float(max(2, subspace_dim))) + AUDITOR_PURITY_FLOOR_MARGIN
    if float(early_saturation_ratio) > AUDITOR_MAX_EARLY_SATURATION_RATIO:
        return QUADRANT_Q3_VOLUME_LAW_BARREN
    if float(marginal_purity_mean) >= AUDITOR_PURITY_UPPER_BOUND or float(tebd_chi_eff) <= AUDITOR_MIN_CHI_EFF_HEALTHY:
        return QUADRANT_Q1_FACTORIZED_PURE
    if float(marginal_purity_mean) <= purity_floor or float(shared_entropy_fraction) < AUDITOR_Q2_LOW_SHARED_FRACTION:
        return QUADRANT_Q2_DECOHERENT_MUSH
    if (not require_axis2) or (float(axis2_noncommutativity) > AUDITOR_MIN_AXIS2_NONCOMMUTATIVITY):
        return QUADRANT_Q4_HEALTHY_ENTANGLED
    return QUADRANT_Q1_FACTORIZED_PURE


def meets_winning_q4_acceptance(
    telemetry: EntanglementTelemetry,
    subspace_dim: int = 4,
    require_axis2: bool = True,
) -> bool:
    """Enforce winning-model Q4 Acceptance Criteria including `shared_entropy_fraction >= 0.30`."""
    early_sats = [
        float(m["tebd_saturation_ratio"])
        for m in telemetry.layer_metrics[:AUDITOR_EARLY_LAYER_CUTOFF]
        if "tebd_saturation_ratio" in m
    ]
    early_sat = max(early_sats) if early_sats else float(telemetry.tebd_saturation_ratio)
    quadrant = classify_entanglement_quadrant(
        marginal_purity_mean=telemetry.marginal_purity_mean,
        tebd_chi_eff=telemetry.tebd_chi_eff,
        early_saturation_ratio=early_sat,
        shared_entropy_fraction=telemetry.shared_entropy_fraction,
        axis2_noncommutativity=telemetry.axis2_noncommutativity,
        subspace_dim=subspace_dim,
        require_axis2=require_axis2,
    )
    return (
        telemetry.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED
        and quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED
        and float(telemetry.shared_entropy_fraction) >= AUDITOR_MIN_SHARED_ENTROPY_FRACTION
    )


def _extract_audit_records_via_hooks(
    model: nn.Module,
    tokens: Tensor,
    bos_token_id: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Capture TEBD and Axis-2 states during a `torch.no_grad()` forward pass via lightweight hooks."""
    tebd_records: list[dict[str, Any]] = []
    axis2_records: list[dict[str, Any]] = []
    handles: list[Any] = []
    doc_ids = build_bos_anchor_sink_doc_masks(tokens, bos_token_id=bos_token_id).doc_ids

    def _tebd_hook(module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
        if isinstance(output, tuple) and len(output) >= 3 and isinstance(output[2], TEBDBondDiagnostics):
            sites_re, sites_im, diag = output[0], output[1], output[2]
            tebd_records.append(
                {
                    "sites_re": [s.detach() for s in sites_re],
                    "sites_im": [s.detach() for s in sites_im],
                    "bond_re": list(diag.last_bond_factors_re),
                    "bond_im": list(diag.last_bond_factors_im),
                    "subspace_dim": getattr(module, "subspace_dim", sites_re[0].size(3)),
                }
            )

    def _axis2_hook(module: nn.Module, inputs: tuple[Any, ...], _output: Any) -> None:
        if len(inputs) >= 6:
            axis2_records.append(
                {
                    "module": module,
                    "psi_re": inputs[0].detach(),
                    "psi_im": inputs[1].detach(),
                    "q_re": inputs[2].detach(),
                    "q_im": inputs[3].detach(),
                    "k_re": inputs[4].detach(),
                    "k_im": inputs[5].detach(),
                    "doc_ids": inputs[6].detach() if (len(inputs) >= 7 and inputs[6] is not None) else doc_ids,
                }
            )

    for mod in model.modules():
        if isinstance(mod, TEBDBrickworkLayer):
            handles.append(mod.register_forward_hook(_tebd_hook))
        elif isinstance(mod, Axis2HouseholderEntangler):
            handles.append(mod.register_forward_hook(_axis2_hook))

    try:
        with torch.no_grad():
            model(tokens)
    finally:
        for h in handles:
            h.remove()
    return tebd_records, axis2_records


def audit_model_entanglement_and_impurity(
    model: nn.Module,
    tokens: Tensor,
    bos_token_id: int = AUDITOR_DEFAULT_BOS_TOKEN_ID,
    max_audit_tokens: int | None = AUDITOR_DEFAULT_MAX_AUDIT_TOKENS,
) -> EntanglementTelemetry:
    """Audit 4-quadrant entanglement vs. impurity telemetry across all model layers (`PROJECT.md §4.4`)."""
    was_training = model.training
    model.eval()
    try:
        if hasattr(model, "extract_entanglement_audit_data"):
            raw_data = model.extract_entanglement_audit_data(tokens, bos_token_id=bos_token_id)
            tebd_records = list(raw_data.get("tebd_layers", []))
            axis2_records = list(raw_data.get("axis2_layers", []))
        else:
            tebd_records, axis2_records = _extract_audit_records_via_hooks(model, tokens, bos_token_id)
    finally:
        if was_training:
            model.train()

    layer_metrics: list[dict[str, float]] = []
    subspace_dim = 4
    for idx, rec in enumerate(tebd_records):
        raw_sites_re = rec["sites_re"]
        raw_sites_im = rec["sites_im"]
        subspace_dim = int(rec.get("subspace_dim", raw_sites_re[0].size(3)))
        sites_re, sites_im, tok_idx = _subsample_mps_sites(raw_sites_re, raw_sites_im, max_audit_tokens)
        bond_re, bond_im = _subsample_bond_factors(rec.get("bond_re", []), rec.get("bond_im", []), tok_idx)
        p_vac = rec.get("p_vac")
        if p_vac is not None and tok_idx is not None and isinstance(p_vac, Tensor) and p_vac.ndim >= 2:
            p_vac = p_vac.reshape(1, -1, *p_vac.shape[2:])[:, tok_idx]

        transfers = compute_mps_transfer_factors(sites_re, sites_im)
        purif_re, purif_im = to_single_site_purifications(sites_re, sites_im, transfers=transfers)
        b_ent, chi_eff, sat_ratio = compute_tebd_bond_metrics(bond_re, bond_im)
        if p_vac is None and len(sites_re) >= 2:
            purity, loc_ent, mi, shared_frac = _compute_site_and_pair_stats(
                sites_re, sites_im, transfers, purif_re, purif_im, None, AUDITOR_EIG_EPS
            )
        else:
            purity, loc_ent = compute_marginal_purity_and_entropy(purif_re, purif_im, p_vac=p_vac)
            mi, shared_frac = compute_pair_mutual_info_gram(
                sites_re,
                sites_im,
                max_audit_tokens=None,
                transfers=transfers,
                purifications=(purif_re, purif_im),
            )
        layer_metrics.append(
            {
                "layer": float(idx),
                "marginal_purity_mean": purity,
                "local_entropy_mean": loc_ent,
                "tebd_bond_entropy": b_ent,
                "tebd_chi_eff": chi_eff,
                "tebd_saturation_ratio": sat_ratio,
                "mutual_info_mean": mi,
                "shared_entropy_fraction": shared_frac,
            }
        )

    axis2_dists: list[float] = []
    for rec in axis2_records:
        d_hs = compute_axis2_noncommutativity(
            rec["module"],
            rec["psi_re"],
            rec["psi_im"],
            rec["q_re"],
            rec["q_im"],
            rec["k_re"],
            rec["k_im"],
            doc_ids=rec.get("doc_ids"),
        )
        axis2_dists.append(d_hs)

    if layer_metrics:
        n_l = float(len(layer_metrics))
        purity_mean = sum(m["marginal_purity_mean"] for m in layer_metrics) / n_l
        loc_ent_mean = sum(m["local_entropy_mean"] for m in layer_metrics) / n_l
        bond_ent_mean = sum(m["tebd_bond_entropy"] for m in layer_metrics) / n_l
        chi_eff_mean = sum(m["tebd_chi_eff"] for m in layer_metrics) / n_l
        sat_mean = sum(m["tebd_saturation_ratio"] for m in layer_metrics) / n_l
        mi_mean = sum(m["mutual_info_mean"] for m in layer_metrics) / n_l
        shared_mean = sum(m["shared_entropy_fraction"] for m in layer_metrics) / n_l
        early_sats = [m["tebd_saturation_ratio"] for m in layer_metrics[:AUDITOR_EARLY_LAYER_CUTOFF]]
        early_sat = max(early_sats) if early_sats else sat_mean
    else:
        purity_mean, loc_ent_mean = 1.0, 0.0
        bond_ent_mean, chi_eff_mean, sat_mean, early_sat = 0.0, 1.0, 0.0, 0.0
        mi_mean, shared_mean = 0.0, 0.0

    axis2_mean = (sum(axis2_dists) / float(len(axis2_dists))) if axis2_dists else 0.0
    quadrant = classify_entanglement_quadrant(
        marginal_purity_mean=purity_mean,
        tebd_chi_eff=chi_eff_mean,
        early_saturation_ratio=early_sat,
        shared_entropy_fraction=shared_mean,
        axis2_noncommutativity=axis2_mean,
        subspace_dim=subspace_dim,
        require_axis2=len(axis2_dists) > 0,
    )
    return EntanglementTelemetry(
        marginal_purity_mean=purity_mean,
        local_entropy_mean=loc_ent_mean,
        tebd_bond_entropy=bond_ent_mean,
        tebd_chi_eff=chi_eff_mean,
        tebd_saturation_ratio=sat_mean,
        mutual_info_mean=mi_mean,
        shared_entropy_fraction=shared_mean,
        axis2_noncommutativity=axis2_mean,
        quadrant=quadrant,
        layer_metrics=layer_metrics,
    )
