r"""Wave 90 High-Depth Completely Quantum Language Model Primitives (`EXPERIMENT_PLAN_111.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 90` (`EXPERIMENT_PLAN_111.md`), obeying Rules 1–9 of `docs/SCRIPT_BEST_PRACTICES.md`
while leaving `Waves 40–89` 100% frozen (Rule 6):

1. **First-Principles Quantum Immunity to High-Depth (`24L`) `bfloat16` Mantissa Swamping**:
   - **Pure Complex Wavefunctions (`Q1` & `Q2`)**: $|\psi_t^{(\ell)}\rangle \in \mathbb{S}_{\mathbb{C}}^{d-1}$
     evolved via Joint-Complex $U(d)$ `StiefelMuon` Polar Express operators, `<BOS>`-masked
     `exp`-free $2p$-boson Born interference attention, $O(H^2 d_h)$ Cross-Head Gram purification,
     Mach–Zehnder + Schur coincidence interferometers, and $SU(2)$ beam-splitter U-Net bridges
     satisfy $\langle\psi_t^{(\ell)} \mid \psi_t^{(\ell)}\rangle \equiv 1$ at every layer `0..L-1`.
   - **Pure Mixed-State Density Matrices (`Q3`)**: $\rho_{t,h}^{(\ell)} = L_{t,h}^{(\ell)} L_{t,h}^{(\ell)\dagger} \in \mathcal{D}(\mathbb{C}^{16})$
     ($R = 4$) evolved via $U(16)$ conjugations, `<BOS>`-masked `exp`-free Hilbert–Schmidt
     attention $\operatorname{Tr}(\rho_{t,h}^Q \rho_{s,h}^K) = \|Q_{t,h}^\dagger K_{s,h}\|_F^2 \ge 0$,
     Quantum "OR + AND" Schur-product logic ($\rho^{(A)} \circ \rho^{(B)}$), and Trace-1 Density
     U-Net Bridges satisfy $\operatorname{Tr}(\rho_{t,h}^{(\ell)}) \equiv 1$ and exact right-$U(R)$
     gauge invariance across all `24` layers.

2. **Rule-9 Single-Pass `100%` `exp`/`softmax`/`logsumexp`-Free Readout (`Q2`)**:
   - `_SinglePassVacuumPolynomialBornCEFn` projects $|\psi_t^{(L)}\rangle$ onto the Vacuum-Augmented
     Hilbert Sphere $\mathcal{H}_{\text{vocab}} \oplus \mathcal{H}_{\text{vac}}$ ($\mathbb{C}^{128} \oplus \mathbb{C}^4$)
     and evaluates $I_{t,v} = w_v (1 + z_{t,v}/16)_+^{16} + \varepsilon_{\text{born}}$ across all
     `V = 50,257` tokens in a single chunked forward & backward pass (`bwd_bmm / fwd_bmm == 2.0`,
     `bwd_pow / fwd_pow == 0.0`, `0` `exp`/`softmax`/`logsumexp` dispatches).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F
import torch.utils.checkpoint

from ..layers.impure_density_mirror_block import _get_hermitian_isometric_masks
from ..layers.parseval_mup_chunked_ce import (
    ParsevalChunkedCEReadoutSpec,
    eval_parseval_mup_full_logits,
    parseval_mup_dyadic_chunked_ce,
)
from .architecture_xray_diagnostics import REPO_ROOT, VALID_FINEWEB_VOCAB_SIZE
from .wave77_quantum_routing_primitives import build_bos_anchor_sink_doc_masks
from .wave83b_value_embed_and_gated_unet_baton import resolve_mirror_symmetric_ve_bank_map

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_111.md Section 3)
# ==============================================================================
W90_SHALLOW_LAYERS_6L: int = 6
W90_DEEP_LAYERS_24L: int = 24
W90_COMPLEX_DIM_128: int = 128
W90_COMPLEX_HEAD_DIM_16: int = 16
W90_CHOLESKY_PURIF_RANK_4: int = 4
W90_VACUUM_COMPLEX_DIM_4: int = 4
W90_ATTN_BOSON_DEGREE_4: int = 4
W90_READOUT_BOSON_DEGREE_16: int = 16
W90_PARSEVAL_BETA_COEFF: float = 1.48
W90_POLY_BORN_EPS: float = 1.0e-7
W90_POLY_BORN_MAX_COORD: float = 28.0
W90_VOCAB_TOKEN_CHUNK_1024: int = 1024
W90_DEFAULT_TARGET_TOKENS_12M: int = 12_582_912
W90_COOLDOWN_FRACTION_40: float = 0.40

DEFAULT_W90_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "wave90"


class Wave90QuantumParadigmMode(str, Enum):
    """Completely-quantum architectural paradigm selector (Rule 3)."""

    Q1_UNITARY_BORN_TRUNK_PARSEVAL = "q1_unitary_born_trunk_parseval"
    Q2_END_TO_END_POLY_BORN_VACUUM = "q2_end_to_end_poly_born_vacuum"
    Q3_PURE_DENSITY_MATRIX_CHANNEL = "q3_pure_density_matrix_channel"


class Wave90ArmVariant(str, Enum):
    """Controlled `6L` vs. `24L` completely-quantum `Wave 90` arms (Rule 3)."""

    W90A_6L_Q1_UNITARY_BORN = "w90a_6l_d128_q1_unitary_born_parseval_t1024_local"
    W90B_24L_Q1_UNITARY_BORN = "w90b_24l_d128_q1_unitary_born_parseval_t1024_local"
    W90C_6L_Q2_E2E_POLY_BORN = "w90c_6l_d128_q2_e2e_vacuum_poly_born_t1024_local"
    W90D_24L_Q2_E2E_POLY_BORN = "w90d_24l_d128_q2_e2e_vacuum_poly_born_t1024_local"
    W90E_6L_Q3_PURE_DENSITY = "w90e_6l_h8_d16_q3_pure_density_channel_t1024_local"
    W90F_24L_Q3_PURE_DENSITY = "w90f_24l_h8_d16_q3_pure_density_channel_t1024_local"


@dataclass(frozen=True)
class Wave90ArmSpec:
    """Architectural specification for one `Wave 90` arm (`<= 8` fields, Rule 2)."""

    variant: Wave90ArmVariant
    paradigm: Wave90QuantumParadigmMode
    num_layers: int
    complex_dim: int
    num_ve_banks: int
    role_description: str
    default_micro_batch: int = 8


def get_wave90_arm_spec(variant: Wave90ArmVariant) -> Wave90ArmSpec:
    """Resolve `Wave90ArmSpec` for a `Wave90ArmVariant` (`<= 8` args)."""
    d = W90_COMPLEX_DIM_128
    table: dict[Wave90ArmVariant, Wave90ArmSpec] = {
        Wave90ArmVariant.W90A_6L_Q1_UNITARY_BORN: Wave90ArmSpec(
            Wave90ArmVariant.W90A_6L_Q1_UNITARY_BORN,
            Wave90QuantumParadigmMode.Q1_UNITARY_BORN_TRUNK_PARSEVAL,
            W90_SHALLOW_LAYERS_6L, d, 2,
            "6L 100% softmax-free Complex Unitary Born-Interference Trunk + Parseval Readout", 8,
        ),
        Wave90ArmVariant.W90B_24L_Q1_UNITARY_BORN: Wave90ArmSpec(
            Wave90ArmVariant.W90B_24L_Q1_UNITARY_BORN,
            Wave90QuantumParadigmMode.Q1_UNITARY_BORN_TRUNK_PARSEVAL,
            W90_DEEP_LAYERS_24L, d, 4,
            "24L 100% softmax-free Complex Unitary Born-Interference Trunk + Parseval Readout", 8,
        ),
        Wave90ArmVariant.W90C_6L_Q2_E2E_POLY_BORN: Wave90ArmSpec(
            Wave90ArmVariant.W90C_6L_Q2_E2E_POLY_BORN,
            Wave90QuantumParadigmMode.Q2_END_TO_END_POLY_BORN_VACUUM,
            W90_SHALLOW_LAYERS_6L, d, 2,
            "6L 100% End-to-End exp/softmax/logsumexp-Free Vacuum Polynomial Born POVM GPT", 8,
        ),
        Wave90ArmVariant.W90D_24L_Q2_E2E_POLY_BORN: Wave90ArmSpec(
            Wave90ArmVariant.W90D_24L_Q2_E2E_POLY_BORN,
            Wave90QuantumParadigmMode.Q2_END_TO_END_POLY_BORN_VACUUM,
            W90_DEEP_LAYERS_24L, d, 4,
            "24L 100% End-to-End exp/softmax/logsumexp-Free Vacuum Polynomial Born POVM GPT", 8,
        ),
        Wave90ArmVariant.W90E_6L_Q3_PURE_DENSITY: Wave90ArmSpec(
            Wave90ArmVariant.W90E_6L_Q3_PURE_DENSITY,
            Wave90QuantumParadigmMode.Q3_PURE_DENSITY_MATRIX_CHANNEL,
            W90_SHALLOW_LAYERS_6L, d, 2,
            "6L 100% Pure Density-Matrix D(C^16)^8 Hilbert-Schmidt + Schur Channel GPT", 4,
        ),
        Wave90ArmVariant.W90F_24L_Q3_PURE_DENSITY: Wave90ArmSpec(
            Wave90ArmVariant.W90F_24L_Q3_PURE_DENSITY,
            Wave90QuantumParadigmMode.Q3_PURE_DENSITY_MATRIX_CHANNEL,
            W90_DEEP_LAYERS_24L, d, 4,
            "24L 100% Pure Density-Matrix D(C^16)^8 Hilbert-Schmidt + Schur Channel GPT", 4,
        ),
    }
    return table[variant]


# ==============================================================================
# Pillar 1: Rule-9 Single-Pass Vacuum-Augmented Polynomial Born POVM Readout (`Q2`)
# ==============================================================================
def compute_poly_positive_weights(theta: Tensor) -> tuple[Tensor, Tensor]:
    """Compute strictly positive `exp`-free POVM weights $w_v = (1 + \\theta_v / 4)_+^4 + \\varepsilon$."""
    acc_dt = torch.float64 if theta.dtype == torch.float64 else torch.float32
    u_w = (1.0 + 0.25 * theta.to(acc_dt)).clamp_min(0.0)
    w_pos = u_w.square().square() + W90_POLY_BORN_EPS
    return w_pos, u_w


class _SinglePassVacuumPolynomialBornCEFn(torch.autograd.Function):
    """Rule-9 Single-Pass Chunked Autograd Function for `100%` `exp`/`softmax`-Free Born POVM Readout."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        psi_vocab_2d: Tensor,
        w_vocab: Tensor,
        povm_theta: Tensor,
        targets: Tensor,
        chunk_tokens: int = W90_VOCAB_TOKEN_CHUNK_1024,
    ) -> Tensor:
        """Evaluate $\\mathcal{L}_t = \\ln(\\sum_v I_{t,v}) - \\ln I_{t,y_t}$ with zero `exp`/`softmax`/`pow`."""
        n_total, _ = psi_vocab_2d.shape
        acc_dt = torch.float64 if psi_vocab_2d.dtype == torch.float64 else torch.float32
        y_flat = targets.reshape(n_total)
        w_vocab_t = w_vocab.t().contiguous()
        w_pos, _ = compute_poly_positive_weights(povm_theta)
        inv_deg = 1.0 / float(W90_READOUT_BOSON_DEGREE_16)
        chunk_sz = max(1, int(chunk_tokens))

        total_nll = torch.zeros((), device=psi_vocab_2d.device, dtype=acc_dt)
        n_valid = int((y_flat >= 0).sum().item())
        all_valid = bool(n_valid == n_total)

        for start in range(0, n_total, chunk_sz):
            end = min(start + chunk_sz, n_total)
            yc = y_flat[start:end]
            if not all_valid and not bool((yc >= 0).any().item()):
                continue
            psi_c = psi_vocab_2d[start:end]
            raw_z = torch.bmm(psi_c.unsqueeze(0), w_vocab_t.unsqueeze(0)).squeeze(0).to(acc_dt)
            z = raw_z.clamp(-W90_POLY_BORN_MAX_COORD, W90_POLY_BORN_MAX_COORD)
            u = (1.0 + z * inv_deg).clamp_min(0.0)
            u2 = u.square()
            u4 = u2.square()
            u8 = u4.square()
            phi = u8.square()
            intens = phi * w_pos.unsqueeze(0) + W90_POLY_BORN_EPS
            z_part = intens.sum(dim=-1)
            yc_clamped = yc.clamp_min(0)
            i_tgt = intens.gather(1, yc_clamped.unsqueeze(1)).squeeze(1)
            nll_c = torch.log(z_part) - torch.log(i_tgt)
            total_nll = total_nll + (nll_c.sum() if all_valid else nll_c[yc >= 0].sum())

        ctx.save_for_backward(psi_vocab_2d, w_vocab, povm_theta, y_flat)
        ctx.chunk_sz = chunk_sz
        ctx.n_valid = max(1, n_valid)
        ctx.all_valid = all_valid
        return total_nll / float(max(1, n_valid))

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_output: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, None, None]:
        """Compute `(grad_psi, grad_w_vocab, grad_povm_theta)` inside a single chunk loop (Rule 9)."""
        psi_vocab_2d, w_vocab, povm_theta, y_flat = ctx.saved_tensors
        n_total, _ = psi_vocab_2d.shape
        acc_dt = torch.float64 if psi_vocab_2d.dtype == torch.float64 else torch.float32
        chunk_sz = int(ctx.chunk_sz)
        all_valid = bool(ctx.all_valid)
        scale = grad_output.to(acc_dt) / float(ctx.n_valid)
        inv_deg = 1.0 / float(W90_READOUT_BOSON_DEGREE_16)

        w_vocab_t = w_vocab.t().contiguous()
        w_pos, u_w = compute_poly_positive_weights(povm_theta)

        grad_psi = torch.zeros_like(psi_vocab_2d)
        grad_w_vocab = torch.zeros_like(w_vocab, dtype=acc_dt)
        grad_w_pos = torch.zeros_like(w_pos)

        for start in range(0, n_total, chunk_sz):
            end = min(start + chunk_sz, n_total)
            yc = y_flat[start:end]
            if not all_valid and not bool((yc >= 0).any().item()):
                continue
            psi_c = psi_vocab_2d[start:end]
            raw_z = torch.bmm(psi_c.unsqueeze(0), w_vocab_t.unsqueeze(0)).squeeze(0).to(acc_dt)
            in_box = (raw_z > -W90_POLY_BORN_MAX_COORD) & (raw_z < W90_POLY_BORN_MAX_COORD)
            z = raw_z.clamp(-W90_POLY_BORN_MAX_COORD, W90_POLY_BORN_MAX_COORD)
            u_raw = 1.0 + z * inv_deg
            u_pos_mask = (u_raw > 0.0) & in_box
            u = u_raw.clamp_min(0.0)
            u2 = u.square()
            u4 = u2.square()
            u8 = u4.square()
            phi = u8.square()
            u15 = u * u2 * u4 * u8

            intens = phi * w_pos.unsqueeze(0) + W90_POLY_BORN_EPS
            z_part = intens.sum(dim=-1)
            yc_clamped = yc.clamp_min(0)
            i_tgt = intens.gather(1, yc_clamped.unsqueeze(1)).squeeze(1)

            valid_f = (
                torch.ones_like(z_part) if all_valid else (yc >= 0).to(dtype=acc_dt)
            ) * scale
            inv_z = valid_f / z_part
            inv_itgt = valid_f / i_tgt

            grad_w_pos.add_((phi * inv_z.unsqueeze(1)).sum(dim=0))
            phi_tgt = phi.gather(1, yc_clamped.unsqueeze(1)).squeeze(1)
            grad_w_pos.scatter_add_(0, yc_clamped, -(inv_itgt * phi_tgt))

            d_intens = inv_z.unsqueeze(1).expand_as(phi).clone()
            d_intens.scatter_add_(1, yc_clamped.unsqueeze(1), -inv_itgt.unsqueeze(1))
            dz = d_intens * w_pos.unsqueeze(0) * u15 * u_pos_mask.to(acc_dt)
            dz_mm = dz.to(psi_vocab_2d.dtype)

            grad_psi[start:end] = torch.bmm(dz_mm.unsqueeze(0), w_vocab.unsqueeze(0)).squeeze(0)
            gw_chunk = torch.bmm(dz_mm.t().unsqueeze(0), psi_c.unsqueeze(0)).squeeze(0)
            grad_w_vocab.add_(gw_chunk.to(acc_dt))

        dw_dtheta = u_w * u_w.square() * (u_w > 0.0).to(acc_dt)
        grad_theta = (grad_w_pos * dw_dtheta).to(povm_theta.dtype)
        return grad_psi, grad_w_vocab.to(w_vocab.dtype), grad_theta, None, None


def vacuum_polynomial_born_chunked_ce(
    psi_vocab_2d: Tensor,
    w_vocab: Tensor,
    povm_theta: Tensor,
    targets: Tensor,
    chunk_tokens: int = W90_VOCAB_TOKEN_CHUNK_1024,
) -> Tensor:
    """Functional wrapper for `_SinglePassVacuumPolynomialBornCEFn` (`<= 8` args)."""
    return _SinglePassVacuumPolynomialBornCEFn.apply(
        psi_vocab_2d, w_vocab, povm_theta, targets, int(chunk_tokens)
    )


# ==============================================================================
# Pillar 2: Complex Unitary Wavefunction & `exp`-Free Born Interference (`Q1` & `Q2`)
# ==============================================================================
def _init_complex_unitary_pair(rows: int, cols: int) -> tuple[nn.Parameter, nn.Parameter]:
    """Initialize complex Stiefel/unitary pair `(W_re, W_im)` satisfying $W^\\dagger W = I$ (or $W W^\\dagger = I$)."""
    g_re = torch.randn(rows, cols, dtype=torch.float32)
    g_im = torch.randn(rows, cols, dtype=torch.float32)
    z = torch.complex(g_re, g_im)
    if rows >= cols:
        q, r = torch.linalg.qr(z)
        ph = torch.diagonal(r)
        ph = ph / ph.abs().clamp_min(1.0e-8)
        q = q * ph.unsqueeze(0)
    else:
        qt, r = torch.linalg.qr(z.mH)
        ph = torch.diagonal(r)
        ph = ph / ph.abs().clamp_min(1.0e-8)
        q = (qt * ph.unsqueeze(0)).mH
    return (
        nn.Parameter(q.real.contiguous().clone()),
        nn.Parameter(q.imag.contiguous().clone()),
    )


def _complex_linear(x_re: Tensor, x_im: Tensor, w_re: Tensor, w_im: Tensor) -> tuple[Tensor, Tensor]:
    """Apply complex linear operator $(W_{\\text{re}} + i W_{\\text{im}})(x_{\\text{re}} + i x_{\\text{im}})$."""
    wr, wi = w_re.to(x_re.dtype), w_im.to(x_re.dtype)
    out_re = F.linear(x_re, wr) - F.linear(x_im, wi)
    out_im = F.linear(x_re, wi) + F.linear(x_im, wr)
    return out_re, out_im


def normalize_complex_ket_sphere(
    psi_re: Tensor, psi_im: Tensor, eps: float = 1.0e-7
) -> tuple[Tensor, Tensor]:
    """Project $(\\psi_{\\text{re}}, \\psi_{\\text{im}})$ onto exact unit Hilbert sphere $\\|\\psi\\|_2 \\equiv 1$."""
    dt = psi_re.dtype
    pr, pi = psi_re.float(), psi_im.float()
    inv = (pr.square().sum(dim=-1, keepdim=True) + pi.square().sum(dim=-1, keepdim=True)).clamp_min(eps).rsqrt()
    return (pr * inv).to(dt), (pi * inv).to(dt)


def _build_polynomial_rope_cos_sin(
    seq_len: int, head_dim: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Build deterministic RoPE `(cos, sin)` tables without `aten.exp` dispatch during forward."""
    half = max(1, head_dim // 2)
    freqs = [10000.0 ** (-float(2 * i) / float(head_dim)) for i in range(half)]
    inv_freq = torch.tensor(freqs + freqs, device=device, dtype=torch.float32)[:head_dim]
    t = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    angles = t * inv_freq.unsqueeze(0)
    return torch.cos(angles).view(1, 1, seq_len, head_dim), torch.sin(angles).view(1, 1, seq_len, head_dim)


class SU2QuantumKetUNetBridge(nn.Module):
    """Per-head $SU(2)$ quantum beam-splitter U-Net bridge preserving $\\|\\psi\\|_2 \\equiv 1$."""

    def __init__(self, complex_dim: int, num_heads: int, num_layers: int) -> None:
        super().__init__()
        self.complex_dim = int(complex_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.complex_dim // self.num_heads
        n_bridges = max(1, int(num_layers) // 2)
        self.max_mix = min(0.45, 1.8 / float(n_bridges))
        self.gate_proj = nn.Linear(min(64, 2 * self.complex_dim), self.num_heads, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -0.8)
        self.phase_angle = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))

    def forward(
        self, dec_re: Tensor, dec_im: Tensor, enc_re: Tensor, enc_im: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Interfere decoder and encoder wavefunctions per head and normalize onto $\\mathbb{S}_{\\mathbb{C}}^{d-1}$."""
        bsz, seq_len, _ = dec_re.shape
        feat = torch.cat([dec_re[..., :32], dec_im[..., :32]], dim=-1)
        u_gate = (1.0 + 0.25 * self.gate_proj(feat.to(self.gate_proj.weight.dtype)).float()).clamp(0.0, 2.0)
        g = (self.max_mix * (u_gate.square() / (1.0 + u_gate.square()))).view(bsz, seq_len, self.num_heads, 1)

        c_ph = torch.cos(self.phase_angle).view(1, 1, self.num_heads, 1).to(dec_re.dtype)
        s_ph = torch.sin(self.phase_angle).view(1, 1, self.num_heads, 1).to(dec_re.dtype)
        er_h = enc_re.view(bsz, seq_len, self.num_heads, self.head_dim)
        ei_h = enc_im.view(bsz, seq_len, self.num_heads, self.head_dim)
        rot_er = er_h * c_ph - ei_h * s_ph
        rot_ei = er_h * s_ph + ei_h * c_ph

        dr_h = dec_re.view(bsz, seq_len, self.num_heads, self.head_dim)
        di_h = dec_im.view(bsz, seq_len, self.num_heads, self.head_dim)
        g_dt = g.to(dec_re.dtype)
        mix_re = ((1.0 - g_dt) * dr_h + g_dt * rot_er).reshape(bsz, seq_len, self.complex_dim)
        mix_im = ((1.0 - g_dt) * di_h + g_dt * rot_ei).reshape(bsz, seq_len, self.complex_dim)
        return normalize_complex_ket_sphere(mix_re, mix_im)


class UnitaryBornInterferenceBlock(nn.Module):
    """`100%` `exp`/`softmax`-free Complex Unitary Born-Interference + Gram + Mach–Zehnder Block."""

    def __init__(self, complex_dim: int, num_heads: int, num_layers: int, has_ve: bool) -> None:
        super().__init__()
        self.complex_dim = int(complex_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.complex_dim // self.num_heads
        self.inv_sqrt_2l = 1.0 / math.sqrt(2.0 * float(max(1, num_layers)))
        self.scale_hd = float(self.num_heads) / math.sqrt(float(self.head_dim))

        self.q_proj_re, self.q_proj_im = _init_complex_unitary_pair(complex_dim, complex_dim)
        self.k_proj_re, self.k_proj_im = _init_complex_unitary_pair(complex_dim, complex_dim)
        self.v_proj_re, self.v_proj_im = _init_complex_unitary_pair(complex_dim, complex_dim)
        self.out_proj_re, self.out_proj_im = _init_complex_unitary_pair(complex_dim, complex_dim)

        hid = 2 * complex_dim
        self.beam1_re, self.beam1_im = _init_complex_unitary_pair(hid, complex_dim)
        self.beam2_re, self.beam2_im = _init_complex_unitary_pair(hid, complex_dim)
        self.proj_down_re, self.proj_down_im = _init_complex_unitary_pair(complex_dim, hid)

        self.vac_theta = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
        self.gram_eta = nn.Parameter(torch.full((1,), 0.15, dtype=torch.float32))
        self.schur_gamma = nn.Parameter(torch.full((1,), 0.35, dtype=torch.float32))
        self.geodesic_gains = nn.Parameter(torch.full((2,), 0.65, dtype=torch.float32))
        self.v0_mix = nn.Parameter(torch.full((self.num_heads,), 0.12, dtype=torch.float32))
        self.has_ve = bool(has_ve)
        if self.has_ve:
            self.ve_mix = nn.Parameter(torch.full((self.num_heads,), 0.18, dtype=torch.float32))
        else:
            self.register_parameter("ve_mix", None)

    def forward(
        self,
        psi_re: Tensor,
        psi_im: Tensor,
        cos_t: Tensor,
        sin_t: Tensor,
        doc_causal_mask: Tensor,
        v0_and_ve: tuple[tuple[Tensor, Tensor] | None, tuple[Tensor, Tensor] | None],
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
        """Evolve $|\\psi_t\\rangle \\in \\mathbb{S}_{\\mathbb{C}}^{d-1}$ with zero `exp` or `softmax` (`<= 8` args)."""
        bsz, seq_len, d_c = psi_re.shape
        h, d_h = self.num_heads, self.head_dim
        v0_pair, ve_pair = v0_and_ve

        qr, qi = _complex_linear(psi_re, psi_im, self.q_proj_re, self.q_proj_im)
        kr, ki = _complex_linear(psi_re, psi_im, self.k_proj_re, self.k_proj_im)
        vr, vi = _complex_linear(psi_re, psi_im, self.v_proj_re, self.v_proj_im)
        v_this = (vr, vi) if v0_pair is None else v0_pair

        qr_h = qr.view(bsz, seq_len, h, d_h).transpose(1, 2)
        qi_h = qi.view(bsz, seq_len, h, d_h).transpose(1, 2)
        kr_h = kr.view(bsz, seq_len, h, d_h).transpose(1, 2)
        ki_h = ki.view(bsz, seq_len, h, d_h).transpose(1, 2)
        vr_h = vr.view(bsz, seq_len, h, d_h).transpose(1, 2)
        vi_h = vi.view(bsz, seq_len, h, d_h).transpose(1, 2)

        if v0_pair is not None:
            m0 = (self.v0_mix / (1.0 + self.v0_mix.abs())).view(1, h, 1, 1).to(vr_h.dtype)
            v0r = v0_pair[0].view(bsz, seq_len, h, d_h).transpose(1, 2)
            v0i = v0_pair[1].view(bsz, seq_len, h, d_h).transpose(1, 2)
            vr_h = (1.0 - m0) * vr_h + m0 * v0r
            vi_h = (1.0 - m0) * vi_h + m0 * v0i
        if self.has_ve and ve_pair is not None and self.ve_mix is not None:
            mve = (self.ve_mix / (1.0 + self.ve_mix.abs())).view(1, h, 1, 1).to(vr_h.dtype)
            ver = ve_pair[0].view(bsz, seq_len, h, d_h).transpose(1, 2)
            vei = ve_pair[1].view(bsz, seq_len, h, d_h).transpose(1, 2)
            vr_h = vr_h + mve * ver
            vi_h = vi_h + mve * vei

        c, s = cos_t.to(qr_h.dtype), sin_t.to(qr_h.dtype)
        q_rot_r, q_rot_i = qr_h * c - qi_h * s, qr_h * s + qi_h * c
        k_rot_r, k_rot_i = kr_h * c - ki_h * s, kr_h * s + ki_h * c

        q_cat = torch.cat([q_rot_r, q_rot_i], dim=-1)
        k_cat = torch.cat([k_rot_r, k_rot_i], dim=-1)
        overlap = torch.matmul(q_cat, k_cat.transpose(-2, -1)).float() * self.scale_hd
        u_attn = (1.0 + overlap * (1.0 / float(W90_ATTN_BOSON_DEGREE_4))).clamp_min(0.0)
        w_attn = u_attn.square().square() * doc_causal_mask.to(torch.float32)
        u_vac = (1.0 + 0.25 * self.vac_theta.float()).clamp_min(0.0)
        vac_fl = (0.15 * u_vac.square().square() + 1.0e-4).view(1, h, 1, 1)
        a_prob = (w_attn / (w_attn.sum(dim=-1, keepdim=True) + vac_fl)).to(vr_h.dtype)

        v_cat = torch.cat([vr_h, vi_h], dim=-1)
        out_cat = torch.matmul(a_prob, v_cat)
        ar_h, ai_h = out_cat[..., :d_h], out_cat[..., d_h:]

        ar_t = ar_h.permute(0, 2, 1, 3)
        ai_t = ai_h.permute(0, 2, 1, 3)
        g_re = torch.matmul(ar_t, ar_t.transpose(-2, -1)) + torch.matmul(ai_t, ai_t.transpose(-2, -1))
        g_im = torch.matmul(ai_t, ar_t.transpose(-2, -1)) - torch.matmul(ar_t, ai_t.transpose(-2, -1))
        eta = (self.gram_eta / (1.0 + self.gram_eta.abs())).to(ar_t.dtype)
        pur_r = (ar_t + eta * (torch.matmul(g_re, ar_t) - torch.matmul(g_im, ai_t))).reshape(bsz, seq_len, d_c)
        pur_i = (ai_t + eta * (torch.matmul(g_re, ai_t) + torch.matmul(g_im, ar_t))).reshape(bsz, seq_len, d_c)

        ur, ui = _complex_linear(pur_r, pur_i, self.out_proj_re, self.out_proj_im)
        ur, ui = normalize_complex_ket_sphere(ur, ui)
        g0 = (self.inv_sqrt_2l * 2.0 * (self.geodesic_gains[0] / (1.0 + self.geodesic_gains[0].abs()))).to(psi_re.dtype)
        mid_r, mid_i = normalize_complex_ket_sphere(psi_re + g0 * ur, psi_im + g0 * ui)

        b1r, b1i = _complex_linear(mid_r, mid_i, self.beam1_re, self.beam1_im)
        b2r, b2i = _complex_linear(mid_r, mid_i, self.beam2_re, self.beam2_im)
        coinc_r = b1r * b2r + b1i * b2i
        coinc_i = b1i * b2r - b1r * b2i
        gam = self.schur_gamma.to(mid_r.dtype)
        mz_r = b1r + gam * coinc_r * float(math.sqrt(d_c))
        mz_i = b1i + gam * coinc_i * float(math.sqrt(d_c))
        dr, di = _complex_linear(mz_r, mz_i, self.proj_down_re, self.proj_down_im)
        dr, di = normalize_complex_ket_sphere(dr, di)
        g1 = (self.inv_sqrt_2l * 2.0 * (self.geodesic_gains[1] / (1.0 + self.geodesic_gains[1].abs()))).to(mid_r.dtype)
        nxt_r, nxt_i = normalize_complex_ket_sphere(mid_r + g1 * dr, mid_i + g1 * di)
        return nxt_r, nxt_i, v_this


# ==============================================================================
# Pillar 3: Pure Mixed-State Density-Matrix D(C^16)^8 Channel Blocks (`Q3`)
# ==============================================================================
def normalize_cholesky_purification(
    l_re: Tensor, l_im: Tensor, eps: float = 1.0e-7
) -> tuple[Tensor, Tensor]:
    """Normalize $L \\in \\mathbb{C}^{\\dots \\times d_h \\times R}$ so $\\operatorname{Tr}(L L^\\dagger) = \\|L\\|_F^2 \\equiv 1$."""
    dt = l_re.dtype
    lr_f, li_f = l_re.float(), l_im.float()
    inv = (lr_f.square() + li_f.square()).sum(dim=(-2, -1), keepdim=True).clamp_min(eps).rsqrt()
    return (lr_f * inv).to(dt), (li_f * inv).to(dt)


def cholesky_to_hermitian_and_isometric(
    l_re: Tensor, l_im: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Form $\\rho = L L^\\dagger \\in \\mathcal{D}(\\mathbb{C}^{d_h})$ and isometric $\\tilde{P}(\\rho) \\in \\mathbb{R}^{d_h^2}$."""
    d_h = l_re.size(-2)
    lrt, lit = l_re.transpose(-2, -1), l_im.transpose(-2, -1)
    rho_re = torch.matmul(l_re, lrt) + torch.matmul(l_im, lit)
    rho_im = torch.matmul(l_im, lrt) - torch.matmul(l_re, lit)
    p_re, p_im_t, _, _ = _get_hermitian_isometric_masks(d_h, l_re.device, l_re.dtype)
    packed = (rho_re * p_re + rho_im.transpose(-2, -1) * p_im_t).flatten(start_dim=-2, end_dim=-1)
    return rho_re, rho_im, packed.contiguous()


def _head_unitary_mul(
    l_re: Tensor, l_im: Tensor, u_re: Tensor, u_im: Tensor
) -> tuple[Tensor, Tensor]:
    """Apply per-head unitary $U_h \\in U(d_h)$ (`(H, d_h, d_h)`) to `(B, H, T, d_h, R)`."""
    ur = u_re.to(l_re.dtype).unsqueeze(0).unsqueeze(2)
    ui = u_im.to(l_re.dtype).unsqueeze(0).unsqueeze(2)
    return torch.matmul(ur, l_re) - torch.matmul(ui, l_im), torch.matmul(ur, l_im) + torch.matmul(ui, l_re)


class TracePreservingDensityUNetBridge(nn.Module):
    """Right-$U(R)$-gauge-equivariant Trace-1 Density U-Net skip bridge on $\\mathcal{D}(\\mathbb{C}^{16})^8$."""

    def __init__(self, num_heads: int, head_dim: int, num_layers: int) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        n_bridges = max(1, int(num_layers) // 2)
        self.max_gate = min(0.45, 1.8 / float(n_bridges))
        self.diag_gate = nn.Linear(num_heads * head_dim, num_heads, bias=True)
        nn.init.zeros_(self.diag_gate.weight)
        nn.init.constant_(self.diag_gate.bias, -0.8)

    def forward(
        self, dec_re: Tensor, dec_im: Tensor, enc_re: Tensor, enc_im: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Apply $(I_{d_h} + g_{t,h} \\rho_{\\text{enc}, t, h}) L_{\\text{dec}, t, h}$ and restore $\\operatorname{Tr}(\\rho) \\equiv 1$."""
        bsz, h, seq_len, d_h, _ = dec_re.shape
        diag_dec = (dec_re.float().square() + dec_im.float().square()).sum(dim=-1)
        feat = diag_dec.permute(0, 2, 1, 3).reshape(bsz, seq_len, h * d_h).to(self.diag_gate.weight.dtype)
        u_g = (1.0 + 0.25 * self.diag_gate(feat).float()).clamp(0.0, 2.0)
        g = (self.max_gate * (u_g.square() / (1.0 + u_g.square()))).permute(0, 2, 1).view(bsz, h, seq_len, 1, 1)

        er_t, ei_t = enc_re.transpose(-2, -1), enc_im.transpose(-2, -1)
        rho_enc_re = torch.matmul(enc_re, er_t) + torch.matmul(enc_im, ei_t)
        rho_enc_im = torch.matmul(enc_im, er_t) - torch.matmul(enc_re, ei_t)

        act_re = torch.matmul(rho_enc_re, dec_re) - torch.matmul(rho_enc_im, dec_im)
        act_im = torch.matmul(rho_enc_re, dec_im) + torch.matmul(rho_enc_im, dec_re)
        g_dt = g.to(dec_re.dtype)
        return normalize_cholesky_purification(
            dec_re + g_dt * act_re * float(d_h // 2),
            dec_im + g_dt * act_im * float(d_h // 2),
        )


class PureDensityMatrixChannelBlock(nn.Module):
    """`100%` `exp`-Free Hilbert–Schmidt Overlap + Quantum OR/AND Schur Channel on $\\mathcal{D}(\\mathbb{C}^{16})^8$."""

    def __init__(self, num_heads: int, head_dim: int, num_layers: int, has_ve: bool) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.inv_sqrt_2l = 1.0 / math.sqrt(2.0 * float(max(1, num_layers)))

        uq_r, uq_i, uk_r, uk_i, uv_r, uv_i, uo_r, uo_i = [], [], [], [], [], [], [], []
        ua_r, ua_i, ub_r, ub_i = [], [], [], []
        for _ in range(num_heads):
            for lst_r, lst_i in (
                (uq_r, uq_i), (uk_r, uk_i), (uv_r, uv_i), (uo_r, uo_i), (ua_r, ua_i), (ub_r, ub_i)
            ):
                pr, pi = _init_complex_unitary_pair(head_dim, head_dim)
                lst_r.append(pr.data)
                lst_i.append(pi.data)
        self.u_q_re = nn.Parameter(torch.stack(uq_r))
        self.u_q_im = nn.Parameter(torch.stack(uq_i))
        self.u_k_re = nn.Parameter(torch.stack(uk_r))
        self.u_k_im = nn.Parameter(torch.stack(uk_i))
        self.u_v_re = nn.Parameter(torch.stack(uv_r))
        self.u_v_im = nn.Parameter(torch.stack(uv_i))
        self.u_out_re = nn.Parameter(torch.stack(uo_r))
        self.u_out_im = nn.Parameter(torch.stack(uo_i))
        self.u_or_a_re = nn.Parameter(torch.stack(ua_r))
        self.u_or_a_im = nn.Parameter(torch.stack(ua_i))
        self.u_or_b_re = nn.Parameter(torch.stack(ub_r))
        self.u_or_b_im = nn.Parameter(torch.stack(ub_i))

        q_or_a, _ = torch.linalg.qr(torch.randn(num_heads, num_heads))
        q_or_b, _ = torch.linalg.qr(torch.randn(num_heads, num_heads))
        self.head_braid_a = nn.Parameter(q_or_a)
        self.head_braid_b = nn.Parameter(q_or_b)

        self.coinc_beta = nn.Parameter(torch.full((num_heads,), 1.2, dtype=torch.float32))
        self.vac_theta = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
        self.channel_gains = nn.Parameter(torch.full((2,), 0.85, dtype=torch.float32))
        self.has_ve = bool(has_ve)
        if self.has_ve:
            self.ve_mix = nn.Parameter(torch.full((num_heads,), 0.16, dtype=torch.float32))
        else:
            self.register_parameter("ve_mix", None)

    def forward(
        self,
        l_re: Tensor,
        l_im: Tensor,
        cos_t: Tensor,
        sin_t: Tensor,
        doc_causal_mask: Tensor,
        ve_rho_pair: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Evolve $L_{t,h} \\in \\mathbb{C}^{16 \\times 4}$ with exact $U(R)$-gauge invariance & $\\operatorname{Tr}(\\rho)=1$ (`<= 8` args)."""
        bsz, h, seq_len, d_h, _ = l_re.shape
        qr, qi = _head_unitary_mul(l_re, l_im, self.u_q_re, self.u_q_im)
        kr, ki = _head_unitary_mul(l_re, l_im, self.u_k_re, self.u_k_im)
        vr, vi = _head_unitary_mul(l_re, l_im, self.u_v_re, self.u_v_im)

        c = cos_t.unsqueeze(-1).to(qr.dtype)
        s = sin_t.unsqueeze(-1).to(qr.dtype)
        qr, qi = qr * c - qi * s, qr * s + qi * c
        kr, ki = kr * c - ki * s, kr * s + ki * c

        _, _, q_pack = cholesky_to_hermitian_and_isometric(qr, qi)
        _, _, k_pack = cholesky_to_hermitian_and_isometric(kr, ki)
        v_rho_re, v_rho_im, _ = cholesky_to_hermitian_and_isometric(vr, vi)

        if self.has_ve and ve_rho_pair is not None and self.ve_mix is not None:
            m_ve = (0.35 * (self.ve_mix / (1.0 + self.ve_mix.abs()))).view(1, h, 1, 1, 1).to(v_rho_re.dtype)
            v_rho_re = (1.0 - m_ve) * v_rho_re + m_ve * ve_rho_pair[0]
            v_rho_im = (1.0 - m_ve) * v_rho_im + m_ve * ve_rho_pair[1]

        sim = (torch.matmul(q_pack, k_pack.transpose(-2, -1)).float() - (1.0 / float(d_h))).clamp_min(0.0)
        beta_c = self.coinc_beta.abs().view(1, h, 1, 1) * float(d_h)
        w_hs = (sim + beta_c * sim.square()) * doc_causal_mask.to(torch.float32)
        u_vac = (1.0 + 0.25 * self.vac_theta.float()).clamp_min(0.0)
        vac_fl = (0.08 * u_vac.square().square() + 1.0e-5).view(1, h, 1, 1)
        a_prob = (w_hs / (w_hs.sum(dim=-1, keepdim=True) + vac_fl)).to(v_rho_re.dtype)

        v_flat = torch.cat([v_rho_re.flatten(-2, -1), v_rho_im.flatten(-2, -1)], dim=-1)
        attn_flat = torch.matmul(a_prob, v_flat)
        d2 = d_h * d_h
        rho_att_re = attn_flat[..., :d2].view(bsz, h, seq_len, d_h, d_h)
        rho_att_im = attn_flat[..., d2:].view(bsz, h, seq_len, d_h, d_h)

        act_r = torch.matmul(rho_att_re, l_re) - torch.matmul(rho_att_im, l_im)
        act_i = torch.matmul(rho_att_re, l_im) + torch.matmul(rho_att_im, l_re)
        act_r, act_i = _head_unitary_mul(act_r, act_i, self.u_out_re, self.u_out_im)
        g0 = (self.inv_sqrt_2l * 3.0 * (self.channel_gains[0] / (1.0 + self.channel_gains[0].abs()))).to(l_re.dtype)
        mid_re, mid_im = normalize_cholesky_purification(
            l_re + g0 * act_r * float(d_h // 2),
            l_im + g0 * act_i * float(d_h // 2),
        )

        ar, ai = _head_unitary_mul(mid_re, mid_im, self.u_or_a_re, self.u_or_a_im)
        br, bi = _head_unitary_mul(mid_re, mid_im, self.u_or_b_re, self.u_or_b_im)
        rho_a_re, rho_a_im, _ = cholesky_to_hermitian_and_isometric(ar, ai)
        rho_b_re, rho_b_im, _ = cholesky_to_hermitian_and_isometric(br, bi)

        w_a = self.head_braid_a.float().square()
        w_a = (w_a / w_a.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)).to(mid_re.dtype)
        w_b = self.head_braid_b.float().square()
        w_b = (w_b / w_b.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)).to(mid_re.dtype)

        or_a_re = torch.einsum("ij,bjtpq->bitpq", w_a, rho_a_re)
        or_a_im = torch.einsum("ij,bjtpq->bitpq", w_a, rho_a_im)
        or_b_re = torch.einsum("ij,bjtpq->bitpq", w_b, rho_b_re)
        or_b_im = torch.einsum("ij,bjtpq->bitpq", w_b, rho_b_im)

        schur_re = or_a_re * or_b_re - or_a_im * or_b_im
        schur_im = or_a_re * or_b_im + or_a_im * or_b_re
        tr_schur = torch.diagonal(schur_re.float(), dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1.0e-6)
        inv_tr = (1.0 / tr_schur).view(bsz, h, seq_len, 1, 1).to(mid_re.dtype)
        schur_re = schur_re * inv_tr
        schur_im = schur_im * inv_tr

        s_act_r = torch.matmul(schur_re, mid_re) - torch.matmul(schur_im, mid_im)
        s_act_i = torch.matmul(schur_re, mid_im) + torch.matmul(schur_im, mid_re)
        g1 = (self.inv_sqrt_2l * 2.5 * (self.channel_gains[1] / (1.0 + self.channel_gains[1].abs()))).to(mid_re.dtype)
        return normalize_cholesky_purification(
            mid_re + g1 * s_act_r * float(d_h // 2),
            mid_im + g1 * s_act_i * float(d_h // 2),
        )


# ==============================================================================
# Pillar 4: Unified Flag-Free Strategy-Dispatched `Wave90DeepQuantumLM`
# ==============================================================================
class Wave90DeepQuantumLM(nn.Module):
    """Strategy-dispatched `6L`/`24L` Completely-Quantum Language Model (`Q1`, `Q2`, `Q3`)."""

    def __init__(self, spec: Wave90ArmSpec, vocab_size: int = VALID_FINEWEB_VOCAB_SIZE) -> None:
        super().__init__()
        self.spec = spec
        self.paradigm = spec.paradigm
        self.vocab_size = int(vocab_size)
        self.num_layers = int(spec.num_layers)
        self.complex_dim = int(spec.complex_dim)
        self.real_dim = 2 * self.complex_dim
        self.head_dim = W90_COMPLEX_HEAD_DIM_16
        self.num_heads = self.complex_dim // self.head_dim
        self.purif_rank = W90_CHOLESKY_PURIF_RANK_4
        self.layer_to_ve_bank = resolve_mirror_symmetric_ve_bank_map(
            self.num_layers, spec.num_ve_banks
        )
        self.smear_gate = nn.Parameter(torch.full((1,), 0.22, dtype=torch.float32))

        if self.paradigm in (
            Wave90QuantumParadigmMode.Q1_UNITARY_BORN_TRUNK_PARSEVAL,
            Wave90QuantumParadigmMode.Q2_END_TO_END_POLY_BORN_VACUUM,
        ):
            self._init_ket_trunk_and_head(spec.num_ve_banks)
        else:
            self._init_density_trunk_and_head(spec.num_ve_banks)

    def _init_ket_trunk_and_head(self, num_ve_banks: int) -> None:
        """Initialize `Q1`/`Q2` complex wavefunction trunk and measurement readout."""
        self.wte_ket = nn.Embedding(self.vocab_size, self.real_dim)
        nn.init.normal_(self.wte_ket.weight, std=1.0 / math.sqrt(float(self.real_dim)))
        self.value_embeds = nn.ModuleList(
            [nn.Embedding(self.vocab_size, self.real_dim) for _ in range(num_ve_banks)]
        )
        for ve in self.value_embeds:
            nn.init.normal_(ve.weight, std=0.5 / math.sqrt(float(self.real_dim)))
        self.blocks = nn.ModuleList(
            [
                UnitaryBornInterferenceBlock(
                    self.complex_dim,
                    self.num_heads,
                    self.num_layers,
                    has_ve=(self.layer_to_ve_bank[i] is not None),
                )
                for i in range(self.num_layers)
            ]
        )
        self.unet_bridges = nn.ModuleList(
            [
                SU2QuantumKetUNetBridge(self.complex_dim, self.num_heads, self.num_layers)
                for _ in range(self.num_layers // 2)
            ]
        )
        if self.paradigm == Wave90QuantumParadigmMode.Q1_UNITARY_BORN_TRUNK_PARSEVAL:
            diff_r = max(16, self.real_dim // 4)
            self.diff_proj = nn.Linear(self.real_dim, diff_r, bias=False)
            self.m_sharp = nn.Parameter(
                torch.randn(self.vocab_size, self.real_dim) / math.sqrt(float(self.real_dim))
            )
            self.m_diff = nn.Parameter(
                torch.randn(self.vocab_size, diff_r) / math.sqrt(float(diff_r))
            )
            self.parseval_spec = ParsevalChunkedCEReadoutSpec(
                beta_0=W90_PARSEVAL_BETA_COEFF * math.sqrt(float(self.real_dim)),
                lambda_diff_scaled=0.35 * math.sqrt(float(diff_r)),
                dyadic_coarse_weight=0.0,
                chunk_size=W90_VOCAB_TOKEN_CHUNK_1024,
                valid_vocab_size=self.vocab_size,
            )
        else:
            vac_real = 2 * W90_VACUUM_COMPLEX_DIM_4
            self.vac_proj = nn.Linear(self.real_dim, vac_real, bias=True)
            nn.init.zeros_(self.vac_proj.weight)
            nn.init.constant_(self.vac_proj.bias, -1.2)
            beta_v = W90_PARSEVAL_BETA_COEFF * math.sqrt(float(self.real_dim))
            w_init = F.normalize(torch.randn(self.vocab_size, self.real_dim), dim=-1) * beta_v
            self.w_vocab_born = nn.Parameter(w_init)
            self.povm_theta = nn.Parameter(torch.zeros(self.vocab_size, dtype=torch.float32))

    def _init_density_trunk_and_head(self, num_ve_banks: int) -> None:
        """Initialize `Q3` pure density-matrix $\\mathcal{D}(\\mathbb{C}^{16})^8$ trunk and tomographic readout."""
        tok_flat = 2 * self.num_heads * self.head_dim * self.purif_rank
        self.wte_purif = nn.Embedding(self.vocab_size, tok_flat)
        nn.init.normal_(self.wte_purif.weight, std=1.0 / math.sqrt(float(self.head_dim * self.purif_rank)))
        self.value_embeds = nn.ModuleList(
            [nn.Embedding(self.vocab_size, tok_flat) for _ in range(num_ve_banks)]
        )
        for ve in self.value_embeds:
            nn.init.normal_(ve.weight, std=0.5 / math.sqrt(float(self.head_dim * self.purif_rank)))
        self.blocks = nn.ModuleList(
            [
                PureDensityMatrixChannelBlock(
                    self.num_heads,
                    self.head_dim,
                    self.num_layers,
                    has_ve=(self.layer_to_ve_bank[i] is not None),
                )
                for i in range(self.num_layers)
            ]
        )
        self.unet_bridges = nn.ModuleList(
            [
                TracePreservingDensityUNetBridge(self.num_heads, self.head_dim, self.num_layers)
                for _ in range(self.num_layers // 2)
            ]
        )
        obs_per_head = 32
        tot_obs = self.num_heads * obs_per_head
        self.tomo_proj = nn.ModuleList(
            [nn.Linear(self.head_dim * self.head_dim, obs_per_head, bias=False) for _ in range(self.num_heads)]
        )
        for lin in self.tomo_proj:
            nn.init.orthogonal_(lin.weight)
        diff_r = max(16, tot_obs // 4)
        self.diff_proj = nn.Linear(tot_obs, diff_r, bias=False)
        self.m_sharp = nn.Parameter(torch.randn(self.vocab_size, tot_obs) / math.sqrt(float(tot_obs)))
        self.m_diff = nn.Parameter(torch.randn(self.vocab_size, diff_r) / math.sqrt(float(diff_r)))
        self.parseval_spec = ParsevalChunkedCEReadoutSpec(
            beta_0=W90_PARSEVAL_BETA_COEFF * math.sqrt(float(tot_obs)),
            lambda_diff_scaled=0.35 * math.sqrt(float(diff_r)),
            dyadic_coarse_weight=0.0,
            chunk_size=W90_VOCAB_TOKEN_CHUNK_1024,
            valid_vocab_size=self.vocab_size,
        )

    @torch.no_grad()
    def calibrate_empirical_unigram_povm(self, token_sample: Tensor) -> None:
        """Calibrate `Q2` `povm_theta` at Step 0 from observed training token frequencies (`0` `exp`)."""
        if self.paradigm != Wave90QuantumParadigmMode.Q2_END_TO_END_POLY_BORN_VACUUM:
            return
        flat = token_sample.reshape(-1).clamp(0, self.vocab_size - 1).cpu()
        counts = torch.bincount(flat, minlength=self.vocab_size).float() + 1.0
        rel = counts / counts.mean().clamp_min(1.0e-6)
        theta_init = 4.0 * (rel.sqrt().sqrt() - 1.0)
        self.povm_theta.copy_(theta_init.clamp(-3.6, 12.0).to(self.povm_theta.device))

    def _build_doc_causal_mask(self, idx: Tensor) -> Tensor:
        """Build `(B, 1, T, T)` causal `<BOS>` document-reset mask."""
        _, seq_len = idx.shape
        mask_pack = build_bos_anchor_sink_doc_masks(idx)
        t_i = torch.arange(seq_len, device=idx.device).unsqueeze(1)
        s_i = torch.arange(seq_len, device=idx.device).unsqueeze(0)
        return ((s_i <= t_i).unsqueeze(0) & mask_pack.doc_same).unsqueeze(1)

    def encode_quantum_trunk(
        self, idx: Tensor, record_trace: bool = False
    ) -> tuple[Tensor, list[Tensor], list[float]]:
        """Run `6L`/`24L` quantum trunk and optionally collect layer states & norm/trace errors."""
        bsz, seq_len = idx.shape
        doc_mask = self._build_doc_causal_mask(idx)
        cos_t, sin_t = _build_polynomial_rope_cos_sin(seq_len, self.head_dim, idx.device)
        smear_g = (0.35 * (self.smear_gate / (1.0 + self.smear_gate.abs()))).to(torch.float32)
        n_half = self.num_layers // 2
        traced_states: list[Tensor] = []
        norm_errs: list[float] = []

        use_grad_ckpt = self.training and (not record_trace) and (self.num_layers >= 16)

        if self.paradigm in (
            Wave90QuantumParadigmMode.Q1_UNITARY_BORN_TRUNK_PARSEVAL,
            Wave90QuantumParadigmMode.Q2_END_TO_END_POLY_BORN_VACUUM,
        ):
            raw = self.wte_ket(idx)
            smear = torch.cat([raw[:, :1], raw[:, 1:] + smear_g.to(raw.dtype) * raw[:, :-1]], dim=1)
            psi_re, psi_im = normalize_complex_ket_sphere(
                smear[..., : self.complex_dim], smear[..., self.complex_dim :]
            )
            ve_pairs = [
                normalize_complex_ket_sphere(ve(idx)[..., : self.complex_dim], ve(idx)[..., self.complex_dim :])
                for ve in self.value_embeds
            ]
            v0_pair: tuple[Tensor, Tensor] | None = None
            enc_stack: list[tuple[Tensor, Tensor]] = []
            for l_i, blk in enumerate(self.blocks):
                if self.num_layers >= 4 and l_i >= n_half and enc_stack:
                    er, ei = enc_stack.pop()
                    psi_re, psi_im = self.unet_bridges[l_i - n_half](psi_re, psi_im, er, ei)
                b_idx = self.layer_to_ve_bank[l_i]
                ve_p = ve_pairs[b_idx] if b_idx is not None else None
                if use_grad_ckpt:
                    psi_re, psi_im, v0_pair = torch.utils.checkpoint.checkpoint(
                        blk, psi_re, psi_im, cos_t, sin_t, doc_mask, (v0_pair, ve_p), use_reentrant=False
                    )
                else:
                    psi_re, psi_im, v0_pair = blk(psi_re, psi_im, cos_t, sin_t, doc_mask, (v0_pair, ve_p))
                if record_trace:
                    st = torch.cat([psi_re, psi_im], dim=-1)
                    if st.requires_grad:
                        st.retain_grad()
                    psi_re = st[..., : self.complex_dim]
                    psi_im = st[..., self.complex_dim :]
                    traced_states.append(st)
                    nrm = (psi_re.float().square().sum(-1) + psi_im.float().square().sum(-1)).sqrt()
                    norm_errs.append(float((nrm - 1.0).abs().amax().item()))
                if self.num_layers >= 4 and l_i < n_half:
                    enc_stack.append((psi_re, psi_im))
            return torch.cat([psi_re, psi_im], dim=-1), traced_states, norm_errs

        raw_p = self.wte_purif(idx)
        smear_p = torch.cat([raw_p[:, :1], raw_p[:, 1:] + smear_g.to(raw_p.dtype) * raw_p[:, :-1]], dim=1)
        half_p = self.num_heads * self.head_dim * self.purif_rank
        l_re = smear_p[..., :half_p].view(bsz, seq_len, self.num_heads, self.head_dim, self.purif_rank).permute(0, 2, 1, 3, 4)
        l_im = smear_p[..., half_p:].view(bsz, seq_len, self.num_heads, self.head_dim, self.purif_rank).permute(0, 2, 1, 3, 4)
        l_re, l_im = normalize_cholesky_purification(l_re, l_im)

        ve_rhos = []
        for ve in self.value_embeds:
            vp = ve(idx)
            vr = vp[..., :half_p].view(bsz, seq_len, self.num_heads, self.head_dim, self.purif_rank).permute(0, 2, 1, 3, 4)
            vi = vp[..., half_p:].view(bsz, seq_len, self.num_heads, self.head_dim, self.purif_rank).permute(0, 2, 1, 3, 4)
            vr, vi = normalize_cholesky_purification(vr, vi)
            rr, ri, _ = cholesky_to_hermitian_and_isometric(vr, vi)
            ve_rhos.append((rr, ri))

        enc_l_stack: list[tuple[Tensor, Tensor]] = []
        for l_i, blk in enumerate(self.blocks):
            if self.num_layers >= 4 and l_i >= n_half and enc_l_stack:
                er, ei = enc_l_stack.pop()
                l_re, l_im = self.unet_bridges[l_i - n_half](l_re, l_im, er, ei)
            b_idx = self.layer_to_ve_bank[l_i]
            ve_r = ve_rhos[b_idx] if b_idx is not None else None
            if use_grad_ckpt:
                l_re, l_im = torch.utils.checkpoint.checkpoint(
                    blk, l_re, l_im, cos_t, sin_t, doc_mask, ve_r, use_reentrant=False
                )
            else:
                l_re, l_im = blk(l_re, l_im, cos_t, sin_t, doc_mask, ve_r)
            if record_trace:
                st_l = torch.cat([l_re, l_im], dim=-1)
                if st_l.requires_grad:
                    st_l.retain_grad()
                l_re = st_l[..., : self.purif_rank]
                l_im = st_l[..., self.purif_rank :]
                traced_states.append(st_l)
                tr = (l_re.float().square() + l_im.float().square()).sum(dim=(-2, -1))
                norm_errs.append(float((tr - 1.0).abs().amax().item()))
            if self.num_layers >= 4 and l_i < n_half:
                enc_l_stack.append((l_re, l_im))

        _, _, packed_final = cholesky_to_hermitian_and_isometric(l_re, l_im)
        head_obs = [
            self.tomo_proj[h_i](packed_final[:, h_i].to(self.tomo_proj[h_i].weight.dtype))
            for h_i in range(self.num_heads)
        ]
        tomo_vec = F.normalize(torch.cat(head_obs, dim=-1), dim=-1)
        return tomo_vec, traced_states, norm_errs

    def _project_q2_vacuum_ket(self, feat_256: Tensor) -> Tensor:
        """Embed unit ket into $\\mathcal{H}_{\\text{vocab}} \\oplus \\mathcal{H}_{\\text{vac}}$ and return vocab slice."""
        vac_coords = self.vac_proj(feat_256.to(self.vac_proj.weight.dtype))
        aug = F.normalize(torch.cat([feat_256, vac_coords], dim=-1), dim=-1)
        return aug[..., : self.real_dim].contiguous()

    def forward_loss(self, idx: Tensor, targets: Tensor) -> Tensor:
        """Compute training NLL loss according to `self.paradigm`."""
        feat, _, _ = self.encode_quantum_trunk(idx, record_trace=False)
        if self.paradigm == Wave90QuantumParadigmMode.Q2_END_TO_END_POLY_BORN_VACUUM:
            psi_v = self._project_q2_vacuum_ket(feat).reshape(-1, self.real_dim)
            w_norm = F.normalize(self.w_vocab_born, dim=-1) * (
                W90_PARSEVAL_BETA_COEFF * math.sqrt(float(self.real_dim))
            )
            return vacuum_polynomial_born_chunked_ce(
                psi_v, w_norm.to(psi_v.dtype), self.povm_theta, targets.reshape(-1)
            )

        psi_s = F.normalize(feat, dim=-1)
        psi_d = F.normalize(self.diff_proj(feat.to(self.diff_proj.weight.dtype)), dim=-1)
        ms = F.normalize(self.m_sharp, dim=-1).to(psi_s.dtype)
        md = F.normalize(self.m_diff, dim=-1).to(psi_d.dtype)
        return parseval_mup_dyadic_chunked_ce(psi_s, psi_d, ms, md, targets, self.parseval_spec)

    @torch.no_grad()
    def forward_eval_logits(self, idx: Tensor) -> Tensor:
        """Compute full `(B, T, V)` log-probabilities / scores for diagnostic X-Ray probes."""
        amp_on = idx.is_cuda
        with torch.amp.autocast(device_type=idx.device.type, dtype=torch.bfloat16, enabled=amp_on):
            feat, _, _ = self.encode_quantum_trunk(idx, record_trace=False)
            if self.paradigm == Wave90QuantumParadigmMode.Q2_END_TO_END_POLY_BORN_VACUUM:
                bsz, seq_len, _ = feat.shape
                psi_v = self._project_q2_vacuum_ket(feat).reshape(bsz * seq_len, self.real_dim)
                w_norm = F.normalize(self.w_vocab_born, dim=-1) * (
                    W90_PARSEVAL_BETA_COEFF * math.sqrt(float(self.real_dim))
                )
                w_pos, _ = compute_poly_positive_weights(self.povm_theta)
                z = torch.mm(psi_v.float(), w_norm.float().t()).clamp(
                    -W90_POLY_BORN_MAX_COORD, W90_POLY_BORN_MAX_COORD
                )
                u = (1.0 + z * (1.0 / float(W90_READOUT_BOSON_DEGREE_16))).clamp_min(0.0)
                phi = u.square().square().square().square()
                intens = phi * w_pos.unsqueeze(0) + W90_POLY_BORN_EPS
                log_p = torch.log(intens) - torch.log(intens.sum(dim=-1, keepdim=True))
                return log_p.view(bsz, seq_len, self.vocab_size)

            psi_s = F.normalize(feat, dim=-1)
            psi_d = F.normalize(self.diff_proj(feat.to(self.diff_proj.weight.dtype)), dim=-1)
            ms = F.normalize(self.m_sharp, dim=-1).to(psi_s.dtype)
            md = F.normalize(self.m_diff, dim=-1).to(psi_d.dtype)
            return eval_parseval_mup_full_logits(psi_s, psi_d, ms, md, self.parseval_spec).float()

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(
        self, idx: Tensor, targets: Tensor, max_chunk_tokens: int = W90_VOCAB_TOKEN_CHUNK_1024
    ) -> tuple[float, int, int]:
        """Exact `50,257`-way chunked `(sum_nll, top1_correct, valid_tokens)` for Official Shard-0."""
        was_tr = self.training
        self.eval()
        amp_on = idx.is_cuda
        bsz, seq_len = idx.shape
        n_tot = bsz * seq_len
        y_flat = targets.reshape(n_tot)
        chunk_sz = max(64, int(max_chunk_tokens))

        with torch.amp.autocast(device_type=idx.device.type, dtype=torch.bfloat16, enabled=amp_on):
            feat, _, _ = self.encode_quantum_trunk(idx, record_trace=False)
            total_nll = 0.0
            total_ok = 0

            if self.paradigm == Wave90QuantumParadigmMode.Q2_END_TO_END_POLY_BORN_VACUUM:
                psi_v = self._project_q2_vacuum_ket(feat).reshape(n_tot, self.real_dim).float()
                w_norm_t = (
                    F.normalize(self.w_vocab_born.float(), dim=-1)
                    * (W90_PARSEVAL_BETA_COEFF * math.sqrt(float(self.real_dim)))
                ).t().contiguous()
                w_pos, _ = compute_poly_positive_weights(self.povm_theta)
                for s0 in range(0, n_tot, chunk_sz):
                    s1 = min(s0 + chunk_sz, n_tot)
                    yc = y_flat[s0:s1]
                    z = torch.mm(psi_v[s0:s1], w_norm_t).clamp(
                        -W90_POLY_BORN_MAX_COORD, W90_POLY_BORN_MAX_COORD
                    )
                    u = (1.0 + z * (1.0 / float(W90_READOUT_BOSON_DEGREE_16))).clamp_min(0.0)
                    phi = u.square().square().square().square()
                    intens = phi * w_pos.unsqueeze(0) + W90_POLY_BORN_EPS
                    z_part = intens.sum(dim=-1)
                    i_y = intens.gather(1, yc.unsqueeze(1)).squeeze(1)
                    total_nll += float((torch.log(z_part) - torch.log(i_y)).sum().item())
                    total_ok += int((intens.argmax(dim=-1) == yc).sum().item())
            else:
                psi_s = F.normalize(feat, dim=-1).reshape(n_tot, -1)
                psi_d = F.normalize(self.diff_proj(feat.to(self.diff_proj.weight.dtype)), dim=-1).reshape(n_tot, -1)
                ms = F.normalize(self.m_sharp, dim=-1).to(psi_s.dtype)
                md = F.normalize(self.m_diff, dim=-1).to(psi_d.dtype)
                for s0 in range(0, n_tot, chunk_sz):
                    s1 = min(s0 + chunk_sz, n_tot)
                    yc = y_flat[s0:s1]
                    logits = eval_parseval_mup_full_logits(
                        psi_s[s0:s1], psi_d[s0:s1], ms, md, self.parseval_spec
                    ).float()
                    total_nll += float(F.cross_entropy(logits, yc, reduction="sum").item())
                    total_ok += int((logits.argmax(dim=-1) == yc).sum().item())

        if was_tr:
            self.train()
        return total_nll, total_ok, n_tot
