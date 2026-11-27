r"""Wave 84 Context-Conditional Quantum Lindblad Denoiser & Euler–Riemannian Flow (`EXPERIMENT_PLAN_105.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 84` (`EXPERIMENT_PLAN_105.md`), obeying Rules 1–9 of `docs/SCRIPT_BEST_PRACTICES.md`
while leaving `Waves 79–83C` 100% frozen (Rule 6) and composing their verified building blocks
directly without copy-paste (Rule 4). Supports arbitrary depth $L \in \{1, 2, 4, 6, 8, 12\}$ with
zero unused parameters so rapid `1L / 2L` Colab quantum-diffusion experiments transfer cleanly to
`8L / 12L` speedruns:

1. **Zero-FLOP Multi-Hash Causal Bigram Ket Bank (`MultiHashBigramKetBank`, `Design A`)**:
   - Computes $K_{\text{hash}} = 2$ universal prime hashes $(p_{k,1} x_{t-1} \oplus p_{k,2} x_t) \bmod 65,536$
     on valid intra-document bigrams (masked to `0` at $t = 0$ or across `<BOS>` boundaries for
     `0.0` cross-document leakage).
   - Lifts `256`-D hash rows through a `StiefelMuon` semi-orthogonal operator $U_{\text{hash}} \in
     \mathrm{St}(D, 256)$, normalizes each `32`-D ($\mathbb{C}^{16}$) head ket via `F.rms_norm`, and
     gates per head via `2 * sigmoid(W_gate x_wte[:32]) * head_scale`.
2. **Trace-Preserving Orthogonal Spherical Lindblad Channel (`apply_orthogonal_lindblad_ket_channel`)**:
   - Corrupts non-`<BOS>` input/prior kets during training via $|\tilde{\psi}_t^{(0)}\rangle =
     \sqrt{1 - \tau_t}|\psi_t^{(0)}\rangle + \sqrt{\tau_t}|\eta_{t,\perp}\rangle$ where $\langle
     \psi_t^{(0)}, \eta_{t,\perp}\rangle = 0$ and $\|\tilde{\psi}_t^{(0)}\|_{\text{RMS}} \equiv 1$,
     keeping `<BOS>` sink tokens and `CopyGate` `ket0` `100%` clean while annealing $\tau_{\max} \to 0$
     across WSD cooldown for zero train–eval shift.
3. **Unified Auxiliary Conditional Score-Matching & Deterministic $S \in \{0, 1, 2\}$ Euler–Riemannian Transport (`SphericalRiemannianScoreRefiner`, `Aux Ket-Flow` + `Design B`)**:
   - Learns a tangent-projected `StiefelMuon` Leaky-Boson + Complementary-Schur velocity operator
     $\mathcal{V}_{\theta}(|z\rangle, c_t, \tau) \in T_z\mathcal{S}$ ($\langle z, \mathcal{V}_{\theta}\rangle \equiv 0$).
   - Supervises $c_t$ during training on chordal-spherical interpolants toward detached target kets
     $|u_{\star}(t)\rangle = \operatorname{stopgrad}(\operatorname{RMSNorm}(w_{\text{head}}[y_t]))$
     across $\tau_t \sim \mathcal{U}[0, 1]$, and integrates $S \in \{0, 1, 2\}$ deterministic causal
     Euler–Riemannian steps at readout (`0` attention, `100%` normalized causal validation CE).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..optim.muon import StiefelMuon, StiefelMuonConfig
from .architecture_xray_diagnostics import FINEWEB_BOS_TOKEN_ID, VALID_FINEWEB_VOCAB_SIZE
from .wave77_baton_ladder_models import (
    MUP_BASE_REAL_DIM,
    W77_HEAD_BASE_LR_AT_D256,
    W77_MUON_BASE_LR,
    W77_MUON_MOMENTUM,
    W77_MUON_MOMENTUM_INIT,
    W77_SCALAR_BASE_LR,
    W77_WTE_BASE_LR,
)
from .wave77_quantum_routing_primitives import (
    COMPLEX_HEAD_DIM,
    build_bos_anchor_sink_doc_masks,
)
from .wave79_fused_schur_and_induction_baton import (
    W79_COPY_SCALAR_LR,
    FusedUnifiedBatonConfig,
    build_bos_doc_flex_block_mask,
)
from .wave80_wide_longctx_schur_baton import (
    W80_LONG_SEQ_LEN,
    W80_WIDTH_D512,
    Wave80ScaleVariantKind,
)
from .wave81_fp8_and_bos_packed_baton import LinearPrecisionMode, Wave81AcceleratedConfig
from .wave82_deep_wide_900m_baton import Wave82ZeroSyncDeepAdapter
from .wave83b_value_embed_and_gated_unet_baton import (
    BosonActivationKind,
    UNetSkipRoutingKind,
    W83B_GATE_PROJ_LR,
    W83B_GATE_SLICE_DIM,
    W83B_VE_BASE_LR,
    W83B_VE_INIT_STD,
    W83B_WSD_MIN_LR_FLOOR,
    Wave83BArchSpec,
    Wave83BValueEmbedGatedUNetBatonLM,
    apply_boson_mlp_envelope,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_105.md Section 3)
# ==============================================================================
W84_HASH_NUM_TABLES: int = 2
W84_HASH_BUCKETS: int = 65_536
W84_HASH_LOWRANK_DIM: int = 256
W84_HASH_PRIME_A: tuple[int, int] = (2654435761, 2246822519)
W84_HASH_PRIME_B: tuple[int, int] = (1597334677, 3266489917)
W84_HASH_INIT_STD: float = 0.50
W84_HASH_HEAD_INIT_SCALE: float = 0.35
W84_HASH_BASE_LR: float = 0.06

W84_LINDBLAD_TAU_MAX: float = 0.20
W84_DENOISE_LOSS_WEIGHT: float = 0.15
W84_DENOISE_TIME_FREQS: int = 16
W84_REFINER_EXPANSION: int = 2
W84_REFINER_DOWN_INIT_SCALE: float = 0.02
W84_FLOW_STEP_INIT_GAIN: float = 0.15

W84_FAST_DEFAULT_LAYERS: int = 2
W84_COLAB_FAST_SPEEDRUN_TOKENS: int = 300_000_000


# ==============================================================================
# Pillar 1: Strategy Enums & Frozen `Wave84DiffusionSpec` (Rules 2 & 3)
# ==============================================================================
class LexicalHashPriorKind(str, Enum):
    """Causal multi-token lexical ket prior strategy (`Design A`, Rule 3)."""

    NONE = "none"
    MULTI_HASH_BIGRAM = "multi_hash_bigram"


class LindbladCorruptionKind(str, Enum):
    """Input/prior ket Lindblad depolarizing corruption strategy (`Design A`, Rule 3)."""

    NONE = "none"
    ORTHOGONAL_QUENCH_ANNEALED = "orthogonal_quench_annealed"


class RiemannianRefinementKind(str, Enum):
    """Post-trunk conditional spherical score & Euler–Riemannian refinement mode (Rule 3)."""

    NONE = "none"
    AUX_SCORE_ONLY_S0 = "aux_score_only_s0"
    SHARED_EULER_S1 = "shared_euler_s1"
    PREDICTOR_CORRECTOR_S2 = "predictor_corrector_s2"


@dataclass(frozen=True)
class Wave84DiffusionSpec:
    """Frozen quantum-diffusion & backbone specification for `Wave 84` (`<= 8` fields, Rule 2)."""

    num_layers: int = W84_FAST_DEFAULT_LAYERS
    complex_dim: int = W80_WIDTH_D512
    seq_len: int = W80_LONG_SEQ_LEN
    num_ve_banks: int = 3
    hash_prior_mode: LexicalHashPriorKind = LexicalHashPriorKind.MULTI_HASH_BIGRAM
    lindblad_mode: LindbladCorruptionKind = LindbladCorruptionKind.ORTHOGONAL_QUENCH_ANNEALED
    refinement_mode: RiemannianRefinementKind = RiemannianRefinementKind.SHARED_EULER_S1
    lindblad_tau_max: float = W84_LINDBLAD_TAU_MAX


def resolve_wave84_ve_bank_map(
    num_layers: int,
    num_ve_banks: int,
) -> tuple[int | None, ...]:
    """Map layer `0..L-1` to `value_embeds` bank index supporting `1L / 2L / 8L / 12L` (`<= 8` args)."""
    n_lay = max(1, int(num_layers))
    if int(num_ve_banks) <= 0:
        return tuple(None for _ in range(n_lay))
    if n_lay == 1:
        return (0,)
    k_eff = min(int(num_ve_banks), n_lay // 2)
    mapping: list[int | None] = []
    for l_idx in range(n_lay):
        if l_idx < k_eff:
            mapping.append(l_idx)
        elif l_idx >= n_lay - k_eff:
            mapping.append((n_lay - 1) - l_idx)
        else:
            mapping.append(None)
    return tuple(mapping)


# ==============================================================================
# Pillar 2: `Design A` — Multi-Hash Causal Bigram Ket Bank & Orthogonal Lindblad Channel
# ==============================================================================
class MultiHashBigramKetBank(nn.Module):
    """Zero-matmul-lookup 2-prime causal bigram ket bank with `<BOS>` isolation & head RMSNorm."""

    def __init__(
        self,
        real_dim: int,
        num_buckets: int = W84_HASH_BUCKETS,
        lowrank_dim: int = W84_HASH_LOWRANK_DIM,
    ) -> None:
        super().__init__()
        self.real_dim = int(real_dim)
        self.head_real_dim = 2 * COMPLEX_HEAD_DIM
        self.num_heads = self.real_dim // self.head_real_dim
        self.num_buckets = int(num_buckets)
        self.lowrank_dim = min(int(lowrank_dim), self.real_dim)
        self.gate_slice_dim = min(W83B_GATE_SLICE_DIM, self.real_dim)

        self.hash_tables = nn.ModuleList(
            [nn.Embedding(self.num_buckets, self.lowrank_dim) for _ in range(W84_HASH_NUM_TABLES)]
        )
        for tbl in self.hash_tables:
            nn.init.normal_(tbl.weight, std=W84_HASH_INIT_STD)

        self.hash_lift = nn.Linear(self.lowrank_dim, self.real_dim, bias=False)
        nn.init.orthogonal_(self.hash_lift.weight)

        self.hash_gate_proj = nn.Linear(self.gate_slice_dim, self.num_heads, bias=False)
        nn.init.zeros_(self.hash_gate_proj.weight)
        self.hash_head_scale = nn.Parameter(
            torch.full((1, 1, self.num_heads, 1), W84_HASH_HEAD_INIT_SCALE, dtype=torch.float32)
        )

    def forward(self, idx: Tensor, x_wte: Tensor) -> Tensor:
        """Blend head-normalized causal bigram ket into `x_wte` with `0` `<BOS>` boundary leakage."""
        bsz, seq_len = idx.shape
        if seq_len <= 1:
            return F.rms_norm(x_wte, (self.real_dim,), eps=1.0e-6)

        prev_idx = torch.cat([idx[:, :1], idx[:, :-1]], dim=1)
        pos_gt0 = torch.ones((1, seq_len), dtype=torch.bool, device=idx.device)
        pos_gt0[:, 0] = False
        valid_bigram = (
            pos_gt0
            & (idx != FINEWEB_BOS_TOKEN_ID)
            & (prev_idx != FINEWEB_BOS_TOKEN_ID)
        )

        prev_i64 = prev_idx.to(torch.int64)
        curr_i64 = idx.to(torch.int64)
        bucket_mask = int(self.num_buckets - 1)
        use_bitmask = (self.num_buckets & bucket_mask) == 0

        summed_lowrank: Tensor | None = None
        for k_idx, tbl in enumerate(self.hash_tables):
            pa = int(W84_HASH_PRIME_A[k_idx])
            pb = int(W84_HASH_PRIME_B[k_idx])
            raw_h = (prev_i64 * pa) ^ (curr_i64 * pb)
            h_idx = (raw_h & bucket_mask) if use_bitmask else torch.remainder(raw_h, self.num_buckets)
            row = tbl(h_idx)
            summed_lowrank = row if summed_lowrank is None else (summed_lowrank + row)

        assert summed_lowrank is not None
        lifted = self.hash_lift(summed_lowrank.to(x_wte.dtype))
        lifted_heads = lifted.view(bsz, seq_len, self.num_heads, self.head_real_dim)
        norm_heads = F.rms_norm(lifted_heads, (self.head_real_dim,), eps=1.0e-6)

        wte_norm = F.rms_norm(x_wte, (self.real_dim,), eps=1.0e-6)
        gate = 2.0 * torch.sigmoid(
            self.hash_gate_proj(wte_norm[..., : self.gate_slice_dim]).float()
        ).unsqueeze(-1)
        scaled_heads = (gate * self.hash_head_scale).to(x_wte.dtype) * norm_heads.to(x_wte.dtype)
        masked_bigram = torch.where(
            valid_bigram.unsqueeze(-1),
            scaled_heads.reshape(bsz, seq_len, self.real_dim),
            torch.zeros_like(x_wte),
        )
        return F.rms_norm(x_wte + masked_bigram, (self.real_dim,), eps=1.0e-6)


def project_onto_ket_tangent_space(z_unit_rms: Tensor, vec: Tensor) -> Tensor:
    """Project `vec` `(..., D)` onto $T_z\\mathcal{S}$ so $\\langle z, v_{\\perp}\\rangle \\equiv 0$ (`<= 8` args)."""
    d_real = float(z_unit_rms.size(-1))
    zf = z_unit_rms.float()
    vf = vec.float()
    radial = ((zf * vf).sum(dim=-1, keepdim=True) / d_real) * zf
    return (vf - radial).to(vec.dtype)


def apply_orthogonal_lindblad_ket_channel(
    psi0: Tensor,
    idx: Tensor,
    tau_max: float,
) -> Tensor:
    """Apply exact unit-RMS orthogonal spherical Lindblad noise keeping `<BOS>` clean (`<= 8` args)."""
    t_max = max(0.0, min(0.95, float(tau_max)))
    psi_clean = F.rms_norm(psi0, (psi0.size(-1),), eps=1.0e-6)
    if t_max <= 0.0:
        return psi_clean

    bsz, seq_len, d_real = psi_clean.shape
    tau_t = torch.rand((bsz, seq_len, 1), device=psi_clean.device, dtype=torch.float32) * t_max
    non_bos = (idx != FINEWEB_BOS_TOKEN_ID).unsqueeze(-1)
    tau_eff = torch.where(non_bos, tau_t, torch.zeros_like(tau_t))

    zeta = torch.randn((bsz, seq_len, d_real), device=psi_clean.device, dtype=torch.float32)
    zeta_perp = project_onto_ket_tangent_space(psi_clean.float(), zeta)
    eta_perp = F.rms_norm(zeta_perp, (d_real,), eps=1.0e-6)

    mixed = (
        torch.sqrt(1.0 - tau_eff) * psi_clean.float()
        + torch.sqrt(tau_eff) * eta_perp
    )
    return mixed.to(psi0.dtype)


# ==============================================================================
# Pillar 3: `Aux Ket-Flow` & `Design B` — `SphericalRiemannianScoreRefiner`
# ==============================================================================
class _SingleStepRiemannianVelocityField(nn.Module):
    """Single `StiefelMuon` Leaky-Boson + Discrepancy-Phase tangent velocity operator $\\mathcal{V}_{\\theta}$."""

    def __init__(self, real_dim: int, time_freqs: int = W84_DENOISE_TIME_FREQS) -> None:
        super().__init__()
        self.real_dim = int(real_dim)
        self.hidden_dim = W84_REFINER_EXPANSION * self.real_dim
        self.time_freqs = int(time_freqs)

        freqs = (2.0 ** torch.arange(self.time_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("omega_freqs", freqs, persistent=False)

        init_std = 0.5 / math.sqrt(float(self.real_dim))
        self.proj_z = nn.Linear(self.real_dim, self.hidden_dim, bias=False)
        self.proj_c = nn.Linear(self.real_dim, self.hidden_dim, bias=False)
        self.proj_discrepancy = nn.Linear(self.real_dim, self.hidden_dim, bias=False)
        self.proj_time = nn.Linear(2 * self.time_freqs, self.hidden_dim, bias=False)
        self.vel_down = nn.Linear(self.hidden_dim, self.real_dim, bias=False)

        nn.init.normal_(self.proj_z.weight, std=init_std)
        nn.init.normal_(self.proj_c.weight, std=init_std)
        nn.init.normal_(self.proj_discrepancy.weight, std=init_std)
        nn.init.normal_(self.proj_time.weight, std=0.10 / math.sqrt(float(2 * self.time_freqs)))
        nn.init.normal_(
            self.vel_down.weight,
            std=W84_REFINER_DOWN_INIT_SCALE / math.sqrt(float(self.hidden_dim)),
        )

    def _encode_time_features(self, tau: Tensor, target_shape: tuple[int, int]) -> Tensor:
        """Compute `(B, T, 2 * F)` Fourier time features for scalar or `(B, T, 1)` `tau` (`<= 8` args)."""
        bsz, seq_len = target_shape
        if tau.ndim == 0:
            tau_bt1 = tau.view(1, 1, 1).expand(bsz, seq_len, 1).float()
        else:
            tau_bt1 = tau.float()
        angles = tau_bt1 * self.omega_freqs.view(1, 1, -1)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(self, z_ket: Tensor, ctx_ket: Tensor, tau: Tensor) -> Tensor:
        """Evaluate exact tangent velocity $\\mathcal{V}_{\\theta}(|z\\rangle, c_t, \\tau) \\in T_z\\mathcal{S}$."""
        bsz, seq_len, _ = z_ket.shape
        z_norm = F.rms_norm(z_ket, (self.real_dim,), eps=1.0e-6)
        c_norm = F.rms_norm(ctx_ket, (self.real_dim,), eps=1.0e-6)
        phi_t = self._encode_time_features(tau, (bsz, seq_len)).to(z_norm.dtype)

        # Quantum discrepancy ket p_odd = 0.5 * (c - z) drives error-correcting phase modulation
        p_odd = 0.5 * (c_norm - z_norm)
        u_pre = self.proj_z(z_norm) + self.proj_c(c_norm) + self.proj_time(phi_t)
        boson_amp = apply_boson_mlp_envelope(u_pre, BosonActivationKind.MONOTONE_LEAKY_BOSON)
        phase_mod = 1.0 + 0.25 * torch.tanh(self.proj_discrepancy(p_odd))
        v_raw = self.vel_down(boson_amp * phase_mod)
        return project_onto_ket_tangent_space(z_norm, v_raw)


class SphericalRiemannianScoreRefiner(nn.Module):
    """Unified conditional spherical score denoiser (`S=0`) & $S \\in \\{1, 2\\}$ Euler–Riemannian refiner."""

    def __init__(
        self,
        real_dim: int,
        mode: RiemannianRefinementKind,
        denoise_loss_weight: float = W84_DENOISE_LOSS_WEIGHT,
    ) -> None:
        super().__init__()
        self.real_dim = int(real_dim)
        self.mode = mode
        self.denoise_loss_weight = float(denoise_loss_weight)

        if mode == RiemannianRefinementKind.AUX_SCORE_ONLY_S0:
            self.num_flow_steps = 0
            n_ops = 1
        elif mode == RiemannianRefinementKind.SHARED_EULER_S1:
            self.num_flow_steps = 1
            n_ops = 1
        elif mode == RiemannianRefinementKind.PREDICTOR_CORRECTOR_S2:
            self.num_flow_steps = 2
            n_ops = 2
        else:
            raise ValueError(f"Unsupported SphericalRiemannianScoreRefiner mode: {mode}")

        self.velocity_fields = nn.ModuleList(
            [_SingleStepRiemannianVelocityField(self.real_dim) for _ in range(n_ops)]
        )
        if self.num_flow_steps > 0:
            self.flow_step_gains = nn.Parameter(
                torch.full((self.num_flow_steps,), W84_FLOW_STEP_INIT_GAIN, dtype=torch.float32)
            )
        else:
            self.register_parameter("flow_step_gains", None)

    def compute_conditional_denoise_loss(
        self,
        ctx_ket: Tensor,
        target_detector_ket: Tensor,
    ) -> Tensor:
        """Compute auxiliary conditional spherical tangent score-matching loss $\\mathcal{L}_{\\text{denoise}}$."""
        bsz, seq_len, d_real = ctx_ket.shape
        u_star = F.rms_norm(target_detector_ket.detach().float(), (d_real,), eps=1.0e-6)
        xi_noise = F.rms_norm(
            torch.randn((bsz, seq_len, d_real), device=ctx_ket.device, dtype=torch.float32),
            (d_real,),
            eps=1.0e-6,
        )
        tau = torch.rand((bsz, seq_len, 1), device=ctx_ket.device, dtype=torch.float32)
        psi_tau = F.rms_norm((1.0 - tau) * xi_noise + tau * u_star, (d_real,), eps=1.0e-6)
        v_target_perp = project_onto_ket_tangent_space(psi_tau, u_star)
        snr_weight = 0.5 + tau

        psi_in = psi_tau.to(ctx_ket.dtype)
        losses: list[Tensor] = []
        for vel_op in self.velocity_fields:
            v_pred = vel_op(psi_in, ctx_ket, tau).float()
            mse_bt = (snr_weight * (v_pred - v_target_perp).square()).mean()
            losses.append(mse_bt)
        return torch.stack(losses).mean()

    def transport_ket_deterministically(self, ctx_ket: Tensor) -> Tensor:
        """Integrate $S \\in \\{0, 1, 2\\}$ causal Euler–Riemannian steps along $\\mathcal{V}_{\\theta}$."""
        z = F.rms_norm(ctx_ket, (self.real_dim,), eps=1.0e-6)
        if self.num_flow_steps <= 0 or self.flow_step_gains is None:
            return z

        s_tot = float(self.num_flow_steps)
        for s_idx in range(self.num_flow_steps):
            tau_s = torch.tensor(
                float(1 + s_idx) / float(self.num_flow_steps + 1),
                device=z.device,
                dtype=torch.float32,
            )
            vel_op = self.velocity_fields[min(s_idx, len(self.velocity_fields) - 1)]
            v_tan = vel_op(z, ctx_ket, tau_s)
            dt_gain = (self.flow_step_gains[s_idx] / s_tot).to(z.dtype)
            z = F.rms_norm(z + dt_gain * v_tan, (self.real_dim,), eps=1.0e-6)
        return z


# ==============================================================================
# Pillar 4: `Wave84QuantumDenoiserBatonLM`, Optimizers, & Zero-Sync Adapter
# ==============================================================================
class Wave84QuantumDenoiserBatonLM(Wave83BValueEmbedGatedUNetBatonLM):
    """`Wave 84` Quantum Lindblad U-Net Denoiser + Auxiliary Score-Matching + Riemannian Flow LM."""

    def __init__(
        self,
        cfg: FusedUnifiedBatonConfig,
        w81_cfg: Wave81AcceleratedConfig,
        arch_spec: Wave83BArchSpec,
        diff_spec: Wave84DiffusionSpec,
    ) -> None:
        super().__init__(cfg, w81_cfg, arch_spec)
        self.diff_spec = diff_spec
        self.current_lindblad_tau_max: float = (
            float(diff_spec.lindblad_tau_max)
            if diff_spec.lindblad_mode == LindbladCorruptionKind.ORTHOGONAL_QUENCH_ANNEALED
            else 0.0
        )
        self._last_denoise_loss_value: float = 0.0

        # Ensure `1L / 2L` fast-loop experiments have zero unused U-Net skip parameters
        if self.num_layers < 4:
            self.gated_unet_skips = None
            self.register_parameter("skip_weights", None)

        # Support `ve` bank on `1L` as well as `2L..12L`
        if self.num_layers == 1 and int(diff_spec.num_ve_banks) >= 1 and self.effective_ve_banks == 0:
            self.layer_to_ve_bank = (0,)
            self.effective_ve_banks = 1
            head_vocab = self.lm_head.weight.size(0)
            ve0 = nn.Embedding(head_vocab, self.real_dim)
            nn.init.normal_(ve0.weight, std=W83B_VE_INIT_STD)
            if head_vocab > VALID_FINEWEB_VOCAB_SIZE:
                with torch.no_grad():
                    ve0.weight[VALID_FINEWEB_VOCAB_SIZE:].zero_()
            self.value_embeds = nn.ModuleList([ve0])
            blk0 = self.blocks[0]
            blk0.has_ve_bank = True
            blk0.ve_gate = nn.Linear(blk0.gate_slice_dim, blk0.num_heads, bias=False)
            nn.init.zeros_(blk0.ve_gate.weight)
            blk0.ve_head_scale = nn.Parameter(
                torch.full((1, blk0.num_heads, 1, 1), 0.50, dtype=torch.float32)
            )

        if diff_spec.hash_prior_mode == LexicalHashPriorKind.MULTI_HASH_BIGRAM:
            self.hash_ket_bank: MultiHashBigramKetBank | None = MultiHashBigramKetBank(self.real_dim)
        else:
            self.hash_ket_bank = None

        if diff_spec.refinement_mode != RiemannianRefinementKind.NONE:
            self.score_refiner: SphericalRiemannianScoreRefiner | None = (
                SphericalRiemannianScoreRefiner(
                    real_dim=self.real_dim,
                    mode=diff_spec.refinement_mode,
                    denoise_loss_weight=W84_DENOISE_LOSS_WEIGHT,
                )
            )
        else:
            self.score_refiner = None

    def set_lindblad_tau_max(self, tau_max: float) -> None:
        """Update active training Lindblad depolarizing noise ceiling (`<= 8` args)."""
        if self.diff_spec.lindblad_mode == LindbladCorruptionKind.NONE:
            self.current_lindblad_tau_max = 0.0
        else:
            self.current_lindblad_tau_max = max(0.0, min(0.95, float(tau_max)))

    def _prepare_denoiser_input_kets(
        self,
        idx: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Compute `x_0` with optional causal bigram hash prior + training Lindblad corruption."""
        x_0, ket0_re, ket0_im, same_prev = self._embed_and_smear(idx)
        if self.hash_ket_bank is not None:
            x_0 = self.hash_ket_bank(idx, x_0)
        if (
            self.training
            and self.diff_spec.lindblad_mode == LindbladCorruptionKind.ORTHOGONAL_QUENCH_ANNEALED
            and self.current_lindblad_tau_max > 0.0
        ):
            x_0 = apply_orthogonal_lindblad_ket_channel(x_0, idx, self.current_lindblad_tau_max)
        return x_0, ket0_re, ket0_im, same_prev

    def encode_trunk_features(
        self,
        idx: Tensor,
        targets_for_mtp: Tensor | None = None,
        force_eager: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """Encode `idx` via Lindblad denoiser trunk + Aux Score-Matching + Riemannian transport."""
        _, seq_len = idx.shape
        x_0, ket0_re, ket0_im, same_prev = self._prepare_denoiser_input_kets(idx)
        mask_pack = build_bos_anchor_sink_doc_masks(idx)
        cos_4d, sin_4d = self._get_rope_cos_sin(seq_len, idx.device)

        flex_bm = None
        if self.cfg.attn_backend == "auto_flex" and not force_eager:
            flex_bm = build_bos_doc_flex_block_mask(idx)
        dense_doc_mask: Tensor | None = None
        if flex_bm is None:
            t_idx = torch.arange(seq_len, device=idx.device).unsqueeze(1)
            s_idx = torch.arange(seq_len, device=idx.device).unsqueeze(0)
            dense_doc_mask = ((s_idx <= t_idx).unsqueeze(0) & mask_pack.doc_same).unsqueeze(1)

        can_compile = (
            self._compiled_ve_trunk_fn is not None
            and idx.is_cuda
            and not force_eager
            and all(
                blk.in_attn_schur is None or blk.in_attn_schur.eval_channel_mode == "normal"
                for blk in self.blocks
            )
        )
        if can_compile:
            x = self._compiled_ve_trunk_fn(
                idx, x_0, cos_4d, sin_4d, flex_bm, dense_doc_mask, same_prev
            )
        else:
            x = self._run_ve_unet_blocks_pure(
                idx, x_0, cos_4d, sin_4d, flex_bm, dense_doc_mask, same_prev
            )

        aux_loss: Tensor | None = None
        if self.causal_mtp_sweep is not None:
            fut_emb = self.wte_ket(targets_for_mtp).detach() if targets_for_mtp is not None else None
            delta_mtp, aux_loss = self.causal_mtp_sweep(x, fut_emb, targets_for_mtp)
            x = x + delta_mtp

        ctx_ket = F.rms_norm(x, (self.real_dim,), eps=1.0e-6)
        x_final = ctx_ket

        if self.score_refiner is not None:
            if self.training and targets_for_mtp is not None:
                tgt_det = F.embedding(targets_for_mtp, self.lm_head.weight.detach())
                denoise_loss = self.score_refiner.compute_conditional_denoise_loss(ctx_ket, tgt_det)
                self._last_denoise_loss_value = float(denoise_loss.detach().item())
                weighted_denoise = self.score_refiner.denoise_loss_weight * denoise_loss
                aux_loss = weighted_denoise if aux_loss is None else (aux_loss + weighted_denoise)
            x_final = self.score_refiner.transport_ket_deterministically(ctx_ket)

        copy_log_odds, copy_conf = self.copy_gate(
            idx, ket0_re, ket0_im, x_final, mask_pack.doc_same, self.online_uni_token_probs
        )
        return x_final, copy_log_odds, copy_conf, aux_loss

    @torch.no_grad()
    def inspect_conditional_denoising_and_geodesic_telemetry(
        self,
        x_eval: Tensor,
        y_eval: Tensor,
        micro_batch: int = 4,
    ) -> dict[str, Any]:
        """Measure conditional tangent score cosine across $\\tau \\in [0.1, 0.9]$ & geodesic step angles."""
        was_tr = self.training
        self.eval()
        dev = next(self.parameters()).device
        xb = x_eval[: max(1, min(int(micro_batch), int(x_eval.size(0))))].to(dev)
        yb = y_eval[: int(xb.size(0))].to(dev)
        amp_on = dev.type == "cuda"

        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
            x_0, _, _, same_prev = self._prepare_denoiser_input_kets(xb)
            mask_pack = build_bos_anchor_sink_doc_masks(xb)
            cos_4d, sin_4d = self._get_rope_cos_sin(int(xb.size(1)), dev)
            t_i = torch.arange(int(xb.size(1)), device=dev).unsqueeze(1)
            s_i = torch.arange(int(xb.size(1)), device=dev).unsqueeze(0)
            dense_mask = ((s_i <= t_i).unsqueeze(0) & mask_pack.doc_same).unsqueeze(1)
            x = self._run_ve_unet_blocks_pure(xb, x_0, cos_4d, sin_4d, None, dense_mask, same_prev)
            if self.causal_mtp_sweep is not None:
                delta_mtp, _ = self.causal_mtp_sweep(x, None, None)
                x = x + delta_mtp
            ctx_ket = F.rms_norm(x, (self.real_dim,), eps=1.0e-6)

            tau_cosines: dict[str, float] = {}
            step_angles_deg: list[float] = []
            flow_gains: list[float] = []

            if self.score_refiner is not None:
                u_star = F.rms_norm(
                    F.embedding(yb, self.lm_head.weight).float(), (self.real_dim,), eps=1.0e-6
                )
                xi = F.rms_norm(torch.randn_like(u_star), (self.real_dim,), eps=1.0e-6)
                vel0 = self.score_refiner.velocity_fields[0]
                for tau_probe in (0.1, 0.3, 0.5, 0.7, 0.9):
                    t_scalar = torch.tensor(tau_probe, device=dev, dtype=torch.float32)
                    psi_t = F.rms_norm(
                        (1.0 - tau_probe) * xi + tau_probe * u_star, (self.real_dim,), eps=1.0e-6
                    )
                    v_tgt = project_onto_ket_tangent_space(psi_t, u_star)
                    v_prd = vel0(psi_t.to(ctx_ket.dtype), ctx_ket, t_scalar).float()
                    cos_v = F.cosine_similarity(v_prd, v_tgt, dim=-1, eps=1.0e-6).mean().item()
                    tau_cosines[f"tau_{tau_probe:.1f}"] = round(float(cos_v), 5)

                if (
                    self.score_refiner.num_flow_steps > 0
                    and self.score_refiner.flow_step_gains is not None
                ):
                    flow_gains = [
                        round(float(g), 5)
                        for g in self.score_refiner.flow_step_gains.detach().float().cpu().tolist()
                    ]
                    z_cur = ctx_ket
                    s_tot = float(self.score_refiner.num_flow_steps)
                    for s_i_step in range(self.score_refiner.num_flow_steps):
                        t_s = torch.tensor(
                            float(1 + s_i_step) / float(self.score_refiner.num_flow_steps + 1),
                            device=dev,
                            dtype=torch.float32,
                        )
                        v_op = self.score_refiner.velocity_fields[
                            min(s_i_step, len(self.score_refiner.velocity_fields) - 1)
                        ]
                        v_tan = v_op(z_cur, ctx_ket, t_s)
                        dt_g = (self.score_refiner.flow_step_gains[s_i_step] / s_tot).to(z_cur.dtype)
                        z_nxt = F.rms_norm(z_cur + dt_g * v_tan, (self.real_dim,), eps=1.0e-6)
                        cos_step = (
                            (z_cur.float() * z_nxt.float()).mean(dim=-1).clamp(-1.0, 1.0)
                        )
                        ang_deg = (torch.acos(cos_step) * (180.0 / math.pi)).mean().item()
                        step_angles_deg.append(round(float(ang_deg), 4))
                        z_cur = z_nxt

        if was_tr:
            self.train()
        return {
            "hash_prior_mode": self.diff_spec.hash_prior_mode.value,
            "lindblad_mode": self.diff_spec.lindblad_mode.value,
            "refinement_mode": self.diff_spec.refinement_mode.value,
            "last_train_denoise_loss": round(self._last_denoise_loss_value, 5),
            "conditional_score_cosine_by_tau": tau_cosines,
            "riemannian_step_angles_deg": step_angles_deg,
            "flow_step_gains": flow_gains,
        }


def build_wave84_mup_optimizers(
    model: Wave84QuantumDenoiserBatonLM,
    warmup_steps: int = 200,
) -> list[torch.optim.Optimizer]:
    """Partition trunk + `hash_lift` + `score_refiner` 2D operators into `StiefelMuon`, tables into `Adam`."""
    muon_params: list[nn.Parameter] = []
    wte_params: list[nn.Parameter] = [model.wte_ket.weight]
    head_params: list[nn.Parameter] = [model.lm_head.weight]
    ve_params: list[nn.Parameter] = [ve.weight for ve in model.value_embeds]
    hash_table_params: list[nn.Parameter] = (
        [tbl.weight for tbl in model.hash_ket_bank.hash_tables]
        if model.hash_ket_bank is not None
        else []
    )
    gate_proj_params: list[nn.Parameter] = []
    copy_params: list[nn.Parameter] = []
    scalar_params: list[nn.Parameter] = []

    excluded_ids = (
        {id(model.wte_ket.weight), id(model.lm_head.weight)}
        | {id(p) for p in ve_params}
        | {id(p) for p in hash_table_params}
    )
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in excluded_ids:
            continue
        if (
            "ve_gate." in name
            or "skip_gate_proj." in name
            or "hash_gate_proj." in name
            or "proj_time." in name
        ):
            gate_proj_params.append(p)
        elif (
            p.ndim >= 2
            and min(p.shape[-2], p.shape[-1]) >= 8
            and "ctx_gate_proj" not in name
            and "smear_gate" not in name
        ):
            muon_params.append(p)
        elif name.startswith("copy_gate."):
            copy_params.append(p)
        else:
            scalar_params.append(p)

    muon_opt = StiefelMuon(
        muon_params,
        lr=W77_MUON_BASE_LR,
        momentum=W77_MUON_MOMENTUM,
        weight_decay=0.01,
        decay_mode="cautious",
        aspect_scale=True,
        config=StiefelMuonConfig(
            nesterov=True,
            ns_steps=5,
            polar_method="polar_express",
            stiefel_penalty=0.0,
            use_normuon=True,
            use_twin_rail=False,
        ),
        momentum_warmup_steps=max(10, int(warmup_steps)),
        momentum_init=W77_MUON_MOMENTUM_INIT,
        ema_momentum=True,
        batched_ns=True,
    )

    head_lr = W77_HEAD_BASE_LR_AT_D256 * (float(MUP_BASE_REAL_DIM) / float(model.real_dim))
    is_cuda = next(model.parameters()).is_cuda
    adam_groups: list[dict[str, Any]] = [
        {"params": head_params, "lr": head_lr, "group_name": "lm_head"},
        {"params": wte_params, "lr": W77_WTE_BASE_LR, "group_name": "wte_ket"},
    ]
    if ve_params:
        adam_groups.append({"params": ve_params, "lr": W83B_VE_BASE_LR, "group_name": "value_embeds"})
    if hash_table_params:
        adam_groups.append(
            {"params": hash_table_params, "lr": W84_HASH_BASE_LR, "group_name": "hash_ket_tables"}
        )
    if gate_proj_params:
        adam_groups.append(
            {"params": gate_proj_params, "lr": W83B_GATE_PROJ_LR, "group_name": "gates_and_time_proj"}
        )
    if copy_params:
        adam_groups.append(
            {"params": copy_params, "lr": W79_COPY_SCALAR_LR, "group_name": "copy_gate_scalars"}
        )
    if scalar_params:
        adam_groups.append(
            {"params": scalar_params, "lr": W77_SCALAR_BASE_LR, "group_name": "scalars"}
        )

    adam_opt = torch.optim.Adam(
        adam_groups,
        betas=(0.80, 0.95),
        eps=1.0e-8,
        fused=is_cuda,
    )
    return [muon_opt, adam_opt]


class Wave84ZeroSyncDenoiserAdapter(Wave82ZeroSyncDeepAdapter):
    """`Wave 84` adapter annealing Lindblad $\\tau_{\\max} \\to 0$ across WSD cooldown."""

    def __init__(
        self,
        key: str,
        label: str,
        model: Wave84QuantumDenoiserBatonLM,
        optimizers: list[torch.optim.Optimizer],
        device: torch.device,
        micro_batch_size: int = 8,
        wsd_cooldown_fraction: float = 0.30,
        wsd_min_lr_floor: float = W83B_WSD_MIN_LR_FLOOR,
    ) -> None:
        super().__init__(
            key=key,
            label=label,
            model=model,
            optimizers=optimizers,
            device=device,
            micro_batch_size=micro_batch_size,
            use_wsd_schedule=True,
            lr_scale=1.0,
        )
        self.w83b_model = model
        self.w84_model = model
        self.wsd_cooldown_fraction = max(0.05, min(0.60, float(wsd_cooldown_fraction)))
        self.wsd_min_lr_floor = max(0.0, min(0.20, float(wsd_min_lr_floor)))

    def parameter_breakdown(self) -> dict[str, int]:
        """Count `total_params`, `trunk_params`, and `vocab_params` (`wte + head + ve + hash_tables`)."""
        total = sum(p.numel() for p in self.w84_model.parameters())
        vocab = self.w84_model.wte_ket.weight.numel() + self.w84_model.lm_head.weight.numel()
        vocab += sum(ve.weight.numel() for ve in self.w84_model.value_embeds)
        if self.w84_model.hash_ket_bank is not None:
            vocab += sum(tbl.weight.numel() for tbl in self.w84_model.hash_ket_bank.hash_tables)
        return {
            "total_params": int(total),
            "trunk_params": int(total - vocab),
            "vocab_params": int(vocab),
        }

    def compute_tau_wsd_multiplier(self, step: int, tau_progress: float) -> float:
        """Compute warmup + WSD cooldown multiplier while annealing Lindblad $\\tau_{\\max} \\to 0$."""
        quench_tau = 1.0 - self.wsd_cooldown_fraction
        if tau_progress <= quench_tau:
            self.w84_model.set_lindblad_tau_max(self.w84_model.diff_spec.lindblad_tau_max)
        else:
            q_prog = min(1.0, (float(tau_progress) - quench_tau) / max(1.0e-6, self.wsd_cooldown_fraction))
            self.w84_model.set_lindblad_tau_max(
                self.w84_model.diff_spec.lindblad_tau_max * (1.0 - q_prog)
            )

        if step <= self.warmup_steps:
            return float(step) / float(max(1, self.warmup_steps))
        if tau_progress <= quench_tau:
            return 1.0
        q_prog = min(1.0, (float(tau_progress) - quench_tau) / max(1.0e-6, self.wsd_cooldown_fraction))
        flr = self.wsd_min_lr_floor
        return max(flr, 1.0 - (1.0 - flr) * q_prog)


def build_wave84_denoiser_adapter(
    diff_spec: Wave84DiffusionSpec,
    precision_mode: LinearPrecisionMode,
    device: torch.device,
    micro_batch_size: int = 8,
    warmup_steps: int = 100,
    wsd_cooldown_fraction: float = 0.30,
    compile_cuda: bool = True,
    seed: int = 1337,
) -> Wave84ZeroSyncDenoiserAdapter:
    """Instantiate `Wave84QuantumDenoiserBatonLM` for any depth $L \\ge 1$ cleanly (`<= 8` args)."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    is_cuda = device.type == "cuda"
    do_compile = bool(compile_cuda and is_cuda)
    skip_mode = (
        UNetSkipRoutingKind.RMS_MATCHED_HEAD_GATED
        if int(diff_spec.num_layers) >= 4
        else UNetSkipRoutingKind.SCALAR_LEGACY
    )
    arch_spec = Wave83BArchSpec(
        boson_activation=BosonActivationKind.MONOTONE_LEAKY_BOSON,
        unet_skip_mode=skip_mode,
        num_ve_banks=int(diff_spec.num_ve_banks),
        precision_mode=precision_mode,
        compile_backbone=do_compile,
        compile_epilogue=False,
        wsd_min_lr_floor=W83B_WSD_MIN_LR_FLOOR,
    )
    fused_cfg = FusedUnifiedBatonConfig(
        vocab_size=VALID_FINEWEB_VOCAB_SIZE,
        complex_dim=int(diff_spec.complex_dim),
        num_layers=int(diff_spec.num_layers),
        schur_mode="in_attn_head_pair",
        use_horizon_mtp_mps=True,
        attn_backend="auto_flex",
        compile_backbone=do_compile,
    )
    w81_cfg = Wave81AcceleratedConfig(
        base_variant=Wave80ScaleVariantKind.S3_D512_6L_T1024,
        precision_mode=precision_mode,
        rms_matched_schur=True,
        compile_backbone=do_compile,
        num_layers_override=int(diff_spec.num_layers),
    )
    model = Wave84QuantumDenoiserBatonLM(
        cfg=fused_cfg,
        w81_cfg=w81_cfg,
        arch_spec=arch_spec,
        diff_spec=diff_spec,
    ).to(device)
    if do_compile:
        model.enable_compilation()

    opts = build_wave84_mup_optimizers(model, warmup_steps=warmup_steps)
    key = (
        f"w84_{diff_spec.num_layers}l_d{diff_spec.complex_dim}"
        f"_{diff_spec.hash_prior_mode.value}_{diff_spec.lindblad_mode.value}"
        f"_{diff_spec.refinement_mode.value}"
    )
    label = (
        f"W84 Quantum Denoiser ({diff_spec.num_layers}L, d={diff_spec.complex_dim}, "
        f"hash={diff_spec.hash_prior_mode.value}, lindblad={diff_spec.lindblad_mode.value}, "
        f"flow={diff_spec.refinement_mode.value})"
    )
    adapter = Wave84ZeroSyncDenoiserAdapter(
        key=key,
        label=label,
        model=model,
        optimizers=opts,
        device=device,
        micro_batch_size=int(micro_batch_size),
        wsd_cooldown_fraction=wsd_cooldown_fraction,
        wsd_min_lr_floor=W83B_WSD_MIN_LR_FLOOR,
    )
    adapter.warmup_steps = int(warmup_steps)
    return adapter
