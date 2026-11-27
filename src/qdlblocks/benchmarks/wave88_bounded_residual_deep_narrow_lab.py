r"""Wave 88 ODE-Bounded Residual Highway, Norm-Preserving U-Net Skip Bridges, & Peri-Norm Sublayer Envelopes (`EXPERIMENT_PLAN_109.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 88` (`EXPERIMENT_PLAN_109.md`), directly solving the `bfloat16` mantissa swamping
mechanism discovered by `Script 2` (`scripts/depth_scaling_law_and_skip_jacobian_inspector.py`) in
`Wave 87` (`EXPERIMENT_PLAN_108.md`), while obeying Rules 1–9 of `docs/SCRIPT_BEST_PRACTICES.md`
and leaving `Waves 77–86` frozen (Rule 6):

1. **Root Cause Solved (`bfloat16` Mantissa Swamping at $L \ge 16$)**:
   - In `Waves 83B–87`, unconstrained `block_lambdas` ($\lambda_x \in \mathbb{R}$) interacted with
     0-homogeneous final `RMSNorm` and non-convex `RMSMatchedHeadGatedUNetSkip`
     ($\mathbf{x}_{\text{dec}} + g\,\mathbf{x}_{\text{enc, matched}}$, which multiplied norm by
     $1 + g \approx 1.98\times$ per bottleneck bridge) to inflate `out_rms` to
     `1.36e11` (`16L`), `7.08e12` (`20L`), and `1.31e15` (`24L`).
   - Once $\|\mathbf{h}_{\text{in}}^{(\ell)}\|_{\text{rms}} \gg 2^8 \|\Delta_{\text{sublayer}}^{(\ell)}\|_{\text{rms}}$,
     `bfloat16` (`7` mantissa bits) discarded 100% of upper-decoder sublayer updates
     (`grad_rms_min_over_max == 0.0000`, `jacobian_min_over_max == 0.0000`).

2. **Three ODE-Stable Residual & U-Net Skip Invariants Across Arbitrary Depth $L$**:
   - **ODE-Bounded Highway Retention ($\ell > 0$, exact $\mathbf{x}_{\text{in}}^{(0)} = \mathbf{x}_0$ at $\ell = 0$)**:
     $\lambda_x^{(\ell)} = 1 - \frac{1}{L}\sigma(-\tilde{\lambda}_x^{(\ell)}) \in [1 - 1/L,\, 1]$
     ($\prod \lambda_x^{(\ell)} \in [e^{-1}, 1]$) and scale-commensurate anchor mix
     $\lambda_{x_0}^{(\ell)} = \frac{2}{L}\tanh(\tilde{\lambda}_{x_0}^{(\ell)})$.
   - **Norm-Preserving Depth-Scaled U-Net Skip (`NormPreservingHeadGatedUNetSkip`)**:
     Caps per-bridge skip openness at $g_{\max}(L) = \min(0.50, 2.0 / \max(1, L // 2))$ and
     re-normalizes `torch.lerp(x_dec, enc_matched, gates)` back to exact detached tokenwise
     $\|\mathbf{x}_{\text{dec}}\|_{\text{rms}}$ (or unit Ket sphere in `R2`).
   - **Strategy Selector `Wave88ResidualEnvelopeMode` (`Rule 3`)**:
     `ODE_BOUNDED_HIGHWAY` (`R1`), `SPHERICAL_KET_GEODESIC` (`R2`), and `PERI_NORM_ODE_HIGHWAY` (`R3`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.attention.flex_attention import BlockMask
import torch.nn.functional as F

from .active_compute_and_eval_normalizer import (
    compute_active_dense_tflops, count_active_dense_and_sparse_params,
)
from .architecture_mechanistic_probes import fit_early_powerlaw_asymptote
from .architecture_xray_diagnostics import (
    REPO_ROOT, VALID_FINEWEB_VOCAB_SIZE, build_empirical_zipf_decile_map, compute_stratified_nat_gap_xray,
)
from .experiment_logger import ExperimentIntentSpec
from .shard0_representative_slice_calibrator import load_representative_shard0_64k_eval_pack
from .wave77_quantum_routing_primitives import COMPLEX_HEAD_DIM
from .wave79_fused_schur_and_induction_baton import FusedUnifiedBatonConfig
from .wave80_scaling_runner import evaluate_wave80_chunked_official_shard0_validation
from .wave80_wide_longctx_schur_baton import Wave80ScaleVariantKind
from .wave81_fp8_and_bos_packed_baton import (
    BOSAlignedMultiShardStreamer, FINEWEB_CACHE_DIR_900M, LinearPrecisionMode,
    PackingStrategyMode, Wave81AcceleratedConfig,
)
from .wave82_thermal_batch_controller_and_dist_muon import (
    DynamicThermalGapBatchController, ThermalBatchControllerConfig,
    W82_DEFAULT_STR_THRESHOLD, W82_MAX_LR_MULTIPLIER,
)
from .wave83b_value_embed_and_gated_unet_baton import (
    BosonActivationKind, UNetSkipRoutingKind, W83B_GATE_SLICE_DIM, W83B_WSD_MIN_LR_FLOOR,
    Wave83BArchSpec, Wave83BValueEmbedSchurBlock, apply_boson_mlp_envelope,
)
from .wave83c_deep12l_256k_colab_runner import (
    ColabMirroredExperimentLogger, _certify_inmemory_trajectory_soup,
)
from .wave84_lindblad_denoiser_and_riemannian_flow import (
    LexicalHashPriorKind, LindbladCorruptionKind, RiemannianRefinementKind, Wave84DiffusionSpec,
    Wave84QuantumDenoiserBatonLM, Wave84ZeroSyncDenoiserAdapter, build_wave84_mup_optimizers,
)
from .wave85_branched_cooldown_counterfactual import (
    PolymorphicZeroAllocEMATracker, W85_XRAY_VAL_TOKENS, eval_polymorphic_xray_ce_and_top1,
)
from .wave85_unified_12l_ketflow_2048_runner import (
    discover_multi_shard_fineweb_paths, ensure_multi_shard_fineweb_cached, load_shard0_eval_pack_for_seq_len,
)
from .wave86_deep_rapid_ketflow_runner import (
    DepthMuPScalingMode, W86_SCREENING_VAL_TOKENS_64K, apply_depth_mup_trunk_muon_scaling_,
)
from .wave87_depth_aspect_and_jacobian_lab import (
    DEFAULT_W87_CKPT_DIR, W87_COOLDOWN_FRACTION_40, W87_LOCAL_INIT_BATCH_TOKENS, W87_WARMUP_STEPS_LOCAL,
    Wave87LocalRuntimeSpec, _PerBlockCompiledTrunkRunner, fit_depth_and_aspect_scaling_laws,
    inspect_model_skip_gates_and_jacobians, resolve_wave87_local_micro_batch_size,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_109.md Section 3)
# ==============================================================================
W88_SCREEN_TOKENS_4M: int = 4_194_304
W88_DEFAULT_TARGET_TOKENS: int = 25_165_824
W88_MAX_HIGHWAY_DECAY_PER_DEPTH: float = 1.0
W88_INIT_HIGHWAY_RETENTION_LOGIT: float = 2.0
W88_MAX_X0_MIX_PER_DEPTH: float = 2.0
W88_MAX_SKIP_INTEGRATED_BUDGET: float = 2.0
W88_MAX_SKIP_GATE_CAP: float = 0.50
W88_SKIP_INIT_LOGIT: float = -0.85
W88_INIT_SUBLAYER_GAIN: float = 0.50
W88_MAX_SUBLAYER_GAIN: float = 4.0
W88_PERI_NORM_EPS: float = 1.0e-5
W88_MAX_HEALTHY_OUT_RMS: float = 350.0

DEFAULT_W88_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "wave88"


class Wave88ResidualEnvelopeMode(str, Enum):
    """Anti-swamping residual highway & sublayer envelope strategy selector (Rule 3)."""

    ODE_BOUNDED_HIGHWAY = "r1_ode_bounded_highway"
    SPHERICAL_KET_GEODESIC = "r2_spherical_ket_geodesic"
    PERI_NORM_ODE_HIGHWAY = "r3_peri_norm_ode_highway"


class Wave88AspectVariant(str, Enum):
    """Controlled `Wave 88` Deep-Narrow vs. Shallow-Wide study arms (Rule 3)."""

    W88A_24L_D128 = "w88a_24l_d128_ve4_bounded_ketflow_t1024_local_wsd"
    W88B_16L_D192 = "w88b_16l_d192_ve3_bounded_ketflow_t1024_local_wsd"
    W88C_20L_D256 = "w88c_20l_d256_ve4_bounded_ketflow_t1024_local_wsd"
    W88D_6L_D256 = "w88d_6l_d256_ve2_bounded_ketflow_t1024_local_wsd"


@dataclass(frozen=True)
class Wave88AspectArmSpec:
    """Architectural specification for one `Wave 88` `(L, d)` study arm (`<= 8` fields, Rule 2)."""

    variant: Wave88AspectVariant
    num_layers: int
    complex_dim: int
    num_ve_banks: int
    matched_w87_key: str
    role_description: str
    default_micro_batch: int = 8


def get_wave88_aspect_arm_spec(variant: Wave88AspectVariant) -> Wave88AspectArmSpec:
    """Resolve `Wave88AspectArmSpec` for a `Wave88AspectVariant` enum (`<= 8` args)."""
    table: dict[Wave88AspectVariant, Wave88AspectArmSpec] = {
        Wave88AspectVariant.W88A_24L_D128: Wave88AspectArmSpec(
            Wave88AspectVariant.W88A_24L_D128, 24, 128, 4,
            "w87b_24l_d128_ve4_ketflow_t1024_local_wsd",
            "Ultra-Deep Narrow anti-swamping 4x depth at d=128 (24L, d=128, D/L=10.7)", 16,
        ),
        Wave88AspectVariant.W88B_16L_D192: Wave88AspectArmSpec(
            Wave88AspectVariant.W88B_16L_D192, 16, 192, 3,
            "w87d_16l_d192_ve3_ketflow_t1024_local_wsd",
            "Iso-FLOP Deep-Narrow anti-swamping challenger vs 6L d=256 (16L, d=192, D/L=24.0)", 8,
        ),
        Wave88AspectVariant.W88C_20L_D256: Wave88AspectArmSpec(
            Wave88AspectVariant.W88C_20L_D256, 20, 256, 4,
            "w87e_20l_d256_ve4_ketflow_t1024_local_wsd",
            "Deep Medium anti-swamping twin of W86A (20L, d=256, D/L=25.6)", 8,
        ),
        Wave88AspectVariant.W88D_6L_D256: Wave88AspectArmSpec(
            Wave88AspectVariant.W88D_6L_D256, 6, 256, 2,
            "w87c_6l_d256_ve2_ketflow_t1024_local_wsd",
            "Shallow-Medium within-family control (6L, d=256, D/L=85.3)", 8,
        ),
    }
    return table[variant]


# ==============================================================================
# Pillar 1: Norm-Preserving U-Net Skip & ODE-Bounded / Peri-Norm Schur Blocks
# ==============================================================================
def compute_depth_scaled_max_skip_gate(num_layers: int) -> float:
    """Compute ODE-bounded per-bridge U-Net skip cap $g_{\\max}(L) = \\min(0.50, 2 / \\max(1, L//2))$."""
    n_bridges = max(1, int(num_layers) // 2)
    return min(W88_MAX_SKIP_GATE_CAP, W88_MAX_SKIP_INTEGRATED_BUDGET / float(n_bridges))


class NormPreservingHeadGatedUNetSkip(nn.Module):
    """Tokenwise RMS-preserving per-head gated U-Net skip bridge (`0` bottleneck norm inflation)."""

    def __init__(
        self,
        real_dim: int,
        num_layers: int,
        unit_sphere_output: bool = False,
    ) -> None:
        super().__init__()
        self.real_dim = int(real_dim)
        self.head_real_dim = 2 * COMPLEX_HEAD_DIM
        self.num_heads = self.real_dim // self.head_real_dim
        self.slice_dim = min(W83B_GATE_SLICE_DIM, self.real_dim)
        self.max_gate = compute_depth_scaled_max_skip_gate(num_layers)
        self.unit_sphere_output = bool(unit_sphere_output)

        self.skip_gate_proj = nn.Linear(self.slice_dim, self.num_heads, bias=False)
        nn.init.zeros_(self.skip_gate_proj.weight)
        self.skip_bias = nn.Parameter(
            torch.full((self.num_heads,), W88_SKIP_INIT_LOGIT, dtype=torch.float32)
        )

    def compute_head_gates(self, x_dec: Tensor) -> Tensor:
        """Return `(B, T, H, 1)` depth-scaled input-conditioned U-Net skip gates in `(0, g_max(L))`."""
        x_norm = F.rms_norm(x_dec, (self.real_dim,), eps=1.0e-6)
        w = self.skip_gate_proj.weight
        raw_logits = F.linear(x_norm[..., : self.slice_dim].to(w.dtype), w).float() + self.skip_bias
        return (self.max_gate * torch.sigmoid(raw_logits)).unsqueeze(-1).to(x_dec.dtype)

    def forward(self, x_dec: Tensor, x_enc: Tensor) -> Tensor:
        """Interpolate `x_dec` and `x_enc` across $H$ heads while preserving exact tokenwise RMS."""
        bsz, seq_len, d_real = x_dec.shape
        gates = self.compute_head_gates(x_dec)
        if self.unit_sphere_output:
            enc_unit = F.rms_norm(x_enc, (d_real,), eps=1.0e-6)
            dec_h = x_dec.view(bsz, seq_len, self.num_heads, self.head_real_dim)
            enc_h = enc_unit.view(bsz, seq_len, self.num_heads, self.head_real_dim)
            blended = torch.lerp(dec_h, enc_h, gates).reshape(bsz, seq_len, d_real)
            return F.rms_norm(blended, (d_real,), eps=1.0e-6)

        rms_dec = (
            x_dec.float().square().mean(dim=-1, keepdim=True).add(1.0e-6).sqrt().detach().to(x_dec.dtype)
        )
        enc_matched = rms_dec * F.rms_norm(x_enc, (d_real,), eps=1.0e-6)
        dec_h = x_dec.view(bsz, seq_len, self.num_heads, self.head_real_dim)
        enc_h = enc_matched.view(bsz, seq_len, self.num_heads, self.head_real_dim)
        blended = torch.lerp(dec_h, enc_h, gates).reshape(bsz, seq_len, d_real)
        return rms_dec * F.rms_norm(blended, (d_real,), eps=1.0e-6)


class Wave88BoundedResidualSchurBlock(Wave83BValueEmbedSchurBlock):
    """`Wave 88` anti-swamping Quantum Schur block supporting `R1`, `R2`, and `R3` envelopes."""

    def __init__(
        self,
        cfg: FusedUnifiedBatonConfig,
        layer_idx: int,
        envelope_mode: Wave88ResidualEnvelopeMode = Wave88ResidualEnvelopeMode.PERI_NORM_ODE_HIGHWAY,
        boson_activation: BosonActivationKind = BosonActivationKind.MONOTONE_LEAKY_BOSON,
        has_ve_bank: bool = False,
        rms_matched_schur: bool = True,
        use_fp8_mlp: bool = False,
    ) -> None:
        super().__init__(
            cfg=cfg,
            layer_idx=layer_idx,
            boson_activation=boson_activation,
            has_ve_bank=has_ve_bank,
            rms_matched_schur=rms_matched_schur,
            use_fp8_mlp=use_fp8_mlp,
        )
        self.envelope_mode = envelope_mode
        self.num_layers = max(1, int(cfg.num_layers))
        self.inv_l = 1.0 / float(self.num_layers)
        self.inv_sqrt_2l = 1.0 / math.sqrt(2.0 * float(self.num_layers))

        if int(layer_idx) == 0:
            self.register_parameter("block_lambdas", None)
        else:
            self.block_lambdas = nn.Parameter(
                torch.tensor([W88_INIT_HIGHWAY_RETENTION_LOGIT, 0.0], dtype=torch.float32)
            )

        if envelope_mode == Wave88ResidualEnvelopeMode.ODE_BOUNDED_HIGHWAY:
            self.register_parameter("sublayer_gain_logits", None)
        elif envelope_mode == Wave88ResidualEnvelopeMode.SPHERICAL_KET_GEODESIC:
            init_std = 0.5 / math.sqrt(float(self.real_dim))
            nn.init.normal_(self.out_proj.weight, std=init_std)
            nn.init.normal_(self.mlp_down.weight, std=init_std)
            ratio = W88_INIT_SUBLAYER_GAIN / max(1.0e-4, W88_MAX_SUBLAYER_GAIN - W88_INIT_SUBLAYER_GAIN)
            self.sublayer_gain_logits = nn.Parameter(
                torch.full((2,), math.log(ratio), dtype=torch.float32)
            )
        elif envelope_mode == Wave88ResidualEnvelopeMode.PERI_NORM_ODE_HIGHWAY:
            init_std = 0.5 / math.sqrt(float(self.real_dim))
            nn.init.normal_(self.out_proj.weight, std=init_std)
            nn.init.normal_(self.mlp_down.weight, std=init_std)
            init_logit = math.atanh(min(0.99, W88_INIT_SUBLAYER_GAIN / W88_MAX_SUBLAYER_GAIN))
            self.sublayer_gain_logits = nn.Parameter(
                torch.full((2,), init_logit, dtype=torch.float32)
            )
        else:
            raise ValueError(f"Unsupported Wave88ResidualEnvelopeMode: {envelope_mode!r}")

    @torch.no_grad()
    def effective_highway_scalars(self) -> tuple[float, float]:
        """Return effective bounded $(\\lambda_x, \\lambda_{x_0})$ scalars for `Script 2` telemetry."""
        if self.layer_idx == 0 or self.block_lambdas is None:
            return 1.0, 0.0
        bl = self.block_lambdas.detach().float()
        lam_x = 1.0 - (W88_MAX_HIGHWAY_DECAY_PER_DEPTH * self.inv_l) * float(
            torch.sigmoid(-bl[0]).item()
        )
        lam_x0 = (W88_MAX_X0_MIX_PER_DEPTH * self.inv_l) * float(torch.tanh(bl[1]).item())
        return lam_x, lam_x0

    def _mix_bounded_highway_input(self, x: Tensor, x_0: Tensor) -> Tensor:
        """Apply ODE-bounded $(\\lambda_x, \\lambda_{x_0})$ input mix with zero norm explosion."""
        if self.layer_idx == 0 or self.block_lambdas is None:
            return x
        lam_x = 1.0 - (W88_MAX_HIGHWAY_DECAY_PER_DEPTH * self.inv_l) * torch.sigmoid(
            -self.block_lambdas[0]
        )
        lam_x0 = (W88_MAX_X0_MIX_PER_DEPTH * self.inv_l) * torch.tanh(self.block_lambdas[1])
        if self.envelope_mode == Wave88ResidualEnvelopeMode.SPHERICAL_KET_GEODESIC:
            return F.rms_norm(
                lam_x.to(x.dtype) * x + lam_x0.to(x.dtype) * x_0,
                (x.size(-1),),
                eps=1.0e-6,
            )
        rms_x = x.float().square().mean(dim=-1, keepdim=True).add(1.0e-6).sqrt().detach().to(x.dtype)
        return lam_x.to(x.dtype) * x + lam_x0.to(x.dtype) * (rms_x * x_0)

    def forward_with_ve(
        self,
        x: Tensor,
        x_0: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        flex_bm: BlockMask | None,
        dense_doc_mask: Tensor | None,
        same_prev_tok: Tensor,
        v_0_and_ve: tuple[Tensor | None, Tensor | None],
    ) -> tuple[Tensor, Tensor]:
        """Execute one anti-swamping `<BOS>`-masked U-Net Schur block (`<= 8` args)."""
        v_0, ve_tok = v_0_and_ve
        d_real = x.size(-1)
        x_in = self._mix_bounded_highway_input(x, x_0)

        attn_clean, h_norm, v_next_0 = self._encode_ve_attn_and_norm(
            x_in, cos_4d, sin_4d, flex_bm, dense_doc_mask, same_prev_tok, v_0, ve_tok
        )
        attn_routed = (
            self.in_attn_schur(attn_clean, h_norm)
            if self.in_attn_schur is not None
            else attn_clean
        )
        attn_proj = self.out_proj(attn_routed)

        if self.envelope_mode == Wave88ResidualEnvelopeMode.ODE_BOUNDED_HIGHWAY:
            ds = self.depth_scale
            x_mid = x_in + ds * attn_proj
            m_in = F.rms_norm(x_mid, (d_real,), eps=1.0e-6)
            boson_amp = apply_boson_mlp_envelope(self.mlp_up(m_in), self.boson_activation)
            phase_mod = 1.0 + 0.25 * torch.tanh(self.mlp_phase_gate(m_in))
            x_out = x_mid + ds * self.mlp_down(boson_amp * phase_mod)
            return x_out, v_next_0

        assert self.sublayer_gain_logits is not None
        if self.envelope_mode == Wave88ResidualEnvelopeMode.SPHERICAL_KET_GEODESIC:
            rates = (W88_MAX_SUBLAYER_GAIN * self.inv_sqrt_2l) * torch.sigmoid(
                self.sublayer_gain_logits
            )
            u_attn = F.rms_norm(attn_proj, (d_real,), eps=W88_PERI_NORM_EPS)
            x_mid = F.rms_norm(x_in + rates[0].to(x_in.dtype) * u_attn, (d_real,), eps=1.0e-6)
            boson_amp = apply_boson_mlp_envelope(self.mlp_up(x_mid), self.boson_activation)
            phase_mod = 1.0 + 0.25 * torch.tanh(self.mlp_phase_gate(x_mid))
            u_mlp = F.rms_norm(
                self.mlp_down(boson_amp * phase_mod), (d_real,), eps=W88_PERI_NORM_EPS
            )
            x_out = F.rms_norm(x_mid + rates[1].to(x_mid.dtype) * u_mlp, (d_real,), eps=1.0e-6)
            return x_out, v_next_0

        gains = (W88_MAX_SUBLAYER_GAIN * self.inv_sqrt_2l) * torch.tanh(self.sublayer_gain_logits)
        u_attn = F.rms_norm(attn_proj, (d_real,), eps=W88_PERI_NORM_EPS)
        x_mid = x_in + gains[0].to(x_in.dtype) * u_attn
        m_in = F.rms_norm(x_mid, (d_real,), eps=1.0e-6)
        boson_amp = apply_boson_mlp_envelope(self.mlp_up(m_in), self.boson_activation)
        phase_mod = 1.0 + 0.25 * torch.tanh(self.mlp_phase_gate(m_in))
        u_mlp = F.rms_norm(self.mlp_down(boson_amp * phase_mod), (d_real,), eps=W88_PERI_NORM_EPS)
        x_out = x_mid + gains[1].to(x_mid.dtype) * u_mlp
        return x_out, v_next_0


# ==============================================================================
# Pillar 2: Shared `Wave 88` Adapter Builder (`Stage A`, `Stage B`, & Checkpoints)
# ==============================================================================
def build_wave88_bounded_ketflow_adapter(
    diff_spec: Wave84DiffusionSpec,
    envelope_mode: Wave88ResidualEnvelopeMode,
    device: torch.device,
    run_key: str = "w88_model",
    micro_batch_size: int = 8,
    warmup_steps: int = W87_WARMUP_STEPS_LOCAL,
    precision_mode: LinearPrecisionMode = "bf16_padded",
    seed: int = 1337,
) -> tuple[Wave84ZeroSyncDenoiserAdapter, dict[str, float]]:
    """Construct `Wave84QuantumDenoiserBatonLM` upgraded with `Wave 88` anti-swamping blocks (`<= 8` args)."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    n_lay = int(diff_spec.num_layers)
    skip_mode = (
        UNetSkipRoutingKind.RMS_MATCHED_HEAD_GATED
        if n_lay >= 4
        else UNetSkipRoutingKind.SCALAR_LEGACY
    )
    arch_spec = Wave83BArchSpec(
        boson_activation=BosonActivationKind.MONOTONE_LEAKY_BOSON,
        unet_skip_mode=skip_mode,
        num_ve_banks=int(diff_spec.num_ve_banks),
        precision_mode=precision_mode,
        compile_backbone=False,
        compile_epilogue=False,
        wsd_min_lr_floor=W83B_WSD_MIN_LR_FLOOR,
    )
    fused_cfg = FusedUnifiedBatonConfig(
        vocab_size=VALID_FINEWEB_VOCAB_SIZE,
        complex_dim=int(diff_spec.complex_dim),
        num_layers=n_lay,
        schur_mode="in_attn_head_pair",
        use_horizon_mtp_mps=True,
        attn_backend="auto_flex",
        compile_backbone=False,
    )
    w81_cfg = Wave81AcceleratedConfig(
        base_variant=Wave80ScaleVariantKind.S3_D512_6L_T1024,
        precision_mode=precision_mode,
        rms_matched_schur=True,
        compile_backbone=False,
        num_layers_override=n_lay,
    )
    model = Wave84QuantumDenoiserBatonLM(
        cfg=fused_cfg,
        w81_cfg=w81_cfg,
        arch_spec=arch_spec,
        diff_spec=diff_spec,
    )
    model.blocks = nn.ModuleList(
        [
            Wave88BoundedResidualSchurBlock(
                cfg=fused_cfg,
                layer_idx=i,
                envelope_mode=envelope_mode,
                boson_activation=arch_spec.boson_activation,
                has_ve_bank=(model.layer_to_ve_bank[i] is not None),
                rms_matched_schur=w81_cfg.rms_matched_schur,
                use_fp8_mlp=model.use_fp8_mlp,
            )
            for i in range(n_lay)
        ]
    )
    if n_lay >= 4:
        unit_sphere = envelope_mode == Wave88ResidualEnvelopeMode.SPHERICAL_KET_GEODESIC
        model.gated_unet_skips = nn.ModuleList(
            [
                NormPreservingHeadGatedUNetSkip(
                    real_dim=model.real_dim,
                    num_layers=n_lay,
                    unit_sphere_output=unit_sphere,
                )
                for _ in range(n_lay // 2)
            ]
        )
    model = model.to(device)

    opts = build_wave84_mup_optimizers(model, warmup_steps=warmup_steps)
    adapter = Wave84ZeroSyncDenoiserAdapter(
        key=run_key,
        label=f"W88 ({n_lay}L, d={diff_spec.complex_dim}, env={envelope_mode.value})",
        model=model,
        optimizers=opts,
        device=device,
        micro_batch_size=int(micro_batch_size),
        wsd_cooldown_fraction=W87_COOLDOWN_FRACTION_40,
        wsd_min_lr_floor=W83B_WSD_MIN_LR_FLOOR,
    )
    adapter.warmup_steps = int(warmup_steps)
    mup_info = apply_depth_mup_trunk_muon_scaling_(
        adapter=adapter,
        mode=DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L,
        warmup_steps=warmup_steps,
    )
    return adapter, mup_info


# ==============================================================================
# Pillar 3: Stage A (`24L, d=128` 3-Mode Screen) & Stage B (`25.17M` Deep-Narrow Matrix)
# ==============================================================================
def run_wave88_bounded_arm(
    arm_spec: Wave88AspectArmSpec,
    envelope_mode: Wave88ResidualEnvelopeMode,
    runtime: Wave87LocalRuntimeSpec,
    device: torch.device,
    run_key_override: str | None = None,
    certify_official_10m: bool = True,
    packing_mode: PackingStrategyMode = "bos_aligned_100pct",
    precision_mode: LinearPrecisionMode = "bf16_padded",
) -> dict[str, Any]:
    """Train & audit one `Wave 88` arm on `local_rtx5060ti` (`<= 8` args)."""
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    needed_shards = max(1, (int(runtime.target_tokens) + 99_999_999) // 100_000_000)
    if runtime.ensure_shards:
        ensure_multi_shard_fineweb_cached(max_shards=needed_shards)
    shard_paths = discover_multi_shard_fineweb_paths(max_shards=needed_shards)

    seq_len = int(runtime.seq_len)
    eff_mb = resolve_wave87_local_micro_batch_size(
        device, arm_spec.default_micro_batch, seq_len, arm_spec.num_layers, arm_spec.complex_dim
    )
    eval_mb = max(2, min(8, eff_mb))

    if int(runtime.target_tokens) >= W86_SCREENING_VAL_TOKENS_64K and (2048 % seq_len == 0):
        x_screen, y_screen = load_representative_shard0_64k_eval_pack(seq_len=seq_len)
        screening_scope = "rep_64k_shard0"
    else:
        tiny_tok = max(seq_len * 2, min(W85_XRAY_VAL_TOKENS, int(runtime.target_tokens)))
        x_screen, y_screen = load_shard0_eval_pack_for_seq_len(tiny_tok, seq_len)
        screening_scope = "smoke_prefix"

    x_leg16k, y_leg16k = load_shard0_eval_pack_for_seq_len(
        max(seq_len * 2, W85_XRAY_VAL_TOKENS), seq_len
    )
    decile_map = build_empirical_zipf_decile_map(device=device)

    init_b_tok = min(int(runtime.max_batch_tokens), max(seq_len * 2, W87_LOCAL_INIT_BATCH_TOKENS))
    warmup_steps = (
        W87_WARMUP_STEPS_LOCAL
        if int(runtime.target_tokens) >= 10_000_000
        else max(4, int(runtime.target_tokens) // max(1, init_b_tok * 5))
    )
    run_key = run_key_override if run_key_override else arm_spec.variant.value
    diff_spec = Wave84DiffusionSpec(
        num_layers=arm_spec.num_layers,
        complex_dim=arm_spec.complex_dim,
        seq_len=seq_len,
        num_ve_banks=arm_spec.num_ve_banks,
        hash_prior_mode=LexicalHashPriorKind.NONE,
        lindblad_mode=LindbladCorruptionKind.NONE,
        refinement_mode=RiemannianRefinementKind.AUX_SCORE_ONLY_S0,
        lindblad_tau_max=0.0,
    )
    adapter, mup_info = build_wave88_bounded_ketflow_adapter(
        diff_spec=diff_spec,
        envelope_mode=envelope_mode,
        device=device,
        run_key=run_key,
        micro_batch_size=eff_mb,
        warmup_steps=warmup_steps,
        precision_mode=precision_mode,
        seed=runtime.seed,
    )
    if bool(runtime.compile_cuda) and is_cuda:
        adapter.model._compiled_ve_trunk_fn = _PerBlockCompiledTrunkRunner(adapter.model)
        adapter.model.enable_compilation()

    p_info = adapter.parameter_breakdown()
    active_bd = count_active_dense_and_sparse_params(adapter.model)
    aspect_ratio = round(float(2 * arm_spec.complex_dim) / float(arm_spec.num_layers), 3)

    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=shard_paths,
        packing_mode=packing_mode,
        max_streams=max(128, int(runtime.max_batch_tokens) // max(1, seq_len)),
    )
    ctrl = DynamicThermalGapBatchController(
        ThermalBatchControllerConfig(
            initial_batch_tokens=init_b_tok,
            max_batch_tokens=int(runtime.max_batch_tokens),
            str_threshold=W82_DEFAULT_STR_THRESHOLD,
            min_dwell_fraction=0.10,
            patience_evals=1,
            max_lr_multiplier=W82_MAX_LR_MULTIPLIER,
            freeze_during_quench=True,
        )
    )
    ema_tracker = PolymorphicZeroAllocEMATracker(adapter.model, shadow_dtype=torch.float32)

    tok_m_tag = round(runtime.target_tokens / 1.0e6, 2)
    est_steps = max(10, int(runtime.target_tokens) // max(seq_len, init_b_tok * 2))
    domain = "fineweb_speedrun" if certify_official_10m else "micro_verification"
    logger = ColabMirroredExperimentLogger(
        ExperimentIntentSpec(
            run_key=run_key,
            wave_id="W88",
            plan_id="EXPERIMENT_PLAN_109",
            task_domain=domain,
            hypothesis_intent=(
                f"Wave 88 ({tok_m_tag}M tok, {envelope_mode.value}) {arm_spec.role_description} "
                f"eliminating bf16 mantissa swamping across {arm_spec.num_layers}L."
            ),
            architecture_summary=(
                f"W88 {arm_spec.num_layers}L d={arm_spec.complex_dim} ({envelope_mode.value}, "
                f"D/L={aspect_ratio}, ve={arm_spec.num_ve_banks}, {active_bd.active_dense_params_m:.2f}M active dense)"
            ),
            hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
            arch_family="wave88_bounded_residual_ketflow_local",
            batch_size=max(1, init_b_tok // max(1, seq_len)),
            seq_len=seq_len,
            total_steps=est_steps,
            target_tokens_M=round(runtime.target_tokens / 1.0e6, 3),
            params_M=round(float(p_info["total_params"]) / 1.0e6, 4),
            active_dense_params_M=active_bd.active_dense_params_m,
            embed_dim=adapter.embed_dim,
            num_layers=adapter.num_layers,
            schedule=f"wsd_cd40_{envelope_mode.value}",
        ),
        out_json_path=None,
    )

    step0_ce, step0_top1 = eval_polymorphic_xray_ce_and_top1(
        adapter, x_screen, y_screen, micro_batch=eval_mb
    )
    step0_leg16, _ = eval_polymorphic_xray_ce_and_top1(
        adapter, x_leg16k, y_leg16k, micro_batch=eval_mb
    )
    ctrl.observe_checkpoint(0, runtime.target_tokens, step0_ce, step0_ce)
    logger.log_eval(
        step=0,
        metrics={
            "tokens_M": 0.0, "compute_tflops": 0.0, "tau_progress": 0.0, "val_ce": step0_ce,
            "top1_acc": step0_top1 * 100.0, "legacy_16k_val_ce": round(step0_leg16, 5),
            "eval_scope": screening_scope, "eval_tokens": int(x_screen.numel()),
        },
    )

    checkpoints: list[dict[str, Any]] = [
        {
            "step": 0.0, "tokens_M": 0.0, "hot_val_ce": round(step0_ce, 5),
            "slow_ema_val_ce": round(step0_ce, 5), "legacy_16k_val_ce": round(step0_leg16, 5),
            "eval_scope": screening_scope,
        }
    ]
    soup_anchor_states: list[tuple[str, dict[str, Tensor]]] = []
    saved_quench_onset = False
    quench_start_tau = 1.0 - W87_COOLDOWN_FRACTION_40
    DEFAULT_W88_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    shard0_path = FINEWEB_CACHE_DIR_900M / "fineweb_val_000000.bin"

    if is_cuda:
        torch.cuda.synchronize()
    t_wall0 = time.perf_counter()
    steady_sec = 0.0
    steady_toks = 0
    consumed_tokens = 0
    step = 0
    eval_iv = max(1, int(runtime.eval_interval_tokens))
    next_eval_tok = min(2_097_152, eval_iv)

    while consumed_tokens < int(runtime.target_tokens):
        cur_b_tok = ctrl.current_batch_tokens
        bsz = max(1, cur_b_tok // seq_len)
        step_tok = bsz * seq_len
        step += 1
        tau_after = min(
            1.0, float(consumed_tokens + step_tok) / float(max(1, runtime.target_tokens))
        )
        in_quench = tau_after >= quench_start_tau

        if in_quench and (not saved_quench_onset) and certify_official_10m:
            saved_quench_onset = True
            bk_q = ema_tracker.copy_shadow_into_model("slow")
            try:
                sd_q = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
            finally:
                ema_tracker.restore_hot_weights(bk_q)
            soup_anchor_states.append(("quench_onset_slowema", sd_q))

        xb, yb, _ = streamer.sample_sequential_batch(step - 1, bsz, seq_len, device)
        if is_cuda:
            torch.cuda.synchronize()
        ts0 = time.perf_counter()
        tr_loss, eff_lr_mult = adapter.train_step_at_tau(xb, yb, step=step, tau_progress=tau_after)
        if is_cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        if step > 2:
            steady_sec += dt
            steady_toks += step_tok

        consumed_tokens += step_tok
        ema_tracker.update(step_tokens=step_tok, in_quench=in_quench)
        cur_tps = float(steady_toks) / max(1.0e-6, steady_sec) if steady_sec > 0 else 0.0
        comp_tflops = compute_active_dense_tflops(
            active_bd.active_dense_params_m, consumed_tokens / 1.0e6
        )

        if step % 25 == 0 or consumed_tokens >= int(runtime.target_tokens):
            logger.log_step(
                step=step,
                train_ce=tr_loss,
                tok_per_s=cur_tps,
                lr_mult=eff_lr_mult,
                consumed_tokens=consumed_tokens,
            )

        is_done = consumed_tokens >= int(runtime.target_tokens)
        hit_eval = (
            is_done
            or consumed_tokens >= next_eval_tok
            or (consumed_tokens // eval_iv > (consumed_tokens - step_tok) // eval_iv)
        )
        if hit_eval:
            next_eval_tok = (
                eval_iv if consumed_tokens < eval_iv else ((consumed_tokens // eval_iv) + 1) * eval_iv
            )
            snap = ema_tracker.evaluate_hot_fast_slow(
                adapter, x_screen, y_screen, micro_batch=eval_mb
            )
            use_slow = snap["slow_ema_val_ce"] <= snap["hot_val_ce"]
            if use_slow:
                bk_l16 = ema_tracker.copy_shadow_into_model("slow")
                try:
                    leg16_ce, _ = eval_polymorphic_xray_ce_and_top1(
                        adapter, x_leg16k, y_leg16k, micro_batch=eval_mb
                    )
                finally:
                    ema_tracker.restore_hot_weights(bk_l16)
            else:
                leg16_ce, _ = eval_polymorphic_xray_ce_and_top1(
                    adapter, x_leg16k, y_leg16k, micro_batch=eval_mb
                )

            dec = ctrl.observe_checkpoint(
                consumed_tokens=consumed_tokens,
                target_tokens=runtime.target_tokens,
                hot_val_ce=snap["hot_val_ce"],
                slow_ema_val_ce=snap["slow_ema_val_ce"],
            )
            if dec.stepped_up and (not in_quench):
                adapter.set_dynamic_batch_hyperparams(
                    dec.new_lr_multiplier, dec.new_muon_momentum
                )
            elif dec.stepped_up and in_quench:
                ctrl.current_batch_tokens = dec.prev_batch_tokens

            best_cur = min(snap["hot_val_ce"], snap["slow_ema_val_ce"])
            top1_cur = max(snap["hot_top1_acc"], snap["slow_ema_top1_acc"])
            snap_rec: dict[str, Any] = dict(snap)
            snap_rec["step"] = float(step)
            snap_rec["tokens_M"] = round(consumed_tokens / 1.0e6, 3)
            snap_rec["legacy_16k_val_ce"] = round(leg16_ce, 5)
            snap_rec["eval_scope"] = screening_scope
            snap_rec["batch_tokens"] = ctrl.current_batch_tokens
            checkpoints.append(snap_rec)

            logger.log_eval(
                step=step,
                metrics={
                    "tokens_M": snap_rec["tokens_M"], "compute_tflops": comp_tflops,
                    "tau_progress": tau_after, "val_ce": best_cur, "top1_acc": top1_cur * 100.0,
                    "tok_per_s": cur_tps, "hot_val_ce": snap["hot_val_ce"],
                    "slow_ema_val_ce": snap["slow_ema_val_ce"],
                    "legacy_16k_val_ce": round(leg16_ce, 5),
                    "eval_scope": screening_scope, "eval_tokens": int(x_screen.numel()),
                },
            )
            print(
                f"  [{run_key} | {consumed_tokens/1e6:5.2f}M | B={ctrl.current_batch_tokens//1024}K] "
                f"Rep64K={best_cur:.4f} (Leg16K={leg16_ce:.4f}) | Top1={top1_cur*100:.2f}% | {cur_tps:,.0f} tok/s",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t_wall0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if is_cuda else 0.0
    )
    final_snap = checkpoints[-1]
    if final_snap["slow_ema_val_ce"] < final_snap["hot_val_ce"]:
        ema_tracker.copy_shadow_into_model("slow")

    del ema_tracker
    for opt in adapter.optimizers:
        opt.state.clear()
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()

    sd_final = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
    off_best: dict[str, Any] | None = None
    soup_report: dict[str, Any] = {"status": "disabled"}

    if certify_official_10m:
        off_single = evaluate_wave80_chunked_official_shard0_validation(
            adapter,
            shard0_path=shard0_path,
            val_tokens_budget=runtime.shard0_val_tokens,
            batch_size=min(8, eval_mb),
            seq_len=seq_len,
        )
        off_best = off_single
        if soup_anchor_states:
            soup_report, best_soup_sd = _certify_inmemory_trajectory_soup(
                adapter=adapter,
                anchor_states=soup_anchor_states,
                sd_final=sd_final,
                x_xray=x_screen,
                y_xray=y_screen,
                shard0_path=shard0_path,
                shard0_val_tokens=runtime.shard0_val_tokens,
                seq_len=seq_len,
            )
            if best_soup_sd is not None and "official_10m_shard0_t1024_soup" in soup_report:
                soup_cand = soup_report["official_10m_shard0_t1024_soup"]
                if soup_cand["official_shard0_val_ce"] < off_single["official_shard0_val_ce"]:
                    off_best = soup_cand
                    sd_final = best_soup_sd
                    adapter.model.load_state_dict(sd_final, strict=True)

    ckpt_path = DEFAULT_W88_CKPT_DIR / f"{run_key}_best_certified.pt"
    torch.save(
        {
            "run_key": run_key,
            "w88_envelope_mode": envelope_mode.value,
            "w84_diffusion_spec": asdict(diff_spec),
            "depth_mup_info": mup_info,
            "tokens_consumed": consumed_tokens,
            "official_10m_shard0_primary": off_best,
            "state_dict": sd_final,
        },
        ckpt_path,
    )

    xray_report = compute_stratified_nat_gap_xray(
        adapter,
        x_screen[: min(16, int(x_screen.size(0)))],
        y_screen[: min(16, int(y_screen.size(0)))],
        decile_map,
        ref_profile=None,
        micro_batch=eval_mb,
    )
    jac_report = inspect_model_skip_gates_and_jacobians(
        model=adapter.model, x_eval=x_screen, y_eval=y_screen, label=run_key
    )
    final_out_rms = float(jac_report["per_layer"][-1]["out_rms"])
    max_layer_out_rms = max(float(r["out_rms"]) for r in jac_report["per_layer"])
    anti_swamping_pass = bool(
        jac_report["passes_non_vanishing_gate"] and max_layer_out_rms <= W88_MAX_HEALTHY_OUT_RMS
    )
    asymptote = fit_early_powerlaw_asymptote(
        [float(c["tokens_M"]) for c in checkpoints if float(c["tokens_M"]) > 0.0],
        [float(c["slow_ema_val_ce"]) for c in checkpoints if float(c["tokens_M"]) > 0.0],
    )

    avg_tps = (
        float(steady_toks) / max(1.0e-6, steady_sec)
        if steady_sec > 0
        else float(consumed_tokens) / max(1.0e-6, train_wall_s)
    )
    total_tflops = compute_active_dense_tflops(
        active_bd.active_dense_params_m, consumed_tokens / 1.0e6
    )
    logger.inner.completed = True
    if off_best is not None:
        logger.log_official_shard0(
            step=step,
            metrics={
                "tokens_M": round(consumed_tokens / 1.0e6, 3),
                "compute_tflops": total_tflops,
                "tau_progress": 1.0,
                "val_ce": float(off_best["official_shard0_val_ce"]),
                "top1_acc": float(off_best["official_shard0_top1_pct"]),
                "tok_per_s": avg_tps,
            },
        )

    del adapter
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    rep64_best = min(final_snap["hot_val_ce"], final_snap["slow_ema_val_ce"])
    off_ce_val = float(off_best["official_shard0_val_ce"]) if off_best is not None else None
    off_top1_val = float(off_best["official_shard0_top1_pct"]) if off_best is not None else None
    arm_out: dict[str, Any] = {
        "run_key": run_key,
        "variant": arm_spec.variant.value,
        "envelope_mode": envelope_mode.value,
        "matched_w87_key": arm_spec.matched_w87_key,
        "role_description": arm_spec.role_description,
        "checkpoint_path": str(ckpt_path),
        "num_layers": arm_spec.num_layers,
        "complex_dim": arm_spec.complex_dim,
        "real_dim": 2 * arm_spec.complex_dim,
        "num_ve_banks": arm_spec.num_ve_banks,
        "aspect_ratio_d_real_over_l": aspect_ratio,
        "depth_mup_info": mup_info,
        "total_params_M": round(float(p_info["total_params"]) / 1.0e6, 4),
        "active_dense_params_M": active_bd.active_dense_params_m,
        "sparse_lookup_params_M": active_bd.sparse_lookup_params_m,
        "compute_tflops": round(total_tflops, 2),
        "tokens_M": round(consumed_tokens / 1.0e6, 3),
        "steps_executed": step,
        "tok_per_s": round(avg_tps, 1),
        "train_wall_min": round(train_wall_s / 60.0, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "final_rep64k_val_ce": round(rep64_best, 5),
        "final_legacy_16k_val_ce": round(final_snap["legacy_16k_val_ce"], 5),
        "official_10m_val_ce": round(off_ce_val, 5) if off_ce_val is not None else None,
        "official_10m_top1_pct": round(off_top1_val, 3) if off_top1_val is not None else None,
        "final_layer_out_rms": round(final_out_rms, 5),
        "max_layer_out_rms": round(max_layer_out_rms, 5),
        "passes_anti_swamping_gate": anti_swamping_pass,
        "trajectory_soup": soup_report,
        "stratified_xray": xray_report,
        "skip_and_jacobian_audit": jac_report,
        "powerlaw_asymptote": asymptote,
        "checkpoints": checkpoints,
    }
    sum_path = DEFAULT_W88_CKPT_DIR / f"{run_key}_arm_summary.json"
    sum_path.write_text(json.dumps(arm_out, indent=2), encoding="utf-8")
    return arm_out


def run_wave88_24l_anti_swamping_screen(
    device: torch.device,
    screen_tokens: int = W88_SCREEN_TOKENS_4M,
    seq_len: int = 1024,
    modes: tuple[Wave88ResidualEnvelopeMode, ...] = tuple(Wave88ResidualEnvelopeMode),
    reuse_completed: bool = False,
) -> dict[str, Any]:
    """Execute Stage A `4.19M`-token `24L, d=128` 3-mode anti-swamping screen + `Script 2` gate (`<= 8` args)."""
    spec_24l = get_wave88_aspect_arm_spec(Wave88AspectVariant.W88A_24L_D128)
    runtime = Wave87LocalRuntimeSpec(
        target_tokens=int(screen_tokens),
        seq_len=int(seq_len),
        max_batch_tokens=min(32_768, max(seq_len * 2, int(screen_tokens) // 4)),
        eval_interval_tokens=max(seq_len * 4, int(screen_tokens) // 2),
        compile_cuda=(device.type == "cuda"),
    )
    screen_rows: list[dict[str, Any]] = []
    tgt_m = float(screen_tokens) / 1.0e6

    for mode in modes:
        r_key = f"w88_screen24l_d128_{mode.value}"
        cached_p = DEFAULT_W88_CKPT_DIR / f"{r_key}_arm_summary.json"
        if reuse_completed and cached_p.is_file():
            cached = json.loads(cached_p.read_text(encoding="utf-8"))
            if abs(float(cached.get("tokens_M", 0.0)) - tgt_m) <= max(0.3, 0.08 * tgt_m):
                print(
                    f"  [Reused Screen Arm] {r_key}: Rep64K={cached['final_rep64k_val_ce']:.4f}, "
                    f"max_out_rms={cached['max_layer_out_rms']:.2f}, "
                    f"grad_min/max={cached['skip_and_jacobian_audit']['grad_rms_min_over_max']:.4f}",
                    flush=True,
                )
                screen_rows.append(cached)
                continue

        print(f"\n=== [Wave 88 Stage A 24L Screen] {r_key} ({tgt_m:.2f}M tok) ===", flush=True)
        row = run_wave88_bounded_arm(
            arm_spec=spec_24l,
            envelope_mode=mode,
            runtime=runtime,
            device=device,
            run_key_override=r_key,
            certify_official_10m=False,
        )
        screen_rows.append(row)

    healthy = [r for r in screen_rows if r["passes_anti_swamping_gate"]]
    pool = healthy if healthy else screen_rows
    winner = min(pool, key=lambda r: float(r["final_rep64k_val_ce"]))
    return {
        "screen_tokens": int(screen_tokens),
        "all_modes_pass_anti_swamping_gate": all(r["passes_anti_swamping_gate"] for r in screen_rows),
        "winning_envelope_mode": str(winner["envelope_mode"]),
        "winning_rep64k_val_ce": float(winner["final_rep64k_val_ce"]),
        "winning_grad_min_over_max": float(
            winner["skip_and_jacobian_audit"]["grad_rms_min_over_max"]
        ),
        "winning_max_layer_out_rms": float(winner["max_layer_out_rms"]),
        "arms": screen_rows,
    }


def _load_cached_w87_baselines() -> dict[str, dict[str, Any]]:
    """Load certified `Wave 87` (`W87A..W87E`) arm summaries for matched `25.17M` comparisons."""
    out: dict[str, dict[str, Any]] = {}
    if not DEFAULT_W87_CKPT_DIR.exists():
        return out
    for p in sorted(DEFAULT_W87_CKPT_DIR.glob("*_arm_summary.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec.get("run_key"):
                out[str(rec["run_key"])] = rec
        except Exception:
            continue
    return out


def run_wave88_bounded_deep_narrow_suite(
    variants: tuple[Wave88AspectVariant, ...],
    runtime: Wave87LocalRuntimeSpec,
    device: torch.device,
    envelope_mode: Wave88ResidualEnvelopeMode | None = None,
    screen_24l_first: bool = True,
    summary_json_path: Path | None = None,
    reuse_completed: bool = False,
) -> dict[str, Any]:
    """Execute Stage A `24L` screen + Stage B `25.17M` Deep-Narrow matrix & evaluate `H1–H4` (`<= 8` args)."""
    t0 = time.perf_counter()
    screen_report: dict[str, Any] | None = None
    chosen_mode = envelope_mode or Wave88ResidualEnvelopeMode.PERI_NORM_ODE_HIGHWAY

    if screen_24l_first:
        screen_report = run_wave88_24l_anti_swamping_screen(
            device=device,
            screen_tokens=W88_SCREEN_TOKENS_4M,
            seq_len=runtime.seq_len,
            reuse_completed=reuse_completed,
        )
        if envelope_mode is None:
            chosen_mode = Wave88ResidualEnvelopeMode(screen_report["winning_envelope_mode"])

    w87_refs = _load_cached_w87_baselines()
    results_by_key: dict[str, dict[str, Any]] = {}
    arm_rows: list[dict[str, Any]] = []
    tgt_m = float(runtime.target_tokens) / 1.0e6

    for var in variants:
        spec = get_wave88_aspect_arm_spec(var)
        sum_p = DEFAULT_W88_CKPT_DIR / f"{var.value}_arm_summary.json"
        if reuse_completed and sum_p.is_file():
            cached = json.loads(sum_p.read_text(encoding="utf-8"))
            if (
                cached.get("envelope_mode") == chosen_mode.value
                and cached.get("official_10m_val_ce") is not None
                and abs(float(cached.get("tokens_M", 0.0)) - tgt_m) <= max(0.5, 0.05 * tgt_m)
            ):
                print(
                    f"  [Reused W88 Arm] {var.value}: Off10.49M={cached['official_10m_val_ce']:.4f}, "
                    f"grad_min/max={cached['skip_and_jacobian_audit']['grad_rms_min_over_max']:.4f}",
                    flush=True,
                )
                results_by_key[var.value] = cached
                arm_rows.append(cached)
                continue

        print(
            f"\n=== [Wave 88 Stage B Arm] {var.value} ({chosen_mode.value}) | {spec.role_description} ===",
            flush=True,
        )
        res = run_wave88_bounded_arm(
            arm_spec=spec,
            envelope_mode=chosen_mode,
            runtime=runtime,
            device=device,
            certify_official_10m=True,
        )
        results_by_key[var.value] = res
        arm_rows.append(res)

    scaling_rows = list(arm_rows)
    if "w87a_6l_d128_ve2_ketflow_t1024_local_wsd" in w87_refs:
        scaling_rows.append(w87_refs["w87a_6l_d128_ve2_ketflow_t1024_local_wsd"])
    if (
        Wave88AspectVariant.W88D_6L_D256.value not in results_by_key
        and "w87c_6l_d256_ve2_ketflow_t1024_local_wsd" in w87_refs
    ):
        scaling_rows.append(w87_refs["w87c_6l_d256_ve2_ketflow_t1024_local_wsd"])
    scaling_fit = fit_depth_and_aspect_scaling_laws(scaling_rows)

    comparisons = _evaluate_wave88_hypotheses(results_by_key, w87_refs, screen_report, scaling_fit)
    payload = {
        "wave_id": "W88",
        "plan_id": "EXPERIMENT_PLAN_109",
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "chosen_envelope_mode": chosen_mode.value,
        "runtime_spec": asdict(runtime),
        "stage_a_24l_screen": screen_report,
        "arms": arm_rows,
        "hypothesis_comparisons": comparisons,
        "bivariate_depth_width_scaling_law": scaling_fit,
    }
    if summary_json_path is not None:
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        summary_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _evaluate_wave88_hypotheses(
    w88: dict[str, dict[str, Any]],
    w87: dict[str, dict[str, Any]],
    screen_report: dict[str, Any] | None,
    scaling_fit: dict[str, Any],
) -> dict[str, Any]:
    """Compute quantitative `H1–H4` verdicts against certified `Wave 87` baselines (`<= 8` args)."""
    comp: dict[str, Any] = {}
    if screen_report is not None:
        comp["h1_all_3_modes_eliminate_bf16_swamping"] = bool(
            screen_report["all_modes_pass_anti_swamping_gate"]
        )

    k24 = Wave88AspectVariant.W88A_24L_D128.value
    k16 = Wave88AspectVariant.W88B_16L_D192.value
    k20 = Wave88AspectVariant.W88C_20L_D256.value
    k6_w88 = Wave88AspectVariant.W88D_6L_D256.value
    w87_6_128 = w87.get("w87a_6l_d128_ve2_ketflow_t1024_local_wsd")
    w87_24_128 = w87.get("w87b_24l_d128_ve4_ketflow_t1024_local_wsd")
    w87_6_256 = w87.get("w87c_6l_d256_ve2_ketflow_t1024_local_wsd")
    w87_16_192 = w87.get("w87d_16l_d192_ve3_ketflow_t1024_local_wsd")
    w87_20_256 = w87.get("w87e_20l_d256_ve4_ketflow_t1024_local_wsd")

    if k24 in w88 and w88[k24]["official_10m_val_ce"] is not None:
        ce24 = float(w88[k24]["official_10m_val_ce"])
        if w87_24_128 is not None:
            comp["w88a_24l_d128_minus_swamped_w87b_nats"] = round(
                ce24 - float(w87_24_128["official_10m_val_ce"]), 5
            )
        if w87_6_128 is not None:
            d_vs_6l = ce24 - float(w87_6_128["official_10m_val_ce"])
            comp["w88a_24l_d128_minus_w87a_6l_d128_nats"] = round(d_vs_6l, 5)
            comp["h2_24l_d128_beats_6l_d128_by_40mnat"] = bool(d_vs_6l <= -0.040)

    ref_6_256_ce = (
        float(w88[k6_w88]["official_10m_val_ce"])
        if k6_w88 in w88 and w88[k6_w88]["official_10m_val_ce"] is not None
        else (float(w87_6_256["official_10m_val_ce"]) if w87_6_256 is not None else None)
    )
    if k16 in w88 and w88[k16]["official_10m_val_ce"] is not None:
        ce16 = float(w88[k16]["official_10m_val_ce"])
        if w87_16_192 is not None:
            d_swamp = ce16 - float(w87_16_192["official_10m_val_ce"])
            comp["w88b_16l_d192_minus_swamped_w87d_nats"] = round(d_swamp, 5)
            comp["h3a_16l_d192_beats_swamped_w87d_by_50mnat"] = bool(d_swamp <= -0.050)
        if ref_6_256_ce is not None:
            d_iso = ce16 - ref_6_256_ce
            comp["iso_flop_w88b_16l_d192_minus_6l_d256_nats"] = round(d_iso, 5)
            comp["h3b_iso_flop_16l_d192_matches_or_beats_6l_d256"] = bool(d_iso <= 0.0)

    if k20 in w88 and w88[k20]["official_10m_val_ce"] is not None:
        ce20 = float(w88[k20]["official_10m_val_ce"])
        if w87_20_256 is not None:
            comp["w88c_20l_d256_minus_swamped_w87e_nats"] = round(
                ce20 - float(w87_20_256["official_10m_val_ce"]), 5
            )
        if ref_6_256_ce is not None:
            d20_vs_6 = ce20 - ref_6_256_ce
            comp["w88c_20l_d256_minus_6l_d256_nats"] = round(d20_vs_6, 5)
            comp["h4_20l_d256_beats_6l_d256_by_45mnat"] = bool(d20_vs_6 <= -0.045)

    if "slope_d_ce_per_ln_layers" in scaling_fit:
        comp["h4_depth_slope_negative_below_minus_0p04"] = bool(
            float(scaling_fit["slope_d_ce_per_ln_layers"]) <= -0.040
        )
    return comp
