"""Qubit-Ensemble Entangled Quantum Language Model (`Wave 91` / `EXPERIMENT_PLAN_112.md` / `M3`).

When to Use This Building Block:
- Use `QubitEnsembleEntangledGPT`, `QubitEnsembleModelConfig`, `QuantumCoherentBlock`,
  `build_qubit_ensemble_model`, and `classify_qubit_ensemble_parameters` for the complete
  `Wave 91` qubit-ensemble quantum LM stack:
  1. **Zero-Data-Peek `int8` Equatorial Phase Read-In (`QubitEnsembleReadIn`)**: Path A exact
     `k`-qubit Kronecker lift or Path B double-phase + Stiefel lift, zero shard reads at Step 0.
  2. **Coherent-to-Conditioning Macro-Blocks (`3:1`, `2:1`, or `pure_conditioning` control)**:
     - `QuantumCoherentBlock`: Depth-scheduled `TEBDBrickworkLayer` (`pi/7` in `L0..L2`, `pi/5..pi/6`
       in `L3+`) + `Axis2HouseholderEntangler` (`M` heads of dim `d_sub`, `<BOS>`-isolated) +
       depth-scaled norm-preserving $SU(2)$ geodesic residual skip.
     - `QuantumConditioningBlock`: `<BOS>` + sliding-window/global `p=2` Born attention +
       Cross-Head Gram transport + Mach-Zehnder Schur coincidence + Controlled McWeeny
       rank-2 purification + norm-preserving bonded MPS injection.
  3. **Zero-`clamp` $SU(2)$ U-Net Encoder-Decoder Skips & `int8` Phase VE Banks**: Mirror-symmetric
     `Int8EquatorialPhaseTable` value embeddings and `SU2QuantumKetBridge` skips.
  4. **Chunked Orthogonality-Safe Readout (`QubitEnsembleReadout`)**: `parseval_proto`,
     `grouped_coincidence`, or `coupled_proto` without materializing `(B, T, V)` logits.

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_112.md` / `Wave 91`):
- Integrates M1 (`qubit_phase_lift.py`, `qubit_ensemble_eval.py`) and M2 (`qubit_tebd_brickwork.py`,
  `axis2_householder_entangler.py`, `entanglement_impurity_auditor.py`) into a flag-free,
  `bfloat16`-native, `exp`/`softmax`/`relu`/`clamp_min`-free `8L–24L` architecture verified in
  `Q4_HEALTHY_ENTANGLED` (`purity in (1/d + 0.02, 0.95)`, `chi_eff > 1.15`, `early_sat <= 0.90`,
  `shared_entropy_fraction >= 0.30`, `axis2_noncommutativity > 0.05`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..layers.axis2_householder_entangler import Axis2HouseholderConfig, Axis2HouseholderEntangler
from ..layers.packed_complex_register_density_attn import ComplexLinear, ComplexRoPE
from ..layers.qubit_channel_and_copy import COPY_GATE_INIT_BIAS, ChannelMLPMode, RationalGatedChannelMLP
from ..layers.qubit_conditioning_block import (
    COND_INJECT_MAX_ETA,
    ConditioningBlockConfig,
    QuantumConditioningBlock,
    _resolve_compute_dtype,
    _split_complex_l2_normalize,
    compute_doc_ids_from_tokens,
    extract_mps_site_summary,
    run_purity_bounded_post_block_steps,
)
from ..layers.qubit_h3_upgrades import (
    ChannelMLPPlacement, CondSchurMode, CondWindowPattern, accumulate_algebraic_p_vac,
)
from ..layers.qubit_phase_lift import (
    DEFAULT_FREE_READOUT_W_STD,
    DEFAULT_UNIGRAM_PRIOR_SCALE,
    LOG_GAIN_CLAMP_MIN,
    LOG_TAU_CLAMP_MAX,
    Int8EquatorialPhaseTable,
    QubitEnsembleReadIn,
    QubitEnsembleReadout,
    QubitPhaseLiftConfig,
    QubitReadoutConfig,
    compute_double_phase_bot_amplitudes,
)
from ..layers.qubit_tebd_brickwork import (
    DEFAULT_TEBD_CHECKPOINT_SUBSPACE_THRESHOLD,
    TEBDBrickworkConfig,
    TEBDBrickworkLayer,
    from_product_registers,
    to_single_site_purifications,
)
from ..layers.qubit_unconstrained_ops import (
    PSI0_HW_MAX_THETA,
    ComplexRegisterVEProj,
    Psi0HighwayGate,
    QKVProjMode,
    SplitRealUnconstrainedLinear,
    from_multi_fiber_registers,
    make_complex_or_split_linear,
)
from ..layers.qubit_ve_and_smear import (
    BIGRAM_SMEAR_DEFAULT_ALPHA,
    VE_BOTTLENECK_DEFAULT_DIM,
    CausalBigramKetSmear,
    ContinuousBottleneckVEBank,
    ContinuousBottleneckVEGenerator,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_112.md, PROJECT.md, & explorer_m4_v6d_forensics
# ==============================================================================
DEFAULT_VOCAB_SIZE: int = 50304
DEFAULT_VALID_VOCAB_SIZE: int = 50257
DEFAULT_BOS_TOKEN_ID: int = 50256
DEFAULT_NUM_PHASES: int = 64
DEFAULT_NUM_REGISTERS: int = 32
DEFAULT_QUBITS_PER_REGISTER: int = 2
DEFAULT_SUBSPACE_DIM: int = 4
DEFAULT_BOND_DIM: int = 4
DEFAULT_NUM_ATTN_HEADS: int = 8
DEFAULT_NUM_LAYERS: int = 8
DEFAULT_WINDOW_SIZE: int = 256
DEFAULT_NUM_VE_BANKS: int = 2
DEFAULT_MAX_SEQ_LEN: int = 2048
DEFAULT_EVAL_VOCAB_CHUNK_SIZE: int = 4096
DEFAULT_TRAIN_TOKEN_CHUNK_SIZE: int = 1024
DEFAULT_AXIS2_TOP_K: int = 4
DEFAULT_RAYS_PER_REGISTER: int = 8
DEFAULT_NUM_GROUPS: int = 4
DEFAULT_NUM_PROTOTYPES: int = 256
DEFAULT_BIGRAM_SMEAR_INIT: float = 0.15
DEFAULT_PURITY_CEIL: float = 0.80
DEFAULT_ROPE_BASE: float = 10000.0

TEBD_EARLY_PSWAP_ANGLE: float = math.pi / 11.0
TEBD_LATE_8L_PSWAP_ANGLE: float = math.pi / 9.5
TEBD_LATE_DEEP_PSWAP_ANGLE: float = math.pi / 22.0
TEBD_LATE_1_2_PSWAP_ANGLE: float = math.pi / 11.0
TEBD_EARLY_LAYER_CUTOFF: int = 2
TEBD_SHALLOW_DEPTH_THRESHOLD: int = 8
TEBD_NO_CKPT_LARGE_SUBSPACE_CHUNK_SIZE: int = 12
DEFAULT_SHARED_VE_BANKS: int = 3

TEBD_BRIDGE_THETA_MIN: float = 0.25
TEBD_BRIDGE_THETA_MAX: float = math.pi / 2.0
DEFAULT_VE_BOTTLENECK_DIM: int = VE_BOTTLENECK_DEFAULT_DIM

COHERENT_SKIP_ETA_NUMERATOR: float = 2.8
COHERENT_SKIP_ETA_FLOOR: float = 0.15
COHERENT_SKIP_ETA_MIN: float = 0.25
COHERENT_SKIP_ETA_MAX: float = 0.95
COHERENT_SKIP_ETA_RAW_INIT: float = 0.65

UNET_MAX_MIX_CAP: float = 0.45
UNET_MAX_MIX_NUMERATOR: float = 1.8
UNET_GATE_INIT_BIAS: float = -0.8
UNET_GATE_INPUT_SCALE: float = 0.25
UNET_GATE_FEAT_HALF: int = 32
AXIS2_DEFAULT_QUERY_CHUNK_SIZE: int = 256

SITE_PROBE_DIAG_SCALE: float = 0.05
SITE_PROBE_NOISE_STD: float = 1.0e-3
MODEL_NORM_EPS: float = 1.0e-7
DEFAULT_COND_TAIL_START_OFFSET: int = 2
DEFAULT_COND_TAIL_SCALE: float = 1.0

MacroScheduleMode = Literal["3:1", "2:1", "1:1", "1:2", "1:3", "1:4", "1:5", "pure_conditioning"]
LiftMode = Literal["kronecker", "double_phase_stiefel"]
ReadoutMode = Literal["parseval_proto", "grouped_coincidence", "coupled_proto"]
ReadoutNormMode = Literal["unit_l2", "free_004"]
UnitaryMode = Literal["cayley", "stiefel"]
PairingMode = Literal["even_odd", "born_butterfly"]
Axis2GateMode = Literal["trig", "cayley"]
VEMode = Literal["phase_table", "continuous_bottleneck"]
GradCheckpointMode = Literal["all", "cond_only"]


@dataclass(frozen=True)
class QubitEnsembleModelConfig:
    """Master configuration for `QubitEnsembleEntangledGPT` (`M3` / `Batch 4`..`Batch 8`)."""

    vocab_size: int = DEFAULT_VOCAB_SIZE
    valid_vocab_size: int = DEFAULT_VALID_VOCAB_SIZE
    num_phases: int = DEFAULT_NUM_PHASES
    num_registers: int = DEFAULT_NUM_REGISTERS
    qubits_per_register: int = DEFAULT_QUBITS_PER_REGISTER
    subspace_dim: int = DEFAULT_SUBSPACE_DIM
    bond_dim: int = DEFAULT_BOND_DIM
    num_attn_heads: int = DEFAULT_NUM_ATTN_HEADS
    num_layers: int = DEFAULT_NUM_LAYERS
    macro_schedule: MacroScheduleMode = "3:1"
    lift_mode: LiftMode = "double_phase_stiefel"
    readout_mode: ReadoutMode = "coupled_proto"
    readout_norm_mode: ReadoutNormMode = "unit_l2"
    qkv_proj_mode: QKVProjMode = "c_linear"
    unitary_mode: UnitaryMode = "cayley"
    pairing_mode: PairingMode = "even_odd"
    window_size: int = DEFAULT_WINDOW_SIZE
    num_ve_banks: int = DEFAULT_NUM_VE_BANKS
    use_unet_skips: bool = True
    use_grad_checkpoint: bool = False
    grad_checkpoint_mode: GradCheckpointMode = "all"
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID
    eval_vocab_chunk_size: int = DEFAULT_EVAL_VOCAB_CHUNK_SIZE
    train_chunk_size: int = DEFAULT_TRAIN_TOKEN_CHUNK_SIZE
    axis2_top_k: int = DEFAULT_AXIS2_TOP_K
    axis2_gate_mode: Axis2GateMode = "trig"
    rays_per_register: int = DEFAULT_RAYS_PER_REGISTER
    num_groups: int = DEFAULT_NUM_GROUPS
    num_prototypes: int = DEFAULT_NUM_PROTOTYPES
    coincidence_ce_mode: Literal["compiled_m4", "poly_born"] = "compiled_m4"
    use_online_zipf_ema: bool = True
    multi_fiber_readout: bool = False
    bigram_smear_init: float = DEFAULT_BIGRAM_SMEAR_INIT
    purity_ceil: float = DEFAULT_PURITY_CEIL
    rope_base: float = DEFAULT_ROPE_BASE
    use_channel_mlp: bool = False
    mlp_expansion: float = 1.0
    channel_mlp_mode: ChannelMLPMode = "b7_legacy"
    use_copy_gate: bool = False
    use_psi0_highway: bool = False
    use_ve_proj: bool = False
    shared_ve_banks: bool = False
    initial_fibers: int = 1
    unigram_prior_scale: float = DEFAULT_UNIGRAM_PRIOR_SCALE
    copy_gate_init_bias: float = COPY_GATE_INIT_BIAS
    freeze_readout_beta: bool = False
    log_gain_min: float = LOG_GAIN_CLAMP_MIN
    use_coincidence_gate: bool = False
    tebd_bridge_theta: float | None = None
    freeze_tebd_bridge: bool = False
    tebd_bridge_theta_min: float = TEBD_BRIDGE_THETA_MIN
    use_xsa: bool = False
    cond_vac_init: float | None = None
    cond_inject_eta_max: float = COND_INJECT_MAX_ETA
    use_bigram_smear: bool = False
    ve_mode: VEMode = "phase_table"
    ve_bottleneck_dim: int = DEFAULT_VE_BOTTLENECK_DIM
    channel_mlp_placement: ChannelMLPPlacement = "all"
    channel_mlp_add_scale: float | None = None
    channel_mlp_schur_max: float | None = None
    psi0_hw_max_theta: float = PSI0_HW_MAX_THETA
    clean_ema_zero_peek: bool = False
    step_sync_zipf_update: bool = False
    center_unigram_prior: bool = False
    decouple_tie_scale: bool = False
    proto_log_tau_max: float = LOG_TAU_CLAMP_MAX
    free_readout_w_std: float = DEFAULT_FREE_READOUT_W_STD
    readout_gamma: float | None = None
    use_algebraic_p_vac: bool = False
    cond_window_pattern: CondWindowPattern = "last_global"
    cond_schur_mode: CondSchurMode = "full"
    rope_per_register: bool = False
    attn_tp_k: int = 0
    zipf_handoff_pseudocount: float = 0.0
    cond_bond_ortho: bool = False
    cond_tail_start_offset: int = DEFAULT_COND_TAIL_START_OFFSET
    cond_tail_hw_scale: float = DEFAULT_COND_TAIL_SCALE
    cond_tail_eta_scale: float = DEFAULT_COND_TAIL_SCALE
    cond_tail_bond_ortho: bool = False
    cond_inject_purity_ceil: float = 0.0

    def __post_init__(self) -> None:
        if self.macro_schedule not in ("3:1", "2:1", "1:1", "1:2", "1:3", "1:4", "1:5", "pure_conditioning"):
            raise ValueError(f"Unknown macro_schedule: {self.macro_schedule!r}")
        if self.grad_checkpoint_mode not in ("all", "cond_only"):
            raise ValueError(f"Unknown grad_checkpoint_mode: {self.grad_checkpoint_mode!r}")
        if self.num_layers < 1 or self.bond_dim < 1:
            raise ValueError(f"Expected num_layers >= 1 and bond_dim >= 1, got {self.num_layers}, {self.bond_dim}")
        if self.complex_dim % self.num_attn_heads != 0:
            raise ValueError(f"complex_dim ({self.complex_dim}) must be divisible by num_attn_heads ({self.num_attn_heads})")
        if self.mlp_expansion <= 0.0:
            raise ValueError(f"mlp_expansion must be > 0, got {self.mlp_expansion}")
        if self.initial_fibers < 1:
            raise ValueError(f"initial_fibers must be >= 1, got {self.initial_fibers}")
        if self.channel_mlp_mode not in ("b7_legacy", "v8_active", "cayley_unitary"):
            raise ValueError(f"Unknown channel_mlp_mode: {self.channel_mlp_mode!r}")
        if self.channel_mlp_placement not in ("all", "conditioning_only"):
            raise ValueError(f"Unknown channel_mlp_placement: {self.channel_mlp_placement!r}")
        if self.channel_mlp_schur_max is not None and float(self.channel_mlp_schur_max) <= 0.0:
            raise ValueError(f"channel_mlp_schur_max must be > 0 when set, got {self.channel_mlp_schur_max}")
        if float(self.psi0_hw_max_theta) <= 0.0:
            raise ValueError(f"psi0_hw_max_theta must be > 0, got {self.psi0_hw_max_theta}")
        if self.cond_tail_start_offset < 0:
            raise ValueError(f"cond_tail_start_offset must be >= 0, got {self.cond_tail_start_offset}")
        if not (0.0 < float(self.cond_tail_hw_scale) <= 1.0):
            raise ValueError(f"cond_tail_hw_scale must lie in (0, 1], got {self.cond_tail_hw_scale}")
        if not (0.0 < float(self.cond_tail_eta_scale) <= 1.0):
            raise ValueError(f"cond_tail_eta_scale must lie in (0, 1], got {self.cond_tail_eta_scale}")
        if self.cond_window_pattern not in ("last_global", "hybrid_3_1_w256", "hybrid_3_1"):
            raise ValueError(f"Unknown cond_window_pattern: {self.cond_window_pattern!r}")
        if self.cond_schur_mode not in ("full", "light", "off"):
            raise ValueError(f"Unknown cond_schur_mode: {self.cond_schur_mode!r}")
        if self.ve_mode not in ("phase_table", "continuous_bottleneck"):
            raise ValueError(f"Unknown ve_mode: {self.ve_mode!r}")
        if self.ve_bottleneck_dim < 1:
            raise ValueError(f"ve_bottleneck_dim must be >= 1, got {self.ve_bottleneck_dim}")
        if self.attn_tp_k < 0:
            raise ValueError(f"attn_tp_k must be >= 0, got {self.attn_tp_k}")
        if not (0.0 <= float(self.tebd_bridge_theta_min) < TEBD_BRIDGE_THETA_MAX):
            raise ValueError(
                f"tebd_bridge_theta_min must lie in [0, {TEBD_BRIDGE_THETA_MAX:.4f}), got {self.tebd_bridge_theta_min}"
            )

    @property
    def complex_dim(self) -> int:
        """Total complex ensemble width `M * d_sub`."""
        return int(self.num_registers) * int(self.subspace_dim)

    @property
    def effective_bond_dim(self) -> int:
        """Effective MPS bond rank (`1` for `pure_conditioning`, else `bond_dim`)."""
        return 1 if self.macro_schedule == "pure_conditioning" else int(self.bond_dim)


def _init_site_probe_pair(num_registers: int, r_env_max: int) -> tuple[nn.Parameter, nn.Parameter]:
    """Initialize `(M, r_env_max)` complex bond-channel probe favoring `(0,0)` + diagonal bonds."""
    sp_re = SITE_PROBE_NOISE_STD * torch.randn(num_registers, r_env_max, dtype=torch.float32)
    sp_im = SITE_PROBE_NOISE_STD * torch.randn(num_registers, r_env_max, dtype=torch.float32)
    sp_re[:, 0] = 1.0
    chi = int(round(math.sqrt(float(r_env_max))))
    for alpha in range(1, chi):
        diag_idx = alpha * (chi + 1)
        if diag_idx < r_env_max:
            sp_re[:, diag_idx] = SITE_PROBE_DIAG_SCALE
    return nn.Parameter(sp_re), nn.Parameter(sp_im)


def _pad_last_dim(x: Tensor, target: int) -> Tensor:
    cur = x.size(-1)
    return x if cur == target else torch.cat([x, x.new_zeros((*x.shape[:-1], target - cur))], dim=-1)


def _pack_mps_for_axis2(sites_re: list[Tensor], sites_im: list[Tensor], chi_sq: int) -> tuple[Tensor, Tensor]:
    """Pack `M` MPS site tensors into `(B, M, T, d_sub, chi^2)` for `Axis2HouseholderEntangler`."""
    num_m = len(sites_re)
    bsz, seq_t, _, d_sub, _ = sites_re[0].shape
    if num_m >= 3 and all(s.shape == sites_re[1].shape for s in sites_re[1:-1]):
        r0 = _pad_last_dim(sites_re[0].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1), chi_sq)
        i0 = _pad_last_dim(sites_im[0].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1), chi_sq)
        ri = _pad_last_dim(torch.stack(sites_re[1:-1], dim=2).permute(0, 1, 2, 4, 3, 5).reshape(bsz, seq_t, num_m - 2, d_sub, -1), chi_sq)
        ii = _pad_last_dim(torch.stack(sites_im[1:-1], dim=2).permute(0, 1, 2, 4, 3, 5).reshape(bsz, seq_t, num_m - 2, d_sub, -1), chi_sq)
        rl = _pad_last_dim(sites_re[-1].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1), chi_sq)
        il = _pad_last_dim(sites_im[-1].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1), chi_sq)
        return (
            torch.cat([r0.unsqueeze(2), ri, rl.unsqueeze(2)], dim=2).permute(0, 2, 1, 3, 4).contiguous(),
            torch.cat([i0.unsqueeze(2), ii, il.unsqueeze(2)], dim=2).permute(0, 2, 1, 3, 4).contiguous(),
        )
    cols_r = [_pad_last_dim(sites_re[m].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1), chi_sq) for m in range(num_m)]
    cols_i = [_pad_last_dim(sites_im[m].permute(0, 1, 3, 2, 4).reshape(bsz, seq_t, d_sub, -1), chi_sq) for m in range(num_m)]
    return torch.stack(cols_r, dim=1).contiguous(), torch.stack(cols_i, dim=1).contiguous()


def _unpack_mps_from_axis2(packed_re: Tensor, packed_im: Tensor, sites_ref: list[Tensor]) -> tuple[list[Tensor], list[Tensor]]:
    """Unpack `(B, M, T, d_sub, chi^2)` back into per-site `(B, T, chi_l, d_sub, chi_r)` lists."""
    num_m = len(sites_ref)
    bsz, _, seq_t, d_sub, _ = packed_re.shape
    pr, pi = packed_re.permute(0, 2, 1, 3, 4), packed_im.permute(0, 2, 1, 3, 4)

    if num_m >= 3 and all(s.shape == sites_ref[1].shape for s in sites_ref[1:-1]):
        chi = sites_ref[1].size(2)
        r0 = pr[:, :, 0, :, :chi].reshape(bsz, seq_t, 1, d_sub, chi)
        i0 = pi[:, :, 0, :, :chi].reshape(bsz, seq_t, 1, d_sub, chi)
        ri = pr[:, :, 1:-1, :, : chi * chi].reshape(bsz, seq_t, num_m - 2, d_sub, chi, chi).permute(0, 1, 2, 4, 3, 5)
        ii = pi[:, :, 1:-1, :, : chi * chi].reshape(bsz, seq_t, num_m - 2, d_sub, chi, chi).permute(0, 1, 2, 4, 3, 5)
        rl = pr[:, :, -1, :, :chi].reshape(bsz, seq_t, d_sub, chi, 1).permute(0, 1, 3, 2, 4)
        il = pi[:, :, -1, :, :chi].reshape(bsz, seq_t, d_sub, chi, 1).permute(0, 1, 3, 2, 4)
        return [r0] + [ri[:, :, k] for k in range(num_m - 2)] + [rl], [i0] + [ii[:, :, k] for k in range(num_m - 2)] + [il]

    out_re, out_im = [], []
    for m in range(num_m):
        chi_l, _, chi_r = sites_ref[m].shape[2:]
        out_re.append(pr[:, :, m, :, : chi_l * chi_r].reshape(bsz, seq_t, d_sub, chi_l, chi_r).permute(0, 1, 3, 2, 4))
        out_im.append(pi[:, :, m, :, : chi_l * chi_r].reshape(bsz, seq_t, d_sub, chi_l, chi_r).permute(0, 1, 3, 2, 4))
    return out_re, out_im


def _geodesic_blend_batch(
    a_re: Tensor, a_im: Tensor, b_re: Tensor, b_im: Tensor, c_eta: Tensor, s_eta: Tensor, eps: float = MODEL_NORM_EPS
) -> tuple[Tensor, Tensor]:
    """Blend `cos(eta)*A_scaled + sin(eta)*B` and preserve canonical TEBD norm `||B||_F` (`<= 8` args)."""
    out_dt = _resolve_compute_dtype(b_re)
    acc_dt = torch.float64 if b_re.dtype == torch.float64 else torch.float32
    ar, ai = a_re.to(dtype=acc_dt), a_im.to(dtype=acc_dt)
    br, bi = b_re.to(dtype=acc_dt), b_im.to(dtype=acc_dt)
    norm_a = torch.sqrt((ar * ar + ai * ai).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
    norm_b = torch.sqrt((br * br + bi * bi).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
    scale_a = norm_b / norm_a
    mr = c_eta.to(dtype=acc_dt) * (ar * scale_a) + s_eta.to(dtype=acc_dt) * br
    mi = c_eta.to(dtype=acc_dt) * (ai * scale_a) + s_eta.to(dtype=acc_dt) * bi
    norm_m = torch.sqrt((mr * mr + mi * mi).sum(dim=(-3, -2, -1), keepdim=True) + eps * eps)
    scale = norm_b / norm_m
    return (mr * scale).to(dtype=out_dt), (mi * scale).to(dtype=out_dt)


class SU2QuantumKetBridge(nn.Module):
    """Zero-`clamp` per-head $SU(2)$ beam-splitter U-Net skip bridge preserving per-register unit norm."""

    def __init__(
        self,
        complex_dim: int,
        num_heads: int,
        num_layers: int,
        num_registers: int | None = None,
        subspace_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.complex_dim, self.num_heads = int(complex_dim), int(num_heads)
        self.head_dim = self.complex_dim // self.num_heads
        if num_registers is not None and subspace_dim is not None:
            self.num_registers, self.subspace_dim = int(num_registers), int(subspace_dim)
            if self.num_registers * self.subspace_dim != self.complex_dim:
                raise ValueError(
                    f"num_registers ({self.num_registers}) * subspace_dim ({self.subspace_dim}) "
                    f"must equal complex_dim ({self.complex_dim})"
                )
        elif num_registers is not None:
            self.num_registers = int(num_registers)
            if self.complex_dim % self.num_registers != 0:
                raise ValueError(f"complex_dim ({self.complex_dim}) must be divisible by num_registers ({self.num_registers})")
            self.subspace_dim = self.complex_dim // self.num_registers
        elif subspace_dim is not None:
            self.subspace_dim = int(subspace_dim)
            if self.complex_dim % self.subspace_dim != 0:
                raise ValueError(f"complex_dim ({self.complex_dim}) must be divisible by subspace_dim ({self.subspace_dim})")
            self.num_registers = self.complex_dim // self.subspace_dim
        else:
            self.num_registers, self.subspace_dim = self.num_heads, self.head_dim
        self.max_mix = min(UNET_MAX_MIX_CAP, UNET_MAX_MIX_NUMERATOR / float(max(1, int(num_layers) // 2)))
        self.gate_proj = nn.Linear(min(2 * UNET_GATE_FEAT_HALF, 2 * self.complex_dim), self.num_heads, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, UNET_GATE_INIT_BIAS)
        self.phase_angle = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))

    def forward(self, dec_re: Tensor, dec_im: Tensor, enc_re: Tensor, enc_im: Tensor) -> tuple[Tensor, Tensor]:
        """Mix decoder and rotated encoder kets via rational gate `0.5*max_mix*(2u^2/(1+u^2))`."""
        bsz, seq_t, _ = dec_re.shape
        out_dt = _resolve_compute_dtype(dec_re)
        half_f = min(UNET_GATE_FEAT_HALF, self.complex_dim)
        feat = torch.cat([dec_re[..., :half_f], dec_im[..., :half_f]], dim=-1)
        u_gate = 1.0 + UNET_GATE_INPUT_SCALE * self.gate_proj(feat.to(dtype=self.gate_proj.weight.dtype)).float()
        u_sq = u_gate * u_gate
        g = ((0.5 * self.max_mix) * ((2.0 * u_sq) / (1.0 + u_sq))).view(bsz, seq_t, self.num_heads, 1).to(dtype=out_dt)

        c_ph = torch.cos(self.phase_angle).view(1, 1, self.num_heads, 1).to(dtype=out_dt)
        s_ph = torch.sin(self.phase_angle).view(1, 1, self.num_heads, 1).to(dtype=out_dt)
        er_h = enc_re.to(dtype=out_dt).view(bsz, seq_t, self.num_heads, self.head_dim)
        ei_h = enc_im.to(dtype=out_dt).view(bsz, seq_t, self.num_heads, self.head_dim)
        rot_er, rot_ei = er_h * c_ph - ei_h * s_ph, er_h * s_ph + ei_h * c_ph

        dr_h = dec_re.to(dtype=out_dt).view(bsz, seq_t, self.num_heads, self.head_dim)
        di_h = dec_im.to(dtype=out_dt).view(bsz, seq_t, self.num_heads, self.head_dim)
        mix_re = ((1.0 - g) * dr_h + g * rot_er).reshape(bsz, seq_t, self.num_registers, self.subspace_dim)
        mix_im = ((1.0 - g) * di_h + g * rot_ei).reshape(bsz, seq_t, self.num_registers, self.subspace_dim)
        norm_re, norm_im = _split_complex_l2_normalize(mix_re, mix_im, eps=MODEL_NORM_EPS)
        return norm_re.reshape(bsz, seq_t, self.complex_dim), norm_im.reshape(bsz, seq_t, self.complex_dim)


class Int8PhaseVEBank(nn.Module):
    """Value-embedding bank backed by `Int8EquatorialPhaseTable` and lifted to `(B, T, M * d_sub)`."""

    def __init__(self, cfg: QubitEnsembleModelConfig) -> None:
        super().__init__()
        self.num_registers = int(cfg.num_registers)
        self.subspace_dim = int(cfg.subspace_dim)
        self.k_qubits = int(cfg.qubits_per_register)
        self.phase_table = Int8EquatorialPhaseTable(cfg.vocab_size, cfg.num_phases)
        if cfg.lift_mode == "double_phase_stiefel":
            self.ve_lift: ComplexLinear | None = ComplexLinear(cfg.num_phases // 2, cfg.complex_dim)
        else:
            self.register_module("ve_lift", None)
            basis_idx = torch.arange(self.subspace_dim, dtype=torch.long).unsqueeze(1)
            bit_shifts = torch.arange(self.k_qubits - 1, -1, -1, dtype=torch.long).unsqueeze(0)
            self.register_buffer("binary_bits", ((basis_idx >> bit_shifts) & 1).to(torch.float32), persistent=False)
            self.norm_scale = 1.0 / math.sqrt(float(self.subspace_dim))

    def forward(self, idx: Tensor) -> tuple[Tensor, Tensor]:
        """Lift token IDs `(B, T)` to normalized split `(ve_re, ve_im)` of shape `(B, T, d_c)`."""
        phi_ste = self.phase_table(idx)
        bsz, seq_t, _ = phi_ste.shape
        if self.ve_lift is not None:
            z_re, z_im = compute_double_phase_bot_amplitudes(phi_ste)
            l_re, l_im = self.ve_lift(z_re, z_im)
            n_re, n_im = _split_complex_l2_normalize(
                l_re.view(bsz, seq_t, self.num_registers, self.subspace_dim),
                l_im.view(bsz, seq_t, self.num_registers, self.subspace_dim),
                eps=MODEL_NORM_EPS,
            )
            return n_re.reshape(bsz, seq_t, -1), n_im.reshape(bsz, seq_t, -1)

        angles = torch.matmul(phi_ste.view(bsz, seq_t, self.num_registers, self.k_qubits), self.binary_bits.t())  # type: ignore[operator]
        return (
            (torch.cos(angles) * self.norm_scale).to(torch.bfloat16).reshape(bsz, seq_t, -1),
            (torch.sin(angles) * self.norm_scale).to(torch.bfloat16).reshape(bsz, seq_t, -1),
        )


class QuantumCoherentBlock(nn.Module):
    """Coherent entangling block: depth-scheduled TEBD + Axis-2 Householder + SU(2) geodesic skip."""

    def __init__(self, cfg: QubitEnsembleModelConfig, layer_idx: int, coh_idx: int | None = None) -> None:
        super().__init__()
        self.num_registers, self.subspace_dim = int(cfg.num_registers), int(cfg.subspace_dim)
        self.bond_dim, self.complex_dim = cfg.effective_bond_dim, cfg.complex_dim
        self.chi_sq = self.bond_dim * self.bond_dim

        eff_coh_idx = int(layer_idx if coh_idx is None else coh_idx)
        if eff_coh_idx < TEBD_EARLY_LAYER_CUTOFF:
            init_pswap = TEBD_EARLY_PSWAP_ANGLE
        elif cfg.macro_schedule == "1:2":
            init_pswap = TEBD_LATE_1_2_PSWAP_ANGLE
        elif cfg.num_layers <= TEBD_SHALLOW_DEPTH_THRESHOLD:
            init_pswap = TEBD_LATE_8L_PSWAP_ANGLE
        else:
            init_pswap = TEBD_LATE_DEEP_PSWAP_ANGLE

        pair_chunk_size = (
            TEBD_NO_CKPT_LARGE_SUBSPACE_CHUNK_SIZE
            if self.subspace_dim >= DEFAULT_TEBD_CHECKPOINT_SUBSPACE_THRESHOLD
            else None
        )
        self.tebd = TEBDBrickworkLayer(
            TEBDBrickworkConfig(
                num_registers=self.num_registers, subspace_dim=self.subspace_dim, bond_dim=self.bond_dim,
                unitary_mode=cfg.unitary_mode, pairing_mode=cfg.pairing_mode, init_pswap_angle=init_pswap,
                pair_chunk_size=pair_chunk_size, pair_checkpoint=False,
            )
        )
        self.axis2 = Axis2HouseholderEntangler(
            Axis2HouseholderConfig(
                num_heads=self.num_registers, head_dim=self.subspace_dim, top_k=int(cfg.axis2_top_k),
                query_chunk_size=AXIS2_DEFAULT_QUERY_CHUNK_SIZE,
                gate_mode=cfg.axis2_gate_mode, bos_token_id=int(cfg.bos_token_id),
            )
        )
        self.q_proj = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
        self.k_proj = make_complex_or_split_linear(self.complex_dim, self.complex_dim, cfg.qkv_proj_mode)
        self.rope = ComplexRoPE(d_register=self.subspace_dim, base=float(cfg.rope_base))
        self.site_probe_re, self.site_probe_im = _init_site_probe_pair(self.num_registers, self.chi_sq)
        self.eta_max = min(
            COHERENT_SKIP_ETA_MAX,
            max(COHERENT_SKIP_ETA_MIN, COHERENT_SKIP_ETA_NUMERATOR / math.sqrt(float(max(1, cfg.num_layers)))),
        )
        self.eta_raw = nn.Parameter(torch.tensor(COHERENT_SKIP_ETA_RAW_INIT, dtype=torch.float32))
        self.bridge_theta_min: float = float(getattr(cfg, "tebd_bridge_theta_min", TEBD_BRIDGE_THETA_MIN))
        if cfg.tebd_bridge_theta is not None:
            th_min = self.bridge_theta_min
            init_th = max(th_min, min(TEBD_BRIDGE_THETA_MAX - 1.0e-4, float(cfg.tebd_bridge_theta)))
            frac = (init_th - th_min) / max(1.0e-6, TEBD_BRIDGE_THETA_MAX - th_min)
            raw_b = math.sqrt(frac / max(1.0e-6, 1.0 - frac))
            self.bridge_theta_raw: nn.Parameter | None = nn.Parameter(torch.tensor(raw_b, dtype=torch.float32))
            if bool(getattr(cfg, "freeze_tebd_bridge", False)):
                self.bridge_theta_raw.requires_grad_(False)
        else:
            self.register_parameter("bridge_theta_raw", None)

    def effective_skip_eta(self) -> Tensor:
        """Compute bounded SU(2) coherent skip angle `eta in [COHERENT_SKIP_ETA_FLOOR, eta_max)`."""
        eta_f = self.eta_raw.float()
        return COHERENT_SKIP_ETA_FLOOR + (self.eta_max - COHERENT_SKIP_ETA_FLOOR) * (
            eta_f * eta_f / (1.0 + eta_f * eta_f)
        )

    def effective_bridge_theta(self) -> Tensor | None:
        """Compute bounded geodesic TEBD bridge angle `theta in [bridge_theta_min, pi/2)` when enabled."""
        if self.bridge_theta_raw is None:
            return None
        th_min = float(getattr(self, "bridge_theta_min", TEBD_BRIDGE_THETA_MIN))
        b_f = self.bridge_theta_raw.float()
        return th_min + (TEBD_BRIDGE_THETA_MAX - th_min) * (
            b_f * b_f / (1.0 + b_f * b_f)
        )

    def _apply_geodesic_blend_lists(
        self, in_re: list[Tensor], in_im: list[Tensor], tgt_re: list[Tensor], tgt_im: list[Tensor], angle: Tensor
    ) -> tuple[list[Tensor], list[Tensor]]:
        num_m = len(in_re)
        c_ang, s_ang = torch.cos(angle), torch.sin(angle)
        if num_m >= 3 and all(s.shape == in_re[1].shape for s in in_re[1:-1]):
            r0, i0 = _geodesic_blend_batch(in_re[0], in_im[0], tgt_re[0], tgt_im[0], c_ang, s_ang)
            rm, im = _geodesic_blend_batch(
                torch.stack(in_re[1:-1], dim=2), torch.stack(in_im[1:-1], dim=2),
                torch.stack(tgt_re[1:-1], dim=2), torch.stack(tgt_im[1:-1], dim=2), c_ang, s_ang,
            )
            rl, il = _geodesic_blend_batch(in_re[-1], in_im[-1], tgt_re[-1], tgt_im[-1], c_ang, s_ang)
            return [r0] + [rm[:, :, k] for k in range(num_m - 2)] + [rl], [i0] + [im[:, :, k] for k in range(num_m - 2)] + [il]

        pairs = [_geodesic_blend_batch(in_re[m], in_im[m], tgt_re[m], tgt_im[m], c_ang, s_ang) for m in range(num_m)]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    def forward(
        self, sites_re: list[Tensor], sites_im: list[Tensor], doc_ids: Tensor | None = None, capture_audit: bool = False
    ) -> tuple[list[Tensor], list[Tensor], tuple[Tensor, Tensor], dict[str, Any] | None]:
        """Evolve MPS sites through TEBD, Axis-2 Householder, SU(2) skip, and optional TEBD geodesic bridge (`<= 8` args)."""
        t_re, t_im, tebd_diag = self.tebd(sites_re, sites_im, compute_diagnostics=capture_audit)
        bsz, seq_t = t_re[0].shape[:2]
        x_re, x_im = extract_mps_site_summary(t_re, t_im, self.site_probe_re, self.site_probe_im, eps=MODEL_NORM_EPS)
        qr, qi = self.q_proj(x_re, x_im)
        kr, ki = self.k_proj(x_re, x_im)
        cos_2d, sin_2d = self.rope.get_cos_sin(seq_t, qr.device, torch.float32)

        qr_h, qi_h = _split_complex_l2_normalize(
            qr.view(bsz, seq_t, self.num_registers, self.subspace_dim).transpose(1, 2),
            qi.view(bsz, seq_t, self.num_registers, self.subspace_dim).transpose(1, 2),
            cos_t=cos_2d, sin_t=sin_2d, eps=MODEL_NORM_EPS,
        )
        kr_h, ki_h = _split_complex_l2_normalize(
            kr.view(bsz, seq_t, self.num_registers, self.subspace_dim).transpose(1, 2),
            ki.view(bsz, seq_t, self.num_registers, self.subspace_dim).transpose(1, 2),
            cos_t=cos_2d, sin_t=sin_2d, eps=MODEL_NORM_EPS,
        )

        packed_re, packed_im = _pack_mps_for_axis2(t_re, t_im, self.chi_sq)
        ax_packed_re, ax_packed_im = self.axis2(packed_re, packed_im, qr_h, qi_h, kr_h, ki_h, doc_ids)
        ax_re, ax_im = _unpack_mps_from_axis2(ax_packed_re, ax_packed_im, t_re)
        coh_re, coh_im = self._apply_geodesic_blend_lists(t_re, t_im, ax_re, ax_im, self.effective_skip_eta())

        bridge_th = self.effective_bridge_theta()
        if bridge_th is not None:
            out_re, out_im = self._apply_geodesic_blend_lists(sites_re, sites_im, coh_re, coh_im, bridge_th)
            x_re, x_im = extract_mps_site_summary(out_re, out_im, self.site_probe_re, self.site_probe_im, eps=MODEL_NORM_EPS)
        else:
            out_re, out_im = coh_re, coh_im

        audit_info: dict[str, Any] | None = None
        if capture_audit:
            audit_info = {
                "tebd": {
                    "sites_re": [s.detach() for s in out_re], "sites_im": [s.detach() for s in out_im],
                    "bond_re": list(tebd_diag.last_bond_factors_re), "bond_im": list(tebd_diag.last_bond_factors_im),
                    "subspace_dim": self.subspace_dim,
                },
                "axis2": {
                    "module": self.axis2, "psi_re": packed_re.detach(), "psi_im": packed_im.detach(),
                    "q_re": qr_h.detach(), "q_im": qi_h.detach(), "k_re": kr_h.detach(), "k_im": ki_h.detach(),
                    "doc_ids": doc_ids,
                },
            }
        return out_re, out_im, (x_re, x_im), audit_info


def _resolve_macro_schedule(num_layers: int, macro_schedule: MacroScheduleMode) -> list[str]:
    """Resolve deterministic per-layer block kinds (`'coh'` vs `'cond'`) once at `__init__`."""
    if macro_schedule == "pure_conditioning" or num_layers == 1:
        return ["cond"] * num_layers
    if macro_schedule in ("1:2", "1:3", "1:4", "1:5"):
        period = {"1:2": 3, "1:3": 4, "1:4": 5, "1:5": 6}[macro_schedule]
        kinds = ["coh" if (i % period == 0) else "cond" for i in range(num_layers)]
        kinds[-1] = "cond"
        return kinds
    step = 4 if macro_schedule == "3:1" else (3 if macro_schedule == "2:1" else 2)
    kinds = ["cond" if (i % step == step - 1) else "coh" for i in range(num_layers)]
    kinds[-1] = "cond"
    return kinds


def _resolve_cond_windows_and_ve(
    cond_indices: list[int],
    macro_schedule: MacroScheduleMode,
    window_size: int,
    num_ve_banks: int,
    shared_ve_banks: bool = False,
    cond_window_pattern: CondWindowPattern = "last_global",
) -> tuple[dict[int, int], dict[int, int]]:
    """Assign sliding/global attention windows and mirror-symmetric VE bank IDs (`<= 8` args)."""
    n_c = len(cond_indices)
    win_map: dict[int, int] = {}
    ve_map: dict[int, int] = {}
    if shared_ve_banks:
        eff_ve = 0 if (int(num_ve_banks) <= 0 or n_c == 0) else min(int(num_ve_banks), max(1, (n_c + 1) // 2))
    else:
        eff_ve = min(max(0, int(num_ve_banks)), n_c)

    for pos, layer_idx in enumerate(cond_indices):
        if cond_window_pattern in ("hybrid_3_1_w256", "hybrid_3_1"):
            is_global = (pos == n_c - 1) or (pos % 4 == 3)
            eff_w = 256 if cond_window_pattern == "hybrid_3_1_w256" else int(window_size)
        else:
            is_global = (pos == n_c - 1) or (macro_schedule == "pure_conditioning" and n_c >= 4 and (pos % 4 == 3))
            eff_w = int(window_size)
        win_map[layer_idx] = 0 if is_global else eff_w
        if eff_ve > 0:
            if shared_ve_banks:
                pair_pos = min(pos, n_c - 1 - pos)
                if pair_pos < eff_ve:
                    ve_map[layer_idx] = pair_pos
            elif n_c <= eff_ve:
                ve_map[layer_idx] = pos
            elif min(pos, n_c - 1 - pos) < eff_ve:
                ve_map[layer_idx] = min(pos, n_c - 1 - pos)
    return win_map, ve_map


def _resolve_cond_tail_schedules(
    layer_kinds: list[str],
    cfg: QubitEnsembleModelConfig,
) -> tuple[tuple[float, ...] | None, dict[int, float], dict[int, bool]]:
    """Compute per-layer `Psi0HighwayGate` caps and macro-tail `eta_max`/`bond_ortho` maps."""
    hw_scale = float(cfg.cond_tail_hw_scale)
    eta_scale = float(cfg.cond_tail_eta_scale)
    base_hw = float(cfg.psi0_hw_max_theta)
    base_eta = float(cfg.cond_inject_eta_max)
    hw_list: list[float] = []
    cond_eta_map: dict[int, float] = {}
    cond_bo_map: dict[int, bool] = {}
    cond_offset = 0
    any_tail_hw = False
    for idx, kind in enumerate(layer_kinds):
        if kind == "coh":
            cond_offset = 0
            hw_list.append(base_hw)
        else:
            is_tail = cond_offset >= int(cfg.cond_tail_start_offset)
            cond_offset += 1
            if is_tail and hw_scale < 1.0:
                any_tail_hw = True
                hw_list.append(base_hw * hw_scale)
            else:
                hw_list.append(base_hw)
            cond_eta_map[idx] = base_eta * (eta_scale if is_tail else 1.0)
            cond_bo_map[idx] = bool(cfg.cond_bond_ortho or (is_tail and cfg.cond_tail_bond_ortho))
    layer_hw_thetas = tuple(hw_list) if any_tail_hw else None
    return layer_hw_thetas, cond_eta_map, cond_bo_map


class QubitEnsembleEntangledGPT(nn.Module):
    """Qubit-Ensemble Entangled Quantum LM (`3:1`/`2:1`/`1:1`/`1:2`/`1:3`/`1:4`/`1:5` & `pure_conditioning`)."""

    def __init__(self, cfg: QubitEnsembleModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_registers, self.subspace_dim = int(cfg.num_registers), int(cfg.subspace_dim)
        self.bond_dim, self.complex_dim = cfg.effective_bond_dim, cfg.complex_dim
        self.bos_token_id = int(cfg.bos_token_id)

        lift_cfg = QubitPhaseLiftConfig(
            vocab_size=cfg.vocab_size, valid_vocab_size=cfg.valid_vocab_size, num_phases=cfg.num_phases,
            num_registers=cfg.num_registers, qubits_per_register=cfg.qubits_per_register, subspace_dim=cfg.subspace_dim,
            lift_mode=cfg.lift_mode, bigram_smear_init=(0.0 if cfg.use_bigram_smear else cfg.bigram_smear_init),
            bos_token_id=cfg.bos_token_id, initial_fibers=cfg.initial_fibers,
        )
        self.read_in = QubitEnsembleReadIn(lift_cfg)
        self.bigram_smear: CausalBigramKetSmear | None = (
            CausalBigramKetSmear(self.num_registers, alpha_init=BIGRAM_SMEAR_DEFAULT_ALPHA, bos_token_id=self.bos_token_id)
            if cfg.use_bigram_smear
            else None
        )
        self.readout = QubitEnsembleReadout(
            QubitReadoutConfig(
                readout_mode=cfg.readout_mode, num_registers=cfg.num_registers, subspace_dim=cfg.subspace_dim,
                rays_per_register=cfg.rays_per_register, num_groups=cfg.num_groups, num_prototypes=cfg.num_prototypes,
                vocab_size=cfg.vocab_size, valid_vocab_size=cfg.valid_vocab_size,
                eval_chunk_size=cfg.eval_vocab_chunk_size, train_chunk_size=cfg.train_chunk_size,
                d_bot=lift_cfg.bottleneck_dim, coincidence_ce_mode=cfg.coincidence_ce_mode,
                use_online_zipf_ema=cfg.use_online_zipf_ema,
                use_copy_gate=cfg.use_copy_gate, bos_token_id=cfg.bos_token_id,
                readout_norm_mode=cfg.readout_norm_mode, unigram_prior_scale=cfg.unigram_prior_scale,
                copy_gate_init_bias=cfg.copy_gate_init_bias, freeze_readout_beta=cfg.freeze_readout_beta,
                log_gain_min=cfg.log_gain_min, use_coincidence_gate=cfg.use_coincidence_gate,
                clean_ema_zero_peek=cfg.clean_ema_zero_peek, step_sync_zipf_update=cfg.step_sync_zipf_update,
                center_unigram_prior=cfg.center_unigram_prior, decouple_tie_scale=cfg.decouple_tie_scale,
                proto_log_tau_max=cfg.proto_log_tau_max, free_readout_w_std=cfg.free_readout_w_std,
                readout_gamma=cfg.readout_gamma, zipf_handoff_pseudocount=cfg.zipf_handoff_pseudocount,
            ),
            read_in=self.read_in,
        )
        self._last_eval_copy_ctx: tuple[Tensor, tuple[Tensor, Tensor]] | None = None

        self.layer_kinds = _resolve_macro_schedule(cfg.num_layers, cfg.macro_schedule)
        layer_hw_thetas, cond_eta_map, cond_bo_map = _resolve_cond_tail_schedules(self.layer_kinds, cfg)
        cond_indices = [i for i, k in enumerate(self.layer_kinds) if k == "cond"]
        win_map, self.cond_ve_map = _resolve_cond_windows_and_ve(
            cond_indices, cfg.macro_schedule, cfg.window_size, cfg.num_ve_banks,
            shared_ve_banks=cfg.shared_ve_banks, cond_window_pattern=cfg.cond_window_pattern,
        )
        n_ve_created = (max(self.cond_ve_map.values()) + 1) if (cfg.shared_ve_banks and self.cond_ve_map) else min(max(0, int(cfg.num_ve_banks)), len(cond_indices))
        if cfg.ve_mode == "continuous_bottleneck":
            self.ve_banks = nn.ModuleList([ContinuousBottleneckVEBank(cfg.vocab_size, cfg.ve_bottleneck_dim) for _ in range(n_ve_created)])
            self.ve_generator: ContinuousBottleneckVEGenerator | None = (
                ContinuousBottleneckVEGenerator(self.num_registers, self.subspace_dim, cfg.ve_bottleneck_dim) if n_ve_created > 0 else None
            )
        else:
            self.ve_banks = nn.ModuleList([Int8PhaseVEBank(cfg) for _ in range(n_ve_created)])
            self.register_module("ve_generator", None)
        self.ve_proj: ComplexRegisterVEProj | None = ComplexRegisterVEProj(self.num_registers, self.subspace_dim) if (cfg.use_ve_proj and len(self.ve_banks) > 0) else None

        blocks_list: list[nn.Module] = []
        coh_counter = 0
        for idx, kind in enumerate(self.layer_kinds):
            if kind == "coh":
                blocks_list.append(QuantumCoherentBlock(cfg, idx, coh_idx=coh_counter))
                coh_counter += 1
            else:
                blocks_list.append(QuantumConditioningBlock(ConditioningBlockConfig(
                    num_registers=cfg.num_registers, subspace_dim=cfg.subspace_dim, bond_dim=self.bond_dim,
                    num_attn_heads=cfg.num_attn_heads, window_size=win_map[idx], has_ve=(idx in self.cond_ve_map),
                    has_v0=True, purity_ceil=cfg.purity_ceil, eps=MODEL_NORM_EPS, rope_base=cfg.rope_base,
                    qkv_proj_mode=cfg.qkv_proj_mode, shared_ve_banks=cfg.shared_ve_banks,
                    use_xsa=cfg.use_xsa, cond_vac_init=cfg.cond_vac_init, cond_inject_eta_max=cond_eta_map[idx],
                    cond_schur_mode=cfg.cond_schur_mode, rope_per_register=(cfg.rope_per_register or cfg.attn_tp_k > 0),
                    use_algebraic_p_vac=cfg.use_algebraic_p_vac, attn_tp_k=cfg.attn_tp_k,
                    cond_bond_ortho=cond_bo_map[idx], inject_purity_ceil=cfg.cond_inject_purity_ceil,
                )))
        self.blocks = nn.ModuleList(blocks_list)
        mlp_hidden = max(self.complex_dim, int(round(float(self.complex_dim) * float(cfg.mlp_expansion))))
        self.channel_mlp_map: dict[int, int] = {}
        mlp_list: list[RationalGatedChannelMLP] = []
        if cfg.use_channel_mlp:
            for layer_i, kind_i in enumerate(self.layer_kinds):
                if cfg.channel_mlp_placement == "conditioning_only" and kind_i != "cond":
                    continue
                self.channel_mlp_map[layer_i] = len(mlp_list)
                mlp_list.append(
                    RationalGatedChannelMLP(
                        self.complex_dim,
                        hidden_dim=mlp_hidden,
                        eps=MODEL_NORM_EPS,
                        mode=cfg.channel_mlp_mode,
                        add_scale=cfg.channel_mlp_add_scale,
                        schur_max=cfg.channel_mlp_schur_max,
                    )
                )
        self.channel_mlps = nn.ModuleList(mlp_list)
        self.psi0_highway: Psi0HighwayGate | None = (
            Psi0HighwayGate(
                cfg.num_layers,
                self.num_registers,
                max_theta=cfg.psi0_hw_max_theta,
                layer_max_theta=layer_hw_thetas,
            )
            if cfg.use_psi0_highway
            else None
        )

        half_l = cfg.num_layers // 2
        self.unet_pair_map: dict[int, int] = {}
        bridges: list[SU2QuantumKetBridge] = []
        if cfg.use_unet_skips and cfg.num_layers >= 2:
            for idx in range(half_l, cfg.num_layers):
                if self.layer_kinds[idx] == "cond" and (cfg.num_layers - 1 - idx) < half_l:
                    self.unet_pair_map[idx] = len(bridges)
                    bridges.append(
                        SU2QuantumKetBridge(
                            self.complex_dim,
                            cfg.num_attn_heads,
                            cfg.num_layers,
                            num_registers=self.num_registers,
                            subspace_dim=self.subspace_dim,
                        )
                    )
        self.unet_bridges = nn.ModuleList(bridges)

        if self.bond_dim > 1 and cfg.multi_fiber_readout:
            self.readout_fiber_weights: nn.Parameter | None = nn.Parameter(
                torch.ones(self.num_registers, self.bond_dim * self.bond_dim, dtype=torch.float32)
            )
            self.register_parameter("readout_env_probe_re", None)
            self.register_parameter("readout_env_probe_im", None)
        elif self.bond_dim > 1:
            self.readout_env_probe_re, self.readout_env_probe_im = _init_site_probe_pair(
                self.num_registers, self.bond_dim * self.bond_dim
            )
            self.register_parameter("readout_fiber_weights", None)
        else:
            self.register_parameter("readout_env_probe_re", None)
            self.register_parameter("readout_env_probe_im", None)
            self.register_parameter("readout_fiber_weights", None)

    def _run_layer(
        self,
        layer_idx: int,
        sites_re: list[Tensor],
        sites_im: list[Tensor],
        layer_inputs: tuple[Tensor, tuple[Tensor, Tensor], tuple[Tensor, Tensor] | None, tuple[Tensor, Tensor] | None, tuple[Tensor, Tensor]],
        capture_audit: bool = False,
    ) -> tuple[list[Tensor], list[Tensor], tuple[Tensor, Tensor], dict[str, Any] | None, Tensor | None]:
        doc_ids, v0_pair, ve_pair, enc_pair, psi0_pair = layer_inputs
        blk = self.blocks[layer_idx]
        p_noclick: Tensor | None = None
        if self.layer_kinds[layer_idx] == "coh":
            out_re, out_im, x_pair, audit_info = blk(sites_re, sites_im, doc_ids, capture_audit)  # type: ignore[misc]
        else:
            unet_mix: tuple[Tensor, Tensor] | None = None
            if enc_pair is not None and layer_idx in self.unet_pair_map:
                dec_re, dec_im = extract_mps_site_summary(
                    sites_re, sites_im, blk.site_probe_re, blk.site_probe_im, eps=MODEL_NORM_EPS  # type: ignore[arg-type]
                )
                unet_mix = self.unet_bridges[self.unet_pair_map[layer_idx]](dec_re, dec_im, enc_pair[0], enc_pair[1])
            out_re, out_im, x_pair, p_noclick = blk.forward_with_vac(  # type: ignore[attr-defined]
                sites_re, sites_im, doc_ids, v0_pair, ve_pair, unet_mix
            )
            audit_info = None
        mlp_mod = self.channel_mlps[self.channel_mlp_map[layer_idx]] if layer_idx in self.channel_mlp_map else None
        out_re, out_im = run_purity_bounded_post_block_steps(
            (out_re, out_im), mlp_mod, self.psi0_highway, (layer_idx, self.layer_kinds[layer_idx], psi0_pair),
            (getattr(blk, "site_probe_re", None), getattr(blk, "site_probe_im", None)), self.cfg.cond_inject_purity_ceil, eps=MODEL_NORM_EPS,
        )
        if audit_info is not None:
            audit_info["tebd"]["sites_re"] = [s.detach() for s in out_re]
            audit_info["tebd"]["sites_im"] = [s.detach() for s in out_im]
        return out_re, out_im, x_pair, audit_info, p_noclick

    def _forward_mps_stack_with_vac(
        self, idx: Tensor, capture_audit: bool = False
    ) -> tuple[list[Tensor], list[Tensor], list[dict[str, Any]], list[dict[str, Any]], tuple[Tensor, Tensor], Tensor | None]:
        doc_ids = compute_doc_ids_from_tokens(idx, bos_token_id=self.bos_token_id)
        psi0_re, psi0_im, z0_re, z0_im = self.read_in(idx)
        if self.bigram_smear is not None:
            psi0_re, psi0_im = self.bigram_smear(psi0_re, psi0_im, doc_ids=doc_ids, idx=idx)
        bsz, seq_t = psi0_re.shape[:2]
        if psi0_re.ndim == 5:
            v0_r, v0_i = _split_complex_l2_normalize(psi0_re.mean(dim=-1), psi0_im.mean(dim=-1), eps=MODEL_NORM_EPS)
            v0_pair = (v0_r.reshape(bsz, seq_t, self.complex_dim), v0_i.reshape(bsz, seq_t, self.complex_dim))
        else:
            v0_pair = (psi0_re.reshape(bsz, seq_t, self.complex_dim), psi0_im.reshape(bsz, seq_t, self.complex_dim))
        if self.ve_generator is not None:
            ve_outputs = [
                self.ve_proj(*self.ve_generator(bank(idx))) if self.ve_proj is not None else self.ve_generator(bank(idx))
                for bank in self.ve_banks
            ]
        else:
            ve_outputs = [self.ve_proj(*bank(idx)) if self.ve_proj is not None else bank(idx) for bank in self.ve_banks]

        mps = from_multi_fiber_registers(psi0_re, psi0_im, bond_dim=self.bond_dim)
        sites_re, sites_im = mps.sites_re, mps.sites_im
        enc_kets: dict[int, tuple[Tensor, Tensor]] = {}
        half_l = self.cfg.num_layers // 2
        tebd_records, axis2_records = [], []
        use_ckpt = bool(self.cfg.use_grad_checkpoint and self.training and torch.is_grad_enabled() and not capture_audit)
        psi0_pair = (psi0_re, psi0_im)
        p_vac: Tensor | None = None

        for layer_idx in range(self.cfg.num_layers):
            ve_pair = ve_outputs[self.cond_ve_map[layer_idx]] if layer_idx in self.cond_ve_map else None
            enc_pair = enc_kets.get(self.cfg.num_layers - 1 - layer_idx) if layer_idx in self.unet_pair_map else None
            layer_inputs = (doc_ids, v0_pair, ve_pair, enc_pair, psi0_pair)

            layer_ckpt = use_ckpt and (self.cfg.grad_checkpoint_mode == "all" or self.layer_kinds[layer_idx] == "cond")
            if layer_ckpt:
                def _ckpt_fn(sr_t: tuple[Tensor, ...], si_t: tuple[Tensor, ...], li: int = layer_idx, inp: tuple[Any, ...] = layer_inputs):
                    nr, ni, x_p, _, p_nc = self._run_layer(li, list(sr_t), list(si_t), inp, False)
                    return tuple(nr), tuple(ni), x_p[0], x_p[1], (p_nc if p_nc is not None else x_p[0].new_empty(0))

                nr_t, ni_t, xr, xi, p_nc_t = checkpoint(_ckpt_fn, tuple(sites_re), tuple(sites_im), use_reentrant=False)
                sites_re, sites_im, x_pair, audit_info = list(nr_t), list(ni_t), (xr, xi), None
                p_noclick = p_nc_t if p_nc_t.numel() > 0 else None
            else:
                sites_re, sites_im, x_pair, audit_info, p_noclick = self._run_layer(
                    layer_idx, sites_re, sites_im, layer_inputs, capture_audit
                )

            if p_noclick is not None:
                p_vac = accumulate_algebraic_p_vac(p_vac, p_noclick, self.num_registers)

            if layer_idx < half_l:
                enc_kets[layer_idx] = x_pair

            if capture_audit:
                if audit_info is not None:
                    tebd_records.append(audit_info["tebd"])
                    axis2_records.append(audit_info["axis2"])
                elif self.cfg.macro_schedule == "pure_conditioning":
                    tebd_records.append({
                        "sites_re": [s.detach() for s in sites_re], "sites_im": [s.detach() for s in sites_im],
                        "bond_re": [], "bond_im": [], "subspace_dim": self.subspace_dim,
                    })

        return sites_re, sites_im, tebd_records, axis2_records, (z0_re, z0_im), p_vac

    def _forward_mps_stack(
        self, idx: Tensor, capture_audit: bool = False
    ) -> tuple[list[Tensor], list[Tensor], list[dict[str, Any]], list[dict[str, Any]], tuple[Tensor, Tensor]]:
        sites_re, sites_im, tebd_records, axis2_records, z0_pair, _ = self._forward_mps_stack_with_vac(
            idx, capture_audit=capture_audit
        )
        return sites_re, sites_im, tebd_records, axis2_records, z0_pair

    def _forward_backbone_full(self, idx: Tensor) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor], Tensor | None]:
        sites_re, sites_im, _, _, z0_pair, p_vac = self._forward_mps_stack_with_vac(idx, capture_audit=False)
        bsz, seq_t = idx.shape
        if self.bond_dim == 1:
            psi_re, psi_im = _split_complex_l2_normalize(
                torch.stack([s[:, :, 0, :, 0] for s in sites_re], dim=2),
                torch.stack([s[:, :, 0, :, 0] for s in sites_im], dim=2),
                eps=MODEL_NORM_EPS,
            )
            return psi_re, psi_im, z0_pair, p_vac

        pur_re, pur_im = to_single_site_purifications(sites_re, sites_im)
        if self.cfg.multi_fiber_readout:
            return pur_re, pur_im, z0_pair, p_vac
        r_env = pur_re.size(-1)
        assert self.readout_env_probe_re is not None and self.readout_env_probe_im is not None
        pr = self.readout_env_probe_re[:, :r_env].view(1, 1, self.num_registers, 1, r_env).to(dtype=pur_re.dtype)
        pi = self.readout_env_probe_im[:, :r_env].view(1, 1, self.num_registers, 1, r_env).to(dtype=pur_im.dtype)
        ket_re = (pur_re * pr + pur_im * pi).sum(dim=-1)
        ket_im = (pur_im * pr - pur_re * pi).sum(dim=-1)
        psi_re, psi_im = _split_complex_l2_normalize(
            ket_re.view(bsz, seq_t, self.num_registers, self.subspace_dim),
            ket_im.view(bsz, seq_t, self.num_registers, self.subspace_dim),
            eps=MODEL_NORM_EPS,
        )
        return psi_re, psi_im, z0_pair, p_vac

    def _forward_backbone_with_z0(self, idx: Tensor) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
        psi_re, psi_im, z0_pair, _ = self._forward_backbone_full(idx)
        return psi_re, psi_im, z0_pair

    def forward_backbone(self, idx: Tensor) -> tuple[Tensor, Tensor]:
        """Run phase lift + macro-block stack returning `(B, T, M, d_sub)` or `(B, T, M, d_sub, r_env)`."""
        psi_re, psi_im, _ = self._forward_backbone_with_z0(idx)
        return psi_re, psi_im

    def extract_readout_features(self, idx: Tensor) -> Tensor:
        """Compute `(B, T, d_read)` features for `evaluate_qubit_ensemble_*` without full logits."""
        psi_re, psi_im, z0_pair, p_vac = self._forward_backbone_full(idx)
        if self.cfg.use_copy_gate:
            self._last_eval_copy_ctx = (idx.detach(), (z0_pair[0].detach(), z0_pair[1].detach()))
        return self.readout.extract_readout_features(
            psi_re, psi_im, fiber_weights=self.readout_fiber_weights, p_vac=p_vac
        )

    def forward_loss(self, idx: Tensor, targets: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute chunked CE loss without materializing `(B, T, V)` training logits."""
        psi_re, psi_im, z0_pair, p_vac = self._forward_backbone_full(idx)
        h_read = self.readout.extract_readout_features(psi_re, psi_im, fiber_weights=self.readout_fiber_weights, p_vac=p_vac)
        return self.readout.forward_loss_from_features(
            h_read, targets, phase_table=self.read_in.phase_table, read_in=self.read_in, idx=idx, z0_pair=z0_pair
        )

    @torch.no_grad()
    def update_zipf_from_step_targets_(self, targets: Tensor) -> None:
        """Update online Zipf tracker once per optimizer step (`step_sync_zipf_update=True`)."""
        self.readout.update_zipf_from_targets_(targets)

    def forward(self, idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        """Return `(loss, aux)` when `targets` is given, else `(h_read, aux)`."""
        if targets is not None:
            return self.forward_loss(idx, targets)
        h_read = self.extract_readout_features(idx)
        return h_read, {"readout_norm": h_read.detach().float().norm(dim=-1).mean()}

    @torch.no_grad()
    def prepare_eval_cache(self) -> None:
        """Pre-materialize hoisted vocabulary tables once outside chunked validation loops."""
        self.readout.prepare_eval_cache(self.read_in.phase_table, read_in=self.read_in)

    @torch.no_grad()
    def eval_chunked_logits_loss_top1(
        self, h_read: Tensor, targets: Tensor, eval_chunk_size: int | None = None
    ) -> tuple[float, float, int]:
        """Delegate chunked evaluation on `valid_vocab_size` to `QubitEnsembleReadout`."""
        eff_chunk = int(self.cfg.eval_vocab_chunk_size if eval_chunk_size is None else eval_chunk_size)
        idx_arg: Tensor | None = None
        z0_arg: tuple[Tensor, Tensor] | None = None
        if self.cfg.use_copy_gate and self._last_eval_copy_ctx is not None:
            if tuple(self._last_eval_copy_ctx[0].shape) == tuple(h_read.shape[:-1]):
                idx_arg, z0_arg = self._last_eval_copy_ctx
            self._last_eval_copy_ctx = None
        return self.readout.eval_chunked_logits_loss_top1(
            h_read, targets, eval_chunk_size=eff_chunk, idx=idx_arg, z0_pair=z0_arg
        )

    @torch.no_grad()
    def wrap_phases_(self) -> None:
        """Wrap all `Int8EquatorialPhaseTable` master parameters onto `[-pi, pi)` after optimizer steps."""
        self.read_in.phase_table.wrap_phases_()
        for bank in self.ve_banks:
            if hasattr(bank, "phase_table"):
                bank.phase_table.wrap_phases_()
        if hasattr(self.readout.strategy, "_eval_cache_valid"):
            self.readout.strategy._eval_cache_valid = False

    @torch.no_grad()
    def export_int8_phases(self) -> dict[str, Tensor]:
        """Export signed `int8` phase codes for `read_in` and phase-based `ve_banks`."""
        return {
            "read_in": self.read_in.phase_table.export_int8(),
            **{f"ve_{i}": b.phase_table.export_int8() for i, b in enumerate(self.ve_banks) if hasattr(b, "phase_table")},
        }

    @torch.no_grad()
    def extract_entanglement_audit_data(
        self, tokens: Tensor, bos_token_id: int = DEFAULT_BOS_TOKEN_ID
    ) -> dict[str, list[dict[str, Any]]]:
        """Return `tebd_layers` and `axis2_layers` telemetry records for `audit_model_entanglement_and_impurity`."""
        del bos_token_id
        _, _, tebd_records, axis2_records, _ = self._forward_mps_stack(tokens, capture_audit=True)
        return {"tebd_layers": tebd_records, "axis2_layers": axis2_records}


def build_qubit_ensemble_model(cfg: QubitEnsembleModelConfig) -> QubitEnsembleEntangledGPT:
    """Construct a zero-data-peek `QubitEnsembleEntangledGPT` from `QubitEnsembleModelConfig`."""
    return QubitEnsembleEntangledGPT(cfg)


def classify_qubit_ensemble_parameters(model: QubitEnsembleEntangledGPT) -> dict[str, list[nn.Parameter]]:
    """Partition parameters for Joint-Complex `StiefelMuon`, Real `StiefelMuon`, Euclidean `Muon`, and `AdamW`."""
    muon_complex_pairs, muon_real_matrices, muon_real_euclidean, phase_tables, adam_readout, adam_body = (
        [], [], [], [], [], []
    )
    param_map = {name: p for name, p in model.named_parameters() if p.requires_grad}
    split_weight_ids = {id(m.weight) for m in model.modules() if isinstance(m, SplitRealUnconstrainedLinear)}
    assigned: set[int] = set()

    for name, p in param_map.items():
        if id(p) in assigned:
            continue
        if name.endswith(".phase_fp32"):
            phase_tables.append(p)
        elif id(p) in split_weight_ids:
            muon_real_euclidean.append(p)
        elif name.endswith(".weight_re") or (".tebd.u_" in name and name.endswith("_re")):
            p_im = param_map.get(name[:-3] + "_im")
            if p_im is not None and p_im.shape == p.shape:
                muon_complex_pairs.extend([p, p_im])
                assigned.add(id(p_im))
            else:
                adam_body.append(p)
        elif name.startswith("readout.strategy.") and name.endswith((".codebook", ".prototypes", ".group_codebook", ".tie_proj.weight")):
            muon_real_matrices.append(p)
        elif name.startswith("channel_mlps.") and name.endswith((".w_val.weight", ".w_gate.weight", ".w_up.weight")):
            muon_real_euclidean.append(p)
        elif name.startswith("readout."):
            adam_readout.append(p)
        else:
            adam_body.append(p)
        assigned.add(id(p))

    return {
        "muon_complex_pairs": muon_complex_pairs,
        "muon_real_matrices": muon_real_matrices,
        "muon_real_euclidean": muon_real_euclidean,
        "phase_tables": phase_tables,
        "adam_readout": adam_readout,
        "adam_body": adam_body,
    }


__all__ = [
    "QubitEnsembleEntangledGPT",
    "QubitEnsembleModelConfig",
    "QuantumCoherentBlock",
    "SU2QuantumKetBridge",
    "Int8PhaseVEBank",
    "build_qubit_ensemble_model",
    "classify_qubit_ensemble_parameters",
]
