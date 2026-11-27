"""Int8 Equatorial Phase-to-Register Lift & Orthogonality-Safe Zero-Data-Peek Readout (`Wave 91` / `EXPERIMENT_PLAN_112.md`).

When to Use This Building Block:
- Use `Int8EquatorialPhaseTable` and `QubitEnsembleReadIn` when token embeddings are parameterized as
  equatorial qubit phases $|\\psi(\\phi)\\rangle = \\frac{1}{\\sqrt{2}}(|0\\rangle + e^{i\\phi}|1\\rangle)$ on
  $S^1 = \\mathbb{R} / 2\\pi\\mathbb{Z}$ with lossless signed `int8` storage ($\\phi_q = \\frac{\\pi}{128} q$,
  $q \\in \\{-128, \\dots, 127\\}$) and `float32` master parameters (eliminating `bfloat16` ULP stalling
  near $\\pm\\pi$) while emitting contiguous split `(re, im)` `torch.bfloat16` multi-qubit registers.
- Use `QubitEnsembleReadout` when reading out multi-register qubit ensembles (`M = 16` or `32`) onto
  GPT-2 BPE vocabularies ($V = 50,257$) without suffering $(1/4)^N$ full tensor-product Born underflow
  and without peeking at any training shard prior to Step 0 (`build_zero_data_bpe_rank_zipf_prior` +
  `OnlineCausalZipfTracker`).

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_112.md` / `ORIGINAL_REQUEST.md 2026-11-20T17:16:46Z`):
1. **Master-FP32 / Hot-BF16 Circular Phase Quantization (`Int8EquatorialPhaseTable`)**:
   Near $\\pm\\pi$, `bfloat16` has ULP $= 2^{-6} = 0.015625$, which is $64\\%$ of the `int8` step
   $\\Delta_\\phi = \\pi / 128 \\approx 0.02454$ and stalls AdamW updates. Maintaining `phase_fp32` in
   `torch.float32`, applying modulo-256 circular STE (`q = ((round(128*phi/pi) + 128) & 255) - 128`),
   evaluating $(\\cos\\phi_{\\text{ste}}, \\sin\\phi_{\\text{ste}})$ in `fp32`, and casting lifted states
   immediately to contiguous split `(re, im)` `bfloat16` preserves smooth $S^1$ gradients and lossless
   `int8` export/import with zero `torch.complex64` hot-path allocations.
2. **Two Composable Lifting Arms (`QubitEnsembleReadIn`)**:
   - *Path A (`lift_mode="kronecker"`)*: Exact parameter-free $k$-qubit tensor product
     $|\\psi_m\\rangle = 2^{-k/2} \\bigotimes_{j=0}^{k-1} (|0\\rangle + e^{i\\phi_{m,j}}|1\\rangle)$ ($k \\in \\{2,4\\}$),
     augmented with an optional `<BOS>`-safe rational-gated causal bigram ket smear to break
     flat-$2^{-k/2}$ torus rigidity at Layer 0 without `exp`/`sigmoid`/`tanh`/`relu`.
   - *Path B (`lift_mode="double_phase_stiefel"`)*: Pairs consecutive phases
     $z_j = \\frac{1}{2}(e^{i\\phi_{2j}} + e^{i\\phi_{2j+1}})$ for continuous complex amplitudes
     (including exact destructive zeroing at $\\phi_{2j} - \\phi_{2j+1} = \\pi$) lifted via a
     Joint-Complex `StiefelMuon`-compatible `ComplexLinear` isometry into `(B, T, M, d_sub)`.
3. **Orthogonality-Safe Chunked Readouts & Zero-Data-Peek Calibration (`QubitEnsembleReadout`)**:
   - `parseval_proto`: Traceless POVM ray measurement (`bf16` `2x2` `bmm` + $d_{\\text{sub}}$ trace subtraction)
     $\\to$ Stiefel codebook $\\to$ Parseval $\\mu\\text{P}$ (`beta_0 = 1.48 * sqrt(d_read)`) `256`-prototype
     single-pass chunked CE (`Rule 9`).
   - `grouped_coincidence`: Groups $M$ registers into $G = 4$ disjoint groups $\\to$ per-group Stiefel
     codebook $\\to$ `compiled_m4_coincidence_chunk_step` or `100%` `exp`-free Rule-9 grouped Born CE,
     preventing $(1/4)^N$ product underflow.
   - `coupled_proto`: Ties lifted `int8` token phases `z_tok` directly into `W_eff` alongside `256`
     orthogonal prototypes for zero-shot unseen-token generalization.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..benchmarks.zero_ppmi_byte_pair_cholesky_lab import (
    OnlineCausalZipfTracker,
    build_zero_data_bpe_rank_zipf_prior,
)
from ..kernels.fused_parseval_ce import compiled_m4_coincidence_chunk_step
from .packed_complex_register_density_attn import ComplexLinear
from .qubit_channel_and_copy import COPY_GATE_INIT_BIAS, WelchCopyGate
from .qubit_h3_upgrades import (
    apply_p_vac_readout_damping,
    parseval_proto_chunk_logits as _parseval_proto_chunk_logits,
    resolve_h3_readout_log_prior,
)
from .qubit_unconstrained_ops import (
    DEFAULT_COINCIDENCE_GAMMA,
    DEFAULT_SUBSPACE_VAR_PENALTY,
    DEFAULT_TRACELESS_GAMMA,
    POLY_BORN_EPS,
    POVM_THETA_CLAMP_MAX,
    POVM_THETA_CLAMP_MIN,
    MultiFiberFrameLift,
    _compute_m4_coincidence_observable,
    _compute_poly_povm_weights,
    _eager_m4_coincidence_chunk_step,
    _init_complex_unit_rays,
    _init_online_eval_state,
    _init_real_orthogonal_matrix,
    _online_logsumexp_chunk_update,
)
from .subspace_coincidence_born import subspace_l2_normalize

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with PROJECT.md Section 4.1 & EXPERIMENT_PLAN_112.md (Batch 4 / Batch 5)
# ==============================================================================
DEFAULT_VOCAB_SIZE: int = 50304
DEFAULT_VALID_VOCAB_SIZE: int = 50257
DEFAULT_BOS_TOKEN_ID: int = 50256
DEFAULT_NUM_PHASES: int = 64
DEFAULT_NUM_REGISTERS: int = 32
DEFAULT_QUBITS_PER_REGISTER: int = 2
DEFAULT_SUBSPACE_DIM: int = 4
DEFAULT_BIGRAM_SMEAR_INIT: float = 0.15

DEFAULT_RAYS_PER_REGISTER: int = 8
DEFAULT_NUM_GROUPS: int = 4
DEFAULT_NUM_PROTOTYPES: int = 256
DEFAULT_EVAL_VOCAB_CHUNK_SIZE: int = 4096
DEFAULT_TRAIN_TOKEN_CHUNK_SIZE: int = 1024

INT8_PHASE_STEPS_PER_PI: float = 128.0
INT8_PHASE_INV_STEP_RAD: float = INT8_PHASE_STEPS_PER_PI / math.pi
INT8_PHASE_STEP_RAD: float = math.pi / INT8_PHASE_STEPS_PER_PI
INT8_PHASE_HALF_RANGE: int = 128
INT8_PHASE_MOD_MASK: int = 255
INT8_PHASE_MIN_Q: int = -128
INT8_PHASE_MAX_Q: int = 127
TWO_PI: float = 2.0 * math.pi

COMPLEX_NORM_EPS: float = 1.0e-7
PARSEVAL_MUP_C_STAR: float = 1.48
DEFAULT_PROTOTYPE_ALPHA: float = 0.25
DEFAULT_PROTOTYPE_ALPHA_RAW: float = math.log(DEFAULT_PROTOTYPE_ALPHA / (1.0 - DEFAULT_PROTOTYPE_ALPHA))
DEFAULT_PROTOTYPE_TAU: float = 8.0
LOG_TAU_CLAMP_MIN: float = -1.0
LOG_TAU_CLAMP_MAX: float = 5.0
LOG_GAIN_CLAMP_MIN: float = -1.0
LOG_GAIN_CLAMP_MAX: float = 1.5
COINCIDENCE_GATE_SCALE: float = 0.22
COINCIDENCE_GATE_INIT_SCALE: float = 0.35
DEFAULT_FREE_READOUT_W_STD: float = 0.04
DEFAULT_FREE_READOUT_SOFTCAP: float = 20.0
DEFAULT_COUPLED_RESIDUAL_STD: float = 0.50
DEFAULT_COUPLED_TIE_SCALE: float = 1.0
DEFAULT_COUPLED_TIE_GATE_RAW: float = 0.85
DEFAULT_UNIGRAM_PRIOR_SCALE: float = 1.0

LOG_CLAMP_MIN: float = 1.0e-9
POVM_THETA_INIT_SCALE: float = 4.0


@dataclass(frozen=True)
class QubitPhaseLiftConfig:
    """Configuration for `Int8EquatorialPhaseTable` and `QubitEnsembleReadIn` (`PROJECT.md` §4.1)."""

    vocab_size: int = DEFAULT_VOCAB_SIZE
    valid_vocab_size: int = DEFAULT_VALID_VOCAB_SIZE
    num_phases: int = DEFAULT_NUM_PHASES
    num_registers: int = DEFAULT_NUM_REGISTERS
    qubits_per_register: int = DEFAULT_QUBITS_PER_REGISTER
    subspace_dim: int = DEFAULT_SUBSPACE_DIM
    lift_mode: Literal["kronecker", "double_phase_stiefel"] = "double_phase_stiefel"
    bigram_smear_init: float = DEFAULT_BIGRAM_SMEAR_INIT
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID
    initial_fibers: int = 1

    def __post_init__(self) -> None:
        if self.initial_fibers < 1:
            raise ValueError(f"initial_fibers must be >= 1, got {self.initial_fibers}")
        if self.lift_mode == "kronecker":
            if self.qubits_per_register not in (2, 4):
                raise ValueError(f"kronecker lift requires qubits_per_register in {{2, 4}}, got {self.qubits_per_register}")
            expected_sub = 1 << self.qubits_per_register
            if self.subspace_dim != expected_sub:
                raise ValueError(f"kronecker lift requires subspace_dim == 2**k ({expected_sub}), got {self.subspace_dim}")
            expected_phases = self.num_registers * self.qubits_per_register
            if self.num_phases != expected_phases:
                raise ValueError(f"kronecker lift requires num_phases == num_registers * k ({expected_phases}), got {self.num_phases}")
        elif self.lift_mode == "double_phase_stiefel":
            if self.num_phases % 2 != 0:
                raise ValueError(f"double_phase_stiefel requires even num_phases, got {self.num_phases}")
        else:
            raise ValueError(f"Unknown lift_mode: {self.lift_mode!r}")

    @property
    def bottleneck_dim(self) -> int:
        """Complex dimension `d_bot` of the returned bottleneck/lifted state `(B, T, d_bot)`."""
        if self.lift_mode == "double_phase_stiefel":
            return self.num_phases // 2
        return self.num_registers * self.subspace_dim


@dataclass(frozen=True)
class QubitReadoutConfig:
    """Configuration for `QubitEnsembleReadout` (`PROJECT.md` §4.1)."""

    readout_mode: Literal["parseval_proto", "grouped_coincidence", "coupled_proto"] = "parseval_proto"
    num_registers: int = DEFAULT_NUM_REGISTERS
    subspace_dim: int = DEFAULT_SUBSPACE_DIM
    rays_per_register: int = DEFAULT_RAYS_PER_REGISTER
    num_groups: int = DEFAULT_NUM_GROUPS
    num_prototypes: int = DEFAULT_NUM_PROTOTYPES
    vocab_size: int = DEFAULT_VOCAB_SIZE
    valid_vocab_size: int = DEFAULT_VALID_VOCAB_SIZE
    eval_chunk_size: int = DEFAULT_EVAL_VOCAB_CHUNK_SIZE
    train_chunk_size: int = DEFAULT_TRAIN_TOKEN_CHUNK_SIZE
    d_bot: int = DEFAULT_NUM_PHASES // 2
    coincidence_ce_mode: Literal["compiled_m4", "poly_born"] = "compiled_m4"
    use_online_zipf_ema: bool = True
    use_copy_gate: bool = False
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID
    readout_norm_mode: Literal["unit_l2", "free_004"] = "unit_l2"
    unigram_prior_scale: float = DEFAULT_UNIGRAM_PRIOR_SCALE
    copy_gate_init_bias: float = COPY_GATE_INIT_BIAS
    freeze_readout_beta: bool = False
    log_gain_min: float = LOG_GAIN_CLAMP_MIN
    use_coincidence_gate: bool = False
    clean_ema_zero_peek: bool = False
    step_sync_zipf_update: bool = False
    center_unigram_prior: bool = False
    decouple_tie_scale: bool = False
    proto_log_tau_max: float = LOG_TAU_CLAMP_MAX
    free_readout_w_std: float = DEFAULT_FREE_READOUT_W_STD
    readout_gamma: float | None = None
    zipf_handoff_pseudocount: float = 0.0

    @property
    def d_read(self) -> int:
        """Total flattened real readout feature dimension `M * C`."""
        return self.num_registers * self.rays_per_register


# ==============================================================================
# Pure Split-(re, im) BF16 Complex Helpers & Orthogonal Initializers
# ==============================================================================
def _complex_unit_norm_bf16(
    x_re: torch.Tensor,
    x_im: torch.Tensor,
    eps: float = COMPLEX_NORM_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize split `(x_re, x_im)` along `dim=-1` in `float32` and cast to `bfloat16`."""
    xr_f = x_re.float()
    xi_f = x_im.float()
    norm_sq = xr_f.square().sum(dim=-1, keepdim=True) + xi_f.square().sum(dim=-1, keepdim=True)
    inv_norm = torch.rsqrt(norm_sq + eps)
    return (xr_f * inv_norm).to(torch.bfloat16).contiguous(), (xi_f * inv_norm).to(torch.bfloat16).contiguous()


def _quantize_wrap_int8(phi: torch.Tensor) -> torch.Tensor:
    """Wrap `float32` phases onto signed `int8` grid `{-128, ..., 127}` via two's-complement mod 256."""
    return ((torch.round(phi * INT8_PHASE_INV_STEP_RAD).to(torch.int64) + INT8_PHASE_HALF_RANGE) & INT8_PHASE_MOD_MASK) - INT8_PHASE_HALF_RANGE


def compute_double_phase_bot_amplitudes(phi_ste: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute continuous double-phase amplitudes `z_j = 0.5 * (e^{i phi_{2j}} + e^{i phi_{2j+1}})` in `bfloat16`."""
    phi_even = phi_ste[..., 0::2].float()
    phi_odd = phi_ste[..., 1::2].float()
    z_re = 0.5 * (torch.cos(phi_even) + torch.cos(phi_odd))
    z_im = 0.5 * (torch.sin(phi_even) + torch.sin(phi_odd))
    return z_re.to(torch.bfloat16).contiguous(), z_im.to(torch.bfloat16).contiguous()


def _extract_traceless_povm_features(
    psi_re: torch.Tensor,
    psi_im: torch.Tensor,
    rays_re: torch.Tensor,
    rays_im: torch.Tensor,
    d_read: int,
    fiber_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Measure traceless POVM rays via `bf16` `2x2` `bmm` + trace subtraction (`6` args `<= 8`)."""
    r_re, r_im = _complex_unit_norm_bf16(rays_re, rays_im)
    r_2x2 = torch.cat([r_re, r_im], dim=-1).transpose(1, 2).contiguous()
    if psi_re.ndim == 5:
        b_sz, seq_t, m_num, d_sub, r_env = psi_re.shape
        psi_m_re = psi_re.permute(2, 0, 1, 4, 3).reshape(m_num, b_sz * seq_t * r_env, d_sub).to(torch.bfloat16)
        psi_m_im = psi_im.permute(2, 0, 1, 4, 3).reshape(m_num, b_sz * seq_t * r_env, d_sub).to(torch.bfloat16)
    else:
        b_sz, seq_t, m_num, d_sub = psi_re.shape
        r_env = 1
        psi_m_re = psi_re.permute(2, 0, 1, 3).reshape(m_num, b_sz * seq_t, d_sub).to(torch.bfloat16)
        psi_m_im = psi_im.permute(2, 0, 1, 3).reshape(m_num, b_sz * seq_t, d_sub).to(torch.bfloat16)
    p_2x2 = torch.cat([torch.cat([psi_m_re, psi_m_im], dim=-1), torch.cat([psi_m_im, -psi_m_re], dim=-1)], dim=1)
    ov_re, ov_im = torch.bmm(p_2x2, r_2x2).chunk(2, dim=1)
    prob = ov_re.float().square() + ov_im.float().square()
    norm_sq = psi_m_re.float().square().sum(dim=-1, keepdim=True) + psi_m_im.float().square().sum(dim=-1, keepdim=True)
    diff = prob - norm_sq / float(d_sub)
    if psi_re.ndim == 5:
        diff_5d = diff.view(m_num, b_sz, seq_t, r_env, -1)
        if fiber_weights is not None:
            fw_sq = fiber_weights[:, :r_env].float().square()
            fw_norm = (float(r_env) * (fw_sq / (fw_sq.sum(dim=-1, keepdim=True) + COMPLEX_NORM_EPS))).view(m_num, 1, 1, r_env, 1)
            summed = (diff_5d * fw_norm).sum(dim=3)
        else:
            summed = diff_5d.sum(dim=3)
        return summed.permute(1, 2, 0, 3).reshape(b_sz, seq_t, d_read)
    return diff.permute(1, 0, 2).reshape(b_sz, seq_t, d_read)


# ==============================================================================
# Int8 Equatorial Phase Table (FP32 Master + Circular STE + Lossless Int8)
# ==============================================================================
class Int8EquatorialPhaseTable(nn.Module):
    """Equatorial qubit phase embedding table with `float32` master weights and circular `int8` STE."""

    def __init__(
        self,
        vocab_size: int | QubitPhaseLiftConfig = DEFAULT_VOCAB_SIZE,
        num_phases: int | None = None,
    ) -> None:
        super().__init__()
        if isinstance(vocab_size, QubitPhaseLiftConfig):
            v_sz = int(vocab_size.vocab_size)
            n_phases = int(vocab_size.num_phases)
        else:
            v_sz = int(vocab_size)
            n_phases = int(DEFAULT_NUM_PHASES if num_phases is None else num_phases)
        self.vocab_size = v_sz
        self.num_phases = n_phases
        self.phase_fp32 = nn.Parameter(torch.empty((v_sz, n_phases), dtype=torch.float32))
        nn.init.uniform_(self.phase_fp32, -math.pi, math.pi)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Look up `idx` and apply `int8` circular STE returning `float32` phases `(..., num_phases)`."""
        phi = F.embedding(idx.to(torch.long), self.phase_fp32)
        q = _quantize_wrap_int8(phi)
        phi_q = q.to(torch.float32) * INT8_PHASE_STEP_RAD
        return phi_q.detach() + (phi - phi.detach())

    @torch.no_grad()
    def export_int8(self) -> torch.Tensor:
        """Losslessly export quantized `[-128, 127]` `torch.int8` phase codes."""
        return _quantize_wrap_int8(self.phase_fp32).to(torch.int8).contiguous()

    @torch.no_grad()
    def load_int8_(self, q: torch.Tensor) -> None:
        """Load signed `int8` phase codes back into `phase_fp32` losslessly."""
        if tuple(q.shape) != tuple(self.phase_fp32.shape):
            raise ValueError(f"Expected int8 phase shape {tuple(self.phase_fp32.shape)}, got {tuple(q.shape)}")
        q_wrap = ((q.to(torch.int64) + INT8_PHASE_HALF_RANGE) & INT8_PHASE_MOD_MASK) - INT8_PHASE_HALF_RANGE
        self.phase_fp32.copy_(q_wrap.to(device=self.phase_fp32.device, dtype=torch.float32) * INT8_PHASE_STEP_RAD)

    @torch.no_grad()
    def wrap_phases_(self) -> None:
        """Wrap `phase_fp32` master parameters in-place onto `[-pi, pi)` after optimizer steps."""
        self.phase_fp32.copy_(torch.remainder(self.phase_fp32 + math.pi, TWO_PI) - math.pi)


# ==============================================================================
# QubitEnsembleReadIn & Strategy Classes (Path A Kronecker vs Path B Double-Phase Stiefel)
# ==============================================================================
class _KroneckerPhaseLiftStrategy(nn.Module):
    """Path A: Exact parameter-free `k`-qubit Kronecker tensor-product lift + causal `<BOS>`-safe bigram smear."""

    def __init__(self, cfg: QubitPhaseLiftConfig) -> None:
        super().__init__()
        self.num_registers = int(cfg.num_registers)
        self.k_qubits = int(cfg.qubits_per_register)
        self.subspace_dim = int(cfg.subspace_dim)
        self.bos_token_id = int(cfg.bos_token_id)
        self.norm_scale = 1.0 / math.sqrt(float(self.subspace_dim))
        self.flat_scale = 1.0 / math.sqrt(float(self.num_registers))

        basis_idx = torch.arange(self.subspace_dim, dtype=torch.long).unsqueeze(1)
        bit_shifts = torch.arange(self.k_qubits - 1, -1, -1, dtype=torch.long).unsqueeze(0)
        binary_bits = ((basis_idx >> bit_shifts) & 1).to(torch.float32)
        self.register_buffer("binary_bits", binary_bits, persistent=False)

        smear_init = float(max(0.0, min(0.95, cfg.bigram_smear_init)))
        self.enable_smear = smear_init > 0.0
        if self.enable_smear:
            raw_init = smear_init / math.sqrt(max(1.0e-6, 1.0 - smear_init * smear_init))
            self.smear_raw = nn.Parameter(torch.full((1, 1, self.num_registers, 1), raw_init, dtype=torch.float32))
        else:
            self.register_parameter("smear_raw", None)

    def _compute_raw_kronecker_fp32(self, phi_ste: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phi_reg = phi_ste.view(*phi_ste.shape[:-1], self.num_registers, self.k_qubits)
        angles = torch.matmul(phi_reg, self.binary_bits.t())
        return torch.cos(angles) * self.norm_scale, torch.sin(angles) * self.norm_scale

    def lift_single_tokens(self, phi_ste: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Lift `(V_act, N)` `fp32` phases to exact Kronecker `(1, V_act, M, d_sub)` `bf16` kets without smear."""
        psi_re_f, psi_im_f = self._compute_raw_kronecker_fp32(phi_ste.unsqueeze(0))
        return psi_re_f.to(torch.bfloat16).contiguous(), psi_im_f.to(torch.bfloat16).contiguous()

    def forward(self, phi_ste: torch.Tensor, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lift `(B, T, N)` `fp32` phases to unit-norm `(B, T, M, d_sub)` `bf16` kets and `(B, T, d_bot)`."""
        b_sz, seq_t, _ = phi_ste.shape
        psi_re_f, psi_im_f = self._compute_raw_kronecker_fp32(phi_ste)
        if self.enable_smear and self.smear_raw is not None and seq_t > 1:
            gate = self.smear_raw / torch.sqrt(1.0 + self.smear_raw.square())
            not_bos = (idx[:, 1:] != self.bos_token_id).to(torch.float32).unsqueeze(-1).unsqueeze(-1)
            smear_w = gate * not_bos
            mixed_re, mixed_im = psi_re_f.clone(), psi_im_f.clone()
            mixed_re[:, 1:] = psi_re_f[:, 1:] + smear_w * psi_re_f[:, :-1]
            mixed_im[:, 1:] = psi_im_f[:, 1:] + smear_w * psi_im_f[:, :-1]
            psi_re, psi_im = _complex_unit_norm_bf16(mixed_re, mixed_im)
        else:
            psi_re = psi_re_f.to(torch.bfloat16).contiguous()
            psi_im = psi_im_f.to(torch.bfloat16).contiguous()

        z_bot_re = (psi_re.reshape(b_sz, seq_t, -1).float() * self.flat_scale).to(torch.bfloat16).contiguous()
        z_bot_im = (psi_im.reshape(b_sz, seq_t, -1).float() * self.flat_scale).to(torch.bfloat16).contiguous()
        return psi_re, psi_im, z_bot_re, z_bot_im


class _DoublePhaseStiefelLiftStrategy(nn.Module):
    """Path B: Continuous double-phase amplitudes `0.5*(e^{i phi_2j} + e^{i phi_2j+1})` + Complex Stiefel lift."""

    def __init__(self, cfg: QubitPhaseLiftConfig) -> None:
        super().__init__()
        self.num_registers = int(cfg.num_registers)
        self.subspace_dim = int(cfg.subspace_dim)
        self.d_bot = int(cfg.num_phases) // 2
        self.stiefel_lift = ComplexLinear(self.d_bot, self.num_registers * self.subspace_dim)

    def _lift_from_bot(self, z_re: torch.Tensor, z_im: torch.Tensor, b_sz: int, seq_t: int) -> tuple[torch.Tensor, torch.Tensor]:
        lifted_re, lifted_im = self.stiefel_lift(z_re, z_im)
        return _complex_unit_norm_bf16(
            lifted_re.view(b_sz, seq_t, self.num_registers, self.subspace_dim),
            lifted_im.view(b_sz, seq_t, self.num_registers, self.subspace_dim),
        )

    def lift_single_tokens(self, phi_ste: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Lift `(V_act, N)` `fp32` phases via double-phase interference + Stiefel isometry to `(1, V_act, M, d_sub)` `bf16`."""
        z_re, z_im = compute_double_phase_bot_amplitudes(phi_ste.unsqueeze(0))
        return self._lift_from_bot(z_re, z_im, 1, phi_ste.size(0))

    def forward(self, phi_ste: torch.Tensor, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lift `(B, T, N)` `fp32` phases via double-phase interference and Stiefel `ComplexLinear` to `bf16`."""
        del idx
        b_sz, seq_t, _ = phi_ste.shape
        z_bot_re, z_bot_im = compute_double_phase_bot_amplitudes(phi_ste)
        psi_re, psi_im = self._lift_from_bot(z_bot_re, z_bot_im, b_sz, seq_t)
        return psi_re, psi_im, z_bot_re, z_bot_im


class QubitEnsembleReadIn(nn.Module):
    """Equatorial `int8` phase-to-register lift (`exp`/`softmax`/`relu`-free, native `bfloat16` output)."""

    def __init__(
        self,
        cfg: QubitPhaseLiftConfig,
        phase_table: Int8EquatorialPhaseTable | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_bot = cfg.bottleneck_dim
        self.phase_table = phase_table if phase_table is not None else Int8EquatorialPhaseTable(cfg)
        self.lift_strategy: nn.Module = (
            _KroneckerPhaseLiftStrategy(cfg)
            if cfg.lift_mode == "kronecker"
            else _DoublePhaseStiefelLiftStrategy(cfg)
        )
        self.multi_fiber_lift: MultiFiberFrameLift | None = (
            MultiFiberFrameLift(cfg.num_registers, cfg.subspace_dim, self.d_bot, cfg.initial_fibers)
            if cfg.initial_fibers > 1
            else None
        )

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed token IDs `(B, T)` into contiguous `bfloat16` `(psi_re, psi_im, z_bot_re, z_bot_im)`."""
        phi_ste = self.phase_table(idx)
        psi_re, psi_im, z_re, z_im = self.lift_strategy(phi_ste, idx)
        if self.multi_fiber_lift is not None:
            psi_re, psi_im = self.multi_fiber_lift(psi_re, psi_im, z_re, z_im)
        return psi_re, psi_im, z_re, z_im

    def lift_vocab_register_states(self, valid_vocab_size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Lift `[0, V_act)` tokens to `(1, V_act, M, d_sub[, r0])` `bfloat16` register states without smear."""
        v_act = int(self.cfg.valid_vocab_size if valid_vocab_size is None else valid_vocab_size)
        idx = torch.arange(v_act, device=self.phase_table.phase_fp32.device, dtype=torch.long)
        psi_re, psi_im = self.lift_strategy.lift_single_tokens(self.phase_table(idx))  # type: ignore[operator]
        if self.multi_fiber_lift is not None:
            z_re, z_im = self.get_all_vocab_bot_states(v_act)
            psi_re, psi_im = self.multi_fiber_lift(psi_re, psi_im, z_re.unsqueeze(0), z_im.unsqueeze(0))
        return psi_re, psi_im

    def get_all_vocab_bot_states(self, valid_vocab_size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute smear-free bottleneck states `(V_act, d_bot)` in `bfloat16` directly from `phase_table`."""
        v_act = int(self.cfg.valid_vocab_size if valid_vocab_size is None else valid_vocab_size)
        idx = torch.arange(v_act, device=self.phase_table.phase_fp32.device, dtype=torch.long)
        phi_ste = self.phase_table(idx)
        if self.cfg.lift_mode == "double_phase_stiefel":
            return compute_double_phase_bot_amplitudes(phi_ste)
        psi_re, psi_im = self.lift_strategy.lift_single_tokens(phi_ste)  # type: ignore[operator]
        scale = float(self.lift_strategy.flat_scale)  # type: ignore[arg-type]
        return (
            (psi_re.squeeze(0).reshape(v_act, -1).float() * scale).to(torch.bfloat16).contiguous(),
            (psi_im.squeeze(0).reshape(v_act, -1).float() * scale).to(torch.bfloat16).contiguous(),
        )


# ==============================================================================
# Rule-9 Single-Pass Chunked Readout Autograd Functions
# ==============================================================================
class _ParsevalProtoChunkedCEFn(torch.autograd.Function):
    """Rule-9 single-pass token-chunked Parseval muP CE (`bwd_bmm / fwd_bmm = 2.0`, `<= 6` saved tensors)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h_flat: torch.Tensor,
        w_centered: torch.Tensor,
        y_and_copy: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        log_prior_act: torch.Tensor | None,
        scalars: tuple[Any, ...],
        beta_tensor: torch.Tensor | None = None,
        copy_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y_flat, copy_ids = y_and_copy if isinstance(y_and_copy, tuple) else (y_and_copy, None)
        beta_0 = float(beta_tensor.detach().item()) if beta_tensor is not None else float(scalars[0])
        gamma, chunk_sz = float(scalars[1]), max(1, int(scalars[2]))
        softcap = (
            (DEFAULT_FREE_READOUT_SOFTCAP if scalars[3] is True else float(scalars[3]))
            if len(scalars) >= 4
            else 0.0
        )
        n_tok, v_act = h_flat.size(0), w_centered.size(0)
        acc_dt = torch.float64 if h_flat.dtype == torch.float64 else torch.float32
        work_dt = h_flat.dtype
        w_cent_t = w_centered.detach().to(work_dt).t().contiguous()
        prior_f = log_prior_act.detach().to(acc_dt).view(1, -1) if log_prior_act is not None else None
        has_copy = copy_ids is not None and copy_w is not None

        valid_all = (y_flat >= 0) & (y_flat < v_act)
        n_valid = int(valid_all.sum().item())
        total_loss = torch.zeros((), device=h_flat.device, dtype=acc_dt)

        if n_valid > 0:
            for start in range(0, n_tok, chunk_sz):
                end = min(start + chunk_sz, n_tok)
                yc_val = valid_all[start:end]
                if not bool(yc_val.any().item()):
                    continue
                h_c = h_flat[start:end].detach().to(work_dt)
                logits, _, _ = _parseval_proto_chunk_logits(h_c, w_cent_t, prior_f, beta_0, gamma)
                if has_copy:
                    logits = logits.scatter_add(1, copy_ids[start:end], copy_w[start:end].detach().to(logits.dtype))  # type: ignore[index]
                if softcap > 0.0:
                    logits = softcap * torch.tanh(logits / softcap)
                l_shift = logits - torch.amax(logits, dim=-1, keepdim=True)
                yc_safe = torch.where(yc_val, y_flat[start:end], torch.zeros_like(y_flat[start:end]))
                tgt_l = l_shift.gather(1, yc_safe.unsqueeze(1)).squeeze(1)
                nll_c = torch.log(torch.exp(l_shift).sum(dim=-1)) - tgt_l
                total_loss = total_loss + nll_c[yc_val].sum().to(acc_dt)

        empty = torch.empty(0, device=h_flat.device)
        ctx.save_for_backward(h_flat.detach(), w_centered.detach(), y_flat, log_prior_act.detach() if log_prior_act is not None else empty, copy_ids.detach() if copy_ids is not None else empty, copy_w.detach() if copy_w is not None else empty)
        ctx.has_prior = log_prior_act is not None
        ctx.has_copy = has_copy
        ctx.needs_beta_grad = bool(beta_tensor is not None and ctx.needs_input_grad[5])
        ctx.needs_copy_grad = bool(has_copy and ctx.needs_input_grad[6])
        ctx.beta_dtype = beta_tensor.dtype if beta_tensor is not None else torch.float32
        ctx.scalars = (beta_0, gamma, chunk_sz, max(1, n_valid), n_valid, softcap)
        return total_loss / float(max(1, n_valid))

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        h_flat, w_centered, y_flat, prior_saved, copy_ids, copy_w_saved = ctx.saved_tensors
        beta_0, gamma, chunk_sz, n_valid_denom, n_valid, softcap = ctx.scalars
        n_tok, v_act = h_flat.size(0), w_centered.size(0)
        acc_dt = torch.float64 if h_flat.dtype == torch.float64 else torch.float32
        work_dt = h_flat.dtype

        grad_h = torch.zeros_like(h_flat)
        grad_w = torch.zeros_like(w_centered, dtype=acc_dt)
        grad_prior = torch.zeros_like(prior_saved, dtype=acc_dt) if ctx.has_prior else None
        grad_beta = torch.zeros((), device=h_flat.device, dtype=acc_dt) if ctx.needs_beta_grad else None
        grad_copy_w = torch.zeros_like(copy_w_saved, dtype=acc_dt) if ctx.needs_copy_grad else None

        if n_valid == 0:
            gb_out = grad_beta.to(ctx.beta_dtype) if grad_beta is not None else None
            gc_out = grad_copy_w.to(copy_w_saved.dtype) if grad_copy_w is not None else None
            return grad_h, grad_w.to(w_centered.dtype), None, grad_prior, None, gb_out, gc_out

        scale = float(grad_out.detach().item()) / float(n_valid_denom)
        w_cent_w = w_centered.to(work_dt)
        w_cent_t = w_cent_w.t().contiguous()
        prior_f = prior_saved.to(acc_dt).view(1, -1) if ctx.has_prior else None
        valid_all = (y_flat >= 0) & (y_flat < v_act)
        v_idx = torch.arange(v_act, device=h_flat.device).unsqueeze(0)

        for start in range(0, n_tok, chunk_sz):
            end = min(start + chunk_sz, n_tok)
            yc_val = valid_all[start:end]
            if not bool(yc_val.any().item()):
                continue
            h_c = h_flat[start:end].to(work_dt)
            logits, c_pos, o_raw = _parseval_proto_chunk_logits(h_c, w_cent_t, prior_f, beta_0, gamma)
            if ctx.has_copy:
                logits = logits.scatter_add(1, copy_ids[start:end], copy_w_saved[start:end].to(logits.dtype))
            th_sc = None
            if softcap > 0.0:
                th_sc = torch.tanh(logits / softcap)
                logits = softcap * th_sc
            l_shift = logits - torch.amax(logits, dim=-1, keepdim=True)
            exp_l = torch.exp(l_shift)
            probs = exp_l / exp_l.sum(dim=-1, keepdim=True)
            yc_safe = torch.where(yc_val, y_flat[start:end], torch.zeros_like(y_flat[start:end]))
            g_l = (probs - (v_idx == yc_safe.unsqueeze(1)).to(acc_dt)) * (yc_val.to(acc_dt).unsqueeze(1) * scale)
            if th_sc is not None:
                g_l = g_l * (1.0 - th_sc * th_sc)
            if grad_prior is not None:
                grad_prior.add_(g_l.sum(dim=0))
            if grad_beta is not None:
                grad_beta.add_((g_l * o_raw.to(acc_dt)).sum())
            if grad_copy_w is not None:
                grad_copy_w[start:end] = g_l.gather(1, copy_ids[start:end])
            if gamma != 0.0:
                g_c_w = (g_l * (beta_0 * (1.0 + (2.0 * gamma) * c_pos.to(acc_dt)))).to(work_dt)
            else:
                g_c_w = (g_l * beta_0).to(work_dt)
            grad_h[start:end] = torch.bmm(g_c_w.unsqueeze(0), w_cent_w.unsqueeze(0)).squeeze(0).to(h_flat.dtype)
            grad_w.add_(torch.mm(g_c_w.t(), h_c).to(acc_dt))

        gb_out = grad_beta.to(ctx.beta_dtype) if grad_beta is not None else None
        gc_out = grad_copy_w.to(copy_w_saved.dtype) if grad_copy_w is not None else None
        return grad_h, grad_w.to(w_centered.dtype), None, (grad_prior.to(prior_saved.dtype) if grad_prior is not None else None), None, gb_out, gc_out


class _GroupedM4CoincidenceChunkedCEFn(torch.autograd.Function):
    """Single-pass chunked G=4 Subspace Coincidence CE delegating to `compiled_m4_coincidence_chunk_step`."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, h_m: torch.Tensor, w_m: torch.Tensor, y_flat: torch.Tensor, log_prior_act: torch.Tensor | None, scalars: tuple[float, ...], chunk_sz: int
    ) -> torch.Tensor:
        g_num, n_tok, d_grp = h_m.shape
        v_act = w_m.size(1)
        work_dt = h_m.dtype
        w_m_w = w_m.detach().to(work_dt)
        w_m_t = w_m_w.transpose(1, 2).contiguous()
        prior_f = log_prior_act.detach().float().view(1, -1) if log_prior_act is not None else None

        valid_all = (y_flat >= 0) & (y_flat < v_act)
        n_valid = int(valid_all.sum().item())
        inv_n = 1.0 / float(max(1, n_valid))
        total_loss = torch.zeros((), device=h_m.device, dtype=torch.float32)

        ns, nw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        npr = bool(log_prior_act is not None and ctx.needs_input_grad[3])
        dh_m = torch.zeros((g_num, n_tok, d_grp), device=h_m.device, dtype=work_dt) if ns else None
        dw_m = torch.zeros((g_num, v_act, d_grp), device=w_m.device, dtype=work_dt) if nw else None
        dprior = torch.zeros((v_act,), device=h_m.device, dtype=torch.float32) if npr else None

        if n_valid > 0:
            v_idx = torch.arange(v_act, device=h_m.device).unsqueeze(0)
            use_compiled = h_m.is_cuda
            with torch.no_grad():
                for start in range(0, n_tok, max(1, int(chunk_sz))):
                    end = min(start + max(1, int(chunk_sz)), n_tok)
                    h_m_c = h_m[:, start:end].detach().to(work_dt)
                    yc_val = valid_all[start:end].unsqueeze(1)
                    yc_safe = torch.where(yc_val, y_flat[start:end].unsqueeze(1), torch.zeros_like(yc_val, dtype=torch.long))
                    val_f = yc_val.float()
                    w_sharp_m = torch.bmm(h_m_c, w_m_t)
                    if use_compiled:
                        w_diff = torch.zeros((end - start, v_act), device=h_m.device, dtype=work_dt)
                        loss_c, grad_s_m, _, dpr_c = compiled_m4_coincidence_chunk_step(w_sharp_m, w_diff, yc_safe, (val_f, val_f * inv_n), scalars, prior_f, v_idx)
                    else:
                        loss_c, grad_s_m, dpr_c = _eager_m4_coincidence_chunk_step(w_sharp_m, yc_safe, (val_f, val_f * inv_n), scalars, prior_f)
                    total_loss.add_(loss_c)
                    if npr and dprior is not None:
                        dprior.add_(dpr_c)
                    if ns and dh_m is not None:
                        torch.bmm(grad_s_m, w_m_w, out=dh_m[:, start:end])
                    if nw and dw_m is not None:
                        dw_m.baddbmm_(grad_s_m.transpose(1, 2), h_m_c)

        empty = torch.empty(0, device=h_m.device)
        ctx.save_for_backward(dh_m.to(h_m.dtype) if dh_m is not None else empty, dw_m.to(w_m.dtype) if dw_m is not None else empty, dprior.to(log_prior_act.dtype) if (dprior is not None and log_prior_act is not None) else empty)
        ctx.needs = (ns, nw, npr)
        return total_loss * inv_n

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        dh, dw, dpr = ctx.saved_tensors
        ns, nw, npr = ctx.needs
        g = grad_out.float()
        return (dh.float() * g).to(dh.dtype) if ns else None, (dw.float() * g).to(dw.dtype) if nw else None, None, (dpr.float() * g).to(dpr.dtype) if npr else None, None, None


class _GroupedCoincidenceBornChunkedCEFn(torch.autograd.Function):
    """Rule-9 single-pass `100%` `exp`/`softmax`/`relu`-free grouped Born CE (`G=4` algebraic coincidence)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, h_m: torch.Tensor, w_m: torch.Tensor, povm_theta: torch.Tensor, y_flat: torch.Tensor, chunk_sz: int
    ) -> torch.Tensor:
        g_num, n_tok, _ = h_m.shape
        v_act = w_m.size(1)
        work_dt = h_m.dtype
        w_m_t = w_m.detach().to(work_dt).transpose(1, 2).contiguous()
        w_pos, _ = _compute_poly_povm_weights(povm_theta)
        valid_all = (y_flat >= 0) & (y_flat < v_act)
        n_valid = int(valid_all.sum().item())
        total_nll = torch.zeros((), device=h_m.device, dtype=torch.float32)

        if n_valid > 0:
            c_step = max(1, int(chunk_sz))
            for start in range(0, n_tok, c_step):
                end = min(start + c_step, n_tok)
                yc_val = valid_all[start:end]
                if not bool(yc_val.any().item()):
                    continue
                h_m_c = h_m[:, start:end].detach().to(work_dt)
                cos_m = float(g_num) * torch.bmm(h_m_c, w_m_t).float()
                u_g = 1.0 + 0.5 * cos_m
                phi_prod = u_g.square().prod(dim=0)
                intens = phi_prod * w_pos.unsqueeze(0) + POLY_BORN_EPS
                z_part = intens.sum(dim=-1)
                yc_safe = torch.where(yc_val, y_flat[start:end], torch.zeros_like(y_flat[start:end]))
                i_tgt = intens.gather(1, yc_safe.unsqueeze(1)).squeeze(1)
                nll_c = torch.log(z_part) - torch.log(i_tgt)
                total_nll = total_nll + nll_c[yc_val].sum()

        ctx.save_for_backward(h_m.detach(), w_m.detach(), povm_theta.detach(), y_flat)
        ctx.meta = (max(1, int(chunk_sz)), max(1, n_valid), n_valid)
        return total_nll / float(max(1, n_valid))

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        h_m, w_m, povm_theta, y_flat = ctx.saved_tensors
        c_step, n_valid_denom, n_valid = ctx.meta
        g_num, n_tok, _ = h_m.shape
        v_act = w_m.size(1)
        work_dt = h_m.dtype

        grad_h_m = torch.zeros_like(h_m)
        grad_w_m = torch.zeros_like(w_m, dtype=torch.float32)
        grad_w_pos = torch.zeros((v_act,), device=h_m.device, dtype=torch.float32)

        if n_valid == 0:
            return grad_h_m, grad_w_m.to(w_m.dtype), torch.zeros_like(povm_theta), None, None

        scale = float(grad_out.detach().item()) / float(n_valid_denom)
        w_m_w = w_m.to(work_dt)
        w_m_t = w_m_w.transpose(1, 2).contiguous()
        w_pos, u_w = _compute_poly_povm_weights(povm_theta)
        valid_all = (y_flat >= 0) & (y_flat < v_act)
        v_idx = torch.arange(v_act, device=h_m.device).unsqueeze(0)

        for start in range(0, n_tok, c_step):
            end = min(start + c_step, n_tok)
            yc_val = valid_all[start:end]
            if not bool(yc_val.any().item()):
                continue
            h_m_c = h_m[:, start:end].to(work_dt)
            cos_m = float(g_num) * torch.bmm(h_m_c, w_m_t).float()
            u_g = 1.0 + 0.5 * cos_m
            phi_g = u_g.square()
            phi_prod = phi_g.prod(dim=0)
            intens = phi_prod * w_pos.unsqueeze(0) + POLY_BORN_EPS
            z_part = intens.sum(dim=-1)
            yc_safe = torch.where(yc_val, y_flat[start:end], torch.zeros_like(y_flat[start:end]))
            i_tgt = intens.gather(1, yc_safe.unsqueeze(1)).squeeze(1)

            val_f = yc_val.float() * scale
            inv_z = val_f / z_part
            inv_itgt = val_f / i_tgt
            d_intens = inv_z.unsqueeze(1) - (v_idx == yc_safe.unsqueeze(1)).float() * inv_itgt.unsqueeze(1)

            grad_w_pos.add_((d_intens * phi_prod).sum(dim=0))
            d_phi_prod = d_intens * w_pos.unsqueeze(0)
            grad_cos_list = []
            for g_i in range(g_num):
                other_prod = torch.ones_like(phi_prod)
                for g_j in range(g_num):
                    if g_j != g_i:
                        other_prod = other_prod * phi_g[g_j]
                grad_cos_list.append(d_phi_prod * other_prod * u_g[g_i])
            grad_w_c = (float(g_num) * torch.stack(grad_cos_list, dim=0)).to(work_dt)
            grad_h_m[:, start:end] = torch.bmm(grad_w_c, w_m_w).to(h_m.dtype)
            grad_w_m.add_(torch.bmm(grad_w_c.transpose(1, 2), h_m_c).float())

        in_range = (povm_theta.float() > POVM_THETA_CLAMP_MIN) & (povm_theta.float() < POVM_THETA_CLAMP_MAX)
        dw_dtheta = u_w * u_w.square() * in_range.float()
        grad_theta = (grad_w_pos * dw_dtheta).to(povm_theta.dtype)
        return grad_h_m, grad_w_m.to(w_m.dtype), grad_theta, None, None


# ==============================================================================
# Readout Strategy Modules (Rule 3: Resolved Once at __init__)
# ==============================================================================
class _BaseReadoutStrategy(nn.Module):
    """Base interface for `QubitEnsembleReadout` strategies."""

    def project_codebook(self, o_flat: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward_loss(
        self, h_read: torch.Tensor, targets: torch.Tensor, log_prior: torch.Tensor, phase_table: Int8EquatorialPhaseTable | None, read_in: QubitEnsembleReadIn | None = None, rays: tuple[torch.Tensor, torch.Tensor] | None = None, copy_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        raise NotImplementedError

    @torch.no_grad()
    def eval_chunked(
        self, h_read: torch.Tensor, targets: torch.Tensor, log_prior: torch.Tensor, eval_chunk_size: int, copy_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[float, float, int]:
        raise NotImplementedError


class _ParsevalProtoReadoutStrategy(_BaseReadoutStrategy):
    """Parseval muP `256`-prototype traceless readout strategy (`parseval_proto` & base for `coupled_proto`)."""

    def __init__(self, cfg: QubitReadoutConfig, coupled: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.coupled = bool(coupled)
        self.is_free_004 = str(cfg.readout_norm_mode) == "free_004"
        self.d_read = cfg.d_read
        self.v_act = int(cfg.valid_vocab_size)
        self.beta_0 = PARSEVAL_MUP_C_STAR * math.sqrt(float(self.d_read))
        self.gamma = float(cfg.readout_gamma) if cfg.readout_gamma is not None else (0.0 if self.is_free_004 else DEFAULT_TRACELESS_GAMMA)
        self.logit_softcap = DEFAULT_FREE_READOUT_SOFTCAP if self.is_free_004 else 0.0
        self.proto_log_tau_max = float(cfg.proto_log_tau_max)
        self.decouple_tie_scale = bool(cfg.decouple_tie_scale)
        free_std = float(cfg.free_readout_w_std)

        self.codebook = nn.Parameter(_init_real_orthogonal_matrix(self.d_read, self.d_read))
        w_init = torch.randn(cfg.vocab_size, self.d_read, dtype=torch.float32)
        if self.is_free_004:
            w_init.mul_(free_std / math.sqrt(float(self.d_read)))
        elif self.coupled:
            w_init.mul_(DEFAULT_COUPLED_RESIDUAL_STD / math.sqrt(float(self.d_read)))
        else:
            w_init = w_init * torch.rsqrt(w_init.square().sum(dim=-1, keepdim=True).clamp_min(1.0e-8))
        self.w_vocab = nn.Parameter(w_init)
        p_init = _init_real_orthogonal_matrix(cfg.num_prototypes, self.d_read)
        if self.is_free_004:
            p_init = p_init * free_std
        self.prototypes = nn.Parameter(p_init)
        self.proto_alpha_raw = nn.Parameter(torch.tensor(DEFAULT_PROTOTYPE_ALPHA_RAW, dtype=torch.float32))
        self.log_tau = nn.Parameter(torch.tensor(math.log(DEFAULT_PROTOTYPE_TAU), dtype=torch.float32))
        self.freeze_readout_beta = bool(cfg.freeze_readout_beta)
        self.log_gain_min = min(float(cfg.log_gain_min), LOG_GAIN_CLAMP_MAX)
        self.use_coincidence_gate = bool(cfg.use_coincidence_gate)
        if self.use_coincidence_gate:
            self.coincidence_gate: nn.Parameter | None = nn.Parameter(
                _init_real_orthogonal_matrix(self.d_read, self.d_read) * COINCIDENCE_GATE_INIT_SCALE
            )
        else:
            self.register_parameter("coincidence_gate", None)
        self.log_gain = nn.Parameter(
            torch.zeros((), dtype=torch.float32),
            requires_grad=not self.freeze_readout_beta,
        )

        if self.coupled:
            # Orthogonal init keeps Step-0 next-token logits neutral (avoids +28.7 self-copy bias from identity).
            self.tie_proj = nn.Linear(self.d_read, self.d_read, bias=False)
            with torch.no_grad():
                self.tie_proj.weight.copy_(_init_real_orthogonal_matrix(self.d_read, self.d_read))
            self.tie_gate_raw: nn.Parameter | None = nn.Parameter(torch.tensor(DEFAULT_COUPLED_TIE_GATE_RAW, dtype=torch.float32))
            d_bot = max(1, int(cfg.d_bot))
            p_re, p_im = _complex_unit_norm_bf16(torch.randn(self.d_read, d_bot), torch.randn(self.d_read, d_bot))
            self.register_buffer("fallback_probe_re", p_re)
            self.register_buffer("fallback_probe_im", p_im)
        else:
            self.register_parameter("tie_proj", None)
            self.register_parameter("tie_gate_raw", None)
            self.register_buffer("fallback_probe_re", None)
            self.register_buffer("fallback_probe_im", None)
        self.register_buffer("_cached_w_centered", torch.empty(0), persistent=False)
        self._eval_cache_valid: bool = False

    @property
    def proto_alpha(self) -> torch.Tensor:
        """Bounded prototype mixture weight `sigmoid(proto_alpha_raw)` (init `0.25`)."""
        return torch.sigmoid(self.proto_alpha_raw)

    @property
    def proto_tau(self) -> torch.Tensor:
        """Bounded prototype temperature `exp(clamp(log_tau, -1.0, proto_log_tau_max))` (init `8.0`)."""
        return torch.exp(self.log_tau.clamp(LOG_TAU_CLAMP_MIN, self.proto_log_tau_max))

    def _effective_beta_tensor(self) -> torch.Tensor:
        """Return differentiable `beta_0 * exp(clamp(log_gain, log_gain_min, 1.5))` (init `1.0 * beta_0`)."""
        return self.beta_0 * torch.exp(self.log_gain.float().clamp(self.log_gain_min, LOG_GAIN_CLAMP_MAX))

    def project_codebook(self, o_flat: torch.Tensor) -> torch.Tensor:
        """Apply Stiefel codebook + optional `v6d` coincidence gate (`tanh`), normalized unless `free_004`."""
        h_lin = F.linear(o_flat.to(self.codebook.dtype), self.codebook)
        if self.coincidence_gate is not None:
            h_gate = torch.tanh(F.linear(o_flat.to(self.coincidence_gate.dtype), self.coincidence_gate))
            h_cb = h_lin + COINCIDENCE_GATE_SCALE * (h_gate * h_lin)
        else:
            h_cb = h_lin
        if self.is_free_004:
            return h_cb.to(torch.bfloat16)
        return subspace_l2_normalize(h_cb, num_subspaces=1, eps=COMPLEX_NORM_EPS).to(torch.bfloat16)

    def _compute_tied_vocab_features(
        self, phase_table: Int8EquatorialPhaseTable | None, read_in: QubitEnsembleReadIn | None = None, rays: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Compute Z_2/U(1)-invariant `(V_act, d_read)` tie features via shared `read_in` Born POVM or fallback."""
        if read_in is not None and rays is not None:
            if (read_in.cfg.num_registers, read_in.cfg.subspace_dim) != (self.cfg.num_registers, self.cfg.subspace_dim):
                raise ValueError(f"coupled_proto geometry mismatch: read_in=({read_in.cfg.num_registers}, {read_in.cfg.subspace_dim}) vs readout=({self.cfg.num_registers}, {self.cfg.subspace_dim})")
            psi_v_re, psi_v_im = read_in.lift_vocab_register_states(self.v_act)
            o_v = _extract_traceless_povm_features(psi_v_re, psi_v_im, rays[0], rays[1], self.d_read).squeeze(0)
            return self.project_codebook(o_v).float()
        if phase_table is None or self.fallback_probe_re is None or self.fallback_probe_im is None:
            raise ValueError("coupled_proto requires `read_in`+`rays` or `phase_table` for fallback probe.")
        idx = torch.arange(self.v_act, device=phase_table.phase_fp32.device, dtype=torch.long)
        z_re, z_im = compute_double_phase_bot_amplitudes(phase_table(idx))
        d_bot = self.fallback_probe_re.size(-1)
        if z_re.size(-1) != d_bot:
            z_re = F.pad(z_re, (0, max(0, d_bot - z_re.size(-1))))[..., :d_bot]
            z_im = F.pad(z_im, (0, max(0, d_bot - z_im.size(-1))))[..., :d_bot]
        z_rn, z_in = _complex_unit_norm_bf16(z_re, z_im)
        pr_f, pi_f = self.fallback_probe_re.to(z_rn.device).float(), self.fallback_probe_im.to(z_rn.device).float()
        ov_re = z_rn.float() @ pr_f.t() + z_in.float() @ pi_f.t()
        ov_im = z_in.float() @ pr_f.t() - z_rn.float() @ pi_f.t()
        return (ov_re.square() + ov_im.square()) - (1.0 / float(d_bot))

    def _build_effective_vocab_centered(
        self, phase_table: Int8EquatorialPhaseTable | None, read_in: QubitEnsembleReadIn | None = None, rays: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        w_base = self.w_vocab[: self.v_act].float()
        if self.coupled and self.tie_proj is not None and (phase_table is not None or (read_in is not None and rays is not None)):
            z_tok = self._compute_tied_vocab_features(phase_table, read_in, rays)
            tie_gate = torch.sigmoid(self.tie_gate_raw) if self.tie_gate_raw is not None else 1.0
            tie_feat = self.tie_proj(z_tok.to(self.tie_proj.weight.dtype)).float()
            if self.decouple_tie_scale:
                tie_feat = tie_feat * torch.rsqrt(tie_feat.square().sum(dim=-1, keepdim=True) + COMPLEX_NORM_EPS)
            tie_scale = (float(self.cfg.free_readout_w_std) if self.is_free_004 else 1.0) * DEFAULT_COUPLED_TIE_SCALE
            w_base = w_base + (tie_scale * tie_gate) * tie_feat
        w_norm = w_base * torch.rsqrt(w_base.square().sum(dim=-1, keepdim=True) + COMPLEX_NORM_EPS)
        p_raw = self.prototypes.float()
        p_norm = p_raw * torch.rsqrt(p_raw.square().sum(dim=-1, keepdim=True) + COMPLEX_NORM_EPS)
        attn = F.softmax(self.proto_tau * torch.matmul(w_norm, p_norm.t()), dim=-1)
        if self.is_free_004:
            w_eff = w_base + self.proto_alpha * torch.matmul(attn, p_raw)
        else:
            w_comb = w_base + self.proto_alpha * torch.matmul(attn, p_norm)
            w_eff = w_comb * torch.rsqrt(w_comb.square().sum(dim=-1, keepdim=True) + COMPLEX_NORM_EPS)
        return w_eff - w_eff.mean(dim=0, keepdim=True)

    @torch.no_grad()
    def refresh_eval_cache(
        self, phase_table: Int8EquatorialPhaseTable | None, read_in: QubitEnsembleReadIn | None = None, rays: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Materialize and cache `(V_act, d_read)` centered vocab matrix once outside eval loops."""
        w_cent = self._build_effective_vocab_centered(phase_table, read_in, rays).to(torch.bfloat16).contiguous()
        self._cached_w_centered = w_cent
        self._eval_cache_valid = True
        return w_cent

    def forward_loss(
        self, h_read: torch.Tensor, targets: torch.Tensor, log_prior: torch.Tensor, phase_table: Int8EquatorialPhaseTable | None, read_in: QubitEnsembleReadIn | None = None, rays: tuple[torch.Tensor, torch.Tensor] | None = None, copy_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self._eval_cache_valid = False
        w_cent = self._build_effective_vocab_centered(phase_table, read_in, rays).to(h_read.dtype)
        beta_t = self._effective_beta_tensor()
        scalars = (float(beta_t.detach().item()), self.gamma, int(self.cfg.train_chunk_size), self.logit_softcap)
        y_flat = targets.reshape(-1).long()
        y_arg: Any = (y_flat, copy_pair[0]) if copy_pair is not None else y_flat
        cw_arg = copy_pair[1] if copy_pair is not None else None
        loss = _ParsevalProtoChunkedCEFn.apply(h_read.reshape(-1, self.d_read), w_cent, y_arg, log_prior[: self.v_act], scalars, beta_t, cw_arg)
        return loss, {"proto_alpha": self.proto_alpha.detach(), "proto_tau": self.proto_tau.detach(), "beta_eff": beta_t.detach(), "log_gain": self.log_gain.detach()}

    def compute_explicit_logits(
        self, h_read: torch.Tensor, log_prior: torch.Tensor, phase_table: Int8EquatorialPhaseTable | None, read_in: QubitEnsembleReadIn | None = None, rays: tuple[torch.Tensor, torch.Tensor] | None = None, copy_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Compute full `(B, T, V_act)` logits for small-batch verification tests."""
        w_cent = self._build_effective_vocab_centered(phase_table, read_in, rays).to(h_read.dtype)
        c_hat = torch.matmul(h_read.reshape(-1, self.d_read).to(w_cent.dtype), w_cent.t()).float()
        o_raw = c_hat + self.gamma * torch.clamp_min(c_hat, 0.0).square() if self.gamma != 0.0 else c_hat
        beta = float(self._effective_beta_tensor().detach().item())
        logits = beta * o_raw + log_prior[: self.v_act].float().view(1, -1)
        if copy_pair is not None:
            logits = logits.scatter_add(1, copy_pair[0], copy_pair[1].float())
        if self.logit_softcap > 0.0:
            logits = self.logit_softcap * torch.tanh(logits / self.logit_softcap)
        return logits.view(*h_read.shape[:-1], self.v_act)

    @torch.no_grad()
    def eval_chunked(
        self, h_read: torch.Tensor, targets: torch.Tensor, log_prior: torch.Tensor, eval_chunk_size: int, copy_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[float, float, int]:
        """Vocab-chunked online log-sum-exp NLL & Top-1 matching `forward_loss` identically."""
        w_cent = self._cached_w_centered if (self._eval_cache_valid and self._cached_w_centered.numel() > 0) else self._build_effective_vocab_centered(None).to(h_read.dtype)
        h_flat = h_read.reshape(-1, self.d_read).to(w_cent.dtype)
        y_flat = targets.reshape(-1).long()
        valid = (y_flat >= 0) & (y_flat < self.v_act)
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            return 0.0, 0.0, 0

        beta = float(self._effective_beta_tensor().detach().item())
        prior_v = log_prior[: self.v_act].float()
        state = _init_online_eval_state(h_flat.size(0), h_read.device)
        v_chunk = max(128, int(eval_chunk_size))
        for v0 in range(0, self.v_act, v_chunk):
            v1 = min(self.v_act, v0 + v_chunk)
            c_hat = torch.matmul(h_flat, w_cent[v0:v1].t()).float()
            o_raw = c_hat + self.gamma * torch.clamp_min(c_hat, 0.0).square() if self.gamma != 0.0 else c_hat
            lg = beta * o_raw + prior_v[v0:v1].unsqueeze(0)
            if copy_pair is not None:
                c_ids, c_w = copy_pair
                in_v = (c_ids >= v0) & (c_ids < v1)
                lg = lg.scatter_add(1, (c_ids - v0).clamp(0, v1 - v0 - 1), torch.where(in_v, c_w.float(), torch.zeros_like(c_w, dtype=torch.float32)))
            if self.logit_softcap > 0.0:
                lg = self.logit_softcap * torch.tanh(lg / self.logit_softcap)
            state = _online_logsumexp_chunk_update(lg, v0, v1, y_flat, valid, state)

        max_l, sum_exp, tgt_l, _, best_idx = state
        nll = (max_l + torch.log(sum_exp.clamp_min(LOG_CLAMP_MIN))) - tgt_l
        return float(nll[valid].sum().item()), float((best_idx[valid] == y_flat[valid]).sum().item()), n_valid


class _GroupedCoincidenceReadoutStrategy(_BaseReadoutStrategy):
    """Grouped G=4 disjoint register coincidence readout (`compiled_m4` or `exp`-free `poly_born`)."""

    def __init__(self, cfg: QubitReadoutConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_read = cfg.d_read
        self.num_groups = max(1, int(cfg.num_groups))
        if self.d_read % self.num_groups != 0:
            raise ValueError(f"d_read ({self.d_read}) must be divisible by num_groups ({self.num_groups})")
        self.d_group = self.d_read // self.num_groups
        self.v_act = int(cfg.valid_vocab_size)
        self.beta_0 = PARSEVAL_MUP_C_STAR * math.sqrt(float(self.d_read))
        self.use_poly_born = str(cfg.coincidence_ce_mode) == "poly_born"
        if not self.use_poly_born and self.num_groups != DEFAULT_NUM_GROUPS:
            raise ValueError(f"compiled_m4 requires num_groups == {DEFAULT_NUM_GROUPS}, got {self.num_groups}")

        cb_list = [_init_real_orthogonal_matrix(self.d_group, self.d_group) for _ in range(self.num_groups)]
        self.group_codebook = nn.Parameter(torch.stack(cb_list, dim=0))
        w_raw = torch.randn(cfg.vocab_size, self.d_read, dtype=torch.float32)
        self.w_vocab = nn.Parameter(subspace_l2_normalize(w_raw, num_subspaces=self.num_groups, partition_mode="contiguous"))
        if self.use_poly_born:
            log_p_zipf, _, _ = build_zero_data_bpe_rank_zipf_prior(cfg.vocab_size)
            p_init = torch.exp(log_p_zipf).clamp_min(1.0e-8)
            theta_init = POVM_THETA_INIT_SCALE * (torch.pow(p_init / p_init.mean(), 0.25) - 1.0)
            self.povm_theta = nn.Parameter(theta_init.clamp(POVM_THETA_CLAMP_MIN, POVM_THETA_CLAMP_MAX))
        else:
            self.register_parameter("povm_theta", None)

    def project_codebook(self, o_flat: torch.Tensor) -> torch.Tensor:
        """Apply per-group Stiefel codebook `(G, d_group, d_group)` and Product-of-Spheres norm."""
        orig_shape = o_flat.shape
        o_g = o_flat.reshape(-1, self.num_groups, self.d_group).permute(1, 0, 2).to(self.group_codebook.dtype)
        h_g = torch.bmm(o_g, self.group_codebook.transpose(1, 2)).permute(1, 0, 2).reshape(orig_shape)
        return subspace_l2_normalize(h_g, num_subspaces=self.num_groups, eps=COMPLEX_NORM_EPS, partition_mode="contiguous").to(torch.bfloat16)

    def _normalized_vocab_groups(self) -> torch.Tensor:
        w_norm = subspace_l2_normalize(self.w_vocab[: self.v_act].float(), num_subspaces=self.num_groups, eps=COMPLEX_NORM_EPS, partition_mode="contiguous")
        return w_norm.view(self.v_act, self.num_groups, self.d_group).permute(1, 0, 2).contiguous()

    def forward_loss(
        self, h_read: torch.Tensor, targets: torch.Tensor, log_prior: torch.Tensor, phase_table: Int8EquatorialPhaseTable | None, read_in: QubitEnsembleReadIn | None = None, rays: tuple[torch.Tensor, torch.Tensor] | None = None, copy_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del phase_table, read_in, rays, copy_pair
        h_m = h_read.reshape(-1, self.num_groups, self.d_group).permute(1, 0, 2).contiguous()
        w_m = self._normalized_vocab_groups().to(h_read.dtype)
        y_flat = targets.reshape(-1).long()
        if self.use_poly_born and self.povm_theta is not None:
            loss = _GroupedCoincidenceBornChunkedCEFn.apply(h_m, w_m, self.povm_theta[: self.v_act], y_flat, int(self.cfg.train_chunk_size))
            return loss, {"povm_theta_std": self.povm_theta[: self.v_act].detach().std()}

        scalars = (self.beta_0, 0.0, DEFAULT_TRACELESS_GAMMA, DEFAULT_COINCIDENCE_GAMMA, DEFAULT_SUBSPACE_VAR_PENALTY, float(self.num_groups), 0.5)
        loss = _GroupedM4CoincidenceChunkedCEFn.apply(h_m, w_m, y_flat, log_prior[: self.v_act], scalars, int(self.cfg.train_chunk_size))
        return loss, {"group_beta_0": torch.tensor(self.beta_0, device=h_read.device)}

    @torch.no_grad()
    def eval_chunked(
        self, h_read: torch.Tensor, targets: torch.Tensor, log_prior: torch.Tensor, eval_chunk_size: int, copy_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[float, float, int]:
        """Vocab-chunked exact evaluation for both `compiled_m4` and `poly_born` grouped modes."""
        del copy_pair
        w_m = self._normalized_vocab_groups().to(h_read.dtype)
        h_m = h_read.reshape(-1, self.num_groups, self.d_group).permute(1, 0, 2).contiguous()
        y_flat = targets.reshape(-1).long()
        valid = (y_flat >= 0) & (y_flat < self.v_act)
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            return 0.0, 0.0, 0

        dev, n_tok = h_read.device, h_m.size(1)
        v_chunk = max(128, int(eval_chunk_size))
        if self.use_poly_born and self.povm_theta is not None:
            w_pos, _ = _compute_poly_povm_weights(self.povm_theta[: self.v_act])
            z_part = torch.zeros((n_tok,), device=dev, dtype=torch.float32)
            tgt_i = torch.zeros((n_tok,), device=dev, dtype=torch.float32)
            best_i = torch.full((n_tok,), -1.0, device=dev, dtype=torch.float32)
            best_idx = torch.zeros((n_tok,), device=dev, dtype=torch.long)
            for v0 in range(0, self.v_act, v_chunk):
                v1 = min(self.v_act, v0 + v_chunk)
                cos_m = float(self.num_groups) * torch.bmm(h_m, w_m[:, v0:v1].transpose(1, 2)).float()
                intens = (1.0 + 0.5 * cos_m).square().prod(dim=0) * w_pos[v0:v1].unsqueeze(0) + POLY_BORN_EPS
                z_part.add_(intens.sum(dim=-1))
                c_max, c_arg = intens.max(dim=-1)
                better = c_max > best_i
                best_i, best_idx = torch.where(better, c_max, best_i), torch.where(better, c_arg + v0, best_idx)
                in_c = valid & (y_flat >= v0) & (y_flat < v1)
                if bool(in_c.any().item()):
                    tgt_i = torch.where(in_c, intens.gather(1, (y_flat - v0).clamp(0, v1 - v0 - 1).unsqueeze(1)).squeeze(1), tgt_i)
            nll = torch.log(z_part.clamp_min(LOG_CLAMP_MIN)) - torch.log(tgt_i.clamp_min(LOG_CLAMP_MIN))
            return float(nll[valid].sum().item()), float((best_idx[valid] == y_flat[valid]).sum().item()), n_valid

        mean_dots = float(self.num_groups) * torch.bmm(h_m.float(), w_m.float().mean(dim=1, keepdim=True).transpose(1, 2))
        prior_v = log_prior[: self.v_act].float()
        state = _init_online_eval_state(n_tok, dev)
        for v0 in range(0, self.v_act, v_chunk):
            v1 = min(self.v_act, v0 + v_chunk)
            c_m = float(self.num_groups) * torch.bmm(h_m, w_m[:, v0:v1].transpose(1, 2)).float() - mean_dots
            lg = self.beta_0 * _compute_m4_coincidence_observable(c_m) + prior_v[v0:v1].unsqueeze(0)
            state = _online_logsumexp_chunk_update(lg, v0, v1, y_flat, valid, state)
        max_l, sum_exp, tgt_l, _, best_idx = state
        nll = (max_l + torch.log(sum_exp.clamp_min(LOG_CLAMP_MIN))) - tgt_l
        return float(nll[valid].sum().item()), float((best_idx[valid] == y_flat[valid]).sum().item()), n_valid


# ==============================================================================
# Public QubitEnsembleReadout Module
# ==============================================================================
class QubitEnsembleReadout(nn.Module):
    """Orthogonality-safe zero-data-peek chunked readout (`parseval_proto`, `grouped_coincidence`, `coupled_proto`).

    Notes on `coupled_proto`:
    - Pass `read_in=read_in` (via `__init__`, `attach_read_in()`, or `forward_loss()`) to activate the
      gauge-consistent `shared_readin_born` vocabulary tie (`>= 85%` zero-shot unseen-token generalization
      on both `kronecker` and `double_phase_stiefel`).
    - When `read_in is None` and only `phase_table` is supplied, a non-trainable `fallback_probe` Born
      feature map preserves exact `Z_2`/`U(1)` gauge invariance and gradient flow.
    - References to `phase_table` and `read_in` are stored in non-module Python lists (`_attached_*_ref`)
      so `readout.parameters()` and `readout.state_dict()` never duplicate `read_in` parameters.
    """

    def __init__(self, cfg: QubitReadoutConfig, phase_table: Int8EquatorialPhaseTable | None = None, read_in: QubitEnsembleReadIn | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_registers, self.subspace_dim, self.rays_per_register = int(cfg.num_registers), int(cfg.subspace_dim), int(cfg.rays_per_register)
        self.d_read = cfg.d_read
        self._attached_phase_table_ref: list[Int8EquatorialPhaseTable] = [phase_table] if phase_table is not None else ([read_in.phase_table] if read_in is not None else [])
        self._attached_read_in_ref: list[QubitEnsembleReadIn] = [read_in] if read_in is not None else []

        rays_re, rays_im = _init_complex_unit_rays(self.num_registers, self.rays_per_register, self.subspace_dim)
        self.rays_re = nn.Parameter(rays_re)
        self.rays_im = nn.Parameter(rays_im)

        self.zipf_tracker = OnlineCausalZipfTracker(
            cfg.vocab_size, enable_online_ema=cfg.use_online_zipf_ema, clean_ema_zero_peek=cfg.clean_ema_zero_peek,
            valid_vocab_size=cfg.valid_vocab_size, zipf_handoff_pseudocount=cfg.zipf_handoff_pseudocount,
        )
        self.unigram_bias = nn.Parameter(torch.zeros((cfg.vocab_size,), dtype=torch.float32))
        freeze_u = bool(cfg.center_unigram_prior or cfg.clean_ema_zero_peek or cfg.zipf_handoff_pseudocount > 0.0)
        self.unigram_scale = nn.Parameter(torch.tensor(float(cfg.unigram_prior_scale), dtype=torch.float32), requires_grad=not freeze_u)
        self.copy_gate: WelchCopyGate | None = (
            WelchCopyGate(self.d_read, cfg.valid_vocab_size, cfg.bos_token_id, init_bias=float(cfg.copy_gate_init_bias))
            if cfg.use_copy_gate
            else None
        )

        if cfg.readout_mode == "parseval_proto":
            self.strategy: _BaseReadoutStrategy = _ParsevalProtoReadoutStrategy(cfg, coupled=False)
        elif cfg.readout_mode == "coupled_proto":
            self.strategy = _ParsevalProtoReadoutStrategy(cfg, coupled=True)
        elif cfg.readout_mode == "grouped_coincidence":
            self.strategy = _GroupedCoincidenceReadoutStrategy(cfg)
        else:
            raise ValueError(f"Unknown readout_mode: {cfg.readout_mode!r}")

    def attach_phase_table(self, phase_table: Int8EquatorialPhaseTable) -> None:
        """Attach a non-owning `Int8EquatorialPhaseTable` reference for `coupled_proto` eval caching."""
        self._attached_phase_table_ref = [phase_table]

    def attach_read_in(self, read_in: QubitEnsembleReadIn) -> None:
        """Attach a non-owning `QubitEnsembleReadIn` reference for gauge-consistent `coupled_proto` tying."""
        self._attached_read_in_ref = [read_in]
        if not self._attached_phase_table_ref:
            self._attached_phase_table_ref = [read_in.phase_table]

    def _resolve_phase_table(self, phase_table: Int8EquatorialPhaseTable | None = None) -> Int8EquatorialPhaseTable | None:
        if phase_table is not None:
            return phase_table
        if self._attached_phase_table_ref:
            return self._attached_phase_table_ref[0]
        return self._attached_read_in_ref[0].phase_table if self._attached_read_in_ref else None

    def _resolve_read_in(self, read_in: QubitEnsembleReadIn | None = None) -> QubitEnsembleReadIn | None:
        return read_in if read_in is not None else (self._attached_read_in_ref[0] if self._attached_read_in_ref else None)

    @torch.no_grad()
    def prepare_eval_cache(self, phase_table: Int8EquatorialPhaseTable | None = None, read_in: QubitEnsembleReadIn | None = None) -> None:
        """Pre-materialize hoisted vocabulary tables once prior to chunked validation loops."""
        if isinstance(self.strategy, _ParsevalProtoReadoutStrategy):
            self.strategy.refresh_eval_cache(self._resolve_phase_table(phase_table), read_in=self._resolve_read_in(read_in), rays=(self.rays_re, self.rays_im))

    def _current_log_prior(self) -> torch.Tensor:
        log_p_zipf, _ = self.zipf_tracker.current_log_priors()
        return resolve_h3_readout_log_prior(
            log_p_zipf, self.unigram_bias, self.unigram_scale, self.zipf_tracker.batches_seen,
            self.cfg.valid_vocab_size, self.cfg.center_unigram_prior, self.cfg.clean_ema_zero_peek, self.cfg.zipf_handoff_pseudocount,
        )

    @torch.no_grad()
    def update_zipf_from_targets_(self, targets: torch.Tensor) -> None:
        """Update `zipf_tracker` once per optimizer step on valid training targets."""
        if self.cfg.use_online_zipf_ema:
            valid_mask = (targets >= 0) & (targets < int(self.cfg.valid_vocab_size))
            if bool(valid_mask.any().item()):
                self.zipf_tracker.update_from_training_batch_(targets[valid_mask])

    def _compute_copy_pair(
        self, h_read: torch.Tensor, idx: torch.Tensor | None, z0_pair: tuple[torch.Tensor, torch.Tensor] | None
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.copy_gate is None or idx is None or z0_pair is None:
            return None
        return self.copy_gate(h_read, idx, z0_pair, self.zipf_tracker.current_log_priors()[0])

    def extract_readout_features(
        self, psi_re: torch.Tensor, psi_im: torch.Tensor, fiber_weights: torch.Tensor | None = None, p_vac: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Measure traceless POVM rays via `bf16` `2x2` `bmm`, Stiefel codebook, and optional `(1 - p_vac)` damping on `o_flat`."""
        o_flat = _extract_traceless_povm_features(psi_re, psi_im, self.rays_re, self.rays_im, self.d_read, fiber_weights=fiber_weights)
        if p_vac is not None and getattr(self.strategy, "is_free_004", False):
            o_flat = apply_p_vac_readout_damping(o_flat, p_vac, self.num_registers)
            return self.strategy.project_codebook(o_flat)
        h_read = self.strategy.project_codebook(o_flat)
        if p_vac is not None:
            damp = torch.maximum(1.0 - p_vac.float().mean(dim=-1, keepdim=True), p_vac.new_zeros((), dtype=torch.float32))
            h_read = (h_read.float() * damp).to(dtype=h_read.dtype)
        return h_read

    def forward_loss_from_features(
        self, h_read: torch.Tensor, targets: torch.Tensor, phase_table: Int8EquatorialPhaseTable | None = None, read_in: QubitEnsembleReadIn | None = None, idx: torch.Tensor | None = None, z0_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute chunked CE loss from already-extracted `h_read` (`<= 8` args)."""
        if self.training and self.cfg.use_online_zipf_ema and not self.cfg.step_sync_zipf_update:
            self.update_zipf_from_targets_(targets)
        copy_pair = self._compute_copy_pair(h_read, idx, z0_pair)
        loss, extra = self.strategy.forward_loss(h_read, targets, self._current_log_prior(), self._resolve_phase_table(phase_table), read_in=self._resolve_read_in(read_in), rays=(self.rays_re, self.rays_im), copy_pair=copy_pair)
        return loss, {"readout_norm": h_read.detach().float().norm(dim=-1).mean(), "zipf_batches_seen": self.zipf_tracker.batches_seen.detach(), **extra}

    def forward_loss(
        self, psi_re: torch.Tensor, psi_im: torch.Tensor, targets: torch.Tensor, phase_table: Int8EquatorialPhaseTable | None = None, read_in: QubitEnsembleReadIn | None = None, fiber_weights: torch.Tensor | None = None, idx: torch.Tensor | None = None, z0_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute chunked CE loss and update online Zipf tracker strictly during training (`PROJECT.md` §4.1)."""
        h_read = self.extract_readout_features(psi_re, psi_im, fiber_weights=fiber_weights)
        return self.forward_loss_from_features(h_read, targets, phase_table=phase_table, read_in=read_in, idx=idx, z0_pair=z0_pair)

    @torch.no_grad()
    def eval_chunked_logits_loss_top1(
        self, h_read: torch.Tensor, targets: torch.Tensor, eval_chunk_size: int | None = None, idx: torch.Tensor | None = None, z0_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[float, float, int]:
        """Return exact `(nll_sum, top1_hits, valid_token_count)` on `valid_vocab_size` in vocab chunks."""
        if isinstance(self.strategy, _ParsevalProtoReadoutStrategy) and not self.strategy._eval_cache_valid:
            self.strategy.refresh_eval_cache(self._resolve_phase_table(), read_in=self._resolve_read_in(), rays=(self.rays_re, self.rays_im))
        chunk_sz = int(self.cfg.eval_chunk_size if eval_chunk_size is None else eval_chunk_size)
        return self.strategy.eval_chunked(h_read, targets, self._current_log_prior(), chunk_sz, copy_pair=self._compute_copy_pair(h_read, idx, z0_pair))

    @torch.no_grad()
    def compute_explicit_logits(
        self, h_read: torch.Tensor, phase_table: Int8EquatorialPhaseTable | None = None, read_in: QubitEnsembleReadIn | None = None, idx: torch.Tensor | None = None, z0_pair: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Compute explicit `(B, T, V_act)` logits for small-batch full-vocab parity tests."""
        log_prior = self._current_log_prior()
        if isinstance(self.strategy, _ParsevalProtoReadoutStrategy):
            return self.strategy.compute_explicit_logits(h_read, log_prior, self._resolve_phase_table(phase_table), read_in=self._resolve_read_in(read_in), rays=(self.rays_re, self.rays_im), copy_pair=self._compute_copy_pair(h_read, idx, z0_pair))
        if isinstance(self.strategy, _GroupedCoincidenceReadoutStrategy):
            w_m = self.strategy._normalized_vocab_groups().to(h_read.dtype)
            h_m = h_read.reshape(-1, self.strategy.num_groups, self.strategy.d_group).permute(1, 0, 2).contiguous()
            if self.strategy.use_poly_born and self.strategy.povm_theta is not None:
                w_pos, _ = _compute_poly_povm_weights(self.strategy.povm_theta[: self.strategy.v_act])
                cos_m = float(self.strategy.num_groups) * torch.bmm(h_m, w_m.transpose(1, 2)).float()
                intens = (1.0 + 0.5 * cos_m).square().prod(dim=0) * w_pos.unsqueeze(0) + POLY_BORN_EPS
                return torch.log(intens).view(*h_read.shape[:-1], self.strategy.v_act)
            u_m = float(self.strategy.num_groups) * torch.bmm(h_m, w_m.transpose(1, 2)).float()
            o_raw = _compute_m4_coincidence_observable(u_m - u_m.mean(dim=-1, keepdim=True))
            lg = self.strategy.beta_0 * (o_raw - o_raw.mean(dim=-1, keepdim=True)) + log_prior[: self.strategy.v_act].float().unsqueeze(0)
            return lg.view(*h_read.shape[:-1], self.strategy.v_act)
        raise TypeError(f"Unsupported strategy type: {type(self.strategy)}")


__all__ = ["Int8EquatorialPhaseTable", "QubitEnsembleReadIn", "QubitEnsembleReadout", "QubitPhaseLiftConfig", "QubitReadoutConfig", "compute_double_phase_bot_amplitudes"]
