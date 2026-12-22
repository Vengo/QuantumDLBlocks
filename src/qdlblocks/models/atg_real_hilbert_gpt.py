r"""ATG-Guided Real vs. Complex Hilbert Space Born-Attention LM (`Arm B2`, `B1-poly`, `B1-pure`).

When to Use This Building Block:
- Use `AtgRealHilbertConfig`, `AtgRealHilbertGPT`, `init_atg_real_hilbert_model`, and
  `profile_atg_one_step_cuda` for ATG Step 1 Real vs. Complex Hilbert space ablations on
  local 2×RTX 3090 (`8L × d_real=2048`, `A1` Real `O(2048)` Stiefel `QuadKerr` MLP `d_hid=3072r`,
  iso-param Real `2048 -> 1024` QKV `(3, 1024, 2048)` and `1024 -> 2048` O `(2048, 1024)`,
  `H = 8` heads of `d_real = 128`, `4×VE`, `su2_cayley` skips, damped `Compact-WY`, `A2+S2` readout):
  - `arm="b2"`: Complex `U(1)` envelope kernel (`d_c_h = 64`, `s = r^2 + m^2`, `w = s^2 + \gamma_h s^4`).
  - `arm="b1_poly"`: Full Real Hilbert kernel (`d_real = 128`, `s = 0.25 r^2 (1+r)^2`, `w = s^2 + \gamma_h s^4`)
    with `40×`-rescaled vacuum floor matching `B2`'s initial `\Sigma w_h / \varepsilon` ratio.
  - `arm="b1_pure"`: Full Real Hilbert kernel (`d_real = 128`, `s = r^2`, `w = s^2 + \gamma_h s^4`,
    configurable `rope_base`).

Why It Was Built & Compliance Provenance (ATG Step 1 / Guardrails #1–#3 / Gate G4):
- Keeps `Compact-WY`, `su2_cayley` skips, `4×VE`, `A1` MLP, `Z_t` normalization, and `A2+S2` readout
  100% identical across arms so Step 1 Pass A isolates ONLY the Born score kernel.
- Compatible 1-to-1 with `Wave110CudaRiemannianOptimizer`, `Wave110CudaAsyncManifoldEma`,
  `evaluate_rep64k_cuda`, `evaluate_official_10m_cuda`, and `evaluate_official_10m_cuda_p4_carry`.
- 100% `pure_quantum` compliant (`0` `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`/`complex64`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from qdlblocks.kernels.atg_real_born_triton import (
    ATG_REAL_BORN_EPS,
    TritonRealBornConfig,
    triton_real_born_attn,
    triton_real_born_attn_unnorm,
)
from qdlblocks.kernels.option26_triton_kernels import (
    OP26_GDN_CHUNK_SIZE,
    Op26GDN2Config,
    op26_gdn2_chunk64,
)
from qdlblocks.kernels.wave110_triton_quartic_born_attn import (
    W110_TRITON_BORN_EPS,
    TritonQuarticBornConfig,
    triton_quartic_born_attn,
)
from qdlblocks.layers.atg_pass2_modules import (
    SR2_COPY_DIM,
    SR2_SAMPLED_K,
    SR2_SAMPLED_SWITCH_TAU,
    AtgBornCopyPointerHead,
    AtgSampledFlatHomodyneReadout,
)
from qdlblocks.layers.atg_pass3_modules import AtgMultiOffsetBornCopyHead
from qdlblocks.layers.atg_pass4_sparse import SR4_SPARSE_NUM_ROWS_4M, AtgZeroStateSignTrickSparseTable
from qdlblocks.layers.atg_pass6_walsh_cplm import SR6_WALSH_DIM, AtgWalsh4HCplmCopyHead
from qdlblocks.layers.atg_real_compact_wy import AtgRealCompactWYModule
from qdlblocks.layers.atg_speedrun_blocks import (
    ATG_MUDD_HIDDEN_DIM,
    AtgMuddSkip,
    profile_atg_one_step_cuda,
)
from qdlblocks.layers.option25_purified_highway import (
    OPTION25_PURE_BETA_GATE_RAW_INIT,
    OPTION25_PURE_GAMMA_GATE_RAW_INIT,
    OPTION25_PURE_LAMBDA_RAW_INIT,
)
from qdlblocks.layers.option26_highway import (
    OPTION26_EPS_NORM,
    OPTION26_FD_ALPHA_INIT,
    OPTION26_FD_EPS,
    OPTION26_PROJ_INIT_STD,
    complex_l2_normalize_ri_fp32,
)
from qdlblocks.layers.option26_homodyne_plus import (
    OP26_HPLUS_SLICE_TOKENS,
    _FastS2FlatCEFn,
    _S2FlatCEMeta,
    _s2_flat_slice_eval_compiled,
    _s2_flat_slice_eval_eager,
)
from qdlblocks.layers.wave110_cuda_primitives import (
    W110_CUDA_BETA_FLOOR_FRAC,
    W110_CUDA_BETA_MAX,
    W110_CUDA_BETA_SLOPE,
    W110_CUDA_NORM_EPS,
    apply_half_key_shift_torch,
    apply_su2_cayley_mirror_skip_torch,
    compact_wy_householder_torch,
    complex_head_unit_norm_torch,
    complex_rms_norm_torch,
    compute_capped_beta_eff_torch,
    int8_phase_ste_torch,
    packed_complex_linear_torch,
    positive_povm_weights_torch,
    psi0_highway_torch,
    quad_kerr_torch,
    rational_sigmoid_01_torch,
    resolve_w110_compact_wy_layers,
    resolve_w110_window_schedule,
)
from qdlblocks.models.wave110_cuda_quantum_gpt import (
    W110_CUDA_BOS_TOKEN_ID,
    W110_CUDA_COINC_ROOT_MAX,
    W110_CUDA_GAMMA_RAW_INIT,
    W110_CUDA_LO_DETUNE_MAX,
    W110_CUDA_PSI0_THETA_INIT,
    W110_CUDA_SKIP_RAW_INIT,
    W110_CUDA_SU2_SKIP_P_INIT,
    W110_CUDA_SU2_SKIP_T_INIT,
    W110_CUDA_VAC_RAW_INIT,
    W110_CUDA_VAC_SCALE,
    W110_CUDA_VACUUM_DIM,
    W110_CUDA_VALID_VOCAB,
    W110_CUDA_VE_PHASES,
    W110_CUDA_VOCAB_PAD,
    W110_CUDA_XSA_RAW_INIT,
    Wave110CudaA2S2Readout,
    Wave110CudaReadoutConfig,
    _CompactWYModule,
    _ComplexParamLinear,
    _FatReadIn,
    _Psi0Highway,
    _ReadInContainer,
    _VEBank,
)
from qdlblocks.models.wave112_cuda_quantum_gpt import (
    WAVE112_CUDA_WY_ALPHA_MAX,
    WAVE112_CUDA_WY_DAMPED_THETA_INIT,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
ATG_VALID_ARMS: tuple[str, ...] = ("b2", "b1_poly", "b1_pure", "o26_readout", "c1_fd_bypass", "c2_gdn2", "d1_hadamard_keys", "d2_qv_gate", "e1_real_wy64", "e2_no_z_rmsnorm", "f1_bilinear_vres", "f2_e1_e2_stacked", "sr0_c2_nowy", "sr1_mudd_anvil2", "sr1a_anvil2", "sr1b_mudd_norm", "sr2a_cplm_copy", "sr2b_sampled_flat", "sr3a_cplm_flat", "sr3b_cplm2h_flat", "sr4a_cplm4h_flat", "sr4b_sparse_signtrick", "sr5a_cplm4h_sparse", "sr5b_8l768_h3_sparse", "sr6a_parity_8l768", "sr6b_w134_full_parity")
ATG_SPARSE_ARMS: tuple[str, ...] = ("sr4b_sparse_signtrick", "sr5a_cplm4h_sparse", "sr5b_8l768_h3_sparse", "sr6a_parity_8l768", "sr6b_w134_full_parity")
ATG_RAW_SGD_SPARSE_ARMS: tuple[str, ...] = ("sr6a_parity_8l768", "sr6b_w134_full_parity")
ATG_SAMPLED_FLAT_ARMS: tuple[str, ...] = ("sr2b_sampled_flat", "sr3a_cplm_flat", "sr3b_cplm2h_flat", "sr4a_cplm4h_flat", "sr4b_sparse_signtrick", "sr5a_cplm4h_sparse", "sr5b_8l768_h3_sparse", "sr6a_parity_8l768", "sr6b_w134_full_parity")
ATG_MULTI_COPY_HEADS: dict[str, int] = {"sr3a_cplm_flat": 1, "sr3b_cplm2h_flat": 2, "sr4b_sparse_signtrick": 2, "sr4a_cplm4h_flat": 4, "sr5a_cplm4h_sparse": 4, "sr5b_8l768_h3_sparse": 4, "sr6a_parity_8l768": 4}
ATG_D1_HADAMARD_ALPHA_INIT: float = 0.0
ATG_D2_QV_GATE_BIAS_INIT: float = 2.0
ATG_F1_BILINEAR_V_GAMMA_INIT: float = 0.0
ATG_NOZ_RMS_EPS: float = 1.0e-12
ATG_DEFAULT_D_C: int = 1024
ATG_DEFAULT_D_ATTN: int = 1024
ATG_DEFAULT_N_HEADS: int = 8
ATG_DEFAULT_NUM_LAYERS: int = 8
ATG_DEFAULT_MLP_D_HID: int = 3072
ATG_DEFAULT_NUM_VE_BANKS: int = 4
ATG_DEFAULT_WINDOW_SIZE: int = 512
ATG_DEFAULT_ROPE_BASE: float = 4096.0
ATG_DEFAULT_MAX_SEQ_LEN: int = 2048
ATG_B2_VAC_SCALE: float = W110_CUDA_VAC_SCALE
ATG_B1_POLY_VAC_SCALE: float = W110_CUDA_VAC_SCALE / 40.0
ATG_B1_PURE_VAC_SCALE: float = 0.075
ATG_RTX3090_PEAK_BF16_TF: float = 71.0


def _fd_split_eager(x: Tensor, alpha: Tensor, bias: Tensor) -> tuple[Tensor, Tensor]:
    """Fused `exp`-free channel-wise Fermi-Dirac energy splitter (`rational_sigmoid_01` + `sqrt`, BF16 outputs)."""
    xf = x.float()
    hf = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
    u_fd = alpha.float().view(1, 1, -1) * (hf * hf - 1.0) + bias.float().view(1, 1, -1)
    g_fd = rational_sigmoid_01_torch(u_fd)
    c_act = torch.sqrt(g_fd + OPTION26_FD_EPS)
    c_byp = torch.sqrt((1.0 - g_fd) + OPTION26_FD_EPS)
    ha = hf * c_act
    h_act = ha * torch.rsqrt((ha * ha).mean(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
    return h_act.to(x.dtype), c_byp.to(x.dtype)


def _fd_merge_eager(x: Tensor, c_byp: Tensor, y: Tensor, resid_scale: float) -> Tensor:
    """Fused norm-preserving Fermi-Dirac bypass merge with exact `1.0×` Step-0 residual scale parity."""
    xf = x.float()
    nx = torch.sqrt((xf * xf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
    m = c_byp.float() * xf + (0.70710678 * float(resid_scale)) * y.float()
    return (m * (nx * torch.rsqrt((m * m).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS))).to(x.dtype)


_fd_split_compiled = torch.compile(_fd_split_eager, dynamic=False)
_fd_merge_compiled = torch.compile(_fd_merge_eager, dynamic=False)


def _real_head_unit_norm_torch(z: Tensor, eps: float = W110_CUDA_NORM_EPS) -> Tensor:
    zf = z.float()
    return (zf * torch.rsqrt((zf * zf).sum(dim=-1, keepdim=True) + float(eps))).to(z.dtype)


def _apply_real_half_key_shift_torch(k: Tensor, doc_ids: Tensor) -> Tensor:
    """Document-isolated 1-token shift on upper half of real head channels (`(B, H, T, d_r)`)."""
    split = k.size(-1) // 2
    if split == 0 or k.size(2) <= 1:
        return k
    same_doc = doc_ids[:, None, 1:, None] == doc_ids[:, None, :-1, None]
    k_hi = torch.cat((k[:, :, :1, split:], torch.where(same_doc, k[:, :, :-1, split:], k[:, :, 1:, split:])), dim=2)
    return torch.cat((k[:, :, :, :split], k_hi), dim=-1)


def _init_real_ortho_np(m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample semi-orthogonal real `(m, n)` matrix via SVD polar factor (`0` JAX required)."""
    a = rng.standard_normal((m, n)).astype(np.float32)
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    return (u @ vt).astype(np.float32)


def _init_complex_ortho_np(m: int, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample semi-unitary complex `(m, n)` pair via SVD polar factor."""
    z = (rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))).astype(np.complex64)
    u, _, vh = np.linalg.svd(z, full_matrices=False)
    q = u @ vh
    return q.real.astype(np.float32), q.imag.astype(np.float32)


@dataclass(frozen=True)
class AtgRealHilbertConfig:
    """Configuration for `AtgRealHilbertGPT` (`Arm B2`, `B1-poly`, `B1-pure`)."""

    arm: str = "b2"
    d_c: int = ATG_DEFAULT_D_C
    d_attn: int = ATG_DEFAULT_D_ATTN
    n_heads: int = ATG_DEFAULT_N_HEADS
    num_layers: int = ATG_DEFAULT_NUM_LAYERS
    mlp_d_hid: int = ATG_DEFAULT_MLP_D_HID
    num_ve_banks: int = ATG_DEFAULT_NUM_VE_BANKS
    ve_num_phases: int = W110_CUDA_VE_PHASES
    max_seq_len: int = ATG_DEFAULT_MAX_SEQ_LEN
    window_size: int = ATG_DEFAULT_WINDOW_SIZE
    window_pattern: str = "3:1"
    rope_base: float = ATG_DEFAULT_ROPE_BASE
    gamma_raw_init: float = W110_CUDA_GAMMA_RAW_INIT
    resid_scale: float = 1.0 / math.sqrt(float(2 * ATG_DEFAULT_NUM_LAYERS))
    bos_token_id: int = W110_CUDA_BOS_TOKEN_ID
    bfloat16_weights: bool = True
    use_triton_attn: bool = True
    grad_checkpoint_blocks: bool = False
    vac_scale_override: float = 0.0
    sparse_num_rows: int = SR4_SPARSE_NUM_ROWS_4M
    sampled_switch_tau: float = SR2_SAMPLED_SWITCH_TAU
    mtp_weight: float = 0.0
    mtp_skip_tau: float = 0.35
    readout_cfg: Wave110CudaReadoutConfig = field(
        default_factory=lambda: Wave110CudaReadoutConfig(
            readout_mode="a2_s2", d_model_ri=2 * ATG_DEFAULT_D_C, vocab_size=W110_CUDA_VALID_VOCAB, vocab_pad=W110_CUDA_VOCAB_PAD, tail_dim=ATG_DEFAULT_D_C
        )
    )

    def __post_init__(self) -> None:
        if str(self.arm) not in ATG_VALID_ARMS:
            raise ValueError(f"Unsupported arm={self.arm!r}; expected {ATG_VALID_ARMS}")
        if int(self.d_attn) % int(self.n_heads) != 0:
            raise ValueError(f"d_attn={self.d_attn} must be divisible by n_heads={self.n_heads}")
        if (int(self.d_attn) // int(self.n_heads)) % 2 != 0:
            raise ValueError("d_real_h = d_attn // n_heads must be even for pairwise RoPE / complex heads")

    def resolved_vac_scale(self) -> float:
        if float(self.vac_scale_override) > 0.0:
            return float(self.vac_scale_override)
        if self.arm == "b2":
            return ATG_B2_VAC_SCALE
        if self.arm == "b1_pure":
            return ATG_B1_PURE_VAC_SCALE
        return ATG_B1_POLY_VAC_SCALE


class _RealQKV3DLinear(nn.Module):
    """Iso-param 3D `(S, d_attn, d_real)` real QKV(G) projection guaranteeing `d_attn × d_attn` short-side Gram."""

    def __init__(self, d_real: int, d_attn: int, dtype: torch.dtype, num_slices: int = 3) -> None:
        super().__init__()
        self.d_real = int(d_real)
        self.d_attn = int(d_attn)
        self.num_slices = int(num_slices)
        self.weight = nn.Parameter(torch.empty((self.num_slices, self.d_attn, self.d_real), dtype=dtype))

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight.reshape(self.num_slices * self.d_attn, self.d_real).to(x.dtype))


class _RealA1QuadKerrMLP(nn.Module):
    """Wave 123 `A1` Real `O(2 d_c)` Stiefel `QuadKerr` MLP (`stiefel_up (d_hid, 2*d_c)`, `w_down (2*d_c, d_hid)`)."""

    def __init__(self, d_real: int, d_hid: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.d_real = int(d_real)
        self.d_hid = int(d_hid)
        self.frame_scale = math.sqrt(float(self.d_hid) / float(self.d_real))
        self.stiefel_up = nn.Parameter(torch.empty((self.d_hid, self.d_real), dtype=dtype))
        self.w_down = nn.Parameter(torch.zeros((self.d_real, self.d_hid), dtype=dtype))
        self.kerr_thresh = nn.Parameter(torch.zeros((self.d_hid,), dtype=torch.float32))

    def forward(self, h: Tensor) -> Tensor:
        dt = h.dtype
        z = F.linear(h, self.stiefel_up.to(dt)) * float(self.frame_scale)
        y = quad_kerr_torch(z, self.kerr_thresh, dt)
        return F.linear(y, self.w_down.to(dt))


class AtgRealHilbertBlock(nn.Module):
    """Single ATG Real-Projection Block (`B2`, `B1-poly`, `B1-pure`, `O26-Readout`, `C1` FD bypass, `C2` GDN-2)."""

    def __init__(self, cfg: AtgRealHilbertConfig, has_wy: bool, has_ve: bool, is_gdn2: bool = False) -> None:
        super().__init__()
        dt = torch.bfloat16 if bool(cfg.bfloat16_weights) else torch.float32
        d_c, d_attn, n_h = int(cfg.d_c), int(cfg.d_attn), int(cfg.n_heads)
        d_real = 2 * d_c
        gate_ch = min(16, d_real)
        self.arm = str(cfg.arm)
        self.use_fd_bypass = self.arm == "c1_fd_bypass"
        self.use_hadamard_keys = self.arm == "d1_hadamard_keys"
        self.use_qv_gate = self.arm == "d2_qv_gate"
        self.use_no_z_rmsnorm = self.arm in ("e2_no_z_rmsnorm", "f2_e1_e2_stacked")
        self.use_bilinear_vres = self.arm == "f1_bilinear_vres"
        self.is_gdn2 = bool(is_gdn2)
        self.d_c, self.d_real, self.d_attn, self.n_heads = d_c, d_real, d_attn, n_h
        self.d_real_h = d_attn // n_h
        self.d_c_h = self.d_real_h // 2
        self.gate_ch = gate_ch
        self.use_triton_attn = bool(cfg.use_triton_attn)
        self.vac_scale = float(cfg.resolved_vac_scale())

        self.block_lambdas = nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float32))
        self.qkv_proj = _RealQKV3DLinear(d_real, d_attn, dt, num_slices=4 if self.use_qv_gate else 3)
        self.out_proj = nn.Linear(d_attn, d_real, bias=False, dtype=dt)
        self.attn_gate = nn.Linear(gate_ch, n_h, bias=False, dtype=dt)
        self.vac_raw = nn.Parameter(torch.full((n_h,), W110_CUDA_VAC_RAW_INIT, dtype=torch.float32))
        self.xsa_raw = nn.Parameter(torch.full((n_h,), W110_CUDA_XSA_RAW_INIT, dtype=torch.float32))
        self.attn_gamma_raw = nn.Parameter(torch.full((n_h,), float(cfg.gamma_raw_init), dtype=torch.float32))
        if self.use_hadamard_keys:
            self.hadamard_alpha: nn.Parameter | None = nn.Parameter(torch.full((n_h,), ATG_D1_HADAMARD_ALPHA_INIT, dtype=torch.float32))
        else:
            self.register_parameter("hadamard_alpha", None)
        if self.use_qv_gate:
            self.qv_gate_bias: nn.Parameter | None = nn.Parameter(torch.full((d_attn,), ATG_D2_QV_GATE_BIAS_INIT, dtype=torch.float32))
        else:
            self.register_parameter("qv_gate_bias", None)
        if self.use_no_z_rmsnorm:
            self.vac_vec: nn.Parameter | None = nn.Parameter(torch.empty((1, n_h, 1, self.d_real_h), dtype=torch.float32))
        else:
            self.register_parameter("vac_vec", None)
        if has_ve:
            self.sa_lambdas: nn.Parameter | None = nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float32))
            self.ve_gate: nn.Linear | None = nn.Linear(gate_ch, n_h, bias=False, dtype=dt)
        else:
            self.register_parameter("sa_lambdas", None)
            self.ve_gate = None
        if self.use_bilinear_vres and has_ve:
            self.bilinear_v_gamma: nn.Parameter | None = nn.Parameter(torch.full((n_h,), ATG_F1_BILINEAR_V_GAMMA_INIT, dtype=torch.float32))
        else:
            self.register_parameter("bilinear_v_gamma", None)
        if self.use_fd_bypass:
            self.fd_attn_alpha: nn.Parameter | None = nn.Parameter(torch.full((d_real,), OPTION26_FD_ALPHA_INIT, dtype=torch.float32))
            self.fd_attn_b: nn.Parameter | None = nn.Parameter(torch.zeros((d_real,), dtype=torch.float32))
            self.fd_mlp_alpha: nn.Parameter | None = nn.Parameter(torch.full((d_real,), OPTION26_FD_ALPHA_INIT, dtype=torch.float32))
            self.fd_mlp_b: nn.Parameter | None = nn.Parameter(torch.zeros((d_real,), dtype=torch.float32))
        else:
            self.register_parameter("fd_attn_alpha", None)
            self.register_parameter("fd_attn_b", None)
            self.register_parameter("fd_mlp_alpha", None)
            self.register_parameter("fd_mlp_b", None)
        if self.is_gdn2:
            self.gdn_lambda_gate: nn.Linear | None = nn.Linear(d_real, n_h, bias=True, dtype=dt)
            self.gdn_bw_proj: nn.Linear | None = nn.Linear(d_real, d_attn, bias=True, dtype=dt)
        else:
            self.gdn_lambda_gate = None
            self.gdn_bw_proj = None
        self.compact_wy: nn.Module | None = (
            (AtgRealCompactWYModule(d_real, dt) if self.arm in ("e1_real_wy64", "f1_bilinear_vres", "f2_e1_e2_stacked") else _CompactWYModule(d_c, dt)) if has_wy else None
        )
        self.mlp = _RealA1QuadKerrMLP(d_real, int(cfg.mlp_d_hid), dt)

    def _gate_scale(self, w: Tensor) -> float:
        return 1.0 / math.sqrt(float(max(1, int(w.size(1)))))

    def _apply_compact_wy_damped(self, x: Tensor, doc_ids: Tensor) -> Tensor:
        wy = self.compact_wy
        if wy is None:
            return x
        if isinstance(wy, AtgRealCompactWYModule):
            return wy(x, doc_ids)
        bsz, seq_t, two_dc = x.shape
        d_c, dt = two_dc // 2, x.dtype
        x_wy_in = complex_rms_norm_torch(x)
        k_ri = wy.proj_k(x_wy_in)
        v_r_wy, v_i_wy = complex_head_unit_norm_torch(
            k_ri[..., :d_c].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2),
            k_ri[..., d_c:].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2),
        )
        g_raw = wy.alpha_gate_proj(x_wy_in.to(wy.alpha_gate_proj.weight.dtype)).float() * (1.0 / math.sqrt(float(two_dc)))
        th = wy.theta_wy.float()
        th_eff = WAVE112_CUDA_WY_ALPHA_MAX * (th * torch.rsqrt(1.0 + th * th))
        alpha = (th_eff.view(1, 1, -1) * ((g_raw * g_raw) / (1.0 + g_raw * g_raw))).transpose(1, 2)
        den_wy = 1.0 + alpha * alpha
        tau_re, tau_im = ((-2.0 * alpha * alpha) / den_wy).to(dt), ((-2.0 * alpha) / den_wy).to(dt)
        y_re_wy, y_im_wy = compact_wy_householder_torch(
            (x[..., :d_c].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2), x[..., d_c:].reshape(bsz, seq_t, wy.h_wy, wy.d_wy_h).transpose(1, 2)),
            (v_r_wy, v_i_wy),
            (tau_re, tau_im),
            doc_ids,
        )
        return torch.cat((y_re_wy.transpose(1, 2).reshape(bsz, seq_t, d_c), y_im_wy.transpose(1, 2).reshape(bsz, seq_t, d_c)), dim=-1)

    def _run_attn_kernel(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        aux: tuple[Tensor, Tensor, Tensor, int],
    ) -> Tensor:
        cos_4d, sin_4d, doc_ids, window_size = aux
        bsz, seq_t, n_h, d_rh = q.shape
        d_ch, dt = self.d_c_h, q.dtype

        vr = self.vac_raw.float()
        vac_eps = ATG_REAL_BORN_EPS if self.arm != "b2" else W110_TRITON_BORN_EPS
        vac_floor = vac_eps + self.vac_scale * (vr * vr / (1.0 + vr * vr))
        gamma_h = self.attn_gamma_raw.float() * self.attn_gamma_raw.float()

        q_h = q.transpose(1, 2)
        k_h = k.transpose(1, 2)
        v_h = v.transpose(1, 2)
        q_re, q_im = complex_head_unit_norm_torch(q_h[..., :d_ch], q_h[..., d_ch:])
        k_re, k_im = complex_head_unit_norm_torch(k_h[..., :d_ch], k_h[..., d_ch:])
        if self.use_hadamard_keys and self.hadamard_alpha is not None and seq_t > 1:
            k_cat = torch.cat((k_re, k_im), dim=-1).float()
            same_d = doc_ids[:, None, 1:, None] == doc_ids[:, None, :-1, None]
            k_prev = torch.cat((k_cat.new_zeros((bsz, n_h, 1, d_rh)), torch.where(same_d, k_cat[:, :, :-1], k_cat.new_zeros(()))), dim=2)
            a_h = self.hadamard_alpha.float().view(1, n_h, 1, 1) * math.sqrt(float(d_rh))
            k_mix = k_cat + a_h * (k_cat * k_prev)
            k_mix = (k_mix * torch.rsqrt((k_mix * k_mix).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt)
            k_re, k_im = k_mix[..., :d_ch], k_mix[..., d_ch:]
        q_re, q_im = q_re * cos_4d - q_im * sin_4d, q_re * sin_4d + q_im * cos_4d
        k_re, k_im = k_re * cos_4d - k_im * sin_4d, k_re * sin_4d + k_im * cos_4d

        if self.arm == "b2":
            if window_size == 0 and seq_t > 1:
                k_re, k_im = apply_half_key_shift_torch(k_re, k_im, doc_ids)
            v_re, v_im = v_h[..., :d_ch].contiguous(), v_h[..., d_ch:].contiguous()
            o_re, o_im = triton_quartic_born_attn(
                (q_re, q_im),
                (k_re, k_im),
                (v_re, v_im),
                (doc_ids, vac_floor, gamma_h),
                TritonQuarticBornConfig(window_size=int(window_size), eps=vac_eps, use_triton=self.use_triton_attn),
            )
            vn_re, vn_im = complex_head_unit_norm_torch(v_re, v_im)
            ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
            ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
            xsa_r = self.xsa_raw.float()
            xsa_a = (xsa_r * torch.rsqrt(1.0 + xsa_r * xsa_r)).view(1, n_h, 1, 1)
            o_re = (o_re.float() - xsa_a * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(dt)
            o_im = (o_im.float() - xsa_a * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(dt)
            return torch.cat((o_re, o_im), dim=-1)

        q_r = torch.cat((q_re, q_im), dim=-1).contiguous()
        k_r = torch.cat((k_re, k_im), dim=-1).contiguous()
        if window_size == 0 and seq_t > 1:
            k_r = _apply_real_half_key_shift_torch(k_r, doc_ids)
        v_r = v_h.contiguous()
        sm = "pure_r2" if self.arm == "b1_pure" else "poly_aa"
        if self.use_no_z_rmsnorm and self.vac_vec is not None:
            o_r = triton_real_born_attn_unnorm(
                q_r,
                k_r,
                v_r,
                (doc_ids, vac_floor, gamma_h, self.vac_vec),
                TritonRealBornConfig(score_mode=sm, window_size=int(window_size), eps=ATG_NOZ_RMS_EPS, use_triton=self.use_triton_attn),
            )
        else:
            o_r = triton_real_born_attn(
                q_r,
                k_r,
                v_r,
                (doc_ids, vac_floor, gamma_h),
                TritonRealBornConfig(score_mode=sm, window_size=int(window_size), eps=vac_eps, use_triton=self.use_triton_attn),
            )
        vn_r = _real_head_unit_norm_torch(v_r)
        ov = (o_r.float() * vn_r.float()).sum(dim=-1, keepdim=True)
        xsa_r = self.xsa_raw.float()
        xsa_a = (xsa_r * torch.rsqrt(1.0 + xsa_r * xsa_r)).view(1, n_h, 1, 1)
        return (o_r.float() - xsa_a * (ov * vn_r.float())).to(dt)

    def _run_gdn2_kernel(self, h: Tensor, q: Tensor, k: Tensor, v: Tensor, doc_ids: Tensor) -> Tensor:
        """Run Option A chunk-64 WY `GDN-2` (`op26_gdn2_chunk64`) on local `3:1` layers (`C2`)."""
        assert self.gdn_lambda_gate is not None and self.gdn_bw_proj is not None
        bsz, seq_t, n_h, _ = q.shape
        d_ch, dt = self.d_c_h, q.dtype
        q_h, k_h, v_h = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q_n = complex_l2_normalize_ri_fp32(torch.stack((q_h[..., :d_ch], q_h[..., d_ch:]), dim=0)).to(dt)
        k_n = complex_l2_normalize_ri_fp32(torch.stack((k_h[..., :d_ch], k_h[..., d_ch:]), dim=0)).to(dt)
        v_ri = torch.stack((v_h[..., :d_ch], v_h[..., d_ch:]), dim=0)

        lam_u = self.gdn_lambda_gate(h.to(self.gdn_lambda_gate.weight.dtype)).float().transpose(1, 2)
        lam_t = 1.0 - rational_sigmoid_01_torch(lam_u)
        if seq_t > 1:
            same_prev = torch.cat((doc_ids.new_ones((bsz, 1), dtype=torch.bool), doc_ids[:, 1:] == doc_ids[:, :-1]), dim=1)
            lam_t = torch.where(same_prev.unsqueeze(1), lam_t, lam_t.new_zeros(()))

        b_u, w_u = self.gdn_bw_proj(h.to(self.gdn_bw_proj.weight.dtype)).float().chunk(2, dim=-1)
        b_t_h = rational_sigmoid_01_torch(b_u).view(bsz, seq_t, n_h, d_ch).permute(0, 2, 1, 3).unsqueeze(0)
        w_t_h = rational_sigmoid_01_torch(w_u).view(bsz, seq_t, n_h, d_ch).permute(0, 2, 1, 3).unsqueeze(0)
        e_ri = (k_n.float() * b_t_h).to(dt)
        z_ri = (v_ri.float() * w_t_h).to(dt)

        o_ri = op26_gdn2_chunk64(
            q_n, k_n, e_ri, z_ri, lam_t, cfg=Op26GDN2Config(chunk_size=OP26_GDN_CHUNK_SIZE, use_triton=self.use_triton_attn)
        )
        o_f = o_ri.float()
        inv_rms = torch.rsqrt((o_f[0] * o_f[0] + o_f[1] * o_f[1]).mean(dim=-1, keepdim=True) * 0.5 + OPTION26_EPS_NORM)
        return torch.cat(((o_f[0] * inv_rms).to(dt), (o_f[1] * inv_rms).to(dt)), dim=-1)

    def _fd_split_norm_input(self, x: Tensor, alpha: Tensor, bias: Tensor) -> tuple[Tensor, Tensor]:
        """`exp`-free channel-wise Fermi-Dirac energy splitter (`rational_sigmoid_01` + `sqrt`, Gate G4 PASS)."""
        can_c = bool(x.is_cuda and x.dtype != torch.float64 and (not torch.compiler.is_compiling()) and torch._C._len_torch_dispatch_stack() == 0)
        return _fd_split_compiled(x, alpha, bias) if can_c else _fd_split_eager(x, alpha, bias)

    def _fd_merge_norm_preserve(self, x: Tensor, c_byp: Tensor, y: Tensor, resid_scale: float) -> Tensor:
        """Norm-preserving Fermi-Dirac bypass merge with exact `1.0×` Step-0 residual scale parity."""
        can_c = bool(x.is_cuda and x.dtype != torch.float64 and (not torch.compiler.is_compiling()) and torch._C._len_torch_dispatch_stack() == 0)
        return _fd_merge_compiled(x, c_byp, y, resid_scale) if can_c else _fd_merge_eager(x, c_byp, y, resid_scale)

    def forward_attn_stage(
        self,
        x_ri: Tensor,
        x0_ri: Tensor,
        attn_aux: tuple[Tensor, Tensor, Tensor, Tensor | None],
        meta: tuple[int, float],
    ) -> Tensor:
        """Run `block_lambdas` + QKV + VE + (Born Attn or GDN-2) + O-proj residual (with optional FD bypass)."""
        cos_4d, sin_4d, doc_ids, ve_r = attn_aux
        window_size, resid_scale = meta
        bsz, seq_t, _ = x_ri.shape
        n_h, d_rh, dt = self.n_heads, self.d_real_h, x_ri.dtype

        bl = self.block_lambdas.to(dt)
        x = bl[0] * x_ri + bl[1] * x0_ri
        c_byp: Tensor | None = None
        if self.use_fd_bypass and self.fd_attn_alpha is not None and self.fd_attn_b is not None:
            h, c_byp = self._fd_split_norm_input(x, self.fd_attn_alpha, self.fd_attn_b)
        else:
            h = complex_rms_norm_torch(x)
        qkv = self.qkv_proj(h).reshape(bsz, seq_t, 4 if self.use_qv_gate else 3, n_h, d_rh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        if ve_r is not None and self.ve_gate is not None and self.sa_lambdas is not None:
            vg_w = (self.ve_gate.weight.float() * self._gate_scale(self.ve_gate.weight)).to(self.ve_gate.weight.dtype)
            vg_raw = torch.matmul(h[..., : self.gate_ch].to(vg_w.dtype), vg_w.transpose(-1, -2))
            vg = (2.0 * rational_sigmoid_01_torch(vg_raw)).unsqueeze(-1).to(dt)
            s0, s1 = self.sa_lambdas[0].to(dt), self.sa_lambdas[1].to(dt)
            v_ve = ve_r.reshape(bsz, seq_t, n_h, d_rh) * vg
            v_lin = s0 * v + s1 * v_ve
            v = v_lin + self.bilinear_v_gamma.to(dt).view(1, 1, n_h, 1) * (v * v_ve) if (self.use_bilinear_vres and self.bilinear_v_gamma is not None) else v_lin

        o_h = self._run_gdn2_kernel(h, q, k, v, doc_ids) if self.is_gdn2 else self._run_attn_kernel(q, k, v, (cos_4d, sin_4d, doc_ids, window_size))
        ag_w = (self.attn_gate.weight.float() * self._gate_scale(self.attn_gate.weight)).to(self.attn_gate.weight.dtype)
        ag_raw = torch.matmul(h[..., : self.gate_ch].to(ag_w.dtype), ag_w.transpose(-1, -2))
        ag = (2.0 * rational_sigmoid_01_torch(ag_raw)).unsqueeze(-1).to(dt)
        o_flat = (o_h.transpose(1, 2) * ag).reshape(bsz, seq_t, self.d_attn)
        if self.use_qv_gate and self.qv_gate_bias is not None:
            g_raw = qkv[:, :, 3].reshape(bsz, seq_t, self.d_attn).float() + self.qv_gate_bias.float().view(1, 1, -1)
            o_flat = o_flat * rational_sigmoid_01_torch(g_raw).to(dt)
        y_attn = self.out_proj(o_flat.to(self.out_proj.weight.dtype))
        if c_byp is not None:
            return self._fd_merge_norm_preserve(x, c_byp, y_attn, resid_scale)
        return x + float(resid_scale) * y_attn

    def forward_mlp_stage(self, x: Tensor, resid_scale: float) -> Tensor:
        """Run `A1` Real `O(2 d_c)` Stiefel `QuadKerr` MLP residual (with optional FD bypass)."""
        if self.use_fd_bypass and self.fd_mlp_alpha is not None and self.fd_mlp_b is not None:
            h_mlp, c_byp = self._fd_split_norm_input(x, self.fd_mlp_alpha, self.fd_mlp_b)
            return self._fd_merge_norm_preserve(x, c_byp, self.mlp(h_mlp), resid_scale)
        h_mlp = complex_rms_norm_torch(x)
        return x + float(resid_scale) * self.mlp(h_mlp)

    def forward(
        self,
        x_ri: Tensor,
        x0_ri: Tensor,
        attn_aux: tuple[Tensor, Tensor, Tensor, Tensor | None],
        meta: tuple[int, float],
    ) -> Tensor:
        _, _, doc_ids, _ = attn_aux
        _, resid_scale = meta
        x = self.forward_attn_stage(x_ri, x0_ri, attn_aux, meta)
        x = self._apply_compact_wy_damped(x, doc_ids)
        return self.forward_mlp_stage(x, resid_scale)


class AtgTiedHomodynePlusReadout(nn.Module):
    """Flat tied `2b_r1_homodyne_plus` (`u^8` + `vac_proj`/`lo_proj`) readout tied to `_FatReadIn` via exact adjoint lift."""

    def __init__(self, rc: Wave110CudaReadoutConfig, dtype: torch.dtype) -> None:
        super().__init__()
        self.rc = rc
        self.d_ri = int(rc.d_model_ri)
        self.valid_vocab = int(rc.vocab_size)
        self.slice_tokens = min(int(rc.chunk_tokens), OP26_HPLUS_SLICE_TOKENS)
        self.b_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.lo_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.coinc_raw = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.vac_proj = nn.Linear(self.d_ri, W110_CUDA_VACUUM_DIM, bias=False, dtype=dtype)
        self.lo_proj = nn.Linear(self.d_ri, 1, bias=False, dtype=dtype)
        self.povm_theta = nn.Parameter(torch.zeros((self.valid_vocab,), dtype=torch.float32))

    def _compute_ctrl_and_scalars(self, z_flat: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        rc = self.rc
        beta_eff = compute_capped_beta_eff_torch(self.b_raw, self.d_ri, rc.beta_floor_ratio, rc.beta_slope, rc.beta_max)
        zp = z_flat.to(self.vac_proj.weight.dtype)
        vac_amp = self.vac_proj(zp).float()
        s_row = beta_eff * torch.rsqrt(1.0 + (vac_amp * vac_amp).sum(dim=-1))
        lo_raw = self.lo_proj(zp).float().squeeze(-1) + self.lo_bias.float()
        d_row = W110_CUDA_LO_DETUNE_MAX * (lo_raw * torch.rsqrt(1.0 + lo_raw * lo_raw))
        g_r = self.coinc_raw.float()
        gamma_c = float(rc.coinc_max) * ((g_r * g_r) / (1.0 + g_r * g_r))
        povm_w = positive_povm_weights_torch(self.povm_theta, torch.ones((self.valid_vocab,), device=z_flat.device, dtype=torch.float32))
        return s_row, d_row, gamma_c, povm_w

    def _build_tied_cs(self, fat_readin: _FatReadIn, work_dt: torch.dtype, use_ste: bool) -> Tensor:
        phi = fat_readin.phase_table.phase_fp32
        ph_tbl = int8_phase_ste_torch(phi) if use_ste else phi
        p_scale = 1.0 / math.sqrt(float(max(1, int(ph_tbl.size(-1)))))
        return torch.cat((torch.cos(ph_tbl) * p_scale, torch.sin(ph_tbl) * p_scale), dim=-1).to(work_dt)

    def _project_adjoint(self, z_flat: Tensor, fat_readin: _FatReadIn) -> Tensor:
        """Exact `q90` (`i * U^H z_flat`) quadrature adjoint so `<i * U^H z, cs_v> == <i * z, U cs_v>` (`0` self-copy spike at Step 0)."""
        lp = fat_readin.lift_proj
        return packed_complex_linear_torch(z_flat, lp.weight_im.transpose(0, 1), lp.weight_re.transpose(0, 1))

    @torch.no_grad()
    def prepare_tied_eval_weights(self, fat_readin: _FatReadIn, work_dt: torch.dtype) -> dict[str, Tensor]:
        w_cs = self._build_tied_cs(fat_readin, work_dt, use_ste=False)
        povm_w = positive_povm_weights_torch(self.povm_theta, torch.ones((self.valid_vocab,), device=self.povm_theta.device, dtype=torch.float32))
        return {"w_cs_t": w_cs[: self.valid_vocab].t().contiguous(), "povm_w": povm_w}

    def forward_loss(self, xc_norm: Tensor, targets: Tensor, fat_readin: _FatReadIn, eval_mode: bool = False) -> Tensor:
        z_flat = xc_norm.reshape(-1, self.d_ri)
        z_proj = self._project_adjoint(z_flat, fat_readin)
        use_ste = bool(self.rc.enable_int8_ste) and (not bool(eval_mode))
        w_cs = self._build_tied_cs(fat_readin, z_proj.dtype, use_ste=use_ste)
        s_row, d_row, gamma_c, povm_w = self._compute_ctrl_and_scalars(z_flat)
        meta = _S2FlatCEMeta(slice_tokens=self.slice_tokens, valid_vocab=self.valid_vocab, save_scores_bf16=True, bf16_grad_w_accum=True)
        sd_flat = torch.stack((s_row, d_row), dim=0)
        return _FastS2FlatCEFn.apply(z_proj, w_cs, sd_flat, gamma_c, povm_w, targets.reshape(-1), meta)

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(
        self,
        xc_norm: Tensor,
        targets: Tensor,
        fat_readin: _FatReadIn,
        precomputed_ro: dict[str, Tensor] | None = None,
    ) -> tuple[float, int, int]:
        z_flat = xc_norm.reshape(-1, self.d_ri)
        z_proj = self._project_adjoint(z_flat, fat_readin)
        s_row, d_row, gamma_c, povm_live = self._compute_ctrl_and_scalars(z_flat)
        if precomputed_ro is not None and "w_cs_t" in precomputed_ro:
            w_t = precomputed_ro["w_cs_t"].to(dtype=z_proj.dtype)
            povm_w = precomputed_ro["povm_w"]
        else:
            w_t = self._build_tied_cs(fat_readin, z_proj.dtype, use_ste=False)[: self.valid_vocab].t().contiguous()
            povm_w = povm_live
        t_flat = targets.reshape(-1)
        n_tok = int(z_proj.size(0))
        use_c = bool(z_proj.is_cuda and torch._C._len_torch_dispatch_stack() == 0)
        nll_acc = z_proj.new_zeros((), dtype=torch.float32)
        hits_acc = z_proj.new_zeros((), dtype=torch.int64)
        tok_acc = z_proj.new_zeros((), dtype=torch.int64)
        for s0 in range(0, n_tok, self.slice_tokens):
            s1 = min(n_tok, s0 + self.slice_tokens)
            fn = _s2_flat_slice_eval_compiled if (use_c and (s1 - s0) == self.slice_tokens) else _s2_flat_slice_eval_eager
            nll_s, h_s, c_s = fn(z_proj[s0:s1], w_t, t_flat[s0:s1], s_row[s0:s1], d_row[s0:s1], gamma_c, povm_w)
            nll_acc = nll_acc + nll_s
            hits_acc = hits_acc + h_s
            tok_acc = tok_acc + c_s
        return float(nll_acc.item()), int(hits_acc.item()), int(tok_acc.item())


class AtgRealHilbertGPT(nn.Module):
    """ATG Step 1 Real vs. Complex Hilbert Space LM (`B2`, `B1-poly`, `B1-pure`, `O26-Readout`)."""

    def __init__(self, cfg: AtgRealHilbertConfig) -> None:
        super().__init__()
        self.cfg = cfg
        dt = torch.bfloat16 if bool(cfg.bfloat16_weights) else torch.float32
        rc = cfg.readout_cfg
        d_c, d_attn, n_l, n_h = int(cfg.d_c), int(cfg.d_attn), int(cfg.num_layers), int(cfg.n_heads)
        n_ve = int(cfg.num_ve_banks)
        n_ph_ve = min(int(cfg.ve_num_phases), d_attn // 2)
        win_sched = resolve_w110_window_schedule(n_l, cfg.window_size, cfg.window_pattern)
        wy_set = set() if (cfg.arm == "c2_gdn2" or cfg.arm.startswith("sr")) else set(resolve_w110_compact_wy_layers(n_l))

        self.read_in = _ReadInContainer(int(rc.vocab_pad), d_c, dt)
        sp_mode = "raw_sgd" if cfg.arm in ATG_RAW_SGD_SPARSE_ARMS else "sign_sgd"
        self.sparse_table: AtgZeroStateSignTrickSparseTable | None = (
            AtgZeroStateSignTrickSparseTable(2 * d_c, num_rows=(4096 if int(rc.vocab_size) < 10_000 else int(cfg.sparse_num_rows)), dtype=dt, opt_mode=sp_mode)
            if cfg.arm in ATG_SPARSE_ARMS
            else None
        )
        self.ve_banks = nn.ModuleDict({str(i): _VEBank(int(rc.vocab_pad), n_ph_ve, d_attn // 2, dt) for i in range(n_ve)})
        self.psi0_highway = _Psi0Highway(n_l)
        self.skip_weights = nn.Parameter(torch.full((n_l // 2,), W110_CUDA_SKIP_RAW_INIT, dtype=torch.float32))
        self.su2_skip_t = nn.Parameter(torch.full((n_l // 2, n_h), W110_CUDA_SU2_SKIP_T_INIT, dtype=torch.float32))
        self.su2_skip_p = nn.Parameter(torch.full((n_l // 2, n_h), W110_CUDA_SU2_SKIP_P_INIT, dtype=torch.float32))
        self.mudd_skips: nn.ModuleDict | None = (
            nn.ModuleDict({str(i): AtgMuddSkip(2 * d_c, num_sources=i, dtype=dt, norm_preserve=(cfg.arm == "sr1b_mudd_norm")) for i in range(1, n_l)})
            if cfg.arm in ("sr1_mudd_anvil2", "sr1b_mudd_norm")
            else None
        )
        self.blocks = nn.ModuleDict(
            {str(i): AtgRealHilbertBlock(cfg, (i in wy_set), (i < n_ve or (n_l - 1 - i) < n_ve), is_gdn2=(cfg.arm == "c2_gdn2" and win_sched[i] > 0)) for i in range(n_l)}
        )
        if cfg.arm == "sr2a_cplm_copy":
            self.copy_head: nn.Module | None = AtgBornCopyPointerHead(2 * d_c, dtype=dt)
        elif cfg.arm == "sr6b_w134_full_parity":
            self.copy_head = AtgWalsh4HCplmCopyHead(2 * d_c, vocab_pad=int(rc.vocab_pad), dtype=dt)
        elif cfg.arm in ATG_MULTI_COPY_HEADS:
            self.copy_head = AtgMultiOffsetBornCopyHead(2 * d_c, n_copy_heads=ATG_MULTI_COPY_HEADS[cfg.arm], dtype=dt)
        else:
            self.copy_head = None
        self.mtp_unitary: _ComplexParamLinear | None = _ComplexParamLinear(d_c, d_c, dt) if (cfg.arm == "sr6b_w134_full_parity" and float(cfg.mtp_weight) > 0.0) else None
        self.mtp_active: bool = self.mtp_unitary is not None
        if cfg.arm == "o26_readout":
            self.readout: nn.Module = AtgTiedHomodynePlusReadout(rc, dt)
        elif cfg.arm in ATG_SAMPLED_FLAT_ARMS:
            self.readout = AtgSampledFlatHomodyneReadout(rc, dt)
        else:
            self.readout = Wave110CudaA2S2Readout(rc, dt)
        self._compiled_blocks: dict[str, Any] = {}
        self._compiled_mudd: dict[str, Any] = {}

    def enable_compiled_blocks(self, dynamic: bool = False) -> None:
        self._compiled_blocks = {k: torch.compile(blk, dynamic=dynamic) for k, blk in self.blocks.items()}
        if self.mudd_skips is not None:
            self._compiled_mudd = {k: torch.compile(ms, dynamic=dynamic) for k, ms in self.mudd_skips.items()}

    def disable_compiled_blocks(self) -> None:
        self._compiled_blocks = {}
        self._compiled_mudd = {}

    def _rope_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        d_ch = (int(self.cfg.d_attn) // int(self.cfg.n_heads)) // 2
        rot_dims = max(1, d_ch // 2)
        rot_freq = 1.0 / (float(self.cfg.rope_base) ** (torch.arange(rot_dims, device=device, dtype=torch.float32) / float(rot_dims)))
        inv_freq = torch.cat((rot_freq, torch.zeros((d_ch - rot_dims,), device=device, dtype=torch.float32)), dim=0)
        ang = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1) * inv_freq.unsqueeze(0)
        return torch.cos(ang).to(dtype).view(1, 1, seq_len, d_ch), torch.sin(ang).to(dtype).view(1, 1, seq_len, d_ch)

    def _readin_forward(self, idx: Tensor, doc_ids: Tensor, use_ste: bool) -> Tensor:
        fr: _FatReadIn = self.read_in.fat_readin
        dt = fr.lift_proj.weight_re.dtype
        n_ph = fr.phase_table.phase_fp32.size(-1)
        p_scale = 1.0 / math.sqrt(float(max(1, n_ph)))
        ph_tbl = int8_phase_ste_torch(fr.phase_table.phase_fp32) if use_ste else fr.phase_table.phase_fp32
        phi = ph_tbl[idx]
        cs = torch.cat((torch.cos(phi) * p_scale, torch.sin(phi) * p_scale), dim=-1).to(dt)
        x_ri = fr.lift_proj(cs)
        if idx.size(1) > 1:
            smear_ch = min(16, 2 * int(self.cfg.d_c))
            g_raw = fr.smear_gate(x_ri[:, 1:, :smear_ch].to(fr.smear_gate.weight.dtype))
            g_rat = fr.smear_lambda.float() * rational_sigmoid_01_torch(g_raw)
            g_rat = g_rat * (doc_ids[:, 1:] == doc_ids[:, :-1]).unsqueeze(-1).float()
            x_ri = torch.cat((x_ri[:, :1], x_ri[:, 1:] + g_rat.to(dt) * x_ri[:, :-1]), dim=1)
        return complex_rms_norm_torch(x_ri)

    def _ve_forward(self, bank: _VEBank, idx: Tensor, use_ste: bool) -> Tensor:
        dt = bank.lift_proj.weight_re.dtype
        n_ph = bank.phase_table.phase_fp32.size(-1)
        p_scale = 1.0 / math.sqrt(float(max(1, n_ph)))
        ph_tbl = int8_phase_ste_torch(bank.phase_table.phase_fp32) if use_ste else bank.phase_table.phase_fp32
        phi = ph_tbl[idx]
        return bank.lift_proj(torch.cat((torch.cos(phi) * p_scale, torch.sin(phi) * p_scale), dim=-1).to(dt))

    def forward_features(self, tokens: Tensor, eval_mode: bool = False) -> tuple[Tensor, Tensor]:
        cfg = self.cfg
        idx = tokens.unsqueeze(0) if tokens.ndim == 1 else tokens
        idx_l = idx.to(torch.long)
        doc_ids = torch.cumsum((idx_l == int(cfg.bos_token_id)).to(torch.int32), dim=1)
        use_ste = bool(cfg.readout_cfg.enable_int8_ste) and (not bool(eval_mode))
        x0 = self._readin_forward(idx_l, doc_ids, use_ste)
        if self.sparse_table is not None:
            x0 = x0 + self.sparse_table(idx_l, doc_ids, eval_mode=eval_mode)
            if self.sparse_table.opt_mode == "raw_sgd":
                x0 = complex_rms_norm_torch(x0)
        dt = x0.dtype
        ves = [self._ve_forward(self.ve_banks[str(i)], idx_l, use_ste) for i in range(len(self.ve_banks))]
        cos_4d, sin_4d = self._rope_cos_sin(idx_l.size(1), x0.device, dt)
        win_sched = resolve_w110_window_schedule(cfg.num_layers, cfg.window_size, cfg.window_pattern)

        x0_f = x0.float()
        x0_unit = x0_f * torch.rsqrt((x0_f * x0_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
        x, n_tot, n_half, enc_states = x0, int(cfg.num_layers), int(cfg.num_layers) // 2, []
        prior_states: list[Tensor] = [x0]
        can_compile = bool(self._compiled_blocks) and (torch._C._len_torch_dispatch_stack() == 0)

        for idx_l_i in range(n_tot):
            if idx_l_i >= n_half and enc_states:
                enc_x = enc_states.pop()
                dec_i = idx_l_i - n_half
                x = apply_su2_cayley_mirror_skip_torch(x, enc_x, self.su2_skip_t[dec_i], self.su2_skip_p[dec_i], cfg.n_heads)
            x = psi0_highway_torch(x, x0_unit, self.psi0_highway.theta_x0[idx_l_i])
            k_str = str(idx_l_i)
            if self.mudd_skips is not None and k_str in self.mudd_skips:
                mudd_fn = self._compiled_mudd[k_str] if (can_compile and k_str in self._compiled_mudd) else self.mudd_skips[k_str]
                x = mudd_fn(x, prior_states)
            ve_l = ves[idx_l_i] if idx_l_i < len(ves) else (ves[n_tot - 1 - idx_l_i] if (n_tot - 1 - idx_l_i) < len(ves) else None)
            blk_fn = self._compiled_blocks[k_str] if can_compile else self.blocks[k_str]
            meta = (win_sched[idx_l_i], float(cfg.resid_scale))
            if bool(cfg.grad_checkpoint_blocks) and self.training and (not eval_mode):
                x = torch.utils.checkpoint.checkpoint(
                    lambda f, a, b, c, d, e, g, m: f(a, b, (c, d, e, g), m),
                    blk_fn, x, x0, cos_4d, sin_4d, doc_ids, ve_l, meta, use_reentrant=False,
                )
            else:
                x = blk_fn(x, x0, (cos_4d, sin_4d, doc_ids, ve_l), meta)
            if idx_l_i < n_half:
                enc_states.append(x)
            if self.mudd_skips is not None:
                prior_states.append(x)
        return complex_rms_norm_torch(x), doc_ids

    def _forward_readout_loss(
        self,
        xc_norm: Tensor,
        tgt: Tensor,
        eval_mode: bool = False,
        precomputed_ro: dict[str, Tensor] | None = None,
    ) -> Tensor:
        if isinstance(self.readout, AtgTiedHomodynePlusReadout):
            return self.readout.forward_loss(xc_norm, tgt, self.read_in.fat_readin, eval_mode=eval_mode)
        if isinstance(self.readout, AtgSampledFlatHomodyneReadout):
            return self.readout.forward_loss(xc_norm, tgt, eval_mode=eval_mode)
        loss_ar, _, _ = self.readout.forward_loss(xc_norm, tgt, eval_mode=eval_mode, precomputed_ro=precomputed_ro)
        return loss_ar

    @torch.no_grad()
    def prepare_eval_readout(self) -> dict[str, Tensor]:
        """Hoist normalized readout weights once per eval pass (`A2+S2`, tied `2b+`, or flat `SR-2b`)."""
        if isinstance(self.readout, AtgTiedHomodynePlusReadout):
            work_dt = self.read_in.fat_readin.lift_proj.weight_re.dtype
            return self.readout.prepare_tied_eval_weights(self.read_in.fat_readin, work_dt)
        if isinstance(self.readout, AtgSampledFlatHomodyneReadout):
            return self.readout.prepare_eval_weights(self.readout.w_vocab.dtype)
        return self.readout.prepare_step_weights(self.readout.w_root.dtype, use_ste=False)

    @torch.no_grad()
    def eval_batch_ce_and_top1(
        self,
        xb: Tensor,
        yb: Tensor,
        precomputed_ro: dict[str, Tensor] | None = None,
    ) -> tuple[float, int, int]:
        """Evaluate one `(B, T)` batch for flat readouts or `SR-2a` copy-pointer head."""
        h_ri, doc_ids = self.forward_features(xb, eval_mode=True)
        hf = h_ri.float()
        xc_norm = (hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(h_ri.dtype)
        if self.copy_head is not None:
            d = self.copy_head.evaluate_batch_blended(self.readout, xc_norm, xb, yb, doc_ids, precomputed_ro)
            return float(d["nll_sum"]), int(d["hits"]), int(d["n_valid"])
        if isinstance(self.readout, AtgSampledFlatHomodyneReadout):
            return self.readout.evaluate_chunked_nll_and_top1(xc_norm, yb, precomputed_ro)
        if not isinstance(self.readout, AtgTiedHomodynePlusReadout):
            raise RuntimeError("eval_batch_ce_and_top1 is for flat/copy readouts; use eval_wave110_cuda for A2+S2.")
        return self.readout.evaluate_chunked_nll_and_top1(xc_norm, yb, self.read_in.fat_readin, precomputed_ro)

    def forward_loss(
        self,
        tokens: Tensor,
        targets: Tensor,
        eval_mode: bool = False,
        return_aux: bool = False,
        precomputed_ro: dict[str, Tensor] | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        idx_t = tokens.unsqueeze(0) if tokens.ndim == 1 else tokens
        tgt = targets.unsqueeze(0) if targets.ndim == 1 else targets
        h_ri, doc_ids = self.forward_features(idx_t, eval_mode=eval_mode)
        hf = h_ri.float()
        xc_norm = (hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(h_ri.dtype)
        if self.copy_head is not None:
            loss_ar = self.copy_head.forward_blended_loss(
                self.readout, xc_norm, idx_t.to(torch.long), tgt, doc_ids, eval_mode=eval_mode, precomputed_ro=precomputed_ro
            )
        else:
            loss_ar = self._forward_readout_loss(xc_norm, tgt, eval_mode=eval_mode, precomputed_ro=precomputed_ro)
        if (not eval_mode) and self.mtp_unitary is not None and self.mtp_active and float(self.cfg.mtp_weight) > 0.0 and idx_t.size(1) >= 2:
            z_m = self.mtp_unitary(xc_norm[:, :-1, :])
            y_t2 = torch.where(doc_ids[:, 1:] == doc_ids[:, :-1], tgt[:, 1:], tgt.new_full((), -1))
            loss_ar = loss_ar + float(self.cfg.mtp_weight) * self.readout.forward_loss(z_m, y_t2, eval_mode=False)
        return (loss_ar, xc_norm.detach()) if return_aux else loss_ar

    def count_params_breakdown(self) -> dict[str, int]:
        """Exact active dense vs sparse param breakdown matching Wave 123 TPU accounting (Guardrail #2)."""
        qkv_o, mlp, wy_g, lifts, ro_root, ro_fine, sparse_ph = 0, 0, 0, 0, 0, 0, 0
        for name, p in self.named_parameters():
            n = int(p.numel())
            if "phase_fp32" in name:
                sparse_ph += n
            elif ".qkv_proj." in name or ".out_proj." in name or ".gdn_bw_proj." in name or ".gdn_lambda_gate." in name:
                qkv_o += n
            elif ".mlp." in name:
                mlp += n
            elif name.startswith("read_in.") or name.startswith("ve_banks."):
                lifts += n
            elif name.startswith("readout."):
                if "w_fine" in name or "povm_theta_fine" in name:
                    ro_fine += n
                else:
                    ro_root += n
            else:
                wy_g += n
        active_dense = qkv_o + mlp + wy_g + lifts + ro_root + ro_fine
        return {
            "total_params": active_dense + sparse_ph,
            "active_dense_params": active_dense,
            "sparse_phase_params": sparse_ph,
            "trunk_qkv_o_params": qkv_o,
            "trunk_mlp_params": mlp,
            "compact_wy_and_gates_params": wy_g,
            "readin_ve_lifts_params": lifts,
            "readout_root_tail_params": ro_root,
            "readout_fine_clusters_params": ro_fine,
            "trunk_only_params": qkv_o + mlp,
        }

    def compute_analytical_gflops_per_tok(self, seq_len: int = ATG_DEFAULT_MAX_SEQ_LEN) -> dict[str, float]:
        """Compute exact `3×fwd` analytical GFLOPs/token across all dense stages (Guardrail #2)."""
        cfg, rc = self.cfg, self.cfg.readout_cfg
        n_l, d_real, d_attn, d_hid = int(cfg.num_layers), 2 * int(cfg.d_c), int(cfg.d_attn), int(cfg.mlp_d_hid)
        n_h = int(cfg.n_heads)
        d_rh = d_attn // n_h
        win_sched = resolve_w110_window_schedule(n_l, cfg.window_size, cfg.window_pattern)

        # Forward MACs*2 per token:
        qkv_mult = 4.0 if cfg.arm == "d2_qv_gate" else 3.0
        qkv_o_fwd = float(n_l) * (2.0 * (qkv_mult * d_real * d_attn + d_attn * d_real))
        mlp_fwd = float(n_l) * (2.0 * (2.0 * d_real * d_hid))
        attn_fwd = 0.0
        for w_sz in win_sched:
            if cfg.arm == "c2_gdn2" and w_sz > 0:
                # GDN-2 layer: gdn_bw_proj (2*d_real*d_attn) + chunk-64 WY GDN-2 (~64*n_h*c_sz*d_c_h)
                qkv_o_fwd += 2.0 * float(d_real) * float(d_attn)
                attn_fwd += 64.0 * float(n_h) * float(OP26_GDN_CHUNK_SIZE) * float(d_rh // 2)
                continue
            eff_ctx = float(seq_len) * 0.5 if w_sz <= 0 else min(float(seq_len) * 0.5, float(w_sz))
            per_pair = (6.0 * float(d_attn)) if cfg.arm == "b2" else (4.0 * float(d_attn))
            attn_fwd += eff_ctx * per_pair

        n_wy = 0 if (cfg.arm == "c2_gdn2" or cfg.arm.startswith("sr")) else len(resolve_w110_compact_wy_layers(n_l))
        # Complex proj_k (4*2*d_c^2 = 8*d_c^2) + chunk-32 Householder (~4*32*d_c)
        wy_fwd = float(n_wy) * (8.0 * float(cfg.d_c * cfg.d_c) + 256.0 * float(cfg.d_c))
        if cfg.arm in ("sr1_mudd_anvil2", "sr1b_mudd_norm"):
            wy_fwd += float(max(0, n_l - 1)) * (2.0 * float(d_real) * float(ATG_MUDD_HIDDEN_DIM))
        walsh_fwd, mtp_fwd = 0.0, 0.0
        if self.copy_head is not None:
            n_ch = float(getattr(self.copy_head, "n_copy_heads", 1))
            attn_fwd += n_ch * (4.0 * float(d_real) * float(SR2_COPY_DIM) + float(seq_len) * float(SR2_COPY_DIM))
            if isinstance(self.copy_head, AtgWalsh4HCplmCopyHead):
                walsh_fwd = 2.0 * float(seq_len) * float(SR6_WALSH_DIM)
        if self.mtp_unitary is not None and float(cfg.mtp_weight) > 0.0:
            mtp_fwd = float(cfg.mtp_skip_tau) * (8.0 * float(cfg.d_c * cfg.d_c) + 2.0 * float(SR2_SAMPLED_K) * float(d_real))
        # Read-in lift (n_ph_in->d_c) + num_ve_banks*VE lifts (n_ph_ve->d_attn/2)
        n_ph_in = float(min(512, int(cfg.d_c)))
        n_ph_ve = float(min(int(cfg.ve_num_phases), d_attn // 2))
        lifts_fwd = 8.0 * n_ph_in * float(cfg.d_c) + float(cfg.num_ve_banks) * 8.0 * n_ph_ve * float(d_attn // 2)
        # Readout FLOPs/tok: tied `2b+`, sampled->full `SR-2b`/`SR-3*`/`SR-4*`, or `A2+S2`.
        if cfg.arm == "o26_readout":
            n_ph = float(min(512, int(cfg.d_c)))
            d_ph_ri = 2.0 * n_ph
            ro_fwd = 2.0 * float(d_real) * d_ph_ri + 2.0 * float(rc.vocab_pad) * d_ph_ri
        elif isinstance(self.readout, AtgSampledFlatHomodyneReadout):
            tau_sw = float(cfg.sampled_switch_tau)
            v_eff_avg = tau_sw * float(SR2_SAMPLED_K) + (1.0 - tau_sw) * float(rc.vocab_pad)
            ro_fwd = 2.0 * v_eff_avg * float(d_real)
        else:
            v_root = float(int(rc.head_vocab) + int(rc.num_clusters))
            ro_fwd = 2.0 * v_root * float(d_real) + 2.0 * float(d_real) * float(rc.tail_dim) + 0.15 * 2.0 * float(rc.cluster_cap) * float(rc.tail_dim)

        scale = 3.0 / 1.0e9
        tot = (qkv_o_fwd + mlp_fwd + attn_fwd + walsh_fwd + wy_fwd + lifts_fwd + ro_fwd + mtp_fwd) * scale
        return {
            "qkv_o_gf": round(qkv_o_fwd * scale, 4),
            "attn_kernel_gf": round(attn_fwd * scale, 4),
            "walsh_gf": round(walsh_fwd * scale, 4),
            "mlp_gf": round(mlp_fwd * scale, 4),
            "wy_lifts_gf": round((wy_fwd + lifts_fwd) * scale, 4),
            "readout_gf": round(ro_fwd * scale, 4),
            "mtp_gf": round(mtp_fwd * scale, 4),
            "total_gf": round(tot, 4),
        }


@torch.no_grad()
def init_atg_real_hilbert_model(
    cfg: AtgRealHilbertConfig,
    seed: int = 1337,
    device: torch.device | str = "cuda",
) -> AtgRealHilbertGPT:
    """Initialize `AtgRealHilbertGPT` deterministically matching Wave 110–114 Stiefel & `A2+S2` invariants."""
    rng = np.random.default_rng(int(seed))
    model = AtgRealHilbertGPT(cfg)
    rc = cfg.readout_cfg

    # 1. Read-in + VE phase tables & orthogonal complex lifts
    fr = model.read_in.fat_readin
    fr.phase_table.phase_fp32.copy_(torch.from_numpy(rng.uniform(-math.pi, math.pi, fr.phase_table.phase_fp32.shape).astype(np.float32)))
    lr_r, lr_i = _init_complex_ortho_np(fr.lift_proj.weight_re.size(0), fr.lift_proj.weight_re.size(1), rng)
    fr.lift_proj.weight_re.copy_(torch.from_numpy(lr_r).to(fr.lift_proj.weight_re.dtype))
    fr.lift_proj.weight_im.copy_(torch.from_numpy(lr_i).to(fr.lift_proj.weight_im.dtype))
    fr.smear_gate.weight.zero_()

    for i in range(len(model.ve_banks)):
        vb = model.ve_banks[str(i)]
        vb.phase_table.phase_fp32.copy_(torch.from_numpy(rng.uniform(-math.pi, math.pi, vb.phase_table.phase_fp32.shape).astype(np.float32)))
        vr, vi = _init_complex_ortho_np(vb.lift_proj.weight_re.size(0), vb.lift_proj.weight_re.size(1), rng)
        vb.lift_proj.weight_re.copy_(torch.from_numpy(vr).to(vb.lift_proj.weight_re.dtype))
        vb.lift_proj.weight_im.copy_(torch.from_numpy(vi).to(vb.lift_proj.weight_im.dtype))

    # 2. Blocks: Real 3D QKV semi-ortho, zero-init O & w_down, Real Stiefel MLP up, damped Compact-WY
    for i in range(int(cfg.num_layers)):
        blk: AtgRealHilbertBlock = model.blocks[str(i)]  # type: ignore[assignment]
        qkv_slices = [_init_real_ortho_np(blk.d_attn, blk.d_real, rng) for _ in range(3)]
        if blk.use_qv_gate:
            qkv_slices.append(np.zeros((blk.d_attn, blk.d_real), dtype=np.float32))
        blk.qkv_proj.weight.copy_(torch.from_numpy(np.stack(qkv_slices, axis=0)).to(blk.qkv_proj.weight.dtype))
        blk.out_proj.weight.zero_()
        blk.attn_gate.weight.zero_()
        if blk.ve_gate is not None:
            blk.ve_gate.weight.zero_()
        if blk.gdn_lambda_gate is not None and blk.gdn_bw_proj is not None:
            blk.gdn_lambda_gate.weight.copy_(
                torch.from_numpy((rng.standard_normal(blk.gdn_lambda_gate.weight.shape) * OPTION26_PROJ_INIT_STD).astype(np.float32)).to(blk.gdn_lambda_gate.weight.dtype)
            )
            blk.gdn_lambda_gate.bias.fill_(OPTION25_PURE_LAMBDA_RAW_INIT)
            blk.gdn_bw_proj.weight.copy_(
                torch.from_numpy((rng.standard_normal(blk.gdn_bw_proj.weight.shape) * OPTION26_PROJ_INIT_STD).astype(np.float32)).to(blk.gdn_bw_proj.weight.dtype)
            )
            half_bw = blk.d_attn // 2
            blk.gdn_bw_proj.bias[:half_bw].fill_(OPTION25_PURE_BETA_GATE_RAW_INIT)
            blk.gdn_bw_proj.bias[half_bw:].fill_(OPTION25_PURE_GAMMA_GATE_RAW_INIT)
        if blk.vac_vec is not None:
            vv = rng.standard_normal(blk.vac_vec.shape).astype(np.float32)
            vv /= np.sqrt(np.mean(vv * vv, axis=-1, keepdims=True) + 1.0e-8)
            blk.vac_vec.copy_(torch.from_numpy(vv))
        if blk.compact_wy is not None:
            wy = blk.compact_wy
            b_ag = math.sqrt(3.0) / math.sqrt(float(max(1, 2 * cfg.d_c)))
            if isinstance(wy, AtgRealCompactWYModule):
                wy.proj_k_real_unitary.copy_(torch.from_numpy(_init_real_ortho_np(blk.d_real, blk.d_real, rng)).to(wy.proj_k_real_unitary.dtype))
            else:
                kr, ki = _init_complex_ortho_np(wy.proj_k.weight_re.size(0), wy.proj_k.weight_re.size(1), rng)
                wy.proj_k.weight_re.copy_(torch.from_numpy(kr).to(wy.proj_k.weight_re.dtype))
                wy.proj_k.weight_im.copy_(torch.from_numpy(ki).to(wy.proj_k.weight_im.dtype))
            wy.alpha_gate_proj.weight.copy_(
                torch.from_numpy(rng.uniform(-b_ag, b_ag, wy.alpha_gate_proj.weight.shape).astype(np.float32)).to(wy.alpha_gate_proj.weight.dtype)
            )
            wy.theta_wy.fill_(WAVE112_CUDA_WY_DAMPED_THETA_INIT)
        blk.mlp.stiefel_up.copy_(torch.from_numpy(_init_real_ortho_np(blk.mlp.d_hid, blk.mlp.d_real, rng)).to(blk.mlp.stiefel_up.dtype))
        blk.mlp.w_down.zero_()

    # 3. Readout weights: flat tied `2b+`, sampled->full flat `SR-2b`, OR `A2+S2` with zero-data-peek Zipf POVM prior
    ro = model.readout
    ro.vac_proj.weight.zero_()
    ro.lo_proj.weight.zero_()
    if isinstance(ro, AtgTiedHomodynePlusReadout):
        ro.povm_theta.zero_()
        return model.to(device)
    v_valid, v_head, k_cl, c_cap = int(rc.vocab_size), int(rc.head_vocab), int(rc.num_clusters), int(rc.cluster_cap)
    # Analytic zero-data-peek Zipf POVM prior matching Wave 105-130 initialization.
    ranks = np.empty((v_valid,), dtype=np.float32)
    ascii_e, byte_e = min(95, v_valid), min(256, v_valid)
    ranks[:ascii_e] = 40.0
    if byte_e > ascii_e:
        ranks[ascii_e:byte_e] = 8000.0
    if v_valid > 256:
        bpe_e = v_valid - 1 if v_valid >= W110_CUDA_VALID_VOCAB else v_valid
        ranks[256:bpe_e] = np.maximum(np.arange(256, bpe_e, dtype=np.float32) - 255.0, 1.0)
        if v_valid >= W110_CUDA_VALID_VOCAB:
            ranks[v_valid - 1] = 200.0
    p_z = np.power(ranks, -1.07)
    p_rel = p_z / max(float(np.mean(p_z)), 1.0e-12)
    s_rel = np.sqrt(np.maximum(p_rel, W110_CUDA_NORM_EPS))
    full_th = (s_rel - (1.0 / s_rel)).astype(np.float32)
    if isinstance(ro, AtgSampledFlatHomodyneReadout):
        w_v = rng.standard_normal(ro.w_vocab.shape).astype(np.float32)
        w_v /= np.linalg.norm(w_v, axis=-1, keepdims=True) + 1.0e-8
        ro.w_vocab.copy_(torch.from_numpy(w_v).to(ro.w_vocab.dtype))
        ro.povm_theta.copy_(torch.from_numpy(full_th))
        if model.copy_head is not None:
            model.copy_head.reset_copy_parameters(rng)
        if model.mtp_unitary is not None:
            mr, mi = _init_complex_ortho_np(cfg.d_c, cfg.d_c, rng)
            model.mtp_unitary.weight_re.copy_(torch.from_numpy(mr).to(model.mtp_unitary.weight_re.dtype))
            model.mtp_unitary.weight_im.copy_(torch.from_numpy(mi).to(model.mtp_unitary.weight_im.dtype))
        return model.to(device)
    w_r = rng.standard_normal(ro.w_root.shape).astype(np.float32)
    w_r /= np.linalg.norm(w_r, axis=-1, keepdims=True) + 1.0e-8
    ro.w_root.copy_(torch.from_numpy(w_r).to(ro.w_root.dtype))
    ro.p_tail.copy_(torch.from_numpy(_init_real_ortho_np(ro.p_tail.size(0), ro.p_tail.size(1), rng)).to(ro.p_tail.dtype))
    w_f = rng.standard_normal(ro.w_fine.shape).astype(np.float32)
    w_f /= np.linalg.norm(w_f, axis=-1, keepdims=True) + 1.0e-8
    ro.w_fine.copy_(torch.from_numpy(w_f).to(ro.w_fine.dtype))
    th_root = np.zeros((v_head + k_cl,), dtype=np.float32)
    th_root[:v_head] = full_th[:v_head]
    th_root[v_head:] = float(np.mean(full_th[v_head:]))
    ro.povm_theta_root.copy_(torch.from_numpy(th_root))
    ro.povm_theta_fine.fill_(float(np.mean(full_th[v_head:])))

    tok_cl = np.zeros((v_valid,), dtype=np.int32)
    tok_sl = np.zeros((v_valid,), dtype=np.int32)
    sl_mask = np.zeros((k_cl, c_cap), dtype=np.float32)
    counts = np.zeros((k_cl,), dtype=np.int32)
    for tok_id in range(v_head, v_valid):
        cid = (tok_id - v_head) % k_cl
        sid = int(counts[cid])
        if sid < c_cap:
            tok_cl[tok_id] = cid
            tok_sl[tok_id] = sid
            sl_mask[cid, sid] = 1.0
            counts[cid] += 1
    ro.aux_tok_cluster.copy_(torch.from_numpy(tok_cl))
    ro.aux_tok_slot.copy_(torch.from_numpy(tok_sl))
    ro.aux_slot_mask.copy_(torch.from_numpy(sl_mask))

    if model.mudd_skips is not None:
        for ms in model.mudd_skips.values():
            ms.reset_mudd_parameters(rng)
    if model.copy_head is not None:
        model.copy_head.reset_copy_parameters(rng)

    return model.to(device)


__all__ = [
    "ATG_B1_POLY_VAC_SCALE",
    "ATG_B1_PURE_VAC_SCALE",
    "ATG_B2_VAC_SCALE",
    "ATG_RTX3090_PEAK_BF16_TF",
    "ATG_VALID_ARMS",
    "AtgMuddSkip",
    "AtgRealHilbertBlock",
    "AtgRealHilbertConfig",
    "AtgRealHilbertGPT",
    "AtgTiedHomodynePlusReadout",
    "init_atg_real_hilbert_model",
    "profile_atg_one_step_cuda",
]
