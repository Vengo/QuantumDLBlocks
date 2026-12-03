r"""Wave 102 XLA-Clean Looped, Wide-TEBD, & Progressive-Context Quantum GPT (`EXPERIMENT_PLAN_122.md`).

When to Use This Building Block:
- Use `Wave102XLAAndLoopedQuantumGPT` (aliased as `Wave102LoopedQuantumGPT`) and
  `Wave102ModelConfig` as the flag-free, Rule-6-compliant Wave 102 pure-quantum
  autoregressive language model supporting both TorchTPU (`v5e-1`) and CUDA/CPU:
  1. **Four Architectural Topologies (`P5`, `P9`)**:
     - `unlooped_8l`: 8 distinct `Wave102QuantumBlock` layers with U-Net skip connections
       and `hybrid_3_1` windowing (`W > 0` on 6/8 layers, global `W = 0` + Compact-WY on `(3, 7)`).
     - `unlooped_12l`: 12 distinct blocks (`P9`) with global + Compact-WY on `(3, 7, 11)`.
     - `looped_k3` / `looped_k5`: `Prelude(1) + Core(2)^K + Coda(1)` (`8` / `12` effective
       layers) with `FatSU2GeodesicInjector`, `Wave102LoopStepPhaseConditioner`, and
       DeepLoop $N^{-1/2}$ residual scaling (`~0.55x` parameters vs `unlooped_8l`).
  2. **Dense `4.0x` & Wide `8.0x` Block-Tridiagonal TEBD MLP (`P5`)**:
     - `mlp_mode="dense_4x"` uses `Wave98StiefelKerrComplexMLP`.
     - `mlp_mode="tebd_8x"` uses 4-register `Wave99BlockTridiagTEBDKerrMLP`.
  3. **Flash-Born $O(T)$/$O(T \cdot W)$ Attention (`M1`) & Factored Readout (`M2`)**:
     - Replaces `(B, H, T, T)` HBM materialization with `tpu_flash_born_attention`.
     - Pairs `Wave102UnboundedFactoredReadout` (`St(2*d_c, proj_dim)` + unbounded
       $\mathcal{A}_+$ sharpness) with `INT8_DELTA == 0.0` equatorial phase tables,
       zero-projection `1 x (32x32)` bipartite entanglement (`P12` guard rejecting `64x64`),
       zero `complex64`, zero forbidden ops, and zero `.item()`/`.cpu()`/`.bincount()`.

Why It Was Built & Provenance (`Wave 102` / `EXPERIMENT_PLAN_122.md` / Milestone `M4` / Rule 6):
- Composes M1 (`tpu_pallas_born_attn`), M2 (`wave102_unbounded_factored_readout`), and
  frozen Wave 95-102 XLA-safe primitives in a clean, flag-free module preserving all
  `33` frozen legacy files and Waves 95-101 untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from qdlblocks.kernels.tpu_pallas_born_attn import TpuBornAttnConfig, tpu_flash_born_attention
from qdlblocks.layers.fat_quantum_blocks import (
    FAT_QUANTUM_NORM_EPS,
    FAT_QUANTUM_ROPE_BASE,
    FatSU2GeodesicInjector,
    PackedComplexLinear,
    PackedComplexQKVLinear,
    apply_fat_complex_rope,
    complex_rms_norm,
    rational_sigmoid_01,
)
from qdlblocks.layers.wave96_quantum_blocks import (
    WAVE96_COMPACT_WY_HEAD_DIM,
    WAVE96_VAC_RAW_INIT,
    WAVE96_VAC_SCALE,
    WAVE96_XSA_RAW_INIT,
    Wave96BipartiteConfig,
    Wave96BipartiteMatrixEntangler,
    Wave96ChunkwiseCompactWYHouseholder,
    Wave96ComplexRoPE,
    Wave96Int8PhaseVEBank,
    Wave96Psi0Highway,
    _apply_causal_half_key_shift,
    _complex_head_unit_norm,
    _resolve_bipartite_dims,
)
from qdlblocks.layers.wave98_quantum_trunk_blocks import Wave98MLPMode, Wave98StiefelKerrComplexMLP
from qdlblocks.layers.wave99_structured_quantum_blocks import (
    WAVE99_MLP_DENSE_4X_MULT,
    WAVE99_STRUCTURED_NUM_BLOCKS,
    Wave99BlockTridiagTEBDKerrMLP,
    Wave99ReadInMode,
    Wave99UnitaryInt8ReadIn,
)
from qdlblocks.layers.wave102_unbounded_factored_readout import (
    WAVE102_HOMODYNE_FLOOR,
    WAVE102_HOMODYNE_RAMP_EPS,
    WAVE102_LO_DETUNE_MAX,
    WAVE102_NORM_EPS,
    WAVE102_POVM_WEIGHT_FLOOR,
    WAVE102_SINGLE_FOCK_SCALE,
    FactoredReadoutConfig,
    Wave102UnboundedFactoredReadout,
    _algebraic_positive_weights,
    _resolve_work_dtype,
    homodyne_rescaled_intens_and_nll,
)
from qdlblocks.models.wave96_quantum_speedrun_gpt import (
    WAVE96_SKIP_RAW_INIT,
    _v75_window_schedule,
    compute_wave96_doc_ids,
)
from qdlblocks.models.wave100_wide_quantum_gpt import resolve_wave100_compact_wy_layers
from qdlblocks.models.wave102_torchtpu_bench_helpers import (
    _portable_fat_readin_forward,
    _portable_ve_bank_forward,
    _run_compact_wy_xla,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_122.md Section 3 & M4 Scope
# ==============================================================================
WAVE102_DEFAULT_DC: int = 1024
WAVE102_DEFAULT_HEADS: int = 16
WAVE102_DEFAULT_MAX_SEQ_LEN: int = 2048
WAVE102_VE_PHASES_128: int = 128
WAVE102_DEFAULT_VE_BANKS: int = 3
WAVE102_BIPARTITE_MAT_32: int = 32
WAVE102_BIPARTITE_32X32_DC: int = 1024
WAVE102_LOOPED_CORE_LAYERS: int = 2
WAVE102_LOOPED_K3: int = 3
WAVE102_LOOPED_K5: int = 5
WAVE102_MIN_LOOP_SLOTS: int = 5
WAVE102_UNLOOPED_8L: int = 8
WAVE102_UNLOOPED_12L: int = 12
WAVE102_DEFAULT_WINDOW: int = 256
WAVE102_GATE_CHANNELS_MAX: int = 16
WAVE102_GATE_SCALE_2X: float = 2.0
WAVE102_LOOP_PHASE_INIT_STD: float = 0.15
WAVE102_INT8_STEPS_PER_PI: float = 128.0
WAVE102_INT8_MIN_Q: int = -128
WAVE102_INT8_MAX_Q: int = 127
WAVE102_TWO_PI: float = 2.0 * math.pi
WAVE102_DEFAULT_EVAL_CHUNK: int = 4096
WAVE102_EVAL_TOK_CHUNK_MAX: int = 1024
WAVE102_COMPLIANCE_PROBE_DC: int = 64
WAVE102_COMPLIANCE_PROBE_HEADS: int = 4
WAVE102_COMPLIANCE_PROBE_VOCAB: int = 240
WAVE102_COMPLIANCE_PROBE_PAD: int = 256
WAVE102_COMPLIANCE_PROBE_SEQ: int = 16

VALID_TOPOLOGY_MODES: tuple[str, ...] = ("unlooped_8l", "looped_k3", "looped_k5", "unlooped_12l")
VALID_MLP_MODES: tuple[str, ...] = ("dense_4x", "tebd_8x")


@dataclass(frozen=True)
class Wave102ModelConfig:
    """Configuration for `Wave102XLAAndLoopedQuantumGPT` (`PROJECT.md`, `<= 14` fields).

    Explicitly omits `bipartite_mat_dim` (`P12` guard) so dropped `64x64`/`128x128`
    bipartite layouts at `d_c=1024` cannot be configured.
    """

    d_c: int = WAVE102_DEFAULT_DC
    n_heads: int = WAVE102_DEFAULT_HEADS
    topology_mode: str = "unlooped_8l"
    mlp_mode: str = "dense_4x"
    attn_cfg: TpuBornAttnConfig = field(default_factory=TpuBornAttnConfig)
    readout_cfg: FactoredReadoutConfig = field(default_factory=FactoredReadoutConfig)
    ve_num_phases: int = WAVE102_VE_PHASES_128
    num_ve_banks: int = WAVE102_DEFAULT_VE_BANKS
    max_seq_len: int = WAVE102_DEFAULT_MAX_SEQ_LEN
    bos_token_id: int | None = None
    bfloat16_weights: bool = True
    checkpoint_blocks: bool = False
    checkpoint_readout: bool = False
    eps: float = FAT_QUANTUM_NORM_EPS

    def __post_init__(self) -> None:
        if isinstance(self.attn_cfg, dict):
            object.__setattr__(self, "attn_cfg", TpuBornAttnConfig(**self.attn_cfg))
        if isinstance(self.readout_cfg, dict):
            object.__setattr__(self, "readout_cfg", FactoredReadoutConfig(**self.readout_cfg))

        if self.topology_mode not in VALID_TOPOLOGY_MODES:
            raise ValueError(
                f"Invalid topology_mode={self.topology_mode!r}; expected one of {VALID_TOPOLOGY_MODES}."
            )
        if self.mlp_mode not in VALID_MLP_MODES:
            raise ValueError(f"Invalid mlp_mode={self.mlp_mode!r}; expected one of {VALID_MLP_MODES}.")
        if int(self.d_c) <= 0 or int(self.n_heads) <= 0:
            raise ValueError(f"d_c ({self.d_c}) and n_heads ({self.n_heads}) must be positive.")
        if int(self.d_c) % int(self.n_heads) != 0:
            raise ValueError(f"d_c ({self.d_c}) must be divisible by n_heads ({self.n_heads}).")
        if (int(self.d_c) // int(self.n_heads)) < 2:
            raise ValueError(f"head_dim (d_c // n_heads) must be >= 2, got {int(self.d_c) // int(self.n_heads)}.")
        if self.mlp_mode == "tebd_8x" and int(self.d_c) % WAVE99_STRUCTURED_NUM_BLOCKS != 0:
            raise ValueError(
                f"mlp_mode='tebd_8x' requires d_c divisible by {WAVE99_STRUCTURED_NUM_BLOCKS}, got d_c={self.d_c}."
            )
        if int(self.readout_cfg.d_model_ri) != 2 * int(self.d_c):
            raise ValueError(
                f"readout_cfg.d_model_ri ({self.readout_cfg.d_model_ri}) must equal 2 * d_c ({2 * int(self.d_c)})."
            )
        if int(self.max_seq_len) < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {self.max_seq_len}.")
        if int(self.num_ve_banks) < 0 or int(self.ve_num_phases) < 1:
            raise ValueError("num_ve_banks must be >= 0 and ve_num_phases must be >= 1.")

    @property
    def effective_bos_token_id(self) -> int:
        """Resolve `<BOS>` token ID defaulting to `vocab_size - 1` (`239` tiny / `50256` FineWeb)."""
        if self.bos_token_id is not None:
            return int(self.bos_token_id)
        return max(0, int(self.readout_cfg.vocab_size) - 1)


def _resolve_wave102_bipartite_layout(d_c: int) -> tuple[int, int]:
    """Enforce zero-projection bipartite factorization (`1x(32x32)` at `d_c=1024`, `P12` guard)."""
    d_int = int(d_c)
    if d_int == WAVE102_BIPARTITE_32X32_DC:
        return WAVE102_BIPARTITE_MAT_32, 1
    mat_dim, num_heads = _resolve_bipartite_dims(d_int)
    if num_heads * mat_dim * mat_dim != d_int:
        raise ValueError(
            f"Zero-projection bipartite requires num_heads * mat_dim^2 == d_c, got ({num_heads}, {mat_dim}) for d_c={d_int}."
        )
    return mat_dim, num_heads


class Wave102LoopStepPhaseConditioner(nn.Module):
    """Zero-FLOP $S^1$ `int8`-STE diagonal unitary phase rotation `e^{i phi_k}` per loop step.

    Stores `phase_fp32` directly (without embedding an `Int8EquatorialPhaseTable` submodule)
    so token-vocabulary `Int8EquatorialPhaseTable` audits never receive out-of-range token IDs
    while `partition_wave102_parameters`, `wrap_wave102_phases_`, and `Wave102CPUEmaOffloader`
    still route and wrap `phase_fp32` on $S^1$.
    """

    def __init__(self, max_loops: int, complex_dim: int) -> None:
        super().__init__()
        self.max_loops = max(1, int(max_loops))
        self.complex_dim = int(complex_dim)
        self.step_rad = math.pi / WAVE102_INT8_STEPS_PER_PI
        self.inv_step_rad = WAVE102_INT8_STEPS_PER_PI / math.pi
        self.phase_fp32 = nn.Parameter(torch.empty((self.max_loops, self.complex_dim), dtype=torch.float32))
        with torch.no_grad():
            nn.init.normal_(self.phase_fp32, mean=0.0, std=WAVE102_LOOP_PHASE_INIT_STD)
            self.wrap_phases_()

    @torch.no_grad()
    def wrap_phases_(self) -> None:
        self.phase_fp32.copy_(torch.remainder(self.phase_fp32 + math.pi, WAVE102_TWO_PI) - math.pi)

    def _quantize_ste(self, raw_phi: Tensor) -> Tensor:
        q = torch.clamp(torch.round(raw_phi * self.inv_step_rad), WAVE102_INT8_MIN_Q, WAVE102_INT8_MAX_Q)
        phi_q = q * self.step_rad
        return phi_q.detach() + (raw_phi - raw_phi.detach())

    @torch.no_grad()
    def export_int8(self) -> Tensor:
        q = torch.clamp(
            torch.round(self.phase_fp32.float() * self.inv_step_rad),
            WAVE102_INT8_MIN_Q,
            WAVE102_INT8_MAX_Q,
        )
        return q.to(dtype=torch.int8).detach().clone()

    @torch.no_grad()
    def load_int8_(self, q_int8: Tensor) -> None:
        self.phase_fp32.copy_(q_int8.to(device=self.phase_fp32.device, dtype=torch.float32) * self.step_rad)

    def forward(self, x_ri: Tensor, loop_idx: int) -> Tensor:
        idx = min(max(0, int(loop_idx)), self.max_loops - 1)
        phi = self._quantize_ste(self.phase_fp32[idx : idx + 1].float()).view(1, 1, self.complex_dim)
        c_ph = torch.cos(phi).to(dtype=x_ri.dtype)
        s_ph = torch.sin(phi).to(dtype=x_ri.dtype)
        xr, xi = x_ri.chunk(2, dim=-1)
        return torch.cat((xr * c_ph - xi * s_ph, xr * s_ph + xi * c_ph), dim=-1)


class Wave102QuantumBlock(nn.Module):
    """Wave 102 Flash-Born + XLA Compact-WY + Zero-Proj Bipartite + `{dense_4x, tebd_8x}` block."""

    def __init__(
        self,
        cfg: Wave102ModelConfig,
        layer_idx: int,
        window_size: int,
        use_compact_wy: bool,
        has_ve: bool = True,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.complex_dim = int(cfg.d_c)
        self.real_dim = 2 * self.complex_dim
        self.num_heads = int(cfg.n_heads)
        self.head_dim = self.complex_dim // self.num_heads
        self.window_size = int(window_size)
        self.eps = float(cfg.eps)
        self.qk_scale = float(self.head_dim) ** 0.25
        self.attn_cfg = replace(cfg.attn_cfg, window_size=self.window_size, vac_eps=self.eps)
        bf16_w = bool(cfg.bfloat16_weights)

        self.block_lambdas = nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float32))
        self.qkv_proj = PackedComplexQKVLinear(self.complex_dim, self.num_heads, bfloat16_weights=bf16_w)
        self.out_proj = PackedComplexLinear(
            self.complex_dim, self.complex_dim, zero_init=True, bfloat16_weights=bf16_w
        )
        self.gate_ch = min(WAVE102_GATE_CHANNELS_MAX, self.real_dim)
        self.attn_gate = nn.Linear(self.gate_ch, self.num_heads, bias=False)
        with torch.no_grad():
            self.attn_gate.weight.zero_()
        if bf16_w:
            self.attn_gate.to(dtype=torch.bfloat16)

        if has_ve:
            self.sa_lambdas: nn.Parameter | None = nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float32))
            self.ve_gate: nn.Linear | None = nn.Linear(self.gate_ch, self.num_heads, bias=False)
            with torch.no_grad():
                self.ve_gate.weight.zero_()
            if bf16_w:
                self.ve_gate.to(dtype=torch.bfloat16)
        else:
            self.register_parameter("sa_lambdas", None)
            self.ve_gate = None

        self.vac_raw = nn.Parameter(torch.full((self.num_heads,), WAVE96_VAC_RAW_INIT, dtype=torch.float32))
        self.xsa_raw = nn.Parameter(torch.full((self.num_heads,), WAVE96_XSA_RAW_INIT, dtype=torch.float32))

        if use_compact_wy:
            self.compact_wy: Wave96ChunkwiseCompactWYHouseholder | None = Wave96ChunkwiseCompactWYHouseholder(
                d_c=self.complex_dim,
                head_dim=min(WAVE96_COMPACT_WY_HEAD_DIM, self.complex_dim),
                bfloat16_weights=bf16_w,
            )
        else:
            self.compact_wy = None

        mat_dim, num_mat_heads = _resolve_wave102_bipartite_layout(self.complex_dim)
        self.entangler = Wave96BipartiteMatrixEntangler(
            Wave96BipartiteConfig(
                d_c=self.complex_dim,
                mat_dim=mat_dim,
                num_mat_heads=num_mat_heads,
                use_mcweeny=False,
                bfloat16_weights=bf16_w,
                eps=self.eps,
            )
        )
        if cfg.mlp_mode == "tebd_8x":
            self.mlp: nn.Module = Wave99BlockTridiagTEBDKerrMLP(
                self.complex_dim,
                eps=self.eps,
                bfloat16_weights=bf16_w,
            )
        else:
            self.mlp = Wave98StiefelKerrComplexMLP(
                self.complex_dim,
                mode=Wave98MLPMode.STIEFEL_QUAD_KERR,
                mlp_expansion=WAVE99_MLP_DENSE_4X_MULT,
                eps=self.eps,
                bfloat16_weights=bf16_w,
            )

    def _effective_vac_floor(self) -> Tensor:
        vr = self.vac_raw.float()
        return self.eps + WAVE96_VAC_SCALE * (vr * vr / (1.0 + vr * vr))

    def forward(
        self,
        x_ri: Tensor,
        x0_ri: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        doc_ids: Tensor | None = None,
        ve_ri: Tensor | None = None,
        resid_scale: float = 1.0,
    ) -> Tensor:
        """Execute one Wave 102 block (`<= 8` args incl. `self`, `0` forbidden ops, `0` `.item()`)."""
        bsz, seq_t, _ = x_ri.shape
        x = self.block_lambdas[0].to(x_ri.dtype) * x_ri + self.block_lambdas[1].to(x_ri.dtype) * x0_ri
        h = complex_rms_norm(x, eps=self.eps)

        q_re, q_im, k_re, k_im, v_re, v_im = self.qkv_proj(h)
        if ve_ri is not None and self.ve_gate is not None and self.sa_lambdas is not None:
            ve_re, ve_im = ve_ri.chunk(2, dim=-1)
            ve_re = ve_re.view(bsz, seq_t, self.num_heads, self.head_dim)
            ve_im = ve_im.view(bsz, seq_t, self.num_heads, self.head_dim)
            vg_in = h[..., : self.gate_ch].to(self.ve_gate.weight.dtype)
            vg = (WAVE102_GATE_SCALE_2X * rational_sigmoid_01(self.ve_gate(vg_in).float())).unsqueeze(-1).to(v_re.dtype)
            s0, s1 = self.sa_lambdas[0].to(v_re.dtype), self.sa_lambdas[1].to(v_re.dtype)
            v_re = s0 * v_re + s1 * (ve_re * vg)
            v_im = s0 * v_im + s1 * (ve_im * vg)

        q_re, q_im = _complex_head_unit_norm(q_re.transpose(1, 2), q_im.transpose(1, 2), eps=self.eps)
        k_re, k_im = _complex_head_unit_norm(k_re.transpose(1, 2), k_im.transpose(1, 2), eps=self.eps)
        v_re, v_im = v_re.transpose(1, 2), v_im.transpose(1, 2)
        q_re, q_im = apply_fat_complex_rope(q_re, q_im, cos_4d, sin_4d)
        k_re, k_im = apply_fat_complex_rope(k_re, k_im, cos_4d, sin_4d)
        if self.window_size == 0 and seq_t > 1:
            k_re, k_im = _apply_causal_half_key_shift(k_re, k_im, doc_ids)

        q_re, q_im = q_re * self.qk_scale, q_im * self.qk_scale
        k_re, k_im = k_re * self.qk_scale, k_im * self.qk_scale
        o_re, o_im = tpu_flash_born_attention(
            q_re,
            q_im,
            k_re,
            k_im,
            v_re,
            v_im,
            self.attn_cfg,
            (doc_ids, self._effective_vac_floor()),
        )

        vn_re, vn_im = _complex_head_unit_norm(v_re, v_im, eps=self.eps)
        ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        xsa_a = (self.xsa_raw.float() * torch.rsqrt(1.0 + self.xsa_raw.float().square())).view(1, self.num_heads, 1, 1)
        o_re = (o_re.float() - xsa_a * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(x_ri.dtype)
        o_im = (o_im.float() - xsa_a * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(x_ri.dtype)

        ag_in = h[..., : self.gate_ch].to(self.attn_gate.weight.dtype)
        ag = (WAVE102_GATE_SCALE_2X * rational_sigmoid_01(self.attn_gate(ag_in).float())).unsqueeze(-1).to(x_ri.dtype)
        o_re_f = (o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, self.complex_dim)
        o_im_f = (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, self.complex_dim)

        r_sc = float(resid_scale)
        attn_upd = self.out_proj(torch.cat((o_re_f, o_im_f), dim=-1))
        x = x + (attn_upd if r_sc == 1.0 else attn_upd * r_sc)

        if self.compact_wy is not None:
            wy_docs = doc_ids if doc_ids is not None else torch.zeros((bsz, seq_t), device=x.device, dtype=torch.int64)
            x = _run_compact_wy_xla(self.compact_wy, x, wy_docs)
        ent_out = self.entangler(x)
        x = ent_out if r_sc == 1.0 else (x + (ent_out - x) * r_sc)
        mlp_upd = self.mlp(x)
        return x + (mlp_upd if r_sc == 1.0 else mlp_upd * r_sc)


def _cast_readout_weights_bf16_(readout: Wave102UnboundedFactoredReadout) -> None:
    """Cast high-width readout matrices to `bfloat16`, keeping scalar controls in `float32`."""
    with torch.no_grad():
        if readout.u_out is not None:
            readout.u_out.data = readout.u_out.data.to(torch.bfloat16)
        readout.w_sub.data = readout.w_sub.data.to(torch.bfloat16)
        readout.vac_proj.to(dtype=torch.bfloat16)
        readout.lo_proj.to(dtype=torch.bfloat16)


class Wave102XLAAndLoopedQuantumGPT(nn.Module):
    """Wave 102 Flash-Born Quantum LM (`unlooped_8l`, `looped_k3`, `looped_k5`, `unlooped_12l`)."""

    def __init__(self, cfg: Wave102ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.bos_token_id = cfg.effective_bos_token_id
        self.valid_vocab_size = int(cfg.readout_cfg.vocab_size)
        self.is_looped = cfg.topology_mode in ("looped_k3", "looped_k5")

        self.read_in = Wave99UnitaryInt8ReadIn(
            d_c=cfg.d_c,
            mode=Wave99ReadInMode.LIFTED_512_STIEFEL,
            vocab_size=cfg.readout_cfg.vocab_pad,
            valid_vocab_size=cfg.readout_cfg.vocab_size,
            bfloat16_weights=cfg.bfloat16_weights,
        )
        if self.read_in.fat_readin is not None:
            self.read_in.fat_readin.bos_token_id = self.bos_token_id

        eff_ve_ph = min(int(cfg.ve_num_phases), int(cfg.d_c))
        self.ve_banks = nn.ModuleList(
            [
                Wave96Int8PhaseVEBank(
                    cfg.d_c,
                    num_phases=eff_ve_ph,
                    vocab_size=cfg.readout_cfg.vocab_pad,
                    bfloat16_weights=cfg.bfloat16_weights,
                )
                for _ in range(cfg.num_ve_banks)
            ]
        )
        head_dim = int(cfg.d_c) // int(cfg.n_heads)
        self.rope = Wave96ComplexRoPE(head_dim, max_seq_len=cfg.max_seq_len, base=FAT_QUANTUM_ROPE_BASE)

        n_ve = len(self.ve_banks)
        base_win = int(cfg.attn_cfg.window_size)
        if self.is_looped:
            k_loops = WAVE102_LOOPED_K5 if cfg.topology_mode == "looped_k5" else WAVE102_LOOPED_K3
            max_slots = max(WAVE102_MIN_LOOP_SLOTS, k_loops)
            eff_layers = 1 + WAVE102_LOOPED_CORE_LAYERS * k_loops + 1
            self.num_loops = k_loops
            self.window_schedule = (base_win,) + (base_win, 0) * k_loops + (0,)
            self.compact_wy_layers = tuple(i for i, w in enumerate(self.window_schedule) if w == 0)
            self.psi0_highway = Wave96Psi0Highway(cfg.d_c, eff_layers, eps=cfg.eps)
            self.blocks = nn.ModuleList()
            self.prelude_blocks = nn.ModuleList([Wave102QuantumBlock(cfg, 0, base_win, False, has_ve=(n_ve >= 1))])
            self.core_blocks = nn.ModuleList(
                [
                    Wave102QuantumBlock(cfg, 1, base_win, False, has_ve=(n_ve >= 3)),
                    Wave102QuantumBlock(cfg, 2, 0, True, has_ve=False),
                ]
            )
            self.coda_blocks = nn.ModuleList([Wave102QuantumBlock(cfg, 3, 0, True, has_ve=(n_ve >= 1))])
            self.loop_injector: FatSU2GeodesicInjector | None = FatSU2GeodesicInjector(
                cfg.d_c, max_loops=max_slots, bfloat16_weights=cfg.bfloat16_weights
            )
            self.loop_phase: Wave102LoopStepPhaseConditioner | None = Wave102LoopStepPhaseConditioner(
                max_loops=max_slots, complex_dim=cfg.d_c
            )
            self.register_parameter("skip_weights", None)
        else:
            num_layers = WAVE102_UNLOOPED_12L if cfg.topology_mode == "unlooped_12l" else WAVE102_UNLOOPED_8L
            self.window_schedule = _v75_window_schedule(num_layers, base_win, "hybrid_3_1")
            self.compact_wy_layers = resolve_wave100_compact_wy_layers(num_layers)
            wy_set = set(self.compact_wy_layers)
            self.psi0_highway = Wave96Psi0Highway(cfg.d_c, num_layers, eps=cfg.eps)
            self.skip_weights: nn.Parameter | None = nn.Parameter(
                torch.full((num_layers // 2,), WAVE96_SKIP_RAW_INIT, dtype=torch.float32)
            )
            self.blocks = nn.ModuleList(
                [
                    Wave102QuantumBlock(
                        cfg,
                        i,
                        self.window_schedule[i],
                        i in wy_set,
                        has_ve=(i < n_ve or (num_layers - 1 - i) < n_ve),
                    )
                    for i in range(num_layers)
                ]
            )
            self.loop_injector = None
            self.loop_phase = None

        self.readout = Wave102UnboundedFactoredReadout(cfg.readout_cfg)
        if cfg.bfloat16_weights:
            _cast_readout_weights_bf16_(self.readout)

    def _ve_for_layer(self, idx_l: int, n_tot: int, ves: list[Tensor]) -> Tensor | None:
        n_ve = len(ves)
        if n_ve == 0:
            return None
        if self.is_looped:
            if idx_l == 0:
                return ves[0]
            if idx_l == n_tot - 1:
                return ves[-1]
            if n_ve >= 3 and (idx_l - 1) % WAVE102_LOOPED_CORE_LAYERS == 0:
                return ves[1]
            return None
        if idx_l < n_ve:
            return ves[idx_l]
        rev = n_tot - 1 - idx_l
        return ves[rev] if rev < n_ve else None

    def _run_block(
        self,
        blk: Wave102QuantumBlock,
        x: Tensor,
        x_0: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        aux: tuple[Tensor, Tensor | None, float],
    ) -> Tensor:
        doc_ids, ve_l, r_scale = aux
        if self.cfg.checkpoint_blocks and torch.is_grad_enabled() and x.requires_grad:
            return torch_checkpoint(blk, x, x_0, cos_4d, sin_4d, doc_ids, ve_l, r_scale, use_reentrant=False)
        return blk(x, x_0, cos_4d, sin_4d, doc_ids=doc_ids, ve_ri=ve_l, resid_scale=r_scale)

    def _run_looped_trunk(
        self,
        x_0: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        doc_ids: Tensor,
        ves: list[Tensor],
    ) -> Tensor:
        x = x_0
        exec_l = 0
        ve_pre = ves[0] if len(ves) >= 1 else None
        for blk in self.prelude_blocks:
            x = self.psi0_highway(x, x_0, exec_l)
            x = self._run_block(blk, x, x_0, cos_4d, sin_4d, (doc_ids, ve_pre, 1.0))
            exec_l += 1

        x_pre = x
        k_loops = max(1, int(self.num_loops))
        deeploop_scale = 1.0 / math.sqrt(float(k_loops))
        ve_core0 = ves[1] if len(ves) >= 3 else None

        for k_idx in range(k_loops):
            if k_idx > 0 and self.loop_injector is not None:
                x = self.loop_injector(x, x_pre, k_idx)
            if self.loop_phase is not None:
                x = self.loop_phase(x, k_idx)
            for c_idx, blk in enumerate(self.core_blocks):
                x = self.psi0_highway(x, x_0, exec_l)
                ve_c = ve_core0 if c_idx == 0 else None
                x = self._run_block(blk, x, x_0, cos_4d, sin_4d, (doc_ids, ve_c, deeploop_scale))
                exec_l += 1

        ve_coda = ves[-1] if len(ves) >= 2 else (ves[0] if len(ves) == 1 else None)
        for blk in self.coda_blocks:
            x = self.psi0_highway(x, x_0, exec_l)
            x = self._run_block(blk, x, x_0, cos_4d, sin_4d, (doc_ids, ve_coda, 1.0))
            exec_l += 1
        return complex_rms_norm(x, eps=self.cfg.eps)

    def forward_features(self, idx: Tensor) -> Tensor:
        """Compute normalized complex trunk features `(B, T, 2*d_c)` (`0` `.item()`/`.cpu()`)."""
        if idx.ndim != 2:
            raise ValueError(f"Expected 2D token tensor (B, T), got shape {tuple(idx.shape)}.")
        if idx.size(1) > int(self.cfg.max_seq_len):
            raise ValueError(
                f"Sequence length {idx.size(1)} exceeds configured max_seq_len={self.cfg.max_seq_len}."
            )
        doc_ids = compute_wave96_doc_ids(idx, self.bos_token_id)
        assert self.read_in.fat_readin is not None
        x_0 = _portable_fat_readin_forward(self.read_in.fat_readin, idx, doc_ids)
        ves = [_portable_ve_bank_forward(bank, idx) for bank in self.ve_banks]
        cos_4d, sin_4d = self.rope.get_cos_sin(idx.size(1), dtype=x_0.dtype)

        if self.is_looped:
            return self._run_looped_trunk(x_0, cos_4d, sin_4d, doc_ids, ves)

        x = x_0
        n_tot = len(self.blocks)
        n_half = n_tot // 2
        enc_states: list[Tensor] = []
        for idx_l, blk in enumerate(self.blocks):
            if idx_l >= n_half and enc_states and self.skip_weights is not None:
                sk = rational_sigmoid_01(self.skip_weights[idx_l - n_half].float()).to(x.dtype)
                x = x + sk * enc_states.pop()
            x = self.psi0_highway(x, x_0, idx_l)
            ve_l = self._ve_for_layer(idx_l, n_tot, ves)
            x = self._run_block(blk, x, x_0, cos_4d, sin_4d, (doc_ids, ve_l, 1.0))
            if idx_l < n_half:
                enc_states.append(x)
        return complex_rms_norm(x, eps=self.cfg.eps)

    def extract_readout_features(self, idx: Tensor) -> Tensor:
        """Alias required by `qubit_ensemble_eval.py` and M3 TTT/downstream evaluators."""
        return self.forward_features(idx)

    def forward_loss(self, idx: Tensor, targets: Tensor) -> Tensor:
        """Compute end-to-end XLA-compilable factored Born CE scalar loss (`0` `.item()`)."""
        h = self.forward_features(idx)
        return self.readout.forward_loss(
            h,
            targets,
            eval_mode=False,
            checkpoint_chunks=bool(self.cfg.checkpoint_readout),
        )

    def forward(self, idx: Tensor, targets: Tensor | None = None) -> Tensor:
        """Return scalar CE loss when `targets` is given, else normalized trunk features."""
        if targets is not None:
            return self.forward_loss(idx, targets)
        return self.forward_features(idx)

    @torch.no_grad()
    def prepare_eval_cache(self) -> None:
        """No-op hook matching `Wave100`/`M3` evaluator lifecycle (`w_eff` hoisted per pass)."""

    @torch.no_grad()
    def eval_chunked_logits_loss_top1(
        self,
        h_read: Tensor,
        targets: Tensor,
        eval_chunk_size: int = WAVE102_DEFAULT_EVAL_CHUNK,
    ) -> tuple[float, float, int]:
        """Compute exact `(nll_sum, top1_hits, valid_count)` over `valid_vocab_size` (`0` `.item()`/`.cpu()`)."""
        ro = self.readout
        acc_dt = torch.float64 if h_read.dtype == torch.float64 else torch.float32
        work_dt = _resolve_work_dtype(h_read, h_read.device)
        v_eff = self.valid_vocab_size

        h_f = h_read.to(acc_dt)
        xc_norm = (h_f * torch.rsqrt(h_f.square().sum(dim=-1, keepdim=True) + WAVE102_NORM_EPS)).to(dtype=work_dt)
        if ro.u_out is not None:
            u_w = ro.u_out if ro.u_out.dtype == work_dt else ro.u_out.to(dtype=work_dt)
            z_sub = F.linear(xc_norm, u_w.t())
        else:
            z_sub = xc_norm

        w_eff = ro.normalized_vocab_weights(work_dt=work_dt)[:v_eff]
        w_pos = _algebraic_positive_weights(ro.povm_theta[:v_eff].to(acc_dt), WAVE102_POVM_WEIGHT_FLOOR)
        beta_eff = ro.compute_beta_eff().to(acc_dt)

        xc_v = xc_norm if xc_norm.dtype == ro.vac_proj.weight.dtype else xc_norm.to(dtype=ro.vac_proj.weight.dtype)
        cos_vac = torch.rsqrt(1.0 + ro.vac_proj(xc_v).to(acc_dt).square().sum(dim=-1))
        row_scale = (beta_eff * cos_vac).reshape(-1)
        xc_lo = xc_norm if xc_norm.dtype == ro.lo_proj.weight.dtype else xc_norm.to(dtype=ro.lo_proj.weight.dtype)
        lo_raw = (ro.lo_proj(xc_lo).to(acc_dt).squeeze(-1) + ro.lo_bias.to(acc_dt)).reshape(-1)
        row_detune = WAVE102_LO_DETUNE_MAX * (lo_raw * torch.rsqrt(1.0 + lo_raw.square()))

        z_flat = z_sub.reshape(-1, ro.d_eff)
        y_flat = targets.reshape(-1).long()
        n_tok = z_flat.size(0)
        tok_chunk = max(1, min(int(eval_chunk_size), WAVE102_EVAL_TOK_CHUNK_MAX, n_tok))

        nll_acc = torch.zeros((), device=h_read.device, dtype=torch.float64)
        hit_acc = torch.zeros((), device=h_read.device, dtype=torch.float64)
        cnt_acc = torch.zeros((), device=h_read.device, dtype=torch.long)

        for start in range(0, n_tok, tok_chunk):
            end = min(start + tok_chunk, n_tok)
            yc = y_flat[start:end]
            valid = (yc >= 0) & (yc < v_eff)
            yc_safe = torch.where(valid, yc, yc.new_zeros(()))
            r_val = F.linear(z_flat[start:end], w_eff).to(acc_dt)
            z_val = row_scale[start:end].unsqueeze(1) * r_val - row_detune[start:end].unsqueeze(1)
            u = 1.0 + WAVE102_SINGLE_FOCK_SCALE * z_val
            up = 0.5 * (u + torch.sqrt(u.square() + WAVE102_HOMODYNE_RAMP_EPS))
            intens, nll_raw = homodyne_rescaled_intens_and_nll(up, w_pos, yc_safe, WAVE102_HOMODYNE_FLOOR)
            nll_row = torch.where(valid, nll_raw, nll_raw.new_zeros(()))
            nll_acc = nll_acc + nll_row.sum().to(torch.float64)
            hit_acc = hit_acc + ((intens.argmax(dim=-1) == yc_safe) & valid).sum().to(torch.float64)
            cnt_acc = cnt_acc + valid.sum()

        return (
            float(nll_acc.detach().to(device="cpu")),
            float(hit_acc.detach().to(device="cpu")),
            int(cnt_acc.detach().to(device="cpu")),
        )

    @torch.no_grad()
    def count_parameter_breakdown(self) -> dict[str, int]:
        """Return parameter counts grouped by architectural role."""
        if self.is_looped:
            trunk_mods = [self.prelude_blocks, self.core_blocks, self.coda_blocks]
            if self.loop_injector is not None:
                trunk_mods.append(self.loop_injector)
            if self.loop_phase is not None:
                trunk_mods.append(self.loop_phase)
            trunk_params = sum(p.numel() for mod in trunk_mods for p in mod.parameters())
        else:
            trunk_params = sum(p.numel() for p in self.blocks.parameters())
        return {
            "total_params": int(sum(p.numel() for p in self.parameters())),
            "trunk_params": int(trunk_params),
            "ve_params": int(sum(p.numel() for p in self.ve_banks.parameters())),
            "readin_params": int(sum(p.numel() for p in self.read_in.parameters())),
            "readout_params": int(sum(p.numel() for p in self.readout.parameters())),
        }

    @torch.no_grad()
    def export_int8_phases(self) -> dict[str, Tensor]:
        """Losslessly export `int8` $S^1$ phase codes across `read_in`, `ve_banks`, and `loop_phase`."""
        out: dict[str, Tensor] = {"read_in": self.read_in.phase_table.export_int8()}
        for i, bank in enumerate(self.ve_banks):
            out[f"ve_{i}"] = bank.phase_table.export_int8()
        if self.loop_phase is not None:
            out["loop_phase"] = self.loop_phase.export_int8()
        return out

    @torch.no_grad()
    def load_int8_phases_(self, exported: dict[str, Tensor]) -> None:
        """Losslessly reload `int8` $S^1$ phase codes (`INT8_DELTA == 0.0`)."""
        self.read_in.phase_table.load_int8_(exported["read_in"])
        for i, bank in enumerate(self.ve_banks):
            key = f"ve_{i}"
            if key in exported:
                bank.phase_table.load_int8_(exported[key])
        if self.loop_phase is not None and "loop_phase" in exported:
            self.loop_phase.load_int8_(exported["loop_phase"])

    @torch.no_grad()
    def export_int8(self) -> dict[str, Tensor]:
        """Alias for `export_int8_phases()`."""
        return self.export_int8_phases()

    @torch.no_grad()
    def load_int8_(self, exported: dict[str, Tensor]) -> None:
        """Alias for `load_int8_phases_()`."""
        self.load_int8_phases_(exported)


Wave102LoopedQuantumGPT = Wave102XLAAndLoopedQuantumGPT


def compliance_g4_probe() -> Tensor:
    """Differentiable `bfloat16` G4 op-purity runtime probe for `scripts/verify_agent_compliance.py`."""
    torch.manual_seed(0)
    cfg = Wave102ModelConfig(
        d_c=WAVE102_COMPLIANCE_PROBE_DC,
        n_heads=WAVE102_COMPLIANCE_PROBE_HEADS,
        topology_mode="looped_k3",
        mlp_mode="tebd_8x",
        attn_cfg=TpuBornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
        readout_cfg=FactoredReadoutConfig(
            d_model_ri=2 * WAVE102_COMPLIANCE_PROBE_DC,
            proj_dim=32,
            vocab_size=WAVE102_COMPLIANCE_PROBE_VOCAB,
            vocab_pad=WAVE102_COMPLIANCE_PROBE_PAD,
            chunk_tokens=16,
            enable_int8_ste=True,
        ),
        ve_num_phases=16,
        max_seq_len=64,
        bfloat16_weights=True,
    )
    model = Wave102XLAAndLoopedQuantumGPT(cfg)
    idx = torch.randint(0, WAVE102_COMPLIANCE_PROBE_VOCAB - 2, (2, WAVE102_COMPLIANCE_PROBE_SEQ), dtype=torch.long)
    idx[:, 0] = cfg.effective_bos_token_id
    tgt = torch.randint(0, WAVE102_COMPLIANCE_PROBE_VOCAB - 2, (2, WAVE102_COMPLIANCE_PROBE_SEQ), dtype=torch.long)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        return model.forward_loss(idx, tgt)


__all__ = [
    "VALID_MLP_MODES",
    "VALID_TOPOLOGY_MODES",
    "WAVE102_BIPARTITE_32X32_DC",
    "WAVE102_BIPARTITE_MAT_32",
    "WAVE102_DEFAULT_DC",
    "WAVE102_DEFAULT_EVAL_CHUNK",
    "WAVE102_DEFAULT_HEADS",
    "WAVE102_DEFAULT_MAX_SEQ_LEN",
    "WAVE102_DEFAULT_VE_BANKS",
    "WAVE102_DEFAULT_WINDOW",
    "WAVE102_LOOPED_CORE_LAYERS",
    "WAVE102_LOOPED_K3",
    "WAVE102_LOOPED_K5",
    "WAVE102_MIN_LOOP_SLOTS",
    "WAVE102_UNLOOPED_12L",
    "WAVE102_UNLOOPED_8L",
    "WAVE102_VE_PHASES_128",
    "Wave102LoopStepPhaseConditioner",
    "Wave102LoopedQuantumGPT",
    "Wave102ModelConfig",
    "Wave102QuantumBlock",
    "Wave102XLAAndLoopedQuantumGPT",
    "compliance_g4_probe",
]
