r"""Hardware-Native Fat-GEMM Quantum Building Blocks & `128`-Aligned Readout (`Wave 95` / `Plan 115`).

When to Use This Building Block:
- Compose these flag-free, `bfloat16`-native, `0`-`complex64`, `0`-forbidden-op trunk primitives into
  high-MFU (`>= 50%` BF16 MFU) quantum language models (`FatQuantumSpeedrunGPT`):
  1. `PackedComplexLinear` & `PackedComplexQKVLinear`: Assemble paired `(W_re, W_im)` into one fat
     real-block matrix `[[W_re, -W_im], [W_im, W_re]]` so complex projections execute as a single
     Tensor-Core-saturated cuBLAS GEMM while remaining 100% `U(1)`-equivariant and compatible with
     Joint-Complex `StiefelMuon`.
  2. `FatInt8PhaseReadIn`: Wraps `Int8EquatorialPhaseTable` (`valid_vocab_size = 50,257`, padded
     `vocab_size = 50,304`, `num_phases = 128`, lossless `INT8_DELTA = 0.0`) lifted in one fat GEMM
     `(B*T, 256) @ (256, 2*d_c)` into contiguous `(B, T, 2*d_c)` `bfloat16` states.
  3. `FatBlockUnitaryEntangler`: Tensor-Core-native intra-token register entangling via batched
     `StiefelMuon`-constrained `d_sub = 64..128` complex unitary `torch.bmm` + half-register roll.
  4. `FatRationalChannelMLP`: Wide `4x` algebraic rational-gated channel MLP (`u * (0.5 + 0.5 * u * rsqrt(1 + u^2))`)
     compiling into 2 fat cuBLAS GEMMs + 1 fused TorchInductor epilogue (`0` forbidden ops).
  5. `FatSU2GeodesicInjector`, `FatLoopStepPhaseConditioner`, `FatTimestepPhaseConditioner`:
     Contiguous `(B, T, 2*d_c)` looped-core & DiffusionGemma `t = 0`-identity conditioners.
  6. `FusedAlignedVocabReadout`: `128`-aligned `50,304`-column BF16/FP8 Tensor-Core GEMM + fused
     in-place Triton CE kernel masking columns `>= 50,257` to `-inf` with `0` blocking `.item()`
     syncs and exact `<= 1e-5` fp32 parity to `50,257`-sliced `F.cross_entropy`.

Why It Was Built & Provenance (`EXPERIMENT_PLAN_115.md` / `Wave 95`):
- Eliminates Wave 91/92's `1.72%` MFU bottleneck (`24 x (16x2)` sequential Python/MPS/Householder loops
  and unaligned `50,257`-column vocab GEMMs) while preserving every Wave 91/44/45 quantum, precision,
  `int8` phase reload, and zero-data-peek invariant.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..benchmarks.zero_ppmi_byte_pair_cholesky_lab import (
    OnlineCausalZipfTracker,
    build_zero_data_bpe_rank_zipf_prior,
)
from ..functional import complex_polar_express_orth
from .qubit_phase_lift import Int8EquatorialPhaseTable

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_115.md Section 3
# ==============================================================================
FAT_QUANTUM_VALID_VOCAB_SIZE: int = 50_257
FAT_QUANTUM_PADDED_VOCAB_SIZE: int = 50_304
FAT_QUANTUM_BOS_TOKEN_ID: int = 50_256
FAT_QUANTUM_MASK_TOKEN_ID: int = 50_257
FAT_QUANTUM_DEFAULT_NUM_PHASES: int = 256
FAT_QUANTUM_READOUT_CHUNK_TOKENS: int = 4096
FAT_QUANTUM_NORM_EPS: float = 1.0e-6
FAT_QUANTUM_READOUT_SOFTCAP: float = 15.0
FAT_QUANTUM_MLP_RAMP_EPS_SQ: float = 1.0e-4
FAT_QUANTUM_VE_NUM_PHASES: int = 64
FAT_QUANTUM_SMEAR_INIT: float = 0.0
FAT_QUANTUM_ENTANGLER_GATE_INIT: float = 0.5
FAT_QUANTUM_INJECT_MAX_ANGLE: float = 0.35 * (math.pi / 2.0)
FAT_QUANTUM_INJECT_RAW_INIT: float = 0.55
FAT_QUANTUM_STEP_PHASE_INIT_STD: float = 0.12
FAT_QUANTUM_TIME_FREQ_MIN: float = 0.5
FAT_QUANTUM_TIME_FREQ_MAX: float = 16.0
FAT_QUANTUM_TIME_SCALE_INIT: float = 0.10
FAT_QUANTUM_FP8_MAX_VAL: float = 448.0
FAT_QUANTUM_FP8_SCALE_FLOOR: float = 1.0e-12
FAT_QUANTUM_TRITON_CE_BLOCK_V: int = 8192
FAT_QUANTUM_UNIGRAM_PRIOR_SCALE: float = 0.0
FAT_QUANTUM_ZIPF_EMA_DECAY: float = 0.995
FAT_QUANTUM_ROPE_BASE: float = 1024.0
FAT_QUANTUM_UNIFORM_SQRT3: float = 1.7320508075688772

ReadoutWeightMode = Literal["untied", "int8_tied"]


def complex_rms_norm(x_ri: Tensor, eps: float = FAT_QUANTUM_NORM_EPS) -> Tensor:
    """Apply `U(1)`-equivariant radial RMS norm preserving `x_ri.dtype` (`bfloat16`, `0` forbidden ops)."""
    return F.rms_norm(x_ri, (x_ri.size(-1),), eps=eps).to(dtype=x_ri.dtype)


def rational_sigmoid_01(u: Tensor) -> Tensor:
    """Algebraic rational gate `0.5 * (1 + u * rsqrt(1 + u^2))` in `(0, 1)` (`0` forbidden ops)."""
    return 0.5 + 0.5 * u * torch.rsqrt(1.0 + u * u)


def rational_gate_sq(u: Tensor) -> Tensor:
    """Algebraic rational gate `u^2 / (1 + u^2)` in `[0, 1)` (`0` forbidden ops)."""
    u_sq = u * u
    return u_sq / (1.0 + u_sq)


def _init_complex_unitary_pair(out_c: int, in_c: int, scale: float = 1.0) -> tuple[Tensor, Tensor]:
    """Initialize a semi-unitary complex pair `(w_re, w_im)` via Joint-Complex Polar Express."""
    g_re = torch.randn(out_c, in_c, dtype=torch.float32)
    g_im = torch.randn(out_c, in_c, dtype=torch.float32)
    u_re, u_im = complex_polar_express_orth(g_re, g_im, steps=6, compute_dtype=torch.float32)
    factor = float(scale) * math.sqrt(float(in_c) / float(max(1, out_c))) if out_c > in_c else float(scale)
    return (u_re * factor).contiguous(), (u_im * factor).contiguous()


class PackedComplexLinear(nn.Module):
    """Exact complex linear `(W_re + i W_im)(x_re + i x_im)` executed as 1 fat real-block GEMM."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        zero_init: bool = False,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        self.in_c = int(in_c)
        self.out_c = int(out_c)
        w_dt = torch.bfloat16 if bfloat16_weights else torch.float32
        if zero_init:
            wr = torch.zeros((self.out_c, self.in_c), dtype=w_dt)
            wi = torch.zeros((self.out_c, self.in_c), dtype=w_dt)
        else:
            std = 0.5 / math.sqrt(float(max(1, self.in_c)))
            bound = FAT_QUANTUM_UNIFORM_SQRT3 * std
            wr = torch.empty((self.out_c, self.in_c), dtype=torch.float32).uniform_(-bound, bound).to(w_dt)
            wi = torch.empty((self.out_c, self.in_c), dtype=torch.float32).uniform_(-bound, bound).to(w_dt)
        self.weight_re = nn.Parameter(wr)
        self.weight_im = nn.Parameter(wi)

    def forward(self, x_ri: Tensor) -> Tensor:
        """Transform `(..., 2*in_c)` -> `(..., 2*out_c)` in 1 cuBLAS Tensor-Core GEMM."""
        dt = x_ri.dtype
        wr = self.weight_re if self.weight_re.dtype == dt else self.weight_re.to(dt)
        wi = self.weight_im if self.weight_im.dtype == dt else self.weight_im.to(dt)
        w_top = torch.cat((wr, -wi), dim=1)
        w_bot = torch.cat((wi, wr), dim=1)
        w_blk = torch.cat((w_top, w_bot), dim=0)
        return F.linear(x_ri, w_blk)


class PackedComplexQKVLinear(nn.Module):
    """Packed 3-slice `(3, d_c, d_c)` complex QKV projection executed as 1 fat `(2*d_c -> 6*d_c)` GEMM."""

    def __init__(
        self,
        complex_dim: int,
        num_heads: int,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        self.complex_dim = int(complex_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.complex_dim // self.num_heads
        w_dt = torch.bfloat16 if bfloat16_weights else torch.float32
        std = 0.5 / math.sqrt(float(max(1, self.complex_dim)))
        bound = FAT_QUANTUM_UNIFORM_SQRT3 * std
        wr = torch.empty((3, self.complex_dim, self.complex_dim), dtype=torch.float32).uniform_(-bound, bound).to(w_dt)
        wi = torch.empty((3, self.complex_dim, self.complex_dim), dtype=torch.float32).uniform_(-bound, bound).to(w_dt)
        self.weight_re = nn.Parameter(wr)
        self.weight_im = nn.Parameter(wi)

    def forward(self, x_ri: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Project `(B, T, 2*d_c)` into `(q_re, q_im, k_re, k_im, v_re, v_im)` each `(B, T, H, d_h)`."""
        bsz, seq_t, _ = x_ri.shape
        dt = x_ri.dtype
        wr = (self.weight_re if self.weight_re.dtype == dt else self.weight_re.to(dt)).reshape(3 * self.complex_dim, self.complex_dim)
        wi = (self.weight_im if self.weight_im.dtype == dt else self.weight_im.to(dt)).reshape(3 * self.complex_dim, self.complex_dim)
        w_blk = torch.cat((torch.cat((wr, -wi), dim=1), torch.cat((wi, wr), dim=1)), dim=0)
        qkv_ri = F.linear(x_ri, w_blk)
        qkv_re, qkv_im = qkv_ri.chunk(2, dim=-1)
        q_re, k_re, v_re = qkv_re.view(bsz, seq_t, 3, self.num_heads, self.head_dim).unbind(dim=2)
        q_im, k_im, v_im = qkv_im.view(bsz, seq_t, 3, self.num_heads, self.head_dim).unbind(dim=2)
        return q_re, q_im, k_re, k_im, v_re, v_im


class FatComplexRoPE(nn.Module):
    """Precomputed native `bfloat16` Complex RoPE supporting AR, `joint_2l` (`pos % L`), and KV offsets."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 2048,
        base: float = FAT_QUANTUM_ROPE_BASE,
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.max_seq_len = max(2048, int(max_seq_len))
        # Half-truncated ComplexRoPE (`base = 1024.0`): first half rotary positional, second half static content!
        rot_dims = max(1, self.head_dim // 2)
        rot_freq = 1.0 / (float(base) ** (torch.arange(0, rot_dims, dtype=torch.float32) / float(rot_dims)))
        inv_freq = torch.cat((rot_freq, torch.zeros(self.head_dim - rot_dims, dtype=torch.float32)), dim=0)
        pos = torch.arange(self.max_seq_len, dtype=torch.float32)
        ang = torch.outer(pos, inv_freq)
        self.register_buffer("cos_f32", torch.cos(ang), persistent=False)
        self.register_buffer("sin_f32", torch.sin(ang), persistent=False)
        self.register_buffer("cos_bf16", torch.cos(ang).to(torch.bfloat16), persistent=False)
        self.register_buffer("sin_bf16", torch.sin(ang).to(torch.bfloat16), persistent=False)

    def get_cos_sin(
        self,
        seq_len: int,
        dtype: torch.dtype,
        base_seq_len: int = 0,
        offset: int = 0,
    ) -> tuple[Tensor, Tensor]:
        """Return `(cos, sin)` shaped `(1, 1, seq_len, head_dim)` for `(B, H, T, d_h)` layout."""
        cos_src = self.cos_bf16 if dtype == torch.bfloat16 else self.cos_f32
        sin_src = self.sin_bf16 if dtype == torch.bfloat16 else self.sin_f32
        if base_seq_len > 0 and seq_len == 2 * base_seq_len and offset == 0:
            c1 = cos_src[:base_seq_len]
            s1 = sin_src[:base_seq_len]
            c_t = torch.cat((c1, c1), dim=0)
            s_t = torch.cat((s1, s1), dim=0)
        else:
            c_t = cos_src[offset : offset + seq_len]
            s_t = sin_src[offset : offset + seq_len]
        if c_t.dtype != dtype:
            c_t = c_t.to(dtype)
            s_t = s_t.to(dtype)
        return c_t.unsqueeze(0).unsqueeze(0), s_t.unsqueeze(0).unsqueeze(0)


def apply_fat_complex_rope(
    z_re: Tensor,
    z_im: Tensor,
    cos_4d: Tensor,
    sin_4d: Tensor,
) -> tuple[Tensor, Tensor]:
    """Rotate `(z_re, z_im)` by `e^{i * theta}` in native dtype (`0` forbidden ops)."""
    return z_re * cos_4d - z_im * sin_4d, z_re * sin_4d + z_im * cos_4d


class FatInt8PhaseReadIn(nn.Module):
    """Lossless `int8` $S^1$ equatorial phase read-in lifted in 1 fat GEMM `(B*T, 2*P) -> (B*T, 2*d_c)`."""

    def __init__(
        self,
        complex_dim: int,
        num_phases: int = FAT_QUANTUM_DEFAULT_NUM_PHASES,
        vocab_size: int = FAT_QUANTUM_PADDED_VOCAB_SIZE,
        bos_token_id: int = FAT_QUANTUM_BOS_TOKEN_ID,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        self.complex_dim = int(complex_dim)
        self.num_phases = int(num_phases)
        self.vocab_size = int(vocab_size)
        self.bos_token_id = int(bos_token_id)
        self.phase_scale = 1.0 / math.sqrt(float(max(1, self.num_phases)))
        self.phase_table = Int8EquatorialPhaseTable(vocab_size=self.vocab_size, num_phases=self.num_phases)
        self.lift_proj = PackedComplexLinear(
            self.num_phases, self.complex_dim, zero_init=False, bfloat16_weights=bfloat16_weights
        )
        with torch.no_grad():
            u_re, u_im = _init_complex_unitary_pair(self.complex_dim, self.num_phases, scale=1.0)
            self.lift_proj.weight_re.copy_(u_re.to(self.lift_proj.weight_re.dtype))
            self.lift_proj.weight_im.copy_(u_im.to(self.lift_proj.weight_im.dtype))

        self.smear_ch = min(16, 2 * self.complex_dim)
        self.smear_gate = nn.Linear(self.smear_ch, 1, bias=False)
        with torch.no_grad():
            self.smear_gate.weight.zero_()
        if bfloat16_weights:
            self.smear_gate.to(dtype=torch.bfloat16)
        self.smear_lambda = nn.Parameter(torch.tensor(FAT_QUANTUM_SMEAR_INIT, dtype=torch.float32))

    def forward(
        self,
        idx: Tensor,
        apply_smear: bool = True,
        doc_ids: Tensor | None = None,
    ) -> Tensor:
        """Map token IDs `(B, T)` -> contiguous `(B, T, 2*d_c)` `bfloat16` quantum state."""
        out_dt = torch.bfloat16 if (idx.is_cuda and (self.lift_proj.weight_re.dtype == torch.bfloat16 or torch.is_autocast_enabled())) else self.lift_proj.weight_re.dtype
        phi_ste = self.phase_table(idx)
        c_ph = torch.cos(phi_ste) * self.phase_scale
        s_ph = torch.sin(phi_ste) * self.phase_scale
        cs = torch.cat((c_ph, s_ph), dim=-1).to(dtype=out_dt)
        x_ri = self.lift_proj(cs)
        if apply_smear and idx.size(1) > 1:
            gate_in = x_ri[:, 1:, : self.smear_ch]
            g_raw = self.smear_gate(gate_in.to(self.smear_gate.weight.dtype)).float()
            g_rat = self.smear_lambda.float() * rational_sigmoid_01(g_raw)
            if doc_ids is not None:
                same_doc = (doc_ids[:, 1:] == doc_ids[:, :-1]).unsqueeze(-1).float()
                g_rat = g_rat * same_doc
            else:
                not_bos = (idx[:, 1:] != self.bos_token_id).unsqueeze(-1).float()
                g_rat = g_rat * not_bos
            g_cast = g_rat.to(dtype=x_ri.dtype)
            x_ri = torch.cat((x_ri[:, :1], x_ri[:, 1:] + g_cast * x_ri[:, :-1]), dim=1)
        return complex_rms_norm(x_ri)

    def materialize_int8_vocab_basis(self, dtype: torch.dtype) -> Tensor:
        """Materialize full `50,304 x 2*d_c` basis from `int8` phases in 1 fat GEMM (`< 0.3 ms`)."""
        phi_all = self.phase_table.phase_fp32
        q = ((torch.round(phi_all * (128.0 / math.pi)).to(torch.int64) + 128) & 255) - 128
        phi_q = q.to(torch.float32) * (math.pi / 128.0)
        phi_ste = phi_q.detach() + (phi_all - phi_all.detach())
        cs = torch.cat((torch.cos(phi_ste) * self.phase_scale, torch.sin(phi_ste) * self.phase_scale), dim=-1).to(dtype)
        return self.lift_proj(cs)


class FatBlockUnitaryEntangler(nn.Module):
    """Tensor-Core-native 2-stage complex block-unitary register entangler via batched `torch.bmm`."""

    def __init__(
        self,
        complex_dim: int,
        num_registers: int = 4,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        self.complex_dim = int(complex_dim)
        self.num_registers = int(num_registers)
        if self.complex_dim % self.num_registers != 0:
            raise ValueError(f"complex_dim ({complex_dim}) must be divisible by num_registers ({num_registers})")
        self.d_sub = self.complex_dim // self.num_registers
        self.roll_shift = max(1, self.d_sub // 2)
        w_dt = torch.bfloat16 if bfloat16_weights else torch.float32

        u1_re_list, u1_im_list, u2_re_list, u2_im_list = [], [], [], []
        for _ in range(self.num_registers):
            r1, i1 = _init_complex_unitary_pair(self.d_sub, self.d_sub, scale=1.0)
            r2, i2 = _init_complex_unitary_pair(self.d_sub, self.d_sub, scale=1.0)
            u1_re_list.append(r1)
            u1_im_list.append(i1)
            u2_re_list.append(r2)
            u2_im_list.append(i2)
        self.u_even_re = nn.Parameter(torch.stack(u1_re_list, dim=0).to(w_dt))
        self.u_even_im = nn.Parameter(torch.stack(u1_im_list, dim=0).to(w_dt))
        self.u_odd_re = nn.Parameter(torch.stack(u2_re_list, dim=0).to(w_dt))
        self.u_odd_im = nn.Parameter(torch.stack(u2_im_list, dim=0).to(w_dt))
        self.entangle_gate_raw = nn.Parameter(torch.full((self.num_registers,), FAT_QUANTUM_ENTANGLER_GATE_INIT, dtype=torch.float32))

    def _apply_batched_unitary(self, x_re: Tensor, x_im: Tensor, u_re: Tensor, u_im: Tensor) -> tuple[Tensor, Tensor]:
        """Execute batched complex `(M, N, d_sub) @ (M, d_sub, d_sub)` as 1 real-block `torch.bmm`."""
        n_tok = x_re.size(0)
        m_reg = self.num_registers
        d_sub = self.d_sub
        dt = x_re.dtype
        ur = u_re if u_re.dtype == dt else u_re.to(dt)
        ui = u_im if u_im.dtype == dt else u_im.to(dt)
        # Assemble (M, 2*d_sub, 2*d_sub): [[U_re^T, U_im^T], [-U_im^T, U_re^T]] for right-multiply
        w_left = torch.cat((ur.transpose(-1, -2), -ui.transpose(-1, -2)), dim=1)
        w_right = torch.cat((ui.transpose(-1, -2), ur.transpose(-1, -2)), dim=1)
        w_bmm = torch.cat((w_left, w_right), dim=2)
        xr_m = x_re.view(n_tok, m_reg, d_sub).transpose(0, 1)
        xi_m = x_im.view(n_tok, m_reg, d_sub).transpose(0, 1)
        x_cat = torch.cat((xr_m, xi_m), dim=-1)
        y_cat = torch.bmm(x_cat, w_bmm).transpose(0, 1)
        yr, yi = y_cat.chunk(2, dim=-1)
        return yr.reshape(n_tok, self.complex_dim), yi.reshape(n_tok, self.complex_dim)

    def forward(self, x_ri: Tensor) -> Tensor:
        """Apply 2-stage complex block-unitary register mixing with rational residual gate."""
        bsz, seq_t, _ = x_ri.shape
        h_ri = complex_rms_norm(x_ri).reshape(bsz * seq_t, 2 * self.complex_dim)
        h_re, h_im = h_ri.chunk(2, dim=-1)

        y1_re, y1_im = self._apply_batched_unitary(h_re, h_im, self.u_even_re, self.u_even_im)
        r_re = torch.roll(y1_re, shifts=self.roll_shift, dims=-1)
        r_im = torch.roll(y1_im, shifts=self.roll_shift, dims=-1)
        y2_re, y2_im = self._apply_batched_unitary(r_re, r_im, self.u_odd_re, self.u_odd_im)
        u_re = torch.roll(y2_re, shifts=-self.roll_shift, dims=-1)
        u_im = torch.roll(y2_im, shifts=-self.roll_shift, dims=-1)

        gate = rational_gate_sq(self.entangle_gate_raw.float()).view(1, 1, self.num_registers, 1).to(x_ri.dtype)
        u_re_4d = (u_re.view(bsz, seq_t, self.num_registers, self.d_sub) * gate).reshape(bsz, seq_t, self.complex_dim)
        u_im_4d = (u_im.view(bsz, seq_t, self.num_registers, self.d_sub) * gate).reshape(bsz, seq_t, self.complex_dim)
        return x_ri + torch.cat((u_re_4d, u_im_4d), dim=-1)


class FatRationalChannelMLP(nn.Module):
    """Wide `4x` rational-gated channel MLP compiling into 2 fat GEMMs + 1 fused epilogue (`0` forbidden ops)."""

    def __init__(
        self,
        real_dim: int,
        mlp_expansion: float = 4.0,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        self.real_dim = int(real_dim)
        raw_hid = int(round(float(real_dim) * float(mlp_expansion)))
        self.hidden_dim = max(128, ((raw_hid + 127) // 128) * 128)
        self.fc1 = nn.Linear(self.real_dim, self.hidden_dim, bias=False)
        self.fc2 = nn.Linear(self.hidden_dim, self.real_dim, bias=False)
        std = 0.5 / math.sqrt(float(max(1, self.real_dim)))
        bound = FAT_QUANTUM_UNIFORM_SQRT3 * std
        with torch.no_grad():
            self.fc1.weight.uniform_(-bound, bound)
            self.fc2.weight.zero_()
        if bfloat16_weights:
            self.fc1.to(dtype=torch.bfloat16)
            self.fc2.to(dtype=torch.bfloat16)

    def forward(self, x_ri: Tensor) -> Tensor:
        """Execute `fc2((0.5 * (u + sqrt(u^2 + eps)))^2)` in native dtype (`0` forbidden ops)."""
        h = complex_rms_norm(x_ri)
        u = self.fc1(h)
        pos = 0.5 * (u + torch.sqrt(u * u + FAT_QUANTUM_MLP_RAMP_EPS_SQ))
        act = (pos * pos).to(dtype=x_ri.dtype)
        return self.fc2(act)


class FatInt8PhaseVEBank(nn.Module):
    """Lossless `int8` $S^1$ equatorial Value Embedding bank lifted in 1 fat GEMM `(B*T, 2*P_ve) -> (B*T, 2*d_c)`."""

    def __init__(
        self,
        complex_dim: int,
        num_phases: int = FAT_QUANTUM_VE_NUM_PHASES,
        vocab_size: int = FAT_QUANTUM_PADDED_VOCAB_SIZE,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        self.complex_dim = int(complex_dim)
        self.num_phases = int(num_phases)
        self.phase_scale = 1.0 / math.sqrt(float(max(1, self.num_phases)))
        self.phase_table = Int8EquatorialPhaseTable(vocab_size=int(vocab_size), num_phases=self.num_phases)
        self.lift_proj = PackedComplexLinear(
            self.num_phases, self.complex_dim, zero_init=False, bfloat16_weights=bfloat16_weights
        )

    def forward(self, idx: Tensor) -> Tensor:
        """Return contiguous `(B, T, 2*d_c)` `bfloat16` value-embedding quantum state."""
        out_dt = torch.bfloat16 if (idx.is_cuda and (self.lift_proj.weight_re.dtype == torch.bfloat16 or torch.is_autocast_enabled())) else self.lift_proj.weight_re.dtype
        phi = self.phase_table(idx)
        cs = torch.cat((torch.cos(phi) * self.phase_scale, torch.sin(phi) * self.phase_scale), dim=-1).to(out_dt)
        return self.lift_proj(cs)


class FatSU2GeodesicInjector(nn.Module):
    """Contiguous `(B, T, 2*d_c)` $SU(2)$ geodesic Prelude injector for `K = 3` looped core."""

    def __init__(
        self,
        complex_dim: int,
        max_loops: int = 4,
        bfloat16_weights: bool = True,
    ) -> None:
        super().__init__()
        self.complex_dim = int(complex_dim)
        self.max_loops = max(1, int(max_loops))
        self.proj = PackedComplexLinear(self.complex_dim, self.complex_dim, zero_init=False, bfloat16_weights=bfloat16_weights)
        with torch.no_grad():
            u_re, u_im = _init_complex_unitary_pair(self.complex_dim, self.complex_dim, scale=1.0)
            self.proj.weight_re.copy_(u_re.to(self.proj.weight_re.dtype))
            self.proj.weight_im.copy_(u_im.to(self.proj.weight_im.dtype))
        self.gamma_raw = nn.Parameter(torch.full((self.max_loops,), FAT_QUANTUM_INJECT_RAW_INIT, dtype=torch.float32))

    def forward(self, x_cur: Tensor, x_pre: Tensor, loop_idx: int) -> Tensor:
        """Blend `cos(gamma) * x_cur + sin(gamma) * U_inj(x_pre)` preserving state norm."""
        idx = min(max(0, int(loop_idx)), self.max_loops - 1)
        g_f = self.gamma_raw[idx].float()
        angle = FAT_QUANTUM_INJECT_MAX_ANGLE * (g_f * g_f / (1.0 + g_f * g_f))
        c_ang = torch.cos(angle).to(dtype=x_cur.dtype)
        s_ang = torch.sin(angle).to(dtype=x_cur.dtype)
        u_pre = complex_rms_norm(self.proj(complex_rms_norm(x_pre)))
        blended = c_ang * complex_rms_norm(x_cur) + s_ang * u_pre
        return complex_rms_norm(blended)


class FatLoopStepPhaseConditioner(nn.Module):
    """Zero-FLOP `int8`-safe diagonal unitary phase rotation `e^{i phi_k}` per loop step."""

    def __init__(self, max_loops: int, complex_dim: int) -> None:
        super().__init__()
        self.max_loops = max(1, int(max_loops))
        self.complex_dim = int(complex_dim)
        self.phase_table = Int8EquatorialPhaseTable(vocab_size=self.max_loops, num_phases=self.complex_dim)
        self.register_buffer("_slot_idx", torch.arange(self.max_loops, dtype=torch.long), persistent=False)
        with torch.no_grad():
            nn.init.normal_(self.phase_table.phase_fp32, mean=0.0, std=FAT_QUANTUM_STEP_PHASE_INIT_STD)
            self.phase_table.wrap_phases_()

    def forward(self, x_ri: Tensor, loop_idx: int) -> Tensor:
        """Multiply `(B, T, 2*d_c)` by diagonal `e^{i phi_k}` (`0` forbidden ops)."""
        idx = min(max(0, int(loop_idx)), self.max_loops - 1)
        phi = self.phase_table(self._slot_idx[idx : idx + 1]).view(1, 1, self.complex_dim)
        c_ph = torch.cos(phi).to(dtype=x_ri.dtype)
        s_ph = torch.sin(phi).to(dtype=x_ri.dtype)
        xr, xi = x_ri.chunk(2, dim=-1)
        return torch.cat((xr * c_ph - xi * s_ph, xr * s_ph + xi * c_ph), dim=-1)


class FatTimestepPhaseConditioner(nn.Module):
    """Exact diagonal unitary phase rotation `e^{i t * scale * omega}` (identity at `t = 0`)."""

    def __init__(self, complex_dim: int) -> None:
        super().__init__()
        self.complex_dim = int(complex_dim)
        log_min = math.log(FAT_QUANTUM_TIME_FREQ_MIN)
        log_span = math.log(FAT_QUANTUM_TIME_FREQ_MAX) - log_min
        denom = max(1, self.complex_dim - 1)
        freqs = torch.tensor(
            [2.0 * math.pi * math.exp(log_min + (log_span * float(i)) / float(denom)) for i in range(self.complex_dim)],
            dtype=torch.float32,
        )
        self.time_omega = nn.Parameter(freqs)
        self.time_scale = nn.Parameter(torch.tensor(FAT_QUANTUM_TIME_SCALE_INIT, dtype=torch.float32))

    def forward(self, x_ri: Tensor, t_steps: Tensor | None) -> Tensor:
        """Rotate `(B, T, 2*d_c)` by `t_steps: (B, T)` (exact identity when `t_steps` is `None` or `0`)."""
        if t_steps is None:
            return x_ri
        theta = t_steps.float().unsqueeze(-1) * (self.time_scale.float() * self.time_omega.float()).view(1, 1, self.complex_dim)
        c_th = torch.cos(theta).to(dtype=x_ri.dtype)
        s_th = torch.sin(theta).to(dtype=x_ri.dtype)
        xr, xi = x_ri.chunk(2, dim=-1)
        return torch.cat((xr * c_th - xi * s_th, xr * s_th + xi * c_th), dim=-1)


# ==============================================================================
# 128-Aligned 50,304-Column Fused Masked Softcap CE Triton Kernel & Readout
# ==============================================================================
if HAS_TRITON:

    @triton.jit
    def _fused_aligned_masked_ce_inplace_kernel(
        raw_ptr,
        bias_ptr,
        target_ptr,
        weight_ptr,
        loss_ptr,
        inv_denom_ptr,
        stride_row,
        padded_vocab: int,
        valid_vocab: int,
        softcap: float,
        HAS_BIAS: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        HAS_WEIGHTS: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Fused in-place 50,304-aligned masked (+bias, +softcap) CE + backward gradient kernel."""
        row_idx = tl.program_id(0)
        row_ptr = raw_ptr + row_idx * stride_row
        y_t = tl.load(target_ptr + row_idx)
        row_w = tl.load(weight_ptr + row_idx).to(tl.float32) if HAS_WEIGHTS else 1.0
        is_valid_row = (y_t >= 0) & (y_t < valid_vocab) & (row_w > 0.0)
        inv_denom = tl.load(inv_denom_ptr).to(tl.float32)
        eff_scale = tl.where(is_valid_row, row_w * inv_denom, 0.0)

        if not is_valid_row:
            tl.store(loss_ptr + row_idx, 0.0)
            for v_off in range(0, padded_vocab, BLOCK_V):
                cols = v_off + tl.arange(0, BLOCK_V)
                tl.store(row_ptr + cols, 0.0, mask=cols < padded_vocab)
            return

        inv_sc = 1.0 / softcap if HAS_SOFTCAP else 1.0
        m_i = -float("inf")
        d_i = 0.0
        for v_off in range(0, valid_vocab, BLOCK_V):
            cols = v_off + tl.arange(0, BLOCK_V)
            mask = cols < valid_vocab
            x_val = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                x_val = x_val + tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                u = x_val * inv_sc
                abs_u = tl.abs(u)
                exp_m2u = tl.exp(-2.0 * abs_u)
                tanh_u = tl.where(u >= 0.0, 1.0, -1.0) * (1.0 - exp_m2u) / (1.0 + exp_m2u)
                z = tl.where(mask, softcap * tanh_u, -float("inf"))
            else:
                z = tl.where(mask, x_val, -float("inf"))
            block_max = tl.max(z, axis=0)
            m_new = tl.maximum(m_i, block_max)
            d_i = d_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(z - m_new), axis=0)
            m_i = m_new

        lse = m_i + tl.log(d_i)
        raw_y = tl.load(row_ptr + y_t).to(tl.float32)
        if HAS_BIAS:
            raw_y = raw_y + tl.load(bias_ptr + y_t).to(tl.float32)
        if HAS_SOFTCAP:
            u_y = raw_y * inv_sc
            abs_uy = tl.abs(u_y)
            exp_m2uy = tl.exp(-2.0 * abs_uy)
            tanh_uy = tl.where(u_y >= 0.0, 1.0, -1.0) * (1.0 - exp_m2uy) / (1.0 + exp_m2uy)
            z_y = softcap * tanh_uy
        else:
            z_y = raw_y
        tl.store(loss_ptr + row_idx, (lse - z_y) * eff_scale)

        for v_off in range(0, padded_vocab, BLOCK_V):
            cols = v_off + tl.arange(0, BLOCK_V)
            in_pad = cols < padded_vocab
            in_val = cols < valid_vocab
            x_val = tl.load(row_ptr + cols, mask=in_val, other=0.0).to(tl.float32)
            if HAS_BIAS:
                x_val = x_val + tl.load(bias_ptr + cols, mask=in_val, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                u = x_val * inv_sc
                abs_u = tl.abs(u)
                exp_m2u = tl.exp(-2.0 * abs_u)
                tanh_u = tl.where(u >= 0.0, 1.0, -1.0) * (1.0 - exp_m2u) / (1.0 + exp_m2u)
                z = softcap * tanh_u
                jac = 1.0 - tanh_u * tanh_u
            else:
                z = x_val
                jac = 1.0
            prob = tl.where(in_val, tl.exp(z - lse), 0.0)
            is_tgt = tl.where(cols == y_t, 1.0, 0.0)
            grad = tl.where(in_val, (prob - is_tgt) * jac * eff_scale, 0.0)
            tl.store(row_ptr + cols, grad, mask=in_pad)


def _eager_aligned_masked_ce_chunk(
    raw: Tensor,
    bias_work: Tensor | None,
    yc: Tensor,
    wc: Tensor | None,
    inv_denom: Tensor,
    valid_vocab: int,
    softcap: float,
) -> tuple[Tensor, Tensor]:
    """Exact PyTorch fallback matching `_fused_aligned_masked_ce_inplace_kernel` (`<= 8` args)."""
    logits_f = raw.float()
    if bias_work is not None:
        logits_f = logits_f + bias_work.float().unsqueeze(0)
    if softcap > 0.0:
        u = torch.tanh(logits_f / softcap)
        z = u * softcap
        jac = 1.0 - u * u
    else:
        z = logits_f
        jac = None

    v_pad = z.size(1)
    if valid_vocab < v_pad:
        col_valid = torch.arange(v_pad, device=z.device) < valid_vocab
        z_masked = torch.where(col_valid.unsqueeze(0), z, z.new_full((), -float("inf")))
    else:
        col_valid = None
        z_masked = z

    valid_row = (yc >= 0) & (yc < valid_vocab)
    row_w = wc.float() if wc is not None else torch.ones_like(yc, dtype=torch.float32)
    eff_w = torch.where(valid_row, row_w, row_w.new_zeros(())) * inv_denom
    yc_safe = torch.where(valid_row, yc, yc.new_zeros(()))

    lse = torch.logsumexp(z_masked, dim=-1, keepdim=True)
    tgt_z = z_masked.gather(1, yc_safe.unsqueeze(1))
    loss_c = ((lse - tgt_z).squeeze(1) * eff_w).sum()

    probs = torch.exp(z_masked - lse)
    if col_valid is not None:
        probs = torch.where(col_valid.unsqueeze(0), probs, probs.new_zeros(()))
    probs.scatter_add_(1, yc_safe.unsqueeze(1), -torch.ones_like(tgt_z))
    if jac is not None:
        probs = probs * jac
    grad_raw = (probs * eff_w.unsqueeze(1)).to(dtype=raw.dtype)
    return loss_c, grad_raw


def _fp8_chunk_mm(xc: Tensor, w_q_t: Tensor, sc_w: Tensor, out_dtype: torch.dtype) -> Tensor:
    """Execute `128`-aligned FP8 `torch._scaled_mm` for a `(c_len, d) @ (d, 50304)` chunk."""
    sc_x = torch.maximum(xc.abs().amax().float() / FAT_QUANTUM_FP8_MAX_VAL, sc_w.new_tensor(FAT_QUANTUM_FP8_SCALE_FLOOR))
    x_q = (xc / sc_x).to(torch.float8_e4m3fn)
    return torch._scaled_mm(x_q, w_q_t, scale_a=sc_x, scale_b=sc_w, out_dtype=out_dtype)


class _FusedAlignedVocabCEFn(torch.autograd.Function):
    """Rule-9 single-pass `128`-aligned `50,304`-column masked CE (`1` chunk loop, `<= 4` saved, `0` `.item()`)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x_3d: Tensor,
        w_vocab: Tensor,
        unigram_bias: Tensor | None,
        targets: Tensor,
        token_weights: Tensor | None,
        meta: tuple[int, float, int, bool, bool],
    ) -> Tensor:
        valid_vocab, softcap, chunk_tokens, use_triton_ce, use_fp8 = meta
        with torch.no_grad():
            orig_shape = x_3d.shape
            d_model = x_3d.size(-1)
            x_flat = x_3d.reshape(-1, d_model)
            y_flat = targets.reshape(-1).long()
            w_flat = token_weights.reshape(-1).float() if token_weights is not None else None
            n_tok = x_flat.size(0)
            chunk_sz = max(1, min(int(chunk_tokens), n_tok))

            work_dt = (
                torch.bfloat16
                if (x_flat.is_cuda and (x_flat.dtype == torch.bfloat16 or torch.is_autocast_enabled()))
                else x_flat.dtype
            )
            x_work = x_flat if x_flat.dtype == work_dt else x_flat.to(work_dt)
            w_work = w_vocab if w_vocab.dtype == work_dt else w_vocab.to(work_dt)
            bias_work = unigram_bias.float().contiguous() if unigram_bias is not None else None

            valid_mask = (y_flat >= 0) & (y_flat < valid_vocab)
            if w_flat is not None:
                denom_t = torch.where(valid_mask, w_flat, w_flat.new_zeros(())).sum()
            else:
                denom_t = valid_mask.float().sum()
            inv_denom = 1.0 / torch.maximum(denom_t, denom_t.new_tensor(1.0))

            need_dx = bool(ctx.needs_input_grad[0])
            need_dw = bool(ctx.needs_input_grad[1])
            need_db = bool(unigram_bias is not None and ctx.needs_input_grad[2])

            dx_work = torch.empty_like(x_work) if need_dx else None
            dw_work = torch.zeros_like(w_work) if need_dw else None
            db_work = torch.zeros((w_work.size(0),), device=x_flat.device, dtype=torch.float32) if need_db else None
            total_loss = torch.zeros((), device=x_flat.device, dtype=torch.float32)

            v_pad = w_work.size(0)
            can_fp8 = bool(
                use_fp8
                and x_flat.is_cuda
                and work_dt == torch.bfloat16
                and (v_pad % 16 == 0)
                and (d_model % 16 == 0)
            )
            w_q_t: Tensor | None = None
            sc_w: Tensor | None = None
            if can_fp8:
                sc_w = torch.maximum(
                    w_work.abs().amax().float() / FAT_QUANTUM_FP8_MAX_VAL,
                    inv_denom.new_tensor(FAT_QUANTUM_FP8_SCALE_FLOOR),
                )
                w_q_t = (w_work / sc_w).to(torch.float8_e4m3fn).t()

            dispatch_active = torch._C._len_torch_dispatch_stack() > 0
            triton_ok = bool(HAS_TRITON and x_flat.is_cuda and use_triton_ce and not dispatch_active)
            row_losses = torch.empty((chunk_sz,), device=x_flat.device, dtype=torch.float32) if triton_ok else None
            raw_buf = torch.empty((chunk_sz, v_pad), device=x_flat.device, dtype=work_dt)
            w_t = w_work.t()

            for start in range(0, n_tok, chunk_sz):
                end = min(start + chunk_sz, n_tok)
                c_len = end - start
                xc = x_work[start:end]
                yc = y_flat[start:end]
                wc = w_flat[start:end] if w_flat is not None else None
                raw = raw_buf[:c_len]

                if can_fp8 and w_q_t is not None and sc_w is not None and (c_len % 16 == 0):
                    raw.copy_(_fp8_chunk_mm(xc, w_q_t, sc_w, work_dt))
                else:
                    torch.mm(xc, w_t, out=raw)

                if triton_ok and row_losses is not None:
                    r_loss = row_losses[:c_len]
                    b_ptr = bias_work if bias_work is not None else raw
                    w_ptr = wc if wc is not None else r_loss
                    _fused_aligned_masked_ce_inplace_kernel[(c_len,)](
                        raw, b_ptr, yc, w_ptr, r_loss, inv_denom,
                        raw.stride(0), v_pad, int(valid_vocab), float(softcap),
                        HAS_BIAS=(bias_work is not None),
                        HAS_SOFTCAP=(float(softcap) > 0.0),
                        HAS_WEIGHTS=(wc is not None),
                        BLOCK_V=FAT_QUANTUM_TRITON_CE_BLOCK_V,
                        num_warps=8,
                    )
                    total_loss.add_(r_loss.sum())
                    grad_raw = raw
                else:
                    c_loss, grad_raw = _eager_aligned_masked_ce_chunk(
                        raw, bias_work, yc, wc, inv_denom, int(valid_vocab), float(softcap)
                    )
                    total_loss.add_(c_loss)

                if need_dx and dx_work is not None:
                    torch.mm(grad_raw, w_work, out=dx_work[start:end])
                if need_dw and dw_work is not None:
                    dw_work.addmm_(grad_raw.t(), xc)
                if need_db and db_work is not None:
                    db_work.add_(grad_raw.sum(dim=0, dtype=torch.float32))

            dx_s = dx_work.to(x_3d.dtype).view(orig_shape) if dx_work is not None else x_flat.new_empty(0)
            dw_s = dw_work.to(w_vocab.dtype) if dw_work is not None else w_vocab.new_empty(0)
            db_s = db_work.to(unigram_bias.dtype) if (db_work is not None and unigram_bias is not None) else x_flat.new_empty(0)
            ctx.save_for_backward(dx_s, dw_s, db_s)
            ctx.needs_flags = (need_dx, need_dw, need_db)
            return total_loss

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:  # type: ignore[override]
        dx_s, dw_s, db_s = ctx.saved_tensors
        need_dx, need_dw, need_db = ctx.needs_flags
        g = grad_out.float()
        dx = (dx_s.float() * g).to(dx_s.dtype) if need_dx else None
        dw = (dw_s.float() * g).to(dw_s.dtype) if need_dw else None
        db = (db_s.float() * g).to(db_s.dtype) if need_db else None
        return dx, dw, db, None, None, None


@dataclass(frozen=True)
class FusedAlignedReadoutConfig:
    """Configuration for `FusedAlignedVocabReadout` (`<= 8` fields, Rule 2)."""

    real_dim: int
    vocab_size: int = FAT_QUANTUM_PADDED_VOCAB_SIZE
    valid_vocab_size: int = FAT_QUANTUM_VALID_VOCAB_SIZE
    softcap: float = FAT_QUANTUM_READOUT_SOFTCAP
    chunk_tokens: int = FAT_QUANTUM_READOUT_CHUNK_TOKENS
    weight_mode: ReadoutWeightMode = "untied"
    use_fp8: bool = False
    bfloat16_weights: bool = True


class FusedAlignedVocabReadout(nn.Module):
    """`128`-aligned `50,304`-column vocab readout with zero-data-peek Zipf prior & fused masked CE."""

    def __init__(self, cfg: FusedAlignedReadoutConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.real_dim = int(cfg.real_dim)
        self.vocab_size = int(cfg.vocab_size)
        self.valid_vocab_size = int(cfg.valid_vocab_size)
        self.softcap = float(cfg.softcap)
        self.chunk_tokens = int(cfg.chunk_tokens)
        self.weight_mode: ReadoutWeightMode = cfg.weight_mode
        self.use_fp8 = bool(cfg.use_fp8)
        w_dt = torch.bfloat16 if cfg.bfloat16_weights else torch.float32

        if self.weight_mode == "untied":
            self.w_vocab: nn.Parameter | None = nn.Parameter(torch.zeros((self.vocab_size, self.real_dim), dtype=w_dt))
            self.tie_proj: nn.Linear | None = None
        else:
            self.register_parameter("w_vocab", None)
            self.tie_proj = nn.Linear(self.real_dim, self.real_dim, bias=False)
            with torch.no_grad():
                nn.init.eye_(self.tie_proj.weight)
            if cfg.bfloat16_weights:
                self.tie_proj.to(dtype=torch.bfloat16)

        init_prior, _, _ = build_zero_data_bpe_rank_zipf_prior(self.valid_vocab_size)
        init_prior = (init_prior - init_prior.mean()) * FAT_QUANTUM_UNIGRAM_PRIOR_SCALE
        full_bias = torch.zeros((self.vocab_size,), dtype=torch.float32)
        full_bias[: self.valid_vocab_size] = init_prior
        self.unigram_bias = nn.Parameter(full_bias)
        self.zipf_tracker = OnlineCausalZipfTracker(
            vocab_size=self.valid_vocab_size,
            valid_vocab_size=self.valid_vocab_size,
        )
        self._eval_w_cache: Tensor | None = None

    def resolve_vocab_weight(self, read_in: FatInt8PhaseReadIn | None, dtype: torch.dtype) -> Tensor:
        """Return `(50304, real_dim)` aligned vocab projection weight (untied or `int8`-tied)."""
        if self.w_vocab is not None:
            return self.w_vocab if self.w_vocab.dtype == dtype else self.w_vocab.to(dtype)
        if read_in is None or self.tie_proj is None:
            raise ValueError("int8_tied readout requires `read_in` and `tie_proj`.")
        basis = read_in.materialize_int8_vocab_basis(dtype=dtype)
        return self.tie_proj(basis)

    @torch.no_grad()
    def prepare_eval_cache(self, read_in: FatInt8PhaseReadIn | None = None) -> None:
        """Pre-materialize tied vocab matrix once before a `10.49M`-token validation pass."""
        dt = torch.bfloat16 if self.unigram_bias.is_cuda else torch.float32
        self._eval_w_cache = self.resolve_vocab_weight(read_in, dtype=dt).detach()

    def clear_eval_cache(self) -> None:
        self._eval_w_cache = None

    @torch.no_grad()
    def update_zipf_from_targets_(self, targets: Tensor) -> None:
        """Update zero-data-peek online causal Zipf tracker strictly after optimizer step."""
        self.zipf_tracker.update_from_training_batch_(targets)

    def forward_loss(
        self,
        h_3d: Tensor,
        targets: Tensor,
        read_in: FatInt8PhaseReadIn | None = None,
        token_weights: Tensor | None = None,
        use_triton_ce: bool = True,
    ) -> Tensor:
        """Compute `128`-aligned masked CE loss with `0` `.item()` syncs (`<= 8` args)."""
        work_dt = torch.bfloat16 if (h_3d.is_cuda and (h_3d.dtype == torch.bfloat16 or torch.is_autocast_enabled())) else h_3d.dtype
        w_eff = self.resolve_vocab_weight(read_in, dtype=work_dt)
        meta = (self.valid_vocab_size, self.softcap, self.chunk_tokens, bool(use_triton_ce), self.use_fp8)
        return _FusedAlignedVocabCEFn.apply(h_3d, w_eff, self.unigram_bias, targets, token_weights, meta)  # type: ignore[return-value]

    def compute_valid_logits(
        self,
        h_3d: Tensor,
        read_in: FatInt8PhaseReadIn | None = None,
    ) -> Tensor:
        """Compute full valid-vocab `(..., 50257)` logits (for decoding / small unit tests)."""
        work_dt = torch.bfloat16 if (h_3d.is_cuda and (h_3d.dtype == torch.bfloat16 or torch.is_autocast_enabled())) else h_3d.dtype
        w_eff = self._eval_w_cache if (not self.training and self._eval_w_cache is not None) else self.resolve_vocab_weight(read_in, dtype=work_dt)
        raw_full = F.linear(h_3d.to(w_eff.dtype), w_eff)
        logits = raw_full[..., : self.valid_vocab_size].float() + self.unigram_bias[: self.valid_vocab_size].float()
        if self.softcap > 0.0:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits

    @torch.no_grad()
    def eval_chunked_loss_top1(
        self,
        h_3d: Tensor,
        targets: Tensor,
        read_in: FatInt8PhaseReadIn | None = None,
        chunk_tokens: int | None = None,
    ) -> tuple[float, float, int]:
        """Evaluate exact `(sum_nll, sum_top1_hits, num_tokens)` using `128`-aligned GEMMs."""
        work_dt = torch.bfloat16 if h_3d.is_cuda else torch.float32
        w_eff = self._eval_w_cache if self._eval_w_cache is not None else self.resolve_vocab_weight(read_in, dtype=work_dt)
        h_flat = h_3d.reshape(-1, self.real_dim).to(dtype=w_eff.dtype)
        y_flat = targets.reshape(-1).long()
        n_tok = h_flat.size(0)
        c_sz = max(1, min(int(chunk_tokens or self.chunk_tokens), n_tok))
        bias_v = self.unigram_bias[: self.valid_vocab_size].float()

        tot_nll = 0.0
        tot_ok = 0.0
        tot_cnt = 0
        for s0 in range(0, n_tok, c_sz):
            s1 = min(n_tok, s0 + c_sz)
            raw = torch.mm(h_flat[s0:s1], w_eff.t())
            lg = raw[:, : self.valid_vocab_size].float() + bias_v
            if self.softcap > 0.0:
                lg = self.softcap * torch.tanh(lg / self.softcap)
            yc = y_flat[s0:s1]
            valid = (yc >= 0) & (yc < self.valid_vocab_size)
            if not bool(valid.any()):
                continue
            lg_v = lg[valid]
            yc_v = yc[valid]
            tot_nll += float(F.cross_entropy(lg_v, yc_v, reduction="sum").item())
            tot_ok += float((lg_v.argmax(dim=-1) == yc_v).sum().item())
            tot_cnt += int(yc_v.numel())
        return tot_nll, tot_ok, tot_cnt


__all__ = [
    "FAT_QUANTUM_BOS_TOKEN_ID",
    "FAT_QUANTUM_DEFAULT_NUM_PHASES",
    "FAT_QUANTUM_MASK_TOKEN_ID",
    "FAT_QUANTUM_NORM_EPS",
    "FAT_QUANTUM_PADDED_VOCAB_SIZE",
    "FAT_QUANTUM_READOUT_CHUNK_TOKENS",
    "FAT_QUANTUM_READOUT_SOFTCAP",
    "FAT_QUANTUM_VALID_VOCAB_SIZE",
    "FatBlockUnitaryEntangler",
    "FatComplexRoPE",
    "FatInt8PhaseReadIn",
    "FatInt8PhaseVEBank",
    "FatLoopStepPhaseConditioner",
    "FatRationalChannelMLP",
    "FatSU2GeodesicInjector",
    "FatTimestepPhaseConditioner",
    "FusedAlignedReadoutConfig",
    "FusedAlignedVocabReadout",
    "PackedComplexLinear",
    "PackedComplexQKVLinear",
    "ReadoutWeightMode",
    "apply_fat_complex_rope",
    "complex_rms_norm",
    "rational_gate_sq",
    "rational_sigmoid_01",
]
