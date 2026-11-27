r"""Hardware-Native `>= 50%` BF16 MFU Quantum Speedrun Backbone (`Wave 95` / `EXPERIMENT_PLAN_115.md`).

When to Use This Building Block:
- Use `FatQuantumSpeedrunGPT` and `FatQuantumConfig` to train and evaluate high-MFU pure-quantum
  language models on Official `FineWeb` (`kjj0/fineweb10B-gpt2`, `10,485,760`-token Shard-0 Val CE,
  strict zero-data-peek Step-0 legality) across both:
  1. `topology_mode="unlooped"` (`12L`, `d_c = 512`, real width `1024`, U-Net rational skips).
  2. `topology_mode="looped"` (`Prelude(1) + Core(3)^K + Coda(1)`, `K = 3`, DeepLoop `N^{-1/2}`
     residual scaling + `FatSU2GeodesicInjector` + `FatLoopStepPhaseConditioner`).
- Supports drop-in Stage-2 DiffusionGemma `AR -> Joint AR+BD` adaptation (`forward_joint_2l`,
  `uniform_random` & `absorbing_mask` with `use_nelbo_weight=True`, `pos % L` `FatComplexRoPE`,
  identity-at-`t=0` `FatTimestepPhaseConditioner`, and KV-cached parallel block decoding).

Why It Was Built & Provenance (`EXPERIMENT_PLAN_115.md` / `Wave 95` / `Rule 6`):
- Dedicated, flag-free module leaving all 33 frozen legacy model files untouched.
- Combines `qdlblocks::fat_born_attn_fwd` (`0` Dynamo graph breaks), packed complex Tensor-Core
  GEMMs, batched complex block-unitary register entanglement, wide `4x` rational-gated channel MLP,
  lossless `int8` $S^1$ equatorial phases (`INT8_DELTA = 0.0`), and `128`-aligned `50,304`-column
  fused masked CE readout to push pure-quantum BF16 MFU from `1.72%` (Wave 91/92) to `>= 50.0%`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..kernels.fat_born_attn_custom_op import FatBornAttnConfig, FatBornAttnMode, fat_born_attn
from ..layers.fat_quantum_blocks import (
    FAT_QUANTUM_BOS_TOKEN_ID,
    FAT_QUANTUM_DEFAULT_NUM_PHASES,
    FAT_QUANTUM_MASK_TOKEN_ID,
    FAT_QUANTUM_NORM_EPS,
    FAT_QUANTUM_PADDED_VOCAB_SIZE,
    FAT_QUANTUM_READOUT_CHUNK_TOKENS,
    FAT_QUANTUM_READOUT_SOFTCAP,
    FAT_QUANTUM_ROPE_BASE,
    FAT_QUANTUM_VALID_VOCAB_SIZE,
    FatBlockUnitaryEntangler,
    FatComplexRoPE,
    FatInt8PhaseReadIn,
    FatInt8PhaseVEBank,
    FatLoopStepPhaseConditioner,
    FatRationalChannelMLP,
    FatSU2GeodesicInjector,
    FatTimestepPhaseConditioner,
    FusedAlignedReadoutConfig,
    FusedAlignedVocabReadout,
    PackedComplexLinear,
    PackedComplexQKVLinear,
    ReadoutWeightMode,
    apply_fat_complex_rope,
    complex_rms_norm,
    rational_gate_sq,
    rational_sigmoid_01,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_115.md Section 3
# ==============================================================================
FAT_QUANTUM_DEFAULT_DC: int = 512
FAT_QUANTUM_DEFAULT_NUM_HEADS: int = 8
FAT_QUANTUM_DEFAULT_NUM_LAYERS: int = 12
FAT_QUANTUM_DEFAULT_PRELUDE_LAYERS: int = 1
FAT_QUANTUM_DEFAULT_CORE_LAYERS: int = 3
FAT_QUANTUM_DEFAULT_CODA_LAYERS: int = 1
FAT_QUANTUM_DEFAULT_NUM_LOOPS: int = 3
FAT_QUANTUM_DEFAULT_ENTANGLER_REGS: int = 4
FAT_QUANTUM_DEFAULT_MLP_EXPANSION: float = 4.0
FAT_QUANTUM_DEFAULT_WINDOW_SIZE: int = 512
FAT_QUANTUM_DEFAULT_MAX_SEQ_LEN: int = 2048
FAT_QUANTUM_VAC_RAW_INIT: float = 0.25
FAT_QUANTUM_VAC_SCALE: float = 0.20
FAT_QUANTUM_XSA_RAW_INIT: float = 0.0
FAT_QUANTUM_SKIP_RAW_INIT: float = -1.5
FAT_QUANTUM_BD_T_MIN: float = 0.05
FAT_QUANTUM_BD_T_MAX: float = 0.95
FAT_QUANTUM_BD_BLOCK_SIZE: int = 16
FAT_QUANTUM_BD_NELBO_FLOOR: float = 0.05

TopologyMode = Literal["unlooped", "looped"]
DiffusionArmMode = Literal["uniform_random", "absorbing_mask"]


@dataclass(frozen=True)
class FatQuantumConfig:
    """Master configuration for `FatQuantumSpeedrunGPT` (`Wave 95` / `Plan 115`)."""

    vocab_size: int = FAT_QUANTUM_PADDED_VOCAB_SIZE
    valid_vocab_size: int = FAT_QUANTUM_VALID_VOCAB_SIZE
    bos_token_id: int = FAT_QUANTUM_BOS_TOKEN_ID
    mask_token_id: int = FAT_QUANTUM_MASK_TOKEN_ID
    complex_dim: int = FAT_QUANTUM_DEFAULT_DC
    num_heads: int = FAT_QUANTUM_DEFAULT_NUM_HEADS
    num_phases: int = FAT_QUANTUM_DEFAULT_NUM_PHASES
    num_ve_banks: int = 2
    topology_mode: TopologyMode = "unlooped"
    num_layers: int = FAT_QUANTUM_DEFAULT_NUM_LAYERS
    prelude_layers: int = FAT_QUANTUM_DEFAULT_PRELUDE_LAYERS
    core_layers: int = FAT_QUANTUM_DEFAULT_CORE_LAYERS
    coda_layers: int = FAT_QUANTUM_DEFAULT_CODA_LAYERS
    num_loops: int = FAT_QUANTUM_DEFAULT_NUM_LOOPS
    entangler_registers: int = FAT_QUANTUM_DEFAULT_ENTANGLER_REGS
    mlp_expansion: float = FAT_QUANTUM_DEFAULT_MLP_EXPANSION
    window_size: int = FAT_QUANTUM_DEFAULT_WINDOW_SIZE
    max_seq_len: int = FAT_QUANTUM_DEFAULT_MAX_SEQ_LEN
    rope_base: float = FAT_QUANTUM_ROPE_BASE
    readout_mode: ReadoutWeightMode = "untied"
    readout_softcap: float = FAT_QUANTUM_READOUT_SOFTCAP
    readout_chunk_tokens: int = FAT_QUANTUM_READOUT_CHUNK_TOKENS
    use_fp8_readout: bool = False
    bfloat16_weights: bool = True
    use_entangler: bool = True
    use_triton_attn: bool = True
    use_triton_ce: bool = True
    eps: float = FAT_QUANTUM_NORM_EPS

    def __post_init__(self) -> None:
        if self.complex_dim % self.num_heads != 0:
            raise ValueError(f"complex_dim ({self.complex_dim}) must be divisible by num_heads ({self.num_heads})")
        if self.complex_dim % self.entangler_registers != 0:
            raise ValueError(
                f"complex_dim ({self.complex_dim}) must be divisible by entangler_registers ({self.entangler_registers})"
            )
        if self.vocab_size % 128 != 0:
            raise ValueError(f"vocab_size ({self.vocab_size}) must be 128-aligned for Tensor Cores")
        if not (self.valid_vocab_size <= self.mask_token_id < self.vocab_size):
            raise ValueError(f"mask_token_id ({self.mask_token_id}) must lie in [{self.valid_vocab_size}, {self.vocab_size})")

    @property
    def real_dim(self) -> int:
        return 2 * int(self.complex_dim)

    @property
    def head_dim(self) -> int:
        return int(self.complex_dim) // int(self.num_heads)

    @property
    def effective_depth(self) -> int:
        if self.topology_mode == "looped":
            return int(self.prelude_layers + self.core_layers * self.num_loops + self.coda_layers)
        return int(self.num_layers)


@dataclass
class FatQuantumKVCache:
    """Mutable KV prefix cache for sequential AR and parallel block-diffusion decoding."""

    k_re: dict[int, Tensor] = field(default_factory=dict)
    k_im: dict[int, Tensor] = field(default_factory=dict)
    v_re: dict[int, Tensor] = field(default_factory=dict)
    v_im: dict[int, Tensor] = field(default_factory=dict)
    doc_ids: Tensor | None = None
    cached_len: int = 0


def compute_fat_doc_ids(idx: Tensor, bos_token_id: int = FAT_QUANTUM_BOS_TOKEN_ID) -> Tensor:
    """Compute `<BOS>`-delimited document IDs `(B, T)` (`int64`, `0` forbidden ops)."""
    return (idx == int(bos_token_id)).to(torch.int64).cumsum(dim=1)


def _complex_head_unit_norm(
    z_re: Tensor,
    z_im: Tensor,
    eps: float = FAT_QUANTUM_NORM_EPS,
) -> tuple[Tensor, Tensor]:
    """Normalize `(B, H, T, d_h)` complex head vectors to unit complex norm (`0` forbidden ops)."""
    nsq = z_re.float().square().sum(dim=-1, keepdim=True) + z_im.float().square().sum(dim=-1, keepdim=True)
    inv_n = torch.rsqrt(nsq + eps)
    return (z_re.float() * inv_n).to(z_re.dtype), (z_im.float() * inv_n).to(z_im.dtype)


class FatQuantumBlock(nn.Module):
    """Single hardware-native quantum block: Packed QKV + Flash Born Attn + Block-Unitary + 4x Rational MLP."""

    def __init__(
        self,
        cfg: FatQuantumConfig,
        layer_idx: int,
        window_size: int,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.complex_dim = int(cfg.complex_dim)
        self.real_dim = int(cfg.real_dim)
        self.num_heads = int(cfg.num_heads)
        self.head_dim = int(cfg.head_dim)
        self.window_size = int(window_size)
        self.eps = float(cfg.eps)
        self.use_triton_attn = bool(cfg.use_triton_attn)
        self.qk_scale = float(self.head_dim) ** 0.25

        self.block_lambdas = nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float32))
        self.sa_lambdas = nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float32))
        self.qkv_proj = PackedComplexQKVLinear(self.complex_dim, self.num_heads, bfloat16_weights=cfg.bfloat16_weights)
        self.out_proj = PackedComplexLinear(self.complex_dim, self.complex_dim, zero_init=True, bfloat16_weights=cfg.bfloat16_weights)
        self.gate_ch = min(16, self.real_dim)
        self.attn_gate = nn.Linear(self.gate_ch, self.num_heads, bias=False)
        self.ve_gate = nn.Linear(self.gate_ch, self.num_heads, bias=False)
        with torch.no_grad():
            self.attn_gate.weight.zero_()
            self.ve_gate.weight.zero_()
        if cfg.bfloat16_weights:
            self.attn_gate.to(dtype=torch.bfloat16)
            self.ve_gate.to(dtype=torch.bfloat16)
        self.vac_raw = nn.Parameter(torch.full((self.num_heads,), FAT_QUANTUM_VAC_RAW_INIT, dtype=torch.float32))
        self.xsa_raw = nn.Parameter(torch.full((self.num_heads,), FAT_QUANTUM_XSA_RAW_INIT, dtype=torch.float32))
        self.entangler: FatBlockUnitaryEntangler | None = (
            FatBlockUnitaryEntangler(self.complex_dim, cfg.entangler_registers, bfloat16_weights=cfg.bfloat16_weights)
            if cfg.use_entangler
            else None
        )
        self.mlp = FatRationalChannelMLP(self.real_dim, cfg.mlp_expansion, bfloat16_weights=cfg.bfloat16_weights)

    def _effective_vac_floor(self) -> Tensor:
        vr = self.vac_raw.float()
        return self.eps + FAT_QUANTUM_VAC_SCALE * (vr * vr / (1.0 + vr * vr))

    def forward(
        self,
        x_ri: Tensor,
        x0_ri: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        doc_ids: Tensor | None = None,
        attn_cfg: FatBornAttnConfig | None = None,
        ve_ri: Tensor | None = None,
        resid_scale: float = 1.0,
    ) -> Tensor:
        """Execute 1 pure-quantum block in contiguous `(B, T, 2*d_c)` `bfloat16` (`<= 8` args)."""
        bsz, seq_t, _ = x_ri.shape
        x = self.block_lambdas[0].to(x_ri.dtype) * x_ri + self.block_lambdas[1].to(x_ri.dtype) * x0_ri
        h = complex_rms_norm(x, eps=self.eps)

        q_re, q_im, k_re, k_im, v_re, v_im = self.qkv_proj(h)
        if ve_ri is not None:
            ve_re, ve_im = ve_ri.chunk(2, dim=-1)
            ve_re = ve_re.view(bsz, seq_t, self.num_heads, self.head_dim)
            ve_im = ve_im.view(bsz, seq_t, self.num_heads, self.head_dim)
            vg = (2.0 * rational_sigmoid_01(self.ve_gate(h[..., : self.gate_ch].to(self.ve_gate.weight.dtype)).float())).unsqueeze(-1).to(v_re.dtype)
            s0 = self.sa_lambdas[0].to(v_re.dtype)
            s1 = self.sa_lambdas[1].to(v_re.dtype)
            v_re = s0 * v_re + s1 * (ve_re * vg)
            v_im = s0 * v_im + s1 * (ve_im * vg)

        q_re = q_re.transpose(1, 2)
        q_im = q_im.transpose(1, 2)
        k_re = k_re.transpose(1, 2)
        k_im = k_im.transpose(1, 2)
        v_re = v_re.transpose(1, 2)
        v_im = v_im.transpose(1, 2)

        q_re, q_im = _complex_head_unit_norm(q_re, q_im, eps=self.eps)
        k_re, k_im = _complex_head_unit_norm(k_re, k_im, eps=self.eps)
        q_re, q_im = apply_fat_complex_rope(q_re, q_im, cos_4d, sin_4d)
        k_re, k_im = apply_fat_complex_rope(k_re, k_im, cos_4d, sin_4d)

        # Partial key offset on global AR layers (0 forbidden ops, <BOS>-isolated!)
        if self.window_size == 0 and attn_cfg is None and seq_t > 1:
            d_half = self.head_dim // 2
            kr_prev = torch.cat((k_re[:, :, :1, d_half:], k_re[:, :, :-1, d_half:]), dim=2)
            ki_prev = torch.cat((k_im[:, :, :1, d_half:], k_im[:, :, :-1, d_half:]), dim=2)
            if doc_ids is not None:
                same_d = torch.cat(
                    (doc_ids.new_zeros((bsz, 1), dtype=torch.bool), doc_ids[:, 1:] == doc_ids[:, :-1]), dim=1
                ).view(bsz, 1, seq_t, 1)
                kr_prev = torch.where(same_d, kr_prev, k_re[:, :, :, d_half:])
                ki_prev = torch.where(same_d, ki_prev, k_im[:, :, :, d_half:])
            k_re = torch.cat((k_re[..., :d_half], kr_prev), dim=-1)
            k_im = torch.cat((k_im[..., :d_half], ki_prev), dim=-1)

        q_re = q_re * self.qk_scale
        q_im = q_im * self.qk_scale
        k_re = k_re * self.qk_scale
        k_im = k_im * self.qk_scale

        eff_cfg = attn_cfg if attn_cfg is not None else FatBornAttnConfig(
            mode="pure_ar", window_size=self.window_size, eps=self.eps, use_triton=self.use_triton_attn
        )
        o_re, o_im = fat_born_attn(
            (q_re, q_im), (k_re, k_im), (v_re, v_im),
            doc_ids=doc_ids, vac_floor=self._effective_vac_floor(), cfg=eff_cfg,
        )

        # Algebraic rational XSA (carrier-orthogonal self-echo suppression, 0 tanh/sigmoid!)
        vn_re, vn_im = _complex_head_unit_norm(v_re, v_im, eps=self.eps)
        ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        xsa_a = (self.xsa_raw.float() * torch.rsqrt(1.0 + self.xsa_raw.float().square())).view(1, self.num_heads, 1, 1)
        o_re = (o_re.float() - xsa_a * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(x_ri.dtype)
        o_im = (o_im.float() - xsa_a * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(x_ri.dtype)

        # Algebraic rational per-head attention gate `2 * rational_sigmoid_01(attn_gate(h))`
        ag = (2.0 * rational_sigmoid_01(self.attn_gate(h[..., : self.gate_ch].to(self.attn_gate.weight.dtype)).float())).unsqueeze(-1).to(x_ri.dtype)
        o_re_flat = (o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, self.complex_dim)
        o_im_flat = (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, self.complex_dim)
        attn_ri = self.out_proj(torch.cat((o_re_flat, o_im_flat), dim=-1))
        x = x + (attn_ri * resid_scale if resid_scale != 1.0 else attn_ri)

        if self.entangler is not None:
            ent_out = self.entangler(x)
            x = x + (ent_out - x) * resid_scale if resid_scale != 1.0 else ent_out

        mlp_out = self.mlp(x)
        x = x + (mlp_out * resid_scale if resid_scale != 1.0 else mlp_out)
        return x

    def forward_kv_cached(
        self,
        x_ri: Tensor,
        x0_ri: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        kv_cache: FatQuantumKVCache,
        cache_meta: tuple[int, FatBornAttnMode, bool],
        ve_ri: Tensor | None = None,
    ) -> Tensor:
        """KV-cached forward pass for fast sequential AR & parallel block decoding (`<= 8` args)."""
        cache_key, mode, commit_cache = cache_meta
        bsz, seq_q, _ = x_ri.shape
        x = self.block_lambdas[0].to(x_ri.dtype) * x_ri + self.block_lambdas[1].to(x_ri.dtype) * x0_ri
        h = complex_rms_norm(x, eps=self.eps)
        q_re, q_im, k_re, k_im, v_re, v_im = self.qkv_proj(h)
        if ve_ri is not None:
            ve_re, ve_im = ve_ri.chunk(2, dim=-1)
            ve_re = ve_re.view(bsz, seq_q, self.num_heads, self.head_dim)
            ve_im = ve_im.view(bsz, seq_q, self.num_heads, self.head_dim)
            vg = (2.0 * rational_sigmoid_01(self.ve_gate(h[..., : self.gate_ch].to(self.ve_gate.weight.dtype)).float())).unsqueeze(-1).to(v_re.dtype)
            v_re = self.sa_lambdas[0].to(v_re.dtype) * v_re + self.sa_lambdas[1].to(v_re.dtype) * (ve_re * vg)
            v_im = self.sa_lambdas[0].to(v_im.dtype) * v_im + self.sa_lambdas[1].to(v_im.dtype) * (ve_im * vg)
        q_re, q_im = _complex_head_unit_norm(q_re.transpose(1, 2), q_im.transpose(1, 2), eps=self.eps)
        k_re, k_im = _complex_head_unit_norm(k_re.transpose(1, 2), k_im.transpose(1, 2), eps=self.eps)
        v_re, v_im = v_re.transpose(1, 2), v_im.transpose(1, 2)
        q_re, q_im = apply_fat_complex_rope(q_re, q_im, cos_4d, sin_4d)
        k_re, k_im = apply_fat_complex_rope(k_re, k_im, cos_4d, sin_4d)
        q_re, q_im = q_re * self.qk_scale, q_im * self.qk_scale
        k_re, k_im = k_re * self.qk_scale, k_im * self.qk_scale

        if cache_key in kv_cache.k_re and kv_cache.cached_len > 0:
            p_len = kv_cache.cached_len
            k_re_full = torch.cat((kv_cache.k_re[cache_key][:, :, :p_len], k_re), dim=2)
            k_im_full = torch.cat((kv_cache.k_im[cache_key][:, :, :p_len], k_im), dim=2)
            v_re_full = torch.cat((kv_cache.v_re[cache_key][:, :, :p_len], v_re), dim=2)
            v_im_full = torch.cat((kv_cache.v_im[cache_key][:, :, :p_len], v_im), dim=2)
        else:
            k_re_full, k_im_full, v_re_full, v_im_full = k_re, k_im, v_re, v_im

        if commit_cache:
            kv_cache.k_re[cache_key] = k_re_full
            kv_cache.k_im[cache_key] = k_im_full
            kv_cache.v_re[cache_key] = v_re_full
            kv_cache.v_im[cache_key] = v_im_full

        eff_cfg = FatBornAttnConfig(mode=mode, window_size=self.window_size, eps=self.eps, use_triton=self.use_triton_attn)
        o_re, o_im = fat_born_attn(
            (q_re, q_im), (k_re_full, k_im_full), (v_re_full, v_im_full),
            doc_ids=kv_cache.doc_ids, vac_floor=self._effective_vac_floor(), cfg=eff_cfg,
        )
        vn_re, vn_im = _complex_head_unit_norm(v_re, v_im, eps=self.eps)
        ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        xsa_a = (self.xsa_raw.float() * torch.rsqrt(1.0 + self.xsa_raw.float().square())).view(1, self.num_heads, 1, 1)
        o_re = (o_re.float() - xsa_a * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(x_ri.dtype)
        o_im = (o_im.float() - xsa_a * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(x_ri.dtype)
        ag = (2.0 * rational_sigmoid_01(self.attn_gate(h[..., : self.gate_ch].to(self.attn_gate.weight.dtype)).float())).unsqueeze(-1).to(x_ri.dtype)
        o_flat = torch.cat(
            ((o_re.transpose(1, 2) * ag).reshape(bsz, seq_q, self.complex_dim), (o_im.transpose(1, 2) * ag).reshape(bsz, seq_q, self.complex_dim)),
            dim=-1,
        )
        x = x + self.out_proj(o_flat)
        if self.entangler is not None:
            x = self.entangler(x)
        return x + self.mlp(x)


def _layer_window(layer_idx: int, total_layers: int, base_win: int) -> int:
    """Hybrid 3:1 sliding-window schedule (global `0` on layer 0, every 4th, and final layer)."""
    if base_win <= 0:
        return 0
    if layer_idx == 0 or layer_idx == total_layers - 1 or (layer_idx % 4 == 0):
        return 0
    return int(base_win)


class FatQuantumSpeedrunGPT(nn.Module):
    """Hardware-Native `>= 50%` BF16 MFU Quantum LM supporting Unlooped `12L`, Looped `K=3`, & DiffusionGemma."""

    def __init__(self, cfg: FatQuantumConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else FatQuantumConfig()
        self.complex_dim = int(self.cfg.complex_dim)
        self.real_dim = int(self.cfg.real_dim)
        self.embed_dim = self.real_dim
        self.num_layers = self.cfg.effective_depth
        self.num_heads = int(self.cfg.num_heads)
        self.bos_token_id = int(self.cfg.bos_token_id)
        self.use_fp8_head = bool(self.cfg.use_fp8_readout)

        self.read_in = FatInt8PhaseReadIn(
            complex_dim=self.complex_dim,
            num_phases=self.cfg.num_phases,
            vocab_size=self.cfg.vocab_size,
            bos_token_id=self.cfg.bos_token_id,
            bfloat16_weights=self.cfg.bfloat16_weights,
        )
        n_ve = max(0, int(self.cfg.num_ve_banks))
        self.ve_banks = nn.ModuleList(
            [
                FatInt8PhaseVEBank(
                    complex_dim=self.complex_dim,
                    vocab_size=self.cfg.vocab_size,
                    bfloat16_weights=self.cfg.bfloat16_weights,
                )
                for _ in range(n_ve)
            ]
        )
        self.rope = FatComplexRoPE(
            head_dim=self.cfg.head_dim,
            max_seq_len=max(2048, self.cfg.max_seq_len),
            base=self.cfg.rope_base,
        )
        self.time_cond = FatTimestepPhaseConditioner(self.complex_dim)

        if self.cfg.topology_mode == "looped":
            self.blocks = nn.ModuleList()
            self.prelude_blocks = nn.ModuleList(
                [FatQuantumBlock(self.cfg, i, window_size=0) for i in range(self.cfg.prelude_layers)]
            )
            self.core_blocks = nn.ModuleList(
                [
                    FatQuantumBlock(self.cfg, i, window_size=_layer_window(i, self.cfg.core_layers, self.cfg.window_size))
                    for i in range(self.cfg.core_layers)
                ]
            )
            self.coda_blocks = nn.ModuleList(
                [FatQuantumBlock(self.cfg, i, window_size=0) for i in range(self.cfg.coda_layers)]
            )
            self.loop_injector: FatSU2GeodesicInjector | None = FatSU2GeodesicInjector(
                self.complex_dim, max_loops=max(4, self.cfg.num_loops), bfloat16_weights=self.cfg.bfloat16_weights
            )
            self.loop_phase: FatLoopStepPhaseConditioner | None = FatLoopStepPhaseConditioner(
                max_loops=max(4, self.cfg.num_loops), complex_dim=self.complex_dim
            )
            self.register_parameter("skip_weights", None)
        else:
            self.blocks = nn.ModuleList(
                [
                    FatQuantumBlock(self.cfg, i, window_size=_layer_window(i, self.cfg.num_layers, self.cfg.window_size))
                    for i in range(self.cfg.num_layers)
                ]
            )
            self.prelude_blocks = nn.ModuleList()
            self.core_blocks = nn.ModuleList()
            self.coda_blocks = nn.ModuleList()
            self.loop_injector = None
            self.loop_phase = None
            n_half = self.cfg.num_layers // 2
            self.skip_weights: nn.Parameter | None = nn.Parameter(
                torch.full((max(1, n_half),), FAT_QUANTUM_SKIP_RAW_INIT, dtype=torch.float32)
            )

        self.readout = FusedAlignedVocabReadout(
            FusedAlignedReadoutConfig(
                real_dim=self.real_dim,
                vocab_size=self.cfg.vocab_size,
                valid_vocab_size=self.cfg.valid_vocab_size,
                softcap=self.cfg.readout_softcap,
                chunk_tokens=self.cfg.readout_chunk_tokens,
                weight_mode=self.cfg.readout_mode,
                use_fp8=self.cfg.use_fp8_readout,
                bfloat16_weights=self.cfg.bfloat16_weights,
            )
        )
        self._compiled_backbone_fn: Any = None
        self._compiled_joint_backbone_fn: Any = None

    def enable_compiled_backbone(self, dynamic: bool = False) -> None:
        """Compile the full AR (and joint-2L) quantum trunk with `0` Dynamo graph breaks."""
        self._compiled_backbone_fn = torch.compile(self._run_ar_trunk_eager, dynamic=dynamic)
        self._compiled_joint_backbone_fn = torch.compile(self._run_joint_trunk_eager, dynamic=dynamic)

    def _ve_for_layer(self, layer_idx: int, total_layers: int, ve_list: list[Tensor]) -> Tensor | None:
        n_ve = len(ve_list)
        if n_ve == 0:
            return None
        if layer_idx < n_ve:
            return ve_list[layer_idx]
        if layer_idx >= total_layers - n_ve:
            return ve_list[layer_idx - (total_layers - n_ve)]
        return None

    def _run_trunk_blocks(
        self,
        x_0: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        doc_ids: Tensor,
        ve_list: list[Tensor] | None = None,
        attn_cfg_override: FatBornAttnConfig | None = None,
    ) -> Tensor:
        """Run unlooped U-Net or looped `Prelude + Core^K + Coda` pure-quantum trunk."""
        x = x_0
        ves = ve_list or []
        if self.cfg.topology_mode == "looped":
            for i_p, blk in enumerate(self.prelude_blocks):
                ve_p = ves[i_p] if i_p < len(ves) else None
                x = blk(x, x_0, cos_4d, sin_4d, doc_ids=doc_ids, attn_cfg=attn_cfg_override, ve_ri=ve_p, resid_scale=1.0)
            x_pre = x
            k_loops = max(1, int(self.cfg.num_loops))
            deeploop_scale = 1.0 / math.sqrt(float(k_loops))
            for k_idx in range(k_loops):
                if k_idx > 0 and self.loop_injector is not None:
                    x = self.loop_injector(x, x_pre, k_idx)
                if self.loop_phase is not None:
                    x = self.loop_phase(x, k_idx)
                for blk in self.core_blocks:
                    x = blk(x, x_0, cos_4d, sin_4d, doc_ids=doc_ids, attn_cfg=attn_cfg_override, ve_ri=None, resid_scale=deeploop_scale)
            for i_c, blk in enumerate(self.coda_blocks):
                ve_c = ves[-(i_c + 1)] if i_c < len(ves) else None
                x = blk(x, x_0, cos_4d, sin_4d, doc_ids=doc_ids, attn_cfg=attn_cfg_override, ve_ri=ve_c, resid_scale=1.0)
            return complex_rms_norm(x, eps=self.cfg.eps)

        n_tot = len(self.blocks)
        n_half = n_tot // 2
        enc_states: list[Tensor] = []
        for idx_l, blk in enumerate(self.blocks):
            if idx_l >= n_half and enc_states and self.skip_weights is not None:
                dec_i = idx_l - n_half
                sk = rational_sigmoid_01(self.skip_weights[dec_i].float()).to(x.dtype)
                x = x + sk * enc_states.pop()
            ve_l = self._ve_for_layer(idx_l, n_tot, ves)
            x = blk(x, x_0, cos_4d, sin_4d, doc_ids=doc_ids, attn_cfg=attn_cfg_override, ve_ri=ve_l, resid_scale=1.0)
            if idx_l < n_half:
                enc_states.append(x)
        return complex_rms_norm(x, eps=self.cfg.eps)

    def _run_ar_trunk_eager(self, idx: Tensor) -> Tensor:
        """Pure-tensor causal AR quantum trunk `(B, T) -> (B, T, 2*d_c)` (`0` graph breaks)."""
        doc_ids = compute_fat_doc_ids(idx, self.bos_token_id)
        x_0 = self.read_in(idx, apply_smear=True, doc_ids=doc_ids)
        ve_list = [bank(idx) for bank in self.ve_banks]
        cos_4d, sin_4d = self.rope.get_cos_sin(idx.size(1), dtype=x_0.dtype)
        return self._run_trunk_blocks(x_0, cos_4d, sin_4d, doc_ids, ve_list=ve_list, attn_cfg_override=None)

    def _run_joint_trunk_eager(
        self,
        x0_tok: Tensor,
        zt_tok: Tensor,
        t_noisy: Tensor,
        block_size: int,
    ) -> Tensor:
        """Vectorized DiffusionGemma `[x_0 || z_t]` `2L` trunk (`0` future-block leakage)."""
        seq_l = x0_tok.size(1)
        doc_clean = compute_fat_doc_ids(x0_tok, self.bos_token_id)
        doc_2l = torch.cat((doc_clean, doc_clean), dim=1)
        h_clean = self.read_in(x0_tok, apply_smear=True, doc_ids=doc_clean)
        h_noisy = self.read_in(zt_tok, apply_smear=False, doc_ids=None)
        h_noisy = self.time_cond(h_noisy, t_noisy)
        x_0 = torch.cat((h_clean, h_noisy), dim=1)
        tok_2l = torch.cat((x0_tok, zt_tok), dim=1)
        ve_list = [bank(tok_2l) for bank in self.ve_banks]
        cos_4d, sin_4d = self.rope.get_cos_sin(2 * seq_l, dtype=x_0.dtype, base_seq_len=seq_l)
        joint_cfg = FatBornAttnConfig(
            mode="joint_2l",
            window_size=self.cfg.window_size,
            block_size=int(block_size),
            clean_mask_mode="token_causal",
            base_seq_len=seq_l,
            eps=self.cfg.eps,
            use_triton=self.cfg.use_triton_attn,
        )
        return self._run_trunk_blocks(x_0, cos_4d, sin_4d, doc_2l, ve_list=ve_list, attn_cfg_override=joint_cfg)

    def forward_features(self, idx: Tensor) -> Tensor:
        """Compute final normalized quantum trunk features `(B, T, 2*d_c)` (compiled when active)."""
        if self._compiled_backbone_fn is not None and torch._C._len_torch_dispatch_stack() == 0:
            return self._compiled_backbone_fn(idx)
        return self._run_ar_trunk_eager(idx)

    def extract_readout_features(self, idx: Tensor) -> Tensor:
        """Alias required by `evaluate_qubit_ensemble_rep64k` & `evaluate_qubit_ensemble_shard0_validation`."""
        return self.forward_features(idx)

    def forward_loss(self, idx: Tensor, targets: Tensor) -> tuple[Tensor, dict[str, Any]]:
        """Compute causal AR training loss via compiled trunk + `128`-aligned readout."""
        h = self.forward_features(idx)
        loss = self.readout.forward_loss(h, targets, read_in=self.read_in, use_triton_ce=self.cfg.use_triton_ce)
        return loss, {}

    def forward(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
        return_logits: bool = False,
    ) -> tuple[Tensor | None, Tensor | None]:
        """Standard `(logits_or_none, loss_or_none)` interface."""
        h = self.forward_features(idx)
        if targets is not None and not return_logits:
            loss = self.readout.forward_loss(h, targets, read_in=self.read_in, use_triton_ce=self.cfg.use_triton_ce)
            return None, loss
        logits = self.readout.compute_valid_logits(h, read_in=self.read_in)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1).long(), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def prepare_eval_cache(self) -> None:
        self.readout.prepare_eval_cache(read_in=self.read_in)

    @torch.no_grad()
    def eval_chunked_logits_loss_top1(
        self,
        h_read: Tensor,
        targets: Tensor,
        eval_chunk_size: int = FAT_QUANTUM_READOUT_CHUNK_TOKENS,
    ) -> tuple[float, float, int]:
        """Official `10.49M` Shard-0 & `Rep64K` chunked evaluation interface."""
        return self.readout.eval_chunked_loss_top1(h_read, targets, read_in=self.read_in, chunk_tokens=eval_chunk_size)

    @torch.no_grad()
    def update_zipf_from_step_targets_(self, targets: Tensor) -> None:
        self.readout.update_zipf_from_targets_(targets)

    @torch.no_grad()
    def export_int8_phases(self) -> dict[str, Tensor]:
        """Export all `Int8EquatorialPhaseTable` tables to lossless `int8` codes."""
        out: dict[str, Tensor] = {"read_in": self.read_in.phase_table.export_int8()}
        for i, bank in enumerate(self.ve_banks):
            out[f"ve_{i}"] = bank.phase_table.export_int8()  # type: ignore[union-attr]
        if self.loop_phase is not None:
            out["loop_phase"] = self.loop_phase.phase_table.export_int8()
        return out

    @torch.no_grad()
    def load_int8_phases_(self, codes: dict[str, Tensor]) -> None:
        """Reload exported `int8` phase codes with exact `INT8_DELTA == 0.0`."""
        self.read_in.phase_table.load_int8_(codes["read_in"])
        for i, bank in enumerate(self.ve_banks):
            k = f"ve_{i}"
            if k in codes:
                bank.phase_table.load_int8_(codes[k])  # type: ignore[union-attr]
        if self.loop_phase is not None and "loop_phase" in codes:
            self.loop_phase.phase_table.load_int8_(codes["loop_phase"])

    # ==========================================================================
    # Stage-2 DiffusionGemma Joint AR + Block-Diffusion & KV-Cached Decoding
    # ==========================================================================
    def corrupt_blocks(
        self,
        x0: Tensor,
        arm: DiffusionArmMode,
        block_size: int = FAT_QUANTUM_BD_BLOCK_SIZE,
        t_bounds: tuple[float, float] = (FAT_QUANTUM_BD_T_MIN, FAT_QUANTUM_BD_T_MAX),
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Sample per-block noise `t_tok` and corrupted tokens `z_t`, returning `(z_t, t_tok, is_corrupt)`."""
        bsz, seq_l = x0.shape
        n_blk = (seq_l + block_size - 1) // block_size
        t_lo, t_hi = float(t_bounds[0]), float(t_bounds[1])
        t_blk = torch.empty((bsz, n_blk), device=x0.device, dtype=torch.float32).uniform_(t_lo, t_hi)
        t_tok = t_blk.repeat_interleave(block_size, dim=1)[:, :seq_l]
        u = torch.rand((bsz, seq_l), device=x0.device, dtype=torch.float32)
        is_corrupt = u < t_tok
        if arm == "absorbing_mask":
            zt = torch.where(is_corrupt, torch.full_like(x0, self.cfg.mask_token_id), x0)
        else:
            rand_tok = torch.randint(0, self.cfg.valid_vocab_size, x0.shape, device=x0.device, dtype=x0.dtype)
            zt = torch.where(is_corrupt, rand_tok, x0)
        return zt, t_tok, is_corrupt

    def forward_joint_2l(
        self,
        x0: Tensor,
        y_ar: Tensor,
        arm: DiffusionArmMode = "absorbing_mask",
        block_size: int = FAT_QUANTUM_BD_BLOCK_SIZE,
        use_nelbo_weight: bool = True,
        ar_bd_weights: tuple[float, float] = (1.0, 1.0),
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Joint DiffusionGemma `[x_0 || z_t]` AR + Block-Diffusion training step (`<= 8` args)."""
        seq_l = x0.size(1)
        zt, t_tok, is_corrupt = self.corrupt_blocks(x0, arm=arm, block_size=block_size)
        if self._compiled_joint_backbone_fn is not None and torch._C._len_torch_dispatch_stack() == 0:
            h_2l = self._compiled_joint_backbone_fn(x0, zt, t_tok, int(block_size))
        else:
            h_2l = self._run_joint_trunk_eager(x0, zt, t_tok, int(block_size))
        h_ar = h_2l[:, :seq_l]
        h_bd = h_2l[:, seq_l:]

        ar_loss = self.readout.forward_loss(h_ar, y_ar, read_in=self.read_in, use_triton_ce=self.cfg.use_triton_ce)
        inv_t = 1.0 / torch.maximum(t_tok, t_tok.new_tensor(FAT_QUANTUM_BD_NELBO_FLOOR))
        if arm == "absorbing_mask":
            bd_targets = torch.where(is_corrupt, x0, torch.full_like(x0, -100))
            bd_weights = inv_t if use_nelbo_weight else torch.ones_like(t_tok)
        else:
            bd_targets = x0
            bd_weights = inv_t if use_nelbo_weight else torch.ones_like(t_tok)
        bd_loss = self.readout.forward_loss(
            h_bd, bd_targets, read_in=self.read_in, token_weights=bd_weights, use_triton_ce=self.cfg.use_triton_ce
        )
        w_ar, w_bd = float(ar_bd_weights[0]), float(ar_bd_weights[1])
        total = w_ar * ar_loss + w_bd * bd_loss
        return total, {"ar_loss": ar_loss.detach(), "bd_loss": bd_loss.detach()}

    @torch.no_grad()
    def _step_kv_cached_trunk(
        self,
        idx_chunk: Tensor,
        t_steps: Tensor | None,
        kv_cache: FatQuantumKVCache,
        mode: FatBornAttnMode,
        commit_cache: bool,
    ) -> Tensor:
        """Run trunk over `idx_chunk` using `kv_cache` for sequential AR or parallel block denoising."""
        p_len = kv_cache.cached_len
        seq_q = idx_chunk.size(1)
        chunk_docs = compute_fat_doc_ids(idx_chunk, self.bos_token_id)
        if kv_cache.doc_ids is not None and p_len > 0:
            last_doc = kv_cache.doc_ids[:, p_len - 1 : p_len]
            chunk_docs = chunk_docs + last_doc
            full_docs = torch.cat((kv_cache.doc_ids[:, :p_len], chunk_docs), dim=1)
        else:
            full_docs = chunk_docs
        prev_docs = kv_cache.doc_ids
        kv_cache.doc_ids = full_docs

        x_0 = self.read_in(idx_chunk, apply_smear=(t_steps is None and seq_q > 1), doc_ids=chunk_docs if t_steps is None else None)
        x_0 = self.time_cond(x_0, t_steps)
        ve_list = [bank(idx_chunk) for bank in self.ve_banks]
        cos_4d, sin_4d = self.rope.get_cos_sin(seq_q, dtype=x_0.dtype, offset=p_len)
        x = x_0

        if self.cfg.topology_mode == "looped":
            c_idx = 0
            for i_p, blk in enumerate(self.prelude_blocks):
                ve_p = ve_list[i_p] if i_p < len(ve_list) else None
                x = blk.forward_kv_cached(x, x_0, cos_4d, sin_4d, kv_cache, (c_idx, mode, commit_cache), ve_ri=ve_p)
                c_idx += 1
            x_pre = x
            for k_idx in range(max(1, int(self.cfg.num_loops))):
                if k_idx > 0 and self.loop_injector is not None:
                    x = self.loop_injector(x, x_pre, k_idx)
                if self.loop_phase is not None:
                    x = self.loop_phase(x, k_idx)
                for blk in self.core_blocks:
                    x = blk.forward_kv_cached(x, x_0, cos_4d, sin_4d, kv_cache, (c_idx, mode, commit_cache), ve_ri=None)
                    c_idx += 1
            for i_c, blk in enumerate(self.coda_blocks):
                ve_c = ve_list[-(i_c + 1)] if i_c < len(ve_list) else None
                x = blk.forward_kv_cached(x, x_0, cos_4d, sin_4d, kv_cache, (c_idx, mode, commit_cache), ve_ri=ve_c)
                c_idx += 1
        else:
            n_tot = len(self.blocks)
            n_half = n_tot // 2
            enc_states: list[Tensor] = []
            for idx_l, blk in enumerate(self.blocks):
                if idx_l >= n_half and enc_states and self.skip_weights is not None:
                    sk = rational_sigmoid_01(self.skip_weights[idx_l - n_half].float()).to(x.dtype)
                    x = x + sk * enc_states.pop()
                ve_l = self._ve_for_layer(idx_l, n_tot, ve_list)
                x = blk.forward_kv_cached(x, x_0, cos_4d, sin_4d, kv_cache, (idx_l, mode, commit_cache), ve_ri=ve_l)
                if idx_l < n_half:
                    enc_states.append(x)

        if commit_cache:
            kv_cache.cached_len = p_len + seq_q
        else:
            kv_cache.doc_ids = prev_docs
        return complex_rms_norm(x, eps=self.cfg.eps)

    @torch.no_grad()
    def generate_ar_kv_cached(
        self,
        prompt: Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
    ) -> Tensor:
        """Sequential KV-cached AR decoding baseline."""
        self.eval()
        self.prepare_eval_cache()
        kv = FatQuantumKVCache()
        h = self._step_kv_cached_trunk(prompt, None, kv, mode="kv_cached_ar", commit_cache=True)
        generated = [prompt]
        for _ in range(int(max_new_tokens)):
            lg = self.readout.compute_valid_logits(h[:, -1:], read_in=self.read_in)[:, 0, :]
            if temperature > 0.0:
                probs = torch.softmax(lg / float(temperature), dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            else:
                nxt = lg.argmax(dim=-1, keepdim=True)
            generated.append(nxt)
            h = self._step_kv_cached_trunk(nxt, None, kv, mode="kv_cached_ar", commit_cache=True)
        return torch.cat(generated, dim=1)

    @torch.no_grad()
    def generate_parallel_blocks_kv_cached(
        self,
        prompt: Tensor,
        num_blocks: int,
        block_size: int = FAT_QUANTUM_BD_BLOCK_SIZE,
        decode_steps: int = 8,
        arm: DiffusionArmMode = "absorbing_mask",
    ) -> Tensor:
        """KV-cached `s`-step parallel block-diffusion decoding (`<= 8` args)."""
        self.eval()
        self.prepare_eval_cache()
        bsz = prompt.size(0)
        kv = FatQuantumKVCache()
        self._step_kv_cached_trunk(prompt, None, kv, mode="kv_cached_ar", commit_cache=True)
        chunks = [prompt]
        steps = max(1, int(decode_steps))
        for _ in range(int(num_blocks)):
            if arm == "absorbing_mask":
                blk = torch.full((bsz, block_size), self.cfg.mask_token_id, device=prompt.device, dtype=prompt.dtype)
            else:
                blk = torch.randint(0, self.cfg.valid_vocab_size, (bsz, block_size), device=prompt.device, dtype=prompt.dtype)
            unmasked = torch.zeros((bsz, block_size), device=prompt.device, dtype=torch.bool)
            for s_i in range(steps):
                t_val = max(FAT_QUANTUM_BD_T_MIN, 1.0 - float(s_i) / float(steps))
                t_step = torch.full((bsz, block_size), t_val, device=prompt.device, dtype=torch.float32)
                h_blk = self._step_kv_cached_trunk(blk, t_step, kv, mode="kv_cached_block", commit_cache=False)
                lg = self.readout.compute_valid_logits(h_blk, read_in=self.read_in)
                probs = torch.softmax(lg, dim=-1)
                conf, pred = probs.max(dim=-1)
                if s_i == steps - 1:
                    blk = torch.where(unmasked, blk, pred)
                    unmasked.fill_(True)
                else:
                    n_commit = max(1, (block_size * (s_i + 1)) // steps)
                    score = torch.where(unmasked, torch.full_like(conf, -1.0), conf)
                    k_now = max(1, n_commit - int(unmasked[0].sum().item()))
                    topk_idx = score.topk(min(k_now, block_size), dim=-1).indices
                    commit_mask = torch.zeros_like(unmasked).scatter(1, topk_idx, True)
                    blk = torch.where(commit_mask & (~unmasked), pred, blk)
                    unmasked = unmasked | commit_mask
            self._step_kv_cached_trunk(blk, None, kv, mode="kv_cached_ar", commit_cache=True)
            chunks.append(blk)
        return torch.cat(chunks, dim=1)


__all__ = [
    "DiffusionArmMode",
    "FAT_QUANTUM_BD_BLOCK_SIZE",
    "FAT_QUANTUM_DEFAULT_CORE_LAYERS",
    "FAT_QUANTUM_DEFAULT_DC",
    "FAT_QUANTUM_DEFAULT_NUM_HEADS",
    "FAT_QUANTUM_DEFAULT_NUM_LAYERS",
    "FAT_QUANTUM_DEFAULT_NUM_LOOPS",
    "FatQuantumBlock",
    "FatQuantumConfig",
    "FatQuantumKVCache",
    "FatQuantumSpeedrunGPT",
    "TopologyMode",
    "compute_fat_doc_ids",
]
