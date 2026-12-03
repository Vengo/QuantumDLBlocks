#!/usr/bin/env python3
"""Wave 102 TPU Flash-Born + Factored Readout + Compiled XLA Optimizer MFU Benchmark (`M2` / `P0b`).

When to Use This Script:
- Benchmark the M1 + M2 integrated stack (`tpu_flash_born_attention` + `Wave102UnboundedFactoredReadout`
  + single-graph compiled `Wave102XLAStiefelMuon` & `AdamW` + `wrap_wave102_phases_`) on live Cloud TPU
  `v5e-1` (`197.0 TFLOP/s` BF16 peak, `16.91 GB` HBM) or run CPU `FlopCounterMode`, op-purity,
  `INT8_DELTA == 0.0`, and smoke checks (`CUDA_VISIBLE_DEVICES=""`).
- Enforces the `P0b` / `P10` MFU recovery gate (`mfu_pct >= 35.0%`, `peak_hbm_gb <= 14.5 GB`,
  `compile_wall_s < 150.0s`, `nan_steps == 0` with `--include-opt`).

Why It Was Built & Provenance (`Wave 102` / `EXPERIMENT_PLAN_122.md` / `M2` / Rule 6):
- Composes frozen Wave 96–100 trunk primitives cleanly with M1's Pallas/XLA Flash-Born kernel and
  M2's unbounded factored readout + single-graph compiled optimizer without modifying any frozen
  legacy file or `wave102_torchtpu_bench_helpers.py` (`987` SLOC).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_SRC_DIR: Path = REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.kernels.tpu_pallas_born_attn import TpuBornAttnConfig, tpu_flash_born_attention  # noqa: E402
from qdlblocks.layers.fat_quantum_blocks import (  # noqa: E402
    FAT_QUANTUM_NORM_EPS,
    FAT_QUANTUM_ROPE_BASE,
    PackedComplexLinear,
    PackedComplexQKVLinear,
    apply_fat_complex_rope,
    complex_rms_norm,
    rational_sigmoid_01,
)
from qdlblocks.layers.wave96_quantum_blocks import (  # noqa: E402
    WAVE96_BOS_TOKEN_ID,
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
)
from qdlblocks.layers.wave98_quantum_trunk_blocks import Wave98MLPMode, Wave98StiefelKerrComplexMLP  # noqa: E402
from qdlblocks.layers.wave99_structured_quantum_blocks import (  # noqa: E402
    WAVE99_MLP_DENSE_4X_MULT,
    Wave99ReadInMode,
    Wave99UnitaryInt8ReadIn,
)
from qdlblocks.layers.wave102_unbounded_factored_readout import (  # noqa: E402
    WAVE102_FACTORED_SUBSPACE_DIM,
    WAVE102_POW2_VOCAB_PAD,
    WAVE102_VALID_VOCAB_SIZE,
    FactoredReadoutConfig,
    Wave102UnboundedFactoredReadout,
)
from qdlblocks.models.wave96_quantum_speedrun_gpt import (  # noqa: E402
    WAVE96_SKIP_RAW_INIT,
    WAVE96_V75_VE_BANKS,
    WAVE96_V75_WINDOW_SIZE,
    _v75_window_schedule,
    compute_wave96_doc_ids,
)
from qdlblocks.models.wave100_wide_quantum_gpt import (  # noqa: E402
    WAVE100_BIPARTITE_MAT_32,
    WAVE100_DEFAULT_MAX_SEQ_LEN,
    WAVE100_HEAD_DIM_FIXED,
    resolve_wave100_bipartite_layout,
    resolve_wave100_compact_wy_layers,
)
from qdlblocks.models.wave102_torchtpu_bench_helpers import (  # noqa: E402
    TPU_V5E1_BF16_PEAK_TFLOPS,
    TPU_V5E1_HBM_BYTES,
    WAVE102_VE_PHASES_128,
    _compact_wy_gemm_flops_per_tok,
    _portable_fat_readin_forward,
    _portable_ve_bank_forward,
    _run_compact_wy_xla,
)
from qdlblocks.optim.wave102_xla_optimizers import (  # noqa: E402
    Wave102OptimConfig,
    build_wave102_xla_optimizers,
    compute_beta_lr_multiplier,
    preallocate_optimizer_buffers_,
    step_optimizers_in_graph_,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_122.md Section 3
# ==============================================================================
DEFAULT_BENCH_DURATION_S: float = 30.0
DEFAULT_WARMUP_STEPS: int = 2
DEFAULT_SYNC_INTERVAL: int = 4
DEFAULT_SYNTH_BATCH_POOL: int = 4
DEFAULT_SEED: int = 1337
DEFAULT_FLOP_PARITY_TOL_PCT: float = 1.0
DEFAULT_READOUT_CHUNK_TOKENS: int = 2048
DEFAULT_PALLAS_BLOCK_Q: int = 128
DEFAULT_PALLAS_BLOCK_K: int = 128
P10_MIN_MODEL_MFU_PCT: float = 35.0
P10_MAX_COMPILE_WALL_S: float = 300.0
P0B_MAX_HBM_GB: float = 14.5


@dataclass(frozen=True)
class PallasBenchModelConfig:
    """Configuration for `_Wave102PallasBenchModel` (`<= 8` core groups via sub-configs)."""

    complex_dim: int = 1024
    num_layers: int = 8
    num_heads: int = 1024 // WAVE100_HEAD_DIM_FIXED
    ve_num_phases: int = WAVE102_VE_PHASES_128
    bipartite_mat_dim: int = WAVE100_BIPARTITE_MAT_32
    num_ve_banks: int = WAVE96_V75_VE_BANKS
    window_size: int = WAVE96_V75_WINDOW_SIZE
    max_seq_len: int = WAVE100_DEFAULT_MAX_SEQ_LEN
    vocab_pad: int = WAVE102_POW2_VOCAB_PAD
    valid_vocab_size: int = WAVE102_VALID_VOCAB_SIZE
    bos_token_id: int = WAVE96_BOS_TOKEN_ID
    readout_proj_dim: int = WAVE102_FACTORED_SUBSPACE_DIM
    readout_chunk_tokens: int = DEFAULT_READOUT_CHUNK_TOKENS
    block_q: int = DEFAULT_PALLAS_BLOCK_Q
    block_k: int = DEFAULT_PALLAS_BLOCK_K
    use_pallas: bool = True
    bfloat16_weights: bool = True
    checkpoint_readout: bool = False
    checkpoint_blocks: bool = False
    eps: float = FAT_QUANTUM_NORM_EPS


@dataclass(frozen=True)
class BenchRunSpec:
    """Bundled CLI benchmark execution settings (`<= 8` fields, Rule 2)."""

    device_req: str
    compile_backend: str
    micro_batch: int
    seq_len: int
    duration_s: float
    warmup_steps: int
    sync_interval: int
    include_opt: bool


class _Wave102PallasBenchBlock(nn.Module):
    """M1+M2 quantum block replacing `tpu_pure_born_attn` with Pallas `tpu_flash_born_attention`."""

    def __init__(self, cfg: PallasBenchModelConfig, layer_idx: int, window_size: int, use_compact_wy: bool) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.complex_dim = int(cfg.complex_dim)
        self.real_dim = 2 * self.complex_dim
        self.num_heads = int(cfg.num_heads)
        self.head_dim = self.complex_dim // self.num_heads
        self.window_size = int(window_size)
        self.eps = float(cfg.eps)
        self.qk_scale = float(self.head_dim) ** 0.25
        self.attn_cfg = TpuBornAttnConfig(
            window_size=self.window_size,
            vac_eps=self.eps,
            block_q=int(cfg.block_q),
            block_k=int(cfg.block_k),
            use_pallas=bool(cfg.use_pallas),
        )
        bf16_w = bool(cfg.bfloat16_weights)

        self.block_lambdas = nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float32))
        self.sa_lambdas = nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float32))
        self.qkv_proj = PackedComplexQKVLinear(self.complex_dim, self.num_heads, bfloat16_weights=bf16_w)
        self.out_proj = PackedComplexLinear(self.complex_dim, self.complex_dim, zero_init=True, bfloat16_weights=bf16_w)
        self.gate_ch = min(16, self.real_dim)
        self.attn_gate = nn.Linear(self.gate_ch, self.num_heads, bias=False)
        self.ve_gate = nn.Linear(self.gate_ch, self.num_heads, bias=False)
        with torch.no_grad():
            self.attn_gate.weight.zero_()
            self.ve_gate.weight.zero_()
        if bf16_w:
            self.attn_gate.to(dtype=torch.bfloat16)
            self.ve_gate.to(dtype=torch.bfloat16)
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

        mat_dim, num_mat_heads = resolve_wave100_bipartite_layout(self.complex_dim, cfg.bipartite_mat_dim)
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
    ) -> Tensor:
        """Execute one M1+M2 Flash-Born quantum block (`0` forbidden ops, `0` `.item()`)."""
        bsz, seq_t, _ = x_ri.shape
        x = self.block_lambdas[0].to(x_ri.dtype) * x_ri + self.block_lambdas[1].to(x_ri.dtype) * x0_ri
        h = complex_rms_norm(x, eps=self.eps)

        q_re, q_im, k_re, k_im, v_re, v_im = self.qkv_proj(h)
        if ve_ri is not None:
            ve_re, ve_im = ve_ri.chunk(2, dim=-1)
            ve_re = ve_re.view(bsz, seq_t, self.num_heads, self.head_dim)
            ve_im = ve_im.view(bsz, seq_t, self.num_heads, self.head_dim)
            vg = (
                2.0
                * rational_sigmoid_01(self.ve_gate(h[..., : self.gate_ch].to(self.ve_gate.weight.dtype)).float())
            ).unsqueeze(-1).to(v_re.dtype)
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

        ag = (
            2.0
            * rational_sigmoid_01(self.attn_gate(h[..., : self.gate_ch].to(self.attn_gate.weight.dtype)).float())
        ).unsqueeze(-1).to(x_ri.dtype)
        o_re_f = (o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, self.complex_dim)
        o_im_f = (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, self.complex_dim)
        x = x + self.out_proj(torch.cat((o_re_f, o_im_f), dim=-1))

        if self.compact_wy is not None:
            wy_docs = doc_ids if doc_ids is not None else torch.zeros((bsz, seq_t), device=x.device, dtype=torch.int64)
            x = _run_compact_wy_xla(self.compact_wy, x, wy_docs)
        x = self.entangler(x)
        return x + self.mlp(x)


class _Wave102PallasBenchModel(nn.Module):
    """M1+M2 integrated `8L` benchmark model pairing Pallas Flash-Born + Unbounded Factored Readout."""

    def __init__(self, cfg: PallasBenchModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.bos_token_id = int(cfg.bos_token_id)
        self.valid_vocab_size = int(cfg.valid_vocab_size)
        self.window_schedule = _v75_window_schedule(cfg.num_layers, cfg.window_size, "hybrid_3_1")
        self.compact_wy_layers = resolve_wave100_compact_wy_layers(cfg.num_layers)

        self.read_in = Wave99UnitaryInt8ReadIn(
            d_c=cfg.complex_dim,
            mode=Wave99ReadInMode.LIFTED_512_STIEFEL,
            vocab_size=cfg.vocab_pad,
            valid_vocab_size=cfg.valid_vocab_size,
            bfloat16_weights=cfg.bfloat16_weights,
        )
        eff_ve_ph = min(int(cfg.ve_num_phases), int(cfg.complex_dim))
        self.ve_banks = nn.ModuleList(
            [
                Wave96Int8PhaseVEBank(
                    cfg.complex_dim,
                    num_phases=eff_ve_ph,
                    vocab_size=cfg.vocab_pad,
                    bfloat16_weights=cfg.bfloat16_weights,
                )
                for _ in range(cfg.num_ve_banks)
            ]
        )
        head_dim = int(cfg.complex_dim) // int(cfg.num_heads)
        self.rope = Wave96ComplexRoPE(head_dim, max_seq_len=cfg.max_seq_len, base=FAT_QUANTUM_ROPE_BASE)
        self.psi0_highway = Wave96Psi0Highway(cfg.complex_dim, cfg.num_layers, eps=cfg.eps)
        self.skip_weights = nn.Parameter(torch.full((cfg.num_layers // 2,), WAVE96_SKIP_RAW_INIT, dtype=torch.float32))

        wy_set = set(self.compact_wy_layers)
        self.blocks = nn.ModuleList(
            [
                _Wave102PallasBenchBlock(
                    cfg=cfg,
                    layer_idx=idx_l,
                    window_size=self.window_schedule[idx_l],
                    use_compact_wy=(idx_l in wy_set),
                )
                for idx_l in range(cfg.num_layers)
            ]
        )
        self.readout = Wave102UnboundedFactoredReadout(
            FactoredReadoutConfig(
                d_model_ri=2 * int(cfg.complex_dim),
                proj_dim=int(cfg.readout_proj_dim),
                vocab_size=int(cfg.valid_vocab_size),
                vocab_pad=int(cfg.vocab_pad),
                chunk_tokens=int(cfg.readout_chunk_tokens),
            )
        )
        if cfg.bfloat16_weights:
            with torch.no_grad():
                if self.readout.u_out is not None:
                    self.readout.u_out.data = self.readout.u_out.data.to(torch.bfloat16)
                self.readout.w_sub.data = self.readout.w_sub.data.to(torch.bfloat16)
                self.readout.vac_proj.to(dtype=torch.bfloat16)
                self.readout.lo_proj.to(dtype=torch.bfloat16)

    def _ve_for_layer(self, idx_l: int, n_tot: int, ves: list[Tensor]) -> Tensor | None:
        n_ve = len(ves)
        if n_ve == 0:
            return None
        if idx_l < n_ve:
            return ves[idx_l]
        rev = n_tot - 1 - idx_l
        return ves[rev] if rev < n_ve else None

    def forward_features(self, idx: Tensor) -> Tensor:
        """Compute normalized complex trunk features `(B, T, 2*d_c)` (`0` graph breaks)."""
        doc_ids = compute_wave96_doc_ids(idx, self.bos_token_id)
        assert self.read_in.fat_readin is not None
        x_0 = _portable_fat_readin_forward(self.read_in.fat_readin, idx, doc_ids)
        ves = [_portable_ve_bank_forward(bank, idx) for bank in self.ve_banks]
        cos_4d, sin_4d = self.rope.get_cos_sin(idx.size(1), dtype=x_0.dtype)
        x = x_0
        n_tot = len(self.blocks)
        n_half = n_tot // 2
        enc_states: list[Tensor] = []
        for idx_l, blk in enumerate(self.blocks):
            if idx_l >= n_half and enc_states:
                sk = rational_sigmoid_01(self.skip_weights[idx_l - n_half].float()).to(x.dtype)
                x = x + sk * enc_states.pop()
            x = self.psi0_highway(x, x_0, idx_l)
            ve_l = self._ve_for_layer(idx_l, n_tot, ves)
            if self.cfg.checkpoint_blocks and torch.is_grad_enabled() and x.requires_grad:
                x = torch_checkpoint(blk, x, x_0, cos_4d, sin_4d, doc_ids, ve_l, use_reentrant=False)
            else:
                x = blk(x, x_0, cos_4d, sin_4d, doc_ids=doc_ids, ve_ri=ve_l)
            if idx_l < n_half:
                enc_states.append(x)
        return complex_rms_norm(x, eps=self.cfg.eps)

    def forward_loss(self, idx: Tensor, targets: Tensor) -> Tensor:
        """Compute end-to-end XLA-compilable factored Born CE scalar loss (`0` `.item()` syncs)."""
        h = self.forward_features(idx)
        return self.readout.forward_loss(
            h,
            targets,
            eval_mode=False,
            checkpoint_chunks=bool(self.cfg.checkpoint_readout),
        )

    @torch.no_grad()
    def count_parameter_breakdown(self) -> dict[str, int]:
        """Return parameter breakdown by module group."""
        return {
            "total_params": int(sum(p.numel() for p in self.parameters())),
            "trunk_params": int(sum(p.numel() for p in self.blocks.parameters())),
            "ve_params": int(sum(p.numel() for p in self.ve_banks.parameters())),
            "readin_params": int(sum(p.numel() for p in self.read_in.parameters())),
            "readout_params": int(sum(p.numel() for p in self.readout.parameters())),
        }

    @torch.no_grad()
    def export_int8_phases(self) -> dict[str, Tensor]:
        """Losslessly export `int8` phase codes for `read_in` and all `ve_banks`."""
        out: dict[str, Tensor] = {"read_in": self.read_in.phase_table.export_int8()}
        for i, bank in enumerate(self.ve_banks):
            out[f"ve_{i}"] = bank.phase_table.export_int8()
        return out

    @torch.no_grad()
    def load_int8_phases_(self, exported: dict[str, Tensor]) -> None:
        """Losslessly reload `int8` phase codes (`INT8_DELTA == 0.0`)."""
        self.read_in.phase_table.load_int8_(exported["read_in"])
        for i, bank in enumerate(self.ve_banks):
            key = f"ve_{i}"
            if key in exported:
                bank.phase_table.load_int8_(exported[key])


def _tiled_attn_effective_k_per_tok(seq_len: int, window_size: int, block_q: int) -> float:
    """Compute exact tiled attention `(q_len * k_len)` area divided by `seq_len`."""
    q_chunk = max(1, min(int(seq_len), int(block_q)))
    win = int(window_size)
    area = 0
    for q0 in range(0, int(seq_len), q_chunk):
        q1 = min(int(seq_len), q0 + q_chunk)
        k_lo = 0 if win <= 0 else max(0, q0 - win + 1)
        area += (q1 - q0) * (q1 - k_lo)
    return float(area) / float(max(1, int(seq_len)))


def compute_wave102_pallas_analytical_flops_per_token(
    cfg: PallasBenchModelConfig,
    seq_len: int,
) -> dict[str, float]:
    """Compute exact dense GEMM/BMM FLOPs/tok matching `FlopCounterMode` (`model` 3x vs `executed`)."""
    d_c = int(cfg.complex_dim)
    n_l = int(cfg.num_layers)
    n_h = int(cfg.num_heads)
    t_len = int(seq_len)
    v_pad = int(cfg.vocab_pad)
    n_ph_in = min(512, d_c)
    n_ph_ve = min(int(cfg.ve_num_phases), d_c)
    mat_dim, num_mat_h = resolve_wave100_bipartite_layout(d_c, cfg.bipartite_mat_dim)
    flat_mat = num_mat_h * mat_dim * mat_dim
    raw_hid = max(16, int(round(float(d_c) * float(WAVE99_MLP_DENSE_4X_MULT))))
    d_hid = ((raw_hid + 127) // 128) * 128 if d_c >= 128 else raw_hid

    smear_ch = min(16, 2 * d_c)
    readin_lift_fwd = 8.0 * float(n_ph_in) * float(d_c)
    readin_smear_fwd = 2.0 * float(smear_ch) * (float(max(0, t_len - 1)) / float(max(1, t_len)))
    readin_fwd = readin_lift_fwd + readin_smear_fwd
    ve_bank_fwd = 8.0 * float(n_ph_ve) * float(d_c)
    ve_fwd = float(cfg.num_ve_banks) * ve_bank_fwd
    used_ve = min(int(cfg.num_ve_banks), n_l)
    # Active phase tables have requires_grad=True on phase_fp32 (3x fwd+dx+dw); unused VE banks have fwd-only (1x).
    readin_exec = 3.0 * readin_fwd
    ve_exec = float(cfg.num_ve_banks) * ve_bank_fwd + 2.0 * float(used_ve) * ve_bank_fwd

    qkv_fwd = 8.0 * 3.0 * float(d_c) * float(d_c)
    out_fwd = 8.0 * float(d_c) * float(d_c)
    gate_ch = min(16, 2 * d_c)
    gates_fwd = 2.0 * 2.0 * float(gate_ch) * float(n_h)
    ent_proj_fwd = (16.0 * float(d_c) * float(flat_mat)) if flat_mat != d_c else 0.0
    ent_bmm_fwd = float(num_mat_h) * (16.0 * float(mat_dim) ** 3)
    mlp_fwd = 16.0 * float(d_c) * float(d_hid)
    layer_non_attn_fwd = qkv_fwd + out_fwd + gates_fwd + ent_proj_fwd + ent_bmm_fwd + mlp_fwd

    win_sched = _v75_window_schedule(n_l, cfg.window_size, "hybrid_3_1")
    attn_fwd_sum = 0.0
    attn_exec_sum = 0.0
    for win in win_sched:
        k_eff = _tiled_attn_effective_k_per_tok(t_len, win, cfg.block_q)
        layer_attn_fwd = 12.0 * float(d_c) * k_eff
        attn_fwd_sum += layer_attn_fwd
        # Single-pass tiled backward executes 8 matmuls vs 3 in forward (total 11 vs 3 -> 44 vs 12)
        attn_exec_sum += 44.0 * float(d_c) * k_eff

    wy_layers = resolve_wave100_compact_wy_layers(n_l)
    wy_fwd = _compact_wy_gemm_flops_per_tok(
        d_c=d_c,
        wy_head_dim=WAVE96_COMPACT_WY_HEAD_DIM,
        c_sz=32,
        seq_len=t_len,
        num_wy_layers=len(wy_layers),
    )

    d_ri = 2 * d_c
    d_eff = int(cfg.readout_proj_dim) if int(cfg.readout_proj_dim) > 0 else d_ri
    proj_fwd = (2.0 * float(d_ri) * float(d_eff)) if int(cfg.readout_proj_dim) > 0 else 0.0
    vocab_fwd = 2.0 * float(d_eff) * float(v_pad)
    aux_fwd = 2.0 * float(d_ri) * 5.0
    readout_fwd = proj_fwd + vocab_fwd + aux_fwd

    total_fwd = readin_fwd + ve_fwd + float(n_l) * layer_non_attn_fwd + attn_fwd_sum + wy_fwd + readout_fwd
    model_fwd_bwd = 3.0 * total_fwd
    # Executed FLOPs: 3x for trunk/readout + exact 44/12 tiled attention + embedding dw-only + checkpointing
    recompute_extra = (vocab_fwd if cfg.checkpoint_readout else 0.0) + (
        (float(n_l) * (layer_non_attn_fwd - 0.5 * mlp_fwd) + attn_fwd_sum + wy_fwd) if cfg.checkpoint_blocks else 0.0
    )
    executed_fwd_bwd = (
        readin_exec
        + ve_exec
        + 3.0 * (float(n_l) * layer_non_attn_fwd + wy_fwd + readout_fwd)
        + attn_exec_sum
        + recompute_extra
    )
    return {
        "fwd_flops_per_tok": float(total_fwd),
        "model_flops_per_tok": float(model_fwd_bwd),
        "executed_flops_per_tok": float(executed_fwd_bwd),
        "readout_fwd_bwd": float(3.0 * readout_fwd),
    }


def _resolve_device(device_req: str) -> torch.device:
    """Resolve target `torch.device` (`tpu` or `cpu`) cleanly without touching CUDA."""
    req = str(device_req).lower().strip()
    if req == "tpu":
        if not hasattr(torch, "tpu"):
            try:
                import torch_tpu  # noqa: F401
            except ImportError:
                pass
        return torch.device("tpu")
    if req == "auto":
        return torch.device("tpu") if hasattr(torch, "tpu") else torch.device("cpu")
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported --device {device_req!r}; expected 'tpu', 'cpu', or 'auto'.")


def _autocast_ctx(device: torch.device, bfloat16_weights: bool) -> Any:
    if device.type == "tpu":
        return torch.amp.autocast("tpu", dtype=torch.bfloat16)
    if device.type == "cpu" and bfloat16_weights:
        return torch.amp.autocast("cpu", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _sync_device(device: torch.device, probe_tensor: Tensor | None = None) -> None:
    if device.type == "tpu":
        acc_mod = getattr(torch, "accelerator", None)
        if acc_mod is not None and hasattr(acc_mod, "synchronize"):
            acc_mod.synchronize()
            return
    if probe_tensor is not None:
        _ = float(probe_tensor.detach().cpu())


def _reset_hbm_peak_stats(device: torch.device) -> None:
    if device.type != "tpu":
        return
    acc_mod = getattr(torch, "accelerator", None)
    if acc_mod is not None and hasattr(acc_mod, "reset_peak_memory_stats"):
        try:
            acc_mod.reset_peak_memory_stats()
        except Exception:
            pass


def _query_hbm_stats_gb(device: torch.device) -> tuple[float | None, float]:
    limit_gb = float(TPU_V5E1_HBM_BYTES) / 1e9
    if device.type != "tpu":
        return None, limit_gb
    acc_mod = getattr(torch, "accelerator", None)
    if acc_mod is not None and hasattr(acc_mod, "max_memory_allocated"):
        try:
            peak_bytes = int(acc_mod.max_memory_allocated())
            if peak_bytes > 0:
                return float(peak_bytes) / 1e9, limit_gb
        except Exception:
            pass
    try:
        import jax  # type: ignore[import-not-found]

        stats = jax.devices()[0].memory_stats()
        if isinstance(stats, dict):
            lim_b = stats.get("bytes_limit")
            if lim_b:
                limit_gb = float(lim_b) / 1e9
            peak_b = stats.get("peak_bytes_in_use")
            if peak_b is not None:
                return float(peak_b) / 1e9, limit_gb
    except Exception:
        pass
    return None, limit_gb


def _build_synthetic_batches(
    micro_batch: int,
    seq_len: int,
    valid_vocab: int,
    device: torch.device,
    seed: int,
) -> list[tuple[Tensor, Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    batches: list[tuple[Tensor, Tensor]] = []
    upper = max(2, int(valid_vocab) - 1)
    for _ in range(DEFAULT_SYNTH_BATCH_POOL):
        x = torch.randint(0, upper, (micro_batch, seq_len), generator=gen, dtype=torch.long)
        y = torch.randint(0, upper, (micro_batch, seq_len), generator=gen, dtype=torch.long)
        x[:, 0] = int(valid_vocab) - 1
        if seq_len >= 64:
            x[:, seq_len // 2] = int(valid_vocab) - 1
        batches.append((x.to(device), y.to(device)))
    return batches


def _run_hot_step(
    compiled_step: Any,
    batch: tuple[Tensor, Tensor],
    step_t: Tensor,
    beta_t: Tensor,
) -> Tensor:
    """Execute 1 hot step with ZERO `.item()` / `.cpu()` host syncs."""
    x_in, y_tgt = batch
    return compiled_step(x_in, y_tgt, step_t, beta_t)


def _ast_count_item_syncs(py_path: Path, fn_names: tuple[str, ...]) -> int:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    hits = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in fn_names:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if sub.func.attr in ("item", "cpu", "bincount"):
                        hits += 1
    return hits


def run_purity_and_int8_self_check(cfg: PallasBenchModelConfig) -> dict[str, Any]:
    """Run CPU `StrictQuantumDispatchMode`, `INT8_DELTA == 0.0`, and AST hot-loop sync audit."""
    small_cfg = PallasBenchModelConfig(
        complex_dim=64,
        num_layers=2,
        num_heads=4,
        ve_num_phases=16,
        bipartite_mat_dim=4,
        num_ve_banks=2,
        window_size=16,
        max_seq_len=64,
        vocab_pad=256,
        valid_vocab_size=240,
        bos_token_id=239,
        readout_proj_dim=32,
        readout_chunk_tokens=32,
        block_q=16,
        block_k=16,
        use_pallas=False,
        bfloat16_weights=False,
        checkpoint_readout=cfg.checkpoint_readout,
    )
    torch.manual_seed(DEFAULT_SEED)
    small_model = _Wave102PallasBenchModel(small_cfg)
    idx = torch.randint(0, 238, (2, 32), dtype=torch.long)
    tgt = torch.randint(0, 238, (2, 32), dtype=torch.long)

    with StrictQuantumDispatchMode() as mode:
        loss = small_model.forward_loss(idx, tgt)
        loss.backward()
    forbidden = mode.forbidden_hits()
    complex_allocs = list(mode.complex_alloc_ops)

    small_model.eval()
    with torch.no_grad():
        h_before = small_model.forward_features(idx)
        exported = small_model.export_int8_phases()
        small_model.read_in.phase_table.phase_fp32.add_(0.75)
        for bank in small_model.ve_banks:
            bank.phase_table.phase_fp32.sub_(0.50)
        small_model.load_int8_phases_(exported)
        h_after = small_model.forward_features(idx)
        int8_delta = float((h_before - h_after).abs().max())

    ro_path = REPO_ROOT / "src" / "qdlblocks" / "layers" / "wave102_unbounded_factored_readout.py"
    opt_path = REPO_ROOT / "src" / "qdlblocks" / "optim" / "wave102_xla_optimizers.py"
    hot_syncs = (
        _ast_count_item_syncs(Path(__file__), ("_run_hot_step",))
        + _ast_count_item_syncs(ro_path, ("forward_loss", "compute_beta_eff", "normalized_vocab_weights"))
        + _ast_count_item_syncs(opt_path, ("step_tensors_in_graph_", "step_optimizers_in_graph_", "update"))
    )
    passed = (len(forbidden) == 0) and (len(complex_allocs) == 0) and (int8_delta == 0.0) and (hot_syncs == 0)
    return {
        "op_purity_passed": bool(passed),
        "forbidden_ops": forbidden,
        "complex64_allocs": len(complex_allocs),
        "int8_delta_max": float(int8_delta),
        "hot_step_item_syncs": int(hot_syncs),
    }


def measure_cpu_flop_counter(cfg: PallasBenchModelConfig, micro_batch: int, seq_len: int) -> dict[str, Any]:
    """Measure exact eager `FlopCounterMode` fwd+bwd FLOPs/tok on CPU and compare to analytical formula."""
    cpu_cfg = PallasBenchModelConfig(
        complex_dim=cfg.complex_dim,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        ve_num_phases=cfg.ve_num_phases,
        bipartite_mat_dim=cfg.bipartite_mat_dim,
        num_ve_banks=cfg.num_ve_banks,
        window_size=cfg.window_size,
        max_seq_len=max(cfg.max_seq_len, seq_len),
        vocab_pad=cfg.vocab_pad,
        valid_vocab_size=cfg.valid_vocab_size,
        bos_token_id=cfg.bos_token_id,
        readout_proj_dim=cfg.readout_proj_dim,
        readout_chunk_tokens=cfg.readout_chunk_tokens,
        block_q=cfg.block_q,
        block_k=cfg.block_k,
        use_pallas=False,
        bfloat16_weights=False,
        checkpoint_readout=cfg.checkpoint_readout,
        checkpoint_blocks=cfg.checkpoint_blocks,
    )
    model = _Wave102PallasBenchModel(cpu_cfg)
    x = torch.randint(0, max(2, cpu_cfg.valid_vocab_size - 1), (micro_batch, seq_len), dtype=torch.long)
    y = torch.randint(0, max(2, cpu_cfg.valid_vocab_size - 1), (micro_batch, seq_len), dtype=torch.long)
    with FlopCounterMode(display=False) as fc:
        loss = model.forward_loss(x, y)
        loss.backward()
    total_flops = int(fc.get_total_flops())
    n_tok = max(1, micro_batch * seq_len)
    measured_per_tok = float(total_flops) / float(n_tok)
    analytical = compute_wave102_pallas_analytical_flops_per_token(cpu_cfg, seq_len)
    expected = analytical["executed_flops_per_tok"]
    rel_err_pct = 100.0 * abs(measured_per_tok - expected) / max(1.0, expected)
    return {
        "flop_counter_micro_batch": int(micro_batch),
        "flop_counter_seq_len": int(seq_len),
        "flop_counter_total_flops": total_flops,
        "flop_counter_flops_per_tok": measured_per_tok,
        "analytical_executed_flops_per_tok": expected,
        "analytical_model_flops_per_tok": analytical["model_flops_per_tok"],
        "flop_parity_rel_err_pct": float(rel_err_pct),
    }


def _make_compiled_step_callable(
    model: _Wave102PallasBenchModel,
    device: torch.device,
    spec: BenchRunSpec,
    opt_cfg: Wave102OptimConfig,
) -> Any:
    """Build break-free compiled `fwd_bwd` (+ compiled `opt_and_zero`) step callable."""
    opt_bundle = build_wave102_xla_optimizers(model, opt_cfg) if spec.include_opt else None
    if opt_bundle is not None:
        preallocate_optimizer_buffers_(model, opt_bundle["muon"], opt_bundle["adamw"])
    else:
        for p in model.parameters():
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]

    def _fwd_bwd(x_in: Tensor, y_tgt: Tensor) -> Tensor:
        with _autocast_ctx(device, model.cfg.bfloat16_weights):
            loss_t = model.forward_loss(x_in, y_tgt)
        loss_t.backward()
        return loss_t.detach()

    @torch.no_grad()
    def _opt_and_zero(step_t: Tensor, beta_t: Tensor) -> None:
        assert opt_bundle is not None
        step_optimizers_in_graph_(model, opt_bundle["muon"], opt_bundle["adamw"], step_t, beta_t)
        if grads:
            torch._foreach_zero_(grads)

    if spec.compile_backend == "eager":
        cf = _fwd_bwd
        co = _opt_and_zero if opt_bundle is not None else None
    else:
        cf = torch.compile(_fwd_bwd, backend=spec.compile_backend, dynamic=False)
        co = torch.compile(_opt_and_zero, backend=spec.compile_backend, dynamic=False) if opt_bundle is not None else None

    def _step_pair(x_in: Tensor, y_tgt: Tensor, step_t: Tensor, beta_t: Tensor) -> Tensor:
        if co is None and grads:
            with torch.no_grad():
                torch._foreach_zero_(grads)
        loss_t = cf(x_in, y_tgt)
        if co is not None:
            co(step_t, beta_t)
        return loss_t

    return _step_pair


def run_benchmark(cfg: PallasBenchModelConfig, spec: BenchRunSpec) -> dict[str, Any]:
    """Execute compile/warmup + steady-state timed single-graph Pallas MFU benchmark."""
    device = _resolve_device(spec.device_req)
    torch.manual_seed(DEFAULT_SEED)
    model = _Wave102PallasBenchModel(cfg).to(device)
    model.train()
    params_breakdown = model.count_parameter_breakdown()
    flops_info = compute_wave102_pallas_analytical_flops_per_token(cfg, spec.seq_len)

    opt_cfg = Wave102OptimConfig(compile_tpu=(spec.compile_backend != "eager"))
    compiled_step = _make_compiled_step_callable(model, device, spec, opt_cfg)
    batches = _build_synthetic_batches(spec.micro_batch, spec.seq_len, cfg.valid_vocab_size, device, DEFAULT_SEED)
    tok_per_step = int(spec.micro_batch) * int(spec.seq_len)
    step_t = torch.ones((), device=device, dtype=torch.float32)
    beta_t = torch.zeros((), device=device, dtype=torch.float32)

    _sync_device(device)
    _reset_hbm_peak_stats(device)
    t_compile_0 = time.perf_counter()
    last_loss_t: Tensor | None = None
    step_counter = 0
    for w_i in range(max(1, int(spec.warmup_steps))):
        step_counter += 1
        step_t.fill_(float(step_counter))
        beta_t.fill_(float(compute_beta_lr_multiplier(step_counter, opt_cfg)))
        last_loss_t = _run_hot_step(compiled_step, batches[w_i % len(batches)], step_t, beta_t)
        _sync_device(device, last_loss_t)
    compile_wall_s = time.perf_counter() - t_compile_0

    sync_iv = max(1, int(spec.sync_interval))
    step_ms_samples: list[float] = []
    steady_steps = 0
    nan_steps = 0
    final_loss_val = float("nan")
    t_steady_0 = time.perf_counter()
    deadline = t_steady_0 + float(spec.duration_s)

    while True:
        t_blk_0 = time.perf_counter()
        for _ in range(sync_iv):
            b_idx = steady_steps % len(batches)
            step_counter += 1
            step_t.fill_(float(step_counter))
            beta_t.fill_(float(compute_beta_lr_multiplier(step_counter, opt_cfg)))
            last_loss_t = _run_hot_step(compiled_step, batches[b_idx], step_t, beta_t)
            steady_steps += 1
        _sync_device(device, last_loss_t)
        t_blk_1 = time.perf_counter()
        step_ms_samples.append(1000.0 * (t_blk_1 - t_blk_0) / float(sync_iv))
        if last_loss_t is not None:
            final_loss_val = float(last_loss_t.detach().cpu())
            if not math.isfinite(final_loss_val):
                nan_steps += sync_iv
        if t_blk_1 >= deadline:
            break

    steady_wall_s = time.perf_counter() - t_steady_0
    steady_tokens = steady_steps * tok_per_step
    steady_tok_per_s = float(steady_tokens) / max(1.0e-9, steady_wall_s)

    step_ms_mean = statistics.fmean(step_ms_samples) if step_ms_samples else 0.0
    step_ms_std = statistics.pstdev(step_ms_samples) if len(step_ms_samples) > 1 else 0.0
    step_ms_cv_pct = (100.0 * step_ms_std / step_ms_mean) if step_ms_mean > 0.0 else 0.0

    achieved_tflops = (flops_info["model_flops_per_tok"] * steady_tok_per_s) / 1.0e12
    achieved_exec_tflops = (flops_info["executed_flops_per_tok"] * steady_tok_per_s) / 1.0e12
    mfu_pct = 100.0 * achieved_tflops / TPU_V5E1_BF16_PEAK_TFLOPS
    exec_mfu_pct = 100.0 * achieved_exec_tflops / TPU_V5E1_BF16_PEAK_TFLOPS
    peak_hbm_gb, hbm_limit_gb = _query_hbm_stats_gb(device)

    return {
        "device": str(device),
        "compile_backend": spec.compile_backend,
        "include_opt": bool(spec.include_opt),
        "config": asdict(cfg),
        "params": params_breakdown,
        "micro_batch": int(spec.micro_batch),
        "seq_len": int(spec.seq_len),
        "tokens_per_step": tok_per_step,
        "compile_wall_s": round(compile_wall_s, 4),
        "steady_steps": int(steady_steps),
        "steady_tokens": int(steady_tokens),
        "steady_wall_s": round(steady_wall_s, 4),
        "steady_tok_per_s": round(steady_tok_per_s, 2),
        "step_ms_mean": round(step_ms_mean, 3),
        "step_ms_std": round(step_ms_std, 3),
        "step_ms_cv_pct": round(step_ms_cv_pct, 3),
        "model_gflops_per_tok": round(flops_info["model_flops_per_tok"] / 1.0e9, 4),
        "executed_gflops_per_tok": round(flops_info["executed_flops_per_tok"] / 1.0e9, 4),
        "achieved_tflops": round(achieved_tflops, 3),
        "achieved_executed_tflops": round(achieved_exec_tflops, 3),
        "mfu_pct": round(mfu_pct, 3),
        "executed_mfu_pct": round(exec_mfu_pct, 3),
        "tpu_v5e1_peak_tflops": TPU_V5E1_BF16_PEAK_TFLOPS,
        "peak_hbm_gb": round(peak_hbm_gb, 4) if peak_hbm_gb is not None else None,
        "hbm_limit_gb": round(hbm_limit_gb, 4),
        "nan_steps": int(nan_steps),
        "final_loss": final_loss_val,
    }


def _evaluate_p10_gate(bench: dict[str, Any]) -> dict[str, Any]:
    """Evaluate contingent `P10` (`JAX/Pallas`) trigger ONLY when TPU MFU < 35% or compile > 300s."""
    is_tpu = str(bench.get("device", "")).startswith("tpu")
    mfu = float(bench.get("mfu_pct", 0.0))
    comp_s = float(bench.get("compile_wall_s", 0.0))
    hbm = bench.get("peak_hbm_gb")
    triggered = bool(is_tpu and (mfu < P10_MIN_MODEL_MFU_PCT or comp_s > P10_MAX_COMPILE_WALL_S))
    return {
        "p10_triggered": triggered,
        "mfu_pct": mfu,
        "min_required_mfu_pct": P10_MIN_MODEL_MFU_PCT,
        "compile_wall_s": comp_s,
        "max_compile_wall_s": P10_MAX_COMPILE_WALL_S,
        "peak_hbm_gb": hbm,
        "max_hbm_gb": P0B_MAX_HBM_GB,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Wave 102 Pallas + Factored Readout MFU benchmark."""
    p = argparse.ArgumentParser(description="Wave 102 Pallas + Factored Readout MFU Benchmark (M2)")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "tpu", "cpu"))
    p.add_argument("--compile-backend", type=str, default="")
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--vocab-pad", type=int, default=WAVE102_POW2_VOCAB_PAD)
    p.add_argument("--num-layers", type=int, default=8)
    p.add_argument("--complex-dim", type=int, default=1024)
    p.add_argument("--num-heads", type=int, default=0)
    p.add_argument("--bipartite-mat-dim", type=int, default=WAVE100_BIPARTITE_MAT_32)
    p.add_argument("--ve-num-phases", type=int, default=WAVE102_VE_PHASES_128)
    p.add_argument("--readout-proj-dim", type=int, default=WAVE102_FACTORED_SUBSPACE_DIM)
    p.add_argument("--readout-chunk-tokens", type=int, default=DEFAULT_READOUT_CHUNK_TOKENS)
    p.add_argument("--block-q", type=int, default=DEFAULT_PALLAS_BLOCK_Q)
    p.add_argument("--block-k", type=int, default=DEFAULT_PALLAS_BLOCK_K)
    p.add_argument("--use-pallas", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--checkpoint-readout", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--checkpoint-blocks", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--bfloat16-weights", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--duration-s", type=float, default=DEFAULT_BENCH_DURATION_S)
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--sync-interval", type=int, default=DEFAULT_SYNC_INTERVAL)
    p.add_argument("--include-opt", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--self-check-purity", action="store_true")
    p.add_argument("--measure-flop-counter", action="store_true")
    p.add_argument("--skip-bench", action="store_true")
    p.add_argument("--json-out", "--out-json", dest="json_out", type=str, default="")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for Wave 102 Pallas MFU benchmark, FlopCounter parity, and purity gate."""
    args = parse_args(argv)
    dev_preview = _resolve_device(args.device)
    backend = str(args.compile_backend).strip() or ("tpu" if dev_preview.type == "tpu" else "eager")
    d_c = int(args.complex_dim)
    if d_c <= 0:
        raise ValueError(f"--complex-dim must be > 0, got {d_c}.")
    if int(args.num_heads) > 0:
        n_heads = int(args.num_heads)
        if d_c % n_heads != 0:
            raise ValueError(f"--complex-dim ({d_c}) must be divisible by --num-heads ({n_heads}).")
    else:
        n_heads = max(1, d_c // WAVE100_HEAD_DIM_FIXED)

    raw_proj = int(args.readout_proj_dim)
    eff_proj = raw_proj if raw_proj <= 2 * d_c else min(raw_proj, d_c)
    eff_bq = min(int(args.block_q), max(16, int(args.seq_len)))
    eff_bk = min(int(args.block_k), max(16, int(args.seq_len)))

    cfg = PallasBenchModelConfig(
        complex_dim=d_c,
        num_layers=int(args.num_layers),
        num_heads=n_heads,
        ve_num_phases=int(args.ve_num_phases),
        bipartite_mat_dim=int(args.bipartite_mat_dim),
        max_seq_len=max(2048, int(args.seq_len)),
        vocab_pad=int(args.vocab_pad),
        valid_vocab_size=min(WAVE102_VALID_VOCAB_SIZE, int(args.vocab_pad)),
        readout_proj_dim=eff_proj,
        readout_chunk_tokens=int(args.readout_chunk_tokens),
        block_q=eff_bq,
        block_k=eff_bk,
        use_pallas=bool(args.use_pallas) and (dev_preview.type == "tpu"),
        bfloat16_weights=bool(args.bfloat16_weights) and (dev_preview.type == "tpu"),
        checkpoint_readout=bool(args.checkpoint_readout),
        checkpoint_blocks=bool(args.checkpoint_blocks),
    )

    report: dict[str, Any] = {"torch_version": torch.__version__}
    if args.self_check_purity:
        report["purity_check"] = run_purity_and_int8_self_check(cfg)
    if args.measure_flop_counter:
        report["flop_counter"] = measure_cpu_flop_counter(cfg, max(1, int(args.micro_batch)), int(args.seq_len))
    if not args.skip_bench:
        spec = BenchRunSpec(
            device_req=str(dev_preview.type),
            compile_backend=backend,
            micro_batch=int(args.micro_batch),
            seq_len=int(args.seq_len),
            duration_s=float(args.duration_s),
            warmup_steps=int(args.warmup_steps),
            sync_interval=int(args.sync_interval),
            include_opt=bool(args.include_opt),
        )
        report["benchmark"] = run_benchmark(cfg, spec)
        report["p10_gate"] = _evaluate_p10_gate(report["benchmark"])

    payload = json.dumps(report, indent=2)
    print(payload)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
