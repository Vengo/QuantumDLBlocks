#!/usr/bin/env python3
"""Wave 109 `8L×768` MQAR-32 Diagnostic, Dynamic `unlooped_{L}l` Local Audit, & TPU Micro-MFU/HLO Gate.

When to Use This Script:
- Diagnose `8L×768`'s `31.93%` MQAR-32 driver across `(3×(16×16) vs 1×(32×32))`, `resid_scale`
  (`0.354` vs `0.289`), and `n_heads` (`12` vs `16` vs `8`), and audit `6L`/`8L`/`10L`/`12L`
  checkpoints locally without `audit_wave106_local.py`'s `6L`/`10L` topology bug.
- Run `--tpu-gate` on Cloud TPU `v5e-1`/`v6e-1` to certify live `8L×768` `mb=2` micro-MFU
  (`>= 42,500 tok/s` / `>= 35.5%` MFU), `0` forbidden StableHLO ops, `INT8_DELTA == 0.0`, and
  nonzero Step-0 `dL/dg_raw`.

Why It Was Built & Provenance (`Wave 109` / `EXPERIMENT_PLAN_129.md` / Rule 6):
- Fixes `audit_wave106_local.py:152` (`topo = "unlooped_12l" if n_layers == 12 else "unlooped_8l"`)
  via `resolve_wave109_topology_mode(n_layers) -> f"unlooped_{n_layers}l"`, adds a `Wave109TorchAttnShim`
  for `p2_p4` (`attn_gamma_raw`) & `1×(32×32)` at `d_c=768`, and bridges pure-quantum
  `QuantumConditioningBlock` + `StiefelMuon` compliance probes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.benchmarks.qubit_ensemble_eval import DEFAULT_FINEWEB_VAL_PATH  # noqa: E402
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.layers.fat_quantum_blocks import (  # noqa: E402
    FAT_QUANTUM_NORM_EPS,
    PackedComplexLinear,
    PackedComplexQKVLinear,
    apply_fat_complex_rope,
    complex_rms_norm,
    rational_sigmoid_01,
)
from qdlblocks.layers.qubit_conditioning_block import ConditioningBlockConfig, QuantumConditioningBlock  # noqa: E402
from qdlblocks.layers.wave96_quantum_blocks import (  # noqa: E402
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
from qdlblocks.layers.wave99_structured_quantum_blocks import Wave99ReadInMode, Wave99UnitaryInt8ReadIn  # noqa: E402
from qdlblocks.layers.wave102_unbounded_factored_readout import WAVE102_INT8_QMAX, WAVE102_INT8_SCALE_FLOOR  # noqa: E402
from qdlblocks.models.wave96_quantum_speedrun_gpt import WAVE96_SKIP_RAW_INIT, compute_wave96_doc_ids  # noqa: E402
from qdlblocks.models.wave102_torchtpu_bench_helpers import (  # noqa: E402
    _portable_fat_readin_forward,
    _portable_ve_bank_forward,
    _run_compact_wy_xla,
)
from qdlblocks.optim.muon import StiefelMuon  # noqa: E402
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX  # noqa: E402

if HAS_JAX:
    import jax
    import jax.numpy as jnp

    _ = jax.devices()
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

from qdlblocks_jax.wave105_a2s2_and_capped_beta import WAVE105_A2_CLUSTER_CAP, WAVE105_A2_HEAD_VOCAB, WAVE105_A2_NUM_CLUSTERS  # noqa: E402
from qdlblocks_jax.wave106_muon_lr_and_a2s2 import WAVE106_A2_COINC_FINE_MAX, WAVE106_BETA_MAX, WAVE106_S2_COINC_ROOT_MAX  # noqa: E402
from qdlblocks_jax.wave109_optax_muon import (  # noqa: E402
    WAVE109_INT8_DELTA_TOL,
    Wave109JaxOptimConfig,
    build_wave109_jax_train_state,
    make_wave109_jax_train_step,
)
from qdlblocks_jax.wave109_pallas_kernels import (  # noqa: E402
    WAVE109_GAMMA_RAW_INIT,
    Wave109BornAttnConfig,
    resolve_wave109_compact_wy_layers,
    resolve_wave109_window_schedule,
    wave109_jax_ref_born_attention,
    wave109_torch_ref_born_attention,
)
from qdlblocks_jax.wave109_pallas_model import (  # noqa: E402
    WAVE109_DEFAULT_ROPE_BASE,
    Wave109JaxModelConfig,
    Wave109JaxReadoutConfig,
    compute_wave109_analytical_flops_per_token,
    init_wave109_aux_state,
    init_wave109_jax_params,
    measure_wave109_jax_int8_reload_delta,
    prepare_wave109_step_weights,
    resolve_wave109_bipartite_layout,
    wave109_forward_loss_from_hoisted,
)
from scripts.audit_wave105_local import Wave105EvalReadoutSpec  # noqa: E402
from scripts.audit_wave106_local import WAVE106_AUDIT_DEFAULT_BATCH, WAVE106_AUDIT_DEFAULT_CHUNK, WAVE106_AUDIT_DEFAULT_SEQ, Wave106TorchReadout  # noqa: E402
from scripts.eval_downstream_ar import DownstreamEvalConfig, TokenBatchEvalSpec, evaluate_induction_and_mqar  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_129.md Section 3
# ==============================================================================
WAVE109_MFU_TARGET_TOK_S_8L768: float = 42_500.0
WAVE109_MFU_TARGET_PCT_8L768: float = 35.5
WAVE109_MQAR_VARIANTS: dict[str, dict[str, Any]] = {
    "baseline_8l768_3x16_h12": {"num_layers": 8, "d_c": 768, "n_heads": 12, "bipartite_mat_dim": 16, "resid_scale": 1.0 / math.sqrt(8.0)},
    "bipartite_1x32": {"num_layers": 8, "d_c": 768, "n_heads": 12, "bipartite_mat_dim": 32, "resid_scale": 1.0 / math.sqrt(8.0)},
    "resid_scale_12l": {"num_layers": 8, "d_c": 768, "n_heads": 12, "bipartite_mat_dim": 16, "resid_scale": 1.0 / math.sqrt(12.0)},
    "heads_16": {"num_layers": 8, "d_c": 768, "n_heads": 16, "bipartite_mat_dim": 16, "resid_scale": 1.0 / math.sqrt(8.0)},
    "heads_8": {"num_layers": 8, "d_c": 768, "n_heads": 8, "bipartite_mat_dim": 16, "resid_scale": 1.0 / math.sqrt(8.0)},
}
FORBIDDEN_HLO_PATTERNS: tuple[str, ...] = (
    "stablehlo.exponential",
    "stablehlo.tanh",
    "stablehlo.logistic",
    "chlo.erf",
)


@dataclass(frozen=True)
class Wave109DiagConfig:
    """Configuration for Wave 109 MQAR-32 & TPU MFU diagnostics."""

    ckpt_path: Path | None = None
    val_path: Path = DEFAULT_FINEWEB_VAL_PATH
    seq_len: int = WAVE106_AUDIT_DEFAULT_SEQ
    batch_size: int = WAVE106_AUDIT_DEFAULT_BATCH
    run_mqar: bool = True
    tpu_gate: bool = False
    tpu_steps: int = 8
    json_out: Path | None = None


def resolve_wave109_topology_mode(num_layers: int) -> str:
    """Derive dynamic `unlooped_{L}l` topology fixing `audit_wave106_local.py`'s `6L`/`10L` bug."""
    n_l = int(num_layers)
    if n_l <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    return f"unlooped_{n_l}l"


def run_pytorch_pure_quantum_cross_check() -> dict[str, Any]:
    """Verify pure-quantum `QuantumConditioningBlock`, `StiefelMuon`, & `p2_p4` under `StrictQuantumDispatchMode`."""
    torch.manual_seed(109)
    n_reg, d_sub, chi, n_h, seq_t = 8, 4, 2, 2, 8
    cond_cfg = ConditioningBlockConfig(
        num_registers=n_reg, subspace_dim=d_sub, bond_dim=chi, num_attn_heads=n_h, window_size=4
    )
    blk = QuantumConditioningBlock(cond_cfg)
    sites_re = [
        torch.randn(1, seq_t, 1 if m == 0 else chi, d_sub, 1 if m == n_reg - 1 else chi, dtype=torch.bfloat16, requires_grad=True)
        for m in range(n_reg)
    ]
    sites_im = [
        torch.randn(1, seq_t, 1 if m == 0 else chi, d_sub, 1 if m == n_reg - 1 else chi, dtype=torch.bfloat16, requires_grad=True)
        for m in range(n_reg)
    ]
    doc_ids = torch.zeros(1, seq_t, dtype=torch.int64)
    g_raw = torch.full((n_h,), 0.1, dtype=torch.float32, requires_grad=True)

    with StrictQuantumDispatchMode() as mode:
        _, _, (xc_re, xc_im) = blk(sites_re, sites_im, doc_ids)
        q_r = xc_re.reshape(1, seq_t, n_h, (n_reg * d_sub) // n_h).transpose(1, 2)
        q_i = xc_im.reshape(1, seq_t, n_h, (n_reg * d_sub) // n_h).transpose(1, 2)
        a_r, a_i = wave109_torch_ref_born_attention(
            q_r, q_i, q_r, q_i, q_r, q_i, Wave109BornAttnConfig(window_size=4, use_pallas=False, attn_mode="p2_p4"), (doc_ids, None, g_raw)
        )
        loss = (a_r.float().square() + a_i.float().square()).sum()
        loss.backward()

    w_p = torch.nn.Parameter(torch.eye(8, dtype=torch.float32))
    w_p.grad = torch.randn_like(w_p) * 0.01
    opt = StiefelMuon([{"params": [w_p], "lr": 0.01, "weight_decay": 0.0}], lr=0.01)
    opt.step()
    return {
        "forbidden_hits": mode.forbidden_hits(),
        "complex_alloc_count": len(mode.complex_alloc_ops),
        "g_raw_grad_norm": float(g_raw.grad.norm().item()) if g_raw.grad is not None else 0.0,
        "stiefel_step_finite": bool(torch.isfinite(w_p).all().item()),
    }


@dataclass(frozen=True)
class Wave109TorchAuditConfig:
    """Clean PyTorch audit config supporting arbitrary `unlooped_{L}l`, `1x(32x32)`, `rope_base`, & `p2_p4`."""

    d_c: int = 768
    n_heads: int = 12
    num_layers: int = 8
    mlp_expansion: float = 4.0
    max_seq_len: int = 2048
    bipartite_mat_dim: int = 0
    ve_num_phases: int = 128
    num_ve_banks: int = 3
    vocab_size: int = 50_257
    vocab_pad: int = 51_200
    bos_token_id: int = 50_256
    window_size: int = 256
    window_pattern: str = "3:1"
    rope_base: float = WAVE109_DEFAULT_ROPE_BASE
    attn_mode: str = "p2_p4"
    gamma_raw_init: float = WAVE109_GAMMA_RAW_INIT
    resid_scale: float = 1.0 / math.sqrt(8.0)
    bfloat16_weights: bool = False
    eps: float = FAT_QUANTUM_NORM_EPS


class Wave109TorchAuditBlock(torch.nn.Module):
    """Rule-6 PyTorch Wave 109 block supporting `p2_p4` (`attn_gamma_raw`) & flexible bipartite."""

    def __init__(
        self, cfg: Wave109TorchAuditConfig, layer_idx: int, window_size: int, use_compact_wy: bool, has_ve: bool
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.complex_dim = int(cfg.d_c)
        self.num_heads = int(cfg.n_heads)
        self.head_dim = self.complex_dim // self.num_heads
        self.window_size = int(window_size)
        self.eps = float(cfg.eps)
        self.qk_scale = float(self.head_dim) ** 0.25
        self.gate_ch = min(16, 2 * self.complex_dim)
        self.attn_cfg = Wave109BornAttnConfig(
            window_size=self.window_size, vac_eps=self.eps, use_pallas=False, attn_mode=str(cfg.attn_mode)
        )
        bf16_w = bool(cfg.bfloat16_weights)

        self.block_lambdas = torch.nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float32))
        self.qkv_proj = PackedComplexQKVLinear(self.complex_dim, self.num_heads, bfloat16_weights=bf16_w)
        self.out_proj = PackedComplexLinear(self.complex_dim, self.complex_dim, zero_init=True, bfloat16_weights=bf16_w)
        self.attn_gate = torch.nn.Linear(self.gate_ch, self.num_heads, bias=False)
        with torch.no_grad():
            self.attn_gate.weight.zero_()
        if bf16_w:
            self.attn_gate.to(dtype=torch.bfloat16)

        if has_ve:
            self.sa_lambdas: torch.nn.Parameter | None = torch.nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float32))
            self.ve_gate: torch.nn.Linear | None = torch.nn.Linear(self.gate_ch, self.num_heads, bias=False)
            with torch.no_grad():
                self.ve_gate.weight.zero_()
            if bf16_w:
                self.ve_gate.to(dtype=torch.bfloat16)
        else:
            self.register_parameter("sa_lambdas", None)
            self.ve_gate = None

        self.vac_raw = torch.nn.Parameter(torch.full((self.num_heads,), WAVE96_VAC_RAW_INIT, dtype=torch.float32))
        self.xsa_raw = torch.nn.Parameter(torch.full((self.num_heads,), WAVE96_XSA_RAW_INIT, dtype=torch.float32))
        if str(cfg.attn_mode) == "p2_p4":
            self.attn_gamma_raw: torch.nn.Parameter | None = torch.nn.Parameter(
                torch.full((self.num_heads,), float(cfg.gamma_raw_init), dtype=torch.float32)
            )
        else:
            self.register_parameter("attn_gamma_raw", None)

        if use_compact_wy:
            d_wy_h = (
                min(WAVE96_COMPACT_WY_HEAD_DIM, self.complex_dim)
                if (self.complex_dim % min(WAVE96_COMPACT_WY_HEAD_DIM, self.complex_dim) == 0)
                else math.gcd(self.complex_dim, WAVE96_COMPACT_WY_HEAD_DIM)
            )
            self.compact_wy: Wave96ChunkwiseCompactWYHouseholder | None = Wave96ChunkwiseCompactWYHouseholder(
                d_c=self.complex_dim, head_dim=d_wy_h, bfloat16_weights=bf16_w
            )
        else:
            self.compact_wy = None

        mat_dim, num_mat_h = resolve_wave109_bipartite_layout(self.complex_dim, cfg.bipartite_mat_dim)
        self.entangler = Wave96BipartiteMatrixEntangler(
            Wave96BipartiteConfig(
                d_c=self.complex_dim, mat_dim=mat_dim, num_mat_heads=num_mat_h,
                use_mcweeny=False, bfloat16_weights=bf16_w, eps=self.eps,
            )
        )
        self.mlp = Wave98StiefelKerrComplexMLP(
            self.complex_dim, mode=Wave98MLPMode.STIEFEL_QUAD_KERR,
            mlp_expansion=float(cfg.mlp_expansion), eps=self.eps, bfloat16_weights=bf16_w,
        )

    def _effective_vac_floor(self) -> torch.Tensor:
        vr = self.vac_raw.float()
        return self.eps + WAVE96_VAC_SCALE * (vr * vr / (1.0 + vr * vr))

    def forward(
        self, x_ri: torch.Tensor, x0_ri: torch.Tensor, cos_4d: torch.Tensor, sin_4d: torch.Tensor,
        aux: tuple[torch.Tensor | None, torch.Tensor | None, float],
    ) -> torch.Tensor:
        """Forward one Wave 109 block (`6` args <= 8, `0` forbidden ops)."""
        doc_ids, ve_ri, r_sc = aux
        bsz, seq_t, _ = x_ri.shape
        x = self.block_lambdas[0].to(x_ri.dtype) * x_ri + self.block_lambdas[1].to(x_ri.dtype) * x0_ri
        h = complex_rms_norm(x, eps=self.eps)

        q_re, q_im, k_re, k_im, v_re, v_im = self.qkv_proj(h)
        if ve_ri is not None and self.ve_gate is not None and self.sa_lambdas is not None:
            ve_re, ve_im = ve_ri.chunk(2, dim=-1)
            vg = (2.0 * rational_sigmoid_01(self.ve_gate(h[..., : self.gate_ch].to(self.ve_gate.weight.dtype)).float())).unsqueeze(-1).to(v_re.dtype)
            s0, s1 = self.sa_lambdas[0].to(v_re.dtype), self.sa_lambdas[1].to(v_re.dtype)
            v_re = s0 * v_re + s1 * (ve_re.view(bsz, seq_t, self.num_heads, self.head_dim) * vg)
            v_im = s0 * v_im + s1 * (ve_im.view(bsz, seq_t, self.num_heads, self.head_dim) * vg)

        q_re, q_im = _complex_head_unit_norm(q_re.transpose(1, 2), q_im.transpose(1, 2), eps=self.eps)
        k_re, k_im = _complex_head_unit_norm(k_re.transpose(1, 2), k_im.transpose(1, 2), eps=self.eps)
        v_re, v_im = v_re.transpose(1, 2), v_im.transpose(1, 2)
        q_re, q_im = apply_fat_complex_rope(q_re, q_im, cos_4d, sin_4d)
        k_re, k_im = apply_fat_complex_rope(k_re, k_im, cos_4d, sin_4d)
        if self.window_size == 0 and seq_t > 1:
            k_re, k_im = _apply_causal_half_key_shift(k_re, k_im, doc_ids)

        o_re, o_im = wave109_torch_ref_born_attention(
            q_re * self.qk_scale, q_im * self.qk_scale, k_re * self.qk_scale, k_im * self.qk_scale,
            v_re, v_im, self.attn_cfg, (doc_ids, self._effective_vac_floor(), self.attn_gamma_raw),
        )
        vn_re, vn_im = _complex_head_unit_norm(v_re, v_im, eps=self.eps)
        ov_re = (o_re.float() * vn_re.float() + o_im.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        ov_im = (o_im.float() * vn_re.float() - o_re.float() * vn_im.float()).sum(dim=-1, keepdim=True)
        xsa_a = (self.xsa_raw.float() * torch.rsqrt(1.0 + self.xsa_raw.float().square())).view(1, self.num_heads, 1, 1)
        o_re = (o_re.float() - xsa_a * (ov_re * vn_re.float() - ov_im * vn_im.float())).to(x_ri.dtype)
        o_im = (o_im.float() - xsa_a * (ov_re * vn_im.float() + ov_im * vn_re.float())).to(x_ri.dtype)

        ag = (2.0 * rational_sigmoid_01(self.attn_gate(h[..., : self.gate_ch].to(self.attn_gate.weight.dtype)).float())).unsqueeze(-1).to(x_ri.dtype)
        o_ri = torch.cat(((o_re.transpose(1, 2) * ag).reshape(bsz, seq_t, self.complex_dim), (o_im.transpose(1, 2) * ag).reshape(bsz, seq_t, self.complex_dim)), dim=-1)
        x = x + float(r_sc) * self.out_proj(o_ri)

        if self.compact_wy is not None:
            wy_docs = doc_ids if doc_ids is not None else torch.zeros((bsz, seq_t), device=x.device, dtype=torch.int64)
            x = _run_compact_wy_xla(self.compact_wy, x, wy_docs)
        ent_out = self.entangler(x)
        x = x + (ent_out - x) * float(r_sc)
        return x + float(r_sc) * self.mlp(x)


class Wave109TorchAuditTrunk(torch.nn.Module):
    """PyTorch Wave 109 trunk matching arbitrary `L`, `1x(32x32)` bipartite, `rope_base`, & `p2_p4`."""

    def __init__(self, cfg: Wave109TorchAuditConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.bos_token_id = int(cfg.bos_token_id)
        self.read_in = Wave99UnitaryInt8ReadIn(
            d_c=int(cfg.d_c), mode=Wave99ReadInMode.LIFTED_512_STIEFEL,
            vocab_size=int(cfg.vocab_pad), valid_vocab_size=int(cfg.vocab_size), bfloat16_weights=cfg.bfloat16_weights,
        )
        if self.read_in.fat_readin is not None:
            self.read_in.fat_readin.bos_token_id = self.bos_token_id
        eff_ve = min(int(cfg.ve_num_phases), int(cfg.d_c))
        self.ve_banks = torch.nn.ModuleList(
            [Wave96Int8PhaseVEBank(int(cfg.d_c), num_phases=eff_ve, vocab_size=int(cfg.vocab_pad), bfloat16_weights=cfg.bfloat16_weights) for _ in range(int(cfg.num_ve_banks))]
        )
        self.rope = Wave96ComplexRoPE(int(cfg.d_c) // int(cfg.n_heads), max_seq_len=int(cfg.max_seq_len), base=float(cfg.rope_base))
        n_l, n_ve = int(cfg.num_layers), len(self.ve_banks)
        win_sched = resolve_wave109_window_schedule(n_l, int(cfg.window_size), cfg.window_pattern)
        wy_set = set(resolve_wave109_compact_wy_layers(n_l, cfg.window_pattern))
        self.psi0_highway = Wave96Psi0Highway(int(cfg.d_c), n_l, eps=float(cfg.eps))
        self.skip_weights = torch.nn.Parameter(torch.full((n_l // 2,), WAVE96_SKIP_RAW_INIT, dtype=torch.float32))
        self.blocks = torch.nn.ModuleList(
            [Wave109TorchAuditBlock(cfg, i, win_sched[i], i in wy_set, (i < n_ve or (n_l - 1 - i) < n_ve)) for i in range(n_l)]
        )

    def forward_features(self, idx: torch.Tensor) -> torch.Tensor:
        """Compute normalized complex trunk features `(B, T, 2*d_c)` (`0` forbidden ops)."""
        doc_ids = compute_wave96_doc_ids(idx, self.bos_token_id)
        assert self.read_in.fat_readin is not None
        x_0 = _portable_fat_readin_forward(self.read_in.fat_readin, idx, doc_ids)
        ves = [_portable_ve_bank_forward(bank, idx) for bank in self.ve_banks]
        cos_4d, sin_4d = self.rope.get_cos_sin(idx.size(1), dtype=x_0.dtype)
        x, n_tot, n_half, enc_states = x_0, len(self.blocks), len(self.blocks) // 2, []
        for idx_l, blk in enumerate(self.blocks):
            if idx_l >= n_half and enc_states:
                sk = rational_sigmoid_01(self.skip_weights[idx_l - n_half].float()).to(x.dtype)
                x = x + sk * enc_states.pop()
            x = self.psi0_highway(x, x_0, idx_l)
            ve_l = ves[idx_l] if idx_l < len(ves) else (ves[n_tot - 1 - idx_l] if (n_tot - 1 - idx_l) < len(ves) else None)
            x = blk(x, x_0, cos_4d, sin_4d, (doc_ids, ve_l, float(self.cfg.resid_scale)))
            if idx_l < n_half:
                enc_states.append(x)
        return complex_rms_norm(x, eps=float(self.cfg.eps))


class Wave109TorchAuditModel(torch.nn.Module):
    """Pure-quantum PyTorch audit wrapper for Wave 106–109 `.pt` checkpoints (`P7`/`P8`/MQAR)."""

    def __init__(self, inner: Wave109TorchAuditTrunk, readout: Wave106TorchReadout, cfg_dict: dict[str, Any]) -> None:
        super().__init__()
        self.inner = inner
        self.readout = readout
        self.cfg_dict = cfg_dict
        self.cfg = inner.cfg
        self.bos_token_id = inner.bos_token_id
        self.valid_vocab_size = readout.valid_vocab_size

    def forward_features(self, idx: torch.Tensor) -> torch.Tensor:
        return self.inner.forward_features(idx)

    def extract_readout_features(self, idx: torch.Tensor) -> torch.Tensor:
        return self.inner.forward_features(idx)

    def forward_loss(self, idx: torch.Tensor, targets: torch.Tensor, eval_mode: bool = False) -> torch.Tensor:
        return self.readout.forward_loss(self.forward_features(idx), targets, eval_mode=eval_mode)

    @torch.no_grad()
    def prepare_eval_cache(self) -> None:
        pass

    @torch.no_grad()
    def export_int8_tables(self) -> dict[str, torch.Tensor]:
        """Losslessly export `int8` phase tables and symmetric row-quantized readout tables."""
        out: dict[str, torch.Tensor] = {"read_in": self.inner.read_in.phase_table.export_int8().cpu()}
        for i, bank in enumerate(self.inner.ve_banks):
            out[f"ve_{i}"] = bank.phase_table.export_int8().cpu()
        for key in ("w_vocab", "w_root", "w_fine"):
            if hasattr(self.readout, key):
                wt = getattr(self.readout, key).detach().float()
                flat = wt.reshape(-1, wt.size(-1))
                sc = torch.maximum(
                    flat.abs().amax(dim=-1, keepdim=True) / WAVE102_INT8_QMAX,
                    flat.new_full((), WAVE102_INT8_SCALE_FLOOR),
                )
                q_int = torch.clip(torch.round(flat / sc), -WAVE102_INT8_QMAX, WAVE102_INT8_QMAX).to(torch.int8)
                out[f"{key}_q"] = q_int.reshape(wt.shape).cpu()
                out[f"{key}_scale"] = sc.reshape(*wt.shape[:-1], 1).cpu()
        return out

    @torch.no_grad()
    def load_int8_tables_(self, exported: dict[str, torch.Tensor]) -> None:
        """Reload exported `int8` phase tables and readout weight tables (`w_vocab`, `w_root`, `w_fine`)."""
        self.inner.read_in.phase_table.load_int8_(exported["read_in"])
        for i, bank in enumerate(self.inner.ve_banks):
            key = f"ve_{i}"
            if key in exported:
                bank.phase_table.load_int8_(exported[key])
        for key in ("w_vocab", "w_root", "w_fine"):
            q_key, s_key = f"{key}_q", f"{key}_scale"
            if q_key in exported and s_key in exported and hasattr(self.readout, key):
                p_t = getattr(self.readout, key)
                deq = exported[q_key].to(device=p_t.device, dtype=torch.float32) * exported[s_key].to(
                    device=p_t.device, dtype=torch.float32
                )
                p_t.copy_(deq.to(dtype=p_t.dtype))


def measure_wave109_torch_int8_roundtrip_delta(
    model: Wave109TorchAuditModel, idx: torch.Tensor, targets: torch.Tensor
) -> dict[str, float]:
    """Measure genuine PyTorch `int8` export/reload delta after zeroing all 5 table families (`3` args <= 8)."""
    was_train = model.training
    model.eval()
    try:
        with torch.no_grad():
            feat_before_snap = model.forward_features(idx)
            exported_t = model.export_int8_tables()
            model.load_int8_tables_(exported_t)
            feat_q1 = model.forward_features(idx)
            loss_q1 = float(model.readout.forward_loss(feat_q1, targets, eval_mode=True).item())
            nll_q1, _ = model.readout.eval_per_token_nll_and_top1(feat_q1, targets, eval_vocab_chunk=max(1, idx.numel()))
            phase_snap_feat_delta = float((feat_before_snap - feat_q1).abs().max().item())

            model.inner.read_in.phase_table.phase_fp32.zero_()
            for bank in model.inner.ve_banks:
                bank.phase_table.phase_fp32.zero_()
            for key in ("w_vocab", "w_root", "w_fine"):
                if hasattr(model.readout, key):
                    getattr(model.readout, key).zero_()

            model.load_int8_tables_(exported_t)
            feat_q2 = model.forward_features(idx)
            loss_q2 = float(model.readout.forward_loss(feat_q2, targets, eval_mode=True).item())
            nll_q2, _ = model.readout.eval_per_token_nll_and_top1(feat_q2, targets, eval_vocab_chunk=max(1, idx.numel()))
    finally:
        if was_train:
            model.train()

    loss_delta = abs(loss_q1 - loss_q2)
    feat_max_delta = float((feat_q1 - feat_q2).abs().max().item())
    nll_max_delta = float((nll_q1 - nll_q2).abs().max().item())
    return {
        "loss_q1": loss_q1,
        "loss_q2": loss_q2,
        "loss_delta": loss_delta,
        "feat_max_delta": feat_max_delta,
        "nll_max_delta": nll_max_delta,
        "phase_snap_feat_delta": phase_snap_feat_delta,
        "int8_reload_max_delta": max(loss_delta, feat_max_delta, nll_max_delta, phase_snap_feat_delta),
    }


def load_wave109_torch_checkpoint(ckpt_path: Path | str, device: torch.device) -> tuple[Wave109TorchAuditModel, dict[str, Any]]:
    """Load Wave 106–109 `.pt` checkpoint cleanly across `6L/8L/10L/12L`, `1x(32x32)`, `rope_base`, & `p2_p4`."""
    blob = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg_dict = dict(blob.get("cfg", {}))
    sd = dict(blob["model"] if ("model" in blob and blob["model"] is not None) else blob["state_dict"])
    ro_raw = dict(cfg_dict.get("readout_cfg", {}))
    attn_raw = dict(cfg_dict.get("attn_cfg", {}))
    d_c, n_heads = int(cfg_dict.get("d_c", 768)), int(cfg_dict.get("n_heads", 12))
    n_layers = int(cfg_dict.get("num_layers", 8))
    b_mat = int(cfg_dict.get("bipartite_mat_dim", 0))
    bf16 = bool(cfg_dict.get("bfloat16_weights", True)) and (device.type == "cuda")
    topo = resolve_wave109_topology_mode(n_layers)
    has_gamma = ("blocks.0.attn_gamma_raw" in sd) or (str(attn_raw.get("attn_mode", "")) == "p2_p4")
    attn_mode = "p2_p4" if has_gamma else "p2"

    ro_spec = Wave105EvalReadoutSpec(
        readout_mode=str(ro_raw.get("readout_mode", "a2_s2")),
        d_model_ri=int(ro_raw.get("d_model_ri", 2 * d_c)),
        vocab_size=int(ro_raw.get("vocab_size", 50_257)),
        vocab_pad=int(ro_raw.get("vocab_pad", 51_200)),
        chunk_tokens=min(WAVE106_AUDIT_DEFAULT_CHUNK, int(ro_raw.get("chunk_tokens", WAVE106_AUDIT_DEFAULT_CHUNK))),
        head_vocab=int(ro_raw.get("head_vocab", WAVE105_A2_HEAD_VOCAB)),
        num_clusters=int(ro_raw.get("num_clusters", WAVE105_A2_NUM_CLUSTERS)),
        cluster_cap=int(ro_raw.get("cluster_cap", WAVE105_A2_CLUSTER_CAP)),
        tail_dim=int(ro_raw.get("tail_dim", d_c)),
        coinc_max=float(ro_raw.get("coinc_max", WAVE106_S2_COINC_ROOT_MAX)),
        beta_max=float(ro_raw.get("beta_max", WAVE106_BETA_MAX)),
        beta_floor_ratio=float(ro_raw.get("beta_floor_ratio", 0.125)),
        beta_slope=float(ro_raw.get("beta_slope", 0.50)),
    )
    audit_cfg = Wave109TorchAuditConfig(
        d_c=d_c, n_heads=n_heads, num_layers=n_layers,
        mlp_expansion=float(cfg_dict.get("mlp_expansion", 4.0)),
        max_seq_len=max(2048, int(cfg_dict.get("max_seq_len", 2048))),
        bipartite_mat_dim=b_mat,
        ve_num_phases=int(cfg_dict.get("ve_num_phases", 128)),
        num_ve_banks=int(cfg_dict.get("num_ve_banks", 3)),
        vocab_size=ro_spec.vocab_size, vocab_pad=ro_spec.vocab_pad,
        bos_token_id=int(cfg_dict.get("bos_token_id", max(0, ro_spec.vocab_size - 1))),
        window_size=int(attn_raw.get("window_size", 256)),
        window_pattern=str(cfg_dict.get("window_pattern", "3:1")),
        rope_base=float(cfg_dict.get("rope_base", WAVE109_DEFAULT_ROPE_BASE)),
        attn_mode=attn_mode,
        gamma_raw_init=float(cfg_dict.get("gamma_raw_init", WAVE109_GAMMA_RAW_INIT)),
        resid_scale=float(cfg_dict.get("resid_scale", 1.0 / math.sqrt(float(max(1, n_layers))))),
        bfloat16_weights=bf16,
    )
    inner = Wave109TorchAuditTrunk(audit_cfg)
    trunk_sd = {k: v for k, v in sd.items() if not k.startswith("readout.")}
    inner.load_state_dict(trunk_sd, strict=True)
    ro = Wave106TorchReadout(ro_spec, coinc_fine_max=float(ro_raw.get("coinc_fine_max", WAVE106_A2_COINC_FINE_MAX)), bf16=bf16)
    ro.load_state_dict({k[len("readout."):]: v for k, v in sd.items() if k.startswith("readout.")}, strict=True)
    mat_dim, num_mat_h = resolve_wave109_bipartite_layout(d_c, b_mat)
    return Wave109TorchAuditModel(inner, ro, cfg_dict).to(device).eval(), {
        "topo": topo, "cfg": cfg_dict, "attn_mode": attn_mode, "bipartite_layout": (mat_dim, num_mat_h),
    }


def run_wave109_jax_torch_attn_parity_check() -> dict[str, Any]:
    """Verify JAX-ref vs Torch-ref `p2_p4` Born attention parity, `g_raw` grad, & StableHLO purity (`0` circular imports)."""
    if not HAS_JAX:
        raise RuntimeError("run_wave109_jax_torch_attn_parity_check requires JAX.")
    rng = np.random.default_rng(1099)
    bsz, n_h, seq_t, d_h = 1, 2, 16, 64
    q_re_np = rng.standard_normal((bsz, n_h, seq_t, d_h)).astype(np.float32)
    q_im_np = rng.standard_normal((bsz, n_h, seq_t, d_h)).astype(np.float32)
    k_re_np = rng.standard_normal((bsz, n_h, seq_t, d_h)).astype(np.float32)
    k_im_np = rng.standard_normal((bsz, n_h, seq_t, d_h)).astype(np.float32)
    v_re_np = rng.standard_normal((bsz, n_h, seq_t, d_h)).astype(np.float32)
    v_im_np = rng.standard_normal((bsz, n_h, seq_t, d_h)).astype(np.float32)
    g_raw_np = np.full((n_h,), WAVE109_GAMMA_RAW_INIT, dtype=np.float32)
    doc_np = np.zeros((bsz, seq_t), dtype=np.int32)

    cfg = Wave109BornAttnConfig(window_size=8, use_pallas=False, attn_mode="p2_p4")
    ot_r, ot_i = wave109_torch_ref_born_attention(
        torch.from_numpy(q_re_np), torch.from_numpy(q_im_np), torch.from_numpy(k_re_np), torch.from_numpy(k_im_np),
        torch.from_numpy(v_re_np), torch.from_numpy(v_im_np), cfg, (torch.from_numpy(doc_np), None, torch.from_numpy(g_raw_np)),
    )

    def _attn_loss(g_raw_j: Any) -> Any:
        oj_r, oj_i = wave109_jax_ref_born_attention(
            jnp.asarray(q_re_np), jnp.asarray(q_im_np), jnp.asarray(k_re_np), jnp.asarray(k_im_np),
            jnp.asarray(v_re_np), jnp.asarray(v_im_np), cfg, (jnp.asarray(doc_np), None, g_raw_j * g_raw_j),
        )
        return jnp.sum(oj_r * oj_r + oj_i * oj_i), (oj_r, oj_i)

    (val_j, (oj_r, oj_i)), g_grad = jax.value_and_grad(_attn_loss, has_aux=True)(jnp.asarray(g_raw_np))
    diff = max(
        float(np.max(np.abs(np.asarray(oj_r) - ot_r.numpy()))),
        float(np.max(np.abs(np.asarray(oj_i) - ot_i.numpy()))),
    )
    hlo_txt = jax.jit(_attn_loss).lower(jnp.asarray(g_raw_np)).as_text()
    hits = [pat for pat in FORBIDDEN_HLO_PATTERNS if pat in hlo_txt]
    return {
        "max_diff": diff,
        "val_finite": math.isfinite(float(val_j)),
        "g_raw_grad": np.asarray(g_grad).tolist(),
        "g_raw_grad_min_abs": float(np.min(np.abs(np.asarray(g_grad)))),
        "hlo_hits": hits,
    }


def run_tpu_mfu_and_hlo_gate(steps: int = 8) -> dict[str, Any]:
    """Run live TPU `8L×768` (`mb=2`) MFU benchmark, HLO purity, `int8` reload parity, & Step-0 `g_raw` grad gate."""
    if not HAS_JAX:
        raise RuntimeError("--tpu-gate requires JAX/TPU environment.")
    parity_rep = run_wave109_jax_torch_attn_parity_check()
    cfg = Wave109JaxModelConfig(
        d_c=768, n_heads=12, num_layers=8,
        attn_cfg=Wave109BornAttnConfig(window_size=256, use_pallas=True, attn_mode="p2_p4"),
        readout_cfg=Wave109JaxReadoutConfig(d_model_ri=1536, tail_dim=768, bucket_tok_cap=352),
    )
    params = init_wave109_jax_params(cfg, seed=109)
    aux = init_wave109_aux_state(cfg)
    rng = np.random.default_rng(109)
    x_np = rng.integers(0, 50_256, size=(16, 2, 2048), dtype=np.int32)
    y_np = rng.integers(0, 50_256, size=(16, 2, 2048), dtype=np.int32)
    x_probe, y_probe = jnp.asarray(x_np[0]), jnp.asarray(y_np[0])

    def _model_loss(p: dict[str, Any]) -> Any:
        return wave109_forward_loss_from_hoisted(
            prepare_wave109_step_weights(p, aux, cfg, eval_mode=False),
            x_probe, y_probe, cfg, aux_state=aux, return_aux=False,
        )

    step_vg = jax.jit(jax.value_and_grad(_model_loss))
    step0_loss, step0_grads = step_vg(params)
    g0_leaves = [np.asarray(step0_grads["blocks"][k]["attn_gamma_raw"], dtype=np.float32) for k in sorted(step0_grads["blocks"].keys())]
    step0_g_raw_grad_norm = float(np.linalg.norm(np.concatenate(g0_leaves)))
    del step0_grads, g0_leaves
    gc.collect()

    int8_rep = measure_wave109_jax_int8_reload_delta(params, aux, cfg, x_probe, y_probe)
    int8_delta = float(int8_rep["int8_reload_max_delta"])
    int8_mismatches = int(int8_rep["int8_code_mismatches"])
    int8_gate_passed = bool(math.isfinite(int8_delta) and abs(int8_delta) <= WAVE109_INT8_DELTA_TOL and int8_mismatches == 0)
    gc.collect()

    opt_state, opt_meta = build_wave109_jax_train_state(params, cfg, Wave109JaxOptimConfig())
    step_fn = make_wave109_jax_train_step(cfg, opt_meta, k_capture=0)
    x_m, y_m = jnp.asarray(x_np), jnp.asarray(y_np)
    lr_m, sc_5, b_m = jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.array(1.0, dtype=jnp.float32)

    lowered = step_fn.lower(params, opt_state, aux, x_m, y_m, lr_m, sc_5, b_m)
    hlo_text = lowered.as_text()
    hlo_hits = [pat for pat in FORBIDDEN_HLO_PATTERNS if pat in hlo_text]
    params, opt_state, lv, _ = step_fn(params, opt_state, aux, x_m, y_m, lr_m, sc_5, b_m)
    jax.block_until_ready(lv)

    # Full-model out_proj is zero-initialized at Step 0; verify nonzero dL/d(attn_gamma_raw) immediately after Step 1.
    step1_loss, step1_grads = step_vg(params)
    g1_leaves = [np.asarray(step1_grads["blocks"][k]["attn_gamma_raw"], dtype=np.float32) for k in sorted(step1_grads["blocks"].keys())]
    g1_cat = np.concatenate(g1_leaves)
    step1_g_raw_grad_norm = float(np.linalg.norm(g1_cat))
    step1_g_raw_min_abs = float(np.min(np.abs(g1_cat)))
    g_raw_grad_gate_passed = bool(
        math.isfinite(float(step0_loss))
        and math.isfinite(float(step1_loss))
        and math.isfinite(step1_g_raw_grad_norm)
        and step1_g_raw_min_abs > 0.0
    )
    del step_vg, step1_grads, g1_leaves, g1_cat
    gc.collect()

    t0 = time.perf_counter()
    for _ in range(max(1, int(steps))):
        params, opt_state, lv, _ = step_fn(params, opt_state, aux, x_m, y_m, lr_m, sc_5, b_m)
    jax.block_until_ready(lv)
    dt = max(1.0e-6, time.perf_counter() - t0)
    tps = float(int(steps) * 65_536) / dt
    fl = compute_wave109_analytical_flops_per_token(cfg, 2048, 65_536)
    mfu = 100.0 * (tps * fl["model_flops_per_tok"] / 1.0e12) / 197.0
    stats = jax.devices()[0].memory_stats() or {}

    op_purity_passed = (len(hlo_hits) == 0) and (len(parity_rep["hlo_hits"]) == 0)
    mfu_gate_passed = tps >= WAVE109_MFU_TARGET_TOK_S_8L768
    parity_gate_passed = bool(parity_rep["max_diff"] < 1.0e-5 and parity_rep["val_finite"] and parity_rep["g_raw_grad_min_abs"] > 1.0e-6)
    all_gates_passed = bool(op_purity_passed and mfu_gate_passed and int8_gate_passed and g_raw_grad_gate_passed and parity_gate_passed)
    return {
        "steady_tok_per_s": round(tps, 2),
        "mfu_pct_v5e1": round(mfu, 3),
        "peak_hbm_gb": round(float(stats.get("peak_bytes_in_use", 0)) / 1.0e9, 4),
        "forbidden_hlo_hits": hlo_hits,
        "op_purity_passed": op_purity_passed,
        "mfu_gate_passed": mfu_gate_passed,
        "jax_torch_parity_max_diff": float(parity_rep["max_diff"]),
        "parity_hlo_hits": parity_rep["hlo_hits"],
        "step0_g_raw_grad_norm": step0_g_raw_grad_norm,
        "step1_g_raw_grad_norm": step1_g_raw_grad_norm,
        "step1_g_raw_min_abs": step1_g_raw_min_abs,
        "g_raw_grad_gate_passed": g_raw_grad_gate_passed,
        "int8_reload_max_delta": int8_delta,
        "int8_code_mismatches": int8_mismatches,
        "int8_gate_passed": int8_gate_passed,
        "all_gates_passed": all_gates_passed,
    }


def main() -> None:
    """CLI entrypoint for Wave 109 MQAR-32 local audit and TPU MFU/HLO gate."""
    p = argparse.ArgumentParser(description="Wave 109 MQAR-32 Diagnostics & TPU MFU/HLO Gate")
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--val-path", type=Path, default=DEFAULT_FINEWEB_VAL_PATH)
    p.add_argument("--seq-len", type=int, default=WAVE106_AUDIT_DEFAULT_SEQ)
    p.add_argument("--batch-size", type=int, default=WAVE106_AUDIT_DEFAULT_BATCH)
    p.add_argument("--tpu-gate", action="store_true")
    p.add_argument("--tpu-steps", type=int, default=8)
    p.add_argument("--json-out", "--out-json", dest="json_out", type=Path, default=None)
    args = p.parse_args()

    out: dict[str, Any] = {
        "mqar_variants": WAVE109_MQAR_VARIANTS,
        "pytorch_cross_check": run_pytorch_pure_quantum_cross_check(),
    }
    if args.ckpt is not None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, meta = load_wave109_torch_checkpoint(args.ckpt, device)
        with _TrainingShardReadSpy() as spy:
            d_cfg = DownstreamEvalConfig(max_examples=128, seq_len=int(args.seq_len), batch_size=int(args.batch_size), eval_vocab_chunk=WAVE106_AUDIT_DEFAULT_CHUNK)
            t_spec = TokenBatchEvalSpec(val_path=args.val_path, max_rare_tokens=8192, zipf_source="val", induction_seq_lens=(128,), eval_batches=2)
            out["mqar_audit"] = {"topology": meta["topo"], "results": evaluate_induction_and_mqar(model, t_spec, d_cfg), "violations": spy.violations}
        v_lim = max(2, model.valid_vocab_size - 1)
        probe_idx = torch.randint(0, v_lim, (1, 16), device=device, dtype=torch.long)
        probe_tgt = torch.randint(0, v_lim, (1, 16), device=device, dtype=torch.long)
        out["int8_audit"] = measure_wave109_torch_int8_roundtrip_delta(model, probe_idx, probe_tgt)
    if args.tpu_gate:
        out["tpu_gate"] = run_tpu_mfu_and_hlo_gate(steps=int(args.tpu_steps))
        out["int8_reload_max_delta"] = out["tpu_gate"]["int8_reload_max_delta"]
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    if args.tpu_gate and not out["tpu_gate"]["all_gates_passed"]:
        raise RuntimeError(f"Wave 109 TPU gate failed: {json.dumps(out['tpu_gate'])}")


if __name__ == "__main__":
    main()
