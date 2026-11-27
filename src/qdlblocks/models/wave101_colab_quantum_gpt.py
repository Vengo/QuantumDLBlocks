r"""Wave 101 Colab `G4 (96 GB)` / `A100 (80 GB)` Scaling Model & Progressive Batch Schedule (`Plan 121`).

When to Use This Building Block:
- Use `Wave101ColabQuantumGPT`, `build_wave101_optimizers`, and `resolve_wave101_batch_and_lr_stage`
  to scale Wave 100's winning power-of-2 `d_c = 1024` unified `32x32` bipartite quantum LM across
  `350M–900M` FineWeb tokens on high-VRAM GPUs (`G4 96 GB` / `A100 80 GB` / `H100 80 GB`):
  1. Raises `Wave98MultiFockReadout.beta_span` from `32.0 -> 64.0` ($\beta_{\max} = 86.63$ at
     `d_c = 1024`), eliminating the `48.89 / 54.63` (`89.5%`) late-run saturation caught in Wave 100.
  2. Implements the empirically calibrated `64K (0-65M) -> 128K (65M-200M) -> 256K (200M+)` batch
     ramp from `scripts/wave101_critical_batch_and_polar_cosine_probe.py` with decoupled LR scaling
     (`muon/phase`: `1.00 -> 1.25 -> 1.45`, `readout_head`: `1.00 -> 1.10 -> 1.15`).
  3. Supports linear warmup -> constant plateau -> `20%` WSD linear cooldown (for `>= 350M` runs)
     with exact checkpoint save/resume state.

Why It Was Built & Provenance (`EXPERIMENT_PLAN_121.md` / `Wave 101` / Rule 6):
- Clean, flag-free Wave 101 module composing `Wave100WideQuantumGPT` with zero edits to Waves
  95–100 or any of the `33` frozen legacy files.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn

from ..layers.fat_quantum_blocks import FAT_QUANTUM_NORM_EPS
from ..layers.wave96_quantum_blocks import WAVE96_BOS_TOKEN_ID
from ..layers.wave98_multi_fock_readout import WAVE98_PADDED_VOCAB_SIZE, WAVE98_VALID_VOCAB_SIZE
from ..models.wave96_quantum_speedrun_gpt import WAVE96_V75_VE_BANKS, WAVE96_V75_WINDOW_SIZE
from ..models.wave100_wide_quantum_gpt import (
    WAVE100_BASE_WIDTH_REF,
    WAVE100_BIPARTITE_MAT_32,
    WAVE100_DEFAULT_MAX_SEQ_LEN,
    WAVE100_HEAD_DIM_FIXED,
    Wave100WideQuantumConfig,
    Wave100WideQuantumGPT,
    partition_wave100_parameters,
)
from ..optim.compiled_batched_polar_express import (
    COMPILED_ADAM_BETA1,
    COMPILED_ADAM_BETA2,
    COMPILED_ADAM_EPS,
    CompiledBatchedStiefelMuon,
)
from ..optim.wave96_optimizers import Wave96CompiledBatchedStiefelMuon, Wave96OptConfig

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_121.md Section 4
# ==============================================================================
WAVE101_BETA_SPAN_WIDE: float = 128.0
WAVE101_VE_PHASES_128: int = 128
WAVE101_READOUT_CHUNK_COLAB: int = 4096
WAVE101_BATCH_STAGE1_TOKENS: int = 65_536
WAVE101_BATCH_STAGE2_TOKENS: int = 131_072
WAVE101_BATCH_STAGE3_TOKENS: int = 262_144
WAVE101_RAMP_STAGE1_END: int = 65_536_000
WAVE101_RAMP_STAGE2_END: int = 200_000_000
WAVE101_MUON_RAMP_MULTS: tuple[float, float, float] = (1.00, 1.25, 1.45)
WAVE101_HEAD_RAMP_MULTS: tuple[float, float, float] = (1.00, 1.10, 1.15)
WAVE101_WSD_MIN_LR_RATIO: float = 0.02
WAVE101_DEFAULT_WARMUP_STEPS: int = 100


@dataclass(frozen=True)
class Wave101ColabQuantumConfig:
    """Master configuration for `Wave101ColabQuantumGPT` (`Wave 101` / `Plan 121`)."""

    complex_dim: int = 1024
    num_layers: int = 8
    num_heads: int = 1024 // WAVE100_HEAD_DIM_FIXED
    ve_num_phases: int = WAVE101_VE_PHASES_128
    bipartite_mat_dim: int = WAVE100_BIPARTITE_MAT_32
    beta_span: float = WAVE101_BETA_SPAN_WIDE
    num_ve_banks: int = WAVE96_V75_VE_BANKS
    window_size: int = WAVE96_V75_WINDOW_SIZE
    max_seq_len: int = WAVE100_DEFAULT_MAX_SEQ_LEN
    vocab_size: int = WAVE98_PADDED_VOCAB_SIZE
    valid_vocab_size: int = WAVE98_VALID_VOCAB_SIZE
    bos_token_id: int = WAVE96_BOS_TOKEN_ID
    readout_chunk_tokens: int = WAVE101_READOUT_CHUNK_COLAB
    bfloat16_weights: bool = True
    use_triton_attn: bool = True
    use_triton_ce: bool = True
    eps: float = FAT_QUANTUM_NORM_EPS


@dataclass(frozen=True)
class Wave101ScheduleSpec:
    """Progressive batch & WSD cooldown schedule specification (`<= 8` fields, Rule 2)."""

    target_tokens: int = 350_000_000
    warmup_steps: int = WAVE101_DEFAULT_WARMUP_STEPS
    cooldown_fraction: float = 0.20
    stage1_end_tokens: int = WAVE101_RAMP_STAGE1_END
    stage2_end_tokens: int = WAVE101_RAMP_STAGE2_END
    max_batch_tokens: int = WAVE101_BATCH_STAGE3_TOKENS
    min_lr_ratio: float = WAVE101_WSD_MIN_LR_RATIO


@dataclass(frozen=True)
class Wave101StepControls:
    """Per-step batch size and decoupled `(muon/phase, head)` LR multipliers."""

    batch_tokens: int
    muon_lr_mult: float
    head_lr_mult: float
    wsd_mult: float
    stage_idx: int


def resolve_wave101_step_controls(
    step: int,
    tokens_seen: int,
    spec: Wave101ScheduleSpec,
) -> Wave101StepControls:
    """Compute progressive batch (`64K -> 128K -> 256K`) and decoupled WSD LR multipliers."""
    if tokens_seen < spec.stage1_end_tokens:
        s_idx = 0
        raw_b = WAVE101_BATCH_STAGE1_TOKENS
    elif tokens_seen < spec.stage2_end_tokens:
        s_idx = 1
        raw_b = WAVE101_BATCH_STAGE2_TOKENS
    else:
        s_idx = 2
        raw_b = WAVE101_BATCH_STAGE3_TOKENS

    eff_b = min(int(raw_b), int(spec.max_batch_tokens))
    # Match stage index to capped batch if max_batch_tokens < 256K
    if eff_b <= WAVE101_BATCH_STAGE1_TOKENS:
        s_idx = 0
    elif eff_b <= WAVE101_BATCH_STAGE2_TOKENS:
        s_idx = min(s_idx, 1)

    if step <= spec.warmup_steps:
        wsd = float(max(1, step)) / float(max(1, spec.warmup_steps))
    elif spec.cooldown_fraction > 0.0 and spec.target_tokens > 0:
        cd_start = float(spec.target_tokens) * (1.0 - float(spec.cooldown_fraction))
        if float(tokens_seen) <= cd_start:
            wsd = 1.0
        else:
            frac = min(1.0, max(0.0, (float(tokens_seen) - cd_start) / max(float(spec.target_tokens) - cd_start, 1.0)))
            wsd = 1.0 - frac * (1.0 - float(spec.min_lr_ratio))
    else:
        wsd = 1.0

    muon_mult = wsd * WAVE101_MUON_RAMP_MULTS[s_idx]
    head_mult = wsd * WAVE101_HEAD_RAMP_MULTS[s_idx]
    return Wave101StepControls(
        batch_tokens=eff_b,
        muon_lr_mult=muon_mult,
        head_lr_mult=head_mult,
        wsd_mult=wsd,
        stage_idx=s_idx,
    )


class Wave101ColabQuantumGPT(nn.Module):
    """Wave 101 pure-quantum wide LM with `beta_span = 64.0` headroom for `350M-900M` Colab scaling."""

    def __init__(self, cfg: Wave101ColabQuantumConfig) -> None:
        super().__init__()
        self.cfg = cfg
        w100_cfg = Wave100WideQuantumConfig(
            complex_dim=cfg.complex_dim,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            ve_num_phases=cfg.ve_num_phases,
            bipartite_mat_dim=cfg.bipartite_mat_dim,
            num_ve_banks=cfg.num_ve_banks,
            window_size=cfg.window_size,
            max_seq_len=cfg.max_seq_len,
            vocab_size=cfg.vocab_size,
            valid_vocab_size=cfg.valid_vocab_size,
            bos_token_id=cfg.bos_token_id,
            readout_chunk_tokens=cfg.readout_chunk_tokens,
            bfloat16_weights=cfg.bfloat16_weights,
            use_triton_attn=cfg.use_triton_attn,
            use_triton_ce=cfg.use_triton_ce,
            eps=cfg.eps,
        )
        self.inner = Wave100WideQuantumGPT(w100_cfg)
        self.inner.readout.beta_span = float(cfg.beta_span)
        self.bos_token_id = self.inner.bos_token_id
        self.valid_vocab_size = self.inner.valid_vocab_size

    @property
    def readout(self) -> Any:
        return self.inner.readout

    @property
    def blocks(self) -> nn.ModuleList:
        return self.inner.blocks

    @property
    def beta_max_theoretical(self) -> float:
        return float(self.inner.readout.beta_0) + float(self.inner.readout.beta_span)

    def enable_compiled_backbone(self, dynamic: bool = False) -> None:
        self.inner.enable_compiled_backbone(dynamic=dynamic)

    def disable_compiled_backbone(self) -> None:
        self.inner.disable_compiled_backbone()

    def forward_features(self, idx: Tensor) -> Tensor:
        return self.inner.forward_features(idx)

    def extract_readout_features(self, idx: Tensor) -> Tensor:
        return self.inner.extract_readout_features(idx)

    def forward_loss(self, idx: Tensor, targets: Tensor) -> tuple[Tensor, dict[str, Any]]:
        return self.inner.forward_loss(idx, targets)

    @torch.no_grad()
    def prepare_eval_cache(self) -> None:
        self.inner.prepare_eval_cache()

    @torch.no_grad()
    def eval_chunked_logits_loss_top1(
        self,
        h_read: Tensor,
        targets: Tensor,
        eval_chunk_size: int = WAVE101_READOUT_CHUNK_COLAB,
    ) -> tuple[float, float, int]:
        return self.inner.eval_chunked_logits_loss_top1(h_read, targets, eval_chunk_size=eval_chunk_size)

    @torch.no_grad()
    def update_zipf_from_step_targets_(self, targets: Tensor) -> None:
        self.inner.update_zipf_from_step_targets_(targets)

    @torch.no_grad()
    def count_parameter_breakdown(self) -> dict[str, int]:
        return self.inner.count_parameter_breakdown()

    @torch.no_grad()
    def audit_bipartite_entanglement(self, idx: Tensor) -> dict[str, float]:
        return self.inner.audit_bipartite_entanglement(idx)

    @torch.no_grad()
    def export_int8_phases(self) -> dict[str, Tensor]:
        return self.inner.export_int8_phases()

    @torch.no_grad()
    def load_int8_phases_(self, exported: dict[str, Tensor]) -> None:
        self.inner.load_int8_phases_(exported)


def build_wave101_optimizers(
    model: Wave101ColabQuantumGPT,
    opt_cfg: Wave96OptConfig | None = None,
) -> tuple[CompiledBatchedStiefelMuon, torch.optim.AdamW]:
    """Build `(Wave96CompiledBatchedStiefelMuon, fused AdamW)` with Parseval width LR & group tags."""
    cfg = opt_cfg if opt_cfg is not None else Wave96OptConfig()
    width_scale = math.sqrt(float(WAVE100_BASE_WIDTH_REF) / float(max(WAVE100_BASE_WIDTH_REF, model.cfg.complex_dim)))
    eff_muon_lr = float(cfg.muon_lr) * width_scale
    eff_head_lr = float(cfg.head_lr) * width_scale
    part = partition_wave100_parameters(model)

    muon_groups: list[dict[str, Any]] = []
    if part["complex_free_pairs"]:
        muon_groups.append(
            {
                "params": list(part["complex_free_pairs"]),
                "lr": eff_muon_lr,
                "base_lr": eff_muon_lr,
                "ramp_role": "muon",
                "weight_decay": cfg.weight_decay,
                "stiefel_penalty": 0.0,
                "is_complex_pair_group": True,
                "use_compile": cfg.use_compile,
            }
        )
    if part["complex_unitary_pairs"]:
        muon_groups.append(
            {
                "params": list(part["complex_unitary_pairs"]),
                "lr": eff_muon_lr,
                "base_lr": eff_muon_lr,
                "ramp_role": "muon",
                "weight_decay": 0.0,
                "stiefel_penalty": cfg.stiefel_penalty,
                "is_complex_pair_group": True,
                "use_compile": cfg.use_compile,
            }
        )
    if part["real_muon_matrices"]:
        muon_groups.append(
            {
                "params": list(part["real_muon_matrices"]),
                "lr": eff_muon_lr,
                "base_lr": eff_muon_lr,
                "ramp_role": "muon",
                "weight_decay": cfg.weight_decay,
                "stiefel_penalty": 0.0,
                "is_complex_pair_group": False,
                "use_compile": cfg.use_compile,
            }
        )

    adam_groups: list[dict[str, Any]] = []
    for key, lr_val, role in (
        ("phase_params", cfg.phase_lr, "muon"),
        ("head_params", eff_head_lr, "head"),
        ("povm_params", cfg.povm_lr, "head"),
        ("scalar_params", cfg.scalar_lr, "head"),
    ):
        if part[key]:
            adam_groups.append(
                {
                    "params": list(part[key]),
                    "lr": lr_val,
                    "base_lr": lr_val,
                    "ramp_role": role,
                    "weight_decay": 0.0,
                }
            )

    muon_opt = Wave96CompiledBatchedStiefelMuon(muon_groups, lr=eff_muon_lr, use_compile=cfg.use_compile)
    use_fused = any(p.is_cuda for g in adam_groups for p in g["params"])
    adam_opt = torch.optim.AdamW(
        adam_groups,
        lr=eff_head_lr,
        betas=(COMPILED_ADAM_BETA1, COMPILED_ADAM_BETA2),
        eps=COMPILED_ADAM_EPS,
        fused=use_fused,
    )
    return muon_opt, adam_opt


def apply_wave101_decoupled_lrs_(
    muon_opt: CompiledBatchedStiefelMuon,
    adam_opt: torch.optim.AdamW,
    ctrl: Wave101StepControls,
) -> None:
    """Apply decoupled `(muon_lr_mult, head_lr_mult)` across Muon and AdamW param groups."""
    for g in muon_opt.param_groups:
        g["lr"] = float(g["base_lr"]) * float(ctrl.muon_lr_mult)
    for g in adam_opt.param_groups:
        mult = float(ctrl.muon_lr_mult) if g.get("ramp_role") == "muon" else float(ctrl.head_lr_mult)
        g["lr"] = float(g["base_lr"]) * mult


@torch.no_grad()
def rescale_beta_raw_for_new_span_(
    model: Wave101ColabQuantumGPT,
    old_span: float,
    new_span: float,
) -> None:
    """Zero-shock re-parameterize `beta_raw` when expanding `beta_span` across resume (`<= 8` args)."""
    if old_span <= 0.0 or new_span <= 0.0 or abs(old_span - new_span) < 1.0e-9:
        return
    b_raw = model.readout.beta_raw.detach().to(torch.float64)
    old_pos = b_raw * torch.rsqrt(1.0 + b_raw.square())
    scaled_pos = torch.minimum(old_pos * (float(old_span) / float(new_span)), b_raw.new_full((), 0.9999))
    new_raw = scaled_pos * torch.rsqrt(torch.maximum(1.0 - scaled_pos.square(), b_raw.new_full((), 1.0e-12)))
    updated = torch.where(b_raw > 0.0, new_raw, b_raw)
    model.readout.beta_raw.copy_(updated.to(dtype=model.readout.beta_raw.dtype))


__all__ = [
    "WAVE101_BATCH_STAGE1_TOKENS",
    "WAVE101_BATCH_STAGE2_TOKENS",
    "WAVE101_BATCH_STAGE3_TOKENS",
    "WAVE101_BETA_SPAN_WIDE",
    "WAVE101_DEFAULT_WARMUP_STEPS",
    "WAVE101_HEAD_RAMP_MULTS",
    "WAVE101_MUON_RAMP_MULTS",
    "WAVE101_RAMP_STAGE1_END",
    "WAVE101_RAMP_STAGE2_END",
    "WAVE101_READOUT_CHUNK_COLAB",
    "WAVE101_VE_PHASES_128",
    "WAVE101_WSD_MIN_LR_RATIO",
    "Wave101ColabQuantumConfig",
    "Wave101ColabQuantumGPT",
    "Wave101ScheduleSpec",
    "Wave101StepControls",
    "apply_wave101_decoupled_lrs_",
    "build_wave101_optimizers",
    "rescale_beta_raw_for_new_span_",
    "resolve_wave101_step_controls",
]
