#!/usr/bin/env python3
"""Unified Local `RTX 5060 Ti` & Colab `A100` CLI Runner for `QubitEnsembleEntangledGPT` (`Wave 91` / `EXPERIMENT_PLAN_112.md`).

Supports:
- Preset ablation arms (`--variant`) with full hyperparameter overrides (`--lift-mode`, `--macro-schedule`,
  `--unitary-mode`, `--pairing-mode`, `--readout-mode`, `--num-layers`, `--num-registers`, `--subspace-dim`, etc.).
- Multi-horizon throughput, peak VRAM, and exact ATen `FlopCounterMode` profiling (`--profile-only` with
  `--profile-seq-lens 1024,2048`).
- Strict zero-data-peek `FineWeb` training (`Rep64K` screening, 4-Quadrant Entanglement vs. Impurity
  telemetry, Official `10,485,760`-token Shard-0 certification, and `colab_fleet.py` `--out-json` contract).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.qubit_ensemble_runner import (  # noqa: E402
    DEFAULT_QE_BATCH_TOKENS,
    DEFAULT_QE_EVAL_BATCH_SIZE,
    DEFAULT_QE_EVAL_INTERVAL_TOKENS,
    DEFAULT_QE_LOG_EVERY_STEPS,
    DEFAULT_QE_MIN_LR_RATIO,
    DEFAULT_QE_MUON_LR,
    DEFAULT_QE_PHASE_LR,
    DEFAULT_QE_RAYS_LR,
    DEFAULT_QE_SCALAR_LR,
    DEFAULT_QE_STIEFEL_LR,
    DEFAULT_QE_STIEFEL_PENALTY,
    DEFAULT_QE_STIEFEL_RETRACT_EVERY,
    DEFAULT_QE_TAIL_EMA_BLEND_ALPHA,
    DEFAULT_QE_TAIL_EMA_RATE,
    DEFAULT_QE_TAIL_EMA_START_FRAC,
    DEFAULT_QE_TARGET_TOKENS_16M,
    DEFAULT_QE_UNIGRAM_LR,
    DEFAULT_QE_VE_LR,
    DEFAULT_QE_VOCAB_LR,
    DEFAULT_QE_WARMUP_STEPS,
    DEFAULT_QE_WSD_COOLDOWN_FRAC,
    QubitEnsembleOptConfig,
    QubitEnsembleRunConfig,
    profile_qubit_ensemble_throughput_and_flops,
    run_qubit_ensemble_experiment,
)
from qdlblocks.layers.qubit_channel_and_copy import COPY_GATE_INIT_BIAS  # noqa: E402
from qdlblocks.layers.qubit_conditioning_block import COND_INJECT_MAX_ETA  # noqa: E402
from qdlblocks.layers.qubit_phase_lift import (  # noqa: E402
    COINCIDENCE_GATE_SCALE,
    DEFAULT_BOS_TOKEN_ID,
    DEFAULT_EVAL_VOCAB_CHUNK_SIZE,
    DEFAULT_FREE_READOUT_W_STD,
    DEFAULT_NUM_PHASES,
    DEFAULT_NUM_PROTOTYPES,
    DEFAULT_RAYS_PER_REGISTER,
    DEFAULT_UNIGRAM_PRIOR_SCALE,
    DEFAULT_VALID_VOCAB_SIZE,
    DEFAULT_VOCAB_SIZE,
    LOG_GAIN_CLAMP_MIN,
    LOG_TAU_CLAMP_MAX,
)
from qdlblocks.layers.qubit_unconstrained_ops import PSI0_HW_MAX_THETA  # noqa: E402
from qdlblocks.layers.qubit_ve_and_smear import VE_BOTTLENECK_DEFAULT_DIM  # noqa: E402
from qdlblocks.models.qubit_ensemble_entangled_gpt import (  # noqa: E402
    DEFAULT_COND_TAIL_SCALE,
    DEFAULT_COND_TAIL_START_OFFSET,
    TEBD_BRIDGE_THETA_MIN,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
DEFAULT_QE_VARIANT: str = "baseline_dp_stiefel_3_1"
DEFAULT_QE_SEQ_LEN: int = 1024
DEFAULT_QE_MAX_SEQ_LEN: int = 2048
DEFAULT_QE_MICRO_BATCH_SIZE: int = 4

VARIANT_PRESETS: dict[str, dict[str, Any]] = {
    "baseline_kronecker_3_1": {
        "lift_mode": "kronecker",
        "macro_schedule": "3:1",
        "unitary_mode": "cayley",
        "pairing_mode": "even_odd",
        "readout_mode": "coupled_proto",
        "num_layers": 8,
        "num_registers": 32,
        "subspace_dim": 4,
        "bond_dim": 4,
        "num_attn_heads": 8,
        "window_size": 256,
        "num_ve_banks": 2,
        "use_unet_skips": True,
        "use_grad_checkpoint": False,
    },
    "baseline_dp_stiefel_3_1": {
        "lift_mode": "double_phase_stiefel",
        "macro_schedule": "3:1",
        "unitary_mode": "cayley",
        "pairing_mode": "even_odd",
        "readout_mode": "coupled_proto",
        "num_layers": 8,
        "num_registers": 32,
        "subspace_dim": 4,
        "bond_dim": 4,
        "num_attn_heads": 8,
        "window_size": 256,
        "num_ve_banks": 2,
        "use_unet_skips": True,
        "use_grad_checkpoint": False,
    },
    "pure_cond_control": {
        "lift_mode": "double_phase_stiefel",
        "macro_schedule": "pure_conditioning",
        "unitary_mode": "cayley",
        "pairing_mode": "even_odd",
        "readout_mode": "coupled_proto",
        "num_layers": 8,
        "num_registers": 32,
        "subspace_dim": 4,
        "bond_dim": 1,
        "num_attn_heads": 8,
        "window_size": 256,
        "num_ve_banks": 2,
        "use_unet_skips": True,
        "use_grad_checkpoint": False,
    },
    "butterfly_2_1": {
        "lift_mode": "double_phase_stiefel",
        "macro_schedule": "2:1",
        "unitary_mode": "cayley",
        "pairing_mode": "born_butterfly",
        "readout_mode": "coupled_proto",
        "num_layers": 8,
        "num_registers": 32,
        "subspace_dim": 4,
        "bond_dim": 4,
        "num_attn_heads": 8,
        "window_size": 256,
        "num_ve_banks": 2,
        "use_unet_skips": True,
        "use_grad_checkpoint": False,
    },
    "stiefel_tebd_3_1": {
        "lift_mode": "double_phase_stiefel",
        "macro_schedule": "3:1",
        "unitary_mode": "stiefel",
        "pairing_mode": "born_butterfly",
        "readout_mode": "coupled_proto",
        "num_layers": 8,
        "num_registers": 32,
        "subspace_dim": 4,
        "bond_dim": 4,
        "num_attn_heads": 8,
        "window_size": 256,
        "num_ve_banks": 2,
        "use_unet_skips": True,
        "use_grad_checkpoint": False,
    },
    "subspace16_kronecker": {
        "lift_mode": "kronecker",
        "macro_schedule": "3:1",
        "unitary_mode": "cayley",
        "pairing_mode": "even_odd",
        "readout_mode": "coupled_proto",
        "num_layers": 8,
        "num_registers": 16,
        "subspace_dim": 16,
        "bond_dim": 4,
        "num_attn_heads": 16,
        "window_size": 256,
        "num_ve_banks": 2,
        "use_unet_skips": True,
        "use_grad_checkpoint": True,
    },
    "deep_12l_dp_stiefel": {
        "lift_mode": "double_phase_stiefel",
        "macro_schedule": "3:1",
        "unitary_mode": "cayley",
        "pairing_mode": "born_butterfly",
        "readout_mode": "coupled_proto",
        "num_layers": 12,
        "num_registers": 32,
        "subspace_dim": 4,
        "bond_dim": 4,
        "num_attn_heads": 8,
        "window_size": 256,
        "num_ve_banks": 3,
        "use_unet_skips": True,
        "use_grad_checkpoint": False,
    },
    "deep_16l_dp_stiefel": {
        "lift_mode": "double_phase_stiefel",
        "macro_schedule": "3:1",
        "unitary_mode": "cayley",
        "pairing_mode": "born_butterfly",
        "readout_mode": "coupled_proto",
        "num_layers": 16,
        "num_registers": 32,
        "subspace_dim": 4,
        "bond_dim": 4,
        "num_attn_heads": 8,
        "window_size": 256,
        "num_ve_banks": 4,
        "use_unet_skips": True,
        "use_grad_checkpoint": True,
    },
}


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser (`<= 8` args)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=str, default=DEFAULT_QE_VARIANT, choices=sorted(VARIANT_PRESETS.keys()))
    parser.add_argument("--lift-mode", type=str, default=None, choices=("kronecker", "double_phase_stiefel"))
    parser.add_argument(
        "--macro-schedule",
        type=str,
        default=None,
        choices=("3:1", "2:1", "1:1", "1:2", "1:3", "1:4", "1:5", "pure_conditioning"),
    )
    parser.add_argument("--unitary-mode", type=str, default=None, choices=("cayley", "stiefel"))
    parser.add_argument("--pairing-mode", type=str, default=None, choices=("even_odd", "born_butterfly"))
    parser.add_argument("--readout-mode", type=str, default=None, choices=("parseval_proto", "grouped_coincidence", "coupled_proto"))
    parser.add_argument("--readout-norm-mode", type=str, default="unit_l2", choices=("unit_l2", "free_004"))
    parser.add_argument("--qkv-mode", type=str, default="c_linear", choices=("c_linear", "unconstrained_split"))
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--num-registers", type=int, default=None)
    parser.add_argument("--subspace-dim", type=int, default=None)
    parser.add_argument("--bond-dim", type=int, default=None)
    parser.add_argument("--num-attn-heads", type=int, default=None)
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument("--num-ve-banks", type=int, default=None)
    parser.add_argument("--rays-per-register", type=int, default=DEFAULT_RAYS_PER_REGISTER)
    parser.add_argument("--num-phases", type=int, default=DEFAULT_NUM_PHASES)
    parser.add_argument("--multi-fiber-readout", action="store_true")
    parser.add_argument("--initial-fibers", type=int, default=1)
    parser.add_argument("--coincidence-ce-mode", type=str, default=None, choices=("compiled_m4", "poly_born"))
    parser.add_argument("--axis2-top-k", type=int, default=None)
    parser.add_argument("--axis2-gate-mode", type=str, default=None, choices=("trig", "cayley"))
    parser.add_argument("--use-grad-checkpoint", dest="use_grad_checkpoint", action="store_true", default=None)
    parser.add_argument("--no-grad-checkpoint", dest="use_grad_checkpoint", action="store_false")
    parser.add_argument("--grad-checkpoint-mode", type=str, default="all", choices=("all", "cond_only"))
    parser.add_argument("--no-unet-skips", action="store_true")
    parser.add_argument("--use-channel-mlp", action="store_true")
    parser.add_argument("--mlp-expansion", type=float, default=1.0)
    parser.add_argument("--use-copy-gate", action="store_true")
    parser.add_argument("--use-psi0-highway", action="store_true")
    parser.add_argument("--psi0-hw-max-theta", type=float, default=PSI0_HW_MAX_THETA)
    parser.add_argument("--use-ve-proj", action="store_true")
    parser.add_argument("--shared-ve-banks", action="store_true")
    parser.add_argument("--unigram-prior-scale", type=float, default=None)
    parser.add_argument("--copy-gate-init-bias", type=float, default=None)
    parser.add_argument("--freeze-readout-beta", action="store_true")
    parser.add_argument("--log-gain-min", type=float, default=LOG_GAIN_CLAMP_MIN)
    parser.add_argument("--use-coincidence-gate", action="store_true")
    parser.add_argument("--channel-mlp-mode", type=str, default="b7_legacy", choices=("b7_legacy", "v8_active", "cayley_unitary"))
    parser.add_argument("--channel-mlp-placement", type=str, default="all", choices=("all", "conditioning_only"))
    parser.add_argument("--channel-mlp-add-scale", type=float, default=None)
    parser.add_argument("--channel-mlp-schur-max", type=float, default=None)
    parser.add_argument("--clean-ema-zero-peek", action="store_true")
    parser.add_argument("--step-sync-zipf-update", action="store_true")
    parser.add_argument("--center-unigram-prior", action="store_true")
    parser.add_argument("--zipf-handoff-pseudocount", type=float, default=0.0)
    parser.add_argument("--decouple-tie-scale", action="store_true")
    parser.add_argument("--num-prototypes", type=int, default=DEFAULT_NUM_PROTOTYPES)
    parser.add_argument("--proto-log-tau-max", type=float, default=LOG_TAU_CLAMP_MAX)
    parser.add_argument("--free-readout-w-std", type=float, default=DEFAULT_FREE_READOUT_W_STD)
    parser.add_argument("--readout-gamma", type=float, default=COINCIDENCE_GATE_SCALE)
    parser.add_argument("--use-algebraic-p-vac", action="store_true")
    parser.add_argument("--cond-window-pattern", type=str, default="last_global", choices=("last_global", "hybrid_3_1_w256", "hybrid_3_1"))
    parser.add_argument("--cond-schur-mode", type=str, default="full", choices=("full", "light", "off"))
    parser.add_argument("--rope-per-register", action="store_true")
    parser.add_argument("--attn-tp-k", type=int, default=0)
    parser.add_argument("--tebd-bridge-theta", type=float, default=None)
    parser.add_argument("--freeze-tebd-bridge", action="store_true")
    parser.add_argument("--tebd-bridge-theta-min", type=float, default=TEBD_BRIDGE_THETA_MIN)
    parser.add_argument("--use-xsa", action="store_true")
    parser.add_argument("--cond-vac-init", type=float, default=None)
    parser.add_argument("--cond-inject-eta-max", type=float, default=None)
    parser.add_argument("--cond-inject-purity-ceil", type=float, default=0.0)
    parser.add_argument("--cond-bond-ortho", action="store_true")
    parser.add_argument("--cond-tail-start-offset", type=int, default=DEFAULT_COND_TAIL_START_OFFSET)
    parser.add_argument("--cond-tail-hw-scale", type=float, default=DEFAULT_COND_TAIL_SCALE)
    parser.add_argument("--cond-tail-eta-scale", type=float, default=DEFAULT_COND_TAIL_SCALE)
    parser.add_argument("--cond-tail-bond-ortho", action="store_true")
    parser.add_argument("--use-bigram-smear", action="store_true")
    parser.add_argument("--ve-mode", type=str, default="phase_table", choices=("phase_table", "continuous_bottleneck"))
    parser.add_argument("--ve-bottleneck-dim", type=int, default=VE_BOTTLENECK_DEFAULT_DIM)

    parser.add_argument("--seq-len", type=int, default=DEFAULT_QE_SEQ_LEN)
    parser.add_argument("--target-tokens", type=int, default=DEFAULT_QE_TARGET_TOKENS_16M)
    parser.add_argument("--batch-tokens", type=int, default=DEFAULT_QE_BATCH_TOKENS)
    parser.add_argument("--micro-batch-size", type=int, default=DEFAULT_QE_MICRO_BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=int, default=DEFAULT_QE_EVAL_BATCH_SIZE)
    parser.add_argument("--eval-tokens", type=int, default=None)
    parser.add_argument("--muon-lr", type=float, default=DEFAULT_QE_MUON_LR)
    parser.add_argument("--stiefel-lr", type=float, default=DEFAULT_QE_STIEFEL_LR)
    parser.add_argument("--phase-lr", type=float, default=DEFAULT_QE_PHASE_LR)
    parser.add_argument("--vocab-lr", type=float, default=DEFAULT_QE_VOCAB_LR)
    parser.add_argument("--unigram-lr", type=float, default=DEFAULT_QE_UNIGRAM_LR)
    parser.add_argument("--unigram-wd", type=float, default=0.0)
    parser.add_argument("--zipf-unigram-warmup-steps", type=int, default=0)
    parser.add_argument("--rays-lr", type=float, default=DEFAULT_QE_RAYS_LR)
    parser.add_argument("--rays-stiefel-muon", action="store_true")
    parser.add_argument("--scalar-lr", type=float, default=DEFAULT_QE_SCALAR_LR)
    parser.add_argument("--ve-lr", type=float, default=DEFAULT_QE_VE_LR)
    parser.add_argument("--ve-wd", type=float, default=0.0)
    parser.add_argument("--stiefel-penalty", type=float, default=DEFAULT_QE_STIEFEL_PENALTY)
    parser.add_argument("--stiefel-retract-every", type=int, default=DEFAULT_QE_STIEFEL_RETRACT_EVERY)
    parser.add_argument("--polar-stiefel-retract", action="store_true")
    parser.add_argument("--coincidence-gate-stiefel", dest="coincidence_gate_stiefel", action="store_true", default=False)
    parser.add_argument("--no-coincidence-gate-stiefel", dest="coincidence_gate_stiefel", action="store_false")
    parser.add_argument("--vocab-wd", type=float, default=None)
    parser.add_argument("--no-depth-mup", action="store_true")
    parser.add_argument("--warmup-steps", type=int, default=DEFAULT_QE_WARMUP_STEPS)
    parser.add_argument("--cooldown-fraction", type=float, default=DEFAULT_QE_WSD_COOLDOWN_FRAC)
    parser.add_argument("--min-lr-ratio", type=float, default=DEFAULT_QE_MIN_LR_RATIO)
    parser.add_argument("--lr-schedule", type=str, default="linear_wsd", choices=("linear_wsd", "cosine_wsd"))
    parser.add_argument("--phase-lr-schedule", type=str, default="wsd", choices=("wsd", "cosine"))
    parser.add_argument("--momentum-warmup-steps", type=int, default=0)
    parser.add_argument("--ema-momentum", action="store_true")
    parser.add_argument("--use-tail-ema", action="store_true")
    parser.add_argument("--ema-start-frac", type=float, default=DEFAULT_QE_TAIL_EMA_START_FRAC)
    parser.add_argument("--ema-mode", type=str, default="legacy", choices=("legacy", "ray_quench"))
    parser.add_argument("--ema-cooldown-h-scale", type=float, default=None)
    parser.add_argument("--ema-shadow-device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--tail-ema-rate", type=float, default=DEFAULT_QE_TAIL_EMA_RATE)
    parser.add_argument("--tail-ema-blend-alpha", type=float, default=DEFAULT_QE_TAIL_EMA_BLEND_ALPHA)
    parser.add_argument("--continuous-ema", action="store_true")
    parser.add_argument("--fast-ema-tau-tokens", type=float, default=None)
    parser.add_argument("--no-fast-ema", action="store_true")
    parser.add_argument("--eval-interval-tokens", type=int, default=DEFAULT_QE_EVAL_INTERVAL_TOKENS)
    parser.add_argument("--log-every-steps", type=int, default=DEFAULT_QE_LOG_EVERY_STEPS)
    parser.add_argument("--run-key", type=str, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--compile-model", action="store_true")

    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--profile-seq-lens", type=str, default=None, help="Comma-separated seq lens for --profile-only, e.g. 1024,2048")
    parser.add_argument("--no-certify-10m", action="store_true")
    parser.add_argument("--no-ensure-shards", action="store_true")
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--synthetic-tokens-per-shard", type=int, default=0)
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--sync-webui", action="store_true")
    return parser


def resolve_model_cfg_from_args(args: argparse.Namespace) -> Any:
    """Merge `--variant` preset with CLI overrides into `QubitEnsembleModelConfig` (`<= 8` args)."""
    from qdlblocks.models.qubit_ensemble_entangled_gpt import DEFAULT_AXIS2_TOP_K, QubitEnsembleModelConfig

    spec = dict(VARIANT_PRESETS[args.variant])
    override_keys = (
        "lift_mode",
        "macro_schedule",
        "unitary_mode",
        "pairing_mode",
        "readout_mode",
        "num_layers",
        "num_registers",
        "subspace_dim",
        "bond_dim",
        "num_attn_heads",
        "window_size",
        "num_ve_banks",
        "coincidence_ce_mode",
        "axis2_top_k",
        "axis2_gate_mode",
        "use_grad_checkpoint",
    )
    for k in override_keys:
        val = getattr(args, k, None)
        if val is not None:
            spec[k] = val
    if args.no_unet_skips:
        spec["use_unet_skips"] = False
    if spec["macro_schedule"] == "pure_conditioning":
        spec["bond_dim"] = 1

    m_reg = int(spec["num_registers"])
    d_sub = int(spec["subspace_dim"])
    k_per_reg = int(round(math.log2(max(2, d_sub)))) if spec["lift_mode"] == "kronecker" else 2
    req_phases = int(args.num_phases)
    if spec["lift_mode"] == "kronecker" and req_phases == DEFAULT_NUM_PHASES and (m_reg * k_per_reg) != DEFAULT_NUM_PHASES:
        num_phases = m_reg * k_per_reg
    else:
        num_phases = req_phases

    return QubitEnsembleModelConfig(
        vocab_size=DEFAULT_VOCAB_SIZE,
        valid_vocab_size=DEFAULT_VALID_VOCAB_SIZE,
        num_phases=num_phases,
        num_registers=m_reg,
        qubits_per_register=k_per_reg,
        subspace_dim=d_sub,
        bond_dim=int(spec["bond_dim"]),
        num_attn_heads=int(spec["num_attn_heads"]),
        num_layers=int(spec["num_layers"]),
        macro_schedule=spec["macro_schedule"],
        lift_mode=spec["lift_mode"],
        readout_mode=spec["readout_mode"],
        readout_norm_mode=str(getattr(args, "readout_norm_mode", "unit_l2")),
        qkv_proj_mode=str(getattr(args, "qkv_mode", "c_linear")),
        unitary_mode=spec["unitary_mode"],
        pairing_mode=spec["pairing_mode"],
        window_size=int(spec["window_size"]),
        num_ve_banks=int(spec["num_ve_banks"]),
        use_unet_skips=bool(spec["use_unet_skips"]),
        use_grad_checkpoint=bool(spec["use_grad_checkpoint"]),
        grad_checkpoint_mode=str(getattr(args, "grad_checkpoint_mode", "all")),
        max_seq_len=max(DEFAULT_QE_MAX_SEQ_LEN, int(args.seq_len)),
        bos_token_id=DEFAULT_BOS_TOKEN_ID,
        eval_vocab_chunk_size=DEFAULT_EVAL_VOCAB_CHUNK_SIZE,
        rays_per_register=int(args.rays_per_register),
        multi_fiber_readout=bool(args.multi_fiber_readout),
        initial_fibers=int(getattr(args, "initial_fibers", 1)),
        axis2_top_k=int(spec.get("axis2_top_k", DEFAULT_AXIS2_TOP_K)),
        axis2_gate_mode=spec.get("axis2_gate_mode", "trig"),
        coincidence_ce_mode=spec.get("coincidence_ce_mode", "compiled_m4"),
        num_prototypes=int(getattr(args, "num_prototypes", DEFAULT_NUM_PROTOTYPES)),
        use_channel_mlp=bool(args.use_channel_mlp),
        mlp_expansion=float(getattr(args, "mlp_expansion", 1.0)),
        channel_mlp_mode=str(getattr(args, "channel_mlp_mode", "b7_legacy")),
        channel_mlp_placement=str(getattr(args, "channel_mlp_placement", "all")),
        channel_mlp_add_scale=(
            None
            if getattr(args, "channel_mlp_add_scale", None) is None
            else float(args.channel_mlp_add_scale)
        ),
        channel_mlp_schur_max=(
            None
            if getattr(args, "channel_mlp_schur_max", None) is None
            else float(args.channel_mlp_schur_max)
        ),
        use_copy_gate=bool(args.use_copy_gate),
        use_psi0_highway=bool(getattr(args, "use_psi0_highway", False)),
        psi0_hw_max_theta=float(getattr(args, "psi0_hw_max_theta", PSI0_HW_MAX_THETA)),
        use_ve_proj=bool(getattr(args, "use_ve_proj", False)),
        shared_ve_banks=bool(getattr(args, "shared_ve_banks", False)),
        unigram_prior_scale=float(DEFAULT_UNIGRAM_PRIOR_SCALE if getattr(args, "unigram_prior_scale", None) is None else args.unigram_prior_scale),
        copy_gate_init_bias=float(COPY_GATE_INIT_BIAS if getattr(args, "copy_gate_init_bias", None) is None else args.copy_gate_init_bias),
        freeze_readout_beta=bool(getattr(args, "freeze_readout_beta", False)),
        log_gain_min=float(getattr(args, "log_gain_min", LOG_GAIN_CLAMP_MIN)),
        use_coincidence_gate=bool(getattr(args, "use_coincidence_gate", False)),
        clean_ema_zero_peek=bool(getattr(args, "clean_ema_zero_peek", False)),
        step_sync_zipf_update=bool(getattr(args, "step_sync_zipf_update", False)),
        center_unigram_prior=bool(getattr(args, "center_unigram_prior", False)),
        zipf_handoff_pseudocount=float(getattr(args, "zipf_handoff_pseudocount", 0.0)),
        decouple_tie_scale=bool(getattr(args, "decouple_tie_scale", False)),
        proto_log_tau_max=float(getattr(args, "proto_log_tau_max", LOG_TAU_CLAMP_MAX)),
        free_readout_w_std=float(getattr(args, "free_readout_w_std", DEFAULT_FREE_READOUT_W_STD)),
        readout_gamma=(
            None if getattr(args, "readout_gamma", None) is None else float(args.readout_gamma)
        ),
        use_algebraic_p_vac=bool(getattr(args, "use_algebraic_p_vac", False)),
        cond_window_pattern=str(getattr(args, "cond_window_pattern", "last_global")),
        cond_schur_mode=str(getattr(args, "cond_schur_mode", "full")),
        rope_per_register=bool(getattr(args, "rope_per_register", False)),
        attn_tp_k=int(getattr(args, "attn_tp_k", 0)),
        tebd_bridge_theta=(
            None if getattr(args, "tebd_bridge_theta", None) is None else float(args.tebd_bridge_theta)
        ),
        freeze_tebd_bridge=bool(getattr(args, "freeze_tebd_bridge", False)),
        tebd_bridge_theta_min=float(
            TEBD_BRIDGE_THETA_MIN
            if getattr(args, "tebd_bridge_theta_min", None) is None
            else args.tebd_bridge_theta_min
        ),
        use_xsa=bool(getattr(args, "use_xsa", False)),
        cond_vac_init=None if getattr(args, "cond_vac_init", None) is None else float(args.cond_vac_init),
        cond_inject_eta_max=float(
            COND_INJECT_MAX_ETA
            if getattr(args, "cond_inject_eta_max", None) is None
            else args.cond_inject_eta_max
        ),
        use_bigram_smear=bool(getattr(args, "use_bigram_smear", False)),
        ve_mode=str(getattr(args, "ve_mode", "phase_table")),
        ve_bottleneck_dim=int(getattr(args, "ve_bottleneck_dim", VE_BOTTLENECK_DEFAULT_DIM)),
        cond_bond_ortho=bool(getattr(args, "cond_bond_ortho", False)),
        cond_tail_start_offset=int(getattr(args, "cond_tail_start_offset", DEFAULT_COND_TAIL_START_OFFSET)),
        cond_tail_hw_scale=float(getattr(args, "cond_tail_hw_scale", DEFAULT_COND_TAIL_SCALE)),
        cond_tail_eta_scale=float(getattr(args, "cond_tail_eta_scale", DEFAULT_COND_TAIL_SCALE)),
        cond_tail_bond_ortho=bool(getattr(args, "cond_tail_bond_ortho", False)),
        cond_inject_purity_ceil=float(getattr(args, "cond_inject_purity_ceil", 0.0)),
    )


def run_profile_mode(args: argparse.Namespace, model_cfg: Any, opt_cfg: QubitEnsembleOptConfig) -> dict[str, Any]:
    """Run FLOP + VRAM + `tok/s` profiler across `--profile-seq-lens` (`<= 8` args)."""
    from qdlblocks.models.qubit_ensemble_entangled_gpt import QubitEnsembleEntangledGPT

    raw_lens = args.profile_seq_lens or str(args.seq_len)
    seq_lens = [int(t.strip()) for t in raw_lens.split(",") if t.strip()]
    dev = torch.device(args.device)
    reports: list[dict[str, Any]] = []
    payload: dict[str, Any] = {"variant": args.variant, "model_cfg": asdict(model_cfg), "profiles": reports}
    for t_len in seq_lens:
        model = QubitEnsembleEntangledGPT(model_cfg).to(dev)
        mb = int(args.micro_batch_size)
        if t_len >= 2048 and dev.type == "cuda":
            total_gb = float(torch.cuda.get_device_properties(dev).total_memory) / (1024.0**3)
            if total_gb < 24.0 and mb > 1:
                print(
                    f"[PROFILE T={t_len}] Clamping micro_batch_size {mb} -> 1 on {total_gb:.1f} GiB GPU (<24 GiB) to avoid FlopCounterMode OOM.",
                    flush=True,
                )
                mb = 1
        rep = profile_qubit_ensemble_throughput_and_flops(
            model=model,
            seq_len=t_len,
            micro_batch_size=mb,
            batch_tokens=int(args.batch_tokens),
            device=dev,
            opt_cfg=opt_cfg,
        )
        reports.append(asdict(rep))
        print(
            f"[PROFILE T={rep.seq_len} mb={rep.micro_batch_size}] "
            f"active_dense={rep.active_dense_params/1e6:.2f}M (sparse={rep.sparse_lookup_params/1e6:.2f}M) | "
            f"fwd={rep.fwd_flops/1e9:.2f}G bwd={rep.bwd_flops/1e9:.2f}G (ratio={rep.bwd_to_fwd_flops_ratio:.2f}x) | "
            f"FLOP/tok={rep.flops_per_token/1e6:.2f}M | {rep.steady_tok_per_s:,.1f} tok/s | "
            f"{rep.achieved_tflops_per_s:.2f} TF/s | VRAM={rep.peak_vram_mb:,.1f} MiB | emb0={rep.embedding_flops_zero_verified}",
            flush=True,
        )
        if args.out_json:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return payload


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `QubitEnsembleEntangledGPT` profiling and FineWeb ablations (`<= 8` args)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = build_arg_parser().parse_args(argv)
    model_cfg = resolve_model_cfg_from_args(args)
    use_ema = bool(args.use_tail_ema or args.continuous_ema)
    ema_start = 0.0 if args.continuous_ema else float(args.ema_start_frac)
    opt_cfg = QubitEnsembleOptConfig(
        muon_lr=float(args.muon_lr),
        stiefel_lr=float(getattr(args, "stiefel_lr", DEFAULT_QE_STIEFEL_LR)),
        phase_lr=float(args.phase_lr),
        vocab_lr=float(args.vocab_lr),
        unigram_lr=float(getattr(args, "unigram_lr", DEFAULT_QE_UNIGRAM_LR)),
        unigram_wd=float(getattr(args, "unigram_wd", 0.0)),
        rays_lr=float(args.rays_lr),
        rays_stiefel_muon=bool(getattr(args, "rays_stiefel_muon", False)),
        scalar_lr=float(getattr(args, "scalar_lr", DEFAULT_QE_SCALAR_LR)),
        ve_lr=float(getattr(args, "ve_lr", DEFAULT_QE_VE_LR)),
        ve_wd=float(getattr(args, "ve_wd", 0.0)),
        stiefel_penalty=float(args.stiefel_penalty),
        stiefel_retract_every=int(getattr(args, "stiefel_retract_every", DEFAULT_QE_STIEFEL_RETRACT_EVERY)),
        polar_stiefel_retract=bool(getattr(args, "polar_stiefel_retract", False)),
        coincidence_gate_stiefel=bool(getattr(args, "coincidence_gate_stiefel", False)),
        vocab_wd=None if args.vocab_wd is None else float(args.vocab_wd),
        use_depth_mup=not bool(args.no_depth_mup),
        warmup_steps=int(args.warmup_steps),
        cooldown_fraction=float(args.cooldown_fraction),
        min_lr_ratio=float(args.min_lr_ratio),
        lr_schedule=str(getattr(args, "lr_schedule", "linear_wsd")),
        phase_lr_schedule=str(getattr(args, "phase_lr_schedule", "wsd")),
        momentum_warmup_steps=int(getattr(args, "momentum_warmup_steps", 0)),
        ema_momentum=bool(getattr(args, "ema_momentum", False)),
        use_tail_ema=use_ema,
        tail_ema_start_frac=ema_start,
        tail_ema_rate=float(getattr(args, "tail_ema_rate", DEFAULT_QE_TAIL_EMA_RATE)),
        tail_ema_blend_alpha=float(getattr(args, "tail_ema_blend_alpha", DEFAULT_QE_TAIL_EMA_BLEND_ALPHA)),
        ema_mode=str(getattr(args, "ema_mode", "legacy")),
        ema_cooldown_h_scale=(
            None
            if getattr(args, "ema_cooldown_h_scale", None) is None
            else float(args.ema_cooldown_h_scale)
        ),
        ema_shadow_device=str(getattr(args, "ema_shadow_device", "auto")),
        fast_ema_tau_tokens=(
            None
            if (getattr(args, "no_fast_ema", False) or getattr(args, "fast_ema_tau_tokens", None) is None)
            else float(args.fast_ema_tau_tokens)
        ),
        enable_fast_ema=not bool(getattr(args, "no_fast_ema", False)),
        zipf_unigram_warmup_steps=int(getattr(args, "zipf_unigram_warmup_steps", 0)),
    )
    if args.profile_only:
        run_profile_mode(args, model_cfg, opt_cfg)
        return 0

    run_key = args.run_key or f"w91_{args.variant}_{model_cfg.num_layers}l_t{args.seq_len}"
    if not run_key.startswith("w91_"):
        run_key = f"w91_{run_key}"
    run_cfg = QubitEnsembleRunConfig(
        run_key=run_key,
        seq_len=int(args.seq_len),
        target_tokens=int(args.target_tokens),
        batch_tokens=int(args.batch_tokens),
        micro_batch_size=int(args.micro_batch_size),
        eval_interval_tokens=int(args.eval_interval_tokens),
        eval_batch_size=int(args.eval_batch_size),
        eval_max_tokens=None if getattr(args, "eval_tokens", None) is None else int(args.eval_tokens),
        certify_official_10m=not bool(args.no_certify_10m),
        ensure_shards=not bool(args.no_ensure_shards),
        synthetic_tokens_per_shard=int(args.synthetic_tokens_per_shard),
        log_every_steps=int(args.log_every_steps),
        save_checkpoint=not bool(args.no_checkpoint),
        sync_webui=bool(args.sync_webui),
        out_json=args.out_json,
        seed=int(args.seed),
        device=str(args.device),
        compile_model=bool(args.compile_model),
    )
    summary = run_qubit_ensemble_experiment(model_cfg=model_cfg, opt_cfg=opt_cfg, run_cfg=run_cfg)
    print(
        f"[DONE {run_key}] best_rep64k_ce={summary.get('best_val_ce')} | "
        f"official_10m_ce={summary.get('official_10m_val_ce')} | "
        f"steady_tok_s={summary.get('steady_tok_per_s')} | "
        f"vram_mb={summary.get('peak_vram_mb')}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
