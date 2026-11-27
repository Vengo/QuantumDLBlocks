#!/usr/bin/env python3
"""CLI for `1×GPU → 8×H100` Roofline & NVLink 4.0 Overlap Speedrun Projection (`Milestone M2` / `F6`).

Supports either:
1. Offline projection from an existing `.cache/w91_*_profile_*.json` or `SpeedrunReport` JSON
   (`--from-profile-json`), or
2. Live `FlopCounterMode` + steady-state step profiling of a repository model (`--model`) on
   the active reference GPU / CPU.

Strictly separates `[MEASURED 1×GPU REFERENCE]` telemetry from `[PROJECTED 8×H100 — ANALYTICAL]`
sensitivity bands (`pessimistic`, `nominal`, `optimistic`) and NVLink 4.0 overlap modes
(`blocking`, `bucketed`, `layer_pipelined`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.fleet_specs import NANOGPT_SPEEDRUN_MINUTES  # noqa: E402
from qdlblocks.benchmarks.roofline_h100_projector import (  # noqa: E402
    MODDED_NANOGPT_8XH100_ANCHOR_TOKENS_M,
    MODDED_NANOGPT_REF_FLOPS_PER_TOK,
    HardwareAnchorSpec,
    ModelProfileTelemetry,
    ProfileRunConfig,
    model_profile_from_json,
    profile_model_on_reference_gpu,
    project_single_gpu_to_8xh100,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
DEFAULT_RTX5060TI_ANCHOR_TOK_PER_S: float = 43_480.0
DEFAULT_G4_ANCHOR_TOK_PER_S: float = 157_600.0
DEFAULT_A100_ANCHOR_TOK_PER_S: float = 95_000.0
DEFAULT_ANCHOR_BATCH_TOKENS: int = 262_144
DEFAULT_PROFILE_SEQ_LEN: int = 1024
DEFAULT_PROFILE_BATCH_TOKENS: int = 16_384
DEFAULT_PROFILE_MICRO_BATCH: int = 4
DEFAULT_PROFILE_WARMUP_STEPS: int = 2
DEFAULT_PROFILE_MEASURE_STEPS: int = 4

MODEL_CHOICES: tuple[str, ...] = (
    "classical_modded",
    "qubit_ensemble_10l",
    "qubit_ensemble_12l",
    "looped_quantum",
    "block_diffusion",
    "tiny_classical",
    "tiny_qubit",
)


@dataclass(frozen=True)
class ProjectorCliConfig:
    """Frozen CLI parameters for `scripts/project_8xh100_speedrun.py` (`<= 8` args per fn)."""

    model: str = "tiny_classical"
    from_profile_json: str = ""
    anchor_tok_per_s: float = 0.0
    anchor_step_ms: float = 0.0
    anchor_gpu: str = ""
    precision: str = "bf16"
    seq_len: int = DEFAULT_PROFILE_SEQ_LEN
    batch_tokens: int = DEFAULT_PROFILE_BATCH_TOKENS
    micro_batch_size: int = DEFAULT_PROFILE_MICRO_BATCH
    h100_global_batch_tokens: int = 0
    device: str = "auto"
    json_out: str = ""


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _default_anchor_tok_s_for_gpu(gpu_name: str) -> float:
    low = str(gpu_name).lower()
    if "pro 6000" in low or "rtx 6000" in low or low == "g4" or "blackwell" in low:
        return DEFAULT_G4_ANCHOR_TOK_PER_S
    if "a100" in low:
        return DEFAULT_A100_ANCHOR_TOK_PER_S
    return DEFAULT_RTX5060TI_ANCHOR_TOK_PER_S


def _build_model_for_profiling(model_key: str, seq_len: int, dev: torch.device) -> torch.nn.Module:
    if model_key in ("classical_modded", "tiny_classical"):
        from qdlblocks.benchmarks.speedrun_adapters import ClassicalSpeedrunAdapter

        preset = "tiny" if model_key == "tiny_classical" else "leaderboard_12l"
        adapter = ClassicalSpeedrunAdapter(name=model_key, preset=preset)
        adapter.runtime = adapter.runtime.__class__(seq_len=seq_len)
        return adapter.build_fresh_model(dev)

    if model_key in ("qubit_ensemble_10l", "qubit_ensemble_12l", "tiny_qubit"):
        from qdlblocks.benchmarks.speedrun_adapters import QubitEnsembleSpeedrunAdapter
        from qdlblocks.models.qubit_ensemble_entangled_gpt import QubitEnsembleModelConfig

        if model_key == "tiny_qubit":
            adapter = QubitEnsembleSpeedrunAdapter(name=model_key, preset="tiny")
        elif model_key == "qubit_ensemble_12l":
            base_cfg = QubitEnsembleSpeedrunAdapter(name=model_key, preset="w91_10l_1_4")._resolve_cfg()
            from dataclasses import replace

            adapter = QubitEnsembleSpeedrunAdapter(name=model_key, model_cfg=replace(base_cfg, num_layers=12))
        else:
            adapter = QubitEnsembleSpeedrunAdapter(name=model_key, preset="w91_10l_1_4")
        adapter.runtime = adapter.runtime.__class__(seq_len=seq_len)
        _ = QubitEnsembleModelConfig
        return adapter.build_fresh_model(dev)

    if model_key == "looped_quantum":
        from qdlblocks.benchmarks.speedrun_adapters import LoopedQubitEnsembleSpeedrunAdapter

        adapter = LoopedQubitEnsembleSpeedrunAdapter(name=model_key)
        adapter.runtime = adapter.runtime.__class__(seq_len=seq_len)
        return adapter.build_fresh_model(dev)

    if model_key == "block_diffusion":
        from qdlblocks.benchmarks.speedrun_adapters import BlockDiffusionSpeedrunAdapter

        adapter = BlockDiffusionSpeedrunAdapter(name=model_key)
        adapter.runtime = adapter.runtime.__class__(seq_len=seq_len)
        return adapter.build_fresh_model(dev)

    raise ValueError(f"Unsupported --model {model_key!r}")


def _resolve_profile(cfg: ProjectorCliConfig, dev: torch.device) -> ModelProfileTelemetry:
    if cfg.from_profile_json:
        return model_profile_from_json(
            Path(cfg.from_profile_json),
            gpu_name=cfg.anchor_gpu or None,
        )
    model = _build_model_for_profiling(cfg.model, cfg.seq_len, dev)
    gpu_label = cfg.anchor_gpu or (torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU")
    run_cfg = ProfileRunConfig(
        model_name=cfg.model,
        seq_len=cfg.seq_len,
        micro_batch_size=cfg.micro_batch_size,
        batch_tokens=cfg.batch_tokens,
        warmup_steps=DEFAULT_PROFILE_WARMUP_STEPS,
        measure_steps=DEFAULT_PROFILE_MEASURE_STEPS,
        uses_fp8=(cfg.precision == "fp8"),
    )
    return profile_model_on_reference_gpu(model, cfg=run_cfg, gpu_name=gpu_label)


def _resolve_anchor(cfg: ProjectorCliConfig, profile: ModelProfileTelemetry) -> HardwareAnchorSpec:
    gpu_name = cfg.anchor_gpu or (profile.gpu_name if profile.gpu_name != "unknown" else "RTX 5060 Ti")
    tok_s = float(cfg.anchor_tok_per_s) if cfg.anchor_tok_per_s > 0.0 else _default_anchor_tok_s_for_gpu(gpu_name)
    step_ms = (
        float(cfg.anchor_step_ms)
        if cfg.anchor_step_ms > 0.0
        else (float(DEFAULT_ANCHOR_BATCH_TOKENS) / max(1.0, tok_s)) * 1000.0
    )
    return HardwareAnchorSpec(
        gpu_name=gpu_name,
        classical_anchor_tok_per_s=tok_s,
        classical_anchor_step_ms=round(step_ms, 2),
        classical_8xh100_speedrun_min=NANOGPT_SPEEDRUN_MINUTES,
        classical_8xh100_anchor_tokens_m=MODDED_NANOGPT_8XH100_ANCHOR_TOKENS_M,
        classical_anchor_flops_per_tok=MODDED_NANOGPT_REF_FLOPS_PER_TOK,
    )


def format_projection_tables(result: dict[str, Any]) -> str:
    """Format strictly separated `[MEASURED 1×GPU REFERENCE]` and `[PROJECTED 8×H100]` tables."""
    m = result["measured"]
    p = result["projected_8xh100"]
    lines = [
        "\n### [MEASURED 1×GPU REFERENCE]",
        "| Model | Ref GPU | Regime | Step (ms) | Steady tok/s | Achieved TFLOP/s | MFU | Arith. Intensity | Muon/Adam/Embed (MB) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| `{m['name']}` | `{m['gpu_name']}` | `{m['regime']}` | `{m['step_time_ms']:.2f}` | "
            f"`{m['steady_tok_per_s']:,.1f}` | `{m['achieved_tflops_per_s']:.3f}` | `{m['mfu_ref']:.4f}` | "
            f"`{m['arithmetic_intensity']:.1f}` (ridge `{m['ridge_intensity']:.1f}`) | "
            f"`{m['muon_param_bytes']/1e6:.1f} / {m['adam_param_bytes']/1e6:.1f} / {m['embed_param_bytes']/1e6:.1f}` |"
        ),
        "\n### [PROJECTED 8×H100 — ANALYTICAL / NOT MEASURED]",
        "| Band | Overlap Mode | NVLink (GB/s) | Step Total (ms) | Exposed Comm+Opt (ms) | Cluster tok/s | Speedup vs 1×GPU | 475M Wall (min) | 900M Wall (min) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for band_name in ("pessimistic", "nominal", "optimistic"):
        b = p[band_name]
        w_h = b["wall_minutes_by_horizon"]
        lines.append(
            f"| **{band_name}** | `{b['overlap_mode']}` | `{b['nvlink_bw_gbps']:.0f}` | "
            f"`{b['step_total_ms']:.3f}` | `{b['exposed_comm_and_opt_ms']:.3f}` | "
            f"`{b['cluster_tok_per_s']:,.1f}` | `{b['speedup_vs_measured_1xgpu']:.2f}x` | "
            f"`{w_h.get('475M', b['wall_minutes_475m']):.3f}` | `{w_h.get('900M', 0.0):.3f}` |"
        )
    lines.extend(
        [
            "\n#### NVLink 4.0 Overlap Sensitivity (Nominal 700 GB/s)",
            "| Overlap Mode | Step Total (ms) | Exposed Comm+Opt (ms) | Cluster tok/s | 475M Wall (min) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for mode, ov in p["overlap_sensitivity"].items():
        lines.append(
            f"| `{mode}` | `{ov['step_total_ms']:.3f}` | `{ov['exposed_comm_and_opt_ms']:.3f}` | "
            f"`{ov['cluster_tok_per_s']:,.1f}` | `{ov['wall_minutes_475m']:.3f}` |"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Project 1×GPU telemetry to 8×H100 SXM5 via Roofline + NVLink4 overlap.")
    p.add_argument("--model", choices=MODEL_CHOICES, default="tiny_classical")
    p.add_argument("--from-profile-json", type=str, default="")
    p.add_argument("--anchor-tok-per-s", type=float, default=0.0)
    p.add_argument("--anchor-step-ms", type=float, default=0.0)
    p.add_argument("--anchor-gpu", type=str, default="")
    p.add_argument("--precision", choices=("bf16", "fp8"), default="bf16")
    p.add_argument("--seq-len", type=int, default=DEFAULT_PROFILE_SEQ_LEN)
    p.add_argument("--batch-tokens", type=int, default=DEFAULT_PROFILE_BATCH_TOKENS)
    p.add_argument("--micro-batch-size", type=int, default=DEFAULT_PROFILE_MICRO_BATCH)
    p.add_argument("--h100-global-batch-tokens", type=int, default=0)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--json-out", "--out-json", dest="json_out", type=str, default="")
    return p


def main(argv: list[str] | None = None) -> int:
    ns = build_arg_parser().parse_args(argv)
    cfg = ProjectorCliConfig(
        model=ns.model,
        from_profile_json=ns.from_profile_json,
        anchor_tok_per_s=ns.anchor_tok_per_s,
        anchor_step_ms=ns.anchor_step_ms,
        anchor_gpu=ns.anchor_gpu,
        precision=ns.precision,
        seq_len=ns.seq_len,
        batch_tokens=ns.batch_tokens,
        micro_batch_size=ns.micro_batch_size,
        h100_global_batch_tokens=ns.h100_global_batch_tokens,
        device=ns.device,
        json_out=ns.json_out,
    )
    dev = _resolve_device(cfg.device)
    profile = _resolve_profile(cfg, dev)
    anchor = _resolve_anchor(cfg, profile)
    result = project_single_gpu_to_8xh100(
        profile,
        anchor,
        h100_global_batch_tokens=cfg.h100_global_batch_tokens or None,
    )
    print(format_projection_tables(result))
    if cfg.json_out:
        out_p = Path(cfg.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
