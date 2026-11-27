#!/usr/bin/env python3
"""6-Arm `Wave 84` Quantum Lindblad Denoiser & Euler–Riemannian Refiner Ablation CLI (`EXPERIMENT_PLAN_105.md`).

Evaluates `D0_W83B_BASELINE` .. `D5_UNIFIED_A_PLUS_B` at configurable depth (`--num-layers 2` fast-loop
default or `--num-layers 1 / 8 / 12`), reporting Stratified `Overall / Copy / Recall / Body / Tail`
`FineWeb` Shard-0 Val CE, conditional spherical score cosines across $\\tau \\in [0.1, 0.9]$, and
Euler–Riemannian geodesic step angles.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from qdlblocks.benchmarks.architecture_xray_diagnostics import REPO_ROOT
from qdlblocks.benchmarks.wave84_ablation_and_speedrun_runner import (
    W84_ABLATION_BATCH_TOKENS,
    W84_ABLATION_TOKENS,
    Wave84AblationArmKind,
    Wave84AblationScreenConfig,
    run_wave84_diffusion_ablation_screen,
)
from qdlblocks.benchmarks.wave84_lindblad_denoiser_and_riemannian_flow import (
    W84_FAST_DEFAULT_LAYERS,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-layers", type=int, default=W84_FAST_DEFAULT_LAYERS)
    parser.add_argument("--complex-dim", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--ablation-tokens", type=int, default=W84_ABLATION_TOKENS)
    parser.add_argument("--batch-tokens", type=int, default=W84_ABLATION_BATCH_TOKENS)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--arms", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave84_diffusion_ablation_screen.json",
    )
    return parser.parse_args()


def main() -> None:
    """Execute `Wave 84` 6-arm quantum-diffusion ablation screen."""
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    arms = (
        tuple(Wave84AblationArmKind(a.strip()) for a in args.arms.split(",") if a.strip())
        if args.arms.strip()
        else tuple(Wave84AblationArmKind)
    )
    cfg = Wave84AblationScreenConfig(
        arms=arms,
        num_layers=int(args.num_layers),
        complex_dim=int(args.complex_dim),
        seq_len=int(args.seq_len),
        ablation_tokens=int(args.ablation_tokens),
        batch_tokens=int(args.batch_tokens),
        micro_batch_size=int(args.micro_batch_size),
    )
    target_json = args.out_json if args.out_json is not None else args.json_out
    report = run_wave84_diffusion_ablation_screen(cfg=cfg, device=device, json_out=target_json)
    print(
        json.dumps(
            {
                "winning_arm": report["winning_arm"],
                "winning_val_ce": report["winning_val_ce"],
                "delta_vs_d0_nats": report["delta_vs_d0_nats"],
                "winning_diff_spec": report["winning_diff_spec"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
