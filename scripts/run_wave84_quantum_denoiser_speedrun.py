#!/usr/bin/env python3
"""Master `Wave 84` Quantum Lindblad Denoiser + Euler–Riemannian Speedrun CLI (`EXPERIMENT_PLAN_105.md`).

Supports rapid `1L / 2L` quantum-diffusion experimentation on Colab `RTX PRO 6000 Blackwell (96 GB)`:
  1. When `--screen-first` is passed, executes the 6-arm `D0..D5` causal quantum-diffusion ablation
     screen (`Design A` Hash+Lindblad, `D2` Aux Score-Matching `S=0`, `Design B` `S=1/S=2`
     Euler–Riemannian Refiner, and `D5` Unified `A+B`) at `--num-layers` (`2L` default) and saves
     `.cache/wave84_diffusion_ablation_screen.json`.
  2. Immediately chains into a closed-loop `FineWeb` speedrun (`300M` default for `2L` fast-loop or
     `900M` for full scale) on the Pareto-winning `Wave84DiffusionSpec` with Official `10,485,760`-token
     Shard-0 certification.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from qdlblocks.benchmarks.architecture_xray_diagnostics import REPO_ROOT
from qdlblocks.benchmarks.wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import W83C_MAX_BATCH_TOKENS_256K
from qdlblocks.benchmarks.wave84_ablation_and_speedrun_runner import (
    W84_ABLATION_BATCH_TOKENS,
    W84_ABLATION_TOKENS,
    W84_DEFAULT_COOLDOWN_FRACTION,
    Wave84AblationScreenConfig,
    Wave84SpeedrunConfig,
    run_wave84_diffusion_ablation_screen,
    run_wave84_quantum_denoiser_speedrun,
)
from qdlblocks.benchmarks.wave84_lindblad_denoiser_and_riemannian_flow import (
    LexicalHashPriorKind,
    LindbladCorruptionKind,
    RiemannianRefinementKind,
    W84_COLAB_FAST_SPEEDRUN_TOKENS,
    W84_FAST_DEFAULT_LAYERS,
    W84_LINDBLAD_TAU_MAX,
    Wave84DiffusionSpec,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI options compatible with `scripts/colab_fleet.py` (`--out-json`)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-key",
        type=str,
        default="w84_2l_d512_quantum_denoiser_screen_and_300m_wsd",
    )
    parser.add_argument("--num-layers", type=int, default=W84_FAST_DEFAULT_LAYERS)
    parser.add_argument("--complex-dim", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--screen-first", action="store_true")
    parser.add_argument("--ablation-tokens", type=int, default=W84_ABLATION_TOKENS)
    parser.add_argument(
        "--hash-prior-mode",
        type=str,
        default=LexicalHashPriorKind.MULTI_HASH_BIGRAM.value,
        choices=[m.value for m in LexicalHashPriorKind],
    )
    parser.add_argument(
        "--lindblad-mode",
        type=str,
        default=LindbladCorruptionKind.ORTHOGONAL_QUENCH_ANNEALED.value,
        choices=[m.value for m in LindbladCorruptionKind],
    )
    parser.add_argument(
        "--refinement-mode",
        type=str,
        default=RiemannianRefinementKind.SHARED_EULER_S1.value,
        choices=[m.value for m in RiemannianRefinementKind],
    )
    parser.add_argument("--target-tokens", type=int, default=W84_COLAB_FAST_SPEEDRUN_TOKENS)
    parser.add_argument("--max-batch-tokens", type=int, default=W83C_MAX_BATCH_TOKENS_256K)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--eval-interval-tokens", type=int, default=10_000_000)
    parser.add_argument("--shard0-val-tokens", type=int, default=OFFICIAL_SHARD0_VAL_TOKENS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave84_quantum_denoiser_speedrun_summary.json",
    )
    return parser.parse_args()


def main() -> None:
    """Optionally screen `D0..D5` at `num_layers` then launch the winning `Wave 84` speedrun."""
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    n_lay = int(args.num_layers)
    n_ve = min(3, max(1, n_lay // 2 if n_lay >= 2 else 1))

    ablation_report = None
    if args.screen_first:
        screen_cfg = Wave84AblationScreenConfig(
            num_layers=n_lay,
            complex_dim=int(args.complex_dim),
            seq_len=int(args.seq_len),
            ablation_tokens=int(args.ablation_tokens),
            batch_tokens=W84_ABLATION_BATCH_TOKENS,
            micro_batch_size=int(args.micro_batch_size),
        )
        screen_json = REPO_ROOT / ".cache" / f"wave84_{n_lay}l_diffusion_ablation_screen.json"
        ablation_report = run_wave84_diffusion_ablation_screen(
            cfg=screen_cfg, device=device, json_out=screen_json
        )
        win = ablation_report["winning_diff_spec"]
        diff_spec = Wave84DiffusionSpec(
            num_layers=int(win["num_layers"]),
            complex_dim=int(win["complex_dim"]),
            seq_len=int(win["seq_len"]),
            num_ve_banks=int(win["num_ve_banks"]),
            hash_prior_mode=LexicalHashPriorKind(str(win["hash_prior_mode"])),
            lindblad_mode=LindbladCorruptionKind(str(win["lindblad_mode"])),
            refinement_mode=RiemannianRefinementKind(str(win["refinement_mode"])),
            lindblad_tau_max=float(win["lindblad_tau_max"]),
        )
    else:
        l_mode = LindbladCorruptionKind(args.lindblad_mode)
        diff_spec = Wave84DiffusionSpec(
            num_layers=n_lay,
            complex_dim=int(args.complex_dim),
            seq_len=int(args.seq_len),
            num_ve_banks=n_ve,
            hash_prior_mode=LexicalHashPriorKind(args.hash_prior_mode),
            lindblad_mode=l_mode,
            refinement_mode=RiemannianRefinementKind(args.refinement_mode),
            lindblad_tau_max=W84_LINDBLAD_TAU_MAX if l_mode != LindbladCorruptionKind.NONE else 0.0,
        )

    speed_cfg = Wave84SpeedrunConfig(
        run_key=str(args.run_key),
        diff_spec=diff_spec,
        target_tokens=int(args.target_tokens),
        max_batch_tokens=int(args.max_batch_tokens),
        micro_batch_size=int(args.micro_batch_size),
        eval_interval_tokens=int(args.eval_interval_tokens),
        wsd_cooldown_fraction=W84_DEFAULT_COOLDOWN_FRACTION,
    )
    summary = run_wave84_quantum_denoiser_speedrun(
        cfg=speed_cfg,
        device=device,
        out_json_path=args.out_json,
        summary_json_path=args.summary_json,
        shard0_val_tokens=int(args.shard0_val_tokens),
    )
    if ablation_report is not None:
        summary["ablation_screen"] = ablation_report
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    off = summary["official_10m_shard0_t1024"]
    print(
        json.dumps(
            {
                "run_key": summary["run_key"],
                "winning_ablation_arm": ablation_report["winning_arm"] if ablation_report else None,
                "official_t1024_val_ce": off["official_shard0_val_ce"],
                "official_t1024_top1_pct": off["official_shard0_top1_pct"],
                "tok_per_s": summary["tok_per_s"],
                "wall_min": summary["wall_min"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
