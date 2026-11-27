#!/usr/bin/env python3
"""Colab Fleet Runner for `Wave 83C` Deep `12L, d=512, T=1024, ve=3, B_max=256K` Speedrun.

Executes the `900M`-token 9-shard `FineWeb` speedrun on Colab `RTX PRO 6000 Blackwell (96 GB)`
with:
  1. `12` layers (`6` encoder `L0..L5` <-> `6` decoder `L6..L11` with `6` `RMSMatchedHeadGatedUNetSkip`
     bridges, `ve=3` mirror `value_embeds` banks, `6` pure middle compositional layers `L3..L8`, and
     non-dying `monotone_leaky_boson`),
  2. Closed-loop `DynamicThermalGapBatchController` stepping `16K -> 32K -> 64K -> 128K -> 256K`
     (`262,144` tokens/step) while capping `max_lr_multiplier = 1.95`, and
  3. `35%` WSD linear cooldown (`585M -> 900M` tokens) + `100M / 300M / 600M / 900M` Official
     `10,485,760`-token `FineWeb` Shard-0 milestones + pre-quench trajectory soup.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from qdlblocks.benchmarks.architecture_xray_diagnostics import REPO_ROOT
from qdlblocks.benchmarks.wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from qdlblocks.benchmarks.wave82_deep_wide_900m_baton import W82_DEFAULT_900M_TOKENS
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import (
    W83C_BLACKWELL_MICRO_BATCH_12L,
    W83C_DEEP_NUM_LAYERS_12L,
    W83C_EARLY_WSD_COOLDOWN_FRACTION,
    W83C_MAX_BATCH_TOKENS_256K,
    Wave83CColab12LConfig,
    Wave83CHorizonSpec,
    run_wave83c_deep_256k_speedrun,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI flags compatible with `scripts/colab_fleet.py` (`--out-json`)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-key",
        type=str,
        default="w83c_d512_12l_t1024_ve3_b256k_cd35_900m_wsd",
    )
    parser.add_argument("--num-layers", type=int, default=W83C_DEEP_NUM_LAYERS_12L)
    parser.add_argument("--complex-dim", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--num-ve-banks", type=int, default=3)
    parser.add_argument("--max-batch-tokens", type=int, default=W83C_MAX_BATCH_TOKENS_256K)
    parser.add_argument("--micro-batch-size", type=int, default=W83C_BLACKWELL_MICRO_BATCH_12L)
    parser.add_argument(
        "--cooldown-fraction",
        type=float,
        default=W83C_EARLY_WSD_COOLDOWN_FRACTION,
    )
    parser.add_argument("--target-tokens", type=int, default=W82_DEFAULT_900M_TOKENS)
    parser.add_argument("--eval-interval-tokens", type=int, default=10_000_000)
    parser.add_argument("--shard0-val-tokens", type=int, default=OFFICIAL_SHARD0_VAL_TOKENS)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave83c_12l_256k_900m_summary.json",
    )
    return parser.parse_args()


def main() -> None:
    """Launch `Wave 83C` `12L, B_max=256K` closed-loop speedrun."""
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cfg = Wave83CColab12LConfig(
        run_key=str(args.run_key),
        num_layers=int(args.num_layers),
        complex_dim=int(args.complex_dim),
        seq_len=int(args.seq_len),
        num_ve_banks=int(args.num_ve_banks),
        max_batch_tokens=int(args.max_batch_tokens),
        micro_batch_size=int(args.micro_batch_size),
        wsd_cooldown_fraction=float(args.cooldown_fraction),
    )
    horizon = Wave83CHorizonSpec(
        target_tokens=int(args.target_tokens),
        eval_interval_tokens=int(args.eval_interval_tokens),
        shard0_val_tokens=int(args.shard0_val_tokens),
    )
    summary = run_wave83c_deep_256k_speedrun(
        cfg=cfg,
        horizon=horizon,
        device=device,
        out_json_path=args.out_json,
        summary_json_path=args.summary_json,
    )
    off = summary["official_10m_shard0_t1024"]
    print(
        json.dumps(
            {
                "run_key": summary["run_key"],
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
