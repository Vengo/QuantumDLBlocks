#!/usr/bin/env python3
"""CLI Runner for Wave 90 High-Depth Completely Quantum Architectures Study (`EXPERIMENT_PLAN_111.md`).

Executes `6L` vs. `24L` controlled local training + Official `10,485,760`-token `FineWeb`
Shard-0 certification across:
- `Q1` (`W90A` `6L` vs. `W90B` `24L`): `100%` `exp`/`softmax`-free Complex Unitary Born-Interference + Parseval Readout
- `Q2` (`W90C` `6L` vs. `W90D` `24L`): `100%` End-to-End `exp`/`softmax`/`logsumexp`-Free Vacuum Polynomial Born POVM GPT
- `Q3` (`W90E` `6L` vs. `W90F` `24L`): `100%` Pure Density-Matrix D(C^16)^8 Hilbert-Schmidt + Schur Channel GPT
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS  # noqa: E402
from qdlblocks.benchmarks.wave90_deep_pure_quantum_lab import (  # noqa: E402
    W90_DEFAULT_TARGET_TOKENS_12M,
    Wave90ArmVariant,
    Wave90RuntimeSpec,
    run_wave90_deep_pure_quantum_suite,
)

SHORT_ALIAS_MAP: dict[str, Wave90ArmVariant] = {
    "w90a": Wave90ArmVariant.W90A_6L_Q1_UNITARY_BORN,
    "w90b": Wave90ArmVariant.W90B_24L_Q1_UNITARY_BORN,
    "w90c": Wave90ArmVariant.W90C_6L_Q2_E2E_POLY_BORN,
    "w90d": Wave90ArmVariant.W90D_24L_Q2_E2E_POLY_BORN,
    "w90e": Wave90ArmVariant.W90E_6L_Q3_PURE_DENSITY,
    "w90f": Wave90ArmVariant.W90F_24L_Q3_PURE_DENSITY,
}


def resolve_wave90_variants(raw_variants: str) -> tuple[Wave90ArmVariant, ...]:
    """Parse `all` or comma-separated `W90A..W90F` / enum values (`<= 8` args)."""
    clean = raw_variants.strip().lower()
    if clean == "all":
        return tuple(Wave90ArmVariant)
    by_val = {v.value.lower(): v for v in Wave90ArmVariant}
    selected: list[Wave90ArmVariant] = []
    for tok in [t.strip().lower() for t in raw_variants.split(",") if t.strip()]:
        if tok in SHORT_ALIAS_MAP:
            selected.append(SHORT_ALIAS_MAP[tok])
        elif tok in by_val:
            selected.append(by_val[tok])
        else:
            valid_keys = ", ".join(list(SHORT_ALIAS_MAP.keys()) + ["all"])
            raise ValueError(f"Unknown Wave 90 variant {tok!r}; expected one of: {valid_keys}")
    if not selected:
        raise ValueError("No Wave 90 variants selected.")
    return tuple(selected)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `scripts/run_wave90_deep_pure_quantum_study.py`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants",
        type=str,
        default="all",
        help="Comma-separated variants (e.g. w90a,w90b,w90c,w90d,w90e,w90f) or 'all'.",
    )
    parser.add_argument("--target-tokens", type=int, default=W90_DEFAULT_TARGET_TOKENS_12M)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-tokens", type=int, default=32_768)
    parser.add_argument("--eval-interval-tokens", type=int, default=3_145_728)
    parser.add_argument("--shard0-val-tokens", type=int, default=OFFICIAL_SHARD0_VAL_TOKENS)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reuse-completed", action="store_true")
    parser.add_argument("--no-ensure-shards", action="store_true")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave90_deep_pure_quantum_summary.json",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for `Wave 90` High-Depth Completely Quantum Architectures Study."""
    args = build_arg_parser().parse_args(argv)
    variants = resolve_wave90_variants(args.variants)
    runtime = Wave90RuntimeSpec(
        target_tokens=int(args.target_tokens),
        seq_len=int(args.seq_len),
        batch_tokens=int(args.batch_tokens),
        eval_interval_tokens=int(args.eval_interval_tokens),
        shard0_val_tokens=int(args.shard0_val_tokens),
        ensure_shards=not bool(args.no_ensure_shards),
        seed=int(args.seed),
    )
    dev = torch.device(args.device)
    summary = run_wave90_deep_pure_quantum_suite(
        variants=variants,
        runtime=runtime,
        device=dev,
        summary_json_path=args.json_out,
        reuse_completed=bool(args.reuse_completed),
    )
    print("\n=== [Wave 90 Deep Completely Quantum Study Complete] ===", flush=True)
    for arm in summary["arms"]:
        q_ok = arm["quantum_conservation_and_grad_audit"]["passes_quantum_conservation_and_grad_gate"]
        print(
            f"  {arm['variant']}: Off10.49M={arm['official_10m_val_ce']:.4f} "
            f"(Top1={arm['official_10m_top1_pct']:.2f}%) | Rep64K={arm['final_rep64k_val_ce']:.4f} | "
            f"{arm['tok_per_s']:,.0f} tok/s | QGate={q_ok}",
            flush=True,
        )
    print(f"  Hypothesis verdicts: {summary['hypothesis_comparisons']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
