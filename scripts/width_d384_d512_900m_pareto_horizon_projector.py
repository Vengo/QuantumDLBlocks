#!/usr/bin/env python3
"""Width (`d=384, 512`) & `T=1024` `900M`-Token Pareto Horizon Projector (`Wave 80` / `EXPERIMENT_PLAN_100.md`).

Promoted from `Wave 79` `Nice-to-Have` backlog (`scripts/TOOLING_BACKLOG.md`). Benchmarks live CUDA
`tok/s`, TFLOP/s, and peak VRAM across `(d=256, 384, 512) x (T=512, 1024)` with `<BOS>` `FlexAttention`
`BlockMask`, incorporates verified Official `10,485,760`-token Shard-0 anchors (including `Wave 80`
`100M` results when `--wave80-summary-json` is supplied), and projects `100M / 300M / 600M / 900M`
Val CE and RTX 5060 Ti wall-clock hours toward `< 3.28`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch

from qdlblocks.benchmarks import (
    REPO_ROOT,
    OfficialShard0AnchorPoint,
    project_width_context_900m_pareto_horizons,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments (`<= 8` options)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-steps", type=int, default=8)
    parser.add_argument(
        "--wave80-summary-json",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave80_width_context_scaling_summary.json",
    )
    parser.add_argument("--t1024-gain-nats", type=float, default=0.065)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave80_900m_pareto_projection.json",
    )
    return parser.parse_args()


def _extract_wave80_anchors_and_ctx_gain(
    summary_path: Path,
    default_gain: float,
) -> tuple[list[OfficialShard0AnchorPoint], float]:
    """Load any completed `Wave 80` `100M` Shard-0 anchors & empirical `T=1024` gain (`<= 8` args)."""
    extra: list[OfficialShard0AnchorPoint] = []
    ctx_gain = float(default_gain)
    if not summary_path.exists():
        return extra, ctx_gain

    data = json.loads(summary_path.read_text(encoding="utf-8"))
    sprints = {row["variant"]: row for row in data.get("iso_token_sprints", [])}
    s0 = sprints.get("w80_s0_d256_6l_t512")
    s1 = sprints.get("w80_s1_d256_6l_t1024")
    if s0 is not None and s1 is not None:
        raw_delta = float(s0["final_slow_ema_val_ce"]) - float(s1["final_slow_ema_val_ce"])
        if 0.01 <= raw_delta <= 0.25:
            ctx_gain = raw_delta

    spin = data.get("speedrun_100m")
    if isinstance(spin, dict) and "official_shard0_eval" in spin:
        ev = spin["official_shard0_eval"]
        trunk_m = float(spin["trunk_params"]) / 1.0e6
        tok_m = float(spin["total_tokens"]) / 1.0e6
        extra.append(
            OfficialShard0AnchorPoint(
                label=f"Wave 80 {spin['variant']} ({int(round(tok_m))}M WSD, T={spin['seq_len']})",
                trunk_params_m=trunk_m,
                tokens_m=tok_m,
                seq_len=int(spin["seq_len"]),
                official_shard0_ce=float(ev["official_shard0_val_ce"]),
            )
        )
        ev_512 = spin.get("official_shard0_eval_t512")
        if isinstance(ev_512, dict) and int(spin["seq_len"]) == 1024:
            emp_100m_ctx = float(ev_512["official_shard0_val_ce"]) - float(
                ev["official_shard0_val_ce"]
            )
            if 0.01 <= emp_100m_ctx <= 0.25:
                ctx_gain = emp_100m_ctx
            extra.append(
                OfficialShard0AnchorPoint(
                    label=f"Wave 80 {spin['variant']} ({int(round(tok_m))}M WSD, Eval T=512)",
                    trunk_params_m=trunk_m,
                    tokens_m=tok_m,
                    seq_len=512,
                    official_shard0_ce=float(ev_512["official_shard0_val_ce"]),
                )
            )
    return extra, ctx_gain


def _print_pareto_tables(report: dict[str, Any]) -> None:
    """Print live CUDA roofline and `100M..900M` Shard-0 Val CE projection tables."""
    print(f"\n=== Live Hardware Roofline ({report['hardware_device']}) ===")
    print(
        "Variant                | d (2d)   | T    | B (mb) | TrunkM | TotalM | Steady tok/s | TFLOP/s | Peak VRAM"
    )
    print("-" * 108)
    for r in report["roofline_benchmarks"]:
        print(
            f"{r['variant']:22s} | {r['complex_dim']:3d}({r['real_dim']:4d}) | {r['seq_len']:4d} | "
            f"{r['effective_batch_size']:2d}({r['micro_batch_size']:2d}) | "
            f"{r['trunk_params'] / 1e6:6.2f} | {r['total_params'] / 1e6:6.2f} | "
            f"{r['steady_tok_per_s']:12,.1f} | {r['achieved_tflops_per_s']:7.2f} | "
            f"{r['peak_vram_mb']:7.1f} MB"
        )

    law = report["fitted_scaling_law"]
    print(
        f"\n=== Fitted Official 10.49M Shard-0 Scaling Law (RMSE={law['anchor_rmse_nats']:.4f} nats) ===\n"
        f"L(N_trunk, D_tok, T_ctx) = {law['e_inf_floor']:.2f} + {law['a_capacity_coeff']:.3f} * N_M^(-{law['alpha_n_exp']:.3f}) "
        f"+ {law['b_horizon_coeff']:.3f} * D_M^(-{law['beta_d_exp']:.3f}) - {law['gamma_ctx_ln_coeff']:.4f} * ln(T/512)"
    )

    print("\n=== Projected Official 10.49M Shard-0 Val CE & RTX 5060 Ti Wall-Clock Hours ===")
    print(
        "Config         | TrunkM | Est tok/s | L_inf(D->inf) | 100M CE (hr)   | 300M CE (hr)   | "
        "600M CE (hr)   | 900M CE (hr)   | D for <3.28"
    )
    print("-" * 132)
    for tr in report["pareto_trajectories"]:
        h = tr["horizons"]
        d328 = (
            f"{tr['tokens_M_required_for_3_28']:,.0f}M"
            if tr["tokens_M_required_for_3_28"] is not None
            else "cap-bound"
        )
        print(
            f"{tr['config_tag']:14s} | {tr['est_trunk_params_M']:6.2f} | {tr['est_tok_per_s']:9,.1f} | "
            f"   {tr['infinite_data_asymptote_ce']:6.4f}     | "
            f"{h['100M']['projected_shard0_ce']:.4f} ({h['100M']['est_rtx5060ti_hours']:4.2f}h) | "
            f"{h['300M']['projected_shard0_ce']:.4f} ({h['300M']['est_rtx5060ti_hours']:4.2f}h) | "
            f"{h['600M']['projected_shard0_ce']:.4f} ({h['600M']['est_rtx5060ti_hours']:5.2f}h) | "
            f"{h['900M']['projected_shard0_ce']:.4f} ({h['900M']['est_rtx5060ti_hours']:5.2f}h) | {d328}"
        )


def main() -> None:
    """Entrypoint for `width_d384_d512_900m_pareto_horizon_projector.py`."""
    args = parse_args()
    t0 = time.perf_counter()
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    extra_anchors, ctx_gain = _extract_wave80_anchors_and_ctx_gain(
        args.wave80_summary_json, default_gain=float(args.t1024_gain_nats)
    )
    report = project_width_context_900m_pareto_horizons(
        device=dev,
        benchmark_steps=int(args.benchmark_steps),
        extra_anchors=extra_anchors,
        empirical_t1024_gain_nats=ctx_gain,
    )
    report["status"] = "ok"
    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    _print_pareto_tables(report)

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Saved 900M Pareto projection -> {args.json_out} ({report['elapsed_sec']}s)]")


if __name__ == "__main__":
    main()
