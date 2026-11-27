#!/usr/bin/env python3
"""Master CLI Runner for Wave 89 `SPHERICAL_KET_GEODESIC` Deep (`24L, d=512` & `30L, d=384`) `900M` Speedruns (`EXPERIMENT_PLAN_110.md`).

Supports:
1. `--inspect-params-only`: Fast CPU parameter & `Depth-muP` trunk multiplier audit for `(L, d)`.
2. Full `Wave 89` `900M`-token rapid-convergence speedruns (`W89A` `24L, d=512` & `W89B` `30L, d=384`)
   with `SPHERICAL_KET_GEODESIC` (`MaxOutRMS == 1.0000`), zero-bias `Rep64K` (`65,536`-tok) mid-run
   screening, `100M / 300M / 600M / 900M` Official `10,485,760`-token `FineWeb` Shard-0 certifications,
   and post-run `Script 2` Jacobian & U-Net skip audit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.active_compute_and_eval_normalizer import (
    count_active_dense_and_sparse_params,
)
from qdlblocks.benchmarks.wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import W83C_MAX_BATCH_TOKENS_256K
from qdlblocks.benchmarks.wave86_deep_rapid_ketflow_runner import (
    DepthMuPScalingMode,
    W86_MAX_FINEWEB_SHARDS_9,
    Wave86DeepRuntimeSpec,
)
from qdlblocks.benchmarks.wave88_bounded_residual_deep_narrow_lab import Wave88ResidualEnvelopeMode
from qdlblocks.benchmarks.wave89_spherical_ket_deep_speedrun import (
    W89_COMPLEX_DIM_512,
    W89_COOLDOWN_FRACTION_40,
    W89_NUM_LAYERS_24L,
    W89_NUM_VE_BANKS_4,
    W89_SEQ_LEN_2048,
    W89_TARGET_TOKENS_900M,
    Wave89SphericalSpeedrunConfig,
    build_wave89_spherical_speedrun_adapter,
    run_wave89_spherical_ket_deep_speedrun,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Wave 89 SPHERICAL_KET_GEODESIC Deep (24L d=512 / 30L d=384) FineWeb speedrun."
    )
    parser.add_argument(
        "--run-key",
        type=str,
        default="w89a_24l_d512_ve4_spherical_ket_t2048_rapid900m_wsd",
    )
    parser.add_argument("--num-layers", type=int, default=W89_NUM_LAYERS_24L)
    parser.add_argument("--complex-dim", type=int, default=W89_COMPLEX_DIM_512)
    parser.add_argument("--num-ve-banks", type=int, default=W89_NUM_VE_BANKS_4)
    parser.add_argument("--seq-len", type=int, default=W89_SEQ_LEN_2048)
    parser.add_argument("--target-tokens", type=int, default=W89_TARGET_TOKENS_900M)
    parser.add_argument(
        "--wsd-cooldown-fraction",
        type=float,
        default=W89_COOLDOWN_FRACTION_40,
    )
    parser.add_argument(
        "--envelope-mode",
        type=str,
        choices=[m.value for m in Wave88ResidualEnvelopeMode],
        default=Wave88ResidualEnvelopeMode.SPHERICAL_KET_GEODESIC.value,
    )
    parser.add_argument(
        "--depth-mup-mode",
        type=str,
        choices=[m.value for m in DepthMuPScalingMode],
        default=DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L.value,
    )
    parser.add_argument("--max-batch-tokens", type=int, default=W83C_MAX_BATCH_TOKENS_256K)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--eval-interval-tokens", type=int, default=10_000_000)
    parser.add_argument("--shard0-val-tokens", type=int, default=OFFICIAL_SHARD0_VAL_TOKENS)
    parser.add_argument("--max-shards", type=int, default=W86_MAX_FINEWEB_SHARDS_9)
    parser.add_argument("--no-ensure-shards", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--inspect-params-only", action="store_true")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path(".cache/wave89_spherical_deep_summary.json"),
    )
    parser.add_argument("--out-json", type=Path, default=None)
    return parser


def _resolve_repo_path(p: Path | None) -> Path | None:
    if p is None:
        return None
    return p if p.is_absolute() else (REPO_ROOT / p)


def main() -> int:
    args = build_arg_parser().parse_args()
    dev = torch.device(args.device)
    summary_path = _resolve_repo_path(args.summary_json)

    cfg = Wave89SphericalSpeedrunConfig(
        run_key=str(args.run_key),
        num_layers=int(args.num_layers),
        complex_dim=int(args.complex_dim),
        num_ve_banks=int(args.num_ve_banks),
        seq_len=int(args.seq_len),
        target_tokens=int(args.target_tokens),
        wsd_cooldown_fraction=float(args.wsd_cooldown_fraction),
        envelope_mode=Wave88ResidualEnvelopeMode(str(args.envelope_mode)),
    )
    dm_mode = DepthMuPScalingMode(str(args.depth_mup_mode))

    if args.inspect_params_only:
        adapter, _, mup_info = build_wave89_spherical_speedrun_adapter(
            cfg=cfg,
            device=torch.device("cpu"),
            micro_batch_size=int(args.micro_batch_size),
            compile_cuda=False,
            depth_mup_mode=dm_mode,
            seed=int(args.seed),
        )
        p_info = adapter.parameter_breakdown()
        active_bd = count_active_dense_and_sparse_params(adapter.model)
        meta = {
            "run_key": cfg.run_key,
            "num_layers": cfg.num_layers,
            "complex_dim": cfg.complex_dim,
            "real_dim": 2 * cfg.complex_dim,
            "aspect_ratio_d_real_over_l": round((2.0 * cfg.complex_dim) / cfg.num_layers, 3),
            "total_params_M": round(float(p_info["total_params"]) / 1.0e6, 4),
            "active_dense_params_M": active_bd.active_dense_params_m,
            "sparse_lookup_params_M": active_bd.sparse_lookup_params_m,
            "depth_mup_info": mup_info,
        }
        if summary_path is not None:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(json.dumps(meta, indent=2), flush=True)
        return 0

    runtime = Wave86DeepRuntimeSpec(
        max_batch_tokens=int(args.max_batch_tokens),
        micro_batch_size=int(args.micro_batch_size),
        eval_interval_tokens=int(args.eval_interval_tokens),
        shard0_val_tokens=int(args.shard0_val_tokens),
        max_shards=int(args.max_shards),
        ensure_shards=not bool(args.no_ensure_shards),
        compile_cuda=not bool(args.no_compile),
        seed=int(args.seed),
    )
    report = run_wave89_spherical_ket_deep_speedrun(
        cfg=cfg,
        runtime=runtime,
        device=dev,
        out_json_path=_resolve_repo_path(args.out_json),
        summary_json_path=summary_path,
        depth_mup_mode=dm_mode,
    )
    print(
        f"\n[W89 SPHERICAL KET DEEP SPEEDRUN COMPLETE] {cfg.run_key} ({cfg.num_layers}L, d={cfg.complex_dim}) | "
        f"Official 10.49M Shard-0={report['val_ce']:.5f} | "
        f"Rep64K={report['final_rep64k_val_ce']:.5f} | "
        f"MaxOutRMS={report['max_layer_out_rms']:.4f} (Gate={report['passes_anti_swamping_gate']}) | "
        f"{report['tok_per_s']:,.0f} tok/s ({report['wall_min']:.2f} min)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
