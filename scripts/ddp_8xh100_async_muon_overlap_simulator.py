#!/usr/bin/env python3
"""Distributed `8xH100` Async-Overlapped `DistStiefelMuon` Simulator (`Wave 82` / `EXPERIMENT_PLAN_102.md`).

Promoted from `Wave 81` `Nice-to-Have` backlog (`scripts/TOOLING_BACKLOG.md`):
1. Verifies live `8`-rank numerical parity (`max_abs_param_diff < 1e-6`) between single-GPU
   `StiefelMuon` and `8`-rank layer-pipelined `DistStiefelMuon` on actual `8L, d=512` (`230.18M`
   params, `127.24M` trunk) parameter tensors.
2. Benchmarks live CUDA `PolarExpress` + `NorMuon` kernel latencies across canonical `(3D, D)` and
   `(D, D)` trunk operator shapes ($D \\in \\{768, 1024\\}$).
3. Runs discrete-event 2-stream (`compute_stream`, `nvlink_comm_stream`) `8xH100 SXM5 80GB`
   overlap simulations comparing `Naive Blocking DDP`, `Bucketed DDP`, `LPT DistStiefelMuon`, and
   `Reverse-Topological Layer-Pipelined DistStiefelMuon` (`owner = layer_idx % 8`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch

from qdlblocks.benchmarks import (
    DistMuonClusterSpec,
    FusedUnifiedBatonConfig,
    REPO_ROOT,
    Wave81AcceleratedConfig,
    Wave82CompiledEpilogueBatonLM,
    Wave82ScaleVariantKind,
    get_wave82_scale_spec,
    partition_muon_parameters_across_ranks,
    profile_live_polar_express_shapes,
    simulate_8xh100_backward_muon_overlap,
    verify_dist_stiefel_muon_8rank_parity,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments (`<= 8` options)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--parity-steps", type=int, default=3)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave82_dist_muon_8xh100_simulation.json",
    )
    return parser.parse_args()


def _build_8l_d512_model_for_audit(device: torch.device) -> Wave82CompiledEpilogueBatonLM:
    """Instantiate `8L, d=512, T=1024` (`230.18M` params) for live parity & sharding audit."""
    spec = get_wave82_scale_spec(Wave82ScaleVariantKind.S4_D512_8L_T1024)
    cfg = FusedUnifiedBatonConfig(
        vocab_size=50257,
        complex_dim=spec.complex_dim,
        num_layers=spec.num_layers,
        schur_mode="in_attn_head_pair",
        use_horizon_mtp_mps=True,
        attn_backend="auto_flex",
        compile_backbone=False,
    )
    w81_cfg = Wave81AcceleratedConfig(
        base_variant=spec.base_w80_proxy,
        precision_mode="bf16_padded",
        rms_matched_schur=True,
        compile_backbone=False,
        num_layers_override=spec.num_layers,
    )
    return Wave82CompiledEpilogueBatonLM(cfg, w81_cfg, compile_epilogue=False).to(device)


def main() -> None:
    """Run live `8`-rank parity, CUDA `PolarExpress` timing, & `8xH100` overlap timelines."""
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    print("=== Part A: Live 8-Rank DistStiefelMuon Parity & Sharding Audit (8L, d=512, 230.2M) ===")
    model = _build_8l_d512_model_for_audit(device)
    parity = verify_dist_stiefel_muon_8rank_parity(
        model=model,
        num_layers=8,
        world_size=args.world_size,
        steps=args.parity_steps,
    )
    excluded = {id(model.wte_ket.weight), id(model.lm_head.weight)}
    named_muon = [
        (n, p)
        for n, p in model.named_parameters()
        if p.requires_grad
        and id(p) not in excluded
        and p.ndim >= 2
        and min(p.shape[-2], p.shape[-1]) >= 8
        and "ctx_gate_proj" not in n
        and "smear_gate" not in n
    ]
    lpt_part = partition_muon_parameters_across_ranks(
        named_muon, num_layers=8, world_size=args.world_size, strategy="lpt_greedy"
    )
    pipe_part = partition_muon_parameters_across_ranks(
        named_muon, num_layers=8, world_size=args.world_size, strategy="layer_pipelined"
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"  8-Rank Parity Pass = {parity['parity_pass']} | "
        f"max_abs_diff = {parity['max_abs_param_diff']:.3e} | "
        f"max_rel_frob_diff = {parity['max_rel_frob_diff']:.3e}"
    )
    print(
        f"  LPT Greedy Sharding     : load_ratio={lpt_part['max_to_mean_load_ratio']:.4f}x | "
        f"FLOPs saved/GPU={lpt_part['per_gpu_flop_saving_pct']:.2f}%"
    )
    print(
        f"  Layer-Pipelined Sharding: load_ratio={pipe_part['max_to_mean_load_ratio']:.4f}x | "
        f"FLOPs saved/GPU={pipe_part['per_gpu_flop_saving_pct']:.2f}%"
    )

    print("\n=== Part B: Live CUDA PolarExpress + NorMuon Shape Micro-Benchmarks ===")
    shapes = [(2304, 768), (768, 768), (3072, 1024), (1024, 1024), (4096, 1024)]
    live_shapes = profile_live_polar_express_shapes(shapes=shapes, device=device)
    for rec in live_shapes:
        print(
            f"  Shape {str(rec['shape']):14s} ({rec['numel_M']:5.2f}M): "
            f"{rec['measured_latency_ms']:6.3f} ms | {rec['polar_gflops']:6.2f} GFLOPs | "
            f"{rec['realized_tflops_per_s']:6.2f} TFLOP/s"
        )

    print("\n=== Part C: 8xH100 SXM5 80GB NVLink 4.0 Discrete-Event Overlap Simulation ===")
    cluster = DistMuonClusterSpec(world_size=args.world_size)
    archs = [
        {
            "arch_id": "h100_6l_d384_t1024",
            "label": "6L d=384 (D=768), T=1024, B_global=524,288",
            "num_layers": 6,
            "complex_dim": 384,
            "seq_len": 1024,
            "b_global_tokens": 524_288,
            "total_params_M": 130.91,
            "trunk_params_M": 53.68,
        },
        {
            "arch_id": "h100_8l_d512_t1024",
            "label": "8L d=512 (D=1024), T=1024, B_global=262,144",
            "num_layers": 8,
            "complex_dim": 512,
            "seq_len": 1024,
            "b_global_tokens": 262_144,
            "total_params_M": 230.18,
            "trunk_params_M": 127.24,
        },
        {
            "arch_id": "h100_12l_d512_t2048",
            "label": "12L d=512 (D=1024), T=2048, B_global=262,144",
            "num_layers": 12,
            "complex_dim": 512,
            "seq_len": 2048,
            "b_global_tokens": 262_144,
            "total_params_M": 293.88,
            "trunk_params_M": 190.86,
        },
    ]
    sim_reports: list[dict[str, Any]] = []
    for ac in archs:
        sim = simulate_8xh100_backward_muon_overlap(ac, cluster=cluster)
        sim_reports.append(sim)
        m_naive = sim["modes"]["naive_blocking_ddp_replicated_muon"]
        m_pipe = sim["modes"]["layer_pipelined_dist_muon"]
        print(
            f"  [{ac['arch_id']:20s}] Naive DDP: {m_naive['step_total_ms']:6.2f} ms "
            f"({m_naive['cluster_tok_per_s']:,.0f} tok/s) -> "
            f"Layer-Pipelined DistMuon: {m_pipe['step_total_ms']:6.2f} ms "
            f"({m_pipe['cluster_tok_per_s']:,.0f} tok/s, {m_pipe['speedup_vs_naive_ddp']:.3f}x, "
            f"900M={m_pipe['wall_minutes_900m']:.2f}m, 1.8B={m_pipe['wall_minutes_1800m']:.2f}m)"
        )

    payload = {
        "status": "ok",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "parity_verification_8l_d512": parity,
        "sharding_comparison_8l_d512": {
            "lpt_greedy": {k: v for k, v in lpt_part.items() if k != "assignments"},
            "layer_pipelined": {k: v for k, v in pipe_part.items() if k != "assignments"},
        },
        "live_cuda_polar_express_shapes": live_shapes,
        "h100_8gpu_overlap_simulations": sim_reports,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Saved] {args.json_out}")


if __name__ == "__main__":
    main()
