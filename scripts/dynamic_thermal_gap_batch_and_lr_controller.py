#!/usr/bin/env python3
"""Closed-Loop Thermal-Gap Batch & LR Controller Inspector & CUDA Sprint (`Wave 82` / `EXPERIMENT_PLAN_102.md`).

Promoted from `Wave 81` `Nice-to-Have` backlog (`scripts/TOOLING_BACKLOG.md`):
1. Audits the loss-adaptive critical-batch law $\\widehat{B}_{\\text{simple}}(L)$ across `L = 6.6 -> 3.2`.
2. Replays the empirical `Wave 81` `300M` trajectory (`w81_..._300m_wsd_results.json`) through
   `DynamicThermalGapBatchController` to verify exact plateau detection (`16K->32K->64K->131K`).
3. Runs a controlled 3-arm CUDA `FineWeb` validation sprint comparing:
   - `C0_const_16k`: Constant `B = 16,384`, `lr = 1.00x`
   - `C1_fixed_late_ramp`: Fixed late ramp (`tau=0.65`)
   - `C2_closed_loop_thermal_str`: Closed-loop `DynamicThermalGapBatchController` + `TokenInvariantForeachEMATracker`
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

import torch

from qdlblocks.benchmarks import (
    BOSAlignedMultiShardStreamer,
    DynamicThermalGapBatchController,
    REPO_ROOT,
    ThermalBatchControllerConfig,
    TokenInvariantForeachEMATracker,
    Wave82ScaleVariantKind,
    build_shard0_validation_packs,
    build_wave82_deep_wide_adapter,
    discover_available_fineweb_shards,
    predict_loss_adaptive_b_simple,
    replay_trajectory_with_thermal_controller,
)

DEFAULT_W81_RESULTS_JSON: Path = (
    REPO_ROOT
    / ".cache"
    / "live_logs"
    / "w81_w80_s2_d384_6l_t1024_bf16_padded_bos_aligned_100pct_ramped_300m_wsd_results.json"
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments (`<= 8` options)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--w81-results-json", type=Path, default=DEFAULT_W81_RESULTS_JSON)
    parser.add_argument("--sprint-tokens", type=int, default=4_915_200)
    parser.add_argument("--eval-every-tokens", type=int, default=819_200)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave82_thermal_batch_controller_audit.json",
    )
    return parser.parse_args()


def _build_b_simple_curve() -> list[dict[str, float]]:
    """Tabulate $\\widehat{B}_{\\text{simple}}(L)$ across canonical `FineWeb` cross-entropy regimes."""
    losses = [6.616, 5.50, 4.80, 4.242, 3.915, 3.60, 3.40, 3.28]
    return [
        {
            "val_loss_nats": round(lv, 3),
            "predicted_b_simple_tokens": round(predict_loss_adaptive_b_simple(lv), 1),
        }
        for lv in losses
    ]


def _replay_wave81_300m(results_path: Path) -> dict[str, Any]:
    """Replay saved `Wave 81` `300M` `[EVAL]` checkpoints through `DynamicThermalGapBatchController`."""
    if not results_path.exists():
        return {"status": "skipped_missing_w81_json"}
    raw = json.loads(results_path.read_text(encoding="utf-8"))
    evals = [
        e for e in raw.get("evals", []) if "hot_val_ce" in e and "slow_ema_val_ce" in e
    ]
    cfg = ThermalBatchControllerConfig(
        initial_batch_tokens=16_384,
        max_batch_tokens=131_072,
        str_threshold=0.16,
        min_dwell_fraction=0.08,
        patience_evals=1,
    )
    return replay_trajectory_with_thermal_controller(
        checkpoints=evals,
        target_tokens=300_000_000,
        cfg=cfg,
    )


def _run_live_three_arm_sprint(
    sprint_tokens: int,
    eval_every_tokens: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Run controlled iso-token sprint comparing static `16K`, fixed late ramp, & closed-loop `STR`."""
    seq_len = 1024
    val_packs = build_shard0_validation_packs(num_tokens=8192)
    x_val, y_val = val_packs[seq_len]
    shards = discover_available_fineweb_shards(max_shards=2)
    is_cuda = device.type == "cuda"

    arms = [
        ("C0_const_16k", "Constant B=16K (lr=1.00x)"),
        ("C1_fixed_late_ramp", "Fixed Late Ramp (tau=0.65: 16K->32K)"),
        ("C2_closed_loop_str", "Closed-Loop Thermal-Gap STR Controller (16K->32K->64K)"),
    ]
    results: list[dict[str, Any]] = []

    for arm_id, arm_label in arms:
        if is_cuda:
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()

        adapter = build_wave82_deep_wide_adapter(
            variant=Wave82ScaleVariantKind.S2_D384_6L_T1024,
            device=device,
            precision_mode="bf16_padded",
            compile_backbone=is_cuda,
            compile_epilogue=is_cuda,
            lr_scale=1.0,
            seed=1337,
        )
        adapter.warmup_steps = 25
        ema = TokenInvariantForeachEMATracker(adapter.model, shadow_dtype=torch.float32)
        streamer = BOSAlignedMultiShardStreamer(shards, packing_mode="bos_aligned_100pct")
        ctrl = DynamicThermalGapBatchController(
            ThermalBatchControllerConfig(
                initial_batch_tokens=16_384,
                max_batch_tokens=65_536,
                str_threshold=0.22,
                b_crit_undershoot_ratio=0.45,
                min_dwell_fraction=0.20,
                patience_evals=1,
            )
        )

        step0 = ema.evaluate_hot_fast_slow(adapter, x_val, y_val, micro_batch=4)
        ctrl.observe_checkpoint(0, sprint_tokens, step0["hot_val_ce"], step0["slow_ema_val_ce"])

        consumed = 0
        step = 0
        steady_sec = 0.0
        steady_tok = 0
        t0 = time.perf_counter()
        snaps: list[dict[str, Any]] = []

        while consumed < sprint_tokens:
            tau = float(consumed) / float(max(1, sprint_tokens))
            if arm_id == "C0_const_16k":
                cur_b = 16_384
                adapter.set_dynamic_batch_hyperparams(1.0, 0.92)
            elif arm_id == "C1_fixed_late_ramp":
                cur_b = 32_768 if tau >= 0.65 else 16_384
                adapter.set_dynamic_batch_hyperparams(1.22 if tau >= 0.65 else 1.0, 0.92)
            else:
                cur_b = ctrl.current_batch_tokens

            bsz = max(1, cur_b // seq_len)
            step_tok = bsz * seq_len
            step += 1
            tau_after = min(1.0, float(consumed + step_tok) / float(max(1, sprint_tokens)))
            xb, yb, _ = streamer.sample_sequential_batch(step - 1, bsz, seq_len, device)

            if is_cuda:
                torch.cuda.synchronize()
            ts = time.perf_counter()
            adapter.train_step_at_tau(xb, yb, step=step, tau_progress=tau_after)
            if is_cuda:
                torch.cuda.synchronize()
            dt = time.perf_counter() - ts
            if step > 2:
                steady_sec += dt
                steady_tok += step_tok

            consumed += step_tok
            ema.update(step_tokens=step_tok, in_quench=(tau_after >= 0.80))

            if consumed >= sprint_tokens or (
                consumed // eval_every_tokens > (consumed - step_tok) // eval_every_tokens
            ):
                ev = ema.evaluate_hot_fast_slow(adapter, x_val, y_val, micro_batch=4)
                if arm_id == "C2_closed_loop_str":
                    dec = ctrl.observe_checkpoint(
                        consumed, sprint_tokens, ev["hot_val_ce"], ev["slow_ema_val_ce"]
                    )
                    if dec.stepped_up:
                        adapter.set_dynamic_batch_hyperparams(
                            dec.new_lr_multiplier, dec.new_muon_momentum
                        )
                snaps.append(
                    {
                        "tokens_M": round(consumed / 1.0e6, 3),
                        "batch_tokens": cur_b,
                        "hot_val_ce": ev["hot_val_ce"],
                        "slow_ema_val_ce": ev["slow_ema_val_ce"],
                        "thermal_gap_slow": ev["thermal_gap_slow"],
                        "top1_acc": max(ev["hot_top1_acc"], ev["slow_ema_top1_acc"]),
                    }
                )

        wall_s = time.perf_counter() - t0
        tps = float(steady_tok) / max(1.0e-6, steady_sec) if steady_sec > 0 else consumed / wall_s
        fin = snaps[-1]
        best_ce = min(min(s["hot_val_ce"], s["slow_ema_val_ce"]) for s in snaps)
        rec = {
            "arm_id": arm_id,
            "label": arm_label,
            "steps_executed": step,
            "tokens_M": round(consumed / 1.0e6, 3),
            "tok_per_s": round(tps, 1),
            "wall_sec": round(wall_s, 2),
            "final_hot_val_ce": fin["hot_val_ce"],
            "final_slow_ema_val_ce": fin["slow_ema_val_ce"],
            "best_val_ce": round(best_ce, 5),
            "final_top1_pct": round(fin["top1_acc"] * 100.0, 2),
            "controller_transitions": ctrl.transitions if arm_id == "C2_closed_loop_str" else [],
            "snapshots": snaps,
        }
        print(
            f"  [ControllerSprint {arm_id:20s}] steps={step:3d} | {tps:8,.1f} tok/s | "
            f"Best={best_ce:.4f} | Hot={fin['hot_val_ce']:.4f} | SlowEMA={fin['slow_ema_val_ce']:.4f}",
            flush=True,
        )
        results.append(rec)
        del ema, adapter
    return results


def main() -> None:
    """Execute Wave 81 replay + live 3-arm closed-loop thermal controller verification."""
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    b_curve = _build_b_simple_curve()
    w81_replay = _replay_wave81_300m(args.w81_results_json)
    print("\n=== Part A: Wave 81 300M Trajectory Replay Through Closed-Loop STR Controller ===")
    for tr in w81_replay.get("transitions", []):
        print(
            f"  @ {tr['tokens_M']:6.1f}M tok: B {tr['prev_batch_tokens']:,} -> {tr['new_batch_tokens']:,} | "
            f"lr={tr['new_lr_multiplier']:.3f}x | SlowEMA={tr['slow_ema_val_ce']:.4f} | "
            f"Gap={tr['thermal_gap_nats']:.4f} | {tr['reason']}"
        )

    print("\n=== Part B: Live 3-Arm Controlled CUDA FineWeb Sprint ===")
    sprint_arms = _run_live_three_arm_sprint(
        sprint_tokens=args.sprint_tokens,
        eval_every_tokens=args.eval_every_tokens,
        device=device,
    )

    payload = {
        "status": "ok",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "b_simple_scaling_curve": b_curve,
        "wave81_300m_replay": w81_replay,
        "live_cuda_sprint_arms": sprint_arms,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Saved] {args.json_out}")


if __name__ == "__main__":
    main()
