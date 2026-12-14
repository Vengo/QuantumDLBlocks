#!/usr/bin/env python3
"""Official `50M`-Token FineWeb Comparison for Option 2.6 Fast Readouts (`3c_a2s2_r1_tied` vs `2b_r1_homodyne`).

When to Use This Script:
- Run matched `50M`-token (`3,052` steps, `B=8, T=2048`, `2%` warmup + stable no-decay LR,
  `bos_aligned_100pct` streamer) Official `FineWeb` evaluations for Option 2.6 with any
  fast readout variant from `scripts/bench_option26_readouts.py`.
- Reuses `scripts/run_option26_stage3_fineweb.py`'s verified `_TrainingShardReadSpy` Step-0
  zero-data-peek legality, `Wave110CudaAsyncManifoldEma` (`16.78M` horizon / `2.10M` update),
  `Rep64K` (`5/10/20/30/40/50M`), Official `10.49M` Shard-0 (Step 0 + `50M`, raw & EMA),
  per-layer `EffRank` (`L0..L5`) + `S_tilde`/sparsity/`tau_h` telemetry, and `G6`-clean logger.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
)
from qdlblocks.benchmarks.qubit_ensemble_eval import DEFAULT_FINEWEB_VAL_PATH  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks.models.option26_highway_gpt import (  # noqa: E402
    OPTION26_DEFAULT_GRAD_CLIP,
    Option26HighwayGPT,
    Option26OptimizerConfig,
    build_option26_optimizer,
)
from qdlblocks.optim.wave110_cuda_riemannian_muon import Wave110CudaAsyncManifoldEma  # noqa: E402
from scripts.bench_option26_readouts import build_readout_variant  # noqa: E402
from scripts.run_option25_stage3_fineweb import (  # noqa: E402
    S3_GB_DIVISOR,
    S3_GIB_DIVISOR,
    S3_STEADY_WARMUP_SKIP_STEPS,
    compute_warmup_stable_lr_mult,
    discover_fineweb_train_shards,
)
from scripts.run_option26_stage3_fineweb import (  # noqa: E402
    O26_S3_CKPT_DIR_DEFAULT,
    O26_S3_EMA_HORIZON,
    O26_S3_EMA_UPDATE,
    O26_S3_TARGET_TOKENS,
    Stage3Opt26Config,
    _format_telem_line,
    _run_milestone_bundle,
    _run_step0_under_spy,
    _train_one_step,
    build_opt26_model_cfg,
    collect_opt26_diagnostics,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
FAST_RO_WAVE_ID: str = "Opt26_FastRO"
FAST_RO_PLAN_ID: str = "OPTION26_FAST_READOUT_50M"
FAST_RO_SLICE_TOKENS: int = 2048
FAST_RO_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "option26_fast_readout_50m"


def run_fast_readout_50m(
    variant: str,
    target_tokens: int = O26_S3_TARGET_TOKENS,
    slice_tokens: int = FAST_RO_SLICE_TOKENS,
    run_key: str = "",
    json_out: Path | None = None,
) -> dict[str, Any]:
    """Run one `50M`-token Official `FineWeb` evaluation for Option 2.6 + `variant` readout."""
    resolved_key = run_key.strip() or f"op26_fastro_{variant}_50m"
    cfg = Stage3Opt26Config(
        readout_type="chunked_flat_born",
        mode="pure_quantum",
        attn_ramp_power=3,
        rank=2,
        use_conv=True,
        use_grad_checkpoint=False,
        readout_slice_tokens=int(slice_tokens),
        target_tokens=int(target_tokens),
        run_key=resolved_key,
        ckpt_dir=FAST_RO_CKPT_DIR,
        run_flop_counter=False,
    )
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(int(cfg.seed))
    dev = torch.device(cfg.device)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(cfg.seed))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    m_cfg = build_opt26_model_cfg(cfg)
    model = Option26HighwayGPT(m_cfg)
    model.readout = build_readout_variant(variant, model.strategy, slice_tokens=int(slice_tokens))
    model = model.to(dev)

    opt_cfg = Option26OptimizerConfig(
        muon_lr=float(cfg.muon_lr),
        adam_body_lr=float(cfg.adam_body_lr),
        adam_tau_lr=float(cfg.adam_tau_lr),
        adam_embed_lr=float(cfg.adam_embed_lr),
        adam_readout_lr=float(cfg.adam_readout_lr),
        grad_clip_norm=OPTION26_DEFAULT_GRAD_CLIP,
    )
    opt = build_option26_optimizer(model, opt_cfg)
    ema = Wave110CudaAsyncManifoldEma(horizon_tokens=O26_S3_EMA_HORIZON, update_every_tokens=O26_S3_EMA_UPDATE)
    counts = model.count_params_breakdown()
    hw_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    intent = ExperimentIntentSpec(
        run_key=resolved_key,
        wave_id=FAST_RO_WAVE_ID,
        plan_id=FAST_RO_PLAN_ID,
        task_domain="fineweb_speedrun",
        hypothesis_intent=f"Evaluate Option 2.6 + {variant} readout over {target_tokens / 1e6:.1f}M FineWeb tokens vs Wave 114.",
        architecture_summary=f"Option2.6 6Lx512 r=2 pure_quantum p=3 + {variant}",
        hardware_budget=f"{hw_name} (250W local RTX 3090)",
        batch_size=cfg.eff_batch_seqs(),
        seq_len=cfg.seq_len,
        total_steps=cfg.total_steps(),
        target_tokens_M=round(float(cfg.target_tokens) / 1.0e6, 3),
        params_M=round(float(counts["total_params"]) / 1.0e6, 3),
        active_dense_params_M=round(float(counts["active_trunk_params"]) / 1.0e6, 3),
        embed_dim=m_cfg.d_model,
        num_layers=m_cfg.num_layers,
        arch_family="option26_fast_readout",
        schedule="warmup_2pct_stable_no_decay",
    )
    logger = StandardizedExperimentLogger(intent)
    val_path = DEFAULT_FINEWEB_VAL_PATH

    try:
        s0 = _run_step0_under_spy(model, cfg, val_path, dev, logger)
        eval_pack, audit_xy = s0["eval_pack"], s0["audit_xy"]
        telemetry_history: list[dict[str, Any]] = [s0["step0_diag"]]
        last_diag = s0["step0_diag"]

        train_shards = discover_fineweb_train_shards(max_shards=cfg.num_shards)
        streamer = BOSAlignedMultiShardStreamer(
            shard_paths=train_shards,
            packing_mode="bos_aligned_100pct",
            max_streams=max(64, cfg.eff_batch_seqs()),
        )
        total_steps, warmup_steps = cfg.total_steps(), cfg.warmup_steps()
        eff_batch_seqs, eff_batch_tokens = cfg.eff_batch_seqs(), cfg.eff_batch_tokens()
        telem_set = set(cfg.telemetry_steps)
        milestones_tok = [int(round(m * 1.0e6)) for m in cfg.eval_milestones_m]
        ms_idx = 0
        tokens_seen, step_idx, train_wall_s = 0, 0, 0.0
        steady_tokens, steady_wall_s, skipped_steps = 0, 0.0, 0
        milestone_bundles: list[dict[str, Any]] = []
        last_bundle: dict[str, Any] | None = None

        while tokens_seen < int(cfg.target_tokens):
            step_idx += 1
            lr_mult = compute_warmup_stable_lr_mult(step_idx, total_steps, warmup_steps)
            xb_cpu, yb_cpu, _ = streamer.sample_sequential_batch(
                step_idx=step_idx - 1,
                batch_size=eff_batch_seqs,
                seq_len=cfg.seq_len,
                device=torch.device("cpu"),
            )
            t0 = time.perf_counter()
            step_res = _train_one_step(model, opt, ema, (xb_cpu, yb_cpu), lr_mult, cfg)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt_step = max(1.0e-6, time.perf_counter() - t0)
            train_wall_s += dt_step
            tokens_seen += eff_batch_tokens
            if step_res["skipped"]:
                skipped_steps += 1
            if step_idx > S3_STEADY_WARMUP_SKIP_STEPS:
                steady_tokens += eff_batch_tokens
                steady_wall_s += dt_step

            tokens_m = float(tokens_seen) / 1.0e6
            steady_avg = (
                float(steady_tokens) / max(1.0e-6, steady_wall_s)
                if steady_wall_s > 0.0
                else float(tokens_seen) / max(1.0e-6, train_wall_s)
            )
            will_stop = tokens_seen >= int(cfg.target_tokens)
            if step_idx == 1 or (step_idx % cfg.log_every == 0) or will_stop:
                logger.log_step(
                    step_idx,
                    train_ce=round(step_res["train_ce"], 6),
                    tok_per_s=round(steady_avg, 1),
                    lr_mult=round(lr_mult, 5),
                    tokens_M=round(tokens_m, 4),
                )
                print(
                    f"[{resolved_key}] step={step_idx}/{total_steps} tok={tokens_m:.2f}M "
                    f"train_ce={step_res['train_ce']:.4f} tok/s={steady_avg:,.1f} wall={train_wall_s:.1f}s",
                    flush=True,
                )

            if step_idx in telem_set and step_idx > 0:
                diag_s = collect_opt26_diagnostics(model, audit_xy, step_idx=step_idx, tokens_seen=tokens_seen)
                telemetry_history.append(diag_s)
                last_diag = diag_s
                print(_format_telem_line(resolved_key, diag_s), flush=True)

            while ms_idx < len(milestones_tok) and tokens_seen >= milestones_tok[ms_idx]:
                m_val = cfg.eval_milestones_m[ms_idx]
                m_tag = f"tok{int(round(m_val))}M"
                is_target = tokens_seen >= int(cfg.target_tokens) or int(round(m_val)) == 50
                mb = _run_milestone_bundle(
                    model,
                    ema,
                    cfg,
                    {
                        "step": step_idx,
                        "tokens_seen": tokens_seen,
                        "train_wall_s": train_wall_s,
                        "steady_avg": steady_avg,
                        "val_path": val_path,
                        "eval_pack": eval_pack,
                        "audit_xy": audit_xy,
                        "logger": logger,
                        "tag": m_tag,
                        "run_official": is_target,
                    },
                )
                milestone_bundles.append(mb)
                last_bundle = mb
                last_diag = mb["diagnostics"]
                telemetry_history.append(last_diag)
                ms_idx += 1

        steady_tok_s = float(steady_tokens) / max(1.0e-6, steady_wall_s)
        peak_bytes = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
        assert last_bundle is not None
        raw_off = last_bundle["raw_official_10m"]
        ema_off = last_bundle["ema_official_10m"]
        summary: dict[str, Any] = {
            "run_key": resolved_key,
            "variant": variant,
            "gpu_name": hw_name,
            "num_steps": int(step_idx),
            "tokens_seen": int(tokens_seen),
            "train_wall_s": round(train_wall_s, 2),
            "steady_tok_per_s": round(steady_tok_s, 2),
            "peak_vram_gb": round(float(peak_bytes) / S3_GB_DIVISOR, 3),
            "peak_vram_gib": round(float(peak_bytes) / S3_GIB_DIVISOR, 3),
            "param_counts": counts,
            "skipped_steps": int(skipped_steps),
            "step0_rep64k_ce": s0["step0_rep"]["val_ce"],
            "step0_official_10m_ce": s0["step0_off"]["val_ce"] if s0["step0_off"] else None,
            "final_raw_rep64k": last_bundle["raw_rep64k"],
            "final_ema_rep64k": last_bundle["ema_rep64k"],
            "official_10m_raw_val_ce": raw_off["val_ce"] if raw_off is not None else None,
            "official_10m_ema_val_ce": ema_off["val_ce"] if ema_off is not None else None,
            "final_official_10m": raw_off,
            "official_10m_ema": ema_off,
            "milestones": milestone_bundles,
            "final_diagnostics": last_diag,
            "telemetry_history": telemetry_history,
            "zero_data_peek_verified": True,
        }
        logger.finalize(extra_summary=summary)
        if json_out is not None:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps(summary, indent=2) + "\n")
        return summary
    finally:
        ema.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Option 2.6 Fast Readout 50M Official FineWeb Runner")
    p.add_argument("--variant", type=str, required=True)
    p.add_argument("--target-tokens", type=int, default=O26_S3_TARGET_TOKENS)
    p.add_argument("--slice-tokens", type=int, default=FAST_RO_SLICE_TOKENS)
    p.add_argument("--run-key", type=str, default="")
    p.add_argument("--json-out", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_p = Path(args.json_out) if str(args.json_out).strip() else None
    summary = run_fast_readout_50m(
        variant=args.variant,
        target_tokens=int(args.target_tokens),
        slice_tokens=int(args.slice_tokens),
        run_key=args.run_key,
        json_out=out_p,
    )
    print(
        f"\n[DONE {summary['run_key']}] wall={summary['train_wall_s']}s tok/s={summary['steady_tok_per_s']} "
        f"Off10M raw={summary['official_10m_raw_val_ce']} ema={summary['official_10m_ema_val_ce']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
