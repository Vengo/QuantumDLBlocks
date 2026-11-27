"""Wave 81 Multi-Shard (`300M–900M`) Accelerated Wide `T=1024` WSD Speedrun Engine (`EXPERIMENT_PLAN_101.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 81` (`EXPERIMENT_PLAN_101.md`), obeying Rules 1–9 of `docs/SCRIPT_BEST_PRACTICES.md`
while reusing `evaluate_wave80_chunked_official_shard0_validation` and `StandardizedExperimentLogger`
without copy-paste (Rule 4):

- Streams `300M..900M` unique `FineWeb` tokens across `fineweb_train_000001..000009.bin` via
  `BOSAlignedMultiShardStreamer` (`strided_legacy`, `bos_aligned_100pct`, or `hybrid_50pct_bos`).
- Supports both constant-batch (`16,384` or `32,768` tok/step) and `modded-nanogpt`-style dynamic
  batch ramps (`16K -> 32K -> 65K` tok/step) with tuned `lr_scale` and `WSD` linear quench.
- Evaluates on Official `10,485,760` sequential `FineWeb` Shard-0 validation tokens at both `T=1024`
  and `T=512`, saves final CPU checkpoints to `.cache/checkpoints/wave81/`, and records Stratified
  Nat-Gap X-Ray + Copy/Schur routing telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
import time
from typing import Any

import torch
from torch import Tensor

from .architecture_mechanistic_probes import (
    DualHorizonShadowEMATracker,
    evaluate_quick_ce_and_top1,
    fit_early_powerlaw_asymptote,
)
from .architecture_xray_diagnostics import (
    REPO_ROOT,
    TeacherReferenceProfile,
    compute_stratified_nat_gap_xray,
)
from .experiment_logger import ExperimentIntentSpec, StandardizedExperimentLogger
from .wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from .wave79_flex_and_mtp_diagnostics import audit_wave79_copy_and_schur_diagnostics
from .wave80_scaling_runner import evaluate_wave80_chunked_official_shard0_validation
from .wave80_wide_longctx_schur_baton import (
    W80_BASE_SEQ_LEN,
    W80_LONG_SEQ_LEN,
    Wave80ScaleVariantKind,
    get_wave80_scale_spec,
)
from .wave81_fp8_and_bos_packed_baton import (
    BOSAlignedMultiShardStreamer,
    LinearPrecisionMode,
    PackingStrategyMode,
    Wave81AcceleratedConfig,
    build_wave81_accelerated_adapter,
    discover_available_fineweb_shards,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_101.md Section 3)
# ==============================================================================
W81_DEFAULT_SPEEDRUN_TOKENS: int = 300_000_000
DEFAULT_W81_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "wave81"


@dataclass(frozen=True)
class Wave81SpeedrunSpec:
    """Frozen specification for the `300M–900M` wide `WSD` speedrun (`<= 8` fields, Rule 2)."""

    variant: Wave80ScaleVariantKind = Wave80ScaleVariantKind.S2_D384_6L_T1024
    target_tokens: int = W81_DEFAULT_SPEEDRUN_TOKENS
    precision_mode: LinearPrecisionMode = "fp8_head_and_mlp"
    packing_mode: PackingStrategyMode = "hybrid_50pct_bos"
    rms_matched_schur: bool = True
    lr_scale: float = 1.35
    batch_ramp_stages: tuple[tuple[float, int, float], ...] | None = None
    eval_interval_tokens: int = 10_000_000


def _resolve_active_batch_and_lr(
    spec: Wave81SpeedrunSpec,
    default_batch_tokens: int,
    tau_progress: float,
) -> tuple[int, float]:
    """Return `(active_batch_tokens, dynamic_batch_lr_mult)` at `tau_progress` (`<= 8` args)."""
    if spec.batch_ramp_stages is None:
        return int(default_batch_tokens), 1.0
    cur_b = int(default_batch_tokens)
    cur_mult = 1.0
    for tau_min, b_tok, stage_lr in spec.batch_ramp_stages:
        if tau_progress >= tau_min:
            cur_b = int(b_tok)
            cur_mult = float(stage_lr) / max(1.0e-6, spec.lr_scale)
    return cur_b, cur_mult


def _estimate_total_steps_for_schedule(
    spec: Wave81SpeedrunSpec,
    default_batch_tokens: int,
    seq_len: int,
) -> int:
    """Compute exact step count for either constant or piecewise-ramped batch schedules (`<= 8` args)."""
    if spec.batch_ramp_stages is None:
        step_tok = max(seq_len, (default_batch_tokens // seq_len) * seq_len)
        return max(1, (int(spec.target_tokens) + step_tok - 1) // step_tok)
    consumed = 0
    steps = 0
    target = int(spec.target_tokens)
    while consumed < target:
        tau = float(consumed) / float(max(1, target))
        b_tok, _ = _resolve_active_batch_and_lr(spec, default_batch_tokens, tau)
        step_tok = max(seq_len, (b_tok // seq_len) * seq_len)
        consumed += step_tok
        steps += 1
    return max(1, steps)


def run_wave81_accelerated_wsd_speedrun(
    spec: Wave81SpeedrunSpec,
    val_packs: dict[int, tuple[Tensor, Tensor]],
    decile_map: Tensor,
    ref_profiles: dict[int, TeacherReferenceProfile],
    device: torch.device,
    seed: int = 1337,
    shard0_val_tokens: int = OFFICIAL_SHARD0_VAL_TOKENS,
) -> dict[str, Any]:
    """Execute a `300M–900M` multi-shard wide `WSD` speedrun & Official Shard-0 eval (`<= 8` args)."""
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    base_spec = get_wave80_scale_spec(spec.variant)
    seq_len = base_spec.seq_len
    default_b_tok = base_spec.effective_batch_size * seq_len
    total_steps = _estimate_total_steps_for_schedule(spec, default_b_tok, seq_len)

    w81_cfg = Wave81AcceleratedConfig(
        base_variant=spec.variant,
        precision_mode=spec.precision_mode,
        rms_matched_schur=spec.rms_matched_schur,
        compile_backbone=True,
    )
    warmup = max(40, min(250, int(0.03 * total_steps)))
    adapter = build_wave81_accelerated_adapter(
        w81_cfg,
        device=device,
        seed=seed,
        use_wsd_schedule=True,
        lr_scale=spec.lr_scale,
        micro_batch_override=base_spec.micro_batch_size,
        warmup_steps_override=warmup,
    )
    p_info = adapter.parameter_breakdown()
    eval_mb = 4 if seq_len >= W80_LONG_SEQ_LEN else 8

    num_shards_needed = min(9, max(3, (int(spec.target_tokens) + 99_999_999) // 100_000_000))
    shard_paths = discover_available_fineweb_shards(max_shards=num_shards_needed)
    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=shard_paths,
        packing_mode=spec.packing_mode,
        max_streams=128,
    )

    tok_m_tag = int(round(spec.target_tokens / 1.0e6))
    ramp_tag = "ramped" if spec.batch_ramp_stages is not None else "constb"
    run_key = (
        f"w81_{spec.variant.value}_{spec.precision_mode}_{spec.packing_mode}_"
        f"{ramp_tag}_{tok_m_tag}m_wsd"
    )
    intent = ExperimentIntentSpec(
        run_key=run_key,
        wave_id="W81",
        plan_id="EXPERIMENT_PLAN_101",
        task_domain="fineweb_speedrun",
        hypothesis_intent=(
            f"Wave 81 {tok_m_tag}M-token wide T={seq_len} WSD speedrun ({spec.precision_mode}, "
            f"{spec.packing_mode}, rms_schur={spec.rms_matched_schur}, lr_scale={spec.lr_scale:.2f}x) "
            f"targeting < 3.92 Official 10.49M Shard-0 Val CE."
        ),
        architecture_summary=(
            f"{adapter.label} ({p_info['total_params']/1e6:.2f}M total, "
            f"{p_info['trunk_params']/1e6:.2f}M trunk, mb={base_spec.micro_batch_size})"
        ),
        hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
        arch_family="wave81_accelerated_wide_schur_baton",
        batch_size=base_spec.effective_batch_size,
        seq_len=seq_len,
        total_steps=total_steps,
        target_tokens_M=round(spec.target_tokens / 1.0e6, 3),
        params_M=round(float(p_info["total_params"]) / 1.0e6, 4),
        embed_dim=adapter.embed_dim,
        num_layers=adapter.num_layers,
        schedule="wsd_linear_quench_wave81",
    )
    logger = StandardizedExperimentLogger(intent)
    ema_tracker = DualHorizonShadowEMATracker(adapter.model, shadow_device=device)

    x_xray, y_xray = val_packs[seq_len]
    step0_ce, step0_top1 = evaluate_quick_ce_and_top1(adapter, x_xray, y_xray, micro_batch=eval_mb)
    checkpoints: list[dict[str, float]] = [
        {
            "step": 0.0,
            "tokens_M": 0.0,
            "hot_val_ce": round(step0_ce, 5),
            "fast_ema_val_ce": round(step0_ce, 5),
            "slow_ema_val_ce": round(step0_ce, 5),
            "thermal_gap_slow": 0.0,
            "hot_top1_acc": round(step0_top1, 5),
        }
    ]
    logger.log_eval(
        step=0,
        metrics={
            "tokens_M": 0.0,
            "compute_tflops": 0.0,
            "tau_progress": 0.0,
            "val_ce": step0_ce,
            "top1_acc": step0_top1 * 100.0,
        },
    )

    if is_cuda:
        torch.cuda.synchronize()
    t_wall0 = time.perf_counter()
    steady_sec = 0.0
    steady_toks = 0
    consumed_tokens = 0
    step = 0
    next_eval_tok = min(2_000_000, max(262_144, spec.eval_interval_tokens // 5))

    while consumed_tokens < int(spec.target_tokens):
        tau = float(consumed_tokens) / float(max(1, int(spec.target_tokens)))
        cur_b_tok, dyn_lr_mult = _resolve_active_batch_and_lr(spec, default_b_tok, tau)
        bsz = max(1, cur_b_tok // seq_len)
        step_tok = bsz * seq_len
        adapter.dynamic_batch_lr_scale = dyn_lr_mult

        step += 1
        eff_total_steps = max(step, total_steps)
        tau_after = min(1.0, float(consumed_tokens + step_tok) / float(max(1, spec.target_tokens)))
        sched_step = (
            step
            if (spec.batch_ramp_stages is None or step <= 250)
            else max(251, int(round(tau_after * eff_total_steps)))
        )
        xb, yb, cur_shard = streamer.sample_sequential_batch(step - 1, bsz, seq_len, device)

        if is_cuda:
            torch.cuda.synchronize()
        ts0 = time.perf_counter()
        tr_loss = adapter.train_step(xb, yb, step=sched_step, total_steps=eff_total_steps)
        if is_cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        if step > 2:
            steady_sec += dt
            steady_toks += step_tok

        consumed_tokens += step_tok
        ema_tracker.update(adapter.model)

        if step % 50 == 0:
            cur_tps = (
                float(steady_toks) / steady_sec
                if steady_sec > 0.0
                else float(step_tok) / max(1.0e-6, dt)
            )
            lr_m = (
                adapter._compute_lr_multiplier(sched_step, eff_total_steps)
                * spec.lr_scale
                * dyn_lr_mult
            )
            logger.log_step(step=step, train_ce=tr_loss, tok_per_s=cur_tps, lr_mult=lr_m)

        is_done = consumed_tokens >= int(spec.target_tokens)
        if consumed_tokens >= next_eval_tok or is_done:
            if next_eval_tok < spec.eval_interval_tokens:
                next_eval_tok = spec.eval_interval_tokens
            else:
                next_eval_tok = (
                    (consumed_tokens // max(1, spec.eval_interval_tokens)) + 1
                ) * spec.eval_interval_tokens

            tok_m = consumed_tokens / 1.0e6
            cur_tps = (
                float(steady_toks) / steady_sec
                if steady_sec > 0.0
                else float(consumed_tokens) / max(1.0e-6, time.perf_counter() - t_wall0)
            )
            ema_stats = ema_tracker.evaluate_hot_fast_slow(
                adapter, x_xray, y_xray, micro_batch=eval_mb
            )
            ema_stats["step"] = float(step)
            ema_stats["tokens_M"] = round(tok_m, 4)
            ema_stats["batch_tokens"] = float(step_tok)
            ema_stats["shard_idx"] = float(cur_shard + 1)
            ema_stats["train_loss"] = round(tr_loss, 5)
            checkpoints.append(ema_stats)

            tflops = (6.0 * float(p_info["total_params"]) * float(consumed_tokens)) / 1.0e12
            logger.log_eval(
                step=step,
                metrics={
                    "tokens_M": tok_m,
                    "compute_tflops": tflops,
                    "tau_progress": min(1.0, float(consumed_tokens) / float(spec.target_tokens)),
                    "val_ce": min(ema_stats["hot_val_ce"], ema_stats["slow_ema_val_ce"]),
                    "top1_acc": ema_stats["hot_top1_acc"] * 100.0,
                    "tok_per_s": cur_tps,
                    "hot_val_ce": ema_stats["hot_val_ce"],
                    "fast_ema_val_ce": ema_stats["fast_ema_val_ce"],
                    "slow_ema_val_ce": ema_stats["slow_ema_val_ce"],
                    "thermal_gap_slow": ema_stats["thermal_gap_slow"],
                },
            )
            elapsed_m = (time.perf_counter() - t_wall0) / 60.0
            print(
                f"  [{run_key} step {step:5d}/{total_steps}] {tok_m:6.2f}M tok (S{cur_shard+1}) | "
                f"B={step_tok//1024}K | {cur_tps:8,.1f} tok/s | Hot={ema_stats['hot_val_ce']:.4f} | "
                f"SlowEMA={ema_stats['slow_ema_val_ce']:.4f} | Gap={ema_stats['thermal_gap_slow']:+.4f} "
                f"({elapsed_m:.1f}m)",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t_wall0
    tok_per_s = (
        float(steady_toks) / steady_sec
        if steady_sec > 0.0
        else float(consumed_tokens) / max(1.0e-6, train_wall_s)
    )
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if is_cuda else 0.0
    )

    final_ckpt = checkpoints[-1]
    if final_ckpt["slow_ema_val_ce"] < final_ckpt["hot_val_ce"]:
        with torch.no_grad():
            for name, p in adapter.model.named_parameters():
                if name in ema_tracker.slow_shadow:
                    p.copy_(ema_tracker.slow_shadow[name].to(device=p.device, dtype=p.dtype))

    del ema_tracker
    for opt in adapter.optimizers:
        opt.state.clear()
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()

    DEFAULT_W81_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = DEFAULT_W81_CKPT_DIR / f"{run_key}_final.pt"
    torch.save(
        {
            "run_key": run_key,
            "variant": spec.variant.value,
            "precision_mode": spec.precision_mode,
            "packing_mode": spec.packing_mode,
            "rms_matched_schur": spec.rms_matched_schur,
            "lr_scale": spec.lr_scale,
            "complex_dim": base_spec.complex_dim,
            "num_layers": base_spec.num_layers,
            "seq_len": seq_len,
            "total_steps": step,
            "total_tokens": consumed_tokens,
            "model_state_dict": {k: v.detach().cpu() for k, v in adapter.model.state_dict().items()},
        },
        ckpt_path,
    )

    shard0_path = REPO_ROOT / ".cache" / "fineweb_100M" / "fineweb_val_000000.bin"
    official_t1024 = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=shard0_val_tokens,
        batch_size=base_spec.micro_batch_size,
        seq_len=seq_len,
    )
    official_t512 = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=shard0_val_tokens,
        batch_size=base_spec.micro_batch_size * 2,
        seq_len=W80_BASE_SEQ_LEN,
    )

    xray = compute_stratified_nat_gap_xray(
        adapter,
        x_xray,
        y_xray,
        decile_map=decile_map,
        ref_profile=ref_profiles.get(seq_len),
        micro_batch=eval_mb,
    )
    copy_diag = audit_wave79_copy_and_schur_diagnostics(
        adapter, x_xray[:4], y_xray[:4], decile_map
    )
    routing_telem = adapter.accel_model.inspect_routing_telemetry_on_sample(x_xray[:4].to(device))
    asymptote = fit_early_powerlaw_asymptote(
        [c["tokens_M"] for c in checkpoints if c["tokens_M"] > 0.0],
        [c["slow_ema_val_ce"] for c in checkpoints if c["tokens_M"] > 0.0],
    )

    bos_start_pct = 100.0 * float(streamer.bos_snapped_rows) / float(max(1, streamer.total_sampled_rows))
    logger.log_eval(
        step=step,
        metrics={
            "tokens_M": consumed_tokens / 1.0e6,
            "compute_tflops": (6.0 * float(p_info["total_params"]) * float(consumed_tokens)) / 1.0e12,
            "tau_progress": 1.0,
            "val_ce": official_t1024["official_shard0_val_ce"],
            "val_ppl": official_t1024["official_shard0_val_ppl"],
            "top1_acc": official_t1024["official_shard0_top1_pct"],
            "tok_per_s": tok_per_s,
        },
    )

    summary = {
        "run_key": run_key,
        "variant": spec.variant.value,
        "precision_mode": spec.precision_mode,
        "packing_mode": spec.packing_mode,
        "pct_sampled_rows_starting_at_bos": round(bos_start_pct, 2),
        "rms_matched_schur": spec.rms_matched_schur,
        "lr_scale": spec.lr_scale,
        "total_params": p_info["total_params"],
        "trunk_params": p_info["trunk_params"],
        "steps_executed": step,
        "tokens_M": round(consumed_tokens / 1.0e6, 3),
        "tok_per_s": round(tok_per_s, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "train_wall_sec": round(train_wall_s, 2),
        "official_10m_shard0_t1024": official_t1024,
        "official_10m_shard0_t512": official_t512,
        "context_gain_t1024_minus_t512_nats": round(
            official_t1024["official_shard0_val_ce"] - official_t512["official_shard0_val_ce"], 5
        ),
        "checkpoint_path": str(ckpt_path),
        "asymptote_fit": asymptote,
        "routing_telemetry": routing_telem,
        "copy_and_schur_diagnostics": copy_diag,
        "xray_vs_550m": xray,
        "checkpoints": checkpoints,
    }
    logger.finalize(extra_summary=summary)
    return summary


def evaluate_saved_wave81_speedrun_checkpoint(
    checkpoint_path: Path,
    val_packs: dict[int, tuple[Tensor, Tensor]],
    decile_map: Tensor,
    ref_profiles: dict[int, TeacherReferenceProfile],
    device: torch.device,
    shard0_val_tokens: int = OFFICIAL_SHARD0_VAL_TOKENS,
) -> dict[str, Any]:
    """Run Official `10.49M` Shard-0 eval & X-Ray on a saved `Wave 81` `.pt` checkpoint (`<= 8` args)."""
    import json

    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    variant = Wave80ScaleVariantKind(raw["variant"])
    base_spec = get_wave80_scale_spec(variant)
    seq_len = int(raw.get("seq_len", base_spec.seq_len))
    w81_cfg = Wave81AcceleratedConfig(
        base_variant=variant,
        precision_mode=raw["precision_mode"],
        rms_matched_schur=bool(raw.get("rms_matched_schur", True)),
        compile_backbone=True,
    )
    adapter = build_wave81_accelerated_adapter(
        w81_cfg,
        device=device,
        use_wsd_schedule=True,
        lr_scale=float(raw.get("lr_scale", 1.0)),
        micro_batch_override=base_spec.micro_batch_size,
    )
    adapter.model.load_state_dict(raw["model_state_dict"], strict=True)
    p_info = adapter.parameter_breakdown()
    eval_mb = 4 if seq_len >= W80_LONG_SEQ_LEN else 8

    shard0_path = REPO_ROOT / ".cache" / "fineweb_100M" / "fineweb_val_000000.bin"
    official_t1024 = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=shard0_val_tokens,
        batch_size=base_spec.micro_batch_size,
        seq_len=seq_len,
    )
    official_t512 = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=shard0_val_tokens,
        batch_size=base_spec.micro_batch_size * 2,
        seq_len=W80_BASE_SEQ_LEN,
    )

    x_xray, y_xray = val_packs[seq_len]
    xray = compute_stratified_nat_gap_xray(
        adapter,
        x_xray,
        y_xray,
        decile_map=decile_map,
        ref_profile=ref_profiles.get(seq_len),
        micro_batch=eval_mb,
    )
    copy_diag = audit_wave79_copy_and_schur_diagnostics(
        adapter, x_xray[:4], y_xray[:4], decile_map
    )
    routing_telem = adapter.accel_model.inspect_routing_telemetry_on_sample(x_xray[:4].to(device))

    run_key = str(raw["run_key"])
    res_json_path = REPO_ROOT / ".cache" / "live_logs" / f"{run_key}_results.json"
    log_path = REPO_ROOT / ".cache" / "live_logs" / f"{run_key}.log"
    card_path = REPO_ROOT / ".cache" / "model_cards" / f"{run_key}.json"

    prev_evals: list[dict[str, Any]] = []
    wall_s = 0.0
    avg_tps = 0.0
    if res_json_path.exists():
        prev_blob = json.loads(res_json_path.read_text())
        prev_evals = list(prev_blob.get("evals", []))
        wall_s = float(prev_blob.get("wall_s", 0.0))
        avg_tps = float(prev_blob.get("avg_tok_per_s", 0.0))

    asymptote = fit_early_powerlaw_asymptote(
        [float(e["tokens_M"]) for e in prev_evals if float(e.get("tokens_M", 0.0)) > 0.0],
        [float(e["val_ce"]) for e in prev_evals if float(e.get("tokens_M", 0.0)) > 0.0],
    )
    summary = {
        "run_key": run_key,
        "variant": variant.value,
        "precision_mode": raw["precision_mode"],
        "packing_mode": raw.get("packing_mode", "bos_aligned_100pct"),
        "rms_matched_schur": bool(raw.get("rms_matched_schur", True)),
        "lr_scale": float(raw.get("lr_scale", 1.0)),
        "total_params": p_info["total_params"],
        "trunk_params": p_info["trunk_params"],
        "steps_executed": int(raw["total_steps"]),
        "tokens_M": round(float(raw["total_tokens"]) / 1.0e6, 3),
        "tok_per_s": round(avg_tps, 1),
        "train_wall_sec": round(wall_s, 2),
        "official_10m_shard0_t1024": official_t1024,
        "official_10m_shard0_t512": official_t512,
        "context_gain_t1024_minus_t512_nats": round(
            official_t1024["official_shard0_val_ce"] - official_t512["official_shard0_val_ce"], 5
        ),
        "checkpoint_path": str(checkpoint_path),
        "asymptote_fit": asymptote,
        "routing_telemetry": routing_telem,
        "copy_and_schur_diagnostics": copy_diag,
        "xray_vs_550m": xray,
    }

    off_ce = float(official_t1024["official_shard0_val_ce"])
    off_ppl = float(official_t1024["official_shard0_val_ppl"])
    off_top1 = float(official_t1024["official_shard0_top1_pct"])
    if res_json_path.exists():
        prev_blob = json.loads(res_json_path.read_text())
        prev_blob["completed"] = True
        prev_blob["run_state"] = "COMPLETED"
        prev_blob["final_val_ce"] = round(off_ce, 5)
        prev_blob["best_val_ce"] = round(min(float(prev_blob.get("best_val_ce", off_ce)), off_ce), 5)
        prev_blob["final_val_ppl"] = round(off_ppl, 2)
        prev_blob["final_top1_acc"] = round(off_top1, 2)
        prev_blob["extra_summary"] = summary
        res_json_path.write_text(json.dumps(prev_blob, indent=2) + "\n")
    if card_path.exists():
        c_blob = json.loads(card_path.read_text())
        c_blob["run_state"] = "COMPLETED"
        c_blob["completed"] = True
        if isinstance(c_blob.get("metrics"), dict):
            c_blob["metrics"]["final_val_ce"] = round(off_ce, 5)
            c_blob["metrics"]["best_val_ce"] = round(
                min(float(c_blob["metrics"].get("best_val_ce", off_ce)), off_ce), 5
            )
        card_path.write_text(json.dumps(c_blob, indent=2) + "\n")
    if log_path.exists():
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(
                f"[Epoch 1.00 | Step {raw['total_steps']} | {float(raw['total_tokens'])/1e6:.2f}M tok | "
                f"T={seq_len}] Val CE: {off_ce:.4f} | Val PPL: {off_ppl:.2f} | Top-1: {off_top1:.2f}%\n"
                f"COMPLETED {run_key} | Best Val CE: {off_ce:.4f} | Speed: {avg_tps:,.0f} tok/s\n"
            )
    return summary
