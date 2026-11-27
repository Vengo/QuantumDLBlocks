"""Wave 83B Micro-Ablation Screen (`A0..A4`) & Closed-Loop `900M` Speedrun Engine (`EXPERIMENT_PLAN_104.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 83B` (`EXPERIMENT_PLAN_104.md`), obeying Rules 1–9 of `docs/SCRIPT_BEST_PRACTICES.md`
while leaving `Waves 79–82` 100% frozen (Rule 6):

1. **5-Arm Controlled `8L, d=512, T=1024` Micro-Ablation Screen (`run_wave83b_micro_ablation_screen`)**:
   - Evaluates the progressive causal ladder from exact `Wave 82` (`A0_W82_BASELINE`) through
     `A1_LEAKY_BOSON_ONLY` (`monotone_leaky_boson`), `A2_LEAKY_PLUS_GATED_SKIP` (`+ rms_matched_head_gated`),
     `A3_FULL_VE2_BATON` (`+ 2` mirror `value_embeds` banks on `(L0<->L7), (L1<->L6)`), and
     `A4_FULL_VE3_BATON` (`+ 3` mirror `value_embeds` banks covering `6/8` layers `(L0..L2 <-> L5..L7)`).
   - Measures steady-state `tok/s`, `peak_vram_mb`, positive-cone dead Boson neurons across `L0..L7`,
     `max_abs_lambda_x0`, and exact `50,257`-vocab Stratified `Overall / Copy / Recall / Head / Body / Tail`
     `FineWeb` Shard-0 Val CE, deterministically selecting the Pareto-winning `Wave83BArchSpec`.
2. **Closed-Loop `900M` 9-Shard Speedrun + Zero-Cost Trajectory Soup (`run_wave83b_closed_loop_900m_speedrun`)**:
   - Integrates `DynamicThermalGapBatchController`, `TokenInvariantForeachEMATracker`, `1%` WSD linear
     quench floor, certified `100M / 300M / 600M / 900M` Official `10,485,760`-token `FineWeb` Shard-0
     checkpoints, and an automatic pre-quench `SlowEMA <-> 900M_Final` trajectory soup screen (`0` extra
     training tokens) with full `10,485,760`-token Official Shard-0 certification.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import gc
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch import Tensor

from .architecture_mechanistic_probes import fit_early_powerlaw_asymptote
from .architecture_xray_diagnostics import (
    REPO_ROOT,
    TeacherReferenceProfile,
    compute_stratified_nat_gap_xray,
)
from .active_compute_and_eval_normalizer import (
    compute_active_dense_tflops,
    count_active_dense_and_sparse_params,
)
from .experiment_logger import ExperimentIntentSpec, StandardizedExperimentLogger
from .wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from .wave78_unified_mup_carbon_baton import WSD_COOLDOWN_FRACTION
from .wave79_flex_and_mtp_diagnostics import audit_wave79_copy_and_schur_diagnostics
from .wave80_scaling_runner import evaluate_wave80_chunked_official_shard0_validation
from .wave80_wide_longctx_schur_baton import W80_BASE_SEQ_LEN, W80_LONG_SEQ_LEN
from .wave81_fp8_and_bos_packed_baton import (
    BOSAlignedMultiShardStreamer,
    LinearPrecisionMode,
    PackingStrategyMode,
    discover_available_fineweb_shards,
)
from .wave82_deep_wide_900m_baton import (
    W82_DEFAULT_900M_TOKENS,
    W82_MILESTONE_EVAL_TOKENS,
    Wave82ScaleSpec,
    Wave82ScaleVariantKind,
    get_wave82_scale_spec,
)
from .wave82_thermal_batch_controller_and_dist_muon import (
    DynamicThermalGapBatchController,
    ThermalBatchControllerConfig,
    W82_MAX_LOCAL_BATCH_TOKENS,
)
from .wave83_checkpoint_soup_and_quench_diagnostics import (
    SoupGeometryMode,
    evaluate_checkpoint_soup_grid,
    interpolate_state_dicts_riemannian_or_linear,
)
from .wave83_mlp_spectrum_and_fact_recall_probe import evaluate_stratified_token_ce_eager
from .wave83b_value_embed_and_gated_unet_baton import (
    BosonActivationKind,
    UNetSkipRoutingKind,
    W83B_WSD_MIN_LR_FLOOR,
    Wave83BArchSpec,
    Wave83BZeroAllocEMATracker,
    build_wave83b_baton_adapter,
    eval_wave83b_chunked_ce_and_top1,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_104.md Section 3)
# ==============================================================================
W83B_DEFAULT_ABLATION_TOKENS: int = 4_194_304
W83B_ABLATION_BATCH_TOKENS: int = 16_384
W83B_ABLATION_WARMUP_STEPS: int = 20
W83B_LEGACY_W82_WSD_FLOOR: float = 0.05
W83B_PARETO_TIE_MARGIN_NATS: float = 0.0015
W83B_SOUP_MIN_GAIN_NATS: float = 0.0005
W83B_TRAJECTORY_SOUP_ALPHAS: tuple[float, ...] = (0.0, 0.88, 0.92, 0.96, 1.00)
DEFAULT_W83B_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "wave83b"


# ==============================================================================
# Pillar 1: 5-Arm `Wave 83B` Micro-Ablation Strategy & Screen Runner
# ==============================================================================
class Wave83BAblationArmKind(str, Enum):
    """Progressive 5-arm causal ablation matrix for `Wave 83B` (Rule 3)."""

    A0_W82_BASELINE = "a0_w82_baseline"
    A1_LEAKY_BOSON_ONLY = "a1_leaky_boson_only"
    A2_LEAKY_PLUS_GATED_SKIP = "a2_leaky_plus_gated_skip"
    A3_FULL_VE2_BATON = "a3_full_ve2_baton"
    A4_FULL_VE3_BATON = "a4_full_ve3_baton"


@dataclass(frozen=True)
class Wave83BMicroAblationConfig:
    """Frozen configuration for `run_wave83b_micro_ablation_screen` (`<= 8` fields, Rule 2)."""

    arms: tuple[Wave83BAblationArmKind, ...] = tuple(Wave83BAblationArmKind)
    scale_variant: Wave82ScaleVariantKind = Wave82ScaleVariantKind.S4_D512_8L_T1024
    ablation_tokens: int = W83B_DEFAULT_ABLATION_TOKENS
    batch_tokens: int = W83B_ABLATION_BATCH_TOKENS
    warmup_steps: int = W83B_ABLATION_WARMUP_STEPS
    precision_mode: LinearPrecisionMode = "bf16_padded"
    compile_cuda: bool = True
    seed: int = 1337


def get_wave83b_ablation_arm_spec(
    arm: Wave83BAblationArmKind,
    scale_variant: Wave82ScaleVariantKind = Wave82ScaleVariantKind.S4_D512_8L_T1024,
    precision_mode: LinearPrecisionMode = "bf16_padded",
    compile_enabled: bool = True,
) -> Wave83BArchSpec:
    """Resolve `Wave83BArchSpec` for `arm` (`<= 8` args)."""
    table: dict[Wave83BAblationArmKind, Wave83BArchSpec] = {
        Wave83BAblationArmKind.A0_W82_BASELINE: Wave83BArchSpec(
            scale_variant=scale_variant,
            boson_activation=BosonActivationKind.RELU_SQUARED,
            unet_skip_mode=UNetSkipRoutingKind.SCALAR_LEGACY,
            num_ve_banks=0,
            precision_mode=precision_mode,
            compile_backbone=compile_enabled,
            compile_epilogue=compile_enabled,
            wsd_min_lr_floor=W83B_LEGACY_W82_WSD_FLOOR,
        ),
        Wave83BAblationArmKind.A1_LEAKY_BOSON_ONLY: Wave83BArchSpec(
            scale_variant=scale_variant,
            boson_activation=BosonActivationKind.MONOTONE_LEAKY_BOSON,
            unet_skip_mode=UNetSkipRoutingKind.SCALAR_LEGACY,
            num_ve_banks=0,
            precision_mode=precision_mode,
            compile_backbone=compile_enabled,
            compile_epilogue=compile_enabled,
            wsd_min_lr_floor=W83B_WSD_MIN_LR_FLOOR,
        ),
        Wave83BAblationArmKind.A2_LEAKY_PLUS_GATED_SKIP: Wave83BArchSpec(
            scale_variant=scale_variant,
            boson_activation=BosonActivationKind.MONOTONE_LEAKY_BOSON,
            unet_skip_mode=UNetSkipRoutingKind.RMS_MATCHED_HEAD_GATED,
            num_ve_banks=0,
            precision_mode=precision_mode,
            compile_backbone=compile_enabled,
            compile_epilogue=compile_enabled,
            wsd_min_lr_floor=W83B_WSD_MIN_LR_FLOOR,
        ),
        Wave83BAblationArmKind.A3_FULL_VE2_BATON: Wave83BArchSpec(
            scale_variant=scale_variant,
            boson_activation=BosonActivationKind.MONOTONE_LEAKY_BOSON,
            unet_skip_mode=UNetSkipRoutingKind.RMS_MATCHED_HEAD_GATED,
            num_ve_banks=2,
            precision_mode=precision_mode,
            compile_backbone=compile_enabled,
            compile_epilogue=compile_enabled,
            wsd_min_lr_floor=W83B_WSD_MIN_LR_FLOOR,
        ),
        Wave83BAblationArmKind.A4_FULL_VE3_BATON: Wave83BArchSpec(
            scale_variant=scale_variant,
            boson_activation=BosonActivationKind.MONOTONE_LEAKY_BOSON,
            unet_skip_mode=UNetSkipRoutingKind.RMS_MATCHED_HEAD_GATED,
            num_ve_banks=3,
            precision_mode=precision_mode,
            compile_backbone=compile_enabled,
            compile_epilogue=compile_enabled,
            wsd_min_lr_floor=W83B_WSD_MIN_LR_FLOOR,
        ),
    }
    return table[arm]


def _try_load_cached_ablation_arm(run_key: str, total_tok: int, eval_tokens: int) -> dict[str, Any] | None:
    """Reload a completed FineWeb micro-ablation arm JSON if already certified (`<= 8` args)."""
    if eval_tokens < 16_384:
        return None
    cache_p = REPO_ROOT / ".cache" / "live_logs" / f"{run_key}_results.json"
    if not cache_p.exists():
        return None
    raw = json.loads(cache_p.read_text(encoding="utf-8"))
    if not raw.get("completed") or int(raw.get("tokens_consumed", -1)) != int(total_tok):
        return None
    if "stratified_shard0_ce" not in raw or "boson_ve_skip_telemetry" not in raw:
        return None
    keep = (
        "arm", "run_key", "arch_spec", "total_params", "trunk_params", "vocab_params",
        "steps_executed", "tokens_consumed", "steady_tok_per_s", "wall_sec", "peak_vram_mb",
        "final_train_loss", "selected_eval_weights", "hot_val_ce", "slow_ema_val_ce",
        "val_ce", "top1_pct", "stratified_shard0_ce", "total_pos_cone_dead_neurons",
        "l5_pos_cone_dead_neurons", "max_single_layer_dead_pct", "max_abs_lambda_x0",
        "boson_ve_skip_telemetry",
    )
    return {k: raw[k] for k in keep}


def _run_single_ablation_arm(
    arm: Wave83BAblationArmKind,
    cfg: Wave83BMicroAblationConfig,
    shard_paths: list[Path],
    x_eval: Tensor,
    y_eval: Tensor,
    decile_map: Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Train and evaluate one `Wave 83B` micro-ablation arm cleanly (`<= 8` args)."""
    scale_spec = get_wave82_scale_spec(cfg.scale_variant)
    seq_len = int(x_eval.size(1))
    bsz = max(1, int(cfg.batch_tokens) // seq_len)
    step_tok = bsz * seq_len
    total_steps = max(1, int(cfg.ablation_tokens) // step_tok)
    total_tok = total_steps * step_tok
    run_key = f"w83b_ablation_{arm.value}_{scale_spec.variant.value}_{int(total_tok // 1024)}k"

    cached = _try_load_cached_ablation_arm(run_key, total_tok, int(y_eval.numel()))
    if cached is not None:
        print(f"  [Cached Resume] Loaded completed {run_key}", flush=True)
        return cached

    is_cuda = device.type == "cuda"
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    eval_mb = min(4, int(x_eval.size(0)))

    arch_spec = get_wave83b_ablation_arm_spec(
        arm=arm,
        scale_variant=cfg.scale_variant,
        precision_mode=cfg.precision_mode,
        compile_enabled=bool(cfg.compile_cuda and is_cuda),
    )
    adapter = build_wave83b_baton_adapter(
        arch_spec=arch_spec,
        device=device,
        lr_scale=1.0,
        warmup_steps=cfg.warmup_steps,
        seed=cfg.seed,
    )
    p_info = adapter.parameter_breakdown()
    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=shard_paths,
        packing_mode="bos_aligned_100pct",
        max_streams=128,
    )
    ema_tracker = Wave83BZeroAllocEMATracker(adapter.model, shadow_dtype=torch.float32)

    tok_m_tag = round(total_tok / 1.0e6, 2)
    logger = StandardizedExperimentLogger(
        ExperimentIntentSpec(
            run_key=run_key,
            wave_id="W83B",
            plan_id="EXPERIMENT_PLAN_104",
            task_domain="micro_verification",
            hypothesis_intent=(
                f"Wave 83B micro-ablation arm {arm.value} ({tok_m_tag}M FineWeb tokens) testing "
                f"boson={arch_spec.boson_activation.value}, skip={arch_spec.unet_skip_mode.value}, "
                f"ve_banks={arch_spec.num_ve_banks}."
            ),
            architecture_summary=(
                f"{adapter.label} ({p_info['total_params']/1e6:.2f}M total, "
                f"{p_info['trunk_params']/1e6:.2f}M trunk)"
            ),
            hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
            arch_family="wave83b_value_embed_gated_unet_baton",
            batch_size=bsz,
            seq_len=seq_len,
            total_steps=total_steps,
            target_tokens_M=tok_m_tag,
            params_M=round(float(p_info["total_params"]) / 1.0e6, 4),
            embed_dim=adapter.embed_dim,
            num_layers=adapter.num_layers,
            schedule="wsd_iso_quenched_micro_ablation",
        )
    )

    steady_sec = 0.0
    steady_toks = 0
    consumed = 0
    last_loss = 0.0
    t_arm0 = time.perf_counter()

    for step in range(1, total_steps + 1):
        xb, yb, _ = streamer.sample_sequential_batch(step - 1, bsz, seq_len, device)
        tau_after = min(1.0, float(step * step_tok) / float(max(1, total_tok)))
        in_quench = tau_after >= (1.0 - WSD_COOLDOWN_FRACTION)
        if is_cuda:
            torch.cuda.synchronize()
        ts0 = time.perf_counter()
        last_loss, eff_lr = adapter.train_step_at_tau(xb, yb, step=step, tau_progress=tau_after)
        if is_cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        if step > min(3, max(1, total_steps // 4)):
            steady_sec += dt
            steady_toks += step_tok
            if step == 4 and is_cuda:
                torch.cuda.reset_peak_memory_stats(device)

        consumed += step_tok
        ema_tracker.update(step_tokens=step_tok, in_quench=in_quench)
        if step % max(1, total_steps // 4) == 0 or step == total_steps:
            tps_now = float(steady_toks) / max(1.0e-6, steady_sec) if steady_sec > 0 else float(step_tok) / max(1e-6, dt)
            logger.log_step(step=step, train_ce=last_loss, tok_per_s=tps_now, lr_mult=eff_lr)

    wall_sec = time.perf_counter() - t_arm0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if is_cuda else 0.0
    )
    snap = ema_tracker.evaluate_hot_fast_slow(adapter, x_eval, y_eval, micro_batch=eval_mb)
    used_slow = snap["slow_ema_val_ce"] < snap["hot_val_ce"]
    if used_slow:
        ema_tracker.copy_shadow_into_model("slow")

    del ema_tracker
    for opt in adapter.optimizers:
        opt.state.clear()
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()

    val_ce, top1 = eval_wave83b_chunked_ce_and_top1(adapter, x_eval, y_eval, micro_batch=eval_mb)
    strata_ce = evaluate_stratified_token_ce_eager(
        adapter.w83b_model, x_eval, y_eval, decile_map, micro_batch=min(2, eval_mb)
    )
    boson_diag = adapter.w83b_model.inspect_wave83b_boson_ve_and_skip_telemetry(
        x_eval[: min(16, int(x_eval.size(0)))], micro_batch=eval_mb
    )
    steady_tps = (
        float(steady_toks) / max(1.0e-6, steady_sec)
        if steady_sec > 0
        else float(consumed) / max(1.0e-6, wall_sec)
    )

    hidden_dim = 3 * adapter.embed_dim
    max_layer_dead = max(int(r["pos_cone_dead_neurons"]) for r in boson_diag["per_layer"])
    l5_dead = (
        int(boson_diag["per_layer"][5]["pos_cone_dead_neurons"])
        if len(boson_diag["per_layer"]) > 5
        else max_layer_dead
    )
    rec: dict[str, Any] = {
        "arm": arm.value,
        "run_key": run_key,
        "arch_spec": {
            "scale_variant": arch_spec.scale_variant.value,
            "boson_activation": arch_spec.boson_activation.value,
            "unet_skip_mode": arch_spec.unet_skip_mode.value,
            "num_ve_banks": arch_spec.num_ve_banks,
            "wsd_min_lr_floor": arch_spec.wsd_min_lr_floor,
        },
        "total_params": int(p_info["total_params"]),
        "trunk_params": int(p_info["trunk_params"]),
        "vocab_params": int(p_info["vocab_params"]),
        "steps_executed": total_steps,
        "tokens_consumed": consumed,
        "steady_tok_per_s": round(steady_tps, 1),
        "wall_sec": round(wall_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "final_train_loss": round(last_loss, 5),
        "selected_eval_weights": "slow_ema" if used_slow else "hot",
        "hot_val_ce": snap["hot_val_ce"],
        "slow_ema_val_ce": snap["slow_ema_val_ce"],
        "val_ce": round(val_ce, 5),
        "top1_pct": round(top1 * 100.0, 3),
        "stratified_shard0_ce": strata_ce,
        "total_pos_cone_dead_neurons": int(boson_diag["total_pos_cone_dead_neurons"]),
        "l5_pos_cone_dead_neurons": l5_dead,
        "max_single_layer_dead_pct": round(100.0 * max_layer_dead / max(1, hidden_dim), 2),
        "max_abs_lambda_x0": boson_diag["max_abs_lambda_x0"],
        "boson_ve_skip_telemetry": boson_diag,
    }
    logger.log_eval(
        step=total_steps,
        metrics={
            "tokens_M": tok_m_tag,
            "compute_tflops": (6.0 * float(p_info["total_params"]) * float(consumed)) / 1.0e12,
            "tau_progress": 1.0,
            "val_ce": val_ce,
            "top1_acc": top1 * 100.0,
            "tok_per_s": steady_tps,
        },
    )
    logger.finalize(extra_summary=rec)
    del adapter
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()
    return rec


def run_wave83b_micro_ablation_screen(
    cfg: Wave83BMicroAblationConfig,
    x_eval: Tensor,
    y_eval: Tensor,
    decile_map: Tensor,
    device: torch.device,
    json_out: Path | None = None,
) -> dict[str, Any]:
    """Run all requested `Wave 83B` micro-ablation arms (`A0..A4`) & select Pareto winner (`<= 8` args)."""
    shard_paths = discover_available_fineweb_shards(max_shards=2)
    t0 = time.perf_counter()
    arm_records: list[dict[str, Any]] = []

    for arm in cfg.arms:
        print(f"\n>>> [Wave 83B Micro-Ablation] Running {arm.value} ...", flush=True)
        rec = _run_single_ablation_arm(
            arm=arm,
            cfg=cfg,
            shard_paths=shard_paths,
            x_eval=x_eval,
            y_eval=y_eval,
            decile_map=decile_map,
            device=device,
        )
        st = rec["stratified_shard0_ce"]
        print(
            f"  [{arm.value}] ValCE={rec['val_ce']:.5f} (Top1={rec['top1_pct']:.2f}%) | "
            f"Copy={st['in_doc_copy_ce']:.4f} | Recall={st['out_of_doc_recall_ce']:.4f} | "
            f"Tail={st['tail_d6_d9_ce']:.4f} | DeadTot={rec['total_pos_cone_dead_neurons']} "
            f"(L5={rec['l5_pos_cone_dead_neurons']}) | {rec['steady_tok_per_s']:,.0f} tok/s | "
            f"VRAM={rec['peak_vram_mb']:.0f}MB",
            flush=True,
        )
        arm_records.append(rec)

    base_rec = arm_records[0]
    base_st = base_rec["stratified_shard0_ce"]
    for rec in arm_records:
        st = rec["stratified_shard0_ce"]
        rec["delta_vs_first_arm_nats"] = {
            "val_ce": round(rec["val_ce"] - base_rec["val_ce"], 5),
            "in_doc_copy_ce": round(st["in_doc_copy_ce"] - base_st["in_doc_copy_ce"], 5),
            "out_of_doc_recall_ce": round(
                st["out_of_doc_recall_ce"] - base_st["out_of_doc_recall_ce"], 5
            ),
            "body_d2_d5_ce": round(st["body_d2_d5_ce"] - base_st["body_d2_d5_ce"], 5),
            "tail_d6_d9_ce": round(st["tail_d6_d9_ce"] - base_st["tail_d6_d9_ce"], 5),
        }

    healthy = [r for r in arm_records if r["max_single_layer_dead_pct"] < 50.0]
    pool = healthy if healthy else arm_records
    best_ce = min(r["val_ce"] for r in pool)
    near_best = [r for r in pool if (r["val_ce"] - best_ce) <= W83B_PARETO_TIE_MARGIN_NATS]
    winner = max(near_best, key=lambda r: float(r["steady_tok_per_s"]))

    report = {
        "status": "ok",
        "total_screen_wall_sec": round(time.perf_counter() - t0, 2),
        "ablation_tokens_per_arm": cfg.ablation_tokens,
        "eval_tokens": int(y_eval.numel()),
        "winning_arm": winner["arm"],
        "winning_arch_spec": winner["arch_spec"],
        "winning_val_ce": winner["val_ce"],
        "winning_delta_vs_a0_nats": winner["delta_vs_first_arm_nats"],
        "arms": arm_records,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ==============================================================================
# Pillar 2: `Wave 83B` Closed-Loop `900M` Speedrun + Built-In Trajectory Soup
# ==============================================================================
@dataclass(frozen=True)
class Wave83BSpeedrunConfig:
    """Frozen specification for the `Wave 83B` closed-loop `900M` speedrun (`<= 8` fields, Rule 2)."""

    arch_spec: Wave83BArchSpec = Wave83BArchSpec()
    target_tokens: int = W82_DEFAULT_900M_TOKENS
    packing_mode: PackingStrategyMode = "bos_aligned_100pct"
    max_batch_tokens: int = W82_MAX_LOCAL_BATCH_TOKENS
    str_threshold: float = 0.16
    eval_interval_tokens: int = 10_000_000
    milestone_tokens: tuple[int, ...] = W82_MILESTONE_EVAL_TOKENS
    enable_trajectory_soup: bool = True


def _save_wave83b_checkpoint_file(
    ckpt_path: Path,
    run_key: str,
    scale_spec: Wave82ScaleSpec,
    cfg: Wave83BSpeedrunConfig,
    state_dict_cpu: dict[str, Tensor],
    tokens_consumed: int,
    official_shard0: dict[str, Any] | None,
) -> None:
    """Persist a `Wave 83B` `.pt` checkpoint compatible with `load_quantum_baton_checkpoint_polymorphic`."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "run_key": run_key,
            "variant": scale_spec.variant.value,
            "precision_mode": cfg.arch_spec.precision_mode,
            "packing_mode": cfg.packing_mode,
            "rms_matched_schur": True,
            "w83b_arch_spec": {
                "scale_variant": cfg.arch_spec.scale_variant.value,
                "boson_activation": cfg.arch_spec.boson_activation.value,
                "unet_skip_mode": cfg.arch_spec.unet_skip_mode.value,
                "num_ve_banks": cfg.arch_spec.num_ve_banks,
                "wsd_min_lr_floor": cfg.arch_spec.wsd_min_lr_floor,
            },
            "complex_dim": scale_spec.complex_dim,
            "num_layers": scale_spec.num_layers,
            "seq_len": scale_spec.seq_len,
            "tokens_consumed": int(tokens_consumed),
            "official_10m_shard0_t1024": official_shard0,
            "model_state_dict": state_dict_cpu,
        },
        ckpt_path,
    )


def _certify_postrun_trajectory_soup(
    adapter: Any,
    anchor_paths: list[tuple[str, Path]],
    sd_final: dict[str, Tensor],
    x_xray: Tensor,
    y_xray: Tensor,
    shard0_path: Path,
    shard0_val_tokens: int,
    seq_len: int,
) -> tuple[dict[str, Any], dict[str, Tensor] | None]:
    """Screen pre-quench anchors vs `sd_final` and certify Official Shard-0 if soup wins (`<= 8` args)."""
    valid_anchors = [(lbl, p) for lbl, p in anchor_paths if p.exists()]
    if not valid_anchors:
        return {"status": "no_prequench_anchor_available"}, None

    eval_mb = 4 if seq_len >= W80_LONG_SEQ_LEN else 8
    best_gain = 0.0
    best_meta: dict[str, Any] | None = None
    best_sd: dict[str, Tensor] | None = None
    screens: list[dict[str, Any]] = []

    for anchor_label, anchor_ckpt in valid_anchors:
        raw_a = torch.load(anchor_ckpt, map_location="cpu", weights_only=False)
        sd_a: dict[str, Tensor] = raw_a["model_state_dict"]
        grid = evaluate_checkpoint_soup_grid(
            adapter=adapter,
            sd_a=sd_a,
            sd_b=sd_final,
            x_eval=x_xray,
            y_eval=y_xray,
            alphas=W83B_TRAJECTORY_SOUP_ALPHAS,
            modes=("linear", "riemannian_spectral"),
        )
        screens.append({"anchor": anchor_label, "checkpoint": anchor_ckpt.name, "grid": grid})
        cand = grid["best_soup_candidate"]
        ep_final_ce = grid["endpoint_b_val_ce"]
        gain_vs_final = float(cand["val_ce"]) - float(ep_final_ce)
        if float(cand["alpha_toward_b"]) < 1.0 and gain_vs_final < best_gain:
            best_gain = gain_vs_final
            mode_win: SoupGeometryMode = cand["mode"]
            blended_sd, _ = interpolate_state_dicts_riemannian_or_linear(
                sd_a,
                sd_final,
                alpha=float(cand["alpha_toward_b"]),
                mode=mode_win,
                compute_device=adapter.device,
            )
            best_sd = {k: v.detach().cpu().clone() for k, v in blended_sd.items()}
            best_meta = {
                "anchor": anchor_label,
                "mode": mode_win,
                "alpha_final": float(cand["alpha_toward_b"]),
                "xray_val_ce": cand["val_ce"],
                "xray_gain_vs_final_nats": round(gain_vs_final, 5),
            }

    if best_sd is None or best_meta is None or best_gain > -W83B_SOUP_MIN_GAIN_NATS:
        adapter.model.load_state_dict(sd_final, strict=True)
        return {"status": "single_final_is_optimal", "screens": screens}, None

    adapter.model.load_state_dict(best_sd, strict=True)
    soup_off_t1024 = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=shard0_val_tokens,
        batch_size=eval_mb,
        seq_len=seq_len,
    )
    soup_off_t512 = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=shard0_val_tokens,
        batch_size=8,
        seq_len=W80_BASE_SEQ_LEN,
    )
    return (
        {
            "status": "trajectory_soup_improved",
            "winning_soup": best_meta,
            "official_10m_shard0_t1024_soup": soup_off_t1024,
            "official_10m_shard0_t512_soup": soup_off_t512,
            "screens": screens,
        },
        best_sd,
    )


def run_wave83b_closed_loop_900m_speedrun(
    cfg: Wave83BSpeedrunConfig,
    val_packs: dict[int, tuple[Tensor, Tensor]],
    decile_map: Tensor,
    ref_profiles: dict[int, TeacherReferenceProfile],
    device: torch.device,
    summary_json_path: Path | None = None,
    seed: int = 1337,
    shard0_val_tokens: int = OFFICIAL_SHARD0_VAL_TOKENS,
) -> dict[str, Any]:
    """Execute the `Wave 83B` closed-loop `900M` speedrun + built-in trajectory soup (`<= 8` args)."""
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    scale_spec = get_wave82_scale_spec(cfg.arch_spec.scale_variant)
    seq_len = scale_spec.seq_len
    init_b_tok = scale_spec.initial_batch_seqs * seq_len
    runtime_arch = Wave83BArchSpec(
        scale_variant=cfg.arch_spec.scale_variant,
        boson_activation=cfg.arch_spec.boson_activation,
        unet_skip_mode=cfg.arch_spec.unet_skip_mode,
        num_ve_banks=cfg.arch_spec.num_ve_banks,
        precision_mode=cfg.arch_spec.precision_mode,
        compile_backbone=bool(cfg.arch_spec.compile_backbone and is_cuda),
        compile_epilogue=bool(cfg.arch_spec.compile_epilogue and is_cuda),
        wsd_min_lr_floor=cfg.arch_spec.wsd_min_lr_floor,
    )
    warmup_steps = 200 if cfg.target_tokens >= 50_000_000 else max(10, int(cfg.target_tokens) // max(1, init_b_tok * 8))
    adapter = build_wave83b_baton_adapter(
        arch_spec=runtime_arch,
        device=device,
        lr_scale=1.0,
        warmup_steps=warmup_steps,
        seed=seed,
    )
    p_info = adapter.parameter_breakdown()
    eval_mb = 4 if seq_len >= W80_LONG_SEQ_LEN else 8

    num_shards = min(9, max(3, (int(cfg.target_tokens) + 99_999_999) // 100_000_000))
    shard_paths = discover_available_fineweb_shards(max_shards=num_shards)
    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=shard_paths,
        packing_mode=cfg.packing_mode,
        max_streams=128,
    )
    ctrl = DynamicThermalGapBatchController(
        ThermalBatchControllerConfig(
            initial_batch_tokens=init_b_tok,
            max_batch_tokens=cfg.max_batch_tokens,
            str_threshold=cfg.str_threshold,
            min_dwell_fraction=0.05 if cfg.target_tokens >= 600_000_000 else 0.08,
            patience_evals=1,
        )
    )
    ema_tracker = Wave83BZeroAllocEMATracker(adapter.model, shadow_dtype=torch.float32)

    tok_m_tag = int(round(cfg.target_tokens / 1.0e6))
    run_key = (
        f"w83b_{scale_spec.variant.value}_ve{runtime_arch.num_ve_banks}"
        f"_leaky_gatedskip_{tok_m_tag}m_wsd"
    )
    active_bd = count_active_dense_and_sparse_params(adapter.model)
    est_steps = max(100, int(cfg.target_tokens) // max(seq_len, init_b_tok * 3))
    logger = StandardizedExperimentLogger(
        ExperimentIntentSpec(
            run_key=run_key,
            wave_id="W83B",
            plan_id="EXPERIMENT_PLAN_104",
            task_domain="fineweb_speedrun",
            hypothesis_intent=(
                f"Wave 83B {tok_m_tag}M-token {scale_spec.num_layers}L d={scale_spec.complex_dim} "
                f"T={seq_len} speedrun with monotone_leaky_boson, ve={runtime_arch.num_ve_banks}, "
                f"and RMS-matched head-gated U-Net skips targeting < 3.447 Official Shard-0 Val CE."
            ),
            architecture_summary=(
                f"{adapter.label} ({p_info['total_params']/1e6:.2f}M total, "
                f"{active_bd.active_dense_params_m:.2f}M active dense, "
                f"{p_info['trunk_params']/1e6:.2f}M trunk)"
            ),
            hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
            arch_family="wave83b_value_embed_gated_unet_baton",
            batch_size=scale_spec.initial_batch_seqs,
            seq_len=seq_len,
            total_steps=est_steps,
            target_tokens_M=round(cfg.target_tokens / 1.0e6, 3),
            params_M=round(float(p_info["total_params"]) / 1.0e6, 4),
            active_dense_params_M=active_bd.active_dense_params_m,
            embed_dim=adapter.embed_dim,
            num_layers=adapter.num_layers,
            schedule="wsd_closed_loop_1pct_floor_plus_soup",
        )
    )

    x_xray, y_xray = val_packs[seq_len]
    step0_ce, step0_top1 = eval_wave83b_chunked_ce_and_top1(
        adapter, x_xray, y_xray, micro_batch=eval_mb
    )
    ctrl.observe_checkpoint(0, cfg.target_tokens, step0_ce, step0_ce)
    checkpoints: list[dict[str, Any]] = [
        {
            "step": 0.0,
            "tokens_M": 0.0,
            "hot_val_ce": round(step0_ce, 5),
            "fast_ema_val_ce": round(step0_ce, 5),
            "slow_ema_val_ce": round(step0_ce, 5),
            "thermal_gap_slow": 0.0,
            "hot_top1_acc": round(step0_top1, 5),
            "batch_tokens": init_b_tok,
            "lr_mult": 1.0,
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

    pending_milestones = sorted(m for m in cfg.milestone_tokens if m < int(cfg.target_tokens))
    milestone_reports: list[dict[str, Any]] = []
    soup_anchors: list[tuple[str, Path]] = []
    saved_quench_onset = False
    shard0_path = REPO_ROOT / ".cache" / "fineweb_100M" / "fineweb_val_000000.bin"

    if is_cuda:
        torch.cuda.synchronize()
    t_wall0 = time.perf_counter()
    steady_sec = 0.0
    steady_toks = 0
    consumed_tokens = 0
    step = 0
    next_eval_tok = min(2_000_000, max(262_144, cfg.eval_interval_tokens // 5))

    while consumed_tokens < int(cfg.target_tokens):
        cur_b_tok = ctrl.current_batch_tokens
        bsz = max(1, cur_b_tok // seq_len)
        step_tok = bsz * seq_len
        step += 1
        tau_after = min(1.0, float(consumed_tokens + step_tok) / float(max(1, cfg.target_tokens)))
        in_quench = tau_after >= (1.0 - WSD_COOLDOWN_FRACTION)

        if in_quench and not saved_quench_onset and cfg.enable_trajectory_soup:
            saved_quench_onset = True
            bk_q = ema_tracker.copy_shadow_into_model("slow")
            try:
                sd_q = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
            finally:
                ema_tracker.restore_hot_weights(bk_q)
            q_ckpt = DEFAULT_W83B_CKPT_DIR / f"{run_key}_prequench_onset_slowema.pt"
            _save_wave83b_checkpoint_file(
                q_ckpt, run_key, scale_spec, cfg, sd_q, consumed_tokens, None
            )
            soup_anchors.append(("quench_onset_slowema", q_ckpt))
            del sd_q

        xb, yb, cur_shard = streamer.sample_sequential_batch(step - 1, bsz, seq_len, device)
        if is_cuda:
            torch.cuda.synchronize()
        ts0 = time.perf_counter()
        tr_loss, eff_lr_mult = adapter.train_step_at_tau(xb, yb, step=step, tau_progress=tau_after)
        if is_cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        if step > 2:
            steady_sec += dt
            steady_toks += step_tok

        consumed_tokens += step_tok
        ema_tracker.update(step_tokens=step_tok, in_quench=in_quench)
        cur_tps = float(steady_toks) / max(1.0e-6, steady_sec) if steady_sec > 0 else 0.0
        comp_tflops = compute_active_dense_tflops(active_bd.active_dense_params_m, consumed_tokens / 1.0e6)

        if step % 50 == 0 or consumed_tokens >= int(cfg.target_tokens):
            logger.log_step(step=step, train_ce=tr_loss, tok_per_s=cur_tps, lr_mult=eff_lr_mult, tokens_M=consumed_tokens / 1.0e6)

        is_done = consumed_tokens >= int(cfg.target_tokens)
        hit_eval = (
            is_done
            or consumed_tokens >= next_eval_tok
            or (
                consumed_tokens // cfg.eval_interval_tokens
                > (consumed_tokens - step_tok) // cfg.eval_interval_tokens
            )
        )
        if hit_eval:
            if consumed_tokens < cfg.eval_interval_tokens:
                next_eval_tok = cfg.eval_interval_tokens
            else:
                next_eval_tok = (
                    (consumed_tokens // cfg.eval_interval_tokens) + 1
                ) * cfg.eval_interval_tokens

            snap = ema_tracker.evaluate_hot_fast_slow(adapter, x_xray, y_xray, micro_batch=eval_mb)
            dec = ctrl.observe_checkpoint(
                consumed_tokens=consumed_tokens,
                target_tokens=cfg.target_tokens,
                hot_val_ce=snap["hot_val_ce"],
                slow_ema_val_ce=snap["slow_ema_val_ce"],
            )
            if dec.stepped_up:
                adapter.set_dynamic_batch_hyperparams(
                    dec.new_lr_multiplier, dec.new_muon_momentum
                )
                print(
                    f"  >>> [ThermalController @ {consumed_tokens/1e6:.1f}M] STEP UP "
                    f"B: {dec.prev_batch_tokens:,} -> {dec.new_batch_tokens:,} | "
                    f"lr_mult={dec.new_lr_multiplier:.3f}x | mom={dec.new_muon_momentum:.3f} | "
                    f"reason={dec.reason}",
                    flush=True,
                )

            snap_rec: dict[str, Any] = dict(snap)
            snap_rec["step"] = float(step)
            snap_rec["tokens_M"] = round(consumed_tokens / 1.0e6, 3)
            snap_rec["shard_idx"] = float(cur_shard + 1)
            snap_rec["batch_tokens"] = ctrl.current_batch_tokens
            snap_rec["lr_mult"] = round(eff_lr_mult, 4)
            snap_rec["str_val"] = dec.signal_to_thermal_ratio
            snap_rec["pred_b_simple"] = dec.predicted_b_simple_tokens
            checkpoints.append(snap_rec)

            best_cur = min(snap["hot_val_ce"], snap["slow_ema_val_ce"])
            top1_cur = max(snap["hot_top1_acc"], snap["slow_ema_top1_acc"])
            logger.log_eval(
                step=step,
                metrics={
                    "tokens_M": snap_rec["tokens_M"],
                    "compute_tflops": comp_tflops,
                    "tau_progress": tau_after,
                    "val_ce": best_cur,
                    "top1_acc": top1_cur * 100.0,
                    "tok_per_s": cur_tps,
                    "hot_val_ce": snap["hot_val_ce"],
                    "slow_ema_val_ce": snap["slow_ema_val_ce"],
                },
            )
            print(
                f"  [{run_key} | {consumed_tokens/1e6:6.1f}M | S{cur_shard+1} | B={ctrl.current_batch_tokens//1024}K] "
                f"Hot={snap['hot_val_ce']:.4f} | SlowEMA={snap['slow_ema_val_ce']:.4f} | "
                f"Gap={snap['thermal_gap_slow']:+.4f} | STR={dec.signal_to_thermal_ratio:.3f} | "
                f"Top1={top1_cur*100:.2f}% | {cur_tps:,.0f} tok/s",
                flush=True,
            )

        while pending_milestones and consumed_tokens >= pending_milestones[0]:
            m_tok = pending_milestones.pop(0)
            m_tag = f"{int(round(m_tok / 1.0e6))}m"
            bk_slow = ema_tracker.copy_shadow_into_model("slow")
            try:
                m_off = evaluate_wave80_chunked_official_shard0_validation(
                    adapter,
                    shard0_path=shard0_path,
                    val_tokens_budget=shard0_val_tokens,
                    batch_size=min(2, eval_mb),
                    seq_len=seq_len,
                )
                sd_m = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
                m_boson = adapter.w83b_model.inspect_wave83b_boson_ve_and_skip_telemetry(
                    x_xray[: min(16, int(x_xray.size(0)))], micro_batch=eval_mb
                )
            finally:
                ema_tracker.restore_hot_weights(bk_slow)

            m_ckpt = DEFAULT_W83B_CKPT_DIR / f"{run_key}_milestone_{m_tag}_slowema.pt"
            _save_wave83b_checkpoint_file(
                m_ckpt, run_key, scale_spec, cfg, sd_m, consumed_tokens, m_off
            )
            if m_tok >= int(0.55 * cfg.target_tokens):
                soup_anchors.append((f"milestone_{m_tag}_slowema", m_ckpt))
            del sd_m

            m_rec = {
                "milestone_tokens_M": round(m_tok / 1.0e6, 1),
                "actual_tokens_M": round(consumed_tokens / 1.0e6, 3),
                "weights_evaluated": "slow_ema",
                "official_10m_shard0_t1024": m_off,
                "total_pos_cone_dead_neurons": m_boson["total_pos_cone_dead_neurons"],
                "max_abs_lambda_x0": m_boson["max_abs_lambda_x0"],
                "checkpoint_path": str(m_ckpt.relative_to(REPO_ROOT)),
            }
            milestone_reports.append(m_rec)
            print(
                f"  *** [MILESTONE {m_tag.upper()} OFFICIAL 10.49M SHARD-0 (SlowEMA)] "
                f"Val CE = {m_off['official_shard0_val_ce']:.5f} | "
                f"PPL = {m_off['official_shard0_val_ppl']:.2f} | "
                f"Top-1 = {m_off['official_shard0_top1_pct']:.2f}% | "
                f"DeadNeurons = {m_boson['total_pos_cone_dead_neurons']} | saved -> {m_ckpt.name} ***",
                flush=True,
            )
            if summary_json_path is not None:
                summary_json_path.parent.mkdir(parents=True, exist_ok=True)
                summary_json_path.write_text(
                    json.dumps(
                        {
                            "status": "in_progress",
                            "run_key": run_key,
                            "tokens_M": round(consumed_tokens / 1.0e6, 3),
                            "tok_per_s": round(cur_tps, 1),
                            "controller_transitions": ctrl.transitions,
                            "milestone_official_shard0_evals": milestone_reports,
                            "latest_checkpoint_eval": checkpoints[-1],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    train_wall_s = time.perf_counter() - t_wall0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if is_cuda else 0.0
    )
    final_snap = checkpoints[-1]
    used_slow_final = False
    if final_snap["slow_ema_val_ce"] < final_snap["hot_val_ce"]:
        ema_tracker.copy_shadow_into_model("slow")
        used_slow_final = True

    del ema_tracker
    for opt in adapter.optimizers:
        opt.state.clear()
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()

    sd_final = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
    final_ckpt_path = DEFAULT_W83B_CKPT_DIR / f"{run_key}_final.pt"
    _save_wave83b_checkpoint_file(
        final_ckpt_path, run_key, scale_spec, cfg, sd_final, consumed_tokens, None
    )

    off_t1024_single = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=shard0_val_tokens,
        batch_size=eval_mb,
        seq_len=seq_len,
    )
    off_t512_single = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=shard0_val_tokens,
        batch_size=8,
        seq_len=W80_BASE_SEQ_LEN,
    )
    _save_wave83b_checkpoint_file(
        final_ckpt_path, run_key, scale_spec, cfg, sd_final, consumed_tokens, off_t1024_single
    )

    off_t1024_best = off_t1024_single
    off_t512_best = off_t512_single
    best_ckpt_path = final_ckpt_path
    soup_report: dict[str, Any] = {"status": "disabled"}

    if cfg.enable_trajectory_soup and soup_anchors:
        soup_report, best_soup_sd = _certify_postrun_trajectory_soup(
            adapter=adapter,
            anchor_paths=soup_anchors,
            sd_final=sd_final,
            x_xray=x_xray,
            y_xray=y_xray,
            shard0_path=shard0_path,
            shard0_val_tokens=shard0_val_tokens,
            seq_len=seq_len,
        )
        if best_soup_sd is not None and "official_10m_shard0_t1024_soup" in soup_report:
            soup_cand = soup_report["official_10m_shard0_t1024_soup"]
            if soup_cand["official_shard0_val_ce"] < off_t1024_single["official_shard0_val_ce"]:
                off_t1024_best = soup_cand
                off_t512_best = soup_report["official_10m_shard0_t512_soup"]
                soup_ckpt = DEFAULT_W83B_CKPT_DIR / f"{run_key}_trajectory_soup.pt"
                _save_wave83b_checkpoint_file(
                    soup_ckpt, run_key, scale_spec, cfg, best_soup_sd, consumed_tokens, off_t1024_best
                )
                best_ckpt_path = soup_ckpt
                soup_report["soup_checkpoint_path"] = str(soup_ckpt.relative_to(REPO_ROOT))
                print(
                    f"  *** [TRAJECTORY SOUP CERTIFIED] Official 10.49M Shard-0 Val CE improved "
                    f"{off_t1024_single['official_shard0_val_ce']:.5f} -> "
                    f"{off_t1024_best['official_shard0_val_ce']:.5f} "
                    f"({off_t1024_best['official_shard0_val_ce'] - off_t1024_single['official_shard0_val_ce']:+.5f} nats)! ***",
                    flush=True,
                )
            else:
                adapter.model.load_state_dict(sd_final, strict=True)

    xray_report = compute_stratified_nat_gap_xray(
        adapter,
        x_xray,
        y_xray,
        decile_map,
        ref_profile=ref_profiles.get(seq_len),
        micro_batch=eval_mb,
    )
    boson_ve_skip = adapter.w83b_model.inspect_wave83b_boson_ve_and_skip_telemetry(
        x_xray, micro_batch=eval_mb
    )
    routing = adapter.w83b_model.inspect_routing_telemetry_on_sample(x_xray[:eval_mb].to(device))
    copy_schur_diag = audit_wave79_copy_and_schur_diagnostics(
        adapter,
        x_xray[:eval_mb],
        y_xray[:eval_mb],
        decile_map,
    )
    asymptote = fit_early_powerlaw_asymptote(
        [float(c["tokens_M"]) for c in checkpoints if float(c["tokens_M"]) > 0.0],
        [float(c["slow_ema_val_ce"]) for c in checkpoints if float(c["tokens_M"]) > 0.0],
    )
    avg_tps = (
        float(steady_toks) / max(1.0e-6, steady_sec)
        if steady_sec > 0
        else float(consumed_tokens) / max(1.0e-6, train_wall_s)
    )

    logger.completed = True
    logger.log_official_shard0(
        step=step,
        metrics={
            "tokens_M": round(consumed_tokens / 1.0e6, 3),
            "compute_tflops": compute_active_dense_tflops(
                active_bd.active_dense_params_m, consumed_tokens / 1.0e6
            ),
            "tau_progress": 1.0,
            "val_ce": off_t1024_best["official_shard0_val_ce"],
            "top1_acc": off_t1024_best["official_shard0_top1_pct"],
            "tok_per_s": avg_tps,
        },
    )
    summary = {
        "status": "ok",
        "run_key": run_key,
        "variant": scale_spec.variant.value,
        "w83b_arch_spec": {
            "boson_activation": runtime_arch.boson_activation.value,
            "unet_skip_mode": runtime_arch.unet_skip_mode.value,
            "num_ve_banks": runtime_arch.num_ve_banks,
            "wsd_min_lr_floor": runtime_arch.wsd_min_lr_floor,
        },
        "used_slow_ema_final_weights": used_slow_final,
        "total_params": int(p_info["total_params"]),
        "trunk_params": int(p_info["trunk_params"]),
        "vocab_params": int(p_info["vocab_params"]),
        "steps_executed": step,
        "tokens_M": round(consumed_tokens / 1.0e6, 3),
        "tok_per_s": round(avg_tps, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "train_wall_sec": round(train_wall_s, 2),
        "official_10m_shard0_t1024": off_t1024_best,
        "official_10m_shard0_t512": off_t512_best,
        "official_10m_shard0_t1024_single_final": off_t1024_single,
        "official_10m_shard0_t512_single_final": off_t512_single,
        "context_gain_t1024_minus_t512_nats": round(
            off_t1024_best["official_shard0_val_ce"] - off_t512_best["official_shard0_val_ce"], 5
        ),
        "trajectory_soup": soup_report,
        "milestone_official_shard0_evals": milestone_reports,
        "controller_transitions": ctrl.transitions,
        "checkpoint_path": str(best_ckpt_path.relative_to(REPO_ROOT)),
        "single_final_checkpoint_path": str(final_ckpt_path.relative_to(REPO_ROOT)),
        "asymptote_fit": asymptote,
        "boson_ve_and_skip_telemetry": boson_ve_skip,
        "routing_telemetry": routing,
        "copy_and_schur_diagnostics": copy_schur_diag,
        "xray_vs_550m": xray_report,
    }
    logger.finalize(extra_summary=summary)
    if summary_json_path is not None:
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


__all__ = [
    "DEFAULT_W83B_CKPT_DIR",
    "W83B_ABLATION_BATCH_TOKENS",
    "W83B_ABLATION_WARMUP_STEPS",
    "W83B_DEFAULT_ABLATION_TOKENS",
    "W83B_TRAJECTORY_SOUP_ALPHAS",
    "Wave83BAblationArmKind",
    "Wave83BMicroAblationConfig",
    "Wave83BSpeedrunConfig",
    "get_wave83b_ablation_arm_spec",
    "run_wave83b_closed_loop_900m_speedrun",
    "run_wave83b_micro_ablation_screen",
]
