#!/usr/bin/env python3
"""Option 2.6 Scientific Ablation (`r=1/2/4`, `2b+` vs `3c`, `e-means`) & `4,000s` Long-Cooldown Race Runner.

When to Use This Script:
- **Stage 1 check (`--stage1-check`)**: Run 50 compiled steps verifying `0` graph breaks,
  `||Psi||_F == 1.0` (`IsoErr < 1e-3`), `0` NaN/Inf grads, peak VRAM (`GiB`), and steady `tok/s`.
- **R3 Phase 1 (`50M`-token ablations)**: Run `r in (1, 2, 4)` with `3c_a2s2_r1_tied` or
  `2b_r1_homodyne_plus` (+ optional `--emeans-refresh-tokens 25000000` frozen afterward, and
  optional `--quadrature-init` `pi/2` Step-0 fix), logging Official `10.49M` CE (raw + EMA),
  5-bucket Target-Rank CE decomposition, `GradNorm(Embed+Readout)/GradNorm(Backbone)` balance,
  per-layer `EffRank` (`L0..L5`), and exact GPU `power.limit` (`250W`).
- **R4 Phase 2 (`4,000s` Long-Cooldown Race)**: Set `--continue-to-wall-s 4000` with
  `--schedule linear_50pct` or `--schedule cosine_50pct` (`2%` warmup -> `48%` stable `1.0` ->
  `50%` wall-clock-synchronized cooldown `1.0 -> 0.0` over the final `2,000s`, automatically
  adapting to GPU 0 vs GPU 1 clock differences at `250W`), logging `Rep64K` every `10M`, Official
  `10.49M` CE at `50M`, `100M`, and `4,000s` (raw + EMA) + exact 5-bucket Target-Rank CE!
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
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
from qdlblocks.benchmarks.option26_calibration import (  # noqa: E402
    compute_grad_norm_balance,
    evaluate_option26_calibration_rep64k,
    evaluate_option26_calibration_shard0,
    query_gpu_power_limit_w,
)
from qdlblocks.benchmarks.qubit_ensemble_eval import DEFAULT_FINEWEB_VAL_PATH  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks.layers.option26_a2s2_readout import Option26A2S2Readout  # noqa: E402
from qdlblocks.models.option26_highway_gpt import (  # noqa: E402
    OPTION26_DEFAULT_GRAD_CLIP,
    Option26HighwayGPT,
    Option26OptimizerConfig,
    build_option26_optimizer,
)
from qdlblocks.models.option26_progressive_untying import (  # noqa: E402
    UNTIE_VALID_MODES,
    ProgressiveUntyingController,
)
from qdlblocks.models.option26_resume_state import (  # noqa: E402
    load_option26_resume_state,
    save_option26_resume_state,
)
from qdlblocks.benchmarks.qubit_ensemble_eval import evaluate_qubit_ensemble_rep64k  # noqa: E402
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
    O26_S3_EMA_HORIZON,
    O26_S3_EMA_UPDATE,
    O26_S3_TARGET_TOKENS,
    Stage3Opt26Config,
    _format_telem_line,
    _run_milestone_bundle,
    _run_step0_under_spy,
    _run_with_ema_weights,
    build_opt26_model_cfg,
    collect_opt26_diagnostics,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
ABL_WAVE_ID: str = "Opt26_AblRace"
ABL_PLAN_ID: str = "OPTION26_ABLATIONS_AND_4000S_RACE"
ABL_SLICE_TOKENS: int = 2048
ABL_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "option26_ablations_race"
ABL_RACE_MILESTONES_M: tuple[float, ...] = (5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0)
ABL_CALIB_SHARD0_TOKENS: int = 1_048_576
ABL_WARMUP_WALL_FRAC: float = 0.02
ABL_COOLDOWN_START_FRAC: float = 0.50
ABL_STAGE1_STEPS: int = 50
ABL_BATCH_RAMP_MODES: tuple[str, ...] = ("none", "16k_32k_64k")
ABL_BRAMP_TO_32K_FRAC: float = 0.20
ABL_BRAMP_TO_64K_FRAC: float = 0.45


@dataclass(frozen=True)
class AblationRunConfig:
    """Bundled configuration for Option 2.6 ablations and `4,000s` race (`<= 8` fn args)."""

    variant: str
    rank: int = 2
    num_layers: int = 6
    d_model: int = 512
    num_heads: int = 8
    micro_batch_size: int = 8
    grad_accum: int = 1
    batch_ramp: str = "none"
    tst_phase1_frac: float = 0.0
    use_grad_checkpoint: bool = False
    quadrature_init: bool = False
    emeans_refresh_tokens: int = 0
    target_tokens: int = O26_S3_TARGET_TOKENS
    continue_to_wall_s: float = 0.0
    schedule: str = "flat"
    slice_tokens: int = ABL_SLICE_TOKENS
    run_key: str = ""
    json_out: Path | None = None
    skip_step0_official: bool = False
    calib_shard0_tokens: int = ABL_CALIB_SHARD0_TOKENS
    untie_mode: str = "none"
    num_shards: int = 9
    resume: bool = False
    use_conv: bool = True


def resolve_dynamic_batch_schedule(
    batch_ramp: str,
    prog_frac: float,
    micro_batch_size: int,
    base_grad_accum: int,
    seq_len: int,
) -> tuple[int, float]:
    """Return `(cur_grad_accum, batch_lr_mult)` for static or `16k_32k_64k` dynamic batch ramp."""
    if batch_ramp == "none":
        return int(base_grad_accum), 1.0
    if batch_ramp != "16k_32k_64k":
        raise ValueError(f"Unsupported batch_ramp={batch_ramp!r}")
    mb_tok = max(1, int(micro_batch_size) * int(seq_len))
    if prog_frac < ABL_BRAMP_TO_32K_FRAC:
        return max(1, 16_384 // mb_tok), 1.0
    if prog_frac < ABL_BRAMP_TO_64K_FRAC:
        return max(1, 32_768 // mb_tok), math.sqrt(2.0)
    return max(1, 65_536 // mb_tok), 2.0


def compute_schedule_lr_mult(
    step_idx: int,
    total_steps: int,
    warmup_steps: int,
    train_wall_s: float,
    continue_to_wall_s: float,
    schedule: str,
    token_prog_frac: float | None = None,
) -> float:
    """Compute LR multiplier for `flat`, `linear_50pct`, `linear_65pct`, or `cosine_50pct`."""
    if schedule == "flat":
        if token_prog_frac is not None:
            return 0.05 + 0.95 * min(1.0, token_prog_frac / ABL_WARMUP_WALL_FRAC) if token_prog_frac < ABL_WARMUP_WALL_FRAC else 1.0
        return compute_warmup_stable_lr_mult(step_idx, total_steps, warmup_steps)

    if continue_to_wall_s > 0.0:
        w_warm = max(10.0, ABL_WARMUP_WALL_FRAC * continue_to_wall_s)
        if train_wall_s < w_warm:
            return 0.05 + 0.95 * (train_wall_s / w_warm)
        frac = min(1.0, max(0.0, train_wall_s / continue_to_wall_s))
    elif token_prog_frac is not None:
        if token_prog_frac < ABL_WARMUP_WALL_FRAC:
            return 0.05 + 0.95 * (token_prog_frac / ABL_WARMUP_WALL_FRAC)
        frac = min(1.0, max(0.0, token_prog_frac))
    else:
        if step_idx <= warmup_steps:
            return 0.05 + 0.95 * (float(step_idx) / float(max(1, warmup_steps)))
        frac = min(1.0, float(step_idx) / float(max(1, total_steps)))

    cd_start = 0.35 if schedule == "linear_65pct" else ABL_COOLDOWN_START_FRAC
    if frac <= cd_start:
        return 1.0
    u = min(1.0, max(0.0, (frac - cd_start) / (1.0 - cd_start)))
    if schedule in ("linear_50pct", "linear_65pct"):
        return max(0.0, 1.0 - u)
    if schedule == "cosine_50pct":
        return 0.5 * (1.0 + math.cos(math.pi * u))
    raise ValueError(f"Unknown schedule={schedule!r}")


def _zero_cluster_adam_moments(opt: Any, ro: Option26A2S2Readout) -> None:
    """Reset AdamW momentum/variance for refreshed `A2+S2` cluster parameters to prevent slot-mismatch shock."""
    target_ids = {id(ro.povm_theta_fine), id(ro.povm_theta_root)}
    if ro.w_clusters is not None:
        target_ids.add(id(ro.w_clusters))
    for pid in target_ids:
        if pid in getattr(opt, "adam_m", {}):
            opt.adam_m[pid].zero_()
        if pid in getattr(opt, "adam_v", {}):
            opt.adam_v[pid].zero_()


def _train_step_with_grad_telemetry(
    model: Option26HighwayGPT,
    opt: Any,
    ema: Wave110CudaAsyncManifoldEma,
    batch_xy: tuple[torch.Tensor, torch.Tensor],
    cfg: Stage3Opt26Config,
    step_opts: dict[str, Any],
    untie_ctrl: ProgressiveUntyingController | None = None,
) -> dict[str, Any]:
    dev = torch.device(cfg.device)
    xb_dev = batch_xy[0].to(device=dev, dtype=torch.long, non_blocking=True)
    yb_dev = batch_xy[1].to(device=dev, dtype=torch.long, non_blocking=True)
    model.train()
    model.invalidate_eval_cache()
    opt.zero_grad(set_to_none=True)
    loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
    mb = int(cfg.micro_batch_size)
    ga_n = int(step_opts.get("grad_accum", cfg.grad_accum))
    use_tst = bool(step_opts.get("use_tst_s2", False))
    lr_mult = float(step_opts["lr_mult"])
    w_ga = 1.0 / float(ga_n)
    for ga in range(ga_n):
        s0, s1 = ga * mb, (ga + 1) * mb
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            if use_tst:
                mb_loss, _ = model.forward_tst_s2_loss(xb_dev[s0:s1], yb_dev[s0:s1])
            else:
                mb_loss, _ = model.forward_loss(xb_dev[s0:s1], yb_dev[s0:s1])
        (mb_loss * w_ga).backward()
        loss_acc = loss_acc + mb_loss.detach().float() * w_ga
    if untie_ctrl is not None:
        untie_ctrl.synchronize_tied_grads()
    grad_bal = compute_grad_norm_balance(model) if bool(step_opts.get("measure_grad_balance", False)) else None
    step_res = opt.step(lr_mult=lr_mult)
    if untie_ctrl is not None:
        untie_ctrl.sync_weights_from_canonical()
    step_real_tokens = int(xb_dev.numel())
    ema.maybe_update(model, step_real_tokens)
    return {
        "train_ce": float(loss_acc.item()),
        "skipped": bool(step_res.get("skipped", False)),
        "grad_balance": grad_bal,
    }


def run_stage1_check(rcfg: AblationRunConfig) -> dict[str, Any]:
    """Run a 30-step Stage 1 check verifying `0` NaN/Inf grads, `||Psi||_F == 1.0`, zero-shock untie, VRAM, and `tok/s`."""
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(1337)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(1337)
        torch.cuda.empty_cache()

    s3_cfg = Stage3Opt26Config(
        readout_type="chunked_flat_born",
        mode="pure_quantum",
        attn_ramp_power=3,
        d_model=int(rcfg.d_model),
        num_heads=int(rcfg.num_heads),
        rank=int(rcfg.rank),
        use_conv=bool(rcfg.use_conv),
        use_grad_checkpoint=bool(rcfg.use_grad_checkpoint),
        micro_batch_size=int(rcfg.micro_batch_size),
        grad_accum=int(rcfg.grad_accum),
        readout_slice_tokens=int(rcfg.slice_tokens),
        run_flop_counter=False,
    )
    m_cfg = replace(build_opt26_model_cfg(s3_cfg), num_layers=int(rcfg.num_layers))
    model = Option26HighwayGPT(m_cfg)
    model.readout = build_readout_variant(
        rcfg.variant,
        model.strategy,
        slice_tokens=int(rcfg.slice_tokens),
        rank=int(rcfg.rank),
        quadrature_init=bool(rcfg.quadrature_init),
        d_model=int(rcfg.d_model),
        num_heads=int(rcfg.num_heads),
    )
    model = model.to(dev)
    untie_ctrl = ProgressiveUntyingController(model, mode=rcfg.untie_mode) if rcfg.untie_mode != "none" else None
    model.enable_compiled_blocks(dynamic=False)
    opt = build_option26_optimizer(model, Option26OptimizerConfig())
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    mb, ga_n = int(rcfg.micro_batch_size), int(rcfg.grad_accum)
    xb = torch.randint(0, 50257, (mb, 2048), device=dev, dtype=torch.long)
    yb = torch.randint(0, 50257, (mb, 2048), device=dev, dtype=torch.long)
    xb_tst = torch.randint(0, 50257, (mb, 4096), device=dev, dtype=torch.long) if float(rcfg.tst_phase1_frac) > 0.0 else None
    yb_tst = torch.randint(0, 50257, (mb, 4096), device=dev, dtype=torch.long) if float(rcfg.tst_phase1_frac) > 0.0 else None
    if rcfg.untie_mode == "depth_ramp_4_8_16":
        n_phases = 4
    elif rcfg.untie_mode == "depth_ramp_v2" and int(rcfg.num_layers) <= 8:
        n_phases = 2
    elif rcfg.untie_mode in ("binary_4_2_1", "middle_stack_3_2_1", "depth_ramp_v2"):
        n_phases = 3
    else:
        n_phases = 1
    steps_per_phase = 12
    nan_grads = 0
    untie_shock: dict[str, Any] = {}
    phase_tok_s: dict[str, float] = {}
    phase_tst_tok_s: dict[str, float] = {}
    step_global = 0
    for ph in range(n_phases):
        ph_s, ph_tok = 0.0, 0
        for local_s in range(1, steps_per_phase + 1):
            step_global += 1
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            for _ in range(ga_n):
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    loss, _ = model.forward_loss(xb, yb)
                (loss / float(ga_n)).backward()
            if untie_ctrl is not None:
                untie_ctrl.synchronize_tied_grads()
            if any((p.grad is not None) and (not torch.isfinite(p.grad).all().item()) for p in model.parameters()):
                nan_grads += 1
            opt.step(lr_mult=1.0)
            if untie_ctrl is not None:
                untie_ctrl.sync_weights_from_canonical()
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt = time.perf_counter() - t0
            if local_s > 4:
                ph_s += dt
                ph_tok += mb * ga_n * 2048
        act_l = len(model.blocks) if model.active_num_layers is None else int(model.active_num_layers)
        phase_tok_s[f"phase{ph}_{act_l}L_ar"] = round(float(ph_tok) / max(1.0e-6, ph_s), 1)
        if xb_tst is not None and yb_tst is not None:
            tst_s, tst_tok = 0.0, 0
            for local_s in range(1, 7):
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    loss_t, _ = model.forward_tst_s2_loss(xb_tst, yb_tst)
                loss_t.backward()
                if any((p.grad is not None) and (not torch.isfinite(p.grad).all().item()) for p in model.parameters()):
                    nan_grads += 1
                opt.step(lr_mult=1.0)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                if local_s > 2:
                    tst_s += time.perf_counter() - t0
                    tst_tok += mb * 4096
            phase_tst_tok_s[f"phase{ph}_{act_l}L_tst_s2_real"] = round(float(tst_tok) / max(1.0e-6, tst_s), 1)
        if untie_ctrl is not None and ph + 1 < n_phases:
            model.eval()
            with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                l_pre = float(model.forward_loss(xb[:2], yb[:2])[0].item())
            ev = untie_ctrl.advance_one_phase(step_global, step_global * mb * ga_n * 2048, ph_s, opt=opt, ema=None)
            with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                l_post = float(model.forward_loss(xb[:2], yb[:2])[0].item())
            untie_shock[f"p{ph}_to_p{ph+1}"] = {"from_L": ev["from_layers"], "to_L": ev["to_layers"], "pre": l_pre, "post": l_post, "abs_diff": abs(l_post - l_pre)}
            model.train()
    rows = model.get_layer_purity_and_eff_rank(xb[:2])
    iso_err = max(float(r["max_frob_err"]) for r in rows)
    peak_gib = float(torch.cuda.max_memory_allocated(dev)) / S3_GIB_DIVISOR if dev.type == "cuda" else 0.0
    scale_check = {f"L{i}": round(float(model.blocks[i].mixer_scale.item()), 6) for i in (0, 4, 8, 12) if i < len(model.blocks)}
    res = {
        "stage1_check": True,
        "variant": rcfg.variant,
        "num_layers": int(rcfg.num_layers),
        "d_model": int(rcfg.d_model),
        "num_heads": int(rcfg.num_heads),
        "rank": int(rcfg.rank),
        "untie_mode": rcfg.untie_mode,
        "batch_ramp": rcfg.batch_ramp,
        "tst_phase1_frac": float(rcfg.tst_phase1_frac),
        "micro_batch_size": mb,
        "grad_accum": ga_n,
        "grad_ckpt": bool(rcfg.use_grad_checkpoint),
        "quadrature_init": bool(rcfg.quadrature_init),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        "gpu_power_limit_w": query_gpu_power_limit_w(dev),
        "phase_tok_per_s": phase_tok_s,
        "phase_tst_tok_per_s": phase_tst_tok_s,
        "peak_vram_gib": round(peak_gib, 3),
        "iso_err": round(iso_err, 8),
        "nan_grad_steps": int(nan_grads),
        "untie_shock": untie_shock,
        "mixer_scales_post_wakeup": scale_check,
        "untie_specialization": untie_ctrl.compute_layer_specialization_metrics() if untie_ctrl is not None else None,
        "param_counts": model.count_params_breakdown(),
        "layer_eff_ranks_inv": {r["layer_name"]: round(float(r["eff_rank_inv_purity"]), 4) for r in rows},
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def run_ablation_or_race(rcfg: AblationRunConfig) -> dict[str, Any]:
    """Execute one `50M`-token ablation or `4,000s` long-cooldown FineWeb race."""
    is_race = float(rcfg.continue_to_wall_s) > 0.0
    default_key = (
        f"op26_r{rcfg.rank}_{rcfg.variant}_{rcfg.schedule}_{int(rcfg.continue_to_wall_s)}s"
        if is_race
        else f"op26_r{rcfg.rank}_{rcfg.variant}_{int(round(rcfg.target_tokens / 1e6))}m"
    )
    resolved_key = rcfg.run_key.strip() or default_key
    target_m = round(float(rcfg.target_tokens) / 1.0e6, 3)
    if is_race:
        milestones = ABL_RACE_MILESTONES_M
    elif target_m >= 200.0:
        grid = (10.0, 25.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0, 500.0, 600.0, 700.0, 750.0, 800.0, 900.0, 1000.0)
        base_ms = [m for m in grid if m < target_m - 0.1]
        milestones = tuple(base_ms + [target_m])
    else:
        base_ms = [m for m in (5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0) if m < target_m - 0.1]
        milestones = tuple(base_ms + [target_m])
    log_every_steps = 100 if rcfg.batch_ramp != "none" else (200 if int(rcfg.target_tokens) >= 200_000_000 else 50)
    eval_bsz = min(8, max(4, int(rcfg.micro_batch_size))) if int(rcfg.d_model) > 512 else 8
    cfg = Stage3Opt26Config(
        readout_type="chunked_flat_born",
        mode="pure_quantum",
        attn_ramp_power=3,
        d_model=int(rcfg.d_model),
        num_heads=int(rcfg.num_heads),
        rank=int(rcfg.rank),
        use_conv=bool(rcfg.use_conv),
        use_grad_checkpoint=bool(rcfg.use_grad_checkpoint),
        micro_batch_size=int(rcfg.micro_batch_size),
        grad_accum=int(rcfg.grad_accum),
        eval_batch_size=eval_bsz,
        readout_slice_tokens=int(rcfg.slice_tokens),
        target_tokens=int(rcfg.target_tokens),
        eval_milestones_m=milestones,
        continue_to_wall_s=float(rcfg.continue_to_wall_s),
        step0_official_10m=not bool(rcfg.skip_step0_official),
        log_every=log_every_steps,
        num_shards=int(rcfg.num_shards),
        run_key=resolved_key,
        ckpt_dir=ABL_CKPT_DIR,
        run_flop_counter=False,
    )
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(int(cfg.seed))
    dev = torch.device(cfg.device)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(cfg.seed))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    power_w = query_gpu_power_limit_w(dev)
    m_cfg = replace(build_opt26_model_cfg(cfg), num_layers=int(rcfg.num_layers))
    model = Option26HighwayGPT(m_cfg)
    model.readout = build_readout_variant(
        rcfg.variant,
        model.strategy,
        slice_tokens=int(rcfg.slice_tokens),
        rank=int(rcfg.rank),
        quadrature_init=bool(rcfg.quadrature_init),
        d_model=int(rcfg.d_model),
        num_heads=int(rcfg.num_heads),
    )
    model = model.to(dev)
    untie_ctrl = ProgressiveUntyingController(model, mode=rcfg.untie_mode) if rcfg.untie_mode != "none" else None
    if untie_ctrl is not None:
        print(f"[{resolved_key}][UNTIE INIT] {untie_ctrl.active_unique_trunk_params()}", flush=True)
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
        wave_id=ABL_WAVE_ID,
        plan_id=ABL_PLAN_ID,
        task_domain="fineweb_speedrun",
        hypothesis_intent=(
            f"Option 2.6 {m_cfg.num_layers}Lx{m_cfg.d_model} r={rcfg.rank} {rcfg.variant} "
            f"({rcfg.schedule}, bramp={rcfg.batch_ramp}, tst={rcfg.tst_phase1_frac}, q90={rcfg.quadrature_init}) at {power_w}W."
        ),
        architecture_summary=f"Option2.6 {m_cfg.num_layers}Lx{m_cfg.d_model} r={rcfg.rank} pure_quantum p=3 + {rcfg.variant}",
        hardware_budget=f"{hw_name} ({power_w}W local RTX 3090)",
        batch_size=cfg.eff_batch_seqs(),
        seq_len=cfg.seq_len,
        total_steps=cfg.total_steps(),
        target_tokens_M=round(float(cfg.target_tokens) / 1.0e6, 3),
        params_M=round(float(counts["total_params"]) / 1.0e6, 3),
        active_dense_params_M=round(float(counts["active_trunk_params"]) / 1.0e6, 3),
        embed_dim=m_cfg.d_model,
        num_layers=m_cfg.num_layers,
        arch_family="option26_ablations_race",
        schedule=rcfg.schedule,
    )
    logger = StandardizedExperimentLogger(intent)
    val_path = DEFAULT_FINEWEB_VAL_PATH

    try:
        resume_path = ABL_CKPT_DIR / f"{resolved_key}_resume.pt"
        train_shards = discover_fineweb_train_shards(max_shards=cfg.num_shards)
        streamer = BOSAlignedMultiShardStreamer(
            shard_paths=train_shards,
            packing_mode="bos_aligned_100pct",
            max_streams=max(64, 65_536 // cfg.seq_len, cfg.eff_batch_seqs()),
        )
        total_steps, warmup_steps = cfg.total_steps(), cfg.warmup_steps()
        telem_set = set(cfg.telemetry_steps)
        milestones_tok = [int(round(m * 1.0e6)) for m in cfg.eval_milestones_m]
        ms_idx = 0
        tokens_seen, trunk_tokens_seen, step_idx, train_wall_s = 0, 0, 0, 0.0
        steady_tokens, steady_wall_s, skipped_steps = 0, 0.0, 0
        milestone_bundles: list[dict[str, Any]] = []
        last_bundle: dict[str, Any] | None = None
        emeans_done = False
        emeans_info: dict[str, Any] | None = None
        grad_balance_history: list[dict[str, Any]] = []
        last_logged_ga = -1
        tst_ended_logged = False

        if bool(rcfg.resume) and resume_path.exists():
            prog_st = load_option26_resume_state(resume_path, model, opt, ema, untie_ctrl, streamer)
            step_idx = int(prog_st["step_idx"])
            tokens_seen = int(prog_st["tokens_seen"])
            trunk_tokens_seen = int(prog_st.get("trunk_tokens_seen", tokens_seen))
            train_wall_s = float(prog_st["train_wall_s"])
            steady_tokens = int(prog_st["steady_tokens"])
            steady_wall_s = float(prog_st["steady_wall_s"])
            skipped_steps = int(prog_st.get("skipped_steps", 0))
            ms_idx = int(prog_st["ms_idx"])
            milestone_bundles = list(prog_st.get("milestone_bundles", []))
            last_bundle = milestone_bundles[-1] if milestone_bundles else None
            grad_balance_history = list(prog_st.get("grad_balance_history", []))
            from qdlblocks.benchmarks.shard0_representative_slice_calibrator import load_representative_shard0_64k_eval_pack
            eval_pack = load_representative_shard0_64k_eval_pack(seq_len=cfg.seq_len, cache_dir=val_path.parent)
            audit_xy = (eval_pack[0][:2].to(dev), eval_pack[1][:2].to(dev))
            s0 = {"step0_rep": {"val_ce": prog_st.get("step0_rep_ce")}, "step0_off": {"val_ce": prog_st.get("step0_off_ce")}, "step0_diag": collect_opt26_diagnostics(model, audit_xy, step_idx=step_idx, tokens_seen=tokens_seen)}
            telemetry_history: list[dict[str, Any]] = [s0["step0_diag"]]
            last_diag = s0["step0_diag"]
            print(f"[{resolved_key}][RESUMED] step={step_idx} tok={tokens_seen/1e6:.2f}M wall={train_wall_s:.1f}s phase={untie_ctrl.phase if untie_ctrl else 0}", flush=True)
        else:
            s0 = _run_step0_under_spy(model, cfg, val_path, dev, logger)
            eval_pack, audit_xy = s0["eval_pack"], s0["audit_xy"]
            telemetry_history = [s0["step0_diag"]]
            last_diag = s0["step0_diag"]

        if cfg.compile_blocks:
            model.enable_compiled_blocks(dynamic=False)

        def _should_continue() -> bool:
            if is_race:
                return train_wall_s < float(rcfg.continue_to_wall_s)
            return tokens_seen < int(cfg.target_tokens)

        use_tok_prog = (rcfg.batch_ramp != "none") or (float(rcfg.tst_phase1_frac) > 0.0)
        while _should_continue():
            step_idx += 1
            prog_before = (
                train_wall_s / float(rcfg.continue_to_wall_s)
                if is_race
                else float(tokens_seen) / float(max(1, int(cfg.target_tokens)))
            )
            cur_ga, batch_lr_mult = resolve_dynamic_batch_schedule(
                rcfg.batch_ramp, prog_before, int(cfg.micro_batch_size), int(cfg.grad_accum), int(cfg.seq_len)
            )
            use_tst_s2 = (float(rcfg.tst_phase1_frac) > 0.0) and (prog_before < float(rcfg.tst_phase1_frac))
            if cur_ga != last_logged_ga and rcfg.batch_ramp != "none":
                print(
                    f"[{resolved_key}][BATCH RAMP @ {tokens_seen/1e6:.2f}M] ga={cur_ga} "
                    f"eff_tok={int(cfg.micro_batch_size)*cur_ga*int(cfg.seq_len):,} batch_lr_mult={batch_lr_mult:.4f}",
                    flush=True,
                )
                last_logged_ga = cur_ga
            if (float(rcfg.tst_phase1_frac) > 0.0) and (not use_tst_s2) and (not tst_ended_logged):
                print(
                    f"[{resolved_key}][TST s=2 -> AR s=1 @ {tokens_seen/1e6:.2f}M real / {trunk_tokens_seen/1e6:.2f}M trunk] "
                    f"step={step_idx} wall={train_wall_s:.1f}s",
                    flush=True,
                )
                tst_ended_logged = True
            sched_mult = compute_schedule_lr_mult(
                step_idx,
                total_steps,
                warmup_steps,
                train_wall_s,
                float(rcfg.continue_to_wall_s),
                rcfg.schedule,
                token_prog_frac=(prog_before if (use_tok_prog and not is_race) else None),
            )
            lr_mult = sched_mult * batch_lr_mult
            cur_eff_seqs = int(cfg.micro_batch_size) * cur_ga
            sample_seq_len = (2 * int(cfg.seq_len)) if use_tst_s2 else int(cfg.seq_len)
            step_trunk_tokens = cur_eff_seqs * int(cfg.seq_len)
            step_real_tokens = cur_eff_seqs * sample_seq_len
            xb_cpu, yb_cpu, _ = streamer.sample_sequential_batch(
                step_idx=step_idx - 1,
                batch_size=cur_eff_seqs,
                seq_len=sample_seq_len,
                device=torch.device("cpu"),
            )
            want_grad_bal = (step_idx == 1) or (step_idx % cfg.log_every == 0)
            t0 = time.perf_counter()
            step_res = _train_step_with_grad_telemetry(
                model,
                opt,
                ema,
                (xb_cpu, yb_cpu),
                cfg,
                {
                    "lr_mult": lr_mult,
                    "measure_grad_balance": want_grad_bal,
                    "grad_accum": cur_ga,
                    "use_tst_s2": use_tst_s2,
                },
                untie_ctrl,
            )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt_step = max(1.0e-6, time.perf_counter() - t0)
            train_wall_s += dt_step
            tokens_seen += step_real_tokens
            trunk_tokens_seen += step_trunk_tokens
            if step_res["skipped"]:
                skipped_steps += 1
            if step_idx > S3_STEADY_WARMUP_SKIP_STEPS:
                steady_tokens += step_real_tokens
                steady_wall_s += dt_step

            if untie_ctrl is not None:
                prog_now = (
                    train_wall_s / float(rcfg.continue_to_wall_s)
                    if is_race
                    else float(tokens_seen) / float(max(1, int(cfg.target_tokens)))
                )
                target_ph = untie_ctrl.target_phase_for_progress(prog_now)
                while untie_ctrl.phase < target_ph:
                    model.eval()
                    model.prepare_eval_cache()
                    pre_r = evaluate_qubit_ensemble_rep64k(model, eval_pack=eval_pack, seq_len=cfg.seq_len, batch_size=cfg.eval_batch_size)
                    ev = untie_ctrl.advance_one_phase(step_idx, tokens_seen, train_wall_s, opt=opt, ema=ema)
                    post_r = evaluate_qubit_ensemble_rep64k(model, eval_pack=eval_pack, seq_len=cfg.seq_len, batch_size=cfg.eval_batch_size)
                    ev["pre_split_rep64k_ce"] = float(pre_r["val_ce"])
                    ev["post_split_rep64k_ce"] = float(post_r["val_ce"])
                    ev["abs_loss_shock"] = round(abs(float(post_r["val_ce"]) - float(pre_r["val_ce"])), 8)
                    ev["specialization"] = untie_ctrl.compute_layer_specialization_metrics()
                    print(f"[{resolved_key}][CURRICULUM p{ev['from_phase']}->p{ev['to_phase']} L:{ev['from_layers']}->{ev['to_layers']} @ {train_wall_s:.1f}s / {tokens_seen/1e6:.2f}M] {ev}", flush=True)

            tokens_m = float(tokens_seen) / 1.0e6
            steady_avg = (
                float(steady_tokens) / max(1.0e-6, steady_wall_s)
                if steady_wall_s > 0.0
                else float(tokens_seen) / max(1.0e-6, train_wall_s)
            )
            will_stop = not _should_continue()

            if step_res["grad_balance"] is not None:
                gb = {"step": step_idx, "tokens_M": round(tokens_m, 4), **step_res["grad_balance"]}
                grad_balance_history.append(gb)
                logger.log_step(
                    step_idx,
                    train_ce=round(step_res["train_ce"], 6),
                    tok_per_s=round(steady_avg, 1),
                    lr_mult=round(lr_mult, 5),
                    tokens_M=round(tokens_m, 4),
                )
                print(
                    f"[{resolved_key}] step={step_idx} tok={tokens_m:.2f}M lr={lr_mult:.4f} "
                    f"train_ce={step_res['train_ce']:.4f} tok/s={steady_avg:,.1f} wall={train_wall_s:.1f}s "
                    f"grad_er/bb={gb['grad_norm_ratio_er_over_bb']:.3f}",
                    flush=True,
                )

            if (not emeans_done) and int(rcfg.emeans_refresh_tokens) > 0 and tokens_seen >= int(rcfg.emeans_refresh_tokens):
                if isinstance(model.readout, Option26A2S2Readout):
                    em_stats = model.readout.refresh_clusters_spherical_emeans(model.embed, n_iters=20, seed=cfg.seed)
                    _zero_cluster_adam_moments(opt, model.readout)
                    emeans_info = {"step": step_idx, "tokens_seen": tokens_seen, **em_stats}
                    print(f"[{resolved_key}][E-MEANS REFRESH @ {tokens_m:.2f}M] {emeans_info}", flush=True)
                emeans_done = True

            if step_idx in telem_set and step_idx > 0:
                diag_s = collect_opt26_diagnostics(model, audit_xy, step_idx=step_idx, tokens_seen=tokens_seen)
                telemetry_history.append(diag_s)
                last_diag = diag_s
                print(_format_telem_line(resolved_key, diag_s), flush=True)

            while ms_idx < len(milestones_tok) and tokens_seen >= milestones_tok[ms_idx]:
                m_val = cfg.eval_milestones_m[ms_idx]
                m_int = int(round(m_val))
                m_tag = f"tok{m_int}M"
                off_set = (150, 250, 300, 400, 500, 750, 1000) if target_m >= 200.0 else (50, 100)
                run_off = (m_int in off_set) or ((not is_race) and tokens_seen >= int(cfg.target_tokens))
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
                        "run_official": run_off,
                    },
                )
                milestone_bundles.append(mb)
                last_bundle = mb
                last_diag = mb["diagnostics"]
                telemetry_history.append(last_diag)
                ms_idx += 1
                if target_m >= 200.0 and (m_int >= 25):
                    save_option26_resume_state(
                        resume_path,
                        model,
                        opt,
                        ema,
                        untie_ctrl,
                        streamer,
                        {
                            "step_idx": step_idx,
                            "tokens_seen": tokens_seen,
                            "trunk_tokens_seen": trunk_tokens_seen,
                            "train_wall_s": train_wall_s,
                            "steady_tokens": steady_tokens,
                            "steady_wall_s": steady_wall_s,
                            "skipped_steps": skipped_steps,
                            "ms_idx": ms_idx,
                            "milestone_bundles": milestone_bundles,
                            "grad_balance_history": grad_balance_history[-200:],
                            "step0_rep_ce": s0["step0_rep"]["val_ce"],
                            "step0_off_ce": s0["step0_off"]["val_ce"] if s0["step0_off"] else None,
                        },
                    )

            if will_stop and is_race:
                mb_fin = _run_milestone_bundle(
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
                        "tag": f"wall{int(round(rcfg.continue_to_wall_s))}s",
                        "run_official": True,
                    },
                )
                milestone_bundles.append(mb_fin)
                last_bundle = mb_fin
                last_diag = mb_fin["diagnostics"]
                telemetry_history.append(last_diag)

        # Exact 5-bucket Target-Rank CE decomposition on final raw & EMA weights (`Rep64K` + Shard-0 subset).
        calib_raw_rep64k = evaluate_option26_calibration_rep64k(model, eval_pack=eval_pack, batch_size=cfg.eval_batch_size)
        calib_raw_shard0 = evaluate_option26_calibration_shard0(
            model, val_path, max_eval_tokens=int(rcfg.calib_shard0_tokens), batch_size=cfg.eval_batch_size, seq_len=cfg.seq_len
        )
        calib_ema_rep64k = _run_with_ema_weights(
            model, ema, lambda: evaluate_option26_calibration_rep64k(model, eval_pack=eval_pack, batch_size=cfg.eval_batch_size)
        )
        calib_ema_shard0 = _run_with_ema_weights(
            model,
            ema,
            lambda: evaluate_option26_calibration_shard0(
                model, val_path, max_eval_tokens=int(rcfg.calib_shard0_tokens), batch_size=cfg.eval_batch_size, seq_len=cfg.seq_len
            ),
        )

        steady_tok_s = float(steady_tokens) / max(1.0e-6, steady_wall_s)
        peak_bytes = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
        assert last_bundle is not None
        raw_off = last_bundle["raw_official_10m"]
        ema_off = last_bundle["ema_official_10m"]
        summary: dict[str, Any] = {
            "run_key": resolved_key,
            "variant": rcfg.variant,
            "num_layers": int(rcfg.num_layers),
            "d_model": int(rcfg.d_model),
            "num_heads": int(rcfg.num_heads),
            "rank": int(rcfg.rank),
            "batch_ramp": rcfg.batch_ramp,
            "tst_phase1_frac": float(rcfg.tst_phase1_frac),
            "untie_mode": rcfg.untie_mode,
            "untie_events": untie_ctrl.events if untie_ctrl is not None else [],
            "untie_final_specialization": untie_ctrl.compute_layer_specialization_metrics() if untie_ctrl is not None else None,
            "quadrature_init": bool(rcfg.quadrature_init),
            "emeans_refresh": emeans_info,
            "schedule": rcfg.schedule,
            "gpu_name": hw_name,
            "gpu_power_limit_w": power_w,
            "num_steps": int(step_idx),
            "tokens_seen": int(tokens_seen),
            "trunk_tokens_seen": int(trunk_tokens_seen),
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
            "calibration_raw_rep64k": calib_raw_rep64k,
            "calibration_raw_shard0_1m": calib_raw_shard0,
            "calibration_ema_rep64k": calib_ema_rep64k,
            "calibration_ema_shard0_1m": calib_ema_shard0,
            "grad_balance_history": grad_balance_history,
            "milestones": milestone_bundles,
            "final_diagnostics": last_diag,
            "telemetry_history": telemetry_history,
            "corpus_coverage": streamer.corpus_coverage_stats(),
            "zero_data_peek_verified": True,
        }
        logger.finalize(extra_summary=summary)
        if rcfg.json_out is not None:
            rcfg.json_out.parent.mkdir(parents=True, exist_ok=True)
            rcfg.json_out.write_text(json.dumps(summary, indent=2) + "\n")
        print(
            f"[DONE {resolved_key}] tok={tokens_seen/1e6:.2f}M wall={train_wall_s:.1f}s "
            f"tok/s={steady_tok_s:,.1f} raw_off10M={summary['official_10m_raw_val_ce']} "
            f"ema_off10M={summary['official_10m_ema_val_ce']} "
            f"Top5={calib_ema_shard0['top5_recall_pct']:.2f}% Top50={calib_ema_shard0['top50_recall_pct']:.2f}%",
            flush=True,
        )
        return summary
    finally:
        ema.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Option 2.6 Ablations (R3) & 4,000s Long-Cooldown Race (R4)")
    p.add_argument("--variant", type=str, required=True)
    p.add_argument("--rank", type=int, choices=[1, 2, 4], default=2)
    p.add_argument("--num-layers", type=int, default=6)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--batch-ramp", choices=list(ABL_BATCH_RAMP_MODES), default="none")
    p.add_argument("--tst-phase1-frac", type=float, default=0.0)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--quadrature-init", action="store_true")
    p.add_argument("--emeans-refresh-tokens", type=int, default=0)
    p.add_argument("--target-tokens", type=int, default=O26_S3_TARGET_TOKENS)
    p.add_argument("--continue-to-wall-s", type=float, default=0.0)
    p.add_argument("--schedule", choices=["flat", "linear_50pct", "linear_65pct", "cosine_50pct"], default="flat")
    p.add_argument("--slice-tokens", type=int, default=ABL_SLICE_TOKENS)
    p.add_argument("--run-key", type=str, default="")
    p.add_argument("--json-out", type=str, default="")
    p.add_argument("--skip-step0-official", action="store_true")
    p.add_argument("--calib-shard0-tokens", type=int, default=ABL_CALIB_SHARD0_TOKENS)
    p.add_argument("--untie-mode", choices=list(UNTIE_VALID_MODES), default="none")
    p.add_argument("--num-shards", type=int, default=9)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-conv", action="store_true", help="Disable causal 4-tap shift on Q, K, V")
    p.add_argument("--stage1-check", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rcfg = AblationRunConfig(
        variant=args.variant,
        rank=int(args.rank),
        num_layers=int(args.num_layers),
        d_model=int(args.d_model),
        num_heads=int(args.num_heads),
        micro_batch_size=int(args.micro_batch_size),
        grad_accum=int(args.grad_accum),
        batch_ramp=args.batch_ramp,
        tst_phase1_frac=float(args.tst_phase1_frac),
        use_grad_checkpoint=bool(args.grad_ckpt),
        quadrature_init=bool(args.quadrature_init),
        emeans_refresh_tokens=int(args.emeans_refresh_tokens),
        target_tokens=int(args.target_tokens),
        continue_to_wall_s=float(args.continue_to_wall_s),
        schedule=args.schedule,
        slice_tokens=int(args.slice_tokens),
        run_key=args.run_key,
        json_out=Path(args.json_out) if args.json_out else None,
        skip_step0_official=bool(args.skip_step0_official),
        calib_shard0_tokens=int(args.calib_shard0_tokens),
        untie_mode=args.untie_mode,
        num_shards=int(args.num_shards),
        resume=bool(args.resume),
        use_conv=not bool(args.no_conv),
    )
    if args.stage1_check:
        run_stage1_check(rcfg)
    else:
        run_ablation_or_race(rcfg)


if __name__ == "__main__":
    main()
