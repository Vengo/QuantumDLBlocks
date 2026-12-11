#!/usr/bin/env python3
"""Stage 3 FineWeb (`L = 4, T = 2048`) Benchmark for Option 2 Density-Matrix Highway (`EXPERIMENT_PLAN_134.md`).

When to Use This Script:
- Run after Stage 1 unit tests and Stage 2 `T = 2048` Noisy-MQAR probes (`probe_option2_stage2_mqar.py`)
  pass on the local RTX 5060 Ti 16 GB GPU.
- Executes all 6 Stage 3 configurations (`chunked_flat_born + power`, `chunked_flat_born + lindblad`,
  `coarse_born_dag + lindblad` x `hybrid`, `pure_quantum`) at `L = 4, T = 2048`:
  - Strict zero-data-peek Step-0 `Rep64K` evaluation BEFORE instantiating `BOSAlignedMultiShardStreamer`.
  - Post-Step-0 regional `torch.compile(dynamic=False)` + `use_reentrant=False` per-layer checkpointing.
  - `StiefelMuon` (`polar_express`) + zero-WD `AdamW` with WSD LR schedule and `N = 250` `coarse_born_dag`
    load-balancing refresh.
  - `Rep64K` screening at steps `0, 250, 500, 750, 1000` and Official `10,485,760`-token `FineWeb`
    Shard-0 validation (`evaluate_qubit_ensemble_shard0_validation`) at the final step.
  - Standardized logging via `ExperimentIntentSpec` & `StandardizedExperimentLogger` to
    `.cache/live_logs/<key>.log` & `_results.json`, plus combined `.cache/option2_stage3_summary.{json,md}`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch import Tensor

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
)
from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    evaluate_qubit_ensemble_rep64k,
    evaluate_qubit_ensemble_shard0_validation,
)
from qdlblocks.benchmarks.shard0_representative_slice_calibrator import (  # noqa: E402
    load_representative_shard0_64k_eval_pack,
)
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import (  # noqa: E402
    BOSAlignedMultiShardStreamer,
    FINEWEB_CACHE_DIR_900M,
)
from qdlblocks.layers.option2_density_highway import (  # noqa: E402
    OPTION2_HIGHWAY_DIM,
    ChannelOpMode,
)
from qdlblocks.layers.option2_hybrid_nonlinearities import NonlinearityMode  # noqa: E402
from qdlblocks.models.option2_density_highway_gpt import (  # noqa: E402
    OPTION2_DEFAULT_MAX_SEQ_LEN,
    OPTION2_DEFAULT_NUM_LAYERS,
    OPTION2_DEFAULT_VALID_VOCAB_SIZE,
    OPTION2_DEFAULT_VOCAB_SIZE,
    Option2DensityHighwayConfig,
    Option2DensityHighwayGPT,
    Option2OptimizerConfig,
    ReadoutKind,
    build_option2_optimizers,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_134.md §3 & SPEC.md §4 Stage 3
# ==============================================================================
STAGE3_WAVE_ID: str = "W115"
STAGE3_PLAN_ID: str = "EXPERIMENT_PLAN_134"
STAGE3_DEFAULT_STEPS: int = 1000
STAGE3_DEFAULT_MICRO_BATCH: int = 2
STAGE3_DEFAULT_GRAD_ACCUM: int = 2
STAGE3_DEFAULT_EVAL_BATCH: int = 2
STAGE3_DEFAULT_SEQ_LEN: int = OPTION2_DEFAULT_MAX_SEQ_LEN
STAGE3_DEFAULT_NUM_LAYERS: int = OPTION2_DEFAULT_NUM_LAYERS
STAGE3_DEFAULT_EVAL_EVERY: int = 250
STAGE3_DEFAULT_LOG_EVERY: int = 50
STAGE3_STEADY_WARMUP_SKIP_STEPS: int = 2
STAGE3_WSD_WARMUP_STEPS: int = 40
STAGE3_WSD_COOLDOWN_FRAC: float = 0.25
STAGE3_WSD_MIN_LR_RATIO: float = 0.05
STAGE3_GRAD_CLIP: float = 1.5
STAGE3_SPEEDRUN_DOMAIN_MIN_TOKENS_M: float = 5.0
STAGE3_SEED: int = 1337
STAGE3_SUMMARY_JSON: Path = REPO_ROOT / ".cache" / "option2_stage3_summary.json"
STAGE3_SUMMARY_MD: Path = REPO_ROOT / ".cache" / "option2_stage3_summary.md"


@dataclass(frozen=True)
class Stage3ArmSpec:
    """Single Stage 3 configuration pairing readout, channel op, and nonlinearity variant."""

    arm_id: str
    run_key: str
    readout_mode: ReadoutKind
    channel_op: ChannelOpMode
    nonlinearity_mode: NonlinearityMode


STAGE3_ALL_ARMS: tuple[Stage3ArmSpec, ...] = (
    Stage3ArmSpec(
        arm_id="a_flat_power_hybrid",
        run_key="opt2_s3_flat_power_hybrid",
        readout_mode="chunked_flat_born",
        channel_op="power",
        nonlinearity_mode="hybrid",
    ),
    Stage3ArmSpec(
        arm_id="a_flat_power_pureq",
        run_key="opt2_s3_flat_power_pureq",
        readout_mode="chunked_flat_born",
        channel_op="power",
        nonlinearity_mode="pure_quantum",
    ),
    Stage3ArmSpec(
        arm_id="b_flat_lindblad_hybrid",
        run_key="opt2_s3_flat_lindblad_hybrid",
        readout_mode="chunked_flat_born",
        channel_op="lindblad",
        nonlinearity_mode="hybrid",
    ),
    Stage3ArmSpec(
        arm_id="b_flat_lindblad_pureq",
        run_key="opt2_s3_flat_lindblad_pureq",
        readout_mode="chunked_flat_born",
        channel_op="lindblad",
        nonlinearity_mode="pure_quantum",
    ),
    Stage3ArmSpec(
        arm_id="c_dag_lindblad_hybrid",
        run_key="opt2_s3_dag_lindblad_hybrid",
        readout_mode="coarse_born_dag",
        channel_op="lindblad",
        nonlinearity_mode="hybrid",
    ),
    Stage3ArmSpec(
        arm_id="c_dag_lindblad_pureq",
        run_key="opt2_s3_dag_lindblad_pureq",
        readout_mode="coarse_born_dag",
        channel_op="lindblad",
        nonlinearity_mode="pure_quantum",
    ),
)


@dataclass(frozen=True)
class Stage3RunConfig:
    """Execution hyperparameters for Stage 3 FineWeb benchmarks (`<= 12` fields)."""

    steps: int = STAGE3_DEFAULT_STEPS
    micro_batch_size: int = STAGE3_DEFAULT_MICRO_BATCH
    grad_accum: int = STAGE3_DEFAULT_GRAD_ACCUM
    eval_batch_size: int = STAGE3_DEFAULT_EVAL_BATCH
    seq_len: int = STAGE3_DEFAULT_SEQ_LEN
    num_layers: int = STAGE3_DEFAULT_NUM_LAYERS
    eval_every: int = STAGE3_DEFAULT_EVAL_EVERY
    log_every: int = STAGE3_DEFAULT_LOG_EVERY
    compile_blocks: bool = True
    skip_shard0_eval: bool = False
    seed: int = STAGE3_SEED
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def resolve_stage3_arms(selector: str) -> tuple[Stage3ArmSpec, ...]:
    """Filter `STAGE3_ALL_ARMS` by `'all'` or comma-separated `arm_id` / `run_key` tokens."""
    tok = selector.strip()
    if not tok or tok.lower() == "all":
        return STAGE3_ALL_ARMS
    wanted = {part.strip() for part in tok.split(",") if part.strip()}
    matched = tuple(
        arm for arm in STAGE3_ALL_ARMS if arm.arm_id in wanted or arm.run_key in wanted
    )
    if not matched:
        valid = ", ".join(arm.arm_id for arm in STAGE3_ALL_ARMS)
        raise ValueError(f"No Stage 3 arms matched {selector!r}; valid arm_ids: {valid}")
    return matched


def discover_fineweb_train_shards(cache_dir: Path = FINEWEB_CACHE_DIR_900M) -> tuple[Path, ...]:
    """Discover cached `fineweb_train_*.bin` shards without opening them at Step 0."""
    shards = tuple(sorted(cache_dir.glob("fineweb_train_*.bin")))
    if not shards:
        raise FileNotFoundError(f"No fineweb_train_*.bin shards found in {cache_dir}")
    return shards


def compute_wsd_lr_multiplier(step: int, total_steps: int) -> float:
    """Compute linear-warmup / stable / linear-cooldown WSD LR multiplier in `[min_lr, 1.0]`."""
    tot = max(1, int(total_steps))
    warmup = min(STAGE3_WSD_WARMUP_STEPS, max(1, tot // 10))
    if step <= warmup:
        return max(STAGE3_WSD_MIN_LR_RATIO, float(step) / float(warmup))
    cd_steps = max(1, int(round(float(tot) * STAGE3_WSD_COOLDOWN_FRAC)))
    cd_start = max(warmup, tot - cd_steps)
    if step <= cd_start:
        return 1.0
    frac = min(1.0, float(step - cd_start) / float(max(1, tot - cd_start)))
    return max(STAGE3_WSD_MIN_LR_RATIO, 1.0 - frac * (1.0 - STAGE3_WSD_MIN_LR_RATIO))


def count_option2_params(model: Option2DensityHighwayGPT) -> tuple[float, float]:
    """Return `(total_params_M, active_dense_params_M)` excluding sparse vocab tables."""
    sparse_names = ("embed.psi_re", "embed.psi_im", "embed.w_mix_raw", "readout.povm_theta")
    total = 0
    active = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total += n
        if name not in sparse_names:
            active += n
    return round(float(total) / 1.0e6, 4), round(float(active) / 1.0e6, 4)


def _apply_lr_multiplier(
    muon_opt: torch.optim.Optimizer,
    adam_opt: torch.optim.Optimizer,
    base_muon_lrs: list[float],
    base_adam_lrs: list[float],
    mult: float,
) -> None:
    for pg, base_lr in zip(muon_opt.param_groups, base_muon_lrs):
        pg["lr"] = base_lr * mult
    for pg, base_lr in zip(adam_opt.param_groups, base_adam_lrs):
        pg["lr"] = base_lr * mult


@torch.no_grad()
def collect_option2_diagnostics(
    model: Option2DensityHighwayGPT,
    audit_x: Tensor,
    audit_y: Tensor,
) -> dict[str, Any]:
    """Collect per-layer purity, effective rank, attention `tau_h` range, & coarse-DAG stats."""
    was_train = bool(model.training)
    model.eval()
    try:
        layer_rows = model.get_layer_purity_and_eff_rank(audit_x)
        tau_stats = model.get_attention_tau_range()
        dag_stats = model.get_coarse_dag_stats(audit_x, audit_y)
        readout_scale = float(
            model.strategy.effective_readout_scale(model.readout._active_scale_param().detach()).item()  # type: ignore[operator]
        )
    finally:
        if was_train:
            model.train()

    purities = {row["layer_name"]: round(float(row["mean_purity"]), 6) for row in layer_rows}
    ranks_inv = {row["layer_name"]: round(float(row["eff_rank_inv_purity"]), 4) for row in layer_rows}
    ranks_vn = {row["layer_name"]: round(float(row["eff_rank_vn"]), 4) for row in layer_rows}
    final_row = layer_rows[-1]
    return {
        "layer_rows": layer_rows,
        "layer_purities": purities,
        "layer_eff_ranks_inv": ranks_inv,
        "layer_eff_ranks_vn": ranks_vn,
        "final_mean_purity": round(float(final_row["mean_purity"]), 6),
        "final_eff_rank_inv": round(float(final_row["eff_rank_inv_purity"]), 4),
        "final_eff_rank_vn": round(float(final_row["eff_rank_vn"]), 4),
        "tau_range": tau_stats,
        "coarse_dag": dag_stats,
        "readout_scale": round(readout_scale, 4),
    }


def _run_checkpoint_rep64k_and_log(
    model: Option2DensityHighwayGPT,
    logger: StandardizedExperimentLogger,
    eval_pack: tuple[Tensor, Tensor],
    audit_xy: tuple[Tensor, Tensor],
    step: int,
    tokens_m: float,
    tok_per_s: float,
    cfg: Stage3RunConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run `Rep64K` screening + Option 2 diagnostics and emit `StandardizedExperimentLogger.log_eval`."""
    rep_res = evaluate_qubit_ensemble_rep64k(
        model,
        eval_pack=eval_pack,
        seq_len=cfg.seq_len,
        batch_size=cfg.eval_batch_size,
    )
    diag = collect_option2_diagnostics(model, audit_xy[0], audit_xy[1])
    payload: dict[str, Any] = {
        **rep_res,
        "tokens_M": round(float(tokens_m), 4),
        "tok_per_s": round(float(tok_per_s), 1),
        "sharp_eff_rank": diag["final_eff_rank_vn"],
        "diffuse_eff_rank": diag["final_eff_rank_inv"],
        "povm_beta": diag["readout_scale"],
        "mean_purity_final": diag["final_mean_purity"],
        "layer_purities": diag["layer_purities"],
        "layer_eff_ranks_inv": diag["layer_eff_ranks_inv"],
        "layer_eff_ranks_vn": diag["layer_eff_ranks_vn"],
        "tau_range": diag["tau_range"],
        "coarse_dag": diag["coarse_dag"],
        "eval_scope": "screening_65k",
    }
    logger.log_eval(step, payload)
    return rep_res, diag


def _extract_layer_purity_by_idx(layer_rows: list[dict[str, Any]], idx: int) -> float:
    """Extract `mean_purity` for trunk layer `idx` (`layer_{idx}_*`)."""
    prefix = f"layer_{idx}_"
    for row in layer_rows:
        if str(row["layer_name"]).startswith(prefix):
            return float(row["mean_purity"])
    return 0.0


def run_single_stage3_arm(
    arm: Stage3ArmSpec,
    cfg: Stage3RunConfig,
    eval_pack: tuple[Tensor, Tensor],
    val_path: Path,
) -> dict[str, Any]:
    """Execute one Stage 3 FineWeb run with strict zero-data-peek Step-0 legality."""
    torch.manual_seed(int(cfg.seed))
    dev = torch.device(cfg.device)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(cfg.seed))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    model_cfg = Option2DensityHighwayConfig(
        vocab_size=OPTION2_DEFAULT_VOCAB_SIZE,
        valid_vocab_size=OPTION2_DEFAULT_VALID_VOCAB_SIZE,
        num_layers=int(cfg.num_layers),
        max_seq_len=int(cfg.seq_len),
        nonlinearity_mode=arm.nonlinearity_mode,
        channel_op=arm.channel_op,
        readout_mode=arm.readout_mode,
        use_grad_checkpoint=True,
    )
    model = Option2DensityHighwayGPT(model_cfg).to(dev)
    muon_opt, adam_opt = build_option2_optimizers(model, Option2OptimizerConfig())
    base_muon_lrs = [float(pg["lr"]) for pg in muon_opt.param_groups]
    base_adam_lrs = [float(pg["lr"]) for pg in adam_opt.param_groups]
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    eff_batch_seqs = int(cfg.micro_batch_size) * int(cfg.grad_accum)
    eff_batch_tokens = eff_batch_seqs * int(cfg.seq_len)
    target_tokens_m = round(float(cfg.steps * eff_batch_tokens) / 1.0e6, 4)
    total_params_m, active_params_m = count_option2_params(model)
    task_domain = (
        "fineweb_speedrun" if target_tokens_m >= STAGE3_SPEEDRUN_DOMAIN_MIN_TOKENS_M else "micro_verification"
    )
    hw_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    intent = ExperimentIntentSpec(
        run_key=arm.run_key,
        wave_id=STAGE3_WAVE_ID,
        plan_id=STAGE3_PLAN_ID,
        task_domain=task_domain,
        hypothesis_intent=(
            f"Option 2 Stage 3 FineWeb L={cfg.num_layers} T={cfg.seq_len}: "
            f"readout={arm.readout_mode}, channel={arm.channel_op}, mode={arm.nonlinearity_mode}."
        ),
        architecture_summary=(
            f"Option2DensityHighway(8x16, L={cfg.num_layers}, {arm.readout_mode}, "
            f"{arm.channel_op}, {arm.nonlinearity_mode})"
        ),
        hardware_budget=hw_name,
        arch_family="option2_density_highway",
        batch_size=eff_batch_seqs,
        seq_len=int(cfg.seq_len),
        total_steps=int(cfg.steps),
        target_tokens_M=target_tokens_m,
        params_M=total_params_m,
        active_dense_params_M=active_params_m,
        embed_dim=OPTION2_HIGHWAY_DIM,
        num_layers=int(cfg.num_layers),
        schedule="wsd_cd25",
    )
    logger = StandardizedExperimentLogger(intent)

    audit_n = min(2, int(eval_pack[0].size(0)))
    audit_xy = (
        eval_pack[0][:audit_n, : cfg.seq_len].to(device=dev, dtype=torch.long),
        eval_pack[1][:audit_n, : cfg.seq_len].to(device=dev, dtype=torch.long),
    )

    # Phase 0: Strict zero-data-peek Step-0 Rep64K + diagnostics BEFORE opening train shards.
    step0_rep, step0_diag = _run_checkpoint_rep64k_and_log(
        model, logger, eval_pack, audit_xy, step=0, tokens_m=0.0, tok_per_s=0.0, cfg=cfg
    )
    print(
        f"[{arm.run_key}] Step 0 Rep64K CE={step0_rep['val_ce']:.4f} "
        f"purity_L3={step0_diag['final_mean_purity']:.4f}",
        flush=True,
    )

    # Phase 1: Post-Step-0 torch.compile + training shard streamer instantiation.
    if cfg.compile_blocks and dev.type == "cuda":
        model.enable_compiled_blocks(dynamic=False)
    train_shards = discover_fineweb_train_shards()
    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=train_shards,
        packing_mode="bos_aligned_100pct",
        max_streams=max(64, eff_batch_seqs),
    )

    steady_tokens = 0
    steady_wall_s = 0.0
    last_rep = step0_rep
    last_diag = step0_diag
    amp_on = dev.type == "cuda"

    for step in range(1, int(cfg.steps) + 1):
        t_step0 = time.perf_counter()
        model.train()
        model.invalidate_eval_cache()
        xb_cpu, yb_cpu, _ = streamer.sample_sequential_batch(
            step_idx=step - 1, batch_size=eff_batch_seqs, seq_len=cfg.seq_len, device=torch.device("cpu")
        )
        xb_dev = xb_cpu.to(device=dev, dtype=torch.long, non_blocking=True)
        yb_dev = yb_cpu.to(device=dev, dtype=torch.long, non_blocking=True)

        lr_mult = compute_wsd_lr_multiplier(step, cfg.steps)
        _apply_lr_multiplier(muon_opt, adam_opt, base_muon_lrs, base_adam_lrs, lr_mult)
        model.zero_grad(set_to_none=True)

        loss_accum = torch.zeros((), device=dev, dtype=torch.float32)
        mb = int(cfg.micro_batch_size)
        for ga in range(int(cfg.grad_accum)):
            s0 = ga * mb
            s1 = s0 + mb
            w_ga = 1.0 / float(cfg.grad_accum)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
                mb_loss, _ = model.forward_loss(xb_dev[s0:s1], yb_dev[s0:s1])
            (mb_loss * w_ga).backward()
            loss_accum = loss_accum + mb_loss.detach().float() * w_ga

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=STAGE3_GRAD_CLIP)
        muon_opt.step()
        adam_opt.step()
        model.maybe_refresh_coarse_dag(step)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_step = max(1.0e-6, time.perf_counter() - t_step0)
        step_tok_s = float(eff_batch_tokens) / dt_step
        if step > STAGE3_STEADY_WARMUP_SKIP_STEPS or cfg.steps <= STAGE3_STEADY_WARMUP_SKIP_STEPS:
            steady_tokens += eff_batch_tokens
            steady_wall_s += dt_step

        tokens_m = float(step * eff_batch_tokens) / 1.0e6
        if step == 1 or (step % max(1, int(cfg.log_every)) == 0) or step == cfg.steps:
            logger.log_step(
                step=step,
                train_ce=float(loss_accum.item()),
                tok_per_s=step_tok_s,
                lr_mult=lr_mult,
                tokens_M=tokens_m,
            )

        if (step % max(1, int(cfg.eval_every)) == 0) or step == cfg.steps:
            steady_avg = float(steady_tokens) / max(1.0e-6, steady_wall_s) if steady_wall_s > 0.0 else step_tok_s
            last_rep, last_diag = _run_checkpoint_rep64k_and_log(
                model, logger, eval_pack, audit_xy, step=step, tokens_m=tokens_m, tok_per_s=steady_avg, cfg=cfg
            )
            print(
                f"[{arm.run_key}] Step {step}/{cfg.steps} Rep64K CE={last_rep['val_ce']:.4f} "
                f"tok/s={steady_avg:,.1f} L3_pur={last_diag['final_mean_purity']:.4f}",
                flush=True,
            )

    steady_tok_s = float(steady_tokens) / max(1.0e-6, steady_wall_s)
    official_res: dict[str, Any] | None = None
    if not cfg.skip_shard0_eval:
        official_res = evaluate_qubit_ensemble_shard0_validation(
            model,
            val_tokens=val_path,
            batch_size=cfg.eval_batch_size,
            seq_len=cfg.seq_len,
        )
        logger.log_official_shard0(cfg.steps, {**official_res, "tokens_M": target_tokens_m})
        print(
            f"[{arm.run_key}] Official 10.49M Shard-0 CE={official_res['val_ce']:.6f} "
            f"(PPL={official_res['val_ppl']:.2f}, Top1={official_res['top1_acc']:.2f}%)",
            flush=True,
        )

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3) if dev.type == "cuda" else 0.0
    )
    extra_summary = {
        "arm_id": arm.arm_id,
        "readout_mode": arm.readout_mode,
        "channel_op": arm.channel_op,
        "nonlinearity_mode": arm.nonlinearity_mode,
        "steady_tok_per_s": round(steady_tok_s, 1),
        "peak_vram_gb": round(peak_vram_gb, 4),
        "step0_rep64k_ce": float(step0_rep["val_ce"]),
        "final_rep64k_ce": float(last_rep["val_ce"]),
        "final_rep64k_ppl": float(last_rep["val_ppl"]),
        "final_rep64k_top1": float(last_rep["top1_acc"]),
        "option2_diagnostics": last_diag,
        "zero_data_peek_verified": True,
    }
    logger.finalize(extra_summary=extra_summary)

    rows = last_diag["layer_rows"]
    return {
        "arm_id": arm.arm_id,
        "run_key": arm.run_key,
        "readout_mode": arm.readout_mode,
        "channel_op": arm.channel_op,
        "nonlinearity_mode": arm.nonlinearity_mode,
        "params_M": total_params_m,
        "active_dense_params_M": active_params_m,
        "steps": int(cfg.steps),
        "tokens_M": target_tokens_m,
        "step0_rep64k_ce": round(float(step0_rep["val_ce"]), 4),
        "rep64k_val_ce": round(float(last_rep["val_ce"]), 4),
        "official_shard0_ce": round(float(official_res["val_ce"]), 6) if official_res else None,
        "official_shard0_ppl": round(float(official_res["val_ppl"]), 2) if official_res else None,
        "official_shard0_top1_pct": round(float(official_res["top1_acc"]), 2) if official_res else None,
        "steady_tok_per_s": round(steady_tok_s, 1),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "purity_embed0": round(float(rows[0]["mean_purity"]), 4),
        "purity_L0": round(_extract_layer_purity_by_idx(rows, 0), 4),
        "purity_L1": round(_extract_layer_purity_by_idx(rows, 1), 4),
        "purity_L2": round(_extract_layer_purity_by_idx(rows, 2), 4),
        "purity_L3": round(_extract_layer_purity_by_idx(rows, 3), 4),
        "eff_rank_inv_L3": round(float(last_diag["final_eff_rank_inv"]), 2),
        "eff_rank_vn_L3": round(float(last_diag["final_eff_rank_vn"]), 2),
        "tau_min": round(float(last_diag["tau_range"]["min_tau"]), 4),
        "tau_max": round(float(last_diag["tau_range"]["max_tau"]), 4),
        "coarse_dag": last_diag["coarse_dag"],
    }


def render_stage3_summary_markdown(runs: list[dict[str, Any]], cfg: Stage3RunConfig) -> str:
    """Render combined Stage 3 FineWeb summary table in Markdown."""
    lines: list[str] = [
        "# Option 2 Stage 3 FineWeb (`L = 4, T = 2048`) Benchmark Summary",
        "",
        f"- **Steps**: `{cfg.steps}` | **Batch**: `mb={cfg.micro_batch_size} x ga={cfg.grad_accum}` "
        f"(`{cfg.micro_batch_size * cfg.grad_accum * cfg.seq_len:,}` tok/step) | "
        f"**Compile**: `{cfg.compile_blocks}` | **Shard-0 Official Eval**: `{not cfg.skip_shard0_eval}`",
        "",
        "| Run Key | Readout + Channel | Variant | Step-0 `Rep64K` | Final `Rep64K` | **Official `10.49M` CE** | `tok/s` | Peak VRAM (GB) | Purity `L0..L3` | EffRank `1/Tr` / `exp(S)` | `tau_h` `[min..max]` | Coarse-DAG Bucket `min/med/max` |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :--- |",
    ]
    for r in runs:
        off_str = f"`{r['official_shard0_ce']:.4f}`" if r["official_shard0_ce"] is not None else "`skipped`"
        pur_str = f"`{r['purity_L0']:.3f}/{r['purity_L1']:.3f}/{r['purity_L2']:.3f}/{r['purity_L3']:.3f}`"
        rank_str = f"`{r['eff_rank_inv_L3']:.2f} / {r['eff_rank_vn_L3']:.2f}`"
        tau_str = f"`{r['tau_min']:.3f}..{r['tau_max']:.3f}`"
        dag = r["coarse_dag"]
        dag_str = (
            f"`{dag['min_bucket_size']}/{dag['median_bucket_size']:.0f}/{dag['max_bucket_size']}`"
            if dag.get("enabled")
            else "`n/a`"
        )
        lines.append(
            f"| `{r['run_key']}` | `{r['readout_mode']} + {r['channel_op']}` | `{r['nonlinearity_mode']}` | "
            f"`{r['step0_rep64k_ce']:.4f}` | `{r['rep64k_val_ce']:.4f}` | {off_str} | "
            f"`{r['steady_tok_per_s']:,.1f}` | `{r['peak_vram_gb']:.2f}` | {pur_str} | "
            f"{rank_str} | {tau_str} | {dag_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser (`<= 8` args)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=str, default="all", help="Comma-separated arm_ids/run_keys or 'all'")
    parser.add_argument("--steps", type=int, default=STAGE3_DEFAULT_STEPS)
    parser.add_argument("--micro-batch-size", type=int, default=STAGE3_DEFAULT_MICRO_BATCH)
    parser.add_argument("--grad-accum", type=int, default=STAGE3_DEFAULT_GRAD_ACCUM)
    parser.add_argument("--eval-batch-size", type=int, default=STAGE3_DEFAULT_EVAL_BATCH)
    parser.add_argument("--seq-len", type=int, default=STAGE3_DEFAULT_SEQ_LEN)
    parser.add_argument("--num-layers", type=int, default=STAGE3_DEFAULT_NUM_LAYERS)
    parser.add_argument("--eval-every", type=int, default=STAGE3_DEFAULT_EVAL_EVERY)
    parser.add_argument("--log-every", type=int, default=STAGE3_DEFAULT_LOG_EVERY)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--skip-shard0-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=STAGE3_SEED)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--summary-json", type=str, default=str(STAGE3_SUMMARY_JSON))
    parser.add_argument("--summary-md", type=str, default=str(STAGE3_SUMMARY_MD))
    return parser


def main() -> None:
    """Execute Stage 3 Option 2 FineWeb benchmark sweep and emit JSON + Markdown summaries."""
    args = build_arg_parser().parse_args()
    arms = resolve_stage3_arms(str(args.configs))
    cfg = Stage3RunConfig(
        steps=int(args.steps),
        micro_batch_size=int(args.micro_batch_size),
        grad_accum=int(args.grad_accum),
        eval_batch_size=int(args.eval_batch_size),
        seq_len=int(args.seq_len),
        num_layers=int(args.num_layers),
        eval_every=int(args.eval_every),
        log_every=int(args.log_every),
        compile_blocks=not bool(args.no_compile),
        skip_shard0_eval=bool(args.skip_shard0_eval),
        seed=int(args.seed),
        device=str(args.device),
    )

    val_path = DEFAULT_FINEWEB_VAL_PATH
    eval_pack = load_representative_shard0_64k_eval_pack(seq_len=cfg.seq_len, cache_dir=val_path.parent)

    results: list[dict[str, Any]] = []
    for arm in arms:
        res = run_single_stage3_arm(arm, cfg, eval_pack, val_path)
        results.append(res)

    md_text = render_stage3_summary_markdown(results, cfg)
    summary_payload = {
        "stage": "option2_stage3_fineweb",
        "wave_id": STAGE3_WAVE_ID,
        "plan_id": STAGE3_PLAN_ID,
        "config": asdict(cfg),
        "runs": results,
    }
    json_out = Path(args.summary_json)
    md_out = Path(args.summary_md)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    md_out.write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)


if __name__ == "__main__":
    main()
