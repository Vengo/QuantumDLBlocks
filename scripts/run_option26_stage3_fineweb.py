#!/usr/bin/env python3
"""Stage 3 FineWeb (`50M`-Token & Matched Wall-Clock, `T = 2048`) Runner for Option 2.6 (M5).

When to Use This Script:
- Execute matched-budget `50M`-token and optional `~4,000s` wall-clock Official `FineWeb`
  (`kjj0/fineweb10B-gpt2`, `V = 50,257`) runs for `Option26HighwayGPT` (`L=6, D=512, H=8, r=2|4`,
  `[K, K, K, A, K, A]`, `use_grad_checkpoint=False` default) sequentially on GPU 1:
  - Arm 1 (Primary): `--mode pure_quantum --readout-type chunked_flat_born`
  - Arm 2 (Diagnostic A/B): `--readout-type bach_hermitian` or `--mode hybrid`
- Enforces strict Step-0 `_TrainingShardReadSpy` zero-data-peek legality on `Rep64K` and Official
  `10.49M` Shard-0, `2%` linear warmup (`0.05 -> 1.0`) + `1.0` no-decay plateau, `Wave110CudaAsyncManifoldEma`
  (`16.78M` horizon / `2.10M` update) with `invalidate_eval_cache()` hygiene, per-layer `EffRank`
  (`L0..L5`) + `S_tilde` / sparsity / `tau_h` / `beta_h` telemetry, `FlopCounterMode` executed MFU
  (`71.0 TF` RTX 3090), and `G5`/`G6`-compliant logger outputs (`"num_steps"`, never `"steps"`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields as dataclass_fields
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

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
    DEFAULT_SHARD0_VAL_TOKENS,
    evaluate_qubit_ensemble_rep64k,
    evaluate_qubit_ensemble_shard0_validation,
)
from qdlblocks.benchmarks.roofline_h100_projector import measure_model_step_flops  # noqa: E402
from qdlblocks.benchmarks.shard0_representative_slice_calibrator import (  # noqa: E402
    load_representative_shard0_64k_eval_pack,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks.layers.option26_highway import Option26AsymmetricBlock  # noqa: E402
from qdlblocks.layers.option26_hybrid_nonlinearities import HybridAttnMode, NonlinearityMode  # noqa: E402
from qdlblocks.models.option26_highway_gpt import (  # noqa: E402
    OPTION26_DEFAULT_ADAM_BODY_LR,
    OPTION26_DEFAULT_ADAM_EMBED_LR,
    OPTION26_DEFAULT_ADAM_READOUT_LR,
    OPTION26_DEFAULT_ADAM_TAU_LR,
    OPTION26_DEFAULT_BOS_TOKEN_ID,
    OPTION26_DEFAULT_GRAD_CLIP,
    OPTION26_DEFAULT_MAX_SEQ_LEN,
    OPTION26_DEFAULT_MUON_LR,
    OPTION26_DEFAULT_NUM_LAYERS,
    OPTION26_DEFAULT_VALID_VOCAB_SIZE,
    OPTION26_DEFAULT_VOCAB_SIZE,
    Option26HighwayConfig,
    Option26HighwayGPT,
    Option26OptimizerConfig,
    Option26RiemannianOptimizer,
    ReadoutType,
    build_option26_optimizer,
    compute_option26_analytical_gf_per_tok,
)
from qdlblocks.optim.wave110_cuda_riemannian_muon import Wave110CudaAsyncManifoldEma  # noqa: E402
from scripts.run_option25_stage3_fineweb import (  # noqa: E402
    S3_GB_DIVISOR,
    S3_GIB_DIVISOR,
    S3_RTX3090_PEAK_BF16_TF,
    S3_STEADY_WARMUP_SKIP_STEPS,
    _atomic_torch_save,
    compute_warmup_stable_lr_mult,
    discover_fineweb_train_shards,
    parse_wall_clock_checkpoints,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with PROJECT_OPT26.md Feature #9 & M5 Blueprint
# ==============================================================================
O26_S3_WAVE_ID: str = "Opt26_M5"
O26_S3_PLAN_ID: str = "OPTION26_STAGE3_FINEWEB"
O26_S3_TASK_DOMAIN: str = "fineweb_speedrun"
O26_S3_TARGET_TOKENS: int = 50_000_000
O26_S3_SEQ_LEN: int = OPTION26_DEFAULT_MAX_SEQ_LEN
O26_S3_MICRO_BATCH: int = 8
O26_S3_GRAD_ACCUM: int = 1
O26_S3_EVAL_BATCH_SIZE: int = 8
O26_S3_NUM_LAYERS: int = OPTION26_DEFAULT_NUM_LAYERS
O26_S3_D_MODEL: int = 512
O26_S3_NUM_HEADS: int = 8
O26_S3_DEFAULT_RANK: int = 2
O26_S3_READOUT_SLICE_TOKENS: int = 1024
O26_S3_GRAD_CKPT_EVERY: int = 2
O26_S3_LOG_EVERY_STEPS: int = 50
O26_S3_NUM_SHARDS_DEFAULT: int = 9
O26_S3_SEED: int = 1337
O26_S3_EVAL_MILESTONES_DEFAULT: tuple[float, ...] = (5.0, 10.0, 20.0, 30.0, 40.0, 50.0)
O26_S3_TELEM_STEPS_DEFAULT: tuple[int, ...] = (0, 100, 500, 1000)
O26_S3_TELEM_QUERY_CHUNK: int = 256
O26_S3_CKPT_DIR_DEFAULT: Path = REPO_ROOT / ".cache" / "checkpoints" / "option26_stage3"
O26_S3_RTX3090_PEAK_TF: float = S3_RTX3090_PEAK_BF16_TF
O26_S3_EMA_HORIZON: int = 16_777_216
O26_S3_EMA_UPDATE: int = 2_097_152
O26_S3_DEFAULT_WALL_CKPT_S: float = 4000.0


@dataclass(frozen=True)
class Stage3Opt26Config:
    """Validated execution configuration for Option 2.6 Stage 3 FineWeb evaluation."""

    readout_type: ReadoutType = "chunked_flat_born"
    mode: NonlinearityMode = "pure_quantum"
    hybrid_attn_mode: HybridAttnMode = "relu_sq"
    attn_ramp_power: int = 2
    d_model: int = O26_S3_D_MODEL
    num_heads: int = O26_S3_NUM_HEADS
    rank: int = O26_S3_DEFAULT_RANK
    use_conv: bool = True
    use_grad_checkpoint: bool = False
    grad_checkpoint_every: int = O26_S3_GRAD_CKPT_EVERY
    selective_highway_ckpt: bool = False
    readout_slice_tokens: int = O26_S3_READOUT_SLICE_TOKENS
    target_tokens: int = O26_S3_TARGET_TOKENS
    micro_batch_size: int = O26_S3_MICRO_BATCH
    grad_accum: int = O26_S3_GRAD_ACCUM
    eval_batch_size: int = O26_S3_EVAL_BATCH_SIZE
    seq_len: int = O26_S3_SEQ_LEN
    eval_milestones_m: tuple[float, ...] = O26_S3_EVAL_MILESTONES_DEFAULT
    telemetry_steps: tuple[int, ...] = O26_S3_TELEM_STEPS_DEFAULT
    wall_clock_checkpoints: tuple[float, ...] = ()
    continue_to_wall_s: float = 0.0
    max_wall_s: float = 0.0
    max_steps: int = 0
    log_every: int = O26_S3_LOG_EVERY_STEPS
    num_shards: int = O26_S3_NUM_SHARDS_DEFAULT
    ema_horizon_tokens: int = O26_S3_EMA_HORIZON
    ema_update_tokens: int = O26_S3_EMA_UPDATE
    muon_lr: float = OPTION26_DEFAULT_MUON_LR
    adam_body_lr: float = OPTION26_DEFAULT_ADAM_BODY_LR
    adam_tau_lr: float = OPTION26_DEFAULT_ADAM_TAU_LR
    adam_embed_lr: float = OPTION26_DEFAULT_ADAM_EMBED_LR
    adam_readout_lr: float = OPTION26_DEFAULT_ADAM_READOUT_LR
    compile_blocks: bool = True
    step0_official_10m: bool = True
    skip_official_10m: bool = False
    official_eval_max_tokens: int = DEFAULT_SHARD0_VAL_TOKENS
    rep64k_max_seqs: int = 0
    run_flop_counter: bool = True
    seed: int = O26_S3_SEED
    run_key: str = ""
    ckpt_dir: Path = O26_S3_CKPT_DIR_DEFAULT
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self) -> None:
        if self.readout_type not in ("chunked_flat_born", "bach_hermitian"):
            raise ValueError(f"Unsupported readout_type={self.readout_type!r}")
        if self.mode not in ("pure_quantum", "hybrid"):
            raise ValueError(f"Unsupported mode={self.mode!r}")
        if self.hybrid_attn_mode not in ("relu_sq", "boltzmann_softmax"):
            raise ValueError(f"Unsupported hybrid_attn_mode={self.hybrid_attn_mode!r}")
        if int(self.attn_ramp_power) not in (2, 3):
            raise ValueError(f"Unsupported attn_ramp_power={self.attn_ramp_power}")
        if int(self.rank) not in (1, 2, 4):
            raise ValueError(f"rank must be in (1, 2, 4), got {self.rank}")
        if int(self.micro_batch_size) < 1 or int(self.grad_accum) < 1 or int(self.eval_batch_size) < 1:
            raise ValueError("micro_batch_size, grad_accum, and eval_batch_size must be >= 1")
        if int(self.seq_len) < 16 or int(self.target_tokens) < 1:
            raise ValueError("seq_len must be >= 16 and target_tokens >= 1")

    def eff_batch_seqs(self) -> int:
        return int(self.micro_batch_size) * int(self.grad_accum)

    def eff_batch_tokens(self) -> int:
        return self.eff_batch_seqs() * int(self.seq_len)

    def total_steps(self) -> int:
        return max(1, int(math.ceil(float(self.target_tokens) / float(self.eff_batch_tokens()))))

    def warmup_steps(self) -> int:
        return max(1, int(round(0.02 * float(self.total_steps()))))

    def resolved_run_key(self) -> str:
        if str(self.run_key).strip():
            return str(self.run_key).strip()
        ro_tag = "born" if self.readout_type == "chunked_flat_born" else "bach"
        if self.mode == "pure_quantum":
            mode_tag = f"pureq_p{int(self.attn_ramp_power)}" if int(self.attn_ramp_power) != 2 else "pureq"
        else:
            mode_tag = f"hybrid_{self.hybrid_attn_mode}"
        return f"op26_s3_r{self.rank}_{ro_tag}_{mode_tag}_50m"


def parse_milestones_m(spec: str) -> tuple[float, ...]:
    """Parse comma-separated million-token milestones into sorted positive floats."""
    vals = {float(s.strip().rstrip("mM")) for s in str(spec).split(",") if s.strip().rstrip("mM")}
    return tuple(sorted(v for v in vals if v > 0.0))


def parse_telemetry_steps(spec: str) -> tuple[int, ...]:
    """Parse comma-separated step numbers into sorted non-negative ints."""
    vals = {int(s.strip()) for s in str(spec).split(",") if s.strip()}
    return tuple(sorted(v for v in vals if v >= 0))


def build_opt26_model_cfg(cfg: Stage3Opt26Config) -> Option26HighwayConfig:
    """Construct `Option26HighwayConfig` from `Stage3Opt26Config`."""
    return Option26HighwayConfig(
        vocab_size=OPTION26_DEFAULT_VOCAB_SIZE,
        valid_vocab_size=OPTION26_DEFAULT_VALID_VOCAB_SIZE,
        bos_token_id=OPTION26_DEFAULT_BOS_TOKEN_ID,
        num_layers=O26_S3_NUM_LAYERS,
        d_model=int(cfg.d_model),
        num_heads=int(cfg.num_heads),
        rank=int(cfg.rank),
        max_seq_len=int(cfg.seq_len),
        mode=cfg.mode,
        hybrid_attn_mode=cfg.hybrid_attn_mode,
        attn_ramp_power=int(cfg.attn_ramp_power),
        use_conv=bool(cfg.use_conv),
        readout_type=cfg.readout_type,
        readout_slice_tokens=int(cfg.readout_slice_tokens),
        use_grad_checkpoint=bool(cfg.use_grad_checkpoint),
        grad_checkpoint_every=int(cfg.grad_checkpoint_every),
        selective_highway_ckpt=bool(cfg.selective_highway_ckpt),
    )


def _run_with_ema_weights(
    model: Option26HighwayGPT,
    ema: Wave110CudaAsyncManifoldEma,
    fn: Callable[[], Any],
) -> Any:
    """Temporarily load manifold-projected EMA weights, flush eval cache before/after, and restore."""
    if (not ema.initialized) or ema.pending_tokens > 0:
        ema.maybe_update(model, 0, force=True)
    ema_sd = ema.export_state_dict()
    param_map = dict(model.named_parameters())
    live_cpu: dict[str, Tensor] = {}
    try:
        with torch.no_grad():
            for k, v_ema in ema_sd.items():
                if k in param_map:
                    p = param_map[k]
                    live_cpu[k] = p.data.detach().cpu().clone()
                    p.data.copy_(v_ema.to(device=p.device, dtype=p.dtype))
        model.invalidate_eval_cache()
        return fn()
    finally:
        with torch.no_grad():
            for k, v_live in live_cpu.items():
                p = param_map[k]
                p.data.copy_(v_live.to(device=p.device, dtype=p.dtype))
        model.invalidate_eval_cache()


@torch.no_grad()
def collect_opt26_diagnostics(
    model: Option26HighwayGPT,
    audit_xy: tuple[Tensor, Tensor],
    step_idx: int,
    tokens_seen: int,
) -> dict[str, Any]:
    """Collect per-layer `EffRank` (`L0..L5`), `S_tilde`/sparsity, `tau_h`/`beta_h`, and residual scales."""
    was_train = bool(model.training)
    model.eval()
    try:
        rows = model.get_layer_purity_and_eff_rank(audit_xy[0])
        tb_range = model.get_attention_tau_and_beta_range()
        attn_telem = model.collect_attention_telemetry(audit_xy[0], query_chunk_size=O26_S3_TELEM_QUERY_CHUNK)
        resid_scales: dict[str, dict[str, float]] = {}
        for i, blk in enumerate(model.blocks):
            assert isinstance(blk, Option26AsymmetricBlock)
            resid_scales[f"layer_{i}_{blk.layer_kind}"] = {
                "mixer_scale_mean": round(float(blk.mixer_scale.detach().float().mean().item()), 5),
                "mlp_scale_mean": round(float(blk.mlp_scale.detach().float().mean().item()), 5),
            }
    finally:
        if was_train:
            model.train()

    fin = rows[-1]
    return {
        "step": int(step_idx),
        "tokens_M": round(float(tokens_seen) / 1.0e6, 4),
        "layer_purities": {r["layer_name"]: round(float(r["mean_purity"]), 6) for r in rows},
        "layer_eff_ranks_inv": {r["layer_name"]: round(float(r["eff_rank_inv_purity"]), 4) for r in rows},
        "layer_eff_ranks_vn": {r["layer_name"]: round(float(r["eff_rank_vn"]), 4) for r in rows},
        "final_mean_purity": round(float(fin["mean_purity"]), 6),
        "sharp_eff_rank": round(float(fin["eff_rank_vn"]), 4),
        "diffuse_eff_rank": round(float(fin["eff_rank_inv_purity"]), 4),
        "iso_err": round(max(float(r["max_frob_err"]) for r in rows), 8),
        "tau_range": tb_range,
        "tau_beta_range": tb_range,
        "attn_telemetry": attn_telem,
        "resid_scales": resid_scales,
    }


def _eval_rep64k(
    model: Option26HighwayGPT,
    eval_pack: tuple[Tensor, Tensor],
    cfg: Stage3Opt26Config,
) -> dict[str, Any]:
    model.eval()
    model.prepare_eval_cache()
    pack = eval_pack
    if int(cfg.rep64k_max_seqs) > 0:
        n_lim = min(int(cfg.rep64k_max_seqs), int(eval_pack[0].size(0)))
        pack = (eval_pack[0][:n_lim], eval_pack[1][:n_lim])
    return evaluate_qubit_ensemble_rep64k(
        model,
        eval_pack=pack,
        seq_len=cfg.seq_len,
        batch_size=cfg.eval_batch_size,
    )


def _eval_official_10m(
    model: Option26HighwayGPT,
    val_path: Path,
    cfg: Stage3Opt26Config,
) -> dict[str, Any]:
    model.eval()
    model.prepare_eval_cache()
    return evaluate_qubit_ensemble_shard0_validation(
        model,
        val_tokens=val_path,
        max_eval_tokens=int(cfg.official_eval_max_tokens),
        batch_size=cfg.eval_batch_size,
        seq_len=cfg.seq_len,
    )


def _save_checkpoints(
    model: Option26HighwayGPT,
    ema: Wave110CudaAsyncManifoldEma,
    ckpt_path: Path,
    meta: dict[str, Any],
) -> dict[str, str]:
    arch_tag = "option26_asymmetric_highway"
    raw_blob = {
        "arch": arch_tag,
        "cfg": asdict(model.cfg),
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "meta": meta,
    }
    raw_saved = str(_atomic_torch_save(raw_blob, ckpt_path))
    ema_path = ckpt_path.with_name(f"{ckpt_path.stem}_ema{ckpt_path.suffix}")

    def _save_ema_fn() -> Path:
        ema_blob = {
            "arch": arch_tag,
            "cfg": asdict(model.cfg),
            "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "meta": {**meta, "ema": True},
        }
        return _atomic_torch_save(ema_blob, ema_path)

    ema_saved = str(_run_with_ema_weights(model, ema, _save_ema_fn))
    return {"raw_ckpt": raw_saved, "ema_ckpt": ema_saved}


def _format_telem_line(run_key: str, diag: dict[str, Any]) -> str:
    l_inv = " ".join(
        f"{k.replace('layer_', 'L').replace('_kraus', '').replace('_attn', '')}:{v:.2f}"
        for k, v in diag["layer_eff_ranks_inv"].items()
        if k.startswith("layer_")
    )
    attn_str = " ".join(
        f"{k}:s_mean={v['s_tilde_mean']:.4f}/s_max={v['s_tilde_max']:.4f}/zero={v['attn_zero_pct']:.1f}%"
        for k, v in diag["attn_telemetry"].items()
    )
    tb = diag["tau_beta_range"]
    return (
        f"[{run_key}][TELEM step={diag['step']} tok={diag['tokens_M']:.2f}M] "
        f"EffRank(inv)=[{l_inv}] tau=[{tb['min_tau']:.4f},{tb['mean_tau']:.4f},{tb['max_tau']:.4f}] "
        f"beta=[{tb['min_beta']:.3f},{tb['mean_beta']:.3f},{tb['max_beta']:.3f}] {attn_str}"
    )


def _train_one_step(
    model: Option26HighwayGPT,
    opt: Option26RiemannianOptimizer,
    ema: Wave110CudaAsyncManifoldEma,
    batch_xy: tuple[Tensor, Tensor],
    lr_mult: float,
    cfg: Stage3Opt26Config,
) -> dict[str, Any]:
    dev = torch.device(cfg.device)
    xb_dev = batch_xy[0].to(device=dev, dtype=torch.long, non_blocking=True)
    yb_dev = batch_xy[1].to(device=dev, dtype=torch.long, non_blocking=True)
    model.train()
    model.invalidate_eval_cache()
    opt.zero_grad(set_to_none=True)
    loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
    mb, ga_n = int(cfg.micro_batch_size), int(cfg.grad_accum)
    w_ga = 1.0 / float(ga_n)
    for ga in range(ga_n):
        s0, s1 = ga * mb, (ga + 1) * mb
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            mb_loss, _ = model.forward_loss(xb_dev[s0:s1], yb_dev[s0:s1])
        (mb_loss * w_ga).backward()
        loss_acc = loss_acc + mb_loss.detach().float() * w_ga
    step_res = opt.step(lr_mult=float(lr_mult))
    ema.maybe_update(model, cfg.eff_batch_tokens())
    return {"train_ce": float(loss_acc.item()), "skipped": bool(step_res.get("skipped", False))}


def _build_logger(
    cfg: Stage3Opt26Config,
    model: Option26HighwayGPT,
    dev: torch.device,
) -> tuple[StandardizedExperimentLogger, str]:
    counts = model.count_params_breakdown()
    hw_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    hw_budget = f"{hw_name} (RTX 3090 {O26_S3_RTX3090_PEAK_TF:.1f} TF)" if dev.type == "cuda" else "CPU (local)"
    intent = ExperimentIntentSpec(
        run_key=cfg.resolved_run_key(),
        wave_id=O26_S3_WAVE_ID,
        plan_id=O26_S3_PLAN_ID,
        task_domain=O26_S3_TASK_DOMAIN,
        hypothesis_intent=(
            f"Option 2.6 Stage 3 FineWeb ({cfg.mode}/{cfg.readout_type}, r={cfg.rank}, T={cfg.seq_len}): "
            "evaluate 1x-FLOP asymmetric multi-beam highway raw & EMA Val CE vs Wave 114."
        ),
        architecture_summary=(
            f"option26(6Lx512, r={cfg.rank}, mode={cfg.mode}, attn={cfg.hybrid_attn_mode}, "
            f"p={cfg.attn_ramp_power}, ro={cfg.readout_type})"
        ),
        hardware_budget=hw_budget,
        arch_family="option26_asymmetric_highway",
        batch_size=cfg.eff_batch_seqs(),
        seq_len=int(cfg.seq_len),
        total_steps=cfg.total_steps(),
        target_tokens_M=round(float(cfg.target_tokens) / 1.0e6, 4),
        params_M=round(float(counts["total_params"]) / 1.0e6, 4),
        active_dense_params_M=round(float(counts["active_trunk_params"]) / 1.0e6, 4),
        embed_dim=O26_S3_D_MODEL,
        num_layers=O26_S3_NUM_LAYERS,
        schedule="warmup_stable_nodecay",
    )
    return StandardizedExperimentLogger(intent), hw_name


def _log_rep_eval_pair(
    logger: StandardizedExperimentLogger,
    step_idx: int,
    tokens_m: float,
    steady_avg: float,
    bundle_ctx: dict[str, Any],
) -> None:
    raw_rep, ema_rep = bundle_ctx["raw_rep"], bundle_ctx["ema_rep"]
    raw_diag, ema_iso = bundle_ctx["raw_diag"], bundle_ctx["ema_iso"]
    ema_fin = bundle_ctx["ema_fin"]
    tag = bundle_ctx["tag"]
    logger.log_eval(
        step_idx,
        {
            **ema_rep,
            "tokens_M": round(tokens_m, 4),
            "tok_per_s": round(steady_avg, 1),
            "sharp_eff_rank": round(float(ema_fin["eff_rank_vn"]), 4),
            "diffuse_eff_rank": round(float(ema_fin["eff_rank_inv_purity"]), 4),
            "iso_err": ema_iso,
            "ema_val_ce": ema_rep["val_ce"],
            "eval_scope": f"screening_65k_ema_{tag}",
        },
    )
    logger.log_eval(
        step_idx,
        {
            **raw_rep,
            "tokens_M": round(tokens_m, 4),
            "tok_per_s": round(steady_avg, 1),
            "sharp_eff_rank": raw_diag["sharp_eff_rank"],
            "diffuse_eff_rank": raw_diag["diffuse_eff_rank"],
            "iso_err": raw_diag["iso_err"],
            "ema_val_ce": ema_rep["val_ce"],
            "eval_scope": "screening_65k",
        },
    )


def _run_milestone_bundle(
    model: Option26HighwayGPT,
    ema: Wave110CudaAsyncManifoldEma,
    cfg: Stage3Opt26Config,
    ctx: dict[str, Any],
) -> dict[str, Any]:
    """Save raw + EMA checkpoints, evaluate Rep64K + optional Official 10.49M, and log diagnostics."""
    tag = str(ctx["tag"])
    step_idx = int(ctx["step"])
    tokens_seen = int(ctx["tokens_seen"])
    tokens_m = float(tokens_seen) / 1.0e6
    steady_avg = float(ctx["steady_avg"])
    eval_pack, audit_xy, val_path = ctx["eval_pack"], ctx["audit_xy"], ctx["val_path"]
    logger: StandardizedExperimentLogger = ctx["logger"]
    run_official = bool(ctx["run_official"]) and (not cfg.skip_official_10m)

    ckpt_tag = str(ctx.get("ckpt_tag", "latest"))
    ckpts = _save_checkpoints(
        model,
        ema,
        cfg.ckpt_dir / f"{cfg.resolved_run_key()}_{ckpt_tag}.pt",
        {"step": step_idx, "tokens_seen": tokens_seen, "tag": tag},
    )
    raw_rep = _eval_rep64k(model, eval_pack, cfg)
    raw_diag = collect_opt26_diagnostics(model, audit_xy, step_idx=step_idx, tokens_seen=tokens_seen)
    raw_off = _eval_official_10m(model, val_path, cfg) if run_official else None

    ema_eval = _run_with_ema_weights(
        model,
        ema,
        lambda: {
            "rep64k": _eval_rep64k(model, eval_pack, cfg),
            "official_10m": _eval_official_10m(model, val_path, cfg) if run_official else None,
            "eff_rows": model.get_layer_purity_and_eff_rank(audit_xy[0]),
        },
    )
    ema_rep = ema_eval["rep64k"]
    ema_off = ema_eval["official_10m"]
    ema_fin = ema_eval["eff_rows"][-1]
    ema_iso = round(max(float(r["max_frob_err"]) for r in ema_eval["eff_rows"]), 8)

    _log_rep_eval_pair(
        logger,
        step_idx,
        tokens_m,
        steady_avg,
        {
            "tag": tag,
            "raw_rep": raw_rep,
            "ema_rep": ema_rep,
            "raw_diag": raw_diag,
            "ema_fin": ema_fin,
            "ema_iso": ema_iso,
        },
    )
    if ema_off is not None:
        logger.log_official_shard0(step_idx, {**ema_off, "tokens_M": round(tokens_m, 4), "tag": f"{tag}_ema"})
    if raw_off is not None:
        logger.log_official_shard0(step_idx, {**raw_off, "tokens_M": round(tokens_m, 4), "tag": tag})

    print(
        f"[{cfg.resolved_run_key()}][{tag}] step={step_idx} tok={tokens_m:.2f}M "
        f"Rep64K(raw/ema)={raw_rep['val_ce']:.4f}/{ema_rep['val_ce']:.4f} "
        f"Off10M(raw/ema)={raw_off['val_ce'] if raw_off else 'skip'}/{ema_off['val_ce'] if ema_off else 'skip'}",
        flush=True,
    )
    return {
        "tag": tag,
        "step": step_idx,
        "tokens_seen": tokens_seen,
        "tokens_M": round(tokens_m, 4),
        "train_wall_s": round(float(ctx["train_wall_s"]), 2),
        "ckpts": ckpts,
        "raw_rep64k": raw_rep,
        "ema_rep64k": ema_rep,
        "raw_official_10m": raw_off,
        "ema_official_10m": ema_off,
        "diagnostics": raw_diag,
    }


def _measure_executed_flops_after_cleanup(
    m_cfg: Option26HighwayConfig,
    seq_len: int,
    dev: torch.device,
) -> dict[str, Any]:
    """Measure executed `FlopCounterMode` FLOPs/tok after freeing training state."""
    model = Option26HighwayGPT(m_cfg).to(dev)
    model.train()
    counts = model.count_params_breakdown()
    tot_f, fwd_f, bwd_f, src = measure_model_step_flops(
        model,
        active_dense_params=counts["active_trunk_params"],
        seq_len=int(seq_len),
        batch_tokens=int(seq_len),
        vocab_size=int(m_cfg.valid_vocab_size),
    )
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "flop_counter_gf_per_tok": round(tot_f / float(seq_len) / 1.0e9, 6),
        "flop_counter_fwd_gf_per_tok": round(fwd_f / float(seq_len) / 1.0e9, 6),
        "flop_counter_bwd_gf_per_tok": round(bwd_f / float(seq_len) / 1.0e9, 6),
        "flop_counter_source": src,
    }


def _run_step0_under_spy(
    model: Option26HighwayGPT,
    cfg: Stage3Opt26Config,
    val_path: Path,
    dev: torch.device,
    logger: StandardizedExperimentLogger,
) -> dict[str, Any]:
    """Execute Step-0 evaluations strictly inside `_TrainingShardReadSpy`."""
    run_key = cfg.resolved_run_key()
    with _TrainingShardReadSpy() as spy:
        eval_pack = load_representative_shard0_64k_eval_pack(seq_len=cfg.seq_len, cache_dir=val_path.parent)
        audit_n = min(2, int(eval_pack[0].size(0)))
        audit_xy = (
            eval_pack[0][:audit_n, : cfg.seq_len].to(device=dev, dtype=torch.long),
            eval_pack[1][:audit_n, : cfg.seq_len].to(device=dev, dtype=torch.long),
        )
        step0_rep = _eval_rep64k(model, eval_pack, cfg)
        step0_diag = collect_opt26_diagnostics(model, audit_xy, step_idx=0, tokens_seen=0)
        logger.log_eval(
            0,
            {
                **step0_rep,
                "tokens_M": 0.0,
                "tok_per_s": 0.0,
                "sharp_eff_rank": step0_diag["sharp_eff_rank"],
                "diffuse_eff_rank": step0_diag["diffuse_eff_rank"],
                "iso_err": step0_diag["iso_err"],
                "eval_scope": "screening_65k",
            },
        )
        if cfg.compile_blocks and dev.type == "cuda":
            model.enable_compiled_blocks(dynamic=False)
        step0_off = None
        if cfg.step0_official_10m and (not cfg.skip_official_10m):
            step0_off = _eval_official_10m(model, val_path, cfg)
            logger.log_official_shard0(0, {**step0_off, "tokens_M": 0.0, "tag": "step0"})
    if spy.violations:
        raise RuntimeError(f"Step-0 training-shard read violations detected: {spy.violations}")
    print(
        f"[{run_key}] Step 0 Rep64K={step0_rep['val_ce']:.4f} "
        f"Off10M={step0_off['val_ce'] if step0_off else 'skip'} spy_violations=0",
        flush=True,
    )
    print(_format_telem_line(run_key, step0_diag), flush=True)
    return {"eval_pack": eval_pack, "audit_xy": audit_xy, "step0_rep": step0_rep, "step0_off": step0_off, "step0_diag": step0_diag}


def _should_stop_loop(
    cfg: Stage3Opt26Config,
    step_idx: int,
    tokens_seen: int,
    train_wall_s: float,
) -> bool:
    if int(cfg.max_steps) > 0 and step_idx >= int(cfg.max_steps):
        return True
    if float(cfg.max_wall_s) > 0.0 and train_wall_s >= float(cfg.max_wall_s):
        return True
    done_tok = tokens_seen >= int(cfg.target_tokens)
    done_wall = (float(cfg.continue_to_wall_s) <= 0.0) or (train_wall_s >= float(cfg.continue_to_wall_s))
    return done_tok and done_wall


def run_stage3_option26(
    cfg: Stage3Opt26Config,
    val_path: Path = DEFAULT_FINEWEB_VAL_PATH,
) -> dict[str, Any]:
    """Execute one Option 2.6 Stage 3 FineWeb run with Step-0 zero-peek, EMA, and telemetry."""
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(int(cfg.seed))
    dev = torch.device(cfg.device)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(cfg.seed))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    m_cfg = build_opt26_model_cfg(cfg)
    model = Option26HighwayGPT(m_cfg).to(dev)
    opt_cfg = Option26OptimizerConfig(
        muon_lr=float(cfg.muon_lr),
        adam_body_lr=float(cfg.adam_body_lr),
        adam_tau_lr=float(cfg.adam_tau_lr),
        adam_embed_lr=float(cfg.adam_embed_lr),
        adam_readout_lr=float(cfg.adam_readout_lr),
        grad_clip_norm=OPTION26_DEFAULT_GRAD_CLIP,
    )
    opt = build_option26_optimizer(model, opt_cfg)
    ema = Wave110CudaAsyncManifoldEma(
        horizon_tokens=cfg.ema_horizon_tokens,
        update_every_tokens=cfg.ema_update_tokens,
    )
    gf_per_tok = compute_option26_analytical_gf_per_tok(m_cfg, int(cfg.seq_len))
    counts = model.count_params_breakdown()
    logger, hw_name = _build_logger(cfg, model, dev)
    run_key = cfg.resolved_run_key()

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
        ms_idx, wall_idx = 0, 0
        wall_targets = cfg.wall_clock_checkpoints
        tokens_seen, step_idx, train_wall_s = 0, 0, 0.0
        steady_tokens, steady_wall_s, skipped_steps = 0, 0.0, 0
        milestone_bundles: list[dict[str, Any]] = []
        wall_bundles: list[dict[str, Any]] = []
        last_bundle: dict[str, Any] | None = None

        while not _should_stop_loop(cfg, step_idx, tokens_seen, train_wall_s):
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
            if step_idx > S3_STEADY_WARMUP_SKIP_STEPS or int(cfg.max_steps) in (1, 2):
                steady_tokens += eff_batch_tokens
                steady_wall_s += dt_step

            tokens_m = float(tokens_seen) / 1.0e6
            steady_avg = (
                float(steady_tokens) / max(1.0e-6, steady_wall_s)
                if steady_wall_s > 0.0
                else float(tokens_seen) / max(1.0e-6, train_wall_s)
            )
            will_stop = _should_stop_loop(cfg, step_idx, tokens_seen, train_wall_s)
            if step_idx == 1 or (cfg.log_every > 0 and step_idx % cfg.log_every == 0) or will_stop:
                logger.log_step(
                    step_idx,
                    train_ce=round(step_res["train_ce"], 6),
                    tok_per_s=round(steady_avg, 1),
                    lr_mult=round(lr_mult, 5),
                    tokens_M=round(tokens_m, 4),
                )
                print(
                    f"[{run_key}] step={step_idx}/{total_steps} tok={tokens_m:.2f}M "
                    f"train_ce={step_res['train_ce']:.4f} tok/s={steady_avg:,.1f} wall={train_wall_s:.1f}s",
                    flush=True,
                )

            if step_idx in telem_set and step_idx > 0:
                diag_s = collect_opt26_diagnostics(model, audit_xy, step_idx=step_idx, tokens_seen=tokens_seen)
                telemetry_history.append(diag_s)
                last_diag = diag_s
                print(_format_telem_line(run_key, diag_s), flush=True)

            base_ctx = {
                "step": step_idx,
                "tokens_seen": tokens_seen,
                "train_wall_s": train_wall_s,
                "steady_avg": steady_avg,
                "val_path": val_path,
                "eval_pack": eval_pack,
                "audit_xy": audit_xy,
                "logger": logger,
            }
            while ms_idx < len(milestones_tok) and tokens_seen >= milestones_tok[ms_idx]:
                m_val = cfg.eval_milestones_m[ms_idx]
                m_tag = f"tok{int(round(m_val))}M" if float(m_val).is_integer() else f"tok{m_val:g}M"
                is_target = tokens_seen >= int(cfg.target_tokens) or int(round(m_val)) == 50
                mb = _run_milestone_bundle(model, ema, cfg, {**base_ctx, "tag": m_tag, "run_official": is_target})
                milestone_bundles.append(mb)
                last_bundle = mb
                last_diag = mb["diagnostics"]
                telemetry_history.append(last_diag)
                ms_idx += 1

            while wall_idx < len(wall_targets) and train_wall_s >= wall_targets[wall_idx]:
                w_tag = f"wall{int(round(wall_targets[wall_idx]))}s"
                wb = _run_milestone_bundle(model, ema, cfg, {**base_ctx, "tag": w_tag, "run_official": True})
                wall_bundles.append(wb)
                last_bundle = wb
                last_diag = wb["diagnostics"]
                telemetry_history.append(last_diag)
                wall_idx += 1

        steady_tok_s = (
            float(steady_tokens) / max(1.0e-6, steady_wall_s)
            if steady_wall_s > 0.0
            else float(tokens_seen) / max(1.0e-6, train_wall_s)
        )
        need_final = (
            last_bundle is None
            or int(last_bundle["tokens_seen"]) != tokens_seen
            or last_bundle["raw_official_10m"] is None
        )
        if need_final:
            last_bundle = _run_milestone_bundle(
                model,
                ema,
                cfg,
                {
                    "tag": "final",
                    "step": step_idx,
                    "tokens_seen": tokens_seen,
                    "train_wall_s": train_wall_s,
                    "steady_avg": steady_tok_s,
                    "val_path": val_path,
                    "eval_pack": eval_pack,
                    "audit_xy": audit_xy,
                    "logger": logger,
                    "run_official": True,
                },
            )
            last_diag = last_bundle["diagnostics"]
            telemetry_history.append(last_diag)

        peak_bytes = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
        achieved_tf = steady_tok_s * gf_per_tok / 1000.0
        del opt, model, eval_pack, audit_xy
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        flop_res: dict[str, Any] = {}
        if cfg.run_flop_counter:
            flop_res = _measure_executed_flops_after_cleanup(m_cfg, int(cfg.seq_len), dev)
            exec_tf = steady_tok_s * float(flop_res["flop_counter_gf_per_tok"]) / 1000.0
            flop_res["achieved_tflops_executed"] = round(exec_tf, 3)
            flop_res["mfu_71_0_executed_pct"] = round(100.0 * exec_tf / O26_S3_RTX3090_PEAK_TF, 3)

        raw_off_fin = last_bundle["raw_official_10m"]
        ema_off_fin = last_bundle["ema_official_10m"]
        summary: dict[str, Any] = {
            "run_key": run_key,
            "mode": cfg.mode,
            "hybrid_attn_mode": cfg.hybrid_attn_mode,
            "attn_ramp_power": int(cfg.attn_ramp_power),
            "readout_type": cfg.readout_type,
            "rank": int(cfg.rank),
            "gpu_name": hw_name,
            "num_steps": int(step_idx),
            "tokens_seen": int(tokens_seen),
            "train_wall_s": round(train_wall_s, 2),
            "steady_tok_per_s": round(steady_tok_s, 2),
            "analytical_gf_per_tok": round(gf_per_tok, 6),
            "achieved_tflops_3xfwd": round(achieved_tf, 3),
            "mfu_71_0_3xfwd_pct": round(100.0 * achieved_tf / O26_S3_RTX3090_PEAK_TF, 3),
            "peak_vram_gb": round(float(peak_bytes) / S3_GB_DIVISOR, 3),
            "peak_vram_gib": round(float(peak_bytes) / S3_GIB_DIVISOR, 3),
            "param_counts": counts,
            "skipped_steps": int(skipped_steps),
            "step0_rep64k_ce": s0["step0_rep"]["val_ce"],
            "step0_official_10m_ce": s0["step0_off"]["val_ce"] if s0["step0_off"] else None,
            "final_rep64k_ce": last_bundle["raw_rep64k"]["val_ce"],
            "final_raw_val_ce": last_bundle["raw_rep64k"]["val_ce"],
            "final_ema_val_ce": last_bundle["ema_rep64k"]["val_ce"],
            "official_10m_raw_val_ce": raw_off_fin["val_ce"] if raw_off_fin is not None else None,
            "official_10m_ema_val_ce": ema_off_fin["val_ce"] if ema_off_fin is not None else None,
            "final_official_10m": raw_off_fin,
            "official_10m_ema": ema_off_fin,
            "final_raw_rep64k": last_bundle["raw_rep64k"],
            "final_ema_rep64k": last_bundle["ema_rep64k"],
            "milestones": milestone_bundles,
            "wall_checkpoints": wall_bundles,
            "diagnostics": last_diag,
            "final_diagnostics": last_diag,
            "telemetry_history": telemetry_history,
            "zero_data_peek_verified": True,
            **flop_res,
        }
        logger.finalize(extra_summary=summary)
        return summary
    finally:
        ema.close()


def evaluate_saved_checkpoints(
    ckpt_paths: list[Path],
    cfg: Stage3Opt26Config,
    val_path: Path = DEFAULT_FINEWEB_VAL_PATH,
) -> list[dict[str, Any]]:
    """Post-run Official `10.49M` + `Rep64K` evaluation of saved Option 2.6 Stage 3 `.pt` checkpoints."""
    dev = torch.device(cfg.device)
    rows: list[dict[str, Any]] = []
    valid_f = {f.name for f in dataclass_fields(Option26HighwayConfig)}
    with _TrainingShardReadSpy() as spy:
        eval_pack = load_representative_shard0_64k_eval_pack(seq_len=cfg.seq_len, cache_dir=val_path.parent)
        audit_n = min(2, int(eval_pack[0].size(0)))
        audit_xy = (
            eval_pack[0][:audit_n, : cfg.seq_len].to(device=dev, dtype=torch.long),
            eval_pack[1][:audit_n, : cfg.seq_len].to(device=dev, dtype=torch.long),
        )
        for ckpt_p in ckpt_paths:
            blob = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
            raw_cfg = {k: v for k, v in dict(blob["cfg"]).items() if k in valid_f}
            model = Option26HighwayGPT(Option26HighwayConfig(**raw_cfg)).to(dev)
            model.load_state_dict(blob["state_dict"], strict=True)
            if cfg.compile_blocks and dev.type == "cuda":
                model.enable_compiled_blocks(dynamic=False)
            rep = _eval_rep64k(model, eval_pack, cfg)
            diag = collect_opt26_diagnostics(model, audit_xy, step_idx=int(blob.get("meta", {}).get("step", 0)), tokens_seen=int(blob.get("meta", {}).get("tokens_seen", 0)))
            off = None if cfg.skip_official_10m else _eval_official_10m(model, val_path, cfg)
            rows.append({
                "ckpt_path": str(ckpt_p),
                "meta": blob.get("meta", {}),
                "rep64k": rep,
                "official_10m": off,
                "diagnostics": diag,
            })
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    if spy.violations:
        raise RuntimeError(f"Eval-ckpt training-shard read violations: {spy.violations}")
    return rows


def render_stage3_summary_md(summary: dict[str, Any]) -> str:
    """Render concise Markdown summary report for Option 2.6 Stage 3 FineWeb run."""
    raw_off = summary.get("final_official_10m") or {}
    ema_off = summary.get("official_10m_ema") or {}
    diag = summary.get("final_diagnostics") or summary.get("diagnostics") or {}
    tb = diag.get("tau_beta_range") or diag.get("tau_range") or {}
    return "\n".join([
        f"# Option 2.6 Stage 3 FineWeb Summary — `{summary['run_key']}`",
        "",
        f"- **Mode**: `{summary['mode']}` (`attn={summary['hybrid_attn_mode']}`, `p={summary['attn_ramp_power']}`) | **Readout**: `{summary['readout_type']}` | **Rank**: `{summary['rank']}`",
        f"- **Tokens**: `{summary['tokens_seen']:,}` (`{summary['num_steps']}` steps) | **Train Wall**: `{summary['train_wall_s']}s`",
        f"- **Speed**: `{summary['steady_tok_per_s']:,.1f} tok/s` | **MFU (71.0 TF, 3xfwd)**: `{summary['mfu_71_0_3xfwd_pct']:.2f}%` | **Peak VRAM**: `{summary['peak_vram_gb']:.3f} GB` (`{summary['peak_vram_gib']:.3f} GiB`)",
        f"- **Rep64K CE (Step0 -> Raw / EMA)**: `{summary['step0_rep64k_ce']:.4f}` -> `{summary['final_raw_val_ce']:.4f}` / `{summary['final_ema_val_ce']:.4f}`",
        f"- **Official 10.49M Val CE (Raw / EMA)**: `{raw_off.get('val_ce', 'n/a')}` / `{ema_off.get('val_ce', 'n/a')}`",
        f"- **EffRank (`1/Tr(rho^2)` / `exp(S)`)**: `{diag.get('diffuse_eff_rank', 0.0):.2f} / {diag.get('sharp_eff_rank', 0.0):.2f}` | **tau_h**: `[{tb.get('min_tau', 0.0):.4f}, {tb.get('max_tau', 0.0):.4f}]` (mean `{tb.get('mean_tau', 0.0):.4f}`)",
        "",
    ])


def build_arg_parser() -> argparse.ArgumentParser:
    """Build Option 2.6 Stage 3 FineWeb CLI parser."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--readout-type", type=str, default="chunked_flat_born", choices=("chunked_flat_born", "bach_hermitian"))
    p.add_argument("--mode", type=str, default="pure_quantum", choices=("pure_quantum", "hybrid"))
    p.add_argument("--hybrid-attn-mode", type=str, default="relu_sq", choices=("relu_sq", "boltzmann_softmax"))
    p.add_argument("--attn-ramp-power", type=int, default=2, choices=(2, 3))
    p.add_argument("--rank", type=int, default=O26_S3_DEFAULT_RANK, choices=(2, 4))
    p.add_argument("--no-conv", action="store_true")
    p.add_argument("--use-grad-checkpoint", action="store_true")
    p.add_argument("--no-grad-checkpoint", action="store_true")
    p.add_argument("--grad-checkpoint-every", type=int, default=O26_S3_GRAD_CKPT_EVERY)
    p.add_argument("--selective-highway-ckpt", action="store_true")
    p.add_argument("--readout-slice-tokens", type=int, default=O26_S3_READOUT_SLICE_TOKENS)
    p.add_argument("--target-tokens", type=int, default=O26_S3_TARGET_TOKENS)
    p.add_argument("--micro-batch-size", type=int, default=O26_S3_MICRO_BATCH)
    p.add_argument("--grad-accum", type=int, default=O26_S3_GRAD_ACCUM)
    p.add_argument("--eval-batch-size", type=int, default=O26_S3_EVAL_BATCH_SIZE)
    p.add_argument("--seq-len", type=int, default=O26_S3_SEQ_LEN)
    p.add_argument("--eval-milestones-m", type=str, default="5,10,20,30,40,50")
    p.add_argument("--telemetry-steps", type=str, default="0,100,500,1000")
    p.add_argument("--wall-clock-checkpoints", type=str, default="")
    p.add_argument("--continue-to-wall-s", type=float, default=0.0)
    p.add_argument("--max-wall-s", type=float, default=0.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--log-every", type=int, default=O26_S3_LOG_EVERY_STEPS)
    p.add_argument("--num-shards", type=int, default=O26_S3_NUM_SHARDS_DEFAULT)
    p.add_argument("--ema-horizon-tokens", type=int, default=O26_S3_EMA_HORIZON)
    p.add_argument("--ema-update-tokens", type=int, default=O26_S3_EMA_UPDATE)
    p.add_argument("--muon-lr", type=float, default=OPTION26_DEFAULT_MUON_LR)
    p.add_argument("--adam-body-lr", type=float, default=OPTION26_DEFAULT_ADAM_BODY_LR)
    p.add_argument("--adam-tau-lr", type=float, default=OPTION26_DEFAULT_ADAM_TAU_LR)
    p.add_argument("--adam-embed-lr", type=float, default=OPTION26_DEFAULT_ADAM_EMBED_LR)
    p.add_argument("--adam-readout-lr", type=float, default=OPTION26_DEFAULT_ADAM_READOUT_LR)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--step0-official-10m", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--skip-official-10m", action="store_true")
    p.add_argument("--official-eval-max-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    p.add_argument("--rep64k-max-seqs", type=int, default=0)
    p.add_argument("--skip-flop-counter", action="store_true")
    p.add_argument("--seed", type=int, default=O26_S3_SEED)
    p.add_argument("--run-key", type=str, default="")
    p.add_argument("--ckpt-dir", type=Path, default=O26_S3_CKPT_DIR_DEFAULT)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--eval-ckpt", nargs="*", type=Path, default=[])
    p.add_argument("--summary-json", type=Path, default=None)
    p.add_argument("--summary-md", type=Path, default=None)
    return p


def build_config_from_args(args: argparse.Namespace) -> Stage3Opt26Config:
    """Construct validated `Stage3Opt26Config` from parsed CLI arguments."""
    use_ckpt = bool(args.use_grad_checkpoint) and (not bool(args.no_grad_checkpoint))
    cont_s = float(args.continue_to_wall_s)
    raw_wall_ckpts = str(args.wall_clock_checkpoints).strip()
    wall_ckpts = (
        parse_wall_clock_checkpoints(raw_wall_ckpts)
        if raw_wall_ckpts
        else ((O26_S3_DEFAULT_WALL_CKPT_S,) if cont_s > 0.0 else ())
    )
    return Stage3Opt26Config(
        readout_type=args.readout_type,
        mode=args.mode,
        hybrid_attn_mode=args.hybrid_attn_mode,
        attn_ramp_power=int(args.attn_ramp_power),
        rank=int(args.rank),
        use_conv=not bool(args.no_conv),
        use_grad_checkpoint=use_ckpt,
        grad_checkpoint_every=int(args.grad_checkpoint_every),
        selective_highway_ckpt=bool(args.selective_highway_ckpt),
        readout_slice_tokens=int(args.readout_slice_tokens),
        target_tokens=int(args.target_tokens),
        micro_batch_size=int(args.micro_batch_size),
        grad_accum=int(args.grad_accum),
        eval_batch_size=int(args.eval_batch_size),
        seq_len=int(args.seq_len),
        eval_milestones_m=parse_milestones_m(str(args.eval_milestones_m)),
        telemetry_steps=parse_telemetry_steps(str(args.telemetry_steps)),
        wall_clock_checkpoints=wall_ckpts,
        continue_to_wall_s=cont_s,
        max_wall_s=float(args.max_wall_s),
        max_steps=int(args.max_steps),
        log_every=int(args.log_every),
        num_shards=int(args.num_shards),
        ema_horizon_tokens=int(args.ema_horizon_tokens),
        ema_update_tokens=int(args.ema_update_tokens),
        muon_lr=float(args.muon_lr),
        adam_body_lr=float(args.adam_body_lr),
        adam_tau_lr=float(args.adam_tau_lr),
        adam_embed_lr=float(args.adam_embed_lr),
        adam_readout_lr=float(args.adam_readout_lr),
        compile_blocks=not bool(args.no_compile),
        step0_official_10m=bool(args.step0_official_10m),
        skip_official_10m=bool(args.skip_official_10m),
        official_eval_max_tokens=int(args.official_eval_max_tokens),
        rep64k_max_seqs=int(args.rep64k_max_seqs),
        run_flop_counter=not bool(args.skip_flop_counter),
        seed=int(args.seed),
        run_key=str(args.run_key),
        ckpt_dir=Path(args.ckpt_dir),
        device=str(args.device),
    )


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for Option 2.6 Stage 3 FineWeb evaluation and checkpoint scoring."""
    args = build_arg_parser().parse_args(argv)
    cfg = build_config_from_args(args)
    run_key = cfg.resolved_run_key()
    json_out = Path(args.summary_json) if args.summary_json else (REPO_ROOT / ".cache" / f"option26_stage3_{run_key}.json")
    md_out = Path(args.summary_md) if args.summary_md else (REPO_ROOT / ".cache" / f"option26_stage3_{run_key}.md")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)

    if args.eval_ckpt:
        eval_rows = evaluate_saved_checkpoints([Path(p) for p in args.eval_ckpt], cfg)
        payload = {"mode": "eval_ckpt", "checkpoints": eval_rows}
        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2), flush=True)
        return 0

    summary = run_stage3_option26(cfg)
    md_text = render_stage3_summary_md(summary)
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_out.write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
