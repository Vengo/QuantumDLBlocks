#!/usr/bin/env python3
"""Option 2.6 Phase 1 (`10M`-Token) Convergence, EMA & Per-Layer Telemetry Diagnostic Runner (M1).

When to Use This Script:
- Execute the Phase 1 (`10M`-token, `T = 2048, mb = 8, ga = 1`, `611` steps, `2%` warmup + stable LR)
  parallel diagnostic on local 2x RTX 3090 GPUs comparing:
  - `cuda:0`: `--mode hybrid --hybrid-attn-mode boltzmann_softmax` (attention ceiling check)
  - `cuda:1`: `--mode pure_quantum` (pre-ramp gain `beta_h=4.0` + `10x` `tau_raw`/`attn_beta_raw` LR)
- Wires `Wave110CudaAsyncManifoldEma` (`16.78M` horizon / `2.10M` update) with `invalidate_eval_cache()`
  hygiene, saves `_ema.pt`, evaluates raw + EMA on `Rep64K` and `Official 10.49M`, enforces Step-0
  `_TrainingShardReadSpy` zero-data-peek legality, logs per-layer `EffRank` (`L0..L5`) + `S_tilde` /
  sparsity / `tau_h` / `beta_h` telemetry at steps `0, 100, 500, (1000), final`, and uses `"num_steps"`
  in `extra_summary` for clean `G6` compliance.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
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

from qdlblocks.benchmarks.experiment_logger import ExperimentIntentSpec, StandardizedExperimentLogger  # noqa: E402
from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    evaluate_qubit_ensemble_rep64k,
    evaluate_qubit_ensemble_shard0_validation,
)
from qdlblocks.benchmarks.shard0_representative_slice_calibrator import load_representative_shard0_64k_eval_pack  # noqa: E402
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks.layers.option25_hybrid_nonlinearities import HybridAttnMode, NonlinearityMode  # noqa: E402
from qdlblocks.layers.option25_purified_highway import Option25PurifiedBlock  # noqa: E402
from qdlblocks.models.option25_purified_highway_gpt import (  # noqa: E402
    OPTION25_DEFAULT_ADAM_BODY_LR,
    OPTION25_DEFAULT_ADAM_TAU_LR,
    OPTION25_DEFAULT_BOS_TOKEN_ID,
    OPTION25_DEFAULT_VALID_VOCAB_SIZE,
    OPTION25_DEFAULT_VOCAB_SIZE,
    Option25OptimizerConfig,
    Option25PurifiedHighwayConfig,
    Option25PurifiedHighwayGPT,
    Option25RiemannianOptimizer,
    build_option25_optimizer,
)
from qdlblocks.optim.wave110_cuda_riemannian_muon import Wave110CudaAsyncManifoldEma  # noqa: E402
from scripts.run_option25_stage3_fineweb import (  # noqa: E402
    S3_GB_DIVISOR,
    S3_GIB_DIVISOR,
    S3_GRAD_CLIP,
    S3_OPT25_GRAD_CKPT_EVERY,
    S3_OPT25_MUON_LR,
    S3_OPT25_READOUT_SLICE_TOKENS,
    S3_PUREKET_EMA_HORIZON_TOKENS,
    S3_PUREKET_EMA_UPDATE_TOKENS,
    S3_RTX3090_PEAK_BF16_TF,
    S3_STEADY_WARMUP_SKIP_STEPS,
    _atomic_torch_save,
    compute_option25_analytical_gf_per_tok,
    compute_warmup_stable_lr_mult,
    discover_fineweb_train_shards,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
P1_WAVE_ID: str = "Opt26_M1"
P1_PLAN_ID: str = "OPTION26_PHASE1_DIAGNOSTIC"
P1_TASK_DOMAIN: str = "fineweb_speedrun"
P1_TARGET_TOKENS: int = 10_000_000
P1_SEQ_LEN: int = 2048
P1_MICRO_BATCH: int = 8
P1_GRAD_ACCUM: int = 1
P1_EVAL_BATCH_SIZE: int = 8
P1_NUM_LAYERS: int = 6
P1_D_MODEL: int = 512
P1_NUM_HEADS: int = 8
P1_EVAL_EVERY_TOKENS: int = 5_000_000
P1_LOG_EVERY_STEPS: int = 25
P1_SEED: int = 1337
P1_NUM_SHARDS_DEFAULT: int = 9
P1_TELEM_STEPS_DEFAULT: tuple[int, ...] = (0, 100, 500, 1000)
P1_TELEM_QUERY_CHUNK: int = 256
P1_EMA_HORIZON_TOKENS: int = S3_PUREKET_EMA_HORIZON_TOKENS
P1_EMA_UPDATE_TOKENS: int = S3_PUREKET_EMA_UPDATE_TOKENS
P1_CKPT_DIR_DEFAULT: Path = REPO_ROOT / ".cache" / "checkpoints" / "option26_phase1"


@dataclass(frozen=True)
class Phase1DiagConfig:
    """Validated execution config for Option 2.6 Phase 1 (`10M`-token) diagnostic."""

    mode: NonlinearityMode = "pure_quantum"
    hybrid_attn_mode: HybridAttnMode = "boltzmann_softmax"
    attn_ramp_power: int = 2
    rank: int = 2
    use_conv: bool = True
    use_grad_checkpoint: bool = True
    grad_checkpoint_every: int = S3_OPT25_GRAD_CKPT_EVERY
    readout_slice_tokens: int = S3_OPT25_READOUT_SLICE_TOKENS
    target_tokens: int = P1_TARGET_TOKENS
    micro_batch_size: int = P1_MICRO_BATCH
    grad_accum: int = P1_GRAD_ACCUM
    eval_batch_size: int = P1_EVAL_BATCH_SIZE
    seq_len: int = P1_SEQ_LEN
    eval_every_tokens: int = P1_EVAL_EVERY_TOKENS
    log_every: int = P1_LOG_EVERY_STEPS
    telemetry_steps: tuple[int, ...] = P1_TELEM_STEPS_DEFAULT
    ema_horizon_tokens: int = P1_EMA_HORIZON_TOKENS
    ema_update_tokens: int = P1_EMA_UPDATE_TOKENS
    muon_lr: float = S3_OPT25_MUON_LR
    adam_body_lr: float = OPTION25_DEFAULT_ADAM_BODY_LR
    adam_tau_lr: float = OPTION25_DEFAULT_ADAM_TAU_LR
    num_shards: int = P1_NUM_SHARDS_DEFAULT
    compile_blocks: bool = True
    step0_official_10m: bool = True
    skip_official_10m: bool = False
    max_steps: int = 0
    seed: int = P1_SEED
    run_key: str = ""
    ckpt_dir: Path = P1_CKPT_DIR_DEFAULT
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self) -> None:
        if self.mode not in ("pure_quantum", "hybrid"):
            raise ValueError(f"Unsupported mode={self.mode!r}")
        if self.hybrid_attn_mode not in ("relu_sq", "boltzmann_softmax"):
            raise ValueError(f"Unsupported hybrid_attn_mode={self.hybrid_attn_mode!r}")
        if int(self.attn_ramp_power) not in (2, 3):
            raise ValueError(f"Unsupported attn_ramp_power={self.attn_ramp_power}")
        if int(self.rank) not in (2, 4):
            raise ValueError(f"rank must be 2 or 4, got {self.rank}")

    def effective_hybrid_attn_mode(self) -> HybridAttnMode:
        return self.hybrid_attn_mode if self.mode == "hybrid" else "relu_sq"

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
        tag = f"hybrid_{self.hybrid_attn_mode}" if self.mode == "hybrid" else "pureq"
        if int(self.attn_ramp_power) != 2:
            tag = f"{tag}_p{int(self.attn_ramp_power)}"
        return f"op26_p1_r{self.rank}_{tag}_10m"


def parse_telemetry_steps(spec: str) -> tuple[int, ...]:
    """Parse comma-separated step numbers into sorted non-negative ints."""
    vals = {int(s.strip()) for s in str(spec).split(",") if s.strip()}
    return tuple(sorted(v for v in vals if v >= 0))


def _run_with_ema_weights(
    model: Option25PurifiedHighwayGPT,
    ema: Wave110CudaAsyncManifoldEma,
    fn: Callable[[], Any],
) -> Any:
    """Temporarily swap EMA weights onto `model`, invalidate eval cache before & after, and restore live weights."""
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
def collect_phase1_diagnostics(
    model: Option25PurifiedHighwayGPT,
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
        attn_telem = model.collect_attention_telemetry(audit_xy[0], query_chunk_size=P1_TELEM_QUERY_CHUNK)
        resid_scales: dict[str, dict[str, float]] = {}
        for i, blk in enumerate(model.blocks):
            assert isinstance(blk, Option25PurifiedBlock)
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


def _eval_rep64k(model: Option25PurifiedHighwayGPT, eval_pack: tuple[Tensor, Tensor], cfg: Phase1DiagConfig) -> dict[str, Any]:
    model.eval()
    model.prepare_eval_cache()
    return evaluate_qubit_ensemble_rep64k(model, eval_pack=eval_pack, seq_len=cfg.seq_len, batch_size=cfg.eval_batch_size)


def _eval_official_10m(model: Option25PurifiedHighwayGPT, val_path: Path, cfg: Phase1DiagConfig) -> dict[str, Any]:
    model.eval()
    model.prepare_eval_cache()
    return evaluate_qubit_ensemble_shard0_validation(
        model, val_tokens=val_path, batch_size=cfg.eval_batch_size, seq_len=cfg.seq_len
    )


def _save_checkpoints(
    model: Option25PurifiedHighwayGPT,
    ema: Wave110CudaAsyncManifoldEma,
    ckpt_path: Path,
    meta: dict[str, Any],
) -> dict[str, str]:
    arch_tag = "option25_purified_highway"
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
        f"{k}:s_mean={v['s_tilde_mean']:.4f}/s_max={v['s_tilde_max']:.4f}/zero={v['attn_zero_pct']:.1f}%/sub={v['attn_sub_thresh_pct']:.1f}%"
        for k, v in diag["attn_telemetry"].items()
    )
    tb = diag["tau_beta_range"]
    return (
        f"[{run_key}][TELEM step={diag['step']} tok={diag['tokens_M']:.2f}M] "
        f"EffRank(inv)=[{l_inv}] tau=[{tb['min_tau']:.4f},{tb['mean_tau']:.4f},{tb['max_tau']:.4f}] "
        f"beta=[{tb['min_beta']:.3f},{tb['mean_beta']:.3f},{tb['max_beta']:.3f}] {attn_str}"
    )


def _train_one_step(
    model: Option25PurifiedHighwayGPT,
    opt: Option25RiemannianOptimizer,
    ema: Wave110CudaAsyncManifoldEma,
    batch_xy: tuple[Tensor, Tensor],
    lr_mult: float,
    cfg: Phase1DiagConfig,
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


def _build_logger(cfg: Phase1DiagConfig, model: Option25PurifiedHighwayGPT, dev: torch.device) -> StandardizedExperimentLogger:
    counts = model.count_params_breakdown()
    hw_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    intent = ExperimentIntentSpec(
        run_key=cfg.resolved_run_key(),
        wave_id=P1_WAVE_ID,
        plan_id=P1_PLAN_ID,
        task_domain=P1_TASK_DOMAIN,
        hypothesis_intent=(
            f"Option 2.6 Phase 1 10M diagnostic ({cfg.mode}/{cfg.effective_hybrid_attn_mode()}/p={cfg.attn_ramp_power}): "
            "test 0.20 learnable residual scaling, attention sharpening, EMA eval, and per-layer EffRank/S_tilde."
        ),
        architecture_summary=(
            f"option25(6Lx512, r={cfg.rank}, mode={cfg.mode}, attn={cfg.effective_hybrid_attn_mode()}, p={cfg.attn_ramp_power})"
        ),
        hardware_budget=f"{hw_name} (RTX 3090 {S3_RTX3090_PEAK_BF16_TF:.1f} TF)",
        arch_family="option25_purified_highway",
        batch_size=cfg.eff_batch_seqs(),
        seq_len=int(cfg.seq_len),
        total_steps=cfg.total_steps(),
        target_tokens_M=round(float(cfg.target_tokens) / 1.0e6, 4),
        params_M=round(float(counts["total_params"]) / 1.0e6, 4),
        active_dense_params_M=round(float(counts["active_trunk_params"]) / 1.0e6, 4),
        embed_dim=P1_D_MODEL,
        num_layers=P1_NUM_LAYERS,
        schedule="warmup_stable_nodecay",
    )
    return StandardizedExperimentLogger(intent)


def run_phase1_diagnostic(cfg: Phase1DiagConfig, val_path: Path = DEFAULT_FINEWEB_VAL_PATH) -> dict[str, Any]:
    """Execute one Phase 1 `10M`-token diagnostic run with EMA eval and per-layer telemetry."""
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(int(cfg.seed))
    dev = torch.device(cfg.device)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(cfg.seed))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    m_cfg = Option25PurifiedHighwayConfig(
        vocab_size=OPTION25_DEFAULT_VOCAB_SIZE,
        valid_vocab_size=OPTION25_DEFAULT_VALID_VOCAB_SIZE,
        bos_token_id=OPTION25_DEFAULT_BOS_TOKEN_ID,
        num_layers=P1_NUM_LAYERS,
        d_model=P1_D_MODEL,
        num_heads=P1_NUM_HEADS,
        rank=int(cfg.rank),
        max_seq_len=int(cfg.seq_len),
        nonlinearity_mode=cfg.mode,
        hybrid_attn_mode=cfg.effective_hybrid_attn_mode(),
        attn_ramp_power=int(cfg.attn_ramp_power),
        use_conv=bool(cfg.use_conv),
        readout_slice_tokens=int(cfg.readout_slice_tokens),
        use_grad_checkpoint=bool(cfg.use_grad_checkpoint),
        grad_checkpoint_every=int(cfg.grad_checkpoint_every),
    )
    model = Option25PurifiedHighwayGPT(m_cfg).to(dev)
    opt_cfg = Option25OptimizerConfig(
        muon_lr=float(cfg.muon_lr),
        adam_body_lr=float(cfg.adam_body_lr),
        adam_tau_lr=float(cfg.adam_tau_lr),
        grad_clip_norm=S3_GRAD_CLIP,
    )
    opt = build_option25_optimizer(model, opt_cfg)
    ema = Wave110CudaAsyncManifoldEma(horizon_tokens=cfg.ema_horizon_tokens, update_every_tokens=cfg.ema_update_tokens)
    gf_per_tok = compute_option25_analytical_gf_per_tok(m_cfg, int(cfg.seq_len))
    counts = model.count_params_breakdown()
    logger = _build_logger(cfg, model, dev)
    run_key = cfg.resolved_run_key()
    telemetry_history: list[dict[str, Any]] = []

    try:
        with _TrainingShardReadSpy() as spy:
            eval_pack = load_representative_shard0_64k_eval_pack(seq_len=cfg.seq_len, cache_dir=val_path.parent)
            audit_n = min(2, int(eval_pack[0].size(0)))
            audit_xy = (
                eval_pack[0][:audit_n, : cfg.seq_len].to(device=dev, dtype=torch.long),
                eval_pack[1][:audit_n, : cfg.seq_len].to(device=dev, dtype=torch.long),
            )
            step0_rep = _eval_rep64k(model, eval_pack, cfg)
            step0_diag = collect_phase1_diagnostics(model, audit_xy, step_idx=0, tokens_seen=0)
            telemetry_history.append(step0_diag)
            logger.log_eval(0, {**step0_rep, "tokens_M": 0.0, "tok_per_s": 0.0, "sharp_eff_rank": step0_diag["sharp_eff_rank"], "diffuse_eff_rank": step0_diag["diffuse_eff_rank"], "iso_err": step0_diag["iso_err"], "eval_scope": "screening_65k"})
            if cfg.compile_blocks and dev.type == "cuda":
                model.enable_compiled_blocks(dynamic=False)
            step0_off = None
            if cfg.step0_official_10m and (not cfg.skip_official_10m):
                step0_off = _eval_official_10m(model, val_path, cfg)
                logger.log_official_shard0(0, {**step0_off, "tokens_M": 0.0, "tag": "step0"})
        if spy.violations:
            raise RuntimeError(f"Step-0 training-shard read violations detected: {spy.violations}")
        print(f"[{run_key}] Step 0 Rep64K={step0_rep['val_ce']:.4f} Off10M={step0_off['val_ce'] if step0_off else 'skip'} spy_violations=0", flush=True)
        print(_format_telem_line(run_key, step0_diag), flush=True)

        train_shards = discover_fineweb_train_shards(max_shards=cfg.num_shards)
        streamer = BOSAlignedMultiShardStreamer(shard_paths=train_shards, packing_mode="bos_aligned_100pct", max_streams=max(64, cfg.eff_batch_seqs()))
        total_steps, warmup_steps = cfg.total_steps(), cfg.warmup_steps()
        eff_batch_seqs, eff_batch_tokens = cfg.eff_batch_seqs(), cfg.eff_batch_tokens()
        telem_set = set(cfg.telemetry_steps)
        next_eval_tokens = cfg.eval_every_tokens if cfg.eval_every_tokens > 0 else 0
        tokens_seen, step_idx, train_wall_s, steady_tokens, steady_wall_s, skipped_steps = 0, 0, 0.0, 0, 0.0, 0
        mid_evals: list[dict[str, Any]] = []
        last_rep, last_diag = step0_rep, step0_diag

        while True:
            done_tokens = tokens_seen >= int(cfg.target_tokens)
            done_steps = int(cfg.max_steps) > 0 and step_idx >= int(cfg.max_steps)
            if done_tokens or done_steps:
                break
            step_idx += 1
            lr_mult = compute_warmup_stable_lr_mult(step_idx, total_steps, warmup_steps)
            xb_cpu, yb_cpu, _ = streamer.sample_sequential_batch(step_idx=step_idx - 1, batch_size=eff_batch_seqs, seq_len=cfg.seq_len, device=torch.device("cpu"))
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
            steady_avg = float(steady_tokens) / max(1.0e-6, steady_wall_s) if steady_wall_s > 0.0 else float(tokens_seen) / max(1.0e-6, train_wall_s)
            if step_idx == 1 or (cfg.log_every > 0 and step_idx % cfg.log_every == 0) or tokens_seen >= int(cfg.target_tokens):
                logger.log_step(step_idx, train_ce=round(step_res["train_ce"], 6), tok_per_s=round(steady_avg, 1), lr_mult=round(lr_mult, 5), tokens_M=round(tokens_m, 4))
                print(f"[{run_key}] step={step_idx}/{total_steps} tok={tokens_m:.2f}M train_ce={step_res['train_ce']:.4f} tok/s={steady_avg:,.1f} wall={train_wall_s:.1f}s", flush=True)

            if step_idx in telem_set and step_idx > 0:
                diag_s = collect_phase1_diagnostics(model, audit_xy, step_idx=step_idx, tokens_seen=tokens_seen)
                telemetry_history.append(diag_s)
                last_diag = diag_s
                print(_format_telem_line(run_key, diag_s), flush=True)

            if next_eval_tokens > 0 and tokens_seen >= next_eval_tokens and tokens_seen < int(cfg.target_tokens):
                last_rep = _eval_rep64k(model, eval_pack, cfg)
                ema_rep_m = _run_with_ema_weights(model, ema, lambda: _eval_rep64k(model, eval_pack, cfg))
                logger.log_eval(step_idx, {**ema_rep_m, "tokens_M": round(tokens_m, 4), "tok_per_s": round(steady_avg, 1), "sharp_eff_rank": last_diag["sharp_eff_rank"], "diffuse_eff_rank": last_diag["diffuse_eff_rank"], "iso_err": last_diag["iso_err"], "ema_val_ce": ema_rep_m["val_ce"], "eval_scope": f"screening_65k_ema_s{step_idx}"})
                logger.log_eval(step_idx, {**last_rep, "tokens_M": round(tokens_m, 4), "tok_per_s": round(steady_avg, 1), "sharp_eff_rank": last_diag["sharp_eff_rank"], "diffuse_eff_rank": last_diag["diffuse_eff_rank"], "iso_err": last_diag["iso_err"], "ema_val_ce": ema_rep_m["val_ce"], "eval_scope": "screening_65k"})
                mid_evals.append({"step": step_idx, "tokens_M": round(tokens_m, 4), "raw_rep64k": last_rep, "ema_rep64k": ema_rep_m})
                print(f"[{run_key}] mid-eval step={step_idx} tok={tokens_m:.2f}M Rep64K raw={last_rep['val_ce']:.4f} ema={ema_rep_m['val_ce']:.4f}", flush=True)
                while next_eval_tokens <= tokens_seen:
                    next_eval_tokens += int(cfg.eval_every_tokens)

        steady_tok_s = float(steady_tokens) / max(1.0e-6, steady_wall_s) if steady_wall_s > 0.0 else float(tokens_seen) / max(1.0e-6, train_wall_s)
        ckpts = _save_checkpoints(model, ema, cfg.ckpt_dir / f"{run_key}_final.pt", {"step": step_idx, "tokens_seen": tokens_seen})
        final_raw_rep = _eval_rep64k(model, eval_pack, cfg)
        final_raw_off = None if cfg.skip_official_10m else _eval_official_10m(model, val_path, cfg)
        if step_idx not in telem_set:
            last_diag = collect_phase1_diagnostics(model, audit_xy, step_idx=step_idx, tokens_seen=tokens_seen)
            telemetry_history.append(last_diag)
            print(_format_telem_line(run_key, last_diag), flush=True)

        ema_eval = _run_with_ema_weights(model, ema, lambda: {
            "rep64k": _eval_rep64k(model, eval_pack, cfg),
            "official_10m": None if cfg.skip_official_10m else _eval_official_10m(model, val_path, cfg),
            "eff_rows": model.get_layer_purity_and_eff_rank(audit_xy[0]),
        })
        ema_fin = ema_eval["eff_rows"][-1]
        ema_iso = round(max(float(r["max_frob_err"]) for r in ema_eval["eff_rows"]), 8)
        final_tokens_m = round(float(tokens_seen) / 1.0e6, 4)
        logger.log_eval(step_idx, {**ema_eval["rep64k"], "tokens_M": final_tokens_m, "tok_per_s": round(steady_tok_s, 1), "sharp_eff_rank": round(float(ema_fin["eff_rank_vn"]), 4), "diffuse_eff_rank": round(float(ema_fin["eff_rank_inv_purity"]), 4), "iso_err": ema_iso, "ema_val_ce": ema_eval["rep64k"]["val_ce"], "eval_scope": "screening_65k_ema_final"})
        logger.log_eval(step_idx, {**final_raw_rep, "tokens_M": final_tokens_m, "tok_per_s": round(steady_tok_s, 1), "sharp_eff_rank": last_diag["sharp_eff_rank"], "diffuse_eff_rank": last_diag["diffuse_eff_rank"], "iso_err": last_diag["iso_err"], "ema_val_ce": ema_eval["rep64k"]["val_ce"], "eval_scope": "screening_65k"})
        if ema_eval["official_10m"] is not None:
            logger.log_official_shard0(step_idx, {**ema_eval["official_10m"], "tokens_M": final_tokens_m, "tag": "final_ema"})
        if final_raw_off is not None:
            logger.log_official_shard0(step_idx, {**final_raw_off, "tokens_M": final_tokens_m, "tag": "final"})

        peak_bytes = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
        achieved_tf = steady_tok_s * gf_per_tok / 1000.0
        summary = {
            "run_key": run_key,
            "mode": cfg.mode,
            "hybrid_attn_mode": cfg.effective_hybrid_attn_mode(),
            "attn_ramp_power": int(cfg.attn_ramp_power),
            "rank": int(cfg.rank),
            "num_steps": step_idx,
            "tokens_seen": tokens_seen,
            "train_wall_s": round(train_wall_s, 2),
            "steady_tok_per_s": round(steady_tok_s, 2),
            "analytical_gf_per_tok": round(gf_per_tok, 6),
            "achieved_tflops": round(achieved_tf, 3),
            "mfu_71_0_3xfwd_pct": round(100.0 * achieved_tf / S3_RTX3090_PEAK_BF16_TF, 3),
            "peak_vram_gb": round(float(peak_bytes) / S3_GB_DIVISOR, 3),
            "peak_vram_gib": round(float(peak_bytes) / S3_GIB_DIVISOR, 3),
            "param_counts": counts,
            "skipped_steps": skipped_steps,
            "ckpts": ckpts,
            "step0_rep64k_ce": step0_rep["val_ce"],
            "step0_official_10m_ce": step0_off["val_ce"] if step0_off else None,
            "mid_evals": mid_evals,
            "final_rep64k_ce": final_raw_rep["val_ce"],
            "final_raw_val_ce": final_raw_rep["val_ce"],
            "final_ema_val_ce": ema_eval["rep64k"]["val_ce"],
            "official_10m_raw_val_ce": final_raw_off["val_ce"] if final_raw_off is not None else None,
            "official_10m_ema_val_ce": ema_eval["official_10m"]["val_ce"] if ema_eval["official_10m"] is not None else None,
            "official_10m_ema": ema_eval["official_10m"],
            "ema_eval": ema_eval["rep64k"],
            "final_raw_rep64k": final_raw_rep,
            "final_raw_official_10m": final_raw_off,
            "final_ema_rep64k": ema_eval["rep64k"],
            "final_ema_official_10m": ema_eval["official_10m"],
            "diagnostics": last_diag,
            "final_diagnostics": last_diag,
            "telemetry_history": telemetry_history,
            "zero_data_peek_verified": True,
        }
        logger.finalize(extra_summary=summary)
        return summary
    finally:
        ema.close()


def render_phase1_summary_md(summary: dict[str, Any]) -> str:
    """Render concise Markdown report for Phase 1 `10M` diagnostic."""
    raw_off = summary.get("final_raw_official_10m") or {}
    ema_off = summary.get("final_ema_official_10m") or {}
    diag = summary.get("final_diagnostics") or summary.get("diagnostics") or {}
    tb = diag.get("tau_beta_range") or diag.get("tau_range") or {}
    return "\n".join([
        f"# Option 2.6 Phase 1 Diagnostic — `{summary['run_key']}`",
        "",
        f"- **Mode**: `{summary['mode']}` (`attn={summary['hybrid_attn_mode']}`, `p={summary.get('attn_ramp_power', 2)}`) | **Rank**: `{summary['rank']}` | **Steps**: `{summary['num_steps']}` (`{summary['tokens_seen']:,}` tok)",
        f"- **Speed**: `{summary['steady_tok_per_s']:,.1f} tok/s` | **MFU (3xfwd)**: `{summary['mfu_71_0_3xfwd_pct']:.2f}%` | **Peak VRAM**: `{summary['peak_vram_gb']:.3f} GB` (`{summary['peak_vram_gib']:.3f} GiB`)",
        f"- **Rep64K CE (Raw / EMA)**: `{summary['final_raw_rep64k']['val_ce']:.4f}` / `{summary['final_ema_rep64k']['val_ce']:.4f}`",
        f"- **Official 10.49M Val CE (Raw / EMA)**: `{raw_off.get('val_ce', 'n/a')}` / `{ema_off.get('val_ce', 'n/a')}`",
        f"- **Final tau_h**: `[{tb.get('min_tau', 0.0):.4f}, {tb.get('max_tau', 0.0):.4f}]` (mean `{tb.get('mean_tau', 0.0):.4f}`) | **beta_h**: `[{tb.get('min_beta', 1.0):.3f}, {tb.get('max_beta', 1.0):.3f}]`",
        "",
    ])


def build_arg_parser() -> argparse.ArgumentParser:
    """Build Phase 1 diagnostic CLI parser."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", type=str, default="pure_quantum", choices=("pure_quantum", "hybrid"))
    p.add_argument("--hybrid-attn-mode", type=str, default="boltzmann_softmax", choices=("relu_sq", "boltzmann_softmax"))
    p.add_argument("--attn-ramp-power", type=int, default=2, choices=(2, 3))
    p.add_argument("--rank", type=int, default=2, choices=(2, 4))
    p.add_argument("--no-conv", action="store_true")
    p.add_argument("--no-grad-checkpoint", action="store_true")
    p.add_argument("--grad-checkpoint-every", type=int, default=S3_OPT25_GRAD_CKPT_EVERY)
    p.add_argument("--readout-slice-tokens", type=int, default=S3_OPT25_READOUT_SLICE_TOKENS)
    p.add_argument("--target-tokens", type=int, default=P1_TARGET_TOKENS)
    p.add_argument("--micro-batch-size", type=int, default=P1_MICRO_BATCH)
    p.add_argument("--grad-accum", type=int, default=P1_GRAD_ACCUM)
    p.add_argument("--eval-batch-size", type=int, default=P1_EVAL_BATCH_SIZE)
    p.add_argument("--seq-len", type=int, default=P1_SEQ_LEN)
    p.add_argument("--eval-every-tokens", type=int, default=P1_EVAL_EVERY_TOKENS)
    p.add_argument("--log-every", type=int, default=P1_LOG_EVERY_STEPS)
    p.add_argument("--telemetry-steps", type=str, default="0,100,500,1000")
    p.add_argument("--ema-horizon-tokens", type=int, default=P1_EMA_HORIZON_TOKENS)
    p.add_argument("--ema-update-tokens", type=int, default=P1_EMA_UPDATE_TOKENS)
    p.add_argument("--muon-lr", type=float, default=S3_OPT25_MUON_LR)
    p.add_argument("--adam-body-lr", type=float, default=OPTION25_DEFAULT_ADAM_BODY_LR)
    p.add_argument("--adam-tau-lr", type=float, default=OPTION25_DEFAULT_ADAM_TAU_LR)
    p.add_argument("--num-shards", type=int, default=P1_NUM_SHARDS_DEFAULT)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--step0-official-10m", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--skip-official-10m", action="store_true")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=P1_SEED)
    p.add_argument("--run-key", type=str, default="")
    p.add_argument("--ckpt-dir", type=Path, default=P1_CKPT_DIR_DEFAULT)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--summary-json", type=Path, default=None)
    p.add_argument("--summary-md", type=Path, default=None)
    return p


def build_config_from_args(args: argparse.Namespace) -> Phase1DiagConfig:
    """Construct validated `Phase1DiagConfig` from CLI arguments."""
    return Phase1DiagConfig(
        mode=args.mode,
        hybrid_attn_mode=args.hybrid_attn_mode,
        attn_ramp_power=int(args.attn_ramp_power),
        rank=int(args.rank),
        use_conv=not bool(args.no_conv),
        use_grad_checkpoint=not bool(args.no_grad_checkpoint),
        grad_checkpoint_every=int(args.grad_checkpoint_every),
        readout_slice_tokens=int(args.readout_slice_tokens),
        target_tokens=int(args.target_tokens),
        micro_batch_size=int(args.micro_batch_size),
        grad_accum=int(args.grad_accum),
        eval_batch_size=int(args.eval_batch_size),
        seq_len=int(args.seq_len),
        eval_every_tokens=int(args.eval_every_tokens),
        log_every=int(args.log_every),
        telemetry_steps=parse_telemetry_steps(str(args.telemetry_steps)),
        ema_horizon_tokens=int(args.ema_horizon_tokens),
        ema_update_tokens=int(args.ema_update_tokens),
        muon_lr=float(args.muon_lr),
        adam_body_lr=float(args.adam_body_lr),
        adam_tau_lr=float(args.adam_tau_lr),
        num_shards=int(args.num_shards),
        compile_blocks=not bool(args.no_compile),
        step0_official_10m=bool(args.step0_official_10m),
        skip_official_10m=bool(args.skip_official_10m),
        max_steps=int(args.max_steps),
        seed=int(args.seed),
        run_key=str(args.run_key),
        ckpt_dir=Path(args.ckpt_dir),
        device=str(args.device),
    )


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for Option 2.6 Phase 1 (`10M`) diagnostic."""
    args = build_arg_parser().parse_args(argv)
    cfg = build_config_from_args(args)
    run_key = cfg.resolved_run_key()
    json_out = Path(args.summary_json) if args.summary_json else (REPO_ROOT / ".cache" / f"{run_key}.json")
    md_out = Path(args.summary_md) if args.summary_md else (REPO_ROOT / ".cache" / f"{run_key}.md")
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)

    summary = run_phase1_diagnostic(cfg)
    md_text = render_phase1_summary_md(summary)
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_out.write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
