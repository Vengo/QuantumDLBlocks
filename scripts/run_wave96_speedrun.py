#!/usr/bin/env python3
"""Wave 96 Zero-Data-Peek Progressive-Context AR Speedrun Runner (`EXPERIMENT_PLAN_116.md`).

Supports:
1. Standardized `SpeedrunHarness` runs (`T4-01` synthetic CLI & fixed-context runs).
2. Discrete 3-stage `Wave96ProgressiveSequenceCurriculum` (`T = 512 -> 1024 -> 2048` at
   constant `tokens_per_step = 65,536`) with clean stage-boundary `torch._dynamo.reset()` +
   `enable_compiled_backbone(dynamic=False)` and matched `eval_batch_size = cur_mb`.
3. Atomic rolling checkpoint save/resume (`--save-ckpt`, `--resume-ckpt`, `--save-every-steps`,
   `--save-milestone-tokens`, `--stop-at-tokens`), multi-`seq_len` `Rep64K` evaluation
   (`--eval-seq-lens`), Official `10.49M` FineWeb Shard-0 validation, and calibrated
   `projected_8xh100` bounds via `Roofline8xH100Projector`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.active_compute_and_eval_normalizer import compute_active_dense_tflops  # noqa: E402
from qdlblocks.benchmarks.experiment_logger import ExperimentIntentSpec, StandardizedExperimentLogger  # noqa: E402
from qdlblocks.benchmarks.model_card import DEFAULT_LIVE_LOGS_DIR, DEFAULT_MODEL_CARDS_DIR  # noqa: E402
from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
    evaluate_qubit_ensemble_rep64k,
    evaluate_qubit_ensemble_shard0_validation,
)
from qdlblocks.benchmarks.roofline_h100_projector import (  # noqa: E402
    HardwareAnchorSpec,
    model_profile_from_json,
    project_single_gpu_to_8xh100,
)
from qdlblocks.benchmarks.speedrun_adapters import load_rep64k_or_synthetic_pack  # noqa: E402
from qdlblocks.benchmarks.speedrun_harness import (  # noqa: E402
    DEFAULT_SPEEDRUN_STEADY_WARMUP_SKIP_STEPS,
    SpeedrunConfig,
    _collect_model_roofline_telemetry,
    _create_training_source,
    _next_train_batch,
    _resolve_train_shards,
    run_speedrun_benchmark,
    verify_zero_data_peek_step0,
)
from qdlblocks.benchmarks.wave96_speedrun_adapter import (  # noqa: E402
    WAVE96_ADAPTER_HEAD_LR,
    WAVE96_ADAPTER_MUON_LR,
    WAVE96_ADAPTER_PHASE_LR,
    WAVE96_ADAPTER_POVM_LR,
    WAVE96_ADAPTER_SCALAR_LR,
    WAVE96_PROG_DEFAULT_BATCH_TOKENS,
    WAVE96_PROG_MICRO_BATCHES,
    Wave96ProgressiveSequenceCurriculum,
    Wave96ProgressiveStage,
    Wave96SpeedrunAdapter,
)
from qdlblocks.optim.wave96_optimizers import Wave96OptConfig  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_116.md Section 3
# ==============================================================================
WAVE96_SPEEDRUN_DEFAULT_TOKENS: int = 65_536_000
WAVE96_SPEEDRUN_EVAL_INTERVAL_TOKENS: int = 4_096_000
WAVE96_SPEEDRUN_LOG_EVERY_STEPS: int = 25
WAVE96_SPEEDRUN_SAVE_EVERY_STEPS: int = 250
WAVE96_SPEEDRUN_DEFAULT_TARGETS: tuple[float, ...] = (4.5, 4.0, 3.5, 3.28)
DEFAULT_5060TI_CLASSICAL_TPS: float = 41_203.6
DEFAULT_5060TI_CLASSICAL_STEP_MS: float = 1590.5
DEFAULT_A100_CLASSICAL_TPS: float = 180_170.0
DEFAULT_A100_CLASSICAL_STEP_MS: float = 363.75


@dataclass
class _ProgRunState:
    """Mutable loop counters & telemetry carried across progressive/resumable training."""

    start_step: int = 0
    tokens_seen: int = 0
    train_wall_s: float = 0.0
    steady_wall_s: float = 0.0
    steady_tokens: int = 0
    eval_wall_total_s: float = 0.0
    best_rep64k_ce: float = 999.0
    step0_ce: float = 0.0
    last_eval_tokens: int = 0
    stage_idx: int = 0
    eval_history: list[dict[str, Any]] | None = None
    saved_milestones: set[int] | None = None


def _resolve_anchor_for_gpu(gpu_name: str) -> HardwareAnchorSpec:
    low = gpu_name.lower()
    if "a100" in low:
        return HardwareAnchorSpec(gpu_name, DEFAULT_A100_CLASSICAL_TPS, DEFAULT_A100_CLASSICAL_STEP_MS)
    return HardwareAnchorSpec(gpu_name, DEFAULT_5060TI_CLASSICAL_TPS, DEFAULT_5060TI_CLASSICAL_STEP_MS)


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def _parse_float_csv(raw: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in raw.split(",") if x.strip())


def _resolve_preset_and_budget(args: argparse.Namespace) -> tuple[str, int, int, int, int]:
    """Resolve preset, max_tokens, batch_tokens, micro_batch_size, & eval_batch_size."""
    synth_tok = int(args.synthetic_tokens)
    preset = args.preset.strip() or ("tiny" if synth_tok > 0 else "unlooped_12l_d512")
    max_tok = int(args.max_tokens)
    if max_tok <= 0:
        max_tok = synth_tok if synth_tok > 0 else WAVE96_SPEEDRUN_DEFAULT_TOKENS
    seq_len = int(args.seq_len)
    batch_tokens = int(args.batch_tokens)
    mb = int(args.micro_batch_size)
    eval_mb = int(args.eval_batch_size)
    if int(args.batch_size) > 0:
        bsz = int(args.batch_size)
        batch_tokens = bsz * seq_len
        mb = min(mb, bsz)
        eval_mb = min(eval_mb, bsz)
    return preset, max_tok, batch_tokens, max(1, mb), max(1, eval_mb)


def _build_adapter_and_cfg(
    args: argparse.Namespace,
    save_ckpt_to_adapter: bool = True,
) -> tuple[Wave96SpeedrunAdapter, SpeedrunConfig, Path]:
    """Construct `Wave96SpeedrunAdapter`, `SpeedrunConfig`, and resolved JSON path."""
    preset, max_tok, batch_tokens, mb, eval_mb = _resolve_preset_and_budget(args)
    out_raw = args.out_json or args.json_out
    out_json = Path(out_raw) if out_raw else (DEFAULT_LIVE_LOGS_DIR / f"{args.run_key}_speedrun.json")
    ckpt_path = Path(args.save_ckpt) if (save_ckpt_to_adapter and args.save_ckpt) else None
    opt_cfg = Wave96OptConfig(
        muon_lr=float(args.muon_lr),
        phase_lr=float(args.phase_lr),
        head_lr=float(args.head_lr),
        povm_lr=float(args.povm_lr),
        scalar_lr=float(args.scalar_lr),
        use_compile=not bool(args.no_compile),
    )
    adapter = Wave96SpeedrunAdapter(
        name=args.run_key,
        preset=preset,
        opt_cfg=opt_cfg,
        save_ckpt_path=ckpt_path,
    )
    targets = _parse_float_csv(args.targets) if str(args.targets).strip() else WAVE96_SPEEDRUN_DEFAULT_TARGETS
    certify_10m = (not bool(args.skip_official_10m)) and (int(args.synthetic_tokens) <= 0)
    cfg = SpeedrunConfig(
        run_key=args.run_key,
        wave_id=args.wave_id,
        plan_id="EXPERIMENT_PLAN_116",
        hypothesis_intent=f"Wave 96 M2 quantum-restored + v75 AR speedrun ({preset}).",
        targets=targets,
        max_tokens=max_tok,
        max_wall_s=float(args.max_wall_s),
        stop_when_all_targets_reached=bool(args.stop_on_targets),
        seq_len=int(args.seq_len),
        batch_tokens=batch_tokens,
        micro_batch_size=mb,
        eval_interval_tokens=int(args.eval_interval_tokens),
        eval_batch_size=eval_mb,
        log_every_steps=int(args.log_every_steps),
        certify_official_10m=certify_10m,
        certify_final_policy="always" if certify_10m else "never",
        max_eval_10m_tokens=int(args.max_eval_10m_tokens),
        synthetic_tokens=int(args.synthetic_tokens),
        compile_model=not bool(args.no_compile),
        seed=int(args.seed),
        out_json=out_json,
    )
    return adapter, cfg, out_json


def _attach_8xh100_projection(payload: dict[str, Any], run_key: str, gpu_name: str) -> None:
    """Attach calibrated `projected_8xh100` band onto `payload` in-place."""
    try:
        prof = model_profile_from_json(payload, model_name=run_key, gpu_name=gpu_name)
        payload["projected_8xh100"] = project_single_gpu_to_8xh100(prof, anchor=_resolve_anchor_for_gpu(gpu_name))
    except Exception as exc:
        print(f"[warn] 8xH100 projection skipped: {exc}", flush=True)


def _transition_to_stage(
    adapter: Wave96SpeedrunAdapter,
    cfg: SpeedrunConfig,
    stage: Wave96ProgressiveStage,
    total_steps: int,
    dev: torch.device,
) -> tuple[Tensor, Tensor]:
    """Reset Dynamo caches on discrete stage boundaries and reload stage `Rep64K` pack."""
    if dev.type == "cuda":
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
    stage_cfg = replace(
        cfg,
        seq_len=stage.seq_len,
        micro_batch_size=stage.micro_batch,
        eval_batch_size=stage.micro_batch,
    )
    adapter.configure_run(replace(stage_cfg, train_shard_paths=None), total_steps)
    adapter.activate_post_step0_compile()
    return load_rep64k_or_synthetic_pack(stage.seq_len, cfg.synthetic_tokens, val_shard_path=cfg.val_shard_path)


def _build_curriculum(args: argparse.Namespace, cfg: SpeedrunConfig) -> Wave96ProgressiveSequenceCurriculum:
    if args.progressive_context:
        prog_seqs = _parse_int_csv(args.prog_seqs)
        prog_fracs = _parse_float_csv(args.prog_fracs)
        mb_map = {512: int(args.mb_512), 1024: int(args.mb_1024), 2048: int(args.mb_2048)}
        return Wave96ProgressiveSequenceCurriculum(
            seq_lens=prog_seqs,
            token_fracs=prog_fracs,
            micro_batches=mb_map,
            batch_tokens=cfg.batch_tokens,
        )
    return Wave96ProgressiveSequenceCurriculum(
        seq_lens=(cfg.seq_len,),
        token_fracs=(1.0,),
        micro_batches={cfg.seq_len: cfg.micro_batch_size},
        batch_tokens=cfg.batch_tokens,
    )


def _init_or_resume_state(
    args: argparse.Namespace,
    adapter: Wave96SpeedrunAdapter,
    cfg: SpeedrunConfig,
    curriculum: Wave96ProgressiveSequenceCurriculum,
    total_steps: int,
) -> tuple[_ProgRunState, tuple[Path, ...], dict[str, Any], list[int]]:
    """Run zero-data-peek Step-0 verification or resume checkpoint without pre-peeking shards."""
    dev = torch.device(cfg.device)
    train_paths = _resolve_train_shards(cfg)
    stage0 = curriculum.stages[0]
    cfg_s0 = replace(cfg, seq_len=stage0.seq_len, micro_batch_size=stage0.micro_batch, eval_batch_size=stage0.micro_batch)
    adapter.configure_run(replace(cfg_s0, train_shard_paths=None), total_steps)
    val_pack_0 = load_rep64k_or_synthetic_pack(stage0.seq_len, cfg.synthetic_tokens, val_shard_path=cfg.val_shard_path)

    state = _ProgRunState(eval_history=[], saved_milestones=set())
    saved_cursors: list[int] = []
    if args.resume_ckpt:
        if bool(getattr(args, "eval_only", False)):
            adapter.build_fresh_model(dev)
            peek_audit = {"verified": True, "eval_only": True}
        else:
            _, _, peek_audit = verify_zero_data_peek_step0(adapter, val_pack_0, cfg_s0, train_paths)
        payload = adapter.load_checkpoint(args.resume_ckpt, restore_rng=not bool(getattr(args, "eval_only", False)))
        extra = payload.get("extra_meta", {})
        state.start_step = int(payload.get("step", 0))
        state.tokens_seen = int(payload.get("tokens_seen", state.start_step * cfg.batch_tokens))
        state.train_wall_s = float(extra.get("train_wall_s", 0.0))
        state.steady_wall_s = float(extra.get("steady_wall_s", 0.0))
        state.steady_tokens = int(extra.get("steady_tokens", 0))
        state.eval_wall_total_s = float(extra.get("eval_wall_total_s", 0.0))
        state.best_rep64k_ce = float(extra.get("best_rep64k_ce", 999.0))
        state.step0_ce = float(extra.get("step0_ce", 0.0))
        state.last_eval_tokens = int(extra.get("last_eval_tokens", state.tokens_seen))
        state.eval_history = list(extra.get("eval_history", []))
        state.saved_milestones = set(int(x) for x in extra.get("saved_milestones", []))
        saved_cursors = [int(c) for c in payload.get("streamer_cursors", [])]
        print(
            f"[{cfg.run_key}] Resumed {args.resume_ckpt} @ step={state.start_step} "
            f"({state.tokens_seen / 1.0e6:.3f}M tok) | best_rep64k={state.best_rep64k_ce:.4f}",
            flush=True,
        )
        return state, train_paths, peek_audit, saved_cursors

    t_ev = time.perf_counter()
    _, step0_ce, peek_audit = verify_zero_data_peek_step0(adapter, val_pack_0, cfg_s0, train_paths)
    state.eval_wall_total_s += max(0.0, time.perf_counter() - t_ev)
    state.step0_ce = float(step0_ce)
    state.best_rep64k_ce = float(step0_ce)
    state.eval_history = [{"step": 0, "tokens_M": 0.0, "seq_len": stage0.seq_len, "rep64k_val_ce": round(step0_ce, 6)}]
    return state, train_paths, peek_audit, saved_cursors


def _save_run_ckpt(
    adapter: Wave96SpeedrunAdapter,
    ckpt_path: Path,
    step: int,
    state: _ProgRunState,
    streamer: Any,
) -> None:
    """Persist full training + streamer cursor state atomically."""
    cursors = list(streamer.stream_cursors) if streamer is not None else []
    extra = {
        "train_wall_s": state.train_wall_s,
        "steady_wall_s": state.steady_wall_s,
        "steady_tokens": state.steady_tokens,
        "eval_wall_total_s": state.eval_wall_total_s,
        "best_rep64k_ce": state.best_rep64k_ce,
        "step0_ce": state.step0_ce,
        "last_eval_tokens": state.last_eval_tokens,
        "eval_history": state.eval_history or [],
        "saved_milestones": sorted(state.saved_milestones or set()),
    }
    adapter.save_checkpoint(
        ckpt_path,
        step=step,
        tokens_seen=state.tokens_seen,
        streamer_cursors=cursors,
        extra_meta=extra,
    )


def _eval_rep64k_dict(adapter: Wave96SpeedrunAdapter, pack: tuple[Tensor, Tensor]) -> dict[str, float]:
    """Run `Rep64K` evaluation returning `{val_ce, val_ppl, top1_acc}`."""
    assert adapter.model is not None
    res = evaluate_qubit_ensemble_rep64k(
        adapter.model, eval_pack=pack, seq_len=adapter.runtime.seq_len, batch_size=adapter.runtime.eval_batch_size
    )
    return {
        "val_ce": float(res["val_ce"]),
        "val_ppl": float(res["val_ppl"]),
        "top1_acc": float(res.get("top1_acc", 0.0)),
    }


def _eval_rep64k_across_seq_lens(
    adapter: Wave96SpeedrunAdapter,
    cfg: SpeedrunConfig,
    seq_lens: tuple[int, ...],
    cur_seq_len: int,
    dev: torch.device,
) -> dict[str, Any]:
    """Evaluate `Rep64K` across requested `seq_lens` (resetting Dynamo when shape changes)."""
    results: dict[str, Any] = {}
    for s_len in seq_lens:
        if dev.type == "cuda" and s_len != cur_seq_len:
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()
        eval_mb = min(
            max(1, int(cfg.eval_batch_size)),
            int(WAVE96_PROG_MICRO_BATCHES.get(s_len, max(1, 8192 // max(1, s_len)))),
        )
        if cfg.synthetic_tokens > 0:
            eval_mb = min(eval_mb, max(1, int(cfg.micro_batch_size)))
        pack = load_rep64k_or_synthetic_pack(s_len, cfg.synthetic_tokens, val_shard_path=cfg.val_shard_path)
        assert adapter.model is not None
        res = evaluate_qubit_ensemble_rep64k(adapter.model, eval_pack=pack, seq_len=s_len, batch_size=eval_mb)
        results[str(s_len)] = {
            "val_ce": round(float(res["val_ce"]), 6),
            "val_ppl": round(float(res["val_ppl"]), 4),
            "top1_acc": round(float(res.get("top1_acc", 0.0)), 4),
        }
        print(
            f"[{cfg.run_key}] Screen Rep64K(T={s_len}, mb={eval_mb}): "
            f"Val CE={res['val_ce']:.4f} | Top-1={res.get('top1_acc', 0.0):.2f}%",
            flush=True,
        )
    return results


def _audit_entanglement_safe(
    model: Any,
    cfg: SpeedrunConfig,
    cur_stage: Wave96ProgressiveStage,
    dev: torch.device,
) -> dict[str, Any] | None:
    """Run eval-only `audit_bipartite_entanglement` bypassing compiled trunk so `_eval_last_pre_psi` records."""
    if not hasattr(model, "audit_bipartite_entanglement"):
        return None
    ent_seq = min(512, int(cur_stage.seq_len))
    x_ent, _ = load_rep64k_or_synthetic_pack(ent_seq, cfg.synthetic_tokens, val_shard_path=cfg.val_shard_path)
    x_probe = x_ent[: min(2, max(1, x_ent.size(0)))].to(device=dev, dtype=torch.long)
    comp_fn = getattr(model, "_compiled_backbone_fn", None)
    if comp_fn is not None:
        model._compiled_backbone_fn = None
    try:
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            return dict(model.audit_bipartite_entanglement(x_probe))
    finally:
        if comp_fn is not None:
            model._compiled_backbone_fn = comp_fn


def _finalize_prog_report(
    args: argparse.Namespace,
    adapter: Wave96SpeedrunAdapter,
    cfg: SpeedrunConfig,
    state: _ProgRunState,
    meta: tuple[int, int, str, dict[str, Any], Wave96ProgressiveStage, StandardizedExperimentLogger, Path],
) -> dict[str, Any]:
    """Run final Official `10.49M` + `--eval-seq-lens` evals, save ckpt, and emit JSON report."""
    last_step, total_steps, gpu_name, peek_audit, cur_stage, logger, out_json = meta
    dev = torch.device(cfg.device)
    eval_seq_arg = _parse_int_csv(args.eval_seq_lens) if str(args.eval_seq_lens).strip() else ()
    eval_by_seq = (
        _eval_rep64k_across_seq_lens(adapter, cfg, eval_seq_arg, cur_stage.seq_len, dev) if eval_seq_arg else {}
    )

    off_res: dict[str, Any] | None = None
    if cfg.certify_official_10m and not args.skip_official_10m:
        assert adapter.model is not None
        off_seq = 1024 if cur_stage.seq_len != 1024 and dev.type == "cuda" else cur_stage.seq_len
        if dev.type == "cuda" and off_seq != cur_stage.seq_len:
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()
        off_mb = min(max(1, int(cfg.eval_batch_size)), int(WAVE96_PROG_MICRO_BATCHES.get(off_seq, 8)))
        t_off = time.perf_counter()
        off_res = evaluate_qubit_ensemble_shard0_validation(
            adapter.model,
            val_tokens=cfg.val_shard_path,
            max_eval_tokens=int(cfg.max_eval_10m_tokens),
            batch_size=off_mb,
            seq_len=off_seq,
        )
        state.eval_wall_total_s += max(0.0, time.perf_counter() - t_off)
        logger.log_official_shard0(
            last_step,
            {**off_res, "tokens_M": round(state.tokens_seen / 1.0e6, 4), "train_wall_s": round(state.train_wall_s, 3)},
        )

    assert adapter.model is not None
    ent_audit = _audit_entanglement_safe(adapter.model, cfg, cur_stage, dev)
    if ent_audit is not None:
        print(
            f"[{cfg.run_key}] Eval-Only rho_A Audit (entanglers={ent_audit['num_entanglers']}): "
            f"purity={ent_audit['mean_purity_a']:.4f} | vn_entropy={ent_audit['mean_entropy_a']:.4f}",
            flush=True,
        )
    tokens_m = float(state.tokens_seen) / 1.0e6
    steady_tps = (
        float(state.steady_tokens) / max(1.0e-6, state.steady_wall_s)
        if state.steady_wall_s > 0.0
        else float(state.tokens_seen) / max(1.0e-6, state.train_wall_s)
    )
    avg_tps = float(state.tokens_seen) / max(1.0e-6, state.train_wall_s)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2)) if dev.type == "cuda" else 0.0
    roofline = _collect_model_roofline_telemetry(
        adapter.model, adapter, replace(cfg, seq_len=cur_stage.seq_len, micro_batch_size=cur_stage.micro_batch),
        int(adapter.active_dense_params), cfg.batch_tokens, steady_tps, avg_tps,
    )
    measured: dict[str, Any] = {
        "gpu_name": gpu_name,
        "total_params": int(adapter.total_params),
        "active_dense_params": int(adapter.active_dense_params),
        "total_params_m": round(float(adapter.total_params) / 1.0e6, 4),
        "active_dense_params_m": round(float(adapter.active_dense_params) / 1.0e6, 4),
        "seq_len": int(cur_stage.seq_len),
        "batch_tokens": int(cfg.batch_tokens),
        "steps_completed": int(last_step),
        "total_steps_target": int(total_steps),
        "total_tokens_m": round(tokens_m, 4),
        "compute_tflops": compute_active_dense_tflops(float(adapter.active_dense_params) / 1.0e6, tokens_m),
        "train_wall_s": round(state.train_wall_s, 4),
        "train_wall_min": round(state.train_wall_s / 60.0, 5),
        "eval_wall_total_s": round(state.eval_wall_total_s, 4),
        "total_wall_with_eval_s": round(state.train_wall_s + state.eval_wall_total_s, 4),
        "avg_tok_per_s": round(avg_tps, 1),
        "steady_tok_per_s": round(steady_tps, 1),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "peak_vram_gib": round(peak_vram_mb / 1024.0, 4),
        **roofline,
        "best_rep64k_val_ce": round(state.best_rep64k_ce, 6),
        "eval_rep64k_by_seq_len": eval_by_seq,
        "eval_rep64k_seq1024": eval_by_seq.get("1024", {}).get("val_ce"),
        "best_official_10m_val_ce": round(float(off_res["val_ce"]), 6) if off_res else None,
        "final_official_top1_acc": round(float(off_res.get("top1_acc", 0.0)), 4) if off_res else None,
        "eval_history": state.eval_history or [],
        "bipartite_entanglement": ent_audit,
        "zero_data_peek_audit": peek_audit,
        "zero_data_peek_verified": bool(peek_audit["verified"]),
    }
    status_str = "eval_only" if bool(getattr(args, "eval_only", False)) else (
        "stopped_at_tokens" if args.stop_at_tokens > 0 else "completed"
    )
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "run_key": cfg.run_key,
        "model_name": adapter.name,
        "arch_family": adapter.arch_family,
        "gpu_name": gpu_name,
        "zero_data_peek_legal": True,
        "zero_data_peek_verified": bool(peek_audit["verified"]),
        "speedrun_legal": bool(peek_audit["verified"]),
        "step0_val_ce_65k": round(state.step0_ce, 6),
        "status": status_str,
        "measured": measured,
        "projected_8xh100": None,
    }
    _attach_8xh100_projection(payload, cfg.run_key, gpu_name)
    logger.finalize(extra_summary=payload)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_progressive_or_resumable_speedrun(args: argparse.Namespace) -> dict[str, Any]:
    """Execute progressive-context & checkpoint-resumable Wave 96 AR speedrun."""
    adapter, cfg, out_json = _build_adapter_and_cfg(args, save_ckpt_to_adapter=False)
    dev = torch.device(cfg.device)
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    curriculum = _build_curriculum(args, cfg)
    total_steps = max(1, math.ceil(float(cfg.max_tokens) / float(cfg.batch_tokens)))
    eval_only = bool(getattr(args, "eval_only", False))
    stop_steps = (
        min(total_steps, math.ceil(float(args.stop_at_tokens) / float(cfg.batch_tokens)))
        if int(args.stop_at_tokens) > 0
        else total_steps
    )
    milestones = _parse_int_csv(args.save_milestone_tokens) if str(args.save_milestone_tokens).strip() else ()

    state, train_paths, peek_audit, saved_cursors = _init_or_resume_state(args, adapter, cfg, curriculum, total_steps)
    if eval_only:
        stop_steps = state.start_step
        cur_idx, cur_stage = curriculum.stage_for_step(max(1, state.start_step), total_steps)
    else:
        cur_idx, cur_stage = curriculum.stage_for_step(max(1, state.start_step + 1), total_steps)
    state.stage_idx = cur_idx
    val_pack = _transition_to_stage(adapter, cfg, cur_stage, total_steps, dev)

    max_batch_seqs = max(st.batch_seqs for st in curriculum.stages)
    intent = ExperimentIntentSpec(
        run_key=cfg.run_key,
        wave_id=cfg.wave_id,
        plan_id=cfg.plan_id,
        task_domain="fineweb_speedrun" if cfg.synthetic_tokens <= 0 else "micro_verification",
        hypothesis_intent=cfg.hypothesis_intent,
        architecture_summary=adapter.model_summary,
        hardware_budget=gpu_name,
        arch_family=adapter.arch_family,
        batch_size=cur_stage.batch_seqs,
        seq_len=cur_stage.seq_len,
        total_steps=total_steps,
        target_tokens_M=round(float(total_steps * cfg.batch_tokens) / 1.0e6, 4),
        params_M=round(float(adapter.total_params) / 1.0e6, 4),
        active_dense_params_M=round(float(adapter.active_dense_params) / 1.0e6, 4),
        embed_dim=int(adapter.embed_dim),
        num_layers=int(adapter.num_layers),
        schedule="wsd_progressive" if args.progressive_context else "wsd",
    )
    logger = StandardizedExperimentLogger(
        intent,
        live_logs_dir=DEFAULT_LIVE_LOGS_DIR,
        model_cards_dir=DEFAULT_MODEL_CARDS_DIR,
    )
    if state.start_step == 0:
        logger.log_eval(0, {"tokens_M": 0.0, "val_ce": state.step0_ce, "val_ppl": math.exp(min(20.0, state.step0_ce)), "tok_per_s": 0.0})
        print(f"[{cfg.run_key}] Step 0 | Rep64K(T={cur_stage.seq_len})={state.step0_ce:.4f} | zero_peek={peek_audit['verified']}", flush=True)

    streamer: Any = None
    synth_train: Tensor | None = None
    if not eval_only:
        streamer, synth_train = _create_training_source(cfg, train_paths, max(128, max_batch_seqs))
        if streamer is not None and len(saved_cursors) == len(streamer.stream_cursors):
            streamer.stream_cursors = list(saved_cursors)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    ckpt_path = Path(args.save_ckpt) if args.save_ckpt else None
    last_step = state.start_step
    for step in range(state.start_step + 1, stop_steps + 1):
        last_step = step
        nxt_idx, nxt_stage = curriculum.stage_for_step(step, total_steps)
        if nxt_idx != state.stage_idx:
            print(
                f"[{cfg.run_key}] Stage {state.stage_idx + 1}->{nxt_idx + 1} @ step {step}: "
                f"T={cur_stage.seq_len}->{nxt_stage.seq_len}, mb={nxt_stage.micro_batch}",
                flush=True,
            )
            state.stage_idx = nxt_idx
            cur_stage = nxt_stage
            val_pack = _transition_to_stage(adapter, cfg, cur_stage, total_steps, dev)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_s0 = time.perf_counter()
        batch = _next_train_batch(streamer, synth_train, step, cur_stage.batch_seqs, cur_stage.seq_len)
        lr_mult = adapter.prepare_for_step(step, total_steps)
        loss_t = adapter.step_batch(batch)
        adapter.finalize_step(step, total_steps)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_step = max(1.0e-6, time.perf_counter() - t_s0)

        state.train_wall_s += dt_step
        state.tokens_seen = step * cfg.batch_tokens
        if step > DEFAULT_SPEEDRUN_STEADY_WARMUP_SKIP_STEPS or stop_steps <= DEFAULT_SPEEDRUN_STEADY_WARMUP_SKIP_STEPS:
            state.steady_wall_s += dt_step
            state.steady_tokens += cfg.batch_tokens
        tokens_m = float(state.tokens_seen) / 1.0e6
        steady_tps = (
            float(state.steady_tokens) / max(1.0e-6, state.steady_wall_s)
            if state.steady_wall_s > 0.0
            else float(cfg.batch_tokens) / dt_step
        )

        if step == state.start_step + 1 or (step % max(1, int(args.log_every_steps)) == 0) or step == stop_steps:
            train_ce = float(loss_t.detach())
            step_tps = float(cfg.batch_tokens) / dt_step
            logger.log_step(
                step, train_ce=train_ce, tok_per_s=step_tps,
                lr_mult=lr_mult, elapsed_min=state.train_wall_s / 60.0, tokens_M=tokens_m,
            )
            print(
                f"[{cfg.run_key}] Step {step}/{total_steps} (T={cur_stage.seq_len}, {tokens_m:.3f}M tok) | "
                f"Train CE={train_ce:.4f} | {step_tps:,.1f} tok/s | wall={state.train_wall_s/60.0:.2f}m",
                flush=True,
            )

        need_eval = (state.tokens_seen - state.last_eval_tokens >= cfg.eval_interval_tokens) or (step == stop_steps)
        if need_eval:
            t_ev0 = time.perf_counter()
            rep_dict = _eval_rep64k_dict(adapter, val_pack)
            rep_ce = rep_dict["val_ce"]
            rep_top1 = rep_dict["top1_acc"]
            state.eval_wall_total_s += max(0.0, time.perf_counter() - t_ev0)
            state.best_rep64k_ce = min(state.best_rep64k_ce, rep_ce)
            state.last_eval_tokens = state.tokens_seen
            logger.log_eval(
                step,
                {
                    "tokens_M": tokens_m,
                    "val_ce": rep_ce,
                    "val_ppl": rep_dict["val_ppl"],
                    "top1_acc": rep_top1,
                    "tok_per_s": steady_tps,
                    "elapsed_min": state.train_wall_s / 60.0,
                },
            )
            if state.eval_history is not None:
                state.eval_history.append({"step": step, "tokens_M": round(tokens_m, 4), "seq_len": cur_stage.seq_len, "rep64k_val_ce": round(rep_ce, 6), "rep64k_top1_acc": round(rep_top1, 4)})
            print(f"[{cfg.run_key}] Eval Step {step} ({tokens_m:.3f}M tok, T={cur_stage.seq_len}) | Rep64K CE={rep_ce:.4f} | Top-1={rep_top1:.2f}%", flush=True)

        if ckpt_path is not None and int(args.save_every_steps) > 0 and step % int(args.save_every_steps) == 0 and step < stop_steps:
            _save_run_ckpt(adapter, ckpt_path, step, state, streamer)
        if ckpt_path is not None:
            for m_tok in milestones:
                if state.tokens_seen >= m_tok and state.saved_milestones is not None and m_tok not in state.saved_milestones:
                    state.saved_milestones.add(m_tok)
                    m_path = ckpt_path.with_name(f"{ckpt_path.stem}_m{int(round(m_tok / 1.0e6))}m{ckpt_path.suffix}")
                    _save_run_ckpt(adapter, m_path, step, state, streamer)

    if ckpt_path is not None and not eval_only:
        _save_run_ckpt(adapter, ckpt_path, last_step, state, streamer)

    meta = (last_step, total_steps, gpu_name, peek_audit, cur_stage, logger, out_json)
    payload = _finalize_prog_report(args, adapter, cfg, state, meta)
    if ckpt_path is not None and not eval_only:
        payload["measured"]["checkpoint_path"] = str(ckpt_path)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_standard_speedrun(args: argparse.Namespace) -> dict[str, Any]:
    """Execute standard `SpeedrunHarness` (`run_speedrun_benchmark`) run (`T4-01` compatible)."""
    adapter, cfg, out_json = _build_adapter_and_cfg(args)
    report = run_speedrun_benchmark(adapter, cfg)
    payload = report.to_dict()
    _attach_8xh100_projection(payload, cfg.run_key, report.gpu_name)
    if args.save_ckpt:
        ckpt_p = Path(args.save_ckpt)
        steps_done = int(payload["measured"].get("total_steps", 0))
        tokens_done = int(round(float(payload["measured"].get("total_tokens_m", 0.0)) * 1.0e6))
        adapter.save_checkpoint(ckpt_p, step=steps_done, tokens_seen=tokens_done)
        payload["measured"]["checkpoint_path"] = str(ckpt_p)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wave 96 Quantum-Restored + v75 Progressive AR Speedrun Runner")
    parser.add_argument("--run-key", type=str, default="w96_ar_speedrun")
    parser.add_argument("--wave-id", type=str, default="W96")
    parser.add_argument("--preset", type=str, default="")
    parser.add_argument("--synthetic-tokens", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--batch-tokens", type=int, default=WAVE96_PROG_DEFAULT_BATCH_TOKENS)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--stop-at-tokens", type=int, default=0)
    parser.add_argument("--max-wall-s", type=float, default=0.0)
    parser.add_argument("--eval-interval-tokens", type=int, default=WAVE96_SPEEDRUN_EVAL_INTERVAL_TOKENS)
    parser.add_argument("--log-every-steps", type=int, default=WAVE96_SPEEDRUN_LOG_EVERY_STEPS)
    parser.add_argument("--targets", type=str, default="4.5,4.0,3.5,3.28")
    parser.add_argument("--stop-on-targets", action="store_true")
    parser.add_argument("--skip-official-10m", action="store_true")
    parser.add_argument("--max-eval-10m-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    parser.add_argument("--eval-seq-lens", type=str, default="")
    parser.add_argument("--progressive-context", action="store_true")
    parser.add_argument("--prog-seqs", type=str, default="512,1024,2048")
    parser.add_argument("--prog-fracs", type=str, default="0.20,0.65,1.00")
    parser.add_argument("--mb-512", type=int, default=16)
    parser.add_argument("--mb-1024", type=int, default=8)
    parser.add_argument("--mb-2048", type=int, default=2)
    parser.add_argument("--resume-ckpt", type=str, default="")
    parser.add_argument("--save-ckpt", type=str, default="")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--save-every-steps", type=int, default=WAVE96_SPEEDRUN_SAVE_EVERY_STEPS)
    parser.add_argument("--save-milestone-tokens", type=str, default="65536000")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--muon-lr", type=float, default=WAVE96_ADAPTER_MUON_LR)
    parser.add_argument("--phase-lr", type=float, default=WAVE96_ADAPTER_PHASE_LR)
    parser.add_argument("--head-lr", type=float, default=WAVE96_ADAPTER_HEAD_LR)
    parser.add_argument("--povm-lr", type=float, default=WAVE96_ADAPTER_POVM_LR)
    parser.add_argument("--scalar-lr", type=float, default=WAVE96_ADAPTER_SCALAR_LR)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--json-out", type=str, default="")
    parser.add_argument("--out-json", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    use_prog = bool(
        args.progressive_context
        or args.resume_ckpt
        or int(args.stop_at_tokens) > 0
        or str(args.eval_seq_lens).strip()
        or bool(args.eval_only)
    )
    if use_prog:
        run_progressive_or_resumable_speedrun(args)
    else:
        run_standard_speedrun(args)


if __name__ == "__main__":
    main()
