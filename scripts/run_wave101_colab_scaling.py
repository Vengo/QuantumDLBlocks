#!/usr/bin/env python3
"""Wave 101 Colab `G4 (96 GB)` / `A100 (80 GB)` Scaling Runner (`EXPERIMENT_PLAN_121.md`).

Compatible with `scripts/colab_fleet.py` (`--out-json`) and `scripts/monitor_colab_runs.py`:
1. Automatically bootstraps official `FineWeb` shards (`fineweb_val_000000.bin` + `1..N` train shards)
   via `ensure_official_fineweb_shards_cached` on fresh Colab runtimes.
2. Runs `Wave101ColabQuantumGPT` (`d_c = 1024`, unified `1x(32x32)` bipartite, `512`-phase read-in,
   `VE-128`, `p = 4` Vacuum Homodyne with `beta_span = 64.0`) using our empirically calibrated
   progressive batch ramp (`64K -> 128K -> 256K`) and decoupled `(muon/phase, head)` LR scaling.
3. Saves atomic rolling checkpoints (`--save-every-tokens`) with exact `--resume` support and logs
   `Rep64K` + milestone Official `10,485,760`-token `FineWeb` Shard-0 evaluations live.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.experiment_logger import ExperimentIntentSpec  # noqa: E402
from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
    evaluate_qubit_ensemble_rep64k,
    evaluate_qubit_ensemble_shard0_validation,
)
from qdlblocks.benchmarks.speedrun_adapters import load_rep64k_or_synthetic_pack  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import (  # noqa: E402
    ColabMirroredExperimentLogger,
    ensure_official_fineweb_shards_cached,
)
from qdlblocks.benchmarks.wave96_speedrun_adapter import (  # noqa: E402
    WAVE96_ADAPTER_GRAD_CLIP,
    WAVE96_ADAPTER_HEAD_LR,
    WAVE96_ADAPTER_MUON_LR,
    WAVE96_ADAPTER_PHASE_LR,
    WAVE96_ADAPTER_POVM_LR,
    WAVE96_ADAPTER_SCALAR_LR,
)
from qdlblocks.models.wave100_wide_quantum_gpt import WAVE100_BIPARTITE_MAT_32, WAVE100_HEAD_DIM_FIXED  # noqa: E402
from qdlblocks.models.wave101_colab_quantum_gpt import (  # noqa: E402
    WAVE101_BATCH_STAGE3_TOKENS,
    WAVE101_BETA_SPAN_WIDE,
    WAVE101_DEFAULT_WARMUP_STEPS,
    WAVE101_RAMP_STAGE1_END,
    WAVE101_RAMP_STAGE2_END,
    WAVE101_READOUT_CHUNK_COLAB,
    WAVE101_VE_PHASES_128,
    Wave101ColabQuantumConfig,
    Wave101ColabQuantumGPT,
    Wave101ScheduleSpec,
    apply_wave101_decoupled_lrs_,
    build_wave101_optimizers,
    rescale_beta_raw_for_new_span_,
    resolve_wave101_step_controls,
)
from qdlblocks.optim.wave96_optimizers import Wave96OptConfig, wrap_wave96_phases_  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_121.md Section 4
# ==============================================================================
WAVE101_COLAB_MICRO_BATCH_8L: int = 32
WAVE101_COLAB_MICRO_BATCH_12L: int = 16
WAVE101_WSD_COOLDOWN_FRAC: float = 0.20
WAVE101_DEFAULT_SEQ_LEN: int = 1024
WAVE101_DEFAULT_EVAL_VOCAB_CHUNK: int = 1024
WAVE101_DEFAULT_EVAL_INTERVAL_TOKENS: int = 10_000_000
WAVE101_DEFAULT_SAVE_INTERVAL_TOKENS: int = 50_000_000
WAVE101_DEFAULT_SEED: int = 1337
WAVE101_DEFAULT_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "wave101"


@dataclass(frozen=True)
class Wave101RunConfig:
    """Bundled runtime arguments (`<= 8` fields, Rule 2) for `run_wave101_training`."""

    run_key: str
    model_cfg: Wave101ColabQuantumConfig
    sched_spec: Wave101ScheduleSpec
    seq_len: int
    micro_batch: int
    eval_interval_tokens: int
    save_interval_tokens: int
    official_milestones: tuple[int, ...]


def _parse_milestones(raw: str, target_tokens: int) -> tuple[int, ...]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    vals = [v for v in vals if 0 < v < target_tokens]
    return tuple(sorted(set(vals)))


def _estimate_total_steps(spec: Wave101ScheduleSpec) -> int:
    t1 = min(spec.target_tokens, spec.stage1_end_tokens)
    t2 = max(0, min(spec.target_tokens, spec.stage2_end_tokens) - t1)
    t3 = max(0, spec.target_tokens - t1 - t2)
    b1 = min(65_536, spec.max_batch_tokens)
    b2 = min(131_072, spec.max_batch_tokens)
    b3 = min(262_144, spec.max_batch_tokens)
    return int(math.ceil(t1 / b1) + math.ceil(t2 / b2) + math.ceil(t3 / b3))


def _save_atomic_checkpoint(
    ckpt_path: Path,
    model: Wave101ColabQuantumGPT,
    muon_opt: Any,
    adam_opt: Any,
    state_meta: dict[str, Any],
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "muon_opt": muon_opt.state_dict(),
            "adam_opt": adam_opt.state_dict(),
            "cfg": model.cfg.__dict__,
            "meta": state_meta,
        },
        tmp_path,
    )
    tmp_path.replace(ckpt_path)


def _auto_resolve_micro_batch(req_mb: int, num_layers: int, device: torch.device) -> int:
    if req_mb > 0:
        return int(req_mb)
    if device.type != "cuda":
        return 2
    vram_gb = float(torch.cuda.get_device_properties(device).total_memory) / float(1024**3)
    if vram_gb >= 70.0:
        return WAVE101_COLAB_MICRO_BATCH_8L if num_layers <= 8 else WAVE101_COLAB_MICRO_BATCH_12L
    if vram_gb >= 35.0:
        return 16 if num_layers <= 8 else 8
    return 4 if num_layers <= 8 else 2


def _run_official_eval(
    model: Wave101ColabQuantumGPT,
    eval_batch: int,
    seq_len: int,
    eval_vocab_chunk: int,
    rep_pack: Any,
    device: torch.device,
) -> dict[str, Any]:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.eval()
    model.prepare_eval_cache()
    t0 = time.perf_counter()
    off = evaluate_qubit_ensemble_shard0_validation(
        model,
        val_tokens=DEFAULT_FINEWEB_VAL_PATH,
        max_eval_tokens=DEFAULT_SHARD0_VAL_TOKENS,
        batch_size=eval_batch,
        seq_len=seq_len,
        eval_vocab_chunk_size=eval_vocab_chunk,
    )
    ev_s = time.perf_counter() - t0
    probe_x = rep_pack[0][:2, :seq_len].to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        h_probe = model.forward_features(probe_x)
        r_diag = model.readout.inspect_readout_telemetry(h_probe)
        e_diag = model.audit_bipartite_entanglement(probe_x)
    model.readout.clear_eval_cache()
    model.train()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "val_ce": round(float(off["val_ce"]), 6),
        "val_ppl": round(float(off["val_ppl"]), 4),
        "top1_acc": round(float(off["top1_acc"]), 4),
        "eval_wall_s": round(ev_s, 2),
        "readout_telemetry": r_diag,
        "bipartite_entanglement": e_diag,
    }


def run_wave101_training(
    run_cfg: Wave101RunConfig,
    out_json: Path | None,
    ckpt_dir: Path,
    resume_path: Path | None,
    eval_vocab_chunk: int,
    seed: int,
    skip_official_10m: bool = False,
) -> dict[str, Any]:
    """Execute Wave 101 progressive-batch FineWeb scaling run (`<= 8` args)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
    torch._dynamo.reset()

    n_shards = max(1, min(9, int(math.ceil(float(run_cfg.sched_spec.target_tokens) / 90_000_000.0))))
    shard_paths = ensure_official_fineweb_shards_cached(max_shards=n_shards)

    eff_mb = _auto_resolve_micro_batch(run_cfg.micro_batch, run_cfg.model_cfg.num_layers, device)
    model = Wave101ColabQuantumGPT(run_cfg.model_cfg).to(device)
    p_stats = model.count_parameter_breakdown()
    rep_pack = load_rep64k_or_synthetic_pack(run_cfg.seq_len, 0, val_shard_path=DEFAULT_FINEWEB_VAL_PATH)

    muon_opt, adam_opt = build_wave101_optimizers(
        model,
        Wave96OptConfig(
            muon_lr=WAVE96_ADAPTER_MUON_LR,
            phase_lr=WAVE96_ADAPTER_PHASE_LR,
            head_lr=WAVE96_ADAPTER_HEAD_LR,
            povm_lr=WAVE96_ADAPTER_POVM_LR,
            scalar_lr=WAVE96_ADAPTER_SCALAR_LR,
            use_compile=(device.type == "cuda"),
        ),
    )

    step = 0
    tokens_seen = 0
    stream_seq_cursor = 0
    train_wall_s = 0.0
    milestones_done: set[int] = set()
    official_history: list[dict[str, Any]] = []

    if resume_path is not None and resume_path.exists():
        blob = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(blob["model"], strict=True)
        muon_opt.load_state_dict(blob["muon_opt"])
        adam_opt.load_state_dict(blob["adam_opt"])
        old_span = float(blob.get("cfg", {}).get("beta_span", run_cfg.model_cfg.beta_span))
        if abs(old_span - float(run_cfg.model_cfg.beta_span)) > 1.0e-9:
            rescale_beta_raw_for_new_span_(model, old_span, float(run_cfg.model_cfg.beta_span))
            print(
                f"[{run_cfg.run_key}] Zero-shock beta_span rescale {old_span:.1f} -> {run_cfg.model_cfg.beta_span:.1f}",
                flush=True,
            )
        meta = blob.get("meta", {})
        step = int(meta.get("step", 0))
        tokens_seen = int(meta.get("tokens_seen", 0))
        stream_seq_cursor = int(meta.get("stream_seq_cursor", 0))
        train_wall_s = float(meta.get("train_wall_s", 0.0))
        milestones_done = set(int(m) for m in meta.get("milestones_done", []))
        official_history = list(meta.get("official_history", []))
        del blob
        print(f"[{run_cfg.run_key}] Resumed from {resume_path} at step={step}, tokens={tokens_seen/1e6:.2f}M", flush=True)

    est_total_steps = _estimate_total_steps(run_cfg.sched_spec)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    intent = ExperimentIntentSpec(
        run_key=run_cfg.run_key,
        wave_id="W101",
        plan_id="EXPERIMENT_PLAN_121",
        task_domain="fineweb_speedrun",
        hypothesis_intent=(
            f"Power-of-2 d_c={run_cfg.model_cfg.complex_dim} unified 32x32 bipartite + beta_span="
            f"{run_cfg.model_cfg.beta_span:.0f} scales to {run_cfg.sched_spec.target_tokens/1e6:.0f}M tokens "
            f"with progressive 64K->128K->256K batch ramp on {gpu_name}."
        ),
        architecture_summary=(
            f"Wave101ColabQuantumGPT {run_cfg.model_cfg.num_layers}L d_c={run_cfg.model_cfg.complex_dim} "
            f"unified 32x32 bipartite + 512ph ReadIn + VE-{run_cfg.model_cfg.ve_num_phases} + "
            f"4x Stiefel Kerr + p=4 Vacuum Homodyne (beta_span={run_cfg.model_cfg.beta_span:.0f})"
        ),
        hardware_budget=gpu_name,
        batch_size=run_cfg.sched_spec.max_batch_tokens // run_cfg.seq_len,
        seq_len=run_cfg.seq_len,
        total_steps=est_total_steps,
        target_tokens_M=round(run_cfg.sched_spec.target_tokens / 1.0e6, 2),
        params_M=round(p_stats["total_params"] / 1.0e6, 2),
        active_dense_params_M=round((p_stats["trunk_params"] + p_stats["readout_params"]) / 1.0e6, 2),
        embed_dim=run_cfg.model_cfg.complex_dim,
        num_layers=run_cfg.model_cfg.num_layers,
        schedule="wave101_ramp_wsd",
    )
    logger = ColabMirroredExperimentLogger(intent, out_json_path=out_json)

    if step == 0:
        model.eval()
        model.prepare_eval_cache()
        s0 = evaluate_qubit_ensemble_rep64k(
            model,
            eval_pack=rep_pack,
            seq_len=run_cfg.seq_len,
            batch_size=min(eff_mb, 8),
            eval_vocab_chunk_size=eval_vocab_chunk,
        )
        model.readout.clear_eval_cache()
        logger.log_eval(
            0,
            {
                "val_ce": float(s0["val_ce"]),
                "top1_acc": float(s0["top1_acc"]),
                "tokens_M": 0.0,
                "eval_scope": "rep64k",
                "zero_data_peek": True,
            },
        )
        print(
            f"[{run_cfg.run_key}] Step 0 Rep64K={float(s0['val_ce']):.4f} "
            f"(zero_data_peek=True, total={p_stats['total_params']/1e6:.2f}M, "
            f"beta_max={model.beta_max_theoretical:.2f}, mb={eff_mb})",
            flush=True,
        )

    max_batch_seqs = max(64, run_cfg.sched_spec.max_batch_tokens // run_cfg.seq_len)
    streamer = BOSAlignedMultiShardStreamer(shard_paths=shard_paths, max_streams=max_batch_seqs)

    model.train()
    model.enable_compiled_backbone(dynamic=False)
    last_eval_tok = tokens_seen
    last_save_tok = tokens_seen
    steady_wall_s, steady_tokens, nan_steps = 0.0, 0, 0

    while tokens_seen < run_cfg.sched_spec.target_tokens:
        step += 1
        ctrl = resolve_wave101_step_controls(step, tokens_seen, run_cfg.sched_spec)
        apply_wave101_decoupled_lrs_(muon_opt, adam_opt, ctrl)

        grad_accum = max(1, ctrl.batch_tokens // (eff_mb * run_cfg.seq_len))
        batch_seqs = eff_mb * grad_accum
        step_tokens = batch_seqs * run_cfg.seq_len

        xb_full, yb_full, _ = streamer.sample_sequential_batch(
            step_idx=stream_seq_cursor,
            batch_size=batch_seqs,
            seq_len=run_cfg.seq_len,
            device=torch.device("cpu"),
        )
        stream_seq_cursor += 1

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        muon_opt.zero_grad(set_to_none=True)
        adam_opt.zero_grad(set_to_none=True)
        step_loss_acc = 0.0
        last_y: torch.Tensor | None = None
        for ga in range(grad_accum):
            s0_i, s1_i = ga * eff_mb, (ga + 1) * eff_mb
            x_mb = xb_full[s0_i:s1_i].to(device, non_blocking=True)
            y_mb = yb_full[s0_i:s1_i].to(device, non_blocking=True)
            last_y = y_mb
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, _ = model.forward_loss(x_mb, y_mb)
            (loss / float(grad_accum)).backward()
            step_loss_acc += float(loss.detach()) / float(grad_accum)

        if not math.isfinite(step_loss_acc):
            nan_steps += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), WAVE96_ADAPTER_GRAD_CLIP)
        muon_opt.step()
        adam_opt.step()
        wrap_wave96_phases_(model)
        if last_y is not None:
            model.update_zipf_from_step_targets_(last_y)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_s = time.perf_counter() - t0
        train_wall_s += dt_s
        tokens_seen += step_tokens
        if step > 5:
            steady_wall_s += dt_s
            steady_tokens += step_tokens

        if step % 10 == 0 or tokens_seen >= run_cfg.sched_spec.target_tokens:
            tps_cur = float(step_tokens) / max(dt_s, 1.0e-9)
            logger.log_step(
                step=step,
                train_ce=step_loss_acc,
                tok_per_s=tps_cur,
                lr_mult=ctrl.muon_lr_mult,
                consumed_tokens=tokens_seen,
            )

        if (tokens_seen - last_eval_tok) >= run_cfg.eval_interval_tokens or tokens_seen >= run_cfg.sched_spec.target_tokens:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            model.eval()
            model.prepare_eval_cache()
            rep = evaluate_qubit_ensemble_rep64k(
                model,
                eval_pack=rep_pack,
                seq_len=run_cfg.seq_len,
                batch_size=min(eff_mb, 8),
                eval_vocab_chunk_size=eval_vocab_chunk,
            )
            model.readout.clear_eval_cache()
            model.train()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            logger.log_eval(
                step,
                {
                    "val_ce": float(rep["val_ce"]),
                    "top1_acc": float(rep["top1_acc"]),
                    "tokens_M": round(tokens_seen / 1.0e6, 3),
                    "eval_scope": "rep64k",
                    "batch_tokens": step_tokens,
                    "wall_min": round(train_wall_s / 60.0, 2),
                },
            )
            last_eval_tok = tokens_seen

        for ms_tok in run_cfg.official_milestones:
            if tokens_seen >= ms_tok and ms_tok not in milestones_done:
                off_m = _run_official_eval(model, min(eff_mb, 8), run_cfg.seq_len, eval_vocab_chunk, rep_pack, device)
                off_m["tokens_seen"] = tokens_seen
                off_m["step"] = step
                off_m["wall_min"] = round(train_wall_s / 60.0, 2)
                official_history.append(off_m)
                milestones_done.add(ms_tok)
                logger.log_eval(
                    step,
                    {
                        "val_ce": off_m["val_ce"],
                        "top1_acc": off_m["top1_acc"],
                        "tokens_M": round(tokens_seen / 1.0e6, 3),
                        "eval_scope": "official_10m",
                        "beta_eff": off_m["readout_telemetry"]["beta_eff"],
                        "entropy_a": off_m["bipartite_entanglement"]["bipartite_mean_entropy_a"],
                    },
                )

        if (tokens_seen - last_save_tok) >= run_cfg.save_interval_tokens:
            _save_atomic_checkpoint(
                ckpt_dir / f"{run_cfg.run_key}_latest.pt",
                model,
                muon_opt,
                adam_opt,
                {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "stream_seq_cursor": stream_seq_cursor,
                    "train_wall_s": train_wall_s,
                    "milestones_done": sorted(milestones_done),
                    "official_history": official_history,
                },
            )
            last_save_tok = tokens_seen

    if skip_official_10m:
        final_off: dict[str, Any] = {"val_ce": 0.0, "val_ppl": 0.0, "top1_acc": 0.0, "skipped": True}
    else:
        final_off = _run_official_eval(model, min(eff_mb, 8), run_cfg.seq_len, eval_vocab_chunk, rep_pack, device)
        final_off["tokens_seen"] = tokens_seen
        final_off["step"] = step
        final_off["wall_min"] = round(train_wall_s / 60.0, 2)
        official_history.append(final_off)
        logger.log_eval(
            step,
            {
                "val_ce": final_off["val_ce"],
                "top1_acc": final_off["top1_acc"],
                "tokens_M": round(tokens_seen / 1.0e6, 3),
                "eval_scope": "official_10m",
                "beta_eff": final_off["readout_telemetry"]["beta_eff"],
                "entropy_a": final_off["bipartite_entanglement"]["bipartite_mean_entropy_a"],
            },
        )

    final_ckpt = ckpt_dir / f"{run_cfg.run_key}_final.pt"
    _save_atomic_checkpoint(
        final_ckpt,
        model,
        muon_opt,
        adam_opt,
        {
            "step": step,
            "tokens_seen": tokens_seen,
            "stream_seq_cursor": stream_seq_cursor,
            "train_wall_s": train_wall_s,
            "milestones_done": sorted(milestones_done),
            "official_history": official_history,
        },
    )

    steady_tps = float(steady_tokens) / max(steady_wall_s, 1.0e-9)
    peak_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    summary = {
        "run_key": run_cfg.run_key,
        "hardware": gpu_name,
        "params": p_stats,
        "tokens_seen": tokens_seen,
        "steps": step,
        "micro_batch": eff_mb,
        "train_wall_min": round(train_wall_s / 60.0, 2),
        "steady_tok_per_s": round(steady_tps, 1),
        "peak_vram_mib": round(peak_mib, 1),
        "nan_steps": nan_steps,
        "official_10m_final": final_off,
        "official_history": official_history,
        "checkpoint": str(final_ckpt),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    del model, muon_opt, adam_opt, streamer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave 101 Colab G4/A100 Progressive-Batch Scaling Runner")
    parser.add_argument("--run-key", type=str, default="w101_g4_8l_d1024_350m")
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--complex-dim", type=int, default=1024)
    parser.add_argument("--ve-num-phases", type=int, default=WAVE101_VE_PHASES_128)
    parser.add_argument("--beta-span", type=float, default=WAVE101_BETA_SPAN_WIDE)
    parser.add_argument("--readout-chunk-tokens", type=int, default=WAVE101_READOUT_CHUNK_COLAB)
    parser.add_argument("--seq-len", type=int, default=WAVE101_DEFAULT_SEQ_LEN)
    parser.add_argument("--target-tokens", type=int, default=350_000_000)
    parser.add_argument("--stage2-end-tokens", type=int, default=WAVE101_RAMP_STAGE2_END)
    parser.add_argument("--max-batch-tokens", type=int, default=WAVE101_BATCH_STAGE3_TOKENS)
    parser.add_argument("--micro-batch-size", type=int, default=0)
    parser.add_argument("--warmup-steps", type=int, default=WAVE101_DEFAULT_WARMUP_STEPS)
    parser.add_argument("--cooldown-fraction", type=float, default=WAVE101_WSD_COOLDOWN_FRAC)
    parser.add_argument("--eval-interval-tokens", type=int, default=WAVE101_DEFAULT_EVAL_INTERVAL_TOKENS)
    parser.add_argument("--save-every-tokens", type=int, default=WAVE101_DEFAULT_SAVE_INTERVAL_TOKENS)
    parser.add_argument("--official-milestones", type=str, default="65536000,200000000")
    parser.add_argument("--eval-vocab-chunk", type=int, default=WAVE101_DEFAULT_EVAL_VOCAB_CHUNK)
    parser.add_argument("--ckpt-dir", type=Path, default=WAVE101_DEFAULT_CKPT_DIR)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--skip-official-10m", action="store_true")
    parser.add_argument("--seed", type=int, default=WAVE101_DEFAULT_SEED)
    args = parser.parse_args()

    cuda_on = torch.cuda.is_available()
    model_cfg = Wave101ColabQuantumConfig(
        complex_dim=int(args.complex_dim),
        num_layers=int(args.num_layers),
        num_heads=int(args.complex_dim) // WAVE100_HEAD_DIM_FIXED,
        ve_num_phases=int(args.ve_num_phases),
        bipartite_mat_dim=WAVE100_BIPARTITE_MAT_32 if int(args.complex_dim) == 1024 else 16,
        beta_span=float(args.beta_span),
        max_seq_len=max(2048, int(args.seq_len)),
        readout_chunk_tokens=int(args.readout_chunk_tokens),
        bfloat16_weights=cuda_on,
        use_triton_attn=cuda_on,
        use_triton_ce=cuda_on,
    )
    sched_spec = Wave101ScheduleSpec(
        target_tokens=int(args.target_tokens),
        warmup_steps=int(args.warmup_steps),
        cooldown_fraction=float(args.cooldown_fraction),
        stage1_end_tokens=WAVE101_RAMP_STAGE1_END,
        stage2_end_tokens=int(args.stage2_end_tokens),
        max_batch_tokens=int(args.max_batch_tokens),
    )
    run_cfg = Wave101RunConfig(
        run_key=str(args.run_key),
        model_cfg=model_cfg,
        sched_spec=sched_spec,
        seq_len=int(args.seq_len),
        micro_batch=int(args.micro_batch_size),
        eval_interval_tokens=int(args.eval_interval_tokens),
        save_interval_tokens=int(args.save_every_tokens),
        official_milestones=_parse_milestones(args.official_milestones, int(args.target_tokens)),
    )
    summary = run_wave101_training(
        run_cfg=run_cfg,
        out_json=args.out_json,
        ckpt_dir=args.ckpt_dir,
        resume_path=args.resume,
        eval_vocab_chunk=int(args.eval_vocab_chunk),
        seed=int(args.seed),
        skip_official_10m=bool(args.skip_official_10m),
    )
    print(
        f"[wave101] DONE {summary['run_key']}: Official 10.49M Val CE = "
        f"{summary['official_10m_final']['val_ce']:.6f} (Top-1={summary['official_10m_final']['top1_acc']:.2f}%, "
        f"tok/s={summary['steady_tok_per_s']:.1f}, wall={summary['train_wall_min']:.2f}m)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
