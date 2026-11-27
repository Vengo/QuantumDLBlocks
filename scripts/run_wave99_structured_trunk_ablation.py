#!/usr/bin/env python3
"""Wave 99 Constant-LR Structured Trunk & 512-Phase Read-In Shootout Runner (`EXPERIMENT_PLAN_119.md`).

Supports:
1. `--stage gate`: Hardware MFU (`>= 50%` BF16 MFU), `0` Dynamo graph breaks, `tok/s`, parameter
   breakdown, and optimizer overhead (`<= 5%`) across Wave 99 arms.
2. `--stage phase1`: Constant-LR (linear warmup + `1.0` plateau, zero cooldown) shootout comparing
   `512`-phase read-in (`25.76 MB` `int8`) and exact iso-FLOP structured quantum MLPs (`Dense 4.0x`,
   `Macro-Arrowhead 7.0x`, `Macro-Block-Tridiagonal TEBD 8.0x`) on `Rep64K` and Official `10.49M`
   FineWeb Shard-0 validation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
    evaluate_qubit_ensemble_rep64k,
    evaluate_qubit_ensemble_shard0_validation,
)
from qdlblocks.benchmarks.speedrun_adapters import load_rep64k_or_synthetic_pack  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import (  # noqa: E402
    BOSAlignedMultiShardStreamer,
    discover_available_fineweb_shards,
)
from qdlblocks.benchmarks.wave96_speedrun_adapter import (  # noqa: E402
    WAVE96_ADAPTER_GRAD_CLIP,
    WAVE96_ADAPTER_HEAD_LR,
    WAVE96_ADAPTER_MUON_LR,
    WAVE96_ADAPTER_PHASE_LR,
    WAVE96_ADAPTER_POVM_LR,
    WAVE96_ADAPTER_SCALAR_LR,
    WAVE96_ADAPTER_WARMUP_STEPS,
)
from qdlblocks.layers.wave99_structured_quantum_blocks import (  # noqa: E402
    Wave99MLPMode,
    Wave99ReadInMode,
)
from qdlblocks.models.wave99_structured_trunk_gpt import (  # noqa: E402
    Wave99StructuredTrunkConfig,
    Wave99StructuredTrunkGPT,
    build_wave99_optimizers,
)
from qdlblocks.optim.wave96_optimizers import Wave96OptConfig, wrap_wave96_phases_  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_119.md Section 3
# ==============================================================================
WAVE99_PEAK_BF16_TFLOPS_5060TI: float = 58.0
WAVE99_GATE_WARMUP_STEPS: int = 3
WAVE99_GATE_BENCH_STEPS: int = 5
WAVE99_DEFAULT_SEQ_LEN: int = 1024
WAVE99_DEFAULT_BATCH_TOKENS: int = 65_536
WAVE99_DEFAULT_MICRO_BATCH: int = 8
WAVE99_ABLATION_TOKENS: int = 16_384_000
WAVE99_ABLATION_EVAL_INTERVAL: int = 4_096_000
WAVE99_EVAL_VOCAB_CHUNK: int = 1024
WAVE99_DEFAULT_SEED: int = 1337


@dataclass(frozen=True)
class Wave99ArmSpec:
    """Declarative specification for one Wave 99 shootout arm (`<= 8` fields, Rule 2)."""

    arm_name: str
    readin_mode: Wave99ReadInMode
    mlp_mode: Wave99MLPMode


WAVE99_ARMS: dict[str, Wave99ArmSpec] = {
    "w99_arm1_readin512": Wave99ArmSpec(
        "w99_arm1_readin512",
        Wave99ReadInMode.LIFTED_512_STIEFEL,
        Wave99MLPMode.STIEFEL_QUAD_KERR_4X,
    ),
    "w99_arm2_dense6x_mlp": Wave99ArmSpec(
        "w99_arm2_dense6x_mlp",
        Wave99ReadInMode.LIFTED_256_STIEFEL,
        Wave99MLPMode.STIEFEL_QUAD_KERR_6X,
    ),
    "w99_arm3_arrowhead7x_mlp": Wave99ArmSpec(
        "w99_arm3_arrowhead7x_mlp",
        Wave99ReadInMode.LIFTED_256_STIEFEL,
        Wave99MLPMode.ARROWHEAD_STIEFEL_KERR_7X,
    ),
    "w99_arm4_blocktridiag8x_mlp": Wave99ArmSpec(
        "w99_arm4_blocktridiag8x_mlp",
        Wave99ReadInMode.LIFTED_256_STIEFEL,
        Wave99MLPMode.BLOCK_TRIDIAG_TEBD_8X,
    ),
    "w99_arm5_512_dense6x": Wave99ArmSpec(
        "w99_arm5_512_dense6x",
        Wave99ReadInMode.LIFTED_512_STIEFEL,
        Wave99MLPMode.STIEFEL_QUAD_KERR_6X,
    ),
    "w99_arm5_512_arrowhead7x": Wave99ArmSpec(
        "w99_arm5_512_arrowhead7x",
        Wave99ReadInMode.LIFTED_512_STIEFEL,
        Wave99MLPMode.ARROWHEAD_STIEFEL_KERR_7X,
    ),
    "w99_arm5_512_blocktridiag8x": Wave99ArmSpec(
        "w99_arm5_512_blocktridiag8x",
        Wave99ReadInMode.LIFTED_512_STIEFEL,
        Wave99MLPMode.BLOCK_TRIDIAG_TEBD_8X,
    ),
}


def _warmup_const_mult(step: int, total_steps: int) -> float:
    warm = min(WAVE96_ADAPTER_WARMUP_STEPS, max(1, total_steps // 10))
    return float(step) / float(max(1, warm)) if step <= warm else 1.0


def _set_opt_scale(muon_opt: Any, adam_opt: Any, base_lrs: tuple[list[float], list[float]], scale: float) -> None:
    for g, b_lr in zip(muon_opt.param_groups, base_lrs[0], strict=True):
        g["lr"] = b_lr * scale
    for g, b_lr in zip(adam_opt.param_groups, base_lrs[1], strict=True):
        g["lr"] = b_lr * scale


def _build_cfg(spec: Wave99ArmSpec, cuda_on: bool, seq_len: int) -> Wave99StructuredTrunkConfig:
    return Wave99StructuredTrunkConfig(
        readin_mode=spec.readin_mode,
        mlp_mode=spec.mlp_mode,
        max_seq_len=max(2048, int(seq_len)),
        bfloat16_weights=cuda_on,
        use_triton_attn=cuda_on,
        use_triton_ce=cuda_on,
    )


def _measure_step_flops(spec: Wave99ArmSpec, seq_len: int, micro_batch: int) -> tuple[float, dict[str, int]]:
    cpu_cfg = Wave99StructuredTrunkConfig(
        readin_mode=spec.readin_mode,
        mlp_mode=spec.mlp_mode,
        max_seq_len=max(2048, int(seq_len)),
        readout_chunk_tokens=min(4096, int(seq_len)),
        bfloat16_weights=False,
        use_triton_attn=False,
        use_triton_ce=False,
    )
    m_cpu = Wave99StructuredTrunkGPT(cpu_cfg)
    p_stats = m_cpu.count_parameter_breakdown()
    x = torch.randint(0, 50000, (1, seq_len), dtype=torch.long)
    y = torch.randint(0, 50000, (1, seq_len), dtype=torch.long)
    with FlopCounterMode(display=False) as fc:
        loss, _ = m_cpu.forward_loss(x, y)
        loss.backward()
    flops_1 = float(fc.get_total_flops())
    del m_cpu, x, y, loss
    return flops_1 * float(micro_batch), p_stats


def run_single_gate(spec: Wave99ArmSpec, seq_len: int, batch_tokens: int, micro_batch: int) -> dict[str, Any]:
    """Run Phase-0 MFU, graph-break, parameter breakdown, and optimizer-overhead gate."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(WAVE99_DEFAULT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(WAVE99_DEFAULT_SEED)
        torch.cuda.reset_peak_memory_stats(device)
    torch._dynamo.reset()

    cfg = _build_cfg(spec, device.type == "cuda", seq_len)
    grad_accum = max(1, batch_tokens // (micro_batch * seq_len))
    flops_mb, p_stats = _measure_step_flops(spec, seq_len, micro_batch)
    flops_step = flops_mb * float(grad_accum)
    gc.collect()

    model = Wave99StructuredTrunkGPT(cfg).to(device)
    model.enable_compiled_backbone(dynamic=False)
    muon_opt, adam_opt = build_wave99_optimizers(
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

    x_b = torch.randint(0, 50000, (micro_batch, seq_len), device=device, dtype=torch.long)
    y_b = torch.randint(0, 50000, (micro_batch, seq_len), device=device, dtype=torch.long)
    step_times, opt_times = [], []
    for it in range(WAVE99_GATE_WARMUP_STEPS + WAVE99_GATE_BENCH_STEPS):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        muon_opt.zero_grad(set_to_none=True)
        adam_opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, _ = model.forward_loss(x_b, y_b)
            (loss / float(grad_accum)).backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_o0 = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(model.parameters(), WAVE96_ADAPTER_GRAD_CLIP)
        muon_opt.step()
        adam_opt.step()
        wrap_wave96_phases_(model)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        if it >= WAVE99_GATE_WARMUP_STEPS:
            step_times.append(t1 - t0)
            opt_times.append(t1 - t_o0)

    mean_s = sum(step_times) / float(max(1, len(step_times)))
    mean_o = sum(opt_times) / float(max(1, len(opt_times)))
    eff_toks = micro_batch * seq_len * grad_accum
    tps = float(eff_toks) / mean_s
    tflops = (flops_step / mean_s) / 1.0e12
    mfu = tflops / WAVE99_PEAK_BF16_TFLOPS_5060TI
    peak_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    model.disable_compiled_backbone()
    torch._dynamo.reset()
    gc.collect()
    idx_ex = torch.randint(0, 50000, (1, seq_len), device=device, dtype=torch.long)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        breaks = int(torch._dynamo.explain(model._run_ar_trunk_eager)(idx_ex).graph_break_count)
    del idx_ex, model, muon_opt, adam_opt, x_b, y_b
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm_name": spec.arm_name,
        "readin_mode": spec.readin_mode.value,
        "mlp_mode": spec.mlp_mode.value,
        "params": p_stats,
        "graph_breaks": breaks,
        "step_ms": round(mean_s * 1000.0, 2),
        "opt_frac": round(mean_o / max(mean_s, 1.0e-9), 4),
        "tok_per_s": round(tps, 1),
        "tflops": round(tflops, 2),
        "bf16_mfu": round(mfu, 4),
        "peak_vram_mib": round(peak_mib, 1),
        "gate_pass": bool(breaks == 0 and mfu >= 0.50 and (mean_o / max(mean_s, 1.0e-9)) <= 0.05),
    }


def run_ablation_arm(
    spec: Wave99ArmSpec,
    max_tokens: int,
    seq_len: int,
    batch_tokens: int,
    micro_batch: int,
    skip_official_10m: bool = False,
) -> dict[str, Any]:
    """Train one constant-LR zero-data-peek Wave 99 arm + Official `10.49M` Shard-0 eval."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(WAVE99_DEFAULT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(WAVE99_DEFAULT_SEED)
        torch.cuda.reset_peak_memory_stats(device)
    torch._dynamo.reset()

    cfg = _build_cfg(spec, device.type == "cuda", seq_len)
    grad_accum = max(1, batch_tokens // (micro_batch * seq_len))
    eff_batch_tokens = micro_batch * seq_len * grad_accum
    total_steps = max(1, int(math.ceil(float(max_tokens) / float(eff_batch_tokens))))

    model = Wave99StructuredTrunkGPT(cfg).to(device)
    p_stats = model.count_parameter_breakdown()
    rep_pack = load_rep64k_or_synthetic_pack(seq_len, 0, val_shard_path=DEFAULT_FINEWEB_VAL_PATH)

    model.eval()
    model.prepare_eval_cache()
    step0_rep = evaluate_qubit_ensemble_rep64k(
        model, eval_pack=rep_pack, seq_len=seq_len, batch_size=micro_batch, eval_vocab_chunk_size=WAVE99_EVAL_VOCAB_CHUNK
    )
    step0_ce = float(step0_rep["val_ce"])
    model.readout.clear_eval_cache()
    print(f"[{spec.arm_name}] Step 0 Rep64K={step0_ce:.4f} (zero_data_peek=True, total_params={p_stats['total_params']/1e6:.2f}M)", flush=True)

    batch_seqs = micro_batch * grad_accum
    max_shards = max(1, min(9, int(math.ceil(float(max_tokens) / 90_000_000.0))))
    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=discover_available_fineweb_shards(max_shards=max_shards),
        max_streams=max(64, batch_seqs),
    )

    model.train()
    model.enable_compiled_backbone(dynamic=False)
    muon_opt, adam_opt = build_wave99_optimizers(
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
    base_lrs = (
        [float(g["lr"]) for g in muon_opt.param_groups],
        [float(g["lr"]) for g in adam_opt.param_groups],
    )

    eval_history: list[dict[str, Any]] = [{"step": 0, "tokens": 0, "rep64k_ce": round(step0_ce, 6)}]
    train_wall_s, steady_wall_s, steady_tokens, tokens_seen, last_eval_tok, nan_steps = 0.0, 0.0, 0, 0, 0, 0

    for step in range(1, total_steps + 1):
        lr_mult = _warmup_const_mult(step, total_steps)
        _set_opt_scale(muon_opt, adam_opt, base_lrs, lr_mult)
        xb_full, yb_full, _ = streamer.sample_sequential_batch(
            step_idx=step - 1, batch_size=batch_seqs, seq_len=seq_len, device=torch.device("cpu")
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        muon_opt.zero_grad(set_to_none=True)
        adam_opt.zero_grad(set_to_none=True)
        step_loss_acc = 0.0
        last_y: torch.Tensor | None = None
        for ga in range(grad_accum):
            s0, s1 = ga * micro_batch, (ga + 1) * micro_batch
            x_mb = xb_full[s0:s1].to(device, non_blocking=True)
            y_mb = yb_full[s0:s1].to(device, non_blocking=True)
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
        tokens_seen += eff_batch_tokens
        if step > 5:
            steady_wall_s += dt_s
            steady_tokens += eff_batch_tokens

        if step % 25 == 0 or step == total_steps:
            tps_cur = float(eff_batch_tokens) / max(dt_s, 1.0e-9)
            print(
                f"[{spec.arm_name}] step {step}/{total_steps} tok={tokens_seen/1e6:.2f}M "
                f"loss={step_loss_acc:.4f} lr_mult={lr_mult:.3f} tok/s={tps_cur:.1f}",
                flush=True,
            )

        if (tokens_seen - last_eval_tok) >= WAVE99_ABLATION_EVAL_INTERVAL or step == total_steps:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            model.eval()
            model.prepare_eval_cache()
            rep = evaluate_qubit_ensemble_rep64k(
                model,
                eval_pack=rep_pack,
                seq_len=seq_len,
                batch_size=micro_batch,
                eval_vocab_chunk_size=WAVE99_EVAL_VOCAB_CHUNK,
            )
            rep_ce = float(rep["val_ce"])
            eval_history.append(
                {"step": step, "tokens": tokens_seen, "wall_min": round(train_wall_s / 60.0, 2), "rep64k_ce": round(rep_ce, 6)}
            )
            print(f"[{spec.arm_name}]   -> Rep64K @ {tokens_seen/1e6:.2f}M = {rep_ce:.4f} (top1={float(rep['top1_acc']):.2f}%)", flush=True)
            model.readout.clear_eval_cache()
            model.train()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            last_eval_tok = tokens_seen

    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.eval()
    model.prepare_eval_cache()
    probe_x = rep_pack[0][:2, :seq_len].to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        h_probe = model.forward_features(probe_x)
        readout_diag = model.readout.inspect_readout_telemetry(h_probe)
        ent_diag = model.audit_bipartite_entanglement(probe_x)

    official_res: dict[str, Any] | None = None
    if not skip_official_10m:
        t_ev0 = time.perf_counter()
        off = evaluate_qubit_ensemble_shard0_validation(
            model,
            val_tokens=DEFAULT_FINEWEB_VAL_PATH,
            max_eval_tokens=DEFAULT_SHARD0_VAL_TOKENS,
            batch_size=micro_batch,
            seq_len=seq_len,
            eval_vocab_chunk_size=WAVE99_EVAL_VOCAB_CHUNK,
        )
        ev_s = time.perf_counter() - t_ev0
        official_res = {
            "val_ce": round(float(off["val_ce"]), 6),
            "ppl": round(float(off["val_ppl"]), 4),
            "top1_acc": round(float(off["top1_acc"]), 4),
            "eval_wall_s": round(ev_s, 2),
        }
        print(
            f"[{spec.arm_name}] OFFICIAL 10.49M Shard-0 Val CE = {official_res['val_ce']:.6f} "
            f"(Top-1={official_res['top1_acc']:.2f}%, eval={ev_s:.1f}s)",
            flush=True,
        )

    steady_tps = float(steady_tokens) / max(steady_wall_s, 1.0e-9)
    peak_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    ckpt_path = REPO_ROOT / ".cache" / f"{spec.arm_name}_ckpt.pt"
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "tokens_seen": tokens_seen}, ckpt_path)

    del model, muon_opt, adam_opt, streamer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm_name": spec.arm_name,
        "readin_mode": spec.readin_mode.value,
        "mlp_mode": spec.mlp_mode.value,
        "params": p_stats,
        "tokens_seen": tokens_seen,
        "train_wall_min": round(train_wall_s / 60.0, 2),
        "steady_tok_per_s": round(steady_tps, 1),
        "peak_vram_mib": round(peak_mib, 1),
        "nan_steps": nan_steps,
        "step0_rep64k_ce": round(step0_ce, 6),
        "final_rep64k_ce": eval_history[-1]["rep64k_ce"],
        "official_10m": official_res,
        "readout_telemetry": readout_diag,
        "bipartite_entanglement": ent_diag,
        "eval_history": eval_history,
        "checkpoint": str(ckpt_path),
    }


def _flush_json(out_path: Path, payload: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave 99 High-MFU Structured Trunk & 512-Phase Shootout")
    parser.add_argument("--stage", choices=("gate", "phase1"), default="gate")
    parser.add_argument(
        "--arms",
        type=str,
        default="w99_arm1_readin512,w99_arm2_dense6x_mlp,w99_arm3_arrowhead7x_mlp,w99_arm4_blocktridiag8x_mlp",
    )
    parser.add_argument("--max-tokens", type=int, default=WAVE99_ABLATION_TOKENS)
    parser.add_argument("--seq-len", type=int, default=WAVE99_DEFAULT_SEQ_LEN)
    parser.add_argument("--batch-tokens", type=int, default=WAVE99_DEFAULT_BATCH_TOKENS)
    parser.add_argument("--micro-batch", type=int, default=WAVE99_DEFAULT_MICRO_BATCH)
    parser.add_argument("--skip-official-10m", action="store_true")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    for name in arm_names:
        if name not in WAVE99_ARMS:
            raise ValueError(f"Unknown arm {name!r}; valid arms: {sorted(WAVE99_ARMS)}")

    out_path = Path(args.json_out) if args.json_out else REPO_ROOT / ".cache" / f"w99_{args.stage}.json"
    payload: dict[str, Any] = {
        "stage": args.stage,
        "w98_baseline_ref": {
            "official_10m_16m": 4.9092,
            "rep64k_16m": 4.9197,
            "tok_per_s": 19081.4,
            "bf16_mfu": 0.4638,
        },
        "w95_anchor_ref": {"rep64k_16m": 4.8424, "tok_per_s": 24304.0, "bf16_mfu": 0.5863},
        "arms": [],
    }

    for name in arm_names:
        spec = WAVE99_ARMS[name]
        if args.stage == "gate":
            res = run_single_gate(spec, args.seq_len, args.batch_tokens, args.micro_batch)
        else:
            res = run_ablation_arm(
                spec,
                max_tokens=args.max_tokens,
                seq_len=args.seq_len,
                batch_tokens=args.batch_tokens,
                micro_batch=args.micro_batch,
                skip_official_10m=args.skip_official_10m,
            )
        payload["arms"].append(res)
        _flush_json(out_path, payload)
        print(f"[wave99] flushed {name} -> {out_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
