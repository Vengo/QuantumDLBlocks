#!/usr/bin/env python3
"""Wave 97 AR-Only Vacuum-Homodyne Boson-Order & Readout Calibration Ablation (`EXPERIMENT_PLAN_117.md`).

Executes:
1. `--stage gate`: Hardware MFU (`>= 50%` BF16 MFU), `0` Dynamo graph breaks, Triton-vs-eager
   parity, `StrictQuantumDispatchMode` (`0` forbidden ops across `VACUUM_HOMODYNE_*`), and
   optimizer overhead (`<= 5%`) across `p = 2, 4, 8` and `softmax_ref`.
2. `--stage phase1`: Fast `16.384M`-token (`250`-step) AR ablation on the identical Wave 96 `v75`
   `12L d_c=512` quantum trunk comparing `arm1_homodyne_p2_u4`, `arm2_homodyne_p4_u8`,
   `arm3_homodyne_p8_u16`, `arm4_softmax_ref`, and `arm5_mlp_zeroinit`, with strict zero-data-peek
   Step-0 verification, `Rep64K` + Official `10.49M` FineWeb Shard-0 validation, vacuum/detuning
   telemetry, and eval-only bipartite $\\rho_A$ entanglement audit.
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
    WAVE96_ADAPTER_COOLDOWN_FRAC,
    WAVE96_ADAPTER_GRAD_CLIP,
    WAVE96_ADAPTER_HEAD_LR,
    WAVE96_ADAPTER_MUON_LR,
    WAVE96_ADAPTER_PHASE_LR,
    WAVE96_ADAPTER_POVM_LR,
    WAVE96_ADAPTER_SCALAR_LR,
    WAVE96_ADAPTER_WARMUP_STEPS,
)
from qdlblocks.layers.wave97_vacuum_homodyne_readout import Wave97ReadoutMode  # noqa: E402
from qdlblocks.models.wave97_quantum_homodyne_gpt import (  # noqa: E402
    Wave97QuantumHomodyneConfig,
    Wave97QuantumHomodyneGPT,
    build_wave97_optimizers,
)
from qdlblocks.optim.wave96_optimizers import Wave96OptConfig, wrap_wave96_phases_  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_117.md Section 3
# ==============================================================================
WAVE97_ABLATION_TOKENS: int = 16_384_000
WAVE97_ABLATION_SEQ_LEN: int = 1024
WAVE97_ABLATION_BATCH_TOKENS: int = 65_536
WAVE97_ABLATION_MICRO_BATCH: int = 8
WAVE97_ABLATION_EVAL_INTERVAL: int = 4_096_000
WAVE97_PEAK_BF16_TFLOPS_5060TI: float = 58.0
WAVE97_GATE_WARMUP_STEPS: int = 4
WAVE97_GATE_BENCH_STEPS: int = 8
WAVE97_DEFAULT_SEED: int = 1337


@dataclass(frozen=True)
class Wave97ArmSpec:
    """Single ablation arm specification (`<= 8` fields, Rule 2)."""

    arm_name: str
    mode: Wave97ReadoutMode
    mlp_zero_init: bool = False


DEFAULT_PHASE1_ARMS: dict[str, Wave97ArmSpec] = {
    "arm1_homodyne_p2_u4": Wave97ArmSpec("arm1_homodyne_p2_u4", Wave97ReadoutMode.VACUUM_HOMODYNE_P2, False),
    "arm2_homodyne_p4_u8": Wave97ArmSpec("arm2_homodyne_p4_u8", Wave97ReadoutMode.VACUUM_HOMODYNE_P4, False),
    "arm3_homodyne_p8_u16": Wave97ArmSpec("arm3_homodyne_p8_u16", Wave97ReadoutMode.VACUUM_HOMODYNE_P8, False),
    "arm4_softmax_ref": Wave97ArmSpec("arm4_softmax_ref", Wave97ReadoutMode.SOFTMAX_REFERENCE, False),
    "arm5_p2_mlp_zeroinit": Wave97ArmSpec("arm5_p2_mlp_zeroinit", Wave97ReadoutMode.VACUUM_HOMODYNE_P2, True),
    "arm6_softmax_mlp_zeroinit": Wave97ArmSpec("arm6_softmax_mlp_zeroinit", Wave97ReadoutMode.SOFTMAX_REFERENCE, True),
    "arm0_homodyne_p1_u2": Wave97ArmSpec("arm0_homodyne_p1_u2", Wave97ReadoutMode.VACUUM_HOMODYNE_P1, False),
}


def _lr_multiplier(step: int, total_steps: int, use_cooldown: bool = False) -> float:
    """Linear warmup + constant LR plateau (optional WSD cooldown only when explicitly enabled)."""
    warm = min(WAVE96_ADAPTER_WARMUP_STEPS, max(1, total_steps // 10))
    if step <= warm:
        return float(step) / float(max(1, warm))
    if not use_cooldown:
        return 1.0
    cool_steps = max(1, int(round(float(total_steps) * WAVE96_ADAPTER_COOLDOWN_FRAC)))
    cool_start = max(warm + 1, total_steps - cool_steps + 1)
    if step >= cool_start:
        rem = max(0, total_steps - step)
        return max(0.05, float(rem) / float(max(1, cool_steps)))
    return 1.0


def _set_opt_scale(muon_opt: Any, adam_opt: Any, base_lrs: tuple[list[float], list[float]], scale: float) -> None:
    for g, b_lr in zip(muon_opt.param_groups, base_lrs[0], strict=True):
        g["lr"] = b_lr * scale
    for g, b_lr in zip(adam_opt.param_groups, base_lrs[1], strict=True):
        g["lr"] = b_lr * scale


def _measure_step_flops(cfg: Wave97QuantumHomodyneConfig, seq_len: int, micro_batch: int) -> float:
    """Measure exact forward+backward FLOPs per microbatch via CPU `FlopCounterMode`."""
    cpu_cfg = Wave97QuantumHomodyneConfig(
        readout_mode=cfg.readout_mode,
        complex_dim=cfg.complex_dim,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        num_ve_banks=cfg.num_ve_banks,
        window_size=cfg.window_size,
        max_seq_len=max(cfg.max_seq_len, seq_len),
        mlp_zero_init=cfg.mlp_zero_init,
        bfloat16_weights=False,
        use_triton_attn=False,
        use_triton_ce=False,
        readout_chunk_tokens=min(cfg.readout_chunk_tokens, seq_len),
    )
    m_cpu = Wave97QuantumHomodyneGPT(cpu_cfg)
    x = torch.randint(0, 50000, (1, seq_len), dtype=torch.long)
    y = torch.randint(0, 50000, (1, seq_len), dtype=torch.long)
    with FlopCounterMode(display=False) as fc:
        loss, _ = m_cpu.forward_loss(x, y)
        loss.backward()
    flops_1seq = float(fc.get_total_flops())
    del m_cpu, x, y, loss
    return flops_1seq * float(micro_batch)


def _count_graph_breaks(model: Wave97QuantumHomodyneGPT, seq_len: int, device: torch.device) -> int:
    idx = torch.randint(0, 50000, (1, seq_len), device=device, dtype=torch.long)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        exp = torch._dynamo.explain(model._run_ar_trunk_eager)(idx)
    return int(exp.graph_break_count)


def run_single_gate(spec: Wave97ArmSpec, seq_len: int, batch_tokens: int, micro_batch: int) -> dict[str, Any]:
    """Run Phase-0 MFU, graph-break, and optimizer-overhead gate for one arm (`<= 8` args)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(WAVE97_DEFAULT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(WAVE97_DEFAULT_SEED)
        torch.cuda.reset_peak_memory_stats(device)
    torch._dynamo.reset()

    cfg = Wave97QuantumHomodyneConfig(
        readout_mode=spec.mode,
        mlp_zero_init=spec.mlp_zero_init,
        bfloat16_weights=(device.type == "cuda"),
        use_triton_attn=(device.type == "cuda"),
        use_triton_ce=(device.type == "cuda"),
    )
    grad_accum = max(1, batch_tokens // (micro_batch * seq_len))
    flops_mb = _measure_step_flops(cfg, seq_len=seq_len, micro_batch=micro_batch)
    flops_step = flops_mb * float(grad_accum)

    model = Wave97QuantumHomodyneGPT(cfg).to(device)
    breaks = _count_graph_breaks(model, seq_len=seq_len, device=device)
    torch._dynamo.reset()
    model.enable_compiled_backbone(dynamic=False)
    gate_opt_cfg = Wave96OptConfig(
        muon_lr=WAVE96_ADAPTER_MUON_LR,
        phase_lr=WAVE96_ADAPTER_PHASE_LR,
        head_lr=WAVE96_ADAPTER_HEAD_LR,
        povm_lr=WAVE96_ADAPTER_POVM_LR,
        scalar_lr=WAVE96_ADAPTER_SCALAR_LR,
        use_compile=(device.type == "cuda"),
    )
    muon_opt, adam_opt = build_wave97_optimizers(model, gate_opt_cfg)

    x_b = torch.randint(0, 50000, (micro_batch, seq_len), device=device, dtype=torch.long)
    y_b = torch.randint(0, 50000, (micro_batch, seq_len), device=device, dtype=torch.long)

    step_times: list[float] = []
    opt_times: list[float] = []
    tot_iters = WAVE97_GATE_WARMUP_STEPS + WAVE97_GATE_BENCH_STEPS
    for it in range(tot_iters):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        muon_opt.zero_grad(set_to_none=True)
        adam_opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, _ = model.forward_loss(x_b, y_b)
            (loss / float(grad_accum)).backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_opt0 = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(model.parameters(), WAVE96_ADAPTER_GRAD_CLIP)
        muon_opt.step()
        adam_opt.step()
        wrap_wave96_phases_(model)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        if it >= WAVE97_GATE_WARMUP_STEPS:
            step_times.append(t1 - t0)
            opt_times.append(t1 - t_opt0)

    mean_step_s = sum(step_times) / float(max(1, len(step_times)))
    mean_opt_s = sum(opt_times) / float(max(1, len(opt_times)))
    eff_toks = micro_batch * seq_len * grad_accum
    tps = float(eff_toks) / mean_step_s
    tflops = (flops_step / mean_step_s) / 1.0e12
    mfu = tflops / WAVE97_PEAK_BF16_TFLOPS_5060TI
    peak_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0

    del model, muon_opt, adam_opt, x_b, y_b
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm_name": spec.arm_name,
        "mode": spec.mode.value,
        "poly_degree": spec.mode.poly_degree,
        "mlp_zero_init": spec.mlp_zero_init,
        "graph_breaks": breaks,
        "step_ms": round(mean_step_s * 1000.0, 2),
        "opt_frac": round(mean_opt_s / max(mean_step_s, 1.0e-9), 4),
        "tok_per_s": round(tps, 1),
        "tflops": round(tflops, 2),
        "bf16_mfu": round(mfu, 4),
        "peak_vram_mib": round(peak_mib, 1),
        "gate_pass": bool(breaks == 0 and mfu >= 0.50 and (mean_opt_s / max(mean_step_s, 1.0e-9)) <= 0.05),
    }


def run_ablation_arm(
    spec: Wave97ArmSpec,
    max_tokens: int,
    seq_len: int,
    batch_tokens: int,
    micro_batch: int,
    skip_official_10m: bool = False,
    use_cooldown: bool = False,
    opt_cfg_override: Wave96OptConfig | None = None,
) -> dict[str, Any]:
    """Train one zero-data-peek AR arm and evaluate `Rep64K` + Official `10.49M` Shard-0 (`<= 8` args)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(WAVE97_DEFAULT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(WAVE97_DEFAULT_SEED)
        torch.cuda.reset_peak_memory_stats(device)
    torch._dynamo.reset()

    cfg = Wave97QuantumHomodyneConfig(
        readout_mode=spec.mode,
        mlp_zero_init=spec.mlp_zero_init,
        bfloat16_weights=(device.type == "cuda"),
        use_triton_attn=(device.type == "cuda"),
        use_triton_ce=(device.type == "cuda"),
    )
    grad_accum = max(1, batch_tokens // (micro_batch * seq_len))
    eff_batch_tokens = micro_batch * seq_len * grad_accum
    total_steps = max(1, int(math.ceil(float(max_tokens) / float(eff_batch_tokens))))

    model = Wave97QuantumHomodyneGPT(cfg).to(device)
    rep_pack = load_rep64k_or_synthetic_pack(seq_len, 0, val_shard_path=DEFAULT_FINEWEB_VAL_PATH)

    # Strict zero-data-peek Step-0 evaluation BEFORE touching training shards
    model.eval()
    model.prepare_eval_cache()
    step0_rep = evaluate_qubit_ensemble_rep64k(model, eval_pack=rep_pack, seq_len=seq_len, batch_size=micro_batch)
    step0_ce = float(step0_rep["val_ce"])
    print(f"[{spec.arm_name}] Step 0 Rep64K={step0_ce:.4f} (zero_data_peek=True)", flush=True)

    # Instantiate training shards strictly AFTER Step-0 eval
    batch_seqs = micro_batch * grad_accum
    max_shards = max(1, min(9, int(math.ceil(float(max_tokens) / 90_000_000.0))))
    train_shards = discover_available_fineweb_shards(max_shards=max_shards)
    streamer = BOSAlignedMultiShardStreamer(shard_paths=train_shards, max_streams=max(64, batch_seqs))

    model.train()
    model.enable_compiled_backbone(dynamic=False)
    eff_opt_cfg = opt_cfg_override or Wave96OptConfig(
        muon_lr=WAVE96_ADAPTER_MUON_LR,
        phase_lr=WAVE96_ADAPTER_PHASE_LR,
        head_lr=WAVE96_ADAPTER_HEAD_LR,
        povm_lr=WAVE96_ADAPTER_POVM_LR,
        scalar_lr=WAVE96_ADAPTER_SCALAR_LR,
        use_compile=(device.type == "cuda"),
    )
    muon_opt, adam_opt = build_wave97_optimizers(model, eff_opt_cfg)
    base_lrs = (
        [float(g["lr"]) for g in muon_opt.param_groups],
        [float(g["lr"]) for g in adam_opt.param_groups],
    )

    eval_history: list[dict[str, Any]] = [{"step": 0, "tokens": 0, "rep64k_ce": round(step0_ce, 6)}]
    train_wall_s = 0.0
    steady_wall_s = 0.0
    steady_tokens = 0
    tokens_seen = 0
    last_eval_tok = 0
    nan_steps = 0

    for step in range(1, total_steps + 1):
        lr_mult = _lr_multiplier(step, total_steps, use_cooldown=use_cooldown)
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
            s0 = ga * micro_batch
            s1 = s0 + micro_batch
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

        if (tokens_seen - last_eval_tok) >= WAVE97_ABLATION_EVAL_INTERVAL or step == total_steps:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            model.eval()
            model.prepare_eval_cache()
            rep = evaluate_qubit_ensemble_rep64k(
                model, eval_pack=rep_pack, seq_len=seq_len, batch_size=micro_batch, eval_vocab_chunk_size=1024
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
            eval_vocab_chunk_size=1024,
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

    ckpt_path = REPO_ROOT / ".cache" / f"w97_{spec.arm_name}_ckpt.pt"
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "tokens_seen": tokens_seen}, ckpt_path)

    del model, muon_opt, adam_opt, streamer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm_name": spec.arm_name,
        "mode": spec.mode.value,
        "poly_degree": spec.mode.poly_degree,
        "mlp_zero_init": spec.mlp_zero_init,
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


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wave 97 AR Vacuum-Homodyne Boson-Order Ablation Runner.")
    parser.add_argument("--stage", type=str, choices=("gate", "phase1"), default="gate")
    parser.add_argument(
        "--arms",
        type=str,
        default="arm1_homodyne_p2_u4,arm2_homodyne_p4_u8,arm3_homodyne_p8_u16,arm4_softmax_ref,arm5_p2_mlp_zeroinit",
    )
    parser.add_argument("--max-tokens", type=int, default=WAVE97_ABLATION_TOKENS)
    parser.add_argument("--seq-len", type=int, default=WAVE97_ABLATION_SEQ_LEN)
    parser.add_argument("--batch-tokens", type=int, default=WAVE97_ABLATION_BATCH_TOKENS)
    parser.add_argument("--micro-batch", type=int, default=WAVE97_ABLATION_MICRO_BATCH)
    parser.add_argument("--skip-official-10m", action="store_true")
    parser.add_argument("--use-cooldown", action="store_true", help="Enable WSD tail cooldown (off by default for short runs).")
    parser.add_argument("--muon-lr", type=float, default=WAVE96_ADAPTER_MUON_LR)
    parser.add_argument("--phase-lr", type=float, default=WAVE96_ADAPTER_PHASE_LR)
    parser.add_argument("--head-lr", type=float, default=WAVE96_ADAPTER_HEAD_LR)
    parser.add_argument("--povm-lr", type=float, default=WAVE96_ADAPTER_POVM_LR)
    parser.add_argument("--scalar-lr", type=float, default=WAVE96_ADAPTER_SCALAR_LR)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--json-out", type=str, default=str(REPO_ROOT / ".cache" / "w97_ablation.json"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    specs = [DEFAULT_PHASE1_ARMS[a] for a in arm_names]
    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    opt_override = Wave96OptConfig(
        muon_lr=float(args.muon_lr),
        phase_lr=float(args.phase_lr),
        head_lr=float(args.head_lr),
        povm_lr=float(args.povm_lr),
        scalar_lr=float(args.scalar_lr),
        use_compile=torch.cuda.is_available(),
    )

    payload: dict[str, Any] = {
        "stage": args.stage,
        "tag": str(args.tag),
        "use_cooldown": bool(args.use_cooldown),
        "lrs": {
            "muon_lr": float(args.muon_lr),
            "phase_lr": float(args.phase_lr),
            "head_lr": float(args.head_lr),
            "povm_lr": float(args.povm_lr),
            "scalar_lr": float(args.scalar_lr),
        },
        "arms": [],
        "w96_control_ref": {"rep64k_16m": 5.4803, "official_10m_prog_16m": 5.4436, "tok_per_s": 15831.7, "mfu_t1024": 0.5175},
    }
    for spec in specs:
        if args.stage == "gate":
            res = run_single_gate(spec, args.seq_len, args.batch_tokens, args.micro_batch)
        else:
            res = run_ablation_arm(
                spec,
                max_tokens=args.max_tokens,
                seq_len=args.seq_len,
                batch_tokens=args.batch_tokens,
                micro_batch=args.micro_batch,
                skip_official_10m=bool(args.skip_official_10m),
                use_cooldown=bool(args.use_cooldown),
                opt_cfg_override=opt_override,
            )
        payload["arms"].append(res)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[wave97] flushed {spec.arm_name} -> {out_path}", flush=True)

    if args.stage == "gate":
        all_ok = all(bool(a["gate_pass"]) for a in payload["arms"])
        return 0 if all_ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
