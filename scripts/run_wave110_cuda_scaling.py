#!/usr/bin/env python3
"""Wave 110 PyTorch CUDA Trainer & Roofline Benchmark (`H100`, `G4`, `A100`, `RTX 5060 Ti`).

When to Use This Script:
- Run `--bench-local` to verify `torch.compile`, BF16 Tensor-Core throughput, MFU, peak VRAM, and
  `INT8_DELTA == 0.0` on any CUDA GPU (`0 CU` locally on `RTX 5060 Ti` or pre-flight on `H100`/`G4`/`A100`).
- Run Track A (`8L×768`, `3.20B` tokens, `p2_p4` + progressive window + `rope_base=4096`) or Wave 110
  Track B (`250M`-token `Ctrl`/`U1`/`M1`/`E1` ablations) natively on CUDA GPUs with 1-to-1 `.pt`
  checkpoint parity with the JAX TPU Wave 109/110 evaluation suite.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
    format_intent_header_block,
)
from qdlblocks.benchmarks.speedrun_adapters import DEFAULT_FINEWEB_VAL_PATH, load_rep64k_or_synthetic_pack  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import W83C_MIN_VAL_SHARD_BYTES, _download_single_fineweb_shard  # noqa: E402
from qdlblocks.models.wave110_cuda_quantum_gpt import (  # noqa: E402
    W110_CUDA_A2_CLUSTER_CAP,
    W110_CUDA_A2_HEAD_VOCAB,
    W110_CUDA_A2_NUM_CLUSTERS,
    W110_CUDA_GAMMA_RAW_INIT,
    W110_CUDA_MLP_EXPANSION,
    Wave110CudaModelConfig,
    Wave110CudaQuantumGPT,
    Wave110CudaReadoutConfig,
    init_wave110_cuda_model,
    measure_wave110_cuda_int8_reload_delta,
    save_wave110_cuda_checkpoint,
)
from qdlblocks.optim.wave110_cuda_riemannian_muon import (  # noqa: E402
    W110_OPT_EMA_UPDATE_TOKENS,
    Wave110CudaAsyncManifoldEma,
    Wave110CudaOptimConfig,
    Wave110CudaRiemannianOptimizer,
)
from qdlblocks_jax.wave104_emeans_adaptive_povm import Wave104EMeansConfig, Wave104SphericalEMeansTracker  # noqa: E402
from qdlblocks_jax.wave105_optax_muon import compute_token_beta_mult  # noqa: E402
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import WAVE108_WSD_MIN_LR_RATIO  # noqa: E402
from qdlblocks_jax.wave109_pallas_model import compute_wave109_analytical_flops_per_token, Wave109JaxModelConfig, Wave109JaxReadoutConfig  # noqa: E402
from qdlblocks_jax.wave109_schedules import (  # noqa: E402
    WAVE109_MAX_SHARDS,
    Wave109ScheduleConfig,
    compute_wave109_lr_mult,
    ensure_wave109_fineweb_shards_cached,
    parse_window_stages,
    resolve_wave109_num_shards,
    resolve_wave109_step_bucket,
    resolve_wave109_window_stage,
)
from scripts.run_wave103_jax_pallas_scaling import REP64K_CANONICAL_SEQ_LEN  # noqa: E402
from scripts.run_wave106_jax_scaling import _sample_micro_batch_np  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_130.md Section 3
# ==============================================================================
W110_CUDA_SEED: int = 1337
W110_CUDA_PEAK_H100_TF: float = 989.0
W110_CUDA_PEAK_G4_TF: float = 504.0
W110_CUDA_PEAK_A100_TF: float = 312.0
W110_CUDA_PEAK_L4_TF: float = 121.0
W110_CUDA_PEAK_5060TI_TF: float = 47.5
W110_CUDA_BENCH_WARMUP: int = 2
W110_CUDA_BENCH_STEPS: int = 6
W110_CUDA_WINDOW_STAGES: str = "0.0:128:3:1,0.35:256:3:1,0.70:512:1:1"
W110_CUDA_EMEANS_ASSIGN_TOKENS: int = 13_107_200
W110_CUDA_DEFAULT_MLP_EXPANSION: float = W110_CUDA_MLP_EXPANSION


def _parse_token_milestones(spec: str) -> list[int]:
    """Parse comma-separated token milestones (e.g. `100M,200M` or `100000000`) into sorted ints."""
    out: set[int] = set()
    for raw in str(spec).split(","):
        tok = raw.strip().lower().replace("_", "")
        if not tok:
            continue
        mult = 1.0
        if tok.endswith("b"):
            mult, tok = 1.0e9, tok[:-1]
        elif tok.endswith("m"):
            mult, tok = 1.0e6, tok[:-1]
        elif tok.endswith("k"):
            mult, tok = 1.0e3, tok[:-1]
        val = int(round(float(tok) * mult))
        if val > 0:
            out.add(val)
    return sorted(out)


def _format_milestone_tag(tokens: int) -> str:
    """Format milestone token count as `{M}M` matching `{run_key}_tok{M}M.pt`."""
    if tokens % 1_000_000 == 0:
        return f"{tokens // 1_000_000}M"
    if tokens < 1_000_000 and tokens % 1_000 == 0:
        return f"{tokens // 1_000}K"
    return f"{tokens / 1.0e6:.3f}".rstrip("0").rstrip(".") + "M"


def _detect_gpu_peak_bf16_tflops(device: torch.device) -> tuple[str, float]:
    if device.type != "cuda":
        return "cpu", 1.0
    name = torch.cuda.get_device_name(device)
    low = name.lower()
    if "h100" in low or "h200" in low:
        return name, W110_CUDA_PEAK_H100_TF
    if "6000" in low or "b100" in low or "b200" in low or "g4" in low:
        return name, W110_CUDA_PEAK_G4_TF
    if "a100" in low:
        return name, W110_CUDA_PEAK_A100_TF
    if "l4" in low:
        return name, W110_CUDA_PEAK_L4_TF
    if "5060" in low:
        return name, W110_CUDA_PEAK_5060TI_TF
    return name, 100.0


def _build_cuda_cfg(args: argparse.Namespace, window_size: int, window_pattern: str, enable_ste: bool = False) -> Wave110CudaModelConfig:
    d_c = int(args.d_c)
    n_l = int(args.num_layers)
    return Wave110CudaModelConfig(
        d_c=d_c,
        n_heads=int(args.n_heads),
        num_layers=n_l,
        mlp_expansion=float(args.mlp_expansion),
        bfloat16_weights=True,
        resid_scale=1.0 / math.sqrt(float(max(1, n_l))),
        rope_base=float(args.rope_base),
        window_size=int(window_size),
        window_pattern=str(window_pattern),
        attn_mode=str(args.attn_mode),
        gamma_raw_init=float(W110_CUDA_GAMMA_RAW_INIT),
        skip_mode=str(args.skip_mode),
        mtp_weight=float(args.mtp_weight),
        use_triton_attn=True,
        grad_checkpoint_blocks=bool(args.grad_checkpoint),
        readout_cfg=Wave110CudaReadoutConfig(
            d_model_ri=2 * d_c,
            tail_dim=d_c,
            head_vocab=W110_CUDA_A2_HEAD_VOCAB,
            num_clusters=W110_CUDA_A2_NUM_CLUSTERS,
            cluster_cap=W110_CUDA_A2_CLUSTER_CAP,
            enable_int8_ste=bool(enable_ste),
        ),
    )


def _flops_per_token(cfg: Wave110CudaModelConfig, seq_len: int, batch_tokens: int) -> float:
    j_cfg = Wave109JaxModelConfig(
        d_c=cfg.d_c,
        n_heads=cfg.n_heads,
        num_layers=cfg.num_layers,
        mlp_expansion=cfg.mlp_expansion,
        readout_cfg=Wave109JaxReadoutConfig(d_model_ri=cfg.readout_cfg.d_model_ri, tail_dim=cfg.readout_cfg.tail_dim),
    )
    fl_d = compute_wave109_analytical_flops_per_token(j_cfg, seq_len, batch_tokens)
    return float(fl_d.get("model_flops_per_tok", fl_d.get("active_total_flops_per_tok", 0.0)))


@torch.no_grad()
def _eval_rep64k_cuda(
    model: Wave110CudaQuantumGPT, eval_pack: tuple[torch.Tensor, torch.Tensor], device: torch.device, batch_size: int = 2
) -> dict[str, float]:
    was_train = model.training
    model.eval()
    x_all, y_all = eval_pack
    losses: list[float] = []
    for i in range(0, int(x_all.size(0)), max(1, int(batch_size))):
        xm = x_all[i : i + batch_size].to(device=device, dtype=torch.long)
        ym = y_all[i : i + batch_size].to(device=device, dtype=torch.long)
        losses.append(float(model.forward_loss(xm, ym, eval_mode=True).item()))
    if was_train:
        model.train()
    ce = float(np.mean(losses))
    return {"val_ce": ce, "val_ppl": float(pow(math.e, min(ce, 20.0)))}


def _save_and_eval_cuda_milestone(
    model: Wave110CudaQuantumGPT,
    ema: Wave110CudaAsyncManifoldEma,
    eval_pack: tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
    ckpt_dir: Path,
    run_key: str,
    milestone_tok: int,
) -> dict[str, Any]:
    """Save raw & EMA milestone `.pt` checkpoints and evaluate `Rep64K` on EMA without mutating live weights."""
    m_tag = _format_milestone_tag(milestone_tok)
    raw_ckpt = save_wave110_cuda_checkpoint(model, ckpt_dir / f"{run_key}_tok{m_tag}.pt", strip_mtp=True)
    if ema.pending_tokens > 0 or not ema.initialized:
        ema.maybe_update(model, 0, force=True)
    ema_sd = ema.export_state_dict()
    param_map = dict(model.named_parameters())
    live_cpu: dict[str, torch.Tensor] = {}
    try:
        with torch.no_grad():
            for k, v_ema in ema_sd.items():
                if k in param_map:
                    p = param_map[k]
                    live_cpu[k] = p.data.detach().cpu().clone()
                    p.data.copy_(v_ema.to(device=p.device, dtype=p.dtype))
        ema_ckpt = save_wave110_cuda_checkpoint(model, ckpt_dir / f"{run_key}_tok{m_tag}_ema.pt", strip_mtp=True)
        ema_ev = _eval_rep64k_cuda(model, eval_pack, device)
    finally:
        with torch.no_grad():
            for k, v_live in live_cpu.items():
                p = param_map[k]
                p.data.copy_(v_live.to(device=p.device, dtype=p.dtype))
    print(
        f"[W110 CUDA Milestone tok={m_tag}] ema_rep64k_ce={ema_ev['val_ce']:.4f} "
        f"raw={raw_ckpt.name} ema={ema_ckpt.name}",
        flush=True,
    )
    return {
        "milestone_tokens": int(milestone_tok),
        "milestone_tag": m_tag,
        "raw_ckpt": str(raw_ckpt),
        "ema_ckpt": str(ema_ckpt),
        "ema_rep64k_ce": float(ema_ev["val_ce"]),
        "ema_rep64k_ppl": float(ema_ev["val_ppl"]),
    }


def _permute_fine_tensor(
    t: torch.Tensor,
    old_c: torch.Tensor,
    old_s: torch.Tensor,
    new_c: torch.Tensor,
    new_s: torch.Tensor,
) -> torch.Tensor:
    """Losslessly permute `(K, C_cap, ...)` fine readout rows from old `(c, s)` to new `(c, s)`."""
    out = torch.zeros_like(t)
    out[new_c, new_s] = t[old_c, old_s]
    return out


def _apply_emeans_refresh_cuda(
    model: Wave110CudaQuantumGPT,
    tracker: Wave104SphericalEMeansTracker,
    opt: Wave110CudaRiemannianOptimizer,
    ema: Wave110CudaAsyncManifoldEma | None = None,
) -> dict[str, Any]:
    """Re-cluster tail vocabulary with spherical `e-means` matching JAX `apply_a2s2_emeans_assignment_step`."""
    new_cl, new_sl, new_mask, _new_s2t, metrics = tracker.compute_balanced_assignment()
    dev = model.readout.w_root.device
    v_head = int(model.cfg.readout_cfg.head_vocab)
    v_valid = int(model.cfg.readout_cfg.vocab_size)
    k_cl = int(tracker.k_cl)

    with torch.no_grad():
        old_c = model.readout.aux_tok_cluster[v_head:v_valid].to(torch.long)
        old_s = model.readout.aux_tok_slot[v_head:v_valid].to(torch.long)
        new_c = torch.from_numpy(new_cl[v_head:v_valid]).to(device=dev, dtype=torch.long)
        new_s = torch.from_numpy(new_sl[v_head:v_valid]).to(device=dev, dtype=torch.long)

        model.readout.w_fine.data.copy_(_permute_fine_tensor(model.readout.w_fine.data, old_c, old_s, new_c, new_s))
        model.readout.povm_theta_fine.data.copy_(
            _permute_fine_tensor(model.readout.povm_theta_fine.data, old_c, old_s, new_c, new_s)
        )
        centroids_t = torch.from_numpy(tracker.centroids.astype(np.float32)).to(
            device=dev, dtype=model.readout.w_root.dtype
        )
        model.readout.w_root.data[v_head : v_head + k_cl].copy_(centroids_t)

        model.readout.aux_tok_cluster.copy_(torch.from_numpy(new_cl).to(device=dev, dtype=torch.int32))
        model.readout.aux_tok_slot.copy_(torch.from_numpy(new_sl).to(device=dev, dtype=torch.int32))
        model.readout.aux_slot_mask.copy_(torch.from_numpy(new_mask).to(device=dev, dtype=torch.float32))

        for key in ("readout.w_fine", "readout.povm_theta_fine"):
            if key in opt.adam_m:
                opt.adam_m[key].copy_(_permute_fine_tensor(opt.adam_m[key], old_c, old_s, new_c, new_s))
                opt.adam_v[key].copy_(_permute_fine_tensor(opt.adam_v[key], old_c, old_s, new_c, new_s))
        if "readout.w_root" in opt.adam_m:
            opt.adam_m["readout.w_root"][v_head : v_head + k_cl].zero_()
            opt.adam_v["readout.w_root"][v_head : v_head + k_cl].zero_()

        if ema is not None:
            ema.flush()
            if ema.initialized:
                for key, tensor in (
                    ("readout.w_fine", model.readout.w_fine.data),
                    ("readout.povm_theta_fine", model.readout.povm_theta_fine.data),
                    ("readout.w_root", model.readout.w_root.data),
                ):
                    if key in ema._lin:
                        ema._lin[key] = tensor.detach().float().cpu().numpy().copy()

    return {
        "max_cluster_fill": int(np.max(np.sum(new_mask > 0.0, axis=-1))),
        "tail_coverage": float(metrics.get("tail_coverage", 0.0)),
        "mean_cos": float(metrics.get("mean_cos", 0.0)),
    }


def run_local_cuda_bench(args: argparse.Namespace) -> dict[str, Any]:
    """Run BF16 throughput, MFU, peak VRAM, and `INT8_DELTA == 0.0` roofline gate on CUDA."""
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name, peak_tf = _detect_gpu_peak_bf16_tflops(device)
    cfg = _build_cuda_cfg(args, window_size=int(args.window_size), window_pattern=str(args.window_pattern))
    model = init_wave110_cuda_model(cfg, seed=W110_CUDA_SEED, device=device)
    opt = Wave110CudaRiemannianOptimizer(model, cfg.d_c, Wave110CudaOptimConfig())
    seq_t, mb = int(args.bench_seq_len), int(args.base_micro_batch)
    ga = max(1, int(args.bench_grad_accum))
    if bool(args.compile):
        for blk_k in model.blocks:
            model.blocks[blk_k].compile(dynamic=False)
    fwd_fn = model.forward_loss

    x_b = torch.randint(0, 50_256, (mb, seq_t), device=device, dtype=torch.long)
    y_b = torch.randint(0, 50_256, (mb, seq_t), device=device, dtype=torch.long)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    def _run_hoisted_step(x_in: Tensor, y_in: Tensor, use_ste: bool) -> None:
        opt.zero_grad()
        ro_orig = model.readout.prepare_step_weights(torch.bfloat16, use_ste=use_ste)
        ro_leaf = {k: v.detach().requires_grad_(True) for k, v in ro_orig.items()}
        for _ in range(ga):
            (fwd_fn(x_in, y_in, False, False, ro_leaf) / float(ga)).backward()
        ro_vals = [v for k, v in ro_orig.items() if ro_leaf[k].grad is not None]
        ro_grads = [ro_leaf[k].grad for k in ro_orig if ro_leaf[k].grad is not None]
        if ro_vals:
            torch.autograd.backward(ro_vals, ro_grads)
        opt.step()

    t_w0 = time.perf_counter()
    for _ in range(W110_CUDA_BENCH_WARMUP):
        _run_hoisted_step(x_b, y_b, False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    warmup_s = time.perf_counter() - t_w0

    t0 = time.perf_counter()
    for _ in range(W110_CUDA_BENCH_STEPS):
        _run_hoisted_step(x_b, y_b, False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt_s = (time.perf_counter() - t0) / float(W110_CUDA_BENCH_STEPS)
    step_toks = mb * seq_t * ga
    tps = float(step_toks) / max(1e-6, dt_s)
    f_tok = _flops_per_token(cfg, seq_t, step_toks)
    mfu_pct = 100.0 * (tps * f_tok / 1.0e12) / peak_tf
    vram_gb = (float(torch.cuda.max_memory_allocated(device)) / 1.0e9) if device.type == "cuda" else 0.0
    int8_res = measure_wave110_cuda_int8_reload_delta(model, x_b[:1, :256], y_b[:1, :256])

    out = {
        "gpu_name": gpu_name,
        "peak_tflops": peak_tf,
        "compiled": bool(args.compile),
        "grad_checkpoint": bool(args.grad_checkpoint),
        "d_c": cfg.d_c,
        "num_layers": cfg.num_layers,
        "mlp_expansion": cfg.mlp_expansion,
        "skip_mode": cfg.skip_mode,
        "mtp_weight": cfg.mtp_weight,
        "mb": mb,
        "ga": ga,
        "seq_len": seq_t,
        "tok_per_s": round(tps, 2),
        "mfu_pct": round(mfu_pct, 3),
        "peak_vram_gb": round(vram_gb, 3),
        "warmup_s": round(warmup_s, 2),
        "int8_reload_max_delta": float(int8_res["int8_reload_max_delta"]),
    }
    print(
        f"[W110 CUDA Bench] {gpu_name} | {cfg.num_layers}Lx{cfg.d_c} mb={mb} ga={ga} T={seq_t} "
        f"| {tps:.1f} tok/s | MFU={mfu_pct:.2f}% | VRAM={vram_gb:.2f}GB | INT8_DELTA={out['int8_reload_max_delta']:.2e}",
        flush=True,
    )
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_cuda_training(args: argparse.Namespace) -> dict[str, Any]:
    """Run full Wave 109 Track A or Wave 110 Track B CUDA training with zero-peek Step-0 & `e-means`."""
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name, peak_tf = _detect_gpu_peak_bf16_tflops(device)
    sched_cfg = Wave109ScheduleConfig(
        schedule_mode=str(args.schedule_mode),
        batch_schedule_mode=str(args.batch_schedule_mode),
        wsd_cooldown_frac=float(args.wsd_cooldown_frac),
        min_lr_ratio=WAVE108_WSD_MIN_LR_RATIO,
        base_batch_tokens=int(args.base_batch_tokens),
        base_micro_batch=int(args.base_micro_batch),
        lr_scale_mode="coupled",
        window_stages=parse_window_stages(str(args.window_stages)),
    )
    init_win, init_pat = resolve_wave109_window_stage(0.0, sched_cfg, int(args.window_size), str(args.window_pattern))
    cfg = _build_cuda_cfg(args, window_size=init_win, window_pattern=init_pat, enable_ste=False)
    model = init_wave110_cuda_model(cfg, seed=W110_CUDA_SEED, device=device)
    opt_cfg = Wave110CudaOptimConfig(
        muon_lr=float(args.muon_lr),
        adam_lr=float(args.adam_lr),
        beta_lr=float(args.beta_lr),
        wd_mode="cautious",
        muon_wd=0.01,
        ema_update_every_tokens=W110_OPT_EMA_UPDATE_TOKENS,
    )
    opt = Wave110CudaRiemannianOptimizer(model, cfg.d_c, opt_cfg)
    ema = Wave110CudaAsyncManifoldEma(update_every_tokens=W110_OPT_EMA_UPDATE_TOKENS)

    if (not DEFAULT_FINEWEB_VAL_PATH.exists()) or DEFAULT_FINEWEB_VAL_PATH.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    eval_pack = load_rep64k_or_synthetic_pack(
        REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=cfg.readout_cfg.vocab_size, val_shard_path=DEFAULT_FINEWEB_VAL_PATH
    )

    total_p = sum(int(p.numel()) for p in model.parameters())
    intent = ExperimentIntentSpec(
        run_key=str(args.run_key),
        wave_id="W110_CUDA",
        plan_id="EXPERIMENT_PLAN_130",
        task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 110 CUDA ({gpu_name}): skip={args.skip_mode} mtp={args.mtp_weight} refresh={args.emeans_refresh_tau}",
        architecture_summary=f"Wave110CudaQuantumGPT[{cfg.num_layers}L,dc={cfg.d_c},skip={args.skip_mode},mtp={args.mtp_weight}]",
        hardware_budget=f"{gpu_name} ({peak_tf:.0f} TF)",
        batch_size=max(1, int(args.base_batch_tokens) // 2048),
        seq_len=2048,
        total_steps=max(1, int(args.target_tokens) // max(1, int(args.base_batch_tokens))),
        target_tokens_M=round(float(args.target_tokens) / 1.0e6, 3),
        params_M=round(float(total_p) / 1.0e6, 2),
        active_dense_params_M=round(float(total_p) / 1.0e6, 2),
        embed_dim=int(cfg.d_c),
        num_layers=int(cfg.num_layers),
        schedule=f"w110_cuda_{args.schedule_mode}",
    )
    print(format_intent_header_block(intent), end="", flush=True)
    logger = StandardizedExperimentLogger(intent)

    # Strict Zero-Data-Peek Step-0 Evaluation BEFORE opening training shards
    s0 = _eval_rep64k_cuda(model, eval_pack, device)
    logger.log_eval(0, {**s0, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek_verified": True})
    print(f"[W110 CUDA Step-0] val_ce={s0['val_ce']:.4f} val_ppl={s0['val_ppl']:.2f}", flush=True)

    n_shards = resolve_wave109_num_shards(int(args.target_tokens), None, num_shards_override=int(args.num_shards))
    shard_paths = ensure_wave109_fineweb_shards_cached(max_shards=n_shards)
    streamer = BOSAlignedMultiShardStreamer(shard_paths=shard_paths, packing_mode="bos_aligned_100pct", max_streams=16)
    tracker = Wave104SphericalEMeansTracker(
        Wave104EMeansConfig(
            head_vocab=cfg.readout_cfg.head_vocab,
            num_clusters=cfg.readout_cfg.num_clusters,
            cluster_cap=cfg.readout_cfg.cluster_cap,
            d_model_ri=cfg.readout_cfg.d_model_ri,
            assign_step=400,
        )
    )
    if bool(args.compile):
        for blk_k in model.blocks:
            model.blocks[blk_k].compile(dynamic=False)
    fwd_fn = model.forward_loss

    eval_every = int(args.eval_every_tokens)
    tokens_seen, step_idx, next_eval = 0, 0, (eval_every if eval_every > 0 else 0)
    milestones = _parse_token_milestones(str(args.save_milestones))
    milestone_idx, milestone_records = 0, []
    emeans_done, refresh_done = False, (float(args.emeans_refresh_tau) <= 0.0)
    t_start = time.perf_counter()
    best_ce = s0["val_ce"]
    eval_history: list[dict[str, Any]] = [{"step": 0, "tokens_seen": 0, "val_ce": s0["val_ce"]}]

    while tokens_seen < int(args.target_tokens):
        if int(args.smoke_steps) > 0 and step_idx >= int(args.smoke_steps):
            break
        prog = min(1.0, float(tokens_seen) / float(max(1, int(args.target_tokens))))
        mb, seq_t, ga, lr_scales_5d = resolve_wave109_step_bucket(tokens_seen, int(args.target_tokens), sched_cfg)
        win_now, pat_now = resolve_wave109_window_stage(prog, sched_cfg, int(args.window_size), str(args.window_pattern))
        ste_now = bool(args.enable_int8_ste) and (prog >= 0.80)
        if win_now != model.cfg.window_size or pat_now != model.cfg.window_pattern or ste_now != model.cfg.readout_cfg.enable_int8_ste:
            model.cfg = _build_cuda_cfg(args, window_size=win_now, window_pattern=pat_now, enable_ste=ste_now)
            model.readout.rc = model.cfg.readout_cfg

        lr_m = compute_wave109_lr_mult(tokens_seen, int(args.target_tokens), sched_cfg)
        if tokens_seen < 6_553_600:
            beta_m = 0.0
        elif tokens_seen < 13_107_200:
            beta_m = float(tokens_seen - 6_553_600) / float(13_107_200 - 6_553_600)
        else:
            beta_m = 1.0
        need_refresh_cap = (not refresh_done) and (prog >= max(0.05, float(args.emeans_refresh_tau) - 0.05))
        need_track = ((not emeans_done) or need_refresh_cap) and (step_idx % 4 == 0)

        x_ga_np, y_ga_np = _sample_micro_batch_np(streamer, step_idx, mb, seq_t, ga)
        opt.zero_grad()
        ro_orig = model.readout.prepare_step_weights(torch.bfloat16, use_ste=ste_now)
        ro_leaf = {k: v.detach().requires_grad_(True) for k, v in ro_orig.items()}
        loss_sum = 0.0
        for g_i in range(ga):
            xm = torch.from_numpy(x_ga_np[g_i]).to(device=device, dtype=torch.long, non_blocking=True)
            ym = torch.from_numpy(y_ga_np[g_i]).to(device=device, dtype=torch.long, non_blocking=True)
            want_aux = need_track and (g_i == 0)
            res = fwd_fn(xm, ym, False, want_aux, ro_leaf)
            if want_aux:
                loss_m, xc_m = res
                tracker.update_from_batch(xc_m.float().cpu().numpy(), y_ga_np[g_i], step_idx)
            else:
                loss_m = res
            (loss_m / float(ga)).backward()
            loss_sum += float(loss_m.item()) / float(ga)
        ro_vals = [v for k, v in ro_orig.items() if ro_leaf[k].grad is not None]
        ro_grads = [ro_leaf[k].grad for k in ro_orig if ro_leaf[k].grad is not None]
        if ro_vals:
            torch.autograd.backward(ro_vals, ro_grads)

        step_info = opt.step(lr_mult=lr_m, lr_scales_5d=lr_scales_5d, beta_mult=beta_m)
        step_toks = mb * seq_t * ga
        tokens_seen += step_toks
        step_idx += 1
        ema.maybe_update(model, step_toks)

        if (not emeans_done) and tokens_seen >= W110_CUDA_EMEANS_ASSIGN_TOKENS:
            info = _apply_emeans_refresh_cuda(model, tracker, opt, ema)
            emeans_done = True
            print(
                f"[W110 CUDA e-means@13M] max_fill={info['max_cluster_fill']} "
                f"cov={info['tail_coverage']:.3f} cos={info['mean_cos']:.3f}",
                flush=True,
            )
        if emeans_done and (not refresh_done) and prog >= float(args.emeans_refresh_tau):
            info = _apply_emeans_refresh_cuda(model, tracker, opt, ema)
            refresh_done = True
            print(
                f"[W110 CUDA e-means refresh@tau={prog:.3f}] max_fill={info['max_cluster_fill']} "
                f"cov={info['tail_coverage']:.3f} cos={info['mean_cos']:.3f}",
                flush=True,
            )

        if step_idx % int(args.log_every) == 0 or step_idx == 1:
            elapsed = max(1e-6, time.perf_counter() - t_start)
            tps = float(tokens_seen) / elapsed
            f_tok = _flops_per_token(model.cfg, seq_t, step_toks)
            mfu = 100.0 * (tps * f_tok / 1.0e12) / peak_tf
            print(
                f"step={step_idx:5d} tok={tokens_seen/1e6:7.2f}M tau={prog:.3f} T={seq_t} W={win_now}:{pat_now} "
                f"loss={loss_sum:.4f} lr_m={lr_m:.3f} tps={tps:.0f} mfu={mfu:.1f}% skip={opt.skipped_steps}",
                flush=True,
            )

        if eval_every > 0 and tokens_seen >= next_eval:
            ev = _eval_rep64k_cuda(model, eval_pack, device)
            best_ce = min(best_ce, ev["val_ce"])
            eval_history.append({"step": step_idx, "tokens_seen": tokens_seen, "val_ce": ev["val_ce"]})
            print(f"[W110 CUDA Eval tok={tokens_seen/1e6:.1f}M] rep64k_ce={ev['val_ce']:.4f} best={best_ce:.4f}", flush=True)
            save_wave110_cuda_checkpoint(model, Path(args.ckpt_dir) / f"{args.run_key}_latest.pt", strip_mtp=False)
            while next_eval <= tokens_seen:
                next_eval += eval_every

        while milestone_idx < len(milestones) and tokens_seen >= milestones[milestone_idx]:
            m_tok = milestones[milestone_idx]
            m_info = _save_and_eval_cuda_milestone(
                model, ema, eval_pack, device, Path(args.ckpt_dir), str(args.run_key), m_tok
            )
            best_ce = min(best_ce, float(m_info["ema_rep64k_ce"]))
            milestone_records.append({**m_info, "step": step_idx, "tokens_seen": tokens_seen})
            eval_history.append(
                {
                    "step": step_idx,
                    "tokens_seen": tokens_seen,
                    "milestone_tokens": m_tok,
                    "val_ce": float(m_info["ema_rep64k_ce"]),
                    "eval_scope": "rep64k_ema_milestone",
                }
            )
            logger.log_eval(
                step_idx,
                {
                    "val_ce": float(m_info["ema_rep64k_ce"]),
                    "val_ppl": float(m_info["ema_rep64k_ppl"]),
                    "tokens_M": tokens_seen / 1.0e6,
                    "eval_scope": "rep64k_ema_milestone",
                },
            )
            milestone_idx += 1

    ema.maybe_update(model, 1, force=True)
    final_ckpt = save_wave110_cuda_checkpoint(model, Path(args.ckpt_dir) / f"{args.run_key}_final.pt", strip_mtp=True)
    ema_sd = ema.export_state_dict()
    ema.close()
    raw_ev = _eval_rep64k_cuda(model, eval_pack, device)
    model.load_state_dict({**model.state_dict(), **ema_sd}, strict=False)
    ema_ev = _eval_rep64k_cuda(model, eval_pack, device)
    ema_ckpt = save_wave110_cuda_checkpoint(model, Path(args.ckpt_dir) / f"{args.run_key}_ema.pt", strip_mtp=True)
    int8_res = measure_wave110_cuda_int8_reload_delta(model, eval_pack[0][:1, :512].to(device), eval_pack[1][:1, :512].to(device))
    total_s = time.perf_counter() - t_start

    summary = {
        "run_key": args.run_key,
        "gpu_name": gpu_name,
        "tokens_seen": tokens_seen,
        "steps": step_idx,
        "skipped_steps": opt.skipped_steps,
        "wall_s": round(total_s, 2),
        "avg_tok_per_s": round(float(tokens_seen) / max(1e-6, total_s), 2),
        "step0_rep64k_ce": s0["val_ce"],
        "final_raw_rep64k_ce": raw_ev["val_ce"],
        "final_ema_rep64k_ce": ema_ev["val_ce"],
        "int8_reload_max_delta": float(int8_res["int8_reload_max_delta"]),
        "final_ckpt": str(final_ckpt),
        "ema_ckpt": str(ema_ckpt),
        "milestones": milestone_records,
        "eval_history": eval_history,
        "cfg": asdict(model.cfg),
    }
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.log_eval(step_idx, {**ema_ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k_ema_final"})
    print(f"[W110 CUDA DONE] {args.run_key} raw={raw_ev['val_ce']:.4f} ema={ema_ev['val_ce']:.4f} INT8_DELTA={summary['int8_reload_max_delta']:.2e}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 110 PyTorch CUDA Trainer & Roofline Benchmark")
    p.add_argument("--run-key", type=str, default="w110_cuda_8l768")
    p.add_argument("--num-layers", type=int, default=8)
    p.add_argument("--d-c", type=int, default=768)
    p.add_argument("--n-heads", type=int, default=12)
    p.add_argument("--mlp-expansion", type=float, default=W110_CUDA_DEFAULT_MLP_EXPANSION)
    p.add_argument("--rope-base", type=float, default=4096.0)
    p.add_argument("--attn-mode", type=str, default="p2_p4", choices=("p2", "p2_p4"))
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--window-pattern", type=str, default="3:1")
    p.add_argument("--window-stages", type=str, default=W110_CUDA_WINDOW_STAGES)
    p.add_argument("--skip-mode", type=str, default="additive", choices=("additive", "su2_cayley"))
    p.add_argument("--mtp-weight", type=float, default=0.0)
    p.add_argument("--emeans-refresh-tau", type=float, default=0.0)
    p.add_argument("--schedule-mode", type=str, default="wsd_ramp")
    p.add_argument("--batch-schedule-mode", type=str, default="wsd_ramp")
    p.add_argument("--wsd-cooldown-frac", type=float, default=0.20)
    p.add_argument("--base-batch-tokens", type=int, default=65_536)
    p.add_argument("--base-micro-batch", type=int, default=2)
    p.add_argument("--target-tokens", type=int, default=250_000_000)
    p.add_argument("--num-shards", type=int, default=WAVE109_MAX_SHARDS)
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--adam-lr", type=float, default=0.0003)
    p.add_argument("--beta-lr", type=float, default=0.01)
    p.add_argument("--enable-int8-ste", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--bench-local", action="store_true")
    p.add_argument("--bench-seq-len", type=int, default=2048)
    p.add_argument("--bench-grad-accum", type=int, default=4)
    p.add_argument("--eval-every-tokens", type=int, default=50_000_000)
    p.add_argument("--save-milestones", type=str, default="")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--smoke-steps", type=int, default=0)
    p.add_argument("--ckpt-dir", type=str, default=".cache/checkpoints/wave110_cuda")
    p.add_argument("--json-out", type=str, default=".cache/wave110_cuda_result.json")
    args = p.parse_args()
    if args.bench_local:
        run_local_cuda_bench(args)
    else:
        run_cuda_training(args)


if __name__ == "__main__":
    main()
