#!/usr/bin/env python3
"""Phase-1 FineWeb Wall-Clock Speedrun & Phase-2 DiffusionGemma AR->BD Transfer Runner (`Wave 95` / `Plan 115`).

Supports two modes:
1. **Phase 1 — FineWeb Wall-Clock AR Speedrun** (default):
   - Runs `SpeedrunHarness` (`run_speedrun_benchmark`) with `FatQuantumSpeedrunAdapter` on Official
     `FineWeb` (`kjj0/fineweb10B-gpt2`, `10,485,760`-token Shard-0 certification, strict zero-data-peek),
     attaches calibrated `projected_8xh100` bounds via `Roofline8xH100Projector` (strictly separated
     from `"measured"`), and saves a Stage-2-ready checkpoint (`--save-ckpt`).
2. **Phase 2 — Stage-2 DiffusionGemma `AR -> Joint AR+BD` Transfer (`--stage2-diffusion`)**:
   - Loads a Phase-1 AR checkpoint (`--init-ckpt`) with zero architecture surgery.
   - Runs `10–15%`-budget joint `AR + Block-Diffusion` adaptation (`absorbing_mask` or `uniform_random`,
     `use_nelbo_weight=True`, `block_size=16`) logged via `StandardizedExperimentLogger`.
   - Evaluates Official `10.49M` AR Val CE retention, fair high-`t` (`t = 0.90`) denoising NLL,
     qualitative parallel block samples, and `s = 8` KV-cached parallel decoding `tok/s` vs sequential AR.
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

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.active_compute_and_eval_normalizer import count_active_dense_and_sparse_params
from qdlblocks.benchmarks.experiment_logger import ExperimentIntentSpec, StandardizedExperimentLogger
from qdlblocks.benchmarks.fat_quantum_speedrun_adapter import FatQuantumSpeedrunAdapter
from qdlblocks.benchmarks.qubit_ensemble_eval import (
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
    evaluate_qubit_ensemble_rep64k,
    evaluate_qubit_ensemble_shard0_validation,
)
from qdlblocks.benchmarks.roofline_h100_projector import (
    HardwareAnchorSpec,
    model_profile_from_json,
    project_single_gpu_to_8xh100,
)
from qdlblocks.benchmarks.shard0_representative_slice_calibrator import load_representative_shard0_64k_eval_pack
from qdlblocks.benchmarks.speedrun_adapters import compute_adapter_wsd_lr_mult
from qdlblocks.benchmarks.speedrun_harness import SpeedrunConfig, run_speedrun_benchmark
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import (
    BOSAlignedMultiShardStreamer,
    discover_available_fineweb_shards,
)
from qdlblocks.models.fat_quantum_speedrun_gpt import (
    FAT_QUANTUM_BD_BLOCK_SIZE,
    DiffusionArmMode,
    FatQuantumConfig,
    FatQuantumSpeedrunGPT,
)
from qdlblocks.optim.compiled_batched_polar_express import (
    FatQuantumOptConfig,
    build_fat_quantum_optimizers,
    partition_fat_quantum_parameters,
    wrap_fat_quantum_phases_,
)
from qdlblocks.benchmarks.wave82_thermal_batch_controller_and_dist_muon import _estimate_polar_express_flops

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_115.md Section 3
# ==============================================================================
FAT_QUANTUM_BATCH_TOKENS: int = 65_536
FAT_QUANTUM_STAGE2_DEFAULT_T_EVAL: float = 0.90
FAT_QUANTUM_STAGE2_DEFAULT_DECODE_STEPS: int = 8
FAT_QUANTUM_STAGE2_DECODE_NEW_TOKENS: int = 64
FAT_QUANTUM_STAGE2_PROMPT_TOKENS: int = 64
FAT_QUANTUM_STAGE2_LR_SCALE: float = 0.40
DEFAULT_5060TI_CLASSICAL_TPS: float = 41_203.6
DEFAULT_5060TI_CLASSICAL_STEP_MS: float = 1590.5
DEFAULT_A100_CLASSICAL_TPS: float = 180_170.0
DEFAULT_A100_CLASSICAL_STEP_MS: float = 363.75


def _resolve_anchor_for_gpu(gpu_name: str) -> HardwareAnchorSpec:
    low = gpu_name.lower()
    if "a100" in low:
        return HardwareAnchorSpec(gpu_name, DEFAULT_A100_CLASSICAL_TPS, DEFAULT_A100_CLASSICAL_STEP_MS)
    return HardwareAnchorSpec(gpu_name, DEFAULT_5060TI_CLASSICAL_TPS, DEFAULT_5060TI_CLASSICAL_STEP_MS)


def run_phase1_speedrun(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Phase-1 zero-data-peek FineWeb wall-clock speedrun + calibrated 8xH100 projection."""
    out_json = Path(args.out_json or args.json_out or f".cache/live_logs/{args.run_key}_speedrun.json")
    ckpt_path = Path(args.save_ckpt) if args.save_ckpt else (REPO_ROOT / ".cache" / f"{args.run_key}_ckpt.pt")
    opt_cfg = FatQuantumOptConfig(
        muon_lr=float(args.muon_lr),
        phase_lr=float(args.phase_lr),
        head_lr=float(args.head_lr),
        bias_lr=float(args.bias_lr),
        scalar_lr=float(args.scalar_lr),
        use_compile=not bool(args.no_compile),
    )
    adapter = FatQuantumSpeedrunAdapter(
        name=args.run_key,
        preset=args.preset,
        opt_cfg=opt_cfg,
        save_ckpt_path=ckpt_path,
        use_fp8_readout=bool(args.use_fp8_readout),
    )
    targets = tuple(float(x.strip()) for x in str(args.targets).split(",") if x.strip())
    cfg = SpeedrunConfig(
        run_key=args.run_key,
        wave_id=args.wave_id,
        plan_id="EXPERIMENT_PLAN_115",
        hypothesis_intent=f"Wave 95 Phase-1 hardware-native >=50% MFU quantum speedrun ({args.preset}).",
        targets=targets,
        max_tokens=int(args.max_tokens),
        max_wall_s=float(args.max_wall_s),
        stop_when_all_targets_reached=bool(args.stop_on_targets),
        seq_len=int(args.seq_len),
        batch_tokens=int(args.batch_tokens),
        micro_batch_size=int(args.micro_batch_size),
        eval_interval_tokens=int(args.eval_interval_tokens),
        eval_batch_size=int(args.eval_batch_size),
        log_every_steps=int(args.log_every_steps),
        certify_official_10m=not bool(args.skip_official_10m),
        certify_final_policy="always" if not args.skip_official_10m else "never",
        max_eval_10m_tokens=int(args.max_eval_10m_tokens),
        compile_model=not bool(args.no_compile),
        seed=int(args.seed),
        out_json=out_json,
    )
    report = run_speedrun_benchmark(adapter, cfg)
    adapter.save_checkpoint(ckpt_path, step=int(report.measured.get("steps_completed", 0)))

    # Attach exact Muon/Adam/Embed partition & calibrated analytical 8xH100 projection
    payload = report.to_dict()
    try:
        if adapter.model is not None:
            part = partition_fat_quantum_parameters(adapter.model)
            muon_ps = (*part.complex_free_pairs, *part.complex_unitary_pairs, *part.real_muon_matrices)
            adam_ps = (*part.head_params, *part.bias_params, *part.scalar_params)
            emb_ps = part.phase_params
            payload["measured"]["muon_param_bytes"] = float(sum(p.numel() for p in muon_ps) * 2)
            payload["measured"]["adam_param_bytes"] = float(sum(p.numel() for p in adam_ps) * 2)
            payload["measured"]["embed_param_bytes"] = float(sum(p.numel() for p in emb_ps) * 2)
            p_flops = 0.0
            for p in part.real_muon_matrices:
                p_flops += _estimate_polar_express_flops(tuple(int(x) for x in p.shape), ns_steps=5)
            for idx_c in range(0, len(part.complex_free_pairs) + len(part.complex_unitary_pairs), 2):
                all_c = (*part.complex_free_pairs, *part.complex_unitary_pairs)
                shp = tuple(int(x) for x in all_c[idx_c].shape)
                c_shp = (*shp[:-1], 2 * shp[-1]) if len(shp) >= 2 else shp
                p_flops += _estimate_polar_express_flops(c_shp, ns_steps=5)
            payload["measured"]["polar_express_flops"] = float(p_flops)
        prof = model_profile_from_json(payload, model_name=args.run_key, gpu_name=report.gpu_name)
        anchor = _resolve_anchor_for_gpu(report.gpu_name)
        proj = project_single_gpu_to_8xh100(prof, anchor=anchor)
        payload["projected_8xh100"] = proj
        payload["measured"]["checkpoint_path"] = str(ckpt_path)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"[warn] 8xH100 projection skipped: {exc}", flush=True)

    print(
        f"\n[Phase 1 Complete] {args.run_key} | Official 10.49M CE={payload['measured'].get('best_official_10m_val_ce')} | "
        f"Rep64K={payload['measured'].get('best_rep64k_val_ce')} | "
        f"Steady={payload['measured'].get('steady_tok_per_s')} tok/s | ckpt={ckpt_path}",
        flush=True,
    )
    return payload


@torch.no_grad()
def evaluate_fair_high_t_denoising_nll(
    model: FatQuantumSpeedrunGPT,
    eval_pack: tuple[Tensor, Tensor],
    arm: DiffusionArmMode,
    t_eval: float = FAT_QUANTUM_STAGE2_DEFAULT_T_EVAL,
    block_size: int = FAT_QUANTUM_BD_BLOCK_SIZE,
    eval_seqs: int = 16,
) -> dict[str, float]:
    """Evaluate fair high-`t` (`t = 0.90`) block-denoising NLL & top-1 accuracy over valid `50,257` vocab."""
    model.eval()
    model.prepare_eval_cache()
    dev = next(model.parameters()).device
    x_all, _ = eval_pack
    n_seq = min(int(eval_seqs), int(x_all.size(0)))
    gen = torch.Generator(device=dev).manual_seed(2026)

    tot_nll = 0.0
    tot_ok = 0.0
    tot_tok = 0
    for i in range(0, n_seq, 4):
        xb = x_all[i : min(n_seq, i + 4)].to(dev, dtype=torch.long)
        bsz, seq_l = xb.shape
        t_tok = torch.full((bsz, seq_l), float(t_eval), device=dev, dtype=torch.float32)
        u = torch.rand((bsz, seq_l), generator=gen, device=dev, dtype=torch.float32)
        is_c = u < float(t_eval)
        if arm == "absorbing_mask":
            zt = torch.where(is_c, torch.full_like(xb, model.cfg.mask_token_id), xb)
            tgt = torch.where(is_c, xb, torch.full_like(xb, -100))
        else:
            r_tok = torch.randint(0, model.cfg.valid_vocab_size, xb.shape, generator=gen, device=dev, dtype=xb.dtype)
            zt = torch.where(is_c, r_tok, xb)
            tgt = torch.where(is_c, xb, torch.full_like(xb, -100))
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            h_2l = model._run_joint_trunk_eager(xb, zt, t_tok, block_size=block_size)
            h_bd = h_2l[:, seq_l:]
        nll_c, ok_c, cnt_c = model.eval_chunked_logits_loss_top1(h_bd, tgt)
        tot_nll += nll_c
        tot_ok += ok_c
        tot_tok += cnt_c

    nll = tot_nll / float(max(1, tot_tok))
    return {
        "t_eval": float(t_eval),
        "denoising_nll": round(nll, 6),
        "denoising_ppl": round(math.exp(min(20.0, nll)), 4),
        "denoising_top1_acc": round(100.0 * tot_ok / float(max(1, tot_tok)), 4),
        "scored_corrupt_tokens": float(tot_tok),
    }


@torch.no_grad()
def benchmark_kv_cached_parallel_vs_ar(
    model: FatQuantumSpeedrunGPT,
    prompt_tokens: Tensor,
    arm: DiffusionArmMode,
    block_size: int = FAT_QUANTUM_BD_BLOCK_SIZE,
    decode_steps: int = FAT_QUANTUM_STAGE2_DEFAULT_DECODE_STEPS,
    new_tokens: int = FAT_QUANTUM_STAGE2_DECODE_NEW_TOKENS,
) -> dict[str, Any]:
    """Measure KV-cached `s = 8` parallel block decoding `tok/s` vs sequential AR `tok/s` + sample text."""
    dev = next(model.parameters()).device
    prompt = prompt_tokens[:1, :FAT_QUANTUM_STAGE2_PROMPT_TOKENS].to(dev, dtype=torch.long)
    n_blks = max(1, int(new_tokens) // int(block_size))
    eff_new = n_blks * int(block_size)

    # Warmup
    _ = model.generate_ar_kv_cached(prompt, max_new_tokens=8)
    _ = model.generate_parallel_blocks_kv_cached(prompt, num_blocks=1, block_size=block_size, decode_steps=decode_steps, arm=arm)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    ar_seq = model.generate_ar_kv_cached(prompt, max_new_tokens=eff_new)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt_ar = max(1.0e-6, time.perf_counter() - t0)

    t1 = time.perf_counter()
    bd_seq = model.generate_parallel_blocks_kv_cached(
        prompt, num_blocks=n_blks, block_size=block_size, decode_steps=decode_steps, arm=arm
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dt_bd = max(1.0e-6, time.perf_counter() - t1)

    ar_tps = float(eff_new) / dt_ar
    bd_tps = float(eff_new) / dt_bd
    sample_prompt_txt, sample_ar_txt, sample_bd_txt = "", "", ""
    try:
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")
        sample_prompt_txt = enc.decode(prompt[0].tolist())
        sample_ar_txt = enc.decode(ar_seq[0, prompt.size(1) :].tolist())
        sample_bd_txt = enc.decode(bd_seq[0, prompt.size(1) :].tolist())
    except Exception:
        sample_prompt_txt = str(prompt[0, :16].tolist())
        sample_ar_txt = str(ar_seq[0, prompt.size(1) : prompt.size(1) + 24].tolist())
        sample_bd_txt = str(bd_seq[0, prompt.size(1) : prompt.size(1) + 24].tolist())

    return {
        "new_tokens": eff_new,
        "block_size": int(block_size),
        "decode_steps": int(decode_steps),
        "ar_wall_s": round(dt_ar, 4),
        "ar_tok_per_s": round(ar_tps, 2),
        "parallel_bd_wall_s": round(dt_bd, 4),
        "parallel_bd_tok_per_s": round(bd_tps, 2),
        "speedup_vs_ar": round(bd_tps / max(1.0e-6, ar_tps), 3),
        "sample_prompt": sample_prompt_txt,
        "sample_ar": sample_ar_txt,
        "sample_parallel_bd": sample_bd_txt,
    }


def run_phase2_diffusion_transfer(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Phase-2 Stage-2 DiffusionGemma `AR -> Joint AR+BD` transfer from a Phase-1 AR checkpoint."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_p = Path(args.init_ckpt)
    raw_ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    cfg = FatQuantumConfig(**raw_ckpt["cfg"])
    if dev.type != "cuda":
        cfg = FatQuantumConfig(**{**raw_ckpt["cfg"], "bfloat16_weights": False, "use_triton_attn": False, "use_triton_ce": False})
    model = FatQuantumSpeedrunGPT(cfg).to(dev)
    model.load_state_dict(raw_ckpt["state_dict"], strict=True)

    arm: DiffusionArmMode = args.diffusion_arm
    block_size = int(args.block_size)
    seq_l = int(args.seq_len)
    batch_seqs = max(1, int(args.batch_tokens) // seq_l)
    eff_batch = batch_seqs * seq_l
    total_steps = max(1, math.ceil(float(args.max_tokens) / float(eff_batch)))
    mb = max(1, min(batch_seqs, int(args.micro_batch_size)))

    val_pack = load_representative_shard0_64k_eval_pack(seq_len=seq_l)
    pre_ar_rep64k = evaluate_qubit_ensemble_rep64k(model, eval_pack=val_pack, seq_len=seq_l, batch_size=int(args.eval_batch_size))
    pre_bd = evaluate_fair_high_t_denoising_nll(model, val_pack, arm=arm, block_size=block_size)

    if not args.no_compile and dev.type == "cuda":
        model.enable_compiled_backbone(dynamic=False)

    opt_cfg = FatQuantumOptConfig(
        muon_lr=float(args.muon_lr) * FAT_QUANTUM_STAGE2_LR_SCALE,
        phase_lr=float(args.phase_lr) * FAT_QUANTUM_STAGE2_LR_SCALE,
        head_lr=float(args.head_lr) * FAT_QUANTUM_STAGE2_LR_SCALE,
        bias_lr=float(args.bias_lr) * FAT_QUANTUM_STAGE2_LR_SCALE,
        scalar_lr=float(args.scalar_lr) * FAT_QUANTUM_STAGE2_LR_SCALE,
        use_compile=(not bool(args.no_compile)) and dev.type == "cuda",
    )
    muon_opt, adam_opt = build_fat_quantum_optimizers(model, opt_cfg)
    base_lrs = [[float(pg["lr"]) for pg in opt.param_groups] for opt in (muon_opt, adam_opt)]
    bd_params = count_active_dense_and_sparse_params(model)

    intent = ExperimentIntentSpec(
        run_key=args.run_key,
        wave_id=args.wave_id,
        plan_id="EXPERIMENT_PLAN_115",
        task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 95 Phase-2 Stage-2 DiffusionGemma AR->Joint AR+BD transfer ({arm}, nelbo={args.use_nelbo_weight}).",
        architecture_summary=f"FatQuantumSpeedrunGPT({cfg.topology_mode}, d_c={cfg.complex_dim}, Stage2-{arm})",
        hardware_budget=torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        arch_family="fat_quantum_diffusion",
        batch_size=batch_seqs,
        seq_len=seq_l,
        total_steps=total_steps,
        target_tokens_M=round(float(total_steps * eff_batch) / 1.0e6, 4),
        params_M=round(bd_params.total_params / 1.0e6, 4),
        active_dense_params_M=round(bd_params.active_dense_params / 1.0e6, 4),
        embed_dim=cfg.real_dim,
        num_layers=cfg.effective_depth,
        schedule="wsd_stage2",
    )
    logger = StandardizedExperimentLogger(intent)
    logger.log_eval(0, {"tokens_M": 0.0, "val_ce": float(pre_ar_rep64k["val_ce"]), "val_ppl": float(pre_ar_rep64k["val_ppl"]), "tok_per_s": 0.0})
    print(
        f"[{args.run_key}] Pre-Stage2 | AR Rep64K={pre_ar_rep64k['val_ce']:.4f} | "
        f"High-t(0.90) Denoising NLL={pre_bd['denoising_nll']:.4f}",
        flush=True,
    )

    train_shards = discover_available_fineweb_shards(max_shards=2)
    streamer = BOSAlignedMultiShardStreamer(shard_paths=train_shards, packing_mode="bos_aligned_100pct", max_streams=max(64, batch_seqs))

    train_wall_s = 0.0
    for step in range(1, total_steps + 1):
        mult = compute_adapter_wsd_lr_mult(step, total_steps, warmup_steps=min(20, max(1, total_steps // 8)), cooldown_fraction=0.40)
        for opt, b_lrs in zip((muon_opt, adam_opt), base_lrs):
            for pg, blr in zip(opt.param_groups, b_lrs):
                pg["lr"] = blr * mult
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        xb_cpu, yb_cpu, _ = streamer.sample_sequential_batch(step_idx=step - 1, batch_size=batch_seqs, seq_len=seq_l, device=torch.device("cpu"))
        xb = xb_cpu.to(dev, dtype=torch.long, non_blocking=True)
        yb = yb_cpu.to(dev, dtype=torch.long, non_blocking=True)
        muon_opt.zero_grad(set_to_none=True)
        adam_opt.zero_grad(set_to_none=True)
        model.train()

        ar_acc = 0.0
        bd_acc = 0.0
        for m0 in range(0, batch_seqs, mb):
            m1 = min(batch_seqs, m0 + mb)
            w_mb = float(m1 - m0) / float(batch_seqs)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                loss, info = model.forward_joint_2l(
                    xb[m0:m1], yb[m0:m1], arm=arm, block_size=block_size, use_nelbo_weight=bool(args.use_nelbo_weight)
                )
            (loss * w_mb).backward()
            ar_acc += float(info["ar_loss"].item()) * w_mb
            bd_acc += float(info["bd_loss"].item()) * w_mb

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        muon_opt.step()
        adam_opt.step()
        wrap_fat_quantum_phases_(model)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt = max(1.0e-6, time.perf_counter() - t0)
        train_wall_s += dt
        if step == 1 or step % max(1, int(args.log_every_steps)) == 0 or step == total_steps:
            tok_m = (step * eff_batch) / 1.0e6
            tps = float(eff_batch) / dt
            logger.log_step(step, train_ce=ar_acc, tok_per_s=tps, lr_mult=mult, elapsed_min=train_wall_s / 60.0, tokens_M=tok_m)
            print(
                f"[{args.run_key}] Step {step}/{total_steps} ({tok_m:.2f}M tok) | "
                f"AR={ar_acc:.4f} | BD={bd_acc:.4f} | {tps:,.1f} tok/s | wall={train_wall_s/60.0:.2f}m",
                flush=True,
            )

    post_ar_rep64k = evaluate_qubit_ensemble_rep64k(model, eval_pack=val_pack, seq_len=seq_l, batch_size=int(args.eval_batch_size))
    post_bd = evaluate_fair_high_t_denoising_nll(model, val_pack, arm=arm, block_size=block_size)
    post_official = (
        evaluate_qubit_ensemble_shard0_validation(
            model, val_tokens=DEFAULT_FINEWEB_VAL_PATH, max_eval_tokens=int(args.max_eval_10m_tokens),
            batch_size=int(args.eval_batch_size), seq_len=seq_l,
        )
        if not args.skip_official_10m
        else None
    )
    decode_bench = benchmark_kv_cached_parallel_vs_ar(
        model, val_pack[0], arm=arm, block_size=block_size, decode_steps=FAT_QUANTUM_STAGE2_DEFAULT_DECODE_STEPS
    )

    if post_official is not None:
        logger.log_official_shard0(total_steps, {**post_official, "tokens_M": round((total_steps * eff_batch) / 1.0e6, 4)})
    summary = {
        "run_key": args.run_key,
        "init_ckpt": str(ckpt_p),
        "diffusion_arm": arm,
        "use_nelbo_weight": bool(args.use_nelbo_weight),
        "block_size": block_size,
        "steps": total_steps,
        "stage2_tokens_m": round((total_steps * eff_batch) / 1.0e6, 4),
        "train_wall_s": round(train_wall_s, 3),
        "pre_ar_rep64k": pre_ar_rep64k,
        "post_ar_rep64k": post_ar_rep64k,
        "ar_rep64k_delta_nats": round(float(post_ar_rep64k["val_ce"]) - float(pre_ar_rep64k["val_ce"]), 5),
        "post_official_10m_ar": post_official,
        "pre_high_t_denoising": pre_bd,
        "post_high_t_denoising": post_bd,
        "kv_cached_decode_bench": decode_bench,
    }
    logger.finalize(extra_summary=summary)
    out_p = Path(args.out_json or args.json_out or f".cache/live_logs/{args.run_key}_stage2.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[Phase 2 Complete] {args.run_key} ({arm}) | AR Rep64K: {pre_ar_rep64k['val_ce']:.4f} -> {post_ar_rep64k['val_ce']:.4f} | "
        f"Official 10.49M AR={post_official['val_ce'] if post_official else 'skipped'} | "
        f"t=0.90 Denoising NLL: {pre_bd['denoising_nll']:.4f} -> {post_bd['denoising_nll']:.4f} | "
        f"Parallel BD={decode_bench['parallel_bd_tok_per_s']:.1f} vs AR={decode_bench['ar_tok_per_s']:.1f} tok/s ({decode_bench['speedup_vs_ar']:.2f}x)",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 95 FatQuantumSpeedrunGPT Phase 1 & Phase 2 Runner")
    parser.add_argument("--run-key", type=str, default="w95_fat_quantum_12l_d512")
    parser.add_argument("--wave-id", type=str, default="W95")
    parser.add_argument("--preset", type=str, default="unlooped_12l_d512")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-tokens", type=int, default=FAT_QUANTUM_BATCH_TOKENS)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=32_768_000)
    parser.add_argument("--max-wall-s", type=float, default=0.0)
    parser.add_argument("--eval-interval-tokens", type=int, default=4_096_000)
    parser.add_argument("--log-every-steps", type=int, default=20)
    parser.add_argument("--targets", type=str, default="4.5,4.0,3.5,3.28")
    parser.add_argument("--stop-on-targets", action="store_true")
    parser.add_argument("--skip-official-10m", action="store_true")
    parser.add_argument("--max-eval-10m-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    parser.add_argument("--use-fp8-readout", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--muon-lr", type=float, default=0.03)
    parser.add_argument("--phase-lr", type=float, default=0.08)
    parser.add_argument("--head-lr", type=float, default=0.008)
    parser.add_argument("--bias-lr", type=float, default=0.03)
    parser.add_argument("--scalar-lr", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--save-ckpt", type=str, default="")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--json-out", type=str, default="")
    # Phase-2 Stage-2 DiffusionGemma args
    parser.add_argument("--stage2-diffusion", action="store_true")
    parser.add_argument("--init-ckpt", type=str, default="")
    parser.add_argument("--diffusion-arm", type=str, default="absorbing_mask", choices=("absorbing_mask", "uniform_random"))
    parser.add_argument("--block-size", type=int, default=FAT_QUANTUM_BD_BLOCK_SIZE)
    parser.add_argument("--use-nelbo-weight", action="store_true", default=True)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if args.stage2_diffusion:
        run_phase2_diffusion_transfer(args)
    else:
        run_phase1_speedrun(args)


if __name__ == "__main__":
    main()
