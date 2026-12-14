#!/usr/bin/env python3
"""Experiment 2: `12L x 512` Trunk Showdown & `r = 2` Fermi-Dirac Highway Transplant on Wave 114.

When to Use This Script:
- Run matched `50M`-token (`3,052` steps, `mb=4, ga=2`, `T=2048`, `2%` warmup + flat `1.0` LR,
  `bos_aligned_100pct`, `250W` cap) Official `FineWeb` runs comparing:
  - `--arm wave114_12l`: Pure-ket `Wave114CudaQuantumGPT` (`12L x 512`, `n_heads=8`, `damped`
    gates & Compact-WY, `A2+S2` readout, `Wave104SphericalEMeansTracker` + `Wave110CudaAsyncManifoldEma`).
  - `--arm wave114_12l_fd_r2`: Exact same `Wave114` `12L x 512` trunk wrapped in Option 2.6's
    `1x`-FLOP `r = 2` Fermi-Dirac `mHC` Highway (`Wave114FermiDiracHighwayGPT`).
- Also supports `--stage1-check` (20-step VRAM/throughput/Gate-G4 verification before `50M`).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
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

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
)
from qdlblocks.benchmarks.option26_calibration import query_gpu_power_limit_w  # noqa: E402
from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
)
from qdlblocks.benchmarks.shard0_representative_slice_calibrator import (  # noqa: E402
    load_representative_shard0_64k_eval_pack,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks.models.wave110_cuda_quantum_gpt import (  # noqa: E402
    Wave110CudaModelConfig,
    Wave110CudaQuantumGPT,
    Wave110CudaReadoutConfig,
)
from scripts.eval_wave110_cuda import (  # noqa: E402
    CudaEvalConfig,
    compute_wave110_param_counts,
    evaluate_official_10m_cuda,
    evaluate_rep64k_cuda,
)
from qdlblocks.models.wave112_cuda_quantum_gpt import Wave112CudaModelConfig  # noqa: E402
from qdlblocks.models.wave114_cuda_quantum_gpt import Wave114CudaModelConfig  # noqa: E402
from qdlblocks.models.wave114_fermi_dirac_highway import (  # noqa: E402
    Wave114FermiDiracHighwayGPT,
    init_wave114_fermi_dirac_model,
)
from qdlblocks.optim.wave110_cuda_riemannian_muon import (  # noqa: E402
    Wave110CudaAsyncManifoldEma,
    Wave110CudaOptimConfig,
    Wave110CudaRiemannianOptimizer,
)
from qdlblocks_jax.wave104_emeans_adaptive_povm import (  # noqa: E402
    Wave104EMeansConfig,
    Wave104SphericalEMeansTracker,
)
from qdlblocks_jax.wave109_schedules import (  # noqa: E402
    Wave109ScheduleConfig,
    parse_window_stages,
    resolve_wave109_window_stage,
)
from scripts.bench_m1_rtx3090_baseline import init_wave114_cuda_model  # noqa: E402
from scripts.run_option25_stage3_fineweb import (  # noqa: E402
    S3_GB_DIVISOR,
    S3_GIB_DIVISOR,
    S3_GRAD_CLIP,
    S3_PUREKET_ADAM_LR,
    S3_PUREKET_BETA_LR,
    S3_PUREKET_EMA_HORIZON_TOKENS,
    S3_PUREKET_EMA_UPDATE_TOKENS,
    S3_PUREKET_EMEANS_ASSIGN_TOKENS,
    S3_STEADY_WARMUP_SKIP_STEPS,
    _apply_emeans_refresh_cuda,
    _atomic_torch_save,
    build_wave114_cuda_optimizer,
    compute_pureket_beta_mult,
    compute_warmup_stable_lr_mult,
    discover_fineweb_train_shards,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
EXP2_WAVE_ID: str = "Opt26_Exp2_12L"
EXP2_PLAN_ID: str = "OPTION26_EXP2_WAVE114_12L_TRANSPLANT"
EXP2_D_C: int = 512
EXP2_N_HEADS: int = 8
EXP2_NUM_LAYERS: int = 12
EXP2_SEQ_LEN: int = 2048
EXP2_VALID_VOCAB: int = 50_257
EXP2_VOCAB_PAD: int = 50_304
EXP2_TARGET_TOKENS: int = 50_000_000
EXP2_SEED: int = 1337
EXP2_MUON_LR: float = 0.02
EXP2_WINDOW_STAGES: str = "0.0:128:3:1,0.125:256:3:1,0.35:512:3:1"
EXP2_MILESTONES_M: tuple[float, ...] = (5.0, 10.0, 20.0, 30.0, 40.0, 50.0)
EXP2_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "exp2_wave114_12l"


def build_wave114_12l_cfg(
    num_layers: int = EXP2_NUM_LAYERS,
    window_size: int = 128,
    window_pattern: str = "3:1",
    grad_checkpoint: bool = False,
) -> Wave114CudaModelConfig:
    """Build exact `Wave114CudaModelConfig` scaled cleanly to `num_layers` (`12L x 512`)."""
    ro_cfg = Wave110CudaReadoutConfig(
        readout_mode="a2_s2",
        d_model_ri=2 * EXP2_D_C,
        vocab_size=EXP2_VALID_VOCAB,
        vocab_pad=EXP2_VOCAB_PAD,
        chunk_tokens=2048,
        head_vocab=8192,
        num_clusters=32,
        cluster_cap=1344,
        tail_dim=EXP2_D_C,
        bucket_tok_cap=512,
        enable_int8_ste=False,
    )
    w110_cfg = Wave110CudaModelConfig(
        d_c=EXP2_D_C,
        n_heads=EXP2_N_HEADS,
        num_layers=int(num_layers),
        mlp_expansion=4.0,
        max_seq_len=EXP2_SEQ_LEN,
        bipartite_mat_dim=0,
        ve_num_phases=128,
        num_ve_banks=3,
        bos_token_id=50_256,
        bfloat16_weights=True,
        resid_scale=1.0 / math.sqrt(float(2 * int(num_layers))),
        rope_base=4096.0,
        window_size=int(window_size),
        window_pattern=str(window_pattern),
        attn_mode="p2_p4",
        gamma_raw_init=0.10,
        skip_mode="su2_cayley",
        mtp_weight=0.0,
        use_triton_attn=True,
        grad_checkpoint_blocks=bool(grad_checkpoint),
        readout_cfg=ro_cfg,
    )
    return Wave114CudaModelConfig(
        base=Wave112CudaModelConfig(base=w110_cfg, entangler_mode="none", wy_mode="damped"),
        gate_mode="damped",
    )


def build_exp2_optimizer(
    model: Wave110CudaQuantumGPT, opt_cfg: Wave110CudaOptimConfig
) -> Wave110CudaRiemannianOptimizer:
    """Build Wave 114 optimizer while routing `h_pre`/`h_post`/`h_ro`/`fd_frame` to scalar AdamW."""
    opt = build_wave114_cuda_optimizer(model, EXP2_D_C, opt_cfg, gate_mode="damped")
    remap_keys = ("h_pre_", "h_post_", "h_ro_", "fd_frame_re", "fd_frame_im", "fd_frame_logits")
    remap_names = {n for n in opt.named_params if any(k in n for k in remap_keys)}
    if remap_names:
        for k in list(opt._free_groups.keys()):
            kept = [t for t in opt._free_groups[k] if t[0] not in remap_names and t[1] not in remap_names]
            if kept:
                opt._free_groups[k] = kept
            else:
                opt._free_groups.pop(k, None)
        opt._real_muon = [n for n in opt._real_muon if n not in remap_names]
        for bkt_list in opt._adam_by_bkt.values():
            bkt_list[:] = [n for n in bkt_list if n not in remap_names]
        scalar_list = opt._adam_by_bkt.setdefault("scalar", [])
        for name in sorted(remap_names):
            p = opt.named_params[name]
            opt.muon_buf.pop(name, None)
            opt.buckets[name] = "scalar"
            if name not in scalar_list:
                scalar_list.append(name)
            if name not in opt.adam_m:
                opt.adam_m[name] = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
                opt.adam_v[name] = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
        scalar_list.sort()
    return opt


def _compile_exp2_blocks(model: Wave110CudaQuantumGPT) -> None:
    if isinstance(model, Wave114FermiDiracHighwayGPT):
        for k in model.fd_blocks:
            model.fd_blocks[k].compile(dynamic=False)
    else:
        for k in model.blocks:
            model.blocks[k].compile(dynamic=False)


def _eval_with_ema(
    model: Wave110CudaQuantumGPT,
    ema: Wave110CudaAsyncManifoldEma,
    fn: Any,
) -> Any:
    if (not ema.initialized) or ema.pending_tokens > 0:
        ema.maybe_update(model, 0, force=True)
    ema_sd = ema.export_state_dict()
    pmap = dict(model.named_parameters())
    backup: dict[str, torch.Tensor] = {}
    try:
        with torch.no_grad():
            for k, v in ema_sd.items():
                if k in pmap:
                    backup[k] = pmap[k].data.detach().cpu().clone()
                    pmap[k].data.copy_(v.to(device=pmap[k].device, dtype=pmap[k].dtype))
        return fn()
    finally:
        with torch.no_grad():
            for k, v in backup.items():
                pmap[k].data.copy_(v.to(device=pmap[k].device, dtype=pmap[k].dtype))


def run_stage1_check(arm: str, micro_batch: int, grad_accum: int, grad_ckpt: bool) -> dict[str, Any]:
    """Run Gate G4 + 16-step VRAM/throughput check for `wave114_12l` or `wave114_12l_fd_r2`."""
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(EXP2_SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w114_cfg = build_wave114_12l_cfg(grad_checkpoint=grad_ckpt)
    model: Wave110CudaQuantumGPT = (
        init_wave114_fermi_dirac_model(w114_cfg, seed=EXP2_SEED, device=dev)
        if arm == "wave114_12l_fd_r2"
        else init_wave114_cuda_model(w114_cfg, seed=EXP2_SEED, device=dev)
    )
    # Gate G4 check on small batch before compile.
    xb_g4 = torch.randint(0, EXP2_VALID_VOCAB, (1, 128), device=dev, dtype=torch.long)
    yb_g4 = torch.randint(0, EXP2_VALID_VOCAB, (1, 128), device=dev, dtype=torch.long)
    with StrictQuantumDispatchMode() as spy:
        l_g4 = model.forward_loss(xb_g4, yb_g4, False, False, None)
        assert isinstance(l_g4, torch.Tensor)
        l_g4.backward()
    g4_forb, g4_cplx = dict(spy.forbidden_hits()), list(spy.complex_alloc_ops)
    model.zero_grad(set_to_none=True)

    opt_cfg = Wave110CudaOptimConfig(
        muon_lr=EXP2_MUON_LR, adam_lr=S3_PUREKET_ADAM_LR, beta_lr=S3_PUREKET_BETA_LR,
        wd_mode="cautious", muon_wd=0.01, grad_clip_norm=S3_GRAD_CLIP,
    )
    opt = build_exp2_optimizer(model, opt_cfg)
    _compile_exp2_blocks(model)
    torch.cuda.reset_peak_memory_stats(dev)

    xb = torch.randint(0, EXP2_VALID_VOCAB, (micro_batch, EXP2_SEQ_LEN), device=dev, dtype=torch.long)
    yb = torch.randint(0, EXP2_VALID_VOCAB, (micro_batch, EXP2_SEQ_LEN), device=dev, dtype=torch.long)
    steady_s, steady_tok = 0.0, 0
    for s in range(1, 17):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        opt.zero_grad()
        ro_orig = model.readout.prepare_step_weights(torch.bfloat16, use_ste=False)
        ro_leaf = {k: v.detach().requires_grad_(True) for k, v in ro_orig.items()}
        for _ in range(grad_accum):
            loss_m = model.forward_loss(xb, yb, False, False, ro_leaf)
            assert isinstance(loss_m, torch.Tensor)
            (loss_m / float(grad_accum)).backward()
        ro_vals = [v for k, v in ro_orig.items() if ro_leaf[k].grad is not None]
        ro_grads = [ro_leaf[k].grad for k in ro_orig if ro_leaf[k].grad is not None]
        if ro_vals:
            torch.autograd.backward(ro_vals, ro_grads)
        opt.step(lr_mult=1.0, beta_mult=1.0)
        torch.cuda.synchronize(dev)
        if s > 6:
            steady_s += time.perf_counter() - t0
            steady_tok += micro_batch * grad_accum * EXP2_SEQ_LEN
    vram_gib = float(torch.cuda.max_memory_allocated(dev)) / S3_GIB_DIVISOR
    iso_err = 0.0
    eff_ranks = {}
    if isinstance(model, Wave114FermiDiracHighwayGPT):
        rows = model.get_layer_purity_and_eff_rank(xb[:2])
        iso_err = max(float(r["max_frob_err"]) for r in rows)
        eff_ranks = {r["layer_name"]: round(float(r["eff_rank_inv_purity"]), 4) for r in rows}
    res = {
        "arm": arm,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "grad_ckpt": grad_ckpt,
        "gpu_power_limit_w": query_gpu_power_limit_w(dev),
        "g4_forbidden": g4_forb,
        "g4_complex_ops": g4_cplx,
        "steady_tok_per_s": round(float(steady_tok) / max(1.0e-6, steady_s), 1),
        "peak_vram_gib": round(vram_gib, 3),
        "iso_err": round(iso_err, 7),
        "eff_ranks_inv": eff_ranks,
        "param_counts": compute_wave110_param_counts(model),
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def _eval_rep64k_w114(model: Wave110CudaQuantumGPT) -> dict[str, Any]:
    """Evaluate Wave 114 / FD-Highway model on exact stratified `Rep64K` using hoisted `A2+S2` weights."""
    model.eval()
    pre_ro = model.readout.prepare_step_weights(model.readout.w_root.dtype, use_ste=False)
    raw = evaluate_rep64k_cuda(model, pre_ro, EXP2_SEQ_LEN, 4)
    return {
        "val_ce": float(raw["ce"]),
        "val_ppl": float(raw["ppl"]),
        "top1_acc": float(raw["top1"]),
        "eval_tokens": int(raw["tokens"]),
        "eval_wall_s": float(raw["wall_s"]),
        "eval_tok_per_s": float(raw["tok_per_s"]),
    }


def _eval_off10m_w114(model: Wave110CudaQuantumGPT, val_path: Path) -> dict[str, Any]:
    """Evaluate Wave 114 / FD-Highway model on Official `10.49M` Shard-0 using hoisted `A2+S2` weights."""
    model.eval()
    if next(model.parameters()).is_cuda:
        torch.cuda.empty_cache()
    pre_ro = model.readout.prepare_step_weights(model.readout.w_root.dtype, use_ste=False)
    raw = evaluate_official_10m_cuda(
        model,
        pre_ro,
        CudaEvalConfig(val_path=val_path, max_eval_tokens=DEFAULT_SHARD0_VAL_TOKENS, batch_size=4, seq_len=EXP2_SEQ_LEN),
    )
    return {
        "val_ce": float(raw["ce"]),
        "val_ppl": float(raw["ppl"]),
        "top1_acc": float(raw["top1"]),
        "eval_tokens": int(raw["tokens"]),
        "eval_wall_s": float(raw["wall_s"]),
        "eval_tok_per_s": float(raw["tok_per_s"]),
    }


def run_exp2_50m(
    arm: str,
    micro_batch: int,
    grad_accum: int,
    grad_ckpt: bool,
    target_tokens: int,
    run_key: str,
    json_out: Path | None,
) -> dict[str, Any]:
    """Run matched `50M`-token Official `FineWeb` evaluation for `wave114_12l` or `wave114_12l_fd_r2`."""
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(EXP2_SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(EXP2_SEED)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    power_w = query_gpu_power_limit_w(dev)
    sched_cfg = Wave109ScheduleConfig(
        schedule_mode="wsd_flat", batch_schedule_mode="wsd_flat", window_stages=parse_window_stages(EXP2_WINDOW_STAGES)
    )
    win_init, pat_init = resolve_wave109_window_stage(0.0, sched_cfg, 128, "3:1")
    w114_cfg = build_wave114_12l_cfg(window_size=win_init, window_pattern=pat_init, grad_checkpoint=grad_ckpt)
    model: Wave110CudaQuantumGPT = (
        init_wave114_fermi_dirac_model(w114_cfg, seed=EXP2_SEED, device=dev)
        if arm == "wave114_12l_fd_r2"
        else init_wave114_cuda_model(w114_cfg, seed=EXP2_SEED, device=dev)
    )
    opt_cfg = Wave110CudaOptimConfig(
        muon_lr=EXP2_MUON_LR, adam_lr=S3_PUREKET_ADAM_LR, beta_lr=S3_PUREKET_BETA_LR,
        wd_mode="cautious", muon_wd=0.01, grad_clip_norm=S3_GRAD_CLIP,
        ema_horizon_tokens=S3_PUREKET_EMA_HORIZON_TOKENS, ema_update_every_tokens=S3_PUREKET_EMA_UPDATE_TOKENS,
    )
    opt = build_exp2_optimizer(model, opt_cfg)
    ema = Wave110CudaAsyncManifoldEma(
        horizon_tokens=S3_PUREKET_EMA_HORIZON_TOKENS, update_every_tokens=S3_PUREKET_EMA_UPDATE_TOKENS
    )
    tracker = Wave104SphericalEMeansTracker(
        Wave104EMeansConfig(
            vocab_size=EXP2_VALID_VOCAB, head_vocab=8192, num_clusters=32,
            cluster_cap=1344, d_model_ri=2 * EXP2_D_C, assign_step=400, seed=EXP2_SEED,
        )
    )
    eff_seqs = int(micro_batch) * int(grad_accum)
    eff_toks = eff_seqs * EXP2_SEQ_LEN
    total_steps = max(1, int(math.ceil(float(target_tokens) / float(eff_toks))))
    warmup_steps = max(1, int(round(0.02 * float(total_steps))))
    counts = compute_wave110_param_counts(model)
    hw_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    resolved_key = run_key.strip() or f"exp2_{arm}_50m"

    intent = ExperimentIntentSpec(
        run_key=resolved_key,
        wave_id=EXP2_WAVE_ID,
        plan_id=EXP2_PLAN_ID,
        task_domain="fineweb_speedrun",
        hypothesis_intent=f"Exp 2: {arm} (12Lx512) at {power_w}W over {target_tokens / 1e6:.1f}M FineWeb tokens.",
        architecture_summary=f"{arm} 12Lx512 A2+S2",
        hardware_budget=f"{hw_name} ({power_w}W local RTX 3090)",
        batch_size=eff_seqs,
        seq_len=EXP2_SEQ_LEN,
        total_steps=total_steps,
        target_tokens_M=round(float(target_tokens) / 1.0e6, 3),
        params_M=round(float(counts["total_params"]) / 1.0e6, 3),
        active_dense_params_M=round(float(counts["active_non_phase_params"]) / 1.0e6, 3),
        embed_dim=EXP2_D_C,
        num_layers=EXP2_NUM_LAYERS,
        arch_family=arm,
        schedule="warmup_2pct_stable_no_decay",
    )
    logger = StandardizedExperimentLogger(intent)
    val_path = DEFAULT_FINEWEB_VAL_PATH

    try:
        with _TrainingShardReadSpy() as spy:
            eval_pack = load_representative_shard0_64k_eval_pack(seq_len=EXP2_SEQ_LEN, cache_dir=val_path.parent)
            s0_rep = _eval_rep64k_w114(model)
            s0_off = _eval_off10m_w114(model, val_path)
            if spy.violations:
                raise RuntimeError(f"Step-0 training shard read violations: {spy.violations}")
        print(f"[{resolved_key}] Step 0 Rep64K={s0_rep['val_ce']:.4f} Off10M={s0_off['val_ce']:.6f} spy_violations=0", flush=True)

        _compile_exp2_blocks(model)
        train_shards = discover_fineweb_train_shards(max_shards=9)
        streamer = BOSAlignedMultiShardStreamer(
            shard_paths=train_shards, packing_mode="bos_aligned_100pct", max_streams=max(64, eff_seqs)
        )
        ms_toks = [int(round(m * 1.0e6)) for m in EXP2_MILESTONES_M]
        ms_idx = 0
        tokens_seen, step_idx, train_wall_s = 0, 0, 0.0
        steady_tokens, steady_wall_s, skipped_steps = 0, 0.0, 0
        emeans_done = False
        milestones: list[dict[str, Any]] = []
        last_raw_off, last_ema_off = None, None

        while tokens_seen < int(target_tokens):
            step_idx += 1
            lr_mult = compute_warmup_stable_lr_mult(step_idx, total_steps, warmup_steps)
            prog = min(1.0, float(tokens_seen) / float(max(1, target_tokens)))
            win_now, pat_now = resolve_wave109_window_stage(prog, sched_cfg, 128, "3:1")
            if win_now != model.cfg.window_size or pat_now != model.cfg.window_pattern:
                model.cfg = replace(model.cfg, window_size=win_now, window_pattern=pat_now)
            beta_m = compute_pureket_beta_mult(tokens_seen)
            need_track = (not emeans_done) and ((step_idx - 1) % 4 == 0)

            xb_cpu, yb_cpu, _ = streamer.sample_sequential_batch(
                step_idx=step_idx - 1, batch_size=eff_seqs, seq_len=EXP2_SEQ_LEN, device=torch.device("cpu")
            )
            t0 = time.perf_counter()
            model.train()
            opt.zero_grad()
            ro_orig = model.readout.prepare_step_weights(torch.bfloat16 if dev.type == "cuda" else torch.float32, use_ste=False)
            ro_leaf = {k: v.detach().requires_grad_(True) for k, v in ro_orig.items()}
            loss_sum = 0.0
            for ga in range(grad_accum):
                s0_i, s1_i = ga * micro_batch, (ga + 1) * micro_batch
                xm = xb_cpu[s0_i:s1_i].to(device=dev, dtype=torch.long, non_blocking=True)
                ym = yb_cpu[s0_i:s1_i].to(device=dev, dtype=torch.long, non_blocking=True)
                want_aux = need_track and (ga == 0)
                res = model.forward_loss(xm, ym, False, want_aux, ro_leaf)
                if want_aux:
                    loss_m, xc_m = res  # type: ignore[misc]
                    tracker.update_from_batch(xc_m.float().cpu().numpy(), yb_cpu[s0_i:s1_i].numpy(), step_idx - 1)
                else:
                    loss_m = res  # type: ignore[assignment]
                (loss_m / float(grad_accum)).backward()
                loss_sum += float(loss_m.detach().item()) / float(grad_accum)
            ro_vals = [v for k, v in ro_orig.items() if ro_leaf[k].grad is not None]
            ro_grads = [ro_leaf[k].grad for k in ro_orig if ro_leaf[k].grad is not None]
            if ro_vals:
                torch.autograd.backward(ro_vals, ro_grads)
            step_res = opt.step(lr_mult=float(lr_mult), beta_mult=beta_m)
            ema.maybe_update(model, eff_toks)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt_step = max(1.0e-6, time.perf_counter() - t0)
            train_wall_s += dt_step
            tokens_seen += eff_toks
            if step_res.get("skipped", False):
                skipped_steps += 1
            if step_idx > S3_STEADY_WARMUP_SKIP_STEPS:
                steady_tokens += eff_toks
                steady_wall_s += dt_step
            if (not emeans_done) and tokens_seen >= S3_PUREKET_EMEANS_ASSIGN_TOKENS:
                _apply_emeans_refresh_cuda(model, tracker, opt, ema)
                emeans_done = True
                print(f"[{resolved_key}] Applied Wave104 spherical e-means cluster assignment @ {tokens_seen/1e6:.2f}M", flush=True)

            steady_avg = float(steady_tokens) / max(1.0e-6, steady_wall_s) if steady_wall_s > 0.0 else float(tokens_seen) / train_wall_s
            if step_idx == 1 or (step_idx % 50 == 0) or tokens_seen >= int(target_tokens):
                logger.log_step(step_idx, train_ce=round(loss_sum, 6), tok_per_s=round(steady_avg, 1), lr_mult=round(lr_mult, 5), tokens_M=round(tokens_seen / 1e6, 4))
                print(f"[{resolved_key}] step={step_idx}/{total_steps} tok={tokens_seen/1e6:.2f}M train_ce={loss_sum:.4f} tok/s={steady_avg:,.1f} wall={train_wall_s:.1f}s", flush=True)

            while ms_idx < len(ms_toks) and tokens_seen >= ms_toks[ms_idx]:
                m_int = int(round(EXP2_MILESTONES_M[ms_idx]))
                is_fin = tokens_seen >= int(target_tokens) or m_int == 50
                raw_rep = _eval_rep64k_w114(model)
                raw_off = _eval_off10m_w114(model, val_path) if is_fin else None
                ema_eval = _eval_with_ema(
                    model,
                    ema,
                    lambda: {
                        "rep64k": _eval_rep64k_w114(model),
                        "off10m": _eval_off10m_w114(model, val_path) if is_fin else None,
                    },
                )
                ema_rep, ema_off = ema_eval["rep64k"], ema_eval["off10m"]
                if is_fin:
                    last_raw_off, last_ema_off = raw_off, ema_off
                    EXP2_CKPT_DIR.mkdir(parents=True, exist_ok=True)
                    _atomic_torch_save({"arch": arm, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, EXP2_CKPT_DIR / f"{resolved_key}_tok50M.pt")
                    _eval_with_ema(
                        model, ema, lambda: _atomic_torch_save({"arch": arm, "ema": True, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, EXP2_CKPT_DIR / f"{resolved_key}_tok50M_ema.pt")
                    )
                milestones.append({"tag": f"tok{m_int}M", "step": step_idx, "tokens_seen": tokens_seen, "raw_rep64k": raw_rep, "ema_rep64k": ema_rep, "raw_official_10m": raw_off, "ema_official_10m": ema_off})
                print(
                    f"[{resolved_key}][tok{m_int}M] Rep64K(raw/ema)={raw_rep['val_ce']:.4f}/{ema_rep['val_ce']:.4f} "
                    f"Off10M(raw/ema)={raw_off['val_ce'] if raw_off else 'skip'}/{ema_off['val_ce'] if ema_off else 'skip'}",
                    flush=True,
                )
                ms_idx += 1

        eff_rows = model.get_layer_purity_and_eff_rank(eval_pack[0][:2].to(dev)) if isinstance(model, Wave114FermiDiracHighwayGPT) else []
        steady_tok_s = float(steady_tokens) / max(1.0e-6, steady_wall_s)
        peak_bytes = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
        summary: dict[str, Any] = {
            "run_key": resolved_key,
            "arm": arm,
            "gpu_name": hw_name,
            "gpu_power_limit_w": power_w,
            "num_steps": int(step_idx),
            "tokens_seen": int(tokens_seen),
            "train_wall_s": round(train_wall_s, 2),
            "steady_tok_per_s": round(steady_tok_s, 2),
            "peak_vram_gb": round(float(peak_bytes) / S3_GB_DIVISOR, 3),
            "peak_vram_gib": round(float(peak_bytes) / S3_GIB_DIVISOR, 3),
            "param_counts": counts,
            "skipped_steps": int(skipped_steps),
            "step0_rep64k_ce": s0_rep["val_ce"],
            "step0_official_10m_ce": s0_off["val_ce"],
            "official_10m_raw_val_ce": last_raw_off["val_ce"] if last_raw_off else None,
            "official_10m_ema_val_ce": last_ema_off["val_ce"] if last_ema_off else None,
            "final_official_10m": last_raw_off,
            "official_10m_ema": last_ema_off,
            "layer_eff_ranks_inv": {r["layer_name"]: round(float(r["eff_rank_inv_purity"]), 4) for r in eff_rows},
            "iso_err": round(max((float(r["max_frob_err"]) for r in eff_rows), default=0.0), 8),
            "milestones": milestones,
            "zero_data_peek_verified": True,
        }
        logger.finalize(extra_summary=summary)
        if json_out is not None:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[DONE {resolved_key}] tok={tokens_seen/1e6:.2f}M wall={train_wall_s:.1f}s tok/s={steady_tok_s:,.1f} raw_off10M={summary['official_10m_raw_val_ce']} ema_off10M={summary['official_10m_ema_val_ce']}", flush=True)
        return summary
    finally:
        ema.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment 2: Wave 114 12L vs Wave 114 12L + r=2 Fermi-Dirac Highway")
    p.add_argument("--arm", choices=["wave114_12l", "wave114_12l_fd_r2"], required=True)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--target-tokens", type=int, default=EXP2_TARGET_TOKENS)
    p.add_argument("--run-key", type=str, default="")
    p.add_argument("--json-out", type=str, default="")
    p.add_argument("--stage1-check", action="store_true")
    args = p.parse_args()
    if args.stage1_check:
        run_stage1_check(args.arm, int(args.micro_batch_size), int(args.grad_accum), bool(args.grad_ckpt))
    else:
        run_exp2_50m(
            arm=args.arm,
            micro_batch=int(args.micro_batch_size),
            grad_accum=int(args.grad_accum),
            grad_ckpt=bool(args.grad_ckpt),
            target_tokens=int(args.target_tokens),
            run_key=args.run_key,
            json_out=Path(args.json_out) if args.json_out else None,
        )


if __name__ == "__main__":
    main()
