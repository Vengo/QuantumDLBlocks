#!/usr/bin/env python3
"""Wave 110 Unified `v6e-1` Runner: `mb ∈ {2,4,8}` Roofline Gate + `SU(2)` U-Net Skips, `t+2` MTP, & `e-means` Refresh.

When to Use This Script:
- Run `--bench-mb-only` on Colab TPU `v6e-1` (`32 GB` HBM, `256×256` MXU) to sweep `mb ∈ {2, 4, 8}`
  and measure exact throughput/MFU/HBM before launching multi-billion-token `v6e-1` runs.
- Run controlled `250M`-token Wave 110 (`EXPERIMENT_PLAN_130.md`) ablations (`U1`, `M1`, `E1`, `C1`)
  comparing `SU(2)` Cayley U-Net mirror skips, train-only `t+2` root-cluster MTP `P11`, and mid-run
  `e-means` cluster refresh (`tau = 0.25`) against Wave 109's `8L×768` (`p2_p4 + prog_win_rope`) control.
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

import numpy as np
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX  # noqa: E402

if HAS_JAX:
    import jax
    import jax.numpy as jnp

    _ = jax.devices()
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
    format_intent_header_block,
)
from qdlblocks.benchmarks.speedrun_adapters import DEFAULT_FINEWEB_VAL_PATH, load_rep64k_or_synthetic_pack  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import W83C_MIN_VAL_SHARD_BYTES, _download_single_fineweb_shard  # noqa: E402
from qdlblocks_jax.wave104_emeans_adaptive_povm import Wave104EMeansConfig, Wave104SphericalEMeansTracker  # noqa: E402
from qdlblocks_jax.wave105_a2s2_and_capped_beta import WAVE105_A2_CLUSTER_CAP, WAVE105_A2_HEAD_VOCAB, WAVE105_A2_NUM_CLUSTERS  # noqa: E402
from qdlblocks_jax.wave105_optax_muon import apply_a2s2_emeans_assignment_step, compute_token_beta_mult  # noqa: E402
from qdlblocks_jax.wave107_riemannian_stiefel_muon import compute_manifold_orthogonality_errors  # noqa: E402
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import (  # noqa: E402
    WAVE108_PREFETCH_QUEUE_DEPTH,
    WAVE108_WSD_MIN_LR_RATIO,
    AsyncDeviceBatchPrefetcher,
)
from qdlblocks_jax.wave109_optax_muon import (  # noqa: E402
    WAVE109_EMA_UPDATE_EVERY_TOKENS,
    Wave109AsyncManifoldCPUEmaOffloader,
    Wave109JaxOptimConfig,
    build_wave109_jax_train_state,
)
from qdlblocks_jax.wave109_pallas_kernels import WAVE109_GAMMA_RAW_INIT  # noqa: E402
from qdlblocks_jax.wave109_pallas_model import (  # noqa: E402
    compute_wave109_analytical_flops_per_token,
    count_wave109_parameter_breakdown,
)
from qdlblocks_jax.wave109_schedules import (  # noqa: E402
    WAVE109_KCAP_STRIDE,
    WAVE109_MAX_SHARDS,
    Wave109ScheduleConfig,
    compute_wave109_lr_mult,
    ensure_wave109_fineweb_shards_cached,
    evict_stale_compiled_buckets,
    load_wave109_resume_bundle,
    pack_step_scalars_jax,
    parse_window_stages,
    resolve_wave109_num_shards,
    resolve_wave109_step_bucket,
    resolve_wave109_window_stage,
    run_step0_zero_peek_eval,
    save_wave109_resume_bundle,
)
from qdlblocks_jax.wave110_unet_mtp_and_emeans import (  # noqa: E402
    WAVE110_EMEANS_REFRESH_TAU,
    WAVE110_MTP_DEFAULT_WEIGHT,
    Wave110JaxModelConfig,
    init_wave110_aux_state,
    init_wave110_jax_params,
    make_wave110_jax_train_step,
    prepare_wave110_step_weights,
    save_wave110_checkpoint_as_torch_pt,
    wave110_forward_loss_from_hoisted,
)
from scripts.run_wave103_jax_pallas_scaling import REP64K_CANONICAL_SEQ_LEN  # noqa: E402
from scripts.run_wave106_jax_scaling import _sample_micro_batch_np  # noqa: E402
from scripts.run_wave109_scaling import (  # noqa: E402
    WAVE109_DEFAULT_SEED,
    WAVE109_TPU_V5E1_BF16_TFLOPS,
    WAVE109_TPU_V6E1_BF16_TFLOPS,
    Wave109RunSpec,
    _build_w109_cfg,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_130.md Section 3
# ==============================================================================
WAVE110_V6E1_MAX_HBM_GB: float = 26.0
WAVE110_BENCH_MB_LIST: tuple[int, ...] = (2, 4, 8)
WAVE110_BENCH_SEQ_LEN: int = 2048
WAVE110_BENCH_BATCH_TOKENS: int = 65_536
WAVE110_BENCH_WARMUP_STEPS: int = 2
WAVE110_BENCH_TIMED_STEPS: int = 8
WAVE110_DEFAULT_WINDOW_STAGES: str = "0.0:128:3:1,0.35:256:3:1,0.70:512:1:1"
WAVE110_DEFAULT_MLP_EXPANSION: float = 4.0
WAVE110_DEFAULT_SAVE_EVERY_TOKENS: int = 67_108_864


def _parse_token_milestones(spec: str) -> list[int]:
    """Parse comma-separated token milestones (e.g. `100M,250M` or `250000000`) into sorted ints."""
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


def _build_w110_base_cfg(
    spec: Wave109RunSpec, runtime_tuple: tuple[bool, int, int, int, str], mlp_expansion: float
) -> Wave109JaxModelConfig:
    return replace(_build_w109_cfg(spec, runtime_tuple), mlp_expansion=float(mlp_expansion))


def _eval_rep64k_w110_jax(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave110JaxModelConfig, eval_pack: tuple[torch.Tensor, torch.Tensor]
) -> dict[str, float]:
    hw = prepare_wave110_step_weights(params, aux_state, cfg, eval_mode=True)
    x_all, y_all = eval_pack
    n_seq, bsz, losses = int(x_all.shape[0]), 2, []
    eval_fn = jax.jit(
        lambda xm, ym: wave110_forward_loss_from_hoisted(hw, xm, ym, cfg, aux_state=aux_state, eval_mode=True, return_aux=False)
    )
    for i in range(0, n_seq, bsz):
        xm = jnp.asarray(x_all[i : i + bsz].numpy(), dtype=jnp.int32)
        ym = jnp.asarray(y_all[i : i + bsz].numpy(), dtype=jnp.int32)
        losses.append(float(eval_fn(xm, ym)))
    ce = float(np.mean(losses))
    return {"val_ce": ce, "val_ppl": float(pow(math.e, min(ce, 20.0)))}


def _save_w110_jax_milestone(
    state_bundle: tuple[dict[str, Any], dict[str, Any] | None, Wave109AsyncManifoldCPUEmaOffloader],
    eval_cfg: Wave110JaxModelConfig,
    eval_pack: tuple[torch.Tensor, torch.Tensor],
    ckpt_dir: Path,
    run_key: str,
    milestone_tok: int,
) -> dict[str, Any]:
    """Save raw + EMA milestone `.pt` checkpoints and evaluate `Rep64K` on EMA (`6` args <= 8)."""
    params, aux_state, ema_off = state_bundle
    m_tag = _format_milestone_tag(milestone_tok)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_ckpt = save_wave110_checkpoint_as_torch_pt(params, eval_cfg, ckpt_dir / f"{run_key}_tok{m_tag}.pt", aux_state)
    ema_off.wait_pending()
    ema_params = ema_off.export_params()
    ema_ckpt = save_wave110_checkpoint_as_torch_pt(ema_params, eval_cfg, ckpt_dir / f"{run_key}_tok{m_tag}_ema.pt", aux_state)
    ema_ev = _eval_rep64k_w110_jax(ema_params, aux_state, eval_cfg, eval_pack)
    print(
        f"[W110 Milestone tok={m_tag}] ema_rep64k_ce={ema_ev['val_ce']:.4f} "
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


def _build_w110_spec(args: argparse.Namespace) -> Wave109RunSpec:
    return Wave109RunSpec(
        run_key=args.run_key,
        num_layers=int(args.num_layers),
        d_c=int(args.d_c),
        n_heads=int(args.n_heads),
        tail_dim=int(args.d_c),
        bipartite_mat_dim=0,
        resid_scale=0.0,
        rope_base=float(args.rope_base),
        window_size=256,
        window_pattern="3:1",
        window_stages=str(args.window_stages),
        attn_mode="p2_p4",
        gamma_raw_init=float(WAVE109_GAMMA_RAW_INIT),
        base_micro_batch=int(args.base_micro_batch),
        base_batch_tokens=65_536,
        target_tokens=int(args.target_tokens),
        schedule_mode="wsd_ramp",
        batch_schedule_mode="wsd_ramp",
        abs_batch_milestones="",
        lr_scale_mode="coupled",
        cosine_horizon_mult=1.0,
        wsd_cooldown_frac=0.20,
        muon_lr=0.01,
        adam_lr=0.0003,
        phase_lr=0.0,
        head_root_lr=0.0,
        head_fine_lr=0.0,
        beta_lr=0.01,
        coinc_lr=0.0,
        attn_gamma_lr=0.0,
        beta_freeze_tokens=6_553_600,
        wd_mode="cautious",
        muon_wd=0.01,
        head_wd=0.0,
        unitary_anchor_decay=0.0,
        ema_mode="async_cpu",
        ema_every_tokens=WAVE109_EMA_UPDATE_EVERY_TOKENS,
        enable_int8_ste=False,
        int8_ste_start_frac=0.80,
        emeans_assign_tokens=13_107_200,
        k_capture=2,
        k_capture_every=WAVE109_KCAP_STRIDE,
        num_shards=min(WAVE109_MAX_SHARDS, max(4, int(args.num_shards))),
        resume_ckpt=args.resume_ckpt,
        save_every_tokens=int(args.save_every_tokens),
        eval_every_tokens=int(args.eval_every_tokens),
        log_every=int(args.log_every),
        smoke_steps=int(args.smoke_steps),
        ckpt_dir=Path(args.ckpt_dir),
        json_out=Path(args.json_out),
    )


def run_v6e1_mb_roofline_bench(args: argparse.Namespace) -> dict[str, Any]:
    """Benchmark `mb ∈ {2, 4, 8}` on live TPU (`v6e-1` `32 GB` HBM) for `8L×768` (`p2_p4`)."""
    spec = _build_w110_spec(args)
    dk = str(jax.devices()[0].device_kind).lower() if HAS_JAX else "cpu"
    peak_tf = WAVE109_TPU_V6E1_BF16_TFLOPS if ("v6" in dk or "trillium" in dk) else WAVE109_TPU_V5E1_BF16_TFLOPS
    opt_cfg = Wave109JaxOptimConfig()
    rows: list[dict[str, Any]] = []
    for mb in WAVE110_BENCH_MB_LIST:
        ga = max(1, WAVE110_BENCH_BATCH_TOKENS // (mb * WAVE110_BENCH_SEQ_LEN))
        w109_c = _build_w110_base_cfg(spec, (False, mb, WAVE110_BENCH_SEQ_LEN, 256, "3:1"), float(args.mlp_expansion))
        w110_c = Wave110JaxModelConfig(base=w109_c, skip_mode=str(args.skip_mode), mtp_weight=float(args.mtp_weight))
        params = init_wave110_jax_params(w110_c, seed=WAVE109_DEFAULT_SEED)
        aux_s = init_wave110_aux_state(w110_c)
        opt_s, opt_m = build_wave109_jax_train_state(params, w109_c, opt_cfg)
        step_fn = make_wave110_jax_train_step(w110_c, opt_m, k_capture=0)
        rng = np.random.default_rng(110 + mb)
        x_dev = jnp.asarray(rng.integers(0, 50_256, size=(ga, mb, WAVE110_BENCH_SEQ_LEN), dtype=np.int32))
        y_dev = jnp.asarray(rng.integers(0, 50_256, size=(ga, mb, WAVE110_BENCH_SEQ_LEN), dtype=np.int32))
        lrm = jnp.array(1.0, dtype=jnp.float32)
        lrs = jnp.ones((5,), dtype=jnp.float32)
        bm = jnp.array(1.0, dtype=jnp.float32)
        t_c0 = time.perf_counter()
        for _ in range(WAVE110_BENCH_WARMUP_STEPS):
            params, opt_s, loss_arr, _ = step_fn(params, opt_s, aux_s, x_dev, y_dev, lrm, lrs, bm)
        jax.block_until_ready(loss_arr)
        compile_s = time.perf_counter() - t_c0
        t0 = time.perf_counter()
        for _ in range(WAVE110_BENCH_TIMED_STEPS):
            params, opt_s, loss_arr, _ = step_fn(params, opt_s, aux_s, x_dev, y_dev, lrm, lrs, bm)
        jax.block_until_ready(loss_arr)
        dt_s = (time.perf_counter() - t0) / float(WAVE110_BENCH_TIMED_STEPS)
        tps = float(ga * mb * WAVE110_BENCH_SEQ_LEN) / max(1e-6, dt_s)
        fl_d = compute_wave109_analytical_flops_per_token(w109_c, WAVE110_BENCH_SEQ_LEN, WAVE110_BENCH_BATCH_TOKENS)
        f_tok = float(fl_d.get("model_flops_per_tok", fl_d.get("active_total_flops_per_tok", 0.0)))
        mfu_pct = 100.0 * (tps * f_tok / 1.0e12) / peak_tf
        stats = jax.devices()[0].memory_stats() or {}
        hbm_gb = float(stats.get("peak_bytes_in_use", 0)) / 1.0e9
        row = {
            "mb": mb,
            "ga": ga,
            "tok_per_s": round(tps, 2),
            "mfu_pct": round(mfu_pct, 3),
            "peak_hbm_gb": round(hbm_gb, 3),
            "compile_s": round(compile_s, 2),
            "hbm_ok": bool(hbm_gb <= WAVE110_V6E1_MAX_HBM_GB),
        }
        rows.append(row)
        print(f"[W110 v6e-1 Bench] mb={mb} ga={ga} tps={tps:.1f} mfu={mfu_pct:.2f}% hbm={hbm_gb:.2f}GB compile={compile_s:.1f}s", flush=True)
    best = max([r for r in rows if r["hbm_ok"]], key=lambda r: r["tok_per_s"])
    out = {"device_kind": dk, "peak_tflops": peak_tf, "skip_mode": args.skip_mode, "mtp_weight": args.mtp_weight, "rows": rows, "best_mb": best["mb"]}
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_wave110_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one Wave 110 training run (`U1`/`M1`/`E1`/`C1`) with mid-run `e-means` refresh."""
    spec = _build_w110_spec(args)
    dk = str(jax.devices()[0].device_kind).lower() if HAS_JAX else "cpu"
    peak_tf = WAVE109_TPU_V6E1_BF16_TFLOPS if ("v6" in dk or "trillium" in dk) else WAVE109_TPU_V5E1_BF16_TFLOPS
    sched_cfg = Wave109ScheduleConfig(
        schedule_mode="wsd_ramp",
        batch_schedule_mode="wsd_ramp",
        wsd_cooldown_frac=0.20,
        min_lr_ratio=WAVE108_WSD_MIN_LR_RATIO,
        base_batch_tokens=65_536,
        base_micro_batch=spec.base_micro_batch,
        lr_scale_mode="coupled",
        window_stages=parse_window_stages(spec.window_stages),
    )
    init_win, init_pat = resolve_wave109_window_stage(0.0, sched_cfg, 256, "3:1")
    mlp_exp = float(args.mlp_expansion)
    w109_eval = _build_w110_base_cfg(spec, (False, 2, 2048, init_win, init_pat), mlp_exp)
    w110_eval = Wave110JaxModelConfig(
        base=w109_eval,
        skip_mode=str(args.skip_mode),
        mtp_weight=float(args.mtp_weight),
        emeans_refresh_tau=float(args.emeans_refresh_tau),
    )
    opt_cfg = Wave109JaxOptimConfig()
    params = init_wave110_jax_params(w110_eval, seed=WAVE109_DEFAULT_SEED)
    aux_state = init_wave110_aux_state(w110_eval)
    p_info = count_wave109_parameter_breakdown(params, aux_state)
    opt_state, opt_meta = build_wave109_jax_train_state(params, w109_eval, opt_cfg)
    ema_off = Wave109AsyncManifoldCPUEmaOffloader(
        horizon_tokens=min(opt_cfg.ema_horizon_tokens, max(16_384_000, spec.target_tokens // 6)),
        async_enabled=True,
    )
    tracker = Wave104SphericalEMeansTracker(
        Wave104EMeansConfig(
            head_vocab=WAVE105_A2_HEAD_VOCAB,
            num_clusters=WAVE105_A2_NUM_CLUSTERS,
            cluster_cap=WAVE105_A2_CLUSTER_CAP,
            d_model_ri=2 * int(spec.d_c),
            assign_step=400,
        )
    )
    if (not DEFAULT_FINEWEB_VAL_PATH.exists()) or DEFAULT_FINEWEB_VAL_PATH.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    eval_pack = load_rep64k_or_synthetic_pack(
        REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=w109_eval.readout_cfg.vocab_size, val_shard_path=DEFAULT_FINEWEB_VAL_PATH
    )
    step0_metrics = run_step0_zero_peek_eval(lambda: _eval_rep64k_w110_jax(params, aux_state, w110_eval, eval_pack))
    resume_blob = (
        torch.load(str(spec.resume_ckpt), map_location="cpu", weights_only=False)
        if (spec.resume_ckpt and spec.resume_ckpt.exists())
        else None
    )
    n_shards = resolve_wave109_num_shards(spec.target_tokens, resume_blob, num_shards_override=spec.num_shards)
    del resume_blob
    train_paths = ensure_wave109_fineweb_shards_cached(max_shards=n_shards)
    streamer = BOSAlignedMultiShardStreamer(shard_paths=train_paths, packing_mode="bos_aligned_100pct", max_streams=16)

    step, tokens_seen, assigned_1 = 0, 0, False
    refreshed_2 = float(args.emeans_refresh_tau) <= 0.0
    if spec.resume_ckpt and spec.resume_ckpt.exists():
        resumed = load_wave109_resume_bundle(spec.resume_ckpt, ema_off=ema_off, streamer=streamer)
        params, opt_state, aux_state = resumed["params"], resumed["opt_state"], resumed["aux_state"]
        r_meta = resumed["meta"]
        step = int(r_meta.get("step", int(np.asarray(opt_state["step"]))))
        tokens_seen = int(r_meta.get("tokens_seen", 0))
        assigned_1 = bool(r_meta.get("assigned_emeans", r_meta.get("assigned_1", False)))
        refreshed_2 = bool(r_meta.get("refreshed_2", float(args.emeans_refresh_tau) <= 0.0))
        print(
            f"[W110 RESUME] Loaded {spec.resume_ckpt} at step={step} tok={tokens_seen} "
            f"assigned_1={assigned_1} refreshed_2={refreshed_2}",
            flush=True,
        )
    else:
        ema_off.update(params, tokens_seen=0)

    intent = ExperimentIntentSpec(
        run_key=spec.run_key,
        wave_id="W110",
        plan_id="EXPERIMENT_PLAN_130",
        task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 110 8Lx768 skip={args.skip_mode} mtp={args.mtp_weight} refresh={args.emeans_refresh_tau}",
        architecture_summary=f"Wave110PallasBorn[8L,dc=768,skip={args.skip_mode},mtp={args.mtp_weight}]",
        hardware_budget=f"{dk} ({peak_tf:.0f} TF)",
        batch_size=32,
        seq_len=2048,
        total_steps=max(1, spec.target_tokens // 65_536),
        target_tokens_M=round(float(spec.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"]) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=int(spec.d_c),
        num_layers=int(spec.num_layers),
        schedule="w110_wsd_ramp",
    )
    logger = StandardizedExperimentLogger(intent)
    print(format_intent_header_block(intent), end="", flush=True)
    logger.log_eval(0, {**step0_metrics, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek_verified": True})

    compiled_cache: dict[tuple[Any, ...], Any] = {}
    prefetcher: AsyncDeviceBatchPrefetcher | None = None
    active_shape: tuple[int, int, int] | None = None
    ema_every = WAVE109_EMA_UPDATE_EVERY_TOKENS
    eval_every = int(spec.eval_every_tokens)
    save_every = int(spec.save_every_tokens)
    next_ema_tok = ((tokens_seen // ema_every) + 1) * ema_every
    next_eval_tok = ((tokens_seen // eval_every) + 1) * eval_every if eval_every > 0 else 0
    next_save_tok = ((tokens_seen // save_every) + 1) * save_every if save_every > 0 else 0
    milestones = _parse_token_milestones(str(args.save_milestones))
    milestone_idx = sum(1 for m in milestones if m <= tokens_seen)
    milestone_records: list[dict[str, Any]] = []
    resume_path = spec.resume_ckpt if spec.resume_ckpt is not None else (spec.ckpt_dir / f"{spec.run_key}.resume.pt")
    eval_history: list[dict[str, Any]] = []
    step_tps_window: list[float] = []
    peak_hbm_gb, steps_ran = 0.0, 0
    t_run_start = time.perf_counter()
    t_win_start, win_tokens, win_excl_s = t_run_start, 0, 0.0

    try:
        while tokens_seen < spec.target_tokens and (spec.smoke_steps <= 0 or steps_ran < spec.smoke_steps):
            prog = float(tokens_seen) / float(max(1, spec.target_tokens))
            mb, seq_t, ga, lr_scales_5d = resolve_wave109_step_bucket(tokens_seen, spec.target_tokens, sched_cfg)
            win_cur, pat_cur = resolve_wave109_window_stage(prog, sched_cfg, 256, "3:1")
            need_refresh_cap = (not refreshed_2) and (prog >= max(0.05, float(args.emeans_refresh_tau) - 0.05))
            cap_k = 2 if ((not assigned_1) or need_refresh_cap) else 0
            want_cap = (cap_k > 0) and (step % WAVE109_KCAP_STRIDE == 0)
            bkt_key = (mb, seq_t, ga, cap_k, win_cur, pat_cur)
            shp_key = (mb, seq_t, ga)
            if active_shape != shp_key or prefetcher is None:
                if prefetcher is not None:
                    prefetcher.close()
                rem_steps = max(4, (spec.target_tokens - tokens_seen) // max(1, mb * seq_t * ga) + 8)
                prefetcher = AsyncDeviceBatchPrefetcher(
                    lambda st, m, t, g: _sample_micro_batch_np(streamer, st, m, t, g),
                    step,
                    shp_key,
                    rem_steps,
                    queue_depth=WAVE108_PREFETCH_QUEUE_DEPTH,
                )
                active_shape = shp_key

            x_dev, y_dev, y_np = prefetcher.next_batch()
            step_toks = mb * seq_t * ga
            lr_eff = compute_wave109_lr_mult(tokens_seen, spec.target_tokens, sched_cfg)
            beta_m = compute_token_beta_mult(tokens_seen, opt_cfg)  # type: ignore[arg-type]

            did_compile = bkt_key not in compiled_cache
            if did_compile:
                t_c0 = time.perf_counter()
                evict_stale_compiled_buckets(compiled_cache, bkt_key)
                cur_c = Wave110JaxModelConfig(
                    base=_build_w110_base_cfg(spec, (False, mb, seq_t, win_cur, pat_cur), mlp_exp),
                    skip_mode=str(args.skip_mode),
                    mtp_weight=float(args.mtp_weight),
                    emeans_refresh_tau=float(args.emeans_refresh_tau),
                )
                compiled_cache[bkt_key] = make_wave110_jax_train_step(cur_c, opt_meta, k_capture=cap_k)

            step += 1
            steps_ran += 1
            params, opt_state, loss_arr, xc_cap = compiled_cache[bkt_key](
                params,
                opt_state,
                aux_state,
                x_dev,
                y_dev,
                jnp.array(lr_eff, dtype=jnp.float32),
                jnp.asarray(lr_scales_5d, dtype=jnp.float32),
                jnp.array(beta_m, dtype=jnp.float32),
            )
            tokens_seen += step_toks
            if did_compile:
                jax.block_until_ready(loss_arr)
                win_excl_s += time.perf_counter() - t_c0
                stats = jax.devices()[0].memory_stats() or {}
                peak_hbm_gb = max(peak_hbm_gb, float(stats.get("peak_bytes_in_use", 0)) / 1.0e9)
                print(f"[W110 Compile] bkt={bkt_key} ({time.perf_counter()-t_c0:.1f}s) | hbm={peak_hbm_gb:.2f}GB | loss={float(loss_arr):.4f}", flush=True)
            else:
                win_tokens += step_toks

            if want_cap and aux_state is not None:
                tracker.update_from_batch(np.asarray(jax.device_get(xc_cap), dtype=np.float32), y_np[:cap_k], step)
            if (not assigned_1) and aux_state is not None and tokens_seen >= spec.emeans_assign_tokens:
                ema_off.wait_pending()
                params, opt_state, aux_state, a_m = apply_a2s2_emeans_assignment_step(params, opt_state, aux_state, tracker, ema_off)
                assigned_1 = True
                compiled_cache.clear()
                print(f"[W110 e-means ASSIGN-1 @ step {step} tok={tokens_seen}] {json.dumps(a_m)}", flush=True)
            elif assigned_1 and (not refreshed_2) and aux_state is not None and prog >= float(args.emeans_refresh_tau):
                ema_off.wait_pending()
                params, opt_state, aux_state, a_m2 = apply_a2s2_emeans_assignment_step(params, opt_state, aux_state, tracker, ema_off)
                refreshed_2 = True
                compiled_cache.clear()
                print(f"[W110 e-means REFRESH @ step {step} tok={tokens_seen} tau={prog:.3f}] {json.dumps(a_m2)}", flush=True)

            if tokens_seen >= next_ema_tok or tokens_seen >= spec.target_tokens:
                ema_off.update(params, tokens_seen=tokens_seen)
                while next_ema_tok <= tokens_seen:
                    next_ema_tok += ema_every

            if step % spec.log_every == 0 or tokens_seen >= spec.target_tokens or (spec.smoke_steps > 0 and steps_ran == spec.smoke_steps):
                sc = pack_step_scalars_jax(loss_arr, params, w109_eval)
                loss_f, beta_eff, g_r, g_f, gam_m = float(sc[0]), float(sc[1]), float(sc[2]), float(sc[3]), float(sc[4])
                now_t = time.perf_counter()
                tps_win = float(win_tokens) / max(1.0e-3, (now_t - t_win_start) - win_excl_s)
                step_tps_window.append(tps_win)
                if len(step_tps_window) > 16:
                    step_tps_window.pop(0)
                t_win_start, win_tokens, win_excl_s = now_t, 0, 0.0
                print(
                    f"step={step:5d} tok={tokens_seen:10d} B={step_toks//1024:3d}K tau={prog:.3f} lr_m={lr_eff:.4f} "
                    f"loss={loss_f:.4f} beta={beta_eff:.2f} g_r={g_r:.3f} g_f={g_f:.3f} gam={gam_m:.4f} tps={tps_win:.0f} skip={int(opt_state['skipped_steps'])}",
                    flush=True,
                )
                logger.log_step(step, loss_f, tps_win, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

            if eval_every > 0 and tokens_seen >= next_eval_tok and tokens_seen < spec.target_tokens:
                t_e0 = time.perf_counter()
                cur_eval_c = Wave110JaxModelConfig(
                    base=_build_w110_base_cfg(spec, (False, 2, 2048, win_cur, pat_cur), mlp_exp),
                    skip_mode=str(args.skip_mode),
                    mtp_weight=0.0,
                )
                ev = _eval_rep64k_w110_jax(params, aux_state, cur_eval_c, eval_pack)
                win_excl_s += time.perf_counter() - t_e0
                eval_history.append({"step": step, "tokens_seen": tokens_seen, **ev})
                logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
                print(f"[W110 Eval @ step {step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} PPL={ev['val_ppl']:.2f}", flush=True)
                while next_eval_tok <= tokens_seen:
                    next_eval_tok += eval_every

            if save_every > 0 and tokens_seen >= next_save_tok and tokens_seen < spec.target_tokens and spec.smoke_steps <= 0:
                t_sv0 = time.perf_counter()
                ema_off.wait_pending()
                if ema_off.last_tokens_seen < tokens_seen:
                    ema_off.update(params, tokens_seen=tokens_seen)
                save_wave109_resume_bundle(
                    resume_path,
                    params,
                    opt_state,
                    aux_state,
                    ema_off,
                    streamer,
                    {
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "assigned_emeans": assigned_1,
                        "refreshed_2": refreshed_2,
                        "run_key": spec.run_key,
                    },
                )
                m_tag = _format_milestone_tag(next_save_tok)
                cur_sv_c = Wave110JaxModelConfig(
                    base=_build_w110_base_cfg(spec, (False, 2, 2048, win_cur, pat_cur), mlp_exp),
                    skip_mode=str(args.skip_mode),
                    mtp_weight=0.0,
                )
                ema_p_sv = ema_off.export_params()
                sv_pt = save_wave110_checkpoint_as_torch_pt(
                    ema_p_sv, cur_sv_c, spec.ckpt_dir / f"{spec.run_key}_tok{m_tag}.pt", aux_state
                )
                win_excl_s += time.perf_counter() - t_sv0
                print(f"[W110 Save @ step {step} tok={tokens_seen}] resume={resume_path.name} milestone={sv_pt.name}", flush=True)
                while next_save_tok <= tokens_seen:
                    next_save_tok += save_every

            while milestone_idx < len(milestones) and tokens_seen >= milestones[milestone_idx]:
                t_m0 = time.perf_counter()
                m_tok = milestones[milestone_idx]
                ema_off.wait_pending()
                if ema_off.last_tokens_seen < tokens_seen:
                    ema_off.update(params, tokens_seen=tokens_seen)
                cur_ms_c = Wave110JaxModelConfig(
                    base=_build_w110_base_cfg(spec, (False, 2, 2048, win_cur, pat_cur), mlp_exp),
                    skip_mode=str(args.skip_mode),
                    mtp_weight=0.0,
                )
                m_info = _save_w110_jax_milestone(
                    (params, aux_state, ema_off), cur_ms_c, eval_pack, spec.ckpt_dir, spec.run_key, m_tok
                )
                win_excl_s += time.perf_counter() - t_m0
                milestone_records.append({**m_info, "step": step, "tokens_seen": tokens_seen})
                eval_history.append(
                    {
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "milestone_tokens": m_tok,
                        "val_ce": float(m_info["ema_rep64k_ce"]),
                        "eval_scope": "rep64k_ema_milestone",
                    }
                )
                logger.log_eval(
                    step,
                    {
                        "val_ce": float(m_info["ema_rep64k_ce"]),
                        "val_ppl": float(m_info["ema_rep64k_ppl"]),
                        "tokens_M": tokens_seen / 1.0e6,
                        "eval_scope": "rep64k_ema_milestone",
                    },
                )
                milestone_idx += 1
    finally:
        if prefetcher is not None:
            prefetcher.close()

    fin_win, fin_pat = resolve_wave109_window_stage(1.0, sched_cfg, 256, "3:1")
    fin_eval_c = Wave110JaxModelConfig(
        base=_build_w110_base_cfg(spec, (False, 2, 2048, fin_win, fin_pat), mlp_exp),
        skip_mode=str(args.skip_mode),
        mtp_weight=0.0,
    )
    ema_off.wait_pending()
    ema_params = ema_off.export_params()
    ema_off.close()
    raw_final = _eval_rep64k_w110_jax(params, aux_state, fin_eval_c, eval_pack)
    ema_final = _eval_rep64k_w110_jax(ema_params, aux_state, fin_eval_c, eval_pack)
    iso_raw = compute_manifold_orthogonality_errors(params)
    iso_ema = compute_manifold_orthogonality_errors(ema_params)
    steady_tps = float(np.median(step_tps_window[-8:])) if step_tps_window else 0.0
    fl_fin = compute_wave109_analytical_flops_per_token(fin_eval_c.base, 2048, 65_536)
    f_tok = float(fl_fin.get("model_flops_per_tok", fl_fin.get("active_total_flops_per_tok", 0.0)))
    mfu_pct = 100.0 * (steady_tps * f_tok / 1.0e12) / peak_tf

    spec.ckpt_dir.mkdir(parents=True, exist_ok=True)
    ema_ckpt = save_wave110_checkpoint_as_torch_pt(ema_params, fin_eval_c, spec.ckpt_dir / f"{spec.run_key}_ema_final.pt", aux_state)
    logger.log_eval(step, {**ema_final, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k", "tok_per_s": steady_tps})
    res = {
        "run_key": spec.run_key,
        "wave": "W110",
        "device_kind": dk,
        "skip_mode": str(args.skip_mode),
        "mlp_expansion": mlp_exp,
        "mtp_weight": float(args.mtp_weight),
        "emeans_refresh_tau": float(args.emeans_refresh_tau),
        "tokens_seen": int(tokens_seen),
        "steps": int(step),
        "skipped_nan_steps": int(opt_state["skipped_steps"]),
        "wall_s": round(time.perf_counter() - t_run_start, 2),
        "steady_tok_per_s": round(steady_tps, 2),
        "model_mfu_pct": round(mfu_pct, 3),
        "peak_hbm_gb": round(peak_hbm_gb, 3),
        "iso_raw_final": iso_raw,
        "iso_ema_final": iso_ema,
        "rep64k_step0": step0_metrics,
        "rep64k_final_raw": raw_final,
        "rep64k_ema_final": ema_final,
        "ema_ckpt": str(ema_ckpt),
        "resume_ckpt": str(resume_path),
        "milestones": milestone_records,
        "eval_history": eval_history,
        "completed": True,
        "run_state": "COMPLETED",
    }
    logger.finalize(extra_summary=res)
    spec.json_out.parent.mkdir(parents=True, exist_ok=True)
    spec.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[W110 DONE] {spec.run_key} raw={raw_final['val_ce']:.4f} ema={ema_final['val_ce']:.4f} tps={steady_tps:.1f} mfu={mfu_pct:.2f}%", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave 110 Unified v6e-1 Runner")
    ap.add_argument("--run-key", type=str, required=True)
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--d-c", type=int, default=768)
    ap.add_argument("--n-heads", type=int, default=12)
    ap.add_argument("--mlp-expansion", type=float, default=WAVE110_DEFAULT_MLP_EXPANSION)
    ap.add_argument("--rope-base", type=float, default=4096.0)
    ap.add_argument("--window-stages", type=str, default=WAVE110_DEFAULT_WINDOW_STAGES)
    ap.add_argument("--skip-mode", type=str, default="additive", choices=("additive", "su2_cayley"))
    ap.add_argument("--mtp-weight", type=float, default=0.0)
    ap.add_argument("--emeans-refresh-tau", type=float, default=0.0)
    ap.add_argument("--base-micro-batch", type=int, default=4)
    ap.add_argument("--target-tokens", type=int, default=250_000_000)
    ap.add_argument("--num-shards", type=int, default=12)
    ap.add_argument("--eval-every-tokens", type=int, default=50_000_000)
    ap.add_argument("--save-every-tokens", type=int, default=WAVE110_DEFAULT_SAVE_EVERY_TOKENS)
    ap.add_argument("--save-milestones", type=str, default="")
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--bench-mb-only", action="store_true")
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/content/w110_ckpts"))
    ap.add_argument("--json-out", "--out-json", dest="json_out", type=Path, required=True)
    args = ap.parse_args()
    if args.bench_mb_only:
        run_v6e1_mb_roofline_bench(args)
    else:
        run_wave110_training(args)


if __name__ == "__main__":
    main()
