#!/usr/bin/env python3
"""Wave 114 Unified Speed-to-`3.280` TPU Profiler & Ablation Runner (`EXPERIMENT_PLAN_133.md`).

When to Use This Script:
- Run `--bench-mb-only` on `TPU v6e-1` or `v5e-1` to sweep `mb in {2, 4, 8}` (`B=65,536`, `T=2048`),
  identify the fastest HBM-safe micro-batch, and measure exact `fwd` / `bwd` / `muon_opt` stage shares.
- Run the 4-arm Wave 114 (`EXPERIMENT_PLAN_133.md`) `250M`-token speed-to-`3.280` ablation sweep:
  - `B0` (`w114_b0_6l1024_ctrl_250m`): `6Lx1024`, `gate_mode=legacy`, `ent=su2_cayley (1x32x32)`, `mb=best`
  - `B1` (`w114_b1_6l1024_gate_damped_250m`): `6Lx1024`, `gate_mode=damped` (`attn_gate`/`ve_gate` `1/sqrt(16)` + `real_muon`, `theta_x0` -> `head`)
  - `B2` (`w114_b2_6l1024_ent_none_250m`): `6Lx1024`, `ent=none` (reclaim dead `1x32x32` entangler cost)
  - `B3` (`w114_b3_8l1024_mlp3_250m`): `8Lx1024 (mlp=3.0)`, `ent=su2_cayley (4x16x16, --bipartite-mat-dim 16)`
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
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
)
from qdlblocks_jax.wave109_pallas_model import (  # noqa: E402
    compute_wave109_analytical_flops_per_token,
    count_wave109_parameter_breakdown,
)
from qdlblocks_jax.wave109_schedules import (  # noqa: E402
    WAVE109_KCAP_STRIDE,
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
from qdlblocks_jax.wave110_unet_mtp_and_emeans import Wave110JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave112_entangler_and_wy import (  # noqa: E402
    WAVE112_VALID_ENTANGLER_MODES,
    WAVE112_VALID_WY_MODES,
    Wave112JaxModelConfig,
)
from qdlblocks_jax.wave114_speed_model import (  # noqa: E402
    WAVE114_VALID_GATE_MODES,
    Wave114JaxModelConfig,
    build_wave114_jax_train_state,
    init_wave114_aux_state,
    init_wave114_jax_params,
    make_wave114_jax_train_step,
    prepare_wave114_step_weights,
    save_wave114_checkpoint_as_torch_pt,
    wave114_forward_loss_from_hoisted,
)
from qdlblocks_jax.wave116_schedules import (  # noqa: E402
    WAVE116_DEFAULT_DECAY_SHAPE,
    WAVE116_DEFAULT_LR_SCALE_MODE,
    WAVE116_VALID_DECAY_SHAPES,
    WAVE116_VALID_LR_SCALE_MODES,
    Wave116ScheduleConfig,
    compute_wave116_lr_mult,
    parse_wave116_batch_stages,
    resolve_wave116_step_bucket,
)
from scripts.run_wave103_jax_pallas_scaling import REP64K_CANONICAL_SEQ_LEN  # noqa: E402
from scripts.run_wave106_jax_scaling import _sample_micro_batch_np  # noqa: E402
from scripts.run_wave109_scaling import (  # noqa: E402
    WAVE109_DEFAULT_SEED,
    WAVE109_TPU_V5E1_BF16_TFLOPS,
    WAVE109_TPU_V6E1_BF16_TFLOPS,
)
from scripts.run_wave110_v6e1_ablations import (  # noqa: E402
    WAVE110_BENCH_BATCH_TOKENS,
    WAVE110_BENCH_SEQ_LEN,
    WAVE110_BENCH_TIMED_STEPS,
    WAVE110_BENCH_WARMUP_STEPS,
    WAVE110_DEFAULT_MLP_EXPANSION,
    WAVE110_DEFAULT_SAVE_EVERY_TOKENS,
    WAVE110_DEFAULT_WINDOW_STAGES,
    _build_w110_base_cfg,
    _build_w110_spec,
    _format_milestone_tag,
    _parse_token_milestones,
)
from scripts.run_wave112_ablations import (  # noqa: E402
    WAVE112_DEFAULT_ADAM_LR,
    WAVE112_DEFAULT_EMEANS_REFRESH_TAU,
    WAVE112_DEFAULT_ENTANGLER_MODE,
    WAVE112_DEFAULT_MTP_DECAY_MODE,
    WAVE112_DEFAULT_MTP_WEIGHT,
    WAVE112_DEFAULT_MUON_LR,
    WAVE112_DEFAULT_MUON_WD,
    WAVE112_DEFAULT_SKIP_MODE,
    WAVE112_DEFAULT_WSD_COOLDOWN_FRAC,
    WAVE112_DEFAULT_WY_MODE,
    WAVE112_VALID_MTP_DECAY_MODES,
    compute_wave112_mtp_weight,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_133.md Section 3
# ==============================================================================
WAVE114_BENCH_MICRO_BATCHES: tuple[int, ...] = (2, 4, 8)
WAVE114_V5E1_MAX_HBM_GB: float = 14.8
WAVE114_V6E1_MAX_HBM_GB: float = 29.0
WAVE114_DEFAULT_GATE_MODE: str = "damped"
WAVE114_DEFAULT_BIPARTITE_MAT_DIM: int = 0


def _build_w114_cfg(
    args: argparse.Namespace,
    runtime_tuple: tuple[bool, int, int, int, str],
    mtp_weight: float,
) -> Wave114JaxModelConfig:
    """Build nested `Wave114JaxModelConfig` honoring `--bipartite-mat-dim` and `--gate-mode`."""
    spec = _build_w110_spec(args)
    w109_c = _build_w110_base_cfg(spec, runtime_tuple, float(args.mlp_expansion))
    if int(args.bipartite_mat_dim) > 0:
        w109_c = replace(w109_c, bipartite_mat_dim=int(args.bipartite_mat_dim))
    w110_c = Wave110JaxModelConfig(
        base=w109_c,
        skip_mode=str(args.skip_mode),
        mtp_weight=float(mtp_weight),
        emeans_refresh_tau=float(args.emeans_refresh_tau),
    )
    w112_c = Wave112JaxModelConfig(base=w110_c, entangler_mode=str(args.entangler_mode), wy_mode=str(args.wy_mode))
    return Wave114JaxModelConfig(base=w112_c, gate_mode=str(args.gate_mode))


_W114_EVAL_FN_CACHE: dict[tuple[Any, ...], Any] = {}


def _get_cached_w114_eval_fn(cfg: Wave114JaxModelConfig) -> Any:
    """Return a JIT-compiled Wave 114 eval step taking `(hw, aux_state, xm, ym)` as runtime args."""
    w109_c = cfg.base.base.base
    key = (
        int(w109_c.num_layers),
        int(w109_c.d_c),
        int(w109_c.n_heads),
        int(w109_c.attn_cfg.window_size),
        str(w109_c.window_pattern),
        str(cfg.gate_mode),
        str(cfg.base.entangler_mode),
        str(cfg.base.wy_mode),
        str(cfg.base.base.skip_mode),
    )
    fn = _W114_EVAL_FN_CACHE.get(key)
    if fn is None:
        if len(_W114_EVAL_FN_CACHE) >= 2:
            _W114_EVAL_FN_CACHE.clear()
        fn = jax.jit(
            lambda hw_arg, aux_arg, xm, ym: wave114_forward_loss_from_hoisted(
                hw_arg, xm, ym, cfg, aux_state=aux_arg, eval_mode=True, return_aux=False
            )
        )
        _W114_EVAL_FN_CACHE[key] = fn
    return fn


def _eval_rep64k_w114_jax(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave114JaxModelConfig,
    eval_pack: tuple[torch.Tensor, torch.Tensor],
) -> dict[str, float]:
    """Evaluate stratified `Rep64K` Val CE & PPL using hoisted Wave 114 eval weights."""
    hw = prepare_wave114_step_weights(params, aux_state, cfg, eval_mode=True)
    x_all, y_all = eval_pack
    n_seq, bsz, losses = int(x_all.shape[0]), 2, []
    eval_fn = _get_cached_w114_eval_fn(cfg)
    for i in range(0, n_seq, bsz):
        xm = jnp.asarray(x_all[i : i + bsz].numpy(), dtype=jnp.int32)
        ym = jnp.asarray(y_all[i : i + bsz].numpy(), dtype=jnp.int32)
        losses.append(float(eval_fn(hw, aux_state, xm, ym)))
    del hw
    ce = float(np.mean(losses))
    return {"val_ce": ce, "val_ppl": float(pow(math.e, min(ce, 20.0)))}


def _profile_stage_breakdown_jax(
    w114_c: Wave114JaxModelConfig,
    params: dict[str, Any],
    aux_s: dict[str, Any],
    x_dev: Any,
    y_dev: Any,
    full_step_ms: float,
) -> dict[str, float]:
    """Measure compiled `fwd_only_ms`, `fwd_bwd_ms`, and implied `bwd_ms` / `opt_ms` shares (`6` args <= 8)."""

    @jax.jit
    def _fwd_only(p: dict[str, Any], xm: Any, ym: Any) -> Any:
        hw = prepare_wave114_step_weights(p, aux_s, w114_c, eval_mode=False)

        def _body(acc: Any, xy: tuple[Any, Any]) -> tuple[Any, None]:
            return acc + wave114_forward_loss_from_hoisted(hw, xy[0], xy[1], w114_c, aux_state=aux_s, eval_mode=False), None

        tot, _ = jax.lax.scan(_body, jnp.array(0.0, dtype=jnp.float32), (xm, ym))
        return tot / jnp.asarray(xm.shape[0], dtype=jnp.float32)

    @jax.jit
    def _fwd_bwd(p: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        return jax.value_and_grad(_fwd_only)(p, xm, ym)

    jax.block_until_ready(_fwd_only(params, x_dev, y_dev))
    t0 = time.perf_counter()
    for _ in range(WAVE110_BENCH_TIMED_STEPS):
        out_f = _fwd_only(params, x_dev, y_dev)
    jax.block_until_ready(out_f)
    fwd_ms = 1000.0 * (time.perf_counter() - t0) / float(WAVE110_BENCH_TIMED_STEPS)

    lv, gr = _fwd_bwd(params, x_dev, y_dev)
    jax.block_until_ready(lv)
    t1 = time.perf_counter()
    for _ in range(WAVE110_BENCH_TIMED_STEPS):
        lv, gr = _fwd_bwd(params, x_dev, y_dev)
    jax.block_until_ready(lv)
    fb_ms = 1000.0 * (time.perf_counter() - t1) / float(WAVE110_BENCH_TIMED_STEPS)
    bwd_ms = max(0.0, fb_ms - fwd_ms)
    opt_ms = max(0.0, full_step_ms - fb_ms)
    denom = max(1.0e-6, full_step_ms)
    return {
        "full_step_ms": round(full_step_ms, 2),
        "fwd_ms": round(fwd_ms, 2),
        "bwd_ms": round(bwd_ms, 2),
        "opt_ms": round(opt_ms, 2),
        "fwd_pct": round(100.0 * fwd_ms / denom, 1),
        "bwd_pct": round(100.0 * bwd_ms / denom, 1),
        "opt_pct": round(100.0 * opt_ms / denom, 1),
    }


def run_wave114_mb_bench(args: argparse.Namespace) -> dict[str, Any]:
    """Benchmark `mb in {2, 4, 8}` + op-stage breakdown on live TPU for any Wave 114 arch."""
    dk = str(jax.devices()[0].device_kind).lower() if HAS_JAX else "cpu"
    is_v6 = ("v6" in dk) or ("trillium" in dk)
    peak_tf = WAVE109_TPU_V6E1_BF16_TFLOPS if is_v6 else WAVE109_TPU_V5E1_BF16_TFLOPS
    max_hbm = WAVE114_V6E1_MAX_HBM_GB if is_v6 else WAVE114_V5E1_MAX_HBM_GB
    opt_cfg = Wave109JaxOptimConfig(muon_lr=float(args.muon_lr), adam_lr=float(args.adam_lr), muon_wd=float(args.muon_wd))

    rows: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None
    best_stage: dict[str, float] | None = None
    for mb in WAVE114_BENCH_MICRO_BATCHES:
        ga = max(1, WAVE110_BENCH_BATCH_TOKENS // (mb * WAVE110_BENCH_SEQ_LEN))
        w114_c = _build_w114_cfg(args, (False, mb, WAVE110_BENCH_SEQ_LEN, 256, "3:1"), float(args.mtp_weight))
        try:
            params = init_wave114_jax_params(w114_c, seed=WAVE109_DEFAULT_SEED)
            aux_s = init_wave114_aux_state(w114_c)
            opt_s, opt_m = build_wave114_jax_train_state(params, w114_c, opt_cfg)
            step_fn = make_wave114_jax_train_step(w114_c, opt_m, k_capture=0)
            rng = np.random.default_rng(114 + mb)
            x_dev = jnp.asarray(rng.integers(0, 50_256, size=(ga, mb, WAVE110_BENCH_SEQ_LEN), dtype=np.int32))
            y_dev = jnp.asarray(rng.integers(0, 50_256, size=(ga, mb, WAVE110_BENCH_SEQ_LEN), dtype=np.int32))
            lrm = jnp.array(1.0, dtype=jnp.float32)
            lrs = jnp.ones((5,), dtype=jnp.float32)
            ss = jnp.asarray([1.0, float(args.mtp_weight)], dtype=jnp.float32)
            t_c0 = time.perf_counter()
            params, opt_s, loss_arr, _ = step_fn(params, opt_s, aux_s, x_dev, y_dev, lrm, lrs, ss)
            jax.block_until_ready(loss_arr)
            compile_s = time.perf_counter() - t_c0
            for _ in range(WAVE110_BENCH_WARMUP_STEPS):
                params, opt_s, loss_arr, _ = step_fn(params, opt_s, aux_s, x_dev, y_dev, lrm, lrs, ss)
            jax.block_until_ready(loss_arr)
            t0 = time.perf_counter()
            for _ in range(WAVE110_BENCH_TIMED_STEPS):
                params, opt_s, loss_arr, _ = step_fn(params, opt_s, aux_s, x_dev, y_dev, lrm, lrs, ss)
            jax.block_until_ready(loss_arr)
            dt_s = (time.perf_counter() - t0) / float(WAVE110_BENCH_TIMED_STEPS)
            tps = float(ga * mb * WAVE110_BENCH_SEQ_LEN) / max(1e-6, dt_s)
            fl_d = compute_wave109_analytical_flops_per_token(w114_c.base.base.base, WAVE110_BENCH_SEQ_LEN, WAVE110_BENCH_BATCH_TOKENS)
            f_tok = float(fl_d.get("model_flops_per_tok", fl_d.get("active_total_flops_per_tok", 0.0)))
            mfu_pct = 100.0 * (tps * f_tok / 1.0e12) / peak_tf
            stats = jax.devices()[0].memory_stats() or {}
            hbm_gb = float(stats.get("peak_bytes_in_use", 0)) / 1.0e9
            row = {
                "mb": mb,
                "ga": ga,
                "step_ms": round(1000.0 * dt_s, 2),
                "tok_per_s": round(tps, 2),
                "mfu_pct": round(mfu_pct, 3),
                "peak_hbm_gb": round(hbm_gb, 3),
                "compile_s": round(compile_s, 2),
                "hbm_ok": bool(hbm_gb <= max_hbm),
            }
            rows.append(row)
            print(
                f"[W114 Bench] mb={mb} ga={ga} step={row['step_ms']:.1f}ms tps={tps:.1f} mfu={mfu_pct:.2f}% "
                f"hbm={hbm_gb:.2f}/{max_hbm:.1f}GB ok={row['hbm_ok']} compile={compile_s:.1f}s",
                flush=True,
            )
            if row["hbm_ok"] and (best_row is None or row["tok_per_s"] > best_row["tok_per_s"]):
                best_row = row
                best_stage = _profile_stage_breakdown_jax(w114_c, params, aux_s, x_dev, y_dev, 1000.0 * dt_s)
        except Exception as exc:
            rows.append({"mb": mb, "ga": ga, "hbm_ok": False, "error": str(exc)[:240]})
            print(f"[W114 Bench] mb={mb} ga={ga} FAILED: {str(exc)[:180]}", flush=True)

    out = {
        "run_key": str(args.run_key),
        "device_kind": dk,
        "peak_tflops": peak_tf,
        "max_hbm_gb": max_hbm,
        "num_layers": int(args.num_layers),
        "d_c": int(args.d_c),
        "mlp_expansion": float(args.mlp_expansion),
        "entangler_mode": str(args.entangler_mode),
        "bipartite_mat_dim": int(args.bipartite_mat_dim),
        "wy_mode": str(args.wy_mode),
        "gate_mode": str(args.gate_mode),
        "rows": rows,
        "best_mb": best_row["mb"] if best_row else 2,
        "best_stage_breakdown": best_stage,
    }
    if best_stage:
        print(f"[W114 Stage Breakdown @ mb={out['best_mb']}] {json.dumps(best_stage)}", flush=True)
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def _save_w114_milestone(
    state_bundle: tuple[dict[str, Any], dict[str, Any] | None, Wave109AsyncManifoldCPUEmaOffloader],
    eval_cfg: Wave114JaxModelConfig,
    eval_pack: tuple[torch.Tensor, torch.Tensor],
    ckpt_dir: Path,
    run_key: str,
    milestone_tok: int,
) -> dict[str, Any]:
    """Save raw + EMA Wave 114 milestone `.pt` checkpoints and evaluate `Rep64K` on EMA (`6` args <= 8)."""
    params, aux_state, ema_off = state_bundle
    m_tag = _format_milestone_tag(milestone_tok)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_ckpt = save_wave114_checkpoint_as_torch_pt(params, eval_cfg, ckpt_dir / f"{run_key}_tok{m_tag}.pt", aux_state)
    ema_off.wait_pending()
    ema_params = ema_off.export_params()
    ema_ckpt = save_wave114_checkpoint_as_torch_pt(ema_params, eval_cfg, ckpt_dir / f"{run_key}_tok{m_tag}_ema.pt", aux_state)
    ema_ev = _eval_rep64k_w114_jax(ema_params, aux_state, eval_cfg, eval_pack)
    print(f"[W114 Milestone tok={m_tag}] ema_rep64k_ce={ema_ev['val_ce']:.4f} raw={raw_ckpt.name} ema={ema_ckpt.name}", flush=True)
    return {
        "milestone_tokens": int(milestone_tok),
        "milestone_tag": m_tag,
        "raw_ckpt": str(raw_ckpt),
        "ema_ckpt": str(ema_ckpt),
        "ema_rep64k_ce": float(ema_ev["val_ce"]),
        "ema_rep64k_ppl": float(ema_ev["val_ppl"]),
    }


def run_wave114_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one Wave 114 training run with strict zero-peek Step 0, linear MTP decay, & EMA export."""
    spec = _build_w110_spec(args)
    dk = str(jax.devices()[0].device_kind).lower() if HAS_JAX else "cpu"
    peak_tf = WAVE109_TPU_V6E1_BF16_TFLOPS if ("v6" in dk or "trillium" in dk) else WAVE109_TPU_V5E1_BF16_TFLOPS
    sched_cfg = Wave109ScheduleConfig(
        schedule_mode="wsd_ramp",
        batch_schedule_mode="wsd_ramp",
        wsd_cooldown_frac=float(args.wsd_cooldown_frac),
        min_lr_ratio=WAVE108_WSD_MIN_LR_RATIO,
        base_batch_tokens=65_536,
        base_micro_batch=spec.base_micro_batch,
        lr_scale_mode="coupled",
        window_stages=parse_window_stages(spec.window_stages),
    )
    w116_sched_cfg = Wave116ScheduleConfig(
        base=sched_cfg,
        decay_shape=str(getattr(args, "decay_shape", WAVE116_DEFAULT_DECAY_SHAPE)),
        lr_scale_mode=str(getattr(args, "lr_scale_mode", WAVE116_DEFAULT_LR_SCALE_MODE)),
        batch_stages=parse_wave116_batch_stages(str(getattr(args, "batch_stages", ""))),
    )
    init_win, init_pat = resolve_wave109_window_stage(0.0, sched_cfg, 256, "3:1")
    w114_eval = _build_w114_cfg(args, (False, 2, 2048, init_win, init_pat), float(args.mtp_weight))
    w109_eval = w114_eval.base.base.base
    opt_cfg = Wave109JaxOptimConfig(muon_lr=float(args.muon_lr), adam_lr=float(args.adam_lr), muon_wd=float(args.muon_wd))
    params = init_wave114_jax_params(w114_eval, seed=WAVE109_DEFAULT_SEED)
    aux_state = init_wave114_aux_state(w114_eval)
    p_info = count_wave109_parameter_breakdown(params, aux_state)
    opt_state, opt_meta = build_wave114_jax_train_state(params, w114_eval, opt_cfg)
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
    step0_metrics = run_step0_zero_peek_eval(lambda: _eval_rep64k_w114_jax(params, aux_state, w114_eval, eval_pack))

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
        print(f"[W114 RESUME] Loaded {spec.resume_ckpt} at step={step} tok={tokens_seen}", flush=True)
    else:
        ema_off.update(params, tokens_seen=0)

    intent = ExperimentIntentSpec(
        run_key=spec.run_key,
        wave_id=str(args.wave_id),
        plan_id=str(args.plan_id),
        task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 114 {spec.num_layers}Lx{spec.d_c} gate={args.gate_mode} ent={args.entangler_mode}(m={args.bipartite_mat_dim}) wy={args.wy_mode} mb={spec.base_micro_batch}",
        architecture_summary=f"Wave114PallasBorn[{spec.num_layers}L,dc={spec.d_c},mlp={args.mlp_expansion},gate={args.gate_mode},ent={args.entangler_mode},wy={args.wy_mode}]",
        hardware_budget=f"{dk} ({peak_tf:.0f} TF)",
        batch_size=32,
        seq_len=2048,
        total_steps=max(1, spec.target_tokens // 65_536),
        target_tokens_M=round(float(spec.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"]) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=int(spec.d_c),
        num_layers=int(spec.num_layers),
        schedule="w114_wsd_ramp",
    )
    logger = StandardizedExperimentLogger(intent)
    print(format_intent_header_block(intent), end="", flush=True)
    logger.log_eval(0, {**step0_metrics, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek_verified": True})

    compiled_cache: dict[tuple[Any, ...], Any] = {}
    prefetcher: AsyncDeviceBatchPrefetcher | None = None
    active_shape: tuple[int, int, int] | None = None
    ema_every = WAVE109_EMA_UPDATE_EVERY_TOKENS
    eval_every, save_every = int(spec.eval_every_tokens), int(spec.save_every_tokens)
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
            mb, seq_t, ga, lr_scales_5d = resolve_wave116_step_bucket(tokens_seen, spec.target_tokens, w116_sched_cfg)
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
            lr_eff = compute_wave116_lr_mult(tokens_seen, spec.target_tokens, w116_sched_cfg)
            beta_m = compute_token_beta_mult(tokens_seen, opt_cfg)  # type: ignore[arg-type]
            mtp_eff = compute_wave112_mtp_weight(
                float(args.mtp_weight), tokens_seen, spec.target_tokens, float(args.wsd_cooldown_frac), str(args.mtp_decay_mode)
            )
            did_compile = bkt_key not in compiled_cache
            if did_compile:
                t_c0 = time.perf_counter()
                evict_stale_compiled_buckets(compiled_cache, bkt_key)
                cur_c = _build_w114_cfg(args, (False, mb, seq_t, win_cur, pat_cur), float(args.mtp_weight))
                compiled_cache[bkt_key] = make_wave114_jax_train_step(cur_c, opt_meta, k_capture=cap_k)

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
                jnp.asarray([beta_m, mtp_eff], dtype=jnp.float32),
            )
            tokens_seen += step_toks
            if did_compile:
                jax.block_until_ready(loss_arr)
                win_excl_s += time.perf_counter() - t_c0
                stats = jax.devices()[0].memory_stats() or {}
                peak_hbm_gb = max(peak_hbm_gb, float(stats.get("peak_bytes_in_use", 0)) / 1.0e9)
                print(f"[W114 Compile] bkt={bkt_key} ({time.perf_counter()-t_c0:.1f}s) | hbm={peak_hbm_gb:.2f}GB | loss={float(loss_arr):.4f}", flush=True)
            else:
                win_tokens += step_toks

            if want_cap and aux_state is not None:
                tracker.update_from_batch(np.asarray(jax.device_get(xc_cap), dtype=np.float32), y_np[:cap_k], step)
            if (not assigned_1) and aux_state is not None and tokens_seen >= spec.emeans_assign_tokens:
                ema_off.wait_pending()
                params, opt_state, aux_state, a_m = apply_a2s2_emeans_assignment_step(params, opt_state, aux_state, tracker, ema_off)
                assigned_1 = True
                compiled_cache.clear()
                print(f"[W114 e-means ASSIGN-1 @ step {step} tok={tokens_seen}] {json.dumps(a_m)}", flush=True)
            elif assigned_1 and (not refreshed_2) and aux_state is not None and prog >= float(args.emeans_refresh_tau):
                ema_off.wait_pending()
                params, opt_state, aux_state, a_m2 = apply_a2s2_emeans_assignment_step(params, opt_state, aux_state, tracker, ema_off)
                refreshed_2 = True
                compiled_cache.clear()
                print(f"[W114 e-means REFRESH @ step {step} tok={tokens_seen} tau={prog:.3f}] {json.dumps(a_m2)}", flush=True)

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
                    f"step={step:5d} tok={tokens_seen:10d} B={step_toks//1024:3d}K tau={prog:.3f} lr_m={lr_eff:.4f} mtp_w={mtp_eff:.3f} "
                    f"loss={loss_f:.4f} beta={beta_eff:.2f} g_r={g_r:.3f} g_f={g_f:.3f} gam={gam_m:.4f} tps={tps_win:.0f} skip={int(opt_state['skipped_steps'])}",
                    flush=True,
                )
                logger.log_step(step, loss_f, tps_win, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

            if eval_every > 0 and tokens_seen >= next_eval_tok and tokens_seen < spec.target_tokens:
                t_e0 = time.perf_counter()
                cur_eval_c = _build_w114_cfg(args, (False, 2, 2048, win_cur, pat_cur), 0.0)
                ev = _eval_rep64k_w114_jax(params, aux_state, cur_eval_c, eval_pack)
                win_excl_s += time.perf_counter() - t_e0
                eval_history.append({"step": step, "tokens_seen": tokens_seen, **ev})
                logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
                print(f"[W114 Eval @ step {step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} PPL={ev['val_ppl']:.2f}", flush=True)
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
                    {"step": step, "tokens_seen": tokens_seen, "assigned_emeans": assigned_1, "refreshed_2": refreshed_2, "run_key": spec.run_key},
                )
                m_tag = _format_milestone_tag(next_save_tok)
                cur_sv_c = _build_w114_cfg(args, (False, 2, 2048, win_cur, pat_cur), 0.0)
                sv_pt = save_wave114_checkpoint_as_torch_pt(ema_off.export_params(), cur_sv_c, spec.ckpt_dir / f"{spec.run_key}_tok{m_tag}.pt", aux_state)
                win_excl_s += time.perf_counter() - t_sv0
                print(f"[W114 Save @ step {step} tok={tokens_seen}] resume={resume_path.name} milestone={sv_pt.name}", flush=True)
                while next_save_tok <= tokens_seen:
                    next_save_tok += save_every

            while milestone_idx < len(milestones) and tokens_seen >= milestones[milestone_idx]:
                t_m0 = time.perf_counter()
                m_tok = milestones[milestone_idx]
                ema_off.wait_pending()
                if ema_off.last_tokens_seen < tokens_seen:
                    ema_off.update(params, tokens_seen=tokens_seen)
                cur_ms_c = _build_w114_cfg(args, (False, 2, 2048, win_cur, pat_cur), 0.0)
                m_info = _save_w114_milestone((params, aux_state, ema_off), cur_ms_c, eval_pack, spec.ckpt_dir, spec.run_key, m_tok)
                win_excl_s += time.perf_counter() - t_m0
                milestone_records.append({**m_info, "step": step, "tokens_seen": tokens_seen})
                eval_history.append(
                    {"step": step, "tokens_seen": tokens_seen, "milestone_tokens": m_tok, "val_ce": float(m_info["ema_rep64k_ce"]), "eval_scope": "rep64k_ema_milestone"}
                )
                milestone_idx += 1
    finally:
        if prefetcher is not None:
            prefetcher.close()

    skipped_nan_steps = int(opt_state["skipped_steps"])
    compiled_cache.clear()
    _W114_EVAL_FN_CACHE.clear()
    del opt_state
    gc.collect()
    if HAS_JAX:
        jax.clear_caches()

    fin_win, fin_pat = resolve_wave109_window_stage(1.0, sched_cfg, 256, "3:1")
    fin_eval_c = _build_w114_cfg(args, (False, 2, 2048, fin_win, fin_pat), 0.0)
    ema_off.wait_pending()
    ema_params = ema_off.export_params()
    ema_off.close()
    spec.ckpt_dir.mkdir(parents=True, exist_ok=True)
    ema_ckpt = save_wave114_checkpoint_as_torch_pt(ema_params, fin_eval_c, spec.ckpt_dir / f"{spec.run_key}_ema_final.pt", aux_state)
    raw_final = _eval_rep64k_w114_jax(params, aux_state, fin_eval_c, eval_pack)
    ema_final = _eval_rep64k_w114_jax(ema_params, aux_state, fin_eval_c, eval_pack)
    iso_raw = compute_manifold_orthogonality_errors(params)
    iso_ema = compute_manifold_orthogonality_errors(ema_params)
    steady_tps = float(np.median(step_tps_window[-8:])) if step_tps_window else 0.0
    fl_fin = compute_wave109_analytical_flops_per_token(fin_eval_c.base.base.base, 2048, 65_536)
    f_tok = float(fl_fin.get("model_flops_per_tok", fl_fin.get("active_total_flops_per_tok", 0.0)))
    mfu_pct = 100.0 * (steady_tps * f_tok / 1.0e12) / peak_tf

    logger.log_eval(step, {**ema_final, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k", "tok_per_s": steady_tps})
    res = {
        "run_key": spec.run_key,
        "wave": str(args.wave_id),
        "device_kind": dk,
        "skip_mode": str(args.skip_mode),
        "entangler_mode": str(args.entangler_mode),
        "bipartite_mat_dim": int(args.bipartite_mat_dim),
        "wy_mode": str(args.wy_mode),
        "gate_mode": str(args.gate_mode),
        "base_micro_batch": int(spec.base_micro_batch),
        "mlp_expansion": float(args.mlp_expansion),
        "mtp_weight": float(args.mtp_weight),
        "mtp_decay_mode": str(args.mtp_decay_mode),
        "muon_lr": float(args.muon_lr),
        "adam_lr": float(args.adam_lr),
        "muon_wd": float(args.muon_wd),
        "wsd_cooldown_frac": float(args.wsd_cooldown_frac),
        "decay_shape": str(w116_sched_cfg.decay_shape),
        "lr_scale_mode": str(w116_sched_cfg.lr_scale_mode),
        "batch_stages": str(getattr(args, "batch_stages", "")),
        "emeans_refresh_tau": float(args.emeans_refresh_tau),
        "tokens_seen": int(tokens_seen),
        "steps": int(step),
        "skipped_nan_steps": int(skipped_nan_steps),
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
        "corpus_coverage": streamer.corpus_coverage_stats(),
        "milestones": milestone_records,
        "eval_history": eval_history,
        "completed": True,
        "run_state": "COMPLETED",
    }
    logger.finalize(extra_summary=res)
    spec.json_out.parent.mkdir(parents=True, exist_ok=True)
    spec.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[W114 DONE] {spec.run_key} raw={raw_final['val_ce']:.4f} ema={ema_final['val_ce']:.4f} tps={steady_tps:.1f} mfu={mfu_pct:.2f}%", flush=True)
    return res


def main() -> None:
    """CLI entrypoint for Wave 114 MFU profiler & speed-to-`3.280` ablation runs."""
    ap = argparse.ArgumentParser(description="Wave 114 Unified Speed-to-3.280 TPU Profiler & Ablation Runner")
    ap.add_argument("--run-key", type=str, required=True)
    ap.add_argument("--wave-id", type=str, default="W114")
    ap.add_argument("--plan-id", type=str, default="EXPERIMENT_PLAN_133")
    ap.add_argument("--num-layers", type=int, default=6)
    ap.add_argument("--d-c", type=int, default=1024)
    ap.add_argument("--n-heads", type=int, default=16)
    ap.add_argument("--mlp-expansion", type=float, default=WAVE110_DEFAULT_MLP_EXPANSION)
    ap.add_argument("--rope-base", type=float, default=4096.0)
    ap.add_argument("--window-stages", type=str, default=WAVE110_DEFAULT_WINDOW_STAGES)
    ap.add_argument("--skip-mode", type=str, default=WAVE112_DEFAULT_SKIP_MODE, choices=("additive", "su2_cayley"))
    ap.add_argument("--entangler-mode", type=str, default=WAVE112_DEFAULT_ENTANGLER_MODE, choices=WAVE112_VALID_ENTANGLER_MODES)
    ap.add_argument("--bipartite-mat-dim", type=int, default=WAVE114_DEFAULT_BIPARTITE_MAT_DIM)
    ap.add_argument("--wy-mode", type=str, default=WAVE112_DEFAULT_WY_MODE, choices=WAVE112_VALID_WY_MODES)
    ap.add_argument("--gate-mode", type=str, default=WAVE114_DEFAULT_GATE_MODE, choices=WAVE114_VALID_GATE_MODES)
    ap.add_argument("--mtp-weight", type=float, default=WAVE112_DEFAULT_MTP_WEIGHT)
    ap.add_argument("--mtp-decay-mode", type=str, default=WAVE112_DEFAULT_MTP_DECAY_MODE, choices=WAVE112_VALID_MTP_DECAY_MODES)
    ap.add_argument("--muon-lr", type=float, default=WAVE112_DEFAULT_MUON_LR)
    ap.add_argument("--adam-lr", type=float, default=WAVE112_DEFAULT_ADAM_LR)
    ap.add_argument("--muon-wd", type=float, default=WAVE112_DEFAULT_MUON_WD)
    ap.add_argument("--wsd-cooldown-frac", type=float, default=WAVE112_DEFAULT_WSD_COOLDOWN_FRAC)
    ap.add_argument("--decay-shape", type=str, default=WAVE116_DEFAULT_DECAY_SHAPE, choices=WAVE116_VALID_DECAY_SHAPES)
    ap.add_argument("--lr-scale-mode", type=str, default=WAVE116_DEFAULT_LR_SCALE_MODE, choices=WAVE116_VALID_LR_SCALE_MODES)
    ap.add_argument("--batch-stages", type=str, default="")
    ap.add_argument("--emeans-refresh-tau", type=float, default=WAVE112_DEFAULT_EMEANS_REFRESH_TAU)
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
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/content/w114_ckpts"))
    ap.add_argument("--json-out", "--out-json", dest="json_out", type=Path, required=True)
    args = ap.parse_args()
    if args.bench_mb_only:
        run_wave114_mb_bench(args)
    else:
        run_wave114_training(args)


if __name__ == "__main__":
    main()
