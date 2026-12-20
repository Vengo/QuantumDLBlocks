#!/usr/bin/env python3
"""Wave 129 Autonomous Stage-1 LR Sweep (`4 x 100M`) + Stage-2A (`330M`) + Stage-2B (`900M`) TPU Runner.

When to Use This Script:
- Run a single zero-idle `v6e-1` session (`EXPERIMENT_PLAN_148.md`) executing:
  1. **Stage 1 (`--mode stage1` or `full`)**: 4-arm `100M`-token decoupled per-group LR sweep (`L0, L1, L2, L3`)
     on `8L x d_real=1024`, `No-WY`, `EOS-BestFit`, `10M x 1024` sign-trick, sampled->full `flat_homodyne`
     (`cd = 0.50 linear`), logging Step-500 `nonzero_upd_frac` & `rms(sparse_table)` and selecting the winner.
  2. **Stage 2A (`330M`, `cd = 0.65 linear`, `~0.19 EF`)**: Apples-to-apples speedrun test of the Stage-1 winner
     with in-TPU Official `10.49M` `baseline` + `carry_kv` cert.
  3. **Stage 2B (`900M`, `cd = 0.65 linear`, `~0.52 EF`, `12` shards)**: `< 3.280` capacity-crossing diagnostic
     logging `Rep64K` + `table_rms` every `150M` tokens + in-TPU Official `10.49M` `baseline` + `carry_kv` cert.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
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
from qdlblocks.benchmarks.qubit_ensemble_eval import DEFAULT_SHARD0_VAL_TOKENS  # noqa: E402
from qdlblocks.benchmarks.speedrun_adapters import DEFAULT_FINEWEB_VAL_PATH, load_rep64k_or_synthetic_pack  # noqa: E402
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import W83C_MIN_VAL_SHARD_BYTES, _download_single_fineweb_shard  # noqa: E402
from qdlblocks_jax.wave105_optax_muon import compute_token_beta_mult  # noqa: E402
from qdlblocks_jax.wave107_riemannian_stiefel_muon import compute_manifold_orthogonality_errors  # noqa: E402
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import (  # noqa: E402
    WAVE108_PREFETCH_QUEUE_DEPTH,
    AsyncDeviceBatchPrefetcher,
)
from qdlblocks_jax.wave109_optax_muon import (  # noqa: E402
    WAVE109_EMA_UPDATE_EVERY_TOKENS,
    Wave109AsyncManifoldCPUEmaOffloader,
    Wave109JaxOptimConfig,
)
from qdlblocks_jax.wave109_pallas_model import count_wave109_parameter_breakdown  # noqa: E402
from qdlblocks_jax.wave109_schedules import (  # noqa: E402
    Wave109ScheduleConfig,
    ensure_wave109_fineweb_shards_cached,
    evict_stale_compiled_buckets,
    parse_window_stages,
    resolve_wave109_window_stage,
    run_step0_zero_peek_eval,
)
from qdlblocks_jax.wave116_schedules import (  # noqa: E402
    Wave116ScheduleConfig,
    compute_wave116_lr_mult,
    parse_wave116_batch_stages,
    resolve_wave116_step_bucket,
)
from qdlblocks_jax.wave128_sampled_readout_and_eval import (  # noqa: E402
    EOSBestFitMultiShardStreamer,
    evaluate_wave128_official_10m_tpu,
)
from qdlblocks_jax.wave128_speedrun_model import (  # noqa: E402
    compute_wave128_analytical_flops_per_token,
    init_wave128_jax_params,
    init_wave128_sparse_table,
    make_wave128_tpu_eval_fns,
    prepare_wave128_step_weights,
    retract_wave126_real_stiefel_ema,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import (  # noqa: E402
    WAVE129_STAGE1_ARMS,
    Wave129OptimScheduleSpec,
    build_wave129_jax_train_state,
    make_wave129_jax_train_step,
    probe_wave129_sparse_table_rms,
)
from scripts.run_wave103_jax_pallas_scaling import REP64K_CANONICAL_SEQ_LEN  # noqa: E402
from scripts.run_wave106_jax_scaling import _sample_micro_batch_np  # noqa: E402
from scripts.run_wave109_scaling import (  # noqa: E402
    WAVE109_DEFAULT_SEED,
    WAVE109_TPU_V5E1_BF16_TFLOPS,
    WAVE109_TPU_V6E1_BF16_TFLOPS,
)
from scripts.run_wave110_v6e1_ablations import WAVE110_DEFAULT_WINDOW_STAGES  # noqa: E402
from scripts.run_wave128_speedrun import (  # noqa: E402
    WAVE128_DEFAULT_BATCH_STAGES,
    WAVE128_DEFAULT_BLOCK_K,
    WAVE128_DEFAULT_BLOCK_Q,
    WAVE128_DEFAULT_MIN_LR_RATIO,
    WAVE128_DEFAULT_MTP_WEIGHT,
    WAVE128_DEFAULT_MUON_WD,
    _W128_EVAL_FN_CACHE,
    _build_w128_cfg,
    _eval_rep64k_w128_jax,
    _pack_w128_step_scalars,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_148.md Section 3
# ==============================================================================
WAVE129_STAGE1_TOKENS: int = 100_000_000
WAVE129_STAGE1_COOLDOWN_FRAC: float = 0.50
WAVE129_STAGE1_SHARDS: int = 4
WAVE129_STAGE1_MAX_NAN_SKIPS: int = 5
WAVE129_STAGE2A_TOKENS: int = 330_000_000
WAVE129_STAGE2A_SHARDS: int = 7
WAVE129_STAGE2B_TOKENS: int = 900_000_000
WAVE129_STAGE2B_SHARDS: int = 12
WAVE129_STAGE2_COOLDOWN_FRAC: float = 0.65
WAVE129_STEP500_PROBE_STEP: int = 500
WAVE129_VALID_MODES: tuple[str, ...] = ("stage1", "single", "full")


def _make_base_ns(
    run_key: str,
    target_tokens: int,
    num_shards: int,
    cooldown_frac: float,
    eval_every: int,
    json_out: Path,
    base_args: argparse.Namespace,
) -> argparse.Namespace:
    return argparse.Namespace(
        run_key=run_key, wave_id="W129", plan_id="EXPERIMENT_PLAN_148",
        num_layers=int(base_args.num_layers), d_c=512, n_heads=8, mlp_expansion=3.0,
        attn_real_dim=512, attn_complex_heads=4, mlp_real_dim=3072,
        block_q=WAVE128_DEFAULT_BLOCK_Q, block_k=WAVE128_DEFAULT_BLOCK_K,
        vac_scale=0.005, mlp_qt_mode="qt3_all_int8", mtp_skip_tau=0.35,
        readout_kind="flat_homodyne", sampled_neg_k=4096, full_vocab_tau=0.70,
        packing_mode="eos_best_fit", sparse_rows=int(base_args.sparse_rows),
        sparse_lr=0.15, sparse_out_lambda_init=0.05, num_ve_banks=8, rope_base=4096.0,
        window_stages=WAVE110_DEFAULT_WINDOW_STAGES, mtp_weight=WAVE128_DEFAULT_MTP_WEIGHT,
        muon_lr=0.015, adam_lr=0.00045, muon_wd=WAVE128_DEFAULT_MUON_WD,
        wsd_cooldown_frac=float(cooldown_frac), min_lr_ratio=WAVE128_DEFAULT_MIN_LR_RATIO,
        decay_shape="linear", lr_scale_mode="coupled", batch_stages=WAVE128_DEFAULT_BATCH_STAGES,
        emeans_refresh_tau=0.0, base_micro_batch=2, target_tokens=int(target_tokens),
        num_shards=int(num_shards), eval_every_tokens=int(eval_every), save_every_tokens=0,
        resume_ckpt=None, log_every=int(base_args.log_every), smoke_steps=int(base_args.smoke_steps),
        ckpt_dir=Path("/tmp/w129_ckpts"), json_out=json_out,
    )


def run_wave129_arm(
    ns: argparse.Namespace,
    lr_spec: Wave129OptimScheduleSpec,
    run_official_10m: bool,
    max_eval_tokens: int = DEFAULT_SHARD0_VAL_TOKENS,
) -> dict[str, Any]:
    """Execute one Wave 129 arm (`Stage 1`, `Stage 2A`, or `Stage 2B`) with Step-500 sparse probe (`4` args)."""
    dk = str(jax.devices()[0].device_kind).lower() if HAS_JAX else "cpu"
    peak_tf = WAVE109_TPU_V6E1_BF16_TFLOPS if ("v6" in dk or "trillium" in dk) else WAVE109_TPU_V5E1_BF16_TFLOPS
    sched_cfg = Wave109ScheduleConfig(
        schedule_mode="wsd_ramp", batch_schedule_mode="wsd_ramp", wsd_cooldown_frac=float(ns.wsd_cooldown_frac),
        min_lr_ratio=float(ns.min_lr_ratio), base_batch_tokens=65_536, base_micro_batch=int(ns.base_micro_batch),
        lr_scale_mode="coupled", window_stages=parse_window_stages(ns.window_stages),
    )
    w116_cfg = Wave116ScheduleConfig(
        base=sched_cfg, decay_shape="linear", lr_scale_mode="coupled",
        batch_stages=parse_wave116_batch_stages(str(ns.batch_stages)),
    )
    init_win, init_pat = resolve_wave109_window_stage(0.0, sched_cfg, 256, "3:1")
    w128_eval = _build_w128_cfg(ns, (False, 2, 2048, init_win, init_pat), float(ns.mtp_weight))
    w109_eval = unwrap_w128_to_w109_cfg(w128_eval)
    beta_opt_ref = Wave109JaxOptimConfig(muon_lr=float(lr_spec.muon_lr))
    params = init_wave128_jax_params(w128_eval, seed=WAVE109_DEFAULT_SEED)
    sparse_table = init_wave128_sparse_table(w128_eval)
    p_info = count_wave109_parameter_breakdown(params, None)
    sp_params = int(w128_eval.sparse_rows) * 2 * int(ns.d_c)
    opt_state, opt_meta = build_wave129_jax_train_state(params, w128_eval, lr_spec, muon_wd=float(ns.muon_wd))
    ema_off = Wave109AsyncManifoldCPUEmaOffloader(horizon_tokens=min(beta_opt_ref.ema_horizon_tokens, max(8_388_608, int(ns.target_tokens) // 12)), async_enabled=True)

    if (not DEFAULT_FINEWEB_VAL_PATH.exists()) or DEFAULT_FINEWEB_VAL_PATH.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    eval_pack = load_rep64k_or_synthetic_pack(REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=w109_eval.readout_cfg.vocab_size, val_shard_path=DEFAULT_FINEWEB_VAL_PATH)
    step0_metrics = run_step0_zero_peek_eval(lambda: _eval_rep64k_w128_jax(params, sparse_table, None, w128_eval, eval_pack))

    shard_paths = ensure_wave109_fineweb_shards_cached(max_shards=int(ns.num_shards))
    streamer = EOSBestFitMultiShardStreamer(shard_paths=shard_paths)
    ema_off.update(params, tokens_seen=0)

    intent = ExperimentIntentSpec(
        run_key=ns.run_key, wave_id="W129", plan_id="EXPERIMENT_PLAN_148", task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 129 {ns.run_key} ({lr_spec.arm_name}): muon={lr_spec.muon_lr} head={lr_spec.head_root_lr} sp={lr_spec.sparse_lr}({lr_spec.sparse_opt_mode}) {ns.num_layers}L",
        architecture_summary=f"Wave129[{ns.num_layers}L,dc=512,NoWY,flat_homodyne,{lr_spec.arm_name}:{lr_spec.sparse_opt_mode}]",
        hardware_budget=f"{dk} ({peak_tf:.0f} TF)", batch_size=32, seq_len=2048,
        total_steps=max(1, int(ns.target_tokens) // 32_768), target_tokens_M=round(float(ns.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"] + sp_params) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=512, num_layers=int(ns.num_layers), schedule=f"w129_cd{int(round(100*ns.wsd_cooldown_frac))}",
    )
    logger = StandardizedExperimentLogger(intent)
    print(format_intent_header_block(intent), end="", flush=True)
    logger.log_eval(0, {**step0_metrics, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek_verified": True})

    compiled_cache: dict[tuple[Any, ...], Any] = {}
    prefetcher: AsyncDeviceBatchPrefetcher | None = None
    active_shape: tuple[int, int, int] | None = None
    step, tokens_seen, steps_ran = 0, 0, 0
    next_ema_tok = WAVE109_EMA_UPDATE_EVERY_TOKENS
    next_eval_tok = int(ns.eval_every_tokens) if int(ns.eval_every_tokens) > 0 else 0
    eval_history, step_tps_window, peak_hbm_gib = [], [], 0.0
    step500_probe: dict[str, float] = {}
    t_run_start = time.perf_counter()
    t_win_start, win_tokens, win_excl_s = t_run_start, 0, 0.0
    rng_key = jax.random.PRNGKey(WAVE109_DEFAULT_SEED + 129)

    try:
        while tokens_seen < int(ns.target_tokens) and (int(ns.smoke_steps) <= 0 or steps_ran < int(ns.smoke_steps)):
            prog = float(tokens_seen) / float(max(1, int(ns.target_tokens)))
            mb, seq_t, ga, lr_scales_5d = resolve_wave116_step_bucket(tokens_seen, int(ns.target_tokens), w116_cfg)
            win_cur, pat_cur = resolve_wave109_window_stage(prog, sched_cfg, 256, "3:1")
            enable_mtp = (float(ns.mtp_weight) > 0.0) and (prog < float(ns.mtp_skip_tau))
            use_samp = prog < float(ns.full_vocab_tau)
            bkt_key, shp_key = (mb, seq_t, ga, win_cur, pat_cur, enable_mtp, use_samp), (mb, seq_t, ga)
            if active_shape != shp_key or prefetcher is None:
                if prefetcher is not None:
                    prefetcher.close()
                rem_s = max(4, (int(ns.target_tokens) - tokens_seen) // max(1, mb * seq_t * ga) + 8)
                prefetcher = AsyncDeviceBatchPrefetcher(lambda st, m, t, g: _sample_micro_batch_np(streamer, st, m, t, g), step, shp_key, rem_s, queue_depth=WAVE108_PREFETCH_QUEUE_DEPTH)
                active_shape = shp_key

            x_dev, y_dev, _ = prefetcher.next_batch()
            step_toks = mb * seq_t * ga
            lr_eff = compute_wave116_lr_mult(tokens_seen, int(ns.target_tokens), w116_cfg)
            beta_m = compute_token_beta_mult(tokens_seen, beta_opt_ref)  # type: ignore[arg-type]
            mtp_eff = float(ns.mtp_weight) if enable_mtp else 0.0
            did_compile = bkt_key not in compiled_cache
            if did_compile:
                t_c0 = time.perf_counter()
                evict_stale_compiled_buckets(compiled_cache, bkt_key)
                compiled_cache[bkt_key] = make_wave129_jax_train_step(
                    _build_w128_cfg(ns, (False, mb, seq_t, win_cur, pat_cur), float(ns.mtp_weight)),
                    opt_meta, k_capture=0, enable_mtp=enable_mtp, use_sampled_ro=use_samp,
                )

            step += 1
            steps_ran += 1
            rng_key, step_key = jax.random.split(rng_key)
            sched_args = (jnp.array(lr_eff, dtype=jnp.float32), jnp.asarray(lr_scales_5d, dtype=jnp.float32), jnp.asarray([beta_m, mtp_eff], dtype=jnp.float32), step_key)
            params, sparse_table, opt_state, (loss_arr, nz_arr), _ = compiled_cache[bkt_key](
                params, sparse_table, opt_state, None, (x_dev, y_dev), sched_args
            )
            tokens_seen += step_toks
            if did_compile:
                jax.block_until_ready(loss_arr)
                win_excl_s += time.perf_counter() - t_c0
                peak_hbm_gib = max(peak_hbm_gib, float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / float(1024 ** 3))
                print(f"[W129 Compile] {ns.run_key} bkt={bkt_key} ({time.perf_counter()-t_c0:.1f}s) | hbm={peak_hbm_gib:.2f}GiB | loss={float(loss_arr):.4f}", flush=True)
            else:
                win_tokens += step_toks

            if step == WAVE129_STEP500_PROBE_STEP or (int(ns.smoke_steps) > 0 and steps_ran == int(ns.smoke_steps)):
                t_p0 = time.perf_counter()
                sp_rms = probe_wave129_sparse_table_rms(sparse_table)
                nz_f = float(nz_arr)
                win_excl_s += time.perf_counter() - t_p0
                step500_probe = {"step": float(step), "nonzero_upd_frac": round(nz_f, 5), "table_rms": round(sp_rms, 6)}
                print(f"[W129 Step-{step} Sparse Probe] {ns.run_key} ({lr_spec.arm_name}) | nonzero_upd_frac={nz_f:.4f} | rms(sparse_table)={sp_rms:.6f}", flush=True)

            if tokens_seen >= next_ema_tok or tokens_seen >= int(ns.target_tokens):
                ema_off.update(params, tokens_seen=tokens_seen)
                while next_ema_tok <= tokens_seen:
                    next_ema_tok += WAVE109_EMA_UPDATE_EVERY_TOKENS

            if step % int(ns.log_every) == 0 or tokens_seen >= int(ns.target_tokens) or (int(ns.smoke_steps) > 0 and steps_ran == int(ns.smoke_steps)):
                loss_f, beta_eff, gam_m = _pack_w128_step_scalars(loss_arr, params, w109_eval)
                nz_f = float(nz_arr)
                now_t = time.perf_counter()
                tps_w = float(win_tokens) / max(1.0e-3, (now_t - t_win_start) - win_excl_s)
                step_tps_window.append(tps_w)
                if len(step_tps_window) > 16:
                    step_tps_window.pop(0)
                t_win_start, win_tokens, win_excl_s = now_t, 0, 0.0
                print(
                    f"step={step:5d} tok={tokens_seen:10d} B={step_toks//1024:3d}K tau={prog:.3f} lr_m={lr_eff:.4f} "
                    f"mtp={int(enable_mtp)} samp={int(use_samp)} nz={nz_f:.3f} loss={loss_f:.4f} beta={beta_eff:.2f} gam={gam_m:.4f} tps={tps_w:.0f} skip={int(opt_state['skipped_steps'])}",
                    flush=True,
                )
                logger.log_step(step, loss_f, tps_w, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

            if int(ns.eval_every_tokens) > 0 and tokens_seen >= next_eval_tok and tokens_seen < int(ns.target_tokens):
                t_e0 = time.perf_counter()
                ev = _eval_rep64k_w128_jax(params, sparse_table, None, _build_w128_cfg(ns, (False, 2, 2048, win_cur, pat_cur), 0.0), eval_pack)
                sp_rms_e = probe_wave129_sparse_table_rms(sparse_table)
                win_excl_s += time.perf_counter() - t_e0
                eval_history.append({"step": step, "tokens_seen": tokens_seen, **ev, "table_rms": round(sp_rms_e, 6)})
                logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
                print(f"[W129 Eval @ step {step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} PPL={ev['val_ppl']:.2f} sp_rms={sp_rms_e:.5f}", flush=True)
                while next_eval_tok <= tokens_seen:
                    next_eval_tok += int(ns.eval_every_tokens)
    finally:
        if prefetcher is not None:
            prefetcher.close()

    train_wall_s = time.perf_counter() - t_run_start
    skipped_nan = int(opt_state["skipped_steps"])
    compiled_cache.clear()
    _W128_EVAL_FN_CACHE.clear()
    del opt_state
    gc.collect()
    if HAS_JAX:
        jax.clear_caches()

    fin_win, fin_pat = resolve_wave109_window_stage(1.0, sched_cfg, 256, "3:1")
    fin_c = _build_w128_cfg(ns, (False, 2, 2048, fin_win, fin_pat), 0.0)
    ema_off.wait_pending()
    ema_params = retract_wave126_real_stiefel_ema(ema_off.export_params())
    ema_off.close()
    final_sp_rms = probe_wave129_sparse_table_rms(sparse_table)
    raw_final = _eval_rep64k_w128_jax(params, sparse_table, None, fin_c, eval_pack)
    ema_final = _eval_rep64k_w128_jax(ema_params, sparse_table, None, fin_c, eval_pack)
    del params
    gc.collect()

    off_base, off_carry = None, None
    if run_official_10m:
        hw_ema = prepare_wave128_step_weights(ema_params, None, fin_c, eval_mode=True)
        base_fn, carry_fn, init_c_fn = make_wave128_tpu_eval_fns(fin_c)
        eval_st = (hw_ema, sparse_table, None)
        v_valid = int(w109_eval.readout_cfg.vocab_size)
        off_base = evaluate_wave128_official_10m_tpu(base_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(max_eval_tokens), 4, 2048), v_valid, "baseline")
        print(f"[W129 TPU Cert] {ns.run_key} Off10M[baseline]={off_base['ce']:.6f} (PPL={off_base['ppl']:.2f}, Top1={off_base['top1']:.2f}%, {off_base['tok_per_s']:.0f} tok/s)", flush=True)
        off_carry = evaluate_wave128_official_10m_tpu(carry_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(max_eval_tokens), 4, 2048), v_valid, "carry_kv", init_c_fn)
        print(f"[W129 TPU Cert] {ns.run_key} Off10M[carry_kv]={off_carry['ce']:.6f} (PPL={off_carry['ppl']:.2f}, Top1={off_carry['top1']:.2f}%, {off_carry['tok_per_s']:.0f} tok/s)", flush=True)
        del hw_ema, base_fn, carry_fn, eval_st

    steady_tps = float(np.median(step_tps_window[-8:])) if step_tps_window else 0.0
    f_info = compute_wave128_analytical_flops_per_token(fin_c, 2048, 65_536)
    f_tok = float(f_info["model_flops_per_tok"])
    ef_tot = f_tok * float(tokens_seen) / 1.0e18
    mfu_pct = 100.0 * (steady_tps * f_tok / 1.0e12) / peak_tf
    logger.log_eval(step, {**ema_final, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k", "tok_per_s": steady_tps})
    res = {
        "run_key": ns.run_key, "wave": "W129", "device_kind": dk,
        "lr_spec": asdict(lr_spec), "num_layers": int(ns.num_layers), "d_c": 512,
        "readout_kind": "flat_homodyne", "packing_mode": "eos_best_fit",
        "sparse_rows": int(ns.sparse_rows), "sparse_dim": 1024,
        "params_breakdown": {**p_info, "sparse_table_params": sp_params},
        "flops_breakdown": f_info, "model_flops_per_tok": round(f_tok, 1), "total_ef": round(ef_tot, 4),
        "tokens_seen": int(tokens_seen), "steps": int(step), "skipped_nan_steps": skipped_nan,
        "train_wall_s": round(train_wall_s, 2), "total_wall_s": round(time.perf_counter() - t_run_start, 2),
        "steady_tok_per_s": round(steady_tps, 2), "model_mfu_pct": round(mfu_pct, 3), "peak_hbm_gib": round(peak_hbm_gib, 3),
        "step500_sparse_probe": step500_probe, "final_sparse_table_rms": round(final_sp_rms, 6),
        "iso_ema_final": compute_manifold_orthogonality_errors(ema_params),
        "rep64k_step0": step0_metrics, "rep64k_final_raw": raw_final, "rep64k_ema_final": ema_final,
        "official_10m_baseline": off_base, "official_10m_carry_kv": off_carry,
        "corpus_coverage": streamer.corpus_coverage_stats(),
        "eval_history": eval_history, "completed": True, "run_state": "COMPLETED",
    }
    logger.finalize(extra_summary=res)
    ns.json_out.parent.mkdir(parents=True, exist_ok=True)
    ns.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    del sparse_table, ema_params
    gc.collect()
    if HAS_JAX:
        jax.clear_caches()
    print(f"[W129 DONE] {ns.run_key} ({lr_spec.arm_name}) ema={ema_final['val_ce']:.4f} sp_rms={final_sp_rms:.5f} EF={ef_tot:.4f} wall={train_wall_s/60:.1f}m", flush=True)
    return res


def select_stage1_winner(stage1_results: list[dict[str, Any]]) -> str:
    """Pick the Stage-1 winning arm (lowest `100M Rep64K EMA` with `<= 5` NaN skips and finite loss)."""
    valid = [
        r for r in stage1_results
        if int(r.get("skipped_nan_steps", 999)) <= WAVE129_STAGE1_MAX_NAN_SKIPS
        and math.isfinite(float(r["rep64k_ema_final"]["val_ce"]))
    ]
    pool = valid if valid else stage1_results
    best = min(pool, key=lambda r: float(r["rep64k_ema_final"]["val_ce"]))
    return str(best["lr_spec"]["arm_name"])


def main() -> None:
    """CLI entrypoint for Wave 129 Stage-1 LR Sweep + Stage-2A (330M) + Stage-2B (900M)."""
    ap = argparse.ArgumentParser(description="Wave 129 LR Sweep & 900M Crossing-Point TPU Runner")
    ap.add_argument("--mode", type=str, default="full", choices=WAVE129_VALID_MODES)
    ap.add_argument("--arm", type=str, default="L1", choices=tuple(WAVE129_STAGE1_ARMS.keys()))
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--sparse-rows", type=int, default=10_000_000)
    ap.add_argument("--target-tokens", type=int, default=WAVE129_STAGE2A_TOKENS)
    ap.add_argument("--num-shards", type=int, default=WAVE129_STAGE2A_SHARDS)
    ap.add_argument("--cooldown-frac", type=float, default=WAVE129_STAGE2_COOLDOWN_FRAC)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--max-eval-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/w129_logs"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "single":
        lr_spec = WAVE129_STAGE1_ARMS[args.arm]
        rk = f"w129_{args.arm.lower()}_{args.target_tokens // 1_000_000}m"
        ns = _make_base_ns(rk, args.target_tokens, args.num_shards, args.cooldown_frac, max(50_000_000, args.target_tokens // 4), args.out_dir / f"{rk}.json", args)
        run_wave129_arm(ns, lr_spec, run_official_10m=(args.smoke_steps <= 0), max_eval_tokens=int(args.max_eval_tokens))
        return

    stage1_res: list[dict[str, Any]] = []
    for arm_id in ("L0", "L1", "L2", "L3"):
        lr_spec = WAVE129_STAGE1_ARMS[arm_id]
        rk = f"w129_s1_{arm_id.lower()}_100m"
        ns = _make_base_ns(rk, WAVE129_STAGE1_TOKENS, WAVE129_STAGE1_SHARDS, WAVE129_STAGE1_COOLDOWN_FRAC, 50_000_000, args.out_dir / f"{rk}.json", args)
        stage1_res.append(run_wave129_arm(ns, lr_spec, run_official_10m=False, max_eval_tokens=int(args.max_eval_tokens)))

    winner_id = select_stage1_winner(stage1_res)
    s1_summary = {
        "winner": winner_id,
        "arms": [
            {
                "arm": r["lr_spec"]["arm_name"], "lr_spec": r["lr_spec"],
                "rep64k_ema_100m": r["rep64k_ema_final"]["val_ce"], "rep64k_raw_100m": r["rep64k_final_raw"]["val_ce"],
                "step500_sparse_probe": r["step500_sparse_probe"], "final_sparse_table_rms": r["final_sparse_table_rms"],
                "steady_tok_per_s": r["steady_tok_per_s"], "skipped_nan_steps": r["skipped_nan_steps"],
                "peak_hbm_gib": r["peak_hbm_gib"], "train_wall_s": r["train_wall_s"],
            }
            for r in stage1_res
        ],
    }
    (args.out_dir / "w129_stage1_summary.json").write_text(json.dumps(s1_summary, indent=2) + "\n", encoding="utf-8")
    print(f"[W129 STAGE-1 WINNER] {winner_id} -> {args.out_dir / 'w129_stage1_summary.json'}", flush=True)
    if args.mode == "stage1":
        return

    win_spec = WAVE129_STAGE1_ARMS[winner_id]
    ns_2a = _make_base_ns("w129_tuned_330m", WAVE129_STAGE2A_TOKENS, WAVE129_STAGE2A_SHARDS, WAVE129_STAGE2_COOLDOWN_FRAC, 100_000_000, args.out_dir / "w129_tuned_330m.json", args)
    run_wave129_arm(ns_2a, win_spec, run_official_10m=True, max_eval_tokens=int(args.max_eval_tokens))

    ns_2b = _make_base_ns("w129_crossing_900m", WAVE129_STAGE2B_TOKENS, WAVE129_STAGE2B_SHARDS, WAVE129_STAGE2_COOLDOWN_FRAC, 150_000_000, args.out_dir / "w129_crossing_900m.json", args)
    run_wave129_arm(ns_2b, win_spec, run_official_10m=True, max_eval_tokens=int(args.max_eval_tokens))


if __name__ == "__main__":
    main()
