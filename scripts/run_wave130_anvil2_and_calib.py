#!/usr/bin/env python3
"""Wave 130 Autonomous Runner: Step-0 Calibration Autopsy + `ANVIL2` (`E1`), Calibration Fix (`E2`), & WSD `1-sqrt` (`E3`).

When to Use This Script:
- Run Wave 130 (`EXPERIMENT_PLAN_149.md`) on a single `v6e-1` (`us-east5-a/b`) session:
  1. **Step 0 (`--mode step0` or `full`)**: `100M` `L0` control probe + Gate-G4 pure calibration autopsy
     (`T_opt`, `calib_bleed_mnats`, 4-bucket target-rank NLL, `out_lambda`, `out_lambda=0` counterfactual CE,
     `train_ce - val_ce`).
  2. **Arm E1 (`w130_e1_anvil2_330m`, `330M`, `0.1894 EF`)**: Pure 1-var `ANVIL2` twin-rail Real-Muon port
     (`beta_fast=0.85, beta_slow=0.98, w_rail=0.4385` after step `64`, Stiefel tangent proj + vector transport
     on both rails, cautious WD gated on slow rail `b_slow`, Tail EMA seeded at `70%` = `231M`).
  3. **Arm E2 (`w130_e2_calib_330m`, `330M`, `0.1894 EF`)**: `Arm E1` + calibration fix (`x0_only` sparse
     injection removing the direct `x_final` bypass + optional Step-0-informed `--e2-sparse-wd` /
     `--e2-born-floor-mult`).
  4. **Arm E3 (`w130_e3_wsd_330m`, `330M`, `0.1894 EF`)**: `Arm E2` + WSD `20%` `1 - sqrt(progress)` cooldown
     (`tau = 0.80 -> 1.0`), raised `sparse_lr` floor (`min_mult = 0.35`), and fixed `B = 32K` during cooldown.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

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
    WAVE109_EMA_HORIZON_TOKENS,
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
from qdlblocks_jax.wave126_fast_sparse_model import retract_wave126_real_stiefel_ema  # noqa: E402
from qdlblocks_jax.wave128_sampled_readout_and_eval import (  # noqa: E402
    EOSBestFitMultiShardStreamer,
    evaluate_wave128_official_10m_tpu,
)
from qdlblocks_jax.wave128_speedrun_model import (  # noqa: E402
    compute_wave128_analytical_flops_per_token,
    init_wave128_jax_params,
    init_wave128_sparse_table,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import (  # noqa: E402
    WAVE129_STAGE1_ARMS,
    probe_wave129_sparse_table_rms,
)
from qdlblocks_jax.wave130_anvil2_and_calibration import (  # noqa: E402
    WAVE130_E3_COOLDOWN_FRAC,
    WAVE130_E3_FIXED_COOLDOWN_BATCH_STAGES,
    WAVE130_E3_SPARSE_MIN_MULT,
    WAVE130_TAIL_EMA_START_TAU,
    Wave130Anvil2Spec,
    Wave130CalibSpec,
    build_wave130_jax_train_state,
    make_wave130_jax_train_step,
    make_wave130_tpu_eval_fns,
    prepare_wave130_step_weights,
    run_wave130_calibration_autopsy,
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
# Synchronized with EXPERIMENT_PLAN_149.md Section 3
# ==============================================================================
WAVE130_STEP0_TOKENS: int = 100_000_000
WAVE130_STEP0_SHARDS: int = 4
WAVE130_STEP0_COOLDOWN_FRAC: float = 0.50
WAVE130_ARM_TOKENS: int = 330_000_000
WAVE130_ARM_SHARDS: int = 7
WAVE130_ARM_COOLDOWN_FRAC: float = 0.65
WAVE130_TAIL_EMA_UPDATE_TOKENS: int = 1_048_576
WAVE130_TRAIN_AUTOPSY_SEQS: int = 32
WAVE130_VALID_MODES: tuple[str, ...] = ("step0", "arms", "single", "full")
WAVE130_VALID_ARMS: tuple[str, ...] = ("STEP0", "E1", "E2", "E3")


@dataclass(frozen=True)
class Wave130ArmPlan:
    """Declarative specification for one Wave 130 arm (`<= 8` fields, Rule 2 & Rule 3)."""

    arm_id: str
    run_key: str
    target_tokens: int
    num_shards: int
    decay_shape: str
    cooldown_frac: float
    batch_stages: str
    run_official_10m: bool


def resolve_wave130_arm_configs(
    arm_id: str,
    e2_sparse_wd: float = 0.0,
    e2_born_floor_mult: float = 1.0,
) -> tuple[Wave130ArmPlan, Wave130Anvil2Spec, Wave130CalibSpec]:
    """Resolve `(arm_plan, anvil_spec, calib_spec)` for `STEP0`, `E1`, `E2`, or `E3` (`3` args <= 8)."""
    aid = str(arm_id).upper()
    if aid == "STEP0":
        return (
            Wave130ArmPlan("STEP0", "w130_step0_autopsy_100m", WAVE130_STEP0_TOKENS, WAVE130_STEP0_SHARDS, "linear", WAVE130_STEP0_COOLDOWN_FRAC, WAVE128_DEFAULT_BATCH_STAGES, False),
            Wave130Anvil2Spec(muon_variant="single_rail"),
            Wave130CalibSpec(sparse_bypass_mode="x0_and_xfinal", sparse_per_hit_wd=0.0, born_floor_mult=1.0, sparse_min_mult=0.0, ema_start_tau=0.0),
        )
    if aid == "E1":
        return (
            Wave130ArmPlan("E1", "w130_e1_anvil2_330m", WAVE130_ARM_TOKENS, WAVE130_ARM_SHARDS, "linear", WAVE130_ARM_COOLDOWN_FRAC, WAVE128_DEFAULT_BATCH_STAGES, True),
            Wave130Anvil2Spec(muon_variant="anvil2"),
            Wave130CalibSpec(sparse_bypass_mode="x0_and_xfinal", sparse_per_hit_wd=0.0, born_floor_mult=1.0, sparse_min_mult=0.0, ema_start_tau=WAVE130_TAIL_EMA_START_TAU),
        )
    if aid == "E2":
        return (
            Wave130ArmPlan("E2", "w130_e2_calib_330m", WAVE130_ARM_TOKENS, WAVE130_ARM_SHARDS, "linear", WAVE130_ARM_COOLDOWN_FRAC, WAVE128_DEFAULT_BATCH_STAGES, True),
            Wave130Anvil2Spec(muon_variant="anvil2"),
            Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=float(e2_sparse_wd), born_floor_mult=float(e2_born_floor_mult), sparse_min_mult=0.0, ema_start_tau=WAVE130_TAIL_EMA_START_TAU),
        )
    if aid == "E3":
        return (
            Wave130ArmPlan("E3", "w130_e3_wsd_330m", WAVE130_ARM_TOKENS, WAVE130_ARM_SHARDS, "inv_sqrt", WAVE130_E3_COOLDOWN_FRAC, WAVE130_E3_FIXED_COOLDOWN_BATCH_STAGES, True),
            Wave130Anvil2Spec(muon_variant="anvil2"),
            Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=float(e2_sparse_wd), born_floor_mult=float(e2_born_floor_mult), sparse_min_mult=WAVE130_E3_SPARSE_MIN_MULT, ema_start_tau=WAVE130_TAIL_EMA_START_TAU),
        )
    raise ValueError(f"Unsupported arm_id={arm_id!r}; expected {WAVE130_VALID_ARMS}")


def _make_w130_ns(plan: Wave130ArmPlan, json_out: Path, args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        run_key=plan.run_key, wave_id="W130", plan_id="EXPERIMENT_PLAN_149",
        num_layers=int(args.num_layers), d_c=512, n_heads=8, mlp_expansion=3.0,
        attn_real_dim=512, attn_complex_heads=4, mlp_real_dim=3072,
        block_q=WAVE128_DEFAULT_BLOCK_Q, block_k=WAVE128_DEFAULT_BLOCK_K,
        vac_scale=0.005, mlp_qt_mode="qt3_all_int8", mtp_skip_tau=0.35,
        readout_kind="flat_homodyne", sampled_neg_k=4096, full_vocab_tau=0.70,
        packing_mode="eos_best_fit", sparse_rows=int(args.sparse_rows),
        sparse_lr=0.15, sparse_out_lambda_init=0.05, num_ve_banks=8, rope_base=4096.0,
        window_stages=WAVE110_DEFAULT_WINDOW_STAGES, mtp_weight=WAVE128_DEFAULT_MTP_WEIGHT,
        muon_lr=0.015, adam_lr=0.00045, muon_wd=WAVE128_DEFAULT_MUON_WD,
        wsd_cooldown_frac=float(plan.cooldown_frac), min_lr_ratio=WAVE128_DEFAULT_MIN_LR_RATIO,
        decay_shape=str(plan.decay_shape), lr_scale_mode="coupled", batch_stages=str(plan.batch_stages),
        emeans_refresh_tau=0.0, base_micro_batch=2, target_tokens=int(plan.target_tokens),
        num_shards=int(plan.num_shards), eval_every_tokens=100_000_000 if int(plan.target_tokens) >= 200_000_000 else 50_000_000,
        save_every_tokens=0, resume_ckpt=None, log_every=int(args.log_every), smoke_steps=int(args.smoke_steps),
        ckpt_dir=Path("/tmp/w130_ckpts"), json_out=json_out,
    )


def _eval_rep64k_w130_jax(
    params: dict[str, Any], sparse_table: Any, cfg: Any, calib_spec: Wave130CalibSpec, eval_pack: tuple[Any, Any]
) -> dict[str, float]:
    """Evaluate Rep64K CE respecting `x0_only` by zeroing `out_lambda` cleanly in a shallow params view (`5` args)."""
    if str(calib_spec.sparse_bypass_mode) == "x0_only":
        p_use = {**params, "sparse_scalars": {"in_lambda": params["sparse_scalars"]["in_lambda"], "out_lambda": jnp.array(0.0, dtype=jnp.float32)}}
    else:
        p_use = params
    return _eval_rep64k_w128_jax(p_use, sparse_table, None, cfg, eval_pack)


def run_wave130_arm(
    plan: Wave130ArmPlan,
    anvil_spec: Wave130Anvil2Spec,
    calib_spec: Wave130CalibSpec,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Execute one Wave 130 arm (`STEP0`, `E1`, `E2`, or `E3`) with calibration autopsy & Official `10.49M` cert (`4` args)."""
    ns = _make_w130_ns(plan, args.out_dir / f"{plan.run_key}.json", args)
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    dk = str(jax.devices()[0].device_kind).lower() if HAS_JAX else "cpu"
    peak_tf = WAVE109_TPU_V6E1_BF16_TFLOPS if ("v6" in dk or "trillium" in dk) else WAVE109_TPU_V5E1_BF16_TFLOPS

    sched_cfg = Wave109ScheduleConfig(
        schedule_mode="wsd_ramp", batch_schedule_mode="wsd_ramp", wsd_cooldown_frac=float(ns.wsd_cooldown_frac),
        min_lr_ratio=float(ns.min_lr_ratio), base_batch_tokens=65_536, base_micro_batch=int(ns.base_micro_batch),
        lr_scale_mode="coupled", window_stages=parse_window_stages(ns.window_stages),
    )
    w116_cfg = Wave116ScheduleConfig(
        base=sched_cfg, decay_shape=str(ns.decay_shape), lr_scale_mode="coupled",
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
    opt_state, opt_meta = build_wave130_jax_train_state(params, w128_eval, lr_spec, anvil_spec, calib_spec, muon_wd=float(ns.muon_wd))

    ema_start_tok = int(round(float(calib_spec.ema_start_tau) * float(ns.target_tokens)))
    ema_horizon = WAVE109_EMA_HORIZON_TOKENS if int(ns.target_tokens) >= 200_000_000 else max(8_388_608, int(ns.target_tokens) // 12)
    ema_off = Wave109AsyncManifoldCPUEmaOffloader(horizon_tokens=ema_horizon, async_enabled=True)
    tail_ema_seeded = False

    if (not DEFAULT_FINEWEB_VAL_PATH.exists()) or DEFAULT_FINEWEB_VAL_PATH.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    eval_pack = load_rep64k_or_synthetic_pack(REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=w109_eval.readout_cfg.vocab_size, val_shard_path=DEFAULT_FINEWEB_VAL_PATH)
    step0_metrics = run_step0_zero_peek_eval(lambda: _eval_rep64k_w130_jax(params, sparse_table, w128_eval, calib_spec, eval_pack))

    shard_paths = ensure_wave109_fineweb_shards_cached(max_shards=int(ns.num_shards))
    streamer = EOSBestFitMultiShardStreamer(shard_paths=shard_paths)
    if ema_start_tok <= 0:
        ema_off.update(params, tokens_seen=0)
        tail_ema_seeded = True

    intent = ExperimentIntentSpec(
        run_key=ns.run_key, wave_id="W130", plan_id="EXPERIMENT_PLAN_149", task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 130 {plan.arm_id}: muon={anvil_spec.muon_variant} sp={calib_spec.sparse_bypass_mode}(wd={calib_spec.sparse_per_hit_wd},fl={calib_spec.born_floor_mult}) sched={plan.decay_shape}/cd{int(round(100*plan.cooldown_frac))}",
        architecture_summary=f"Wave130[{ns.num_layers}L,dc=512,NoWY,flat_homodyne,{anvil_spec.muon_variant},{calib_spec.sparse_bypass_mode}]",
        hardware_budget=f"{dk} ({peak_tf:.0f} TF)", batch_size=32, seq_len=2048,
        total_steps=max(1, int(ns.target_tokens) // 32_768), target_tokens_M=round(float(ns.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"] + sp_params) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=512, num_layers=int(ns.num_layers), schedule=f"w130_{plan.decay_shape}_cd{int(round(100*plan.cooldown_frac))}",
    )
    logger = StandardizedExperimentLogger(intent)
    print(format_intent_header_block(intent), end="", flush=True)
    logger.log_eval(0, {**step0_metrics, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek_verified": True})

    compiled_cache: dict[tuple[Any, ...], Any] = {}
    prefetcher: AsyncDeviceBatchPrefetcher | None = None
    active_shape: tuple[int, int, int] | None = None
    step, tokens_seen, steps_ran = 0, 0, 0
    next_ema_tok = max(ema_start_tok, WAVE130_TAIL_EMA_UPDATE_TOKENS)
    next_eval_tok = int(ns.eval_every_tokens) if int(ns.eval_every_tokens) > 0 else 0
    eval_history, step_tps_window, peak_hbm_gib = [], [], 0.0
    final_nz_frac = 0.0
    warmup_tok = float(sched_cfg.warmup_frac) * float(ns.target_tokens)
    t_run_start = time.perf_counter()
    t_win_start, win_tokens, win_excl_s = t_run_start, 0, 0.0
    rng_key = jax.random.PRNGKey(WAVE109_DEFAULT_SEED + 130)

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
            lr_eff_sp = max(lr_eff, float(calib_spec.sparse_min_mult)) if float(tokens_seen) >= warmup_tok else lr_eff
            beta_m = compute_token_beta_mult(tokens_seen, beta_opt_ref)  # type: ignore[arg-type]
            mtp_eff = float(ns.mtp_weight) if enable_mtp else 0.0

            did_compile = bkt_key not in compiled_cache
            if did_compile:
                t_c0 = time.perf_counter()
                evict_stale_compiled_buckets(compiled_cache, bkt_key)
                compiled_cache[bkt_key] = make_wave130_jax_train_step(
                    _build_w128_cfg(ns, (False, mb, seq_t, win_cur, pat_cur), float(ns.mtp_weight)),
                    calib_spec, opt_meta, enable_mtp=enable_mtp, use_sampled_ro=use_samp,
                )

            step += 1
            steps_ran += 1
            rng_key, step_key = jax.random.split(rng_key)
            sched_args = (jnp.array(lr_eff, dtype=jnp.float32), jnp.asarray(lr_scales_5d, dtype=jnp.float32), jnp.asarray([beta_m, mtp_eff, lr_eff_sp], dtype=jnp.float32), step_key)
            params, sparse_table, opt_state, (loss_arr, nz_arr) = compiled_cache[bkt_key](
                params, sparse_table, opt_state, (x_dev, y_dev), sched_args
            )
            tokens_seen += step_toks
            if did_compile:
                jax.block_until_ready(loss_arr)
                win_excl_s += time.perf_counter() - t_c0
                peak_hbm_gib = max(peak_hbm_gib, float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / float(1024 ** 3))
                print(f"[W130 Compile] {ns.run_key} bkt={bkt_key} ({time.perf_counter()-t_c0:.1f}s) | hbm={peak_hbm_gib:.2f}GiB | loss={float(loss_arr):.4f}", flush=True)
            else:
                win_tokens += step_toks

            if (not tail_ema_seeded) and tokens_seen >= ema_start_tok:
                ema_off.update(params, tokens_seen=tokens_seen)
                tail_ema_seeded = True
                next_ema_tok = tokens_seen + WAVE130_TAIL_EMA_UPDATE_TOKENS
                print(f"[W130 Tail-EMA Seeded @ {tokens_seen/1e6:.2f}M] {ns.run_key} (tau={prog:.3f})", flush=True)
            elif tail_ema_seeded and (tokens_seen >= next_ema_tok or tokens_seen >= int(ns.target_tokens)):
                ema_off.update(params, tokens_seen=tokens_seen)
                while next_ema_tok <= tokens_seen:
                    next_ema_tok += WAVE130_TAIL_EMA_UPDATE_TOKENS

            if step % int(ns.log_every) == 0 or tokens_seen >= int(ns.target_tokens) or (int(ns.smoke_steps) > 0 and steps_ran == int(ns.smoke_steps)):
                loss_f, beta_eff, gam_m = _pack_w128_step_scalars(loss_arr, params, w109_eval)
                final_nz_frac = float(nz_arr)
                now_t = time.perf_counter()
                tps_w = float(win_tokens) / max(1.0e-3, (now_t - t_win_start) - win_excl_s)
                step_tps_window.append(tps_w)
                if len(step_tps_window) > 16:
                    step_tps_window.pop(0)
                t_win_start, win_tokens, win_excl_s = now_t, 0, 0.0
                print(
                    f"step={step:5d} tok={tokens_seen:10d} B={step_toks//1024:3d}K tau={prog:.3f} lr_m={lr_eff:.4f} sp_m={lr_eff_sp:.3f} "
                    f"mtp={int(enable_mtp)} samp={int(use_samp)} nz={final_nz_frac:.3f} loss={loss_f:.4f} beta={beta_eff:.2f} gam={gam_m:.4f} tps={tps_w:.0f} skip={int(opt_state['skipped_steps'])}",
                    flush=True,
                )
                logger.log_step(step, loss_f, tps_w, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

            if int(ns.eval_every_tokens) > 0 and tokens_seen >= next_eval_tok and tokens_seen < int(ns.target_tokens):
                t_e0 = time.perf_counter()
                ev = _eval_rep64k_w130_jax(params, sparse_table, _build_w128_cfg(ns, (False, 2, 2048, win_cur, pat_cur), 0.0), calib_spec, eval_pack)
                sp_rms_e = probe_wave129_sparse_table_rms(sparse_table)
                win_excl_s += time.perf_counter() - t_e0
                eval_history.append({"step": step, "tokens_seen": tokens_seen, **ev, "table_rms": round(sp_rms_e, 6)})
                logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
                print(f"[W130 Eval @ step {step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} PPL={ev['val_ppl']:.2f} sp_rms={sp_rms_e:.5f}", flush=True)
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
    if not tail_ema_seeded:
        ema_off.update(params, tokens_seen=tokens_seen)
    ema_off.wait_pending()
    ema_params = retract_wave126_real_stiefel_ema(ema_off.export_params())
    ema_off.close()
    final_sp_rms = probe_wave129_sparse_table_rms(sparse_table)
    raw_final = _eval_rep64k_w130_jax(params, sparse_table, fin_c, calib_spec, eval_pack)
    ema_final = _eval_rep64k_w130_jax(ema_params, sparse_table, fin_c, calib_spec, eval_pack)
    del params
    gc.collect()

    # Sample a 64K training pack from the seen shards AFTER training for train_ce - val_ce autopsy
    tr_x, tr_y, _ = streamer.sample_batch(WAVE130_TRAIN_AUTOPSY_SEQS, REP64K_CANONICAL_SEQ_LEN, device="cpu", step_seed=0)
    train_pack = (tr_x.numpy().astype(np.int32), tr_y.numpy().astype(np.int32))
    autopsy = run_wave130_calibration_autopsy(ema_params, sparse_table, fin_c, calib_spec, eval_pack, train_pack)
    print(
        f"[W130 Autopsy] {ns.run_key} | CE(1.0)={autopsy['val_ce_t1']:.4f} T_opt={autopsy['t_opt']:.4f} CE(T_opt)={autopsy['val_ce_topt']:.4f} "
        f"(bleed={autopsy['calib_bleed_mnats']:.1f} mnats) | Top1={autopsy['top1_pct']:.2f}% Pmax={autopsy['mean_p_max_pct']:.2f}% "
        f"| in_lam={autopsy['in_lambda']:.4f} out_lam={autopsy['out_lambda']:.4f} cf0={autopsy['out_lambda_zero_counterfactual_ce']} | tr-val={autopsy['train_minus_val_ce']}",
        flush=True,
    )

    off_base, off_carry = None, None
    if plan.run_official_10m and int(args.smoke_steps) <= 0:
        hw_ema = prepare_wave130_step_weights(ema_params, None, fin_c, calib_spec, eval_mode=True)
        base_fn, carry_fn, init_c_fn = make_wave130_tpu_eval_fns(fin_c, calib_spec)
        eval_st = (hw_ema, sparse_table, None)
        v_valid = int(w109_eval.readout_cfg.vocab_size)
        off_base = evaluate_wave128_official_10m_tpu(base_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), 4, 2048), v_valid, "baseline")
        print(f"[W130 TPU Cert] {ns.run_key} Off10M[baseline]={off_base['ce']:.6f} (PPL={off_base['ppl']:.2f}, Top1={off_base['top1']:.2f}%, {off_base['tok_per_s']:.0f} tok/s)", flush=True)
        off_carry = evaluate_wave128_official_10m_tpu(carry_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), 4, 2048), v_valid, "carry_kv", init_c_fn)
        print(f"[W130 TPU Cert] {ns.run_key} Off10M[carry_kv]={off_carry['ce']:.6f} (PPL={off_carry['ppl']:.2f}, Top1={off_carry['top1']:.2f}%, {off_carry['tok_per_s']:.0f} tok/s)", flush=True)
        del hw_ema, base_fn, carry_fn, eval_st

    steady_tps = float(np.median(step_tps_window[-8:])) if step_tps_window else 0.0
    f_info = compute_wave128_analytical_flops_per_token(fin_c, 2048, 65_536)
    f_tok = float(f_info["model_flops_per_tok"])
    ef_tot = f_tok * float(tokens_seen) / 1.0e18
    mfu_pct = 100.0 * (steady_tps * f_tok / 1.0e12) / peak_tf
    logger.log_eval(step, {**ema_final, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k", "tok_per_s": steady_tps})
    res = {
        "run_key": ns.run_key, "arm_id": plan.arm_id, "wave": "W130", "device_kind": dk,
        "arm_plan": asdict(plan), "anvil_spec": asdict(anvil_spec), "calib_spec": asdict(calib_spec),
        "params_breakdown": {**p_info, "sparse_table_params": sp_params},
        "flops_breakdown": f_info, "model_flops_per_tok": round(f_tok, 1), "total_ef": round(ef_tot, 4),
        "tokens_seen": int(tokens_seen), "steps": int(step), "skipped_nan_steps": skipped_nan,
        "train_wall_s": round(train_wall_s, 2), "total_wall_s": round(time.perf_counter() - t_run_start, 2),
        "steady_tok_per_s": round(steady_tps, 2), "model_mfu_pct": round(mfu_pct, 3), "peak_hbm_gib": round(peak_hbm_gib, 3),
        "final_nonzero_upd_frac": round(final_nz_frac, 5), "final_sparse_table_rms": round(final_sp_rms, 6),
        "iso_ema_final": compute_manifold_orthogonality_errors(ema_params),
        "rep64k_step0": step0_metrics, "rep64k_final_raw": raw_final, "rep64k_ema_final": ema_final,
        "calibration_autopsy": autopsy,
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
    print(f"[W130 DONE] {ns.run_key} ({plan.arm_id}) ema={ema_final['val_ce']:.4f} sp_rms={final_sp_rms:.5f} EF={ef_tot:.4f} wall={train_wall_s/60:.1f}m", flush=True)
    return res


def main() -> None:
    """CLI entrypoint for Wave 130 Step-0 Autopsy + Arms E1/E2/E3."""
    ap = argparse.ArgumentParser(description="Wave 130 ANVIL2 + Calibration + WSD 1-sqrt TPU Runner")
    ap.add_argument("--mode", type=str, default="full", choices=WAVE130_VALID_MODES)
    ap.add_argument("--arm", type=str, default="E1", choices=WAVE130_VALID_ARMS)
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--sparse-rows", type=int, default=10_000_000)
    ap.add_argument("--e2-sparse-wd", type=float, default=0.0)
    ap.add_argument("--e2-born-floor-mult", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--max-eval-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/w130_logs"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "single":
        plan, anv, cal = resolve_wave130_arm_configs(args.arm, args.e2_sparse_wd, args.e2_born_floor_mult)
        run_wave130_arm(plan, anv, cal, args)
        return

    arm_seq = ("STEP0",) if args.mode == "step0" else (("E1", "E2", "E3") if args.mode == "arms" else ("STEP0", "E1", "E2", "E3"))
    results: list[dict[str, Any]] = []
    for aid in arm_seq:
        plan, anv, cal = resolve_wave130_arm_configs(aid, args.e2_sparse_wd, args.e2_born_floor_mult)
        results.append(run_wave130_arm(plan, anv, cal, args))
    summary_path = args.out_dir / f"w130_{args.mode}_summary.json"
    summary_path.write_text(json.dumps({"mode": args.mode, "arms": [r["run_key"] for r in results], "results": results}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
