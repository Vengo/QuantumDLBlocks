#!/usr/bin/env python3
"""Wave 131 Autonomous Runner: `SR-2a` Gate-G4 Born `CPLM` + `SR-2b` Stratified-HT (`F1: 8L`, `F2: 10L + Case-Canon`).

When to Use This Script:
- Run Wave 131 (`EXPERIMENT_PLAN_150.md`) on a single `v6e-1` session (`~75 min` total):
  1. **Arm F1 (`w131_f1_cplm_strat_8l_330m`, `8L x 1024`, `330M`, `~0.190 EF`)**:
     Exact `W130 Arm E2` base (`ANVIL2`, `x0_only`, `sparse_per_hit_wd=0.001`, `cd=0.65 linear`, `10M x 1024`)
     + **`SR-2a` Gate-G4 Born `CPLM` Copy/Pointer** (`d_copy=64`, strictly causal `s < t` same-doc)
     + **`SR-2b` Stratified-HT** (`top-1,024 povm_w` deterministic Zipf head, `K=4,096`).
  2. **Arm F2 (`w131_f2_cplm_10l_case_330m`, `10L x 1024`, `330M`, `~0.227 EF`)**:
     Stacks `Arm F1` + **`10L` depth** + **case-insensitive GPT-2 BPE token canonicalization** on `10M x 1024`
     sparse hash keys + **separate group grad clipping** (`backbone`, `head`, `embed_phase`).
- Logs live `GradNorm(Embed/Sparse) / GradNorm(Backbone)` ratios, **5-bucket Target-Rank CE** (`Rank 1`,
  `Ranks 2-5`, `Ranks 6-50`, `Ranks 51-1000`, `>1000`), `Top-5 - Top-1`, final-layer hidden-state
  **Participation Ratio $R_{\text{PR}}$**, `CPLM` hit telemetry (`mean_g_t`, `max_g_t`, `in_ctx_pct`,
  `copy_hit_nll_savings`), and in-TPU Official `10.49M` `baseline` + `carry_kv` certs.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
import math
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
    init_wave128_sparse_table,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import (  # noqa: E402
    WAVE129_STAGE1_ARMS,
    probe_wave129_sparse_table_rms,
)
from qdlblocks_jax.wave130_anvil2_and_calibration import (  # noqa: E402
    WAVE130_TAIL_EMA_START_TAU,
    Wave130Anvil2Spec,
    Wave130CalibSpec,
)
from qdlblocks_jax.wave131_cplm_and_stratified_ht import (  # noqa: E402
    WAVE131_COPY_DIM,
    WAVE131_SAMPLED_K,
    WAVE131_SAMPLED_SLICE_TOKENS,
    WAVE131_STRAT_HEAD_K,
    Wave131VariantSpec,
    build_gpt2_case_canonical_lut,
    build_wave131_jax_train_state,
    init_wave131_jax_params,
    make_wave131_jax_train_step,
    prepare_wave131_step_weights,
)
from qdlblocks_jax.wave131_eval_and_autopsy import (  # noqa: E402
    make_wave131_tpu_eval_fns,
    run_wave131_5bucket_and_pr_autopsy,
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
    _build_w128_cfg,
    _pack_w128_step_scalars,
)
from scripts.run_wave130_anvil2_and_calib import WAVE130_TAIL_EMA_UPDATE_TOKENS  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_150.md Section 3
# ==============================================================================
WAVE131_ARM_TOKENS: int = 330_000_000
WAVE131_ARM_SHARDS: int = 7
WAVE131_COOLDOWN_FRAC: float = 0.65
WAVE131_SPARSE_WD: float = 0.001
WAVE131_VALID_MODES: tuple[str, ...] = ("arms", "single")
WAVE131_VALID_ARMS: tuple[str, ...] = ("F1", "F2")


@dataclass(frozen=True)
class Wave131ArmPlan:
    """Declarative specification for one Wave 131 arm (`<= 8` fields, Rule 2 & Rule 3)."""

    arm_id: str
    run_key: str
    num_layers: int
    target_tokens: int
    num_shards: int
    case_insensitive_sparse: bool
    separate_group_grad_clip: bool


def resolve_wave131_arm_configs(arm_id: str) -> tuple[Wave131ArmPlan, Wave130Anvil2Spec, Wave130CalibSpec, Wave131VariantSpec]:
    """Resolve `(arm_plan, anvil_spec, calib_spec, var_spec)` for `F1` or `F2` (`1` arg <= 8)."""
    aid = str(arm_id).upper()
    anv = Wave130Anvil2Spec(muon_variant="anvil2")
    cal = Wave130CalibSpec(sparse_bypass_mode="x0_only", sparse_per_hit_wd=WAVE131_SPARSE_WD, born_floor_mult=1.0, sparse_min_mult=0.0, ema_start_tau=WAVE130_TAIL_EMA_START_TAU)
    if aid == "F1":
        plan = Wave131ArmPlan("F1", "w131_f1_cplm_strat_8l_330m", 8, WAVE131_ARM_TOKENS, WAVE131_ARM_SHARDS, False, False)
    elif aid == "F2":
        plan = Wave131ArmPlan("F2", "w131_f2_cplm_10l_case_330m", 10, WAVE131_ARM_TOKENS, WAVE131_ARM_SHARDS, True, True)
    else:
        raise ValueError(f"Unsupported arm_id={arm_id!r}; expected {WAVE131_VALID_ARMS}")
    var = Wave131VariantSpec(
        enable_cplm=True, d_copy=WAVE131_COPY_DIM, stratified_head_k=WAVE131_STRAT_HEAD_K,
        sampled_slice_tokens=WAVE131_SAMPLED_SLICE_TOKENS, sampled_k=WAVE131_SAMPLED_K,
        case_insensitive_sparse=plan.case_insensitive_sparse, separate_group_grad_clip=plan.separate_group_grad_clip,
    )
    return plan, anv, cal, var


def _make_w131_ns(plan: Wave131ArmPlan, json_out: Path, args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        run_key=plan.run_key, wave_id="W131", plan_id="EXPERIMENT_PLAN_150",
        num_layers=int(plan.num_layers), d_c=512, n_heads=8, mlp_expansion=3.0,
        attn_real_dim=512, attn_complex_heads=4, mlp_real_dim=3072,
        block_q=WAVE128_DEFAULT_BLOCK_Q, block_k=WAVE128_DEFAULT_BLOCK_K,
        vac_scale=0.005, mlp_qt_mode="qt3_all_int8", mtp_skip_tau=0.35,
        readout_kind="flat_homodyne", sampled_neg_k=WAVE131_SAMPLED_K, full_vocab_tau=0.70,
        packing_mode="eos_best_fit", sparse_rows=int(args.sparse_rows),
        sparse_lr=0.15, sparse_out_lambda_init=0.05, num_ve_banks=8, rope_base=4096.0,
        window_stages=WAVE110_DEFAULT_WINDOW_STAGES, mtp_weight=WAVE128_DEFAULT_MTP_WEIGHT,
        muon_lr=0.015, adam_lr=0.00045, muon_wd=WAVE128_DEFAULT_MUON_WD,
        wsd_cooldown_frac=WAVE131_COOLDOWN_FRAC, min_lr_ratio=WAVE128_DEFAULT_MIN_LR_RATIO,
        decay_shape="linear", lr_scale_mode="coupled", batch_stages=WAVE128_DEFAULT_BATCH_STAGES,
        emeans_refresh_tau=0.0, base_micro_batch=2, target_tokens=int(plan.target_tokens),
        num_shards=int(plan.num_shards), eval_every_tokens=100_000_000,
        save_every_tokens=0, resume_ckpt=None, log_every=int(args.log_every), smoke_steps=int(args.smoke_steps),
        ckpt_dir=Path("/tmp/w131_ckpts"), json_out=json_out,
    )


def _eval_rep64k_w131_jax(
    params: dict[str, Any], sparse_table: Any, base_fn: Any, cfg_specs: tuple[Any, Wave130CalibSpec], eval_pack: tuple[Any, Any]
) -> dict[str, float]:
    """Evaluate exact blended Rep64K CE & Top-1 reusing compiled `baseline_fn` (`5` args)."""
    cfg, calib_spec = cfg_specs
    hw = prepare_wave131_step_weights(params, None, cfg, calib_spec, eval_mode=True)
    x_np, y_np = np.asarray(eval_pack[0], dtype=np.int32), np.asarray(eval_pack[1], dtype=np.int32)
    nll_s, hit_s, tok_s = 0.0, 0, 0
    for off in range(0, int(x_np.shape[0]), 4):
        xb, yb = jnp.asarray(x_np[off : off + 4]), jnp.asarray(y_np[off : off + 4])
        nc, hc = base_fn(hw, sparse_table, None, xb, yb)
        nll_s += float(nc)
        hit_s += int(hc)
        tok_s += int(xb.shape[0]) * int(xb.shape[1])
    ce = nll_s / float(max(1, tok_s))
    return {"val_ce": ce, "val_ppl": float(pow(math.e, min(20.0, ce))), "val_top1": 100.0 * float(hit_s) / float(max(1, tok_s))}


def run_wave131_arm(
    plan: Wave131ArmPlan,
    specs: tuple[Wave130Anvil2Spec, Wave130CalibSpec, Wave131VariantSpec],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Execute one Wave 131 arm (`F1` or `F2`) with GradNorm ratio, 5-bucket/$R_{\\text{PR}}$ autopsy, & Official `10.49M` (`3` args)."""
    anvil_spec, calib_spec, var_spec = specs
    ns = _make_w131_ns(plan, args.out_dir / f"{plan.run_key}.json", args)
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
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

    case_lut_np, n_case_mapped = (
        build_gpt2_case_canonical_lut(int(w109_eval.readout_cfg.vocab_pad), int(w109_eval.readout_cfg.vocab_size))
        if bool(var_spec.case_insensitive_sparse)
        else (None, 0)
    )
    case_lut_dev = jnp.asarray(case_lut_np, dtype=jnp.int32) if (case_lut_np is not None and HAS_JAX) else None

    params = init_wave131_jax_params(w128_eval, var_spec, seed=WAVE109_DEFAULT_SEED)
    sparse_table = init_wave128_sparse_table(w128_eval)
    p_info = count_wave109_parameter_breakdown(params, None)
    sp_params = int(w128_eval.sparse_rows) * 2 * int(ns.d_c)
    opt_state, opt_meta = build_wave131_jax_train_state(params, w128_eval, lr_spec, anvil_spec, calib_spec, muon_wd=float(ns.muon_wd))

    ema_start_tok = int(round(float(calib_spec.ema_start_tau) * float(ns.target_tokens)))
    ema_off = Wave109AsyncManifoldCPUEmaOffloader(horizon_tokens=WAVE109_EMA_HORIZON_TOKENS, async_enabled=True)
    tail_ema_seeded = False

    if (not DEFAULT_FINEWEB_VAL_PATH.exists()) or DEFAULT_FINEWEB_VAL_PATH.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    eval_pack = load_rep64k_or_synthetic_pack(REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=w109_eval.readout_cfg.vocab_size, val_shard_path=DEFAULT_FINEWEB_VAL_PATH)
    fin_win, fin_pat = resolve_wave109_window_stage(1.0, sched_cfg, 256, "3:1")
    fin_c = _build_w128_cfg(ns, (False, 2, 2048, fin_win, fin_pat), 0.0)
    base_eval_fn, carry_eval_fn, init_carry_fn = make_wave131_tpu_eval_fns(fin_c, calib_spec, var_spec, case_lut_np)
    step0_metrics = run_step0_zero_peek_eval(lambda: _eval_rep64k_w131_jax(params, sparse_table, base_eval_fn, (fin_c, calib_spec), eval_pack))

    shard_paths = ensure_wave109_fineweb_shards_cached(max_shards=int(ns.num_shards))
    streamer = EOSBestFitMultiShardStreamer(shard_paths=shard_paths)

    intent = ExperimentIntentSpec(
        run_key=ns.run_key, wave_id="W131", plan_id="EXPERIMENT_PLAN_150", task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 131 {plan.arm_id}: {plan.num_layers}L ANVIL2 x0_only + CPLM(d=64) + StratHT(H=1024) case={plan.case_insensitive_sparse}({n_case_mapped}) sepclip={plan.separate_group_grad_clip}",
        architecture_summary=f"Wave131[{plan.num_layers}L,dc=512,NoWY,CPLM+StratHT,case={int(plan.case_insensitive_sparse)},sepclip={int(plan.separate_group_grad_clip)}]",
        hardware_budget=f"{dk} ({peak_tf:.0f} TF)", batch_size=32, seq_len=2048,
        total_steps=max(1, int(ns.target_tokens) // 32_768), target_tokens_M=round(float(ns.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"] + sp_params) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=512, num_layers=int(plan.num_layers), schedule="w131_linear_cd65",
    )
    logger = StandardizedExperimentLogger(intent)
    print(format_intent_header_block(intent), end="", flush=True)
    logger.log_eval(0, {**step0_metrics, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek_verified": True})

    compiled_cache: dict[tuple[Any, ...], Any] = {}
    prefetcher: AsyncDeviceBatchPrefetcher | None = None
    active_shape: tuple[int, int, int] | None = None
    step, tokens_seen, steps_ran = 0, 0, 0
    next_ema_tok = max(ema_start_tok, WAVE130_TAIL_EMA_UPDATE_TOKENS)
    next_eval_tok = int(ns.eval_every_tokens)
    eval_history, step_tps_window, grad_ratios, peak_hbm_gib = [], [], [], 0.0
    final_nz_frac = 0.0
    t_run_start = time.perf_counter()
    t_win_start, win_tokens, win_excl_s = t_run_start, 0, 0.0
    rng_key = jax.random.PRNGKey(WAVE109_DEFAULT_SEED + 131)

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
                compiled_cache[bkt_key] = make_wave131_jax_train_step(
                    _build_w128_cfg(ns, (False, mb, seq_t, win_cur, pat_cur), float(ns.mtp_weight)),
                    calib_spec, var_spec, opt_meta, step_flags=(enable_mtp, use_samp),
                )

            step += 1
            steps_ran += 1
            rng_key, step_key = jax.random.split(rng_key)
            sched_args = (jnp.array(lr_eff, dtype=jnp.float32), jnp.asarray(lr_scales_5d, dtype=jnp.float32), jnp.asarray([beta_m, mtp_eff, lr_eff], dtype=jnp.float32), step_key)
            params, sparse_table, opt_state, (loss_arr, nz_arr, gn_es_arr, gn_bb_arr, gn_rat_arr) = compiled_cache[bkt_key](
                params, sparse_table, opt_state, (x_dev, y_dev), sched_args, case_lut_dev
            )
            tokens_seen += step_toks
            if did_compile:
                jax.block_until_ready(loss_arr)
                win_excl_s += time.perf_counter() - t_c0
                peak_hbm_gib = max(peak_hbm_gib, float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / float(1024 ** 3))
                print(f"[W131 Compile] {ns.run_key} bkt={bkt_key} ({time.perf_counter()-t_c0:.1f}s) | hbm={peak_hbm_gib:.2f}GiB | loss={float(loss_arr):.4f}", flush=True)
            else:
                win_tokens += step_toks

            if (not tail_ema_seeded) and tokens_seen >= ema_start_tok:
                ema_off.update(params, tokens_seen=tokens_seen)
                tail_ema_seeded = True
                next_ema_tok = tokens_seen + WAVE130_TAIL_EMA_UPDATE_TOKENS
                print(f"[W131 Tail-EMA Seeded @ {tokens_seen/1e6:.2f}M] {ns.run_key} (tau={prog:.3f})", flush=True)
            elif tail_ema_seeded and (tokens_seen >= next_ema_tok or tokens_seen >= int(ns.target_tokens)):
                ema_off.update(params, tokens_seen=tokens_seen)
                while next_ema_tok <= tokens_seen:
                    next_ema_tok += WAVE130_TAIL_EMA_UPDATE_TOKENS

            if step % int(ns.log_every) == 0 or tokens_seen >= int(ns.target_tokens) or (int(ns.smoke_steps) > 0 and steps_ran == int(ns.smoke_steps)):
                loss_f, beta_eff, gam_m = _pack_w128_step_scalars(loss_arr, params, w109_eval)
                final_nz_frac, gn_es_f, gn_bb_f, gn_r_f = float(nz_arr), float(gn_es_arr), float(gn_bb_arr), float(gn_rat_arr)
                grad_ratios.append({"step": step, "tokens_M": round(tokens_seen / 1.0e6, 2), "gn_embed_sparse": round(gn_es_f, 4), "gn_backbone": round(gn_bb_f, 4), "ratio": round(gn_r_f, 3)})
                now_t = time.perf_counter()
                tps_w = float(win_tokens) / max(1.0e-3, (now_t - t_win_start) - win_excl_s)
                step_tps_window.append(tps_w)
                if len(step_tps_window) > 16:
                    step_tps_window.pop(0)
                t_win_start, win_tokens, win_excl_s = now_t, 0, 0.0
                print(
                    f"step={step:5d} tok={tokens_seen:10d} B={step_toks//1024:3d}K tau={prog:.3f} lr_m={lr_eff:.4f} "
                    f"mtp={int(enable_mtp)} samp={int(use_samp)} nz={final_nz_frac:.3f} gn_es/bb={gn_es_f:.2f}/{gn_bb_f:.2f}({gn_r_f:.2f}x) "
                    f"loss={loss_f:.4f} beta={beta_eff:.2f} gam={gam_m:.4f} tps={tps_w:.0f} skip={int(opt_state['skipped_steps'])}",
                    flush=True,
                )
                logger.log_step(step, loss_f, tps_w, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

            if tokens_seen >= next_eval_tok and tokens_seen < int(ns.target_tokens):
                t_e0 = time.perf_counter()
                ev = _eval_rep64k_w131_jax(params, sparse_table, base_eval_fn, (fin_c, calib_spec), eval_pack)
                sp_rms_e = probe_wave129_sparse_table_rms(sparse_table)
                win_excl_s += time.perf_counter() - t_e0
                eval_history.append({"step": step, "tokens_seen": tokens_seen, **ev, "table_rms": round(sp_rms_e, 6)})
                logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
                print(f"[W131 Eval @ step {step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} Top1={ev['val_top1']:.2f}% sp_rms={sp_rms_e:.5f}", flush=True)
                while next_eval_tok <= tokens_seen:
                    next_eval_tok += int(ns.eval_every_tokens)
    finally:
        if prefetcher is not None:
            prefetcher.close()

    train_wall_s = time.perf_counter() - t_run_start
    skipped_nan = int(opt_state["skipped_steps"])
    compiled_cache.clear()
    del opt_state
    gc.collect()
    if HAS_JAX:
        jax.clear_caches()

    if not tail_ema_seeded:
        ema_off.update(params, tokens_seen=tokens_seen)
    ema_off.wait_pending()
    ema_params = retract_wave126_real_stiefel_ema(ema_off.export_params())
    ema_off.close()
    final_sp_rms = probe_wave129_sparse_table_rms(sparse_table)
    raw_final = _eval_rep64k_w131_jax(params, sparse_table, base_eval_fn, (fin_c, calib_spec), eval_pack)
    ema_final = _eval_rep64k_w131_jax(ema_params, sparse_table, base_eval_fn, (fin_c, calib_spec), eval_pack)
    del params
    gc.collect()

    autopsy = run_wave131_5bucket_and_pr_autopsy(ema_params, sparse_table, fin_c, (calib_spec, var_spec), eval_pack, case_lut_np)
    print(
        f"[W131 Autopsy] {ns.run_key} | CE={autopsy['val_ce_t1']:.4f} (vocab_only={autopsy['vocab_only_ce']:.4f}, CPLM={autopsy['cplm_ce_gain_mnats']:+.1f}m) "
        f"| Top1={autopsy['top1_pct']:.2f}% Top5={autopsy['top5_pct']:.2f}% (Top5-Top1={autopsy['top5_minus_top1_pct']:.2f}%) | R_PR={autopsy['hidden_r_pr']:.1f} "
        f"| g_t={autopsy['mean_g_t']:.4f}(max={autopsy['max_g_t']:.3f}) in_ctx={autopsy['in_ctx_pct']:.1f}% hit_save={autopsy['copy_hit_nll_savings']:+.4f}",
        flush=True,
    )

    off_base, off_carry = None, None
    if int(args.smoke_steps) <= 0:
        hw_ema = prepare_wave131_step_weights(ema_params, None, fin_c, calib_spec, eval_mode=True)
        eval_st = (hw_ema, sparse_table, None)
        v_valid = int(w109_eval.readout_cfg.vocab_size)
        off_base = evaluate_wave128_official_10m_tpu(base_eval_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), 4, 2048), v_valid, "baseline")
        print(f"[W131 TPU Cert] {ns.run_key} Off10M[baseline]={off_base['ce']:.6f} (PPL={off_base['ppl']:.2f}, Top1={off_base['top1']:.2f}%, {off_base['tok_per_s']:.0f} tok/s)", flush=True)
        off_carry = evaluate_wave128_official_10m_tpu(carry_eval_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), 4, 2048), v_valid, "carry_kv", init_carry_fn)
        print(f"[W131 TPU Cert] {ns.run_key} Off10M[carry_kv]={off_carry['ce']:.6f} (PPL={off_carry['ppl']:.2f}, Top1={off_carry['top1']:.2f}%, {off_carry['tok_per_s']:.0f} tok/s)", flush=True)
        del hw_ema, eval_st

    steady_tps = float(np.median(step_tps_window[-8:])) if step_tps_window else 0.0
    f_info = compute_wave128_analytical_flops_per_token(fin_c, 2048, 65_536)
    # Account for exact CPLM FLOPs/tok: 3 * (2*2*d_ri*d_copy + 2*T*d_copy) = +1.57M FLOPs/tok (+0.27%)
    cplm_fb = 3.0 * (4.0 * 1024.0 * float(var_spec.d_copy) + 2.0 * 2048.0 * float(var_spec.d_copy))
    f_tok = float(f_info["model_flops_per_tok"]) + cplm_fb
    ef_tot = f_tok * float(tokens_seen) / 1.0e18
    mfu_pct = 100.0 * (steady_tps * f_tok / 1.0e12) / peak_tf
    rat_vals = [r["ratio"] for r in grad_ratios]
    gn_summary = {
        "median_ratio": round(float(np.median(rat_vals)), 3) if rat_vals else 0.0,
        "p90_ratio": round(float(np.percentile(rat_vals, 90)), 3) if rat_vals else 0.0,
        "max_ratio": round(float(max(rat_vals)), 3) if rat_vals else 0.0,
        "samples": grad_ratios[-12:],
    }
    logger.log_eval(step, {**ema_final, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k", "tok_per_s": steady_tps})
    res = {
        "run_key": ns.run_key, "arm_id": plan.arm_id, "wave": "W131", "device_kind": dk,
        "arm_plan": asdict(plan), "anvil_spec": asdict(anvil_spec), "calib_spec": asdict(calib_spec), "variant_spec": asdict(var_spec),
        "case_canon_mapped_tokens": int(n_case_mapped),
        "params_breakdown": {**p_info, "sparse_table_params": sp_params},
        "flops_breakdown": {**f_info, "cplm_fb_flops_per_tok": round(cplm_fb, 1), "total_flops_per_tok": round(f_tok, 1)},
        "model_flops_per_tok": round(f_tok, 1), "total_ef": round(ef_tot, 4),
        "tokens_seen": int(tokens_seen), "steps": int(step), "skipped_nan_steps": skipped_nan,
        "train_wall_s": round(train_wall_s, 2), "total_wall_s": round(time.perf_counter() - t_run_start, 2),
        "steady_tok_per_s": round(steady_tps, 2), "model_mfu_pct": round(mfu_pct, 3), "peak_hbm_gib": round(peak_hbm_gib, 3),
        "final_nonzero_upd_frac": round(final_nz_frac, 5), "final_sparse_table_rms": round(final_sp_rms, 6),
        "grad_norm_ratio_summary": gn_summary,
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
    del sparse_table, ema_params, base_eval_fn, carry_eval_fn
    gc.collect()
    if HAS_JAX:
        jax.clear_caches()
    print(f"[W131 DONE] {ns.run_key} ({plan.arm_id}) ema={ema_final['val_ce']:.4f} EF={ef_tot:.4f} wall={train_wall_s/60:.1f}m", flush=True)
    return res


def main() -> None:
    """CLI entrypoint for Wave 131 Arms F1 (8L CPLM+StratHT) & F2 (10L+CaseCanon+SepClip)."""
    ap = argparse.ArgumentParser(description="Wave 131 CPLM + Stratified-HT TPU Runner")
    ap.add_argument("--mode", type=str, default="arms", choices=WAVE131_VALID_MODES)
    ap.add_argument("--arm", type=str, default="F1", choices=WAVE131_VALID_ARMS)
    ap.add_argument("--sparse-rows", type=int, default=10_000_000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--max-eval-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/w131_logs"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    arm_seq = (args.arm,) if args.mode == "single" else ("F1", "F2")
    results: list[dict[str, Any]] = []
    for aid in arm_seq:
        plan, anv, cal, var = resolve_wave131_arm_configs(aid)
        results.append(run_wave131_arm(plan, (anv, cal, var), args))
    (args.out_dir / f"w131_{args.mode}_summary.json").write_text(
        json.dumps({"mode": args.mode, "arms": [r["run_key"] for r in results], "results": results}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
