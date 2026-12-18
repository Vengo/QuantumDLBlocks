#!/usr/bin/env python3
"""Wave 123 TPU Ablation Runner: Real-Quadrature `O(2 d_c)` Stiefel MLP & Zero-FLOP `BigramPhaseLift`.

When to Use This Script:
- Execute the 4-arm Wave 123 (`EXPERIMENT_PLAN_142.md`) `500M`-token ablation sweep on `8L x 1024 (mlp=3.0)`
  with strict zero-data-peek Step 0, round-robin zero-overlap streaming, cached runtime-arg eval JIT (zero
  host-RAM leak), and post-loop cache/optimizer cleanup prior to `ema_final.pt` export:
  - `A0` (`w123_a0_8l1024_ctrl_500m`): Complex `QuadKerr`, `4` VE banks, `0` bigram buckets (control)
  - `A1` (`w123_a1_8l1024_realmlp_isoparam_500m`): Real-quadrature `O(2 d_c)` MLP (`d_hid=3072`, iso-param, `~0.68x` FLOPs)
  - `A2` (`w123_a2_8l1024_realmlp_isoflop_500m`): Real-quadrature `O(2 d_c)` MLP (`d_hid=6144`, iso-FLOP, `2x` MLP params)
  - `A3` (`w123_a3_8l1024_sparse_bigram_500m`): Complex `QuadKerr` + `BigramPhaseLift` (`262144 x 256`) + `8` VE banks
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
from qdlblocks_jax.wave109_pallas_model import count_wave109_parameter_breakdown  # noqa: E402
from qdlblocks_jax.wave109_schedules import (  # noqa: E402
    WAVE109_KCAP_STRIDE,
    Wave109ScheduleConfig,
    ensure_wave109_fineweb_shards_cached,
    evict_stale_compiled_buckets,
    load_wave109_resume_bundle,
    pack_step_scalars_jax,
    parse_window_stages,
    resolve_wave109_num_shards,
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
from qdlblocks_jax.wave114_speed_model import WAVE114_VALID_GATE_MODES, Wave114JaxModelConfig  # noqa: E402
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
from qdlblocks_jax.wave123_quadrature_and_sparse import (  # noqa: E402
    WAVE123_DEFAULT_BIGRAM_BUCKETS,
    WAVE123_DEFAULT_BIGRAM_PHASES,
    WAVE123_DEFAULT_MLP_MODE,
    WAVE123_VALID_MLP_MODES,
    Wave123JaxModelConfig,
    build_wave123_jax_train_state,
    compute_wave123_analytical_flops_per_token,
    init_wave123_aux_state,
    init_wave123_jax_params,
    make_wave123_jax_train_step,
    prepare_wave123_step_weights,
    retract_wave123_real_stiefel_ema,
    save_wave123_checkpoint_as_torch_pt,
    wave123_forward_loss_from_hoisted,
)
from scripts.run_wave103_jax_pallas_scaling import REP64K_CANONICAL_SEQ_LEN  # noqa: E402
from scripts.run_wave106_jax_scaling import _sample_micro_batch_np  # noqa: E402
from scripts.run_wave109_scaling import (  # noqa: E402
    WAVE109_DEFAULT_SEED,
    WAVE109_TPU_V5E1_BF16_TFLOPS,
    WAVE109_TPU_V6E1_BF16_TFLOPS,
)
from scripts.run_wave110_v6e1_ablations import (  # noqa: E402
    WAVE110_DEFAULT_MLP_EXPANSION,
    WAVE110_DEFAULT_SAVE_EVERY_TOKENS,
    WAVE110_DEFAULT_WINDOW_STAGES,
    _build_w110_base_cfg,
    _build_w110_spec,
    _format_milestone_tag,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_142.md Section 3
# ==============================================================================
WAVE123_DEFAULT_NUM_VE_BANKS: int = 4
WAVE123_DEFAULT_SKIP_MODE: str = "su2_cayley"
WAVE123_DEFAULT_MTP_WEIGHT: float = 0.20
WAVE123_DEFAULT_MTP_DECAY_MODE: str = "linear_cooldown"
WAVE123_VALID_MTP_DECAY_MODES: tuple[str, ...] = ("linear_cooldown", "constant")
WAVE123_DEFAULT_EMEANS_REFRESH_TAU: float = 0.25
WAVE123_DEFAULT_WY_MODE: str = "damped"
WAVE123_DEFAULT_MUON_LR: float = 0.01
WAVE123_DEFAULT_ADAM_LR: float = 0.0003
WAVE123_DEFAULT_MUON_WD: float = 0.01
_W123_EVAL_FN_CACHE: dict[tuple[Any, ...], Any] = {}


def compute_wave123_mtp_weight(
    base_mtp_weight: float,
    tokens_seen: int,
    target_tokens: int,
    cooldown_frac: float,
    decay_mode: str,
) -> float:
    """Compute dynamic `t+2` MTP weight (`linear_cooldown` decays `base -> 0.0` during WSD cooldown)."""
    base_w = float(base_mtp_weight)
    if base_w <= 0.0 or str(decay_mode) == "constant":
        return base_w
    prog = float(tokens_seen) / float(max(1, int(target_tokens)))
    cd_frac = max(1.0e-9, float(cooldown_frac))
    cd_start = 1.0 - cd_frac
    if prog <= cd_start:
        return base_w
    return base_w * max(0.0, min(1.0, (1.0 - prog) / cd_frac))


def _build_w123_cfg(
    args: argparse.Namespace,
    runtime_tuple: tuple[bool, int, int, int, str],
    mtp_weight: float,
) -> Wave123JaxModelConfig:
    """Build nested `Wave123JaxModelConfig` honoring `--mlp-mode`, `--bigram-buckets`, & `--num-ve-banks`."""
    spec = _build_w110_spec(args)
    w109_c = _build_w110_base_cfg(spec, runtime_tuple, float(args.mlp_expansion))
    if int(args.bipartite_mat_dim) > 0:
        w109_c = replace(w109_c, bipartite_mat_dim=int(args.bipartite_mat_dim))
    if int(args.num_ve_banks) > 0:
        w109_c = replace(w109_c, num_ve_banks=int(args.num_ve_banks))
    w110_c = Wave110JaxModelConfig(
        base=w109_c,
        skip_mode=str(args.skip_mode),
        mtp_weight=float(mtp_weight),
        emeans_refresh_tau=float(args.emeans_refresh_tau),
    )
    w112_c = Wave112JaxModelConfig(base=w110_c, entangler_mode=str(args.entangler_mode), wy_mode=str(args.wy_mode))
    w114_c = Wave114JaxModelConfig(base=w112_c, gate_mode=str(args.gate_mode))
    return Wave123JaxModelConfig(
        base=w114_c,
        mlp_mode=str(args.mlp_mode),
        bigram_buckets=int(args.bigram_buckets),
        bigram_phases=int(args.bigram_phases),
    )


def _get_cached_w123_eval_fn(cfg: Wave123JaxModelConfig) -> Any:
    """Return a cached JIT Wave 123 eval step taking `(hw, aux_state, xm, ym)` as runtime args."""
    w109_c = cfg.base.base.base.base
    key = (
        int(w109_c.num_layers),
        int(w109_c.d_c),
        int(w109_c.n_heads),
        int(w109_c.num_ve_banks),
        int(w109_c.attn_cfg.window_size),
        str(w109_c.window_pattern),
        str(cfg.mlp_mode),
        int(cfg.bigram_buckets),
        int(cfg.bigram_phases),
    )
    fn = _W123_EVAL_FN_CACHE.get(key)
    if fn is None:
        if len(_W123_EVAL_FN_CACHE) >= 2:
            _W123_EVAL_FN_CACHE.clear()
        fn = jax.jit(
            lambda hw_arg, aux_arg, xm, ym: wave123_forward_loss_from_hoisted(
                hw_arg, xm, ym, cfg, aux_state=aux_arg, eval_mode=True, return_aux=False
            )
        )
        _W123_EVAL_FN_CACHE[key] = fn
    return fn


def _eval_rep64k_w123_jax(
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave123JaxModelConfig,
    eval_pack: tuple[torch.Tensor, torch.Tensor],
) -> dict[str, float]:
    """Evaluate stratified `Rep64K` Val CE & PPL using runtime-arg cached Wave 123 eval JIT."""
    hw = prepare_wave123_step_weights(params, aux_state, cfg, eval_mode=True)
    x_all, y_all = eval_pack
    n_seq, bsz, losses = int(x_all.shape[0]), 2, []
    eval_fn = _get_cached_w123_eval_fn(cfg)
    for i in range(0, n_seq, bsz):
        xm = jnp.asarray(x_all[i : i + bsz].numpy(), dtype=jnp.int32)
        ym = jnp.asarray(y_all[i : i + bsz].numpy(), dtype=jnp.int32)
        losses.append(float(eval_fn(hw, aux_state, xm, ym)))
    del hw
    ce = float(np.mean(losses))
    return {"val_ce": ce, "val_ppl": float(pow(math.e, min(ce, 20.0)))}


def run_wave123_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute one Wave 123 training run with zero-peek Step 0, round-robin streaming, & clean EMA export."""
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
        decay_shape=str(args.decay_shape),
        lr_scale_mode=str(args.lr_scale_mode),
        batch_stages=parse_wave116_batch_stages(str(args.batch_stages)),
    )
    init_win, init_pat = resolve_wave109_window_stage(0.0, sched_cfg, 256, "3:1")
    w123_eval = _build_w123_cfg(args, (False, 2, 2048, init_win, init_pat), float(args.mtp_weight))
    w109_eval = w123_eval.base.base.base.base
    opt_cfg = Wave109JaxOptimConfig(muon_lr=float(args.muon_lr), adam_lr=float(args.adam_lr), muon_wd=float(args.muon_wd))
    params = init_wave123_jax_params(w123_eval, seed=WAVE109_DEFAULT_SEED)
    aux_state = init_wave123_aux_state(w123_eval)
    p_info = count_wave109_parameter_breakdown(params, aux_state)
    opt_state, opt_meta = build_wave123_jax_train_state(params, w123_eval, opt_cfg)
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
    step0_metrics = run_step0_zero_peek_eval(lambda: _eval_rep64k_w123_jax(params, aux_state, w123_eval, eval_pack))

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
        print(f"[W123 RESUME] Loaded {spec.resume_ckpt} at step={step} tok={tokens_seen}", flush=True)
    else:
        ema_off.update(params, tokens_seen=0)

    intent = ExperimentIntentSpec(
        run_key=spec.run_key,
        wave_id=str(args.wave_id),
        plan_id=str(args.plan_id),
        task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 123 {spec.num_layers}Lx{spec.d_c} mlp={args.mlp_mode} bi={args.bigram_buckets} ve={args.num_ve_banks}",
        architecture_summary=f"Wave123PallasBorn[{spec.num_layers}L,dc={spec.d_c},mlp={args.mlp_mode},bi={args.bigram_buckets},ve={args.num_ve_banks}]",
        hardware_budget=f"{dk} ({peak_tf:.0f} TF)",
        batch_size=32,
        seq_len=2048,
        total_steps=max(1, spec.target_tokens // 65_536),
        target_tokens_M=round(float(spec.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"]) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=int(spec.d_c),
        num_layers=int(spec.num_layers),
        schedule="w123_wsd_ramp",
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
            mtp_eff = compute_wave123_mtp_weight(
                float(args.mtp_weight), tokens_seen, spec.target_tokens, float(args.wsd_cooldown_frac), str(args.mtp_decay_mode)
            )
            did_compile = bkt_key not in compiled_cache
            if did_compile:
                t_c0 = time.perf_counter()
                evict_stale_compiled_buckets(compiled_cache, bkt_key)
                cur_c = _build_w123_cfg(args, (False, mb, seq_t, win_cur, pat_cur), float(args.mtp_weight))
                compiled_cache[bkt_key] = make_wave123_jax_train_step(cur_c, opt_meta, k_capture=cap_k)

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
                print(f"[W123 Compile] bkt={bkt_key} ({time.perf_counter()-t_c0:.1f}s) | hbm={peak_hbm_gb:.2f}GB | loss={float(loss_arr):.4f}", flush=True)
            else:
                win_tokens += step_toks

            if want_cap and aux_state is not None:
                tracker.update_from_batch(np.asarray(jax.device_get(xc_cap), dtype=np.float32), y_np[:cap_k], step)
            if (not assigned_1) and aux_state is not None and tokens_seen >= spec.emeans_assign_tokens:
                ema_off.wait_pending()
                params, opt_state, aux_state, a_m = apply_a2s2_emeans_assignment_step(params, opt_state, aux_state, tracker, ema_off)
                assigned_1 = True
                compiled_cache.clear()
                print(f"[W123 e-means ASSIGN-1 @ step {step} tok={tokens_seen}] {json.dumps(a_m)}", flush=True)
            elif assigned_1 and (not refreshed_2) and aux_state is not None and prog >= float(args.emeans_refresh_tau):
                ema_off.wait_pending()
                params, opt_state, aux_state, a_m2 = apply_a2s2_emeans_assignment_step(params, opt_state, aux_state, tracker, ema_off)
                refreshed_2 = True
                compiled_cache.clear()
                print(f"[W123 e-means REFRESH @ step {step} tok={tokens_seen} tau={prog:.3f}] {json.dumps(a_m2)}", flush=True)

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
                cur_eval_c = _build_w123_cfg(args, (False, 2, 2048, win_cur, pat_cur), 0.0)
                ev = _eval_rep64k_w123_jax(params, aux_state, cur_eval_c, eval_pack)
                win_excl_s += time.perf_counter() - t_e0
                eval_history.append({"step": step, "tokens_seen": tokens_seen, **ev})
                logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
                print(f"[W123 Eval @ step {step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} PPL={ev['val_ppl']:.2f}", flush=True)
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
                cur_sv_c = _build_w123_cfg(args, (False, 2, 2048, win_cur, pat_cur), 0.0)
                sv_pt = save_wave123_checkpoint_as_torch_pt(
                    retract_wave123_real_stiefel_ema(ema_off.export_params()),
                    cur_sv_c,
                    spec.ckpt_dir / f"{spec.run_key}_tok{m_tag}.pt",
                    aux_state,
                )
                win_excl_s += time.perf_counter() - t_sv0
                print(f"[W123 Save @ step {step} tok={tokens_seen}] resume={resume_path.name} milestone={sv_pt.name}", flush=True)
                while next_save_tok <= tokens_seen:
                    next_save_tok += save_every
    finally:
        if prefetcher is not None:
            prefetcher.close()

    skipped_nan_steps = int(opt_state["skipped_steps"])
    compiled_cache.clear()
    _W123_EVAL_FN_CACHE.clear()
    del opt_state
    gc.collect()
    if HAS_JAX:
        jax.clear_caches()

    fin_win, fin_pat = resolve_wave109_window_stage(1.0, sched_cfg, 256, "3:1")
    fin_eval_c = _build_w123_cfg(args, (False, 2, 2048, fin_win, fin_pat), 0.0)
    ema_off.wait_pending()
    ema_params = retract_wave123_real_stiefel_ema(ema_off.export_params())
    ema_off.close()
    spec.ckpt_dir.mkdir(parents=True, exist_ok=True)
    ema_ckpt = save_wave123_checkpoint_as_torch_pt(ema_params, fin_eval_c, spec.ckpt_dir / f"{spec.run_key}_ema_final.pt", aux_state)
    raw_final = _eval_rep64k_w123_jax(params, aux_state, fin_eval_c, eval_pack)
    ema_final = _eval_rep64k_w123_jax(ema_params, aux_state, fin_eval_c, eval_pack)
    iso_raw = compute_manifold_orthogonality_errors(params)
    iso_ema = compute_manifold_orthogonality_errors(ema_params)
    steady_tps = float(np.median(step_tps_window[-8:])) if step_tps_window else 0.0
    fl_fin = compute_wave123_analytical_flops_per_token(fin_eval_c, 2048, 65_536)
    f_tok = float(fl_fin["model_flops_per_tok"])
    mfu_pct = 100.0 * (steady_tps * f_tok / 1.0e12) / peak_tf

    logger.log_eval(step, {**ema_final, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k", "tok_per_s": steady_tps})
    res = {
        "run_key": spec.run_key,
        "wave": str(args.wave_id),
        "device_kind": dk,
        "mlp_mode": str(args.mlp_mode),
        "bigram_buckets": int(args.bigram_buckets),
        "bigram_phases": int(args.bigram_phases),
        "num_ve_banks": int(args.num_ve_banks),
        "skip_mode": str(args.skip_mode),
        "entangler_mode": str(args.entangler_mode),
        "wy_mode": str(args.wy_mode),
        "gate_mode": str(args.gate_mode),
        "base_micro_batch": int(spec.base_micro_batch),
        "mlp_expansion": float(args.mlp_expansion),
        "wsd_cooldown_frac": float(args.wsd_cooldown_frac),
        "decay_shape": str(w116_sched_cfg.decay_shape),
        "params_breakdown": p_info,
        "model_flops_per_tok": round(f_tok, 1),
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
        "eval_history": eval_history,
        "completed": True,
        "run_state": "COMPLETED",
    }
    logger.finalize(extra_summary=res)
    spec.json_out.parent.mkdir(parents=True, exist_ok=True)
    spec.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[W123 DONE] {spec.run_key} raw={raw_final['val_ce']:.4f} ema={ema_final['val_ce']:.4f} tps={steady_tps:.1f} mfu={mfu_pct:.2f}%", flush=True)
    return res


def main() -> None:
    """CLI entrypoint for Wave 123 real-quadrature MLP & sparse-table TPU ablations."""
    ap = argparse.ArgumentParser(description="Wave 123 Real-Quadrature MLP & Sparse-Table TPU Ablation Runner")
    ap.add_argument("--run-key", type=str, required=True)
    ap.add_argument("--wave-id", type=str, default="W123")
    ap.add_argument("--plan-id", type=str, default="EXPERIMENT_PLAN_142")
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--d-c", type=int, default=1024)
    ap.add_argument("--n-heads", type=int, default=16)
    ap.add_argument("--mlp-expansion", type=float, default=3.0)
    ap.add_argument("--mlp-mode", type=str, default=WAVE123_DEFAULT_MLP_MODE, choices=WAVE123_VALID_MLP_MODES)
    ap.add_argument("--bigram-buckets", type=int, default=WAVE123_DEFAULT_BIGRAM_BUCKETS)
    ap.add_argument("--bigram-phases", type=int, default=WAVE123_DEFAULT_BIGRAM_PHASES)
    ap.add_argument("--num-ve-banks", type=int, default=WAVE123_DEFAULT_NUM_VE_BANKS)
    ap.add_argument("--rope-base", type=float, default=4096.0)
    ap.add_argument("--window-stages", type=str, default=WAVE110_DEFAULT_WINDOW_STAGES)
    ap.add_argument("--skip-mode", type=str, default=WAVE123_DEFAULT_SKIP_MODE, choices=("additive", "su2_cayley"))
    ap.add_argument("--entangler-mode", type=str, default="none", choices=WAVE112_VALID_ENTANGLER_MODES)
    ap.add_argument("--bipartite-mat-dim", type=int, default=0)
    ap.add_argument("--wy-mode", type=str, default=WAVE123_DEFAULT_WY_MODE, choices=WAVE112_VALID_WY_MODES)
    ap.add_argument("--gate-mode", type=str, default="damped", choices=WAVE114_VALID_GATE_MODES)
    ap.add_argument("--mtp-weight", type=float, default=WAVE123_DEFAULT_MTP_WEIGHT)
    ap.add_argument("--mtp-decay-mode", type=str, default=WAVE123_DEFAULT_MTP_DECAY_MODE, choices=WAVE123_VALID_MTP_DECAY_MODES)
    ap.add_argument("--muon-lr", type=float, default=WAVE123_DEFAULT_MUON_LR)
    ap.add_argument("--adam-lr", type=float, default=WAVE123_DEFAULT_ADAM_LR)
    ap.add_argument("--muon-wd", type=float, default=WAVE123_DEFAULT_MUON_WD)
    ap.add_argument("--wsd-cooldown-frac", type=float, default=0.65)
    ap.add_argument("--decay-shape", type=str, default=WAVE116_DEFAULT_DECAY_SHAPE, choices=WAVE116_VALID_DECAY_SHAPES)
    ap.add_argument("--lr-scale-mode", type=str, default=WAVE116_DEFAULT_LR_SCALE_MODE, choices=WAVE116_VALID_LR_SCALE_MODES)
    ap.add_argument("--batch-stages", type=str, default="")
    ap.add_argument("--emeans-refresh-tau", type=float, default=WAVE123_DEFAULT_EMEANS_REFRESH_TAU)
    ap.add_argument("--base-micro-batch", type=int, default=2)
    ap.add_argument("--target-tokens", type=int, default=500_000_000)
    ap.add_argument("--num-shards", type=int, default=10)
    ap.add_argument("--eval-every-tokens", type=int, default=100_000_000)
    ap.add_argument("--save-every-tokens", type=int, default=WAVE110_DEFAULT_SAVE_EVERY_TOKENS)
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/content/w123_ckpts"))
    ap.add_argument("--json-out", "--out-json", dest="json_out", type=Path, required=True)
    args = ap.parse_args()
    run_wave123_training(args)


if __name__ == "__main__":
    main()
