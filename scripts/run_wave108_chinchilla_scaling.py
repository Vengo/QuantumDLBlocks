#!/usr/bin/env python3
"""Wave 108 JAX/Pallas Runner: Fused `A2+S2` + Async Prefetch + Chinchilla Cosine/WSD Scaling across 5 Model Sizes.

When to Use This Script:
- Execute Wave 108 Stage-1 (`5`-arm Chinchilla Cosine `1×/2×/4×` vs WSD schedule ablation on `12L×512`)
  and Stage-2 (`5`-scale × `3`-compute-budget Quantum Chinchilla Iso-FLOP scaling law runs) on Colab
  TPU `v5e-1` or `v6e-1`.

Why It Was Built & Provenance (`Wave 108` / `EXPERIMENT_PLAN_128.md` / Rule 6):
- Composes Wave 107's Riemannian `StiefelMuon` (`44` unitary/Stiefel slices, `NS-2`, `grad_clip=1.0`,
  `isfinite` rollback, `Wave107ManifoldCPUEmaOffloader`) with Wave 108's single-sort batched `A2+S2`
  readout, `AsyncDeviceBatchPrefetcher`, adaptive `d_tail = d_c`, and Chinchilla schedules.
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

import numpy as np
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, Wave103BornAttnConfig  # noqa: E402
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
from qdlblocks.benchmarks.speedrun_adapters import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    load_rep64k_or_synthetic_pack,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import (  # noqa: E402
    W83C_MIN_VAL_SHARD_BYTES,
    _download_single_fineweb_shard,
)
from qdlblocks_jax.wave103_pallas_quantum_gpt import count_wave103_parameter_breakdown  # noqa: E402
from qdlblocks_jax.wave104_emeans_adaptive_povm import (  # noqa: E402
    Wave104EMeansConfig,
    Wave104SphericalEMeansTracker,
)
from qdlblocks_jax.wave104_sharpening_and_model import (  # noqa: E402
    export_wave104_int8_tables,
    load_wave104_int8_tables_,
    quantize_wave104_readout_int8_,
)
from qdlblocks_jax.wave105_a2s2_and_capped_beta import (  # noqa: E402
    WAVE105_A2_CLUSTER_CAP,
    WAVE105_A2_HEAD_VOCAB,
    WAVE105_A2_NUM_CLUSTERS,
)
from qdlblocks_jax.wave105_optax_muon import (  # noqa: E402
    WAVE105_EMA_HORIZON_TOKENS,
    WAVE105_EMA_UPDATE_EVERY_TOKENS,
    apply_a2s2_emeans_assignment_step,
    compute_token_beta_mult,
)
from qdlblocks_jax.wave106_muon_lr_and_a2s2 import (  # noqa: E402
    WAVE106_A2_COINC_FINE_MAX,
    WAVE106_BETA_MAX,
    WAVE106_S2_COINC_ROOT_MAX,
    Wave106JaxModelConfig,
    Wave106JaxOptimConfig,
    Wave106JaxReadoutConfig,
    compute_wave106_analytical_flops_per_token,
    init_wave106_aux_state,
    init_wave106_jax_params,
    resolve_wave106_effective_lrs,
    save_wave106_checkpoint_as_torch_pt,
)
from qdlblocks_jax.wave107_riemannian_stiefel_muon import (  # noqa: E402
    Wave107ManifoldCPUEmaOffloader,
    build_wave107_jax_train_state,
    compute_manifold_orthogonality_errors,
)
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import (  # noqa: E402
    WAVE108_COSINE_MIN_LR_RATIO,
    WAVE108_PREFETCH_QUEUE_DEPTH,
    WAVE108_WSD_MIN_LR_RATIO,
    AsyncDeviceBatchPrefetcher,
    Wave108ScheduleConfig,
    compute_wave108_lr_mult,
    make_wave108_jax_train_step,
    prepare_wave108_step_weights,
    resolve_wave108_bucket_tok_cap,
    resolve_wave108_step_bucket,
    wave108_forward_loss_from_hoisted,
)
from scripts.run_wave103_jax_pallas_scaling import (  # noqa: E402
    REP64K_CANONICAL_SEQ_LEN,
    ensure_official_fineweb_shards_cached,
    resolve_resume_num_shards,
)
from scripts.run_wave106_jax_scaling import (  # noqa: E402
    _extract_scalars,
    _sample_micro_batch_np,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_128.md Section 3
# ==============================================================================
WAVE108_DEFAULT_SEED: int = 1337
WAVE108_TPU_V5E1_BF16_TFLOPS: float = 197.0
WAVE108_TPU_V6E1_BF16_TFLOPS: float = 918.0


@dataclass(frozen=True)
class Wave108RunSpec:
    """Frozen CLI specification for a Wave 108 Chinchilla scaling run."""

    run_key: str
    num_layers: int
    d_c: int
    n_heads: int
    tail_dim: int
    base_micro_batch: int
    base_batch_tokens: int
    target_tokens: int
    schedule_mode: str
    cosine_horizon_mult: float
    wsd_cooldown_frac: float
    muon_lr: float
    adam_lr: float
    enable_int8_ste: bool
    int8_ste_start_frac: float
    emeans_assign_tokens: int
    k_capture: int
    eval_every_tokens: int
    log_every: int
    ckpt_dir: Path
    json_out: Path


def _build_w108_cfg(spec: Wave108RunSpec, ste_active: bool, mb_cur: int, seq_cur: int) -> Wave106JaxModelConfig:
    b_cap = resolve_wave108_bucket_tok_cap(mb_cur * seq_cur, WAVE105_A2_NUM_CLUSTERS, min_cap=128)
    return Wave106JaxModelConfig(
        d_c=int(spec.d_c),
        n_heads=int(spec.n_heads),
        num_layers=int(spec.num_layers),
        mlp_expansion=4.0,
        max_seq_len=2048,
        bipartite_mat_dim=0,
        ve_num_phases=128,
        num_ve_banks=3,
        bfloat16_weights=True,
        remat_policy="none",
        resid_scale=1.0 / math.sqrt(float(max(1, spec.num_layers))),
        attn_cfg=Wave103BornAttnConfig(window_size=256, block_q=256, block_k=512, use_pallas=True),
        readout_cfg=Wave106JaxReadoutConfig(
            readout_mode="a2_s2",
            d_model_ri=2 * int(spec.d_c),
            vocab_size=50_257,
            vocab_pad=51_200,
            chunk_tokens=4096,
            head_vocab=WAVE105_A2_HEAD_VOCAB,
            num_clusters=WAVE105_A2_NUM_CLUSTERS,
            cluster_cap=WAVE105_A2_CLUSTER_CAP,
            tail_dim=int(spec.tail_dim),
            bucket_tok_cap=int(b_cap),
            beta_max=WAVE106_BETA_MAX,
            coinc_max=WAVE106_S2_COINC_ROOT_MAX,
            coinc_fine_max=WAVE106_A2_COINC_FINE_MAX,
            enable_int8_ste=bool(ste_active),
        ),
    )


def _eval_rep64k_w108_jax(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave106JaxModelConfig, eval_pack: tuple[torch.Tensor, torch.Tensor]
) -> dict[str, float]:
    hw = prepare_wave108_step_weights(params, aux_state, cfg, eval_mode=True)
    x_all, y_all = eval_pack
    n_seq = int(x_all.shape[0])
    bsz = 2
    losses: list[float] = []
    eval_fn = jax.jit(lambda xm, ym: wave108_forward_loss_from_hoisted(hw, xm, ym, cfg, aux_state=aux_state, return_aux=False))
    for i in range(0, n_seq, bsz):
        xm = jnp.asarray(x_all[i : i + bsz].numpy(), dtype=jnp.int32)
        ym = jnp.asarray(y_all[i : i + bsz].numpy(), dtype=jnp.int32)
        losses.append(float(eval_fn(xm, ym)))
    ce = float(np.mean(losses))
    return {"val_ce": ce, "val_ppl": float(math.exp(min(ce, 20.0)))}


def parse_args() -> Wave108RunSpec:
    ap = argparse.ArgumentParser(description="Wave 108 Fused A2+S2 Chinchilla Scaling Runner")
    ap.add_argument("--run-key", type=str, required=True)
    ap.add_argument("--num-layers", type=int, default=12)
    ap.add_argument("--d-c", type=int, default=512)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--tail-dim", type=int, default=0, help="0 => d_c (2:1 Stiefel bottleneck)")
    ap.add_argument("--base-micro-batch", type=int, default=4)
    ap.add_argument("--base-batch-tokens", type=int, default=65_536)
    ap.add_argument("--target-tokens", type=int, required=True)
    ap.add_argument("--schedule-mode", type=str, choices=("cosine", "wsd_flat", "wsd_ramp"), default="cosine")
    ap.add_argument("--cosine-horizon-mult", type=float, default=1.0)
    ap.add_argument("--wsd-cooldown-frac", type=float, default=0.20)
    ap.add_argument("--muon-lr", type=float, default=0.01)
    ap.add_argument("--adam-lr", type=float, default=0.0003)
    ap.add_argument("--enable-int8-ste", action="store_true")
    ap.add_argument("--int8-ste-start-frac", type=float, default=0.80)
    ap.add_argument("--emeans-assign-tokens", type=int, default=13_107_200)
    ap.add_argument("--k-capture", type=int, default=2)
    ap.add_argument("--eval-every-tokens", type=int, default=32_768_000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/content/w108_ckpts"))
    ap.add_argument("--json-out", "--out-json", dest="json_out", type=Path, required=True)
    a = ap.parse_args()
    td = int(a.tail_dim) if int(a.tail_dim) > 0 else int(a.d_c)
    return Wave108RunSpec(
        run_key=a.run_key, num_layers=a.num_layers, d_c=a.d_c, n_heads=a.n_heads, tail_dim=td,
        base_micro_batch=a.base_micro_batch, base_batch_tokens=a.base_batch_tokens, target_tokens=a.target_tokens,
        schedule_mode=a.schedule_mode, cosine_horizon_mult=a.cosine_horizon_mult, wsd_cooldown_frac=a.wsd_cooldown_frac,
        muon_lr=a.muon_lr, adam_lr=a.adam_lr, enable_int8_ste=bool(a.enable_int8_ste),
        int8_ste_start_frac=a.int8_ste_start_frac, emeans_assign_tokens=a.emeans_assign_tokens,
        k_capture=a.k_capture, eval_every_tokens=a.eval_every_tokens, log_every=a.log_every,
        ckpt_dir=a.ckpt_dir, json_out=a.json_out,
    )


def run_wave108_training(spec: Wave108RunSpec) -> dict[str, Any]:
    """Run one complete Wave 108 fused-`A2+S2` + async-prefetched Chinchilla run."""
    dk = str(jax.devices()[0].device_kind).lower() if HAS_JAX else "cpu"
    peak_tf = WAVE108_TPU_V6E1_BF16_TFLOPS if ("v6" in dk or "trillium" in dk) else WAVE108_TPU_V5E1_BF16_TFLOPS
    min_lr_r = WAVE108_COSINE_MIN_LR_RATIO if spec.schedule_mode == "cosine" else WAVE108_WSD_MIN_LR_RATIO
    sched_cfg = Wave108ScheduleConfig(
        schedule_mode=spec.schedule_mode,
        cosine_horizon_mult=spec.cosine_horizon_mult,
        wsd_cooldown_frac=spec.wsd_cooldown_frac,
        min_lr_ratio=min_lr_r,
        base_batch_tokens=spec.base_batch_tokens,
        base_micro_batch=spec.base_micro_batch,
    )
    cfg_eval = _build_w108_cfg(spec, ste_active=False, mb_cur=2, seq_cur=2048)
    opt_cfg = Wave106JaxOptimConfig(muon_lr=float(spec.muon_lr), adam_lr=float(spec.adam_lr))
    lrs = resolve_wave106_effective_lrs(cfg_eval, opt_cfg)
    params = init_wave106_jax_params(cfg_eval, seed=WAVE108_DEFAULT_SEED)
    aux_state = init_wave106_aux_state(cfg_eval)
    p_info = count_wave103_parameter_breakdown(params, aux_state)
    opt_state, opt_meta = build_wave107_jax_train_state(params, cfg_eval, opt_cfg)
    ema_off = Wave107ManifoldCPUEmaOffloader(horizon_tokens=min(WAVE105_EMA_HORIZON_TOKENS, max(16_384_000, spec.target_tokens // 6)))
    ema_off.update(params, tokens_seen=0)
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
        REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=cfg_eval.readout_cfg.vocab_size, val_shard_path=DEFAULT_FINEWEB_VAL_PATH
    )
    with _TrainingShardReadSpy() as spy:
        step0_metrics = _eval_rep64k_w108_jax(params, aux_state, cfg_eval, eval_pack)
    if spy.violations:
        raise RuntimeError(f"Step-0 zero-data-peek violated: {spy.violations}")

    n_shards = resolve_resume_num_shards(spec.target_tokens, None)
    train_paths = ensure_official_fineweb_shards_cached(max_shards=n_shards)
    streamer = BOSAlignedMultiShardStreamer(shard_paths=train_paths, packing_mode="bos_aligned_100pct", max_streams=16)

    active_p = float(p_info["trunk_params"] + p_info["readout_params"])
    intent = ExperimentIntentSpec(
        run_key=spec.run_key,
        wave_id="W108",
        plan_id="EXPERIMENT_PLAN_128",
        task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 108 Chinchilla {spec.num_layers}Lx{spec.d_c} sched={spec.schedule_mode}(h={spec.cosine_horizon_mult}) D={spec.target_tokens/1e6:.1f}M",
        architecture_summary=f"Wave108FusedA2S2[{spec.num_layers}L,dc={spec.d_c},dt={spec.tail_dim}]",
        hardware_budget=f"{dk} ({peak_tf:.0f} TF)",
        batch_size=spec.base_batch_tokens // 2048,
        seq_len=2048,
        total_steps=max(1, int(spec.target_tokens // max(1, spec.base_batch_tokens))),
        target_tokens_M=round(float(spec.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"]) / 1.0e6, 2),
        active_dense_params_M=round(active_p / 1.0e6, 2),
        embed_dim=int(spec.d_c),
        num_layers=int(spec.num_layers),
        schedule=f"w108_{spec.schedule_mode}_h{spec.cosine_horizon_mult}",
    )
    logger = StandardizedExperimentLogger(intent)
    print(format_intent_header_block(intent), end="", flush=True)
    print(f"[W108 Step 0] {spec.num_layers}Lx{spec.d_c} active={active_p/1e6:.2f}M | Rep64K CE={step0_metrics['val_ce']:.4f} | sched={spec.schedule_mode}", flush=True)
    logger.log_eval(0, {**step0_metrics, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek_verified": True})

    compiled_cache: dict[tuple[int, int, int, bool, int], Any] = {}
    prefetcher: AsyncDeviceBatchPrefetcher | None = None
    active_shape: tuple[int, int, int] | None = None
    step, tokens_seen = 0, 0
    next_ema_tok, next_eval_tok = WAVE105_EMA_UPDATE_EVERY_TOKENS, int(spec.eval_every_tokens)
    assigned_emeans = False
    eval_history: list[dict[str, Any]] = []
    step_tps_window: list[float] = []
    peak_hbm_gb = 0.0
    t_run_start = time.perf_counter()
    t_win_start, win_tokens, win_excl_s = t_run_start, 0, 0.0
    w105_opt_cfg = opt_cfg.to_w105_opt_cfg()

    try:
        while tokens_seen < spec.target_tokens:
            prog = float(tokens_seen) / float(max(1, spec.target_tokens))
            mb, seq_t, ga, lr_scale = resolve_wave108_step_bucket(prog, sched_cfg)
            ste_now = bool(spec.enable_int8_ste and prog >= float(spec.int8_ste_start_frac))
            cap_k = int(spec.k_capture) if (not assigned_emeans) else 0
            bkt_key = (mb, seq_t, ga, ste_now, cap_k)
            shp_key = (mb, seq_t, ga)

            if active_shape != shp_key or prefetcher is None:
                if prefetcher is not None:
                    prefetcher.close()
                rem_steps = max(4, (spec.target_tokens - tokens_seen) // max(1, mb * seq_t * ga) + 8)
                prefetcher = AsyncDeviceBatchPrefetcher(
                    lambda st, m, t, g: _sample_micro_batch_np(streamer, st, m, t, g),
                    step, shp_key, rem_steps, queue_depth=WAVE108_PREFETCH_QUEUE_DEPTH,
                )
                active_shape = shp_key

            x_dev, y_dev, y_np = prefetcher.next_batch()
            step_toks = mb * seq_t * ga
            lr_eff = compute_wave108_lr_mult(tokens_seen, spec.target_tokens, sched_cfg) * lr_scale
            beta_m = compute_token_beta_mult(tokens_seen, w105_opt_cfg)

            if bkt_key not in compiled_cache:
                t_c0 = time.perf_counter()
                cur_cfg = _build_w108_cfg(spec, ste_active=ste_now, mb_cur=mb, seq_cur=seq_t)
                compiled_cache[bkt_key] = make_wave108_jax_train_step(cur_cfg, opt_meta, k_capture=cap_k)
                params, opt_state, loss_arr, xc_cap = compiled_cache[bkt_key](
                    params, opt_state, aux_state, x_dev, y_dev,
                    jnp.array(lr_eff, dtype=jnp.float32), jnp.array(beta_m, dtype=jnp.float32),
                )
                jax.block_until_ready(loss_arr)
                win_excl_s += time.perf_counter() - t_c0
                stats = jax.devices()[0].memory_stats() or {}
                peak_hbm_gb = max(peak_hbm_gb, float(stats.get("peak_bytes_in_use", 0)) / 1.0e9)
                step += 1
                tokens_seen += step_toks
                if not assigned_emeans:
                    tracker.update_from_batch(np.asarray(jax.device_get(xc_cap), dtype=np.float32), y_np[:cap_k], step)
                print(f"[W108 Compile] bkt={bkt_key} ({time.perf_counter()-t_c0:.1f}s) | hbm={peak_hbm_gb:.2f}GB | loss={float(loss_arr):.4f}", flush=True)
                continue

            step += 1
            params, opt_state, loss_arr, xc_cap = compiled_cache[bkt_key](
                params, opt_state, aux_state, x_dev, y_dev,
                jnp.array(lr_eff, dtype=jnp.float32), jnp.array(beta_m, dtype=jnp.float32),
            )
            tokens_seen += step_toks
            win_tokens += step_toks

            if (not assigned_emeans) and aux_state is not None:
                jax.block_until_ready(xc_cap)
                tracker.update_from_batch(np.asarray(jax.device_get(xc_cap), dtype=np.float32), y_np[:cap_k], step)
                if tokens_seen >= int(spec.emeans_assign_tokens):
                    params, opt_state, aux_state, a_metrics = apply_a2s2_emeans_assignment_step(params, opt_state, aux_state, tracker, ema_off)
                    assigned_emeans = True
                    compiled_cache.clear()
                    print(f"[W108 e-means ASSIGN @ step {step} tok={tokens_seen}] {json.dumps(a_metrics)}", flush=True)

            if tokens_seen >= next_ema_tok or tokens_seen >= spec.target_tokens:
                jax.block_until_ready(loss_arr)
                ema_off.update(params, tokens_seen=tokens_seen)
                while next_ema_tok <= tokens_seen:
                    next_ema_tok += WAVE105_EMA_UPDATE_EVERY_TOKENS

            if step % spec.log_every == 0 or tokens_seen >= spec.target_tokens:
                loss_f = float(loss_arr)
                beta_eff, g_r, g_f = _extract_scalars(params, cfg_eval)
                now_t = time.perf_counter()
                tps_win = float(win_tokens) / max(1.0e-3, (now_t - t_win_start) - win_excl_s)
                step_tps_window.append(tps_win)
                if len(step_tps_window) > 16:
                    step_tps_window.pop(0)
                t_win_start, win_tokens, win_excl_s = now_t, 0, 0.0
                tau = float(tokens_seen) / float(max(1, spec.target_tokens))
                n_skip = int(opt_state.get("skipped_steps", 0))
                print(
                    f"step={step:5d} tok={tokens_seen:10d} B={step_toks//1024:3d}K tau={tau:.3f} lr_m={lr_eff:.4f} "
                    f"loss={loss_f:.4f} beta={beta_eff:.2f} g_r={g_r:.3f} g_f={g_f:.3f} tps={tps_win:.0f} skip={n_skip}",
                    flush=True,
                )
                logger.log_step(step, loss_f, tps_win, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

            if tokens_seen >= next_eval_tok and tokens_seen < spec.target_tokens:
                t_ev0 = time.perf_counter()
                ev = _eval_rep64k_w108_jax(params, aux_state, _build_w108_cfg(spec, ste_now, 2, 2048), eval_pack)
                iso_cur = compute_manifold_orthogonality_errors(params)
                win_excl_s += time.perf_counter() - t_ev0
                eval_history.append({"step": step, "tokens_seen": tokens_seen, "max_iso_err": iso_cur["max_iso_err"], **ev})
                print(f"[W108 Eval step={step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} iso={iso_cur['max_iso_err']:.5f}", flush=True)
                logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
                while next_eval_tok <= tokens_seen:
                    next_eval_tok += int(spec.eval_every_tokens)
    finally:
        if prefetcher is not None:
            prefetcher.close()

    ste_fin = bool(spec.enable_int8_ste)
    fin_cfg = _build_w108_cfg(spec, ste_active=ste_fin, mb_cur=16, seq_cur=2048)
    rep_cfg = _build_w108_cfg(spec, ste_active=ste_fin, mb_cur=2, seq_cur=2048)
    p_fin = load_wave104_int8_tables_(quantize_wave104_readout_int8_(params), export_wave104_int8_tables(quantize_wave104_readout_int8_(params))) if ste_fin else params
    fin_ckpt = spec.ckpt_dir / f"{spec.run_key}_final.pt"
    save_wave106_checkpoint_as_torch_pt(p_fin, fin_cfg, fin_ckpt, aux_state=aux_state)
    ev_raw = _eval_rep64k_w108_jax(p_fin, aux_state, rep_cfg, eval_pack)
    iso_raw = compute_manifold_orthogonality_errors(p_fin)

    ema_p = ema_off.export_params()
    if ste_fin:
        ema_p = quantize_wave104_readout_int8_(ema_p)
        ema_p = load_wave104_int8_tables_(ema_p, export_wave104_int8_tables(ema_p))
    ema_ckpt = spec.ckpt_dir / f"{spec.run_key}_ema_final.pt"
    save_wave106_checkpoint_as_torch_pt(ema_p, fin_cfg, ema_ckpt, aux_state=aux_state)
    ev_ema = _eval_rep64k_w108_jax(ema_p, aux_state, rep_cfg, eval_pack)
    iso_ema = compute_manifold_orthogonality_errors(ema_p)

    med_tps = float(np.median(step_tps_window)) if step_tps_window else 0.0
    fl = compute_wave106_analytical_flops_per_token(fin_cfg, 2048, spec.base_batch_tokens)
    out = {
        "run_key": spec.run_key,
        "wave": "W108",
        "device_kind": dk,
        "num_layers": int(spec.num_layers),
        "d_c": int(spec.d_c),
        "n_heads": int(spec.n_heads),
        "tail_dim": int(spec.tail_dim),
        "schedule_mode": str(spec.schedule_mode),
        "cosine_horizon_mult": float(spec.cosine_horizon_mult),
        "muon_lr_base": float(spec.muon_lr),
        "muon_lr_eff": round(float(lrs["muon_lr"]), 6),
        "tokens_seen": int(tokens_seen),
        "active_dense_params": int(p_info["trunk_params"] + p_info["readout_params"]),
        "d_over_n_active": round(float(tokens_seen) / max(1.0, active_p), 3),
        "total_model_flops": round(float(tokens_seen) * float(fl["model_flops_per_tok"]), 1),
        "steps": int(step),
        "skipped_nan_steps": int(opt_state.get("skipped_steps", 0)),
        "wall_s": round(time.perf_counter() - t_run_start, 2),
        "steady_tok_per_s": round(med_tps, 2),
        "model_mfu_pct": round(100.0 * (med_tps * fl["model_flops_per_tok"] / 1.0e12) / peak_tf, 3),
        "peak_hbm_gb": round(peak_hbm_gb, 4),
        "iso_raw_final": iso_raw,
        "iso_ema_final": iso_ema,
        "rep64k_step0": step0_metrics,
        "rep64k_final_raw": ev_raw,
        "rep64k_ema_final": ev_ema,
        "final_ckpt": str(fin_ckpt),
        "ema_ckpt": str(ema_ckpt),
        "params": p_info,
        "eval_history": eval_history,
    }
    spec.json_out.parent.mkdir(parents=True, exist_ok=True)
    spec.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[W108 DONE] {spec.run_key} | raw={ev_raw['val_ce']:.4f} ema={ev_ema['val_ce']:.4f} tps={med_tps:.0f} -> {spec.json_out}", flush=True)
    gc.collect()
    return out


if __name__ == "__main__":
    run_wave108_training(parse_args())
