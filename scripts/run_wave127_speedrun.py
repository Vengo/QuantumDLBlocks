#!/usr/bin/env python3
"""Wave 127 Sub-`0.23 EF` Speedrun TPU Runner (`Arm C1: WY c_sz=128` vs `Arm C2: No WY`, `330M` Tokens).

When to Use This Script:
- Run the 60-second `v6e-1` pre-flight check (`--preflight-only`) verifying `mb in {2, 4}` throughput AND
  confirming that indexed-sparse `8M x 32` Bigram + `8M x 32` Trigram updates keep `5_opt < 10%` of step time.
- Launch paired `330M`-token sub-`0.23 EF` speedrun pilots (`EXPERIMENT_PLAN_146.md`):
  1. **Arm C1 (`w127_c1_wy128_330m`)**: Compact `8L x d_real=1024` (`d_c=512`), `H=4 x 128r` `B1-poly`
     (`BQ=256, BK=512`), `3072r` `qt3_mlp`, real `Compact-WY` (`c_sz=128, d_wy_h=64`), direct real `8xVE`,
     indexed-sparse `8M x 32` Bigram + `8M x 32` Trigram (`x0` + zero-init `x_final` skip).
  2. **Arm C2 (`w127_c2_nowy_330m`)**: Exact same trunk with `wy_kind="none"` to isolate WY quality vs EF.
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
    pack_step_scalars_jax,
    parse_window_stages,
    resolve_wave109_num_shards,
    resolve_wave109_window_stage,
    run_step0_zero_peek_eval,
)
from qdlblocks_jax.wave110_unet_mtp_and_emeans import Wave110JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave112_entangler_and_wy import Wave112JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave114_speed_model import Wave114JaxModelConfig  # noqa: E402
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
from qdlblocks_jax.wave123_quadrature_and_sparse import Wave123JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave124_real_attn_b2 import WAVE124_VALID_WY_KINDS, Wave124JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave125_b1poly_flagship import WAVE125_B1POLY_VAC_SCALE, Wave125JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave126_fast_sparse_model import (  # noqa: E402
    WAVE126_DEFAULT_MLP_QT_MODE,
    WAVE126_DEFAULT_MTP_SKIP_TAU,
    Wave126JaxModelConfig,
)
from qdlblocks_jax.wave126_int8_qt import WAVE126_VALID_QT_MODES  # noqa: E402
from qdlblocks_jax.wave127_speedrun_model import (  # noqa: E402
    WAVE127_DEFAULT_SPARSE_BI_ROWS,
    WAVE127_DEFAULT_SPARSE_DIM,
    WAVE127_DEFAULT_SPARSE_TRI_ROWS,
    WAVE127_DEFAULT_WY_CHUNK_SIZE,
    WAVE127_SPARSE_LR_DEFAULT,
    WAVE127_VALID_WY_CHUNK_SIZES,
    Wave127JaxModelConfig,
    build_wave127_jax_train_state,
    compute_wave127_analytical_flops_per_token,
    compute_wave127_ngram_hashes_jax,
    init_wave127_aux_state,
    init_wave127_jax_params,
    init_wave127_sparse_tables,
    make_wave127_jax_train_step,
    prepare_wave127_step_weights,
    retract_wave127_real_stiefel_ema,
    save_wave127_checkpoint_as_torch_pt,
    unwrap_w127_to_w109_cfg,
    wave127_forward_loss_from_gathered,
)
from scripts.run_wave103_jax_pallas_scaling import REP64K_CANONICAL_SEQ_LEN  # noqa: E402
from scripts.run_wave106_jax_scaling import _sample_micro_batch_np  # noqa: E402
from scripts.run_wave109_scaling import (  # noqa: E402
    WAVE109_DEFAULT_SEED,
    WAVE109_TPU_V5E1_BF16_TFLOPS,
    WAVE109_TPU_V6E1_BF16_TFLOPS,
)
from scripts.run_wave110_v6e1_ablations import (  # noqa: E402
    WAVE110_DEFAULT_WINDOW_STAGES,
    _build_w110_base_cfg,
    _build_w110_spec,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_146.md Section 3
# ==============================================================================
WAVE127_DEFAULT_BATCH_STAGES: str = "0.0:16384,0.25:32768,0.65:65536"
WAVE127_DEFAULT_BLOCK_Q: int = 256
WAVE127_DEFAULT_BLOCK_K: int = 512
WAVE127_DEFAULT_MTP_WEIGHT: float = 0.20
WAVE127_DEFAULT_EMEANS_REFRESH_TAU: float = 0.25
WAVE127_DEFAULT_MUON_LR: float = 0.015
WAVE127_DEFAULT_ADAM_LR: float = 0.00045
WAVE127_DEFAULT_MUON_WD: float = 0.01
WAVE127_DEFAULT_MIN_LR_RATIO: float = 0.10
WAVE127_DEFAULT_TARGET_TOKENS: int = 330_000_000
WAVE127_PREFLIGHT_OPT_CEILING_PCT: float = 10.0
WAVE127_PREFLIGHT_TIMED_STEPS: int = 6
_W127_EVAL_FN_CACHE: dict[tuple[Any, ...], Any] = {}


def _build_w127_cfg(args: argparse.Namespace, runtime_tuple: tuple[bool, int, int, int, str], mtp_w: float) -> Wave127JaxModelConfig:
    spec = _build_w110_spec(args)
    w109_c = _build_w110_base_cfg(spec, runtime_tuple, float(args.mlp_expansion))
    w109_c = replace(
        w109_c,
        num_ve_banks=(int(args.num_ve_banks) if int(args.num_ve_banks) > 0 else w109_c.num_ve_banks),
        attn_cfg=replace(w109_c.attn_cfg, block_q=int(args.block_q), block_k=int(args.block_k)),
    )
    w126_c = Wave126JaxModelConfig(
        base=Wave125JaxModelConfig(
            base=Wave124JaxModelConfig(
                base=Wave123JaxModelConfig(
                    base=Wave114JaxModelConfig(
                        base=Wave112JaxModelConfig(
                            base=Wave110JaxModelConfig(base=w109_c, skip_mode="su2_cayley", mtp_weight=float(mtp_w), emeans_refresh_tau=float(args.emeans_refresh_tau)),
                            entangler_mode="none", wy_mode="damped",
                        ),
                        gate_mode="damped",
                    ),
                    mlp_mode="real_iso_param", bigram_buckets=0, bigram_phases=16,
                ),
                attn_kind="b2_real_bottleneck", attn_real_dim=int(args.attn_real_dim),
                attn_complex_heads=int(args.attn_complex_heads), mlp_real_dim=int(args.mlp_real_dim), wy_kind=str(args.wy_kind),
            ),
            attn_score_kind="b1_poly", vac_scale=float(args.vac_scale), wy_chunk_size=64,
        ),
        mlp_qt_mode=str(args.mlp_qt_mode), mtp_skip_tau=float(args.mtp_skip_tau),
        real_ve_direct=bool(args.real_ve_direct), trigram_buckets=0, trigram_phases=16,
    )
    return Wave127JaxModelConfig(
        base=w126_c, sparse_bi_rows=int(args.sparse_bi_rows), sparse_tri_rows=int(args.sparse_tri_rows),
        sparse_dim=int(args.sparse_dim), wy_chunk_size_w127=int(args.wy_chunk_size), sparse_lr=float(args.sparse_lr),
    )


def _get_cached_w127_eval_fn(cfg: Wave127JaxModelConfig) -> Any:
    w109 = unwrap_w127_to_w109_cfg(cfg)
    bos_id = int(w109.bos_token_id)
    bi_r, tri_r = int(cfg.sparse_bi_rows), int(cfg.sparse_tri_rows)
    key = (int(w109.num_layers), int(w109.d_c), int(w109.attn_cfg.window_size), str(w109.window_pattern), str(cfg.base.base.base.wy_kind), int(cfg.wy_chunk_size_w127), bi_r, tri_r)
    fn = _W127_EVAL_FN_CACHE.get(key)
    if fn is None:
        if len(_W127_EVAL_FN_CACHE) >= 2:
            _W127_EVAL_FN_CACHE.clear()

        def _eval(hw: dict[str, Any], sp: dict[str, Any], aux: dict[str, Any] | None, xm: Any, ym: Any) -> Any:
            doc_ids = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
            h_bi, m_bi, h_tri, m_tri = compute_wave127_ngram_hashes_jax(xm, doc_ids, bi_r, tri_r)
            e_bi = sp["bi_table"][h_bi] * m_bi[..., None].astype(sp["bi_table"].dtype)
            e_tri = sp["tri_table"][h_tri] * m_tri[..., None].astype(sp["tri_table"].dtype)
            return wave127_forward_loss_from_gathered(hw, (e_bi, e_tri), (xm, ym), cfg, aux_state=aux, flags=(True, False, False))

        fn = jax.jit(_eval)
        _W127_EVAL_FN_CACHE[key] = fn
    return fn


def _eval_rep64k_w127_jax(
    params: dict[str, Any], sparse_state: dict[str, Any], aux_state: dict[str, Any] | None,
    cfg: Wave127JaxModelConfig, eval_pack: tuple[torch.Tensor, torch.Tensor],
) -> dict[str, float]:
    hw = prepare_wave127_step_weights(params, aux_state, cfg, eval_mode=True)
    x_all, y_all = eval_pack
    eval_fn = _get_cached_w127_eval_fn(cfg)
    losses = [
        float(eval_fn(hw, sparse_state, aux_state, jnp.asarray(x_all[i : i + 2].numpy(), dtype=jnp.int32), jnp.asarray(y_all[i : i + 2].numpy(), dtype=jnp.int32)))
        for i in range(0, int(x_all.shape[0]), 2)
    ]
    del hw
    ce = float(np.mean(losses))
    return {"val_ce": ce, "val_ppl": float(pow(math.e, min(ce, 20.0)))}


def run_wave127_preflight(args: argparse.Namespace) -> dict[str, Any]:
    """60s `v6e-1` pre-flight check: sweep `mb in {2, 4}` @ `T=2048, B=64K` and verify `5_opt < 10%`."""
    dk = str(jax.devices()[0].device_kind).lower() if HAS_JAX else "cpu"
    peak_tf = WAVE109_TPU_V6E1_BF16_TFLOPS if ("v6" in dk or "trillium" in dk) else WAVE109_TPU_V5E1_BF16_TFLOPS
    opt_cfg = Wave109JaxOptimConfig(muon_lr=float(args.muon_lr), adam_lr=float(args.adam_lr), muon_wd=float(args.muon_wd))
    seq_t, b_tok = 2048, 65_536
    rng = np.random.default_rng(127)
    rows: list[dict[str, Any]] = []

    for mb in (2, 4):
        ga = b_tok // (mb * seq_t)
        cfg = _build_w127_cfg(args, (False, mb, seq_t, 256, "3:1"), float(args.mtp_weight))
        params = init_wave127_jax_params(cfg, seed=WAVE109_DEFAULT_SEED)
        sparse_state = init_wave127_sparse_tables(cfg, seed=WAVE109_DEFAULT_SEED)
        aux_state = init_wave127_aux_state(cfg)
        opt_state, opt_meta = build_wave127_jax_train_state(params, cfg, opt_cfg)
        step_fn = make_wave127_jax_train_step(cfg, opt_meta, k_capture=0, enable_mtp=False)

        x_np = rng.integers(0, 50_257, size=(ga, mb, seq_t), dtype=np.int32)
        y_np = rng.integers(0, 50_257, size=(ga, mb, seq_t), dtype=np.int32)
        x_dev, y_dev = jax.device_put(x_np), jax.device_put(y_np)
        sched = (jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.0], dtype=jnp.float32))

        t_c0 = time.perf_counter()
        params, sparse_state, opt_state, loss_arr, _ = step_fn(params, sparse_state, opt_state, aux_state, (x_dev, y_dev), sched)
        jax.block_until_ready(loss_arr)
        compile_s = time.perf_counter() - t_c0

        t0 = time.perf_counter()
        for _ in range(WAVE127_PREFLIGHT_TIMED_STEPS):
            params, sparse_state, opt_state, loss_arr, _ = step_fn(params, sparse_state, opt_state, aux_state, (x_dev, y_dev), sched)
        jax.block_until_ready(loss_arr)
        step_ms = 1000.0 * (time.perf_counter() - t0) / float(WAVE127_PREFLIGHT_TIMED_STEPS)

        # Measure fwd+bwd only (zero DCE via (loss, g_norm)) to isolate exact 5_opt (Muon + AdamW + Indexed Sparse)
        bos_id = int(unwrap_w127_to_w109_cfg(cfg).bos_token_id)
        bi_r, tri_r = int(cfg.sparse_bi_rows), int(cfg.sparse_tri_rows)

        @jax.jit
        def _fwd_bwd_only(p: dict[str, Any], sp: dict[str, Any], aux: dict[str, Any] | None, xm_all: Any, ym_all: Any) -> tuple[Any, Any]:
            hw, vjp_fn = jax.vjp(lambda q: prepare_wave127_step_weights(q, aux, cfg, eval_mode=False), p)
            vg = jax.value_and_grad(lambda w, eb, et, x, y: wave127_forward_loss_from_gathered(w, (eb, et), (x, y), cfg, aux_state=aux, flags=(False, False, False)), argnums=(0, 1, 2))
            ig = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hw)

            def _body(c: tuple[Any, Any], xy: tuple[Any, Any]) -> tuple[tuple[Any, Any], Any]:
                xm, ym = xy
                d_id = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
                hb, mb_, ht, mt_ = compute_wave127_ngram_hashes_jax(xm, d_id, bi_r, tri_r)
                eb = sp["bi_table"][hb] * mb_[..., None].astype(sp["bi_table"].dtype)
                et = sp["tri_table"][ht] * mt_[..., None].astype(sp["tri_table"].dtype)
                lm, (gm, gb, gt) = vg(hw, eb, et, xm, ym)
                return (c[0] + lm, jax.tree_util.tree_map(lambda a, g: a + g.astype(jnp.float32), c[1], gm)), (jnp.sum(gb * gb) + jnp.sum(gt * gt))

            (ls, gs), sp_gn = jax.lax.scan(_body, (jnp.array(0.0, dtype=jnp.float32), ig), (xm_all, ym_all))
            (gr,) = vjp_fn(jax.tree_util.tree_map(lambda g, w: g.astype(w.dtype), gs, hw))
            gn = sum((jnp.sum(a.astype(jnp.float32) ** 2) for a in jax.tree_util.tree_leaves(gr)), jnp.sum(sp_gn))
            return ls, gn

        ls_f, gn_f = _fwd_bwd_only(params, sparse_state, aux_state, x_dev, y_dev)
        jax.block_until_ready(gn_f)
        t_fb0 = time.perf_counter()
        for _ in range(WAVE127_PREFLIGHT_TIMED_STEPS):
            ls_f, gn_f = _fwd_bwd_only(params, sparse_state, aux_state, x_dev, y_dev)
        jax.block_until_ready(gn_f)
        fb_ms = 1000.0 * (time.perf_counter() - t_fb0) / float(WAVE127_PREFLIGHT_TIMED_STEPS)

        opt_ms = max(0.0, step_ms - fb_ms)
        opt_pct = 100.0 * opt_ms / max(1.0e-6, step_ms)
        tps = float(b_tok) / (step_ms / 1000.0)
        f_info = compute_wave127_analytical_flops_per_token(cfg, seq_t, b_tok)
        f_tok = float(f_info["model_flops_per_tok"])
        ef_330m = f_tok * float(args.target_tokens) / 1.0e18
        hbm_gb = float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / 1.0e9
        row = {
            "mb": mb, "ga": ga, "wy_kind": str(args.wy_kind), "compile_s": round(compile_s, 1),
            "step_ms": round(step_ms, 2), "fwd_bwd_ms": round(fb_ms, 2), "opt_5_ms": round(opt_ms, 2),
            "opt_5_pct": round(opt_pct, 2), "opt_gate_pass": bool(opt_pct < WAVE127_PREFLIGHT_OPT_CEILING_PCT),
            "tok_per_s": round(tps, 1), "mfu_pct": round(100.0 * (tps * f_tok / 1.0e12) / peak_tf, 2),
            "model_gflops_per_tok": round(f_tok / 1.0e9, 4), "ef_330m": round(ef_330m, 4),
            "peak_hbm_gb": round(hbm_gb, 2), "loss": round(float(loss_arr), 4),
        }
        rows.append(row)
        print(
            f"[W127 Preflight] mb={mb} ga={ga} wy={args.wy_kind} | step={step_ms:.1f}ms (fb={fb_ms:.1f}ms, 5_opt={opt_ms:.1f}ms / {opt_pct:.1f}% "
            f"{'PASS' if row['opt_gate_pass'] else 'FAIL'}) | {tps:.0f} tok/s | GF/tok={row['model_gflops_per_tok']:.4f} | EF@330M={ef_330m:.4f} | HBM={hbm_gb:.2f}GB",
            flush=True,
        )
        del params, sparse_state, opt_state, step_fn, _fwd_bwd_only
        gc.collect()
        jax.clear_caches()

    best = max(rows, key=lambda r: r["tok_per_s"])
    out = {"device_kind": dk, "best_mb": best["mb"], "rows": rows, "all_opt_pass": all(r["opt_gate_pass"] for r in rows)}
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[W127 Preflight DONE] best_mb={best['mb']} ({best['tok_per_s']:.0f} tok/s, 5_opt={best['opt_5_pct']:.1f}%) -> {args.json_out}", flush=True)
    return out


def run_wave127_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Wave 127 `330M` sub-`0.23 EF` speedrun TPU run (`Arm C1` or `Arm C2`)."""
    if bool(args.preflight_only):
        return run_wave127_preflight(args)
    spec = _build_w110_spec(args)
    dk = str(jax.devices()[0].device_kind).lower() if HAS_JAX else "cpu"
    peak_tf = WAVE109_TPU_V6E1_BF16_TFLOPS if ("v6" in dk or "trillium" in dk) else WAVE109_TPU_V5E1_BF16_TFLOPS
    sched_cfg = Wave109ScheduleConfig(
        schedule_mode="wsd_ramp", batch_schedule_mode="wsd_ramp", wsd_cooldown_frac=float(args.wsd_cooldown_frac),
        min_lr_ratio=float(args.min_lr_ratio), base_batch_tokens=65_536, base_micro_batch=spec.base_micro_batch,
        lr_scale_mode="coupled", window_stages=parse_window_stages(spec.window_stages),
    )
    w116_cfg = Wave116ScheduleConfig(
        base=sched_cfg, decay_shape=str(args.decay_shape), lr_scale_mode=str(args.lr_scale_mode),
        batch_stages=parse_wave116_batch_stages(str(args.batch_stages)),
    )
    init_win, init_pat = resolve_wave109_window_stage(0.0, sched_cfg, 256, "3:1")
    w127_eval = _build_w127_cfg(args, (False, 2, 2048, init_win, init_pat), float(args.mtp_weight))
    w109_eval = unwrap_w127_to_w109_cfg(w127_eval)
    opt_cfg = Wave109JaxOptimConfig(muon_lr=float(args.muon_lr), adam_lr=float(args.adam_lr), muon_wd=float(args.muon_wd))
    params = init_wave127_jax_params(w127_eval, seed=WAVE109_DEFAULT_SEED)
    sparse_state = init_wave127_sparse_tables(w127_eval, seed=WAVE109_DEFAULT_SEED)
    aux_state = init_wave127_aux_state(w127_eval)
    p_info = count_wave109_parameter_breakdown(params, aux_state)
    sp_params = int(w127_eval.sparse_bi_rows + w127_eval.sparse_tri_rows) * int(w127_eval.sparse_dim)
    opt_state, opt_meta = build_wave127_jax_train_state(params, w127_eval, opt_cfg)
    ema_off = Wave109AsyncManifoldCPUEmaOffloader(horizon_tokens=min(opt_cfg.ema_horizon_tokens, max(16_384_000, spec.target_tokens // 12)), async_enabled=True)
    tracker = Wave104SphericalEMeansTracker(Wave104EMeansConfig(head_vocab=WAVE105_A2_HEAD_VOCAB, num_clusters=WAVE105_A2_NUM_CLUSTERS, cluster_cap=WAVE105_A2_CLUSTER_CAP, d_model_ri=2 * int(spec.d_c), assign_step=400))
    if (not DEFAULT_FINEWEB_VAL_PATH.exists()) or DEFAULT_FINEWEB_VAL_PATH.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    eval_pack = load_rep64k_or_synthetic_pack(REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=w109_eval.readout_cfg.vocab_size, val_shard_path=DEFAULT_FINEWEB_VAL_PATH)
    step0_metrics = run_step0_zero_peek_eval(lambda: _eval_rep64k_w127_jax(params, sparse_state, aux_state, w127_eval, eval_pack))

    n_shards = resolve_wave109_num_shards(spec.target_tokens, None, num_shards_override=spec.num_shards)
    streamer = BOSAlignedMultiShardStreamer(shard_paths=ensure_wave109_fineweb_shards_cached(max_shards=n_shards), packing_mode="bos_aligned_100pct", max_streams=16)
    step, tokens_seen, assigned_1, refreshed_2 = 0, 0, False, float(args.emeans_refresh_tau) <= 0.0
    ema_off.update(params, tokens_seen=0)

    intent = ExperimentIntentSpec(
        run_key=spec.run_key, wave_id=str(args.wave_id), plan_id=str(args.plan_id), task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 127 {spec.run_key}: 8Lx{spec.d_c} wy={args.wy_kind}(c={args.wy_chunk_size}) sp={args.sparse_bi_rows}+{args.sparse_tri_rows}x{args.sparse_dim} BQ={args.block_q}/BK={args.block_k}",
        architecture_summary=f"Wave127[{spec.num_layers}L,dc={spec.d_c},H={args.attn_complex_heads}x128r,mlp={args.mlp_real_dim}r,wy={args.wy_kind},sp=8Mx32x2]",
        hardware_budget=f"{dk} ({peak_tf:.0f} TF)", batch_size=32, seq_len=2048,
        total_steps=max(1, spec.target_tokens // 32_768), target_tokens_M=round(float(spec.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"] + sp_params) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=int(spec.d_c), num_layers=int(spec.num_layers), schedule="w127_speedrun_wsd",
    )
    logger = StandardizedExperimentLogger(intent)
    print(format_intent_header_block(intent), end="", flush=True)
    logger.log_eval(0, {**step0_metrics, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek_verified": True})

    compiled_cache: dict[tuple[Any, ...], Any] = {}
    prefetcher: AsyncDeviceBatchPrefetcher | None = None
    active_shape: tuple[int, int, int] | None = None
    next_ema_tok = WAVE109_EMA_UPDATE_EVERY_TOKENS
    next_eval_tok = spec.eval_every_tokens if spec.eval_every_tokens > 0 else 0
    eval_history, step_tps_window, peak_hbm_gb, steps_ran = [], [], 0.0, 0
    t_run_start = time.perf_counter()
    t_win_start, win_tokens, win_excl_s = t_run_start, 0, 0.0

    try:
        while tokens_seen < spec.target_tokens and (spec.smoke_steps <= 0 or steps_ran < spec.smoke_steps):
            prog = float(tokens_seen) / float(max(1, spec.target_tokens))
            mb, seq_t, ga, lr_scales_5d = resolve_wave116_step_bucket(tokens_seen, spec.target_tokens, w116_cfg)
            win_cur, pat_cur = resolve_wave109_window_stage(prog, sched_cfg, 256, "3:1")
            enable_mtp = (float(args.mtp_weight) > 0.0) and (prog < float(args.mtp_skip_tau))
            cap_k = 2 if ((not assigned_1) or ((not refreshed_2) and prog >= max(0.05, float(args.emeans_refresh_tau) - 0.05))) else 0
            want_cap = (cap_k > 0) and (step % WAVE109_KCAP_STRIDE == 0)
            bkt_key, shp_key = (mb, seq_t, ga, cap_k, win_cur, pat_cur, enable_mtp), (mb, seq_t, ga)
            if active_shape != shp_key or prefetcher is None:
                if prefetcher is not None:
                    prefetcher.close()
                rem_s = max(4, (spec.target_tokens - tokens_seen) // max(1, mb * seq_t * ga) + 8)
                prefetcher = AsyncDeviceBatchPrefetcher(lambda st, m, t, g: _sample_micro_batch_np(streamer, st, m, t, g), step, shp_key, rem_s, queue_depth=WAVE108_PREFETCH_QUEUE_DEPTH)
                active_shape = shp_key

            x_dev, y_dev, y_np = prefetcher.next_batch()
            step_toks = mb * seq_t * ga
            lr_eff = compute_wave116_lr_mult(tokens_seen, spec.target_tokens, w116_cfg)
            beta_m = compute_token_beta_mult(tokens_seen, opt_cfg)  # type: ignore[arg-type]
            mtp_eff = float(args.mtp_weight) if enable_mtp else 0.0
            did_compile = bkt_key not in compiled_cache
            if did_compile:
                t_c0 = time.perf_counter()
                evict_stale_compiled_buckets(compiled_cache, bkt_key)
                compiled_cache[bkt_key] = make_wave127_jax_train_step(
                    _build_w127_cfg(args, (False, mb, seq_t, win_cur, pat_cur), float(args.mtp_weight)),
                    opt_meta, k_capture=cap_k, enable_mtp=enable_mtp,
                )

            step += 1
            steps_ran += 1
            sched_args = (jnp.array(lr_eff, dtype=jnp.float32), jnp.asarray(lr_scales_5d, dtype=jnp.float32), jnp.asarray([beta_m, mtp_eff], dtype=jnp.float32))
            params, sparse_state, opt_state, loss_arr, xc_cap = compiled_cache[bkt_key](
                params, sparse_state, opt_state, aux_state, (x_dev, y_dev), sched_args
            )
            tokens_seen += step_toks
            if did_compile:
                jax.block_until_ready(loss_arr)
                win_excl_s += time.perf_counter() - t_c0
                peak_hbm_gb = max(peak_hbm_gb, float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / 1.0e9)
                print(f"[W127 Compile] bkt={bkt_key} ({time.perf_counter()-t_c0:.1f}s) | hbm={peak_hbm_gb:.2f}GB | loss={float(loss_arr):.4f}", flush=True)
            else:
                win_tokens += step_toks

            if want_cap and aux_state is not None:
                tracker.update_from_batch(np.asarray(jax.device_get(xc_cap), dtype=np.float32), y_np[:cap_k], step)
            if (not assigned_1) and aux_state is not None and tokens_seen >= spec.emeans_assign_tokens:
                ema_off.wait_pending()
                params, opt_state, aux_state, a_m = apply_a2s2_emeans_assignment_step(params, opt_state, aux_state, tracker, ema_off)
                assigned_1 = True
                compiled_cache.clear()
                print(f"[W127 e-means ASSIGN-1 @ step {step}] {json.dumps(a_m)}", flush=True)
            elif assigned_1 and (not refreshed_2) and aux_state is not None and prog >= float(args.emeans_refresh_tau):
                ema_off.wait_pending()
                params, opt_state, aux_state, a_m2 = apply_a2s2_emeans_assignment_step(params, opt_state, aux_state, tracker, ema_off)
                refreshed_2 = True
                compiled_cache.clear()
                print(f"[W127 e-means REFRESH @ step {step}] {json.dumps(a_m2)}", flush=True)

            if tokens_seen >= next_ema_tok or tokens_seen >= spec.target_tokens:
                ema_off.update(params, tokens_seen=tokens_seen)
                while next_ema_tok <= tokens_seen:
                    next_ema_tok += WAVE109_EMA_UPDATE_EVERY_TOKENS

            if step % spec.log_every == 0 or tokens_seen >= spec.target_tokens or (spec.smoke_steps > 0 and steps_ran == spec.smoke_steps):
                sc = pack_step_scalars_jax(loss_arr, params, w109_eval)
                loss_f, beta_eff, _, _, gam_m = float(sc[0]), float(sc[1]), float(sc[2]), float(sc[3]), float(sc[4])
                now_t = time.perf_counter()
                tps_w = float(win_tokens) / max(1.0e-3, (now_t - t_win_start) - win_excl_s)
                step_tps_window.append(tps_w)
                if len(step_tps_window) > 16:
                    step_tps_window.pop(0)
                t_win_start, win_tokens, win_excl_s = now_t, 0, 0.0
                print(
                    f"step={step:5d} tok={tokens_seen:10d} B={step_toks//1024:3d}K tau={prog:.3f} lr_m={lr_eff:.4f} "
                    f"mtp={int(enable_mtp)} loss={loss_f:.4f} beta={beta_eff:.2f} gam={gam_m:.4f} tps={tps_w:.0f} skip={int(opt_state['skipped_steps'])}",
                    flush=True,
                )
                logger.log_step(step, loss_f, tps_w, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

            if spec.eval_every_tokens > 0 and tokens_seen >= next_eval_tok and tokens_seen < spec.target_tokens:
                t_e0 = time.perf_counter()
                ev = _eval_rep64k_w127_jax(params, sparse_state, aux_state, _build_w127_cfg(args, (False, 2, 2048, win_cur, pat_cur), 0.0), eval_pack)
                win_excl_s += time.perf_counter() - t_e0
                eval_history.append({"step": step, "tokens_seen": tokens_seen, **ev})
                logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
                print(f"[W127 Eval @ step {step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} PPL={ev['val_ppl']:.2f}", flush=True)
                while next_eval_tok <= tokens_seen:
                    next_eval_tok += spec.eval_every_tokens
    finally:
        if prefetcher is not None:
            prefetcher.close()

    skipped_nan = int(opt_state["skipped_steps"])
    compiled_cache.clear()
    _W127_EVAL_FN_CACHE.clear()
    del opt_state
    gc.collect()
    if HAS_JAX:
        jax.clear_caches()

    fin_win, fin_pat = resolve_wave109_window_stage(1.0, sched_cfg, 256, "3:1")
    fin_c = _build_w127_cfg(args, (False, 2, 2048, fin_win, fin_pat), 0.0)
    ema_off.wait_pending()
    ema_params = retract_wave127_real_stiefel_ema(ema_off.export_params())
    ema_off.close()
    ema_ckpt = save_wave127_checkpoint_as_torch_pt(ema_params, sparse_state, fin_c, spec.ckpt_dir / f"{spec.run_key}_ema_final.pt", aux_state)
    raw_final = _eval_rep64k_w127_jax(params, sparse_state, aux_state, fin_c, eval_pack)
    ema_final = _eval_rep64k_w127_jax(ema_params, sparse_state, aux_state, fin_c, eval_pack)
    steady_tps = float(np.median(step_tps_window[-8:])) if step_tps_window else 0.0
    f_info = compute_wave127_analytical_flops_per_token(fin_c, 2048, 65_536)
    f_tok = float(f_info["model_flops_per_tok"])
    ef_tot = f_tok * float(tokens_seen) / 1.0e18
    mfu_pct = 100.0 * (steady_tps * f_tok / 1.0e12) / peak_tf
    logger.log_eval(step, {**ema_final, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k", "tok_per_s": steady_tps})
    res = {
        "run_key": spec.run_key, "wave": str(args.wave_id), "device_kind": dk,
        "wy_kind": str(args.wy_kind), "wy_chunk_size": int(args.wy_chunk_size),
        "block_q": int(args.block_q), "block_k": int(args.block_k), "base_micro_batch": int(args.base_micro_batch),
        "sparse_bi_rows": int(args.sparse_bi_rows), "sparse_tri_rows": int(args.sparse_tri_rows), "sparse_dim": int(args.sparse_dim),
        "sparse_lr": float(args.sparse_lr), "mlp_qt_mode": str(args.mlp_qt_mode), "mtp_skip_tau": float(args.mtp_skip_tau),
        "params_breakdown": {**p_info, "sparse_table_params": sp_params},
        "flops_breakdown": f_info, "model_flops_per_tok": round(f_tok, 1), "total_ef": round(ef_tot, 4),
        "tokens_seen": int(tokens_seen), "steps": int(step), "skipped_nan_steps": skipped_nan,
        "wall_s": round(time.perf_counter() - t_run_start, 2), "steady_tok_per_s": round(steady_tps, 2),
        "model_mfu_pct": round(mfu_pct, 3), "peak_hbm_gb": round(peak_hbm_gb, 3),
        "iso_ema_final": compute_manifold_orthogonality_errors(ema_params),
        "rep64k_step0": step0_metrics, "rep64k_final_raw": raw_final, "rep64k_ema_final": ema_final,
        "ema_ckpt": str(ema_ckpt), "corpus_coverage": streamer.corpus_coverage_stats(),
        "eval_history": eval_history, "completed": True, "run_state": "COMPLETED",
    }
    logger.finalize(extra_summary=res)
    spec.json_out.parent.mkdir(parents=True, exist_ok=True)
    spec.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[W127 DONE] {spec.run_key} raw={raw_final['val_ce']:.4f} ema={ema_final['val_ce']:.4f} EF={ef_tot:.4f} tps={steady_tps:.1f} mfu={mfu_pct:.2f}% wall={res['wall_s']/60:.1f}m", flush=True)
    return res


def main() -> None:
    """CLI entrypoint for Wave 127 Sub-`0.23 EF` Speedrun TPU Runner & Pre-Flight Gate."""
    ap = argparse.ArgumentParser(description="Wave 127 Sub-0.23 EF Speedrun TPU Runner")
    ap.add_argument("--run-key", type=str, required=True)
    ap.add_argument("--wave-id", type=str, default="W127")
    ap.add_argument("--plan-id", type=str, default="EXPERIMENT_PLAN_146")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--d-c", type=int, default=512)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--mlp-expansion", type=float, default=3.0)
    ap.add_argument("--attn-real-dim", type=int, default=512)
    ap.add_argument("--attn-complex-heads", type=int, default=4)
    ap.add_argument("--mlp-real-dim", type=int, default=3072)
    ap.add_argument("--block-q", type=int, default=WAVE127_DEFAULT_BLOCK_Q)
    ap.add_argument("--block-k", type=int, default=WAVE127_DEFAULT_BLOCK_K)
    ap.add_argument("--wy-kind", type=str, default="real_damped", choices=WAVE124_VALID_WY_KINDS)
    ap.add_argument("--wy-chunk-size", type=int, default=WAVE127_DEFAULT_WY_CHUNK_SIZE, choices=WAVE127_VALID_WY_CHUNK_SIZES)
    ap.add_argument("--vac-scale", type=float, default=WAVE125_B1POLY_VAC_SCALE)
    ap.add_argument("--mlp-qt-mode", type=str, default=WAVE126_DEFAULT_MLP_QT_MODE, choices=WAVE126_VALID_QT_MODES)
    ap.add_argument("--mtp-skip-tau", type=float, default=WAVE126_DEFAULT_MTP_SKIP_TAU)
    ap.add_argument("--real-ve-direct", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sparse-bi-rows", type=int, default=WAVE127_DEFAULT_SPARSE_BI_ROWS)
    ap.add_argument("--sparse-tri-rows", type=int, default=WAVE127_DEFAULT_SPARSE_TRI_ROWS)
    ap.add_argument("--sparse-dim", type=int, default=WAVE127_DEFAULT_SPARSE_DIM)
    ap.add_argument("--sparse-lr", type=float, default=WAVE127_SPARSE_LR_DEFAULT)
    ap.add_argument("--num-ve-banks", type=int, default=8)
    ap.add_argument("--rope-base", type=float, default=4096.0)
    ap.add_argument("--window-stages", type=str, default=WAVE110_DEFAULT_WINDOW_STAGES)
    ap.add_argument("--mtp-weight", type=float, default=WAVE127_DEFAULT_MTP_WEIGHT)
    ap.add_argument("--muon-lr", type=float, default=WAVE127_DEFAULT_MUON_LR)
    ap.add_argument("--adam-lr", type=float, default=WAVE127_DEFAULT_ADAM_LR)
    ap.add_argument("--muon-wd", type=float, default=WAVE127_DEFAULT_MUON_WD)
    ap.add_argument("--wsd-cooldown-frac", type=float, default=0.65)
    ap.add_argument("--min-lr-ratio", type=float, default=WAVE127_DEFAULT_MIN_LR_RATIO)
    ap.add_argument("--decay-shape", type=str, default=WAVE116_DEFAULT_DECAY_SHAPE, choices=WAVE116_VALID_DECAY_SHAPES)
    ap.add_argument("--lr-scale-mode", type=str, default=WAVE116_DEFAULT_LR_SCALE_MODE, choices=WAVE116_VALID_LR_SCALE_MODES)
    ap.add_argument("--batch-stages", type=str, default=WAVE127_DEFAULT_BATCH_STAGES)
    ap.add_argument("--emeans-refresh-tau", type=float, default=WAVE127_DEFAULT_EMEANS_REFRESH_TAU)
    ap.add_argument("--base-micro-batch", type=int, default=2)
    ap.add_argument("--target-tokens", type=int, default=WAVE127_DEFAULT_TARGET_TOKENS)
    ap.add_argument("--num-shards", type=int, default=7)
    ap.add_argument("--eval-every-tokens", type=int, default=100_000_000)
    ap.add_argument("--save-every-tokens", type=int, default=0)
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/tmp/w127_ckpts"))
    ap.add_argument("--json-out", "--out-json", dest="json_out", type=Path, required=True)
    args = ap.parse_args()
    run_wave127_training(args)


if __name__ == "__main__":
    main()
