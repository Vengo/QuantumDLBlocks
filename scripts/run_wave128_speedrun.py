#!/usr/bin/env python3
"""Wave 128 Full-Width `10M x 1024` Sign-Trick Sparse + Sampled Flat Homodyne Speedrun TPU Runner.

When to Use This Script:
- Run the 60-second `v6e-1` pre-flight check (`--preflight-only`) verifying `5_opt < 12%` and `Peak HBM <= 27 GiB`
  with the `20.48 GB` zero-state `10M x 1024` BF16 sign-trick table.
- Launch paired `330M`-token sub-`0.225 EF` speedrun arms (`EXPERIMENT_PLAN_147.md`) with built-in **in-TPU
  Official `10.49M` FineWeb Shard-0 `baseline` + `carry_kv` certification** (zero `20.5 GB` `.pt` transfer!):
  1. **Arm D1 (`w128_d1_fullsparse_330m`, `8L`, `A2+S2`, `~0.166 EF`)**: 1-variable full-width `10M x 1024`
     sign-trick bigram+trigram isolation directly over Wave 127 `Arm C2`.
  2. **Arm D2 (`w128_d2_sampled_10l_330m`, `10L`, `flat_homodyne`, `eos_best_fit`, `~0.21–0.225 EF`)**:
     Stacks full-width `10M x 1024` + `10L` depth + EOS best-fit doc packing + unbiased sampled flat
     `2b_r1_homodyne_plus` (`K = 4,096` shared negatives for `tau < 0.70`, full `50,304` for `tau >= 0.70`).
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
from qdlblocks.benchmarks.qubit_ensemble_eval import DEFAULT_SHARD0_VAL_TOKENS  # noqa: E402
from qdlblocks.benchmarks.speedrun_adapters import DEFAULT_FINEWEB_VAL_PATH, load_rep64k_or_synthetic_pack  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import W83C_MIN_VAL_SHARD_BYTES, _download_single_fineweb_shard  # noqa: E402
from qdlblocks_jax.wave104_emeans_adaptive_povm import Wave104EMeansConfig, Wave104SphericalEMeansTracker  # noqa: E402
from qdlblocks_jax.wave105_a2s2_and_capped_beta import (  # noqa: E402
    WAVE105_A2_CLUSTER_CAP,
    WAVE105_A2_HEAD_VOCAB,
    WAVE105_A2_NUM_CLUSTERS,
    compute_capped_beta_eff_jax,
)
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
from qdlblocks_jax.wave124_real_attn_b2 import Wave124JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave125_b1poly_flagship import WAVE125_B1POLY_VAC_SCALE, Wave125JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave126_fast_sparse_model import (  # noqa: E402
    WAVE126_DEFAULT_MLP_QT_MODE,
    WAVE126_DEFAULT_MTP_SKIP_TAU,
    Wave126JaxModelConfig,
)
from qdlblocks_jax.wave126_int8_qt import WAVE126_VALID_QT_MODES  # noqa: E402
from qdlblocks_jax.wave128_sampled_readout_and_eval import (  # noqa: E402
    WAVE128_DEFAULT_FULL_VOCAB_TAU,
    WAVE128_DEFAULT_SAMPLED_NEG_K,
    EOSBestFitMultiShardStreamer,
    evaluate_wave128_official_10m_tpu,
)
from qdlblocks_jax.wave128_speedrun_model import (  # noqa: E402
    WAVE128_DEFAULT_SPARSE_ROWS,
    WAVE128_SPARSE_LR_DEFAULT,
    WAVE128_SPARSE_OUT_LAMBDA_INIT,
    WAVE128_VALID_READOUT_KINDS,
    Wave128JaxModelConfig,
    build_wave128_jax_train_state,
    compute_wave128_analytical_flops_per_token,
    compute_wave128_sign_hashes_jax,
    init_wave128_aux_state,
    init_wave128_jax_params,
    init_wave128_sparse_table,
    make_wave128_jax_train_step,
    make_wave128_tpu_eval_fns,
    prepare_wave128_step_weights,
    retract_wave126_real_stiefel_ema,
    unwrap_w128_to_w109_cfg,
    wave128_forward_loss_from_sp_sum,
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
# Synchronized with EXPERIMENT_PLAN_147.md Section 3
# ==============================================================================
WAVE128_DEFAULT_BATCH_STAGES: str = "0.0:16384,0.25:32768,0.65:65536"
WAVE128_DEFAULT_BLOCK_Q: int = 256
WAVE128_DEFAULT_BLOCK_K: int = 512
WAVE128_DEFAULT_MTP_WEIGHT: float = 0.20
WAVE128_DEFAULT_EMEANS_REFRESH_TAU: float = 0.25
WAVE128_DEFAULT_MUON_LR: float = 0.015
WAVE128_DEFAULT_ADAM_LR: float = 0.00045
WAVE128_DEFAULT_MUON_WD: float = 0.01
WAVE128_DEFAULT_MIN_LR_RATIO: float = 0.10
WAVE128_DEFAULT_TARGET_TOKENS: int = 330_000_000
WAVE128_PREFLIGHT_OPT_CEILING_PCT: float = 12.0
WAVE128_PREFLIGHT_HBM_CEILING_GIB: float = 27.0
WAVE128_PREFLIGHT_TIMED_STEPS: int = 5
WAVE128_VALID_PACKING_MODES: tuple[str, ...] = ("bos_aligned_100pct", "eos_best_fit")
_W128_EVAL_FN_CACHE: dict[tuple[Any, ...], Any] = {}


def _build_w128_cfg(args: argparse.Namespace, runtime_tuple: tuple[bool, int, int, int, str], mtp_w: float) -> Wave128JaxModelConfig:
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
                attn_complex_heads=int(args.attn_complex_heads), mlp_real_dim=int(args.mlp_real_dim), wy_kind="none",
            ),
            attn_score_kind="b1_poly", vac_scale=float(args.vac_scale), wy_chunk_size=64,
        ),
        mlp_qt_mode=str(args.mlp_qt_mode), mtp_skip_tau=float(args.mtp_skip_tau),
        real_ve_direct=True, trigram_buckets=0, trigram_phases=16,
    )
    return Wave128JaxModelConfig(
        base=w126_c, sparse_rows=int(args.sparse_rows), sparse_lr=float(args.sparse_lr),
        readout_kind=str(args.readout_kind), sampled_neg_k=int(args.sampled_neg_k),
        full_vocab_tau=float(args.full_vocab_tau), sparse_out_lambda_init=float(args.sparse_out_lambda_init),
    )


def _get_cached_w128_eval_fn(cfg: Wave128JaxModelConfig) -> Any:
    w109 = unwrap_w128_to_w109_cfg(cfg)
    bos_id, sp_rows = int(w109.bos_token_id), int(cfg.sparse_rows)
    key = (int(w109.num_layers), int(w109.d_c), int(w109.attn_cfg.window_size), str(w109.window_pattern), str(cfg.readout_kind), sp_rows)
    fn = _W128_EVAL_FN_CACHE.get(key)
    if fn is None:
        if len(_W128_EVAL_FN_CACHE) >= 2:
            _W128_EVAL_FN_CACHE.clear()

        def _eval(hw: dict[str, Any], sp_tbl: Any, aux: dict[str, Any] | None, xm: Any, ym: Any) -> Any:
            doc_ids = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
            hb, sb, ht, st = compute_wave128_sign_hashes_jax(xm, doc_ids, sp_rows)
            sp_sum = sp_tbl[hb] * sb[..., None] + sp_tbl[ht] * st[..., None]
            return wave128_forward_loss_from_sp_sum(hw, sp_sum, (xm, ym), cfg, aux_state=aux, flags=(True, False, False, False))

        fn = jax.jit(_eval)
        _W128_EVAL_FN_CACHE[key] = fn
    return fn


def _pack_w128_step_scalars(loss_arr: Any, params: dict[str, Any], w109_eval: Any) -> tuple[float, float, float]:
    """Read `(loss, beta_eff, attn_gamma_mean)` safely for both `a2_s2` and `flat_homodyne` readouts."""
    if "coinc_fine_raw" in params["readout"]:
        sc = pack_step_scalars_jax(loss_arr, params, w109_eval)
        return float(sc[0]), float(sc[1]), float(sc[4])
    rc = w109_eval.readout_cfg
    beta_eff = float(compute_capped_beta_eff_jax(params["readout"]["b_raw"], int(rc.d_model_ri), float(rc.beta_floor_ratio), float(rc.beta_slope), float(rc.beta_max)))
    gam_m = float(np.mean([float(jnp.mean(blk["attn_gamma_raw"].astype(jnp.float32) ** 2)) for blk in params["blocks"].values()]))
    return float(loss_arr), beta_eff, gam_m


def _eval_rep64k_w128_jax(
    params: dict[str, Any], sparse_table: Any, aux_state: dict[str, Any] | None,
    cfg: Wave128JaxModelConfig, eval_pack: tuple[torch.Tensor, torch.Tensor],
) -> dict[str, float]:
    hw = prepare_wave128_step_weights(params, aux_state, cfg, eval_mode=True)
    x_all, y_all = eval_pack
    eval_fn = _get_cached_w128_eval_fn(cfg)
    losses = [
        float(eval_fn(hw, sparse_table, aux_state, jnp.asarray(x_all[i : i + 2].numpy(), dtype=jnp.int32), jnp.asarray(y_all[i : i + 2].numpy(), dtype=jnp.int32)))
        for i in range(0, int(x_all.shape[0]), 2)
    ]
    del hw
    ce = float(np.mean(losses))
    return {"val_ce": ce, "val_ppl": float(pow(math.e, min(ce, 20.0)))}


def run_wave128_preflight(args: argparse.Namespace) -> dict[str, Any]:
    """60s `v6e-1` pre-flight check verifying `5_opt < 12%` and `Peak HBM <= 27 GiB` on `10M x 1024` table."""
    dk = str(jax.devices()[0].device_kind).lower() if HAS_JAX else "cpu"
    peak_tf = WAVE109_TPU_V6E1_BF16_TFLOPS if ("v6" in dk or "trillium" in dk) else WAVE109_TPU_V5E1_BF16_TFLOPS
    opt_cfg = Wave109JaxOptimConfig(muon_lr=float(args.muon_lr), adam_lr=float(args.adam_lr), muon_wd=float(args.muon_wd))
    mb, seq_t, b_tok = int(args.base_micro_batch), 2048, 65_536
    ga = b_tok // (mb * seq_t)
    cfg = _build_w128_cfg(args, (False, mb, seq_t, 256, "3:1"), float(args.mtp_weight))
    params = init_wave128_jax_params(cfg, seed=WAVE109_DEFAULT_SEED)
    sparse_table = init_wave128_sparse_table(cfg)
    aux_state = init_wave128_aux_state(cfg)
    opt_state, opt_meta = build_wave128_jax_train_state(params, cfg, opt_cfg)
    use_samp = str(cfg.readout_kind) == "flat_homodyne"
    step_fn = make_wave128_jax_train_step(cfg, opt_meta, k_capture=0, enable_mtp=False, use_sampled_ro=use_samp)

    rng = np.random.default_rng(128)
    x_dev = jax.device_put(rng.integers(0, 50_257, size=(ga, mb, seq_t), dtype=np.int32))
    y_dev = jax.device_put(rng.integers(0, 50_257, size=(ga, mb, seq_t), dtype=np.int32))
    rkey = jax.random.PRNGKey(128)
    sched = (jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.0], dtype=jnp.float32), rkey)

    t_c0 = time.perf_counter()
    params, sparse_table, opt_state, loss_arr, _ = step_fn(params, sparse_table, opt_state, aux_state, (x_dev, y_dev), sched)
    jax.block_until_ready(loss_arr)
    compile_s = time.perf_counter() - t_c0

    t0 = time.perf_counter()
    for _ in range(WAVE128_PREFLIGHT_TIMED_STEPS):
        params, sparse_table, opt_state, loss_arr, _ = step_fn(params, sparse_table, opt_state, aux_state, (x_dev, y_dev), sched)
    jax.block_until_ready(loss_arr)
    step_ms = 1000.0 * (time.perf_counter() - t0) / float(WAVE128_PREFLIGHT_TIMED_STEPS)

    # Zero-DCE fwd+bwd timing (excludes dense Muon/AdamW + indexed-sparse scatter)
    bos_id, sp_rows = int(unwrap_w128_to_w109_cfg(cfg).bos_token_id), int(cfg.sparse_rows)

    @jax.jit
    def _fb_only(p: dict[str, Any], st: Any, aux: dict[str, Any] | None, xm_all: Any, ym_all: Any, rk_in: Any) -> tuple[Any, Any]:
        hw, vjp_fn = jax.vjp(lambda q: prepare_wave128_step_weights(q, aux, cfg, eval_mode=False), p)
        vg = jax.value_and_grad(lambda w, sp, x, y, rk: wave128_forward_loss_from_sp_sum(w, sp, (x, y), cfg, aux_state=aux, flags=(False, False, False, use_samp), step_extra=(None, rk)), argnums=(0, 1))
        ig = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hw)
        sks = jax.random.split(rk_in, xm_all.shape[0])

        def _body(c: tuple[Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any], Any]:
            xm, ym, rk = xs
            d_id = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
            hb, sb, ht, st_ = compute_wave128_sign_hashes_jax(xm, d_id, sp_rows)
            sp_s = st[hb] * sb[..., None] + st[ht] * st_[..., None]
            lm, (gm, gsp) = vg(hw, sp_s, xm, ym, rk)
            return (c[0] + lm, jax.tree_util.tree_map(lambda a, g: a + g.astype(jnp.float32), c[1], gm)), jnp.sum(gsp.astype(jnp.float32) ** 2)

        (ls, gs), sp_gn = jax.lax.scan(_body, (jnp.array(0.0, dtype=jnp.float32), ig), (xm_all, ym_all, sks))
        (gr,) = vjp_fn(jax.tree_util.tree_map(lambda g, w: g.astype(w.dtype), gs, hw))
        return ls, sum((jnp.sum(a.astype(jnp.float32) ** 2) for a in jax.tree_util.tree_leaves(gr)), jnp.sum(sp_gn))

    ls_f, gn_f = _fb_only(params, sparse_table, aux_state, x_dev, y_dev, rkey)
    jax.block_until_ready(gn_f)
    t_fb0 = time.perf_counter()
    for _ in range(WAVE128_PREFLIGHT_TIMED_STEPS):
        ls_f, gn_f = _fb_only(params, sparse_table, aux_state, x_dev, y_dev, rkey)
    jax.block_until_ready(gn_f)
    fb_ms = 1000.0 * (time.perf_counter() - t_fb0) / float(WAVE128_PREFLIGHT_TIMED_STEPS)

    opt_ms = max(0.0, step_ms - fb_ms)
    opt_pct = 100.0 * opt_ms / max(1.0e-6, step_ms)
    tps = float(b_tok) / (step_ms / 1000.0)
    f_info = compute_wave128_analytical_flops_per_token(cfg, seq_t, b_tok)
    f_tok = float(f_info["model_flops_per_tok"])
    ef_330m = f_tok * float(args.target_tokens) / 1.0e18
    peak_bytes = float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0))
    peak_gib = peak_bytes / float(1024 ** 3)
    row = {
        "run_key": args.run_key, "device_kind": dk, "num_layers": int(args.num_layers), "readout_kind": str(args.readout_kind),
        "sparse_rows": int(args.sparse_rows), "mb": mb, "ga": ga, "compile_s": round(compile_s, 1),
        "step_ms": round(step_ms, 2), "fwd_bwd_ms": round(fb_ms, 2), "opt_5_ms": round(opt_ms, 2), "opt_5_pct": round(opt_pct, 2),
        "opt_gate_pass": bool(opt_pct < WAVE128_PREFLIGHT_OPT_CEILING_PCT),
        "peak_hbm_gib": round(peak_gib, 3), "hbm_gate_pass": bool(peak_gib <= WAVE128_PREFLIGHT_HBM_CEILING_GIB),
        "tok_per_s": round(tps, 1), "mfu_pct": round(100.0 * (tps * f_tok / 1.0e12) / peak_tf, 2),
        "model_gflops_per_tok": round(f_tok / 1.0e9, 4), "ef_330m": round(ef_330m, 4),
        "loss_step5": round(float(loss_arr), 4),
    }
    print(
        f"[W128 Preflight] {args.run_key} ({args.num_layers}L, {args.readout_kind}) | step={step_ms:.1f}ms (fb={fb_ms:.1f}ms, 5_opt={opt_ms:.1f}ms / {opt_pct:.1f}% "
        f"{'PASS' if row['opt_gate_pass'] else 'FAIL'}) | HBM={peak_gib:.2f}GiB ({'PASS' if row['hbm_gate_pass'] else 'FAIL'}) | "
        f"{tps:.0f} tok/s | GF/tok={row['model_gflops_per_tok']:.4f} | EF@330M={ef_330m:.4f}",
        flush=True,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    return row


def run_wave128_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Wave 128 `330M` speedrun + immediate in-TPU Official `10.49M` `baseline` & `carry_kv` cert."""
    if bool(args.preflight_only):
        return run_wave128_preflight(args)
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
    w128_eval = _build_w128_cfg(args, (False, 2, 2048, init_win, init_pat), float(args.mtp_weight))
    w109_eval = unwrap_w128_to_w109_cfg(w128_eval)
    opt_cfg = Wave109JaxOptimConfig(muon_lr=float(args.muon_lr), adam_lr=float(args.adam_lr), muon_wd=float(args.muon_wd))
    params = init_wave128_jax_params(w128_eval, seed=WAVE109_DEFAULT_SEED)
    sparse_table = init_wave128_sparse_table(w128_eval)
    aux_state = init_wave128_aux_state(w128_eval)
    p_info = count_wave109_parameter_breakdown(params, aux_state)
    sp_params = int(w128_eval.sparse_rows) * 2 * int(spec.d_c)
    opt_state, opt_meta = build_wave128_jax_train_state(params, w128_eval, opt_cfg)
    ema_off = Wave109AsyncManifoldCPUEmaOffloader(horizon_tokens=min(opt_cfg.ema_horizon_tokens, max(16_384_000, spec.target_tokens // 12)), async_enabled=True)
    tracker = Wave104SphericalEMeansTracker(Wave104EMeansConfig(head_vocab=WAVE105_A2_HEAD_VOCAB, num_clusters=WAVE105_A2_NUM_CLUSTERS, cluster_cap=WAVE105_A2_CLUSTER_CAP, d_model_ri=2 * int(spec.d_c), assign_step=400)) if aux_state is not None else None
    if (not DEFAULT_FINEWEB_VAL_PATH.exists()) or DEFAULT_FINEWEB_VAL_PATH.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    eval_pack = load_rep64k_or_synthetic_pack(REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=w109_eval.readout_cfg.vocab_size, val_shard_path=DEFAULT_FINEWEB_VAL_PATH)
    step0_metrics = run_step0_zero_peek_eval(lambda: _eval_rep64k_w128_jax(params, sparse_table, aux_state, w128_eval, eval_pack))

    n_shards = resolve_wave109_num_shards(spec.target_tokens, None, num_shards_override=spec.num_shards)
    shard_paths = ensure_wave109_fineweb_shards_cached(max_shards=n_shards)
    streamer: Any = EOSBestFitMultiShardStreamer(shard_paths=shard_paths) if str(args.packing_mode) == "eos_best_fit" else BOSAlignedMultiShardStreamer(shard_paths=shard_paths, packing_mode="bos_aligned_100pct", max_streams=16)
    step, tokens_seen, assigned_1, refreshed_2 = 0, 0, (aux_state is None), (aux_state is None or float(args.emeans_refresh_tau) <= 0.0)
    ema_off.update(params, tokens_seen=0)

    intent = ExperimentIntentSpec(
        run_key=spec.run_key, wave_id=str(args.wave_id), plan_id=str(args.plan_id), task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 128 {spec.run_key}: {spec.num_layers}Lx{spec.d_c} NoWY ro={args.readout_kind} pack={args.packing_mode} sp={args.sparse_rows}x{2*spec.d_c}",
        architecture_summary=f"Wave128[{spec.num_layers}L,dc={spec.d_c},NoWY,ro={args.readout_kind},sp={args.sparse_rows//1000000}Mx{2*spec.d_c}]",
        hardware_budget=f"{dk} ({peak_tf:.0f} TF)", batch_size=32, seq_len=2048,
        total_steps=max(1, spec.target_tokens // 32_768), target_tokens_M=round(float(spec.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"] + sp_params) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=int(spec.d_c), num_layers=int(spec.num_layers), schedule="w128_speedrun_wsd",
    )
    logger = StandardizedExperimentLogger(intent)
    print(format_intent_header_block(intent), end="", flush=True)
    logger.log_eval(0, {**step0_metrics, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek_verified": True})

    compiled_cache: dict[tuple[Any, ...], Any] = {}
    prefetcher: AsyncDeviceBatchPrefetcher | None = None
    active_shape: tuple[int, int, int] | None = None
    next_ema_tok = WAVE109_EMA_UPDATE_EVERY_TOKENS
    next_eval_tok = spec.eval_every_tokens if spec.eval_every_tokens > 0 else 0
    eval_history, step_tps_window, peak_hbm_gib, steps_ran = [], [], 0.0, 0
    t_run_start = time.perf_counter()
    t_win_start, win_tokens, win_excl_s = t_run_start, 0, 0.0
    rng_key = jax.random.PRNGKey(WAVE109_DEFAULT_SEED + 128)

    try:
        while tokens_seen < spec.target_tokens and (spec.smoke_steps <= 0 or steps_ran < spec.smoke_steps):
            prog = float(tokens_seen) / float(max(1, spec.target_tokens))
            mb, seq_t, ga, lr_scales_5d = resolve_wave116_step_bucket(tokens_seen, spec.target_tokens, w116_cfg)
            win_cur, pat_cur = resolve_wave109_window_stage(prog, sched_cfg, 256, "3:1")
            enable_mtp = (float(args.mtp_weight) > 0.0) and (prog < float(args.mtp_skip_tau))
            use_samp = (str(args.readout_kind) == "flat_homodyne") and (prog < float(args.full_vocab_tau))
            cap_k = 2 if (aux_state is not None and ((not assigned_1) or ((not refreshed_2) and prog >= max(0.05, float(args.emeans_refresh_tau) - 0.05)))) else 0
            want_cap = (cap_k > 0) and (step % WAVE109_KCAP_STRIDE == 0)
            bkt_key, shp_key = (mb, seq_t, ga, cap_k, win_cur, pat_cur, enable_mtp, use_samp), (mb, seq_t, ga)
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
                compiled_cache[bkt_key] = make_wave128_jax_train_step(
                    _build_w128_cfg(args, (False, mb, seq_t, win_cur, pat_cur), float(args.mtp_weight)),
                    opt_meta, k_capture=cap_k, enable_mtp=enable_mtp, use_sampled_ro=use_samp,
                )

            step += 1
            steps_ran += 1
            rng_key, step_key = jax.random.split(rng_key)
            sched_args = (jnp.array(lr_eff, dtype=jnp.float32), jnp.asarray(lr_scales_5d, dtype=jnp.float32), jnp.asarray([beta_m, mtp_eff], dtype=jnp.float32), step_key)
            params, sparse_table, opt_state, loss_arr, xc_cap = compiled_cache[bkt_key](
                params, sparse_table, opt_state, aux_state, (x_dev, y_dev), sched_args
            )
            tokens_seen += step_toks
            if did_compile:
                jax.block_until_ready(loss_arr)
                win_excl_s += time.perf_counter() - t_c0
                peak_hbm_gib = max(peak_hbm_gib, float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / float(1024 ** 3))
                print(f"[W128 Compile] bkt={bkt_key} ({time.perf_counter()-t_c0:.1f}s) | hbm={peak_hbm_gib:.2f}GiB | loss={float(loss_arr):.4f}", flush=True)
            else:
                win_tokens += step_toks

            if want_cap and aux_state is not None and tracker is not None:
                tracker.update_from_batch(np.asarray(jax.device_get(xc_cap), dtype=np.float32), y_np[:cap_k], step)
            if (not assigned_1) and aux_state is not None and tracker is not None and tokens_seen >= spec.emeans_assign_tokens:
                ema_off.wait_pending()
                params, opt_state, aux_state, a_m = apply_a2s2_emeans_assignment_step(params, opt_state, aux_state, tracker, ema_off)
                assigned_1 = True
                compiled_cache.clear()
                print(f"[W128 e-means ASSIGN-1 @ step {step}] {json.dumps(a_m)}", flush=True)
            elif assigned_1 and (not refreshed_2) and aux_state is not None and tracker is not None and prog >= float(args.emeans_refresh_tau):
                ema_off.wait_pending()
                params, opt_state, aux_state, a_m2 = apply_a2s2_emeans_assignment_step(params, opt_state, aux_state, tracker, ema_off)
                refreshed_2 = True
                compiled_cache.clear()
                print(f"[W128 e-means REFRESH @ step {step}] {json.dumps(a_m2)}", flush=True)

            if tokens_seen >= next_ema_tok or tokens_seen >= spec.target_tokens:
                ema_off.update(params, tokens_seen=tokens_seen)
                while next_ema_tok <= tokens_seen:
                    next_ema_tok += WAVE109_EMA_UPDATE_EVERY_TOKENS

            if step % spec.log_every == 0 or tokens_seen >= spec.target_tokens or (spec.smoke_steps > 0 and steps_ran == spec.smoke_steps):
                loss_f, beta_eff, gam_m = _pack_w128_step_scalars(loss_arr, params, w109_eval)
                now_t = time.perf_counter()
                tps_w = float(win_tokens) / max(1.0e-3, (now_t - t_win_start) - win_excl_s)
                step_tps_window.append(tps_w)
                if len(step_tps_window) > 16:
                    step_tps_window.pop(0)
                t_win_start, win_tokens, win_excl_s = now_t, 0, 0.0
                print(
                    f"step={step:5d} tok={tokens_seen:10d} B={step_toks//1024:3d}K tau={prog:.3f} lr_m={lr_eff:.4f} "
                    f"mtp={int(enable_mtp)} samp={int(use_samp)} loss={loss_f:.4f} beta={beta_eff:.2f} gam={gam_m:.4f} tps={tps_w:.0f} skip={int(opt_state['skipped_steps'])}",
                    flush=True,
                )
                logger.log_step(step, loss_f, tps_w, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

            if spec.eval_every_tokens > 0 and tokens_seen >= next_eval_tok and tokens_seen < spec.target_tokens:
                t_e0 = time.perf_counter()
                ev = _eval_rep64k_w128_jax(params, sparse_table, aux_state, _build_w128_cfg(args, (False, 2, 2048, win_cur, pat_cur), 0.0), eval_pack)
                win_excl_s += time.perf_counter() - t_e0
                eval_history.append({"step": step, "tokens_seen": tokens_seen, **ev})
                logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
                print(f"[W128 Eval @ step {step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} PPL={ev['val_ppl']:.2f}", flush=True)
                while next_eval_tok <= tokens_seen:
                    next_eval_tok += spec.eval_every_tokens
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
    fin_c = _build_w128_cfg(args, (False, 2, 2048, fin_win, fin_pat), 0.0)
    ema_off.wait_pending()
    ema_params = retract_wave126_real_stiefel_ema(ema_off.export_params())
    ema_off.close()
    raw_final = _eval_rep64k_w128_jax(params, sparse_table, aux_state, fin_c, eval_pack)
    ema_final = _eval_rep64k_w128_jax(ema_params, sparse_table, aux_state, fin_c, eval_pack)
    del params
    gc.collect()

    # In-TPU Official 10.49M FineWeb Shard-0 Certification (`baseline` + `carry_kv`, zero 20.5 GB transfer!)
    off_base, off_carry = None, None
    if not bool(args.skip_official_10m):
        hw_ema = prepare_wave128_step_weights(ema_params, aux_state, fin_c, eval_mode=True)
        base_fn, carry_fn, init_c_fn = make_wave128_tpu_eval_fns(fin_c)
        eval_st = (hw_ema, sparse_table, aux_state)
        v_valid = int(w109_eval.readout_cfg.vocab_size)
        off_base = evaluate_wave128_official_10m_tpu(
            base_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), int(args.eval_batch_baseline), 2048), v_valid, "baseline"
        )
        print(f"[W128 TPU Cert] {spec.run_key} Off10M[baseline]={off_base['ce']:.6f} (PPL={off_base['ppl']:.2f}, Top1={off_base['top1']:.2f}%, {off_base['tok_per_s']:.0f} tok/s)", flush=True)
        off_carry = evaluate_wave128_official_10m_tpu(
            carry_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), int(args.eval_batch_carry), 2048), v_valid, "carry_kv", init_c_fn
        )
        print(f"[W128 TPU Cert] {spec.run_key} Off10M[carry_kv]={off_carry['ce']:.6f} (PPL={off_carry['ppl']:.2f}, Top1={off_carry['top1']:.2f}%, {off_carry['tok_per_s']:.0f} tok/s)", flush=True)
        del hw_ema, base_fn, carry_fn, eval_st

    steady_tps = float(np.median(step_tps_window[-8:])) if step_tps_window else 0.0
    f_info = compute_wave128_analytical_flops_per_token(fin_c, 2048, 65_536)
    f_tok = float(f_info["model_flops_per_tok"])
    ef_tot = f_tok * float(tokens_seen) / 1.0e18
    mfu_pct = 100.0 * (steady_tps * f_tok / 1.0e12) / peak_tf
    logger.log_eval(step, {**ema_final, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k", "tok_per_s": steady_tps})
    res = {
        "run_key": spec.run_key, "wave": str(args.wave_id), "device_kind": dk,
        "num_layers": int(spec.num_layers), "d_c": int(spec.d_c), "wy_kind": "none",
        "readout_kind": str(args.readout_kind), "packing_mode": str(args.packing_mode),
        "sparse_rows": int(args.sparse_rows), "sparse_dim": 2 * int(spec.d_c), "sparse_lr": float(args.sparse_lr),
        "sampled_neg_k": int(args.sampled_neg_k), "full_vocab_tau": float(args.full_vocab_tau),
        "params_breakdown": {**p_info, "sparse_table_params": sp_params},
        "flops_breakdown": f_info, "model_flops_per_tok": round(f_tok, 1), "total_ef": round(ef_tot, 4),
        "tokens_seen": int(tokens_seen), "steps": int(step), "skipped_nan_steps": skipped_nan,
        "train_wall_s": round(train_wall_s, 2), "total_wall_s": round(time.perf_counter() - t_run_start, 2),
        "steady_tok_per_s": round(steady_tps, 2), "model_mfu_pct": round(mfu_pct, 3), "peak_hbm_gib": round(peak_hbm_gib, 3),
        "iso_ema_final": compute_manifold_orthogonality_errors(ema_params),
        "rep64k_step0": step0_metrics, "rep64k_final_raw": raw_final, "rep64k_ema_final": ema_final,
        "official_10m_baseline": off_base, "official_10m_carry_kv": off_carry,
        "corpus_coverage": streamer.corpus_coverage_stats(),
        "eval_history": eval_history, "completed": True, "run_state": "COMPLETED",
    }
    logger.finalize(extra_summary=res)
    spec.json_out.parent.mkdir(parents=True, exist_ok=True)
    spec.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[W128 DONE] {spec.run_key} ema={ema_final['val_ce']:.4f} Off10M_base={off_base['ce'] if off_base else 0.0:.4f} Off10M_carry={off_carry['ce'] if off_carry else 0.0:.4f} EF={ef_tot:.4f} wall={train_wall_s/60:.1f}m", flush=True)
    return res


def main() -> None:
    """CLI entrypoint for Wave 128 Full-Width Sparse + Sampled Readout Speedrun Runner."""
    ap = argparse.ArgumentParser(description="Wave 128 Sub-0.225 EF Speedrun TPU Runner")
    ap.add_argument("--run-key", type=str, required=True)
    ap.add_argument("--wave-id", type=str, default="W128")
    ap.add_argument("--plan-id", type=str, default="EXPERIMENT_PLAN_147")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--d-c", type=int, default=512)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--mlp-expansion", type=float, default=3.0)
    ap.add_argument("--attn-real-dim", type=int, default=512)
    ap.add_argument("--attn-complex-heads", type=int, default=4)
    ap.add_argument("--mlp-real-dim", type=int, default=3072)
    ap.add_argument("--block-q", type=int, default=WAVE128_DEFAULT_BLOCK_Q)
    ap.add_argument("--block-k", type=int, default=WAVE128_DEFAULT_BLOCK_K)
    ap.add_argument("--vac-scale", type=float, default=WAVE125_B1POLY_VAC_SCALE)
    ap.add_argument("--mlp-qt-mode", type=str, default=WAVE126_DEFAULT_MLP_QT_MODE, choices=WAVE126_VALID_QT_MODES)
    ap.add_argument("--mtp-skip-tau", type=float, default=WAVE126_DEFAULT_MTP_SKIP_TAU)
    ap.add_argument("--readout-kind", type=str, default="a2_s2", choices=WAVE128_VALID_READOUT_KINDS)
    ap.add_argument("--sampled-neg-k", type=int, default=WAVE128_DEFAULT_SAMPLED_NEG_K)
    ap.add_argument("--full-vocab-tau", type=float, default=WAVE128_DEFAULT_FULL_VOCAB_TAU)
    ap.add_argument("--packing-mode", type=str, default="bos_aligned_100pct", choices=WAVE128_VALID_PACKING_MODES)
    ap.add_argument("--sparse-rows", type=int, default=WAVE128_DEFAULT_SPARSE_ROWS)
    ap.add_argument("--sparse-lr", type=float, default=WAVE128_SPARSE_LR_DEFAULT)
    ap.add_argument("--sparse-out-lambda-init", type=float, default=WAVE128_SPARSE_OUT_LAMBDA_INIT)
    ap.add_argument("--num-ve-banks", type=int, default=8)
    ap.add_argument("--rope-base", type=float, default=4096.0)
    ap.add_argument("--window-stages", type=str, default=WAVE110_DEFAULT_WINDOW_STAGES)
    ap.add_argument("--mtp-weight", type=float, default=WAVE128_DEFAULT_MTP_WEIGHT)
    ap.add_argument("--muon-lr", type=float, default=WAVE128_DEFAULT_MUON_LR)
    ap.add_argument("--adam-lr", type=float, default=WAVE128_DEFAULT_ADAM_LR)
    ap.add_argument("--muon-wd", type=float, default=WAVE128_DEFAULT_MUON_WD)
    ap.add_argument("--wsd-cooldown-frac", type=float, default=0.65)
    ap.add_argument("--min-lr-ratio", type=float, default=WAVE128_DEFAULT_MIN_LR_RATIO)
    ap.add_argument("--decay-shape", type=str, default=WAVE116_DEFAULT_DECAY_SHAPE, choices=WAVE116_VALID_DECAY_SHAPES)
    ap.add_argument("--lr-scale-mode", type=str, default=WAVE116_DEFAULT_LR_SCALE_MODE, choices=WAVE116_VALID_LR_SCALE_MODES)
    ap.add_argument("--batch-stages", type=str, default=WAVE128_DEFAULT_BATCH_STAGES)
    ap.add_argument("--emeans-refresh-tau", type=float, default=WAVE128_DEFAULT_EMEANS_REFRESH_TAU)
    ap.add_argument("--base-micro-batch", type=int, default=2)
    ap.add_argument("--target-tokens", type=int, default=WAVE128_DEFAULT_TARGET_TOKENS)
    ap.add_argument("--num-shards", type=int, default=7)
    ap.add_argument("--eval-every-tokens", type=int, default=100_000_000)
    ap.add_argument("--save-every-tokens", type=int, default=0)
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--skip-official-10m", action="store_true")
    ap.add_argument("--max-eval-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    ap.add_argument("--eval-batch-baseline", type=int, default=4)
    ap.add_argument("--eval-batch-carry", type=int, default=4)
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/tmp/w128_ckpts"))
    ap.add_argument("--json-out", "--out-json", dest="json_out", type=Path, required=True)
    args = ap.parse_args()
    run_wave128_training(args)


if __name__ == "__main__":
    main()
