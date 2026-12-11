#!/usr/bin/env python3
"""Wave 107 JAX/Pallas TPU `v5e-1` Runner: True Riemannian `StiefelMuon` + Complex-Unitary Polar CPU EMA.

When to Use This Script:
- Train `12L + A2+S2` (`remat="none"`) or `12L + S2` on Colab TPU `v5e-1` using Wave 107's
  exact tangent-space Riemannian `StiefelMuon`, `scale=1.0` on Stiefel leaves, `NS-2` exact
  retraction, fixed `compact_wy` bucketing, and full unitary-retracted CPU EMA (`Wave107ManifoldCPUEmaOffloader`).

Why It Was Built & Provenance (`Wave 107` / `EXPERIMENT_PLAN_127.md` / Rule 6):
- Composes Wave 106's audited `12L + A2+S2` model/readout & schedule with Wave 107's Riemannian
  optimizer and manifold CPU EMA without modifying frozen legacy or Waves 95-106 files.
"""

from __future__ import annotations

import argparse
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
from qdlblocks_jax.wave103_pallas_quantum_gpt import (  # noqa: E402
    _flatten_params,
    _leaf_to_torch_tensor,
    count_wave103_parameter_breakdown,
)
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
    Wave106JaxOptimConfig,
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
    make_wave107_jax_train_step,
)
from scripts.run_wave103_jax_pallas_scaling import (  # noqa: E402
    REP64K_CANONICAL_SEQ_LEN,
    ensure_official_fineweb_shards_cached,
    extract_streamer_state,
    format_cooldown_ckpt_name,
    resolve_resume_num_shards,
)
from scripts.run_wave106_jax_scaling import (  # noqa: E402
    WAVE106_TPU_V5E1_BF16_TFLOPS,
    Wave106RunSpec,
    _build_model_cfg,
    _compute_w106_wsd_lr,
    _eval_rep64k_ce_jax,
    _extract_scalars,
    _sample_micro_batch_np,
    parse_args,
    resolve_wave106_schedule_bucket,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_127.md Section 3
# ==============================================================================
WAVE107_TPU_V5E1_BF16_TFLOPS: float = WAVE106_TPU_V5E1_BF16_TFLOPS
WAVE107_DEFAULT_SEED: int = 1337


def _save_resumable_bundle(
    path: Path, params: dict[str, Any], opt_state: dict[str, Any], aux_state: dict[str, Any] | None,
    ema_off: Wave107ManifoldCPUEmaOffloader, streamer: BOSAlignedMultiShardStreamer, meta: dict[str, Any],
) -> None:
    """Zero-OOM `bf16` torch.Tensor resumable bundle save (`7` args <= 8)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "params": {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(params).items()},
        "opt_state": {
            "step": int(opt_state["step"]),
            "skipped_steps": int(opt_state.get("skipped_steps", 0)),
            "muon_buf": {k: _leaf_to_torch_tensor(v) for k, v in opt_state["muon_buf"].items()},
            "adam_m": {k: _leaf_to_torch_tensor(v) for k, v in opt_state["adam_m"].items()},
            "adam_v": {k: _leaf_to_torch_tensor(v) for k, v in opt_state["adam_v"].items()},
        },
        "aux_state": ({k: _leaf_to_torch_tensor(v) for k, v in aux_state.items()} if aux_state is not None else None),
        "ema_state": ema_off.pack_as_torch_tensors(),
        "streamer_state": extract_streamer_state(streamer),
        "meta": dict(meta),
    }
    torch.save(blob, str(path))
    del blob
    gc.collect()


def run_wave107_training(spec: Wave106RunSpec) -> dict[str, Any]:
    """Run one complete Wave 107 TPU `v5e-1` training job with Riemannian `StiefelMuon` & Manifold EMA."""
    cfg = _build_model_cfg(spec, ste_active=False)
    opt_cfg = Wave106JaxOptimConfig(muon_lr=float(spec.muon_lr), adam_lr=float(spec.adam_lr))
    lrs = resolve_wave106_effective_lrs(cfg, opt_cfg)
    params = init_wave106_jax_params(cfg, seed=WAVE107_DEFAULT_SEED)
    aux_state = init_wave106_aux_state(cfg)
    p_info = count_wave103_parameter_breakdown(params, aux_state)
    opt_state, opt_meta = build_wave107_jax_train_state(params, cfg, opt_cfg)
    ema_off = Wave107ManifoldCPUEmaOffloader(horizon_tokens=WAVE105_EMA_HORIZON_TOKENS)
    ema_off.update(params, tokens_seen=0)
    tracker = (
        Wave104SphericalEMeansTracker(
            Wave104EMeansConfig(
                head_vocab=WAVE105_A2_HEAD_VOCAB, num_clusters=WAVE105_A2_NUM_CLUSTERS, cluster_cap=WAVE105_A2_CLUSTER_CAP, assign_step=400
            )
        )
        if spec.arm == "a2s2"
        else None
    )

    if (not DEFAULT_FINEWEB_VAL_PATH.exists()) or DEFAULT_FINEWEB_VAL_PATH.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    eval_pack = load_rep64k_or_synthetic_pack(
        REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=cfg.readout_cfg.vocab_size, val_shard_path=DEFAULT_FINEWEB_VAL_PATH
    )
    with _TrainingShardReadSpy() as spy:
        step0_metrics = _eval_rep64k_ce_jax(params, aux_state, cfg, eval_pack)
    if spy.violations:
        raise RuntimeError(f"Step-0 zero-data-peek violated: {spy.violations}")

    n_shards = resolve_resume_num_shards(spec.target_tokens, None)
    train_paths = ensure_official_fineweb_shards_cached(max_shards=n_shards)
    streamer = BOSAlignedMultiShardStreamer(shard_paths=train_paths, packing_mode="bos_aligned_100pct", max_streams=16)

    intent = ExperimentIntentSpec(
        run_key=spec.run_key,
        wave_id="W107",
        plan_id="EXPERIMENT_PLAN_127",
        task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 107 Riemannian StiefelMuon + Manifold EMA arm={spec.arm} {spec.num_layers}L muon_lr={spec.muon_lr}",
        architecture_summary=f"Wave107RiemJaxGPT[{spec.arm},{spec.num_layers}L,{spec.remat_policy}]",
        hardware_budget="TPU v5e-1 (197 TF, 16.91GB)",
        batch_size=32,
        seq_len=2048,
        total_steps=max(1, int(spec.target_tokens // 65_536)),
        target_tokens_M=round(float(spec.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"]) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=int(cfg.d_c),
        num_layers=int(cfg.num_layers),
        schedule="wave107_riemannian_stiefel_muon_ramp_wsd",
    )
    logger = StandardizedExperimentLogger(intent)
    print(format_intent_header_block(intent), end="", flush=True)
    iso0 = compute_manifold_orthogonality_errors(params)
    print(
        f"[W107 Step 0] Rep64K CE={step0_metrics['val_ce']:.4f} PPL={step0_metrics['val_ppl']:.2f} | "
        f"muon_lr_eff={lrs['muon_lr']:.5f} iso0={iso0['max_iso_err']:.5f} (0 shard reads)",
        flush=True,
    )
    logger.log_eval(0, {**step0_metrics, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek_verified": True})

    compiled_cache: dict[tuple[int, int, int, bool, int], Any] = {}
    step, tokens_seen = 0, 0
    next_ema_tok, next_eval_tok = WAVE105_EMA_UPDATE_EVERY_TOKENS, int(spec.eval_every_tokens)
    assigned_emeans, saved_plateau = False, False
    saved_cd_fracs: set[float] = set()
    eval_history: list[dict[str, Any]] = []
    step_tps_window: list[float] = []
    peak_hbm_gb = 0.0
    t_run_start = time.perf_counter()
    t_win_start, win_tokens, win_excl_s = t_run_start, 0, 0.0
    w105_opt_cfg = opt_cfg.to_w105_opt_cfg()

    while tokens_seen < spec.target_tokens:
        prog = float(tokens_seen) / float(max(1, spec.target_tokens))
        mb, seq_t, ga, lr_scale = resolve_wave106_schedule_bucket(prog, spec.enable_batch_ramp)
        ste_now = bool(spec.enable_int8_ste and prog >= float(spec.int8_ste_start_frac))
        cap_k = int(spec.k_capture) if (spec.arm == "a2s2" and not assigned_emeans) else 0
        bkt_key = (mb, seq_t, ga, ste_now, cap_k)
        if bkt_key not in compiled_cache:
            t_c0 = time.perf_counter()
            cur_cfg = _build_model_cfg(spec, ste_active=ste_now)
            compiled_cache[bkt_key] = make_wave107_jax_train_step(cur_cfg, opt_meta, k_capture=cap_k)
            x_w, y_w = _sample_micro_batch_np(streamer, step, mb, seq_t, ga)
            params, opt_state, loss_arr, xc_cap = compiled_cache[bkt_key](
                params, opt_state, aux_state, jnp.asarray(x_w), jnp.asarray(y_w),
                jnp.array(_compute_w106_wsd_lr(tokens_seen, spec.target_tokens, spec.wsd_cooldown_frac) * lr_scale, dtype=jnp.float32),
                jnp.array(compute_token_beta_mult(tokens_seen, w105_opt_cfg), dtype=jnp.float32),
            )
            jax.block_until_ready(loss_arr)
            c_dt = time.perf_counter() - t_c0
            win_excl_s += c_dt
            stats = jax.devices()[0].memory_stats() or {}
            peak_hbm_gb = max(peak_hbm_gb, float(stats.get("peak_bytes_in_use", 0)) / 1.0e9)
            step += 1
            tokens_seen += mb * seq_t * ga
            if tracker is not None and not assigned_emeans:
                tracker.update_from_batch(np.asarray(jax.device_get(xc_cap), dtype=np.float32), y_w[:cap_k], step)
            print(f"[W107 Compile] bucket={bkt_key} ({c_dt:.1f}s) | peak_hbm={peak_hbm_gb:.3f}GB | loss={float(loss_arr):.4f}", flush=True)
            continue

        x_np, y_np = _sample_micro_batch_np(streamer, step, mb, seq_t, ga)
        step += 1
        step_toks = mb * seq_t * ga
        lr_eff = _compute_w106_wsd_lr(tokens_seen, spec.target_tokens, spec.wsd_cooldown_frac) * lr_scale
        beta_m = compute_token_beta_mult(tokens_seen, w105_opt_cfg)
        params, opt_state, loss_arr, xc_cap = compiled_cache[bkt_key](
            params, opt_state, aux_state, jnp.asarray(x_np), jnp.asarray(y_np),
            jnp.array(lr_eff, dtype=jnp.float32), jnp.array(beta_m, dtype=jnp.float32),
        )
        if (step % spec.log_every == 0) or (cap_k > 0) or (tokens_seen + step_toks >= next_ema_tok) or (tokens_seen + step_toks >= spec.target_tokens):
            jax.block_until_ready(loss_arr)
        tokens_seen += step_toks
        win_tokens += step_toks

        if tracker is not None and (not assigned_emeans) and aux_state is not None:
            tracker.update_from_batch(np.asarray(jax.device_get(xc_cap), dtype=np.float32), y_np[:cap_k], step)
            if tokens_seen >= int(spec.emeans_assign_tokens):
                params, opt_state, aux_state, a_metrics = apply_a2s2_emeans_assignment_step(params, opt_state, aux_state, tracker, ema_off)
                assigned_emeans = True
                compiled_cache.clear()
                print(f"[W107 e-means ASSIGN @ step {step} tok={tokens_seen}] {json.dumps(a_metrics)}", flush=True)

        if tokens_seen >= next_ema_tok or tokens_seen >= spec.target_tokens:
            ema_off.update(params, tokens_seen=tokens_seen)
            while next_ema_tok <= tokens_seen:
                next_ema_tok += WAVE105_EMA_UPDATE_EVERY_TOKENS

        if step % spec.log_every == 0 or tokens_seen >= spec.target_tokens:
            loss_f = float(loss_arr)
            if not math.isfinite(loss_f):
                from qdlblocks_jax.wave103_pallas_quantum_gpt import _flatten_params, _leaf_to_torch_tensor
                flat_dbg = _flatten_params(params)
                bad = [k for k, v in flat_dbg.items() if not np.all(np.isfinite(_leaf_to_torch_tensor(v).float().numpy()))]
                top_m = sorted(((float(np.max(np.abs(_leaf_to_torch_tensor(v).float().numpy()))), k) for k, v in flat_dbg.items() if k not in bad), reverse=True)[:5]
                print(f"[W107 NaN DIAG step={step}] nonfinite_leaves={bad[:8]} top_max_abs={[(round(x, 3), k) for x, k in top_m]}", flush=True)
                raise RuntimeError(f"NaN/Inf loss detected at step={step} tokens={tokens_seen} muon_lr={spec.muon_lr}!")
            beta_eff, g_r, g_f = _extract_scalars(params, cfg)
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
                f"loss={loss_f:.4f} beta={beta_eff:.2f} g_r={g_r:.3f} g_f={g_f:.3f} tps={tps_win:.0f} ste={int(ste_now)} skip={n_skip}",
                flush=True,
            )
            logger.log_step(step, loss_f, tps_win, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

        if spec.plateau_resume_frac > 0.0 and (not saved_plateau) and (float(tokens_seen) / float(spec.target_tokens)) >= spec.plateau_resume_frac:
            p_path = spec.ckpt_dir / f"{spec.run_key}_plateau.resume.pt"
            _save_resumable_bundle(p_path, params, opt_state, aux_state, ema_off, streamer, {"step": step, "tokens_seen": tokens_seen})
            saved_plateau = True
            print(f"[W107 Plateau Resume Saved] {p_path} @ step={step} tok={tokens_seen}", flush=True)

        for cf in spec.cooldown_ckpt_fracs:
            if cf not in saved_cd_fracs and (float(tokens_seen) / float(spec.target_tokens)) >= cf:
                cd_path = spec.ckpt_dir / format_cooldown_ckpt_name(spec.run_key, cf)
                p_q = quantize_wave104_readout_int8_(params) if ste_now else params
                p_save = load_wave104_int8_tables_(p_q, export_wave104_int8_tables(p_q)) if ste_now else params
                save_wave106_checkpoint_as_torch_pt(p_save, _build_model_cfg(spec, ste_active=ste_now), cd_path, aux_state=aux_state)
                saved_cd_fracs.add(cf)
                print(f"[W107 Cooldown Ckpt] {cd_path}", flush=True)

        if tokens_seen >= next_eval_tok and tokens_seen < spec.target_tokens:
            t_ev0 = time.perf_counter()
            ev = _eval_rep64k_ce_jax(params, aux_state, _build_model_cfg(spec, ste_active=ste_now), eval_pack)
            iso_cur = compute_manifold_orthogonality_errors(params)
            win_excl_s += time.perf_counter() - t_ev0
            eval_history.append({"step": step, "tokens_seen": tokens_seen, "max_iso_err": iso_cur["max_iso_err"], **ev})
            print(f"[W107 Eval step={step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} PPL={ev['val_ppl']:.2f} iso={iso_cur['max_iso_err']:.5f}", flush=True)
            logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
            while next_eval_tok <= tokens_seen:
                next_eval_tok += int(spec.eval_every_tokens)

    ste_fin = bool(spec.enable_int8_ste)
    fin_cfg = _build_model_cfg(spec, ste_active=ste_fin)
    p_fin = quantize_wave104_readout_int8_(params) if ste_fin else params
    p_fin = load_wave104_int8_tables_(p_fin, export_wave104_int8_tables(p_fin)) if ste_fin else p_fin
    fin_ckpt = spec.ckpt_dir / f"{spec.run_key}_final.pt"
    save_wave106_checkpoint_as_torch_pt(p_fin, fin_cfg, fin_ckpt, aux_state=aux_state)
    ev_raw = _eval_rep64k_ce_jax(p_fin, aux_state, fin_cfg, eval_pack)
    iso_raw = compute_manifold_orthogonality_errors(p_fin)

    ema_p = ema_off.export_params()
    if ste_fin:
        ema_p = quantize_wave104_readout_int8_(ema_p)
        ema_p = load_wave104_int8_tables_(ema_p, export_wave104_int8_tables(ema_p))
    ema_ckpt = spec.ckpt_dir / f"{spec.run_key}_ema_final.pt"
    save_wave106_checkpoint_as_torch_pt(ema_p, fin_cfg, ema_ckpt, aux_state=aux_state)
    ev_ema = _eval_rep64k_ce_jax(ema_p, aux_state, fin_cfg, eval_pack)
    iso_ema = compute_manifold_orthogonality_errors(ema_p)

    beta_fin, g_r_fin, g_f_fin = _extract_scalars(p_fin, fin_cfg)
    med_tps = float(np.median(step_tps_window)) if step_tps_window else 0.0
    fl = compute_wave106_analytical_flops_per_token(fin_cfg, 2048, 65_536)
    out = {
        "run_key": spec.run_key,
        "wave": "W107",
        "optimizer": "riemannian_stiefel_muon_ns2_manifold_ema",
        "arm": spec.arm,
        "num_layers": int(spec.num_layers),
        "resid_scale": float(fin_cfg.resid_scale),
        "remat_policy": str(spec.remat_policy),
        "muon_lr_base": float(spec.muon_lr),
        "muon_lr_eff": round(float(lrs["muon_lr"]), 6),
        "adam_lr_base": float(spec.adam_lr),
        "beta_max": float(spec.beta_max),
        "coinc_max": float(spec.coinc_max),
        "coinc_fine_max": float(spec.coinc_fine_max),
        "tokens_seen": int(tokens_seen),
        "steps": int(step),
        "skipped_nan_steps": int(opt_state.get("skipped_steps", 0)),
        "wall_s": round(time.perf_counter() - t_run_start, 2),
        "steady_tok_per_s": round(med_tps, 2),
        "model_mfu_pct": round(100.0 * (med_tps * fl["model_flops_per_tok"] / 1.0e12) / WAVE107_TPU_V5E1_BF16_TFLOPS, 3),
        "exec_mfu_pct": round(100.0 * (med_tps * fl["executed_flops_per_tok"] / 1.0e12) / WAVE107_TPU_V5E1_BF16_TFLOPS, 3),
        "peak_hbm_gb": round(peak_hbm_gb, 4),
        "beta_eff_final": round(beta_fin, 3),
        "gamma_coinc_final": round(g_r_fin, 4),
        "gamma_fine_final": round(g_f_fin, 4),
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
    print(
        f"[W107 DONE] {spec.run_key} | muon_lr={spec.muon_lr} | raw={ev_raw['val_ce']:.4f} ema={ev_ema['val_ce']:.4f} "
        f"iso_raw={iso_raw['max_iso_err']:.5f} iso_ema={iso_ema['max_iso_err']:.5f} -> {spec.json_out}",
        flush=True,
    )
    return out


if __name__ == "__main__":
    run_wave107_training(parse_args())
