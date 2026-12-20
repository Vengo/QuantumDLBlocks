#!/usr/bin/env python3
"""Wave 126 3-Minute Trillium (`v6e-1`) Profiler: `mb in {2,4,8}`, `c_sz in {64,128}`, Pallas `BQ/BK`, & 6-Bucket Anatomy.

When to Use This Script:
- Run immediately on `qdl-v6e-test` (`v6e-1`, `32 GiB` HBM, `256x256` MXUs, `1,836` INT8 TOPS) right after
  Arm 2 (`w126_qt3_sparse_500m`) completes:
  1. Sweeps `mb in {2, 4, 8}` (`T=2048, B=64K & 128K, mtp=0, qt3_mlp, real_ve_direct`) for full-step `tok/s` & HBM.
  2. Sweeps `c_sz in {64, 128}` (`d_wy_h = 64` LOCKED) on isolated `4a_real_wy` fwd+bwd + exact loss invariance.
  3. Sweeps Pallas `B1-poly` `(BLOCK_Q, BLOCK_K) in {(128, 256), (256, 256), (256, 512)}` at `T=2048`.
  4. Runs a zero-DCE `(lv, g_norm)` 6-bucket breakdown at winning `mb` to check if `64x64` `4a_real_wy` is now
     the #1 time sink on Trillium once `2_mlp_6144r` runs on `1,836` INT8 TOPS.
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

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX  # noqa: E402

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

from qdlblocks_jax.wave103_pallas_quantum_gpt import (  # noqa: E402
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    _complex_rms_norm_jax,
    _jmm,
    _quad_kerr_jax,
    _rsqrt_jax,
)
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import wave108_fused_a2s2_loss_jax  # noqa: E402
from qdlblocks_jax.wave109_optax_muon import Wave109JaxOptimConfig  # noqa: E402
from qdlblocks_jax.wave109_pallas_kernels import resolve_wave109_window_schedule  # noqa: E402
from qdlblocks_jax.wave109_pallas_model import _rope_cos_sin_w109_jax  # noqa: E402
from qdlblocks_jax.wave110_unet_mtp_and_emeans import Wave110JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave112_entangler_and_wy import Wave112JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave114_speed_model import Wave114JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave123_quadrature_and_sparse import Wave123JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave124_real_attn_b2 import WAVE124_REAL_WY_BETA_MAX, Wave124JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave125_b1poly_flagship import (  # noqa: E402
    WAVE125_B1POLY_VAC_SCALE,
    WAVE125_REAL_WY_HEAD_DIM_LOCKED,
    Wave125JaxModelConfig,
    _apply_real_half_key_shift_jax,
    _apply_real_rope_jax,
    _real_unit_norm_jax,
    real_contractive_compact_wy_chunked_jax,
)
from qdlblocks_jax.wave125_pallas_b1poly_kernel import (  # noqa: E402
    Wave125B1PolyAttnConfig,
    wave125_pallas_b1poly_flash_attention,
)
from qdlblocks_jax.wave126_fast_sparse_model import (  # noqa: E402
    Wave126JaxModelConfig,
    build_wave126_jax_train_state,
    init_wave126_aux_state,
    init_wave126_jax_params,
    make_wave126_jax_train_step,
    prepare_wave126_step_weights,
    wave126_forward_loss_from_hoisted,
)
from qdlblocks_jax.wave126_int8_qt import linear_qt_dispatch_jax  # noqa: E402
from scripts.run_wave110_v6e1_ablations import _build_w110_base_cfg, _build_w110_spec  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
W126_V6E_WARMUP: int = 2
W126_V6E_TIMED: int = 5
W126_V6E_MB_SWEEP: tuple[int, ...] = (2, 4, 8)
W126_V6E_WY_CSZ_SWEEP: tuple[int, ...] = (64, 128)
W126_V6E_PALLAS_TILE_SWEEP: tuple[tuple[int, int], ...] = ((128, 256), (256, 256), (256, 512))


def _g_norm(grads: Any) -> Any:
    return sum((jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)), jnp.array(0.0, dtype=jnp.float32))


def _time_fn(fn: Any, args_t: tuple[Any, ...]) -> float:
    out = None
    for _ in range(W126_V6E_WARMUP):
        out = fn(*args_t)
    jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(W126_V6E_TIMED):
        out = fn(*args_t)
    jax.block_until_ready(out)
    return 1000.0 * (time.perf_counter() - t0) / float(W126_V6E_TIMED)


def _make_w126_v6e_cfg(mb: int = 2, seq_len: int = 2048, bq: int = 128, bk: int = 256) -> Wave126JaxModelConfig:
    ns = argparse.Namespace(
        run_key="w126_v6e_pf", num_layers=8, d_c=1024, n_heads=16, mlp_expansion=3.0, rope_base=4096.0,
        window_stages="0.0:128:3:1,0.35:256:3:1,0.70:512:1:1", base_micro_batch=int(mb), target_tokens=500_000_000,
        num_shards=10, eval_every_tokens=100_000_000, save_every_tokens=500_000_000, resume_ckpt=None,
        log_every=100, smoke_steps=0, ckpt_dir=Path("/tmp/w126_v6e"), json_out=Path("/tmp/w126_v6e.json"),
    )
    w109_0 = _build_w110_base_cfg(_build_w110_spec(ns), (False, int(mb), int(seq_len), 512, "1:1"), 3.0)
    w109_c = replace(w109_0, remat_policy="none", num_ve_banks=8, attn_cfg=replace(w109_0.attn_cfg, block_q=int(bq), block_k=int(bk)))
    w125_c = Wave125JaxModelConfig(
        base=Wave124JaxModelConfig(
            base=Wave123JaxModelConfig(
                base=Wave114JaxModelConfig(base=Wave112JaxModelConfig(base=Wave110JaxModelConfig(base=w109_c, skip_mode="su2_cayley", mtp_weight=0.20), entangler_mode="none", wy_mode="damped"), gate_mode="damped"),
                mlp_mode="real_iso_param", bigram_buckets=262144, bigram_phases=256,
            ),
            attn_kind="b2_real_bottleneck", attn_real_dim=1024, attn_complex_heads=8, mlp_real_dim=6144, wy_kind="real_damped",
        ),
        attn_score_kind="b1_poly", vac_scale=WAVE125_B1POLY_VAC_SCALE, wy_chunk_size=64,
    )
    return Wave126JaxModelConfig(base=w125_c, mlp_qt_mode="qt3_all_int8", mtp_skip_tau=0.35, real_ve_direct=True, trigram_buckets=0)


def sweep_microbatch_v6e(seq_len: int = 2048) -> tuple[int, list[dict[str, Any]]]:
    """Sweep `mb in {2, 4, 8}` at `B=64K` and `B=128K` (`T=2048, mtp=0, qt3_mlp`) and return best `mb`."""
    rows: list[dict[str, Any]] = []
    best_mb, best_tps = 2, 0.0
    rng = np.random.default_rng(126)
    for mb in W126_V6E_MB_SWEEP:
        for b_tok in (65_536, 131_072):
            ga = max(1, int(b_tok) // (int(mb) * int(seq_len)))
            eff_bt = ga * int(mb) * int(seq_len)
            cfg = _make_w126_v6e_cfg(mb=mb, seq_len=seq_len)
            params = init_wave126_jax_params(cfg, seed=1337)
            aux = init_wave126_aux_state(cfg)
            opt_state, opt_meta = build_wave126_jax_train_state(params, cfg, Wave109JaxOptimConfig())
            step_fn = make_wave126_jax_train_step(cfg, opt_meta, k_capture=0, enable_mtp=False)
            x_m = jnp.asarray(rng.integers(1, 50_000, size=(ga, int(mb), int(seq_len)), dtype=np.int32))
            y_m = jnp.asarray(rng.integers(1, 50_000, size=(ga, int(mb), int(seq_len)), dtype=np.int32))
            lrm, lrs, ss = jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.0], dtype=jnp.float32)
            for _ in range(W126_V6E_WARMUP):
                params, opt_state, lv, _ = step_fn(params, opt_state, aux, x_m, y_m, lrm, lrs, ss)
            jax.block_until_ready(lv)
            t0 = time.perf_counter()
            for _ in range(W126_V6E_TIMED):
                params, opt_state, lv, _ = step_fn(params, opt_state, aux, x_m, y_m, lrm, lrs, ss)
            jax.block_until_ready(lv)
            step_us = (1.0e6 * (time.perf_counter() - t0) / float(W126_V6E_TIMED)) / float(eff_bt)
            tps = 1.0e6 / max(1e-6, step_us)
            hbm_gb = float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / 1.0e9
            row = {"mb": int(mb), "ga": int(ga), "batch_tokens": eff_bt, "step_us_per_tok": round(step_us, 3), "tok_per_s": round(tps, 1), "peak_hbm_gb": round(hbm_gb, 3)}
            rows.append(row)
            print(f"[v6e MB Sweep] mb={mb} ga={ga:2d} B={eff_bt//1024:3d}K | step={step_us:.2f}us tps={tps:.0f} | hbm={hbm_gb:.2f}GB", flush=True)
            if b_tok == 131_072 and tps > best_tps:
                best_tps, best_mb = tps, int(mb)
            del params, opt_state, step_fn
            gc.collect()
            jax.clear_caches()
    return best_mb, rows


def sweep_wy_csz_and_pallas_tiles(mb: int, seq_len: int = 2048) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sweep `4a_real_wy` `c_sz in {64, 128}` (`d_wy_h=64` locked) & Pallas `B1-poly` `(BQ, BK)` at winning `mb`."""
    cfg = _make_w126_v6e_cfg(mb=mb, seq_len=seq_len)
    b109 = cfg.base.base.base.base.base.base.base
    params = init_wave126_jax_params(cfg, seed=1337)
    aux = init_wave126_aux_state(cfg)
    hw = prepare_wave126_step_weights(params, aux, cfg, eval_mode=False)
    rng = np.random.default_rng(77)
    x_act = jnp.asarray(rng.standard_normal((int(mb), int(seq_len), 2048)).astype(np.float32), dtype=jnp.bfloat16)
    doc_ids = jnp.zeros((int(mb), int(seq_len)), dtype=jnp.int32)
    mb_toks = float(int(mb) * int(seq_len))
    win_sched = resolve_wave109_window_schedule(8, 512, "1:1")
    d_wy_h = WAVE125_REAL_WY_HEAD_DIM_LOCKED
    h_wy = 2048 // d_wy_h

    wy_rows: list[dict[str, Any]] = []
    ref_lv = None
    for c_sz in W126_V6E_WY_CSZ_SWEEP:
        @jax.jit
        def _wy_fn(h_w: dict[str, Any], x_in: Any, d_id: Any) -> tuple[Any, Any]:
            def _loss(hw_i: dict[str, Any], x0: Any) -> Any:
                x, dt = x0, x0.dtype
                for l_i in range(8):
                    bw = hw_i["blocks"][str(l_i)]
                    if "compact_wy_real" not in bw:
                        continue
                    wy = bw["compact_wy_real"]
                    xi = _complex_rms_norm_jax(x)
                    vr = _real_unit_norm_jax(_jmm(xi, wy["proj_k_real"].T).astype(dt).reshape(int(mb), int(seq_len), h_wy, d_wy_h))
                    gr = _jmm(xi.astype(wy["alpha_gate_proj"]["weight"].dtype), wy["alpha_gate_proj"]["weight"].T).astype(jnp.float32) * (1.0 / math.sqrt(2048.0))
                    th = wy["theta_wy"].astype(jnp.float32)
                    b_wy = jnp.swapaxes((WAVE124_REAL_WY_BETA_MAX * ((th * th) / (1.0 + th * th)))[None, None, :] * ((gr * gr) / (1.0 + gr * gr)), 1, 2)
                    y_wy = real_contractive_compact_wy_chunked_jax(jnp.swapaxes(x.reshape(int(mb), int(seq_len), h_wy, d_wy_h), 1, 2), jnp.swapaxes(vr, 1, 2), b_wy, d_id, int(c_sz))
                    x = jnp.swapaxes(y_wy, 1, 2).reshape(int(mb), int(seq_len), 2048)
                return jnp.mean(x.astype(jnp.float32) ** 2)

            lv, gs = jax.value_and_grad(_loss)(h_w, x_in)
            return lv, _g_norm(gs)

        lv0, _ = _wy_fn(hw, x_act, doc_ids)
        lv_f = float(lv0)
        if ref_lv is None:
            ref_lv = lv_f
        us = (1000.0 * _time_fn(_wy_fn, (hw, x_act, doc_ids))) / mb_toks
        wy_rows.append({"c_sz": int(c_sz), "d_wy_h": d_wy_h, "wy_us_per_tok": round(us, 3), "loss_delta_vs_c64": round(abs(lv_f - ref_lv), 6)})
        print(f"[v6e WY Sweep mb={mb}] c_sz={c_sz:3d} (d_wy_h=64) | 4a_real_wy={us:.3f} us/tok | |dL|={abs(lv_f - ref_lv):.2e}", flush=True)
        del _wy_fn

    tile_rows: list[dict[str, Any]] = []
    cos_4d, sin_4d = _rope_cos_sin_w109_jax(64, int(seq_len), x_act.dtype, float(b109.rope_base))
    for bq, bk in W126_V6E_PALLAS_TILE_SWEEP:
        try:
            @jax.jit
            def _attn_fn(h_w: dict[str, Any], x_in: Any, d_id: Any) -> tuple[Any, Any]:
                def _loss(hw_i: dict[str, Any], x0: Any) -> Any:
                    x, dt = x0, x0.dtype
                    for l_i in range(8):
                        bw, wl = hw_i["blocks"][str(l_i)], win_sched[l_i]
                        qkv = _jmm(_complex_rms_norm_jax(x), bw["qkv_proj_real"].reshape(3072, 2048).T).astype(dt).reshape(int(mb), int(seq_len), 3, 8, 128)
                        q = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(qkv[:, :, 0], 1, 2)), cos_4d, sin_4d)
                        k = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(qkv[:, :, 1], 1, 2)), cos_4d, sin_4d)
                        v = jnp.swapaxes(qkv[:, :, 2], 1, 2)
                        if wl == 0:
                            k = _apply_real_half_key_shift_jax(k, d_id)
                        vr_f = bw["vac_raw"].astype(jnp.float32)
                        vac_f = WAVE103_NORM_EPS + WAVE125_B1POLY_VAC_SCALE * (vr_f * vr_f / (1.0 + vr_f * vr_f))
                        o = wave125_pallas_b1poly_flash_attention(q, k, v, Wave125B1PolyAttnConfig(window_size=int(wl), block_q=int(bq), block_k=int(bk), use_pallas=True), (d_id, vac_f, bw["attn_gamma"]))
                        x = x + float(b109.resid_scale) * _jmm(jnp.swapaxes(o, 1, 2).reshape(int(mb), int(seq_len), 1024), bw["out_proj_real"].T).astype(dt)
                    return jnp.mean(x.astype(jnp.float32) ** 2)

                lv, gs = jax.value_and_grad(_loss)(h_w, x_in)
                return lv, _g_norm(gs)

            us = (1000.0 * _time_fn(_attn_fn, (hw, x_act, doc_ids))) / mb_toks
            tile_rows.append({"block_q": int(bq), "block_k": int(bk), "attn_us_per_tok": round(us, 3), "status": "OK"})
            print(f"[v6e Pallas Tile mb={mb}] BQ={bq:3d} BK={bk:3d} | 1_attn_b1poly={us:.3f} us/tok", flush=True)
            del _attn_fn
        except Exception as exc:
            tile_rows.append({"block_q": int(bq), "block_k": int(bk), "attn_us_per_tok": None, "status": f"ERR: {str(exc)[:120]}"})
            print(f"[v6e Pallas Tile mb={mb}] BQ={bq:3d} BK={bk:3d} | ERR: {str(exc)[:120]}", flush=True)

    del params, hw
    gc.collect()
    jax.clear_caches()
    return wy_rows, tile_rows


def profile_6bucket_v6e(mb: int, best_wy_us: float, best_attn_us: float, seq_len: int = 2048, batch_tokens: int = 131_072) -> dict[str, Any]:
    """Run zero-DCE 6-bucket breakdown at winning `mb` (`T=2048, B=128K, mtp=0, qt3_mlp`)."""
    ga = max(1, int(batch_tokens) // (int(mb) * int(seq_len)))
    eff_bt = ga * int(mb) * int(seq_len)
    cfg = _make_w126_v6e_cfg(mb=mb, seq_len=seq_len)
    b109 = cfg.base.base.base.base.base.base.base
    params = init_wave126_jax_params(cfg, seed=1337)
    aux = init_wave126_aux_state(cfg)
    opt_state, opt_meta = build_wave126_jax_train_state(params, cfg, Wave109JaxOptimConfig())
    hw = prepare_wave126_step_weights(params, aux, cfg, eval_mode=False)
    rng = np.random.default_rng(127)
    x_m = jnp.asarray(rng.integers(1, 50_000, size=(ga, int(mb), int(seq_len)), dtype=np.int32))
    y_m = jnp.asarray(rng.integers(1, 50_000, size=(ga, int(mb), int(seq_len)), dtype=np.int32))
    x_act = jnp.asarray(rng.standard_normal((int(mb), int(seq_len), 2048)).astype(np.float32), dtype=jnp.bfloat16)
    mb_toks = float(int(mb) * int(seq_len))

    @jax.jit
    def _mlp_qt3(h_w: dict[str, Any], x_in: Any) -> tuple[Any, Any]:
        def _loss(hw_i: dict[str, Any], x0: Any) -> Any:
            x, dt = x0, x0.dtype
            for l_i in range(8):
                mw = hw_i["blocks"][str(l_i)]["mlp"]
                z_r = linear_qt_dispatch_jax(_complex_rms_norm_jax(x), mw["stiefel_up_real"], "qt3_all_int8")
                x = x + float(b109.resid_scale) * linear_qt_dispatch_jax(_quad_kerr_jax(z_r, mw["kerr_thresh"], dt), mw["w_down_real"], "qt3_all_int8")
            return jnp.mean(x.astype(jnp.float32) ** 2)

        lv, gs = jax.value_and_grad(_loss)(h_w, x_in)
        return lv, _g_norm(gs)

    @jax.jit
    def _ro_fb(r_h: dict[str, Any], x_in: Any, tgt: Any) -> tuple[Any, Any]:
        rc = b109.readout_cfg

        def _loss(rh_i: dict[str, Any], h_ri: Any) -> Any:
            xc = _real_unit_norm_jax(h_ri)
            xc_p = xc.astype(rh_i["vac_proj_w"].dtype)
            vac = _jmm(xc_p, rh_i["vac_proj_w"].T)
            r_sc = (rh_i["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac * vac, axis=-1), False)).reshape(-1)
            lo_r = jnp.squeeze(_jmm(xc_p, rh_i["lo_proj_w"].T), -1) + rh_i["lo_bias"]
            r_dt = (WAVE103_LO_DETUNE_MAX * (lo_r * _rsqrt_jax(1.0 + lo_r * lo_r, False))).reshape(-1)
            return wave108_fused_a2s2_loss_jax(xc.reshape(-1, 2048), tgt.reshape(-1), rh_i, aux, (r_sc, r_dt), rc.to_w106_ro_cfg())

        lv, gs = jax.value_and_grad(_loss)(r_h, x_in)
        return lv, _g_norm(gs)

    @jax.jit
    def _full_fb(p_arg: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        inv_ga = jnp.asarray(1.0 / float(max(1, int(xm.shape[0]))), dtype=jnp.float32)
        hw_i, hvjp = jax.vjp(lambda p: prepare_wave126_step_weights(p, aux, cfg, eval_mode=False), p_arg)
        vg = jax.value_and_grad(lambda h_w, x0, y0: wave126_forward_loss_from_hoisted(h_w, x0, y0, cfg, aux_state=aux, flags=(False, False, False)))
        ig = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hw_i)

        def _body(c: tuple[Any, Any], xy: tuple[Any, Any]) -> tuple[tuple[Any, Any], None]:
            lm, gm = vg(hw_i, xy[0], xy[1])
            return (c[0] + lm, jax.tree_util.tree_map(lambda ga_v, g: ga_v + g.astype(jnp.float32), c[1], gm)), None

        (ls, gs), _ = jax.lax.scan(_body, (jnp.array(0.0, dtype=jnp.float32), ig), (xm, ym))
        (grads,) = hvjp(jax.tree_util.tree_map(lambda g, w: (g * inv_ga).astype(w.dtype), gs, hw_i))
        return ls * inv_ga, _g_norm(grads)

    t_mlp = (1000.0 * _time_fn(_mlp_qt3, (hw, x_act))) / mb_toks
    t_ro = (1000.0 * _time_fn(_ro_fb, (hw["readout"], x_act, y_m[0]))) / mb_toks
    del hw
    t_fb = (1000.0 * _time_fn(_full_fb, (params, x_m, y_m))) / float(eff_bt)

    step_fn = make_wave126_jax_train_step(cfg, opt_meta, k_capture=0, enable_mtp=False)
    lrm, lrs, ss = jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.0], dtype=jnp.float32)
    for _ in range(W126_V6E_WARMUP):
        params, opt_state, lv, _ = step_fn(params, opt_state, aux, x_m, y_m, lrm, lrs, ss)
    jax.block_until_ready(lv)
    t0 = time.perf_counter()
    for _ in range(W126_V6E_TIMED):
        params, opt_state, lv, _ = step_fn(params, opt_state, aux, x_m, y_m, lrm, lrs, ss)
    jax.block_until_ready(lv)
    t_step = (1.0e6 * (time.perf_counter() - t0) / float(W126_V6E_TIMED)) / float(eff_bt)
    hbm_gb = float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / 1.0e9
    t_opt = max(0.0, t_step - t_fb)
    t_4b = max(0.0, t_fb - (best_attn_us + t_mlp + t_ro + best_wy_us))
    buckets = {
        "1_attn_b1poly": round(best_attn_us, 3), "2_mlp_6144r_qt3": round(t_mlp, 3),
        "3_readout_a2s2": round(t_ro, 3), "4a_real_wy": round(best_wy_us, 3),
        "4b_other_realve_nomtp": round(t_4b, 3), "5_optimizer": round(t_opt, 3),
    }
    pcts = {k: round(100.0 * v / max(1e-6, t_step), 1) for k, v in buckets.items()}
    print(f"[v6e 6-Bucket mb={mb} B=128K] tps={1e6/t_step:.0f} step={t_step:.2f}us hbm={hbm_gb:.2f}GB | {buckets} | pct={pcts}", flush=True)
    return {"mb": int(mb), "batch_tokens": eff_bt, "step_us_per_tok": round(t_step, 3), "tok_per_s": round(1e6 / max(1e-6, t_step), 1), "peak_hbm_gb": round(hbm_gb, 3), "buckets_us_per_tok": buckets, "buckets_pct": pcts}


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 126 3-Min Trillium v6e-1 Profiler")
    ap.add_argument("--json-out", type=Path, required=True)
    args = ap.parse_args()
    if not HAS_JAX:
        raise RuntimeError("JAX TPU runtime is required.")
    t0 = time.perf_counter()
    best_mb, mb_rows = sweep_microbatch_v6e(2048)
    wy_rows, tile_rows = sweep_wy_csz_and_pallas_tiles(best_mb, 2048)
    c64_us = next((r["wy_us_per_tok"] for r in wy_rows if r["c_sz"] == 64), wy_rows[0]["wy_us_per_tok"])
    a128_us = next((r["attn_us_per_tok"] for r in tile_rows if r["block_q"] == 128 and r["attn_us_per_tok"] is not None), 1.0)
    six_b = profile_6bucket_v6e(best_mb, float(c64_us), float(a128_us), 2048, 131_072)
    out = {
        "device_kind": str(jax.devices()[0].device_kind), "wall_s": round(time.perf_counter() - t0, 1),
        "best_mb": best_mb, "mb_sweep": mb_rows, "wy_csz_sweep": wy_rows, "pallas_tile_sweep": tile_rows, "six_bucket_best_mb": six_b,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved v6e-1 profiler -> {args.json_out} ({out['wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
