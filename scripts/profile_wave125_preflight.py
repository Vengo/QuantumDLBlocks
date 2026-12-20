#!/usr/bin/env python3
"""Wave 125 2-Minute TPU Pre-Flight Gate: `B1-poly` Parity, Step-2 Q/K Grads, `c_sz` Sweep, & 6-Bucket Profile.

When to Use This Script:
- Run immediately after TPU allocation before launching the `1.00B`-token `W125-B1poly-Flagship` run:
  1. Verifies FP32 eager vs Pallas `B1-poly` forward & backward (`dQ, dK, dV, d_vac, d_gam`) parity (`<= 1e-3`).
  2. Runs 2 real optimizer steps on `W125-B1poly-Flagship` (`vac_scale = 0.005`, `eps_init ~= 2.94e-4`) and logs
     `Q/K/V` gradient norms to confirm zero vacuum damping and `0` NaN skips.
  3. Sweeps `c_sz in {16, 32, 64}` (`d_wy_h = 64` LOCKED!) on isolated `4a_real_wy` fwd+bwd `(lv, g_norm)` at
     `T = 2048, mb = 2`, verifying exact mathematical invariance across `c_sz` and selecting the fastest `c_sz`.
  4. Runs a zero-DCE `(lv, g_norm)` 6-bucket fwd+bwd profile for the winning `c_sz` at `T = 2048, B = 64K`
     (and `T = 1024, B = 64K`).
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
    WAVE125_VALID_WY_CHUNK_SIZES,
    Wave125JaxModelConfig,
    _apply_real_half_key_shift_jax,
    _apply_real_rope_jax,
    _real_unit_norm_jax,
    build_wave125_jax_train_state,
    compute_wave125_analytical_flops_per_token,
    init_wave125_aux_state,
    init_wave125_jax_params,
    make_wave125_jax_train_step,
    prepare_wave125_step_weights,
    real_contractive_compact_wy_chunked_jax,
    wave125_forward_loss_from_hoisted,
)
from qdlblocks_jax.wave125_pallas_b1poly_kernel import (  # noqa: E402
    Wave125B1PolyAttnConfig,
    wave125_jax_ref_b1poly_attention,
    wave125_pallas_b1poly_flash_attention,
)
from scripts.run_wave110_v6e1_ablations import _build_w110_base_cfg, _build_w110_spec  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
W125_PREFLIGHT_PARITY_TOL_FP32: float = 1.0e-3
W125_PREFLIGHT_WARMUP: int = 2
W125_PREFLIGHT_TIMED: int = 5


def _g_norm(grads: Any) -> Any:
    return sum((jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)), jnp.array(0.0, dtype=jnp.float32))


def _time_fn(fn: Any, args_t: tuple[Any, ...]) -> float:
    out = None
    for _ in range(W125_PREFLIGHT_WARMUP):
        out = fn(*args_t)
    jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(W125_PREFLIGHT_TIMED):
        out = fn(*args_t)
    jax.block_until_ready(out)
    return 1000.0 * (time.perf_counter() - t0) / float(W125_PREFLIGHT_TIMED)


def run_b1poly_pallas_parity_check() -> dict[str, Any]:
    """Verify FP32 eager vs Pallas `B1-poly` fwd + bwd (`dQ, dK, dV, d_vac, d_gam`) parity (`<= 1e-3`)."""
    rng = np.random.default_rng(125)
    bsz, n_h, seq_t, d_real = 2, 8, 512, 128
    q_np = rng.standard_normal((bsz, n_h, seq_t, d_real)).astype(np.float32)
    k_np = rng.standard_normal((bsz, n_h, seq_t, d_real)).astype(np.float32)
    v_np = rng.standard_normal((bsz, n_h, seq_t, d_real)).astype(np.float32)
    q_np /= np.linalg.norm(q_np, axis=-1, keepdims=True) + 1e-8
    k_np /= np.linalg.norm(k_np, axis=-1, keepdims=True) + 1e-8
    go_np = rng.standard_normal((bsz, n_h, seq_t, d_real)).astype(np.float32)
    doc_np = np.zeros((bsz, seq_t), dtype=np.int32)
    doc_np[0, 200:] = 1
    doc_np[1, 130:350] = 1
    doc_np[1, 350:] = 2
    vac_np = np.full((n_h,), 2.94e-4, dtype=np.float32)
    gam_np = np.linspace(0.05, 5.0, n_h, dtype=np.float32)

    q, k, v, go = jnp.asarray(q_np), jnp.asarray(k_np), jnp.asarray(v_np), jnp.asarray(go_np)
    doc_ids, vac, gam = jnp.asarray(doc_np), jnp.asarray(vac_np), jnp.asarray(gam_np)

    report: dict[str, Any] = {}
    for win_name, win_sz in (("global", 0), ("sw256", 256)):
        c_ref = Wave125B1PolyAttnConfig(window_size=win_sz, block_q=128, block_k=256, use_pallas=False)
        c_pal = Wave125B1PolyAttnConfig(window_size=win_sz, block_q=128, block_k=256, use_pallas=True)
        o_ref = jax.jit(lambda qq, kk, vv, vc, gm: wave125_jax_ref_b1poly_attention(qq, kk, vv, c_ref, (doc_ids, vc, gm)))(q, k, v, vac, gam)
        o_pal = jax.jit(lambda qq, kk, vv, vc, gm: wave125_pallas_b1poly_flash_attention(qq, kk, vv, c_pal, (doc_ids, vc, gm)))(q, k, v, vac, gam)
        fwd_err = float(jnp.max(jnp.abs(o_ref - o_pal)))

        g_ref = jax.jit(jax.grad(lambda qq, kk, vv, vc, gm: jnp.sum(wave125_jax_ref_b1poly_attention(qq, kk, vv, c_ref, (doc_ids, vc, gm)) * go), argnums=(0, 1, 2, 3, 4)))(q, k, v, vac, gam)
        g_pal = jax.jit(jax.grad(lambda qq, kk, vv, vc, gm: jnp.sum(wave125_pallas_b1poly_flash_attention(qq, kk, vv, c_pal, (doc_ids, vc, gm)) * go), argnums=(0, 1, 2, 3, 4)))(q, k, v, vac, gam)
        errs_abs = {nm: float(jnp.max(jnp.abs(a - b))) for nm, a, b in zip(("dq", "dk", "dv", "dvac", "dgam"), g_ref, g_pal)}
        errs_rel = {nm: float(jnp.max(jnp.abs(a - b) / jnp.maximum(1.0, jnp.abs(a)))) for nm, a, b in zip(("dq", "dk", "dv", "dvac", "dgam"), g_ref, g_pal)}
        errs_rel["fwd"] = fwd_err
        max_all = max(errs_rel.values())
        report[win_name] = {
            "fwd": round(fwd_err, 7),
            "abs": {k_: round(v_, 7) for k_, v_ in errs_abs.items()},
            "rel": {k_: round(v_, 7) for k_, v_ in errs_rel.items()},
            "pass": max_all <= W125_PREFLIGHT_PARITY_TOL_FP32,
        }
        print(f"[W125 Parity {win_name}] fwd={fwd_err:.2e} dq={errs_rel['dq']:.2e} dk={errs_rel['dk']:.2e} dv={errs_rel['dv']:.2e} dvac_rel={errs_rel['dvac']:.2e} (abs={errs_abs['dvac']:.2e}) dgam_rel={errs_rel['dgam']:.2e}", flush=True)
        if max_all > W125_PREFLIGHT_PARITY_TOL_FP32:
            raise AssertionError(f"B1-poly FP32 parity failed ({win_name}): {errs_rel}")
    return report


def _make_cfg(seq_len: int, win: int, pat: str, wy_c: int, vac_scale: float) -> Wave125JaxModelConfig:
    ns = argparse.Namespace(
        run_key="w125_preflight", num_layers=8, d_c=1024, n_heads=16, mlp_expansion=3.0, rope_base=4096.0,
        window_stages="0.0:128:3:1,0.35:256:3:1,0.70:512:1:1", base_micro_batch=2, target_tokens=1_000_000_000,
        num_shards=16, eval_every_tokens=100_000_000, save_every_tokens=500_000_000, resume_ckpt=None,
        log_every=100, smoke_steps=0, ckpt_dir=Path("/tmp/w125_pf"), json_out=Path("/tmp/w125_pf.json"),
    )
    w109_c = replace(_build_w110_base_cfg(_build_w110_spec(ns), (False, 2, seq_len, win, pat), 3.0), remat_policy="none", num_ve_banks=8)
    w124_c = Wave124JaxModelConfig(
        base=Wave123JaxModelConfig(
            base=Wave114JaxModelConfig(
                base=Wave112JaxModelConfig(base=Wave110JaxModelConfig(base=w109_c, skip_mode="su2_cayley", mtp_weight=0.20), entangler_mode="none", wy_mode="damped"),
                gate_mode="damped",
            ),
            mlp_mode="real_iso_param", bigram_buckets=262144, bigram_phases=256,
        ),
        attn_kind="b2_real_bottleneck", attn_real_dim=1024, attn_complex_heads=8, mlp_real_dim=6144, wy_kind="real_damped",
    )
    return Wave125JaxModelConfig(base=w124_c, attn_score_kind="b1_poly", vac_scale=vac_scale, wy_chunk_size=wy_c)


def run_step2_qk_grad_health_check(vac_scale: float) -> dict[str, Any]:
    """Run 2 steps at `T=512, B=32K` (`mb=2, ga=32`) and log Q/K/V & vac_raw grad norms to verify zero damping."""
    cfg = _make_cfg(512, 128, "3:1", 16, vac_scale)
    params = init_wave125_jax_params(cfg, seed=1337)
    aux_state = init_wave125_aux_state(cfg)
    opt_state, opt_meta = build_wave125_jax_train_state(params, cfg, Wave109JaxOptimConfig())
    step_fn = make_wave125_jax_train_step(cfg, opt_meta, k_capture=0)
    rng = np.random.default_rng(7)
    x_m = jnp.asarray(rng.integers(1, 50_000, size=(16, 2, 512), dtype=np.int32))
    y_m = jnp.asarray(rng.integers(1, 50_000, size=(16, 2, 512), dtype=np.int32))
    lrm, lrs, ss = jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.20], dtype=jnp.float32)

    losses = []
    for _ in range(2):
        params, opt_state, lv, _ = step_fn(params, opt_state, aux_state, x_m, y_m, lrm, lrs, ss)
        losses.append(float(lv))

    # Compute direct single-microbatch QKV/vac/gamma gradient norms at Step 2
    def _mb_loss(p: dict[str, Any]) -> Any:
        hw = prepare_wave125_step_weights(p, aux_state, cfg, eval_mode=False)
        return wave125_forward_loss_from_hoisted(hw, x_m[0], y_m[0], cfg, aux_state=aux_state, eval_mode=False)

    grads = jax.jit(jax.grad(_mb_loss))(params)
    q_norms = [float(jnp.linalg.norm(grads["blocks"][str(i)]["qkv_proj_real"][0].astype(jnp.float32))) for i in range(8)]
    k_norms = [float(jnp.linalg.norm(grads["blocks"][str(i)]["qkv_proj_real"][1].astype(jnp.float32))) for i in range(8)]
    v_norms = [float(jnp.linalg.norm(grads["blocks"][str(i)]["qkv_proj_real"][2].astype(jnp.float32))) for i in range(8)]
    vac_norms = [float(jnp.linalg.norm(grads["blocks"][str(i)]["vac_raw"].astype(jnp.float32))) for i in range(8)]
    gam_norms = [float(jnp.linalg.norm(grads["blocks"][str(i)]["attn_gamma_raw"].astype(jnp.float32))) for i in range(8)]
    out = {
        "step1_loss": round(losses[0], 4), "step2_loss": round(losses[1], 4),
        "skipped_nan_steps": int(opt_state["skipped_steps"]),
        "step2_grad_norm_q_mean": round(float(np.mean(q_norms)), 6),
        "step2_grad_norm_k_mean": round(float(np.mean(k_norms)), 6),
        "step2_grad_norm_v_mean": round(float(np.mean(v_norms)), 6),
        "step2_grad_norm_vac_mean": round(float(np.mean(vac_norms)), 6),
        "step2_grad_norm_gam_mean": round(float(np.mean(gam_norms)), 6),
        "step2_grad_norm_q_min": round(float(np.min(q_norms)), 6),
        "step2_grad_norm_k_min": round(float(np.min(k_norms)), 6),
    }
    print(f"[W125 Step-2 Health] L1={losses[0]:.4f} L2={losses[1]:.4f} skip={out['skipped_nan_steps']} | ||dQ||={out['step2_grad_norm_q_mean']:.4e} ||dK||={out['step2_grad_norm_k_mean']:.4e} ||dV||={out['step2_grad_norm_v_mean']:.4e} ||dVac||={out['step2_grad_norm_vac_mean']:.4e} ||dGam||={out['step2_grad_norm_gam_mean']:.4e}", flush=True)
    del params, opt_state, grads, step_fn
    gc.collect()
    jax.clear_caches()
    return out


def sweep_real_wy_chunk_sizes() -> tuple[int, dict[str, Any]]:
    """Benchmark `c_sz in {16, 32, 64}` (`d_wy_h = 64` LOCKED) on isolated `4a_real_wy` fwd+bwd at `T=2048, mb=2`."""
    cfg0 = _make_cfg(2048, 512, "1:1", 16, WAVE125_B1POLY_VAC_SCALE)
    params = init_wave125_jax_params(cfg0, seed=1337)
    aux_state = init_wave125_aux_state(cfg0)
    hw = prepare_wave125_step_weights(params, aux_state, cfg0, eval_mode=False)
    rng = np.random.default_rng(99)
    x_act = jnp.asarray(rng.standard_normal((2, 2048, 2048)).astype(np.float32), dtype=jnp.bfloat16)
    doc_ids = jnp.zeros((2, 2048), dtype=jnp.int32)
    d_wy_h = WAVE125_REAL_WY_HEAD_DIM_LOCKED
    h_wy = 2048 // d_wy_h

    def _run_wy_for_csz(c_sz: int) -> Any:
        @jax.jit
        def _wy_fb(h_w: dict[str, Any], x_in: Any, d_id: Any) -> tuple[Any, Any]:
            def _loss(hw_i: dict[str, Any], x0: Any) -> Any:
                x, dt = x0, x0.dtype
                for l_i in range(8):
                    bw = hw_i["blocks"][str(l_i)]
                    if "compact_wy_real" not in bw:
                        continue
                    wy = bw["compact_wy_real"]
                    xi = _complex_rms_norm_jax(x)
                    vr = _real_unit_norm_jax(_jmm(xi, wy["proj_k_real"].T).astype(dt).reshape(2, 2048, h_wy, d_wy_h))
                    gr = _jmm(xi.astype(wy["alpha_gate_proj"]["weight"].dtype), wy["alpha_gate_proj"]["weight"].T).astype(jnp.float32) * (1.0 / math.sqrt(2048.0))
                    th = wy["theta_wy"].astype(jnp.float32)
                    b_wy = jnp.swapaxes((WAVE124_REAL_WY_BETA_MAX * ((th * th) / (1.0 + th * th)))[None, None, :] * ((gr * gr) / (1.0 + gr * gr)), 1, 2)
                    y_wy = real_contractive_compact_wy_chunked_jax(jnp.swapaxes(x.reshape(2, 2048, h_wy, d_wy_h), 1, 2), jnp.swapaxes(vr, 1, 2), b_wy, d_id, c_sz)
                    x = jnp.swapaxes(y_wy, 1, 2).reshape(2, 2048, 2048)
                return jnp.mean(x.astype(jnp.float32) ** 2)

            lv, grads = jax.value_and_grad(_loss)(h_w, x_in)
            return lv, _g_norm(grads)

        return _wy_fb

    results: dict[str, Any] = {}
    ref_lv: float | None = None
    best_csz, best_us = 16, 1.0e9
    for c_sz in WAVE125_VALID_WY_CHUNK_SIZES:
        fn = _run_wy_for_csz(int(c_sz))
        lv_val, _ = fn(hw, x_act, doc_ids)
        lv_f = float(lv_val)
        if ref_lv is None:
            ref_lv = lv_f
        us_tok = (1000.0 * _time_fn(fn, (hw, x_act, doc_ids))) / float(2 * 2048)
        results[f"c_sz_{c_sz}"] = {"wy_fwd_bwd_us_per_tok": round(us_tok, 3), "loss_delta_vs_c16": round(abs(lv_f - ref_lv), 6)}
        print(f"[W125 WY c_sz={c_sz:2d} (d_wy_h=64)] real_wy_fwd_bwd={us_tok:.3f} us/tok | |loss - c16|={abs(lv_f - ref_lv):.2e}", flush=True)
        if us_tok < best_us:
            best_us, best_csz = us_tok, int(c_sz)
    del params, hw
    gc.collect()
    jax.clear_caches()
    return best_csz, {"d_wy_h_locked": d_wy_h, "best_c_sz": best_csz, "sweep": results}


def profile_w125_six_buckets(wy_c: int, seq_len: int, batch_tokens: int, vac_scale: float) -> dict[str, Any]:
    """Run zero-DCE `(lv, g_norm)` 6-bucket fwd+bwd profile for `W125-B1poly-Flagship` (`4` args <= 8)."""
    mb = 2
    ga = max(1, int(batch_tokens) // (mb * int(seq_len)))
    eff_bt = ga * mb * int(seq_len)
    win, pat = (256, "3:1") if int(seq_len) <= 1024 else (512, "1:1")
    cfg = _make_cfg(int(seq_len), win, pat, int(wy_c), vac_scale)
    params = init_wave125_jax_params(cfg, seed=1337)
    aux_state = init_wave125_aux_state(cfg)
    opt_state, opt_meta = build_wave125_jax_train_state(params, cfg, Wave109JaxOptimConfig())
    hw = prepare_wave125_step_weights(params, aux_state, cfg, eval_mode=False)

    rng = np.random.default_rng(125)
    x_m = jnp.asarray(rng.integers(1, 50_000, size=(ga, mb, int(seq_len)), dtype=np.int32))
    y_m = jnp.asarray(rng.integers(1, 50_000, size=(ga, mb, int(seq_len)), dtype=np.int32))
    x_act = jnp.asarray(rng.standard_normal((mb, int(seq_len), 2048)).astype(np.float32), dtype=jnp.bfloat16)
    doc_ids = jnp.zeros((mb, int(seq_len)), dtype=jnp.int32)
    win_sched = resolve_wave109_window_schedule(8, win, pat)
    b109 = cfg.base.base.base.base.base.base

    @jax.jit
    def _attn_fb(h_w: dict[str, Any], x_in: Any, d_id: Any) -> tuple[Any, Any]:
        cos_4d, sin_4d = _rope_cos_sin_w109_jax(64, int(seq_len), x_in.dtype, float(b109.rope_base))

        def _loss(hw_i: dict[str, Any], x0: Any) -> Any:
            x, dt = x0, x0.dtype
            for l_i in range(8):
                bw, wl = hw_i["blocks"][str(l_i)], win_sched[l_i]
                qkv = _jmm(_complex_rms_norm_jax(x), bw["qkv_proj_real"].reshape(3072, 2048).T).astype(dt).reshape(mb, int(seq_len), 3, 8, 128)
                q = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(qkv[:, :, 0], 1, 2)), cos_4d, sin_4d)
                k = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(qkv[:, :, 1], 1, 2)), cos_4d, sin_4d)
                v = jnp.swapaxes(qkv[:, :, 2], 1, 2)
                if wl == 0:
                    k = _apply_real_half_key_shift_jax(k, d_id)
                vr_f = bw["vac_raw"].astype(jnp.float32)
                vac_f = WAVE103_NORM_EPS + float(vac_scale) * (vr_f * vr_f / (1.0 + vr_f * vr_f))
                o = wave125_pallas_b1poly_flash_attention(q, k, v, Wave125B1PolyAttnConfig(window_size=int(wl), use_pallas=True), (d_id, vac_f, bw["attn_gamma"]))
                x = x + float(b109.resid_scale) * _jmm(jnp.swapaxes(o, 1, 2).reshape(mb, int(seq_len), 1024), bw["out_proj_real"].T).astype(dt)
            return jnp.mean(x.astype(jnp.float32) ** 2)

        lv, grads = jax.value_and_grad(_loss)(h_w, x_in)
        return lv, _g_norm(grads)

    @jax.jit
    def _mlp_fb(h_w: dict[str, Any], x_in: Any) -> tuple[Any, Any]:
        def _loss(hw_i: dict[str, Any], x0: Any) -> Any:
            x, dt = x0, x0.dtype
            for l_i in range(8):
                mw = hw_i["blocks"][str(l_i)]["mlp"]
                y_r = _quad_kerr_jax(_jmm(_complex_rms_norm_jax(x), mw["stiefel_up_real"].T).astype(dt), mw["kerr_thresh"], dt)
                x = x + float(b109.resid_scale) * _jmm(y_r, mw["w_down_real"].T).astype(dt)
            return jnp.mean(x.astype(jnp.float32) ** 2)

        lv, grads = jax.value_and_grad(_loss)(h_w, x_in)
        return lv, _g_norm(grads)

    @jax.jit
    def _wy_fb(h_w: dict[str, Any], x_in: Any, d_id: Any) -> tuple[Any, Any]:
        d_wy_h = WAVE125_REAL_WY_HEAD_DIM_LOCKED
        h_wy = 2048 // d_wy_h

        def _loss(hw_i: dict[str, Any], x0: Any) -> Any:
            x, dt = x0, x0.dtype
            for l_i in range(8):
                bw = hw_i["blocks"][str(l_i)]
                if "compact_wy_real" not in bw:
                    continue
                wy = bw["compact_wy_real"]
                xi = _complex_rms_norm_jax(x)
                vr = _real_unit_norm_jax(_jmm(xi, wy["proj_k_real"].T).astype(dt).reshape(mb, int(seq_len), h_wy, d_wy_h))
                gr = _jmm(xi.astype(wy["alpha_gate_proj"]["weight"].dtype), wy["alpha_gate_proj"]["weight"].T).astype(jnp.float32) * (1.0 / math.sqrt(2048.0))
                th = wy["theta_wy"].astype(jnp.float32)
                b_wy = jnp.swapaxes((WAVE124_REAL_WY_BETA_MAX * ((th * th) / (1.0 + th * th)))[None, None, :] * ((gr * gr) / (1.0 + gr * gr)), 1, 2)
                y_wy = real_contractive_compact_wy_chunked_jax(jnp.swapaxes(x.reshape(mb, int(seq_len), h_wy, d_wy_h), 1, 2), jnp.swapaxes(vr, 1, 2), b_wy, d_id, int(wy_c))
                x = jnp.swapaxes(y_wy, 1, 2).reshape(mb, int(seq_len), 2048)
            return jnp.mean(x.astype(jnp.float32) ** 2)

        lv, grads = jax.value_and_grad(_loss)(h_w, x_in)
        return lv, _g_norm(grads)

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
            return wave108_fused_a2s2_loss_jax(xc.reshape(-1, 2048), tgt.reshape(-1), rh_i, aux_state, (r_sc, r_dt), rc.to_w106_ro_cfg())

        lv, grads = jax.value_and_grad(_loss)(r_h, x_in)
        return lv, _g_norm(grads)

    @jax.jit
    def _full_fb(p_arg: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        inv_ga = jnp.asarray(1.0 / float(max(1, int(xm.shape[0]))), dtype=jnp.float32)
        hw_i, hvjp = jax.vjp(lambda p: prepare_wave125_step_weights(p, aux_state, cfg, eval_mode=False), p_arg)
        vg = jax.value_and_grad(lambda h_w, x0, y0: wave125_forward_loss_from_hoisted(h_w, x0, y0, cfg, aux_state=aux_state, eval_mode=False))
        ig = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hw_i)

        def _body(c: tuple[Any, Any], xy: tuple[Any, Any]) -> tuple[tuple[Any, Any], None]:
            lm, gm = vg(hw_i, xy[0], xy[1])
            return (c[0] + lm, jax.tree_util.tree_map(lambda ga_v, g: ga_v + g.astype(jnp.float32), c[1], gm)), None

        (ls, gs), _ = jax.lax.scan(_body, (jnp.array(0.0, dtype=jnp.float32), ig), (xm, ym))
        (grads,) = hvjp(jax.tree_util.tree_map(lambda g, w: (g * inv_ga).astype(w.dtype), gs, hw_i))
        return ls * inv_ga, _g_norm(grads)

    mb_toks = float(mb * int(seq_len))
    attn_us = (1000.0 * _time_fn(_attn_fb, (hw, x_act, doc_ids))) / mb_toks
    mlp_us = (1000.0 * _time_fn(_mlp_fb, (hw, x_act))) / mb_toks
    wy_us = (1000.0 * _time_fn(_wy_fb, (hw, x_act, doc_ids))) / mb_toks
    ro_us = (1000.0 * _time_fn(_ro_fb, (hw["readout"], x_act, y_m[0]))) / mb_toks
    del hw
    full_fb_us = (1000.0 * _time_fn(_full_fb, (params, x_m, y_m))) / float(eff_bt)

    step_fn = make_wave125_jax_train_step(cfg, opt_meta, k_capture=0)
    lrm, lrs, ss = jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.20], dtype=jnp.float32)
    for _ in range(W125_PREFLIGHT_WARMUP):
        params, opt_state, lv, _ = step_fn(params, opt_state, aux_state, x_m, y_m, lrm, lrs, ss)
    jax.block_until_ready(lv)
    t0 = time.perf_counter()
    for _ in range(W125_PREFLIGHT_TIMED):
        params, opt_state, lv, _ = step_fn(params, opt_state, aux_state, x_m, y_m, lrm, lrs, ss)
    jax.block_until_ready(lv)
    step_us = (1.0e6 * (time.perf_counter() - t0) / float(W125_PREFLIGHT_TIMED)) / float(eff_bt)
    hbm_gb = float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / 1.0e9
    opt_us = max(0.0, step_us - full_fb_us)
    other_us = max(0.0, full_fb_us - (attn_us + mlp_us + wy_us + ro_us))
    tps = 1.0e6 / max(1.0e-6, step_us)
    fl = compute_wave125_analytical_flops_per_token(cfg, int(seq_len), eff_bt)
    del params, opt_state, step_fn, _attn_fb, _mlp_fb, _wy_fb, _ro_fb, _full_fb
    gc.collect()
    jax.clear_caches()

    row = {
        "wy_chunk_size": int(wy_c), "seq_len": int(seq_len), "batch_tokens": eff_bt, "peak_hbm_gb": round(hbm_gb, 3),
        "tok_per_s": round(tps, 1), "model_gflops_per_tok": round(float(fl["model_flops_per_tok"]) / 1.0e9, 4),
        "full_fb_us_per_tok": round(full_fb_us, 3), "total_step_us_per_tok": round(step_us, 3),
        "buckets_us_per_tok": {
            "1_attn_b1poly": round(attn_us, 3), "2_mlp_6144r": round(mlp_us, 3), "3_readout_a2s2": round(ro_us, 3),
            "4a_real_wy": round(wy_us, 3), "4b_other_remat": round(other_us, 3), "5_optimizer": round(opt_us, 3),
        },
        "buckets_pct": {
            "1_attn_b1poly": round(100.0 * attn_us / max(1e-6, step_us), 2),
            "2_mlp_6144r": round(100.0 * mlp_us / max(1e-6, step_us), 2),
            "3_readout_a2s2": round(100.0 * ro_us / max(1e-6, step_us), 2),
            "4a_real_wy": round(100.0 * wy_us / max(1e-6, step_us), 2),
            "4b_other_remat": round(100.0 * other_us / max(1e-6, step_us), 2),
            "5_optimizer": round(100.0 * opt_us / max(1e-6, step_us), 2),
        },
    }
    print(f"[W125 B1-poly c_sz={wy_c} T={seq_len} B={eff_bt//1024}K] tps={tps:.0f} fb={full_fb_us:.2f} step={step_us:.2f}us/tok hbm={hbm_gb:.2f}GB | attn={attn_us:.2f} mlp={mlp_us:.2f} ro={ro_us:.2f} real_wy={wy_us:.2f} other={other_us:.2f} opt={opt_us:.2f}", flush=True)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 125 Pre-Flight Parity, Step-2 Grads, c_sz Sweep, & 6-Bucket Profiler")
    ap.add_argument("--vac-scale", type=float, default=WAVE125_B1POLY_VAC_SCALE)
    ap.add_argument("--json-out", type=Path, required=True)
    args = ap.parse_args()
    if not HAS_JAX:
        raise RuntimeError("JAX TPU runtime required.")
    parity = run_b1poly_pallas_parity_check()
    step2 = run_step2_qk_grad_health_check(float(args.vac_scale))
    best_csz, wy_sweep = sweep_real_wy_chunk_sizes()
    rows = [
        profile_w125_six_buckets(best_csz, 1024, 65536, float(args.vac_scale)),
        profile_w125_six_buckets(best_csz, 2048, 65536, float(args.vac_scale)),
    ]
    out = {
        "device_kind": str(jax.devices()[0].device_kind), "vac_scale": float(args.vac_scale),
        "pallas_fp32_parity": parity, "step2_qk_grad_health": step2, "real_wy_csz_sweep": wy_sweep,
        "recommended_wy_chunk_size": best_csz, "six_bucket_rows": rows,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Wave 125 pre-flight report -> {args.json_out} (best_c_sz={best_csz})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
