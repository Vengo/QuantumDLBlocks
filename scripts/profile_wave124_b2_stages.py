#!/usr/bin/env python3
"""Wave 124 Zero-DCE `(lv, g_norm)` Rematted Fwd+Bwd Stage Profiler (`EXPERIMENT_PLAN_143.md`).

When to Use This Script:
- Run a ~1–2 minute rematted `mb = 2` TPU stage-breakdown profile on `W124-B2-Full` at `T in {1024, 2048}`
  and `B in {32768, 65536}`, returning `(lv, g_norm)` from every isolated `value_and_grad` probe so XLA
  cannot dead-code-eliminate backward passes.
- Isolates exact `us/tok` and `%` share across 6 buckets:
  1. `1_attn_b2_qkv_o_pallas` (`2048->1024->2048` real QKV/O + `H=8` complex heads @ `d_c_h=64` in `wave109` Pallas)
  2. `2_mlp_stiefel_real` (`6144r` real Stiefel MLP)
  3. `3_readout_a2s2` (`w_root` + sparse `w_fine`)
  4. `4a_real_wy_isolated` (real contractive `Compact-WY` on anchor layers)
  5. `4b_skips_gates_other` (`readin + VE + su2_cayley + psi0 + remat overhead`)
  6. `5_optimizer_muon_ns2_adam` (full step minus full rematted scan fwd+bwd)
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
    WAVE103_VAC_SCALE,
    _apply_half_key_shift_jax,
    _complex_head_unit_norm_jax,
    _complex_rms_norm_jax,
    _jmm,
    _quad_kerr_jax,
    _rsqrt_jax,
)
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import wave108_fused_a2s2_loss_jax  # noqa: E402
from qdlblocks_jax.wave109_optax_muon import Wave109JaxOptimConfig  # noqa: E402
from qdlblocks_jax.wave109_pallas_kernels import (  # noqa: E402
    Wave109BornAttnConfig,
    resolve_wave109_window_schedule,
    wave109_pallas_flash_born_attention,
)
from qdlblocks_jax.wave109_pallas_model import _rope_cos_sin_w109_jax  # noqa: E402
from qdlblocks_jax.wave110_unet_mtp_and_emeans import Wave110JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave112_entangler_and_wy import Wave112JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave114_speed_model import Wave114JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave123_quadrature_and_sparse import Wave123JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave124_real_attn_b2 import (  # noqa: E402
    WAVE124_REAL_WY_BETA_MAX,
    WAVE124_REAL_WY_HEAD_DIM,
    Wave124JaxModelConfig,
    build_wave124_jax_train_state,
    compute_wave124_analytical_flops_per_token,
    init_wave124_aux_state,
    init_wave124_jax_params,
    make_wave124_jax_train_step,
    prepare_wave124_step_weights,
    real_contractive_compact_wy_jax,
    wave124_forward_loss_from_hoisted,
)
from scripts.run_wave110_v6e1_ablations import _build_w110_base_cfg, _build_w110_spec  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
W124_PROF_WARMUP_STEPS: int = 2
W124_PROF_TIMED_STEPS: int = 5


def _grad_norm_scalar(grads: Any) -> Any:
    """Reduce all gradient leaves to a scalar so XLA cannot DCE any backward op."""
    return sum((jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)), jnp.array(0.0, dtype=jnp.float32))


def _time_fn(fn: Any, fn_args: tuple[Any, ...], warmup: int, timed: int) -> float:
    out = None
    for _ in range(warmup):
        out = fn(*fn_args)
    jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(timed):
        out = fn(*fn_args)
    jax.block_until_ready(out)
    return 1000.0 * (time.perf_counter() - t0) / float(max(1, timed))


def _build_prof_cfg(args: argparse.Namespace, seq_len: int, win: int, pat: str) -> Wave124JaxModelConfig:
    ns = argparse.Namespace(
        run_key="w124_b2_prof", num_layers=int(args.num_layers), d_c=int(args.d_c), n_heads=int(args.n_heads),
        mlp_expansion=float(args.mlp_expansion), rope_base=4096.0, window_stages="0.0:128:3:1,0.35:256:3:1,0.70:512:1:1",
        base_micro_batch=int(args.mb), target_tokens=500_000_000, num_shards=10, eval_every_tokens=100_000_000,
        save_every_tokens=500_000_000, resume_ckpt=None, log_every=100, smoke_steps=0, ckpt_dir=Path("/tmp/w124_prof"),
        json_out=Path("/tmp/w124_prof.json"),
    )
    w109_c = _build_w110_base_cfg(_build_w110_spec(ns), (False, int(args.mb), int(seq_len), int(win), str(pat)), float(args.mlp_expansion))
    w109_c = replace(w109_c, remat_policy=str(args.remat_policy), num_ve_banks=int(args.num_ve_banks))
    w123_c = Wave123JaxModelConfig(
        base=Wave114JaxModelConfig(
            base=Wave112JaxModelConfig(
                base=Wave110JaxModelConfig(base=w109_c, skip_mode="su2_cayley", mtp_weight=float(args.mtp_weight)),
                entangler_mode="none", wy_mode="damped",
            ),
            gate_mode="damped",
        ),
        mlp_mode="real_iso_param", bigram_buckets=int(args.bigram_buckets), bigram_phases=int(args.bigram_phases),
    )
    return Wave124JaxModelConfig(
        base=w123_c, attn_kind="b2_real_bottleneck", attn_real_dim=int(args.attn_real_dim),
        attn_complex_heads=int(args.attn_complex_heads), mlp_real_dim=int(args.mlp_real_dim), wy_kind=str(args.wy_kind),
    )


def _make_b2_bucket_fns(cfg: Wave124JaxModelConfig, aux_state: dict[str, Any] | None, seq_len: int) -> tuple[Any, ...]:
    b109 = cfg.base.base.base.base.base
    n_l, d_c = int(b109.num_layers), int(b109.d_c)
    d_ri, d_attn, n_h = 2 * d_c, int(cfg.attn_real_dim), int(cfg.attn_complex_heads)
    d_c_h = d_attn // (2 * n_h)
    d_c_attn = n_h * d_c_h
    win_sched = resolve_wave109_window_schedule(n_l, b109.attn_cfg.window_size, b109.window_pattern)

    @jax.jit
    def _attn_fb(hw: dict[str, Any], x_in: Any, doc_ids: Any) -> tuple[Any, Any]:
        cos_4d, sin_4d = _rope_cos_sin_w109_jax(d_c_h, int(seq_len), x_in.dtype, float(b109.rope_base))
        qk_scale = float(d_c_h) ** 0.25

        def _loss(h_w: dict[str, Any], x0: Any) -> Any:
            x, dt = x0, x0.dtype
            bsz, seq_t, _ = x.shape
            for l_i in range(n_l):
                bw, win_l = h_w["blocks"][str(l_i)], win_sched[l_i]
                h = _complex_rms_norm_jax(x)
                qkv = _jmm(h, bw["qkv_proj_real"].reshape(3 * d_attn, d_ri).T).astype(dt).reshape(bsz, seq_t, 3, 2, n_h, d_c_h)
                q_re, q_im = _complex_head_unit_norm_jax(jnp.swapaxes(qkv[:, :, 0, 0], 1, 2), jnp.swapaxes(qkv[:, :, 0, 1], 1, 2))
                k_re, k_im = _complex_head_unit_norm_jax(jnp.swapaxes(qkv[:, :, 1, 0], 1, 2), jnp.swapaxes(qkv[:, :, 1, 1], 1, 2))
                v_re, v_im = jnp.swapaxes(qkv[:, :, 2, 0], 1, 2), jnp.swapaxes(qkv[:, :, 2, 1], 1, 2)
                q_re, q_im = q_re * cos_4d - q_im * sin_4d, q_re * sin_4d + q_im * cos_4d
                k_re, k_im = k_re * cos_4d - k_im * sin_4d, k_re * sin_4d + k_im * cos_4d
                if win_l == 0 and seq_t > 1:
                    k_re, k_im = _apply_half_key_shift_jax(k_re, k_im, doc_ids)
                vr_f = bw["vac_raw"].astype(jnp.float32)
                vac_f = WAVE103_NORM_EPS + WAVE103_VAC_SCALE * (vr_f * vr_f / (1.0 + vr_f * vr_f))
                ac = Wave109BornAttnConfig(window_size=int(win_l), use_pallas=True, attn_mode="p2_p4")
                o_re, o_im = wave109_pallas_flash_born_attention(q_re * qk_scale, q_im * qk_scale, k_re * qk_scale, k_im * qk_scale, v_re, v_im, ac, (doc_ids, vac_f, bw["attn_gamma"]))
                o_f = jnp.concatenate((jnp.swapaxes(o_re, 1, 2).reshape(bsz, seq_t, d_c_attn), jnp.swapaxes(o_im, 1, 2).reshape(bsz, seq_t, d_c_attn)), axis=-1)
                x = x + float(b109.resid_scale) * _jmm(o_f, bw["out_proj_real"].T).astype(dt)
            return jnp.mean(x.astype(jnp.float32) ** 2)

        lv, grads = jax.value_and_grad(_loss)(hw, x_in)
        return lv, _grad_norm_scalar(grads)

    @jax.jit
    def _mlp_fb(hw: dict[str, Any], x_in: Any) -> tuple[Any, Any]:
        def _loss(h_w: dict[str, Any], x0: Any) -> Any:
            x, dt = x0, x0.dtype
            for l_i in range(n_l):
                mw = h_w["blocks"][str(l_i)]["mlp"]
                z_r = _jmm(_complex_rms_norm_jax(x), mw["stiefel_up_real"].T).astype(dt)
                y_r = _quad_kerr_jax(z_r, mw["kerr_thresh"], dt)
                x = x + float(b109.resid_scale) * _jmm(y_r, mw["w_down_real"].T).astype(dt)
            return jnp.mean(x.astype(jnp.float32) ** 2)

        lv, grads = jax.value_and_grad(_loss)(hw, x_in)
        return lv, _grad_norm_scalar(grads)

    @jax.jit
    def _wy_fb(hw: dict[str, Any], x_in: Any, doc_ids: Any) -> tuple[Any, Any]:
        d_wy_h = min(WAVE124_REAL_WY_HEAD_DIM, d_ri)
        h_wy = d_ri // d_wy_h

        def _loss(h_w: dict[str, Any], x0: Any) -> Any:
            x, dt = x0, x0.dtype
            bsz, seq_t, _ = x.shape
            for l_i in range(n_l):
                bw = h_w["blocks"][str(l_i)]
                if "compact_wy_real" not in bw:
                    continue
                wy = bw["compact_wy_real"]
                xi = _complex_rms_norm_jax(x)
                kr = _jmm(xi, wy["proj_k_real"].T).astype(dt).reshape(bsz, seq_t, h_wy, d_wy_h)
                kf = kr.astype(jnp.float32)
                vr = (kf * _rsqrt_jax(jnp.sum(kf * kf, axis=-1, keepdims=True) + WAVE103_NORM_EPS, False)).astype(dt)
                gr = _jmm(xi.astype(wy["alpha_gate_proj"]["weight"].dtype), wy["alpha_gate_proj"]["weight"].T).astype(jnp.float32) * (1.0 / math.sqrt(float(d_ri)))
                th = wy["theta_wy"].astype(jnp.float32)
                b_wy = jnp.swapaxes((WAVE124_REAL_WY_BETA_MAX * ((th * th) / (1.0 + th * th)))[None, None, :] * ((gr * gr) / (1.0 + gr * gr)), 1, 2)
                y_wy = real_contractive_compact_wy_jax(jnp.swapaxes(x.reshape(bsz, seq_t, h_wy, d_wy_h), 1, 2), jnp.swapaxes(vr, 1, 2), b_wy, doc_ids)
                x = jnp.swapaxes(y_wy, 1, 2).reshape(bsz, seq_t, d_ri)
            return jnp.mean(x.astype(jnp.float32) ** 2)

        lv, grads = jax.value_and_grad(_loss)(hw, x_in)
        return lv, _grad_norm_scalar(grads)

    @jax.jit
    def _ro_fb(ro_h: dict[str, Any], x_in: Any, tgt: Any) -> tuple[Any, Any]:
        rc = b109.readout_cfg

        def _loss(r_h: dict[str, Any], h_ri: Any) -> Any:
            h_f = h_ri.astype(jnp.float32)
            xc = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, False)).astype(h_ri.dtype)
            xc_p = xc.astype(r_h["vac_proj_w"].dtype)
            vac = _jmm(xc_p, r_h["vac_proj_w"].T)
            r_sc = (r_h["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac * vac, axis=-1), False)).reshape(-1)
            lo_r = jnp.squeeze(_jmm(xc_p, r_h["lo_proj_w"].T), -1) + r_h["lo_bias"]
            r_dt = (WAVE103_LO_DETUNE_MAX * (lo_r * _rsqrt_jax(1.0 + lo_r * lo_r, False))).reshape(-1)
            return wave108_fused_a2s2_loss_jax(xc.reshape(-1, d_ri), tgt.reshape(-1), r_h, aux_state, (r_sc, r_dt), rc.to_w106_ro_cfg())

        lv, grads = jax.value_and_grad(_loss)(ro_h, x_in)
        return lv, _grad_norm_scalar(grads)

    @jax.jit
    def _full_fb(p_arg: dict[str, Any], x_m: Any, y_m: Any) -> tuple[Any, Any]:
        inv_ga = jnp.asarray(1.0 / float(max(1, int(x_m.shape[0]))), dtype=jnp.float32)
        hw, hoist_vjp = jax.vjp(lambda p: prepare_wave124_step_weights(p, aux_state, cfg, eval_mode=False), p_arg)
        vg_fn = jax.value_and_grad(lambda h_w, xm, ym: wave124_forward_loss_from_hoisted(h_w, xm, ym, cfg, aux_state=aux_state, eval_mode=False))
        init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hw)

        def _body(carry: tuple[Any, Any], xs: tuple[Any, Any]) -> tuple[tuple[Any, Any], None]:
            lm, gm = vg_fn(hw, xs[0], xs[1])
            return (carry[0] + lm, jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[1], gm)), None

        (l_sum, g_sum), _ = jax.lax.scan(_body, (jnp.array(0.0, dtype=jnp.float32), init_g), (x_m, y_m))
        (grads,) = hoist_vjp(jax.tree_util.tree_map(lambda g, w: (g * inv_ga).astype(w.dtype), g_sum, hw))
        return l_sum * inv_ga, _grad_norm_scalar(grads)

    return _attn_fb, _mlp_fb, _wy_fb, _ro_fb, _full_fb


def profile_one(args: argparse.Namespace, seq_len: int, batch_tokens: int) -> dict[str, Any]:
    """Run zero-DCE `(lv, g_norm)` fwd+bwd 6-bucket stage profile at `(mb, seq_len, batch_tokens)`."""
    mb = int(args.mb)
    ga = max(1, int(batch_tokens) // max(1, mb * int(seq_len)))
    eff_bt = ga * mb * int(seq_len)
    win, pat = (256, "3:1") if int(seq_len) <= 1024 else (512, "1:1")
    cfg = _build_prof_cfg(args, int(seq_len), win, pat)
    params = init_wave124_jax_params(cfg, seed=1337)
    aux_state = init_wave124_aux_state(cfg)
    opt_state, opt_meta = build_wave124_jax_train_state(params, cfg, Wave109JaxOptimConfig())
    hw = prepare_wave124_step_weights(params, aux_state, cfg, eval_mode=False)

    rng = np.random.default_rng(124)
    x_m = jnp.asarray(rng.integers(1, 50_000, size=(ga, mb, int(seq_len)), dtype=np.int32))
    y_m = jnp.asarray(rng.integers(1, 50_000, size=(ga, mb, int(seq_len)), dtype=np.int32))
    x_act = jnp.asarray(rng.standard_normal((mb, int(seq_len), 2 * int(args.d_c))).astype(np.float32), dtype=jnp.bfloat16)
    doc_ids = jnp.zeros((mb, int(seq_len)), dtype=jnp.int32)

    attn_fb, mlp_fb, wy_fb, ro_fb, full_fb = _make_b2_bucket_fns(cfg, aux_state, int(seq_len))
    mb_toks = float(mb * int(seq_len))
    attn_us = (1000.0 * _time_fn(attn_fb, (hw, x_act, doc_ids), W124_PROF_WARMUP_STEPS, W124_PROF_TIMED_STEPS)) / mb_toks
    mlp_us = (1000.0 * _time_fn(mlp_fb, (hw, x_act), W124_PROF_WARMUP_STEPS, W124_PROF_TIMED_STEPS)) / mb_toks
    wy_us = (1000.0 * _time_fn(wy_fb, (hw, x_act, doc_ids), W124_PROF_WARMUP_STEPS, W124_PROF_TIMED_STEPS)) / mb_toks
    ro_us = (1000.0 * _time_fn(ro_fb, (hw["readout"], x_act, y_m[0]), W124_PROF_WARMUP_STEPS, W124_PROF_TIMED_STEPS)) / mb_toks
    del hw
    full_fb_us = (1000.0 * _time_fn(full_fb, (params, x_m, y_m), W124_PROF_WARMUP_STEPS, W124_PROF_TIMED_STEPS)) / float(eff_bt)

    step_fn = make_wave124_jax_train_step(cfg, opt_meta, k_capture=0)
    lrm, lrs, ss = jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, float(args.mtp_weight)], dtype=jnp.float32)
    for _ in range(W124_PROF_WARMUP_STEPS):
        params, opt_state, loss_v, _ = step_fn(params, opt_state, aux_state, x_m, y_m, lrm, lrs, ss)
    jax.block_until_ready(loss_v)
    t0 = time.perf_counter()
    for _ in range(W124_PROF_TIMED_STEPS):
        params, opt_state, loss_v, _ = step_fn(params, opt_state, aux_state, x_m, y_m, lrm, lrs, ss)
    jax.block_until_ready(loss_v)
    full_step_us = (1.0e6 * (time.perf_counter() - t0) / float(W124_PROF_TIMED_STEPS)) / float(eff_bt)
    hbm_gb = float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / 1.0e9

    opt_us = max(0.0, full_step_us - full_fb_us)
    other_us = max(0.0, full_fb_us - (attn_us + mlp_us + wy_us + ro_us))
    tps = 1.0e6 / max(1.0e-6, full_step_us)
    fl = compute_wave124_analytical_flops_per_token(cfg, int(seq_len), eff_bt)
    del params, opt_state, step_fn, attn_fb, mlp_fb, wy_fb, ro_fb, full_fb
    gc.collect()
    jax.clear_caches()

    row = {
        "mb": mb, "seq_len": int(seq_len), "ga": ga, "batch_tokens": eff_bt, "window_size": win, "window_pattern": pat,
        "peak_hbm_gb": round(hbm_gb, 3), "tok_per_s": round(tps, 1),
        "model_gflops_per_tok": round(float(fl["model_flops_per_tok"]) / 1.0e9, 4),
        "full_fb_us_per_tok": round(full_fb_us, 3), "total_step_us_per_tok": round(full_step_us, 3),
        "buckets_us_per_tok": {
            "1_attn_b2_qkv_o_pallas": round(attn_us, 3), "2_mlp_stiefel_real": round(mlp_us, 3),
            "3_readout_a2s2": round(ro_us, 3), "4a_real_wy_isolated": round(wy_us, 3),
            "4b_skips_gates_other": round(other_us, 3), "5_optimizer_muon_ns2_adam": round(opt_us, 3),
        },
        "buckets_pct": {
            "1_attn_b2_qkv_o_pallas": round(100.0 * attn_us / max(1e-6, full_step_us), 2),
            "2_mlp_stiefel_real": round(100.0 * mlp_us / max(1e-6, full_step_us), 2),
            "3_readout_a2s2": round(100.0 * ro_us / max(1e-6, full_step_us), 2),
            "4a_real_wy_isolated": round(100.0 * wy_us / max(1e-6, full_step_us), 2),
            "4b_skips_gates_other": round(100.0 * other_us / max(1e-6, full_step_us), 2),
            "5_optimizer_muon_ns2_adam": round(100.0 * opt_us / max(1e-6, full_step_us), 2),
        },
    }
    print(f"[W124 B2 Fwd+Bwd T={seq_len} B={eff_bt//1024}K] tps={tps:.0f} fb={full_fb_us:.2f} step={full_step_us:.2f}us/tok hbm={hbm_gb:.2f}GB | attn={attn_us:.2f} mlp={mlp_us:.2f} ro={ro_us:.2f} real_wy={wy_us:.2f} other={other_us:.2f} opt={opt_us:.2f}", flush=True)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 124 Zero-DCE Fwd+Bwd 6-Bucket Stage Profiler")
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--d-c", type=int, default=1024)
    ap.add_argument("--n-heads", type=int, default=16)
    ap.add_argument("--mlp-expansion", type=float, default=3.0)
    ap.add_argument("--attn-real-dim", type=int, default=1024)
    ap.add_argument("--attn-complex-heads", type=int, default=8)
    ap.add_argument("--mlp-real-dim", type=int, default=6144)
    ap.add_argument("--wy-kind", type=str, default="real_damped")
    ap.add_argument("--bigram-buckets", type=int, default=262144)
    ap.add_argument("--bigram-phases", type=int, default=256)
    ap.add_argument("--num-ve-banks", type=int, default=8)
    ap.add_argument("--mtp-weight", type=float, default=0.20)
    ap.add_argument("--mb", type=int, default=2)
    ap.add_argument("--remat-policy", type=str, default="none")
    ap.add_argument("--seq-lens", type=str, default="1024,2048")
    ap.add_argument("--batch-tokens", type=str, default="32768,65536")
    ap.add_argument("--json-out", type=Path, required=True)
    args = ap.parse_args()
    if not HAS_JAX:
        raise RuntimeError("JAX TPU runtime is required.")
    seq_lens = [int(s) for s in str(args.seq_lens).split(",") if s.strip()]
    batches = [int(b) for b in str(args.batch_tokens).split(",") if b.strip()]
    rows = [profile_one(args, t, b) for t in seq_lens for b in batches]
    out = {
        "device_kind": str(jax.devices()[0].device_kind), "attn_real_dim": int(args.attn_real_dim),
        "attn_complex_heads": int(args.attn_complex_heads), "mlp_real_dim": int(args.mlp_real_dim),
        "wy_kind": str(args.wy_kind), "bigram_buckets": int(args.bigram_buckets), "num_ve_banks": int(args.num_ve_banks),
        "mb": int(args.mb), "remat_policy": str(args.remat_policy), "zero_dce_grad_norm_returned": True, "rows": rows,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Wave 124 B2 Fwd+Bwd profile -> {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
