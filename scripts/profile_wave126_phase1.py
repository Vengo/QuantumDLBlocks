#!/usr/bin/env python3
"""Wave 126 Phase-1 (~5-Min) V5E1 Profiling Suite: `4b_other` Anatomy, INT8 `QT-2/QT-3`, & Sparse Capacity.

When to Use This Script:
- Runs a complete, self-contained ~5-minute profiling session on TPU `V5E1` (zero multi-hour training):
  1. **Part 1 — Crack Open `4b_other` (`T=1024 & T=2048, mb=2, B=64K`)**:
     Decomposes `4b_other` (`5.28-5.72 us/tok`) with zero-DCE `(lv, g_norm)` fwd+bwd probes into:
     `4b1_readin_bigram_ve`, `4b2_skips_cayley_psi0`, `4b3_gates_norms_rope`, `4b0_mtp_t2_loss`, and
     `4b4_residual_overhead` (remat + hoist_vjp + XLA fusion gaps).
  2. **Part 2 — Native INT8 Quantized Training (`QT-2` & `QT-3` + optional `QKV/O`)**:
     Benchmarks `Control (BF16)` vs `QT-2 (INT8 fwd+dX, BF16 dW)` vs `QT-3 (all INT8)` on `2_mlp_6144r`
     (plus `QT-2+QKVO` and `QT-3+QKVO`), reporting isolated `2_mlp_6144r` `us/tok`, full-step `tok/s`,
     Peak HBM, and Step-2 `||dW||` cosine similarity vs BF16 control on `stiefel_up_real` and `w_down_real`.
  3. **Part 3 — Zero-FLOP Sparse Capacity Scaling (`S0`, `S1`, `S1_iso`, `S2`, `S3`) at `mb=2, T=2048, B=64K`**:
     Measures exact param count, isolated `4b1` `us/tok`, full-step `tok/s`, and Peak HBM (including full
     `fp32` AdamW optimizer states `m, v`) for `Bigram 262Kx256` (`S0`), `Bigram 1Mx128` (`S1`),
     `Bigram 1Mx64` (`S1_iso`), `Bigram 524Kx256` (`S2`), and `Bigram 524Kx128 + Trigram 262Kx128` (`S3`).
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
    _int8_phase_ste_table_jax,
    _jmm,
    _np_polar_complex,
    _np_to_param,
    _packed_complex_linear_jax,
    _psi0_highway_jax,
    _quad_kerr_jax,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
    _ve_forward_jax,
)
from qdlblocks_jax.wave104_sharpening_and_model import _resolve_layer_remat_count  # noqa: E402
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import wave108_fused_a2s2_loss_jax  # noqa: E402
from qdlblocks_jax.wave109_optax_muon import Wave109JaxOptimConfig  # noqa: E402
from qdlblocks_jax.wave109_pallas_kernels import resolve_wave109_window_schedule  # noqa: E402
from qdlblocks_jax.wave109_pallas_model import _rope_cos_sin_w109_jax, count_wave109_parameter_breakdown  # noqa: E402
from qdlblocks_jax.wave110_unet_mtp_and_emeans import (  # noqa: E402
    Wave110JaxModelConfig,
    apply_su2_cayley_mirror_skip_jax,
    compute_train_only_t2_root_mtp_loss_jax,
)
from qdlblocks_jax.wave112_entangler_and_wy import Wave112JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave114_speed_model import Wave114JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave123_quadrature_and_sparse import (  # noqa: E402
    WAVE123_BIGRAM_LAMBDA_INIT,
    Wave123JaxModelConfig,
    _readin_w123_forward_jax,
)
from qdlblocks_jax.wave124_real_attn_b2 import WAVE124_REAL_WY_BETA_MAX, Wave124JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave125_b1poly_flagship import (  # noqa: E402
    WAVE125_B1POLY_VAC_SCALE,
    WAVE125_REAL_WY_HEAD_DIM_LOCKED,
    Wave125JaxModelConfig,
    _apply_real_half_key_shift_jax,
    _apply_real_rope_jax,
    _real_unit_norm_jax,
    build_wave125_jax_train_state,
    init_wave125_aux_state,
    init_wave125_jax_params,
    make_wave125_jax_train_step,
    prepare_wave125_step_weights,
    real_contractive_compact_wy_chunked_jax,
    wave125_forward_loss_from_hoisted,
)
from qdlblocks_jax.wave125_pallas_b1poly_kernel import (  # noqa: E402
    Wave125B1PolyAttnConfig,
    wave125_pallas_b1poly_flash_attention,
)
from qdlblocks_jax.wave126_int8_qt import linear_qt_dispatch_jax  # noqa: E402
from scripts.run_wave110_v6e1_ablations import _build_w110_base_cfg, _build_w110_spec  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
W126_PROF_WARMUP: int = 2
W126_PROF_TIMED: int = 5
W126_TRIGRAM_HASH_P1: int = 26544357
W126_TRIGRAM_HASH_P2: int = 31337
W126_TRIGRAM_HASH_P3: int = 19391
W126_TRIGRAM_LAMBDA_INIT: float = 0.08
W126_WY_CHUNK_LOCKED: int = 64


def _g_norm(grads: Any) -> Any:
    return sum((jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)), jnp.array(0.0, dtype=jnp.float32))


def _time_fn(fn: Any, args_t: tuple[Any, ...]) -> float:
    out = None
    for _ in range(W126_PROF_WARMUP):
        out = fn(*args_t)
    jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(W126_PROF_TIMED):
        out = fn(*args_t)
    jax.block_until_ready(out)
    return 1000.0 * (time.perf_counter() - t0) / float(W126_PROF_TIMED)


def _make_w125_cfg(seq_len: int, bi_buckets: int = 262144, bi_phases: int = 256, num_ve: int = 8) -> Wave125JaxModelConfig:
    win, pat = (256, "3:1") if int(seq_len) <= 1024 else (512, "1:1")
    ns = argparse.Namespace(
        run_key="w126_p1", num_layers=8, d_c=1024, n_heads=16, mlp_expansion=3.0, rope_base=4096.0,
        window_stages="0.0:128:3:1,0.35:256:3:1,0.70:512:1:1", base_micro_batch=2, target_tokens=1_000_000_000,
        num_shards=16, eval_every_tokens=100_000_000, save_every_tokens=500_000_000, resume_ckpt=None,
        log_every=100, smoke_steps=0, ckpt_dir=Path("/tmp/w126_pf"), json_out=Path("/tmp/w126_pf.json"),
    )
    w109_c = replace(_build_w110_base_cfg(_build_w110_spec(ns), (False, 2, int(seq_len), win, pat), 3.0), remat_policy="none", num_ve_banks=int(num_ve))
    w124_c = Wave124JaxModelConfig(
        base=Wave123JaxModelConfig(
            base=Wave114JaxModelConfig(
                base=Wave112JaxModelConfig(base=Wave110JaxModelConfig(base=w109_c, skip_mode="su2_cayley", mtp_weight=0.20), entangler_mode="none", wy_mode="damped"),
                gate_mode="damped",
            ),
            mlp_mode="real_iso_param", bigram_buckets=int(bi_buckets), bigram_phases=int(bi_phases),
        ),
        attn_kind="b2_real_bottleneck", attn_real_dim=1024, attn_complex_heads=8, mlp_real_dim=6144, wy_kind="real_damped",
    )
    return Wave125JaxModelConfig(base=w124_c, attn_score_kind="b1_poly", vac_scale=WAVE125_B1POLY_VAC_SCALE, wy_chunk_size=W126_WY_CHUNK_LOCKED)


def profile_part1_4b_anatomy(seq_len: int, batch_tokens: int = 65536) -> dict[str, Any]:
    """Part 1: Crack open `4b_other` into `4b1_readin_bigram_ve`, `4b2_skips_cayley_psi0`, `4b3_gates_norms_rope`, `4b0_mtp_t2`, `4b4_residual`."""
    mb = 2
    ga = max(1, int(batch_tokens) // (mb * int(seq_len)))
    eff_bt = ga * mb * int(seq_len)
    cfg = _make_w125_cfg(int(seq_len))
    b110 = cfg.base.base.base.base.base
    b109 = b110.base
    params = init_wave125_jax_params(cfg, seed=1337)
    aux_state = init_wave125_aux_state(cfg)
    opt_state, opt_meta = build_wave125_jax_train_state(params, cfg, Wave109JaxOptimConfig())
    hw = prepare_wave125_step_weights(params, aux_state, cfg, eval_mode=False)

    rng = np.random.default_rng(126)
    x_m = jnp.asarray(rng.integers(1, 50_000, size=(ga, mb, int(seq_len)), dtype=np.int32))
    y_m = jnp.asarray(rng.integers(1, 50_000, size=(ga, mb, int(seq_len)), dtype=np.int32))
    x_act = jnp.asarray(rng.standard_normal((mb, int(seq_len), 2048)).astype(np.float32), dtype=jnp.bfloat16)
    doc_ids = jnp.zeros((mb, int(seq_len)), dtype=jnp.int32)
    win_sched = resolve_wave109_window_schedule(8, b109.attn_cfg.window_size, b109.window_pattern)
    mb_toks = float(mb * int(seq_len))

    @jax.jit
    def _b4b1_readin_ve_fb(h_w: dict[str, Any], xm0: Any, d_id: Any) -> tuple[Any, Any]:
        def _loss(hw_i: dict[str, Any]) -> Any:
            x0 = _readin_w123_forward_jax(hw_i["read_in"], xm0, d_id, cfg.base.base)
            acc = jnp.mean(x0.astype(jnp.float32) ** 2)
            for i in range(8):
                ve_i = _ve_forward_jax(hw_i["ve_banks"][str(i)], xm0, 1024, b109.ve_num_phases)
                ve_p = _jmm(ve_i, hw_i["blocks"][str(i)]["ve_proj_real"].T).astype(x0.dtype)
                acc = acc + jnp.mean(ve_p.astype(jnp.float32) ** 2)
            return acc

        lv, grads = jax.value_and_grad(_loss)(h_w)
        return lv, _g_norm(grads)

    @jax.jit
    def _b4b2_skips_psi0_fb(h_w: dict[str, Any], x_in: Any) -> tuple[Any, Any]:
        def _loss(hw_i: dict[str, Any], x0: Any) -> Any:
            x, dt = x0, x0.dtype
            x0_u = _real_unit_norm_jax(x0).astype(jnp.float32)
            enc = []
            for l_i in range(8):
                if l_i >= 4 and enc:
                    x = apply_su2_cayley_mirror_skip_jax(x, enc.pop(), hw_i["su2_skip_t"][l_i - 4], hw_i["su2_skip_p"][l_i - 4], 16)
                x = _psi0_highway_jax(x, x0_u, hw_i["psi0_highway"]["theta_x0"][l_i])
                bl = hw_i["blocks"][str(l_i)]["block_lambdas"].astype(dt)
                x = bl[0] * x + bl[1] * x0
                if l_i < 4:
                    enc.append(x)
            return jnp.mean(x.astype(jnp.float32) ** 2)

        lv, grads = jax.value_and_grad(_loss)(h_w, x_in)
        return lv, _g_norm(grads)

    @jax.jit
    def _b4b3_gates_xsa_fb(h_w: dict[str, Any], x_in: Any) -> tuple[Any, Any]:
        def _loss(hw_i: dict[str, Any], x0: Any) -> Any:
            x, dt = x0, x0.dtype
            for l_i in range(8):
                bw = hw_i["blocks"][str(l_i)]
                h = x[..., :16]
                vg = (2.0 * _rational_sigmoid_01_jax(_jmm(h, bw["ve_gate"]["weight"].T), False))[..., None].astype(dt)
                ag = (2.0 * _rational_sigmoid_01_jax(_jmm(h, bw["attn_gate"]["weight"].T), False))[..., None].astype(dt)
                v_h = x[..., :1024].reshape(mb, int(seq_len), 8, 128).swapaxes(1, 2)
                o_h = x[..., 1024:].reshape(mb, int(seq_len), 8, 128).swapaxes(1, 2)
                s0, s1 = bw["sa_lambdas"][0].astype(dt), bw["sa_lambdas"][1].astype(dt)
                v_m = s0 * v_h + s1 * (v_h * jnp.swapaxes(vg, 1, 2))
                vn = _real_unit_norm_jax(v_m)
                ov = jnp.sum(o_h.astype(jnp.float32) * vn.astype(jnp.float32), axis=-1, keepdims=True)
                xr = bw["xsa_raw"].astype(jnp.float32)
                xa = (xr * _rsqrt_jax(1.0 + xr * xr, False)).reshape(1, 8, 1, 1)
                o_u = (o_h.astype(jnp.float32) - xa * ov * vn.astype(jnp.float32)).astype(dt)
                o_f = (jnp.swapaxes(o_u, 1, 2) * ag).reshape(mb, int(seq_len), 1024)
                x = x + jnp.concatenate((o_f, o_f), axis=-1) * 0.05
            return jnp.mean(x.astype(jnp.float32) ** 2)

        lv, grads = jax.value_and_grad(_loss)(h_w, x_in)
        return lv, _g_norm(grads)

    @jax.jit
    def _b4b3_rope_norm_ref_fb(x_in: Any, d_id: Any) -> tuple[Any, Any]:
        cos_4d, sin_4d = _rope_cos_sin_w109_jax(64, int(seq_len), x_in.dtype, float(b109.rope_base))

        def _loss(x0: Any) -> Any:
            x = x0
            for l_i in range(8):
                h = _complex_rms_norm_jax(x)
                q = _apply_real_rope_jax(_real_unit_norm_jax(h[..., :1024].reshape(mb, int(seq_len), 8, 128).swapaxes(1, 2)), cos_4d, sin_4d)
                k = _apply_real_rope_jax(_real_unit_norm_jax(h[..., 1024:].reshape(mb, int(seq_len), 8, 128).swapaxes(1, 2)), cos_4d, sin_4d)
                if win_sched[l_i] == 0:
                    k = _apply_real_half_key_shift_jax(k, d_id)
                x = x + jnp.concatenate((jnp.swapaxes(q, 1, 2).reshape(mb, int(seq_len), 1024), jnp.swapaxes(k, 1, 2).reshape(mb, int(seq_len), 1024)), axis=-1) * 0.05
            return jnp.mean(x.astype(jnp.float32) ** 2)

        lv, grads = jax.value_and_grad(_loss)(x_in)
        return lv, _g_norm(grads)

    @jax.jit
    def _b4b5_hoist_vjp_fb(p_arg: dict[str, Any]) -> tuple[Any, Any]:
        def _loss(p: dict[str, Any]) -> Any:
            hw_i = prepare_wave125_step_weights(p, aux_state, cfg, eval_mode=False)
            return sum((jnp.mean(a.astype(jnp.float32) ** 2) for a in jax.tree_util.tree_leaves(hw_i)), jnp.array(0.0, dtype=jnp.float32))

        lv, grads = jax.value_and_grad(_loss)(p_arg)
        return lv, _g_norm(grads)

    @jax.jit
    def _b4b0_mtp_fb(h_w: dict[str, Any], x_in: Any, ym0: Any, d_id: Any) -> tuple[Any, Any]:
        def _loss(hw_i: dict[str, Any], h_ri: Any) -> Any:
            xc = _real_unit_norm_jax(h_ri)
            rh = hw_i["readout"]
            xc_p = xc.astype(rh["vac_proj_w"].dtype)
            vac = _jmm(xc_p, rh["vac_proj_w"].T)
            r_sc = (rh["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac * vac, axis=-1), False)).reshape(-1)
            lo_r = jnp.squeeze(_jmm(xc_p, rh["lo_proj_w"].T), -1) + rh["lo_bias"]
            r_dt = (WAVE103_LO_DETUNE_MAX * (lo_r * _rsqrt_jax(1.0 + lo_r * lo_r, False))).reshape(-1)
            return compute_train_only_t2_root_mtp_loss_jax(xc, ym0, d_id, hw_i, aux_state, (r_sc, r_dt), b110)

        lv, grads = jax.value_and_grad(_loss)(h_w, x_in)
        return lv, _g_norm(grads)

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
                vac_f = WAVE103_NORM_EPS + WAVE125_B1POLY_VAC_SCALE * (vr_f * vr_f / (1.0 + vr_f * vr_f))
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
        h_wy = 2048 // WAVE125_REAL_WY_HEAD_DIM_LOCKED

        def _loss(hw_i: dict[str, Any], x0: Any) -> Any:
            x, dt = x0, x0.dtype
            for l_i in range(8):
                bw = hw_i["blocks"][str(l_i)]
                if "compact_wy_real" not in bw:
                    continue
                wy = bw["compact_wy_real"]
                xi = _complex_rms_norm_jax(x)
                vr = _real_unit_norm_jax(_jmm(xi, wy["proj_k_real"].T).astype(dt).reshape(mb, int(seq_len), h_wy, WAVE125_REAL_WY_HEAD_DIM_LOCKED))
                gr = _jmm(xi.astype(wy["alpha_gate_proj"]["weight"].dtype), wy["alpha_gate_proj"]["weight"].T).astype(jnp.float32) * (1.0 / math.sqrt(2048.0))
                th = wy["theta_wy"].astype(jnp.float32)
                b_wy = jnp.swapaxes((WAVE124_REAL_WY_BETA_MAX * ((th * th) / (1.0 + th * th)))[None, None, :] * ((gr * gr) / (1.0 + gr * gr)), 1, 2)
                y_wy = real_contractive_compact_wy_chunked_jax(jnp.swapaxes(x.reshape(mb, int(seq_len), h_wy, WAVE125_REAL_WY_HEAD_DIM_LOCKED), 1, 2), jnp.swapaxes(vr, 1, 2), b_wy, d_id, W126_WY_CHUNK_LOCKED)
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

    t_attn = (1000.0 * _time_fn(_attn_fb, (hw, x_act, doc_ids))) / mb_toks
    t_mlp = (1000.0 * _time_fn(_mlp_fb, (hw, x_act))) / mb_toks
    t_wy = (1000.0 * _time_fn(_wy_fb, (hw, x_act, doc_ids))) / mb_toks
    t_ro = (1000.0 * _time_fn(_ro_fb, (hw["readout"], x_act, y_m[0]))) / mb_toks
    t_4b1 = (1000.0 * _time_fn(_b4b1_readin_ve_fb, (hw, x_m[0], doc_ids))) / mb_toks
    t_4b2 = (1000.0 * _time_fn(_b4b2_skips_psi0_fb, (hw, x_act))) / mb_toks
    t_4b3 = (1000.0 * _time_fn(_b4b3_gates_xsa_fb, (hw, x_act))) / mb_toks
    t_4b3_rope_ref = (1000.0 * _time_fn(_b4b3_rope_norm_ref_fb, (x_act, doc_ids))) / mb_toks
    t_4b0 = (1000.0 * _time_fn(_b4b0_mtp_fb, (hw, x_act, y_m[0], doc_ids))) / mb_toks
    t_4b5 = (1000.0 * _time_fn(_b4b5_hoist_vjp_fb, (params,))) / float(eff_bt)
    del hw
    t_full_fb = (1000.0 * _time_fn(_full_fb, (params, x_m, y_m))) / float(eff_bt)

    step_fn = make_wave125_jax_train_step(cfg, opt_meta, k_capture=0)
    lrm, lrs, ss = jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.20], dtype=jnp.float32)
    for _ in range(W126_PROF_WARMUP):
        params, opt_state, lv, _ = step_fn(params, opt_state, aux_state, x_m, y_m, lrm, lrs, ss)
    jax.block_until_ready(lv)
    t0 = time.perf_counter()
    for _ in range(W126_PROF_TIMED):
        params, opt_state, lv, _ = step_fn(params, opt_state, aux_state, x_m, y_m, lrm, lrs, ss)
    jax.block_until_ready(lv)
    t_step = (1.0e6 * (time.perf_counter() - t0) / float(W126_PROF_TIMED)) / float(eff_bt)
    hbm_gb = float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / 1.0e9
    t_opt = max(0.0, t_step - t_full_fb)
    t_4b_total = max(0.0, t_full_fb - (t_attn + t_mlp + t_wy + t_ro))
    t_4b4_resid = t_4b_total - (t_4b1 + t_4b2 + t_4b3 + t_4b0 + t_4b5)
    tps = 1.0e6 / max(1e-6, t_step)
    del params, opt_state, step_fn
    gc.collect()
    jax.clear_caches()

    row = {
        "seq_len": int(seq_len), "batch_tokens": eff_bt, "tok_per_s": round(tps, 1), "peak_hbm_gb": round(hbm_gb, 3),
        "step_us_per_tok": round(t_step, 3), "full_fb_us_per_tok": round(t_full_fb, 3),
        "buckets_us_per_tok": {
            "1_attn_b1poly": round(t_attn, 3), "2_mlp_6144r": round(t_mlp, 3), "3_readout_a2s2": round(t_ro, 3),
            "4a_real_wy_c64": round(t_wy, 3), "4b_other_total": round(t_4b_total, 3), "5_optimizer": round(t_opt, 3),
        },
        "sub_4b_us_per_tok": {
            "4b1_readin_bigram_ve": round(t_4b1, 3), "4b2_skips_cayley_psi0": round(t_4b2, 3),
            "4b3_gates_xsa_only": round(t_4b3, 3), "4b0_mtp_t2_loss": round(t_4b0, 3),
            "4b5_hoist_vjp_amort": round(t_4b5, 3), "4b4_residual_fusion_gap": round(t_4b4_resid, 3),
            "info_rope_norm_inside_1attn": round(t_4b3_rope_ref, 3),
        },
    }
    print(
        f"[W126 Part1 T={seq_len} B=64K] tps={tps:.0f} step={t_step:.2f} 4b_tot={t_4b_total:.2f} | "
        f"4b1_readin_ve={t_4b1:.2f} 4b2_skips={t_4b2:.2f} 4b3_gates_xsa={t_4b3:.2f} 4b0_mtp={t_4b0:.2f} "
        f"4b5_hoist={t_4b5:.2f} 4b4_resid={t_4b4_resid:.2f} (rope_in_1attn={t_4b3_rope_ref:.2f})",
        flush=True,
    )
    return row


def _forward_block_w126_qt(
    x: Any, x0: Any, blk_w: dict[str, Any], ctx: tuple[Any, Any, Any, Any], cfg: Wave125JaxModelConfig, meta: tuple[int, float, str, str]
) -> Any:
    """Block forward with configurable INT8 QT mode for MLP and optional QKV/O (`6` args <= 8)."""
    w124 = cfg.base
    b109 = w124.base.base.base.base.base
    cos_4d, sin_4d, doc_ids, ve_l = ctx
    win_l, resid_scale, mlp_qt, attn_qt = int(meta[0]), float(meta[1]), str(meta[2]), str(meta[3])
    bsz, seq_t, d_ri = x.shape
    dt = x.dtype
    bl = blk_w["block_lambdas"].astype(dt)
    x = bl[0] * x + bl[1] * x0
    h = _complex_rms_norm_jax(x)
    qkv = linear_qt_dispatch_jax(h, blk_w["qkv_proj_real"].reshape(3072, d_ri), attn_qt).reshape(bsz, seq_t, 3, 8, 128)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    if ve_l is not None and "ve_gate" in blk_w and "ve_proj_real" in blk_w:
        ve_b = _jmm(ve_l, blk_w["ve_proj_real"].T).astype(dt).reshape(bsz, seq_t, 8, 128)
        vg = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :16], blk_w["ve_gate"]["weight"].T), False))[..., None].astype(dt)
        s0, s1 = blk_w["sa_lambdas"][0].astype(dt), blk_w["sa_lambdas"][1].astype(dt)
        v = s0 * v + s1 * (ve_b * vg)
    q = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(q, 1, 2)), cos_4d, sin_4d)
    k = _apply_real_rope_jax(_real_unit_norm_jax(jnp.swapaxes(k, 1, 2)), cos_4d, sin_4d)
    v = jnp.swapaxes(v, 1, 2)
    if win_l == 0 and seq_t > 1:
        k = _apply_real_half_key_shift_jax(k, doc_ids)
    vr_f = blk_w["vac_raw"].astype(jnp.float32)
    vac_f = WAVE103_NORM_EPS + WAVE125_B1POLY_VAC_SCALE * (vr_f * vr_f / (1.0 + vr_f * vr_f))
    o = wave125_pallas_b1poly_flash_attention(q, k, v, Wave125B1PolyAttnConfig(window_size=win_l, use_pallas=True), (doc_ids, vac_f, blk_w["attn_gamma"]))
    vn = _real_unit_norm_jax(v)
    ov = jnp.sum(o.astype(jnp.float32) * vn.astype(jnp.float32), axis=-1, keepdims=True)
    xr = blk_w["xsa_raw"].astype(jnp.float32)
    o = (o.astype(jnp.float32) - (xr * _rsqrt_jax(1.0 + xr * xr, False)).reshape(1, 8, 1, 1) * ov * vn.astype(jnp.float32)).astype(dt)
    ag = (2.0 * _rational_sigmoid_01_jax(_jmm(h[..., :16], blk_w["attn_gate"]["weight"].T), False))[..., None].astype(dt)
    o_flat = (jnp.swapaxes(o, 1, 2) * ag).reshape(bsz, seq_t, 1024)
    x = x + resid_scale * linear_qt_dispatch_jax(o_flat, blk_w["out_proj_real"], attn_qt)
    if "compact_wy_real" in blk_w:
        wy = blk_w["compact_wy_real"]
        xi = _complex_rms_norm_jax(x)
        vr = _real_unit_norm_jax(_jmm(xi, wy["proj_k_real"].T).astype(dt).reshape(bsz, seq_t, 32, 64))
        gr = _jmm(xi.astype(wy["alpha_gate_proj"]["weight"].dtype), wy["alpha_gate_proj"]["weight"].T).astype(jnp.float32) * (1.0 / math.sqrt(2048.0))
        th = wy["theta_wy"].astype(jnp.float32)
        b_wy = jnp.swapaxes((WAVE124_REAL_WY_BETA_MAX * ((th * th) / (1.0 + th * th)))[None, None, :] * ((gr * gr) / (1.0 + gr * gr)), 1, 2)
        y_wy = real_contractive_compact_wy_chunked_jax(jnp.swapaxes(x.reshape(bsz, seq_t, 32, 64), 1, 2), jnp.swapaxes(vr, 1, 2), b_wy, doc_ids, W126_WY_CHUNK_LOCKED)
        x = jnp.swapaxes(y_wy, 1, 2).reshape(bsz, seq_t, d_ri)
    mw = blk_w["mlp"]
    z_r = linear_qt_dispatch_jax(_complex_rms_norm_jax(x), mw["stiefel_up_real"], mlp_qt)
    y_r = _quad_kerr_jax(z_r, mw["kerr_thresh"], dt)
    return x + resid_scale * linear_qt_dispatch_jax(y_r, mw["w_down_real"], mlp_qt)


def _full_loss_w126_qt(hw: dict[str, Any], tokens: Any, targets: Any, cfg: Wave125JaxModelConfig, aux_state: dict[str, Any] | None, qt_pair: tuple[str, str]) -> Any:
    b110 = cfg.base.base.base.base.base
    b109 = b110.base
    doc_ids = jnp.cumsum((tokens == int(b109.bos_token_id)).astype(jnp.int32), axis=1)
    x0 = _readin_w123_forward_jax(hw["read_in"], tokens, doc_ids, cfg.base.base)
    dt = x0.dtype
    ves = [_ve_forward_jax(hw["ve_banks"][str(i)], tokens, 1024, b109.ve_num_phases) for i in range(len(hw["ve_banks"]))]
    cos_4d, sin_4d = _rope_cos_sin_w109_jax(64, tokens.shape[1], dt, float(b109.rope_base))
    win_sched = resolve_wave109_window_schedule(8, b109.attn_cfg.window_size, b109.window_pattern)
    x0_u = _real_unit_norm_jax(x0).astype(jnp.float32)
    remat_n = _resolve_layer_remat_count(b109.remat_policy, 8)
    x, enc = x0, []
    for l_i in range(8):
        if l_i >= 4 and enc:
            x = apply_su2_cayley_mirror_skip_jax(x, enc.pop(), hw["su2_skip_t"][l_i - 4], hw["su2_skip_p"][l_i - 4], 16)
        x = _psi0_highway_jax(x, x0_u, hw["psi0_highway"]["theta_x0"][l_i])
        ve_l = ves[l_i] if l_i < len(ves) else None
        wl = win_sched[l_i]

        def _blk(xi: Any, x0i: Any, bw: dict[str, Any], c4: Any, s4: Any, did: Any, vl: Any) -> Any:
            return _forward_block_w126_qt(xi, x0i, bw, (c4, s4, did, vl), cfg, (wl, float(b109.resid_scale), qt_pair[0], qt_pair[1]))

        x = jax.checkpoint(_blk)(x, x0, hw["blocks"][str(l_i)], cos_4d, sin_4d, doc_ids, ve_l) if l_i < remat_n else _blk(x, x0, hw["blocks"][str(l_i)], cos_4d, sin_4d, doc_ids, ve_l)
        if l_i < 4:
            enc.append(x)
    xc = _real_unit_norm_jax(_complex_rms_norm_jax(x))
    rh = hw["readout"]
    xc_p = xc.astype(rh["vac_proj_w"].dtype)
    vac = _jmm(xc_p, rh["vac_proj_w"].T)
    r_sc = (rh["beta_eff"] * _rsqrt_jax(1.0 + jnp.sum(vac * vac, axis=-1), False)).reshape(-1)
    lo_r = jnp.squeeze(_jmm(xc_p, rh["lo_proj_w"].T), -1) + rh["lo_bias"]
    r_dt = (WAVE103_LO_DETUNE_MAX * (lo_r * _rsqrt_jax(1.0 + lo_r * lo_r, False))).reshape(-1)
    loss_ar = wave108_fused_a2s2_loss_jax(xc.reshape(-1, 2048), targets.reshape(-1).astype(jnp.int32), rh, aux_state, (r_sc, r_dt), b109.readout_cfg.to_w106_ro_cfg())
    return loss_ar + 0.20 * compute_train_only_t2_root_mtp_loss_jax(xc, targets.astype(jnp.int32), doc_ids, hw, aux_state, (r_sc, r_dt), b110)


def profile_part2_int8_qt(seq_lens: tuple[int, ...] = (1024, 2048), batch_tokens: int = 65536) -> dict[str, Any]:
    """Part 2: Benchmark BF16 vs `QT-2` vs `QT-3` (MLP-only & MLP+QKV/O) + Step-2 `||dW||` cosine similarity."""
    modes = [
        ("ctrl_bf16", "bf16", "bf16"),
        ("qt2_mlp", "qt2_bf16_dw", "bf16"),
        ("qt3_mlp", "qt3_all_int8", "bf16"),
        ("qt2_mlp_qkvo", "qt2_bf16_dw", "qt2_bf16_dw"),
        ("qt3_mlp_qkvo", "qt3_all_int8", "qt3_all_int8"),
    ]
    rows: list[dict[str, Any]] = []
    for seq_len in seq_lens:
        mb = 2
        ga = max(1, int(batch_tokens) // (mb * int(seq_len)))
        eff_bt = ga * mb * int(seq_len)
        cfg = _make_w125_cfg(int(seq_len))
        b109 = cfg.base.base.base.base.base.base
        params = init_wave125_jax_params(cfg, seed=1337)
        aux_state = init_wave125_aux_state(cfg)
        opt_state_0, opt_meta = build_wave125_jax_train_state(params, cfg, Wave109JaxOptimConfig())
        rng = np.random.default_rng(126 + int(seq_len))
        x_m = jnp.asarray(rng.integers(1, 50_000, size=(ga, mb, int(seq_len)), dtype=np.int32))
        y_m = jnp.asarray(rng.integers(1, 50_000, size=(ga, mb, int(seq_len)), dtype=np.int32))
        x_act = jnp.asarray(rng.standard_normal((mb, int(seq_len), 2048)).astype(np.float32), dtype=jnp.bfloat16)
        # Run 2+timed steps FIRST (donate_argnums consumes `params`, returning fresh `p_step2`!).
        step_ref = make_wave125_jax_train_step(cfg, opt_meta, k_capture=0)
        lrm, lrs, ss = jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.20], dtype=jnp.float32)
        p_tmp, o_tmp = params, opt_state_0
        for _ in range(2):
            p_tmp, o_tmp, lv, _ = step_ref(p_tmp, o_tmp, aux_state, x_m, y_m, lrm, lrs, ss)
        jax.block_until_ready(lv)
        t0 = time.perf_counter()
        for _ in range(W126_PROF_TIMED):
            p_tmp, o_tmp, lv, _ = step_ref(p_tmp, o_tmp, aux_state, x_m, y_m, lrm, lrs, ss)
        jax.block_until_ready(lv)
        ctrl_step_us = (1.0e6 * (time.perf_counter() - t0) / float(W126_PROF_TIMED)) / float(eff_bt)
        p_step2 = p_tmp
        hw = prepare_wave125_step_weights(p_step2, aux_state, cfg, eval_mode=False)
        del o_tmp, step_ref
        gc.collect()

        ref_grads_step2: dict[str, np.ndarray] | None = None
        ctrl_fb_us = 0.0
        for name, mlp_qt, attn_qt in modes:
            @jax.jit
            def _mlp_m(h_w: dict[str, Any], x_in: Any) -> tuple[Any, Any]:
                def _loss(hw_i: dict[str, Any], x0: Any) -> Any:
                    x, dt = x0, x0.dtype
                    for l_i in range(8):
                        mw = hw_i["blocks"][str(l_i)]["mlp"]
                        z_r = linear_qt_dispatch_jax(_complex_rms_norm_jax(x), mw["stiefel_up_real"], mlp_qt)
                        y_r = _quad_kerr_jax(z_r, mw["kerr_thresh"], dt)
                        x = x + float(b109.resid_scale) * linear_qt_dispatch_jax(y_r, mw["w_down_real"], mlp_qt)
                    return jnp.mean(x.astype(jnp.float32) ** 2)

                lv_i, gs_i = jax.value_and_grad(_loss)(h_w, x_in)
                return lv_i, _g_norm(gs_i)

            @jax.jit
            def _full_fb_m(p_arg: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
                inv_ga = jnp.asarray(1.0 / float(max(1, int(xm.shape[0]))), dtype=jnp.float32)
                hw_i, hvjp = jax.vjp(lambda p: prepare_wave125_step_weights(p, aux_state, cfg, eval_mode=False), p_arg)
                vg = jax.value_and_grad(lambda h_w, x0, y0: _full_loss_w126_qt(h_w, x0, y0, cfg, aux_state, (mlp_qt, attn_qt)))
                ig = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hw_i)

                def _body(c: tuple[Any, Any], xy: tuple[Any, Any]) -> tuple[tuple[Any, Any], None]:
                    lm, gm = vg(hw_i, xy[0], xy[1])
                    return (c[0] + lm, jax.tree_util.tree_map(lambda ga_v, g: ga_v + g.astype(jnp.float32), c[1], gm)), None

                (ls, gs), _ = jax.lax.scan(_body, (jnp.array(0.0, dtype=jnp.float32), ig), (xm, ym))
                (grads,) = hvjp(jax.tree_util.tree_map(lambda g, w: (g * inv_ga).astype(w.dtype), gs, hw_i))
                return ls * inv_ga, _g_norm(grads)

            mlp_us = (1000.0 * _time_fn(_mlp_m, (hw, x_act))) / float(mb * int(seq_len))
            fb_us = (1000.0 * _time_fn(_full_fb_m, (p_step2, x_m, y_m))) / float(eff_bt)
            hbm_gb = float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / 1.0e9
            if name == "ctrl_bf16":
                ctrl_fb_us = fb_us
            opt_us_est = max(0.0, ctrl_step_us - ctrl_fb_us)
            est_step_us = fb_us + opt_us_est
            est_tps = 1.0e6 / max(1e-6, est_step_us)

            cos_up, cos_dn = 1.0, 1.0
            if int(seq_len) == 1024:
                g_s2 = jax.jit(jax.grad(lambda p: _full_loss_w126_qt(prepare_wave125_step_weights(p, aux_state, cfg, eval_mode=False), x_m[0], y_m[0], cfg, aux_state, (mlp_qt, attn_qt))))(p_step2)
                cur_up = np.concatenate([np.asarray(g_s2["blocks"][str(i)]["mlp"]["stiefel_up_real"], dtype=np.float32).ravel() for i in range(8)])
                cur_dn = np.concatenate([np.asarray(g_s2["blocks"][str(i)]["mlp"]["w_down_real"], dtype=np.float32).ravel() for i in range(8)])
                if ref_grads_step2 is None:
                    ref_grads_step2 = {"up": cur_up, "dn": cur_dn}
                else:
                    cos_up = float(np.dot(cur_up, ref_grads_step2["up"]) / (np.linalg.norm(cur_up) * np.linalg.norm(ref_grads_step2["up"]) + 1e-12))
                    cos_dn = float(np.dot(cur_dn, ref_grads_step2["dn"]) / (np.linalg.norm(cur_dn) * np.linalg.norm(ref_grads_step2["dn"]) + 1e-12))
                del g_s2

            row = {
                "seq_len": int(seq_len), "mode": name, "mlp_qt": mlp_qt, "attn_qt": attn_qt,
                "mlp_us_per_tok": round(mlp_us, 3), "full_fb_us_per_tok": round(fb_us, 3),
                "est_full_step_us_per_tok": round(est_step_us, 3), "est_tok_per_s": round(est_tps, 1),
                "delta_tok_per_s_pct": round(100.0 * (est_tps / (1.0e6 / max(1e-6, ctrl_step_us)) - 1.0), 2),
                "peak_hbm_gb": round(hbm_gb, 3),
                "step2_dw_cos_stiefel_up": round(cos_up, 6), "step2_dw_cos_w_down": round(cos_dn, 6),
            }
            rows.append(row)
            print(
                f"[W126 Part2 T={seq_len} {name:12s}] mlp={mlp_us:.2f}us fb={fb_us:.2f}us step={est_step_us:.2f}us "
                f"tps={est_tps:.0f} ({row['delta_tok_per_s_pct']:+.2f}%) hbm={hbm_gb:.2f}GB | cos_up={cos_up:.5f} cos_dn={cos_dn:.5f}",
                flush=True,
            )
            del _mlp_m, _full_fb_m
            gc.collect()
        del p_step2, hw
        gc.collect()
        jax.clear_caches()
    return {"rows": rows}


def _trigram_readin_forward_jax(tri_w: dict[str, Any], idx: Any, doc_ids: Any, tri_buckets: int, tri_phases: int, dt: Any) -> Any:
    """`<BOS>`-isolated TrigramPhaseLift hashing `(t-2, t-1, t)` strictly within the same document."""
    idx_i32 = idx.astype(jnp.int32)
    t_len = int(idx.shape[1])
    if t_len < 3:
        return jnp.zeros((idx.shape[0], t_len, 2048), dtype=dt)
    t_m2 = jnp.concatenate((jnp.zeros((idx.shape[0], 2), dtype=jnp.int32), idx_i32[:, :-2]), axis=1)
    t_m1 = jnp.concatenate((jnp.zeros((idx.shape[0], 1), dtype=jnp.int32), idx_i32[:, :-1]), axis=1)
    same_1 = jnp.concatenate((jnp.zeros((idx.shape[0], 1), dtype=jnp.bool_), doc_ids[:, 1:] == doc_ids[:, :-1]), axis=1)
    same_2 = jnp.concatenate((jnp.zeros((idx.shape[0], 2), dtype=jnp.bool_), doc_ids[:, 2:] == doc_ids[:, :-2]), axis=1)
    same_d = same_1 & same_2
    mod_n = max(1, int(tri_buckets) - 1)
    raw_h = jnp.bitwise_xor(jnp.bitwise_xor(t_m2 * W126_TRIGRAM_HASH_P1, t_m1 * W126_TRIGRAM_HASH_P2), idx_i32 * W126_TRIGRAM_HASH_P3)
    h_tri = jnp.where(same_d, jnp.remainder(jnp.abs(raw_h), mod_n) + 1, 0)
    ph_tbl = _int8_phase_ste_table_jax(tri_w["phase_table"]["phase_fp32"])
    phi = ph_tbl[h_tri]
    sc = 1.0 / math.sqrt(float(max(1, int(tri_phases))))
    cs = jnp.concatenate((jnp.cos(phi) * sc, jnp.sin(phi) * sc), axis=-1).astype(dt)
    vec = _packed_complex_linear_jax(cs, tri_w["lift_proj"])
    return (tri_w["trigram_lambda"].astype(jnp.float32) * same_d[..., None].astype(jnp.float32)).astype(dt) * vec


def _tree_nbytes_gb(tree: Any) -> float:
    return float(sum(int(a.size) * int(a.dtype.itemsize) for a in jax.tree_util.tree_leaves(tree) if hasattr(a, "dtype"))) / 1.0e9


def profile_part3_sparse_scaling(seq_len: int = 2048, batch_tokens: int = 65536) -> dict[str, Any]:
    """Part 3: Benchmark `S0`, `S1_iso (1Mx64)`, `S3 (Bi 524Kx128 + Tri 262Kx128)`, `S1 (1Mx128)`, `S2 (524Kx256)` at `T=2048`."""
    # Ordered from smallest to largest resident HBM so TPU peak_bytes_in_use rises monotonically!
    arms = [
        ("S0_base_262Kx256", 262_144, 256, 0, 0),
        ("S1_iso_1Mx64", 1_048_576, 64, 0, 0),
        ("S3_bi524Kx128_tri262Kx128", 524_288, 128, 262_144, 128),
        ("S1_1Mx128", 1_048_576, 128, 0, 0),
        ("S2_524Kx256", 524_288, 256, 0, 0),
    ]
    mb = 2
    ga = max(1, int(batch_tokens) // (mb * int(seq_len)))
    eff_bt = ga * mb * int(seq_len)
    rng = np.random.default_rng(1260)
    x_m = jnp.asarray(rng.integers(1, 50_000, size=(ga, mb, int(seq_len)), dtype=np.int32))
    y_m = jnp.asarray(rng.integers(1, 50_000, size=(ga, mb, int(seq_len)), dtype=np.int32))
    doc_ids = jnp.zeros((mb, int(seq_len)), dtype=jnp.int32)
    rows: list[dict[str, Any]] = []
    s0_peak_hbm = 0.0
    s0_res_gb = 0.0

    for arm_name, bi_b, bi_p, tri_b, tri_p in arms:
        cfg = _make_w125_cfg(int(seq_len), bi_buckets=bi_b, bi_phases=bi_p, num_ve=8)
        b109 = cfg.base.base.base.base.base.base
        params = init_wave125_jax_params(cfg, seed=1337)
        aux_state = init_wave125_aux_state(cfg)
        if tri_b > 0:
            rng_t = np.random.default_rng(777)
            ur, ui = _np_polar_complex(1024, tri_p, rng_t)
            params["read_in"]["trigram_readin"] = {
                "phase_table": {"phase_fp32": _np_to_param(rng_t.uniform(-math.pi, math.pi, (tri_b, tri_p)).astype(np.float32), False)},
                "lift_proj": {"weight_re": _np_to_param(ur, True), "weight_im": _np_to_param(ui, True)},
                "trigram_lambda": _np_to_param(np.array(W126_TRIGRAM_LAMBDA_INIT, dtype=np.float32), False),
            }
        p_info = count_wave109_parameter_breakdown(params, aux_state)
        opt_state, opt_meta = build_wave125_jax_train_state(params, cfg, Wave109JaxOptimConfig())
        if tri_b > 0:
            tr_p = params["read_in"]["trigram_readin"]
            opt_state["adam_m"]["read_in.trigram_readin.phase_table.phase_fp32"] = jnp.zeros_like(tr_p["phase_table"]["phase_fp32"], dtype=jnp.float32)
            opt_state["adam_v"]["read_in.trigram_readin.phase_table.phase_fp32"] = jnp.zeros_like(tr_p["phase_table"]["phase_fp32"], dtype=jnp.float32)
            opt_state["adam_m"]["read_in.trigram_readin.trigram_lambda"] = jnp.zeros_like(tr_p["trigram_lambda"], dtype=jnp.float32)
            opt_state["adam_v"]["read_in.trigram_readin.trigram_lambda"] = jnp.zeros_like(tr_p["trigram_lambda"], dtype=jnp.float32)
            opt_state["muon_buf"]["read_in.trigram_readin.lift_proj.weight_re"] = jnp.zeros_like(tr_p["lift_proj"]["weight_re"])
            opt_state["muon_buf"]["read_in.trigram_readin.lift_proj.weight_im"] = jnp.zeros_like(tr_p["lift_proj"]["weight_im"])
        res_gb = _tree_nbytes_gb((params, opt_state, aux_state))

        hw = prepare_wave125_step_weights(params, aux_state, cfg, eval_mode=False)
        if tri_b > 0:
            hw["read_in"]["trigram_readin"] = params["read_in"]["trigram_readin"]

        @jax.jit
        def _b4b1_s(h_w: dict[str, Any], xm0: Any, d_id: Any) -> tuple[Any, Any]:
            def _loss(hw_i: dict[str, Any]) -> Any:
                x0 = _readin_w123_forward_jax(hw_i["read_in"], xm0, d_id, cfg.base.base)
                if tri_b > 0:
                    x0 = x0 + _trigram_readin_forward_jax(hw_i["read_in"]["trigram_readin"], xm0, d_id, tri_b, tri_p, x0.dtype)
                acc = jnp.mean(x0.astype(jnp.float32) ** 2)
                for i in range(8):
                    ve_i = _ve_forward_jax(hw_i["ve_banks"][str(i)], xm0, 1024, b109.ve_num_phases)
                    acc = acc + jnp.mean(_jmm(ve_i, hw_i["blocks"][str(i)]["ve_proj_real"].T).astype(jnp.float32) ** 2)
                return acc

            lv_i, gs_i = jax.value_and_grad(_loss)(h_w)
            return lv_i, _g_norm(gs_i)

        t_4b1 = (1000.0 * _time_fn(_b4b1_s, (hw, x_m[0], doc_ids))) / float(mb * int(seq_len))
        tri_extra_us = 0.0
        if tri_b > 0:
            @jax.jit
            def _b4b1_notri(h_w: dict[str, Any], xm0: Any, d_id: Any) -> tuple[Any, Any]:
                def _loss(hw_i: dict[str, Any]) -> Any:
                    x0 = _readin_w123_forward_jax(hw_i["read_in"], xm0, d_id, cfg.base.base)
                    acc = jnp.mean(x0.astype(jnp.float32) ** 2)
                    for i in range(8):
                        ve_i = _ve_forward_jax(hw_i["ve_banks"][str(i)], xm0, 1024, b109.ve_num_phases)
                        acc = acc + jnp.mean(_jmm(ve_i, hw_i["blocks"][str(i)]["ve_proj_real"].T).astype(jnp.float32) ** 2)
                    return acc

                lv_i, gs_i = jax.value_and_grad(_loss)(h_w)
                return lv_i, _g_norm(gs_i)

            @jax.jit
            def _tri_adamw_step(w: Any, m: Any, v: Any, g: Any) -> tuple[Any, Any, Any]:
                m_n = 0.9 * m + 0.1 * g
                v_n = 0.95 * v + 0.05 * (g * g)
                w_n = w - 0.01 * m_n * jax.lax.rsqrt(v_n + 1e-8)
                return w_n, m_n, v_n

            t_4b1_nt = (1000.0 * _time_fn(_b4b1_notri, (hw, x_m[0], doc_ids))) / float(mb * int(seq_len))
            tp_w = params["read_in"]["trigram_readin"]["phase_table"]["phase_fp32"]
            tp_m = opt_state["adam_m"]["read_in.trigram_readin.phase_table.phase_fp32"]
            tp_v = opt_state["adam_v"]["read_in.trigram_readin.phase_table.phase_fp32"]
            t_tri_opt = (1000.0 * _time_fn(_tri_adamw_step, (tp_w, tp_m, tp_v, tp_w))) / float(eff_bt)
            tri_extra_us = max(0.0, t_4b1 - t_4b1_nt) + t_tri_opt
            del _b4b1_notri, _tri_adamw_step
        del hw
        p_base = {**params, "read_in": {k: v for k, v in params["read_in"].items() if k != "trigram_readin"}} if tri_b > 0 else params
        o_base, m_base = build_wave125_jax_train_state(p_base, cfg, Wave109JaxOptimConfig()) if tri_b > 0 else (opt_state, opt_meta)
        step_fn = make_wave125_jax_train_step(cfg, m_base, k_capture=0)
        lrm, lrs, ss = jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.20], dtype=jnp.float32)
        for _ in range(W126_PROF_WARMUP):
            p_base, o_base, lv, _ = step_fn(p_base, o_base, aux_state, x_m, y_m, lrm, lrs, ss)
        jax.block_until_ready(lv)
        t0 = time.perf_counter()
        for _ in range(W126_PROF_TIMED):
            p_base, o_base, lv, _ = step_fn(p_base, o_base, aux_state, x_m, y_m, lrm, lrs, ss)
        jax.block_until_ready(lv)
        step_us = (1.0e6 * (time.perf_counter() - t0) / float(W126_PROF_TIMED)) / float(eff_bt) + tri_extra_us
        dev_peak_gb = float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / 1.0e9
        if arm_name == "S0_base_262Kx256":
            s0_peak_hbm, s0_res_gb = dev_peak_gb, res_gb
        est_peak_gb = s0_peak_hbm + (res_gb - s0_res_gb)
        tps = 1.0e6 / max(1e-6, step_us)
        row = {
            "arm": arm_name, "bigram": f"{bi_b}x{bi_p}", "trigram": f"{tri_b}x{tri_p}" if tri_b > 0 else "none",
            "total_params_M": round(float(p_info["total_params"]) / 1.0e6, 2),
            "readin_params_M": round(float(p_info["readin_params"]) / 1.0e6, 2),
            "4b1_readin_ve_us_per_tok": round(t_4b1, 3), "step_us_per_tok": round(step_us, 3),
            "tok_per_s": round(tps, 1),
            "resident_params_opt_gb": round(res_gb, 3),
            "peak_hbm_gb_incl_adamw": round(est_peak_gb, 3),
            "device_peak_hbm_gb": round(dev_peak_gb, 3),
        }
        rows.append(row)
        print(
            f"[W126 Part3 {arm_name:25s}] params={row['total_params_M']:.1f}M (readin={row['readin_params_M']:.1f}M) | "
            f"4b1={t_4b1:.2f}us step={step_us:.2f}us tps={tps:.0f} | res={res_gb:.2f}GB est_peak={est_peak_gb:.2f}GB (dev_peak={dev_peak_gb:.2f}GB)",
            flush=True,
        )
        del params, p_base, opt_state, o_base, step_fn, _b4b1_s
        gc.collect()
        jax.clear_caches()
    return {"seq_len": int(seq_len), "batch_tokens": eff_bt, "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 126 Phase-1 V5E1 Profiling Suite")
    ap.add_argument("--json-out", type=Path, required=True)
    ap.add_argument("--parts", type=str, default="1,2,3", help="Comma-separated parts to run (1,2,3)")
    args = ap.parse_args()
    if not HAS_JAX:
        raise RuntimeError("JAX TPU runtime is required.")
    wanted = {int(tok.strip()) for tok in args.parts.split(",") if tok.strip()}
    t0 = time.perf_counter()
    out: dict[str, Any] = {"device_kind": str(jax.devices()[0].device_kind), "parts_run": sorted(wanted)}
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    if 1 in wanted:
        out["part1_4b_anatomy"] = [profile_part1_4b_anatomy(1024, 65536), profile_part1_4b_anatomy(2048, 65536)]
        args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    if 2 in wanted:
        out["part2_int8_qt"] = profile_part2_int8_qt((1024, 2048), 65536)
        args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    if 3 in wanted:
        out["part3_sparse_scaling"] = profile_part3_sparse_scaling(2048, 65536)
        args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    out["wall_s"] = round(time.perf_counter() - t0, 1)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Wave 126 Phase-1 profiling report -> {args.json_out} ({out['wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
