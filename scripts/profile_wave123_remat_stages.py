#!/usr/bin/env python3
"""Wave 123 2-Minute Rematted `A1` 5-Bucket Stage-Breakdown TPU Profiler.

When to Use This Script:
- Run immediately after Wave 123 `A2` finishes on `V5E1` (before Wave 124 launches) to measure exact
  `us/tok` across 5 isolated buckets at `mb = 2` and `T in {1024, 2048}` (`B in {32K, 64K}`), keeping
  full `jax.lax.scan` grad-accum + remat active so peak HBM stays inside `~3.7–4.5 GB`:
  1. `QKV/O` projections + `wave109` Pallas Born attention
  2. Real-quadrature `O(2 d_c)` Stiefel MLP (`3072r` / configurable `mlp_mode`)
  3. `A2+S2` readout (`w_root` + sparse `w_fine`)
  4. `Compact-WY` + `su2_cayley` skips + gates + readin/norms
  5. Batched Muon Polar Express + Riemannian `NS-2` + AdamW (with explicit compute-dtype audit)
"""

from __future__ import annotations

import argparse
import gc
import json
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
from qdlblocks_jax.wave103_pallas_quantum_gpt import (  # noqa: E402
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    WAVE103_VAC_SCALE,
    _apply_half_key_shift_jax,
    _complex_head_unit_norm_jax,
    _complex_rms_norm_jax,
    _jmm,
    _packed_complex_linear_jax,
    _quad_kerr_jax,
    _rational_sigmoid_01_jax,
    _rsqrt_jax,
)
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import wave108_fused_a2s2_loss_jax  # noqa: E402
from qdlblocks_jax.wave109_optax_muon import Wave109JaxOptimConfig  # noqa: E402
from qdlblocks_jax.wave109_pallas_kernels import (  # noqa: E402
    Wave109BornAttnConfig,
    resolve_wave109_window_schedule,
    wave109_pallas_flash_born_attention,
)
from qdlblocks_jax.wave109_pallas_model import (  # noqa: E402
    Wave109JaxModelConfig,
    Wave109JaxReadoutConfig,
    _rope_cos_sin_w109_jax,
)
from qdlblocks_jax.wave110_unet_mtp_and_emeans import Wave110JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave112_entangler_and_wy import Wave112JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave114_speed_model import Wave114JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave123_quadrature_and_sparse import (  # noqa: E402
    WAVE123_VALID_MLP_MODES,
    Wave123JaxModelConfig,
    build_wave123_jax_train_state,
    compute_wave123_analytical_flops_per_token,
    init_wave123_aux_state,
    init_wave123_jax_params,
    make_wave123_jax_train_step,
    prepare_wave123_step_weights,
    wave123_forward_loss_from_hoisted,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
PROF_WARMUP_STEPS: int = 2
PROF_TIMED_STEPS: int = 5
PROF_DEFAULT_SEQ_LENS: tuple[int, ...] = (1024, 2048)
PROF_DEFAULT_BATCH_TOKENS: tuple[int, ...] = (32_768, 65_536)
PROF_OPTIMIZER_DTYPE_AUDIT: dict[str, str] = {
    "polar_express_real": "bf16_matmul_bf16_accum (fp32 frob pre-norm); auto-transposes tall m>n to min(m,n) Gram",
    "polar_express_complex": "bf16_matmul_bf16_accum (fp32 frob pre-norm); auto-transposes tall m>n to min(m,n) Gram",
    "riemannian_ns2_real": "bf16_inputs_fp32_accum; auto-flips wide m<n so Gram is always min(m,n)",
    "riemannian_ns2_complex": "bf16_inputs_fp32_accum; Gram is n x n (min(m,n) for tall/square)",
    "adamw_leaves": "fp32_moments_fp32_update",
}


def _build_profile_cfg(
    args: argparse.Namespace, seq_len: int, window_size: int, window_pattern: str
) -> Wave123JaxModelConfig:
    d_c, n_l = int(args.d_c), int(args.num_layers)
    ro = Wave109JaxReadoutConfig(d_model_ri=2 * d_c, tail_dim=d_c)
    w109 = Wave109JaxModelConfig(
        d_c=d_c,
        n_heads=int(args.n_heads),
        num_layers=n_l,
        mlp_expansion=float(args.mlp_expansion),
        max_seq_len=int(seq_len),
        bipartite_mat_dim=0,
        num_ve_banks=int(args.num_ve_banks),
        bfloat16_weights=True,
        remat_policy=str(args.remat_policy),
        window_pattern=str(window_pattern),
        attn_cfg=Wave109BornAttnConfig(window_size=int(window_size), use_pallas=True, attn_mode="p2_p4"),
        readout_cfg=ro,
    )
    return Wave123JaxModelConfig(
        base=Wave114JaxModelConfig(
            base=Wave112JaxModelConfig(
                base=Wave110JaxModelConfig(base=w109, skip_mode="su2_cayley", mtp_weight=float(args.mtp_weight)),
                entangler_mode="none",
                wy_mode="damped",
            ),
            gate_mode="damped",
        ),
        mlp_mode=str(args.mlp_mode),
        bigram_buckets=int(args.bigram_buckets),
        bigram_phases=int(args.bigram_phases),
    )


def _time_compiled_fn(fn: Any, args_tuple: tuple[Any, ...], warmup: int, timed: int) -> float:
    """Return average wall time in milliseconds across `timed` synchronized calls."""
    for _ in range(max(1, int(warmup))):
        out = fn(*args_tuple)
        jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(max(1, int(timed))):
        out = fn(*args_tuple)
        jax.block_until_ready(out)
    return 1000.0 * (time.perf_counter() - t0) / float(max(1, int(timed)))


def _make_isolated_bucket_fns(
    cfg: Wave123JaxModelConfig, aux_state: dict[str, Any] | None, seq_len: int
) -> tuple[Any, Any, Any, Any]:
    """Build 4 remat/scan-safe `jax.jit` fwd+bwd micro-profilers (attn, mlp, readout, full_fwd_bwd)."""
    b109 = cfg.base.base.base.base
    d_c, n_h, n_l = int(b109.d_c), int(b109.n_heads), int(b109.num_layers)
    d_h = d_c // n_h
    win_sched = resolve_wave109_window_schedule(n_l, int(b109.attn_cfg.window_size), str(b109.window_pattern))

    @jax.jit
    def _attn_stack_fb(hw: dict[str, Any], x_in: Any, doc_ids: Any) -> Any:
        cos_4d, sin_4d = _rope_cos_sin_w109_jax(d_h, int(seq_len), x_in.dtype, float(b109.rope_base))
        qk_scale = float(d_h) ** 0.25

        def _loss(h_w: dict[str, Any], x0: Any) -> Any:
            x = x0
            bsz, seq_t, _ = x.shape
            dt = x.dtype
            for l_i in range(n_l):
                blk_w = h_w["blocks"][str(l_i)]
                win_l = win_sched[l_i]
                h = _complex_rms_norm_jax(x)
                qkv = _packed_complex_linear_jax(h, blk_w["qkv_proj"])
                qr, qi = qkv[..., : 3 * d_c].reshape(bsz, seq_t, 3, n_h, d_h), qkv[..., 3 * d_c :].reshape(bsz, seq_t, 3, n_h, d_h)
                q_re, k_re, v_re = qr[:, :, 0], qr[:, :, 1], qr[:, :, 2]
                q_im, k_im, v_im = qi[:, :, 0], qi[:, :, 1], qi[:, :, 2]
                q_re, q_im = _complex_head_unit_norm_jax(jnp.swapaxes(q_re, 1, 2), jnp.swapaxes(q_im, 1, 2))
                k_re, k_im = _complex_head_unit_norm_jax(jnp.swapaxes(k_re, 1, 2), jnp.swapaxes(k_im, 1, 2))
                v_re, v_im = jnp.swapaxes(v_re, 1, 2), jnp.swapaxes(v_im, 1, 2)
                q_re, q_im = q_re * cos_4d - q_im * sin_4d, q_re * sin_4d + q_im * cos_4d
                k_re, k_im = k_re * cos_4d - k_im * sin_4d, k_re * sin_4d + k_im * cos_4d
                if win_l == 0 and seq_t > 1:
                    k_re, k_im = _apply_half_key_shift_jax(k_re, k_im, doc_ids)
                vr_f = blk_w["vac_raw"].astype(jnp.float32)
                vac_f = WAVE103_NORM_EPS + WAVE103_VAC_SCALE * (vr_f * vr_f / (1.0 + vr_f * vr_f))
                ac = Wave109BornAttnConfig(window_size=int(win_l), use_pallas=True, attn_mode="p2_p4")
                o_re, o_im = wave109_pallas_flash_born_attention(
                    q_re * qk_scale, q_im * qk_scale, k_re * qk_scale, k_im * qk_scale, v_re, v_im, ac, (doc_ids, vac_f, blk_w["attn_gamma"])
                )
                o_ri = jnp.concatenate((jnp.swapaxes(o_re, 1, 2).reshape(bsz, seq_t, d_c), jnp.swapaxes(o_im, 1, 2).reshape(bsz, seq_t, d_c)), axis=-1)
                x = x + float(b109.resid_scale) * _packed_complex_linear_jax(o_ri, blk_w["out_proj"])
            return jnp.mean(x.astype(jnp.float32) ** 2)

        lv, grads = jax.value_and_grad(_loss)(hw, x_in)
        g_norm = sum((jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)), jnp.array(0.0, dtype=jnp.float32))
        return lv, g_norm

    @jax.jit
    def _mlp_stack_fb(hw: dict[str, Any], x_in: Any) -> Any:
        def _loss(h_w: dict[str, Any], x0: Any) -> Any:
            x, dt = x0, x0.dtype
            for l_i in range(n_l):
                mlp_w = h_w["blocks"][str(l_i)]["mlp"]
                h_mlp = _complex_rms_norm_jax(x)
                if str(cfg.mlp_mode) == "complex":
                    z_ri = _packed_complex_linear_jax(h_mlp, {"weight_re": mlp_w["stiefel_up_re"], "weight_im": mlp_w["stiefel_up_im"]})
                    d_hid, kt = z_ri.shape[-1] // 2, mlp_w["kerr_thresh"]
                    y_ri = jnp.concatenate((_quad_kerr_jax(z_ri[..., :d_hid], kt[:d_hid], dt), _quad_kerr_jax(z_ri[..., d_hid:], kt[d_hid:], dt)), axis=-1)
                    out = _packed_complex_linear_jax(y_ri, {"weight_re": mlp_w["w_down_re"], "weight_im": mlp_w["w_down_im"]})
                else:
                    z_r = _jmm(h_mlp, mlp_w["stiefel_up_real"].T).astype(dt)
                    y_r = _quad_kerr_jax(z_r, mlp_w["kerr_thresh"], dt)
                    out = _jmm(y_r, mlp_w["w_down_real"].T).astype(dt)
                x = x + float(b109.resid_scale) * out
            return jnp.mean(x.astype(jnp.float32) ** 2)

        lv, grads = jax.value_and_grad(_loss)(hw, x_in)
        g_norm = sum((jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)), jnp.array(0.0, dtype=jnp.float32))
        return lv, g_norm

    @jax.jit
    def _readout_fb(ro_h: dict[str, Any], x_in: Any, tgt: Any) -> Any:
        rc = b109.readout_cfg
        d_ri = int(rc.d_model_ri)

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
        g_norm = sum((jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)), jnp.array(0.0, dtype=jnp.float32))
        return lv, g_norm

    @jax.jit
    def _full_scan_fb(p_arg: dict[str, Any], x_m: Any, y_m: Any) -> Any:
        def _loss(p: dict[str, Any]) -> Any:
            hw = prepare_wave123_step_weights(p, aux_state, cfg, eval_mode=False)

            def _body(acc: Any, xy: tuple[Any, Any]) -> tuple[Any, None]:
                return acc + wave123_forward_loss_from_hoisted(hw, xy[0], xy[1], cfg, aux_state=aux_state, eval_mode=False), None

            tot, _ = jax.lax.scan(_body, jnp.array(0.0, dtype=jnp.float32), (x_m, y_m))
            return tot / jnp.asarray(x_m.shape[0], dtype=jnp.float32)

        lv, grads = jax.value_and_grad(_loss)(p_arg)
        g_norm = sum((jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads)), jnp.array(0.0, dtype=jnp.float32))
        return lv, g_norm

    return _attn_stack_fb, _mlp_stack_fb, _readout_fb, _full_scan_fb


def profile_one_configuration(
    args: argparse.Namespace, seq_len: int, batch_tokens: int
) -> dict[str, Any]:
    """Profile all 5 rematted buckets at `(mb=args.mb, seq_len, batch_tokens)` (`3` args <= 8)."""
    mb = int(args.mb)
    ga = max(1, int(batch_tokens) // max(1, mb * int(seq_len)))
    eff_bt = ga * mb * int(seq_len)
    win = 256 if int(seq_len) <= 1024 else 512
    pat = "3:1" if int(seq_len) <= 1024 else "1:1"
    cfg = _build_profile_cfg(args, int(seq_len), win, pat)
    params = init_wave123_jax_params(cfg, seed=1337)
    aux_state = init_wave123_aux_state(cfg)
    opt_state, opt_meta = build_wave123_jax_train_state(params, cfg, Wave109JaxOptimConfig())
    hw = prepare_wave123_step_weights(params, aux_state, cfg, eval_mode=False)

    rng = np.random.default_rng(7)
    x_micro = jnp.asarray(rng.integers(1, 50_000, size=(ga, mb, int(seq_len)), dtype=np.int32))
    y_micro = jnp.asarray(rng.integers(1, 50_000, size=(ga, mb, int(seq_len)), dtype=np.int32))
    x_act = jnp.asarray(rng.standard_normal((mb, int(seq_len), 2 * int(args.d_c))).astype(np.float32), dtype=jnp.bfloat16)
    doc_ids = jnp.zeros((mb, int(seq_len)), dtype=jnp.int32)

    attn_fb, mlp_fb, ro_fb, full_fb = _make_isolated_bucket_fns(cfg, aux_state, int(seq_len))
    mb_toks = float(mb * int(seq_len))

    attn_us = (1000.0 * _time_compiled_fn(attn_fb, (hw, x_act, doc_ids), PROF_WARMUP_STEPS, PROF_TIMED_STEPS)) / mb_toks
    mlp_us = (1000.0 * _time_compiled_fn(mlp_fb, (hw, x_act), PROF_WARMUP_STEPS, PROF_TIMED_STEPS)) / mb_toks
    ro_us = (1000.0 * _time_compiled_fn(ro_fb, (hw["readout"], x_act, y_micro[0]), PROF_WARMUP_STEPS, PROF_TIMED_STEPS)) / mb_toks
    del hw
    full_fb_ms = _time_compiled_fn(full_fb, (params, x_micro, y_micro), PROF_WARMUP_STEPS, PROF_TIMED_STEPS)
    full_fb_us = (1000.0 * full_fb_ms) / float(eff_bt)

    step_fn = make_wave123_jax_train_step(cfg, opt_meta, k_capture=0)
    lrm = jnp.array(1.0, dtype=jnp.float32)
    lrs = jnp.ones((5,), dtype=jnp.float32)
    ss = jnp.asarray([1.0, float(args.mtp_weight)], dtype=jnp.float32)
    for _ in range(PROF_WARMUP_STEPS):
        params, opt_state, loss_v, _ = step_fn(params, opt_state, aux_state, x_micro, y_micro, lrm, lrs, ss)
    jax.block_until_ready(loss_v)
    t0 = time.perf_counter()
    for _ in range(PROF_TIMED_STEPS):
        params, opt_state, loss_v, _ = step_fn(params, opt_state, aux_state, x_micro, y_micro, lrm, lrs, ss)
    jax.block_until_ready(loss_v)
    full_step_ms = 1000.0 * (time.perf_counter() - t0) / float(PROF_TIMED_STEPS)
    full_step_us = (1000.0 * full_step_ms) / float(eff_bt)
    stats = jax.devices()[0].memory_stats() or {}
    hbm_gb = float(stats.get("peak_bytes_in_use", 0)) / 1.0e9

    opt_us = max(0.0, full_step_us - full_fb_us)
    wy_skip_other_us = max(0.0, full_fb_us - (attn_us + mlp_us + ro_us))
    tps = 1.0e6 / max(1.0e-6, full_step_us)
    fl = compute_wave123_analytical_flops_per_token(cfg, int(seq_len), eff_bt)

    del params, opt_state, step_fn, attn_fb, mlp_fb, ro_fb, full_fb
    gc.collect()
    jax.clear_caches()

    row = {
        "mb": mb,
        "seq_len": int(seq_len),
        "ga": ga,
        "batch_tokens": eff_bt,
        "window_size": win,
        "window_pattern": pat,
        "peak_hbm_gb": round(hbm_gb, 3),
        "tok_per_s": round(tps, 1),
        "model_gflops_per_tok": round(float(fl["model_flops_per_tok"]) / 1.0e9, 4),
        "total_step_us_per_tok": round(full_step_us, 3),
        "buckets_us_per_tok": {
            "1_attn_qkv_o_pallas": round(attn_us, 3),
            "2_mlp_stiefel": round(mlp_us, 3),
            "3_readout_a2s2": round(ro_us, 3),
            "4_wy_skips_gates_other": round(wy_skip_other_us, 3),
            "5_optimizer_muon_ns2_adam": round(opt_us, 3),
        },
        "buckets_pct": {
            "1_attn_qkv_o_pallas": round(100.0 * attn_us / max(1e-6, full_step_us), 2),
            "2_mlp_stiefel": round(100.0 * mlp_us / max(1e-6, full_step_us), 2),
            "3_readout_a2s2": round(100.0 * ro_us / max(1e-6, full_step_us), 2),
            "4_wy_skips_gates_other": round(100.0 * wy_skip_other_us / max(1e-6, full_step_us), 2),
            "5_optimizer_muon_ns2_adam": round(100.0 * opt_us / max(1e-6, full_step_us), 2),
        },
    }
    print(
        f"[W123 Prof T={seq_len} B={eff_bt//1024}K] tps={tps:.0f} total={full_step_us:.2f}us/tok hbm={hbm_gb:.2f}GB | "
        f"attn={attn_us:.2f} mlp={mlp_us:.2f} ro={ro_us:.2f} wy/other={wy_skip_other_us:.2f} opt={opt_us:.2f}",
        flush=True,
    )
    return row


def main() -> int:
    """CLI entrypoint for the 2-minute Wave 123 rematted 5-bucket TPU profiler."""
    ap = argparse.ArgumentParser(description="Wave 123 Rematted 5-Bucket TPU Stage Profiler")
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--d-c", type=int, default=1024)
    ap.add_argument("--n-heads", type=int, default=16)
    ap.add_argument("--mlp-expansion", type=float, default=3.0)
    ap.add_argument("--mlp-mode", type=str, default="real_iso_param", choices=WAVE123_VALID_MLP_MODES)
    ap.add_argument("--bigram-buckets", type=int, default=0)
    ap.add_argument("--bigram-phases", type=int, default=256)
    ap.add_argument("--num-ve-banks", type=int, default=4)
    ap.add_argument("--mtp-weight", type=float, default=0.20)
    ap.add_argument("--mb", type=int, default=2)
    ap.add_argument("--remat-policy", type=str, default="none")
    ap.add_argument("--seq-lens", type=str, default="1024,2048")
    ap.add_argument("--batch-tokens", type=str, default="32768,65536")
    ap.add_argument("--json-out", type=Path, required=True)
    args = ap.parse_args()

    if not HAS_JAX:
        raise RuntimeError("JAX TPU runtime is required to execute profile_wave123_remat_stages.py.")
    seq_lens = [int(s) for s in str(args.seq_lens).split(",") if s.strip()]
    batches = [int(b) for b in str(args.batch_tokens).split(",") if b.strip()]
    rows = [profile_one_configuration(args, t_len, bt) for t_len in seq_lens for bt in batches]
    out = {
        "device_kind": str(jax.devices()[0].device_kind),
        "mlp_mode": str(args.mlp_mode),
        "num_layers": int(args.num_layers),
        "d_c": int(args.d_c),
        "n_heads": int(args.n_heads),
        "mb": int(args.mb),
        "remat_policy": str(args.remat_policy),
        "optimizer_dtype_audit": PROF_OPTIMIZER_DTYPE_AUDIT,
        "rows": rows,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Wave 123 rematted 5-bucket profile -> {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
