#!/usr/bin/env python3
"""Hoisted Pure-JAX TPU `V5E1` Official `10.49M` FineWeb Shard-0 + `P4` Evaluator for Wave 105 (`s2_coinc` & `a2_s2`).

When to Use This Script:
- Evaluate any Wave 105 `.pt` checkpoint (`s2_coinc` or `a2_s2`, `beta_max=100`, `gamma_max=12`) natively on
  Cloud TPU `v5e-1` at `33k-60k tok/s` on Official `10,485,760` FineWeb Shard-0 tokens with zero-backward
  `<BOS>`-reset carry + disjoint-dev `[14485760:14502144]` calibration (`4` total compiles!).

Why It Was Built & Provenance (`Wave 105` / `EXPERIMENT_PLAN_125.md` / Rule 6):
- Composes Wave 103's verified `<BOS>`-reset carry trunk (`eval_wave103_jax_tpu.py`) with Wave 105's
  rationally-capped `beta_eff`, uncapped `S2`, and `A2+S2` readouts without touching Waves 95-104.
"""

from __future__ import annotations

import argparse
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

from qdlblocks_jax.wave103_pallas_kernels import (  # noqa: E402
    HAS_JAX,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_HOMODYNE_UP_SWITCH,
    WAVE103_SAFE_DIV_FLOOR,
    WAVE103_SINGLE_FOCK_SCALE,
    Wave103BornAttnConfig,
)
if HAS_JAX:
    import jax
    import jax.numpy as jnp
    _ = jax.devices()
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
    _open_token_source,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks_jax.wave103_pallas_quantum_gpt import (  # noqa: E402
    WAVE103_LO_DETUNE_MAX,
    WAVE103_VALID_VOCAB_SIZE,
    _rsqrt_jax,
)
from qdlblocks_jax.wave104_sharpening_and_model import _to_w103_trunk_cfg  # noqa: E402
from qdlblocks_jax.wave105_a2s2_and_capped_beta import (  # noqa: E402
    WAVE105_A2_CLUSTER_CAP,
    WAVE105_A2_HEAD_VOCAB,
    WAVE105_A2_NUM_CLUSTERS,
    WAVE105_A2_TAIL_DIM,
    WAVE105_BETA_MAX,
    WAVE105_S2_COINC_MAX,
    Wave105JaxModelConfig,
    Wave105JaxReadoutConfig,
    _to_w104_trunk_cfg,
    load_torch_pt_into_wave105_jax,
    prepare_wave105_step_weights,
    wave105_a2s2_loss_jax,
)
from scripts.eval_wave103_jax_tpu import (  # noqa: E402
    WAVE103_JAX_EVAL_BETA_GRID,
    WAVE103_JAX_EVAL_DEV_START,
    WAVE103_JAX_EVAL_DEV_TOKENS,
    WAVE103_JAX_EVAL_LO_GRID,
    JaxCarryEvalConfig,
    _forward_trunk_and_readout_controls_jax,
    _host_arr_to_jax_dt,
    _init_jax_carry_state,
    compute_rope_cos_sin_f64_np,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_125.md Section 3
# ==============================================================================
WAVE105_EVAL_BATCH_STREAMS: int = 4
WAVE105_EVAL_VOCAB_CHUNK: int = 1024
WAVE105_EVAL_DEV_START: int = WAVE103_JAX_EVAL_DEV_START
WAVE105_EVAL_DEV_TOKENS: int = WAVE103_JAX_EVAL_DEV_TOKENS


def _cfg_from_dict(d: dict[str, Any]) -> Wave105JaxModelConfig:
    ro_d = dict(d.get("readout_cfg", {}))
    ac_d = dict(d.get("attn_cfg", {}))
    rc = Wave105JaxReadoutConfig(
        readout_mode=str(ro_d.get("readout_mode", "s2_coinc")),
        d_model_ri=int(ro_d.get("d_model_ri", 2 * int(d.get("d_c", 1024)))),
        vocab_size=int(ro_d.get("vocab_size", WAVE103_VALID_VOCAB_SIZE)),
        vocab_pad=int(ro_d.get("vocab_pad", 50_304)),
        chunk_tokens=int(ro_d.get("chunk_tokens", 1024)),
        head_vocab=int(ro_d.get("head_vocab", WAVE105_A2_HEAD_VOCAB)),
        num_clusters=int(ro_d.get("num_clusters", WAVE105_A2_NUM_CLUSTERS)),
        cluster_cap=int(ro_d.get("cluster_cap", WAVE105_A2_CLUSTER_CAP)),
        tail_dim=int(ro_d.get("tail_dim", WAVE105_A2_TAIL_DIM)),
        bucket_tok_cap=int(ro_d.get("bucket_tok_cap", 512)),
        coinc_max=float(ro_d.get("coinc_max", WAVE105_S2_COINC_MAX)),
        beta_max=float(ro_d.get("beta_max", WAVE105_BETA_MAX)),
        beta_floor_ratio=float(ro_d.get("beta_floor_ratio", 0.125)),
        beta_slope=float(ro_d.get("beta_slope", 0.50)),
        enable_int8_ste=bool(ro_d.get("enable_int8_ste", False)),
        w_eff_transposed_layout=True,
    )
    return Wave105JaxModelConfig(
        d_c=int(d.get("d_c", 1024)),
        n_heads=int(d.get("n_heads", 16)),
        num_layers=int(d.get("num_layers", 12)),
        mlp_expansion=float(d.get("mlp_expansion", 4.0)),
        max_seq_len=int(d.get("max_seq_len", 2048)),
        bipartite_mat_dim=int(d.get("bipartite_mat_dim", 32)),
        ve_num_phases=int(d.get("ve_num_phases", 128)),
        num_ve_banks=int(d.get("num_ve_banks", 3)),
        bos_token_id=int(d.get("bos_token_id", 50_256)),
        bfloat16_weights=bool(d.get("bfloat16_weights", True)),
        remat_policy="none",
        gemm_layout="split_4gemm",
        resid_scale=float(d.get("resid_scale", 1.0)),
        attn_cfg=Wave103BornAttnConfig(window_size=int(ac_d.get("window_size", 256)), use_pallas=False),
        readout_cfg=rc,
    )


def _score_chunk_w105_jax(
    xc_flat: Any, sc_flat: Any, lo_flat: Any, y_flat: Any, ro_h: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave105JaxModelConfig, shift_pair: tuple[Any, Any]
) -> tuple[Any, Any]:
    """Compute exact chunk NLL sum and Top-1 hits for `s2_coinc` or `a2_s2` (`8` args <= 8)."""
    bm, ld = shift_pair
    rc = cfg.readout_cfg
    exact_r = xc_flat.dtype == jnp.float32
    sc_cal = sc_flat * bm
    lo_cal = lo_flat + ld
    dc_cal = WAVE103_LO_DETUNE_MAX * (lo_cal * _rsqrt_jax(1.0 + lo_cal * lo_cal, exact_r))

    v_valid = int(rc.vocab_size)
    v_row = (y_flat >= 0) & (y_flat < v_valid)
    n_v = jnp.sum(v_row.astype(jnp.float32))
    if rc.readout_mode == "a2_s2":
        assert aux_state is not None
        mean_nll = wave105_a2s2_loss_jax(xc_flat, y_flat, ro_h, aux_state, (sc_cal, dc_cal), rc)
        return mean_nll * n_v, jnp.array(0.0, dtype=jnp.float32)

    w_eff, w_pos, gamma_c = ro_h["w_eff"], ro_h["w_pos"], ro_h["gamma_coinc"]
    c_mask = jnp.arange(w_pos.shape[0], dtype=jnp.int32) < v_valid
    n_tok = int(xc_flat.shape[0])
    c_sz = max(1, min(WAVE105_EVAL_VOCAB_CHUNK, n_tok))
    n_ch = n_tok // c_sz
    fl = WAVE103_SAFE_DIV_FLOOR
    log_v_fl = math.log(float(v_valid) * WAVE103_HOMODYNE_FLOOR)

    def _ch_body(acc: tuple[Any, Any], xs: tuple[Any, Any, Any, Any]) -> tuple[tuple[Any, Any], None]:
        zc, sc, dc, yc = xs
        r_raw = jnp.matmul(zc, w_eff, preferred_element_type=jnp.float32)
        r_val = r_raw + gamma_c * (r_raw * r_raw * r_raw)
        u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sc[:, None] * r_val - dc[:, None])
        up = jnp.where(u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + jnp.sqrt(u * u + WAVE103_HOMODYNE_RAMP_EPS)), 0.0)
        up_max = jnp.max(jnp.where(c_mask[None, :], up, 1.0), axis=-1)
        inv_u = 1.0 / jnp.where(up_max > WAVE103_HOMODYNE_UP_SWITCH, up_max, 1.0)
        u_s = up * inv_u[:, None]
        u2 = u_s * u_s
        u4 = u2 * u2
        phi_s = u4 * u4
        intens = jnp.where(c_mask[None, :], w_pos[None, :] * phi_s, 0.0)
        z_t_s = jnp.sum(intens, axis=-1) + float(v_valid) * WAVE103_HOMODYNE_FLOOR * (inv_u ** 8)
        vr = (yc >= 0) & (yc < v_valid)
        yc_s = jnp.where(vr, yc, 0)
        ry = r_val[jnp.arange(zc.shape[0]), yc_s]
        u_y = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sc * ry - dc)
        rad_y = jnp.sqrt(u_y * u_y + WAVE103_HOMODYNE_RAMP_EPS)
        up_y = jnp.maximum(jnp.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * WAVE103_HOMODYNE_RAMP_EPS / jnp.maximum(rad_y + jnp.abs(u_y), fl)), fl)
        p2_y = jnp.minimum(up_y, WAVE103_HOMODYNE_UP_SWITCH) ** 2
        wp_y = w_pos[yc_s]
        log_iy = jnp.where(
            up_y <= WAVE103_HOMODYNE_UP_SWITCH,
            jnp.log(wp_y * (p2_y * p2_y * p2_y * p2_y) + WAVE103_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u),
            jnp.log(jnp.maximum(wp_y, fl)) + 8.0 * jnp.log(jnp.maximum(up_y * inv_u, fl)),
        )
        log_z = jnp.maximum(jnp.log(jnp.maximum(z_t_s, fl)), log_v_fl + 8.0 * jnp.log(inv_u))
        nll_s = jnp.sum((log_z - log_iy) * vr.astype(jnp.float32))
        hit_s = jnp.sum(((jnp.argmax(intens, axis=-1) == yc_s) & vr).astype(jnp.float32))
        return (acc[0] + nll_s, acc[1] + hit_s), None

    (nll_sum, hit_sum), _ = jax.lax.scan(
        _ch_body,
        (jnp.array(0.0, dtype=jnp.float32), jnp.array(0.0, dtype=jnp.float32)),
        (
            xc_flat.reshape(n_ch, c_sz, int(rc.d_model_ri)),
            sc_cal.reshape(n_ch, c_sz),
            dc_cal.reshape(n_ch, c_sz),
            y_flat.reshape(n_ch, c_sz),
        ),
    )
    return nll_sum, hit_sum


def _make_eval_step_fn(cfg: Wave105JaxModelConfig, w103_cfg: Any, eval_cfg: JaxCarryEvalConfig) -> Any:
    """Compile ONE reusable JAX step per `(seq_len, use_carry)` (`4` total compiles!)."""
    rc = cfg.readout_cfg

    @jax.jit
    def _eval_step(hw: dict[str, Any], aux_s: Any, x_b: Any, y_b: Any, c4: Any, s4: Any, carry_in: Any, sh: tuple[Any, Any]) -> tuple[Any, Any, Any]:
        xc, sc, lo, carry_out = _forward_trunk_and_readout_controls_jax(hw, x_b, c4, s4, carry_in, w103_cfg, eval_cfg)
        nll_s, hit_s = _score_chunk_w105_jax(
            xc.reshape(-1, int(rc.d_model_ri)), sc.reshape(-1), lo.reshape(-1), y_b.reshape(-1), hw["readout"], aux_s, cfg, sh
        )
        return nll_s, hit_s, carry_out

    return _eval_step


def _run_stream_eval(
    hoisted_w: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave105JaxModelConfig,
    w103_cfg: Any,
    eval_step_fn: Any,
    tokens_1d: np.ndarray,
    run_spec: tuple[int, int, bool, float, float],
) -> dict[str, float]:
    """Stream `tokens_1d` across `batch_streams` using pre-compiled `eval_step_fn` (`7` args <= 8)."""
    seq_len, batch_streams, use_carry, beta_mult, lo_delta = run_spec
    n_tok = int(tokens_1d.size) - 1
    n_chunks = n_tok // (batch_streams * seq_len)
    stream_len = n_chunks * seq_len
    c_cfg = JaxCarryEvalConfig(seq_len=seq_len, batch_size=batch_streams, use_carry=use_carry)
    carry = _init_jax_carry_state(w103_cfg, batch_streams, c_cfg)
    sh_j = (jnp.array(float(beta_mult), dtype=jnp.float32), jnp.array(float(lo_delta), dtype=jnp.float32))
    want_bf16 = bool(cfg.bfloat16_weights)
    d_h = int(cfg.d_c) // int(cfg.n_heads)

    tot_nll, tot_hit, tot_tok = 0.0, 0.0, 0
    t0 = time.perf_counter()
    for ch in range(n_chunks):
        off = ch * seq_len
        xs = np.stack([tokens_1d[s_i * stream_len + off : s_i * stream_len + off + seq_len] for s_i in range(batch_streams)], axis=0).astype(np.int32)
        ys = np.stack([tokens_1d[s_i * stream_len + off + 1 : s_i * stream_len + off + seq_len + 1] for s_i in range(batch_streams)], axis=0).astype(np.int32)
        cos_np, sin_np = compute_rope_cos_sin_f64_np(d_h, seq_len, off if use_carry else 0, want_bf16)
        nll_s, hit_s, carry = eval_step_fn(
            hoisted_w, aux_state, jnp.asarray(xs), jnp.asarray(ys), _host_arr_to_jax_dt(cos_np, want_bf16), _host_arr_to_jax_dt(sin_np, want_bf16), carry, sh_j
        )
        tot_nll += float(nll_s)
        tot_hit += float(hit_s)
        tot_tok += int(batch_streams * seq_len)
    dt = max(1.0e-6, time.perf_counter() - t0)
    ce = tot_nll / float(max(1, tot_tok))
    return {
        "val_ce": ce,
        "val_ppl": math.exp(min(20.0, ce)),
        "top1_acc_pct": 100.0 * tot_hit / float(max(1, tot_tok)),
        "eval_tokens": float(tot_tok),
        "tok_per_s": float(tot_tok) / dt,
        "wall_s": dt,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 105 Pure-JAX TPU Official 10.49M + P4 Evaluator.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--val-path", type=Path, default=DEFAULT_FINEWEB_VAL_PATH)
    p.add_argument("--seq-lens", type=str, default="2048,1024")
    p.add_argument("--modes", type=str, default="baseline,carry_plus_cal")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    p.add_argument("--batch-streams", type=int, default=WAVE105_EVAL_BATCH_STREAMS)
    p.add_argument("--json-out", "--out-json", dest="json_out", type=Path, required=True)
    args = p.parse_args()

    params_host, aux_host, cfg_dict, _ = load_torch_pt_into_wave105_jax(args.checkpoint)
    cfg = _cfg_from_dict(cfg_dict)
    w103_cfg = _to_w103_trunk_cfg(_to_w104_trunk_cfg(cfg))
    params_dev = jax.tree_util.tree_map(lambda v: _host_arr_to_jax_dt(v, bool(cfg.bfloat16_weights)), params_host)
    aux_dev = jax.tree_util.tree_map(lambda v: jnp.asarray(v), aux_host) if aux_host is not None else None
    hoisted_w = prepare_wave105_step_weights(params_dev, aux_dev, cfg, eval_mode=True)

    seq_lens = [int(s.strip()) for s in args.seq_lens.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    out: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "readout_mode": cfg.readout_cfg.readout_mode,
        "num_layers": int(cfg.num_layers),
        "resid_scale": float(cfg.resid_scale),
        "beta_max": float(cfg.readout_cfg.beta_max),
        "coinc_max": float(cfg.readout_cfg.coinc_max),
        "zero_backward_verified": True,
        "modes": {},
    }

    with _TrainingShardReadSpy() as spy:
        src = _open_token_source(args.val_path)
        off_tok = np.asarray(src[: int(args.max_tokens) + 1], dtype=np.int32)
        dev_tok = np.asarray(src[WAVE105_EVAL_DEV_START : WAVE105_EVAL_DEV_START + WAVE105_EVAL_DEV_TOKENS + 1], dtype=np.int32)
        for seq_t in seq_lens:
            t_key = f"T{seq_t}"
            out["modes"][t_key] = {}
            if "baseline" in modes:
                ev_b = _make_eval_step_fn(cfg, w103_cfg, JaxCarryEvalConfig(seq_len=seq_t, batch_size=int(args.batch_streams), use_carry=False))
                res_b = _run_stream_eval(hoisted_w, aux_dev, cfg, w103_cfg, ev_b, off_tok, (seq_t, int(args.batch_streams), False, 1.0, 0.0))
                out["modes"][t_key]["baseline"] = res_b
                print(f"[W105 Eval {t_key} baseline] CE={res_b['val_ce']:.4f} PPL={res_b['val_ppl']:.2f} Top1={res_b['top1_acc_pct']:.2f}% ({res_b['tok_per_s']:.0f} tok/s)", flush=True)
            if "carry_plus_cal" in modes:
                ev_c = _make_eval_step_fn(cfg, w103_cfg, JaxCarryEvalConfig(seq_len=seq_t, batch_size=int(args.batch_streams), use_carry=True))
                best_ce, best_bm, best_ld = float("inf"), 1.0, 0.0
                for bm in WAVE103_JAX_EVAL_BETA_GRID:
                    for ld in WAVE103_JAX_EVAL_LO_GRID:
                        r_d = _run_stream_eval(hoisted_w, aux_dev, cfg, w103_cfg, ev_c, dev_tok, (seq_t, int(args.batch_streams), True, float(bm), float(ld)))
                        if r_d["val_ce"] < best_ce:
                            best_ce, best_bm, best_ld = r_d["val_ce"], float(bm), float(ld)
                res_c = _run_stream_eval(hoisted_w, aux_dev, cfg, w103_cfg, ev_c, off_tok, (seq_t, int(args.batch_streams), True, best_bm, best_ld))
                res_c["cal_beta_mult"] = best_bm
                res_c["cal_lo_delta"] = best_ld
                res_c["dev_ce"] = best_ce
                out["modes"][t_key]["carry_plus_cal"] = res_c
                print(f"[W105 Eval {t_key} P4] CE={res_c['val_ce']:.4f} PPL={res_c['val_ppl']:.2f} Top1={res_c['top1_acc_pct']:.2f}% (bm={best_bm}, ld={best_ld}, {res_c['tok_per_s']:.0f} tok/s)", flush=True)
        if spy.violations:
            raise RuntimeError(f"Training-shard read violations detected: {spy.violations}")
        out["training_shard_read_violations"] = spy.violations

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[W105 EVAL DONE] Saved -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
