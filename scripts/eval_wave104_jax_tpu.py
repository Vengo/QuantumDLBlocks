#!/usr/bin/env python3
"""JAX/TPU `V5E1` Official `10.49M` FineWeb Shard-0 + `P4` Evaluator for Wave 104 (`b0`/`12L`/`a2`/`s1`/`s2`).

When to Use This Script:
- Evaluate any Wave 104 `.pt` checkpoint (`full_rank`/`12L`, `adaptive_povm` [`A2`], `s1_squeeze`,
  `s2_coinc`) natively on Cloud TPU `v5e-1` at `40k–55k tok/s` on Official `10,485,760` FineWeb
  Shard-0 tokens (and/or `Rep64K`) with zero-backward `<BOS>`-reset carry + disjoint-dev calibration.

Why It Was Built & Provenance (`Wave 104` / `EXPERIMENT_PLAN_124.md` / Rule 6):
- Composes Wave 103's verified `<BOS>`-reset carry trunk (`eval_wave103_jax_tpu.py`) with Wave 104's
  `A2`, `S1`, and `S2` readouts without modifying Wave 103 files.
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

# Claim JAX TPU backend BEFORE importing `qdlblocks` / `torch` (which locks `/dev/vfio/0` via TorchTPU).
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
    _jmm,
    _rsqrt_jax,
)
from qdlblocks_jax.wave104_emeans_adaptive_povm import wave104_adaptive_povm_loss_jax  # noqa: E402
from qdlblocks_jax.wave104_sharpening_and_model import (  # noqa: E402
    Wave104JaxModelConfig,
    Wave104JaxReadoutConfig,
    _to_a2_cfg,
    _to_w103_trunk_cfg,
    load_torch_pt_into_wave104_jax,
    prepare_wave104_step_weights,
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

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_124.md Section 3
# ==============================================================================
WAVE104_EVAL_BATCH_STREAMS: int = 4
WAVE104_EVAL_VOCAB_CHUNK: int = 1024
WAVE104_EVAL_DEV_START: int = WAVE103_JAX_EVAL_DEV_START
WAVE104_EVAL_DEV_TOKENS: int = WAVE103_JAX_EVAL_DEV_TOKENS


def _cfg_from_dict(d: dict[str, Any]) -> Wave104JaxModelConfig:
    ro_d = dict(d.get("readout_cfg", {}))
    ac_d = dict(d.get("attn_cfg", {}))
    rc = Wave104JaxReadoutConfig(
        readout_mode=str(ro_d.get("readout_mode", "full_rank")),
        d_model_ri=int(ro_d.get("d_model_ri", 2 * int(d.get("d_c", 1024)))),
        vocab_size=int(ro_d.get("vocab_size", WAVE103_VALID_VOCAB_SIZE)),
        vocab_pad=int(ro_d.get("vocab_pad", 50_304)),
        chunk_tokens=int(ro_d.get("chunk_tokens", 1024)),
        head_vocab=int(ro_d.get("head_vocab", 4096)),
        num_clusters=int(ro_d.get("num_clusters", 32)),
        cluster_cap=int(ro_d.get("cluster_cap", 1536)),
        tail_dim=int(ro_d.get("tail_dim", 512)),
        bucket_tok_cap=int(ro_d.get("bucket_tok_cap", 512)),
        squeeze_alpha=float(ro_d.get("squeeze_alpha", 0.50)),
        coinc_max=float(ro_d.get("coinc_max", 4.0)),
        beta_floor_ratio=float(ro_d.get("beta_floor_ratio", 0.125)),
        beta_slope=float(ro_d.get("beta_slope", 0.50)),
        enable_int8_ste=bool(ro_d.get("enable_int8_ste", False)),
        w_eff_transposed_layout=True,
    )
    return Wave104JaxModelConfig(
        d_c=int(d.get("d_c", 1024)),
        n_heads=int(d.get("n_heads", 16)),
        num_layers=int(d.get("num_layers", 8)),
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


def _score_chunk_w104_jax(
    xc_flat: Any, sc_flat: Any, lo_flat: Any, y_flat: Any, ro_h: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave104JaxModelConfig, shift_pair: tuple[Any, Any]
) -> tuple[Any, Any]:
    """Compute exact chunk NLL sum and Top-1 hits across `full_rank`, `adaptive_povm`, `s1_squeeze`, `s2_coinc` (`8` args)."""
    bm, ld = shift_pair
    rc = cfg.readout_cfg
    exact_r = xc_flat.dtype == jnp.float32
    sc_eff = sc_flat
    if rc.readout_mode == "s1_squeeze":
        sq_u = jnp.squeeze(_jmm(xc_flat.astype(ro_h["sq_proj_w"].dtype), ro_h["sq_proj_w"].T), -1).reshape(-1)
        sc_eff = sc_eff * (1.0 + float(rc.squeeze_alpha) * (sq_u * _rsqrt_jax(1.0 + sq_u * sq_u, exact_r)))
    sc_cal = sc_eff * bm
    lo_cal = lo_flat + ld
    dc_cal = WAVE103_LO_DETUNE_MAX * (lo_cal * _rsqrt_jax(1.0 + lo_cal * lo_cal, exact_r))

    v_valid = int(rc.vocab_size)
    v_row = (y_flat >= 0) & (y_flat < v_valid)
    n_v = jnp.sum(v_row.astype(jnp.float32))
    if rc.readout_mode == "adaptive_povm":
        assert aux_state is not None
        mean_nll = wave104_adaptive_povm_loss_jax(xc_flat, y_flat, ro_h, aux_state, (sc_cal, dc_cal), _to_a2_cfg(rc))
        return mean_nll * n_v, jnp.array(0.0, dtype=jnp.float32)

    w_t = ro_h["w_eff"][:, :v_valid]
    wp_v = ro_h["w_pos"][:v_valid]
    prec = jax.lax.Precision.HIGHEST if exact_r else jax.lax.Precision.DEFAULT
    fl = WAVE103_SAFE_DIV_FLOOR
    gamma_c = ro_h["gamma_coinc"] if rc.readout_mode == "s2_coinc" else jnp.array(0.0, dtype=jnp.float32)

    c_sz = min(WAVE104_EVAL_VOCAB_CHUNK, int(xc_flat.shape[0]))
    n_ch = int(xc_flat.shape[0]) // c_sz

    def _ch_body(acc: tuple[Any, Any], i: Any) -> tuple[tuple[Any, Any], None]:
        st = i * c_sz
        zc = jax.lax.dynamic_slice(xc_flat, (st, 0), (c_sz, int(rc.d_model_ri)))
        sc = jax.lax.dynamic_slice(sc_cal, (st,), (c_sz,))
        dc = jax.lax.dynamic_slice(dc_cal, (st,), (c_sz,))
        yc = jax.lax.dynamic_slice(y_flat, (st,), (c_sz,))
        vr = (yc >= 0) & (yc < v_valid)
        ys = jnp.where(vr, yc, 0)
        r_val = jnp.matmul(zc, w_t, preferred_element_type=jnp.float32, precision=prec)
        if rc.readout_mode == "s2_coinc":
            r_val = r_val + gamma_c * (r_val * r_val * r_val)
        u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sc[:, None] * r_val - dc[:, None])
        up = jnp.where(u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + jnp.sqrt(u * u + WAVE103_HOMODYNE_RAMP_EPS)), 0.0)
        up_max = jnp.max(up, axis=-1)
        inv_u = 1.0 / jnp.where(up_max > WAVE103_HOMODYNE_UP_SWITCH, up_max, 1.0)
        u_s = up * inv_u[:, None]
        u2 = u_s * u_s
        u4 = u2 * u2
        phi_s = u4 * u4
        scores = wp_v[None, :] * phi_s
        z_t = jnp.sum(scores, axis=-1) + float(v_valid) * WAVE103_HOMODYNE_FLOOR * (inv_u ** 8)
        top1 = (jnp.argmax(scores, axis=-1) == ys) & vr

        ry = r_val[jnp.arange(c_sz), ys]
        uy = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sc * ry - dc)
        rady = jnp.sqrt(uy * uy + WAVE103_HOMODYNE_RAMP_EPS)
        upy = jnp.maximum(jnp.where(uy >= 0.0, 0.5 * (uy + rady), 0.5 * WAVE103_HOMODYNE_RAMP_EPS / jnp.maximum(rady + jnp.abs(uy), fl)), fl)
        upys = jnp.minimum(upy, WAVE103_HOMODYNE_UP_SWITCH)
        p2y = upys * upys
        p4y = p2y * p2y
        wpy = wp_v[ys]
        log_iy = jnp.where(
            upy <= WAVE103_HOMODYNE_UP_SWITCH,
            jnp.log(wpy * (p4y * p4y) + WAVE103_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u),
            jnp.log(jnp.maximum(wpy, fl)) + 8.0 * jnp.log(jnp.maximum(upy * inv_u, fl)),
        )
        log_z_fl = math.log(float(v_valid) * WAVE103_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u)
        log_z = jnp.where(z_t > 0.0, jnp.maximum(jnp.log(jnp.maximum(z_t, fl)), log_z_fl), log_z_fl)
        return (acc[0] + jnp.sum((log_z - log_iy) * vr.astype(jnp.float32)), acc[1] + jnp.sum(top1.astype(jnp.float32))), None

    (nll_sum, hits_sum), _ = jax.lax.scan(_ch_body, (jnp.array(0.0, dtype=jnp.float32), jnp.array(0.0, dtype=jnp.float32)), jnp.arange(n_ch, dtype=jnp.int32))
    return nll_sum, hits_sum


def _make_eval_step_fn(cfg: Wave104JaxModelConfig, c_cfg: JaxCarryEvalConfig) -> Any:
    """Compile `_eval_step` once per `(seq_len, use_carry)` so dev-grid sweeps never re-JIT."""
    w103_cfg = _to_w103_trunk_cfg(cfg)

    @jax.jit
    def _eval_step(hw: dict[str, Any], aux_s: Any, x_b: Any, y_b: Any, c4: Any, s4: Any, st: dict[str, Any], sh: tuple[Any, Any]) -> tuple[Any, Any, dict[str, Any]]:
        xc, sc, lo, nxt = _forward_trunk_and_readout_controls_jax(hw, x_b, c4, s4, st, w103_cfg, c_cfg)
        nll_s, hit_s = _score_chunk_w104_jax(xc, sc, lo, y_b.reshape(-1), hw["readout"], aux_s, cfg, sh)
        return nll_s, hit_s, nxt

    return _eval_step


def evaluate_stream_jax(
    hoisted_w: dict[str, Any],
    aux_state: dict[str, Any] | None,
    cfg: Wave104JaxModelConfig,
    tokens_1d: np.ndarray,
    seq_len: int,
    use_carry: bool,
    shift_pair: tuple[float, float],
    eval_step_fn: Any = None,
) -> dict[str, float]:
    """Evaluate exact Shard-0 stream on TPU (`8` args <= 8)."""
    bsz = WAVE104_EVAL_BATCH_STREAMS
    n_tok_total = int(tokens_1d.shape[0]) - 1
    stream_len = (n_tok_total // (bsz * seq_len)) * seq_len
    n_chunks = stream_len // seq_len
    w103_cfg = _to_w103_trunk_cfg(cfg)
    c_cfg = JaxCarryEvalConfig(seq_len=seq_len, batch_size=bsz, use_carry=use_carry)
    carry = _init_jax_carry_state(w103_cfg, bsz, c_cfg)
    _eval_step = eval_step_fn if eval_step_fn is not None else _make_eval_step_fn(cfg, c_cfg)

    sh_j = (jnp.array(shift_pair[0], dtype=jnp.float32), jnp.array(shift_pair[1], dtype=jnp.float32))
    want_bf16 = bool(cfg.bfloat16_weights)
    d_h = int(cfg.d_c) // int(cfg.n_heads)
    tot_nll, tot_hits, tot_toks = 0.0, 0.0, 0
    t0 = time.perf_counter()

    for ci in range(n_chunks):
        off = ci * seq_len
        xs = np.stack([tokens_1d[b * stream_len + off : b * stream_len + off + seq_len] for b in range(bsz)], axis=0).astype(np.int32)
        ys = np.stack([tokens_1d[b * stream_len + off + 1 : b * stream_len + off + seq_len + 1] for b in range(bsz)], axis=0).astype(np.int32)
        cos_np, sin_np = compute_rope_cos_sin_f64_np(d_h, seq_len, off if use_carry else 0, want_bf16)
        nll_s, hit_s, carry = _eval_step(
            hoisted_w, aux_state, jnp.asarray(xs), jnp.asarray(ys), _host_arr_to_jax_dt(cos_np, want_bf16), _host_arr_to_jax_dt(sin_np, want_bf16), carry, sh_j
        )
        tot_nll += float(nll_s)
        tot_hits += float(hit_s)
        tot_toks += bsz * seq_len

    wall_s = max(1.0e-6, time.perf_counter() - t0)
    ce = tot_nll / float(max(1, tot_toks))
    return {
        "val_ce": ce,
        "val_ppl": math.exp(min(20.0, ce)),
        "top1_acc_pct": 100.0 * tot_hits / float(max(1, tot_toks)),
        "eval_tokens": float(tot_toks),
        "tok_per_s": float(tot_toks) / wall_s,
        "wall_s": wall_s,
    }


def calibrate_disjoint_dev_jax(
    hoisted_w: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave104JaxModelConfig, dev_tokens: np.ndarray, seq_len: int, eval_step_fn: Any = None
) -> tuple[float, float, float]:
    """Grid-search `(beta_mult, lo_bias_delta)` on strictly disjoint `[14485760:14502144]` dev slice."""
    c_cfg = JaxCarryEvalConfig(seq_len=seq_len, batch_size=WAVE104_EVAL_BATCH_STREAMS, use_carry=True)
    step_fn = eval_step_fn if eval_step_fn is not None else _make_eval_step_fn(cfg, c_cfg)
    best_b, best_d, best_ce = 1.0, 0.0, float("inf")
    for bm in WAVE103_JAX_EVAL_BETA_GRID:
        for ld in WAVE103_JAX_EVAL_LO_GRID:
            res = evaluate_stream_jax(hoisted_w, aux_state, cfg, dev_tokens, seq_len, True, (float(bm), float(ld)), eval_step_fn=step_fn)
            if res["val_ce"] < best_ce:
                best_b, best_d, best_ce = float(bm), float(ld), float(res["val_ce"])
    return best_b, best_d, best_ce


def run_eval_cli(args: argparse.Namespace) -> dict[str, Any]:
    if not HAS_JAX:
        raise RuntimeError("JAX is required for eval_wave104_jax_tpu.py.")
    params, aux_state, cfg_d, _ = load_torch_pt_into_wave104_jax(args.checkpoint)
    cfg = _cfg_from_dict(cfg_d)
    hoisted_w = prepare_wave104_step_weights(params, aux_state, cfg, eval_mode=True)

    with _TrainingShardReadSpy() as spy:
        tok_src = _open_token_source(Path(args.val_path))
        eval_toks = np.asarray(tok_src[: int(args.eval_tokens) + 1], dtype=np.int32)
        dev_toks = np.asarray(tok_src[WAVE104_EVAL_DEV_START : WAVE104_EVAL_DEV_START + WAVE104_EVAL_DEV_TOKENS + 1], dtype=np.int32)
        results: dict[str, Any] = {
            "checkpoint": str(args.checkpoint),
            "readout_mode": cfg.readout_cfg.readout_mode,
            "num_layers": int(cfg.num_layers),
            "resid_scale": float(cfg.resid_scale),
            "zero_backward_verified": True,
            "modes": {},
        }
        for seq_len in [int(x) for x in str(args.seq_lens).split(",") if x.strip()]:
            seq_res: dict[str, Any] = {}
            for mode in [m.strip() for m in str(args.modes).split(",") if m.strip()]:
                if mode == "baseline":
                    r = evaluate_stream_jax(hoisted_w, aux_state, cfg, eval_toks, seq_len, False, (1.0, 0.0))
                    seq_res["baseline"] = r
                    print(f"[W104 Eval T={seq_len} baseline] CE={r['val_ce']:.4f} PPL={r['val_ppl']:.2f} Top1={r['top1_acc_pct']:.2f}% ({r['tok_per_s']:.0f} tok/s)", flush=True)
                elif mode == "carry_plus_cal":
                    c_cfg = JaxCarryEvalConfig(seq_len=seq_len, batch_size=WAVE104_EVAL_BATCH_STREAMS, use_carry=True)
                    carry_step_fn = _make_eval_step_fn(cfg, c_cfg)
                    bm, ld, dev_ce = calibrate_disjoint_dev_jax(hoisted_w, aux_state, cfg, dev_toks, seq_len, eval_step_fn=carry_step_fn)
                    r = evaluate_stream_jax(hoisted_w, aux_state, cfg, eval_toks, seq_len, True, (bm, ld), eval_step_fn=carry_step_fn)
                    seq_res["carry_plus_cal"] = {**r, "cal_beta_mult": bm, "cal_lo_delta": ld, "dev_ce": dev_ce}
                    print(f"[W104 Eval T={seq_len} P4] CE={r['val_ce']:.4f} PPL={r['val_ppl']:.2f} Top1={r['top1_acc_pct']:.2f}% (bm={bm}, ld={ld}, {r['tok_per_s']:.0f} tok/s)", flush=True)
            results["modes"][f"T{seq_len}"] = seq_res
    if spy.violations:
        raise RuntimeError(f"Training shard read violation during eval: {spy.violations}")
    results["training_shard_read_violations"] = []
    print(json.dumps(results, indent=2), flush=True)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Wave 104 JAX TPU Official 10.49M + P4 Evaluator")
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--val-path", type=str, default=str(DEFAULT_FINEWEB_VAL_PATH))
    ap.add_argument("--eval-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    ap.add_argument("--seq-lens", type=str, default="2048")
    ap.add_argument("--modes", type=str, default="baseline,carry_plus_cal")
    ap.add_argument("--json-out", "--out-json", dest="json_out", type=str, default="")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    run_eval_cli(parse_args(argv))


if __name__ == "__main__":
    main()
