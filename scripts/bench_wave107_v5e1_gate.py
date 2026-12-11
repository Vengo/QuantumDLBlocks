#!/usr/bin/env python3
"""Wave 107 Phase-0 TPU `v5e-1` Geometric Manifold Integrity, Purity, `INT8_DELTA`, & MFU Gate.

When to Use This Script:
- Run on Colab TPU `v5e-1` before Wave 107 Stage-1/Stage-2 training to verify:
  1. Over `25` steps at large `muon_lr = 0.06` (`3x`) on `12L + A2+S2` (`remat="none"`),
     Wave 107's Riemannian tangent-space `StiefelMuon` + `NS-2` retraction keeps `max_iso_err <= 0.005`
     on ALL `complex_unitary` & `real_unitary` leaves (vs off-manifold drift under Wave 106).
  2. `Wave107ManifoldCPUEmaOffloader` keeps `ema_max_iso_err <= 0.005`.
  3. `op_purity_passed == True` (`0` forbidden HLO ops), exact `INT8_DELTA == 0.0`, `0` NaNs, and
     throughput overhead `<= 3.0%` vs Wave 106.

Why It Was Built & Provenance (`Wave 107` / `EXPERIMENT_PLAN_127.md` / Milestone `H1` / Rule 6):
- Directly verifies all four geometric fixes on live TPU MXU before launching the Stage-1 LR re-sweep.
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

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, Wave103BornAttnConfig  # noqa: E402
if HAS_JAX:
    import jax
    import jax.numpy as jnp
    _ = jax.devices()
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

from qdlblocks_jax.wave104_sharpening_and_model import (  # noqa: E402
    export_wave104_int8_tables,
    load_wave104_int8_tables_,
    quantize_wave104_readout_int8_,
)
from qdlblocks_jax.wave106_muon_lr_and_a2s2 import (  # noqa: E402
    WAVE106_12L_RESID_SCALE,
    WAVE106_A2_COINC_FINE_MAX,
    WAVE106_BETA_MAX,
    WAVE106_S2_COINC_ROOT_MAX,
    Wave106JaxModelConfig,
    Wave106JaxOptimConfig,
    Wave106JaxReadoutConfig,
    build_wave106_jax_train_state,
    compute_wave106_analytical_flops_per_token,
    init_wave106_aux_state,
    init_wave106_jax_params,
    make_wave106_jax_train_step,
    wave106_jax_forward_loss,
)
from qdlblocks_jax.wave107_riemannian_stiefel_muon import (  # noqa: E402
    WAVE107_ISO_ERR_GATE_MAX,
    WAVE107_MAX_OVERHEAD_PCT,
    Wave107ManifoldCPUEmaOffloader,
    build_wave107_jax_train_state,
    compute_manifold_orthogonality_errors,
    make_wave107_jax_train_step,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_127.md Section 3
# ==============================================================================
WAVE107_TPU_V5E1_BF16_TFLOPS: float = 197.0
WAVE107_GATE_STRESS_LR: float = 0.06
WAVE107_GATE_STEPS: int = 25
WAVE107_GATE_TIMED_STEPS: int = 5
WAVE107_FORBIDDEN_HLO_SUBSTRS: tuple[str, ...] = ("exponential(", "tanh(", "logistic(", "exp(")


def _make_12l_a2s2_cfg() -> Wave106JaxModelConfig:
    return Wave106JaxModelConfig(
        num_layers=12,
        remat_policy="none",
        resid_scale=WAVE106_12L_RESID_SCALE,
        attn_cfg=Wave103BornAttnConfig(window_size=256, use_pallas=True),
        readout_cfg=Wave106JaxReadoutConfig(
            readout_mode="a2_s2",
            coinc_max=WAVE106_S2_COINC_ROOT_MAX,
            coinc_fine_max=WAVE106_A2_COINC_FINE_MAX,
            beta_max=WAVE106_BETA_MAX,
            enable_int8_ste=False,
        ),
    )


def _check_purity_and_exact_int8(cfg: Wave106JaxModelConfig, params: dict[str, Any], aux: dict[str, Any] | None) -> dict[str, Any]:
    rng = np.random.default_rng(107)
    x = jnp.asarray(rng.integers(0, 50_256, size=(2, 256), dtype=np.int32))
    y = jnp.asarray(rng.integers(0, 50_256, size=(2, 256), dtype=np.int32))

    @jax.jit
    def _loss_fn(p: dict[str, Any], a: dict[str, Any] | None) -> Any:
        return wave106_jax_forward_loss(p, x, y, cfg, aux_state=a, eval_mode=True)

    hlo = _loss_fn.lower(params, aux).compiler_ir(dialect="hlo").as_hlo_text().lower()
    hits = [s for s in WAVE107_FORBIDDEN_HLO_SUBSTRS if s in hlo]
    pq = quantize_wave104_readout_int8_(params)
    pq = load_wave104_int8_tables_(pq, export_wave104_int8_tables(pq))
    pr = load_wave104_int8_tables_(pq, export_wave104_int8_tables(pq))
    l1, l2 = float(_loss_fn(pq, aux)), float(_loss_fn(pr, aux))
    return {
        "op_purity_passed": len(hits) == 0,
        "forbidden_hlo_hits": hits,
        "int8_delta": abs(l1 - l2),
        "int8_delta_exact_zero": abs(l1 - l2) == 0.0,
    }


def run_stress_benchmark(variant: str, cfg: Wave106JaxModelConfig, stress_lr: float, n_steps: int) -> dict[str, Any]:
    """Run `n_steps` of `64K` training at `stress_lr` for `w106` or `w107` and measure manifold drift & MFU."""
    params = init_wave106_jax_params(cfg, seed=107)
    aux = init_wave106_aux_state(cfg)
    opt_cfg = Wave106JaxOptimConfig(muon_lr=float(stress_lr))
    if variant == "w107":
        opt_state, opt_meta = build_wave107_jax_train_state(params, cfg, opt_cfg)
        step_fn = make_wave107_jax_train_step(cfg, opt_meta, k_capture=0)
    else:
        opt_state, opt_meta = build_wave106_jax_train_state(params, cfg, opt_cfg)
        step_fn = make_wave106_jax_train_step(cfg, opt_meta, k_capture=0)

    ema = Wave107ManifoldCPUEmaOffloader(horizon_tokens=262_144) if variant == "w107" else None
    rng = np.random.default_rng(1070)
    x_b = jnp.asarray(rng.integers(0, 50_256, size=(16, 2, 2048), dtype=np.int32))
    y_b = jnp.asarray(rng.integers(0, 50_256, size=(16, 2, 2048), dtype=np.int32))
    bm = jnp.array(0.0, dtype=jnp.float32)

    iso_step0 = compute_manifold_orthogonality_errors(params)
    t_c0 = time.perf_counter()
    params, opt_state, loss_v, _ = step_fn(params, opt_state, aux, x_b, y_b, jnp.array(0.2, dtype=jnp.float32), bm)
    jax.block_until_ready(loss_v)
    compile_s = time.perf_counter() - t_c0
    nans = 0 if math.isfinite(float(loss_v)) else 1
    if ema is not None:
        ema.update(params, tokens_seen=65_536)

    step_ts: list[float] = []
    for st in range(1, int(n_steps)):
        lr_s = min(1.0, float(st + 1) / 5.0)
        ts = time.perf_counter()
        params, opt_state, loss_v, _ = step_fn(params, opt_state, aux, x_b, y_b, jnp.array(lr_s, dtype=jnp.float32), bm)
        jax.block_until_ready(loss_v)
        dt = time.perf_counter() - ts
        if st >= int(n_steps) - WAVE107_GATE_TIMED_STEPS:
            step_ts.append(dt)
        if not math.isfinite(float(loss_v)):
            nans += 1
        if ema is not None and (st % 5 == 0 or st == int(n_steps) - 1):
            ema.update(params, tokens_seen=(st + 1) * 65_536)

    med_s = float(np.median(step_ts)) if step_ts else 1.0
    tps = 65_536.0 / max(med_s, 1.0e-6)
    fl = compute_wave106_analytical_flops_per_token(cfg, 2048, 65_536)
    iso_end = compute_manifold_orthogonality_errors(params)
    ema_iso = compute_manifold_orthogonality_errors(ema.export_params()) if (ema is not None and nans == 0) else {"max_iso_err": float("nan")}
    purity = _check_purity_and_exact_int8(cfg, params, aux) if (variant == "w107" and nans == 0) else {}
    del params, opt_state, aux, step_fn
    gc.collect()
    return {
        "variant": variant,
        "stress_muon_lr": float(stress_lr),
        "steps": int(n_steps),
        "compile_wall_s": round(compile_s, 2),
        "median_step_s": round(med_s, 4),
        "steady_tok_per_s": round(tps, 2),
        "model_mfu_pct": round(100.0 * (tps * fl["model_flops_per_tok"] / 1.0e12) / WAVE107_TPU_V5E1_BF16_TFLOPS, 3),
        "nan_steps": int(nans),
        "last_loss": float(loss_v),
        "iso_step0": iso_step0,
        "iso_after_steps": iso_end,
        "ema_iso": ema_iso,
        "purity": purity,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 107 Phase-0 Geometric Manifold & Purity Gate.")
    p.add_argument("--stress-lr", type=float, default=WAVE107_GATE_STRESS_LR)
    p.add_argument("--steps", type=int, default=WAVE107_GATE_STEPS)
    p.add_argument("--json-out", "--out-json", dest="json_out", type=Path, required=True)
    args = p.parse_args()

    cfg = _make_12l_a2s2_cfg()
    r106 = run_stress_benchmark("w106", cfg, float(args.stress_lr), int(args.steps))
    print(f"[W107 P0] W106 baseline @ lr={args.stress_lr} | tps={r106['steady_tok_per_s']:.0f} max_iso={r106['iso_after_steps']['max_iso_err']:.6f} ({r106['iso_after_steps']['worst_leaf']})", flush=True)
    r107 = run_stress_benchmark("w107", cfg, float(args.stress_lr), int(args.steps))
    print(f"[W107 P0] W107 RiemMuon @ lr={args.stress_lr} | tps={r107['steady_tok_per_s']:.0f} max_iso={r107['iso_after_steps']['max_iso_err']:.6f} ema_iso={r107['ema_iso']['max_iso_err']:.6f}", flush=True)

    overhead_pct = 100.0 * (r106["steady_tok_per_s"] - r107["steady_tok_per_s"]) / max(r106["steady_tok_per_s"], 1.0)
    gate_ok = bool(
        r107["iso_after_steps"]["max_iso_err"] <= WAVE107_ISO_ERR_GATE_MAX
        and r107["ema_iso"]["max_iso_err"] <= WAVE107_ISO_ERR_GATE_MAX
        and r107["purity"]["op_purity_passed"]
        and r107["purity"]["int8_delta_exact_zero"]
        and r107["nan_steps"] == 0
        and overhead_pct <= WAVE107_MAX_OVERHEAD_PCT
    )
    out = {
        "gate_passed": gate_ok,
        "overhead_pct": round(overhead_pct, 3),
        "w106_ambient": r106,
        "w107_riemannian": r107,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[W107 P0 DONE] gate_passed={gate_ok} overhead={overhead_pct:+.2f}% -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
