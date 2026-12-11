#!/usr/bin/env python3
"""Wave 106 Phase-0 TPU `v5e-1` Selective Remat (`12L + A2+S2`), HBM, MFU, Purity, & `INT8_DELTA` Gate.

When to Use This Script:
- Run on Colab TPU `v5e-1` before Stage-1/Stage-2 training to select the fastest safe `12L + A2+S2`
  remat policy (`dots_attn_all`, `dots_attn_8`, `dots_attn_6`, `dots_attn_4`, `none`) under
  `peak_hbm_gb <= 14.2`, plus verify `op_purity_passed == True` and `INT8_DELTA == 0.0`.

Why It Was Built & Provenance (`Wave 106` / `EXPERIMENT_PLAN_126.md` / Milestone `H1` / Rule 6):
- Exploits `A2+S2`'s `~1.7 GB` HBM reduction to test lighter `12L` remat policies on `v5e-1`
  without modifying Waves 95-105.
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

from qdlblocks_jax.wave103_pallas_quantum_gpt import count_wave103_parameter_breakdown  # noqa: E402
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

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_126.md Section 3
# ==============================================================================
WAVE106_TPU_V5E1_BF16_TFLOPS: float = 197.0
WAVE106_PHASE0_SAFE_HBM_GB: float = 14.2
WAVE106_REMAT_SWEEP_POLICIES: tuple[str, ...] = ("dots_attn_all", "dots_attn_8", "dots_attn_6", "dots_attn_4", "none")
WAVE106_FORBIDDEN_HLO_SUBSTRS: tuple[str, ...] = ("exponential(", "tanh(", "logistic(", "exp(")
WAVE106_BENCH_WARMUP_STEPS: int = 2
WAVE106_BENCH_TIMED_STEPS: int = 5


def _peak_hbm_gb() -> float:
    stats = jax.devices()[0].memory_stats() or {}
    return float(stats.get("peak_bytes_in_use", stats.get("bytes_in_use", 0))) / 1.0e9


def _check_purity_and_int8(cfg: Wave106JaxModelConfig, params: dict[str, Any], aux: dict[str, Any] | None) -> dict[str, Any]:
    rng = np.random.default_rng(106)
    x = jnp.asarray(rng.integers(0, 50_256, size=(2, 256), dtype=np.int32))
    y = jnp.asarray(rng.integers(0, 50_256, size=(2, 256), dtype=np.int32))

    @jax.jit
    def _loss_fn(p: dict[str, Any], a: dict[str, Any] | None) -> Any:
        return wave106_jax_forward_loss(p, x, y, cfg, aux_state=a, eval_mode=True)

    hlo = _loss_fn.lower(params, aux).compiler_ir(dialect="hlo").as_hlo_text().lower()
    hits = [s for s in WAVE106_FORBIDDEN_HLO_SUBSTRS if s in hlo]
    pq = quantize_wave104_readout_int8_(params)
    pr = load_wave104_int8_tables_(pq, export_wave104_int8_tables(pq))
    l1 = float(_loss_fn(pq, aux))
    l2 = float(_loss_fn(pr, aux))
    return {
        "op_purity_passed": len(hits) == 0,
        "forbidden_hlo_hits": hits,
        "int8_delta": abs(l1 - l2),
        "int8_delta_exact_zero": abs(l1 - l2) == 0.0,
    }


def benchmark_one_remat(remat_policy: str, shape_tuple: tuple[int, int, int], check_purity: bool) -> dict[str, Any]:
    """Benchmark one `12L + A2+S2` remat/batch configuration safely (`3` args <= 8)."""
    mb, seq_t, ga = shape_tuple
    cfg = Wave106JaxModelConfig(
        num_layers=12,
        remat_policy=str(remat_policy),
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
    try:
        params = init_wave106_jax_params(cfg, seed=106)
        aux = init_wave106_aux_state(cfg)
        p_info = count_wave103_parameter_breakdown(params, aux)
        purity = _check_purity_and_int8(cfg, params, aux) if check_purity else {}
        opt_state, opt_meta = build_wave106_jax_train_state(params, cfg, Wave106JaxOptimConfig())
        step_fn = make_wave106_jax_train_step(cfg, opt_meta, k_capture=0)

        rng = np.random.default_rng(1060)
        x_b = jnp.asarray(rng.integers(0, 50_256, size=(ga, mb, seq_t), dtype=np.int32))
        y_b = jnp.asarray(rng.integers(0, 50_256, size=(ga, mb, seq_t), dtype=np.int32))
        lr_m, bm = jnp.array(1.0, dtype=jnp.float32), jnp.array(1.0, dtype=jnp.float32)

        t0 = time.perf_counter()
        params, opt_state, loss_v, _ = step_fn(params, opt_state, aux, x_b, y_b, lr_m, bm)
        jax.block_until_ready(loss_v)
        compile_s = time.perf_counter() - t0
        nans = 0 if math.isfinite(float(loss_v)) else 1

        for _ in range(WAVE106_BENCH_WARMUP_STEPS):
            params, opt_state, loss_v, _ = step_fn(params, opt_state, aux, x_b, y_b, lr_m, bm)
            jax.block_until_ready(loss_v)
            if not math.isfinite(float(loss_v)):
                nans += 1

        step_ts: list[float] = []
        for _ in range(WAVE106_BENCH_TIMED_STEPS):
            ts = time.perf_counter()
            params, opt_state, loss_v, _ = step_fn(params, opt_state, aux, x_b, y_b, lr_m, bm)
            jax.block_until_ready(loss_v)
            step_ts.append(time.perf_counter() - ts)
            if not math.isfinite(float(loss_v)):
                nans += 1

        med_s = float(np.median(step_ts))
        toks_step = mb * seq_t * ga
        tps = float(toks_step) / max(med_s, 1.0e-6)
        fl = compute_wave106_analytical_flops_per_token(cfg, seq_t, toks_step)
        hbm = _peak_hbm_gb()
        return {
            "remat_policy": remat_policy,
            "micro_batch": mb,
            "seq_len": seq_t,
            "grad_accum": ga,
            "tokens_per_step": toks_step,
            "compile_wall_s": round(compile_s, 3),
            "median_step_s": round(med_s, 4),
            "steady_tok_per_s": round(tps, 2),
            "model_mfu_pct": round(100.0 * (tps * fl["model_flops_per_tok"] / 1.0e12) / WAVE106_TPU_V5E1_BF16_TFLOPS, 3),
            "exec_mfu_pct": round(100.0 * (tps * fl["executed_flops_per_tok"] / 1.0e12) / WAVE106_TPU_V5E1_BF16_TFLOPS, 3),
            "peak_hbm_gb": round(hbm, 4),
            "hbm_safe": bool(hbm <= WAVE106_PHASE0_SAFE_HBM_GB),
            "nan_steps": nans,
            "oom": False,
            "params": p_info,
            "purity": purity,
        }
    except Exception as exc:
        return {
            "remat_policy": remat_policy,
            "micro_batch": mb,
            "seq_len": seq_t,
            "grad_accum": ga,
            "tokens_per_step": mb * seq_t * ga,
            "oom": True,
            "hbm_safe": False,
            "error": str(exc)[:300],
        }
    finally:
        gc.collect()


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 106 Phase-0 12L+A2+S2 Remat Sweep Gate.")
    p.add_argument("--json-out", "--out-json", dest="json_out", type=Path, required=True)
    args = p.parse_args()

    rows: list[dict[str, Any]] = []
    best_safe: dict[str, Any] | None = None
    for idx, pol in enumerate(WAVE106_REMAT_SWEEP_POLICIES):
        res = benchmark_one_remat(pol, (2, 2048, 16), check_purity=(idx == 0))
        rows.append(res)
        print(
            f"[W106 P0] remat={pol:13s} 64K | oom={res.get('oom')} tps={res.get('steady_tok_per_s', 0):.0f} "
            f"mfu={res.get('model_mfu_pct', 0):.2f}% hbm={res.get('peak_hbm_gb', 0):.3f}GB safe={res.get('hbm_safe')} "
            f"nans={res.get('nan_steps', -1)}",
            flush=True,
        )
        if res.get("hbm_safe") and int(res.get("nan_steps", 1)) == 0:
            if best_safe is None or float(res["steady_tok_per_s"]) > float(best_safe["steady_tok_per_s"]):
                best_safe = res

    if best_safe is not None:
        r128 = benchmark_one_remat(str(best_safe["remat_policy"]), (2, 2048, 32), check_purity=False)
        rows.append(r128)
        print(
            f"[W106 P0] BEST={best_safe['remat_policy']} 128K | tps={r128.get('steady_tok_per_s', 0):.0f} "
            f"mfu={r128.get('model_mfu_pct', 0):.2f}% hbm={r128.get('peak_hbm_gb', 0):.3f}GB safe={r128.get('hbm_safe')}",
            flush=True,
        )

    out = {
        "best_safe_remat": best_safe["remat_policy"] if best_safe is not None else "dots_attn_all",
        "best_safe_tps_64k": best_safe["steady_tok_per_s"] if best_safe is not None else 0.0,
        "sweep": rows,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[W106 P0 DONE] best_safe_remat={out['best_safe_remat']} -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
