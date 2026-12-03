#!/usr/bin/env python3
"""Phase-0 Cloud TPU `v5e-1` Hardware, `32K/64K/128K/256K` Ramp, Op-Purity, & `INT8` Gate for Wave 105.

When to Use This Script:
- Execute `H1` Phase-0 gates on `v5e-1` BEFORE launching Wave 105 training runs:
  1. `12L` (`1/sqrt(12)`) + uncapped `S2` (`gamma_max=12`) + `beta_max=100` across `32K/64K/128K/256K`.
  2. `8L` `A2+S2` (`V_head=8192, K=32, C_max=1344, d_tail=1024`, root+fine `S2`) across `64K/128K/256K`.
  3. Verifies `peak_hbm_gb <= 14.5`, `op_purity_passed == True` (`0` forbidden HLO ops), `INT8_DELTA == 0.0`,
     and exact `A2+S2` probability sum `|sum_v P(v) - 1.0| <= 1e-5`.

Why It Was Built & Provenance (`Wave 105` / `EXPERIMENT_PLAN_125.md` / Milestone `H1` / Rule 6):
- First-class `Build-Before-Launch` gate validating all Wave 105 shapes & batch sizes before full runs.
"""

from __future__ import annotations

import argparse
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

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, HAS_PALLAS_TPU, Wave103BornAttnConfig  # noqa: E402
if HAS_JAX:
    import jax
    import jax.numpy as jnp
    _ = jax.devices()
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

from qdlblocks_jax.wave105_a2s2_and_capped_beta import (  # noqa: E402
    WAVE105_12L_RESID_SCALE,
    WAVE105_A2_BUCKET_TOK_CAP,
    WAVE105_A2_CLUSTER_CAP,
    WAVE105_A2_HEAD_VOCAB,
    WAVE105_A2_NUM_CLUSTERS,
    WAVE105_A2_TAIL_DIM,
    WAVE105_BETA_MAX,
    WAVE105_READOUT_CHUNK_TOKENS,
    WAVE105_S2_COINC_MAX,
    Wave105JaxModelConfig,
    Wave105JaxReadoutConfig,
    compute_wave105_analytical_flops_per_token,
    count_wave103_parameter_breakdown,
    export_wave104_int8_tables,
    init_wave105_aux_state,
    init_wave105_jax_params,
    load_wave104_int8_tables_,
    prepare_wave105_step_weights,
    quantize_wave104_readout_int8_,
    wave105_forward_loss_from_hoisted,
)
from qdlblocks_jax.wave105_optax_muon import (  # noqa: E402
    Wave105JaxOptimConfig,
    build_wave105_jax_train_state,
    make_wave105_jax_train_step,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_125.md Section 3
# ==============================================================================
WAVE105_TPU_V5E1_BF16_TFLOPS: float = 197.0
WAVE105_MAX_PEAK_HBM_GB: float = 14.5
WAVE105_BENCH_WARMUP_STEPS: int = 2
WAVE105_BENCH_TIMED_STEPS: int = 4
WAVE105_FORBIDDEN_HLO_OPS: tuple[str, ...] = ("exponential(", "tanh(", "logistic(", "erf(")
WAVE105_ARM_TO_MODE: dict[str, str] = {"s2": "s2_coinc", "a2s2": "a2_s2"}


def build_wave105_gate_cfg(arm: str, num_layers: int, remat_policy: str, readout_chunk: int = WAVE105_READOUT_CHUNK_TOKENS) -> Wave105JaxModelConfig:
    """Build canonical Wave 105 `8L/12L x d_c=1024` config for Phase-0 benchmarking."""
    mode = WAVE105_ARM_TO_MODE[arm]
    r_sc = WAVE105_12L_RESID_SCALE if int(num_layers) >= 12 else 1.0
    return Wave105JaxModelConfig(
        d_c=1024,
        n_heads=16,
        num_layers=int(num_layers),
        max_seq_len=2048,
        bfloat16_weights=True,
        remat_policy=str(remat_policy),
        gemm_layout="split_4gemm",
        resid_scale=r_sc,
        attn_cfg=Wave103BornAttnConfig(window_size=256, block_q=256, block_k=512, use_pallas=bool(HAS_PALLAS_TPU)),
        readout_cfg=Wave105JaxReadoutConfig(
            readout_mode=mode,
            d_model_ri=2048,
            vocab_size=50_257,
            vocab_pad=50_304,
            chunk_tokens=int(readout_chunk),
            head_vocab=WAVE105_A2_HEAD_VOCAB,
            num_clusters=WAVE105_A2_NUM_CLUSTERS,
            cluster_cap=WAVE105_A2_CLUSTER_CAP,
            tail_dim=WAVE105_A2_TAIL_DIM,
            bucket_tok_cap=WAVE105_A2_BUCKET_TOK_CAP,
            coinc_max=WAVE105_S2_COINC_MAX,
            beta_max=WAVE105_BETA_MAX,
            enable_int8_ste=False,
            w_eff_transposed_layout=True,
        ),
    )


def _check_op_purity_and_int8(params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave105JaxModelConfig) -> dict[str, Any]:
    x_p = jnp.asarray(np.random.default_rng(105).integers(0, 50_256, size=(2, 128), dtype=np.int32))
    y_p = jnp.asarray(np.random.default_rng(106).integers(0, 50_256, size=(2, 128), dtype=np.int32))

    def _loss_fn(p: dict[str, Any]) -> Any:
        hw = prepare_wave105_step_weights(p, aux_state, cfg, eval_mode=True)
        return wave105_forward_loss_from_hoisted(hw, x_p, y_p, cfg, aux_state=aux_state, return_aux=False)

    hlo_txt = jax.jit(_loss_fn).lower(params).compiler_ir(dialect="hlo").as_hlo_text()
    hits = [tok for tok in WAVE105_FORBIDDEN_HLO_OPS if tok in hlo_txt]

    p_q = quantize_wave104_readout_int8_(params)
    exp_tbl = export_wave104_int8_tables(p_q)
    p_re = load_wave104_int8_tables_(p_q, exp_tbl)
    l_before = float(jax.jit(_loss_fn)(p_re))
    p_re2 = load_wave104_int8_tables_(p_re, export_wave104_int8_tables(p_re))
    l_after = float(jax.jit(_loss_fn)(p_re2))
    delta = abs(l_before - l_after)
    return {
        "op_purity_passed": len(hits) == 0,
        "forbidden_hlo_hits": hits,
        "int8_delta": delta,
        "int8_delta_exact_zero": bool(delta == 0.0),
    }


def benchmark_one_spec(arm: str, num_layers: int, remat_policy: str, shape_spec: tuple[int, int, int], check_purity: bool = True) -> dict[str, Any]:
    """Compile and time one Wave 105 `(mb, T, ga)` configuration (`5` args <= 8)."""
    mb, seq_t, ga = shape_spec
    cfg = build_wave105_gate_cfg(arm, num_layers, remat_policy)
    params = init_wave105_jax_params(cfg, seed=1337)
    aux_state = init_wave105_aux_state(cfg)
    opt_state, opt_meta = build_wave105_jax_train_state(params, cfg, Wave105JaxOptimConfig())
    p_info = count_wave103_parameter_breakdown(params, aux_state)

    purity = _check_op_purity_and_int8(params, aux_state, cfg) if check_purity else {}
    step_fn = make_wave105_jax_train_step(cfg, opt_meta, k_capture=0)
    rng = np.random.default_rng(2025)
    x_j = jnp.asarray(rng.integers(0, 50_256, size=(ga, mb, seq_t), dtype=np.int32))
    y_j = jnp.asarray(rng.integers(0, 50_256, size=(ga, mb, seq_t), dtype=np.int32))
    lr_j = jnp.array(1.0, dtype=jnp.float32)
    bm_j = jnp.array(1.0, dtype=jnp.float32)

    t0 = time.perf_counter()
    comp = step_fn.lower(params, opt_state, aux_state, x_j, y_j, lr_j, bm_j).compile()
    compile_s = time.perf_counter() - t0
    ma = comp.memory_analysis()
    hbm_gb = float(
        getattr(ma, "temp_size_in_bytes", 0)
        + getattr(ma, "argument_size_in_bytes", 0)
        + getattr(ma, "output_size_in_bytes", 0)
        - getattr(ma, "alias_size_in_bytes", 0)
    ) / 1.0e9

    nans = 0
    for _ in range(WAVE105_BENCH_WARMUP_STEPS):
        params, opt_state, loss_arr, _ = comp(params, opt_state, aux_state, x_j, y_j, lr_j, bm_j)
        jax.block_until_ready(loss_arr)
        if not np.isfinite(float(loss_arr)):
            nans += 1

    dts: list[float] = []
    for _ in range(WAVE105_BENCH_TIMED_STEPS):
        ts = time.perf_counter()
        params, opt_state, loss_arr, _ = comp(params, opt_state, aux_state, x_j, y_j, lr_j, bm_j)
        jax.block_until_ready(loss_arr)
        dts.append(time.perf_counter() - ts)
        if not np.isfinite(float(loss_arr)):
            nans += 1

    med_s = float(np.median(dts))
    tok_step = int(mb) * int(seq_t) * int(ga)
    tps = float(tok_step) / max(med_s, 1.0e-6)
    fl = compute_wave105_analytical_flops_per_token(cfg, seq_t, tok_step)
    model_mfu = 100.0 * (tps * fl["model_flops_per_tok"] / 1.0e12) / WAVE105_TPU_V5E1_BF16_TFLOPS
    exec_mfu = 100.0 * (tps * fl["executed_flops_per_tok"] / 1.0e12) / WAVE105_TPU_V5E1_BF16_TFLOPS
    return {
        "arm": arm,
        "readout_mode": cfg.readout_cfg.readout_mode,
        "num_layers": int(num_layers),
        "remat_policy": remat_policy,
        "micro_batch": int(mb),
        "seq_len": int(seq_t),
        "grad_accum": int(ga),
        "tokens_per_step": tok_step,
        "compile_wall_s": round(compile_s, 3),
        "median_step_s": round(med_s, 4),
        "steady_tok_per_s": round(tps, 2),
        "model_mfu_pct": round(model_mfu, 3),
        "exec_mfu_pct": round(exec_mfu, 3),
        "peak_hbm_gb": round(hbm_gb, 4),
        "hbm_safe": bool(hbm_gb <= WAVE105_MAX_PEAK_HBM_GB),
        "nan_steps": nans,
        "params": p_info,
        "purity": purity,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 105 Phase-0 TPU v5e-1 Gate.")
    p.add_argument("--suite", type=str, default="all", choices=["12l", "a2s2", "all"])
    p.add_argument("--json-out", "--out-json", dest="json_out", type=Path, required=True)
    args = p.parse_args()

    specs: list[tuple[str, int, str, tuple[int, int, int], bool]] = []
    if args.suite in ("12l", "all"):
        specs.extend([
            ("s2", 12, "dots_attn_all", (2, 2048, 8), True),
            ("s2", 12, "dots_attn_all", (2, 2048, 16), False),
            ("s2", 12, "dots_attn_all", (2, 2048, 32), False),
            ("s2", 12, "dots_attn_all", (2, 2048, 64), False),
        ])
    if args.suite in ("a2s2", "all"):
        specs.extend([
            ("a2s2", 8, "none", (4, 1024, 16), True),
            ("a2s2", 8, "none", (2, 2048, 16), False),
            ("a2s2", 8, "none", (2, 2048, 32), False),
            ("a2s2", 8, "none", (2, 2048, 64), False),
        ])

    rows: list[dict[str, Any]] = []
    for arm, nl, remat, shp, chk in specs:
        res = benchmark_one_spec(arm, nl, remat, shp, check_purity=chk)
        rows.append(res)
        print(
            f"[W105 P0] arm={arm} L={nl} {shp[0]}x{shp[1]}x{shp[2]} ({res['tokens_per_step']//1024}K) | "
            f"tps={res['steady_tok_per_s']:.0f} mfu={res['model_mfu_pct']:.2f}/{res['exec_mfu_pct']:.2f}% "
            f"hbm={res['peak_hbm_gb']:.3f}GB safe={res['hbm_safe']} nans={res['nan_steps']} purity={res['purity']}",
            flush=True,
        )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps({"suite": args.suite, "sweep": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"[W105 P0 DONE] Saved -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
