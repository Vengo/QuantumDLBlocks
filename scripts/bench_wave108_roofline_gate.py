#!/usr/bin/env python3
"""Wave 108 Phase-0 Roofline Gate: Fused Batched `A2+S2` Parity, Op Purity, `INT8_DELTA`, & 5-Scale TPU Throughput.

When to Use This Script:
- Run on Colab TPU `v5e-1` or `v6e-1` before launching Stage-1/Stage-2 to verify:
  1. Exact mathematical parity (`|loss_w108_fused - loss_w105_scan| <= 1e-4` in `fp32`).
  2. Exact StableHLO op purity (`0` forbidden ops) and `INT8_DELTA == 0.0`.
  3. Measured `steady_tok_per_s`, MFU%, and peak HBM across all 5 Chinchilla ladder sizes
     (`6L×512`, `12L×512`, `8L×768`, `8L×1024`, `12L×1024`) comparing Wave 107 vs Wave 108 fused + `mb` sizing.

Why It Was Built & Provenance (`Wave 108` / `EXPERIMENT_PLAN_128.md` / Rule 6):
- Proves small-model kernel fusion & HBM-aware microbatch wins before spending training CUs.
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
from qdlblocks_jax.wave105_a2s2_and_capped_beta import (  # noqa: E402
    WAVE105_A2_CLUSTER_CAP,
    WAVE105_A2_HEAD_VOCAB,
    WAVE105_A2_NUM_CLUSTERS,
)
from qdlblocks_jax.wave106_muon_lr_and_a2s2 import (  # noqa: E402
    WAVE106_A2_COINC_FINE_MAX,
    WAVE106_BETA_MAX,
    WAVE106_S2_COINC_ROOT_MAX,
    Wave106JaxModelConfig,
    Wave106JaxOptimConfig,
    Wave106JaxReadoutConfig,
    compute_wave106_analytical_flops_per_token,
    init_wave106_aux_state,
    init_wave106_jax_params,
    prepare_wave106_step_weights,
    wave106_forward_loss_from_hoisted,
)
from qdlblocks_jax.wave107_riemannian_stiefel_muon import (  # noqa: E402
    build_wave107_jax_train_state,
    make_wave107_jax_train_step,
)
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import (  # noqa: E402
    WAVE108_FUSED_PARITY_TOL_FP32,
    make_wave108_jax_train_step,
    prepare_wave108_step_weights,
    resolve_wave108_bucket_tok_cap,
    wave108_forward_loss_from_hoisted,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_128.md Section 3
# ==============================================================================
WAVE108_TPU_V5E1_BF16_TFLOPS: float = 197.0
WAVE108_TPU_V6E1_BF16_TFLOPS: float = 918.0
WAVE108_FORBIDDEN_HLO_PATTERNS: tuple[str, ...] = (
    "stablehlo.exponential",
    "stablehlo.tanh",
    "stablehlo.logistic",
)
WAVE108_LADDER_SPECS: tuple[tuple[str, int, int, int, int, int], ...] = (
    # (label, num_layers, d_c, n_heads, tail_dim, mb_at_2048)
    ("M1_6L_512", 6, 512, 8, 512, 4),
    ("M2_12L_512", 12, 512, 8, 512, 4),
    ("M3_8L_768", 8, 768, 12, 768, 4),
    ("M4_8L_1024", 8, 1024, 16, 1024, 2),
    ("M5_12L_1024", 12, 1024, 16, 1024, 2),
)


def _detect_peak_tflops() -> tuple[str, float]:
    if not HAS_JAX:
        return "cpu", 1.0
    dk = str(jax.devices()[0].device_kind).lower()
    if "v6" in dk or "trillium" in dk:
        return dk, WAVE108_TPU_V6E1_BF16_TFLOPS
    return dk, WAVE108_TPU_V5E1_BF16_TFLOPS


def _build_ladder_cfg(num_layers: int, d_c: int, n_heads: int, tail_dim: int, mb_2048: int, bf16: bool = True) -> Wave106JaxModelConfig:
    b_cap = resolve_wave108_bucket_tok_cap(mb_2048 * 2048, WAVE105_A2_NUM_CLUSTERS, min_cap=128)
    return Wave106JaxModelConfig(
        d_c=int(d_c),
        n_heads=int(n_heads),
        num_layers=int(num_layers),
        mlp_expansion=4.0,
        max_seq_len=2048,
        bipartite_mat_dim=0,
        ve_num_phases=128,
        num_ve_banks=3,
        bfloat16_weights=bool(bf16),
        remat_policy="none",
        resid_scale=1.0 / math.sqrt(float(max(1, num_layers))),
        attn_cfg=Wave103BornAttnConfig(window_size=256, block_q=256, block_k=512, use_pallas=True),
        readout_cfg=Wave106JaxReadoutConfig(
            readout_mode="a2_s2",
            d_model_ri=2 * int(d_c),
            vocab_size=50_257,
            vocab_pad=51_200,
            chunk_tokens=4096,
            head_vocab=WAVE105_A2_HEAD_VOCAB,
            num_clusters=WAVE105_A2_NUM_CLUSTERS,
            cluster_cap=WAVE105_A2_CLUSTER_CAP,
            tail_dim=int(tail_dim),
            bucket_tok_cap=int(b_cap),
            beta_max=WAVE106_BETA_MAX,
            coinc_max=WAVE106_S2_COINC_ROOT_MAX,
            coinc_fine_max=WAVE106_A2_COINC_FINE_MAX,
            enable_int8_ste=False,
        ),
    )


def _check_fused_parity_and_purity() -> dict[str, Any]:
    cfg_sm = Wave106JaxModelConfig(
        d_c=128,
        n_heads=4,
        num_layers=2,
        mlp_expansion=2.0,
        max_seq_len=64,
        bipartite_mat_dim=0,
        ve_num_phases=16,
        num_ve_banks=1,
        bos_token_id=255,
        bfloat16_weights=False,
        remat_policy="none",
        resid_scale=1.0 / math.sqrt(2.0),
        attn_cfg=Wave103BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
        readout_cfg=Wave106JaxReadoutConfig(
            readout_mode="a2_s2",
            d_model_ri=256,
            vocab_size=256,
            vocab_pad=256,
            chunk_tokens=64,
            head_vocab=64,
            num_clusters=4,
            cluster_cap=64,
            tail_dim=128,
            bucket_tok_cap=64,
        ),
    )
    params = init_wave106_jax_params(cfg_sm, seed=1080)
    aux = init_wave106_aux_state(cfg_sm)
    rng = np.random.default_rng(1080)
    x = jnp.asarray(rng.integers(0, 255, size=(2, 64), dtype=np.int32))
    y = jnp.asarray(rng.integers(0, 255, size=(2, 64), dtype=np.int32))

    def _ref_fn(p: dict[str, Any]) -> Any:
        hw = prepare_wave106_step_weights(p, aux, cfg_sm, eval_mode=False)
        return wave106_forward_loss_from_hoisted(hw, x, y, cfg_sm, aux_state=aux, return_aux=False)

    def _fused_fn(p: dict[str, Any]) -> Any:
        hw = prepare_wave108_step_weights(p, aux, cfg_sm, eval_mode=False)
        return wave108_forward_loss_from_hoisted(hw, x, y, cfg_sm, aux_state=aux, return_aux=False)

    l_ref, g_ref = jax.value_and_grad(_ref_fn)(params)
    l_fus, g_fus = jax.value_and_grad(_fused_fn)(params)
    loss_diff = abs(float(l_ref) - float(l_fus))
    g_diffs = [float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) for a, b in zip(jax.tree_util.tree_leaves(g_ref), jax.tree_util.tree_leaves(g_fus))]
    max_g_diff = max(g_diffs) if g_diffs else 0.0

    # StableHLO op-purity + exact INT8_DELTA == 0.0 roundtrip check
    hlo_txt = jax.jit(_fused_fn).lower(params).as_text("stablehlo")
    hits = [pat for pat in WAVE108_FORBIDDEN_HLO_PATTERNS if pat in hlo_txt]
    p_q1 = quantize_wave104_readout_int8_(params)
    p_q1 = load_wave104_int8_tables_(p_q1, export_wave104_int8_tables(p_q1))
    p_q2 = load_wave104_int8_tables_(p_q1, export_wave104_int8_tables(p_q1))
    int8_delta = abs(float(_fused_fn(p_q1)) - float(_fused_fn(p_q2)))
    return {
        "loss_ref": round(float(l_ref), 6),
        "loss_fused": round(float(l_fus), 6),
        "loss_diff": loss_diff,
        "max_grad_diff": max_g_diff,
        "parity_passed": bool(loss_diff <= WAVE108_FUSED_PARITY_TOL_FP32),
        "forbidden_hlo_hits": hits,
        "op_purity_passed": len(hits) == 0,
        "int8_delta": int8_delta,
        "int8_delta_exact_zero": bool(int8_delta == 0.0),
    }


def _bench_single_arm(
    cfg: Wave106JaxModelConfig, variant: str, mb: int, batch_toks: int, steps: int, peak_tf: float
) -> dict[str, Any]:
    ga = max(1, int(batch_toks) // (int(mb) * 2048))
    params = init_wave106_jax_params(cfg, seed=1081)
    aux = init_wave106_aux_state(cfg)
    p_info = count_wave103_parameter_breakdown(params, aux)
    opt_state, opt_meta = build_wave107_jax_train_state(params, cfg, Wave106JaxOptimConfig(muon_lr=0.01))
    step_fn = make_wave108_jax_train_step(cfg, opt_meta, k_capture=0) if variant == "w108_fused" else make_wave107_jax_train_step(cfg, opt_meta, k_capture=0)
    rng = np.random.default_rng(1081)
    x_dev = jax.device_put(rng.integers(0, 50_256, size=(ga, mb, 2048), dtype=np.int32))
    y_dev = jax.device_put(rng.integers(0, 50_256, size=(ga, mb, 2048), dtype=np.int32))
    lr_m, bm = jnp.array(1.0, dtype=jnp.float32), jnp.array(0.0, dtype=jnp.float32)

    t_c0 = time.perf_counter()
    params, opt_state, loss_a, _ = step_fn(params, opt_state, aux, x_dev, y_dev, lr_m, bm)
    jax.block_until_ready(loss_a)
    compile_s = time.perf_counter() - t_c0

    dts: list[float] = []
    for _ in range(max(2, int(steps))):
        t0 = time.perf_counter()
        params, opt_state, loss_a, _ = step_fn(params, opt_state, aux, x_dev, y_dev, lr_m, bm)
        jax.block_until_ready(loss_a)
        dts.append(time.perf_counter() - t0)
    med_s = float(np.median(dts))
    step_toks = ga * mb * 2048
    tps = float(step_toks) / max(1.0e-6, med_s)
    fl = compute_wave106_analytical_flops_per_token(cfg, 2048, step_toks)
    stats = jax.devices()[0].memory_stats() or {}
    peak_hbm_gb = float(stats.get("peak_bytes_in_use", 0)) / 1.0e9
    out = {
        "variant": variant,
        "mb": int(mb),
        "ga": int(ga),
        "batch_toks": int(step_toks),
        "total_params_M": round(float(p_info["total_params"]) / 1.0e6, 2),
        "active_dense_params_M": round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        "model_flops_per_tok": round(float(fl["model_flops_per_tok"]), 1),
        "compile_wall_s": round(compile_s, 2),
        "median_step_s": round(med_s, 4),
        "steady_tok_per_s": round(tps, 1),
        "model_mfu_pct": round(100.0 * (tps * fl["model_flops_per_tok"] / 1.0e12) / peak_tf, 2),
        "peak_hbm_gb": round(peak_hbm_gb, 3),
        "last_loss_finite": bool(math.isfinite(float(loss_a))),
    }
    del params, opt_state, aux, x_dev, y_dev, step_fn
    gc.collect()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave 108 Stage-0 Fused A2+S2 Roofline & Parity Gate")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--batch-toks", type=int, default=65_536)
    ap.add_argument("--json-out", "--out-json", dest="json_out", type=Path, default=Path("/content/w108_p0_roofline_gate_results.json"))
    args = ap.parse_args()

    dev_kind, peak_tf = _detect_peak_tflops()
    parity = _check_fused_parity_and_purity()
    print(f"[W108-P0 Parity] {json.dumps(parity)}", flush=True)

    rows: list[dict[str, Any]] = []
    for label, nl, dc, nh, dt, mb_opt in WAVE108_LADDER_SPECS:
        cfg_old = _build_ladder_cfg(nl, dc, nh, 1024, 2, bf16=True)
        cfg_new2 = _build_ladder_cfg(nl, dc, nh, dt, 2, bf16=True)
        res_old = _bench_single_arm(cfg_old, "w107_scan_mb2", 2, args.batch_toks, args.steps, peak_tf)
        res_new = _bench_single_arm(cfg_new2, "w108_fused", 2, args.batch_toks, args.steps, peak_tf)
        res_mb4 = None
        if mb_opt > 2:
            cfg_new4 = _build_ladder_cfg(nl, dc, nh, dt, mb_opt, bf16=True)
            res_mb4 = _bench_single_arm(cfg_new4, "w108_fused", mb_opt, args.batch_toks, args.steps, peak_tf)
        best_new = res_mb4 if (res_mb4 is not None and res_mb4["steady_tok_per_s"] > res_new["steady_tok_per_s"]) else res_new
        speedup = best_new["steady_tok_per_s"] / max(1.0, res_old["steady_tok_per_s"])
        row = {
            "label": label, "num_layers": nl, "d_c": dc, "tail_dim": dt,
            "w107_base": res_old, "w108_fused_mb2": res_new, "w108_fused_mb_opt": res_mb4,
            "best_mb": best_new["mb"], "speedup_x": round(speedup, 3),
        }
        rows.append(row)
        print(
            f"[W108-P0] {label:11s} | W107(mb2)={res_old['steady_tok_per_s']:7.0f} ({res_old['model_mfu_pct']:5.2f}%) "
            f"-> W108(mb{best_new['mb']})={best_new['steady_tok_per_s']:7.0f} ({best_new['model_mfu_pct']:5.2f}%) | "
            f"speedup={speedup:.2f}x | HBM={best_new['peak_hbm_gb']:.2f}GB",
            flush=True,
        )

    out = {
        "device_kind": dev_kind,
        "peak_bf16_tflops": peak_tf,
        "parity_and_purity": parity,
        "ladder_roofline": rows,
        "gate_passed": bool(parity["parity_passed"] and parity["op_purity_passed"] and parity["int8_delta_exact_zero"]),
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[W108-P0 DONE] gate_passed={out['gate_passed']} -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
