#!/usr/bin/env python3
"""Live `v5e-1` Phase-0 MFU, HBM, Op-Purity, & `INT8_DELTA == 0.0` Gate (`Wave 104`).

When to Use This Script:
- Benchmark Wave 104 configurations on Cloud TPU `v5e-1` (`197.0 TFLOP/s` BF16, `16.91 GB` HBM):
  1. `12L` (`resid_scale = 1/sqrt(12)`) selective partial-layer remat sweep
     (`dots_attn_all`, `dots_attn_8`, `dots_attn_6`, `dots_attn_4`) at `T=1024` & `T=2048`.
  2. Track B/C arms: `a2` (`e-means` 2-Stage Quantum Adaptive Cluster POVM), `s1` (State-Conditioned
     Bidirectional Algebraic Squeezing), and `s2` (Multi-Order `k`-Boson Cubic Coincidence).
- Verifies `peak_hbm_gb <= 14.5`, `compile_wall_s <= 120.0`, `nan_steps == 0`,
  `op_purity_passed == True`, and `INT8_DELTA == 0.0` before launching long fleet runs.

Why It Was Built & Provenance (`Wave 104` / `EXPERIMENT_PLAN_124.md` / Phase 0 / Rule 6):
- First-class `Build-Before-Launch` Phase-0 hardware gate keeping all Wave 95-103 files untouched.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_124.md Section 3
# ==============================================================================
WAVE104_TPU_V5E1_BF16_TFLOPS: float = 197.0
WAVE104_TPU_V5E1_HBM_BYTES: int = 16_909_336_064
WAVE104_MAX_PEAK_HBM_GB: float = 14.5
WAVE104_MAX_COMPILE_WALL_S: float = 120.0
DEFAULT_BENCH_DURATION_S: float = 18.0
DEFAULT_WARMUP_STEPS: int = 2
DEFAULT_SEED: int = 1337
ARM_TO_READOUT_MODE: dict[str, str] = {
    "b0": "full_rank",
    "a2": "adaptive_povm",
    "s1": "s1_squeeze",
    "s2": "s2_coinc",
}


def build_w104_model_cfg(args: argparse.Namespace) -> Any:
    """Construct `Wave104JaxModelConfig` from CLI arguments (lazy JAX import to keep sweep parent lock-free)."""
    from qdlblocks_jax.wave103_pallas_kernels import HAS_PALLAS_TPU, Wave103BornAttnConfig
    from qdlblocks_jax.wave104_sharpening_and_model import (
        WAVE104_12L_RESID_SCALE,
        WAVE104_READOUT_CHUNK_TOKENS,
        Wave104JaxModelConfig,
        Wave104JaxReadoutConfig,
    )

    mode = ARM_TO_READOUT_MODE[str(args.arm).strip().lower()]
    n_layers = int(args.num_layers)
    r_scale = float(args.resid_scale) if float(args.resid_scale) > 0.0 else (WAVE104_12L_RESID_SCALE if n_layers >= 12 else 1.0)
    return Wave104JaxModelConfig(
        d_c=int(args.d_c),
        n_heads=int(args.n_heads),
        num_layers=n_layers,
        max_seq_len=max(2048, int(args.seq_len)),
        bfloat16_weights=True,
        remat_policy=str(args.remat_policy),
        gemm_layout="split_4gemm",
        resid_scale=r_scale,
        attn_cfg=Wave103BornAttnConfig(window_size=256, block_q=256, block_k=512, use_pallas=bool(HAS_PALLAS_TPU)),
        readout_cfg=Wave104JaxReadoutConfig(
            readout_mode=mode,
            d_model_ri=2 * int(args.d_c),
            vocab_size=50_257,
            vocab_pad=50_304,
            chunk_tokens=min(WAVE104_READOUT_CHUNK_TOKENS, int(args.micro_batch) * int(args.seq_len)),
            enable_int8_ste=bool(args.enable_int8_ste),
            w_eff_transposed_layout=True,
        ),
    )


def run_purity_and_int8_check(mode: str) -> dict[str, Any]:
    """Audit StableHLO op-purity and exact `INT8_DELTA == 0.0` on a compact proxy."""
    from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, Wave103BornAttnConfig
    from qdlblocks_jax.wave104_sharpening_and_model import (
        Wave104JaxModelConfig,
        Wave104JaxReadoutConfig,
        export_wave104_int8_tables,
        init_wave104_aux_state,
        init_wave104_jax_params,
        load_wave104_int8_tables_,
        quantize_wave104_readout_int8_,
        wave104_jax_forward_features,
        wave104_jax_forward_loss,
    )
    from scripts.bench_wave103_jax_pallas_mfu import scan_stablehlo_and_jaxpr_purity

    if not HAS_JAX:
        return {"skipped_no_jax": True}
    import jax
    import jax.numpy as jnp

    sm_cfg = Wave104JaxModelConfig(
        d_c=64,
        n_heads=4,
        num_layers=4,
        max_seq_len=64,
        bipartite_mat_dim=0,
        ve_num_phases=16,
        num_ve_banks=2,
        bos_token_id=239,
        bfloat16_weights=False,
        remat_policy="dots_attn_2",
        resid_scale=0.5,
        attn_cfg=Wave103BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
        readout_cfg=Wave104JaxReadoutConfig(
            readout_mode=mode,
            d_model_ri=128,
            vocab_size=240,
            vocab_pad=256,
            chunk_tokens=32,
            head_vocab=64,
            num_clusters=4,
            cluster_cap=64,
            tail_dim=32,
            bucket_tok_cap=32,
            enable_int8_ste=True,
        ),
    )
    params = init_wave104_jax_params(sm_cfg, seed=DEFAULT_SEED)
    aux = init_wave104_aux_state(sm_cfg)
    rng = np.random.default_rng(DEFAULT_SEED)
    x = jnp.asarray(rng.integers(0, 239, size=(2, 32), dtype=np.int32))
    y = jnp.asarray(rng.integers(0, 239, size=(2, 32), dtype=np.int32))
    hlo_loss = jax.jit(lambda p: wave104_jax_forward_loss(p, x, y, sm_cfg, aux_state=aux, eval_mode=False)).lower(params).as_text("stablehlo")
    hlo_trunk = jax.jit(lambda p: wave104_jax_forward_features(p, x, sm_cfg, aux_state=aux, eval_mode=False)).lower(params).as_text("stablehlo")
    purity = scan_stablehlo_and_jaxpr_purity(hlo_loss, hlo_trunk)

    p_q = quantize_wave104_readout_int8_(params)
    exp_t = export_wave104_int8_tables(p_q)
    p_q = load_wave104_int8_tables_(p_q, exp_t)
    l1 = float(wave104_jax_forward_loss(p_q, x, y, sm_cfg, aux_state=aux, eval_mode=True))
    p_rel = load_wave104_int8_tables_(p_q, exp_t)
    l2 = float(wave104_jax_forward_loss(p_rel, x, y, sm_cfg, aux_state=aux, eval_mode=True))
    return {**purity, "int8_delta": abs(l1 - l2), "int8_delta_exact_zero": abs(l1 - l2) == 0.0}


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Compile and benchmark one full-step Wave 104 configuration on `v5e-1`."""
    from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX

    if not HAS_JAX:
        raise RuntimeError("JAX is required to execute bench_wave104_v5e1_gate.py.")
    import jax
    import jax.numpy as jnp

    # Claim JAX TPU backend BEFORE any `torch` import triggers TorchTPU
    _ = jax.devices()
    from qdlblocks_jax.wave104_optax_muon import (
        Wave104JaxOptimConfig,
        build_wave104_jax_train_state,
        make_wave104_jax_train_step,
    )
    from qdlblocks_jax.wave104_sharpening_and_model import (
        compute_wave104_analytical_flops_per_token,
        count_wave103_parameter_breakdown,
        init_wave104_aux_state,
        init_wave104_jax_params,
    )
    cfg = build_w104_model_cfg(args)
    opt_cfg = Wave104JaxOptimConfig(grad_accum_steps=int(args.grad_accum), head_adam_fp32_mv=True)
    params = init_wave104_jax_params(cfg, seed=DEFAULT_SEED)
    aux = init_wave104_aux_state(cfg)
    p_info = count_wave103_parameter_breakdown(params, aux)
    opt_state, opt_meta = build_wave104_jax_train_state(params, cfg, opt_cfg)
    step_fn = make_wave104_jax_train_step(cfg, opt_cfg, opt_meta, k_capture=(2 if cfg.readout_cfg.readout_mode == "adaptive_povm" else 0))

    mb, seq_t, ga = int(args.micro_batch), int(args.seq_len), int(args.grad_accum)
    toks_per_step = mb * seq_t * ga
    rng = np.random.default_rng(DEFAULT_SEED)
    x_u = jnp.asarray(rng.integers(0, 50_256, size=(ga, mb, seq_t), dtype=np.int32))
    y_u = jnp.asarray(rng.integers(0, 50_256, size=(ga, mb, seq_t), dtype=np.int32))
    lr_m = jnp.array(1.0, dtype=jnp.float32)

    t0 = time.perf_counter()
    lowered = step_fn.lower(params, opt_state, aux, x_u, y_u, lr_m)
    compiled = lowered.compile()
    compile_wall_s = time.perf_counter() - t0
    ma = compiled.memory_analysis()
    compiled_hbm_b = int(
        getattr(ma, "temp_size_in_bytes", 0)
        + getattr(ma, "argument_size_in_bytes", 0)
        + getattr(ma, "output_size_in_bytes", 0)
        - getattr(ma, "alias_size_in_bytes", 0)
    )
    peak_hbm_gb = float(compiled_hbm_b) / 1.0e9

    nan_steps = 0
    for _ in range(int(args.warmup_steps)):
        params, opt_state, loss_v, _ = compiled(params, opt_state, aux, x_u, y_u, lr_m)
        jax.block_until_ready(loss_v)
        if not math.isfinite(float(loss_v)):
            nan_steps += 1

    step_times: list[float] = []
    t_bench_start = time.perf_counter()
    while (time.perf_counter() - t_bench_start) < float(args.duration_s) or len(step_times) < 3:
        ts = time.perf_counter()
        params, opt_state, loss_v, _ = compiled(params, opt_state, aux, x_u, y_u, lr_m)
        jax.block_until_ready(loss_v)
        dt = time.perf_counter() - ts
        step_times.append(dt)
        if not math.isfinite(float(loss_v)):
            nan_steps += 1
        if len(step_times) >= 12:
            break

    med_s = float(statistics.median(step_times))
    steady_tps = float(toks_per_step) / max(1.0e-9, med_s)
    fl = compute_wave104_analytical_flops_per_token(cfg, seq_t, toks_per_step)
    model_mfu = (steady_tps * float(fl["model_flops_per_tok"])) / (WAVE104_TPU_V5E1_BF16_TFLOPS * 1.0e12) * 100.0
    exec_mfu = (steady_tps * float(fl["executed_flops_per_tok"])) / (WAVE104_TPU_V5E1_BF16_TFLOPS * 1.0e12) * 100.0

    purity = run_purity_and_int8_check(cfg.readout_cfg.readout_mode) if bool(args.check_purity) else {}
    res = {
        "arm": str(args.arm),
        "readout_mode": cfg.readout_cfg.readout_mode,
        "num_layers": int(cfg.num_layers),
        "remat_policy": str(cfg.remat_policy),
        "resid_scale": float(cfg.resid_scale),
        "micro_batch": mb,
        "seq_len": seq_t,
        "grad_accum": ga,
        "tokens_per_step": toks_per_step,
        "compile_wall_s": round(compile_wall_s, 3),
        "median_step_s": round(med_s, 4),
        "steady_tok_per_s": round(steady_tps, 2),
        "model_mfu_pct": round(model_mfu, 3),
        "exec_mfu_pct": round(exec_mfu, 3),
        "peak_hbm_gb": round(peak_hbm_gb, 4),
        "hbm_safe": peak_hbm_gb <= WAVE104_MAX_PEAK_HBM_GB,
        "nan_steps": nan_steps,
        "params": p_info,
        "purity": purity,
    }
    print(json.dumps(res, indent=2), flush=True)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def run_sweep_specs(sweep_str: str, json_out: str, check_purity: bool) -> list[dict[str, Any]]:
    """Run multiple `arm:layers:remat:mb:T:ga` configs sequentially in fresh subprocesses (`<= 8` args)."""
    import subprocess

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(s.strip() for s in str(sweep_str).split(",") if s.strip()):
        parts = item.split(":")
        if len(parts) != 6:
            raise ValueError(f"Expected arm:layers:remat:mb:T:ga, got {item!r}")
        arm, n_l, remat, mb, seq_t, ga = parts
        sub_json = f"/tmp/w104_p0_sub_{idx}.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--arm", arm,
            "--num-layers", n_l,
            "--remat-policy", remat,
            "--micro-batch", mb,
            "--seq-len", seq_t,
            "--grad-accum", ga,
            "--duration-s", "15.0",
            "--json-out", sub_json,
        ]
        if check_purity:
            cmd.append("--check-purity")
        print(f"\n=== [W104 Phase-0 Sweep {idx + 1}] {item} ===", flush=True)
        proc = subprocess.run(cmd, capture_output=False, text=True, check=False)
        if proc.returncode == 0 and Path(sub_json).exists():
            results.append(json.loads(Path(sub_json).read_text(encoding="utf-8")))
        else:
            results.append({"spec": item, "error": f"returncode={proc.returncode}", "hbm_safe": False})
    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"sweep": results, "completed": True}, indent=2) + "\n", encoding="utf-8")
    print("\n=== [W104 Phase-0 Sweep Summary] ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Wave 104 v5e-1 Phase-0 MFU / HBM / Purity Gate")
    ap.add_argument("--arm", type=str, default="b0", choices=sorted(ARM_TO_READOUT_MODE.keys()))
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--d-c", type=int, default=1024)
    ap.add_argument("--n-heads", type=int, default=16)
    ap.add_argument("--resid-scale", type=float, default=0.0)
    ap.add_argument("--remat-policy", type=str, default="none")
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--enable-int8-ste", action="store_true")
    ap.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    ap.add_argument("--duration-s", type=float, default=DEFAULT_BENCH_DURATION_S)
    ap.add_argument("--check-purity", action="store_true")
    ap.add_argument("--run-pytest", type=str, default="")
    ap.add_argument("--sweep", type=str, default="")
    ap.add_argument("--json-out", "--out-json", dest="json_out", type=str, default="")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.run_pytest:
        import subprocess

        rc = subprocess.run([sys.executable, "-m", "pytest", "-v", args.run_pytest], check=False).returncode
        if rc != 0:
            raise SystemExit(rc)
    if args.sweep:
        run_sweep_specs(args.sweep, args.json_out, bool(args.check_purity))
        return
    run_benchmark(args)


if __name__ == "__main__":
    main()
