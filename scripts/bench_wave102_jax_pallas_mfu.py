#!/usr/bin/env python3
"""Live `v5e-1` MFU, HBM, StableHLO Op-Purity, & PyTorch Parity Benchmark (`Wave 102` / `P10`).

When to Use This Script:
- Benchmark the contingent `JAX / Pallas + Optax` Wave 102 stack on Cloud TPU `v5e-1`
  (`197.0 TFLOP/s` BF16 peak, `16.91 GB` HBM) with `jax.lax.scan` `grad_accum` (`K=4..8`),
  `StiefelMuon` + `AdamW`, per-block `jax.checkpoint`, and Pallas `Flash-Born` / `Compact-WY` /
  `Bipartite 32x32` kernels.
- Verifies the `P10` target gate before long `M5` scaling runs:
  `model_mfu >= 40.0%` (pushing `45-55%+`) with `--include-opt`, `peak_hbm_gb <= 14.5 GB`,
  `compile_wall_s < 120.0s`, `nan_steps == 0`, `INT8_DELTA == 0.0`, PyTorch `.pt` parity, and
  `0` forbidden StableHLO/jaxpr ops.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_SRC_DIR: Path = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qdlblocks_jax.wave102_optax_muon import (  # noqa: E402
    Wave102JaxOptimConfig,
    build_wave102_jax_train_state,
    compute_beta_lr_multiplier,
    make_wave102_jax_train_step,
)
from qdlblocks_jax.wave102_pallas_kernels import HAS_JAX, HAS_PALLAS_TPU, JaxBornAttnConfig  # noqa: E402
from qdlblocks_jax.wave102_pallas_quantum_gpt import (  # noqa: E402
    WAVE102_POW2_VOCAB_PAD,
    WAVE102_VALID_VOCAB_SIZE,
    Wave102JaxModelConfig,
    Wave102JaxReadoutConfig,
    compute_wave102_jax_analytical_flops_per_token,
    count_jax_parameter_breakdown,
    init_wave102_jax_params,
    jax_params_to_torch_state_dict,
    load_torch_pt_into_jax,
    save_jax_checkpoint_as_torch_pt,
    wave102_jax_forward_features,
    wave102_jax_forward_loss,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

import torch  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
TPU_V5E1_BF16_PEAK_TFLOPS: float = 197.0
TPU_V5E1_HBM_BYTES: int = 16_909_336_064
P10_TARGET_MIN_MFU_PCT: float = 40.0
P10_MAX_HBM_GB: float = 14.5
P10_MAX_COMPILE_S: float = 120.0
DEFAULT_SYNTH_BATCH_POOL: int = 4
DEFAULT_BENCH_DURATION_S: float = 20.0
DEFAULT_WARMUP_STEPS: int = 2
DEFAULT_SEED: int = 1337
FORBIDDEN_HLO_PATTERNS: tuple[tuple[str, str], ...] = (
    ("stablehlo.exponential", r"\bstablehlo\.exponential(?:2)?\b"),
    ("stablehlo.logistic", r"\bstablehlo\.logistic\b"),
    ("stablehlo.tanh", r"\bstablehlo\.tanh\b"),
    ("complex_type", r"complex<f(?:32|64)>"),
)
FORBIDDEN_JAXPR_PRIMS: frozenset[str] = frozenset({"exp", "exp2", "logistic", "tanh", "relu"})


def scan_stablehlo_and_jaxpr_purity(hlo_text: str, trunk_hlo_text: str = "") -> dict[str, Any]:
    """Audit StableHLO MLIR text for forbidden nonlinearities, `complex64`, and trunk `log`."""
    hits: list[str] = []
    for label, pat in FORBIDDEN_HLO_PATTERNS:
        if re.search(pat, hlo_text):
            hits.append(label)
    # Check for ReLU pattern `stablehlo.maximum(..., 0.0)` (positive eps floors are allowed)
    if re.search(r"stablehlo\.maximum[^\n]*0\.0+e\+00", hlo_text):
        hits.append("stablehlo.maximum_zero_relu")
    trunk_logs = len(re.findall(r"\bstablehlo\.log\b", trunk_hlo_text)) if trunk_hlo_text else 0
    if trunk_logs > 0:
        hits.append(f"trunk_log({trunk_logs})")
    total_logs = len(re.findall(r"\bstablehlo\.log\b", hlo_text))
    return {
        "op_purity_passed": len(hits) == 0,
        "forbidden_hlo_hits": hits,
        "ce_log_count": total_logs,
        "trunk_log_count": trunk_logs,
    }


def _collect_jaxpr_prims(jaxpr_obj: Any, found: set[str], has_complex: list[bool]) -> None:
    """Recursively inspect `jaxpr` equations and `subjaxprs` for forbidden ops or `complex64`."""
    for v in (*jaxpr_obj.invars, *jaxpr_obj.outvars):
        dt = getattr(getattr(v, "aval", None), "dtype", None)
        if dt is not None and np.issubdtype(dt, np.complexfloating):
            has_complex[0] = True
    for eqn in jaxpr_obj.eqns:
        p_name = str(eqn.primitive.name)
        if p_name in FORBIDDEN_JAXPR_PRIMS:
            found.add(p_name)
        for v in eqn.outvars:
            dt = getattr(getattr(v, "aval", None), "dtype", None)
            if dt is not None and np.issubdtype(dt, np.complexfloating):
                has_complex[0] = True
        for param_val in eqn.params.values():
            if hasattr(param_val, "eqns"):
                _collect_jaxpr_prims(param_val, found, has_complex)
            elif hasattr(param_val, "jaxpr") and hasattr(param_val.jaxpr, "eqns"):
                _collect_jaxpr_prims(param_val.jaxpr, found, has_complex)


def run_purity_and_int8_audit(cfg: Wave102JaxModelConfig, opt_cfg: Wave102JaxOptimConfig) -> dict[str, Any]:
    """Run StableHLO + jaxpr op-purity audit and `INT8_DELTA == 0.0` verification on small model."""
    if not HAS_JAX:
        return {"skipped_no_jax": True}
    sm_cfg = Wave102JaxModelConfig(
        d_c=64,
        n_heads=4,
        topology_mode=cfg.topology_mode,
        mlp_mode=cfg.mlp_mode,
        max_seq_len=64,
        bipartite_mat_dim=0,
        ve_num_phases=16,
        num_ve_banks=2,
        bos_token_id=239,
        bfloat16_weights=False,
        remat_policy="none",
        attn_cfg=JaxBornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
        readout_cfg=Wave102JaxReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=256, chunk_tokens=32),
    )
    params = init_wave102_jax_params(sm_cfg, seed=DEFAULT_SEED)
    opt_state, opt_meta = build_wave102_jax_train_state(params, sm_cfg, opt_cfg)
    step_fn = make_wave102_jax_train_step(sm_cfg, opt_cfg, opt_meta["buckets"], include_opt=True)

    rng = np.random.default_rng(DEFAULT_SEED)
    x_u = jnp.asarray(rng.integers(0, 238, (2, 2, 32), dtype=np.int32))
    y_u = jnp.asarray(rng.integers(0, 238, (2, 2, 32), dtype=np.int32))
    s_f = jnp.array(1.0, dtype=jnp.float32)
    b_m = jnp.array(0.0, dtype=jnp.float32)

    lowered_step = step_fn.lower(params, opt_state, x_u, y_u, s_f, b_m)
    step_hlo = lowered_step.as_text()
    lowered_trunk = jax.jit(lambda p, x: wave102_jax_forward_features(p, x, sm_cfg)).lower(params, x_u[0])
    trunk_hlo = lowered_trunk.as_text()
    hlo_res = scan_stablehlo_and_jaxpr_purity(step_hlo, trunk_hlo)

    closed_trunk = jax.make_jaxpr(lambda p, x: wave102_jax_forward_features(p, x, sm_cfg))(params, x_u[0])
    found_prims: set[str] = set()
    has_complex = [False]
    _collect_jaxpr_prims(closed_trunk.jaxpr, found_prims, has_complex)

    # INT8_DELTA == 0.0 check
    h_before = wave102_jax_forward_features(params, x_u[0], sm_cfg)
    p_ri = params["read_in"]["fat_readin"]["phase_table"]["phase_fp32"]
    q_code = ((jnp.round(p_ri * (128.0 / math.pi)).astype(jnp.int32) + 128) & 255) - 128
    p_reloaded = q_code.astype(jnp.float32) * (math.pi / 128.0)
    params_mod = dict(params)
    params_mod["read_in"] = {
        "fat_readin": {
            **params["read_in"]["fat_readin"],
            "phase_table": {"phase_fp32": p_reloaded},
        }
    }
    h_after = wave102_jax_forward_features(params_mod, x_u[0], sm_cfg)
    int8_delta = float(jnp.max(jnp.abs(h_before - h_after)))

    return {
        **hlo_res,
        "jaxpr_forbidden_prims": sorted(found_prims),
        "jaxpr_has_complex64": bool(has_complex[0]),
        "int8_delta_max": int8_delta,
        "passed": bool(hlo_res["op_purity_passed"] and not found_prims and not has_complex[0] and int8_delta == 0.0),
    }


def run_pytorch_parity_check(
    tmp_dir: Path,
    topology_mode: str = "unlooped_8l",
    mlp_mode: str = "dense_4x",
) -> dict[str, Any]:
    """Verify `.pt` round-trip, M3 `strict=True` loading, & numerical parity vs M4 `Wave102XLAAndLoopedQuantumGPT`."""
    if not HAS_JAX:
        return {"skipped_no_jax": True}
    from qdlblocks.kernels.tpu_pallas_born_attn import TpuBornAttnConfig
    from qdlblocks.layers.wave102_unbounded_factored_readout import FactoredReadoutConfig
    from qdlblocks.models.wave102_xla_and_looped_quantum_gpt import Wave102ModelConfig, Wave102XLAAndLoopedQuantumGPT
    from scripts.eval_wave102_test_time_and_downstream import load_wave101_or_wave102_checkpoint

    results: dict[str, Any] = {"topology_mode": topology_mode, "mlp_mode": mlp_mode}
    for dt_name, is_bf16 in (("fp32", False), ("bf16", True)):
        j_cfg = Wave102JaxModelConfig(
            d_c=64,
            n_heads=4,
            topology_mode=topology_mode,
            mlp_mode=mlp_mode,
            max_seq_len=64,
            bipartite_mat_dim=0,
            ve_num_phases=16,
            num_ve_banks=3,
            bos_token_id=239,
            bfloat16_weights=is_bf16,
            remat_policy="none",
            attn_cfg=JaxBornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
            readout_cfg=Wave102JaxReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=256, chunk_tokens=32),
        )
        t_cfg = Wave102ModelConfig(
            d_c=64,
            n_heads=4,
            topology_mode=topology_mode,
            mlp_mode=mlp_mode,
            max_seq_len=64,
            ve_num_phases=16,
            num_ve_banks=3,
            bos_token_id=239,
            bfloat16_weights=is_bf16,
            attn_cfg=TpuBornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
            readout_cfg=FactoredReadoutConfig(d_model_ri=128, proj_dim=32, vocab_size=240, vocab_pad=256, chunk_tokens=32),
        )
        j_params = init_wave102_jax_params(j_cfg, seed=DEFAULT_SEED)
        pt_path = tmp_dir / f"w102_parity_{topology_mode}_{mlp_mode}_{dt_name}.pt"
        save_jax_checkpoint_as_torch_pt(pt_path, j_params, j_cfg, meta={"parity_test": dt_name})
        reloaded_params, _, _ = load_torch_pt_into_jax(pt_path)

        m3_model, m3_arch, _ = load_wave101_or_wave102_checkpoint(pt_path, torch.device("cpu"), no_triton=True)
        t_model = Wave102XLAAndLoopedQuantumGPT(t_cfg)
        t_model.load_state_dict(jax_params_to_torch_state_dict(reloaded_params), strict=True)
        t_model.eval()

        rng = np.random.default_rng(DEFAULT_SEED + 7)
        x_np = rng.integers(0, 238, (2, 32), dtype=np.int64)
        y_np = rng.integers(0, 238, (2, 32), dtype=np.int64)
        x_np[:, 0] = 239

        with torch.no_grad():
            h_torch = t_model.forward_features(torch.from_numpy(x_np))
            l_torch = float(t_model.forward_loss(torch.from_numpy(x_np), torch.from_numpy(y_np)))
            l_m3 = float(m3_model.forward_loss(torch.from_numpy(x_np), torch.from_numpy(y_np)))
        h_jax = np.asarray(jax.device_get(wave102_jax_forward_features(reloaded_params, jnp.asarray(x_np), j_cfg).astype(jnp.float32)))
        l_jax = float(jax.device_get(wave102_jax_forward_loss(reloaded_params, jnp.asarray(x_np), jnp.asarray(y_np), j_cfg)))

        err_arr = np.abs(h_torch.float().numpy() - h_jax)
        feat_diff = float(np.max(err_arr))
        feat_rmse = float(np.sqrt(np.mean(err_arr * err_arr)))
        loss_diff = abs(l_torch - l_jax)
        m3_loss_diff = abs(l_m3 - l_jax)
        tol = 2.0e-2 if is_bf16 else 1.0e-4
        passed = bool((feat_rmse < tol and feat_diff <= 0.12) if is_bf16 else (feat_diff < tol)) and bool(loss_diff < tol) and bool(m3_loss_diff < tol)
        results[dt_name] = {
            "m3_arch": m3_arch,
            "feat_max_diff": feat_diff,
            "feat_rmse": feat_rmse,
            "loss_diff": loss_diff,
            "m3_loss_diff": m3_loss_diff,
            "tol": tol,
            "passed": passed,
        }
    results["all_passed"] = bool(results["fp32"]["passed"] and results["bf16"]["passed"])
    return results


def _build_synth_microbatches(grad_accum: int, micro_batch: int, seq_len: int, valid_vocab: int) -> list[tuple[Any, Any]]:
    rng = np.random.default_rng(DEFAULT_SEED)
    upper = max(2, int(valid_vocab) - 1)
    batches: list[tuple[Any, Any]] = []
    for _ in range(DEFAULT_SYNTH_BATCH_POOL):
        x = rng.integers(0, upper, (grad_accum, micro_batch, seq_len), dtype=np.int32)
        y = rng.integers(0, upper, (grad_accum, micro_batch, seq_len), dtype=np.int32)
        x[:, :, 0] = int(valid_vocab) - 1
        if seq_len >= 64:
            x[:, :, seq_len // 2] = int(valid_vocab) - 1
        batches.append((jax.device_put(x), jax.device_put(y)))
    return batches


def _extract_compiled_memory_analysis(compiled_obj: Any) -> dict[str, int] | None:
    """Capture XLA `compiled.memory_analysis()` bytes (`temp`, `argument`, `output`, `alias`)."""
    try:
        ma = compiled_obj.memory_analysis()
        if ma is None:
            return None
        return {
            "temp_size_in_bytes": int(getattr(ma, "temp_size_in_bytes", 0)),
            "argument_size_in_bytes": int(getattr(ma, "argument_size_in_bytes", 0)),
            "output_size_in_bytes": int(getattr(ma, "output_size_in_bytes", 0)),
            "alias_size_in_bytes": int(getattr(ma, "alias_size_in_bytes", 0)),
        }
    except Exception:
        return None


def _query_jax_hbm_gb() -> tuple[float | None, float]:
    limit_gb = float(TPU_V5E1_HBM_BYTES) / 1e9
    try:
        stats = jax.devices()[0].memory_stats()
        if isinstance(stats, dict):
            lim_b = stats.get("bytes_limit")
            if lim_b:
                limit_gb = float(lim_b) / 1e9
            peak_b = stats.get("peak_bytes_in_use")
            if peak_b is not None:
                return float(peak_b) / 1e9, limit_gb
    except Exception:
        pass
    return None, limit_gb


def run_live_mfu_benchmark(
    cfg: Wave102JaxModelConfig,
    opt_cfg: Wave102JaxOptimConfig,
    bench_spec: tuple[int, int, float, int, bool],
) -> dict[str, Any]:
    """Compile once and time steady-state `grad_accum` steps on live `v5e-1` (`<= 8` args)."""
    if not HAS_JAX:
        raise RuntimeError("Live MFU benchmark requires JAX.")
    micro_batch, seq_len, duration_s, warmup_steps, include_opt = bench_spec
    grad_accum = int(opt_cfg.grad_accum_steps)
    params = init_wave102_jax_params(cfg, seed=DEFAULT_SEED)
    p_stats = count_jax_parameter_breakdown(params)
    flops = compute_wave102_jax_analytical_flops_per_token(cfg, seq_len)

    opt_state, opt_meta = build_wave102_jax_train_state(params, cfg, opt_cfg)
    step_fn = make_wave102_jax_train_step(cfg, opt_cfg, opt_meta["buckets"], include_opt=include_opt)
    batches = _build_synth_microbatches(grad_accum, micro_batch, seq_len, cfg.readout_cfg.vocab_size)
    tok_per_step = grad_accum * micro_batch * seq_len

    xb0, yb0 = batches[0]
    t_c0 = time.perf_counter()
    compiled_step = step_fn.lower(
        params,
        opt_state,
        xb0,
        yb0,
        jnp.array(1.0, dtype=jnp.float32),
        jnp.array(compute_beta_lr_multiplier(1, opt_cfg), dtype=jnp.float32),
    ).compile()
    mem_analysis = _extract_compiled_memory_analysis(compiled_step)
    step_counter = 0
    last_loss = None
    for w_i in range(max(1, warmup_steps)):
        step_counter += 1
        xb, yb = batches[w_i % len(batches)]
        params, opt_state, last_loss = compiled_step(
            params, opt_state, xb, yb, jnp.array(float(step_counter), dtype=jnp.float32),
            jnp.array(compute_beta_lr_multiplier(step_counter, opt_cfg), dtype=jnp.float32),
        )
    if last_loss is not None:
        last_loss.block_until_ready()
    compile_wall_s = time.perf_counter() - t_c0

    step_ms_samples: list[float] = []
    steady_steps = 0
    nan_steps = 0
    final_loss_val = float("nan")
    t_s0 = time.perf_counter()
    deadline = t_s0 + float(duration_s)

    while True:
        xb, yb = batches[steady_steps % len(batches)]
        step_counter += 1
        t_b0 = time.perf_counter()
        params, opt_state, last_loss = compiled_step(
            params, opt_state, xb, yb, jnp.array(float(step_counter), dtype=jnp.float32),
            jnp.array(compute_beta_lr_multiplier(step_counter, opt_cfg), dtype=jnp.float32),
        )
        last_loss.block_until_ready()
        t_b1 = time.perf_counter()
        step_ms_samples.append(1000.0 * (t_b1 - t_b0))
        steady_steps += 1
        final_loss_val = float(jax.device_get(last_loss))
        if not math.isfinite(final_loss_val):
            nan_steps += 1
        if t_b1 >= deadline:
            break

    steady_wall_s = time.perf_counter() - t_s0
    steady_tokens = steady_steps * tok_per_step
    steady_tok_per_s = float(steady_tokens) / max(1.0e-9, steady_wall_s)
    achieved_tflops = (flops["model_flops_per_tok"] * steady_tok_per_s) / 1.0e12
    achieved_exec_tflops = (flops["executed_flops_per_tok"] * steady_tok_per_s) / 1.0e12
    mfu_pct = 100.0 * achieved_tflops / TPU_V5E1_BF16_PEAK_TFLOPS
    exec_mfu_pct = 100.0 * achieved_exec_tflops / TPU_V5E1_BF16_PEAK_TFLOPS
    persistent_hbm_gb, hbm_limit_gb = _query_jax_hbm_gb()
    compiled_temp_hbm_gb = (float(mem_analysis["temp_size_in_bytes"]) / 1e9) if mem_analysis else None
    compiled_total_hbm_gb = (
        float(
            max(
                0,
                mem_analysis["temp_size_in_bytes"]
                + mem_analysis["argument_size_in_bytes"]
                + mem_analysis["output_size_in_bytes"]
                - mem_analysis["alias_size_in_bytes"],
            )
        )
        / 1e9
        if mem_analysis
        else None
    )
    hbm_candidates = [v for v in (persistent_hbm_gb, compiled_total_hbm_gb) if v is not None]
    peak_hbm_gb = max(hbm_candidates) if hbm_candidates else None
    step_ms_mean = statistics.fmean(step_ms_samples) if step_ms_samples else 0.0

    gate_pass = bool(
        mfu_pct >= P10_TARGET_MIN_MFU_PCT
        and (peak_hbm_gb is None or peak_hbm_gb <= P10_MAX_HBM_GB)
        and compile_wall_s < P10_MAX_COMPILE_S
        and nan_steps == 0
    )
    return {
        "backend": "jax_pallas" if HAS_PALLAS_TPU else "jax_xla",
        "devices": [str(d) for d in jax.devices()],
        "include_opt": bool(include_opt),
        "topology_mode": cfg.topology_mode,
        "mlp_mode": cfg.mlp_mode,
        "remat_policy": cfg.remat_policy,
        "params": p_stats,
        "micro_batch": int(micro_batch),
        "seq_len": int(seq_len),
        "grad_accum": int(grad_accum),
        "tokens_per_step": int(tok_per_step),
        "compile_wall_s": round(compile_wall_s, 3),
        "steady_steps": int(steady_steps),
        "steady_tokens": int(steady_tokens),
        "steady_wall_s": round(steady_wall_s, 3),
        "steady_tok_per_s": round(steady_tok_per_s, 2),
        "step_ms_mean": round(step_ms_mean, 3),
        "model_gflops_per_tok": round(flops["model_flops_per_tok"] / 1.0e9, 4),
        "executed_gflops_per_tok": round(flops["executed_flops_per_tok"] / 1.0e9, 4),
        "achieved_tflops": round(achieved_tflops, 3),
        "achieved_executed_tflops": round(achieved_exec_tflops, 3),
        "mfu_pct": round(mfu_pct, 3),
        "executed_mfu_pct": round(exec_mfu_pct, 3),
        "persistent_hbm_gb": round(persistent_hbm_gb, 4) if persistent_hbm_gb is not None else None,
        "compiled_temp_hbm_gb": round(compiled_temp_hbm_gb, 4) if compiled_temp_hbm_gb is not None else None,
        "compiled_total_hbm_gb": round(compiled_total_hbm_gb, 4) if compiled_total_hbm_gb is not None else None,
        "memory_analysis": mem_analysis,
        "peak_hbm_gb": round(peak_hbm_gb, 4) if peak_hbm_gb is not None else None,
        "hbm_limit_gb": round(hbm_limit_gb, 4),
        "nan_steps": int(nan_steps),
        "final_loss": final_loss_val,
        "p10_gate_passed": gate_pass,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 102 JAX/Pallas + Optax MFU & Parity Benchmark (P10)")
    p.add_argument("--topology", type=str, default="unlooped_8l", choices=("unlooped_8l", "looped_k3", "looped_k5", "unlooped_12l"))
    p.add_argument("--mlp-mode", type=str, default="dense_4x", choices=("dense_4x", "tebd_8x"))
    p.add_argument("--d-c", type=int, default=1024)
    p.add_argument("--n-heads", type=int, default=16)
    p.add_argument("--vocab-pad", type=int, default=WAVE102_POW2_VOCAB_PAD)
    p.add_argument("--readout-proj-dim", type=int, default=512)
    p.add_argument("--readout-chunk-tokens", type=int, default=2048)
    p.add_argument("--remat-policy", type=str, default="none", choices=("none", "half_2", "half_4", "dots_with_no_batch_dims_saveable", "nothing_saveable"))
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--duration-s", type=float, default=DEFAULT_BENCH_DURATION_S)
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--include-opt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-pallas", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--check-purity", action="store_true")
    p.add_argument("--check-pt-parity", action="store_true")
    p.add_argument("--skip-bench", action="store_true")
    p.add_argument("--json-out", "--out-json", dest="json_out", type=str, default="")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    d_c = int(args.d_c)
    cfg = Wave102JaxModelConfig(
        d_c=d_c,
        n_heads=int(args.n_heads),
        topology_mode=str(args.topology),
        mlp_mode=str(args.mlp_mode),
        max_seq_len=max(2048, int(args.seq_len)),
        bfloat16_weights=True,
        remat_policy=str(args.remat_policy),
        attn_cfg=JaxBornAttnConfig(window_size=256, use_pallas=bool(args.use_pallas)),
        readout_cfg=Wave102JaxReadoutConfig(
            d_model_ri=2 * d_c,
            proj_dim=int(args.readout_proj_dim),
            vocab_size=min(WAVE102_VALID_VOCAB_SIZE, int(args.vocab_pad)),
            vocab_pad=int(args.vocab_pad),
            chunk_tokens=int(args.readout_chunk_tokens),
        ),
    )
    opt_cfg = Wave102JaxOptimConfig(grad_accum_steps=int(args.grad_accum))

    report: dict[str, Any] = {"has_jax": HAS_JAX, "has_pallas_tpu": HAS_PALLAS_TPU, "config": asdict(cfg)}
    if args.check_purity:
        report["purity_audit"] = run_purity_and_int8_audit(cfg, opt_cfg)
    if args.check_pt_parity:
        report["pytorch_parity"] = run_pytorch_parity_check(
            REPO_ROOT / ".cache", topology_mode=str(args.topology), mlp_mode=str(args.mlp_mode)
        )
    if not args.skip_bench:
        report["benchmark"] = run_live_mfu_benchmark(
            cfg, opt_cfg, (int(args.micro_batch), int(args.seq_len), float(args.duration_s), int(args.warmup_steps), bool(args.include_opt))
        )

    payload = json.dumps(report, indent=2)
    print(payload)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
