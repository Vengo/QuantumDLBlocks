#!/usr/bin/env python3
"""Live `v5e-1` Phase-0 MFU, HBM, StableHLO Op-Purity, `INT8_DELTA`, & `.pt` Parity Benchmark (`Wave 103`).

When to Use This Script:
- Execute the Milestone M1 Phase-0 MFU & HBM gate on Cloud TPU `v5e-1` (`197.0 TFLOP/s` BF16,
  `16.91 GB` HBM) across `V_pad in {50304, 65536}`, `head_adam_dtype in {fp32, bf16}`,
  `w_eff_transposed_layout in {False, True}`, `(micro_batch, seq_len, grad_accum)` pairs,
  `remat_policy in {checkpoint_name_dots_attn, half_2, none}`, and contingent
  `--use-pallas-readout` (`BV=1024`).
- Verifies `model_mfu_pct >= 45.0%` (reporting `exec_mfu_pct`), `peak_hbm_gb <= 14.5`,
  `compile_wall_s <= 120.0`, `nan_steps == 0`, `op_purity_passed == True`, `INT8_DELTA == 0.0`,
  and `.pt` bridge roundtrip parity.

Why It Was Built & Provenance (`Wave 103` / `EXPERIMENT_PLAN_123.md` / Milestone `M1` / Rule 6):
- First-class `Build-Before-Launch` operational CLI script replacing ad-hoc Phase-0 benchmarking.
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

from qdlblocks_jax.wave103_optax_muon import (  # noqa: E402
    Wave103JaxOptimConfig,
    build_wave103_jax_train_state,
    make_wave103_jax_train_step,
)
from qdlblocks_jax.wave103_pallas_kernels import (  # noqa: E402
    HAS_JAX,
    HAS_PALLAS_TPU,
    WAVE103_READOUT_CHUNK_TOKENS,
    Wave103BornAttnConfig,
)
from qdlblocks_jax.wave103_pallas_quantum_gpt import (  # noqa: E402
    WAVE103_ALT_VOCAB_PAD,
    WAVE103_VALID_VOCAB_SIZE,
    Wave103JaxModelConfig,
    Wave103JaxReadoutConfig,
    compute_wave103_jax_analytical_flops_per_token,
    count_wave103_parameter_breakdown,
    export_wave103_int8_tables,
    init_wave103_aux_state,
    init_wave103_jax_params,
    load_torch_pt_into_wave103_jax,
    load_wave103_int8_tables_,
    quantize_w_vocab_int8_,
    save_wave103_checkpoint_as_torch_pt,
    wave103_jax_forward_features,
    wave103_jax_forward_loss,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_123.md Section 3
# ==============================================================================
WAVE103_TPU_V5E1_BF16_TFLOPS: float = 197.0
WAVE103_TPU_V5E1_HBM_BYTES: int = 16_909_336_064
WAVE103_MAX_PEAK_HBM_GB: float = 14.5
WAVE103_TARGET_MIN_MFU_PCT: float = 45.0
WAVE103_MAX_COMPILE_WALL_S: float = 120.0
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
    if re.search(r"stablehlo\.maximum[^\n]*0\.0+e\+00", hlo_text):
        hits.append("stablehlo.maximum_zero_relu")
    trunk_logs = len(re.findall(r"\bstablehlo\.log\b", trunk_hlo_text)) if trunk_hlo_text else 0
    if trunk_logs > 0:
        hits.append(f"trunk_log({trunk_logs})")
    return {
        "op_purity_passed": len(hits) == 0,
        "forbidden_hlo_hits": hits,
        "ce_log_count": len(re.findall(r"\bstablehlo\.log\b", hlo_text)),
        "trunk_log_count": trunk_logs,
    }


def _collect_jaxpr_prims(jaxpr_obj: Any, found: set[str], has_complex: list[bool]) -> None:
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


def run_purity_and_int8_audit(cfg: Wave103JaxModelConfig, opt_cfg: Wave103JaxOptimConfig) -> dict[str, Any]:
    """Run StableHLO + jaxpr op-purity audit and `INT8_DELTA == 0.0` verification on small proxy."""
    if not HAS_JAX:
        return {"skipped_no_jax": True}
    sm_cfg = Wave103JaxModelConfig(
        d_c=64,
        n_heads=4,
        num_layers=8,
        max_seq_len=64,
        bipartite_mat_dim=0,
        ve_num_phases=16,
        num_ve_banks=3,
        bos_token_id=239,
        bfloat16_weights=False,
        remat_policy="none",
        attn_cfg=Wave103BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
        readout_cfg=Wave103JaxReadoutConfig(
            readout_mode=cfg.readout_cfg.readout_mode,
            d_model_ri=128,
            vocab_size=240,
            vocab_pad=256,
            chunk_tokens=32,
            enable_int8_ste=True,
            w_eff_transposed_layout=cfg.readout_cfg.w_eff_transposed_layout,
        ),
    )
    params = init_wave103_jax_params(sm_cfg, seed=DEFAULT_SEED)
    aux_state = init_wave103_aux_state(sm_cfg)
    opt_state, opt_meta = build_wave103_jax_train_state(params, sm_cfg, opt_cfg)
    step_fn = make_wave103_jax_train_step(sm_cfg, opt_cfg, opt_meta["buckets"], include_opt=True)

    rng = np.random.default_rng(DEFAULT_SEED)
    x_u = jnp.asarray(rng.integers(0, 238, (2, 2, 32), dtype=np.int32))
    y_u = jnp.asarray(rng.integers(0, 238, (2, 2, 32), dtype=np.int32))
    lr_m = jnp.array(1.0, dtype=jnp.float32)

    step_hlo = step_fn.lower(params, opt_state, x_u, y_u, lr_m, aux_state).as_text()
    trunk_hlo = jax.jit(lambda p, x: wave103_jax_forward_features(p, x, sm_cfg, aux_state=aux_state)).lower(params, x_u[0]).as_text()
    hlo_res = scan_stablehlo_and_jaxpr_purity(step_hlo, trunk_hlo)

    closed_trunk = jax.make_jaxpr(lambda p, x: wave103_jax_forward_features(p, x, sm_cfg, aux_state=aux_state))(params, x_u[0])
    found_prims: set[str] = set()
    has_complex = [False]
    _collect_jaxpr_prims(closed_trunk.jaxpr, found_prims, has_complex)

    # INT8_DELTA == 0.0 check across phase tables and (in full_rank) w_vocab
    exported = export_wave103_int8_tables(params, include_w_vocab=(sm_cfg.readout_cfg.readout_mode == "full_rank"))
    p_quant = quantize_w_vocab_int8_(load_wave103_int8_tables_(params, exported))
    loss_eval_quant = float(jax.device_get(wave103_jax_forward_loss(p_quant, x_u[0], y_u[0], sm_cfg, aux_state=aux_state, eval_mode=True)))

    p_corrupt = {
        **params,
        "read_in": {"fat_readin": {**params["read_in"]["fat_readin"], "phase_table": {"phase_fp32": jnp.zeros_like(params["read_in"]["fat_readin"]["phase_table"]["phase_fp32"])}}},
    }
    p_reloaded = load_wave103_int8_tables_(p_corrupt, exported)
    loss_eval_reloaded = float(jax.device_get(wave103_jax_forward_loss(p_reloaded, x_u[0], y_u[0], sm_cfg, aux_state=aux_state, eval_mode=True)))
    int8_delta = abs(loss_eval_quant - loss_eval_reloaded)

    return {
        **hlo_res,
        "jaxpr_forbidden_prims": sorted(found_prims),
        "jaxpr_has_complex64": bool(has_complex[0]),
        "int8_delta_max": int8_delta,
        "passed": bool(hlo_res["op_purity_passed"] and not found_prims and not has_complex[0] and int8_delta == 0.0),
    }


def run_pt_bridge_parity_check(tmp_dir: Path, cfg: Wave103JaxModelConfig) -> dict[str, Any]:
    """Verify `.pt` round-trip (`save_wave103_checkpoint_as_torch_pt` / `load_torch_pt_into_wave103_jax`)."""
    if not HAS_JAX:
        return {"skipped_no_jax": True}
    sm_cfg = Wave103JaxModelConfig(
        d_c=64,
        n_heads=4,
        num_layers=8,
        max_seq_len=64,
        bipartite_mat_dim=0,
        ve_num_phases=16,
        num_ve_banks=3,
        bos_token_id=239,
        bfloat16_weights=True,
        remat_policy="none",
        attn_cfg=Wave103BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
        readout_cfg=Wave103JaxReadoutConfig(
            readout_mode=cfg.readout_cfg.readout_mode,
            d_model_ri=128,
            vocab_size=240,
            vocab_pad=256,
            chunk_tokens=16,
        ),
    )
    params = init_wave103_jax_params(sm_cfg, seed=DEFAULT_SEED)
    aux_state = init_wave103_aux_state(sm_cfg)
    pt_path = tmp_dir / f"w103_bridge_{sm_cfg.readout_cfg.readout_mode}.pt"
    save_wave103_checkpoint_as_torch_pt(params, aux_state, sm_cfg, pt_path)
    reloaded_p, reloaded_aux, _, _ = load_torch_pt_into_wave103_jax(pt_path)

    rng = np.random.default_rng(DEFAULT_SEED + 7)
    x_np = rng.integers(0, 238, (2, 32), dtype=np.int32)
    y_np = rng.integers(0, 238, (2, 32), dtype=np.int32)
    x_np[:, 0] = 239
    l_before = float(jax.device_get(wave103_jax_forward_loss(params, jnp.asarray(x_np), jnp.asarray(y_np), sm_cfg, aux_state=aux_state, eval_mode=True)))
    l_after = float(jax.device_get(wave103_jax_forward_loss(reloaded_p, jnp.asarray(x_np), jnp.asarray(y_np), sm_cfg, aux_state=reloaded_aux, eval_mode=True)))
    diff = abs(l_before - l_after)
    return {"loss_before": l_before, "loss_after": l_after, "abs_diff": diff, "passed": bool(diff <= 1.0e-6)}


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
    limit_gb = float(WAVE103_TPU_V5E1_HBM_BYTES) / 1e9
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
    cfg: Wave103JaxModelConfig, opt_cfg: Wave103JaxOptimConfig, bench_spec: tuple[int, int, float, int, bool]
) -> dict[str, Any]:
    """Compile once and time steady-state `grad_accum` steps on live `v5e-1` (`<= 8` args)."""
    if not HAS_JAX:
        raise RuntimeError("Live MFU benchmark requires JAX.")
    micro_batch, seq_len, duration_s, warmup_steps, include_opt = bench_spec
    grad_accum = int(opt_cfg.grad_accum_steps)
    tok_per_step = grad_accum * micro_batch * seq_len
    params = init_wave103_jax_params(cfg, seed=DEFAULT_SEED)
    aux_state = init_wave103_aux_state(cfg)
    p_stats = count_wave103_parameter_breakdown(params, aux_state)
    flops = compute_wave103_jax_analytical_flops_per_token(cfg, seq_len, batch_tokens_per_step=tok_per_step)

    opt_state, opt_meta = build_wave103_jax_train_state(params, cfg, opt_cfg)
    step_fn = make_wave103_jax_train_step(cfg, opt_cfg, opt_meta["buckets"], include_opt=include_opt)
    batches = _build_synth_microbatches(grad_accum, micro_batch, seq_len, cfg.readout_cfg.vocab_size)
    lr_m = jnp.array(1.0, dtype=jnp.float32)

    xb0, yb0 = batches[0]
    t_c0 = time.perf_counter()
    compiled_step = step_fn.lower(params, opt_state, xb0, yb0, lr_m, aux_state).compile()
    mem_analysis = _extract_compiled_memory_analysis(compiled_step)
    last_loss = None
    for w_i in range(max(1, warmup_steps)):
        xb, yb = batches[w_i % len(batches)]
        params, opt_state, last_loss = compiled_step(params, opt_state, xb, yb, lr_m, aux_state)
    if last_loss is not None:
        last_loss.block_until_ready()
    compile_wall_s = time.perf_counter() - t_c0

    step_ms_samples: list[float] = []
    loss_samples: list[Any] = []
    steady_steps = 0
    t_s0 = time.perf_counter()
    deadline = t_s0 + float(duration_s)

    while True:
        xb, yb = batches[steady_steps % len(batches)]
        t_b0 = time.perf_counter()
        params, opt_state, last_loss = compiled_step(params, opt_state, xb, yb, lr_m, aux_state)
        last_loss.block_until_ready()
        t_b1 = time.perf_counter()
        step_ms_samples.append(1000.0 * (t_b1 - t_b0))
        loss_samples.append(last_loss)
        steady_steps += 1
        if t_b1 >= deadline:
            break

    steady_wall_s = time.perf_counter() - t_s0
    loss_vals = [float(v) for v in jax.device_get(jnp.stack(loss_samples))]
    nan_steps = sum(1 for v in loss_vals if not math.isfinite(v))
    final_loss_val = loss_vals[-1] if loss_vals else float("nan")

    steady_tokens = steady_steps * tok_per_step
    steady_tok_per_s = float(steady_tokens) / max(1.0e-9, steady_wall_s)
    achieved_tflops = (flops["model_flops_per_tok"] * steady_tok_per_s) / 1.0e12
    achieved_exec_tflops = (flops["executed_flops_per_tok"] * steady_tok_per_s) / 1.0e12
    model_mfu_pct = 100.0 * achieved_tflops / WAVE103_TPU_V5E1_BF16_TFLOPS
    exec_mfu_pct = 100.0 * achieved_exec_tflops / WAVE103_TPU_V5E1_BF16_TFLOPS
    persistent_hbm_gb, hbm_limit_gb = _query_jax_hbm_gb()
    compiled_temp_hbm_gb = (float(mem_analysis["temp_size_in_bytes"]) / 1e9) if mem_analysis else None
    compiled_total_hbm_gb = (
        float(max(0, mem_analysis["temp_size_in_bytes"] + mem_analysis["argument_size_in_bytes"] + mem_analysis["output_size_in_bytes"] - mem_analysis["alias_size_in_bytes"])) / 1e9
        if mem_analysis else None
    )
    hbm_candidates = [v for v in (persistent_hbm_gb, compiled_total_hbm_gb) if v is not None]
    peak_hbm_gb = max(hbm_candidates) if hbm_candidates else None
    step_ms_mean = statistics.fmean(step_ms_samples) if step_ms_samples else 0.0

    gate_pass = bool(
        model_mfu_pct >= WAVE103_TARGET_MIN_MFU_PCT
        and (peak_hbm_gb is None or peak_hbm_gb <= WAVE103_MAX_PEAK_HBM_GB)
        and compile_wall_s <= WAVE103_MAX_COMPILE_WALL_S
        and nan_steps == 0
    )
    return {
        "backend": "jax_pallas" if HAS_PALLAS_TPU else "jax_xla",
        "devices": [str(d) for d in jax.devices()],
        "include_opt": bool(include_opt),
        "readout_mode": cfg.readout_cfg.readout_mode,
        "vocab_pad": int(cfg.readout_cfg.vocab_pad),
        "head_adam_fp32_mv": bool(opt_cfg.head_adam_fp32_mv),
        "w_eff_transposed_layout": bool(cfg.readout_cfg.w_eff_transposed_layout),
        "use_pallas_readout": bool(cfg.readout_cfg.use_pallas_readout),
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
        "model_mfu_pct": round(model_mfu_pct, 3),
        "exec_mfu_pct": round(exec_mfu_pct, 3),
        "persistent_hbm_gb": round(persistent_hbm_gb, 4) if persistent_hbm_gb is not None else None,
        "compiled_temp_hbm_gb": round(compiled_temp_hbm_gb, 4) if compiled_temp_hbm_gb is not None else None,
        "compiled_total_hbm_gb": round(compiled_total_hbm_gb, 4) if compiled_total_hbm_gb is not None else None,
        "memory_analysis": mem_analysis,
        "peak_hbm_gb": round(peak_hbm_gb, 4) if peak_hbm_gb is not None else None,
        "hbm_limit_gb": round(hbm_limit_gb, 4),
        "nan_steps": int(nan_steps),
        "final_loss": final_loss_val,
        "phase0_gate_passed": gate_pass,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 103 Phase-0 JAX/Pallas MFU, HBM, & Purity Benchmark")
    p.add_argument("--arm", type=str, default="b0", choices=("b0", "b1", "b2"))
    p.add_argument("--d-c", type=int, default=1024)
    p.add_argument("--n-heads", type=int, default=16)
    p.add_argument("--vocab-pad", type=int, default=WAVE103_ALT_VOCAB_PAD)
    p.add_argument("--head-adam-dtype", type=str, default="fp32", choices=("fp32", "bf16"))
    p.add_argument("--w-eff-transposed", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--readout-chunk-tokens", type=int, default=WAVE103_READOUT_CHUNK_TOKENS)
    p.add_argument("--use-pallas-readout", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--remat-policy", type=str, default="checkpoint_name_dots_attn", choices=("checkpoint_name_dots_attn", "dots_with_no_batch_dims_saveable", "half_2", "none"))
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--duration-s", type=float, default=DEFAULT_BENCH_DURATION_S)
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--include-opt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-pallas", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--enable-int8-ste", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--check-purity", action="store_true")
    p.add_argument("--check-pt-parity", action="store_true")
    p.add_argument("--skip-bench", action="store_true")
    p.add_argument("--json-out", "--out-json", dest="json_out", type=str, default="")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    d_c = int(args.d_c)
    ro_mode = "cbow_subspace" if args.arm == "b2" else "full_rank"
    cfg = Wave103JaxModelConfig(
        d_c=d_c,
        n_heads=int(args.n_heads),
        num_layers=8,
        max_seq_len=max(2048, int(args.seq_len)),
        bfloat16_weights=True,
        remat_policy=str(args.remat_policy),
        attn_cfg=Wave103BornAttnConfig(window_size=256, use_pallas=bool(args.use_pallas)),
        readout_cfg=Wave103JaxReadoutConfig(
            readout_mode=ro_mode,
            d_model_ri=2 * d_c,
            vocab_size=min(WAVE103_VALID_VOCAB_SIZE, int(args.vocab_pad)),
            vocab_pad=int(args.vocab_pad),
            chunk_tokens=int(args.readout_chunk_tokens),
            enable_int8_ste=bool(args.enable_int8_ste),
            use_pallas_readout=bool(args.use_pallas_readout),
            w_eff_transposed_layout=bool(args.w_eff_transposed),
        ),
    )
    opt_cfg = Wave103JaxOptimConfig(
        grad_accum_steps=int(args.grad_accum),
        head_adam_fp32_mv=(str(args.head_adam_dtype) == "fp32"),
    )

    report: dict[str, Any] = {"arm": args.arm, "has_jax": HAS_JAX, "has_pallas_tpu": HAS_PALLAS_TPU, "config": asdict(cfg)}
    if args.check_purity:
        report["purity_audit"] = run_purity_and_int8_audit(cfg, opt_cfg)
    if args.check_pt_parity:
        report["pt_bridge_parity"] = run_pt_bridge_parity_check(REPO_ROOT / ".cache", cfg)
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
