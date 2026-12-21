#!/usr/bin/env python3
"""Wave 133 Autonomous Runner: Exact `0.225` Strat-HT EF Walsh-CPLM (`H1`), Slim `Aux Ket-Flow S=0` (`H2`), & Auto-Branch (`H3`).

When to Use This Script:
- Runs Wave 133 (`EXPERIMENT_PLAN_152.md`) autonomously on a single `v6e-1` session starting from
  auto-selected `W132_BASE = Arm G2` (`8L x 768`, `3.421916` baseline / `3.398467` carry_kv):
  1. **1-Step TPU Pre-Flight HBM Guardrail (`<= 29.0 GiB`)**: Probes `H1 (3H + Walsh)` and `H2 (Ket-Flow)` at
     peak-HBM bucket `(mb=2, T=2048, ga=16)`. Automatically falls back `H1` to `2H (1,2) + Walsh` if `> 29.0 GiB`.
  2. **Arm H1 (`w133_h1_walsh_cplm`)**: `3H (1,2,3)` (or `2H` fallback) + dedicated `128`-D `GF(2)` Walsh exact-ID
     head + Walsh token-level purity `kappa_tok`, budgeted to exact `0.2250` Strat-HT EF (`654M` / `657M` tok).
  3. **Arm H2 (`w133_h2_ketflow_mtp`)**: 1-var slim Gate-G4 `Aux Ket-Flow S=0` (`d_flow=512`, `AdamW`, `tau < 0.65`,
     `enable_mtp=False`), budgeted to exact `0.2250` Strat-HT EF (`666M` tok).
  4. **Arm H3 (`w133_h3_auto_branch`)**:
     - Branch A (`H1 + H2` stacked) if `H1 <= W132_BASE - 5.0m` AND `H2 <= W132_BASE - 4.0m` Official `10.49M` `baseline`.
     - Branch B (`Lean-MLP 1536r` on best of `{W132_BASE, H1, H2}`) otherwise (`~785M-792M` tok @ exact `0.2250` Strat-HT EF).
- Enforces hard overnight safety cap (`max 3 arms`, `max 4.0h` wall-clock).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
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

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX  # noqa: E402

if HAS_JAX:
    import jax
    import jax.numpy as jnp

    _ = jax.devices()
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
    format_intent_header_block,
)
from qdlblocks.benchmarks.qubit_ensemble_eval import DEFAULT_SHARD0_VAL_TOKENS  # noqa: E402
from qdlblocks.benchmarks.speedrun_adapters import DEFAULT_FINEWEB_VAL_PATH, load_rep64k_or_synthetic_pack  # noqa: E402
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import W83C_MIN_VAL_SHARD_BYTES, _download_single_fineweb_shard  # noqa: E402
from qdlblocks_jax.wave105_optax_muon import compute_token_beta_mult  # noqa: E402
from qdlblocks_jax.wave107_riemannian_stiefel_muon import compute_manifold_orthogonality_errors  # noqa: E402
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import (  # noqa: E402
    WAVE108_PREFETCH_QUEUE_DEPTH,
    AsyncDeviceBatchPrefetcher,
)
from qdlblocks_jax.wave109_optax_muon import (  # noqa: E402
    WAVE109_EMA_HORIZON_TOKENS,
    Wave109AsyncManifoldCPUEmaOffloader,
    Wave109JaxOptimConfig,
)
from qdlblocks_jax.wave109_pallas_model import count_wave109_parameter_breakdown  # noqa: E402
from qdlblocks_jax.wave109_schedules import (  # noqa: E402
    Wave109ScheduleConfig,
    ensure_wave109_fineweb_shards_cached,
    evict_stale_compiled_buckets,
    parse_window_stages,
    resolve_wave109_window_stage,
    run_step0_zero_peek_eval,
)
from qdlblocks_jax.wave116_schedules import (  # noqa: E402
    Wave116ScheduleConfig,
    compute_wave116_lr_mult,
    parse_wave116_batch_stages,
    resolve_wave116_step_bucket,
)
from qdlblocks_jax.wave126_fast_sparse_model import retract_wave126_real_stiefel_ema  # noqa: E402
from qdlblocks_jax.wave128_sampled_readout_and_eval import (  # noqa: E402
    EOSBestFitMultiShardStreamer,
    evaluate_wave128_official_10m_tpu,
)
from qdlblocks_jax.wave128_speedrun_model import (  # noqa: E402
    init_wave128_sparse_table,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import (  # noqa: E402
    WAVE129_STAGE1_ARMS,
    probe_wave129_sparse_table_rms,
)
from qdlblocks_jax.wave130_anvil2_and_calibration import (  # noqa: E402
    WAVE130_TAIL_EMA_START_TAU,
    Wave130Anvil2Spec,
    Wave130CalibSpec,
)
from qdlblocks_jax.wave131_cplm_and_stratified_ht import (  # noqa: E402
    WAVE131_COPY_DIM,
    WAVE131_SAMPLED_K,
    build_gpt2_case_canonical_lut,
)
from qdlblocks_jax.wave132_768w_kraus_bath import (  # noqa: E402
    WAVE132_DEFAULT_D_C,
    WAVE132_DEFAULT_FULL_VOCAB_TAU,
    WAVE132_DEFAULT_MLP_REAL_DIM,
    WAVE132_DEFAULT_N_HEADS,
    WAVE132_DEFAULT_SPARSE_ROWS,
)
from qdlblocks_jax.wave133_eval_and_autopsy import (  # noqa: E402
    make_wave133_tpu_eval_fns,
    run_wave133_5bucket_and_walsh_autopsy,
)
from qdlblocks_jax.wave133_walsh_cplm_and_ketflow import (  # noqa: E402
    WAVE133_KETFLOW_DIM,
    WAVE133_KETFLOW_STOP_TAU,
    WAVE133_KETFLOW_WEIGHT,
    Wave133VariantSpec,
    build_gf2_walsh128_codebook_np,
    build_wave133_jax_train_state,
    compute_wave133_exact_strat_ht_flops_per_token,
    init_wave133_jax_params,
    make_wave133_jax_train_step,
    prepare_wave133_step_weights,
)
from scripts.run_wave103_jax_pallas_scaling import REP64K_CANONICAL_SEQ_LEN  # noqa: E402
from scripts.run_wave106_jax_scaling import _sample_micro_batch_np  # noqa: E402
from scripts.run_wave109_scaling import (  # noqa: E402
    WAVE109_DEFAULT_SEED,
    WAVE109_TPU_V5E1_BF16_TFLOPS,
    WAVE109_TPU_V6E1_BF16_TFLOPS,
)
from scripts.run_wave110_v6e1_ablations import WAVE110_DEFAULT_WINDOW_STAGES  # noqa: E402
from scripts.run_wave128_speedrun import (  # noqa: E402
    WAVE128_DEFAULT_BATCH_STAGES,
    WAVE128_DEFAULT_BLOCK_K,
    WAVE128_DEFAULT_BLOCK_Q,
    WAVE128_DEFAULT_MIN_LR_RATIO,
    WAVE128_DEFAULT_MTP_WEIGHT,
    WAVE128_DEFAULT_MUON_WD,
    _build_w128_cfg,
    _pack_w128_step_scalars,
)
from scripts.run_wave130_anvil2_and_calib import WAVE130_TAIL_EMA_UPDATE_TOKENS  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_152.md Section 3
# ==============================================================================
WAVE133_TARGET_STRAT_HT_EF: float = 0.2250
WAVE133_PREFLIGHT_MAX_HBM_GIB: float = 29.0
WAVE133_MAX_WALL_HOURS: float = 4.0
WAVE133_H1_PROMOTE_MARGIN_NATS: float = 0.005
WAVE133_H2_PROMOTE_MARGIN_NATS: float = 0.004
WAVE133_LEAN_MLP_DIM: int = 1536
WAVE133_W132_BASE_CE: float = 3.421916
WAVE133_W132_BASE_LAYERS: int = 8
WAVE133_COOLDOWN_FRAC: float = 0.65
WAVE133_SPARSE_WD: float = 0.001
WAVE133_VALID_MODES: tuple[str, ...] = ("preflight", "arms", "single")
WAVE133_VALID_ARMS: tuple[str, ...] = ("H1", "H2", "H3A", "H3B")


@dataclass(frozen=True)
class Wave133ArmPlan:
    """Declarative specification for one Wave 133 arm (`8` fields <= 8, Rule 2)."""

    arm_id: str
    run_key: str
    num_layers: int
    mlp_real_dim: int
    target_tokens: int
    num_shards: int
    mtp_weight: float
    branch_note: str


def _make_w133_ns(plan: Wave133ArmPlan, json_out: Path, args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        run_key=plan.run_key, wave_id="W133", plan_id="EXPERIMENT_PLAN_152",
        num_layers=int(plan.num_layers), d_c=WAVE132_DEFAULT_D_C, n_heads=WAVE132_DEFAULT_N_HEADS, mlp_expansion=3.0,
        attn_real_dim=512, attn_complex_heads=4, mlp_real_dim=int(plan.mlp_real_dim),
        block_q=WAVE128_DEFAULT_BLOCK_Q, block_k=WAVE128_DEFAULT_BLOCK_K,
        vac_scale=0.005, mlp_qt_mode="qt3_all_int8", mtp_skip_tau=0.35,
        readout_kind="flat_homodyne", sampled_neg_k=WAVE131_SAMPLED_K, full_vocab_tau=WAVE132_DEFAULT_FULL_VOCAB_TAU,
        packing_mode="eos_best_fit", sparse_rows=int(args.sparse_rows),
        sparse_lr=0.15, sparse_out_lambda_init=0.05, num_ve_banks=8, rope_base=4096.0,
        window_stages=WAVE110_DEFAULT_WINDOW_STAGES, mtp_weight=float(plan.mtp_weight),
        muon_lr=0.015, adam_lr=0.00045, muon_wd=WAVE128_DEFAULT_MUON_WD,
        wsd_cooldown_frac=WAVE133_COOLDOWN_FRAC, min_lr_ratio=WAVE128_DEFAULT_MIN_LR_RATIO,
        decay_shape="linear", lr_scale_mode="coupled", batch_stages=WAVE128_DEFAULT_BATCH_STAGES,
        emeans_refresh_tau=0.0, base_micro_batch=2, target_tokens=int(plan.target_tokens),
        num_shards=int(plan.num_shards), eval_every_tokens=100_000_000,
        save_every_tokens=0, resume_ckpt=None, log_every=int(args.log_every), smoke_steps=int(args.smoke_steps),
        ckpt_dir=Path("/tmp/w133_ckpts"), json_out=json_out,
    )


def solve_wave133_iso_ef_tokens(
    num_layers: int,
    mlp_real_dim: int,
    var_spec: Wave133VariantSpec,
    target_ef: float = WAVE133_TARGET_STRAT_HT_EF,
) -> tuple[int, int, float]:
    """Solve `(target_tokens, num_shards, exact_flops_per_tok)` hitting exact `target_ef` Strat-HT EF (`4` args)."""
    dummy_plan = Wave133ArmPlan("SOLVE", "solve", int(num_layers), int(mlp_real_dim), 650_000_000, 9, 0.0 if var_spec.enable_ketflow else WAVE128_DEFAULT_MTP_WEIGHT, "")
    dummy_args = argparse.Namespace(sparse_rows=WAVE132_DEFAULT_SPARSE_ROWS, log_every=200, smoke_steps=0)
    cfg = _build_w128_cfg(_make_w133_ns(dummy_plan, Path("/tmp/solve.json"), dummy_args), (False, 2, 2048, 512, "1:1"), dummy_plan.mtp_weight)
    f_info = compute_wave133_exact_strat_ht_flops_per_token(cfg, var_spec, 2048, 65_536)
    f_tok = float(f_info["exact_strat_ht_flops_per_tok"])
    toks = int(round((float(target_ef) * 1.0e18 / f_tok) / 1_000_000.0)) * 1_000_000
    # Guarantee 0 epoch overlap with >= 100M headroom: 9 shards = 900M tokens
    n_shards = max(9, int(math.ceil((float(toks) + 80_000_000.0) / 100_000_000.0)))
    return toks, n_shards, f_tok


def resolve_wave133_arm_configs(
    arm_id: str,
    h1_heads: int = 3,
    base_layers: int = WAVE133_W132_BASE_LAYERS,
) -> tuple[Wave133ArmPlan, Wave130Anvil2Spec, Wave130CalibSpec, Wave133VariantSpec]:
    """Resolve `(arm_plan, anvil_spec, calib_spec, var_spec)` for `H1`, `H2`, `H3A`, or `H3B` (`3` args)."""
    aid = str(arm_id).upper()
    anv = Wave130Anvil2Spec(muon_variant="anvil2")
    cal = Wave130CalibSpec(
        sparse_bypass_mode="x0_only", sparse_per_hit_wd=WAVE133_SPARSE_WD,
        born_floor_mult=1.0, sparse_min_mult=0.0, ema_start_tau=WAVE130_TAIL_EMA_START_TAU,
    )
    if aid == "H1":
        var = Wave133VariantSpec(cplm_num_heads=int(h1_heads), enable_walsh_head=True, enable_walsh_purity=True, enable_ketflow=False)
        toks, n_sh, _ = solve_wave133_iso_ef_tokens(base_layers, WAVE132_DEFAULT_MLP_REAL_DIM, var)
        plan = Wave133ArmPlan("H1", "w133_h1_walsh_cplm", base_layers, WAVE132_DEFAULT_MLP_REAL_DIM, toks, n_sh, WAVE128_DEFAULT_MTP_WEIGHT, f"{h1_heads}H+Walsh+Purity")
    elif aid == "H2":
        var = Wave133VariantSpec(cplm_num_heads=2, enable_walsh_head=False, enable_walsh_purity=False, enable_ketflow=True, ketflow_dim=WAVE133_KETFLOW_DIM, ketflow_weight=WAVE133_KETFLOW_WEIGHT, ketflow_stop_tau=WAVE133_KETFLOW_STOP_TAU)
        toks, n_sh, _ = solve_wave133_iso_ef_tokens(base_layers, WAVE132_DEFAULT_MLP_REAL_DIM, var)
        plan = Wave133ArmPlan("H2", "w133_h2_ketflow_mtp", base_layers, WAVE132_DEFAULT_MLP_REAL_DIM, toks, n_sh, 0.0, "KetFlow_S0_d512_noMTP")
    elif aid == "H3A":
        var = Wave133VariantSpec(cplm_num_heads=int(h1_heads), enable_walsh_head=True, enable_walsh_purity=True, enable_ketflow=True, ketflow_dim=WAVE133_KETFLOW_DIM, ketflow_weight=WAVE133_KETFLOW_WEIGHT, ketflow_stop_tau=WAVE133_KETFLOW_STOP_TAU)
        toks, n_sh, _ = solve_wave133_iso_ef_tokens(base_layers, WAVE132_DEFAULT_MLP_REAL_DIM, var)
        plan = Wave133ArmPlan("H3", "w133_h3_auto_branch", base_layers, WAVE132_DEFAULT_MLP_REAL_DIM, toks, n_sh, 0.0, f"BranchA_Stack_H1({h1_heads}H)+H2")
    elif aid == "H3B":
        var = Wave133VariantSpec(cplm_num_heads=2, enable_walsh_head=False, enable_walsh_purity=False, enable_ketflow=False)
        toks, n_sh, _ = solve_wave133_iso_ef_tokens(base_layers, WAVE133_LEAN_MLP_DIM, var)
        plan = Wave133ArmPlan("H3", "w133_h3_auto_branch", base_layers, WAVE133_LEAN_MLP_DIM, toks, n_sh, WAVE128_DEFAULT_MTP_WEIGHT, "BranchB_LeanMLP1536_W132Base")
    else:
        raise ValueError(f"Unsupported arm_id={arm_id!r}; expected {WAVE133_VALID_ARMS}")
    return plan, anv, cal, var


def resolve_wave133_auto_h3(
    h1_res: dict[str, Any] | None,
    h2_res: dict[str, Any] | None,
    h1_heads: int,
    base_ce: float = WAVE133_W132_BASE_CE,
    base_layers: int = WAVE133_W132_BASE_LAYERS,
) -> tuple[Wave133ArmPlan, Wave130Anvil2Spec, Wave130CalibSpec, Wave133VariantSpec]:
    """Select Branch A (`H1+H2` stack) vs Branch B (`Lean-MLP 1536r` on best of `{W132_BASE, H1, H2}`) (`5` args)."""
    h1_ce = float(h1_res["official_10m_baseline"]["ce"]) if (h1_res and h1_res.get("official_10m_baseline")) else 99.0
    h2_ce = float(h2_res["official_10m_baseline"]["ce"]) if (h2_res and h2_res.get("official_10m_baseline")) else 99.0
    if (h1_ce <= base_ce - WAVE133_H1_PROMOTE_MARGIN_NATS) and (h2_ce <= base_ce - WAVE133_H2_PROMOTE_MARGIN_NATS):
        return resolve_wave133_arm_configs("H3A", h1_heads=h1_heads, base_layers=base_layers)

    # Branch B: pick best Official 10.49M baseline in {W132_BASE, H1, H2} and shrink mlp_real_dim -> 1536r
    _, anv, cal, _ = resolve_wave133_arm_configs("H3B", h1_heads=h1_heads, base_layers=base_layers)
    best_src = min((("W132_BASE", base_ce), ("H1", h1_ce), ("H2", h2_ce)), key=lambda kv: kv[1])[0]
    if best_src == "H1":
        var = Wave133VariantSpec(cplm_num_heads=int(h1_heads), enable_walsh_head=True, enable_walsh_purity=True, enable_ketflow=False)
        mtp_w, note = WAVE128_DEFAULT_MTP_WEIGHT, f"BranchB_LeanMLP1536_on_H1({h1_heads}H)"
    elif best_src == "H2":
        var = Wave133VariantSpec(cplm_num_heads=2, enable_walsh_head=False, enable_walsh_purity=False, enable_ketflow=True)
        mtp_w, note = 0.0, "BranchB_LeanMLP1536_on_H2(KetFlow)"
    else:
        var = Wave133VariantSpec(cplm_num_heads=2, enable_walsh_head=False, enable_walsh_purity=False, enable_ketflow=False)
        mtp_w, note = WAVE128_DEFAULT_MTP_WEIGHT, "BranchB_LeanMLP1536_on_W132Base"
    toks, n_sh, _ = solve_wave133_iso_ef_tokens(base_layers, WAVE133_LEAN_MLP_DIM, var)
    plan = Wave133ArmPlan("H3", "w133_h3_auto_branch", base_layers, WAVE133_LEAN_MLP_DIM, toks, n_sh, mtp_w, note)
    return plan, anv, cal, var


def _eval_rep64k_w133_jax(
    params: dict[str, Any], sparse_table: Any, base_fn: Any, cfg_specs: tuple[Any, Wave130CalibSpec], eval_pack: tuple[Any, Any]
) -> dict[str, float]:
    """Evaluate exact blended Rep64K CE & Top-1 reusing compiled `baseline_fn` (`5` args)."""
    cfg, calib_spec = cfg_specs
    hw = prepare_wave133_step_weights(params, None, cfg, calib_spec, eval_mode=True)
    x_np, y_np = np.asarray(eval_pack[0], dtype=np.int32), np.asarray(eval_pack[1], dtype=np.int32)
    nll_s, hit_s, tok_s = 0.0, 0, 0
    for off in range(0, int(x_np.shape[0]), 4):
        xb, yb = jnp.asarray(x_np[off : off + 4]), jnp.asarray(y_np[off : off + 4])
        nc, hc = base_fn(hw, sparse_table, None, xb, yb)
        nll_s += float(nc)
        hit_s += int(hc)
        tok_s += int(xb.shape[0]) * int(xb.shape[1])
    ce = nll_s / float(max(1, tok_s))
    return {"val_ce": ce, "val_ppl": float(pow(math.e, min(20.0, ce))), "val_top1": 100.0 * float(hit_s) / float(max(1, tok_s))}


def run_wave133_preflight_probe(
    plan: Wave133ArmPlan,
    specs: tuple[Wave130Anvil2Spec, Wave130CalibSpec, Wave133VariantSpec],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run 1-step TPU Peak-HBM guardrail probe at heaviest bucket `(mb=2, T=2048, ga=16, full_vocab)` (`3` args)."""
    anvil_spec, calib_spec, var_spec = specs
    ns = _make_w133_ns(plan, args.out_dir / f"{plan.run_key}_preflight.json", args)
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    cfg = _build_w128_cfg(ns, (False, 2, 2048, 512, "1:1"), float(ns.mtp_weight))
    b109 = unwrap_w128_to_w109_cfg(cfg)
    case_lut_np, _ = build_gpt2_case_canonical_lut(int(b109.readout_cfg.vocab_pad), int(b109.readout_cfg.vocab_size))
    wh_np = build_gf2_walsh128_codebook_np(int(b109.readout_cfg.vocab_pad)) if (var_spec.enable_walsh_head or var_spec.enable_walsh_purity) else None
    case_dev = jnp.asarray(case_lut_np, dtype=jnp.int32)
    wh_dev = jnp.asarray(wh_np, dtype=jnp.bfloat16) if wh_np is not None else None

    params = init_wave133_jax_params(cfg, var_spec, seed=WAVE109_DEFAULT_SEED)
    sparse_table = init_wave128_sparse_table(cfg)
    opt_state, opt_meta = build_wave133_jax_train_state(params, cfg, lr_spec, anvil_spec, calib_spec, muon_wd=float(ns.muon_wd))
    step_fn = make_wave133_jax_train_step(cfg, calib_spec, var_spec, opt_meta, step_flags=(False, False, bool(var_spec.enable_ketflow)))
    rng = np.random.default_rng(133)
    x_m = jnp.asarray(rng.integers(0, int(b109.readout_cfg.vocab_size), (16, 2, 2048), dtype=jnp.int32))
    y_m = jnp.asarray(rng.integers(0, int(b109.readout_cfg.vocab_size), (16, 2, 2048), dtype=jnp.int32))
    sched = (jnp.array(0.5, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.0, 0.5], dtype=jnp.float32), jax.random.PRNGKey(133))
    t0 = time.perf_counter()
    params, sparse_table, opt_state, (loss_arr, _, _, _, _, cos_arr) = step_fn(params, sparse_table, opt_state, (x_m, y_m), sched, (case_dev, wh_dev))
    jax.block_until_ready(loss_arr)
    peak_hbm = float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / float(1024 ** 3)
    ok_hbm = (peak_hbm <= WAVE133_PREFLIGHT_MAX_HBM_GIB) and np.isfinite(float(loss_arr)) and (int(opt_state["skipped_steps"]) == 0)
    out = {
        "arm_id": plan.arm_id, "branch_note": plan.branch_note, "cplm_num_heads": int(var_spec.cplm_num_heads),
        "peak_hbm_gib": round(peak_hbm, 3), "loss": round(float(loss_arr), 4), "kf_cos": round(float(cos_arr), 4),
        "compile_and_step_s": round(time.perf_counter() - t0, 1), "pass": bool(ok_hbm),
    }
    del params, sparse_table, opt_state, step_fn, x_m, y_m, case_dev, wh_dev
    gc.collect()
    if HAS_JAX:
        jax.clear_caches()
    print(f"[W133 Preflight] {plan.arm_id} ({plan.branch_note}) hbm={peak_hbm:.2f}GiB loss={out['loss']} pass={ok_hbm}", flush=True)
    return out


def run_wave133_arm(
    plan: Wave133ArmPlan,
    specs: tuple[Wave130Anvil2Spec, Wave130CalibSpec, Wave133VariantSpec],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Execute one Wave 133 arm with exact Strat-HT EF, 5-bucket/Walsh autopsy, & Official `10.49M` certs (`3` args)."""
    anvil_spec, calib_spec, var_spec = specs
    ns = _make_w133_ns(plan, args.out_dir / f"{plan.run_key}.json", args)
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    dk = str(jax.devices()[0].device_kind).lower() if HAS_JAX else "cpu"
    peak_tf = WAVE109_TPU_V6E1_BF16_TFLOPS if ("v6" in dk or "trillium" in dk) else WAVE109_TPU_V5E1_BF16_TFLOPS

    sched_cfg = Wave109ScheduleConfig(
        schedule_mode="wsd_ramp", batch_schedule_mode="wsd_ramp", wsd_cooldown_frac=float(ns.wsd_cooldown_frac),
        min_lr_ratio=float(ns.min_lr_ratio), base_batch_tokens=65_536, base_micro_batch=int(ns.base_micro_batch),
        lr_scale_mode="coupled", window_stages=parse_window_stages(ns.window_stages),
    )
    w116_cfg = Wave116ScheduleConfig(
        base=sched_cfg, decay_shape="linear", lr_scale_mode="coupled",
        batch_stages=parse_wave116_batch_stages(str(ns.batch_stages)),
    )
    init_win, init_pat = resolve_wave109_window_stage(0.0, sched_cfg, 256, "3:1")
    w128_eval = _build_w128_cfg(ns, (False, 2, 2048, init_win, init_pat), float(ns.mtp_weight))
    w109_eval = unwrap_w128_to_w109_cfg(w128_eval)
    beta_opt_ref = Wave109JaxOptimConfig(muon_lr=float(lr_spec.muon_lr))

    case_lut_np, n_case_mapped = build_gpt2_case_canonical_lut(int(w109_eval.readout_cfg.vocab_pad), int(w109_eval.readout_cfg.vocab_size))
    wh_np = build_gf2_walsh128_codebook_np(int(w109_eval.readout_cfg.vocab_pad)) if (var_spec.enable_walsh_head or var_spec.enable_walsh_purity) else None
    case_dev = jnp.asarray(case_lut_np, dtype=jnp.int32) if HAS_JAX else None
    wh_dev = jnp.asarray(wh_np, dtype=jnp.bfloat16) if (wh_np is not None and HAS_JAX) else None

    params = init_wave133_jax_params(w128_eval, var_spec, seed=WAVE109_DEFAULT_SEED)
    sparse_table = init_wave128_sparse_table(w128_eval)
    p_info = count_wave109_parameter_breakdown(params, None)
    sp_params = int(w128_eval.sparse_rows) * 2 * int(ns.d_c)
    opt_state, opt_meta = build_wave133_jax_train_state(params, w128_eval, lr_spec, anvil_spec, calib_spec, muon_wd=float(ns.muon_wd))

    ema_start_tok = int(round(float(calib_spec.ema_start_tau) * float(ns.target_tokens)))
    ema_off = Wave109AsyncManifoldCPUEmaOffloader(horizon_tokens=WAVE109_EMA_HORIZON_TOKENS, async_enabled=True)
    tail_ema_seeded = False

    if (not DEFAULT_FINEWEB_VAL_PATH.exists()) or DEFAULT_FINEWEB_VAL_PATH.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    eval_pack = load_rep64k_or_synthetic_pack(REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=w109_eval.readout_cfg.vocab_size, val_shard_path=DEFAULT_FINEWEB_VAL_PATH)
    fin_win, fin_pat = resolve_wave109_window_stage(1.0, sched_cfg, 256, "3:1")
    fin_c = _build_w128_cfg(ns, (False, 2, 2048, fin_win, fin_pat), 0.0)
    base_eval_fn, carry_eval_fn, init_carry_fn = make_wave133_tpu_eval_fns(fin_c, calib_spec, var_spec, (case_lut_np, wh_np))
    step0_metrics = run_step0_zero_peek_eval(lambda: _eval_rep64k_w133_jax(params, sparse_table, base_eval_fn, (fin_c, calib_spec), eval_pack))

    shard_paths = ensure_wave109_fineweb_shards_cached(max_shards=int(ns.num_shards))
    streamer = EOSBestFitMultiShardStreamer(shard_paths=shard_paths)

    intent = ExperimentIntentSpec(
        run_key=ns.run_key, wave_id="W133", plan_id="EXPERIMENT_PLAN_152", task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 133 {plan.arm_id} ({plan.branch_note}): {plan.num_layers}Lx768 mlp={plan.mlp_real_dim}r {plan.target_tokens/1e6:.0f}M tok @ exact 0.225 Strat-HT EF",
        architecture_summary=f"Wave133[{plan.num_layers}L,768w,mlp={plan.mlp_real_dim}r,{plan.branch_note}]",
        hardware_budget=f"{dk} ({peak_tf:.0f} TF)", batch_size=32, seq_len=2048,
        total_steps=max(1, int(ns.target_tokens) // 32_768), target_tokens_M=round(float(ns.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"] + sp_params) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=int(ns.d_c), num_layers=int(plan.num_layers), schedule="w133_linear_cd65_tau85",
    )
    logger = StandardizedExperimentLogger(intent)
    print(format_intent_header_block(intent), end="", flush=True)
    logger.log_eval(0, {**step0_metrics, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek_verified": True})

    compiled_cache: dict[tuple[Any, ...], Any] = {}
    prefetcher: AsyncDeviceBatchPrefetcher | None = None
    active_shape: tuple[int, int, int] | None = None
    step, tokens_seen, steps_ran = 0, 0, 0
    next_ema_tok = max(ema_start_tok, WAVE130_TAIL_EMA_UPDATE_TOKENS)
    next_eval_tok = int(ns.eval_every_tokens)
    eval_history, step_tps_window, grad_ratios, kf_cos_history, peak_hbm_gib = [], [], [], [], 0.0
    final_nz_frac = 0.0
    t_run_start = time.perf_counter()
    t_win_start, win_tokens, win_excl_s = t_run_start, 0, 0.0
    rng_key = jax.random.PRNGKey(WAVE109_DEFAULT_SEED + 133)

    try:
        while tokens_seen < int(ns.target_tokens) and (int(ns.smoke_steps) <= 0 or steps_ran < int(ns.smoke_steps)):
            prog = float(tokens_seen) / float(max(1, int(ns.target_tokens)))
            mb, seq_t, ga, lr_scales_5d = resolve_wave116_step_bucket(tokens_seen, int(ns.target_tokens), w116_cfg)
            win_cur, pat_cur = resolve_wave109_window_stage(prog, sched_cfg, 256, "3:1")
            enable_mtp = (float(ns.mtp_weight) > 0.0) and (prog < float(ns.mtp_skip_tau))
            use_samp = prog < float(ns.full_vocab_tau)
            enable_kf = bool(var_spec.enable_ketflow) and (prog < float(var_spec.ketflow_stop_tau))
            bkt_key, shp_key = (mb, seq_t, ga, win_cur, pat_cur, enable_mtp, use_samp, enable_kf), (mb, seq_t, ga)
            if active_shape != shp_key or prefetcher is None:
                if prefetcher is not None:
                    prefetcher.close()
                rem_s = max(4, (int(ns.target_tokens) - tokens_seen) // max(1, mb * seq_t * ga) + 8)
                prefetcher = AsyncDeviceBatchPrefetcher(lambda st, m, t, g: _sample_micro_batch_np(streamer, st, m, t, g), step, shp_key, rem_s, queue_depth=WAVE108_PREFETCH_QUEUE_DEPTH)
                active_shape = shp_key

            x_dev, y_dev, _ = prefetcher.next_batch()
            step_toks = mb * seq_t * ga
            lr_eff = compute_wave116_lr_mult(tokens_seen, int(ns.target_tokens), w116_cfg)
            beta_m = compute_token_beta_mult(tokens_seen, beta_opt_ref)  # type: ignore[arg-type]
            mtp_eff = float(ns.mtp_weight) if enable_mtp else 0.0

            did_compile = bkt_key not in compiled_cache
            if did_compile:
                t_c0 = time.perf_counter()
                evict_stale_compiled_buckets(compiled_cache, bkt_key)
                compiled_cache[bkt_key] = make_wave133_jax_train_step(
                    _build_w128_cfg(ns, (False, mb, seq_t, win_cur, pat_cur), float(ns.mtp_weight)),
                    calib_spec, var_spec, opt_meta, step_flags=(enable_mtp, use_samp, enable_kf),
                )

            step += 1
            steps_ran += 1
            rng_key, step_key = jax.random.split(rng_key)
            sched_args = (jnp.array(lr_eff, dtype=jnp.float32), jnp.asarray(lr_scales_5d, dtype=jnp.float32), jnp.asarray([beta_m, mtp_eff, lr_eff], dtype=jnp.float32), step_key)
            params, sparse_table, opt_state, (loss_arr, nz_arr, gn_es_arr, gn_bb_arr, gn_rat_arr, cos_arr) = compiled_cache[bkt_key](
                params, sparse_table, opt_state, (x_dev, y_dev), sched_args, (case_dev, wh_dev)
            )
            tokens_seen += step_toks
            if did_compile:
                jax.block_until_ready(loss_arr)
                win_excl_s += time.perf_counter() - t_c0
                peak_hbm_gib = max(peak_hbm_gib, float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / float(1024 ** 3))
                print(f"[W133 Compile] {ns.run_key} bkt={bkt_key} ({time.perf_counter()-t_c0:.1f}s) | hbm={peak_hbm_gib:.2f}GiB | loss={float(loss_arr):.4f}", flush=True)
            else:
                win_tokens += step_toks

            if (not tail_ema_seeded) and tokens_seen >= ema_start_tok:
                ema_off.update(params, tokens_seen=tokens_seen)
                tail_ema_seeded = True
                next_ema_tok = tokens_seen + WAVE130_TAIL_EMA_UPDATE_TOKENS
                print(f"[W133 Tail-EMA Seeded @ {tokens_seen/1e6:.2f}M] {ns.run_key} (tau={prog:.3f})", flush=True)
            elif tail_ema_seeded and (tokens_seen >= next_ema_tok or tokens_seen >= int(ns.target_tokens)):
                ema_off.update(params, tokens_seen=tokens_seen)
                while next_ema_tok <= tokens_seen:
                    next_ema_tok += WAVE130_TAIL_EMA_UPDATE_TOKENS

            if step % int(ns.log_every) == 0 or tokens_seen >= int(ns.target_tokens) or (int(ns.smoke_steps) > 0 and steps_ran == int(ns.smoke_steps)):
                loss_f, beta_eff, gam_m = _pack_w128_step_scalars(loss_arr, params, w109_eval)
                final_nz_frac, gn_es_f, gn_bb_f, gn_r_f, kf_c_f = float(nz_arr), float(gn_es_arr), float(gn_bb_arr), float(gn_rat_arr), float(cos_arr)
                grad_ratios.append({"step": step, "tokens_M": round(tokens_seen / 1.0e6, 2), "gn_embed_sparse": round(gn_es_f, 4), "gn_backbone": round(gn_bb_f, 4), "ratio": round(gn_r_f, 3)})
                if enable_kf:
                    kf_cos_history.append({"step": step, "tau": round(prog, 3), "cos_v": round(kf_c_f, 4)})
                now_t = time.perf_counter()
                tps_w = float(win_tokens) / max(1.0e-3, (now_t - t_win_start) - win_excl_s)
                step_tps_window.append(tps_w)
                if len(step_tps_window) > 16:
                    step_tps_window.pop(0)
                t_win_start, win_tokens, win_excl_s = now_t, 0, 0.0
                kf_s = f" kf_cos={kf_c_f:.3f}" if enable_kf else ""
                print(
                    f"step={step:5d} tok={tokens_seen:10d} B={step_toks//1024:3d}K tau={prog:.3f} lr_m={lr_eff:.4f} "
                    f"mtp={int(enable_mtp)} kf={int(enable_kf)} samp={int(use_samp)} nz={final_nz_frac:.3f} "
                    f"loss={loss_f:.4f}{kf_s} beta={beta_eff:.2f} gam={gam_m:.4f} tps={tps_w:.0f} skip={int(opt_state['skipped_steps'])}",
                    flush=True,
                )
                logger.log_step(step, loss_f, tps_w, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

            if tokens_seen >= next_eval_tok and tokens_seen < int(ns.target_tokens):
                t_e0 = time.perf_counter()
                ev = _eval_rep64k_w133_jax(params, sparse_table, base_eval_fn, (fin_c, calib_spec), eval_pack)
                sp_rms_e = probe_wave129_sparse_table_rms(sparse_table)
                win_excl_s += time.perf_counter() - t_e0
                eval_history.append({"step": step, "tokens_seen": tokens_seen, **ev, "table_rms": round(sp_rms_e, 6)})
                logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
                print(f"[W133 Eval @ step {step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} Top1={ev['val_top1']:.2f}% sp_rms={sp_rms_e:.5f}", flush=True)
                while next_eval_tok <= tokens_seen:
                    next_eval_tok += int(ns.eval_every_tokens)
    finally:
        if prefetcher is not None:
            prefetcher.close()

    train_wall_s = time.perf_counter() - t_run_start
    skipped_nan = int(opt_state["skipped_steps"])
    compiled_cache.clear()
    del opt_state
    gc.collect()
    if HAS_JAX:
        jax.clear_caches()

    if not tail_ema_seeded:
        ema_off.update(params, tokens_seen=tokens_seen)
    ema_off.wait_pending()
    ema_params = retract_wave126_real_stiefel_ema(ema_off.export_params())
    ema_off.close()
    final_sp_rms = probe_wave129_sparse_table_rms(sparse_table)
    raw_final = _eval_rep64k_w133_jax(params, sparse_table, base_eval_fn, (fin_c, calib_spec), eval_pack)
    ema_final = _eval_rep64k_w133_jax(ema_params, sparse_table, base_eval_fn, (fin_c, calib_spec), eval_pack)
    del params
    gc.collect()

    autopsy = run_wave133_5bucket_and_walsh_autopsy(ema_params, sparse_table, fin_c, (calib_spec, var_spec), eval_pack, (case_lut_np, wh_np))
    print(
        f"[W133 Autopsy] {ns.run_key} | CE={autopsy['val_ce_t1']:.4f} (vocab={autopsy['vocab_only_ce']:.4f}, CPLM={autopsy['cplm_ce_gain_mnats']:+.1f}m) "
        f"| Top1={autopsy['top1_pct']:.2f}% Top5-Top1={autopsy['top5_minus_top1_pct']:.2f}% R_PR={autopsy['hidden_r_pr']:.1f} "
        f"| g1/2/3/wh={autopsy['mean_g_1']:.3f}/{autopsy['mean_g_2']:.3f}/{autopsy['mean_g_3']:.3f}/{autopsy['mean_g_wh']:.3f} "
        f"kap={autopsy['mean_kappa_tok']:.3f} rho={autopsy['learned_rho']:.3f} wh_save={autopsy['wh_hit_nll_savings']:+.4f}",
        flush=True,
    )

    off_base, off_carry = None, None
    if int(args.smoke_steps) <= 0:
        hw_ema = prepare_wave133_step_weights(ema_params, None, fin_c, calib_spec, eval_mode=True)
        eval_st = (hw_ema, sparse_table, None)
        v_valid = int(w109_eval.readout_cfg.vocab_size)
        off_base = evaluate_wave128_official_10m_tpu(base_eval_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), 4, 2048), v_valid, "baseline")
        print(f"[W133 TPU Cert] {ns.run_key} Off10M[baseline]={off_base['ce']:.6f} (PPL={off_base['ppl']:.2f}, Top1={off_base['top1']:.2f}%, {off_base['tok_per_s']:.0f} tok/s)", flush=True)
        off_carry = evaluate_wave128_official_10m_tpu(carry_eval_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), 4, 2048), v_valid, "carry_kv", init_carry_fn)
        print(f"[W133 TPU Cert] {ns.run_key} Off10M[carry_kv]={off_carry['ce']:.6f} (PPL={off_carry['ppl']:.2f}, Top1={off_carry['top1']:.2f}%, {off_carry['tok_per_s']:.0f} tok/s)", flush=True)
        del hw_ema, eval_st

    steady_tps = float(np.median(step_tps_window[-8:])) if step_tps_window else 0.0
    f_info = compute_wave133_exact_strat_ht_flops_per_token(fin_c, var_spec, 2048, 65_536)
    f_exact = float(f_info["exact_strat_ht_flops_per_tok"])
    ef_exact = f_exact * float(tokens_seen) / 1.0e18
    mfu_pct = 100.0 * (steady_tps * f_exact / 1.0e12) / peak_tf
    rat_vals = [r["ratio"] for r in grad_ratios]
    gn_summary = {
        "median_ratio": round(float(np.median(rat_vals)), 3) if rat_vals else 0.0,
        "p90_ratio": round(float(np.percentile(rat_vals, 90)), 3) if rat_vals else 0.0,
        "max_ratio": round(float(max(rat_vals)), 3) if rat_vals else 0.0,
        "samples": grad_ratios[-12:],
    }
    logger.log_eval(step, {**ema_final, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k", "tok_per_s": steady_tps})
    res = {
        "run_key": ns.run_key, "arm_id": plan.arm_id, "wave": "W133", "device_kind": dk,
        "arm_plan": asdict(plan), "anvil_spec": asdict(anvil_spec), "calib_spec": asdict(calib_spec), "variant_spec": asdict(var_spec),
        "case_canon_mapped_tokens": int(n_case_mapped),
        "params_breakdown": {**p_info, "sparse_table_params": sp_params},
        "flops_breakdown": f_info, "exact_strat_ht_flops_per_tok": round(f_exact, 1), "exact_strat_ht_ef": round(ef_exact, 4),
        "tokens_seen": int(tokens_seen), "steps": int(step), "skipped_nan_steps": skipped_nan,
        "train_wall_s": round(train_wall_s, 2), "total_wall_s": round(time.perf_counter() - t_run_start, 2),
        "steady_tok_per_s": round(steady_tps, 2), "model_mfu_pct": round(mfu_pct, 3), "peak_hbm_gib": round(peak_hbm_gib, 3),
        "final_nonzero_upd_frac": round(final_nz_frac, 5), "final_sparse_table_rms": round(final_sp_rms, 6),
        "grad_norm_ratio_summary": gn_summary, "ketflow_cos_history": kf_cos_history[-24:],
        "iso_ema_final": compute_manifold_orthogonality_errors(ema_params),
        "rep64k_step0": step0_metrics, "rep64k_final_raw": raw_final, "rep64k_ema_final": ema_final,
        "calibration_autopsy": autopsy,
        "official_10m_baseline": off_base, "official_10m_carry_kv": off_carry,
        "corpus_coverage": streamer.corpus_coverage_stats(),
        "eval_history": eval_history, "completed": True, "run_state": "COMPLETED",
    }
    logger.finalize(extra_summary=res)
    ns.json_out.parent.mkdir(parents=True, exist_ok=True)
    ns.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    del sparse_table, ema_params, base_eval_fn, carry_eval_fn, case_dev, wh_dev
    gc.collect()
    if HAS_JAX:
        jax.clear_caches()
    print(f"[W133 DONE] {ns.run_key} ({plan.arm_id}) ema={ema_final['val_ce']:.4f} StratEF={ef_exact:.4f} wall={train_wall_s/60:.1f}m", flush=True)
    return res


def _run_preflight_suite(args: argparse.Namespace) -> tuple[int, bool, list[dict[str, Any]]]:
    """Run 1-step TPU Peak-HBM pre-flight for `H1` (with `3H -> 2H` auto-fallback) & `H2` (`1` arg)."""
    reports: list[dict[str, Any]] = []
    h1_heads = 3
    p_h1_3, anv, cal, v_h1_3 = resolve_wave133_arm_configs("H1", h1_heads=3)
    try:
        r1 = run_wave133_preflight_probe(p_h1_3, (anv, cal, v_h1_3), args)
    except Exception as exc:
        r1 = {"arm_id": "H1", "cplm_num_heads": 3, "pass": False, "error": str(exc)}
    reports.append(r1)
    h1_ok = bool(r1.get("pass", False))
    if not h1_ok:
        h1_heads = 2
        p_h1_2, anv, cal, v_h1_2 = resolve_wave133_arm_configs("H1", h1_heads=2)
        try:
            r1_fb = run_wave133_preflight_probe(p_h1_2, (anv, cal, v_h1_2), args)
        except Exception as exc:
            r1_fb = {"arm_id": "H1", "cplm_num_heads": 2, "pass": False, "error": str(exc)}
        reports.append(r1_fb)
        h1_ok = bool(r1_fb.get("pass", False))

    p_h2, anv2, cal2, v_h2 = resolve_wave133_arm_configs("H2")
    try:
        r2 = run_wave133_preflight_probe(p_h2, (anv2, cal2, v_h2), args)
    except Exception as exc:
        r2 = {"arm_id": "H2", "pass": False, "error": str(exc)}
    reports.append(r2)
    h2_ok = bool(r2.get("pass", False))
    (args.out_dir / "w133_preflight_summary.json").write_text(
        json.dumps({"h1_heads": h1_heads if h1_ok else 0, "h1_ok": h1_ok, "h2_ok": h2_ok, "probes": reports}, indent=2) + "\n",
        encoding="utf-8",
    )
    return (h1_heads if h1_ok else 0), h2_ok, reports


def main() -> None:
    """CLI entrypoint for Wave 133 autonomous pre-flight & `H1 -> H2 -> H3` execution (max 3 arms / 4.0h cap)."""
    ap = argparse.ArgumentParser(description="Wave 133 Walsh-CPLM + Aux Ket-Flow S=0 + Auto-H3 Runner")
    ap.add_argument("--mode", type=str, default="arms", choices=WAVE133_VALID_MODES)
    ap.add_argument("--arm", type=str, default="H1", choices=WAVE133_VALID_ARMS)
    ap.add_argument("--h1-heads", type=int, default=3)
    ap.add_argument("--sparse-rows", type=int, default=WAVE132_DEFAULT_SPARSE_ROWS)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--max-eval-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    ap.add_argument("--max-wall-hours", type=float, default=WAVE133_MAX_WALL_HOURS)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/w133_logs"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_sess = time.perf_counter()

    if args.mode == "preflight":
        _run_preflight_suite(args)
        return
    if args.mode == "single":
        plan, anv, cal, var = resolve_wave133_arm_configs(args.arm, h1_heads=int(args.h1_heads))
        res = run_wave133_arm(plan, (anv, cal, var), args)
        (args.out_dir / f"w133_single_{args.arm}_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return

    h1_heads, h2_ok, pf_reports = _run_preflight_suite(args)
    results: list[dict[str, Any]] = []
    h1_res, h2_res = None, None
    max_s = float(args.max_wall_hours) * 3600.0

    if h1_heads > 0 and (time.perf_counter() - t_sess) < (max_s - 3600.0):
        p1, a1, c1, v1 = resolve_wave133_arm_configs("H1", h1_heads=h1_heads)
        try:
            h1_res = run_wave133_arm(p1, (a1, c1, v1), args)
            results.append(h1_res)
        except Exception as exc:
            print(f"[W133 SKIP] Arm H1 failed cleanly: {exc}", flush=True)

    if h2_ok and (time.perf_counter() - t_sess) < (max_s - 3600.0):
        p2, a2, c2, v2 = resolve_wave133_arm_configs("H2")
        try:
            h2_res = run_wave133_arm(p2, (a2, c2, v2), args)
            results.append(h2_res)
        except Exception as exc:
            print(f"[W133 SKIP] Arm H2 failed cleanly: {exc}", flush=True)

    if (time.perf_counter() - t_sess) < (max_s - 3300.0):
        p3, a3, c3, v3 = resolve_wave133_auto_h3(h1_res, h2_res, max(2, h1_heads))
        print(f"[W133 Auto-H3 Selected] {p3.branch_note} ({p3.num_layers}L, mlp={p3.mlp_real_dim}r, {p3.target_tokens/1e6:.0f}M tok)", flush=True)
        try:
            h3_res = run_wave133_arm(p3, (a3, c3, v3), args)
            results.append(h3_res)
        except Exception as exc:
            print(f"[W133 SKIP] Arm H3 failed cleanly: {exc}", flush=True)

    (args.out_dir / "w133_arms_summary.json").write_text(
        json.dumps({"mode": "arms", "preflight": pf_reports, "arms": [r["run_key"] for r in results], "results": results}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
