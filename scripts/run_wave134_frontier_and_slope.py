#!/usr/bin/env python3
"""Wave 134 Autonomous Runner: `4H (0,1,2,3) + Walsh`, `tau_full=0.92`, `sparse_min_mult=0.30`, `8L×512+20M`, & `4×` Row Slope.

When to Use This Script:
- Runs Wave 134 (`EXPERIMENT_PLAN_153.md`) autonomously on a single `v6e-1` session (`<= 4.0h` wall-clock cap):
  1. **1-Step TPU Pre-Flight HBM Guardrail (`<= 29.0 GiB`)**: Probes `I1` (`8L×768, 13.3M×768, 4H+Walsh`, falling back
     to `3H (0,1,2) + Walsh` ONLY if `> 29.0 GiB`) and `I2` (`8L×512, 20M×512, 4H+Walsh`).
  2. **Arm I1 (`w134_i1_h3_4h_sched_fix`)**: `Arm H3` (`8L×768, mlp=1536r, 13.3M×768`) + `4H (0,1,2,3)+Walsh` +
     `tau_full=0.92` + `sparse_min_mult=0.30` @ exact `0.2250` Strat-HT EF (`~828M` tok, `10` shards) + per-component FLOP audit.
  3. **Arm I2 (`w134_i2_8l512_20m`)**: Width-floor `8L×512` (`d_c=256, n_heads=4, H=4×128r, mlp=1536r`) + `20M×512`
     BF16 sparse (`20.48 GB`, `+50%` rows) + `4H (0,1,2,3)+Walsh` @ exact `0.2250` Strat-HT EF (`~1.15B` tok, `13` shards).
  4. **Arm I3 (`w134_i3_sparse_slope_3p3m`)**: Bit-for-bit identical to `I1` except `sparse_rows = 3,325,000` (`1/4` rows =
     `-2.0` doublings), computing exact `mnats_per_row_doubling` & zero-FLOP `8×H100` `85M`-row projection.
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
    WAVE131_SAMPLED_K,
    build_gpt2_case_canonical_lut,
)
from qdlblocks_jax.wave134_4h_cplm_and_flops import (  # noqa: E402
    WAVE134_COPY_SHIFTS_3H_FALLBACK,
    WAVE134_COPY_SHIFTS_4H,
    WAVE134_DEFAULT_FULL_VOCAB_TAU,
    WAVE134_DEFAULT_MTP_SKIP_TAU,
    WAVE134_DEFAULT_SPARSE_MIN_MULT,
    Wave134VariantSpec,
    build_gf2_walsh128_codebook_np,
    build_wave134_jax_train_state,
    compute_wave134_per_component_flops_per_token,
    compute_wave134_sparse_lr_mult,
    compute_wave134_sparse_row_slope_and_projection,
    init_wave134_jax_params,
    make_wave134_jax_train_step,
    prepare_wave133_step_weights,
)
from qdlblocks_jax.wave134_eval_and_autopsy import (  # noqa: E402
    make_wave134_tpu_eval_fns,
    run_wave134_5bucket_and_4h_autopsy,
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
# Synchronized with EXPERIMENT_PLAN_153.md Section 3
# ==============================================================================
WAVE134_TARGET_STRAT_HT_EF: float = 0.2250
WAVE134_PREFLIGHT_MAX_HBM_GIB: float = 29.0
WAVE134_MAX_WALL_HOURS: float = 4.0
WAVE134_NUM_LAYERS: int = 8
WAVE134_MLP_REAL_DIM: int = 1536
WAVE134_COOLDOWN_FRAC: float = 0.65
WAVE134_SPARSE_WD: float = 0.001
WAVE134_I1_SPARSE_ROWS: int = 13_300_000
WAVE134_I2_SPARSE_ROWS: int = 20_000_000
WAVE134_I3_SPARSE_ROWS: int = 3_325_000
WAVE134_MAX_SHARDS_CAP: int = 14
WAVE134_VALID_MODES: tuple[str, ...] = ("preflight", "arms", "single")
WAVE134_VALID_ARMS: tuple[str, ...] = ("I1", "I2", "I3")


@dataclass(frozen=True)
class Wave134ArmPlan:
    """Declarative specification for one Wave 134 arm (`8` fields <= 8, Rule 2)."""

    arm_id: str
    run_key: str
    d_c: int
    n_heads: int
    sparse_rows: int
    target_tokens: int
    num_shards: int
    branch_note: str


def _make_w134_ns(plan: Wave134ArmPlan, var_spec: Wave134VariantSpec, json_out: Path, args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        run_key=plan.run_key, wave_id="W134", plan_id="EXPERIMENT_PLAN_153",
        num_layers=WAVE134_NUM_LAYERS, d_c=int(plan.d_c), n_heads=int(plan.n_heads), mlp_expansion=3.0,
        attn_real_dim=512, attn_complex_heads=4, mlp_real_dim=WAVE134_MLP_REAL_DIM,
        block_q=WAVE128_DEFAULT_BLOCK_Q, block_k=WAVE128_DEFAULT_BLOCK_K,
        vac_scale=0.005, mlp_qt_mode="qt3_all_int8", mtp_skip_tau=float(var_spec.mtp_skip_tau),
        readout_kind="flat_homodyne", sampled_neg_k=WAVE131_SAMPLED_K, full_vocab_tau=float(var_spec.full_vocab_tau),
        packing_mode="eos_best_fit", sparse_rows=int(plan.sparse_rows),
        sparse_lr=0.15, sparse_out_lambda_init=0.05, num_ve_banks=8, rope_base=4096.0,
        window_stages=WAVE110_DEFAULT_WINDOW_STAGES, mtp_weight=WAVE128_DEFAULT_MTP_WEIGHT,
        muon_lr=0.015, adam_lr=0.00045, muon_wd=WAVE128_DEFAULT_MUON_WD,
        wsd_cooldown_frac=WAVE134_COOLDOWN_FRAC, min_lr_ratio=WAVE128_DEFAULT_MIN_LR_RATIO,
        decay_shape="linear", lr_scale_mode="coupled", batch_stages=WAVE128_DEFAULT_BATCH_STAGES,
        emeans_refresh_tau=0.0, base_micro_batch=2, target_tokens=int(plan.target_tokens),
        num_shards=int(plan.num_shards), eval_every_tokens=100_000_000,
        save_every_tokens=0, resume_ckpt=None, log_every=int(args.log_every), smoke_steps=int(args.smoke_steps),
        ckpt_dir=Path("/tmp/w134_ckpts"), json_out=json_out,
    )


def solve_wave134_iso_ef_tokens(
    d_c: int,
    n_heads: int,
    var_spec: Wave134VariantSpec,
    target_ef: float = WAVE134_TARGET_STRAT_HT_EF,
) -> tuple[int, int, dict[str, Any]]:
    """Solve `(target_tokens, num_shards, flops_breakdown)` hitting exact `target_ef` Strat-HT EF (`4` args)."""
    dummy_plan = Wave134ArmPlan("SOLVE", "solve", int(d_c), int(n_heads), WAVE134_I1_SPARSE_ROWS, 820_000_000, 10, "")
    dummy_args = argparse.Namespace(log_every=200, smoke_steps=0)
    cfg = _build_w128_cfg(_make_w134_ns(dummy_plan, var_spec, Path("/tmp/solve_w134.json"), dummy_args), (False, 2, 2048, 512, "1:1"), WAVE128_DEFAULT_MTP_WEIGHT)
    f_info = compute_wave134_per_component_flops_per_token(cfg, var_spec, 2048, 65_536)
    f_tok = float(f_info["exact_strat_ht_flops_per_tok"])
    toks = int(round((float(target_ef) * 1.0e18 / f_tok) / 1_000_000.0)) * 1_000_000
    # Guarantee strict 0 corpus overlap with >= 80M headroom, capped at 14 shards (1.4B tokens)
    n_shards = min(WAVE134_MAX_SHARDS_CAP, max(10, int(math.ceil((float(toks) + 80_000_000.0) / 100_000_000.0))))
    return toks, n_shards, f_info


def resolve_wave134_arm_configs(
    arm_id: str,
    copy_shifts: tuple[int, ...] = WAVE134_COPY_SHIFTS_4H,
) -> tuple[Wave134ArmPlan, Wave130Anvil2Spec, Wave130CalibSpec, Wave134VariantSpec, dict[str, Any]]:
    """Resolve `(arm_plan, anvil_spec, calib_spec, var_spec, flops_info)` for `I1`, `I2`, or `I3` (`2` args)."""
    aid = str(arm_id).upper()
    anv = Wave130Anvil2Spec(muon_variant="anvil2")
    cal = Wave130CalibSpec(
        sparse_bypass_mode="x0_only",
        sparse_per_hit_wd=WAVE134_SPARSE_WD,
        born_floor_mult=1.0,
        sparse_min_mult=WAVE134_DEFAULT_SPARSE_MIN_MULT,
        ema_start_tau=WAVE130_TAIL_EMA_START_TAU,
    )
    var = Wave134VariantSpec(
        copy_shifts=tuple(int(s) for s in copy_shifts),
        enable_walsh_head=True,
        enable_walsh_purity=True,
        full_vocab_tau=WAVE134_DEFAULT_FULL_VOCAB_TAU,
        sparse_min_mult=WAVE134_DEFAULT_SPARSE_MIN_MULT,
        mtp_skip_tau=WAVE134_DEFAULT_MTP_SKIP_TAU,
    )
    sh_tag = f"{len(var.copy_shifts)}H({','.join(str(s) for s in var.copy_shifts)})+Walsh"
    if aid == "I1":
        toks, n_sh, f_info = solve_wave134_iso_ef_tokens(384, 6, var)
        plan = Wave134ArmPlan("I1", "w134_i1_h3_4h_sched_fix", 384, 6, WAVE134_I1_SPARSE_ROWS, toks, n_sh, f"{sh_tag}_tau92_sp30_13p3M")
    elif aid == "I2":
        toks, n_sh, f_info = solve_wave134_iso_ef_tokens(256, 4, var)
        plan = Wave134ArmPlan("I2", "w134_i2_8l512_20m", 256, 4, WAVE134_I2_SPARSE_ROWS, toks, n_sh, f"8Lx512_20M_{sh_tag}_tau92_sp30")
    elif aid == "I3":
        # Bit-for-bit identical to I1 in geometry, tokens, schedule, shifts — ONLY sparse_rows = 3.325M (1/4)!
        toks, n_sh, f_info = solve_wave134_iso_ef_tokens(384, 6, var)
        plan = Wave134ArmPlan("I3", "w134_i3_sparse_slope_3p3m", 384, 6, WAVE134_I3_SPARSE_ROWS, toks, n_sh, f"{sh_tag}_tau92_sp30_3p325M")
    else:
        raise ValueError(f"Unsupported arm_id={arm_id!r}; expected {WAVE134_VALID_ARMS}")
    return plan, anv, cal, var, f_info


def format_wave134_flop_audit_block(plan: Wave134ArmPlan, f_info: dict[str, Any]) -> str:
    """Format a concise per-component FLOPs/tok audit block for Wave 134 stdout logs (`2` args)."""
    sh = f_info["component_shares_pct_with_mtp"]
    return (
        f"[W134 FLOP Audit] {plan.run_key} (8Lx{2*plan.d_c}, mlp={WAVE134_MLP_REAL_DIM}r, {plan.target_tokens/1e6:.0f}M tok): "
        f"exact_StratHT={f_info['exact_strat_ht_flops_per_tok']/1e6:.2f} MF/tok "
        f"(with_MTP={f_info['total_with_mtp_flops_per_tok']/1e6:.2f} MF/tok) | "
        f"MLP={f_info['mlp_fb_flops_per_tok']/1e6:.2f}M({sh['mlp']:.1f}%) "
        f"AttnQKV/O={f_info['attn_qkv_o_fb_flops_per_tok']/1e6:.2f}M({sh['attn_qkv_o']:.1f}%) "
        f"AttnCore={f_info['attn_core_fb_flops_per_tok']/1e6:.2f}M({sh['attn_core']:.1f}%) "
        f"RO_avg={f_info['readout_avg_fb_flops_per_tok']/1e6:.2f}M({sh['readout_avg']:.1f}%: samp={f_info['readout_samp_fb_flops_per_tok']/1e6:.1f}M/full={f_info['readout_full_fb_flops_per_tok']/1e6:.1f}M) "
        f"MTP={f_info['mtp_avg_fb_flops_per_tok']/1e6:.2f}M({sh['mtp_avg']:.1f}%) "
        f"CPLM={f_info['cplm_fb_flops_per_tok']/1e6:.2f}M({sh['cplm']:.1f}%) "
        f"Walsh={f_info['walsh_fb_flops_per_tok']/1e6:.2f}M({sh['walsh']:.1f}%)"
    )


def _eval_rep64k_w134_jax(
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


def run_wave134_preflight_probe(
    plan: Wave134ArmPlan,
    specs: tuple[Wave130Anvil2Spec, Wave130CalibSpec, Wave134VariantSpec],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run 1-step TPU Peak-HBM guardrail probe at heaviest bucket `(mb=2, T=2048, ga=16, full_vocab)` (`3` args)."""
    anvil_spec, calib_spec, var_spec = specs
    ns = _make_w134_ns(plan, var_spec, args.out_dir / f"{plan.run_key}_preflight.json", args)
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    cfg = _build_w128_cfg(ns, (False, 2, 2048, 512, "1:1"), float(ns.mtp_weight))
    b109 = unwrap_w128_to_w109_cfg(cfg)
    case_lut_np, _ = build_gpt2_case_canonical_lut(int(b109.readout_cfg.vocab_pad), int(b109.readout_cfg.vocab_size))
    wh_np = build_gf2_walsh128_codebook_np(int(b109.readout_cfg.vocab_pad))
    case_dev = jnp.asarray(case_lut_np, dtype=jnp.int32)
    wh_dev = jnp.asarray(wh_np, dtype=jnp.bfloat16)

    params = init_wave134_jax_params(cfg, var_spec, seed=WAVE109_DEFAULT_SEED)
    sparse_table = init_wave128_sparse_table(cfg)
    opt_state, opt_meta = build_wave134_jax_train_state(params, cfg, lr_spec, anvil_spec, calib_spec, muon_wd=float(ns.muon_wd))
    step_fn = make_wave134_jax_train_step(cfg, calib_spec, var_spec, opt_meta, step_flags=(False, False))
    rng = np.random.default_rng(134)
    x_m = jnp.asarray(rng.integers(0, int(b109.readout_cfg.vocab_size), (16, 2, 2048), dtype=jnp.int32))
    y_m = jnp.asarray(rng.integers(0, int(b109.readout_cfg.vocab_size), (16, 2, 2048), dtype=jnp.int32))
    sched = (jnp.array(0.5, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.0, 0.5], dtype=jnp.float32), jax.random.PRNGKey(134))
    t0 = time.perf_counter()
    params, sparse_table, opt_state, (loss_arr, _, _, _, _) = step_fn(params, sparse_table, opt_state, (x_m, y_m), sched, (case_dev, wh_dev))
    jax.block_until_ready(loss_arr)
    peak_hbm = float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / float(1024 ** 3)
    ok_hbm = (peak_hbm <= WAVE134_PREFLIGHT_MAX_HBM_GIB) and np.isfinite(float(loss_arr)) and (int(opt_state["skipped_steps"]) == 0)
    out = {
        "arm_id": plan.arm_id, "branch_note": plan.branch_note, "copy_shifts": list(var_spec.copy_shifts),
        "d_real": 2 * int(plan.d_c), "sparse_rows": int(plan.sparse_rows),
        "peak_hbm_gib": round(peak_hbm, 3), "loss": round(float(loss_arr), 4),
        "compile_and_step_s": round(time.perf_counter() - t0, 1), "pass": bool(ok_hbm),
    }
    del params, sparse_table, opt_state, step_fn, x_m, y_m, case_dev, wh_dev
    gc.collect()
    if HAS_JAX:
        jax.clear_caches()
    print(f"[W134 Preflight] {plan.arm_id} ({plan.branch_note}) hbm={peak_hbm:.2f}GiB loss={out['loss']} pass={ok_hbm}", flush=True)
    return out


def run_wave134_arm(
    plan: Wave134ArmPlan,
    specs: tuple[Wave130Anvil2Spec, Wave130CalibSpec, Wave134VariantSpec],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Train & certify one Wave 134 arm on in-TPU Official `10.49M` (`baseline` + `carry_kv`) + 5-bucket autopsy."""
    anvil_spec, calib_spec, var_spec = specs
    ns = _make_w134_ns(plan, var_spec, args.out_dir / f"{plan.run_key}.json", args)
    lr_spec = WAVE129_STAGE1_ARMS["L0"]

    dk = str(jax.devices()[0].device_kind).lower() if HAS_JAX else "cpu"
    peak_tf = WAVE109_TPU_V6E1_BF16_TFLOPS if ("v6" in dk or "trillium" in dk) else WAVE109_TPU_V5E1_BF16_TFLOPS
    sched_cfg = Wave109ScheduleConfig(
        schedule_mode="wsd_ramp", batch_schedule_mode="wsd_ramp", wsd_cooldown_frac=float(ns.wsd_cooldown_frac),
        min_lr_ratio=float(ns.min_lr_ratio), base_batch_tokens=65_536, base_micro_batch=int(ns.base_micro_batch),
        lr_scale_mode="coupled", window_stages=parse_window_stages(str(ns.window_stages)),
    )
    w116_cfg = Wave116ScheduleConfig(
        base=sched_cfg, decay_shape="linear", lr_scale_mode="coupled",
        batch_stages=parse_wave116_batch_stages(str(ns.batch_stages)),
    )
    init_win, init_pat = resolve_wave109_window_stage(0.0, sched_cfg, 256, "3:1")
    w128_eval = _build_w128_cfg(ns, (False, 2, 2048, init_win, init_pat), float(ns.mtp_weight))
    w109_eval = unwrap_w128_to_w109_cfg(w128_eval)
    fin_win, fin_pat = resolve_wave109_window_stage(1.0, sched_cfg, 256, "3:1")
    fin_c = _build_w128_cfg(ns, (False, 2, 2048, fin_win, fin_pat), float(ns.mtp_weight))
    f_info = compute_wave134_per_component_flops_per_token(fin_c, var_spec, 2048, 65_536)
    print(format_wave134_flop_audit_block(plan, f_info), flush=True)

    beta_opt_ref = Wave109JaxOptimConfig(muon_lr=float(lr_spec.muon_lr))
    case_lut_np, n_case_mapped = build_gpt2_case_canonical_lut(int(w109_eval.readout_cfg.vocab_pad), int(w109_eval.readout_cfg.vocab_size))
    wh_np = build_gf2_walsh128_codebook_np(int(w109_eval.readout_cfg.vocab_pad))
    case_dev = jnp.asarray(case_lut_np, dtype=jnp.int32)
    wh_dev = jnp.asarray(wh_np, dtype=jnp.bfloat16)

    params = init_wave134_jax_params(w128_eval, var_spec, seed=WAVE109_DEFAULT_SEED)
    sparse_table = init_wave128_sparse_table(w128_eval)
    p_info = count_wave109_parameter_breakdown(params, None)
    sp_params = int(w128_eval.sparse_rows) * 2 * int(ns.d_c)
    opt_state, opt_meta = build_wave134_jax_train_state(params, w128_eval, lr_spec, anvil_spec, calib_spec, muon_wd=float(ns.muon_wd))

    ema_start_tok = int(round(float(calib_spec.ema_start_tau) * float(ns.target_tokens)))
    ema_off = Wave109AsyncManifoldCPUEmaOffloader(horizon_tokens=WAVE109_EMA_HORIZON_TOKENS, async_enabled=True)
    tail_ema_seeded = False

    if (not DEFAULT_FINEWEB_VAL_PATH.exists()) or DEFAULT_FINEWEB_VAL_PATH.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    eval_pack = load_rep64k_or_synthetic_pack(
        REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=w109_eval.readout_cfg.vocab_size, val_shard_path=DEFAULT_FINEWEB_VAL_PATH
    )
    fin_c_eval = _build_w128_cfg(ns, (False, 2, 2048, fin_win, fin_pat), 0.0)
    base_eval_fn, carry_eval_fn, init_carry_fn = make_wave134_tpu_eval_fns(fin_c_eval, calib_spec, var_spec, (case_lut_np, wh_np))

    # Strict zero-data-peek Step-0 evaluation BEFORE reading any training shard
    step0_metrics = run_step0_zero_peek_eval(
        lambda: _eval_rep64k_w134_jax(params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
    )

    shard_paths = ensure_wave109_fineweb_shards_cached(max_shards=int(ns.num_shards))
    streamer = EOSBestFitMultiShardStreamer(shard_paths=shard_paths)

    intent = ExperimentIntentSpec(
        run_key=ns.run_key, wave_id="W134", plan_id="EXPERIMENT_PLAN_153", task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 134 {plan.arm_id} ({plan.branch_note}): 8Lx{2*plan.d_c} mlp={WAVE134_MLP_REAL_DIM}r {plan.target_tokens/1e6:.0f}M tok @ exact 0.225 Strat-HT EF",
        architecture_summary=f"Wave134[8L,{2*plan.d_c}w,mlp={WAVE134_MLP_REAL_DIM}r,{plan.branch_note}]",
        hardware_budget=f"{dk} ({peak_tf:.0f} TF)", batch_size=32, seq_len=2048,
        total_steps=max(1, int(ns.target_tokens) // 32_768), target_tokens_M=round(float(ns.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"] + sp_params) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=int(ns.d_c), num_layers=WAVE134_NUM_LAYERS, schedule="w134_linear_cd65_tau92_sp30",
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
    eval_history, step_tps_window, grad_ratios, peak_hbm_gib = [], [], [], 0.0
    final_nz_frac = 0.0
    t_run_start = time.perf_counter()
    t_win_start, win_tokens, win_excl_s = t_run_start, 0, 0.0
    rng_key = jax.random.PRNGKey(WAVE109_DEFAULT_SEED + 134)

    try:
        while tokens_seen < int(ns.target_tokens) and (int(ns.smoke_steps) <= 0 or steps_ran < int(ns.smoke_steps)):
            prog = float(tokens_seen) / float(max(1, int(ns.target_tokens)))
            mb, seq_t, ga, lr_scales_5d = resolve_wave116_step_bucket(tokens_seen, int(ns.target_tokens), w116_cfg)
            win_cur, pat_cur = resolve_wave109_window_stage(prog, sched_cfg, 256, "3:1")
            enable_mtp = (float(ns.mtp_weight) > 0.0) and (prog < float(ns.mtp_skip_tau))
            use_samp = prog < float(ns.full_vocab_tau)
            bkt_key, shp_key = (mb, seq_t, ga, win_cur, pat_cur, enable_mtp, use_samp), (mb, seq_t, ga)
            if active_shape != shp_key or prefetcher is None:
                if prefetcher is not None:
                    prefetcher.close()
                rem_s = max(4, (int(ns.target_tokens) - tokens_seen) // max(1, mb * seq_t * ga) + 8)
                prefetcher = AsyncDeviceBatchPrefetcher(lambda st, m, t, g: _sample_micro_batch_np(streamer, st, m, t, g), step, shp_key, rem_s, queue_depth=WAVE108_PREFETCH_QUEUE_DEPTH)
                active_shape = shp_key

            x_dev, y_dev, _ = prefetcher.next_batch()
            step_toks = mb * seq_t * ga
            lr_eff = compute_wave116_lr_mult(tokens_seen, int(ns.target_tokens), w116_cfg)
            lr_sp_eff = compute_wave134_sparse_lr_mult(tokens_seen, int(ns.target_tokens), lr_eff, float(w116_cfg.base.warmup_frac), float(calib_spec.sparse_min_mult))
            beta_m = compute_token_beta_mult(tokens_seen, beta_opt_ref)  # type: ignore[arg-type]
            mtp_eff = float(ns.mtp_weight) if enable_mtp else 0.0

            did_compile = bkt_key not in compiled_cache
            if did_compile:
                t_c0 = time.perf_counter()
                evict_stale_compiled_buckets(compiled_cache, bkt_key)
                compiled_cache[bkt_key] = make_wave134_jax_train_step(
                    _build_w128_cfg(ns, (False, mb, seq_t, win_cur, pat_cur), float(ns.mtp_weight)),
                    calib_spec, var_spec, opt_meta, step_flags=(enable_mtp, use_samp),
                )

            step += 1
            steps_ran += 1
            rng_key, step_key = jax.random.split(rng_key)
            sched_args = (jnp.array(lr_eff, dtype=jnp.float32), jnp.asarray(lr_scales_5d, dtype=jnp.float32), jnp.asarray([beta_m, mtp_eff, lr_sp_eff], dtype=jnp.float32), step_key)
            params, sparse_table, opt_state, (loss_arr, nz_arr, gn_es_arr, gn_bb_arr, gn_rat_arr) = compiled_cache[bkt_key](
                params, sparse_table, opt_state, (x_dev, y_dev), sched_args, (case_dev, wh_dev)
            )
            tokens_seen += step_toks
            if did_compile:
                jax.block_until_ready(loss_arr)
                win_excl_s += time.perf_counter() - t_c0
                peak_hbm_gib = max(peak_hbm_gib, float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / float(1024 ** 3))
                print(f"[W134 Compile] {ns.run_key} bkt={bkt_key} ({time.perf_counter()-t_c0:.1f}s) | hbm={peak_hbm_gib:.2f}GiB | loss={float(loss_arr):.4f}", flush=True)
            else:
                win_tokens += step_toks

            if (not tail_ema_seeded) and tokens_seen >= ema_start_tok:
                ema_off.update(params, tokens_seen=tokens_seen)
                tail_ema_seeded = True
                next_ema_tok = tokens_seen + WAVE130_TAIL_EMA_UPDATE_TOKENS
                print(f"[W134 Tail-EMA Seeded @ {tokens_seen/1e6:.2f}M] {ns.run_key} (tau={prog:.3f})", flush=True)
            elif tail_ema_seeded and (tokens_seen >= next_ema_tok or tokens_seen >= int(ns.target_tokens)):
                ema_off.update(params, tokens_seen=tokens_seen)
                while next_ema_tok <= tokens_seen:
                    next_ema_tok += WAVE130_TAIL_EMA_UPDATE_TOKENS

            if step % int(ns.log_every) == 0 or tokens_seen >= int(ns.target_tokens) or (int(ns.smoke_steps) > 0 and steps_ran == int(ns.smoke_steps)):
                loss_f, beta_eff, gam_m = _pack_w128_step_scalars(loss_arr, params, w109_eval)
                final_nz_frac, gn_es_f, gn_bb_f, gn_r_f = float(nz_arr), float(gn_es_arr), float(gn_bb_arr), float(gn_rat_arr)
                grad_ratios.append({"step": step, "tokens_M": round(tokens_seen / 1.0e6, 2), "gn_embed_sparse": round(gn_es_f, 4), "gn_backbone": round(gn_bb_f, 4), "ratio": round(gn_r_f, 3)})
                now_t = time.perf_counter()
                tps_w = float(win_tokens) / max(1.0e-3, (now_t - t_win_start) - win_excl_s)
                step_tps_window.append(tps_w)
                if len(step_tps_window) > 16:
                    step_tps_window.pop(0)
                t_win_start, win_tokens, win_excl_s = now_t, 0, 0.0
                print(
                    f"step={step:5d} tok={tokens_seen:10d} B={step_toks//1024:3d}K tau={prog:.3f} lr_m={lr_eff:.4f} sp_m={lr_sp_eff:.3f} "
                    f"mtp={int(enable_mtp)} samp={int(use_samp)} nz={final_nz_frac:.3f} loss={loss_f:.4f} beta={beta_eff:.2f} gam={gam_m:.4f} tps={tps_w:.0f} skip={int(opt_state['skipped_steps'])}",
                    flush=True,
                )
                logger.log_step(step, loss_f, tps_w, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

            if tokens_seen >= next_eval_tok and tokens_seen < int(ns.target_tokens):
                t_e0 = time.perf_counter()
                ev = _eval_rep64k_w134_jax(params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
                sp_rms_e = probe_wave129_sparse_table_rms(sparse_table)
                win_excl_s += time.perf_counter() - t_e0
                eval_history.append({"step": step, "tokens_seen": tokens_seen, **ev, "table_rms": round(sp_rms_e, 6)})
                logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
                print(f"[W134 Eval @ step {step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} Top1={ev['val_top1']:.2f}% sp_rms={sp_rms_e:.5f}", flush=True)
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
    raw_final = _eval_rep64k_w134_jax(params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
    ema_final = _eval_rep64k_w134_jax(ema_params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
    del params
    gc.collect()

    autopsy = run_wave134_5bucket_and_4h_autopsy(ema_params, sparse_table, fin_c_eval, (calib_spec, var_spec), eval_pack, (case_lut_np, wh_np))
    print(
        f"[W134 Autopsy] {ns.run_key} | CE={autopsy['val_ce_t1']:.4f} (vocab={autopsy['vocab_only_ce']:.4f}, CPLM={autopsy['cplm_ce_gain_mnats']:+.1f}m) "
        f"| Top1={autopsy['top1_pct']:.2f}% Top5-Top1={autopsy['top5_minus_top1_pct']:.2f}% R_PR={autopsy['hidden_r_pr']:.1f} "
        f"| g0/1/2/3/wh={autopsy['mean_g_0']:.3f}/{autopsy['mean_g_1']:.3f}/{autopsy['mean_g_2']:.3f}/{autopsy['mean_g_3']:.3f}/{autopsy['mean_g_wh']:.3f} "
        f"kap={autopsy['mean_kappa_tok']:.3f} rho={autopsy['learned_rho']:.3f} wh_save={autopsy['wh_hit_nll_savings']:+.4f}",
        flush=True,
    )

    off_base, off_carry = None, None
    if int(args.smoke_steps) <= 0:
        hw_ema = prepare_wave133_step_weights(ema_params, None, fin_c_eval, calib_spec, eval_mode=True)
        eval_st = (hw_ema, sparse_table, None)
        v_valid = int(w109_eval.readout_cfg.vocab_size)
        off_base = evaluate_wave128_official_10m_tpu(base_eval_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), 4, 2048), v_valid, "baseline")
        print(f"[W134 TPU Cert] {ns.run_key} Off10M[baseline]={off_base['ce']:.6f} (PPL={off_base['ppl']:.2f}, Top1={off_base['top1']:.2f}%, {off_base['tok_per_s']:.0f} tok/s)", flush=True)
        off_carry = evaluate_wave128_official_10m_tpu(carry_eval_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), 4, 2048), v_valid, "carry_kv", init_carry_fn)
        print(f"[W134 TPU Cert] {ns.run_key} Off10M[carry_kv]={off_carry['ce']:.6f} (PPL={off_carry['ppl']:.2f}, Top1={off_carry['top1']:.2f}%, {off_carry['tok_per_s']:.0f} tok/s)", flush=True)
        del hw_ema, eval_st

    steady_tps = float(np.median(step_tps_window[-8:])) if step_tps_window else 0.0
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
        "run_key": ns.run_key, "arm_id": plan.arm_id, "wave": "W134", "device_kind": dk,
        "arm_plan": asdict(plan), "anvil_spec": asdict(anvil_spec), "calib_spec": asdict(calib_spec), "variant_spec": asdict(var_spec),
        "case_canon_mapped_tokens": int(n_case_mapped),
        "params_breakdown": {**p_info, "sparse_table_params": sp_params},
        "flops_breakdown": f_info, "exact_strat_ht_flops_per_tok": round(f_exact, 1), "exact_strat_ht_ef": round(ef_exact, 4),
        "tokens_seen": int(tokens_seen), "steps": int(step), "skipped_nan_steps": skipped_nan,
        "train_wall_s": round(train_wall_s, 2), "total_wall_s": round(time.perf_counter() - t_run_start, 2),
        "steady_tok_per_s": round(steady_tps, 2), "model_mfu_pct": round(mfu_pct, 3), "peak_hbm_gib": round(peak_hbm_gib, 3),
        "final_nonzero_upd_frac": round(final_nz_frac, 5), "final_sparse_table_rms": round(final_sp_rms, 6),
        "grad_norm_ratio_summary": gn_summary,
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
    print(f"[W134 DONE] {ns.run_key} ({plan.arm_id}) ema={ema_final['val_ce']:.4f} StratEF={ef_exact:.4f} wall={train_wall_s/60:.1f}m", flush=True)
    return res


def _run_preflight_suite(args: argparse.Namespace) -> tuple[tuple[int, ...], bool, list[dict[str, Any]]]:
    """Run 1-step TPU Peak-HBM pre-flight for `I1` (with `4H -> 3H(0,1,2)` auto-fallback) & `I2` (`20M×512`) (`1` arg)."""
    reports: list[dict[str, Any]] = []
    chosen_shifts = WAVE134_COPY_SHIFTS_4H
    p1, a1, c1, v1, _ = resolve_wave134_arm_configs("I1", copy_shifts=WAVE134_COPY_SHIFTS_4H)
    try:
        r1 = run_wave134_preflight_probe(p1, (a1, c1, v1), args)
    except Exception as exc:
        r1 = {"arm_id": "I1", "copy_shifts": list(WAVE134_COPY_SHIFTS_4H), "pass": False, "error": str(exc)}
    reports.append(r1)
    i1_ok = bool(r1.get("pass", False))
    if not i1_ok:
        chosen_shifts = WAVE134_COPY_SHIFTS_3H_FALLBACK
        p1_fb, a1_fb, c1_fb, v1_fb, _ = resolve_wave134_arm_configs("I1", copy_shifts=chosen_shifts)
        try:
            r1_fb = run_wave134_preflight_probe(p1_fb, (a1_fb, c1_fb, v1_fb), args)
        except Exception as exc:
            r1_fb = {"arm_id": "I1", "copy_shifts": list(chosen_shifts), "pass": False, "error": str(exc)}
        reports.append(r1_fb)
        i1_ok = bool(r1_fb.get("pass", False))

    p2, a2, c2, v2, _ = resolve_wave134_arm_configs("I2", copy_shifts=chosen_shifts)
    try:
        r2 = run_wave134_preflight_probe(p2, (a2, c2, v2), args)
    except Exception as exc:
        r2 = {"arm_id": "I2", "copy_shifts": list(chosen_shifts), "pass": False, "error": str(exc)}
    reports.append(r2)
    i2_ok = bool(r2.get("pass", False))

    (args.out_dir / "w134_preflight_summary.json").write_text(
        json.dumps({"chosen_shifts": list(chosen_shifts) if i1_ok else [], "i1_ok": i1_ok, "i2_ok": i2_ok, "probes": reports}, indent=2) + "\n",
        encoding="utf-8",
    )
    return (chosen_shifts if i1_ok else ()), i2_ok, reports


def main() -> None:
    """CLI entrypoint for Wave 134 autonomous pre-flight & `I1 -> I2 -> I3` execution (`<= 4.0h` cap)."""
    ap = argparse.ArgumentParser(description="Wave 134 4H-CPLM + 8Lx512+20M + 4x Sparse-Row Slope Runner")
    ap.add_argument("--mode", type=str, default="arms", choices=WAVE134_VALID_MODES)
    ap.add_argument("--arm", type=str, default="I1", choices=WAVE134_VALID_ARMS)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--max-eval-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    ap.add_argument("--max-wall-hours", type=float, default=WAVE134_MAX_WALL_HOURS)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/w134_logs"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_sess = time.perf_counter()

    if args.mode == "preflight":
        _run_preflight_suite(args)
        return
    if args.mode == "single":
        plan, anv, cal, var, _ = resolve_wave134_arm_configs(args.arm)
        res = run_wave134_arm(plan, (anv, cal, var), args)
        (args.out_dir / f"w134_single_{args.arm}_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return

    chosen_shifts, i2_ok, pf_reports = _run_preflight_suite(args)
    results: list[dict[str, Any]] = []
    i1_res, i2_res, i3_res = None, None, None
    max_s = float(args.max_wall_hours) * 3600.0

    if chosen_shifts and (time.perf_counter() - t_sess) < (max_s - 3000.0):
        p1, a1, c1, v1, _ = resolve_wave134_arm_configs("I1", copy_shifts=chosen_shifts)
        try:
            i1_res = run_wave134_arm(p1, (a1, c1, v1), args)
            results.append(i1_res)
        except Exception as exc:
            print(f"[W134 SKIP] Arm I1 failed cleanly: {exc}", flush=True)

    if chosen_shifts and i2_ok and (time.perf_counter() - t_sess) < (max_s - 3000.0):
        p2, a2, c2, v2, _ = resolve_wave134_arm_configs("I2", copy_shifts=chosen_shifts)
        try:
            i2_res = run_wave134_arm(p2, (a2, c2, v2), args)
            results.append(i2_res)
        except Exception as exc:
            print(f"[W134 SKIP] Arm I2 failed cleanly: {exc}", flush=True)

    if chosen_shifts and (time.perf_counter() - t_sess) < (max_s - 2400.0):
        p3, a3, c3, v3, _ = resolve_wave134_arm_configs("I3", copy_shifts=chosen_shifts)
        try:
            i3_res = run_wave134_arm(p3, (a3, c3, v3), args)
            results.append(i3_res)
        except Exception as exc:
            print(f"[W134 SKIP] Arm I3 failed cleanly: {exc}", flush=True)

    slope_proj = None
    if i1_res and i3_res and i1_res.get("official_10m_baseline") and i3_res.get("official_10m_baseline"):
        slope_proj = compute_wave134_sparse_row_slope_and_projection(
            i1_res, i3_res, rows_hi=WAVE134_I1_SPARSE_ROWS, rows_lo=WAVE134_I3_SPARSE_ROWS
        )
        print(
            f"[W134 Sparse-Row Slope] baseline={slope_proj['mnats_per_row_doubling_baseline']:.2f}m/doubling "
            f"(85M proj: -{slope_proj['proj_85m_gain_mnats_baseline']:.1f}m -> {slope_proj['proj_85m_ce_baseline']:.4f}) | "
            f"carry_kv={slope_proj['mnats_per_row_doubling_carry_kv']:.2f}m/doubling "
            f"(85M proj: -{slope_proj['proj_85m_gain_mnats_carry_kv']:.1f}m -> {slope_proj['proj_85m_ce_carry_kv']:.4f})",
            flush=True,
        )

    (args.out_dir / "w134_arms_summary.json").write_text(
        json.dumps(
            {
                "mode": "arms",
                "preflight": pf_reports,
                "chosen_shifts": list(chosen_shifts),
                "arms": [r["run_key"] for r in results],
                "sparse_row_slope_and_85m_proj": slope_proj,
                "results": results,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
