#!/usr/bin/env python3
"""Wave 139 Autonomous TPU Runner (`EXPERIMENT_PLAN_158.md`).

Executes `N1 (RMS-Invariant L2 Engram Fusion)` -> `N2 (Gate-G4 Content-Context Bilinear Gating)`
-> `Auto-N3 (3-Stage Multi-Depth 6x128d Engram across x0 + L1 + Post-Global L4, inheriting winning N1/N2 upgrades)`
at exact `0.2250 +/- 0.002` Strat-HT EF with in-TPU Official `10.49M` FineWeb Shard-0 `baseline` & `carry_kv`
certification (including `pos 0..255` vs `pos 256..2047` split) and `<= 4.2h` hard cap.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
    format_intent_header_block,
)
from qdlblocks.benchmarks.qubit_ensemble_eval import DEFAULT_SHARD0_VAL_TOKENS  # noqa: E402
from qdlblocks.benchmarks.speedrun_adapters import DEFAULT_FINEWEB_VAL_PATH, load_rep64k_or_synthetic_pack  # noqa: E402
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import W83C_MIN_VAL_SHARD_BYTES, _download_single_fineweb_shard  # noqa: E402
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX  # noqa: E402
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
from qdlblocks_jax.wave128_sampled_readout_and_eval import EOSBestFitMultiShardStreamer  # noqa: E402
from qdlblocks_jax.wave128_speedrun_model import unwrap_w128_to_w109_cfg  # noqa: E402
from qdlblocks_jax.wave129_lr_and_sign_sparse import WAVE129_STAGE1_ARMS, Wave129OptimScheduleSpec  # noqa: E402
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
    WAVE134_DEFAULT_MTP_SKIP_TAU,
    WAVE134_DEFAULT_SPARSE_MIN_MULT,
    compute_wave134_sparse_lr_mult,
)
from qdlblocks_jax.wave135_sssl_split_gqa import (  # noqa: E402
    WAVE135_SPLIT_SPARSE_ROWS,
    WAVE135_SSSL_WINDOW_STAGES,
)
from qdlblocks_jax.wave136_moe_and_sparse import retract_wave136_real_stiefel_ema  # noqa: E402
from qdlblocks_jax.wave137_moe8_and_engram import (  # noqa: E402
    WAVE137_ENGRAM_INJECT_AFTER_LAYER,
    build_gf2_walsh128_codebook_np,
)
from qdlblocks_jax.wave139_engram_fusion_and_3stage import (  # noqa: E402
    WAVE139_STAGE2_AFTER_LAYER_6,
    WAVE139_STAGE3_AFTER_LAYER_6,
    Wave139EngramSpec,
    build_wave139_jax_train_state,
    compute_wave139_per_component_flops_per_token,
    init_wave139_jax_params,
    init_wave139_sparse_table,
    make_wave139_jax_train_step,
    prepare_wave139_step_weights,
    probe_wave139_sparse_rms,
)
from qdlblocks_jax.wave139_eval_and_autopsy import (  # noqa: E402
    evaluate_wave139_official_10m_tpu,
    make_wave139_tpu_eval_fns,
    run_wave139_full_autopsy,
)
from scripts.run_wave103_jax_pallas_scaling import REP64K_CANONICAL_SEQ_LEN  # noqa: E402
from scripts.run_wave106_jax_scaling import _sample_micro_batch_np  # noqa: E402
from scripts.run_wave109_scaling import (  # noqa: E402
    WAVE109_DEFAULT_SEED,
    WAVE109_TPU_V5E1_BF16_TFLOPS,
    WAVE109_TPU_V6E1_BF16_TFLOPS,
)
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

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_158.md Section 2
# ==============================================================================
WAVE139_TARGET_STRAT_HT_EF: float = 0.2250
WAVE139_PREFLIGHT_MAX_HBM_GIB: float = 29.0
WAVE139_MAX_WALL_HOURS: float = 4.2
WAVE139_NUM_LAYERS: int = 8
WAVE139_D_C: int = 384
WAVE139_N_HEADS: int = 6
WAVE139_MLP_REAL_DIM: int = 1536
WAVE139_COOLDOWN_FRAC: float = 0.65
WAVE139_SPARSE_WD: float = 0.001
WAVE139_MAX_SHARDS_CAP: int = 12
WAVE139_M1_ANCHOR_BASELINE_CE: float = 3.380806
WAVE139_M1_ANCHOR_CARRY_CE: float = 3.354848
WAVE139_N1_INHERIT_CARRY_GAIN: float = 0.0030
WAVE139_N1_MAX_BASE_REGRESS: float = 0.0015
WAVE139_N2_INHERIT_BASE_GAIN: float = 0.0020
WAVE139_VALID_MODES: tuple[str, ...] = ("preflight", "arms", "single")
WAVE139_VALID_ARMS: tuple[str, ...] = ("N1", "N2", "N3", "N3_NI", "N3_BI", "N3_NIBI")


@dataclass(frozen=True)
class Wave139ArmPlan:
    """Declarative specification for one Wave 139 arm (`7` fields <= 8, Rule 2)."""

    arm_id: str
    run_key: str
    window_stages: str
    sparse_rows: int
    target_tokens: int
    num_shards: int
    branch_note: str


def _make_w139_ns(
    plan: Wave139ArmPlan,
    engram_spec: Wave139EngramSpec,
    lr_spec: Wave129OptimScheduleSpec,
    args: argparse.Namespace,
) -> argparse.Namespace:
    return argparse.Namespace(
        run_key=plan.run_key, wave_id="W139", plan_id="EXPERIMENT_PLAN_158",
        num_layers=WAVE139_NUM_LAYERS, d_c=WAVE139_D_C, n_heads=WAVE139_N_HEADS, mlp_expansion=3.0,
        attn_real_dim=512, attn_complex_heads=4, mlp_real_dim=WAVE139_MLP_REAL_DIM,
        block_q=WAVE128_DEFAULT_BLOCK_Q, block_k=WAVE128_DEFAULT_BLOCK_K,
        vac_scale=0.005, mlp_qt_mode="qt3_all_int8", mtp_skip_tau=WAVE134_DEFAULT_MTP_SKIP_TAU,
        readout_kind="flat_homodyne", sampled_neg_k=WAVE131_SAMPLED_K, full_vocab_tau=float(engram_spec.full_vocab_tau),
        packing_mode="eos_best_fit", sparse_rows=int(plan.sparse_rows),
        sparse_lr=float(lr_spec.sparse_lr), sparse_out_lambda_init=0.05, num_ve_banks=8, rope_base=4096.0,
        window_stages=str(plan.window_stages), mtp_weight=WAVE128_DEFAULT_MTP_WEIGHT,
        muon_lr=float(lr_spec.muon_lr), adam_lr=float(engram_spec.sparse_gate_lr), muon_wd=WAVE128_DEFAULT_MUON_WD,
        wsd_cooldown_frac=WAVE139_COOLDOWN_FRAC, min_lr_ratio=WAVE128_DEFAULT_MIN_LR_RATIO,
        decay_shape="linear", lr_scale_mode="coupled", batch_stages=WAVE128_DEFAULT_BATCH_STAGES,
        emeans_refresh_tau=0.0, base_micro_batch=2, target_tokens=int(plan.target_tokens),
        num_shards=int(plan.num_shards), eval_every_tokens=100_000_000,
        save_every_tokens=0, resume_ckpt=None, log_every=int(args.log_every), smoke_steps=int(args.smoke_steps),
        ckpt_dir=Path("/tmp/w139_ckpts"), json_out=args.out_dir / f"{plan.run_key}.json",
    )


def resolve_wave139_arm_configs(
    arm_id: str,
    n3_flags: tuple[bool, bool] | None = None,
) -> tuple[Wave139ArmPlan, Wave129OptimScheduleSpec, Wave130Anvil2Spec, Wave130CalibSpec, Wave139EngramSpec, dict[str, Any]]:
    """Resolve Wave 139 arm configs with exact `0.2250 +/- 0.002` Strat-HT EF token budgets (`2` args)."""
    aid = str(arm_id).upper()
    if aid not in WAVE139_VALID_ARMS:
        raise ValueError(f"Unknown Wave 139 arm_id={arm_id!r}; expected {WAVE139_VALID_ARMS}")
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    anvil_spec = Wave130Anvil2Spec(muon_variant="anvil2")
    calib_spec = Wave130CalibSpec(
        sparse_bypass_mode="x0_only", sparse_per_hit_wd=WAVE139_SPARSE_WD,
        born_floor_mult=1.0, sparse_min_mult=WAVE134_DEFAULT_SPARSE_MIN_MULT,
        ema_start_tau=WAVE130_TAIL_EMA_START_TAU,
    )
    if aid == "N1":
        rk, note = "w139_n1_engram_l2_norm_invar", "EngramL2_NormInvarFusion_on_M1"
        engram_spec = Wave139EngramSpec(
            sparse_mode="engram4_x0_l2", norm_invar_fusion=True, content_bilinear_gate=False,
            stage_layers=(WAVE137_ENGRAM_INJECT_AFTER_LAYER, -1),
        )
    elif aid == "N2":
        rk, note = "w139_n2_engram_content_gate", "EngramL2_BilinearContentGate_on_M1"
        engram_spec = Wave139EngramSpec(
            sparse_mode="engram4_x0_l2", norm_invar_fusion=False, content_bilinear_gate=True,
            stage_layers=(WAVE137_ENGRAM_INJECT_AFTER_LAYER, -1),
        )
    else:
        if n3_flags is not None:
            use_ni, use_bi = bool(n3_flags[0]), bool(n3_flags[1])
        else:
            use_ni = aid in ("N3_NI", "N3_NIBI")
            use_bi = aid in ("N3_BI", "N3_NIBI")
        tag = ("NI" if use_ni else "Raw") + "_" + ("Bilin" if use_bi else "Ctx")
        rk = "w139_n3_engram_3stage_6x128"
        note = f"Engram6x128_3Stage_x0_L1_L4_{tag}"
        engram_spec = Wave139EngramSpec(
            sparse_mode="engram6_x0_l1_l4", norm_invar_fusion=use_ni, content_bilinear_gate=use_bi,
            stage_layers=(WAVE139_STAGE2_AFTER_LAYER_6, WAVE139_STAGE3_AFTER_LAYER_6),
        )

    tmp_plan = Wave139ArmPlan(aid, rk, WAVE135_SSSL_WINDOW_STAGES, WAVE135_SPLIT_SPARSE_ROWS, 958_000_000, 11, note)
    tmp_args = argparse.Namespace(log_every=200, smoke_steps=0, out_dir=Path("/tmp"))
    w128_ref = _build_w128_cfg(_make_w139_ns(tmp_plan, engram_spec, lr_spec, tmp_args), (False, 2, 2048, 256, "3:1"), 0.25)
    f_info = compute_wave139_per_component_flops_per_token(w128_ref, engram_spec, seq_len=2048, batch_tokens=65_536)
    f_exact = float(f_info["exact_strat_ht_flops_per_tok"])
    tok_m = int(round((WAVE139_TARGET_STRAT_HT_EF * 1.0e18 / max(1.0, f_exact)) / 1.0e6))
    target_toks = tok_m * 1_000_000
    num_shards = min(WAVE139_MAX_SHARDS_CAP, max(11, int(math.ceil(float(target_toks) / 90_000_000.0)) + 1))
    plan = Wave139ArmPlan(aid, rk, WAVE135_SSSL_WINDOW_STAGES, WAVE135_SPLIT_SPARSE_ROWS, target_toks, num_shards, note)
    return plan, lr_spec, anvil_spec, calib_spec, engram_spec, f_info


def select_wave139_n3_flags(
    res_n1: dict[str, Any] | None,
    res_n2: dict[str, Any] | None,
) -> tuple[bool, bool, str]:
    """Auto-inherit `N1` norm-invar and/or `N2` bilinear content gate for `Arm N3` (`2` args)."""
    n1_base = float(res_n1["official_10m_baseline"]["ce"]) if (res_n1 and res_n1.get("official_10m_baseline")) else 99.0
    n1_carry = float(res_n1["official_10m_carry_kv"]["ce"]) if (res_n1 and res_n1.get("official_10m_carry_kv")) else 99.0
    n2_base = float(res_n2["official_10m_baseline"]["ce"]) if (res_n2 and res_n2.get("official_10m_baseline")) else 99.0
    c1_gain = WAVE139_M1_ANCHOR_CARRY_CE - n1_carry
    b1_reg = n1_base - WAVE139_M1_ANCHOR_BASELINE_CE
    b2_gain = WAVE139_M1_ANCHOR_BASELINE_CE - n2_base
    use_ni = (c1_gain >= WAVE139_N1_INHERIT_CARRY_GAIN) and (b1_reg <= WAVE139_N1_MAX_BASE_REGRESS)
    use_bi = b2_gain >= WAVE139_N2_INHERIT_BASE_GAIN
    reason = (
        f"norm_invar={use_ni} (N1 carry_gain={c1_gain*1e3:+.2f}m >= +3.0m, base_delta={b1_reg*1e3:+.2f}m <= +1.5m) | "
        f"content_bilinear={use_bi} (N2 base_gain={b2_gain*1e3:+.2f}m >= +2.0m)"
    )
    return use_ni, use_bi, reason


def _eval_rep64k_w139_jax(
    params: dict[str, Any],
    sparse_table: tuple[Any, ...],
    base_eval_fn: Any,
    cfgs: tuple[Any, Wave130CalibSpec],
    eval_pack: tuple[np.ndarray, np.ndarray],
) -> dict[str, float]:
    fin_c_eval, calib_spec = cfgs
    x_np, y_np = eval_pack
    hw = prepare_wave139_step_weights(params, None, fin_c_eval, calib_spec, eval_mode=True)
    nll_tot, hits_tot, n_tok = 0.0, 0, 0
    for i0 in range(0, int(x_np.shape[0]), 4):
        xb = jnp.asarray(x_np[i0 : i0 + 4], dtype=jnp.int32)
        yb = jnp.asarray(y_np[i0 : i0 + 4], dtype=jnp.int32)
        nl, ht, _, _ = base_eval_fn(hw, sparse_table, None, xb, yb)
        nll_tot += float(nl)
        hits_tot += int(ht)
        n_tok += int(yb.size)
    ce = nll_tot / float(max(1, n_tok))
    return {"val_ce": ce, "val_ppl": math.exp(min(20.0, ce)), "val_top1": 100.0 * float(hits_tot) / float(max(1, n_tok))}


def run_wave139_preflight_probe(
    plan: Wave139ArmPlan,
    specs: tuple[Wave129OptimScheduleSpec, Wave130Anvil2Spec, Wave130CalibSpec, Wave139EngramSpec],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """1-step worst-case full-vocab HBM (`<= 29.0 GiB`) + throughput preflight probe (`3` args)."""
    lr_spec, anvil_spec, calib_spec, engram_spec = specs
    ns = _make_w139_ns(plan, engram_spec, lr_spec, args)
    w128_cfg = _build_w128_cfg(ns, (False, 2, 2048, 256, "3:1"), float(ns.mtp_weight))
    b109 = unwrap_w128_to_w109_cfg(w128_cfg)
    case_lut_np, _ = build_gpt2_case_canonical_lut(int(b109.readout_cfg.vocab_pad), int(b109.readout_cfg.vocab_size))
    wh_np = build_gf2_walsh128_codebook_np(int(b109.readout_cfg.vocab_pad))
    case_dev, wh_dev = jnp.asarray(case_lut_np, dtype=jnp.int32), jnp.asarray(wh_np, dtype=jnp.bfloat16)

    params = init_wave139_jax_params(w128_cfg, engram_spec, seed=WAVE109_DEFAULT_SEED)
    sparse_table = init_wave139_sparse_table(w128_cfg, engram_spec)
    opt_state, opt_meta = build_wave139_jax_train_state(params, w128_cfg, lr_spec, anvil_spec, calib_spec, engram_spec, muon_wd=float(ns.muon_wd))

    rng = np.random.default_rng(1390)
    x_d = jnp.asarray(rng.integers(0, 50_000, size=(16, 2, 2048), dtype=np.int32))
    y_d = jnp.asarray(rng.integers(0, 50_000, size=(16, 2, 2048), dtype=np.int32))
    sc_full = (jnp.array(0.5, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.0, 0.5], dtype=jnp.float32), jax.random.PRNGKey(139))

    t0 = time.perf_counter()
    step_full = make_wave139_jax_train_step(w128_cfg, calib_spec, engram_spec, opt_meta, step_flags=(False, False))
    params, sparse_table, opt_state, out = step_full(params, sparse_table, opt_state, (x_d, y_d), sc_full, (case_dev, wh_dev))
    jax.block_until_ready(out[0])
    loss_f = float(out[0])
    peak_hbm = float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / float(1024 ** 3)
    tb0 = time.perf_counter()
    for bi in range(2):
        sc_i = (sc_full[0], sc_full[1], sc_full[2], jax.random.PRNGKey(140 + bi))
        params, sparse_table, opt_state, out = step_full(params, sparse_table, opt_state, (x_d, y_d), sc_i, (case_dev, wh_dev))
    jax.block_until_ready(out[0])
    full_tps = float(2 * 65_536) / max(1.0e-3, time.perf_counter() - tb0)
    del step_full

    pass_ok = (peak_hbm <= WAVE139_PREFLIGHT_MAX_HBM_GIB) and math.isfinite(loss_f)
    rep = {
        "arm_id": plan.arm_id, "branch_note": plan.branch_note, "sparse_mode": engram_spec.sparse_mode,
        "norm_invar_fusion": bool(engram_spec.norm_invar_fusion), "content_bilinear_gate": bool(engram_spec.content_bilinear_gate),
        "peak_hbm_gib": round(peak_hbm, 3), "loss": round(loss_f, 4),
        "full_vocab_tok_per_s": round(full_tps, 1), "compile_and_step_s": round(time.perf_counter() - t0, 1), "pass": bool(pass_ok),
    }
    print(f"[W139 Preflight] {plan.arm_id} ({plan.branch_note}) hbm={peak_hbm:.2f}GiB full_tps={full_tps:.0f} loss={loss_f:.4f} pass={pass_ok}", flush=True)
    del params, sparse_table, opt_state, x_d, y_d, case_dev, wh_dev
    gc.collect()
    if HAS_JAX:
        jax.clear_caches()
    return rep


def run_wave139_arm(
    plan: Wave139ArmPlan,
    specs: tuple[Wave129OptimScheduleSpec, Wave130Anvil2Spec, Wave130CalibSpec, Wave139EngramSpec],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Execute one full Wave 139 arm + in-TPU Official `10.49M` `baseline` & `carry_kv` cert + autopsy (`3` args)."""
    lr_spec, anvil_spec, calib_spec, engram_spec = specs
    ns = _make_w139_ns(plan, engram_spec, lr_spec, args)
    w128_eval = _build_w128_cfg(ns, (False, 2, 2048, 256, "3:1"), float(ns.mtp_weight))
    w109_eval = unwrap_w128_to_w109_cfg(w128_eval)
    f_info = compute_wave139_per_component_flops_per_token(w128_eval, engram_spec, seq_len=2048, batch_tokens=65_536)
    print(
        f"[W139 FLOP Audit] {ns.run_key} ({plan.branch_note}, {plan.target_tokens/1e6:.0f}M tok): "
        f"exact_StratHT={f_info['exact_strat_ht_flops_per_tok']/1e6:.2f} MF/tok | "
        f"Bilin={f_info['engram_bilinear_fb_flops_per_tok']/1e6:.2f}M MLP={f_info['mlp_fb_flops_per_tok']/1e6:.1f}M "
        f"QKV/O={f_info['attn_qkv_o_fb_flops_per_tok']/1e6:.1f}M Core={f_info['attn_core_fb_flops_per_tok']/1e6:.1f}M "
        f"RO={f_info['readout_avg_fb_flops_per_tok']/1e6:.1f}M CPLM={f_info['cplm_fb_flops_per_tok']/1e6:.1f}M",
        flush=True,
    )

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
    fin_win, fin_pat = resolve_wave109_window_stage(1.0, sched_cfg, 256, "3:1")
    beta_opt_ref = Wave109JaxOptimConfig(muon_lr=float(lr_spec.muon_lr))

    v_valid = int(w109_eval.readout_cfg.vocab_size)
    case_lut_np, n_case_mapped = build_gpt2_case_canonical_lut(int(w109_eval.readout_cfg.vocab_pad), v_valid)
    wh_np = build_gf2_walsh128_codebook_np(int(w109_eval.readout_cfg.vocab_pad))
    case_dev, wh_dev = jnp.asarray(case_lut_np, dtype=jnp.int32), jnp.asarray(wh_np, dtype=jnp.bfloat16)

    params = init_wave139_jax_params(w128_eval, engram_spec, seed=WAVE109_DEFAULT_SEED)
    sparse_table = init_wave139_sparse_table(w128_eval, engram_spec)
    p_info = count_wave109_parameter_breakdown(params, None)
    sp_params = int(w128_eval.sparse_rows) * 2 * int(ns.d_c)
    opt_state, opt_meta = build_wave139_jax_train_state(
        params, w128_eval, lr_spec, anvil_spec, calib_spec, engram_spec, muon_wd=float(ns.muon_wd)
    )

    ema_start_tok = int(round(float(calib_spec.ema_start_tau) * float(ns.target_tokens)))
    ema_off = Wave109AsyncManifoldCPUEmaOffloader(horizon_tokens=WAVE109_EMA_HORIZON_TOKENS, async_enabled=True)
    tail_ema_seeded = False

    if (not DEFAULT_FINEWEB_VAL_PATH.exists()) or DEFAULT_FINEWEB_VAL_PATH.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    eval_pack = load_rep64k_or_synthetic_pack(REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=v_valid, val_shard_path=DEFAULT_FINEWEB_VAL_PATH)
    fin_c_eval = _build_w128_cfg(ns, (False, 2, 2048, fin_win, fin_pat), 0.0)
    base_eval_fn, carry_eval_fn, init_carry_fn = make_wave139_tpu_eval_fns(fin_c_eval, calib_spec, engram_spec, (case_lut_np, wh_np))

    step0_metrics = run_step0_zero_peek_eval(
        lambda: _eval_rep64k_w139_jax(params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
    )

    shard_paths = ensure_wave109_fineweb_shards_cached(max_shards=int(ns.num_shards))
    streamer = EOSBestFitMultiShardStreamer(shard_paths=shard_paths)

    intent = ExperimentIntentSpec(
        run_key=ns.run_key, wave_id="W139", plan_id="EXPERIMENT_PLAN_158", task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 139 {plan.arm_id} ({plan.branch_note}): 8Lx768 {plan.target_tokens/1e6:.0f}M tok @ exact 0.225 Strat-HT EF",
        architecture_summary=f"Wave139[8L,768w,{plan.branch_note}]",
        hardware_budget=f"{dk} ({peak_tf:.0f} TF)", batch_size=32, seq_len=2048,
        total_steps=max(1, int(ns.target_tokens) // 32_768), target_tokens_M=round(float(ns.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"] + sp_params) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=int(ns.d_c), num_layers=WAVE139_NUM_LAYERS,
        schedule=f"w139_{engram_spec.sparse_mode}_ni{int(engram_spec.norm_invar_fusion)}_bi{int(engram_spec.content_bilinear_gate)}_cd65",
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
    rng_key = jax.random.PRNGKey(WAVE109_DEFAULT_SEED + 139)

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
                compiled_cache[bkt_key] = make_wave139_jax_train_step(
                    _build_w128_cfg(ns, (False, mb, seq_t, win_cur, pat_cur), float(ns.mtp_weight)),
                    calib_spec, engram_spec, opt_meta, step_flags=(enable_mtp, use_samp),
                )

            step += 1
            steps_ran += 1
            rng_key, step_key = jax.random.split(rng_key)
            sched_args = (
                jnp.array(lr_eff, dtype=jnp.float32), jnp.asarray(lr_scales_5d, dtype=jnp.float32),
                jnp.asarray([beta_m, mtp_eff, lr_sp_eff], dtype=jnp.float32), step_key,
            )
            params, sparse_table, opt_state, (loss_arr, nz_arr, gn_es_arr, gn_bb_arr, gn_rat_arr, diag_arr) = compiled_cache[bkt_key](
                params, sparse_table, opt_state, (x_dev, y_dev), sched_args, (case_dev, wh_dev)
            )
            tokens_seen += step_toks
            if did_compile:
                jax.block_until_ready(loss_arr)
                win_excl_s += time.perf_counter() - t_c0
                peak_hbm_gib = max(peak_hbm_gib, float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / float(1024 ** 3))
                print(f"[W139 Compile] {ns.run_key} bkt={bkt_key} ({time.perf_counter()-t_c0:.1f}s) | hbm={peak_hbm_gib:.2f}GiB | loss={float(loss_arr):.4f}", flush=True)
            else:
                win_tokens += step_toks

            if (not tail_ema_seeded) and tokens_seen >= ema_start_tok:
                ema_off.update(params, tokens_seen=tokens_seen)
                tail_ema_seeded = True
                next_ema_tok = tokens_seen + WAVE130_TAIL_EMA_UPDATE_TOKENS
                print(f"[W139 Tail-EMA Seeded @ {tokens_seen/1e6:.2f}M] {ns.run_key} (tau={prog:.3f})", flush=True)
            elif tail_ema_seeded and (tokens_seen >= next_ema_tok or tokens_seen >= int(ns.target_tokens)):
                ema_off.update(params, tokens_seen=tokens_seen)
                while next_ema_tok <= tokens_seen:
                    next_ema_tok += WAVE130_TAIL_EMA_UPDATE_TOKENS

            if step % int(ns.log_every) == 0 or tokens_seen >= int(ns.target_tokens) or (int(ns.smoke_steps) > 0 and steps_ran == int(ns.smoke_steps)):
                loss_f, beta_eff, gam_m = _pack_w128_step_scalars(loss_arr, params, w109_eval)
                final_nz_frac, gn_es_f, gn_bb_f, gn_r_f = float(nz_arr), float(gn_es_arr), float(gn_bb_arr), float(gn_rat_arr)
                d_np = np.asarray(diag_arr, dtype=np.float64)
                grad_ratios.append({"step": step, "tokens_M": round(tokens_seen / 1.0e6, 2), "gn_embed_sparse": round(gn_es_f, 4), "gn_backbone": round(gn_bb_f, 4), "ratio": round(gn_r_f, 3)})
                now_t = time.perf_counter()
                tps_w = float(win_tokens) / max(1.0e-3, (now_t - t_win_start) - win_excl_s)
                step_tps_window.append(tps_w)
                if len(step_tps_window) > 16:
                    step_tps_window.pop(0)
                t_win_start, win_tokens, win_excl_s = now_t, 0, 0.0
                ext = f" lam={d_np[12]:.1f}/{d_np[13]:.1f}/{d_np[14]:.1f}/{d_np[15]:.1f}"
                if engram_spec.sparse_mode == "engram6_x0_l1_l4":
                    ext += f"/{d_np[16]:.1f}/{d_np[17]:.1f}"
                if engram_spec.content_bilinear_gate:
                    ext += f" sim={d_np[18]:.2f}/{d_np[19]:.2f}/{d_np[20]:.2f}/{d_np[21]:.2f}"
                print(
                    f"step={step:5d} tok={tokens_seen:10d} B={step_toks//1024:3d}K tau={prog:.3f} lr_m={lr_eff:.4f} sp_m={lr_sp_eff:.3f} "
                    f"samp={int(use_samp)} nz={final_nz_frac:.3f} loss={loss_f:.4f}{ext} beta={beta_eff:.2f} gam={gam_m:.1f} tps={tps_w:.0f} skip={int(opt_state['skipped_steps'])}",
                    flush=True,
                )
                logger.log_step(step, loss_f, tps_w, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

            if tokens_seen >= next_eval_tok and tokens_seen < int(ns.target_tokens):
                t_e0 = time.perf_counter()
                ev = _eval_rep64k_w139_jax(params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
                sp_r = probe_wave139_sparse_rms(sparse_table, str(engram_spec.sparse_mode))
                win_excl_s += time.perf_counter() - t_e0
                eval_history.append({"step": step, "tokens_seen": tokens_seen, **ev, **sp_r})
                logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
                print(
                    f"[W139 Eval @ step {step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} Top1={ev['val_top1']:.2f}% "
                    f"sp_rms={sp_r['table_rms']:.5f} (bi={sp_r['sp_rms_bi']:.4f}/tri={sp_r['sp_rms_tri']:.4f}/4g={sp_r['sp_rms_4g']:.4f}/sk={sp_r['sp_rms_skip']:.4f}"
                    + (f"/l4t={sp_r['sp_rms_l4tri']:.4f}/sk2={sp_r['sp_rms_skip2']:.4f})" if engram_spec.sparse_mode == "engram6_x0_l1_l4" else ")"),
                    flush=True,
                )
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
    ema_params = retract_wave136_real_stiefel_ema(ema_off.export_params())
    ema_off.close()
    final_sp_info = probe_wave139_sparse_rms(sparse_table, str(engram_spec.sparse_mode))
    raw_final = _eval_rep64k_w139_jax(params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
    ema_final = _eval_rep64k_w139_jax(ema_params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
    del params
    gc.collect()

    autopsy = run_wave139_full_autopsy(ema_params, sparse_table, fin_c_eval, (calib_spec, engram_spec), eval_pack, (case_lut_np, wh_np))
    print(
        f"[W139 Autopsy] {ns.run_key} | CE={autopsy['val_ce_t1']:.4f} (vocab={autopsy['vocab_only_ce']:.4f}, CPLM={autopsy['cplm_ce_gain_mnats']:+.1f}m) "
        f"| Top1={autopsy['top1_pct']:.2f}% Top5-Top1={autopsy['top5_minus_top1_pct']:.2f}% R_PR={autopsy['hidden_r_pr']:.1f} "
        f"| lam={autopsy['in_lambda_bi']:.1f}/{autopsy['in_lambda_tri']:.1f}/{autopsy['in_lambda_4g']:.1f}/{autopsy['in_lambda_skip']:.1f}/{autopsy['in_lambda_l4tri']:.1f}/{autopsy['in_lambda_skip2']:.1f} "
        f"| sim_beta={autopsy['sim_beta_bi']:.2f}/{autopsy['sim_beta_tri']:.2f}/{autopsy['sim_beta_4g']:.2f}/{autopsy['sim_beta_skip']:.2f}",
        flush=True,
    )

    off_base, off_carry = None, None
    if int(args.smoke_steps) <= 0:
        hw_ema = prepare_wave139_step_weights(ema_params, None, fin_c_eval, calib_spec, eval_mode=True)
        eval_st = (hw_ema, sparse_table, None)
        off_base = evaluate_wave139_official_10m_tpu(base_eval_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), 4, 2048), v_valid, "baseline")
        print(f"[W139 TPU Cert] {ns.run_key} Off10M[baseline]={off_base['ce']:.6f} (p0..255={off_base['ce_pos_0_255']:.4f}, p256..={off_base['ce_pos_256_2047']:.4f}, Top1={off_base['top1']:.2f}%)", flush=True)
        off_carry = evaluate_wave139_official_10m_tpu(carry_eval_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), 4, 2048), v_valid, "carry_kv", init_carry_fn)
        print(f"[W139 TPU Cert] {ns.run_key} Off10M[carry_kv]={off_carry['ce']:.6f} (p0..255={off_carry['ce_pos_0_255']:.4f}, p256..={off_carry['ce_pos_256_2047']:.4f}, Top1={off_carry['top1']:.2f}%)", flush=True)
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
        "run_key": ns.run_key, "arm_id": plan.arm_id, "wave": "W139", "device_kind": dk,
        "arm_plan": asdict(plan), "lr_spec": asdict(lr_spec), "anvil_spec": asdict(anvil_spec),
        "calib_spec": asdict(calib_spec), "engram_spec": asdict(engram_spec),
        "case_canon_mapped_tokens": int(n_case_mapped),
        "params_breakdown": {**p_info, "sparse_table_params": sp_params},
        "flops_breakdown": f_info, "exact_strat_ht_flops_per_tok": round(f_exact, 1), "exact_strat_ht_ef": round(ef_exact, 4),
        "tokens_seen": int(tokens_seen), "steps": int(step), "skipped_nan_steps": skipped_nan,
        "train_wall_s": round(train_wall_s, 2), "total_wall_s": round(time.perf_counter() - t_run_start, 2),
        "steady_tok_per_s": round(steady_tps, 2), "model_mfu_pct": round(mfu_pct, 3), "peak_hbm_gib": round(peak_hbm_gib, 3),
        "final_nonzero_upd_frac": round(final_nz_frac, 5), **final_sp_info,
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
    print(f"[W139 DONE] {ns.run_key} ({plan.arm_id}) ema={ema_final['val_ce']:.4f} StratEF={ef_exact:.4f} wall={train_wall_s/60:.1f}m", flush=True)
    return res


def _run_preflight_suite(args: argparse.Namespace) -> tuple[dict[str, bool], list[dict[str, Any]]]:
    """Probe worst-case full-vocab HBM (`<= 29.0 GiB`) for `N1`, `N2`, and worst-case `N3_NIBI` (`6×128d + Bilinear`)."""
    reports: list[dict[str, Any]] = []
    ok_map: dict[str, bool] = {}
    for aid in ("N1", "N2", "N3_NIBI"):
        plan, lr_s, anv, cal, eng, _ = resolve_wave139_arm_configs(aid)
        try:
            rep = run_wave139_preflight_probe(plan, (lr_s, anv, cal, eng), args)
        except Exception as exc:
            rep = {"arm_id": aid, "branch_note": plan.branch_note, "pass": False, "error": str(exc)}
            print(f"[W139 Preflight FAIL] {aid}: {exc}", flush=True)
        reports.append(rep)
        ok_map[aid] = bool(rep.get("pass", False))
    (args.out_dir / "w139_preflight_summary.json").write_text(json.dumps({"ok_map": ok_map, "probes": reports}, indent=2) + "\n", encoding="utf-8")
    return ok_map, reports


def main() -> None:
    """CLI entrypoint for Wave 139 autonomous pre-flight & `N1 -> N2 -> Auto-N3` execution (`<= 4.2h` cap)."""
    ap = argparse.ArgumentParser(description="Wave 139 Engram RMS-Invariant, Bilinear Content-Gate, & 3-Stage 6x128 Runner")
    ap.add_argument("--mode", type=str, default="arms", choices=WAVE139_VALID_MODES)
    ap.add_argument("--arm", type=str, default="N1", choices=WAVE139_VALID_ARMS)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--max-eval-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    ap.add_argument("--max-wall-hours", type=float, default=WAVE139_MAX_WALL_HOURS)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/w139_logs"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_sess = time.perf_counter()

    if args.mode == "preflight":
        _run_preflight_suite(args)
        return
    if args.mode == "single":
        plan, lr_s, anv, cal, eng, _ = resolve_wave139_arm_configs(args.arm)
        res = run_wave139_arm(plan, (lr_s, anv, cal, eng), args)
        (args.out_dir / f"w139_single_{args.arm}_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return

    ok_map, pf_reports = _run_preflight_suite(args)
    results: list[dict[str, Any]] = []
    res_n1: dict[str, Any] | None = None
    res_n2: dict[str, Any] | None = None
    max_s = float(args.max_wall_hours) * 3600.0

    if ok_map.get("N1") and (time.perf_counter() - t_sess) < (max_s - 3000.0):
        p1, lr1, a1, c1, e1, _ = resolve_wave139_arm_configs("N1")
        try:
            res_n1 = run_wave139_arm(p1, (lr1, a1, c1, e1), args)
            results.append(res_n1)
        except Exception as exc:
            print(f"[W139 SKIP] Arm N1 failed cleanly: {exc}", flush=True)

    if ok_map.get("N2") and (time.perf_counter() - t_sess) < (max_s - 3000.0):
        p2, lr2, a2, c2, e2, _ = resolve_wave139_arm_configs("N2")
        try:
            res_n2 = run_wave139_arm(p2, (lr2, a2, c2, e2), args)
            results.append(res_n2)
        except Exception as exc:
            print(f"[W139 SKIP] Arm N2 failed cleanly: {exc}", flush=True)

    use_ni, use_bi, n3_reason = select_wave139_n3_flags(res_n1, res_n2)
    print(f"[W139 Auto-N3 Decision] norm_invar={use_ni} content_bilinear={use_bi} | {n3_reason}", flush=True)
    if ok_map.get("N3_NIBI") and (time.perf_counter() - t_sess) < (max_s - 3000.0):
        p3, lr3, a3, c3, e3, _ = resolve_wave139_arm_configs("N3", n3_flags=(use_ni, use_bi))
        try:
            results.append(run_wave139_arm(p3, (lr3, a3, c3, e3), args))
        except Exception as exc:
            print(f"[W139 SKIP] Arm N3 failed cleanly: {exc}", flush=True)
    else:
        print(f"[W139 Auto-N3 Gate] Skipped N3 cleanly (preflight={ok_map.get('N3_NIBI')}, elapsed={(time.perf_counter()-t_sess)/3600:.2f}h)", flush=True)

    (args.out_dir / "w139_arms_summary.json").write_text(
        json.dumps(
            {"mode": "arms", "auto_n3_flags": {"norm_invar": use_ni, "content_bilinear": use_bi}, "auto_n3_reason": n3_reason,
             "preflight": pf_reports, "arms": [r["run_key"] for r in results], "results": results},
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
