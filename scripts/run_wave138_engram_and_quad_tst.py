#!/usr/bin/env python3
"""Wave 138 Autonomous TPU Runner (`EXPERIMENT_PLAN_157.md`).

Executes `M1 (128-lane Engram-L2 + 1x Gate LR)` -> `M2 (Leak-Free Quadrature TST s=2->s=1 @ 0.35 + Decoupled CPLM)`
-> `Auto-M3 (Branch A: M1+M2 Stack | Branch B: TST tau=0.45 | Branch C: TST tau=0.25)` at exact `0.2250 +/- 0.002`
Strat-HT EF with in-TPU Official `10.49M` FineWeb Shard-0 `baseline` + `carry_kv` cert & `<= 4.2h` hard cap.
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
from qdlblocks_jax.wave128_sampled_readout_and_eval import (  # noqa: E402
    EOSBestFitMultiShardStreamer,
    evaluate_wave128_official_10m_tpu,
)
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
    WAVE135_J1_FULL_VOCAB_TAU,
    WAVE135_SPLIT_SPARSE_ROWS,
    WAVE135_SSSL_WINDOW_STAGES,
)
from qdlblocks_jax.wave136_moe_and_sparse import retract_wave136_real_stiefel_ema  # noqa: E402
from qdlblocks_jax.wave137_eval_and_autopsy import (  # noqa: E402
    make_wave137_tpu_eval_fns,
    run_wave137_full_autopsy,
)
from qdlblocks_jax.wave137_moe8_and_engram import (  # noqa: E402
    build_gf2_walsh128_codebook_np,
    init_wave137_jax_params,
    init_wave137_sparse_table,
    prepare_wave137_step_weights,
    probe_wave137_sparse_rms,
)
from qdlblocks_jax.wave138_quad_tst_and_decoupled_cplm import (  # noqa: E402
    WAVE138_BRANCH_B_COPY_CD_START,
    WAVE138_BRANCH_B_TST_TAU,
    WAVE138_BRANCH_C_COPY_CD_START,
    WAVE138_BRANCH_C_TST_TAU,
    WAVE138_COPY_CD_START_DEFAULT,
    WAVE138_SPARSE_GATE_BASE_ADAM_LR,
    WAVE138_TST_SWITCH_TAU_DEFAULT,
    Wave138TstSpec,
    build_wave138_jax_train_state,
    compute_wave138_copy_lr_mult,
    compute_wave138_per_component_flops_per_token,
    make_wave138_jax_train_step,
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
# Synchronized with EXPERIMENT_PLAN_157.md Section 2
# ==============================================================================
WAVE138_TARGET_STRAT_HT_EF: float = 0.2250
WAVE138_PREFLIGHT_MAX_HBM_GIB: float = 29.0
WAVE138_MAX_WALL_HOURS: float = 4.2
WAVE138_NUM_LAYERS: int = 8
WAVE138_D_C: int = 384
WAVE138_N_HEADS: int = 6
WAVE138_MLP_REAL_DIM: int = 1536
WAVE138_COOLDOWN_FRAC: float = 0.65
WAVE138_SPARSE_WD: float = 0.001
WAVE138_MAX_SHARDS_CAP: int = 16
WAVE138_K1_ANCHOR_BASELINE_CE: float = 3.392365
WAVE138_AUTO_STACK_MIN_GAIN: float = 0.0020
WAVE138_AUTO_PUSH_MIN_GAIN: float = 0.0050
WAVE138_AUTO_COPY_GAIN_MIN_MNATS: float = 205.0
WAVE138_VALID_MODES: tuple[str, ...] = ("preflight", "arms", "single")
WAVE138_VALID_ARMS: tuple[str, ...] = ("M1", "M2", "M3_A", "M3_B", "M3_C")


@dataclass(frozen=True)
class Wave138ArmPlan:
    """Declarative specification for one Wave 138 arm (`7` fields <= 8, Rule 2)."""

    arm_id: str
    run_key: str
    window_stages: str
    sparse_rows: int
    target_tokens: int
    num_shards: int
    branch_note: str


def _make_w138_ns(
    plan: Wave138ArmPlan,
    tst_spec: Wave138TstSpec,
    lr_spec: Wave129OptimScheduleSpec,
    args: argparse.Namespace,
) -> argparse.Namespace:
    return argparse.Namespace(
        run_key=plan.run_key, wave_id="W138", plan_id="EXPERIMENT_PLAN_157",
        num_layers=WAVE138_NUM_LAYERS, d_c=WAVE138_D_C, n_heads=WAVE138_N_HEADS, mlp_expansion=3.0,
        attn_real_dim=512, attn_complex_heads=4, mlp_real_dim=WAVE138_MLP_REAL_DIM,
        block_q=WAVE128_DEFAULT_BLOCK_Q, block_k=WAVE128_DEFAULT_BLOCK_K,
        vac_scale=0.005, mlp_qt_mode="qt3_all_int8", mtp_skip_tau=WAVE134_DEFAULT_MTP_SKIP_TAU,
        readout_kind="flat_homodyne", sampled_neg_k=WAVE131_SAMPLED_K, full_vocab_tau=float(tst_spec.full_vocab_tau),
        packing_mode="eos_best_fit", sparse_rows=int(plan.sparse_rows),
        sparse_lr=float(lr_spec.sparse_lr), sparse_out_lambda_init=0.05, num_ve_banks=8, rope_base=4096.0,
        window_stages=str(plan.window_stages), mtp_weight=WAVE128_DEFAULT_MTP_WEIGHT,
        muon_lr=float(lr_spec.muon_lr), adam_lr=float(tst_spec.sparse_gate_lr), muon_wd=WAVE128_DEFAULT_MUON_WD,
        wsd_cooldown_frac=WAVE138_COOLDOWN_FRAC, min_lr_ratio=WAVE128_DEFAULT_MIN_LR_RATIO,
        decay_shape="linear", lr_scale_mode="coupled", batch_stages=WAVE128_DEFAULT_BATCH_STAGES,
        emeans_refresh_tau=0.0, base_micro_batch=2, target_tokens=int(plan.target_tokens),
        num_shards=int(plan.num_shards), eval_every_tokens=100_000_000,
        save_every_tokens=0, resume_ckpt=None, log_every=int(args.log_every), smoke_steps=int(args.smoke_steps),
        ckpt_dir=Path("/tmp/w138_ckpts"), json_out=args.out_dir / f"{plan.run_key}.json",
    )


def resolve_wave138_arm_configs(
    arm_id: str,
) -> tuple[Wave138ArmPlan, Wave129OptimScheduleSpec, Wave130Anvil2Spec, Wave130CalibSpec, Wave138TstSpec, dict[str, Any]]:
    """Resolve Wave 138 arm configs with exact `0.2250` Strat-HT EF token budgets (`1` arg)."""
    aid = str(arm_id).upper()
    if aid not in WAVE138_VALID_ARMS:
        raise ValueError(f"Unknown Wave 138 arm_id={arm_id!r}; expected {WAVE138_VALID_ARMS}")
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    anvil_spec = Wave130Anvil2Spec(muon_variant="anvil2")
    calib_spec = Wave130CalibSpec(
        sparse_bypass_mode="x0_only", sparse_per_hit_wd=WAVE138_SPARSE_WD,
        born_floor_mult=1.0, sparse_min_mult=WAVE134_DEFAULT_SPARSE_MIN_MULT,
        ema_start_tau=WAVE130_TAIL_EMA_START_TAU,
    )
    if aid == "M1":
        rk, note = "w138_m1_engram_l2_4order", "EngramL2_256_128_128_256_1xGateLR_on_K1"
        tst_spec = Wave138TstSpec(tst_enabled=False, tau_tst=0.0, copy_cd_start=0.35, sparse_mode="engram4_x0_l2")
    elif aid == "M2":
        rk, note = "w138_m2_quad_tst_decoupled_cplm", "QuadTST_s2to1_tau35_DecoupledCPLM_1xGateLR"
        tst_spec = Wave138TstSpec(
            tst_enabled=True, tau_tst=WAVE138_TST_SWITCH_TAU_DEFAULT,
            copy_cd_start=WAVE138_COPY_CD_START_DEFAULT, sparse_mode="split2_x0",
        )
    elif aid == "M3_A":
        rk, note = "w138_m3a_engram_quad_tst_stack", "AutoM3_BranchA_EngramL2_plus_QuadTST_tau35"
        tst_spec = Wave138TstSpec(
            tst_enabled=True, tau_tst=WAVE138_TST_SWITCH_TAU_DEFAULT,
            copy_cd_start=WAVE138_COPY_CD_START_DEFAULT, sparse_mode="engram4_x0_l2",
        )
    elif aid == "M3_B":
        rk, note = "w138_m3b_quad_tst_tau45", "AutoM3_BranchB_QuadTST_tau45_CPLM45to58"
        tst_spec = Wave138TstSpec(
            tst_enabled=True, tau_tst=WAVE138_BRANCH_B_TST_TAU,
            copy_cd_start=WAVE138_BRANCH_B_COPY_CD_START, sparse_mode="split2_x0",
        )
    else:
        rk, note = "w138_m3c_quad_tst_tau25", "AutoM3_BranchC_QuadTST_tau25_JointPlateau"
        tst_spec = Wave138TstSpec(
            tst_enabled=True, tau_tst=WAVE138_BRANCH_C_TST_TAU,
            copy_cd_start=WAVE138_BRANCH_C_COPY_CD_START, sparse_mode="split2_x0",
        )

    tmp_plan = Wave138ArmPlan(aid, rk, WAVE135_SSSL_WINDOW_STAGES, WAVE135_SPLIT_SPARSE_ROWS, 958_000_000, 11, note)
    tmp_args = argparse.Namespace(log_every=200, smoke_steps=0, out_dir=Path("/tmp"))
    w128_ref = _build_w128_cfg(_make_w138_ns(tmp_plan, tst_spec, lr_spec, tmp_args), (False, 2, 2048, 256, "3:1"), 0.25)
    f_info = compute_wave138_per_component_flops_per_token(w128_ref, tst_spec, seq_len=2048, batch_tokens=65_536)
    f_exact = float(f_info["exact_strat_ht_flops_per_tok"])
    tok_m = int(round((WAVE138_TARGET_STRAT_HT_EF * 1.0e18 / max(1.0, f_exact)) / 1.0e6))
    target_toks = tok_m * 1_000_000
    num_shards = min(WAVE138_MAX_SHARDS_CAP, max(11, int(math.ceil(float(target_toks) / 90_000_000.0)) + 1))
    plan = Wave138ArmPlan(aid, rk, WAVE135_SSSL_WINDOW_STAGES, WAVE135_SPLIT_SPARSE_ROWS, target_toks, num_shards, note)
    return plan, lr_spec, anvil_spec, calib_spec, tst_spec, f_info


def select_wave138_auto_m3_arm(res_m1: dict[str, Any] | None, res_m2: dict[str, Any] | None) -> tuple[str, str]:
    """Select Auto-M3 branch (`M3_A` stack | `M3_B` tau=0.45 | `M3_C` tau=0.25) from `M1` & `M2` certs (`2` args)."""
    ce_m1 = float(res_m1["official_10m_baseline"]["ce"]) if (res_m1 and res_m1.get("official_10m_baseline")) else 99.0
    ce_m2 = float(res_m2["official_10m_baseline"]["ce"]) if (res_m2 and res_m2.get("official_10m_baseline")) else 99.0
    cp_m2 = float(res_m2["calibration_autopsy"]["cplm_ce_gain_mnats"]) if (res_m2 and res_m2.get("calibration_autopsy")) else 0.0
    g1 = WAVE138_K1_ANCHOR_BASELINE_CE - ce_m1
    g2 = WAVE138_K1_ANCHOR_BASELINE_CE - ce_m2
    if g1 >= WAVE138_AUTO_STACK_MIN_GAIN and g2 >= WAVE138_AUTO_STACK_MIN_GAIN:
        return "M3_A", f"Branch A Stack: M1 ({g1*1e3:+.2f}m) & M2 ({g2*1e3:+.2f}m) both beat K1 by >=2.0m"
    if g2 >= WAVE138_AUTO_PUSH_MIN_GAIN and cp_m2 >= WAVE138_AUTO_COPY_GAIN_MIN_MNATS:
        return "M3_B", f"Branch B Push tau=0.45: M2 ({g2*1e3:+.2f}m >= 5.0m) & CPLM={cp_m2:.1f}m >= 205m"
    return "M3_C", f"Branch C tau=0.25 Joint Plateau: M1 ({g1*1e3:+.2f}m), M2 ({g2*1e3:+.2f}m), CPLM={cp_m2:.1f}m"


def _eval_rep64k_w138_jax(
    params: dict[str, Any],
    sparse_table: Any,
    base_eval_fn: Any,
    cfgs: tuple[Any, Wave130CalibSpec],
    eval_pack: tuple[np.ndarray, np.ndarray],
) -> dict[str, float]:
    fin_c_eval, calib_spec = cfgs
    x_np, y_np = eval_pack
    hw = prepare_wave137_step_weights(params, None, fin_c_eval, calib_spec, eval_mode=True)
    nll_tot, hits_tot, n_tok = 0.0, 0, 0
    for i0 in range(0, int(x_np.shape[0]), 4):
        xb = jnp.asarray(x_np[i0 : i0 + 4], dtype=jnp.int32)
        yb = jnp.asarray(y_np[i0 : i0 + 4], dtype=jnp.int32)
        nl, ht = base_eval_fn(hw, sparse_table, None, xb, yb)
        nll_tot += float(nl)
        hits_tot += int(ht)
        n_tok += int(yb.size)
    ce = nll_tot / float(max(1, n_tok))
    return {"val_ce": ce, "val_ppl": math.exp(min(20.0, ce)), "val_top1": 100.0 * float(hits_tot) / float(max(1, n_tok))}


def run_wave138_preflight_probe(
    plan: Wave138ArmPlan,
    specs: tuple[Wave129OptimScheduleSpec, Wave130Anvil2Spec, Wave130CalibSpec, Wave138TstSpec],
    args: argparse.Namespace,
    probe_s2_tps: bool = False,
) -> dict[str, Any]:
    """1-step worst-case full-vocab HBM (`<= 29.0 GiB`) + optional `s=2` throughput probe (`4` args)."""
    lr_spec, anvil_spec, calib_spec, tst_spec = specs
    var_spec = tst_spec.to_w137_spec()
    ns = _make_w138_ns(plan, tst_spec, lr_spec, args)
    w128_cfg = _build_w128_cfg(ns, (False, 2, 2048, 256, "3:1"), float(ns.mtp_weight))
    b109 = unwrap_w128_to_w109_cfg(w128_cfg)
    case_lut_np, _ = build_gpt2_case_canonical_lut(int(b109.readout_cfg.vocab_pad), int(b109.readout_cfg.vocab_size))
    wh_np = build_gf2_walsh128_codebook_np(int(b109.readout_cfg.vocab_pad))
    case_dev = jnp.asarray(case_lut_np, dtype=jnp.int32)
    wh_dev = jnp.asarray(wh_np, dtype=jnp.bfloat16)

    params = init_wave137_jax_params(w128_cfg, var_spec, seed=WAVE109_DEFAULT_SEED)
    sparse_table = init_wave137_sparse_table(w128_cfg, var_spec)
    opt_state, opt_meta = build_wave138_jax_train_state(params, w128_cfg, lr_spec, anvil_spec, calib_spec, tst_spec, muon_wd=float(ns.muon_wd))

    rng = np.random.default_rng(1380)
    x_d = jnp.asarray(rng.integers(0, 50_000, size=(16, 2, 2048), dtype=np.int32))
    y_d = jnp.asarray(rng.integers(0, 50_000, size=(16, 2, 2048), dtype=np.int32))
    sc_s1 = (jnp.array(0.5, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.0, 0.5, 0.5], dtype=jnp.float32), jax.random.PRNGKey(138))

    t0 = time.perf_counter()
    step_full = make_wave138_jax_train_step(w128_cfg, calib_spec, var_spec, opt_meta, step_flags=(False, False, False))
    params, sparse_table, opt_state, out = step_full(params, sparse_table, opt_state, (x_d, y_d), sc_s1, (case_dev, wh_dev))
    jax.block_until_ready(out[0])
    loss_f = float(out[0])
    peak_hbm = float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / float(1024 ** 3)
    del step_full

    s2_tps = 0.0
    if probe_s2_tps and bool(tst_spec.tst_enabled):
        step_s2 = make_wave138_jax_train_step(w128_cfg, calib_spec, var_spec, opt_meta, step_flags=(False, True, True))
        sc_s2 = (jnp.array(1.0, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.0, 1.0, 0.0], dtype=jnp.float32), jax.random.PRNGKey(139))
        params, sparse_table, opt_state, out2 = step_s2(params, sparse_table, opt_state, (x_d, y_d), sc_s2, (case_dev, wh_dev))
        jax.block_until_ready(out2[0])
        peak_hbm = max(peak_hbm, float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / float(1024 ** 3))
        tb0 = time.perf_counter()
        for bi in range(3):
            sc_i = (sc_s2[0], sc_s2[1], sc_s2[2], jax.random.PRNGKey(140 + bi))
            params, sparse_table, opt_state, out2 = step_s2(params, sparse_table, opt_state, (x_d, y_d), sc_i, (case_dev, wh_dev))
        jax.block_until_ready(out2[0])
        s2_tps = float(3 * 65_536) / max(1.0e-3, time.perf_counter() - tb0)
        del step_s2

    pass_ok = (peak_hbm <= WAVE138_PREFLIGHT_MAX_HBM_GIB) and math.isfinite(loss_f)
    rep = {
        "arm_id": plan.arm_id, "branch_note": plan.branch_note, "sparse_mode": tst_spec.sparse_mode,
        "tst_enabled": bool(tst_spec.tst_enabled), "peak_hbm_gib": round(peak_hbm, 3),
        "loss": round(loss_f, 4), "s2_samp_tok_per_s": round(s2_tps, 1),
        "compile_and_step_s": round(time.perf_counter() - t0, 1), "pass": bool(pass_ok),
    }
    print(f"[W138 Preflight] {plan.arm_id} ({plan.branch_note}) hbm={peak_hbm:.2f}GiB s2_tps={s2_tps:.0f} loss={loss_f:.4f} pass={pass_ok}", flush=True)
    del params, sparse_table, opt_state, x_d, y_d, case_dev, wh_dev
    gc.collect()
    if HAS_JAX:
        jax.clear_caches()
    return rep


def run_wave138_arm(
    plan: Wave138ArmPlan,
    specs: tuple[Wave129OptimScheduleSpec, Wave130Anvil2Spec, Wave130CalibSpec, Wave138TstSpec],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Execute one full Wave 138 arm + in-TPU Official `10.49M` `baseline` & `carry_kv` cert + autopsy (`3` args)."""
    lr_spec, anvil_spec, calib_spec, tst_spec = specs
    var_spec = tst_spec.to_w137_spec()
    ns = _make_w138_ns(plan, tst_spec, lr_spec, args)
    w128_eval = _build_w128_cfg(ns, (False, 2, 2048, 256, "3:1"), float(ns.mtp_weight))
    w109_eval = unwrap_w128_to_w109_cfg(w128_eval)
    f_info = compute_wave138_per_component_flops_per_token(w128_eval, tst_spec, seq_len=2048, batch_tokens=65_536)
    print(
        f"[W138 FLOP Audit] {ns.run_key} ({plan.branch_note}, {plan.target_tokens/1e6:.0f}M tok): "
        f"exact_StratHT={f_info['exact_strat_ht_flops_per_tok']/1e6:.2f} MF/tok | "
        f"MLP={f_info['mlp_fb_flops_per_tok']/1e6:.1f}M QKV/O={f_info['attn_qkv_o_fb_flops_per_tok']/1e6:.1f}M "
        f"Core={f_info['attn_core_fb_flops_per_tok']/1e6:.1f}M RO={f_info['readout_avg_fb_flops_per_tok']/1e6:.1f}M "
        f"CPLM={f_info['cplm_fb_flops_per_tok']/1e6:.1f}M",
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
    case_dev = jnp.asarray(case_lut_np, dtype=jnp.int32)
    wh_dev = jnp.asarray(wh_np, dtype=jnp.bfloat16)

    params = init_wave137_jax_params(w128_eval, var_spec, seed=WAVE109_DEFAULT_SEED)
    sparse_table = init_wave137_sparse_table(w128_eval, var_spec)
    p_info = count_wave109_parameter_breakdown(params, None)
    sp_params = int(w128_eval.sparse_rows) * 2 * int(ns.d_c)
    opt_state, opt_meta = build_wave138_jax_train_state(
        params, w128_eval, lr_spec, anvil_spec, calib_spec, tst_spec, muon_wd=float(ns.muon_wd)
    )

    ema_start_tok = int(round(float(calib_spec.ema_start_tau) * float(ns.target_tokens)))
    ema_off = Wave109AsyncManifoldCPUEmaOffloader(horizon_tokens=WAVE109_EMA_HORIZON_TOKENS, async_enabled=True)
    tail_ema_seeded = False

    if (not DEFAULT_FINEWEB_VAL_PATH.exists()) or DEFAULT_FINEWEB_VAL_PATH.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    eval_pack = load_rep64k_or_synthetic_pack(REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=v_valid, val_shard_path=DEFAULT_FINEWEB_VAL_PATH)
    fin_c_eval = _build_w128_cfg(ns, (False, 2, 2048, fin_win, fin_pat), 0.0)
    base_eval_fn, carry_eval_fn, init_carry_fn = make_wave137_tpu_eval_fns(fin_c_eval, calib_spec, var_spec, (case_lut_np, wh_np))

    step0_metrics = run_step0_zero_peek_eval(
        lambda: _eval_rep64k_w138_jax(params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
    )

    shard_paths = ensure_wave109_fineweb_shards_cached(max_shards=int(ns.num_shards))
    streamer = EOSBestFitMultiShardStreamer(shard_paths=shard_paths)

    intent = ExperimentIntentSpec(
        run_key=ns.run_key, wave_id="W138", plan_id="EXPERIMENT_PLAN_157", task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 138 {plan.arm_id} ({plan.branch_note}): 8Lx768 {plan.target_tokens/1e6:.0f}M tok @ exact 0.225 Strat-HT EF",
        architecture_summary=f"Wave138[8L,768w,{plan.branch_note}]",
        hardware_budget=f"{dk} ({peak_tf:.0f} TF)", batch_size=32, seq_len=2048,
        total_steps=max(1, int(ns.target_tokens) // 32_768), target_tokens_M=round(float(ns.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"] + sp_params) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=int(ns.d_c), num_layers=WAVE138_NUM_LAYERS,
        schedule=f"w138_tst{int(round(100*tst_spec.tau_tst))}_cp{int(round(100*tst_spec.copy_cd_start))}_cd65",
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
    rng_key = jax.random.PRNGKey(WAVE109_DEFAULT_SEED + 138)

    try:
        while tokens_seen < int(ns.target_tokens) and (int(ns.smoke_steps) <= 0 or steps_ran < int(ns.smoke_steps)):
            prog = float(tokens_seen) / float(max(1, int(ns.target_tokens)))
            mb, seq_t, ga, lr_scales_5d = resolve_wave116_step_bucket(tokens_seen, int(ns.target_tokens), w116_cfg)
            win_cur, pat_cur = resolve_wave109_window_stage(prog, sched_cfg, 256, "3:1")
            tst_s2_on = bool(tst_spec.tst_enabled) and (prog < float(tst_spec.tau_tst))
            enable_mtp = (not bool(tst_spec.tst_enabled)) and (float(ns.mtp_weight) > 0.0) and (prog < float(ns.mtp_skip_tau))
            use_samp = prog < float(ns.full_vocab_tau)
            bkt_key, shp_key = (mb, seq_t, ga, win_cur, pat_cur, enable_mtp, use_samp, tst_s2_on), (mb, seq_t, ga)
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
            copy_lr_eff = compute_wave138_copy_lr_mult(tokens_seen, int(ns.target_tokens), lr_eff, tst_spec)
            beta_m = compute_token_beta_mult(tokens_seen, beta_opt_ref)  # type: ignore[arg-type]
            mtp_eff = float(ns.mtp_weight) if enable_mtp else 0.0

            did_compile = bkt_key not in compiled_cache
            if did_compile:
                t_c0 = time.perf_counter()
                evict_stale_compiled_buckets(compiled_cache, bkt_key)
                compiled_cache[bkt_key] = make_wave138_jax_train_step(
                    _build_w128_cfg(ns, (False, mb, seq_t, win_cur, pat_cur), float(ns.mtp_weight)),
                    calib_spec, var_spec, opt_meta, step_flags=(enable_mtp, use_samp, tst_s2_on),
                )

            step += 1
            steps_ran += 1
            rng_key, step_key = jax.random.split(rng_key)
            sched_args = (
                jnp.array(lr_eff, dtype=jnp.float32), jnp.asarray(lr_scales_5d, dtype=jnp.float32),
                jnp.asarray([beta_m, mtp_eff, lr_sp_eff, copy_lr_eff], dtype=jnp.float32), step_key,
            )
            params, sparse_table, opt_state, (loss_arr, nz_arr, gn_es_arr, gn_bb_arr, gn_rat_arr, diag_arr, _) = compiled_cache[bkt_key](
                params, sparse_table, opt_state, (x_dev, y_dev), sched_args, (case_dev, wh_dev)
            )
            tokens_seen += step_toks
            if did_compile:
                jax.block_until_ready(loss_arr)
                win_excl_s += time.perf_counter() - t_c0
                peak_hbm_gib = max(peak_hbm_gib, float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / float(1024 ** 3))
                print(f"[W138 Compile] {ns.run_key} bkt={bkt_key} ({time.perf_counter()-t_c0:.1f}s) | hbm={peak_hbm_gib:.2f}GiB | loss={float(loss_arr):.4f}", flush=True)
            else:
                win_tokens += step_toks

            if (not tail_ema_seeded) and tokens_seen >= ema_start_tok:
                ema_off.update(params, tokens_seen=tokens_seen)
                tail_ema_seeded = True
                next_ema_tok = tokens_seen + WAVE130_TAIL_EMA_UPDATE_TOKENS
                print(f"[W138 Tail-EMA Seeded @ {tokens_seen/1e6:.2f}M] {ns.run_key} (tau={prog:.3f})", flush=True)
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
                ext = f" lbi/tri={d_np[8]:.2f}/{d_np[9]:.2f} gbi={d_np[0]:.2f}+/-{d_np[1]:.2f} gtri={d_np[2]:.2f}+/-{d_np[3]:.2f}"
                if var_spec.sparse_mode == "engram4_x0_l2":
                    ext += f" l4g/sk={d_np[10]:.2f}/{d_np[11]:.2f} g4g={d_np[4]:.2f}+/-{d_np[5]:.2f} gsk={d_np[6]:.2f}+/-{d_np[7]:.2f}"
                print(
                    f"step={step:5d} tok={tokens_seen:10d} B={step_toks//1024:3d}K tau={prog:.3f} s2={int(tst_s2_on)} lr_m={lr_eff:.4f} cp_m={copy_lr_eff:.3f} sp_m={lr_sp_eff:.3f} "
                    f"samp={int(use_samp)} nz={final_nz_frac:.3f} loss={loss_f:.4f}{ext} beta={beta_eff:.2f} gam={gam_m:.1f} tps={tps_w:.0f} skip={int(opt_state['skipped_steps'])}",
                    flush=True,
                )
                logger.log_step(step, loss_f, tps_w, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

            if tokens_seen >= next_eval_tok and tokens_seen < int(ns.target_tokens):
                t_e0 = time.perf_counter()
                ev = _eval_rep64k_w138_jax(params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
                sp_r = probe_wave137_sparse_rms(sparse_table, str(var_spec.sparse_mode))
                win_excl_s += time.perf_counter() - t_e0
                eval_history.append({"step": step, "tokens_seen": tokens_seen, **ev, **sp_r})
                logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
                print(f"[W138 Eval @ step {step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} Top1={ev['val_top1']:.2f}% sp_rms={sp_r['table_rms']:.5f} (bi={sp_r['sp_rms_bi']:.4f}/tri={sp_r['sp_rms_tri']:.4f}/4g={sp_r['sp_rms_4g']:.4f}/sk={sp_r['sp_rms_skip']:.4f})", flush=True)
                while next_eval_tok <= tokens_seen:
                    next_eval_tok += int(ns.eval_every_tokens)
    finally:
        if prefetcher is not None:
            prefetcher.close()

    train_wall_s = time.perf_counter() - t_run_start
    skipped_nan, final_copy_step = int(opt_state["skipped_steps"]), int(opt_state["copy_step"])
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
    final_sp_info = probe_wave137_sparse_rms(sparse_table, str(var_spec.sparse_mode))
    raw_final = _eval_rep64k_w138_jax(params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
    ema_final = _eval_rep64k_w138_jax(ema_params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
    del params
    gc.collect()

    autopsy = run_wave137_full_autopsy(ema_params, sparse_table, fin_c_eval, (calib_spec, var_spec), eval_pack, (case_lut_np, wh_np))
    print(
        f"[W138 Autopsy] {ns.run_key} | CE={autopsy['val_ce_t1']:.4f} (vocab={autopsy['vocab_only_ce']:.4f}, CPLM={autopsy['cplm_ce_gain_mnats']:+.1f}m) "
        f"| Top1={autopsy['top1_pct']:.2f}% Top5-Top1={autopsy['top5_minus_top1_pct']:.2f}% R_PR={autopsy['hidden_r_pr']:.1f} "
        f"| lam={autopsy['in_lambda_bi']:.2f}/{autopsy['in_lambda_tri']:.2f}/{autopsy['in_lambda_4g']:.2f}/{autopsy['in_lambda_skip']:.2f} "
        f"| g={autopsy['mean_g_bi']:.2f}±{autopsy['std_g_bi']:.2f}/{autopsy['mean_g_tri']:.2f}±{autopsy['std_g_tri']:.2f}/{autopsy['mean_g_4g']:.2f}±{autopsy['std_g_4g']:.2f}/{autopsy['mean_g_skip']:.2f}±{autopsy['std_g_skip']:.2f}",
        flush=True,
    )

    off_base, off_carry = None, None
    if int(args.smoke_steps) <= 0:
        hw_ema = prepare_wave137_step_weights(ema_params, None, fin_c_eval, calib_spec, eval_mode=True)
        eval_st = (hw_ema, sparse_table, None)
        off_base = evaluate_wave128_official_10m_tpu(base_eval_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), 4, 2048), v_valid, "baseline")
        print(f"[W138 TPU Cert] {ns.run_key} Off10M[baseline]={off_base['ce']:.6f} (PPL={off_base['ppl']:.2f}, Top1={off_base['top1']:.2f}%, {off_base['tok_per_s']:.0f} tok/s)", flush=True)
        off_carry = evaluate_wave128_official_10m_tpu(carry_eval_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), 4, 2048), v_valid, "carry_kv", init_carry_fn)
        print(f"[W138 TPU Cert] {ns.run_key} Off10M[carry_kv]={off_carry['ce']:.6f} (PPL={off_carry['ppl']:.2f}, Top1={off_carry['top1']:.2f}%, {off_carry['tok_per_s']:.0f} tok/s)", flush=True)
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
        "run_key": ns.run_key, "arm_id": plan.arm_id, "wave": "W138", "device_kind": dk,
        "arm_plan": asdict(plan), "lr_spec": asdict(lr_spec), "anvil_spec": asdict(anvil_spec),
        "calib_spec": asdict(calib_spec), "tst_spec": asdict(tst_spec), "variant_spec": asdict(var_spec),
        "case_canon_mapped_tokens": int(n_case_mapped),
        "params_breakdown": {**p_info, "sparse_table_params": sp_params},
        "flops_breakdown": f_info, "exact_strat_ht_flops_per_tok": round(f_exact, 1), "exact_strat_ht_ef": round(ef_exact, 4),
        "tokens_seen": int(tokens_seen), "steps": int(step), "copy_steps": int(final_copy_step), "skipped_nan_steps": skipped_nan,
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
    print(f"[W138 DONE] {ns.run_key} ({plan.arm_id}) ema={ema_final['val_ce']:.4f} StratEF={ef_exact:.4f} wall={train_wall_s/60:.1f}m", flush=True)
    return res


def _run_preflight_suite(args: argparse.Namespace) -> tuple[dict[str, bool], list[dict[str, Any]]]:
    """Probe worst-case HBM (`<= 29.0 GiB`) for `M1` (`Engram-L2`) & `M2` (`TST s=2` + `s=1` full-vocab)."""
    reports: list[dict[str, Any]] = []
    ok_map: dict[str, bool] = {}
    for aid, p_s2 in (("M1", False), ("M2", True)):
        plan, lr_s, anv, cal, tst, _ = resolve_wave138_arm_configs(aid)
        try:
            rep = run_wave138_preflight_probe(plan, (lr_s, anv, cal, tst), args, probe_s2_tps=p_s2)
        except Exception as exc:
            rep = {"arm_id": aid, "branch_note": plan.branch_note, "pass": False, "error": str(exc)}
            print(f"[W138 Preflight FAIL] {aid}: {exc}", flush=True)
        reports.append(rep)
        ok_map[aid] = bool(rep.get("pass", False))
    (args.out_dir / "w138_preflight_summary.json").write_text(json.dumps({"ok_map": ok_map, "probes": reports}, indent=2) + "\n", encoding="utf-8")
    return ok_map, reports


def main() -> None:
    """CLI entrypoint for Wave 138 autonomous pre-flight & `M1 -> M2 -> Auto-M3` execution (`<= 4.2h` cap)."""
    ap = argparse.ArgumentParser(description="Wave 138 128-Lane Engram-L2 & Leak-Free Quadrature TST Runner")
    ap.add_argument("--mode", type=str, default="arms", choices=WAVE138_VALID_MODES)
    ap.add_argument("--arm", type=str, default="M1", choices=WAVE138_VALID_ARMS)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--max-eval-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    ap.add_argument("--max-wall-hours", type=float, default=WAVE138_MAX_WALL_HOURS)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/w138_logs"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_sess = time.perf_counter()

    if args.mode == "preflight":
        _run_preflight_suite(args)
        return
    if args.mode == "single":
        plan, lr_s, anv, cal, tst, _ = resolve_wave138_arm_configs(args.arm)
        res = run_wave138_arm(plan, (lr_s, anv, cal, tst), args)
        (args.out_dir / f"w138_single_{args.arm}_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return

    ok_map, pf_reports = _run_preflight_suite(args)
    results: list[dict[str, Any]] = []
    res_m1: dict[str, Any] | None = None
    res_m2: dict[str, Any] | None = None
    max_s = float(args.max_wall_hours) * 3600.0

    if ok_map.get("M1") and (time.perf_counter() - t_sess) < (max_s - 3000.0):
        p1, lr1, a1, c1, t1, _ = resolve_wave138_arm_configs("M1")
        try:
            res_m1 = run_wave138_arm(p1, (lr1, a1, c1, t1), args)
            results.append(res_m1)
        except Exception as exc:
            print(f"[W138 SKIP] Arm M1 failed cleanly: {exc}", flush=True)

    if ok_map.get("M2") and (time.perf_counter() - t_sess) < (max_s - 3000.0):
        p2, lr2, a2, c2, t2, _ = resolve_wave138_arm_configs("M2")
        try:
            res_m2 = run_wave138_arm(p2, (lr2, a2, c2, t2), args)
            results.append(res_m2)
        except Exception as exc:
            print(f"[W138 SKIP] Arm M2 failed cleanly: {exc}", flush=True)

    m3_id, m3_reason = select_wave138_auto_m3_arm(res_m1, res_m2)
    print(f"[W138 Auto-M3 Decision] selected={m3_id} | {m3_reason}", flush=True)
    if (time.perf_counter() - t_sess) < (max_s - 3000.0):
        p3, lr3, a3, c3, t3, _ = resolve_wave138_arm_configs(m3_id)
        try:
            results.append(run_wave138_arm(p3, (lr3, a3, c3, t3), args))
        except Exception as exc:
            print(f"[W138 SKIP] Arm {m3_id} failed cleanly: {exc}", flush=True)
    else:
        print(f"[W138 Auto-M3 Gate] Skipped {m3_id} cleanly (elapsed={(time.perf_counter()-t_sess)/3600:.2f}h near {args.max_wall_hours:.1f}h cap)", flush=True)

    (args.out_dir / "w138_arms_summary.json").write_text(
        json.dumps({"mode": "arms", "auto_m3_selected": m3_id, "auto_m3_reason": m3_reason, "preflight": pf_reports, "arms": [r["run_key"] for r in results], "results": results}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
