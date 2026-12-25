#!/usr/bin/env python3
"""Wave 144 Autonomous TPU Runner (`EXPERIMENT_PLAN_163.md`).

Executes `S1 (Zero-Init G1-MLP r=16 on full 1536r QuadKerr)` -> `S2 (Contextualized Engram-L7 4g->768d pre-readout
injection, 20.43 GB iso-HBM)` -> `Auto-S3 (Branch A: Stack S1+S2 if both beat Q1; else Branch B: 12L x 640, 1024r MLP,
12xVE, 16.0M x (256,128,128,128) = 20.48 GB iso-HBM on winner of {Q1, S1, S2})` at exact `0.2250 +/- 0.002` Strat-HT
EF (logging BOTH `exact_strat_ht_ef` and `all_in_ef`) with in-TPU Official `10.49M` FineWeb Shard-0 `baseline` &
`carry_kv` cert and `<= 4.8h` cap.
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
    WAVE135_J1_FULL_VOCAB_TAU,
    WAVE135_SPLIT_SPARSE_ROWS,
    WAVE135_SSSL_WINDOW_STAGES,
)
from qdlblocks_jax.wave136_moe_and_sparse import retract_wave136_real_stiefel_ema  # noqa: E402
from qdlblocks_jax.wave137_moe8_and_engram import build_gf2_walsh128_codebook_np  # noqa: E402
from qdlblocks_jax.wave138_quad_tst_and_decoupled_cplm import WAVE138_SPARSE_GATE_BASE_ADAM_LR  # noqa: E402
from qdlblocks_jax.wave139_eval_and_autopsy import evaluate_wave139_official_10m_tpu  # noqa: E402
from qdlblocks_jax.wave140_canon_and_dual_engram import probe_wave140_sparse_rms  # noqa: E402
from qdlblocks_jax.wave142_cwd25_mhc_and_glu import (  # noqa: E402
    WAVE142_ADAMW_TABLE_WD,
    WAVE142_ANVIL_WD_MULT_2P5X,
    WAVE142_UNGATED_MLP_REAL_DIM,
)
from qdlblocks_jax.wave144_eval_and_autopsy import (  # noqa: E402
    make_wave144_tpu_eval_fns,
    run_wave144_full_autopsy,
)
from qdlblocks_jax.wave144_g1mlp_engraml7_12l640 import (  # noqa: E402
    WAVE144_G1_MLP_RANK,
    Wave144Spec,
    build_wave144_jax_train_state,
    compute_wave144_per_component_flops_per_token,
    init_wave144_jax_params,
    init_wave144_sparse_table,
    make_wave144_jax_train_step,
    prepare_wave144_step_weights,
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
# Synchronized with EXPERIMENT_PLAN_163.md Section 2
# ==============================================================================
WAVE144_TARGET_STRAT_HT_EF: float = 0.2250
WAVE144_MAX_HBM_GIB: float = 29.0
WAVE144_MAX_WALL_HOURS: float = 4.8
WAVE144_BASE_NUM_LAYERS: int = 8
WAVE144_BASE_D_C: int = 384
WAVE144_BASE_N_HEADS: int = 6
WAVE144_S3B_NUM_LAYERS: int = 12
WAVE144_S3B_D_C: int = 320
WAVE144_S3B_N_HEADS: int = 4
WAVE144_S3B_MLP_DIM: int = 1024
WAVE144_S3B_SPARSE_ROWS: int = 16_000_000
WAVE144_COOLDOWN_FRAC: float = 0.65
WAVE144_SPARSE_WD: float = 0.001
WAVE144_MAX_SHARDS_CAP: int = 12
WAVE144_Q1_BASE_CE: float = 3.356143
WAVE144_Q1_CARRY_CE: float = 3.316025
WAVE144_MIN_GAIN_MNATS: float = 2.0
WAVE144_MAX_REGRESS_MNATS: float = 1.5
WAVE144_VALID_MODES: tuple[str, ...] = ("preflight", "arms", "single")
WAVE144_VALID_ARMS: tuple[str, ...] = (
    "S1",
    "S2",
    "S3_A_STACK",
    "S3_B_12L640_Q1",
    "S3_B_12L640_S1",
    "S3_B_12L640_S2",
)


@dataclass(frozen=True)
class Wave144Geom:
    """Immutable geometry specification for Wave 144 (`8L × 768` vs `12L × 640`, `6` fields <= 8)."""

    num_layers: int
    d_c: int
    n_heads: int
    mlp_real_dim: int
    num_ve_banks: int
    sparse_rows: int


@dataclass(frozen=True)
class Wave144ArmPlan:
    """Declarative specification for one Wave 144 arm (`7` fields <= 8, Rule 2)."""

    arm_id: str
    run_key: str
    window_stages: str
    geom: Wave144Geom
    target_tokens: int
    num_shards: int
    branch_note: str


def _make_w144_ns(
    plan: Wave144ArmPlan,
    lr_spec: Wave129OptimScheduleSpec,
    args: argparse.Namespace,
) -> argparse.Namespace:
    g = plan.geom
    return argparse.Namespace(
        run_key=plan.run_key, wave_id="W144", plan_id="EXPERIMENT_PLAN_163",
        num_layers=int(g.num_layers), d_c=int(g.d_c), n_heads=int(g.n_heads), mlp_expansion=3.0,
        attn_real_dim=512, attn_complex_heads=4, mlp_real_dim=int(g.mlp_real_dim),
        block_q=WAVE128_DEFAULT_BLOCK_Q, block_k=WAVE128_DEFAULT_BLOCK_K,
        vac_scale=0.005, mlp_qt_mode="qt3_all_int8", mtp_skip_tau=WAVE134_DEFAULT_MTP_SKIP_TAU,
        readout_kind="flat_homodyne", sampled_neg_k=WAVE131_SAMPLED_K, full_vocab_tau=WAVE135_J1_FULL_VOCAB_TAU,
        packing_mode="eos_best_fit", sparse_rows=int(g.sparse_rows),
        sparse_lr=float(lr_spec.sparse_lr), sparse_out_lambda_init=0.05, num_ve_banks=int(g.num_ve_banks), rope_base=4096.0,
        window_stages=str(plan.window_stages), mtp_weight=WAVE128_DEFAULT_MTP_WEIGHT,
        muon_lr=float(lr_spec.muon_lr), adam_lr=WAVE138_SPARSE_GATE_BASE_ADAM_LR, muon_wd=WAVE128_DEFAULT_MUON_WD,
        wsd_cooldown_frac=WAVE144_COOLDOWN_FRAC, min_lr_ratio=WAVE128_DEFAULT_MIN_LR_RATIO,
        decay_shape="linear", lr_scale_mode="coupled", batch_stages=WAVE128_DEFAULT_BATCH_STAGES,
        emeans_refresh_tau=0.0, base_micro_batch=2, target_tokens=int(plan.target_tokens),
        num_shards=int(plan.num_shards), eval_every_tokens=100_000_000,
        save_every_tokens=0, resume_ckpt=None, log_every=int(args.log_every), smoke_steps=int(args.smoke_steps),
        ckpt_dir=Path("/tmp/w144_ckpts"), json_out=args.out_dir / f"{plan.run_key}.json",
    )


def resolve_wave144_arm_configs(
    arm_id: str,
) -> tuple[Wave144ArmPlan, Wave129OptimScheduleSpec, Wave130Anvil2Spec, Wave130CalibSpec, Wave144Spec, dict[str, Any]]:
    """Resolve Wave 144 arm configs with exact `0.2250 +/- 0.002` Strat-HT EF token budgets (`1` arg)."""
    aid = str(arm_id).upper()
    if aid not in WAVE144_VALID_ARMS:
        raise ValueError(f"Unknown Wave 144 arm_id={arm_id!r}; expected {WAVE144_VALID_ARMS}")
    lr_spec = WAVE129_STAGE1_ARMS["L0"]
    anvil_spec = Wave130Anvil2Spec(muon_variant="anvil2")
    calib_spec = Wave130CalibSpec(
        sparse_bypass_mode="x0_only", sparse_per_hit_wd=WAVE144_SPARSE_WD,
        born_floor_mult=1.0, sparse_min_mult=WAVE134_DEFAULT_SPARSE_MIN_MULT,
        ema_start_tau=WAVE130_TAIL_EMA_START_TAU,
    )
    is_12l = aid.startswith("S3_B_12L640")
    geom = (
        Wave144Geom(WAVE144_S3B_NUM_LAYERS, WAVE144_S3B_D_C, WAVE144_S3B_N_HEADS, WAVE144_S3B_MLP_DIM, WAVE144_S3B_NUM_LAYERS, WAVE144_S3B_SPARSE_ROWS)
        if is_12l
        else Wave144Geom(WAVE144_BASE_NUM_LAYERS, WAVE144_BASE_D_C, WAVE144_BASE_N_HEADS, WAVE142_UNGATED_MLP_REAL_DIM, WAVE144_BASE_NUM_LAYERS, WAVE135_SPLIT_SPARSE_ROWS)
    )
    use_g1_mlp = aid in ("S1", "S3_A_STACK", "S3_B_12L640_S1")
    use_l7 = aid in ("S2", "S3_A_STACK", "S3_B_12L640_S2")
    spec = Wave144Spec(
        enable_g1_mlp=use_g1_mlp,
        g1_mlp_rank=WAVE144_G1_MLP_RANK,
        enable_engram_l7=use_l7,
        anvil_wd_mult=WAVE142_ANVIL_WD_MULT_2P5X,
        vocab_wd=WAVE142_ADAMW_TABLE_WD,
        phase_wd=WAVE142_ADAMW_TABLE_WD,
    )
    meta_map = {
        "S1": ("w144_s1_g1_mlp_r16", "G1MLPr16_Full1536r_on_Q1"),
        "S2": ("w144_s2_engram_l7_pre_readout", "EngramL7_4gTo768d_on_Q1"),
        "S3_A_STACK": ("w144_s3_auto_branch", "Stack_G1MLPr16_plus_EngramL7"),
        "S3_B_12L640_Q1": ("w144_s3_auto_branch", "12Lx640_16M_on_Q1"),
        "S3_B_12L640_S1": ("w144_s3_auto_branch", "12Lx640_16M_on_S1_G1MLP"),
        "S3_B_12L640_S2": ("w144_s3_auto_branch", "12Lx640_16M_on_S2_EngramL7"),
    }
    rk, note = meta_map[aid]
    tmp_plan = Wave144ArmPlan(aid, rk, WAVE135_SSSL_WINDOW_STAGES, geom, 940_000_000, 12, note)
    tmp_args = argparse.Namespace(log_every=200, smoke_steps=0, out_dir=Path("/tmp"))
    w128_ref = _build_w128_cfg(_make_w144_ns(tmp_plan, lr_spec, tmp_args), (False, 2, 2048, 256, "3:1"), 0.25)
    f_info = compute_wave144_per_component_flops_per_token(w128_ref, spec, seq_len=2048, batch_tokens=65_536)
    f_exact = float(f_info["exact_strat_ht_flops_per_tok"])
    tok_m = int(round((WAVE144_TARGET_STRAT_HT_EF * 1.0e18 / max(1.0, f_exact)) / 1.0e6))
    target_toks = tok_m * 1_000_000
    num_shards = min(WAVE144_MAX_SHARDS_CAP, max(10, int(math.ceil(float(target_toks) / 90_000_000.0)) + 1))
    plan = Wave144ArmPlan(aid, rk, WAVE135_SSSL_WINDOW_STAGES, geom, target_toks, num_shards, note)
    return plan, lr_spec, anvil_spec, calib_spec, spec, f_info


def _beats_q1(res: dict[str, Any] | None) -> tuple[bool, float, float]:
    if not res or (not res.get("official_10m_baseline")) or (not res.get("official_10m_carry_kv")):
        return False, -99.0, -99.0
    gb_m = (WAVE144_Q1_BASE_CE - float(res["official_10m_baseline"]["ce"])) * 1000.0
    gc_m = (WAVE144_Q1_CARRY_CE - float(res["official_10m_carry_kv"]["ce"])) * 1000.0
    win_b = (gb_m >= WAVE144_MIN_GAIN_MNATS) and (gc_m >= -WAVE144_MAX_REGRESS_MNATS)
    win_c = (gc_m >= WAVE144_MIN_GAIN_MNATS) and (gb_m >= -WAVE144_MAX_REGRESS_MNATS)
    return (win_b or win_c), gb_m, gc_m


def select_wave144_s3_arm(res_s1: dict[str, Any] | None, res_s2: dict[str, Any] | None) -> tuple[str, str]:
    """Select Arm S3 (`S3_A_STACK` if BOTH S1 & S2 beat Q1; else `12L × 640` on single winner of `{Q1, S1, S2}`)."""
    s1_won, gb1, gc1 = _beats_q1(res_s1)
    s2_won, gb2, gc2 = _beats_q1(res_s2)
    if s1_won and s2_won:
        return "S3_A_STACK", f"Branch A Stack S1+S2 (S1={gb1:+.2f}m/{gc1:+.2f}m, S2={gb2:+.2f}m/{gc2:+.2f}m)"
    if s1_won:
        return "S3_B_12L640_S1", f"Branch B 12Lx640 on S1 (S1={gb1:+.2f}m/{gc1:+.2f}m won; S2={gb2:+.2f}m/{gc2:+.2f}m)"
    if s2_won:
        return "S3_B_12L640_S2", f"Branch B 12Lx640 on S2 (S2={gb2:+.2f}m/{gc2:+.2f}m won; S1={gb1:+.2f}m/{gc1:+.2f}m)"
    return "S3_B_12L640_Q1", f"Branch B 12Lx640 on Q1 (neither beat Q1: S1={gb1:+.2f}m/{gc1:+.2f}m, S2={gb2:+.2f}m/{gc2:+.2f}m)"


def _eval_rep64k_w144_jax(
    params: dict[str, Any],
    sparse_table: tuple[Any, ...],
    base_eval_fn: Any,
    cfgs: tuple[Any, Wave130CalibSpec],
    eval_pack: tuple[np.ndarray, np.ndarray],
) -> dict[str, float]:
    fin_c_eval, calib_spec = cfgs
    x_np, y_np = eval_pack
    hw = prepare_wave144_step_weights(params, None, fin_c_eval, calib_spec, eval_mode=True)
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


def run_wave144_preflight_probe(
    plan: Wave144ArmPlan,
    specs: tuple[Wave129OptimScheduleSpec, Wave130Anvil2Spec, Wave130CalibSpec, Wave144Spec],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """1-step worst-case full-vocab HBM (`<= 29.0 GiB`) + throughput preflight probe (`3` args)."""
    lr_spec, anvil_spec, calib_spec, spec = specs
    ns = _make_w144_ns(plan, lr_spec, args)
    w128_cfg = _build_w128_cfg(ns, (False, 2, 2048, 256, "3:1"), float(ns.mtp_weight))
    b109 = unwrap_w128_to_w109_cfg(w128_cfg)
    case_lut_np, _ = build_gpt2_case_canonical_lut(int(b109.readout_cfg.vocab_pad), int(b109.readout_cfg.vocab_size))
    wh_np = build_gf2_walsh128_codebook_np(int(b109.readout_cfg.vocab_pad))
    case_dev, wh_dev = jnp.asarray(case_lut_np, dtype=jnp.int32), jnp.asarray(wh_np, dtype=jnp.bfloat16)

    params = init_wave144_jax_params(w128_cfg, spec, seed=WAVE109_DEFAULT_SEED)
    sparse_table = init_wave144_sparse_table(w128_cfg)
    opt_state, opt_meta = build_wave144_jax_train_state(params, w128_cfg, lr_spec, anvil_spec, calib_spec, spec, muon_wd=float(ns.muon_wd))

    rng = np.random.default_rng(1440)
    x_d = jnp.asarray(rng.integers(0, 50_000, size=(16, 2, 2048), dtype=np.int32))
    y_d = jnp.asarray(rng.integers(0, 50_000, size=(16, 2, 2048), dtype=np.int32))
    sc_full = (jnp.array(0.5, dtype=jnp.float32), jnp.ones((5,), dtype=jnp.float32), jnp.asarray([1.0, 0.0, 0.5], dtype=jnp.float32), jax.random.PRNGKey(144))

    t0 = time.perf_counter()
    step_full = make_wave144_jax_train_step(w128_cfg, calib_spec, spec, opt_meta, step_flags=(False, False))
    params, sparse_table, opt_state, out = step_full(params, sparse_table, opt_state, (x_d, y_d), sc_full, (case_dev, wh_dev))
    jax.block_until_ready(out[0])
    loss_f = float(out[0])
    peak_hbm = float((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)) / float(1024 ** 3)
    tb0 = time.perf_counter()
    for bi in range(2):
        sc_i = (sc_full[0], sc_full[1], sc_full[2], jax.random.PRNGKey(145 + bi))
        params, sparse_table, opt_state, out = step_full(params, sparse_table, opt_state, (x_d, y_d), sc_i, (case_dev, wh_dev))
    jax.block_until_ready(out[0])
    full_tps = float(2 * 65_536) / max(1.0e-3, time.perf_counter() - tb0)
    del step_full

    pass_ok = (peak_hbm <= WAVE144_MAX_HBM_GIB) and math.isfinite(loss_f)
    rep = {
        "arm_id": plan.arm_id, "branch_note": plan.branch_note, "num_layers": int(plan.geom.num_layers),
        "d_real": 2 * int(plan.geom.d_c), "enable_g1_mlp": bool(spec.enable_g1_mlp),
        "enable_engram_l7": bool(spec.enable_engram_l7), "peak_hbm_gib": round(peak_hbm, 3),
        "loss": round(loss_f, 4), "full_vocab_tok_per_s": round(full_tps, 1),
        "compile_and_step_s": round(time.perf_counter() - t0, 1), "pass": bool(pass_ok),
    }
    print(f"[W144 Preflight] {plan.arm_id} ({plan.branch_note}) hbm={peak_hbm:.2f}GiB full_tps={full_tps:.0f} loss={loss_f:.4f} pass={pass_ok}", flush=True)
    del params, sparse_table, opt_state, x_d, y_d, case_dev, wh_dev
    gc.collect()
    if HAS_JAX:
        jax.clear_caches()
    return rep


def run_wave144_arm(
    plan: Wave144ArmPlan,
    specs: tuple[Wave129OptimScheduleSpec, Wave130Anvil2Spec, Wave130CalibSpec, Wave144Spec],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Execute one full Wave 144 arm with `EMA@70%`, autopsy, & in-TPU Official `10.49M` cert (`3` args)."""
    lr_spec, anvil_spec, calib_spec, spec = specs
    ns = _make_w144_ns(plan, lr_spec, args)
    w128_eval = _build_w128_cfg(ns, (False, 2, 2048, 256, "3:1"), float(ns.mtp_weight))
    w109_eval = unwrap_w128_to_w109_cfg(w128_eval)
    f_info = compute_wave144_per_component_flops_per_token(w128_eval, spec, seq_len=2048, batch_tokens=65_536)
    d_real = 2 * int(plan.geom.d_c)
    print(
        f"[W144 FLOP Audit] {ns.run_key} ({plan.branch_note}, {plan.geom.num_layers}Lx{d_real}w, {plan.target_tokens/1e6:.0f}M tok): "
        f"StratHT={f_info['exact_strat_ht_flops_per_tok']/1e6:.2f} MF/tok | AllIn={f_info['all_in_flops_per_tok']/1e6:.2f} MF/tok | "
        f"G1MLP={f_info['g1_mlp_fb_flops_per_tok']/1e6:.2f}M EngramL7={f_info['engram_l7_fb_flops_per_tok']/1e6:.2f}M rows={plan.geom.sparse_rows/1e6:.1f}M",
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

    params = init_wave144_jax_params(w128_eval, spec, seed=WAVE109_DEFAULT_SEED)
    sparse_table = init_wave144_sparse_table(w128_eval)
    p_info = count_wave109_parameter_breakdown(params, None)
    sp_params = int(w128_eval.sparse_rows) * d_real
    opt_state, opt_meta = build_wave144_jax_train_state(
        params, w128_eval, lr_spec, anvil_spec, calib_spec, spec, muon_wd=float(ns.muon_wd)
    )

    ema_start = int(round(float(calib_spec.ema_start_tau) * float(ns.target_tokens)))
    ema_off = Wave109AsyncManifoldCPUEmaOffloader(horizon_tokens=WAVE109_EMA_HORIZON_TOKENS, async_enabled=True)
    ema_seeded = False

    if (not DEFAULT_FINEWEB_VAL_PATH.exists()) or DEFAULT_FINEWEB_VAL_PATH.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    eval_pack = load_rep64k_or_synthetic_pack(REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=v_valid, val_shard_path=DEFAULT_FINEWEB_VAL_PATH)
    fin_c_eval = _build_w128_cfg(ns, (False, 2, 2048, fin_win, fin_pat), 0.0)
    base_eval_fn, carry_eval_fn, init_carry_fn = make_wave144_tpu_eval_fns(fin_c_eval, calib_spec, spec, (case_lut_np, wh_np))

    step0_metrics = run_step0_zero_peek_eval(
        lambda: _eval_rep64k_w144_jax(params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
    )

    shard_paths = ensure_wave109_fineweb_shards_cached(max_shards=int(ns.num_shards))
    streamer = EOSBestFitMultiShardStreamer(shard_paths=shard_paths)

    intent = ExperimentIntentSpec(
        run_key=ns.run_key, wave_id="W144", plan_id="EXPERIMENT_PLAN_163", task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 144 {plan.arm_id} ({plan.branch_note}): {plan.geom.num_layers}Lx{d_real}w {plan.target_tokens/1e6:.0f}M tok @ exact 0.225 Strat-HT EF",
        architecture_summary=f"Wave144[{plan.geom.num_layers}L,{d_real}w,{plan.branch_note}]",
        hardware_budget=f"{dk} ({peak_tf:.0f} TF)", batch_size=32, seq_len=2048,
        total_steps=max(1, int(ns.target_tokens) // 32_768), target_tokens_M=round(float(ns.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"] + sp_params) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=int(ns.d_c), num_layers=int(plan.geom.num_layers),
        schedule=f"w144_{plan.arm_id.lower()}_g1m{int(spec.enable_g1_mlp)}_l7{int(spec.enable_engram_l7)}",
    )
    logger = StandardizedExperimentLogger(intent)
    print(format_intent_header_block(intent), end="", flush=True)
    logger.log_eval(0, {**step0_metrics, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek_verified": True})

    compiled_cache: dict[tuple[Any, ...], Any] = {}
    prefetcher: AsyncDeviceBatchPrefetcher | None = None
    active_shape: tuple[int, int, int] | None = None
    step, tokens_seen, steps_ran = 0, 0, 0
    next_ema_tok = max(ema_start, WAVE130_TAIL_EMA_UPDATE_TOKENS)
    next_eval_tok = int(ns.eval_every_tokens)
    eval_history, step_tps_window, grad_ratios, peak_hbm_gib = [], [], [], 0.0
    final_nz_frac = 0.0
    t_run_start = time.perf_counter()
    t_win_start, win_tokens, win_excl_s = t_run_start, 0, 0.0
    rng_key = jax.random.PRNGKey(WAVE109_DEFAULT_SEED + 144)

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
                prefetcher = AsyncDeviceBatchPrefetcher(
                    lambda st, m, t, g: _sample_micro_batch_np(streamer, st, m, t, g),
                    step, shp_key, rem_s, queue_depth=WAVE108_PREFETCH_QUEUE_DEPTH,
                )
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
                compiled_cache[bkt_key] = make_wave144_jax_train_step(
                    _build_w128_cfg(ns, (False, mb, seq_t, win_cur, pat_cur), float(ns.mtp_weight)),
                    calib_spec, spec, opt_meta, step_flags=(enable_mtp, use_samp),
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
                print(f"[W144 Compile] {ns.run_key} bkt={bkt_key} ({time.perf_counter()-t_c0:.1f}s) | hbm={peak_hbm_gib:.2f}GiB | loss={float(loss_arr):.4f}", flush=True)
            else:
                win_tokens += step_toks

            if (not ema_seeded) and tokens_seen >= ema_start:
                ema_off.update(params, tokens_seen=tokens_seen)
                ema_seeded = True
                next_ema_tok = tokens_seen + WAVE130_TAIL_EMA_UPDATE_TOKENS
                print(f"[W144 EMA@70% Seeded @ {tokens_seen/1e6:.2f}M] {ns.run_key} (tau={prog:.3f})", flush=True)
            elif ema_seeded and (tokens_seen >= next_ema_tok or tokens_seen >= int(ns.target_tokens)):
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
                ext = f" lam={d_np[4]:.1f}/{d_np[5]:.1f}/{d_np[6]:.1f}/{d_np[7]:.1f} g1={d_np[8]:.2f}±{d_np[9]:.2f}"
                if bool(spec.enable_g1_mlp):
                    ext += f" g1m={d_np[12]:.2f}±{d_np[13]:.2f}"
                print(
                    f"step={step:5d} tok={tokens_seen:10d} B={step_toks//1024:3d}K tau={prog:.3f} lr_m={lr_eff:.4f} sp_m={lr_sp_eff:.3f} "
                    f"samp={int(use_samp)} nz={final_nz_frac:.3f} loss={loss_f:.4f}{ext} beta={beta_eff:.2f} gam={gam_m:.1f} tps={tps_w:.0f} skip={int(opt_state['skipped_steps'])}",
                    flush=True,
                )
                logger.log_step(step, loss_f, tps_w, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

            if tokens_seen >= next_eval_tok and tokens_seen < int(ns.target_tokens):
                t_e0 = time.perf_counter()
                ev = _eval_rep64k_w144_jax(params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
                sp_r = probe_wave140_sparse_rms(sparse_table, "engram4_x0_l2")
                win_excl_s += time.perf_counter() - t_e0
                eval_history.append({"step": step, "tokens_seen": tokens_seen, **ev, **sp_r})
                logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
                print(f"[W144 Eval @ step {step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} Top1={ev['val_top1']:.2f}% sp_rms={sp_r['table_rms']:.5f}", flush=True)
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

    if not ema_seeded:
        ema_off.update(params, tokens_seen=tokens_seen)
    ema_off.wait_pending()
    ema_params = retract_wave136_real_stiefel_ema(ema_off.export_params())
    ema_off.close()

    final_sp_info = probe_wave140_sparse_rms(sparse_table, "engram4_x0_l2")
    raw_final = _eval_rep64k_w144_jax(params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
    ema_final = _eval_rep64k_w144_jax(ema_params, sparse_table, base_eval_fn, (fin_c_eval, calib_spec), eval_pack)
    print(f"[W144 EMA@70%] {ns.run_key} | raw={raw_final['val_ce']:.4f} ema70={ema_final['val_ce']:.4f}", flush=True)
    del params
    gc.collect()

    autopsy = run_wave144_full_autopsy(ema_params, sparse_table, fin_c_eval, (calib_spec, spec), eval_pack, (case_lut_np, wh_np))
    pr = autopsy["param_rms_breakdown"]
    print(
        f"[W144 ParamRMS] {ns.run_key} | trunk_free={pr['trunk_anvil2_free_rms']:.5f} w_vocab={pr['w_vocab_rms']:.5f} "
        f"w_embed={pr['w_embed_rms']:.5f} ve={pr['ve_8x_rms']:.5f} stiefel_up={pr['stiefel_up_rms']:.5f}",
        flush=True,
    )
    extra_log = ""
    if bool(spec.enable_g1_mlp):
        ms = [f"{r['mean']:.2f}" for r in autopsy["g1_mlp_gate_per_layer"]]
        extra_log += f" | g1_mlp_means=[{','.join(ms)}]"
    if bool(spec.enable_engram_l7):
        extra_log += f" | l7(lam4g={autopsy['in_lambda_4g']:.2f} g4g={autopsy['mean_g_4g']:.2f}±{autopsy['std_g_4g']:.2f} proj_rms={autopsy['engram_l7_proj_rms']:.4f})"
    print(
        f"[W144 Autopsy] {ns.run_key} (ema70) | CE={autopsy['val_ce_t1']:.4f} (vocab={autopsy['vocab_only_ce']:.4f}, CPLM={autopsy['cplm_ce_gain_mnats']:+.1f}m) "
        f"| Top1={autopsy['top1_pct']:.2f}% R_PR={autopsy['hidden_r_pr']:.1f} ECE={autopsy['ece_top1_pct']:+.2f}%{extra_log}",
        flush=True,
    )

    off_base, off_carry = None, None
    if int(args.smoke_steps) <= 0:
        hw_b = prepare_wave144_step_weights(ema_params, None, fin_c_eval, calib_spec, eval_mode=True)
        eval_st = (hw_b, sparse_table, None)
        off_base = evaluate_wave139_official_10m_tpu(base_eval_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), 4, 2048), v_valid, "baseline")
        print(f"[W144 TPU Cert] {ns.run_key} Off10M[baseline]={off_base['ce']:.6f} (p0..255={off_base['ce_pos_0_255']:.4f}, p256..={off_base['ce_pos_256_2047']:.4f}, Top1={off_base['top1']:.2f}%)", flush=True)
        off_carry = evaluate_wave139_official_10m_tpu(carry_eval_fn, eval_st, DEFAULT_FINEWEB_VAL_PATH, (int(args.max_eval_tokens), 4, 2048), v_valid, "carry_kv", init_carry_fn)
        print(f"[W144 TPU Cert] {ns.run_key} Off10M[carry_kv]={off_carry['ce']:.6f} (p0..255={off_carry['ce_pos_0_255']:.4f}, p256..={off_carry['ce_pos_256_2047']:.4f}, Top1={off_carry['top1']:.2f}%)", flush=True)
        del hw_b, eval_st

    steady_tps = float(np.median(step_tps_window[-8:])) if step_tps_window else 0.0
    f_exact, f_all_in = float(f_info["exact_strat_ht_flops_per_tok"]), float(f_info["all_in_flops_per_tok"])
    ef_exact, ef_all_in = f_exact * float(tokens_seen) / 1.0e18, f_all_in * float(tokens_seen) / 1.0e18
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
        "run_key": ns.run_key, "arm_id": plan.arm_id, "wave": "W144", "device_kind": dk,
        "arm_plan": asdict(plan), "lr_spec": asdict(lr_spec), "anvil_spec": asdict(anvil_spec),
        "calib_spec": asdict(calib_spec), "wave144_spec": asdict(spec),
        "case_canon_mapped_tokens": int(n_case_mapped),
        "params_breakdown": {**p_info, "sparse_table_params": sp_params},
        "flops_breakdown": f_info,
        "exact_strat_ht_flops_per_tok": round(f_exact, 1), "exact_strat_ht_ef": round(ef_exact, 4),
        "all_in_flops_per_tok": round(f_all_in, 1), "all_in_ef": round(ef_all_in, 4),
        "tokens_seen": int(tokens_seen), "steps": int(step), "skipped_nan_steps": skipped_nan,
        "train_wall_s": round(train_wall_s, 2), "total_wall_s": round(time.perf_counter() - t_run_start, 2),
        "steady_tok_per_s": round(steady_tps, 2), "model_mfu_pct": round(mfu_pct, 3), "peak_hbm_gib": round(peak_hbm_gib, 3),
        "final_nonzero_upd_frac": round(final_nz_frac, 5), **final_sp_info,
        "param_rms_breakdown": pr,
        "grad_norm_ratio_summary": gn_summary,
        "iso_ema_final": compute_manifold_orthogonality_errors(ema_params),
        "rep64k_step0": step0_metrics,
        "rep64k_final_raw": raw_final, "rep64k_ema_final": ema_final,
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
    print(f"[W144 DONE] {ns.run_key} ({plan.arm_id}) ema70={ema_final['val_ce']:.4f} StratEF={ef_exact:.4f} AllInEF={ef_all_in:.4f} wall={train_wall_s/60:.1f}m", flush=True)
    return res


def _run_preflight_suite(args: argparse.Namespace) -> tuple[dict[str, bool], list[dict[str, Any]]]:
    """Probe worst-case full-vocab HBM (`<= 29.0 GiB`) across `S1`, `S2`, `S3_A_STACK`, & `S3_B_12L640_Q1`."""
    reports: list[dict[str, Any]] = []
    ok_map: dict[str, bool] = {}
    for aid in ("S1", "S2", "S3_A_STACK", "S3_B_12L640_Q1"):
        plan, lr_s, anv, cal, sp, _ = resolve_wave144_arm_configs(aid)
        try:
            rep = run_wave144_preflight_probe(plan, (lr_s, anv, cal, sp), args)
        except Exception as exc:
            rep = {"arm_id": aid, "branch_note": plan.branch_note, "pass": False, "error": str(exc)}
            print(f"[W144 Preflight FAIL] {aid}: {exc}", flush=True)
        reports.append(rep)
        ok_map[aid] = bool(rep.get("pass", False))
    (args.out_dir / "w144_preflight_summary.json").write_text(json.dumps({"ok_map": ok_map, "probes": reports}, indent=2) + "\n", encoding="utf-8")
    return ok_map, reports


def main() -> None:
    """CLI entrypoint for Wave 144 autonomous pre-flight & `S1 -> S2 -> Auto-S3` execution (`<= 4.8h` cap)."""
    ap = argparse.ArgumentParser(description="Wave 144 G1-MLP r=16, Engram-L7, & 12Lx640 Architecture Suite Runner")
    ap.add_argument("--mode", type=str, default="arms", choices=WAVE144_VALID_MODES)
    ap.add_argument("--arm", type=str, default="S1", choices=WAVE144_VALID_ARMS)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--max-eval-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    ap.add_argument("--max-wall-hours", type=float, default=WAVE144_MAX_WALL_HOURS)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/w144_logs"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_sess = time.perf_counter()

    if args.mode == "preflight":
        _run_preflight_suite(args)
        return
    if args.mode == "single":
        plan, lr_s, anv, cal, sp, _ = resolve_wave144_arm_configs(args.arm)
        res = run_wave144_arm(plan, (lr_s, anv, cal, sp), args)
        (args.out_dir / f"w144_single_{args.arm}_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return

    ok_map, pf_reports = _run_preflight_suite(args)
    results: list[dict[str, Any]] = []
    res_s1: dict[str, Any] | None = None
    res_s2: dict[str, Any] | None = None
    max_s = float(args.max_wall_hours) * 3600.0

    if ok_map.get("S1") and (time.perf_counter() - t_sess) < (max_s - 2400.0):
        p1, lr1, a1, c1, s1, _ = resolve_wave144_arm_configs("S1")
        try:
            res_s1 = run_wave144_arm(p1, (lr1, a1, c1, s1), args)
            results.append(res_s1)
        except Exception as exc:
            print(f"[W144 SKIP] Arm S1 failed cleanly: {exc}", flush=True)

    if ok_map.get("S2") and (time.perf_counter() - t_sess) < (max_s - 2400.0):
        p2, lr2, a2, c2, s2, _ = resolve_wave144_arm_configs("S2")
        try:
            res_s2 = run_wave144_arm(p2, (lr2, a2, c2, s2), args)
            results.append(res_s2)
        except Exception as exc:
            print(f"[W144 SKIP] Arm S2 failed cleanly: {exc}", flush=True)

    s3_id, s3_reason = select_wave144_s3_arm(res_s1, res_s2)
    print(f"[W144 Auto-S3 Decision] selected={s3_id} | {s3_reason}", flush=True)
    s3_pf_key = "S3_A_STACK" if s3_id == "S3_A_STACK" else "S3_B_12L640_Q1"
    s3_pf_ok = bool(ok_map.get(s3_pf_key))
    if s3_pf_ok and (time.perf_counter() - t_sess) < (max_s - 2400.0):
        p3, lr3, a3, c3, s3, _ = resolve_wave144_arm_configs(s3_id)
        try:
            results.append(run_wave144_arm(p3, (lr3, a3, c3, s3), args))
        except Exception as exc:
            print(f"[W144 SKIP] Arm {s3_id} failed cleanly: {exc}", flush=True)
    else:
        print(f"[W144 Auto-S3 Gate] Skipped {s3_id} cleanly (preflight={s3_pf_ok}, elapsed={(time.perf_counter()-t_sess)/3600:.2f}h)", flush=True)

    (args.out_dir / "w144_arms_summary.json").write_text(
        json.dumps(
            {"mode": "arms", "s3_selected": s3_id, "s3_reason": s3_reason,
             "preflight": pf_reports, "arms": [r["run_key"] for r in results], "results": results},
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
