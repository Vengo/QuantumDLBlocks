#!/usr/bin/env python3
"""Wave 109 Unified TPU Runner (`Track B Tier-1` & `Track A 8L×768`) with 4-Part MFU Fix & `.resume.pt`.

When to Use This Script:
- Execute Wave 109 (`EXPERIMENT_PLAN_129.md`) Track B Tier-1 `250M`-token ablations `(a)`–`(d)`,
  `8L×768` MQAR-32 diagnostic training runs, MFU-fix verification (`--smoke-steps`), and the gated
  multi-billion-token Track A `8L×768` (`2.86B–3.21B`) push on Colab TPU `v6e-1` / `v5e-1`.

Why It Was Built & Provenance (`Wave 109` / `EXPERIMENT_PLAN_129.md` / Rule 6):
- Eliminates all 4 root causes of Wave 108's `-27.1%` live `8L×768` MFU drop (`46.0k -> 33.5k tok/s`):
  1. Uses `Wave109AsyncManifoldCPUEmaOffloader` (ONE coalesced `jax.device_get` + background
     `ThreadPoolExecutor(1)` CPU EMA at `>= 2,097,152`-token cadence).
  2. Eliminates per-step `jax.block_until_ready(xc_cap)` stalls (`k_capture` cadenced every `4` steps).
  3. Packs all log scalars into ONE `(5,)` D2H vector (`pack_step_scalars_jax`).
  4. Evicts stale XLA bucket executables via `evict_stale_compiled_buckets` (`~2.4 GB` HBM).
- Lifts the `9`-shard cap to `40` shards (`4.0B` tokens, zero repeats) and saves atomic `.resume.pt`
  checkpoints (`.resume.tmp -> .replace()`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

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
from qdlblocks.benchmarks.speedrun_adapters import DEFAULT_FINEWEB_VAL_PATH, load_rep64k_or_synthetic_pack  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import W83C_MIN_VAL_SHARD_BYTES, _download_single_fineweb_shard  # noqa: E402
from qdlblocks_jax.wave104_emeans_adaptive_povm import Wave104EMeansConfig, Wave104SphericalEMeansTracker  # noqa: E402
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
from qdlblocks_jax.wave105_optax_muon import apply_a2s2_emeans_assignment_step, compute_token_beta_mult  # noqa: E402
from qdlblocks_jax.wave106_muon_lr_and_a2s2 import WAVE106_A2_COINC_FINE_MAX, WAVE106_BETA_MAX, WAVE106_S2_COINC_ROOT_MAX  # noqa: E402
from qdlblocks_jax.wave107_riemannian_stiefel_muon import compute_manifold_orthogonality_errors  # noqa: E402
from qdlblocks_jax.wave108_fused_a2s2_and_schedules import (  # noqa: E402
    WAVE108_COSINE_MIN_LR_RATIO,
    WAVE108_PREFETCH_QUEUE_DEPTH,
    WAVE108_WSD_MIN_LR_RATIO,
    AsyncDeviceBatchPrefetcher,
    resolve_wave108_bucket_tok_cap,
)
from qdlblocks_jax.wave109_optax_muon import (  # noqa: E402
    WAVE109_EMA_UPDATE_EVERY_TOKENS,
    Wave109AsyncManifoldCPUEmaOffloader,
    Wave109JaxOptimConfig,
    build_wave109_jax_train_state,
    make_wave109_jax_train_step,
)
from qdlblocks_jax.wave109_pallas_kernels import WAVE109_GAMMA_RAW_INIT, Wave109BornAttnConfig  # noqa: E402
from qdlblocks_jax.wave109_pallas_model import (  # noqa: E402
    WAVE109_DEFAULT_ROPE_BASE,
    Wave109JaxModelConfig,
    Wave109JaxReadoutConfig,
    compute_wave109_analytical_flops_per_token,
    count_wave109_parameter_breakdown,
    init_wave109_aux_state,
    init_wave109_jax_params,
    measure_wave109_jax_int8_reload_delta,
    prepare_wave109_step_weights,
    save_wave109_checkpoint_as_torch_pt,
    wave109_forward_loss_from_hoisted,
)
from qdlblocks_jax.wave109_schedules import (  # noqa: E402
    WAVE109_KCAP_STRIDE,
    WAVE109_MAX_SHARDS,
    Wave109ScheduleConfig,
    compute_wave109_lr_mult,
    ensure_wave109_fineweb_shards_cached,
    evict_stale_compiled_buckets,
    extract_streamer_state,
    load_wave109_resume_bundle,
    pack_step_scalars_jax,
    parse_abs_batch_milestones,
    parse_window_stages,
    resolve_wave109_num_shards,
    resolve_wave109_step_bucket,
    resolve_wave109_window_stage,
    run_step0_zero_peek_eval,
    save_wave109_resume_bundle,
)
from scripts.run_wave103_jax_pallas_scaling import REP64K_CANONICAL_SEQ_LEN  # noqa: E402
from scripts.run_wave106_jax_scaling import _sample_micro_batch_np  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_129.md Section 3
# ==============================================================================
WAVE109_DEFAULT_SEED: int = 1337
WAVE109_TPU_V5E1_BF16_TFLOPS: float = 197.0
WAVE109_TPU_V6E1_BF16_TFLOPS: float = 918.0
WAVE109_DEFAULT_SAVE_EVERY_TOKENS: int = 67_108_864
WAVE109_MFU_WARN_THRESHOLD_PCT: float = 35.5


@dataclass(frozen=True)
class Wave109RunSpec:
    """Frozen CLI specification for a Wave 109 Track B or Track A training run."""

    run_key: str
    num_layers: int
    d_c: int
    n_heads: int
    tail_dim: int
    bipartite_mat_dim: int
    resid_scale: float
    rope_base: float
    window_size: int
    window_pattern: str
    window_stages: str
    attn_mode: str
    gamma_raw_init: float
    base_micro_batch: int
    base_batch_tokens: int
    target_tokens: int
    schedule_mode: str
    batch_schedule_mode: str
    abs_batch_milestones: str
    lr_scale_mode: str
    cosine_horizon_mult: float
    wsd_cooldown_frac: float
    muon_lr: float
    adam_lr: float
    phase_lr: float
    head_root_lr: float
    head_fine_lr: float
    beta_lr: float
    coinc_lr: float
    attn_gamma_lr: float
    beta_freeze_tokens: int
    wd_mode: str
    muon_wd: float
    head_wd: float
    unitary_anchor_decay: float
    ema_mode: str
    ema_every_tokens: int
    enable_int8_ste: bool
    int8_ste_start_frac: float
    emeans_assign_tokens: int
    k_capture: int
    k_capture_every: int
    num_shards: int
    resume_ckpt: Path | None
    save_every_tokens: int
    eval_every_tokens: int
    log_every: int
    smoke_steps: int
    ckpt_dir: Path
    json_out: Path


def _build_w109_cfg(spec: Wave109RunSpec, runtime_tuple: tuple[bool, int, int, int, str]) -> Wave109JaxModelConfig:
    ste_active, mb_cur, seq_cur, win_cur, pat_cur = runtime_tuple
    b_cap = resolve_wave108_bucket_tok_cap(mb_cur * seq_cur, WAVE105_A2_NUM_CLUSTERS, min_cap=128)
    r_scale = float(spec.resid_scale) if float(spec.resid_scale) > 0.0 else (1.0 / math.sqrt(float(max(1, spec.num_layers))))
    return Wave109JaxModelConfig(
        d_c=int(spec.d_c),
        n_heads=int(spec.n_heads),
        num_layers=int(spec.num_layers),
        mlp_expansion=4.0,
        max_seq_len=2048,
        bipartite_mat_dim=int(spec.bipartite_mat_dim),
        ve_num_phases=128,
        num_ve_banks=3,
        bfloat16_weights=True,
        remat_policy="none",
        gemm_layout="split_4gemm",
        resid_scale=r_scale,
        rope_base=float(spec.rope_base),
        window_pattern=str(pat_cur),
        gamma_raw_init=float(spec.gamma_raw_init),
        attn_cfg=Wave109BornAttnConfig(
            window_size=int(win_cur), block_q=256, block_k=512, use_pallas=True, attn_mode=str(spec.attn_mode)
        ),
        readout_cfg=Wave109JaxReadoutConfig(
            readout_mode="a2_s2",
            d_model_ri=2 * int(spec.d_c),
            vocab_size=50_257,
            vocab_pad=51_200,
            chunk_tokens=4096,
            head_vocab=WAVE105_A2_HEAD_VOCAB,
            num_clusters=WAVE105_A2_NUM_CLUSTERS,
            cluster_cap=WAVE105_A2_CLUSTER_CAP,
            tail_dim=int(spec.tail_dim),
            bucket_tok_cap=int(b_cap),
            beta_max=WAVE106_BETA_MAX,
            coinc_max=WAVE106_S2_COINC_ROOT_MAX,
            coinc_fine_max=WAVE106_A2_COINC_FINE_MAX,
            enable_int8_ste=bool(ste_active),
        ),
    )


def resolve_wave109_capture_bucket(
    step: int,
    assigned_emeans: bool,
    spec: Wave109RunSpec,
    runtime_tuple: tuple[bool, int, int, int, int, str],
) -> tuple[int, bool, tuple[Any, ...]]:
    """Keep `cap_k` constant in `bkt_key` prior to `e-means` assignment to prevent XLA recompile thrashing."""
    ste_now, mb, seq_t, ga, win_cur, pat_cur = runtime_tuple
    cap_k = int(spec.k_capture) if (not bool(assigned_emeans) and int(spec.k_capture) > 0) else 0
    want_cap = (cap_k > 0) and (int(step) % max(1, int(spec.k_capture_every)) == 0)
    bkt_key = (int(mb), int(seq_t), int(ga), bool(ste_now), cap_k, int(win_cur), str(pat_cur))
    return cap_k, want_cap, bkt_key


def resolve_wave109_final_eval_cfg(spec: Wave109RunSpec, sched_cfg: Wave109ScheduleConfig) -> Wave109JaxModelConfig:
    """Resolve final eval/export `Wave109JaxModelConfig` at `prog = 1.0` honoring `window_stages`."""
    fin_win, fin_pat = resolve_wave109_window_stage(1.0, sched_cfg, spec.window_size, spec.window_pattern)
    return _build_w109_cfg(spec, (bool(spec.enable_int8_ste), 2, 2048, fin_win, fin_pat))


def _eval_rep64k_w109_jax(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave109JaxModelConfig, eval_pack: tuple[torch.Tensor, torch.Tensor]
) -> dict[str, float]:
    hw = prepare_wave109_step_weights(params, aux_state, cfg, eval_mode=True)
    x_all, y_all = eval_pack
    n_seq, bsz, losses = int(x_all.shape[0]), 2, []
    eval_fn = jax.jit(lambda xm, ym: wave109_forward_loss_from_hoisted(hw, xm, ym, cfg, aux_state=aux_state, return_aux=False))
    for i in range(0, n_seq, bsz):
        xm = jnp.asarray(x_all[i : i + bsz].numpy(), dtype=jnp.int32)
        ym = jnp.asarray(y_all[i : i + bsz].numpy(), dtype=jnp.int32)
        losses.append(float(eval_fn(xm, ym)))
    ce = float(np.mean(losses))
    return {"val_ce": ce, "val_ppl": float(pow(math.e, min(ce, 20.0)))}


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for `scripts/run_wave109_scaling.py`."""
    ap = argparse.ArgumentParser(description="Wave 109 Unified TPU Runner (MFU Fix + Track B & Track A)")
    ap.add_argument("--run-key", type=str, required=True)
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--d-c", type=int, default=768)
    ap.add_argument("--n-heads", type=int, default=12)
    ap.add_argument("--tail-dim", type=int, default=0)
    ap.add_argument("--bipartite-mat-dim", type=int, default=0)
    ap.add_argument("--resid-scale", type=float, default=0.0)
    ap.add_argument("--rope-base", type=float, default=WAVE109_DEFAULT_ROPE_BASE)
    ap.add_argument("--window-size", type=int, default=256)
    ap.add_argument("--window-pattern", type=str, default="3:1", choices=("3:1", "1:1", "all_global"))
    ap.add_argument("--window-stages", type=str, default="")
    ap.add_argument("--attn-mode", type=str, default="p2_p4", choices=("p2", "p2_p4"))
    ap.add_argument("--gamma-raw-init", type=float, default=WAVE109_GAMMA_RAW_INIT)
    ap.add_argument("--base-micro-batch", type=int, default=2)
    ap.add_argument("--base-batch-tokens", type=int, default=65_536)
    ap.add_argument("--target-tokens", type=int, required=True)
    ap.add_argument("--schedule-mode", type=str, default="wsd_ramp", choices=("cosine", "wsd_flat", "wsd_ramp"))
    ap.add_argument("--batch-schedule-mode", type=str, default="wsd_ramp", choices=("cosine", "wsd_flat", "wsd_ramp", "abs_token_ramp"))
    ap.add_argument("--abs-batch-milestones", type=str, default="")
    ap.add_argument("--lr-scale-mode", type=str, default="coupled", choices=("coupled", "mcandlish_decoupled"))
    ap.add_argument("--cosine-horizon-mult", type=float, default=1.0)
    ap.add_argument("--wsd-cooldown-frac", type=float, default=0.20)
    ap.add_argument("--muon-lr", type=float, default=0.01)
    ap.add_argument("--adam-lr", type=float, default=0.0003)
    ap.add_argument("--phase-lr", type=float, default=0.0)
    ap.add_argument("--head-root-lr", type=float, default=0.0)
    ap.add_argument("--head-fine-lr", type=float, default=0.0)
    ap.add_argument("--beta-lr", type=float, default=0.01)
    ap.add_argument("--coinc-lr", type=float, default=0.0)
    ap.add_argument("--attn-gamma-lr", type=float, default=0.0)
    ap.add_argument("--beta-freeze-tokens", type=int, default=6_553_600)
    ap.add_argument("--wd-mode", type=str, default="cautious", choices=("standard", "cautious"))
    ap.add_argument("--muon-wd", type=float, default=0.01)
    ap.add_argument("--head-wd", type=float, default=0.0)
    ap.add_argument("--unitary-anchor-decay", type=float, default=0.0)
    ap.add_argument("--ema-mode", type=str, default="async_cpu", choices=("async_cpu", "sync_cpu", "off"))
    ap.add_argument("--ema-every-tokens", type=int, default=WAVE109_EMA_UPDATE_EVERY_TOKENS)
    ap.add_argument("--enable-int8-ste", action="store_true")
    ap.add_argument("--int8-ste-start-frac", type=float, default=0.80)
    ap.add_argument("--emeans-assign-tokens", type=int, default=13_107_200)
    ap.add_argument("--k-capture", type=int, default=2)
    ap.add_argument("--k-capture-every", type=int, default=WAVE109_KCAP_STRIDE)
    ap.add_argument("--num-shards", type=int, default=WAVE109_MAX_SHARDS)
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--save-every-tokens", type=int, default=WAVE109_DEFAULT_SAVE_EVERY_TOKENS)
    ap.add_argument("--eval-every-tokens", type=int, default=32_768_000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--smoke-steps", type=int, default=0)
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/content/w109_ckpts"))
    ap.add_argument("--json-out", "--out-json", dest="json_out", type=Path, required=True)
    return ap


def spec_from_args(a: argparse.Namespace) -> Wave109RunSpec:
    """Convert parsed CLI namespace into frozen `Wave109RunSpec`."""
    td = int(a.tail_dim) if int(a.tail_dim) > 0 else int(a.d_c)
    return Wave109RunSpec(
        run_key=a.run_key, num_layers=a.num_layers, d_c=a.d_c, n_heads=a.n_heads, tail_dim=td,
        bipartite_mat_dim=a.bipartite_mat_dim, resid_scale=a.resid_scale, rope_base=a.rope_base,
        window_size=a.window_size, window_pattern=a.window_pattern, window_stages=a.window_stages,
        attn_mode=a.attn_mode, gamma_raw_init=a.gamma_raw_init, base_micro_batch=a.base_micro_batch,
        base_batch_tokens=a.base_batch_tokens, target_tokens=a.target_tokens, schedule_mode=a.schedule_mode,
        batch_schedule_mode=a.batch_schedule_mode, abs_batch_milestones=a.abs_batch_milestones,
        lr_scale_mode=a.lr_scale_mode, cosine_horizon_mult=a.cosine_horizon_mult, wsd_cooldown_frac=a.wsd_cooldown_frac,
        muon_lr=a.muon_lr, adam_lr=a.adam_lr, phase_lr=a.phase_lr, head_root_lr=a.head_root_lr,
        head_fine_lr=a.head_fine_lr, beta_lr=a.beta_lr, coinc_lr=a.coinc_lr, attn_gamma_lr=a.attn_gamma_lr,
        beta_freeze_tokens=a.beta_freeze_tokens, wd_mode=a.wd_mode, muon_wd=a.muon_wd, head_wd=a.head_wd,
        unitary_anchor_decay=a.unitary_anchor_decay, ema_mode=a.ema_mode, ema_every_tokens=a.ema_every_tokens,
        enable_int8_ste=bool(a.enable_int8_ste), int8_ste_start_frac=a.int8_ste_start_frac,
        emeans_assign_tokens=a.emeans_assign_tokens, k_capture=a.k_capture, k_capture_every=a.k_capture_every,
        num_shards=a.num_shards, resume_ckpt=a.resume_ckpt, save_every_tokens=a.save_every_tokens,
        eval_every_tokens=a.eval_every_tokens, log_every=a.log_every, smoke_steps=a.smoke_steps,
        ckpt_dir=a.ckpt_dir, json_out=a.json_out,
    )


def run_wave109_training(spec: Wave109RunSpec) -> dict[str, Any]:
    """Run one complete Wave 109 TPU/CPU training job with async EMA, `.resume.pt`, & `40`-shard support."""
    dk = str(jax.devices()[0].device_kind).lower() if HAS_JAX else "cpu"
    peak_tf = WAVE109_TPU_V6E1_BF16_TFLOPS if ("v6" in dk or "trillium" in dk) else WAVE109_TPU_V5E1_BF16_TFLOPS
    min_lr_r = WAVE108_COSINE_MIN_LR_RATIO if spec.schedule_mode == "cosine" else WAVE108_WSD_MIN_LR_RATIO
    sched_cfg = Wave109ScheduleConfig(
        schedule_mode=spec.schedule_mode,
        batch_schedule_mode=spec.batch_schedule_mode,
        cosine_horizon_mult=spec.cosine_horizon_mult,
        wsd_cooldown_frac=spec.wsd_cooldown_frac,
        min_lr_ratio=min_lr_r,
        base_batch_tokens=spec.base_batch_tokens,
        base_micro_batch=spec.base_micro_batch,
        lr_scale_mode=spec.lr_scale_mode,
        abs_batch_milestones=parse_abs_batch_milestones(spec.abs_batch_milestones),
        window_stages=parse_window_stages(spec.window_stages),
    )
    init_win, init_pat = resolve_wave109_window_stage(0.0, sched_cfg, spec.window_size, spec.window_pattern)
    cfg_eval = _build_w109_cfg(spec, (False, 2, 2048, init_win, init_pat))
    opt_cfg = Wave109JaxOptimConfig(
        muon_lr=spec.muon_lr, adam_lr=spec.adam_lr, phase_lr=spec.phase_lr,
        head_root_lr=spec.head_root_lr, head_fine_lr=spec.head_fine_lr, beta_lr=spec.beta_lr,
        coinc_lr=spec.coinc_lr, attn_gamma_lr=spec.attn_gamma_lr, beta_freeze_tokens=spec.beta_freeze_tokens,
        ema_update_every_tokens=spec.ema_every_tokens, wd_mode=spec.wd_mode, muon_wd=spec.muon_wd,
        head_wd=spec.head_wd, unitary_anchor_decay=spec.unitary_anchor_decay,
    )
    params = init_wave109_jax_params(cfg_eval, seed=WAVE109_DEFAULT_SEED)
    aux_state = init_wave109_aux_state(cfg_eval)
    p_info = count_wave109_parameter_breakdown(params, aux_state)
    opt_state, opt_meta = build_wave109_jax_train_state(params, cfg_eval, opt_cfg)
    ema_off = Wave109AsyncManifoldCPUEmaOffloader(
        horizon_tokens=min(opt_cfg.ema_horizon_tokens, max(16_384_000, spec.target_tokens // 6)),
        async_enabled=(spec.ema_mode == "async_cpu"),
    )
    tracker = Wave104SphericalEMeansTracker(
        Wave104EMeansConfig(
            head_vocab=WAVE105_A2_HEAD_VOCAB, num_clusters=WAVE105_A2_NUM_CLUSTERS,
            cluster_cap=WAVE105_A2_CLUSTER_CAP, d_model_ri=2 * int(spec.d_c), assign_step=400,
        )
    )

    if (not DEFAULT_FINEWEB_VAL_PATH.exists()) or DEFAULT_FINEWEB_VAL_PATH.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    eval_pack = load_rep64k_or_synthetic_pack(
        REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=cfg_eval.readout_cfg.vocab_size, val_shard_path=DEFAULT_FINEWEB_VAL_PATH
    )
    step0_metrics = run_step0_zero_peek_eval(lambda: _eval_rep64k_w109_jax(params, aux_state, cfg_eval, eval_pack))

    resume_blob = torch.load(str(spec.resume_ckpt), map_location="cpu", weights_only=False) if (spec.resume_ckpt and spec.resume_ckpt.exists()) else None
    n_shards = resolve_wave109_num_shards(spec.target_tokens, resume_blob, num_shards_override=spec.num_shards)
    del resume_blob
    train_paths = ensure_wave109_fineweb_shards_cached(max_shards=n_shards)
    streamer = BOSAlignedMultiShardStreamer(shard_paths=train_paths, packing_mode="bos_aligned_100pct", max_streams=16)

    step, tokens_seen, assigned_emeans = 0, 0, False
    if spec.resume_ckpt and spec.resume_ckpt.exists():
        resumed = load_wave109_resume_bundle(spec.resume_ckpt, ema_off=ema_off, streamer=streamer)
        params, opt_state, aux_state = resumed["params"], resumed["opt_state"], resumed["aux_state"]
        r_meta = resumed["meta"]
        step = int(r_meta.get("step", int(np.asarray(opt_state["step"]))))
        tokens_seen = int(r_meta.get("tokens_seen", 0))
        assigned_emeans = bool(r_meta.get("assigned_emeans", False))
        print(f"[W109 RESUME] Loaded {spec.resume_ckpt} at step={step} tok={tokens_seen} assigned_emeans={assigned_emeans}", flush=True)
    elif spec.ema_mode != "off":
        ema_off.update(params, tokens_seen=0)

    active_p = float(p_info["trunk_params"] + p_info["readout_params"])
    intent = ExperimentIntentSpec(
        run_key=spec.run_key, wave_id="W109", plan_id="EXPERIMENT_PLAN_129", task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 109 {spec.num_layers}Lx{spec.d_c} attn={spec.attn_mode} sched={spec.batch_schedule_mode} ema={spec.ema_mode}",
        architecture_summary=f"Wave109PallasBorn[{spec.num_layers}L,dc={spec.d_c},h={spec.n_heads},attn={spec.attn_mode}]",
        hardware_budget=f"{dk} ({peak_tf:.0f} TF)", batch_size=spec.base_batch_tokens // 2048, seq_len=2048,
        total_steps=max(1, int(spec.target_tokens // max(1, spec.base_batch_tokens))),
        target_tokens_M=round(float(spec.target_tokens) / 1.0e6, 3), params_M=round(float(p_info["total_params"]) / 1.0e6, 2),
        active_dense_params_M=round(active_p / 1.0e6, 2), embed_dim=int(spec.d_c), num_layers=int(spec.num_layers),
        schedule=f"w109_{spec.batch_schedule_mode}_{spec.lr_scale_mode}",
    )
    logger = StandardizedExperimentLogger(intent)
    print(format_intent_header_block(intent), end="", flush=True)
    logger.log_eval(0, {**step0_metrics, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek_verified": True})

    compiled_cache: dict[tuple[Any, ...], Any] = {}
    prefetcher: AsyncDeviceBatchPrefetcher | None = None
    active_shape: tuple[int, int, int] | None = None
    ema_every = max(1, int(spec.ema_every_tokens))
    next_ema_tok = ((tokens_seen // ema_every) + 1) * ema_every
    next_eval_tok = ((tokens_seen // max(1, spec.eval_every_tokens)) + 1) * int(spec.eval_every_tokens)
    next_save_tok = ((tokens_seen // max(1, spec.save_every_tokens)) + 1) * int(spec.save_every_tokens)
    eval_history: list[dict[str, Any]] = []
    step_tps_window: list[float] = []
    peak_hbm_gb, steps_ran = 0.0, 0
    t_run_start = time.perf_counter()
    t_win_start, win_tokens, win_excl_s = t_run_start, 0, 0.0
    resume_path = spec.ckpt_dir / f"{spec.run_key}.resume.pt"

    try:
        while tokens_seen < spec.target_tokens and (spec.smoke_steps <= 0 or steps_ran < spec.smoke_steps):
            prog = float(tokens_seen) / float(max(1, spec.target_tokens))
            mb, seq_t, ga, lr_scales_5d = resolve_wave109_step_bucket(tokens_seen, spec.target_tokens, sched_cfg)
            win_cur, pat_cur = resolve_wave109_window_stage(prog, sched_cfg, spec.window_size, spec.window_pattern)
            ste_now = bool(spec.enable_int8_ste and prog >= float(spec.int8_ste_start_frac))
            cap_k, want_cap, bkt_key = resolve_wave109_capture_bucket(
                step, assigned_emeans, spec, (ste_now, mb, seq_t, ga, win_cur, pat_cur)
            )
            shp_key = (mb, seq_t, ga)

            if active_shape != shp_key or prefetcher is None:
                if prefetcher is not None:
                    prefetcher.close()
                rem_steps = max(4, (spec.target_tokens - tokens_seen) // max(1, mb * seq_t * ga) + 8)
                prefetcher = AsyncDeviceBatchPrefetcher(
                    lambda st, m, t, g: _sample_micro_batch_np(streamer, st, m, t, g),
                    step, shp_key, rem_steps, queue_depth=WAVE108_PREFETCH_QUEUE_DEPTH,
                )
                active_shape = shp_key

            x_dev, y_dev, y_np = prefetcher.next_batch()
            step_toks = mb * seq_t * ga
            lr_eff = compute_wave109_lr_mult(tokens_seen, spec.target_tokens, sched_cfg)
            beta_m = compute_token_beta_mult(tokens_seen, opt_cfg)  # type: ignore[arg-type]

            did_compile = bkt_key not in compiled_cache
            if did_compile:
                t_c0 = time.perf_counter()
                evict_stale_compiled_buckets(compiled_cache, bkt_key)
                cur_cfg = _build_w109_cfg(spec, (ste_now, mb, seq_t, win_cur, pat_cur))
                compiled_cache[bkt_key] = make_wave109_jax_train_step(cur_cfg, opt_meta, k_capture=cap_k)

            step += 1
            steps_ran += 1
            params, opt_state, loss_arr, xc_cap = compiled_cache[bkt_key](
                params, opt_state, aux_state, x_dev, y_dev,
                jnp.array(lr_eff, dtype=jnp.float32), jnp.asarray(lr_scales_5d, dtype=jnp.float32), jnp.array(beta_m, dtype=jnp.float32),
            )
            tokens_seen += step_toks
            if did_compile:
                jax.block_until_ready(loss_arr)
                win_excl_s += time.perf_counter() - t_c0
                stats = jax.devices()[0].memory_stats() or {}
                peak_hbm_gb = max(peak_hbm_gb, float(stats.get("peak_bytes_in_use", 0)) / 1.0e9)
                print(f"[W109 Compile] bkt={bkt_key} ({time.perf_counter()-t_c0:.1f}s) | hbm={peak_hbm_gb:.2f}GB | loss={float(loss_arr):.4f}", flush=True)
            else:
                win_tokens += step_toks

            if want_cap and not assigned_emeans and aux_state is not None:
                tracker.update_from_batch(np.asarray(jax.device_get(xc_cap), dtype=np.float32), y_np[:cap_k], step)
            if (not assigned_emeans) and aux_state is not None and tokens_seen >= int(spec.emeans_assign_tokens):
                ema_off.wait_pending()
                params, opt_state, aux_state, a_metrics = apply_a2s2_emeans_assignment_step(params, opt_state, aux_state, tracker, ema_off)
                assigned_emeans = True
                compiled_cache.clear()
                print(f"[W109 e-means ASSIGN @ step {step} tok={tokens_seen}] {json.dumps(a_metrics)}", flush=True)

            if spec.ema_mode != "off" and (tokens_seen >= next_ema_tok or tokens_seen >= spec.target_tokens):
                ema_off.update(params, tokens_seen=tokens_seen)
                while next_ema_tok <= tokens_seen:
                    next_ema_tok += ema_every

            if step % spec.log_every == 0 or tokens_seen >= spec.target_tokens or (spec.smoke_steps > 0 and steps_ran == spec.smoke_steps):
                sc = pack_step_scalars_jax(loss_arr, params, cfg_eval)
                loss_f, beta_eff, g_r, g_f, gam_m = float(sc[0]), float(sc[1]), float(sc[2]), float(sc[3]), float(sc[4])
                now_t = time.perf_counter()
                tps_win = float(win_tokens) / max(1.0e-3, (now_t - t_win_start) - win_excl_s)
                step_tps_window.append(tps_win)
                if len(step_tps_window) > 16:
                    step_tps_window.pop(0)
                t_win_start, win_tokens, win_excl_s = now_t, 0, 0.0
                tau = float(tokens_seen) / float(max(1, spec.target_tokens))
                n_skip = int(opt_state.get("skipped_steps", 0))
                print(
                    f"step={step:5d} tok={tokens_seen:10d} B={step_toks//1024:3d}K tau={tau:.3f} lr_m={lr_eff:.4f} "
                    f"loss={loss_f:.4f} beta={beta_eff:.2f} g_r={g_r:.3f} g_f={g_f:.3f} gam={gam_m:.4f} tps={tps_win:.0f} skip={n_skip}",
                    flush=True,
                )
                logger.log_step(step, loss_f, tps_win, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

            if tokens_seen >= next_eval_tok and tokens_seen < spec.target_tokens and spec.smoke_steps <= 0:
                t_ev0 = time.perf_counter()
                ev = _eval_rep64k_w109_jax(params, aux_state, _build_w109_cfg(spec, (ste_now, 2, 2048, win_cur, pat_cur)), eval_pack)
                iso_cur = compute_manifold_orthogonality_errors(params)
                win_excl_s += time.perf_counter() - t_ev0
                eval_history.append({"step": step, "tokens_seen": tokens_seen, "max_iso_err": iso_cur["max_iso_err"], **ev})
                logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
                while next_eval_tok <= tokens_seen:
                    next_eval_tok += int(spec.eval_every_tokens)

            if spec.save_every_tokens > 0 and tokens_seen >= next_save_tok and tokens_seen < spec.target_tokens:
                t_sv0 = time.perf_counter()
                save_wave109_resume_bundle(
                    resume_path, params, opt_state, aux_state, ema_off, streamer,
                    {"step": step, "tokens_seen": tokens_seen, "assigned_emeans": assigned_emeans, "run_key": spec.run_key},
                )
                win_excl_s += time.perf_counter() - t_sv0
                while next_save_tok <= tokens_seen:
                    next_save_tok += int(spec.save_every_tokens)
    finally:
        if prefetcher is not None:
            prefetcher.close()

    fin_cfg = resolve_wave109_final_eval_cfg(spec, sched_cfg)
    if spec.enable_int8_ste:
        p_q0 = quantize_wave104_readout_int8_(params)
        p_fin = load_wave104_int8_tables_(p_q0, export_wave104_int8_tables(p_q0))
    else:
        p_fin = params
    fin_ckpt = spec.ckpt_dir / f"{spec.run_key}_final.pt"
    save_wave109_checkpoint_as_torch_pt(p_fin, fin_cfg, fin_ckpt, aux_state=aux_state)
    ev_raw = _eval_rep64k_w109_jax(p_fin, aux_state, fin_cfg, eval_pack)
    iso_raw = compute_manifold_orthogonality_errors(p_fin)

    if spec.ema_mode != "off":
        ema_p = ema_off.export_params()
        ema_off.close()
        if spec.enable_int8_ste:
            ema_q0 = quantize_wave104_readout_int8_(ema_p)
            ema_p = load_wave104_int8_tables_(ema_q0, export_wave104_int8_tables(ema_q0))
    else:
        ema_p = p_fin
    ema_ckpt = spec.ckpt_dir / f"{spec.run_key}_ema_final.pt"
    save_wave109_checkpoint_as_torch_pt(ema_p, fin_cfg, ema_ckpt, aux_state=aux_state)
    ev_ema = _eval_rep64k_w109_jax(ema_p, aux_state, fin_cfg, eval_pack)
    iso_ema = compute_manifold_orthogonality_errors(ema_p)
    int8_rep = measure_wave109_jax_int8_reload_delta(ema_p, aux_state, fin_cfg, eval_pack[0], eval_pack[1])
    if HAS_JAX:
        stats_fin = jax.devices()[0].memory_stats() or {}
        peak_hbm_gb = max(peak_hbm_gb, float(stats_fin.get("peak_bytes_in_use", 0)) / 1.0e9)

    med_tps = float(np.median(step_tps_window)) if step_tps_window else 0.0
    logger.log_eval(step, {**ev_ema, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k", "tok_per_s": med_tps})
    fl = compute_wave109_analytical_flops_per_token(fin_cfg, 2048, spec.base_batch_tokens)
    mfu_pct = 100.0 * (med_tps * fl["model_flops_per_tok"] / 1.0e12) / peak_tf
    st_meta = extract_streamer_state(streamer, tokens_seen=tokens_seen)
    epoch_rep = int(st_meta.get("epoch", 0)) if isinstance(st_meta, dict) else 0
    out = {
        "run_key": spec.run_key, "wave": "W109", "device_kind": dk,
        "num_layers": int(spec.num_layers), "d_c": int(spec.d_c), "n_heads": int(spec.n_heads),
        "tail_dim": int(spec.tail_dim), "attn_mode": str(spec.attn_mode), "ema_mode": str(spec.ema_mode),
        "tokens_seen": int(tokens_seen), "epoch_repeat_count": epoch_rep, "num_shards": int(n_shards),
        "active_dense_params": int(p_info["trunk_params"] + p_info["readout_params"]),
        "steady_tok_per_s": round(med_tps, 2), "model_mfu_pct": round(mfu_pct, 3),
        "peak_hbm_gb": round(peak_hbm_gb, 4),
        "int8_reload_max_delta": float(int8_rep["int8_reload_max_delta"]),
        "int8_code_mismatches": int(int8_rep["int8_code_mismatches"]),
        "int8_eval_ce_q1": round(float(int8_rep["val_ce_q1"]), 6),
        "int8_eval_ce_q2": round(float(int8_rep["val_ce_q2"]), 6),
        "iso_raw_final": iso_raw, "iso_ema_final": iso_ema, "rep64k_step0": step0_metrics,
        "rep64k_final_raw": ev_raw, "rep64k_ema_final": ev_ema, "final_ckpt": str(fin_ckpt),
        "ema_ckpt": str(ema_ckpt), "resume_ckpt": str(resume_path), "params": p_info, "eval_history": eval_history,
        "completed": True, "run_state": "COMPLETED",
    }
    logger.finalize(extra_summary=out)
    spec.json_out.parent.mkdir(parents=True, exist_ok=True)
    spec.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[W109 DONE] {spec.run_key} | raw={ev_raw['val_ce']:.4f} ema={ev_ema['val_ce']:.4f} tps={med_tps:.0f} mfu={mfu_pct:.2f}% -> {spec.json_out}", flush=True)
    gc.collect()
    return out


if __name__ == "__main__":
    run_wave109_training(spec_from_args(build_arg_parser().parse_args()))
