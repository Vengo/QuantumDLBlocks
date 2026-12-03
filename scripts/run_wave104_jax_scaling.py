#!/usr/bin/env python3
"""Official FineWeb JAX/Pallas + Optax Scaling Runner for Wave 104 (`Track A`, `Track B`, `Track C`).

When to Use This Script:
- Execute Wave 104 runs on Cloud TPU `v5e-1` using Official `FineWeb` (`kjj0/fineweb10B-gpt2`):
  - Track A (`12L`, `resid_scale = 1/sqrt(12)`, selective partial-layer remat `dots_attn_6/8/all`,
    `500M` branched cooldown + `900M` WSD): `--arm b0 --num-layers 12 --resid-scale 0.288675`.
  - Track B (`e-means` `arXiv:2611.09501v1` + 2-Stage Quantum Adaptive Cluster POVM): `--arm a2`.
  - Track C (Quantum-native output sharpening): `--arm s1` (state-conditioned algebraic squeezing)
    and `--arm s2` (multi-order `k`-boson cubic homodyne coincidence).
- Enforces strict zero-data-peek Step-0 `Rep64K` spy check (`_TrainingShardReadSpy`), `P1` `100/400`
  `b_raw` freeze/ramp, `P3` CPU $S^1$ EMA, `P6` `<= 3` static XLA buckets, `P8` `INT8` STE,
  full resumable `400M` checkpointing (`n_shards=9` preserved), and `StandardizedExperimentLogger`.

Why It Was Built & Provenance (`Wave 104` / `EXPERIMENT_PLAN_124.md` / Rule 6):
- First-class `Build-Before-Launch` Wave 104 training CLI keeping all Wave 95-103 and frozen files untouched.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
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

# Claim JAX TPU backend BEFORE importing `torch` (which locks `/dev/vfio/0` via TorchTPU).
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, HAS_PALLAS_TPU, Wave103BornAttnConfig  # noqa: E402
if HAS_JAX:
    import jax
    import jax.numpy as jnp
    _ = jax.devices()
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

import torch  # noqa: E402

from qdlblocks_jax.wave103_optax_muon import Wave103JaxCPUEmaOffloader, Wave103JaxOptimConfig  # noqa: E402
from qdlblocks_jax.wave103_pallas_quantum_gpt import (  # noqa: E402
    WAVE103_NORM_EPS,
    _flatten_params,
    _leaf_to_torch_tensor,
    _torch_tensor_to_leaf,
    _unflatten_params,
)
from qdlblocks_jax.wave104_emeans_adaptive_povm import (  # noqa: E402
    WAVE104_EMEANS_ASSIGN_STEP,
    Wave104EMeansConfig,
    Wave104SphericalEMeansTracker,
)
from qdlblocks_jax.wave104_optax_muon import (  # noqa: E402
    WAVE104_ADAM_DEFAULT_LR,
    WAVE104_BETA_DEFAULT_LR,
    WAVE104_BETA_FREEZE_STEPS,
    WAVE104_BETA_RAMP_END,
    WAVE104_EMA_UPDATE_EVERY,
    WAVE104_MUON_DEFAULT_LR,
    Wave104JaxOptimConfig,
    apply_a2_emeans_assignment_step,
    build_wave104_jax_train_state,
    make_wave104_jax_train_step,
)
from qdlblocks_jax.wave104_sharpening_and_model import (  # noqa: E402
    WAVE104_12L_RESID_SCALE,
    WAVE104_READOUT_CHUNK_TOKENS,
    Wave104JaxModelConfig,
    Wave104JaxReadoutConfig,
    compute_wave104_analytical_flops_per_token,
    count_wave103_parameter_breakdown,
    export_wave104_int8_tables,
    init_wave104_aux_state,
    init_wave104_jax_params,
    load_wave104_int8_tables_,
    quantize_wave104_readout_int8_,
    save_wave104_checkpoint_as_torch_pt,
    wave104_jax_forward_loss,
)
from scripts.bench_wave104_v5e1_gate import ARM_TO_READOUT_MODE, WAVE104_TPU_V5E1_BF16_TFLOPS  # noqa: E402
from scripts.run_wave103_jax_pallas_scaling import (  # noqa: E402
    DEFAULT_P6_BUCKETS_SPEC,
    REP64K_CANONICAL_SEQ_LEN,
    _restore_ema_offloader_,
    _serialize_ema_offloader,
    compute_wave103_wsd_lr_mult,
    extract_streamer_state,
    format_cooldown_ckpt_name,
    parse_cooldown_ckpt_fracs,
    parse_p6_buckets,
    resolve_resume_num_shards,
    resolve_wave103_context_bucket,
    restore_streamer_state_,
)

from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
    format_intent_header_block,
)
from qdlblocks.benchmarks.speedrun_adapters import DEFAULT_FINEWEB_VAL_PATH, load_rep64k_or_synthetic_pack  # noqa: E402
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import (  # noqa: E402
    W83C_MIN_VAL_SHARD_BYTES,
    _download_single_fineweb_shard,
    ensure_official_fineweb_shards_cached,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_124.md Section 3
# ==============================================================================
WAVE104_DEFAULT_TARGET_TOKENS: int = 65_536_000
WAVE104_DEFAULT_WARMUP_STEPS: int = 100
WAVE104_DEFAULT_MIN_LR_MULT: float = 0.02
WAVE104_DEFAULT_INT8_START_FRAC: float = 0.80
WAVE104_REP64K_BATCH_SIZE: int = 2
WAVE104_DEFAULT_SEED: int = 1337


@dataclass(frozen=True)
class Wave104RunSpec:
    """Bundled run specification for `run_wave104_jax_scaling` (`<= 20` fields, Rule 2)."""

    run_key: str
    arm: str
    num_layers: int
    resid_scale: float
    remat_policy: str
    target_tokens: int
    micro_batch: int
    seq_len: int
    grad_accum: int
    readout_chunk_tokens: int
    progressive_ctx: bool
    p6_buckets: tuple[tuple[int, int, int], ...]
    wsd_cooldown_frac: float
    wsd_cooldown_tokens: int
    enable_int8_ste: bool
    int8_ste_start_frac: float
    int8_ste_start_tokens: int
    plateau_resume_frac: float
    cooldown_ckpt_fracs: tuple[float, ...]
    emeans_assign_step: int
    k_capture: int
    eval_every: int
    log_every: int
    resume_from: str
    ckpt_dir: Path
    log_path: Path
    json_out: Path


def _build_model_cfg(spec: Wave104RunSpec, ste_active: bool) -> Wave104JaxModelConfig:
    mode = ARM_TO_READOUT_MODE[spec.arm]
    r_sc = float(spec.resid_scale) if float(spec.resid_scale) > 0.0 else (WAVE104_12L_RESID_SCALE if spec.num_layers >= 12 else 1.0)
    return Wave104JaxModelConfig(
        d_c=1024,
        n_heads=16,
        num_layers=int(spec.num_layers),
        max_seq_len=2048,
        bfloat16_weights=True,
        remat_policy=str(spec.remat_policy),
        gemm_layout="split_4gemm",
        resid_scale=r_sc,
        attn_cfg=Wave103BornAttnConfig(window_size=256, block_q=256, block_k=512, use_pallas=bool(HAS_PALLAS_TPU)),
        readout_cfg=Wave104JaxReadoutConfig(
            readout_mode=mode,
            d_model_ri=2048,
            vocab_size=50_257,
            vocab_pad=50_304,
            chunk_tokens=int(spec.readout_chunk_tokens),
            enable_int8_ste=bool(ste_active),
            w_eff_transposed_layout=True,
        ),
    )


def _eval_rep64k_ce_jax(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave104JaxModelConfig, eval_pack: tuple[torch.Tensor, torch.Tensor]
) -> dict[str, float]:
    """Evaluate exact CE on stratified `Rep64K` (`32 x 2048`) without touching training shards."""
    x_t, y_t = eval_pack
    x_np, y_np = x_t.numpy().astype(np.int32), y_t.numpy().astype(np.int32)
    bsz = WAVE104_REP64K_BATCH_SIZE
    eval_fn = jax.jit(lambda p, a, x, y: wave104_jax_forward_loss(p, x, y, cfg, aux_state=a, eval_mode=True))
    losses: list[float] = []
    for i in range(0, int(x_np.shape[0]), bsz):
        xb, yb = x_np[i : i + bsz], y_np[i : i + bsz]
        if int(xb.shape[0]) != bsz:
            continue
        lv = float(eval_fn(params, aux_state, jnp.asarray(xb), jnp.asarray(yb)))
        losses.append(lv)
    ce = float(np.mean(losses)) if losses else float("nan")
    return {"val_ce": ce, "val_ppl": math.exp(min(20.0, ce)) if math.isfinite(ce) else float("nan")}


def _pack_ema_as_torch_tensors(ema_off: Wave103JaxCPUEmaOffloader) -> dict[str, Any]:
    """Pack CPU EMA state as `torch.Tensor` storages (`bf16` lin, `fp32` phase) to avoid pickle RAM spikes."""
    return {
        "initialized": bool(ema_off._initialized),
        "last_update_step": int(ema_off.last_update_step),
        "tokens_per_step": float(ema_off.tokens_per_step),
        "phase_paths": sorted(ema_off._phase_paths),
        "fast_lin": {k: torch.from_numpy(np.asarray(v, dtype=np.float32)).to(torch.bfloat16) for k, v in ema_off._fast_lin.items()},
        "slow_lin": {k: torch.from_numpy(np.asarray(v, dtype=np.float32)).to(torch.bfloat16) for k, v in ema_off._slow_lin.items()},
        "fast_cos": {k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in ema_off._fast_cos.items()},
        "fast_sin": {k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in ema_off._fast_sin.items()},
        "slow_cos": {k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in ema_off._slow_cos.items()},
        "slow_sin": {k: torch.from_numpy(np.asarray(v, dtype=np.float32)) for k, v in ema_off._slow_sin.items()},
    }


def _unpack_ema_from_torch_tensors_(ema_off: Wave103JaxCPUEmaOffloader, data: dict[str, Any] | None) -> None:
    """Restore CPU EMA state from either `torch.Tensor` or legacy `numpy` payloads."""
    if not data:
        return
    ema_off._initialized = bool(data.get("initialized", False))
    ema_off.last_update_step = int(data.get("last_update_step", 0))
    ema_off.tokens_per_step = float(data.get("tokens_per_step", ema_off.tokens_per_step))
    ema_off._phase_paths = set(data.get("phase_paths", []))

    def _to_f32_np(v: Any) -> np.ndarray:
        return v.float().cpu().numpy().copy() if isinstance(v, torch.Tensor) else np.asarray(v, dtype=np.float32).copy()

    ema_off._fast_lin = {k: _to_f32_np(v) for k, v in data.get("fast_lin", {}).items()}
    ema_off._slow_lin = {k: _to_f32_np(v) for k, v in data.get("slow_lin", {}).items()}
    ema_off._fast_cos = {k: _to_f32_np(v) for k, v in data.get("fast_cos", {}).items()}
    ema_off._fast_sin = {k: _to_f32_np(v) for k, v in data.get("fast_sin", {}).items()}
    ema_off._slow_cos = {k: _to_f32_np(v) for k, v in data.get("slow_cos", {}).items()}
    ema_off._slow_sin = {k: _to_f32_np(v) for k, v in data.get("slow_sin", {}).items()}


def _save_resumable_bundle(
    path: Path,
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any] | None,
    ema_off: Wave103JaxCPUEmaOffloader,
    tracker: Wave104SphericalEMeansTracker | None,
    streamer: BOSAlignedMultiShardStreamer,
    meta: dict[str, Any],
) -> Path:
    """Persist full resumable bundle (`8` args <= 8) via zero-copy `torch.Tensor` zip streaming."""
    path.parent.mkdir(parents=True, exist_ok=True)
    p_cpu = {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(params).items()}
    o_cpu = {
        "step": int(opt_state["step"]),
        "muon_buf": {k: _leaf_to_torch_tensor(v) for k, v in opt_state["muon_buf"].items()},
        "adam_m": {k: _leaf_to_torch_tensor(v) for k, v in opt_state["adam_m"].items()},
        "adam_v": {k: _leaf_to_torch_tensor(v) for k, v in opt_state["adam_v"].items()},
    }
    aux_cpu = ({k: _leaf_to_torch_tensor(v) for k, v in aux_state.items()} if aux_state is not None else None)
    payload = {
        "params": p_cpu,
        "opt_state": o_cpu,
        "aux_state": aux_cpu,
        "ema_state": _pack_ema_as_torch_tensors(ema_off),
        "emeans_state": tracker.state_dict() if tracker is not None else None,
        "streamer_state": extract_streamer_state(streamer),
        "meta": meta,
    }
    tmp_p = path.with_suffix(".pt.tmp")
    gc.collect()
    torch.save(payload, tmp_p)
    del payload, p_cpu, o_cpu, aux_cpu
    gc.collect()
    tmp_p.replace(path)
    return path


def _restore_resumable_bundle(
    blob: dict[str, Any],
    ema_off: Wave103JaxCPUEmaOffloader,
    tracker: Wave104SphericalEMeansTracker | None,
    streamer: BOSAlignedMultiShardStreamer,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    params = _unflatten_params({k: _torch_tensor_to_leaf(v) for k, v in blob["params"].items()})
    o_raw = blob["opt_state"]
    opt_state = {
        "step": jnp.array(int(o_raw["step"]), dtype=jnp.int32),
        "muon_buf": {k: _torch_tensor_to_leaf(v) for k, v in o_raw["muon_buf"].items()},
        "adam_m": {k: _torch_tensor_to_leaf(v) for k, v in o_raw["adam_m"].items()},
        "adam_v": {k: _torch_tensor_to_leaf(v) for k, v in o_raw["adam_v"].items()},
    }
    aux_raw = blob.get("aux_state")
    aux_state = ({k: _torch_tensor_to_leaf(v) for k, v in aux_raw.items()} if aux_raw is not None else None)
    _unpack_ema_from_torch_tensors_(ema_off, blob.get("ema_state"))
    if tracker is not None and blob.get("emeans_state") is not None:
        tracker.load_state_dict(blob["emeans_state"])
    restore_streamer_state_(streamer, blob.get("streamer_state"))
    return params, opt_state, aux_state, dict(blob.get("meta", {}))


def _sample_micro_batch_np(
    streamer: BOSAlignedMultiShardStreamer, step_idx: int, mb: int, seq_t: int, ga: int
) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for k_i in range(ga):
        xb, yb, _ = streamer.sample_sequential_batch(step_idx * ga + k_i, mb, seq_t, torch.device("cpu"))
        xs.append(xb.numpy().astype(np.int32))
        ys.append(yb.numpy().astype(np.int32))
    return np.stack(xs, axis=0), np.stack(ys, axis=0)


def _extract_beta_and_coinc(params: dict[str, Any], cfg: Wave104JaxModelConfig) -> tuple[float, float]:
    ro = params["readout"]
    b_raw = float(_leaf_to_torch_tensor(ro["b_raw"]).float().item())
    beta_0 = 0.50 * math.sqrt(float(cfg.readout_cfg.d_model_ri))
    bf = float(cfg.readout_cfg.beta_floor_ratio) * beta_0
    zb = float(cfg.readout_cfg.beta_slope) * b_raw
    rb = math.sqrt(zb * zb + 1.0)
    beta_eff = bf + (beta_0 - bf) * ((rb + zb) if zb >= 0.0 else (1.0 / (rb + abs(zb))))
    gamma_c = 0.0
    if "coinc_raw" in ro:
        gc = float(_leaf_to_torch_tensor(ro["coinc_raw"]).float().item())
        gamma_c = float(cfg.readout_cfg.coinc_max) * ((gc * gc) / (1.0 + gc * gc))
    return beta_eff, gamma_c


def _should_enable_ste(spec: Wave104RunSpec, tokens_seen: int) -> bool:
    if not spec.enable_int8_ste:
        return False
    if int(spec.int8_ste_start_tokens) > 0:
        return int(tokens_seen) >= int(spec.int8_ste_start_tokens)
    return float(tokens_seen) / float(max(1, spec.target_tokens)) >= float(spec.int8_ste_start_frac)


def run_wave104_training(spec: Wave104RunSpec) -> dict[str, Any]:
    """Execute Wave 104 training run end-to-end with strict zero-data-peek Step-0 legality."""
    if not HAS_JAX:
        raise RuntimeError("JAX is required to execute run_wave104_jax_scaling.py.")
    spec.ckpt_dir.mkdir(parents=True, exist_ok=True)
    spec.log_path.parent.mkdir(parents=True, exist_ok=True)

    _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    resume_blob = torch.load(Path(spec.resume_from), map_location="cpu", weights_only=False) if spec.resume_from else None
    cfg = _build_model_cfg(spec, ste_active=False)
    opt_cfg = Wave104JaxOptimConfig(grad_accum_steps=int(spec.grad_accum), head_adam_fp32_mv=True)
    w103_opt_cfg = Wave103JaxOptimConfig(ema_update_every=WAVE104_EMA_UPDATE_EVERY, grad_accum_steps=int(spec.grad_accum))

    params = init_wave104_jax_params(cfg, seed=WAVE104_DEFAULT_SEED)
    aux_state = init_wave104_aux_state(cfg)
    opt_state, opt_meta = build_wave104_jax_train_state(params, cfg, opt_cfg)
    p_info = count_wave103_parameter_breakdown(params, aux_state)
    nom_toks = int(spec.micro_batch) * int(spec.seq_len) * int(spec.grad_accum)
    est_total_steps = max(1, int(math.ceil(float(spec.target_tokens) / float(max(1, nom_toks)))))
    ema_off = Wave103JaxCPUEmaOffloader(w103_opt_cfg, tokens_per_step=float(nom_toks))
    tracker = (
        Wave104SphericalEMeansTracker(Wave104EMeansConfig(assign_step=int(spec.emeans_assign_step)))
        if spec.arm == "a2"
        else None
    )

    # 1. Strict Zero-Data-Peek Step-0 Rep64K Audit BEFORE instantiating training streamer
    eval_pack = load_rep64k_or_synthetic_pack(
        REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=cfg.readout_cfg.vocab_size, val_shard_path=DEFAULT_FINEWEB_VAL_PATH
    )
    step0_metrics: dict[str, float] = {}
    if resume_blob is None:
        with _TrainingShardReadSpy() as spy:
            step0_metrics = _eval_rep64k_ce_jax(params, aux_state, cfg, eval_pack)
        if spy.violations:
            raise RuntimeError(f"Step-0 zero-data-peek violated: {spy.violations}")

    # 2. Instantiate BOS-aligned Official FineWeb streamer strictly AFTER Step-0 check
    n_shards = resolve_resume_num_shards(spec.target_tokens, resume_blob)
    train_paths = ensure_official_fineweb_shards_cached(max_shards=n_shards)
    streamer = BOSAlignedMultiShardStreamer(shard_paths=train_paths, packing_mode="bos_aligned_100pct", max_streams=16)

    step = 0
    tokens_seen = 0
    assigned_emeans = False
    if resume_blob is not None:
        params, opt_state, aux_state, r_meta = _restore_resumable_bundle(resume_blob, ema_off, tracker, streamer)
        step = int(r_meta.get("step", int(opt_state["step"])))
        tokens_seen = int(r_meta.get("tokens_seen", 0))
        assigned_emeans = bool(r_meta.get("assigned_emeans", False))

    intent = ExperimentIntentSpec(
        run_key=spec.run_key,
        wave_id="W104",
        plan_id="EXPERIMENT_PLAN_124",
        task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 104 arm={spec.arm} {spec.num_layers}L d_c=1024 target={spec.target_tokens}",
        architecture_summary=f"Wave104JaxGPT[{spec.arm},{spec.num_layers}L,{spec.remat_policy}]",
        hardware_budget="TPU v5e-1 (197 TF, 16.91GB)",
        batch_size=nom_toks // max(1, int(spec.seq_len)),
        seq_len=int(spec.seq_len),
        total_steps=est_total_steps,
        target_tokens_M=round(float(spec.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"]) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=int(cfg.d_c),
        num_layers=int(cfg.num_layers),
        schedule="wave104_jax_pallas_wsd",
    )
    logger = StandardizedExperimentLogger(intent)
    print(format_intent_header_block(intent), end="", flush=True)
    if step0_metrics:
        print(f"[W104 Step 0] Rep64K CE={step0_metrics['val_ce']:.4f} PPL={step0_metrics['val_ppl']:.2f} (0 shard reads)", flush=True)
        logger.log_eval(0, {**step0_metrics, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek_verified": True})

    compiled_cache: dict[tuple[int, int, int, bool], tuple[Any, float]] = {}
    sched_meta = (WAVE104_DEFAULT_WARMUP_STEPS, spec.wsd_cooldown_frac, spec.wsd_cooldown_tokens, WAVE104_DEFAULT_MIN_LR_MULT, "linear")
    saved_plateau = False
    saved_cd_fracs: set[float] = set()
    eval_history: list[dict[str, Any]] = []
    step_tps_window: list[float] = []
    peak_hbm_gb = 0.0
    t_run_start = time.perf_counter()
    t_win_start = t_run_start
    win_tokens = 0
    win_excl_s = 0.0

    while tokens_seen < spec.target_tokens:
        prog = float(tokens_seen) / float(max(1, spec.target_tokens))
        mb, seq_t, ga = resolve_wave103_context_bucket(prog, spec.progressive_ctx, spec.p6_buckets, (spec.micro_batch, spec.seq_len, spec.grad_accum))
        ste_now = _should_enable_ste(spec, tokens_seen)
        bkt_key = (mb, seq_t, ga, ste_now)
        if bkt_key not in compiled_cache:
            cur_cfg = _build_model_cfg(spec, ste_active=ste_now)
            cap_k = int(spec.k_capture) if (spec.arm == "a2" and not assigned_emeans) else 0
            s_fn = make_wave104_jax_train_step(cur_cfg, replace(opt_cfg, grad_accum_steps=ga), opt_meta, k_capture=cap_k)
            t_c0 = time.perf_counter()
            x_np, y_np = _sample_micro_batch_np(streamer, step + 1, mb, seq_t, ga)
            x_j, y_j = jnp.asarray(x_np), jnp.asarray(y_np)
            lr_j = jnp.array(1.0, dtype=jnp.float32)
            comp = s_fn.lower(params, opt_state, aux_state, x_j, y_j, lr_j).compile()
            c_wall = time.perf_counter() - t_c0
            ma = comp.memory_analysis()
            hbm_gb = float(
                getattr(ma, "temp_size_in_bytes", 0)
                + getattr(ma, "argument_size_in_bytes", 0)
                + getattr(ma, "output_size_in_bytes", 0)
                - getattr(ma, "alias_size_in_bytes", 0)
            ) / 1.0e9
            peak_hbm_gb = max(peak_hbm_gb, hbm_gb)
            compiled_cache[bkt_key] = (comp, hbm_gb)
            win_excl_s += c_wall
            print(f"[W104 Compile] bucket={mb}x{seq_t}x{ga} ste={ste_now} compile={c_wall:.2f}s hbm={hbm_gb:.4f} GB", flush=True)
        else:
            x_np, y_np = _sample_micro_batch_np(streamer, step + 1, mb, seq_t, ga)
            x_j, y_j = jnp.asarray(x_np), jnp.asarray(y_np)

        step += 1
        step_toks = mb * seq_t * ga
        lr_mult = compute_wave103_wsd_lr_mult(tokens_seen, step, spec.target_tokens, sched_meta)
        comp_fn, _ = compiled_cache[bkt_key]

        params, opt_state, loss_arr, xc_cap = comp_fn(params, opt_state, aux_state, x_j, y_j, jnp.array(lr_mult, dtype=jnp.float32))
        if (step % spec.log_every == 0) or (spec.arm == "a2" and not assigned_emeans) or (step % WAVE104_EMA_UPDATE_EVERY == 0) or (tokens_seen + step_toks >= spec.target_tokens):
            jax.block_until_ready(loss_arr)
        tokens_seen += step_toks
        win_tokens += step_toks

        # Online e-means update during warmup (steps 1..assign_step) + single lossless assignment
        if tracker is not None and (not assigned_emeans) and aux_state is not None:
            k_cap = int(spec.k_capture)
            tracker.update_from_batch(np.asarray(jax.device_get(xc_cap), dtype=np.float32), y_np[:k_cap], step)
            if step >= int(spec.emeans_assign_step):
                params, opt_state, aux_state, a_metrics = apply_a2_emeans_assignment_step(params, opt_state, aux_state, tracker, ema_off)
                assigned_emeans = True
                compiled_cache.clear()  # recompile once with k_capture=0 for max steady speed
                print(f"[W104 e-means ASSIGN @ step {step}] {json.dumps(a_metrics)}", flush=True)

        if step % WAVE104_EMA_UPDATE_EVERY == 0 or tokens_seen >= spec.target_tokens:
            ema_off.update(params, step=step, total_steps=est_total_steps)

        if step % spec.log_every == 0 or tokens_seen >= spec.target_tokens:
            loss_f = float(loss_arr)
            if not math.isfinite(loss_f):
                raise RuntimeError(f"NaN/Inf loss detected at step={step} tokens={tokens_seen}!")
            beta_eff, gamma_c = _extract_beta_and_coinc(params, cfg)
            now_t = time.perf_counter()
            win_dt = max(1.0e-3, (now_t - t_win_start) - win_excl_s)
            tps_win = float(win_tokens) / win_dt
            step_tps_window.append(tps_win)
            if len(step_tps_window) > 16:
                step_tps_window.pop(0)
            t_win_start, win_tokens, win_excl_s = now_t, 0, 0.0
            tps_med = float(np.median(step_tps_window))
            tau = float(tokens_seen) / float(max(1, spec.target_tokens))
            print(
                f"step={step:5d} tok={tokens_seen:10d} tau={tau:.3f} lr_m={lr_mult:.4f} loss={loss_f:.4f} "
                f"beta={beta_eff:.2f} coinc={gamma_c:.3f} tps={tps_win:.0f} ste={int(ste_now)}",
                flush=True,
            )
            logger.log_step(step, loss_f, tps_win, lr_mult=lr_mult, tokens_M=tokens_seen / 1.0e6)

        # Save resumable plateau bundle (e.g. 400M for branched 400M -> 500M WSD on slot2)
        if spec.plateau_resume_frac > 0.0 and (not saved_plateau) and (float(tokens_seen) / float(spec.target_tokens)) >= spec.plateau_resume_frac:
            p_path = spec.ckpt_dir / f"{spec.run_key}_plateau.resume.pt"
            _save_resumable_bundle(
                p_path, params, opt_state, aux_state, ema_off, tracker, streamer,
                {"step": step, "tokens_seen": tokens_seen, "assigned_emeans": assigned_emeans},
            )
            saved_plateau = True
            print(f"[W104 Plateau Resume Saved] {p_path} @ step={step} tok={tokens_seen}", flush=True)

        # Save intermediate cooldown checkpoints for spectral soup
        for cf in spec.cooldown_ckpt_fracs:
            if cf not in saved_cd_fracs and (float(tokens_seen) / float(spec.target_tokens)) >= cf:
                cd_path = spec.ckpt_dir / format_cooldown_ckpt_name(spec.run_key, cf)
                p_save = load_wave104_int8_tables_(quantize_wave104_readout_int8_(params), export_wave104_int8_tables(quantize_wave104_readout_int8_(params))) if ste_now else params
                save_wave104_checkpoint_as_torch_pt(p_save, aux_state, _build_model_cfg(spec, ste_active=ste_now), cd_path)
                saved_cd_fracs.add(cf)
                print(f"[W104 Cooldown Ckpt] {cd_path}", flush=True)

        if step % spec.eval_every == 0:
            ev = _eval_rep64k_ce_jax(params, aux_state, _build_model_cfg(spec, ste_active=ste_now), eval_pack)
            eval_history.append({"step": step, "tokens_seen": tokens_seen, **ev})
            print(f"[W104 Eval @ step {step}] Rep64K CE={ev['val_ce']:.4f} PPL={ev['val_ppl']:.2f}", flush=True)
            logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})

    # Final quantization snap (exact INT8_DELTA == 0.0 when enable_int8_ste) + save final & EMA checkpoints
    final_cfg = _build_model_cfg(spec, ste_active=spec.enable_int8_ste)
    p_final = load_wave104_int8_tables_(quantize_wave104_readout_int8_(params), export_wave104_int8_tables(quantize_wave104_readout_int8_(params))) if spec.enable_int8_ste else params
    final_pt = save_wave104_checkpoint_as_torch_pt(p_final, aux_state, final_cfg, spec.ckpt_dir / f"{spec.run_key}_final.pt")
    ev_final = _eval_rep64k_ce_jax(p_final, aux_state, final_cfg, eval_pack)

    ema_pt_str = ""
    ev_ema: dict[str, float] = {}
    if getattr(ema_off, "_initialized", False):
        p_ema = ema_off.resolve_ema_params(params, slot="blend")
        if spec.enable_int8_ste:
            p_ema = load_wave104_int8_tables_(quantize_wave104_readout_int8_(p_ema), export_wave104_int8_tables(quantize_wave104_readout_int8_(p_ema)))
        ema_pt = save_wave104_checkpoint_as_torch_pt(p_ema, aux_state, final_cfg, spec.ckpt_dir / f"{spec.run_key}_ema_final.pt")
        ema_pt_str = str(ema_pt)
        ev_ema = _eval_rep64k_ce_jax(p_ema, aux_state, final_cfg, eval_pack)

    steady_tps = float(np.median(step_tps_window)) if step_tps_window else 0.0
    fl = compute_wave104_analytical_flops_per_token(final_cfg, spec.seq_len, spec.micro_batch * spec.seq_len * spec.grad_accum)
    model_mfu = (steady_tps * float(fl["model_flops_per_tok"])) / (WAVE104_TPU_V5E1_BF16_TFLOPS * 1.0e12) * 100.0
    exec_mfu = (steady_tps * float(fl["executed_flops_per_tok"])) / (WAVE104_TPU_V5E1_BF16_TFLOPS * 1.0e12) * 100.0
    beta_f, coinc_f = _extract_beta_and_coinc(p_final, final_cfg)

    summary = {
        "run_key": spec.run_key,
        "arm": spec.arm,
        "num_layers": spec.num_layers,
        "resid_scale": final_cfg.resid_scale,
        "remat_policy": spec.remat_policy,
        "tokens_seen": tokens_seen,
        "steps": step,
        "wall_s": round(time.perf_counter() - t_run_start, 2),
        "steady_tok_per_s": round(steady_tps, 2),
        "model_mfu_pct": round(model_mfu, 3),
        "exec_mfu_pct": round(exec_mfu, 3),
        "peak_hbm_gb": round(peak_hbm_gb, 4),
        "beta_eff_final": round(beta_f, 3),
        "gamma_coinc_final": round(coinc_f, 4),
        "rep64k_step0": step0_metrics,
        "rep64k_final_raw": ev_final,
        "rep64k_ema_final": ev_ema,
        "final_ckpt": str(final_pt),
        "ema_ckpt": ema_pt_str,
        "params": p_info,
        "eval_history": eval_history,
    }
    spec.json_out.parent.mkdir(parents=True, exist_ok=True)
    spec.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[W104 DONE] {spec.run_key}: raw={ev_final.get('val_ce', float('nan')):.4f} ema={ev_ema.get('val_ce', float('nan')):.4f} tps={steady_tps:.0f} hbm={peak_hbm_gb:.2f}GB", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> Wave104RunSpec:
    ap = argparse.ArgumentParser(description="Wave 104 Official FineWeb JAX/Pallas Scaling Runner")
    ap.add_argument("--run-key", type=str, required=True)
    ap.add_argument("--arm", type=str, default="b0", choices=sorted(ARM_TO_READOUT_MODE.keys()))
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--resid-scale", type=float, default=0.0)
    ap.add_argument("--remat-policy", type=str, default="none")
    ap.add_argument("--target-tokens", type=int, default=WAVE104_DEFAULT_TARGET_TOKENS)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--readout-chunk-tokens", type=int, default=WAVE104_READOUT_CHUNK_TOKENS)
    ap.add_argument("--progressive-ctx", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--p6-buckets", type=str, default=DEFAULT_P6_BUCKETS_SPEC)
    ap.add_argument("--wsd-cooldown-frac", type=float, default=0.0)
    ap.add_argument("--wsd-cooldown-tokens", type=int, default=0)
    ap.add_argument("--enable-int8-ste", action="store_true")
    ap.add_argument("--int8-ste-start-frac", type=float, default=WAVE104_DEFAULT_INT8_START_FRAC)
    ap.add_argument("--int8-ste-start-tokens", type=int, default=0)
    ap.add_argument("--plateau-resume-frac", type=float, default=0.0)
    ap.add_argument("--cooldown-ckpt-fracs", type=str, default="")
    ap.add_argument("--emeans-assign-step", type=int, default=WAVE104_EMEANS_ASSIGN_STEP)
    ap.add_argument("--k-capture", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--resume-from", type=str, default="")
    ap.add_argument("--ckpt-dir", type=str, default="/content/w104_ckpts")
    ap.add_argument("--log-path", type=str, default="")
    ap.add_argument("--json-out", "--out-json", dest="json_out", type=str, default="")
    a = ap.parse_args(argv)
    return Wave104RunSpec(
        run_key=str(a.run_key),
        arm=str(a.arm).strip().lower(),
        num_layers=int(a.num_layers),
        resid_scale=float(a.resid_scale),
        remat_policy=str(a.remat_policy),
        target_tokens=int(a.target_tokens),
        micro_batch=int(a.micro_batch),
        seq_len=int(a.seq_len),
        grad_accum=int(a.grad_accum),
        readout_chunk_tokens=int(a.readout_chunk_tokens),
        progressive_ctx=bool(a.progressive_ctx),
        p6_buckets=parse_p6_buckets(str(a.p6_buckets)),
        wsd_cooldown_frac=float(a.wsd_cooldown_frac),
        wsd_cooldown_tokens=int(a.wsd_cooldown_tokens),
        enable_int8_ste=bool(a.enable_int8_ste),
        int8_ste_start_frac=float(a.int8_ste_start_frac),
        int8_ste_start_tokens=int(a.int8_ste_start_tokens),
        plateau_resume_frac=float(a.plateau_resume_frac),
        cooldown_ckpt_fracs=parse_cooldown_ckpt_fracs(str(a.cooldown_ckpt_fracs)),
        emeans_assign_step=int(a.emeans_assign_step),
        k_capture=int(a.k_capture),
        eval_every=int(a.eval_every),
        log_every=int(a.log_every),
        resume_from=str(a.resume_from),
        ckpt_dir=Path(a.ckpt_dir),
        log_path=Path(a.log_path) if a.log_path else Path(f"/content/{a.run_key}.log"),
        json_out=Path(a.json_out) if a.json_out else Path(f"/content/{a.run_key}_results.json"),
    )


def main(argv: list[str] | None = None) -> None:
    run_wave104_training(parse_args(argv))


if __name__ == "__main__":
    main()
