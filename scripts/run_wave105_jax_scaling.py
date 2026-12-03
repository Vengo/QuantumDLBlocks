#!/usr/bin/env python3
"""Official FineWeb JAX/Pallas + Optax Scaling Runner for Wave 105 (`12L+S2`, `8L+S2`, `A2+S2`, `32K->64K->128K` Ramp).

When to Use This Script:
- Execute Wave 105 runs on Cloud TPU `v5e-1` using Official `FineWeb` (`kjj0/fineweb10B-gpt2`):
  - Track A: `12L` (`1/sqrt(12)`) + uncapped `S2` (`gamma_max=12`) + `beta_max=100` + `32K->64K->128K` ramp.
  - Track B: `8L` `A2+S2` (`V_head=8192, K=32, C_max=1344, d_tail=1024`, root+fine `S2`) + `beta_max=100` + ramp.
  - Track C: `8L` uncapped `S2` (`gamma_max=12`) + `beta_max=100` + ramp.
- Enforces strict zero-data-peek Step-0 `Rep64K` spy check, token-indexed `b_raw`/`coinc_raw` freeze/ramp,
  token-invariant `p_tail`-retracted CPU $S^1$ EMA, zero-OOM `bf16` resumable `400M` plateau saves, and `INT8` STE.

Why It Was Built & Provenance (`Wave 105` / `EXPERIMENT_PLAN_125.md` / Rule 6):
- First-class `Build-Before-Launch` Wave 105 trainer keeping all Waves 95-104 and frozen files untouched.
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

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Claim JAX TPU backend BEFORE importing `torch`.
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, HAS_PALLAS_TPU, Wave103BornAttnConfig  # noqa: E402
if HAS_JAX:
    import jax
    import jax.numpy as jnp
    _ = jax.devices()
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

import torch  # noqa: E402

from qdlblocks_jax.wave103_pallas_quantum_gpt import (  # noqa: E402
    _flatten_params,
    _leaf_to_torch_tensor,
    _torch_tensor_to_leaf,
    _unflatten_params,
)
from qdlblocks_jax.wave104_emeans_adaptive_povm import (  # noqa: E402
    Wave104EMeansConfig,
    Wave104SphericalEMeansTracker,
)
from qdlblocks_jax.wave105_a2s2_and_capped_beta import (  # noqa: E402
    WAVE105_12L_RESID_SCALE,
    WAVE105_A2_BUCKET_TOK_CAP,
    WAVE105_A2_CLUSTER_CAP,
    WAVE105_A2_HEAD_VOCAB,
    WAVE105_A2_NUM_CLUSTERS,
    WAVE105_A2_TAIL_DIM,
    WAVE105_BETA_MAX,
    WAVE105_READOUT_CHUNK_TOKENS,
    WAVE105_S2_COINC_MAX,
    Wave105JaxModelConfig,
    Wave105JaxReadoutConfig,
    compute_capped_beta_eff_np,
    compute_wave105_analytical_flops_per_token,
    count_wave103_parameter_breakdown,
    export_wave104_int8_tables,
    init_wave105_aux_state,
    init_wave105_jax_params,
    load_wave104_int8_tables_,
    prepare_wave105_step_weights,
    quantize_wave104_readout_int8_,
    save_wave105_checkpoint_as_torch_pt,
    wave105_forward_loss_from_hoisted,
)
from qdlblocks_jax.wave105_optax_muon import (  # noqa: E402
    WAVE105_EMA_HORIZON_TOKENS,
    WAVE105_EMA_UPDATE_EVERY_TOKENS,
    Wave105JaxOptimConfig,
    Wave105TokenInvariantCPUEmaOffloader,
    apply_a2s2_emeans_assignment_step,
    build_wave105_jax_train_state,
    compute_token_beta_mult,
    make_wave105_jax_train_step,
)
from scripts.bench_wave105_v5e1_gate import WAVE105_ARM_TO_MODE, WAVE105_TPU_V5E1_BF16_TFLOPS  # noqa: E402
from scripts.run_wave103_jax_pallas_scaling import (  # noqa: E402
    REP64K_CANONICAL_SEQ_LEN,
    compute_wave103_wsd_lr_mult,
    extract_streamer_state,
    format_cooldown_ckpt_name,
    parse_cooldown_ckpt_fracs,
    resolve_resume_num_shards,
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
)
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import ensure_official_fineweb_shards_cached  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_125.md Section 3
# ==============================================================================
WAVE105_RAMP_LR_SCALE_32K: float = math.sqrt(32_768.0 / 65_536.0)
WAVE105_RAMP_LR_SCALE_128K: float = 1.25
WAVE105_DEFAULT_WARMUP_TOKENS: int = 6_553_600
WAVE105_DEFAULT_MIN_LR_MULT: float = 0.02
WAVE105_DEFAULT_INT8_START_FRAC: float = 0.80
WAVE105_EMEANS_ASSIGN_TOKENS: int = 13_107_200
WAVE105_REP64K_BATCH_SIZE: int = 2
WAVE105_DEFAULT_SEED: int = 1337


@dataclass(frozen=True)
class Wave105RunSpec:
    """Bundled run specification for `run_wave105_jax_scaling`."""

    run_key: str
    arm: str
    num_layers: int
    resid_scale: float
    remat_policy: str
    target_tokens: int
    readout_chunk_tokens: int
    beta_max: float
    coinc_max: float
    enable_batch_ramp: bool
    wsd_cooldown_frac: float
    enable_int8_ste: bool
    int8_ste_start_frac: float
    plateau_resume_frac: float
    cooldown_ckpt_fracs: tuple[float, ...]
    emeans_assign_tokens: int
    k_capture: int
    eval_every_tokens: int
    log_every: int
    ckpt_dir: Path
    log_path: Path
    json_out: Path


def resolve_wave105_schedule_bucket(prog: float, enable_batch_ramp: bool) -> tuple[int, int, int, float]:
    """Return `(micro_batch, seq_len, grad_accum, lr_scale)` matching `P6` + `32K -> 64K -> 128K`."""
    if not enable_batch_ramp:
        if prog < 0.10:
            return (8, 512, 16, 1.0)
        if prog < 0.35:
            return (4, 1024, 16, 1.0)
        return (2, 2048, 16, 1.0)
    if prog < 0.10:
        return (8, 512, 8, WAVE105_RAMP_LR_SCALE_32K)
    if prog < 0.25:
        return (4, 1024, 8, WAVE105_RAMP_LR_SCALE_32K)
    if prog < 0.35:
        return (4, 1024, 16, 1.0)
    if prog < 0.70:
        return (2, 2048, 16, 1.0)
    return (2, 2048, 32, WAVE105_RAMP_LR_SCALE_128K)


def _build_model_cfg(spec: Wave105RunSpec, ste_active: bool) -> Wave105JaxModelConfig:
    mode = WAVE105_ARM_TO_MODE[spec.arm]
    r_sc = float(spec.resid_scale) if float(spec.resid_scale) > 0.0 else (WAVE105_12L_RESID_SCALE if spec.num_layers >= 12 else 1.0)
    return Wave105JaxModelConfig(
        d_c=1024,
        n_heads=16,
        num_layers=int(spec.num_layers),
        max_seq_len=2048,
        bfloat16_weights=True,
        remat_policy=str(spec.remat_policy),
        gemm_layout="split_4gemm",
        resid_scale=r_sc,
        attn_cfg=Wave103BornAttnConfig(window_size=256, block_q=256, block_k=512, use_pallas=bool(HAS_PALLAS_TPU)),
        readout_cfg=Wave105JaxReadoutConfig(
            readout_mode=mode,
            d_model_ri=2048,
            vocab_size=50_257,
            vocab_pad=50_304,
            chunk_tokens=int(spec.readout_chunk_tokens),
            head_vocab=WAVE105_A2_HEAD_VOCAB,
            num_clusters=WAVE105_A2_NUM_CLUSTERS,
            cluster_cap=WAVE105_A2_CLUSTER_CAP,
            tail_dim=WAVE105_A2_TAIL_DIM,
            bucket_tok_cap=WAVE105_A2_BUCKET_TOK_CAP,
            coinc_max=float(spec.coinc_max),
            beta_max=float(spec.beta_max),
            enable_int8_ste=bool(ste_active),
            w_eff_transposed_layout=True,
        ),
    )


def _sample_micro_batch_np(streamer: BOSAlignedMultiShardStreamer, step_seed: int, mb: int, seq_t: int, ga: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for g_i in range(int(ga)):
        xb, yb, _ = streamer.sample_sequential_batch(step_idx=step_seed * int(ga) + g_i, batch_size=int(mb), seq_len=int(seq_t), device=torch.device("cpu"))
        xs.append(xb.numpy().astype(np.int32))
        ys.append(yb.numpy().astype(np.int32))
    return np.stack(xs, axis=0), np.stack(ys, axis=0)


def _eval_rep64k_ce_jax(params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave105JaxModelConfig, eval_pack: tuple[torch.Tensor, torch.Tensor]) -> dict[str, float]:
    x_all, y_all = eval_pack
    n_seq = int(x_all.size(0))
    hw = prepare_wave105_step_weights(params, aux_state, cfg, eval_mode=True)

    @jax.jit
    def _eval_step(hw_in: dict[str, Any], aux_in: dict[str, Any] | None, xb: Any, yb: Any) -> Any:
        return wave105_forward_loss_from_hoisted(hw_in, xb, yb, cfg, aux_state=aux_in, return_aux=False)

    tot_loss = 0.0
    n_batches = 0
    bsz = WAVE105_REP64K_BATCH_SIZE
    for i0 in range(0, n_seq, bsz):
        i1 = min(n_seq, i0 + bsz)
        xb = jnp.asarray(x_all[i0:i1].numpy().astype(np.int32))
        yb = jnp.asarray(y_all[i0:i1].numpy().astype(np.int32))
        tot_loss += float(_eval_step(hw, aux_state, xb, yb))
        n_batches += 1
    val_ce = tot_loss / float(max(1, n_batches))
    return {"val_ce": val_ce, "val_ppl": math.exp(min(20.0, val_ce))}


def _extract_scalars(params: dict[str, Any], cfg: Wave105JaxModelConfig) -> tuple[float, float, float]:
    ro = params["readout"]
    rc = cfg.readout_cfg
    b_raw = float(_leaf_to_torch_tensor(ro["b_raw"]).float().item())
    beta_eff = compute_capped_beta_eff_np(b_raw, int(rc.d_model_ri), float(rc.beta_floor_ratio), float(rc.beta_slope), float(rc.beta_max))
    g_r = float(_leaf_to_torch_tensor(ro["coinc_raw"]).float().item())
    gamma_r = float(rc.coinc_max) * ((g_r * g_r) / (1.0 + g_r * g_r))
    gamma_f = 0.0
    if "coinc_fine_raw" in ro:
        g_f = float(_leaf_to_torch_tensor(ro["coinc_fine_raw"]).float().item())
        gamma_f = float(rc.coinc_max) * ((g_f * g_f) / (1.0 + g_f * g_f))
    return beta_eff, gamma_r, gamma_f


def _save_resumable_bundle(
    path: Path, params: dict[str, Any], opt_state: dict[str, Any], aux_state: dict[str, Any] | None, ema_off: Wave105TokenInvariantCPUEmaOffloader, streamer: BOSAlignedMultiShardStreamer, meta: dict[str, Any]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    p_sd = {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(params).items()}
    o_sd = {
        "step": int(opt_state["step"]),
        "muon_buf": {k: _leaf_to_torch_tensor(v) for k, v in opt_state["muon_buf"].items()},
        "adam_m": {k: _leaf_to_torch_tensor(v) for k, v in opt_state["adam_m"].items()},
        "adam_v": {k: _leaf_to_torch_tensor(v) for k, v in opt_state["adam_v"].items()},
    }
    a_sd = {k: _leaf_to_torch_tensor(v) for k, v in aux_state.items()} if aux_state is not None else None
    tmp = path.with_suffix(".resume.tmp")
    torch.save({"params": p_sd, "opt_state": o_sd, "aux_state": a_sd, "ema": ema_off.pack_as_torch_tensors(), "streamer": extract_streamer_state(streamer), "meta": meta}, tmp)
    tmp.replace(path)
    gc.collect()


def _compute_w105_wsd_lr(tokens_seen: int, target_tokens: int, cooldown_frac: float) -> float:
    if tokens_seen < WAVE105_DEFAULT_WARMUP_TOKENS:
        return max(0.05, float(tokens_seen + 1) / float(WAVE105_DEFAULT_WARMUP_TOKENS))
    cd_start = int(round(float(target_tokens) * (1.0 - float(cooldown_frac))))
    if float(cooldown_frac) <= 0.0 or tokens_seen < cd_start:
        return 1.0
    cd_span = max(1, int(target_tokens) - cd_start)
    frac = min(1.0, max(0.0, float(tokens_seen - cd_start) / float(cd_span)))
    return 1.0 - frac * (1.0 - WAVE105_DEFAULT_MIN_LR_MULT)


def run_wave105_training(spec: Wave105RunSpec) -> dict[str, Any]:
    """Execute one Wave 105 `v5e-1` training run with `32K->64K->128K` ramp and strict Step-0 legality."""
    cfg = _build_model_cfg(spec, ste_active=False)
    opt_cfg = Wave105JaxOptimConfig(head_adam_fp32_mv=True)
    params = init_wave105_jax_params(cfg, seed=WAVE105_DEFAULT_SEED)
    aux_state = init_wave105_aux_state(cfg)
    opt_state, opt_meta = build_wave105_jax_train_state(params, cfg, opt_cfg)
    p_info = count_wave103_parameter_breakdown(params, aux_state)
    ema_off = Wave105TokenInvariantCPUEmaOffloader(horizon_tokens=WAVE105_EMA_HORIZON_TOKENS)
    tracker = (
        Wave104SphericalEMeansTracker(
            Wave104EMeansConfig(
                vocab_size=cfg.readout_cfg.vocab_size,
                head_vocab=cfg.readout_cfg.head_vocab,
                num_clusters=cfg.readout_cfg.num_clusters,
                cluster_cap=cfg.readout_cfg.cluster_cap,
                d_model_ri=cfg.readout_cfg.d_model_ri,
            )
        )
        if spec.arm == "a2s2"
        else None
    )

    if (not DEFAULT_FINEWEB_VAL_PATH.exists()) or DEFAULT_FINEWEB_VAL_PATH.stat().st_size < W83C_MIN_VAL_SHARD_BYTES:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))
    eval_pack = load_rep64k_or_synthetic_pack(
        REP64K_CANONICAL_SEQ_LEN, 0, valid_vocab_size=cfg.readout_cfg.vocab_size, val_shard_path=DEFAULT_FINEWEB_VAL_PATH
    )
    with _TrainingShardReadSpy() as spy:
        step0_metrics = _eval_rep64k_ce_jax(params, aux_state, cfg, eval_pack)
    if spy.violations:
        raise RuntimeError(f"Step-0 zero-data-peek violated: {spy.violations}")

    n_shards = resolve_resume_num_shards(spec.target_tokens, None)
    train_paths = ensure_official_fineweb_shards_cached(max_shards=n_shards)
    streamer = BOSAlignedMultiShardStreamer(shard_paths=train_paths, packing_mode="bos_aligned_100pct", max_streams=16)

    intent = ExperimentIntentSpec(
        run_key=spec.run_key,
        wave_id="W105",
        plan_id="EXPERIMENT_PLAN_125",
        task_domain="fineweb_speedrun",
        hypothesis_intent=f"Wave 105 arm={spec.arm} {spec.num_layers}L beta_max={spec.beta_max} coinc_max={spec.coinc_max} ramp={spec.enable_batch_ramp}",
        architecture_summary=f"Wave105JaxGPT[{spec.arm},{spec.num_layers}L,{spec.remat_policy}]",
        hardware_budget="TPU v5e-1 (197 TF, 16.91GB)",
        batch_size=32,
        seq_len=2048,
        total_steps=max(1, int(spec.target_tokens // 65_536)),
        target_tokens_M=round(float(spec.target_tokens) / 1.0e6, 3),
        params_M=round(float(p_info["total_params"]) / 1.0e6, 2),
        active_dense_params_M=round(float(p_info["trunk_params"] + p_info["readout_params"]) / 1.0e6, 2),
        embed_dim=int(cfg.d_c),
        num_layers=int(cfg.num_layers),
        schedule="wave105_critical_batch_ramp_wsd",
    )
    logger = StandardizedExperimentLogger(intent)
    print(format_intent_header_block(intent), end="", flush=True)
    print(f"[W105 Step 0] Rep64K CE={step0_metrics['val_ce']:.4f} PPL={step0_metrics['val_ppl']:.2f} (0 shard reads)", flush=True)
    logger.log_eval(0, {**step0_metrics, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek_verified": True})

    compiled_cache: dict[tuple[int, int, int, bool, int], tuple[Any, float]] = {}
    step, tokens_seen = 0, 0
    next_ema_tok = WAVE105_EMA_UPDATE_EVERY_TOKENS
    next_eval_tok = int(spec.eval_every_tokens)
    assigned_emeans = False
    saved_plateau = False
    saved_cd_fracs: set[float] = set()
    eval_history: list[dict[str, Any]] = []
    step_tps_window: list[float] = []
    peak_hbm_gb = 0.0
    t_run_start = time.perf_counter()
    t_win_start, win_tokens, win_excl_s = t_run_start, 0, 0.0

    while tokens_seen < spec.target_tokens:
        prog = float(tokens_seen) / float(max(1, spec.target_tokens))
        mb, seq_t, ga, lr_scale = resolve_wave105_schedule_bucket(prog, spec.enable_batch_ramp)
        ste_now = bool(spec.enable_int8_ste and prog >= float(spec.int8_ste_start_frac))
        cap_k = int(spec.k_capture) if (spec.arm == "a2s2" and not assigned_emeans) else 0
        bkt_key = (mb, seq_t, ga, ste_now, cap_k)
        if bkt_key not in compiled_cache:
            cur_cfg = _build_model_cfg(spec, ste_active=ste_now)
            s_fn = make_wave105_jax_train_step(cur_cfg, opt_meta, k_capture=cap_k)
            t_c0 = time.perf_counter()
            x_np, y_np = _sample_micro_batch_np(streamer, step + 1, mb, seq_t, ga)
            x_j, y_j = jnp.asarray(x_np), jnp.asarray(y_np)
            z1 = jnp.array(1.0, dtype=jnp.float32)
            comp = s_fn.lower(params, opt_state, aux_state, x_j, y_j, z1, z1).compile()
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
            print(f"[W105 Compile] bucket={mb}x{seq_t}x{ga} ({(mb*seq_t*ga)//1024}K) ste={ste_now} cap={cap_k} compile={c_wall:.2f}s hbm={hbm_gb:.4f} GB", flush=True)
        else:
            x_np, y_np = _sample_micro_batch_np(streamer, step + 1, mb, seq_t, ga)
            x_j, y_j = jnp.asarray(x_np), jnp.asarray(y_np)

        step += 1
        step_toks = mb * seq_t * ga
        wsd_lr = _compute_w105_wsd_lr(tokens_seen, spec.target_tokens, spec.wsd_cooldown_frac)
        lr_eff = wsd_lr * lr_scale
        beta_m = compute_token_beta_mult(tokens_seen, opt_cfg)
        comp_fn, _ = compiled_cache[bkt_key]
        params, opt_state, loss_arr, xc_cap = comp_fn(
            params, opt_state, aux_state, x_j, y_j, jnp.array(lr_eff, dtype=jnp.float32), jnp.array(beta_m, dtype=jnp.float32)
        )
        need_sync = (step % spec.log_every == 0) or (cap_k > 0) or (tokens_seen + step_toks >= next_ema_tok) or (tokens_seen + step_toks >= spec.target_tokens)
        if need_sync:
            jax.block_until_ready(loss_arr)
        tokens_seen += step_toks
        win_tokens += step_toks

        if tracker is not None and (not assigned_emeans) and aux_state is not None:
            tracker.update_from_batch(np.asarray(jax.device_get(xc_cap), dtype=np.float32), y_np[:cap_k], step)
            if tokens_seen >= int(spec.emeans_assign_tokens):
                params, opt_state, aux_state, a_metrics = apply_a2s2_emeans_assignment_step(params, opt_state, aux_state, tracker, ema_off)
                assigned_emeans = True
                compiled_cache.clear()
                print(f"[W105 e-means ASSIGN @ step {step} tok={tokens_seen}] {json.dumps(a_metrics)}", flush=True)

        if tokens_seen >= next_ema_tok or tokens_seen >= spec.target_tokens:
            ema_off.update(params, tokens_seen=tokens_seen)
            while next_ema_tok <= tokens_seen:
                next_ema_tok += WAVE105_EMA_UPDATE_EVERY_TOKENS

        if step % spec.log_every == 0 or tokens_seen >= spec.target_tokens:
            loss_f = float(loss_arr)
            if not math.isfinite(loss_f):
                raise RuntimeError(f"NaN/Inf loss detected at step={step} tokens={tokens_seen}!")
            beta_eff, g_r, g_f = _extract_scalars(params, cfg)
            now_t = time.perf_counter()
            win_dt = max(1.0e-3, (now_t - t_win_start) - win_excl_s)
            tps_win = float(win_tokens) / win_dt
            step_tps_window.append(tps_win)
            if len(step_tps_window) > 16:
                step_tps_window.pop(0)
            t_win_start, win_tokens, win_excl_s = now_t, 0, 0.0
            tau = float(tokens_seen) / float(max(1, spec.target_tokens))
            print(
                f"step={step:5d} tok={tokens_seen:10d} B={step_toks//1024:3d}K tau={tau:.3f} lr_m={lr_eff:.4f} "
                f"loss={loss_f:.4f} beta={beta_eff:.2f} g_r={g_r:.3f} g_f={g_f:.3f} tps={tps_win:.0f} ste={int(ste_now)}",
                flush=True,
            )
            logger.log_step(step, loss_f, tps_win, lr_mult=lr_eff, tokens_M=tokens_seen / 1.0e6)

        if spec.plateau_resume_frac > 0.0 and (not saved_plateau) and (float(tokens_seen) / float(spec.target_tokens)) >= spec.plateau_resume_frac:
            p_path = spec.ckpt_dir / f"{spec.run_key}_plateau.resume.pt"
            _save_resumable_bundle(p_path, params, opt_state, aux_state, ema_off, streamer, {"step": step, "tokens_seen": tokens_seen})
            saved_plateau = True
            print(f"[W105 Plateau Resume Saved] {p_path} @ step={step} tok={tokens_seen}", flush=True)

        for cf in spec.cooldown_ckpt_fracs:
            if cf not in saved_cd_fracs and (float(tokens_seen) / float(spec.target_tokens)) >= cf:
                cd_path = spec.ckpt_dir / format_cooldown_ckpt_name(spec.run_key, cf)
                p_q = quantize_wave104_readout_int8_(params) if ste_now else params
                p_save = load_wave104_int8_tables_(p_q, export_wave104_int8_tables(p_q)) if ste_now else params
                save_wave105_checkpoint_as_torch_pt(p_save, _build_model_cfg(spec, ste_active=ste_now), cd_path, aux_state=aux_state)
                saved_cd_fracs.add(cf)
                print(f"[W105 Cooldown Ckpt] {cd_path}", flush=True)

        if tokens_seen >= next_eval_tok and tokens_seen < spec.target_tokens:
            t_ev0 = time.perf_counter()
            ev = _eval_rep64k_ce_jax(params, aux_state, _build_model_cfg(spec, ste_active=ste_now), eval_pack)
            win_excl_s += time.perf_counter() - t_ev0
            eval_history.append({"step": step, "tokens_seen": tokens_seen, **ev})
            print(f"[W105 Eval step={step} tok={tokens_seen}] Rep64K CE={ev['val_ce']:.4f} PPL={ev['val_ppl']:.2f}", flush=True)
            logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k"})
            while next_eval_tok <= tokens_seen:
                next_eval_tok += int(spec.eval_every_tokens)

    ste_fin = bool(spec.enable_int8_ste)
    fin_cfg = _build_model_cfg(spec, ste_active=ste_fin)
    p_fin = quantize_wave104_readout_int8_(params) if ste_fin else params
    p_fin = load_wave104_int8_tables_(p_fin, export_wave104_int8_tables(p_fin)) if ste_fin else p_fin
    fin_ckpt = spec.ckpt_dir / f"{spec.run_key}_final.pt"
    save_wave105_checkpoint_as_torch_pt(p_fin, fin_cfg, fin_ckpt, aux_state=aux_state)
    ev_raw = _eval_rep64k_ce_jax(p_fin, aux_state, fin_cfg, eval_pack)

    ema_p = ema_off.export_params()
    if ste_fin:
        ema_p = quantize_wave104_readout_int8_(ema_p)
        ema_p = load_wave104_int8_tables_(ema_p, export_wave104_int8_tables(ema_p))
    ema_ckpt = spec.ckpt_dir / f"{spec.run_key}_ema_final.pt"
    save_wave105_checkpoint_as_torch_pt(ema_p, fin_cfg, ema_ckpt, aux_state=aux_state)
    ev_ema = _eval_rep64k_ce_jax(ema_p, aux_state, fin_cfg, eval_pack)

    beta_fin, g_r_fin, g_f_fin = _extract_scalars(p_fin, fin_cfg)
    med_tps = float(np.median(step_tps_window)) if step_tps_window else 0.0
    fl = compute_wave105_analytical_flops_per_token(fin_cfg, 2048, 65_536)
    out = {
        "run_key": spec.run_key,
        "arm": spec.arm,
        "num_layers": int(spec.num_layers),
        "resid_scale": float(fin_cfg.resid_scale),
        "remat_policy": str(spec.remat_policy),
        "beta_max": float(spec.beta_max),
        "coinc_max": float(spec.coinc_max),
        "enable_batch_ramp": bool(spec.enable_batch_ramp),
        "tokens_seen": int(tokens_seen),
        "steps": int(step),
        "wall_s": round(time.perf_counter() - t_run_start, 2),
        "steady_tok_per_s": round(med_tps, 2),
        "model_mfu_pct": round(100.0 * (med_tps * fl["model_flops_per_tok"] / 1.0e12) / WAVE105_TPU_V5E1_BF16_TFLOPS, 3),
        "exec_mfu_pct": round(100.0 * (med_tps * fl["executed_flops_per_tok"] / 1.0e12) / WAVE105_TPU_V5E1_BF16_TFLOPS, 3),
        "peak_hbm_gb": round(peak_hbm_gb, 4),
        "beta_eff_final": round(beta_fin, 3),
        "gamma_coinc_final": round(g_r_fin, 4),
        "gamma_fine_final": round(g_f_fin, 4),
        "rep64k_step0": step0_metrics,
        "rep64k_final_raw": ev_raw,
        "rep64k_ema_final": ev_ema,
        "final_ckpt": str(fin_ckpt),
        "ema_ckpt": str(ema_ckpt),
        "params": p_info,
        "eval_history": eval_history,
    }
    spec.json_out.parent.mkdir(parents=True, exist_ok=True)
    spec.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[W105 DONE] {spec.run_key} | raw={ev_raw['val_ce']:.4f} ema={ev_ema['val_ce']:.4f} beta={beta_fin:.2f} g_r={g_r_fin:.3f} g_f={g_f_fin:.3f} -> {spec.json_out}", flush=True)
    return out


def parse_args() -> Wave105RunSpec:
    p = argparse.ArgumentParser(description="Wave 105 JAX/Pallas TPU v5e-1 Scaling Runner.")
    p.add_argument("--run-key", type=str, required=True)
    p.add_argument("--arm", type=str, default="s2", choices=list(WAVE105_ARM_TO_MODE.keys()))
    p.add_argument("--num-layers", type=int, default=12)
    p.add_argument("--resid-scale", type=float, default=0.0)
    p.add_argument("--remat-policy", type=str, default="dots_attn_all")
    p.add_argument("--target-tokens", type=int, default=250_000_000)
    p.add_argument("--readout-chunk-tokens", type=int, default=WAVE105_READOUT_CHUNK_TOKENS)
    p.add_argument("--beta-max", type=float, default=WAVE105_BETA_MAX)
    p.add_argument("--coinc-max", type=float, default=WAVE105_S2_COINC_MAX)
    p.add_argument("--no-batch-ramp", action="store_true")
    p.add_argument("--wsd-cooldown-frac", type=float, default=0.20)
    p.add_argument("--enable-int8-ste", action="store_true")
    p.add_argument("--int8-ste-start-frac", type=float, default=WAVE105_DEFAULT_INT8_START_FRAC)
    p.add_argument("--plateau-resume-frac", type=float, default=0.0)
    p.add_argument("--cooldown-ckpt-fracs", type=str, default="0.92,0.96")
    p.add_argument("--emeans-assign-tokens", type=int, default=WAVE105_EMEANS_ASSIGN_TOKENS)
    p.add_argument("--k-capture", type=int, default=2)
    p.add_argument("--eval-every-tokens", type=int, default=32_768_000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--ckpt-dir", type=Path, default=Path("/content/w105_ckpts"))
    p.add_argument("--log-path", type=Path, default=None)
    p.add_argument("--json-out", "--out-json", dest="json_out", type=Path, default=None)
    a = p.parse_args()
    return Wave105RunSpec(
        run_key=str(a.run_key),
        arm=str(a.arm),
        num_layers=int(a.num_layers),
        resid_scale=float(a.resid_scale),
        remat_policy=str(a.remat_policy),
        target_tokens=int(a.target_tokens),
        readout_chunk_tokens=int(a.readout_chunk_tokens),
        beta_max=float(a.beta_max),
        coinc_max=float(a.coinc_max),
        enable_batch_ramp=not bool(a.no_batch_ramp),
        wsd_cooldown_frac=float(a.wsd_cooldown_frac),
        enable_int8_ste=bool(a.enable_int8_ste),
        int8_ste_start_frac=float(a.int8_ste_start_frac),
        plateau_resume_frac=float(a.plateau_resume_frac),
        cooldown_ckpt_fracs=parse_cooldown_ckpt_fracs(a.cooldown_ckpt_fracs),
        emeans_assign_tokens=int(a.emeans_assign_tokens),
        k_capture=int(a.k_capture),
        eval_every_tokens=int(a.eval_every_tokens),
        log_every=int(a.log_every),
        ckpt_dir=Path(a.ckpt_dir),
        log_path=Path(a.log_path) if a.log_path else Path(f"/content/{a.run_key}.log"),
        json_out=Path(a.json_out) if a.json_out else Path(f"/content/{a.run_key}_results.json"),
    )


if __name__ == "__main__":
    run_wave105_training(parse_args())
