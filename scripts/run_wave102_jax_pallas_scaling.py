#!/usr/bin/env python3
"""Official FineWeb JAX/Pallas + Optax Scaling Runner (`Wave 102` / `P10`).

When to Use This Script:
- Run progressive-context (`(8, 512) -> (4, 1024) -> (2, 2048)`, `<= 3` static XLA buckets) or
  fixed-context Wave 102 scaling experiments on Cloud TPU (`v5e-1`) using Official `FineWeb`
  (`BOSAlignedMultiShardStreamer(packing_mode="bos_aligned_100pct")`), strict zero-data-peek
  Step-0 `Rep64K` screening (`_TrainingShardReadSpy`), `StandardizedExperimentLogger` + stdout
  streaming, WSD LR schedule + `P8` INT8 STE, periodic/pre-cooldown checkpoints, host CPU
  `bfloat16` Fast/Slow $S^1$ EMA (`_ema_final.pt`), and `pos>=1024` long-range NLL logging.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import shutil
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
    Wave102JaxCPUEmaOffloader,
    Wave102JaxOptimConfig,
    build_wave102_jax_train_state,
    compute_beta_lr_multiplier,
    make_wave102_jax_train_step,
)
from qdlblocks_jax.wave102_pallas_kernels import HAS_JAX  # noqa: E402
from qdlblocks_jax.wave102_pallas_quantum_gpt import (  # noqa: E402
    WAVE102_HOMODYNE_FLOOR,
    WAVE102_INT8_QMAX,
    WAVE102_INT8_SCALE_FLOOR,
    WAVE102_LO_DETUNE_MAX,
    WAVE102_NORM_EPS,
    WAVE102_PARSEVAL_C_STAR,
    WAVE102_POVM_WEIGHT_FLOOR,
    WAVE102_POW2_VOCAB_PAD,
    WAVE102_SAFE_DIV_FLOOR,
    WAVE102_HOMODYNE_UP_SWITCH,
    WAVE102_VALID_VOCAB_SIZE,
    Wave102JaxModelConfig,
    Wave102JaxReadoutConfig,
    _jmm,
    _ro_chunk_prep,
    _rsqrt_acc,
    count_jax_parameter_breakdown,
    init_wave102_jax_params,
    save_jax_checkpoint_as_torch_pt,
    wave102_jax_forward_features,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

import torch  # noqa: E402

from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
    format_intent_header_block,
)
from qdlblocks.benchmarks.speedrun_adapters import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    load_rep64k_or_synthetic_pack,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import (  # noqa: E402
    BOSAlignedMultiShardStreamer,
)
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import (  # noqa: E402
    W83C_MIN_VAL_SHARD_BYTES,
    _download_single_fineweb_shard,
    ensure_official_fineweb_shards_cached,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
STATIC_PROGRESSIVE_BUCKETS: tuple[tuple[int, int], ...] = ((8, 512), (4, 1024), (2, 2048))
BUCKET_FRAC_T1024: float = 0.25
BUCKET_FRAC_T2048: float = 0.75
REP64K_CANONICAL_SEQ_LEN: int = 2048
REP64K_EVAL_MAX_BATCH_TOKENS: int = 4096
REP64K_EVAL_CHUNK_TOKENS: int = 512
LONG_POS_SPLIT_INDEX: int = 1024
DEFAULT_TARGET_TOKENS: int = 200_000_000
DEFAULT_GRAD_ACCUM: int = 8
DEFAULT_EVAL_INTERVAL: int = 100
DEFAULT_LOG_INTERVAL: int = 10
DEFAULT_WARMUP_STEPS: int = 100
DEFAULT_WSD_COOLDOWN_FRAC: float = 0.0
DEFAULT_MIN_LR_MULT: float = 0.02
DEFAULT_INT8_STE_START_FRAC: float = 0.80
DEFAULT_SEED: int = 1337


@dataclass(frozen=True)
class ScalingRunConfig:
    """Bundled configuration for `run_wave102_jax_pallas_scaling` (`<= 14` fields, Rule 2)."""

    run_key: str
    target_tokens: int
    grad_accum: int
    progressive_ctx: bool
    eval_every: int
    log_every: int
    ckpt_dir: Path
    seed: int = DEFAULT_SEED
    warmup_steps: int = DEFAULT_WARMUP_STEPS
    wsd_cooldown_frac: float = DEFAULT_WSD_COOLDOWN_FRAC
    wsd_decay_style: str = "linear"
    min_lr_mult: float = DEFAULT_MIN_LR_MULT
    enable_int8_ste: bool = False
    int8_ste_start_frac: float = DEFAULT_INT8_STE_START_FRAC
    save_every: int = 0
    json_out: str = ""


def resolve_static_context_bucket(
    progress_frac: float,
    progressive_ctx: bool,
    base_mb: int = 4,
    base_seq: int = 1024,
) -> tuple[int, int]:
    """Select one of at most 3 static `(micro_batch, seq_len)` XLA buckets."""
    if not progressive_ctx:
        return int(base_mb), int(base_seq)
    if progress_frac < BUCKET_FRAC_T1024:
        return STATIC_PROGRESSIVE_BUCKETS[0]
    if progress_frac < BUCKET_FRAC_T2048:
        return STATIC_PROGRESSIVE_BUCKETS[1]
    return STATIC_PROGRESSIVE_BUCKETS[2]


def compute_jax_wsd_lr_mult(
    step: int,
    total_steps: int,
    warmup_steps: int = DEFAULT_WARMUP_STEPS,
    cooldown_frac: float = DEFAULT_WSD_COOLDOWN_FRAC,
    min_lr_mult: float = DEFAULT_MIN_LR_MULT,
    decay_style: str = "linear",
) -> float:
    """Compute Warmup-Stable-Decay scalar `lr_mult` in `[min_lr_mult, 1.0]` (`<= 8` args)."""
    tot = max(1, int(total_steps))
    s = max(1, min(tot, int(step)))
    warm = min(max(0, int(warmup_steps)), max(0, tot // 4))
    if warm > 0 and s <= warm:
        return float(s) / float(warm)
    cd = max(0.0, min(0.5, float(cooldown_frac)))
    cd_steps = int(round(cd * float(tot)))
    if cd_steps <= 0 or s <= (tot - cd_steps):
        return 1.0
    prog = float(s - (tot - cd_steps)) / float(max(1, cd_steps))
    flr = max(0.0, min(1.0, float(min_lr_mult)))
    if str(decay_style).strip().lower() == "cosine":
        decayed = flr + 0.5 * (1.0 - flr) * (1.0 + math.cos(math.pi * prog))
    else:
        decayed = 1.0 - (1.0 - flr) * prog
    return max(flr, min(1.0, decayed))


def compute_jax_beta_eff(b_raw: Any, rcfg: Wave102JaxReadoutConfig) -> Any:
    """Compute algebraic sharpness `A_+(b_raw)` matching `wave102_jax_readout_loss`."""
    beta_0 = WAVE102_PARSEVAL_C_STAR * math.sqrt(float(rcfg.d_model_ri))
    beta_floor = float(rcfg.beta_floor_ratio) * beta_0
    if HAS_JAX and hasattr(b_raw, "dtype"):
        z_b = float(rcfg.beta_slope) * b_raw.astype(jnp.float32)
        rad_b = jnp.sqrt(z_b * z_b + 1.0)
        pos_b = jnp.where(z_b >= 0.0, rad_b + z_b, 1.0 / (rad_b + jnp.abs(z_b)))
        return beta_floor + (beta_0 - beta_floor) * pos_b
    z_f = float(rcfg.beta_slope) * float(b_raw)
    rad_f = math.sqrt(z_f * z_f + 1.0)
    pos_f = (rad_f + z_f) if z_f >= 0.0 else (1.0 / (rad_f + abs(z_f)))
    return beta_floor + (beta_0 - beta_floor) * pos_f


def summarize_rep64k_metrics(
    nll_arr: np.ndarray,
    hit_arr: np.ndarray,
    y_arr: np.ndarray,
    valid_vocab: int,
    meta: tuple[float, float],
) -> dict[str, float]:
    """Summarize `Rep64K` NLL, Top-1 accuracy, and optional `pos < 1024` vs `pos >= 1024` CE (`<= 8` args)."""
    beta_eff, eval_wall_s = float(meta[0]), float(meta[1])
    valid_mask = (y_arr >= 0) & (y_arr < int(valid_vocab))
    n_valid = int(np.sum(valid_mask))
    val_ce = float(np.sum(nll_arr * valid_mask) / max(1, n_valid))
    top1_acc = 100.0 * float(np.sum(hit_arr * valid_mask)) / float(max(1, n_valid))
    out: dict[str, float] = {
        "val_ce": round(val_ce, 6),
        "val_ppl": round(math.exp(min(20.0, val_ce)), 4),
        "top1_acc": round(top1_acc, 4),
        "current_beta": round(beta_eff, 4),
        "eval_wall_s": round(eval_wall_s, 3),
    }
    if nll_arr.shape[1] >= REP64K_CANONICAL_SEQ_LEN:
        s_m = valid_mask[:, :LONG_POS_SPLIT_INDEX]
        l_m = valid_mask[:, LONG_POS_SPLIT_INDEX:]
        s_ce = float(np.sum(nll_arr[:, :LONG_POS_SPLIT_INDEX] * s_m) / max(1, int(np.sum(s_m))))
        l_ce = float(np.sum(nll_arr[:, LONG_POS_SPLIT_INDEX:] * l_m) / max(1, int(np.sum(l_m))))
        out["short_pos_ce"] = round(s_ce, 6)
        out["long_pos_ce"] = round(l_ce, 6)
    return out


def _eval_batch_nll_top1_jax(params: dict[str, Any], xb: Any, yb: Any, cfg: Wave102JaxModelConfig) -> tuple[Any, Any, Any]:
    """Compute per-position `(nll, top1_hit, beta_eff)` via chunked `lax.scan` (`0` full-vocab logits)."""
    rcfg = cfg.readout_cfg
    ro_p = params["readout"]
    h_ri = wave102_jax_forward_features(params, xb, cfg)
    bsz, seq_t, _ = h_ri.shape
    v_valid, v_pad = int(rcfg.vocab_size), int(rcfg.vocab_pad)
    work_dt = h_ri.dtype
    exact_r = work_dt == jnp.float32

    h_f = h_ri.astype(jnp.float32)
    xc_norm = (h_f * _rsqrt_acc(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE102_NORM_EPS, exact_r)).astype(work_dt)
    z_sub = _jmm(xc_norm, ro_p["u_out"].astype(work_dt)).astype(work_dt) if "u_out" in ro_p else xc_norm
    d_eff = z_sub.shape[-1]

    v_mask = (jnp.arange(v_pad, dtype=jnp.int32) < v_valid).astype(jnp.float32)
    w_f = ro_p["w_sub"].astype(jnp.float32)
    if bool(rcfg.enable_int8_ste):
        s_row = jnp.maximum(jnp.max(jnp.abs(w_f), axis=-1, keepdims=True) / WAVE102_INT8_QMAX, WAVE102_INT8_SCALE_FLOOR)
        w_f = jax.lax.stop_gradient(jnp.round(w_f / s_row) * s_row) + (w_f - jax.lax.stop_gradient(w_f))
    w_eff = (w_f * _rsqrt_acc(jnp.sum(w_f * w_f, axis=-1, keepdims=True) + WAVE102_NORM_EPS, exact_r) * v_mask[:, None]).astype(work_dt)

    th = ro_p["povm_theta"].astype(jnp.float32)
    hp = 0.5 * (th + jnp.sqrt(th * th + 1.0))
    w_pos = (hp * hp + WAVE102_POVM_WEIGHT_FLOOR) * v_mask
    beta_eff = compute_jax_beta_eff(ro_p["b_raw"], rcfg)

    xc_proj = xc_norm.astype(ro_p["vac_proj"]["weight"].dtype)
    vac_amp = _jmm(xc_proj, ro_p["vac_proj"]["weight"].T)
    row_scale = (beta_eff * _rsqrt_acc(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), exact_r)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_p["lo_proj"]["weight"].T), -1) + ro_p["lo_bias"].astype(jnp.float32)
    row_detune = (WAVE102_LO_DETUNE_MAX * (lo_raw * _rsqrt_acc(1.0 + lo_raw * lo_raw, exact_r))).reshape(-1)

    z_flat = z_sub.reshape(-1, d_eff)
    y_flat = yb.reshape(-1).astype(jnp.int32)
    n_tok = z_flat.shape[0]
    c_sz = max(1, min(REP64K_EVAL_CHUNK_TOKENS, n_tok))
    pad_tok = (c_sz - (n_tok % c_sz)) % c_sz
    if pad_tok > 0:
        z_flat = jnp.pad(z_flat, ((0, pad_tok), (0, 0)))
        row_scale = jnp.pad(row_scale, (0, pad_tok))
        row_detune = jnp.pad(row_detune, (0, pad_tok))
        y_flat = jnp.pad(y_flat, (0, pad_tok), constant_values=-1)
    n_chunks = z_flat.shape[0] // c_sz
    c_mask = jnp.arange(v_pad, dtype=jnp.int32) < v_valid

    def _chunk_eval(_carry: None, xs: tuple[Any, Any, Any, Any]) -> tuple[None, tuple[Any, Any]]:
        zc, sc, dc, yc = xs
        _, _, inv_u_max_1d, phi_s, z_t_s, v_row, yc_safe, up_y, w_pos_y, phi_y = _ro_chunk_prep(
            zc, w_eff, w_pos, (sc, dc), yc, c_mask, v_valid
        )
        log_i_y_lo = jnp.log(w_pos_y * phi_y + WAVE102_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u_max_1d)
        log_i_y_hi = jnp.log(jnp.maximum(w_pos_y, WAVE102_SAFE_DIV_FLOOR)) + 8.0 * jnp.log(
            jnp.maximum(up_y * inv_u_max_1d, WAVE102_SAFE_DIV_FLOOR)
        )
        log_i_y_s = jnp.where(up_y <= WAVE102_HOMODYNE_UP_SWITCH, log_i_y_lo, log_i_y_hi)
        log_z_floor = math.log(float(max(1, v_valid)) * WAVE102_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u_max_1d)
        log_z_s = jnp.where(z_t_s > 0.0, jnp.maximum(jnp.log(jnp.maximum(z_t_s, WAVE102_SAFE_DIV_FLOOR)), log_z_floor), log_z_floor)
        nll_c = (log_z_s - log_i_y_s) * v_row.astype(jnp.float32)
        scores = jnp.where(c_mask[None, :], w_pos[None, :] * phi_s, -1.0)
        hit_c = (jnp.argmax(scores, axis=-1) == yc_safe) & v_row
        return None, (nll_c, hit_c.astype(jnp.float32))

    _, (nll_ch, hit_ch) = jax.lax.scan(
        _chunk_eval,
        None,
        (z_flat.reshape(n_chunks, c_sz, d_eff), row_scale.reshape(n_chunks, c_sz), row_detune.reshape(n_chunks, c_sz), y_flat.reshape(n_chunks, c_sz)),
    )
    return nll_ch.reshape(-1)[:n_tok].reshape(bsz, seq_t), hit_ch.reshape(-1)[:n_tok].reshape(bsz, seq_t), beta_eff


def _eval_rep64k_jax(
    eval_fn_cache: dict[tuple[int, bool], Any],
    params: dict[str, Any],
    rep_pack: tuple[torch.Tensor, torch.Tensor],
    seq_len: int,
    cfg: Wave102JaxModelConfig,
) -> dict[str, float]:
    """Evaluate `Rep64K` (`65,536` tokens) from contiguous `2048`-blocks (`<= 8` args)."""
    x_t, y_t = rep_pack
    x_np = x_t.numpy().astype(np.int32)
    y_np = y_t.numpy().astype(np.int32)
    if x_np.shape[1] != seq_len:
        x_np = x_np.reshape(-1, seq_len)
        y_np = y_np.reshape(-1, seq_len)
    cache_key = (int(seq_len), bool(cfg.readout_cfg.enable_int8_ste))
    if cache_key not in eval_fn_cache:
        eval_fn_cache[cache_key] = jax.jit(lambda p, xb, yb: _eval_batch_nll_top1_jax(p, xb, yb, cfg))
    eval_fn = eval_fn_cache[cache_key]

    b_sz = max(1, min(4, REP64K_EVAL_MAX_BATCH_TOKENS // max(1, int(seq_len))))
    nll_parts: list[np.ndarray] = []
    hit_parts: list[np.ndarray] = []
    beta_val = float(compute_jax_beta_eff(0.0, cfg.readout_cfg))
    t0 = time.perf_counter()
    for i in range(0, x_np.shape[0], b_sz):
        xb = jax.device_put(x_np[i : i + b_sz])
        yb = jax.device_put(y_np[i : i + b_sz])
        nll_b, hit_b, beta_arr = eval_fn(params, xb, yb)
        nll_d, hit_d, beta_d = jax.device_get((nll_b, hit_b, beta_arr))
        nll_parts.append(np.asarray(nll_d, dtype=np.float32))
        hit_parts.append(np.asarray(hit_d, dtype=np.float32))
        beta_val = float(beta_d)

    return summarize_rep64k_metrics(
        np.concatenate(nll_parts, axis=0),
        np.concatenate(hit_parts, axis=0),
        y_np,
        int(cfg.readout_cfg.vocab_size),
        (beta_val, time.perf_counter() - t0),
    )


def _sample_accum_batch(
    streamer: BOSAlignedMultiShardStreamer | None,
    step_idx: int,
    grad_accum: int,
    mb_seq: tuple[int, int],
    valid_vocab: int,
) -> tuple[Any, Any]:
    """Fetch `(grad_accum, mb, T)` batch from `BOSAlignedMultiShardStreamer` or synthetic fallback."""
    mb, seq_t = mb_seq
    if streamer is None:
        rng = np.random.default_rng(DEFAULT_SEED + step_idx)
        x = rng.integers(0, max(2, valid_vocab - 1), (grad_accum, mb, seq_t), dtype=np.int32)
        y = rng.integers(0, max(2, valid_vocab - 1), (grad_accum, mb, seq_t), dtype=np.int32)
        x[:, :, 0] = valid_vocab - 1
        return jax.device_put(x), jax.device_put(y)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for k_i in range(grad_accum):
        xb, yb, _ = streamer.sample_sequential_batch(step_idx * grad_accum + k_i, mb, seq_t, torch.device("cpu"))
        xs.append(xb.numpy().astype(np.int32))
        ys.append(yb.numpy().astype(np.int32))
    return jax.device_put(np.stack(xs, axis=0)), jax.device_put(np.stack(ys, axis=0))


def _mirror_json_file(src_path: Path, out_json: str) -> None:
    if not out_json.strip() or not src_path.is_file():
        return
    dst = Path(out_json)
    if dst.resolve() == src_path.resolve():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp"
    shutil.copyfile(src_path, tmp)
    tmp.replace(dst)


def run_scaling(
    model_cfg: Wave102JaxModelConfig,
    opt_cfg: Wave102JaxOptimConfig,
    run_cfg: ScalingRunConfig,
    max_steps: int = 0,
    synthetic_smoke: bool = False,
) -> dict[str, Any]:
    """Execute Official FineWeb JAX/Pallas scaling run with zero-data-peek Step-0 legality."""
    if not HAS_JAX:
        raise RuntimeError("JAX is required to execute run_wave102_jax_pallas_scaling.")

    if not synthetic_smoke:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))

    tok_per_mb = STATIC_PROGRESSIVE_BUCKETS[1][0] * STATIC_PROGRESSIVE_BUCKETS[1][1]
    tok_per_step = tok_per_mb * int(opt_cfg.grad_accum_steps)
    est_steps = max(1, int(math.ceil(float(run_cfg.target_tokens) / float(tok_per_step))))
    total_steps = min(est_steps, int(max_steps)) if int(max_steps) > 0 else est_steps

    eval_cache: dict[tuple[int, bool], Any] = {}
    with _TrainingShardReadSpy() as spy:
        params = init_wave102_jax_params(model_cfg, seed=run_cfg.seed)
        p_stats = count_jax_parameter_breakdown(params)
        opt_state, opt_meta = build_wave102_jax_train_state(params, model_cfg, opt_cfg)
        buckets_map = opt_meta["buckets"]

        intent = ExperimentIntentSpec(
            run_key=run_cfg.run_key,
            wave_id="W102",
            plan_id="EXPERIMENT_PLAN_122",
            task_domain="micro_verification" if synthetic_smoke else "fineweb_speedrun",
            hypothesis_intent=f"JAX/Pallas+Optax Wave102 ({model_cfg.topology_mode}, {model_cfg.mlp_mode}) MFU & FineWeb scaling.",
            architecture_summary=f"Wave102Jax {model_cfg.topology_mode} d_c={model_cfg.d_c} {model_cfg.mlp_mode}",
            hardware_budget="TPU v5e-1 (197 TF, 16.91GB)",
            batch_size=tok_per_step // 1024,
            seq_len=1024,
            total_steps=total_steps,
            target_tokens_M=round((total_steps * tok_per_step) / 1.0e6, 3),
            params_M=round(p_stats["total_params"] / 1.0e6, 2),
            active_dense_params_M=round((p_stats["trunk_params"] + p_stats["readout_params"]) / 1.0e6, 2),
            embed_dim=model_cfg.d_c,
            num_layers=8 if "8l" in model_cfg.topology_mode or "k3" in model_cfg.topology_mode else 12,
            schedule="wave102_jax_pallas_wsd",
        )
        print(format_intent_header_block(intent), end="", flush=True)
        logger = StandardizedExperimentLogger(intent)

        # Zero-data-peek Step-0 screening on contiguous 2048-token Rep64K blocks BEFORE training shards!
        rep_pack = load_rep64k_or_synthetic_pack(
            REP64K_CANONICAL_SEQ_LEN,
            131_074 if synthetic_smoke else 0,
            valid_vocab_size=model_cfg.readout_cfg.vocab_size,
            val_shard_path=DEFAULT_FINEWEB_VAL_PATH,
        )
        s0 = _eval_rep64k_jax(eval_cache, params, rep_pack, 1024, model_cfg)
        s0_rec = logger.log_eval(
            0, {**s0, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek": True, "zero_data_peek_verified": True}
        )
        print(
            f"[Epoch {s0_rec['epoch']:.2f} | Step 0 | 0.00M tok | T=1024] "
            f"Val CE: {s0_rec['val_ce']:.4f} | Val PPL: {s0_rec['val_ppl']:.2f} | "
            f"Top-1: {s0_rec['top1_acc']:.2f}% | beta: {s0_rec['povm_beta']:.2f}",
            flush=True,
        )
        _mirror_json_file(logger.results_path, run_cfg.json_out)

    if spy.violations:
        raise RuntimeError(f"Zero-data-peek Step-0 violation detected: {spy.violations}")
    zero_data_peek_verified = True

    streamer: BOSAlignedMultiShardStreamer | None = None
    if not synthetic_smoke:
        n_shards = max(1, min(9, int(math.ceil(float(run_cfg.target_tokens) / 90_000_000.0))))
        shard_paths = ensure_official_fineweb_shards_cached(max_shards=n_shards)
        streamer = BOSAlignedMultiShardStreamer(shard_paths=shard_paths, packing_mode="bos_aligned_100pct", max_streams=16)

    ema = Wave102JaxCPUEmaOffloader(opt_cfg, tokens_per_step=float(tok_per_step))
    compiled_steps: dict[tuple[int, int, bool], Any] = {}
    cd_steps = int(round(max(0.0, min(0.5, float(run_cfg.wsd_cooldown_frac))) * float(total_steps)))
    cooldown_start_step = (total_steps - cd_steps) if cd_steps > 0 else 0
    pre_cooldown_saved = False
    tokens_seen = 0
    t_train0 = time.perf_counter()
    cur_mb_seq = (4, 1024)
    cur_eval_cfg = model_cfg

    for step in range(1, total_steps + 1):
        frac = float(step - 1) / float(max(1, total_steps))
        cur_mb_seq = resolve_static_context_bucket(frac, run_cfg.progressive_ctx)
        int8_ste_active = bool(run_cfg.enable_int8_ste and (frac >= float(run_cfg.int8_ste_start_frac)))
        cur_eval_cfg = (
            replace(model_cfg, readout_cfg=replace(model_cfg.readout_cfg, enable_int8_ste=int8_ste_active))
            if int8_ste_active != model_cfg.readout_cfg.enable_int8_ste
            else model_cfg
        )
        step_key = (cur_mb_seq[0], cur_mb_seq[1], int8_ste_active)
        if step_key not in compiled_steps:
            compiled_steps[step_key] = make_wave102_jax_train_step(
                model_cfg, opt_cfg, buckets_map, include_opt=True, int8_ste_active=int8_ste_active
            )
        step_fn = compiled_steps[step_key]

        xb, yb = _sample_accum_batch(streamer, step, int(opt_cfg.grad_accum_steps), cur_mb_seq, model_cfg.readout_cfg.vocab_size)
        beta_mult = compute_beta_lr_multiplier(step, opt_cfg)
        lr_mult = compute_jax_wsd_lr_mult(
            step, total_steps, run_cfg.warmup_steps, run_cfg.wsd_cooldown_frac, run_cfg.min_lr_mult, run_cfg.wsd_decay_style
        )
        t0 = time.perf_counter()
        params, opt_state, loss_arr = step_fn(
            params,
            opt_state,
            xb,
            yb,
            jnp.array(float(step), dtype=jnp.float32),
            jnp.array(beta_mult, dtype=jnp.float32),
            jnp.array(lr_mult, dtype=jnp.float32),
        )
        loss_val = float(jax.device_get(loss_arr))
        dt_s = max(1.0e-6, time.perf_counter() - t0)
        tokens_seen += int(opt_cfg.grad_accum_steps) * cur_mb_seq[0] * cur_mb_seq[1]
        tok_s = float(int(opt_cfg.grad_accum_steps) * cur_mb_seq[0] * cur_mb_seq[1]) / dt_s
        ema.update(params, step, total_steps=total_steps)

        if step == 1 or (step % run_cfg.log_every == 0) or step == total_steps:
            cur_beta = float(compute_jax_beta_eff(jax.device_get(params["readout"]["b_raw"]), cur_eval_cfg.readout_cfg))
            s_rec = logger.log_step(step, loss_val, tok_s, lr_mult=lr_mult, tokens_M=tokens_seen / 1.0e6)
            print(
                f"Step {step}/{total_steps} (Epoch {s_rec['epoch']:.2f} | {s_rec['tokens_M']:.2f}M tok | T={cur_mb_seq[1]}) | "
                f"Train CE: {loss_val:.4f} | Speed: {int(round(tok_s)):,} tok/s | "
                f"lr_mult={lr_mult:.4f} | beta_eff={cur_beta:.2f}",
                flush=True,
            )

        if (step % run_cfg.eval_every == 0) or step == total_steps:
            ev = _eval_rep64k_jax(eval_cache, params, rep_pack, cur_mb_seq[1], cur_eval_cfg)
            ev_rec = logger.log_eval(
                step,
                {**ev, "tokens_M": tokens_seen / 1.0e6, "tok_per_s": tok_s, "eval_scope": "rep64k", "eval_seq_len": cur_mb_seq[1]},
            )
            pos_sfx = (
                f" | short_pos_ce: {ev['short_pos_ce']:.4f} | long_pos_ce: {ev['long_pos_ce']:.4f}"
                if "short_pos_ce" in ev
                else ""
            )
            print(
                f"[Epoch {ev_rec['epoch']:.2f} | Step {step} | {ev_rec['tokens_M']:.2f}M tok | T={cur_mb_seq[1]}] "
                f"Val CE: {ev_rec['val_ce']:.4f} | Val PPL: {ev_rec['val_ppl']:.2f} | "
                f"Top-1: {ev_rec['top1_acc']:.2f}% | beta: {ev_rec['povm_beta']:.2f}{pos_sfx}",
                flush=True,
            )
            _mirror_json_file(logger.results_path, run_cfg.json_out)

        if (not pre_cooldown_saved) and cooldown_start_step > 0 and step == cooldown_start_step:
            pre_cooldown_saved = True
            save_jax_checkpoint_as_torch_pt(
                run_cfg.ckpt_dir / f"{run_cfg.run_key}_pre_cooldown.pt",
                params,
                cur_eval_cfg,
                meta={"step": step, "tokens_seen": tokens_seen, "zero_data_peek_verified": zero_data_peek_verified},
            )

        if run_cfg.save_every > 0 and (step % int(run_cfg.save_every) == 0) and step < total_steps:
            save_jax_checkpoint_as_torch_pt(
                run_cfg.ckpt_dir / f"{run_cfg.run_key}_step{step}.pt",
                params,
                cur_eval_cfg,
                meta={"step": step, "tokens_seen": tokens_seen, "zero_data_peek_verified": zero_data_peek_verified},
            )

    ckpt_path = run_cfg.ckpt_dir / f"{run_cfg.run_key}_final.pt"
    meta_out = {
        "step": total_steps,
        "tokens_seen": tokens_seen,
        "train_wall_s": round(time.perf_counter() - t_train0, 2),
        "zero_data_peek_verified": zero_data_peek_verified,
    }
    save_jax_checkpoint_as_torch_pt(ckpt_path, params, cur_eval_cfg, meta=meta_out)

    ema_ckpt_path = run_cfg.ckpt_dir / f"{run_cfg.run_key}_ema_final.pt"
    ema_params = ema.resolve_ema_params(params, slot="blend") if ema._initialized else params
    save_jax_checkpoint_as_torch_pt(ema_ckpt_path, ema_params, cur_eval_cfg, meta={**meta_out, "ema_slot": "blend"})
    ema_ev = _eval_rep64k_jax(eval_cache, ema_params, rep_pack, cur_mb_seq[1], cur_eval_cfg) if ema._initialized else {}
    if ema_ev:
        print(
            f"[EMA Blend | Step {total_steps} | T={cur_mb_seq[1]}] "
            f"EMA Val CE: {ema_ev['val_ce']:.4f} | Top-1: {ema_ev['top1_acc']:.2f}%",
            flush=True,
        )

    summary = logger.finalize(
        {
            "ckpt_path": str(ckpt_path),
            "ema_ckpt_path": str(ema_ckpt_path),
            "ema_val_ce": ema_ev.get("val_ce"),
            "static_buckets_compiled": len(compiled_steps),
            "zero_data_peek_verified": zero_data_peek_verified,
        }
    )
    _mirror_json_file(logger.results_path, run_cfg.json_out)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 102 JAX/Pallas + Optax Official FineWeb Scaling Runner (P10)")
    p.add_argument("--run-key", type=str, default="w102_jax_pallas_run")
    p.add_argument("--topology", type=str, default="unlooped_8l", choices=("unlooped_8l", "looped_k3", "looped_k5", "unlooped_12l"))
    p.add_argument("--mlp-mode", type=str, default="dense_4x", choices=("dense_4x", "tebd_8x"))
    p.add_argument("--d-c", type=int, default=1024)
    p.add_argument("--n-heads", type=int, default=16)
    p.add_argument("--vocab-pad", type=int, default=WAVE102_POW2_VOCAB_PAD)
    p.add_argument("--readout-chunk-tokens", type=int, default=2048)
    p.add_argument("--remat-policy", type=str, default="none", choices=("none", "half_2", "half_4", "dots_with_no_batch_dims_saveable", "nothing_saveable"))
    p.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    p.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    p.add_argument("--progressive-ctx", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval-every", type=int, default=DEFAULT_EVAL_INTERVAL)
    p.add_argument("--log-every", type=int, default=DEFAULT_LOG_INTERVAL)
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--wsd-cooldown-frac", type=float, default=DEFAULT_WSD_COOLDOWN_FRAC)
    p.add_argument("--wsd-decay-style", type=str, default="linear", choices=("linear", "cosine"))
    p.add_argument("--min-lr-mult", type=float, default=DEFAULT_MIN_LR_MULT)
    p.add_argument("--enable-int8-ste", action="store_true")
    p.add_argument("--int8-ste-start-frac", type=float, default=DEFAULT_INT8_STE_START_FRAC)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--ckpt-dir", type=str, default=".cache/checkpoints/wave102_jax")
    p.add_argument("--json-out", "--out-json", dest="json_out", type=str, default="")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    d_c = int(args.d_c)
    model_cfg = Wave102JaxModelConfig(
        d_c=d_c,
        n_heads=int(args.n_heads),
        topology_mode=str(args.topology),
        mlp_mode=str(args.mlp_mode),
        remat_policy=str(args.remat_policy),
        readout_cfg=Wave102JaxReadoutConfig(
            d_model_ri=2 * d_c,
            proj_dim=min(512, 2 * d_c),
            vocab_size=min(WAVE102_VALID_VOCAB_SIZE, int(args.vocab_pad)),
            vocab_pad=int(args.vocab_pad),
            chunk_tokens=int(args.readout_chunk_tokens),
        ),
    )
    opt_cfg = Wave102JaxOptimConfig(grad_accum_steps=int(args.grad_accum))
    run_cfg = ScalingRunConfig(
        run_key=str(args.run_key),
        target_tokens=int(args.target_tokens),
        grad_accum=int(args.grad_accum),
        progressive_ctx=bool(args.progressive_ctx),
        eval_every=int(args.eval_every),
        log_every=int(args.log_every),
        ckpt_dir=Path(args.ckpt_dir),
        warmup_steps=int(args.warmup_steps),
        wsd_cooldown_frac=float(args.wsd_cooldown_frac),
        wsd_decay_style=str(args.wsd_decay_style),
        min_lr_mult=float(args.min_lr_mult),
        enable_int8_ste=bool(args.enable_int8_ste),
        int8_ste_start_frac=float(args.int8_ste_start_frac),
        save_every=int(args.save_every),
        json_out=str(args.json_out),
    )
    res = run_scaling(model_cfg, opt_cfg, run_cfg, max_steps=int(args.max_steps), synthetic_smoke=bool(args.synthetic_smoke))
    payload = json.dumps(
        {
            **res,
            "completed": res.get("completed"),
            "best_val_ce": res.get("best_val_ce"),
            "zero_data_peek_verified": res.get("zero_data_peek_verified"),
            "summary": res,
        },
        indent=2,
        default=str,
    )
    print(json.dumps({"completed": res.get("completed"), "best_val_ce": res.get("best_val_ce")}, indent=2), flush=True)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
