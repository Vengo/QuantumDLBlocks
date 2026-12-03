#!/usr/bin/env python3
"""Official FineWeb JAX/Pallas + Optax Scaling Runner for Wave 103 (`Track B` & `Track A`).

When to Use This Script:
- Execute Wave 103 `8L x d_c=1024` Full-Rank `2048` (`b0`), Online Quantum CBOW Rare-Token
  Bootstrap (`b1`), and CBOW-Grouped `M=4 x 512, C=256 + St(2048, 128)` (`b2`) runs on
  Cloud TPU `v5e-1` using Official `FineWeb` (`kjj0/fineweb10B-gpt2`):
  - Track B (`65.54M` tokens, fixed `T=1024`): `--arm {b0,b1,b2} --no-progressive-ctx`
  - Track A (`250M / 500M / 900M` WSD, `P6` `<= 3` static XLA buckets): `--progressive-ctx`
  - Enforces strict zero-data-peek Step-0 `Rep64K` screening (`_TrainingShardReadSpy`) BEFORE
    instantiating `BOSAlignedMultiShardStreamer`, `P1` `100/400`, `P3` CPU $S^1$ EMA (`step % 16 == 0`
    after `B1` anchor), `P8` `INT8` STE, `B2` `10M/30M` Spherical K-Means + `AdamW m/v` reset +
    EMA snapshot, full resumable checkpointing (`streamer_state` + `cbow_buffer_state`), and
    `StandardizedExperimentLogger` + `.pt` export (`_final.pt` & `_ema_final.pt`).

Why It Was Built & Provenance (`Wave 103` / `EXPERIMENT_PLAN_123.md` / Milestone `M2` / Rule 6):
- First-class `Build-Before-Launch` Wave 103 training CLI keeping all Wave 95-102 and `33/33`
  frozen legacy files untouched.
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
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_SRC_DIR: Path = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_optax_muon import (  # noqa: E402
    WAVE103_ADAM_DEFAULT_LR,
    WAVE103_BETA_DEFAULT_LR,
    WAVE103_BETA_FREEZE_STEPS,
    WAVE103_BETA_RAMP_END,
    WAVE103_EMA_UPDATE_EVERY,
    WAVE103_MUON_DEFAULT_LR,
    Wave103JaxCPUEmaOffloader,
    Wave103JaxOptimConfig,
    apply_b1_anchor_and_mask_step,
    build_wave103_jax_train_state,
    make_wave103_jax_train_step,
)
from qdlblocks_jax.wave103_pallas_kernels import (  # noqa: E402
    HAS_JAX,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_HOMODYNE_UP_SWITCH,
    WAVE103_READOUT_CHUNK_TOKENS,
    WAVE103_SAFE_DIV_FLOOR,
    WAVE103_SINGLE_FOCK_SCALE,
    Wave103BornAttnConfig,
)
from qdlblocks_jax.wave103_pallas_quantum_gpt import (  # noqa: E402
    WAVE103_ALT_VOCAB_PAD,
    WAVE103_LO_DETUNE_MAX,
    WAVE103_NORM_EPS,
    WAVE103_PARSEVAL_C_STAR,
    WAVE103_VALID_VOCAB_SIZE,
    Wave103JaxModelConfig,
    Wave103JaxReadoutConfig,
    _flatten_params,
    _jmm,
    _leaf_to_torch_tensor,
    _rsqrt_jax,
    _torch_tensor_to_leaf,
    _unflatten_params,
    compute_wave103_jax_analytical_flops_per_token,
    count_wave103_parameter_breakdown,
    export_wave103_int8_tables,
    init_wave103_aux_state,
    init_wave103_jax_params,
    load_wave103_int8_tables_,
    prepare_wave103_step_weights,
    quantize_w_vocab_int8_,
    save_wave103_checkpoint_as_torch_pt,
    wave103_forward_features_from_hoisted,
)
from qdlblocks_jax.wave103_quantum_cbow import (  # noqa: E402
    WAVE103_B2_KMEANS_TOKENS,
    Wave103CBOWConfig,
    Wave103OnlineCBOWBuffer,
    reset_b2_head_adam_moments,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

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
# Synchronized with EXPERIMENT_PLAN_123.md Section 3
# ==============================================================================
DEFAULT_P6_BUCKETS_SPEC: str = "8x512x16,4x1024x16,2x2048x16"
P6_BUCKET_FRAC_T1024: float = 0.10
P6_BUCKET_FRAC_T2048: float = 0.35
REP64K_CANONICAL_SEQ_LEN: int = 2048
REP64K_EVAL_MAX_BATCH_TOKENS: int = 4096
REP64K_EVAL_CHUNK_TOKENS: int = 512
LONG_POS_SPLIT_INDEX: int = 1024
DEFAULT_TARGET_TOKENS: int = 65_536_000
DEFAULT_MICRO_BATCH: int = 4
DEFAULT_SEQ_LEN: int = 1024
DEFAULT_GRAD_ACCUM: int = 16
DEFAULT_EVAL_INTERVAL: int = 250
DEFAULT_LOG_INTERVAL: int = 20
DEFAULT_WARMUP_STEPS: int = 100
DEFAULT_WSD_COOLDOWN_FRAC: float = 0.0
DEFAULT_MIN_LR_MULT: float = 0.02
WAVE103_INT8_STE_START_FRAC: float = 0.80
WAVE103_INT8_COOLDOWN_FRAC: float = 0.20
DEFAULT_CBOW_CAPTURE_EVERY: int = 1
DEFAULT_CBOW_ANCHOR_EVERY: int = WAVE103_EMA_UPDATE_EVERY
DEFAULT_SEED: int = 1337
WAVE103_TPU_V5E1_BF16_TFLOPS: float = 197.0
WAVE103_TPU_V5E1_HBM_BYTES: int = 16_909_336_064


@dataclass(frozen=True)
class Wave103RunSpec:
    """Bundled configuration for `run_wave103_jax_pallas_scaling` (`<= 18` fields, Rule 2)."""

    run_key: str
    arm: str
    target_tokens: int
    micro_batch: int
    seq_len: int
    grad_accum: int
    progressive_ctx: bool
    p6_buckets: tuple[tuple[int, int, int], ...]
    eval_every: int
    log_every: int
    ckpt_dir: Path
    seed: int = DEFAULT_SEED
    warmup_steps: int = DEFAULT_WARMUP_STEPS
    wsd_cooldown_frac: float = DEFAULT_WSD_COOLDOWN_FRAC
    wsd_cooldown_tokens: int = 0
    wsd_decay_style: str = "linear"
    min_lr_mult: float = DEFAULT_MIN_LR_MULT
    enable_int8_ste: bool = False
    int8_ste_start_frac: float = WAVE103_INT8_STE_START_FRAC
    int8_ste_start_tokens: int = 0
    k_cbow: int | None = None
    cbow_capture_every: int = DEFAULT_CBOW_CAPTURE_EVERY
    cbow_anchor_every: int = DEFAULT_CBOW_ANCHOR_EVERY
    recluster_at_tokens: tuple[int, ...] = WAVE103_B2_KMEANS_TOKENS
    cooldown_ckpt_fracs: tuple[float, ...] = ()
    save_every: int = 0
    plateau_ckpt_tokens: int = 0
    num_shards: int = 0
    resume_from: str = ""
    json_out: str = ""


def should_capture_cbow(step: int, cbow_capture_every: int) -> bool:
    """Return True on steps where CBOW D2H transfer and CPU buffer update run."""
    return (int(step) % max(1, int(cbow_capture_every))) == 0


def parse_cooldown_ckpt_fracs(spec: str) -> tuple[float, ...]:
    """Parse comma-separated late-cooldown checkpoint fractions in `(0.0, 1.0)`."""
    fracs: list[float] = []
    for part in str(spec).split(","):
        tok = part.strip()
        if not tok:
            continue
        val = float(tok)
        if not (0.0 < val < 1.0):
            raise ValueError(f"Cooldown checkpoint fraction must be in (0.0, 1.0), got {val}.")
        fracs.append(val)
    return tuple(sorted(set(fracs)))


def format_cooldown_ckpt_name(run_key: str, frac: float) -> str:
    """Format deterministic `.pt` filename for a cooldown fraction (e.g., `0.92` -> `_cd92.pt`)."""
    pct = float(frac) * 100.0
    if abs(pct - round(pct)) < 1.0e-6:
        return f"{run_key}_cd{int(round(pct)):02d}.pt"
    return f"{run_key}_cd{int(round(float(frac) * 10000.0)):04d}.pt"


def parse_p6_buckets(spec: str) -> tuple[tuple[int, int, int], ...]:
    """Parse `mbxTxga,...` string into `<= 3` static `(micro_batch, seq_len, grad_accum)` buckets."""
    buckets: list[tuple[int, int, int]] = []
    for part in str(spec).split(","):
        tok = part.strip().lower()
        if not tok:
            continue
        fields = [int(x) for x in tok.split("x")]
        if len(fields) != 3 or any(v <= 0 for v in fields):
            raise ValueError(f"Invalid P6 bucket {part!r}; expected mbxTxga (e.g. 8x512x16).")
        buckets.append((fields[0], fields[1], fields[2]))
    if not (1 <= len(buckets) <= 3):
        raise ValueError(f"P6 requires 1..3 static XLA buckets, got {len(buckets)}.")
    return tuple(buckets)


def resolve_wave103_context_bucket(
    progress_frac: float,
    progressive_ctx: bool,
    p6_buckets: tuple[tuple[int, int, int], ...],
    fixed_bucket: tuple[int, int, int],
) -> tuple[int, int, int]:
    """Select active static `(micro_batch, seq_len, grad_accum)` bucket (`0%–10% -> 10%–35% -> 35%–100%`)."""
    if not progressive_ctx:
        return fixed_bucket
    if progress_frac < P6_BUCKET_FRAC_T1024:
        return p6_buckets[0]
    if progress_frac < P6_BUCKET_FRAC_T2048:
        return p6_buckets[min(1, len(p6_buckets) - 1)]
    return p6_buckets[-1]


def compute_wave103_wsd_lr_mult(
    tokens_seen: int,
    step: int,
    target_tokens: int,
    schedule_meta: tuple[int, float, int, float, str],
) -> float:
    """Compute Warmup-Stable-Decay `lr_mult` supporting token-exact `400M -> 500M` cooldown (`<= 8` args)."""
    warmup_steps, cooldown_frac, cooldown_tokens, min_lr_mult, decay_style = schedule_meta
    tot_tok = max(1, int(target_tokens))
    s = max(1, int(step))
    warm = max(0, int(warmup_steps))
    if warm > 0 and s <= warm:
        return float(s) / float(warm)

    cd_tok = int(cooldown_tokens) if int(cooldown_tokens) > 0 else int(round(max(0.0, min(0.5, float(cooldown_frac))) * float(tot_tok)))
    cd_start = max(0, tot_tok - cd_tok)
    if cd_tok <= 0 or int(tokens_seen) <= cd_start:
        return 1.0
    prog = min(1.0, max(0.0, float(int(tokens_seen) - cd_start) / float(max(1, cd_tok))))
    flr = max(0.0, min(1.0, float(min_lr_mult)))
    if str(decay_style).strip().lower() == "cosine":
        decayed = flr + 0.5 * (1.0 - flr) * (1.0 + math.cos(math.pi * prog))
    else:
        decayed = 1.0 - (1.0 - flr) * prog
    return max(flr, min(1.0, decayed))


def extract_streamer_state(streamer: BOSAlignedMultiShardStreamer | None) -> dict[str, Any] | None:
    """Serialize `BOSAlignedMultiShardStreamer` cursors & shard offsets for deterministic zero-repeat resume."""
    if streamer is None:
        return None
    primary_shard, primary_cursor = streamer._locate_shard_and_pos(streamer.stream_cursors[0]) if streamer.stream_cursors else (0, 0)
    return {
        "stream_cursors": [int(c) for c in streamer.stream_cursors],
        "bos_snapped_rows": int(streamer.bos_snapped_rows),
        "total_sampled_rows": int(streamer.total_sampled_rows),
        "shard_lengths": [int(x) for x in streamer.shard_lengths],
        "shard_offsets": [int(x) for x in streamer.shard_offsets],
        "shard_idx": int(primary_shard),
        "token_cursor": int(primary_cursor),
        "epoch": int(sum(streamer.stream_cursors) // max(1, streamer.total_tokens)) if streamer.stream_cursors else 0,
    }


def restore_streamer_state_(streamer: BOSAlignedMultiShardStreamer | None, state: dict[str, Any] | None) -> None:
    """Restore `BOSAlignedMultiShardStreamer` cursors from saved `streamer_state` with shard-count check."""
    if streamer is None or state is None:
        return
    saved_lens = state.get("shard_lengths")
    if saved_lens:
        cur_lens = [int(x) for x in streamer.shard_lengths]
        if len(saved_lens) != len(cur_lens) or [int(x) for x in saved_lens] != cur_lens:
            raise ValueError(
                f"Streamer shard_lengths mismatch on resume: saved={len(saved_lens)} shards vs current={len(cur_lens)} shards"
            )
    if "stream_cursors" in state and state["stream_cursors"]:
        streamer.stream_cursors = [int(c) % max(1, streamer.total_tokens) for c in state["stream_cursors"]]
    streamer.bos_snapped_rows = int(state.get("bos_snapped_rows", 0))
    streamer.total_sampled_rows = int(state.get("total_sampled_rows", 0))


def resolve_resume_num_shards(target_tokens: int, resume_blob: dict[str, Any] | None, num_shards_override: int = 0) -> int:
    """Preserve `n_shards` from `resume_blob['streamer_state']['shard_lengths']` on branched resumes."""
    if int(num_shards_override) > 0:
        return max(1, min(9, int(num_shards_override)))
    if resume_blob is not None:
        st = resume_blob.get("streamer_state")
        if isinstance(st, dict) and st.get("shard_lengths"):
            return max(1, min(9, len(st["shard_lengths"])))
    return max(1, min(9, int(math.ceil(float(target_tokens) / 90_000_000.0))))


def _eval_batch_nll_top1_jax(
    params: dict[str, Any], aux_state: dict[str, Any] | None, xb: Any, yb: Any, cfg: Wave103JaxModelConfig
) -> tuple[Any, Any, Any]:
    """Compute per-position `(nll, top1_hit, beta_eff)` via hoisted weights (`full_rank` & `B2`)."""
    hoisted_w = prepare_wave103_step_weights(params, aux_state, cfg, eval_mode=True)
    h_ri = wave103_forward_features_from_hoisted(hoisted_w, xb, cfg)
    bsz, seq_t, _ = h_ri.shape
    rc = cfg.readout_cfg
    v_valid, v_pad, d_ri = int(rc.vocab_size), int(rc.vocab_pad), int(rc.d_model_ri)
    work_dt = h_ri.dtype
    exact_r = work_dt == jnp.float32

    h_f = h_ri.astype(jnp.float32)
    xc_norm = (h_f * _rsqrt_jax(jnp.sum(h_f * h_f, axis=-1, keepdims=True) + WAVE103_NORM_EPS, exact_r)).astype(work_dt)
    ro_h = hoisted_w["readout"]
    w_eff_2d = ro_h["w_eff"].T if (bool(rc.w_eff_transposed_layout) and (not bool(rc.use_pallas_readout))) else ro_h["w_eff"]
    w_pos = ro_h["w_pos"]
    beta_eff = ro_h["beta_eff"]

    xc_proj = xc_norm.astype(ro_h["vac_proj_w"].dtype)
    vac_amp = _jmm(xc_proj, ro_h["vac_proj_w"].T)
    row_scale = (beta_eff * _rsqrt_jax(1.0 + jnp.sum(vac_amp * vac_amp, axis=-1), exact_r)).reshape(-1)
    lo_raw = jnp.squeeze(_jmm(xc_proj, ro_h["lo_proj_w"].T), -1) + ro_h["lo_bias"]
    row_detune = (WAVE103_LO_DETUNE_MAX * (lo_raw * _rsqrt_jax(1.0 + lo_raw * lo_raw, exact_r))).reshape(-1)

    z_flat, y_flat = xc_norm.reshape(-1, d_ri), yb.reshape(-1).astype(jnp.int32)
    n_tok = z_flat.shape[0]
    c_sz = max(1, min(REP64K_EVAL_CHUNK_TOKENS, n_tok))
    pad_tok = (c_sz - (n_tok % c_sz)) % c_sz
    if pad_tok > 0:
        z_flat = jnp.pad(z_flat, ((0, pad_tok), (0, 0)))
        row_scale, row_detune = jnp.pad(row_scale, (0, pad_tok)), jnp.pad(row_detune, (0, pad_tok))
        y_flat = jnp.pad(y_flat, (0, pad_tok), constant_values=-1)
    n_chunks = z_flat.shape[0] // c_sz
    c_mask = jnp.arange(v_pad, dtype=jnp.int32) < v_valid

    def _chunk_eval(_carry: None, xs: tuple[Any, Any, Any, Any]) -> tuple[None, tuple[Any, Any]]:
        zc, sc, dc, yc = xs
        r_val = _jmm(zc, w_eff_2d.T)
        u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sc[:, None] * r_val - dc[:, None])
        rad = jnp.sqrt(u * u + WAVE103_HOMODYNE_RAMP_EPS)
        up = jnp.where(u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + rad), 0.0)
        up_max = jnp.max(jnp.where(c_mask[None, :], up, 1.0), axis=-1)
        inv_u = jnp.where(up_max > WAVE103_HOMODYNE_UP_SWITCH, 1.0 / up_max, 1.0)
        u_s = up * inv_u[:, None]
        u2_s = u_s * u_s
        u4_s = u2_s * u2_s
        phi_s = u4_s * u4_s
        z_s = jnp.sum(jnp.where(c_mask[None, :], w_pos[None, :] * phi_s, 0.0), axis=-1) + float(v_valid) * WAVE103_HOMODYNE_FLOOR * (inv_u ** 8)

        v_row = (yc >= 0) & (yc < v_valid)
        yc_safe = jnp.where(v_row, yc, 0)
        r_y = r_val[jnp.arange(r_val.shape[0]), yc_safe]
        u_y = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (sc * r_y - dc)
        rad_y = jnp.sqrt(u_y * u_y + WAVE103_HOMODYNE_RAMP_EPS)
        up_y = jnp.maximum(jnp.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * WAVE103_HOMODYNE_RAMP_EPS / jnp.maximum(rad_y + jnp.abs(u_y), WAVE103_SAFE_DIV_FLOOR)), WAVE103_SAFE_DIV_FLOOR)
        wp_y = w_pos[yc_safe]
        up_sf = jnp.minimum(up_y, WAVE103_HOMODYNE_UP_SWITCH)
        p2_y = up_sf * up_sf
        p4_y = p2_y * p2_y
        log_iy = jnp.where(
            up_y <= WAVE103_HOMODYNE_UP_SWITCH,
            jnp.log(wp_y * (p4_y * p4_y) + WAVE103_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u),
            jnp.log(jnp.maximum(wp_y, WAVE103_SAFE_DIV_FLOOR)) + 8.0 * jnp.log(jnp.maximum(up_y * inv_u, WAVE103_SAFE_DIV_FLOOR)),
        )
        log_z_fl = math.log(float(max(1, v_valid)) * WAVE103_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u)
        log_z = jnp.where(z_s > 0.0, jnp.maximum(jnp.log(jnp.maximum(z_s, WAVE103_SAFE_DIV_FLOOR)), log_z_fl), log_z_fl)
        nll_c = (log_z - log_iy) * v_row.astype(jnp.float32)
        hit_c = (jnp.argmax(jnp.where(c_mask[None, :], w_pos[None, :] * phi_s, -1.0), axis=-1) == yc_safe) & v_row
        return None, (nll_c, hit_c.astype(jnp.float32))

    _, (nll_ch, hit_ch) = jax.lax.scan(
        _chunk_eval,
        None,
        (z_flat.reshape(n_chunks, c_sz, d_ri), row_scale.reshape(n_chunks, c_sz), row_detune.reshape(n_chunks, c_sz), y_flat.reshape(n_chunks, c_sz)),
    )
    return nll_ch.reshape(-1)[:n_tok].reshape(bsz, seq_t), hit_ch.reshape(-1)[:n_tok].reshape(bsz, seq_t), beta_eff


def _eval_rep64k_jax(
    eval_cache: dict[tuple[int, bool, str], Any],
    params: dict[str, Any],
    aux_state: dict[str, Any] | None,
    rep_pack: tuple[torch.Tensor, torch.Tensor],
    seq_len: int,
    cfg: Wave103JaxModelConfig,
) -> dict[str, float]:
    """Evaluate `Rep64K` (`65,536` tokens) from contiguous `2048`-blocks (`<= 8` args)."""
    x_t, y_t = rep_pack
    x_np, y_np = x_t.numpy().astype(np.int32), y_t.numpy().astype(np.int32)
    if x_np.shape[1] != seq_len:
        x_np, y_np = x_np.reshape(-1, seq_len), y_np.reshape(-1, seq_len)

    key = (int(seq_len), bool(cfg.readout_cfg.enable_int8_ste), cfg.readout_cfg.readout_mode)
    if key not in eval_cache:
        eval_cache[key] = jax.jit(lambda p, a, xb, yb: _eval_batch_nll_top1_jax(p, a, xb, yb, cfg))
    eval_fn = eval_cache[key]

    b_sz = max(1, min(4, REP64K_EVAL_MAX_BATCH_TOKENS // max(1, int(seq_len))))
    nll_parts, hit_parts = [], []
    beta_val = 0.0
    t0 = time.perf_counter()
    for i in range(0, x_np.shape[0], b_sz):
        nll_b, hit_b, beta_arr = eval_fn(params, aux_state, jax.device_put(x_np[i : i + b_sz]), jax.device_put(y_np[i : i + b_sz]))
        nll_d, hit_d, beta_d = jax.device_get((nll_b, hit_b, beta_arr))
        nll_parts.append(np.asarray(nll_d, dtype=np.float32))
        hit_parts.append(np.asarray(hit_d, dtype=np.float32))
        beta_val = float(beta_d)

    nll_arr, hit_arr = np.concatenate(nll_parts, axis=0), np.concatenate(hit_parts, axis=0)
    valid_mask = (y_np >= 0) & (y_np < int(cfg.readout_cfg.vocab_size))
    n_valid = max(1, int(np.sum(valid_mask)))
    val_ce = float(np.sum(nll_arr * valid_mask) / n_valid)
    out: dict[str, float] = {
        "val_ce": round(val_ce, 6),
        "val_ppl": round(math.exp(min(20.0, val_ce)), 4),
        "top1_acc": round(100.0 * float(np.sum(hit_arr * valid_mask)) / float(n_valid), 4),
        "current_beta": round(beta_val, 4),
        "eval_wall_s": round(time.perf_counter() - t0, 3),
    }
    if nll_arr.shape[1] >= REP64K_CANONICAL_SEQ_LEN:
        s_m, l_m = valid_mask[:, :LONG_POS_SPLIT_INDEX], valid_mask[:, LONG_POS_SPLIT_INDEX:]
        out["short_pos_ce"] = round(float(np.sum(nll_arr[:, :LONG_POS_SPLIT_INDEX] * s_m) / max(1, int(np.sum(s_m)))), 6)
        out["long_pos_ce"] = round(float(np.sum(nll_arr[:, LONG_POS_SPLIT_INDEX:] * l_m) / max(1, int(np.sum(l_m)))), 6)
    return out


def _sample_accum_batch_host(
    streamer: BOSAlignedMultiShardStreamer | None,
    step_idx: int,
    grad_accum: int,
    mb_seq: tuple[int, int],
    valid_vocab: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fetch `(grad_accum, mb, T)` batch on host CPU (`int32`) before `device_put`."""
    mb, seq_t = mb_seq
    if streamer is None:
        rng = np.random.default_rng(DEFAULT_SEED + step_idx)
        x = rng.integers(0, max(2, valid_vocab - 1), (grad_accum, mb, seq_t), dtype=np.int32)
        y = rng.integers(0, max(2, valid_vocab - 1), (grad_accum, mb, seq_t), dtype=np.int32)
        x[:, :, 0] = valid_vocab - 1
        return x, y

    xs, ys = [], []
    for k_i in range(grad_accum):
        xb, yb, _ = streamer.sample_sequential_batch(step_idx * grad_accum + k_i, mb, seq_t, torch.device("cpu"))
        xs.append(xb.numpy().astype(np.int32))
        ys.append(yb.numpy().astype(np.int32))
    return np.stack(xs, axis=0), np.stack(ys, axis=0)


def _host_bf16_to_jax(arr: Any) -> Any:
    if isinstance(arr, np.ndarray) and arr.dtype == np.uint16:
        return jax.lax.bitcast_convert_type(jax.device_put(arr), jnp.bfloat16)
    return jax.device_put(arr).astype(jnp.bfloat16)


def _tree_to_cpu_torch(tree: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(tree).items()}


def _cpu_torch_to_tree(flat_t: dict[str, torch.Tensor]) -> dict[str, Any]:
    return _unflatten_params({k: _torch_tensor_to_leaf(v) for k, v in flat_t.items()})


def _save_full_resume_bundle(
    out_path: Path,
    state_dict: dict[str, Any],
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_path.with_suffix(".resume.tmp")
    torch.save(state_dict, tmp_p)
    tmp_p.replace(out_path)
    return out_path


def _serialize_ema_offloader(ema: Wave103JaxCPUEmaOffloader) -> dict[str, Any]:
    return {
        "initialized": bool(ema._initialized),
        "last_update_step": int(ema.last_update_step),
        "tokens_per_step": float(ema.tokens_per_step),
        "phase_paths": sorted(ema._phase_paths),
        "fast_lin": {k: v.copy() for k, v in ema._fast_lin.items()},
        "slow_lin": {k: v.copy() for k, v in ema._slow_lin.items()},
        "fast_cos": {k: v.copy() for k, v in ema._fast_cos.items()},
        "fast_sin": {k: v.copy() for k, v in ema._fast_sin.items()},
        "slow_cos": {k: v.copy() for k, v in ema._slow_cos.items()},
        "slow_sin": {k: v.copy() for k, v in ema._slow_sin.items()},
    }


def _restore_ema_offloader_(ema: Wave103JaxCPUEmaOffloader, data: dict[str, Any] | None) -> None:
    if data is None:
        return
    ema._initialized = bool(data.get("initialized", False))
    ema.last_update_step = int(data.get("last_update_step", 0))
    ema.tokens_per_step = float(data.get("tokens_per_step", ema.tokens_per_step))
    ema._phase_paths = set(data.get("phase_paths", []))
    ema._fast_lin = {k: np.asarray(v, dtype=np.float32).copy() for k, v in data.get("fast_lin", {}).items()}
    ema._slow_lin = {k: np.asarray(v, dtype=np.float32).copy() for k, v in data.get("slow_lin", {}).items()}
    ema._fast_cos = {k: np.asarray(v, dtype=np.float32).copy() for k, v in data.get("fast_cos", {}).items()}
    ema._fast_sin = {k: np.asarray(v, dtype=np.float32).copy() for k, v in data.get("fast_sin", {}).items()}
    ema._slow_cos = {k: np.asarray(v, dtype=np.float32).copy() for k, v in data.get("slow_cos", {}).items()}
    ema._slow_sin = {k: np.asarray(v, dtype=np.float32).copy() for k, v in data.get("slow_sin", {}).items()}


def _maybe_quantize_export_params(params: dict[str, Any], cur_cfg: Wave103JaxModelConfig) -> dict[str, Any]:
    if not bool(cur_cfg.readout_cfg.enable_int8_ste):
        return params
    inc_w = cur_cfg.readout_cfg.readout_mode == "full_rank"
    exported = export_wave103_int8_tables(params, include_w_vocab=inc_w)
    p_q = load_wave103_int8_tables_(params, exported)
    return quantize_w_vocab_int8_(p_q) if inc_w else p_q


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


def _extract_hbm_gb(compiled_obj: Any) -> tuple[float | None, float | None, float | None]:
    """Return `(persistent_hbm_gb, compiled_total_hbm_gb, peak_hbm_gb)` using XLA `memory_analysis` + `memory_stats`."""
    persistent_gb: float | None = None
    compiled_gb: float | None = None
    try:
        stats = jax.devices()[0].memory_stats()
        if isinstance(stats, dict) and stats.get("peak_bytes_in_use") is not None:
            persistent_gb = float(stats["peak_bytes_in_use"]) / 1.0e9
    except Exception:
        pass
    try:
        ma = compiled_obj.memory_analysis() if compiled_obj is not None else None
        if ma is not None:
            tot_b = max(
                0,
                int(getattr(ma, "temp_size_in_bytes", 0))
                + int(getattr(ma, "argument_size_in_bytes", 0))
                + int(getattr(ma, "output_size_in_bytes", 0))
                - int(getattr(ma, "alias_size_in_bytes", 0)),
            )
            compiled_gb = float(tot_b) / 1.0e9
    except Exception:
        pass
    cands = [v for v in (persistent_gb, compiled_gb) if v is not None]
    return persistent_gb, compiled_gb, (max(cands) if cands else None)


def _compute_beta_eff_scalar(b_raw: float, rc: Wave103JaxReadoutConfig) -> float:
    beta_0 = WAVE103_PARSEVAL_C_STAR * math.sqrt(float(rc.d_model_ri))
    beta_floor = float(rc.beta_floor_ratio) * beta_0
    z_b = float(rc.beta_slope) * float(b_raw)
    rad_b = math.sqrt(z_b * z_b + 1.0)
    pos_factor = (rad_b + z_b) if z_b >= 0.0 else (1.0 / (rad_b + abs(z_b)))
    return float(beta_floor + (beta_0 - beta_floor) * pos_factor)


def run_scaling(
    model_cfg: Wave103JaxModelConfig,
    opt_cfg: Wave103JaxOptimConfig,
    run_cfg: Wave103RunSpec,
    max_steps: int = 0,
    synthetic_smoke: bool = False,
) -> dict[str, Any]:
    """Execute Official FineWeb Wave 103 training (`b0`/`b1`/`b2`, `P1`, `P3`, `P6`, `P8`) with Step-0 spy."""
    if not HAS_JAX:
        raise RuntimeError("JAX is required to execute run_wave103_jax_pallas_scaling.")

    if not synthetic_smoke:
        _download_single_fineweb_shard(("fineweb_val_000000.bin", DEFAULT_FINEWEB_VAL_PATH, W83C_MIN_VAL_SHARD_BYTES))

    fixed_bkt = (int(run_cfg.micro_batch), int(run_cfg.seq_len), int(run_cfg.grad_accum))
    bkt_0 = resolve_wave103_context_bucket(0.0, run_cfg.progressive_ctx, run_cfg.p6_buckets, fixed_bkt)
    tok_per_step_nom = int(bkt_0[0]) * int(bkt_0[1]) * int(bkt_0[2])
    est_steps = max(1, int(math.ceil(float(run_cfg.target_tokens) / float(tok_per_step_nom))))
    total_steps = min(est_steps, int(max_steps)) if int(max_steps) > 0 else est_steps

    eval_cache: dict[tuple[int, bool, str], Any] = {}
    cbow_mode = "b1_anchor" if run_cfg.arm == "b1" else ("b2_subspace" if run_cfg.arm == "b2" else "none")
    cbow_cfg = Wave103CBOWConfig(
        mode=cbow_mode,
        vocab_size=int(model_cfg.readout_cfg.vocab_size),
        d_model_ri=int(model_cfg.readout_cfg.d_model_ri),
        kmeans_milestones_tokens=tuple(run_cfg.recluster_at_tokens),
        subspace_m=int(model_cfg.readout_cfg.subspace_m),
        codebook_c=int(model_cfg.readout_cfg.codebook_c),
        res_alpha=float(model_cfg.readout_cfg.res_alpha),
    )

    with _TrainingShardReadSpy() as spy:
        params = init_wave103_jax_params(model_cfg, seed=run_cfg.seed)
        aux_state = init_wave103_aux_state(model_cfg)
        opt_state, opt_meta = build_wave103_jax_train_state(params, model_cfg, opt_cfg)
        buckets_map = opt_meta["buckets"]
        p_stats = count_wave103_parameter_breakdown(params, aux_state)
        cbow_buf = Wave103OnlineCBOWBuffer(cbow_cfg) if run_cfg.arm in ("b1", "b2") else None

        intent = ExperimentIntentSpec(
            run_key=run_cfg.run_key,
            wave_id="W103",
            plan_id="EXPERIMENT_PLAN_123",
            task_domain="micro_verification" if synthetic_smoke else "fineweb_speedrun",
            hypothesis_intent=f"Wave 103 ({run_cfg.arm}, {model_cfg.readout_cfg.readout_mode}, V={model_cfg.readout_cfg.vocab_pad}) FineWeb scaling.",
            architecture_summary=f"Wave103 {run_cfg.arm} {model_cfg.num_layers}L d_c={model_cfg.d_c} {model_cfg.readout_cfg.readout_mode}",
            hardware_budget="TPU v5e-1 (197 TF, 16.91GB)",
            batch_size=tok_per_step_nom // max(1, int(bkt_0[1])),
            seq_len=int(bkt_0[1]),
            total_steps=total_steps,
            target_tokens_M=round(float(run_cfg.target_tokens) / 1.0e6, 3),
            params_M=round(p_stats["total_params"] / 1.0e6, 2),
            active_dense_params_M=round((p_stats["trunk_params"] + p_stats["readout_params"]) / 1.0e6, 2),
            embed_dim=model_cfg.d_c,
            num_layers=model_cfg.num_layers,
            schedule="wave103_jax_pallas_wsd",
        )
        print(format_intent_header_block(intent), end="", flush=True)
        logger = StandardizedExperimentLogger(intent)

        rep_pack = load_rep64k_or_synthetic_pack(
            REP64K_CANONICAL_SEQ_LEN,
            131_074 if synthetic_smoke else 0,
            valid_vocab_size=model_cfg.readout_cfg.vocab_size,
            val_shard_path=DEFAULT_FINEWEB_VAL_PATH,
        )
        s0 = _eval_rep64k_jax(eval_cache, params, aux_state, rep_pack, int(bkt_0[1]), model_cfg)
        s0_rec = logger.log_eval(0, {**s0, "tokens_M": 0.0, "eval_scope": "rep64k", "zero_data_peek": True, "zero_data_peek_verified": True})
        print(
            f"[Epoch {s0_rec['epoch']:.2f} | Step 0 | 0.00M tok | T={bkt_0[1]}] "
            f"Val CE: {s0_rec['val_ce']:.4f} | Val PPL: {s0_rec['val_ppl']:.2f} | "
            f"Top-1: {s0_rec['top1_acc']:.2f}% | beta: {s0_rec['povm_beta']:.2f}",
            flush=True,
        )
        _mirror_json_file(logger.results_path, run_cfg.json_out)

    if spy.violations:
        raise RuntimeError(f"Zero-data-peek Step-0 violation detected: {spy.violations}")
    zero_data_peek_verified = True

    res_blob: dict[str, Any] | None = None
    if run_cfg.resume_from.strip():
        res_blob = torch.load(Path(run_cfg.resume_from), map_location="cpu", weights_only=False)

    streamer: BOSAlignedMultiShardStreamer | None = None
    if not synthetic_smoke:
        n_shards = resolve_resume_num_shards(run_cfg.target_tokens, res_blob, run_cfg.num_shards)
        shard_paths = ensure_official_fineweb_shards_cached(max_shards=n_shards)
        streamer = BOSAlignedMultiShardStreamer(shard_paths=shard_paths, packing_mode="bos_aligned_100pct", max_streams=16)

    ema = Wave103JaxCPUEmaOffloader(opt_cfg, tokens_per_step=float(tok_per_step_nom))
    start_step, tokens_seen = 1, 0
    fired_milestones: set[int] = set()
    if res_blob is not None:
        params = _cpu_torch_to_tree(res_blob["params"])
        aux_state = _cpu_torch_to_tree(res_blob["aux_state"]) if res_blob.get("aux_state") is not None else None
        opt_state = {
            "step": jnp.array(int(res_blob["opt_step"]), dtype=jnp.int32),
            "muon_buf": {k: _torch_tensor_to_leaf(v) for k, v in res_blob["muon_buf"].items()},
            "adam_m": {k: _torch_tensor_to_leaf(v) for k, v in res_blob["adam_m"].items()},
            "adam_v": {k: _torch_tensor_to_leaf(v) for k, v in res_blob["adam_v"].items()},
        }
        _restore_ema_offloader_(ema, res_blob.get("cpu_ema_state"))
        if cbow_buf is not None and res_blob.get("cbow_buffer_state") is not None:
            cbow_buf.load_state_dict(res_blob["cbow_buffer_state"])
        restore_streamer_state_(streamer, res_blob.get("streamer_state"))
        start_step = int(res_blob["step"]) + 1
        tokens_seen = int(res_blob["tokens_seen"])
        fired_milestones = {int(m) for m in res_blob.get("fired_milestones", ())}
        if int(max_steps) > 0:
            total_steps = start_step + int(max_steps) - 1
        else:
            rem_tok = max(0, int(run_cfg.target_tokens) - tokens_seen)
            total_steps = start_step - 1 + int(math.ceil(float(rem_tok) / float(tok_per_step_nom)))

    compiled_steps: dict[tuple[int, int, int, bool], Any] = {}
    compiled_hbm_by_key: dict[tuple[int, int, int, bool], tuple[float | None, float | None, float | None]] = {}
    cd_tok = int(run_cfg.wsd_cooldown_tokens) if int(run_cfg.wsd_cooldown_tokens) > 0 else int(round(max(0.0, min(0.5, float(run_cfg.wsd_cooldown_frac))) * float(run_cfg.target_tokens)))
    cooldown_start_tok = (int(run_cfg.target_tokens) - cd_tok) if cd_tok > 0 else 0
    cd_ckpt_pairs = [(float(f), int(round(float(f) * float(run_cfg.target_tokens)))) for f in run_cfg.cooldown_ckpt_fracs]
    saved_cd_fracs: set[float] = set()
    cooldown_ckpt_paths: list[str] = []
    pre_cooldown_saved = False
    plateau_saved = False
    cur_eval_cfg = model_cfg
    cur_bkt = bkt_0
    t_train0 = time.perf_counter()
    cbow_wall_tot, train_wall_tot, compile_wall_tot = 0.0, 0.0, 0.0
    t_win_start, win_tokens, win_excl_wall = t_train0, 0, 0.0
    t_steady0, steady_tok0, steady_excl_wall, t_last_sync = t_train0, tokens_seen, 0.0, t_train0
    steady_started = False
    last_loss_val = float("nan")
    last_step_key: tuple[int, int, int, bool] | None = None
    sched_meta = (run_cfg.warmup_steps, run_cfg.wsd_cooldown_frac, run_cfg.wsd_cooldown_tokens, run_cfg.min_lr_mult, run_cfg.wsd_decay_style)

    for step in range(start_step, total_steps + 1):
        tok_frac = float(tokens_seen) / float(max(1, int(run_cfg.target_tokens)))
        cur_bkt = resolve_wave103_context_bucket(tok_frac, run_cfg.progressive_ctx, run_cfg.p6_buckets, fixed_bkt)
        mb_c, seq_c, ga_c = cur_bkt
        if int(run_cfg.int8_ste_start_tokens) > 0:
            int8_ste_active = bool(run_cfg.enable_int8_ste and (tokens_seen >= int(run_cfg.int8_ste_start_tokens)))
        else:
            int8_ste_active = bool(run_cfg.enable_int8_ste and (tok_frac >= float(run_cfg.int8_ste_start_frac)))
        cur_eval_cfg = (
            replace(model_cfg, readout_cfg=replace(model_cfg.readout_cfg, enable_int8_ste=int8_ste_active))
            if int8_ste_active != model_cfg.readout_cfg.enable_int8_ste
            else model_cfg
        )

        x_host, y_host = _sample_accum_batch_host(streamer, step, ga_c, (mb_c, seq_c), model_cfg.readout_cfg.vocab_size)
        xb_j, yb_j = jax.device_put(x_host), jax.device_put(y_host)
        lr_mult = compute_wave103_wsd_lr_mult(tokens_seen, step, run_cfg.target_tokens, sched_meta)
        lr_arr = jnp.array(lr_mult, dtype=jnp.float32)

        step_key = (mb_c, seq_c, ga_c, int8_ste_active)
        last_step_key = step_key
        if step_key not in compiled_steps:
            t_c0 = time.perf_counter()
            step_opt_cfg = replace(opt_cfg, grad_accum_steps=ga_c)
            eff_k_cbow = min(ga_c, int(run_cfg.k_cbow)) if (run_cfg.k_cbow is not None and int(run_cfg.k_cbow) > 0) else None
            raw_fn = make_wave103_jax_train_step(
                model_cfg, step_opt_cfg, buckets_map, include_opt=True, int8_ste_active=int8_ste_active,
                return_cbow_states=(cbow_buf is not None), k_cbow=eff_k_cbow,
            )
            compiled_exec = raw_fn.lower(params, opt_state, xb_j, yb_j, lr_arr, aux_state).compile()
            compiled_steps[step_key] = compiled_exec
            c_dt = time.perf_counter() - t_c0
            compile_wall_tot += c_dt
            compiled_hbm_by_key[step_key] = _extract_hbm_gb(compiled_exec)
            if steady_started:
                win_excl_wall += c_dt
                steady_excl_wall += c_dt
        step_fn = compiled_steps[step_key]

        t0 = time.perf_counter()
        if cbow_buf is not None:
            params, opt_state, loss_arr, cbow_out = step_fn(params, opt_state, xb_j, yb_j, lr_arr, aux_state)
        else:
            params, opt_state, loss_arr = step_fn(params, opt_state, xb_j, yb_j, lr_arr, aux_state)
            cbow_out = None

        prev_tokens_seen = tokens_seen
        step_tok = ga_c * mb_c * seq_c
        tokens_seen += step_tok
        win_tokens += step_tok

        need_log = (step == start_step) or (step % run_cfg.log_every == 0) or (step == total_steps)
        cbow_capture_now = (cbow_buf is not None) and (cbow_out is not None) and should_capture_cbow(step, run_cfg.cbow_capture_every)
        need_anchor = (cbow_buf is not None) and (run_cfg.arm == "b1") and ((step % int(run_cfg.cbow_anchor_every) == 0) or (step == total_steps))
        need_recluster = (
            run_cfg.arm == "b2"
            and cbow_buf is not None
            and any((ms not in fired_milestones) and (prev_tokens_seen < ms <= tokens_seen) for ms in run_cfg.recluster_at_tokens)
        )
        need_eval = (step % run_cfg.eval_every == 0) or (step == total_steps)
        need_pre_cd = (not pre_cooldown_saved) and cooldown_start_tok > 0 and prev_tokens_seen < cooldown_start_tok <= tokens_seen
        need_plateau = (not plateau_saved) and int(run_cfg.plateau_ckpt_tokens) > 0 and prev_tokens_seen < int(run_cfg.plateau_ckpt_tokens) <= tokens_seen
        need_save = run_cfg.save_every > 0 and (step % int(run_cfg.save_every) == 0) and step < total_steps
        need_cd_ckpt = any((frac not in saved_cd_fracs) and (prev_tokens_seen < thr <= tokens_seen) and (step < total_steps) for frac, thr in cd_ckpt_pairs)
        if need_log or cbow_capture_now or need_anchor or need_recluster or need_eval or need_pre_cd or need_plateau or need_save or need_cd_ckpt:
            loss_arr.block_until_ready()
        t_after_step = time.perf_counter()
        dt_step = max(1.0e-6, t_after_step - t0)
        train_wall_tot += dt_step

        if need_log:
            last_loss_val = float(jax.device_get(loss_arr))
            if step == start_step:
                tok_s = float(step_tok) / dt_step
            else:
                win_dt = max(1.0e-6, (t_after_step - t_win_start) - win_excl_wall)
                tok_s = float(win_tokens) / win_dt
            t_win_start, win_tokens, win_excl_wall = t_after_step, 0, 0.0
            t_last_sync = t_after_step
            b_raw_val = float(jax.device_get(params["readout"]["b_raw"]))
            cur_b_eff = _compute_beta_eff_scalar(b_raw_val, cur_eval_cfg.readout_cfg)
            s_rec = logger.log_step(step, last_loss_val, tok_s, lr_mult=lr_mult, tokens_M=tokens_seen / 1.0e6)
            print(
                f"Step {step}/{total_steps} (Epoch {s_rec['epoch']:.2f} | {s_rec['tokens_M']:.2f}M tok | T={seq_c}) | "
                f"Train CE: {last_loss_val:.4f} | Speed: {int(round(tok_s)):,} tok/s | lr_mult={lr_mult:.4f} | beta_eff={cur_b_eff:.2f}",
                flush=True,
            )

        if cbow_capture_now:
            t_cb0 = time.perf_counter()
            xc_host = np.asarray(jax.device_get(cbow_out))
            k_used = xc_host.shape[0]
            cbow_buf.update_from_batch(xc_host, y_host[:k_used])
            cbow_wall_tot += time.perf_counter() - t_cb0
        if need_anchor and cbow_buf is not None:
            t_cb0 = time.perf_counter()
            w_host = jax.device_get(params["readout"]["w_vocab"])
            w_new_host, first_mask, _ = cbow_buf.apply_b1_spherical_anchor(w_host)
            params, opt_state = apply_b1_anchor_and_mask_step(params, opt_state, _host_bf16_to_jax(w_new_host), jax.device_put(first_mask))
            cbow_wall_tot += time.perf_counter() - t_cb0

        ema.update(params, step, total_steps=total_steps)

        if run_cfg.arm == "b2" and cbow_buf is not None:
            for ms in sorted(run_cfg.recluster_at_tokens):
                if (ms not in fired_milestones) and (prev_tokens_seen < ms <= tokens_seen):
                    fired_milestones.add(ms)
                    t_r0 = time.perf_counter()
                    dm_h, ci_h, pr_h, rv_h = jax.device_get((params["readout"]["dict_m"], aux_state["code_idx"], params["readout"]["p_res"], params["readout"]["r_vocab"]))
                    dm_new, ci_new, rv_new, b2_m = cbow_buf.recluster_b2_subspaces_with_continuity(dm_h, ci_h, pr_h, rv_h)
                    params = {**params, "readout": {**params["readout"], "dict_m": jax.device_put(dm_new).astype(jnp.bfloat16), "r_vocab": jax.device_put(rv_new).astype(jnp.bfloat16)}}
                    aux_state = {"code_idx": jax.device_put(ci_new.astype(np.int32))}
                    opt_state = reset_b2_head_adam_moments(opt_state)
                    ema.snap_b2_recluster_(dm_new, rv_new, pr_h)
                    r_dt = time.perf_counter() - t_r0
                    cbow_wall_tot += r_dt
                    if steady_started:
                        win_excl_wall += r_dt
                        steady_excl_wall += r_dt
                    print(f"[B2 Recluster @ {tokens_seen / 1e6:.2f}M tok] col_proj_err={b2_m['col_pres_proj_err']:.2e} | orth={b2_m['orth_complement_norm']:.4f} | H_mean={b2_m['mean_cluster_entropy']:.3f} | empty={b2_m['n_empty_clusters']}", flush=True)

        if (step % run_cfg.eval_every == 0) or step == total_steps:
            t_ev0 = time.perf_counter()
            ev = _eval_rep64k_jax(eval_cache, params, aux_state, rep_pack, seq_c, cur_eval_cfg)
            ev_rec = logger.log_eval(step, {**ev, "tokens_M": tokens_seen / 1.0e6, "eval_scope": "rep64k", "eval_seq_len": seq_c})
            print(f"[Epoch {ev_rec['epoch']:.2f} | Step {step} | {ev_rec['tokens_M']:.2f}M tok | T={seq_c}] Val CE: {ev_rec['val_ce']:.4f} | Val PPL: {ev_rec['val_ppl']:.2f} | Top-1: {ev_rec['top1_acc']:.2f}% | beta: {ev_rec['povm_beta']:.2f}", flush=True)
            _mirror_json_file(logger.results_path, run_cfg.json_out)
            ev_dt = time.perf_counter() - t_ev0
            if steady_started:
                win_excl_wall += ev_dt
                steady_excl_wall += ev_dt

        if (not pre_cooldown_saved) and cooldown_start_tok > 0 and prev_tokens_seen < cooldown_start_tok <= tokens_seen:
            t_ck0 = time.perf_counter()
            pre_cooldown_saved = True
            save_wave103_checkpoint_as_torch_pt(params, aux_state, cur_eval_cfg, run_cfg.ckpt_dir / f"{run_cfg.run_key}_pre_cooldown.pt")
            ck_dt = time.perf_counter() - t_ck0
            if steady_started:
                win_excl_wall += ck_dt
                steady_excl_wall += ck_dt

        if (not plateau_saved) and int(run_cfg.plateau_ckpt_tokens) > 0 and prev_tokens_seen < int(run_cfg.plateau_ckpt_tokens) <= tokens_seen:
            t_ck0 = time.perf_counter()
            plateau_saved = True
            _save_full_resume_bundle(
                run_cfg.ckpt_dir / f"{run_cfg.run_key}_plateau_{tokens_seen}.resume.pt",
                {
                    "params": _tree_to_cpu_torch(params),
                    "aux_state": _tree_to_cpu_torch(aux_state) if aux_state is not None else None,
                    "opt_step": int(jax.device_get(opt_state["step"])),
                    "muon_buf": {k: _leaf_to_torch_tensor(v) for k, v in opt_state["muon_buf"].items()},
                    "adam_m": {k: _leaf_to_torch_tensor(v) for k, v in opt_state["adam_m"].items()},
                    "adam_v": {k: _leaf_to_torch_tensor(v) for k, v in opt_state["adam_v"].items()},
                    "cpu_ema_state": _serialize_ema_offloader(ema),
                    "cbow_buffer_state": cbow_buf.state_dict() if cbow_buf is not None else None,
                    "streamer_state": extract_streamer_state(streamer),
                    "step": int(step),
                    "tokens_seen": int(tokens_seen),
                    "fired_milestones": sorted(fired_milestones),
                },
            )
            ck_dt = time.perf_counter() - t_ck0
            if steady_started:
                win_excl_wall += ck_dt
                steady_excl_wall += ck_dt

        for frac, thr in cd_ckpt_pairs:
            if (frac not in saved_cd_fracs) and (prev_tokens_seen < thr <= tokens_seen) and (step < total_steps):
                t_ck0 = time.perf_counter()
                saved_cd_fracs.add(frac)
                cd_p = run_cfg.ckpt_dir / format_cooldown_ckpt_name(run_cfg.run_key, frac)
                cd_params = _maybe_quantize_export_params(params, cur_eval_cfg)
                save_wave103_checkpoint_as_torch_pt(cd_params, aux_state, cur_eval_cfg, cd_p)
                cooldown_ckpt_paths.append(str(cd_p))
                ck_dt = time.perf_counter() - t_ck0
                if steady_started:
                    win_excl_wall += ck_dt
                    steady_excl_wall += ck_dt
                print(f"[Cooldown Ckpt | Step {step} | {tokens_seen / 1e6:.2f}M tok | frac={frac:.4f}] Saved {cd_p.name}", flush=True)

        if run_cfg.save_every > 0 and (step % int(run_cfg.save_every) == 0) and step < total_steps:
            t_ck0 = time.perf_counter()
            save_wave103_checkpoint_as_torch_pt(params, aux_state, cur_eval_cfg, run_cfg.ckpt_dir / f"{run_cfg.run_key}_step{step}.pt")
            ck_dt = time.perf_counter() - t_ck0
            if steady_started:
                win_excl_wall += ck_dt
                steady_excl_wall += ck_dt

        if not steady_started:
            steady_started = True
            t_steady0 = time.perf_counter()
            steady_tok0 = tokens_seen
            t_win_start, win_tokens, win_excl_wall = t_steady0, 0, 0.0

    final_p = _maybe_quantize_export_params(params, cur_eval_cfg)
    ckpt_path = save_wave103_checkpoint_as_torch_pt(final_p, aux_state, cur_eval_cfg, run_cfg.ckpt_dir / f"{run_cfg.run_key}_final.pt")

    ema_params = ema.resolve_ema_params(params, slot="blend") if ema._initialized else params
    ema_final_p = _maybe_quantize_export_params(ema_params, cur_eval_cfg)
    ema_ckpt_path = save_wave103_checkpoint_as_torch_pt(ema_final_p, aux_state, cur_eval_cfg, run_cfg.ckpt_dir / f"{run_cfg.run_key}_ema_final.pt")
    ema_ev = _eval_rep64k_jax(eval_cache, ema_final_p, aux_state, rep_pack, cur_bkt[1], cur_eval_cfg) if ema._initialized else {}
    if ema_ev:
        print(f"[EMA Blend | Step {total_steps} | T={cur_bkt[1]}] EMA Val CE: {ema_ev['val_ce']:.4f} | Top-1: {ema_ev['top1_acc']:.2f}%", flush=True)

    steady_tokens = max(0, tokens_seen - steady_tok0)
    steady_wall_s = max(1.0e-6, (t_last_sync - t_steady0) - steady_excl_wall)
    steady_tok_per_s = (float(steady_tokens) / steady_wall_s) if steady_tokens > 0 else (float(tokens_seen) / max(1.0e-6, train_wall_tot))
    step_tok_cur = cur_bkt[0] * cur_bkt[1] * cur_bkt[2]
    flops = compute_wave103_jax_analytical_flops_per_token(cur_eval_cfg, cur_bkt[1], batch_tokens_per_step=step_tok_cur)
    model_mfu_pct = 100.0 * (flops["model_flops_per_tok"] * steady_tok_per_s / 1.0e12) / WAVE103_TPU_V5E1_BF16_TFLOPS
    exec_mfu_pct = 100.0 * (flops["executed_flops_per_tok"] * steady_tok_per_s / 1.0e12) / WAVE103_TPU_V5E1_BF16_TFLOPS

    last_comp = compiled_steps.get(last_step_key) if last_step_key is not None else None
    pers_gb, comp_gb, end_peak_gb = _extract_hbm_gb(last_comp)
    all_peaks = [end_peak_gb] + [tup[2] for tup in compiled_hbm_by_key.values()]
    peak_hbm_gb = max((v for v in all_peaks if v is not None), default=None)
    comp_hbm_gb = max((v for v in ([comp_gb] + [tup[1] for tup in compiled_hbm_by_key.values()]) if v is not None), default=None)

    cbow_dma_pct = 100.0 * cbow_wall_tot / max(1.0e-6, steady_wall_s if steady_tokens > 0 else train_wall_tot)
    print(
        f"[Summary | {run_cfg.run_key}] steady_tok/s={steady_tok_per_s:,.1f} | model_mfu={model_mfu_pct:.2f}% | "
        f"exec_mfu={exec_mfu_pct:.2f}% | peak_hbm_gb={peak_hbm_gb if peak_hbm_gb is not None else -1:.4f} | "
        f"compile_wall_s={compile_wall_tot:.2f} | cbow_pct={cbow_dma_pct:.3f}%",
        flush=True,
    )
    summary = logger.finalize(
        {
            "arm": run_cfg.arm,
            "ckpt_path": str(ckpt_path),
            "ema_ckpt_path": str(ema_ckpt_path),
            "cooldown_ckpt_paths": cooldown_ckpt_paths,
            "cbow_capture_every": int(run_cfg.cbow_capture_every),
            "ema_val_ce": ema_ev.get("val_ce"),
            "static_buckets_compiled": len(compiled_steps),
            "tokens_seen": int(tokens_seen),
            "steady_tok_per_s": round(steady_tok_per_s, 2),
            "model_mfu_pct": round(model_mfu_pct, 3),
            "exec_mfu_pct": round(exec_mfu_pct, 3),
            "persistent_hbm_gb": round(pers_gb, 4) if pers_gb is not None else None,
            "compiled_total_hbm_gb": round(comp_hbm_gb, 4) if comp_hbm_gb is not None else None,
            "peak_hbm_gb": round(peak_hbm_gb, 4) if peak_hbm_gb is not None else None,
            "compile_wall_s": round(compile_wall_tot, 2),
            "train_wall_s": round(time.perf_counter() - t_train0, 2),
            "cbow_overhead_pct": round(cbow_dma_pct, 3),
            "zero_data_peek_verified": zero_data_peek_verified,
            "last_train_ce": round(last_loss_val, 6) if math.isfinite(last_loss_val) else None,
        }
    )
    _mirror_json_file(logger.results_path, run_cfg.json_out)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 103 Official FineWeb JAX/Pallas + Optax Scaling Runner")
    p.add_argument("--run-key", type=str, default="w103_b0_65m")
    p.add_argument("--arm", type=str, default="b0", choices=("b0", "b1", "b2"))
    p.add_argument("--d-c", type=int, default=1024)
    p.add_argument("--n-heads", type=int, default=16)
    p.add_argument("--num-layers", type=int, default=8)
    p.add_argument("--resid-scale", type=float, default=1.0)
    p.add_argument("--vocab-pad", type=int, default=WAVE103_ALT_VOCAB_PAD)
    p.add_argument("--head-adam-dtype", type=str, default="fp32", choices=("fp32", "bf16"))
    p.add_argument("--muon-lr", type=float, default=WAVE103_MUON_DEFAULT_LR)
    p.add_argument("--adam-lr", type=float, default=WAVE103_ADAM_DEFAULT_LR)
    p.add_argument("--beta-lr", type=float, default=WAVE103_BETA_DEFAULT_LR)
    p.add_argument("--beta-freeze-steps", type=int, default=WAVE103_BETA_FREEZE_STEPS)
    p.add_argument("--beta-ramp-end-step", type=int, default=WAVE103_BETA_RAMP_END)
    p.add_argument("--w-eff-transposed", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--readout-chunk-tokens", type=int, default=WAVE103_READOUT_CHUNK_TOKENS)
    p.add_argument("--use-pallas-readout", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use-pallas", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--remat-policy", type=str, default="none", choices=("none", "checkpoint_name_dots_attn", "dots_with_no_batch_dims_saveable", "half_2", "half_6"))
    p.add_argument("--gemm-layout", type=str, default="split_4gemm", choices=("split_4gemm", "2x2_block"))
    p.add_argument("--target-tokens", type=int, default=DEFAULT_TARGET_TOKENS)
    p.add_argument("--micro-batch", type=int, default=DEFAULT_MICRO_BATCH)
    p.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    p.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    p.add_argument("--progressive-ctx", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--p6-buckets", type=str, default=DEFAULT_P6_BUCKETS_SPEC)
    p.add_argument("--eval-every", type=int, default=DEFAULT_EVAL_INTERVAL)
    p.add_argument("--log-every", type=int, default=DEFAULT_LOG_INTERVAL)
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--wsd-cooldown-frac", type=float, default=DEFAULT_WSD_COOLDOWN_FRAC)
    p.add_argument("--wsd-cooldown-tokens", type=int, default=0)
    p.add_argument("--wsd-decay-style", type=str, default="linear", choices=("linear", "cosine"))
    p.add_argument("--min-lr-mult", type=float, default=DEFAULT_MIN_LR_MULT)
    p.add_argument("--enable-int8-ste", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--int8-ste-start-frac", type=float, default=WAVE103_INT8_STE_START_FRAC)
    p.add_argument("--int8-ste-start-tokens", type=int, default=0)
    p.add_argument("--k-cbow", type=int, default=0)
    p.add_argument("--cbow-capture-every", type=int, default=DEFAULT_CBOW_CAPTURE_EVERY)
    p.add_argument("--cbow-anchor-every", type=int, default=DEFAULT_CBOW_ANCHOR_EVERY)
    p.add_argument("--recluster-at-tokens", type=str, default="10000000,30000000")
    p.add_argument("--cooldown-ckpt-fracs", type=str, default="")
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--plateau-ckpt-tokens", type=int, default=0)
    p.add_argument("--plateau-resume-frac", type=float, default=0.0)
    p.add_argument("--num-shards", type=int, default=0)
    p.add_argument("--resume-from", type=str, default="")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--ckpt-dir", type=str, default=".cache/checkpoints/wave103")
    p.add_argument("--json-out", "--out-json", dest="json_out", type=str, default="")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    d_c = int(args.d_c)
    ro_mode = "cbow_subspace" if args.arm == "b2" else "full_rank"
    p6_bkts = parse_p6_buckets(args.p6_buckets)
    reclust = tuple(int(x.strip()) for x in str(args.recluster_at_tokens).split(",") if x.strip())
    cd_fracs = parse_cooldown_ckpt_fracs(args.cooldown_ckpt_fracs)

    plateau_tok = int(args.plateau_ckpt_tokens)
    if plateau_tok <= 0 and float(args.plateau_resume_frac) > 0.0:
        plateau_tok = int(round(float(args.plateau_resume_frac) * float(args.target_tokens)))

    model_cfg = Wave103JaxModelConfig(
        d_c=d_c,
        n_heads=int(args.n_heads),
        num_layers=int(args.num_layers),
        max_seq_len=max(2048, int(args.seq_len)),
        bfloat16_weights=True,
        remat_policy=str(args.remat_policy),
        gemm_layout=str(args.gemm_layout),
        resid_scale=float(args.resid_scale),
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
        muon_lr=float(args.muon_lr),
        adam_lr=float(args.adam_lr),
        beta_lr=float(args.beta_lr),
        beta_freeze_steps=int(args.beta_freeze_steps),
        beta_ramp_end_step=int(args.beta_ramp_end_step),
        grad_accum_steps=int(args.grad_accum),
        head_adam_fp32_mv=(str(args.head_adam_dtype) == "fp32"),
    )
    run_cfg = Wave103RunSpec(
        run_key=str(args.run_key),
        arm=str(args.arm),
        target_tokens=int(args.target_tokens),
        micro_batch=int(args.micro_batch),
        seq_len=int(args.seq_len),
        grad_accum=int(args.grad_accum),
        progressive_ctx=bool(args.progressive_ctx),
        p6_buckets=p6_bkts,
        eval_every=int(args.eval_every),
        log_every=int(args.log_every),
        ckpt_dir=Path(args.ckpt_dir),
        seed=int(args.seed),
        warmup_steps=int(args.warmup_steps),
        wsd_cooldown_frac=float(args.wsd_cooldown_frac),
        wsd_cooldown_tokens=int(args.wsd_cooldown_tokens),
        wsd_decay_style=str(args.wsd_decay_style),
        min_lr_mult=float(args.min_lr_mult),
        enable_int8_ste=bool(args.enable_int8_ste),
        int8_ste_start_frac=float(args.int8_ste_start_frac),
        int8_ste_start_tokens=int(args.int8_ste_start_tokens),
        k_cbow=(int(args.k_cbow) if int(args.k_cbow) > 0 else None),
        cbow_capture_every=max(1, int(args.cbow_capture_every)),
        cbow_anchor_every=int(args.cbow_anchor_every),
        recluster_at_tokens=reclust,
        cooldown_ckpt_fracs=cd_fracs,
        save_every=int(args.save_every),
        plateau_ckpt_tokens=plateau_tok,
        num_shards=int(args.num_shards),
        resume_from=str(args.resume_from),
        json_out=str(args.json_out),
    )
    res = run_scaling(model_cfg, opt_cfg, run_cfg, max_steps=int(args.max_steps), synthetic_smoke=bool(args.synthetic_smoke))
    payload = json.dumps({**res, "summary": res}, indent=2, default=str)
    print(json.dumps({"completed": res.get("completed"), "best_val_ce": res.get("best_val_ce")}, indent=2), flush=True)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
