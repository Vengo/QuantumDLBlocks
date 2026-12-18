r"""Wave 109 Schedules, 40-Shard FineWeb Resolver, Atomic `.resume.pt` I/O, & MFU Helpers.

When to Use This Building Block:
- Use `Wave109ScheduleConfig`, `resolve_wave109_step_bucket`, `compute_wave109_lr_mult`, and
  `compute_wave109_module_lr_scales` for Wave 109 (`EXPERIMENT_PLAN_129.md`) Track B Tier-1
  ablations `(a)`–`(c)` and Track A (`2.86B–3.21B` tokens) schedules.
- Use `resolve_wave109_num_shards` + `ensure_wave109_fineweb_shards_cached` to resolve up to
  `WAVE109_MAX_SHARDS = 40` FineWeb training shards (`4.0B` tokens, zero epoch repeats).
- Use `save_wave109_resume_bundle` / `load_wave109_resume_bundle` for atomic `.resume.tmp -> .replace()`
  checkpointing (`params + opt_state + aux_state + ema_state + streamer_state + emeans + epoch_repeat_count`).
- Use `evict_stale_compiled_buckets` and `pack_step_scalars_jax` / `unpack_step_scalars` to
  eliminate XLA HBM bloat and multi-sync D2H stalls during live training.

Why It Was Built & Provenance (`Wave 109` / `EXPERIMENT_PLAN_129.md` / Rule 6):
- Lifts `run_wave103_jax_pallas_scaling.py`'s `min(9, ...)` hard cap to `40` shards, replaces
  non-atomic `torch.save` in `run_wave107_jax_scaling.py` with `.resume.tmp -> .replace()`,
  and exports `WAVE109_VAL_DEV64K_START = 14_485_760`, `WAVE109_VAL_DEV64K_END = 14_551_296`
  for the `T=2048 P4` carry/cal fix (`eval_wave109_jax_tpu.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import (
    BOSAlignedMultiShardStreamer,
    FINEWEB_CACHE_DIR_900M,
)
from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import (
    W83C_MIN_TRAIN_SHARD_BYTES,
    _download_single_fineweb_shard,
)

from .wave103_pallas_kernels import HAS_JAX
from .wave103_pallas_quantum_gpt import (
    _flatten_params,
    _leaf_to_torch_tensor,
    _torch_tensor_to_leaf,
    _unflatten_params,
)
from .wave108_fused_a2s2_and_schedules import (
    WAVE108_COSINE_MIN_LR_RATIO,
    WAVE108_WARMUP_FRAC,
    WAVE108_WSD_MIN_LR_RATIO,
)
from .wave109_optax_muon import Wave109AsyncManifoldCPUEmaOffloader
from .wave109_pallas_model import Wave109JaxModelConfig

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_129.md Section 3
# ==============================================================================
WAVE109_MAX_SHARDS: int = 40
WAVE109_SHARD_TOKENS: int = 100_000_000
WAVE109_SHARD_BYTES: int = W83C_MIN_TRAIN_SHARD_BYTES
WAVE109_VAL_DEV64K_START: int = 14_485_760
WAVE109_VAL_DEV64K_END: int = 14_551_296
WAVE109_VAL_DEV64K_TOKENS: int = 65_536
WAVE109_KCAP_STRIDE: int = 4
WAVE109_VALID_BATCH_MODES: tuple[str, ...] = ("wsd_ramp", "wsd_flat", "cosine", "abs_token_ramp")
WAVE109_VALID_LR_SCALE_MODES: tuple[str, ...] = ("coupled", "mcandlish_decoupled")
WAVE109_ABS_BATCH_250M_DEFAULT: tuple[tuple[int, int], ...] = (
    (0, 16_384),
    (32_768_000, 32_768),
    (125_000_000, 65_536),
)
WAVE109_ABS_BATCH_TRACKA_DEFAULT: tuple[tuple[int, int], ...] = (
    (0, 16_384),
    (65_536_000, 32_768),
    (262_144_000, 65_536),
    (1_048_576_000, 131_072),
)
WAVE109_WINDOW_STAGES_DEFAULT: tuple[tuple[float, int, str], ...] = (
    (0.0, 128, "3:1"),
    (0.35, 256, "3:1"),
    (0.70, 512, "1:1"),
)


@dataclass(frozen=True)
class Wave109ScheduleConfig:
    """Polymorphic Wave 109 schedule config (`abs_token_ramp`, progressive window, & LR scale mode)."""

    schedule_mode: str = "wsd_ramp"
    batch_schedule_mode: str = "wsd_ramp"
    cosine_horizon_mult: float = 1.0
    wsd_cooldown_frac: float = 0.20
    warmup_frac: float = WAVE108_WARMUP_FRAC
    min_lr_ratio: float = WAVE108_WSD_MIN_LR_RATIO
    base_batch_tokens: int = 65_536
    base_micro_batch: int = 2
    lr_scale_mode: str = "coupled"
    abs_batch_milestones: tuple[tuple[int, int], ...] = ()
    window_stages: tuple[tuple[float, int, str], ...] = ()

    def __post_init__(self) -> None:
        if str(self.batch_schedule_mode) not in WAVE109_VALID_BATCH_MODES:
            raise ValueError(f"Unsupported batch_schedule_mode={self.batch_schedule_mode!r}")
        if str(self.lr_scale_mode) not in WAVE109_VALID_LR_SCALE_MODES:
            raise ValueError(f"Unsupported lr_scale_mode={self.lr_scale_mode!r}")


def parse_abs_batch_milestones(spec: str) -> tuple[tuple[int, int], ...]:
    """Parse `'0:16384,32768000:32768,125000000:65536'` into sorted `(tokens, batch_toks)` pairs."""
    if not str(spec).strip():
        return ()
    pairs: list[tuple[int, int]] = []
    for item in str(spec).split(","):
        part = item.strip()
        if not part:
            continue
        tok_s, b_s = part.split(":", 1)
        pairs.append((max(0, int(tok_s.strip())), max(2048, int(b_s.strip()))))
    pairs.sort(key=lambda kv: kv[0])
    return tuple(pairs)


def parse_window_stages(spec: str) -> tuple[tuple[float, int, str], ...]:
    """Parse `'0.0:128:3:1,0.35:256:3:1,0.70:512:1:1'` into `(prog, win_size, pattern)` tuples."""
    if not str(spec).strip():
        return ()
    stages: list[tuple[float, int, str]] = []
    for item in str(spec).split(","):
        part = item.strip()
        if not part:
            continue
        fields = part.split(":", 2)
        if len(fields) != 3:
            raise ValueError(f"Invalid window stage {part!r}; expected prog:win:pattern")
        stages.append((float(fields[0]), int(fields[1]), str(fields[2]).strip()))
    stages.sort(key=lambda st: st[0])
    return tuple(stages)


def compute_wave109_lr_mult(tokens_seen: int, target_tokens: int, sched_cfg: Wave109ScheduleConfig) -> float:
    """Compute scalar WSD/Cosine LR multiplier matching Wave 108 `SCHED_STAR = wsd_ramp`."""
    tot = float(max(1, int(target_tokens)))
    tok = float(max(0, int(tokens_seen)))
    wu = max(1.0, float(sched_cfg.warmup_frac) * tot)
    if tok < wu:
        return max(0.05, tok / wu)

    mode = str(sched_cfg.schedule_mode).strip().lower()
    lr_min = float(sched_cfg.min_lr_ratio)
    if mode == "cosine":
        t_cos = max(wu + 1.0, float(sched_cfg.cosine_horizon_mult) * tot)
        u = min(1.0, max(0.0, (tok - wu) / (t_cos - wu)))
        return lr_min + 0.5 * (1.0 - lr_min) * (1.0 + math.cos(math.pi * u))

    cd_f = max(0.01, min(0.50, float(sched_cfg.wsd_cooldown_frac)))
    cd_start = (1.0 - cd_f) * tot
    if tok < cd_start:
        return 1.0
    cd_prog = min(1.0, max(0.0, (tok - cd_start) / max(1.0, tot - cd_start)))
    return max(lr_min, 1.0 - (1.0 - lr_min) * cd_prog)


def compute_wave109_module_lr_scales(
    batch_tokens: int, base_batch_tokens: int, lr_scale_mode: str = "coupled", coupled_override: float = 0.0
) -> tuple[float, float, float, float, float]:
    """Return `(muon_s, phase_s, head_root_s, head_fine_s, other_s)` for batch-ramp scaling."""
    mode = str(lr_scale_mode).strip().lower()
    if mode == "coupled":
        s = float(coupled_override) if float(coupled_override) > 0.0 else math.sqrt(float(batch_tokens) / float(max(1, base_batch_tokens)))
        return (s, s, s, s, s)
    ratio = max(0.125, float(batch_tokens) / float(max(1, base_batch_tokens)))
    sq = math.sqrt(ratio)
    muon_s = min(1.50, max(0.50, sq))
    phase_s = min(2.00, max(0.25, ratio))
    head_r_s = min(1.25, max(0.50, sq))
    head_f_s = min(1.25, max(0.50, sq))
    other_s = min(1.35, max(0.50, sq))
    return (muon_s, phase_s, head_r_s, head_f_s, other_s)


def resolve_wave109_window_stage(
    prog: float, sched_cfg: Wave109ScheduleConfig, default_win: int = 256, default_pattern: str = "3:1"
) -> tuple[int, str]:
    """Resolve active `(window_size, window_pattern)` for progressive Arm (b) stages."""
    stages = sched_cfg.window_stages
    if not stages:
        return int(default_win), str(default_pattern)
    active_w, active_p = int(stages[0][1]), str(stages[0][2])
    p = float(prog)
    for th, win_sz, pat in stages:
        if p >= float(th):
            active_w, active_p = int(win_sz), str(pat)
    return active_w, active_p


def resolve_wave109_step_bucket(
    tokens_seen: int, target_tokens: int, sched_cfg: Wave109ScheduleConfig
) -> tuple[int, int, int, tuple[float, float, float, float, float]]:
    """Return `(micro_batch, seq_len, grad_accum, lr_scales_5d)` for `abs_token_ramp` or `prog`."""
    p = float(tokens_seen) / float(max(1, int(target_tokens)))
    seq_t = 512 if p < 0.25 else (1024 if p < 0.35 else 2048)
    b_mode = str(sched_cfg.batch_schedule_mode).strip().lower()
    coupled_lr_s = 0.0

    if b_mode == "abs_token_ramp":
        milestones = sched_cfg.abs_batch_milestones or (
            WAVE109_ABS_BATCH_250M_DEFAULT if target_tokens <= 500_000_000 else WAVE109_ABS_BATCH_TRACKA_DEFAULT
        )
        b_tok = int(milestones[0][1])
        for th_tok, b_val in milestones:
            if int(tokens_seen) >= int(th_tok):
                b_tok = int(b_val)
    elif b_mode == "wsd_ramp":
        if p < 0.25:
            b_tok, coupled_lr_s = 32_768, 0.7071067811865476
        elif p < 0.67:
            b_tok, coupled_lr_s = 65_536, 1.0
        else:
            b_tok, coupled_lr_s = 131_072, 1.25
    else:
        b_tok, coupled_lr_s = int(sched_cfg.base_batch_tokens), 1.0

    mb_ref_2048 = max(1, int(sched_cfg.base_micro_batch))
    mb = max(1, mb_ref_2048 * (2048 // seq_t))
    while mb > 1 and (mb * seq_t) > b_tok:
        mb //= 2
    ga = max(1, b_tok // max(1, mb * seq_t))
    lr_scales = compute_wave109_module_lr_scales(
        mb * seq_t * ga, int(sched_cfg.base_batch_tokens), sched_cfg.lr_scale_mode, coupled_lr_s
    )
    return mb, seq_t, ga, lr_scales


# ==============================================================================
# 40-Shard FineWeb Resolver (`min(9, ...)` Ceiling Lifted to `40`)
# ==============================================================================
def resolve_wave109_num_shards(
    target_tokens: int, resume_blob: dict[str, Any] | None = None, num_shards_override: int = 0, max_shards: int = WAVE109_MAX_SHARDS
) -> int:
    """Resolve FineWeb training shard count up to `WAVE109_MAX_SHARDS = 40` (`4.0B` tokens)."""
    cap = max(1, min(WAVE109_MAX_SHARDS, int(max_shards)))
    if int(num_shards_override) > 0:
        return max(1, min(cap, int(num_shards_override)))
    if resume_blob is not None:
        st = resume_blob.get("streamer_state")
        if isinstance(st, dict) and st.get("shard_lengths"):
            return max(1, min(cap, len(st["shard_lengths"])))
    needed = int(math.ceil(float(max(1, int(target_tokens))) / float(WAVE109_SHARD_TOKENS)))
    return max(1, min(cap, needed))


def ensure_wave109_fineweb_shards_cached(
    max_shards: int = WAVE109_MAX_SHARDS, cache_dir: Path | None = None, allow_download: bool = True
) -> tuple[Path, ...]:
    """Ensure FineWeb train shards `001..N` (`N <= 40`) are cached and non-corrupt."""
    c_dir = Path(cache_dir) if cache_dir is not None else FINEWEB_CACHE_DIR_900M
    c_dir.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, min(WAVE109_MAX_SHARDS, int(max_shards)))
    paths: list[Path] = []
    for idx in range(1, n_shards + 1):
        fname = f"fineweb_train_{idx:06d}.bin"
        fpath = c_dir / fname
        if (not fpath.exists()) or fpath.stat().st_size < WAVE109_SHARD_BYTES:
            if not allow_download:
                raise FileNotFoundError(f"Missing or incomplete FineWeb shard {fpath} (needed {WAVE109_SHARD_BYTES} B)")
            _download_single_fineweb_shard((fname, fpath, WAVE109_SHARD_BYTES))
        paths.append(fpath)
    return tuple(paths)


# ==============================================================================
# Atomic `.resume.pt` Save & Restore (`params + opt + ema + streamer + emeans`)
# ==============================================================================
def extract_streamer_state(
    streamer: BOSAlignedMultiShardStreamer | None, tokens_seen: int | None = None
) -> dict[str, Any] | None:
    """Serialize `BOSAlignedMultiShardStreamer` cursors & accurate `epoch` (`0` at Step 0)."""
    if streamer is None:
        return None
    primary_shard, primary_cursor = (
        streamer._locate_shard_and_pos(streamer.stream_cursors[0]) if streamer.stream_cursors else (0, 0)
    )
    tot_tok = max(1, int(streamer.total_tokens))
    advs = list(getattr(streamer, "stream_advances", []))
    if tokens_seen is not None:
        epoch = max(0, int(tokens_seen) // tot_tok)
    elif int(getattr(streamer, "total_sampled_rows", 0)) == 0 or not streamer.stream_cursors:
        epoch = 0
    elif len(advs) == len(streamer.stream_cursors) and sum(advs) > 0:
        epoch = int(sum(int(a) for a in advs) // tot_tok)
    else:
        n_st = max(1, len(streamer.stream_cursors))
        stride = max(4096, tot_tok // n_st)
        adv_sum = sum(
            (int(c) - ((i * stride) % tot_tok)) % tot_tok for i, c in enumerate(streamer.stream_cursors)
        )
        epoch = int(adv_sum // tot_tok)
    out: dict[str, Any] = {
        "stream_cursors": [int(c) for c in streamer.stream_cursors],
        "stream_advances": [int(a) for a in advs] if len(advs) == len(streamer.stream_cursors) else [0] * len(streamer.stream_cursors),
        "bos_snapped_rows": int(streamer.bos_snapped_rows),
        "total_sampled_rows": int(streamer.total_sampled_rows),
        "shard_lengths": [int(x) for x in streamer.shard_lengths],
        "shard_offsets": [int(x) for x in streamer.shard_offsets],
        "shard_idx": int(primary_shard),
        "token_cursor": int(primary_cursor),
        "epoch": epoch,
    }
    if hasattr(streamer, "corpus_coverage_stats"):
        out["corpus_coverage"] = streamer.corpus_coverage_stats()
    return out


def restore_streamer_state_(streamer: BOSAlignedMultiShardStreamer | None, state: dict[str, Any] | None) -> None:
    """Restore `BOSAlignedMultiShardStreamer` cursors & advance counters from saved `streamer_state`."""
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
    saved_advs = state.get("stream_advances")
    if isinstance(saved_advs, list) and len(saved_advs) == len(streamer.stream_cursors):
        streamer.stream_advances = [int(a) for a in saved_advs]
    elif hasattr(streamer, "stream_advances"):
        streamer.stream_advances = [0] * len(streamer.stream_cursors)
    streamer.bos_snapped_rows = int(state.get("bos_snapped_rows", 0))
    streamer.total_sampled_rows = int(state.get("total_sampled_rows", 0))


def save_wave109_resume_bundle(
    path: Path,
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any] | None,
    ema_off: Wave109AsyncManifoldCPUEmaOffloader,
    streamer: BOSAlignedMultiShardStreamer | None,
    meta: dict[str, Any],
) -> Path:
    """Atomically write `.resume.tmp -> .replace()` full resumable bundle (`7` args <= 8)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".resume.tmp")
    tok_seen = int(meta["tokens_seen"]) if "tokens_seen" in meta else None
    st_state = extract_streamer_state(streamer, tokens_seen=tok_seen)
    blob = {
        "schema": "wave109_resume_v1",
        "params": {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(params).items()},
        "opt_state": {
            "step": int(np.asarray(opt_state["step"])),
            "skipped_steps": int(np.asarray(opt_state.get("skipped_steps", 0))),
            "muon_buf": {k: _leaf_to_torch_tensor(v) for k, v in opt_state["muon_buf"].items()},
            "adam_m": {k: _leaf_to_torch_tensor(v) for k, v in opt_state["adam_m"].items()},
            "adam_v": {k: _leaf_to_torch_tensor(v) for k, v in opt_state["adam_v"].items()},
        },
        "aux_state": ({k: _leaf_to_torch_tensor(v) for k, v in aux_state.items()} if aux_state is not None else None),
        "ema_state": ema_off.pack_as_torch_tensors(),
        "streamer_state": st_state,
        "epoch_repeat_count": int(st_state.get("epoch", 0)) if isinstance(st_state, dict) else 0,
        "meta": dict(meta),
    }
    torch.save(blob, str(tmp_path))
    tmp_path.replace(path)
    del blob
    gc.collect()
    return path


def load_wave109_resume_bundle(
    ckpt_path: Path,
    ema_off: Wave109AsyncManifoldCPUEmaOffloader | None = None,
    streamer: BOSAlignedMultiShardStreamer | None = None,
) -> dict[str, Any]:
    """Restore full Wave 109 `.resume.pt` bundle (`params`, `opt_state`, `aux_state`, `ema`, `streamer`, `meta`)."""
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    for req_k in ("params", "opt_state", "ema_state", "meta"):
        if req_k not in blob:
            raise KeyError(f"Resume checkpoint {ckpt_path} is missing required key {req_k!r}")

    params = _unflatten_params({k: _torch_tensor_to_leaf(v) for k, v in blob["params"].items()})
    raw_opt = blob["opt_state"]
    step_val = int(raw_opt.get("step", 0))
    skip_val = int(raw_opt.get("skipped_steps", 0))
    opt_state = {
        "step": jnp.array(step_val, dtype=jnp.int32) if HAS_JAX else np.array(step_val, dtype=np.int32),
        "skipped_steps": jnp.array(skip_val, dtype=jnp.int32) if HAS_JAX else np.array(skip_val, dtype=np.int32),
        "muon_buf": {k: _torch_tensor_to_leaf(v) for k, v in raw_opt["muon_buf"].items()},
        "adam_m": {k: _torch_tensor_to_leaf(v) for k, v in raw_opt["adam_m"].items()},
        "adam_v": {k: _torch_tensor_to_leaf(v) for k, v in raw_opt["adam_v"].items()},
    }
    raw_aux = blob.get("aux_state")
    aux_state = (
        {k: (jnp.asarray(v.cpu().numpy()) if HAS_JAX else np.asarray(v.cpu().numpy())) for k, v in raw_aux.items()}
        if raw_aux is not None
        else None
    )
    if ema_off is not None and isinstance(blob.get("ema_state"), dict):
        ema_off.unpack_from_torch_tensors_(blob["ema_state"])
    if streamer is not None and blob.get("streamer_state") is not None:
        restore_streamer_state_(streamer, blob["streamer_state"])
    return {
        "params": params,
        "opt_state": opt_state,
        "aux_state": aux_state,
        "streamer_state": blob.get("streamer_state"),
        "epoch_repeat_count": int(blob.get("epoch_repeat_count", 0)),
        "meta": dict(blob.get("meta", {})),
    }


# ==============================================================================
# Live-MFU Helpers: Bucket Eviction & Single-Sync Scalar Packing
# ==============================================================================
def evict_stale_compiled_buckets(compiled_cache: dict[Any, Any], active_key: Any) -> int:
    """Evict all superseded `(mb, seq, ga, ...)` XLA executables to keep HBM near `2.4 GB`."""
    stale = [k for k in compiled_cache.keys() if k != active_key]
    for k in stale:
        compiled_cache.pop(k, None)
    if stale:
        gc.collect()
    return len(stale)


def pack_step_scalars_jax(loss_arr: Any, params: dict[str, Any], cfg: Wave109JaxModelConfig) -> np.ndarray:
    """Fetch `(loss, beta_eff, g_r, g_f, attn_gamma_mean)` in ONE single `jax.device_get` sync."""
    ro = params["readout"]
    rc = cfg.readout_cfg
    if HAS_JAX:
        from .wave105_a2s2_and_capped_beta import compute_capped_beta_eff_jax

        beta_eff = compute_capped_beta_eff_jax(
            ro["b_raw"], int(rc.d_model_ri), float(rc.beta_floor_ratio), float(rc.beta_slope), float(rc.beta_max)
        )
        gr_v = ro["coinc_raw"].astype(jnp.float32)
        gf_v = ro["coinc_fine_raw"].astype(jnp.float32)
        g_r = float(rc.coinc_max) * ((gr_v * gr_v) / (1.0 + gr_v * gr_v))
        g_f = float(rc.coinc_fine_max) * ((gf_v * gf_v) / (1.0 + gf_v * gf_v))
        gam_leaves = [blk["attn_gamma_raw"].astype(jnp.float32) ** 2 for blk in params["blocks"].values() if "attn_gamma_raw" in blk]
        gam_mean = jnp.mean(jnp.concatenate(gam_leaves)) if gam_leaves else jnp.array(0.0, dtype=jnp.float32)
        vec = jnp.stack(
            (loss_arr.astype(jnp.float32), beta_eff.astype(jnp.float32), g_r, g_f, gam_mean.astype(jnp.float32))
        )
        return np.asarray(jax.device_get(vec), dtype=np.float32)

    from .wave105_a2s2_and_capped_beta import compute_capped_beta_eff_np

    beta_f = compute_capped_beta_eff_np(
        float(np.asarray(ro["b_raw"])), int(rc.d_model_ri), float(rc.beta_floor_ratio), float(rc.beta_slope), float(rc.beta_max)
    )
    gr_f = float(np.asarray(ro["coinc_raw"]))
    gf_f = float(np.asarray(ro["coinc_fine_raw"]))
    g_r = float(rc.coinc_max) * ((gr_f * gr_f) / (1.0 + gr_f * gr_f))
    g_f = float(rc.coinc_fine_max) * ((gf_f * gf_f) / (1.0 + gf_f * gf_f))
    gam_vals = [float(np.mean(np.asarray(b["attn_gamma_raw"], dtype=np.float32) ** 2)) for b in params["blocks"].values() if "attn_gamma_raw" in b]
    gam_mean_f = float(np.mean(gam_vals)) if gam_vals else 0.0
    return np.asarray([float(np.asarray(loss_arr)), beta_f, g_r, g_f, gam_mean_f], dtype=np.float32)


def run_step0_zero_peek_eval(eval_fn: Any) -> Any:
    """Execute Step-0 validation inside `_TrainingShardReadSpy` enforcing zero training-shard reads."""
    with _TrainingShardReadSpy() as spy:
        out = eval_fn()
    if spy.violations:
        raise RuntimeError(f"Step-0 zero-data-peek violated: {spy.violations}")
    return out
