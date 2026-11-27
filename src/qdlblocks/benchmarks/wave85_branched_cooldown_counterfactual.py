"""Wave 85B Zero-Shock Branched `600M -> 900M` Early-Cooldown Counterfactual Engine (`EXPERIMENT_PLAN_106.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 85` (`Track B` / `Option 2` of `EXPERIMENT_PLAN_106.md`), obeying Rules 1–9 of
`docs/SCRIPT_BEST_PRACTICES.md` while leaving `Waves 79–84` 100% frozen (Rule 6) and composing
canonical shared checkpoint, soup, and logging primitives (Rule 4):

1. **Why Branch at `600M` (`SlowEMA`) on `W82` & `W83B`?**
   - Both `W82` (`ve=0`, `3.4036` `16K` / `3.4781` `10.49M` Official Shard-0) and `W83B` (`ve=3`,
     `3.3496` `16K` soup / `3.4177` `10.49M` Official Shard-0) exhibited steep downward `d(CE)/d(tok)`
     slopes right up to `900M` tokens because:
     (a) `StiefelMuon` polar-orthogonalizes every matrix step (`||Delta W||_2 = 1`), creating a
         standing Ornstein–Uhlenbeck thermal floor (`STR = 0.000` across `550M–720M`) until LR
         cooldown shrinks the step radius $\\eta \\|\\Delta W\\|_2$; and
     (b) `W82` delayed WSD cooldown until `720M` (`20%` quench) with a `5%` floor (`0.05`), while
         `W83B` stayed capped at `B = 128K` on `16 GB` local VRAM.

2. **Exact Zero-Overlap Stream Cursor Replay (`Fixed128StreamCounterfactualStreamer`)**:
   - Replays the parent run's exact step-interval batch history (`0 -> 600,112,896` tokens) over raw
     `uint16` memmap buffer views in `< 0.3s` so all `128` `<BOS>`-aligned cursors resume at the
     exact unseen token positions (`600M -> 900M`) of the parent run.
   - When branching at `B = 256K` (`bsz = 256` on Blackwell `96 GB`), draws two sequential `128`-row
     sub-batches per step from `stream_cursors[0..127]`, preventing `BOSAlignedMultiShardStreamer`
     from spawning `extra_idx * 997_313` cursors inside already-seen `0..600M` regions.

3. **Zero-Shock Optimizer Preconditioning + Gentle Ramp + `1%`-Floor WSD Quench + Riemannian Soup**:
   - Sets McCandlish token-horizon `StiefelMuon` momentum $\\beta_B$ for `batch_tokens`, warms up
     `StiefelMuon` (`momentum_buffer`, `NorMuon`) and `AdamW` (`exp_avg`, `exp_avg_sq`) for
     `W85_BRANCH_PRECOND_STEPS = 8` real batches at `lr = 0.0, stiefel_penalty = 0.0`
     (`max_weight_diff == 0.0`), ramps cleanly over `W85_BRANCH_RAMP_STEPS = 16` steps, and quenches
     linearly from `start_lr_mult -> 0.01`, followed by Riemannian Spectral-Envelope Soup (`600M` &
     `750M` anchors vs. `900M` final) and `10,485,760`-token Official `FineWeb` Shard-0 certification.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from .active_compute_and_eval_normalizer import (
    compute_active_dense_tflops,
    count_active_dense_and_sparse_params,
)
from .architecture_mechanistic_probes import (
    evaluate_quick_ce_and_top1,
    fit_early_powerlaw_asymptote,
)
from .architecture_xray_diagnostics import (
    FINEWEB_BOS_TOKEN_ID,
    REPO_ROOT,
    build_empirical_zipf_decile_map,
    compute_stratified_nat_gap_xray,
    load_fineweb_token_slice,
)
from .experiment_logger import ExperimentIntentSpec
from .wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from .wave80_scaling_runner import evaluate_wave80_chunked_official_shard0_validation
from .wave81_batch_lr_and_h100_scaling_lab import (
    W81_REF_BATCH_TOKENS,
    compute_mccandlish_large_batch_lr_scale,
)
from .wave81_fp8_and_bos_packed_baton import (
    BOSAlignedMultiShardStreamer,
    FINEWEB_CACHE_DIR_900M,
    discover_available_fineweb_shards,
)
from .wave82_thermal_batch_controller_and_dist_muon import predict_loss_adaptive_b_simple
from .wave83_checkpoint_soup_and_quench_diagnostics import (
    SoupGeometryMode,
    evaluate_checkpoint_soup_grid,
    interpolate_state_dicts_riemannian_or_linear,
    load_quantum_baton_checkpoint_polymorphic,
    precondition_optimizers_zero_shock,
)
from .wave83b_ablation_and_speedrun_runner import W83B_TRAJECTORY_SOUP_ALPHAS
from .wave83b_value_embed_and_gated_unet_baton import (
    W83B_EVAL_MAX_CHUNK_TOKENS,
    Wave83BZeroAllocEMATracker,
)
from .wave83c_deep12l_256k_colab_runner import (
    ColabMirroredExperimentLogger,
    ensure_official_fineweb_shards_cached,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_106.md Section 3)
# ==============================================================================
W85_BRANCH_DEFAULT_START_TOKENS: int = 600_112_896
W85_BRANCH_DEFAULT_TARGET_TOKENS: int = 900_000_000
W85_BRANCH_MIDPOINT_TOKENS: int = 750_000_000
W85_BRANCH_PRECOND_STEPS: int = 8
W85_BRANCH_RAMP_STEPS: int = 16
W85_BRANCH_RAMP_INIT_FRAC: float = 0.15
W85_BRANCH_START_LR_MULT_128K: float = 1.45
W85_BRANCH_START_LR_MULT_256K: float = 1.60
W85_BRANCH_MIN_LR_FLOOR: float = 0.01
W85_DEFAULT_STREAM_COUNT: int = 128
W85_XRAY_VAL_TOKENS: int = 16_384

DEFAULT_W85_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "wave85"


@dataclass(frozen=True)
class Wave85BranchedCooldownSpec:
    """Primary branch trajectory specification (`<= 8` fields, Rule 2)."""

    run_key: str
    checkpoint_path: Path
    parent_results_path: Path | None = None
    start_tokens: int = W85_BRANCH_DEFAULT_START_TOKENS
    target_tokens: int = W85_BRANCH_DEFAULT_TARGET_TOKENS
    batch_tokens: int = 131_072
    start_lr_mult: float = W85_BRANCH_START_LR_MULT_128K
    end_lr_floor: float = W85_BRANCH_MIN_LR_FLOOR


@dataclass(frozen=True)
class Wave85BranchedRuntimeSpec:
    """Hardware, cadence, and certification runtime specification (`<= 8` fields, Rule 2)."""

    micro_batch_size: int = 4
    precond_steps: int = W85_BRANCH_PRECOND_STEPS
    ramp_steps: int = W85_BRANCH_RAMP_STEPS
    eval_interval_tokens: int = 10_000_000
    shard0_val_tokens: int = OFFICIAL_SHARD0_VAL_TOKENS
    ensure_shards: bool = True
    enable_soup: bool = True
    save_dir: Path | None = None


# ==============================================================================
# Pillar 1: Polymorphic Chunked Evaluation, Zero-Alloc EMA, & Exact Cursor Replay
# ==============================================================================
@torch.no_grad()
def eval_polymorphic_xray_ce_and_top1(
    adapter: Any,
    x_val: Tensor,
    y_val: Tensor,
    micro_batch: int = 4,
    max_chunk_tokens: int = W83B_EVAL_MAX_CHUNK_TOKENS,
) -> tuple[float, float]:
    """Evaluate exact `50,257`-vocab `(val_ce, top1_acc)` across `W81/W82/W83B/W84` adapters (`<= 8` args)."""
    model = adapter.model
    if not hasattr(model, "evaluate_chunked_nll_and_top1"):
        return evaluate_quick_ce_and_top1(adapter, x_val, y_val, micro_batch=micro_batch)

    bsz = int(x_val.size(0))
    mb = max(1, min(int(micro_batch), bsz))
    total_nll = 0.0
    total_ok = 0
    total_tok = 0
    for b0 in range(0, bsz, mb):
        b1 = min(bsz, b0 + mb)
        xb = x_val[b0:b1].to(adapter.device, non_blocking=True)
        yb = y_val[b0:b1].to(adapter.device, non_blocking=True)
        c_nll, c_ok, c_cnt = model.evaluate_chunked_nll_and_top1(
            xb, yb, max_chunk_tokens=max_chunk_tokens
        )
        total_nll += c_nll
        total_ok += c_ok
        total_tok += c_cnt
    denom = float(max(1, total_tok))
    return total_nll / denom, float(total_ok) / denom


class PolymorphicZeroAllocEMATracker(Wave83BZeroAllocEMATracker):
    """Host-CPU-backed `FastEMA`/`SlowEMA` tracker working identically on `W82` and `W83B` adapters."""

    @torch.no_grad()
    def evaluate_hot_fast_slow(
        self,
        adapter: Any,
        x_val: Tensor,
        y_val: Tensor,
        micro_batch: int = 4,
    ) -> dict[str, float]:
        """Evaluate `Hot`, `FastEMA`, and `SlowEMA` with zero extra GPU parameter allocation (`<= 8` args)."""
        hot_ce, hot_top1 = eval_polymorphic_xray_ce_and_top1(
            adapter, x_val, y_val, micro_batch=micro_batch
        )
        bk_fast = self.copy_shadow_into_model("fast")
        try:
            fast_ce, fast_top1 = eval_polymorphic_xray_ce_and_top1(
                adapter, x_val, y_val, micro_batch=micro_batch
            )
        finally:
            self.restore_hot_weights(bk_fast)

        bk_slow = self.copy_shadow_into_model("slow")
        try:
            slow_ce, slow_top1 = eval_polymorphic_xray_ce_and_top1(
                adapter, x_val, y_val, micro_batch=micro_batch
            )
        finally:
            self.restore_hot_weights(bk_slow)

        return {
            "hot_val_ce": round(hot_ce, 5),
            "fast_ema_val_ce": round(fast_ce, 5),
            "slow_ema_val_ce": round(slow_ce, 5),
            "thermal_gap_fast": round(hot_ce - fast_ce, 5),
            "thermal_gap_slow": round(hot_ce - slow_ce, 5),
            "hot_top1_acc": round(hot_top1, 5),
            "fast_ema_top1_acc": round(fast_top1, 5),
            "slow_ema_top1_acc": round(slow_top1, 5),
        }


class Fixed128StreamCounterfactualStreamer(BOSAlignedMultiShardStreamer):
    """`BOSAlignedMultiShardStreamer` preserving exact `128`-stream stripe cursors even when `bsz == 256`."""

    def sample_sequential_batch(
        self,
        step_idx: int,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, int]:
        """Draw `batch_size` sequences in `<= max_streams` sub-chunks so no extra cursors wrap into `0..600M`."""
        n_streams = max(1, len(self.stream_cursors))
        if self.packing_mode == "strided_legacy" or int(batch_size) <= n_streams:
            return super().sample_sequential_batch(step_idx, batch_size, seq_len, device)

        xs: list[Tensor] = []
        ys: list[Tensor] = []
        primary_shard = 0
        rem = int(batch_size)
        sub_idx = 0
        while rem > 0:
            take = min(rem, n_streams)
            xb, yb, s_idx = super().sample_sequential_batch(
                step_idx * 4 + sub_idx, take, seq_len, device
            )
            if sub_idx == 0:
                primary_shard = s_idx
            xs.append(xb)
            ys.append(yb)
            rem -= take
            sub_idx += 1
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0), primary_shard


def _advance_cursor_once_fast(
    cursor: int,
    seq_len: int,
    bos_lookahead: int,
    raw_views: list[np.ndarray],
    shard_offsets: list[int],
    total_tokens: int,
) -> int:
    """Advance one `<BOS>`-snapped stream cursor without copying token slices (`<= 8` args)."""
    need = seq_len + 1
    g_wrapped = cursor % max(1, total_tokens)
    s_idx = len(raw_views) - 1
    local_pos = 0
    for idx_s, view_s in enumerate(raw_views):
        start_s = shard_offsets[idx_s]
        if g_wrapped < start_s + len(view_s):
            s_idx = idx_s
            local_pos = g_wrapped - start_s
            break

    arr = raw_views[s_idx]
    if local_pos + need + bos_lookahead >= len(arr):
        s_idx = (s_idx + 1) % len(raw_views)
        arr = raw_views[s_idx]
        local_pos = 0

    shift = 0
    if int(arr[local_pos]) != FINEWEB_BOS_TOKEN_ID:
        scan_end = min(len(arr) - need, local_pos + bos_lookahead)
        if scan_end > local_pos:
            hits = np.flatnonzero(arr[local_pos:scan_end] == FINEWEB_BOS_TOKEN_ID)
            if len(hits) > 0:
                shift = int(hits[0])

    start = min(local_pos + shift, len(arr) - need)
    return shard_offsets[s_idx] + start + seq_len


def advance_streamer_to_parent_offset(
    streamer: BOSAlignedMultiShardStreamer,
    start_tokens: int,
    seq_len: int,
    parent_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fast-forward `streamer.stream_cursors` to the exact `start_tokens` (`600M`) boundary (`<= 8` args)."""
    t0 = time.perf_counter()
    n_streams = max(1, len(streamer.stream_cursors))
    before = list(streamer.stream_cursors)
    if start_tokens <= 0:
        return {
            "mode": "zero_offset",
            "replayed_tokens": 0,
            "parent_step_at_branch": 0,
            "min_cursor_advance_tokens": 0,
            "elapsed_sec": 0.0,
        }

    eval_rows = list((parent_results or {}).get("evals") or [])
    target_m = float(start_tokens) / 1.0e6
    prefix_evals = [
        ev for ev in eval_rows if float(ev.get("tokens_M", 0.0)) <= target_m + 0.25
    ]

    if len(prefix_evals) >= 2 and streamer.packing_mode == "bos_aligned_100pct":
        raw_views = [
            np.ndarray(shape=mm.shape, dtype=np.uint16, buffer=mm) for mm in streamer.memmaps
        ]
        replayed_tokens = 0
        last_step = 0
        for ev_prev, ev_cur in zip(prefix_evals[:-1], prefix_evals[1:]):
            s0 = int(ev_prev.get("step", 0))
            s1 = int(ev_cur.get("step", 0))
            n_steps = s1 - s0
            if n_steps <= 0:
                continue
            dtok = (float(ev_cur["tokens_M"]) - float(ev_prev["tokens_M"])) * 1.0e6
            raw_bsz = max(1, int(round(dtok / float(n_steps * max(1, seq_len)))))
            bsz = min(n_streams, raw_bsz)
            for _ in range(n_steps):
                for b in range(bsz):
                    streamer.stream_cursors[b] = _advance_cursor_once_fast(
                        streamer.stream_cursors[b],
                        seq_len,
                        streamer.bos_lookahead,
                        raw_views,
                        streamer.shard_offsets,
                        streamer.total_tokens,
                    )
            replayed_tokens += n_steps * bsz * seq_len
            last_step = s1

        rem_tokens = max(0, int(start_tokens) - replayed_tokens)
        if rem_tokens >= seq_len:
            rem_steps = rem_tokens // max(1, n_streams * seq_len)
            for _ in range(rem_steps):
                for b in range(n_streams):
                    streamer.stream_cursors[b] = _advance_cursor_once_fast(
                        streamer.stream_cursors[b],
                        seq_len,
                        streamer.bos_lookahead,
                        raw_views,
                        streamer.shard_offsets,
                        streamer.total_tokens,
                    )
            replayed_tokens += rem_steps * n_streams * seq_len
            last_step += rem_steps

        advances = [
            (after_c - before_c) % max(1, streamer.total_tokens)
            for before_c, after_c in zip(before, streamer.stream_cursors)
        ]
        return {
            "mode": "exact_parent_bos_replay",
            "replayed_tokens": replayed_tokens,
            "parent_step_at_branch": last_step,
            "min_cursor_advance_tokens": min(advances) if advances else 0,
            "max_cursor_advance_tokens": max(advances) if advances else 0,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    per_stream_offset = max(seq_len, int(start_tokens) // n_streams)
    streamer.stream_cursors = [
        (cur + per_stream_offset) % max(1, streamer.total_tokens)
        for cur in streamer.stream_cursors
    ]
    est_parent_step = int(start_tokens) // max(1, n_streams * seq_len)
    return {
        "mode": "uniform_stripe_offset",
        "replayed_tokens": int(start_tokens),
        "parent_step_at_branch": est_parent_step,
        "min_cursor_advance_tokens": per_stream_offset % max(1, streamer.total_tokens),
        "max_cursor_advance_tokens": per_stream_offset % max(1, streamer.total_tokens),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }


# ==============================================================================
# Pillar 2: Schedule Math, Trajectory Prefix Seeding, & Soup Certification
# ==============================================================================
def compute_branched_wsd_lr_multiplier(
    local_step: int,
    total_branch_steps: int,
    ramp_steps: int,
    start_lr_mult: float,
    end_lr_floor: float = W85_BRANCH_MIN_LR_FLOOR,
) -> float:
    """Compute gentle post-preconditioning ramp + linear WSD quench multiplier (`<= 8` args)."""
    s_loc = max(1, int(local_step))
    tot = max(1, int(total_branch_steps))
    r_steps = max(0, min(int(ramp_steps), max(0, tot - 1)))

    if r_steps > 0 and s_loc <= r_steps:
        if r_steps == 1:
            return float(start_lr_mult)
        frac_r = float(s_loc - 1) / float(r_steps - 1)
        init_lr = W85_BRANCH_RAMP_INIT_FRAC * float(start_lr_mult)
        return init_lr + (float(start_lr_mult) - init_lr) * frac_r

    denom_q = max(1, tot - r_steps)
    prog_q = min(1.0, max(0.0, float(s_loc - r_steps) / float(denom_q)))
    return float(start_lr_mult) + (float(end_lr_floor) - float(start_lr_mult)) * prog_q


def seed_parent_trajectory_prefix(
    logger: ColabMirroredExperimentLogger,
    parent_results: dict[str, Any] | None,
    start_tokens: int,
    target_tokens: int,
) -> int:
    """Seed `0..start_tokens` `16K` `evals` + `10.49M` diamonds so WebUI overlays `0 -> 900M` (`<= 8` args)."""
    if not parent_results:
        return 0
    cutoff_m = (float(start_tokens) / 1.0e6) - 0.5
    target_m = max(1.0e-6, float(target_tokens) / 1.0e6)
    seeded = 0
    for ev in parent_results.get("evals") or []:
        tok_m = float(ev.get("tokens_M", 0.0))
        if tok_m <= cutoff_m:
            tau = min(1.0, tok_m / target_m)
            logger.log_eval(
                step=int(ev.get("step", 0)),
                metrics={
                    **dict(ev),
                    "tokens_M": tok_m,
                    "tau_progress": round(tau, 4),
                    "epoch": round(tau, 4),
                    "elapsed_min": 0.0,
                },
            )
            seeded += 1

    ms_cutoff_m = (float(start_tokens) / 1.0e6) + 0.5
    for ms in parent_results.get("official_10m_milestones") or []:
        tok_m = float(ms.get("tokens_M", 0.0))
        if 0.0 < tok_m <= ms_cutoff_m:
            logger.log_official_shard0(
                step=int(ms.get("step", 0)),
                metrics=dict(ms),
            )
    return seeded


def certify_branched_trajectory_soup(
    adapter: Any,
    anchor_states: list[tuple[str, dict[str, Tensor]]],
    sd_final: dict[str, Tensor],
    x_xray: Tensor,
    y_xray: Tensor,
    shard0_path: Path,
    shard0_val_tokens: int,
    seq_len: int,
) -> tuple[dict[str, Any], dict[str, Tensor] | None]:
    """Screen `riemannian_spectral` + `linear` soup on `16K` and certify winner on `10.49M` Shard-0 (`<= 8` args)."""
    eval_mb = max(4, min(16, int(adapter.micro_batch_size)))
    screens: list[dict[str, Any]] = []
    best_gain = 0.0
    best_sd: dict[str, Tensor] | None = None
    best_meta: dict[str, Any] | None = None
    best_xray_ce: float | None = None

    for anchor_label, sd_anchor in anchor_states:
        grid = evaluate_checkpoint_soup_grid(
            adapter=adapter,
            sd_a=sd_anchor,
            sd_b=sd_final,
            x_eval=x_xray,
            y_eval=y_xray,
            alphas=W83B_TRAJECTORY_SOUP_ALPHAS,
            modes=("riemannian_spectral", "linear"),
        )
        screens.append({"anchor": anchor_label, "grid": grid})
        final_ref_ce = float(grid["endpoint_b_val_ce"])
        cand = grid["best_soup_candidate"]
        gain_vs_final = float(cand["val_ce"]) - final_ref_ce
        if gain_vs_final < best_gain:
            best_gain = gain_vs_final
            best_xray_ce = float(cand["val_ce"])
            mode_win: SoupGeometryMode = (
                "riemannian_spectral" if str(cand["mode"]) == "riemannian_spectral" else "linear"
            )
            blended_sd, sh_stats = interpolate_state_dicts_riemannian_or_linear(
                sd_anchor,
                sd_final,
                alpha=float(cand["alpha_toward_b"]),
                mode=mode_win,
                compute_device=adapter.device,
            )
            best_sd = blended_sd
            best_meta = {
                "anchor": anchor_label,
                "mode": mode_win,
                "alpha_toward_final": float(cand["alpha_toward_b"]),
                "xray_val_ce": float(cand["val_ce"]),
                "xray_gain_vs_final_nats": round(gain_vs_final, 5),
                **sh_stats,
            }

    if best_sd is None or best_meta is None:
        return {"status": "single_final_endpoint_optimal", "screens": screens}, None

    adapter.model.load_state_dict(best_sd, strict=True)
    soup_off = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=shard0_val_tokens,
        batch_size=eval_mb,
        seq_len=seq_len,
    )
    adapter.model.load_state_dict(sd_final, strict=True)
    return (
        {
            "status": "trajectory_soup_improved_xray",
            "winning_soup": best_meta,
            "best_soup_xray_val_ce": best_xray_ce,
            "official_10m_shard0_soup": soup_off,
            "screens": screens,
        },
        best_sd,
    )


# ==============================================================================
# Pillar 3: Master Branched Early-Cooldown Counterfactual Runner
# ==============================================================================
def run_wave85_branched_cooldown_counterfactual(
    spec: Wave85BranchedCooldownSpec,
    runtime: Wave85BranchedRuntimeSpec,
    device: torch.device,
    out_json_path: Path | None = None,
) -> dict[str, Any]:
    """Run a zero-shock branched `600M -> 900M` WSD cooldown counterfactual (`<= 8` args)."""
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    shard_paths = (
        ensure_official_fineweb_shards_cached(max_shards=9)
        if runtime.ensure_shards
        else discover_available_fineweb_shards(max_shards=9)
    )
    shard0_path = FINEWEB_CACHE_DIR_900M / "fineweb_val_000000.bin"

    model, adapter, ckpt_meta = load_quantum_baton_checkpoint_polymorphic(
        spec.checkpoint_path,
        device=device,
        compile_backbone=is_cuda,
        compile_epilogue=is_cuda,
    )
    seq_len = int(ckpt_meta.get("seq_len", 1024))
    adapter.micro_batch_size = max(1, int(runtime.micro_batch_size))
    adapter.warmup_steps = 0
    adapter.lr_scale = 1.0

    n_xray_seq = max(1, W85_XRAY_VAL_TOKENS // max(1, seq_len))
    span_xray = n_xray_seq * seq_len
    raw_xray = load_fineweb_token_slice("fineweb_val_000000.bin", num_tokens=span_xray + 1)
    x_xray = raw_xray[:span_xray].view(n_xray_seq, seq_len)
    y_xray = raw_xray[1 : span_xray + 1].view(n_xray_seq, seq_len)
    decile_map = build_empirical_zipf_decile_map(device=device)
    eval_mb = max(2, min(16, int(runtime.micro_batch_size)))

    init_ce, init_top1 = eval_polymorphic_xray_ce_and_top1(
        adapter, x_xray, y_xray, micro_batch=eval_mb
    )
    b_pred = predict_loss_adaptive_b_simple(init_ce)
    lr_rec = compute_mccandlish_large_batch_lr_scale(
        batch_tokens=int(spec.batch_tokens),
        ref_batch_tokens=W81_REF_BATCH_TOKENS,
        b_crit_tokens=b_pred,
    )
    rec_muon_mom = float(lr_rec["recommended_muon_momentum"])
    for opt in adapter.optimizers:
        for pg in opt.param_groups:
            if "momentum" in pg:
                pg["momentum"] = rec_muon_mom

    parent_results: dict[str, Any] | None = None
    if spec.parent_results_path is not None and spec.parent_results_path.exists():
        parent_results = json.loads(spec.parent_results_path.read_text(encoding="utf-8"))

    streamer = Fixed128StreamCounterfactualStreamer(
        shard_paths=shard_paths,
        packing_mode="bos_aligned_100pct",
        max_streams=W85_DEFAULT_STREAM_COUNT,
    )
    offset_info = advance_streamer_to_parent_offset(
        streamer=streamer,
        start_tokens=int(spec.start_tokens),
        seq_len=seq_len,
        parent_results=parent_results,
    )

    bsz = max(1, int(spec.batch_tokens) // max(1, seq_len))
    step_tokens = bsz * seq_len
    branch_budget = max(step_tokens, int(spec.target_tokens) - int(spec.start_tokens))
    total_branch_steps = max(1, math.ceil(float(branch_budget) / float(step_tokens)))
    parent_step_base = int(offset_info["parent_step_at_branch"])
    total_global_steps = parent_step_base + total_branch_steps

    active_bd = count_active_dense_and_sparse_params(model)
    parent_key = str(ckpt_meta.get("run_key", spec.checkpoint_path.stem))
    logger = ColabMirroredExperimentLogger(
        ExperimentIntentSpec(
            run_key=spec.run_key,
            wave_id="W85",
            plan_id="EXPERIMENT_PLAN_106",
            task_domain="fineweb_speedrun",
            hypothesis_intent=(
                f"Wave 85 branched 600M->900M early-cooldown counterfactual from {parent_key} "
                f"(B={spec.batch_tokens // 1024}K, lr_mult={spec.start_lr_mult:.2f}->{spec.end_lr_floor:.2f}) "
                f"testing <3.28 16K noise floor and Official 10.49M Shard-0 gain."
            ),
            architecture_summary=(
                f"{adapter.label} [Branched @ {spec.start_tokens / 1e6:.1f}M SlowEMA] "
                f"({active_bd.total_params_m:.2f}M total, {active_bd.active_dense_params_m:.2f}M active dense)"
            ),
            hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
            arch_family=f"wave85_branched_cooldown_{ckpt_meta.get('model_class', 'baton').lower()}",
            batch_size=bsz,
            seq_len=seq_len,
            total_steps=total_global_steps,
            target_tokens_M=round(float(spec.target_tokens) / 1.0e6, 3),
            params_M=active_bd.total_params_m,
            active_dense_params_M=active_bd.active_dense_params_m,
            embed_dim=int(ckpt_meta.get("real_dim", 1024)),
            num_layers=int(ckpt_meta.get("num_layers", 8)),
            schedule=(
                f"branched_600m_precond{runtime.precond_steps}_ramp{runtime.ramp_steps}"
                f"_wsd_lr{spec.start_lr_mult:.2f}_to_{spec.end_lr_floor:.2f}_soup"
            ),
        ),
        out_json_path=out_json_path,
    )

    seeded_prefix_count = seed_parent_trajectory_prefix(
        logger=logger,
        parent_results=parent_results,
        start_tokens=int(spec.start_tokens),
        target_tokens=int(spec.target_tokens),
    )

    start_m = float(spec.start_tokens) / 1.0e6
    target_m = max(1.0e-6, float(spec.target_tokens) / 1.0e6)
    logger.log_eval(
        step=parent_step_base,
        metrics={
            "tokens_M": round(start_m, 3),
            "tau_progress": round(start_m / target_m, 4),
            "val_ce": round(init_ce, 5),
            "top1_acc": round(init_top1 * 100.0, 2),
            "hot_val_ce": round(init_ce, 5),
            "slow_ema_val_ce": round(init_ce, 5),
        },
    )

    precond_diff = precondition_optimizers_zero_shock(
        adapter=adapter,
        streamer=streamer,
        precond_steps=int(runtime.precond_steps),
        batch_seqs=bsz,
        seq_len=seq_len,
    )
    print(
        f"  [W85 Precondition] Completed {runtime.precond_steps} zero-LR steps "
        f"(max_weight_diff={precond_diff:.2e}, muon_mom={rec_muon_mom:.4f}, "
        f"cursor_mode={offset_info['mode']})",
        flush=True,
    )

    anchor_states: list[tuple[str, dict[str, Tensor]]] = [
        ("anchor_600m_slowema", {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    ]
    ema_tracker = PolymorphicZeroAllocEMATracker(model, shadow_dtype=torch.float32)

    consumed_tokens = int(spec.start_tokens)
    next_eval_tokens = consumed_tokens + max(step_tokens, int(runtime.eval_interval_tokens))
    midpoint_saved = False
    checkpoints: list[dict[str, Any]] = [
        {
            "global_step": parent_step_base,
            "local_step": 0,
            "tokens_M": round(start_m, 3),
            "lr_mult": round(spec.start_lr_mult, 4),
            "hot_val_ce": round(init_ce, 5),
            "slow_ema_val_ce": round(init_ce, 5),
            "top1_pct": round(init_top1 * 100.0, 2),
        }
    ]

    t_train_start = time.perf_counter()
    t_win = t_train_start
    win_tokens = 0
    steady_tokens = 0
    steady_sec = 0.0
    log_every = max(1, min(25, total_branch_steps // 20))

    for local_step in range(1, total_branch_steps + 1):
        global_step = parent_step_base + local_step
        cur_lr_mult = compute_branched_wsd_lr_multiplier(
            local_step=local_step,
            total_branch_steps=total_branch_steps,
            ramp_steps=runtime.ramp_steps,
            start_lr_mult=spec.start_lr_mult,
            end_lr_floor=spec.end_lr_floor,
        )
        adapter.lr_scale = 1.0
        adapter.dynamic_batch_lr_scale = cur_lr_mult
        adapter.warmup_steps = 0

        t_s0 = time.perf_counter()
        xb, yb, _ = streamer.sample_sequential_batch(
            runtime.precond_steps + local_step, bsz, seq_len, device
        )
        tr_loss, _ = adapter.train_step_at_tau(
            xb, yb, step=1000 + local_step, tau_progress=0.10
        )
        dt_step = time.perf_counter() - t_s0

        consumed_tokens += step_tokens
        win_tokens += step_tokens
        if local_step > 2:
            steady_tokens += step_tokens
            steady_sec += dt_step
        ema_tracker.update(step_tokens=step_tokens, in_quench=True)

        if local_step % log_every == 0 or local_step == 1 or local_step == total_branch_steps:
            now_t = time.perf_counter()
            tps = float(win_tokens) / max(1.0e-6, now_t - t_win)
            logger.log_step(
                step=global_step,
                train_ce=tr_loss,
                tok_per_s=tps,
                lr_mult=cur_lr_mult,
                consumed_tokens=consumed_tokens,
            )
            t_win = now_t
            win_tokens = 0

        if (not midpoint_saved) and consumed_tokens >= W85_BRANCH_MIDPOINT_TOKENS:
            bk_mid = ema_tracker.copy_shadow_into_model("slow")
            try:
                anchor_states.append(
                    (
                        "anchor_750m_slowema",
                        {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    )
                )
            finally:
                ema_tracker.restore_hot_weights(bk_mid)
            midpoint_saved = True

        if consumed_tokens >= next_eval_tokens or local_step == total_branch_steps:
            snap = ema_tracker.evaluate_hot_fast_slow(
                adapter, x_xray, y_xray, micro_batch=eval_mb
            )
            best_is_slow = snap["slow_ema_val_ce"] <= snap["hot_val_ce"]
            rep_ce = snap["slow_ema_val_ce"] if best_is_slow else snap["hot_val_ce"]
            rep_top1 = (
                snap["slow_ema_top1_acc"] if best_is_slow else snap["hot_top1_acc"]
            ) * 100.0
            cur_tps = (
                float(steady_tokens) / max(1.0e-6, steady_sec)
                if steady_sec > 0.0
                else float(step_tokens) / max(1.0e-6, dt_step)
            )
            tok_m_now = float(consumed_tokens) / 1.0e6
            logger.log_eval(
                step=global_step,
                metrics={
                    "tokens_M": round(tok_m_now, 3),
                    "tau_progress": round(min(1.0, tok_m_now / target_m), 4),
                    "val_ce": rep_ce,
                    "top1_acc": round(rep_top1, 2),
                    "tok_per_s": round(cur_tps, 1),
                    "hot_val_ce": snap["hot_val_ce"],
                    "fast_ema_val_ce": snap["fast_ema_val_ce"],
                    "slow_ema_val_ce": snap["slow_ema_val_ce"],
                },
            )
            checkpoints.append(
                {
                    "global_step": global_step,
                    "local_step": local_step,
                    "tokens_M": round(tok_m_now, 3),
                    "lr_mult": round(cur_lr_mult, 5),
                    "train_ce": round(tr_loss, 5),
                    **snap,
                }
            )
            next_eval_tokens += max(step_tokens, int(runtime.eval_interval_tokens))
            t_win = time.perf_counter()
            win_tokens = 0

    train_wall_s = time.perf_counter() - t_train_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if is_cuda else 0.0
    )

    final_snap = checkpoints[-1]
    selected_weights: Literal["hot", "fast_ema", "slow_ema"] = "hot"
    final_single_xray_ce = float(final_snap["hot_val_ce"])
    if float(final_snap.get("slow_ema_val_ce", 99.0)) <= final_single_xray_ce:
        ema_tracker.copy_shadow_into_model("slow")
        selected_weights = "slow_ema"
        final_single_xray_ce = float(final_snap["slow_ema_val_ce"])
    elif float(final_snap.get("fast_ema_val_ce", 99.0)) < final_single_xray_ce:
        ema_tracker.copy_shadow_into_model("fast")
        selected_weights = "fast_ema"
        final_single_xray_ce = float(final_snap["fast_ema_val_ce"])

    sd_final = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    del ema_tracker
    for opt in adapter.optimizers:
        opt.state.clear()
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()

    off_single = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=int(runtime.shard0_val_tokens),
        batch_size=eval_mb,
        seq_len=seq_len,
    )
    off_best = off_single
    best_xray_overall = final_single_xray_ce
    xray_soup_ce: float | None = None
    soup_report: dict[str, Any] = {"status": "disabled"}

    if runtime.enable_soup and anchor_states:
        soup_report, best_soup_sd = certify_branched_trajectory_soup(
            adapter=adapter,
            anchor_states=anchor_states,
            sd_final=sd_final,
            x_xray=x_xray,
            y_xray=y_xray,
            shard0_path=shard0_path,
            shard0_val_tokens=int(runtime.shard0_val_tokens),
            seq_len=seq_len,
        )
        if soup_report.get("best_soup_xray_val_ce") is not None:
            xray_soup_ce = float(soup_report["best_soup_xray_val_ce"])
            best_xray_overall = min(best_xray_overall, xray_soup_ce)
        if best_soup_sd is not None and "official_10m_shard0_soup" in soup_report:
            soup_off = soup_report["official_10m_shard0_soup"]
            if float(soup_off["official_shard0_val_ce"]) < float(off_single["official_shard0_val_ce"]):
                off_best = soup_off
                sd_final = best_soup_sd
                model.load_state_dict(sd_final, strict=True)
                print(
                    f"  *** [W85 TRAJECTORY SOUP CERTIFIED] Official Shard-0 Val CE improved "
                    f"{off_single['official_shard0_val_ce']:.5f} -> "
                    f"{off_best['official_shard0_val_ce']:.5f} (16K soup={xray_soup_ce:.5f})! ***",
                    flush=True,
                )

    save_root = runtime.save_dir if runtime.save_dir is not None else DEFAULT_W85_CKPT_DIR
    save_root.mkdir(parents=True, exist_ok=True)
    certified_ckpt_path = save_root / f"{spec.run_key}_certified_final.pt"
    torch.save(
        {
            "run_key": spec.run_key,
            "parent_checkpoint": str(spec.checkpoint_path),
            "variant": ckpt_meta.get("variant", "w82_s4_d512_8l_t1024"),
            "precision_mode": ckpt_meta.get("precision_mode", "bf16_padded"),
            "rms_matched_schur": ckpt_meta.get("rms_matched_schur", True),
            "w83b_arch_spec": ckpt_meta.get("w83b_arch_spec"),
            "complex_dim": ckpt_meta.get("complex_dim", 512),
            "num_layers": ckpt_meta.get("num_layers", 8),
            "seq_len": seq_len,
            "tokens_consumed": consumed_tokens,
            "official_10m_shard0_t1024": off_best,
            "model_state_dict": sd_final,
        },
        certified_ckpt_path,
    )

    xray_stratified = compute_stratified_nat_gap_xray(
        adapter, x_xray, y_xray, decile_map, ref_profile=None, micro_batch=eval_mb
    )
    asymptote = fit_early_powerlaw_asymptote(
        [float(c["tokens_M"]) for c in checkpoints if float(c["tokens_M"]) > 0.0],
        [float(c["slow_ema_val_ce"]) for c in checkpoints if float(c["tokens_M"]) > 0.0],
    )
    avg_tps = (
        float(steady_tokens) / max(1.0e-6, steady_sec)
        if steady_sec > 0.0
        else float(consumed_tokens - int(spec.start_tokens)) / max(1.0e-6, train_wall_s)
    )
    final_global_step = parent_step_base + total_branch_steps

    logger.log_official_shard0(
        step=final_global_step,
        metrics={
            "tokens_M": round(float(consumed_tokens) / 1.0e6, 3),
            "compute_tflops": compute_active_dense_tflops(
                active_bd.active_dense_params_m, float(consumed_tokens) / 1.0e6
            ),
            "tau_progress": 1.0,
            "val_ce": off_best["official_shard0_val_ce"],
            "val_ppl": off_best["official_shard0_val_ppl"],
            "top1_acc": off_best["official_shard0_top1_pct"],
            "tok_per_s": round(avg_tps, 1),
        },
    )

    extra_summary: dict[str, Any] = {
        "best_val_ce": round(best_xray_overall, 4),
        "xray_soup_val_ce": round(xray_soup_ce, 4) if xray_soup_ce is not None else None,
        "parent_run_key": parent_key,
        "branch_start_tokens": int(spec.start_tokens),
        "branch_batch_tokens": int(spec.batch_tokens),
        "branch_start_lr_mult": float(spec.start_lr_mult),
        "branch_end_lr_floor": float(spec.end_lr_floor),
        "precond_max_abs_weight_diff": precond_diff,
        "selected_final_weights": selected_weights,
        "official_10m_shard0_single": off_single,
        "official_10m_shard0_best": off_best,
        "trajectory_soup": soup_report,
        "stratified_xray": xray_stratified,
        "powerlaw_asymptote": asymptote,
        "cursor_offset_info": offset_info,
        "seeded_parent_evals": seeded_prefix_count,
        "certified_checkpoint_path": str(certified_ckpt_path),
    }
    logger.inner.finalize(extra_summary=extra_summary)
    logger._mirror_results_json()

    return {
        "status": "ok",
        "completed": True,
        "run_key": spec.run_key,
        "active_dense_params_M": active_bd.active_dense_params_m,
        "total_params_M": active_bd.total_params_m,
        "initial_600m_xray_val_ce": round(init_ce, 5),
        "final_single_xray_val_ce": round(final_single_xray_ce, 5),
        "best_xray_val_ce": round(best_xray_overall, 5),
        "xray_soup_val_ce": round(xray_soup_ce, 5) if xray_soup_ce is not None else None,
        "official_10m_val_ce": float(off_best["official_shard0_val_ce"]),
        "official_10m_single_val_ce": float(off_single["official_shard0_val_ce"]),
        "precond_max_abs_weight_diff": precond_diff,
        "steps_executed": total_branch_steps,
        "tokens_consumed": consumed_tokens,
        "avg_tok_per_s": round(avg_tps, 1),
        "wall_min": round(train_wall_s / 60.0, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        **extra_summary,
        "checkpoints": checkpoints,
    }


__all__ = [
    "DEFAULT_W85_CKPT_DIR",
    "Fixed128StreamCounterfactualStreamer",
    "PolymorphicZeroAllocEMATracker",
    "W85_BRANCH_DEFAULT_START_TOKENS",
    "W85_BRANCH_DEFAULT_TARGET_TOKENS",
    "W85_BRANCH_MIDPOINT_TOKENS",
    "W85_BRANCH_MIN_LR_FLOOR",
    "W85_BRANCH_PRECOND_STEPS",
    "W85_BRANCH_RAMP_INIT_FRAC",
    "W85_BRANCH_RAMP_STEPS",
    "W85_BRANCH_START_LR_MULT_128K",
    "W85_BRANCH_START_LR_MULT_256K",
    "W85_DEFAULT_STREAM_COUNT",
    "W85_XRAY_VAL_TOKENS",
    "Wave85BranchedCooldownSpec",
    "Wave85BranchedRuntimeSpec",
    "advance_streamer_to_parent_offset",
    "certify_branched_trajectory_soup",
    "compute_branched_wsd_lr_multiplier",
    "eval_polymorphic_xray_ce_and_top1",
    "run_wave85_branched_cooldown_counterfactual",
    "seed_parent_trajectory_prefix",
]
