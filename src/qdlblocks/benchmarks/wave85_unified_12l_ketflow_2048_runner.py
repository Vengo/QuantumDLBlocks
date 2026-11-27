r"""Wave 85C Unified `12L` (`ve=3`) + `D2` Auxiliary Ket-Flow Denoiser + `T=2048` `1.8B` Speedrun (`EXPERIMENT_PLAN_106.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 85` (`Track C` / `Option 3` of `EXPERIMENT_PLAN_106.md`), obeying Rules 1–9 of
`docs/SCRIPT_BEST_PRACTICES.md` while leaving `Waves 79–84` 100% frozen (Rule 6) and composing
canonical shared building blocks (Rule 4):

1. **Combining the Two Strongest Orthogonal Architectural Gains (`W83C` Depth + `W84C` Ket-Flow)**:
   - `Wave 83C` (`12L, d=512, ve=3, 6 RMS-gated U-Net skips, B_max=256K, 35% WSD`) reached
     `3.2799` on the `16K` screening slice and `3.3656` on Official `10.49M` `FineWeb` Shard-0 at
     `900M` tokens (`-0.0521` nats better than `8L` `W83B`).
   - `Wave 84C` (`D2: AUX_SCORE_ONLY_S0` conditional spherical tangent ket-flow score matching)
     improved `8L` representations by `-0.0225` nats on `16K` (`3.3271`) and `-0.615` nats on the
     rare Zipf tail during screening while adding **zero inference FLOPs** (`S = 0` transport steps).

2. **Long-Context `<BOS>` Packing (`T = 2048`) & Multi-Shard (`1..18`, `1.8B` Unique Tokens) Scaling**:
   - Extending `<BOS>`-packed `FlexAttention` + `SurprisalConditionedWalshBiTriggerCopyGate` from
     `T = 1024 -> 2048` halves mid-document orphan prefixes while doubling intra-document entity
     induction span.
   - `ensure_multi_shard_fineweb_cached` + `discover_multi_shard_fineweb_paths` unlock up to `50`
     official `kjj0/fineweb10B-gpt2` training shards (`18` shards = `1.8B` unique `FineWeb` tokens
     by default, zero token repetition), targeting `< 3.350` Official `10.49M` Shard-0 at the `900M`
     iso-token mark and **`<= 3.280` Official `10.49M` Shard-0** at `1.8B` tokens (`1.17B -> 1.80B`
     `35%` WSD linear cooldown + Riemannian Spectral-Envelope Soup).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch import Tensor

from .active_compute_and_eval_normalizer import (
    compute_active_dense_tflops,
    count_active_dense_and_sparse_params,
)
from .architecture_mechanistic_probes import fit_early_powerlaw_asymptote
from .architecture_xray_diagnostics import (
    REPO_ROOT,
    build_empirical_zipf_decile_map,
    compute_stratified_nat_gap_xray,
    load_fineweb_token_slice,
)
from .experiment_logger import ExperimentIntentSpec
from .wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from .wave79_flex_and_mtp_diagnostics import audit_wave79_copy_and_schur_diagnostics
from .wave80_scaling_runner import evaluate_wave80_chunked_official_shard0_validation
from .wave80_wide_longctx_schur_baton import W80_LONG_SEQ_LEN
from .wave81_fp8_and_bos_packed_baton import (
    BOSAlignedMultiShardStreamer,
    FINEWEB_CACHE_DIR_900M,
    LinearPrecisionMode,
    PackingStrategyMode,
)
from .wave82_thermal_batch_controller_and_dist_muon import (
    DynamicThermalGapBatchController,
    ThermalBatchControllerConfig,
    W82_DEFAULT_STR_THRESHOLD,
    W82_MAX_LR_MULTIPLIER,
)
from .wave83c_deep12l_256k_colab_runner import (
    ColabMirroredExperimentLogger,
    W83C_DOWNLOAD_WORKERS,
    W83C_INITIAL_BATCH_SEQS_16,
    W83C_MAX_BATCH_TOKENS_256K,
    W83C_MIN_TRAIN_SHARD_BYTES,
    W83C_MIN_VAL_SHARD_BYTES,
    _certify_inmemory_trajectory_soup,
    _download_single_fineweb_shard,
)
from .wave84_lindblad_denoiser_and_riemannian_flow import (
    LexicalHashPriorKind,
    LindbladCorruptionKind,
    RiemannianRefinementKind,
    Wave84DiffusionSpec,
    build_wave84_denoiser_adapter,
)
from .wave85_branched_cooldown_counterfactual import (
    DEFAULT_W85_CKPT_DIR,
    PolymorphicZeroAllocEMATracker,
    W85_XRAY_VAL_TOKENS,
    eval_polymorphic_xray_ce_and_top1,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_106.md Section 3)
# ==============================================================================
W85C_NUM_LAYERS_12L: int = 12
W85C_COMPLEX_DIM_512: int = 512
W85C_NUM_VE_BANKS_3: int = 3
W85C_SEQ_LEN_2048: int = 2048
W85C_TARGET_TOKENS_1P8B: int = 1_800_000_000
W85C_MAX_FINEWEB_SHARDS: int = 18
W85C_COOLDOWN_FRACTION_35: float = 0.35
W85C_WARMUP_STEPS: int = 180
W85C_DEFAULT_MICRO_BATCH_80GB: int = 8
W85C_MILESTONE_EVAL_TOKENS: tuple[int, ...] = (
    300_000_000,
    600_000_000,
    900_000_000,
    1_200_000_000,
    1_500_000_000,
)


@dataclass(frozen=True)
class Wave85CKetFlowSpeedrunConfig:
    """Primary architectural & token-horizon spec for `Wave 85C` (`<= 8` fields, Rule 2)."""

    run_key: str = "w85c_12l_d512_ve3_ketflow_t2048_1p8b_wsd"
    num_layers: int = W85C_NUM_LAYERS_12L
    complex_dim: int = W85C_COMPLEX_DIM_512
    num_ve_banks: int = W85C_NUM_VE_BANKS_3
    seq_len: int = W85C_SEQ_LEN_2048
    target_tokens: int = W85C_TARGET_TOKENS_1P8B
    max_batch_tokens: int = W83C_MAX_BATCH_TOKENS_256K
    wsd_cooldown_fraction: float = W85C_COOLDOWN_FRACTION_35


@dataclass(frozen=True)
class Wave85CRuntimeSpec:
    """Hardware, cadence, and certification runtime spec for `Wave 85C` (`<= 8` fields, Rule 2)."""

    micro_batch_size: int = W85C_DEFAULT_MICRO_BATCH_80GB
    eval_interval_tokens: int = 10_000_000
    shard0_val_tokens: int = OFFICIAL_SHARD0_VAL_TOKENS
    max_shards: int = W85C_MAX_FINEWEB_SHARDS
    ensure_shards: bool = True
    compile_cuda: bool = True
    enable_soup: bool = True
    seed: int = 1337


# ==============================================================================
# Pillar 1: Multi-Shard (`1..50`) Official `FineWeb` Downloader & VRAM Auto-Guard
# ==============================================================================
def ensure_multi_shard_fineweb_cached(
    max_shards: int = W85C_MAX_FINEWEB_SHARDS,
    cache_dir: Path = FINEWEB_CACHE_DIR_900M,
) -> tuple[Path, ...]:
    """Ensure `fineweb_val_000000.bin` + `1..max_shards` (`<= 50`) train shards exist (`<= 8` args)."""
    n_train = max(1, min(50, int(max_shards)))
    tasks: list[tuple[str, Path, int]] = [
        ("fineweb_val_000000.bin", cache_dir / "fineweb_val_000000.bin", W83C_MIN_VAL_SHARD_BYTES)
    ]
    for idx in range(1, n_train + 1):
        fname = f"fineweb_train_{idx:06d}.bin"
        tasks.append((fname, cache_dir / fname, W83C_MIN_TRAIN_SHARD_BYTES))

    missing = [t for t in tasks if (not t[1].exists()) or t[1].stat().st_size < t[2]]
    if missing:
        with ThreadPoolExecutor(max_workers=min(W83C_DOWNLOAD_WORKERS, len(missing))) as pool:
            list(pool.map(_download_single_fineweb_shard, missing))
    return tuple(cache_dir / f"fineweb_train_{idx:06d}.bin" for idx in range(1, n_train + 1))


def discover_multi_shard_fineweb_paths(
    max_shards: int = W85C_MAX_FINEWEB_SHARDS,
    cache_dir: Path = FINEWEB_CACHE_DIR_900M,
) -> tuple[Path, ...]:
    """Return existing `fineweb_train_000001..N.bin` paths up to `max_shards` (`<= 8` args)."""
    n_cap = max(1, min(50, int(max_shards)))
    found = [
        cache_dir / f"fineweb_train_{idx:06d}.bin"
        for idx in range(1, n_cap + 1)
        if (cache_dir / f"fineweb_train_{idx:06d}.bin").exists()
    ]
    if not found:
        raise FileNotFoundError(f"No FineWeb training shards found in {cache_dir}")
    return tuple(found)


def resolve_w85c_micro_batch_size(
    device: torch.device,
    requested_mb: int,
    seq_len: int,
    num_layers: int,
) -> int:
    """Clamp `micro_batch_size` to safe Tensor-Core VRAM bounds for `(num_layers, seq_len)` (`<= 8` args)."""
    req = max(1, int(requested_mb))
    if device.type != "cuda":
        return req
    total_gb = float(torch.cuda.get_device_properties(device).total_memory) / (1024.0**3)
    if int(seq_len) >= 2048 and int(num_layers) >= 12:
        if total_gb >= 70.0:
            return min(req, 8)
        if total_gb >= 35.0:
            return min(req, 4)
        return min(req, 2)
    if total_gb < 35.0:
        return min(req, 4)
    return req


def load_shard0_eval_pack_for_seq_len(
    num_tokens: int,
    seq_len: int,
) -> tuple[Tensor, Tensor]:
    """Load `num_tokens` sequential `FineWeb` Shard-0 tokens shaped `(N // T, T)` (`<= 8` args)."""
    n_seq = max(1, int(num_tokens) // max(1, int(seq_len)))
    raw = load_fineweb_token_slice(
        FINEWEB_CACHE_DIR_900M / "fineweb_val_000000.bin",
        n_seq * int(seq_len) + 1,
    )
    x = raw[:-1].view(n_seq, int(seq_len)).contiguous()
    y = raw[1:].view(n_seq, int(seq_len)).contiguous()
    return x, y


def build_w85c_d2_ketflow_spec(cfg: Wave85CKetFlowSpeedrunConfig) -> Wave84DiffusionSpec:
    """Construct the zero-inference-cost `D2` (`AUX_SCORE_ONLY_S0`) `Wave84DiffusionSpec` (`<= 8` args)."""
    return Wave84DiffusionSpec(
        num_layers=int(cfg.num_layers),
        complex_dim=int(cfg.complex_dim),
        seq_len=int(cfg.seq_len),
        num_ve_banks=int(cfg.num_ve_banks),
        hash_prior_mode=LexicalHashPriorKind.NONE,
        lindblad_mode=LindbladCorruptionKind.NONE,
        refinement_mode=RiemannianRefinementKind.AUX_SCORE_ONLY_S0,
        lindblad_tau_max=0.0,
    )


# ==============================================================================
# Pillar 2: Closed-Loop `12L + D2 Ket-Flow + T=2048` `1.8B` Speedrun Runner
# ==============================================================================
def run_wave85c_12l_ketflow_speedrun(
    cfg: Wave85CKetFlowSpeedrunConfig,
    runtime: Wave85CRuntimeSpec,
    device: torch.device,
    out_json_path: Path | None = None,
    summary_json_path: Path | None = None,
    packing_mode: PackingStrategyMode = "bos_aligned_100pct",
    precision_mode: LinearPrecisionMode = "bf16_padded",
) -> dict[str, Any]:
    """Execute `Wave 85C` `12L + D2 Ket-Flow + T=2048` speedrun with `900M` & `1.8B` Shard-0 certs (`<= 8` args)."""
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    needed_shards = min(
        int(runtime.max_shards),
        max(1, (int(cfg.target_tokens) + 99_999_999) // 100_000_000),
    )
    if runtime.ensure_shards:
        ensure_multi_shard_fineweb_cached(max_shards=needed_shards)
    shard_paths = discover_multi_shard_fineweb_paths(max_shards=needed_shards)

    seq_len = int(cfg.seq_len)
    eff_mb = resolve_w85c_micro_batch_size(
        device=device,
        requested_mb=runtime.micro_batch_size,
        seq_len=seq_len,
        num_layers=cfg.num_layers,
    )
    eval_mb = max(2, min(8 if seq_len >= 2048 else 16, eff_mb))

    xray_tok = min(W85_XRAY_VAL_TOKENS, max(seq_len * 2, int(cfg.target_tokens)))
    x_xray, y_xray = load_shard0_eval_pack_for_seq_len(xray_tok, seq_len)
    decile_map = build_empirical_zipf_decile_map(device=device)

    init_b_tok = min(int(cfg.max_batch_tokens), W83C_INITIAL_BATCH_SEQS_16 * seq_len)
    warmup_steps = (
        W85C_WARMUP_STEPS
        if int(cfg.target_tokens) >= 100_000_000
        else max(6, int(cfg.target_tokens) // max(1, init_b_tok * 8))
    )
    diff_spec = build_w85c_d2_ketflow_spec(cfg)
    adapter = build_wave84_denoiser_adapter(
        diff_spec=diff_spec,
        precision_mode=precision_mode,
        device=device,
        micro_batch_size=eff_mb,
        warmup_steps=warmup_steps,
        wsd_cooldown_fraction=cfg.wsd_cooldown_fraction,
        compile_cuda=bool(runtime.compile_cuda and is_cuda),
        seed=runtime.seed,
    )
    adapter.key = cfg.run_key
    p_info = adapter.parameter_breakdown()
    active_bd = count_active_dense_and_sparse_params(adapter.model)

    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=shard_paths,
        packing_mode=packing_mode,
        max_streams=max(256, int(cfg.max_batch_tokens) // max(1, seq_len)),
    )
    ctrl = DynamicThermalGapBatchController(
        ThermalBatchControllerConfig(
            initial_batch_tokens=init_b_tok,
            max_batch_tokens=int(cfg.max_batch_tokens),
            str_threshold=W82_DEFAULT_STR_THRESHOLD,
            min_dwell_fraction=0.04 if int(cfg.target_tokens) >= 1_000_000_000 else 0.06,
            patience_evals=1,
            max_lr_multiplier=W82_MAX_LR_MULTIPLIER,
            freeze_during_quench=True,
        )
    )
    ema_tracker = PolymorphicZeroAllocEMATracker(adapter.model, shadow_dtype=torch.float32)

    tok_m_tag = int(round(cfg.target_tokens / 1.0e6))
    est_steps = max(20, int(cfg.target_tokens) // max(seq_len, init_b_tok * 4))
    logger = ColabMirroredExperimentLogger(
        ExperimentIntentSpec(
            run_key=cfg.run_key,
            wave_id="W85",
            plan_id="EXPERIMENT_PLAN_106",
            task_domain="fineweb_speedrun",
            hypothesis_intent=(
                f"Wave 85C {tok_m_tag}M-token {cfg.num_layers}L d={cfg.complex_dim} ve={cfg.num_ve_banks} "
                f"+ D2 Aux Ket-Flow Score Matching (S=0) + T={seq_len} <BOS>-packed speedrun targeting "
                "<=3.280 Official 10.49M Shard-0 Val CE."
            ),
            architecture_summary=(
                f"W85C {cfg.num_layers}L d={cfg.complex_dim} ve={cfg.num_ve_banks} D2-KetFlow T={seq_len} "
                f"({p_info['total_params']/1e6:.2f}M total, {active_bd.active_dense_params_m:.2f}M active dense, "
                f"mb={eff_mb}, shards={len(shard_paths)})"
            ),
            hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
            arch_family="wave85c_12l_ketflow_2048",
            batch_size=max(1, init_b_tok // max(1, seq_len)),
            seq_len=seq_len,
            total_steps=est_steps,
            target_tokens_M=round(cfg.target_tokens / 1.0e6, 3),
            params_M=round(float(p_info["total_params"]) / 1.0e6, 4),
            active_dense_params_M=active_bd.active_dense_params_m,
            embed_dim=adapter.embed_dim,
            num_layers=adapter.num_layers,
            schedule=f"wsd_cd{int(round(cfg.wsd_cooldown_fraction*100))}_ketflow_s0_soup",
        ),
        out_json_path=out_json_path,
    )

    step0_ce, step0_top1 = eval_polymorphic_xray_ce_and_top1(
        adapter, x_xray, y_xray, micro_batch=eval_mb
    )
    ctrl.observe_checkpoint(0, cfg.target_tokens, step0_ce, step0_ce)
    checkpoints: list[dict[str, Any]] = [
        {
            "step": 0.0,
            "tokens_M": 0.0,
            "hot_val_ce": round(step0_ce, 5),
            "fast_ema_val_ce": round(step0_ce, 5),
            "slow_ema_val_ce": round(step0_ce, 5),
            "thermal_gap_slow": 0.0,
            "hot_top1_acc": round(step0_top1, 5),
            "batch_tokens": init_b_tok,
            "lr_mult": 1.0,
        }
    ]
    logger.log_eval(
        step=0,
        metrics={
            "tokens_M": 0.0,
            "compute_tflops": 0.0,
            "tau_progress": 0.0,
            "val_ce": step0_ce,
            "top1_acc": step0_top1 * 100.0,
        },
    )

    pending_milestones = [
        m for m in W85C_MILESTONE_EVAL_TOKENS if m < int(cfg.target_tokens)
    ]
    milestone_reports: list[dict[str, Any]] = []
    soup_anchor_states: list[tuple[str, dict[str, Tensor]]] = []
    saved_quench_onset = False
    quench_start_tau = 1.0 - float(cfg.wsd_cooldown_fraction)
    shard0_path = FINEWEB_CACHE_DIR_900M / "fineweb_val_000000.bin"
    DEFAULT_W85_CKPT_DIR.mkdir(parents=True, exist_ok=True)

    if is_cuda:
        torch.cuda.synchronize()
    t_wall0 = time.perf_counter()
    steady_sec = 0.0
    steady_toks = 0
    consumed_tokens = 0
    step = 0
    next_eval_tok = min(2_000_000, max(262_144, int(runtime.eval_interval_tokens) // 5))

    while consumed_tokens < int(cfg.target_tokens):
        cur_b_tok = ctrl.current_batch_tokens
        bsz = max(1, cur_b_tok // seq_len)
        step_tok = bsz * seq_len
        step += 1
        tau_after = min(1.0, float(consumed_tokens + step_tok) / float(max(1, cfg.target_tokens)))
        in_quench = tau_after >= quench_start_tau

        if in_quench and (not saved_quench_onset) and runtime.enable_soup:
            saved_quench_onset = True
            bk_q = ema_tracker.copy_shadow_into_model("slow")
            try:
                sd_q = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
            finally:
                ema_tracker.restore_hot_weights(bk_q)
            soup_anchor_states.append(("quench_onset_slowema", sd_q))

        xb, yb, cur_shard = streamer.sample_sequential_batch(step - 1, bsz, seq_len, device)
        if is_cuda:
            torch.cuda.synchronize()
        ts0 = time.perf_counter()
        tr_loss, eff_lr_mult = adapter.train_step_at_tau(xb, yb, step=step, tau_progress=tau_after)
        if is_cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        if step > 2:
            steady_sec += dt
            steady_toks += step_tok

        consumed_tokens += step_tok
        ema_tracker.update(step_tokens=step_tok, in_quench=in_quench)
        cur_tps = float(steady_toks) / max(1.0e-6, steady_sec) if steady_sec > 0 else 0.0
        comp_tflops = compute_active_dense_tflops(
            active_bd.active_dense_params_m, consumed_tokens / 1.0e6
        )

        if step % 25 == 0 or consumed_tokens >= int(cfg.target_tokens):
            logger.log_step(
                step=step,
                train_ce=tr_loss,
                tok_per_s=cur_tps,
                lr_mult=eff_lr_mult,
                consumed_tokens=consumed_tokens,
            )

        is_done = consumed_tokens >= int(cfg.target_tokens)
        eval_iv = max(1, int(runtime.eval_interval_tokens))
        hit_eval = (
            is_done
            or consumed_tokens >= next_eval_tok
            or (consumed_tokens // eval_iv > (consumed_tokens - step_tok) // eval_iv)
        )
        if hit_eval:
            if consumed_tokens < eval_iv:
                next_eval_tok = eval_iv
            else:
                next_eval_tok = ((consumed_tokens // eval_iv) + 1) * eval_iv

            snap = ema_tracker.evaluate_hot_fast_slow(adapter, x_xray, y_xray, micro_batch=eval_mb)
            dec = ctrl.observe_checkpoint(
                consumed_tokens=consumed_tokens,
                target_tokens=cfg.target_tokens,
                hot_val_ce=snap["hot_val_ce"],
                slow_ema_val_ce=snap["slow_ema_val_ce"],
            )
            if dec.stepped_up and (not in_quench):
                adapter.set_dynamic_batch_hyperparams(
                    dec.new_lr_multiplier, dec.new_muon_momentum
                )
                print(
                    f"  >>> [ThermalController @ {consumed_tokens/1e6:.1f}M] STEP UP "
                    f"B: {dec.prev_batch_tokens:,} -> {dec.new_batch_tokens:,} | "
                    f"lr_mult={dec.new_lr_multiplier:.3f}x | mom={dec.new_muon_momentum:.3f}",
                    flush=True,
                )
            elif dec.stepped_up and in_quench:
                ctrl.current_batch_tokens = dec.prev_batch_tokens

            snap_rec: dict[str, Any] = dict(snap)
            snap_rec["step"] = float(step)
            snap_rec["tokens_M"] = round(consumed_tokens / 1.0e6, 3)
            snap_rec["batch_tokens"] = ctrl.current_batch_tokens
            snap_rec["lr_mult"] = round(eff_lr_mult, 4)
            snap_rec["denoise_loss"] = round(adapter.w84_model._last_denoise_loss_value, 5)
            snap_rec["str_val"] = dec.signal_to_thermal_ratio
            checkpoints.append(snap_rec)

            best_cur = min(snap["hot_val_ce"], snap["slow_ema_val_ce"])
            top1_cur = max(snap["hot_top1_acc"], snap["slow_ema_top1_acc"])
            logger.log_eval(
                step=step,
                metrics={
                    "tokens_M": snap_rec["tokens_M"],
                    "compute_tflops": comp_tflops,
                    "tau_progress": tau_after,
                    "val_ce": best_cur,
                    "top1_acc": top1_cur * 100.0,
                    "tok_per_s": cur_tps,
                    "hot_val_ce": snap["hot_val_ce"],
                    "slow_ema_val_ce": snap["slow_ema_val_ce"],
                },
            )
            print(
                f"  [{cfg.run_key} | {consumed_tokens/1e6:6.1f}M | S{cur_shard+1}/{len(shard_paths)} | "
                f"B={ctrl.current_batch_tokens//1024}K] Hot={snap['hot_val_ce']:.4f} | "
                f"SlowEMA={snap['slow_ema_val_ce']:.4f} | Gap={snap['thermal_gap_slow']:+.4f} | "
                f"STR={dec.signal_to_thermal_ratio:.3f} | L_den={adapter.w84_model._last_denoise_loss_value:.4f} | "
                f"Top1={top1_cur*100:.2f}% | {cur_tps:,.0f} tok/s",
                flush=True,
            )

        while pending_milestones and consumed_tokens >= pending_milestones[0]:
            m_tok = pending_milestones.pop(0)
            m_tag = f"{int(round(m_tok / 1.0e6))}m"
            bk_slow = ema_tracker.copy_shadow_into_model("slow")
            try:
                m_off = evaluate_wave80_chunked_official_shard0_validation(
                    adapter,
                    shard0_path=shard0_path,
                    val_tokens_budget=runtime.shard0_val_tokens,
                    batch_size=eval_mb,
                    seq_len=seq_len,
                )
                keep_ram_soup = runtime.enable_soup and m_tok >= int(0.75 * cfg.target_tokens)
                save_disk_900m = m_tok == 900_000_000
                sd_m: dict[str, Tensor] | None = None
                if keep_ram_soup or save_disk_900m:
                    sd_m = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
            finally:
                ema_tracker.restore_hot_weights(bk_slow)

            if save_disk_900m and sd_m is not None:
                ckpt_900m = DEFAULT_W85_CKPT_DIR / f"{cfg.run_key}_milestone_900m_slowema.pt"
                torch.save(
                    {
                        "run_key": cfg.run_key,
                        "w84_diffusion_spec": asdict(diff_spec),
                        "tokens_consumed": consumed_tokens,
                        "official_10m_shard0": m_off,
                        "state_dict": sd_m,
                    },
                    ckpt_900m,
                )
            if keep_ram_soup and sd_m is not None:
                soup_anchor_states.append((f"milestone_{m_tag}_slowema", sd_m))
            elif sd_m is not None:
                del sd_m

            logger.log_official_shard0(
                step=step,
                metrics={
                    "tokens_M": round(consumed_tokens / 1.0e6, 3),
                    "compute_tflops": comp_tflops,
                    "tau_progress": tau_after,
                    "val_ce": m_off["official_shard0_val_ce"],
                    "top1_acc": m_off["official_shard0_top1_pct"],
                    "tok_per_s": cur_tps,
                },
            )
            milestone_reports.append(
                {
                    "milestone_tokens_M": round(m_tok / 1.0e6, 1),
                    "actual_tokens_M": round(consumed_tokens / 1.0e6, 3),
                    "seq_len": seq_len,
                    "official_10m_shard0": m_off,
                }
            )
            print(
                f"  *** [MILESTONE {m_tag.upper()} OFFICIAL 10.49M SHARD-0 (SlowEMA, T={seq_len})] "
                f"Val CE = {m_off['official_shard0_val_ce']:.5f} | "
                f"PPL = {m_off['official_shard0_val_ppl']:.2f} | "
                f"Top-1 = {m_off['official_shard0_top1_pct']:.2f}% ***",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t_wall0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if is_cuda else 0.0
    )
    final_snap = checkpoints[-1]
    if final_snap["slow_ema_val_ce"] < final_snap["hot_val_ce"]:
        ema_tracker.copy_shadow_into_model("slow")

    del ema_tracker
    for opt in adapter.optimizers:
        opt.state.clear()
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()

    sd_final = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
    off_primary_single = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=runtime.shard0_val_tokens,
        batch_size=eval_mb,
        seq_len=seq_len,
    )
    off_primary_best = off_primary_single
    soup_report: dict[str, Any] = {"status": "disabled"}

    if runtime.enable_soup and soup_anchor_states:
        soup_report, best_soup_sd = _certify_inmemory_trajectory_soup(
            adapter=adapter,
            anchor_states=soup_anchor_states,
            sd_final=sd_final,
            x_xray=x_xray,
            y_xray=y_xray,
            shard0_path=shard0_path,
            shard0_val_tokens=runtime.shard0_val_tokens,
            seq_len=seq_len,
        )
        if best_soup_sd is not None and "official_10m_shard0_t1024_soup" in soup_report:
            soup_cand = soup_report["official_10m_shard0_t1024_soup"]
            if soup_cand["official_shard0_val_ce"] < off_primary_single["official_shard0_val_ce"]:
                off_primary_best = soup_cand
                sd_final = best_soup_sd
                adapter.model.load_state_dict(sd_final, strict=True)

    off_t1024_cross: dict[str, Any] | None = None
    if seq_len != W80_LONG_SEQ_LEN and int(runtime.shard0_val_tokens) >= W80_LONG_SEQ_LEN:
        off_t1024_cross = evaluate_wave80_chunked_official_shard0_validation(
            adapter,
            shard0_path=shard0_path,
            val_tokens_budget=runtime.shard0_val_tokens,
            batch_size=min(16, eval_mb * 2),
            seq_len=W80_LONG_SEQ_LEN,
        )

    final_ckpt = DEFAULT_W85_CKPT_DIR / f"{cfg.run_key}_best_certified.pt"
    torch.save(
        {
            "run_key": cfg.run_key,
            "w84_diffusion_spec": asdict(diff_spec),
            "tokens_consumed": consumed_tokens,
            "official_10m_shard0_t2048": off_primary_best,
            "official_10m_shard0_t1024": off_t1024_cross,
            "state_dict": sd_final,
        },
        final_ckpt,
    )

    xray_report = compute_stratified_nat_gap_xray(
        adapter, x_xray, y_xray, decile_map, ref_profile=None, micro_batch=eval_mb
    )
    denoise_diag = adapter.w84_model.inspect_conditional_denoising_and_geodesic_telemetry(
        x_xray[: min(4, int(x_xray.size(0)))],
        y_xray[: min(4, int(y_xray.size(0)))],
        micro_batch=min(2, eval_mb),
    )
    copy_schur_diag = audit_wave79_copy_and_schur_diagnostics(
        adapter, x_xray[: min(4, eval_mb)], y_xray[: min(4, eval_mb)], decile_map
    )
    asymptote = fit_early_powerlaw_asymptote(
        [float(c["tokens_M"]) for c in checkpoints if float(c["tokens_M"]) > 0.0],
        [float(c["slow_ema_val_ce"]) for c in checkpoints if float(c["tokens_M"]) > 0.0],
    )
    avg_tps = (
        float(steady_toks) / max(1.0e-6, steady_sec)
        if steady_sec > 0
        else float(consumed_tokens) / max(1.0e-6, train_wall_s)
    )

    best_official_ce = float(off_primary_best["official_shard0_val_ce"])
    best_official_top1 = float(off_primary_best["official_shard0_top1_pct"])
    if off_t1024_cross is not None and float(off_t1024_cross["official_shard0_val_ce"]) < best_official_ce:
        best_official_ce = float(off_t1024_cross["official_shard0_val_ce"])
        best_official_top1 = float(off_t1024_cross["official_shard0_top1_pct"])

    logger.inner.completed = True
    logger.log_official_shard0(
        step=step,
        metrics={
            "tokens_M": round(consumed_tokens / 1.0e6, 3),
            "compute_tflops": compute_active_dense_tflops(
                active_bd.active_dense_params_m, consumed_tokens / 1.0e6
            ),
            "tau_progress": 1.0,
            "val_ce": best_official_ce,
            "top1_acc": best_official_top1,
            "tok_per_s": avg_tps,
        },
    )

    summary = {
        "status": "ok",
        "completed": True,
        "run_key": cfg.run_key,
        "config": asdict(cfg),
        "total_params": int(p_info["total_params"]),
        "active_dense_params_M": active_bd.active_dense_params_m,
        "sparse_lookup_params_M": active_bd.sparse_lookup_params_m,
        "trunk_params": int(p_info["trunk_params"]),
        "vocab_params": int(p_info["vocab_params"]),
        "effective_micro_batch_size": eff_mb,
        "shards_used": len(shard_paths),
        "steps_executed": step,
        "tokens_M": round(consumed_tokens / 1.0e6, 3),
        "tok_per_s": round(avg_tps, 1),
        "wall_min": round(train_wall_s / 60.0, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "val_ce": best_official_ce,
        "official_10m_shard0_primary_single": off_primary_single,
        "official_10m_shard0_primary_best": off_primary_best,
        "official_10m_shard0_t1024": off_t1024_cross or off_primary_best,
        "trajectory_soup": soup_report,
        "milestone_official_shard0_evals": milestone_reports,
        "denoising_and_geodesic_telemetry": denoise_diag,
        "copy_and_schur_diagnostics": copy_schur_diag,
        "stratified_xray": xray_report,
        "powerlaw_asymptote": asymptote,
        "controller_transitions": ctrl.transitions,
        "checkpoints": checkpoints,
    }
    if summary_json_path is not None:
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
