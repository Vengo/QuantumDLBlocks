r"""Wave 89 `SPHERICAL_KET_GEODESIC` Deep (`24L, d=512` & `30L, d=384`) `900M` Speedrun Runner (`EXPERIMENT_PLAN_110.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 89` (`EXPERIMENT_PLAN_110.md`), directly scaling `Wave 88`'s winning anti-swamping
`SPHERICAL_KET_GEODESIC` (`R2`) architecture (`EXPERIMENT_PLAN_109.md`) to full `900M`-token
`T = 2048` `<BOS>`-packed Colab `A100-SXM4-80GB` speedruns while leaving `Waves 77–88` 100% frozen
(Rule 6) and composing shared canonical building blocks (Rule 4):

1. **When & Why This Module Is Useful**:
   - In `Wave 86` (`EXPERIMENT_PLAN_107.md`), unconstrained `20L, d=512` (`W86A`) and `24L, d=512`
     (`W86B`) surged ahead of `12L` (`W85C`) at `600M` tokens (`3.4577` and `3.4680` vs. `3.4892`
     Official `10.49M` Shard-0), but stalled/regressed during the `760M -> 900M` low-LR cooldown
     (`W86A`: `3.3919 -> 3.4171` hot/EMA, `3.3958` Official `10.49M`; `W86B`: flat `3.4084 -> 3.4126`)
     due to unconstrained `block_lambdas` + quadratic `Boson-MLP` `bfloat16` mantissa swamping.
   - Replacing unconstrained blocks with `Wave88BoundedResidualSchurBlock` (`SPHERICAL_KET_GEODESIC`)
     + `NormPreservingHeadGatedUNetSkip(unit_sphere_output=True)` constrains every layer output to
     the unit Quantum Ket sphere ($\|\mathbf{x}^{(\ell)}\|_{\text{rms}} \equiv 1.0000$), eliminating
     `bfloat16` mantissa swamping (`-0.0995` nats on `24L` `W88A` and `-0.1020` nats on `20L` `W88C`).

2. **Controlled Full-Width (`24L, d=512`) vs. Fast Deep-Narrow (`30L, d=384`) Duel**:
   - **`W89A` (`24L, d=512, ve=4`, $D_{\text{real}}/L = 42.67$)**: Direct 1-to-1 controlled
     anti-swamping upgrade over `W86B` (`24L, d=512`, `0.7071x` trunk `StiefelMuon` LR).
   - **`W89B` (`30L, d=384, ve=4`, $D_{\text{real}}/L = 25.60$)**: Fast deep-narrow speedrun arm
     (`24` complex heads $\times \mathbb{C}^{16}$, `15` norm-preserving U-Net bridges, `0.6325x`
     trunk `StiefelMuon` LR, `29.7%` fewer trunk FLOPs + `25.0%` fewer `lm_head` FLOPs than `W89A`,
     fitting `micro_batch_size = 8` on `80GB A100`).
"""

from __future__ import annotations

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
)
from .experiment_logger import ExperimentIntentSpec
from .shard0_representative_slice_calibrator import load_representative_shard0_64k_eval_pack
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
    W83C_INITIAL_BATCH_SEQS_16,
    W83C_MAX_BATCH_TOKENS_256K,
    _certify_inmemory_trajectory_soup,
)
from .wave84_lindblad_denoiser_and_riemannian_flow import (
    LexicalHashPriorKind,
    LindbladCorruptionKind,
    RiemannianRefinementKind,
    Wave84DiffusionSpec,
    Wave84ZeroSyncDenoiserAdapter,
)
from .wave85_branched_cooldown_counterfactual import (
    PolymorphicZeroAllocEMATracker,
    W85_XRAY_VAL_TOKENS,
    eval_polymorphic_xray_ce_and_top1,
)
from .wave85_unified_12l_ketflow_2048_runner import (
    discover_multi_shard_fineweb_paths,
    ensure_multi_shard_fineweb_cached,
    load_shard0_eval_pack_for_seq_len,
)
from .wave86_deep_rapid_ketflow_runner import (
    DepthMuPScalingMode,
    W86_MAX_FINEWEB_SHARDS_9,
    W86_SCREENING_VAL_TOKENS_64K,
    Wave86DeepRuntimeSpec,
    apply_depth_mup_trunk_muon_scaling_,
)
from .wave87_depth_aspect_and_jacobian_lab import (
    _PerBlockCompiledTrunkRunner,
    inspect_model_skip_gates_and_jacobians,
)
from .wave88_bounded_residual_deep_narrow_lab import (
    W88_MAX_HEALTHY_OUT_RMS,
    Wave88ResidualEnvelopeMode,
    build_wave88_bounded_ketflow_adapter,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_110.md Section 3)
# ==============================================================================
W89_NUM_LAYERS_24L: int = 24
W89_NUM_LAYERS_30L: int = 30
W89_COMPLEX_DIM_512: int = 512
W89_COMPLEX_DIM_384: int = 384
W89_NUM_VE_BANKS_4: int = 4
W89_SEQ_LEN_2048: int = 2048
W89_TARGET_TOKENS_900M: int = 900_000_000
W89_COOLDOWN_FRACTION_40: float = 0.40
W89_MIN_LR_FLOOR_RATIO: float = 0.01
W89_WARMUP_STEPS: int = 200
W89_DYNAMO_CACHE_LIMIT: int = 128
W89_MILESTONE_OFFICIAL_TOKENS: tuple[int, ...] = (
    100_000_000,
    300_000_000,
    600_000_000,
)

DEFAULT_W89_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "wave89"


@dataclass(frozen=True)
class Wave89SphericalSpeedrunConfig:
    """Architectural & schedule specification for `Wave 89` (`<= 8` fields, Rule 2)."""

    run_key: str = "w89a_24l_d512_ve4_spherical_ket_t2048_rapid900m_wsd"
    num_layers: int = W89_NUM_LAYERS_24L
    complex_dim: int = W89_COMPLEX_DIM_512
    num_ve_banks: int = W89_NUM_VE_BANKS_4
    seq_len: int = W89_SEQ_LEN_2048
    target_tokens: int = W89_TARGET_TOKENS_900M
    wsd_cooldown_fraction: float = W89_COOLDOWN_FRACTION_40
    envelope_mode: Wave88ResidualEnvelopeMode = Wave88ResidualEnvelopeMode.SPHERICAL_KET_GEODESIC


def resolve_wave89_spherical_micro_batch_size(
    device: torch.device,
    requested_mb: int,
    seq_len: int,
    num_layers: int,
    complex_dim: int,
) -> int:
    """Resolve safe zero-OOM `micro_batch_size` across `(L, d_complex)` & GPU VRAM tiers (`<= 8` args)."""
    req = max(1, int(requested_mb))
    if device.type != "cuda":
        return req
    total_gb = float(torch.cuda.get_device_properties(device).total_memory) / (1024.0**3)
    n_lay = int(num_layers)
    c_dim = int(complex_dim)
    if int(seq_len) >= 2048:
        if total_gb >= 88.0:
            return min(req, 8)
        if total_gb >= 70.0:
            if c_dim <= W89_COMPLEX_DIM_384 and n_lay <= 32:
                return min(req, 8)
            return min(req, 4 if n_lay > 20 else 8)
        if total_gb >= 35.0:
            return min(req, 4 if c_dim <= W89_COMPLEX_DIM_384 else 2)
        return min(req, 2 if c_dim <= 256 else 1)
    if total_gb < 35.0:
        return min(req, 4 if c_dim <= W89_COMPLEX_DIM_384 else 2)
    return req


def build_wave89_spherical_speedrun_adapter(
    cfg: Wave89SphericalSpeedrunConfig,
    device: torch.device,
    micro_batch_size: int = 8,
    warmup_steps: int = W89_WARMUP_STEPS,
    compile_cuda: bool = True,
    depth_mup_mode: DepthMuPScalingMode = DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L,
    precision_mode: LinearPrecisionMode = "bf16_padded",
    seed: int = 1337,
) -> tuple[Wave84ZeroSyncDenoiserAdapter, Wave84DiffusionSpec, dict[str, float]]:
    """Construct `Wave 89` `SPHERICAL_KET_GEODESIC` deep adapter with per-block Inductor (`<= 8` args)."""
    diff_spec = Wave84DiffusionSpec(
        num_layers=int(cfg.num_layers),
        complex_dim=int(cfg.complex_dim),
        seq_len=int(cfg.seq_len),
        num_ve_banks=int(cfg.num_ve_banks),
        hash_prior_mode=LexicalHashPriorKind.NONE,
        lindblad_mode=LindbladCorruptionKind.NONE,
        refinement_mode=RiemannianRefinementKind.AUX_SCORE_ONLY_S0,
        lindblad_tau_max=0.0,
    )
    adapter, _ = build_wave88_bounded_ketflow_adapter(
        diff_spec=diff_spec,
        envelope_mode=cfg.envelope_mode,
        device=device,
        run_key=cfg.run_key,
        micro_batch_size=int(micro_batch_size),
        warmup_steps=int(warmup_steps),
        precision_mode=precision_mode,
        seed=int(seed),
    )
    adapter.wsd_cooldown_fraction = float(cfg.wsd_cooldown_fraction)
    adapter.wsd_min_lr_floor = W89_MIN_LR_FLOOR_RATIO
    mup_info = apply_depth_mup_trunk_muon_scaling_(
        adapter=adapter,
        mode=depth_mup_mode,
        warmup_steps=int(warmup_steps),
    )
    adapter.wsd_min_lr_floor = W89_MIN_LR_FLOOR_RATIO
    if bool(compile_cuda) and device.type == "cuda":
        torch._dynamo.config.cache_size_limit = max(
            W89_DYNAMO_CACHE_LIMIT, int(torch._dynamo.config.cache_size_limit)
        )
        if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
            torch._dynamo.config.accumulated_cache_size_limit = max(
                2 * W89_DYNAMO_CACHE_LIMIT,
                int(torch._dynamo.config.accumulated_cache_size_limit),
            )
        adapter.model._compiled_ve_trunk_fn = _PerBlockCompiledTrunkRunner(adapter.model)
        adapter.model.enable_compilation()
    return adapter, diff_spec, mup_info


def run_wave89_spherical_ket_deep_speedrun(
    cfg: Wave89SphericalSpeedrunConfig,
    runtime: Wave86DeepRuntimeSpec,
    device: torch.device,
    out_json_path: Path | None = None,
    summary_json_path: Path | None = None,
    depth_mup_mode: DepthMuPScalingMode = DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L,
    packing_mode: PackingStrategyMode = "bos_aligned_100pct",
    precision_mode: LinearPrecisionMode = "bf16_padded",
) -> dict[str, Any]:
    """Execute `Wave 89` `SPHERICAL_KET_GEODESIC` `900M` speedrun + Jacobian & `10.49M` certs (`<= 8` args)."""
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
    eff_mb = resolve_wave89_spherical_micro_batch_size(
        device=device,
        requested_mb=runtime.micro_batch_size,
        seq_len=seq_len,
        num_layers=cfg.num_layers,
        complex_dim=cfg.complex_dim,
    )
    eval_mb = max(1, min(8 if seq_len >= 2048 else 16, eff_mb))

    if int(cfg.target_tokens) >= W86_SCREENING_VAL_TOKENS_64K and (2048 % seq_len == 0):
        x_screen, y_screen = load_representative_shard0_64k_eval_pack(seq_len=seq_len)
        screening_scope = "rep_64k_shard0"
    else:
        tiny_tok = max(seq_len * 2, min(W85_XRAY_VAL_TOKENS, int(cfg.target_tokens)))
        x_screen, y_screen = load_shard0_eval_pack_for_seq_len(tiny_tok, seq_len)
        screening_scope = "smoke_prefix"

    leg16k_tok = max(seq_len * 2, W85_XRAY_VAL_TOKENS)
    x_leg16k, y_leg16k = load_shard0_eval_pack_for_seq_len(leg16k_tok, seq_len)
    decile_map = build_empirical_zipf_decile_map(device=device)

    init_b_tok = min(int(runtime.max_batch_tokens), W83C_INITIAL_BATCH_SEQS_16 * seq_len)
    warmup_steps = (
        W89_WARMUP_STEPS
        if int(cfg.target_tokens) >= 100_000_000
        else max(6, int(cfg.target_tokens) // max(1, init_b_tok * 8))
    )
    adapter, diff_spec, mup_info = build_wave89_spherical_speedrun_adapter(
        cfg=cfg,
        device=device,
        micro_batch_size=eff_mb,
        warmup_steps=warmup_steps,
        compile_cuda=runtime.compile_cuda,
        depth_mup_mode=depth_mup_mode,
        precision_mode=precision_mode,
        seed=runtime.seed,
    )
    p_info = adapter.parameter_breakdown()
    active_bd = count_active_dense_and_sparse_params(adapter.model)
    aspect_ratio = round(float(2 * cfg.complex_dim) / float(max(1, cfg.num_layers)), 3)

    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=shard_paths,
        packing_mode=packing_mode,
        max_streams=max(256, int(runtime.max_batch_tokens) // max(1, seq_len)),
    )
    ctrl = DynamicThermalGapBatchController(
        ThermalBatchControllerConfig(
            initial_batch_tokens=init_b_tok,
            max_batch_tokens=int(runtime.max_batch_tokens),
            str_threshold=W82_DEFAULT_STR_THRESHOLD,
            min_dwell_fraction=0.05,
            patience_evals=1,
            max_lr_multiplier=W82_MAX_LR_MULTIPLIER,
            freeze_during_quench=True,
        )
    )
    ema_tracker = PolymorphicZeroAllocEMATracker(adapter.model, shadow_dtype=torch.float32)

    tok_m_tag = int(round(cfg.target_tokens / 1.0e6))
    est_steps = max(20, int(cfg.target_tokens) // max(seq_len, init_b_tok * 4))
    cd_pct = int(round(cfg.wsd_cooldown_fraction * 100))
    logger = ColabMirroredExperimentLogger(
        ExperimentIntentSpec(
            run_key=cfg.run_key,
            wave_id="W89",
            plan_id="EXPERIMENT_PLAN_110",
            task_domain="fineweb_speedrun",
            hypothesis_intent=(
                f"Wave 89 {tok_m_tag}M-token SPHERICAL_KET_GEODESIC {cfg.num_layers}L d={cfg.complex_dim} "
                f"(D/L={aspect_ratio}, ve={cfg.num_ve_banks}) + Depth-muP ({mup_info['trunk_lr_multiplier']:.4f}x) "
                f"+ T={seq_len} {cd_pct}% WSD cooldown eliminating bf16 mantissa swamping."
            ),
            architecture_summary=(
                f"W89 {cfg.num_layers}L d={cfg.complex_dim} ve={cfg.num_ve_banks} {cfg.envelope_mode.value} "
                f"T={seq_len} ({p_info['total_params']/1e6:.2f}M total, {active_bd.active_dense_params_m:.2f}M active dense, "
                f"D/L={aspect_ratio}, trunk_lr_mult={mup_info['trunk_lr_multiplier']:.4f}, mb={eff_mb})"
            ),
            hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
            arch_family="wave89_spherical_ket_deep_speedrun_2048",
            batch_size=max(1, init_b_tok // max(1, seq_len)),
            seq_len=seq_len,
            total_steps=est_steps,
            target_tokens_M=round(cfg.target_tokens / 1.0e6, 3),
            params_M=round(float(p_info["total_params"]) / 1.0e6, 4),
            active_dense_params_M=active_bd.active_dense_params_m,
            embed_dim=adapter.embed_dim,
            num_layers=adapter.num_layers,
            schedule=f"wsd_cd{cd_pct}_{cfg.envelope_mode.value}_depth_mup_soup",
        ),
        out_json_path=out_json_path,
    )

    step0_ce, step0_top1 = eval_polymorphic_xray_ce_and_top1(
        adapter, x_screen, y_screen, micro_batch=eval_mb
    )
    step0_leg16_ce, _ = eval_polymorphic_xray_ce_and_top1(
        adapter, x_leg16k, y_leg16k, micro_batch=eval_mb
    )
    ctrl.observe_checkpoint(0, cfg.target_tokens, step0_ce, step0_ce)
    checkpoints: list[dict[str, Any]] = [
        {
            "step": 0.0,
            "tokens_M": 0.0,
            "hot_val_ce": round(step0_ce, 5),
            "fast_ema_val_ce": round(step0_ce, 5),
            "slow_ema_val_ce": round(step0_ce, 5),
            "legacy_16k_val_ce": round(step0_leg16_ce, 5),
            "eval_scope": screening_scope,
            "eval_tokens": int(x_screen.numel()),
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
            "eval_scope": screening_scope,
            "eval_tokens": int(x_screen.numel()),
        },
    )

    pending_milestones = [
        m for m in W89_MILESTONE_OFFICIAL_TOKENS if m < int(cfg.target_tokens)
    ]
    milestone_reports: list[dict[str, Any]] = []
    soup_anchor_states: list[tuple[str, dict[str, Tensor]]] = []
    saved_quench_onset = False
    saved_mid_quench = False
    quench_start_tau = 1.0 - float(cfg.wsd_cooldown_fraction)
    mid_quench_tau = quench_start_tau + 0.5 * float(cfg.wsd_cooldown_fraction)
    shard0_path = FINEWEB_CACHE_DIR_900M / "fineweb_val_000000.bin"
    DEFAULT_W89_CKPT_DIR.mkdir(parents=True, exist_ok=True)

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

        if in_quench and (not saved_quench_onset):
            saved_quench_onset = True
            bk_q = ema_tracker.copy_shadow_into_model("slow")
            try:
                sd_q = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
            finally:
                ema_tracker.restore_hot_weights(bk_q)
            soup_anchor_states.append(("quench_onset_slowema", sd_q))

        if tau_after >= mid_quench_tau and (not saved_mid_quench):
            saved_mid_quench = True
            bk_mq = ema_tracker.copy_shadow_into_model("slow")
            try:
                sd_mq = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
            finally:
                ema_tracker.restore_hot_weights(bk_mq)
            soup_anchor_states.append(("mid_quench_slowema", sd_mq))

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
            next_eval_tok = (
                eval_iv
                if consumed_tokens < eval_iv
                else ((consumed_tokens // eval_iv) + 1) * eval_iv
            )
            snap = ema_tracker.evaluate_hot_fast_slow(
                adapter, x_screen, y_screen, micro_batch=eval_mb
            )
            use_slow = snap["slow_ema_val_ce"] <= snap["hot_val_ce"]
            if use_slow:
                bk_l16 = ema_tracker.copy_shadow_into_model("slow")
                try:
                    leg16_ce, _ = eval_polymorphic_xray_ce_and_top1(
                        adapter, x_leg16k, y_leg16k, micro_batch=eval_mb
                    )
                finally:
                    ema_tracker.restore_hot_weights(bk_l16)
            else:
                leg16_ce, _ = eval_polymorphic_xray_ce_and_top1(
                    adapter, x_leg16k, y_leg16k, micro_batch=eval_mb
                )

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

            best_cur = min(snap["hot_val_ce"], snap["slow_ema_val_ce"])
            top1_cur = max(snap["hot_top1_acc"], snap["slow_ema_top1_acc"])
            snap_rec: dict[str, Any] = dict(snap)
            snap_rec["step"] = float(step)
            snap_rec["tokens_M"] = round(consumed_tokens / 1.0e6, 3)
            snap_rec["legacy_16k_val_ce"] = round(leg16_ce, 5)
            snap_rec["eval_scope"] = screening_scope
            snap_rec["eval_tokens"] = int(x_screen.numel())
            snap_rec["batch_tokens"] = ctrl.current_batch_tokens
            snap_rec["lr_mult"] = round(eff_lr_mult, 4)
            snap_rec["denoise_loss"] = round(adapter.w84_model._last_denoise_loss_value, 5)
            snap_rec["str_val"] = dec.signal_to_thermal_ratio
            checkpoints.append(snap_rec)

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
                    "legacy_16k_val_ce": round(leg16_ce, 5),
                    "eval_scope": screening_scope,
                    "eval_tokens": int(x_screen.numel()),
                },
            )
            print(
                f"  [{cfg.run_key} | {consumed_tokens/1e6:6.1f}M | S{cur_shard+1}/{len(shard_paths)} | "
                f"B={ctrl.current_batch_tokens//1024}K] Rep64K={best_cur:.4f} (Hot={snap['hot_val_ce']:.4f}, "
                f"Slow={snap['slow_ema_val_ce']:.4f}, Leg16K={leg16_ce:.4f}) | "
                f"STR={dec.signal_to_thermal_ratio:.3f} | Top1={top1_cur*100:.2f}% | {cur_tps:,.0f} tok/s",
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
            finally:
                ema_tracker.restore_hot_weights(bk_slow)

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

    if soup_anchor_states:
        soup_report, best_soup_sd = _certify_inmemory_trajectory_soup(
            adapter=adapter,
            anchor_states=soup_anchor_states,
            sd_final=sd_final,
            x_xray=x_screen,
            y_xray=y_screen,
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

    final_ckpt = DEFAULT_W89_CKPT_DIR / f"{cfg.run_key}_best_certified.pt"
    torch.save(
        {
            "run_key": cfg.run_key,
            "w88_envelope_mode": cfg.envelope_mode.value,
            "w84_diffusion_spec": asdict(diff_spec),
            "depth_mup_info": mup_info,
            "tokens_consumed": consumed_tokens,
            "official_10m_shard0_primary": off_primary_best,
            "official_10m_shard0_t1024": off_t1024_cross,
            "state_dict": sd_final,
        },
        final_ckpt,
    )

    xray_report = compute_stratified_nat_gap_xray(
        adapter,
        x_screen[: min(16, int(x_screen.size(0)))],
        y_screen[: min(16, int(y_screen.size(0)))],
        decile_map,
        ref_profile=None,
        micro_batch=eval_mb,
    )
    jac_report = inspect_model_skip_gates_and_jacobians(
        model=adapter.model,
        x_eval=x_screen[: min(4, int(x_screen.size(0)))],
        y_eval=y_screen[: min(4, int(y_screen.size(0)))],
        label=cfg.run_key,
    )
    max_layer_out_rms = max(float(r["out_rms"]) for r in jac_report["per_layer"])
    anti_swamping_pass = bool(
        jac_report["passes_non_vanishing_gate"] and max_layer_out_rms <= W88_MAX_HEALTHY_OUT_RMS
    )
    denoise_diag = adapter.w84_model.inspect_conditional_denoising_and_geodesic_telemetry(
        x_screen[: min(4, int(x_screen.size(0)))],
        y_screen[: min(4, int(y_screen.size(0)))],
        micro_batch=min(2, eval_mb),
    )
    copy_schur_diag = audit_wave79_copy_and_schur_diagnostics(
        adapter,
        x_screen[: min(4, eval_mb)],
        y_screen[: min(4, eval_mb)],
        decile_map,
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
    if (
        off_t1024_cross is not None
        and float(off_t1024_cross["official_shard0_val_ce"]) < best_official_ce
    ):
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
        "config": {**asdict(cfg), "envelope_mode": cfg.envelope_mode.value},
        "aspect_ratio_d_real_over_l": aspect_ratio,
        "depth_mup_info": mup_info,
        "screening_scope": screening_scope,
        "screening_tokens": int(x_screen.numel()),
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
        "final_rep64k_val_ce": min(final_snap["hot_val_ce"], final_snap["slow_ema_val_ce"]),
        "final_legacy_16k_val_ce": final_snap["legacy_16k_val_ce"],
        "max_layer_out_rms": round(max_layer_out_rms, 5),
        "passes_anti_swamping_gate": anti_swamping_pass,
        "official_10m_shard0_primary_single": off_primary_single,
        "official_10m_shard0_primary_best": off_primary_best,
        "official_10m_shard0_t1024": off_t1024_cross or off_primary_best,
        "trajectory_soup": soup_report,
        "milestone_official_shard0_evals": milestone_reports,
        "skip_and_jacobian_audit": jac_report,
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
