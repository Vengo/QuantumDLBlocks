r"""Wave 84 Quantum Lindblad Denoiser `D0..D5` Ablation Screen & Speedrun Engine (`EXPERIMENT_PLAN_105.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 84` (`EXPERIMENT_PLAN_105.md`), obeying Rules 1–9 of `docs/SCRIPT_BEST_PRACTICES.md`
while reusing `ensure_official_fineweb_shards_cached`, `ColabMirroredExperimentLogger`,
`DynamicThermalGapBatchController`, `Wave83BZeroAllocEMATracker`, and `evaluate_stratified_token_ce_eager`
without copy-paste (Rule 4):

1. **6-Arm Progressive Causal Quantum-Diffusion Screen (`run_wave84_diffusion_ablation_screen`)**:
   - Evaluates `D0_W83B_BASELINE`, `D1_DESIGN_A_HASH_LINDBLAD` (`MultiHashBigramKetBank` +
     `ORTHOGONAL_QUENCH_ANNEALED` Lindblad channel), `D2_AUX_DENOISER_S0` (`S=0` zero-inference-cost
     auxiliary conditional spherical score-matching), `D3_DESIGN_B_EULER_S1` (`S=1` deterministic
     Euler–Riemannian tangent step), `D4_DESIGN_B_PC_S2` (`S=2` untied predictor–corrector), and
     `D5_UNIFIED_A_PLUS_B` (`Design A` + empirically winning `Design B` mode from `D2..D4`).
   - Supports rapid `1L / 2L` quantum-diffusion iteration (`num_layers=2` default on Colab Blackwell)
     as well as `8L / 12L`, auditing Stratified `Overall / Copy / Recall / Body / Tail` `FineWeb`
     Shard-0 Val CE, conditional score tangent cosines across $\tau \in [0.1, 0.9]$, and per-step
     geodesic rotation angles.
2. **Closed-Loop `Wave 84` Quantum Denoiser Speedrun (`run_wave84_quantum_denoiser_speedrun`)**:
   - Integrates `DynamicThermalGapBatchController` (`16K -> 256K`), WSD linear cooldown annealing
     both learning rate and Lindblad $\tau_{\max} \to 0$, `100M / 300M / 600M / 900M` Official
     `10,485,760`-token `FineWeb` Shard-0 milestones, and pre-quench trajectory soup.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import gc
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch import Tensor

from .architecture_mechanistic_probes import fit_early_powerlaw_asymptote
from .architecture_xray_diagnostics import (
    REPO_ROOT,
    build_empirical_zipf_decile_map,
    compute_stratified_nat_gap_xray,
    load_fineweb_token_slice,
)
from .active_compute_and_eval_normalizer import (
    compute_active_dense_tflops,
    count_active_dense_and_sparse_params,
)
from .experiment_logger import ExperimentIntentSpec, StandardizedExperimentLogger
from .wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from .wave79_flex_and_mtp_diagnostics import audit_wave79_copy_and_schur_diagnostics
from .wave80_scaling_runner import evaluate_wave80_chunked_official_shard0_validation
from .wave80_wide_longctx_schur_baton import W80_LONG_SEQ_LEN, W80_WIDTH_D512
from .wave81_fp8_and_bos_packed_baton import (
    BOSAlignedMultiShardStreamer,
    FINEWEB_CACHE_DIR_900M,
    LinearPrecisionMode,
    PackingStrategyMode,
    discover_available_fineweb_shards,
)
from .wave82_deep_wide_900m_baton import W82_MILESTONE_EVAL_TOKENS
from .wave82_thermal_batch_controller_and_dist_muon import (
    DynamicThermalGapBatchController,
    ThermalBatchControllerConfig,
    W82_DEFAULT_STR_THRESHOLD,
    W82_MAX_LR_MULTIPLIER,
)
from .wave83_mlp_spectrum_and_fact_recall_probe import evaluate_stratified_token_ce_eager
from .wave83b_value_embed_and_gated_unet_baton import (
    Wave83BZeroAllocEMATracker,
    eval_wave83b_chunked_ce_and_top1,
)
from .wave83c_deep12l_256k_colab_runner import (
    ColabMirroredExperimentLogger,
    W83C_INITIAL_BATCH_SEQS_16,
    W83C_MAX_BATCH_TOKENS_256K,
    _certify_inmemory_trajectory_soup,
    ensure_official_fineweb_shards_cached,
)
from .wave84_lindblad_denoiser_and_riemannian_flow import (
    LexicalHashPriorKind,
    LindbladCorruptionKind,
    RiemannianRefinementKind,
    W84_COLAB_FAST_SPEEDRUN_TOKENS,
    W84_FAST_DEFAULT_LAYERS,
    W84_LINDBLAD_TAU_MAX,
    Wave84DiffusionSpec,
    build_wave84_denoiser_adapter,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_105.md Section 3)
# ==============================================================================
W84_ABLATION_TOKENS: int = 4_194_304
W84_ABLATION_BATCH_TOKENS: int = 16_384
W84_ABLATION_WARMUP_STEPS: int = 20
W84_PARETO_TIE_MARGIN_NATS: float = 0.0015
W84_DEFAULT_COOLDOWN_FRACTION: float = 0.32
W84_ABLATION_EVAL_SHARD0_TOKENS: int = 65_536
DEFAULT_W84_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "wave84"


# ==============================================================================
# Pillar 1: 6-Arm `Wave 84` Quantum-Diffusion Ablation Screen (`D0..D5`)
# ==============================================================================
class Wave84AblationArmKind(str, Enum):
    """Progressive 6-arm causal ablation matrix for `Wave 84` (`EXPERIMENT_PLAN_105.md`, Rule 3)."""

    D0_W83B_BASELINE = "d0_w83b_baseline"
    D1_DESIGN_A_HASH_LINDBLAD = "d1_design_a_hash_lindblad"
    D2_AUX_DENOISER_S0 = "d2_aux_denoiser_s0"
    D3_DESIGN_B_EULER_S1 = "d3_design_b_euler_s1"
    D4_DESIGN_B_PC_S2 = "d4_design_b_pc_s2"
    D5_UNIFIED_A_PLUS_B = "d5_unified_a_plus_b"


@dataclass(frozen=True)
class Wave84AblationScreenConfig:
    """Frozen configuration for `run_wave84_diffusion_ablation_screen` (`<= 8` fields, Rule 2)."""

    arms: tuple[Wave84AblationArmKind, ...] = tuple(Wave84AblationArmKind)
    num_layers: int = W84_FAST_DEFAULT_LAYERS
    complex_dim: int = W80_WIDTH_D512
    seq_len: int = W80_LONG_SEQ_LEN
    ablation_tokens: int = W84_ABLATION_TOKENS
    batch_tokens: int = W84_ABLATION_BATCH_TOKENS
    micro_batch_size: int = 8
    seed: int = 1337


def resolve_wave84_ablation_arm_spec(
    arm: Wave84AblationArmKind,
    num_layers: int,
    complex_dim: int = W80_WIDTH_D512,
    seq_len: int = W80_LONG_SEQ_LEN,
    best_design_b_mode: RiemannianRefinementKind = RiemannianRefinementKind.SHARED_EULER_S1,
) -> Wave84DiffusionSpec:
    """Resolve `Wave84DiffusionSpec` for `arm` at arbitrary depth `num_layers` (`<= 8` args)."""
    n_ve = min(3, max(1, int(num_layers) // 2 if int(num_layers) >= 2 else 1))
    table: dict[Wave84AblationArmKind, Wave84DiffusionSpec] = {
        Wave84AblationArmKind.D0_W83B_BASELINE: Wave84DiffusionSpec(
            num_layers=num_layers,
            complex_dim=complex_dim,
            seq_len=seq_len,
            num_ve_banks=n_ve,
            hash_prior_mode=LexicalHashPriorKind.NONE,
            lindblad_mode=LindbladCorruptionKind.NONE,
            refinement_mode=RiemannianRefinementKind.NONE,
            lindblad_tau_max=0.0,
        ),
        Wave84AblationArmKind.D1_DESIGN_A_HASH_LINDBLAD: Wave84DiffusionSpec(
            num_layers=num_layers,
            complex_dim=complex_dim,
            seq_len=seq_len,
            num_ve_banks=n_ve,
            hash_prior_mode=LexicalHashPriorKind.MULTI_HASH_BIGRAM,
            lindblad_mode=LindbladCorruptionKind.ORTHOGONAL_QUENCH_ANNEALED,
            refinement_mode=RiemannianRefinementKind.NONE,
            lindblad_tau_max=W84_LINDBLAD_TAU_MAX,
        ),
        Wave84AblationArmKind.D2_AUX_DENOISER_S0: Wave84DiffusionSpec(
            num_layers=num_layers,
            complex_dim=complex_dim,
            seq_len=seq_len,
            num_ve_banks=n_ve,
            hash_prior_mode=LexicalHashPriorKind.NONE,
            lindblad_mode=LindbladCorruptionKind.NONE,
            refinement_mode=RiemannianRefinementKind.AUX_SCORE_ONLY_S0,
            lindblad_tau_max=0.0,
        ),
        Wave84AblationArmKind.D3_DESIGN_B_EULER_S1: Wave84DiffusionSpec(
            num_layers=num_layers,
            complex_dim=complex_dim,
            seq_len=seq_len,
            num_ve_banks=n_ve,
            hash_prior_mode=LexicalHashPriorKind.NONE,
            lindblad_mode=LindbladCorruptionKind.NONE,
            refinement_mode=RiemannianRefinementKind.SHARED_EULER_S1,
            lindblad_tau_max=0.0,
        ),
        Wave84AblationArmKind.D4_DESIGN_B_PC_S2: Wave84DiffusionSpec(
            num_layers=num_layers,
            complex_dim=complex_dim,
            seq_len=seq_len,
            num_ve_banks=n_ve,
            hash_prior_mode=LexicalHashPriorKind.NONE,
            lindblad_mode=LindbladCorruptionKind.NONE,
            refinement_mode=RiemannianRefinementKind.PREDICTOR_CORRECTOR_S2,
            lindblad_tau_max=0.0,
        ),
        Wave84AblationArmKind.D5_UNIFIED_A_PLUS_B: Wave84DiffusionSpec(
            num_layers=num_layers,
            complex_dim=complex_dim,
            seq_len=seq_len,
            num_ve_banks=n_ve,
            hash_prior_mode=LexicalHashPriorKind.MULTI_HASH_BIGRAM,
            lindblad_mode=LindbladCorruptionKind.ORTHOGONAL_QUENCH_ANNEALED,
            refinement_mode=best_design_b_mode,
            lindblad_tau_max=W84_LINDBLAD_TAU_MAX,
        ),
    }
    return table[arm]


def _run_single_wave84_ablation_arm(
    arm: Wave84AblationArmKind,
    diff_spec: Wave84DiffusionSpec,
    cfg: Wave84AblationScreenConfig,
    streamer: BOSAlignedMultiShardStreamer,
    x_val65k: Tensor,
    y_val65k: Tensor,
    decile_map: Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Train & evaluate a single `Wave 84` ablation arm on identical batches (`<= 8` args)."""
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    seq_len = int(cfg.seq_len)
    bsz = max(1, int(cfg.batch_tokens) // seq_len)
    step_tok = bsz * seq_len
    total_steps = max(4, int(cfg.ablation_tokens) // step_tok)
    warmup = min(W84_ABLATION_WARMUP_STEPS, max(2, total_steps // 5))
    eval_mb = max(2, min(16, int(cfg.micro_batch_size)))

    adapter = build_wave84_denoiser_adapter(
        diff_spec=diff_spec,
        precision_mode="bf16_padded",
        device=device,
        micro_batch_size=int(cfg.micro_batch_size),
        warmup_steps=warmup,
        wsd_cooldown_fraction=W84_DEFAULT_COOLDOWN_FRACTION,
        compile_cuda=is_cuda,
        seed=cfg.seed,
    )
    p_info = adapter.parameter_breakdown()
    ema = Wave83BZeroAllocEMATracker(adapter.model, shadow_dtype=torch.float32)

    run_key = f"w84_screen_{cfg.num_layers}l_{arm.value}"
    logger = StandardizedExperimentLogger(
        ExperimentIntentSpec(
            run_key=run_key,
            wave_id="W84",
            plan_id="EXPERIMENT_PLAN_105",
            task_domain="micro_verification",
            hypothesis_intent=(
                f"Wave 84 {cfg.num_layers}L d={cfg.complex_dim} causal quantum-diffusion screen arm "
                f"{arm.value} ({cfg.ablation_tokens / 1e6:.2f}M FineWeb tokens)."
            ),
            architecture_summary=f"{adapter.label} ({p_info['total_params']/1e6:.2f}M params)",
            hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
            arch_family="wave84_quantum_lindblad_denoiser",
            batch_size=bsz,
            seq_len=seq_len,
            total_steps=total_steps,
            target_tokens_M=round((total_steps * step_tok) / 1.0e6, 3),
            params_M=round(float(p_info["total_params"]) / 1.0e6, 4),
            embed_dim=adapter.embed_dim,
            num_layers=adapter.num_layers,
            schedule="wsd_32pct_lindblad_annealed",
        )
    )

    steady_sec = 0.0
    steady_toks = 0
    last_loss = 0.0
    quench_start = 1.0 - W84_DEFAULT_COOLDOWN_FRACTION

    for step in range(1, total_steps + 1):
        tau = float(step) / float(total_steps)
        xb, yb, _ = streamer.sample_sequential_batch(step - 1, bsz, seq_len, device)
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        last_loss, lr_m = adapter.train_step_at_tau(xb, yb, step=step, tau_progress=tau)
        if is_cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if step > 2:
            steady_sec += dt
            steady_toks += step_tok
        ema.update(step_tokens=step_tok, in_quench=(tau >= quench_start))
        if step % max(1, total_steps // 4) == 0 or step == total_steps:
            tps_now = float(steady_toks) / max(1.0e-6, steady_sec) if steady_sec > 0 else 0.0
            logger.log_step(step=step, train_ce=last_loss, tok_per_s=tps_now, lr_mult=lr_m)

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if is_cuda else 0.0
    )
    snap = ema.evaluate_hot_fast_slow(adapter, x_val65k, y_val65k, micro_batch=eval_mb)
    use_slow = snap["slow_ema_val_ce"] < snap["hot_val_ce"]
    if use_slow:
        ema.copy_shadow_into_model("slow")

    strat = evaluate_stratified_token_ce_eager(
        adapter.model,
        x_val65k[: min(16, int(x_val65k.size(0)))],
        y_val65k[: min(16, int(y_val65k.size(0)))],
        decile_map,
        micro_batch=min(4, eval_mb),
    )
    denoise_diag = adapter.w84_model.inspect_conditional_denoising_and_geodesic_telemetry(
        x_val65k[: min(8, int(x_val65k.size(0)))],
        y_val65k[: min(8, int(y_val65k.size(0)))],
        micro_batch=min(4, eval_mb),
    )
    boson_diag = adapter.w84_model.inspect_wave83b_boson_ve_and_skip_telemetry(
        x_val65k[: min(8, int(x_val65k.size(0)))],
        micro_batch=min(4, eval_mb),
    )

    best_ce = min(snap["hot_val_ce"], snap["slow_ema_val_ce"])
    best_top1 = max(snap["hot_top1_acc"], snap["slow_ema_top1_acc"])
    tok_per_s = float(steady_toks) / max(1.0e-6, steady_sec) if steady_sec > 0 else 0.0
    logger.completed = True
    logger.log_eval(
        step=total_steps,
        metrics={
            "tokens_M": round((total_steps * step_tok) / 1.0e6, 3),
            "compute_tflops": (6.0 * float(p_info["total_params"]) * float(total_steps * step_tok))
            / 1.0e12,
            "tau_progress": 1.0,
            "val_ce": best_ce,
            "top1_acc": best_top1 * 100.0,
            "tok_per_s": tok_per_s,
        },
    )

    rec = {
        "arm": arm.value,
        "diff_spec": {
            "num_layers": diff_spec.num_layers,
            "complex_dim": diff_spec.complex_dim,
            "seq_len": diff_spec.seq_len,
            "num_ve_banks": diff_spec.num_ve_banks,
            "hash_prior_mode": diff_spec.hash_prior_mode.value,
            "lindblad_mode": diff_spec.lindblad_mode.value,
            "refinement_mode": diff_spec.refinement_mode.value,
            "lindblad_tau_max": diff_spec.lindblad_tau_max,
        },
        "total_params": int(p_info["total_params"]),
        "trunk_params": int(p_info["trunk_params"]),
        "vocab_params": int(p_info["vocab_params"]),
        "steps": total_steps,
        "tokens_M": round((total_steps * step_tok) / 1.0e6, 3),
        "final_train_loss": round(last_loss, 5),
        "val_ce": round(best_ce, 5),
        "hot_val_ce": snap["hot_val_ce"],
        "slow_ema_val_ce": snap["slow_ema_val_ce"],
        "top1_acc_pct": round(best_top1 * 100.0, 2),
        "copy_ce": strat["in_doc_copy_ce"],
        "out_of_doc_recall_ce": strat["out_of_doc_recall_ce"],
        "body_d2_d5_ce": strat["body_d2_d5_ce"],
        "tail_d6_d9_ce": strat["tail_d6_d9_ce"],
        "dead_boson_neurons": boson_diag["total_pos_cone_dead_neurons"],
        "denoising_and_geodesic": denoise_diag,
        "tok_per_s": round(tok_per_s, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }

    del ema, adapter
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()
    return rec


def _load_shard0_eval_pack_any_seq(num_tokens: int, seq_len: int) -> tuple[Tensor, Tensor]:
    """Load `(N_seq, seq_len)` validation `(x, y)` pack from `fineweb_val_000000.bin` (`<= 8` args)."""
    s_len = max(1, int(seq_len))
    n_seq = max(1, int(num_tokens) // s_len)
    span = n_seq * s_len
    raw = load_fineweb_token_slice("fineweb_val_000000.bin", num_tokens=span + 1)
    return raw[:span].view(n_seq, s_len), raw[1 : span + 1].view(n_seq, s_len)


def run_wave84_diffusion_ablation_screen(
    cfg: Wave84AblationScreenConfig,
    device: torch.device,
    json_out: Path | None = None,
) -> dict[str, Any]:
    """Run `D0..D5` progressive quantum-diffusion ablation screen and pick Pareto winner (`<= 8` args)."""
    ensure_official_fineweb_shards_cached(max_shards=1)
    shard_paths = discover_available_fineweb_shards(max_shards=1)
    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=shard_paths,
        packing_mode="bos_aligned_100pct",
        max_streams=64,
    )
    eval_tok = max(
        int(cfg.seq_len) * 2,
        min(W84_ABLATION_EVAL_SHARD0_TOKENS, int(cfg.ablation_tokens) // 2),
    )
    x_val65k, y_val65k = _load_shard0_eval_pack_any_seq(eval_tok, int(cfg.seq_len))
    decile_map = build_empirical_zipf_decile_map(device=device)

    results: list[dict[str, Any]] = []
    best_b_mode = RiemannianRefinementKind.SHARED_EULER_S1
    best_b_ce = float("inf")

    for arm in cfg.arms:
        diff_spec = resolve_wave84_ablation_arm_spec(
            arm=arm,
            num_layers=cfg.num_layers,
            complex_dim=cfg.complex_dim,
            seq_len=cfg.seq_len,
            best_design_b_mode=best_b_mode,
        )
        print(
            f"\n=== [Wave 84 Ablation | {cfg.num_layers}L d={cfg.complex_dim}] Running {arm.value} "
            f"(hash={diff_spec.hash_prior_mode.value}, lindblad={diff_spec.lindblad_mode.value}, "
            f"flow={diff_spec.refinement_mode.value}) ===",
            flush=True,
        )
        rec = _run_single_wave84_ablation_arm(
            arm=arm,
            diff_spec=diff_spec,
            cfg=cfg,
            streamer=streamer,
            x_val65k=x_val65k,
            y_val65k=y_val65k,
            decile_map=decile_map,
            device=device,
        )
        results.append(rec)
        if arm in (
            Wave84AblationArmKind.D2_AUX_DENOISER_S0,
            Wave84AblationArmKind.D3_DESIGN_B_EULER_S1,
            Wave84AblationArmKind.D4_DESIGN_B_PC_S2,
        ):
            if float(rec["val_ce"]) < best_b_ce:
                best_b_ce = float(rec["val_ce"])
                best_b_mode = diff_spec.refinement_mode

        d0_ce = float(results[0]["val_ce"])
        rec["delta_vs_d0_nats"] = round(float(rec["val_ce"]) - d0_ce, 5)
        print(
            f"  -> [{arm.value}] Val CE={rec['val_ce']:.5f} (Delta={rec['delta_vs_d0_nats']:+.5f}) | "
            f"Top1={rec['top1_acc_pct']:.2f}% | Copy={rec['copy_ce']:.4f} | "
            f"Recall={rec['out_of_doc_recall_ce']:.4f} | Tail={rec['tail_d6_d9_ce']:.4f} | "
            f"{rec['tok_per_s']:,.0f} tok/s | {rec['peak_vram_mb']:.0f} MB",
            flush=True,
        )

    min_ce = min(float(r["val_ce"]) for r in results)
    near_ties = [
        r for r in results if float(r["val_ce"]) <= (min_ce + W84_PARETO_TIE_MARGIN_NATS)
    ]
    winner = max(near_ties, key=lambda r: float(r["tok_per_s"]))

    report = {
        "status": "ok",
        "num_layers": cfg.num_layers,
        "complex_dim": cfg.complex_dim,
        "seq_len": cfg.seq_len,
        "ablation_tokens": cfg.ablation_tokens,
        "winning_arm": winner["arm"],
        "winning_diff_spec": winner["diff_spec"],
        "winning_val_ce": winner["val_ce"],
        "delta_vs_d0_nats": winner["delta_vs_d0_nats"],
        "arms": results,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ==============================================================================
# Pillar 2: Closed-Loop `Wave 84` Quantum Lindblad Denoiser Speedrun Engine
# ==============================================================================
@dataclass(frozen=True)
class Wave84SpeedrunConfig:
    """Frozen configuration for `run_wave84_quantum_denoiser_speedrun` (`<= 8` fields, Rule 2)."""

    run_key: str
    diff_spec: Wave84DiffusionSpec
    target_tokens: int = W84_COLAB_FAST_SPEEDRUN_TOKENS
    max_batch_tokens: int = W83C_MAX_BATCH_TOKENS_256K
    micro_batch_size: int = 16
    eval_interval_tokens: int = 10_000_000
    wsd_cooldown_fraction: float = W84_DEFAULT_COOLDOWN_FRACTION
    seed: int = 1337


def run_wave84_quantum_denoiser_speedrun(
    cfg: Wave84SpeedrunConfig,
    device: torch.device,
    out_json_path: Path | None = None,
    summary_json_path: Path | None = None,
    shard0_val_tokens: int = OFFICIAL_SHARD0_VAL_TOKENS,
    packing_mode: PackingStrategyMode = "bos_aligned_100pct",
    precision_mode: LinearPrecisionMode = "bf16_padded",
) -> dict[str, Any]:
    """Execute closed-loop `Wave 84` Quantum Denoiser speedrun + Shard-0 certification (`<= 8` args)."""
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    num_shards = min(9, max(1, (int(cfg.target_tokens) + 99_999_999) // 100_000_000))
    ensure_official_fineweb_shards_cached(max_shards=num_shards)
    shard_paths = discover_available_fineweb_shards(max_shards=num_shards)

    seq_len = int(cfg.diff_spec.seq_len)
    xray_tok = min(16_384, max(seq_len * 2, int(cfg.target_tokens)))
    x_xray, y_xray = _load_shard0_eval_pack_any_seq(xray_tok, seq_len)
    decile_map = build_empirical_zipf_decile_map(device=device)

    init_b_tok = W83C_INITIAL_BATCH_SEQS_16 * seq_len
    warmup_steps = (
        150
        if cfg.target_tokens >= 50_000_000
        else max(10, int(cfg.target_tokens) // max(1, init_b_tok * 8))
    )
    adapter = build_wave84_denoiser_adapter(
        diff_spec=cfg.diff_spec,
        precision_mode=precision_mode,
        device=device,
        micro_batch_size=int(cfg.micro_batch_size),
        warmup_steps=warmup_steps,
        wsd_cooldown_fraction=cfg.wsd_cooldown_fraction,
        compile_cuda=is_cuda,
        seed=cfg.seed,
    )
    p_info = adapter.parameter_breakdown()
    eval_mb = max(4, min(16, int(cfg.micro_batch_size)))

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
            min_dwell_fraction=0.05 if cfg.target_tokens >= 300_000_000 else 0.08,
            patience_evals=1,
            max_lr_multiplier=W82_MAX_LR_MULTIPLIER,
            freeze_during_quench=True,
        )
    )
    ema_tracker = Wave83BZeroAllocEMATracker(adapter.model, shadow_dtype=torch.float32)

    active_bd = count_active_dense_and_sparse_params(adapter.model)
    tok_m_tag = int(round(cfg.target_tokens / 1.0e6))
    est_steps = max(50, int(cfg.target_tokens) // max(seq_len, init_b_tok * 5))
    logger = ColabMirroredExperimentLogger(
        ExperimentIntentSpec(
            run_key=cfg.run_key,
            wave_id="W84",
            plan_id="EXPERIMENT_PLAN_105",
            task_domain="fineweb_speedrun",
            hypothesis_intent=(
                f"Wave 84 {tok_m_tag}M-token {cfg.diff_spec.num_layers}L d={cfg.diff_spec.complex_dim} "
                f"Quantum Lindblad Denoiser (hash={cfg.diff_spec.hash_prior_mode.value}, "
                f"lindblad={cfg.diff_spec.lindblad_mode.value}, "
                f"flow={cfg.diff_spec.refinement_mode.value}) speedrun."
            ),
            architecture_summary=(
                f"{adapter.label} ({p_info['total_params']/1e6:.2f}M total, "
                f"{active_bd.active_dense_params_m:.2f}M active dense, "
                f"{p_info['trunk_params']/1e6:.2f}M trunk)"
            ),
            hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
            arch_family="wave84_quantum_lindblad_denoiser",
            batch_size=W83C_INITIAL_BATCH_SEQS_16,
            seq_len=seq_len,
            total_steps=est_steps,
            target_tokens_M=round(cfg.target_tokens / 1.0e6, 3),
            params_M=round(float(p_info["total_params"]) / 1.0e6, 4),
            active_dense_params_M=active_bd.active_dense_params_m,
            embed_dim=adapter.embed_dim,
            num_layers=adapter.num_layers,
            schedule="wsd_lindblad_quench_annealed_soup",
        ),
        out_json_path=out_json_path,
    )

    step0_ce, step0_top1 = eval_wave83b_chunked_ce_and_top1(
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

    pending_milestones = sorted(m for m in W82_MILESTONE_EVAL_TOKENS if m < int(cfg.target_tokens))
    milestone_reports: list[dict[str, Any]] = []
    soup_anchor_states: list[tuple[str, dict[str, Tensor]]] = []
    saved_quench_onset = False
    quench_start_tau = 1.0 - float(cfg.wsd_cooldown_fraction)
    shard0_path = FINEWEB_CACHE_DIR_900M / "fineweb_val_000000.bin"
    DEFAULT_W84_CKPT_DIR.mkdir(parents=True, exist_ok=True)

    if is_cuda:
        torch.cuda.synchronize()
    t_wall0 = time.perf_counter()
    steady_sec = 0.0
    steady_toks = 0
    consumed_tokens = 0
    step = 0
    next_eval_tok = min(2_000_000, max(262_144, cfg.eval_interval_tokens // 5))

    while consumed_tokens < int(cfg.target_tokens):
        cur_b_tok = ctrl.current_batch_tokens
        bsz = max(1, cur_b_tok // seq_len)
        step_tok = bsz * seq_len
        step += 1
        tau_after = min(1.0, float(consumed_tokens + step_tok) / float(max(1, cfg.target_tokens)))
        in_quench = tau_after >= quench_start_tau

        if in_quench and not saved_quench_onset:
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
        hit_eval = (
            is_done
            or consumed_tokens >= next_eval_tok
            or (
                consumed_tokens // cfg.eval_interval_tokens
                > (consumed_tokens - step_tok) // cfg.eval_interval_tokens
            )
        )
        if hit_eval:
            if consumed_tokens < cfg.eval_interval_tokens:
                next_eval_tok = cfg.eval_interval_tokens
            else:
                next_eval_tok = (
                    (consumed_tokens // cfg.eval_interval_tokens) + 1
                ) * cfg.eval_interval_tokens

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
            snap_rec["lindblad_tau_max"] = round(adapter.w84_model.current_lindblad_tau_max, 5)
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
                f"  [{cfg.run_key} | {consumed_tokens/1e6:6.1f}M | S{cur_shard+1} | "
                f"B={ctrl.current_batch_tokens//1024}K] Hot={snap['hot_val_ce']:.4f} | "
                f"SlowEMA={snap['slow_ema_val_ce']:.4f} | Gap={snap['thermal_gap_slow']:+.4f} | "
                f"STR={dec.signal_to_thermal_ratio:.3f} | tau_L={adapter.w84_model.current_lindblad_tau_max:.3f} | "
                f"L_den={adapter.w84_model._last_denoise_loss_value:.4f} | "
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
                    val_tokens_budget=shard0_val_tokens,
                    batch_size=eval_mb,
                    seq_len=seq_len,
                )
                sd_m = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
            finally:
                ema_tracker.restore_hot_weights(bk_slow)

            if m_tok >= int(0.55 * cfg.target_tokens):
                soup_anchor_states.append((f"milestone_{m_tag}_slowema", sd_m))
            else:
                del sd_m

            milestone_reports.append(
                {
                    "milestone_tokens_M": round(m_tok / 1.0e6, 1),
                    "actual_tokens_M": round(consumed_tokens / 1.0e6, 3),
                    "official_10m_shard0_t1024": m_off,
                }
            )
            print(
                f"  *** [MILESTONE {m_tag.upper()} OFFICIAL 10.49M SHARD-0 (SlowEMA)] "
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
    off_t1024_single = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=shard0_val_tokens,
        batch_size=eval_mb,
        seq_len=seq_len,
    )
    off_t1024_best = off_t1024_single
    soup_report: dict[str, Any] = {"status": "disabled"}

    if soup_anchor_states:
        soup_report, best_soup_sd = _certify_inmemory_trajectory_soup(
            adapter=adapter,
            anchor_states=soup_anchor_states,
            sd_final=sd_final,
            x_xray=x_xray,
            y_xray=y_xray,
            shard0_path=shard0_path,
            shard0_val_tokens=shard0_val_tokens,
            seq_len=seq_len,
        )
        if best_soup_sd is not None and "official_10m_shard0_t1024_soup" in soup_report:
            soup_cand = soup_report["official_10m_shard0_t1024_soup"]
            if soup_cand["official_shard0_val_ce"] < off_t1024_single["official_shard0_val_ce"]:
                off_t1024_best = soup_cand
                sd_final = best_soup_sd

    final_ckpt = DEFAULT_W84_CKPT_DIR / f"{cfg.run_key}_best_certified.pt"
    torch.save(
        {
            "run_key": cfg.run_key,
            "w84_diffusion_spec": asdict(cfg.diff_spec),
            "tokens_consumed": consumed_tokens,
            "official_10m_shard0": off_t1024_best,
            "state_dict": sd_final,
        },
        final_ckpt,
    )

    xray_report = compute_stratified_nat_gap_xray(
        adapter, x_xray, y_xray, decile_map, ref_profile=None, micro_batch=eval_mb
    )
    denoise_diag = adapter.w84_model.inspect_conditional_denoising_and_geodesic_telemetry(
        x_xray[: min(8, int(x_xray.size(0)))],
        y_xray[: min(8, int(y_xray.size(0)))],
        micro_batch=min(4, eval_mb),
    )
    copy_schur_diag = audit_wave79_copy_and_schur_diagnostics(
        adapter, x_xray[:eval_mb], y_xray[:eval_mb], decile_map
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
    logger.inner.completed = True
    logger.log_official_shard0(
        step=step,
        metrics={
            "tokens_M": round(consumed_tokens / 1.0e6, 3),
            "compute_tflops": compute_active_dense_tflops(
                active_bd.active_dense_params_m, consumed_tokens / 1.0e6
            ),
            "tau_progress": 1.0,
            "val_ce": off_t1024_best["official_shard0_val_ce"],
            "top1_acc": off_t1024_best["official_shard0_top1_pct"],
            "tok_per_s": avg_tps,
        },
    )

    summary = {
        "status": "ok",
        "completed": True,
        "run_key": cfg.run_key,
        "diff_spec": {
            "num_layers": cfg.diff_spec.num_layers,
            "complex_dim": cfg.diff_spec.complex_dim,
            "seq_len": seq_len,
            "hash_prior_mode": cfg.diff_spec.hash_prior_mode.value,
            "lindblad_mode": cfg.diff_spec.lindblad_mode.value,
            "refinement_mode": cfg.diff_spec.refinement_mode.value,
        },
        "total_params": int(p_info["total_params"]),
        "trunk_params": int(p_info["trunk_params"]),
        "vocab_params": int(p_info["vocab_params"]),
        "steps_executed": step,
        "tokens_M": round(consumed_tokens / 1.0e6, 3),
        "tok_per_s": round(avg_tps, 1),
        "wall_min": round(train_wall_s / 60.0, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "val_ce": off_t1024_best["official_shard0_val_ce"],
        "official_10m_shard0_t1024_single": off_t1024_single,
        "official_10m_shard0_t1024": off_t1024_best,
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
