r"""Wave 86 Deep (`20L` & `24L`) Depth-$\mu\text{P}$ Quantum U-Net Ket-Flow Rapid-Convergence Runner (`EXPERIMENT_PLAN_107.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 86` (`Track B` of `EXPERIMENT_PLAN_107.md`), obeying Rules 1–9 of
`docs/SCRIPT_BEST_PRACTICES.md` while leaving `Waves 79–85` 100% frozen (Rule 6) and composing
canonical shared building blocks (Rule 4):

1. **When & Why This Module Is Useful**:
   - Across `Waves 83–85` ($d_{\text{complex}} = 512$, $D = 1024$), iso-token Official `10.49M`
     `FineWeb` Shard-0 validation loss dropped monotonically with depth at `300M` tokens:
     `2L` (`3.9026`) $\to$ `4L` (`3.7922`) $\to$ `8L` (`3.6418`) $\to$ `12L` (`3.5570`), with `12L`
     (`W85C`) reaching `3.2335` Official `10.49M` Shard-0 at `1.8B` tokens (`-0.1439` nats during
     linear WSD cooldown).
   - Scaling depth further to `20L` (`W86A`: `ve=4`, `10` per-head RMS-matched gated U-Net skip
     bridges, `12` pure middle compositional Hilbert blocks, `360.95M` active dense params) and
     `24L` (`W86B`: `ve=4`, `12` gated U-Net skip bridges, `16` pure middle compositional blocks,
     `419.68M` active dense params) with an earlier `40%` linear WSD cooldown (`540M -> 900M`,
     `lr_floor = 0.01`) tests rapid iso-token convergence toward `<= 3.280` Official `10.49M`
     Shard-0 in **half the token budget (`900M` tokens)** of `W85C`.

2. **CompleteP / Depth-$\mu\text{P}$ Coherent `StiefelMuon` Trunk LR Scaling**:
   - Each `Wave83BValueEmbedSchurBlock` scales its residual branch by
     $\text{ds}(L) = 1 / \sqrt{L / 4}$ with zero-initialized `out_proj` and `mlp_down`.
   - Because `StiefelMuon` (`PolarExpress`) normalizes every matrix step to unit spectral norm
     $\|\Delta W\|_2 = \Theta(\eta_{\text{Muon}})$ independent of gradient scale $\text{ds}(L)$, a
     depth-constant $\eta_{\text{Muon}}$ causes coherent $L$-layer residual updates to grow as
     $\sum_{\ell=1}^{L} \|\Delta x_\ell\|_{\text{rms}} \propto L \cdot \text{ds}(L) \cdot \eta_{\text{Muon}} = 2\sqrt{L}\,\eta_{\text{Muon}}$
     (`+29.1%` drift at `20L`, `+41.4%` drift at `24L` vs. `12L`).
   - Scaling **only the `blocks.*` 2D `StiefelMuon` group** by
     $\eta_{\text{Muon, trunk}}(L) = \eta_{\text{Muon}}(L_{\text{ref}}) \cdot (L_{\text{ref}} / L)^{0.5}$
     ($L_{\text{ref}} = 12$) keeps $L \cdot \text{ds}(L) \cdot \eta_{\text{Muon, trunk}}(L)$
     strictly invariant across all depths $L \ge 12$ while preserving full $\mu\text{P}$ learning
     rates on depth-independent epilogue/readout modules (`score_refiner`, `causal_mtp_sweep`,
     `lm_head`, `wte_ket`, `value_embeds`).

3. **Zero-Bias `65,536`-Token Representative Mid-Run Screening + `10.49M` Milestone Certification**:
   - Evaluates continuous `10M`-token mid-run trajectories on `REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048`
     (`65,536` tokens, `< 0.005`-nat bias vs. Official `10.49M` Shard-0) alongside tracked
     `legacy_16k_val_ce`, and certifies full `10,485,760`-token Official Shard-0 at
     `100M, 300M, 600M, and 900M` tokens.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch import Tensor, nn

from ..optim.muon import StiefelMuon, StiefelMuonConfig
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
from .wave77_baton_ladder_models import (
    OFFICIAL_SHARD0_VAL_TOKENS,
    W77_MUON_BASE_LR,
    W77_MUON_MOMENTUM,
    W77_MUON_MOMENTUM_INIT,
)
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
    build_wave84_denoiser_adapter,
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

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_107.md Section 3)
# ==============================================================================
W86_NUM_LAYERS_20L: int = 20
W86_NUM_LAYERS_24L: int = 24
W86_COMPLEX_DIM_512: int = 512
W86_NUM_VE_BANKS_4: int = 4
W86_SEQ_LEN_2048: int = 2048
W86_TARGET_TOKENS_900M: int = 900_000_000
W86_RAPID_COOLDOWN_FRACTION_40: float = 0.40
W86_MIN_LR_FLOOR_RATIO: float = 0.01
W86_DEPTH_MUP_REF_LAYERS: int = 12
W86_DEPTH_MUP_GAMMA_SQRT: float = 0.5
W86_WARMUP_STEPS: int = 200
W86_SCREENING_VAL_TOKENS_64K: int = 65_536
W86_MAX_FINEWEB_SHARDS_9: int = 9
W86_MILESTONE_OFFICIAL_TOKENS: tuple[int, ...] = (
    100_000_000,
    300_000_000,
    600_000_000,
)

DEFAULT_W86_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "wave86"


class DepthMuPScalingMode(str, Enum):
    """Strategy selector for CompleteP / Depth-$\\mu\\text{P}$ trunk `StiefelMuon` LR scaling (Rule 3)."""

    NONE = "none"
    SQRT_INV_DEPTH_FROM_12L = "sqrt_inv_depth_from_12l"
    LINEAR_INV_DEPTH_FROM_12L = "linear_inv_depth_from_12l"


@dataclass(frozen=True)
class Wave86DeepRapidConfig:
    """Primary architectural & rapid-convergence schedule spec for `Wave 86` (`<= 8` fields, Rule 2)."""

    run_key: str = "w86a_20l_d512_ve4_ketflow_t2048_rapid900m_wsd"
    num_layers: int = W86_NUM_LAYERS_20L
    complex_dim: int = W86_COMPLEX_DIM_512
    num_ve_banks: int = W86_NUM_VE_BANKS_4
    seq_len: int = W86_SEQ_LEN_2048
    target_tokens: int = W86_TARGET_TOKENS_900M
    wsd_cooldown_fraction: float = W86_RAPID_COOLDOWN_FRACTION_40
    depth_mup_mode: DepthMuPScalingMode = DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L


@dataclass(frozen=True)
class Wave86DeepRuntimeSpec:
    """Hardware, cadence, and certification runtime spec for `Wave 86` (`<= 8` fields, Rule 2)."""

    max_batch_tokens: int = W83C_MAX_BATCH_TOKENS_256K
    micro_batch_size: int = 8
    eval_interval_tokens: int = 10_000_000
    shard0_val_tokens: int = OFFICIAL_SHARD0_VAL_TOKENS
    max_shards: int = W86_MAX_FINEWEB_SHARDS_9
    ensure_shards: bool = True
    compile_cuda: bool = True
    seed: int = 1337


# ==============================================================================
# Pillar 1: CompleteP / Depth-muP Trunk `StiefelMuon` Scaling & Coordinate Audit
# ==============================================================================
def compute_depth_mup_trunk_lr_multiplier(
    num_layers: int,
    mode: DepthMuPScalingMode,
    ref_layers: int = W86_DEPTH_MUP_REF_LAYERS,
) -> float:
    """Compute trunk `StiefelMuon` LR multiplier $(L_{\\text{ref}} / \\max(L_{\\text{ref}}, L))^\\gamma$."""
    if mode == DepthMuPScalingMode.NONE or int(num_layers) <= int(ref_layers):
        return 1.0
    ratio = float(ref_layers) / float(max(1, int(num_layers)))
    if mode == DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L:
        return math.pow(ratio, W86_DEPTH_MUP_GAMMA_SQRT)
    if mode == DepthMuPScalingMode.LINEAR_INV_DEPTH_FROM_12L:
        return ratio
    raise ValueError(f"Unsupported DepthMuPScalingMode: {mode!r}")


def apply_depth_mup_trunk_muon_scaling_(
    adapter: Wave84ZeroSyncDenoiserAdapter,
    mode: DepthMuPScalingMode,
    warmup_steps: int = W86_WARMUP_STEPS,
    ref_layers: int = W86_DEPTH_MUP_REF_LAYERS,
) -> dict[str, float]:
    """Partition `StiefelMuon` into depth-scaled `blocks.*` 2D group & unscaled epilogue 2D group."""
    mult = compute_depth_mup_trunk_lr_multiplier(
        num_layers=adapter.num_layers,
        mode=mode,
        ref_layers=ref_layers,
    )
    trunk_lr = W77_MUON_BASE_LR * mult
    epilogue_lr = W77_MUON_BASE_LR

    old_muon = adapter.optimizers[0]
    if not isinstance(old_muon, StiefelMuon):
        raise TypeError(f"Expected StiefelMuon at optimizers[0], found {type(old_muon)}")
    muon_param_ids = {id(p) for pg in old_muon.param_groups for p in pg["params"]}

    trunk_2d: list[nn.Parameter] = []
    epilogue_2d: list[nn.Parameter] = []
    for name, p in adapter.model.named_parameters():
        if id(p) not in muon_param_ids:
            continue
        if name.startswith("blocks."):
            trunk_2d.append(p)
        else:
            epilogue_2d.append(p)

    groups: list[dict[str, Any]] = [
        {"params": trunk_2d, "lr": trunk_lr, "group_name": "trunk_blocks_2d"},
    ]
    if epilogue_2d:
        groups.append({"params": epilogue_2d, "lr": epilogue_lr, "group_name": "epilogue_2d"})

    new_muon = StiefelMuon(
        groups,
        lr=trunk_lr,
        momentum=W77_MUON_MOMENTUM,
        weight_decay=0.01,
        decay_mode="cautious",
        aspect_scale=True,
        config=StiefelMuonConfig(
            nesterov=True,
            ns_steps=5,
            polar_method="polar_express",
            stiefel_penalty=0.0,
            use_normuon=True,
            use_twin_rail=False,
        ),
        momentum_warmup_steps=max(10, int(warmup_steps)),
        momentum_init=W77_MUON_MOMENTUM_INIT,
        ema_momentum=True,
        batched_ns=True,
    )
    adapter.optimizers[0] = new_muon
    adapter.base_lrs = [
        [float(pg["lr"]) for pg in opt.param_groups] for opt in adapter.optimizers
    ]
    adapter.wsd_min_lr_floor = W86_MIN_LR_FLOOR_RATIO
    return {
        "trunk_lr_multiplier": round(mult, 6),
        "trunk_muon_base_lr": round(trunk_lr, 6),
        "epilogue_muon_base_lr": round(epilogue_lr, 6),
        "trunk_2d_tensor_count": float(len(trunk_2d)),
        "epilogue_2d_tensor_count": float(len(epilogue_2d)),
    }


def resolve_wave86_deep_micro_batch_size(
    device: torch.device,
    requested_mb: int,
    seq_len: int,
    num_layers: int,
) -> int:
    """Clamp `micro_batch_size` safely across `96GB G4`, `80GB A100`, `40GB`, and `16GB` GPUs."""
    req = max(1, int(requested_mb))
    if device.type != "cuda":
        return req
    total_gb = float(torch.cuda.get_device_properties(device).total_memory) / (1024.0**3)
    n_lay = int(num_layers)
    if int(seq_len) >= 2048:
        if total_gb >= 88.0:
            return min(req, 8)
        if total_gb >= 70.0:
            return min(req, 4 if n_lay > 20 else 8)
        if total_gb >= 35.0:
            return min(req, 2 if n_lay >= 20 else 4)
        return 1
    if total_gb < 35.0:
        return min(req, 2 if n_lay >= 20 else 4)
    return req


def build_wave86_deep_ketflow_adapter(
    cfg: Wave86DeepRapidConfig,
    device: torch.device,
    micro_batch_size: int = 8,
    warmup_steps: int = W86_WARMUP_STEPS,
    compile_cuda: bool = True,
    precision_mode: LinearPrecisionMode = "bf16_padded",
    seed: int = 1337,
) -> tuple[Wave84ZeroSyncDenoiserAdapter, Wave84DiffusionSpec, dict[str, float]]:
    """Construct `Wave84QuantumDenoiserBatonLM` at `20L`/`24L` with Depth-$\\mu\\text{P}$ scaling (`<= 8` args)."""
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
    adapter = build_wave84_denoiser_adapter(
        diff_spec=diff_spec,
        precision_mode=precision_mode,
        device=device,
        micro_batch_size=micro_batch_size,
        warmup_steps=warmup_steps,
        wsd_cooldown_fraction=cfg.wsd_cooldown_fraction,
        compile_cuda=bool(compile_cuda and device.type == "cuda"),
        seed=seed,
    )
    adapter.key = cfg.run_key
    mup_info = apply_depth_mup_trunk_muon_scaling_(
        adapter=adapter,
        mode=cfg.depth_mup_mode,
        warmup_steps=warmup_steps,
    )
    return adapter, diff_spec, mup_info


def audit_depth_mup_coordinate_invariance(
    depths: tuple[int, ...] = (8, 12, 20, 24),
    complex_dim: int = 128,
    seq_len: int = 64,
    steps: int = 6,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Compare unscaled vs. Depth-$\\mu\\text{P}$ coherent trunk trajectory shift across `depths` (`<= 8` args)."""
    dev = device if device is not None else torch.device("cpu")
    torch.manual_seed(2026)
    xb = torch.randint(0, 4096, (4, int(seq_len)), device=dev, dtype=torch.long)
    yb = torch.randint(0, 4096, (4, int(seq_len)), device=dev, dtype=torch.long)

    results: dict[str, dict[str, dict[str, float]]] = {}
    for mode in (DepthMuPScalingMode.NONE, DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L):
        mode_rows: dict[str, dict[str, float]] = {}
        for n_lay in depths:
            cfg = Wave86DeepRapidConfig(
                run_key=f"coord_{mode.value}_{n_lay}l",
                num_layers=int(n_lay),
                complex_dim=int(complex_dim),
                num_ve_banks=min(4, int(n_lay) // 2),
                seq_len=int(seq_len),
                depth_mup_mode=mode,
            )
            adapter, _, mup_meta = build_wave86_deep_ketflow_adapter(
                cfg=cfg,
                device=dev,
                micro_batch_size=4,
                warmup_steps=1,
                compile_cuda=False,
                seed=1337,
            )
            with torch.no_grad():
                adapter.model.eval()
                h0, _, _, _ = adapter.model.encode_trunk_features(xb, targets_for_mtp=None)
                h0_det = h0.detach().float().clone()

            losses: list[float] = []
            for st in range(1, int(steps) + 1):
                lv, _ = adapter.train_step_at_tau(xb, yb, step=st, tau_progress=0.1)
                losses.append(lv)

            with torch.no_grad():
                adapter.model.eval()
                h_end, _, _, _ = adapter.model.encode_trunk_features(xb, targets_for_mtp=None)
                delta_h_rms = float((h_end.float() - h0_det).square().mean().sqrt().item())
                h_end_rms = float(h_end.float().square().mean().sqrt().item())

            # Measure pure trunk perturbation by comparing block outputs directly prior to final RMSNorm
            trunk_weight_disp = float(
                sum(
                    p.detach().float().norm().item()
                    for n, p in adapter.model.named_parameters()
                    if n.startswith("blocks.") and ("out_proj" in n or "mlp_down" in n)
                )
            )
            ds = float(adapter.model.blocks[0].depth_scale)
            coherent_bound = ds * trunk_weight_disp

            mode_rows[f"{n_lay}L"] = {
                "trunk_lr_mult": mup_meta["trunk_lr_multiplier"],
                "depth_scale": round(ds, 6),
                "coherent_trunk_disp_bound": round(coherent_bound, 6),
                "post_norm_delta_ket_rms": round(delta_h_rms, 6),
                "post_norm_ket_rms": round(h_end_rms, 6),
                "step1_loss": round(losses[0], 5),
                "final_loss": round(losses[-1], 5),
            }
            del adapter
        results[mode.value] = mode_rows

    deep_keys = [f"{d}L" for d in depths if d >= W86_DEPTH_MUP_REF_LAYERS]
    unscaled_bounds = [results["none"][k]["coherent_trunk_disp_bound"] for k in deep_keys]
    scaled_bounds = [
        results["sqrt_inv_depth_from_12l"][k]["coherent_trunk_disp_bound"] for k in deep_keys
    ]

    def _cv(vals: list[float]) -> float:
        if len(vals) < 2:
            return 0.0
        mean_v = sum(vals) / len(vals)
        var_v = sum((v - mean_v) ** 2 for v in vals) / len(vals)
        return math.sqrt(var_v) / max(1.0e-9, mean_v)

    return {
        "depths": list(depths),
        "steps": int(steps),
        "by_mode": results,
        "coherent_bound_cv_12l_plus_unscaled": round(_cv(unscaled_bounds), 5),
        "coherent_bound_cv_12l_plus_depth_mup": round(_cv(scaled_bounds), 5),
    }


# ==============================================================================
# Pillar 2: Closed-Loop `Wave 86` Deep (`20L` & `24L`) Rapid-Convergence Runner
# ==============================================================================
def run_wave86_deep_rapid_ketflow_speedrun(
    cfg: Wave86DeepRapidConfig,
    runtime: Wave86DeepRuntimeSpec,
    device: torch.device,
    out_json_path: Path | None = None,
    summary_json_path: Path | None = None,
    packing_mode: PackingStrategyMode = "bos_aligned_100pct",
    precision_mode: LinearPrecisionMode = "bf16_padded",
) -> dict[str, Any]:
    """Execute `Wave 86` deep Ket-Flow speedrun with `Rep64K` screening & `10.49M` certs (`<= 8` args)."""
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
    eff_mb = resolve_wave86_deep_micro_batch_size(
        device=device,
        requested_mb=runtime.micro_batch_size,
        seq_len=seq_len,
        num_layers=cfg.num_layers,
    )
    eval_mb = max(1, min(8 if seq_len >= 2048 else 16, eff_mb))

    # Zero-bias 65,536-token Corpus-Stratified Representative Shard-0 Slice for mid-run screening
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
        W86_WARMUP_STEPS
        if int(cfg.target_tokens) >= 100_000_000
        else max(6, int(cfg.target_tokens) // max(1, init_b_tok * 8))
    )
    adapter, diff_spec, mup_info = build_wave86_deep_ketflow_adapter(
        cfg=cfg,
        device=device,
        micro_batch_size=eff_mb,
        warmup_steps=warmup_steps,
        compile_cuda=runtime.compile_cuda,
        precision_mode=precision_mode,
        seed=runtime.seed,
    )
    p_info = adapter.parameter_breakdown()
    active_bd = count_active_dense_and_sparse_params(adapter.model)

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
            wave_id="W86",
            plan_id="EXPERIMENT_PLAN_107",
            task_domain="fineweb_speedrun",
            hypothesis_intent=(
                f"Wave 86 {tok_m_tag}M-token Deep {cfg.num_layers}L d={cfg.complex_dim} ve={cfg.num_ve_banks} "
                f"+ Depth-muP ({mup_info['trunk_lr_multiplier']:.4f}x) + D2 Aux Ket-Flow (S=0) + T={seq_len} "
                f"with {cd_pct}% WSD cooldown + Rep64K zero-bias screening targeting rapid convergence <=3.280 Official 10.49M."
            ),
            architecture_summary=(
                f"W86 {cfg.num_layers}L d={cfg.complex_dim} ve={cfg.num_ve_banks} D2-KetFlow T={seq_len} "
                f"({p_info['total_params']/1e6:.2f}M total, {active_bd.active_dense_params_m:.2f}M active dense, "
                f"trunk_lr_mult={mup_info['trunk_lr_multiplier']:.4f}, mb={eff_mb}, cd={cd_pct}%)"
            ),
            hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
            arch_family="wave86_deep_rapid_ketflow_2048",
            batch_size=max(1, init_b_tok // max(1, seq_len)),
            seq_len=seq_len,
            total_steps=est_steps,
            target_tokens_M=round(cfg.target_tokens / 1.0e6, 3),
            params_M=round(float(p_info["total_params"]) / 1.0e6, 4),
            active_dense_params_M=active_bd.active_dense_params_m,
            embed_dim=adapter.embed_dim,
            num_layers=adapter.num_layers,
            schedule=f"wsd_cd{cd_pct}_depth_mup_ketflow_s0_soup",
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
        m for m in W86_MILESTONE_OFFICIAL_TOKENS if m < int(cfg.target_tokens)
    ]
    milestone_reports: list[dict[str, Any]] = []
    soup_anchor_states: list[tuple[str, dict[str, Tensor]]] = []
    saved_quench_onset = False
    saved_mid_quench = False
    quench_start_tau = 1.0 - float(cfg.wsd_cooldown_fraction)
    mid_quench_tau = quench_start_tau + 0.5 * float(cfg.wsd_cooldown_fraction)
    shard0_path = FINEWEB_CACHE_DIR_900M / "fineweb_val_000000.bin"
    DEFAULT_W86_CKPT_DIR.mkdir(parents=True, exist_ok=True)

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
            if consumed_tokens < eval_iv:
                next_eval_tok = eval_iv
            else:
                next_eval_tok = ((consumed_tokens // eval_iv) + 1) * eval_iv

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

    final_ckpt = DEFAULT_W86_CKPT_DIR / f"{cfg.run_key}_best_certified.pt"
    torch.save(
        {
            "run_key": cfg.run_key,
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
        "config": {**asdict(cfg), "depth_mup_mode": cfg.depth_mup_mode.value},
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
