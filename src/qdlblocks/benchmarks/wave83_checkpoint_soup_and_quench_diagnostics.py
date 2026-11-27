"""Wave 83A Riemannian Spectral Checkpoint Soup & Branched Micro-Quench Engine (`EXPERIMENT_PLAN_103.md`).

Provenance & Mathematical Rationale
-----------------------------------
Promotes `scripts/checkpoint_quench_branch_and_soup_evaluator.py` from `scripts/TOOLING_BACKLOG.md`
into reusable library building blocks obeying Rules 1–9 of `docs/SCRIPT_BEST_PRACTICES.md` while
leaving `Waves 79–82` 100% frozen (Rule 6) and centralizing polymorphic checkpoint loading (Rule 4):

1. **Shared Polymorphic Checkpoint Loader (`load_quantum_baton_checkpoint_polymorphic`)**:
   - Loads any saved `Wave 79`, `Wave 80`, `Wave 81`, or `Wave 82` `.pt` checkpoint (`50,257` or
     `50,304` Tensor-Core vocabulary, standard or `RMSMatched` Complementary Schur, eager or
     compiled post-trunk epilogue) into a ready-to-evaluate `(model, adapter, meta)` triple.
2. **Riemannian Spectral-Envelope Retraction Soup (`interpolate_state_dicts_riemannian_or_linear`)**:
   - Standard Euclidean averaging $M(\\alpha) = (1 - \\alpha) W_A + \\alpha W_B$ across checkpoints
     separated by finite Stiefel chordal angle attenuates singular values by $\\cos(\\theta_i / 2)$.
   - `riemannian_spectral` soup computes $M(\\alpha) = U \\Sigma_{\\text{chord}} V^\\top$ (partitioning
     `qkv_proj` into its `3` `(D, D)` Q/K/V operators) and transports the exact interpolated
     singular-value envelope $\\sigma_\\star(\\alpha) = (1 - \\alpha)\\sigma(W_A) + \\alpha\\sigma(W_B)$
     onto $U \\operatorname{diag}(\\sigma_\\star(\\alpha)) V^\\top$, while applying row-wise norm-matched
     spherical transport on token embeddings (`wte_ket`, `lm_head`).
3. **Zero-Shock Preconditioned Branched Micro-Quench (`run_checkpoint_branched_micro_quench`)**:
   - Preconditions fresh `StiefelMuon` (`momentum_buffer`, `NorMuon` `lane_energy`) and `Adam`
     (`exp_avg`, `exp_avg_sq`) buffers for `W83_QUENCH_PRECOND_STEPS = 4` real `FineWeb` batches at
     `lr = 0.0, stiefel_penalty = 0.0` (`max_weight_diff == 0.0`) before linearly annealing
     `start_lr_scale -> 0.0` with `float32` `TokenInvariantForeachEMATracker`.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
import time
from typing import Any, Literal

import torch
from torch import Tensor
import torch.nn.functional as F

from .architecture_mechanistic_probes import evaluate_quick_ce_and_top1
from .architecture_xray_diagnostics import (
    REPO_ROOT,
    VALID_FINEWEB_VOCAB_SIZE,
)
from .wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from .wave79_fused_schur_and_induction_baton import (
    FusedUnifiedBatonConfig,
    build_wave79_mup_optimizers,
)
from .wave80_head_specialization_and_pareto_diagnostics import (
    load_wave79_or_wave80_checkpoint_model,
)
from .wave80_scaling_runner import evaluate_wave80_chunked_official_shard0_validation
from .wave80_wide_longctx_schur_baton import (
    W80_LONG_SEQ_LEN,
    Wave80ScaleVariantKind,
    Wave80WideAdapter,
)
from .wave81_fp8_and_bos_packed_baton import (
    BOSAlignedMultiShardStreamer,
    LinearPrecisionMode,
    Wave81AcceleratedBatonLM,
    Wave81AcceleratedConfig,
    Wave81ScheduledBatchAdapter,
    discover_available_fineweb_shards,
)
from .wave82_deep_wide_900m_baton import (
    W82_D512_8L_MICRO_BATCH_T1024,
    Wave82CompiledEpilogueBatonLM,
    Wave82ZeroSyncDeepAdapter,
)
from .wave82_thermal_batch_controller_and_dist_muon import (
    TokenInvariantForeachEMATracker,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_103.md Section 3)
# ==============================================================================
W83_SOUP_DEFAULT_ALPHAS: tuple[float, ...] = (0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 0.92, 1.0)
W83_SOFTCAP_CALIBRATION_GRID: tuple[float, ...] = (16.0, 18.0, 20.0, 22.5, 25.0)
W83_LOGIT_TEMP_GRID: tuple[float, ...] = (0.94, 0.97, 1.00, 1.03, 1.06)
W83_QUENCH_PRECOND_STEPS: int = 4
W83_DEFAULT_MICRO_QUENCH_TOKENS: int = 8_388_608
W83_TAIL_POLISH_START_LR_SCALE: float = 0.10
W83_MIDCRUISE_QUENCH_START_LR_SCALE: float = 0.65
W83_SVD_EPS: float = 1.0e-8
W83_VOCAB_ROW_THRESHOLD: int = 4096

SoupGeometryMode = Literal["linear", "riemannian_spectral"]


@dataclass(frozen=True)
class MicroQuenchSpec:
    """Configuration for zero-shock checkpoint branched micro-quench (`<= 8` fields, Rule 2)."""

    quench_tokens: int = W83_DEFAULT_MICRO_QUENCH_TOKENS
    batch_tokens: int = 65_536
    start_lr_scale: float = W83_TAIL_POLISH_START_LR_SCALE
    end_lr_scale: float = 0.0
    precond_steps: int = W83_QUENCH_PRECOND_STEPS
    eval_interval_steps: int = 32
    shard_offset_index: int = 8
    save_quenched_path: Path | None = None


# ==============================================================================
# Pillar 1: Shared Polymorphic Quantum Baton Checkpoint Loader (Rule 4)
# ==============================================================================
def load_quantum_baton_checkpoint_polymorphic(
    ckpt_path: Path,
    device: torch.device,
    compile_backbone: bool = False,
    compile_epilogue: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load any `Wave 79–83B` `.pt` checkpoint into `(model, eval_or_train_adapter, metadata)` (`<= 8` args)."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "precision_mode" in raw:
        sd: dict[str, Tensor] = raw["model_state_dict"]
        c_dim = int(raw["complex_dim"])
        n_lay = int(raw["num_layers"])
        seq_len = int(raw.get("seq_len", W80_LONG_SEQ_LEN))
        variant_str = str(raw.get("variant", "w82_s4_d512_8l_t1024"))
        prec_mode: LinearPrecisionMode = raw["precision_mode"]
        rms_schur = bool(raw.get("rms_matched_schur", True))

        cfg = FusedUnifiedBatonConfig(
            vocab_size=VALID_FINEWEB_VOCAB_SIZE if int(sd["wte_ket.weight"].size(0)) > VALID_FINEWEB_VOCAB_SIZE else int(sd["wte_ket.weight"].size(0)),
            complex_dim=c_dim,
            num_layers=n_lay,
            schur_mode="in_attn_head_pair",
            use_horizon_mtp_mps=any(k.startswith("causal_mtp_sweep.") for k in sd),
            attn_backend="auto_flex",
            compile_backbone=compile_backbone,
        )
        proxy_w80 = (
            Wave80ScaleVariantKind.S3_D512_6L_T1024
            if c_dim >= 512
            else Wave80ScaleVariantKind.S2_D384_6L_T1024
        )
        w81_cfg = Wave81AcceleratedConfig(
            base_variant=proxy_w80,
            precision_mode=prec_mode,
            rms_matched_schur=rms_schur,
            compile_backbone=compile_backbone,
            num_layers_override=n_lay,
        )
        w83b_meta = raw.get("w83b_arch_spec")
        is_w83b = isinstance(w83b_meta, dict) or str(raw.get("run_key", "")).startswith("w83b_")
        is_w82 = variant_str.startswith("w82_") or str(raw.get("run_key", "")).startswith("w82_")
        mb = W82_D512_8L_MICRO_BATCH_T1024 if c_dim >= 512 else 8

        if is_w83b:
            from .wave82_deep_wide_900m_baton import Wave82ScaleVariantKind
            from .wave83b_value_embed_and_gated_unet_baton import (
                BosonActivationKind,
                UNetSkipRoutingKind,
                Wave83BArchSpec,
                Wave83BValueEmbedGatedUNetBatonLM,
                Wave83BZeroSyncDeepAdapter,
                build_wave83b_mup_optimizers,
            )

            spec_d = w83b_meta if isinstance(w83b_meta, dict) else {}
            arch_spec = Wave83BArchSpec(
                scale_variant=Wave82ScaleVariantKind(
                    str(spec_d.get("scale_variant", variant_str))
                ),
                boson_activation=BosonActivationKind(
                    str(spec_d.get("boson_activation", "monotone_leaky_boson"))
                ),
                unet_skip_mode=UNetSkipRoutingKind(
                    str(spec_d.get("unet_skip_mode", "rms_matched_head_gated"))
                ),
                num_ve_banks=int(spec_d.get("num_ve_banks", 3)),
                precision_mode=prec_mode,
                compile_backbone=compile_backbone,
                compile_epilogue=compile_epilogue,
                wsd_min_lr_floor=float(spec_d.get("wsd_min_lr_floor", 0.01)),
            )
            model: Any = Wave83BValueEmbedGatedUNetBatonLM(
                cfg=cfg, w81_cfg=w81_cfg, arch_spec=arch_spec
            )
            model.load_state_dict(sd, strict=True)
            model.to(device).eval()
            if compile_backbone and device.type == "cuda":
                model.enable_compilation()
            opts = build_wave83b_mup_optimizers(model, warmup_steps=1)
            adapter: Any = Wave83BZeroSyncDeepAdapter(
                key=str(raw.get("run_key", ckpt_path.stem)),
                label=f"{variant_str} ({arch_spec.boson_activation.value}, ve={arch_spec.num_ve_banks})",
                model=model,
                optimizers=opts,
                device=device,
                micro_batch_size=mb,
                wsd_min_lr_floor=arch_spec.wsd_min_lr_floor,
            )
            adapter.warmup_steps = 0
        elif is_w82:
            cfg_w82 = FusedUnifiedBatonConfig(
                vocab_size=int(sd["wte_ket.weight"].size(0)),
                complex_dim=c_dim,
                num_layers=n_lay,
                schur_mode="in_attn_head_pair",
                use_horizon_mtp_mps=any(k.startswith("causal_mtp_sweep.") for k in sd),
                attn_backend="auto_flex",
                compile_backbone=compile_backbone,
            )
            model = Wave82CompiledEpilogueBatonLM(
                cfg_w82, w81_cfg, compile_epilogue=compile_epilogue
            )
            model.load_state_dict(sd, strict=True)
            model.to(device).eval()
            if compile_backbone and device.type == "cuda":
                model.enable_compilation()
            opts = build_wave79_mup_optimizers(model, warmup_steps=1)
            adapter = Wave82ZeroSyncDeepAdapter(
                key=str(raw.get("run_key", ckpt_path.stem)),
                label=f"{variant_str} ({prec_mode})",
                model=model,
                optimizers=opts,
                device=device,
                micro_batch_size=mb,
            )
            adapter.warmup_steps = 0
        else:
            cfg_w81 = FusedUnifiedBatonConfig(
                vocab_size=int(sd["wte_ket.weight"].size(0)),
                complex_dim=c_dim,
                num_layers=n_lay,
                schur_mode="in_attn_head_pair",
                use_horizon_mtp_mps=any(k.startswith("causal_mtp_sweep.") for k in sd),
                attn_backend="auto_flex",
                compile_backbone=compile_backbone,
            )
            model = Wave81AcceleratedBatonLM(cfg_w81, w81_cfg)
            model.load_state_dict(sd, strict=True)
            model.to(device).eval()
            if compile_backbone and device.type == "cuda":
                model.enable_compilation()
            opts = build_wave79_mup_optimizers(model, warmup_steps=1)
            adapter = Wave81ScheduledBatchAdapter(
                key=str(raw.get("run_key", ckpt_path.stem)),
                label=f"{variant_str} ({prec_mode})",
                model=model,
                optimizers=opts,
                device=device,
                micro_batch_size=mb,
            )

        meta = {
            "checkpoint_path": str(ckpt_path),
            "run_key": str(raw.get("run_key", ckpt_path.stem)),
            "variant": variant_str,
            "precision_mode": prec_mode,
            "rms_matched_schur": rms_schur,
            "w83b_arch_spec": w83b_meta,
            "model_class": model.__class__.__name__,
            "complex_dim": c_dim,
            "real_dim": 2 * c_dim,
            "num_layers": n_lay,
            "seq_len": seq_len,
            "tokens_consumed": int(raw.get("tokens_consumed", 0)),
            "saved_official_shard0": raw.get("official_10m_shard0_t1024")
            or raw.get("official_shard0_eval"),
        }
        return model, adapter, meta

    model, base_meta = load_wave79_or_wave80_checkpoint_model(ckpt_path, device=device)
    opts = build_wave79_mup_optimizers(model, warmup_steps=1)
    adapter = Wave80WideAdapter(
        key=ckpt_path.stem,
        label=str(base_meta["variant"]),
        model=model,
        optimizers=opts,
        device=device,
        micro_batch_size=8,
    )
    return model, adapter, base_meta


# ==============================================================================
# Pillar 2: Riemannian Spectral-Envelope Soup vs. Euclidean Linear Soup
# ==============================================================================
def _svd_spectral_envelope_blend_2d(
    mat_a: Tensor,
    mat_b: Tensor,
    alpha: float,
) -> tuple[Tensor, float]:
    """Blend 2D matrices `(mat_a, mat_b)` preserving exact interpolated singular-value envelope (`<= 8` args)."""
    fa = mat_a.float()
    fb = mat_b.float()
    m_chord = (1.0 - alpha) * fa + alpha * fb
    sig_a = torch.linalg.svdvals(fa)
    sig_b = torch.linalg.svdvals(fb)
    sig_star = (1.0 - alpha) * sig_a + alpha * sig_b
    total_star = float(sig_star.sum().item())
    if total_star < W83_SVD_EPS:
        return m_chord, 0.0

    u_m, sig_chord, vh_m = torch.linalg.svd(m_chord, full_matrices=False)
    shrink_ratio = max(0.0, 1.0 - float(sig_chord.sum().item()) / max(W83_SVD_EPS, total_star))
    blended = (u_m * sig_star.unsqueeze(0)) @ vh_m
    return blended, shrink_ratio


def _rowwise_norm_matched_transport(
    emb_a: Tensor,
    emb_b: Tensor,
    alpha: float,
) -> tuple[Tensor, float]:
    """Interpolate `(V, D)` embedding/detector rows with per-row L2 norm preservation (`<= 8` args)."""
    fa = emb_a.float()
    fb = emb_b.float()
    chord = (1.0 - alpha) * fa + alpha * fb
    norm_a = fa.norm(dim=-1, keepdim=True)
    norm_b = fb.norm(dim=-1, keepdim=True)
    norm_star = (1.0 - alpha) * norm_a + alpha * norm_b
    norm_chord = chord.norm(dim=-1, keepdim=True)

    active = norm_chord > W83_SVD_EPS
    scale = torch.where(active, norm_star / norm_chord.clamp_min(W83_SVD_EPS), torch.ones_like(norm_star))
    out = chord * scale
    total_star = float(norm_star.sum().item())
    shrink = (
        max(0.0, 1.0 - float(norm_chord.sum().item()) / total_star)
        if total_star > W83_SVD_EPS
        else 0.0
    )
    return out, shrink


@torch.no_grad()
def interpolate_state_dicts_riemannian_or_linear(
    sd_a: dict[str, Tensor],
    sd_b: dict[str, Tensor],
    alpha: float,
    mode: SoupGeometryMode = "riemannian_spectral",
    compute_device: torch.device | None = None,
) -> tuple[dict[str, Tensor], dict[str, float]]:
    """Interpolate `(1 - alpha) * sd_a + alpha * sd_b` under `linear` or `riemannian_spectral` (`<= 8` args)."""
    w = float(max(0.0, min(1.0, alpha)))
    if w <= 0.0:
        return {k: v.detach().clone() for k, v in sd_a.items()}, {
            "mean_trunk_sv_shrinkage_rescued": 0.0,
            "mean_vocab_row_norm_shrinkage_rescued": 0.0,
            "num_spectral_matrices": 0.0,
        }
    if w >= 1.0:
        return {k: v.detach().clone() for k, v in sd_b.items()}, {
            "mean_trunk_sv_shrinkage_rescued": 0.0,
            "mean_vocab_row_norm_shrinkage_rescued": 0.0,
            "num_spectral_matrices": 0.0,
        }

    work_dev = compute_device if compute_device is not None else torch.device("cpu")
    out_sd: dict[str, Tensor] = {}
    trunk_shrinks: list[float] = []
    vocab_shrinks: list[float] = []

    for key, t_b in sd_b.items():
        t_a = sd_a[key]
        if not t_b.is_floating_point():
            val_int = round((1.0 - w) * float(t_a.item()) + w * float(t_b.item()))
            out_sd[key] = torch.tensor(val_int, dtype=t_b.dtype, device=t_b.device)
            continue

        is_gate_proj = (
            "ve_gate." in key or "skip_gate_proj." in key or "ctx_gate_proj." in key
        )
        if mode == "linear" or t_b.ndim <= 1 or is_gate_proj:
            lin = (1.0 - w) * t_a.float() + w * t_b.float()
            if key == "online_uni_token_probs":
                lin = lin / lin.sum().clamp_min(W83_SVD_EPS)
            out_sd[key] = lin.to(dtype=t_b.dtype, device=t_b.device)
            continue

        ta_w = t_a.to(work_dev)
        tb_w = t_b.to(work_dev)
        if t_b.ndim == 2 and t_b.size(0) >= W83_VOCAB_ROW_THRESHOLD:
            blended, v_sh = _rowwise_norm_matched_transport(ta_w, tb_w, w)
            vocab_shrinks.append(v_sh)
            out_sd[key] = blended.to(dtype=t_b.dtype, device=t_b.device)
        elif t_b.ndim == 2 and t_b.size(0) == 3 * t_b.size(1) and t_b.size(1) >= 16:
            d_sq = t_b.size(1)
            slices_out: list[Tensor] = []
            for s_idx in range(3):
                sl_a = ta_w[s_idx * d_sq : (s_idx + 1) * d_sq]
                sl_b = tb_w[s_idx * d_sq : (s_idx + 1) * d_sq]
                bl_s, sh_s = _svd_spectral_envelope_blend_2d(sl_a, sl_b, w)
                slices_out.append(bl_s)
                trunk_shrinks.append(sh_s)
            out_sd[key] = torch.cat(slices_out, dim=0).to(dtype=t_b.dtype, device=t_b.device)
        elif t_b.ndim == 2 and min(t_b.shape) >= 4:
            bl_2d, sh_2d = _svd_spectral_envelope_blend_2d(ta_w, tb_w, w)
            trunk_shrinks.append(sh_2d)
            out_sd[key] = bl_2d.to(dtype=t_b.dtype, device=t_b.device)
        elif t_b.ndim == 3 and min(t_b.size(1), t_b.size(2)) >= 4:
            sl_3d: list[Tensor] = []
            for c_idx in range(t_b.size(0)):
                bl_c, sh_c = _svd_spectral_envelope_blend_2d(ta_w[c_idx], tb_w[c_idx], w)
                sl_3d.append(bl_c)
                trunk_shrinks.append(sh_c)
            out_sd[key] = torch.stack(sl_3d, dim=0).to(dtype=t_b.dtype, device=t_b.device)
        else:
            lin = (1.0 - w) * ta_w.float() + w * tb_w.float()
            out_sd[key] = lin.to(dtype=t_b.dtype, device=t_b.device)

    stats = {
        "mean_trunk_sv_shrinkage_rescued": round(
            sum(trunk_shrinks) / max(1, len(trunk_shrinks)), 6
        ),
        "mean_vocab_row_norm_shrinkage_rescued": round(
            sum(vocab_shrinks) / max(1, len(vocab_shrinks)), 6
        ),
        "num_spectral_matrices": float(len(trunk_shrinks)),
    }
    return out_sd, stats


@torch.no_grad()
def evaluate_checkpoint_soup_grid(
    adapter: Any,
    sd_a: dict[str, Tensor],
    sd_b: dict[str, Tensor],
    x_eval: Tensor,
    y_eval: Tensor,
    alphas: tuple[float, ...] = W83_SOUP_DEFAULT_ALPHAS,
    modes: tuple[SoupGeometryMode, ...] = ("linear", "riemannian_spectral"),
) -> dict[str, Any]:
    """Sweep `alphas` across `modes` on `(x_eval, y_eval)` and restore original weights (`<= 8` args)."""
    orig_sd = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
    eval_mb = min(4, int(x_eval.size(0)))
    dev = adapter.device
    records: list[dict[str, Any]] = []

    try:
        for mode in modes:
            for alpha in alphas:
                blended_sd, sh_stats = interpolate_state_dicts_riemannian_or_linear(
                    sd_a, sd_b, alpha=alpha, mode=mode, compute_device=dev
                )
                adapter.model.load_state_dict(blended_sd, strict=True)
                if hasattr(adapter.model, "evaluate_chunked_nll_and_top1"):
                    tot_nll = 0.0
                    tot_ok = 0
                    tot_cnt = 0
                    for b0 in range(0, int(x_eval.size(0)), eval_mb):
                        b1 = min(int(x_eval.size(0)), b0 + eval_mb)
                        xb = x_eval[b0:b1].to(dev)
                        yb = y_eval[b0:b1].to(dev)
                        c_nll, c_ok, c_cnt = adapter.model.evaluate_chunked_nll_and_top1(
                            xb, yb, max_chunk_tokens=1024
                        )
                        tot_nll += c_nll
                        tot_ok += c_ok
                        tot_cnt += c_cnt
                    ce = tot_nll / float(max(1, tot_cnt))
                    top1 = float(tot_ok) / float(max(1, tot_cnt))
                else:
                    ce, top1 = evaluate_quick_ce_and_top1(
                        adapter, x_eval, y_eval, micro_batch=eval_mb
                    )
                records.append(
                    {
                        "mode": mode,
                        "alpha_toward_b": round(float(alpha), 4),
                        "val_ce": round(float(ce), 5),
                        "top1_pct": round(float(top1) * 100.0, 3),
                        **sh_stats,
                    }
                )
    finally:
        adapter.model.load_state_dict(orig_sd, strict=True)

    best_rec = min(records, key=lambda r: r["val_ce"])
    ep_a = next((r for r in records if r["alpha_toward_b"] == 0.0), records[0])
    ep_b = next((r for r in records if r["alpha_toward_b"] == 1.0), records[-1])
    return {
        "endpoint_a_val_ce": ep_a["val_ce"],
        "endpoint_b_val_ce": ep_b["val_ce"],
        "best_soup_candidate": best_rec,
        "soup_gain_vs_best_endpoint_nats": round(
            best_rec["val_ce"] - min(ep_a["val_ce"], ep_b["val_ce"]), 5
        ),
        "grid_records": records,
    }


# ==============================================================================
# Pillar 3: Post-Hoc Softcap & Logit-Scale Calibration Sweep
# ==============================================================================
@torch.no_grad()
def sweep_posthoc_softcap_and_temperature(
    model: Any,
    x_eval: Tensor,
    y_eval: Tensor,
    softcaps: tuple[float, ...] = W83_SOFTCAP_CALIBRATION_GRID,
    logit_scales: tuple[float, ...] = W83_LOGIT_TEMP_GRID,
    micro_batch: int = 4,
) -> dict[str, Any]:
    """Sweep `(softcap, logit_scale)` on pre-softcap combined quantum+copy logits (`<= 8` args)."""
    was_train = model.training
    model.eval()
    dev = next(model.parameters()).device
    bsz, seq_len = x_eval.shape
    mb = max(1, min(int(micro_batch), bsz))
    amp_on = dev.type == "cuda"

    grid_nll: dict[tuple[float, float], float] = {
        (float(c), float(s)): 0.0 for c in softcaps for s in logit_scales
    }
    total_tok = int(y_eval.numel())

    uni_scale = F.softplus(model.uni_prior_logit.float())
    uni_bias = (
        uni_scale * torch.log(model.online_uni_token_probs.detach().float().clamp_min(1.0e-9))
    ).view(1, 1, -1)

    for b0 in range(0, bsz, mb):
        b1 = min(bsz, b0 + mb)
        xb = x_eval[b0:b1].to(dev)
        yb = y_eval[b0:b1].to(dev)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
            x_fin, copy_lo, _, _ = model.encode_trunk_features(xb, targets_for_mtp=None)
            if hasattr(model, "_project_valid_vocab_logits"):
                raw_lg = model._project_valid_vocab_logits(x_fin)
            else:
                raw_lg = model.lm_head(x_fin)[..., :VALID_FINEWEB_VOCAB_SIZE]
        comb = raw_lg.float() + uni_bias.to(dev)
        c_idx = xb.unsqueeze(1).expand(b1 - b0, seq_len, seq_len)
        comb = comb.scatter_add(dim=-1, index=c_idx, src=copy_lo.float())

        flat_y = yb.reshape(-1)
        for cap in softcaps:
            inv_cap = 1.0 / float(cap)
            for l_scale in logit_scales:
                scaled = float(cap) * torch.tanh((comb * float(l_scale)) * inv_cap)
                nll = F.cross_entropy(
                    scaled.reshape(-1, VALID_FINEWEB_VOCAB_SIZE), flat_y, reduction="sum"
                )
                grid_nll[(float(cap), float(l_scale))] += float(nll.item())

    if was_train:
        model.train()

    rows = [
        {
            "softcap": cap,
            "logit_scale": sc,
            "val_ce": round(nll_sum / max(1, total_tok), 5),
        }
        for (cap, sc), nll_sum in grid_nll.items()
    ]
    rows.sort(key=lambda r: r["val_ce"])
    default_ce = next(
        (r["val_ce"] for r in rows if abs(r["softcap"] - 20.0) < 1e-6 and abs(r["logit_scale"] - 1.0) < 1e-6),
        rows[0]["val_ce"],
    )
    return {
        "default_softcap20_scale1_val_ce": default_ce,
        "best_calibrated": rows[0],
        "calibration_gain_nats": round(rows[0]["val_ce"] - default_ce, 5),
        "top5_configs": rows[:5],
    }


# ==============================================================================
# Pillar 4: Zero-Shock Preconditioned Branched Micro-Quench
# ==============================================================================
def precondition_optimizers_zero_shock(
    adapter: Any,
    streamer: BOSAlignedMultiShardStreamer,
    precond_steps: int,
    batch_seqs: int,
    seq_len: int,
) -> float:
    """Warm up `StiefelMuon` & `Adam` moment buffers at `lr=0, stiefel_penalty=0` (`0.0` weight diff)."""
    if precond_steps <= 0:
        return 0.0
    snap_before = {k: v.detach().clone() for k, v in adapter.model.state_dict().items()}
    saved_penalties: list[tuple[dict[str, Any], float]] = []
    for opt in adapter.optimizers:
        for pg in opt.param_groups:
            if "stiefel_penalty" in pg:
                saved_penalties.append((pg, float(pg["stiefel_penalty"])))
                pg["stiefel_penalty"] = 0.0
            pg["lr"] = 0.0

    dev = adapter.device
    bsz = max(1, int(batch_seqs))
    mb = min(bsz, int(adapter.micro_batch_size))
    amp_on = dev.type == "cuda"
    adapter.model.train()

    try:
        for p_idx in range(int(precond_steps)):
            for opt in adapter.optimizers:
                opt.zero_grad(set_to_none=True)
            xb, yb, _ = streamer.sample_sequential_batch(p_idx, bsz, seq_len, dev)
            for b0 in range(0, bsz, mb):
                b1 = min(bsz, b0 + mb)
                w_mb = float(b1 - b0) / float(bsz)
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
                    _, loss_mb = adapter.model(
                        xb[b0:b1], targets=yb[b0:b1], ingest_online=False, return_logits=False
                    )
                assert loss_mb is not None
                (loss_mb * w_mb).backward()
            for opt in adapter.optimizers:
                opt.step()
    finally:
        for pg, orig_pen in saved_penalties:
            pg["stiefel_penalty"] = orig_pen
        for opt, base_lrs in zip(adapter.optimizers, adapter.base_lrs):
            for pg, b_lr in zip(opt.param_groups, base_lrs):
                pg["lr"] = b_lr
        adapter.model.eval()

    max_diff = max(
        float((adapter.model.state_dict()[k].float() - snap_before[k].float()).abs().max().item())
        for k in snap_before
        if snap_before[k].is_floating_point()
    )
    return max_diff


def run_checkpoint_branched_micro_quench(
    ckpt_path: Path,
    spec: MicroQuenchSpec,
    x_eval: Tensor,
    y_eval: Tensor,
    device: torch.device,
    run_official_10m_eval: bool = False,
) -> dict[str, Any]:
    """Run a zero-shock linear cooldown micro-quench from `ckpt_path` (`<= 8` args)."""
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    model, adapter, meta = load_quantum_baton_checkpoint_polymorphic(
        ckpt_path,
        device=device,
        compile_backbone=is_cuda,
        compile_epilogue=is_cuda,
    )
    seq_len = int(x_eval.size(1))
    eval_mb = min(4, int(x_eval.size(0)))
    init_ce, init_top1 = evaluate_quick_ce_and_top1(adapter, x_eval, y_eval, micro_batch=eval_mb)

    all_shards = discover_available_fineweb_shards(max_shards=9)
    chosen_idx = min(len(all_shards) - 1, max(0, int(spec.shard_offset_index)))
    quench_shards = all_shards[chosen_idx:] + all_shards[:chosen_idx]
    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=quench_shards,
        packing_mode="bos_aligned_100pct",
        max_streams=128,
    )

    bsz = max(1, int(spec.batch_tokens) // seq_len)
    step_tokens = bsz * seq_len
    total_steps = max(1, int(spec.quench_tokens) // step_tokens)
    precond_diff = precondition_optimizers_zero_shock(
        adapter, streamer, spec.precond_steps, bsz, seq_len
    )

    ema_tracker = TokenInvariantForeachEMATracker(model, shadow_dtype=torch.float32)
    trajectory: list[dict[str, Any]] = [
        {
            "step": 0,
            "quench_tokens_M": 0.0,
            "lr_scale": round(spec.start_lr_scale, 5),
            "hot_val_ce": round(init_ce, 5),
            "slow_ema_val_ce": round(init_ce, 5),
        }
    ]

    t0 = time.perf_counter()
    consumed = 0
    for step in range(1, total_steps + 1):
        frac = float(step - 1) / float(max(1, total_steps))
        cur_lr_scale = spec.start_lr_scale + (spec.end_lr_scale - spec.start_lr_scale) * frac
        adapter.lr_scale = 1.0
        if hasattr(adapter, "dynamic_batch_lr_scale"):
            adapter.dynamic_batch_lr_scale = cur_lr_scale
        if hasattr(adapter, "warmup_steps"):
            adapter.warmup_steps = 0

        xb, yb, _ = streamer.sample_sequential_batch(
            spec.precond_steps + step, bsz, seq_len, device
        )
        if hasattr(adapter, "train_step_at_tau"):
            tr_loss, _ = adapter.train_step_at_tau(xb, yb, step=1000 + step, tau_progress=0.10)
        else:
            for opt, base_lrs in zip(adapter.optimizers, adapter.base_lrs):
                for pg, b_lr in zip(opt.param_groups, base_lrs):
                    pg["lr"] = b_lr * cur_lr_scale
            tr_loss = adapter.train_step(xb, yb, step=step, total_steps=total_steps + 100)

        consumed += step_tokens
        ema_tracker.update(step_tokens=step_tokens, in_quench=True)

        if step % max(1, spec.eval_interval_steps) == 0 or step == total_steps:
            snap = ema_tracker.evaluate_hot_fast_slow(adapter, x_eval, y_eval, micro_batch=eval_mb)
            trajectory.append(
                {
                    "step": step,
                    "quench_tokens_M": round(consumed / 1.0e6, 3),
                    "lr_scale": round(cur_lr_scale, 5),
                    "train_loss": round(tr_loss, 5),
                    "hot_val_ce": snap["hot_val_ce"],
                    "fast_ema_val_ce": snap["fast_ema_val_ce"],
                    "slow_ema_val_ce": snap["slow_ema_val_ce"],
                }
            )

    wall_s = time.perf_counter() - t0
    last = trajectory[-1]
    best_branch_mode = "hot"
    best_branch_ce = last["hot_val_ce"]
    if last.get("slow_ema_val_ce", 99.0) < best_branch_ce:
        ema_tracker.copy_shadow_into_model("slow")
        best_branch_mode = "slow_ema"
        best_branch_ce = last["slow_ema_val_ce"]
    elif last.get("fast_ema_val_ce", 99.0) < best_branch_ce:
        ema_tracker.copy_shadow_into_model("fast")
        best_branch_mode = "fast_ema"
        best_branch_ce = last["fast_ema_val_ce"]

    quenched_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    del ema_tracker
    for opt in adapter.optimizers:
        opt.state.clear()

    off_10m: dict[str, Any] | None = None
    if run_official_10m_eval:
        shard0_path = REPO_ROOT / ".cache" / "fineweb_100M" / "fineweb_val_000000.bin"
        off_10m = evaluate_wave80_chunked_official_shard0_validation(
            adapter,
            shard0_path=shard0_path,
            val_tokens_budget=OFFICIAL_SHARD0_VAL_TOKENS,
            batch_size=eval_mb,
            seq_len=seq_len,
        )

    if spec.save_quenched_path is not None:
        spec.save_quenched_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "run_key": f"{meta['run_key']}_microquench",
                "variant": meta["variant"],
                "precision_mode": meta.get("precision_mode", "bf16_padded"),
                "rms_matched_schur": meta.get("rms_matched_schur", True),
                "complex_dim": meta["complex_dim"],
                "num_layers": meta["num_layers"],
                "seq_len": seq_len,
                "tokens_consumed": int(meta.get("tokens_consumed", 0)) + consumed,
                "official_10m_shard0_t1024": off_10m,
                "model_state_dict": quenched_sd,
            },
            spec.save_quenched_path,
        )

    return {
        "source_checkpoint": str(ckpt_path),
        "variant": meta["variant"],
        "source_tokens_M": round(float(meta.get("tokens_consumed", 0)) / 1.0e6, 2),
        "quench_tokens_M": round(consumed / 1.0e6, 3),
        "steps_executed": total_steps,
        "precond_max_abs_weight_diff": precond_diff,
        "wall_sec": round(wall_s, 2),
        "tok_per_s": round(float(consumed) / max(1.0e-6, wall_s), 1),
        "initial_xray_val_ce": round(init_ce, 5),
        "initial_xray_top1_pct": round(init_top1 * 100.0, 3),
        "selected_weights": best_branch_mode,
        "quenched_xray_val_ce": round(best_branch_ce, 5),
        "delta_xray_val_ce_nats": round(best_branch_ce - init_ce, 5),
        "saved_official_10m_before": meta.get("saved_official_shard0"),
        "official_10m_shard0_after": off_10m,
        "trajectory": trajectory,
        "quenched_state_dict_cpu": quenched_sd,
    }


__all__ = [
    "MicroQuenchSpec",
    "SoupGeometryMode",
    "W83_DEFAULT_MICRO_QUENCH_TOKENS",
    "W83_LOGIT_TEMP_GRID",
    "W83_MIDCRUISE_QUENCH_START_LR_SCALE",
    "W83_QUENCH_PRECOND_STEPS",
    "W83_SOFTCAP_CALIBRATION_GRID",
    "W83_SOUP_DEFAULT_ALPHAS",
    "W83_SVD_EPS",
    "W83_TAIL_POLISH_START_LR_SCALE",
    "evaluate_checkpoint_soup_grid",
    "interpolate_state_dicts_riemannian_or_linear",
    "load_quantum_baton_checkpoint_polymorphic",
    "precondition_optimizers_zero_shock",
    "run_checkpoint_branched_micro_quench",
    "sweep_posthoc_softcap_and_temperature",
]
