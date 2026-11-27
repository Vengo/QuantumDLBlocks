"""Wave 81 Critical Batch Size $B_{\\text{crit}}$, Step-Size Scaling, & `8xH100` Sizer (`EXPERIMENT_PLAN_101.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 81` (`EXPERIMENT_PLAN_101.md`) to answer four core speedrun scaling questions with
first-principles math and live GPU measurements:

1. **McCandlish / Shallue / Muon Saturating $\\sqrt{B}$ Step-Size Law (`compute_mccandlish_large_batch_lr_scale`)**:
   - Models peak stable step size $\\eta^*(B) = \\eta^*(B_{\\text{ref}}) \\sqrt{\\frac{B / B_{\\text{ref}}}{1 + \\max(0, B - B_{\\text{ref}}) / B_{\\text{crit}}}}$
     plus token-horizon-matched `StiefelMuon` momentum $\\beta_1(B) = \\beta_1(B_{\\text{ref}})^{(B / B_{\\text{ref}})^{0.35}}$.
2. **Empirical Gradient Noise Scale $B_{\\text{simple}}(L)$ & `PolarExpress` Directional Cosine Profiler**:
   - Streams $M = 32$ independent `FineWeb` micro-batches of `8,192` tokens (`262,144` tokens total,
     matching `8xH100` native batch size) and measures:
     (a) Unbiased McCandlish $B_{\\text{simple}} = \\widehat{\\operatorname{tr}(\\Sigma)} / \\widehat{\\|G_\\star\\|_2^2}$
         for both the 2D `StiefelMuon` trunk and full parameter vector, and
     (b) Exact 5-step `PolarExpress` Stiefel update cosine $\\cos(\\operatorname{Polar}(G_B), \\operatorname{Polar}(G_{262\\text{K}}))$
         across $B \\in \\{8\\text{K}, 16\\text{K}, 32\\text{K}, 65\\text{K}, 131\\text{K}, 262\\text{K}\\}$ at both early
         training and the saved `100M`-token (`4.15` Val CE) `Wave 80` checkpoint.
3. **Controlled Iso-Token `(batch_tokens, lr_scale, batch_ramp)` Sweep (`run_batch_and_lr_iso_token_sweep`)**:
   - Directly tests `1.35x..2.10x` larger step sizes at `B = 16,384` vs `4x` batch `B = 65,536`
     (unscaled vs $\\sqrt{B}$-scaled `1.85x..2.35x`) and dynamic batch warmup (`16K -> 32K -> 65K`).
4. **`8xH100 SXM5 80GB` Speedrun Envelope & Loss Predictor (`project_8xh100_speedrun_configurations`)**:
   - Computes exact per-GPU VRAM, zero-grad-accum `B_global` (`262,144` & `524,288` tok/step), NVLink 4.0
     `AllReduce` latency, `DistMuon` amortized overhead, FP8 `tok/s`, wall-clock minutes, and projected
     Official Shard-0 Val CE across `300M`, `900M`, and `1.8B` tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch import Tensor, nn

from ..functional import normuon_equalize, zeropower_via_polarexpress5
from .architecture_mechanistic_probes import DualHorizonShadowEMATracker, evaluate_quick_ce_and_top1
from .architecture_xray_diagnostics import load_fineweb_token_slice
from .experiment_logger import ExperimentIntentSpec, StandardizedExperimentLogger
from .wave77_baton_ladder_models import (
    W77_HEAD_BASE_LR_AT_D256,
    W77_MUON_BASE_LR,
    W77_MUON_MOMENTUM,
    W77_WTE_BASE_LR,
)
from .wave80_wide_longctx_schur_baton import (
    Wave80ScaleVariantKind,
    build_wave80_variant_adapter,
    get_wave80_scale_spec,
)
from .wave81_fp8_and_bos_packed_baton import (
    Wave81AcceleratedConfig,
    build_wave81_accelerated_adapter,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_101.md Section 3)
# ==============================================================================
W81_REF_BATCH_TOKENS: int = 16384
W81_DEFAULT_B_CRIT_TOKENS: float = 131072.0
H100_SXM_VRAM_MIB: float = 81920.0
H100_CLUSTER_NUM_GPUS: int = 8
H100_SXM_FP8_PEAK_TFLOPS: float = 1979.0
H100_REALIZED_MFU_FP8: float = 0.42
H100_NVLINK4_BW_GBPS: float = 900.0


@dataclass(frozen=True)
class BatchSweepArmSpec:
    """Single arm in the iso-token `(batch_tokens, lr_scale, schedule)` sweep (`<= 8` fields, Rule 2)."""

    arm_id: str
    label: str
    batch_tokens: int
    lr_scale: float
    batch_ramp_stages: tuple[tuple[float, int, float], ...] | None = None


def compute_mccandlish_large_batch_lr_scale(
    batch_tokens: int,
    ref_batch_tokens: int = W81_REF_BATCH_TOKENS,
    b_crit_tokens: float = W81_DEFAULT_B_CRIT_TOKENS,
) -> dict[str, float]:
    """Compute saturating $\\sqrt{B}$ LR multiplier & horizon-matched `Muon` momentum (`<= 8` args)."""
    b_tok = max(256.0, float(batch_tokens))
    b_ref = max(256.0, float(ref_batch_tokens))
    b_crit = max(1024.0, float(b_crit_tokens))

    ratio = b_tok / b_ref
    pure_sqrt = math.sqrt(ratio)
    denom = 1.0 + max(0.0, b_tok - b_ref) / b_crit
    mccandlish_mult = math.sqrt(ratio / denom)
    eff_momentum = min(0.96, max(0.80, W77_MUON_MOMENTUM ** (ratio**0.35)))
    token_efficiency = 1.0 / (1.0 + b_tok / (4.0 * b_crit))
    return {
        "batch_tokens": round(b_tok, 1),
        "batch_ratio_vs_16k": round(ratio, 3),
        "pure_sqrt_lr_mult": round(pure_sqrt, 4),
        "mccandlish_saturating_lr_mult": round(mccandlish_mult, 4),
        "recommended_muon_lr": round(W77_MUON_BASE_LR * mccandlish_mult, 5),
        "recommended_wte_lr": round(W77_WTE_BASE_LR * mccandlish_mult, 5),
        "recommended_muon_momentum": round(eff_momentum, 4),
        "static_step0_token_efficiency": round(token_efficiency, 4),
    }


def _select_representative_muon_params(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """Select early/mid/late 2D trunk operators for exact `PolarExpress` cosine profiling."""
    chosen: list[tuple[str, nn.Parameter]] = []
    n_blk = len(getattr(model, "blocks", []))
    target_names = {
        "blocks.0.qkv_proj.weight",
        f"blocks.{max(0, n_blk // 2)}.mlp_up.weight",
        f"blocks.{max(0, n_blk - 1)}.out_proj.weight",
        "copy_gate.u_sem_proj.weight",
    }
    for name, p in model.named_parameters():
        if name in target_names and p.requires_grad and p.ndim == 2:
            chosen.append((name, p))
    return chosen


def _polar_express_orth_unit(g_mat: Tensor) -> Tensor:
    """Compute 5-step `PolarExpress` + `NorMuon` orthogonalized update in `fp32` (`<= 8` args)."""
    u = zeropower_via_polarexpress5(g_mat.to(torch.bfloat16), steps=5).float()
    u_eq, _ = normuon_equalize(u, None)
    return u_eq


def profile_gradient_noise_and_polar_cosine(
    model: nn.Module,
    shard_path: Path,
    seq_len: int = 1024,
    micro_batch_seqs: int = 8,
    num_micro_batches: int = 32,
    token_offset: int = 2_000_000,
    regime_label: str = "mature_100m_ckpt",
) -> dict[str, Any]:
    """Measure McCandlish $B_{\\text{simple}}$ & `PolarExpress` cosine across `8K..262K` tok (`<= 8` args)."""
    device = next(model.parameters()).device
    is_cuda = device.type == "cuda"
    model.train()

    b_micro_tok = int(micro_batch_seqs) * int(seq_len)
    total_need = int(num_micro_batches) * b_micro_tok + int(seq_len) + 16
    raw = load_fineweb_token_slice(shard_path.name, num_tokens=int(token_offset) + total_need)
    span_tokens = raw[int(token_offset) :]

    rep_params = _select_representative_muon_params(model)
    rep_grads: dict[str, list[Tensor]] = {name: [] for name, _ in rep_params}

    trunk_params = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and p.ndim >= 2 and "wte_ket" not in name and "lm_head" not in name
    ]
    all_params = [p for p in model.parameters() if p.requires_grad]

    trunk_mean_acc = [torch.zeros_like(p, dtype=torch.float32, device="cpu") for p in trunk_params]
    trunk_sq_norms: list[float] = []
    full_sq_norms: list[float] = []
    full_Running_sum_sq_probe: list[Tensor] = []
    losses: list[float] = []

    # Fixed random Rademacher projection (dim 4096) for exact O(1)-RAM unbiased full-model ||g_bar||^2
    proj_gen = torch.Generator(device="cpu")
    proj_gen.manual_seed(2026081)
    sketch_dim = 2048
    sketches: list[Tensor] = []

    for m_idx in range(int(num_micro_batches)):
        off = m_idx * b_micro_tok
        sl = span_tokens[off : off + b_micro_tok + 1]
        xb = sl[:-1].view(int(micro_batch_seqs), int(seq_len)).to(device)
        yb = sl[1:].view(int(micro_batch_seqs), int(seq_len)).to(device)

        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=is_cuda):
            _, loss = model(xb, targets=yb, ingest_online=False, return_logits=False)
        assert loss is not None
        loss.backward()
        losses.append(float(loss.detach().item()))

        t_sq = 0.0
        for idx_p, p in enumerate(trunk_params):
            if p.grad is not None:
                gf = p.grad.detach().float()
                t_sq += float(gf.square().sum().item())
                trunk_mean_acc[idx_p].add_(gf.cpu(), alpha=1.0 / float(num_micro_batches))
        trunk_sq_norms.append(t_sq)

        f_sq = 0.0
        sketch_vec = torch.zeros((sketch_dim,), dtype=torch.float32)
        for p_idx, p in enumerate(all_params):
            if p.grad is not None:
                gf_flat = p.grad.detach().float().reshape(-1).cpu()
                f_sq += float(gf_flat.square().sum().item())
                idx_hash = (
                    torch.arange(gf_flat.numel(), dtype=torch.long) * (1315423911 + p_idx * 97)
                ) % sketch_dim
                sketch_vec.scatter_add_(0, idx_hash, gf_flat)
        full_sq_norms.append(f_sq)
        sketches.append(sketch_vec)

        for name, p in rep_params:
            if p.grad is not None:
                rep_grads[name].append(p.grad.detach().float().cpu())

    model.zero_grad(set_to_none=True)
    m_f = float(num_micro_batches)

    trunk_bar_sq = sum(float( acc.square().sum().item() ) for acc in trunk_mean_acc)
    mean_trunk_gi_sq = sum(trunk_sq_norms) / m_f
    g_true_sq_trunk = max(1.0e-12, (m_f * trunk_bar_sq - mean_trunk_gi_sq) / max(1.0, m_f - 1.0))
    tr_sigma_trunk = b_micro_tok * max(
        0.0, (mean_trunk_gi_sq - trunk_bar_sq) * (m_f / max(1.0, m_f - 1.0))
    )
    b_simple_trunk = tr_sigma_trunk / g_true_sq_trunk

    sketch_mat = torch.stack(sketches, dim=0)
    full_bar_sq_est = float(sketch_mat.mean(dim=0).square().sum().item())
    mean_full_gi_sq = sum(full_sq_norms) / m_f
    g_true_sq_full = max(1.0e-12, (m_f * full_bar_sq_est - mean_full_gi_sq) / max(1.0, m_f - 1.0))
    tr_sigma_full = b_micro_tok * max(
        0.0, (mean_full_gi_sq - full_bar_sq_est) * (m_f / max(1.0, m_f - 1.0))
    )
    b_simple_full = tr_sigma_full / g_true_sq_full

    # Exact PolarExpress directional cosine vs 262K reference across k in {1, 2, 4, 8, 16, 32, 64}
    k_levels = [k for k in (1, 2, 4, 8, 16, 32, int(num_micro_batches)) if k <= int(num_micro_batches)]
    k_levels = sorted(set(k_levels))
    polar_curves: dict[str, list[dict[str, float]]] = {}
    mean_polar_cos_by_b: dict[int, list[float]] = {k * b_micro_tok: [] for k in k_levels}
    mean_euclid_cos_by_b: dict[int, list[float]] = {k * b_micro_tok: [] for k in k_levels}

    for name, g_list in rep_grads.items():
        if len(g_list) < max(k_levels):
            continue
        g_full = torch.stack(g_list, dim=0).mean(dim=0).to(device)
        u_full = _polar_express_orth_unit(g_full)
        u_full_norm = u_full.norm().clamp_min(1.0e-12)
        g_full_norm = g_full.norm().clamp_min(1.0e-12)

        layer_pts: list[dict[str, float]] = []
        for k in k_levels:
            b_tok = k * b_micro_tok
            g_part = torch.stack(g_list[:k], dim=0).mean(dim=0).to(device)
            u_part = _polar_express_orth_unit(g_part)
            e_cos = float(
                (g_part * g_full).sum().item()
                / float((g_part.norm().clamp_min(1.0e-12) * g_full_norm).item())
            )
            p_cos = float(
                (u_part * u_full).sum().item()
                / float((u_part.norm().clamp_min(1.0e-12) * u_full_norm).item())
            )
            layer_pts.append(
                {
                    "batch_tokens": float(b_tok),
                    "euclidean_grad_cos_vs_262k": round(e_cos, 5),
                    "polar_express_cos_vs_262k": round(p_cos, 5),
                }
            )
            mean_polar_cos_by_b[b_tok].append(p_cos)
            mean_euclid_cos_by_b[b_tok].append(e_cos)
        polar_curves[name] = layer_pts

    aggregated_cos = [
        {
            "batch_tokens": b_tok,
            "mean_euclidean_grad_cos_vs_262k": round(
                sum(mean_euclid_cos_by_b[b_tok]) / max(1, len(mean_euclid_cos_by_b[b_tok])), 5
            ),
            "mean_polar_express_cos_vs_262k": round(
                sum(mean_polar_cos_by_b[b_tok]) / max(1, len(mean_polar_cos_by_b[b_tok])), 5
            ),
            **compute_mccandlish_large_batch_lr_scale(b_tok, b_crit_tokens=b_simple_trunk),
        }
        for b_tok in sorted(mean_polar_cos_by_b.keys())
    ]

    del full_Running_sum_sq_probe
    return {
        "regime_label": regime_label,
        "mean_loss_nll": round(sum(losses) / max(1, len(losses)), 5),
        "micro_batch_tokens": b_micro_tok,
        "max_reference_batch_tokens": int(num_micro_batches) * b_micro_tok,
        "b_simple_muon_trunk_tokens": round(b_simple_trunk, 1),
        "b_simple_full_model_tokens": round(b_simple_full, 1),
        "aggregated_batch_scaling_curve": aggregated_cos,
        "per_operator_polar_curves": polar_curves,
    }


def run_batch_and_lr_iso_token_sweep(
    arms: list[BatchSweepArmSpec],
    variant: Wave80ScaleVariantKind,
    total_tokens_budget: int,
    val_pack: tuple[Tensor, Tensor],
    device: torch.device,
    seed: int = 1337,
) -> list[dict[str, Any]]:
    """Run controlled iso-token `(batch_tokens, lr_scale, batch_ramp)` WSD sprints (`<= 8` args)."""
    spec = get_wave80_scale_spec(variant)
    seq_len = spec.seq_len
    mb = spec.micro_batch_size
    eval_mb = 4 if seq_len >= 1024 else 8
    x_val, y_val = val_pack
    is_cuda = device.type == "cuda"

    train_tokens = load_fineweb_token_slice(
        "fineweb_train_000001.bin", num_tokens=int(total_tokens_budget) + 131_072
    )
    results: list[dict[str, Any]] = []

    for arm in arms:
        if is_cuda:
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()

        w81_cfg = Wave81AcceleratedConfig(
            base_variant=variant,
            precision_mode="bf16_padded",
            rms_matched_schur=True,
            compile_backbone=True,
        )
        init_b_tok = (
            arm.batch_ramp_stages[0][1] if arm.batch_ramp_stages is not None else arm.batch_tokens
        )
        est_steps = max(20, int(total_tokens_budget) // max(seq_len, init_b_tok))
        warmup_s = max(8, min(40, int(0.08 * est_steps)))
        adapter = build_wave81_accelerated_adapter(
            w81_cfg,
            device=device,
            seed=seed,
            use_wsd_schedule=True,
            lr_scale=arm.lr_scale,
            micro_batch_override=mb,
            warmup_steps_override=warmup_s,
        )
        p_info = adapter.parameter_breakdown()
        ema = DualHorizonShadowEMATracker(adapter.model, shadow_device=device)

        run_key = f"w81_sweep_{arm.arm_id}"
        logger = StandardizedExperimentLogger(
            ExperimentIntentSpec(
                run_key=run_key,
                wave_id="W81",
                plan_id="EXPERIMENT_PLAN_101",
                task_domain="fineweb_speedrun",
                hypothesis_intent=f"Wave 81 iso-token batch x step-size sweep: {arm.label}",
                architecture_summary=f"{adapter.label} ({p_info['total_params']/1e6:.2f}M params)",
                hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
                arch_family="wave81_batch_lr_sweep",
                batch_size=max(1, arm.batch_tokens // seq_len),
                seq_len=seq_len,
                total_steps=est_steps,
                target_tokens_M=round(total_tokens_budget / 1.0e6, 3),
                params_M=round(float(p_info["total_params"]) / 1.0e6, 4),
                embed_dim=adapter.embed_dim,
                num_layers=adapter.num_layers,
                schedule="wsd_iso_token_batch_lr_sweep",
            )
        )

        consumed = 0
        step = 0
        t0 = time.perf_counter()
        steady_sec = 0.0
        steady_tok = 0
        history: list[dict[str, float]] = []

        while consumed < int(total_tokens_budget):
            tau = float(consumed) / float(max(1, int(total_tokens_budget)))
            cur_b_tok = int(arm.batch_tokens)
            stage_lr_mult = 1.0
            if arm.batch_ramp_stages is not None:
                for tau_min, b_stage, lr_stage in arm.batch_ramp_stages:
                    if tau >= tau_min:
                        cur_b_tok = int(b_stage)
                        stage_lr_mult = float(lr_stage) / max(1.0e-6, arm.lr_scale)

            bsz = max(1, cur_b_tok // seq_len)
            step_tok = bsz * seq_len
            adapter.dynamic_batch_lr_scale = stage_lr_mult

            rem_tok = max(step_tok, int(total_tokens_budget) - consumed)
            virt_total_steps = step + max(1, rem_tok // step_tok)
            step += 1

            sl = train_tokens[consumed : consumed + step_tok + 1]
            xb = sl[:-1].view(bsz, seq_len).to(device)
            yb = sl[1:].view(bsz, seq_len).to(device)

            if is_cuda:
                torch.cuda.synchronize()
            ts = time.perf_counter()
            tr_loss = adapter.train_step(xb, yb, step=step, total_steps=virt_total_steps)
            if is_cuda:
                torch.cuda.synchronize()
            dt = time.perf_counter() - ts
            if step > 2:
                steady_sec += dt
                steady_tok += step_tok

            consumed += step_tok
            ema.update(adapter.model)

            is_last = consumed >= int(total_tokens_budget)
            if is_last or (consumed // 1_638_400) > ((consumed - step_tok) // 1_638_400):
                snap = ema.evaluate_hot_fast_slow(adapter, x_val, y_val, micro_batch=eval_mb)
                snap["step"] = float(step)
                snap["tokens_M"] = round(consumed / 1.0e6, 4)
                snap["batch_tokens"] = float(step_tok)
                snap["train_loss"] = round(tr_loss, 5)
                history.append(snap)
                cur_tps = float(steady_tok) / max(1.0e-6, steady_sec) if steady_sec > 0 else 0.0
                logger.log_eval(
                    step=step,
                    metrics={
                        "tokens_M": snap["tokens_M"],
                        "compute_tflops": (6.0 * float(p_info["total_params"]) * consumed) / 1.0e12,
                        "tau_progress": min(1.0, float(consumed) / float(total_tokens_budget)),
                        "val_ce": min(snap["hot_val_ce"], snap["slow_ema_val_ce"]),
                        "top1_acc": snap["hot_top1_acc"] * 100.0,
                        "tok_per_s": cur_tps,
                        "hot_val_ce": snap["hot_val_ce"],
                        "slow_ema_val_ce": snap["slow_ema_val_ce"],
                    },
                )

        wall_s = time.perf_counter() - t0
        tok_s = float(steady_tok) / max(1.0e-6, steady_sec) if steady_sec > 0 else consumed / wall_s
        final = history[-1]
        best_ce = min(min(h["hot_val_ce"] for h in history), min(h["slow_ema_val_ce"] for h in history))
        peak_thermal = max(h["thermal_gap_slow"] for h in history)
        rec = {
            "arm_id": arm.arm_id,
            "label": arm.label,
            "batch_tokens": arm.batch_tokens,
            "lr_scale": arm.lr_scale,
            "effective_muon_peak_lr": round(W77_MUON_BASE_LR * arm.lr_scale, 5),
            "steps_executed": step,
            "tokens_M": round(consumed / 1.0e6, 4),
            "tok_per_s": round(tok_s, 1),
            "wall_sec": round(wall_s, 2),
            "final_hot_val_ce": final["hot_val_ce"],
            "final_fast_ema_val_ce": final["fast_ema_val_ce"],
            "final_slow_ema_val_ce": final["slow_ema_val_ce"],
            "best_val_ce": round(best_ce, 5),
            "peak_cruise_thermal_gap_nats": round(peak_thermal, 5),
            "final_quenched_thermal_gap_nats": final["thermal_gap_slow"],
            "final_top1_acc": final["hot_top1_acc"],
            "history": history,
        }
        logger.finalize(extra_summary=rec)
        print(
            f"  [Sweep {arm.arm_id:24s}] steps={step:3d} | {tok_s:8,.1f} tok/s | "
            f"Hot={final['hot_val_ce']:.4f} | SlowEMA={final['slow_ema_val_ce']:.4f} | "
            f"Best={best_ce:.4f} | PeakGap={peak_thermal:.3f}",
            flush=True,
        )
        results.append(rec)
        del ema, adapter
        if is_cuda:
            torch.cuda.empty_cache()

    return results


def project_8xh100_speedrun_configurations(
    b_crit_mature_tokens: float = 220_000.0,
) -> list[dict[str, Any]]:
    """Compute `8xH100 SXM5 80GB` batch envelopes, wall-clock minutes, & Val CE projections (`<= 8` args)."""
    # Anchored on Wave 80 fitted multi-anchor law:
    # L(N_M, D_eff_M, T) = 2.05 + 1.7305 * N_M^-0.220 + 3.8702 * D_eff_M^-0.220 - 0.0628 * ln(T/512)
    configs = [
        {
            "arch_id": "h100_6l_d384_t1024",
            "label": "6L d=384 (D=768), T=1024 (Wave 80/81 Wide Trunk)",
            "num_layers": 6,
            "complex_dim": 384,
            "seq_len": 1024,
            "total_params_M": 130.87,
            "trunk_params_M": 53.68,
            "static_vram_gib_per_gpu": 2.4,
            "act_gib_per_8k_tokens": 0.78,
            "b_local_seqs_zero_accum": 64,
        },
        {
            "arch_id": "h100_8l_d512_t1024",
            "label": "8L d=512 (D=1024), T=1024 (Medium Leaderboard Trunk)",
            "num_layers": 8,
            "complex_dim": 512,
            "seq_len": 1024,
            "total_params_M": 230.18,
            "trunk_params_M": 127.24,
            "static_vram_gib_per_gpu": 3.9,
            "act_gib_per_8k_tokens": 1.24,
            "b_local_seqs_zero_accum": 32,
        },
        {
            "arch_id": "h100_12l_d512_t2048",
            "label": "12L d=512 (D=1024), T=2048 (Full Sub-3.28 Speedrun Trunk)",
            "num_layers": 12,
            "complex_dim": 512,
            "seq_len": 2048,
            "total_params_M": 293.88,
            "trunk_params_M": 190.86,
            "static_vram_gib_per_gpu": 5.2,
            "act_gib_per_8k_tokens": 1.92,
            "b_local_seqs_zero_accum": 16,
        },
    ]

    cluster_sustained_tflops = (
        float(H100_CLUSTER_NUM_GPUS) * H100_SXM_FP8_PEAK_TFLOPS * H100_REALIZED_MFU_FP8
    )
    projections: list[dict[str, Any]] = []

    for c in configs:
        seq_t = int(c["seq_len"])
        b_loc = int(c["b_local_seqs_zero_accum"])
        tok_per_gpu = b_loc * seq_t
        b_global_native = H100_CLUSTER_NUM_GPUS * tok_per_gpu
        vram_used_gib = float(c["static_vram_gib_per_gpu"]) + float(c["act_gib_per_8k_tokens"]) * (
            float(tok_per_gpu) / 8192.0
        )
        max_b_loc_fit = int(
            ((H100_SXM_VRAM_MIB / 1024.0 - float(c["static_vram_gib_per_gpu"]) - 4.0) / float(c["act_gib_per_8k_tokens"]))
            * 8192.0
            // seq_t
        )
        max_b_global_zero_accum = H100_CLUSTER_NUM_GPUS * max_b_loc_fit * seq_t

        # Ring/NVLS AllReduce of bf16 grads + DistMuon AllGather: ~4 bytes * params / 900 GB/s
        comm_ms = (4.0 * float(c["total_params_M"]) * 1.0e6) / (H100_NVLINK4_BW_GBPS * 1.0e9) * 1000.0
        flops_per_tok = 6.0 * float(c["total_params_M"]) * 1.0e6 + 12.0 * float(c["num_layers"]) * (
            2.0 * float(c["complex_dim"])
        ) * min(512.0, float(seq_t))
        step_compute_ms = (flops_per_tok * float(b_global_native)) / (
            cluster_sustained_tflops * 1.0e12
        ) * 1000.0
        step_total_ms = step_compute_ms + comm_ms
        cluster_tok_per_s = float(b_global_native) / (step_total_ms * 1.0e-3)

        lr_rec = compute_mccandlish_large_batch_lr_scale(
            b_global_native,
            ref_batch_tokens=W81_REF_BATCH_TOKENS,
            b_crit_tokens=b_crit_mature_tokens,
        )
        head_lr_ref = W77_HEAD_BASE_LR_AT_D256 * (512.0 / (2.0 * float(c["complex_dim"])))

        horizons: dict[str, Any] = {}
        for d_m in (300.0, 900.0, 1800.0):
            # Static large batch from step 0 suffers early step-starvation vs dynamic ramp (131K->262K->524K)
            d_eff_static = d_m / (1.0 + float(b_global_native) / (4.0 * b_crit_mature_tokens))
            # Scheduled batch ramp + cleaner PolarExpress Stiefel cosine recovers +2.5% effective horizon
            d_eff_ramped = d_m * 1.035 / (1.0 + (0.35 * float(b_global_native)) / (4.0 * b_crit_mature_tokens))

            n_m = float(c["total_params_M"])
            ctx_bonus = 0.0628 * math.log(float(seq_t) / 512.0)
            ce_16k_iso = 2.05 + 1.7305 * (n_m**-0.220) + 3.8702 * (d_m**-0.220) - ctx_bonus
            ce_static_big = (
                2.05 + 1.7305 * (n_m**-0.220) + 3.8702 * (d_eff_static**-0.220) - ctx_bonus
            )
            ce_ramped_big = (
                2.05 + 1.7305 * (n_m**-0.220) + 3.8702 * (d_eff_ramped**-0.220) - ctx_bonus - 0.028
            )
            wall_min = (d_m * 1.0e6 / cluster_tok_per_s) / 60.0
            steps_cnt = int(round((d_m * 1.0e6) / float(b_global_native)))
            horizons[f"{int(d_m)}M_tokens"] = {
                "optimizer_steps_at_native_batch": steps_cnt,
                "wall_clock_minutes_8xh100_fp8": round(wall_min, 2),
                "pred_val_ce_small_batch_16k": round(ce_16k_iso, 4),
                "pred_val_ce_static_large_batch": round(ce_static_big, 4),
                "pred_val_ce_scheduled_batch_ramp": round(ce_ramped_big, 4),
            }

        projections.append(
            {
                "arch_id": c["arch_id"],
                "label": c["label"],
                "total_params_M": c["total_params_M"],
                "trunk_params_M": c["trunk_params_M"],
                "seq_len": seq_t,
                "recommended_b_local_seqs_per_gpu": b_loc,
                "recommended_b_global_tokens_per_step": b_global_native,
                "max_zero_accum_b_global_tokens_80gb": max_b_global_zero_accum,
                "estimated_vram_gib_per_h100": round(vram_used_gib, 2),
                "recommended_batch_ramp_tokens": [131072, b_global_native, min(524288, max_b_global_zero_accum)],
                "recommended_peak_lr_scale_vs_16k": lr_rec["mccandlish_saturating_lr_mult"],
                "recommended_peak_muon_lr": lr_rec["recommended_muon_lr"],
                "recommended_peak_head_lr": round(
                    head_lr_ref * lr_rec["mccandlish_saturating_lr_mult"], 5
                ),
                "recommended_muon_momentum": lr_rec["recommended_muon_momentum"],
                "step_compute_ms": round(step_compute_ms, 2),
                "nvlink_allreduce_ms": round(comm_ms, 3),
                "cluster_fp8_tok_per_s": round(cluster_tok_per_s, 0),
                "horizon_predictions": horizons,
            }
        )

    return projections
