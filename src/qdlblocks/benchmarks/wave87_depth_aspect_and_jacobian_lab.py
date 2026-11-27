r"""Wave 87 Layerwise Skip/Jacobian Mechanistic Inspector & Deep-Narrow High-Depth Smaller-Dimension Lab (`EXPERIMENT_PLAN_108.md`).

Provenance & Mathematical Rationale
-----------------------------------
Built for `Wave 87` (`EXPERIMENT_PLAN_108.md`), promoting
`scripts/depth_scaling_law_and_skip_jacobian_inspector.py` from `scripts/TOOLING_BACKLOG.md` and
implementing the controlled local-GPU High-Depth $\times$ Smaller-Dimension ("Deep-Narrow vs.
Shallow-Wide") evaluation on `local_rtx5060ti` (`16 GB`), obeying Rules 1–9 of
`docs/SCRIPT_BEST_PRACTICES.md` while leaving `Waves 77–86` frozen (Rule 6):

1. **Mechanistic Skip-Gate & Exact Autograd Jacobian Propagation (`inspect_checkpoint_skip_gates_and_jacobians`)**:
   - In deep Quantum U-Net Baton models (`4L..24L`), each decoder layer $\ell \ge L/2$ receives both
     sequential recurrence $\mathbf{h}^{(\ell-1)}$ and an encoder bridge $\mathbf{h}^{(L-1-\ell)}$
     modulated by per-head input-conditioned `RMSMatchedHeadGatedUNetSkip` gates
     $g_{\ell, h}(x) = \sigma(W_{\text{skip}} \hat{x} + b_{\text{skip}, h})$.
   - By tracing eager layer outputs $\mathbf{h}^{(0)}, \mathbf{h}^{(1)}, \dots, \mathbf{h}^{(L)}$ on
     real `Rep64K` `FineWeb` sequences with `.retain_grad()`, this module measures:
     (a) Exact loss-gradient RMS $g_\ell = \|\nabla_{\mathbf{h}^{(\ell)}} \mathcal{L}_{\text{CE}}\|_{\text{rms}}$,
     (b) Exact Hutchinson Rademacher vector-Jacobian propagation
         $\widehat{J}_{L \leftarrow \ell} = \sqrt{\frac{1}{K}\sum_{k=1}^K \|\mathbf{v}_k^\top (\partial \mathbf{z}_{\text{final}} / \partial \mathbf{h}^{(\ell)})\|_F^2 / (B T)}$,
     (c) Per-layer relative residual velocity $\|\Delta \mathbf{h}^{(\ell)}\|_{\text{rms}} / \|\mathbf{h}_{\text{in}}^{(\ell)}\|_{\text{rms}}$,
         U-Net skip gate openness, `ve_gate` utilization, and Complementary Schur $p_{\text{and}}$.

2. **High-Depth $\times$ Smaller-Dimension ("Deep-Narrow vs. Shallow-Wide") Local-GPU Study**:
   - Evaluates `W87A..W87E` (`6L..24L` across $d_{\text{complex}} \in \{128, 192, 256\}$, real width
     $D \in \{256, 384, 512\}$) under CompleteP / Depth-$\mu\text{P}$ (`sqrt(12 / max(12, L))`),
     `D2` Aux Ket-Flow (`S=0`), `40%` WSD linear cooldown, zero-bias `Rep64K` mid-run screening, and
     Official `10,485,760`-token `FineWeb` Shard-0 certification.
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

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from .active_compute_and_eval_normalizer import (
    compute_active_dense_tflops,
    count_active_dense_and_sparse_params,
)
from .architecture_mechanistic_probes import fit_early_powerlaw_asymptote
from .architecture_xray_diagnostics import (
    FINEWEB_BOS_TOKEN_ID,
    REPO_ROOT,
    VALID_FINEWEB_VOCAB_SIZE,
    build_empirical_zipf_decile_map,
    compute_stratified_nat_gap_xray,
)
from .experiment_logger import ExperimentIntentSpec
from .historical_rep64k_backfill_and_comparability import (
    LoadedCheckpointBundle,
    load_any_quantum_or_classical_checkpoint,
)
from .shard0_representative_slice_calibrator import load_representative_shard0_64k_eval_pack
from .wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from .wave77_quantum_routing_primitives import build_bos_anchor_sink_doc_masks
from .wave80_scaling_runner import evaluate_wave80_chunked_official_shard0_validation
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
    _certify_inmemory_trajectory_soup,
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
    W86_SCREENING_VAL_TOKENS_64K,
    Wave86DeepRapidConfig,
    build_wave86_deep_ketflow_adapter,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_108.md Section 3.2)
# ==============================================================================
W87_LOCAL_SEQ_LEN_1024: int = 1024
W87_DEFAULT_TARGET_TOKENS: int = 25_165_824
W87_LOCAL_INIT_BATCH_TOKENS: int = 16_384
W87_LOCAL_MAX_BATCH_TOKENS: int = 65_536
W87_LOCAL_EVAL_INTERVAL_TOKENS: int = 5_242_880
W87_COOLDOWN_FRACTION_40: float = 0.40
W87_WARMUP_STEPS_LOCAL: int = 50
JACOBIAN_DEFAULT_EVAL_SEQS: int = 2
JACOBIAN_HUTCHINSON_PROBES: int = 4
MIN_HEALTHY_GRAD_MIN_MAX_RATIO: float = 0.10

DEFAULT_W87_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "wave87"


class Wave87AspectVariant(str, Enum):
    """Strategy selector for the 5-arm `Wave 87` Deep-Narrow vs. Shallow-Wide study (Rule 3)."""

    W87A_6L_D128 = "w87a_6l_d128_ve2_ketflow_t1024_local_wsd"
    W87B_24L_D128 = "w87b_24l_d128_ve4_ketflow_t1024_local_wsd"
    W87C_6L_D256 = "w87c_6l_d256_ve2_ketflow_t1024_local_wsd"
    W87D_16L_D192 = "w87d_16l_d192_ve3_ketflow_t1024_local_wsd"
    W87E_20L_D256 = "w87e_20l_d256_ve4_ketflow_t1024_local_wsd"


@dataclass(frozen=True)
class Wave87AspectArmSpec:
    """Architectural specification for one `Wave 87` `(L, d)` aspect-ratio arm (`<= 8` fields, Rule 2)."""

    variant: Wave87AspectVariant
    num_layers: int
    complex_dim: int
    num_ve_banks: int
    role_description: str
    default_micro_batch: int = 8


@dataclass(frozen=True)
class Wave87LocalRuntimeSpec:
    """Runtime & budget parameters for `Wave 87` local-GPU runs (`<= 8` fields, Rule 2)."""

    target_tokens: int = W87_DEFAULT_TARGET_TOKENS
    seq_len: int = W87_LOCAL_SEQ_LEN_1024
    max_batch_tokens: int = W87_LOCAL_MAX_BATCH_TOKENS
    eval_interval_tokens: int = W87_LOCAL_EVAL_INTERVAL_TOKENS
    shard0_val_tokens: int = OFFICIAL_SHARD0_VAL_TOKENS
    compile_cuda: bool = True
    ensure_shards: bool = True
    seed: int = 1337


@dataclass(frozen=True)
class EagerLayerTracePack:
    """Captured eager layer states, U-Net skip diagnostics, and scalar CE loss (`<= 8` fields, Rule 2)."""

    x_0: Tensor
    layer_inputs: list[Tensor]
    layer_outputs: list[Tensor]
    z_final: Tensor
    ce_loss: Tensor
    skip_bridge_stats: list[dict[str, float]]
    ve_gate_means: list[float | None]
    schur_p_and_means: list[float | None]


def get_wave87_aspect_arm_spec(variant: Wave87AspectVariant) -> Wave87AspectArmSpec:
    """Resolve `Wave87AspectArmSpec` for a `Wave87AspectVariant` enum (`<= 8` args)."""
    table: dict[Wave87AspectVariant, Wave87AspectArmSpec] = {
        Wave87AspectVariant.W87A_6L_D128: Wave87AspectArmSpec(
            Wave87AspectVariant.W87A_6L_D128, 6, 128, 2,
            "Shallow-Narrow baseline (6L, d=128, D=256, D/L=42.7)", 16,
        ),
        Wave87AspectVariant.W87B_24L_D128: Wave87AspectArmSpec(
            Wave87AspectVariant.W87B_24L_D128, 24, 128, 4,
            "Ultra-Deep Narrow 4x depth at d=128 (24L, d=128, D=256, D/L=10.7)", 16,
        ),
        Wave87AspectVariant.W87C_6L_D256: Wave87AspectArmSpec(
            Wave87AspectVariant.W87C_6L_D256, 6, 256, 2,
            "Shallow-Medium Iso-FLOP anchor (6L, d=256, D=512, D/L=85.3)", 8,
        ),
        Wave87AspectVariant.W87D_16L_D192: Wave87AspectArmSpec(
            Wave87AspectVariant.W87D_16L_D192, 16, 192, 3,
            "Iso-FLOP Deep-Narrow challenger vs W87C (16L, d=192, D=384, D/L=24.0)", 8,
        ),
        Wave87AspectVariant.W87E_20L_D256: Wave87AspectArmSpec(
            Wave87AspectVariant.W87E_20L_D256, 20, 256, 4,
            "Deep Medium half-width twin of W86A (20L, d=256, D=512, D/L=25.6)", 8,
        ),
    }
    return table[variant]


# ==============================================================================
# Pillar 1: Polymorphic Eager Layerwise Skip-Gate & Autograd Jacobian Inspector
# ==============================================================================
def _trace_eager_baton_forward_for_jacobian(
    model: Any,
    xb: Tensor,
    yb: Tensor,
) -> EagerLayerTracePack:
    """Execute one eager forward pass retaining `x_0` & all `L` layer outputs for autograd VJP."""
    _, seq_len = xb.shape
    dev = xb.device

    if hasattr(model, "_prepare_denoiser_input_kets"):
        x_0_raw, ket0_re, ket0_im, same_prev = model._prepare_denoiser_input_kets(xb)
    elif hasattr(model, "_embed_and_smear"):
        x_0_raw, ket0_re, ket0_im, same_prev = model._embed_and_smear(xb)
    else:
        # Wave 77 QuantumBatonMixerLM path
        raw_emb = model.wte_ket(xb)
        same_prev = (xb[:, 1:] != FINEWEB_BOS_TOKEN_ID).unsqueeze(-1)
        if seq_len > 1:
            gate = (
                model.smear_lambda.to(raw_emb.dtype)
                * torch.sigmoid(model.smear_gate(raw_emb[:, 1:, : model.smear_in_dim]))
                * same_prev.to(raw_emb.dtype)
            )
            smear_emb = torch.cat([raw_emb[:, :1], raw_emb[:, 1:] + gate * raw_emb[:, :-1]], dim=1)
        else:
            smear_emb = raw_emb
        x_0_raw = F.rms_norm(smear_emb, (model.real_dim,), eps=1.0e-6)
        c_dim = model.complex_dim
        nrm = (
            smear_emb[..., :c_dim].float().square() + smear_emb[..., c_dim:].float().square()
        ).sum(dim=-1, keepdim=True).clamp_min(1.0e-8).rsqrt()
        ket0_re = (smear_emb[..., :c_dim].float() * nrm).to(raw_emb.dtype)
        ket0_im = (smear_emb[..., c_dim:].float() * nrm).to(raw_emb.dtype)

    x_0 = x_0_raw
    if not x_0.requires_grad:
        x_0 = x_0.detach().requires_grad_(True)
    else:
        x_0.retain_grad()

    mask_pack = build_bos_anchor_sink_doc_masks(xb)
    t_i = torch.arange(seq_len, device=dev).unsqueeze(1)
    s_i = torch.arange(seq_len, device=dev).unsqueeze(0)
    dense_doc_mask = ((s_i <= t_i).unsqueeze(0) & mask_pack.doc_same).unsqueeze(1)
    cos_4d, sin_4d = model._get_rope_cos_sin(seq_len, dev)

    has_ve = hasattr(model, "value_embeds") and hasattr(model, "layer_to_ve_bank")
    ve_tensors = [ve_emb(xb) for ve_emb in model.value_embeds] if has_ve else []

    x = x_0
    v_0: Tensor | None = None
    n_lay = int(model.num_layers)
    n_half = n_lay // 2
    enc_stack: list[Tensor] = []
    enc_idx_stack: list[int] = []
    layer_inputs: list[Tensor] = []
    layer_outputs: list[Tensor] = []
    skip_bridge_stats: list[dict[str, float]] = []
    ve_gate_means: list[float | None] = []
    schur_p_and_means: list[float | None] = []

    for l_idx, blk in enumerate(model.blocks):
        if n_lay >= 4 and l_idx >= n_half and enc_stack:
            x_enc = enc_stack.pop()
            enc_src = enc_idx_stack.pop()
            dec_slot = l_idx - n_half
            if getattr(model, "gated_unet_skips", None) is not None:
                skip_mod = model.gated_unet_skips[dec_slot]
                with torch.no_grad():
                    hg = skip_mod.compute_head_gates(x.detach()).float()
                    g_mean = float(hg.mean().item())
                    g_std = float(hg.mean(dim=(0, 1)).std(unbiased=False).item())
                x = skip_mod(x, x_enc)
                skip_bridge_stats.append(
                    {
                        "bridge_slot": float(dec_slot),
                        "enc_layer": float(enc_src),
                        "dec_layer": float(l_idx),
                        "gate_mean": round(g_mean, 5),
                        "gate_head_std": round(g_std, 5),
                    }
                )
            elif getattr(model, "skip_weights", None) is not None:
                skip_g = torch.sigmoid(model.skip_weights[dec_slot])
                g_val = float(skip_g.detach().float().item())
                x = x + skip_g.to(x.dtype) * x_enc
                skip_bridge_stats.append(
                    {
                        "bridge_slot": float(dec_slot),
                        "enc_layer": float(enc_src),
                        "dec_layer": float(l_idx),
                        "gate_mean": round(g_val, 5),
                        "gate_head_std": 0.0,
                    }
                )

        layer_inputs.append(x)
        ve_tok: Tensor | None = None
        if has_ve:
            b_idx = model.layer_to_ve_bank[l_idx]
            ve_tok = ve_tensors[b_idx] if b_idx is not None else None

        # Optional non-mutating telemetry on ve_gate and Complementary Schur p_and
        with torch.no_grad():
            h_n = F.rms_norm(x.detach(), (model.real_dim,), eps=1.0e-6)
            if ve_tok is not None and getattr(blk, "ve_gate", None) is not None:
                vg = 2.0 * torch.sigmoid(blk.ve_gate(h_n[..., : blk.gate_slice_dim]).float())
                ve_gate_means.append(round(float(vg.mean().item()), 5))
            else:
                ve_gate_means.append(None)

            if getattr(blk, "in_attn_schur", None) is not None and hasattr(blk, "_encode_ve_attn_and_norm"):
                ac, hn_s, _ = blk._encode_ve_attn_and_norm(
                    x.detach(), cos_4d, sin_4d, None, dense_doc_mask, same_prev, v_0.detach() if v_0 is not None else None, ve_tok.detach() if ve_tok is not None else None
                )
                s_info = blk.in_attn_schur.inspect_pair_purity_on_sample(ac, hn_s)
                schur_p_and_means.append(s_info["mean_p_and"])
            elif getattr(blk, "in_attn_schur", None) is not None and hasattr(blk, "_encode_clean_attn_and_norm"):
                ac, hn_s, _ = blk._encode_clean_attn_and_norm(
                    x.detach(), cos_4d, sin_4d, None, dense_doc_mask, same_prev, v_0.detach() if v_0 is not None else None
                )
                s_info = blk.in_attn_schur.inspect_pair_purity_on_sample(ac, hn_s)
                schur_p_and_means.append(s_info["mean_p_and"])
            else:
                schur_p_and_means.append(None)

        if hasattr(blk, "forward_with_ve"):
            x, v_0 = blk.forward_with_ve(
                x, x_0, cos_4d, sin_4d, None, dense_doc_mask, same_prev, (v_0, ve_tok)
            )
        elif hasattr(model, "_embed_and_smear"):
            x, v_0 = blk(x, x_0, cos_4d, sin_4d, None, dense_doc_mask, same_prev, v_0)
        else:
            x, v_0 = blk(x, x_0, cos_4d, sin_4d, dense_doc_mask, same_prev, v_0)

        x.retain_grad()
        layer_outputs.append(x)
        if n_lay >= 4 and l_idx < n_half:
            enc_stack.append(x)
            enc_idx_stack.append(l_idx)

    if getattr(model, "causal_mtp_sweep", None) is not None:
        if hasattr(model, "_embed_and_smear"):
            delta_mtp, _ = model.causal_mtp_sweep(x, None, None)
        else:
            delta_mtp, _ = model.causal_mtp_sweep(x, None, mask_pack.doc_same)
        x = x + delta_mtp

    ctx_ket = F.rms_norm(x, (model.real_dim,), eps=1.0e-6)
    if getattr(model, "score_refiner", None) is not None:
        z_final = model.score_refiner.transport_ket_deterministically(ctx_ket)
    else:
        z_final = ctx_ket

    if hasattr(model, "_embed_and_smear"):
        copy_lo, _ = model.copy_gate(
            xb, ket0_re, ket0_im, z_final, mask_pack.doc_same, model.online_uni_token_probs
        )
        uni_scale = F.softplus(model.uni_prior_logit.float()).to(z_final.dtype)
        uni_bias = uni_scale * (
            torch.log(model.online_uni_token_probs.detach().clamp_min(1.0e-9))
            .to(z_final.dtype)
            .view(1, 1, -1)
        )
        if hasattr(model, "_project_valid_vocab_logits"):
            lg = model._project_valid_vocab_logits(z_final) + uni_bias
        else:
            lg = F.linear(z_final, model.lm_head.weight[:, : model.real_dim][:VALID_FINEWEB_VOCAB_SIZE]) + uni_bias
        copy_idx = xb.unsqueeze(1).expand(xb.size(0), seq_len, seq_len)
        lg = lg.scatter_add(dim=-1, index=copy_idx, src=copy_lo.to(lg.dtype))
        cap = float(model.cfg.logit_softcap)
        capped = cap * torch.tanh(lg.float() * (1.0 / cap))
    else:
        copy_lo, _ = model.copy_gate(ket0_re, ket0_im, z_final, mask_pack.doc_same)
        capped = model.compute_logits(xb, z_final, copy_lo)[..., :VALID_FINEWEB_VOCAB_SIZE].float()

    ce_loss = F.cross_entropy(capped.reshape(-1, VALID_FINEWEB_VOCAB_SIZE), yb.reshape(-1))
    return EagerLayerTracePack(
        x_0=x_0,
        layer_inputs=layer_inputs,
        layer_outputs=layer_outputs,
        z_final=z_final,
        ce_loss=ce_loss,
        skip_bridge_stats=skip_bridge_stats,
        ve_gate_means=ve_gate_means,
        schur_p_and_means=schur_p_and_means,
    )


def inspect_model_skip_gates_and_jacobians(
    model: Any,
    x_eval: Tensor,
    y_eval: Tensor,
    label: str = "model",
    hutchinson_probes: int = JACOBIAN_HUTCHINSON_PROBES,
) -> dict[str, Any]:
    """Compute exact CE loss-gradient & Hutchinson VJP Jacobian propagation across `0..L` (`<= 8` args)."""
    was_tr = model.training
    model.eval()
    dev = next(model.parameters()).device
    n_take = max(1, min(JACOBIAN_DEFAULT_EVAL_SEQS, int(x_eval.size(0))))
    xb = x_eval[:n_take].to(dev)
    yb = y_eval[:n_take].to(dev)
    amp_on = dev.type == "cuda"

    model.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
        trace = _trace_eager_baton_forward_for_jacobian(model, xb, yb)

    targets_list: list[Tensor] = [trace.x_0, *trace.layer_outputs]
    ce_grads = torch.autograd.grad(
        trace.ce_loss,
        targets_list,
        retain_graph=True,
        allow_unused=True,
    )

    n_probes = max(1, int(hutchinson_probes))
    bt_tokens = float(xb.numel())
    d_real = int(trace.z_final.size(-1))
    inv_sqrt_d = 1.0 / math.sqrt(float(d_real))
    hutch_sq_sums = [0.0 for _ in targets_list]

    gen = torch.Generator(device=dev).manual_seed(202687)
    for k_p in range(n_probes):
        rad = (
            torch.randint(0, 2, trace.z_final.shape, generator=gen, device=dev, dtype=torch.int8)
            .to(torch.float32)
            .mul_(2.0)
            .sub_(1.0)
            .mul_(inv_sqrt_d)
        )
        v_dot = (trace.z_final.float() * rad).sum()
        vjp_grads = torch.autograd.grad(
            v_dot,
            targets_list,
            retain_graph=(k_p + 1 < n_probes),
            allow_unused=True,
        )
        for idx_t, vg in enumerate(vjp_grads):
            if vg is not None:
                hutch_sq_sums[idx_t] += float(vg.detach().float().square().sum().item()) / bt_tokens

    per_layer: list[dict[str, Any]] = []
    grad_rms_vals: list[float] = []
    jacobian_vals: list[float] = []

    x0_g = ce_grads[0]
    x0_grad_rms = (
        float(x0_g.detach().float().square().mean().sqrt().item()) if x0_g is not None else 0.0
    )
    x0_jac = math.sqrt(hutch_sq_sums[0] / float(n_probes))

    for l_idx in range(len(trace.layer_outputs)):
        h_in = trace.layer_inputs[l_idx].detach().float()
        h_out = trace.layer_outputs[l_idx].detach().float()
        in_rms = float(h_in.square().mean().sqrt().item())
        out_rms = float(h_out.square().mean().sqrt().item())
        delta_rms = float((h_out - h_in).square().mean().sqrt().item())
        rel_vel = delta_rms / max(1.0e-8, in_rms)

        cg = ce_grads[l_idx + 1]
        g_rms = float(cg.detach().float().square().mean().sqrt().item()) if cg is not None else 0.0
        j_norm = math.sqrt(hutch_sq_sums[l_idx + 1] / float(n_probes))
        grad_rms_vals.append(g_rms)
        jacobian_vals.append(j_norm)

        blk = model.blocks[l_idx]
        lam_x, lam_x0 = 1.0, 0.0
        if hasattr(blk, "effective_highway_scalars"):
            lam_x, lam_x0 = blk.effective_highway_scalars()
        elif getattr(blk, "block_lambdas", None) is not None:
            lam_x, lam_x0 = map(float, blk.block_lambdas.detach().float().cpu().tolist()[:2])

        per_layer.append(
            {
                "layer": l_idx,
                "role": "encoder" if l_idx < len(trace.layer_outputs) // 2 else "decoder",
                "in_rms": round(in_rms, 5),
                "out_rms": round(out_rms, 5),
                "rel_residual_velocity": round(rel_vel, 5),
                "lambda_x": round(lam_x, 5),
                "lambda_x0": round(lam_x0, 5),
                "ce_grad_rms": round(g_rms, 6),
                "hutchinson_jacobian_norm": round(j_norm, 6),
                "ve_gate_mean": trace.ve_gate_means[l_idx],
                "schur_p_and": trace.schur_p_and_means[l_idx],
            }
        )

    model.zero_grad(set_to_none=True)
    if was_tr:
        model.train()

    max_g = max(grad_rms_vals) if grad_rms_vals else 0.0
    min_g = min(grad_rms_vals) if grad_rms_vals else 0.0
    grad_min_max_ratio = min_g / max(1.0e-12, max_g)
    max_j = max(jacobian_vals) if jacobian_vals else 0.0
    min_j = min(jacobian_vals) if jacobian_vals else 0.0
    jac_min_max_ratio = min_j / max(1.0e-12, max_j)
    finite_ok = all(math.isfinite(g) for g in grad_rms_vals) and all(
        math.isfinite(j) for j in jacobian_vals
    )
    skip_means = [float(s["gate_mean"]) for s in trace.skip_bridge_stats]

    return {
        "label": label,
        "num_layers": int(model.num_layers),
        "complex_dim": int(model.complex_dim),
        "real_dim": int(model.real_dim),
        "aspect_ratio_d_real_over_l": round(float(model.real_dim) / float(max(1, model.num_layers)), 3),
        "probe_ce_loss": round(float(trace.ce_loss.detach().item()), 5),
        "x0_ce_grad_rms": round(x0_grad_rms, 6),
        "x0_hutchinson_jacobian_norm": round(x0_jac, 6),
        "grad_rms_min_over_max": round(grad_min_max_ratio, 5),
        "jacobian_min_over_max": round(jac_min_max_ratio, 5),
        "mean_unet_skip_gate": round(float(np.mean(skip_means)), 5) if skip_means else 0.0,
        "finite_gradients": bool(finite_ok),
        "passes_non_vanishing_gate": bool(
            finite_ok and grad_min_max_ratio >= MIN_HEALTHY_GRAD_MIN_MAX_RATIO
        ),
        "unet_skip_bridges": trace.skip_bridge_stats,
        "per_layer": per_layer,
    }


def inspect_checkpoint_skip_gates_and_jacobians(
    ckpt_path: Path,
    device: torch.device,
    hutchinson_probes: int = JACOBIAN_HUTCHINSON_PROBES,
) -> dict[str, Any]:
    """Load `ckpt_path` & run `inspect_model_skip_gates_and_jacobians` on real `Rep64K` tokens."""
    bundle: LoadedCheckpointBundle = load_any_quantum_or_classical_checkpoint(ckpt_path, device=device)
    if bundle.family == "w45b_classical_transformer":
        del bundle
        raise ValueError(f"Skip/Baton Jacobian inspector expects a Quantum Baton checkpoint, got {ckpt_path}")

    eval_seq = bundle.seq_len if (2048 % max(1, bundle.seq_len) == 0) else W87_LOCAL_SEQ_LEN_1024
    x_rep, y_rep = load_representative_shard0_64k_eval_pack(seq_len=eval_seq)
    active_bd = count_active_dense_and_sparse_params(bundle.model)
    rep = inspect_model_skip_gates_and_jacobians(
        model=bundle.model,
        x_eval=x_rep,
        y_eval=y_rep,
        label=ckpt_path.stem,
        hutchinson_probes=hutchinson_probes,
    )
    rep["checkpoint_path"] = str(ckpt_path)
    rep["family"] = bundle.family
    rep["tokens_M"] = bundle.tokens_m
    rep["official_10m_val_ce"] = bundle.saved_official_10m_ce
    rep["active_dense_params_M"] = active_bd.active_dense_params_m
    rep["total_params_M"] = active_bd.total_params_m

    del bundle
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
    return rep


# ==============================================================================
# Pillar 2: Controlled `Wave 87` Deep-Narrow vs. Shallow-Wide Local-GPU Runner
# ==============================================================================
class _PerBlockCompiledTrunkRunner:
    """Per-block `torch.compile` runner avoiding $O(L^2)$ 24-layer mega-graph unrolling & VRAM bloat."""

    def __init__(self, model: Any) -> None:
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        self.model = model
        self.c_blocks = [torch.compile(blk.forward_with_ve, dynamic=False) for blk in model.blocks]
        self.c_skips = (
            [torch.compile(sk, dynamic=False) for sk in model.gated_unet_skips]
            if model.gated_unet_skips is not None
            else None
        )

    def __call__(
        self,
        idx: Tensor,
        x_0: Tensor,
        cos_4d: Tensor,
        sin_4d: Tensor,
        flex_bm: Any,
        dense_doc_mask: Tensor | None,
        same_prev: Tensor,
    ) -> Tensor:
        """Execute compiled individual U-Net skips and `Wave83B` blocks (`7 <= 8` args)."""
        m = self.model
        ve_tensors = [ve_emb(idx) for ve_emb in m.value_embeds]
        x = x_0
        v_0: Tensor | None = None
        n_half = int(m.num_layers) // 2
        enc_stack: list[Tensor] = []
        for l_idx, c_blk in enumerate(self.c_blocks):
            if m.num_layers >= 4 and l_idx >= n_half and enc_stack:
                x_enc = enc_stack.pop()
                dec_slot = l_idx - n_half
                if self.c_skips is not None:
                    x = self.c_skips[dec_slot](x, x_enc)
                else:
                    skip_g = torch.sigmoid(m.skip_weights[dec_slot]).to(x.dtype)
                    x = x + skip_g * x_enc
            b_idx = m.layer_to_ve_bank[l_idx]
            ve_tok = ve_tensors[b_idx] if b_idx is not None else None
            x, v_0 = c_blk(x, x_0, cos_4d, sin_4d, flex_bm, dense_doc_mask, same_prev, (v_0, ve_tok))
            if m.num_layers >= 4 and l_idx < n_half:
                enc_stack.append(x)
        return x


def resolve_wave87_local_micro_batch_size(
    device: torch.device,
    requested_mb: int,
    seq_len: int,
    num_layers: int,
    complex_dim: int,
) -> int:
    """Size `micro_batch_size` safely for `16 GB` `local_rtx5060ti` across `(L, d_complex)` (`<= 8` args)."""
    req = max(1, int(requested_mb))
    if device.type != "cuda":
        return min(req, 4)
    total_gb = float(torch.cuda.get_device_properties(device).total_memory) / (1024.0**3)
    if total_gb >= 35.0:
        return req
    if int(seq_len) >= 2048:
        return min(req, 2)
    if int(complex_dim) <= 192:
        return min(req, 8)
    if int(complex_dim) <= 256:
        return min(req, 4 if int(num_layers) >= 16 else 8)
    return min(req, 4 if int(num_layers) <= 12 else 2)


def run_wave87_deep_narrow_arm(
    arm_spec: Wave87AspectArmSpec,
    runtime: Wave87LocalRuntimeSpec,
    device: torch.device,
    out_json_path: Path | None = None,
    packing_mode: PackingStrategyMode = "bos_aligned_100pct",
    precision_mode: LinearPrecisionMode = "bf16_padded",
) -> dict[str, Any]:
    """Train & certify one `Wave 87` `(L, d)` Deep-Narrow / Shallow-Wide arm on `local_rtx5060ti` (`<= 8` args)."""
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    needed_shards = max(1, (int(runtime.target_tokens) + 99_999_999) // 100_000_000)
    if runtime.ensure_shards:
        ensure_multi_shard_fineweb_cached(max_shards=needed_shards)
    shard_paths = discover_multi_shard_fineweb_paths(max_shards=needed_shards)

    seq_len = int(runtime.seq_len)
    eff_mb = resolve_wave87_local_micro_batch_size(
        device, arm_spec.default_micro_batch, seq_len, arm_spec.num_layers, arm_spec.complex_dim
    )
    eval_mb = max(2, min(8, eff_mb))

    if int(runtime.target_tokens) >= W86_SCREENING_VAL_TOKENS_64K and (2048 % seq_len == 0):
        x_screen, y_screen = load_representative_shard0_64k_eval_pack(seq_len=seq_len)
        screening_scope = "rep_64k_shard0"
    else:
        tiny_tok = max(seq_len * 2, min(W85_XRAY_VAL_TOKENS, int(runtime.target_tokens)))
        x_screen, y_screen = load_shard0_eval_pack_for_seq_len(tiny_tok, seq_len)
        screening_scope = "smoke_prefix"

    x_leg16k, y_leg16k = load_shard0_eval_pack_for_seq_len(max(seq_len * 2, W85_XRAY_VAL_TOKENS), seq_len)
    decile_map = build_empirical_zipf_decile_map(device=device)

    init_b_tok = min(int(runtime.max_batch_tokens), max(seq_len * 2, W87_LOCAL_INIT_BATCH_TOKENS))
    warmup_steps = (
        W87_WARMUP_STEPS_LOCAL
        if int(runtime.target_tokens) >= 10_000_000
        else max(4, int(runtime.target_tokens) // max(1, init_b_tok * 6))
    )
    w86_cfg = Wave86DeepRapidConfig(
        run_key=arm_spec.variant.value, num_layers=arm_spec.num_layers,
        complex_dim=arm_spec.complex_dim, num_ve_banks=arm_spec.num_ve_banks,
        seq_len=seq_len, target_tokens=int(runtime.target_tokens),
        wsd_cooldown_fraction=W87_COOLDOWN_FRACTION_40,
        depth_mup_mode=DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L,
    )
    small_vram_deep = (
        is_cuda
        and (float(torch.cuda.get_device_properties(device).total_memory) / (1024.0**3) < 35.0)
        and arm_spec.num_layers >= 12
    )
    adapter, diff_spec, mup_info = build_wave86_deep_ketflow_adapter(
        cfg=w86_cfg, device=device, micro_batch_size=eff_mb, warmup_steps=warmup_steps,
        compile_cuda=(bool(runtime.compile_cuda) and not small_vram_deep),
        precision_mode=precision_mode, seed=runtime.seed,
    )
    if bool(runtime.compile_cuda) and small_vram_deep:
        adapter.model._compiled_ve_trunk_fn = _PerBlockCompiledTrunkRunner(adapter.model)
        adapter.model.enable_compilation()

    p_info = adapter.parameter_breakdown()
    active_bd = count_active_dense_and_sparse_params(adapter.model)
    aspect_ratio = round(float(2 * arm_spec.complex_dim) / float(arm_spec.num_layers), 3)

    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=shard_paths, packing_mode=packing_mode,
        max_streams=max(128, int(runtime.max_batch_tokens) // max(1, seq_len)),
    )
    ctrl = DynamicThermalGapBatchController(
        ThermalBatchControllerConfig(
            initial_batch_tokens=init_b_tok, max_batch_tokens=int(runtime.max_batch_tokens),
            str_threshold=W82_DEFAULT_STR_THRESHOLD, min_dwell_fraction=0.10, patience_evals=1,
            max_lr_multiplier=W82_MAX_LR_MULTIPLIER, freeze_during_quench=True,
        )
    )
    ema_tracker = PolymorphicZeroAllocEMATracker(adapter.model, shadow_dtype=torch.float32)

    tok_m_tag = round(runtime.target_tokens / 1.0e6, 2)
    est_steps = max(10, int(runtime.target_tokens) // max(seq_len, init_b_tok * 2))
    logger = ColabMirroredExperimentLogger(
        ExperimentIntentSpec(
            run_key=arm_spec.variant.value, wave_id="W87", plan_id="EXPERIMENT_PLAN_108",
            task_domain="fineweb_speedrun",
            hypothesis_intent=(
                f"Wave 87 ({tok_m_tag}M tok) {arm_spec.role_description} with Depth-muP "
                f"({mup_info['trunk_lr_multiplier']:.4f}x) + D2 Ket-Flow (S=0) + 40% WSD cooldown."
            ),
            architecture_summary=(
                f"W87 {arm_spec.num_layers}L d={arm_spec.complex_dim} (D={2*arm_spec.complex_dim}, "
                f"D/L={aspect_ratio}) ve={arm_spec.num_ve_banks} ({active_bd.active_dense_params_m:.2f}M active dense, "
                f"{p_info['total_params']/1e6:.2f}M total, mb={eff_mb})"
            ),
            hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
            arch_family="wave87_deep_narrow_ketflow_local",
            batch_size=max(1, init_b_tok // max(1, seq_len)), seq_len=seq_len, total_steps=est_steps,
            target_tokens_M=round(runtime.target_tokens / 1.0e6, 3),
            params_M=round(float(p_info["total_params"]) / 1.0e6, 4),
            active_dense_params_M=active_bd.active_dense_params_m,
            embed_dim=adapter.embed_dim, num_layers=adapter.num_layers,
            schedule="wsd_cd40_depth_mup_ketflow_s0_soup",
        ),
        out_json_path=out_json_path,
    )

    step0_ce, step0_top1 = eval_polymorphic_xray_ce_and_top1(adapter, x_screen, y_screen, micro_batch=eval_mb)
    step0_leg16, _ = eval_polymorphic_xray_ce_and_top1(adapter, x_leg16k, y_leg16k, micro_batch=eval_mb)
    ctrl.observe_checkpoint(0, runtime.target_tokens, step0_ce, step0_ce)
    logger.log_eval(
        step=0,
        metrics={
            "tokens_M": 0.0, "compute_tflops": 0.0, "tau_progress": 0.0, "val_ce": step0_ce,
            "top1_acc": step0_top1 * 100.0, "legacy_16k_val_ce": round(step0_leg16, 5),
            "eval_scope": screening_scope, "eval_tokens": int(x_screen.numel()),
        },
    )

    checkpoints: list[dict[str, Any]] = [
        {
            "step": 0.0, "tokens_M": 0.0, "hot_val_ce": round(step0_ce, 5),
            "slow_ema_val_ce": round(step0_ce, 5), "legacy_16k_val_ce": round(step0_leg16, 5),
            "eval_scope": screening_scope,
        }
    ]
    soup_anchor_states: list[tuple[str, dict[str, Tensor]]] = []
    saved_quench_onset = False
    quench_start_tau = 1.0 - W87_COOLDOWN_FRACTION_40
    DEFAULT_W87_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    shard0_path = FINEWEB_CACHE_DIR_900M / "fineweb_val_000000.bin"

    if is_cuda:
        torch.cuda.synchronize()
    t_wall0 = time.perf_counter()
    steady_sec = 0.0
    steady_toks = 0
    consumed_tokens = 0
    step = 0
    eval_iv = max(1, int(runtime.eval_interval_tokens))
    next_eval_tok = min(2_097_152, eval_iv)

    while consumed_tokens < int(runtime.target_tokens):
        cur_b_tok = ctrl.current_batch_tokens
        bsz = max(1, cur_b_tok // seq_len)
        step_tok = bsz * seq_len
        step += 1
        tau_after = min(
            1.0, float(consumed_tokens + step_tok) / float(max(1, runtime.target_tokens))
        )
        in_quench = tau_after >= quench_start_tau

        if in_quench and (not saved_quench_onset):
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

        if step % 25 == 0 or consumed_tokens >= int(runtime.target_tokens):
            logger.log_step(
                step=step,
                train_ce=tr_loss,
                tok_per_s=cur_tps,
                lr_mult=eff_lr_mult,
                consumed_tokens=consumed_tokens,
            )

        is_done = consumed_tokens >= int(runtime.target_tokens)
        hit_eval = (
            is_done
            or consumed_tokens >= next_eval_tok
            or (consumed_tokens // eval_iv > (consumed_tokens - step_tok) // eval_iv)
        )
        if hit_eval:
            next_eval_tok = (
                eval_iv if consumed_tokens < eval_iv else ((consumed_tokens // eval_iv) + 1) * eval_iv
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
                target_tokens=runtime.target_tokens,
                hot_val_ce=snap["hot_val_ce"],
                slow_ema_val_ce=snap["slow_ema_val_ce"],
            )
            if dec.stepped_up and (not in_quench):
                adapter.set_dynamic_batch_hyperparams(
                    dec.new_lr_multiplier, dec.new_muon_momentum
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
            snap_rec["batch_tokens"] = ctrl.current_batch_tokens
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
                f"  [{arm_spec.variant.value} | {consumed_tokens/1e6:5.2f}M | B={ctrl.current_batch_tokens//1024}K] "
                f"Rep64K={best_cur:.4f} (Leg16K={leg16_ce:.4f}) | Top1={top1_cur*100:.2f}% | {cur_tps:,.0f} tok/s",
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
    off_single = evaluate_wave80_chunked_official_shard0_validation(
        adapter, shard0_path=shard0_path, val_tokens_budget=runtime.shard0_val_tokens,
        batch_size=min(8, eval_mb), seq_len=seq_len,
    )
    off_best = off_single
    soup_report: dict[str, Any] = {"status": "disabled"}

    if soup_anchor_states:
        soup_report, best_soup_sd = _certify_inmemory_trajectory_soup(
            adapter=adapter, anchor_states=soup_anchor_states, sd_final=sd_final,
            x_xray=x_screen, y_xray=y_screen, shard0_path=shard0_path,
            shard0_val_tokens=runtime.shard0_val_tokens, seq_len=seq_len,
        )
        if best_soup_sd is not None and "official_10m_shard0_t1024_soup" in soup_report:
            soup_cand = soup_report["official_10m_shard0_t1024_soup"]
            if soup_cand["official_shard0_val_ce"] < off_single["official_shard0_val_ce"]:
                off_best = soup_cand
                sd_final = best_soup_sd
                adapter.model.load_state_dict(sd_final, strict=True)

    ckpt_path = DEFAULT_W87_CKPT_DIR / f"{arm_spec.variant.value}_best_certified.pt"
    torch.save(
        {
            "run_key": arm_spec.variant.value, "w84_diffusion_spec": asdict(diff_spec),
            "depth_mup_info": mup_info, "tokens_consumed": consumed_tokens,
            "official_10m_shard0_primary": off_best, "state_dict": sd_final,
        },
        ckpt_path,
    )

    xray_report = compute_stratified_nat_gap_xray(
        adapter, x_screen[: min(16, int(x_screen.size(0)))], y_screen[: min(16, int(y_screen.size(0)))],
        decile_map, ref_profile=None, micro_batch=eval_mb,
    )
    jac_report = inspect_model_skip_gates_and_jacobians(
        model=adapter.model, x_eval=x_screen, y_eval=y_screen, label=arm_spec.variant.value,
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
    best_off_ce = float(off_best["official_shard0_val_ce"])
    best_off_top1 = float(off_best["official_shard0_top1_pct"])
    total_tflops = compute_active_dense_tflops(active_bd.active_dense_params_m, consumed_tokens / 1.0e6)

    logger.inner.completed = True
    logger.log_official_shard0(
        step=step,
        metrics={
            "tokens_M": round(consumed_tokens / 1.0e6, 3), "compute_tflops": total_tflops,
            "tau_progress": 1.0, "val_ce": best_off_ce, "top1_acc": best_off_top1, "tok_per_s": avg_tps,
        },
    )

    del adapter
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    rep64_best = min(final_snap["hot_val_ce"], final_snap["slow_ema_val_ce"])
    arm_out: dict[str, Any] = {
        "run_key": arm_spec.variant.value, "variant": arm_spec.variant.value,
        "role_description": arm_spec.role_description, "checkpoint_path": str(ckpt_path),
        "num_layers": arm_spec.num_layers, "complex_dim": arm_spec.complex_dim,
        "real_dim": 2 * arm_spec.complex_dim, "num_ve_banks": arm_spec.num_ve_banks,
        "aspect_ratio_d_real_over_l": aspect_ratio, "depth_mup_info": mup_info,
        "total_params_M": round(float(p_info["total_params"]) / 1.0e6, 4),
        "active_dense_params_M": active_bd.active_dense_params_m,
        "sparse_lookup_params_M": active_bd.sparse_lookup_params_m,
        "compute_tflops": round(total_tflops, 2), "tokens_M": round(consumed_tokens / 1.0e6, 3),
        "steps_executed": step, "tok_per_s": round(avg_tps, 1),
        "train_wall_min": round(train_wall_s / 60.0, 2), "peak_vram_mb": round(peak_vram_mb, 2),
        "final_rep64k_val_ce": round(rep64_best, 5),
        "final_legacy_16k_val_ce": round(final_snap["legacy_16k_val_ce"], 5),
        "official_10m_val_ce": round(best_off_ce, 5), "official_10m_top1_pct": round(best_off_top1, 3),
        "rep64k_minus_official_10m_nats": round(rep64_best - best_off_ce, 5),
        "legacy_16k_minus_official_10m_nats": round(final_snap["legacy_16k_val_ce"] - best_off_ce, 5),
        "trajectory_soup": soup_report, "stratified_xray": xray_report,
        "skip_and_jacobian_audit": jac_report, "powerlaw_asymptote": asymptote,
        "checkpoints": checkpoints,
    }
    arm_sum_path = DEFAULT_W87_CKPT_DIR / f"{arm_spec.variant.value}_arm_summary.json"
    arm_sum_path.write_text(json.dumps(arm_out, indent=2), encoding="utf-8")
    return arm_out


def _try_load_completed_wave87_arm(
    arm_spec: Wave87AspectArmSpec,
    target_tokens: int,
    device: torch.device,
) -> dict[str, Any] | None:
    """Reload an already-certified `Wave 87` arm matching `target_tokens` (`<= 8` args)."""
    key = arm_spec.variant.value
    ckpt_p = DEFAULT_W87_CKPT_DIR / f"{key}_best_certified.pt"
    arm_sum_p = DEFAULT_W87_CKPT_DIR / f"{key}_arm_summary.json"
    res_p = REPO_ROOT / ".cache" / "live_logs" / f"{key}_results.json"
    tgt_m = float(target_tokens) / 1.0e6
    if arm_sum_p.is_file() and ckpt_p.is_file():
        cached = json.loads(arm_sum_p.read_text(encoding="utf-8"))
        if abs(float(cached.get("tokens_M", 0.0)) - tgt_m) <= max(0.5, 0.05 * tgt_m):
            return cached
    if not (ckpt_p.is_file() and res_p.is_file()):
        return None
    res_j = json.loads(res_p.read_text(encoding="utf-8"))
    if not res_j.get("completed") or res_j.get("official_10m_val_ce") is None:
        return None
    tok_m = float(res_j.get("live_tokens_M", res_j.get("target_tokens_M", 0.0)))
    if abs(tok_m - tgt_m) > max(0.5, 0.05 * tgt_m):
        return None

    ckpt_meta = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    jac_rep = inspect_checkpoint_skip_gates_and_jacobians(ckpt_p, device=device)
    last_ev = (res_j.get("evals") or [{}])[-1]
    off_ce = float(res_j["official_10m_val_ce"])
    off_top1 = float(res_j.get("official_10m_top1_acc", 0.0))
    rep64 = float(last_ev.get("val_ce", res_j.get("final_val_ce", off_ce)))
    leg16 = float(last_ev.get("legacy_16k_val_ce", rep64))
    tot_m = float(res_j.get("params_M", 0.0))
    act_m = float(res_j.get("active_dense_params_M", jac_rep.get("active_dense_params_M", 0.0)))
    rebuilt: dict[str, Any] = {
        "run_key": key, "variant": key, "role_description": arm_spec.role_description,
        "checkpoint_path": str(ckpt_p), "num_layers": arm_spec.num_layers,
        "complex_dim": arm_spec.complex_dim, "real_dim": 2 * arm_spec.complex_dim,
        "num_ve_banks": arm_spec.num_ve_banks,
        "aspect_ratio_d_real_over_l": round(float(2 * arm_spec.complex_dim) / float(arm_spec.num_layers), 3),
        "depth_mup_info": ckpt_meta.get("depth_mup_info", {}),
        "total_params_M": round(tot_m, 4), "active_dense_params_M": round(act_m, 4),
        "sparse_lookup_params_M": round(max(0.0, tot_m - act_m), 4),
        "compute_tflops": round(float(res_j.get("compute_tflops", 0.0)), 2),
        "tokens_M": round(tok_m, 3), "steps_executed": int(res_j.get("current_step", 0)),
        "tok_per_s": round(float(res_j.get("avg_tok_per_s", 0.0)), 1),
        "train_wall_min": round(float(res_j.get("wall_min", 0.0)), 2), "peak_vram_mb": 0.0,
        "final_rep64k_val_ce": round(rep64, 5), "final_legacy_16k_val_ce": round(leg16, 5),
        "official_10m_val_ce": round(off_ce, 5), "official_10m_top1_pct": round(off_top1, 3),
        "rep64k_minus_official_10m_nats": round(rep64 - off_ce, 5),
        "legacy_16k_minus_official_10m_nats": round(leg16 - off_ce, 5),
        "skip_and_jacobian_audit": jac_rep, "reused_from_completed_checkpoint": True,
    }
    arm_sum_p.write_text(json.dumps(rebuilt, indent=2), encoding="utf-8")
    return rebuilt


# ==============================================================================
# Pillar 3: Empirical `(L, D)` Depth & Aspect-Ratio Scaling Law Fitter
# ==============================================================================
def fit_depth_and_aspect_scaling_laws(
    iso_token_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fit bivariate OLS `CE ~ b0 + b_L * ln(L) + b_D * ln(D_real)` on controlled `(L, D)` anchors."""
    valid = [
        r for r in iso_token_rows
        if r.get("official_10m_val_ce") is not None
        and int(r.get("num_layers", 0)) > 0 and int(r.get("real_dim", 0)) > 0
    ]
    if len(valid) < 3:
        return {"anchor_count": len(valid), "status": "insufficient_anchors_for_bivariate_fit"}

    ln_l = np.asarray([math.log(float(r["num_layers"])) for r in valid], dtype=np.float64)
    ln_d = np.asarray([math.log(float(r["real_dim"])) for r in valid], dtype=np.float64)
    y_ce = np.asarray([float(r["official_10m_val_ce"]) for r in valid], dtype=np.float64)

    x_mat = np.column_stack([np.ones_like(ln_l), ln_l, ln_d])
    beta, _, _, _ = np.linalg.lstsq(x_mat, y_ce, rcond=None)
    pred = x_mat @ beta
    ss_res = float(np.sum(np.square(y_ce - pred)))
    ss_tot = float(np.sum(np.square(y_ce - y_ce.mean())))
    r2 = 1.0 - ss_res / max(1.0e-12, ss_tot)
    rmse = math.sqrt(ss_res / float(len(valid)))

    # Under iso-trunk FLOPs (N_trunk ~ L * D^2 = const => d ln(D) = -0.5 d ln(L)),
    # d(CE)/d(ln L)|_{L*D^2=const} = b_L - 0.5 * b_D: negative means deeper-narrower wins per trunk FLOP!
    iso_trunk_flop_depth_slope = float(beta[1] - 0.5 * beta[2])
    return {
        "anchor_count": len(valid), "ols_intercept": round(float(beta[0]), 5),
        "slope_d_ce_per_ln_layers": round(float(beta[1]), 5),
        "slope_d_ce_per_ln_real_dim": round(float(beta[2]), 5),
        "nats_gained_per_doubling_depth_fixed_width": round(float(beta[1] * math.log(2.0)), 5),
        "nats_gained_per_doubling_width_fixed_depth": round(float(beta[2] * math.log(2.0)), 5),
        "iso_trunk_flop_slope_bL_minus_half_bD": round(iso_trunk_flop_depth_slope, 5),
        "r2": round(r2, 5), "rmse_nats": round(rmse, 5),
    }


def run_wave87_local_aspect_suite(
    variants: tuple[Wave87AspectVariant, ...],
    runtime: Wave87LocalRuntimeSpec,
    device: torch.device,
    summary_json_path: Path | None = None,
    reuse_completed: bool = False,
) -> dict[str, Any]:
    """Execute `variants` sequentially on `local_rtx5060ti` and evaluate `H3`/`H4` scaling gates."""
    t0 = time.perf_counter()
    results_by_key: dict[str, dict[str, Any]] = {}
    arm_rows: list[dict[str, Any]] = []

    for var in variants:
        spec = get_wave87_aspect_arm_spec(var)
        print(f"\n=== [Wave 87 Local GPU Arm] {var.value} | {spec.role_description} ===", flush=True)
        res = (
            _try_load_completed_wave87_arm(spec, runtime.target_tokens, device)
            if reuse_completed
            else None
        )
        if res is not None:
            print(
                f"  [Reused Certified Arm] {var.value}: Off10.49M={res['official_10m_val_ce']:.4f}, "
                f"Rep64K={res['final_rep64k_val_ce']:.4f}, Leg16K={res['final_legacy_16k_val_ce']:.4f}",
                flush=True,
            )
        else:
            res = run_wave87_deep_narrow_arm(arm_spec=spec, runtime=runtime, device=device)
        results_by_key[var.value] = res
        arm_rows.append(res)

    scaling_fit = fit_depth_and_aspect_scaling_laws(arm_rows)
    comparisons: dict[str, Any] = {}
    k_a = Wave87AspectVariant.W87A_6L_D128.value
    k_b = Wave87AspectVariant.W87B_24L_D128.value
    k_c = Wave87AspectVariant.W87C_6L_D256.value
    k_d = Wave87AspectVariant.W87D_16L_D192.value
    k_e = Wave87AspectVariant.W87E_20L_D256.value

    if k_a in results_by_key and k_b in results_by_key:
        delta_d128 = results_by_key[k_b]["official_10m_val_ce"] - results_by_key[k_a]["official_10m_val_ce"]
        comparisons["fixed_narrow_d128_24l_minus_6l_nats"] = round(delta_d128, 5)
        comparisons["h3a_24l_d128_beats_6l_d128_by_80mnat"] = bool(delta_d128 <= -0.080)

    if k_c in results_by_key and k_e in results_by_key:
        delta_d256 = results_by_key[k_e]["official_10m_val_ce"] - results_by_key[k_c]["official_10m_val_ce"]
        comparisons["fixed_medium_d256_20l_minus_6l_nats"] = round(delta_d256, 5)
        comparisons["h3b_20l_d256_beats_6l_d256_by_80mnat"] = bool(delta_d256 <= -0.080)

    if k_c in results_by_key and k_d in results_by_key:
        delta_iso_flop = results_by_key[k_d]["official_10m_val_ce"] - results_by_key[k_c]["official_10m_val_ce"]
        flop_ratio = results_by_key[k_d]["compute_tflops"] / max(1.0e-6, results_by_key[k_c]["compute_tflops"])
        comparisons["iso_flop_16l_d192_minus_6l_d256_nats"] = round(delta_iso_flop, 5)
        comparisons["iso_flop_compute_ratio_16l_d192_over_6l_d256"] = round(flop_ratio, 4)
        comparisons["h4_deep_narrow_beats_shallow_wider_at_iso_flop"] = bool(delta_iso_flop <= -0.015)

    payload = {
        "wave_id": "W87", "plan_id": "EXPERIMENT_PLAN_108",
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "runtime_spec": asdict(runtime), "arms": arm_rows,
        "hypothesis_comparisons": comparisons, "bivariate_depth_width_scaling_law": scaling_fit,
    }
    if summary_json_path is not None:
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        summary_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload

