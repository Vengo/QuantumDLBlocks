"""Wave 83A Boson-MLP Spectrum, U-Net Highway, & Out-of-Doc Recall Probe (`EXPERIMENT_PLAN_103.md`).

Provenance & Mathematical Rationale
-----------------------------------
Promotes `scripts/out_of_doc_recall_mlp_spectrum_and_fact_probe.py` from `scripts/TOOLING_BACKLOG.md`
into reusable library diagnostics obeying Rules 1–9 of `docs/SCRIPT_BEST_PRACTICES.md`:

1. **Boson-MLP Singular Spectrum & Effective Rank (`audit_boson_mlp_svd_spectrum`)**:
   - Profiles `mlp_up`, `mlp_phase_gate`, and `mlp_down` across layers `L0..L-1` via full `float32`
     singular values (`spectral_norm`, `shannon_eff_rank`, `stable_rank`, `top10pct_energy_share`,
     and `mlp_up` vs `mlp_phase_gate` row cosine alignment).
2. **Activation Sparsity, Dead-Neuron Audit, & Stratified Layer Ablations (`audit_mlp_activation_sparsity_and_layer_ablation`)**:
   - Measures live `FineWeb` Shard-0 `ReLU(mlp_up)^2` active density, dead-neuron counts, heavy-tail
     spike ratios, phase-gate modulation spread, and leave-one-MLP-out $\\Delta\\text{CE}$ stratified across
     `in_doc_copy`, `out_of_doc_recall`, and Zipf `Head D0–D1 / Body D2–D5 / Tail D6–D9`.
3. **U-Net Skip & Value-Residual Highway Audit (`audit_unet_skip_and_v0_highway_gates`)**:
   - Extracts learned `skip_weights`, `block_lambdas`, `v0_mix_logit`, `xsa_alpha`, `smear_lambda`,
     and `uni_prior_scale`, plus stratified ablations (`zero_unet_skips`, `zero_x0_highway`,
     `zero_v0_value_residual`).
4. **Vocabulary Zipf `D0..D9` Norm-Starvation Audit (`audit_vocab_zipf_decile_norm_and_alignment`)**:
   - Profiles `wte_ket` vs `lm_head` L2 norms, ket-detector cosine alignment, and unigram log-prior
     bias across all `10` Zipf frequency deciles (`D0..D9`) plus padded Tensor-Core ghost rows.
5. **2-Fold Held-Out Value-Embedding & Encoder-Skip Headroom Probe (`probe_value_embedding_and_skip_headroom`)**:
   - Fits closed-form score-matching Ridge adapters $W_{\\text{probe}} = (Z^\\top Z + \\lambda I)^{-1} Z^\\top (-\\nabla_{x_{\\text{final}}} \\mathcal{L})$
     on Fold A and evaluates exact `50,257`-vocab softcapped $\\Delta\\text{CE}$ on disjoint Fold B (2-fold CV)
     to quantify out-of-sample `token_ve_identity`, `encoder_unet_skip`, and `joint_ve_plus_skip` headroom.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F

from .architecture_xray_diagnostics import (
    FINEWEB_BOS_TOKEN_ID,
    NUM_ZIPF_DECILES,
    VALID_FINEWEB_VOCAB_SIZE,
)
from .wave77_quantum_routing_primitives import build_bos_anchor_sink_doc_masks

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_103.md Section 3)
# ==============================================================================
W83_SVD_EPS: float = 1.0e-8
W83_FACT_RIDGE_LAMBDA: float = 25.0
W83_RIDGE_STEP_GRID: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0, 4.0)
W83_SUPPRESS_GATE_LOGIT: float = -50.0


@dataclass(frozen=True)
class FactRecallProbeConfig:
    """Configuration for the 5-axis MLP spectrum & factual-recall probe (`<= 8` fields, Rule 2)."""

    micro_batch: int = 4
    ridge_lambda: float = W83_FACT_RIDGE_LAMBDA
    run_per_layer_mlp_ablation: bool = True
    run_highway_ablations: bool = True
    run_ridge_headroom_probe: bool = True


# ==============================================================================
# Shared Stratified Token-NLL Evaluator (Copy vs Recall & Zipf Head/Body/Tail)
# ==============================================================================
@torch.no_grad()
def _build_token_strata_masks(
    x_eval: Tensor,
    y_eval: Tensor,
    decile_map: Tensor,
) -> dict[str, Tensor]:
    """Build boolean `(B, T)` masks for `in_doc_copy`, `out_of_doc_recall`, and Zipf tiers (`<= 8` args)."""
    bsz, seq_len = x_eval.shape
    dev = x_eval.device
    doc_same = build_bos_anchor_sink_doc_masks(x_eval).doc_same
    t_idx = torch.arange(seq_len, device=dev).unsqueeze(1)
    s_idx = torch.arange(seq_len, device=dev).unsqueeze(0)
    causal_doc = (s_idx <= t_idx).unsqueeze(0) & doc_same
    tok_eq = y_eval.unsqueeze(2) == x_eval.unsqueeze(1)
    in_doc_copy = (tok_eq & causal_doc).any(dim=-1)

    d_map = decile_map.to(dev)
    tgt_dec = d_map[y_eval.clamp(0, d_map.numel() - 1)]
    return {
        "overall": torch.ones((bsz, seq_len), dtype=torch.bool, device=dev),
        "in_doc_copy": in_doc_copy,
        "out_of_doc_recall": ~in_doc_copy,
        "head_d0_d1": tgt_dec <= 1,
        "body_d2_d5": (tgt_dec >= 2) & (tgt_dec <= 5),
        "tail_d6_d9": tgt_dec >= 6,
    }


@torch.no_grad()
def evaluate_stratified_token_ce_eager(
    model: Any,
    x_eval: Tensor,
    y_eval: Tensor,
    decile_map: Tensor,
    micro_batch: int = 4,
) -> dict[str, float]:
    """Evaluate exact `50,257`-vocab CE across `overall`, `copy/recall`, and Zipf tiers eagerly (`<= 8` args)."""
    was_train = model.training
    model.eval()
    dev = next(model.parameters()).device
    xb_all = x_eval.to(dev)
    yb_all = y_eval.to(dev)
    strata = _build_token_strata_masks(xb_all, yb_all, decile_map)

    bsz, seq_len = xb_all.shape
    mb = max(1, min(int(micro_batch), bsz))
    amp_on = dev.type == "cuda"
    cap = float(model.cfg.logit_softcap)
    uni_scale = F.softplus(model.uni_prior_logit.float())
    uni_bias = (
        uni_scale * torch.log(model.online_uni_token_probs.detach().float().clamp_min(1.0e-9))
    ).view(1, 1, -1).to(dev)

    token_nll = torch.empty((bsz, seq_len), dtype=torch.float32, device=dev)
    saved_trunk = getattr(model, "_compiled_trunk_fn", None)
    model._compiled_trunk_fn = None
    try:
        for b0 in range(0, bsz, mb):
            b1 = min(bsz, b0 + mb)
            xb = xb_all[b0:b1]
            yb = yb_all[b0:b1]
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
                x_fin, copy_lo, _, _ = model.encode_trunk_features(
                    xb, targets_for_mtp=None, force_eager=True
                )
                if hasattr(model, "_project_valid_vocab_logits"):
                    raw_lg = model._project_valid_vocab_logits(x_fin)
                else:
                    raw_lg = model.lm_head(x_fin)[..., :VALID_FINEWEB_VOCAB_SIZE]
            comb = raw_lg.float() + uni_bias
            c_idx = xb.unsqueeze(1).expand(b1 - b0, seq_len, seq_len)
            comb = comb.scatter_add(dim=-1, index=c_idx, src=copy_lo.float())
            capped = cap * torch.tanh(comb * (1.0 / cap))
            nll_flat = F.cross_entropy(
                capped.reshape(-1, VALID_FINEWEB_VOCAB_SIZE),
                yb.reshape(-1),
                reduction="none",
            )
            token_nll[b0:b1] = nll_flat.view(b1 - b0, seq_len)
    finally:
        model._compiled_trunk_fn = saved_trunk
        if was_train:
            model.train()

    out: dict[str, float] = {}
    for name, mask in strata.items():
        cnt = int(mask.sum().item())
        val = float(token_nll[mask].mean().item()) if cnt > 0 else 0.0
        out[f"{name}_ce"] = round(val, 5)
    return out


def _delta_strata_dict(pert: dict[str, float], base: dict[str, float]) -> dict[str, float]:
    """Compute rounded `pert[k] - base[k]` across all stratified CE keys (`<= 8` args)."""
    return {k: round(pert[k] - base[k], 5) for k in base}


# ==============================================================================
# Axis 1: Boson-MLP Singular-Value Spectrum & Effective Rank
# ==============================================================================
def _svd_matrix_metrics(mat: Tensor) -> dict[str, float]:
    """Compute spectral norm, Frobenius norm, Shannon effective rank, & stable rank (`<= 8` args)."""
    w = mat.detach().float()
    svals = torch.linalg.svdvals(w)
    sq = svals.square()
    total_e = float(sq.sum().item())
    if total_e <= W83_SVD_EPS or svals.numel() == 0:
        return {
            "spectral_norm": 0.0,
            "frob_norm": 0.0,
            "shannon_eff_rank": 0.0,
            "eff_rank_utilization": 0.0,
            "stable_rank": 0.0,
            "top10pct_energy_share": 0.0,
        }
    probs = (sq / total_e).clamp_min(1.0e-12)
    entropy = -float((probs * probs.log()).sum().item())
    eff_rank = math.exp(entropy)
    max_rank = float(min(w.size(0), w.size(1)))
    s1_sq = max(W83_SVD_EPS, float(sq[0].item()))
    k10 = max(1, int(round(0.10 * max_rank)))
    top10_share = float(sq[:k10].sum().item()) / total_e
    return {
        "spectral_norm": round(float(svals[0].item()), 5),
        "frob_norm": round(math.sqrt(total_e), 5),
        "shannon_eff_rank": round(eff_rank, 2),
        "eff_rank_utilization": round(eff_rank / max(1.0, max_rank), 4),
        "stable_rank": round(total_e / s1_sq, 2),
        "top10pct_energy_share": round(top10_share, 4),
    }


@torch.no_grad()
def audit_boson_mlp_svd_spectrum(model: Any) -> dict[str, Any]:
    """Profile `mlp_up`, `mlp_phase_gate`, and `mlp_down` singular spectra across layers (`<= 8` args)."""
    layers_out: list[dict[str, Any]] = []
    for l_idx, blk in enumerate(model.blocks):
        w_up = blk.mlp_up.weight.detach().float()
        w_ph = blk.mlp_phase_gate.weight.detach().float()
        w_dn = blk.mlp_down.weight.detach().float()

        up_unit = F.normalize(w_up, dim=-1, eps=W83_SVD_EPS)
        ph_unit = F.normalize(w_ph, dim=-1, eps=W83_SVD_EPS)
        row_cos = (up_unit * ph_unit).sum(dim=-1).abs().mean().item()

        layers_out.append(
            {
                "layer": l_idx,
                "hidden_dim": int(w_up.size(0)),
                "embed_dim": int(w_up.size(1)),
                "up_vs_phase_mean_abs_row_cos": round(float(row_cos), 5),
                "mlp_up": _svd_matrix_metrics(w_up),
                "mlp_phase_gate": _svd_matrix_metrics(w_ph),
                "mlp_down": _svd_matrix_metrics(w_dn),
            }
        )

    mean_down_util = sum(r["mlp_down"]["eff_rank_utilization"] for r in layers_out) / max(
        1, len(layers_out)
    )
    mean_up_util = sum(r["mlp_up"]["eff_rank_utilization"] for r in layers_out) / max(
        1, len(layers_out)
    )
    return {
        "mean_mlp_up_eff_rank_utilization": round(mean_up_util, 4),
        "mean_mlp_down_eff_rank_utilization": round(mean_down_util, 4),
        "per_layer_svd": layers_out,
    }


# ==============================================================================
# Axis 2: Activation Sparsity, Dead-Neuron Audit, & Stratified Layer Ablations
# ==============================================================================
@torch.no_grad()
def audit_mlp_activation_sparsity_and_layer_ablation(
    model: Any,
    x_eval: Tensor,
    y_eval: Tensor,
    decile_map: Tensor,
    cfg: FactRecallProbeConfig,
) -> dict[str, Any]:
    """Measure per-layer `ReLU^2` sparsity, dead neurons, & leave-one-MLP-out $\\Delta\\text{CE}$ (`<= 8` args)."""
    dev = next(model.parameters()).device
    xb_all = x_eval.to(dev)
    bsz, seq_len = xb_all.shape
    mb = max(1, min(int(cfg.micro_batch), bsz))
    amp_on = dev.type == "cuda"
    n_lay = len(model.blocks)
    hidden_dim = int(model.blocks[0].mlp_up.weight.size(0))

    ever_fired = [torch.zeros((hidden_dim,), dtype=torch.bool, device=dev) for _ in range(n_lay)]
    active_sum = [0.0 for _ in range(n_lay)]
    spike_sum = [0.0 for _ in range(n_lay)]
    phase_std_sum = [0.0 for _ in range(n_lay)]
    res_ratio_sum = [0.0 for _ in range(n_lay)]
    n_batches = 0

    for b0 in range(0, bsz, mb):
        b1 = min(bsz, b0 + mb)
        idx = xb_all[b0:b1]
        n_batches += 1
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
            x_0, _, _, same_prev = model._embed_and_smear(idx)
            mask_pack = build_bos_anchor_sink_doc_masks(idx)
            cos_4d, sin_4d = model._get_rope_cos_sin(seq_len, dev)
            t_i = torch.arange(seq_len, device=dev).unsqueeze(1)
            s_i = torch.arange(seq_len, device=dev).unsqueeze(0)
            dense_mask = ((s_i <= t_i).unsqueeze(0) & mask_pack.doc_same).unsqueeze(1)

            x = x_0
            v_0: Tensor | None = None
            n_half = n_lay // 2
            enc_stack: list[Tensor] = []
            ve_list = (
                [ve(idx) for ve in model.value_embeds]
                if getattr(model, "value_embeds", None) is not None
                else []
            )
            ve_map = getattr(model, "layer_to_ve_bank", tuple([None] * n_lay))
            gated_skips = getattr(model, "gated_unet_skips", None)
            for l_idx, blk in enumerate(model.blocks):
                if n_lay >= 4 and l_idx >= n_half and enc_stack:
                    x_enc = enc_stack.pop()
                    d_slot = l_idx - n_half
                    if gated_skips is not None:
                        x = gated_skips[d_slot](x, x_enc)
                    else:
                        skip_g = torch.sigmoid(model.skip_weights[d_slot]).to(x.dtype)
                        x = x + skip_g * x_enc

                lam = blk.block_lambdas.to(x.dtype)
                x_in = lam[0] * x + lam[1] * x_0
                if hasattr(blk, "_encode_ve_attn_and_norm"):
                    b_idx = ve_map[l_idx]
                    ve_tok = ve_list[b_idx] if b_idx is not None else None
                    attn_clean, h_norm, v_0 = blk._encode_ve_attn_and_norm(
                        x_in, cos_4d, sin_4d, None, dense_mask, same_prev, v_0, ve_tok
                    )
                else:
                    attn_clean, h_norm, v_0 = blk._encode_clean_attn_and_norm(
                        x_in, cos_4d, sin_4d, None, dense_mask, same_prev, v_0
                    )
                attn_routed = (
                    blk.in_attn_schur(attn_clean, h_norm)
                    if blk.in_attn_schur is not None
                    else attn_clean
                )
                x_mid = x_in + blk.depth_scale * blk.out_proj(attn_routed)

                m_in = F.rms_norm(x_mid, (x_mid.size(-1),), eps=1.0e-6)
                u_pre = blk.mlp_up(m_in)
                pos_mask = u_pre > 0
                ever_fired[l_idx] |= pos_mask.any(dim=(0, 1))
                active_sum[l_idx] += float(pos_mask.float().mean().item())

                if hasattr(blk, "boson_activation"):
                    from .wave83b_value_embed_and_gated_unet_baton import apply_boson_mlp_envelope

                    boson_amp = apply_boson_mlp_envelope(u_pre, blk.boson_activation).float()
                else:
                    boson_amp = F.relu(u_pre).float().square()
                abs_amp = boson_amp.abs()
                mean_amp = max(W83_SVD_EPS, float(abs_amp.mean().item()))
                spike_sum[l_idx] += float(abs_amp.amax(dim=-1).mean().item()) / mean_amp

                ph_delta = 0.25 * torch.tanh(blk.mlp_phase_gate(m_in).float())
                phase_std_sum[l_idx] += float(ph_delta.std().item())
                mlp_out = blk.depth_scale * blk.mlp_down((boson_amp * (1.0 + ph_delta)).to(m_in.dtype))
                rms_mid = max(W83_SVD_EPS, float(x_mid.float().pow(2).mean().sqrt().item()))
                rms_mlp = float(mlp_out.float().pow(2).mean().sqrt().item())
                res_ratio_sum[l_idx] += rms_mlp / rms_mid

                x = x_mid + mlp_out
                if n_lay >= 4 and l_idx < n_half:
                    enc_stack.append(x)

    base_ce = evaluate_stratified_token_ce_eager(
        model, x_eval, y_eval, decile_map, micro_batch=cfg.micro_batch
    )
    per_layer_stats: list[dict[str, Any]] = []
    for l_idx in range(n_lay):
        dead_cnt = int((~ever_fired[l_idx]).sum().item())
        rec: dict[str, Any] = {
            "layer": l_idx,
            "relu_active_frac": round(active_sum[l_idx] / max(1, n_batches), 4),
            "dead_neurons": dead_cnt,
            "dead_neuron_pct": round(100.0 * dead_cnt / max(1, hidden_dim), 3),
            "boson_max_to_mean_spike_ratio": round(spike_sum[l_idx] / max(1, n_batches), 2),
            "phase_gate_delta_std": round(phase_std_sum[l_idx] / max(1, n_batches), 5),
            "mlp_residual_to_stream_rms_ratio": round(res_ratio_sum[l_idx] / max(1, n_batches), 4),
        }
        if cfg.run_per_layer_mlp_ablation:
            blk = model.blocks[l_idx]
            saved_w = blk.mlp_down.weight.detach().clone()
            try:
                blk.mlp_down.weight.zero_()
                ab_ce = evaluate_stratified_token_ce_eager(
                    model, x_eval, y_eval, decile_map, micro_batch=cfg.micro_batch
                )
                rec["leave_one_mlp_out_delta_ce"] = _delta_strata_dict(ab_ce, base_ce)
            finally:
                blk.mlp_down.weight.copy_(saved_w)
        per_layer_stats.append(rec)

    return {
        "baseline_stratified_ce": base_ce,
        "total_dead_neurons_across_model": sum(r["dead_neurons"] for r in per_layer_stats),
        "per_layer_activation_and_ablation": per_layer_stats,
    }


# ==============================================================================
# Axis 3: U-Net Skip, `x_0` Highway, & `v_0` Value-Residual Telemetry & Ablation
# ==============================================================================
@torch.no_grad()
def audit_unet_skip_and_v0_highway_gates(
    model: Any,
    x_eval: Tensor,
    y_eval: Tensor,
    decile_map: Tensor,
    cfg: FactRecallProbeConfig,
) -> dict[str, Any]:
    """Inspect learned U-Net `skip_weights` / `gated_unet_skips`, `block_lambdas`, `v0_mix_logit`, & ablations."""
    gated_skips = getattr(model, "gated_unet_skips", None)
    if gated_skips is not None:
        skip_raw = [float(sk.skip_bias.detach().float().mean().item()) for sk in gated_skips]
        skip_sig = [float(torch.sigmoid(sk.skip_bias.detach().float()).mean().item()) for sk in gated_skips]
    else:
        skip_raw = model.skip_weights.detach().float().cpu().tolist()
        skip_sig = torch.sigmoid(model.skip_weights.detach().float()).cpu().tolist()
    uni_scale = float(F.softplus(model.uni_prior_logit.detach().float()).item())
    smear_lam = float(model.smear_lambda.detach().float().item())

    layer_gates: list[dict[str, Any]] = []
    n_lay = len(model.blocks)
    n_half = n_lay // 2
    for l_idx, blk in enumerate(model.blocks):
        lam = blk.block_lambdas.detach().float().cpu().tolist()
        v0_gate = (
            float(torch.sigmoid(blk.v0_mix_logit.detach().float()).item())
            if blk.v0_mix_logit is not None
            else 1.0
        )
        xsa_sig = torch.sigmoid(blk.xsa_alpha.detach().float())
        u_skip = (
            round(float(skip_sig[l_idx - n_half]), 5)
            if (n_lay >= 4 and l_idx >= n_half and (l_idx - n_half) < len(skip_sig))
            else None
        )
        ve_scale = (
            round(float(blk.ve_head_scale.detach().float().mean().item()), 5)
            if getattr(blk, "ve_head_scale", None) is not None
            else None
        )
        layer_gates.append(
            {
                "layer": l_idx,
                "lambda_x_stream": round(float(lam[0]), 5),
                "lambda_x0_embed": round(float(lam[1]), 5),
                "v0_value_residual_mix": round(v0_gate, 5),
                "unet_decoder_skip_gate": u_skip,
                "ve_head_scale_mean": ve_scale,
                "xsa_self_echo_alpha_mean": round(float(xsa_sig.mean().item()), 5),
            }
        )

    ablations: dict[str, dict[str, float]] = {}
    if cfg.run_highway_ablations:
        base_ce = evaluate_stratified_token_ce_eager(
            model, x_eval, y_eval, decile_map, micro_batch=cfg.micro_batch
        )

        # 1. Ablate U-Net decoder skip connections
        if gated_skips is not None:
            saved_biases = [sk.skip_bias.detach().clone() for sk in gated_skips]
            saved_projs = [sk.skip_gate_proj.weight.detach().clone() for sk in gated_skips]
            try:
                for sk in gated_skips:
                    sk.skip_bias.fill_(W83_SUPPRESS_GATE_LOGIT)
                    sk.skip_gate_proj.weight.zero_()
                ab_skip = evaluate_stratified_token_ce_eager(
                    model, x_eval, y_eval, decile_map, micro_batch=cfg.micro_batch
                )
                ablations["zero_unet_decoder_skips_delta_ce"] = _delta_strata_dict(ab_skip, base_ce)
            finally:
                for sk, sb, sp in zip(gated_skips, saved_biases, saved_projs):
                    sk.skip_bias.copy_(sb)
                    sk.skip_gate_proj.weight.copy_(sp)
        else:
            saved_skips = model.skip_weights.detach().clone()
            try:
                model.skip_weights.fill_(W83_SUPPRESS_GATE_LOGIT)
                ab_skip = evaluate_stratified_token_ce_eager(
                    model, x_eval, y_eval, decile_map, micro_batch=cfg.micro_batch
                )
                ablations["zero_unet_decoder_skips_delta_ce"] = _delta_strata_dict(ab_skip, base_ce)
            finally:
                model.skip_weights.copy_(saved_skips)

        # 1b. Ablate Wave 83B value_embeds if present
        if any(getattr(b, "ve_head_scale", None) is not None for b in model.blocks):
            saved_ve = [
                b.ve_head_scale.detach().clone() if getattr(b, "ve_head_scale", None) is not None else None
                for b in model.blocks
            ]
            try:
                for b in model.blocks:
                    if getattr(b, "ve_head_scale", None) is not None:
                        b.ve_head_scale.zero_()
                ab_ve = evaluate_stratified_token_ce_eager(
                    model, x_eval, y_eval, decile_map, micro_batch=cfg.micro_batch
                )
                ablations["zero_value_embeds_delta_ce"] = _delta_strata_dict(ab_ve, base_ce)
            finally:
                for b, sv in zip(model.blocks, saved_ve):
                    if getattr(b, "ve_head_scale", None) is not None and sv is not None:
                        b.ve_head_scale.copy_(sv)

        # 2. Ablate x_0 input token highway on interior/deep blocks (L1..L-1 block_lambdas[1] -> 0)
        saved_lams = [blk.block_lambdas.detach().clone() for blk in model.blocks]
        try:
            for l_idx, blk in enumerate(model.blocks):
                if l_idx > 0:
                    blk.block_lambdas.data[1] = 0.0
            ab_x0 = evaluate_stratified_token_ce_eager(
                model, x_eval, y_eval, decile_map, micro_batch=cfg.micro_batch
            )
            ablations["zero_x0_input_highway_l1plus_delta_ce"] = _delta_strata_dict(ab_x0, base_ce)
        finally:
            for blk, s_lam in zip(model.blocks, saved_lams):
                blk.block_lambdas.copy_(s_lam)

        # 3. Ablate Layer-0 v_0 attention value residual across L1..L-1 (v0_mix_logit -> -50)
        saved_v0 = [
            blk.v0_mix_logit.detach().clone() if blk.v0_mix_logit is not None else None
            for blk in model.blocks
        ]
        try:
            for blk in model.blocks:
                if blk.v0_mix_logit is not None:
                    blk.v0_mix_logit.fill_(W83_SUPPRESS_GATE_LOGIT)
            ab_v0 = evaluate_stratified_token_ce_eager(
                model, x_eval, y_eval, decile_map, micro_batch=cfg.micro_batch
            )
            ablations["zero_v0_value_residual_delta_ce"] = _delta_strata_dict(ab_v0, base_ce)
        finally:
            for blk, sv in zip(model.blocks, saved_v0):
                if blk.v0_mix_logit is not None and sv is not None:
                    blk.v0_mix_logit.copy_(sv)

    return {
        "smear_lambda": round(smear_lam, 5),
        "online_uni_prior_scale": round(uni_scale, 5),
        "unet_skip_raw_logits": [round(float(x), 5) for x in skip_raw],
        "unet_skip_sigmoid_gates": [round(float(x), 5) for x in skip_sig],
        "per_layer_highway_gates": layer_gates,
        "highway_ablations": ablations,
    }


# ==============================================================================
# Axis 4: Untied Vocabulary `wte_ket` vs `lm_head` Zipf `D0..D9` Norm Audit
# ==============================================================================
@torch.no_grad()
def audit_vocab_zipf_decile_norm_and_alignment(
    model: Any,
    decile_map: Tensor,
) -> dict[str, Any]:
    """Audit `wte_ket` & `lm_head` L2 norms and cosine alignment across Zipf `D0..D9` (`<= 8` args)."""
    w_ket = model.wte_ket.weight.detach().float().cpu()[:VALID_FINEWEB_VOCAB_SIZE]
    w_head_full = model.lm_head.weight.detach().float().cpu()
    w_head = w_head_full[:VALID_FINEWEB_VOCAB_SIZE]
    d_cpu = decile_map.detach().cpu()[:VALID_FINEWEB_VOCAB_SIZE]

    ket_norms = w_ket.norm(dim=-1)
    head_norms = w_head.norm(dim=-1)
    cos_align = (
        F.normalize(w_ket, dim=-1, eps=W83_SVD_EPS)
        * F.normalize(w_head, dim=-1, eps=W83_SVD_EPS)
    ).sum(dim=-1)

    uni_scale = float(F.softplus(model.uni_prior_logit.detach().float()).item())
    uni_bias = uni_scale * torch.log(
        model.online_uni_token_probs.detach().float().cpu()[:VALID_FINEWEB_VOCAB_SIZE].clamp_min(1.0e-9)
    )

    decile_rows: list[dict[str, Any]] = []
    for dec in range(NUM_ZIPF_DECILES):
        mask = d_cpu == dec
        cnt = int(mask.sum().item())
        if cnt == 0:
            continue
        decile_rows.append(
            {
                "zipf_decile": dec,
                "vocab_token_count": cnt,
                "wte_ket_l2_mean": round(float(ket_norms[mask].mean().item()), 4),
                "wte_ket_l2_std": round(float(ket_norms[mask].std(unbiased=False).item()), 4),
                "lm_head_l2_mean": round(float(head_norms[mask].mean().item()), 4),
                "lm_head_l2_std": round(float(head_norms[mask].std(unbiased=False).item()), 4),
                "ket_to_head_cosine_mean": round(float(cos_align[mask].mean().item()), 5),
                "uni_prior_bias_mean": round(float(uni_bias[mask].mean().item()), 4),
            }
        )

    ghost_rows = int(max(0, w_head_full.size(0) - VALID_FINEWEB_VOCAB_SIZE))
    ghost_norm = (
        float(w_head_full[VALID_FINEWEB_VOCAB_SIZE:].norm(dim=-1).max().item())
        if ghost_rows > 0
        else 0.0
    )
    head_d0 = decile_rows[0]["lm_head_l2_mean"] if decile_rows else 1.0
    tail_d9 = decile_rows[-1]["lm_head_l2_mean"] if decile_rows else 1.0
    return {
        "lm_head_d9_to_d0_norm_ratio": round(tail_d9 / max(W83_SVD_EPS, head_d0), 4),
        "padded_ghost_row_count": ghost_rows,
        "padded_ghost_max_l2_norm": round(ghost_norm, 6),
        "per_decile_vocab_geometry": decile_rows,
    }


# ==============================================================================
# Axis 5: 2-Fold Held-Out Score-Matching Ridge Probe (Value-Embed + Skip Headroom)
# ==============================================================================
@torch.no_grad()
def _extract_ridge_features_and_score_grads(
    model: Any,
    x_eval: Tensor,
    y_eval: Tensor,
    micro_batch: int = 4,
) -> dict[str, Tensor]:
    """Extract `(x_final, copy_lo, z_ve, z_skip, neg_grad_x)` on `(x_eval, y_eval)` (`<= 8` args)."""
    dev = next(model.parameters()).device
    xb_all = x_eval.to(dev)
    yb_all = y_eval.to(dev)
    bsz, seq_len = xb_all.shape
    mb = max(1, min(int(micro_batch), bsz))
    d_real = int(model.real_dim)
    n_lay = len(model.blocks)
    n_half = max(1, n_lay // 2)
    cap = float(model.cfg.logit_softcap)

    uni_scale = F.softplus(model.uni_prior_logit.float())
    uni_bias = (
        uni_scale * torch.log(model.online_uni_token_probs.detach().float().clamp_min(1.0e-9))
    ).view(1, 1, -1).to(dev)
    w_lm = model.lm_head.weight.detach()[:VALID_FINEWEB_VOCAB_SIZE].to(
        device=dev, dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32
    )

    x_fin_list: list[Tensor] = []
    copy_lo_list: list[Tensor] = []
    z_ve_list: list[Tensor] = []
    z_skip_list: list[Tensor] = []
    grad_list: list[Tensor] = []

    for b0 in range(0, bsz, mb):
        b1 = min(bsz, b0 + mb)
        idx = xb_all[b0:b1]
        yb = yb_all[b0:b1]
        raw_e = F.rms_norm(model.wte_ket(idx).float(), (d_real,), eps=1.0e-6)
        same_prev = (idx[:, 1:] != FINEWEB_BOS_TOKEN_ID).unsqueeze(-1).float()
        prev_e = torch.cat([torch.zeros_like(raw_e[:, :1]), same_prev * raw_e[:, :-1]], dim=1)
        z_ve = torch.cat([raw_e, prev_e], dim=-1)  # (b, T, 2D)

        x_0, ket0_re, ket0_im, sp_bool = model._embed_and_smear(idx)
        mask_pack = build_bos_anchor_sink_doc_masks(idx)
        cos_4d, sin_4d = model._get_rope_cos_sin(seq_len, dev)
        t_i = torch.arange(seq_len, device=dev).unsqueeze(1)
        s_i = torch.arange(seq_len, device=dev).unsqueeze(0)
        dense_mask = ((s_i <= t_i).unsqueeze(0) & mask_pack.doc_same).unsqueeze(1)

        x = x_0
        v_0: Tensor | None = None
        enc_states: list[Tensor] = []
        enc_stack: list[Tensor] = []
        ve_list = (
            [ve(idx) for ve in model.value_embeds]
            if getattr(model, "value_embeds", None) is not None
            else []
        )
        ve_map = getattr(model, "layer_to_ve_bank", tuple([None] * n_lay))
        gated_skips = getattr(model, "gated_unet_skips", None)
        for l_idx, blk in enumerate(model.blocks):
            if n_lay >= 4 and l_idx >= n_half and enc_stack:
                x_enc = enc_stack.pop()
                d_slot = l_idx - n_half
                if gated_skips is not None:
                    x = gated_skips[d_slot](x, x_enc)
                else:
                    skip_g = torch.sigmoid(model.skip_weights[d_slot]).to(x.dtype)
                    x = x + skip_g * x_enc
            if hasattr(blk, "forward_with_ve"):
                b_idx = ve_map[l_idx]
                ve_tok = ve_list[b_idx] if b_idx is not None else None
                x, v_0 = blk.forward_with_ve(
                    x, x_0, cos_4d, sin_4d, None, dense_mask, sp_bool, (v_0, ve_tok)
                )
            else:
                x, v_0 = blk(x, x_0, cos_4d, sin_4d, None, dense_mask, sp_bool, v_0)
            if l_idx < n_half:
                enc_states.append(F.rms_norm(x.float(), (d_real,), eps=1.0e-6))
                if n_lay >= 4:
                    enc_stack.append(x)

        s_early = enc_states[0]
        s_mid = enc_states[-1]
        z_skip = torch.cat([s_early, s_mid], dim=-1)  # (b, T, 2D)

        if model.causal_mtp_sweep is not None:
            delta_mtp, _ = model.causal_mtp_sweep(x, None, None)
            x = x + delta_mtp
        x_fin = F.rms_norm(x, (d_real,), eps=1.0e-6)
        copy_lo, _ = model.copy_gate(
            idx, ket0_re, ket0_im, x_fin, mask_pack.doc_same, model.online_uni_token_probs
        )

        raw_lg = F.linear(x_fin.to(w_lm.dtype), w_lm).float() + uni_bias
        c_idx = idx.unsqueeze(1).expand(b1 - b0, seq_len, seq_len)
        comb = raw_lg.scatter_add(dim=-1, index=c_idx, src=copy_lo.float())
        u_tanh = torch.tanh(comb * (1.0 / cap))
        capped = cap * u_tanh
        probs = F.softmax(capped, dim=-1)

        # Exact negative gradient -dL/dx_final = ((one_hot(y) - p) * (1 - tanh^2(z/C))) @ W_lm
        resid_p = -probs
        resid_p.scatter_add_(-1, yb.unsqueeze(-1), torch.ones_like(yb, dtype=torch.float32).unsqueeze(-1))
        score_v = (resid_p * (1.0 - u_tanh.square())).to(w_lm.dtype)
        neg_grad_x = torch.matmul(score_v, w_lm).float()

        x_fin_list.append(x_fin.float().cpu())
        copy_lo_list.append(copy_lo.float().cpu())
        z_ve_list.append(z_ve.cpu())
        z_skip_list.append(z_skip.cpu())
        grad_list.append(neg_grad_x.cpu())

    return {
        "x_final": torch.cat(x_fin_list, dim=0),
        "copy_lo": torch.cat(copy_lo_list, dim=0),
        "z_ve": torch.cat(z_ve_list, dim=0),
        "z_skip": torch.cat(z_skip_list, dim=0),
        "neg_grad_x": torch.cat(grad_list, dim=0),
    }


@torch.no_grad()
def _eval_perturbed_x_final_token_nll(
    model: Any,
    x_eval: Tensor,
    y_eval: Tensor,
    x_final_pert: Tensor,
    copy_lo_cpu: Tensor,
    micro_batch: int = 4,
) -> Tensor:
    """Compute `(B, T)` exact `50,257`-vocab softcapped token NLL for `x_final_pert` (`<= 8` args)."""
    dev = next(model.parameters()).device
    bsz, seq_len = x_eval.shape
    mb = max(1, min(int(micro_batch), bsz))
    cap = float(model.cfg.logit_softcap)
    uni_scale = F.softplus(model.uni_prior_logit.float())
    uni_bias = (
        uni_scale * torch.log(model.online_uni_token_probs.detach().float().clamp_min(1.0e-9))
    ).view(1, 1, -1).to(dev)
    w_lm = model.lm_head.weight.detach()[:VALID_FINEWEB_VOCAB_SIZE].to(
        device=dev, dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32
    )

    out_nll = torch.empty((bsz, seq_len), dtype=torch.float32)
    for b0 in range(0, bsz, mb):
        b1 = min(bsz, b0 + mb)
        idx = x_eval[b0:b1].to(dev)
        yb = y_eval[b0:b1].to(dev)
        xf = x_final_pert[b0:b1].to(device=dev, dtype=w_lm.dtype)
        clo = copy_lo_cpu[b0:b1].to(dev)

        raw_lg = F.linear(xf, w_lm).float() + uni_bias
        c_idx = idx.unsqueeze(1).expand(b1 - b0, seq_len, seq_len)
        comb = raw_lg.scatter_add(dim=-1, index=c_idx, src=clo)
        capped = cap * torch.tanh(comb * (1.0 / cap))
        nll = F.cross_entropy(
            capped.reshape(-1, VALID_FINEWEB_VOCAB_SIZE), yb.reshape(-1), reduction="none"
        )
        out_nll[b0:b1] = nll.view(b1 - b0, seq_len).cpu()
    return out_nll


@torch.no_grad()
def probe_value_embedding_and_skip_headroom(
    model: Any,
    x_eval: Tensor,
    y_eval: Tensor,
    decile_map: Tensor,
    cfg: FactRecallProbeConfig,
) -> dict[str, Any]:
    """Run 2-fold held-out Ridge probes quantifying `token_ve`, `encoder_skip`, & `joint` nat headroom."""
    bsz = int(x_eval.size(0))
    if bsz < 2:
        return {"status": "skipped_need_at_least_2_sequences"}

    dev = next(model.parameters()).device
    pack = _extract_ridge_features_and_score_grads(model, x_eval, y_eval, micro_batch=cfg.micro_batch)
    strata = _build_token_strata_masks(x_eval.cpu(), y_eval.cpu(), decile_map.cpu())

    base_nll = _eval_perturbed_x_final_token_nll(
        model, x_eval, y_eval, pack["x_final"], pack["copy_lo"], micro_batch=cfg.micro_batch
    )
    base_summary = {
        f"{k}_ce": round(float(base_nll[m].mean().item()), 5)
        for k, m in strata.items()
        if int(m.sum().item()) > 0
    }

    half = bsz // 2
    folds = [(slice(0, half), slice(half, bsz)), (slice(half, bsz), slice(0, half))]
    feature_families = {
        "token_ve_identity_only": pack["z_ve"],
        "encoder_unet_skip_only": pack["z_skip"],
        "joint_ve_plus_unet_skip": torch.cat([pack["z_ve"], pack["z_skip"]], dim=-1),
    }

    results: dict[str, Any] = {"baseline_cv_ce": base_summary, "families": {}}
    for fam_name, z_all in feature_families.items():
        cv_pert_x = pack["x_final"].clone()
        chosen_etas: list[float] = []
        p_dim = int(z_all.size(-1))
        reg_eye = float(cfg.ridge_lambda) * torch.eye(p_dim, device=dev, dtype=torch.float32)

        for tr_sl, te_sl in folds:
            z_tr = z_all[tr_sl].reshape(-1, p_dim).to(dev)
            g_tr = pack["neg_grad_x"][tr_sl].reshape(-1, pack["x_final"].size(-1)).to(dev)
            gram = (z_tr.t() @ z_tr) / float(max(1, z_tr.size(0))) + reg_eye
            rhs = (z_tr.t() @ g_tr) / float(max(1, z_tr.size(0)))
            w_probe = torch.linalg.solve(gram, rhs)

            delta_tr = (z_all[tr_sl].to(dev) @ w_probe).cpu()
            best_eta = 0.0
            best_tr_ce = float(base_nll[tr_sl].mean().item())
            for eta in W83_RIDGE_STEP_GRID:
                if eta == 0.0:
                    continue
                cand_nll = _eval_perturbed_x_final_token_nll(
                    model,
                    x_eval[tr_sl],
                    y_eval[tr_sl],
                    pack["x_final"][tr_sl] + float(eta) * delta_tr,
                    pack["copy_lo"][tr_sl],
                    micro_batch=cfg.micro_batch,
                )
                c_ce = float(cand_nll.mean().item())
                if c_ce < best_tr_ce:
                    best_tr_ce = c_ce
                    best_eta = float(eta)

            chosen_etas.append(best_eta)
            delta_te = (z_all[te_sl].to(dev) @ w_probe).cpu()
            cv_pert_x[te_sl] = pack["x_final"][te_sl] + best_eta * delta_te

        cv_nll = _eval_perturbed_x_final_token_nll(
            model, x_eval, y_eval, cv_pert_x, pack["copy_lo"], micro_batch=cfg.micro_batch
        )
        fam_ce = {
            f"{k}_ce": round(float(cv_nll[m].mean().item()), 5)
            for k, m in strata.items()
            if int(m.sum().item()) > 0
        }
        results["families"][fam_name] = {
            "feature_dim": p_dim,
            "selected_fold_etas": chosen_etas,
            "heldout_cv_ce": fam_ce,
            "heldout_delta_ce_vs_baseline": _delta_strata_dict(fam_ce, base_summary),
        }
    return results


__all__ = [
    "FactRecallProbeConfig",
    "W83_FACT_RIDGE_LAMBDA",
    "W83_RIDGE_STEP_GRID",
    "W83_SUPPRESS_GATE_LOGIT",
    "audit_boson_mlp_svd_spectrum",
    "audit_mlp_activation_sparsity_and_layer_ablation",
    "audit_unet_skip_and_v0_highway_gates",
    "audit_vocab_zipf_decile_norm_and_alignment",
    "evaluate_stratified_token_ce_eager",
    "probe_value_embedding_and_skip_headroom",
]
