"""Wave 80 In-Attention Even/Odd Head-Pair Visualizer & `900M` Pareto Projector (`EXPERIMENT_PLAN_100.md`).

Provenance & Mathematical Rationale
-----------------------------------
Promotes both `Wave 79` (`EXPERIMENT_PLAN_099.md`) `Nice-to-Have` operational candidates from
`scripts/TOOLING_BACKLOG.md` into reusable library building blocks obeying Rules 1–9 of
`docs/SCRIPT_BEST_PRACTICES.md`:

1. **`analyze_in_attention_even_odd_head_specialization`**:
   - Polymorphic across both frozen `Wave 79` (`FusedUnifiedSchurBatonLM`) and `Wave 80`
     (`WideLongCtxSchurBatonLM`) checkpoints without modifying `Wave 79` (Rule 6).
   - Measures per-layer (`L0..L-1`) and per-head-pair (`g = 0..G_pair-1`) `(even_consensus,
     odd_disagreement)` packet RMS norms, `p_and` quantiles, `16x16` density-matrix purities,
     `out_proj` Frobenius & top-8 SVD right-singular-vector column leverage (`||W_out[:, even]||_F`
     vs `||W_out[:, odd]||_F`), Zipf-stratified (`Overall`, `Head D0-D1`, `Body D2-D5`, `Tail D6-D9`)
     channel-drop $\\Delta\\text{CE}$ (both additive Schur-packet masking and total `out_proj` even/odd
     head-slot column zeroing), and GPT-2 decoded FineWeb top consensus vs disagreement contexts.
2. **`project_width_context_900m_pareto_horizons`**:
   - Benchmarks live CUDA `tok/s`, TFLOP/s, and peak VRAM across $(d \\in \\{256, 384, 512\\}) \\times
     (T \\in \\{512, 1024\\})$ with `<BOS>` `FlexAttention` `BlockMask`, fits a multi-anchor
     capacity-horizon-context scaling law $L(N_{\\text{trunk}}, D_{\\text{tok}}, T_{\\text{ctx}})$
     grounded on verified Official `10,485,760`-token `FineWeb` Shard-0 evaluations, and projects
     `100M / 300M / 600M / 900M` Official Shard-0 Val CE and RTX 5060 Ti wall-clock hours toward `< 3.28`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from .architecture_xray_diagnostics import (
    FINEWEB_BOS_TOKEN_ID,
    VALID_FINEWEB_VOCAB_SIZE,
)
from .wave77_quantum_routing_primitives import explicit_complementary_schur_matrix_pair
from .wave79_fused_schur_and_induction_baton import (
    COMPLEX_HEAD_DIM,
    FusedUnifiedBatonConfig,
    FusedUnifiedSchurBatonLM,
    InAttentionComplementarySchurRouter,
)
from .wave80_wide_longctx_schur_baton import (
    W80_EVAL_VOCAB_CHUNK_TOKENS,
    Wave80ScaleVariantKind,
    WideLongCtxSchurBatonLM,
    build_wave80_variant_adapter,
    get_wave80_scale_spec,
)

# ==============================================================================
# Top-of-File Named Constants (Synchronized with EXPERIMENT_PLAN_100.md Section 3)
# ==============================================================================
W80_TOP_CONTEXT_WINDOW_RADIUS: int = 10
PARETO_IRREDUCIBLE_FLOOR_CE: float = 2.05


@dataclass(frozen=True)
class OfficialShard0AnchorPoint:
    """Verified Official `10,485,760`-token `FineWeb` Shard-0 anchor (`<= 8` fields, Rule 2)."""

    label: str
    trunk_params_m: float
    tokens_m: float
    seq_len: int
    official_shard0_ce: float


def default_official_shard0_anchors() -> list[OfficialShard0AnchorPoint]:
    """Return canonical verified Official `10.49M`-token Shard-0 Quantum Baton anchor points."""
    return [
        OfficialShard0AnchorPoint(
            label="Wave 77 R4c (4L, d=256, T=512, 100M WSD)",
            trunk_params_m=15.925,
            tokens_m=100.0,
            seq_len=512,
            official_shard0_ce=4.30870,
        ),
        OfficialShard0AnchorPoint(
            label="Wave 79 V3 (6L, d=256, T=512, 100M Iso-Quench)",
            trunk_params_m=23.863,
            tokens_m=100.0,
            seq_len=512,
            official_shard0_ce=4.31827,
        ),
        OfficialShard0AnchorPoint(
            label="Wave 79 V3 (6L, d=256, T=512, 300M WSD)",
            trunk_params_m=23.863,
            tokens_m=300.0,
            seq_len=512,
            official_shard0_ce=4.07926,
        ),
    ]


def load_wave79_or_wave80_checkpoint_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[FusedUnifiedSchurBatonLM, dict[str, Any]]:
    """Load a saved `Wave 79` or `Wave 80` `.pt` checkpoint into an eager eval model (`<= 8` args)."""
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict: dict[str, Tensor] = raw["model_state_dict"] if "model_state_dict" in raw else raw

    wte_shape = state_dict["wte_ket.weight"].shape
    vocab_size = int(wte_shape[0])
    complex_dim = int(wte_shape[1]) // 2
    layer_indices = {
        int(k.split(".")[1])
        for k in state_dict
        if k.startswith("blocks.") and k.endswith(".qkv_proj.weight")
    }
    num_layers = max(layer_indices) + 1 if layer_indices else 4
    has_schur = any(".in_attn_schur." in k for k in state_dict)
    has_mtp = any(
        k.startswith("causal_mtp_sweep.") or k.startswith("mtp_sweep.") for k in state_dict
    )

    cfg = FusedUnifiedBatonConfig(
        vocab_size=vocab_size,
        complex_dim=complex_dim,
        num_layers=num_layers,
        schur_mode="in_attn_head_pair" if has_schur else "none",
        use_horizon_mtp_mps=has_mtp,
        attn_backend="auto_flex",
        compile_backbone=False,
    )
    variant_tag = str(raw.get("variant", ""))
    model_cls = (
        WideLongCtxSchurBatonLM if variant_tag.startswith("w80_") else FusedUnifiedSchurBatonLM
    )
    model = model_cls(cfg)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    meta = {
        "checkpoint_path": str(checkpoint_path),
        "variant": variant_tag or model_cls.__name__,
        "model_class": model_cls.__name__,
        "complex_dim": complex_dim,
        "real_dim": 2 * complex_dim,
        "num_layers": num_layers,
        "saved_official_shard0_eval": raw.get("official_shard0_eval"),
    }
    return model, meta


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    """Return OpenAI GPT-2 reversible byte-to-unicode lookup table (`256` entries)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class _HFVocabJsonGPT2Decoder:
    """Zero-dependency GPT-2 BPE token ID decoder backed by `gpt2/vocab.json` via `huggingface_hub`."""

    def __init__(self, vocab_json_path: Path) -> None:
        import json

        vocab_map: dict[str, int] = json.loads(vocab_json_path.read_text(encoding="utf-8"))
        self.id_to_token: dict[int, str] = {int(idx): tok for tok, idx in vocab_map.items()}
        self.byte_decoder: dict[str, int] = {v: k for k, v in _gpt2_bytes_to_unicode().items()}

    def decode(self, tok_ids: list[int]) -> str:
        """Decode `tok_ids` into UTF-8 text matching `tiktoken.get_encoding('gpt2')`."""
        pieces: list[str] = []
        buf: bytearray = bytearray()
        for tid in tok_ids:
            if int(tid) == FINEWEB_BOS_TOKEN_ID:
                if buf:
                    pieces.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                pieces.append("<|endoftext|>")
                continue
            tok_s = self.id_to_token.get(int(tid), "")
            for ch in tok_s:
                b_val = self.byte_decoder.get(ch)
                if b_val is not None:
                    buf.append(b_val)
        if buf:
            pieces.append(buf.decode("utf-8", errors="replace"))
        return "".join(pieces)


def _get_gpt2_decoder() -> Any:
    """Return `tiktoken`, `tokenizers`, `transformers`, or `huggingface_hub` GPT-2 `vocab.json` decoder."""
    try:
        import tiktoken

        return tiktoken.get_encoding("gpt2")
    except Exception:
        pass
    try:
        from tokenizers import Tokenizer

        return Tokenizer.from_pretrained("gpt2")
    except Exception:
        pass
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained("gpt2")
    except Exception:
        pass
    try:
        from huggingface_hub import hf_hub_download

        v_path = Path(hf_hub_download(repo_id="gpt2", filename="vocab.json"))
        return _HFVocabJsonGPT2Decoder(v_path)
    except Exception:
        return None


def _decode_token_span(enc: Any, tok_ids: list[int]) -> str:
    """Decode `tok_ids` into single-line readable text (`<= 8` args)."""
    clean_ids = [max(0, min(VALID_FINEWEB_VOCAB_SIZE - 1, int(t))) for t in tok_ids]
    if enc is None:
        return " ".join(f"#{t}" for t in clean_ids)
    text = enc.decode(clean_ids)
    return text.replace("\n", "\\n").replace("\r", "")


def _compute_out_proj_column_leverage(
    weight: Tensor,
    num_pairs: int,
) -> dict[str, Any]:
    """Compute Frobenius & top-8 SVD right-singular-vector leverage on `(even, odd)` columns."""
    d_out = weight.size(0)
    head_dim = 2 * COMPLEX_HEAD_DIM
    w_f = weight.detach().float()
    shaped = w_f.view(d_out, num_pairs, 2, head_dim)
    even_frob = float(shaped[:, :, 0, :].norm().item())
    odd_frob = float(shaped[:, :, 1, :].norm().item())

    pair_even = shaped[:, :, 0, :].norm(dim=(0, 2)).cpu().tolist()
    pair_odd = shaped[:, :, 1, :].norm(dim=(0, 2)).cpu().tolist()

    _, s_vals, vh = torch.linalg.svd(w_f, full_matrices=False)
    top_k = min(8, vh.size(0))
    energy_weights = s_vals[:top_k].square().view(top_k, 1, 1, 1)
    vh_shaped = vh[:top_k].view(top_k, num_pairs, 2, head_dim).square() * energy_weights
    even_e = float(vh_shaped[:, :, 0, :].sum().item())
    odd_e = float(vh_shaped[:, :, 1, :].sum().item())
    tot_e = max(1.0e-12, even_e + odd_e)

    return {
        "even_col_frob": round(even_frob, 5),
        "odd_col_frob": round(odd_frob, 5),
        "odd_to_even_frob_ratio": round(odd_frob / max(1.0e-8, even_frob), 5),
        "top8_svd_even_energy_share": round(even_e / tot_e, 5),
        "top8_svd_odd_energy_share": round(odd_e / tot_e, 5),
        "per_pair_even_frob": [round(float(v), 5) for v in pair_even],
        "per_pair_odd_frob": [round(float(v), 5) for v in pair_odd],
    }


@torch.no_grad()
def _evaluate_stratified_token_nll(
    model: FusedUnifiedSchurBatonLM,
    x_val: Tensor,
    y_val: Tensor,
    decile_map: Tensor,
    out_proj_zero_slot: int | None = None,
) -> tuple[dict[str, float], Tensor]:
    """Compute Zipf-stratified validation CE & per-token NLL `(B, T)` in `<= 4,096`-tok chunks."""
    saved_compiled = model._compiled_trunk_fn
    model._compiled_trunk_fn = None
    hooks: list[Any] = []

    if out_proj_zero_slot in (0, 1):
        slot_idx = int(out_proj_zero_slot)

        def _mask_slot_pre_hook(module: torch.nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            inp = args[0]
            bsz_i, seq_i, d_i = inp.shape
            head_d = 2 * COMPLEX_HEAD_DIM
            n_pairs = d_i // (2 * head_d)
            cloned = inp.clone().view(bsz_i, seq_i, n_pairs, 2, head_d)
            cloned[:, :, :, slot_idx, :] = 0.0
            return (cloned.reshape(bsz_i, seq_i, d_i),)

        for blk in model.blocks:
            hooks.append(blk.out_proj.register_forward_pre_hook(_mask_slot_pre_hook))

    try:
        dev = next(model.parameters()).device
        xb_all = x_val.to(dev)
        yb_all = y_val.to(dev)
        bsz, seq_len = xb_all.shape
        amp_on = dev.type == "cuda"
        sub_b = max(1, W80_EVAL_VOCAB_CHUNK_TOKENS // max(1, seq_len))
        cap = float(model.cfg.logit_softcap)
        uni_s = F.softplus(model.uni_prior_logit.float())
        uni_lp = torch.log(model.online_uni_token_probs.detach().clamp_min(1.0e-9)).view(1, 1, -1)

        token_nll = torch.zeros((bsz, seq_len), dtype=torch.float32, device="cpu")
        for b0 in range(0, bsz, sub_b):
            b1 = min(bsz, b0 + sub_b)
            xb = xb_all[b0:b1]
            yb = yb_all[b0:b1]
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
                x_fin, copy_lo, _, _ = model.encode_trunk_features(xb, targets_for_mtp=None)
                u_bias = (uni_s * uni_lp).to(x_fin.dtype)
                c_idx = xb.unsqueeze(1).expand(xb.size(0), seq_len, seq_len)
                raw_lg = F.linear(x_fin, model.lm_head.weight)
                eff_v = min(VALID_FINEWEB_VOCAB_SIZE, raw_lg.size(-1))
                lg = raw_lg[..., :eff_v] + u_bias[..., :eff_v]
                lg = lg.scatter_add(dim=-1, index=c_idx, src=copy_lo.to(lg.dtype))
            capped = cap * torch.tanh(lg.float() * (1.0 / cap))
            nll_chunk = F.cross_entropy(
                capped.reshape(-1, eff_v),
                yb.reshape(-1),
                reduction="none",
            ).view(b1 - b0, seq_len)
            token_nll[b0:b1] = nll_chunk.cpu()
    finally:
        for h in hooks:
            h.remove()
        model._compiled_trunk_fn = saved_compiled

    dec_cpu = decile_map.cpu()[y_val.cpu().clamp(0, decile_map.numel() - 1)]
    head_m = dec_cpu <= 1
    body_m = (dec_cpu >= 2) & (dec_cpu <= 5)
    tail_m = dec_cpu >= 6
    stats = {
        "overall_ce": round(float(token_nll.mean().item()), 5),
        "head_d0_d1_ce": round(float(token_nll[head_m].mean().item()), 5)
        if bool(head_m.any())
        else 0.0,
        "body_d2_d5_ce": round(float(token_nll[body_m].mean().item()), 5)
        if bool(body_m.any())
        else 0.0,
        "tail_d6_d9_ce": round(float(token_nll[tail_m].mean().item()), 5)
        if bool(tail_m.any())
        else 0.0,
    }
    return stats, token_nll


def _extract_top_consensus_and_disagreement_contexts(
    x_cpu: Tensor,
    y_cpu: Tensor,
    decile_map_cpu: Tensor,
    token_nll_cpu: Tensor,
    site_p_and: Tensor,
    site_disagree: Tensor,
    window_radius: int = W80_TOP_CONTEXT_WINDOW_RADIUS,
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Decode top-`k` FineWeb consensus & disagreement sites (`<= 8` args)."""
    enc = _get_gpt2_decoder()
    bsz, seq_len = x_cpu.shape
    valid_mask = (x_cpu != FINEWEB_BOS_TOKEN_ID) & (y_cpu != FINEWEB_BOS_TOKEN_ID)
    if seq_len > 4:
        valid_mask[:, :4] = False

    def _collect_extremes(score_grid: Tensor, largest: bool) -> list[dict[str, Any]]:
        masked = score_grid.clone()
        masked[~valid_mask] = -1.0e9 if largest else 1.0e9
        flat_idx = torch.argsort(masked.reshape(-1), descending=largest)
        chosen: list[dict[str, Any]] = []
        used_rows_pos: list[tuple[int, int]] = []
        for idx_val in flat_idx.tolist():
            b_i = int(idx_val) // seq_len
            t_i = int(idx_val) % seq_len
            if not bool(valid_mask[b_i, t_i]):
                break
            if any(b_i == ub and abs(t_i - ut) <= window_radius for ub, ut in used_rows_pos):
                continue
            used_rows_pos.append((b_i, t_i))
            lo = max(0, t_i - window_radius)
            hi = min(seq_len, t_i + window_radius + 1)
            prefix_str = _decode_token_span(enc, x_cpu[b_i, lo:t_i].tolist())
            cur_str = _decode_token_span(enc, [int(x_cpu[b_i, t_i].item())])
            nxt_str = _decode_token_span(enc, [int(y_cpu[b_i, t_i].item())])
            suffix_str = _decode_token_span(enc, x_cpu[b_i, t_i + 1 : hi].tolist())
            tgt_id = int(y_cpu[b_i, t_i].item())
            chosen.append(
                {
                    "batch_idx": b_i,
                    "pos_idx": t_i,
                    "mean_p_and": round(float(site_p_and[b_i, t_i].item()), 5),
                    "disagreement_energy": round(float(site_disagree[b_i, t_i].item()), 5),
                    "token_nll_nats": round(float(token_nll_cpu[b_i, t_i].item()), 4),
                    "target_zipf_decile": int(
                        decile_map_cpu[min(tgt_id, decile_map_cpu.numel() - 1)].item()
                    ),
                    "annotated_context": f"{prefix_str}[>>{cur_str} -> {nxt_str}<<]{suffix_str}",
                }
            )
            if len(chosen) >= top_k:
                break
        return chosen

    return _collect_extremes(site_p_and, True), _collect_extremes(site_disagree, True)


@torch.no_grad()
def analyze_in_attention_even_odd_head_specialization(
    model: FusedUnifiedSchurBatonLM,
    x_val: Tensor,
    y_val: Tensor,
    decile_map: Tensor,
    sample_batches: int = 8,
) -> dict[str, Any]:
    """Run full layer/pair Schur specialization, `out_proj` SVD leverage, & Zipf $\\Delta\\text{CE}$ audit."""
    model.eval()
    dev = next(model.parameters()).device
    saved_compiled = model._compiled_trunk_fn
    model._compiled_trunk_fn = None

    n_sub = min(int(sample_batches), x_val.size(0))
    xb_sub = x_val[:n_sub].to(dev)
    yb_sub = y_val[:n_sub].to(dev)

    captured_inputs: dict[int, tuple[Tensor, Tensor]] = {}
    hooks: list[Any] = []
    for l_idx, blk in enumerate(model.blocks):
        if blk.in_attn_schur is not None:

            def _make_capture(layer_i: int) -> Any:
                def _hook(_mod: Any, args: tuple[Any, ...], _out: Any) -> None:
                    captured_inputs[layer_i] = (args[0].detach(), args[1].detach())

                return _hook

            hooks.append(blk.in_attn_schur.register_forward_hook(_make_capture(l_idx)))

    try:
        amp_on = dev.type == "cuda"
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
            model.encode_trunk_features(xb_sub, targets_for_mtp=None)
    finally:
        for h in hooks:
            h.remove()
        model._compiled_trunk_fn = saved_compiled

    layer_reports: list[dict[str, Any]] = []
    site_p_accum = torch.zeros((n_sub, xb_sub.size(1)), dtype=torch.float32)
    site_dis_accum = torch.zeros((n_sub, xb_sub.size(1)), dtype=torch.float32)
    active_layers = 0

    for l_idx, blk in enumerate(model.blocks):
        router: InAttentionComplementarySchurRouter | None = blk.in_attn_schur
        if router is None or l_idx not in captured_inputs:
            continue
        active_layers += 1
        attn_flat, h_norm = captured_inputs[l_idx]
        even_pkt, odd_pkt, p_and, ua_re, ua_im, ub_re, ub_im = router.compute_even_odd_packets(
            attn_flat, h_norm
        )
        pur_b = min(2, xb_sub.size(0))
        pur_t = min(32, xb_sub.size(1))
        ua_c = torch.complex(ua_re[:pur_b, :pur_t], ua_im[:pur_b, :pur_t])
        ub_c = torch.complex(ub_re[:pur_b, :pur_t], ub_im[:pur_b, :pur_t])
        rho_and, rho_comp, _ = explicit_complementary_schur_matrix_pair(
            torch.matmul(ua_c.transpose(-2, -1), ua_c.conj()),
            torch.matmul(ub_c.transpose(-2, -1), ub_c.conj()),
        )
        pur_even = float((rho_and.real.square() + rho_and.imag.square()).sum(dim=(-2, -1)).mean().item())
        pur_odd = float((rho_comp.real.square() + rho_comp.imag.square()).sum(dim=(-2, -1)).mean().item())

        even_rms_pair = even_pkt.square().mean(dim=(0, 1, 3)).sqrt().cpu().tolist()
        odd_rms_pair = odd_pkt.square().mean(dim=(0, 1, 3)).sqrt().cpu().tolist()
        p_and_pair = p_and.mean(dim=(0, 1)).cpu().tolist()

        site_p_accum += p_and.mean(dim=-1).cpu()
        odd_norm = odd_pkt.norm(dim=-1)
        site_dis_accum += ((1.0 - p_and) * odd_norm).mean(dim=-1).cpu()

        lev = _compute_out_proj_column_leverage(blk.out_proj.weight, router.num_pairs)
        layer_reports.append(
            {
                "layer": l_idx,
                "num_head_pairs": router.num_pairs,
                "schur_mix_gate": round(float(torch.sigmoid(router.schur_mix_logit).item()), 5),
                "mean_p_and": round(float(p_and.mean().item()), 5),
                "std_p_and": round(float(p_and.std().item()), 5),
                "p10_p_and": round(float(torch.quantile(p_and.reshape(-1), 0.10).item()), 5),
                "p90_p_and": round(float(torch.quantile(p_and.reshape(-1), 0.90).item()), 5),
                "even_pkt_rms": round(float(even_pkt.square().mean().sqrt().item()), 5),
                "odd_pkt_rms": round(float(odd_pkt.square().mean().sqrt().item()), 5),
                "even_density_purity": round(pur_even, 5),
                "odd_density_purity": round(pur_odd, 5),
                "per_pair_mean_p_and": [round(float(v), 5) for v in p_and_pair],
                "per_pair_even_rms": [round(float(v), 5) for v in even_rms_pair],
                "per_pair_odd_rms": [round(float(v), 5) for v in odd_rms_pair],
                "out_proj_leverage": lev,
            }
        )

    denom_l = float(max(1, active_layers))
    site_p_mean = site_p_accum / denom_l
    site_dis_mean = site_dis_accum / denom_l

    base_ce, full_tok_nll = _evaluate_stratified_token_nll(model, x_val, y_val, decile_map, None)

    for blk in model.blocks:
        if blk.in_attn_schur is not None:
            blk.in_attn_schur.eval_channel_mode = "drop_even"
    pkt_drop_even_ce, _ = _evaluate_stratified_token_nll(model, x_val, y_val, decile_map, None)
    for blk in model.blocks:
        if blk.in_attn_schur is not None:
            blk.in_attn_schur.eval_channel_mode = "drop_odd"
    pkt_drop_odd_ce, _ = _evaluate_stratified_token_nll(model, x_val, y_val, decile_map, None)
    for blk in model.blocks:
        if blk.in_attn_schur is not None:
            blk.in_attn_schur.eval_channel_mode = "normal"

    slot_drop_even_ce, _ = _evaluate_stratified_token_nll(model, x_val, y_val, decile_map, 0)
    slot_drop_odd_ce, _ = _evaluate_stratified_token_nll(model, x_val, y_val, decile_map, 1)

    def _delta_dict(mod_stats: dict[str, float]) -> dict[str, float]:
        return {k: round(mod_stats[k] - base_ce[k], 5) for k in base_ce}

    top_cons, top_dis = _extract_top_consensus_and_disagreement_contexts(
        x_val[:n_sub].cpu(),
        yb_sub.cpu(),
        decile_map.cpu(),
        full_tok_nll[:n_sub],
        site_p_mean,
        site_dis_mean,
    )

    mean_frob_ratio = (
        float(np.mean([lr["out_proj_leverage"]["odd_to_even_frob_ratio"] for lr in layer_reports]))
        if layer_reports
        else 1.0
    )
    return {
        "num_active_schur_layers": active_layers,
        "mean_out_proj_odd_to_even_frob_ratio": round(mean_frob_ratio, 5),
        "baseline_stratified_ce": base_ce,
        "schur_packet_ablation_delta_ce": {
            "drop_even_consensus_pkt": _delta_dict(pkt_drop_even_ce),
            "drop_odd_disagreement_pkt": _delta_dict(pkt_drop_odd_ce),
        },
        "full_head_slot_ablation_delta_ce": {
            "zero_even_2g_head_slots": _delta_dict(slot_drop_even_ce),
            "zero_odd_2g_plus_1_head_slots": _delta_dict(slot_drop_odd_ce),
        },
        "layer_specialization": layer_reports,
        "top_consensus_fineweb_contexts": top_cons,
        "top_disagreement_fineweb_contexts": top_dis,
    }


def _benchmark_single_scale_roofline(
    variant: Wave80ScaleVariantKind,
    device: torch.device,
    benchmark_steps: int,
) -> dict[str, Any]:
    """Measure live steady-state `tok/s`, TFLOP/s, and peak VRAM for `variant` (`<= 8` args)."""
    spec = get_wave80_scale_spec(variant)
    is_cuda = device.type == "cuda"
    bsz = spec.effective_batch_size if is_cuda else 2
    mb = spec.micro_batch_size if is_cuda else 2
    seq_len = spec.seq_len if is_cuda else 64
    warmup = 2 if is_cuda else 1
    steps = max(1, int(benchmark_steps)) if is_cuda else 1

    if is_cuda:
        import gc

        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    adapter = build_wave80_variant_adapter(
        variant,
        device=device,
        enable_compile=is_cuda,
        num_layers_override=spec.num_layers if is_cuda else 1,
        micro_batch_override=mb,
    )
    p_info = adapter.parameter_breakdown()
    trunk_params = (
        int(p_info["trunk_params"])
        if is_cuda
        else int(p_info["trunk_params"]) * spec.num_layers
    )
    total_params = int(p_info["vocab_params"]) + trunk_params
    tok_per_step = bsz * seq_len

    gen = torch.Generator().manual_seed(2026)
    xb = torch.randint(0, VALID_FINEWEB_VOCAB_SIZE - 1, (bsz, seq_len), generator=gen).to(device)
    yb = torch.randint(0, VALID_FINEWEB_VOCAB_SIZE - 1, (bsz, seq_len), generator=gen).to(device)
    if seq_len >= 256:
        xb[:, seq_len // 2] = FINEWEB_BOS_TOKEN_ID

    total_s = warmup + steps
    for w_i in range(1, warmup + 1):
        adapter.train_step(xb, yb, step=w_i, total_steps=total_s)

    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for s_i in range(warmup + 1, total_s + 1):
        adapter.train_step(xb, yb, step=s_i, total_steps=total_s)
    if is_cuda:
        torch.cuda.synchronize()
    elapsed = max(1.0e-6, time.perf_counter() - t0)

    tok_s = float(steps * tok_per_step) / elapsed
    tflops_s = (6.0 * float(total_params) * tok_s) / 1.0e12
    peak_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if is_cuda else 0.0
    )

    del adapter, xb, yb
    if is_cuda:
        torch.cuda.empty_cache()

    return {
        "variant": variant.value,
        "label": spec.label,
        "complex_dim": spec.complex_dim,
        "real_dim": 2 * spec.complex_dim,
        "num_layers": spec.num_layers,
        "seq_len": spec.seq_len,
        "effective_batch_size": spec.effective_batch_size,
        "micro_batch_size": spec.micro_batch_size,
        "total_params": total_params,
        "trunk_params": trunk_params,
        "steady_tok_per_s": round(tok_s, 1),
        "achieved_tflops_per_s": round(tflops_s, 2),
        "peak_vram_mb": round(peak_mb, 1),
    }


def fit_capacity_horizon_context_scaling_law(
    anchors: list[OfficialShard0AnchorPoint],
    empirical_t1024_gain_nats: float = 0.065,
) -> dict[str, float]:
    """Fit $L(N, D, T) = E_\\infty + A N^{-\\alpha_N} + B D^{-\\beta_D} - \\gamma \\ln(T/512)$ (`<= 8` args)."""
    e_inf = PARETO_IRREDUCIBLE_FLOOR_CE
    gamma_ctx = max(0.01, float(empirical_t1024_gain_nats) / math.log(2.0))

    n_arr = np.array([a.trunk_params_m for a in anchors], dtype=np.float64)
    d_arr = np.array([a.tokens_m for a in anchors], dtype=np.float64)
    t_arr = np.array([float(a.seq_len) for a in anchors], dtype=np.float64)
    y_adj = np.array(
        [
            a.official_shard0_ce - e_inf + gamma_ctx * math.log(float(a.seq_len) / 512.0)
            for a in anchors
        ],
        dtype=np.float64,
    )

    best_err = float("inf")
    best_fit = (0.28, 0.28, 2.20, 4.10)
    for alpha_n in np.linspace(0.22, 0.36, 15):
        for beta_d in np.linspace(0.22, 0.36, 15):
            x_n = n_arr ** (-float(alpha_n))
            x_d = d_arr ** (-float(beta_d))
            design = np.stack([x_n, x_d], axis=1)
            coeffs, _, _, _ = np.linalg.lstsq(design, y_adj, rcond=None)
            a_val = float(coeffs[0])
            b_val = float(coeffs[1])
            if a_val < 0.35 or b_val < 0.80:
                continue
            pred = a_val * x_n + b_val * x_d
            # Prior regularizer toward Chinchilla/MuP symmetry when anchor diversity in N is small
            reg = 0.002 * ((alpha_n - 0.30) ** 2 + (beta_d - 0.29) ** 2)
            mse = float(np.mean((y_adj - pred) ** 2)) + reg
            if mse < best_err:
                best_err = mse
                best_fit = (float(alpha_n), float(beta_d), a_val, b_val)

    alpha_n, beta_d, a_val, b_val = best_fit
    preds_full = [
        e_inf
        + a_val * (n_m ** (-alpha_n))
        + b_val * (d_m ** (-beta_d))
        - gamma_ctx * math.log(t_c / 512.0)
        for n_m, d_m, t_c in zip(n_arr, d_arr, t_arr)
    ]
    rmse = float(
        np.sqrt(
            np.mean(
                [(p - a.official_shard0_ce) ** 2 for p, a in zip(preds_full, anchors)]
            )
        )
    )
    return {
        "e_inf_floor": e_inf,
        "a_capacity_coeff": round(a_val, 5),
        "alpha_n_exp": round(alpha_n, 4),
        "b_horizon_coeff": round(b_val, 5),
        "beta_d_exp": round(beta_d, 4),
        "gamma_ctx_ln_coeff": round(gamma_ctx, 5),
        "anchor_rmse_nats": round(rmse, 5),
    }


def project_width_context_900m_pareto_horizons(
    device: torch.device,
    benchmark_steps: int = 8,
    extra_anchors: list[OfficialShard0AnchorPoint] | None = None,
    empirical_t1024_gain_nats: float = 0.065,
) -> dict[str, Any]:
    """Benchmark live `(d, T)` CUDA roofline & project `100M..900M` Shard-0 Val CE trajectories."""
    roofline = [
        _benchmark_single_scale_roofline(v, device=device, benchmark_steps=benchmark_steps)
        for v in (
            Wave80ScaleVariantKind.S0_D256_6L_T512,
            Wave80ScaleVariantKind.S1_D256_6L_T1024,
            Wave80ScaleVariantKind.S2_D384_6L_T1024,
            Wave80ScaleVariantKind.S3_D512_6L_T1024,
        )
    ]
    tok_s_by_key = {(r["complex_dim"], r["seq_len"]): float(r["steady_tok_per_s"]) for r in roofline}
    trunk_6l_by_d = {r["complex_dim"]: float(r["trunk_params"]) / 1.0e6 for r in roofline}

    anchors = default_official_shard0_anchors()
    if extra_anchors:
        anchors.extend(extra_anchors)
    law = fit_capacity_horizon_context_scaling_law(
        anchors, empirical_t1024_gain_nats=empirical_t1024_gain_nats
    )

    candidate_configs = [
        ("6L_d256_T512", 256, 6, 512),
        ("6L_d256_T1024", 256, 6, 1024),
        ("6L_d384_T1024", 384, 6, 1024),
        ("8L_d384_T1024", 384, 8, 1024),
        ("6L_d512_T1024", 512, 6, 1024),
        ("8L_d512_T1024", 512, 8, 1024),
        ("12L_d512_T1024", 512, 12, 1024),
    ]
    horizons_m = (100.0, 300.0, 600.0, 900.0)
    trajectories: list[dict[str, Any]] = []

    for tag, d_c, n_l, seq_t in candidate_configs:
        base_trunk_m = trunk_6l_by_d.get(d_c, 23.863 * ((d_c / 256.0) ** 2))
        trunk_m = base_trunk_m * (float(n_l) / 6.0)
        base_tok_s = tok_s_by_key.get((d_c, seq_t), tok_s_by_key[(d_c, 1024)])
        est_tok_s = base_tok_s * (6.0 / float(n_l)) ** 0.88

        cap_floor = (
            law["e_inf_floor"]
            + law["a_capacity_coeff"] * (trunk_m ** (-law["alpha_n_exp"]))
            - law["gamma_ctx_ln_coeff"] * math.log(float(seq_t) / 512.0)
        )
        horizon_preds: dict[str, dict[str, float]] = {}
        for h_m in horizons_m:
            pred_ce = cap_floor + law["b_horizon_coeff"] * (h_m ** (-law["beta_d_exp"]))
            wall_hr = (h_m * 1.0e6) / max(1.0, est_tok_s) / 3600.0
            horizon_preds[f"{int(h_m)}M"] = {
                "projected_shard0_ce": round(pred_ce, 4),
                "est_rtx5060ti_hours": round(wall_hr, 2),
            }

        rem_to_328 = 3.28 - cap_floor
        tokens_m_for_328: float | None = None
        if rem_to_328 > 0.02:
            req_m = (law["b_horizon_coeff"] / rem_to_328) ** (1.0 / law["beta_d_exp"])
            tokens_m_for_328 = round(float(req_m), 1)

        trajectories.append(
            {
                "config_tag": tag,
                "complex_dim": d_c,
                "num_layers": n_l,
                "seq_len": seq_t,
                "est_trunk_params_M": round(trunk_m, 2),
                "est_tok_per_s": round(est_tok_s, 1),
                "infinite_data_asymptote_ce": round(cap_floor, 4),
                "tokens_M_required_for_3_28": tokens_m_for_328,
                "horizons": horizon_preds,
            }
        )

    return {
        "hardware_device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "roofline_benchmarks": roofline,
        "anchors_used": [a.__dict__ for a in anchors],
        "fitted_scaling_law": law,
        "pareto_trajectories": trajectories,
    }


__all__ = [
    "OfficialShard0AnchorPoint",
    "PARETO_IRREDUCIBLE_FLOOR_CE",
    "W80_TOP_CONTEXT_WINDOW_RADIUS",
    "analyze_in_attention_even_odd_head_specialization",
    "default_official_shard0_anchors",
    "fit_capacity_horizon_context_scaling_law",
    "load_wave79_or_wave80_checkpoint_model",
    "project_width_context_900m_pareto_horizons",
]
