#!/usr/bin/env python3
"""Stage 2 Synthetic `T = 2048` Noisy-MQAR & Kraus-DeltaNet Purity Stability Probe (`EXPERIMENT_PLAN_134.md`).

When to Use This Script:
- Run after Stage 1 unit tests (`tests/test_option2_density_highway_unit.py`) pass on the RTX 5060 Ti
  16 GB GPU and before Stage 3 FineWeb benchmarks (`scripts/run_option2_stage3_fineweb.py`).
- Quantifies two Stage 2 hypotheses (`SPEC.md §4 Stage 2` / `ORIGINAL_REQUEST.md R4`):
  1. Decoupled `d_qk = 64` complex probes suppress `T = 2048` random-distractor Born interference
     `max_{j != j_needle} |<q_t | k_j>|^2` by ~`4x` relative to direct `d_qk = 16` packet scoring,
     yielding superior needle attention weight `w_{t, j_needle}` and signal-to-noise margin both
     at initialization and after brief synthetic Noisy-MQAR adaptation (`hybrid` & `pure_quantum`).
  2. Passing `T = 2048` batches through 3 consecutive `KrausDeltaNetLayer` blocks (`lindblad` &
     `power` channels across `hybrid` & `pure_quantum`) preserves per-layer mean purity `Tr(rho^2)`
     strictly above the `1/16 = 0.0625` maximally mixed floor (target `>= 0.12`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch import Tensor

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.layers.option2_density_highway import (  # noqa: E402
    OPTION2_DEFAULT_DQK,
    OPTION2_IGNORE_INDEX,
    OPTION2_INV_D_PKT,
    OPTION2_NUM_PACKETS,
    OPTION2_PACKET_DIM,
    ChannelOpMode,
    Option2BlockSpec,
    Option2DensityBlock,
    Option2Layer0DensityEmbedding,
    TracelessBornAttentionLayer,
)
from qdlblocks.layers.option2_hybrid_nonlinearities import (  # noqa: E402
    NonlinearityMode,
    resolve_option2_nonlinearity_strategy,
)
from qdlblocks.models.option2_density_highway_gpt import (  # noqa: E402
    Option2DensityHighwayConfig,
    Option2DensityHighwayGPT,
    Option2OptimizerConfig,
    build_option2_optimizers,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_134.md §3 & SPEC.md §4 Stage 2
# ==============================================================================
STAGE2_SEQ_LEN: int = 2048
STAGE2_NUM_NEEDLE_PAIRS: int = 16
STAGE2_NUM_DISTRACTORS: int = 2016
STAGE2_QUERY_LEN: int = STAGE2_NUM_NEEDLE_PAIRS
STAGE2_PROBE_BATCH_SIZE: int = 4
STAGE2_ADAPT_BATCH_SIZE: int = 2
STAGE2_ADAPT_STEPS: int = 40
STAGE2_DQK_DECOUPLED: int = OPTION2_DEFAULT_DQK
STAGE2_DQK_DIRECT: int = OPTION2_PACKET_DIM
STAGE2_VALID_VOCAB_SIZE: int = 50257
STAGE2_VOCAB_SIZE: int = 50304
STAGE2_KEY_VOCAB_LOW: int = 100
STAGE2_KEY_VOCAB_HIGH: int = 4000
STAGE2_VAL_VOCAB_LOW: int = 4000
STAGE2_VAL_VOCAB_HIGH: int = 12000
STAGE2_DIST_VOCAB_LOW: int = 12000
STAGE2_DIST_VOCAB_HIGH: int = 50000
STAGE2_MAX_MIXED_PURITY_FLOOR: float = OPTION2_INV_D_PKT
STAGE2_PURITY_TARGET_FLOOR: float = 0.12
STAGE2_SEED: int = 2026
STAGE2_ADAPT_MUON_LR: float = 0.025
STAGE2_ADAPT_ADAM_BODY_LR: float = 0.010
STAGE2_ADAPT_ADAM_READOUT_LR: float = 0.015
STAGE2_GRAD_CLIP: float = 1.5
STAGE2_DEFAULT_JSON_OUT: Path = REPO_ROOT / ".cache" / "option2_stage2_mqar.json"
STAGE2_DEFAULT_MD_OUT: Path = REPO_ROOT / ".cache" / "option2_stage2_mqar.md"


@dataclass(frozen=True)
class Stage2ProbeConfig:
    """Configuration for Stage 2 `T=2048` Noisy-MQAR & purity stability probe (`<= 8` fields)."""

    seq_len: int = STAGE2_SEQ_LEN
    num_needles: int = STAGE2_NUM_NEEDLE_PAIRS
    probe_batch_size: int = STAGE2_PROBE_BATCH_SIZE
    adapt_batch_size: int = STAGE2_ADAPT_BATCH_SIZE
    adapt_steps: int = STAGE2_ADAPT_STEPS
    seed: int = STAGE2_SEED
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def build_noisy_mqar_batch(
    batch_size: int,
    seq_len: int,
    num_needles: int,
    device: torch.device,
    gen: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Construct `(x_tok, targets, key_pos, query_pos)` for `T=2048` Noisy-MQAR (`16` pairs + distractors).

    Tokens `[0 .. T - num_needles)` hold `num_needles` spaced `(key_i, val_i)` needle pairs embedded
    among random distractors (`2 * num_needles` pair tokens + `T - 2 * num_needles` remaining tokens,
    giving `2,016` non-pair tokens at `T=2048, num_needles=16`), and the trailing `num_needles` query
    positions contain `key_i` with target `val_i` (all other targets masked to `OPTION2_IGNORE_INDEX`).
    """
    n_pairs = int(num_needles)
    seq_t = int(seq_len)
    if seq_t < 4 * n_pairs:
        raise ValueError(f"seq_len={seq_t} too small for num_needles={n_pairs}")

    bsz = int(batch_size)
    x_tok = torch.randint(
        STAGE2_DIST_VOCAB_LOW,
        STAGE2_DIST_VOCAB_HIGH,
        (bsz, seq_t),
        generator=gen,
        dtype=torch.long,
    )
    targets = torch.full((bsz, seq_t), OPTION2_IGNORE_INDEX, dtype=torch.long)

    ctx_limit = seq_t - n_pairs
    stride = max(4, (ctx_limit - 4) // n_pairs)
    base_positions = torch.arange(n_pairs, dtype=torch.long) * stride + 2
    key_pos = base_positions.unsqueeze(0).expand(bsz, n_pairs).clone()
    query_pos = torch.arange(seq_t - n_pairs, seq_t, dtype=torch.long).unsqueeze(0).expand(bsz, n_pairs).clone()

    for b in range(bsz):
        perm_k = torch.randperm(STAGE2_KEY_VOCAB_HIGH - STAGE2_KEY_VOCAB_LOW, generator=gen)[:n_pairs]
        perm_v = torch.randperm(STAGE2_VAL_VOCAB_HIGH - STAGE2_VAL_VOCAB_LOW, generator=gen)[:n_pairs]
        keys_b = perm_k + STAGE2_KEY_VOCAB_LOW
        vals_b = perm_v + STAGE2_VAL_VOCAB_LOW

        perm_q_order = torch.randperm(n_pairs, generator=gen)
        for i in range(n_pairs):
            kp = int(key_pos[b, i].item())
            x_tok[b, kp] = keys_b[i]
            x_tok[b, kp + 1] = vals_b[i]

        for qi in range(n_pairs):
            src_i = int(perm_q_order[qi].item())
            qp = int(query_pos[b, qi].item())
            x_tok[b, qp] = keys_b[src_i]
            targets[b, qp] = vals_b[src_i]
            key_pos[b, qi] = base_positions[src_i]

    return x_tok.to(device), targets.to(device), key_pos.to(device), query_pos.to(device)


@torch.no_grad()
def measure_attention_mqar_metrics(
    attn: TracelessBornAttentionLayer,
    x_packed: Tensor,
    key_pos: Tensor,
    query_pos: Tensor,
) -> dict[str, float]:
    """Measure max distractor `|<q_t|k_j>|^2`, needle score, and needle weight `w_{t, j_needle}`."""
    was_train = bool(attn.training)
    attn.eval()
    try:
        scores_centered, weights = attn.compute_attention_scores_and_weights(x_packed)
        raw_overlaps = scores_centered + (1.0 / float(attn.d_qk))
    finally:
        if was_train:
            attn.train()

    bsz, n_heads, seq_t, _ = raw_overlaps.shape
    n_q = int(query_pos.size(1))
    max_dist_list: list[Tensor] = []
    mean_dist_list: list[Tensor] = []
    needle_key_scores: list[Tensor] = []
    needle_pair_scores: list[Tensor] = []
    needle_key_weights: list[Tensor] = []
    needle_pair_weights: list[Tensor] = []

    for b in range(bsz):
        for qi in range(n_q):
            tq = int(query_pos[b, qi].item())
            jk = int(key_pos[b, qi].item())
            jv = min(seq_t - 1, jk + 1)

            row_s = raw_overlaps[b, :, tq, :tq]
            row_w = weights[b, :, tq, :tq]
            dist_mask = torch.ones(tq, device=row_s.device, dtype=torch.bool)
            if jk < tq:
                dist_mask[jk] = False
            if jv < tq:
                dist_mask[jv] = False

            dist_s = row_s[:, dist_mask]
            max_dist_list.append(dist_s.max(dim=-1).values)
            mean_dist_list.append(dist_s.mean(dim=-1))

            sk = raw_overlaps[b, :, tq, jk]
            sv = raw_overlaps[b, :, tq, jv]
            wk = weights[b, :, tq, jk]
            wv = weights[b, :, tq, jv]
            needle_key_scores.append(sk)
            needle_pair_scores.append(torch.maximum(sk, sv))
            needle_key_weights.append(wk)
            needle_pair_weights.append(wk + wv)

    max_dist = float(torch.stack(max_dist_list).mean().item())
    mean_dist = float(torch.stack(mean_dist_list).mean().item())
    n_key_sc = float(torch.stack(needle_key_scores).mean().item())
    n_pair_sc = float(torch.stack(needle_pair_scores).mean().item())
    n_key_wt = float(torch.stack(needle_key_weights).mean().item())
    n_pair_wt = float(torch.stack(needle_pair_weights).mean().item())
    tau_h = attn.get_tau_h()
    return {
        "d_qk": int(attn.d_qk),
        "max_distractor_score": round(max_dist, 6),
        "mean_distractor_score": round(mean_dist, 6),
        "needle_key_score": round(n_key_sc, 6),
        "needle_pair_max_score": round(n_pair_sc, 6),
        "snr_margin_key": round(n_key_sc - max_dist, 6),
        "snr_margin_pair": round(n_pair_sc - max_dist, 6),
        "needle_key_weight": round(n_key_wt, 6),
        "needle_pair_weight": round(n_pair_wt, 6),
        "mean_tau_h": round(float(tau_h.mean().item()), 6),
    }


def _find_first_attn_layer(model: Option2DensityHighwayGPT) -> TracelessBornAttentionLayer:
    for blk in model.blocks:
        assert isinstance(blk, Option2DensityBlock)
        if isinstance(blk.mixer, TracelessBornAttentionLayer):
            return blk.mixer
    raise RuntimeError("Expected at least one TracelessBornAttentionLayer in Option2DensityHighwayGPT")


@torch.no_grad()
def _eval_mqar_loss_and_top1(
    model: Option2DensityHighwayGPT,
    x_tok: Tensor,
    targets: Tensor,
    query_pos: Tensor,
) -> tuple[float, float]:
    """Evaluate exact MQAR loss and needle Top-1 accuracy on `query_pos`."""
    was_train = bool(model.training)
    model.eval()
    try:
        model.prepare_eval_cache()
        nll_sum, hits, valid_cnt = model.evaluate_chunked_nll_and_top1(x_tok, targets)
        model.invalidate_eval_cache()
    finally:
        if was_train:
            model.train()
    del query_pos
    ce = float(nll_sum) / float(max(1, valid_cnt))
    acc = 100.0 * float(hits) / float(max(1, valid_cnt))
    return ce, acc


def run_mqar_dqk_comparison_arm(
    nonlinearity_mode: NonlinearityMode,
    d_qk: int,
    cfg: Stage2ProbeConfig,
    probe_batch: tuple[Tensor, Tensor, Tensor, Tensor],
) -> dict[str, Any]:
    """Benchmark `d_qk=64` vs `d_qk=16` on `T=2048` Noisy-MQAR at init & after adaptation."""
    dev = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    model_cfg = Option2DensityHighwayConfig(
        vocab_size=STAGE2_VOCAB_SIZE,
        valid_vocab_size=STAGE2_VALID_VOCAB_SIZE,
        num_layers=4,
        d_qk=int(d_qk),
        max_seq_len=cfg.seq_len,
        nonlinearity_mode=nonlinearity_mode,
        channel_op="lindblad",
        readout_mode="chunked_flat_born",
        use_grad_checkpoint=True,
    )
    model = Option2DensityHighwayGPT(model_cfg).to(dev)
    attn_layer = _find_first_attn_layer(model)

    x_probe, y_probe, kp_probe, qp_probe = probe_batch
    with torch.no_grad():
        x_in_init = model.embed(x_probe)
        for blk in model.blocks[:3]:
            x_in_init = blk(x_in_init)
    init_metrics = measure_attention_mqar_metrics(attn_layer, x_in_init, kp_probe, qp_probe)
    init_ce, init_acc = _eval_mqar_loss_and_top1(model, x_probe, y_probe, qp_probe)

    opt_cfg = Option2OptimizerConfig(
        muon_lr=STAGE2_ADAPT_MUON_LR,
        adam_body_lr=STAGE2_ADAPT_ADAM_BODY_LR,
        adam_readout_lr=STAGE2_ADAPT_ADAM_READOUT_LR,
    )
    muon_opt, adam_opt = build_option2_optimizers(model, opt_cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]

    t0 = time.perf_counter()
    adapt_gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 77)
    last_train_ce = init_ce
    model.train()
    for _ in range(max(1, int(cfg.adapt_steps))):
        xb, yb, _, _ = build_noisy_mqar_batch(
            cfg.adapt_batch_size, cfg.seq_len, cfg.num_needles, dev, gen=adapt_gen
        )
        model.zero_grad(set_to_none=True)
        loss, _ = model.forward_loss(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, STAGE2_GRAD_CLIP)
        muon_opt.step()
        adam_opt.step()
        last_train_ce = float(loss.detach().item())

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    adapt_s = max(1.0e-6, time.perf_counter() - t0)

    model.eval()
    with torch.no_grad():
        x_in_post = model.embed(x_probe)
        for blk in model.blocks[:3]:
            x_in_post = blk(x_in_post)
    post_metrics = measure_attention_mqar_metrics(attn_layer, x_in_post, kp_probe, qp_probe)
    post_ce, post_acc = _eval_mqar_loss_and_top1(model, x_probe, y_probe, qp_probe)

    return {
        "nonlinearity_mode": nonlinearity_mode,
        "d_qk": int(d_qk),
        "adapt_steps": int(cfg.adapt_steps),
        "adapt_wall_s": round(adapt_s, 3),
        "init_ce": round(init_ce, 4),
        "init_top1_pct": round(init_acc, 2),
        "post_ce": round(post_ce, 4),
        "post_top1_pct": round(post_acc, 2),
        "last_train_ce": round(last_train_ce, 4),
        "init_attn": init_metrics,
        "post_attn": post_metrics,
    }


@torch.no_grad()
def run_three_kraus_purity_stability_arm(
    nonlinearity_mode: NonlinearityMode,
    channel_op: ChannelOpMode,
    cfg: Stage2ProbeConfig,
    x_probe: Tensor,
) -> dict[str, Any]:
    """Pass `T=2048` batch through 3 consecutive Kraus-DeltaNet layers and verify `Tr(rho^2) > 1/16`."""
    dev = torch.device(cfg.device)
    torch.manual_seed(cfg.seed + 11)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed + 11)

    strategy = resolve_option2_nonlinearity_strategy(nonlinearity_mode)
    embed = Option2Layer0DensityEmbedding(
        vocab_size=STAGE2_VOCAB_SIZE,
        strategy=strategy,
        num_packets=OPTION2_NUM_PACKETS,
        packet_dim=OPTION2_PACKET_DIM,
    ).to(dev)
    kraus_blocks = torch.nn.ModuleList(
        [
            Option2DensityBlock(
                Option2BlockSpec(layer_kind="kraus", channel_op=channel_op, max_seq_len=cfg.seq_len),
                strategy,
            )
            for _ in range(3)
        ]
    ).to(dev)
    embed.eval()
    kraus_blocks.eval()

    x_state = embed(x_probe)
    x_sub = x_state[:1]
    layers_out: list[dict[str, float | str]] = []

    def _record(label: str, state: Tensor) -> None:
        p_norm_sq = state.float().square().sum(dim=-1)
        mean_pur = float(p_norm_sq.mean().item())
        min_pur = float(p_norm_sq.min().item())
        max_pur = float(p_norm_sq.max().item())
        eff_rank_inv = 1.0 / max(1.0e-12, mean_pur)
        layers_out.append(
            {
                "layer": label,
                "mean_purity": round(mean_pur, 6),
                "min_purity": round(min_pur, 6),
                "max_purity": round(max_pur, 6),
                "eff_rank_inv_purity": round(eff_rank_inv, 4),
            }
        )

    _record("embed_0", x_sub)
    for idx, blk in enumerate(kraus_blocks):
        x_sub = blk(x_sub)
        _record(f"kraus_L{idx}", x_sub)

    min_layer_mean = min(float(r["mean_purity"]) for r in layers_out)
    return {
        "nonlinearity_mode": nonlinearity_mode,
        "channel_op": channel_op,
        "layers": layers_out,
        "min_layer_mean_purity": round(min_layer_mean, 6),
        "above_mixed_floor_0p0625": bool(min_layer_mean > STAGE2_MAX_MIXED_PURITY_FLOOR),
        "above_target_floor_0p12": bool(min_layer_mean >= STAGE2_PURITY_TARGET_FLOOR),
    }


def render_stage2_markdown(report: dict[str, Any]) -> str:
    """Render concise Markdown summary tables for Stage 2 MQAR & Kraus purity stability."""
    lines: list[str] = [
        "# Option 2 Stage 2 (`T = 2048`) Noisy-MQAR & Kraus-DeltaNet Purity Report",
        "",
        f"- **Device**: `{report['device']}` | **Seq Len**: `{report['seq_len']}` | "
        f"**Needles**: `{report['num_needles']}` | **Adapt Steps**: `{report['adapt_steps']}`",
        "",
        "## 1. Decoupled `d_qk = 64` vs. Direct `d_qk = 16` Geometric Noise & Needle Weight",
        "",
        "| Mode | `d_qk` | Init Max Dist `|<q|k>|^2` | Init Needle Wt | Post Max Dist `|<q|k>|^2` | Post Needle Wt | Post Pair Wt | Post SNR Margin | MQAR CE (Init->Post) | Top-1 % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in report["dqk_comparison"]:
        ia, pa = arm["init_attn"], arm["post_attn"]
        lines.append(
            f"| `{arm['nonlinearity_mode']}` | `{arm['d_qk']}` | `{ia['max_distractor_score']:.4f}` | "
            f"`{ia['needle_key_weight']:.5f}` | `{pa['max_distractor_score']:.4f}` | "
            f"`{pa['needle_key_weight']:.5f}` | `{pa['needle_pair_weight']:.5f}` | "
            f"`{pa['snr_margin_pair']:+.4f}` | `{arm['init_ce']:.2f}->{arm['post_ce']:.2f}` | "
            f"`{arm['post_top1_pct']:.1f}%` |"
        )

    lines.extend(
        [
            "",
            "## 2. Three-Layer Kraus-DeltaNet Purity Stability (`Tr(rho^2)` vs. `1/16 = 0.0625` Floor)",
            "",
            "| Mode | Channel Op | `embed_0` `Tr(rho^2)` | `kraus_L0` | `kraus_L1` | `kraus_L2` | Min Mean Purity | `> 0.0625` | `>= 0.12` |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in report["purity_stability"]:
        vals = [f"`{float(row['mean_purity']):.4f}`" for row in arm["layers"]]
        lines.append(
            f"| `{arm['nonlinearity_mode']}` | `{arm['channel_op']}` | {' | '.join(vals)} | "
            f"`{arm['min_layer_mean_purity']:.4f}` | `{arm['above_mixed_floor_0p0625']}` | "
            f"`{arm['above_target_floor_0p12']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser (`<= 8` args)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-len", type=int, default=STAGE2_SEQ_LEN)
    parser.add_argument("--num-needles", type=int, default=STAGE2_NUM_NEEDLE_PAIRS)
    parser.add_argument("--probe-batch-size", type=int, default=STAGE2_PROBE_BATCH_SIZE)
    parser.add_argument("--adapt-batch-size", type=int, default=STAGE2_ADAPT_BATCH_SIZE)
    parser.add_argument("--adapt-steps", type=int, default=STAGE2_ADAPT_STEPS)
    parser.add_argument("--seed", type=int, default=STAGE2_SEED)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--json-out", type=str, default=str(STAGE2_DEFAULT_JSON_OUT))
    parser.add_argument("--md-out", type=str, default=str(STAGE2_DEFAULT_MD_OUT))
    return parser


def main() -> None:
    """Execute Stage 2 `T=2048` Noisy-MQAR & 3-layer Kraus-DeltaNet purity verification."""
    args = build_arg_parser().parse_args()
    cfg = Stage2ProbeConfig(
        seq_len=int(args.seq_len),
        num_needles=int(args.num_needles),
        probe_batch_size=int(args.probe_batch_size),
        adapt_batch_size=int(args.adapt_batch_size),
        adapt_steps=int(args.adapt_steps),
        seed=int(args.seed),
        device=str(args.device),
    )
    dev = torch.device(cfg.device)
    probe_gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    probe_batch = build_noisy_mqar_batch(
        cfg.probe_batch_size, cfg.seq_len, cfg.num_needles, dev, gen=probe_gen
    )

    dqk_results: list[dict[str, Any]] = []
    for mode in ("hybrid", "pure_quantum"):
        for d_qk in (STAGE2_DQK_DECOUPLED, STAGE2_DQK_DIRECT):
            res = run_mqar_dqk_comparison_arm(mode, d_qk, cfg, probe_batch)  # type: ignore[arg-type]
            dqk_results.append(res)
            print(
                f"[Stage2 MQAR] mode={mode} d_qk={d_qk} "
                f"init_max_dist={res['init_attn']['max_distractor_score']:.4f} "
                f"post_max_dist={res['post_attn']['max_distractor_score']:.4f} "
                f"post_needle_pair_wt={res['post_attn']['needle_pair_weight']:.5f} "
                f"ce={res['init_ce']:.2f}->{res['post_ce']:.2f}",
                flush=True,
            )

    purity_results: list[dict[str, Any]] = []
    for mode in ("hybrid", "pure_quantum"):
        for ch_op in ("lindblad", "power"):
            p_res = run_three_kraus_purity_stability_arm(mode, ch_op, cfg, probe_batch[0])  # type: ignore[arg-type]
            purity_results.append(p_res)
            print(
                f"[Stage2 Purity] mode={mode} channel={ch_op} "
                f"min_mean_purity={p_res['min_layer_mean_purity']:.4f} "
                f"above_0.0625={p_res['above_mixed_floor_0p0625']}",
                flush=True,
            )

    all_purity_pass = all(bool(r["above_mixed_floor_0p0625"]) for r in purity_results)
    report: dict[str, Any] = {
        "stage": "option2_stage2_mqar",
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        "seq_len": cfg.seq_len,
        "num_needles": cfg.num_needles,
        "adapt_steps": cfg.adapt_steps,
        "config": asdict(cfg),
        "dqk_comparison": dqk_results,
        "purity_stability": purity_results,
        "all_purity_above_floor": all_purity_pass,
    }
    md_text = render_stage2_markdown(report)

    json_path = Path(args.json_out)
    md_path = Path(args.md_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    if not all_purity_pass:
        raise RuntimeError("Stage 2 purity stability check failed: min_layer_mean_purity <= 1/16 (0.0625)")


if __name__ == "__main__":
    main()
