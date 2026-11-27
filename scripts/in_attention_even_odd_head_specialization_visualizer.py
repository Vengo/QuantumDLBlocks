#!/usr/bin/env python3
"""In-Attention Even/Odd Schur Head-Pair Specialization Visualizer (`Wave 80` / `EXPERIMENT_PLAN_100.md`).

Promoted from `Wave 79` `Nice-to-Have` backlog (`scripts/TOOLING_BACKLOG.md`). Audits saved `Wave 79`
(`300M` / `100M`) and `Wave 80` (`d=256/384/512`) checkpoints for per-layer/per-pair `(even_consensus,
odd_disagreement)` norms, `out_proj` Frobenius & top-8 SVD column leverage, Zipf-stratified channel
ablation $\\Delta\\text{CE}$, and GPT-2 decoded FineWeb top consensus vs disagreement contexts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch

from qdlblocks.benchmarks import (
    FusedUnifiedBatonConfig,
    REPO_ROOT,
    Wave81AcceleratedBatonLM,
    Wave81AcceleratedConfig,
    analyze_in_attention_even_odd_head_specialization,
    build_empirical_zipf_decile_map,
    load_fineweb_token_slice,
    load_wave79_or_wave80_checkpoint_model,
)


def _load_checkpoint_polymorphic(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[Any, dict[str, Any]]:
    """Load `Wave 79`, `Wave 80`, or `Wave 81` (`50,304` + `RMSMatched`) checkpoints (`<= 8` args)."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "precision_mode" in raw:
        sd = raw["model_state_dict"]
        c_dim = int(raw["complex_dim"])
        n_lay = int(raw["num_layers"])
        cfg = FusedUnifiedBatonConfig(
            vocab_size=int(sd["wte_ket.weight"].size(0)),
            complex_dim=c_dim,
            num_layers=n_lay,
            schur_mode="in_attn_head_pair",
            use_horizon_mtp_mps=any(k.startswith("causal_mtp_sweep.") for k in sd),
            attn_backend="auto_flex",
            compile_backbone=False,
        )
        w81_cfg = Wave81AcceleratedConfig(
            precision_mode=raw["precision_mode"],
            rms_matched_schur=bool(raw.get("rms_matched_schur", True)),
            compile_backbone=False,
        )
        model = Wave81AcceleratedBatonLM(cfg, w81_cfg)
        model.load_state_dict(sd, strict=True)
        model.to(device).eval()
        meta = {
            "checkpoint_path": str(ckpt_path),
            "variant": f"{raw.get('variant', 'w81')} ({raw['precision_mode']}, rms_schur={w81_cfg.rms_matched_schur})",
            "model_class": "Wave81AcceleratedBatonLM",
            "complex_dim": c_dim,
            "real_dim": 2 * c_dim,
            "num_layers": n_lay,
        }
        return model, meta
    return load_wave79_or_wave80_checkpoint_model(ckpt_path, device=device)

DEFAULT_W79_300M_CKPT: Path = (
    REPO_ROOT
    / ".cache"
    / "checkpoints"
    / "wave79"
    / "w79_w79_v3_fused_unified_6l_d256_300m_wsd_spin_final.pt"
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments (`<= 8` options)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_W79_300M_CKPT)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--eval-tokens", type=int, default=16384)
    parser.add_argument("--sample-batches", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave80_head_specialization.json",
    )
    return parser.parse_args()


def _print_specialization_report(meta: dict[str, Any], report: dict[str, Any]) -> None:
    """Print human-readable layer leverage, Zipf ablation, and FineWeb context tables."""
    print(
        f"\n=== In-Attention Even/Odd Schur Head-Pair Specialization ({meta['variant']}) ===\n"
        f"Checkpoint: {meta['checkpoint_path']} | {meta['num_layers']}L, d={meta['complex_dim']} "
        f"(D={meta['real_dim']})"
    )
    print(
        "\nLayer | Pairs | MixGate | Mean p_and (P10..P90) | EvenRMS / OddRMS | "
        "Purity(E/O) | ||W_odd||/||W_even|| | Top8-SVD(E/O)"
    )
    print("-" * 116)
    for lr in report["layer_specialization"]:
        lev = lr["out_proj_leverage"]
        print(
            f"  L{lr['layer']}  |  {lr['num_head_pairs']:2d}   | {lr['schur_mix_gate']:7.4f} | "
            f"{lr['mean_p_and']:.4f} ({lr['p10_p_and']:.3f}..{lr['p90_p_and']:.3f}) | "
            f"{lr['even_pkt_rms']:.4f} / {lr['odd_pkt_rms']:.4f} | "
            f"{lr['even_density_purity']:.3f}/{lr['odd_density_purity']:.3f} | "
            f"      {lev['odd_to_even_frob_ratio']:7.4f}        | "
            f"{lev['top8_svd_even_energy_share']:.3f} / {lev['top8_svd_odd_energy_share']:.3f}"
        )

    base = report["baseline_stratified_ce"]
    pkt_ab = report["schur_packet_ablation_delta_ce"]
    slot_ab = report["full_head_slot_ablation_delta_ce"]
    print("\n--- Zipf-Stratified Channel Ablation (Delta CE vs Normal) ---")
    print(
        f"Baseline CE -> Overall: {base['overall_ce']:.4f} | Head D0-D1: {base['head_d0_d1_ce']:.4f} | "
        f"Body D2-D5: {base['body_d2_d5_ce']:.4f} | Tail D6-D9: {base['tail_d6_d9_ce']:.4f}"
    )
    for name, d_ce in (
        ("Router Packet Drop Even (Consensus)", pkt_ab["drop_even_consensus_pkt"]),
        ("Router Packet Drop Odd  (Disagree) ", pkt_ab["drop_odd_disagreement_pkt"]),
        ("Full out_proj Zero Even (2g Slots) ", slot_ab["zero_even_2g_head_slots"]),
        ("Full out_proj Zero Odd  (2g+1 Slot)", slot_ab["zero_odd_2g_plus_1_head_slots"]),
    ):
        print(
            f"  {name}: Overall {d_ce['overall_ce']:+.4f} | Head {d_ce['head_d0_d1_ce']:+.4f} | "
            f"Body {d_ce['body_d2_d5_ce']:+.4f} | Tail {d_ce['tail_d6_d9_ce']:+.4f}"
        )

    print("\n--- Top FineWeb High-Consensus Sites (Highest Mean p_and) ---")
    for row in report["top_consensus_fineweb_contexts"]:
        print(
            f"  p_and={row['mean_p_and']:.4f} | NLL={row['token_nll_nats']:.3f} (D{row['target_zipf_decile']}) | "
            f"{row['annotated_context']}"
        )

    print("\n--- Top FineWeb High-Disagreement Sites (Highest (1 - p_and) * ||odd_pkt||) ---")
    for row in report["top_disagreement_fineweb_contexts"]:
        print(
            f"  disagree={row['disagreement_energy']:.4f} (p_and={row['mean_p_and']:.4f}) | "
            f"NLL={row['token_nll_nats']:.3f} (D{row['target_zipf_decile']}) | {row['annotated_context']}"
        )


def main() -> None:
    """Entrypoint for `in_attention_even_odd_head_specialization_visualizer.py`."""
    args = parse_args()
    t0 = time.perf_counter()
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    model, meta = _load_checkpoint_polymorphic(args.checkpoint, device=dev)
    seq_len = int(args.seq_len)
    n_seq = max(1, int(args.eval_tokens) // seq_len)
    span = n_seq * seq_len
    raw_val = load_fineweb_token_slice("fineweb_val_000000.bin", num_tokens=span + 1)
    x_val = raw_val[:span].view(n_seq, seq_len)
    y_val = raw_val[1 : span + 1].view(n_seq, seq_len)
    decile_map = build_empirical_zipf_decile_map(device=torch.device("cpu"))

    report = analyze_in_attention_even_odd_head_specialization(
        model,
        x_val=x_val,
        y_val=y_val,
        decile_map=decile_map,
        sample_batches=int(args.sample_batches),
    )
    payload = {
        "status": "ok",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "eval_seq_len": seq_len,
        "eval_tokens": span,
        "checkpoint_metadata": meta,
        "specialization_report": report,
    }
    _print_specialization_report(meta, report)

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Saved specialization report -> {args.json_out} ({payload['elapsed_sec']}s)]")


if __name__ == "__main__":
    main()
