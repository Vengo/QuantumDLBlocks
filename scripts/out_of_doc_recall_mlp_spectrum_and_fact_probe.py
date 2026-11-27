#!/usr/bin/env python3
"""Out-of-Doc Factual Recall, Boson-MLP Spectrum, & U-Net Highway Probe (`Wave 83A` / `EXPERIMENT_PLAN_103.md`).

Promoted from `Wave 82` `Nice-to-Have` backlog (`scripts/TOOLING_BACKLOG.md`). Profiles `Wave 81`
(`6L, d=384, 300M`) vs. `Wave 82` (`8L, d=512, 900M`) across 5 mechanistic axes:
1. Phase-modulated Boson-MLP (`mlp_up`, `mlp_phase_gate`, `mlp_down`) SVD spectrum & effective rank,
2. `ReLU(mlp_up)^2` activation density, dead neurons, & stratified leave-one-MLP-out $\\Delta\\text{CE}$,
3. Learned U-Net `skip_weights`, `block_lambdas`, & `v0_mix_logit` telemetry + highway ablations,
4. Untied vocabulary `wte_ket` vs `lm_head` L2 norms & alignment across Zipf `D0..D9`, and
5. 2-fold held-out score-matching Ridge headroom for Token Value-Embeddings + Encoder U-Net Skips!
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

import torch

from qdlblocks.benchmarks import (
    DEFAULT_W81_CKPT_DIR,
    DEFAULT_W82_CKPT_DIR,
    FactRecallProbeConfig,
    REPO_ROOT,
    W80_LONG_SEQ_LEN,
    W83_FACT_RIDGE_LAMBDA,
    audit_boson_mlp_svd_spectrum,
    audit_mlp_activation_sparsity_and_layer_ablation,
    audit_unet_skip_and_v0_highway_gates,
    audit_vocab_zipf_decile_norm_and_alignment,
    build_empirical_zipf_decile_map,
    load_fineweb_token_slice,
    load_quantum_baton_checkpoint_polymorphic,
    probe_value_embedding_and_skip_headroom,
)

DEFAULT_W82_900M_CKPT: Path = (
    DEFAULT_W82_CKPT_DIR
    / "w82_w82_s4_d512_8l_t1024_bf16_padded_closedloop_900m_wsd_final.pt"
)
DEFAULT_W81_300M_CKPT: Path = (
    DEFAULT_W81_CKPT_DIR
    / "w81_w80_s2_d384_6l_t1024_bf16_padded_bos_aligned_100pct_ramped_300m_wsd_final.pt"
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments (`<= 8` options)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoints",
        type=str,
        default=f"{DEFAULT_W81_300M_CKPT},{DEFAULT_W82_900M_CKPT}",
        help="Comma-separated list of Quantum Baton checkpoints to profile.",
    )
    parser.add_argument("--eval-tokens", type=int, default=16_384)
    parser.add_argument("--seq-len", type=int, default=W80_LONG_SEQ_LEN)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--ridge-lambda", type=float, default=W83_FACT_RIDGE_LAMBDA)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave83_mlp_spectrum_and_fact_probe.json",
    )
    return parser.parse_args()


def _print_checkpoint_probe_summary(meta: dict[str, Any], rep: dict[str, Any]) -> None:
    """Print concise human-readable 5-axis summary tables for one checkpoint (`<= 8` args)."""
    print(
        f"\n=====================================================================================\n"
        f"Checkpoint: {Path(meta['checkpoint_path']).name}\n"
        f"Arch: {meta['num_layers']}L, d={meta['complex_dim']} (D={meta['real_dim']}) | "
        f"Tokens: {meta.get('tokens_consumed', 0) / 1e6:.1f}M\n"
        f"====================================================================================="
    )

    svd = rep["mlp_svd_spectrum"]
    act = rep["mlp_activation_and_ablation"]
    hwy = rep["unet_and_v0_highway"]
    print(
        f"\n[Axis 1 & 2] Boson-MLP SVD Rank, Sparsity, & Leave-One-MLP-Out Delta CE:\n"
        f"  Mean Eff-Rank Util -> mlp_up: {svd['mean_mlp_up_eff_rank_utilization']*100:.1f}% | "
        f"mlp_down: {svd['mean_mlp_down_eff_rank_utilization']*100:.1f}% | "
        f"Total Dead Neurons: {act['total_dead_neurons_across_model']}"
    )
    print(
        "  Layer | UpRank% | DnRank% | Active% | Dead | Res/Stream | "
        "dCE_All / dCE_Recall / dCE_Body / dCE_Tail"
    )
    print("  " + "-" * 96)
    for s_row, a_row in zip(svd["per_layer_svd"], act["per_layer_activation_and_ablation"]):
        ab = a_row.get("leave_one_mlp_out_delta_ce", {})
        print(
            f"   L{s_row['layer']}   |  {s_row['mlp_up']['eff_rank_utilization']*100:5.1f}% | "
            f" {s_row['mlp_down']['eff_rank_utilization']*100:5.1f}% | "
            f" {a_row['relu_active_frac']*100:5.1f}% | {a_row['dead_neurons']:4d} | "
            f"  {a_row['mlp_residual_to_stream_rms_ratio']:6.4f}   | "
            f"{ab.get('overall_ce', 0.0):+6.4f} / {ab.get('out_of_doc_recall_ce', 0.0):+6.4f} / "
            f"{ab.get('body_d2_d5_ce', 0.0):+6.4f} / {ab.get('tail_d6_d9_ce', 0.0):+6.4f}"
        )

    print(
        f"\n[Axis 3] U-Net Skip & Highway Gates (smear_lambda={hwy['smear_lambda']:.4f}, "
        f"uni_prior_scale={hwy['online_uni_prior_scale']:.4f}):"
    )
    for g_row in hwy["per_layer_highway_gates"]:
        sk_str = (
            f"{g_row['unet_decoder_skip_gate']:.4f}"
            if g_row["unet_decoder_skip_gate"] is not None
            else "  --  "
        )
        print(
            f"   L{g_row['layer']}: lam_x={g_row['lambda_x_stream']:+.4f}, "
            f"lam_x0={g_row['lambda_x0_embed']:+.4f}, v0_mix={g_row['v0_value_residual_mix']:.4f}, "
            f"unet_skip={sk_str}, xsa_mean={g_row['xsa_self_echo_alpha_mean']:.4f}"
        )
    for ab_name, ab_vals in hwy["highway_ablations"].items():
        print(
            f"   -> {ab_name}: All {ab_vals['overall_ce']:+.4f} | "
            f"Copy {ab_vals['in_doc_copy_ce']:+.4f} | Recall {ab_vals['out_of_doc_recall_ce']:+.4f} | "
            f"Body {ab_vals['body_d2_d5_ce']:+.4f} | Tail {ab_vals['tail_d6_d9_ce']:+.4f}"
        )

    voc = rep["vocab_zipf_geometry"]
    print(
        f"\n[Axis 4] Zipf D0..D9 Vocab Norms (lm_head D9/D0 ratio = {voc['lm_head_d9_to_d0_norm_ratio']:.4f}, "
        f"ghost_max_norm = {voc['padded_ghost_max_l2_norm']:.2e}):"
    )
    for d_row in voc["per_decile_vocab_geometry"]:
        if d_row["zipf_decile"] in (0, 1, 3, 5, 7, 9):
            print(
                f"   D{d_row['zipf_decile']} (n={d_row['vocab_token_count']:5d}): "
                f"||wte||={d_row['wte_ket_l2_mean']:.3f} | ||lm_head||={d_row['lm_head_l2_mean']:.3f} | "
                f"cos(ket,head)={d_row['ket_to_head_cosine_mean']:+.4f} | "
                f"uni_bias={d_row['uni_prior_bias_mean']:+.3f}"
            )

    rdg = rep["heldout_ve_and_skip_ridge_headroom"]
    if "families" in rdg:
        print("\n[Axis 5] 2-Fold Held-Out Ridge Residual Headroom (Delta CE vs Baseline):")
        for fam, f_rec in rdg["families"].items():
            d_ce = f_rec["heldout_delta_ce_vs_baseline"]
            print(
                f"   {fam:26s} (etas={f_rec['selected_fold_etas']}): "
                f"All {d_ce['overall_ce']:+.5f} | Copy {d_ce['in_doc_copy_ce']:+.5f} | "
                f"Recall {d_ce['out_of_doc_recall_ce']:+.5f} | "
                f"Body {d_ce['body_d2_d5_ce']:+.5f} | Tail {d_ce['tail_d6_d9_ce']:+.5f}"
            )


def main() -> None:
    """Profile all requested Quantum Baton checkpoints across Axes 1–5 and save JSON."""
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    shard0_path = REPO_ROOT / ".cache" / "fineweb_100M" / "fineweb_val_000000.bin"
    decile_map = build_empirical_zipf_decile_map(torch.device("cpu"))

    n_seq = max(2, int(args.eval_tokens) // int(args.seq_len))
    raw_val = load_fineweb_token_slice(shard0_path, n_seq * int(args.seq_len) + 1).long()
    x_eval = raw_val[:-1].view(n_seq, int(args.seq_len)).contiguous()
    y_eval = raw_val[1:].view(n_seq, int(args.seq_len)).contiguous()

    cfg = FactRecallProbeConfig(
        micro_batch=int(args.micro_batch),
        ridge_lambda=float(args.ridge_lambda),
    )
    ckpt_paths = [Path(p.strip()) for p in args.checkpoints.split(",") if p.strip()]
    all_reports: list[dict[str, Any]] = []

    for c_path in ckpt_paths:
        if not c_path.exists():
            print(f"[WARN] Skipping missing checkpoint: {c_path}")
            continue
        model, adapter, meta = load_quantum_baton_checkpoint_polymorphic(
            c_path, device=device, compile_backbone=False, compile_epilogue=False
        )
        rep = {
            "metadata": meta,
            "mlp_svd_spectrum": audit_boson_mlp_svd_spectrum(model),
            "mlp_activation_and_ablation": audit_mlp_activation_sparsity_and_layer_ablation(
                model, x_eval, y_eval, decile_map, cfg
            ),
            "unet_and_v0_highway": audit_unet_skip_and_v0_highway_gates(
                model, x_eval, y_eval, decile_map, cfg
            ),
            "vocab_zipf_geometry": audit_vocab_zipf_decile_norm_and_alignment(model, decile_map),
            "heldout_ve_and_skip_ridge_headroom": probe_value_embedding_and_skip_headroom(
                model, x_eval, y_eval, decile_map, cfg
            ),
        }
        _print_checkpoint_probe_summary(meta, rep)
        all_reports.append(rep)

        del model, adapter
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    payload = {
        "status": "ok",
        "eval_tokens": int(x_eval.numel()),
        "seq_len": int(args.seq_len),
        "checkpoints_profiled": all_reports,
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Saved 5-axis MLP spectrum & recall probe -> {args.json_out} ({payload['total_wall_sec']:.1f}s)]")


if __name__ == "__main__":
    main()
