#!/usr/bin/env python3
"""Wave 83B 5-Arm Micro-Ablation Screen CLI (`EXPERIMENT_PLAN_104.md`).

Promoted from `scripts/TOOLING_BACKLOG.md` (`value_embed_and_gated_unet_skip_ablation_bench.py`).
Executes a controlled 5-arm `8L, d=512, T=1024` `FineWeb` micro-ablation screen (`A0..A4`):
  - `a0_w82_baseline`: `relu_squared` + legacy scalar U-Net skip + `0` `ve` banks (`Wave 82` baseline)
  - `a1_leaky_boson_only`: `monotone_leaky_boson` + legacy scalar U-Net skip + `0` `ve` banks
  - `a2_leaky_plus_gated_skip`: `monotone_leaky_boson` + `rms_matched_head_gated` U-Net skip + `0` `ve` banks
  - `a3_full_ve2_baton`: `+ 2` mirror-symmetric head-normalized `value_embeds` banks (`L0<->L7, L1<->L6`)
  - `a4_full_ve3_baton`: `+ 3` mirror-symmetric head-normalized `value_embeds` banks (`L0..L2 <-> L5..L7`)

Profiles `steady_tok_per_s`, `peak_vram_mb`, positive-cone dead Boson neurons (`L0..L7`), `lambda_x0`,
and exact `50,257`-vocab Stratified `Overall / Copy / Recall / Body / Tail` `FineWeb` Shard-0 Val CE,
selecting the Pareto-optimal `Wave83BArchSpec` before launching the `900M` speedrun.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from qdlblocks.benchmarks import (
    REPO_ROOT,
    W80_LONG_SEQ_LEN,
    W83B_ABLATION_BATCH_TOKENS,
    W83B_ABLATION_WARMUP_STEPS,
    W83B_DEFAULT_ABLATION_TOKENS,
    Wave82ScaleVariantKind,
    Wave83BAblationArmKind,
    Wave83BMicroAblationConfig,
    build_empirical_zipf_decile_map,
    build_shard0_validation_packs,
    get_wave82_scale_spec,
    run_wave83b_micro_ablation_screen,
)

DEFAULT_SCREEN_VAL_TOKENS: int = 65_536


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments (`<= 8` options)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arms",
        type=str,
        default=",".join(a.value for a in Wave83BAblationArmKind),
        help="Comma-separated Wave83BAblationArmKind values.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=Wave82ScaleVariantKind.S4_D512_8L_T1024.value,
        choices=[v.value for v in Wave82ScaleVariantKind],
    )
    parser.add_argument("--ablation-tokens", type=int, default=W83B_DEFAULT_ABLATION_TOKENS)
    parser.add_argument("--batch-tokens", type=int, default=W83B_ABLATION_BATCH_TOKENS)
    parser.add_argument("--val-tokens", type=int, default=DEFAULT_SCREEN_VAL_TOKENS)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave83b_ablation_screen.json",
    )
    return parser.parse_args()


def _print_ablation_summary_table(report: dict) -> None:
    """Render a crisp markdown-ready console summary of all screened arms (`<= 8` args)."""
    print("\n" + "=" * 116)
    print(
        f"{'Arm':<26} | {'Val CE':>8} | {'dCE':>8} | {'Copy':>7} | {'Recall':>7} | "
        f"{'Tail':>7} | {'Dead(L5)':>10} | {'tok/s':>8} | {'VRAM':>7}"
    )
    print("-" * 116)
    for r in report["arms"]:
        st = r["stratified_shard0_ce"]
        d_ce = r["delta_vs_first_arm_nats"]["val_ce"]
        dead_s = f"{r['total_pos_cone_dead_neurons']}({r['l5_pos_cone_dead_neurons']})"
        print(
            f"{r['arm']:<26} | {r['val_ce']:8.5f} | {d_ce:+8.5f} | "
            f"{st['in_doc_copy_ce']:7.4f} | {st['out_of_doc_recall_ce']:7.4f} | "
            f"{st['tail_d6_d9_ce']:7.4f} | {dead_s:>10} | "
            f"{r['steady_tok_per_s']:8.1f} | {r['peak_vram_mb']:6.0f}M"
        )
    print("=" * 116)
    print(
        f"[Selected Winner] {report['winning_arm']} | Val CE = {report['winning_val_ce']:.5f} | "
        f"ve_banks = {report['winning_arch_spec']['num_ve_banks']} | "
        f"Total Screen Time = {report['total_screen_wall_sec']:.1f}s",
        flush=True,
    )


def main() -> None:
    """Execute the `Wave 83B` 5-arm micro-ablation screen and write JSON report."""
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    arm_list = tuple(
        Wave83BAblationArmKind(tok.strip())
        for tok in args.arms.split(",")
        if tok.strip()
    )
    variant = Wave82ScaleVariantKind(args.variant)
    scale_spec = get_wave82_scale_spec(variant)

    val_packs = build_shard0_validation_packs(num_tokens=max(4096, int(args.val_tokens)))
    if scale_spec.seq_len in val_packs:
        x_eval, y_eval = val_packs[scale_spec.seq_len]
    else:
        xv0, yv0 = val_packs[W80_LONG_SEQ_LEN]
        n_s = max(1, xv0.numel() // scale_spec.seq_len)
        x_eval = xv0.reshape(-1)[: n_s * scale_spec.seq_len].view(n_s, scale_spec.seq_len)
        y_eval = yv0.reshape(-1)[: n_s * scale_spec.seq_len].view(n_s, scale_spec.seq_len)

    decile_map = build_empirical_zipf_decile_map(device=device)
    warmup = min(
        W83B_ABLATION_WARMUP_STEPS,
        max(2, int(args.ablation_tokens) // max(1, int(args.batch_tokens) * 6)),
    )
    cfg = Wave83BMicroAblationConfig(
        arms=arm_list,
        scale_variant=variant,
        ablation_tokens=int(args.ablation_tokens),
        batch_tokens=int(args.batch_tokens),
        warmup_steps=warmup,
        precision_mode="bf16_padded",
        compile_cuda=not bool(args.no_compile),
    )
    report = run_wave83b_micro_ablation_screen(
        cfg=cfg,
        x_eval=x_eval,
        y_eval=y_eval,
        decile_map=decile_map,
        device=device,
        json_out=args.json_out,
    )
    _print_ablation_summary_table(report)
    print(f"[Saved JSON] {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
