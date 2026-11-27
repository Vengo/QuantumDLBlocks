#!/usr/bin/env python3
"""Riemannian Checkpoint Soup & Zero-Shock Branched Micro-Quench Evaluator (`Wave 83A` / `EXPERIMENT_PLAN_103.md`).

Promoted from `Wave 82` `Nice-to-Have` backlog (`scripts/TOOLING_BACKLOG.md`). Evaluates saved
`Wave 82` (`100M`, `300M`, `600M`, `900M`) checkpoints across:
1. Post-hoc `(logit_softcap, logit_scale)` calibration on Shard-0,
2. Euclidean Linear vs. Riemannian Spectral-Envelope Soup (`600M_SlowEMA <-> 900M_Final`),
3. Zero-shock preconditioned `8.39M`-token branched micro-quenches (`300M`, `600M` mid-cruise
   iso-quenches + `900M` `0.10x -> 0.00x` tail polish), and
4. Full `10,485,760`-token Official `FineWeb` Shard-0 certification of any winning soup / polish!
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
    DEFAULT_W82_CKPT_DIR,
    MicroQuenchSpec,
    OFFICIAL_SHARD0_VAL_TOKENS,
    REPO_ROOT,
    W80_LONG_SEQ_LEN,
    W83_DEFAULT_MICRO_QUENCH_TOKENS,
    W83_MIDCRUISE_QUENCH_START_LR_SCALE,
    W83_TAIL_POLISH_START_LR_SCALE,
    evaluate_checkpoint_soup_grid,
    interpolate_state_dicts_riemannian_or_linear,
    load_fineweb_token_slice,
    load_quantum_baton_checkpoint_polymorphic,
    run_checkpoint_branched_micro_quench,
    sweep_posthoc_softcap_and_temperature,
)
from qdlblocks.benchmarks.wave80_scaling_runner import (
    evaluate_wave80_chunked_official_shard0_validation,
)

DEFAULT_W82_RUN_PREFIX: str = "w82_w82_s4_d512_8l_t1024_bf16_padded_closedloop_900m_wsd"
DEFAULT_FINAL_CKPT: Path = DEFAULT_W82_CKPT_DIR / f"{DEFAULT_W82_RUN_PREFIX}_final.pt"
DEFAULT_600M_CKPT: Path = (
    DEFAULT_W82_CKPT_DIR / f"{DEFAULT_W82_RUN_PREFIX}_milestone_600m_slowema.pt"
)
DEFAULT_300M_CKPT: Path = (
    DEFAULT_W82_CKPT_DIR / f"{DEFAULT_W82_RUN_PREFIX}_milestone_300m_slowema.pt"
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments (`<= 8` options)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-ckpt", type=Path, default=DEFAULT_FINAL_CKPT)
    parser.add_argument("--partner-ckpt", type=Path, default=DEFAULT_600M_CKPT)
    parser.add_argument("--mid-ckpt-300m", type=Path, default=DEFAULT_300M_CKPT)
    parser.add_argument("--quench-tokens", type=int, default=W83_DEFAULT_MICRO_QUENCH_TOKENS)
    parser.add_argument("--eval-tokens", type=int, default=16_384)
    parser.add_argument("--skip-official-10m", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=REPO_ROOT / ".cache" / "wave83_checkpoint_quench_and_soup_report.json",
    )
    return parser.parse_args()


def _build_shard0_eval_pack(eval_tokens: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Load `(x_eval, y_eval)` from `fineweb_val_000000.bin` (`<= 8` args)."""
    shard0_path = REPO_ROOT / ".cache" / "fineweb_100M" / "fineweb_val_000000.bin"
    n_seq = max(2, int(eval_tokens) // int(seq_len))
    raw = load_fineweb_token_slice(shard0_path, n_seq * int(seq_len) + 1).long()
    x = raw[:-1].view(n_seq, int(seq_len)).contiguous()
    y = raw[1:].view(n_seq, int(seq_len)).contiguous()
    return x, y


def main() -> None:
    """Execute calibration, Riemannian vs Linear soup, micro-quenches, and Official 10.49M eval."""
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    model, adapter, meta_final = load_quantum_baton_checkpoint_polymorphic(
        args.final_ckpt, device=device, compile_backbone=False, compile_epilogue=False
    )
    seq_len = int(meta_final.get("seq_len", W80_LONG_SEQ_LEN))
    x_eval, y_eval = _build_shard0_eval_pack(args.eval_tokens, seq_len)

    print(
        f"\n=== Wave 83A Checkpoint Quench & Riemannian Soup Evaluator ===\n"
        f"Primary Checkpoint: {args.final_ckpt.name} ({meta_final['num_layers']}L, d={meta_final['complex_dim']}, T={seq_len})"
    )

    # 1. Post-hoc (softcap, logit_scale) calibration audit on 900M_Final
    calib = sweep_posthoc_softcap_and_temperature(model, x_eval, y_eval, micro_batch=4)
    print(
        f"\n[1] Post-Hoc Softcap/Scale Audit -> Default (C=20, s=1.0): {calib['default_softcap20_scale1_val_ce']:.5f} | "
        f"Best (C={calib['best_calibrated']['softcap']}, s={calib['best_calibrated']['logit_scale']}): "
        f"{calib['best_calibrated']['val_ce']:.5f} ({calib['calibration_gain_nats']:+.5f} nats)"
    )

    sd_final_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    raw_partner = torch.load(args.partner_ckpt, map_location="cpu", weights_only=False)
    sd_partner_cpu = raw_partner["model_state_dict"] if "model_state_dict" in raw_partner else raw_partner

    # 2. Pre-quench 600M_SlowEMA <-> 900M_Final soup (Linear vs Riemannian Spectral)
    soup_600_900 = evaluate_checkpoint_soup_grid(
        adapter, sd_partner_cpu, sd_final_cpu, x_eval, y_eval
    )
    best_pre = soup_600_900["best_soup_candidate"]
    print(
        f"\n[2] Milestone Soup ({args.partner_ckpt.stem[-19:]} -> 900M_Final):\n"
        f"    600M Endpoint={soup_600_900['endpoint_a_val_ce']:.5f} | "
        f"900M Endpoint={soup_600_900['endpoint_b_val_ce']:.5f} | "
        f"Best={best_pre['val_ce']:.5f} ({best_pre['mode']} @ alpha={best_pre['alpha_toward_b']})"
    )
    del model, adapter
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Branched Micro-Quenches (300M mid-cruise, 600M mid-cruise, and 900M 0.10x->0.00x tail polish)
    quench_reports: dict[str, Any] = {}
    quenched_sds: dict[str, dict[str, torch.Tensor]] = {}
    if int(args.quench_tokens) > 0:
        branches = []
        if args.mid_ckpt_300m.exists():
            branches.append(("300m_iso_quench", args.mid_ckpt_300m, W83_MIDCRUISE_QUENCH_START_LR_SCALE, 7, None))
        if args.partner_ckpt.exists():
            branches.append(("600m_iso_quench", args.partner_ckpt, W83_MIDCRUISE_QUENCH_START_LR_SCALE, 8, None))
        polished_path = DEFAULT_W82_CKPT_DIR / f"{DEFAULT_W82_RUN_PREFIX}_tail_polished.pt"
        branches.append(("900m_tail_polish", args.final_ckpt, W83_TAIL_POLISH_START_LR_SCALE, 8, polished_path))

        for tag, c_path, start_lr, s_idx, save_p in branches:
            print(f"\n[3:{tag}] Running {args.quench_tokens / 1e6:.2f}M-token zero-shock micro-quench (start_lr={start_lr}x -> 0.0)...")
            q_spec = MicroQuenchSpec(
                quench_tokens=int(args.quench_tokens),
                batch_tokens=65_536,
                start_lr_scale=start_lr,
                end_lr_scale=0.0,
                shard_offset_index=s_idx,
                save_quenched_path=save_p,
            )
            q_rep = run_checkpoint_branched_micro_quench(
                c_path, q_spec, x_eval, y_eval, device=device, run_official_10m_eval=False
            )
            quenched_sds[tag] = q_rep.pop("quenched_state_dict_cpu")
            quench_reports[tag] = q_rep
            print(
                f"    {tag}: X-Ray CE {q_rep['initial_xray_val_ce']:.5f} -> {q_rep['quenched_xray_val_ce']:.5f} "
                f"({q_rep['delta_xray_val_ce_nats']:+.5f} nats, precond_diff={q_rep['precond_max_abs_weight_diff']:.2e}, "
                f"{q_rep['tok_per_s']:,.1f} tok/s)"
            )

    # 4. Soup 900M_Final <-> 900M_TailPolish (and 600M_IsoQuench <-> 900M_TailPolish) + Official 10.49M Cert!
    _, cert_adapter, _ = load_quantum_baton_checkpoint_polymorphic(
        args.final_ckpt,
        device=device,
        compile_backbone=(device.type == "cuda"),
        compile_epilogue=(device.type == "cuda"),
    )
    post_soups: dict[str, Any] = {}
    best_overall_sd = sd_final_cpu
    best_overall_label = "900m_final_baseline"
    best_overall_xray_ce = soup_600_900["endpoint_b_val_ce"]
    if best_pre["val_ce"] < best_overall_xray_ce:
        best_overall_xray_ce = best_pre["val_ce"]
        best_overall_label = f"soup_600m_900m_{best_pre['mode']}_a{best_pre['alpha_toward_b']}"
        best_overall_sd, _ = interpolate_state_dicts_riemannian_or_linear(
            sd_partner_cpu,
            sd_final_cpu,
            alpha=best_pre["alpha_toward_b"],
            mode=best_pre["mode"],
            compute_device=device,
        )

    if "900m_tail_polish" in quenched_sds:
        s_pol = evaluate_checkpoint_soup_grid(
            cert_adapter,
            sd_final_cpu,
            quenched_sds["900m_tail_polish"],
            x_eval,
            y_eval,
            alphas=(0.0, 0.25, 0.50, 0.75, 1.0),
        )
        post_soups["final_900m_to_tail_polish"] = s_pol
        cand = s_pol["best_soup_candidate"]
        print(
            f"\n[4A] Soup (900M_Final <-> 900M_TailPolish): Best={cand['val_ce']:.5f} "
            f"({cand['mode']} @ alpha={cand['alpha_toward_b']}, {s_pol['soup_gain_vs_best_endpoint_nats']:+.5f} vs endpoint)"
        )
        if cand["val_ce"] < best_overall_xray_ce:
            best_overall_xray_ce = cand["val_ce"]
            best_overall_label = f"soup_final_polish_{cand['mode']}_a{cand['alpha_toward_b']}"
            best_overall_sd, _ = interpolate_state_dicts_riemannian_or_linear(
                sd_final_cpu,
                quenched_sds["900m_tail_polish"],
                alpha=cand["alpha_toward_b"],
                mode=cand["mode"],
                compute_device=device,
            )

    if "600m_iso_quench" in quenched_sds and "900m_tail_polish" in quenched_sds:
        s_600q_900p = evaluate_checkpoint_soup_grid(
            cert_adapter,
            quenched_sds["600m_iso_quench"],
            quenched_sds["900m_tail_polish"],
            x_eval,
            y_eval,
            alphas=(0.0, 0.15, 0.30, 0.85, 0.92, 1.0),
        )
        post_soups["iso_quench_600m_to_tail_polish_900m"] = s_600q_900p
        cand2 = s_600q_900p["best_soup_candidate"]
        print(
            f"[4B] Soup (600M_IsoQuench <-> 900M_TailPolish): Best={cand2['val_ce']:.5f} "
            f"({cand2['mode']} @ alpha={cand2['alpha_toward_b']})"
        )
        if cand2["val_ce"] < best_overall_xray_ce:
            best_overall_xray_ce = cand2["val_ce"]
            best_overall_label = f"soup_600q_900p_{cand2['mode']}_a{cand2['alpha_toward_b']}"
            best_overall_sd, _ = interpolate_state_dicts_riemannian_or_linear(
                quenched_sds["600m_iso_quench"],
                quenched_sds["900m_tail_polish"],
                alpha=cand2["alpha_toward_b"],
                mode=cand2["mode"],
                compute_device=device,
            )

    official_10m_certs: dict[str, Any] = {}
    if not args.skip_official_10m:
        shard0_path = REPO_ROOT / ".cache" / "fineweb_100M" / "fineweb_val_000000.bin"
        if "600m_iso_quench" in quenched_sds:
            cert_adapter.model.load_state_dict(quenched_sds["600m_iso_quench"], strict=True)
            off_600q = evaluate_wave80_chunked_official_shard0_validation(
                cert_adapter,
                shard0_path=shard0_path,
                val_tokens_budget=OFFICIAL_SHARD0_VAL_TOKENS,
                batch_size=4,
                seq_len=seq_len,
            )
            official_10m_certs["600m_iso_quench"] = off_600q
            print(
                f"\n[5A] Official 10.49M Shard-0 (600M Iso-Quenched): "
                f"Val CE = {off_600q['official_shard0_val_ce']:.5f} (was 3.60888 pre-quench!)"
            )

        if best_overall_label != "900m_final_baseline":
            cert_adapter.model.load_state_dict(best_overall_sd, strict=True)
            off_best = evaluate_wave80_chunked_official_shard0_validation(
                cert_adapter,
                shard0_path=shard0_path,
                val_tokens_budget=OFFICIAL_SHARD0_VAL_TOKENS,
                batch_size=4,
                seq_len=seq_len,
            )
            official_10m_certs[best_overall_label] = off_best
            print(
                f"[5B] Official 10.49M Shard-0 ({best_overall_label}): "
                f"Val CE = {off_best['official_shard0_val_ce']:.5f} | "
                f"Top-1 = {off_best['official_shard0_top1_pct']:.2f}% (vs 3.47805 900M_Final!)"
            )

        riem_recs = [
            r for r in soup_600_900["grid_records"] if r["mode"] == "riemannian_spectral" and 0.0 < r["alpha_toward_b"] < 1.0
        ]
        if riem_recs and "riemannian_spectral" not in best_overall_label:
            best_riem = min(riem_recs, key=lambda r: r["val_ce"])
            if best_riem["val_ce"] < soup_600_900["endpoint_b_val_ce"]:
                r_lbl = f"soup_600m_900m_riemannian_spectral_a{best_riem['alpha_toward_b']}"
                sd_riem, _ = interpolate_state_dicts_riemannian_or_linear(
                    sd_partner_cpu,
                    sd_final_cpu,
                    alpha=best_riem["alpha_toward_b"],
                    mode="riemannian_spectral",
                    compute_device=device,
                )
                cert_adapter.model.load_state_dict(sd_riem, strict=True)
                off_riem = evaluate_wave80_chunked_official_shard0_validation(
                    cert_adapter,
                    shard0_path=shard0_path,
                    val_tokens_budget=OFFICIAL_SHARD0_VAL_TOKENS,
                    batch_size=4,
                    seq_len=seq_len,
                )
                official_10m_certs[r_lbl] = off_riem
                print(
                    f"[5C] Official 10.49M Shard-0 ({r_lbl}): "
                    f"Val CE = {off_riem['official_shard0_val_ce']:.5f} | "
                    f"Top-1 = {off_riem['official_shard0_top1_pct']:.2f}% (vs 3.47805 900M_Final!)"
                )

    report = {
        "status": "ok",
        "primary_checkpoint": meta_final,
        "posthoc_softcap_temperature_calibration": calib,
        "pre_quench_600m_900m_soup": soup_600_900,
        "branched_micro_quenches": quench_reports,
        "post_quench_soups": post_soups,
        "best_candidate_label": best_overall_label,
        "best_candidate_xray_val_ce": best_overall_xray_ce,
        "official_10m_shard0_certifications": official_10m_certs,
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Saved checkpoint quench & soup report -> {args.json_out} ({report['total_wall_sec']:.1f}s)]")


if __name__ == "__main__":
    main()
