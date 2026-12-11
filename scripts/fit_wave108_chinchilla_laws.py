#!/usr/bin/env python3
"""Wave 108 Quantum Chinchilla Scaling-Law & Iso-Wallclock Frontier Fitter.

When to Use This Script:
- Aggregate harvested Wave 108 (and Wave 107 anchor) `*_results.json` files to fit
  $L(N_{\\text{active}}, D) = E + A / N_{\\text{active}}^\\alpha + B / D^\\beta$ and compute
  both the pure Iso-FLOP optimum and the hardware-aware Iso-Wallclock optimum for `3.28` Val CE.

Why It Was Built & Provenance (`Wave 108` / `EXPERIMENT_PLAN_128.md` / Rule 6):
- Turns Stage-2 IsoFLOP sweep artifacts into a deterministic `(L*, d_c*, D*)` blueprint for Wave 109+.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave108_fused_a2s2_and_schedules import fit_quantum_chinchilla_scaling_law  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
WAVE108_TARGET_VAL_CE: float = 3.28


def load_scaling_records(paths: list[Path]) -> list[dict[str, Any]]:
    """Extract normalized `(run_key, n_active, tokens, val_ce, tps)` rows from result JSONs."""
    records: list[dict[str, Any]] = []
    for p in paths:
        if not p.exists():
            continue
        blob = json.loads(p.read_text(encoding="utf-8"))
        p_info = blob.get("params", {})
        n_active = float(blob.get("active_dense_params", p_info.get("trunk_params", 0) + p_info.get("readout_params", 0)))
        tokens = float(blob.get("tokens_seen", 0))
        ema_ce = blob.get("rep64k_ema_final", {}).get("val_ce")
        raw_ce = blob.get("rep64k_final_raw", {}).get("val_ce")
        val_ce = min(float(ema_ce), float(raw_ce)) if (ema_ce is not None and raw_ce is not None) else float(ema_ce or raw_ce or 0.0)
        if n_active <= 0 or tokens <= 0 or val_ce <= 0:
            continue
        records.append({
            "run_key": str(blob.get("run_key", p.stem)),
            "num_layers": int(blob.get("num_layers", 12)),
            "d_c": int(blob.get("d_c", 1024)),
            "n_active": n_active,
            "tokens": tokens,
            "val_ce": val_ce,
            "steady_tok_per_s": float(blob.get("steady_tok_per_s", 0.0)),
        })
    return records


def compute_iso_wallclock_to_target(fit: dict[str, Any], records: list[dict[str, Any]], target_ce: float = WAVE108_TARGET_VAL_CE) -> list[dict[str, Any]]:
    """Solve required tokens $D$ and wall-clock hours for each unique `(L, d_c)` architecture to hit `target_ce`."""
    e_f, a_f, b_f, al, be = float(fit["E"]), float(fit["A"]), float(fit["B"]), float(fit["alpha"]), float(fit["beta"])
    arch_map: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for r in records:
        arch_map.setdefault((int(r["num_layers"]), int(r["d_c"])), []).append(r)

    rows: list[dict[str, Any]] = []
    for (nl, dc), items in sorted(arch_map.items()):
        n_act = float(items[0]["n_active"])
        tps = max(float(it["steady_tok_per_s"]) for it in items)
        rem = float(target_ce) - e_f - a_f * (n_act ** -al)
        if rem <= 1.0e-4:
            rows.append({"arch": f"{nl}Lx{dc}", "n_active_M": round(n_act / 1e6, 2), "reachable": False, "reason": "N_active too small for target_ce"})
            continue
        d_req = (b_f / rem) ** (1.0 / be)
        wall_h = (d_req / max(1.0, tps)) / 3600.0
        rows.append({
            "arch": f"{nl}Lx{dc}",
            "n_active_M": round(n_act / 1e6, 2),
            "reachable": True,
            "tokens_req_M": round(d_req / 1e6, 1),
            "d_over_n_req": round(d_req / max(1.0, n_act), 2),
            "measured_tok_per_s": round(tps, 1),
            "wall_hours_to_target": round(wall_h, 2),
        })
    return sorted(rows, key=lambda x: x.get("wall_hours_to_target", 1.0e9))


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit Wave 108 Quantum Chinchilla Scaling Laws")
    ap.add_argument("--inputs", type=Path, nargs="+", required=True)
    ap.add_argument("--json-out", type=Path, required=True)
    args = ap.parse_args()

    recs = load_scaling_records(args.inputs)
    fit = fit_quantum_chinchilla_scaling_law(recs)
    wc = compute_iso_wallclock_to_target(fit, recs, WAVE108_TARGET_VAL_CE)
    out = {"num_points": len(recs), "chinchilla_fit": fit, "iso_wallclock_to_328": wc, "records": recs}
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[W108 Fit] R2={fit['r2']:.4f} E={fit['E']:.4f} alpha={fit['alpha']:.3f} beta={fit['beta']:.3f} -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
