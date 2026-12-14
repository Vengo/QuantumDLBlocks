#!/usr/bin/env python3
"""Opaque-Box E2E Verification Harness for Option 2.6 & Phase 1 (`TEST_INFRA.md`).

Supports:
1. `--verify`: CPU-safe static, compliance (AST `--strict`, `G1-G6`, `"steps"` non-collision,
   zero cloud/TPU), and artifact completeness verification (Phase 1 `10M`, Stage 1, Stage 3).
2. `--run-gpu`: Opaque-box GPU functional invariants (`op26_gdn2_chunk64` Option A parity,
   `< 1e-4` floor-free decay & `<BOS>`, `op26_causal_conv4_btd` `(B,T,3*D)` parity & `<BOS>`,
   highway-basis Fermi-Dirac zero-`U_h` & `|u|>>1` saturation, `mHC` `H^res` unitarity &
   `||Psi||_F==1.0`, `Option26BachHermitianReadout` tracelessness / `U(r)` invariance / Rule-9,
   `0` graph breaks, `StrictQuantumDispatchMode`, and multi-step `StiefelMuon + EMA` trajectory).
   NEVER invoke `--run-gpu` while GPUs are reserved by another run.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import importlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_SRC_DIR: Path = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.autograd_efficiency_auditor import (  # noqa: E402
    StrictQuantumDispatchMode,
    audit_chunked_nll_autograd_efficiency,
)
from qdlblocks.layers.option2_density_highway import (  # noqa: E402
    build_isometric_mask_tensors,
    pack_hermitian_isometric_with_masks,
    unpack_hermitian_isometric_with_masks,
)
from scripts.ast_signature_and_length_linter import LinterConfig, audit_python_file  # noqa: E402
from scripts.custom_autograd_efficiency_linter import lint_autograd_source  # noqa: E402
from scripts.verify_agent_compliance import (  # noqa: E402
    ComplianceConfig,
    _scan_static_precision_and_op_purity,
    evaluate_gate_g2,
    evaluate_gate_g5,
    evaluate_gate_g6,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
RTX3090_PEAK_BF16_TFLOPS: float = 71.0
STAGE1_TARGET_TOK_PER_S: float = 20000.0
STAGE1_MAX_VRAM_GIB: float = 18.0
STAGE1_READOUT_THRESHOLD_PCT: float = 15.0
STAGE1_COMP_SUM_MIN_RATIO: float = 0.90
STAGE1_COMP_SUM_MAX_RATIO: float = 1.10
MAX_FROB_ERR_TOL: float = 1.0e-2
TRUNK_PARAMS_MIN: int = 50_000_000
TRUNK_PARAMS_MAX: int = 70_000_000
WAVE114_50M_RAW_VAL_CE: float = 4.470387
WAVE114_50M_EMA_VAL_CE: float = 4.401851
WAVE114_4000S_RAW_VAL_CE: float = 4.286670
WAVE114_4000S_EMA_VAL_CE: float = 4.1044
OPTION25_10M_REP64K_CE: float = 5.7715

FORBIDDEN_CLOUD_TPU_IMPORTS: tuple[str, ...] = (
    "jax",
    "jaxlib",
    "torch_xla",
    "flax",
    "optax",
    "google.cloud",
    "boto3",
    "modal",
    "runpod",
)
FORBIDDEN_CLOUD_TPU_HW_MARKERS: tuple[str, ...] = (
    "tpu",
    "xla_tpu",
    "cloud_tpu",
    "h100",
    "a100",
    "v100",
    "gcp",
    "aws",
    "vast.ai",
    "runpod",
    "modal",
)
EXPECTED_EFFRANK_LAYERS: tuple[str, ...] = (
    "embed_0",
    "layer_0_kraus",
    "layer_1_kraus",
    "layer_2_kraus",
    "layer_3_attn",
    "layer_4_kraus",
    "layer_5_attn",
)
REQUIRED_STAGE1_COMPONENTS: tuple[str, ...] = (
    "deltanet",
    "traceless_attn",
    "borngated_mlp",
    "highway_split_merge",
    "readout",
)
OPTION26_CANDIDATE_FILES: tuple[str, ...] = (
    "src/qdlblocks/kernels/option26_triton_kernels.py",
    "src/qdlblocks/layers/option26_highway.py",
    "src/qdlblocks/layers/option26_hybrid_nonlinearities.py",
    "src/qdlblocks/layers/option26_readout.py",
    "src/qdlblocks/models/option26_highway_gpt.py",
    "scripts/run_option26_phase1_diagnostic.py",
    "scripts/run_option26_stage1_bench.py",
    "scripts/run_option26_stage3_fineweb.py",
    "tests/test_option26_kernels_unit.py",
    "tests/test_option26_highway_unit.py",
    "tests/test_option26_e2e_verification.py",
    "scripts/verify_option26_e2e.py",
)


@dataclass(frozen=True)
class CheckOutcome:
    """Result record for one verification gate or oracle check."""

    name: str
    status: str
    passed: bool
    violations: tuple[str, ...]
    metrics: dict[str, Any]


def _resolve_path(raw: str | Path, root: Path = REPO_ROOT) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (root / p)


def _is_hybrid_file(path: Path) -> bool:
    return "hybrid_nonlinearities" in path.name


def _is_test_or_verifier_file(path: Path) -> bool:
    return path.name.startswith("test_") or path.name == "verify_option26_e2e.py"


def discover_option26_python_files(root: Path = REPO_ROOT) -> list[Path]:
    """Discover all existing Option 2.6 source, script, and test Python files."""
    found: list[Path] = []
    seen: set[Path] = set()
    for rel in OPTION26_CANDIDATE_FILES:
        p = root / rel
        if p.is_file() and p.resolve() not in seen:
            seen.add(p.resolve())
            found.append(p)
    for base_dir in (root / "src", root / "scripts", root / "tests"):
        if not base_dir.is_dir():
            continue
        for p in sorted(base_dir.rglob("*option26*.py")):
            if p.is_file() and p.resolve() not in seen:
                seen.add(p.resolve())
                found.append(p)
    return found


def check_ast_and_autograd_lint(paths: list[Path], root: Path = REPO_ROOT) -> CheckOutcome:
    """Enforce `ast_signature_and_length_linter.py --strict` and Rule-9 autograd lint."""
    if not paths:
        return CheckOutcome("ast_strict_and_rule9", "STAGED", True, (), {"files_checked": 0})
    cfg = LinterConfig(paths=tuple(str(p) for p in paths), strict=True)
    violations: list[str] = []
    rows: list[dict[str, Any]] = []
    for p in paths:
        if not p.is_file():
            violations.append(f"Missing file: {p}")
            continue
        rel = p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)
        row = audit_python_file(str(p), cfg)
        rows.append(
            {
                "file": rel,
                "code_lines": row["code_lines"],
                "max_fn_args": row["max_fn_args"],
                "max_nested_fn_lines": row["max_nested_fn_lines"],
                "passed": row["passed"],
            }
        )
        violations.extend(f"{rel}: {v}" for v in row["violations"])
        if p.is_relative_to(root / "src"):
            _, ag_v = lint_autograd_source(p.read_text(encoding="utf-8"), file_path=rel)
            violations.extend(ag_v)
    passed = len(violations) == 0
    return CheckOutcome(
        "ast_strict_and_rule9",
        "PASS" if passed else "FAIL",
        passed,
        tuple(violations),
        {"files_checked": len(rows), "rows": rows},
    )


def check_pure_quantum_static_files(paths: list[Path], root: Path = REPO_ROOT) -> CheckOutcome:
    """Audit `pure_quantum` files for `0` forbidden complex/nonlinear ops (incl. `tl.exp`)."""
    checked: list[str] = []
    violations: list[str] = []
    for p in paths:
        if not p.is_file() or _is_test_or_verifier_file(p) or _is_hybrid_file(p):
            continue
        rel = p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)
        checked.append(rel)
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except SyntaxError as exc:
            violations.append(f"{rel}:{exc.lineno}: SyntaxError: {exc.msg}")
            continue
        violations.extend(_scan_static_precision_and_op_purity(tree, rel))
    if not checked:
        return CheckOutcome("pure_quantum_static", "STAGED", True, (), {"checked_files": []})
    passed = len(violations) == 0
    return CheckOutcome(
        "pure_quantum_static",
        "PASS" if passed else "FAIL",
        passed,
        tuple(violations),
        {"checked_files": checked},
    )


def check_zero_cloud_tpu_compliance(
    py_paths: list[Path],
    artifact_paths: list[Path],
    root: Path = REPO_ROOT,
) -> CheckOutcome:
    """Verify zero cloud GPU or TPU imports/targets in Option 2.6 code and artifacts."""
    violations: list[str] = []
    for p in py_paths:
        if not p.is_file() or _is_test_or_verifier_file(p):
            continue
        rel = p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == m or alias.name.startswith(f"{m}.") for m in FORBIDDEN_CLOUD_TPU_IMPORTS):
                        violations.append(f"{rel}:{node.lineno}: forbidden cloud/TPU import `{alias.name}`")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(mod == m or mod.startswith(f"{m}.") for m in FORBIDDEN_CLOUD_TPU_IMPORTS):
                    violations.append(f"{rel}:{node.lineno}: forbidden cloud/TPU import `{mod}`")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                low = node.value.lower()
                if any(tok in low for tok in ("xla_tpu", "cloud_tpu", "torch_xla")):
                    violations.append(f"{rel}:{getattr(node, 'lineno', 0)}: forbidden TPU string `{node.value}`")

    for ap in artifact_paths:
        if not ap.is_file():
            continue
        payload = json.loads(ap.read_text(encoding="utf-8"))
        hw_str = f"{payload.get('hardware_budget', '')} {payload.get('gpu_name', '')}".lower()
        for bad in FORBIDDEN_CLOUD_TPU_HW_MARKERS:
            if bad in hw_str:
                violations.append(f"{ap.name}: forbidden cloud/TPU hardware marker `{bad}` in `{hw_str}`")
        if payload.get("gpu_name") and "rtx 3090" not in hw_str and "cpu" not in hw_str:
            violations.append(f"{ap.name}: expected local RTX 3090 hardware, got `{hw_str}`")

    passed = len(violations) == 0
    return CheckOutcome(
        "zero_cloud_tpu",
        "PASS" if passed else "FAIL",
        passed,
        tuple(violations),
        {"py_checked": len(py_paths), "artifacts_checked": len(artifact_paths)},
    )


def check_frozen_legacy_gate(py_paths: list[Path], root: Path = REPO_ROOT) -> CheckOutcome:
    """Verify Gate G2 frozen legacy immutability."""
    cfg = ComplianceConfig(files=tuple(str(p) for p in py_paths), repo_root=str(root))
    g2 = evaluate_gate_g2(cfg)
    return CheckOutcome("frozen_legacy_g2", g2.status, g2.passed, g2.violations, dict(g2.details))


def check_g5_g6_results_contract(res_path: Path, root: Path = REPO_ROOT) -> CheckOutcome:
    """Validate logger artifacts (`G5`) and non-colliding `steps: list` + `G6` metrics."""
    if not res_path.is_file():
        return CheckOutcome(f"g5_g6:{res_path.name}", "FAIL", False, (f"Missing {res_path}",), {})
    try:
        payload = json.loads(res_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return CheckOutcome(f"g5_g6:{res_path.name}", "FAIL", False, (f"Invalid JSON: {exc}",), {})

    violations: list[str] = []
    if not isinstance(payload.get("steps"), list):
        violations.append(
            f"`steps` must be a list (G6 non-collision), got {type(payload.get('steps')).__name__}={payload.get('steps')!r}"
        )
    if payload.get("num_steps") is None and payload.get("total_steps_run") is None and payload.get("current_step") is None:
        violations.append("Missing scalar step counter (`num_steps`, `total_steps_run`, or `current_step`)")

    cfg = ComplianceConfig(files=(), results_json=str(res_path), require_results=True, skip_pytest=True, repo_root=str(root))
    g5 = evaluate_gate_g5(cfg)
    violations.extend(g5.violations)
    if not violations:
        g6 = evaluate_gate_g6(cfg, g5)
        violations.extend(g6.violations)
        g6_meta = dict(g6.details)
    else:
        g6_meta = {"skipped_due_to_steps_type": True}

    passed = len(violations) == 0
    return CheckOutcome(
        f"g5_g6:{res_path.name}",
        "PASS" if passed else "FAIL",
        passed,
        tuple(violations),
        {"g5_status": g5.status, **g6_meta},
    )


def _has_effrank_layers(rec: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    inv_d = rec.get("layer_eff_ranks_inv")
    vn_d = rec.get("layer_eff_ranks_vn")
    if not isinstance(inv_d, dict) or not isinstance(vn_d, dict):
        return ["missing `layer_eff_ranks_inv` or `layer_eff_ranks_vn` dict"]
    for lname in EXPECTED_EFFRANK_LAYERS:
        if lname not in inv_d or not math.isfinite(float(inv_d[lname])):
            missing.append(f"layer_eff_ranks_inv missing/non-finite `{lname}`")
        if lname not in vn_d or not math.isfinite(float(vn_d[lname])):
            missing.append(f"layer_eff_ranks_vn missing/non-finite `{lname}`")
    return missing


def validate_phase1_results(res_path: Path, root: Path = REPO_ROOT) -> CheckOutcome:
    """Validate Phase 1 `10M`-token diagnostic `_results.json` (EMA, L0..L5 EffRank, sparsity, S_tilde, G6)."""
    g56 = check_g5_g6_results_contract(res_path, root=root)
    violations = list(g56.violations)
    if not res_path.is_file():
        return CheckOutcome("phase1_10m_artifact", "FAIL", False, tuple(violations), {})

    payload = json.loads(res_path.read_text(encoding="utf-8"))
    evals = payload.get("evals") if isinstance(payload.get("evals"), list) else []
    diag = (
        payload.get("diagnostics")
        if isinstance(payload.get("diagnostics"), dict)
        else (payload.get("final_diagnostics") if isinstance(payload.get("final_diagnostics"), dict) else {})
    )
    if diag:
        violations.extend(_has_effrank_layers(diag))
    elif evals:
        violations.extend(_has_effrank_layers(evals[-1]))
    else:
        violations.append("Missing both `diagnostics` and `evals` for per-layer EffRank")

    has_ema = bool(
        payload.get("ema_eval")
        or payload.get("official_10m_ema")
        or payload.get("final_ema_rep64k")
        or payload.get("final_ema_official_10m")
    )
    for ev in evals:
        if isinstance(ev, dict) and ("ema" in str(ev.get("eval_scope", "")).lower() or ev.get("ema_val_ce") is not None):
            has_ema = True
    if not has_ema:
        violations.append("Missing EMA evaluation telemetry in Phase 1 results")

    telem = payload.get("telemetry_history") if isinstance(payload.get("telemetry_history"), list) else []
    telem_steps: dict[int, dict[str, Any]] = {}
    for row in [*telem, *evals]:
        if isinstance(row, dict) and ("attn_telemetry" in row or "s_tilde_mean" in row):
            telem_steps[int(row.get("step", -1))] = row
    if not telem_steps:
        violations.append("Missing attention sparsity / `S_tilde` telemetry snapshots")
    else:
        for req_step in (0, 100, 500):
            if req_step not in telem_steps:
                violations.append(f"Missing attention/EffRank telemetry snapshot at step {req_step}")

    tau_rng = (
        diag.get("tau_range")
        or diag.get("tau_beta_range")
        or (evals[-1].get("tau_range") if evals else None)
        or (evals[-1].get("tau_beta_range") if evals else None)
    )
    if not isinstance(tau_rng, dict) or "min_tau" not in tau_rng or "max_tau" not in tau_rng:
        violations.append("Missing `tau_range` telemetry")

    raw_rep_rec = payload.get("final_raw_rep64k") if isinstance(payload.get("final_raw_rep64k"), dict) else {}
    final_rep_ce = payload.get("final_rep64k_ce", raw_rep_rec.get("val_ce", payload.get("final_val_ce")))
    passed = len(violations) == 0
    return CheckOutcome(
        "phase1_10m_artifact",
        "PASS" if passed else "FAIL",
        passed,
        tuple(violations),
        {
            "final_rep64k_ce": final_rep_ce,
            "improves_over_op25_10m": (float(final_rep_ce) < OPTION25_10M_REP64K_CE)
            if final_rep_ce is not None
            else False,
            "telemetry_steps": sorted(telem_steps),
        },
    )


def validate_stage1_results(
    res_path: Path,
    root: Path = REPO_ROOT,
    require_option26_breakdown: bool = True,
) -> CheckOutcome:
    """Validate Stage 1 `_results.json` (0 graph breaks, Frobenius, MFU vs 71.0 TF, component sum)."""
    g56 = check_g5_g6_results_contract(res_path, root=root)
    violations = list(g56.violations)
    if not res_path.is_file():
        return CheckOutcome("stage1_artifact", "FAIL", False, tuple(violations), {})

    payload = json.loads(res_path.read_text(encoding="utf-8"))
    if bool(payload.get("oom", False)):
        violations.append("Stage 1 reported OOM=True")
    if int(payload.get("total_graph_breaks", -1)) != 0:
        violations.append(f"Expected total_graph_breaks == 0, got {payload.get('total_graph_breaks')}")
    gb_map = payload.get("graph_breaks")
    if not isinstance(gb_map, dict) or not gb_map:
        violations.append("Missing `graph_breaks` report")
    else:
        for bname, binfo in gb_map.items():
            if int((binfo or {}).get("graph_break_count", -1)) != 0:
                violations.append(f"Block `{bname}` reported non-zero graph breaks: {binfo}")

    for k in ("max_frob_err_init", "max_frob_err_post", "max_frob_err_post_fresh"):
        val = payload.get(k)
        if val is None or not math.isfinite(float(val)) or float(val) > MAX_FROB_ERR_TOL:
            violations.append(f"`{k}` violated Frobenius bound <= {MAX_FROB_ERR_TOL}: {val}")

    for k in ("nan_inf_grads", "nan_inf_losses", "skipped_steps"):
        if int(payload.get(k, -1)) != 0:
            violations.append(f"Expected `{k} == 0`, got {payload.get(k)}")

    tps = float(payload.get("steady_tok_per_s", 0.0))
    gf = float(payload.get("analytical_gf_per_tok", 0.0))
    ach_tf = float(payload.get("achieved_tflops_3xfwd", 0.0))
    mfu_pct = float(payload.get("mfu_71_0_3xfwd_pct", 0.0))
    expected_tf = tps * gf / 1000.0
    expected_mfu = 100.0 * expected_tf / RTX3090_PEAK_BF16_TFLOPS
    if tps <= 0.0 or gf <= 0.0:
        violations.append(f"Invalid throughput or analytical_gf_per_tok: tok/s={tps}, gf={gf}")
    else:
        if abs(ach_tf - expected_tf) > 0.15:
            violations.append(f"achieved_tflops_3xfwd mismatch: got {ach_tf}, expected {expected_tf:.3f}")
        if abs(mfu_pct - expected_mfu) > 0.25:
            violations.append(f"mfu_71_0_3xfwd_pct mismatch vs 71.0 TF: got {mfu_pct}, expected {expected_mfu:.3f}")

    comp_ratio = None
    readout_pct = None
    if require_option26_breakdown:
        if bool(payload.get("use_grad_checkpoint", True)):
            violations.append("Option 2.6 Stage 1 expects `use_grad_checkpoint=False` by default")
        comp_ms = payload.get("component_ms")
        step_ms = float(payload.get("step_ms_mean", 0.0))
        if not isinstance(comp_ms, dict) or step_ms <= 0.0:
            violations.append("Missing `component_ms` dict or invalid `step_ms_mean`")
        else:
            for req_comp in REQUIRED_STAGE1_COMPONENTS:
                if req_comp not in comp_ms:
                    violations.append(f"`component_ms` missing required bucket `{req_comp}`")
            comp_sum = sum(float(v) for v in comp_ms.values())
            comp_ratio = comp_sum / step_ms
            if not (STAGE1_COMP_SUM_MIN_RATIO <= comp_ratio <= STAGE1_COMP_SUM_MAX_RATIO):
                violations.append(
                    f"Component sum consistency failed: sum={comp_sum:.3f}ms / step={step_ms:.3f}ms = {comp_ratio:.3f}"
                )
            readout_pct = 100.0 * float(comp_ms.get("readout", 0.0)) / step_ms

    vram_gib = float(payload.get("peak_vram_gib", 999.0))
    passed = len(violations) == 0
    return CheckOutcome(
        "stage1_artifact",
        "PASS" if passed else "FAIL",
        passed,
        tuple(violations),
        {
            "steady_tok_per_s": tps,
            "meets_20k_target": tps >= STAGE1_TARGET_TOK_PER_S,
            "mfu_71_0_3xfwd_pct": mfu_pct,
            "peak_vram_gib": vram_gib,
            "within_18gib_vram": vram_gib <= STAGE1_MAX_VRAM_GIB,
            "component_sum_ratio": round(comp_ratio, 4) if comp_ratio is not None else None,
            "readout_pct_of_step": round(readout_pct, 2) if readout_pct is not None else None,
            "readout_exceeds_15pct": (readout_pct > STAGE1_READOUT_THRESHOLD_PCT)
            if readout_pct is not None
            else None,
        },
    )


def validate_stage3_results(res_path: Path, root: Path = REPO_ROOT) -> CheckOutcome:
    """Validate Stage 3 FineWeb `_results.json` (zero-peek, Rep64K, Off10.49M raw+EMA, Wave 114 delta)."""
    g56 = check_g5_g6_results_contract(res_path, root=root)
    violations = list(g56.violations)
    if not res_path.is_file():
        return CheckOutcome("stage3_artifact", "FAIL", False, tuple(violations), {})

    payload = json.loads(res_path.read_text(encoding="utf-8"))
    if payload.get("zero_data_peek_verified") is not True:
        violations.append("`zero_data_peek_verified` must be True")

    evals = payload.get("evals") if isinstance(payload.get("evals"), list) else []
    rep_evals = [e for e in evals if isinstance(e, dict) and "screening_65k" in str(e.get("eval_scope", ""))]
    if len(rep_evals) < 2:
        violations.append("Expected Rep64K curve (`>= 2` `screening_65k` eval points)")
    elif float(rep_evals[-1]["val_ce"]) >= float(rep_evals[0]["val_ce"]):
        violations.append("Rep64K Val CE did not improve from Step 0")

    off_milestones = payload.get("official_10m_milestones")
    off_list = off_milestones if isinstance(off_milestones, list) else []
    raw_off = [m for m in off_list if isinstance(m, dict) and "ema" not in str(m.get("tag", "")).lower()]
    ema_off = [m for m in off_list if isinstance(m, dict) and "ema" in str(m.get("tag", "")).lower()]
    if not raw_off and isinstance(payload.get("final_official_10m"), dict):
        raw_off = [payload["final_official_10m"]]
    if not raw_off:
        violations.append("Missing raw Official `10.49M` Shard-0 evaluation")
    if not ema_off:
        violations.append("Missing EMA Official `10.49M` Shard-0 evaluation (`_ema` tag)")

    diag = (
        payload.get("diagnostics")
        if isinstance(payload.get("diagnostics"), dict)
        else (payload.get("final_diagnostics") if isinstance(payload.get("final_diagnostics"), dict) else {})
    )
    violations.extend(_has_effrank_layers(diag))
    if not isinstance(diag.get("tau_range") or diag.get("tau_beta_range"), dict):
        violations.append("Missing `diagnostics.tau_range`")

    param_counts = payload.get("param_counts") if isinstance(payload.get("param_counts"), dict) else {}
    trunk_p = int(param_counts.get("active_trunk_params", 0))
    if trunk_p <= 0:
        trunk_p = int(round(float(payload.get("active_dense_params_M", 0.0)) * 1.0e6))
    if not (TRUNK_PARAMS_MIN <= trunk_p <= TRUNK_PARAMS_MAX):
        violations.append(f"Active trunk params {trunk_p} outside [{TRUNK_PARAMS_MIN}, {TRUNK_PARAMS_MAX}]")

    raw_ce = float(raw_off[-1]["val_ce"]) if raw_off else None
    ema_ce = float(ema_off[-1]["val_ce"]) if ema_off else None
    passed = len(violations) == 0
    return CheckOutcome(
        "stage3_artifact",
        "PASS" if passed else "FAIL",
        passed,
        tuple(violations),
        {
            "steady_tok_per_s": payload.get("steady_tok_per_s"),
            "mfu_71_0_3xfwd_pct": payload.get("mfu_71_0_3xfwd_pct"),
            "peak_vram_gib": payload.get("peak_vram_gib"),
            "active_trunk_params": trunk_p,
            "rep64k_points": len(rep_evals),
            "official_10m_raw_ce": raw_ce,
            "official_10m_ema_ce": ema_ce,
            "delta_vs_w114_50m_raw": round(raw_ce - WAVE114_50M_RAW_VAL_CE, 4) if raw_ce is not None else None,
            "delta_vs_w114_50m_ema": round(ema_ce - WAVE114_50M_EMA_VAL_CE, 4) if ema_ce is not None else None,
        },
    )


def sequential_gdn2_option_a_oracle(
    q_ri: tuple[torch.Tensor, torch.Tensor],
    k_ri: tuple[torch.Tensor, torch.Tensor],
    e_ri: tuple[torch.Tensor, torch.Tensor],
    z_ri: tuple[torch.Tensor, torch.Tensor],
    lam: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential `fp32` oracle for Option A GDN-2 `S_t = alpha_t (I - k_t e_t^H) S_{t-1} + k_t z_t^T`."""
    qr_all, qi_all = q_ri[0].float(), q_ri[1].float()
    kr_all, ki_all = k_ri[0].float(), k_ri[1].float()
    er_all, ei_all = e_ri[0].float(), e_ri[1].float()
    zr_all, zi_all = z_ri[0].float(), z_ri[1].float()
    lam_f = lam.float()

    bsz, n_h, seq_t, d_h = qr_all.shape
    eye = torch.eye(d_h, device=qr_all.device, dtype=torch.float32).view(1, 1, d_h, d_h)
    s_re = torch.zeros((bsz, n_h, d_h, d_h), device=qr_all.device, dtype=torch.float32)
    s_im = torch.zeros((bsz, n_h, d_h, d_h), device=qr_all.device, dtype=torch.float32)
    o_re_l: list[torch.Tensor] = []
    o_im_l: list[torch.Tensor] = []

    for t in range(seq_t):
        qr, qi = qr_all[:, :, t], qi_all[:, :, t]
        kr, ki = kr_all[:, :, t], ki_all[:, :, t]
        er, ei = er_all[:, :, t], ei_all[:, :, t]
        zr, zi = zr_all[:, :, t], zi_all[:, :, t]
        lt = lam_f[:, :, t].unsqueeze(-1).unsqueeze(-1)

        ke_r = kr.unsqueeze(-1) * er.unsqueeze(-2) + ki.unsqueeze(-1) * ei.unsqueeze(-2)
        ke_i = ki.unsqueeze(-1) * er.unsqueeze(-2) - kr.unsqueeze(-1) * ei.unsqueeze(-2)
        a_r = lt * (eye - ke_r)
        a_i = -lt * ke_i
        kz_r = kr.unsqueeze(-1) * zr.unsqueeze(-2) - ki.unsqueeze(-1) * zi.unsqueeze(-2)
        kz_i = kr.unsqueeze(-1) * zi.unsqueeze(-2) + ki.unsqueeze(-1) * zr.unsqueeze(-2)

        s_re_n = torch.matmul(a_r, s_re) - torch.matmul(a_i, s_im) + kz_r
        s_im_n = torch.matmul(a_r, s_im) + torch.matmul(a_i, s_re) + kz_i
        s_re, s_im = s_re_n, s_im_n

        o_r = (qr.unsqueeze(-2) @ s_re + qi.unsqueeze(-2) @ s_im).squeeze(-2)
        o_i = (qr.unsqueeze(-2) @ s_im - qi.unsqueeze(-2) @ s_re).squeeze(-2)
        o_re_l.append(o_r)
        o_im_l.append(o_i)

    return torch.stack(o_re_l, dim=2), torch.stack(o_im_l, dim=2)


def sequential_causal_conv4_oracle(
    qkv_ri: torch.Tensor,
    conv_w: torch.Tensor,
    doc_ids: torch.Tensor,
    num_heads: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact sequential causal 4-tap reference `(2, B, T, 3*D) -> (q_ri, k_ri, v_ri)` `(2, B, H, T, d_h)`."""
    src = qkv_ri.float()
    w = conv_w.float()
    _, bsz, seq_t, total_d = src.shape
    d_model = total_d // 3
    d_head = d_model // num_heads
    out = torch.zeros_like(src)
    for t in range(seq_t):
        doc_t = doc_ids[:, t]
        for lag in range(4):
            src_t = t - lag
            if src_t < 0:
                continue
            same_doc = (doc_ids[:, src_t] == doc_t).float().view(1, bsz, 1)
            w_lag = w[3 - lag].view(1, 1, total_d)
            out[:, :, t, :] = out[:, :, t, :] + same_doc * w_lag * src[:, :, src_t, :]
    q_p, k_p, v_p = out.split(d_model, dim=-1)
    q_ri = q_p.view(2, bsz, seq_t, num_heads, d_head).permute(0, 1, 3, 2, 4).contiguous()
    k_ri = k_p.view(2, bsz, seq_t, num_heads, d_head).permute(0, 1, 3, 2, 4).contiguous()
    v_ri = v_p.view(2, bsz, seq_t, num_heads, d_head).permute(0, 1, 3, 2, 4).contiguous()
    return q_ri, k_ri, v_ri


def bach_traceless_block_oracle(psi_ri: torch.Tensor, packet_dim: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact `(B, T, M, d_p, d_p)` traceless Hermitian density `(rho_tilde_re, rho_tilde_im)`."""
    bsz, seq_t, rank, two_d = psi_ri.shape
    d_model = two_d // 2
    n_packets = d_model // packet_dim
    psi_f = psi_ri.float()
    re = psi_f[..., :d_model].view(bsz, seq_t, rank, n_packets, packet_dim)
    im = psi_f[..., d_model:].view(bsz, seq_t, rank, n_packets, packet_dim)
    rho_re = torch.einsum("btrmd,btrme->btmde", re, re) + torch.einsum("btrmd,btrme->btmde", im, im)
    rho_im = torch.einsum("btrmd,btrme->btmde", im, re) - torch.einsum("btrmd,btrme->btmde", re, im)
    tr_val = torch.diagonal(rho_re, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    eye = torch.eye(packet_dim, device=psi_ri.device, dtype=torch.float32)
    return rho_re - (tr_val / float(packet_dim)) * eye, rho_im


def _unpack_ri(out: Any, d_h: int) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(out, tuple) and len(out) == 2:
        return out[0], out[1]
    if isinstance(out, torch.Tensor) and out.shape[0] == 2 and out.shape[-1] == d_h:
        return out[0], out[1]
    return out[..., :d_h], out[..., d_h:]


def _run_gpu_kernel_checks(k_mod: Any, device: torch.device) -> list[str]:
    violations: list[str] = []
    torch.manual_seed(2601)
    for seq_t in (19, 64, 130):
        qkv = torch.randn((2, 2, seq_t, 3 * 512), device=device, dtype=torch.bfloat16, requires_grad=True)
        cw = torch.randn((4, 3 * 512), device=device, dtype=torch.float32, requires_grad=True)
        doc_ids = torch.zeros((2, seq_t), device=device, dtype=torch.int32)
        if seq_t > 65:
            doc_ids[:, 64:] = 1
        qr, kr, vr = k_mod.op26_causal_conv4_btd(qkv, cw, doc_ids)
        q_ref, k_ref, v_ref = sequential_causal_conv4_oracle(qkv.detach(), cw.detach(), doc_ids, num_heads=8)
        for cname, got, ref in (("q", qr, q_ref), ("k", kr, k_ref), ("v", vr, v_ref)):
            if not torch.allclose(got.float(), ref, rtol=1.5e-2, atol=1.0e-2):
                max_e = float((got.float() - ref).abs().max().item())
                violations.append(f"op26_causal_conv4_btd T={seq_t} {cname} bf16 fwd mismatch max_err={max_e:.4f}")
        qf, kf, vf = k_mod.op26_causal_conv4_btd(qkv.detach().float(), cw.detach(), doc_ids)
        err_f32 = max(
            float((qf - q_ref).abs().max().item()),
            float((kf - k_ref).abs().max().item()),
            float((vf - v_ref).abs().max().item()),
        )
        if err_f32 > 1.0e-4:
            violations.append(f"op26_causal_conv4_btd T={seq_t} fp32 fwd err={err_f32:.2e} > 1e-4")
        (qr.float().square().sum() + kr.float().square().sum() + vr.float().square().sum()).backward()
        if qkv.grad is None or not bool(torch.isfinite(qkv.grad).all().item()):
            violations.append(f"op26_causal_conv4_btd T={seq_t} non-finite qkv.grad")

        b_sz, n_h, d_h = 2, 4, 64
        q_raw = torch.randn((b_sz, n_h, seq_t, d_h), device=device)
        qi_raw = torch.randn((b_sz, n_h, seq_t, d_h), device=device)
        qn = torch.rsqrt(q_raw.square().sum(-1, keepdim=True) + qi_raw.square().sum(-1, keepdim=True) + 1e-7)
        q_r, q_i = (q_raw * qn).bfloat16().requires_grad_(True), (qi_raw * qn).bfloat16().requires_grad_(True)
        k_raw = torch.randn((b_sz, n_h, seq_t, d_h), device=device)
        ki_raw = torch.randn((b_sz, n_h, seq_t, d_h), device=device)
        kn = torch.rsqrt(k_raw.square().sum(-1, keepdim=True) + ki_raw.square().sum(-1, keepdim=True) + 1e-7)
        k_r, k_i = (k_raw * kn).bfloat16().requires_grad_(True), (ki_raw * kn).bfloat16().requires_grad_(True)
        b_g = torch.full((b_sz, n_h, seq_t, d_h), 0.35, device=device, dtype=torch.bfloat16)
        w_g = torch.full((b_sz, n_h, seq_t, d_h), 0.65, device=device, dtype=torch.bfloat16)
        e_r, e_i = (b_g * k_r.detach()).requires_grad_(True), (b_g * k_i.detach()).requires_grad_(True)
        z_r = (w_g * torch.randn((b_sz, n_h, seq_t, d_h), device=device, dtype=torch.bfloat16)).requires_grad_(True)
        z_i = (w_g * torch.randn((b_sz, n_h, seq_t, d_h), device=device, dtype=torch.bfloat16)).requires_grad_(True)
        lam = torch.full((b_sz, n_h, seq_t), 0.45, device=device, dtype=torch.float32)
        if seq_t > 64:
            lam[:, :, 64] = 0.0
        lam.requires_grad_(True)

        o_raw = k_mod.op26_gdn2_chunk64(
            torch.cat((q_r, q_i), dim=-1),
            torch.cat((k_r, k_i), dim=-1),
            torch.cat((e_r, e_i), dim=-1),
            torch.cat((z_r, z_i), dim=-1),
            lam,
        )
        or_out, oi_out = _unpack_ri(o_raw, d_h)
        or_ref, oi_ref = sequential_gdn2_option_a_oracle((q_r, q_i), (k_r, k_i), (e_r, e_i), (z_r, z_i), lam)
        gdn_err = max(
            float((or_out.float() - or_ref).abs().max().item()),
            float((oi_out.float() - oi_ref).abs().max().item()),
        )
        if gdn_err > 2.5e-2:
            violations.append(f"op26_gdn2_chunk64 T={seq_t} extreme-decay/BOS fwd err={gdn_err:.4f} > 0.025")
        (or_out.float().square().sum() + oi_out.float().square().sum()).backward()
        if any(t.grad is None or not bool(torch.isfinite(t.grad).all().item()) for t in (q_r, k_r, e_r, z_r, lam)):
            violations.append(f"op26_gdn2_chunk64 T={seq_t} non-finite backward gradient")
    return violations


def _build_opt26_cfg(m_mod: Any, rank: int, readout_type: str) -> Any:
    from dataclasses import fields

    valid = {f.name for f in fields(m_mod.Option26HighwayConfig)}
    kw: dict[str, Any] = {"rank": rank, "readout_type": readout_type}
    if "mode" in valid:
        kw["mode"] = "pure_quantum"
    elif "nonlinearity_mode" in valid:
        kw["nonlinearity_mode"] = "pure_quantum"
    return m_mod.Option26HighwayConfig(**{k: v for k, v in kw.items() if k in valid})


def _run_gpu_model_checks(m_mod: Any, r_mod: Any, ema_mod: Any, device: torch.device) -> list[str]:
    violations: list[str] = []
    torch.manual_seed(2602)
    for rank in (2, 4):
        cfg = _build_opt26_cfg(m_mod, rank, "bach_hermitian")
        if bool(cfg.use_grad_checkpoint):
            violations.append(f"Option26HighwayConfig(rank={rank}).use_grad_checkpoint must default False")
        model = m_mod.Option26HighwayGPT(cfg).to(device)
        for pname, _ in model.named_parameters():
            if "u_h" in pname.lower():
                violations.append(f"Forbidden U_h parameter detected in highway: {pname}")
        idx = torch.randint(0, 50000, (2, 128), device=device, dtype=torch.long)
        idx[:, 0] = cfg.bos_token_id
        tgt = torch.randint(0, 50000, (2, 128), device=device, dtype=torch.long)
        for row in model.get_layer_purity_and_eff_rank(idx):
            if float(row["max_frob_err"]) > MAX_FROB_ERR_TOL:
                violations.append(f"rank={rank} {row['layer_name']} frob err={row['max_frob_err']}")
        loss, _ = model.forward_loss(idx, tgt)
        loss.backward()
        if not bool(torch.isfinite(loss).all().item()):
            violations.append(f"rank={rank} non-finite forward_loss")

    # Multi-step Fermi-Dirac + mHC + GDN-2 + TracelessAttn + BornGatedMLP + StiefelMuon + EMA trajectory
    cfg2 = _build_opt26_cfg(m_mod, 2, "bach_hermitian")
    model2 = m_mod.Option26HighwayGPT(cfg2).to(device)
    parts = m_mod.partition_option26_parameters(model2)
    if not parts.get("adam_tau"):
        violations.append("partition_option26_parameters missing `adam_tau` 10x LR bucket")
    opt = m_mod.Option26RiemannianOptimizer(model2)
    ema = ema_mod.Wave110CudaAsyncManifoldEma(horizon_tokens=16_777_216, update_every_tokens=256)
    idx2 = torch.randint(0, 50000, (2, 128), device=device, dtype=torch.long)
    idx2[:, 0] = cfg2.bos_token_id
    tgt2 = torch.randint(0, 50000, (2, 128), device=device, dtype=torch.long)
    for _step in range(3):
        opt.zero_grad(set_to_none=True)
        l_t, _ = model2.forward_loss(idx2, tgt2)
        l_t.backward()
        opt.step()
        ema.maybe_update(model2, 256)
    for row in model2.get_layer_purity_and_eff_rank(idx2):
        if float(row["max_frob_err"]) > MAX_FROB_ERR_TOL:
            violations.append(f"post-step {row['layer_name']} frob err={row['max_frob_err']}")
        if not (1.0 - 1e-3 <= float(row["eff_rank_inv_purity"]) <= 2.0 + 1e-3):
            violations.append(f"post-step {row['layer_name']} eff_rank={row['eff_rank_inv_purity']} out of [1, 2]")
    model2.prepare_eval_cache()
    model2.invalidate_eval_cache()
    ema.close()

    # Zero graph breaks + StrictQuantumDispatchMode + Bach Rule-9
    x_blk = torch.randn((1, 128, 2, 1024), device=device, dtype=torch.bfloat16)
    x_blk = (x_blk / x_blk.float().norm(dim=(-2, -1), keepdim=True)).to(torch.bfloat16).requires_grad_(True)
    doc_ids = torch.zeros((1, 128), device=device, dtype=torch.int32)
    for b_idx in (0, 3):
        exp_out = torch._dynamo.explain(model2.blocks[b_idx])(x_blk, doc_ids)
        if int(getattr(exp_out, "graph_break_count", 0)) != 0:
            violations.append(f"block {b_idx} graph_break_count={getattr(exp_out, 'graph_break_count', -1)}")

    probe = m_mod.compliance_g4_probe()
    with StrictQuantumDispatchMode() as mode:
        out_t = probe["trunk_fn"]()
        out_t.float().square().sum().backward()
    if mode.complex_alloc_ops or mode.forbidden_hits():
        violations.append(f"StrictQuantumDispatchMode violation: {mode.complex_alloc_ops} {mode.forbidden_hits()}")

    readout = r_mod.Option26BachHermitianReadout(d_model=512, valid_vocab_size=50000).to(device)
    psi_ro = torch.randn((1, 64, 2, 1024), device=device, dtype=torch.bfloat16, requires_grad=True)
    tgt_ro = torch.randint(0, 50000, (1, 64), device=device, dtype=torch.long)
    rep = audit_chunked_nll_autograd_efficiency(
        lambda: readout(psi_ro, tgt_ro)[0], fn_name="Option26BachHermitianReadout", num_chunks=1
    )
    if not rep.passed:
        violations.append(f"Option26BachHermitianReadout failed Rule-9 audit: {rep}")
    return violations


def run_gpu_e2e_suite() -> CheckOutcome:
    """Execute Tier 1-3 GPU opaque-box checks on implemented Option 2.6 modules."""
    if not torch.cuda.is_available():
        return CheckOutcome("gpu_e2e_suite", "FAIL", False, ("CUDA not available for --run-gpu",), {})
    required_mods = (
        "qdlblocks.kernels.option26_triton_kernels",
        "qdlblocks.layers.option26_highway",
        "qdlblocks.layers.option26_readout",
        "qdlblocks.models.option26_highway_gpt",
        "qdlblocks.optim.wave110_cuda_riemannian_muon",
    )
    loaded: dict[str, Any] = {}
    missing: list[str] = []
    for mod_name in required_mods:
        try:
            loaded[mod_name] = importlib.import_module(mod_name)
        except ImportError:
            missing.append(mod_name)
    if missing:
        return CheckOutcome(
            "gpu_e2e_suite",
            "FAIL",
            False,
            tuple(f"Missing Option 2.6 module `{m}`" for m in missing),
            {},
        )
    device = torch.device("cuda")
    violations: list[str] = []
    violations.extend(_run_gpu_kernel_checks(loaded["qdlblocks.kernels.option26_triton_kernels"], device))
    violations.extend(
        _run_gpu_model_checks(
            loaded["qdlblocks.models.option26_highway_gpt"],
            loaded["qdlblocks.layers.option26_readout"],
            loaded["qdlblocks.optim.wave110_cuda_riemannian_muon"],
            device,
        )
    )
    passed = len(violations) == 0
    return CheckOutcome("gpu_e2e_suite", "PASS" if passed else "FAIL", passed, tuple(violations), {})


def run_verify(
    *,
    files: list[str],
    phase1_results: list[str],
    stage1_results: list[str],
    stage3_results: list[str],
    allow_missing_artifacts: bool = False,
    run_gpu: bool = False,
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Execute full Option 2.6 static, compliance, artifact, and optional GPU E2E suite."""
    py_paths = [_resolve_path(f, root) for f in files] if files else discover_option26_python_files(root)
    p1_paths = [_resolve_path(p, root) for p in phase1_results]
    s1_paths = [_resolve_path(p, root) for p in stage1_results]
    s3_paths = [_resolve_path(p, root) for p in stage3_results]
    all_art = [*p1_paths, *s1_paths, *s3_paths]

    outcomes: list[CheckOutcome] = [
        check_ast_and_autograd_lint(py_paths, root=root),
        check_pure_quantum_static_files(py_paths, root=root),
        check_frozen_legacy_gate(py_paths, root=root),
        check_zero_cloud_tpu_compliance(py_paths, all_art, root=root),
    ]
    for p in p1_paths:
        outcomes.append(validate_phase1_results(p, root=root))
    for p in s1_paths:
        outcomes.append(validate_stage1_results(p, root=root))
    for p in s3_paths:
        outcomes.append(validate_stage3_results(p, root=root))

    if not allow_missing_artifacts and not all_art:
        outcomes.append(
            CheckOutcome(
                "artifacts_required",
                "FAIL",
                False,
                ("No Phase 1, Stage 1, or Stage 3 `_results.json` artifacts supplied",),
                {},
            )
        )
    if run_gpu:
        outcomes.append(run_gpu_e2e_suite())

    overall_pass = all(o.passed for o in outcomes)
    return {
        "overall_pass": overall_pass,
        "run_gpu": run_gpu,
        "outcomes": [asdict(o) for o in outcomes],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Option 2.6 Opaque-Box E2E Verification Harness.")
    p.add_argument("--verify", action="store_true", help="Run CPU static, compliance, and artifact checks.")
    p.add_argument("--run-gpu", action="store_true", help="Run GPU opaque-box functional invariants (post-M1/M3/M4).")
    p.add_argument("--allow-missing-artifacts", action="store_true", help="Pass when M1/M4/M5 logs are not yet generated.")
    p.add_argument("--require-artifacts", action="store_true", help="Fail if no results JSON artifacts are provided.")
    p.add_argument("--files", nargs="*", default=[], help="Target Option 2.6 Python files.")
    p.add_argument("--phase1-results", nargs="*", default=[], help="Phase 1 10M `_results.json` paths.")
    p.add_argument("--stage1-results", nargs="*", default=[], help="Stage 1 `_results.json` paths.")
    p.add_argument("--stage3-results", nargs="*", default=[], help="Stage 3 `_results.json` paths.")
    p.add_argument("--json-out", type=str, default="", help="Optional path to save JSON report.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    allow_missing = bool(ns.allow_missing_artifacts) and not bool(ns.require_artifacts)
    report = run_verify(
        files=list(ns.files),
        phase1_results=list(ns.phase1_results),
        stage1_results=list(ns.stage1_results),
        stage3_results=list(ns.stage3_results),
        allow_missing_artifacts=allow_missing,
        run_gpu=bool(ns.run_gpu),
    )
    print(f"\n### Option 2.6 E2E Verification: {'PASS' if report['overall_pass'] else 'FAIL'}")
    print("| Check | Status | Violations |")
    print("| :--- | :---: | :--- |")
    for row in report["outcomes"]:
        v_str = "; ".join(row["violations"][:3]) if row["violations"] else "0"
        print(f"| `{row['name']}` | **{row['status']}** | {v_str} |")
    if ns.json_out:
        out_p = _resolve_path(ns.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
