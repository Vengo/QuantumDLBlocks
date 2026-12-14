#!/usr/bin/env python3
"""Opaque-Box E2E Verification Harness for Option 2.6 `Ranks > 50` Tail Ablation & `4,000s` Race.

Implements `TEST_INFRA.md` Tiers 1–4:
1. `--verify`: CPU-safe static AST `--strict`, Rule-9 (`<= 10` saved tensors), `G1–G6` compliance,
   `pure_quantum` static purity (incl. `tl.exp` in `@triton.jit`), `git diff --name-only` legacy
   cleanliness, zero cloud/TPU check, and Stage 1 / `50M` / `4,000s` artifact validation.
   Scopes static checks to Option 2.6 tail files (avoiding untouched `option26_homodyne_plus.py`
   and `run_option26_mqar_diagnostic.py`).
2. `--run-gpu`: GPU opaque-box checks for M1/M2/M3 invariants (3-group grad clipping, Stiefel
   `qr`/`ns3`/EMA retraction, Triton diffuse `S2` parity `<= 1e-6`, `|psi_diff>` orthogonality,
   non-normalized `sqrt(2*D/r_diff)` scaling, purity-routed `lambda_diff in [0.05, 0.35]`,
   `vac_proj >= 0.05`, `<BOS>`-safe `TN-gram`, `0` graph breaks, `StrictQuantumDispatchMode`).
3. `--require-artifacts`: Strictly requires all M1–M4 tail modules and `--results` JSONs.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import importlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_SRC_DIR: Path = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.autograd_efficiency_auditor import (  # noqa: E402
    DEFAULT_FORBIDDEN_POLYNOMIAL_OPS,
    DEFAULT_MAX_BWD_TO_FWD_BMM_RATIO,
    DEFAULT_MAX_BWD_TO_FWD_POW_RATIO,
    OpCountingDispatchMode,
    StrictQuantumDispatchMode,
)
from scripts.ast_signature_and_length_linter import LinterConfig, audit_python_file  # noqa: E402
from scripts.custom_autograd_efficiency_linter import lint_autograd_source  # noqa: E402
from scripts.verify_agent_compliance import (  # noqa: E402
    ComplianceConfig,
    _scan_static_precision_and_op_purity,
    evaluate_gate_g1,
    evaluate_gate_g2,
    evaluate_gate_g5,
    evaluate_gate_g6,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
TAIL_REQUIRED_POWER_CAP_W: float = 250.0
TAIL_POWER_CAP_TOL_W: float = 1.0
TAIL_STEP0_MAX_CE: float = 11.00
TAIL_STAGE1_MIN_TOK_PER_S: float = 27000.0
TAIL_MAX_ISO_ERR: float = 5.0e-4
TAIL_STIEFEL_TOL: float = 1.0e-5
TAIL_TRITON_PARITY_TOL: float = 1.0e-6
TAIL_LAMBDA_DIFF_MIN: float = 0.05
TAIL_LAMBDA_DIFF_MAX: float = 0.35
TAIL_VAC_PROJ_MIN: float = 0.05
TAIL_GRAD_RATIO_ALERT: float = 10.0
TAIL_TRUNK_PARAMS_MIN: int = 50_000_000
TAIL_TRUNK_PARAMS_MAX: int = 70_000_000
TAIL_LOCKED_50M_EMA_CE: float = 4.3170
TAIL_LOCKED_4000S_EMA_CE: float = 4.0583

TAIL_SHARED_FILES: tuple[str, ...] = (
    "src/qdlblocks/layers/option26_highway.py",
    "src/qdlblocks/models/option26_highway_gpt.py",
    "src/qdlblocks/benchmarks/option26_calibration.py",
)
TAIL_NEW_IMPL_FILES: tuple[str, ...] = (
    "src/qdlblocks/models/option26_tail_optimizer.py",
    "src/qdlblocks/kernels/option26_s2_diffuse_triton.py",
    "src/qdlblocks/layers/option26_diffuse_homodyne.py",
    "src/qdlblocks/layers/option26_tngram.py",
    "scripts/run_option26_tail_ablations.py",
)
TAIL_VERIFIER_FILES: tuple[str, ...] = (
    "scripts/verify_option26_tail_e2e.py",
    "tests/test_option26_tail_e2e.py",
)
UNTOUCHED_OPTION26_LEGACY_FILES: tuple[str, ...] = (
    "src/qdlblocks/layers/option26_homodyne_plus.py",
    "src/qdlblocks/layers/option26_fast_readouts.py",
    "src/qdlblocks/layers/option26_a2s2_readout.py",
    "src/qdlblocks/layers/option26_readout.py",
    "src/qdlblocks/kernels/option26_s2_flat_triton.py",
    "src/qdlblocks/kernels/option26_readout_triton.py",
    "src/qdlblocks/kernels/option26_triton_kernels.py",
    "scripts/run_option26_ablations_and_race.py",
    "scripts/run_option26_mqar_diagnostic.py",
    "scripts/verify_option26_e2e.py",
)
CALIB_BUCKET_NAMES: tuple[str, ...] = (
    "rank_1",
    "ranks_2_5",
    "ranks_6_50",
    "ranks_51_1000",
    "ranks_gt_1000",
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


@dataclass(frozen=True)
class CheckOutcome:
    """Result record for a single verification gate or oracle check."""

    name: str
    status: str
    passed: bool
    violations: tuple[str, ...]
    metrics: dict[str, Any]


def _resolve_path(raw: str | Path, root: Path = REPO_ROOT) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (root / p)


def _is_test_or_verifier_file(path: Path) -> bool:
    return path.name.startswith("test_") or path.name in ("verify_option26_e2e.py", "verify_option26_tail_e2e.py")


def discover_tail_python_files(root: Path = REPO_ROOT) -> list[Path]:
    """Discover existing Option 2.6 tail Python files (excluding untouched legacy files)."""
    found: list[Path] = []
    seen: set[Path] = set()
    for rel in (*TAIL_SHARED_FILES, *TAIL_NEW_IMPL_FILES, *TAIL_VERIFIER_FILES):
        p = root / rel
        if p.is_file() and p.resolve() not in seen:
            seen.add(p.resolve())
            found.append(p)
    for base_dir, pat in (
        (root / "tests", "test_option26_tail_*.py"),
        (root / "src", "*option26_tail*.py"),
        (root / "scripts", "*option26_tail*.py"),
    ):
        if not base_dir.is_dir():
            continue
        for p in sorted(base_dir.rglob(pat)):
            if p.is_file() and p.resolve() not in seen:
                seen.add(p.resolve())
                found.append(p)
    return found


def check_tail_module_presence(root: Path = REPO_ROOT, require_all: bool = False) -> CheckOutcome:
    """Verify M1–M4 tail modules exist when `--require-artifacts` is set (else STAGED)."""
    missing = [rel for rel in TAIL_NEW_IMPL_FILES if not (root / rel).is_file()]
    present = [rel for rel in TAIL_NEW_IMPL_FILES if (root / rel).is_file()]
    if not missing:
        return CheckOutcome("tail_module_presence", "PASS", True, (), {"present": present, "missing": []})
    if not require_all:
        return CheckOutcome(
            "tail_module_presence",
            "STAGED",
            True,
            (),
            {"present": present, "missing": missing},
        )
    return CheckOutcome(
        "tail_module_presence",
        "FAIL",
        False,
        tuple(f"Missing required tail module `{rel}`" for rel in missing),
        {"present": present, "missing": missing},
    )


def check_ast_and_autograd_lint(paths: list[Path], root: Path = REPO_ROOT) -> CheckOutcome:
    """Enforce `ast_signature_and_length_linter.py --strict` and Rule-9 (`<= 10` saved tensors)."""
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
    """Audit tail `pure_quantum` files for `0` forbidden ops (incl. `tl.exp`) and Gate G1 anti-patterns."""
    src_paths = [p for p in paths if p.is_file() and not _is_test_or_verifier_file(p)]
    if not src_paths:
        return CheckOutcome("pure_quantum_static_g1", "STAGED", True, (), {"checked_files": []})
    checked: list[str] = []
    violations: list[str] = []
    for p in src_paths:
        rel = p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)
        checked.append(rel)
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except SyntaxError as exc:
            violations.append(f"{rel}:{exc.lineno}: SyntaxError: {exc.msg}")
            continue
        violations.extend(_scan_static_precision_and_op_purity(tree, rel))
    g1 = evaluate_gate_g1(
        ComplianceConfig(
            files=tuple(str(p) for p in src_paths),
            repo_root=str(root),
            skip_pytest=True,
            skip_runtime_g4=True,
        )
    )
    violations.extend(g1.violations)
    passed = len(violations) == 0
    return CheckOutcome(
        "pure_quantum_static_g1",
        "PASS" if passed else "FAIL",
        passed,
        tuple(violations),
        {"checked_files": checked, "g1_status": g1.status},
    )


def check_frozen_legacy_and_git_diff(paths: list[Path], root: Path = REPO_ROOT) -> CheckOutcome:
    """Verify Gate G2 frozen legacy immutability and clean `git diff --name-only` on tracked legacy files."""
    cfg = ComplianceConfig(files=tuple(str(p) for p in paths), repo_root=str(root))
    g2 = evaluate_gate_g2(cfg)
    violations = list(g2.violations)
    dirty_tracked: list[str] = []
    if (root / ".git").exists():
        proc = subprocess.run(["git", "diff", "--name-only"], cwd=root, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            dirty_tracked = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    allowed_shared = set(TAIL_SHARED_FILES)
    bad_dirty = [p for p in dirty_tracked if p not in allowed_shared]
    for p in bad_dirty:
        violations.append(f"`git diff --name-only` touched non-tail tracked file: {p}")
    passed = len(violations) == 0
    return CheckOutcome(
        "frozen_legacy_g2_git_diff",
        "PASS" if passed else "FAIL",
        passed,
        tuple(violations),
        {"g2_status": g2.status, "git_diff_tracked": dirty_tracked},
    )


def check_zero_cloud_tpu_compliance(
    py_paths: list[Path],
    artifact_paths: list[Path],
    root: Path = REPO_ROOT,
) -> CheckOutcome:
    """Verify zero cloud GPU or TPU imports/targets in tail code and artifacts."""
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
                violations.append(f"{ap.name}: forbidden cloud/TPU hardware marker `{bad}`")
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


def check_g5_g6_results_contract(res_path: Path, root: Path = REPO_ROOT) -> CheckOutcome:
    """Validate `StandardizedExperimentLogger` (`G5`), non-colliding `steps: list`, `num_steps`, and `G6`."""
    if not res_path.is_file():
        return CheckOutcome(f"g5_g6:{res_path.name}", "FAIL", False, (f"Missing {res_path}",), {})
    try:
        payload = json.loads(res_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return CheckOutcome(f"g5_g6:{res_path.name}", "FAIL", False, (f"Invalid JSON: {exc}",), {})

    violations: list[str] = []
    if not isinstance(payload.get("steps"), list):
        violations.append(f"`steps` must be list (G6 non-collision), got {type(payload.get('steps')).__name__}")
    if payload.get("num_steps") is None:
        violations.append("Missing scalar `num_steps` in results JSON")

    cfg = ComplianceConfig(files=(), results_json=str(res_path), require_results=True, skip_pytest=True, repo_root=str(root))
    g5 = evaluate_gate_g5(cfg)
    violations.extend(g5.violations)
    if not violations:
        g6 = evaluate_gate_g6(cfg, g5)
        violations.extend(g6.violations)
        g6_meta = dict(g6.details)
    else:
        g6_meta = {"skipped_due_to_g5_or_steps": True}

    passed = len(violations) == 0
    return CheckOutcome(
        f"g5_g6:{res_path.name}",
        "PASS" if passed else "FAIL",
        passed,
        tuple(violations),
        {"g5_status": g5.status, **g6_meta},
    )


def validate_five_bucket_calibration_dict(calib: Any, label: str) -> list[str]:
    """Verify exact 5-bucket calibration identity `sum(f_B * NLL_B) == val_ce` and `Top-5 - Top-1`."""
    if not isinstance(calib, dict):
        return [f"{label}: calibration payload must be dict"]
    violations: list[str] = []
    buckets = calib.get("buckets")
    if not isinstance(buckets, dict):
        return [f"{label}: missing `buckets` dict"]
    val_ce = float(calib.get("val_ce", -1.0))
    if not math.isfinite(val_ce) or val_ce < 0.0:
        violations.append(f"{label}: invalid `val_ce={val_ce}`")
    contrib_sum = 0.0
    freq_nll_sum = 0.0
    freq_sum = 0.0
    for b_name in CALIB_BUCKET_NAMES:
        b = buckets.get(b_name)
        if not isinstance(b, dict):
            violations.append(f"{label}: missing bucket `{b_name}`")
            continue
        f_b = float(b.get("freq", 0.0))
        c_nll = float(b.get("cond_nll", 0.0))
        c_ctr = float(b.get("ce_contrib", 0.0))
        contrib_sum += c_ctr
        freq_nll_sum += f_b * c_nll
        freq_sum += f_b
    if abs(contrib_sum - val_ce) > 1.0e-3:
        violations.append(f"{label}: sum(ce_contrib)={contrib_sum:.6f} != val_ce={val_ce:.6f}")
    if abs(freq_nll_sum - val_ce) > 2.0e-3:
        violations.append(f"{label}: sum(f_B*NLL_B)={freq_nll_sum:.6f} != val_ce={val_ce:.6f}")
    if abs(freq_sum - 1.0) > 1.0e-3:
        violations.append(f"{label}: sum(freq)={freq_sum:.6f} != 1.0")
    t1 = float(calib.get("top1_acc_pct", 0.0))
    t5 = float(calib.get("top5_recall_pct", 0.0))
    gap = float(calib.get("top5_minus_top1_pct", -999.0))
    if abs(gap - (t5 - t1)) > 2.0e-2:
        violations.append(f"{label}: top5_minus_top1_pct={gap:.4f} != {t5 - t1:.4f}")
    return violations


def _check_power_cap_250w(payload: dict[str, Any], name: str) -> list[str]:
    gpu_name = str(payload.get("gpu_name", ""))
    pwr = payload.get("gpu_power_limit_w")
    if gpu_name and "cpu" not in gpu_name.lower():
        if pwr is None or abs(float(pwr) - TAIL_REQUIRED_POWER_CAP_W) > TAIL_POWER_CAP_TOL_W:
            return [f"{name}: expected gpu_power_limit_w == {TAIL_REQUIRED_POWER_CAP_W}, got {pwr!r}"]
    return []


def validate_tail_stage1_results(res_path: Path, root: Path = REPO_ROOT) -> CheckOutcome:
    """Validate Stage 1 50-step tail gate artifact (`0` graph breaks, `IsoErr <= 5e-4`, `>= 27k tok/s`, `250W`)."""
    if not res_path.is_file():
        return CheckOutcome(f"tail_stage1:{res_path.name}", "FAIL", False, (f"Missing {res_path}",), {})
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    violations: list[str] = []
    if "steps" in payload or "run_state" in payload:
        violations.extend(check_g5_g6_results_contract(res_path, root=root).violations)
    violations.extend(_check_power_cap_250w(payload, res_path.name))
    if int(payload.get("total_graph_breaks", 0)) != 0:
        violations.append(f"Expected total_graph_breaks == 0, got {payload.get('total_graph_breaks')}")
    iso_err = payload.get("iso_err", payload.get("max_frob_err_post"))
    if iso_err is None or float(iso_err) > TAIL_MAX_ISO_ERR:
        violations.append(f"IsoErr {iso_err!r} exceeds {TAIL_MAX_ISO_ERR}")
    nan_steps = int(payload.get("nan_grad_steps", payload.get("nan_inf_grads", -1)))
    if nan_steps != 0:
        violations.append(f"Expected 0 NaN grad steps, got {nan_steps}")
    tps = float(payload.get("steady_tok_per_s", 0.0))
    if tps < TAIL_STAGE1_MIN_TOK_PER_S:
        violations.append(f"Throughput {tps:.1f} tok/s < {TAIL_STAGE1_MIN_TOK_PER_S}")
    s0_off = payload.get("step0_official_10m_ce")
    if s0_off is not None and float(s0_off) > TAIL_STEP0_MAX_CE:
        violations.append(f"Step-0 Off10M CE {s0_off} > {TAIL_STEP0_MAX_CE}")
    passed = len(violations) == 0
    return CheckOutcome(
        f"tail_stage1:{res_path.name}",
        "PASS" if passed else "FAIL",
        passed,
        tuple(violations),
        {"steady_tok_per_s": tps, "iso_err": iso_err, "gpu_power_limit_w": payload.get("gpu_power_limit_w")},
    )


def _check_effrank_and_tau(diag: dict[str, Any], violations: list[str]) -> None:
    inv_d = diag.get("layer_eff_ranks_inv")
    vn_d = diag.get("layer_eff_ranks_vn")
    if not isinstance(inv_d, dict) or not isinstance(vn_d, dict):
        violations.append("Missing `layer_eff_ranks_inv` or `layer_eff_ranks_vn` in diagnostics")
    else:
        for lname in EXPECTED_EFFRANK_LAYERS:
            if lname not in inv_d or not math.isfinite(float(inv_d[lname])):
                violations.append(f"Missing/non-finite `layer_eff_ranks_inv[{lname}]`")
            if lname not in vn_d or not math.isfinite(float(vn_d[lname])):
                violations.append(f"Missing/non-finite `layer_eff_ranks_vn[{lname}]`")
    if not isinstance(diag.get("tau_range") or diag.get("tau_beta_range"), dict):
        violations.append("Missing `tau_range` in diagnostics")


def _check_arm_specific_telemetry(payload: dict[str, Any], diag: dict[str, Any], violations: list[str]) -> None:
    variant = str(payload.get("variant", "")).lower()
    diff_t = payload.get("diffuse_telemetry") or diag.get("diffuse_telemetry")
    if "diffuse" in variant or isinstance(diff_t, dict):
        if not isinstance(diff_t, dict):
            violations.append("Arm A diffuse run missing `diffuse_telemetry`")
        else:
            l_min = float(diff_t.get("lambda_diff_min", -1.0))
            l_max = float(diff_t.get("lambda_diff_max", -1.0))
            v_min = float(diff_t.get("vac_proj_min", -1.0))
            if l_min < TAIL_LAMBDA_DIFF_MIN - 1e-6 or l_max > TAIL_LAMBDA_DIFF_MAX + 1e-6:
                violations.append(f"lambda_diff [{l_min}, {l_max}] out of [{TAIL_LAMBDA_DIFF_MIN}, {TAIL_LAMBDA_DIFF_MAX}]")
            if v_min < TAIL_VAC_PROJ_MIN - 1e-6:
                violations.append(f"vac_proj_min {v_min} < {TAIL_VAC_PROJ_MIN}")
    ng_t = payload.get("ngram_telemetry") or diag.get("ngram_telemetry")
    if bool(payload.get("use_tngram", False)) or "tngram" in variant or isinstance(ng_t, dict):
        if not isinstance(ng_t, dict) or not ng_t:
            violations.append("Arm B TN-gram run missing `ngram_telemetry`")


def validate_tail_run_results(res_path: Path, root: Path = REPO_ROOT) -> CheckOutcome:
    """Validate `50M` / `4,000s` tail `_results.json` (G5/G6, 250W cap, Step-0, 5-bucket calib, 3-group grad)."""
    g56 = check_g5_g6_results_contract(res_path, root=root)
    violations = list(g56.violations)
    if not res_path.is_file():
        return CheckOutcome(f"tail_run:{res_path.name}", "FAIL", False, tuple(violations), {})

    payload = json.loads(res_path.read_text(encoding="utf-8"))
    violations.extend(_check_power_cap_250w(payload, res_path.name))
    if payload.get("zero_data_peek_verified") is not True:
        violations.append("`zero_data_peek_verified` must be True")
    s0_off = payload.get("step0_official_10m_ce")
    if s0_off is None or float(s0_off) > TAIL_STEP0_MAX_CE:
        violations.append(f"`step0_official_10m_ce`={s0_off!r} must be <= {TAIL_STEP0_MAX_CE}")

    param_counts = payload.get("param_counts") if isinstance(payload.get("param_counts"), dict) else {}
    trunk_p = int(param_counts.get("active_trunk_params", 0))
    if not (TAIL_TRUNK_PARAMS_MIN <= trunk_p <= TAIL_TRUNK_PARAMS_MAX):
        violations.append(f"active_trunk_params={trunk_p} outside [{TAIL_TRUNK_PARAMS_MIN}, {TAIL_TRUNK_PARAMS_MAX}]")

    diag = payload.get("final_diagnostics") if isinstance(payload.get("final_diagnostics"), dict) else {}
    _check_effrank_and_tau(diag, violations)
    iso_err = diag.get("iso_err", payload.get("final_kraus_stiefel_err"))
    if iso_err is None or float(iso_err) > TAIL_MAX_ISO_ERR:
        violations.append(f"iso_err={iso_err!r} exceeds {TAIL_MAX_ISO_ERR}")

    if payload.get("official_10m_raw_val_ce") is None or payload.get("official_10m_ema_val_ce") is None:
        violations.append("Missing `official_10m_raw_val_ce` or `official_10m_ema_val_ce`")

    for cal_key in ("calibration_raw_rep64k", "calibration_ema_rep64k", "calibration_raw_shard0_1m", "calibration_ema_shard0_1m"):
        if cal_key not in payload:
            violations.append(f"Missing `{cal_key}` 5-bucket calibration block")
        else:
            violations.extend(validate_five_bucket_calibration_dict(payload[cal_key], cal_key))

    gb_hist = payload.get("grad_balance_history")
    if not isinstance(gb_hist, list) or not gb_hist:
        violations.append("Missing non-empty `grad_balance_history`")
    else:
        last_gb = gb_hist[-1]
        for req_k in ("grad_norm_backbone", "grad_norm_embed_readout", "grad_norm_ratio_er_over_bb"):
            if req_k not in last_gb:
                violations.append(f"grad_balance_history missing `{req_k}`")
        if bool(payload.get("use_tngram", False)) or "tngram" in str(payload.get("variant", "")).lower():
            if "grad_norm_ngram" not in last_gb or "grad_norm_ratio_ng_over_bb" not in last_gb:
                violations.append("TN-gram run missing `grad_norm_ngram` / `grad_norm_ratio_ng_over_bb`")

    _check_arm_specific_telemetry(payload, diag, violations)
    ema_ce = payload.get("official_10m_ema_val_ce")
    passed = len(violations) == 0
    return CheckOutcome(
        f"tail_run:{res_path.name}",
        "PASS" if passed else "FAIL",
        passed,
        tuple(violations),
        {
            "official_10m_ema_val_ce": ema_ce,
            "beats_50m_baseline": (float(ema_ce) < TAIL_LOCKED_50M_EMA_CE) if ema_ce is not None else None,
            "gpu_power_limit_w": payload.get("gpu_power_limit_w"),
            "steady_tok_per_s": payload.get("steady_tok_per_s"),
        },
    )


def arm_a_orthogonal_diffuse_oracle(
    psi_beam_ri: torch.Tensor,
    h_pre_re: torch.Tensor,
    h_pre_im: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract `|psi_sharp>` and orthogonal `|psi_diff>` from `(B, T, 2, 2*D)` complex beam bundle."""
    pf = psi_beam_ri.float()
    d_m = pf.size(-1) // 2
    pr, pi = pf[..., :d_m], pf[..., d_m:]
    n_h = h_pre_re.size(0)
    d_h = d_m // n_h
    h_norm = torch.rsqrt(h_pre_re.square().sum(-1, keepdim=True) + h_pre_im.square().sum(-1, keepdim=True) + 1e-7)
    hpr = (h_pre_re * h_norm).transpose(0, 1).view(1, 1, 2, n_h, 1)
    hpi = (h_pre_im * h_norm).transpose(0, 1).view(1, 1, 2, n_h, 1)
    # C^2 orthogonal complement: [-h1^*, h0^*]
    p_r = torch.stack((-hpr[:, :, 1], hpr[:, :, 0]), dim=2)
    p_i = torch.stack((hpi[:, :, 1], -hpi[:, :, 0]), dim=2)

    pr_h = pr.view(*pr.shape[:3], n_h, d_h)
    pi_h = pi.view(*pi.shape[:3], n_h, d_h)
    sr = (pr_h * hpr - pi_h * hpi).sum(dim=2).reshape(*pr.shape[:2], d_m)
    si = (pr_h * hpi + pi_h * hpr).sum(dim=2).reshape(*pr.shape[:2], d_m)
    dr = (pr_h * p_r - pi_h * p_i).sum(dim=2).reshape(*pr.shape[:2], d_m)
    di = (pr_h * p_i + pi_h * p_r).sum(dim=2).reshape(*pr.shape[:2], d_m)

    s_inv = torch.rsqrt(sr.square().sum(-1, keepdim=True) + si.square().sum(-1, keepdim=True) + 1e-7)
    sr, si = sr * s_inv, si * s_inv
    ov_r = (sr * dr + si * di).sum(dim=-1, keepdim=True)
    ov_i = (sr * di - si * dr).sum(dim=-1, keepdim=True)
    dr_o = dr - (ov_r * sr - ov_i * si)
    di_o = di - (ov_r * si + ov_i * sr)
    d_inv = torch.rsqrt(dr_o.square().sum(-1, keepdim=True) + di_o.square().sum(-1, keepdim=True) + 1e-7)
    return torch.cat((sr, si), dim=-1), torch.cat((dr_o * d_inv, di_o * d_inv), dim=-1)


def arm_b_tngram_oracle(
    idx: torch.Tensor,
    doc_ids: torch.Tensor,
    e0: torch.Tensor,
    e1: torch.Tensor,
    e2: torch.Tensor,
    a1: torch.Tensor,
    a2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact `<BOS>`-safe CP factorized 2-gram and 3-gram feature oracle `(B, T, R_ng)`."""
    bsz, seq_t = idx.shape
    z_idx = torch.zeros_like(idx)
    idx_m1 = torch.cat((z_idx[:, :1], idx[:, :-1]), dim=1) if seq_t > 1 else z_idx
    idx_m2 = torch.cat((z_idx[:, :2], idx[:, :-2]), dim=1) if seq_t > 2 else z_idx

    same1 = torch.zeros((bsz, seq_t), device=idx.device, dtype=torch.bool)
    if seq_t > 1:
        same1[:, 1:] = doc_ids[:, 1:] == doc_ids[:, :-1]
    same2 = torch.zeros((bsz, seq_t), device=idx.device, dtype=torch.bool)
    if seq_t > 2:
        same2[:, 2:] = doc_ids[:, 2:] == doc_ids[:, :-2]

    x0 = e0[idx].float()
    x1 = torch.where(same1.unsqueeze(-1), e1[idx_m1].float(), 0.0)
    x2 = torch.where(same2.unsqueeze(-1), e2[idx_m2].float(), 0.0)
    f2 = x0 * (x1 + a1.float().view(1, 1, -1))
    f3 = f2 * (x2 + a2.float().view(1, 1, -1))
    return f2, f3


def five_bucket_calibration_oracle(nll_tok: torch.Tensor, rank_tok: torch.Tensor) -> dict[str, Any]:
    """Reference 5-bucket CE decomposition matching `CALIB_BUCKET_SPECS`."""
    specs = (
        ("rank_1", 1, 1),
        ("ranks_2_5", 2, 5),
        ("ranks_6_50", 6, 50),
        ("ranks_51_1000", 51, 1000),
        ("ranks_gt_1000", 1001, 10_000_000),
    )
    n_tot = max(1, int(nll_tok.numel()))
    val_ce = float(nll_tok.float().sum().item()) / float(n_tot)
    buckets: dict[str, dict[str, float]] = {}
    cum = 0.0
    recalls: dict[str, float] = {}
    for b_name, lo, hi in specs:
        m = (rank_tok >= lo) & (rank_tok <= hi)
        cnt = int(m.sum().item())
        f_b = float(cnt) / float(n_tot)
        nll_sum = float(nll_tok[m].float().sum().item()) if cnt > 0 else 0.0
        cond_nll = (nll_sum / float(cnt)) if cnt > 0 else 0.0
        ce_contrib = nll_sum / float(n_tot)
        cum += f_b
        buckets[b_name] = {
            "count": float(cnt),
            "freq": round(f_b, 6),
            "freq_pct": round(100.0 * f_b, 4),
            "cond_nll": round(cond_nll, 6),
            "ce_contrib": round(ce_contrib, 6),
        }
        if hi == 1:
            recalls["top1"] = round(100.0 * cum, 4)
        elif hi == 5:
            recalls["top5"] = round(100.0 * cum, 4)
        elif hi == 50:
            recalls["top50"] = round(100.0 * cum, 4)
        elif hi == 1000:
            recalls["top1000"] = round(100.0 * cum, 4)
    t1, t5 = recalls.get("top1", 0.0), recalls.get("top5", 0.0)
    return {
        "val_ce": round(val_ce, 6),
        "top1_acc_pct": t1,
        "top5_recall_pct": t5,
        "top50_recall_pct": recalls.get("top50", 0.0),
        "top1000_recall_pct": recalls.get("top1000", 0.0),
        "top5_minus_top1_pct": round(t5 - t1, 4),
        "buckets": buckets,
    }


class _TailRule9DispatchMode(OpCountingDispatchMode):
    """`OpCountingDispatchMode` separating `.square()`/`rsqrt()` backward `pow`s from double-pass `pow`."""

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        schema_name = getattr(getattr(func, "_schema", None), "name", "")
        if "pow" in schema_name and len(args) >= 2 and isinstance(args[1], (int, float)):
            exp_val = float(args[1])
            if exp_val == 1.0:
                self.op_counts["aten.square_bwd"] = self.op_counts.get("aten.square_bwd", 0) + 1
                return func(*args, **(kwargs or {}))
            if exp_val == 3.0:
                self.op_counts["aten.pow3"] = self.op_counts.get("aten.pow3", 0) + 1
        return super().__torch_dispatch__(func, types, args, kwargs)


def _audit_diffuse_readout_rule9(ro: Any, x_b: torch.Tensor, tg: torch.Tensor) -> list[str]:
    with _TailRule9DispatchMode() as fwd_mode:
        loss = ro(x_b, tg)
    with _TailRule9DispatchMode() as bwd_mode:
        loss.backward()
    f_c, b_c = fwd_mode.op_counts, bwd_mode.op_counts
    rsqrt_allow = min(int(b_c.get("aten.pow3", 0)), int(f_c.get("aten.rsqrt", 0)))
    bwd_pow = max(0, int(b_c.get("aten.pow", 0)) - rsqrt_allow)
    pow_ratio = float(bwd_pow) / float(max(1, int(f_c.get("aten.pow", 0))))
    sq_ratio = float(int(b_c.get("aten.square", 0)) + int(b_c.get("aten.square_bwd", 0))) / float(
        max(1, int(f_c.get("aten.square", 0)))
    )
    fwd_mm = max(1, int(f_c.get("aten.mm", 0)) + int(f_c.get("aten.bmm", 0)) + int(f_c.get("aten.addmm", 0)))
    bwd_mm = (
        int(b_c.get("aten.mm", 0))
        + int(b_c.get("aten.bmm", 0))
        + int(b_c.get("aten.addmm", 0))
        + int(b_c.get("aten.addmm_", 0))
    )
    mm_ratio = float(bwd_mm) / float(fwd_mm)
    forbidden = [op for op in DEFAULT_FORBIDDEN_POLYNOMIAL_OPS if int(f_c.get(op, 0)) > 0 or int(b_c.get(op, 0)) > 0]
    if (
        pow_ratio > DEFAULT_MAX_BWD_TO_FWD_POW_RATIO
        or sq_ratio > DEFAULT_MAX_BWD_TO_FWD_POW_RATIO
        or mm_ratio > DEFAULT_MAX_BWD_TO_FWD_BMM_RATIO
        or forbidden
    ):
        return [
            f"Option26DiffuseHomodynePlusReadout failed Rule-9 audit: pow_ratio={pow_ratio:.3f}, "
            f"sq_ratio={sq_ratio:.3f}, mm_ratio={mm_ratio:.3f}, forbidden={forbidden}"
        ]
    return []


def _check_gpu_arm_a_and_m1(loaded: dict[str, Any], device: torch.device) -> list[str]:
    violations: list[str] = []
    dh_mod = loaded["qdlblocks.layers.option26_diffuse_homodyne"]
    opt_mod = loaded["qdlblocks.models.option26_tail_optimizer"]
    m_mod = loaded["qdlblocks.models.option26_highway_gpt"]
    ng_mod = loaded["qdlblocks.layers.option26_tngram"]
    cal_mod = loaded["qdlblocks.benchmarks.option26_calibration"]

    torch.manual_seed(2690)
    w_ref = torch.randn((50304, 1024), device=device, dtype=torch.float32)
    w_ref = (w_ref / w_ref.norm(dim=-1, keepdim=True)).to(torch.bfloat16)
    ro_cfg = dh_mod.Option26DiffuseHomodynePlusConfig(
        d_model=512, num_heads=8, rank=2, valid_vocab_size=50257, padded_vocab_size=50304, r_diff=32
    )
    ro = dh_mod.Option26DiffuseHomodynePlusReadout(ro_cfg, w_vocab_ref=w_ref).to(device)
    x_b = torch.randn((1, 16, 2, 1024), device=device, dtype=torch.bfloat16)
    x_b = (x_b / x_b.float().norm(dim=(-2, -1), keepdim=True)).to(torch.bfloat16).requires_grad_(True)
    tg = torch.randint(0, 50257, (1, 16), device=device, dtype=torch.long)

    violations.extend(_audit_diffuse_readout_rule9(ro, x_b, tg))
    loss_cuda = ro(x_b.detach(), tg)
    nll_sum, _, tot_tok = ro.evaluate_chunked_nll_and_top1(x_b.detach(), tg, chunk_size=16)
    nll_vec, _ = ro.compute_exact_nll_and_rank(x_b.detach(), tg.reshape(-1), chunk_size=16)
    eval_ce = nll_sum / max(1, tot_tok)
    exact_ce = float(nll_vec.mean().item())
    if abs(float(loss_cuda.item()) - exact_ce) > 1e-4 or abs(eval_ce - exact_ce) > TAIL_TRITON_PARITY_TOL:
        violations.append(f"Diffuse CE parity mismatch: fwd={float(loss_cuda.item()):.6f} eval={eval_ce:.6f} exact={exact_ce:.6f}")

    telem = ro.get_diffuse_telemetry()
    if float(telem.get("vac_proj_min", 0.0)) < TAIL_VAC_PROJ_MIN - 1e-6:
        violations.append(f"vac_proj_min {telem.get('vac_proj_min')} < {TAIL_VAC_PROJ_MIN}")
    if float(telem.get("u_diff_orth_err", 1.0)) > TAIL_STIEFEL_TOL:
        violations.append(f"u_diff_orth_err {telem.get('u_diff_orth_err')} > {TAIL_STIEFEL_TOL}")

    # Arm B TN-gram <BOS> isolation
    ng = ng_mod.Option26CollisionFreeTNGramMemory(vocab_size=50304, d_model=512).to(device)
    idx_ng = torch.randint(0, 50000, (1, 32), device=device, dtype=torch.long)
    doc_ng = torch.zeros((1, 32), device=device, dtype=torch.int32)
    doc_ng[:, 16:] = 1
    f_a = ng.compute_ngram_features(idx_ng, doc_ng)
    idx_alt = idx_ng.clone()
    idx_alt[:, :16] = torch.randint(0, 50000, (1, 16), device=device, dtype=torch.long)
    f_b = ng.compute_ngram_features(idx_alt, doc_ng)
    if float((f_a[:, 16:] - f_b[:, 16:]).abs().max().item()) > 1e-6:
        violations.append("TN-gram leaked across <BOS> doc_ids boundary on GPU")

    # Combined K=64 + Arm A + Arm B + 3-group clip + EMA + StrictQuantumDispatchMode + 0 graph breaks
    cfg = m_mod.Option26HighwayConfig(
        frame_k=64, readout_type="diffuse_homodyne_plus", use_tngram=True, mode="pure_quantum", attn_ramp_power=3
    )
    model = m_mod.Option26HighwayGPT(cfg).to(device)
    opt = opt_mod.Option26TailRiemannianOptimizer(model, opt_mod.Option26TailOptimizerConfig())
    ema = opt_mod.Option26TailManifoldEma(horizon_tokens=16_777_216, update_every_tokens=128)
    idx = torch.randint(0, 50000, (1, 64), device=device, dtype=torch.long)
    idx[:, 0] = cfg.bos_token_id
    with StrictQuantumDispatchMode() as mode:
        loss, _ = model.forward_loss(idx, idx)
        loss.backward()
    if mode.complex_alloc_ops or mode.forbidden_hits():
        violations.append(f"StrictQuantumDispatchMode violation: {mode.complex_alloc_ops} {mode.forbidden_hits()}")
    opt.step(lr_mult=1.0)
    ema.maybe_update(model, 64)
    cal = cal_mod.evaluate_option26_calibration_rep64k(model, eval_pack=(idx.cpu(), idx.cpu()), batch_size=1)
    violations.extend(validate_five_bucket_calibration_dict(cal, "gpu_combined_calib"))

    x_blk = torch.randn((1, 64, 2, 1024), device=device, dtype=torch.bfloat16)
    x_blk = (x_blk / x_blk.float().norm(dim=(-2, -1), keepdim=True)).to(torch.bfloat16)
    doc_blk = torch.zeros((1, 64), device=device, dtype=torch.int32)
    for b_idx in (0, 3):
        exp_out = torch._dynamo.explain(model.blocks[b_idx])(x_blk, doc_blk)
        if int(getattr(exp_out, "graph_break_count", 0)) != 0:
            violations.append(f"block {b_idx} graph_break_count={getattr(exp_out, 'graph_break_count', -1)}")
    ema.close()
    return violations


def run_gpu_tail_e2e_suite(require_modules: bool = False) -> CheckOutcome:
    """Execute Tier 1–3 GPU opaque-box checks on implemented tail modules."""
    if not torch.cuda.is_available():
        return CheckOutcome("gpu_tail_e2e_suite", "FAIL", False, ("CUDA not available for --run-gpu",), {})
    req_mods = (
        "qdlblocks.models.option26_tail_optimizer",
        "qdlblocks.kernels.option26_s2_diffuse_triton",
        "qdlblocks.layers.option26_diffuse_homodyne",
        "qdlblocks.layers.option26_tngram",
        "qdlblocks.models.option26_highway_gpt",
        "qdlblocks.benchmarks.option26_calibration",
    )
    loaded: dict[str, Any] = {}
    missing: list[str] = []
    for mod_name in req_mods:
        try:
            loaded[mod_name] = importlib.import_module(mod_name)
        except ImportError:
            missing.append(mod_name)
    if missing:
        status = "FAIL" if require_modules else "STAGED"
        return CheckOutcome(
            "gpu_tail_e2e_suite",
            status,
            not require_modules,
            tuple(f"Missing tail module `{m}`" for m in missing) if require_modules else (),
            {"missing": missing},
        )
    violations = _check_gpu_arm_a_and_m1(loaded, torch.device("cuda"))
    passed = len(violations) == 0
    return CheckOutcome("gpu_tail_e2e_suite", "PASS" if passed else "FAIL", passed, tuple(violations), {})


def run_verify(
    *,
    files: list[str],
    results: list[str],
    stage1_results: list[str],
    require_artifacts: bool = False,
    run_gpu: bool = False,
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Execute Option 2.6 tail static, compliance, artifact, and optional GPU E2E checks."""
    py_paths = [_resolve_path(f, root) for f in files] if files else discover_tail_python_files(root)
    res_paths = [_resolve_path(p, root) for p in results]
    s1_paths = [_resolve_path(p, root) for p in stage1_results]
    all_art = [*res_paths, *s1_paths]

    outcomes: list[CheckOutcome] = [
        check_tail_module_presence(root=root, require_all=require_artifacts),
        check_ast_and_autograd_lint(py_paths, root=root),
        check_pure_quantum_static_files(py_paths, root=root),
        check_frozen_legacy_and_git_diff(py_paths, root=root),
        check_zero_cloud_tpu_compliance(py_paths, all_art, root=root),
    ]
    for p in s1_paths:
        outcomes.append(validate_tail_stage1_results(p, root=root))
    for p in res_paths:
        outcomes.append(validate_tail_run_results(p, root=root))
    if require_artifacts and not all_art:
        outcomes.append(
            CheckOutcome(
                "artifacts_required",
                "FAIL",
                False,
                ("`--require-artifacts` passed but no `--results` or `--stage1-results` artifacts supplied",),
                {},
            )
        )
    if run_gpu:
        outcomes.append(run_gpu_tail_e2e_suite(require_modules=require_artifacts))

    overall_pass = all(o.passed for o in outcomes)
    return {"overall_pass": overall_pass, "run_gpu": run_gpu, "outcomes": [asdict(o) for o in outcomes]}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Option 2.6 Tail Ablation & Race E2E Verifier.")
    p.add_argument("--verify", action="store_true", help="Run CPU static, compliance, and artifact checks.")
    p.add_argument("--run-gpu", action="store_true", help="Run GPU opaque-box tail checks (post-M1/M2/M3).")
    p.add_argument("--require-artifacts", action="store_true", help="Strictly require all tail modules and results JSONs.")
    p.add_argument("--results", nargs="*", default=[], help="50M or 4,000s `_results.json` artifact paths.")
    p.add_argument("--stage1-results", nargs="*", default=[], help="Stage 1 50-step JSON artifact paths.")
    p.add_argument("--files", nargs="*", default=[], help="Override target Python files.")
    p.add_argument("--json-out", type=str, default="", help="Optional path to save JSON report.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    report = run_verify(
        files=list(ns.files),
        results=list(ns.results),
        stage1_results=list(ns.stage1_results),
        require_artifacts=bool(ns.require_artifacts),
        run_gpu=bool(ns.run_gpu),
    )
    print(f"\n### Option 2.6 Tail E2E Verification: {'PASS' if report['overall_pass'] else 'FAIL'}")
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
