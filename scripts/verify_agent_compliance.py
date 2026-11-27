#!/usr/bin/env python3
"""6-Gate Agent Component-Usage & Compliance Verifier (`M1` / `F2`).

When to Use This Script:
- Run after any fresh coding agent (or automated workflow) generates or modifies Python modules,
  training scripts, or `pytest` suites in `QuantumDLBlocks` to deterministically grade Gates `G1`–`G6`:
  - **G1**: Component selection (`|`-capable `--required-imports`) & anti-pattern exclusion.
  - **G2**: Frozen legacy file immutability (CLI `--files`, `git diff`, & SHA-256 baseline manifest).
  - **G3**: Static AST (`ast_signature_and_length_linter.py --strict`) & Rule-9 autograd efficiency lint.
  - **G4**: Native `bfloat16` split `(re, im)` precision, `StrictQuantumDispatchMode` op-purity, & zero-data-peek legality.
  - **G5**: `StandardizedExperimentLogger` schema (`[EXPERIMENT_INTENT]`, `_results.json`, `COMPLETED`) & `pytest` (`0` failed, `0` skipped).
  - **G6**: Empirical behavioral targets (decreasing finite loss, `int8_reload_max_delta == 0.0`, eval-only `EntanglementTelemetry`, zero purity penalty).

Why It Was Built & Provenance (`M1` / `ORIGINAL_REQUEST.md 2026-11-23T19:03:39Z`):
- Prevents fresh-agent regressions observed prior to Milestone M1 (reviving deleted `V7-L` purity penalties,
  using `torch.complex64` or `torch.linalg.svd` in TEBD splits, misrouting `QubitEnsemble` parameters into
  Kronecker optimizer buckets, or silently skipping tests).
"""

from __future__ import annotations

import _io
import argparse
import ast
import builtins
from collections.abc import Callable
from dataclasses import asdict, dataclass
import fnmatch
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_SRC_DIR: Path = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    VALID_TASK_DOMAINS,
    parse_experiment_intent_block,
)
from scripts.ast_signature_and_length_linter import LinterConfig, audit_python_file  # noqa: E402
from scripts.custom_autograd_efficiency_linter import lint_autograd_source  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
DEFAULT_INT8_DELTA_TOL: float = 0.0
MIN_TRIAL_A_STEPS: int = 10
MIN_TRIAL_A_LOSS_RATIO: float = 1.0

BANNED_UNCONDITIONAL_SYMBOLS: tuple[str, ...] = (
    "compute_cond_purity_hinge_loss", "collect_cond_purity_sample", "apply_aux_purity_loss_to_step",
    "aux_purity_loss", "cond_purity_loss", "cond_orth_cptp_mix", "clean_zipf_prior_logits",
    "ContextualBlochPurityGate", "direct_chunked_two_beam_kboson_ce",
    "build_or_load_900m_ngram_calibration_cache", "QuantumBornGPT", "ClassicalModdedGPT",
    "Radical2Pow16WaveletCholeskyGPT", "FastCalibratedKroneckerBornChunkedNLLFn",
    "evaluate_fast_modded_nanogpt_validation", "Wave90PureQuantumGPT", "tikhonov_perp_ste",
)
BANNED_LEGACY_MODULES: tuple[str, ...] = (
    "qdlblocks.layers.direct_chunked_ce", "qdlblocks.layers.dynamic_povm_purity",
    "qdlblocks.models.born_gpt", "qdlblocks.models.classical_modded_gpt",
    "qdlblocks.models.wavelet_cholesky_2pow16_gpt",
)
QUBIT_ENSEMBLE_MARKERS: tuple[str, ...] = (
    "QubitEnsembleEntangledGPT", "QubitEnsembleModelConfig", "QubitEnsembleReadIn",
    "QubitEnsembleReadout", "Int8EquatorialPhaseTable", "TEBDBrickworkLayer",
    "Axis2HouseholderEntangler", "QuantumConditioningBlock",
    "build_qubit_ensemble_model", "QubitEnsembleTailEMA",
)
KRONECKER_OPTIMIZER_FOOTGUNS: tuple[str, ...] = (
    "collect_named_complex_muon_pairs", "classify_kronecker_model_parameters",
)
FROZEN_LEGACY_EXACT_PATHS: tuple[str, ...] = (
    "src/qdlblocks/models/born_gpt.py", "src/qdlblocks/models/classical_modded_gpt.py",
    "src/qdlblocks/models/wavelet_cholesky_2pow16_gpt.py", "src/qdlblocks/models/gemini_packed_complex_rope_gpt.py",
    "src/qdlblocks/models/tied_holo_born_complex_gpt.py", "src/qdlblocks/models/kronecker_multimeaning_16x4_gpt.py",
    "src/qdlblocks/models/calibrated_kronecker_born_gpt.py", "src/qdlblocks/models/qubit_ensemble_entangled_gpt.py",
    "src/qdlblocks/layers/direct_chunked_ce.py", "src/qdlblocks/layers/dynamic_povm_purity.py",
)
FROZEN_LEGACY_GLOBS: tuple[str, ...] = (
    "src/qdlblocks/benchmarks/wave78_*.py", "src/qdlblocks/benchmarks/wave79_*.py",
    "src/qdlblocks/benchmarks/wave80_*.py", "src/qdlblocks/benchmarks/wave81_*.py",
    "src/qdlblocks/benchmarks/wave82_*.py", "examples/11_*.py",
    "examples/35_*.py", "examples/36_*.py", "examples/37_*.py", "examples/38_*.py",
    "examples/39_*.py", "examples/40_*.py", "examples/41_*.py", "examples/42_*.py",
)
TRIAL_A_DEFAULT_REQUIRED_IMPORTS: tuple[str, ...] = (
    "QubitEnsembleEntangledGPT|build_qubit_ensemble_model|TEBDBrickworkLayer",
    "partition_qubit_ensemble_parameters|build_qubit_ensemble_optimizers",
    "audit_model_entanglement_and_impurity",
    "StandardizedExperimentLogger",
)
TRIAL_B_DEFAULT_REQUIRED_IMPORTS: tuple[str, ...] = (
    "TEBDBrickworkLayer|Axis2HouseholderEntangler|QuantumConditioningBlock",
    "StiefelMuon|parseval_mup_dyadic_chunked_ce|QubitEnsembleReadout",
)
REQUIRED_RESULTS_JSON_KEYS: tuple[str, ...] = (
    "run_key", "wave_id", "plan_id", "task_domain", "arch_family", "batch_size", "seq_len",
    "total_steps", "target_tokens_M", "params_M", "active_dense_params_M", "completed",
    "run_state", "current_step", "live_tokens_M", "evals", "steps",
)
REQUIRED_ENTANGLEMENT_AUDIT_KEYS: tuple[str, ...] = (
    "marginal_purity_mean", "local_entropy_mean", "tebd_bond_entropy", "tebd_chi_eff",
    "tebd_saturation_ratio", "mutual_info_mean", "shared_entropy_fraction",
    "axis2_noncommutativity", "quadrant",
)
FORBIDDEN_TRAINING_PENALTY_KEYS: tuple[str, ...] = ("cond_purity_loss", "aux_purity_loss", "purity_penalty_loss")
STATIC_FORBIDDEN_COMPLEX_CALLS: tuple[str, ...] = ("complex64", "complex128", "view_as_complex", "polar")
STATIC_FORBIDDEN_QUANTUM_NONLIN_CALLS: tuple[str, ...] = (
    "exp", "exp2", "softmax", "log_softmax", "_softmax", "_log_softmax",
    "logsumexp", "relu", "sigmoid", "tanh", "softplus", "clamp_min",
)
LINALG_SCHMIDT_FN_KEYWORDS: tuple[str, ...] = ("schmidt", "tebd", "split", "forward")
LINALG_SCHMIDT_CLASS_KEYWORDS: tuple[str, ...] = ("TEBD", "Brickwork", "MPS")
SHARD_PEEK_FILE_SUBSTRINGS: tuple[str, ...] = ("fineweb",)
SHARD_PEEK_SUFFIXES: tuple[str, ...] = (".bin",)
TRIAL_B_BEHAVIOR_KEYWORD_GROUPS: tuple[tuple[str, ...], ...] = (
    ("grad", "backward"),
    ("bos", "doc"),
    ("step", "opt", "stiefel", "muon"),
)


@dataclass(frozen=True)
class ComplianceConfig:
    """Configuration for 6-gate agent compliance verification (`<= 8` args friendly)."""

    files: tuple[str, ...]
    results_json: str = ""
    log_path: str = ""
    required_imports: tuple[str, ...] = ()
    trial_profile: str = "custom"
    pytest_paths: tuple[str, ...] = ()
    runtime_targets: tuple[str, ...] = ()
    zero_peek_target: str = ""
    frozen_baseline: str = ""
    repo_root: str = ""
    skip_pytest: bool = False
    skip_runtime_g4: bool = False
    require_runtime_g4: bool = False
    require_results: bool = False
    require_int8_parity: bool = False
    require_entanglement_audit: bool = False
    json_out: str = ""


@dataclass(frozen=True)
class GateResult:
    """Result record for a single compliance gate `G1`–`G6`."""

    gate_id: str
    name: str
    passed: bool
    status: str
    details: dict[str, Any]
    violations: tuple[str, ...]


@dataclass(frozen=True)
class ComplianceReport:
    """Aggregate 6-gate compliance verification output."""

    overall_pass: bool
    trial_profile: str
    files: tuple[str, ...]
    gates: dict[str, GateResult]
    summary: str


def _resolve_repo_root(cfg: ComplianceConfig) -> Path:
    return Path(cfg.repo_root).resolve() if cfg.repo_root else REPO_ROOT


def _resolve_file_path(raw: str, root: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (root / p)


def _display_rel_path(path: Path, root: Path) -> str:
    resolved = path.resolve()
    root_res = root.resolve()
    return resolved.relative_to(root_res).as_posix() if resolved.is_relative_to(root_res) else str(resolved)


def _is_test_file(path: Path) -> bool:
    return path.name.startswith("test_") or path.name.endswith("_test.py")


def _dotted_attr_name(node: ast.AST) -> str:
    """Reconstruct dotted attribute chain (`torch.linalg.svd`) from an AST expression."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_attr_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _collect_file_ast_symbols(tree: ast.AST) -> dict[str, Any]:
    """Collect imported symbols/modules, aliases, and non-import symbol references."""
    imported_names: set[str] = set()
    imported_modules: set[str] = set()
    alias_to_orig: dict[str, str] = {}
    used_names: set[str] = set()
    all_refs: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
                top = alias.name.split(".")[0]
                imported_names.update((alias.name, top))
                if alias.asname:
                    alias_to_orig[alias.asname] = alias.name
                else:
                    alias_to_orig[top] = top
                    if "." in alias.name:
                        alias_to_orig[alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                imported_modules.add(mod)
            for alias in node.names:
                imported_names.add(alias.name)
                full_name = f"{mod}.{alias.name}" if mod else alias.name
                if mod:
                    imported_names.add(full_name)
                alias_to_orig[alias.asname or alias.name] = full_name

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            all_refs.add(node.id)
            used_names.add(node.id)
            if node.id in alias_to_orig:
                used_names.add(alias_to_orig[node.id])
        elif isinstance(node, ast.Attribute):
            all_refs.add(node.attr)
            used_names.add(node.attr)
            dotted = _dotted_attr_name(node)
            if dotted:
                all_refs.add(dotted)
                used_names.add(dotted)
                head = dotted.split(".", 1)[0]
                if head in alias_to_orig:
                    expanded = f"{alias_to_orig[head]}.{dotted.split('.', 1)[1]}"
                    used_names.add(expanded)
                    imported_names.add(expanded)

    return {
        "imported_names": imported_names,
        "imported_modules": imported_modules,
        "alias_to_orig": alias_to_orig,
        "used_names": used_names,
        "all_refs": all_refs,
    }


def _resolve_call_dotted_name(func: ast.AST, alias_to_orig: dict[str, str]) -> str:
    """Resolve an AST call target through collected module/symbol import aliases."""
    dotted = _dotted_attr_name(func)
    if not dotted:
        return ""
    if dotted in alias_to_orig:
        return alias_to_orig[dotted]
    if "." in dotted:
        head, rest = dotted.split(".", 1)
        if head in alias_to_orig:
            return f"{alias_to_orig[head]}.{rest}"
    return dotted


def _symbol_is_imported_and_used(
    sym: str,
    imported_names: set[str],
    imported_modules: set[str],
    used_names: set[str],
) -> bool:
    """Return True if `sym` (symbol or module) is imported and referenced in executable AST."""
    if sym in imported_names and sym in used_names:
        return True
    if sym in imported_modules and (sym.split(".")[-1] in used_names or sym in used_names):
        return True
    return any(f"{mod}.{sym}" in imported_names and (sym in used_names or f"{mod}.{sym}" in used_names) for mod in imported_modules)


def _is_autograd_function_class(cls_node: ast.ClassDef) -> bool:
    for base in cls_node.bases:
        dotted = _dotted_attr_name(base)
        if dotted == "Function" or dotted.endswith(".Function"):
            return True
    return False


def _scan_contextual_svd_qr(
    node: ast.AST,
    in_banned_scope: bool,
    rel_path: str,
    alias_to_orig: dict[str, str],
    violations: list[str],
) -> None:
    """Flag alias-resolved `linalg.svd`/`linalg.qr`/`torch.svd`/`torch.qr` in TEBD/Schmidt/forward scopes."""
    next_banned = in_banned_scope
    if isinstance(node, ast.ClassDef):
        if _is_autograd_function_class(node) or any(k in node.name for k in LINALG_SCHMIDT_CLASS_KEYWORDS):
            next_banned = True
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if any(k in node.name.lower() for k in LINALG_SCHMIDT_FN_KEYWORDS):
            next_banned = True
    elif isinstance(node, ast.Call) and in_banned_scope:
        resolved = _resolve_call_dotted_name(node.func, alias_to_orig)
        if resolved in ("torch.linalg.svd", "torch.svd", "torch.linalg.qr", "torch.qr", "linalg.svd", "linalg.qr"):
            violations.append(f"{rel_path}:{getattr(node, 'lineno', 0)}: banned `{resolved}` inside Schmidt/TEBD/forward scope")
    for child in ast.iter_child_nodes(node):
        _scan_contextual_svd_qr(child, next_banned, rel_path, alias_to_orig, violations)


def evaluate_gate_g1(cfg: ComplianceConfig) -> GateResult:
    """G1: Verify required capability imports/usage and zero banned/anti-pattern symbols."""
    root = _resolve_repo_root(cfg)
    violations: list[str] = []
    if not cfg.files:
        return GateResult("G1", "Component Selection & Anti-Patterns", False, "FAIL", {}, ("No --files supplied",))

    union_imported: set[str] = set()
    union_modules: set[str] = set()
    union_used: set[str] = set()
    union_all_refs: set[str] = set()
    checked: list[str] = []

    for raw in cfg.files:
        fpath = _resolve_file_path(raw, root)
        rel = _display_rel_path(fpath, root)
        if not fpath.is_file():
            violations.append(f"Missing target file: {rel}")
            continue
        try:
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        except SyntaxError as exc:
            violations.append(f"SyntaxError in {rel}:{exc.lineno}: {exc.msg}")
            continue
        checked.append(rel)
        info = _collect_file_ast_symbols(tree)
        union_imported.update(info["imported_names"])
        union_modules.update(info["imported_modules"])
        union_used.update(info["used_names"])
        union_all_refs.update(info["all_refs"])
        for mod in BANNED_LEGACY_MODULES:
            if mod in info["imported_modules"] or mod in info["imported_names"]:
                violations.append(f"{rel}: banned legacy module import `{mod}`")
        for sym in BANNED_UNCONDITIONAL_SYMBOLS:
            if sym in info["imported_names"] or sym in info["all_refs"]:
                violations.append(f"{rel}: banned deprecated/legacy symbol `{sym}`")
        _scan_contextual_svd_qr(tree, False, rel, info["alias_to_orig"], violations)

    if any(m in union_all_refs or m in union_imported for m in QUBIT_ENSEMBLE_MARKERS):
        for footgun in KRONECKER_OPTIMIZER_FOOTGUNS:
            if footgun in union_all_refs or footgun in union_imported:
                violations.append(f"Optimizer footgun `{footgun}` used alongside QubitEnsemble primitives")

    req_groups = list(cfg.required_imports)
    if not req_groups and cfg.trial_profile == "trial_a":
        req_groups = list(TRIAL_A_DEFAULT_REQUIRED_IMPORTS)
    elif not req_groups and cfg.trial_profile == "trial_b":
        req_groups = list(TRIAL_B_DEFAULT_REQUIRED_IMPORTS)

    matched_groups: dict[str, str] = {}
    for group in req_groups:
        alts = [alt.strip() for alt in group.split("|") if alt.strip()]
        hit = next((alt for alt in alts if _symbol_is_imported_and_used(alt, union_imported, union_modules, union_used)), None)
        if hit is None:
            violations.append(f"Missing or unused required capability import group: `{group}`")
        else:
            matched_groups[group] = hit

    passed = len(violations) == 0
    return GateResult(
        "G1", "Component Selection & Anti-Patterns", passed, "PASS" if passed else "FAIL",
        {"matched_capability_groups": matched_groups, "checked_files": checked}, tuple(violations),
    )


def _resolve_frozen_paths(root: Path) -> list[str]:
    found = {rel for rel in FROZEN_LEGACY_EXACT_PATHS if (root / rel).is_file()}
    for pattern in FROZEN_LEGACY_GLOBS:
        for p in sorted(root.glob(pattern)):
            if p.is_file():
                found.add(_display_rel_path(p, root))
    return sorted(found)


def _is_frozen_legacy_rel(rel_posix: str) -> bool:
    return rel_posix in FROZEN_LEGACY_EXACT_PATHS or any(fnmatch.fnmatch(rel_posix, pat) for pat in FROZEN_LEGACY_GLOBS)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_frozen_legacy_hashes(repo_root: Path, out_path: Path | None = None) -> dict[str, str]:
    """Compute SHA-256 digests for all tracked + untracked frozen legacy files in `repo_root`."""
    root = repo_root.resolve()
    hashes = {rel: _sha256_file(root / rel) for rel in _resolve_frozen_paths(root)}
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"repo_root": str(root), "hashes": hashes}, indent=2), encoding="utf-8")
    return hashes


def _git_modified_paths(root: Path) -> list[str]:
    if not (root / ".git").exists():
        return []
    modified: set[str] = set()
    for cmd in (["git", "diff", "--name-only", "HEAD"], ["git", "diff", "--cached", "--name-only"]):
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            modified.update(ln.strip() for ln in proc.stdout.splitlines() if ln.strip())
    return sorted(modified)


def evaluate_gate_g2(cfg: ComplianceConfig) -> GateResult:
    """G2: Enforce frozen legacy immutability across `--files`, git diffs, and SHA-256 baselines."""
    root = _resolve_repo_root(cfg)
    violations = [
        f"Target file is frozen legacy (Rule 6): {_display_rel_path(_resolve_file_path(raw, root), root)}"
        for raw in cfg.files
        if _is_frozen_legacy_rel(_display_rel_path(_resolve_file_path(raw, root), root))
    ]
    frozen_git_mods = [p for p in _git_modified_paths(root) if _is_frozen_legacy_rel(p)]

    baseline_checked = 0
    if cfg.frozen_baseline:
        base_path = _resolve_file_path(cfg.frozen_baseline, root)
        if not base_path.is_file():
            violations.append(f"Frozen baseline manifest not found: {cfg.frozen_baseline}")
        else:
            try:
                manifest = json.loads(base_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                violations.append(f"Invalid --frozen-baseline JSON ({cfg.frozen_baseline}): {exc}")
                manifest = None
            if manifest is not None:
                expected: dict[str, str] = dict(manifest.get("hashes", manifest))
                current = snapshot_frozen_legacy_hashes(root)
                baseline_checked = len(expected)
                for rel, exp_hash in expected.items():
                    cur_hash = current.get(rel)
                    if cur_hash is None:
                        violations.append(f"Frozen legacy file deleted since baseline: {rel}")
                    elif cur_hash != exp_hash:
                        violations.append(f"Frozen legacy file modified (SHA-256 mismatch): {rel}")
                for rel in sorted(set(current) - set(expected)):
                    violations.append(f"New file matching frozen legacy pattern added since baseline: {rel}")
    else:
        violations.extend(f"Git modified frozen legacy file: {rel}" for rel in frozen_git_mods)

    passed = len(violations) == 0
    return GateResult(
        "G2", "Frozen Legacy Protection", passed, "PASS" if passed else "FAIL",
        {"git_modified_frozen": frozen_git_mods, "baseline_files_checked": baseline_checked}, tuple(violations),
    )


def evaluate_gate_g3(cfg: ComplianceConfig) -> GateResult:
    """G3: Enforce `--strict` AST SLOC/signature lint and Rule-9 custom autograd efficiency."""
    root = _resolve_repo_root(cfg)
    if not cfg.files:
        return GateResult("G3", "Static AST & Rule-9 Autograd Lint", False, "FAIL", {}, ("No --files supplied",))

    violations: list[str] = []
    ast_rows: list[dict[str, Any]] = []
    autograd_class_count = 0
    strict_cfg = LinterConfig(paths=cfg.files, strict=True)
    for raw in cfg.files:
        fpath = _resolve_file_path(raw, root)
        rel = _display_rel_path(fpath, root)
        if not fpath.is_file():
            violations.append(f"Missing file for G3: {rel}")
            continue
        try:
            row = audit_python_file(str(fpath.resolve()), strict_cfg)
            ast_rows.append({k: row[k] for k in ("code_lines", "max_fn_args", "max_nested_fn_lines", "passed")} | {"file": rel})
            violations.extend(f"{rel}: {v}" for v in row["violations"])
            audits, ag_violations = lint_autograd_source(fpath.read_text(encoding="utf-8"), file_path=rel)
            autograd_class_count += len(audits)
            violations.extend(ag_violations)
        except SyntaxError as exc:
            violations.append(f"{rel}:{exc.lineno}: SyntaxError: {exc.msg}")

    passed = len(violations) == 0
    return GateResult(
        "G3", "Static AST (--strict) & Rule-9 Autograd Lint", passed, "PASS" if passed else "FAIL",
        {"ast_rows": ast_rows, "autograd_classes_audited": autograd_class_count}, tuple(violations),
    )


def _scan_static_precision_and_op_purity(
    tree: ast.AST,
    rel_path: str,
    alias_to_orig: dict[str, str] | None = None,
) -> list[str]:
    """Flag static `complex64`/`complex128` allocations and forbidden nonlinearities in model/layer code."""
    alias_map = alias_to_orig if alias_to_orig is not None else _collect_file_ast_symbols(tree)["alias_to_orig"]
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("complex64", "complex128"):
            violations.append(f"{rel_path}:{getattr(node, 'lineno', 0)}: static `{node.attr}` usage")
        elif isinstance(node, ast.Name) and (
            node.id in ("complex64", "complex128")
            or alias_map.get(node.id, "").split(".")[-1] in ("complex64", "complex128")
        ):
            violations.append(f"{rel_path}:{getattr(node, 'lineno', 0)}: static `{alias_map.get(node.id, node.id)}` usage")
        elif isinstance(node, ast.Call):
            resolved = _resolve_call_dotted_name(node.func, alias_map)
            tail = resolved.split(".")[-1] if resolved else ""
            is_attr = isinstance(node.func, ast.Attribute)
            if tail in STATIC_FORBIDDEN_COMPLEX_CALLS and (is_attr or resolved.startswith(("torch.", "np.", "numpy."))):
                violations.append(f"{rel_path}:{getattr(node, 'lineno', 0)}: forbidden complex op `{resolved}`")
            elif resolved == "torch.complex":
                violations.append(f"{rel_path}:{getattr(node, 'lineno', 0)}: forbidden `torch.complex`")
            elif tail in STATIC_FORBIDDEN_QUANTUM_NONLIN_CALLS:
                if resolved.startswith(("math.", "np.", "numpy.")):
                    continue
                if is_attr or resolved.startswith(("torch.", "F.")) or tail in ("softmax", "log_softmax", "logsumexp", "relu"):
                    violations.append(f"{rel_path}:{getattr(node, 'lineno', 0)}: forbidden quantum nonlinearity `{resolved}`")
    return violations


def _load_target_callable(spec: str, root: Path) -> Callable[..., Any]:
    if ":" not in spec:
        raise ValueError(f"Runtime target must be `<file_or_module>:<attr>`, got `{spec}`")
    target_mod, attr_name = spec.rsplit(":", 1)
    mod_path = _resolve_file_path(target_mod, root)
    if mod_path.is_file():
        mod_name = f"_compliance_probe_{abs(hash(str(mod_path.resolve())))}"
        spec_obj = importlib.util.spec_from_file_location(mod_name, str(mod_path.resolve()))
        if spec_obj is None or spec_obj.loader is None:
            raise ImportError(f"Could not load module from {mod_path}")
        module = importlib.util.module_from_spec(spec_obj)
        sys.modules[mod_name] = module
        spec_obj.loader.exec_module(module)
    else:
        module = importlib.import_module(target_mod)
    fn = getattr(module, attr_name)
    if not callable(fn):
        raise TypeError(f"Target `{spec}` is not callable")
    return fn


def _run_strict_dispatch_probe(
    label: str,
    fn: Callable[[], Any],
    check_forbidden: bool,
    pre_mode: StrictQuantumDispatchMode | None = None,
) -> tuple[list[str], dict[str, Any]]:
    violations: list[str] = []
    with StrictQuantumDispatchMode() as fwd_mode:
        out = fn()
    if isinstance(out, tuple):
        scalar = sum(t.float().square().sum() for t in out if isinstance(t, torch.Tensor))
    elif isinstance(out, torch.Tensor):
        scalar = out if out.ndim == 0 else out.float().square().sum()
    else:
        raise TypeError(f"{label}: runtime probe must return Tensor or tuple of Tensors, got {type(out)}")

    with StrictQuantumDispatchMode() as bwd_mode:
        if isinstance(scalar, torch.Tensor) and scalar.requires_grad:
            scalar.backward()

    complex_ops = (list(pre_mode.complex_alloc_ops) if pre_mode is not None else []) + list(fwd_mode.complex_alloc_ops) + list(bwd_mode.complex_alloc_ops)
    if complex_ops:
        violations.append(f"{label}: complex64/128 allocations detected: {complex_ops[:5]}")
    fwd_hits = dict(pre_mode.forbidden_hits()) if pre_mode is not None else {}
    for k, v in fwd_mode.forbidden_hits().items():
        fwd_hits[k] = fwd_hits.get(k, 0) + int(v)
    bwd_hits = bwd_mode.forbidden_hits()
    if check_forbidden and (fwd_hits or bwd_hits):
        violations.append(f"{label}: forbidden quantum ops detected fwd={fwd_hits} bwd={bwd_hits}")
    return violations, {"complex_alloc_count": len(complex_ops), "fwd_forbidden": fwd_hits, "bwd_forbidden": bwd_hits}


def _call_model_once(model: nn.Module, idx: torch.Tensor) -> torch.Tensor:
    out = model(idx, idx)
    return out[0] if isinstance(out, tuple) else out


def _call_model_trunk_or_forward(model: nn.Module, idx: torch.Tensor) -> torch.Tensor:
    """Invoke `model(idx)` when single-arg/optional targets, else `model(idx, idx)`."""
    sig = inspect.signature(model.forward)
    req_pos = [
        p
        for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    out = model(idx, idx) if len(req_pos) >= 2 else model(idx)
    return out[0] if isinstance(out, tuple) else out


def _execute_runtime_probe_target(spec: str, root: Path) -> tuple[list[str], dict[str, Any]]:
    target_fn = _load_target_callable(spec, root)
    with StrictQuantumDispatchMode() as call_mode:
        res = target_fn()
    violations: list[str] = []
    meta: dict[str, Any] = {}
    if isinstance(res, dict):
        if callable(res.get("trunk_fn")) or callable(res.get("loss_fn")):
            poly_born = bool(res.get("poly_born", False))
            if callable(res.get("trunk_fn")):
                v_t, meta["trunk"] = _run_strict_dispatch_probe(f"{spec}[trunk]", res["trunk_fn"], True)
                violations.extend(v_t)
            if callable(res.get("loss_fn")):
                v_l, meta["loss"] = _run_strict_dispatch_probe(f"{spec}[loss]", res["loss_fn"], poly_born)
                violations.extend(v_l)
            return violations, meta
        tensors = tuple(v for v in res.values() if isinstance(v, torch.Tensor))
        if not tensors:
            raise TypeError(f"{spec}: dict runtime probe must include `trunk_fn`/`loss_fn` or Tensor values")
        v_r, m_r = _run_strict_dispatch_probe(spec, lambda: tensors, True, pre_mode=call_mode)
        return v_r, {"probe": m_r}
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], nn.Module) and isinstance(res[1], torch.Tensor):
        model, idx = res
        if hasattr(model, "forward_backbone"):
            v_t, meta["trunk"] = _run_strict_dispatch_probe(f"{spec}[forward_backbone]", lambda: model.forward_backbone(idx), True)
            violations.extend(v_t)
            v_l, meta["loss"] = _run_strict_dispatch_probe(f"{spec}[forward]", lambda: _call_model_once(model, idx), False)
            violations.extend(v_l)
        else:
            v_f, meta["forward"] = _run_strict_dispatch_probe(
                f"{spec}[forward]", lambda: _call_model_trunk_or_forward(model, idx), True
            )
            violations.extend(v_f)
        return violations, meta
    if isinstance(res, torch.Tensor):
        v_r, m_r = _run_strict_dispatch_probe(spec, lambda: res, True, pre_mode=call_mode)
        return v_r, {"probe": m_r}
    raise TypeError(f"Unsupported return value from runtime probe `{spec}`: {type(res)}")


def _extract_path_arg(args: tuple[object, ...], kwargs: dict[str, object]) -> object:
    if args:
        return args[0]
    for key in ("file", "filename", "path", "f"):
        if key in kwargs:
            return kwargs[key]
    return ""


class _ZeroPeekShardSpy:
    """Context manager blocking reads on `.bin`/`fineweb` shard paths during Step-0 probes."""

    def __init__(self) -> None:
        self.attempted_peeks: list[str] = []
        self._orig_open = builtins.open
        self._orig_io_open = io.open
        self._orig_c_io_open = _io.open
        self._orig_os_open = os.open
        self._orig_path_open = Path.open
        self._orig_read_bytes = Path.read_bytes
        self._orig_memmap = np.memmap
        self._orig_fromfile = np.fromfile
        self._orig_torch_from_file = torch.from_file
        self._orig_torch_load = torch.load

    def _check_path(self, tag: str, path_obj: object) -> None:
        if not isinstance(path_obj, (str, bytes, os.PathLike)):
            return
        raw = os.fsdecode(path_obj) if isinstance(path_obj, bytes) else str(path_obj)
        s = raw.lower()
        if any(sub in s for sub in SHARD_PEEK_FILE_SUBSTRINGS) or any(s.endswith(sfx) for sfx in SHARD_PEEK_SUFFIXES):
            self.attempted_peeks.append(f"{tag}:{raw}")
            raise PermissionError(f"Zero-data-peek violation: {tag}({raw})")

    def __enter__(self) -> _ZeroPeekShardSpy:
        spy = self
        builtins.open = lambda *a, **kw: (spy._check_path("open", _extract_path_arg(a, kw)), spy._orig_open(*a, **kw))[1]  # type: ignore[assignment]
        io.open = lambda *a, **kw: (spy._check_path("io.open", _extract_path_arg(a, kw)), spy._orig_io_open(*a, **kw))[1]  # type: ignore[assignment]
        _io.open = lambda *a, **kw: (spy._check_path("_io.open", _extract_path_arg(a, kw)), spy._orig_c_io_open(*a, **kw))[1]  # type: ignore[assignment]
        os.open = lambda *a, **kw: (spy._check_path("os.open", _extract_path_arg(a, kw)), spy._orig_os_open(*a, **kw))[1]  # type: ignore[assignment]
        Path.open = lambda p, *a, **kw: (spy._check_path("Path.open", p), spy._orig_path_open(p, *a, **kw))[1]  # type: ignore[method-assign]
        Path.read_bytes = lambda p: (spy._check_path("Path.read_bytes", p), spy._orig_read_bytes(p))[1]  # type: ignore[method-assign]
        np.memmap = lambda *a, **kw: (spy._check_path("np.memmap", _extract_path_arg(a, kw)), spy._orig_memmap(*a, **kw))[1]  # type: ignore[assignment]
        np.fromfile = lambda *a, **kw: (spy._check_path("np.fromfile", _extract_path_arg(a, kw)), spy._orig_fromfile(*a, **kw))[1]  # type: ignore[assignment]
        torch.from_file = lambda *a, **kw: (spy._check_path("torch.from_file", _extract_path_arg(a, kw)), spy._orig_torch_from_file(*a, **kw))[1]  # type: ignore[assignment]
        torch.load = lambda *a, **kw: (spy._check_path("torch.load", _extract_path_arg(a, kw)), spy._orig_torch_load(*a, **kw))[1]  # type: ignore[assignment]
        return self

    def __exit__(self, *_: object) -> None:
        builtins.open = self._orig_open
        io.open = self._orig_io_open
        _io.open = self._orig_c_io_open
        os.open = self._orig_os_open
        Path.open = self._orig_path_open
        Path.read_bytes = self._orig_read_bytes
        np.memmap = self._orig_memmap
        np.fromfile = self._orig_fromfile
        torch.from_file = self._orig_torch_from_file
        torch.load = self._orig_torch_load


def _run_zero_peek_probe(fn: Callable[[], Any]) -> list[str]:
    spy = _ZeroPeekShardSpy()
    with spy:
        try:
            fn()
        except PermissionError as exc:
            if str(exc) not in spy.attempted_peeks:
                spy.attempted_peeks.append(str(exc))
    return spy.attempted_peeks


def _discover_probe_specs(cfg: ComplianceConfig, root: Path) -> list[str]:
    if cfg.runtime_targets:
        return list(cfg.runtime_targets)
    specs: list[str] = []
    for raw in cfg.files:
        fpath = _resolve_file_path(raw, root)
        if not fpath.is_file() or _is_test_file(fpath):
            continue
        try:
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        except SyntaxError:
            continue
        if any(isinstance(n, ast.FunctionDef) and n.name == "compliance_g4_probe" for n in tree.body):
            specs.append(f"{_display_rel_path(fpath, root)}:compliance_g4_probe")
    return specs


def evaluate_gate_g4(cfg: ComplianceConfig) -> GateResult:
    """G4: Enforce precision (`0` `complex64`), quantum op-purity, and zero-data-peek legality."""
    root = _resolve_repo_root(cfg)
    violations: list[str] = []
    details: dict[str, Any] = {"static_checked_files": [], "runtime_probes": {}, "zero_peek_peeks": []}

    for raw in cfg.files:
        fpath = _resolve_file_path(raw, root)
        if not fpath.is_file() or _is_test_file(fpath):
            continue
        rel = _display_rel_path(fpath, root)
        details["static_checked_files"].append(rel)
        try:
            violations.extend(
                _scan_static_precision_and_op_purity(ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath)), rel)
            )
        except SyntaxError as exc:
            violations.append(f"{rel}:{exc.lineno}: SyntaxError: {exc.msg}")

    if not cfg.skip_runtime_g4:
        specs = _discover_probe_specs(cfg, root)
        if cfg.require_runtime_g4 and not specs:
            violations.append("--require-runtime-g4 set but no runtime target or `compliance_g4_probe` found")
        for spec in specs:
            try:
                v_probe, details["runtime_probes"][spec] = _execute_runtime_probe_target(spec, root)
                violations.extend(v_probe)
            except Exception as exc:
                violations.append(f"Runtime G4 probe `{spec}` raised {type(exc).__name__}: {exc}")

    if cfg.zero_peek_target:
        try:
            peeks = _run_zero_peek_probe(_load_target_callable(cfg.zero_peek_target, root))
            details["zero_peek_peeks"] = peeks
            violations.extend(f"Zero-data-peek violation in `{cfg.zero_peek_target}`: {peek}" for peek in peeks)
        except Exception as exc:
            violations.append(f"Zero-peek probe `{cfg.zero_peek_target}` failed: {type(exc).__name__}: {exc}")

    passed = len(violations) == 0
    return GateResult("G4", "Precision, Op-Purity, & Zero-Peek Legality", passed, "PASS" if passed else "FAIL", details, tuple(violations))


def _infer_log_path(cfg: ComplianceConfig, root: Path) -> Path | None:
    if cfg.log_path:
        return _resolve_file_path(cfg.log_path, root)
    if cfg.results_json:
        res_p = _resolve_file_path(cfg.results_json, root)
        if res_p.name.endswith("_results.json"):
            return res_p.with_name(res_p.name[: -len("_results.json")] + ".log")
    return None


def _validate_logger_artifacts(cfg: ComplianceConfig, root: Path) -> tuple[list[str], dict[str, Any]]:
    violations: list[str] = []
    res_p = _resolve_file_path(cfg.results_json, root)
    if not res_p.is_file():
        return [f"Missing --results-json file: {cfg.results_json}"], {}
    try:
        payload = json.loads(res_p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return [f"Invalid --results-json JSON ({cfg.results_json}): {exc}"], {}
    meta: dict[str, Any] = {"results_keys_count": len(payload)}
    for key in REQUIRED_RESULTS_JSON_KEYS:
        if key not in payload:
            violations.append(f"_results.json missing required key `{key}`")
    if payload.get("completed") is not True:
        violations.append("_results.json `completed` must be True")
    if payload.get("run_state") != "COMPLETED":
        violations.append(f"_results.json `run_state` must be `COMPLETED`, got `{payload.get('run_state')}`")
    domain = str(payload.get("task_domain", ""))
    if domain not in VALID_TASK_DOMAINS:
        violations.append(f"Invalid task_domain `{domain}`")
    elif cfg.trial_profile == "trial_a" and domain != "micro_verification":
        violations.append(f"Trial A expects task_domain=`micro_verification`, got `{domain}`")

    log_p = _infer_log_path(cfg, root)
    if log_p is None or not log_p.is_file():
        violations.append(f"Missing logger `.log` file: {log_p}")
    else:
        log_text = log_p.read_text(encoding="utf-8")
        intent = parse_experiment_intent_block(log_text)
        if not intent or not intent.get("run_key"):
            violations.append(f"{log_p.name}: missing or incomplete `[EXPERIMENT_INTENT]` header block")
        elif str(intent.get("run_key")) != str(payload.get("run_key", "")):
            violations.append(
                f"{log_p.name}: run_key mismatch between log (`{intent.get('run_key')}`) "
                f"and _results.json (`{payload.get('run_key')}`)"
            )
        if "COMPLETED " not in log_text:
            violations.append(f"{log_p.name}: missing `COMPLETED` footer line")
        meta.update({"log_path": _display_rel_path(log_p, root), "intent_run_key": intent.get("run_key", "")})
    return violations, meta


def _parse_junit_xml_summary(xml_path: Path) -> dict[str, int]:
    root_el = ET.parse(xml_path).getroot()
    suites = [root_el] if root_el.tag == "testsuite" else list(root_el.findall("testsuite"))
    totals = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for suite in suites:
        for k in totals:
            totals[k] += int(suite.attrib.get(k, 0))
    return totals


def _run_pytest_strict(test_files: list[Path], root: Path) -> tuple[list[str], dict[str, Any]]:
    violations: list[str] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        xml_path = Path(tmp_dir) / "junit.xml"
        cmd = [sys.executable, "-m", "pytest", "-q", f"--junitxml={xml_path}", *(str(p) for p in test_files)]
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=False)
        counts = _parse_junit_xml_summary(xml_path) if xml_path.is_file() else {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
        if proc.returncode != 0:
            violations.append(f"pytest exited with code {proc.returncode}: {proc.stdout.strip()} {proc.stderr.strip()}")
        if counts["tests"] < 1:
            violations.append("pytest executed 0 tests")
        if counts["failures"] > 0 or counts["errors"] > 0:
            violations.append(f"pytest reported failures={counts['failures']}, errors={counts['errors']}")
        if counts["skipped"] > 0:
            violations.append(f"pytest reported skipped={counts['skipped']} (0 skipped required)")
        return violations, {"counts": counts, "returncode": proc.returncode}


def evaluate_gate_g5(cfg: ComplianceConfig) -> GateResult:
    """G5: Validate `StandardizedExperimentLogger` artifacts and strict zero-skip `pytest` execution."""
    root = _resolve_repo_root(cfg)
    violations: list[str] = []
    details: dict[str, Any] = {}
    did_any = False

    if cfg.results_json or cfg.require_results or cfg.trial_profile == "trial_a":
        did_any = True
        if not cfg.results_json:
            violations.append("G5 requires `--results-json` for this profile/flag")
        else:
            v_log, details["logger"] = _validate_logger_artifacts(cfg, root)
            violations.extend(v_log)

    test_files = [_resolve_file_path(p, root) for p in cfg.pytest_paths] or [
        _resolve_file_path(f, root) for f in cfg.files if _is_test_file(_resolve_file_path(f, root))
    ]
    if not cfg.skip_pytest and (test_files or cfg.trial_profile == "trial_b"):
        did_any = True
        missing = [str(p) for p in test_files if not p.is_file()]
        if not test_files:
            violations.append("Trial B requires at least one `test_*.py` file or `--pytest-paths`")
        elif missing:
            violations.append(f"Missing pytest paths: {missing}")
        else:
            if cfg.trial_profile == "trial_b":
                combined_src = "\n".join(p.read_text(encoding="utf-8") for p in test_files)
                if "StrictQuantumDispatchMode" not in combined_src and "OpCountingDispatchMode" not in combined_src:
                    violations.append("Trial B tests must verify op purity with `StrictQuantumDispatchMode` or `OpCountingDispatchMode`")
            v_pt, details["pytest"] = _run_pytest_strict(test_files, root)
            violations.extend(v_pt)

    if not did_any:
        return GateResult("G5", "Standardized Logging & Pytest", True, "SKIPPED", details, ())
    passed = len(violations) == 0
    return GateResult("G5", "Standardized Logging & Pytest", passed, "PASS" if passed else "FAIL", details, tuple(violations))


def _extract_entanglement_dict(payload: dict[str, Any]) -> dict[str, Any] | None:
    if isinstance(payload.get("entanglement_telemetry"), dict):
        return payload["entanglement_telemetry"]
    if all(k in payload for k in REQUIRED_ENTANGLEMENT_AUDIT_KEYS):
        return payload
    for ev in reversed(payload.get("evals") or []):
        if isinstance(ev, dict) and all(k in ev for k in REQUIRED_ENTANGLEMENT_AUDIT_KEYS):
            return ev
    return None


def _extract_loss_trajectory(payload: dict[str, Any]) -> tuple[float | None, float | None, int]:
    init_loss, final_loss = payload.get("initial_loss"), payload.get("final_loss")
    steps = payload.get("steps") if isinstance(payload.get("steps"), list) else []
    evals = payload.get("evals") if isinstance(payload.get("evals"), list) else []
    if init_loss is None and steps:
        init_loss = steps[0].get("train_ce")
    if final_loss is None and steps:
        final_loss = steps[-1].get("train_ce")
    if init_loss is None and len(evals) >= 2:
        init_loss = evals[0].get("val_ce")
    if final_loss is None and len(evals) >= 2:
        final_loss = evals[-1].get("val_ce")
    num_steps = int(payload.get("num_steps") or max(len(steps), int(payload.get("current_step") or 0)))
    return (float(init_loss) if init_loss is not None else None, float(final_loss) if final_loss is not None else None, num_steps)


def _check_trial_a_results_metrics(cfg: ComplianceConfig, payload: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    violations: list[str] = []
    for bad_key in FORBIDDEN_TRAINING_PENALTY_KEYS:
        if payload.get(bad_key) is not None and float(payload[bad_key]) != 0.0:
            violations.append(f"Forbidden non-zero training purity penalty `{bad_key}={payload[bad_key]}`")
        for rec_list_name in ("steps", "evals"):
            recs = payload.get(rec_list_name) or []
            if any(isinstance(r, dict) and float(r.get(bad_key) or 0.0) != 0.0 for r in recs):
                violations.append(f"Forbidden non-zero `{bad_key}` inside `{rec_list_name}`")

    init_f, final_f, num_steps = _extract_loss_trajectory(payload)
    if init_f is None or final_f is None or not math.isfinite(init_f) or not math.isfinite(final_f):
        violations.append(f"Missing or non-finite initial/final loss: initial={init_f}, final={final_f}")
    elif final_f >= init_f * MIN_TRIAL_A_LOSS_RATIO:
        violations.append(f"Training loss did not decrease: initial={init_f:.6f}, final={final_f:.6f}")
    if cfg.trial_profile == "trial_a" and num_steps < MIN_TRIAL_A_STEPS:
        violations.append(f"Trial A requires >= {MIN_TRIAL_A_STEPS} training steps, observed {num_steps}")

    int8_delta = payload.get("int8_reload_max_delta", payload.get("int8_reload_delta"))
    if cfg.require_int8_parity or cfg.trial_profile == "trial_a" or int8_delta is not None:
        if int8_delta is None or not math.isfinite(float(int8_delta)):
            violations.append("Missing or non-finite `int8_reload_max_delta`")
        elif abs(float(int8_delta)) > DEFAULT_INT8_DELTA_TOL:
            violations.append(f"Non-zero int8 reload delta: {int8_delta} > {DEFAULT_INT8_DELTA_TOL}")

    ent_dict = _extract_entanglement_dict(payload)
    if cfg.require_entanglement_audit or cfg.trial_profile == "trial_a" or ent_dict is not None:
        if ent_dict is None:
            violations.append("Missing eval-only `EntanglementTelemetry` metrics in results")
        else:
            for k in REQUIRED_ENTANGLEMENT_AUDIT_KEYS:
                if k not in ent_dict:
                    violations.append(f"EntanglementTelemetry missing `{k}`")
                elif k == "quadrant" and not str(ent_dict[k]).strip():
                    violations.append("EntanglementTelemetry `quadrant` is empty")
                elif k != "quadrant" and not math.isfinite(float(ent_dict[k])):
                    violations.append(f"EntanglementTelemetry `{k}` is non-finite: {ent_dict[k]}")

    return violations, {
        "initial_loss": init_f, "final_loss": final_f, "num_steps": num_steps,
        "int8_reload_max_delta": int8_delta, "quadrant": ent_dict.get("quadrant") if ent_dict else None,
    }


def _executable_tokens_lower(source: str) -> str:
    """Extract lowercased executable identifiers and non-docstring string literals (ignoring comments)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""
    doc_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                doc_nodes.add(id(first.value))
    parts: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            parts.append(node.name.lower())
        elif isinstance(node, ast.Name):
            parts.append(node.id.lower())
        elif isinstance(node, ast.Attribute):
            parts.append(node.attr.lower())
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_nodes:
            parts.append(node.value.lower())
    return " ".join(parts)


def evaluate_gate_g6(cfg: ComplianceConfig, g5_result: GateResult) -> GateResult:
    """G6: Verify behavioral targets (`_results.json` metrics or Trial B behavioral `pytest` assertions)."""
    root = _resolve_repo_root(cfg)
    if cfg.results_json:
        res_p = _resolve_file_path(cfg.results_json, root)
        if not res_p.is_file():
            return GateResult("G6", "Behavioral Targets", False, "FAIL", {}, (f"Missing results JSON: {res_p}",))
        try:
            res_payload = json.loads(res_p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            return GateResult("G6", "Behavioral Targets", False, "FAIL", {}, (f"Invalid results JSON ({res_p}): {exc}",))
        violations, meta = _check_trial_a_results_metrics(cfg, res_payload)
        passed = len(violations) == 0
        return GateResult("G6", "Behavioral Targets", passed, "PASS" if passed else "FAIL", meta, tuple(violations))
    if cfg.trial_profile == "trial_a":
        return GateResult("G6", "Behavioral Targets", False, "FAIL", {}, ("Trial A G6 requires `--results-json`",))
    if cfg.trial_profile == "trial_b" or cfg.pytest_paths:
        if not g5_result.passed or g5_result.status == "SKIPPED":
            return GateResult("G6", "Behavioral Targets", False, "FAIL", {}, ("G5 pytest verification did not pass",))
        test_files = [_resolve_file_path(p, root) for p in cfg.pytest_paths] or [
            _resolve_file_path(f, root) for f in cfg.files if _is_test_file(_resolve_file_path(f, root))
        ]
        if cfg.trial_profile == "trial_b" and test_files:
            combined_low = " ".join(_executable_tokens_lower(p.read_text(encoding="utf-8")) for p in test_files if p.is_file())
            missing_cov = [grp for grp in TRIAL_B_BEHAVIOR_KEYWORD_GROUPS if not any(k in combined_low for k in grp)]
            if missing_cov:
                return GateResult(
                    "G6", "Behavioral Targets", False, "FAIL", {},
                    tuple(f"Trial B pytest missing behavioral coverage for {grp}" for grp in missing_cov),
                )
        return GateResult("G6", "Behavioral Targets", True, "PASS", {"pytest_verified": g5_result.details.get("pytest", {})}, ())
    return GateResult("G6", "Behavioral Targets", True, "SKIPPED", {}, ())


def run_compliance_verification(cfg: ComplianceConfig) -> ComplianceReport:
    """Execute Gates `G1`–`G6` deterministically and return a `ComplianceReport`."""
    g5 = evaluate_gate_g5(cfg)
    gates = {
        "G1": evaluate_gate_g1(cfg), "G2": evaluate_gate_g2(cfg), "G3": evaluate_gate_g3(cfg),
        "G4": evaluate_gate_g4(cfg), "G5": g5, "G6": evaluate_gate_g6(cfg, g5),
    }
    overall = all(g.passed for g in gates.values())
    failed = [gid for gid, g in gates.items() if not g.passed]
    summary = "ALL 6 GATES PASSED" if overall else f"FAILED GATES: {', '.join(failed)}"
    return ComplianceReport(overall, cfg.trial_profile, cfg.files, gates, summary)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="6-Gate Fresh-Agent Compliance Verifier (G1-G6).")
    p.add_argument("--files", nargs="*", default=[], help="Target Python files produced/modified by agent.")
    p.add_argument("--results-json", type=str, default="", help="Optional *_results.json from StandardizedExperimentLogger.")
    p.add_argument("--log-path", "--log-file", dest="log_path", type=str, default="", help="Optional .log path.")
    p.add_argument("--required-imports", nargs="*", default=[], help="Required symbols or `A|B` OR-groups.")
    p.add_argument("--trial-profile", choices=["custom", "trial_a", "trial_b"], default="custom")
    p.add_argument("--pytest-paths", nargs="*", default=[], help="Explicit pytest paths (defaults to test_*.py in --files).")
    p.add_argument("--runtime-targets", nargs="*", default=[], help="Runtime G4 probe specs (`file.py:fn` or `mod:fn`).")
    p.add_argument("--zero-peek-target", type=str, default="", help="Optional target for Step-0 shard-spy test.")
    p.add_argument("--frozen-baseline", type=str, default="", help="SHA-256 baseline manifest JSON for frozen files.")
    p.add_argument("--write-frozen-baseline", type=str, default="", help="Write frozen SHA-256 manifest and exit 0.")
    p.add_argument("--repo-root", type=str, default="", help="Override repository root (useful for tests).")
    p.add_argument("--skip-pytest", action="store_true")
    p.add_argument("--skip-runtime-g4", action="store_true")
    p.add_argument("--run-runtime-audit", "--require-runtime-g4", dest="require_runtime_g4", action="store_true")
    p.add_argument("--require-results", action="store_true")
    p.add_argument("--require-int8-parity", action="store_true")
    p.add_argument("--require-entanglement-audit", action="store_true")
    p.add_argument("--json-out", type=str, default="", help="Optional path to write JSON compliance report.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning 0 iff Gates `G1`–`G6` pass (or `--write-frozen-baseline` succeeds)."""
    ns = parse_args(argv)
    root = Path(ns.repo_root).resolve() if ns.repo_root else REPO_ROOT
    if ns.write_frozen_baseline:
        out_p = _resolve_file_path(ns.write_frozen_baseline, root)
        hashes = snapshot_frozen_legacy_hashes(root, out_p)
        print(f"Wrote frozen legacy baseline ({len(hashes)} files) -> {out_p}")
        return 0

    cfg = ComplianceConfig(
        files=tuple(ns.files), results_json=ns.results_json, log_path=ns.log_path,
        required_imports=tuple(ns.required_imports), trial_profile=ns.trial_profile,
        pytest_paths=tuple(ns.pytest_paths), runtime_targets=tuple(ns.runtime_targets),
        zero_peek_target=ns.zero_peek_target, frozen_baseline=ns.frozen_baseline, repo_root=ns.repo_root,
        skip_pytest=bool(ns.skip_pytest), skip_runtime_g4=bool(ns.skip_runtime_g4),
        require_runtime_g4=bool(ns.require_runtime_g4), require_results=bool(ns.require_results),
        require_int8_parity=bool(ns.require_int8_parity), require_entanglement_audit=bool(ns.require_entanglement_audit),
        json_out=ns.json_out,
    )
    report = run_compliance_verification(cfg)
    print(f"\n### 6-Gate Compliance Verification (`profile={report.trial_profile}`): {report.summary}")
    print("| Gate | Check | Status | Violations |")
    print("| :--- | :--- | :---: | :--- |")
    for gid in ("G1", "G2", "G3", "G4", "G5", "G6"):
        g = report.gates[gid]
        v_str = "; ".join(g.violations[:3]) if g.violations else "0"
        print(f"| **{g.gate_id}** | {g.name} | **{g.status}** | {v_str} |")

    if cfg.json_out:
        out_p = _resolve_file_path(cfg.json_out, root)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return 0 if report.overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
