"""Opaque-Box CPU-Only E2E Tests for Milestone M5 Feature `F14` (Tiers 1 & 2).

Covers `14` cases (`7` Tier 1 + `7` Tier 2) targeting the final M5 state:
- Package re-exports (`qdlblocks.{models,layers,kernels,benchmarks}`),
- `QDL_SLIM_SERVER=1` isolation,
- `--strict` AST & scoped Rule-9 linters,
- `verify_plan.py` (`113` & `114`),
- Isolated `sync_waves_to_webui.py` + SQLite integrity + offline reload,
- `docs/BUILDING_BLOCKS.md`, `README.md`, `configs/*_fleet.json`, `TOOLING_BACKLOG.md`, and `SESSION_WRAPUP`.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import socket
import sqlite3
import subprocess
from typing import Any

from qdlblocks.benchmarks.db import BenchmarkSQLiteDB
from tests.e2e.conftest import (
    REPO_ROOT,
    VENV_PYTHON,
    make_isolated_env,
    run_cli,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
CAMPAIGN_PY_FILES: tuple[str, ...] = (
    "scripts/verify_agent_compliance.py",
    "src/qdlblocks/benchmarks/speedrun_harness.py",
    "src/qdlblocks/benchmarks/speedrun_adapters.py",
    "src/qdlblocks/benchmarks/roofline_h100_projector.py",
    "scripts/run_speedrun_suite.py",
    "scripts/project_8xh100_speedrun.py",
    "src/qdlblocks/layers/looped_quantum_blocks.py",
    "src/qdlblocks/models/looped_qubit_ensemble_gpt.py",
    "scripts/run_looped_quantum_speedrun.py",
    "src/qdlblocks/kernels/block_diffusion_born_attn_triton.py",
    "src/qdlblocks/layers/block_masked_axis2_entangler.py",
    "src/qdlblocks/layers/block_diffusion_blocks.py",
    "src/qdlblocks/models/block_diffusion_quantum_gpt.py",
    "scripts/run_block_diffusion_shootout.py",
)

CAMPAIGN_AUTOGRAD_PATHS: tuple[str, ...] = (
    "src/qdlblocks/kernels/block_diffusion_born_attn_triton.py",
    "src/qdlblocks/layers/block_masked_axis2_entangler.py",
    "src/qdlblocks/layers/block_diffusion_blocks.py",
    "src/qdlblocks/models/block_diffusion_quantum_gpt.py",
    "src/qdlblocks/layers/looped_quantum_blocks.py",
    "src/qdlblocks/models/looped_qubit_ensemble_gpt.py",
)

BANNED_PURITY_PENALTY_TOKENS: tuple[str, ...] = (
    "cond_purity_loss",
    "aux_purity_loss",
    "compute_cond_purity_hinge_loss",
    "cond_orth_cptp_mix",
    "tikhonov_perp_ste",
    "wave90purequantumgpt",
)

WRAPUP_DOC_PATH: Path = REPO_ROOT / "docs" / "SESSION_WRAPUP_SPEEDRUN_LOOPED_AND_DIFFUSION_QLM.md"


def _unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _seed_synthetic_live_log(logs_dir: Path, run_key: str, wave_id: str) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    intent_obj = {
        "run_key": run_key,
        "wave_id": wave_id,
        "plan_id": "EXPERIMENT_PLAN_113",
        "task_domain": "micro_verification",
        "arch_family": "quantum",
        "batch_size": 2,
        "seq_len": 16,
        "total_steps": 2,
        "target_tokens_M": 0.0001,
        "params_M": 0.1,
        "active_dense_params_M": 0.1,
    }
    log_txt = (
        f"[EXPERIMENT_INTENT] {json.dumps(intent_obj)}\n"
        f"Run Key: {run_key}\n[/EXPERIMENT_INTENT]\n"
        "Step 1/2 (Epoch 0.50 | 0.00M tok) | Train CE: 5.1000 | Speed: 100 tok/s\n"
        "COMPLETED cleanly.\n"
    )
    (logs_dir / f"{run_key}.log").write_text(log_txt, encoding="utf-8")
    res_obj = {
        **intent_obj,
        "completed": True,
        "run_state": "COMPLETED",
        "current_step": 2,
        "live_tokens_M": 0.0001,
        "best_val_ce": 4.95,
        "evals": [{"step": 2, "tokens_M": 0.0001, "val_ce": 4.95, "val_ppl": 141.1, "top1_acc": 5.0}],
        "steps": [{"step": 1, "tokens_M": 0.00005, "train_ce": 5.1, "tok_per_s": 100.0}],
    }
    (logs_dir / f"{run_key}_results.json").write_text(json.dumps(res_obj), encoding="utf-8")


def _extract_exec_tokens_lower(source: str) -> set[str]:
    tree = ast.parse(source)
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                doc_ids.add(id(first.value))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name.lower())
        elif isinstance(node, ast.Name):
            out.add(node.id.lower())
        elif isinstance(node, ast.Attribute):
            out.add(node.attr.lower())
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            out.add(node.value.lower())
    return out


# ==============================================================================
# Feature F14 Tier 1: Final Integration, Exports, Linters, Sync, Docs (7 Cases)
# ==============================================================================


def test_f14_t1_package_reexports_m1_to_m4_symbols(isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F14-T1-01: Final M5 package `__init__.py` exports resolve M2–M4 symbols cleanly."""
    _, env = isolated_qdl_env
    code = """
from qdlblocks.models import (
    LoopedQubitEnsembleGPT,
    LoopedQubitEnsembleConfig,
    BlockDiffusionQuantumGPT,
    BlockDiffusionQuantumConfig,
    BlockDiffusionCorruptionArm,
)
from qdlblocks.kernels import flash_block_diffusion_pboson_attn_triton, BlockDiffMaskConfig
from qdlblocks.layers import BlockMaskedAxis2Entangler, BlockIsolatedBigramKetSmear
from qdlblocks.benchmarks import SpeedrunConfig, run_speedrun_benchmark, project_single_gpu_to_8xh100
assert all([LoopedQubitEnsembleGPT, BlockDiffusionQuantumGPT, flash_block_diffusion_pboson_attn_triton, BlockMaskedAxis2Entangler, run_speedrun_benchmark])
"""
    proc = subprocess.run([VENV_PYTHON, "-c", code], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, f"Missing M5 package export: {proc.stderr}"


def test_f14_t1_qdl_slim_server_isolation(isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F14-T1-02: `QDL_SLIM_SERVER=1` imports `qdlblocks.benchmarks` with zero `torch` import."""
    _, env = isolated_qdl_env
    slim_env = {**env, "QDL_SLIM_SERVER": "1"}
    code = """
import sys, qdlblocks, qdlblocks.benchmarks
assert "torch" not in sys.modules
assert qdlblocks.__all__ == ["__version__", "benchmarks"]
assert hasattr(qdlblocks.benchmarks, "BenchmarkSQLiteDB")
"""
    proc = subprocess.run([VENV_PYTHON, "-c", code], cwd=str(REPO_ROOT), env=slim_env, capture_output=True, text=True, timeout=20, check=False)
    assert proc.returncode == 0, proc.stderr


def test_f14_t1_campaign_wide_strict_ast_lint(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F14-T1-03: All M1–M5 modules and `tests/e2e/*.py` pass `ast_signature_and_length_linter.py --strict`."""
    _, env = isolated_qdl_env
    e2e_files = sorted(str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "tests" / "e2e").glob("*.py"))
    out_j = tmp_path / "ast_strict.json"
    proc = run_cli(
        "scripts/ast_signature_and_length_linter.py",
        ["--strict", "--out-json", str(out_j), *CAMPAIGN_PY_FILES, *e2e_files],
        env,
    )
    assert proc.returncode == 0, f"AST --strict failed:\n{proc.stdout}\n{proc.stderr}"
    rep = json.loads(out_j.read_text(encoding="utf-8"))
    assert rep["all_passed"] is True


def test_f14_t1_rule9_custom_autograd_efficiency_campaign_zero_violations(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F14-T1-04: Scoped `custom_autograd_efficiency_linter.py` passes with 0 violations on M1–M4."""
    _, env = isolated_qdl_env
    out_j = tmp_path / "rule9.json"
    proc = run_cli(
        "scripts/custom_autograd_efficiency_linter.py",
        ["--paths", *CAMPAIGN_AUTOGRAD_PATHS, "--json-out", str(out_j)],
        env,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    rep = json.loads(out_j.read_text(encoding="utf-8"))
    assert rep["passed"] is True and rep["num_violations"] == 0


def test_f14_t1_plan_113_and_114_auditors_pass(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F14-T1-05: Both `verify_plan.py --plan 113` and `--plan 114` pass."""
    _, env = isolated_qdl_env
    for plan_num in ("113", "114"):
        out_j = tmp_path / f"vp_{plan_num}.json"
        proc = run_cli("scripts/verify_plan.py", ["--plan", plan_num, "--stage", "all", "--skip-pytest", "--json-out", str(out_j)], env)
        assert proc.returncode == 0, proc.stdout
        rep = json.loads(out_j.read_text(encoding="utf-8"))
        assert rep["overall_pass"] is True
        assert rep["pre_review"]["referenced_scripts_count"] >= 4


def test_f14_t1_isolated_webui_wave_sync_and_sqlite_integrity(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F14-T1-06: `sync_waves_to_webui.py` ingests synthetic W92/W94 logs cleanly into isolated SQLite."""
    cache_dir, env = isolated_qdl_env
    logs_dir = cache_dir / "live_logs"
    cards_dir = cache_dir / "model_cards"
    db_path = cache_dir / "benchmarks.db"
    rep_json = tmp_path / "sync_report.json"
    _seed_synthetic_live_log(logs_dir, "w92_m3_e2e_sync", "W92")
    _seed_synthetic_live_log(logs_dir, "w94_m4_e2e_sync", "W94")

    proc = run_cli(
        "scripts/sync_waves_to_webui.py",
        [
            "--db-path", str(db_path),
            "--cache-dir", str(cache_dir),
            "--live-logs-dir", str(logs_dir),
            "--model-cards-dir", str(cards_dir),
            "--no-modular",
            "--report-json", str(rep_json),
        ],
        env,
    )
    assert proc.returncode == 0, proc.stderr
    conn = sqlite3.connect(str(db_path))
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        conn.close()
    db = BenchmarkSQLiteDB(db_path)
    try:
        snap = db.load_snapshot_payload()
        all_keys = {r["key"] for cat in ("runs_catalog", "fineweb_edu_catalog", "micro_runs_catalog") for r in snap.get(cat, [])}
        assert {"w92_m3_e2e_sync", "w94_m4_e2e_sync"}.issubset(all_keys)
    finally:
        db.close()


def test_f14_t1_docs_building_blocks_readme_wrapup_and_fleet_sync() -> None:
    """F14-T1-07: Final M5 docs (`BUILDING_BLOCKS.md`, `README.md`, wrap-up) and fleet manifests are synced."""
    for p in sorted((REPO_ROOT / "configs").glob("*_fleet.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if p.name.startswith(("m2_", "m3_", "m4_")):
            assert 1 <= len(data.get("runs", [])) <= 2
            for r in data["runs"]:
                assert r.get("no_fallback") is True

    bb_txt = (REPO_ROOT / "docs" / "BUILDING_BLOCKS.md").read_text(encoding="utf-8")
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "LoopedQubitEnsembleGPT" in bb_txt
    assert "BlockDiffusionQuantumGPT" in bb_txt
    assert "SpeedrunHarness" in bb_txt or "run_speedrun_benchmark" in bb_txt
    assert "LoopedQubitEnsembleGPT" in readme_txt and "BlockDiffusionQuantumGPT" in readme_txt
    assert WRAPUP_DOC_PATH.is_file(), f"Missing final wrap-up report: {WRAPUP_DOC_PATH}"


# ==============================================================================
# Feature F14 Tier 2: Boundaries, Frozen Immutability, & Negative Gates (7 Cases)
# ==============================================================================


def test_f14_t2_qdl_slim_server_negative_guard(isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F14-T2-01: Accessing `qdlblocks.models` under `QDL_SLIM_SERVER=1` raises `AttributeError`."""
    _, env = isolated_qdl_env
    slim_env = {**env, "QDL_SLIM_SERVER": "1"}
    code = """
import sys, qdlblocks
try:
    _ = qdlblocks.models
    raise SystemExit(2)
except AttributeError as exc:
    assert "slim server" in str(exc).lower()
assert "torch" not in sys.modules
"""
    proc = subprocess.run([VENV_PYTHON, "-c", code], cwd=str(REPO_ROOT), env=slim_env, capture_output=True, text=True, timeout=20, check=False)
    assert proc.returncode == 0, proc.stderr


def test_f14_t2_frozen_legacy_immutability_g2_real_repo() -> None:
    """F14-T2-02: Zero frozen legacy files in `REPO_ROOT` have uncommitted git modifications."""
    from scripts.verify_agent_compliance import ComplianceConfig, evaluate_gate_g2

    g2 = evaluate_gate_g2(ComplianceConfig(files=("scripts/verify_agent_compliance.py",), repo_root=str(REPO_ROOT)))
    assert g2.passed is True, f"Frozen legacy modified: {g2.violations}"


def test_f14_t2_strict_sloc_1001_boundary_and_rule9_rejection(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F14-T2-03: `--strict` fails at `1001` SLOC (passes `1000` + `100` docstrings), and Rule-9 rejects `logsumexp`."""
    _, env = isolated_qdl_env
    f_1000 = tmp_path / "sloc_1000.py"
    f_1001 = tmp_path / "sloc_1001.py"
    doc = '"""' + "\n".join(f"Doc line {i}" for i in range(100)) + '"""\n'
    f_1000.write_text(doc + "\n".join(f"x_{i} = {i}" for i in range(1000)) + "\n", encoding="utf-8")
    f_1001.write_text(doc + "\n".join(f"x_{i} = {i}" for i in range(1001)) + "\n", encoding="utf-8")
    assert run_cli("scripts/ast_signature_and_length_linter.py", ["--strict", str(f_1000)], env).returncode == 0
    assert run_cli("scripts/ast_signature_and_length_linter.py", ["--strict", str(f_1001)], env).returncode != 0

    bad_r9 = tmp_path / "bad_born_fn.py"
    bad_r9.write_text(
        "import torch\nclass BadBornFn(torch.autograd.Function):\n"
        "    @staticmethod\n    def forward(ctx, x):\n        return torch.logsumexp(x, dim=-1)\n",
        encoding="utf-8",
    )
    assert run_cli("scripts/custom_autograd_efficiency_linter.py", ["--paths", str(bad_r9)], env).returncode != 0


def test_f14_t2_verify_plan_missing_plan_and_missing_heading(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F14-T2-04: `verify_plan.py` rejects `--plan 999` and a plan markdown missing `Operational Tooling`."""
    from scripts.verify_plan import audit_plan_markdown

    _, env = isolated_qdl_env
    assert run_cli("scripts/verify_plan.py", ["--plan", "999", "--skip-pytest"], env).returncode != 0
    bad_plan = tmp_path / "EXPERIMENT_PLAN_998.md"
    bad_plan.write_text("# Plan\n## Hypotheses\n< 4.0\n## Planned\n## Testing\n", encoding="utf-8")
    res = audit_plan_markdown(bad_plan)
    assert res["pre_review_pass"] is False and "Operational Tooling" in res["missing_headings"]


def test_f14_t2_zero_removed_purity_symbols_in_m1_m4_code() -> None:
    """F14-T2-05: Zero executable references to removed V7-L purity penalty symbols across M1–M4 model/layer/runner files."""
    for rel in CAMPAIGN_PY_FILES:
        if rel == "scripts/verify_agent_compliance.py":
            continue
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tokens = _extract_exec_tokens_lower(src)
        hits = [b for b in BANNED_PURITY_PENALTY_TOKENS if b in tokens]
        assert not hits, f"{rel} references removed symbol(s): {hits}"


def test_f14_t2_tooling_backlog_built_entries_and_sitemap_integrity(isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F14-T2-06: Built entries in `TOOLING_BACKLOG.md` resolve on disk and `sitemap_integrity` passes."""
    _, env = isolated_qdl_env
    backlog_txt = (REPO_ROOT / "scripts" / "TOOLING_BACKLOG.md").read_text(encoding="utf-8")
    for line in backlog_txt.splitlines():
        if "[x]" in line:
            for rel in re.findall(r"scripts/[a-zA-Z0-9_]+\.py", line):
                assert (REPO_ROOT / rel).is_file(), f"Built backlog script missing: {rel}"

    proc = subprocess.run(
        [VENV_PYTHON, "-m", "pytest", "-q", "tests/test_track7_tooling_backlog_scripts.py", "-k", "test_subagent_surfacing_and_sitemap_integrity"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Backlog/sitemap integrity failed:\n{proc.stdout}"


def test_f14_t2_sync_webui_trigger_reload_offline_safe(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F14-T2-07: `sync_waves_to_webui.py --trigger-reload` against unused port exits `0` cleanly."""
    cache_dir, env = isolated_qdl_env
    unused_port = _unused_local_port()
    rep_json = tmp_path / "sync_offline.json"
    live_db = REPO_ROOT / ".cache" / "benchmarks.db"
    iso_db = cache_dir / "benchmarks.db"
    guarded_env = {**env, "QDL_E2E_BLOCKED_DB_PATH": str(live_db.resolve())}

    proc = run_cli(
        "scripts/sync_waves_to_webui.py",
        [
            "--db-path", str(iso_db),
            "--cache-dir", str(cache_dir),
            "--live-logs-dir", str(cache_dir / "live_logs"),
            "--model-cards-dir", str(cache_dir / "model_cards"),
            "--no-modular",
            "--report-json", str(rep_json),
            "--trigger-reload",
            "--reload-url", f"http://127.0.0.1:{unused_port}/api/reload",
        ],
        guarded_env,
    )
    assert proc.returncode == 0, proc.stderr
    rep_data = json.loads(rep_json.read_text(encoding="utf-8"))
    assert rep_data["reload_result"]["triggered"] is False
    assert rep_data["config"]["db_path"] == str(iso_db)
    assert iso_db.is_file()
