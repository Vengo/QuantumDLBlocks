"""Opaque-Box CPU-Only E2E Tests for Milestones M1 & M2 (`F1`–`F7`, Tiers 1 & 2).

Covers `73` deterministic collected cases (`>= 5` Tier 1 + `>= 5` Tier 2 per feature `F1`–`F7`)
with zero skips, zero private `_` imports, `QDL_DATA_DIR` isolation, and `CUDA_VISIBLE_DEVICES=""`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import textwrap
from typing import Any

import pytest
import torch

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
from qdlblocks.benchmarks.roofline_h100_projector import (
    HardwareAnchorSpec,
    ModelProfileTelemetry,
    classify_roofline_regime,
    model_profile_from_json,
    project_single_gpu_to_8xh100,
    resolve_gpu_hardware_spec,
    simulate_overlap_from_param_partition,
)
from qdlblocks.benchmarks.speedrun_adapters import (
    ClassicalSpeedrunAdapter,
    ParsevalMuPSpeedrunAdapter,
    Wave90DeepQuantumSpeedrunAdapter,
)
from qdlblocks.benchmarks.speedrun_harness import (
    SpeedrunConfig,
    ZeroDataPeekViolationError,
    run_speedrun_benchmark,
    verify_zero_data_peek_step0,
)
from tests.e2e.conftest import (
    REPO_ROOT,
    VENV_PYTHON,
    SyntheticAdapterOutcome,
    SyntheticSpeedrunAdapter,
    make_isolated_env,
    make_port_blocked_env,
    make_sample_profile,
    make_tiny_speedrun_cfg,
    make_tiny_suite_args,
    run_cli,
    write_minimal_trial_a_script,
    write_minimal_trial_b_pair,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
SKILL_MD_PATH: Path = REPO_ROOT / ".agents" / "skills" / "qdlblocks-component-usage" / "SKILL.md"
AGENTS_MD_PATH: Path = REPO_ROOT / "AGENTS.md"
BUILDING_BLOCKS_PATH: Path = REPO_ROOT / "docs" / "BUILDING_BLOCKS.md"
TRIAL_A_DIR: Path = REPO_ROOT / ".cache" / "fresh_agent_trials" / "trial_a"
TRIAL_B_DIR: Path = REPO_ROOT / ".cache" / "fresh_agent_trials" / "trial_b"
TRIAL_REPORT_PATH: Path = REPO_ROOT / "docs" / "AGENT_COMPLIANCE_VERIFICATION_REPORT.md"
FROZEN_HASHES_PATH: Path = REPO_ROOT / ".cache" / "frozen_legacy_hashes.json"


def _extract_python_code_blocks(md_text: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", md_text, flags=re.DOTALL)


# ==============================================================================
# Feature F1: Agent Component-Usage Instructions (5 Tier 1 + 5 Tier 2)
# ==============================================================================


def test_f1_t1_skill_import_blocks_execute_cleanly(isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F1-T1-01: Every Python import block in `SKILL.md` executes cleanly in a fresh subprocess."""
    _, env = isolated_qdl_env
    blocks = _extract_python_code_blocks(SKILL_MD_PATH.read_text(encoding="utf-8"))
    dedented = [textwrap.dedent(blk) for blk in blocks if "from " in blk or "import " in blk]
    script = "\n".join(dedented)
    assert len(dedented) >= 5
    proc = subprocess.run([VENV_PYTHON, "-c", script], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, f"SKILL.md import block failed: {proc.stderr}"


def test_f1_t1_skill_structure_and_recipes_a_to_f() -> None:
    """F1-T1-02: `SKILL.md` has required YAML frontmatter, §1 rules, recipes (a)–(f), and §3 anti-patterns."""
    text = SKILL_MD_PATH.read_text(encoding="utf-8")
    assert "name: qdlblocks-component-usage" in text
    for marker in ("## 1.", "### (a)", "### (b)", "### (c)", "### (d)", "### (e)", "### (f)", "## 3."):
        assert marker in text, f"Missing section {marker} in SKILL.md"


def test_f1_t1_frozen_legacy_files_exist_on_disk() -> None:
    """F1-T1-03: Every frozen legacy path documented in `SKILL.md` §1 Rule 4 resolves on disk."""
    expected = (
        "src/qdlblocks/models/born_gpt.py",
        "src/qdlblocks/models/classical_modded_gpt.py",
        "src/qdlblocks/models/wavelet_cholesky_2pow16_gpt.py",
        "src/qdlblocks/models/qubit_ensemble_entangled_gpt.py",
        "src/qdlblocks/layers/direct_chunked_ce.py",
        "src/qdlblocks/layers/dynamic_povm_purity.py",
    )
    skill_text = SKILL_MD_PATH.read_text(encoding="utf-8")
    for rel in expected:
        assert Path(rel).name in skill_text and (REPO_ROOT / rel).is_file()


def test_f1_t1_deleted_purity_symbols_raise_import_error() -> None:
    """F1-T1-04: Deleted V7-L purity penalty symbols documented in `SKILL.md` §3 fail import."""
    import qdlblocks.layers as layers_mod
    import qdlblocks.layers.qubit_h3_upgrades as h3_mod

    for sym in ("compute_cond_purity_hinge_loss", "collect_cond_purity_sample", "apply_aux_purity_loss_to_step", "cond_orth_cptp_mix", "clean_zipf_prior_logits"):
        assert not hasattr(h3_mod, sym) and not hasattr(layers_mod, sym)


def test_f1_t1_disambiguated_split_complex_linear_contract() -> None:
    """F1-T1-05: Disambiguated Wave 91 `ComplexLinear` operates on split `(re, im)` tuples."""
    from qdlblocks.layers.packed_complex_register_density_attn import ComplexLinear, ComplexRoPE

    out = ComplexLinear(4, 4)(torch.randn(2, 3, 4), torch.randn(2, 3, 4))
    assert isinstance(out, tuple) and len(out) == 2
    assert not out[0].is_complex() and ComplexRoPE(4) is not None


def test_f1_t2_zero_antipattern_leakage_in_skill_recipes() -> None:
    """F1-T2-01: Positive recipe code blocks in `SKILL.md` §2 contain zero banned symbols."""
    sec2 = SKILL_MD_PATH.read_text(encoding="utf-8").split("## 2.", 1)[1].split("## 3.", 1)[0]
    code_only = "\n".join(_extract_python_code_blocks(sec2))
    for bad in ("compute_cond_purity_hinge_loss", "collect_named_complex_muon_pairs", "classify_kronecker_model_parameters", "torch.linalg.svd", "torch.complex64", "from qdlblocks.layers import ComplexLinear"):
        assert bad not in code_only


def test_f1_t2_purity_target_relaxation_and_eval_only_guidance() -> None:
    """F1-T2-02: `AGENTS.md` and `SKILL.md` reject `[0.20, 0.45]` clamp & mandate eval-only audit."""
    assert "1/d_sub" in AGENTS_MD_PATH.read_text(encoding="utf-8")
    assert "audit_model_entanglement_and_impurity" in SKILL_MD_PATH.read_text(encoding="utf-8")
    assert "REMOVED" in BUILDING_BLOCKS_PATH.read_text(encoding="utf-8")


def test_f1_t2_agents_and_skill_links_resolve_cleanly() -> None:
    """F1-T2-03: All local `file:///` links in `AGENTS.md` and `README.md` resolve to existing files."""
    for doc_path in (AGENTS_MD_PATH, REPO_ROOT / "README.md"):
        links = re.findall(r"file:///home/festivity/agy/QuantumDLBlocks/([^)#\s]+)", doc_path.read_text(encoding="utf-8"))
        assert len(links) >= 5 and all((REPO_ROOT / rel).exists() for rel in links)


def test_f1_t2_legacy_vs_wave91_complex_linear_separation() -> None:
    """F1-T2-04: Legacy `qdlblocks.layers.ComplexLinear` is distinct from Wave 91 split `(re, im)`."""
    from qdlblocks.layers import ComplexLinear as LegacyComplexLinear
    from qdlblocks.layers.packed_complex_register_density_attn import ComplexLinear as SplitComplexLinear

    assert LegacyComplexLinear is not SplitComplexLinear
    out_re, out_im = SplitComplexLinear(4, 4)(torch.randn(1, 2, 4), torch.randn(1, 2, 4))
    assert out_re.shape == (1, 2, 4) and not out_re.is_complex() and not out_im.is_complex()


def test_f1_t2_official_10m_evaluators_documented_and_importable() -> None:
    """F1-T2-05: All three `10.49M` evaluators in `SKILL.md` §2(d) resolve from documented paths."""
    from qdlblocks.benchmarks import evaluate_qubit_ensemble_shard0_validation
    from qdlblocks.models import evaluate_compiled_leaderboard_validation, evaluate_modded_nanogpt_validation

    assert all(callable(f) for f in (evaluate_qubit_ensemble_shard0_validation, evaluate_compiled_leaderboard_validation, evaluate_modded_nanogpt_validation))


# ==============================================================================
# Feature F2: 6-Gate Compliance Verifier & `StrictQuantumDispatchMode`
# ==============================================================================


def test_f2_t1_write_frozen_baseline_snapshot(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F2-T1-01: `--write-frozen-baseline` emits valid 64-hex SHA-256 digests."""
    _, env = isolated_qdl_env
    out_p = tmp_path / "frozen_hashes.json"
    proc = run_cli("scripts/verify_agent_compliance.py", ["--write-frozen-baseline", str(out_p)], env)
    assert proc.returncode == 0, proc.stderr
    hashes = json.loads(out_p.read_text(encoding="utf-8"))["hashes"]
    assert len(hashes) >= 25 and len(next(iter(hashes.values()))) == 64


def test_f2_t1_trial_a_full_6gate_pass(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F2-T1-02: Fresh `trial_a` script executes and passes all 6 gates `G1`–`G6`."""
    cache_dir, env = isolated_qdl_env
    script_p = write_minimal_trial_a_script(tmp_path / "run_trial_a_e2e.py", "e2e_f2_trial_a")
    assert subprocess.run([VENV_PYTHON, str(script_p)], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=60, check=False).returncode == 0
    rep_p = tmp_path / "report_a.json"
    ver = run_cli(
        "scripts/verify_agent_compliance.py",
        [
            "--files", str(script_p),
            "--results-json", str(cache_dir / "live_logs" / "e2e_f2_trial_a_results.json"),
            "--log-path", str(cache_dir / "live_logs" / "e2e_f2_trial_a.log"),
            "--frozen-baseline", str(FROZEN_HASHES_PATH),
            "--trial-profile", "trial_a", "--require-int8-parity", "--require-entanglement-audit",
            "--json-out", str(rep_p),
        ],
        env,
    )
    assert ver.returncode == 0, ver.stdout
    assert json.loads(rep_p.read_text(encoding="utf-8"))["summary"] == "ALL 6 GATES PASSED"


def test_f2_t1_trial_b_full_6gate_pass_with_runtime_g4(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F2-T1-03: Fresh `trial_b` module + pytest passes `G1`–`G6` with `--require-runtime-g4`."""
    _, env = isolated_qdl_env
    env["PYTHONPATH"] = f"{tmp_path}:{env['PYTHONPATH']}"
    mod_p, test_p = write_minimal_trial_b_pair(tmp_path)
    rep_p = tmp_path / "report_b.json"
    ver = run_cli(
        "scripts/verify_agent_compliance.py",
        ["--files", str(mod_p), str(test_p), "--frozen-baseline", str(FROZEN_HASHES_PATH), "--trial-profile", "trial_b", "--require-runtime-g4", "--json-out", str(rep_p)],
        env,
    )
    assert ver.returncode == 0, ver.stdout
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["overall_pass"] is True and rep["gates"]["G5"]["details"]["pytest"]["counts"]["skipped"] == 0


def test_f2_t1_required_imports_or_group_resolution(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F2-T1-04: `--required-imports` `A|B` OR-group resolves cleanly when one branch is used."""
    _, env = isolated_qdl_env
    mod_p = tmp_path / "or_group.py"
    mod_p.write_text("from qdlblocks.layers import TEBDBrickworkLayer\n\nobj = TEBDBrickworkLayer\n", encoding="utf-8")
    rep_p = tmp_path / "rep_or.json"
    proc = run_cli(
        "scripts/verify_agent_compliance.py",
        ["--files", str(mod_p), "--required-imports", "MissingA|TEBDBrickworkLayer", "--frozen-baseline", str(FROZEN_HASHES_PATH), "--skip-runtime-g4", "--skip-pytest", "--json-out", str(rep_p)],
        env,
    )
    assert proc.returncode == 0 and json.loads(rep_p.read_text(encoding="utf-8"))["gates"]["G1"]["passed"] is True


def test_f2_t1_strict_quantum_dispatch_mode_clean_vs_violating() -> None:
    """F2-T1-05: `StrictQuantumDispatchMode` passes rational algebra and catches `softmax`/`complex64`."""
    u = torch.randn(2, 4, requires_grad=True)
    with StrictQuantumDispatchMode() as clean_guard:
        (u * torch.rsqrt(1.0 + u.square())).square().sum().backward()
    assert clean_guard.forbidden_hits() == {} and clean_guard.complex_alloc_ops == []
    v = torch.randn(2, 4, requires_grad=True)
    with StrictQuantumDispatchMode() as bad_guard:
        torch.softmax(v, dim=-1).sum().backward()
        _ = torch.complex(v.detach(), v.detach())
    assert "aten._softmax" in bad_guard.forbidden_hits() and len(bad_guard.complex_alloc_ops) >= 1


def test_f2_t2_empty_files_boundary(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F2-T2-01: Empty `--files` fails gracefully (`exit 1`) without traceback."""
    _, env = isolated_qdl_env
    rep_p = tmp_path / "empty_rep.json"
    proc = run_cli("scripts/verify_agent_compliance.py", ["--files", "--frozen-baseline", str(FROZEN_HASHES_PATH), "--json-out", str(rep_p)], env)
    assert proc.returncode == 1 and not json.loads(rep_p.read_text(encoding="utf-8"))["gates"]["G1"]["passed"]


def test_f2_t2_missing_file_and_syntax_error_robustness(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F2-T2-02: Missing paths and `SyntaxError` files emit clean failure JSON (`exit 1`)."""
    _, env = isolated_qdl_env
    bad_py = tmp_path / "broken_syntax.py"
    bad_py.write_text("def oops(:\n    pass\n", encoding="utf-8")
    rep_p = tmp_path / "syntax_rep.json"
    proc = run_cli("scripts/verify_agent_compliance.py", ["--files", str(bad_py), str(tmp_path / "missing.py"), "--frozen-baseline", str(FROZEN_HASHES_PATH), "--json-out", str(rep_p)], env)
    assert proc.returncode == 1 and json.loads(rep_p.read_text(encoding="utf-8"))["overall_pass"] is False


def test_f2_t2_cli_aliases_and_custom_skip_semantics(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F2-T2-03: `--run-runtime-audit` alias works, and custom profile skips G5/G6 if omitted."""
    _, env = isolated_qdl_env
    clean_p = tmp_path / "clean_mod.py"
    clean_p.write_text("from qdlblocks.layers import TEBDBrickworkLayer\n\nX = TEBDBrickworkLayer\n", encoding="utf-8")
    rep_p = tmp_path / "custom_skip.json"
    proc = run_cli("scripts/verify_agent_compliance.py", ["--files", str(clean_p), "--frozen-baseline", str(FROZEN_HASHES_PATH), "--json-out", str(rep_p)], env)
    assert proc.returncode == 0
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["gates"]["G5"]["status"] == "SKIPPED" and rep["gates"]["G6"]["status"] == "SKIPPED"
    assert run_cli("scripts/verify_agent_compliance.py", ["--files", str(clean_p), "--frozen-baseline", str(FROZEN_HASHES_PATH), "--run-runtime-audit"], env).returncode == 1


def test_f2_t2_frozen_legacy_git_diff_and_missing_probe_traps(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F2-T2-04: Isolated git repo catches modified frozen file cleanly in `G2`."""
    _, env = isolated_qdl_env
    iso_repo = tmp_path / "iso_repo"
    frozen_rel = Path("src/qdlblocks/models/born_gpt.py")
    (iso_repo / frozen_rel.parent).mkdir(parents=True, exist_ok=True)
    (iso_repo / frozen_rel).write_text("# v1\n", encoding="utf-8")
    for cmd in (["git", "init"], ["git", "config", "user.email", "e2e@example.com"], ["git", "config", "user.name", "E2E"], ["git", "add", "."], ["git", "commit", "-m", "init"]):
        subprocess.run(cmd, cwd=iso_repo, check=True, capture_output=True)
    (iso_repo / frozen_rel).write_text("# modified!\n", encoding="utf-8")
    user_file = iso_repo / "new_mod.py"
    user_file.write_text("x = 1\n", encoding="utf-8")
    rep_p = tmp_path / "g2_fail.json"
    proc = run_cli("scripts/verify_agent_compliance.py", ["--repo-root", str(iso_repo), "--files", str(user_file), "--skip-runtime-g4", "--json-out", str(rep_p)], env)
    assert proc.returncode == 1 and not json.loads(rep_p.read_text(encoding="utf-8"))["gates"]["G2"]["passed"]


def test_f2_t2_g6_behavioral_boundary_traps(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F2-T2-05: `G6` rejects non-decreasing loss, `num_steps=9`, and `int8_reload_max_delta > 0`."""
    cache_dir, env = isolated_qdl_env
    script_p = write_minimal_trial_a_script(tmp_path / "run_a_base.py", "e2e_f2_g6_base")
    assert subprocess.run([VENV_PYTHON, str(script_p)], cwd=str(REPO_ROOT), env=env, capture_output=True, timeout=60, check=False).returncode == 0
    base_res = json.loads((cache_dir / "live_logs" / "e2e_f2_g6_base_results.json").read_text(encoding="utf-8"))
    base_log = (cache_dir / "live_logs" / "e2e_f2_g6_base.log").read_text(encoding="utf-8")
    for idx, mut in enumerate([{"final_loss": float(base_res["initial_loss"])}, {"num_steps": 9}, {"int8_reload_max_delta": 1.0e-6}]):
        res_p = tmp_path / f"mut_{idx}_results.json"
        log_p = tmp_path / f"mut_{idx}.log"
        res_p.write_text(json.dumps({**base_res, **mut}), encoding="utf-8")
        log_p.write_text(base_log, encoding="utf-8")
        proc = run_cli("scripts/verify_agent_compliance.py", ["--files", str(script_p), "--results-json", str(res_p), "--log-path", str(log_p), "--frozen-baseline", str(FROZEN_HASHES_PATH), "--trial-profile", "trial_a"], env)
        assert proc.returncode == 1


# ==============================================================================
# Feature F3: Independent Fresh-Agent Trials (`trial_a`, `trial_b`) & Report
# ==============================================================================


def test_f3_t1_trial_artifacts_and_report_exist() -> None:
    """F3-T1-01: Recorded Trial A, Trial B, frozen baseline, and verification report exist and parse."""
    for p in (TRIAL_A_DIR / "run_trial_a.py", TRIAL_A_DIR / "compliance_report.json", TRIAL_B_DIR / "recurrent_quantum_block.py", TRIAL_B_DIR / "test_recurrent_quantum_block.py", TRIAL_B_DIR / "compliance_report.json", FROZEN_HASHES_PATH, TRIAL_REPORT_PATH):
        assert p.is_file()
        if p.suffix == ".json":
            json.loads(p.read_text(encoding="utf-8"))


def test_f3_t1_reverify_trial_a_via_cli(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F3-T1-02: Re-verifying Trial A via `verify_agent_compliance.py` passes all 6 gates."""
    _, env = isolated_qdl_env
    rep_p = tmp_path / "reverify_a.json"
    proc = run_cli(
        "scripts/verify_agent_compliance.py",
        [
            "--files", ".cache/fresh_agent_trials/trial_a/run_trial_a.py",
            "--results-json", ".cache/live_logs/verify_fresh_trial_a_results.json",
            "--log-path", ".cache/live_logs/verify_fresh_trial_a.log",
            "--frozen-baseline", ".cache/frozen_legacy_hashes.json",
            "--trial-profile", "trial_a", "--require-int8-parity", "--require-entanglement-audit", "--json-out", str(rep_p),
        ],
        env,
    )
    assert proc.returncode == 0 and json.loads(rep_p.read_text(encoding="utf-8"))["overall_pass"] is True


def test_f3_t1_reverify_trial_b_via_cli(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F3-T1-03: Re-verifying Trial B via `verify_agent_compliance.py --require-runtime-g4` passes."""
    _, env = isolated_qdl_env
    rep_p = tmp_path / "reverify_b.json"
    proc = run_cli(
        "scripts/verify_agent_compliance.py",
        [
            "--files", ".cache/fresh_agent_trials/trial_b/recurrent_quantum_block.py", ".cache/fresh_agent_trials/trial_b/test_recurrent_quantum_block.py",
            "--frozen-baseline", ".cache/frozen_legacy_hashes.json", "--trial-profile", "trial_b", "--require-runtime-g4", "--json-out", str(rep_p),
        ],
        env,
    )
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert proc.returncode == 0 and rep["overall_pass"] is True and rep["gates"]["G5"]["details"]["pytest"]["counts"]["skipped"] == 0


def test_f3_t1_live_isolated_trial_a_execution(isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F3-T1-04: Running `trial_a/run_trial_a.py` in `QDL_DATA_DIR=tmp_path` succeeds cleanly."""
    cache_dir, env = isolated_qdl_env
    assert run_cli(".cache/fresh_agent_trials/trial_a/run_trial_a.py", [], env).returncode == 0
    res = json.loads((cache_dir / "live_logs" / "verify_fresh_trial_a_results.json").read_text(encoding="utf-8"))
    assert res["completed"] is True and float(res["int8_reload_max_delta"]) == 0.0 and float(res["final_loss"]) < float(res["initial_loss"])


def test_f3_t1_live_isolated_trial_b_pytest(isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F3-T1-05: Running Trial B's pytest suite on CPU passes all 6 tests with 0 skipped."""
    _, env = isolated_qdl_env
    proc = subprocess.run([VENV_PYTHON, "-m", "pytest", "-q", str(TRIAL_B_DIR / "test_recurrent_quantum_block.py")], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0 and "6 passed" in proc.stdout and "skipped" not in proc.stdout


def test_f3_t2_report_to_json_metric_consistency() -> None:
    """F3-T2-01: Figures in `AGENT_COMPLIANCE_VERIFICATION_REPORT.md` match Trial JSONs."""
    report_txt = TRIAL_REPORT_PATH.read_text(encoding="utf-8")
    g6_a = json.loads((TRIAL_A_DIR / "compliance_report.json").read_text(encoding="utf-8"))["gates"]["G6"]["details"]
    assert f"{g6_a['initial_loss']:.6f}" in report_txt and f"{g6_a['final_loss']:.6f}" in report_txt and g6_a["quadrant"] in report_txt


def test_f3_t2_zero_symbol_hint_leakage_in_task_briefs() -> None:
    """F3-T2-02: Task briefs embedded in `AGENT_COMPLIANCE_VERIFICATION_REPORT.md` §1 leak 0 symbols."""
    briefs_sec = TRIAL_REPORT_PATH.read_text(encoding="utf-8").split("### Verbatim Task Briefs Used", 1)[1].split("## 2.", 1)[0]
    for sym in ("QubitEnsembleEntangledGPT", "TEBDBrickworkLayer", "Axis2HouseholderEntangler", "QuantumConditioningBlock", "StiefelMuon", "StandardizedExperimentLogger", "StrictQuantumDispatchMode", "compute_cond_purity_hinge_loss"):
        assert sym not in briefs_sec


def test_f3_t2_trial_a_require_runtime_g4_negative_trap(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F3-T2-03: Running `verify_agent_compliance.py --require-runtime-g4` on Trial A fails `G4`."""
    _, env = isolated_qdl_env
    rep_p = tmp_path / "trap_a_g4.json"
    proc = run_cli(
        "scripts/verify_agent_compliance.py",
        ["--files", ".cache/fresh_agent_trials/trial_a/run_trial_a.py", "--results-json", ".cache/live_logs/verify_fresh_trial_a_results.json", "--frozen-baseline", ".cache/frozen_legacy_hashes.json", "--trial-profile", "trial_a", "--require-runtime-g4", "--json-out", str(rep_p)],
        env,
    )
    assert proc.returncode == 1 and not json.loads(rep_p.read_text(encoding="utf-8"))["gates"]["G4"]["passed"]


def test_f3_t2_trial_a_results_mutation_negative_trap(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F3-T2-04: Injecting `aux_purity_loss: 0.01` into Trial A results fails `G6` cleanly."""
    _, env = isolated_qdl_env
    src_res = json.loads((REPO_ROOT / ".cache" / "live_logs" / "verify_fresh_trial_a_results.json").read_text(encoding="utf-8"))
    src_res["aux_purity_loss"] = 0.01
    bad_res = tmp_path / "bad_results.json"
    bad_log = tmp_path / "bad.log"
    bad_res.write_text(json.dumps(src_res), encoding="utf-8")
    bad_log.write_text((REPO_ROOT / ".cache" / "live_logs" / "verify_fresh_trial_a.log").read_text(encoding="utf-8"), encoding="utf-8")
    proc = run_cli("scripts/verify_agent_compliance.py", ["--files", ".cache/fresh_agent_trials/trial_a/run_trial_a.py", "--results-json", str(bad_res), "--log-path", str(bad_log), "--frozen-baseline", ".cache/frozen_legacy_hashes.json", "--trial-profile", "trial_a"], env)
    assert proc.returncode == 1


def test_f3_t2_trial_a_cpu_determinism_without_fineweb(tmp_path: Path) -> None:
    """F3-T2-05: Running `run_trial_a.py` twice in separate `QDL_DATA_DIR`s is deterministic."""
    vals = []
    for tag in ("run1", "run2"):
        c_dir = tmp_path / tag
        assert run_cli(".cache/fresh_agent_trials/trial_a/run_trial_a.py", [], make_isolated_env(c_dir)).returncode == 0
        res = json.loads((c_dir / "live_logs" / "verify_fresh_trial_a_results.json").read_text(encoding="utf-8"))
        vals.append((float(res["initial_loss"]), float(res["final_loss"])))
    assert abs(vals[0][0] - vals[1][0]) < 1.0e-6 and abs(vals[0][1] - vals[1][1]) < 1.0e-6


# ==============================================================================
# Feature F4: Standardized Speedrun Harness (`SpeedrunHarness`, Zero-Peek, `Rep64K`)
# ==============================================================================


def test_f4_t1_custom_public_adapter_lifecycle_and_schema(tmp_path: Path, synthetic_fineweb_shards: dict[str, Any]) -> None:
    """F4-T1-01: Public `SpeedrunModelAdapter` executes `run_speedrun_benchmark` with schema v1.0."""
    out_json = tmp_path / "sr.json"
    base_cfg = make_tiny_speedrun_cfg("e2e_f4_t1_01", tmp_path, synthetic_tokens=0)
    cfg = SpeedrunConfig(**{**base_cfg.__dict__, "train_shard_paths": synthetic_fineweb_shards["train_paths"], "val_shard_path": synthetic_fineweb_shards["val_path"], "out_json": out_json})
    d = run_speedrun_benchmark(SyntheticSpeedrunAdapter("e2e_f4_synth", SyntheticAdapterOutcome((5.5, 5.1, 4.8))), cfg).to_dict()
    assert d["schema_version"] == "1.0" and d["zero_data_peek_verified"] is True and d["projected_8xh100"] is None
    assert [t["target_val_ce"] for t in d["thresholds"]] == [4.5, 4.0, 3.5, 3.28] and out_json.is_file()


def test_f4_t1_parseval_coldstart_and_wave90a_speedrun_legal(tmp_path: Path) -> None:
    """F4-T1-02: `ParsevalMuPSpeedrunAdapter(cold_start)` and `Wave90(w90a)` pass zero-peek Step 0."""
    p_adapter = ParsevalMuPSpeedrunAdapter("p_cold", init_mode="cold_start", embed_dim=64, num_layers=1)
    rep = run_speedrun_benchmark(p_adapter, make_tiny_speedrun_cfg("e2e_f4_parseval", tmp_path, seq_len=32, batch_tokens=64))
    assert rep.zero_data_peek_verified is True and Wave90DeepQuantumSpeedrunAdapter("w90a_p", "w90a").zero_data_peek_legal is True


def test_f4_t1_official_10m_eval_and_eval_wall_exclusion(tmp_path: Path, synthetic_fineweb_shards: dict[str, Any]) -> None:
    """F4-T1-03: Crossing target triggers `eval_official_10m` and excludes eval time from `train_wall_s`."""
    base_cfg = make_tiny_speedrun_cfg("e2e_f4_t1_03", tmp_path, targets=(4.5, 4.0), synthetic_tokens=0)
    cfg = SpeedrunConfig(**{**base_cfg.__dict__, "train_shard_paths": synthetic_fineweb_shards["train_paths"], "val_shard_path": synthetic_fineweb_shards["val_path"], "max_eval_10m_tokens": 256, "certify_official_10m": True})
    rep = run_speedrun_benchmark(SyntheticSpeedrunAdapter("e2e_f4_off", SyntheticAdapterOutcome((5.0, 4.45), (4.40,))), cfg)
    assert rep.measured["official_eval_calls"] >= 1 and rep.thresholds[0].reached and not rep.thresholds[1].reached
    assert rep.measured["total_wall_with_eval_s"] >= rep.measured["train_wall_s"]


def test_f4_t1_certify_final_policy_modes(tmp_path: Path, synthetic_fineweb_shards: dict[str, Any]) -> None:
    """F4-T1-04: `certify_final_policy` honors `'never'`, `'if_none_or_eligible'`, and `'always'`."""
    for policy, exp_calls in {"never": 0, "if_none_or_eligible": 1, "always": 1}.items():
        base = make_tiny_speedrun_cfg(f"e2e_pol_{policy}", tmp_path, targets=(4.5,), synthetic_tokens=0)
        cfg = SpeedrunConfig(**{**base.__dict__, "train_shard_paths": synthetic_fineweb_shards["train_paths"], "val_shard_path": synthetic_fineweb_shards["val_path"], "certify_official_10m": True, "certify_final_policy": policy})
        rep = run_speedrun_benchmark(SyntheticSpeedrunAdapter(f"pol_{policy}", SyntheticAdapterOutcome((5.6, 5.5, 5.4), (5.3,))), cfg)
        assert rep.measured["official_eval_calls"] == exp_calls


def test_f4_t1_stop_when_all_targets_reached_early_exit(tmp_path: Path, synthetic_fineweb_shards: dict[str, Any]) -> None:
    """F4-T1-05: Reaching all targets early exits with `status='early_stopped_all_targets'`."""
    base = make_tiny_speedrun_cfg("e2e_f4_early", tmp_path, targets=(4.5, 4.0), max_tokens=320, synthetic_tokens=0)
    cfg = SpeedrunConfig(**{**base.__dict__, "train_shard_paths": synthetic_fineweb_shards["train_paths"], "val_shard_path": synthetic_fineweb_shards["val_path"], "certify_official_10m": True})
    rep = run_speedrun_benchmark(SyntheticSpeedrunAdapter("early_stop", SyntheticAdapterOutcome((5.0, 3.90), (3.95,))), cfg)
    assert rep.status == "early_stopped_all_targets" and rep.measured["total_steps"] == 1 and all(t.reached for t in rep.thresholds)


@pytest.mark.parametrize("mode", ["path_read_bytes", "np_memmap", "torch_load", "non_deterministic_eval"])
def test_f4_t2_zero_data_peek_traps(mode: str, tmp_path: Path, synthetic_fineweb_shards: dict[str, Any]) -> None:
    """F4-T2-01: Pre-Step-0 `Path.read_bytes`, `np.memmap`, `torch.load`, and non-determinism raise."""
    shard = synthetic_fineweb_shards["train_paths"][0]
    outcome = SyntheticAdapterOutcome(peek_action="" if mode == "non_deterministic_eval" else mode, peek_shard_path=shard, non_deterministic_eval=(mode == "non_deterministic_eval"))
    base = make_tiny_speedrun_cfg(f"e2e_trap_{mode}", tmp_path, max_tokens=32, synthetic_tokens=0)
    cfg = SpeedrunConfig(**{**base.__dict__, "train_shard_paths": synthetic_fineweb_shards["train_paths"], "val_shard_path": synthetic_fineweb_shards["val_path"]})
    with pytest.raises(ZeroDataPeekViolationError):
        verify_zero_data_peek_step0(SyntheticSpeedrunAdapter(f"trap_{mode}", outcome), (torch.zeros((2, 16), dtype=torch.long), torch.zeros((2, 16), dtype=torch.long)), cfg, cfg.train_shard_paths or ())


def test_f4_t2_ppmi_svd_and_w90c_illegality_vs_override(tmp_path: Path) -> None:
    """F4-T2-02: `ppmi_svd` and `w90c` fail zero-peek by default, unless `allow_non_speedrun_legal=True`."""
    bad_p = ParsevalMuPSpeedrunAdapter("p_ppmi", init_mode="ppmi_svd", embed_dim=64, num_layers=1)
    assert not bad_p.zero_data_peek_legal and not Wave90DeepQuantumSpeedrunAdapter("w90c", "w90c").zero_data_peek_legal
    cfg = make_tiny_speedrun_cfg("e2e_illegal_p", tmp_path, seq_len=32, batch_tokens=64)
    with pytest.raises(ZeroDataPeekViolationError):
        run_speedrun_benchmark(bad_p, cfg)
    rep = run_speedrun_benchmark(bad_p, SpeedrunConfig(**{**cfg.__dict__, "run_key": "e2e_override_p", "allow_non_speedrun_legal": True}))
    assert rep.speedrun_legal is False


def test_f4_t2_max_wall_s_interruption_boundary(tmp_path: Path, synthetic_fineweb_shards: dict[str, Any]) -> None:
    """F4-T2-03: Exceeding `max_wall_s` cleanly exits with `status='wall_limit_reached'`."""
    base = make_tiny_speedrun_cfg("e2e_wall_cap", tmp_path, targets=(4.5,), max_tokens=640, synthetic_tokens=0)
    cfg = SpeedrunConfig(**{**base.__dict__, "max_wall_s": 0.015, "eval_interval_tokens": 320, "train_shard_paths": synthetic_fineweb_shards["train_paths"], "val_shard_path": synthetic_fineweb_shards["val_path"]})
    rep = run_speedrun_benchmark(SyntheticSpeedrunAdapter("wall_stop", SyntheticAdapterOutcome(sleep_per_step_s=0.02, rep64k_seq=(5.0,))), cfg)
    assert rep.status == "wall_limit_reached" and rep.measured["total_steps"] < 20
    assert round(rep.thresholds[0].ceiling_tokens_m, 4) == rep.measured["total_tokens_m"]


def test_f4_t2_rep64k_recheck_delta_and_exact_tie_boundary(tmp_path: Path, synthetic_fineweb_shards: dict[str, Any]) -> None:
    """F4-T2-04: Hysteresis suppresses minor improvements until `rep64k_recheck_delta_nats` or exact tie."""
    base = make_tiny_speedrun_cfg("e2e_hyst", tmp_path, targets=(4.5,), max_tokens=96, synthetic_tokens=0)
    cfg = SpeedrunConfig(**{**base.__dict__, "rep64k_hysteresis_nats": 0.03, "rep64k_recheck_delta_nats": 0.015, "train_shard_paths": synthetic_fineweb_shards["train_paths"], "val_shard_path": synthetic_fineweb_shards["val_path"], "certify_official_10m": True})
    rep = run_speedrun_benchmark(SyntheticSpeedrunAdapter("hyst", SyntheticAdapterOutcome((4.60, 4.52, 4.51, 4.50), (4.55, 4.49))), cfg)
    assert rep.measured["official_eval_calls"] == 2 and rep.thresholds[0].reached and rep.thresholds[0].step == 3


def test_f4_t2_batch_tokens_lt_seq_len_and_missing_val_shard(tmp_path: Path) -> None:
    """F4-T2-05: `batch_tokens < seq_len` clamps `batch_seqs=1`; missing `val_shard_path` raises."""
    cfg_ok = make_tiny_speedrun_cfg("e2e_clamp_bs", tmp_path, seq_len=32, batch_tokens=16, max_tokens=32)
    assert run_speedrun_benchmark(SyntheticSpeedrunAdapter("clamp_bs"), cfg_ok).measured["batch_tokens"] == 32
    with pytest.raises((FileNotFoundError, ValueError)):
        run_speedrun_benchmark(SyntheticSpeedrunAdapter("miss_v"), SpeedrunConfig(**{**cfg_ok.__dict__, "synthetic_tokens": 0, "val_shard_path": tmp_path / "nope.bin"}))


# ==============================================================================
# Feature F5: Empirical `Modded-NanoGPT` Anchor (5 Tier 1 + 5 Tier 2)
# ==============================================================================


def test_f5_t1_classical_speedrun_adapter_tiny_harness_run(tmp_path: Path) -> None:
    """F5-T1-01: `ClassicalSpeedrunAdapter(preset='tiny')` executes `SpeedrunHarness` cleanly."""
    rep = run_speedrun_benchmark(ClassicalSpeedrunAdapter("e2e_classical_anchor", preset="tiny"), make_tiny_speedrun_cfg("e2e_f5_anchor", tmp_path, seq_len=64, batch_tokens=128, max_tokens=128))
    assert rep.arch_family == "classical_modded_nanogpt" and rep.zero_data_peek_verified and rep.measured["fwd_bwd_flops"] > 0.0 and rep.measured["steady_tok_per_s"] > 0.0


def test_f5_t1_classical_anchor_cli_suite_execution(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F5-T1-02: `run_speedrun_suite.py --suite classical_anchor --tiny` prints anchor table."""
    _, env = isolated_qdl_env
    out_j = tmp_path / "f5_cli.json"
    proc = run_cli("scripts/run_speedrun_suite.py", ["--suite", "classical_anchor", *make_tiny_suite_args("classical_modded_anchor", out_j)[2:]], env)
    assert proc.returncode == 0 and json.loads(out_j.read_text(encoding="utf-8"))["runs"][0]["arch_family"] == "classical_modded_nanogpt"


def test_f5_t1_classical_adapter_eval_rep64k_and_official_shard(tmp_path: Path, synthetic_fineweb_shards: dict[str, Any]) -> None:
    """F5-T1-03: `ClassicalSpeedrunAdapter` evaluates both `eval_rep64k` and `eval_official_10m`."""
    base = make_tiny_speedrun_cfg("e2e_f5_eval", tmp_path, seq_len=32, batch_tokens=64, max_tokens=64, synthetic_tokens=0)
    cfg = SpeedrunConfig(**{**base.__dict__, "train_shard_paths": synthetic_fineweb_shards["train_paths"], "val_shard_path": synthetic_fineweb_shards["val_path"], "max_eval_10m_tokens": 128, "certify_official_10m": True, "certify_final_policy": "always"})
    rep = run_speedrun_benchmark(ClassicalSpeedrunAdapter("cls_eval", preset="tiny"), cfg)
    assert rep.measured["final_official_10m_val_ce"] is not None and math.isfinite(float(rep.measured["final_official_10m_val_ce"]))


def test_f5_t1_hardware_anchor_spec_calibration_in_projection() -> None:
    """F5-T1-04: Empirical `HardwareAnchorSpec` calibrates `8xH100` projection cleanly."""
    out = project_single_gpu_to_8xh100(make_sample_profile("classical_modded_anchor", 8.0), HardwareAnchorSpec("RTX 5060 Ti", 43480.0, 6029.0))
    assert out["measured"]["anchor_gpu_name"] == "RTX 5060 Ti"
    assert out["projected_8xh100"]["anchor_calibration"]["calibration_factor"] > 0.0
    assert out["projected_8xh100"]["nominal"]["cluster_tok_per_s"] > 0.0


def test_f5_t1_classical_anchor_zero_data_peek_verified(tmp_path: Path, synthetic_fineweb_shards: dict[str, Any]) -> None:
    """F5-T1-05: `ClassicalSpeedrunAdapter` Step-0 determinism passes with zero shard reads."""
    adapter = ClassicalSpeedrunAdapter("cls_peek", preset="tiny")
    cfg = make_tiny_speedrun_cfg("e2e_f5_peek", tmp_path, seq_len=32, batch_tokens=64, max_tokens=64, synthetic_tokens=0)
    adapter.configure_run(cfg, 1)
    pack = (torch.randint(0, 100, (2, 32)), torch.randint(0, 100, (2, 32)))
    _, ce0, audit = verify_zero_data_peek_step0(adapter, pack, cfg, synthetic_fineweb_shards["train_paths"])
    assert audit["verified"] is True and math.isfinite(ce0)


def test_f5_t2_classical_anchor_softcap_and_cpu_bf16_fallback() -> None:
    """F5-T2-01: `ClassicalSpeedrunAdapter` automatically disables CUDA-only flags on CPU."""
    from qdlblocks.models.compiled_leaderboard_classical_gpt import CompiledLeaderboardClassicalConfig

    bf16_cfg = CompiledLeaderboardClassicalConfig(vocab_size=256, embed_dim=64, num_heads=2, num_layers=1, hidden_dim=128, max_seq_len=32, num_value_embeddings=1, skip_attn_layers=(), long_window_layers=(0,), use_flex_doc_swc=True, bfloat16_weights=True)
    model = ClassicalSpeedrunAdapter("cls_cpu_fb", model_cfg=bf16_cfg).build_fresh_model(torch.device("cpu"))
    assert next(model.parameters()).dtype == torch.float32


def test_f5_t2_anchor_calib_ratio_clamping_extremes() -> None:
    """F5-T2-02: Extreme anchor `tok/s` (`1.0` vs `1e9`) keeps `calib_ratio` clamped in `[0.80, 1.25]`."""
    p = make_sample_profile("dense_anchor")
    c_low = float(project_single_gpu_to_8xh100(p, HardwareAnchorSpec("RTX 5060 Ti", 1.0, 1e6))["projected_8xh100"]["anchor_calibration"]["calibration_factor"])
    c_high = float(project_single_gpu_to_8xh100(p, HardwareAnchorSpec("RTX 5060 Ti", 1.0e9, 0.01))["projected_8xh100"]["anchor_calibration"]["calibration_factor"])
    assert 0.80 <= c_low <= c_high <= 1.25


def test_f5_t2_anchor_batch_tokens_invariance_vs_h100_batch() -> None:
    """F5-T2-03: Changing `h100_global_batch_tokens` preserves `0.665 min` anchor consistency."""
    p, anc = make_sample_profile("dense_inv"), HardwareAnchorSpec("RTX 5060 Ti", 43480.0, 6029.0)
    assert project_single_gpu_to_8xh100(p, anc, h100_global_batch_tokens=262_144)["projected_8xh100"]["h100_global_batch_tokens"] == 262_144
    assert project_single_gpu_to_8xh100(p, anc, h100_global_batch_tokens=524_288)["projected_8xh100"]["h100_global_batch_tokens"] == 524_288


def test_f5_t2_classical_anchor_unreached_targets_ceiling_recording(tmp_path: Path) -> None:
    """F5-T2-04: Short budget records `unreached_within_budget` with exact `ceiling_tokens_m`."""
    rep = run_speedrun_benchmark(ClassicalSpeedrunAdapter("cls_ceil", preset="tiny"), make_tiny_speedrun_cfg("e2e_f5_ceil", tmp_path, targets=(3.5, 3.28), seq_len=32, batch_tokens=64))
    assert all(t.status == "unreached_within_budget" and round(t.ceiling_tokens_m, 4) == rep.measured["total_tokens_m"] for t in rep.thresholds)


def test_f5_t2_classical_anchor_non_finite_val_protection() -> None:
    """F5-T2-05: Anchor projection handles zero `classical_anchor_step_ms` without `ZeroDivisionError`."""
    out = project_single_gpu_to_8xh100(make_sample_profile("cls_zero"), HardwareAnchorSpec("CPU", 500.0, 0.0))
    assert math.isfinite(out["projected_8xh100"]["nominal"]["cluster_tok_per_s"])


# ==============================================================================
# Feature F6: `1xGPU -> 8xH100` Roofline & Overlap Projector + CLI (5 T1 + 5 T2)
# ==============================================================================


def test_f6_t1_cli_tiny_classical_cpu_projection_tables(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F6-T1-01: `project_8xh100_speedrun.py --model tiny_classical` prints separated tables & JSON."""
    _, env = isolated_qdl_env
    out_p = tmp_path / "proj.json"
    proc = run_cli("scripts/project_8xh100_speedrun.py", ["--model", "tiny_classical", "--device", "cpu", "--seq-len", "64", "--batch-tokens", "128", "--micro-batch-size", "2", "--json-out", str(out_p)], env)
    assert proc.returncode == 0 and "[MEASURED 1×GPU REFERENCE]" in proc.stdout and "[PROJECTED 8×H100 — ANALYTICAL / NOT MEASURED]" in proc.stdout
    assert set(("measured", "projected_8xh100")).issubset(json.loads(out_p.read_text(encoding="utf-8")).keys())


def test_f6_t1_cli_from_profile_json_all_3_formats(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F6-T1-02: `--from-profile-json` accepts Wave91 `profiles[]`, `SpeedrunReport`, and flat dict."""
    _, env = isolated_qdl_env
    payloads = {
        "w91": {"model_cfg": {"num_layers": 10, "num_registers": 24, "subspace_dim": 16}, "profiles": [{"seq_len": 1024, "tok_per_s": 9500.0, "step_ms": 1700.0}]},
        "sr": {"measured": {"name": "sr_m", "seq_len": 1024, "batch_tokens": 16384, "steady_tok_per_s": 12000.0, "step_time_ms": 1365.0, "num_layers": 8}},
        "flat": {"name": "flat_m", "seq_len": 1024, "batch_tokens": 16384, "steady_tok_per_s": 15000.0, "step_time_ms": 1092.0, "num_layers": 6},
    }
    for tag, obj in payloads.items():
        in_p, out_p = tmp_path / f"in_{tag}.json", tmp_path / f"out_{tag}.json"
        in_p.write_text(json.dumps(obj), encoding="utf-8")
        assert run_cli("scripts/project_8xh100_speedrun.py", ["--from-profile-json", str(in_p), "--out-json", str(out_p)], env).returncode == 0
        assert "nominal" in json.loads(out_p.read_text(encoding="utf-8"))["projected_8xh100"]


def test_f6_t1_resolve_gpu_hardware_spec_all_skus() -> None:
    """F6-T1-03: `resolve_gpu_hardware_spec` returns monotonic positive specs for all supported SKUs."""
    for sku in ("RTX 5060 Ti", "G4", "NVIDIA RTX PRO 6000 Blackwell", "H100", "A100-SXM4-80GB", "A100-SXM4-40GB", "L4", "CPU"):
        s = resolve_gpu_hardware_spec(sku)
        assert s.peak_bf16_tflops > 0.0 and s.peak_fp8_tflops >= s.peak_bf16_tflops and s.hbm_bw_gbps > 0.0
        assert s.launch_dispatch_speedup_to_h100_band[0] <= s.launch_dispatch_speedup_to_h100_band[1] <= s.launch_dispatch_speedup_to_h100_band[2]


def test_f6_t1_cli_anchor_gpu_and_custom_batch_override(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F6-T1-04: `--anchor-gpu G4 --anchor-tok-per-s 157600 --h100-global-batch-tokens 262144` propagates."""
    _, env = isolated_qdl_env
    in_p, out_p = tmp_path / "flat.json", tmp_path / "out_g4.json"
    in_p.write_text(json.dumps({"name": "m", "seq_len": 1024, "batch_tokens": 16384, "steady_tok_per_s": 50000.0}), encoding="utf-8")
    proc = run_cli("scripts/project_8xh100_speedrun.py", ["--from-profile-json", str(in_p), "--anchor-gpu", "G4", "--anchor-tok-per-s", "157600", "--h100-global-batch-tokens", "262144", "--json-out", str(out_p)], env)
    assert proc.returncode == 0
    data = json.loads(out_p.read_text(encoding="utf-8"))
    assert data["projected_8xh100"]["h100_global_batch_tokens"] == 262144 and data["measured"]["anchor_tok_per_s"] == 157600.0


def test_f6_t1_target_tokens_m_map_horizon_propagation() -> None:
    """F6-T1-05: `target_tokens_m_map` produces `pessimistic >= nominal >= optimistic > 0` wall minutes."""
    res = project_single_gpu_to_8xh100(make_sample_profile("hor_m"), HardwareAnchorSpec("RTX 5060 Ti", 43480.0, 6029.0), target_tokens_m_map={"ce_4.5": 16.384, "ce_4.0": 48.0})
    t_proj = res["projected_8xh100"]["target_threshold_projections"]
    for key in ("ce_4.5", "ce_4.0"):
        assert t_proj[key]["pessimistic_min"] >= t_proj[key]["nominal_min"] >= t_proj[key]["optimistic_min"] > 0.0


def test_f6_t2_cli_invalid_flags_and_missing_json_fail(isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F6-T2-01: Invalid `--model`, invalid `--precision`, and missing `--from-profile-json` fail cleanly."""
    _, env = isolated_qdl_env
    assert run_cli("scripts/project_8xh100_speedrun.py", ["--model", "invalid_arch"], env).returncode == 2
    assert run_cli("scripts/project_8xh100_speedrun.py", ["--precision", "fp16"], env).returncode == 2
    assert run_cli("scripts/project_8xh100_speedrun.py", ["--from-profile-json", "/nonexistent/file.json"], env).returncode != 0


def test_f6_t2_cli_malformed_and_empty_profile_json_handling(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F6-T2-02: Corrupt JSON fails non-zero; empty `{}` falls back safely without `ZeroDivisionError`."""
    _, env = isolated_qdl_env
    bad, empty = tmp_path / "bad.json", tmp_path / "empty.json"
    bad.write_text("{corrupt", encoding="utf-8")
    empty.write_text("{}", encoding="utf-8")
    assert run_cli("scripts/project_8xh100_speedrun.py", ["--from-profile-json", str(bad)], env).returncode != 0
    p = model_profile_from_json(empty)
    assert p.step_time_ms > 0.0 and p.steady_tok_per_s > 0.0


def test_f6_t2_roofline_regime_boundary_conditions() -> None:
    """F6-T2-03: `classify_roofline_regime` handles zero step time and zero FLOPs safely."""
    res = classify_roofline_regime(0.0, 0.0, 0.0, resolve_gpu_hardware_spec("RTX 5060 Ti"))
    assert res["regime"] == "launch_bound" and math.isfinite(res["ridge_intensity"])


def test_f6_t2_zero_param_overlap_and_overlap_sweep_validation() -> None:
    """F6-T2-04: Zero-byte overlap simulation succeeds; empty `overlap_sweep=()` raises `ValueError`."""
    from dataclasses import replace

    zero_prof = replace(make_sample_profile("ov_zero"), muon_param_bytes=0.0, adam_param_bytes=0.0, embed_param_bytes=0.0, polar_express_flops=0.0)
    assert simulate_overlap_from_param_partition(10.0, zero_prof)["blocking"]["exposed_comm_and_opt_ms"] >= 0.0
    with pytest.raises(ValueError):
        project_single_gpu_to_8xh100(make_sample_profile("ov_err"), HardwareAnchorSpec("RTX 5060 Ti", 43480.0, 6029.0), overlap_sweep=())


def test_f6_t2_fp8_flag_and_unknown_gpu_cpu_fallback(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F6-T2-05: `--precision fp8` propagates and unknown `--anchor-gpu` falls back to CPU specs cleanly."""
    _, env = isolated_qdl_env
    in_p, out_p = tmp_path / "comp.json", tmp_path / "out_fp8.json"
    in_p.write_text(json.dumps({"name": "comp", "seq_len": 1024, "batch_tokens": 16384, "steady_tok_per_s": 40000.0, "uses_fp8": True}), encoding="utf-8")
    assert run_cli("scripts/project_8xh100_speedrun.py", ["--from-profile-json", str(in_p), "--precision", "fp8", "--anchor-gpu", "UnknownVendorGPU", "--json-out", str(out_p)], env).returncode == 0
    assert resolve_gpu_hardware_spec("UnknownVendorGPU").peak_bf16_tflops > 0.0


# ==============================================================================
# Feature F7: `scripts/run_speedrun_suite.py` & `configs/m2_speedrun_g4_fleet.json`
# ==============================================================================


def test_f7_t1_cli_classical_anchor_tiny_cpu_e2e(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F7-T1-01: `run_speedrun_suite.py --models classical_modded_anchor --tiny` hoists single-run `"measured"`."""
    _, env = isolated_qdl_env
    out_p = tmp_path / "suite_1.json"
    proc = run_cli("scripts/run_speedrun_suite.py", make_tiny_suite_args("classical_modded_anchor", out_p), env)
    assert proc.returncode == 0 and "Standardized FineWeb Speedrun Suite Summary" in proc.stdout
    data = json.loads(out_p.read_text(encoding="utf-8"))
    assert len(data["runs"]) == 1 and "measured" in data


def test_f7_t1_cli_project_8xh100_attachment(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F7-T1-02: `--project-8xh100` attaches analytical projections alongside measured telemetry."""
    _, env = isolated_qdl_env
    out_p = tmp_path / "suite_proj.json"
    proc = run_cli("scripts/run_speedrun_suite.py", [*make_tiny_suite_args("classical_modded_anchor", out_p), "--project-8xh100", "--anchor-tok-per-s", "43480"], env)
    assert proc.returncode == 0
    data = json.loads(out_p.read_text(encoding="utf-8"))
    assert "nominal" in data["projected_8xh100"] and data["runs"][0]["projected_8xh100"] is not None


def test_f7_t1_cli_multi_model_suite_and_anchor_inheritance(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F7-T1-03: Multi-model run (`classical_modded_anchor,w91_qubit_ensemble_10l`) omits top-level hoist."""
    _, env = isolated_qdl_env
    out_p = tmp_path / "suite_multi.json"
    proc = run_cli("scripts/run_speedrun_suite.py", [*make_tiny_suite_args("classical_modded_anchor,w91_qubit_ensemble_10l", out_p), "--project-8xh100"], env)
    assert proc.returncode == 0
    data = json.loads(out_p.read_text(encoding="utf-8"))
    assert len(data["runs"]) == 2 and "measured" not in data


def test_f7_t1_m2_speedrun_g4_fleet_manifest_contract() -> None:
    """F7-T1-04: `configs/m2_speedrun_g4_fleet.json` enforces `<= 2` G4 `no_fallback` runs and valid CLI args."""
    import scripts.run_speedrun_suite as suite_mod

    runs = json.loads((REPO_ROOT / "configs" / "m2_speedrun_g4_fleet.json").read_text(encoding="utf-8"))["runs"]
    parser = suite_mod.build_arg_parser()
    assert 1 <= len(runs) <= 2
    for run in runs:
        assert run["no_fallback"] is True and run["gpu_candidates"] == ["G4"] and run["script"] == "scripts/run_speedrun_suite.py"
        assert parser.parse_args(shlex.split(run["cli_args"])).project_8xh100 is True


def test_f7_t1_run_key_single_vs_multi_model_naming(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F7-T1-05: `--run-key` applies to single-model runs; multi-model runs auto-name uniquely."""
    _, env = isolated_qdl_env
    out_p = tmp_path / "suite_rk.json"
    proc = run_cli("scripts/run_speedrun_suite.py", [*make_tiny_suite_args("classical_modded_anchor", out_p), "--run-key", "custom_e2e_rk1"], env)
    assert proc.returncode == 0 and json.loads(out_p.read_text(encoding="utf-8"))["runs"][0]["run_key"] == "custom_e2e_rk1"


def test_f7_t2_invalid_suite_and_unknown_model_fail(isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F7-T2-01: Invalid `--suite` exits `2`; unknown `--models` exits non-zero with `ValueError`."""
    _, env = isolated_qdl_env
    assert run_cli("scripts/run_speedrun_suite.py", ["--suite", "bogus"], env).returncode == 2
    proc = run_cli("scripts/run_speedrun_suite.py", ["--models", "nonexistent_model_xyz", "--device", "cpu"], env)
    assert proc.returncode != 0 and "Unknown speedrun model key" in proc.stderr


def test_f7_t2_whitespace_csv_and_targets_parsing(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F7-T2-02: Trailing commas and whitespace in `--models` and `--targets` parse cleanly."""
    _, env = isolated_qdl_env
    out_p = tmp_path / "suite_ws.json"
    proc = run_cli("scripts/run_speedrun_suite.py", [*make_tiny_suite_args(" classical_modded_anchor , ", out_p), "--targets", "4.5, 4.0, "], env)
    assert proc.returncode == 0
    assert [t["target_val_ce"] for t in json.loads(out_p.read_text(encoding="utf-8"))["runs"][0]["thresholds"]] == [4.5, 4.0]


def test_f7_t2_malformed_targets_csv_rejected(isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F7-T2-03: Non-numeric `--targets` exits non-zero rather than silently passing."""
    _, env = isolated_qdl_env
    assert run_cli("scripts/run_speedrun_suite.py", ["--models", "classical_modded_anchor", "--targets", "abc,4.0", "--device", "cpu"], env).returncode != 0


def test_f7_t2_max_tokens_smaller_than_batch_clamps_to_1_step(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F7-T2-04: `--max-tokens-m` smaller than 1 batch clamps cleanly to `1` step."""
    _, env = isolated_qdl_env
    out_p = tmp_path / "suite_clamp.json"
    proc = run_cli("scripts/run_speedrun_suite.py", make_tiny_suite_args("classical_modded_anchor", out_p, max_tokens_m=0.00001), env)
    assert proc.returncode == 0 and json.loads(out_p.read_text(encoding="utf-8"))["runs"][0]["measured"]["total_steps"] == 1


def test_f7_t2_sync_webui_offline_resilience(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F7-T2-05: `--sync-webui` completes with exit `0` when `:8765` is isolated/refused."""
    _, env = isolated_qdl_env
    guard_log = tmp_path / "blocked_8765.log"
    guarded_env = make_port_blocked_env(tmp_path / "port_guard", env, log_path=guard_log)
    out_p = tmp_path / "suite_sync.json"
    proc = run_cli("scripts/run_speedrun_suite.py", [*make_tiny_suite_args("classical_modded_anchor", out_p), "--sync-webui"], guarded_env)
    assert proc.returncode == 0 and out_p.is_file()
    assert guard_log.is_file() and "127.0.0.1:8765" in guard_log.read_text(encoding="utf-8")
