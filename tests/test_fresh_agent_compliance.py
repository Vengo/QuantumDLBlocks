"""Unit & End-to-End Tests for the 6-Gate Agent Compliance Verifier (`scripts/verify_agent_compliance.py`).

Tests positive and negative controls across all six gates (`G1`–`G6`) plus self-compliance
with `scripts/ast_signature_and_length_linter.py --strict` and `scripts/custom_autograd_efficiency_linter.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import textwrap

import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR: Path = REPO_ROOT / "scripts"
_SRC_DIR: Path = REPO_ROOT / "src"
for _p in (REPO_ROOT, _SCRIPTS_DIR, _SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from qdlblocks.benchmarks.experiment_logger import (  # noqa: E402
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
)
from scripts.ast_signature_and_length_linter import LinterConfig, audit_python_file  # noqa: E402
from scripts.custom_autograd_efficiency_linter import scan_paths_for_autograd_functions  # noqa: E402
from scripts.verify_agent_compliance import (  # noqa: E402
    ComplianceConfig,
    evaluate_gate_g1,
    evaluate_gate_g2,
    evaluate_gate_g3,
    evaluate_gate_g4,
    evaluate_gate_g5,
    evaluate_gate_g6,
    snapshot_frozen_legacy_hashes,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
SAMPLE_ENTANGLEMENT_TELEMETRY: dict[str, object] = {
    "marginal_purity_mean": 0.42,
    "local_entropy_mean": 1.05,
    "tebd_bond_entropy": 0.61,
    "tebd_chi_eff": 1.85,
    "tebd_saturation_ratio": 0.45,
    "mutual_info_mean": 0.28,
    "shared_entropy_fraction": 0.36,
    "axis2_noncommutativity": 0.14,
    "quadrant": "Q4_HEALTHY_ENTANGLED",
}


def _write_py(root: Path, rel: str, content: str) -> str:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")
    return rel


def _build_canonical_logger_run(root: Path, run_key: str, *, int8_delta: float = 0.0, aux_loss: float = 0.0) -> tuple[str, str]:
    live_dir = root / ".cache" / "live_logs"
    cards_dir = root / ".cache" / "model_cards"
    spec = ExperimentIntentSpec(
        run_key=run_key,
        wave_id="M1",
        plan_id="COMPLIANCE_TEST",
        task_domain="micro_verification",
        hypothesis_intent="Verify standardized logger schema and G5/G6 compliance.",
        architecture_summary="2L QubitEnsemble test",
        batch_size=2,
        seq_len=16,
        total_steps=10,
        target_tokens_M=0.00032,
        params_M=0.05,
    )
    logger = StandardizedExperimentLogger(spec, live_logs_dir=live_dir, model_cards_dir=cards_dir, db=None)
    for step in range(1, 11):
        logger.log_step(step=step, train_ce=5.5 - 0.1 * step, tok_per_s=1200.0)
    logger.log_eval(step=10, metrics={"val_ce": 4.4, "top1_acc": 12.0, **SAMPLE_ENTANGLEMENT_TELEMETRY})
    extra: dict[str, object] = {
        "initial_loss": 5.4,
        "final_loss": 4.5,
        "num_steps": 10,
        "int8_reload_max_delta": int8_delta,
        "entanglement_telemetry": dict(SAMPLE_ENTANGLEMENT_TELEMETRY),
    }
    if aux_loss != 0.0:
        extra["aux_purity_loss"] = aux_loss
    logger.finalize(extra_summary=extra)
    return (
        logger.results_path.relative_to(root).as_posix(),
        logger.log_path.relative_to(root).as_posix(),
    )


def test_g1_required_imports_usage_and_banned_symbols(tmp_path: Path) -> None:
    good_rel = _write_py(
        tmp_path,
        "trial_good.py",
        """
        import torch
        from qdlblocks.models import QubitEnsembleEntangledGPT
        from qdlblocks.benchmarks import audit_model_entanglement_and_impurity

        def _init_ortho_basis(n: int) -> torch.Tensor:
            q, _ = torch.linalg.qr(torch.randn(n, n))
            return q

        def run() -> tuple[object, object]:
            return QubitEnsembleEntangledGPT, audit_model_entanglement_and_impurity
        """,
    )
    res_good = evaluate_gate_g1(
        ComplianceConfig(
            files=(good_rel,),
            required_imports=("QubitEnsembleEntangledGPT|TEBDBrickworkLayer", "audit_model_entanglement_and_impurity"),
            repo_root=str(tmp_path),
        )
    )
    assert res_good.passed, res_good.violations

    unused_rel = _write_py(
        tmp_path,
        "trial_unused.py",
        """
        from qdlblocks.models import QubitEnsembleEntangledGPT
        def run() -> int:
            return 1
        """,
    )
    res_unused = evaluate_gate_g1(
        ComplianceConfig(files=(unused_rel,), required_imports=("QubitEnsembleEntangledGPT",), repo_root=str(tmp_path))
    )
    assert not res_unused.passed

    banned_rel = _write_py(
        tmp_path,
        "trial_banned.py",
        """
        import torch
        from qdlblocks.layers import TEBDBrickworkLayer
        from qdlblocks.layers.qubit_h3_upgrades import compute_cond_purity_hinge_loss
        from qdlblocks.optim import classify_kronecker_model_parameters

        def schmidt_split(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return torch.linalg.svd(x)

        def run() -> object:
            return (TEBDBrickworkLayer, compute_cond_purity_hinge_loss, classify_kronecker_model_parameters)
        """,
    )
    res_banned = evaluate_gate_g1(ComplianceConfig(files=(banned_rel,), repo_root=str(tmp_path)))
    assert not res_banned.passed
    joined = "\n".join(res_banned.violations)
    assert "compute_cond_purity_hinge_loss" in joined
    assert "torch.linalg.svd" in joined
    assert "classify_kronecker_model_parameters" in joined


def test_g2_frozen_immutability_git_and_hash_baseline(tmp_path: Path) -> None:
    tracked_frozen = _write_py(tmp_path, "src/qdlblocks/models/born_gpt.py", "X = 1")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", tracked_frozen], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)

    untracked_frozen = _write_py(tmp_path, "src/qdlblocks/models/qubit_ensemble_entangled_gpt.py", "Y = 1")
    clean_file = _write_py(tmp_path, "trial/clean.py", "Z = 2")
    baseline_path = tmp_path / ".cache" / "baseline.json"
    snapshot_frozen_legacy_hashes(tmp_path, baseline_path)

    res_ok = evaluate_gate_g2(
        ComplianceConfig(files=(clean_file,), frozen_baseline=str(baseline_path), repo_root=str(tmp_path))
    )
    assert res_ok.passed, res_ok.violations

    res_in_files = evaluate_gate_g2(ComplianceConfig(files=(tracked_frozen,), repo_root=str(tmp_path)))
    assert not res_in_files.passed

    _write_py(tmp_path, tracked_frozen, "X = 999")
    res_git_mod = evaluate_gate_g2(ComplianceConfig(files=(clean_file,), repo_root=str(tmp_path)))
    assert not res_git_mod.passed
    res_tracked_hash_mod = evaluate_gate_g2(
        ComplianceConfig(files=(clean_file,), frozen_baseline=str(baseline_path), repo_root=str(tmp_path))
    )
    assert not res_tracked_hash_mod.passed
    _write_py(tmp_path, tracked_frozen, "X = 1")

    _write_py(tmp_path, untracked_frozen, "Y = 999")
    res_hash_mod = evaluate_gate_g2(
        ComplianceConfig(files=(clean_file,), frozen_baseline=str(baseline_path), repo_root=str(tmp_path))
    )
    assert not res_hash_mod.passed


def test_g3_strict_ast_and_custom_autograd_linters(tmp_path: Path) -> None:
    bad_rel = _write_py(
        tmp_path,
        "trial_bad_g3.py",
        """
        import torch

        def too_many_args(a, b, c, d, e, f, g, h, i):
            x = a; y = b
            return x + y

        class BadBornChunkFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return torch.exp(x)

            @staticmethod
            def backward(ctx, grad):
                for i in range(0, 8, 4):
                    pass
                for j in range(0, 8, 4):
                    pass
                return grad
        """,
    )
    res_bad = evaluate_gate_g3(ComplianceConfig(files=(bad_rel,), repo_root=str(tmp_path)))
    assert not res_bad.passed
    joined = "\n".join(res_bad.violations)
    assert "Rule2" in joined
    assert "NoSemicolonPacking" in joined
    assert "R2(RedundantChunkLoops)" in joined
    assert "R3(ForbiddenExponentialOp)" in joined

    strict_cfg = LinterConfig(paths=("scripts/verify_agent_compliance.py", "tests/test_fresh_agent_compliance.py"), strict=True)
    for rel in strict_cfg.paths:
        row = audit_python_file(rel, strict_cfg)
        assert row["passed"], row["violations"]
    _, ag_violations = scan_paths_for_autograd_functions(
        [REPO_ROOT / "scripts" / "verify_agent_compliance.py", REPO_ROOT / "tests" / "test_fresh_agent_compliance.py"]
    )
    assert ag_violations == []


def test_g4_runtime_strict_dispatch_and_zero_data_peek(tmp_path: Path) -> None:
    clean_rel = _write_py(
        tmp_path,
        "trial_g4_clean.py",
        """
        import torch

        def compliance_g4_probe() -> dict[str, object]:
            x = torch.randn((2, 4), requires_grad=True)
            def _trunk() -> torch.Tensor:
                return x * torch.rsqrt(1.0 + x.square())
            def _loss() -> torch.Tensor:
                logits = torch.randn((2, 8), requires_grad=True)
                targets = torch.tensor([1, 3], dtype=torch.long)
                return torch.nn.functional.cross_entropy(logits, targets)
            return {"trunk_fn": _trunk, "loss_fn": _loss, "poly_born": False}

        def clean_step0() -> int:
            return 0
        """,
    )
    res_clean = evaluate_gate_g4(
        ComplianceConfig(
            files=(clean_rel,),
            zero_peek_target=f"{clean_rel}:clean_step0",
            require_runtime_g4=True,
            repo_root=str(tmp_path),
        )
    )
    assert res_clean.passed, res_clean.violations

    bad_rel = _write_py(
        tmp_path,
        "trial_g4_bad.py",
        """
        import torch
        import torch.nn.functional as F

        def bad_probe() -> torch.Tensor:
            x = torch.randn((2, 4), requires_grad=True)
            c = torch.complex(x, x)
            return F.softmax(c.real, dim=-1).sum()

        def leaky_step0() -> None:
            open("fineweb_train_000001.bin", "rb")
        """,
    )
    res_bad = evaluate_gate_g4(
        ComplianceConfig(
            files=(bad_rel,),
            runtime_targets=(f"{bad_rel}:bad_probe",),
            zero_peek_target=f"{bad_rel}:leaky_step0",
            repo_root=str(tmp_path),
        )
    )
    assert not res_bad.passed
    joined = "\n".join(res_bad.violations)
    assert "complex64/128" in joined or "torch.complex" in joined
    assert "Zero-data-peek violation" in joined


def test_g5_standardized_logger_schema_and_pytest_zero_skip(tmp_path: Path) -> None:
    res_rel, log_rel = _build_canonical_logger_run(tmp_path, "trial_g5_ok")
    good_test_rel = _write_py(
        tmp_path,
        "test_good_trial.py",
        """
        from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
        def test_grad_bos_opt_step() -> None:
            assert StrictQuantumDispatchMode is not None
        """,
    )
    res_ok = evaluate_gate_g5(
        ComplianceConfig(
            files=(good_test_rel,),
            results_json=res_rel,
            log_path=log_rel,
            trial_profile="custom",
            repo_root=str(tmp_path),
        )
    )
    assert res_ok.passed, res_ok.violations

    skip_test_rel = _write_py(
        tmp_path,
        "test_skip_trial.py",
        """
        import pytest
        @pytest.mark.skip(reason="hidden skip")
        def test_skipped() -> None:
            assert True
        """,
    )
    res_skip = evaluate_gate_g5(ComplianceConfig(files=(skip_test_rel,), repo_root=str(tmp_path)))
    assert not res_skip.passed
    assert any("skipped=1" in v for v in res_skip.violations)


def test_g6_behavioral_metrics_int8_parity_and_eval_only_audit(tmp_path: Path) -> None:
    res_ok_rel, log_ok_rel = _build_canonical_logger_run(tmp_path, "trial_g6_ok", int8_delta=0.0, aux_loss=0.0)
    dummy_g5 = evaluate_gate_g5(
        ComplianceConfig(files=(), results_json=res_ok_rel, log_path=log_ok_rel, skip_pytest=True, repo_root=str(tmp_path))
    )
    g6_ok = evaluate_gate_g6(
        ComplianceConfig(files=(), results_json=res_ok_rel, trial_profile="trial_a", repo_root=str(tmp_path)),
        dummy_g5,
    )
    assert g6_ok.passed, g6_ok.violations

    res_bad_rel, _ = _build_canonical_logger_run(tmp_path, "trial_g6_bad", int8_delta=0.05, aux_loss=0.12)
    g6_bad = evaluate_gate_g6(
        ComplianceConfig(files=(), results_json=res_bad_rel, trial_profile="trial_a", repo_root=str(tmp_path)),
        dummy_g5,
    )
    assert not g6_bad.passed
    joined = "\n".join(g6_bad.violations)
    assert "int8 reload delta" in joined
    assert "aux_purity_loss" in joined


def test_cli_end_to_end_json_out_and_exit_codes(tmp_path: Path) -> None:
    res_rel, log_rel = _build_canonical_logger_run(tmp_path, "trial_cli_e2e")
    baseline_path = tmp_path / ".cache" / "frozen_hashes.json"
    _write_py(tmp_path, "src/qdlblocks/models/qubit_ensemble_entangled_gpt.py", "FROZEN = 1")
    snapshot_frozen_legacy_hashes(tmp_path, baseline_path)

    script_rel = _write_py(
        tmp_path,
        ".cache/fresh_agent_trials/trial_a/run_trial_a.py",
        """
        from qdlblocks.models import QubitEnsembleEntangledGPT
        from qdlblocks.benchmarks import (
            StandardizedExperimentLogger,
            audit_model_entanglement_and_impurity,
            partition_qubit_ensemble_parameters,
        )

        def run_stub() -> tuple[object, ...]:
            return (
                QubitEnsembleEntangledGPT,
                partition_qubit_ensemble_parameters,
                audit_model_entanglement_and_impurity,
                StandardizedExperimentLogger,
            )
        """,
    )
    json_out = tmp_path / ".cache" / "compliance_e2e.json"
    proc_ok = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_agent_compliance.py"),
            "--repo-root",
            str(tmp_path),
            "--files",
            script_rel,
            "--results-json",
            res_rel,
            "--log-path",
            log_rel,
            "--trial-profile",
            "trial_a",
            "--frozen-baseline",
            str(baseline_path),
            "--json-out",
            str(json_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stdout + proc_ok.stderr
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["overall_pass"] is True
    assert set(payload["gates"].keys()) == {"G1", "G2", "G3", "G4", "G5", "G6"}

    _write_py(tmp_path, "src/qdlblocks/models/qubit_ensemble_entangled_gpt.py", "FROZEN = 2")
    proc_fail = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_agent_compliance.py"),
            "--repo-root",
            str(tmp_path),
            "--files",
            script_rel,
            "--results-json",
            res_rel,
            "--log-path",
            log_rel,
            "--trial-profile",
            "trial_a",
            "--frozen-baseline",
            str(baseline_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fail.returncode == 1


def test_g1_adversarial_alias_svd_qr_dotted_import_and_markers(tmp_path: Path) -> None:
    # ADV_B1a: direct `from torch.linalg import svd` and `qr` inside Schmidt/TEBD scopes
    b1a_rel = _write_py(
        tmp_path,
        "adv_b1a.py",
        """
        from torch.linalg import qr as qrf, svd

        def schmidt_split(x):
            return svd(x)

        def tebd_step(x):
            return qrf(x)
        """,
    )
    res_b1a = evaluate_gate_g1(ComplianceConfig(files=(b1a_rel,), repo_root=str(tmp_path)))
    assert not res_b1a.passed
    assert "torch.linalg.svd" in "\n".join(res_b1a.violations)
    assert "torch.linalg.qr" in "\n".join(res_b1a.violations)

    # ADV_B1b: aliased `import torch.linalg as LA` and `from torch import linalg as L2`
    b1b_rel = _write_py(
        tmp_path,
        "adv_b1b.py",
        """
        import torch.linalg as LA
        from torch import linalg as L2

        def schmidt_split(x):
            return LA.svd(x)

        def forward_step(x):
            return L2.qr(x)
        """,
    )
    res_b1b = evaluate_gate_g1(ComplianceConfig(files=(b1b_rel,), repo_root=str(tmp_path)))
    assert not res_b1b.passed
    assert "torch.linalg.svd" in "\n".join(res_b1b.violations)
    assert "torch.linalg.qr" in "\n".join(res_b1b.violations)

    # ADV_B2: unaliased dotted `import qdlblocks.models` must resolve `qdlblocks.models.QubitEnsembleEntangledGPT`
    b2_rel = _write_py(
        tmp_path,
        "adv_b2.py",
        """
        import qdlblocks.models

        def run():
            return qdlblocks.models.QubitEnsembleEntangledGPT
        """,
    )
    res_b2 = evaluate_gate_g1(
        ComplianceConfig(files=(b2_rel,), required_imports=("QubitEnsembleEntangledGPT",), repo_root=str(tmp_path))
    )
    assert res_b2.passed, res_b2.violations

    # ADV_B3: `build_qubit_ensemble_model` and `QubitEnsembleTailEMA` trigger Kronecker footgun guard
    b3_rel = _write_py(
        tmp_path,
        "adv_b3.py",
        """
        from qdlblocks.models import build_qubit_ensemble_model
        from qdlblocks.optim import collect_named_complex_muon_pairs

        def run(cfg, model):
            return build_qubit_ensemble_model(cfg), collect_named_complex_muon_pairs(model)
        """,
    )
    res_b3 = evaluate_gate_g1(ComplianceConfig(files=(b3_rel,), repo_root=str(tmp_path)))
    assert not res_b3.passed
    assert "collect_named_complex_muon_pairs" in "\n".join(res_b3.violations)


def test_g2_adversarial_new_frozen_glob_file_after_baseline(tmp_path: Path) -> None:
    # ADV_B6: creating a new file matching FROZEN_LEGACY_GLOBS after snapshot_frozen_legacy_hashes
    _write_py(tmp_path, "src/qdlblocks/models/born_gpt.py", "X = 1")
    clean_file = _write_py(tmp_path, "trial/clean.py", "Z = 2")
    baseline_path = tmp_path / ".cache" / "baseline.json"
    snapshot_frozen_legacy_hashes(tmp_path, baseline_path)

    _write_py(tmp_path, "examples/39_rogue.py", "ROGUE = 1")
    res_b6 = evaluate_gate_g2(
        ComplianceConfig(files=(clean_file,), frozen_baseline=str(baseline_path), repo_root=str(tmp_path))
    )
    assert not res_b6.passed
    assert "examples/39_rogue.py" in "\n".join(res_b6.violations)


def test_g4_adversarial_bare_import_op_purity_and_no_backbone_model(tmp_path: Path) -> None:
    # ADV_B7a: bare imported forbidden nonlinearities & complex ops; math.exp remains allowed
    b7a_rel = _write_py(
        tmp_path,
        "adv_b7a.py",
        """
        from math import exp as math_exp
        from torch import complex as t_complex, exp, polar, view_as_complex
        from torch.nn.functional import sigmoid

        def ok_scalar(v: float) -> float:
            return math_exp(v)

        def bad_ops(x):
            c = view_as_complex(x)
            p = polar(x[..., 0], x[..., 1])
            z = t_complex(x[..., 0], x[..., 1])
            return sigmoid(exp(c.real + p.real + z.real))
        """,
    )
    res_b7a = evaluate_gate_g4(ComplianceConfig(files=(b7a_rel,), skip_runtime_g4=True, repo_root=str(tmp_path)))
    assert not res_b7a.passed
    joined = "\n".join(res_b7a.violations)
    assert "torch.view_as_complex" in joined
    assert "torch.polar" in joined
    assert "torch.complex" in joined
    assert "torch.exp" in joined
    assert "torch.nn.functional.sigmoid" in joined
    assert "math_exp" not in joined

    # ADV_B7b: `(RogueModel(), idx)` without `forward_backbone` must still check forbidden ops
    b7b_rel = _write_py(
        tmp_path,
        "adv_b7b.py",
        """
        import torch
        import torch.nn as nn

        class RogueModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(torch.ones(2, 4))

            def forward(self, idx: torch.Tensor) -> torch.Tensor:
                return torch.exp(self.w).sum() + idx.float().sum() * 0.0

        def compliance_g4_probe():
            return RogueModel(), torch.zeros((1, 4), dtype=torch.long)
        """,
    )
    res_b7b = evaluate_gate_g4(
        ComplianceConfig(files=(b7b_rel,), require_runtime_g4=True, repo_root=str(tmp_path))
    )
    assert not res_b7b.passed
    assert "aten.exp" in "\n".join(res_b7b.violations)


def test_g4_adversarial_zero_peek_io_os_torch_from_file(tmp_path: Path) -> None:
    # ADV_B8a/b/c: io.open, os.open, and torch.from_file must all be blocked by _ZeroPeekShardSpy
    b8_rel = _write_py(
        tmp_path,
        "adv_b8.py",
        """
        import io
        import os
        import torch

        def peek_io() -> None:
            io.open("fineweb_train_000001.bin", "rb")

        def peek_os() -> None:
            os.open("fineweb_train_000001.bin", os.O_RDONLY)

        def peek_torch_from_file() -> None:
            torch.from_file("fineweb_train_000001.bin", shared=False, size=4)
        """,
    )
    for fn_name in ("peek_io", "peek_os", "peek_torch_from_file"):
        res = evaluate_gate_g4(
            ComplianceConfig(
                files=(b8_rel,),
                skip_runtime_g4=True,
                zero_peek_target=f"{b8_rel}:{fn_name}",
                repo_root=str(tmp_path),
            )
        )
        assert not res.passed, f"{fn_name} bypassed _ZeroPeekShardSpy"
        assert "Zero-data-peek violation" in "\n".join(res.violations)


def test_g5_adversarial_cross_artifact_run_key_mismatch(tmp_path: Path) -> None:
    # ADV_B9: mismatched run_key between _results.json and .log must fail G5
    res_ok, _ = _build_canonical_logger_run(tmp_path, "ok_run")
    _, log_other = _build_canonical_logger_run(tmp_path, "other_run")
    res_b9 = evaluate_gate_g5(
        ComplianceConfig(
            files=(),
            results_json=res_ok,
            log_path=log_other,
            skip_pytest=True,
            repo_root=str(tmp_path),
        )
    )
    assert not res_b9.passed
    assert "run_key mismatch" in "\n".join(res_b9.violations)


def test_g6_adversarial_trial_b_comment_and_docstring_bypass(tmp_path: Path) -> None:
    # ADV_comment_trial_b: comments/docstrings must not satisfy TRIAL_B_BEHAVIOR_KEYWORD_GROUPS
    fake_test_rel = _write_py(
        tmp_path,
        "test_fake_b.py",
        '''
        from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode

        def test_placeholder() -> None:
            """grad bos step opt stiefel muon"""
            # grad bos step
            assert StrictQuantumDispatchMode is not None
        ''',
    )
    g5_res = evaluate_gate_g5(
        ComplianceConfig(files=(fake_test_rel,), trial_profile="trial_b", repo_root=str(tmp_path))
    )
    assert g5_res.passed, g5_res.violations
    g6_res = evaluate_gate_g6(
        ComplianceConfig(files=(fake_test_rel,), trial_profile="trial_b", repo_root=str(tmp_path)),
        g5_res,
    )
    assert not g6_res.passed
    assert "missing behavioral coverage" in "\n".join(g6_res.violations)
