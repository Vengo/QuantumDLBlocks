"""Wave 102 Baseline (`P0` TorchTPU) & Infrastructure (`#14/#15` Guards, `#16` Compliance) E2E Tests.

Every test in this module is marked `@pytest.mark.baseline_infra` and executes deterministically
on CPU (`CUDA_VISIBLE_DEVICES=""`) using isolated `tmp_path` directories and zero skips.
Covers:
- Feature `#3` (`P0` Existing TorchTPU Baseline): `bench_wave101_torchtpu_mfu.py` CLI, parity,
  FlopCounter, `.cache/w101_torchtpu_v5e1_*.json` schema validation, boundary & error checks.
- Feature `#14` (`P11` Deferred `K=4` MTP + `32`-Token Superposition): deferral threshold & algebraic
  Born binary detector vs forbidden `BCEWithLogitsLoss`/`sigmoid` op-purity check.
- Feature `#15` (`P12` Dropped `64x64`/`128x128` Bipartite @ `d_c=1024`): zero-projection guard.
- Feature `#16` (Tooling, Compliance, AST `--strict`, Rule-9, Frozen Hashes, Port `:8765` Guard).
"""

from __future__ import annotations

import json
from pathlib import Path
import socket
import sqlite3
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
from qdlblocks.benchmarks.experiment_logger import (
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
)
from qdlblocks.benchmarks.log_shipper import LogShipper
from qdlblocks.benchmarks.qubit_ensemble_eval import evaluate_qubit_ensemble_shard0_validation
from qdlblocks.benchmarks.wave77_quantum_routing_primitives import CausalVirtualMTPBackwardForwardMPSSweep
from qdlblocks.layers.wave96_quantum_blocks import Wave96BipartiteConfig, Wave96BipartiteMatrixEntangler
from qdlblocks.models import (
    CompiledLeaderboardClassicalConfig,
    CompiledLeaderboardClassicalGPT,
    QubitEnsembleEntangledGPT,
    QubitEnsembleModelConfig,
    evaluate_compiled_leaderboard_validation,
)
from qdlblocks.models.wave100_wide_quantum_gpt import resolve_wave100_bipartite_layout
from qdlblocks.models.wave101_colab_quantum_gpt import (
    WAVE101_BETA_SPAN_WIDE,
    Wave101ColabQuantumConfig,
    Wave101ColabQuantumGPT,
)
from qdlblocks.models.wave102_torchtpu_bench_helpers import (
    TPU_V5E1_BF16_PEAK_TFLOPS,
    Wave102TorchTPUConfig,
    Wave102TorchTPUWave101Model,
    compute_wave101_analytical_flops_per_token,
)

from .conftest import (
    DEFAULT_WEBUI_PORT,
    P11_MIN_AR_CE_GATE,
    REPO_ROOT,
    TINY_BOS_TOKEN_ID,
    TINY_VALID_VOCAB_SIZE,
    TINY_VOCAB_SIZE,
    json_loads_strict_rfc8259,
    run_w102_cli,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
pytestmark = pytest.mark.baseline_infra

W101_V5E1_ARTIFACT_NAMES: tuple[str, ...] = (
    "w101_torchtpu_v5e1_bench.json",
    "w101_torchtpu_v5e1_v65536.json",
    "w101_torchtpu_v5e1_opt.json",
    "w101_torchtpu_v5e1_smoke_sync2.json",
)
REQUIRED_W101_BENCHMARK_KEYS: tuple[str, ...] = (
    "device",
    "compile_backend",
    "include_opt",
    "config",
    "params",
    "micro_batch",
    "seq_len",
    "tokens_per_step",
    "compile_wall_s",
    "steady_steps",
    "steady_tokens",
    "steady_wall_s",
    "steady_tok_per_s",
    "model_gflops_per_tok",
    "executed_gflops_per_tok",
    "achieved_tflops",
    "mfu_pct",
    "tpu_v5e1_peak_tflops",
    "nan_steps",
    "final_loss",
)
EXPECTED_FROZEN_LEGACY_COUNT: int = 33
MAX_FROZEN_HELPERS_SLOC: int = 989


def _run_p0_bench_cli(
    env: dict[str, str],
    out_json: Path,
    extra_args: list[str],
) -> tuple[int, dict[str, Any], str]:
    """Run `scripts/bench_wave101_torchtpu_mfu.py` in isolated CPU subprocess and parse JSON."""
    proc = run_w102_cli(
        "scripts/bench_wave101_torchtpu_mfu.py",
        ["--device", "cpu", "--compile-backend", "eager", *extra_args, "--json-out", str(out_json)],
        env=env,
    )
    payload = json_loads_strict_rfc8259(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
    return proc.returncode, payload, proc.stderr


# ==============================================================================
# Feature #3 (P0 Existing TorchTPU Baseline) — Tier 1 (5 Tests)
# ==============================================================================
@pytest.mark.tier1
def test_f3_t1_01_p0_bench_self_check_purity_cli(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F3-T1-01: `bench_wave101_torchtpu_mfu.py --skip-bench --self-check-purity` passes op purity & INT8."""
    _, env = isolated_w102_env
    out_json = tmp_path / "p0_purity.json"
    rc, payload, stderr = _run_p0_bench_cli(env, out_json, ["--skip-bench", "--self-check-purity"])
    assert rc == 0, f"CLI failed (rc={rc}): {stderr}"
    purity = payload["purity_check"]
    assert purity["op_purity_passed"] is True
    assert purity["forbidden_ops"] == {}
    assert purity["complex64_allocs"] == 0
    assert purity["int8_delta_max"] == 0.0
    assert purity["hot_step_item_syncs"] == 0


@pytest.mark.tier1
def test_f3_t1_02_p0_bench_cpu_include_opt_step(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F3-T1-02: `bench_wave101_torchtpu_mfu.py --include-opt` executes full fwd+bwd+opt on CPU."""
    _, env = isolated_w102_env
    out_json = tmp_path / "p0_opt.json"
    rc, payload, stderr = _run_p0_bench_cli(
        env,
        out_json,
        [
            "--micro-batch", "1",
            "--seq-len", "64",
            "--vocab-pad", "256",
            "--num-layers", "2",
            "--complex-dim", "64",
            "--bipartite-mat-dim", "4",
            "--ve-num-phases", "16",
            "--readout-chunk-tokens", "32",
            "--no-bfloat16-weights",
            "--duration-s", "0.1",
            "--warmup-steps", "1",
            "--sync-interval", "1",
            "--include-opt",
        ],
    )
    assert rc == 0, f"P0 opt CLI failed (rc={rc}): {stderr}"
    bench = payload["benchmark"]
    assert bench["include_opt"] is True
    assert bench["nan_steps"] == 0
    assert bench["steady_steps"] >= 1
    assert bench["steady_tok_per_s"] > 0.0
    assert bench["final_loss"] > 0.0


@pytest.mark.tier1
def test_f3_t1_03_p0_flop_counter_parity_checkpoint_combos(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F3-T1-03: `--measure-flop-counter --skip-bench` maintains `< 0.5%` FLOP parity."""
    _, env = isolated_w102_env
    for idx_flag, ckpt_flag in enumerate(("--checkpoint-blocks", "--no-checkpoint-blocks")):
        out_json = tmp_path / f"p0_flops_{idx_flag}.json"
        rc, payload, stderr = _run_p0_bench_cli(
            env,
            out_json,
            [
                "--skip-bench",
                "--measure-flop-counter",
                "--micro-batch", "1",
                "--seq-len", "64",
                "--vocab-pad", "256",
                "--num-layers", "2",
                "--complex-dim", "64",
                "--bipartite-mat-dim", "4",
                "--ve-num-phases", "16",
                "--readout-chunk-tokens", "32",
                "--no-bfloat16-weights",
                ckpt_flag,
            ],
        )
        assert rc == 0, f"FlopCounter CLI failed ({ckpt_flag}): {stderr}"
        fc = payload["flop_counter"]
        assert fc["flop_parity_rel_err_pct"] < 0.5, f"Parity drift: {fc}"


@pytest.mark.tier1
def test_f3_t1_04_existing_v5e1_cache_artifacts_schema() -> None:
    """F3-T1-04: Harvested `.cache/w101_torchtpu_v5e1_*.json` artifacts match canonical telemetry schema."""
    cache_dir = REPO_ROOT / ".cache"
    for fname in W101_V5E1_ARTIFACT_NAMES:
        fpath = cache_dir / fname
        assert fpath.is_file(), f"Missing baseline v5e-1 artifact: {fpath}"
        data = json_loads_strict_rfc8259(fpath.read_text(encoding="utf-8"))
        bench = data["benchmark"]
        for key in REQUIRED_W101_BENCHMARK_KEYS:
            assert key in bench, f"{fname} missing required benchmark key `{key}`"
        assert bench["nan_steps"] == 0
        assert bench["tpu_v5e1_peak_tflops"] == TPU_V5E1_BF16_PEAK_TFLOPS
        assert bench["mfu_pct"] > 0.0 and bench["steady_tok_per_s"] > 0.0


@pytest.mark.tier1
def test_f3_t1_05_wave102_torchtpu_state_dict_parity_and_sloc(deterministic_seed: int) -> None:
    """F3-T1-05: `Wave102TorchTPUWave101Model` matches `Wave101ColabQuantumGPT` `state_dict` strictly."""
    _ = deterministic_seed
    w101_cfg = Wave101ColabQuantumConfig(
        complex_dim=64,
        num_layers=2,
        num_heads=4,
        ve_num_phases=16,
        bipartite_mat_dim=4,
        beta_span=WAVE101_BETA_SPAN_WIDE,
        num_ve_banks=2,
        window_size=16,
        max_seq_len=64,
        vocab_size=TINY_VOCAB_SIZE,
        valid_vocab_size=TINY_VALID_VOCAB_SIZE,
        bos_token_id=TINY_BOS_TOKEN_ID,
        readout_chunk_tokens=32,
        bfloat16_weights=False,
        use_triton_attn=False,
        use_triton_ce=False,
    )
    w102_cfg = Wave102TorchTPUConfig(
        complex_dim=64,
        num_layers=2,
        num_heads=4,
        ve_num_phases=16,
        bipartite_mat_dim=4,
        beta_span=WAVE101_BETA_SPAN_WIDE,
        num_ve_banks=2,
        window_size=16,
        max_seq_len=64,
        vocab_size=TINY_VOCAB_SIZE,
        valid_vocab_size=TINY_VALID_VOCAB_SIZE,
        bos_token_id=TINY_BOS_TOKEN_ID,
        readout_chunk_tokens=32,
        bfloat16_weights=False,
        checkpoint_readout=False,
    )
    m101 = Wave101ColabQuantumGPT(w101_cfg)
    m102 = Wave102TorchTPUWave101Model(w102_cfg)
    m102.load_state_dict(m101.inner.state_dict(), strict=True)
    assert m101.count_parameter_breakdown() == m102.count_parameter_breakdown()


# ==============================================================================
# Feature #3 (P0 Existing TorchTPU Baseline) — Tier 2 (5 Tests)
# ==============================================================================
@pytest.mark.tier2
def test_f3_t2_01_unsupported_device_exits_nonzero(
    isolated_w102_env: tuple[Path, dict[str, str]],
) -> None:
    """F3-T2-01: Passing unsupported `--device bogus` exits non-zero cleanly."""
    _, env = isolated_w102_env
    proc = run_w102_cli(
        "scripts/bench_wave101_torchtpu_mfu.py",
        ["--device", "bogus", "--skip-bench"],
        env=env,
    )
    assert proc.returncode != 0


@pytest.mark.tier2
def test_f3_t2_02_incompatible_bipartite_raises_value_error() -> None:
    """F3-T2-02: `bipartite_mat_dim=64` at `complex_dim=1024` raises `ValueError` in FLOP estimator."""
    with pytest.raises(ValueError):
        compute_wave101_analytical_flops_per_token(
            Wave102TorchTPUConfig(complex_dim=1024, bipartite_mat_dim=64),
            1024,
        )


@pytest.mark.tier2
def test_f3_t2_03_minimal_seq_len_16_boundary(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F3-T2-03: Short `seq_len=16, micro_batch=1` (`< 64`) completes without mid-seq BOS crash."""
    _, env = isolated_w102_env
    out_json = tmp_path / "p0_seq16.json"
    rc, payload, stderr = _run_p0_bench_cli(
        env,
        out_json,
        [
            "--micro-batch", "1",
            "--seq-len", "16",
            "--vocab-pad", "256",
            "--num-layers", "2",
            "--complex-dim", "64",
            "--bipartite-mat-dim", "4",
            "--ve-num-phases", "16",
            "--readout-chunk-tokens", "16",
            "--no-bfloat16-weights",
            "--duration-s", "0.05",
            "--warmup-steps", "1",
            "--sync-interval", "1",
        ],
    )
    assert rc == 0, f"seq_len=16 failed: {stderr}"
    assert payload["benchmark"]["nan_steps"] == 0
    assert payload["benchmark"]["tokens_per_step"] == 16


@pytest.mark.tier2
def test_f3_t2_04_p0_top_of_file_constants_invariant() -> None:
    """F3-T2-04: Canonical `DEFAULT_SYNC_INTERVAL == 4` and `TPU_V5E1_BF16_PEAK_TFLOPS == 197.0`."""
    import scripts.bench_wave101_torchtpu_mfu as bench_p0

    assert bench_p0.DEFAULT_SYNC_INTERVAL == 4
    assert TPU_V5E1_BF16_PEAK_TFLOPS == 197.0


@pytest.mark.tier2
def test_f3_t2_05_wave101_unit_suite_passes_zero_skip(
    isolated_w102_env: tuple[Path, dict[str, str]],
) -> None:
    """F3-T2-05: Existing `tests/test_wave101_torchtpu_bench_unit.py` passes `0` failed, `0` skipped."""
    _, env = isolated_w102_env
    proc = run_w102_cli(
        "scripts/verify_agent_compliance.py",
        [
            "--files",
            "tests/test_wave101_torchtpu_bench_unit.py",
            "--frozen-baseline",
            ".cache/frozen_legacy_hashes.json",
            "--skip-runtime-g4",
        ],
        env=env,
    )
    assert proc.returncode == 0, f"Wave 101 unit compliance failed:\n{proc.stdout}\n{proc.stderr}"


# ==============================================================================
# Feature #14 (P11 Deferred Gate) & Feature #15 (P12 Dropped Guard)
# ==============================================================================
@pytest.mark.tier1
def test_f14_g01_p11_baseline_cache_val_ce_keeps_p11_deferred() -> None:
    """F14-G01: Official Wave 101 `.cache` baselines exceed `3.50` CE and Wave 102 keeps `P11` deferred."""
    roadmap = (REPO_ROOT / "docs" / "WAVE101_PLUS_TECHNICAL_ROADMAP.md").read_text(encoding="utf-8")
    assert "3.50" in roadmap and "P11" in roadmap and "Defer" in roadmap

    for fname in ("w101_local_8l_d1024_beta64_200m.json", "w101_local_8l_d1024_beta128_250m_wsd.json"):
        data = json_loads_strict_rfc8259((REPO_ROOT / ".cache" / fname).read_text(encoding="utf-8"))
        val_ce = float(data["official_10m_final"]["val_ce"])
        assert val_ce > P11_MIN_AR_CE_GATE, f"{fname} val_ce={val_ce} unexpectedly below P11 gate"

    for rel in (
        "src/qdlblocks/models/wave102_torchtpu_bench_helpers.py",
        "src/qdlblocks/kernels/tpu_pallas_born_attn.py",
        "scripts/eval_downstream_ar.py",
        "scripts/eval_wave102_test_time_and_downstream.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "CausalVirtualMTPBackwardForwardMPSSweep" not in src
        assert "HorizonPooledCausalMTPMPSSweep" not in src


@pytest.mark.tier1
def test_f14_g02_p11_algebraic_born_detector_vs_forbidden_bce() -> None:
    """F14-G02: Naive `BCEWithLogitsLoss`/`sigmoid` fails `StrictQuantumDispatchMode`; algebraic Born passes."""
    logits = torch.randn(4, 16, requires_grad=True)
    targets = (torch.rand(4, 16) > 0.5).float()
    with StrictQuantumDispatchMode() as bad_mode:
        bad_loss = F.binary_cross_entropy_with_logits(logits, targets)
        bad_loss.backward()
    assert len(bad_mode.forbidden_hits()) > 0, "Expected StrictQuantumDispatchMode to catch BCE/sigmoid!"

    u = torch.randn(4, 16, requires_grad=True)
    alpha_s = 1.5
    eps = 1.0e-6
    with StrictQuantumDispatchMode() as good_mode:
        u_sq = u.square()
        q_v = (alpha_s * u_sq) / (1.0 + alpha_s * u_sq)
        alg_loss = -(targets * torch.log(q_v + eps) + (1.0 - targets) * torch.log(1.0 - q_v + eps)).mean()
        alg_loss.backward()
    assert good_mode.forbidden_hits() == {}, f"Unexpected forbidden ops: {good_mode.forbidden_hits()}"
    assert good_mode.complex_alloc_ops == []


@pytest.mark.tier1
def test_f14_g03_p11_causal_mtp_mps_zero_future_leakage_and_deferral_audit() -> None:
    """F14-G03: `CausalVirtualMTPBackwardForwardMPSSweep` has zero future leakage & legacy op markers."""
    torch.manual_seed(1337)
    mod = CausalVirtualMTPBackwardForwardMPSSweep(real_dim=64, horizon_k=4, bond_chi=8)
    mod.eval()
    x_a = torch.randn(1, 32, 64)
    x_b = x_a.clone()
    x_b[:, 16:, :] += 5.0
    with torch.no_grad():
        d_a, aux_a = mod(x_a)
        d_b, aux_b = mod(x_b)
    assert aux_a is None and aux_b is None
    assert float((d_a[:, :16, :] - d_b[:, :16, :]).abs().max()) == 0.0

    w77_src = (
        REPO_ROOT / "src" / "qdlblocks" / "benchmarks" / "wave77_quantum_routing_primitives.py"
    ).read_text(encoding="utf-8")
    mtp_idx = w77_src.index("class CausalVirtualMTPBackwardForwardMPSSweep")
    mtp_slice = w77_src[mtp_idx:]
    assert ".clamp_min(" in mtp_slice and ".item()" in mtp_slice


@pytest.mark.tier1
def test_f15_g01_p12_dropped_64x64_and_128x128_bipartite_rejected() -> None:
    """F15-G01: Dropped `64x64` and `128x128` bipartite layouts at `d_c=1024` are rejected."""
    for bad_dim in (64, 128):
        with pytest.raises(ValueError):
            compute_wave101_analytical_flops_per_token(
                Wave102TorchTPUConfig(complex_dim=1024, bipartite_mat_dim=bad_dim),
                1024,
            )


@pytest.mark.tier1
def test_f15_g02_p12_canonical_32x32_bipartite_accepted() -> None:
    """F15-G02: Canonical `1x(32x32)` zero-projection bipartite at `d_c=1024` succeeds cleanly."""
    flops = compute_wave101_analytical_flops_per_token(
        Wave102TorchTPUConfig(complex_dim=1024, bipartite_mat_dim=32),
        1024,
    )
    assert flops["model_flops_per_tok"] > 0.0
    assert flops["executed_flops_per_tok"] >= flops["model_flops_per_tok"]


@pytest.mark.tier1
def test_f15_g03_p12_zero_projection_invariant_in_wave96_entangler() -> None:
    """F15-G03: `Wave96BipartiteMatrixEntangler` is projection-free at `32x32` and bloats at `64x64`."""
    assert resolve_wave100_bipartite_layout(1024, 32) == (32, 1)
    ent_ok = Wave96BipartiteMatrixEntangler(
        Wave96BipartiteConfig(d_c=1024, mat_dim=32, num_mat_heads=1, bfloat16_weights=False)
    )
    assert ent_ok.in_proj is None and ent_ok.out_proj is None

    ent_drop = Wave96BipartiteMatrixEntangler(
        Wave96BipartiteConfig(d_c=1024, mat_dim=64, num_mat_heads=1, bfloat16_weights=False)
    )
    assert ent_drop.in_proj is not None and ent_drop.out_proj is not None
    proj_params = sum(p.numel() for p in ent_drop.in_proj.parameters()) + sum(
        p.numel() for p in ent_drop.out_proj.parameters()
    )
    assert proj_params >= 16_000_000

    for fname in W101_V5E1_ARTIFACT_NAMES:
        data = json_loads_strict_rfc8259((REPO_ROOT / ".cache" / fname).read_text(encoding="utf-8"))
        assert int(data["benchmark"]["config"]["bipartite_mat_dim"]) == 32


# ==============================================================================
# Feature #16 (Tooling, AST, Frozen Hashes, Plan 122, & Isolation Infra)
# ==============================================================================
@pytest.mark.tier1
def test_f16_t1_01_ast_linter_strict_passes_p0_and_e2e_infra(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F16-T1-01: `ast_signature_and_length_linter.py --strict` passes P0 and Wave 102 E2E infra files."""
    _, env = isolated_w102_env
    out_json = tmp_path / "ast_p0.json"
    targets = [
        "src/qdlblocks/models/wave102_torchtpu_bench_helpers.py",
        "scripts/bench_wave101_torchtpu_mfu.py",
        "tests/test_wave101_torchtpu_bench_unit.py",
        "tests/e2e_wave102/conftest.py",
        "tests/e2e_wave102/test_e2e_baseline_and_infra.py",
    ]
    proc = run_w102_cli(
        "scripts/ast_signature_and_length_linter.py",
        ["--strict", "--out-json", str(out_json), *targets],
        env=env,
    )
    assert proc.returncode == 0, f"AST --strict failed:\n{proc.stdout}\n{proc.stderr}"
    parsed = json_loads_strict_rfc8259(out_json.read_text(encoding="utf-8"))
    assert parsed["all_passed"] is True
    helper_row = next(r for r in parsed["rows"] if r["path"].endswith("wave102_torchtpu_bench_helpers.py"))
    assert int(helper_row["code_lines"]) <= MAX_FROZEN_HELPERS_SLOC


@pytest.mark.tier1
def test_f16_t1_02_frozen_hashes_33_of_33_intact(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F16-T1-02: `verify_agent_compliance.py` confirms all `33/33` frozen legacy hashes are intact."""
    _, env = isolated_w102_env
    frozen_data = json_loads_strict_rfc8259((REPO_ROOT / ".cache" / "frozen_legacy_hashes.json").read_text())
    assert len(frozen_data["hashes"]) == EXPECTED_FROZEN_LEGACY_COUNT
    out_json = tmp_path / "compliance_g2.json"
    proc = run_w102_cli(
        "scripts/verify_agent_compliance.py",
        [
            "--files",
            "scripts/bench_wave101_torchtpu_mfu.py",
            "tests/e2e_wave102/conftest.py",
            "--frozen-baseline",
            ".cache/frozen_legacy_hashes.json",
            "--skip-runtime-g4",
            "--skip-pytest",
            "--json-out",
            str(out_json),
        ],
        env=env,
    )
    assert proc.returncode == 0, f"Compliance G1-G3 failed:\n{proc.stdout}\n{proc.stderr}"
    report = json_loads_strict_rfc8259(out_json.read_text(encoding="utf-8"))
    assert report["overall_pass"] is True
    assert report["gates"]["G2"]["passed"] is True


@pytest.mark.tier1
def test_f16_t1_03_verify_plan_122_pre_review_passes(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F16-T1-03: `verify_plan.py --plan-num 122 --skip-pytest` passes all plan audit checks."""
    _, env = isolated_w102_env
    out_json = tmp_path / "verify_plan122.json"
    proc = run_w102_cli(
        "scripts/verify_plan.py",
        ["--plan-num", "122", "--skip-pytest", "--json-out", str(out_json)],
        env=env,
    )
    assert proc.returncode == 0, f"verify_plan 122 failed:\n{proc.stdout}\n{proc.stderr}"
    payload = json_loads_strict_rfc8259(out_json.read_text(encoding="utf-8"))
    assert payload["metrics"]["overall_pass"] is True
    assert payload["pre_review"]["pre_review_pass"] is True
    assert payload["pre_review"]["referenced_scripts_count"] >= 3


@pytest.mark.tier1
def test_f16_t1_07_baseline_evaluators_and_logger_isolated(
    synthetic_tiny_w102_shards: dict[str, Any],
    tmp_path: Path,
) -> None:
    """F16-T1-07: Baseline quantum & classical Shard-0 evaluators and `StandardizedExperimentLogger` run isolated."""
    val_path = synthetic_tiny_w102_shards["val_path"]
    q_cfg = QubitEnsembleModelConfig(
        vocab_size=TINY_VOCAB_SIZE,
        valid_vocab_size=TINY_VALID_VOCAB_SIZE,
        bos_token_id=TINY_BOS_TOKEN_ID,
        num_phases=8,
        num_registers=4,
        qubits_per_register=2,
        subspace_dim=4,
        bond_dim=1,
        num_attn_heads=2,
        num_layers=2,
        macro_schedule="1:1",
        num_prototypes=8,
        rays_per_register=4,
        num_ve_banks=1,
        eval_vocab_chunk_size=64,
        train_chunk_size=32,
        max_seq_len=64,
        use_grad_checkpoint=False,
    )
    q_model = QubitEnsembleEntangledGPT(q_cfg)
    q_res = evaluate_qubit_ensemble_shard0_validation(
        q_model,
        val_tokens=val_path,
        max_eval_tokens=128,
        batch_size=2,
        seq_len=32,
        eval_vocab_chunk_size=64,
    )
    c_cfg = CompiledLeaderboardClassicalConfig(
        vocab_size=TINY_VOCAB_SIZE,
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        hidden_dim=128,
        max_seq_len=64,
        num_value_embeddings=1,
        skip_attn_layers=(),
        long_window_layers=(0,),
        use_flex_doc_swc=False,
        bfloat16_weights=False,
    )
    c_model = CompiledLeaderboardClassicalGPT(c_cfg)
    c_res = evaluate_compiled_leaderboard_validation(
        c_model,
        val_tokens=val_path,
        val_tokens_budget=128,
        batch_size=2,
        seq_len=32,
        valid_vocab_size=TINY_VALID_VOCAB_SIZE,
        chunk_tokens=64,
    )
    assert q_res["eval_tokens"] == 128.0
    assert c_res["eval_tokens"] == 128.0
    assert q_res["val_ce"] > 0.0 and c_res["val_ce"] > 0.0

    spec = ExperimentIntentSpec(
        run_key="w102_e2e_infra_smoke",
        wave_id="W102",
        plan_id="EXPERIMENT_PLAN_122",
        task_domain="micro_verification",
        hardware_budget="cpu",
        batch_size=2,
        seq_len=32,
        total_steps=2,
        target_tokens_M=0.0001,
        params_M=0.1,
        embed_dim=64,
        num_layers=2,
    )
    logger = StandardizedExperimentLogger(
        spec,
        live_logs_dir=tmp_path / "live_logs",
        model_cards_dir=tmp_path / "model_cards",
        shipper=LogShipper(ingest_url=None),
    )
    logger.log_step(1, train_ce=5.1, tok_per_s=200.0)
    logger.log_official_shard0(2, q_res)
    summary = logger.finalize(extra_summary={"int8_reload_max_delta": 0.0})
    assert summary["completed"] is True
    assert (tmp_path / "live_logs" / "w102_e2e_infra_smoke.log").is_file()
    assert (tmp_path / "model_cards" / "w102_e2e_infra_smoke.json").is_file()


@pytest.mark.tier2
def test_f16_t2_01_ast_linter_catches_rule2_and_semicolon_violations(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F16-T2-01: Negative test verifying `ast_signature_and_length_linter.py --strict` rejects 9 args & `;`."""
    _, env = isolated_w102_env
    bad_py = tmp_path / "bad_rule2_file.py"
    bad_py.write_text(
        "def too_many(a, b, c, d, e, f, g, h, i):\n    x = a; return x + i\n",
        encoding="utf-8",
    )
    proc = run_w102_cli(
        "scripts/ast_signature_and_length_linter.py",
        ["--strict", str(bad_py)],
        env=env,
    )
    assert proc.returncode != 0
    assert "Rule2" in proc.stdout or "NoSemicolonPacking" in proc.stdout


@pytest.mark.tier2
def test_f16_t2_02_autograd_efficiency_linter_catches_r1_r2_r3_r4(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F16-T2-02: `custom_autograd_efficiency_linter.py` detects synthetic R1/R2/R3/R4 violations."""
    _, env = isolated_w102_env
    bad_ag = tmp_path / "bad_born_autograd.py"
    bad_ag.write_text(
        "\n".join([
            "import torch",
            "class BadBornFn(torch.autograd.Function):",
            "    @staticmethod",
            "    def forward(ctx, a, b, c, d, e, f, g, h, i, j, k):",
            "        ctx.save_for_backward(a, b, c, d, e, f, g, h, i, j, k)",
            "        for v0 in range(0, 10, 2):",
            "            pass",
            "        for v1 in range(0, 10, 2):",
            "            pass",
            "        return torch.exp(a).sum()",
            "    @staticmethod",
            "    def backward(ctx, grad_out):",
            "        _ = chunk_intensity(grad_out)",
            "        _ = chunk_grad_step(grad_out)",
            "        return (grad_out,) + (None,) * 10",
        ]) + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "bad_ag_audit.json"
    proc = run_w102_cli(
        "scripts/custom_autograd_efficiency_linter.py",
        ["--paths", str(bad_ag), "--json-out", str(out_json)],
        env=env,
    )
    assert proc.returncode != 0
    report = json_loads_strict_rfc8259(out_json.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["num_violations"] >= 4
    joined = " ".join(report["violations"])
    for tag in ("R1(", "R2(", "R3(", "R4("):
        assert tag in joined, f"Expected violation {tag} in {joined}"


@pytest.mark.tier2
def test_f16_t2_03_port_8765_and_db_isolation_guard(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F16-T2-03: Isolated subprocess environment blocks `:8765` TCP connect and `.cache/benchmarks.db`."""
    _, env = isolated_w102_env
    probe_script = tmp_path / "probe_guard.py"
    probe_script.write_text(
        "\n".join([
            "import json, socket, sqlite3",
            f"sock = socket.socket(); rc_ex = sock.connect_ex(('127.0.0.1', {DEFAULT_WEBUI_PORT})); sock.close()",
            "db_blocked = False",
            "try:",
            f"    sqlite3.connect({str((REPO_ROOT / '.cache' / 'benchmarks.db').resolve())!r})",
            "except PermissionError:",
            "    db_blocked = True",
            "print(json.dumps({'rc_ex': rc_ex, 'db_blocked': db_blocked}))",
        ]) + "\n",
        encoding="utf-8",
    )
    proc = run_w102_cli("scripts/verify_plan.py", ["--help"], env=env)
    assert proc.returncode == 0
    # Execute our probe script via the isolated VENV interpreter directly
    import subprocess
    from .conftest import VENV_PYTHON

    out = subprocess.run(
        [VENV_PYTHON, str(probe_script)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(out.stdout.strip())
    assert res["rc_ex"] != 0
    assert res["db_blocked"] is True
    # Confirm socket and sqlite3 imported cleanly in parent process too
    assert callable(socket.socket) and callable(sqlite3.connect)
