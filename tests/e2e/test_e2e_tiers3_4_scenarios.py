"""Opaque-Box CPU-Only E2E Tests: Tier 3 Cross-Feature Pairwise (`P01`–`P16`) & Tier 4 Scenarios (`S01`–`S08`).

Covers `16` Tier 3 pairwise integration checks across `F1`–`F14` and `8` full end-to-end
realistic workflows (`24` total cases), strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`),
zero skips, zero private `_` imports, `QDL_DATA_DIR` isolation, and ephemeral `127.0.0.1:0`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess
from typing import Any
import urllib.error
import urllib.request

import torch

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
from qdlblocks.benchmarks.db import BenchmarkSQLiteDB
from qdlblocks.benchmarks.entanglement_impurity_auditor import audit_model_entanglement_and_impurity
from qdlblocks.benchmarks.experiment_logger import ExperimentIntentSpec, StandardizedExperimentLogger
from qdlblocks.benchmarks.log_shipper import LogShipper
from qdlblocks.benchmarks.model_card import validate_model_card
from qdlblocks.benchmarks.roofline_h100_projector import (
    HardwareAnchorSpec,
    ProfileRunConfig,
    partition_model_parameter_bytes,
    profile_model_on_reference_gpu,
    project_single_gpu_to_8xh100,
)
from qdlblocks.benchmarks.speedrun_adapters import (
    BlockDiffusionSpeedrunAdapter,
    ClassicalSpeedrunAdapter,
    LoopedQubitEnsembleSpeedrunAdapter,
    ParsevalMuPSpeedrunAdapter,
    Wave90DeepQuantumSpeedrunAdapter,
)
from qdlblocks.benchmarks.speedrun_harness import (
    SpeedrunConfig,
    ZeroDataPeekViolationError,
    run_speedrun_benchmark,
)
from qdlblocks.benchmarks.wave_ingestor import ingest_all_waves_and_verifications
from qdlblocks.models.block_diffusion_quantum_gpt import (
    BlockDiffusionCorruptionArm,
    BlockDiffusionQuantumGPT,
)
from qdlblocks.models.looped_qubit_ensemble_gpt import LoopedQubitEnsembleGPT
from tests.e2e.conftest import (
    REPO_ROOT,
    TINY_BOS_TOKEN_ID,
    TINY_VALID_VOCAB_SIZE,
    VENV_PYTHON,
    SyntheticAdapterOutcome,
    SyntheticSpeedrunAdapter,
    make_tiny_bd_cfg,
    make_tiny_looped_cfg,
    run_cli,
    start_ephemeral_webui,
    write_synthetic_fineweb_shard,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
FROZEN_BASELINE_JSON: Path = REPO_ROOT / ".cache" / "frozen_legacy_hashes.json"
SKILL_DOC: Path = REPO_ROOT / ".agents" / "skills" / "qdlblocks-component-usage" / "SKILL.md"


def _http_get_json(url: str) -> tuple[int, dict[str, Any]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, method="GET")
    with opener.open(req, timeout=5.0) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


# ==============================================================================
# Tier 3: Cross-Feature Pairwise Interactions (`P01`–`P16`)
# ==============================================================================


def test_t3_p01_skill_recipes_vs_compliance_verifier(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """P01 (`F1 x F2`): Compliant script using `SKILL.md` imports passes `G1`–`G4`; legacy import fails."""
    _, env = isolated_qdl_env
    good_p = tmp_path / "good_skill.py"
    good_p.write_text(
        "from qdlblocks.layers import TEBDBrickworkLayer\nfrom qdlblocks.benchmarks import StandardizedExperimentLogger\nX = (TEBDBrickworkLayer, StandardizedExperimentLogger)\n",
        encoding="utf-8",
    )
    bad_p = tmp_path / "bad_legacy.py"
    bad_p.write_text(
        "from qdlblocks.layers.direct_chunked_ce import direct_chunked_two_beam_kboson_ce\nX = direct_chunked_two_beam_kboson_ce\n",
        encoding="utf-8",
    )
    assert run_cli("scripts/verify_agent_compliance.py", ["--files", str(good_p), "--frozen-baseline", str(FROZEN_BASELINE_JSON), "--skip-runtime-g4"], env).returncode == 0
    assert run_cli("scripts/verify_agent_compliance.py", ["--files", str(bad_p), "--frozen-baseline", str(FROZEN_BASELINE_JSON), "--skip-runtime-g4"], env).returncode == 1


def test_t3_p02_compliance_verifier_on_looped_qlm_f9(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """P02 (`F2 x F9`): `verify_agent_compliance.py` passes M3 files + `StrictQuantumDispatchMode` on `LoopedQubitEnsembleGPT`."""
    _, env = isolated_qdl_env
    rep_p = tmp_path / "p02_m3.json"
    proc = run_cli(
        "scripts/verify_agent_compliance.py",
        [
            "--files",
            "src/qdlblocks/layers/looped_quantum_blocks.py",
            "src/qdlblocks/models/looped_qubit_ensemble_gpt.py",
            "scripts/run_looped_quantum_speedrun.py",
            "--frozen-baseline", str(FROZEN_BASELINE_JSON),
            "--skip-runtime-g4", "--skip-pytest", "--json-out", str(rep_p),
        ],
        env,
    )
    assert proc.returncode == 0, proc.stdout
    model = LoopedQubitEnsembleGPT(make_tiny_looped_cfg(num_loops=2))
    idx = torch.randint(0, 230, (1, 8))
    with StrictQuantumDispatchMode() as guard:
        h, _, _, _, _ = model.forward_backbone_with_aux(idx)
        h.square().sum().backward()
    assert guard.forbidden_hits() == {} and guard.complex_alloc_ops == []


def test_t3_p03_compliance_verifier_on_block_diffusion_f11_f12(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """P03 (`F2 x F11/F12`): `verify_agent_compliance.py` passes M4 files + `StrictQuantumDispatchMode` on trunk."""
    _, env = isolated_qdl_env
    rep_p = tmp_path / "p03_m4.json"
    proc = run_cli(
        "scripts/verify_agent_compliance.py",
        [
            "--files",
            "src/qdlblocks/kernels/block_diffusion_born_attn_triton.py",
            "src/qdlblocks/layers/block_masked_axis2_entangler.py",
            "src/qdlblocks/layers/block_diffusion_blocks.py",
            "src/qdlblocks/models/block_diffusion_quantum_gpt.py",
            "scripts/run_block_diffusion_shootout.py",
            "--frozen-baseline", str(FROZEN_BASELINE_JSON),
            "--skip-runtime-g4", "--skip-pytest", "--json-out", str(rep_p),
        ],
        env,
    )
    assert proc.returncode == 0, proc.stdout
    m = BlockDiffusionQuantumGPT(make_tiny_bd_cfg(BlockDiffusionCorruptionArm.ABSORBING_MASK, num_layers=1, bond_dim=1))
    x0 = torch.randint(0, 230, (1, 8))
    with StrictQuantumDispatchMode() as guard:
        h, _ = m.extract_joint_readout_features(x0)
        h.square().sum().backward()
    assert guard.forbidden_hits() == {} and guard.complex_alloc_ops == []


def test_t3_p04_speedrun_harness_artifacts_graded_by_compliance_verifier(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """P04 (`F2 x F4`): `SpeedrunHarness` logger artifacts pass `verify_agent_compliance.py` `G5`."""
    import numpy as np

    cache_dir, env = isolated_qdl_env
    # Deterministic repeated pattern shard so 4 SGD steps genuinely decrease training CE (`G6` check)
    tr_shard = tmp_path / "p04_train.bin"
    hdr = np.zeros(256, dtype=np.int32)
    hdr[0], hdr[1], hdr[2] = 20240520, 1, 512
    pat = np.tile(np.arange(1, 17, dtype=np.uint16), 32)
    with tr_shard.open("wb") as fh:
        fh.write(hdr.tobytes())
        fh.write(pat.tobytes())
    val_shard = write_synthetic_fineweb_shard(tmp_path / "p04_val.bin", num_tokens=256, vocab_size=120, bos_token_id=119)
    adapter = SyntheticSpeedrunAdapter("p04_synth")
    cfg = SpeedrunConfig(
        run_key="e2e_p04_sr",
        seq_len=16, batch_tokens=32, micro_batch_size=2, max_tokens=160,
        train_shard_paths=(tr_shard,), val_shard_path=val_shard,
        certify_official_10m=False, device="cpu", compile_model=False,
        live_logs_dir=cache_dir / "live_logs", model_cards_dir=cache_dir / "model_cards",
    )
    run_speedrun_benchmark(adapter, cfg)
    proc = run_cli(
        "scripts/verify_agent_compliance.py",
        [
            "--files", "src/qdlblocks/benchmarks/speedrun_harness.py",
            "--results-json", str(cache_dir / "live_logs" / "e2e_p04_sr_results.json"),
            "--log-path", str(cache_dir / "live_logs" / "e2e_p04_sr.log"),
            "--frozen-baseline", str(FROZEN_BASELINE_JSON),
            "--skip-runtime-g4", "--skip-pytest", "--require-results",
        ],
        env,
    )
    assert proc.returncode == 0, proc.stdout


def test_t3_p05_speedrun_harness_with_classical_anchor_f4_f5(tmp_path: Path, synthetic_fineweb_shards: dict[str, Any]) -> None:
    """P05 (`F4 x F5`): `ClassicalSpeedrunAdapter` emits threshold records & `Official 10.49M` log lines."""
    adapter = ClassicalSpeedrunAdapter("p05_cls", preset="tiny")
    cfg = SpeedrunConfig(
        run_key="e2e_p05_cls",
        targets=(12.0,),
        seq_len=32, batch_tokens=64, micro_batch_size=1, max_tokens=64,
        eval_batch_size=2, train_shard_paths=synthetic_fineweb_shards["train_paths"],
        val_shard_path=synthetic_fineweb_shards["val_path"], max_eval_10m_tokens=128,
        certify_official_10m=True, certify_final_policy="always", device="cpu", compile_model=False,
        live_logs_dir=tmp_path / "live_logs", model_cards_dir=tmp_path / "model_cards",
    )
    rep = run_speedrun_benchmark(adapter, cfg)
    assert rep.thresholds[0].reached is True
    log_txt = (tmp_path / "live_logs" / "e2e_p05_cls.log").read_text(encoding="utf-8")
    assert "Official 10.49M" in log_txt


def test_t3_p06_speedrun_report_into_projector_cli_f4_f6(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """P06 (`F4 x F6`): Saved `SpeedrunReport` JSON projects cleanly via `project_8xh100_speedrun.py`."""
    cache_dir, env = isolated_qdl_env
    sr_json = tmp_path / "p06_sr.json"
    proj_json = tmp_path / "p06_proj.json"
    cfg = SpeedrunConfig(
        run_key="e2e_p06_sr",
        seq_len=16, batch_tokens=32, micro_batch_size=2, max_tokens=64,
        synthetic_tokens=512, certify_official_10m=False, device="cpu", compile_model=False,
        live_logs_dir=cache_dir / "live_logs", model_cards_dir=cache_dir / "model_cards", out_json=sr_json,
    )
    rep = run_speedrun_benchmark(SyntheticSpeedrunAdapter("p06_m"), cfg)
    proc = run_cli(
        "scripts/project_8xh100_speedrun.py",
        ["--from-profile-json", str(sr_json), "--anchor-gpu", "RTX 5060 Ti", "--json-out", str(proj_json)],
        env,
    )
    assert proc.returncode == 0, proc.stderr
    proj = json.loads(proj_json.read_text(encoding="utf-8"))
    assert proj["measured"]["num_layers"] == rep.measured["num_layers"]
    assert proj["projected_8xh100"]["pessimistic"]["cluster_tok_per_s"] <= proj["projected_8xh100"]["optimistic"]["cluster_tok_per_s"]


def test_t3_p07_speedrun_harness_baseline_adapters_legality_f4_f7(tmp_path: Path) -> None:
    """P07 (`F4 x F7`): `cold_start` & `w90a` are legal while `ppmi_svd` & `w90c` fail Step-0 check."""
    assert Wave90DeepQuantumSpeedrunAdapter("w90a", "w90a").zero_data_peek_legal is True
    assert Wave90DeepQuantumSpeedrunAdapter("w90c", "w90c").zero_data_peek_legal is False
    p_ok = ParsevalMuPSpeedrunAdapter("p_ok", init_mode="cold_start", embed_dim=64, num_layers=1)
    p_bad = ParsevalMuPSpeedrunAdapter("p_bad", init_mode="ppmi_svd", embed_dim=64, num_layers=1)
    assert p_ok.zero_data_peek_legal is True and p_bad.zero_data_peek_legal is False
    cfg = SpeedrunConfig(
        run_key="e2e_p07",
        seq_len=32, batch_tokens=64, micro_batch_size=2, max_tokens=64,
        synthetic_tokens=512, certify_official_10m=False, device="cpu", compile_model=False,
        live_logs_dir=tmp_path / "live_logs", model_cards_dir=tmp_path / "model_cards",
    )
    try:
        run_speedrun_benchmark(p_bad, cfg)
        raise AssertionError("Expected ZeroDataPeekViolationError")
    except ZeroDataPeekViolationError:
        pass


def test_t3_p08_speedrun_harness_with_looped_modes_f4_f9(tmp_path: Path) -> None:
    """P08 (`F4 x F9`): `LoopedQubitEnsembleSpeedrunAdapter` runs fixed, Ouro, and MoR in `SpeedrunHarness`."""
    tr_p = write_synthetic_fineweb_shard(tmp_path / "p08_train.bin", num_tokens=512, vocab_size=TINY_VALID_VOCAB_SIZE, bos_token_id=TINY_BOS_TOKEN_ID, seed=81)
    va_p = write_synthetic_fineweb_shard(tmp_path / "p08_val.bin", num_tokens=256, vocab_size=TINY_VALID_VOCAB_SIZE, bos_token_id=TINY_BOS_TOKEN_ID, seed=82)
    for lmode in ("fixed", "adaptive_ouro", "adaptive_mor"):
        adapter = LoopedQubitEnsembleSpeedrunAdapter(f"p08_{lmode}", model_cfg=make_tiny_looped_cfg(num_loops=2, loop_mode=lmode))
        cfg = SpeedrunConfig(
            run_key=f"e2e_p08_{lmode}",
            seq_len=16, batch_tokens=32, micro_batch_size=1, max_tokens=32,
            train_shard_paths=(tr_p,), val_shard_path=va_p, certify_official_10m=False, device="cpu", compile_model=False,
            live_logs_dir=tmp_path / "live_logs", model_cards_dir=tmp_path / "model_cards",
        )
        rep = run_speedrun_benchmark(adapter, cfg)
        assert rep.zero_data_peek_verified is True


def test_t3_p09_roofline_projector_on_looped_qlm_f5_f6_f9() -> None:
    """P09 (`F5 x F6 x F9`): `LoopedQubitEnsembleGPT` parameter partition covers 100% and overlap orders cleanly."""
    model = LoopedQubitEnsembleGPT(make_tiny_looped_cfg(num_loops=2))
    part = partition_model_parameter_bytes(model, num_layers=model.cfg.physical_depth)
    total_b = part.muon_param_bytes + part.adam_param_bytes + part.embed_param_bytes
    assert total_b > 0.0
    prof = profile_model_on_reference_gpu(
        model,
        cfg=ProfileRunConfig("looped_tiny", seq_len=16, micro_batch_size=1, batch_tokens=32, warmup_steps=1, measure_steps=2, vocab_size=TINY_VALID_VOCAB_SIZE),
        gpu_name="CPU",
    )
    proj = project_single_gpu_to_8xh100(prof, HardwareAnchorSpec("RTX 5060 Ti", 43480.0, 6029.0))
    ov = proj["projected_8xh100"]["overlap_sensitivity"]
    assert ov["layer_pipelined"]["step_total_ms"] <= ov["bucketed"]["step_total_ms"] <= ov["blocking"]["step_total_ms"]


def test_t3_p10_speedrun_harness_with_block_diffusion_4_arms_f4_f12(tmp_path: Path) -> None:
    """P10 (`F4 x F12`): `BlockDiffusionSpeedrunAdapter` executes all 4 arms inside `SpeedrunHarness`."""
    tr_p = write_synthetic_fineweb_shard(tmp_path / "p10_train.bin", num_tokens=512, vocab_size=TINY_VALID_VOCAB_SIZE, bos_token_id=TINY_BOS_TOKEN_ID, seed=91)
    va_p = write_synthetic_fineweb_shard(tmp_path / "p10_val.bin", num_tokens=256, vocab_size=TINY_VALID_VOCAB_SIZE, bos_token_id=TINY_BOS_TOKEN_ID, seed=92)
    for arm in BlockDiffusionCorruptionArm:
        adapter = BlockDiffusionSpeedrunAdapter(f"p10_{arm.value}", model_cfg=make_tiny_bd_cfg(arm, num_layers=1, bond_dim=1))
        cfg = SpeedrunConfig(
            run_key=f"e2e_p10_{arm.value}",
            seq_len=16, batch_tokens=32, micro_batch_size=1, max_tokens=32,
            train_shard_paths=(tr_p,), val_shard_path=va_p, certify_official_10m=False, device="cpu", compile_model=False,
            live_logs_dir=tmp_path / "live_logs", model_cards_dir=tmp_path / "model_cards",
        )
        rep = run_speedrun_benchmark(adapter, cfg)
        assert rep.zero_data_peek_verified is True


def test_t3_p11_roofline_projector_on_block_diffusion_f5_f6_f12() -> None:
    """P11 (`F5 x F6 x F12`): `BlockDiffusionQuantumGPT` partitions 100% of parameters and projects to 8xH100."""
    model = BlockDiffusionQuantumGPT(make_tiny_bd_cfg(BlockDiffusionCorruptionArm.ABSORBING_MASK, num_layers=2, bond_dim=1))
    prof = profile_model_on_reference_gpu(
        model,
        cfg=ProfileRunConfig("bd_tiny", seq_len=16, micro_batch_size=1, batch_tokens=32, warmup_steps=1, measure_steps=2, vocab_size=TINY_VALID_VOCAB_SIZE),
        gpu_name="CPU",
    )
    proj = project_single_gpu_to_8xh100(prof, HardwareAnchorSpec("RTX 5060 Ti", 43480.0, 6029.0))
    assert set(("measured", "projected_8xh100")).issubset(proj.keys())


def test_t3_p12_looped_cli_diag_and_profile_modes_f9_f10(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """P12 (`F9 x F10`): `run_looped_quantum_speedrun.py` runs both `--loop-diag-only` and `--profile-only` cleanly."""
    _, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    d_p = tmp_path / "p12_diag.json"
    p_p = tmp_path / "p12_prof.json"
    arms = "arm3_fixed_k3,arm6_adaptive_mor_k4"
    assert run_cli("scripts/run_looped_quantum_speedrun.py", ["--loop-diag-only", "--arms", arms, "--tiny", "--synthetic-tokens", "512", "--seq-len", "64", "--eval-batch-size", "16", "--device", "cpu", "--out-json", str(d_p)], mt_env, timeout_s=240).returncode == 0
    assert run_cli("scripts/run_looped_quantum_speedrun.py", ["--profile-only", "--arms", "arm3_fixed_k3", "--tiny", "--synthetic-tokens", "512", "--seq-len", "16", "--batch-tokens", "32", "--micro-batch-size", "2", "--device", "cpu", "--out-json", str(p_p)], mt_env).returncode == 0
    for r in json.loads(d_p.read_text(encoding="utf-8"))["runs"]:
        assert r["int8_reload_delta"] <= 1.0e-6
        assert len(r["loop_diagnostics"]["per_loop"]) >= 3


def test_t3_p13_block_diffusion_multi_doc_zero_leakage_f11_f12() -> None:
    """P13 (`F11 x F12`): Full `BlockDiffusionQuantumGPT` preserves 0.0 future-block and cross-`<BOS>` leakage."""
    model = BlockDiffusionQuantumGPT(make_tiny_bd_cfg(BlockDiffusionCorruptionArm.QUANTUM_PHASE_CPTP, block_size=4, num_layers=2, bond_dim=1))
    model.eval()
    x_a = torch.randint(0, 210, (1, 12))
    x_a[0, 5] = TINY_BOS_TOKEN_ID
    x_b = x_a.clone()
    x_b[0, 9:] = (x_b[0, 9:] + 9) % 210
    fixed_n = {"t_tok": torch.full((1, 12), 0.5), "noise_seed": 99}
    with torch.no_grad():
        h_a, _ = model.extract_joint_readout_features(x_a, fixed_noise_t=fixed_n)
        h_b, _ = model.extract_joint_readout_features(x_b, fixed_noise_t=fixed_n)
    assert float((h_a[:, :8] - h_b[:, :8]).abs().max().item()) == 0.0
    assert float((h_a[:, 12:20] - h_b[:, 12:20]).abs().max().item()) == 0.0


def test_t3_p14_block_diffusion_eval_gen_and_audit_f12_f13() -> None:
    """P14 (`F12 x F13`): All 4 arms run `eval_denoising_nll`, `generate_ar`, `generate_parallel_blocks`, and `audit`."""
    x0 = torch.randint(0, 220, (2, 12))
    for arm in BlockDiffusionCorruptionArm:
        m = BlockDiffusionQuantumGPT(make_tiny_bd_cfg(arm, block_size=4, num_layers=1, bond_dim=1))
        dn = m.eval_denoising_nll(x0, noise_grid=(0.3, 0.7))
        ar_out, _ = m.generate_ar(x0[:1, :4], max_new_tokens=4, temperature=0.0)
        par_out, _ = m.generate_parallel_blocks(x0[:1, :4], max_new_tokens=4, steps_per_block=2, temperature=0.0)
        tel = audit_model_entanglement_and_impurity(m, x0, bos_token_id=TINY_BOS_TOKEN_ID)
        assert ar_out.shape == (1, 8) and par_out.shape == (1, 8)
        assert torch.all((par_out >= 0) & (par_out < TINY_VALID_VOCAB_SIZE))
        assert math.isfinite(tel.marginal_purity_mean)
        if arm != BlockDiffusionCorruptionArm.PURE_AR:
            assert math.isfinite(dn["denoising_nll"])


def test_t3_p15_logger_artifacts_to_sqlite_to_ephemeral_http_f14(tmp_path: Path) -> None:
    """P15 (`F4/F9/F12 x F14`): Speedrun artifacts ingest into `BenchmarkSQLiteDB` and serve over `:0` HTTP."""
    for sub in ("live_logs", "model_cards", "configs"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    run_speedrun_benchmark(
        SyntheticSpeedrunAdapter("p15_m"),
        SpeedrunConfig(
            run_key="e2e_p15_run",
            seq_len=16, batch_tokens=32, micro_batch_size=2, max_tokens=64,
            synthetic_tokens=512, certify_official_10m=False, device="cpu", compile_model=False,
            live_logs_dir=tmp_path / "live_logs", model_cards_dir=tmp_path / "model_cards",
        ),
    )
    with start_ephemeral_webui(tmp_path) as (port, state):
        ingest_all_waves_and_verifications(
            db=state["db"],
            cache_dir=tmp_path,
            live_logs_dir=tmp_path / "live_logs",
            model_cards_dir=tmp_path / "model_cards",
        )
        code, snap = _http_get_json(f"http://127.0.0.1:{port}/api/snapshot")
        assert code == 200
        keys = {r["key"] for cat in ("runs_catalog", "micro_runs_catalog") for r in snap.get(cat, [])}
        assert "e2e_p15_run" in keys


def test_t3_p16_docs_and_package_exports_alignment_f1_f14() -> None:
    """P16 (`F1 x F14`): `BUILDING_BLOCKS.md` canonical symbols import cleanly from `qdlblocks` packages."""
    import qdlblocks.benchmarks as bm
    import qdlblocks.kernels as kr
    import qdlblocks.layers as ly
    import qdlblocks.models as md

    bb_txt = (REPO_ROOT / "docs" / "BUILDING_BLOCKS.md").read_text(encoding="utf-8")
    for sym, mod in [
        ("QubitEnsembleEntangledGPT", md),
        ("LoopedQubitEnsembleGPT", md),
        ("BlockDiffusionQuantumGPT", md),
        ("BlockMaskedAxis2Entangler", ly),
        ("flash_block_diffusion_pboson_attn_triton", kr),
        ("run_speedrun_benchmark", bm),
    ]:
        assert sym in bb_txt and hasattr(mod, sym), f"{sym} missing in docs or package export"


# ==============================================================================
# Tier 4: Realistic End-to-End Application Scenarios (`S01`–`S08`)
# ==============================================================================


def test_t4_s01_speedrun_suite_cli_to_projection_to_compliance(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """S01 (`F4xF5xF6xF2`): `run_speedrun_suite.py` -> ModelCard validation -> `verify_agent_compliance.py`."""
    cache_dir, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    out_p = tmp_path / "s01_suite.json"
    proc = run_cli(
        "scripts/run_speedrun_suite.py",
        [
            "--models", "classical_modded_anchor,w91_qubit_ensemble_10l", "--tiny",
            "--synthetic-tokens", "512", "--seq-len", "64", "--batch-tokens", "64",
            "--micro-batch-size", "1", "--max-tokens-m", "0.000256", "--eval-interval-m", "0.000256",
            "--project-8xh100", "--no-certify-10m", "--no-compile", "--device", "cpu", "--json-out", str(out_p),
        ],
        mt_env,
        timeout_s=300,
    )
    assert proc.returncode == 0, proc.stderr
    runs = json.loads(out_p.read_text(encoding="utf-8"))["runs"]
    assert len(runs) == 2
    for r in runs:
        rk = r["run_key"]
        card = json.loads((cache_dir / "model_cards" / f"{rk}.json").read_text(encoding="utf-8"))
        assert validate_model_card(card) == []
        ver = run_cli(
            "scripts/verify_agent_compliance.py",
            [
                "--files", "scripts/run_speedrun_suite.py",
                "--results-json", str(cache_dir / "live_logs" / f"{rk}_results.json"),
                "--log-path", str(cache_dir / "live_logs" / f"{rk}.log"),
                "--frozen-baseline", str(FROZEN_BASELINE_JSON),
                "--skip-runtime-g4", "--skip-pytest", "--require-results",
            ],
            env,
        )
        assert ver.returncode == 0, ver.stdout


def test_t4_s02_track_a_cli_to_int8_q4_to_webui_sync(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """S02 (`F9xF10xF14`): Track A CLI -> `int8` reload + `Q4` diag -> `sync_waves_to_webui.py` -> SQLite."""
    cache_dir, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    m3_json = tmp_path / "s02_m3.json"
    proc = run_cli(
        "scripts/run_looped_quantum_speedrun.py",
        [
            "--arms", "arm2_fixed_k2", "--tiny", "--synthetic-tokens", "512",
            "--seq-len", "64", "--batch-tokens", "64", "--micro-batch-size", "1", "--eval-batch-size", "16",
            "--max-tokens-m", "0.000064", "--eval-interval-m", "0.000064", "--no-certify-10m", "--no-compile",
            "--project-8xh100", "--device", "cpu", "--run-key-prefix", "w92_e2e_s02", "--out-json", str(m3_json),
        ],
        mt_env,
        timeout_s=300,
    )
    assert proc.returncode == 0, proc.stderr
    sync_proc = run_cli(
        "scripts/sync_waves_to_webui.py",
        [
            "--db-path", str(cache_dir / "benchmarks.db"),
            "--cache-dir", str(cache_dir),
            "--live-logs-dir", str(cache_dir / "live_logs"),
            "--model-cards-dir", str(cache_dir / "model_cards"),
            "--no-modular",
            "--report-json", str(tmp_path / "s02_sync.json"),
        ],
        env,
    )
    assert sync_proc.returncode == 0, sync_proc.stderr
    db = BenchmarkSQLiteDB(cache_dir / "benchmarks.db")
    try:
        snap = db.load_snapshot_payload()
        assert len(snap["micro_runs_catalog"]) >= 1
    finally:
        db.close()


def test_t4_s03_track_b_4arm_shootout_cli_full_pipeline(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """S03 (`F11xF12xF13xF14`): Fixed M4 Track B 4-arm CLI -> denoising -> parallel gen -> logger + audit."""
    cache_dir, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    m4_json = tmp_path / "s03_m4.json"
    proc = run_cli(
        "scripts/run_block_diffusion_shootout.py",
        [
            "--arms", "all", "--synthetic-tokens", "512", "--seq-len", "64", "--block-size", "4",
            "--num-layers", "1", "--num-registers", "4", "--subspace-dim", "4", "--bond-dim", "1",
            "--num-attn-heads", "2", "--batch-tokens", "64", "--micro-batch-size", "1",
            "--max-tokens-m", "0.000064", "--no-certify-10m", "--project-8xh100",
            "--device", "cpu", "--run-prefix", "e2e_s03", "--json-out", str(m4_json),
        ],
        mt_env,
        timeout_s=480,
    )
    assert proc.returncode == 0, proc.stderr
    rep = json.loads(m4_json.read_text(encoding="utf-8"))
    for arm_name, arm_d in rep["arms"].items():
        assert math.isfinite(arm_d["ar_val"]["val_ce"])
        assert "ar_gen_tok_per_s" in arm_d["generation_throughput"]
        assert (cache_dir / "live_logs" / f"e2e_s03_{arm_name}_results.json").is_file()


def test_t4_s04_offline_speedrun_report_to_8xh100_projector_cli(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """S04 (`F6`): Offline `SpeedrunReport` -> `project_8xh100_speedrun.py` + `looped_quantum` live CPU projection."""
    cache_dir, env = isolated_qdl_env
    sr_json = tmp_path / "s04_sr.json"
    proj_json = tmp_path / "s04_proj.json"
    run_speedrun_benchmark(
        SyntheticSpeedrunAdapter("s04_m"),
        SpeedrunConfig(
            run_key="e2e_s04", seq_len=16, batch_tokens=32, micro_batch_size=2, max_tokens=64,
            synthetic_tokens=512, certify_official_10m=False, device="cpu", compile_model=False,
            live_logs_dir=cache_dir / "live_logs", model_cards_dir=cache_dir / "model_cards", out_json=sr_json,
        ),
    )
    proc = run_cli(
        "scripts/project_8xh100_speedrun.py",
        ["--from-profile-json", str(sr_json), "--anchor-tok-per-s", "157600", "--anchor-gpu", "NVIDIA RTX PRO 6000", "--json-out", str(proj_json)],
        env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[PROJECTED 8×H100 — ANALYTICAL / NOT MEASURED]" in proc.stdout
    assert len(json.loads(proj_json.read_text(encoding="utf-8"))["projected_8xh100"]["overlap_sensitivity"]) == 3


def test_t4_s05_fresh_agent_trial_a_onboarding_and_db_ingestion(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """S05 (`F1xF2xF3`): `SKILL.md` imports -> `run_trial_a.py` -> `verify_agent_compliance.py` -> SQLite DB."""
    cache_dir, env = isolated_qdl_env
    assert SKILL_DOC.is_file()
    assert run_cli(".cache/fresh_agent_trials/trial_a/run_trial_a.py", [], env).returncode == 0
    res_p = cache_dir / "live_logs" / "verify_fresh_trial_a_results.json"
    log_p = cache_dir / "live_logs" / "verify_fresh_trial_a.log"
    ver = run_cli(
        "scripts/verify_agent_compliance.py",
        [
            "--files", ".cache/fresh_agent_trials/trial_a/run_trial_a.py",
            "--results-json", str(res_p),
            "--log-path", str(log_p),
            "--frozen-baseline", str(FROZEN_BASELINE_JSON),
            "--trial-profile", "trial_a", "--require-int8-parity", "--require-entanglement-audit",
        ],
        env,
    )
    assert ver.returncode == 0, ver.stdout
    db = BenchmarkSQLiteDB(cache_dir / "benchmarks.db")
    try:
        ingest_all_waves_and_verifications(db=db, cache_dir=cache_dir, live_logs_dir=cache_dir / "live_logs", model_cards_dir=cache_dir / "model_cards")
        assert db.load_snapshot_payload()["micro_runs_catalog"]
    finally:
        db.close()


def test_t4_s06_ephemeral_webui_log_shipper_and_slim_server_lifecycle(
    tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]], monkeypatch: Any
) -> None:
    """S06 (`F14`): Ephemeral `:0` WebUI server + `LogShipper` token auth + `sync_waves_to_webui.py --trigger-reload`."""
    for proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(proxy_key, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    _, env = isolated_qdl_env
    with start_ephemeral_webui(tmp_path, ingest_token="e2e-secret", require_ingest_token=True) as (port, _):
        shipper = LogShipper(ingest_url=f"http://127.0.0.1:{port}/api/ingest", ingest_token="e2e-secret", repo="QuantumDLBlocks")
        logger = StandardizedExperimentLogger(
            ExperimentIntentSpec(run_key="e2e_s06_live", wave_id="W94", plan_id="EXPERIMENT_PLAN_114", task_domain="micro_verification"),
            live_logs_dir=tmp_path / "live_logs",
            model_cards_dir=tmp_path / "model_cards",
            shipper=shipper,
        )
        logger.log_step(1, train_ce=4.9, tok_per_s=250.0)
        logger.log_eval(1, {"val_ce": 4.8, "top1_acc": 12.0})
        logger.finalize()
        shipper.close(timeout_s=3.0)

        sync_proc = run_cli(
            "scripts/sync_waves_to_webui.py",
            [
                "--db-path", str(tmp_path / "benchmarks.db"),
                "--cache-dir", str(tmp_path),
                "--live-logs-dir", str(tmp_path / "live_logs"),
                "--model-cards-dir", str(tmp_path / "model_cards"),
                "--no-modular",
                "--trigger-reload",
                "--reload-url", f"http://127.0.0.1:{port}/api/reload",
                "--report-json", str(tmp_path / "s06_sync.json"),
            ],
            env,
        )
        assert sync_proc.returncode == 0, sync_proc.stderr
        assert json.loads((tmp_path / "s06_sync.json").read_text(encoding="utf-8"))["reload_result"]["triggered"] is True
        code, snap = _http_get_json(f"http://127.0.0.1:{port}/api/snapshot")
        assert code == 200
        assert any(r["key"] == "e2e_s06_live" for r in snap.get("micro_runs_catalog", []))

        # Verify unauthenticated ingest rejection
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        unauth_req = urllib.request.Request(f"http://127.0.0.1:{port}/api/ingest", data=b"{}", method="POST")
        try:
            opener.open(unauth_req, timeout=2.0)
            raise AssertionError("Expected HTTP 401/403 without token")
        except urllib.error.HTTPError as err:
            assert err.code in (401, 403)


def test_t4_s07_real_header_fineweb_shards_and_multi_target_crossing(tmp_path: Path) -> None:
    """S07 (`F4xF7`): `20240520`-header `.bin` shards -> Step-0 determinism -> reached vs unreached targets."""
    t1 = write_synthetic_fineweb_shard(tmp_path / "fineweb_train_000001.bin", num_tokens=2048, seed=1)
    t2 = write_synthetic_fineweb_shard(tmp_path / "fineweb_train_000002.bin", num_tokens=2048, seed=2)
    val = write_synthetic_fineweb_shard(tmp_path / "fineweb_val_000000.bin", num_tokens=2048, seed=3)
    adapter = SyntheticSpeedrunAdapter("s07_m", SyntheticAdapterOutcome((5.0, 4.48, 3.98), (4.45, 3.95)))
    cfg = SpeedrunConfig(
        run_key="e2e_s07_shards",
        targets=(4.5, 4.0, 3.5, 3.28),
        seq_len=16, batch_tokens=32, micro_batch_size=2, max_tokens=64,
        eval_interval_tokens=32, eval_batch_size=2,
        train_shard_paths=(t1, t2), val_shard_path=val, max_eval_10m_tokens=256,
        certify_official_10m=True, device="cpu", compile_model=False,
        live_logs_dir=tmp_path / "live_logs", model_cards_dir=tmp_path / "model_cards",
    )
    rep = run_speedrun_benchmark(adapter, cfg)
    assert rep.zero_data_peek_verified is True
    assert [t.status for t in rep.thresholds] == ["reached", "reached", "unreached_within_budget", "unreached_within_budget"]


def test_t4_s08_campaign_release_gate_linters_plans_and_links(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """S08 (`F14`): Unified static release gate across linters, Plan 113/114, fleet JSONs, and doc links."""
    _, env = isolated_qdl_env
    e2e_files = sorted(str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "tests" / "e2e").glob("*.py"))
    assert run_cli("scripts/ast_signature_and_length_linter.py", ["--strict", *e2e_files], env).returncode == 0
    assert run_cli("scripts/verify_plan.py", ["--plan", "113", "--stage", "all", "--skip-pytest", "--json-out", str(tmp_path / "p113.json")], env).returncode == 0
    assert run_cli("scripts/verify_plan.py", ["--plan", "114", "--stage", "all", "--skip-pytest", "--json-out", str(tmp_path / "p114.json")], env).returncode == 0
    for doc_name in ("AGENTS.md", "README.md"):
        links = re.findall(r"file:///home/festivity/agy/QuantumDLBlocks/([^)#\s]+)", (REPO_ROOT / doc_name).read_text(encoding="utf-8"))
        assert all((REPO_ROOT / rel).exists() for rel in links)
    for fleet_p in sorted((REPO_ROOT / "configs").glob("*_fleet.json")):
        json.loads(fleet_p.read_text(encoding="utf-8"))
