"""Wave 102 Tier 4 End-to-End Real-World Application Workflow Tests (`T4-01`..`T4-08`).

Executes full CLI pipelines, zero-data-peek training-to-evaluation lifecycles, governance &
compliance sweeps, checkpoint souping + TTT calibration, downstream/anchor parity, fleet manifest
validation, INT8/FP8 QAT workflows, and 3-bucket progressive context isolation (`TEST_INFRA.md`).
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import shlex
from typing import Any

import pytest
import torch

from qdlblocks.benchmarks.experiment_logger import parse_experiment_intent_block
from qdlblocks.benchmarks.wave83_checkpoint_soup_and_quench_diagnostics import (
    interpolate_state_dicts_riemannian_or_linear,
)
from qdlblocks.layers.qubit_phase_lift import Int8EquatorialPhaseTable
from qdlblocks.models import CompiledLeaderboardClassicalConfig, CompiledLeaderboardClassicalGPT

from .conftest import (
    P10_MAX_COMPILE_WALL_S,
    REPO_ROOT,
    TINY_BOS_TOKEN_ID,
    TINY_DC,
    TINY_VALID_VOCAB_SIZE,
    TINY_VOCAB_SIZE,
    TPU_V5E1_MIN_MODEL_MFU_PCT,
    TPU_V5E1_PEAK_TFLOPS,
    assert_strict_quantum_purity,
    json_loads_strict_rfc8259,
    make_tiny_model_cfg,
    make_tiny_optim_cfg,
    make_tiny_readout_cfg,
    make_tiny_tokens,
    require_target_module,
    require_target_script,
    run_w102_cli,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
pytestmark = pytest.mark.tier4

P0_BENCH_SCRIPT: str = "scripts/bench_wave101_torchtpu_mfu.py"
M2_BENCH_SCRIPT: str = "scripts/bench_wave102_pallas_mfu.py"
M3_TTT_SCRIPT: str = "scripts/eval_wave102_test_time_and_downstream.py"
M3_DS_SCRIPT: str = "scripts/eval_downstream_ar.py"
M4_RUNNER_SCRIPT: str = "scripts/run_wave102_tpu_and_gpu_scaling.py"
FLEET_MANIFEST_REL: str = "configs/wave102_tpu_v5e1_fleet.json"
DOWNSTREAM_REQUIRED_METRICS: tuple[str, ...] = (
    "lambada",
    "hellaswag",
    "piqa",
    "arc_easy",
    "induction_mqar",
    "rare_rep_and_zipf",
)

WAVE102_GOVERNANCE_TARGETS: tuple[str, ...] = (
    "src/qdlblocks/kernels/tpu_pallas_born_attn.py",
    "src/qdlblocks/layers/wave102_unbounded_factored_readout.py",
    "src/qdlblocks/optim/wave102_xla_optimizers.py",
    "src/qdlblocks/models/wave102_xla_and_looped_quantum_gpt.py",
    "scripts/bench_wave102_pallas_mfu.py",
    "scripts/eval_wave102_test_time_and_downstream.py",
    "scripts/eval_downstream_ar.py",
    "scripts/run_wave102_tpu_and_gpu_scaling.py",
)


# ==============================================================================
# Tier 4 Real-World End-to-End Scenarios (T4-01 .. T4-08)
# ==============================================================================
def test_t4_01_full_benchmark_cli_to_json_and_purity_pipeline(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """T4-01: Execute `P0` baseline and `M2` Flash-Born benchmark CLIs end-to-end and verify `.cache` schemas."""
    _, env = isolated_w102_env
    require_target_script(M2_BENCH_SCRIPT, "M2")
    for idx_s, script_rel in enumerate((P0_BENCH_SCRIPT, M2_BENCH_SCRIPT)):
        out_json = tmp_path / f"t4_01_{idx_s}.json"
        extra = ["--bipartite-mat-dim", "4", "--ve-num-phases", "16", "--no-bfloat16-weights"] if idx_s == 0 else []
        proc = run_w102_cli(
            script_rel,
            [
                "--device", "cpu", "--compile-backend", "eager",
                "--micro-batch", "1", "--seq-len", "64", "--vocab-pad", "256",
                "--num-layers", "2", "--complex-dim", "64", "--duration-s", "0.05",
                "--warmup-steps", "1", "--sync-interval", "1", "--include-opt",
                "--self-check-purity", "--measure-flop-counter", *extra,
                "--json-out", str(out_json),
            ],
            env=env,
        )
        assert proc.returncode == 0, f"{script_rel} failed:\n{proc.stdout}\n{proc.stderr}"
        payload = json_loads_strict_rfc8259(out_json.read_text(encoding="utf-8"))
        assert payload["purity_check"]["op_purity_passed"] is True
        assert payload["purity_check"]["int8_delta_max"] == 0.0
        assert payload["purity_check"]["hot_step_item_syncs"] == 0
        assert payload["flop_counter"]["flop_parity_rel_err_pct"] < 1.0
        assert payload["benchmark"]["nan_steps"] == 0


def test_t4_02_zero_peek_train_cpu_ema_rep64k_to_official_eval(
    isolated_w102_env: tuple[Path, dict[str, str]],
    synthetic_tiny_w102_shards: dict[str, Any],
    tmp_path: Path,
) -> None:
    """T4-02: End-to-end isolated training run with CPU EMA, `StandardizedExperimentLogger`, and Shard-0 eval."""
    cache_dir, env = isolated_w102_env
    require_target_script(M4_RUNNER_SCRIPT, "M4")
    run_key = "w102_t4_02_smoke"
    out_dir = tmp_path / "run_out"
    proc = run_w102_cli(
        M4_RUNNER_SCRIPT,
        [
            "--run-key", run_key,
            "--device", "cpu",
            "--topology-mode", "looped_k3",
            "--d-c", "64",
            "--n-heads", "4",
            "--vocab-size", str(TINY_VALID_VOCAB_SIZE),
            "--vocab-pad", str(TINY_VOCAB_SIZE),
            "--bos-token-id", str(TINY_BOS_TOKEN_ID),
            "--train-shards", str(synthetic_tiny_w102_shards["train_paths"][0]),
            "--val-path", str(synthetic_tiny_w102_shards["val_path"]),
            "--total-steps", "20",
            "--micro-batch", "2",
            "--seq-len", "32",
            "--ema-update-every", "8",
            "--out-dir", str(out_dir),
            "--tiny",
        ],
        env=env,
    )
    assert proc.returncode == 0, f"T4-02 runner failed:\n{proc.stdout}\n{proc.stderr}"
    log_path = cache_dir / "live_logs" / f"{run_key}.log"
    res_path = cache_dir / "live_logs" / f"{run_key}_results.json"
    assert log_path.is_file() and res_path.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    assert "[EXPERIMENT_INTENT]" in log_text and "COMPLETED " in log_text
    assert parse_experiment_intent_block(log_text).get("run_key") == run_key
    res_data = json_loads_strict_rfc8259(res_path.read_text(encoding="utf-8"))
    assert res_data["completed"] is True
    assert res_data.get("zero_data_peek_verified") is True, (
        f"Runner must explicitly emit zero_data_peek_verified=True in {res_path}"
    )


def test_t4_03_full_governance_ast_rule9_and_33_frozen_hashes(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """T4-03: Full Plan-122, `--strict` AST, Rule-9 autograd, and 33-file frozen-hash governance sweep."""
    _, env = isolated_w102_env
    for rel in WAVE102_GOVERNANCE_TARGETS:
        assert (REPO_ROOT / rel).is_file(), f"Missing Wave 102 target {rel}"

    vp_json = tmp_path / "vp122.json"
    p_vp = run_w102_cli("scripts/verify_plan.py", ["--plan-num", "122", "--skip-pytest", "--json-out", str(vp_json)], env=env)
    assert p_vp.returncode == 0

    ast_json = tmp_path / "ast_all.json"
    p_ast = run_w102_cli(
        "scripts/ast_signature_and_length_linter.py",
        ["--strict", "--out-json", str(ast_json), *WAVE102_GOVERNANCE_TARGETS],
        env=env,
    )
    assert p_ast.returncode == 0, f"AST --strict failed:\n{p_ast.stdout}"

    ag_json = tmp_path / "ag_all.json"
    p_ag = run_w102_cli(
        "scripts/custom_autograd_efficiency_linter.py",
        ["--paths", *WAVE102_GOVERNANCE_TARGETS[:4], "--json-out", str(ag_json)],
        env=env,
    )
    assert p_ag.returncode == 0, f"Rule-9 failed:\n{p_ag.stdout}"

    comp_json = tmp_path / "comp_all.json"
    p_comp = run_w102_cli(
        "scripts/verify_agent_compliance.py",
        [
            "--files", *WAVE102_GOVERNANCE_TARGETS,
            "--frozen-baseline", ".cache/frozen_legacy_hashes.json",
            "--skip-runtime-g4", "--skip-pytest", "--json-out", str(comp_json),
        ],
        env=env,
    )
    assert p_comp.returncode == 0, f"Compliance failed:\n{p_comp.stdout}"
    comp = json_loads_strict_rfc8259(comp_json.read_text(encoding="utf-8"))
    assert comp["overall_pass"] is True and comp["gates"]["G2"]["passed"] is True


def test_t4_04_checkpoint_parity_spectral_soup_and_zero_bwd_ttt(
    isolated_w102_env: tuple[Path, dict[str, str]],
    synthetic_tiny_w102_shards: dict[str, Any],
    tmp_path: Path,
) -> None:
    """T4-04: Train/perturb two tiny Wave 102 checkpoints -> `wave83` spectral soup -> TTT eval (`0` bwd)."""
    _, env = isolated_w102_env
    require_target_script(M3_TTT_SCRIPT, "M3")
    m_mod = require_target_module("qdlblocks.models.wave102_xla_and_looped_quantum_gpt", "M4")
    opt_mod = require_target_module("qdlblocks.optim.wave102_xla_optimizers", "M2")
    cls = getattr(m_mod, "Wave102LoopedQuantumGPT", None) or getattr(m_mod, "Wave102XLAAndLoopedQuantumGPT")

    cfg = make_tiny_model_cfg(topology_mode="looped_k3")
    model = cls(cfg)
    bundle = opt_mod.build_wave102_xla_optimizers(model, make_tiny_optim_cfg())
    idx, tgt = make_tiny_tokens(batch=2, seq_len=16)

    model.forward_loss(idx, tgt).backward()
    bundle["step_fn"](1)
    sd_a = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.zero_grad(set_to_none=True)
    model.forward_loss(idx, tgt).backward()
    bundle["step_fn"](2)
    sd_b = {k: v.detach().clone() for k, v in model.state_dict().items()}

    soup_sd, metrics = interpolate_state_dicts_riemannian_or_linear(sd_a, sd_b, alpha=0.5, mode="riemannian_spectral")
    assert metrics["mean_trunk_sv_shrinkage_rescued"] >= 0.0
    model.load_state_dict(soup_sd, strict=True)
    with torch.no_grad():
        tables = [sub for sub in model.modules() if isinstance(sub, Int8EquatorialPhaseTable)]
        assert len(tables) >= 1, "Expected >= 1 Int8EquatorialPhaseTable in T4-04 model"
        for sub in tables:
            q = sub.export_int8()
            b0 = sub(idx).clone()
            sub.load_int8_(q)
            assert float((b0 - sub(idx)).abs().max()) == 0.0

    soup_ckpt = tmp_path / "soup_w102.pt"
    torch.save({"model_family": "quantum", "cfg": asdict(cfg), "model": soup_sd}, soup_ckpt)
    ttt_json = tmp_path / "t4_04_ttt.json"
    proc = run_w102_cli(
        M3_TTT_SCRIPT,
        [
            "--checkpoint", str(soup_ckpt),
            "--val-path", str(synthetic_tiny_w102_shards["val_path"]),
            "--modes", "baseline,carry_only",
            "--max-tokens", "256",
            "--seq-len", "32", "--batch-size", "2",
            "--eval-vocab-chunk", "64", "--no-triton",
            "--json-out", str(ttt_json),
        ],
        env=env,
    )
    assert proc.returncode == 0, f"T4-04 TTT failed:\n{proc.stdout}\n{proc.stderr}"
    ttt = json_loads_strict_rfc8259(ttt_json.read_text(encoding="utf-8"))
    assert ttt["zero_backward_verified"] is True and "carry_only" in ttt["official_10m"]


def test_t4_05_checkpoint_agnostic_downstream_ar_and_classical_anchor(
    isolated_w102_env: tuple[Path, dict[str, str]],
    synthetic_tiny_w102_shards: dict[str, Any],
    tmp_path: Path,
) -> None:
    """T4-05: 6-metric `eval_downstream_ar.py` workflow on both Quantum & Iso-FLOP Classical Anchor."""
    _, env = isolated_w102_env
    require_target_script(M3_DS_SCRIPT, "M3")
    m_mod = require_target_module("qdlblocks.models.wave102_xla_and_looped_quantum_gpt", "M4")
    cls = getattr(m_mod, "Wave102LoopedQuantumGPT", None) or getattr(m_mod, "Wave102XLAAndLoopedQuantumGPT")

    q_cfg = make_tiny_model_cfg(topology_mode="looped_k3")
    q_m = cls(q_cfg)
    q_ckpt = tmp_path / "q_t405.pt"
    torch.save({"cfg": asdict(q_cfg), "model": q_m.state_dict()}, q_ckpt)

    c_cfg = CompiledLeaderboardClassicalConfig(
        vocab_size=TINY_VOCAB_SIZE, embed_dim=TINY_DC, num_heads=4, num_layers=2, hidden_dim=128,
        max_seq_len=64, num_value_embeddings=1, skip_attn_layers=(), long_window_layers=(0,),
        use_flex_doc_swc=False, bfloat16_weights=False,
    )
    c_m = CompiledLeaderboardClassicalGPT(c_cfg)
    c_ckpt = tmp_path / "c_t405.pt"
    torch.save({"cfg": asdict(c_cfg), "model": c_m.state_dict()}, c_ckpt)

    val_p = str(synthetic_tiny_w102_shards["val_path"])
    common_args = [
        "--val-path", val_p,
        "--zipf-source", "bpe_rank_zipf",
        "--max-examples", "2",
        "--max-rare-tokens", "256",
        "--seq-len", "32",
        "--batch-size", "1",
        "--eval-vocab-chunk", "64",
        "--cpu",
        "--no-triton",
    ]
    q_out, c_out = tmp_path / "q_ds.json", tmp_path / "c_ds.json"
    p_q = run_w102_cli(M3_DS_SCRIPT, ["--checkpoint", str(q_ckpt), *common_args, "--json-out", str(q_out)], env=env)
    p_c = run_w102_cli(
        M3_DS_SCRIPT, ["--classical-checkpoint", str(c_ckpt), *common_args, "--json-out", str(c_out)], env=env
    )
    assert p_q.returncode == 0, f"T4-05 quantum failed:\n{p_q.stdout}\n{p_q.stderr}"
    assert p_c.returncode == 0, f"T4-05 classical failed:\n{p_c.stdout}\n{p_c.stderr}"
    q_data = json_loads_strict_rfc8259(q_out.read_text(encoding="utf-8"))
    c_data = json_loads_strict_rfc8259(c_out.read_text(encoding="utf-8"))
    q_ev = q_data["quantum_eval"]
    c_ev = c_data["classical_anchor"]
    assert q_ev["op_purity_exempt"] is False and c_ev["op_purity_exempt"] is True
    assert q_ev["zero_backward_verified"] is True and c_ev["zero_backward_verified"] is True
    assert q_data["training_shard_read_violations"] == [] and c_data["training_shard_read_violations"] == []
    for key in DOWNSTREAM_REQUIRED_METRICS:
        assert key in q_ev and key in c_ev


def test_t4_06_fleet_manifest_and_p10_decision_gate_pipeline(
    isolated_w102_env: tuple[Path, dict[str, str]],
) -> None:
    """T4-06: Parse `configs/wave102_tpu_v5e1_fleet.json`, `--help` all scripts, `<= 4` TPUs, & P0/P0b telemetry."""
    _, env = isolated_w102_env
    manifest_p = REPO_ROOT / FLEET_MANIFEST_REL
    assert manifest_p.is_file(), f"[M4] Missing {FLEET_MANIFEST_REL}"
    manifest = json_loads_strict_rfc8259(manifest_p.read_text(encoding="utf-8"))
    runs = manifest["runs"]
    assert len(runs) >= 1
    tpu_sessions = {str(r["session"]) for r in runs if "tpu" in str(r.get("session", "")).lower()}
    assert len(tpu_sessions) <= 4
    unique_scripts: set[str] = set()
    for entry in runs:
        script_rel = str(entry["script"])
        script_p = REPO_ROOT / script_rel
        assert script_p.is_file(), f"Manifest references missing script {script_rel}"
        assert len(shlex.split(str(entry.get("cli_args", "")))) >= 2
        unique_scripts.add(script_rel)

    for script_rel in sorted(unique_scripts):
        proc = run_w102_cli(script_rel, ["--help"], env=env)
        assert proc.returncode == 0, f"Manifest script {script_rel} --help failed:\n{proc.stderr}"

    assert (REPO_ROOT / M2_BENCH_SCRIPT).is_file() and M2_BENCH_SCRIPT in unique_scripts
    for fname in ("w101_torchtpu_v5e1_bench.json", "w101_torchtpu_v5e1_v65536.json"):
        data = json_loads_strict_rfc8259((REPO_ROOT / ".cache" / fname).read_text(encoding="utf-8"))
        bench = data["benchmark"]
        assert float(bench["tpu_v5e1_peak_tflops"]) == TPU_V5E1_PEAK_TFLOPS
        assert float(bench["mfu_pct"]) < TPU_V5E1_MIN_MODEL_MFU_PCT
        assert float(bench["compile_wall_s"]) < P10_MAX_COMPILE_WALL_S


def test_t4_07_cross_hardware_int8_qat_and_fp8_device_gate_workflow(deterministic_seed: int) -> None:
    """T4-07: Cross-hardware INT8 STE + Equatorial Phase export/reload (`INT8_DELTA == 0.0`) + FP8 CPU guard."""
    _ = deterministic_seed
    ro_mod = require_target_module("qdlblocks.layers.wave102_unbounded_factored_readout", "M2")
    m_mod = require_target_module("qdlblocks.models.wave102_xla_and_looped_quantum_gpt", "M4")
    cls = getattr(m_mod, "Wave102LoopedQuantumGPT", None) or getattr(m_mod, "Wave102XLAAndLoopedQuantumGPT")

    model = cls(make_tiny_model_cfg(topology_mode="looped_k3", enable_int8_ste=True))
    idx, tgt = make_tiny_tokens(batch=2, seq_len=16)
    assert_strict_quantum_purity(lambda: model.forward_loss(idx, tgt))
    with torch.no_grad():
        tables = [sub for sub in model.modules() if isinstance(sub, Int8EquatorialPhaseTable)]
        assert len(tables) >= 1, "Expected >= 1 Int8EquatorialPhaseTable in T4-07 model"
        for sub in tables:
            q = sub.export_int8()
            p0 = sub(idx).clone()
            sub.load_int8_(q)
            assert float((p0 - sub(idx)).abs().max()) == 0.0

    ro_fp8 = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(enable_cuda_fp8=True))
    h_ri = torch.randn((1, 16, TINY_DC * 2), dtype=torch.bfloat16)
    try:
        loss = ro_fp8.forward_loss(h_ri, torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (1, 16)))
        assert torch.isfinite(loss)
    except RuntimeError as exc:
        assert "cuda" in str(exc).lower() or "fp8" in str(exc).lower()


def test_t4_08_progressive_3_bucket_curriculum_and_window_isolation(deterministic_seed: int) -> None:
    """T4-08: 3-bucket (`512->1024->2048` scaled) curriculum + `W=256` & `Compact-WY` `<BOS>` isolation."""
    _ = deterministic_seed
    runner = require_target_module("scripts.run_wave102_tpu_and_gpu_scaling", "M4")
    m_mod = require_target_module("qdlblocks.models.wave102_xla_and_looped_quantum_gpt", "M4")
    cls = getattr(m_mod, "Wave102LoopedQuantumGPT", None) or getattr(m_mod, "Wave102XLAAndLoopedQuantumGPT")

    buckets = ((4, 32), (2, 64), (1, 128))
    runner.validate_progressive_buckets(buckets)
    model = cls(make_tiny_model_cfg(topology_mode="unlooped_12l", window_size=256))
    seen: list[tuple[int, int]] = []
    for step, total in ((1, 12), (5, 12), (10, 12)):
        mb, seq_t = runner.resolve_progressive_bucket(step=step, total_steps=total, buckets=buckets)
        seen.append((mb, seq_t))
        idx, tgt = make_tiny_tokens(batch=mb, seq_len=seq_t)
        model.zero_grad(set_to_none=True)
        loss = model.forward_loss(idx, tgt)
        loss.backward()
        assert torch.isfinite(loss.detach())
    assert len(set(seen)) == 3
