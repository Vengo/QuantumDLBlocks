"""Tier 5 Adversarial Hardening Regression Suite (`M5` / `challenger_m5_t5_1` & `challenger_m5_t5_2`).

Covers all confirmed Tier 5 defects:
1. `StandardizedExperimentLogger` forwarding `live_logs_dir` to `normalize_raw_result_to_model_card` (zero `.cache/live_logs/` leak).
2. `verify_plan.py` rejecting non-numeric plan IDs, preserving `0113 -> 113`, and catching AST violations via `LinterConfig`.
3. `verify_agent_compliance.py` catching dynamic `getattr(torch, ...)` ops inside `dict[str, Tensor]` / `Tensor` runtime probes,
   preserving clean `dict[str, Tensor]` probes, and handling corrupt `--frozen-baseline` / `--results-json` cleanly.
4. `SpeedrunHarness` running full budget on `targets=()` and blocking `torch.from_file` in `_TrainingShardReadSpy`.
5. `Roofline8xH100Projector` rejecting `batch_tokens <= 0` / `h100_batch <= 0` and parsing `"ms_per_step": None` / `"step_ms"`.
6. `audit_qubit_checkpoint.py` missing-checkpoint, `"config"` key, and missing-val-shard checks.
7. `LoopedQubitEnsembleConfig` validation + `qdlblocks.layers` exports + `tests/e2e/conftest.py` `QDL_E2E_BLOCKED_DB_PATH`.
8. `sync_waves_to_webui.py` `ProxyHandler({})` + `30s` reload timeout + `run_block_diffusion_shootout.py` early-stop `stage1_ar_wall_s`.
9. `speedrun_adapters.py` compile idempotency, `ro.extract_readout_features` dispatch guard, and full `batch_tokens` on grad-accum.
"""

from __future__ import annotations

import http.server
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SCRIPTS_DIR: Path = REPO_ROOT / "scripts"
SRC_DIR: Path = REPO_ROOT / "src"

for _p in (str(REPO_ROOT), str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _clean_cpu_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "ALL_PROXY", "all_proxy", "RPC_PROXY_DEST_OVERRIDE"):
        env.pop(k, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if extra:
        env.update(extra)
    return env


def _write_synthetic_shard(path: Path, num_tokens: int = 512) -> Path:
    hdr = np.zeros(256, dtype=np.int32)
    hdr[0], hdr[1], hdr[2] = 20240520, 1, int(num_tokens)
    path.write_bytes(hdr.tobytes() + (np.arange(num_tokens, dtype=np.uint16) % 64).tobytes())
    return path


def test_standardized_experiment_logger_does_not_leak_to_default_live_logs_dir(tmp_path: Path) -> None:
    """Verify isolated `StandardizedExperimentLogger` never writes `.log` files into `<repo>/.cache/live_logs/`."""
    from qdlblocks.benchmarks.experiment_logger import ExperimentIntentSpec, StandardizedExperimentLogger
    from qdlblocks.benchmarks.log_shipper import LogShipper
    from qdlblocks.benchmarks.model_card import DEFAULT_LIVE_LOGS_DIR

    run_key = "__tier5_reg_no_leak__"
    default_log = DEFAULT_LIVE_LOGS_DIR / f"{run_key}.log"
    if default_log.exists():
        default_log.unlink()
    try:
        logger = StandardizedExperimentLogger(
            ExperimentIntentSpec(run_key=run_key, wave_id="W99", plan_id="EXPERIMENT_PLAN_999"),
            live_logs_dir=tmp_path / "live_logs",
            model_cards_dir=tmp_path / "model_cards",
            shipper=LogShipper(ingest_url=None),
        )
        logger.log_step(1, train_ce=5.0, tok_per_s=100.0)
        logger.log_eval(1, {"val_ce": 4.9, "top1_acc": 5.0})
        logger.finalize()
        assert (tmp_path / "live_logs" / f"{run_key}.log").exists()
        assert not default_log.exists(), f"Leaked log outside isolated dir: {default_log}"
    finally:
        if default_log.exists():
            default_log.unlink()


def test_verify_plan_rejects_malformed_plan_id_and_catches_ast_violations(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify `verify_plan.py` rejects non-numeric `--plan`, normalizes `0113`, and catches AST errors."""
    import verify_plan

    for bad in ("abc", "", "---"):
        with pytest.raises(ValueError):
            verify_plan.normalize_plan_id(bad)
        out_p = tmp_path / f"bad_{abs(hash(bad))}.json"
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "verify_plan.py"), f"--plan={bad}", "--skip-pytest", "--json-out", str(out_p)],
            cwd=str(REPO_ROOT), env=_clean_cpu_env(), text=True, capture_output=True, check=False,
        )
        assert proc.returncode == 1
        assert json.loads(out_p.read_text(encoding="utf-8"))["metrics"]["overall_pass"] is False

    num, p113 = verify_plan.normalize_plan_id("0113")
    assert num == "113" and p113.name == "EXPERIMENT_PLAN_113.md"

    ex_dir = tmp_path / "examples"
    ex_dir.mkdir()
    (ex_dir / "bad_plan997_demo.py").write_text(
        "def too_many_args(a, b, c, d, e, f, g, h, i, j):\n    return a + j\n", encoding="utf-8"
    )
    (tmp_path / "tests").mkdir()
    monkeypatch.setattr(verify_plan, "ROOT_DIR", tmp_path)
    res = verify_plan.audit_plan_implementation_files("997", dry_run=False)
    assert res["ast_violations_count"] >= 1 and res["post_implement_pass"] is False


def test_verify_agent_compliance_g4_catches_runtime_dynamic_ops_and_corrupt_json(tmp_path: Path) -> None:
    """Verify G4 catches dynamic forbidden ops in dict/Tensor probes, keeps clean dict probes green, and handles bad JSON."""
    for name, body in (
        (
            "dict_bad_probe.py",
            'import torch\ndef compliance_g4_probe():\n    x = torch.randn(2, 4, requires_grad=True)\n'
            '    e = getattr(torch, "exp")(x)\n    c = getattr(torch, "complex")(e, e)\n'
            '    return {"loss": c.abs().square().sum(), "out": e}\n',
        ),
        (
            "tensor_bad_probe.py",
            'import torch\ndef compliance_g4_probe():\n    x = torch.randn(2, 4, requires_grad=True)\n'
            '    return getattr(torch, "exp")(x).sum()\n',
        ),
    ):
        p = tmp_path / name
        p.write_text(body, encoding="utf-8")
        out_j = tmp_path / f"{p.stem}.json"
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "verify_agent_compliance.py"), "--files", str(p), "--json-out", str(out_j)],
            cwd=str(REPO_ROOT), env=_clean_cpu_env(), text=True, capture_output=True, check=False,
        )
        assert proc.returncode == 1
        assert json.loads(out_j.read_text(encoding="utf-8"))["gates"]["G4"]["passed"] is False

    clean_dict = tmp_path / "dict_clean_probe.py"
    clean_dict.write_text(
        '"""Clean dict probe."""\nimport torch\n'
        "def compliance_g4_probe():\n"
        "    u = torch.randn(2, 4, requires_grad=True)\n"
        "    y = 0.5 * (1.0 + u * torch.rsqrt(1.0 + u.square()))\n"
        "    return {'loss': y.square().sum(), 'out': y}\n",
        encoding="utf-8",
    )
    out_clean = tmp_path / "dict_clean.json"
    proc_ok = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "verify_agent_compliance.py"), "--files", str(clean_dict), "--json-out", str(out_clean)],
        cwd=str(REPO_ROOT), env=_clean_cpu_env(), text=True, capture_output=True, check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert json.loads(out_clean.read_text(encoding="utf-8"))["gates"]["G4"]["passed"] is True

    corrupt_json = tmp_path / "corrupt.json"
    corrupt_json.write_text("{bad json", encoding="utf-8")
    for flag, out_name in (("--frozen-baseline", "bad_base.json"), ("--results-json", "bad_res.json")):
        out_err = tmp_path / out_name
        proc_err = subprocess.run(
            [
                sys.executable, str(SCRIPTS_DIR / "verify_agent_compliance.py"),
                "--files", str(clean_dict), flag, str(corrupt_json), "--json-out", str(out_err),
            ],
            cwd=str(REPO_ROOT), env=_clean_cpu_env(), text=True, capture_output=True, check=False,
        )
        assert proc_err.returncode == 1
        assert out_err.exists()
        assert json.loads(out_err.read_text(encoding="utf-8"))["overall_pass"] is False


def test_speedrun_harness_empty_targets_runs_full_budget_and_blocks_from_file(tmp_path: Path) -> None:
    """Verify `targets=()` runs full token budget and `_TrainingShardReadSpy` intercepts `torch.from_file`."""
    from qdlblocks.benchmarks.speedrun_harness import SpeedrunConfig, _TrainingShardReadSpy, run_speedrun_benchmark

    class _DummyAdapter:
        name = "dummy"
        total_params = 100
        active_dense_params = 100
        zero_data_peek_legal = True

        def build_fresh_model(self, device: torch.device) -> torch.nn.Module:
            return torch.nn.Linear(4, 4).to(device)

        def step_batch(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            return torch.tensor(4.5, requires_grad=True)

        def eval_rep64k(self, val_tokens: tuple[torch.Tensor, torch.Tensor]) -> float:
            return 4.5

        def eval_official_10m(self) -> dict[str, Any]:
            return {"val_ce": 4.5}

    tr = _write_synthetic_shard(tmp_path / "fineweb_train_000001.bin")
    va = _write_synthetic_shard(tmp_path / "fineweb_val_000000.bin")

    with _TrainingShardReadSpy((tr,)) as spy:
        _ = torch.from_file(str(tr), shared=False, size=8, dtype=torch.uint8)
    assert any("torch.from_file" in v for v in spy.violations)

    cfg = SpeedrunConfig(
        run_key="tier5_reg_empty_targets",
        targets=(),
        seq_len=16,
        batch_tokens=32,
        micro_batch_size=2,
        max_tokens=128,
        eval_interval_tokens=32,
        eval_batch_size=2,
        train_shard_paths=(tr,),
        val_shard_path=va,
        device="cpu",
        compile_model=False,
        certify_official_10m=False,
        live_logs_dir=tmp_path / "live_logs",
        model_cards_dir=tmp_path / "model_cards",
    )
    rep = run_speedrun_benchmark(_DummyAdapter(), cfg)
    assert rep.status != "early_stopped_all_targets"
    assert rep.measured["total_steps"] == 4


def test_roofline_projector_rejects_zero_batch_and_parses_none_or_step_ms() -> None:
    """Verify `Roofline8xH100Projector` parses `"ms_per_step": None`/`"step_ms"` and rejects `batch_tokens <= 0`."""
    from qdlblocks.benchmarks.roofline_h100_projector import (
        HardwareAnchorSpec,
        ModelProfileTelemetry,
        model_profile_from_json,
        project_single_gpu_to_8xh100,
    )

    prof = model_profile_from_json({"profiles": [{"name": "x", "ms_per_step": None, "step_ms": 12.5}]})
    assert prof.step_time_ms == 12.5

    bad = ModelProfileTelemetry(
        name="zero", seq_len=128, batch_tokens=0, step_time_ms=10.0, steady_tok_per_s=0.0,
        fwd_bwd_flops=1e9, hbm_bytes_est=1e6, muon_param_bytes=1e6, adam_param_bytes=1e6,
        embed_param_bytes=1e6, num_layers=2, is_compute_bound=True,
    )
    anchor = HardwareAnchorSpec(gpu_name="RTX 5060 Ti", classical_anchor_tok_per_s=20_000.0, classical_anchor_step_ms=500.0)
    with pytest.raises(ValueError):
        project_single_gpu_to_8xh100(bad, anchor=anchor, h100_global_batch_tokens=0)


def test_audit_qubit_checkpoint_missing_config_key_and_missing_val_shard(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify `audit_qubit_checkpoint.py` fails on missing ckpt/val-shard and supports `"config"` payload key."""
    import audit_qubit_checkpoint
    from qdlblocks.models.qubit_ensemble_entangled_gpt import QubitEnsembleEntangledGPT, QubitEnsembleModelConfig

    missing_ckpt = tmp_path / "does_not_exist.pt"
    proc_miss = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "audit_qubit_checkpoint.py"), "--checkpoint", str(missing_ckpt), "--synthetic-smoke", "--device", "cpu"],
        cwd=str(REPO_ROOT), env=_clean_cpu_env(), text=True, capture_output=True, check=False,
    )
    assert proc_miss.returncode != 0

    tiny_cfg = QubitEnsembleModelConfig(
        vocab_size=256, valid_vocab_size=240, bos_token_id=239, num_layers=2, macro_schedule="1:1",
        num_registers=4, qubits_per_register=2, subspace_dim=4, num_phases=8, bond_dim=2, num_attn_heads=2,
        lift_mode="kronecker", pairing_mode="born_butterfly", readout_mode="coupled_proto", num_ve_banks=1,
        num_prototypes=16, rays_per_register=4, max_seq_len=64, cond_inject_purity_ceil=0.0,
    )
    model = QubitEnsembleEntangledGPT(tiny_cfg)
    ckpt_p = tmp_path / "cfg_key_ckpt.pt"
    torch.save({"config": vars(tiny_cfg), "model_state_dict": model.state_dict()}, ckpt_p)
    out_j = tmp_path / "audit_cfg_key.json"
    res = audit_qubit_checkpoint.run_checkpoint_audit(
        audit_qubit_checkpoint.AuditCheckpointConfig(
            checkpoint=ckpt_p, device="cpu", seq_len=32, eval_batch_size=2,
            eval_rep64k=False, eval_10m=False, synthetic_smoke=False, json_out=str(out_j),
        )
    )
    assert res["metrics"]["passed"] is True and res["metrics"]["int8_reload_delta"] == 0.0

    monkeypatch.setattr(audit_qubit_checkpoint, "DEFAULT_FINEWEB_VAL_PATH", tmp_path / "missing_val.bin")
    with pytest.raises(FileNotFoundError):
        audit_qubit_checkpoint.run_checkpoint_audit(
            audit_qubit_checkpoint.AuditCheckpointConfig(
                checkpoint=ckpt_p, device="cpu", seq_len=32, eval_batch_size=2,
                eval_rep64k=True, eval_10m=False, synthetic_smoke=False, json_out=None,
            )
        )


def test_looped_config_validation_layers_exports_and_e2e_blocked_db_env(tmp_path: Path) -> None:
    """Verify `LoopedQubitEnsembleConfig` bounds, `qdlblocks.layers` exports, and E2E `QDL_E2E_BLOCKED_DB_PATH`."""
    import qdlblocks.layers as q_layers
    from qdlblocks.models.looped_qubit_ensemble_gpt import LoopedQubitEnsembleConfig
    from tests.e2e.conftest import make_isolated_env

    for bad_kw in (
        {"bond_dim": 0},
        {"num_registers": 0, "num_attn_heads": 1},
        {"num_phases": 0},
        {"residual_scale_mode": "bogus_mode"},
        {"lift_mode": "kronecker", "qubits_per_register": 4, "subspace_dim": 4},
    ):
        base = {"num_registers": 4, "subspace_dim": 4, "qubits_per_register": 2, "num_attn_heads": 2}
        base.update(bad_kw)
        with pytest.raises(ValueError):
            LoopedQubitEnsembleConfig(**base)  # type: ignore[arg-type]

    for sym in ("SU2GeodesicInputInjector", "LoopStepPhaseConditioner", "born_power_probs", "eval_chunked_per_token_nll", "_WeightedParsevalProtoChunkedCEFn"):
        assert hasattr(q_layers, sym), f"Missing qdlblocks.layers export: {sym}"

    iso_env = make_isolated_env(tmp_path / "e2e_iso")
    assert Path(iso_env["QDL_E2E_BLOCKED_DB_PATH"]).name == "benchmarks.db"


def test_sync_waves_to_webui_reload_survives_proxy_and_slow_server(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify `trigger_webui_reload` bypasses `http_proxy` and handles `> 3.0s` live reload cleanly."""
    import sync_waves_to_webui

    assert sync_waves_to_webui.DEFAULT_RELOAD_TIMEOUT_SEC >= 30.0

    class _SlowReloadHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            time.sleep(3.3)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowReloadHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
        monkeypatch.delenv("NO_PROXY", raising=False)
        res = sync_waves_to_webui.trigger_webui_reload(f"http://127.0.0.1:{port}/api/reload")
        assert res["triggered"] is True and res["status_code"] == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_speedrun_adapters_compile_idempotency_and_early_stop_shootout_wall(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify W90/W91 compile idempotency, grad-accum `batch_tokens`, and early-stop `stage1_ar_wall_s`."""
    from qdlblocks.benchmarks.speedrun_adapters import (
        BlockDiffusionSpeedrunAdapter,
        QubitEnsembleSpeedrunAdapter,
        Wave90DeepQuantumSpeedrunAdapter,
    )
    from qdlblocks.benchmarks.speedrun_harness import SpeedrunConfig
    from qdlblocks.models.block_diffusion_quantum_gpt import BlockDiffusionCorruptionArm, BlockDiffusionQuantumConfig
    from scripts.run_block_diffusion_shootout import ShootoutRunOptions, run_shootout_suite

    for ad in (QubitEnsembleSpeedrunAdapter(preset="tiny"), Wave90DeepQuantumSpeedrunAdapter(arm_id="w90a")):
        ad.compile_summary = {"sentinel": 1}
        assert ad.activate_post_step0_compile() == {"sentinel": 1}

    captured_bt: list[int] = []
    import qdlblocks.benchmarks.qubit_ensemble_runner as qe_runner

    orig_build_opts = qe_runner.build_qubit_ensemble_optimizers

    def _spy_build_opts(model: Any, **kwargs: Any) -> Any:
        captured_bt.append(int(kwargs["batch_tokens"]))
        return orig_build_opts(model, **kwargs)

    monkeypatch.setattr(qe_runner, "build_qubit_ensemble_optimizers", _spy_build_opts)
    bd_cfg = BlockDiffusionQuantumConfig(
        vocab_size=256, valid_vocab_size=240, bos_token_id=239, mask_token_id=240,
        num_phases=16, num_registers=8, qubits_per_register=2, subspace_dim=4, bond_dim=1,
        num_attn_heads=2, num_layers=1, macro_schedule="1:1", lift_mode="double_phase_stiefel",
        readout_mode="coupled_proto", num_ve_banks=1, num_prototypes=16, rays_per_register=4,
        block_size=4, corruption_arm=BlockDiffusionCorruptionArm.PURE_AR,
    )
    bd_ad = BlockDiffusionSpeedrunAdapter(model_cfg=bd_cfg, compile_model=False)
    bd_ad.configure_run(
        SpeedrunConfig(run_key="bt_ga", seq_len=16, micro_batch_size=1, batch_tokens=512, max_tokens=1024, compile_model=False, device="cpu"),
        total_steps=2,
    )
    bd_ad.build_fresh_model(torch.device("cpu"))
    assert captured_bt == [512]

    out_json = tmp_path / "pi3_early.json"
    rep = run_shootout_suite(
        ShootoutRunOptions(
            arms=("pure_ar",), budget_mode="matched_wall_clock", max_tokens_m=0.000032, max_wall_min=5.0,
            seq_len=16, block_size=4, clean_mask_mode="token_causal", num_layers=1, num_registers=4, subspace_dim=4,
            bond_dim=1, num_attn_heads=2, macro_schedule="1:1", lift_mode="double_phase_stiefel",
            ar_loss_weight=1.0, bd_loss_weight=1.0, use_nelbo_weight=True, batch_tokens=16, micro_batch_size=1,
            synthetic_tokens=512, certify_10m=False, project_8xh100=False, sync_webui=False, out_json=out_json,
            run_prefix="tier5_pi3_early", seed=7, device="cpu", compile_model=False, prove_it_3=True,
            live_logs_dir=tmp_path / "logs", model_cards_dir=tmp_path / "cards",
        )
    )
    arm_a_wall = float(rep["arms"]["arm_a_ar_warmup"]["train_wall_s"])
    arm_c_stage1 = float(rep["arms"]["arm_c_ar_to_joint"]["stage1_ar_wall_s"])
    assert abs(arm_c_stage1 - arm_a_wall) <= 0.01
