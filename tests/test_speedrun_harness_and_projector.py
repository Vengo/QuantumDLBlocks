"""CPU Unit & Integration Tests for `SpeedrunHarness` & `Roofline8xH100Projector` (`Milestone M2`).

Covers:
1. Step-0 zero-data-peek enforcement (`_TrainingShardReadSpy`, two-shard-path determinism,
   deferred `BOSAlignedMultiShardStreamer`, and explicit rejection of peeking/illegal adapters).
2. Hysteresis-gated `Rep64K` -> Official `10.49M` threshold crossings (`4.5, 4.0, 3.5, 3.28`),
   `unreached_within_budget` records, and strict `train_wall_s` vs. `total_wall_with_eval_s` isolation.
3. Real tiny `ClassicalSpeedrunAdapter` & `QubitEnsembleSpeedrunAdapter` protocol + CPU E2E smoke.
4. `100%` trainable-parameter partitioning (`muon + adam + embed == total`) and 3-regime classification.
5. Strict `"measured"` vs. `"projected_8xh100"` JSON schema separation.
6. `0.665 min` `Modded-NanoGPT` anchor calibration & honest launch-bound scaling (`~8x-15x`, never `>100x`).
7. NVLink 4.0 overlap monotonicity (`layer_pipelined <= bucketed <= blocking`).
8. CLI alias compatibility (`--json-out` and `--out-json` required by `scripts/colab_fleet.py`).
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from qdlblocks.benchmarks.roofline_h100_projector import (
    MODDED_NANOGPT_REF_ADAM_BYTES,
    MODDED_NANOGPT_REF_BATCH_TOKENS,
    MODDED_NANOGPT_REF_EMBED_BYTES,
    MODDED_NANOGPT_REF_FLOPS_PER_TOK,
    MODDED_NANOGPT_REF_HBM_BYTES,
    MODDED_NANOGPT_REF_MUON_BYTES,
    MODDED_NANOGPT_REF_NUM_LAYERS,
    MODDED_NANOGPT_REF_POLAR_FLOPS,
    MODDED_NANOGPT_REF_SEQ_LEN,
    HardwareAnchorSpec,
    ModelProfileTelemetry,
    ProfileRunConfig,
    classify_roofline_regime,
    model_profile_from_json,
    partition_model_parameter_bytes,
    profile_model_on_reference_gpu,
    project_single_gpu_to_8xh100,
    resolve_gpu_hardware_spec,
)
from qdlblocks.benchmarks.speedrun_adapters import (
    ClassicalSpeedrunAdapter,
    QubitEnsembleSpeedrunAdapter,
    Wave90DeepQuantumSpeedrunAdapter,
)
from qdlblocks.benchmarks.speedrun_harness import (
    SpeedrunConfig,
    SpeedrunModelAdapter,
    ZeroDataPeekViolationError,
    run_speedrun_benchmark,
)
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer


def _write_synthetic_fineweb_shard(path: Path, n_tokens: int, seed: int) -> None:
    """Write a valid `256`-`int32` FineWeb `.bin` shard with `header[0]=20240520, header[2]=n_tokens`."""
    rng = np.random.default_rng(seed)
    header = np.zeros(256, dtype=np.int32)
    header[0] = 20240520
    header[1] = 1
    header[2] = int(n_tokens)
    tokens = rng.integers(10, 5000, size=(n_tokens,), dtype=np.uint16)
    tokens[::64] = 50256
    with path.open("wb") as fh:
        fh.write(header.tobytes())
        fh.write(tokens.tobytes())


class _TinyDeterministicMockAdapter:
    """Minimal mock adapter implementing the 4 `SpeedrunModelAdapter` methods."""

    def __init__(
        self,
        name: str = "mock_tiny_model",
        zero_data_peek_legal: bool = True,
        peek_file: Path | None = None,
        construct_streamer_early: bool = False,
        rep64k_trajectory: list[float] | None = None,
        eval_sleep_s: float = 0.0,
    ) -> None:
        self.name = name
        self.total_params = 4096
        self.active_dense_params = 2048
        self.zero_data_peek_legal = zero_data_peek_legal
        self.peek_file = peek_file
        self.construct_streamer_early = construct_streamer_early
        self.rep64k_trajectory = list(rep64k_trajectory) if rep64k_trajectory is not None else []
        self.eval_sleep_s = float(eval_sleep_s)
        self.model: nn.Module | None = None
        self.opt: torch.optim.SGD | None = None
        self.eval_calls = 0
        self.official_eval_calls = 0
        self._last_rep_ce = 7.80

    def build_fresh_model(self, device: torch.device) -> nn.Module:
        if self.peek_file is not None:
            with open(self.peek_file, "rb") as fh:
                fh.read(16)
        if self.construct_streamer_early:
            BOSAlignedMultiShardStreamer(shard_paths=())
        mod = nn.Sequential(nn.Embedding(50304, 16), nn.Linear(16, 16, bias=False)).to(device)
        self.model = mod
        self.opt = torch.optim.SGD(mod.parameters(), lr=1.0e-2)
        self.eval_calls = 0
        return mod

    def step_batch(self, batch: tuple[Tensor, Tensor]) -> Tensor:
        assert self.model is not None and self.opt is not None
        xb, _ = batch
        self.opt.zero_grad(set_to_none=True)
        out = self.model(xb)
        loss = F.mse_loss(out, torch.zeros_like(out))
        loss.backward()
        self.opt.step()
        return loss.detach()

    def eval_rep64k(self, val_tokens: tuple[Tensor, Tensor]) -> float:
        _ = val_tokens
        if self.rep64k_trajectory:
            idx = min(self.eval_calls, len(self.rep64k_trajectory) - 1)
            val = float(self.rep64k_trajectory[idx])
        else:
            assert self.model is not None
            emb_w = self.model[0].weight  # type: ignore[index]
            val = float(7.5 + 0.01 * emb_w[0, 0].item())
        self.eval_calls += 1
        self._last_rep_ce = val
        return val

    def eval_official_10m(self) -> dict[str, Any]:
        self.official_eval_calls += 1
        if self.eval_sleep_s > 0.0:
            time.sleep(self.eval_sleep_s)
        return {
            "val_ce": self._last_rep_ce + 0.01,
            "top1_acc": 25.0,
            "eval_wall_s": self.eval_sleep_s,
            "eval_tokens": 1024.0,
        }


def test_step0_zero_data_peek_spy_passes_and_rejects_violations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify deferred streamer creation, Step-0 determinism across shards, and spy rejection."""
    shard_a = tmp_path / "fineweb_train_000001.bin"
    shard_b = tmp_path / "fineweb_train_000002.bin"
    val_shard = tmp_path / "fineweb_val_000000.bin"
    _write_synthetic_fineweb_shard(shard_a, n_tokens=8192, seed=11)
    _write_synthetic_fineweb_shard(shard_b, n_tokens=8192, seed=22)
    _write_synthetic_fineweb_shard(val_shard, n_tokens=4096, seed=33)

    streamer_init_calls: list[int] = []
    orig_init = BOSAlignedMultiShardStreamer.__init__

    def tracked_init(self_st: Any, *args: Any, **kwargs: Any) -> None:
        streamer_init_calls.append(1)
        orig_init(self_st, *args, **kwargs)

    monkeypatch.setattr(BOSAlignedMultiShardStreamer, "__init__", tracked_init)

    adapter_a = _TinyDeterministicMockAdapter(name="compliant_a")
    assert isinstance(adapter_a, SpeedrunModelAdapter)
    cfg_a = SpeedrunConfig(
        run_key="test_compliant_a",
        max_tokens=512,
        seq_len=64,
        batch_tokens=256,
        micro_batch_size=2,
        eval_interval_tokens=512,
        train_shard_paths=(shard_a,),
        val_shard_path=val_shard,
        certify_official_10m=False,
        device="cpu",
        live_logs_dir=tmp_path / "logs",
        model_cards_dir=tmp_path / "cards",
    )
    rep_a = run_speedrun_benchmark(adapter_a, cfg_a)
    assert rep_a.zero_data_peek_verified is True
    assert rep_a.speedrun_legal is True
    assert rep_a.measured["zero_data_peek_audit"]["violations"] == []
    assert len(streamer_init_calls) == 1

    adapter_b = _TinyDeterministicMockAdapter(name="compliant_b")
    cfg_b = SpeedrunConfig(
        run_key="test_compliant_b",
        max_tokens=512,
        seq_len=64,
        batch_tokens=256,
        micro_batch_size=2,
        eval_interval_tokens=512,
        train_shard_paths=(shard_b,),
        val_shard_path=val_shard,
        certify_official_10m=False,
        device="cpu",
        live_logs_dir=tmp_path / "logs",
        model_cards_dir=tmp_path / "cards",
    )
    rep_b = run_speedrun_benchmark(adapter_b, cfg_b)
    assert rep_a.step0_val_ce_65k == rep_b.step0_val_ce_65k

    # Negative 1: pre-Step-0 file open of training shard raises ZeroDataPeekViolationError
    peeking_adapter = _TinyDeterministicMockAdapter(name="peeking_model", peek_file=shard_a)
    with pytest.raises(ZeroDataPeekViolationError):
        run_speedrun_benchmark(peeking_adapter, cfg_a)

    # Negative 2: early BOSAlignedMultiShardStreamer init inside build_fresh_model raises
    early_streamer_adapter = _TinyDeterministicMockAdapter(
        name="early_streamer_model", construct_streamer_early=True
    )
    with pytest.raises(ZeroDataPeekViolationError):
        run_speedrun_benchmark(early_streamer_adapter, cfg_a)

    # Negative 3: zero_data_peek_legal=False is rejected unless allow_non_speedrun_legal=True
    illegal_adapter = _TinyDeterministicMockAdapter(name="illegal_ppmi", zero_data_peek_legal=False)
    with pytest.raises(ZeroDataPeekViolationError):
        run_speedrun_benchmark(illegal_adapter, cfg_a)

    cfg_allowed = SpeedrunConfig(
        run_key="test_illegal_stamped",
        max_tokens=256,
        seq_len=64,
        batch_tokens=256,
        micro_batch_size=2,
        eval_interval_tokens=256,
        train_shard_paths=(shard_a,),
        val_shard_path=val_shard,
        certify_official_10m=False,
        allow_non_speedrun_legal=True,
        device="cpu",
        live_logs_dir=tmp_path / "logs",
        model_cards_dir=tmp_path / "cards",
    )
    rep_illegal = run_speedrun_benchmark(illegal_adapter, cfg_allowed)
    assert rep_illegal.zero_data_peek_verified is False
    assert rep_illegal.speedrun_legal is False


def test_threshold_crossing_triggers_and_eval_wall_exclusion(tmp_path: Path) -> None:
    """Verify hysteresis-gated 10.49M triggers, unreached records, and eval-time exclusion."""
    adapter = _TinyDeterministicMockAdapter(
        name="scripted_traj",
        rep64k_trajectory=[7.80, 4.55, 4.46, 4.42, 3.97, 3.60],
        eval_sleep_s=0.05,
    )
    cfg = SpeedrunConfig(
        run_key="test_thresholds",
        targets=(4.5, 4.0, 3.5, 3.28),
        rep64k_hysteresis_nats=0.03,
        max_tokens=5 * 256,
        seq_len=64,
        batch_tokens=256,
        micro_batch_size=2,
        eval_interval_tokens=256,
        synthetic_tokens=4096,
        certify_official_10m=True,
        device="cpu",
        live_logs_dir=tmp_path / "logs",
        model_cards_dir=tmp_path / "cards",
    )
    report = run_speedrun_benchmark(adapter, cfg)
    assert adapter.official_eval_calls == 2

    by_tgt = {round(t.target_val_ce, 2): t for t in report.thresholds}
    assert by_tgt[4.5].status == "reached"
    assert by_tgt[4.5].reached is True
    assert by_tgt[4.5].step == 2
    assert by_tgt[4.5].official_10m_val_ce == pytest.approx(4.47, abs=1e-4)

    assert by_tgt[4.0].status == "reached"
    assert by_tgt[4.0].reached is True
    assert by_tgt[4.0].step == 4
    assert by_tgt[4.0].official_10m_val_ce == pytest.approx(3.98, abs=1e-4)

    for unreached_t in (3.5, 3.28):
        rec = by_tgt[unreached_t]
        assert rec.status == "unreached_within_budget"
        assert rec.reached is False
        assert rec.step is None
        assert rec.best_achieved_val_ce == pytest.approx(3.98, abs=1e-4)
        assert rec.ceiling_tokens_m == pytest.approx((5 * 256) / 1.0e6, abs=1e-6)

    assert report.measured["eval_wall_total_s"] >= 0.10
    assert report.measured["total_wall_with_eval_s"] >= report.measured["train_wall_s"] + 0.10


def test_real_tiny_adapters_protocol_and_cpu_smoke(tmp_path: Path) -> None:
    """Verify real tiny `ClassicalSpeedrunAdapter` & `QubitEnsembleSpeedrunAdapter` on CPU."""
    for adapter in (
        ClassicalSpeedrunAdapter(name="tiny_classical", preset="tiny"),
        QubitEnsembleSpeedrunAdapter(name="tiny_qubit", preset="tiny"),
    ):
        assert isinstance(adapter, SpeedrunModelAdapter)
        cfg = SpeedrunConfig(
            run_key=f"smoke_{adapter.name}",
            max_tokens=256,
            seq_len=64,
            batch_tokens=128,
            micro_batch_size=1,
            eval_interval_tokens=128,
            synthetic_tokens=2048,
            certify_official_10m=False,
            device="cpu",
            live_logs_dir=tmp_path / "logs",
            model_cards_dir=tmp_path / "cards",
        )
        rep = run_speedrun_benchmark(adapter, cfg)
        assert rep.zero_data_peek_verified is True
        assert rep.measured["total_params"] > 0
        assert rep.measured["active_dense_params"] > 0


def test_parameter_partition_100pct_coverage_and_profile_engine() -> None:
    """Verify 100% parameter partitioning, `FlopCounterMode` profiling, & 3-regime classification."""
    c_adapter = ClassicalSpeedrunAdapter(name="tiny_c", preset="tiny")
    c_model = c_adapter.build_fresh_model(torch.device("cpu"))
    c_part = partition_model_parameter_bytes(c_model)
    c_trainable = sum(p.numel() for p in c_model.parameters() if p.requires_grad)
    assert c_part.muon_numel + c_part.adam_numel + c_part.embed_numel == c_trainable
    assert c_part.muon_param_bytes > 0 and c_part.embed_param_bytes > 0

    q_adapter = QubitEnsembleSpeedrunAdapter(name="tiny_q", preset="tiny")
    q_model = q_adapter.build_fresh_model(torch.device("cpu"))
    q_part = partition_model_parameter_bytes(q_model)
    q_trainable = sum(p.numel() for p in q_model.parameters() if p.requires_grad)
    assert q_part.muon_numel + q_part.adam_numel + q_part.embed_numel == q_trainable
    assert q_part.muon_param_bytes > 0 and q_part.adam_param_bytes > 0

    prof = profile_model_on_reference_gpu(
        c_model,
        cfg=ProfileRunConfig(model_name="tiny_c", seq_len=64, micro_batch_size=2, batch_tokens=128, warmup_steps=1, measure_steps=2),
        gpu_name="CPU",
    )
    assert prof.fwd_bwd_flops > 0
    assert prof.hbm_bytes_est > 0

    hw_5060 = resolve_gpu_hardware_spec("RTX 5060 Ti")
    c_cls = classify_roofline_regime(2.04e14, 1.0e11, 6029.0, hw_5060, uses_fp8=False)
    assert c_cls["regime"] == "compute_bound" and c_cls["is_compute_bound"] is True

    hbm_cls = classify_roofline_regime(1.0e11, 1.0e10, 30.0, hw_5060, uses_fp8=False)
    assert hbm_cls["regime"] == "hbm_bandwidth_bound" and hbm_cls["is_compute_bound"] is False

    l_cls = classify_roofline_regime(1.27e13, 2.0e11, 37378.0, hw_5060, uses_fp8=False)
    assert l_cls["regime"] == "launch_bound" and l_cls["is_compute_bound"] is False


def test_measured_vs_projected_schema_separation(tmp_path: Path) -> None:
    """Ensure `"measured"` and `"projected_8xh100"` never mix keys and round-trip cleanly."""
    anchor = HardwareAnchorSpec("RTX 5060 Ti", 43_480.0, 6029.0, 0.665)
    profile = ModelProfileTelemetry(
        name="classical_test",
        seq_len=1024,
        batch_tokens=262_144,
        step_time_ms=6029.0,
        steady_tok_per_s=43_480.0,
        fwd_bwd_flops=780_000_000.0 * 262_144.0,
        hbm_bytes_est=4.0e10,
        muon_param_bytes=180.0e6,
        adam_param_bytes=120.0e6,
        embed_param_bytes=160.0e6,
        num_layers=12,
        is_compute_bound=True,
        regime="compute_bound",
        gpu_name="RTX 5060 Ti",
        uses_fp8=True,
    )
    proj = project_single_gpu_to_8xh100(profile, anchor)
    out_file = tmp_path / "proj.json"
    out_file.write_text(json.dumps(proj), encoding="utf-8")
    loaded = json.loads(out_file.read_text(encoding="utf-8"))

    assert "measured" in loaded and "projected_8xh100" in loaded
    for forbidden_in_measured in ("pessimistic", "nominal", "optimistic", "overlap_sensitivity", "anchor_calibration"):
        assert forbidden_in_measured not in loaded["measured"]
    for required_in_measured in ("gpu_name", "step_time_ms", "steady_tok_per_s", "anchor_tok_per_s"):
        assert required_in_measured in loaded["measured"]


def test_0p665_min_modded_nanogpt_anchor_calibration() -> None:
    """Verify `0.665 min` anchor reproduction, `2×` slower scaling, & honest launch-bound scaling."""
    anchor = HardwareAnchorSpec("RTX 5060 Ti", 43_480.0, 6029.0, 0.665)
    anchor_prof = ModelProfileTelemetry(
        name="CompiledLeaderboardClassicalGPT",
        seq_len=MODDED_NANOGPT_REF_SEQ_LEN,
        batch_tokens=MODDED_NANOGPT_REF_BATCH_TOKENS,
        step_time_ms=6029.0,
        steady_tok_per_s=43_480.0,
        fwd_bwd_flops=MODDED_NANOGPT_REF_FLOPS_PER_TOK * float(MODDED_NANOGPT_REF_BATCH_TOKENS),
        hbm_bytes_est=MODDED_NANOGPT_REF_HBM_BYTES,
        muon_param_bytes=MODDED_NANOGPT_REF_MUON_BYTES,
        adam_param_bytes=MODDED_NANOGPT_REF_ADAM_BYTES,
        embed_param_bytes=MODDED_NANOGPT_REF_EMBED_BYTES,
        num_layers=MODDED_NANOGPT_REF_NUM_LAYERS,
        is_compute_bound=True,
        regime="compute_bound",
        gpu_name="RTX 5060 Ti",
        polar_express_flops=MODDED_NANOGPT_REF_POLAR_FLOPS,
        uses_fp8=True,
    )
    proj_anchor = project_single_gpu_to_8xh100(anchor_prof, anchor)
    assert abs(proj_anchor["projected_8xh100"]["nominal"]["anchor_calibrated_speedrun_min"] - 0.665) < 1.0e-3

    slower_prof = ModelProfileTelemetry(
        name="slower_2x_dense",
        seq_len=1024,
        batch_tokens=262_144,
        step_time_ms=2.0 * 6029.0,
        steady_tok_per_s=21_740.0,
        fwd_bwd_flops=2.0 * 780_000_000.0 * 262_144.0,
        hbm_bytes_est=8.0e10,
        muon_param_bytes=360.0e6,
        adam_param_bytes=120.0e6,
        embed_param_bytes=160.0e6,
        num_layers=12,
        is_compute_bound=True,
        regime="compute_bound",
        gpu_name="RTX 5060 Ti",
        uses_fp8=True,
    )
    proj_slower = project_single_gpu_to_8xh100(slower_prof, anchor)
    ratio = (
        proj_slower["projected_8xh100"]["nominal"]["anchor_calibrated_speedrun_min"]
        / proj_anchor["projected_8xh100"]["nominal"]["anchor_calibrated_speedrun_min"]
    )
    assert ratio >= 1.8

    launch_bound_qe = ModelProfileTelemetry(
        name="w91_launch_bound_qe",
        seq_len=1024,
        batch_tokens=16_384,
        step_time_ms=37_378.7,
        steady_tok_per_s=438.3,
        fwd_bwd_flops=1.275e13,
        hbm_bytes_est=1.8e11,
        muon_param_bytes=80.0e6,
        adam_param_bytes=30.0e6,
        embed_param_bytes=29.0e6,
        num_layers=10,
        is_compute_bound=False,
        regime="launch_bound",
        gpu_name="RTX 5060 Ti",
        launch_floor_ms=37_000.0,
        uses_fp8=False,
    )
    proj_qe = project_single_gpu_to_8xh100(launch_bound_qe, anchor)
    nom_speedup = proj_qe["projected_8xh100"]["nominal"]["speedup_vs_measured_1xgpu"]
    assert 6.0 <= nom_speedup <= 20.0


def test_8xh100_overlap_sensitivity_monotonicity() -> None:
    """Verify `layer_pipelined <= bucketed <= blocking` step time across both regimes."""
    anchor = HardwareAnchorSpec("RTX 5060 Ti", 43_480.0, 6029.0, 0.665)
    profiles = (
        ModelProfileTelemetry(
            name="dense_12l",
            seq_len=1024,
            batch_tokens=262_144,
            step_time_ms=6029.0,
            steady_tok_per_s=43_480.0,
            fwd_bwd_flops=780e6 * 262_144.0,
            hbm_bytes_est=4.0e10,
            muon_param_bytes=180e6,
            adam_param_bytes=120e6,
            embed_param_bytes=160e6,
            num_layers=12,
            is_compute_bound=True,
            regime="compute_bound",
            gpu_name="RTX 5060 Ti",
            polar_express_flops=3.0e11,
            uses_fp8=True,
        ),
        ModelProfileTelemetry(
            name="qe_10l",
            seq_len=1024,
            batch_tokens=16_384,
            step_time_ms=14_000.0,
            steady_tok_per_s=1170.0,
            fwd_bwd_flops=1.2e13,
            hbm_bytes_est=1.8e11,
            muon_param_bytes=120e6,
            adam_param_bytes=60e6,
            embed_param_bytes=48e6,
            num_layers=10,
            is_compute_bound=False,
            regime="launch_bound",
            gpu_name="RTX 5060 Ti",
            launch_floor_ms=13_600.0,
            polar_express_flops=2.0e11,
            uses_fp8=False,
        ),
    )
    for prof in profiles:
        res = project_single_gpu_to_8xh100(prof, anchor, overlap_sweep=("blocking", "bucketed", "layer_pipelined"))
        ov = res["projected_8xh100"]["overlap_sensitivity"]
        assert ov["layer_pipelined"]["step_total_ms"] <= ov["bucketed"]["step_total_ms"] <= ov["blocking"]["step_total_ms"]
        assert ov["layer_pipelined"]["wall_minutes_475m"] <= ov["bucketed"]["wall_minutes_475m"] <= ov["blocking"]["wall_minutes_475m"]
        assert ov["layer_pipelined"]["cluster_tok_per_s"] >= ov["bucketed"]["cluster_tok_per_s"] >= ov["blocking"]["cluster_tok_per_s"]
        assert ov["blocking"]["step_total_ms"] >= ov["blocking"]["fwd_bwd_compute_ms"]


def test_speedrun_suite_cli_aliases_and_help() -> None:
    """Verify `run_speedrun_suite.py` & `project_8xh100_speedrun.py` accept `--json-out` & `--out-json`."""
    import importlib.util
    import sys

    root = Path(__file__).resolve().parent.parent
    for idx, rel in enumerate(("scripts/run_speedrun_suite.py", "scripts/project_8xh100_speedrun.py")):
        mod_name = f"cli_mod_{idx}"
        spec = importlib.util.spec_from_file_location(mod_name, root / rel)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        parser = mod.build_arg_parser()
        ns1 = parser.parse_args(["--json-out", "/tmp/a.json"])
        ns2 = parser.parse_args(["--out-json", "/tmp/b.json"])
        assert ns1.json_out == "/tmp/a.json"
        assert ns2.json_out == "/tmp/b.json"


def test_calibration_factor_invariant_across_target_batch_tokens() -> None:
    """Regression: `calibration_factor` stays strictly invariant across target `batch_tokens` & ~0.95-1.05."""
    anchor = HardwareAnchorSpec("RTX 5060 Ti", 43_480.0, 6029.0, 0.665)
    calibs: list[float] = []
    for bt, hbm, muon_b, n_lay in (
        (128, 1.0e6, 2.0e6, 2),
        (16_384, 5.0e9, 40.0e6, 6),
        (262_144, 4.0e10, 180.0e6, 12),
    ):
        prof = ModelProfileTelemetry(
            name=f"target_bt_{bt}",
            seq_len=64 if bt == 128 else 1024,
            batch_tokens=bt,
            step_time_ms=100.0,
            steady_tok_per_s=bt / 0.1,
            fwd_bwd_flops=780e6 * float(bt),
            hbm_bytes_est=hbm,
            muon_param_bytes=muon_b,
            adam_param_bytes=10.0e6,
            embed_param_bytes=20.0e6,
            num_layers=n_lay,
            is_compute_bound=True,
            regime="compute_bound",
            gpu_name="RTX 5060 Ti",
            uses_fp8=False,
        )
        proj = project_single_gpu_to_8xh100(prof, anchor)
        cf = float(proj["projected_8xh100"]["anchor_calibration"]["calibration_factor"])
        calibs.append(cf)
    assert calibs[0] == calibs[1] == calibs[2]
    assert 0.95 <= calibs[0] <= 1.05

    c_model = ClassicalSpeedrunAdapter(name="tiny_classical", preset="tiny").build_fresh_model(torch.device("cpu"))
    tiny_prof = profile_model_on_reference_gpu(
        c_model,
        cfg=ProfileRunConfig(
            model_name="tiny_classical", seq_len=64, micro_batch_size=2, batch_tokens=128, warmup_steps=1, measure_steps=1
        ),
        gpu_name="CPU",
    )
    tiny_proj = project_single_gpu_to_8xh100(tiny_prof, anchor)
    tiny_cf = float(tiny_proj["projected_8xh100"]["anchor_calibration"]["calibration_factor"])
    assert tiny_cf == calibs[0]
    assert 0.95 <= tiny_cf <= 1.05


def test_io_open_os_open_configure_mask_and_multi_target_jump(tmp_path: Path) -> None:
    """Verify `io.open`/`os.open` spy, `configure_run` shard masking, and multi-target jump certification."""
    shard_a = tmp_path / "fineweb_train_000001.bin"
    val_shard = tmp_path / "fineweb_val_000000.bin"
    _write_synthetic_fineweb_shard(shard_a, n_tokens=4096, seed=101)
    _write_synthetic_fineweb_shard(val_shard, n_tokens=4096, seed=202)

    class _SpyHardeningAdapter(_TinyDeterministicMockAdapter):
        def __init__(self, peek_mode: str = "none", rep_traj: list[float] | None = None, off_ce: float = 3.98) -> None:
            super().__init__(name=f"hardening_{peek_mode}", rep64k_trajectory=rep_traj)
            self.peek_mode = peek_mode
            self.off_ce = off_ce
            self.seen_train_shards_in_configure: Any = "UNSET"

        def configure_run(self, config: Any, total_steps: int) -> None:
            _ = total_steps
            self.seen_train_shards_in_configure = config.train_shard_paths

        def build_fresh_model(self, device: torch.device) -> nn.Module:
            if self.peek_mode == "io_open":
                with io.open(shard_a, "rb") as fh:
                    fh.read(8)
            elif self.peek_mode == "os_open":
                fd = os.open(str(shard_a), os.O_RDONLY)
                os.close(fd)
            return super().build_fresh_model(device)

        def eval_official_10m(self) -> dict[str, Any]:
            self.official_eval_calls += 1
            return {"val_ce": self.off_ce, "top1_acc": 30.0, "eval_wall_s": 0.01, "eval_tokens": 512.0}

    base_cfg = SpeedrunConfig(
        run_key="test_hardening",
        targets=(4.5, 4.0, 3.5),
        max_tokens=512,
        seq_len=64,
        batch_tokens=256,
        micro_batch_size=2,
        eval_interval_tokens=256,
        train_shard_paths=(shard_a,),
        val_shard_path=val_shard,
        certify_official_10m=True,
        device="cpu",
        live_logs_dir=tmp_path / "logs",
        model_cards_dir=tmp_path / "cards",
    )
    for mode in ("io_open", "os_open"):
        with pytest.raises(ZeroDataPeekViolationError):
            run_speedrun_benchmark(_SpyHardeningAdapter(peek_mode=mode), base_cfg)

    jump_adapter = _SpyHardeningAdapter(peek_mode="none", rep_traj=[7.5, 4.46, 3.95], off_ce=3.98)
    rep = run_speedrun_benchmark(jump_adapter, base_cfg)
    assert jump_adapter.seen_train_shards_in_configure is None
    by_t = {round(t.target_val_ce, 2): t for t in rep.thresholds}
    assert by_t[4.5].reached is True and by_t[4.5].step == 1
    assert by_t[4.0].reached is True and by_t[4.0].step == 1
    assert by_t[3.5].reached is False


def test_projector_edge_cases_w90c_mapping_and_suite_bf16_projection(tmp_path: Path) -> None:
    """Verify `overlap_sweep=()`, strong-scaling floor, `model_name` load, `w90c`, & suite BF16 metadata."""
    import importlib.util
    import sys

    anchor = HardwareAnchorSpec("RTX 5060 Ti", 43_480.0, 6029.0, 0.665)
    lb_prof = ModelProfileTelemetry(
        name="lb_strong",
        seq_len=1024,
        batch_tokens=16_384,
        step_time_ms=1000.0,
        steady_tok_per_s=16_384.0,
        fwd_bwd_flops=1.0e12,
        hbm_bytes_est=1.0e10,
        muon_param_bytes=40.0e6,
        adam_param_bytes=10.0e6,
        embed_param_bytes=20.0e6,
        num_layers=6,
        is_compute_bound=False,
        regime="launch_bound",
        gpu_name="RTX 5060 Ti",
        launch_floor_ms=900.0,
        grad_accum=1,
        uses_fp8=False,
    )
    with pytest.raises(ValueError):
        project_single_gpu_to_8xh100(lb_prof, anchor, overlap_sweep=())

    weak_res = project_single_gpu_to_8xh100(lb_prof, anchor, h100_global_batch_tokens=8 * 16_384)
    strong_res = project_single_gpu_to_8xh100(lb_prof, anchor, h100_global_batch_tokens=16_384)
    assert strong_res["projected_8xh100"]["nominal"]["t_launch_h100_ms"] == pytest.approx(
        weak_res["projected_8xh100"]["nominal"]["t_launch_h100_ms"], rel=1e-4
    )

    loaded_prof = model_profile_from_json({"model_name": "top_level_name", "measured": {"seq_len": 64, "batch_tokens": 128}})
    assert loaded_prof.name == "top_level_name"

    w90c = Wave90DeepQuantumSpeedrunAdapter(name="w90c_arm", arm_id="w90c")
    assert w90c.zero_data_peek_legal is False
    m_w90c = w90c.build_fresh_model(torch.device("cpu"))
    assert "W90C" in str(getattr(getattr(m_w90c, "spec", None), "variant", ""))

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("suite_mod_test", root / "scripts/run_speedrun_suite.py")
    assert spec is not None and spec.loader is not None
    suite_mod = importlib.util.module_from_spec(spec)
    sys.modules["suite_mod_test"] = suite_mod
    spec.loader.exec_module(suite_mod)

    c_adapter = ClassicalSpeedrunAdapter(name="classical_modded_anchor", preset="tiny")
    res_json = tmp_path / "suite_proj_hook.json"
    hook_cfg = SpeedrunConfig(
        run_key="test_hook_proj",
        max_tokens=256,
        seq_len=64,
        batch_tokens=128,
        micro_batch_size=2,
        eval_interval_tokens=128,
        synthetic_tokens=2048,
        certify_official_10m=False,
        device="cpu",
        live_logs_dir=tmp_path / "logs",
        model_cards_dir=tmp_path / "cards",
        out_json=res_json,
        post_measure_hook=lambda r: suite_mod._attach_8xh100_projection(r, 43_480.0, r.gpu_name),
    )
    rep = run_speedrun_benchmark(c_adapter, hook_cfg)
    assert rep.measured["uses_fp8"] is False
    assert rep.measured["num_layers"] == 2
    assert rep.measured["fwd_bwd_flops"] > 0
    assert rep.projected_8xh100 is not None
    live_saved = json.loads((tmp_path / "logs/test_hook_proj_results.json").read_text(encoding="utf-8"))
    assert live_saved["projected_8xh100"] is not None
    assert live_saved["measured"]["uses_fp8"] is False
    assert live_saved["measured"]["num_layers"] == 2
