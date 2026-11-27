"""Unit & Coordinate Tests for Wave 86 (`EXPERIMENT_PLAN_107.md`).

Covers:
1. Track A: `REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048` structural invariants, deterministic
   `select_corpus_stratified_shard0_blocks`, and `(32, 2048)` / `(64, 1024)` pack loaders.
2. Track B: CompleteP / Depth-muP `apply_depth_mup_trunk_muon_scaling_` (`0.774597x` at `20L`,
   `0.707107x` at `24L` on `trunk_blocks_2d`, `1.0x` on `epilogue_2d`), cross-depth coordinate
   invariance (`audit_depth_mup_coordinate_invariance`), and end-to-end 2-step smoke test of
   `run_wave86_deep_rapid_ketflow_speedrun`.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from qdlblocks.benchmarks.architecture_xray_diagnostics import DEFAULT_FINEWEB_CACHE_DIR
from qdlblocks.benchmarks.shard0_representative_slice_calibrator import (
    LEGACY_16K_PREFIX_2048_BLOCKS,
    REPRESENTATIVE_64K_BLOCK_COUNT,
    REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048,
    SHARD0_OFFICIAL_BLOCK_LEN_2048,
    SHARD0_TOTAL_2048_BLOCKS,
    Shard0SliceSelectionSpec,
    load_representative_shard0_64k_eval_pack,
    select_corpus_stratified_shard0_blocks,
    summarize_corpus_slice_vs_population,
)
from qdlblocks.benchmarks.wave77_baton_ladder_models import W77_MUON_BASE_LR
from qdlblocks.benchmarks.wave86_deep_rapid_ketflow_runner import (
    DepthMuPScalingMode,
    Wave86DeepRapidConfig,
    Wave86DeepRuntimeSpec,
    audit_depth_mup_coordinate_invariance,
    build_wave86_deep_ketflow_adapter,
    compute_depth_mup_trunk_lr_multiplier,
    run_wave86_deep_rapid_ketflow_speedrun,
)


def test_representative_shard0_64k_constant_and_stratification() -> None:
    assert len(REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048) == REPRESENTATIVE_64K_BLOCK_COUNT
    assert tuple(sorted(set(REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048))) == (
        REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048
    )
    assert min(REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048) >= 0
    assert max(REPRESENTATIVE_SHARD0_64K_BLOCK_INDICES_2048) < SHARD0_TOTAL_2048_BLOCKS
    assert LEGACY_16K_PREFIX_2048_BLOCKS == 8

    rng = np.random.default_rng(20261114)
    spec = Shard0SliceSelectionSpec(num_blocks=32, ngram_bins=4, copy_bins=4, bos_bins=2)
    for n_cols in (7, 8):
        synth_features = rng.normal(loc=0.0, scale=1.0, size=(512, n_cols))
        synth_features[:, n_cols - 1] = (np.arange(512, dtype=np.float64) + 0.5) / 512.0
        sel_a = select_corpus_stratified_shard0_blocks(synth_features, spec=spec)
        sel_b = select_corpus_stratified_shard0_blocks(synth_features, spec=spec)
        assert sel_a == sel_b
        assert len(sel_a) == 32
        assert len(set(sel_a)) == 32

        summary = summarize_corpus_slice_vs_population(synth_features, sel_a)
        assert len(summary) == n_cols
        for feat_stats in summary.values():
            assert abs(feat_stats["z_score_bias"]) < 0.08


@pytest.mark.skipif(
    not (DEFAULT_FINEWEB_CACHE_DIR / "fineweb_val_000000.bin").exists(),
    reason="Official FineWeb Shard-0 validation binary not cached locally.",
)
def test_load_representative_shard0_64k_eval_pack_shapes() -> None:
    x2048, y2048 = load_representative_shard0_64k_eval_pack(seq_len=2048)
    assert x2048.shape == (32, SHARD0_OFFICIAL_BLOCK_LEN_2048)
    assert y2048.shape == (32, SHARD0_OFFICIAL_BLOCK_LEN_2048)
    assert torch.equal(x2048[:, 1:], y2048[:, :-1])

    x1024, y1024 = load_representative_shard0_64k_eval_pack(seq_len=1024)
    assert x1024.shape == (64, 1024)
    assert y1024.shape == (64, 1024)
    assert torch.equal(x1024.reshape(32, 2048), x2048)
    assert torch.equal(y1024.reshape(32, 2048), y2048)


def test_depth_mup_trunk_muon_scaling_20l_and_24l() -> None:
    dev = torch.device("cpu")
    assert compute_depth_mup_trunk_lr_multiplier(
        12, DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L
    ) == pytest.approx(1.0)
    assert compute_depth_mup_trunk_lr_multiplier(
        20, DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L
    ) == pytest.approx(math.sqrt(12.0 / 20.0), rel=1e-6)
    assert compute_depth_mup_trunk_lr_multiplier(
        24, DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L
    ) == pytest.approx(math.sqrt(12.0 / 24.0), rel=1e-6)

    for n_lay, expected_mult in ((20, math.sqrt(12.0 / 20.0)), (24, math.sqrt(12.0 / 24.0))):
        cfg = Wave86DeepRapidConfig(
            run_key=f"unit_test_{n_lay}l",
            num_layers=n_lay,
            complex_dim=64,
            num_ve_banks=4,
            seq_len=64,
            depth_mup_mode=DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L,
        )
        adapter, _, mup_info = build_wave86_deep_ketflow_adapter(
            cfg=cfg,
            device=dev,
            micro_batch_size=2,
            warmup_steps=4,
            compile_cuda=False,
        )
        assert mup_info["trunk_lr_multiplier"] == pytest.approx(expected_mult, abs=1e-5)
        muon_opt = adapter.optimizers[0]
        assert len(muon_opt.param_groups) == 2
        assert muon_opt.param_groups[0]["group_name"] == "trunk_blocks_2d"
        assert muon_opt.param_groups[0]["lr"] == pytest.approx(
            W77_MUON_BASE_LR * expected_mult, rel=1e-6
        )
        assert muon_opt.param_groups[1]["group_name"] == "epilogue_2d"
        assert muon_opt.param_groups[1]["lr"] == pytest.approx(W77_MUON_BASE_LR, rel=1e-6)
        assert adapter.base_lrs[0][0] == pytest.approx(W77_MUON_BASE_LR * expected_mult, rel=1e-6)
        assert adapter.base_lrs[0][1] == pytest.approx(W77_MUON_BASE_LR, rel=1e-6)


def test_depth_mup_coordinate_invariance_and_smoke_runner(tmp_path: Path) -> None:
    dev = torch.device("cpu")
    audit = audit_depth_mup_coordinate_invariance(
        depths=(8, 12, 20, 24),
        complex_dim=64,
        seq_len=32,
        steps=3,
        device=dev,
    )
    assert (
        audit["coherent_bound_cv_12l_plus_depth_mup"]
        < audit["coherent_bound_cv_12l_plus_unscaled"]
    )

    if not (DEFAULT_FINEWEB_CACHE_DIR / "fineweb_val_000000.bin").exists():
        return

    cfg = Wave86DeepRapidConfig(
        run_key="pytest_w86_smoke_20l",
        num_layers=20,
        complex_dim=64,
        num_ve_banks=4,
        seq_len=64,
        target_tokens=512,
        wsd_cooldown_fraction=0.40,
        depth_mup_mode=DepthMuPScalingMode.SQRT_INV_DEPTH_FROM_12L,
    )
    runtime = Wave86DeepRuntimeSpec(
        max_batch_tokens=256,
        micro_batch_size=2,
        eval_interval_tokens=256,
        shard0_val_tokens=256,
        max_shards=1,
        ensure_shards=False,
        compile_cuda=False,
        seed=42,
    )
    summary_path = tmp_path / "w86_smoke_summary.json"
    out_path = tmp_path / "w86_smoke_results.json"
    report = run_wave86_deep_rapid_ketflow_speedrun(
        cfg=cfg,
        runtime=runtime,
        device=dev,
        out_json_path=out_path,
        summary_json_path=summary_path,
    )
    assert report["completed"] is True
    assert report["steps_executed"] >= 2
    assert math.isfinite(report["val_ce"])
    assert summary_path.exists()
    assert out_path.exists()
