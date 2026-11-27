"""Unit and smoke tests for Wave 89 `SPHERICAL_KET_GEODESIC` Deep Speedrun (`EXPERIMENT_PLAN_110.md`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from qdlblocks.benchmarks.historical_rep64k_backfill_and_comparability import (
    load_any_quantum_or_classical_checkpoint,
)
from qdlblocks.benchmarks.wave86_deep_rapid_ketflow_runner import Wave86DeepRuntimeSpec
from qdlblocks.benchmarks.wave88_bounded_residual_deep_narrow_lab import Wave88ResidualEnvelopeMode
from qdlblocks.benchmarks.wave89_spherical_ket_deep_speedrun import (
    DEFAULT_W89_CKPT_DIR,
    W89_COMPLEX_DIM_384,
    W89_COMPLEX_DIM_512,
    W89_NUM_LAYERS_24L,
    W89_NUM_LAYERS_30L,
    W89_NUM_VE_BANKS_4,
    Wave89SphericalSpeedrunConfig,
    build_wave89_spherical_speedrun_adapter,
    resolve_wave89_spherical_micro_batch_size,
    run_wave89_spherical_ket_deep_speedrun,
)


def test_wave89_24l_d512_and_30l_d384_depth_mup_and_ket_sphere() -> None:
    """Verify `(24L, d=512)` and `(30L, d=384)` Depth-muP multipliers and exact unit-RMS ket sphere."""
    dev = torch.device("cpu")
    cfg_24 = Wave89SphericalSpeedrunConfig(
        run_key="test_w89a_24l",
        num_layers=W89_NUM_LAYERS_24L,
        complex_dim=W89_COMPLEX_DIM_512,
        num_ve_banks=W89_NUM_VE_BANKS_4,
        seq_len=32,
    )
    ad_24, _, mup_24 = build_wave89_spherical_speedrun_adapter(
        cfg=cfg_24,
        device=dev,
        micro_batch_size=2,
        warmup_steps=4,
        compile_cuda=False,
    )
    assert abs(mup_24["trunk_lr_multiplier"] - (12.0 / 24.0) ** 0.5) < 1.0e-5
    assert len(ad_24.model.blocks) == 24
    assert len(ad_24.model.gated_unet_skips) == 12

    cfg_30 = Wave89SphericalSpeedrunConfig(
        run_key="test_w89b_30l",
        num_layers=W89_NUM_LAYERS_30L,
        complex_dim=W89_COMPLEX_DIM_384,
        num_ve_banks=W89_NUM_VE_BANKS_4,
        seq_len=32,
    )
    ad_30, _, mup_30 = build_wave89_spherical_speedrun_adapter(
        cfg=cfg_30,
        device=dev,
        micro_batch_size=2,
        warmup_steps=4,
        compile_cuda=False,
    )
    assert abs(mup_30["trunk_lr_multiplier"] - (12.0 / 30.0) ** 0.5) < 1.0e-5
    assert len(ad_30.model.blocks) == 30
    assert len(ad_30.model.gated_unet_skips) == 15
    assert ad_30.embed_dim == 768

    xb = torch.randint(0, 1024, (2, 32), dtype=torch.long)
    with torch.no_grad():
        ad_30.model.eval()
        h30, _, _, _ = ad_30.model.encode_trunk_features(xb, targets_for_mtp=None, force_eager=True)
        rms = float(h30.float().square().mean().sqrt().item())
    assert abs(rms - 1.0) < 0.02
    assert resolve_wave89_spherical_micro_batch_size(dev, 8, 2048, 30, 384) == 8


def test_wave89_smoke_speedrun_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Run a fast CPU smoke pass of `run_wave89_spherical_ket_deep_speedrun` + checkpoint reload."""
    shard_dir = Path("/home/festivity/agy/QuantumDLBlocks/.cache/fineweb_100M")
    if not (shard_dir / "fineweb_val_000000.bin").exists():
        pytest.skip("FineWeb Shard-0 cache not present")

    run_key = "pytest_w89_smoke_4l_d64"
    cfg = Wave89SphericalSpeedrunConfig(
        run_key=run_key,
        num_layers=4,
        complex_dim=64,
        num_ve_banks=2,
        seq_len=64,
        target_tokens=512,
        wsd_cooldown_fraction=0.40,
        envelope_mode=Wave88ResidualEnvelopeMode.SPHERICAL_KET_GEODESIC,
    )
    runtime = Wave86DeepRuntimeSpec(
        max_batch_tokens=256,
        micro_batch_size=2,
        eval_interval_tokens=256,
        shard0_val_tokens=256,
        max_shards=1,
        ensure_shards=False,
        compile_cuda=False,
        seed=7,
    )
    sum_p = tmp_path / "w89_smoke_summary.json"
    rep = run_wave89_spherical_ket_deep_speedrun(
        cfg=cfg,
        runtime=runtime,
        device=torch.device("cpu"),
        out_json_path=tmp_path / "w89_smoke_results.json",
        summary_json_path=sum_p,
    )
    assert rep["completed"] is True
    assert rep["max_layer_out_rms"] <= 1.05
    assert rep["passes_anti_swamping_gate"] is True

    ckpt_p = DEFAULT_W89_CKPT_DIR / f"{run_key}_best_certified.pt"
    assert ckpt_p.exists()
    try:
        bundle = load_any_quantum_or_classical_checkpoint(ckpt_p, torch.device("cpu"))
        assert bundle.num_layers == 4
        assert bundle.complex_dim == 64
    finally:
        ckpt_p.unlink(missing_ok=True)
        for p in (
            Path(f"/home/festivity/agy/QuantumDLBlocks/.cache/live_logs/{run_key}.log"),
            Path(f"/home/festivity/agy/QuantumDLBlocks/.cache/live_logs/{run_key}_results.json"),
            Path(f"/home/festivity/agy/QuantumDLBlocks/.cache/model_cards/{run_key}.json"),
        ):
            p.unlink(missing_ok=True)
