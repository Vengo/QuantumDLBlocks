"""Unit tests for `Wave 83C` Deep `12L` + `256K` Max-Batch + `STR`-Aware Cooldown Colab Runner."""

from __future__ import annotations

import math

import torch

from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import (
    Wave83CColab12LConfig,
    build_wave83c_deep_baton_adapter,
)


def test_wave83c_12l_mirror_ve_gated_skip_and_cooldown_cpu() -> None:
    """Verify `12L` (`ve=3`, `6` gated skips) builds, partitions optimizers, and steps cleanly on CPU."""
    cfg = Wave83CColab12LConfig(
        run_key="test_w83c_12l",
        num_layers=12,
        complex_dim=64,
        seq_len=32,
        num_ve_banks=3,
        max_batch_tokens=262_144,
        micro_batch_size=2,
        wsd_cooldown_fraction=0.35,
    )
    adapter = build_wave83c_deep_baton_adapter(
        cfg=cfg,
        precision_mode="bf16_padded",
        device=torch.device("cpu"),
        warmup_steps=10,
        compile_cuda=False,
        seed=7,
    )
    model = adapter.w83b_model
    assert model.num_layers == 12
    assert model.effective_ve_banks == 3
    assert model.layer_to_ve_bank == (0, 1, 2, None, None, None, None, None, None, 2, 1, 0)
    assert model.gated_unet_skips is not None and len(model.gated_unet_skips) == 6

    # Cooldown starts at tau = 1 - 0.35 = 0.65 (curing the 550M-700M STR=0 plateau)
    assert math.isclose(adapter.compute_tau_wsd_multiplier(step=20, tau_progress=0.64), 1.0)
    mid_q = adapter.compute_tau_wsd_multiplier(step=20, tau_progress=0.825)
    assert 0.45 < mid_q < 0.56
    assert math.isclose(adapter.compute_tau_wsd_multiplier(step=20, tau_progress=1.0), 0.01)

    xb = torch.randint(0, 500, (2, 32), dtype=torch.long)
    yb = torch.randint(0, 500, (2, 32), dtype=torch.long)
    loss, eff_mult = adapter.train_step_at_tau(xb, yb, step=10, tau_progress=0.20)
    assert math.isfinite(loss) and loss > 0.0
    assert math.isclose(eff_mult, 1.0)


def test_wave83c_speedrun_and_soup_end_to_end_cpu_smoke(tmp_path) -> None:
    """Smoke-test full `run_wave83c_deep_256k_speedrun` + trajectory soup + JSON export on CPU."""
    from qdlblocks.benchmarks.wave83c_deep12l_256k_colab_runner import (
        Wave83CHorizonSpec,
        run_wave83c_deep_256k_speedrun,
    )

    cfg = Wave83CColab12LConfig(
        run_key="w83c_cpu_smoke_test",
        num_layers=4,
        complex_dim=64,
        seq_len=64,
        num_ve_banks=2,
        max_batch_tokens=2048,
        micro_batch_size=2,
        wsd_cooldown_fraction=0.40,
    )
    horizon = Wave83CHorizonSpec(
        target_tokens=2048,
        eval_interval_tokens=1024,
        milestone_tokens=(1024,),
        shard0_val_tokens=1024,
        enable_trajectory_soup=True,
        seed=42,
    )
    out_j = tmp_path / "w83c_results.json"
    sum_j = tmp_path / "w83c_summary.json"
    summary = run_wave83c_deep_256k_speedrun(
        cfg=cfg,
        horizon=horizon,
        device=torch.device("cpu"),
        out_json_path=out_j,
        summary_json_path=sum_j,
    )
    assert summary["completed"] is True
    assert out_j.exists() and sum_j.exists()

