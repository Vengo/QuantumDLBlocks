"""Unit & Integration Tests for `Wave 87` (`EXPERIMENT_PLAN_108.md`).

Covers:
1. Polymorphic `Wave 86/87` checkpoint round-trip (`save -> load_any_quantum_or_classical_checkpoint`)
   and dual-yardstick trajectory harmonization (`Official/Rep64K` vs `Exact Legacy 16K`).
2. Layerwise Skip/Jacobian mechanistic inspector (`inspect_model_skip_gates_and_jacobians`) across
   shallow (`4L, d=64`) and ultra-deep (`16L, d=64`) models (`finite_gradients == True`,
   `len(per_layer) == L`, `len(unet_skip_bridges) == L // 2`, positive Hutchinson Jacobian norms).
3. Bivariate `(L, D)` scaling-law regression (`fit_depth_and_aspect_scaling_laws`) and aspect-arm
   spec / micro-batch sizing (`get_wave87_aspect_arm_spec`, `resolve_wave87_local_micro_batch_size`).
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import torch

from qdlblocks.benchmarks.historical_rep64k_backfill_and_comparability import (
    harmonize_cross_wave_run_trajectories,
    load_any_quantum_or_classical_checkpoint,
)
from qdlblocks.benchmarks.wave86_deep_rapid_ketflow_runner import (
    Wave86DeepRapidConfig,
    build_wave86_deep_ketflow_adapter,
)
from qdlblocks.benchmarks.wave87_depth_aspect_and_jacobian_lab import (
    Wave87AspectVariant,
    fit_depth_and_aspect_scaling_laws,
    get_wave87_aspect_arm_spec,
    inspect_model_skip_gates_and_jacobians,
    resolve_wave87_local_micro_batch_size,
)


def test_wave87_checkpoint_roundtrip_and_dual_yardstick_harmonizer(tmp_path: Path) -> None:
    """Verify `Wave 86/87` `.pt` round-trip loader and dual-yardstick cross-run harmonizer."""
    dev = torch.device("cpu")
    cfg = Wave86DeepRapidConfig(
        run_key="w87_unit_test_4l_d64",
        num_layers=4,
        complex_dim=64,
        num_ve_banks=2,
        seq_len=64,
        target_tokens=8192,
    )
    adapter, diff_spec, mup_info = build_wave86_deep_ketflow_adapter(
        cfg=cfg,
        device=dev,
        micro_batch_size=2,
        warmup_steps=2,
        compile_cuda=False,
        precision_mode="bf16_padded",
    )
    ckpt_file = tmp_path / "w87_test_4l_d64.pt"
    torch.save(
        {
            "run_key": cfg.run_key,
            "w84_diffusion_spec": asdict(diff_spec),
            "depth_mup_info": mup_info,
            "tokens_consumed": 25_000_000,
            "official_10m_shard0_primary": {"official_shard0_val_ce": 4.4125},
            "state_dict": adapter.model.state_dict(),
        },
        ckpt_file,
    )

    loaded = load_any_quantum_or_classical_checkpoint(ckpt_file, device=dev)
    assert loaded.family == "wave84_87_ketflow_unet_baton"
    assert loaded.num_layers == 4
    assert loaded.complex_dim == 64
    assert loaded.tokens_m == 25.0
    assert loaded.saved_official_10m_ce == 4.4125

    logs_dir = tmp_path / "live_logs"
    logs_dir.mkdir()
    (logs_dir / "w85c_mock_results.json").write_text(
        json.dumps(
            {
                "wave_id": "W85",
                "num_layers": 12,
                "embed_dim": 1024,
                "completed": True,
                "official_10m_milestones": [{"tokens_M": 100.0, "val_ce": 3.9200}],
                "evals": [
                    {"tokens_M": 50.0, "val_ce": 4.0500, "eval_scope": "legacy_16k_prefix"},
                    {"tokens_M": 100.0, "val_ce": 3.8500, "eval_scope": "legacy_16k_prefix"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (logs_dir / "w86a_mock_results.json").write_text(
        json.dumps(
            {
                "wave_id": "W86",
                "num_layers": 20,
                "embed_dim": 1024,
                "completed": False,
                "official_10m_milestones": [{"tokens_M": 100.0, "val_ce": 3.8513}],
                "evals": [
                    {
                        "tokens_M": 50.0,
                        "val_ce": 4.1322,
                        "legacy_16k_val_ce": 4.0605,
                        "eval_scope": "rep_64k_shard0",
                    },
                    {
                        "tokens_M": 100.0,
                        "val_ce": 3.8624,
                        "legacy_16k_val_ce": 3.7956,
                        "eval_scope": "rep_64k_shard0",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    harm = harmonize_cross_wave_run_trajectories(
        live_logs_dir=logs_dir,
        milestones_m=(50.0, 100.0),
    )
    by_key = {r["run_key"]: r for r in harm["runs"]}
    assert by_key["w86a_mock"]["milestones"]["100M"]["official_or_rep64k_ce"] == 3.8513
    assert by_key["w86a_mock"]["milestones"]["100M"]["legacy_16k_ce"] == 3.7956
    assert by_key["w85c_mock"]["milestones"]["100M"]["official_or_rep64k_ce"] == 3.9200
    assert by_key["w85c_mock"]["milestones"]["100M"]["legacy_16k_ce"] == 3.8500


def test_wave87_skip_gate_and_jacobian_inspector_4l_and_16l() -> None:
    """Verify exact autograd loss-gradient & Hutchinson VJP Jacobian across `4L` and `16L` (`d=64`)."""
    dev = torch.device("cpu")
    gen = torch.Generator().manual_seed(87)
    x_eval = torch.randint(0, 2048, (2, 32), generator=gen, dtype=torch.long)
    y_eval = torch.randint(0, 2048, (2, 32), generator=gen, dtype=torch.long)

    for n_layers in (4, 16):
        cfg = Wave86DeepRapidConfig(
            run_key=f"w87_jac_{n_layers}l",
            num_layers=n_layers,
            complex_dim=64,
            num_ve_banks=3 if n_layers >= 8 else 2,
            seq_len=32,
            target_tokens=4096,
        )
        adapter, _, _ = build_wave86_deep_ketflow_adapter(
            cfg=cfg,
            device=dev,
            micro_batch_size=2,
            warmup_steps=2,
            compile_cuda=False,
            precision_mode="bf16_padded",
        )
        rep_step0 = inspect_model_skip_gates_and_jacobians(
            model=adapter.model,
            x_eval=x_eval,
            y_eval=y_eval,
            label=f"unit_{n_layers}l_step0",
            hutchinson_probes=2,
        )
        assert rep_step0["finite_gradients"] is True
        assert rep_step0["x0_hutchinson_jacobian_norm"] > 0.0
        assert 0.0 < rep_step0["jacobian_min_over_max"] <= 1.0

        # Execute 1 optimizer step so zero-initialized lm_head.weight acquires signal
        adapter.train_step_at_tau(x_eval, y_eval, step=1, tau_progress=0.05)
        rep = inspect_model_skip_gates_and_jacobians(
            model=adapter.model,
            x_eval=x_eval,
            y_eval=y_eval,
            label=f"unit_{n_layers}l_step1",
            hutchinson_probes=2,
        )
        assert rep["finite_gradients"] is True
        assert len(rep["per_layer"]) == n_layers
        assert len(rep["unet_skip_bridges"]) == n_layers // 2
        assert rep["x0_ce_grad_rms"] > 0.0
        assert rep["x0_hutchinson_jacobian_norm"] > 0.0
        assert 0.0 < rep["grad_rms_min_over_max"] <= 1.0


def test_wave87_aspect_specs_and_bivariate_scaling_fit() -> None:
    """Verify all 5 `Wave87AspectVariant` specs (`d % 32 == 0`) and bivariate `(L, D)` OLS fit."""
    for var in Wave87AspectVariant:
        spec = get_wave87_aspect_arm_spec(var)
        assert spec.complex_dim % 32 == 0
        assert spec.num_layers >= 6
        mb_cpu = resolve_wave87_local_micro_batch_size(
            torch.device("cpu"),
            spec.default_micro_batch,
            seq_len=1024,
            num_layers=spec.num_layers,
            complex_dim=spec.complex_dim,
        )
        assert 1 <= mb_cpu <= 4

    synth_rows = [
        {"num_layers": 6, "real_dim": 256, "official_10m_val_ce": 4.70},
        {"num_layers": 24, "real_dim": 256, "official_10m_val_ce": 4.50},
        {"num_layers": 6, "real_dim": 512, "official_10m_val_ce": 4.52},
        {"num_layers": 16, "real_dim": 384, "official_10m_val_ce": 4.44},
        {"num_layers": 20, "real_dim": 512, "official_10m_val_ce": 4.34},
    ]
    fit = fit_depth_and_aspect_scaling_laws(synth_rows)
    assert fit["anchor_count"] == 5
    assert fit["slope_d_ce_per_ln_layers"] < 0.0
    assert fit["slope_d_ce_per_ln_real_dim"] < 0.0
    assert fit["r2"] > 0.98
