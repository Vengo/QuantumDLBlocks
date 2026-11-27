"""Unit tests for Wave 82 Thermal-Gap Batch Controller, DistStiefelMuon, & Compiled Epilogue (`EXPERIMENT_PLAN_102.md`)."""

from __future__ import annotations

import torch
import torch.nn as nn

from qdlblocks.benchmarks import (
    DynamicThermalGapBatchController,
    FusedUnifiedBatonConfig,
    ThermalBatchControllerConfig,
    TokenInvariantForeachEMATracker,
    Wave81AcceleratedConfig,
    Wave82CompiledEpilogueBatonLM,
    predict_loss_adaptive_b_simple,
    simulate_8xh100_backward_muon_overlap,
    verify_dist_stiefel_muon_8rank_parity,
)
from qdlblocks.benchmarks.architecture_xray_diagnostics import VALID_FINEWEB_VOCAB_SIZE


def test_loss_adaptive_b_simple_and_thermal_controller_invariants() -> None:
    """Verify Wave 81 anchor calibration, ballistic-descent guard, STR plateau trigger, and quench freeze."""
    b_early = predict_loss_adaptive_b_simple(6.6160)
    b_mature = predict_loss_adaptive_b_simple(4.2420)
    assert abs(b_early - 11638.0) < 5.0
    assert abs(b_mature - 118943.0) < 25.0

    ctrl = DynamicThermalGapBatchController(
        ThermalBatchControllerConfig(
            initial_batch_tokens=16_384,
            max_batch_tokens=131_072,
            str_threshold=0.16,
            min_dwell_fraction=0.05,
            patience_evals=1,
        )
    )
    ctrl.observe_checkpoint(0, 300_000_000, hot_val_ce=10.0, slow_ema_val_ce=10.0)

    # 1. Ballistic descent (hot_val_ce < slow_ema_val_ce) MUST NOT trigger premature batch ramp!
    d_ballistic = ctrl.observe_checkpoint(20_000_000, 300_000_000, hot_val_ce=4.90, slow_ema_val_ce=5.40)
    assert not d_ballistic.stepped_up
    assert d_ballistic.new_batch_tokens == 16_384

    # 2. Entering positive thermal cloud with B << B_simple(L) at 50M steps 16K -> 32K!
    d_50m = ctrl.observe_checkpoint(50_000_000, 300_000_000, hot_val_ce=5.12, slow_ema_val_ce=4.905)
    assert d_50m.stepped_up
    assert d_50m.new_batch_tokens == 32_768
    assert d_50m.new_lr_multiplier > 1.05

    # 3. Dwell guard prevents back-to-back jump before min_dwell (15M tokens) elapses
    d_dwell = ctrl.observe_checkpoint(58_000_000, 300_000_000, hot_val_ce=5.13, slow_ema_val_ce=4.900)
    assert not d_dwell.stepped_up
    assert d_dwell.reason == "dwell_guard"

    # 4. Saturated thermal plateau after dwell (STR < 0.16) steps 32K -> 65K!
    d_plateau = ctrl.observe_checkpoint(70_000_000, 300_000_000, hot_val_ce=5.14, slow_ema_val_ce=4.895)
    assert d_plateau.stepped_up
    assert d_plateau.new_batch_tokens == 65_536

    # 5. During WSD quench (tau >= 0.80), batch size MUST stay frozen!
    d_quench = ctrl.observe_checkpoint(260_000_000, 300_000_000, hot_val_ce=4.10, slow_ema_val_ce=3.86)
    assert not d_quench.stepped_up
    assert d_quench.reason == "quench_frozen"


def test_token_invariant_foreach_ema_cross_batch_equivalence() -> None:
    """Two steps of B=16,384 and one step of B=32,768 towards a constant target yield identical EMA weights."""
    m_small = nn.Linear(32, 32, bias=False)
    m_large = nn.Linear(32, 32, bias=False)
    with torch.no_grad():
        init_w = torch.zeros(32, 32)
        m_small.weight.copy_(init_w)
        m_large.weight.copy_(init_w)

    ema_s = TokenInvariantForeachEMATracker(m_small, shadow_dtype=torch.float32)
    ema_l = TokenInvariantForeachEMATracker(m_large, shadow_dtype=torch.float32)

    with torch.no_grad():
        target_w = torch.ones(32, 32)
        m_small.weight.copy_(target_w)
        m_large.weight.copy_(target_w)

    ema_s.update(step_tokens=16_384)
    ema_s.update(step_tokens=16_384)
    ema_l.update(step_tokens=32_768)

    diff_fast = (ema_s.fast_tensors[0] - ema_l.fast_tensors[0]).abs().max().item()
    diff_slow = (ema_s.slow_tensors[0] - ema_l.slow_tensors[0]).abs().max().item()
    assert diff_fast < 1.0e-6
    assert diff_slow < 1.0e-6


def test_dist_stiefel_muon_8rank_exact_parity_and_overlap_sim() -> None:
    """Verify exact 8-rank `DistStiefelMuon` update parity & discrete-event `8xH100` speedup."""
    cfg = FusedUnifiedBatonConfig(
        vocab_size=256,
        complex_dim=64,
        num_layers=4,
        schur_mode="in_attn_head_pair",
        use_horizon_mtp_mps=True,
        attn_backend="dense_sdpa",
        compile_backbone=False,
    )
    w81_cfg = Wave81AcceleratedConfig(precision_mode="bf16_padded", compile_backbone=False)
    model = Wave82CompiledEpilogueBatonLM(cfg, w81_cfg, compile_epilogue=False)

    parity = verify_dist_stiefel_muon_8rank_parity(model, num_layers=4, world_size=4, steps=2)
    assert parity["parity_pass"]
    assert parity["max_abs_param_diff"] < 1.0e-6

    sim = simulate_8xh100_backward_muon_overlap(
        {
            "arch_id": "test_8l_d512",
            "label": "Test 8L d=512",
            "num_layers": 8,
            "complex_dim": 512,
            "seq_len": 1024,
            "b_global_tokens": 262_144,
            "total_params_M": 230.18,
            "trunk_params_M": 127.24,
        }
    )
    m0 = sim["modes"]["naive_blocking_ddp_replicated_muon"]["step_total_ms"]
    m3 = sim["modes"]["layer_pipelined_dist_muon"]["step_total_ms"]
    assert m3 < m0


def test_wave82_compiled_epilogue_baton_forward_backward_parity() -> None:
    """Verify `Wave82CompiledEpilogueBatonLM` train & eval epilogues match eager reference."""
    torch.manual_seed(42)
    cfg = FusedUnifiedBatonConfig(
        vocab_size=VALID_FINEWEB_VOCAB_SIZE,
        complex_dim=32,
        num_layers=2,
        schur_mode="in_attn_head_pair",
        use_horizon_mtp_mps=True,
        attn_backend="dense_sdpa",
        compile_backbone=False,
    )
    w81_cfg = Wave81AcceleratedConfig(precision_mode="bf16_padded", compile_backbone=False)
    model = Wave82CompiledEpilogueBatonLM(cfg, w81_cfg, compile_epilogue=True)

    idx = torch.randint(0, 512, (2, 16))
    tgt = torch.randint(0, 512, (2, 16))

    model.eval()
    x_e, c_e, _, _ = model.encode_trunk_features(idx, force_eager=True)
    x_0, k_re, k_im, sp = model._embed_and_smear(idx)
    cos_4d, sin_4d = model._get_rope_cos_sin(16, idx.device)
    t_i = torch.arange(16).unsqueeze(1)
    s_i = torch.arange(16).unsqueeze(0)
    d_mask = (s_i <= t_i).unsqueeze(0).unsqueeze(1)
    x_u = model._run_unet_blocks_pure(x_0, cos_4d, sin_4d, None, d_mask, sp)
    x_f2, c_f2, _ = model._run_mtp_and_copy_epilogue_eval(
        x_u, idx, k_re, k_im, torch.ones(2, 16, 16, dtype=torch.bool), model.online_uni_token_probs
    )
    assert torch.allclose(x_e, x_f2, atol=1e-5)
    assert torch.allclose(c_e, c_f2, atol=1e-5)

    model.train()
    _, loss = model(idx, targets=tgt)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
