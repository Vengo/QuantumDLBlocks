"""Unit tests for Wave 116 LR decay shapes & early-small batch-ramp schedules (`wave116_schedules.py`)."""

from __future__ import annotations

import math

import pytest

from qdlblocks_jax.wave109_schedules import (
    Wave109ScheduleConfig,
    compute_wave109_lr_mult,
    resolve_wave109_step_bucket,
)
from qdlblocks_jax.wave116_schedules import (
    WAVE116_EARLY_SMALL_BATCH_STAGES,
    Wave116ScheduleConfig,
    compute_wave116_lr_mult,
    parse_wave116_batch_stages,
    resolve_wave116_step_bucket,
)


def test_wave116_defaults_match_wave109_bit_for_bit() -> None:
    """Default Wave 116 config reproduces Wave 109 LR mult and step buckets identically."""
    base = Wave109ScheduleConfig(wsd_cooldown_frac=0.20, base_micro_batch=4)
    cfg = Wave116ScheduleConfig(base=base)
    target = 500_000_000
    for frac in (0.0, 0.01, 0.05, 0.15, 0.24, 0.25, 0.40, 0.66, 0.67, 0.80, 0.90, 0.99, 1.0):
        tok = int(frac * target)
        assert compute_wave116_lr_mult(tok, target, cfg) == compute_wave109_lr_mult(tok, target, base)
        assert resolve_wave116_step_bucket(tok, target, cfg) == resolve_wave109_step_bucket(tok, target, base)


@pytest.mark.parametrize("cd_frac", [0.20, 0.35, 0.50, 0.65, 0.80])
def test_wave116_decay_shapes_monotonic_and_ordered(cd_frac: float) -> None:
    """Verify linear, inv_sqrt (`1 - sqrt(u)`), and cosine decay bounds and midpoint ordering."""
    target = 500_000_000
    base = Wave109ScheduleConfig(wsd_cooldown_frac=cd_frac, min_lr_ratio=0.05)
    c_lin = Wave116ScheduleConfig(base=base, decay_shape="linear")
    c_sqrt = Wave116ScheduleConfig(base=base, decay_shape="inv_sqrt")
    c_cos = Wave116ScheduleConfig(base=base, decay_shape="cosine")

    for cfg in (c_lin, c_sqrt, c_cos):
        # Plateau before cooldown
        pre = int((1.0 - cd_frac - 0.01) * target)
        if pre > int(base.warmup_frac * target):
            assert compute_wave116_lr_mult(pre, target, cfg) == pytest.approx(1.0)
        # Floor at end
        assert compute_wave116_lr_mult(target, target, cfg) == pytest.approx(0.05)
        # Monotonically non-increasing across cooldown
        vals = [
            compute_wave116_lr_mult(int(((1.0 - cd_frac) + cd_frac * k / 20.0) * target), target, cfg)
            for k in range(21)
        ]
        assert all(vals[i] >= vals[i + 1] - 1e-12 for i in range(len(vals) - 1))

    # At cooldown quarter-point u=0.25: 1-sqrt(0.25)=0.50 < linear=0.75 < cosine=0.8536
    q_tok = int(((1.0 - cd_frac) + 0.25 * cd_frac) * target)
    v_sqrt = compute_wave116_lr_mult(q_tok, target, c_sqrt)
    v_lin = compute_wave116_lr_mult(q_tok, target, c_lin)
    v_cos = compute_wave116_lr_mult(q_tok, target, c_cos)
    assert v_sqrt < v_lin < v_cos


def test_wave116_early_small_batch_stages_and_constant_lr() -> None:
    """Verify 16K -> 32K -> 64K -> 128K stages preserve exact batch tokens and LR scaling."""
    target = 500_000_000
    stages = parse_wave116_batch_stages(WAVE116_EARLY_SMALL_BATCH_STAGES)
    assert stages == ((0.0, 16_384), (0.20, 32_768), (0.50, 65_536), (0.75, 131_072))

    base = Wave109ScheduleConfig(base_batch_tokens=65_536, base_micro_batch=4)
    c_const = Wave116ScheduleConfig(base=base, lr_scale_mode="constant", batch_stages=stages)
    c_coup = Wave116ScheduleConfig(base=base, lr_scale_mode="coupled", batch_stages=stages)

    expected = [
        (0.05, 512, 16_384),
        (0.22, 512, 32_768),
        (0.30, 1024, 32_768),
        (0.55, 2048, 65_536),
        (0.80, 2048, 131_072),
    ]
    for prog, exp_seq, exp_b in expected:
        tok = int(prog * target)
        mb, seq_t, ga, sc_const = resolve_wave116_step_bucket(tok, target, c_const)
        assert seq_t == exp_seq
        assert mb * seq_t * ga == exp_b
        assert sc_const == (1.0, 1.0, 1.0, 1.0, 1.0)

        mb2, seq2, ga2, sc_coup = resolve_wave116_step_bucket(tok, target, c_coup)
        assert (mb2, seq2, ga2) == (mb, seq_t, ga)
        assert sc_coup[0] == pytest.approx(math.sqrt(exp_b / 65_536.0))
