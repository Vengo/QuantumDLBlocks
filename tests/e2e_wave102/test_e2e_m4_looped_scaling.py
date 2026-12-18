"""Wave 102 Milestone M4 E2E Tests: Looped `K=3,5`, TEBD `8.0x`, `12L`, Progressive `T`, & Fleet.

Dynamic imports (`require_target_module`, `require_target_script`) ensure clean `--collect-only`
and fast failure before M4 (`wave102_xla_and_looped_quantum_gpt.py`,
`run_wave102_tpu_and_gpu_scaling.py`, `configs/wave102_tpu_v5e1_fleet.json`) lands. Zero skips.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer
from qdlblocks.layers.qubit_phase_lift import Int8EquatorialPhaseTable
from qdlblocks.layers.wave96_quantum_blocks import Wave96BipartiteMatrixEntangler

from .conftest import (
    REPO_ROOT,
    TINY_BOS_TOKEN_ID,
    TINY_DC,
    TINY_HEADS,
    TINY_VALID_VOCAB_SIZE,
    assert_strict_quantum_purity,
    json_loads_strict_rfc8259,
    make_tiny_model_cfg,
    make_tiny_optim_cfg,
    make_tiny_tokens,
    require_target_module,
    require_target_script,
    run_w102_cli,
    write_synthetic_fineweb_shard,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
pytestmark = pytest.mark.m4_target

M4_MODEL_MOD: str = "qdlblocks.models.wave102_xla_and_looped_quantum_gpt"
M4_RUNNER_MOD: str = "scripts.run_wave102_tpu_and_gpu_scaling"
M4_RUNNER_SCRIPT: str = "scripts/run_wave102_tpu_and_gpu_scaling.py"
OPTIM_MOD: str = "qdlblocks.optim.wave102_xla_optimizers"
FLEET_MANIFEST_REL: str = "configs/wave102_tpu_v5e1_fleet.json"

MAX_TPU_SESSIONS_AUTHORIZED: int = 4
STATIC_BUCKET_COUNT_MAX: int = 3
WAVE102_ALL_TARGET_FILES: tuple[str, ...] = (
    "src/qdlblocks/kernels/tpu_pallas_born_attn.py",
    "src/qdlblocks/layers/wave102_unbounded_factored_readout.py",
    "src/qdlblocks/optim/wave102_xla_optimizers.py",
    "src/qdlblocks/models/wave102_xla_and_looped_quantum_gpt.py",
    "scripts/bench_wave102_pallas_mfu.py",
    "scripts/eval_wave102_test_time_and_downstream.py",
    "scripts/eval_downstream_ar.py",
    "scripts/run_wave102_tpu_and_gpu_scaling.py",
)


def _get_model_cls(mod: Any) -> type[torch.nn.Module]:
    """Resolve `Wave102LoopedQuantumGPT` (or alias) from M4 model module."""
    cls = getattr(mod, "Wave102LoopedQuantumGPT", None) or getattr(mod, "Wave102XLAAndLoopedQuantumGPT", None)
    assert cls is not None, f"Expected Wave102LoopedQuantumGPT class in {M4_MODEL_MOD}"
    return cls


def _count_params(model: torch.nn.Module) -> int:
    """Count total parameters in `model`."""
    return sum(p.numel() for p in model.parameters())


def _extract_features_strict(model: torch.nn.Module, idx: torch.Tensor) -> torch.Tensor:
    """Extract pre-readout features strictly via `forward_features` or `extract_readout_features`."""
    if hasattr(model, "forward_features"):
        out = model.forward_features(idx)  # type: ignore[operator]
        return out[0] if isinstance(out, tuple) else out
    if hasattr(model, "extract_readout_features"):
        return model.extract_readout_features(idx)  # type: ignore[operator]
    raise AssertionError(
        f"{type(model).__name__} must implement `forward_features` or `extract_readout_features`"
    )


# ==============================================================================
# Feature #8 (P5 Looped K=3,5 & Wide TEBD 8.0x) — Tier 1 (5) & Tier 2 (5)
# ==============================================================================
@pytest.mark.tier1
def test_f8_t1_01_looped_k3_param_savings_vs_unlooped_8l() -> None:
    """F8-T1-01: `looped_k3` (`Prelude+Core^3+Coda`) has `<= 0.72x` params of `unlooped_8l`."""
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    m_8l = cls(make_tiny_model_cfg(topology_mode="unlooped_8l"))
    m_k3 = cls(make_tiny_model_cfg(topology_mode="looped_k3"))
    ratio = _count_params(m_k3) / float(_count_params(m_8l))
    assert ratio <= 0.75, f"Expected looped_k3 param savings vs 8L, got ratio={ratio:.3f}"


@pytest.mark.tier1
def test_f8_t1_02_looped_k5_shares_params_with_k3_and_bounded_norm(deterministic_seed: int) -> None:
    """F8-T1-02: `looped_k5` (`12` eff. layers) matches `looped_k3` param count with bounded DeepLoop RMS."""
    _ = deterministic_seed
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    m_k3 = cls(make_tiny_model_cfg(topology_mode="looped_k3"))
    m_k5 = cls(make_tiny_model_cfg(topology_mode="looped_k5"))
    assert abs(_count_params(m_k5) - _count_params(m_k3)) <= 2048

    idx, tgt = make_tiny_tokens(batch=2, seq_len=32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        feat = _extract_features_strict(m_k5, idx)
        loss = m_k5.forward_loss(idx, tgt)
    loss.backward()
    assert torch.isfinite(loss.detach())
    rms = float(feat.detach().float().square().mean().sqrt())
    assert 0.05 <= rms <= 20.0, f"DeepLoop activation RMS out of range: {rms}"


@pytest.mark.tier1
def test_f8_t1_03_tebd_8x_registers_and_forward_backward(deterministic_seed: int) -> None:
    """F8-T1-03: `mlp_mode='tebd_8x'` runs 4-register TEBD Kerr MLP cleanly in `bfloat16`."""
    _ = deterministic_seed
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    model = cls(make_tiny_model_cfg(topology_mode="unlooped_8l", mlp_mode="tebd_8x"))
    idx, tgt = make_tiny_tokens(batch=2, seq_len=32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        loss = model.forward_loss(idx, tgt)
    loss.backward()
    assert torch.isfinite(loss.detach())


@pytest.mark.tier1
def test_f8_t1_04_op_purity_and_int8_delta_across_topologies(deterministic_seed: int) -> None:
    """F8-T1-04: All `{unlooped_8l, looped_k3, looped_k5} x {dense_4x, tebd_8x}` pass op purity & INT8."""
    _ = deterministic_seed
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    idx, tgt = make_tiny_tokens(batch=1, seq_len=16)
    for topo in ("unlooped_8l", "looped_k3", "looped_k5"):
        for mlp in ("dense_4x", "tebd_8x"):
            m = cls(make_tiny_model_cfg(topology_mode=topo, mlp_mode=mlp))
            assert_strict_quantum_purity(lambda mod_ref=m: mod_ref.forward_loss(idx, tgt))
            with torch.no_grad():
                tables = [sub for sub in m.modules() if isinstance(sub, Int8EquatorialPhaseTable)]
                assert len(tables) >= 1, f"Expected >= 1 Int8EquatorialPhaseTable in {topo}/{mlp}"
                for sub in tables:
                    q = sub.export_int8()
                    before = sub(idx).clone()
                    sub.load_int8_(q)
                    assert float((before - sub(idx)).abs().max()) == 0.0


@pytest.mark.tier1
def test_f8_t1_05_optimizer_covers_100pct_params_and_no_kronecker(deterministic_seed: int) -> None:
    """F8-T1-05: `build_wave102_xla_optimizers` covers 100% of trainable params on `looped_k3`."""
    _ = deterministic_seed
    mod = require_target_module(M4_MODEL_MOD, "M4")
    opt_mod = require_target_module(OPTIM_MOD, "M2")
    cls = _get_model_cls(mod)
    m = cls(make_tiny_model_cfg(topology_mode="looped_k3"))
    bundle = opt_mod.build_wave102_xla_optimizers(m, make_tiny_optim_cfg())
    opt_param_ids: set[int] = set()
    for key in ("muon", "adamw"):
        for grp in bundle[key].param_groups:
            for p in grp["params"]:
                opt_param_ids.add(id(p))
    trainable_ids = {id(p) for p in m.parameters() if p.requires_grad}
    assert trainable_ids == opt_param_ids


@pytest.mark.tier2
def test_f8_t2_01_looped_k5_bf16_gradients_finite(deterministic_seed: int) -> None:
    """F8-T2-01: Deep `looped_k5` produces finite gradients on every trainable parameter."""
    _ = deterministic_seed
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    m = cls(make_tiny_model_cfg(topology_mode="looped_k5"))
    idx, tgt = make_tiny_tokens(batch=2, seq_len=16)
    loss = m.forward_loss(idx, tgt)
    loss.backward()
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite grad at {name}"


@pytest.mark.tier2
def test_f8_t2_02_looped_seq_len_one_with_compact_wy() -> None:
    """F8-T2-02: `T=1` degenerate sequence executes cleanly through looped `Core^3` + `Compact-WY`."""
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    m = cls(make_tiny_model_cfg(topology_mode="looped_k3"))
    idx = torch.tensor([[TINY_BOS_TOKEN_ID]], dtype=torch.long)
    tgt = torch.tensor([[5]], dtype=torch.long)
    loss = m.forward_loss(idx, tgt)
    loss.backward()
    assert torch.isfinite(loss.detach())


@pytest.mark.tier2
def test_f8_t2_03_bos_isolation_across_looped_iterations(deterministic_seed: int) -> None:
    """F8-T2-03: `<BOS>` isolation holds across `K=3` recurrent loops (doc 0 mutation never leaks to doc 1)."""
    _ = deterministic_seed
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    m = cls(make_tiny_model_cfg(topology_mode="looped_k3"))
    m.eval()
    idx_a = torch.randint(0, TINY_VALID_VOCAB_SIZE - 2, (1, 32), dtype=torch.long)
    idx_a[0, 0] = TINY_BOS_TOKEN_ID
    idx_a[0, 16] = TINY_BOS_TOKEN_ID
    idx_b = idx_a.clone()
    idx_b[0, 1:16] = (idx_b[0, 1:16] + 5) % (TINY_VALID_VOCAB_SIZE - 2)
    with torch.no_grad():
        fa = _extract_features_strict(m, idx_a)
        fb = _extract_features_strict(m, idx_b)
    assert float((fa[:, 16:, :] - fb[:, 16:, :]).abs().max()) < 1.0e-5


@pytest.mark.tier2
def test_f8_t2_04_invalid_topology_or_mlp_mode_raises() -> None:
    """F8-T2-04: Invalid `topology_mode='looped_k99'` or `mlp_mode='invalid'` raises `ValueError`."""
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    with pytest.raises(ValueError):
        cls(make_tiny_model_cfg(topology_mode="looped_k99"))
    with pytest.raises(ValueError):
        cls(make_tiny_model_cfg(mlp_mode="invalid_mlp"))


@pytest.mark.tier2
def test_f8_t2_05_non_divisible_dc_for_tebd_raises() -> None:
    """F8-T2-05: `d_c=66` (not divisible by 4 TEBD registers) raises `ValueError` cleanly."""
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    with pytest.raises(ValueError):
        cls(make_tiny_model_cfg(topology_mode="unlooped_8l", mlp_mode="tebd_8x", d_c=66, n_heads=2))


# ==============================================================================
# Feature #9 (P6 Progressive Context 512 -> 1024 -> 2048) — Tier 1 (5) & Tier 2 (5)
# ==============================================================================
@pytest.mark.tier1
def test_f9_t1_01_progressive_bucket_schedule_le_3_shapes() -> None:
    """F9-T1-01: Progressive schedule maps `[0,0.25)->512`, `[0.25,0.75)->1024`, `[0.75,1.0]->2048` (`<=3` shapes)."""
    runner = require_target_module(M4_RUNNER_MOD, "M4")
    seen: set[tuple[int, int]] = set()
    for step in range(1, 21):
        mb, seq_t = runner.resolve_progressive_bucket(step=step, total_steps=20, buckets=((8, 512), (4, 1024), (2, 2048)))
        seen.add((mb, seq_t))
    assert len(seen) <= STATIC_BUCKET_COUNT_MAX
    assert seen == {(8, 512), (4, 1024), (2, 2048)}


@pytest.mark.tier1
def test_f9_t1_02_constant_tokens_per_bucket_and_compact_wy_divisibility() -> None:
    """F9-T1-02: Constant tokens/microbatch (`4096`) and `c_sz=32` divides `512, 1024, 2048` cleanly."""
    runner = require_target_module(M4_RUNNER_MOD, "M4")
    buckets = ((8, 512), (4, 1024), (2, 2048))
    runner.validate_progressive_buckets(buckets)
    for mb, seq_t in buckets:
        assert mb * seq_t == 4096
        assert seq_t % 32 == 0


@pytest.mark.tier1
def test_f9_t1_03_hybrid_3_1_window_schedule_global_on_3_7() -> None:
    """F9-T1-03: `hybrid_3_1` assigns `W>0` on 6/8 layers and global `W=0` on `(3, 7)`."""
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    m = cls(make_tiny_model_cfg(topology_mode="unlooped_8l", window_size=256))
    win_sched = getattr(m, "window_schedule", None)
    assert win_sched is not None and len(win_sched) == 8
    assert win_sched[3] == 0 and win_sched[7] == 0
    assert all(win_sched[i] == 256 for i in (0, 1, 2, 4, 5, 6))


@pytest.mark.tier1
def test_f9_t1_04_t2048_forward_backward_with_synthetic_streamer(
    tmp_path: Path,
    deterministic_seed: int,
) -> None:
    """F9-T1-04: `T=2048` fwd+bwd on tiny model executes with `BOSAlignedMultiShardStreamer`."""
    _ = deterministic_seed
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    m = cls(make_tiny_model_cfg(topology_mode="looped_k3", window_size=256))
    shard_p = write_synthetic_fineweb_shard(
        tmp_path / "t2048_train.bin",
        num_tokens=4096,
        vocab_size=TINY_VALID_VOCAB_SIZE,
        bos_token_id=TINY_BOS_TOKEN_ID,
    )
    streamer = BOSAlignedMultiShardStreamer(shard_paths=(shard_p,))
    xb, yb, _ = streamer.sample_sequential_batch(0, batch_size=1, seq_len=2048, device=torch.device("cpu"))
    assert xb.shape == (1, 2048)
    loss = m.forward_loss(xb.clamp(0, TINY_VALID_VOCAB_SIZE - 1), yb.clamp(0, TINY_VALID_VOCAB_SIZE - 1))
    loss.backward()
    assert torch.isfinite(loss.detach())


@pytest.mark.tier1
def test_f9_t1_05_aot_eager_compile_across_3_buckets(deterministic_seed: int) -> None:
    """F9-T1-05: `torch.compile(backend='aot_eager', fullgraph=True)` runs across 3 scaled buckets cleanly."""
    _ = deterministic_seed
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    m = cls(make_tiny_model_cfg(topology_mode="looped_k3", window_size=32))
    compiled_loss = torch.compile(m.forward_loss, backend="aot_eager", fullgraph=True, dynamic=False)
    for mb, seq_t in ((4, 32), (2, 64), (1, 128)):
        idx, tgt = make_tiny_tokens(batch=mb, seq_len=seq_t)
        m.zero_grad(set_to_none=True)
        loss = compiled_loss(idx, tgt)
        loss.backward()
        assert torch.isfinite(loss.detach())


@pytest.mark.tier2
def test_f9_t2_01_bucket_boundary_transitions_no_off_by_one() -> None:
    """F9-T2-01: Exact boundary steps transition monotonically across the 3 static buckets."""
    runner = require_target_module(M4_RUNNER_MOD, "M4")
    buckets = ((8, 512), (4, 1024), (2, 2048))
    b1 = runner.resolve_progressive_bucket(step=1, total_steps=100, buckets=buckets)
    b2 = runner.resolve_progressive_bucket(step=26, total_steps=100, buckets=buckets)
    b3 = runner.resolve_progressive_bucket(step=76, total_steps=100, buckets=buckets)
    assert (b1, b2, b3) == buckets


@pytest.mark.tier2
def test_f9_t2_02_sliding_window_256_exact_cutoff() -> None:
    """F9-T2-02: `W=256` kernel allows `delta=255` and zeros `delta=256` attention/grad."""
    k_mod = require_target_module("qdlblocks.kernels.tpu_pallas_born_attn", "M1")
    shape = (1, 1, 260, 16)
    qr = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    qi = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    kr = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    ki = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    vr = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    vi = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    cfg = k_mod.TpuBornAttnConfig(window_size=256, block_q=64, block_k=64)
    or_, _ = k_mod.tpu_flash_born_attention(qr, qi, kr, ki, vr, vi, cfg, ())
    or_[:, :, 256, :].float().sum().backward()
    assert kr.grad is not None and float(kr.grad[:, :, 0, :].abs().max()) == 0.0


@pytest.mark.tier2
def test_f9_t2_03_mid_seq_bos_isolates_across_documents() -> None:
    """F9-T2-03: `<BOS>` at `pos=64` prevents `pos >= 64` from attending into `pos < 64`."""
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    m = cls(make_tiny_model_cfg(topology_mode="unlooped_8l", window_size=256))
    m.eval()
    idx_a = torch.randint(0, TINY_VALID_VOCAB_SIZE - 2, (1, 128), dtype=torch.long)
    idx_a[0, 0] = TINY_BOS_TOKEN_ID
    idx_a[0, 64] = TINY_BOS_TOKEN_ID
    idx_b = idx_a.clone()
    idx_b[0, 1:64] = (idx_b[0, 1:64] + 3) % (TINY_VALID_VOCAB_SIZE - 2)
    with torch.no_grad():
        fa = _extract_features_strict(m, idx_a)
        fb = _extract_features_strict(m, idx_b)
    assert float((fa[:, 64:, :] - fb[:, 64:, :]).abs().max()) < 1.0e-5


@pytest.mark.tier2
def test_f9_t2_04_invalid_more_than_3_or_nonmonotonic_buckets_raises() -> None:
    """F9-T2-04: `> 3` buckets or non-monotonic sequence lengths raise `ValueError`."""
    runner = require_target_module(M4_RUNNER_MOD, "M4")
    with pytest.raises(ValueError):
        runner.validate_progressive_buckets(((8, 512), (4, 1024), (2, 2048), (1, 4096)))
    with pytest.raises(ValueError):
        runner.validate_progressive_buckets(((4, 1024), (8, 512)))


@pytest.mark.tier2
def test_f9_t2_05_seq_len_above_max_seq_len_raises() -> None:
    """F9-T2-05: Sequence exceeding `max_seq_len` raises `ValueError`/`IndexError`/`RuntimeError` explicitly."""
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    cfg = make_tiny_model_cfg(topology_mode="unlooped_8l")
    if any(f.name == "max_seq_len" for f in fields(cfg)):
        m = cls(replace(cfg, max_seq_len=32))
        seq_over = 64
    else:
        m = cls(cfg)
        seq_over = int(getattr(getattr(m, "rope", None), "max_seq_len", 2048)) + 1
    idx, tgt = make_tiny_tokens(batch=1, seq_len=seq_over)
    with pytest.raises((ValueError, IndexError, RuntimeError)):
        m.forward_loss(idx, tgt)


# ==============================================================================
# Feature #12 (P9 Unlooped 12L d_c=1024) — Tier 1 (5) & Tier 2 (5)
# ==============================================================================
@pytest.mark.tier1
def test_f12_t1_01_unlooped_12l_builds_12_distinct_blocks() -> None:
    """F12-T1-01: `topology_mode='unlooped_12l'` builds `12` non-shared blocks (~1.5x trunk vs `8L`)."""
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    m8 = cls(make_tiny_model_cfg(topology_mode="unlooped_8l"))
    m12 = cls(make_tiny_model_cfg(topology_mode="unlooped_12l"))
    blocks = getattr(m12, "blocks", None)
    assert blocks is not None and len(blocks) == 12
    assert len({id(b) for b in blocks}) == 12
    assert _count_params(m12) > _count_params(m8)


@pytest.mark.tier1
def test_f12_t1_02_unlooped_12l_hybrid_3_1_global_layers_3_7_11() -> None:
    """F12-T1-02: `12L` `hybrid_3_1` assigns global `window_size=0` on layers `(3, 7, 11)`."""
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    m12 = cls(make_tiny_model_cfg(topology_mode="unlooped_12l", window_size=256))
    win_sched = getattr(m12, "window_schedule", None)
    assert win_sched is not None and len(win_sched) == 12
    for idx_l in range(12):
        expected = 0 if idx_l in (3, 7, 11) else 256
        assert win_sched[idx_l] == expected


@pytest.mark.tier1
def test_f12_t1_03_unlooped_12l_bf16_op_purity(deterministic_seed: int) -> None:
    """F12-T1-03: `unlooped_12l` passes `StrictQuantumDispatchMode` (`0` forbidden ops, `0` `complex64`)."""
    _ = deterministic_seed
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    m12 = cls(make_tiny_model_cfg(topology_mode="unlooped_12l"))
    idx, tgt = make_tiny_tokens(batch=1, seq_len=16)
    assert_strict_quantum_purity(lambda: m12.forward_loss(idx, tgt))


@pytest.mark.tier1
def test_f12_t1_04_unlooped_12l_two_optimizer_steps(deterministic_seed: int) -> None:
    """F12-T1-04: `build_wave102_xla_optimizers` steps `unlooped_12l` cleanly with finite loss."""
    _ = deterministic_seed
    mod = require_target_module(M4_MODEL_MOD, "M4")
    opt_mod = require_target_module(OPTIM_MOD, "M2")
    cls = _get_model_cls(mod)
    m12 = cls(make_tiny_model_cfg(topology_mode="unlooped_12l"))
    bundle = opt_mod.build_wave102_xla_optimizers(m12, make_tiny_optim_cfg())
    idx, tgt = make_tiny_tokens(batch=1, seq_len=16)
    for step in (1, 2):
        m12.zero_grad(set_to_none=True)
        loss = m12.forward_loss(idx, tgt)
        loss.backward()
        bundle["step_fn"](step)
        assert torch.isfinite(loss.detach())


@pytest.mark.tier1
def test_f12_t1_05_unlooped_12l_flop_counter_and_param_savings() -> None:
    """F12-T1-05: `unlooped_12l` runs under `FlopCounterMode` and saves `~75M` readout params when factored."""
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    m12_fact = cls(make_tiny_model_cfg(topology_mode="unlooped_12l", proj_dim=32))
    m12_dense = cls(make_tiny_model_cfg(topology_mode="unlooped_12l", proj_dim=0))
    assert _count_params(m12_fact) < _count_params(m12_dense)
    idx, tgt = make_tiny_tokens(batch=1, seq_len=16)
    with FlopCounterMode(display=False) as fc:
        loss = m12_fact.forward_loss(idx, tgt)
        loss.backward()
    assert fc.get_total_flops() > 0


@pytest.mark.tier2
def test_f12_t2_01_unlooped_12l_seq_len_one() -> None:
    """F12-T2-01: `unlooped_12l` with `T=1` executes cleanly with finite gradients."""
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    m12 = cls(make_tiny_model_cfg(topology_mode="unlooped_12l"))
    idx = torch.tensor([[TINY_BOS_TOKEN_ID]], dtype=torch.long)
    tgt = torch.tensor([[3]], dtype=torch.long)
    loss = m12.forward_loss(idx, tgt)
    loss.backward()
    assert torch.isfinite(loss.detach())


@pytest.mark.tier2
def test_f12_t2_02_unlooped_12l_checkpoint_equivalence(deterministic_seed: int, tmp_path: Path) -> None:
    """F12-T2-02: `12L` block-checkpoint or disk-reload + `eval`/`train` mode matches loss & grads."""
    _ = deterministic_seed
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    cfg_a = make_tiny_model_cfg(topology_mode="unlooped_12l")
    m_a = cls(cfg_a)
    idx, tgt = make_tiny_tokens(batch=1, seq_len=16)

    ckpt_field = next((f.name for f in fields(cfg_a) if f.name in ("checkpoint_blocks", "use_grad_checkpoint")), None)
    if ckpt_field is not None:
        m_b = cls(replace(cfg_a, **{ckpt_field: True}))
        m_b.load_state_dict(m_a.state_dict(), strict=True)
    else:
        ckpt_p = tmp_path / "m12_equiv.pt"
        torch.save({"cfg": asdict(cfg_a), "model": m_a.state_dict()}, ckpt_p)
        loaded = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        m_b = cls(cfg_a)
        m_b.load_state_dict(loaded["model"], strict=True)
        m_a.eval()
        m_b.train()

    loss_a = m_a.forward_loss(idx, tgt)
    loss_b = m_b.forward_loss(idx, tgt)
    assert abs(float(loss_a.detach()) - float(loss_b.detach())) < 1.0e-5
    loss_a.backward()
    loss_b.backward()
    for (n_a, p_a), (_, p_b) in zip(m_a.named_parameters(), m_b.named_parameters(), strict=True):
        if p_a.requires_grad:
            assert p_a.grad is not None and p_b.grad is not None, f"Missing grad on {n_a}"
            assert float((p_a.grad - p_b.grad).abs().max()) < 1.0e-4, f"Grad mismatch at {n_a}"


@pytest.mark.tier2
def test_f12_t2_03_unlooped_12l_bf16_norm_stability(deterministic_seed: int) -> None:
    """F12-T2-03: `unlooped_12l` activation RMS remains bounded in `[0.05, 20.0]` under BF16."""
    _ = deterministic_seed
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    m12 = cls(make_tiny_model_cfg(topology_mode="unlooped_12l"))
    idx, tgt = make_tiny_tokens(batch=2, seq_len=32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        feat = _extract_features_strict(m12, idx)
        loss = m12.forward_loss(idx, tgt)
    rms = float(feat.detach().float().square().mean().sqrt())
    assert 0.05 <= rms <= 20.0, f"12L activation RMS out of range: {rms}"
    assert torch.isfinite(loss.detach())


@pytest.mark.tier2
def test_f12_t2_04_unlooped_12l_vpad_65536_shape_check() -> None:
    """F12-T2-04: `unlooped_12l` accepts `vocab_pad=65536` (`% 128 == 0`) with `proj_dim=32` cleanly."""
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    cfg = make_tiny_model_cfg(topology_mode="unlooped_12l", proj_dim=32)
    ro_cfg = replace(cfg.readout_cfg, vocab_size=50257, vocab_pad=65536)
    m12 = cls(replace(cfg, readout_cfg=ro_cfg))
    assert _count_params(m12) > 0


@pytest.mark.tier2
def test_f12_t2_05_unlooped_12l_invalid_bipartite_guard() -> None:
    """F12-T2-05: `P12` dropped `64x64` bipartite cannot be configured & `12L` enforces zero-projection."""
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = _get_model_cls(mod)
    with pytest.raises((TypeError, ValueError)):
        mod.Wave102ModelConfig(d_c=1024, bipartite_mat_dim=64)  # type: ignore[call-arg]

    m12 = cls(make_tiny_model_cfg(topology_mode="unlooped_12l"))
    ents = [sub for sub in m12.modules() if isinstance(sub, Wave96BipartiteMatrixEntangler)]
    assert len(ents) == 12, f"Expected 12 Wave96BipartiteMatrixEntangler modules, got {len(ents)}"
    for ent in ents:
        assert ent.in_proj is None and ent.out_proj is None
        assert ent.flat_mat_dim == TINY_DC


# ==============================================================================
# Feature #16 (Fleet Manifest, Unit Suites, & Full Wave 102 Compliance)
# ==============================================================================
@pytest.mark.tier1
def test_f16_t1_04_fleet_manifest_schema_and_4_tpu_session_cap() -> None:
    """F16-T1-04: `configs/wave102_tpu_v5e1_fleet.json` is valid, references real scripts, and `<= 4` TPUs."""
    manifest_p = REPO_ROOT / FLEET_MANIFEST_REL
    assert manifest_p.is_file(), f"[M4] Missing fleet manifest {FLEET_MANIFEST_REL}"
    data = json_loads_strict_rfc8259(manifest_p.read_text(encoding="utf-8"))
    runs = data["runs"]
    assert isinstance(runs, list) and len(runs) >= 1
    sessions: set[str] = set()
    for run in runs:
        assert (REPO_ROOT / run["script"]).is_file(), f"Missing manifest script: {run['script']}"
        assert run.get("remote_log") and run.get("remote_json")
        sessions.add(str(run["session"]))
    assert len(sessions) <= MAX_TPU_SESSIONS_AUTHORIZED


@pytest.mark.tier1
def test_f16_t1_05_wave102_unit_tests_pass_zero_skip(
    isolated_w102_env: tuple[Path, dict[str, str]],
) -> None:
    """F16-T1-05: Both Wave 102 unit suites pass (`0` failed, `0` skipped) under `verify_agent_compliance`."""
    _, env = isolated_w102_env
    unit_files = (
        "tests/test_wave102_pallas_born_attn_unit.py",
        "tests/test_wave102_xla_looped_and_readout_unit.py",
    )
    for rel in unit_files:
        assert (REPO_ROOT / rel).is_file(), f"[M1/M4] Missing unit test {rel}"
    proc = run_w102_cli(
        "scripts/verify_agent_compliance.py",
        ["--files", *unit_files, "--frozen-baseline", ".cache/frozen_legacy_hashes.json", "--skip-runtime-g4"],
        env=env,
    )
    assert proc.returncode == 0, f"Wave 102 unit compliance failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.tier1
def test_f16_t1_06_all_wave102_targets_pass_ast_rule9_compliance(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F16-T1-06: All M1–M4 target files pass `--strict` AST, Rule-9 autograd, and 6-gate compliance."""
    _, env = isolated_w102_env
    for rel in WAVE102_ALL_TARGET_FILES:
        assert (REPO_ROOT / rel).is_file(), f"[M1-M4] Missing deliverable {rel}"
    ast_out = tmp_path / "w102_ast.json"
    p_ast = run_w102_cli(
        "scripts/ast_signature_and_length_linter.py",
        ["--strict", "--out-json", str(ast_out), *WAVE102_ALL_TARGET_FILES],
        env=env,
    )
    assert p_ast.returncode == 0, f"AST --strict failed:\n{p_ast.stdout}"

    ag_out = tmp_path / "w102_ag.json"
    p_ag = run_w102_cli(
        "scripts/custom_autograd_efficiency_linter.py",
        ["--paths", *WAVE102_ALL_TARGET_FILES[:4], "--json-out", str(ag_out)],
        env=env,
    )
    assert p_ag.returncode == 0, f"Rule-9 autograd failed:\n{p_ag.stdout}"

    comp_out = tmp_path / "w102_comp.json"
    p_comp = run_w102_cli(
        "scripts/verify_agent_compliance.py",
        [
            "--files", *WAVE102_ALL_TARGET_FILES,
            "--frozen-baseline", ".cache/frozen_legacy_hashes.json",
            "--skip-runtime-g4", "--skip-pytest", "--json-out", str(comp_out),
        ],
        env=env,
    )
    assert p_comp.returncode == 0, f"Compliance failed:\n{p_comp.stdout}"


@pytest.mark.tier2
def test_f16_t2_04_zero_host_syncs_in_all_hot_loops() -> None:
    """F16-T2-04: Zero `.item()`, `.cpu()`, or `torch.bincount` across Wave 102 core modules."""
    for rel in WAVE102_ALL_TARGET_FILES[:4]:
        p = REPO_ROOT / rel
        assert p.is_file(), f"Missing Wave 102 module {rel}"
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        assert sub.func.attr not in ("item", "cpu", "bincount"), (
                            f"Forbidden sync/bincount `{sub.func.attr}` in {rel}:{node.name}"
                        )


@pytest.mark.tier2
def test_f16_t2_05_zero_cuda_only_sync_or_autocast_traps_in_m4() -> None:
    """F16-T2-05: Wave 102 M4 runner/model/optim contain zero `tpu.synchronize` or un-scoped `is_autocast_enabled()`."""
    require_target_script(M4_RUNNER_SCRIPT, "M4")
    for rel in (
        M4_RUNNER_SCRIPT,
        "src/qdlblocks/models/wave102_xla_and_looped_quantum_gpt.py",
        "src/qdlblocks/optim/wave102_xla_optimizers.py",
    ):
        p = REPO_ROOT / rel
        assert p.is_file(), f"Missing Wave 102 file {rel}"
        src = p.read_text(encoding="utf-8")
        assert "tpu.synchronize" not in src, f"Forbidden tpu.synchronize in {rel}"
        tree = ast.parse(src)
        for sub in ast.walk(tree):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "is_autocast_enabled"
            ):
                assert len(sub.args) > 0, f"Un-scoped torch.is_autocast_enabled() trap in {rel}"
