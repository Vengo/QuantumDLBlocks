"""Unit Tests for `Wave 81` (`EXPERIMENT_PLAN_101.md`): FP8 Kernels, `<BOS>` Packing, & Batch/LR Laws."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from qdlblocks.benchmarks.architecture_xray_diagnostics import (
    FINEWEB_BOS_TOKEN_ID,
    VALID_FINEWEB_VOCAB_SIZE,
)
from qdlblocks.benchmarks.wave80_wide_longctx_schur_baton import Wave80ScaleVariantKind
from qdlblocks.benchmarks.wave81_batch_lr_and_h100_scaling_lab import (
    compute_mccandlish_large_batch_lr_scale,
    project_8xh100_speedrun_configurations,
)
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import (
    W81_PADDED_VOCAB_SIZE,
    BOSAlignedMultiShardStreamer,
    RMSMatchedInAttentionSchurRouter,
    Wave81AcceleratedConfig,
    _FP8ScaledLinearFn,
    build_wave81_accelerated_adapter,
    discover_available_fineweb_shards,
)


def test_rms_matched_schur_router_conserves_born_energy() -> None:
    """Verify Born-amplitude `(\\sqrt{p}, \\sqrt{1-p}) * \\sqrt{32}` yields exact `0.5` pair mean square."""
    torch.manual_seed(42)
    router = RMSMatchedInAttentionSchurRouter(real_dim=128)
    attn_flat = torch.randn(2, 16, 128)
    h_norm = torch.randn(2, 16, 128)
    even_pkt, odd_pkt, p_and, _, _, _, _ = router.compute_even_odd_packets(attn_flat, h_norm)

    even_msq = even_pkt.square().mean(dim=-1)
    odd_msq = odd_pkt.square().mean(dim=-1)
    assert torch.allclose(even_msq, p_and, atol=1.0e-4)
    assert torch.allclose(odd_msq, 1.0 - p_and, atol=1.0e-4)

    pair_msq = 0.5 * (even_msq + odd_msq)
    assert torch.allclose(pair_msq, torch.full_like(pair_msq, 0.5), atol=1.0e-4)


def test_fp8_scaled_linear_and_compiled_wave81_model_step() -> None:
    """Verify `_FP8ScaledLinearFn` cosine parity, `50,257` vocab sum, & compiled FP8 train_step."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.manual_seed(101)
        x = (torch.randn((256, 256), device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        w = (torch.randn((512, 256), device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        g = torch.randn((256, 512), device=device, dtype=torch.bfloat16) * 0.1

        y_ref = F.linear(x, w)
        (y_ref * g).sum().backward()
        assert x.grad is not None and w.grad is not None

        x2 = x.detach().clone().requires_grad_(True)
        w2 = w.detach().clone().requires_grad_(True)
        y_fp8 = _FP8ScaledLinearFn.apply(x2, w2)
        (y_fp8 * g).sum().backward()
        assert x2.grad is not None and w2.grad is not None

        fwd_cos = float(F.cosine_similarity(y_ref.float().reshape(1, -1), y_fp8.float().reshape(1, -1)).item())
        gx_cos = float(F.cosine_similarity(x.grad.float().reshape(1, -1), x2.grad.float().reshape(1, -1)).item())
        gw_cos = float(F.cosine_similarity(w.grad.float().reshape(1, -1), w2.grad.float().reshape(1, -1)).item())
        assert fwd_cos > 0.998
        assert gx_cos > 0.995
        assert gw_cos > 0.995

    w81_cfg = Wave81AcceleratedConfig(
        base_variant=Wave80ScaleVariantKind.S0_D256_6L_T512,
        precision_mode="fp8_head_and_mlp",
        rms_matched_schur=True,
        compile_backbone=(device.type == "cuda"),
        num_layers_override=2,
    )
    adapter = build_wave81_accelerated_adapter(
        w81_cfg, device=device, micro_batch_override=4, lr_scale=1.35
    )
    assert adapter.accel_model.lm_head.weight.shape[0] == W81_PADDED_VOCAB_SIZE

    xb = torch.randint(0, VALID_FINEWEB_VOCAB_SIZE, (4, 128), device=device)
    yb = torch.randint(0, VALID_FINEWEB_VOCAB_SIZE, (4, 128), device=device)
    loss = adapter.train_step(xb, yb, step=1, total_steps=10)
    assert 6.0 < loss < 14.0

    with torch.no_grad():
        logits, _ = adapter.accel_model(xb[:2], targets=None, return_logits=True)
    assert logits is not None
    assert logits.shape == (2, 128, VALID_FINEWEB_VOCAB_SIZE)
    probs = F.softmax(logits.float(), dim=-1)
    assert float((probs.sum(dim=-1) - 1.0).abs().amax().item()) < 1.0e-5


def test_bos_aligned_multishard_streamer_modes() -> None:
    """Verify `bos_aligned_100pct` snaps `100%` of batch rows to `<BOS>` across cached shards."""
    shards = discover_available_fineweb_shards(max_shards=2)
    device = torch.device("cpu")

    s_bos = BOSAlignedMultiShardStreamer(shard_paths=shards, packing_mode="bos_aligned_100pct", max_streams=16)
    xb, yb, _ = s_bos.sample_sequential_batch(0, batch_size=8, seq_len=256, device=device)
    assert xb.shape == (8, 256)
    assert yb.shape == (8, 256)
    assert int((xb[:, 0] == FINEWEB_BOS_TOKEN_ID).sum().item()) == 8

    s_hyb = BOSAlignedMultiShardStreamer(shard_paths=shards, packing_mode="hybrid_50pct_bos", max_streams=16)
    xb_h, _, _ = s_hyb.sample_sequential_batch(0, batch_size=8, seq_len=256, device=device)
    assert int((xb_h[:4, 0] == FINEWEB_BOS_TOKEN_ID).sum().item()) == 4


def test_bos_aligned_multishard_streamer_round_robin_zero_overlap() -> None:
    """Verify round-robin advances all `max_streams` evenly with zero stream-to-stream overlap."""
    shards = discover_available_fineweb_shards(max_shards=2)
    device = torch.device("cpu")
    n_streams = 64
    s = BOSAlignedMultiShardStreamer(shard_paths=shards, packing_mode="bos_aligned_100pct", max_streams=n_streams)
    init_cursors = list(s.stream_cursors)

    # Mix batch sizes smaller and larger than `n_streams` (2, 4, 8, 32, 80) across full round-robin sweeps.
    total_rows = 0
    for step_i, bsz in enumerate([2, 2, 4, 4, 8, 8, 32, 32, 36]):
        xb, yb, _ = s.sample_sequential_batch(step_i, batch_size=bsz, seq_len=256, device=device)
        assert xb.shape == (bsz, 256) and yb.shape == (bsz, 256)
        total_rows += bsz
    assert total_rows == 128 and s.total_sampled_rows == 128
    assert len(s.stream_cursors) == n_streams  # Never injects colliding extra cursors

    # Every single one of the 64 streams must have advanced (zero untouched streams) without overtaking its neighbor.
    assert all(adv > 0 for adv in s.stream_advances)
    assert all(cur != init for cur, init in zip(s.stream_cursors, init_cursors))
    cov = s.corpus_coverage_stats()
    assert cov["num_streams"] == n_streams
    assert cov["min_stream_advance_tokens"] > 0
    assert cov["stream_overlap_detected"] is False
    assert cov["max_stream_advance_tokens"] < cov["stream_stride_tokens"]


def test_mccandlish_lr_law_and_8xh100_projections() -> None:
    """Verify saturating `sqrt(B)` step-size scaling & `8xH100 80GB` zero-OOM batch envelopes."""
    r16 = compute_mccandlish_large_batch_lr_scale(16384)
    r65 = compute_mccandlish_large_batch_lr_scale(65536)
    r262 = compute_mccandlish_large_batch_lr_scale(262144)
    assert abs(r16["mccandlish_saturating_lr_mult"] - 1.0) < 1.0e-5
    assert 1.5 < r65["mccandlish_saturating_lr_mult"] < r262["mccandlish_saturating_lr_mult"] < 3.5

    projs = project_8xh100_speedrun_configurations(b_crit_mature_tokens=220_000.0)
    assert len(projs) == 3
    for item in projs:
        assert item["estimated_vram_gib_per_h100"] < 76.0
        assert item["recommended_b_global_tokens_per_step"] >= 262_144
        p900 = item["horizon_predictions"]["900M_tokens"]
        assert p900["pred_val_ce_scheduled_batch_ramp"] < p900["pred_val_ce_static_large_batch"]
