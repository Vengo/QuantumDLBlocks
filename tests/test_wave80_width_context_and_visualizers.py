"""Unit tests for `Wave 80` (`EXPERIMENT_PLAN_100.md`) width/context baton, visualizers, & Pareto projector."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from qdlblocks.benchmarks import (
    FusedUnifiedBatonConfig,
    Wave80ScaleVariantKind,
    WideLongCtxSchurBatonLM,
    analyze_in_attention_even_odd_head_specialization,
    build_wave79_mup_optimizers,
    load_wave79_or_wave80_checkpoint_model,
    project_width_context_900m_pareto_horizons,
)
from qdlblocks.benchmarks.wave80_wide_longctx_schur_baton import Wave80WideAdapter


def _build_tiny_wave80_model(complex_dim: int = 64, num_layers: int = 2) -> WideLongCtxSchurBatonLM:
    """Create a tiny CPU `WideLongCtxSchurBatonLM` (`D=128`, `G_pair=2`) for fast deterministic tests."""
    torch.manual_seed(42)
    cfg = FusedUnifiedBatonConfig(
        vocab_size=256,
        complex_dim=complex_dim,
        num_layers=num_layers,
        schur_mode="in_attn_head_pair",
        use_horizon_mtp_mps=True,
        attn_backend="dense_sdpa",
        compile_backbone=False,
    )
    return WideLongCtxSchurBatonLM(cfg)


def test_context_invariant_raw_ket_self_overlap() -> None:
    """`WideLongCtxSchurBatonLM._embed_and_smear` must keep `ket0` invariant to preceding token `x_{t-1}`."""
    model = _build_tiny_wave80_model()
    with torch.no_grad():
        model.smear_lambda.fill_(0.85)
        torch.nn.init.normal_(model.smear_gate.weight, std=0.5)

    # Same target token 77 preceded by two completely different context tokens (11 vs 203)
    seq_a = torch.tensor([[11, 77, 30, 40]], dtype=torch.long)
    seq_b = torch.tensor([[203, 77, 30, 40]], dtype=torch.long)
    x0_a, k0_re_a, k0_im_a, _ = model._embed_and_smear(seq_a)
    x0_b, k0_re_b, k0_im_b, _ = model._embed_and_smear(seq_b)

    # Trunk input x_0 incorporates bigram smear (differs at pos 1), while ket0 is exact raw_emb!
    assert not torch.allclose(x0_a[:, 1], x0_b[:, 1], atol=1e-4)
    assert torch.allclose(k0_re_a[:, 1], k0_re_b[:, 1], atol=1e-6)
    assert torch.allclose(k0_im_a[:, 1], k0_im_b[:, 1], atol=1e-6)
    norm_sq = k0_re_a[:, 1].square().sum() + k0_im_a[:, 1].square().sum()
    assert abs(float(norm_sq.item()) - 1.0) < 1e-5


def test_chunked_eval_matches_dense_logits_and_grad_accum_parity() -> None:
    """`evaluate_chunked_nll_and_top1` and `micro_batch_size` grad accumulation must be exact."""
    model = _build_tiny_wave80_model()
    # Match tiny 256-vocab test shape cleanly
    idx = torch.randint(1, 250, (4, 16), dtype=torch.long)
    targets = torch.randint(1, 250, (4, 16), dtype=torch.long)

    model.eval()
    with torch.no_grad():
        logits, _ = model(idx, targets=None, ingest_online=False, return_logits=True)
        assert logits is not None
        dense_nll = float(
            F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum").item()
        )
        dense_ok = int((logits.argmax(dim=-1) == targets).sum().item())

    chunk_nll, chunk_ok, tok_cnt = model.evaluate_chunked_nll_and_top1(
        idx, targets, max_chunk_tokens=16
    )
    assert tok_cnt == 64
    assert chunk_ok == dense_ok
    assert abs(chunk_nll - dense_nll) / max(1.0, dense_nll) < 1e-5

    q_mask = torch.zeros_like(idx, dtype=torch.bool)
    q_mask[0, 3] = True
    q_mask[2, 11] = True
    q_mask[3, 15] = True
    with torch.no_grad():
        q_logits = model.compute_masked_query_logits(idx, q_mask)
        assert torch.allclose(q_logits, logits[q_mask], atol=1e-5)

    # Gradient accumulation parity: warm up 1 step so residual projections are non-zero, then compare mb=4 vs mb=2
    m_full = _build_tiny_wave80_model()
    ad_warm = Wave80WideAdapter(
        "warm", "warm", m_full, build_wave79_mup_optimizers(m_full, 4), torch.device("cpu"), 4
    )
    ad_warm.train_step(idx, targets, step=1, total_steps=10)

    m_accum = _build_tiny_wave80_model()
    m_accum.load_state_dict(m_full.state_dict())

    ad_full = Wave80WideAdapter(
        "full", "full", m_full, build_wave79_mup_optimizers(m_full, 4), torch.device("cpu"), 4
    )
    ad_accum = Wave80WideAdapter(
        "acc", "acc", m_accum, build_wave79_mup_optimizers(m_accum, 4), torch.device("cpu"), 2
    )
    loss_f = ad_full.train_step(idx, targets, step=2, total_steps=10)
    loss_a = ad_accum.train_step(idx, targets, step=2, total_steps=10)
    assert abs(loss_f - loss_a) < 1e-5
    for (n1, p1), (_, p2) in zip(m_full.named_parameters(), m_accum.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-5), f"Param mismatch after grad_accum on {n1}"


def test_head_specialization_visualizer_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """`load_wave79_or_wave80_checkpoint_model` & `analyze_in_attention_even_odd_head_specialization` run cleanly."""
    model = _build_tiny_wave80_model(complex_dim=64, num_layers=2)
    ckpt_file = tmp_path / "tiny_w80.pt"
    torch.save(
        {
            "variant": Wave80ScaleVariantKind.S2_D384_6L_T1024.value,
            "model_state_dict": model.state_dict(),
        },
        ckpt_file,
    )
    loaded, meta = load_wave79_or_wave80_checkpoint_model(ckpt_file, device=torch.device("cpu"))
    assert isinstance(loaded, WideLongCtxSchurBatonLM)
    assert meta["complex_dim"] == 64
    assert meta["num_layers"] == 2

    x_val = torch.randint(1, 240, (3, 24), dtype=torch.long)
    y_val = torch.randint(1, 240, (3, 24), dtype=torch.long)
    decile_map = torch.arange(256, dtype=torch.long) % 10
    spec_rep = analyze_in_attention_even_odd_head_specialization(
        loaded, x_val=x_val, y_val=y_val, decile_map=decile_map, sample_batches=2
    )
    assert spec_rep["num_active_schur_layers"] == 2
    assert len(spec_rep["layer_specialization"]) == 2
    assert "zero_even_2g_head_slots" in spec_rep["full_head_slot_ablation_delta_ce"]
    assert len(spec_rep["top_consensus_fineweb_contexts"]) >= 1


def test_pareto_horizon_projector_monotonicity_on_cpu() -> None:
    """`project_width_context_900m_pareto_horizons` must produce monotone `(N, D, T)` trajectories."""
    rep = project_width_context_900m_pareto_horizons(device=torch.device("cpu"), benchmark_steps=1)
    assert len(rep["roofline_benchmarks"]) == 4
    by_tag = {row["config_tag"]: row for row in rep["pareto_trajectories"]}

    ce_100 = by_tag["6L_d384_T1024"]["horizons"]["100M"]["projected_shard0_ce"]
    ce_300 = by_tag["6L_d384_T1024"]["horizons"]["300M"]["projected_shard0_ce"]
    ce_900 = by_tag["6L_d384_T1024"]["horizons"]["900M"]["projected_shard0_ce"]
    assert ce_900 < ce_300 < ce_100

    assert (
        by_tag["6L_d512_T1024"]["horizons"]["300M"]["projected_shard0_ce"]
        < by_tag["6L_d384_T1024"]["horizons"]["300M"]["projected_shard0_ce"]
        < by_tag["6L_d256_T1024"]["horizons"]["300M"]["projected_shard0_ce"]
        < by_tag["6L_d256_T512"]["horizons"]["300M"]["projected_shard0_ce"]
    )
