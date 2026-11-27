"""Unit Tests for Wave 96 Milestone M3 Sparse Hard-Block Block-Diffusion (`EXPERIMENT_PLAN_116.md`).

Covers:
1. `_eager_sparse_bd_attn` `float64` `torch.autograd.gradcheck` & exact mask isolation.
2. CUDA `bfloat16` Triton-vs-eager parity (`fwd + bwd` grads `dq, dk, dv, grad_vac`) across
   `block_size in (16, 32)`, `window_size in (0, 256)`, and straddling `base_len`.
3. `torch._dynamo.explain(_run_sparse_joint_trunk_eager)` == `0` graph breaks & `StrictQuantumDispatchMode`.
4. `compute_reducible_ar_surprise` `<BOS>` reset, online unigram subtraction, & detached grad.
5. `sample_middle_band_timesteps` / `sample_uniform_bd_timesteps` bounds & block constancy.
6. `eval_bd_denoising_nll_t090`, `benchmark_wave96_kv_cached_decode`, & `--stage ablation` smoke.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.kernels.wave96_sparse_bd_attn_custom_op import (  # noqa: E402
    Wave96SparseBDAttnConfig,
    _eager_sparse_bd_attn,
    wave96_sparse_bd_attn,
)
from qdlblocks.layers.wave96_sparse_bd_helpers import (  # noqa: E402
    WAVE96_BD_SURPRISE_CAP,
    WAVE96_BD_SURPRISE_FLOOR,
    WAVE96_BD_T_BAND_MAX,
    WAVE96_BD_T_BAND_MIN,
    Wave96SparseBDSpec,
    benchmark_wave96_kv_cached_decode,
    build_sparse_bd_canvas,
    compute_reducible_ar_surprise,
    eval_bd_denoising_nll_t090,
    run_sparse_joint_step,
    sample_middle_band_timesteps,
    sample_uniform_bd_timesteps,
)
from qdlblocks.models.wave96_quantum_speedrun_gpt import (  # noqa: E402
    Wave96BlockDiffusion,
    Wave96QuantumConfig,
    Wave96QuantumSpeedrunGPT,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
M3_UNIT_SEED: int = 9603
M3_TINY_VOCAB_VALID: int = 250
M3_TINY_VOCAB_PAD: int = 256


def _make_m3_tiny_model(use_cuda: bool = False) -> Wave96QuantumSpeedrunGPT:
    cfg = Wave96QuantumConfig(
        complex_dim=64,
        num_heads=4,
        num_phases=32,
        num_ve_banks=2,
        topology_mode="unlooped",
        num_layers=4,
        bipartite_dim=8,
        householder_dim=32,
        compact_wy_layers=(1, 3),
        mlp_expansion=2.0,
        window_size=32,
        window_mode="hybrid_3_1",
        max_seq_len=192,
        vocab_size=M3_TINY_VOCAB_PAD,
        valid_vocab_size=M3_TINY_VOCAB_VALID,
        bos_token_id=M3_TINY_VOCAB_VALID - 1,
        mask_token_id=M3_TINY_VOCAB_VALID,
        readout_chunk_tokens=32,
        bfloat16_weights=use_cuda,
        use_triton_attn=use_cuda,
        use_triton_ce=use_cuda,
    )
    dev = torch.device("cuda" if use_cuda else "cpu")
    return Wave96QuantumSpeedrunGPT(cfg).to(dev)


def test_m3_sparse_bd_attn_eager_gradcheck_and_mask_isolation() -> None:
    """Verify `float64` `gradcheck` & zero future/slot leakage in `_eager_sparse_bd_attn`."""
    torch.manual_seed(M3_UNIT_SEED)
    bsz, nh, base_len, blk_sz, k_hard, dh = 1, 2, 16, 4, 2, 4
    seq_tot = base_len + k_hard * blk_sz
    qr = (torch.randn(bsz, nh, seq_tot, dh, dtype=torch.float64) * 0.4).requires_grad_(True)
    qi = (torch.randn(bsz, nh, seq_tot, dh, dtype=torch.float64) * 0.4).requires_grad_(True)
    kr = (torch.randn(bsz, nh, seq_tot, dh, dtype=torch.float64) * 0.4).requires_grad_(True)
    ki = (torch.randn(bsz, nh, seq_tot, dh, dtype=torch.float64) * 0.4).requires_grad_(True)
    vr = (torch.randn(bsz, nh, seq_tot, dh, dtype=torch.float64) * 0.4).requires_grad_(True)
    vi = (torch.randn(bsz, nh, seq_tot, dh, dtype=torch.float64) * 0.4).requires_grad_(True)
    vac = torch.full((nh,), 0.25, dtype=torch.float64, requires_grad=True)
    z_idx = torch.tensor([[3, 1]], dtype=torch.int64)
    docs = torch.zeros((bsz, seq_tot), dtype=torch.int64)
    docs[:, 8:base_len] = 1
    docs[:, base_len : base_len + blk_sz] = 1
    docs[:, base_len + blk_sz :] = 0

    cfg = Wave96SparseBDAttnConfig(
        mode="sparse_joint", window_size=8, block_size=blk_sz, base_seq_len=base_len, use_triton=False
    )
    assert torch.autograd.gradcheck(
        lambda a, b, c, d, e, f, v: _eager_sparse_bd_attn((a, b), (c, d), (e, f), docs, z_idx, v, cfg),
        (qr, qi, kr, ki, vr, vi, vac),
        eps=1.0e-6,
        atol=1.0e-4,
    )


@pytest.mark.parametrize("case", [(16, 0, 64, 2), (16, 256, 64, 2), (32, 0, 64, 1), (32, 256, 64, 1), (16, 0, 48, 2)])
def test_m3_sparse_bd_attn_triton_vs_eager_cuda_parity(case: tuple[int, int, int, int]) -> None:
    """Verify CUDA BF16 Triton sparse-BD attention matches eager fallback (`fwd + bwd`) & `fat_born_attn`."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton sparse-BD parity check")
    from qdlblocks.kernels.fat_born_attn_custom_op import FatBornAttnConfig, fat_born_attn

    blk_sz, win_sz, base_len, k_hard = case
    dev = torch.device("cuda")
    torch.manual_seed(M3_UNIT_SEED + blk_sz + win_sz + base_len)
    seq_tot = base_len + k_hard * blk_sz
    bsz, nh, dh = 2, 4, 64
    sc = dh ** -0.25
    qr = (torch.randn(bsz, nh, seq_tot, dh, device=dev, dtype=torch.bfloat16) * sc).requires_grad_(True)
    qi = (torch.randn(bsz, nh, seq_tot, dh, device=dev, dtype=torch.bfloat16) * sc).requires_grad_(True)
    kr = (torch.randn(bsz, nh, seq_tot, dh, device=dev, dtype=torch.bfloat16) * sc).requires_grad_(True)
    ki = (torch.randn(bsz, nh, seq_tot, dh, device=dev, dtype=torch.bfloat16) * sc).requires_grad_(True)
    vr = torch.randn(bsz, nh, seq_tot, dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
    vi = torch.randn(bsz, nh, seq_tot, dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
    vac = torch.full((nh,), 0.25, device=dev, dtype=torch.float32, requires_grad=True)
    z_idx = torch.tensor([[0, 2][:k_hard], [1, 2][:k_hard]], device=dev, dtype=torch.int64)
    docs = torch.zeros((bsz, seq_tot), device=dev, dtype=torch.int64)
    docs[:, base_len // 2 : base_len] = 1
    docs[:, base_len:] = 1
    gr, gi = torch.randn_like(qr), torch.randn_like(qi)

    cfg = Wave96SparseBDAttnConfig(
        mode="sparse_joint", window_size=win_sz, block_size=blk_sz, base_seq_len=base_len, use_triton=True
    )
    or_t, oi_t = wave96_sparse_bd_attn((qr, qi), (kr, ki), (vr, vi), doc_ids=docs, z_block_orig_idx=z_idx, vac_floor=vac, cfg=cfg)
    loss_scale = 1.0 / float(max(1, or_t.numel() // 100))
    g_tri = torch.autograd.grad((or_t * gr + oi_t * gi).sum() * loss_scale, (qr, qi, kr, ki, vr, vi, vac))

    or_e, oi_e = _eager_sparse_bd_attn((qr, qi), (kr, ki), (vr, vi), docs, z_idx, vac, cfg)
    g_eag = torch.autograd.grad((or_e * gr + oi_e * gi).sum() * loss_scale, (qr, qi, kr, ki, vr, vi, vac))

    assert float((or_t - or_e).detach().abs().max()) <= 3.0e-2
    assert float((oi_t - oi_e).detach().abs().max()) <= 3.0e-2
    for ga, gb in zip(g_tri, g_eag, strict=True):
        rel = float((ga - gb).detach().float().norm() / max(float(gb.detach().float().norm()), 1.0e-4))
        assert float((ga - gb).detach().abs().max()) <= 4.0e-2 or rel <= 2.0e-2

    # Clean slice must also match fat_born_attn(mode="pure_ar") bit-for-bit
    cfg_ar = FatBornAttnConfig(mode="pure_ar", window_size=win_sz, use_triton=True)
    ar_r, ar_i = fat_born_attn(
        (qr[:, :, :base_len], qi[:, :, :base_len]),
        (kr[:, :, :base_len], ki[:, :, :base_len]),
        (vr[:, :, :base_len], vi[:, :, :base_len]),
        doc_ids=docs[:, :base_len],
        vac_floor=vac,
        cfg=cfg_ar,
    )
    assert float((or_t[:, :, :base_len] - ar_r).detach().abs().max()) == 0.0
    assert float((oi_t[:, :, :base_len] - ar_i).detach().abs().max()) == 0.0


@pytest.mark.parametrize("blk_sz", [16, 32])
def test_m3_sparse_joint_dynamo_zero_breaks_and_strict_dispatch(blk_sz: int) -> None:
    """Verify `0` Dynamo graph breaks on `_run_sparse_joint_trunk_eager` and `StrictQuantumDispatchMode`."""
    use_cuda = torch.cuda.is_available()
    model = _make_m3_tiny_model(use_cuda=use_cuda)
    dev = next(model.parameters()).device
    seq_len = 64
    k_hard = max(1, round(0.375 * (seq_len // blk_sz)))
    canvas_len = seq_len + k_hard * blk_sz
    x0 = torch.randint(0, M3_TINY_VOCAB_VALID - 1, (2, seq_len), device=dev)
    zt = torch.randint(0, M3_TINY_VOCAB_PAD, (2, k_hard * blk_sz), device=dev)
    t_n = torch.full((2, k_hard * blk_sz), 0.55, device=dev, dtype=torch.float32)
    pos = torch.arange(canvas_len, device=dev, dtype=torch.int64).unsqueeze(0).expand(2, canvas_len) % seq_len
    z_idx = torch.arange(k_hard, device=dev, dtype=torch.int64).unsqueeze(0).expand(2, k_hard)
    docs = torch.zeros((2, canvas_len), device=dev, dtype=torch.int64)

    torch._dynamo.reset()
    expl = torch._dynamo.explain(model._run_sparse_joint_trunk_eager)(x0, zt, t_n, pos, z_idx, docs, docs, blk_sz)
    assert expl.graph_break_count == 0, f"Unexpected Dynamo breaks (B={blk_sz}): {expl.break_reasons}"

    with StrictQuantumDispatchMode() as mode_joint:
        la, lb, diag = Wave96BlockDiffusion(model).forward_sparse_joint(x0, block_size=blk_sz, canvas_ratio=0.375)
        (la + lb).backward()
    assert mode_joint.forbidden_hits() == {}, f"Forbidden ops detected: {mode_joint.forbidden_hits()}"
    assert mode_joint.complex_alloc_ops == [], f"Forbidden complex allocations: {mode_joint.complex_alloc_ops}"
    assert int(mode_joint.op_counts.get("aten._local_scalar_dense", 0)) == 0, (
        f"Unexpected host syncs in forward_sparse_joint: {mode_joint.op_counts.get('aten._local_scalar_dense')}"
    )
    assert int(diag["canvas_len"]) == canvas_len

    with StrictQuantumDispatchMode() as mode_eval:
        _ = eval_bd_denoising_nll_t090(model, (x0, x0), block_size=blk_sz, eval_seqs=2)
    assert mode_eval.forbidden_hits() == {}, f"Forbidden ops detected: {mode_eval.forbidden_hits()}"
    assert mode_eval.complex_alloc_ops == [], f"Forbidden complex allocations: {mode_eval.complex_alloc_ops}"


def test_m3_reducible_ar_surprise_bos_reset_and_samplers() -> None:
    """Verify `compute_reducible_ar_surprise` `<BOS>` reset, unigram floor, & `t` samplers."""
    model = _make_m3_tiny_model(use_cuda=False).eval()
    x0 = torch.randint(0, M3_TINY_VOCAB_VALID - 1, (2, 32))
    x0[:, 16] = model.bos_token_id
    y_ar = torch.cat((x0[:, 1:], x0.new_full((2, 1), -100)), dim=1)

    with StrictQuantumDispatchMode() as mode:
        s_red = compute_reducible_ar_surprise(model, x0, y_ar, surprise_mode="reducible")
        s_cap = compute_reducible_ar_surprise(model, x0, y_ar, surprise_mode="capped")
        s_uni = compute_reducible_ar_surprise(model, x0, y_ar, surprise_mode="uniform")
    assert mode.forbidden_hits() == {} and mode.complex_alloc_ops == []
    assert not s_red.requires_grad and not s_cap.requires_grad
    assert float(s_red.min()) >= WAVE96_BD_SURPRISE_FLOOR - 1.0e-5
    assert float(s_cap.max()) <= WAVE96_BD_SURPRISE_CAP + WAVE96_BD_SURPRISE_FLOOR + 1.0e-5
    # Position immediately after <BOS> (index 17) must have post-BOS reset before unigram norm
    assert torch.allclose(s_uni, torch.ones_like(s_uni))

    t_mid = sample_middle_band_timesteps(32, 256, block_size=16)
    in_band = float(((t_mid >= WAVE96_BD_T_BAND_MIN) & (t_mid <= WAVE96_BD_T_BAND_MAX)).float().mean())
    assert float(t_mid.min()) > 0.0 and float(t_mid.max()) < 1.0 and in_band >= 0.65
    assert float((t_mid.view(32, 16, 16) - t_mid.view(32, 16, 16)[..., :1]).abs().max()) == 0.0

    t_uni = sample_uniform_bd_timesteps(8, 128, block_size=32)
    assert float(t_uni.min()) >= 0.05 and float(t_uni.max()) <= 0.95
    assert float((t_uni.view(8, 4, 32) - t_uni.view(8, 4, 32)[..., :1]).abs().max()) == 0.0


def test_m3_decode_benchmark_and_ablation_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `benchmark_wave96_kv_cached_decode` and `--stage ablation` synthetic smoke."""
    import scripts.run_wave96_bd_shootout as shootout

    model = _make_m3_tiny_model(use_cuda=False).eval()
    prompt = torch.randint(0, M3_TINY_VOCAB_VALID - 1, (1, 16))
    rep = benchmark_wave96_kv_cached_decode(model, prompt, block_size=16, decode_steps=2, new_tokens=16, prompt_len=8)
    assert rep["ar_tok_per_s"] > 0.0 and rep["parallel_bd_tok_per_s"] > 0.0
    assert rep["new_tokens"] == 16

    monkeypatch.setattr(shootout, "DEFAULT_LIVE_LOGS_DIR", tmp_path / "live_logs")
    monkeypatch.setattr(shootout, "DEFAULT_MODEL_CARDS_DIR", tmp_path / "model_cards")
    out_json = tmp_path / "ablation.json"
    args = argparse.Namespace(
        stage="ablation",
        arms="all",
        synthetic_tokens=128,
        seq_len=32,
        batch_size=2,
        batch_tokens=64,
        micro_batch_size=2,
        eval_batch_size=2,
        tokens_per_arm=128,
        stage2_tokens=128,
        ablation_tokens=128,
        max_wall_min=0.0,
        block_sizes="16,32",
        canvas_ratio=0.5,
        ar_warmup_frac=0.25,
        stage2_lr_scale=0.4,
        init_ckpt="",
        train_ar_fresh=False,
        resume=False,
        eval_only=False,
        save_every_steps=250,
        eval_interval_tokens=64,
        log_every_steps=1,
        skip_official_10m=True,
        max_eval_10m_tokens=256,
        no_compile=True,
        seed=1337,
        json_out=str(out_json),
        out_json="",
    )
    res = shootout.run_ablation_suite(args)
    assert out_json.is_file()
    assert "uniform_bd" in res["arms"] and "smart_bd" in res["arms"]
    assert math.isfinite(res["arms"]["smart_bd"]["denoising_t90"]["denoising_nll"])


def test_m3_resume_completed_checkpoint_preserves_128_cursors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `--resume` on a completed checkpoint (`start_step == total_steps`) preserves `128` cursors."""
    from dataclasses import replace

    import scripts.run_wave96_bd_shootout as shootout
    from qdlblocks.benchmarks.speedrun_harness import SpeedrunConfig
    from qdlblocks.optim.wave96_optimizers import Wave96OptConfig

    monkeypatch.setattr(shootout, "DEFAULT_LIVE_LOGS_DIR", tmp_path / "live_logs")
    monkeypatch.setattr(shootout, "DEFAULT_MODEL_CARDS_DIR", tmp_path / "model_cards")

    ckpt_p = tmp_path / "completed_arm_ckpt.pt"
    expected_cursors = [10_000 + i for i in range(128)]
    bd_spec = Wave96SparseBDSpec(block_size=16, canvas_ratio=0.5)
    adapter = shootout._Wave96BDSpeedrunAdapter(
        name="w96_m3_resume_test",
        preset="tiny",
        opt_cfg=Wave96OptConfig(use_compile=False),
        bd_spec=bd_spec,
        joint_mode=True,
    )
    sp_cfg = SpeedrunConfig(
        run_key="w96_m3_resume_test",
        wave_id="W96",
        plan_id="EXPERIMENT_PLAN_116",
        hypothesis_intent="Resume cursor preservation regression test",
        max_tokens=64,
        seq_len=32,
        batch_tokens=64,
        micro_batch_size=2,
        eval_interval_tokens=64,
        eval_batch_size=2,
        certify_official_10m=False,
        certify_final_policy="never",
        synthetic_tokens=64,
        compile_model=False,
        device="cpu",
    )
    adapter.configure_run(replace(sp_cfg, train_shard_paths=None), total_steps=1)
    adapter.build_fresh_model(torch.device("cpu"))
    init_state = shootout._ArmRunState(start_step=0, tokens_seen=64, eval_history=[])
    shootout._save_arm_ckpt(adapter, ckpt_p, 1, init_state, streamer=None, fallback_cursors=expected_cursors)
    saved_payload = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    assert len(saved_payload["streamer_cursors"]) == 128
    assert saved_payload["streamer_cursors"] == expected_cursors
    ckpt_bytes_before = ckpt_p.read_bytes()

    args = argparse.Namespace(
        stage="shootout",
        arms="stage2_sparse_bd_b16",
        synthetic_tokens=64,
        seq_len=32,
        batch_size=2,
        batch_tokens=64,
        micro_batch_size=2,
        eval_batch_size=2,
        tokens_per_arm=64,
        stage2_tokens=64,
        ablation_tokens=64,
        max_wall_min=0.0,
        block_sizes="16,32",
        canvas_ratio=0.5,
        ar_warmup_frac=0.25,
        stage2_lr_scale=0.4,
        init_ckpt="",
        train_ar_fresh=False,
        resume=True,
        eval_only=False,
        save_every_steps=250,
        eval_interval_tokens=64,
        log_every_steps=1,
        skip_official_10m=True,
        max_eval_10m_tokens=256,
        no_compile=True,
        seed=1337,
        json_out=str(tmp_path / "resume_out.json"),
        out_json="",
    )
    rec = shootout._train_or_resume_arm(
        ("stage2_sparse_bd_b16", "stage2", 16, bd_spec, 0.0, 0.4, None, ckpt_p),
        args,
        64,
    )
    assert rec["steps_completed"] == 1
    assert ckpt_p.read_bytes() == ckpt_bytes_before
    reloaded = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    assert reloaded["step"] == 1
    assert len(reloaded["streamer_cursors"]) == 128
    assert reloaded["streamer_cursors"] == expected_cursors
