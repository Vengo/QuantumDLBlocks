"""Black-box acceptance and unit tests for Wave 110/111 diagnostics, schema loaders, and EMA."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import shlex
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
from qdlblocks.models.wave110_cuda_quantum_gpt import (
    Wave110CudaModelConfig,
    Wave110CudaQuantumGPT,
    Wave110CudaReadoutConfig,
    init_wave110_cuda_model,
)
from qdlblocks.optim.wave110_cuda_riemannian_muon import Wave110CudaAsyncManifoldEma
from scripts.diagnose_wave110_loss_surface import (
    FD_HVP_EPS0,
    W111_DIAG_NORM_FLOOR,
    W111_DIAG_PARAM_GROUPS,
    DiagnosticConfig,
    LoaderSpec,
    _snapshot_params_cpu,
    build_filter_normalized_gaussian_dir,
    build_parameter_groups,
    central_fd_hvp_cpu,
    collect_structural_telemetry,
    compliance_g4_probe,
    compute_1d_loss_slices,
    compute_first_order_diagnostics,
    compute_group_perturbation_sensitivity,
    compute_safe_param_scale,
    compute_second_order_diagnostics,
    filter_normalize_direction_tensor,
    load_quantum_checkpoint_for_cuda,
)
from scripts.eval_wave110_cuda import (
    CudaEvalConfig,
    _eval_batch_ce_and_top1,
    compute_wave110_param_counts,
    evaluate_single_checkpoint,
)
from scripts.run_wave110_cuda_scaling import (
    _format_milestone_tag as _cuda_format_milestone_tag,
    _parse_token_milestones as _cuda_parse_token_milestones,
)
from scripts import run_wave110_v6e1_ablations as _w110_jax_runner
from scripts.run_wave110_v6e1_ablations import (
    _format_milestone_tag as _jax_format_milestone_tag,
    _parse_token_milestones as _jax_parse_token_milestones,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
TINY_D_C: int = 128
TINY_N_HEADS: int = 2
TINY_NUM_LAYERS: int = 2
TINY_VOCAB_SIZE: int = 128
TINY_VOCAB_PAD: int = 128
TINY_HEAD_VOCAB: int = 64
TINY_NUM_CLUSTERS: int = 4
TINY_CLUSTER_CAP: int = 16
TINY_SEQ_LEN: int = 16
TINY_BATCH_SIZE: int = 2
QUAD_HVP_RTOL: float = 5.0e-3
QUAD_HVP_ATOL: float = 5.0e-3
QUAD_HVP_COS_MIN: float = 0.9999
MODEL_HVP_COS_MIN: float = 0.99
FILTER_NORM_ATOL: float = 1.0e-5


def _make_tiny_cfg(
    *,
    skip_mode: str = "su2_cayley",
    mtp_weight: float = 0.20,
    window_size: int = 16,
    window_pattern: str = "3:1",
    attn_mode: str = "p2_p4",
    rope_base: float = 4096.0,
    coinc_fine_max: float = 4.0,
) -> Wave110CudaModelConfig:
    return Wave110CudaModelConfig(
        d_c=TINY_D_C,
        n_heads=TINY_N_HEADS,
        num_layers=TINY_NUM_LAYERS,
        mlp_expansion=2.0,
        max_seq_len=32,
        bipartite_mat_dim=0,
        ve_num_phases=16,
        num_ve_banks=1,
        bos_token_id=TINY_VOCAB_SIZE - 1,
        bfloat16_weights=False,
        resid_scale=1.0 / math.sqrt(float(TINY_NUM_LAYERS)),
        rope_base=rope_base,
        window_size=window_size,
        window_pattern=window_pattern,
        attn_mode=attn_mode,
        gamma_raw_init=0.10,
        skip_mode=skip_mode,
        mtp_weight=mtp_weight,
        use_triton_attn=False,
        readout_cfg=Wave110CudaReadoutConfig(
            d_model_ri=2 * TINY_D_C,
            vocab_size=TINY_VOCAB_SIZE,
            vocab_pad=TINY_VOCAB_PAD,
            chunk_tokens=32,
            head_vocab=TINY_HEAD_VOCAB,
            num_clusters=TINY_NUM_CLUSTERS,
            cluster_cap=TINY_CLUSTER_CAP,
            tail_dim=TINY_D_C,
            bucket_tok_cap=32,
            coinc_fine_max=coinc_fine_max,
        ),
    )


def _make_tiny_model(
    *,
    skip_mode: str = "su2_cayley",
    mtp_weight: float = 0.20,
    attn_mode: str = "p2_p4",
    seed: int = 1110,
) -> Wave110CudaQuantumGPT:
    cfg = _make_tiny_cfg(skip_mode=skip_mode, mtp_weight=mtp_weight, attn_mode=attn_mode)
    model = init_wave110_cuda_model(cfg, seed=seed, device="cpu")
    with torch.no_grad():
        gen = torch.Generator(device="cpu").manual_seed(seed + 17)
        for blk in model.blocks.values():
            blk.out_proj.weight_re.copy_(torch.randn(blk.out_proj.weight_re.shape, generator=gen) * 0.05)
            blk.out_proj.weight_im.copy_(torch.randn(blk.out_proj.weight_im.shape, generator=gen) * 0.05)
            blk.mlp.w_down_re.copy_(torch.randn(blk.mlp.w_down_re.shape, generator=gen) * 0.05)
            blk.mlp.w_down_im.copy_(torch.randn(blk.mlp.w_down_im.shape, generator=gen) * 0.05)
    return model


def _make_synthetic_batches(n_batches: int = 2, seed: int = 2026) -> list[tuple[Tensor, Tensor]]:
    rng = np.random.default_rng(seed)
    batches: list[tuple[Tensor, Tensor]] = []
    for _ in range(n_batches):
        xb = torch.from_numpy(rng.integers(0, TINY_VOCAB_SIZE, size=(TINY_BATCH_SIZE, TINY_SEQ_LEN), dtype=np.int64))
        yb = torch.from_numpy(rng.integers(0, TINY_VOCAB_SIZE, size=(TINY_BATCH_SIZE, TINY_SEQ_LEN), dtype=np.int64))
        xb[:, 0] = TINY_VOCAB_SIZE - 1
        batches.append((xb, yb))
    return batches


def _build_readout_cfg_dict(coinc_fine_max: float) -> dict[str, Any]:
    return {
        "readout_mode": "a2_s2",
        "d_model_ri": 2 * TINY_D_C,
        "vocab_size": TINY_VOCAB_SIZE,
        "vocab_pad": TINY_VOCAB_PAD,
        "chunk_tokens": 32,
        "head_vocab": TINY_HEAD_VOCAB,
        "num_clusters": TINY_NUM_CLUSTERS,
        "cluster_cap": TINY_CLUSTER_CAP,
        "tail_dim": TINY_D_C,
        "bucket_tok_cap": 32,
        "coinc_max": 12.0,
        "coinc_fine_max": coinc_fine_max,
        "beta_max": 100.0,
        "beta_floor_ratio": 0.125,
        "beta_slope": 0.5,
    }


def _cpu_loader_spec(final_w109_override: bool | None = None) -> LoaderSpec:
    return LoaderSpec(
        device="cpu",
        bfloat16_weights=False,
        use_triton_attn=False,
        grad_checkpoint_blocks=False,
        final_w109_override=final_w109_override,
    )


class _QuadraticProbeModule(nn.Module):
    """Exact symmetric quadratic `0.5 * theta^T A theta + b^T theta` for FD-HVP verification."""

    def __init__(self, mat_a: Tensor, vec_b: Tensor, init_w: Tensor) -> None:
        super().__init__()
        self.register_buffer("mat_a", mat_a)
        self.register_buffer("vec_b", vec_b)
        self.w = nn.Parameter(init_w.clone())

    def forward_loss(self, xb: Tensor, yb: Tensor, eval_mode: bool = True) -> Tensor:
        _ = (xb, yb, eval_mode)
        return 0.5 * torch.dot(self.w, self.mat_a @ self.w) + torch.dot(self.vec_b, self.w)


def test_unified_loader_wave106_schema_with_aux_slot_to_tok(tmp_path: Path) -> None:
    """Verify `wave106_a2_s2` flat schema + extra `(32, 1344)` `aux_slot_to_tok` loads strictly."""
    src_model = _make_tiny_model(skip_mode="additive", mtp_weight=0.0, attn_mode="p2", seed=106)
    sd = src_model.export_compatible_state_dict(strip_mtp=False)
    sd["readout.aux_slot_to_tok"] = torch.zeros((32, 1344), dtype=torch.int32)
    cfg_w106: dict[str, Any] = {
        "d_c": TINY_D_C,
        "n_heads": TINY_N_HEADS,
        "num_layers": TINY_NUM_LAYERS,
        "mlp_expansion": 2.0,
        "max_seq_len": 32,
        "bipartite_mat_dim": 0,
        "ve_num_phases": 16,
        "num_ve_banks": 1,
        "bos_token_id": TINY_VOCAB_SIZE - 1,
        "resid_scale": 1.0 / math.sqrt(float(TINY_NUM_LAYERS)),
        "attn_cfg": {"window_size": 128},
        "readout_cfg": _build_readout_cfg_dict(24.0),
    }
    ckpt_p = tmp_path / "w106_ckpt.pt"
    torch.save({"arch": "wave106_a2_s2", "cfg": cfg_w106, "state_dict": sd}, ckpt_p)

    loaded, meta = load_quantum_checkpoint_for_cuda(ckpt_p, _cpu_loader_spec())
    assert meta["arch"] == "wave106_a2_s2"
    assert meta["attn_mode"] == "p2"
    assert meta["skip_mode"] == "additive"
    assert meta["rope_base"] == pytest.approx(1024.0)
    assert meta["window_size"] == 128
    assert meta["window_pattern"] == "3:1"
    assert meta["coinc_fine_max"] == pytest.approx(24.0)
    assert meta["mtp_weight_loaded"] == pytest.approx(0.0)
    assert loaded.mtp_unitary is None

    xb, yb = _make_synthetic_batches(1, seed=106)[0]
    ref_cfg = _make_tiny_cfg(
        skip_mode="additive",
        mtp_weight=0.0,
        window_size=128,
        window_pattern="3:1",
        attn_mode="p2",
        rope_base=1024.0,
        coinc_fine_max=24.0,
    )
    ref_model = Wave110CudaQuantumGPT(ref_cfg)
    ref_model.load_flat_jax_state_dict_(sd, strict=True)
    loss_ref = float(ref_model.forward_loss(xb, yb, eval_mode=True).item())
    loss_loaded = float(loaded.forward_loss(xb, yb, eval_mode=True).item())
    assert abs(loss_ref - loss_loaded) <= 1.0e-6


def test_unified_loader_wave109_final_vs_nonfinal_override(tmp_path: Path) -> None:
    """Verify `wave109_a2_s2` applies `512 / 1:1` on `*final*` filenames and preserves non-final window."""
    src_model = _make_tiny_model(skip_mode="additive", mtp_weight=0.0, attn_mode="p2_p4", seed=109)
    sd = src_model.export_compatible_state_dict(strip_mtp=False)
    cfg_w109: dict[str, Any] = {
        "d_c": TINY_D_C,
        "n_heads": TINY_N_HEADS,
        "num_layers": TINY_NUM_LAYERS,
        "mlp_expansion": 2.0,
        "max_seq_len": 32,
        "bipartite_mat_dim": 0,
        "ve_num_phases": 16,
        "num_ve_banks": 1,
        "bos_token_id": TINY_VOCAB_SIZE - 1,
        "resid_scale": 1.0 / math.sqrt(float(TINY_NUM_LAYERS)),
        "rope_base": 4096.0,
        "window_pattern": "3:1",
        "gamma_raw_init": 0.10,
        "attn_cfg": {"window_size": 128, "attn_mode": "p2_p4"},
        "readout_cfg": _build_readout_cfg_dict(24.0),
    }
    final_p = tmp_path / "w109_track_a_ema_final.pt"
    mid_p = tmp_path / "w109_track_a_step1000.pt"
    torch.save({"arch": "wave109_a2_s2", "cfg": cfg_w109, "state_dict": sd}, final_p)
    torch.save({"arch": "wave109_a2_s2", "cfg": cfg_w109, "state_dict": sd}, mid_p)

    m_fin, meta_fin = load_quantum_checkpoint_for_cuda(final_p, _cpu_loader_spec())
    assert meta_fin["window_size"] == 512
    assert meta_fin["window_pattern"] == "1:1"
    assert meta_fin["rope_base"] == pytest.approx(4096.0)
    assert m_fin.cfg.window_size == 512 and m_fin.cfg.window_pattern == "1:1"

    m_mid, meta_mid = load_quantum_checkpoint_for_cuda(mid_p, _cpu_loader_spec())
    assert meta_mid["window_size"] == 128
    assert meta_mid["window_pattern"] == "3:1"
    assert m_mid.cfg.window_size == 128 and m_mid.cfg.window_pattern == "3:1"

    _, meta_no_ov = load_quantum_checkpoint_for_cuda(final_p, _cpu_loader_spec(final_w109_override=False))
    assert meta_no_ov["window_size"] == 128
    assert meta_no_ov["window_pattern"] == "3:1"


def test_unified_loader_wave110_nested_stripped_mtp_and_cuda_schemas(tmp_path: Path) -> None:
    """Verify nested `wave110_su2_cayley` stripped-MTP guard and flat `wave110_cuda_a2_s2` loading."""
    src_su2 = _make_tiny_model(skip_mode="su2_cayley", mtp_weight=0.20, attn_mode="p2_p4", seed=110)
    sd_stripped = src_su2.export_compatible_state_dict(strip_mtp=True)
    assert "mtp_unitary.weight_re" not in sd_stripped

    nested_cfg: dict[str, Any] = {
        "base": {
            "d_c": TINY_D_C,
            "n_heads": TINY_N_HEADS,
            "num_layers": TINY_NUM_LAYERS,
            "mlp_expansion": 2.0,
            "max_seq_len": 32,
            "bipartite_mat_dim": 0,
            "ve_num_phases": 16,
            "num_ve_banks": 1,
            "bos_token_id": TINY_VOCAB_SIZE - 1,
            "resid_scale": 1.0 / math.sqrt(float(TINY_NUM_LAYERS)),
            "rope_base": 4096.0,
            "window_pattern": "1:1",
            "gamma_raw_init": 0.10,
            "attn_cfg": {"window_size": 512, "attn_mode": "p2_p4"},
            "readout_cfg": _build_readout_cfg_dict(24.0),
        },
        "skip_mode": "su2_cayley",
        "mtp_weight": 0.20,
        "emeans_refresh_tau": 0.50,
    }
    w110_p = tmp_path / "w110_m1_ema_final.pt"
    torch.save({"arch": "wave110_su2_cayley", "cfg": nested_cfg, "state_dict": sd_stripped}, w110_p)

    m_w110, meta_w110 = load_quantum_checkpoint_for_cuda(w110_p, _cpu_loader_spec())
    assert meta_w110["skip_mode"] == "su2_cayley"
    assert meta_w110["window_size"] == 512
    assert meta_w110["window_pattern"] == "1:1"
    assert meta_w110["coinc_fine_max"] == pytest.approx(24.0)
    assert meta_w110["has_mtp_weights"] is False
    assert meta_w110["mtp_weight_raw"] == pytest.approx(0.20)
    assert meta_w110["mtp_weight_loaded"] == pytest.approx(0.0)
    assert m_w110.mtp_unitary is None

    xb, yb = _make_synthetic_batches(1, seed=110)[0]
    ref_w110 = Wave110CudaQuantumGPT(
        _make_tiny_cfg(
            skip_mode="su2_cayley",
            mtp_weight=0.0,
            window_size=512,
            window_pattern="1:1",
            attn_mode="p2_p4",
            rope_base=4096.0,
            coinc_fine_max=24.0,
        )
    )
    ref_w110.load_flat_jax_state_dict_(sd_stripped, strict=True)
    loss_ref_eval = float(ref_w110.forward_loss(xb, yb, eval_mode=True).item())
    loss_w110_eval = float(m_w110.forward_loss(xb, yb, eval_mode=True).item())
    assert abs(loss_ref_eval - loss_w110_eval) <= 1.0e-6

    # Flat CUDA schema (`wave110_cuda_a2_s2`, `coinc_fine_max=4.0`)
    sd_full = src_su2.export_compatible_state_dict(strip_mtp=False)
    cuda_cfg = asdict(src_su2.cfg)
    cuda_p = tmp_path / "w110_cuda_ckpt.pt"
    torch.save(
        {
            "arch": "wave110_cuda_a2_s2",
            "cfg": cuda_cfg,
            "state_dict": sd_full,
            "step": 42,
            "tokens_seen": 688_128,
            "rep64k_ce": 3.512,
        },
        cuda_p,
    )
    m_cuda, meta_cuda = load_quantum_checkpoint_for_cuda(cuda_p, _cpu_loader_spec())
    assert meta_cuda["coinc_fine_max"] == pytest.approx(4.0)
    assert meta_cuda["has_mtp_weights"] is True
    assert meta_cuda["mtp_weight_loaded"] == pytest.approx(0.20)
    assert meta_cuda["step"] == 42
    assert meta_cuda["tokens_seen"] == 688_128
    assert meta_cuda["rep64k_ce"] == pytest.approx(3.512)
    assert m_cuda.mtp_unitary is not None
    loss_cuda_train = float(m_cuda.forward_loss(xb, yb, eval_mode=False).item())
    loss_src_train = float(src_su2.forward_loss(xb, yb, eval_mode=False).item())
    assert abs(loss_cuda_train - loss_src_train) <= 1.0e-6


def test_central_fd_hvp_exact_quadratic_and_model_zero_drift() -> None:
    """Verify `central_fd_hvp_cpu` against an analytical quadratic Hessian and synthetic model FD."""
    gen = torch.Generator(device="cpu").manual_seed(314)
    dim = 16
    raw_m = torch.randn((dim, dim), generator=gen, dtype=torch.float32)
    mat_a = (raw_m.T @ raw_m) / float(dim) + 0.5 * torch.eye(dim, dtype=torch.float32)
    vec_b = torch.randn((dim,), generator=gen, dtype=torch.float32)
    init_w = torch.randn((dim,), generator=gen, dtype=torch.float32)
    q_mod = _QuadraticProbeModule(mat_a, vec_b, init_w)

    q_items = [(n, p) for n, p in q_mod.named_parameters() if p.requires_grad]
    q_base = _snapshot_params_cpu(q_items)
    v_probe = [torch.randn((dim,), generator=gen, dtype=torch.float32)]
    dummy_batches = [(torch.zeros((1, 2), dtype=torch.long), torch.zeros((1, 2), dtype=torch.long))]

    hv_fd = central_fd_hvp_cpu(q_mod, q_items, q_base, v_probe, dummy_batches)
    hv_exact = mat_a @ v_probe[0]
    assert torch.allclose(hv_fd[0], hv_exact, rtol=QUAD_HVP_RTOL, atol=QUAD_HVP_ATOL)
    q_cos = float(torch.dot(hv_fd[0], hv_exact).item()) / (
        float(hv_fd[0].norm().item()) * float(hv_exact.norm().item())
    )
    assert q_cos >= QUAD_HVP_COS_MIN
    assert float((q_mod.w.detach().cpu() - q_base[0]).abs().max().item()) == 0.0

    # Synthetic Wave110CudaQuantumGPT CPU FD-HVP consistency & zero drift check
    model = _make_tiny_model(skip_mode="su2_cayley", mtp_weight=0.0, seed=1111)
    items, group_idx, block_idx = build_parameter_groups(model)
    base_cpu = _snapshot_params_cpu(items)
    batches = _make_synthetic_batches(2, seed=222)
    v_cpu = [torch.randn(t.shape, generator=gen, dtype=torch.float32) for t in base_cpu]

    hv_model = central_fd_hvp_cpu(model, items, base_cpu, v_cpu, batches)
    for (_, p), p0 in zip(items, base_cpu):
        assert float((p.detach().cpu() - p0).abs().max().item()) == 0.0

    # Independent manual central-difference check using exact eps formula
    theta_norm = math.sqrt(sum(float((t.double() * t.double()).sum().item()) for t in base_cpu))
    v_norm = math.sqrt(sum(float((t.double() * t.double()).sum().item()) for t in v_cpu))
    eps_check = min(FD_HVP_EPS0 * max(1.0, theta_norm) / max(v_norm, 1.0e-12), 1.0e-3 / max(max(float(t.abs().max().item()) for t in v_cpu), 1.0e-12))

    grads_pos = [torch.zeros_like(t) for t in base_cpu]
    grads_neg = [torch.zeros_like(t) for t in base_cpu]
    for sign, acc in ((1.0, grads_pos), (-1.0, grads_neg)):
        with torch.no_grad():
            for (_, p), p0, vp in zip(items, base_cpu, v_cpu):
                p.data.copy_(p0 + sign * eps_check * vp)
        for xb, yb in batches:
            for _, p in items:
                p.grad = None
            (model.forward_loss(xb, yb, eval_mode=True) * 0.5).backward()
            for idx_p, (_, p) in enumerate(items):
                if p.grad is not None:
                    acc[idx_p].add_(p.grad.detach().float().cpu())
    with torch.no_grad():
        for (_, p), p0 in zip(items, base_cpu):
            p.data.copy_(p0)
            p.grad = None

    hv_manual = [(gp - gn) / (2.0 * eps_check) for gp, gn in zip(grads_pos, grads_neg)]
    dot_m = sum(float((a.double() * b.double()).sum().item()) for a, b in zip(hv_model, hv_manual))
    nrm_a = math.sqrt(sum(float((a.double() * a.double()).sum().item()) for a in hv_model))
    nrm_b = math.sqrt(sum(float((b.double() * b.double()).sum().item()) for b in hv_manual))
    assert (dot_m / max(nrm_a * nrm_b, 1.0e-12)) >= MODEL_HVP_COS_MIN

    # Second-order Hutchinson trace & power iteration lambda_max convergence
    diag_cfg = DiagnosticConfig(
        grad_batches=2,
        hvp_batches=1,
        hutchinson_probes=3,
        power_iters=4,
        slice_points=5,
        slice_max_alpha=0.1,
        noise_sigmas=(0.01, 0.02),
        seed=99,
    )
    first_out, g_bar = compute_first_order_diagnostics(model, items, base_cpu, batches, (group_idx, block_idx))
    assert math.isfinite(first_out["mean_probe_ce"])
    sec_out, v_max = compute_second_order_diagnostics(
        model, items, base_cpu, (batches[:1], g_bar, diag_cfg), (group_idx, block_idx)
    )
    g2 = sec_out["global"]
    assert math.isfinite(g2["hutchinson_trace"])
    assert g2["lambda_max"] > 0.0
    assert len(g2["lambda_max_history"]) == 4
    assert all(math.isfinite(v) for v in g2["lambda_max_history"])
    assert 0.0 <= g2["cos_vmax_gbar"] <= 1.0

    # End-to-end 1D slices, group perturbation, and structural telemetry on CPU
    rand_dir = build_filter_normalized_gaussian_dir(base_cpu, diag_cfg.seed)
    slices = compute_1d_loss_slices(
        model, items, base_cpu, {"v_max": v_max, "random_filter_norm": rand_dir}, (batches, diag_cfg)
    )
    assert len(slices["alphas"]) == 5
    assert len(slices["curves"]["random_filter_norm"]) == 5
    perturb = compute_group_perturbation_sensitivity(model, items, base_cpu, group_idx, (batches, diag_cfg))
    assert all(math.isfinite(v) for grp_m in perturb["groups"].values() for v in grp_m.values())
    struct = collect_structural_telemetry(model)
    assert struct["skip_mode"] == "su2_cayley" and len(struct["su2_skip_telemetry"]) == 1


def test_filter_normalization_0d_to_3d_and_safe_scalar_scale() -> None:
    """Verify `filter_normalize_direction_tensor` (0D–3D) & `compute_safe_param_scale` (`unbiased=False`)."""
    gen = torch.Generator(device="cpu").manual_seed(404)

    # 0-D non-zero & zero-init scalars
    w0_nz = torch.tensor(-2.5, dtype=torch.float32)
    d0 = torch.tensor(0.75, dtype=torch.float32)
    out0_nz = filter_normalize_direction_tensor(w0_nz, d0)
    assert torch.isfinite(out0_nz)
    assert abs(float(out0_nz.item()) - 0.75 * 2.5) <= FILTER_NORM_ATOL

    w0_z = torch.tensor(0.0, dtype=torch.float32)
    out0_z = filter_normalize_direction_tensor(w0_z, d0)
    assert torch.isfinite(out0_z)
    assert abs(float(out0_z.item()) - 0.75 * W111_DIAG_NORM_FLOOR) <= FILTER_NORM_ATOL

    # 1-D non-zero & zero-init vectors
    w1_z = torch.zeros((16,), dtype=torch.float32)
    d1 = torch.randn((16,), generator=gen, dtype=torch.float32)
    out1_z = filter_normalize_direction_tensor(w1_z, d1)
    assert torch.isfinite(out1_z).all()
    expected_nrm_1d = W111_DIAG_NORM_FLOOR * math.sqrt(16.0)
    assert abs(float(out1_z.square().sum().sqrt().item()) - expected_nrm_1d) <= FILTER_NORM_ATOL

    # 2-D matrix with a zero row
    w2 = torch.randn((4, 8), generator=gen, dtype=torch.float32)
    w2[2].zero_()
    d2 = torch.randn((4, 8), generator=gen, dtype=torch.float32)
    out2 = filter_normalize_direction_tensor(w2, d2)
    assert torch.isfinite(out2).all()
    for r_i in range(4):
        row_tgt = max(float(w2[r_i].square().sum().sqrt().item()), W111_DIAG_NORM_FLOOR * math.sqrt(8.0))
        assert abs(float(out2[r_i].square().sum().sqrt().item()) - row_tgt) <= FILTER_NORM_ATOL

    # 3-D tensor with a zero fiber
    w3 = torch.randn((3, 5, 6), generator=gen, dtype=torch.float32)
    w3[1, 3, :].zero_()
    d3 = torch.randn((3, 5, 6), generator=gen, dtype=torch.float32)
    out3 = filter_normalize_direction_tensor(w3, d3)
    assert torch.isfinite(out3).all()
    for i0 in range(3):
        for i1 in range(5):
            sl_tgt = max(float(w3[i0, i1].square().sum().sqrt().item()), W111_DIAG_NORM_FLOOR * math.sqrt(6.0))
            assert abs(float(out3[i0, i1].square().sum().sqrt().item()) - sl_tgt) <= FILTER_NORM_ATOL

    # Safe param scale on 0-D scalar & all-zero tensors (`unbiased=False`, never NaN)
    s_zero = compute_safe_param_scale(torch.tensor(0.0))
    s_neg = compute_safe_param_scale(torch.tensor(-3.2))
    s_mat_zero = compute_safe_param_scale(torch.zeros((4, 8)))
    assert math.isfinite(s_zero) and s_zero == pytest.approx(W111_DIAG_NORM_FLOOR)
    assert math.isfinite(s_neg) and s_neg == pytest.approx(3.2)
    assert math.isfinite(s_mat_zero) and s_mat_zero == pytest.approx(W111_DIAG_NORM_FLOOR)


@pytest.mark.parametrize("skip_mode,mtp_weight", [("additive", 0.0), ("su2_cayley", 0.0), ("su2_cayley", 0.20)])
def test_build_parameter_groups_100pct_coverage(skip_mode: str, mtp_weight: float) -> None:
    """Verify `build_parameter_groups` covers 100% of trainable params across model topologies."""
    model = _make_tiny_model(skip_mode=skip_mode, mtp_weight=mtp_weight, seed=505)
    items, group_indices, block_indices = build_parameter_groups(model)

    total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    assert len(items) == total_trainable

    seen_indices: list[int] = [idx for idxs in group_indices.values() for idx in idxs]
    assert len(seen_indices) == total_trainable
    assert len(set(seen_indices)) == total_trainable
    assert set(group_indices.keys()).issubset(set(W111_DIAG_PARAM_GROUPS))
    assert set(block_indices.keys()) == {f"block_{i}" for i in range(TINY_NUM_LAYERS)}
    if mtp_weight > 0.0:
        assert "mtp" in group_indices
    else:
        assert "mtp" not in group_indices


def test_compliance_g4_probe_and_async_manifold_ema_3x_regression() -> None:
    """Verify `compliance_g4_probe` (`StrictQuantumDispatchMode`) & 3x consecutive EMA updates."""
    probe = compliance_g4_probe()
    assert probe["poly_born"] is True
    for fn_key in ("trunk_fn", "loss_fn"):
        with StrictQuantumDispatchMode() as fwd_mode:
            out = probe[fn_key]()
        scalar = out if out.ndim == 0 else out.float().square().sum()
        with StrictQuantumDispatchMode() as bwd_mode:
            scalar.backward()
        assert fwd_mode.complex_alloc_ops == []
        assert bwd_mode.complex_alloc_ops == []
        assert fwd_mode.forbidden_hits() == {}
        assert bwd_mode.forbidden_hits() == {}

    # 3 consecutive EMA updates on model containing 0-D scalar parameters (`smear_lambda`, `b_raw`, `gate_raw`)
    model = _make_tiny_model(skip_mode="su2_cayley", mtp_weight=0.20, seed=707)
    assert model.read_in.fat_readin.smear_lambda.ndim == 0
    assert model.readout.b_raw.ndim == 0
    assert model.blocks["0"].entangler.gate_raw.ndim == 0

    ema = Wave110CudaAsyncManifoldEma(horizon_tokens=1024, update_every_tokens=1)
    try:
        for upd_i in range(3):
            with torch.no_grad():
                model.readout.b_raw.add_(0.05 * float(upd_i + 1))
                model.read_in.fat_readin.smear_lambda.add_(0.02)
            ran = ema.maybe_update(model, step_tokens=64, force=True)
            assert ran is True
        ema_sd = ema.export_state_dict()
    finally:
        ema.close()

    expected_keys = {n for n, p in model.named_parameters() if p.requires_grad}
    assert set(ema_sd.keys()) == expected_keys
    assert ema_sd["readout.b_raw"].ndim == 0
    assert ema_sd["read_in.fat_readin.smear_lambda"].ndim == 0
    assert all(torch.isfinite(t).all() for t in ema_sd.values())


def test_eval_wave110_cuda_param_counts_and_batch_scoring() -> None:
    """Verify `compute_wave110_param_counts` and `_eval_batch_ce_and_top1` on synthetic inputs."""
    model = _make_tiny_model(skip_mode="su2_cayley", mtp_weight=0.0, seed=808)
    model.eval()
    counts = compute_wave110_param_counts(model)
    assert counts["total_params"] == sum(p.numel() for p in model.parameters())
    assert counts["active_non_phase_params"] == counts["total_params"] - counts["phase_table_params"]
    assert counts["mtp_params"] == 0

    xb, yb = _make_synthetic_batches(1, seed=808)[0]
    pre_ro = model.readout.prepare_step_weights(model.readout.w_root.dtype, use_ste=False)
    nll_sum, hits, n_valid = _eval_batch_ce_and_top1(model, xb, yb, pre_ro)
    assert n_valid == TINY_BATCH_SIZE * TINY_SEQ_LEN
    assert math.isfinite(nll_sum) and nll_sum > 0.0
    assert 0 <= hits <= n_valid


def test_milestone_parser_formatter_edge_cases_and_manifest_cli() -> None:
    """Verify milestone parsing/formatting edge cases and `wave111_slot2_scaling_v5e1.json` CLI args."""
    for parse_fn, fmt_fn in (
        (_cuda_parse_token_milestones, _cuda_format_milestone_tag),
        (_jax_parse_token_milestones, _jax_format_milestone_tag),
    ):
        assert parse_fn("800M,100M,200M") == [100_000_000, 200_000_000, 800_000_000]
        assert parse_fn("100M,100000000, 100_000_000") == [100_000_000]
        assert parse_fn("100M,1.5B,500K") == [500_000, 100_000_000, 1_500_000_000]
        assert [fmt_fn(x) for x in parse_fn("500K,1.25M,100M,1.5B")] == ["500K", "1.25M", "100M", "1500M"]
        assert parse_fn("") == []
        assert parse_fn("   , , ") == []
        assert parse_fn("0,-5M,100M") == [100_000_000]
        for bad_tok in ("abc", "100MB", "100M,bad", "nan", "inf"):
            with pytest.raises((ValueError, OverflowError)):
                parse_fn(bad_tok)

    manifest_p = Path(__file__).resolve().parents[1] / "configs" / "wave111_slot2_scaling_v5e1.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    for run in manifest["runs"]:
        argv = shlex.split(run["cli_args"]) + ["--out-json", run["remote_json"]]
        orig_parse = argparse.ArgumentParser.parse_args
        captured: dict[str, argparse.Namespace] = {}

        def _cap_parse(self_ap: argparse.ArgumentParser, args: Any = None, namespace: Any = None) -> Any:
            captured["ns"] = orig_parse(self_ap, argv, namespace)
            raise SystemExit(0)

        argparse.ArgumentParser.parse_args = _cap_parse  # type: ignore[method-assign]
        try:
            _w110_jax_runner.main()
        except SystemExit:
            pass
        finally:
            argparse.ArgumentParser.parse_args = orig_parse  # type: ignore[method-assign]
        ns = captured["ns"]
        assert ns.run_key == run["key"]
        assert ns.skip_mode == "su2_cayley"
        assert ns.mlp_expansion == pytest.approx(4.0)
        assert ns.save_every_tokens == 250_000_000
        assert str(ns.json_out) == run["remote_json"]


def test_loader_w105_minimal_ro_w109_overrides_and_extreme_fd_hvp(tmp_path: Path) -> None:
    """Verify `wave105_*` fallback, `wave109_a2_s2` window overrides, scalar FD-HVP, and perturbation determinism."""
    ro_minimal = {
        "vocab_size": TINY_VOCAB_SIZE,
        "vocab_pad": TINY_VOCAB_PAD,
        "head_vocab": TINY_HEAD_VOCAB,
        "num_clusters": TINY_NUM_CLUSTERS,
        "cluster_cap": TINY_CLUSTER_CAP,
    }
    base_fields: dict[str, Any] = {
        "d_c": TINY_D_C,
        "n_heads": TINY_N_HEADS,
        "num_layers": TINY_NUM_LAYERS,
        "mlp_expansion": 2.0,
        "max_seq_len": 32,
        "ve_num_phases": 16,
        "num_ve_banks": 1,
        "bos_token_id": TINY_VOCAB_SIZE - 1,
    }

    m_p2 = _make_tiny_model(skip_mode="additive", mtp_weight=0.0, attn_mode="p2", seed=1050)
    p105 = tmp_path / "w105_fallback.pt"
    torch.save(
        {"arch": "wave105_a2_s2", "cfg": {**base_fields, "readout_cfg": ro_minimal}, "model": m_p2.export_compatible_state_dict()},
        p105,
    )
    _, meta_105 = load_quantum_checkpoint_for_cuda(p105, _cpu_loader_spec())
    assert meta_105["attn_mode"] == "p2"
    assert meta_105["coinc_fine_max"] == pytest.approx(24.0)

    m_p4 = _make_tiny_model(skip_mode="additive", mtp_weight=0.0, attn_mode="p2_p4", seed=1090)
    p109_fin = tmp_path / "w109_ckpt_FINAL.pt"
    torch.save(
        {
            "arch": "wave109_a2_s2",
            "cfg": {**base_fields, "window_pattern": "3:1", "attn_cfg": {"window_size": 128, "attn_mode": "p2_p4"}, "readout_cfg": ro_minimal},
            "state_dict": m_p4.export_compatible_state_dict(),
        },
        p109_fin,
    )
    _, meta_cli = load_quantum_checkpoint_for_cuda(
        p109_fin,
        LoaderSpec(device="cpu", bfloat16_weights=False, use_triton_attn=False, window_size_override=256, window_pattern_override="7:1"),
    )
    assert meta_cli["window_size"] == 256 and meta_cli["window_pattern"] == "7:1"

    # Extreme localized FD-HVP on 0-D scalar `readout.b_raw` vs dense uniform direction
    model = _make_tiny_model(skip_mode="su2_cayley", mtp_weight=0.0, seed=1122)
    items, grp_idx, _ = build_parameter_groups(model)
    base_cpu = _snapshot_params_cpu(items)
    batches = _make_synthetic_batches(2, seed=1122)
    b_idx = next(i for i, (n, _) in enumerate(items) if n == "readout.b_raw")
    v_scalar = [torch.zeros_like(t) for t in base_cpu]
    v_scalar[b_idx] = torch.tensor(1.0, dtype=torch.float32)
    hv_scalar = central_fd_hvp_cpu(model, items, base_cpu, v_scalar, batches)
    assert torch.isfinite(hv_scalar[b_idx])
    assert max(float((p.detach().cpu() - p0).abs().max().item()) for (_, p), p0 in zip(items, base_cpu)) == 0.0

    v_unif = [torch.ones_like(t) for t in base_cpu]
    hv_unif = central_fd_hvp_cpu(model, items, base_cpu, v_unif, batches)
    assert all(torch.isfinite(t).all() for t in hv_unif)
    assert max(float((p.detach().cpu() - p0).abs().max().item()) for (_, p), p0 in zip(items, base_cpu)) == 0.0

    # Exact 1D slice quadraticity & perturbation determinism
    q_mod = _QuadraticProbeModule(
        torch.diag(torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32)),
        torch.tensor([0.5, -1.0, 0.25, -0.5], dtype=torch.float32),
        torch.tensor([1.0, -0.5, 0.25, 0.1], dtype=torch.float32),
    )
    q_items = list(q_mod.named_parameters())
    q_base = _snapshot_params_cpu(q_items)
    d_q = [torch.tensor([1.0, 0.5, -0.5, 0.25], dtype=torch.float32)]
    sl_q = compute_1d_loss_slices(
        q_mod,
        q_items,
        q_base,
        {"d": d_q},
        ([(torch.zeros((1, 1)), torch.zeros((1, 1)))], DiagnosticConfig(slice_points=9, slice_max_alpha=0.2, seed=777)),
    )
    l0 = float(q_mod.forward_loss(torch.zeros((1, 1)), torch.zeros((1, 1))).item())
    c1 = float(torch.dot(d_q[0], q_mod.mat_a @ q_base[0] + q_mod.vec_b).item())
    c2 = 0.5 * float(torch.dot(d_q[0], q_mod.mat_a @ d_q[0]).item())
    assert max(abs(y - (l0 + c1 * a + c2 * a * a)) for a, y in zip(sl_q["alphas"], sl_q["curves"]["d"])) <= 1.0e-5

    diag_p = DiagnosticConfig(noise_sigmas=(0.005, 0.01, 0.02, 0.05), seed=999)
    p1 = compute_group_perturbation_sensitivity(model, items, base_cpu, grp_idx, (batches, diag_p))
    p2 = compute_group_perturbation_sensitivity(model, items, base_cpu, grp_idx, (batches, diag_p))
    assert p1 == p2
    assert max(float((p.detach().cpu() - p0).abs().max().item()) for (_, p), p0 in zip(items, base_cpu)) == 0.0


def test_loader_missing_arch_p2_inference_and_small_vocab_int8_clamping(tmp_path: Path) -> None:
    """Verify missing/`None` `arch` + absent `.attn_gamma_raw` infers `p2` and `evaluate_single_checkpoint` clamps INT8 tokens."""
    ro_minimal = {
        "vocab_size": TINY_VOCAB_SIZE,
        "vocab_pad": TINY_VOCAB_PAD,
        "head_vocab": TINY_HEAD_VOCAB,
        "num_clusters": TINY_NUM_CLUSTERS,
        "cluster_cap": TINY_CLUSTER_CAP,
    }
    base_fields: dict[str, Any] = {
        "d_c": TINY_D_C,
        "n_heads": TINY_N_HEADS,
        "num_layers": TINY_NUM_LAYERS,
        "mlp_expansion": 2.0,
        "max_seq_len": 32,
        "ve_num_phases": 16,
        "num_ve_banks": 1,
        "bos_token_id": TINY_VOCAB_SIZE - 1,
    }

    m_p2 = _make_tiny_model(skip_mode="additive", mtp_weight=0.0, attn_mode="p2", seed=1051)
    sd_p2 = m_p2.export_compatible_state_dict()
    assert not any(k.endswith(".attn_gamma_raw") for k in sd_p2)

    p_no_arch = tmp_path / "w105_no_arch.pt"
    torch.save({"cfg": {**base_fields, "readout_cfg": ro_minimal}, "model": sd_p2}, p_no_arch)
    _, meta_no_arch = load_quantum_checkpoint_for_cuda(p_no_arch, _cpu_loader_spec())
    assert meta_no_arch["arch"] == ""
    assert meta_no_arch["attn_mode"] == "p2"

    p_none_arch = tmp_path / "w105_none_arch.pt"
    torch.save({"arch": None, "cfg": {**base_fields, "readout_cfg": ro_minimal}, "model": sd_p2}, p_none_arch)
    _, meta_none_arch = load_quantum_checkpoint_for_cuda(p_none_arch, _cpu_loader_spec())
    assert meta_none_arch["arch"] == ""
    assert meta_none_arch["attn_mode"] == "p2"

    # Small-vocab (`128 < 50257`) checkpoint evaluated with `skip_int8_check=False` clamps Rep64K tokens cleanly
    m_small = _make_tiny_model(skip_mode="su2_cayley", mtp_weight=0.0, attn_mode="p2_p4", seed=1280)
    p_small = tmp_path / "small_vocab_int8.pt"
    torch.save({"arch": "wave110_cuda_a2_s2", "cfg": asdict(m_small.cfg), "state_dict": m_small.export_compatible_state_dict()}, p_small)
    res = evaluate_single_checkpoint(
        p_small,
        _cpu_loader_spec(),
        CudaEvalConfig(seq_len=32, batch_size=16, rep64k_only=True, skip_int8_check=False),
    )
    assert math.isfinite(float(res["rep64k_ce"]))
    assert res["int8_reload_max_delta"] == 0.0
