"""Zero-Leakage, Precision, Quantum Dispatch, Parity, & 4-Arm Invariant Tests for Track B (`EXPERIMENT_PLAN_114.md`).

Covers `F11` (`block_diffusion_born_attn_triton.py`, `block_masked_axis2_entangler.py`),
`F12` (`block_diffusion_blocks.py`, `block_diffusion_quantum_gpt.py`), and
`F13` (`run_block_diffusion_shootout.py`) with `0` skipped tests (`assert torch.cuda.is_available()`).
"""

from __future__ import annotations

import builtins
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qdlblocks.benchmarks.autograd_efficiency_auditor import (
    OpCountingDispatchMode,
    StrictQuantumDispatchMode,
    audit_chunked_nll_autograd_efficiency,
)
from qdlblocks.kernels.block_diffusion_born_attn_triton import (
    BlockDiffMaskConfig,
    _eager_block_diffusion_pboson_attn,
    _select_triton_bd_tiles,
    flash_block_diffusion_pboson_attn_triton,
)
from qdlblocks.layers.axis2_householder_entangler import Axis2HouseholderConfig
from qdlblocks.layers.block_diffusion_blocks import (
    _WeightedParsevalProtoChunkedCEFn,
    build_latin_square_cptp_mps,
)
from qdlblocks.layers.block_masked_axis2_entangler import (
    BlockIsolatedBigramKetSmear,
    BlockMaskedAxis2Entangler,
    build_block_diff_rope_cos_sin,
)
from qdlblocks.layers.packed_complex_register_density_attn import ComplexRoPE
from qdlblocks.layers.qubit_tebd_brickwork import to_single_site_purifications
from qdlblocks.models.block_diffusion_quantum_gpt import (
    BlockDiffusionCorruptionArm,
    BlockDiffusionQuantumConfig,
    BlockDiffusionQuantumGPT,
)
from scripts.ast_signature_and_length_linter import LinterConfig, audit_python_file
from scripts.custom_autograd_efficiency_linter import lint_autograd_source
from scripts.run_block_diffusion_shootout import ShootoutRunOptions, run_shootout_suite

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
TEST_VOCAB_SIZE: int = 256
TEST_VALID_VOCAB_SIZE: int = 240
TEST_BOS_TOKEN_ID: int = 239
TEST_MASK_TOKEN_ID: int = 240
PROD_VOCAB_SIZE: int = 50304
PROD_VALID_VOCAB_SIZE: int = 50257
PROD_BOS_TOKEN_ID: int = 50256
PROD_MASK_TOKEN_ID: int = 50257

TRITON_FWD_ATOL: float = 2.0e-3
TRITON_BWD_ATOL: float = 5.0e-3
UNIT_NORM_ATOL_FP32: float = 1.0e-5
TRACE_ATOL_FP32: float = 1.0e-5
TRACE_ATOL_BF16: float = 2.0e-2
MAX_BWD_TO_FWD_GEMM_RATIO: float = 3.50
MAX_BWD_TO_FWD_POW_RATIO: float = 1.05

TRACK_B_MODULE_PATHS: tuple[str, ...] = (
    "src/qdlblocks/kernels/block_diffusion_born_attn_triton.py",
    "src/qdlblocks/layers/block_masked_axis2_entangler.py",
    "src/qdlblocks/layers/block_diffusion_blocks.py",
    "src/qdlblocks/models/block_diffusion_quantum_gpt.py",
    "scripts/run_block_diffusion_shootout.py",
    "tests/test_block_diffusion_quantum_unit.py",
)
TRACK_B_AUTOGRAD_PATHS: tuple[str, ...] = TRACK_B_MODULE_PATHS[:4]


def _make_unit_pair(
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    requires_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    re = torch.randn(shape, device=device, dtype=torch.float32)
    im = torch.randn(shape, device=device, dtype=torch.float32)
    inv = torch.rsqrt(re.square().sum(dim=-1, keepdim=True) + im.square().sum(dim=-1, keepdim=True) + 1.0e-8)
    return (
        (re * inv).to(dtype).detach().requires_grad_(requires_grad),
        (im * inv).to(dtype).detach().requires_grad_(requires_grad),
    )


def _small_bd_cfg(
    arm: BlockDiffusionCorruptionArm | str,
    clean_mask_mode: str = "token_causal",
    block_size: int = 4,
    bond_dim: int = 2,
    use_nelbo_weight: bool = True,
) -> BlockDiffusionQuantumConfig:
    return BlockDiffusionQuantumConfig(
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        bos_token_id=TEST_BOS_TOKEN_ID,
        mask_token_id=TEST_MASK_TOKEN_ID,
        num_phases=16,
        num_registers=8,
        qubits_per_register=2,
        subspace_dim=4,
        bond_dim=bond_dim,
        num_attn_heads=2,
        num_layers=2,
        macro_schedule="1:1",
        lift_mode="double_phase_stiefel",
        readout_mode="coupled_proto",
        qkv_proj_mode="unconstrained_split",
        num_ve_banks=1,
        num_prototypes=32,
        rays_per_register=4,
        eval_vocab_chunk_size=128,
        train_chunk_size=64,
        block_size=block_size,
        corruption_arm=arm,
        clean_mask_mode=clean_mask_mode,  # type: ignore[arg-type]
        use_nelbo_weight=use_nelbo_weight,
        use_bigram_smear=True,
        use_axis2=True,
    )


def _mid_block_doc_ids(bsz: int, seq_l: int, device: torch.device) -> torch.Tensor:
    docs = torch.zeros((bsz, seq_l), device=device, dtype=torch.long)
    docs[:, 6:] = 1
    return docs


def _assert_zero_pert_and_grad(
    fn: Any,
    base_tensors: tuple[torch.Tensor, ...],
    pert_idx: int,
    pert_slice: slice,
    watch_slice: slice,
) -> None:
    """Perturb `base_tensors[pert_idx][:, :, pert_slice]` verifying `0.0` diff & `0.0` grad on `watch_slice`."""
    clean_args = [t.detach().clone().requires_grad_(True) for t in base_tensors]
    out_r, out_i = fn(*clean_args)
    loss = (out_r[:, :, watch_slice].square() + out_i[:, :, watch_slice].square()).sum()
    loss.backward()
    grad_p = clean_args[pert_idx].grad
    assert grad_p is not None
    assert float(grad_p[:, :, pert_slice].abs().max().item()) == 0.0

    pert_args = [t.detach().clone() for t in base_tensors]
    pert_args[pert_idx][:, :, pert_slice] += torch.randn_like(pert_args[pert_idx][:, :, pert_slice]) * 0.5
    with torch.no_grad():
        pr, pi = fn(*pert_args)
    diff_r = float((out_r[:, :, watch_slice].detach() - pr[:, :, watch_slice]).abs().max().item())
    diff_i = float((out_i[:, :, watch_slice].detach() - pi[:, :, watch_slice]).abs().max().item())
    assert diff_r == 0.0 and diff_i == 0.0, f"Leakage detected: diff=({diff_r}, {diff_i})"


def test_zero_leakage_attention_axis2_and_smear_perturb_and_jacobian() -> None:
    """Verify exact 0.0 leakage across attention, Axis-2, and BigramSmear with mid-block <BOS>."""
    torch.manual_seed(17)
    bsz, n_h, seq_l, d_h, b_blk = 2, 2, 16, 16, 4
    docs = _mid_block_doc_ids(bsz, seq_l, torch.device("cpu"))
    docs_2l = torch.cat([docs, docs], dim=1)

    for clean_mode in ("token_causal", "block_causal"):
        cfg = BlockDiffMaskConfig(mode="joint_2l", block_size=b_blk, clean_mask_mode=clean_mode, base_seq_len=seq_l)
        qr, qi = _make_unit_pair((bsz, n_h, 2 * seq_l, d_h), torch.device("cpu"), torch.float32)
        kr, ki = _make_unit_pair((bsz, n_h, 2 * seq_l, d_h), torch.device("cpu"), torch.float32)
        vr, vi = _make_unit_pair((bsz, n_h, 2 * seq_l, d_h), torch.device("cpu"), torch.float32)

        def _run_attn(*args: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return flash_block_diffusion_pboson_attn_triton((args[0], args[1]), (args[2], args[3]), (args[4], args[5]), doc_ids=docs_2l, mask_cfg=cfg)[:2]

        base = (qr, qi, kr, ki, vr, vi)
        # 1) Future clean x_0 -> earlier clean x_0 (pos=2 for token_causal, blk 0 [0:4] for block_causal)
        watch_c = slice(0, 3) if clean_mode == "token_causal" else slice(0, 4)
        pert_c = slice(3, seq_l) if clean_mode == "token_causal" else slice(4, seq_l)
        for idx in (0, 2, 4):
            _assert_zero_pert_and_grad(_run_attn, base, idx, pert_c, watch_c)
        # 2) Current/future clean x_0[>=b] -> z_t[b=1] (L+4:L+8) & ALL x_0 -> z_t[b=0] (L:L+4)
        for idx in (0, 2, 4):
            _assert_zero_pert_and_grad(_run_attn, base, idx, slice(4, seq_l), slice(seq_l + 4, seq_l + 8))
            _assert_zero_pert_and_grad(_run_attn, base, idx, slice(0, seq_l), slice(seq_l, seq_l + 4))
        # 3) Cross-noisy-block z_t[b' != 1] -> z_t[1] and ALL z_t -> ALL x_0
        for idx in (0, 2, 4):
            _assert_zero_pert_and_grad(_run_attn, base, idx, slice(seq_l, seq_l + 4), slice(seq_l + 4, seq_l + 8))
            _assert_zero_pert_and_grad(_run_attn, base, idx, slice(seq_l + 8, 2 * seq_l), slice(seq_l + 4, seq_l + 8))
            _assert_zero_pert_and_grad(_run_attn, base, idx, slice(seq_l, 2 * seq_l), slice(0, seq_l))
        # 4) Mid-block <BOS> doc isolation inside block b=1 ([4,5] doc 0 vs [6,7] doc 1)
        for idx in (0, 2, 4):
            _assert_zero_pert_and_grad(_run_attn, base, idx, slice(seq_l + 6, seq_l + 8), slice(seq_l + 4, seq_l + 6))
            _assert_zero_pert_and_grad(_run_attn, base, idx, slice(seq_l + 4, seq_l + 6), slice(seq_l + 6, seq_l + 8))

    # Axis-2 Entangler zero-leakage (b=1 clean vs noisy + mid-block doc split)
    ax_mod = BlockMaskedAxis2Entangler(Axis2HouseholderConfig(num_heads=n_h, head_dim=d_h, top_k=2))
    pr, pi = _make_unit_pair((bsz, n_h, 2 * seq_l, d_h), torch.device("cpu"), torch.float32)
    qr, qi = _make_unit_pair((bsz, n_h, 2 * seq_l, d_h), torch.device("cpu"), torch.float32)
    kr, ki = _make_unit_pair((bsz, n_h, 2 * seq_l, d_h), torch.device("cpu"), torch.float32)
    ax_cfg = BlockDiffMaskConfig(mode="joint_2l", block_size=b_blk, clean_mask_mode="token_causal", base_seq_len=seq_l)

    def _run_ax(*args: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return ax_mod((args[0], args[1]), (args[2], args[3]), (args[4], args[5]), doc_ids=docs_2l, mask_cfg=ax_cfg)

    for idx in (0, 2, 4):
        _assert_zero_pert_and_grad(_run_ax, (pr, pi, qr, qi, kr, ki), idx, slice(4, seq_l), slice(seq_l + 4, seq_l + 8))
        _assert_zero_pert_and_grad(_run_ax, (pr, pi, qr, qi, kr, ki), idx, slice(seq_l, 2 * seq_l), slice(0, seq_l))
        _assert_zero_pert_and_grad(_run_ax, (pr, pi, qr, qi, kr, ki), idx, slice(seq_l + 6, seq_l + 8), slice(seq_l + 4, seq_l + 6))

    # BigramSmear seam & block boundary isolation
    smear = BlockIsolatedBigramKetSmear(num_registers=n_h)
    sr, si = _make_unit_pair((bsz, 2 * seq_l, n_h, d_h), torch.device("cpu"), torch.float32)
    out_sr0, _ = smear(sr, si, doc_ids=docs_2l, mask_cfg=ax_cfg)
    sr_p = sr.clone()
    sr_p[:, seq_l - 1] += 1.0
    sr_p[:, seq_l + 3] += 1.0
    out_sr1, _ = smear(sr_p, si, doc_ids=docs_2l, mask_cfg=ax_cfg)
    assert float((out_sr0[:, seq_l] - out_sr1[:, seq_l]).abs().max().item()) == 0.0
    assert float((out_sr0[:, seq_l + 4] - out_sr1[:, seq_l + 4]).abs().max().item()) == 0.0


def test_zero_leakage_full_model_forward_joint_2l_and_gradients() -> None:
    """Verify full `BlockDiffusionQuantumGPT` has 0.0 cross-block, seam, and doc-boundary leakage."""
    torch.manual_seed(29)
    bsz, seq_l, b_blk = 1, 16, 4
    docs = _mid_block_doc_ids(bsz, seq_l, torch.device("cpu"))

    for arm in (BlockDiffusionCorruptionArm.ABSORBING_MASK, BlockDiffusionCorruptionArm.UNIFORM_RANDOM):
        for clean_mode in ("token_causal", "block_causal"):
            model = BlockDiffusionQuantumGPT(_small_bd_cfg(arm, clean_mask_mode=clean_mode, block_size=b_blk)).eval()
            x0 = torch.randint(10, 200, (bsz, seq_l), dtype=torch.long)
            z_t = torch.full((bsz, seq_l), TEST_MASK_TOKEN_ID if arm == BlockDiffusionCorruptionArm.ABSORBING_MASK else 5, dtype=torch.long)
            # Token 220 appears ONLY in clean block >= 1 ([4..15]) so we can audit phase_table.grad[220] == 0.0
            x0_probe = x0.clone()
            x0_probe[:, 8] = 220
            t_fixed = torch.full((bsz, seq_l), 0.5)

            with torch.no_grad():
                h_ar0, h_bd0, _ = model.forward_joint_2l_from_pair(x0, z_t, doc_ids=docs, t_block=t_fixed)
                x0_fut = x0.clone()
                x0_fut[:, 4:] = 210
                h_ar_fut, h_bd_fut, _ = model.forward_joint_2l_from_pair(x0_fut, z_t, doc_ids=docs, t_block=t_fixed)
                assert float((h_ar0[:, :4] - h_ar_fut[:, :4]).abs().max().item()) == 0.0
                assert float((h_bd0[:, 4:8] - h_bd_fut[:, 4:8]).abs().max().item()) == 0.0

                z_pert = z_t.clone()
                z_pert[:, :4] = 215
                z_pert[:, 8:] = 216
                h_ar_zp, h_bd_zp, _ = model.forward_joint_2l_from_pair(x0, z_pert, doc_ids=docs, t_block=t_fixed)
                assert float((h_ar0 - h_ar_zp).abs().max().item()) == 0.0
                assert float((h_bd0[:, 4:8] - h_bd_zp[:, 4:8]).abs().max().item()) == 0.0

                # Mid-block <BOS> doc isolation inside b=1 ([4,5] doc 0 vs [6,7] doc 1)
                z_doc_p = z_t.clone()
                z_doc_p[:, 6:8] = 217
                h_ar_dp, h_bd_dp, _ = model.forward_joint_2l_from_pair(x0, z_doc_p, doc_ids=docs, t_block=t_fixed)
                assert float((h_bd0[:, 4:6] - h_bd_dp[:, 4:6]).abs().max().item()) == 0.0
                assert float((h_ar0[:, :6] - h_ar_dp[:, :6]).abs().max().item()) == 0.0

            model.zero_grad(set_to_none=True)
            _, h_bd_g, _ = model.forward_joint_2l_from_pair(x0_probe, z_t, doc_ids=docs, t_block=t_fixed)
            h_bd_g[:, 4:8].square().sum().backward()
            g_ph = model.read_in.phase_table.phase_fp32.grad
            assert g_ph is not None and float(g_ph[220].abs().max().item()) == 0.0

    # Arm 3: at t=1.0, changing x_0[>=b] has 0.0 effect on h_bd[0..b]; at t=0.5, x_0[>b] has 0.0 effect on h_bd[b]
    m3 = BlockDiffusionQuantumGPT(_small_bd_cfg(BlockDiffusionCorruptionArm.QUANTUM_PHASE_CPTP, block_size=b_blk)).eval()
    x0_a = torch.randint(10, 200, (bsz, seq_l), dtype=torch.long)
    x0_b = x0_a.clone()
    x0_b[:, 4:] = 211
    x0_b0 = x0_a.clone()
    x0_b0[:, :4] = 213
    fn_t1 = {"t_tok": torch.ones((bsz, seq_l)), "noise_seed": 77}
    with torch.no_grad():
        h_a, _ = m3.extract_joint_readout_features(x0_a, doc_ids=docs, fixed_noise_t=fn_t1)
        h_b, _ = m3.extract_joint_readout_features(x0_b, doc_ids=docs, fixed_noise_t=fn_t1)
        h_b0, _ = m3.extract_joint_readout_features(x0_b0, doc_ids=docs, fixed_noise_t=fn_t1)
        # Blocks 0 and 1 ([0:8] of z_t) depend only on clean prefix [0:4] (unchanged in x0_b) + noise at t=1.0
        assert float((h_a[:, seq_l : seq_l + 8] - h_b[:, seq_l : seq_l + 8]).abs().max().item()) == 0.0
        # Block 0 ([0:4] of z_t) has 0.0 dependence on x_0[0:4] when t=1.0
        assert float((h_a[:, seq_l : seq_l + 4] - h_b0[:, seq_l : seq_l + 4]).abs().max().item()) == 0.0
    x0_c = x0_a.clone()
    x0_c[:, 8:] = 212
    fn_t05 = {"t_tok": torch.full((bsz, seq_l), 0.5), "noise_seed": 88}
    with torch.no_grad():
        h_c0, _ = m3.extract_joint_readout_features(x0_a, doc_ids=docs, fixed_noise_t=fn_t05)
        h_c1, _ = m3.extract_joint_readout_features(x0_c, doc_ids=docs, fixed_noise_t=fn_t05)
        assert float((h_c0[:, seq_l + 4 : seq_l + 8] - h_c1[:, seq_l + 4 : seq_l + 8]).abs().max().item()) == 0.0


def test_triton_bd_tile_selection_and_cpu_gradcheck() -> None:
    """Verify CPU SMEM-safe backward tile sizing (`d_h >= 48`) and `float64` eager gradcheck."""
    bm_32, bn_32, st_32 = _select_triton_bd_tiles(128, 128, 32, is_backward=True)
    assert (bm_32, bn_32, st_32) == (32, 32, None)
    bm_64, bn_64, st_64 = _select_triton_bd_tiles(128, 128, 64, is_backward=True)
    assert (bm_64, bn_64, st_64) == (16, 16, 1)
    fm_64, fn_64, fst_64 = _select_triton_bd_tiles(128, 128, 64, is_backward=False)
    assert (fm_64, fn_64, fst_64) == (32, 32, 1)

    torch.manual_seed(37)
    for clean_mode in ("token_causal", "block_causal"):
        for norm_out in (False, True):
            cfg = BlockDiffMaskConfig(mode="joint_2l", block_size=4, clean_mask_mode=clean_mode, normalize_out=norm_out, base_seq_len=8)
            qr, qi = _make_unit_pair((1, 2, 16, 4), torch.device("cpu"), torch.float64)
            kr, ki = _make_unit_pair((1, 2, 16, 4), torch.device("cpu"), torch.float64)
            vr, vi = _make_unit_pair((1, 2, 16, 4), torch.device("cpu"), torch.float64)
            vac = torch.tensor([0.05, 0.08], dtype=torch.float64, requires_grad=True)
            docs = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1]], dtype=torch.long)
            assert torch.autograd.gradcheck(
                lambda a, b, c, d, e, f, v: _eager_block_diffusion_pboson_attn((a, b), (c, d), (e, f), doc_ids=docs, mask_cfg=cfg, vac_floor=v),
                (qr, qi, kr, ki, vr, vi, vac),
                eps=1.0e-6,
                atol=1.0e-4,
                rtol=1.0e-3,
            )


def test_triton_vs_eager_block_diffusion_attn_cuda_parity() -> None:
    """Verify CUDA Triton vs. eager parity across `d_h in {16, 32, 48, 64}` (aligned & unaligned) and RoPE."""
    torch.manual_seed(37)
    assert torch.cuda.is_available(), "CUDA required for Triton block-diffusion Born parity test (0 skipped)."
    dev = torch.device("cuda")
    cases = [
        ("pure_ar", 64, 64, 16, 16, "token_causal", 0, False),
        ("joint_2l", 128, 128, 16, 16, "token_causal", 0, False),
        ("joint_2l", 104, 104, 13, 32, "block_causal", 32, True),
        ("joint_2l", 64, 64, 16, 48, "token_causal", 0, False),
        ("joint_2l", 64, 64, 16, 64, "token_causal", 16, True),
        ("kv_cached_block", 13, 65, 13, 16, "token_causal", 32, False),
        ("kv_cached_ar", 1, 53, 13, 16, "token_causal", 0, True),
    ]
    for mode, seq_q, seq_k, b_blk, d_h, clean_mode, win, norm_out in cases:
        base_len = seq_q // 2 if mode == "joint_2l" else None
        cfg = BlockDiffMaskConfig(mode=mode, block_size=b_blk, clean_mask_mode=clean_mode, window_size=win, normalize_out=norm_out, base_seq_len=base_len)  # type: ignore[arg-type]
        qr, qi = _make_unit_pair((2, 2, seq_q, d_h), dev, torch.float32)
        kr, ki = _make_unit_pair((2, 2, seq_k, d_h), dev, torch.float32)
        vr, vi = _make_unit_pair((2, 2, seq_k, d_h), dev, torch.float32)
        vac = torch.tensor([0.04, 0.09], device=dev, dtype=torch.float32, requires_grad=True)
        doc_len = (seq_q // 2) if mode == "joint_2l" else seq_k
        docs = torch.zeros((2, doc_len), device=dev, dtype=torch.long)
        docs[:, doc_len // 3 :] = 1
        gw_r, gw_i = torch.randn_like(qr), torch.randn_like(qi)

        tr_r, tr_i = flash_block_diffusion_pboson_attn_triton((qr, qi), (kr, ki), (vr, vi), doc_ids=docs, mask_cfg=cfg, vac_floor=vac)
        g_tr = torch.autograd.grad((tr_r * gw_r + tr_i * gw_i).sum(), (qr, qi, kr, ki, vr, vi, vac))
        eg_r, eg_i = _eager_block_diffusion_pboson_attn((qr, qi), (kr, ki), (vr, vi), doc_ids=docs, mask_cfg=cfg, vac_floor=vac)
        g_eg = torch.autograd.grad((eg_r * gw_r + eg_i * gw_i).sum(), (qr, qi, kr, ki, vr, vi, vac))

        assert float((tr_r - eg_r).abs().max().item()) < TRITON_FWD_ATOL
        assert float((tr_i - eg_i).abs().max().item()) < TRITON_FWD_ATOL
        for gt, ge in zip(g_tr, g_eg):
            assert float((gt - ge).abs().max().item()) < TRITON_BWD_ATOL

    # CUDA bfloat16 autocast (d_h=16 and d_h=64) + ComplexRoPE pos % L invariance
    rope = ComplexRoPE(d_register=16).to(dev)
    c2, s2 = build_block_diff_rope_cos_sin(rope, 104, BlockDiffMaskConfig(mode="joint_2l", block_size=13, base_seq_len=52), dev)
    assert torch.equal(c2[:52], c2[52:]) and torch.equal(s2[:52], s2[52:])
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for bf_dh in (16, 64):
            qr_b, qi_b = _make_unit_pair((1, 2, 64, bf_dh), dev, torch.bfloat16)
            kr_b, ki_b = _make_unit_pair((1, 2, 64, bf_dh), dev, torch.bfloat16)
            vr_b, vi_b = _make_unit_pair((1, 2, 64, bf_dh), dev, torch.bfloat16)
            or_b, oi_b = flash_block_diffusion_pboson_attn_triton((qr_b, qi_b), (kr_b, ki_b), (vr_b, vi_b), mask_cfg=BlockDiffMaskConfig(mode="joint_2l", block_size=16, base_seq_len=32))
            assert or_b.dtype == torch.bfloat16 and torch.isfinite(or_b).all()
            (or_b.square().sum() + oi_b.square().sum()).backward()
            assert qr_b.grad is not None and torch.isfinite(qr_b.grad).all()


def test_rule9_autograd_and_strict_ast_linter_track_b() -> None:
    """Enforce `--strict` AST lint, Rule-9 autograd lint, and runtime op-ratio bounds."""
    strict_cfg = LinterConfig(paths=TRACK_B_MODULE_PATHS, strict=True)
    for rel_path in TRACK_B_MODULE_PATHS:
        rep = audit_python_file(rel_path, strict_cfg)
        assert rep["passed"], f"Strict AST failed for {rel_path}: {rep['violations']}"
        assert rep["code_lines"] <= 1000
        assert rep["max_fn_args"] <= 8

    for rel_path in TRACK_B_AUTOGRAD_PATHS:
        src = (_REPO_ROOT / rel_path).read_text(encoding="utf-8")
        _, violations = lint_autograd_source(src, file_path=rel_path)
        assert violations == [], f"Rule-9 autograd violation in {rel_path}: {violations}"

    # Runtime Rule-9 check on `_WeightedParsevalProtoChunkedCEFn` and end-to-end GEMM ratio
    h_ce = torch.randn((32, 32), requires_grad=True)
    w_ce = torch.randn((128, 32), requires_grad=True)
    y_ce = torch.randint(0, 128, (32,), dtype=torch.long)
    wt_ce = torch.ones((32,), dtype=torch.float32)
    ce_rep = audit_chunked_nll_autograd_efficiency(
        lambda: _WeightedParsevalProtoChunkedCEFn.apply(h_ce, w_ce, y_ce, None, wt_ce, (5.0, 0.25, 16, 0.0, 32.0), None),
        fn_name="_WeightedParsevalProtoChunkedCEFn",
        num_chunks=2,
        forbid_exponential_ops=False,
    )
    assert ce_rep.passed, f"Chunked CE Rule-9 audit failed: {ce_rep}"
    assert ce_rep.bwd_to_fwd_pow_ratio <= MAX_BWD_TO_FWD_POW_RATIO

    model = BlockDiffusionQuantumGPT(_small_bd_cfg(BlockDiffusionCorruptionArm.ABSORBING_MASK))
    x0 = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 16), dtype=torch.long)
    y0 = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 16), dtype=torch.long)
    with OpCountingDispatchMode() as fwd_m:
        loss, _ = model.forward_joint_2l(x0, y_ar=y0)
    with OpCountingDispatchMode() as bwd_m:
        loss.backward()
    fwd_gemm = sum(int(fwd_m.op_counts.get(k, 0)) for k in ("aten.bmm", "aten.mm", "aten.addmm"))
    bwd_gemm = sum(int(bwd_m.op_counts.get(k, 0)) for k in ("aten.bmm", "aten.mm", "aten.addmm"))
    assert bwd_gemm <= MAX_BWD_TO_FWD_GEMM_RATIO * max(1, fwd_gemm)


def test_strict_quantum_dispatch_zero_complex64_and_zero_forbidden_ops_cuda_bf16() -> None:
    """Verify 0 forbidden ops and 0 `complex64`/`complex128` across CUDA `bf16` forward+backward."""
    assert torch.cuda.is_available(), "CUDA required for StrictQuantumDispatchMode bf16 test (0 skipped)."
    dev = torch.device("cuda")
    x0 = torch.randint(0, TEST_VALID_VOCAB_SIZE, (1, 16), device=dev, dtype=torch.long)
    for arm in BlockDiffusionCorruptionArm:
        model = BlockDiffusionQuantumGPT(_small_bd_cfg(arm)).to(dev)
        with StrictQuantumDispatchMode() as fwd_m:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if arm == BlockDiffusionCorruptionArm.PURE_AR:
                    h_out, _ = model.forward_ar(x0)
                else:
                    h_out, _ = model.extract_joint_readout_features(x0)
                loss = h_out.float().square().sum()
        with StrictQuantumDispatchMode() as bwd_m:
            loss.backward()
        assert fwd_m.forbidden_hits() == {}, f"{arm} fwd forbidden ops: {fwd_m.forbidden_hits()}"
        assert bwd_m.forbidden_hits() == {}, f"{arm} bwd forbidden ops: {bwd_m.forbidden_hits()}"
        assert fwd_m.complex_alloc_ops == [] and bwd_m.complex_alloc_ops == []


def test_zero_data_peek_step0_determinism_all_arms(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Step-0 init, forward, and denoising eval perform 0 shard reads and match deterministically."""
    x0 = torch.randint(0, TEST_VALID_VOCAB_SIZE, (1, 16), dtype=torch.long)
    y0 = torch.randint(0, TEST_VALID_VOCAB_SIZE, (1, 16), dtype=torch.long)
    fn_fixed = {"t_tok": torch.full((1, 16), 0.5), "noise_seed": 11}
    z_fixed = torch.full((1, 16), TEST_MASK_TOKEN_ID, dtype=torch.long)

    baseline: dict[str, tuple[float, list[torch.Tensor | None]]] = {}
    for arm in BlockDiffusionCorruptionArm:
        torch.manual_seed(123)
        m = BlockDiffusionQuantumGPT(_small_bd_cfg(arm))
        loss, _ = m.forward_joint_2l(x0, y_ar=y0, fixed_z_t=(None if arm == BlockDiffusionCorruptionArm.QUANTUM_PHASE_CPTP else z_fixed), fixed_noise_t=fn_fixed)
        loss.backward()
        baseline[arm.value] = (float(loss.item()), [p.grad.detach().clone() if p.grad is not None else None for p in m.parameters()])

    orig_open = builtins.open

    def _guard_path(p: Any) -> None:
        s = str(p).lower()
        if ".bin" in s or "fineweb_train" in s:
            raise AssertionError(f"Zero-data-peek violation: touched {p}")

    def _guarded_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        _guard_path(file)
        return orig_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _guarded_open)
    monkeypatch.setattr(np, "memmap", lambda *a, **kw: _guard_path(a[0] if a else ""))
    monkeypatch.setattr(np, "fromfile", lambda *a, **kw: _guard_path(a[0] if a else ""))

    for arm in BlockDiffusionCorruptionArm:
        torch.manual_seed(123)
        m = BlockDiffusionQuantumGPT(_small_bd_cfg(arm))
        loss, _ = m.forward_joint_2l(x0, y_ar=y0, fixed_z_t=(None if arm == BlockDiffusionCorruptionArm.QUANTUM_PHASE_CPTP else z_fixed), fixed_noise_t=fn_fixed)
        loss.backward()
        base_loss, base_grads = baseline[arm.value]
        assert float(loss.item()) == base_loss
        for p, bg in zip(m.parameters(), base_grads):
            if bg is None:
                assert p.grad is None
            else:
                assert p.grad is not None and torch.equal(p.grad, bg)
        m.eval_denoising_nll(x0, noise_grid=(0.5,))


def test_arm0_ar_parity_and_arm1_uniform_random_invariants() -> None:
    """Verify `forward_ar` matches `forward_joint_2l` clean half and Arm 1 corrupts strictly in valid vocab."""
    torch.manual_seed(51)
    x0 = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 16), dtype=torch.long)
    y0 = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 16), dtype=torch.long)

    m1 = BlockDiffusionQuantumGPT(_small_bd_cfg(BlockDiffusionCorruptionArm.UNIFORM_RANDOM)).eval()
    with torch.no_grad():
        h_ar, _ = m1.forward_ar(x0)
        h_2l, meta = m1.forward_joint_2l(x0)
        assert float((h_ar - h_2l[:, :16]).abs().max().item()) < 1.0e-4
        l_ar = m1.readout.compute_explicit_logits(h_ar)
        l_j0 = m1.readout.compute_explicit_logits(h_2l[:, :16])
        assert float((l_ar - l_j0).abs().max().item()) < 1.0e-4
        z_t = meta["z_t_ids"]
        assert z_t is not None
        assert int(z_t.min().item()) >= 0 and int(z_t.max().item()) < TEST_VALID_VOCAB_SIZE
        assert bool((meta["t_tok"] >= m1.cfg.t_min).all() and (meta["t_tok"] <= m1.cfg.t_max).all())

    m1.train()
    loss, _ = m1.forward_joint_2l(x0, y_ar=y0)
    loss.backward()
    assert m1.read_in.phase_table.phase_fp32.grad is not None and torch.isfinite(m1.read_in.phase_table.phase_fp32.grad).all()
    assert m1.readout.strategy.w_vocab.grad is not None and torch.isfinite(m1.readout.strategy.w_vocab.grad).all()


def test_arm2_absorbing_mask_50257_and_valid_ce_masking() -> None:
    """Verify Arm 2 `[MASK]=50257` embedding, `0..50256` target slicing, and MDLM NELBO masking."""
    torch.manual_seed(63)
    prod_cfg = BlockDiffusionQuantumConfig(
        vocab_size=PROD_VOCAB_SIZE,
        valid_vocab_size=PROD_VALID_VOCAB_SIZE,
        bos_token_id=PROD_BOS_TOKEN_ID,
        mask_token_id=PROD_MASK_TOKEN_ID,
        num_layers=1,
        num_registers=8,
        subspace_dim=4,
        num_phases=16,
        bond_dim=1,
        num_attn_heads=2,
        num_prototypes=16,
        rays_per_register=4,
        corruption_arm=BlockDiffusionCorruptionArm.ABSORBING_MASK,
    )
    prod_m = BlockDiffusionQuantumGPT(prod_cfg)
    psi_r, psi_i, _, _ = prod_m.read_in(torch.tensor([[PROD_MASK_TOKEN_ID, 0]]))
    nrm = (psi_r.float().square() + psi_i.float().square()).sum(dim=-1).sqrt()
    assert float((nrm - 1.0).abs().max().item()) < 5.0e-3
    assert prod_m.readout.compute_explicit_logits(torch.randn(1, 2, prod_m.readout.d_read)).size(-1) == PROD_VALID_VOCAB_SIZE

    m2 = BlockDiffusionQuantumGPT(_small_bd_cfg(BlockDiffusionCorruptionArm.ABSORBING_MASK, use_nelbo_weight=True))
    x0 = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 16), dtype=torch.long)
    y0 = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 16), dtype=torch.long)
    # Zero masked positions -> bd_loss == 0.0 under MDLM NELBO
    _, aux_none = m2.forward_joint_2l(x0, y_ar=y0, fixed_z_t=x0.clone())
    assert float(aux_none["loss_bd"].item()) == 0.0
    # Half masked positions -> positive bd_loss & finite grads
    z_half = x0.clone()
    z_half[:, ::2] = TEST_MASK_TOKEN_ID
    loss, aux_half = m2.forward_joint_2l(x0, y_ar=y0, fixed_z_t=z_half)
    assert float(aux_half["loss_bd"].item()) > 0.0
    loss.backward()
    assert m2.read_in.phase_table.phase_fp32.grad is not None


def test_arm3_quantum_s1_cptp_trace1_purity_and_schedule_invariants() -> None:
    """Verify Arm 3 $S^1$ wrap, exact `Tr(rho)==1`, monotonic purity vs. `t`, and post-purifier bounds."""
    torch.manual_seed(79)
    cfg = _small_bd_cfg(BlockDiffusionCorruptionArm.QUANTUM_PHASE_CPTP, bond_dim=4)
    m3 = BlockDiffusionQuantumGPT(cfg)
    x0 = torch.randint(0, TEST_VALID_VOCAB_SIZE, (1, 12), dtype=torch.long)
    y0 = torch.randint(0, TEST_VALID_VOCAB_SIZE, (1, 12), dtype=torch.long)

    # t=0 exact clean equality & t=1 exact 0.0 dependence on x_0
    mps0, _, _, _, _ = m3._apply_arm3_phase_and_cptp(x0, torch.zeros((1, 12)), fixed_noise_t={"dphi_in": torch.zeros((1, 12, 16))})
    pur0_r, pur0_i = to_single_site_purifications(mps0.sites_re, mps0.sites_im)
    purities: list[float] = []
    for t_val in (0.0, 0.25, 0.5, 0.95, 1.0):
        t_tok = torch.full((1, 12), t_val)
        mps_t, _, _, _, _ = m3._apply_arm3_phase_and_cptp(x0, t_tok, fixed_noise_t={"noise_seed": 42})
        assert mps_t.sites_re[0].dtype == torch.bfloat16
        pr, pi = to_single_site_purifications(mps_t.sites_re, mps_t.sites_im)
        # Single-site density matrix rho = Psi Psi^H -> Tr(rho) and Tr(rho^2) = ||Psi^H Psi||_F^2
        tr_rho = (pr.float().square() + pi.float().square()).sum(dim=(-2, -1))
        assert float((tr_rho - 1.0).abs().max().item()) < TRACE_ATOL_BF16
        pr_t, pi_t = pr.float().transpose(-1, -2), pi.float().transpose(-1, -2)
        g_re = torch.matmul(pr_t, pr.float()) + torch.matmul(pi_t, pi.float())
        g_im = torch.matmul(pr_t, pi.float()) - torch.matmul(pi_t, pr.float())
        purity_t = float((g_re.square() + g_im.square()).sum(dim=(-2, -1)).mean().item())
        purities.append(purity_t)

    # Exact FP32 Tr(rho) == 1 check on build_latin_square_cptp_mps
    orth_r, orth_i = _make_unit_pair((1, 4, cfg.num_registers, cfg.subspace_dim, 2), torch.device("cpu"), torch.float32, requires_grad=False)
    orth_q_r, _ = torch.linalg.qr(torch.complex(orth_r, orth_i).reshape(-1, cfg.subspace_dim, 2))
    mps_fp32 = build_latin_square_cptp_mps(
        orth_q_r.real.reshape(1, 4, cfg.num_registers, cfg.subspace_dim, 2),
        orth_q_r.imag.reshape(1, 4, cfg.num_registers, cfg.subspace_dim, 2),
        torch.full((1, 4), 0.5),
        bond_dim=4,
        out_dtype=torch.float32,
    )
    pr_f, pi_f = to_single_site_purifications(mps_fp32.sites_re, mps_fp32.sites_im)
    tr_fp32 = (pr_f.square() + pi_f.square()).sum(dim=(-2, -1))
    assert float((tr_fp32 - 1.0).abs().max().item()) < TRACE_ATOL_FP32

    assert abs(purities[0] - 1.0) < TRACE_ATOL_BF16
    assert purities[0] > purities[1] > purities[2] > purities[3] >= (1.0 / cfg.subspace_dim) - TRACE_ATOL_BF16
    assert abs(purities[4] - (1.0 / cfg.subspace_dim)) < TRACE_ATOL_BF16

    # ControlledMcWeenyPurifier output purity strictly inside (1/d_sub, 0.99) on noisy rank-2 states
    purifier = m3.blocks[1].purifier  # type: ignore[attr-defined]
    ya_r, ya_i = _make_unit_pair((2, 8, cfg.num_registers, cfg.subspace_dim), torch.device("cpu"), torch.float32)
    ys_r, ys_i = _make_unit_pair((2, 8, cfg.num_registers, cfg.subspace_dim), torch.device("cpu"), torch.float32)
    po_r, po_i = purifier(ya_r, ya_i, ys_r, ys_i)
    gr_p = torch.matmul(po_r.transpose(-1, -2), po_r) + torch.matmul(po_i.transpose(-1, -2), po_i)
    gi_p = torch.matmul(po_r.transpose(-1, -2), po_i) - torch.matmul(po_i.transpose(-1, -2), po_r)
    p_cond = float((gr_p.square() + gi_p.square()).sum(dim=(-2, -1)).mean().item())
    assert (1.0 / cfg.subspace_dim) < p_cond < 0.99

    loss, _ = m3.forward_joint_2l(x0, y_ar=y0)
    loss.backward()
    assert m3.time_cond is not None and m3.time_cond.time_scale.grad is not None and torch.isfinite(m3.time_cond.time_scale.grad).all()


def test_kv_cached_parallel_block_generation_equivalence() -> None:
    """Verify CPU KV-cached AR & block-diffusion equivalence against uncached `2L` + parallel decode."""
    torch.manual_seed(91)
    b_blk = 8
    cfg = _small_bd_cfg(BlockDiffusionCorruptionArm.ABSORBING_MASK, block_size=b_blk)
    model = BlockDiffusionQuantumGPT(cfg).eval()
    prompt = torch.randint(0, TEST_VALID_VOCAB_SIZE, (1, 16), dtype=torch.long)

    # 1) Exact logit equivalence: KV-cached noisy block vs uncached joint_2l out_z[b]
    z_blk = torch.full((1, b_blk), TEST_MASK_TOKEN_ID, dtype=torch.long)
    z_blk[:, 0] = 42
    x_full = torch.cat([prompt, torch.zeros((1, b_blk), dtype=torch.long)], dim=1)
    z_full = torch.cat([torch.zeros((1, 16), dtype=torch.long), z_blk], dim=1)
    with torch.no_grad():
        _, h_bd_ref, _ = model.forward_joint_2l_from_pair(x_full, z_full, t_block=torch.full((1, 24), 0.5))
        cache = model.init_kv_cache(1, 32, torch.device("cpu"))
        model._forward_kv_cached_clean(prompt, cache, commit_cache=True)
        h_bd_cached = model._forward_kv_cached_noisy_block(z_blk, 0.5, cache, q_len=b_blk)
        assert float((h_bd_ref[:, 16:] - h_bd_cached).abs().max().item()) < 1.0e-4

        # 2) KV-cached greedy generate_ar vs uncached greedy forward_ar loop
        ar_cached, _ = model.generate_ar(prompt, max_new_tokens=6, temperature=0.0)
        ar_uncached = prompt.clone()
        model.prepare_eval_cache()
        for _ in range(6):
            h_u, _ = model.forward_ar(ar_uncached)
            nxt = model.readout.compute_explicit_logits(h_u[:, -1:]).squeeze(1).argmax(dim=-1, keepdim=True)
            ar_uncached = torch.cat([ar_uncached, nxt], dim=1)
        assert torch.equal(ar_cached, ar_uncached)

        # 3) generate_parallel_blocks emits strictly valid vocab tokens (never mask_token_id)
        par_ids, par_stats = model.generate_parallel_blocks(prompt, max_new_tokens=16, steps_per_block=4, temperature=0.0)
        assert par_ids.shape == (1, 32)
        assert int(par_ids[:, 16:].min().item()) >= 0 and int(par_ids[:, 16:].max().item()) < TEST_VALID_VOCAB_SIZE
        assert par_stats["tok_per_s"] > 0.0


def test_arm3_bfloat16_mps_dtype_kv_parity_and_zipf_single_update() -> None:
    """Verify Arm 3 `bfloat16` MPS parity (`< 5e-3`) vs KV-cache and single Zipf EMA updates."""
    torch.manual_seed(107)
    b_blk, p_len, q_len = 6, 12, 6
    m3 = BlockDiffusionQuantumGPT(_small_bd_cfg(BlockDiffusionCorruptionArm.QUANTUM_PHASE_CPTP, block_size=b_blk, bond_dim=2)).eval()
    prompt = torch.randint(10, TEST_BOS_TOKEN_ID - 1, (1, p_len), dtype=torch.long)
    z_blk = torch.randint(10, TEST_BOS_TOKEN_ID - 1, (1, q_len), dtype=torch.long)
    x_pad = torch.cat([prompt, z_blk], dim=1)
    seq_l = x_pad.size(1)

    dphi_in = torch.randn((1, seq_l, m3.cfg.num_phases)) * 0.25
    rv0_r = torch.randn((1, seq_l, m3.num_registers, m3.subspace_dim))
    rv0_i = torch.randn((1, seq_l, m3.num_registers, m3.subspace_dim))
    ranc_r = torch.randn((1, seq_l, m3.num_registers, m3.subspace_dim, 1))
    ranc_i = torch.randn((1, seq_l, m3.num_registers, m3.subspace_dim, 1))
    dphi_ve = [torch.randn((1, seq_l, m3.cfg.num_phases)) * 0.25 for _ in m3.ve_banks]
    rve_r = [torch.randn((1, seq_l, m3.num_registers, m3.subspace_dim)) for _ in m3.ve_banks]
    rve_i = [torch.randn((1, seq_l, m3.num_registers, m3.subspace_dim)) for _ in m3.ve_banks]

    fn_2l = {
        "t_tok": torch.full((1, seq_l), 0.5),
        "dphi_in": dphi_in, "rand_v0_re": rv0_r, "rand_v0_im": rv0_i,
        "rand_anc_re": ranc_r, "rand_anc_im": ranc_i,
        "dphi_ve": dphi_ve, "rand_ve_re": rve_r, "rand_ve_im": rve_i,
    }
    fn_blk = {
        "dphi_in": dphi_in[:, p_len:], "rand_v0_re": rv0_r[:, p_len:], "rand_v0_im": rv0_i[:, p_len:],
        "rand_anc_re": ranc_r[:, p_len:], "rand_anc_im": ranc_i[:, p_len:],
        "dphi_ve": [x[:, p_len:] for x in dphi_ve],
        "rand_ve_re": [x[:, p_len:] for x in rve_r],
        "rand_ve_im": [x[:, p_len:] for x in rve_i],
    }

    with torch.no_grad():
        mps_2l, _, _, _, _, _, _ = m3._corrupt_and_build_2l_inputs(x_pad, None, None, fn_2l)
        assert mps_2l.sites_re[0].dtype == torch.bfloat16 and mps_2l.sites_im[0].dtype == torch.bfloat16
        h_2l, _ = m3.extract_joint_readout_features(x_pad, fixed_noise_t=fn_2l)
        cache = m3.init_kv_cache(1, 24, torch.device("cpu"))
        m3._forward_kv_cached_clean(prompt, cache, commit_cache=True)
        h_bd_cached = m3._forward_kv_cached_noisy_block(z_blk, 0.5, cache, q_len=q_len, fixed_noise_t=fn_blk)
        diff = float((h_2l[:, seq_l + p_len :] - h_bd_cached).abs().max().item())
        assert diff < 5.0e-3, f"Arm 3 joint_2l vs kv_cached_block diff {diff} >= 5e-3"

    # Verify single Zipf EMA update in both step_sync_zipf_update modes
    x_tr = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 12), dtype=torch.long)
    y_tr = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 12), dtype=torch.long)
    cfg_auto = BlockDiffusionQuantumConfig(
        **{**vars(_small_bd_cfg(BlockDiffusionCorruptionArm.ABSORBING_MASK)), "step_sync_zipf_update": False}
    )
    m_auto = BlockDiffusionQuantumGPT(cfg_auto).train()
    assert int(m_auto.readout.zipf_tracker.batches_seen.item()) == 0
    m_auto.forward_joint_2l(x_tr, y_ar=y_tr)
    assert int(m_auto.readout.zipf_tracker.batches_seen.item()) == 1

    m_sync = BlockDiffusionQuantumGPT(_small_bd_cfg(BlockDiffusionCorruptionArm.ABSORBING_MASK)).train()
    m_sync.forward_joint_2l(x_tr, y_ar=y_tr)
    assert int(m_sync.readout.zipf_tracker.batches_seen.item()) == 0
    m_sync.update_zipf_from_step_targets_(y_tr)
    assert int(m_sync.readout.zipf_tracker.batches_seen.item()) == 1


def test_shootout_suite_cpu_smoke_speedrun_harness(tmp_path: Path) -> None:
    """Verify `run_shootout_suite` executes via `SpeedrunHarness`, updates Zipf, & writes valid JSON."""
    out_json = tmp_path / "bd_shootout_smoke.json"
    opts = ShootoutRunOptions(
        arms=("pure_ar", "absorbing_mask", "quantum_phase_cptp"),
        budget_mode="matched_clean_tokens",
        max_tokens_m=0.000016,
        max_wall_min=0.0,
        seq_len=16,
        block_size=4,
        clean_mask_mode="token_causal",
        num_layers=1,
        num_registers=4,
        subspace_dim=4,
        bond_dim=1,
        num_attn_heads=2,
        macro_schedule="1:1",
        lift_mode="double_phase_stiefel",
        ar_loss_weight=1.0,
        bd_loss_weight=1.0,
        use_nelbo_weight=True,
        batch_tokens=16,
        micro_batch_size=1,
        synthetic_tokens=512,
        certify_10m=False,
        project_8xh100=True,
        sync_webui=False,
        out_json=out_json,
        run_prefix="test_bd_smoke",
        seed=123,
        device="cpu",
        live_logs_dir=tmp_path / "logs",
        model_cards_dir=tmp_path / "cards",
    )
    report = run_shootout_suite(opts)
    assert out_json.exists()
    raw_text = out_json.read_text(encoding="utf-8")
    assert "NaN" not in raw_text and "Infinity" not in raw_text
    assert report["arms"]["pure_ar"]["denoising"]["denoising_nll"] is None
    for arm_name in ("pure_ar", "absorbing_mask", "quantum_phase_cptp"):
        arm_rep = report["arms"][arm_name]
        assert arm_rep["speedrun_harness_used"] is True
        assert arm_rep["zero_data_peek_verified"] is True
        assert arm_rep["zipf_tracker"]["batches_seen"] > 0
        assert arm_rep["projected_8xh100"] is not None


def test_kv_cached_parallel_block_generation_cuda_throughput() -> None:
    """Verify CUDA parallel vs. AR KV-cached decode throughput (`0` skipped)."""
    assert torch.cuda.is_available(), "CUDA required for parallel vs AR decode throughput check (0 skipped)."
    dev = torch.device("cuda")
    m_cuda = BlockDiffusionQuantumGPT(_small_bd_cfg(BlockDiffusionCorruptionArm.ABSORBING_MASK, block_size=16)).to(dev).eval()
    p_cuda = torch.randint(0, TEST_VALID_VOCAB_SIZE, (1, 64), device=dev, dtype=torch.long)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, ar_s = m_cuda.generate_ar(p_cuda, max_new_tokens=64, temperature=0.0)
        _, par_s = m_cuda.generate_parallel_blocks(p_cuda, max_new_tokens=64, steps_per_block=4, temperature=0.0)
    assert ar_s["tok_per_s"] > 0.0 and par_s["tok_per_s"] > 0.0


def test_block_annealed_future_alpha_triton_and_zero_leakage_cuda() -> None:
    """Verify `block_annealed` (`alpha=1.0, 0.5, 0.0`) Triton parity and zero future leakage at `alpha=0.0`."""
    assert torch.cuda.is_available(), "CUDA required for Triton block_annealed test (0 skipped)."
    dev = torch.device("cuda")
    torch.manual_seed(42)
    m = BlockDiffusionQuantumGPT(_small_bd_cfg(BlockDiffusionCorruptionArm.UNIFORM_RANDOM, block_size=8)).to(dev).eval()
    x_a = torch.randint(0, TEST_VALID_VOCAB_SIZE - 1, (2, 16), device=dev, dtype=torch.long)
    x_b = x_a.clone()
    x_b[:, 12:] = (x_b[:, 12:] + 7) % (TEST_VALID_VOCAB_SIZE - 1)
    fixed_n = {"t_tok": torch.full((2, 16), 0.5, device=dev), "z_t_ids": x_a}
    fixed_n_b = {"t_tok": torch.full((2, 16), 0.5, device=dev), "z_t_ids": x_b}

    with torch.no_grad():
        h_a1, _ = m.forward_1l_annealed(x_a, future_alpha=1.0, fixed_noise_t=fixed_n)
        h_b1, _ = m.forward_1l_annealed(x_b, future_alpha=1.0, fixed_noise_t=fixed_n_b)
        assert float((h_a1[:, 8:12] - h_b1[:, 8:12]).abs().max().item()) > 1.0e-4

        h_a0, _ = m.forward_1l_annealed(x_a, future_alpha=0.0)
        h_b0, _ = m.forward_1l_annealed(x_b, future_alpha=0.0)
        assert float((h_a0[:, :12] - h_b0[:, :12]).abs().max().item()) == 0.0

    # Also verify Axis-2 `block_annealed` matches `pure_ar` at alpha=0.0
    ax = BlockMaskedAxis2Entangler(Axis2HouseholderConfig(num_heads=2, head_dim=8, top_k=4)).to(dev).eval()
    psi = (torch.randn(1, 2, 16, 8, device=dev), torch.randn(1, 2, 16, 8, device=dev))
    q = (torch.randn(1, 2, 16, 8, device=dev), torch.randn(1, 2, 16, 8, device=dev))
    k = (torch.randn(1, 2, 16, 8, device=dev), torch.randn(1, 2, 16, 8, device=dev))
    cfg_ar = BlockDiffMaskConfig(mode="pure_ar", block_size=8)
    cfg_a0 = BlockDiffMaskConfig(mode="block_annealed", block_size=8, future_alpha=0.0)
    o_ar = ax(psi, q, k, mask_cfg=cfg_ar)
    o_a0 = ax(psi, q, k, mask_cfg=cfg_a0)
    assert float((o_ar[0] - o_a0[0]).abs().max().item()) < 1.0e-5


def test_track_b_post_step0_compile_parity_and_ar_joint_handoff_cuda() -> None:
    """Verify regional `torch.compile` preserves `state_dict`, `StrictQuantumDispatchMode`, & `AR -> Joint` t=0 identity."""
    assert torch.cuda.is_available(), "CUDA required for Track B compile parity test (0 skipped)."
    dev = torch.device("cuda")
    torch.manual_seed(7)
    m_ar = BlockDiffusionQuantumGPT(_small_bd_cfg(BlockDiffusionCorruptionArm.PURE_AR, block_size=8)).to(dev).eval()
    x = torch.randint(0, TEST_VALID_VOCAB_SIZE - 1, (2, 16), device=dev, dtype=torch.long)
    y = torch.randint(0, TEST_VALID_VOCAB_SIZE - 1, (2, 16), device=dev, dtype=torch.long)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_eager, _ = m_ar.forward_ar(x)
        loss_eager, _ = m_ar.forward_ar(x, y)

    sd_before = list(m_ar.state_dict().keys())
    summary = m_ar.enable_compiled_blocks(dynamic=False)
    assert not summary["already_compiled"]
    assert list(m_ar.state_dict().keys()) == sd_before
    assert not any("_orig_mod" in k for k in m_ar.state_dict())

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            h_comp, _ = m_ar.forward_ar(x)
        loss_comp, _ = m_ar.forward_ar(x, y)
        loss_comp.backward()
    assert float((h_eager - h_comp).abs().max().item()) < 2.0e-2
    assert abs(float(loss_eager.item()) - float(loss_comp.item())) < 2.0e-2

    # Dispatch mode must remain 100% clean on quantum trunk even after enable_compiled_blocks()
    m_ar.zero_grad(set_to_none=True)
    with StrictQuantumDispatchMode() as disp_fwd, torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_disp, _ = m_ar.forward_ar(x)
        l_disp = h_disp.float().square().sum()
    with StrictQuantumDispatchMode() as disp_bwd:
        l_disp.backward()
    assert len(disp_fwd.complex_alloc_ops) == 0 and len(disp_fwd.forbidden_hits()) == 0
    assert len(disp_bwd.complex_alloc_ops) == 0 and len(disp_bwd.forbidden_hits()) == 0

    # AR -> Joint Stage-2 handoff preserves exact AR logits at t=0
    m_bd = BlockDiffusionQuantumGPT(_small_bd_cfg(BlockDiffusionCorruptionArm.ABSORBING_MASK, block_size=8)).to(dev).eval()
    m_bd.load_state_dict({k: v.detach().clone() for k, v in m_ar.state_dict().items()}, strict=True)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_ar_bd, _ = m_bd.forward_ar(x)
        h_2l, _ = m_bd.extract_joint_readout_features(x)
    assert float((h_ar_bd - h_comp).abs().max().item()) < 2.0e-2
    assert float((h_2l[:, :16] - h_ar_bd).abs().max().item()) < 2.0e-2


def test_prove_it_3_cpu_smoke_and_window_schedule(tmp_path: Path) -> None:
    """Verify `Prove It #3` 3-arm schedule (`AR+Warmup`, `1xL Diff->AR`, `AR->Joint`) runs & emits RFC-8259 JSON."""
    out_json = tmp_path / "prove_it_3_smoke.json"
    opts = ShootoutRunOptions(
        arms=("pure_ar",),
        budget_mode="matched_clean_tokens",
        max_tokens_m=0.000016,
        max_wall_min=0.0,
        seq_len=16,
        block_size=4,
        clean_mask_mode="token_causal",
        num_layers=1,
        num_registers=4,
        subspace_dim=4,
        bond_dim=1,
        num_attn_heads=2,
        macro_schedule="1:1",
        lift_mode="double_phase_stiefel",
        ar_loss_weight=1.0,
        bd_loss_weight=1.0,
        use_nelbo_weight=True,
        batch_tokens=16,
        micro_batch_size=1,
        synthetic_tokens=512,
        certify_10m=False,
        project_8xh100=False,
        sync_webui=False,
        out_json=out_json,
        run_prefix="test_pi3_smoke",
        seed=77,
        device="cpu",
        compile_model=False,
        prove_it_3=True,
        live_logs_dir=tmp_path / "logs",
        model_cards_dir=tmp_path / "cards",
    )
    report = run_shootout_suite(opts)
    assert out_json.exists()
    raw = out_json.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    for k in ("arm_a_ar_warmup", "arm_b_diff_to_ar", "arm_c_ar_to_joint"):
        assert k in report["arms"]
        assert report["arms"][k]["zero_data_peek_verified"] is True
    assert report["arms"]["arm_b_diff_to_ar"]["denoising"].get("denoising_1l_t90_nll") is not None


def test_block_annealed_cpu_non_divisible_gradcheck_and_axis2_zero_leakage() -> None:
    """CPU coverage for `BD_MODE_BLOCK_ANNEALED`: bounds, symmetric `window_size < block_size`, `gradcheck`, & Axis-2."""
    from qdlblocks.kernels.block_diffusion_born_attn_triton import compute_block_diffusion_valid_mask

    for bad_alpha in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            BlockDiffMaskConfig(mode="block_annealed", future_alpha=bad_alpha)

    # Symmetric intra-block window when window_size < block_size (q=6 vs q=0)
    idx8 = torch.arange(8)
    sym_mask = compute_block_diffusion_valid_mask(
        idx8, idx8, None, BlockDiffMaskConfig(mode="block_annealed", block_size=8, window_size=3, future_alpha=0.5)
    ).squeeze(0).squeeze(0)
    assert torch.equal(sym_mask, sym_mask.t())
    assert sym_mask[0].tolist() == [True, True, True, False, False, False, False, False]
    assert sym_mask[6].tolist() == [False, False, False, False, True, True, True, True]

    torch.manual_seed(11)
    bsz, n_h, seq_l, d_h, b_blk = 2, 2, 13, 6, 5
    docs = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2], [0] * 13], dtype=torch.long)
    qr, qi = _make_unit_pair((bsz, n_h, seq_l, d_h), torch.device("cpu"), torch.float64)
    kr, ki = _make_unit_pair((bsz, n_h, seq_l, d_h), torch.device("cpu"), torch.float64)
    vr, vi = _make_unit_pair((bsz, n_h, seq_l, d_h), torch.device("cpu"), torch.float64)
    vac = torch.tensor([0.05, 0.08], dtype=torch.float64, requires_grad=True)

    for win in (0, 3, 6):
        for norm_out in (False, True):
            cfg_ar = BlockDiffMaskConfig(mode="pure_ar", block_size=b_blk, window_size=win, normalize_out=norm_out)
            cfg_a0 = BlockDiffMaskConfig(mode="block_annealed", block_size=b_blk, window_size=win, normalize_out=norm_out, future_alpha=0.0)
            ar_r, ar_i = flash_block_diffusion_pboson_attn_triton((qr, qi), (kr, ki), (vr, vi), doc_ids=docs, mask_cfg=cfg_ar, vac_floor=vac)
            a0_r, a0_i = flash_block_diffusion_pboson_attn_triton((qr, qi), (kr, ki), (vr, vi), doc_ids=docs, mask_cfg=cfg_a0, vac_floor=vac)
            assert float((ar_r - a0_r).abs().max().item()) == 0.0
            assert float((ar_i - a0_i).abs().max().item()) == 0.0
            gw_r, gw_i = torch.randn_like(ar_r), torch.randn_like(ar_i)
            g_ar = torch.autograd.grad((ar_r * gw_r + ar_i * gw_i).sum(), (qr, qi, kr, ki, vr, vi, vac))
            g_a0 = torch.autograd.grad((a0_r * gw_r + a0_i * gw_i).sum(), (qr, qi, kr, ki, vr, vi, vac))
            for ga, gb in zip(g_ar, g_a0):
                assert float((ga - gb).abs().max().item()) == 0.0

    for alpha in (0.0, 0.5, 1.0):
        cfg_gc = BlockDiffMaskConfig(mode="block_annealed", block_size=5, window_size=3, normalize_out=True, future_alpha=alpha)
        assert torch.autograd.gradcheck(
            lambda a, b, c, d, e, f, v: _eager_block_diffusion_pboson_attn((a, b), (c, d), (e, f), doc_ids=docs[:1, :9], mask_cfg=cfg_gc, vac_floor=v),
            (qr[:1, :, :9], qi[:1, :, :9], kr[:1, :, :9], ki[:1, :, :9], vr[:1, :, :9], vi[:1, :, :9], vac),
            eps=1.0e-6, atol=1.0e-4, rtol=1.0e-3,
        )

    ax = BlockMaskedAxis2Entangler(Axis2HouseholderConfig(num_heads=n_h, head_dim=d_h, top_k=3))
    pr, pi = _make_unit_pair((bsz, n_h, seq_l, d_h), torch.device("cpu"), torch.float32)
    qr_f, qi_f = _make_unit_pair((bsz, n_h, seq_l, d_h), torch.device("cpu"), torch.float32)
    kr_f, ki_f = _make_unit_pair((bsz, n_h, seq_l, d_h), torch.device("cpu"), torch.float32)
    for alpha in (0.0, 0.5, 1.0):
        cfg_ax = BlockDiffMaskConfig(mode="block_annealed", block_size=5, window_size=3, future_alpha=alpha)
        _assert_zero_pert_and_grad(
            lambda *a: ax((a[0], a[1]), (a[2], a[3]), (a[4], a[5]), doc_ids=docs, mask_cfg=cfg_ax),
            (pr, pi, qr_f, qi_f, kr_f, ki_f), 4, slice(10, 13), slice(0, 3),
        )


def test_block_annealed_triton_cuda_symmetric_window_parity() -> None:
    """Verify Triton CUDA fwd+bwd matches eager for `block_annealed` with `window_size < block_size`."""
    assert torch.cuda.is_available()
    dev = torch.device("cuda")
    torch.manual_seed(29)
    bsz, n_h, seq_l, d_h = 2, 2, 37, 16
    docs = _mid_block_doc_ids(bsz, seq_l, dev)
    qr, qi = _make_unit_pair((bsz, n_h, seq_l, d_h), dev, torch.float32)
    kr, ki = _make_unit_pair((bsz, n_h, seq_l, d_h), dev, torch.float32)
    vr, vi = _make_unit_pair((bsz, n_h, seq_l, d_h), dev, torch.float32)
    vac = torch.tensor([0.05, 0.08], device=dev, dtype=torch.float32, requires_grad=True)
    for alpha in (0.0, 0.5, 1.0):
        cfg = BlockDiffMaskConfig(mode="block_annealed", block_size=16, window_size=5, normalize_out=True, future_alpha=alpha)
        er, ei = _eager_block_diffusion_pboson_attn((qr, qi), (kr, ki), (vr, vi), doc_ids=docs, mask_cfg=cfg, vac_floor=vac)
        tr, ti = flash_block_diffusion_pboson_attn_triton((qr, qi), (kr, ki), (vr, vi), doc_ids=docs, mask_cfg=cfg, vac_floor=vac)
        assert float((er - tr).abs().max().item()) < TRITON_FWD_ATOL
        assert float((ei - ti).abs().max().item()) < TRITON_FWD_ATOL
        wr, wi = torch.randn_like(er), torch.randn_like(ei)
        g_e = torch.autograd.grad((er * wr + ei * wi).sum(), (qr, qi, kr, ki, vr, vi, vac))
        g_t = torch.autograd.grad((tr * wr + ti * wi).sum(), (qr, qi, kr, ki, vr, vi, vac))
        for ge, gt in zip(g_e, g_t):
            assert float((ge - gt).abs().max().item()) < TRITON_BWD_ATOL


def test_readout_born_sampling_and_weighted_ce_gradcheck() -> None:
    """Verify `born_power_probs`, `sample_next_token`, `eval_chunked_per_token_nll`, and weighted CE gradcheck."""
    from qdlblocks.layers.block_diffusion_blocks import TimestepPhaseConditioner, sample_next_token
    from qdlblocks.layers.block_diffusion_readout import born_power_probs, eval_chunked_per_token_nll
    from qdlblocks.layers.qubit_phase_lift import QubitEnsembleReadout, QubitReadoutConfig

    for tensor in (
        torch.zeros(2, 5),
        torch.full((2, 5), -100.0),
        torch.tensor([[-1e20, 1e20, 0.0]]),
        torch.tensor([[float("inf"), 1.0, 0.0]]),
        torch.tensor([[float("-inf"), float("-inf")]]),
        torch.tensor([[float("nan"), 1.0, -1.0]]),
    ):
        probs = born_power_probs(tensor)
        assert torch.isfinite(probs).all()
        assert torch.allclose(probs.sum(dim=-1), torch.ones(tensor.size(0)))

    tok = sample_next_token(torch.tensor([[10.0, 5.0]]), temperature=1.0e-40, top_k=0)
    assert int(tok.item()) == 0
    tok_inf = sample_next_token(torch.tensor([[float("inf"), 5.0]]), temperature=1.0e-40, top_k=0)
    assert int(tok_inf.item()) == 0

    torch.manual_seed(3)
    h_ce = torch.randn((6, 8), dtype=torch.float64, requires_grad=True)
    w_ce = torch.randn((16, 8), dtype=torch.float64, requires_grad=True)
    y_ce = torch.tensor([0, 3, -100, 7, 15, 2], dtype=torch.long)
    pr_ce = torch.randn((16,), dtype=torch.float64, requires_grad=True)
    wt_ce = torch.tensor([1.5, 0.0, 2.0, 0.5, 3.0, 1.0], dtype=torch.float64)
    beta_t = torch.tensor(4.2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda h, w, p, b: _WeightedParsevalProtoChunkedCEFn.apply(h, w, y_ce, p, wt_ce, (4.2, 0.25, 3, 15.0, 0.0), b),
        (h_ce, w_ce, pr_ce, beta_t), eps=1.0e-6, atol=1.0e-4, rtol=1.0e-3,
    )

    ro_grp = QubitEnsembleReadout(QubitReadoutConfig(
        readout_mode="grouped_coincidence", num_registers=4, subspace_dim=4, rays_per_register=4,
        num_groups=4, num_prototypes=16, vocab_size=64, valid_vocab_size=50, d_bot=8,
    ))
    nll_grp, hits_grp, valid_grp = eval_chunked_per_token_nll(ro_grp, torch.randn(1, 4, 16), torch.full((1, 4), -100, dtype=torch.long))
    assert not bool(valid_grp.any().item()) and not bool(hits_grp.any().item())
    assert float(nll_grp.abs().max().item()) == 0.0

    ro_coupled_unattached = QubitEnsembleReadout(QubitReadoutConfig(
        readout_mode="coupled_proto", num_registers=4, subspace_dim=4, rays_per_register=4,
        num_groups=4, num_prototypes=16, vocab_size=64, valid_vocab_size=50, d_bot=8,
    ))
    with pytest.raises(ValueError, match="coupled_proto"):
        eval_chunked_per_token_nll(ro_coupled_unattached, torch.randn(1, 4, 16), torch.zeros((1, 4), dtype=torch.long))

    tc = TimestepPhaseConditioner(4, 4)
    xr, xi = _make_unit_pair((2, 6, 4, 4), torch.device("cpu"), torch.float32)
    yr0, yi0 = tc(xr, xi, torch.zeros(2, 6))
    assert float((yr0 - xr).abs().max().item()) == 0.0 and float((yi0 - xi).abs().max().item()) == 0.0


def test_multistep_prove_it_3_schedules_and_non_divisible_seq_block() -> None:
    """Verify multi-step `W=64->512->None`, `alpha=1.0->0.0`, single-update Zipf, and `seq=13, blk=5`."""
    from dataclasses import replace
    from qdlblocks.benchmarks.speedrun_adapters import BlockDiffusionSpeedrunAdapter
    from qdlblocks.benchmarks.speedrun_harness import SpeedrunConfig

    cfg = _small_bd_cfg(BlockDiffusionCorruptionArm.UNIFORM_RANDOM, block_size=5, use_nelbo_weight=True)
    m = BlockDiffusionQuantumGPT(cfg).train()
    x13 = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 13))
    y13 = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 13))
    loss, _ = m.forward_joint_2l(x13, y_ar=y13)
    loss.backward()
    l_ann, _ = m.forward_1l_annealed(x13, y13, future_alpha=0.5)
    l_ann.backward()
    m.eval()
    par_out, _ = m.generate_parallel_blocks(x13[:1, :7], max_new_tokens=13, steps_per_block=3, temperature=0.0)
    assert par_out.shape == (1, 20)

    ad_a = BlockDiffusionSpeedrunAdapter(
        name="pi3_a_sched", model_cfg=cfg, compile_model=False, prove_it_mode="arm_a_ar_warmup", schedule_cfg={"capture_frac": 0.80}
    )
    ad_a.configure_run(SpeedrunConfig(run_key="pi3_a", seq_len=16, micro_batch_size=1, batch_tokens=16, max_tokens=160, compile_model=False, device="cpu"), total_steps=10)
    ad_a.build_fresh_model(torch.device("cpu"))
    wins = []
    for s in range(1, 11):
        ad_a.prepare_for_step(s, 10)
        wins.append(ad_a._active_window)
        ad_a.finalize_step(s, 10)
    assert wins[:2] == [64, 64] and wins[2:4] == [512, 512] and wins[4:] == [None] * 6
    assert ad_a.captured_state_dict is not None

    ad_b = BlockDiffusionSpeedrunAdapter(
        name="pi3_b_sched", model_cfg=cfg, compile_model=False, prove_it_mode="arm_b_diff_to_ar",
        schedule_cfg={"stage1_frac": 0.60, "anneal_end_frac": 0.70},
    )
    ad_b.configure_run(SpeedrunConfig(run_key="pi3_b", seq_len=16, micro_batch_size=1, batch_tokens=16, max_tokens=160, compile_model=False, device="cpu"), total_steps=10)
    ad_b.build_fresh_model(torch.device("cpu"))
    alphas = []
    for s in range(1, 11):
        ad_b.prepare_for_step(s, 10)
        alphas.append(ad_b._active_future_alpha)
    assert alphas[0] == 1.0 and alphas[-1] == 0.0

    cfg_nosync = replace(cfg, step_sync_zipf_update=False)
    m_ns = BlockDiffusionQuantumGPT(cfg_nosync).train()
    m_ns.forward_1l_annealed(x13, y13, future_alpha=0.5)
    assert int(m_ns.readout.zipf_tracker.batches_seen.item()) == 1


def test_compile_state_dict_reload_and_dispatch_stack_cpu() -> None:
    """Verify W90, W91, and Track B compile preserves `state_dict` and survives `FlopCounterMode`."""
    from dataclasses import replace
    from qdlblocks.benchmarks.roofline_h100_projector import measure_model_step_flops
    from qdlblocks.benchmarks.speedrun_adapters import QubitEnsembleSpeedrunAdapter, Wave90DeepQuantumSpeedrunAdapter

    bd_ckpt_cfg = replace(_small_bd_cfg(BlockDiffusionCorruptionArm.PURE_AR), use_grad_checkpoint=True)
    for fn, compile_fn in [
        (
            lambda: Wave90DeepQuantumSpeedrunAdapter(arm_id="w90a").build_fresh_model(torch.device("cpu")),
            lambda m: [blk.compile(dynamic=False) for blk in m.blocks],
        ),
        (
            lambda: QubitEnsembleSpeedrunAdapter(preset="tiny").build_fresh_model(torch.device("cpu")),
            lambda m: [m.read_in.compile(dynamic=False), [mlp.compile(dynamic=False) for mlp in m.channel_mlps]],
        ),
        (
            lambda: BlockDiffusionQuantumGPT(bd_ckpt_cfg),
            lambda m: m.enable_compiled_blocks(dynamic=False),
        ),
    ]:
        m = fn()
        keys_before = list(m.state_dict().keys())
        compile_fn(m)
        sd = m.state_dict()
        assert list(sd.keys()) == keys_before and not any("_orig_mod" in k for k in sd)
        fn().load_state_dict(sd, strict=True)
        _, _, _, fl_src = measure_model_step_flops(m, 1000, 16, 16, vocab_size=240)
        assert fl_src == "flop_counter_mode"
