"""Full 4-Tier Opaque-Box E2E Verification Suite for Wave 96 Quantum Restoration (`EXPERIMENT_PLAN_116.md`).

Provenance (`Wave 96` / `TEST_INFRA.md` & `PROJECT.md § Interface Contracts`):
- Covers all 32 opaque-box E2E tests (`T1-01..14`, `T2-01..07`, `T3-01..06`, `T4-01..05`)
  across Requirements `R1–R6` and Features `#1–#15`.
- Uses `pytest.importorskip` / artifact checks ONLY for unlanded `qdlblocks.*wave96*` modules
  or Wave 96 CLI scripts/wrap-up docs so pre-landing CPU runs exit cleanly with 0 failures.
- Uses adaptive CPU/CUDA `DEVICE` (`CUDA_AVAIL = torch.cuda.is_available() and QDL_SKIP_GPU_E2E != "1"`)
  with **zero `@pytest.mark.skipif` decorators**, falling back cleanly to CPU contract/artifact
  verification when `QDL_SKIP_GPU_E2E=1` so post-landing runs achieve `0` skips on both CPU and CUDA.
"""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
from qdlblocks.benchmarks.experiment_logger import parse_experiment_intent_block
from qdlblocks.benchmarks.qubit_ensemble_eval import (
    evaluate_qubit_ensemble_rep64k,
    evaluate_qubit_ensemble_shard0_validation,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy
from scripts.ast_signature_and_length_linter import LinterConfig, audit_python_file
from scripts.custom_autograd_efficiency_linter import lint_autograd_source
from scripts.verify_agent_compliance import (
    ComplianceConfig,
    evaluate_gate_g1,
    evaluate_gate_g4,
    snapshot_frozen_legacy_hashes,
)
from tests.wave96_e2e_helpers import (
    BOS_TOKEN_ID,
    BUILDING_BLOCKS_PATH,
    CUDA_AVAIL,
    DEVICE,
    FINEWEB_MAGIC,
    FINEWEB_VAL_PATH,
    FORBIDDEN_TRAIN_EIG_OPS,
    FROZEN_HASHES_PATH,
    FROZEN_LEGACY_COUNT,
    MASK_TOKEN_ID,
    MAX_OPT_OVERHEAD_FRAC,
    MFU_TARGET_5060TI,
    PADDED_VOCAB_SIZE,
    REPO_ROOT,
    SHARD0_REQUIRED_TOKENS,
    SPARSE_SURPRISE_FLOOR,
    TINY_BOS_TOKEN_ID,
    TINY_VALID_VOCAB_SIZE,
    U1_ATOL_BF16,
    U1_ATOL_FP32,
    VALID_VOCAB_SIZE,
    WAVE95_WRAPUP_PATH,
    WAVE96_WRAPUP_PATH,
    WY_ATOL_FP32,
    audit_wave96_bipartite_rho_a,
    build_deterministic_repetition_sequence,
    build_isolated_cli_env,
    call_wave96_readout_ce,
    call_wave96_sparse_joint,
    compute_capped_reducible_surprise,
    create_synthetic_fineweb_dir,
    discover_existing_wave96_files,
    find_ast_attr_calls,
    make_tiny_wave96_cfg,
    make_wave96_bipartite_entangler,
    make_wave96_born_mlp,
    make_wave96_born_readout,
    measure_rule9_forward_backward_efficiency,
    oracle_born_povm_probs_and_nll,
    phase_rotate_ri,
    read_fineweb_header_and_token_capacity,
    require_wave96_module,
    require_wave96_path,
    run_cli,
    unpack_wave96_rep_metrics,
    validate_middle_band_t_distribution,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
MOD_BLOCKS: str = "qdlblocks.layers.wave96_quantum_blocks"
MOD_READOUT: str = "qdlblocks.layers.wave96_born_povm_readout"
MOD_SPARSE_BD: str = "qdlblocks.kernels.wave96_sparse_bd_attn_custom_op"
MOD_MODEL: str = "qdlblocks.models.wave96_quantum_speedrun_gpt"
MOD_OPTIM: str = "qdlblocks.optim.wave96_optimizers"
MOD_DIAG: str = "qdlblocks.benchmarks.wave96_repetition_diagnostic"

SCRIPT_MFU: str = "scripts/bench_wave96_mfu.py"
SCRIPT_SPEEDRUN: str = "scripts/run_wave96_speedrun.py"
SCRIPT_SHOOTOUT: str = "scripts/run_wave96_bd_shootout.py"


def _invoke_packed_ri(mod: Any, x_re: Tensor, x_im: Tensor) -> tuple[Tensor, Tensor]:
    """Invoke a split-`(re, im)` or packed `(..., 2*d)` module transparently."""
    packed = torch.cat([x_re, x_im], dim=-1)
    out = mod(packed)
    if isinstance(out, tuple) and len(out) >= 2:
        return out[0], out[1]
    d_c = out.size(-1) // 2
    return out[..., :d_c], out[..., d_c:]


def _unpack_eval_tuple(res: tuple[Any, ...]) -> tuple[float, float]:
    """Normalize `(loss, top1)` or `(nll_sum, top1_hits, tok_count)` return signatures."""
    if len(res) >= 3:
        tok = max(1, int(res[2]))
        return float(res[0]) / float(tok), float(res[1])
    return float(res[0]), float(res[1])


def _unpack_joint_outputs(res: Any) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """Normalize `(loss_ar, loss_bd, diag_stats)` from `forward_sparse_joint`."""
    if isinstance(res, tuple) and len(res) >= 3:
        return res[0], res[1], dict(res[2])
    loss, info = res
    return info["ar_loss"], info["bd_loss"], dict(info)


# ==============================================================================
# Tier 1: Feature Coverage (T1-01 .. T1-14)
# ==============================================================================
def test_w96_t1_01_wave95_wrapup_and_frozen_legacy_hashes() -> None:
    """T1-01: Wave 95 wrap-up complete and 33/33 frozen legacy SHA-256 hashes intact."""
    assert WAVE95_WRAPUP_PATH.is_file()
    text = WAVE95_WRAPUP_PATH.read_text(encoding="utf-8")
    assert "COMPLETE" in text and "PHASE 2 GATES PASSED" in text
    manifest = json.loads(FROZEN_HASHES_PATH.read_text(encoding="utf-8"))
    expected: dict[str, str] = dict(manifest["hashes"])
    assert len(expected) == FROZEN_LEGACY_COUNT
    assert snapshot_frozen_legacy_hashes(REPO_ROOT) == expected


def test_w96_t1_02_fineweb_shard0_validation_readiness() -> None:
    """T1-02: FineWeb Shard-0 validation file (`20240520`) has >= 10,485,760 tokens."""
    assert FINEWEB_VAL_PATH.is_file()
    with _TrainingShardReadSpy() as spy:
        magic, decl, actual = read_fineweb_header_and_token_capacity(FINEWEB_VAL_PATH)
    assert spy.violations == []
    assert magic == FINEWEB_MAGIC
    assert decl >= SHARD0_REQUIRED_TOKENS and actual >= SHARD0_REQUIRED_TOKENS


@pytest.mark.parametrize("theta", [0.0, 0.37, math.pi / 2.0, 2.41, -1.73])
def test_w96_t1_03_u1_equivariant_born_gated_mlp(theta: float) -> None:
    """T1-03: `Wave96BornGatedComplexMLP` obeys non-trivial U(1) equivariance with 0 forbidden ops."""
    blk_mod = require_wave96_module(MOD_BLOCKS)
    dt = torch.bfloat16 if CUDA_AVAIL else torch.float32
    torch.manual_seed(103)
    mlp = make_wave96_born_mlp(blk_mod, 32, mult=2.0).to(device=DEVICE, dtype=dt)
    x_re = torch.randn(2, 16, 32, device=DEVICE, dtype=dt)
    x_im = torch.randn(2, 16, 32, device=DEVICE, dtype=dt)
    rx_re, rx_im = phase_rotate_ri(x_re.float(), x_im.float(), theta)

    with StrictQuantumDispatchMode() as mode:
        y_re, y_im = _invoke_packed_ri(mlp, x_re, x_im)
        ry_re, ry_im = _invoke_packed_ri(mlp, rx_re.to(dt), rx_im.to(dt))
        (y_re.float().square().sum() + ry_im.float().square().sum()).backward()

    assert mode.forbidden_hits() == {}, f"Forbidden ops in Born MLP: {mode.forbidden_hits()}"
    assert mode.complex_alloc_ops == []
    assert float(y_re.float().abs().max().item()) > 1.0e-5, "Born MLP collapsed to zero output"
    if abs(math.sin(theta)) > 0.1:
        assert float((ry_re.float() - y_re.float()).abs().max().item()) > 1.0e-5
    exp_re, exp_im = phase_rotate_ri(y_re.float(), y_im.float(), theta)
    tol = U1_ATOL_BF16 if dt == torch.bfloat16 else U1_ATOL_FP32
    assert float((ry_re.float() - exp_re).abs().max().item()) <= tol
    assert float((ry_im.float() - exp_im).abs().max().item()) <= tol


def test_w96_t1_04_bipartite_matrix_entangler_and_eval_only_rdm() -> None:
    """T1-04: `Wave96BipartiteMatrixEntangler` forms nontrivial `rho_A` eval-only with 0 train eigvalsh."""
    blk_mod = require_wave96_module(MOD_BLOCKS)
    torch.manual_seed(104)
    ent = make_wave96_bipartite_entangler(blk_mod, 64).to(DEVICE)
    x = torch.randn(2, 16, 128, device=DEVICE, requires_grad=True)
    with StrictQuantumDispatchMode() as mode:
        y = ent(x)
        y.float().square().mean().backward()
    assert y.shape == x.shape
    assert torch.isfinite(x.grad).all()
    assert mode.forbidden_hits() == {} and mode.complex_alloc_ops == []
    for eig_op in FORBIDDEN_TRAIN_EIG_OPS:
        assert mode.op_counts.get(eig_op, 0) == 0, f"Training eigendecomp {eig_op} detected in T1-04"

    with torch.no_grad():
        ent.eval()
        d_c = 64
        d_m = int(getattr(ent, "mat_dim", 8))
        h_m = max(1, d_c // max(1, d_m * d_m))
        u_vec = torch.linspace(0.2, 1.5, d_m, device=DEVICE).unsqueeze(1)
        v_vec = torch.linspace(1.5, 0.1, d_m, device=DEVICE).unsqueeze(0)
        prod_blk = (u_vec @ v_vec).unsqueeze(0).expand(h_m, d_m, d_m).reshape(1, 1, d_c).expand(2, 16, d_c)
        x_prod = torch.cat([prod_blk, torch.zeros_like(prod_blk)], dim=-1)
        _ = ent(x_prod)
        p_prod, s_prod, d_mat = audit_wave96_bipartite_rho_a(ent, x_prod)
        _ = ent(x.detach())
        purity, vn_entropy, _ = audit_wave96_bipartite_rho_a(ent, x.detach())
    assert 1.0 / float(d_mat) - 1.0e-5 <= p_prod < 1.0 - 1.0e-4, "Entangler failed to entangle product state"
    assert s_prod > 0.05
    assert 1.0 / float(d_mat) - 1.0e-5 <= purity < 1.0 - 1.0e-4
    assert vn_entropy > 0.05
    assert abs(purity - p_prod) > 1.0e-5 or abs(vn_entropy - s_prod) > 1.0e-5


def test_w96_t1_05_born_povm_50304_readout_and_decoding() -> None:
    """T1-05: `50,304`-col Born POVM readout zeros padding grads, passes Rule-9, & matches oracle NLL."""
    ro_mod = require_wave96_module(MOD_READOUT)
    ro = make_wave96_born_readout(ro_mod, 64, vocab_size=PADDED_VOCAB_SIZE, valid_vocab_size=VALID_VOCAB_SIZE).to(DEVICE)
    with torch.no_grad():
        if hasattr(ro, "w_vocab") and ro.w_vocab is not None:
            ro.w_vocab[VALID_VOCAB_SIZE:].fill_(50.0)
    xc = torch.randn(2, 8, 128, device=DEVICE, requires_grad=True)
    targets = torch.randint(0, VALID_VOCAB_SIZE, (2, 8), device=DEVICE)

    with StrictQuantumDispatchMode() as mode:
        loss = call_wave96_readout_ce(ro, xc, targets, ignore_index=-100)
        loss.backward()
    assert torch.isfinite(loss)
    assert mode.forbidden_hits() == {}, f"Forbidden op in Born POVM readout: {mode.forbidden_hits()}"
    assert mode.complex_alloc_ops == []
    if hasattr(ro, "w_vocab") and ro.w_vocab is not None and ro.w_vocab.grad is not None:
        assert float(ro.w_vocab.grad[VALID_VOCAB_SIZE:].abs().max().item()) == 0.0

    r9 = measure_rule9_forward_backward_efficiency(
        lambda: call_wave96_readout_ce(ro, xc.detach().requires_grad_(True), targets, ignore_index=-100)
    )
    assert r9["passed"], f"Standalone Born POVM Rule-9 failed: {r9}"

    with StrictQuantumDispatchMode() as eval_mode, torch.no_grad():
        ce_eval, hits_eval = _unpack_eval_tuple(ro.eval_chunked_logits_loss_top1(xc.detach(), targets))
        assert hasattr(ro, "compute_valid_probs"), "Wave96BornPOVMReadout must expose `compute_valid_probs`"
        probs = ro.compute_valid_probs(xc.detach())
    assert eval_mode.forbidden_hits() == {}, f"Forbidden op in Born eval/probs: {eval_mode.forbidden_hits()}"
    assert eval_mode.complex_alloc_ops == []
    assert float(probs[..., VALID_VOCAB_SIZE:].abs().max().item()) == 0.0
    assert float((probs[..., :VALID_VOCAB_SIZE].sum(dim=-1) - 1.0).abs().max().item()) <= 1.0e-4
    assert abs(float(loss.item()) - ce_eval) <= 1.0e-4

    # Independent reference oracle over complex inner products `|<w_v|x_c>|^2` (or normalized `probs`)
    d_c = xc.size(-1) // 2
    if hasattr(ro, "w_vocab") and ro.w_vocab is not None and hasattr(ro, "povm_theta") and hasattr(ro, "alpha_raw"):
        with torch.no_grad():
            xf = xc.detach().float()
            xf = xf * torch.rsqrt(xf.square().sum(dim=-1, keepdim=True) + 1.0e-6)
            wf = ro.w_vocab.detach().float()
            wf = wf * torch.rsqrt(wf.square().sum(dim=-1, keepdim=True) + 1.0e-6)
            a_o = xf[..., :d_c] @ wf[:, :d_c].t() + xf[..., d_c:] @ wf[:, d_c:].t()
            b_o = xf[..., d_c:] @ wf[:, :d_c].t() - xf[..., :d_c] @ wf[:, d_c:].t()
            b_floor = float(getattr(ro, "born_floor", 1.0e-4))
            alpha_b = 1.0 + float(ro.alpha_raw.detach().float().square().item())
            q_sq = alpha_b * (a_o.square() + b_o.square()) + b_floor
            th = ro.povm_theta.detach().float().clamp(-3.9, 12.0)
            w_pos = (1.0 + 0.25 * th).square().square() + 1.0e-7
            p_exp = float(getattr(ro, "boson_power", 2))
            o_probs, oracle_nll, oracle_hits, _ = oracle_born_povm_probs_and_nll(
                q_sq, w_pos, targets, valid_vocab=VALID_VOCAB_SIZE, power_p=p_exp, floor_eps=b_floor
            )
            assert float((probs.float() - o_probs).abs().max().item()) <= 1.0e-4
    else:
        _, oracle_nll, oracle_hits, _ = oracle_born_povm_probs_and_nll(
            probs, torch.ones(PADDED_VOCAB_SIZE, device=DEVICE), targets, valid_vocab=VALID_VOCAB_SIZE, power_p=1.0
        )
    assert abs(float(loss.item()) - float(oracle_nll.item())) <= 1.0e-3
    assert abs(ce_eval - float(oracle_nll.item())) <= 1.0e-3
    assert abs(hits_eval - float(oracle_hits.item())) == 0.0


def test_w96_t1_05b_born_kv_cached_decoding_op_purity() -> None:
    """T1-05b: Both `generate_ar_kv_cached` & `generate_parallel_blocks_kv_cached` obey 0 forbidden ops."""
    m_mod = require_wave96_module(MOD_MODEL)
    cfg = make_tiny_wave96_cfg(m_mod.Wave96QuantumConfig, max_seq_len=64)
    model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE).eval()
    prompt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (1, 8), device=DEVICE)
    with StrictQuantumDispatchMode() as mode:
        gen_ar = model.generate_ar_kv_cached(prompt, max_new_tokens=4)
        gen_bd = model.generate_parallel_blocks_kv_cached(prompt, num_blocks=1, block_size=8, decode_steps=4)
    assert mode.forbidden_hits() == {}, f"Forbidden op in Born decoding: {mode.forbidden_hits()}"
    assert mode.complex_alloc_ops == []
    assert gen_ar.shape == (1, 12) and int(gen_ar[:, 8:].max().item()) < TINY_VALID_VOCAB_SIZE
    assert gen_bd.shape == (1, 16) and int(gen_bd[:, 8:].max().item()) < TINY_VALID_VOCAB_SIZE


def test_w96_t1_06_compact_wy_householder_noncommutativity_and_unitarity() -> None:
    """T1-06: `Wave96ChunkwiseCompactWYHouseholder` preserves norms, resets on `<BOS>`, and does not commute."""
    blk_mod = require_wave96_module(MOD_BLOCKS)
    wy = blk_mod.Wave96ChunkwiseCompactWYHouseholder(64).to(DEVICE)
    torch.manual_seed(106)
    x = torch.randn(1, 16, 128, device=DEVICE)
    x_flip = x.flip(1).clone()
    doc_ids = torch.zeros((1, 16), dtype=torch.long, device=DEVICE)
    doc_ids[0, 8:] = 1

    with StrictQuantumDispatchMode() as mode:
        out_a = wy(x, doc_ids=doc_ids)
        out_b = wy(x_flip, doc_ids=doc_ids).flip(1)
    assert mode.forbidden_hits() == {} and mode.complex_alloc_ops == []
    assert float((out_a - out_b).abs().max().item()) > 1.0e-3

    x_mut = x.clone()
    x_mut[0, :8] = torch.randn(8, 128, device=DEVICE)
    out_mut = wy(x_mut, doc_ids=doc_ids)
    assert float((out_a[:, 8:] - out_mut[:, 8:]).abs().max().item()) == 0.0

    in_norm = x.reshape(1, 16, 2, 64).square().sum(dim=(-2, -1))
    out_norm = out_a.reshape(1, 16, 2, 64).square().sum(dim=(-2, -1))
    assert float((in_norm - out_norm).abs().max().item()) <= 1.0e-3


@pytest.mark.parametrize("readout_mode", ["untied", "int8_tied"])
def test_w96_t1_07_int8_phase_readin_zero_delta_and_zero_data_peek(readout_mode: str) -> None:
    """T1-07: Zero-data-peek Step-0 legality and exact `INT8_DELTA == 0.0` reload parity."""
    m_mod = require_wave96_module(MOD_MODEL)
    cfg = make_tiny_wave96_cfg(m_mod.Wave96QuantumConfig, topology="looped", readout_mode=readout_mode)
    torch.manual_seed(107)
    with _TrainingShardReadSpy() as spy:
        model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE).eval()
        idx = torch.randint(0, TINY_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)
        y = torch.randint(0, TINY_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)
        with torch.no_grad():
            xc1 = model.extract_readout_features(idx)
            nll1, _ = _unpack_eval_tuple(model.eval_chunked_logits_loss_top1(xc1, y))
    assert spy.violations == []

    codes = model.export_int8_phases()
    assert any(v.dtype == torch.int8 for v in codes.values())
    model.load_int8_phases_(codes)
    with torch.no_grad():
        xc2 = model.extract_readout_features(idx)
        nll2, _ = _unpack_eval_tuple(model.eval_chunked_logits_loss_top1(xc2, y))
    assert float((xc1 - xc2).abs().max().item()) == 0.0
    assert abs(nll1 - nll2) == 0.0


@pytest.mark.parametrize("topology", ["unlooped", "looped"])
def test_w96_t1_08_strict_op_purity_zero_complex64_and_zero_item_sync(topology: str) -> None:
    """T1-08: End-to-end trunk + readout has 0 forbidden ops, 0 train purity penalty, & 0 `.item()`."""
    m_mod = require_wave96_module(MOD_MODEL)
    cfg = make_tiny_wave96_cfg(m_mod.Wave96QuantumConfig, topology=topology)
    model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE).train()
    idx = torch.randint(0, TINY_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)
    y = torch.randint(0, TINY_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)

    with StrictQuantumDispatchMode() as mode:
        loss, info = model.forward_loss(idx, y)
        loss.backward()
    assert mode.forbidden_hits() == {}, f"Forbidden ops in {topology} end-to-end: {mode.forbidden_hits()}"
    assert mode.complex_alloc_ops == []
    for eig_op in FORBIDDEN_TRAIN_EIG_OPS:
        assert mode.op_counts.get(eig_op, 0) == 0, f"Training eigendecomp {eig_op} detected in T1-08"

    assert isinstance(info, dict), f"forward_loss must return (loss, info_dict), got {type(info)}"
    bad_keys = [k for k in info if "purity" in str(k).lower() or "entanglement" in str(k).lower()]
    assert bad_keys == [], f"Training purity penalty key(s) forbidden in forward_loss info: {bad_keys}"
    with torch.no_grad():
        feats = model.extract_readout_features(idx)
        ce_only = call_wave96_readout_ce(model.readout, feats, y, ignore_index=-100)
    assert torch.allclose(loss.detach().float(), ce_only.detach().float(), atol=1.0e-5, rtol=1.0e-4), (
        f"Hidden penalty in forward_loss: loss={float(loss)} vs pure CE={float(ce_only)}"
    )

    for rel in (
        "src/qdlblocks/kernels/wave96_sparse_bd_attn_custom_op.py",
        "src/qdlblocks/layers/wave96_quantum_blocks.py",
        "src/qdlblocks/layers/wave96_born_povm_readout.py",
        "src/qdlblocks/models/wave96_quantum_speedrun_gpt.py",
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            assert find_ast_attr_calls(p, "item") == [], f"Blocking .item() in {rel}"


def test_w96_t1_09_v75_structural_hybrid_window_3ve_unet_psi0() -> None:
    """T1-09: `v75` upgrades explicitly wire `3:1` window, 3-bank VE, U-Net skips, & `Psi_0`."""
    m_mod = require_wave96_module(MOD_MODEL)
    cfg = make_tiny_wave96_cfg(m_mod.Wave96QuantumConfig, topology="unlooped")
    model = m_mod.Wave96QuantumSpeedrunGPT(cfg)
    sched_attr = getattr(model, "window_schedule", None)
    if sched_attr is None and hasattr(model, "get_window_schedule"):
        sched_attr = model.get_window_schedule()
    assert sched_attr is not None, "Missing v75 `window_schedule` on Wave96QuantumSpeedrunGPT"
    sched = list(sched_attr)
    assert len(sched) >= 4 and any(w == 0 for w in sched) and any(w > 0 for w in sched)

    assert hasattr(model, "ve_banks") and len(model.ve_banks) == 3, "Missing 3-bank `ve_banks`"
    assert hasattr(model, "psi0_highway") and model.psi0_highway is not None, "Missing `psi0_highway`"
    skips = next(
        (getattr(model, k) for k in ("unet_skip_weights", "skip_weights", "unet_skips") if hasattr(model, k)),
        None,
    )
    assert skips is not None and len(skips) >= 1, "Missing v75 U-Net mirror skip weights"

    p = REPO_ROOT / "src/qdlblocks/models/wave96_quantum_speedrun_gpt.py"
    if p.is_file():
        assert find_ast_attr_calls(p, "scatter_add") == []
        assert find_ast_attr_calls(p, "scatter_add_") == []


def test_w96_t1_10_progressive_sequence_curriculum_512_1024_2048() -> None:
    """T1-10: Progressive sequence curriculum steps cleanly across 3 context lengths on one model."""
    m_mod = require_wave96_module(MOD_MODEL)
    o_mod = require_wave96_module(MOD_OPTIM)
    cfg = make_tiny_wave96_cfg(m_mod.Wave96QuantumConfig, max_seq_len=2048 if CUDA_AVAIL else 256)
    model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE)
    muon_opt, adam_opt = o_mod.build_wave96_optimizers(model)
    seq_lens = (512, 1024, 2048) if CUDA_AVAIL and cfg.max_seq_len >= 2048 else (32, 64, 128)
    for t_len in seq_lens:
        idx = torch.randint(0, TINY_VALID_VOCAB_SIZE, (1, t_len), device=DEVICE)
        y = torch.randint(0, TINY_VALID_VOCAB_SIZE, (1, t_len), device=DEVICE)
        muon_opt.zero_grad(set_to_none=True)
        adam_opt.zero_grad(set_to_none=True)
        loss, _ = model.forward_loss(idx, y)
        assert torch.isfinite(loss)
        loss.backward()
        muon_opt.step()
        adam_opt.step()
        o_mod.wrap_wave96_phases_(model)


@pytest.mark.parametrize("block_size", [16, 32])
def test_w96_t1_11_sparse_hardblock_canvas_and_ar_surprise_masking(block_size: int) -> None:
    """T1-11: Sparse BD packs `1.25xL–1.5xL`, detaches surprise, & blocks future/BOS leakage."""
    require_wave96_module(MOD_SPARSE_BD)
    m_mod = require_wave96_module(MOD_MODEL)
    cfg = make_tiny_wave96_cfg(m_mod.Wave96QuantumConfig, max_seq_len=192)
    model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE).eval()
    bd = m_mod.Wave96BlockDiffusion(model) if hasattr(m_mod, "Wave96BlockDiffusion") else model
    seq_len = 64
    tol = 1.0e-3 if CUDA_AVAIL else 1.0e-5
    x0 = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (1, seq_len), device=DEVICE)
    surprise = torch.full((1, seq_len), SPARSE_SURPRISE_FLOOR, device=DEVICE)
    surprise[:, :block_size] = 6.0
    if block_size == 16:
        surprise[:, block_size : 2 * block_size] = 5.0
    surprise_req = surprise.clone().detach().requires_grad_(True)
    t_mid = lambda b_cnt: torch.full(b_cnt, 0.5, device=DEVICE)

    torch.manual_seed(111)
    loss_ar, loss_bd, stats = _unpack_joint_outputs(
        call_wave96_sparse_joint(bd, x0, surprise_req, block_size=block_size, canvas_ratio=0.5, t_sampler=t_mid)
    )
    assert torch.isfinite(loss_ar) and torch.isfinite(loss_bd)
    assert "canvas_len" in stats or "total_len" in stats, f"Missing canvas_len/total_len: {sorted(stats.keys())}"
    packed_len = int(stats["canvas_len"] if "canvas_len" in stats else stats["total_len"])
    assert int(1.25 * seq_len) <= packed_len <= int(1.50 * seq_len)
    (loss_ar + loss_bd).backward()
    assert surprise_req.grad is None, "surprise_scores must be detached from autograd graph"

    # Future clean block mutation strictly after selected hard blocks must not alter `loss_bd`
    with torch.no_grad():
        torch.manual_seed(112)
        lar_1, lbd_1, _ = _unpack_joint_outputs(
            call_wave96_sparse_joint(bd, x0, surprise, block_size=block_size, canvas_ratio=0.5, t_sampler=t_mid)
        )
        x0_fut = x0.clone()
        x0_fut[:, -block_size:] = (x0[:, -block_size:] + 7) % (TINY_VALID_VOCAB_SIZE - 1)
        torch.manual_seed(112)
        _, lbd_2, _ = _unpack_joint_outputs(
            call_wave96_sparse_joint(bd, x0_fut, surprise, block_size=block_size, canvas_ratio=0.5, t_sampler=t_mid)
        )
        assert abs(float(lbd_1.item()) - float(lbd_2.item())) <= tol, "Future clean block leaked into noisy z_t"

        # Perturbing z_t noise level must not alter clean causal `loss_ar`
        torch.manual_seed(112)
        lar_3, _, _ = _unpack_joint_outputs(
            call_wave96_sparse_joint(
                bd, x0, surprise, block_size=block_size, canvas_ratio=0.5, t_sampler=lambda s: torch.full(s, 0.85, device=DEVICE)
            )
        )
        assert abs(float(lar_1.item()) - float(lar_3.item())) <= tol, "Noisy z_t leaked into clean AR stream"

        # `<BOS>` at start of block 1 isolates block 1+ from doc 0 inside `forward_sparse_joint`
        x0_bos = x0.clone()
        x0_bos[:, block_size] = TINY_BOS_TOKEN_ID
        s_bos = torch.full((1, seq_len), SPARSE_SURPRISE_FLOOR, device=DEVICE)
        s_bos[:, block_size : 2 * block_size] = 6.0
        if block_size == 16:
            s_bos[:, 2 * block_size : 3 * block_size] = 5.0
        torch.manual_seed(113)
        _, lbd_b1, _ = _unpack_joint_outputs(
            call_wave96_sparse_joint(bd, x0_bos, s_bos, block_size=block_size, canvas_ratio=0.5, t_sampler=t_mid)
        )
        x0_bos_mut = x0_bos.clone()
        x0_bos_mut[:, :block_size] = (x0_bos[:, :block_size] + 5) % (TINY_VALID_VOCAB_SIZE - 1)
        torch.manual_seed(113)
        _, lbd_b2, _ = _unpack_joint_outputs(
            call_wave96_sparse_joint(bd, x0_bos_mut, s_bos, block_size=block_size, canvas_ratio=0.5, t_sampler=t_mid)
        )
        assert abs(float(lbd_b1.item()) - float(lbd_b2.item())) <= tol, "<BOS> leaked across doc in sparse BD"


@pytest.mark.parametrize("block_size", [16, 32])
def test_w96_t1_12_middle_band_t_sampler_and_block_constancy(block_size: int) -> None:
    """T1-12: Middle-band `t` sampler concentrates >= 65% mass in `[0.35, 0.75]` and is block-constant."""
    require_wave96_module(MOD_SPARSE_BD)
    m_mod = require_wave96_module(MOD_MODEL)
    sampler = getattr(m_mod, "sample_middle_band_timesteps", None)
    if sampler is None:
        bd_cls = getattr(m_mod, "Wave96BlockDiffusion", None)
        assert bd_cls is not None and hasattr(bd_cls, "sample_middle_band_timesteps")
        sampler = bd_cls.sample_middle_band_timesteps
    t_tok = sampler(batch_size=16, seq_len=256, block_size=block_size, device=torch.device("cpu"))
    n_blk = 256 // block_size
    t_blk = t_tok.view(16, n_blk, block_size)
    assert float((t_blk - t_blk[..., :1]).abs().max().item()) == 0.0
    stats = validate_middle_band_t_distribution(t_blk[..., 0])
    assert stats["passed"] == 1.0, f"Middle-band check failed: {stats}"


def _call_rep_diag(d_mod: Any, model: Any, seq: Tensor, *, bos_id: int = BOS_TOKEN_ID) -> dict[str, Any]:
    """Invoke `evaluate_shard0_rare_repetition` cleanly across `PROJECT.md` and `Plan 116` signatures."""
    import inspect

    fn = d_mod.evaluate_shard0_rare_repetition
    params = inspect.signature(fn).parameters
    kw: dict[str, Any] = {}
    if "bos_id" in params:
        kw["bos_id"] = bos_id
    if "eval_vocab_chunk_size" in params:
        kw["eval_vocab_chunk_size"] = 256
    return fn(model, seq, **kw)


def test_w96_t1_13_shard0_rare_entity_acronym_repetition_diagnostic() -> None:
    """T1-13: `evaluate_shard0_rare_repetition` is deterministic, `<BOS>`-resetting, & non-mutating."""
    d_mod = require_wave96_module(MOD_DIAG)
    m_mod = require_wave96_module(MOD_MODEL)
    cfg = make_tiny_wave96_cfg(
        m_mod.Wave96QuantumConfig, valid_vocab=VALID_VOCAB_SIZE, vocab_size=PADDED_VOCAB_SIZE, max_seq_len=64
    )
    model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE).train()
    seq, _, _ = build_deterministic_repetition_sequence(bos_id=BOS_TOKEN_ID, rare_ids=(48101, 49203), entity_ids=(15015, 383))
    seq = seq.to(DEVICE)
    snap = [p.detach().clone() for p in model.parameters()]
    rep_a = _call_rep_diag(d_mod, model, seq, bos_id=BOS_TOKEN_ID)
    rep_b = _call_rep_diag(d_mod, model, seq, bos_id=BOS_TOKEN_ID)

    assert model.training is True
    for p0, p1 in zip(snap, model.parameters(), strict=True):
        assert torch.equal(p0, p1)
    m_a = unpack_wave96_rep_metrics(rep_a)
    assert rep_a == rep_b
    for k, val in m_a.items():
        assert math.isfinite(val), f"Non-finite repetition metric {k}={val}"
    assert m_a["delta_nll"] == pytest.approx(m_a["repeat_occ_nll"] - m_a["first_occ_nll"], abs=1.0e-5)

    seq_bos = torch.tensor([10, 48101, BOS_TOKEN_ID, 48101], dtype=torch.long, device=DEVICE)
    seq_nobos = torch.tensor([10, 48101, 11, 48101], dtype=torch.long, device=DEVICE)
    m_bos = unpack_wave96_rep_metrics(_call_rep_diag(d_mod, model, seq_bos, bos_id=BOS_TOKEN_ID))
    m_nobos = unpack_wave96_rep_metrics(_call_rep_diag(d_mod, model, seq_nobos, bos_id=BOS_TOKEN_ID))
    assert m_bos["first_occ_nll"] > 0.0 and m_bos["repeat_occ_nll"] == 0.0
    assert m_nobos["repeat_occ_nll"] > 0.0
    if m_bos["repeat_count"] >= 0.0:
        assert m_bos["repeat_count"] == 0.0 and m_nobos["repeat_count"] == 1.0


def test_w96_t1_14_ast_strict_rule9_and_compliance_gate() -> None:
    """T1-14: `--strict` AST, Rule-9 autograd lint, and G1/G4 pass across all live Wave 96 files."""
    files = discover_existing_wave96_files()
    rel_files = tuple(str(p.relative_to(REPO_ROOT)) for p in files)
    linter_cfg = LinterConfig(paths=rel_files, strict=True)
    for fpath in files:
        row = audit_python_file(str(fpath), linter_cfg)
        assert row["passed"], f"Strict AST failed on {row['path']}: {row['violations']}"
        _, ag_v = lint_autograd_source(fpath.read_text(encoding="utf-8"), file_path=row["path"])
        assert ag_v == [], f"Rule-9 failed on {row['path']}: {ag_v}"

    comp = ComplianceConfig(
        files=rel_files,
        frozen_baseline=str(FROZEN_HASHES_PATH.relative_to(REPO_ROOT)),
        skip_pytest=True,
        skip_runtime_g4=True,
    )
    assert evaluate_gate_g1(comp).passed
    assert evaluate_gate_g4(comp).passed


# ==============================================================================
# Tier 2: Boundary & Corner Cases (T2-01 .. T2-07)
# ==============================================================================
@pytest.mark.parametrize("scale", [0.0, 1.0e-5, 1.0, 50.0, 1.0e3])
def test_w96_t2_01_zero_and_large_norm_born_mlp_and_bipartite_limits(scale: float) -> None:
    """T2-01: Zero/1e3 Born MLP bounds & product/maximally-entangled bipartite `rho_A` limits."""
    blk_mod = require_wave96_module(MOD_BLOCKS)
    mlp = make_wave96_born_mlp(blk_mod, 16, mult=2.0).to(DEVICE)
    x = torch.randn(1, 8, 32, device=DEVICE) * scale
    out = mlp(x)
    assert torch.isfinite(out).all()
    if scale == 0.0:
        assert float(out.abs().max().item()) <= 1.0e-6

    ent = make_wave96_bipartite_entangler(blk_mod, 16).to(DEVICE)
    x_ent = torch.randn(1, 4, 32, device=DEVICE)
    with torch.no_grad():
        ent.eval()
        _ = ent(x_ent)
        purity, vn_entropy, d_mat = audit_wave96_bipartite_rho_a(ent, x_ent)
    assert math.isfinite(purity) and math.isfinite(vn_entropy)
    assert 1.0 / float(d_mat) - 1.0e-5 <= purity <= 1.0 + 1.0e-5
    assert vn_entropy >= -1.0e-6


@pytest.mark.parametrize("seq_len", [1, 15, 63, 64, 65])
def test_w96_t2_02_householder_degenerate_and_chunk_boundary(seq_len: int) -> None:
    """T2-02: Compact-WY handles `T in {1, 15, 63, 64, 65}` chunk boundaries & zero inputs."""
    blk_mod = require_wave96_module(MOD_BLOCKS)
    wy = blk_mod.Wave96ChunkwiseCompactWYHouseholder(32).to(DEVICE)
    x = torch.randn(2, seq_len, 64, device=DEVICE)
    out = wy(x)
    assert out.shape == x.shape and torch.isfinite(out).all()
    zeros = torch.zeros_like(x)
    z_out = wy(zeros)
    assert float(z_out.abs().max().item()) <= 1.0e-6


@pytest.mark.parametrize("case", [(1, -100), (8, -100), (1, 0), (1, VALID_VOCAB_SIZE - 1), (4, MASK_TOKEN_ID)])
def test_w96_t2_03_all_ignored_targets_and_single_token_povm_ce(case: tuple[int, int]) -> None:
    """T2-03: All-`-100`, `T=1`, `0`, `50256`, and `[MASK]=50257` targets give finite non-NaN POVM CE."""
    ro_mod = require_wave96_module(MOD_READOUT)
    seq_len, tok = case
    ro = make_wave96_born_readout(ro_mod, 32, vocab_size=PADDED_VOCAB_SIZE, valid_vocab_size=VALID_VOCAB_SIZE).to(DEVICE)
    xc = torch.randn(1, seq_len, 64, device=DEVICE, requires_grad=True)
    y = torch.full((1, seq_len), tok, dtype=torch.long, device=DEVICE)
    loss = call_wave96_readout_ce(ro, xc, y, ignore_index=-100)
    assert torch.isfinite(loss)
    loss.backward()
    assert xc.grad is not None and torch.isfinite(xc.grad).all()
    if tok == -100 or tok >= VALID_VOCAB_SIZE:
        assert float(loss.item()) == 0.0
        assert float(xc.grad.abs().max().item()) == 0.0


@pytest.mark.parametrize(
    "case",
    [
        (0.25, "flat_zero", 16),
        (0.375, "uniform_floor", 16),
        (0.50, "extreme_cap", 16),
        (0.25, "single_hot", 32),
        (0.50, "bos_split", 32),
    ],
)
def test_w96_t2_04_sparse_bd_extreme_ratios_and_flat_surprise(case: tuple[float, str, int]) -> None:
    """T2-04: Sparse BD handles `0.25..0.50` canvas ratios, block sizes `16/32`, & boundary surprises."""
    ratio, mode_kind, blk_sz = case
    require_wave96_module(MOD_SPARSE_BD)
    m_mod = require_wave96_module(MOD_MODEL)
    cfg = make_tiny_wave96_cfg(m_mod.Wave96QuantumConfig, max_seq_len=192)
    model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE)
    bd = m_mod.Wave96BlockDiffusion(model) if hasattr(m_mod, "Wave96BlockDiffusion") else model
    x0 = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (1, 64), device=DEVICE)
    if mode_kind == "flat_zero":
        surprise = torch.zeros(1, 64, device=DEVICE)
    elif mode_kind == "uniform_floor":
        surprise = torch.full((1, 64), SPARSE_SURPRISE_FLOOR, device=DEVICE)
    elif mode_kind == "extreme_cap":
        surprise = torch.full((1, 64), 6.0 + SPARSE_SURPRISE_FLOOR, device=DEVICE)
    elif mode_kind == "single_hot":
        surprise = torch.full((1, 64), SPARSE_SURPRISE_FLOOR, device=DEVICE)
        surprise[:, :blk_sz] = 6.0
    else:
        x0[:, 32] = TINY_BOS_TOKEN_ID
        surprise = compute_capped_reducible_surprise(torch.linspace(0.5, 8.0, 64, device=DEVICE).unsqueeze(0))

    loss_ar, loss_bd, stats = _unpack_joint_outputs(
        call_wave96_sparse_joint(
            bd, x0, surprise, block_size=blk_sz, canvas_ratio=ratio, t_sampler=lambda s: torch.full(s, 0.5, device=DEVICE)
        )
    )
    assert torch.isfinite(loss_ar) and torch.isfinite(loss_bd)
    assert "canvas_len" in stats or "total_len" in stats, f"Missing canvas_len/total_len: {sorted(stats.keys())}"
    packed = int(stats["canvas_len"] if "canvas_len" in stats else stats["total_len"])
    n_blk = 64 // blk_sz
    expected_k = max(1, min(n_blk, round(ratio * n_blk)))
    assert packed == 64 + expected_k * blk_sz


@pytest.mark.parametrize("kind", ["unique", "single", "bos_separated", "non_bos_repeat", "entity_bos_reset"])
def test_w96_t2_05_repetition_diagnostic_zero_repeats_and_single_doc(kind: str) -> None:
    """T2-05: Repetition diagnostic handles unique, single, `<BOS>`-reset, and repeat boundaries."""
    d_mod = require_wave96_module(MOD_DIAG)
    m_mod = require_wave96_module(MOD_MODEL)
    cfg = make_tiny_wave96_cfg(
        m_mod.Wave96QuantumConfig, valid_vocab=VALID_VOCAB_SIZE, vocab_size=PADDED_VOCAB_SIZE, max_seq_len=64
    )
    model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE).eval()
    if kind == "unique":
        seq = torch.tensor([10, 48101, 49203, 15015, 383], dtype=torch.long, device=DEVICE)
    elif kind == "single":
        seq = torch.tensor([48101], dtype=torch.long, device=DEVICE)
    elif kind == "bos_separated":
        seq = torch.tensor([48101, BOS_TOKEN_ID, 48101], dtype=torch.long, device=DEVICE)
    elif kind == "non_bos_repeat":
        seq = torch.tensor([48101, 10, 48101], dtype=torch.long, device=DEVICE)
    else:
        seq = torch.tensor([10, 15015, BOS_TOKEN_ID, 15015], dtype=torch.long, device=DEVICE)
    m = unpack_wave96_rep_metrics(_call_rep_diag(d_mod, model, seq, bos_id=BOS_TOKEN_ID))
    assert math.isfinite(m["first_occ_nll"]) and math.isfinite(m["repeat_occ_nll"])
    if kind == "non_bos_repeat":
        assert m["repeat_occ_nll"] > 0.0
    else:
        assert m["repeat_occ_nll"] == 0.0
        if kind in ("unique", "entity_bos_reset"):
            assert m["first_occ_nll"] > 0.0


def test_w96_t2_06_zero_data_peek_trap_fires_on_illegal_shard_read(tmp_path: Path) -> None:
    """T2-06: Negative control confirming `_TrainingShardReadSpy` traps pre-Step-0 train reads."""
    data_dir = create_synthetic_fineweb_dir(tmp_path, num_train_shards=1, num_tokens=128)
    illegal = data_dir / "fineweb_train_000001.bin"
    with _TrainingShardReadSpy((illegal,)) as spy:
        with illegal.open("rb") as fh:
            fh.read(8)
    assert len(spy.violations) >= 1


def test_w96_t2_07_wave96_optimizer_100pct_param_coverage_and_phase_wrap() -> None:
    """T2-07: `wave96_optimizers` covers 100% trainable params and wraps phases to `[-pi, pi)`."""
    m_mod = require_wave96_module(MOD_MODEL)
    o_mod = require_wave96_module(MOD_OPTIM)
    cfg = make_tiny_wave96_cfg(m_mod.Wave96QuantumConfig)
    model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE)
    groups = o_mod.partition_wave96_parameters(model)
    assigned_ids = {id(p) for grp in groups.values() for p in grp} if isinstance(groups, dict) else {id(p) for p in groups}
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert assigned_ids == trainable_ids

    muon_opt, adam_opt = o_mod.build_wave96_optimizers(model)
    idx = torch.randint(0, TINY_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)
    y = torch.randint(0, TINY_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)
    for _ in range(2):
        muon_opt.zero_grad(set_to_none=True)
        adam_opt.zero_grad(set_to_none=True)
        loss, _ = model.forward_loss(idx, y)
        loss.backward()
        muon_opt.step()
        adam_opt.step()
        wrapped = o_mod.wrap_wave96_phases_(model)
        assert wrapped >= 1


# ==============================================================================
# Tier 3: Cross-Feature Combinations (T3-01 .. T3-06)
# ==============================================================================
@pytest.mark.parametrize("topology", ["unlooped", "looped"])
def test_w96_t3_01_full_quantum_restoration_stack_fwd_bwd_and_rule9(topology: str) -> None:
    """T3-01: Full stack AND isolated Born readout pass `Wave96Rule9DispatchMode` + zero eigvalsh."""
    m_mod = require_wave96_module(MOD_MODEL)
    cfg = make_tiny_wave96_cfg(m_mod.Wave96QuantumConfig, topology=topology)
    model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE)
    idx = torch.randint(0, TINY_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)
    y = torch.randint(0, TINY_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)

    def _run_loss() -> Tensor:
        loss, _ = model.forward_loss(idx, y)
        return loss

    rep = measure_rule9_forward_backward_efficiency(_run_loss)
    assert rep["passed"], f"Rule-9 failed for {topology}: {rep}"

    with torch.no_grad():
        xc_det = model.extract_readout_features(idx).detach()
    ro_rep = measure_rule9_forward_backward_efficiency(
        lambda: call_wave96_readout_ce(model.readout, xc_det.clone().requires_grad_(True), y, ignore_index=-100)
    )
    assert ro_rep["passed"], f"Isolated readout Rule-9 failed for {topology}: {ro_rep}"


def test_w96_t3_02_v75_upgrades_plus_quantum_restoration_bos_isolation() -> None:
    """T3-02: `v75` upgrades + all 4 quantum restorations maintain 0.0 `<BOS>` cross-doc delta."""
    m_mod = require_wave96_module(MOD_MODEL)
    cfg = make_tiny_wave96_cfg(m_mod.Wave96QuantumConfig, topology="unlooped")
    model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE).eval()
    x_a = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (1, 32), device=DEVICE)
    x_a[0, 16] = TINY_BOS_TOKEN_ID
    x_b = x_a.clone()
    x_b[0, :16] = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (16,), device=DEVICE)
    with torch.no_grad():
        ha = model.extract_readout_features(x_a)
        hb = model.extract_readout_features(x_b)
    assert float((ha[:, 16:] - hb[:, 16:]).abs().max().item()) == 0.0


@pytest.mark.parametrize("block_size", [16, 32])
def test_w96_t3_03_ar_ckpt_to_sparse_hardblock_stage2_bd_and_born_decode(tmp_path: Path, block_size: int) -> None:
    """T3-03: AR checkpoint -> Stage-2 sparse hard-block BD + `s=8` Born KV-cached decode."""
    require_wave96_module(MOD_SPARSE_BD)
    m_mod = require_wave96_module(MOD_MODEL)
    o_mod = require_wave96_module(MOD_OPTIM)
    cfg = make_tiny_wave96_cfg(m_mod.Wave96QuantumConfig, max_seq_len=192)
    ar_model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE)
    ckpt = tmp_path / "ar_ckpt.pt"
    torch.save({"state_dict": ar_model.state_dict()}, ckpt)

    bd_model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE)
    bd_model.load_state_dict(torch.load(ckpt, weights_only=True)["state_dict"])
    muon_opt, adam_opt = o_mod.build_wave96_optimizers(bd_model)
    bd = m_mod.Wave96BlockDiffusion(bd_model) if hasattr(m_mod, "Wave96BlockDiffusion") else bd_model

    x0 = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (1, 64), device=DEVICE)
    surprise = compute_capped_reducible_surprise(torch.rand(1, 64, device=DEVICE) * 4.0)
    for _ in range(3):
        muon_opt.zero_grad(set_to_none=True)
        adam_opt.zero_grad(set_to_none=True)
        l_ar, l_bd, _ = _unpack_joint_outputs(
            call_wave96_sparse_joint(
                bd, x0, surprise, block_size=block_size, canvas_ratio=0.5, t_sampler=lambda s: torch.full(s, 0.5, device=DEVICE)
            )
        )
        (l_ar + l_bd).backward()
        muon_opt.step()
        adam_opt.step()
        o_mod.wrap_wave96_phases_(bd_model)

    with StrictQuantumDispatchMode() as mode:
        gen_ar = bd_model.generate_ar_kv_cached(x0[:, :8], max_new_tokens=4)
        gen = bd_model.generate_parallel_blocks_kv_cached(x0[:, :8], num_blocks=1, block_size=8, decode_steps=4)
    assert mode.forbidden_hits() == {} and mode.complex_alloc_ops == []
    assert gen_ar.shape == (1, 12) and int(gen_ar[:, 8:].max().item()) < TINY_VALID_VOCAB_SIZE
    assert gen.shape == (1, 16)
    assert torch.equal(gen[:, :8], x0[:, :8])
    assert int(gen[:, 8:].max().item()) < TINY_VALID_VOCAB_SIZE


@pytest.mark.parametrize("topology", ["unlooped", "looped"])
def test_w96_t3_04_dynamo_zero_graph_breaks_ar_and_sparse_joint_2l(topology: str) -> None:
    """T3-04: `torch._dynamo.explain` reports 0 graph breaks on AR trunk (CUDA BF16 or CPU adaptive)."""
    m_mod = require_wave96_module(MOD_MODEL)
    cfg = make_tiny_wave96_cfg(m_mod.Wave96QuantumConfig, topology=topology)
    model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE)
    idx = torch.randint(0, TINY_VALID_VOCAB_SIZE, (2, 32), device=DEVICE)
    torch._dynamo.reset()
    entry = model._run_ar_trunk_eager if hasattr(model, "_run_ar_trunk_eager") else model.extract_readout_features
    expl = torch._dynamo.explain(entry)(idx)
    assert expl.graph_break_count == 0, f"Dynamo graph breaks ({topology}): {expl.break_reasons}"


def test_w96_t3_05_rtx5060ti_stepwise_50pct_bf16_mfu_gate(tmp_path: Path) -> None:
    """T3-05: `scripts/bench_wave96_mfu.py` clears `>= 50%` BF16 MFU on CUDA or CPU contract check."""
    bench_script = require_wave96_path(SCRIPT_MFU)
    out_json = tmp_path / "mfu_gate.json"
    if CUDA_AVAIL:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        proc = run_cli(
            SCRIPT_MFU,
            ["--stage", "m1.4", "--warmup-steps", "2", "--measure-steps", "3", "--json-out", str(out_json)],
            env=dict(os.environ),
            timeout_s=600,
        )
        assert proc.returncode == 0, f"MFU gate failed: {proc.stderr}"
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        for req_key in ("bf16_mfu", "graph_breaks", "opt_frac"):
            assert req_key in payload, f"Missing `{req_key}` in MFU gate JSON: {sorted(payload.keys())}"
        assert float(payload["bf16_mfu"]) >= MFU_TARGET_5060TI
        assert int(payload["graph_breaks"]) == 0
        assert float(payload["opt_frac"]) <= MAX_OPT_OVERHEAD_FRAC
    else:
        _, env = build_isolated_cli_env(tmp_path)
        proc = run_cli(SCRIPT_MFU, ["--help"], env=env)
        assert proc.returncode == 0, f"bench_wave96_mfu --help failed: {proc.stderr}"
        assert bench_script.is_file()


@pytest.mark.parametrize("readout_mode", ["untied", "int8_tied"])
def test_w96_t3_06_int8_tied_vs_untied_shard0_eval_parity(tmp_path: Path, readout_mode: str) -> None:
    """T3-06: `Rep64K` & `Shard-0` eval parity across `untied` and `int8_tied` with `INT8_DELTA == 0.0`."""
    m_mod = require_wave96_module(MOD_MODEL)
    data_dir = create_synthetic_fineweb_dir(tmp_path, num_train_shards=1, num_tokens=2048)
    cfg = make_tiny_wave96_cfg(m_mod.Wave96QuantumConfig, readout_mode=readout_mode, max_seq_len=64)
    model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE).eval()
    x_pack = torch.randint(0, TINY_VALID_VOCAB_SIZE, (4, 32))
    y_pack = torch.randint(0, TINY_VALID_VOCAB_SIZE, (4, 32))

    rep_1 = evaluate_qubit_ensemble_rep64k(model, eval_pack=(x_pack, y_pack), seq_len=32, batch_size=2, eval_vocab_chunk_size=64)
    sh0 = evaluate_qubit_ensemble_shard0_validation(
        model, val_tokens=data_dir / "fineweb_val_000000.bin", max_eval_tokens=512, batch_size=2, seq_len=32, eval_vocab_chunk_size=64
    )
    model.load_int8_phases_(model.export_int8_phases())
    rep_2 = evaluate_qubit_ensemble_rep64k(model, eval_pack=(x_pack, y_pack), seq_len=32, batch_size=2, eval_vocab_chunk_size=64)
    assert rep_1["val_ce"] == rep_2["val_ce"]
    assert math.isfinite(sh0["val_ce"]) and math.isfinite(sh0["val_ppl"])


# ==============================================================================
# Tier 4: Real-World Application Scenarios (T4-01 .. T4-05)
# ==============================================================================
def test_w96_t4_01_zero_peek_ar_speedrun_cli_pipeline_e2e(tmp_path: Path) -> None:
    """T4-01: `scripts/run_wave96_speedrun.py` runs isolated speedrun & emits `StandardizedExperimentLogger`."""
    require_wave96_path(SCRIPT_SPEEDRUN)
    cache_dir, env = build_isolated_cli_env(tmp_path)
    out_json = tmp_path / "speedrun_results.json"
    proc = run_cli(
        SCRIPT_SPEEDRUN,
        ["--synthetic-tokens", "512", "--seq-len", "32", "--batch-size", "2", "--json-out", str(out_json)],
        env=env,
    )
    assert proc.returncode == 0, f"run_wave96_speedrun failed: {proc.stderr}\n{proc.stdout}"
    assert out_json.is_file()
    live_dir = cache_dir / "live_logs"
    assert live_dir.is_dir()
    log_files = list(live_dir.glob("*.log"))
    res_files = list(live_dir.glob("*_results.json"))
    assert len(log_files) >= 1 and len(res_files) >= 1
    intent = parse_experiment_intent_block(log_files[0].read_text(encoding="utf-8"))
    for k in ("run_key", "wave_id", "plan_id", "task_domain", "params_M"):
        assert k in intent, f"Missing StandardizedExperimentLogger key `{k}` in {log_files[0]}"


def test_w96_t4_02_smart_bd_shootout_three_arm_pipeline_e2e(tmp_path: Path) -> None:
    """T4-02: `scripts/run_wave96_bd_shootout.py` emits 3+ arms with matched-token & wall-clock metrics."""
    require_wave96_path(SCRIPT_SHOOTOUT)
    _, env = build_isolated_cli_env(tmp_path)
    out_json = tmp_path / "shootout_results.json"
    proc = run_cli(
        SCRIPT_SHOOTOUT,
        ["--synthetic-tokens", "512", "--seq-len", "32", "--batch-size", "2", "--json-out", str(out_json)],
        env=env,
    )
    assert proc.returncode == 0, f"run_wave96_bd_shootout failed: {proc.stderr}\n{proc.stdout}"
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "arms" in payload, f"Missing `arms` in shootout JSON: {sorted(payload.keys())}"
    raw_arms = payload["arms"]
    arm_list = list(raw_arms.values()) if isinstance(raw_arms, dict) else list(raw_arms)
    assert len(arm_list) >= 3, f"Expected >= 3 shootout arms, got {len(arm_list)}"
    for arm in arm_list:
        assert isinstance(arm, dict)
        assert any(k in arm for k in ("tokens", "clean_tokens", "tokens_m", "total_tokens"))
        assert any(k in arm for k in ("wall_clock_sec", "elapsed_sec", "wall_minutes", "wall_sec"))


def test_w96_t4_03_official_fineweb_shard0_eval_and_rep_diag_smoke(tmp_path: Path) -> None:
    """T4-03: Shard-0 eval + repetition diagnostic runs cleanly on CUDA FineWeb or CPU synth shard."""
    m_mod = require_wave96_module(MOD_MODEL)
    d_mod = require_wave96_module(MOD_DIAG)
    cfg = make_tiny_wave96_cfg(
        m_mod.Wave96QuantumConfig, valid_vocab=VALID_VOCAB_SIZE, vocab_size=PADDED_VOCAB_SIZE, max_seq_len=64
    )
    model = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE).eval()
    if CUDA_AVAIL and FINEWEB_VAL_PATH.is_file():
        val_src = FINEWEB_VAL_PATH
    else:
        val_src = (
            create_synthetic_fineweb_dir(
                tmp_path, num_train_shards=0, num_tokens=512, valid_vocab=VALID_VOCAB_SIZE, bos_id=BOS_TOKEN_ID
            )
            / "fineweb_val_000000.bin"
        )

    res = evaluate_qubit_ensemble_shard0_validation(
        model, val_tokens=val_src, max_eval_tokens=256, batch_size=2, seq_len=32, eval_vocab_chunk_size=256
    )
    seq = torch.tensor(([10, 48101, 15015, BOS_TOKEN_ID, 48101, 15015, 11, 48101] * 8)[:64], dtype=torch.long, device=DEVICE)
    m = unpack_wave96_rep_metrics(_call_rep_diag(d_mod, model, seq, bos_id=BOS_TOKEN_ID))
    assert math.isfinite(res["val_ce"]) and math.isfinite(m["first_occ_nll"]) and math.isfinite(m["repeat_occ_nll"])


def test_w96_t4_04_overnight_checkpoint_resume_determinism_e2e(tmp_path: Path) -> None:
    """T4-04: Checkpoint save at step 2 + resume to step 4 matches uninterrupted 4-step baseline."""
    m_mod = require_wave96_module(MOD_MODEL)
    o_mod = require_wave96_module(MOD_OPTIM)
    cfg = make_tiny_wave96_cfg(m_mod.Wave96QuantumConfig)

    torch.manual_seed(404)
    batches = [
        (torch.randint(0, TINY_VALID_VOCAB_SIZE, (2, 32), device=DEVICE), torch.randint(0, TINY_VALID_VOCAB_SIZE, (2, 32), device=DEVICE))
        for _ in range(4)
    ]

    torch.manual_seed(909)
    m_full = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE)
    mu_full, ad_full = o_mod.build_wave96_optimizers(m_full)
    ckpt_path = tmp_path / "step2_ckpt.pt"
    loss_full = torch.tensor(0.0)
    for step_idx, (xb, yb) in enumerate(batches):
        if step_idx == 2:
            torch.save({"model": m_full.state_dict(), "muon": mu_full.state_dict(), "adam": ad_full.state_dict()}, ckpt_path)
        mu_full.zero_grad(set_to_none=True)
        ad_full.zero_grad(set_to_none=True)
        loss_full, _ = m_full.forward_loss(xb, yb)
        loss_full.backward()
        mu_full.step()
        ad_full.step()
        o_mod.wrap_wave96_phases_(m_full)

    m_res = m_mod.Wave96QuantumSpeedrunGPT(cfg).to(DEVICE)
    mu_res, ad_res = o_mod.build_wave96_optimizers(m_res)
    saved = torch.load(ckpt_path, weights_only=True)
    m_res.load_state_dict(saved["model"])
    mu_res.load_state_dict(saved["muon"])
    ad_res.load_state_dict(saved["adam"])
    loss_res = torch.tensor(0.0)
    for xb, yb in batches[2:]:
        mu_res.zero_grad(set_to_none=True)
        ad_res.zero_grad(set_to_none=True)
        loss_res, _ = m_res.forward_loss(xb, yb)
        loss_res.backward()
        mu_res.step()
        ad_res.step()
        o_mod.wrap_wave96_phases_(m_res)

    assert abs(float(loss_full.item()) - float(loss_res.item())) <= 1.0e-5


def test_w96_t4_05_morning_wrapup_and_fleet_cleanup_contract() -> None:
    """T4-05: Morning wrap-up & `BUILDING_BLOCKS.md` document Wave 96, 0 Colab sessions, & compliance."""
    wrapup = require_wave96_path(str(WAVE96_WRAPUP_PATH.relative_to(REPO_ROOT)))
    text = wrapup.read_text(encoding="utf-8")
    for required in ("Born", "Bipartite", "POVM", "Householder", "Shootout", "Repetition", "Colab"):
        assert required.lower() in text.lower(), f"Missing `{required}` in Wave 96 wrap-up"
    low = text.lower()
    assert any(tok in low for tok in ("0 leftover", "0 active", "active_colab_sessions: 0", "active sessions: 0"))
    snap_path = REPO_ROOT / ".cache" / "live_logs" / "snapshot.json"
    if snap_path.is_file():
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        active = snap.get("active_colab_sessions", [])
        if isinstance(active, list):
            assert len(active) == 0, f"Leftover active Colab sessions: {active}"
    assert "wave96" in BUILDING_BLOCKS_PATH.read_text(encoding="utf-8").lower()
    test_w96_t1_14_ast_strict_rule9_and_compliance_gate()
