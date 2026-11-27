"""Comprehensive Unit & CUDA Tests for M1: Int8 Phase Lift, Zero-Data-Peek Readout, & Chunked Evaluators."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from qdlblocks.benchmarks.autograd_efficiency_auditor import audit_chunked_nll_autograd_efficiency
from qdlblocks.benchmarks.qubit_ensemble_eval import (
    FINEWEB_HEADER_INT32_COUNT,
    FINEWEB_MAGIC_HEADER,
    evaluate_qubit_ensemble_rep64k,
    evaluate_qubit_ensemble_shard0_validation,
)
from qdlblocks.benchmarks.zero_ppmi_byte_pair_cholesky_lab import build_zero_data_bpe_rank_zipf_prior
from qdlblocks.layers.qubit_phase_lift import (
    Int8EquatorialPhaseTable,
    QubitEnsembleReadIn,
    QubitEnsembleReadout,
    QubitPhaseLiftConfig,
    QubitReadoutConfig,
)
from qdlblocks.optim.muon import StiefelMuon, collect_named_complex_muon_pairs

# ==============================================================================
# Top-of-File Named Constants (Rule 7)
# ==============================================================================
TEST_VOCAB_SIZE: int = 512
TEST_VALID_VOCAB_SIZE: int = 500
TEST_BOS_ID: int = 499
FORBIDDEN_READIN_OPS: frozenset[str] = frozenset(
    {
        "aten.exp",
        "aten._softmax",
        "aten._log_softmax",
        "aten.logsumexp",
        "aten.relu",
        "aten.sigmoid",
        "aten.tanh",
        "aten.softplus",
        "aten.clamp_min",
    }
)


class _StrictDtypeAndOpAuditMode(TorchDispatchMode):
    """Track all ATen op names and reject any `torch.complex64` / `torch.complex128` tensor outputs."""

    def __init__(self) -> None:
        super().__init__()
        self.op_names: list[str] = []
        self.complex_ops: list[str] = []

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        schema = getattr(getattr(func, "_schema", None), "name", str(func))
        base = schema.split("::")[-1].split(".")[0]
        pkt = f"aten.{base}"
        self.op_names.append(pkt)
        out = func(*args, **(kwargs or {}))
        outs = out if isinstance(out, (tuple, list)) else (out,)
        for item in outs:
            if isinstance(item, torch.Tensor) and item.dtype in (torch.complex64, torch.complex128):
                self.complex_ops.append(pkt)
        return out


class _ToyQubitEnsembleLM(nn.Module):
    """Minimal ReadIn + Readout wrapper exposing the evaluator duck-typed interface."""

    def __init__(self, read_in: QubitEnsembleReadIn, readout: QubitEnsembleReadout) -> None:
        super().__init__()
        self.cfg = read_in.cfg
        self.read_in = read_in
        self.readout = readout

    def prepare_eval_cache(self) -> None:
        self.readout.prepare_eval_cache(self.read_in.phase_table, read_in=self.read_in)

    def extract_readout_features(self, idx: torch.Tensor) -> torch.Tensor:
        psi_re, psi_im, _, _ = self.read_in(idx)
        return self.readout.extract_readout_features(psi_re, psi_im)

    def eval_chunked_logits_loss_top1(
        self,
        h_read: torch.Tensor,
        targets: torch.Tensor,
        eval_chunk_size: int = 4096,
    ) -> tuple[float, float, int]:
        return self.readout.eval_chunked_logits_loss_top1(h_read, targets, eval_chunk_size=eval_chunk_size)


def _explicit_kronecker_lift(phi_reg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference recursive tensor product of 1-qubit states `(1 + e^{i phi})/sqrt(2)` (big-endian)."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    k = phi_reg.size(-1)
    re = torch.ones_like(phi_reg[..., :1])
    im = torch.zeros_like(phi_reg[..., :1])
    for j in range(k):
        c = torch.cos(phi_reg[..., j : j + 1]) * inv_sqrt2
        s = torch.sin(phi_reg[..., j : j + 1]) * inv_sqrt2
        re0, im0 = re * inv_sqrt2, im * inv_sqrt2
        re1 = re * c - im * s
        im1 = re * s + im * c
        re = torch.stack([re0, re1], dim=-1).flatten(-2)
        im = torch.stack([im0, im1], dim=-1).flatten(-2)
    return re, im


def test_int8_phase_table_wrap_export_load_and_circular_ste() -> None:
    """Verify FP32 master storage, lossless int8 round-trip over [-128,127], S^1 wrap, and STE grad at +-pi."""
    table = Int8EquatorialPhaseTable(vocab_size=256, num_phases=4)
    assert table.phase_fp32.dtype == torch.float32

    all_q = torch.arange(-128, 128, dtype=torch.int8).unsqueeze(1).expand(256, 4).contiguous()
    table.load_int8_(all_q)
    exported = table.export_int8()
    assert exported.dtype == torch.int8
    assert torch.equal(exported, all_q)

    with torch.no_grad():
        table.phase_fp32[0].fill_(math.pi - 1.0e-5)
        table.phase_fp32[1].fill_(-math.pi + 1.0e-5)
        table.phase_fp32[2].fill_(3.25 * math.pi)
        table.phase_fp32[3].fill_(-2.5 * math.pi)
    q_edge = table.export_int8()
    assert int(q_edge[0, 0].item()) == -128
    assert int(q_edge[1, 0].item()) == -128

    table.wrap_phases_()
    assert float(table.phase_fp32.min().item()) >= -math.pi
    assert float(table.phase_fp32.max().item()) < math.pi

    table.zero_grad()
    idx = torch.tensor([[0, 1]], dtype=torch.long)
    phi_ste = table(idx)
    assert phi_ste.dtype == torch.float32
    loss = (1.0 - torch.cos(phi_ste)).sum()
    loss.backward()
    grad = table.phase_fp32.grad
    assert grad is not None
    assert torch.isfinite(grad[:2]).all()
    assert float(grad[:2].abs().min().item()) > 0.0

    with torch.no_grad():
        before = table.phase_fp32[0, 0].item()
        table.phase_fp32[0, 0].sub_(1.0e-3)
        assert table.phase_fp32[0, 0].item() != before


@pytest.mark.parametrize("k_qubits,num_regs", [(2, 32), (4, 16)])
def test_readin_path_a_kronecker_exact_amplitudes_unit_norm_and_bos_smear(k_qubits: int, num_regs: int) -> None:
    """Verify Path A Kronecker lift matches explicit tensor product, preserves unit norm, and obeys <BOS> smear."""
    cfg_nosmear = QubitPhaseLiftConfig(
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        num_phases=num_regs * k_qubits,
        num_registers=num_regs,
        qubits_per_register=k_qubits,
        subspace_dim=1 << k_qubits,
        lift_mode="kronecker",
        bigram_smear_init=0.0,
        bos_token_id=TEST_BOS_ID,
    )
    read_in = QubitEnsembleReadIn(cfg_nosmear)
    idx = torch.randint(0, TEST_VALID_VOCAB_SIZE - 1, (2, 8))
    psi_re, psi_im, z_re, z_im = read_in(idx)
    assert psi_re.dtype == torch.bfloat16 and psi_re.is_contiguous()
    assert psi_im.dtype == torch.bfloat16 and psi_im.is_contiguous()
    assert z_re.dtype == torch.bfloat16 and z_im.dtype == torch.bfloat16
    assert psi_re.shape == (2, 8, num_regs, 1 << k_qubits)

    norms = (psi_re.float().square() + psi_im.float().square()).sum(dim=-1).sqrt()
    assert torch.allclose(norms, torch.ones_like(norms), atol=2.0e-2)

    phi_ste = read_in.phase_table(idx).view(2, 8, num_regs, k_qubits)
    ref_re, ref_im = _explicit_kronecker_lift(phi_ste)
    assert torch.allclose(psi_re.float(), ref_re, atol=1.5e-2)
    assert torch.allclose(psi_im.float(), ref_im, atol=1.5e-2)

    cfg_smear = QubitPhaseLiftConfig(
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        num_phases=num_regs * k_qubits,
        num_registers=num_regs,
        qubits_per_register=k_qubits,
        subspace_dim=1 << k_qubits,
        lift_mode="kronecker",
        bigram_smear_init=0.20,
        bos_token_id=TEST_BOS_ID,
    )
    read_in_s = QubitEnsembleReadIn(cfg_smear, phase_table=read_in.phase_table)
    idx_bos = idx.clone()
    idx_bos[:, 3] = TEST_BOS_ID
    psi_bos_re, _, _, _ = read_in(idx_bos)
    s_re, s_im, _, _ = read_in_s(idx_bos)
    s_norms = (s_re.float().square() + s_im.float().square()).sum(dim=-1).sqrt()
    assert torch.allclose(s_norms, torch.ones_like(s_norms), atol=2.0e-2)
    assert torch.allclose(s_re[:, 0], psi_bos_re[:, 0], atol=1.0e-2)
    assert torch.allclose(s_re[:, 3], psi_bos_re[:, 3], atol=1.0e-2)
    assert not torch.allclose(s_re[:, 2], psi_bos_re[:, 2], atol=1.0e-3)


def test_readin_path_b_double_phase_interference_and_stiefel_muon() -> None:
    """Verify Path B destructive interference (phi_2j - phi_2j+1 = pi -> z_j = 0) and StiefelMuon pairing."""
    cfg = QubitPhaseLiftConfig(
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        num_phases=64,
        num_registers=32,
        qubits_per_register=2,
        subspace_dim=4,
        lift_mode="double_phase_stiefel",
        bos_token_id=TEST_BOS_ID,
    )
    read_in = QubitEnsembleReadIn(cfg)
    with torch.no_grad():
        read_in.phase_table.phase_fp32[10, 0::2] = 0.5
        read_in.phase_table.phase_fp32[10, 1::2] = 0.5 + math.pi
        read_in.phase_table.phase_fp32[11, 0::2] = 0.25
        read_in.phase_table.phase_fp32[11, 1::2] = 0.25
        read_in.phase_table.phase_fp32[12, :32:2] = 0.5
        read_in.phase_table.phase_fp32[12, 1:32:2] = 0.5 + math.pi
        read_in.phase_table.phase_fp32[12, 32::2] = 0.25
        read_in.phase_table.phase_fp32[12, 33::2] = 0.25

    idx = torch.tensor([[10, 11, 12, 7]], dtype=torch.long)
    psi_re, psi_im, z_re, z_im = read_in(idx)
    assert psi_re.shape == (1, 4, 32, 4)
    assert z_re.shape == (1, 4, 32)
    assert z_re.dtype == torch.bfloat16 and psi_re.dtype == torch.bfloat16
    assert float(z_re[0, 0].abs().max().item()) < 2.0e-2
    assert float(z_im[0, 0].abs().max().item()) < 2.0e-2
    assert float(z_re[0, 2, :16].abs().max().item()) < 2.0e-2
    z1_mag = (z_re[0, 1].float().square() + z_im[0, 1].float().square()).sqrt()
    assert torch.allclose(z1_mag, torch.ones_like(z1_mag), atol=2.0e-2)

    norms = (psi_re[:, 1:].float().square() + psi_im[:, 1:].float().square()).sum(dim=-1).sqrt()
    assert torch.allclose(norms, torch.ones_like(norms), atol=2.0e-2)

    w_re = read_in.lift_strategy.stiefel_lift.weight_re.float()
    w_im = read_in.lift_strategy.stiefel_lift.weight_im.float()
    w_c = torch.complex(w_re, w_im)
    gram = w_c.mH @ w_c
    err = (gram - torch.eye(32)).abs().max().item()
    assert err < 1.0e-4

    pairs, assigned = collect_named_complex_muon_pairs(read_in, as_tuples=False)
    assert len(pairs) == 2
    assert id(read_in.lift_strategy.stiefel_lift.weight_re) in assigned
    opt = StiefelMuon(pairs, lr=0.01, is_complex_pair_group=True)
    loss = (psi_re.float().square() + psi_im.float().square()).mean() + psi_re.float().mean()
    loss.backward()
    opt.step()


@pytest.mark.parametrize("lift_mode", ["kronecker", "double_phase_stiefel"])
def test_readin_zero_complex64_and_zero_forbidden_ops(lift_mode: str) -> None:
    """Verify zero complex64/128 allocs and zero exp/softmax/relu/sigmoid/tanh/softplus in ReadIn."""
    cfg = QubitPhaseLiftConfig(
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        num_phases=64,
        num_registers=32,
        qubits_per_register=2,
        subspace_dim=4,
        lift_mode=lift_mode,  # type: ignore[arg-type]
        bos_token_id=TEST_BOS_ID,
    )
    read_in = QubitEnsembleReadIn(cfg)
    idx = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 16))
    with _StrictDtypeAndOpAuditMode() as mode:
        psi_re, psi_im, z_re, z_im = read_in(idx)
        loss = psi_re.float().sum() + psi_im.float().sum() + z_re.float().sum() + z_im.float().sum()
        loss.backward()

    assert mode.complex_ops == [], f"Unexpected complex64/128 ops: {mode.complex_ops}"
    bad_ops = [op for op in mode.op_names if op in FORBIDDEN_READIN_OPS]
    assert bad_ops == [], f"Forbidden nonlinearities detected in ReadIn: {bad_ops}"


@pytest.mark.parametrize(
    "readout_mode,ce_mode",
    [
        ("parseval_proto", "compiled_m4"),
        ("grouped_coincidence", "compiled_m4"),
        ("grouped_coincidence", "poly_born"),
        ("coupled_proto", "compiled_m4"),
    ],
)
def test_readout_all_modes_forward_backward_and_eval_parity(readout_mode: str, ce_mode: str) -> None:
    """Verify forward/backward grads, ignore_index handling, and chunked eval parity (<1e-3 nats) across modes."""
    torch.manual_seed(7)
    lift_cfg = QubitPhaseLiftConfig(
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        num_phases=64,
        num_registers=16,
        qubits_per_register=2,
        subspace_dim=4,
        lift_mode="double_phase_stiefel",
        bos_token_id=TEST_BOS_ID,
    )
    ro_cfg = QubitReadoutConfig(
        readout_mode=readout_mode,  # type: ignore[arg-type]
        num_registers=16,
        subspace_dim=4,
        rays_per_register=4,
        num_groups=4,
        num_prototypes=32,
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        eval_chunk_size=128,
        train_chunk_size=8,
        d_bot=lift_cfg.bottleneck_dim,
        coincidence_ce_mode=ce_mode,  # type: ignore[arg-type]
    )
    read_in = QubitEnsembleReadIn(lift_cfg)
    readout = QubitEnsembleReadout(ro_cfg, phase_table=read_in.phase_table, read_in=read_in)
    idx = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 10))
    targets = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 10))
    targets[0, :2] = -100

    psi_re, psi_im, _, _ = read_in(idx)
    psi_re = psi_re.detach().requires_grad_(True)
    psi_im = psi_im.detach().requires_grad_(True)

    loss, metrics = readout.forward_loss(psi_re, psi_im, targets, phase_table=read_in.phase_table, read_in=read_in)
    assert torch.isfinite(loss)
    assert float(metrics["zipf_batches_seen"].item()) == 1.0
    loss.backward()
    assert psi_re.grad is not None and torch.isfinite(psi_re.grad).all() and float(psi_re.grad.abs().sum()) > 0.0
    assert psi_im.grad is not None and torch.isfinite(psi_im.grad).all()
    if readout_mode == "coupled_proto":
        assert read_in.phase_table.phase_fp32.grad is not None
        assert float(read_in.phase_table.phase_fp32.grad.abs().sum()) > 0.0

    # Verify all-ignored edge case returns 0 cleanly
    all_ignored = torch.full_like(targets, -100)
    z_loss, _ = readout.forward_loss(psi_re.detach(), psi_im.detach(), all_ignored, phase_table=read_in.phase_table, read_in=read_in)
    assert float(z_loss.item()) == 0.0

    # Verify eval_chunked_logits_loss_top1 parity against explicit full-vocab logits
    readout.eval()
    readout.prepare_eval_cache(read_in.phase_table, read_in=read_in)
    with torch.no_grad():
        h_read = readout.extract_readout_features(psi_re.detach(), psi_im.detach())
        nll_sum, top1_hits, n_valid = readout.eval_chunked_logits_loss_top1(h_read, targets, eval_chunk_size=128)
        explicit_lg = readout.compute_explicit_logits(h_read, phase_table=read_in.phase_table, read_in=read_in)
        valid_mask = (targets >= 0) & (targets < TEST_VALID_VOCAB_SIZE)
        ref_ce = float(F.cross_entropy(explicit_lg[valid_mask], targets[valid_mask], reduction="mean").item())
        ref_hits = float((explicit_lg[valid_mask].argmax(dim=-1) == targets[valid_mask]).sum().item())
    assert n_valid == int(valid_mask.sum().item())
    assert abs((nll_sum / n_valid) - ref_ce) < 1.0e-3
    assert top1_hits == ref_hits


def test_readout_rule9_autograd_efficiency_audit() -> None:
    """Enforce Rule-9 single-pass bwd/fwd ratios and zero exp ops in custom chunked CE autograd functions."""
    from qdlblocks.layers.qubit_phase_lift import (
        _GroupedCoincidenceBornChunkedCEFn,
        _GroupedM4CoincidenceChunkedCEFn,
        _ParsevalProtoChunkedCEFn,
    )

    n_tok, d_read, v_act, g_num = 32, 64, TEST_VALID_VOCAB_SIZE, 4
    y_flat = torch.randint(0, v_act, (n_tok,))
    h_flat = F.normalize(torch.randn(n_tok, d_read), dim=-1).to(torch.bfloat16).requires_grad_(True)
    w_cent = torch.randn(v_act, d_read, dtype=torch.bfloat16, requires_grad=True)
    prior = torch.zeros(v_act, dtype=torch.float32, requires_grad=True)

    rep_parseval = audit_chunked_nll_autograd_efficiency(
        lambda: _ParsevalProtoChunkedCEFn.apply(h_flat, w_cent, y_flat, prior, (11.84, 0.25, 16)),
        fn_name="_ParsevalProtoChunkedCEFn",
        num_chunks=2,
        forbid_exponential_ops=False,
    )
    assert rep_parseval.passed, f"Rule-9 audit failed for _ParsevalProtoChunkedCEFn: {rep_parseval}"

    h_m = (F.normalize(torch.randn(g_num, n_tok, d_read // g_num), dim=-1) * 0.5).to(torch.bfloat16).requires_grad_(True)
    w_m = (F.normalize(torch.randn(g_num, v_act, d_read // g_num), dim=-1) * 0.5).to(torch.bfloat16).requires_grad_(True)
    scalars = (11.84, 0.0, 0.25, 0.22, 0.14, 4.0, 0.5)
    rep_m4 = audit_chunked_nll_autograd_efficiency(
        lambda: _GroupedM4CoincidenceChunkedCEFn.apply(h_m, w_m, y_flat, prior, scalars, 16),
        fn_name="_GroupedM4CoincidenceChunkedCEFn",
        num_chunks=2,
        forbid_exponential_ops=False,
    )
    assert rep_m4.passed, f"Rule-9 audit failed for _GroupedM4CoincidenceChunkedCEFn: {rep_m4}"

    povm_theta = torch.zeros(v_act, dtype=torch.float32, requires_grad=True)
    rep_born = audit_chunked_nll_autograd_efficiency(
        lambda: _GroupedCoincidenceBornChunkedCEFn.apply(h_m, w_m, povm_theta, y_flat, 16),
        fn_name="_GroupedCoincidenceBornChunkedCEFn",
        num_chunks=2,
        forbid_exponential_ops=True,
    )
    assert rep_born.passed, f"Rule-9 audit failed for _GroupedCoincidenceBornChunkedCEFn: {rep_born}"


def test_zero_data_peek_and_online_zipf_tracker() -> None:
    """Verify Step-0 prior matches analytical zero-data BPE Zipf prior and updates strictly in train mode."""
    ro_cfg = QubitReadoutConfig(
        readout_mode="parseval_proto",
        num_registers=8,
        subspace_dim=4,
        rays_per_register=4,
        num_groups=4,
        num_prototypes=16,
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
    )
    readout = QubitEnsembleReadout(ro_cfg)
    expected_log_p, _, _ = build_zero_data_bpe_rank_zipf_prior(TEST_VOCAB_SIZE)
    assert float(readout.unigram_bias.abs().max().item()) == 0.0
    assert int(readout.zipf_tracker.batches_seen.item()) == 0
    assert torch.allclose(readout.zipf_tracker.current_log_priors()[0], expected_log_p, atol=1.0e-6)

    psi_re = torch.randn(2, 4, 8, 4, dtype=torch.bfloat16)
    psi_im = torch.randn(2, 4, 8, 4, dtype=torch.bfloat16)
    targets = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 4))

    readout.eval()
    readout.forward_loss(psi_re, psi_im, targets)
    assert int(readout.zipf_tracker.batches_seen.item()) == 0

    readout.train()
    readout.forward_loss(psi_re, psi_im, targets)
    assert int(readout.zipf_tracker.batches_seen.item()) == 1


def test_shard0_and_rep64k_evaluators_parity_and_bin_loader(tmp_path: Path) -> None:
    """Verify Shard-0 evaluator header handling, Rep64K wrapper, and <1e-3 nat parity vs explicit FP32 CE."""
    torch.manual_seed(11)
    lift_cfg = QubitPhaseLiftConfig(
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        num_phases=32,
        num_registers=8,
        qubits_per_register=2,
        subspace_dim=4,
        lift_mode="double_phase_stiefel",
    )
    ro_cfg = QubitReadoutConfig(
        readout_mode="coupled_proto",
        num_registers=8,
        subspace_dim=4,
        rays_per_register=4,
        num_groups=4,
        num_prototypes=16,
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        eval_chunk_size=128,
        d_bot=lift_cfg.bottleneck_dim,
    )
    read_in = QubitEnsembleReadIn(lift_cfg)
    readout = QubitEnsembleReadout(ro_cfg, phase_table=read_in.phase_table, read_in=read_in)
    model = _ToyQubitEnsembleLM(read_in, readout)

    raw_tokens = np.random.default_rng(3).integers(0, TEST_VALID_VOCAB_SIZE, size=513, dtype=np.uint16)
    bin_path = tmp_path / "synthetic_val_000000.bin"
    hdr = np.zeros(FINEWEB_HEADER_INT32_COUNT, dtype=np.int32)
    hdr[0] = FINEWEB_MAGIC_HEADER
    with open(bin_path, "wb") as f:
        f.write(hdr.tobytes())
        f.write(raw_tokens.tobytes())

    metrics = evaluate_qubit_ensemble_shard0_validation(
        model, bin_path, max_eval_tokens=512, batch_size=2, seq_len=128, eval_vocab_chunk_size=128
    )
    assert metrics["eval_tokens"] == 512.0

    t_all = torch.from_numpy(raw_tokens.astype(np.int64))
    x_ref, y_ref = t_all[:512].view(4, 128), t_all[1:513].view(4, 128)
    with torch.no_grad():
        h_ref = model.extract_readout_features(x_ref)
        lg_ref = readout.compute_explicit_logits(h_ref, phase_table=read_in.phase_table, read_in=read_in)
        ce_ref = float(F.cross_entropy(lg_ref.reshape(-1, TEST_VALID_VOCAB_SIZE), y_ref.reshape(-1)).item())
        acc_ref = 100.0 * float((lg_ref.argmax(dim=-1) == y_ref).float().mean().item())
    assert abs(metrics["val_ce"] - ce_ref) < 1.0e-3
    assert abs(metrics["top1_acc"] - acc_ref) < 1.0e-2

    rep_metrics = evaluate_qubit_ensemble_rep64k(
        model, eval_pack=(x_ref, y_ref), seq_len=128, batch_size=2, eval_vocab_chunk_size=128
    )
    assert abs(rep_metrics["val_ce"] - metrics["val_ce"]) < 1.0e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for bfloat16 Tensor-Core test")
def test_cuda_bfloat16_readin_readout_and_compiled_m4_parity() -> None:
    """Verify CUDA bfloat16 forward+backward across Lift+Readout modes including compiled_m4 and zero complex64."""
    dev = torch.device("cuda")
    lift_cfg = QubitPhaseLiftConfig(
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        num_phases=64,
        num_registers=16,
        qubits_per_register=2,
        subspace_dim=4,
        lift_mode="double_phase_stiefel",
    )
    read_in = QubitEnsembleReadIn(lift_cfg).to(dev)
    idx = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 16), device=dev)
    targets = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 16), device=dev)

    with _StrictDtypeAndOpAuditMode() as mode:
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            psi_re, psi_im, z_re, z_im = read_in(idx)
            assert psi_re.dtype == torch.bfloat16 and z_re.dtype == torch.bfloat16
            loss_ri = psi_re.float().mean() + psi_im.float().mean() + z_re.float().mean() + z_im.float().mean()
            loss_ri.backward()
    assert mode.complex_ops == []

    for ro_mode, ce_mode in [
        ("parseval_proto", "compiled_m4"),
        ("grouped_coincidence", "compiled_m4"),
        ("grouped_coincidence", "poly_born"),
        ("coupled_proto", "compiled_m4"),
    ]:
        ro_cfg = QubitReadoutConfig(
            readout_mode=ro_mode,  # type: ignore[arg-type]
            num_registers=16,
            subspace_dim=4,
            rays_per_register=4,
            num_groups=4,
            num_prototypes=32,
            vocab_size=TEST_VOCAB_SIZE,
            valid_vocab_size=TEST_VALID_VOCAB_SIZE,
            eval_chunk_size=128,
            train_chunk_size=16,
            d_bot=lift_cfg.bottleneck_dim,
            coincidence_ce_mode=ce_mode,  # type: ignore[arg-type]
        )
        readout = QubitEnsembleReadout(ro_cfg, phase_table=read_in.phase_table, read_in=read_in).to(dev)
        read_in.zero_grad()
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            psi_re, psi_im, _, _ = read_in(idx)
            loss, _ = readout.forward_loss(psi_re, psi_im, targets, phase_table=read_in.phase_table, read_in=read_in)
        assert torch.isfinite(loss)
        loss.backward()
        assert read_in.phase_table.phase_fp32.grad is not None
        assert torch.isfinite(read_in.phase_table.phase_fp32.grad).all()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and Path(".cache/fineweb_100M/fineweb_val_000000.bin").exists()),
    reason="CUDA and FineWeb Shard-0 cache required",
)
def test_cuda_real_fineweb_rep64k_full_vocab_smoke() -> None:
    """Verify full V=50,257 Rep64K screening on real FineWeb Shard-0 slice in CUDA bfloat16."""
    dev = torch.device("cuda")
    lift_cfg = QubitPhaseLiftConfig(lift_mode="double_phase_stiefel")
    ro_cfg = QubitReadoutConfig(readout_mode="coupled_proto", d_bot=lift_cfg.bottleneck_dim)
    read_in = QubitEnsembleReadIn(lift_cfg).to(dev)
    readout = QubitEnsembleReadout(ro_cfg, phase_table=read_in.phase_table, read_in=read_in).to(dev)
    model = _ToyQubitEnsembleLM(read_in, readout)
    res = evaluate_qubit_ensemble_rep64k(model, eval_pack=None, seq_len=1024, batch_size=8, eval_vocab_chunk_size=4096)
    assert res["eval_tokens"] == 65536.0
    assert math.isfinite(res["val_ce"]) and res["val_ce"] > 0.0
    assert 0.0 <= res["top1_acc"] <= 100.0


@pytest.mark.parametrize("lift_mode", ["double_phase_stiefel", "kronecker"])
@pytest.mark.parametrize("freeze_phases", [True, False])
def test_coupled_proto_probe5a_unseen_token_copy_and_probe3a_parity(lift_mode: str, freeze_phases: bool) -> None:
    """Probe 5A (>=85% unseen-token copy acc) & Probe 3A (phi + pi parity) for Path A and Path B."""
    torch.manual_seed(17)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lift_cfg = QubitPhaseLiftConfig(
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        num_phases=64,
        num_registers=32,
        qubits_per_register=2,
        subspace_dim=4,
        lift_mode=lift_mode,  # type: ignore[arg-type]
        bigram_smear_init=0.15 if lift_mode == "kronecker" else 0.0,
        bos_token_id=TEST_BOS_ID,
    )
    ro_cfg = QubitReadoutConfig(
        readout_mode="coupled_proto",
        num_registers=32,
        subspace_dim=4,
        rays_per_register=8,
        num_groups=4,
        num_prototypes=64,
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        eval_chunk_size=256,
        train_chunk_size=128,
        d_bot=lift_cfg.bottleneck_dim,
        use_online_zipf_ema=False,
    )
    read_in = QubitEnsembleReadIn(lift_cfg).to(dev)
    readout = QubitEnsembleReadout(ro_cfg, read_in=read_in).to(dev)
    with torch.no_grad():
        readout.unigram_scale.zero_()
        readout.strategy.w_vocab.zero_()  # type: ignore[attr-defined]
        readout.strategy.proto_alpha_raw.fill_(-20.0)  # type: ignore[attr-defined]
    readout.strategy.w_vocab.requires_grad_(False)  # type: ignore[attr-defined]
    readout.strategy.proto_alpha_raw.requires_grad_(False)  # type: ignore[attr-defined]
    if freeze_phases:
        read_in.phase_table.phase_fp32.requires_grad_(False)

    # Probe 3A: under Path B, phi -> phi + pi flips ket sign while preserving Born readout & tie features
    if lift_mode == "double_phase_stiefel":
        with torch.no_grad():
            read_in.phase_table.phase_fp32[11].copy_(read_in.phase_table.phase_fp32[10] + math.pi)
            read_in.phase_table.wrap_phases_()
            pr_3a, pi_3a, _, _ = read_in(torch.tensor([[10, 11]], device=dev))
            h_3a = readout.extract_readout_features(pr_3a, pi_3a)
            tied = readout.strategy._compute_tied_vocab_features(  # type: ignore[attr-defined]
                read_in.phase_table, read_in=read_in, rays=(readout.rays_re, readout.rays_im)
            )
            w_t = readout.strategy.tie_proj(tied.to(readout.strategy.tie_proj.weight.dtype))  # type: ignore[attr-defined]
        assert float((h_3a[0, 0] - h_3a[0, 1]).float().norm().item()) < 1.0e-5
        assert float((w_t[10] - w_t[11]).float().norm().item()) < 1.0e-5

    params = [p for p in list(read_in.parameters()) + list(readout.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=3.0e-3)
    seen_ids = torch.arange(0, 400, device=dev, dtype=torch.long)
    for _ in range(300):
        batch = seen_ids[torch.randint(0, 400, (16, 16), device=dev)]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pr, pi, _, _ = read_in(batch)
            loss, _ = readout.forward_loss(pr, pi, batch)
        loss.backward()
        opt.step()
        if not freeze_phases:
            read_in.phase_table.wrap_phases_()

    read_in.eval()
    readout.eval()
    unseen = torch.arange(400, TEST_VALID_VOCAB_SIZE, device=dev, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        pr_u, pi_u, _, _ = read_in(unseen)
        h_u = readout.extract_readout_features(pr_u, pi_u)
        _, hits, n_val = readout.eval_chunked_logits_loss_top1(h_u, unseen)
    unseen_acc = 100.0 * hits / float(n_val)
    assert unseen_acc >= 85.0, f"Probe 5A failed for {lift_mode} (freeze={freeze_phases}): {unseen_acc:.2f}%"


def test_readout_non_owning_refs_zero_duplicate_params() -> None:
    """Verify _attached_*_ref stores non-owning list refs with zero duplicate parameters or state_dict keys."""
    lift_cfg = QubitPhaseLiftConfig(vocab_size=TEST_VOCAB_SIZE, valid_vocab_size=TEST_VALID_VOCAB_SIZE, lift_mode="double_phase_stiefel")
    ro_cfg = QubitReadoutConfig(readout_mode="coupled_proto", vocab_size=TEST_VOCAB_SIZE, valid_vocab_size=TEST_VALID_VOCAB_SIZE, d_bot=lift_cfg.bottleneck_dim)
    read_in = QubitEnsembleReadIn(lift_cfg)
    ro_init = QubitEnsembleReadout(ro_cfg, phase_table=read_in.phase_table, read_in=read_in)
    ro_late = QubitEnsembleReadout(ro_cfg)
    ro_late.attach_phase_table(read_in.phase_table)
    ro_late.attach_read_in(read_in)

    ri_ids = {id(p) for p in read_in.parameters()}
    for ro in (ro_init, ro_late):
        ro_ids = {id(p) for p in ro.parameters()}
        assert ri_ids.isdisjoint(ro_ids)
        assert not any("phase_table" in k or "stiefel_lift" in k for k in ro.state_dict())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.optim.AdamW(list(read_in.parameters()) + list(ro.parameters()), lr=1.0e-3)
        dup_warns = [w for w in caught if "duplicate parameters" in str(w.message).lower()]
        assert dup_warns == []


def test_path_a_vocab_lift_and_bot_states_smear_isolation() -> None:
    """Verify Path A lift_vocab_register_states and get_all_vocab_bot_states are free of bigram smear."""
    cfg_smear = QubitPhaseLiftConfig(vocab_size=128, valid_vocab_size=100, num_phases=32, num_registers=16, qubits_per_register=2, subspace_dim=4, lift_mode="kronecker", bigram_smear_init=0.25, bos_token_id=99)
    cfg_clean = QubitPhaseLiftConfig(vocab_size=128, valid_vocab_size=100, num_phases=32, num_registers=16, qubits_per_register=2, subspace_dim=4, lift_mode="kronecker", bigram_smear_init=0.0, bos_token_id=99)
    ri_smear = QubitEnsembleReadIn(cfg_smear)
    ri_clean = QubitEnsembleReadIn(cfg_clean, phase_table=ri_smear.phase_table)

    bot_s_re, bot_s_im = ri_smear.get_all_vocab_bot_states()
    bot_c_re, bot_c_im = ri_clean.get_all_vocab_bot_states()
    assert torch.equal(bot_s_re, bot_c_re)
    assert torch.equal(bot_s_im, bot_c_im)

    reg_s_re, reg_s_im = ri_smear.lift_vocab_register_states()
    reg_c_re, reg_c_im = ri_clean.lift_vocab_register_states()
    assert torch.equal(reg_s_re, reg_c_re)
    assert torch.equal(reg_s_im, reg_c_im)


def test_compiled_m4_rejects_non_four_num_groups_while_poly_born_allows() -> None:
    """Verify compiled_m4 raises ValueError when num_groups != 4 while poly_born supports other group counts."""
    for bad_g in (2, 8):
        bad_cfg = QubitReadoutConfig(readout_mode="grouped_coincidence", num_registers=16, subspace_dim=4, rays_per_register=4, num_groups=bad_g, vocab_size=128, valid_vocab_size=100, coincidence_ce_mode="compiled_m4")
        with pytest.raises(ValueError, match="compiled_m4 requires num_groups == 4"):
            QubitEnsembleReadout(bad_cfg)

    ok_poly = QubitReadoutConfig(readout_mode="grouped_coincidence", num_registers=16, subspace_dim=4, rays_per_register=4, num_groups=2, vocab_size=128, valid_vocab_size=100, coincidence_ce_mode="poly_born")
    ro_poly = QubitEnsembleReadout(ok_poly)
    assert ro_poly.strategy.num_groups == 2  # type: ignore[attr-defined]


@pytest.mark.parametrize("ro_mode", ["parseval_proto", "coupled_proto"])
def test_stale_eval_cache_refreshes_after_optimizer_step_without_prepare_eval_cache(ro_mode: str) -> None:
    """Verify eval_chunked_logits_loss_top1 never reads stale pre-step weights when prepare_eval_cache is omitted."""
    torch.manual_seed(29)
    lift_cfg = QubitPhaseLiftConfig(vocab_size=128, valid_vocab_size=100, num_phases=16, num_registers=8, qubits_per_register=2, subspace_dim=4, lift_mode="double_phase_stiefel")
    ro_cfg = QubitReadoutConfig(readout_mode=ro_mode, num_registers=8, subspace_dim=4, rays_per_register=4, num_groups=4, num_prototypes=16, vocab_size=128, valid_vocab_size=100, eval_chunk_size=64, d_bot=lift_cfg.bottleneck_dim)  # type: ignore[arg-type]
    read_in = QubitEnsembleReadIn(lift_cfg)
    readout = QubitEnsembleReadout(ro_cfg, read_in=read_in)
    opt = torch.optim.SGD(list(read_in.parameters()) + list(readout.parameters()), lr=0.5)
    idx = torch.randint(0, 100, (2, 8))
    targets = torch.randint(0, 100, (2, 8))

    pr, pi, _, _ = read_in(idx)
    loss, _ = readout.forward_loss(pr, pi, targets)
    loss.backward()
    opt.step()

    readout.eval()
    with torch.no_grad():
        pr_e, pi_e, _, _ = read_in(idx)
        h_e = readout.extract_readout_features(pr_e, pi_e)
        nll_sum, _, n_val = readout.eval_chunked_logits_loss_top1(h_e, targets)
        explicit_lg = readout.compute_explicit_logits(h_e)
        ref_ce = float(F.cross_entropy(explicit_lg.reshape(-1, 100), targets.reshape(-1)).item())
    assert abs((nll_sum / n_val) - ref_ce) < 1.0e-3


def test_coupled_proto_fallback_probe_without_read_in_parity_and_grads() -> None:
    """Verify read_in=None + phase_table fallback_probe preserves Z_2 parity and phase_fp32 gradients."""
    lift_cfg = QubitPhaseLiftConfig(vocab_size=128, valid_vocab_size=100, num_phases=16, num_registers=8, qubits_per_register=2, subspace_dim=4, lift_mode="double_phase_stiefel")
    ro_cfg = QubitReadoutConfig(readout_mode="coupled_proto", num_registers=8, subspace_dim=4, rays_per_register=4, num_groups=4, num_prototypes=16, vocab_size=128, valid_vocab_size=100, d_bot=32)
    read_in = QubitEnsembleReadIn(lift_cfg)
    readout = QubitEnsembleReadout(ro_cfg, phase_table=read_in.phase_table)
    with torch.no_grad():
        read_in.phase_table.phase_fp32[11].copy_(read_in.phase_table.phase_fp32[10] + math.pi)
        read_in.phase_table.wrap_phases_()
        feat = readout.strategy._compute_tied_vocab_features(read_in.phase_table)  # type: ignore[attr-defined]
    assert float((feat[10] - feat[11]).abs().max().item()) == 0.0

    idx = torch.randint(0, 100, (2, 6))
    targets = torch.randint(0, 100, (2, 6))
    pr, pi, _, _ = read_in(idx)
    loss, _ = readout.forward_loss(pr.detach(), pi.detach(), targets, phase_table=read_in.phase_table)
    loss.backward()
    assert read_in.phase_table.phase_fp32.grad is not None
    assert float(read_in.phase_table.phase_fp32.grad.abs().sum().item()) > 0.0


@pytest.mark.parametrize("ro_mode", ["parseval_proto", "coupled_proto"])
def test_parseval_log_gain_eval_parity_and_gradient(ro_mode: str) -> None:
    """Verify learnable `log_gain` starts at beta_0, gets exact grad, and matches eval/explicit logits."""
    torch.manual_seed(31)
    lift_cfg = QubitPhaseLiftConfig(vocab_size=128, valid_vocab_size=100, num_phases=16, num_registers=8, qubits_per_register=2, subspace_dim=4)
    ro_cfg = QubitReadoutConfig(
        readout_mode=ro_mode,  # type: ignore[arg-type]
        num_registers=8,
        subspace_dim=4,
        rays_per_register=4,
        num_groups=4,
        num_prototypes=16,
        vocab_size=128,
        valid_vocab_size=100,
        eval_chunk_size=32,
        train_chunk_size=4,
        d_bot=lift_cfg.bottleneck_dim,
    )
    read_in = QubitEnsembleReadIn(lift_cfg)
    readout = QubitEnsembleReadout(ro_cfg, read_in=read_in)
    strat = readout.strategy
    assert float(strat._effective_beta_tensor().item()) == pytest.approx(float(strat.beta_0), abs=1.0e-5)  # type: ignore[attr-defined]

    with torch.no_grad():
        strat.log_gain.fill_(0.75)  # type: ignore[attr-defined]
    expected_beta = float(strat.beta_0) * math.exp(0.75)  # type: ignore[attr-defined]
    assert float(strat._effective_beta_tensor().item()) == pytest.approx(expected_beta, rel=1.0e-5)  # type: ignore[attr-defined]

    idx = torch.randint(0, 100, (2, 8))
    targets = torch.randint(0, 100, (2, 8))
    pr, pi, _, _ = read_in(idx)
    loss, aux = readout.forward_loss(pr.detach(), pi.detach(), targets)
    assert float(aux["beta_eff"].item()) == pytest.approx(expected_beta, rel=1.0e-5)
    loss.backward()
    assert strat.log_gain.grad is not None and torch.isfinite(strat.log_gain.grad)  # type: ignore[attr-defined]
    assert float(strat.log_gain.grad.abs().item()) > 1.0e-5  # type: ignore[attr-defined]

    readout.eval()
    readout.prepare_eval_cache(read_in.phase_table, read_in=read_in)
    with torch.no_grad():
        h_e = readout.extract_readout_features(pr.detach(), pi.detach())
        nll_sum, hits, n_val = readout.eval_chunked_logits_loss_top1(h_e, targets, eval_chunk_size=32)
        explicit_lg = readout.compute_explicit_logits(h_e)
        ref_ce = float(F.cross_entropy(explicit_lg.reshape(-1, 100), targets.reshape(-1)).item())
        ref_hits = float((explicit_lg.reshape(-1, 100).argmax(dim=-1) == targets.reshape(-1)).sum().item())
        fwd_loss, _ = readout.forward_loss(pr.detach(), pi.detach(), targets)
    assert abs((nll_sum / float(n_val)) - float(fwd_loss.item())) < 1.0e-3
    assert abs((nll_sum / float(n_val)) - ref_ce) < 1.0e-2
    assert hits == ref_hits


def test_bounded_proto_alpha_and_log_tau_properties() -> None:
    """Verify `proto_alpha` (sigmoid) and `proto_tau` (clamped exp) start at 0.25/8.0 and stay bounded."""
    ro_cfg = QubitReadoutConfig(
        readout_mode="coupled_proto",
        num_registers=8,
        subspace_dim=4,
        rays_per_register=4,
        num_groups=4,
        num_prototypes=16,
        vocab_size=128,
        valid_vocab_size=100,
    )
    readout = QubitEnsembleReadout(ro_cfg)
    strat = readout.strategy
    assert float(strat.proto_alpha.item()) == pytest.approx(0.25, abs=1.0e-5)  # type: ignore[attr-defined]
    assert float(strat.proto_tau.item()) == pytest.approx(8.0, rel=1.0e-5)  # type: ignore[attr-defined]

    with torch.no_grad():
        strat.proto_alpha_raw.fill_(100.0)  # type: ignore[attr-defined]
        strat.log_tau.fill_(100.0)  # type: ignore[attr-defined]
        strat.log_gain.fill_(100.0)  # type: ignore[attr-defined]
    assert 0.0 <= float(strat.proto_alpha.item()) <= 1.0  # type: ignore[attr-defined]
    assert float(strat.proto_tau.item()) == pytest.approx(math.exp(5.0), rel=1.0e-5)  # type: ignore[attr-defined]
    assert float(strat._effective_beta_tensor().item()) == pytest.approx(float(strat.beta_0) * math.exp(1.5), rel=1.0e-5)  # type: ignore[attr-defined]

    with torch.no_grad():
        strat.proto_alpha_raw.fill_(-100.0)  # type: ignore[attr-defined]
        strat.log_tau.fill_(-100.0)  # type: ignore[attr-defined]
        strat.log_gain.fill_(-100.0)  # type: ignore[attr-defined]
    assert 0.0 <= float(strat.proto_alpha.item()) <= 1.0  # type: ignore[attr-defined]
    assert float(strat.proto_tau.item()) == pytest.approx(math.exp(-1.0), rel=1.0e-5)  # type: ignore[attr-defined]
    assert float(strat._effective_beta_tensor().item()) == pytest.approx(float(strat.beta_0) * math.exp(-1.0), rel=1.0e-5)  # type: ignore[attr-defined]


def test_welch_copy_gate_and_floored_beta_parity_rule9() -> None:
    """Verify LOG_GAIN_CLAMP_MIN=-1.0, zero forbidden ops in WelchCopyGate, causal/BOS isolation, eval parity, and Rule-9 pass."""
    from qdlblocks.layers.qubit_channel_and_copy import WelchCopyGate
    from qdlblocks.layers.qubit_phase_lift import LOG_GAIN_CLAMP_MAX, LOG_GAIN_CLAMP_MIN, _ParsevalProtoChunkedCEFn

    assert LOG_GAIN_CLAMP_MIN == -1.0
    assert LOG_GAIN_CLAMP_MAX == 1.5

    torch.manual_seed(42)
    lift_cfg = QubitPhaseLiftConfig(
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        num_phases=32,
        num_registers=8,
        qubits_per_register=2,
        subspace_dim=4,
        lift_mode="double_phase_stiefel",
        bos_token_id=TEST_BOS_ID,
    )
    ro_cfg = QubitReadoutConfig(
        readout_mode="coupled_proto",
        num_registers=8,
        subspace_dim=4,
        rays_per_register=4,
        num_groups=4,
        num_prototypes=16,
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        eval_chunk_size=64,
        train_chunk_size=8,
        d_bot=lift_cfg.bottleneck_dim,
        use_copy_gate=True,
        bos_token_id=TEST_BOS_ID,
    )
    read_in = QubitEnsembleReadIn(lift_cfg)
    readout = QubitEnsembleReadout(ro_cfg, read_in=read_in)
    assert isinstance(readout.copy_gate, WelchCopyGate)
    assert int(readout.zipf_tracker.batches_seen.item()) == 0

    idx = torch.tensor(
        [
            [10, 20, 30, 10, 20, TEST_BOS_ID, 40, 50, 40, 60],
            [11, 21, 11, 21, 31, 41, 11, 21, 51, 61],
        ],
        dtype=torch.long,
    )
    targets = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 10))
    targets[0, 5] = -100

    # Strict zero forbidden ops and zero complex64 inside WelchCopyGate forward+backward
    psi_re, psi_im, z0_re, z0_im = read_in(idx)
    h_read = readout.extract_readout_features(psi_re.detach(), psi_im.detach()).detach().requires_grad_(True)
    log_p_zipf, _ = readout.zipf_tracker.current_log_priors()
    with _StrictDtypeAndOpAuditMode() as mode:
        c_ids, c_w = readout.copy_gate(h_read, idx, (z0_re.detach(), z0_im.detach()), log_p_zipf)
        c_w.sum().backward()
    assert mode.complex_ops == []
    bad_ops = [op for op in mode.op_names if op in FORBIDDEN_READIN_OPS]
    assert bad_ops == [], f"Forbidden ops in WelchCopyGate: {bad_ops}"
    assert c_ids.shape == (20, 10) and c_w.shape == (20, 10)
    # Row 0 position 6 is in doc 1 right after <BOS> at pos 5 -> cannot copy from doc 0 or <BOS>
    assert float(c_w[6, :6].abs().max().item()) == 0.0

    # Forward loss + backward + eval parity (< 0.02)
    readout.train()
    loss, aux = readout.forward_loss(psi_re.detach(), psi_im.detach(), targets, idx=idx, z0_pair=(z0_re.detach(), z0_im.detach()))
    assert torch.isfinite(loss)
    assert float(aux["beta_eff"].item()) >= float(readout.strategy.beta_0) * math.exp(-1.0) - 1.0e-5  # type: ignore[attr-defined]
    loss.backward()
    assert readout.copy_gate.copy_gate_proj.weight.grad is not None
    assert readout.copy_gate.copy_gate_proj.bias.grad is not None
    assert torch.isfinite(readout.copy_gate.copy_gate_proj.bias.grad).all()

    readout.eval()
    readout.prepare_eval_cache(read_in.phase_table, read_in=read_in)
    with torch.no_grad():
        h_e = readout.extract_readout_features(psi_re.detach(), psi_im.detach())
        nll_sum, hits, n_val = readout.eval_chunked_logits_loss_top1(h_e, targets, eval_chunk_size=64, idx=idx, z0_pair=(z0_re.detach(), z0_im.detach()))
        explicit_lg = readout.compute_explicit_logits(h_e, idx=idx, z0_pair=(z0_re.detach(), z0_im.detach()))
        fwd_eval_loss, _ = readout.forward_loss(psi_re.detach(), psi_im.detach(), targets, idx=idx, z0_pair=(z0_re.detach(), z0_im.detach()))
    valid_m = (targets >= 0) & (targets < TEST_VALID_VOCAB_SIZE)
    ref_ce = float(F.cross_entropy(explicit_lg[valid_m], targets[valid_m], reduction="mean").item())
    ref_hits = float((explicit_lg[valid_m].argmax(dim=-1) == targets[valid_m]).sum().item())
    assert abs((nll_sum / float(n_val)) - float(fwd_eval_loss.item())) < 0.02
    assert abs((nll_sum / float(n_val)) - ref_ce) < 1.0e-3
    assert hits == ref_hits

    # Rule-9 autograd audit with copy_w enabled
    n_tok, d_read, v_act = 24, 32, TEST_VALID_VOCAB_SIZE
    h_p = F.normalize(torch.randn(n_tok, d_read), dim=-1).requires_grad_(True)
    w_p = torch.randn(v_act, d_read, requires_grad=True)
    y_p = torch.randint(0, v_act, (n_tok,))
    c_i = torch.randint(0, v_act, (n_tok, 6))
    c_wt = torch.rand(n_tok, 6, requires_grad=True)
    rep = audit_chunked_nll_autograd_efficiency(
        lambda: _ParsevalProtoChunkedCEFn.apply(h_p, w_p, (y_p, c_i), None, (10.0, 0.25, 12), None, c_wt),
        fn_name="_ParsevalProtoChunkedCEFn[copy_gate]",
        num_chunks=2,
        forbid_exponential_ops=False,
    )
    assert rep.passed, f"Rule-9 failed with copy_gate: {rep}"



