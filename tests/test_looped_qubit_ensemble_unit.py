"""Unit, Strict-Dispatch, Zero-Peek, & Parity Tests for Track A `LoopedQubitEnsembleGPT` (`F9` / `Plan 113`)."""

from __future__ import annotations

import builtins
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
import pytest
import torch
from torch import Tensor

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from qdlblocks.benchmarks.autograd_efficiency_auditor import OpCountingDispatchMode
import qdlblocks.benchmarks.entanglement_impurity_auditor as _auditor_mod
from qdlblocks.benchmarks.qubit_ensemble_runner import QubitEnsembleOptConfig
from qdlblocks.benchmarks.qubit_v8_opt_helpers import (
    compute_qubit_ensemble_unitary_errors,
    partition_qubit_ensemble_parameters,
    wrap_all_phase_tables_,
)
from qdlblocks.layers.looped_quantum_blocks import run_cond_block_kv_aware
from qdlblocks.layers.qubit_phase_lift import Int8EquatorialPhaseTable
from qdlblocks.models.looped_qubit_ensemble_gpt import (
    LoopedQubitEnsembleConfig,
    LoopedQubitEnsembleGPT,
    build_looped_qubit_ensemble_optimizers,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
TEST_VOCAB_SIZE: int = 256
TEST_VALID_VOCAB_SIZE: int = 240
TEST_BOS_TOKEN_ID: int = 239
STRICT_FORBIDDEN_QUANTUM_OPS: tuple[str, ...] = (
    "aten.exp",
    "aten.exp2",
    "aten._softmax",
    "aten._log_softmax",
    "aten.logsumexp",
    "aten.relu",
    "aten.sigmoid",
    "aten.tanh",
    "aten.softplus",
    "aten.clamp_min",
    "aten._softmax_backward_data",
    "aten._log_softmax_backward_data",
    "aten.threshold_backward",
    "aten.sigmoid_backward",
    "aten.tanh_backward",
    "aten.softplus_backward",
)
COMPLEX_DTYPES: tuple[torch.dtype, ...] = (torch.complex64, torch.complex128)
MAX_EARLY_TO_LATE_GRAD_RATIO: float = 20.0
MIN_EARLY_TO_LATE_GRAD_RATIO: float = 0.05
MAX_TOTAL_GRAD_NORM: float = 500.0
MAX_K4_TO_K1_CORE_GRAD_RATIO: float = 6.0
MAX_ISO_ERR_DRIFT: float = 0.03
PHASE_WRAP_ATOL: float = 1.0e-5
INT8_CE_DELTA_TOL: float = 1.0e-6
INT8_FEAT_DELTA_TOL: float = 1.0e-6
EXIT_PROB_SUM_ATOL: float = 1.0e-5
COMPACTION_PARITY_ATOL_FP32: float = 1.0e-4
COMPACTION_PARITY_ATOL_BF16: float = 2.5e-2
CUDA_PVAC_PARITY_ATOL: float = 2.0e-3
MAX_OVERSMOOTHING_FIDELITY: float = 0.98
MIN_CONTRACTION_RESIDUAL: float = 1.0e-4


class _StrictLoopedQuantumGuard(OpCountingDispatchMode):
    """Verify zero forbidden nonlinearities, zero `.clamp_min`, and zero `complex64`/`complex128`."""

    def __init__(self, check_forbidden: bool = True) -> None:
        super().__init__()
        self.check_forbidden = bool(check_forbidden)
        for op in STRICT_FORBIDDEN_QUANTUM_OPS:
            self.op_counts.setdefault(op, 0)
        self.complex_alloc_ops: list[str] = []
        self.gemm_macs: int = 0

    def __torch_dispatch__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        kw = kwargs or {}
        out = super().__torch_dispatch__(func, types, args, kw)
        outs = out if isinstance(out, (tuple, list)) else (out,)
        if kw.get("dtype") in COMPLEX_DTYPES or any(isinstance(x, Tensor) and x.dtype in COMPLEX_DTYPES for x in outs):
            self.complex_alloc_ops.append(str(func))
        op_name = str(func).split(".", 2)[:2]
        short = ".".join(op_name)
        if short == "aten.mm" and len(args) >= 2 and isinstance(args[0], Tensor) and isinstance(args[1], Tensor):
            self.gemm_macs += int(args[0].shape[0]) * int(args[0].shape[1]) * int(args[1].shape[1])
        elif short == "aten.bmm" and len(args) >= 2 and isinstance(args[0], Tensor) and isinstance(args[1], Tensor):
            self.gemm_macs += int(args[0].shape[0]) * int(args[0].shape[1]) * int(args[0].shape[2]) * int(args[1].shape[2])
        elif short == "aten.addmm" and len(args) >= 3 and isinstance(args[1], Tensor) and isinstance(args[2], Tensor):
            self.gemm_macs += int(args[1].shape[0]) * int(args[1].shape[1]) * int(args[2].shape[1])
        return out

    def forbidden_hits(self) -> dict[str, int]:
        if not self.check_forbidden:
            return {}
        return {op: int(self.op_counts.get(op, 0)) for op in STRICT_FORBIDDEN_QUANTUM_OPS if self.op_counts.get(op, 0) > 0}


def _tiny_looped_cfg(**overrides: Any) -> LoopedQubitEnsembleConfig:
    defaults: dict[str, Any] = {
        "vocab_size": TEST_VOCAB_SIZE,
        "valid_vocab_size": TEST_VALID_VOCAB_SIZE,
        "bos_token_id": TEST_BOS_TOKEN_ID,
        "num_phases": 16,
        "num_registers": 8,
        "qubits_per_register": 2,
        "subspace_dim": 4,
        "bond_dim": 2,
        "num_attn_heads": 2,
        "window_size": 16,
        "prelude_layers": 1,
        "core_layers": 2,
        "coda_layers": 1,
        "num_loops": 2,
        "macro_schedule": "1:1",
        "num_prototypes": 32,
        "rays_per_register": 4,
        "eval_vocab_chunk_size": 64,
        "train_chunk_size": 32,
        "max_seq_len": 128,
        "use_channel_mlp": True,
        "use_copy_gate": True,
        "use_bigram_smear": True,
        "use_xsa": True,
        "num_ve_banks": 1,
    }
    defaults.update(overrides)
    return LoopedQubitEnsembleConfig(**defaults)


def _make_sample_batch(bsz: int, seq_t: int, device: torch.device, seed: int = 42) -> tuple[Tensor, Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, TEST_VALID_VOCAB_SIZE - 1, (bsz, seq_t), generator=gen, dtype=torch.long)
    if seq_t >= 10:
        idx[:, seq_t // 2] = TEST_BOS_TOKEN_ID
    targets = torch.randint(0, TEST_VALID_VOCAB_SIZE - 1, (bsz, seq_t), generator=gen, dtype=torch.long)
    return idx.to(device), targets.to(device)


def _grad_l2(module: torch.nn.Module) -> float:
    sq = sum(float(p.grad.detach().float().square().sum().item()) for p in module.parameters() if p.grad is not None)
    return math.sqrt(sq)


@pytest.mark.parametrize("k_loops", [1, 2, 4])
@pytest.mark.parametrize("injection_mode,kv_mode", [("su2_geodesic", "per_step"), ("isometric_concat", "shared_prefix")])
def test_looped_unroll_shapes_grad_flow_and_deeploop_stability(
    k_loops: int, injection_mode: str, kv_mode: str
) -> None:
    """Test 1: Multi-iteration unrolling shapes, full grad flow, & DeepLoop N^{-1/2} stability."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(101 + k_loops)
    cfg = _tiny_looped_cfg(num_loops=k_loops, injection_mode=injection_mode, kv_mode=kv_mode, core_layers=2)
    model = LoopedQubitEnsembleGPT(cfg).to(dev)
    idx, targets = _make_sample_batch(2, 16, dev, seed=11)

    model.train()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        loss, aux = model(idx, targets=targets, return_loop_states=True)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert len(aux["loop_states"]) == k_loops
    assert tuple(aux["loop_states"][0].shape) == (2, 16, cfg.num_registers, cfg.subspace_dim)

    loss.backward()
    for name, p in model.named_parameters():
        if not p.requires_grad or "halting_gate" in name:
            continue
        assert p.grad is not None, f"Missing gradient for {name}"
        assert bool(torch.isfinite(p.grad).all().item()), f"Non-finite gradient for {name}"
        assert float(p.grad.detach().float().norm().item()) > 0.0, f"Zero gradient for {name}"

    pre_g = _grad_l2(model.prelude_blocks)
    coda_g = max(1.0e-8, _grad_l2(model.coda_blocks))
    ratio = pre_g / coda_g
    assert MIN_EARLY_TO_LATE_GRAD_RATIO < ratio < MAX_EARLY_TO_LATE_GRAD_RATIO
    tot_g = math.sqrt(sum(float(p.grad.detach().float().square().sum().item()) for p in model.parameters() if p.grad is not None))
    assert tot_g < MAX_TOTAL_GRAD_NORM

    model.eval()
    with torch.no_grad():
        h_a, _ = model(idx, targets=None)
        h_b = model.extract_readout_features(idx)
    assert tuple(h_a.shape) == (2, 16, model.readout.d_read)
    assert torch.allclose(h_a, h_b, atol=1.0e-5)

    if k_loops == 4 and injection_mode == "su2_geodesic":
        core_g4 = _grad_l2(model.core_blocks)
        torch.manual_seed(102)
        m1 = LoopedQubitEnsembleGPT(_tiny_looped_cfg(num_loops=1, injection_mode=injection_mode, kv_mode=kv_mode)).to(dev)
        l1, _ = m1(idx, targets=targets)
        l1.backward()
        core_g1 = max(1.0e-8, _grad_l2(m1.core_blocks))
        assert (core_g4 / core_g1) < MAX_K4_TO_K1_CORE_GRAD_RATIO


def test_looped_optimizer_steps_iso_err_and_phase_wrap_stability() -> None:
    """Test 2: 100% param partition, 1/sqrt(K) core LR scaling, IsoErr stability, & phase wrap."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(202)
    cfg = _tiny_looped_cfg(
        num_loops=4, unitary_mode="stiefel", qkv_proj_mode="c_linear",
        injection_mode="isometric_concat", ve_mode="phase_table",
    )
    model = LoopedQubitEnsembleGPT(cfg).to(dev)
    part = partition_qubit_ensemble_parameters(model)
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert part.assigned_param_ids == trainable_ids

    bundle = build_looped_qubit_ensemble_optimizers(
        model, opt_cfg=QubitEnsembleOptConfig(use_tail_ema=False, enable_fast_ema=False, stiefel_retract_every=1),
        core_lr_scale_mode="inv_sqrt_k",
    )
    assert bundle.muon_opt is not None and bundle.adam_opt is not None
    muon_ids = {id(p) for g in bundle.muon_opt.param_groups for p in g["params"]}
    adam_ids = {id(p) for g in bundle.adam_opt.param_groups for p in g["params"]}
    assert len(muon_ids & adam_ids) == 0
    assert (muon_ids | adam_ids) == trainable_ids
    assert abs(bundle.muon_opt.param_groups[1]["lr"] - bundle.muon_opt.param_groups[0]["lr"] / 2.0) < 1.0e-8
    for g in bundle.adam_opt.param_groups:
        if g.get("is_phase_group"):
            assert g["weight_decay"] == 0.0

    idx, targets = _make_sample_batch(2, 16, dev, seed=22)
    model.prepare_eval_cache()
    assert bool(getattr(model.readout.strategy, "_eval_cache_valid", False))

    losses: list[float] = []
    for _ in range(8):
        bundle.muon_opt.zero_grad(set_to_none=True)
        bundle.adam_opt.zero_grad(set_to_none=True)
        loss, _ = model.forward_loss(idx, targets)
        assert torch.isfinite(loss)
        losses.append(float(loss.item()))
        loss.backward()
        bundle.muon_opt.step()
        bundle.adam_opt.step()
        wrap_all_phase_tables_(model)
        assert compute_qubit_ensemble_unitary_errors(model) < MAX_ISO_ERR_DRIFT

    assert losses[-1] < losses[0]
    for mod in model.modules():
        if isinstance(mod, Int8EquatorialPhaseTable):
            assert float(mod.phase_fp32.min().item()) >= -math.pi - PHASE_WRAP_ATOL
            assert float(mod.phase_fp32.max().item()) < math.pi + PHASE_WRAP_ATOL
    model.wrap_phases_()
    assert not bool(getattr(model.readout.strategy, "_eval_cache_valid", True))


@pytest.mark.parametrize("loop_mode", ["fixed", "adaptive_ouro", "adaptive_mor"])
def test_strict_quantum_dispatch_backbone_and_adaptive_halting(loop_mode: str) -> None:
    """Test 3: Zero forbidden ops & zero complex64/128 across backbone & rational halting gates."""
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(303)
        model = LoopedQubitEnsembleGPT(_tiny_looped_cfg(loop_mode=loop_mode, num_loops=3)).to(dev)
        idx, targets = _make_sample_batch(2, 16, dev, seed=33)
        amp_on = dev.type == "cuda"

        model.train()
        with _StrictLoopedQuantumGuard(check_forbidden=True) as fwd_guard:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                psi_re, psi_im, _, _, aux = model.forward_backbone_with_aux(idx)
                surr = psi_re.float().square().sum() + psi_im.float().square().sum()
                if "exit_probs" in aux:
                    surr = surr + aux["exit_probs"].float().square().sum()
        with _StrictLoopedQuantumGuard(check_forbidden=True) as bwd_guard:
            surr.backward()

        assert fwd_guard.forbidden_hits() == {}, f"Forward forbidden hits: {fwd_guard.forbidden_hits()}"
        assert bwd_guard.forbidden_hits() == {}, f"Backward forbidden hits: {bwd_guard.forbidden_hits()}"
        assert fwd_guard.complex_alloc_ops == []
        assert bwd_guard.complex_alloc_ops == []
        if amp_on:
            assert psi_re.dtype == torch.bfloat16 and psi_im.dtype == torch.bfloat16
            assert model.step_phase_table.phase_table.phase_fp32.dtype == torch.float32

        model.zero_grad(set_to_none=True)
        with _StrictLoopedQuantumGuard(check_forbidden=False) as full_guard:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                loss, _ = model.forward_loss(idx, targets)
            loss.backward()
        assert full_guard.complex_alloc_ops == []


def test_zero_data_peek_step0_and_bos_doc_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 4: Zero Step-0 training shard reads & exact 0.0 <BOS> cross-doc isolation across loops."""
    dev = torch.device("cpu")
    idx, targets = _make_sample_batch(2, 16, dev, seed=44)

    torch.manual_seed(707)
    m_ref = LoopedQubitEnsembleGPT(_tiny_looped_cfg(num_loops=3)).to(dev)
    l_ref, _ = m_ref.forward_loss(idx, targets)
    l_ref.backward()
    g_ref = m_ref.read_in.phase_table.phase_fp32.grad.detach().clone()
    m_ref.eval()
    with torch.no_grad():
        m_ref.prepare_eval_cache()
        nll_ref, _, _ = m_ref.eval_chunked_logits_loss_top1(m_ref.extract_readout_features(idx), targets, eval_chunk_size=64)

    def _guard_path(orig_fn: Any) -> Any:
        def _wrapped(path_arg: Any, *args: Any, **kwargs: Any) -> Any:
            s = str(path_arg).lower()
            if ".bin" in s or "fineweb" in s:
                raise AssertionError(f"Zero-data-peek violation: attempted to read {path_arg}")
            return orig_fn(path_arg, *args, **kwargs)

        return _wrapped

    monkeypatch.setattr(builtins, "open", _guard_path(builtins.open))
    monkeypatch.setattr(Path, "open", _guard_path(Path.open))
    monkeypatch.setattr(Path, "read_bytes", _guard_path(Path.read_bytes))
    monkeypatch.setattr(np, "memmap", _guard_path(np.memmap))
    monkeypatch.setattr(np, "fromfile", _guard_path(np.fromfile))

    torch.manual_seed(707)
    m_tst = LoopedQubitEnsembleGPT(_tiny_looped_cfg(num_loops=3)).to(dev)
    l_tst, _ = m_tst.forward_loss(idx, targets)
    l_tst.backward()
    assert abs(float(l_tst.item()) - float(l_ref.item())) == 0.0
    assert torch.equal(m_tst.read_in.phase_table.phase_fp32.grad, g_ref)
    m_tst.eval()
    with torch.no_grad():
        m_tst.prepare_eval_cache()
        nll_tst, _, _ = m_tst.eval_chunked_logits_loss_top1(m_tst.extract_readout_features(idx), targets, eval_chunk_size=64)
    assert abs(nll_tst - nll_ref) == 0.0

    idx_alt = idx.clone()
    idx_alt[:, 9:] = (idx_alt[:, 9:] + 7) % (TEST_VALID_VOCAB_SIZE - 1)
    for l_mode, k_mode in (("fixed", "per_step"), ("fixed", "shared_prefix"), ("adaptive_ouro", "per_step"), ("adaptive_mor", "per_step")):
        torch.manual_seed(708)
        m_iso = LoopedQubitEnsembleGPT(_tiny_looped_cfg(num_loops=4, loop_mode=l_mode, kv_mode=k_mode)).to(dev)
        m_iso.eval()
        with torch.no_grad():
            h_base, aux_b = m_iso(idx, return_loop_states=True, compact_active_tokens=True)
            h_alt, aux_a = m_iso(idx_alt, return_loop_states=True, compact_active_tokens=True)
        assert float((h_base[:, :8] - h_alt[:, :8]).abs().max().item()) == 0.0
        for t_idx in range(4):
            assert float((aux_b["loop_states"][t_idx][:, :8] - aux_a["loop_states"][t_idx][:, :8]).abs().max().item()) == 0.0


def test_int8_phase_reload_parity_exact() -> None:
    """Test 5: Bit-exact int8 export/reload & exact readout feature/CE parity."""
    dev = torch.device("cpu")
    torch.manual_seed(505)
    model = LoopedQubitEnsembleGPT(_tiny_looped_cfg(num_loops=3, ve_mode="phase_table")).to(dev)
    bundle = build_looped_qubit_ensemble_optimizers(model, opt_cfg=QubitEnsembleOptConfig(use_tail_ema=False, enable_fast_ema=False))
    idx, targets = _make_sample_batch(2, 16, dev, seed=55)

    for _ in range(2):
        assert bundle.muon_opt is not None and bundle.adam_opt is not None
        bundle.muon_opt.zero_grad(set_to_none=True)
        bundle.adam_opt.zero_grad(set_to_none=True)
        loss, _ = model.forward_loss(idx, targets)
        loss.backward()
        bundle.muon_opt.step()
        bundle.adam_opt.step()
        model.wrap_phases_()

    model.eval()
    with torch.no_grad():
        model.prepare_eval_cache()
        h_before = model.extract_readout_features(idx)
        nll_b, hits_b, n_b = model.eval_chunked_logits_loss_top1(h_before, targets, eval_chunk_size=64)

        exported = model.export_int8_phases()
        for q_t in exported.values():
            assert q_t.dtype == torch.int8
            assert int(q_t.min().item()) >= -128 and int(q_t.max().item()) <= 127
        for mod in model.modules():
            if isinstance(mod, Int8EquatorialPhaseTable):
                mod.phase_fp32.zero_()
        model.load_int8_phases_(exported)
        reexported = model.export_int8_phases()
        for k, q_t in exported.items():
            assert torch.equal(reexported[k], q_t)

        model.prepare_eval_cache()
        h_after = model.extract_readout_features(idx)
        nll_a, hits_a, n_a = model.eval_chunked_logits_loss_top1(h_after, targets, eval_chunk_size=64)

    assert float((h_before - h_after).abs().max().item()) <= INT8_FEAT_DELTA_TOL
    assert abs((nll_b / n_b) - (nll_a / n_a)) <= INT8_CE_DELTA_TOL
    assert hits_b == hits_a


def test_eval_only_loop_diagnostics_q4_oversmoothing_and_zero_training_penalty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 6: Zero training purity penalty & eval-only Q4 + over-smoothing loop diagnostics."""
    dev = torch.device("cpu")
    torch.manual_seed(606)
    model = LoopedQubitEnsembleGPT(_tiny_looped_cfg(num_loops=3, core_layers=2, macro_schedule="1:1")).to(dev)
    idx, targets = _make_sample_batch(2, 16, dev, seed=66)

    def _forbid_eval_diag(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Eval-only diagnostic invoked during training!")

    monkeypatch.setattr(model, "compute_loop_diagnostics", _forbid_eval_diag)
    monkeypatch.setattr(_auditor_mod, "audit_model_entanglement_and_impurity", _forbid_eval_diag)

    model.train()
    loss, aux = model.forward_loss(idx, targets)
    assert "cond_purity_loss" not in aux and "aux_purity_loss" not in aux
    loss.backward()
    model.zero_grad(set_to_none=True)
    monkeypatch.undo()

    diag = model.compute_loop_diagnostics(idx)
    assert len(diag["per_loop"]) == 3
    required_keys = (
        "marginal_purity_mean", "tebd_chi_eff", "tebd_saturation_ratio", "mutual_info_mean",
        "shared_entropy_fraction", "axis2_noncommutativity", "quadrant", "pairwise_token_fidelity",
        "iteration_contraction_residual", "rdm_purity_drift",
    )
    for row in diag["per_loop"]:
        for key in required_keys:
            assert key in row
        assert 0.0 <= float(row["pairwise_token_fidelity"]) <= MAX_OVERSMOOTHING_FIDELITY
        assert float(row["iteration_contraction_residual"]) >= MIN_CONTRACTION_RESIDUAL
        assert math.isfinite(float(row["marginal_purity_mean"]))
    assert math.isfinite(float(diag["iso_err"]))
    assert not any(p.grad is not None for p in model.parameters())


def test_adaptive_ouro_exit_probs_and_kl_regularization() -> None:
    """Test 7: Ouro stick-breaking sum-to-1, uniform KL=0 check, & nonzero halting gradients."""
    dev = torch.device("cpu")
    torch.manual_seed(707)
    model = LoopedQubitEnsembleGPT(_tiny_looped_cfg(loop_mode="adaptive_ouro", num_loops=4, ouro_kl_beta=0.05)).to(dev)
    idx, targets = _make_sample_batch(2, 16, dev, seed=77)

    model.train()
    loss, aux = model.forward_loss(idx, targets)
    ep = aux["exit_probs"]
    assert tuple(ep.shape) == (2, 16, 4)
    assert bool((ep >= 0.0).all().item())
    assert torch.allclose(ep.sum(dim=-1), torch.ones((2, 16)), atol=EXIT_PROB_SUM_ATOL)
    assert float(aux["expected_loops"].min().item()) >= 1.0 - 1e-4
    assert float(aux["expected_loops"].max().item()) <= 4.0 + 1e-4
    assert "kl_exit_loss" in aux and float(aux["kl_exit_loss"].item()) <= 1.0e-5
    loss.backward()
    assert model.halting_gate.halt_proj.weight.grad is not None and float(model.halting_gate.halt_proj.weight.grad.norm().item()) > 0.0
    assert model.halting_gate.halt_proj.bias.grad is not None and float(model.halting_gate.halt_proj.bias.grad.norm().item()) > 0.0

    with torch.no_grad():
        model.halting_gate.halt_proj.bias.fill_(3.0)
    _, aux_skew = model.forward_loss(idx, targets)
    assert float(aux_skew["kl_exit_loss"].item()) > 1.0e-3


@pytest.mark.parametrize("loop_mode", ["adaptive_ouro", "adaptive_mor"])
def test_adaptive_mor_and_ouro_active_token_compaction_parity_and_speedup(loop_mode: str) -> None:
    """Test 8: Compaction parity (`compact=True` vs `False`) & strict compute reduction on early exits."""
    dev = torch.device("cpu")
    torch.manual_seed(808)
    model = LoopedQubitEnsembleGPT(
        _tiny_looped_cfg(loop_mode=loop_mode, num_loops=4, early_exit_threshold=0.50)
    ).to(dev)
    idx, _ = _make_sample_batch(2, 32, dev, seed=88)

    with torch.no_grad():
        if loop_mode == "adaptive_ouro":
            model.halting_gate.halt_proj.weight.normal_(0.0, 3.0)
            model.halting_gate.halt_proj.bias.fill_(0.0)
        else:
            model.halting_gate.mor_router.weight.normal_(0.0, 0.35)
            model.halting_gate.mor_router.bias.copy_(torch.tensor([0.1, -0.6, -0.6, 0.5], device=dev))

    model.eval()
    with torch.no_grad():
        with _StrictLoopedQuantumGuard(check_forbidden=False) as dense_ops:
            h_dense, aux_d = model(idx, compact_active_tokens=False)
        with _StrictLoopedQuantumGuard(check_forbidden=False) as compact_ops:
            h_compact, aux_c = model(idx, compact_active_tokens=True)

    assert torch.equal(aux_c["exit_steps"], aux_d["exit_steps"])
    early_frac = float((aux_c["exit_steps"] < 4).float().mean().item())
    assert 0.15 < early_frac < 0.85, f"Expected split early/late exits, got early_frac={early_frac:.3f}"

    max_diff = float((h_compact.float() - h_dense.float()).abs().max().item())
    assert max_diff <= COMPACTION_PARITY_ATOL_FP32, f"Compaction fp32 parity diff {max_diff} > tol"

    if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 512 * 1024 * 1024:
        cu_dev = torch.device("cuda")
        for cu_bond_dim in (1, 2):
            torch.manual_seed(809 if cu_bond_dim == 1 else 810)
            m_cu = LoopedQubitEnsembleGPT(
                _tiny_looped_cfg(loop_mode=loop_mode, num_loops=4, bond_dim=cu_bond_dim, early_exit_threshold=0.50)
            ).to(cu_dev).eval()
            with torch.no_grad():
                if loop_mode == "adaptive_ouro":
                    m_cu.halting_gate.halt_proj.weight.normal_(0.0, 3.0)
                    m_cu.halting_gate.halt_proj.bias.fill_(0.0)
                else:
                    m_cu.halting_gate.mor_router.weight.normal_(0.0, 0.35)
                    m_cu.halting_gate.mor_router.bias.copy_(torch.tensor([0.1, -0.6, -0.6, 0.5], device=cu_dev))
                idx_cu = idx.to(cu_dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                    h_bf_dense, aux_bf_d = m_cu(idx_cu, compact_active_tokens=False)
                    h_bf_compact, aux_bf_c = m_cu(idx_cu, compact_active_tokens=True)
            assert torch.equal(aux_bf_c["exit_steps"], aux_bf_d["exit_steps"])
            bf_early = float((aux_bf_c["exit_steps"] < 4).float().mean().item())
            assert 0.0 < bf_early < 1.0, f"Expected split CUDA exits for bond_dim={cu_bond_dim}, got {bf_early:.3f}"
            bf_diff = float((h_bf_compact.float() - h_bf_dense.float()).abs().max().item())
            assert bf_diff <= COMPACTION_PARITY_ATOL_BF16, f"Compaction bf16 parity diff {bf_diff} (bond_dim={cu_bond_dim})"

    assert compact_ops.gemm_macs < int(0.85 * dense_ops.gemm_macs), (
        f"Expected compacted GEMM MACs < 85% dense, got {compact_ops.gemm_macs} vs {dense_ops.gemm_macs}"
    )

    m_full = LoopedQubitEnsembleGPT(_tiny_looped_cfg(loop_mode="fixed", num_loops=4)).to(dev)
    m_full.eval()
    with torch.no_grad():
        with _StrictLoopedQuantumGuard(check_forbidden=False) as full_ops:
            m_full(idx)
    mean_active_frac = float(aux_c["exit_steps"].float().mean().item()) / 4.0
    assert mean_active_frac < 0.75
    assert compact_ops.gemm_macs < int(0.85 * full_ops.gemm_macs)


def test_shared_prefix_grad_checkpoint_parity_and_single_kv_proj() -> None:
    """Test 9: `use_grad_checkpoint=True` + `kv_mode='shared_prefix'` caches K/V at t=0 with exact parity."""
    dev = torch.device("cpu")
    idx, tgt = _make_sample_batch(2, 16, dev, seed=88)

    torch.manual_seed(456)
    m_nockpt = LoopedQubitEnsembleGPT(
        _tiny_looped_cfg(
            loop_mode="fixed", kv_mode="shared_prefix", num_loops=3,
            macro_schedule="1:2", core_layers=3, use_grad_checkpoint=False,
        )
    ).to(dev)
    torch.manual_seed(456)
    m_ckpt = LoopedQubitEnsembleGPT(
        _tiny_looped_cfg(
            loop_mode="fixed", kv_mode="shared_prefix", num_loops=3,
            macro_schedule="1:2", core_layers=3, use_grad_checkpoint=True, grad_checkpoint_mode="all",
        )
    ).to(dev)

    k_calls = [0]
    orig_k = m_ckpt.core_blocks[1].k_proj.forward

    def _counted_k(*args: Any, **kwargs: Any) -> Any:
        k_calls[0] += 1
        return orig_k(*args, **kwargs)

    m_ckpt.core_blocks[1].k_proj.forward = _counted_k  # type: ignore[method-assign]
    l0, _ = m_nockpt.forward_loss(idx, tgt)
    l0.backward()
    l1, _ = m_ckpt.forward_loss(idx, tgt)
    assert k_calls[0] == 1, f"Expected k_proj called 1 time in forward, got {k_calls[0]}"
    l1.backward()

    assert abs(float(l0.detach()) - float(l1.detach())) < 1.0e-5
    max_gdiff = max(
        float((p0.grad - p1.grad).abs().max().item())
        for p0, p1 in zip(m_nockpt.parameters(), m_ckpt.parameters())
        if p0.grad is not None and p1.grad is not None
    )
    assert max_gdiff < 1.0e-5


def test_cond_schur_off_parity_against_conditioning_block() -> None:
    """Test 10: `cond_schur_mode='off'` in `run_cond_block_kv_aware` matches `forward_with_vac`."""
    dev = torch.device("cpu")
    idx, _ = _make_sample_batch(2, 24, dev, seed=88)
    torch.manual_seed(909)
    model = LoopedQubitEnsembleGPT(_tiny_looped_cfg(cond_schur_mode="off", macro_schedule="1:1", core_layers=2)).to(dev).eval()
    blk = model.core_blocks[1]
    d_ids, _, _, v0, ve, sr, si = model._prepare_inputs(idx, None)
    with torch.no_grad():
        r1, i1, _, _ = blk.forward_with_vac(sr, si, d_ids, v0, ve[0], None)
        r2, i2, _, _, _ = run_cond_block_kv_aware(blk, (sr, si), (d_ids, v0, ve[0]), use_shared_prefix=True)
    max_diff = max(float((a - b).abs().max().item()) for a, b in zip(r1 + i1, r2 + i2))
    assert max_diff < 1.0e-5


def test_algebraic_p_vac_and_isometric_concat_compaction_parity() -> None:
    """Test 11: `use_algebraic_p_vac=True` & `adaptive_ouro + isometric_concat + 1:2` compaction parity."""
    dev = torch.device("cpu")
    idx, _ = _make_sample_batch(2, 24, dev, seed=88)

    for lm in ("adaptive_mor", "adaptive_ouro"):
        torch.manual_seed(808)
        mp = LoopedQubitEnsembleGPT(
            _tiny_looped_cfg(loop_mode=lm, num_loops=4, use_algebraic_p_vac=True, early_exit_threshold=0.50)
        ).to(dev).eval()
        with torch.no_grad():
            if lm == "adaptive_ouro":
                mp.halting_gate.halt_proj.weight.normal_(0.0, 3.0)
            else:
                mp.halting_gate.mor_router.weight.normal_(0.0, 0.35)
                mp.halting_gate.mor_router.bias.copy_(torch.tensor([0.1, -0.6, -0.6, 0.5], device=dev))
            hd, ad = mp(idx, compact_active_tokens=False)
            hc, ac = mp(idx, compact_active_tokens=True)
        assert torch.equal(ac["exit_steps"], ad["exit_steps"])
        assert float((hc.float() - hd.float()).abs().max().item()) <= COMPACTION_PARITY_ATOL_FP32

    for kv_m in ("per_step", "shared_prefix"):
        torch.manual_seed(808)
        mi = LoopedQubitEnsembleGPT(
            _tiny_looped_cfg(
                loop_mode="adaptive_ouro", kv_mode=kv_m, injection_mode="isometric_concat",
                num_loops=4, macro_schedule="1:2", core_layers=3, early_exit_threshold=0.50,
            )
        ).to(dev).eval()
        with torch.no_grad():
            mi.halting_gate.halt_proj.weight.normal_(0.0, 3.0)
            hd_i, ad_i = mi(idx, compact_active_tokens=False)
            hc_i, ac_i = mi(idx, compact_active_tokens=True)
        assert torch.equal(ac_i["exit_steps"], ad_i["exit_steps"])
        assert float((hc_i.float() - hd_i.float()).abs().max().item()) <= COMPACTION_PARITY_ATOL_FP32

    if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 512 * 1024 * 1024:
        cu_dev = torch.device("cuda")
        idx_cu = idx.to(cu_dev)
        for lm in ("adaptive_mor", "adaptive_ouro"):
            for kv_m in ("per_step", "shared_prefix"):
                torch.manual_seed(811)
                mp_cu = LoopedQubitEnsembleGPT(
                    _tiny_looped_cfg(
                        loop_mode=lm, kv_mode=kv_m, num_loops=4, use_algebraic_p_vac=True, early_exit_threshold=0.50
                    )
                ).to(cu_dev).eval()
                with torch.no_grad():
                    if lm == "adaptive_ouro":
                        mp_cu.halting_gate.halt_proj.weight.normal_(0.0, 3.0)
                    else:
                        mp_cu.halting_gate.mor_router.weight.normal_(0.0, 0.35)
                        mp_cu.halting_gate.mor_router.bias.copy_(torch.tensor([0.1, -0.6, -0.6, 0.5], device=cu_dev))
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                        _, _, _, pv_d, _ = mp_cu.forward_backbone_with_aux(idx_cu, compact_active_tokens=False)
                        _, _, _, pv_c, _ = mp_cu.forward_backbone_with_aux(idx_cu, compact_active_tokens=True)
                        hd_cu, ad_cu = mp_cu(idx_cu, compact_active_tokens=False)
                        hc_cu, ac_cu = mp_cu(idx_cu, compact_active_tokens=True)
                assert torch.equal(ac_cu["exit_steps"], ad_cu["exit_steps"])
                assert pv_d is not None and pv_c is not None
                assert float((pv_c.float() - pv_d.float()).abs().max().item()) <= CUDA_PVAC_PARITY_ATOL
                assert float((hc_cu.float() - hd_cu.float()).abs().max().item()) <= COMPACTION_PARITY_ATOL_BF16


def test_speedrun_post_measure_hook_populates_live_logs_and_model_cards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 12: `post_measure_hook` persists `loop_diagnostics`, `int8_reload_delta`, & `projected_8xh100`."""
    import scripts.run_looped_quantum_speedrun as rls

    monkeypatch.setenv("QDL_DATA_DIR", str(tmp_path))
    assert not rls.LoopedCliConfig().out_json.startswith(".cache/live_logs/")
    s2_cfg = rls.LoopedCliConfig(stage="stage2_long_horizon", arms="auto")
    assert rls._resolve_arm_keys(s2_cfg) == rls.STAGE2_ARM_KEYS
    for adaptive_arm in ("arm5_adaptive_ouro_k4", "arm6_adaptive_mor_k4"):
        assert not rls.build_arm_adapter(adaptive_arm, rls.LoopedCliConfig(tiny=False), "cuda").custom_cfg.enable_eval_compaction
        assert rls.build_arm_adapter(adaptive_arm, rls.LoopedCliConfig(tiny=True), "cuda").custom_cfg.enable_eval_compaction

    m_bf_chk = LoopedQubitEnsembleGPT(_tiny_looped_cfg(loop_mode="adaptive_ouro")).eval()
    assert not m_bf_chk._has_bf16_core_weights()
    m_bf_chk.core_blocks.to(torch.bfloat16)
    assert m_bf_chk._has_bf16_core_weights()

    out_report = tmp_path / "m3_smoke_report.json"
    rc = rls.main([
        "--stage", "stage1_iso_shootout",
        "--arms", "arm3_fixed_k3",
        "--tiny",
        "--synthetic-tokens", "128",
        "--seq-len", "32",
        "--batch-tokens", "32",
        "--micro-batch-size", "1",
        "--eval-batch-size", "4",
        "--max-tokens-m", "0.000032",
        "--eval-interval-m", "0.000032",
        "--no-certify-10m",
        "--no-compile",
        "--project-8xh100",
        "--device", "cpu",
        "--out-json", str(out_report),
    ])
    assert rc == 0

    live_res_path = tmp_path / "live_logs" / "w92_m3_arm3_fixed_k3_results.json"
    card_path = tmp_path / "model_cards" / "w92_m3_arm3_fixed_k3.json"
    assert live_res_path.exists() and card_path.exists() and out_report.exists()

    live_data = json.loads(live_res_path.read_text(encoding="utf-8"))
    assert live_data["measured"]["loop_diagnostics"]
    assert live_data["measured"]["int8_reload_delta"] == 0.0
    assert live_data["projected_8xh100"] is not None
    assert "nominal" in live_data["projected_8xh100"]
    assert live_data["measured"]["num_layers"] == 5

    card_data = json.loads(card_path.read_text(encoding="utf-8"))
    assert card_data["run_key"] == "w92_m3_arm3_fixed_k3"
    assert card_data["status"] == "COMPLETED"
    assert card_data["architecture"]["family"] == "looped_qubit_ensemble"
    assert card_data["telemetry"]["best_val_ce"] is not None


def test_post_step0_compile_step0_audits_adapter_and_cuda_parity() -> None:
    """Test 13: Step-0 audits pre-compile, idempotent `enable_compiled_blocks`, adapter wiring, & CUDA parity."""
    from torch.utils.flop_counter import FlopCounterMode
    from qdlblocks.benchmarks.speedrun_adapters import LoopedQubitEnsembleSpeedrunAdapter
    from qdlblocks.benchmarks.speedrun_harness import SpeedrunConfig
    import scripts.run_looped_quantum_speedrun as rls

    assert rls.LoopedCliConfig().compile_model is True
    assert rls.build_arm_adapter("arm3_fixed_k3", rls.LoopedCliConfig(tiny=True), "cuda").compile_model is True
    assert rls.build_arm_adapter("arm3_fixed_k3", rls.LoopedCliConfig(tiny=True, compile_model=False), "cuda").compile_model is False
    assert rls._resolve_effective_micro_batch_size(rls.LoopedCliConfig(batch_tokens=16384, seq_len=1024, micro_batch_size=0), torch.device("cpu")) == rls.AUTO_MICRO_BATCH_12GIB
    assert rls.AUTO_MICRO_BATCH_12GIB == 1 and rls.AUTO_MICRO_BATCH_22GIB == 2

    dev_cpu = torch.device("cpu")
    torch.manual_seed(913)
    m_cpu = LoopedQubitEnsembleGPT(_tiny_looped_cfg(num_loops=2, loop_mode="fixed")).to(dev_cpu)
    assert m_cpu._compiled_trunk_fn is None
    pre_keys = list(m_cpu.state_dict().keys())

    idx_c, tgt_c = _make_sample_batch(2, 16, dev_cpu, seed=91)
    with _StrictLoopedQuantumGuard(check_forbidden=True) as s_guard:
        psi_r, psi_i, _, _, _ = m_cpu.forward_backbone_with_aux(idx_c)
        (psi_r.float().square().sum() + psi_i.float().square().sum()).backward()
    assert s_guard.forbidden_hits() == {} and s_guard.complex_alloc_ops == []
    m_cpu.zero_grad(set_to_none=True)

    with FlopCounterMode(display=False) as fc_pre:
        l_pre, _ = m_cpu.forward_loss(idx_c, tgt_c)
        l_pre.backward()
    assert fc_pre.get_total_flops() > 0
    m_cpu.zero_grad(set_to_none=True)

    s1 = m_cpu.enable_compiled_blocks(dynamic=False)
    assert s1["already_compiled"] is False and s1["dynamic"] is False
    assert s1["compiled_mlp_count"] > 0 and s1["compiled_cond_count"] > 0
    assert list(m_cpu.state_dict().keys()) == pre_keys
    assert not any("_orig_mod" in k for k in m_cpu.state_dict())
    s2 = m_cpu.enable_compiled_blocks(dynamic=False)
    assert s2["already_compiled"] is True

    with _StrictLoopedQuantumGuard(check_forbidden=False) as post_guard:
        with FlopCounterMode(display=False) as fc_post:
            l_post, _ = m_cpu.forward_loss(idx_c, tgt_c)
            l_post.backward()
    assert post_guard.complex_alloc_ops == []
    assert fc_post.get_total_flops() > 0

    adapter_off = LoopedQubitEnsembleSpeedrunAdapter(name="t_off", model_cfg=_tiny_looped_cfg(), compile_model=False)
    adapter_off.configure_run(SpeedrunConfig(run_key="t_off", device="cpu", compile_model=True), total_steps=4)
    adapter_off.build_fresh_model(dev_cpu)
    adapter_off.activate_post_step0_compile()
    assert adapter_off.model._compiled_trunk_fn is None  # type: ignore[union-attr]

    if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 512 * 1024 * 1024:
        cu_dev = torch.device("cuda")
        for lm in ("fixed", "adaptive_ouro"):
            torch.manual_seed(914)
            m_eager = LoopedQubitEnsembleGPT(_tiny_looped_cfg(loop_mode=lm, num_loops=3, early_exit_threshold=0.50)).to(cu_dev)
            torch.manual_seed(914)
            adapter_on = LoopedQubitEnsembleSpeedrunAdapter(
                name=f"t_{lm}", model_cfg=_tiny_looped_cfg(loop_mode=lm, num_loops=3, early_exit_threshold=0.50), compile_model=True
            )
            adapter_on.configure_run(SpeedrunConfig(run_key=f"t_{lm}", device="cuda", compile_model=True), total_steps=4)
            m_comp = adapter_on.build_fresh_model(cu_dev)
            assert isinstance(m_comp, LoopedQubitEnsembleGPT)
            assert m_comp._compiled_trunk_fn is None

            idx_g, tgt_g = _make_sample_batch(2, 32, cu_dev, seed=92)
            with _StrictLoopedQuantumGuard(check_forbidden=True) as step0_guard:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                    pr0, pi0, _, _, _ = m_comp.forward_backbone_with_aux(idx_g)
                    (pr0.float().square().sum() + pi0.float().square().sum()).backward()
            assert step0_guard.forbidden_hits() == {} and step0_guard.complex_alloc_ops == []
            m_comp.zero_grad(set_to_none=True)

            adapter_on.activate_post_step0_compile()
            assert m_comp._compiled_trunk_fn is not None and adapter_on.compile_summary is not None

            m_eager.train()
            m_comp.train()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                le, _ = m_eager.forward_loss(idx_g, tgt_g)
                lc, _ = m_comp.forward_loss(idx_g, tgt_g)
            assert torch.isfinite(lc) and abs(float(lc.item()) - float(le.item())) <= COMPACTION_PARITY_ATOL_BF16
            le.backward()
            lc.backward()
            for (ne, pe), (nc, pc) in zip(m_eager.named_parameters(), m_comp.named_parameters()):
                if not pe.requires_grad or "halting_gate" in ne:
                    continue
                assert pc.grad is not None and bool(torch.isfinite(pc.grad).all().item()), f"Bad grad {nc}"
                assert float((pe.grad.float() - pc.grad.float()).abs().max().item()) < 0.25

            if lm == "adaptive_ouro":
                m_comp.eval()
                with torch.no_grad():
                    m_comp.halting_gate.halt_proj.weight.normal_(0.0, 3.0)
                    m_comp.halting_gate.halt_proj.bias.fill_(0.0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                        hd, ad = m_comp(idx_g, compact_active_tokens=False)
                        hc, ac = m_comp(idx_g, compact_active_tokens=True)
                assert torch.equal(ac["exit_steps"], ad["exit_steps"])
                assert float((hc.float() - hd.float()).abs().max().item()) <= COMPACTION_PARITY_ATOL_BF16
