"""Mathematical, Precision, Zero-Data-Peek, and Strict-Op Invariants for Qubit-Ensemble LM (`M1`/`M2`).

Verifies `PROJECT.md §4.1–4.3` and `ORIGINAL_REQUEST.md` (`2026-11-20T17:16:46Z`) acceptance criteria:
- Zero `exp`/`softmax`/`logsumexp`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min` in ReadIn, TEBD, Householder.
- Zero `torch.complex64`/`torch.complex128` hot-path allocations on CUDA `bfloat16` forward+backward.
- `Int8EquatorialPhaseTable`: lossless `int8` round-trip, `S^1` wrap, circular STE across `+-pi`, `fp32` master.
- Path A & Path B unit-norm preservation and strict zero-data-peek Step-0 construction/training.
- Rule-9 autograd efficiency and strict AST/autograd linting compliance on M1/M2 modules.
"""

from __future__ import annotations

import builtins
import inspect
import math
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qdlblocks.benchmarks.autograd_efficiency_auditor import (
    COMPLEX_DTYPES,
    STRICT_FORBIDDEN_QUANTUM_OPS,
    OpCountingDispatchMode,
    StrictQuantumDispatchMode,
    audit_chunked_nll_autograd_efficiency,
)
from qdlblocks.layers.axis2_householder_entangler import (
    Axis2HouseholderConfig,
    Axis2HouseholderEntangler,
)
from qdlblocks.layers.qubit_phase_lift import (
    Int8EquatorialPhaseTable,
    QubitEnsembleReadIn,
    QubitEnsembleReadout,
    QubitPhaseLiftConfig,
    QubitReadoutConfig,
)
from qdlblocks.layers.qubit_tebd_brickwork import (
    TEBDBrickworkConfig,
    TEBDBrickworkLayer,
    from_product_registers,
)
from scripts.ast_signature_and_length_linter import LinterConfig, audit_python_file
from scripts.custom_autograd_efficiency_linter import lint_autograd_source

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
UNIT_NORM_ATOL_BF16: float = 5.0e-3
UNIT_NORM_MEAN_ATOL_BF16: float = 1.0e-3
UNIT_NORM_ATOL_FP32: float = 1.0e-6
PHASE_WRAP_ATOL: float = 1.0e-5
MAX_BWD_TO_FWD_POW_RATIO: float = 1.05
MAX_BWD_TO_FWD_GEMM_RATIO: float = 3.50
SMALL_VOCAB_SIZE: int = 256
SMALL_VALID_VOCAB_SIZE: int = 250
SMALL_BOS_TOKEN_ID: int = 249
FULL_VOCAB_SIZE: int = 50304
FULL_VALID_VOCAB_SIZE: int = 50257
FULL_BOS_TOKEN_ID: int = 50256

M1_M2_MODULE_PATHS: tuple[str, ...] = (
    "src/qdlblocks/layers/qubit_phase_lift.py",
    "src/qdlblocks/layers/qubit_tebd_brickwork.py",
    "src/qdlblocks/layers/axis2_householder_entangler.py",
    "src/qdlblocks/benchmarks/qubit_ensemble_eval.py",
    "src/qdlblocks/benchmarks/entanglement_impurity_auditor.py",
)


def _build_phase_table(vocab_size: int, num_phases: int) -> Int8EquatorialPhaseTable:
    """Construct `Int8EquatorialPhaseTable` across positional `(vocab_size, num_phases)` or `(cfg)` init."""
    sig = inspect.signature(Int8EquatorialPhaseTable.__init__)
    param_names = [name for name in sig.parameters if name != "self"]
    if len(param_names) == 1 and param_names[0] in ("cfg", "config"):
        cfg = QubitPhaseLiftConfig(
            vocab_size=vocab_size,
            valid_vocab_size=vocab_size,
            num_phases=num_phases,
            num_registers=max(1, num_phases // 2),
            qubits_per_register=2,
            subspace_dim=4,
        )
        return Int8EquatorialPhaseTable(cfg)
    return Int8EquatorialPhaseTable(vocab_size, num_phases)


def _assert_zero_forbidden_fwd_bwd(
    label: str,
    run_fn: Callable[[], torch.Tensor],
) -> None:
    """Execute `loss = run_fn()` and `loss.backward()` verifying zero forbidden quantum ops."""
    with StrictQuantumDispatchMode() as fwd_mode:
        loss = run_fn()
    with StrictQuantumDispatchMode() as bwd_mode:
        loss.backward()
    assert fwd_mode.forbidden_hits() == {}, (
        f"{label} forward dispatched forbidden ops: {fwd_mode.forbidden_hits()} "
        f"(clamp_min_bounds={fwd_mode.clamp_min_bounds})"
    )
    assert bwd_mode.forbidden_hits() == {}, (
        f"{label} backward dispatched forbidden ops: {bwd_mode.forbidden_hits()} "
        f"(clamp_min_bounds={bwd_mode.clamp_min_bounds})"
    )


def _make_unit_complex_pair(
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    requires_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create unit-L2 complex `(re, im)` tensors on `device` in `dtype` without `complex64`."""
    re = torch.randn(shape, device=device, dtype=torch.float32)
    im = torch.randn(shape, device=device, dtype=torch.float32)
    inv = torch.rsqrt(re.square().sum(dim=-1, keepdim=True) + im.square().sum(dim=-1, keepdim=True) + 1.0e-8)
    re_out = (re * inv).to(dtype).detach().requires_grad_(requires_grad)
    im_out = (im * inv).to(dtype).detach().requires_grad_(requires_grad)
    return re_out, im_out


def test_strict_dispatch_mode_catches_forbidden_ops_and_complex64() -> None:
    """Positive control: verify `StrictQuantumDispatchMode` detects every forbidden op and `complex64`."""
    x = torch.randn((3, 5), dtype=torch.float32, requires_grad=True)
    with StrictQuantumDispatchMode() as mode:
        bad = (
            torch.exp(x).sum()
            + F.softmax(x, dim=-1).sum()
            + F.log_softmax(x, dim=-1).sum()
            + torch.logsumexp(x, dim=-1).sum()
            + F.relu(x).sum()
            + torch.sigmoid(x).sum()
            + torch.tanh(x).sum()
            + F.softplus(x).sum()
            + x.clamp_min(0.0).sum()
        )
        c = torch.complex(x, x)
        bad = bad + c.real.sum()
    hits = mode.forbidden_hits()
    for expected in (
        "aten.exp",
        "aten._softmax",
        "aten._log_softmax",
        "aten.logsumexp",
        "aten.relu",
        "aten.sigmoid",
        "aten.tanh",
        "aten.softplus",
        "aten.clamp_min",
    ):
        assert hits.get(expected, 0) >= 1, f"StrictQuantumDispatchMode missed {expected}: {hits}"
    assert len(mode.complex_alloc_ops) >= 1


def test_zero_forbidden_ops_across_readin_tebd_and_householder() -> None:
    """Verify `QubitEnsembleReadIn` (Path A & B), `TEBDBrickworkLayer`, and `Axis2HouseholderEntangler` are exp/softmax/relu-free."""
    torch.manual_seed(11)
    device = torch.device("cpu")
    idx = torch.randint(0, SMALL_VALID_VOCAB_SIZE, (2, 8), dtype=torch.long)

    # 1. QubitEnsembleReadIn — Path A (Kronecker k=2, d_sub=4) & Path A (k=4, d_sub=16) & Path B
    for cfg in (
        QubitPhaseLiftConfig(
            vocab_size=SMALL_VOCAB_SIZE,
            valid_vocab_size=SMALL_VALID_VOCAB_SIZE,
            num_phases=16,
            num_registers=8,
            qubits_per_register=2,
            subspace_dim=4,
            lift_mode="kronecker",
            bos_token_id=SMALL_BOS_TOKEN_ID,
        ),
        QubitPhaseLiftConfig(
            vocab_size=SMALL_VOCAB_SIZE,
            valid_vocab_size=SMALL_VALID_VOCAB_SIZE,
            num_phases=16,
            num_registers=4,
            qubits_per_register=4,
            subspace_dim=16,
            lift_mode="kronecker",
            bos_token_id=SMALL_BOS_TOKEN_ID,
        ),
        QubitPhaseLiftConfig(
            vocab_size=SMALL_VOCAB_SIZE,
            valid_vocab_size=SMALL_VALID_VOCAB_SIZE,
            num_phases=16,
            num_registers=8,
            qubits_per_register=2,
            subspace_dim=4,
            lift_mode="double_phase_stiefel",
            bos_token_id=SMALL_BOS_TOKEN_ID,
        ),
    ):
        readin = QubitEnsembleReadIn(cfg)

        def _run_readin() -> torch.Tensor:
            psi_re, psi_im, z_re, z_im = readin(idx)
            return psi_re.square().sum() + psi_im.square().sum() + 0.1 * (z_re.square().sum() + z_im.square().sum())

        _assert_zero_forbidden_fwd_bwd(f"QubitEnsembleReadIn({cfg.lift_mode}, d={cfg.subspace_dim})", _run_readin)

    # 2. TEBDBrickworkLayer — cayley / stiefel, even_odd / born_butterfly
    for u_mode, p_mode in (("cayley", "even_odd"), ("stiefel", "even_odd"), ("cayley", "born_butterfly")):
        tebd_cfg = TEBDBrickworkConfig(
            num_registers=8,
            subspace_dim=4,
            bond_dim=4,
            num_sweeps=1,
            mgs_iters=2,
            unitary_mode=u_mode,  # type: ignore[arg-type]
            pairing_mode=p_mode,  # type: ignore[arg-type]
            pair_chunk_size=4,
        )
        tebd = TEBDBrickworkLayer(tebd_cfg)

        def _run_tebd() -> torch.Tensor:
            psi_re, psi_im = _make_unit_complex_pair((2, 6, 8, 4), device, torch.float32, requires_grad=True)
            mps = from_product_registers(psi_re, psi_im, tebd_cfg.bond_dim)
            out_re, out_im, _ = tebd(mps.sites_re, mps.sites_im)
            return sum(r.float().square().sum() + i.float().square().sum() for r, i in zip(out_re, out_im))

        _assert_zero_forbidden_fwd_bwd(f"TEBDBrickworkLayer({u_mode}, {p_mode})", _run_tebd)

    # 3. Axis2HouseholderEntangler — trig & cayley
    doc_ids = torch.zeros((2, 8), dtype=torch.long)
    doc_ids[:, 4:] = 1
    for g_mode in ("trig", "cayley"):
        h_cfg = Axis2HouseholderConfig(
            num_heads=4,
            head_dim=8,
            top_k=3,
            boson_power=2,
            query_chunk_size=4,
            gate_mode=g_mode,  # type: ignore[arg-type]
            bos_token_id=SMALL_BOS_TOKEN_ID,
        )
        ent = Axis2HouseholderEntangler(h_cfg)

        def _run_householder() -> torch.Tensor:
            pr, pi = _make_unit_complex_pair((2, 4, 8, 8), device, torch.float32, requires_grad=True)
            qr, qi = _make_unit_complex_pair((2, 4, 8, 8), device, torch.float32, requires_grad=True)
            kr, ki = _make_unit_complex_pair((2, 4, 8, 8), device, torch.float32, requires_grad=True)
            or_t, oi_t = ent(pr, pi, qr, qi, kr, ki, doc_ids=doc_ids, reverse_order=False)
            return (or_t * (qr + 0.5)).sum() + (oi_t * (ki - 0.3)).sum()

        _assert_zero_forbidden_fwd_bwd(f"Axis2HouseholderEntangler({g_mode})", _run_householder)


def _cast_module_keep_phase_fp32(mod: nn.Module, device: torch.device) -> None:
    """Move module to CUDA `bfloat16` while preserving `Int8EquatorialPhaseTable.phase_fp32` in `float32`."""
    mod.to(device=device)
    for sub in mod.modules():
        if isinstance(sub, Int8EquatorialPhaseTable):
            sub.phase_fp32.data = sub.phase_fp32.data.to(device=device, dtype=torch.float32)
        else:
            for p_name, param in sub.named_parameters(recurse=False):
                if param is not None and p_name != "phase_fp32":
                    param.data = param.data.to(device=device, dtype=torch.bfloat16)
            for _, buf in sub.named_buffers(recurse=False):
                if buf is not None and buf.is_floating_point():
                    buf.data = buf.data.to(device=device, dtype=torch.bfloat16)


def test_zero_complex64_hot_path_allocations_on_cuda_bfloat16() -> None:
    """Verify CUDA `bfloat16` fwd+bwd in ReadIn, TEBD, and Householder allocates ZERO `complex64`/`complex128`."""
    assert torch.cuda.is_available(), "CUDA GPU is required for native bfloat16 hot-path allocation verification."
    torch.manual_seed(23)
    device = torch.device("cuda")
    idx = torch.randint(0, SMALL_VALID_VOCAB_SIZE, (2, 16), device=device, dtype=torch.long)

    # Path A & Path B ReadIn
    for mode in ("kronecker", "double_phase_stiefel"):
        cfg = QubitPhaseLiftConfig(
            vocab_size=SMALL_VOCAB_SIZE,
            valid_vocab_size=SMALL_VALID_VOCAB_SIZE,
            num_phases=16,
            num_registers=8,
            qubits_per_register=2,
            subspace_dim=4,
            lift_mode=mode,  # type: ignore[arg-type]
            bos_token_id=SMALL_BOS_TOKEN_ID,
        )
        readin = QubitEnsembleReadIn(cfg)
        _cast_module_keep_phase_fp32(readin, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with StrictQuantumDispatchMode() as fwd_mode:
                psi_re, psi_im, z_re, _ = readin(idx)
                loss = psi_re.float().square().sum() + psi_im.float().square().sum() + 0.1 * z_re.float().square().sum()
            with StrictQuantumDispatchMode() as bwd_mode:
                loss.backward()
        assert psi_re.dtype == torch.bfloat16 and psi_im.dtype == torch.bfloat16
        assert fwd_mode.complex_alloc_ops == [], f"ReadIn({mode}) fwd allocated complex: {fwd_mode.complex_alloc_ops}"
        assert bwd_mode.complex_alloc_ops == [], f"ReadIn({mode}) bwd allocated complex: {bwd_mode.complex_alloc_ops}"

    # TEBDBrickworkLayer
    tebd_cfg = TEBDBrickworkConfig(num_registers=8, subspace_dim=4, bond_dim=4, unitary_mode="cayley", pair_chunk_size=4)
    tebd = TEBDBrickworkLayer(tebd_cfg).to(device=device, dtype=torch.bfloat16)
    pr, pi = _make_unit_complex_pair((2, 8, 8, 4), device, torch.bfloat16, requires_grad=True)
    mps = from_product_registers(pr, pi, tebd_cfg.bond_dim)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        with StrictQuantumDispatchMode() as fwd_mode:
            out_re, out_im, _ = tebd(mps.sites_re, mps.sites_im)
            loss = sum(r.float().square().sum() + i.float().square().sum() for r, i in zip(out_re, out_im))
        with StrictQuantumDispatchMode() as bwd_mode:
            loss.backward()
    assert all(r.dtype == torch.bfloat16 and i.dtype == torch.bfloat16 for r, i in zip(out_re, out_im))
    assert fwd_mode.complex_alloc_ops == [], f"TEBD fwd allocated complex: {fwd_mode.complex_alloc_ops}"
    assert bwd_mode.complex_alloc_ops == [], f"TEBD bwd allocated complex: {bwd_mode.complex_alloc_ops}"

    # Axis2HouseholderEntangler
    h_cfg = Axis2HouseholderConfig(num_heads=4, head_dim=16, top_k=4, query_chunk_size=8, gate_mode="trig")
    ent = Axis2HouseholderEntangler(h_cfg).to(device=device, dtype=torch.bfloat16)
    hp_r, hp_i = _make_unit_complex_pair((2, 4, 16, 16), device, torch.bfloat16, requires_grad=True)
    hq_r, hq_i = _make_unit_complex_pair((2, 4, 16, 16), device, torch.bfloat16, requires_grad=True)
    hk_r, hk_i = _make_unit_complex_pair((2, 4, 16, 16), device, torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        with StrictQuantumDispatchMode() as fwd_mode:
            or_t, oi_t = ent(hp_r, hp_i, hq_r, hq_i, hk_r, hk_i)
            loss = (or_t.float() * hq_r.float()).sum() + (oi_t.float() * hk_i.float()).sum()
        with StrictQuantumDispatchMode() as bwd_mode:
            loss.backward()
    assert or_t.dtype == torch.bfloat16 and oi_t.dtype == torch.bfloat16
    assert fwd_mode.complex_alloc_ops == [], f"Householder fwd allocated complex: {fwd_mode.complex_alloc_ops}"
    assert bwd_mode.complex_alloc_ops == [], f"Householder bwd allocated complex: {bwd_mode.complex_alloc_ops}"


def test_int8_phase_table_roundtrip_wrap_ste_and_fp32_master() -> None:
    """Verify `Int8EquatorialPhaseTable`: lossless `int8` round-trip, `S^1` wrap, circular STE, and `fp32` master."""
    torch.manual_seed(37)
    table = _build_phase_table(vocab_size=64, num_phases=16)
    assert table.phase_fp32.dtype == torch.float32
    assert tuple(table.phase_fp32.shape) == (64, 16)
    assert float(table.phase_fp32.min().item()) >= -math.pi - 1e-6
    assert float(table.phase_fp32.max().item()) <= math.pi + 1e-6

    # 1. Lossless int8 export & load_int8_ round-trip
    q1 = table.export_int8()
    assert q1.dtype == torch.int8
    assert tuple(q1.shape) == (64, 16)
    assert int(q1.min().item()) >= -128 and int(q1.max().item()) <= 127

    with torch.no_grad():
        table.phase_fp32.zero_()
    table.load_int8_(q1)
    q2 = table.export_int8()
    assert torch.equal(q1, q2), "export_int8() -> load_int8_() -> export_int8() must be lossless."

    # 2. Exact S^1 periodicity via wrap_phases_()
    with torch.no_grad():
        table.phase_fp32[0] = torch.tensor(
            [-3.0 * math.pi, -math.pi - 0.15, math.pi, math.pi + 0.25, 2.0 * math.pi, 5.0 * math.pi - 0.05]
            + [0.5] * 10,
            dtype=torch.float32,
        )
        cos_before = torch.cos(table.phase_fp32[0]).clone()
        sin_before = torch.sin(table.phase_fp32[0]).clone()
    table.wrap_phases_()
    wrapped = table.phase_fp32[0]
    assert bool((wrapped >= -math.pi - 1e-6).all()) and bool((wrapped < math.pi + 1e-6).all())
    assert torch.allclose(torch.cos(wrapped), cos_before, atol=PHASE_WRAP_ATOL)
    assert torch.allclose(torch.sin(wrapped), sin_before, atol=PHASE_WRAP_ATOL)

    # 3. Circular STE nonzero gradient flow across +-pi & no bfloat16 ULP stall
    with torch.no_grad():
        table.phase_fp32[1].fill_(math.pi - 0.004)
        table.phase_fp32[2].fill_(-math.pi + 0.004)
        table.phase_fp32[3].fill_(0.25)
    idx = torch.tensor([1, 2, 3], dtype=torch.long)
    phi_ste = table(idx)
    assert phi_ste.dtype == torch.float32
    loss = (1.0 - torch.cos(phi_ste - 1.2)).sum()
    loss.backward()
    grad = table.phase_fp32.grad
    assert grad is not None and bool(torch.isfinite(grad).all())
    for row in (1, 2, 3):
        assert float(grad[row].abs().min().item()) > 1e-3, f"Zero/stalled STE gradient on row {row}"

    # Verify small update near +-pi is not ULP-stalled and wraps cleanly
    pre_row1 = table.phase_fp32[1].clone().detach()
    with torch.no_grad():
        table.phase_fp32.add_(-0.003 * grad)  # small LR step < bfloat16 ULP (0.0156 at pi)
    assert not torch.equal(table.phase_fp32[1], pre_row1), "Master phase_fp32 stalled on small step near pi."
    table.wrap_phases_()
    assert bool((table.phase_fp32 >= -math.pi - 1e-6).all()) and bool((table.phase_fp32 < math.pi + 1e-6).all())

    # 4. phase_fp32 remains float32 inside QubitEnsembleReadIn even under autocast/bf16 cast
    cfg = QubitPhaseLiftConfig(
        vocab_size=64, valid_vocab_size=60, num_phases=16, num_registers=8, qubits_per_register=2, subspace_dim=4
    )
    readin = QubitEnsembleReadIn(cfg)
    if torch.cuda.is_available():
        _cast_module_keep_phase_fp32(readin, torch.device("cuda"))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pr, _, _, _ = readin(torch.tensor([[1, 2, 3]], device="cuda", dtype=torch.long))
        assert pr.dtype == torch.bfloat16
    for sub in readin.modules():
        if isinstance(sub, Int8EquatorialPhaseTable):
            assert sub.phase_fp32.dtype == torch.float32


def test_readin_unit_norm_path_a_and_path_b() -> None:
    """Verify Path A (Kronecker) & Path B (Double-Phase Stiefel) output unit-norm registers in fp32 & bf16."""
    torch.manual_seed(47)
    idx = torch.randint(0, SMALL_VALID_VOCAB_SIZE, (3, 12), dtype=torch.long)
    configs = (
        QubitPhaseLiftConfig(
            vocab_size=SMALL_VOCAB_SIZE,
            valid_vocab_size=SMALL_VALID_VOCAB_SIZE,
            num_phases=16,
            num_registers=8,
            qubits_per_register=2,
            subspace_dim=4,
            lift_mode="kronecker",
            bos_token_id=SMALL_BOS_TOKEN_ID,
        ),
        QubitPhaseLiftConfig(
            vocab_size=SMALL_VOCAB_SIZE,
            valid_vocab_size=SMALL_VALID_VOCAB_SIZE,
            num_phases=32,
            num_registers=8,
            qubits_per_register=4,
            subspace_dim=16,
            lift_mode="kronecker",
            bos_token_id=SMALL_BOS_TOKEN_ID,
        ),
        QubitPhaseLiftConfig(
            vocab_size=SMALL_VOCAB_SIZE,
            valid_vocab_size=SMALL_VALID_VOCAB_SIZE,
            num_phases=16,
            num_registers=8,
            qubits_per_register=2,
            subspace_dim=4,
            lift_mode="double_phase_stiefel",
            bos_token_id=SMALL_BOS_TOKEN_ID,
        ),
        QubitPhaseLiftConfig(
            vocab_size=SMALL_VOCAB_SIZE,
            valid_vocab_size=SMALL_VALID_VOCAB_SIZE,
            num_phases=32,
            num_registers=4,
            qubits_per_register=4,
            subspace_dim=16,
            lift_mode="double_phase_stiefel",
            bos_token_id=SMALL_BOS_TOKEN_ID,
        ),
    )
    for cfg in configs:
        readin = QubitEnsembleReadIn(cfg)
        psi_re, psi_im, z_re, z_im = readin(idx)
        assert tuple(psi_re.shape) == (3, 12, cfg.num_registers, cfg.subspace_dim)
        assert tuple(psi_im.shape) == (3, 12, cfg.num_registers, cfg.subspace_dim)
        assert z_re.shape[:2] == (3, 12) and z_im.shape[:2] == (3, 12)
        norms = (psi_re.float().square().sum(dim=-1) + psi_im.float().square().sum(dim=-1)).sqrt()
        err = (norms - 1.0).abs()
        tol = UNIT_NORM_ATOL_BF16 if psi_re.dtype == torch.bfloat16 else UNIT_NORM_ATOL_FP32
        assert float(err.max().item()) < tol, (
            f"Unit-norm violation in {cfg.lift_mode} d={cfg.subspace_dim}: max_err={err.max().item()}"
        )
        if psi_re.dtype == torch.bfloat16:
            assert float(err.mean().item()) < UNIT_NORM_MEAN_ATOL_BF16


def test_zero_data_peek_step0_and_readout_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ReadIn+Readout construction and Step-0 fwd/bwd succeed identically with FineWeb shards blocked."""
    in_cfg = QubitPhaseLiftConfig(
        vocab_size=FULL_VOCAB_SIZE,
        valid_vocab_size=FULL_VALID_VOCAB_SIZE,
        num_phases=16,
        num_registers=8,
        qubits_per_register=2,
        subspace_dim=4,
        lift_mode="double_phase_stiefel",
        bos_token_id=FULL_BOS_TOKEN_ID,
    )
    idx = torch.tensor([[10, 250, 1024, FULL_BOS_TOKEN_ID, 42, 777]], dtype=torch.long)
    targets = torch.tensor([[250, 1024, FULL_BOS_TOKEN_ID, 42, 777, -100]], dtype=torch.long)

    def _run_step0(mode: str) -> tuple[float, torch.Tensor, float, float, int]:
        torch.manual_seed(999)
        readin = QubitEnsembleReadIn(in_cfg)
        ro_cfg = QubitReadoutConfig(
            readout_mode=mode,  # type: ignore[arg-type]
            num_registers=in_cfg.num_registers,
            subspace_dim=in_cfg.subspace_dim,
            rays_per_register=8,
            num_groups=4,
            num_prototypes=64,
            vocab_size=FULL_VOCAB_SIZE,
            valid_vocab_size=FULL_VALID_VOCAB_SIZE,
            eval_chunk_size=4096,
        )
        readout = QubitEnsembleReadout(ro_cfg)
        phase_table = getattr(readin, "phase_table", None)
        psi_re, psi_im, _, _ = readin(idx)
        loss, metrics = readout.forward_loss(psi_re, psi_im, targets, phase_table=phase_table)
        assert isinstance(metrics, dict)
        loss.backward()
        with torch.no_grad():
            h_read = readout.extract_readout_features(psi_re.detach(), psi_im.detach())
            nll_sum, top1_ok, valid_cnt = readout.eval_chunked_logits_loss_top1(h_read, targets)
        grad_snap = readin.phase_table.phase_fp32.grad.detach().clone() if hasattr(readin, "phase_table") else torch.zeros(1)
        return float(loss.item()), grad_snap, float(nll_sum), float(top1_ok), int(valid_cnt)

    baseline = {mode: _run_step0(mode) for mode in ("parseval_proto", "grouped_coincidence", "coupled_proto")}

    orig_open = builtins.open
    orig_path_open = Path.open
    orig_path_read_bytes = Path.read_bytes
    orig_np_memmap = np.memmap
    orig_np_fromfile = np.fromfile

    def _guard_path(path_obj: object) -> None:
        s = str(path_obj)
        if "fineweb" in s.lower() or s.endswith(".bin"):
            raise AssertionError(f"Zero-data-peek violation: attempted shard access {s!r}")

    def _guarded_open(file: object, *args: Any, **kwargs: Any) -> Any:
        _guard_path(file)
        return orig_open(file, *args, **kwargs)  # type: ignore[arg-type]

    def _guarded_path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        _guard_path(self)
        return orig_path_open(self, *args, **kwargs)

    def _guarded_read_bytes(self: Path) -> bytes:
        _guard_path(self)
        return orig_path_read_bytes(self)

    def _guarded_memmap(filename: object, *args: Any, **kwargs: Any) -> Any:
        _guard_path(filename)
        return orig_np_memmap(filename, *args, **kwargs)

    def _guarded_fromfile(file: object, *args: Any, **kwargs: Any) -> Any:
        _guard_path(file)
        return orig_np_fromfile(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _guarded_open)
    monkeypatch.setattr(Path, "open", _guarded_path_open)
    monkeypatch.setattr(Path, "read_bytes", _guarded_read_bytes)
    monkeypatch.setattr(np, "memmap", _guarded_memmap)
    monkeypatch.setattr(np, "fromfile", _guarded_fromfile)

    for mode in ("parseval_proto", "grouped_coincidence", "coupled_proto"):
        loss_v, grad_v, nll_sum, top1_ok, valid_cnt = _run_step0(mode)
        b_loss, b_grad, _, _, _ = baseline[mode]
        assert abs(loss_v - b_loss) == 0.0
        assert torch.equal(grad_v, b_grad)
        assert valid_cnt == 5, f"Expected 5 non-ignored tokens, got {valid_cnt}"
        assert math.isfinite(nll_sum) and nll_sum > 0.0
        assert 0.0 <= top1_ok <= float(valid_cnt)


def test_rule9_autograd_efficiency_and_strict_linter() -> None:
    """Verify Rule-9 autograd efficiency on Readout/Householder and `--strict` AST/autograd lint on M1/M2 files."""
    from qdlblocks.layers.qubit_phase_lift import (
        _GroupedCoincidenceBornChunkedCEFn,
        _GroupedM4CoincidenceChunkedCEFn,
        _ParsevalProtoChunkedCEFn,
    )

    torch.manual_seed(109)
    # 1. Direct Rule-9 audit on all three custom chunked CE autograd.Functions
    y_flat = torch.randint(0, 250, (32,), dtype=torch.long)
    h_p = torch.randn((32, 64), dtype=torch.float32, requires_grad=True)
    w_p = torch.randn((250, 64), dtype=torch.float32, requires_grad=True)
    rep_parseval = audit_chunked_nll_autograd_efficiency(
        lambda: _ParsevalProtoChunkedCEFn.apply(h_p, w_p, y_flat, None, (10.0, 0.25, 16)),
        fn_name="_ParsevalProtoChunkedCEFn",
        num_chunks=2,
        forbid_exponential_ops=False,
    )
    assert rep_parseval.passed, f"Rule-9 failed for _ParsevalProtoChunkedCEFn: {rep_parseval}"

    h_m = torch.randn((4, 32, 16), dtype=torch.float32, requires_grad=True)
    w_m = torch.randn((4, 250, 16), dtype=torch.float32, requires_grad=True)
    rep_m4 = audit_chunked_nll_autograd_efficiency(
        lambda: _GroupedM4CoincidenceChunkedCEFn.apply(h_m, w_m, y_flat, None, (10.0, 0.0, 0.25, 0.22, 0.14, 4.0, 0.5), 16),
        fn_name="_GroupedM4CoincidenceChunkedCEFn",
        num_chunks=2,
        forbid_exponential_ops=False,
    )
    assert rep_m4.passed, f"Rule-9 failed for _GroupedM4CoincidenceChunkedCEFn: {rep_m4}"

    povm_t = torch.zeros((250,), dtype=torch.float32, requires_grad=True)
    rep_born = audit_chunked_nll_autograd_efficiency(
        lambda: _GroupedCoincidenceBornChunkedCEFn.apply(h_m, w_m, povm_t, y_flat, 16),
        fn_name="_GroupedCoincidenceBornChunkedCEFn",
        num_chunks=2,
        forbid_exponential_ops=True,
    )
    assert rep_born.passed, f"Rule-9 failed for _GroupedCoincidenceBornChunkedCEFn: {rep_born}"

    # 2. End-to-end QubitEnsembleReadout GEMM & exp efficiency across readout modes
    in_cfg = QubitPhaseLiftConfig(
        vocab_size=256, valid_vocab_size=250, num_phases=16, num_registers=8, qubits_per_register=2, subspace_dim=4
    )
    readin = QubitEnsembleReadIn(in_cfg)
    targets = y_flat.view(4, 8)
    for mode, ce_mode in (
        ("parseval_proto", "compiled_m4"),
        ("coupled_proto", "compiled_m4"),
        ("grouped_coincidence", "compiled_m4"),
        ("grouped_coincidence", "poly_born"),
    ):
        ro_cfg = QubitReadoutConfig(
            readout_mode=mode,  # type: ignore[arg-type]
            num_registers=8,
            subspace_dim=4,
            rays_per_register=8,
            num_groups=4,
            num_prototypes=64,
            vocab_size=256,
            valid_vocab_size=250,
            eval_chunk_size=128,
            coincidence_ce_mode=ce_mode,  # type: ignore[arg-type]
        )
        readout = QubitEnsembleReadout(ro_cfg)
        pr, pi = _make_unit_complex_pair((4, 8, 8, 4), torch.device("cpu"), torch.float32, requires_grad=True)
        with OpCountingDispatchMode() as r_fwd:
            r_loss, _ = readout.forward_loss(pr, pi, targets, phase_table=getattr(readin, "phase_table", None))
        with OpCountingDispatchMode() as r_bwd:
            r_loss.backward()
        fwd_gemm = sum(r_fwd.op_counts.get(k, 0) for k in ("aten.bmm", "aten.mm", "aten.addmm"))
        bwd_gemm = sum(r_bwd.op_counts.get(k, 0) for k in ("aten.bmm", "aten.mm", "aten.addmm"))
        gemm_ratio = float(bwd_gemm) / float(max(1, fwd_gemm))
        assert gemm_ratio <= MAX_BWD_TO_FWD_GEMM_RATIO, f"{mode}:{ce_mode} total GEMM ratio {gemm_ratio:.2f} > 3.5"
        if ce_mode == "poly_born":
            assert r_fwd.op_counts.get("aten.exp", 0) == 0 and r_bwd.op_counts.get("aten.exp", 0) == 0

    # 3. Rule-9 OpCounting audit on _SequentialHouseholderAdjointFn & Axis2HouseholderEntangler
    from qdlblocks.layers.axis2_householder_entangler import _SequentialHouseholderAdjointFn

    psi_in_r, psi_in_i = _make_unit_complex_pair((16, 8, 2), torch.device("cpu"), torch.float32, requires_grad=True)
    phi_r, phi_i = _make_unit_complex_pair((16, 3, 8), torch.device("cpu"), torch.float32, requires_grad=True)
    tau_r = torch.full((16, 3), -0.05, dtype=torch.float32, requires_grad=True)
    tau_i = torch.full((16, 3), -0.30, dtype=torch.float32, requires_grad=True)
    with OpCountingDispatchMode() as sf_fwd:
        so_r, so_i = _SequentialHouseholderAdjointFn.apply(psi_in_r, psi_in_i, phi_r, phi_i, tau_r, tau_i)
        sf_loss = so_r.sum() + so_i.sum()
    with OpCountingDispatchMode() as sf_bwd:
        sf_loss.backward()
    assert sf_fwd.op_counts.get("aten.pow", 0) == 0 and sf_bwd.op_counts.get("aten.pow", 0) == 0
    assert sf_fwd.op_counts.get("aten.exp", 0) == 0 and sf_bwd.op_counts.get("aten.exp", 0) == 0

    ent = Axis2HouseholderEntangler(Axis2HouseholderConfig(num_heads=4, head_dim=8, top_k=3, query_chunk_size=4))
    pr, pi = _make_unit_complex_pair((2, 4, 8, 8), torch.device("cpu"), torch.float32, requires_grad=True)
    qr, qi = _make_unit_complex_pair((2, 4, 8, 8), torch.device("cpu"), torch.float32, requires_grad=True)
    kr, ki = _make_unit_complex_pair((2, 4, 8, 8), torch.device("cpu"), torch.float32, requires_grad=True)
    with OpCountingDispatchMode() as h_fwd:
        or_t, oi_t = ent(pr, pi, qr, qi, kr, ki)
        h_loss = (or_t * qr).sum() + (oi_t * ki).sum()
    with OpCountingDispatchMode() as h_bwd:
        h_loss.backward()
    h_fwd_gemm = max(1, sum(h_fwd.op_counts.get(k, 0) for k in ("aten.bmm", "aten.mm", "aten.addmm")))
    h_bwd_gemm = sum(h_bwd.op_counts.get(k, 0) for k in ("aten.bmm", "aten.mm", "aten.addmm"))
    assert float(h_bwd_gemm) / float(h_fwd_gemm) <= MAX_BWD_TO_FWD_GEMM_RATIO
    assert h_fwd.op_counts.get("aten.exp", 0) == 0 and h_bwd.op_counts.get("aten.exp", 0) == 0

    # 4. Static AST strict linter + custom autograd linter across M1/M2 modules
    ast_cfg = LinterConfig(paths=M1_M2_MODULE_PATHS, strict=True)
    for rel_path in M1_M2_MODULE_PATHS:
        full_path = _REPO_ROOT / rel_path
        assert full_path.exists(), f"Missing M1/M2 deliverable: {full_path}"
        ast_row = audit_python_file(str(full_path), ast_cfg)
        assert ast_row["passed"], f"AST strict lint failed for {rel_path}: {ast_row['violations']}"
        _, auto_violations = lint_autograd_source(full_path.read_text(encoding="utf-8"), file_path=rel_path)
        assert auto_violations == [], f"Custom autograd lint failed for {rel_path}: {auto_violations}"
