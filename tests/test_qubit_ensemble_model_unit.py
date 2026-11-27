"""Unit & CUDA Tests for Milestone M3: Triton `<BOS>`+SW Attention, Conditioning Block, & `QubitEnsembleEntangledGPT`."""

from __future__ import annotations

import builtins
import math
from pathlib import Path
import sys
from typing import Any, Callable

import pytest
import torch
from torch import Tensor

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qdlblocks.benchmarks.autograd_efficiency_auditor import OpCountingDispatchMode
from qdlblocks.benchmarks.entanglement_impurity_auditor import (
    QUADRANT_Q1_FACTORIZED_PURE,
    QUADRANT_Q4_HEALTHY_ENTANGLED,
    audit_model_entanglement_and_impurity,
    meets_winning_q4_acceptance,
)
from qdlblocks.benchmarks.qubit_ensemble_eval import evaluate_qubit_ensemble_rep64k, evaluate_qubit_ensemble_shard0_validation
from qdlblocks.kernels.qubit_born_doc_attn_triton import (
    BornDocSWAttnConfig,
    _eager_causal_pboson_doc_sw_attn,
    flash_causal_pboson_doc_sw_attn_triton,
)
from qdlblocks.layers.qubit_conditioning_block import (
    ConditioningBlockConfig,
    ControlledMcWeenyPurifier,
    QuantumConditioningBlock,
    compute_doc_ids_from_tokens,
)
from qdlblocks.layers.qubit_tebd_brickwork import from_product_registers
from qdlblocks.models.qubit_ensemble_entangled_gpt import (
    COHERENT_SKIP_ETA_FLOOR,
    QuantumCoherentBlock,
    QubitEnsembleEntangledGPT,
    QubitEnsembleModelConfig,
    build_qubit_ensemble_model,
    classify_qubit_ensemble_parameters,
)
from qdlblocks.optim.muon import StiefelMuon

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
)
COMPLEX_DTYPES: tuple[torch.dtype, ...] = (torch.complex64, torch.complex128)


class _StrictM3QuantumGuard(OpCountingDispatchMode):
    """Verify zero forbidden nonlinearities, zero `.clamp_min`, and zero `complex64`/`complex128`."""

    def __init__(self) -> None:
        super().__init__()
        for op in STRICT_FORBIDDEN_QUANTUM_OPS:
            self.op_counts.setdefault(op, 0)
        self.complex_ops: list[str] = []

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
            self.complex_ops.append(str(func))
        return out

    def forbidden_hits(self) -> dict[str, int]:
        return {op: int(self.op_counts.get(op, 0)) for op in STRICT_FORBIDDEN_QUANTUM_OPS if self.op_counts.get(op, 0) > 0}


def _make_unit_qkv(bsz: int, heads: int, seq_t: int, d_h: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, ...]:
    tensors = []
    for _ in range(3):
        xr = torch.randn(bsz, heads, seq_t, d_h, device=device, dtype=torch.float32)
        xi = torch.randn(bsz, heads, seq_t, d_h, device=device, dtype=torch.float32)
        inv = torch.rsqrt((xr * xr + xi * xi).sum(dim=-1, keepdim=True) + 1.0e-7)
        tensors.append((xr * inv).to(dtype).detach().requires_grad_(True))
        tensors.append((xi * inv).to(dtype).detach().requires_grad_(True))
    return tuple(tensors)


def _small_cfg(**overrides: Any) -> QubitEnsembleModelConfig:
    defaults: dict[str, Any] = {
        "vocab_size": TEST_VOCAB_SIZE,
        "valid_vocab_size": TEST_VALID_VOCAB_SIZE,
        "bos_token_id": TEST_BOS_TOKEN_ID,
        "num_phases": 32,
        "num_registers": 8,
        "qubits_per_register": 2,
        "subspace_dim": 4,
        "bond_dim": 4,
        "num_attn_heads": 2,
        "num_layers": 4,
        "window_size": 16,
        "num_ve_banks": 1,
        "num_prototypes": 32,
        "rays_per_register": 4,
        "eval_vocab_chunk_size": 64,
        "train_chunk_size": 32,
    }
    defaults.update(overrides)
    return QubitEnsembleModelConfig(**defaults)


def test_eager_attn_gradcheck_and_doc_window_isolation_cpu() -> None:
    torch.manual_seed(101)
    bsz, heads, seq_t, d_h = 1, 2, 10, 4
    qr, qi, kr, ki, vr, vi = _make_unit_qkv(bsz, heads, seq_t, d_h, torch.device("cpu"), torch.float64)
    vac = torch.full((heads,), 0.05, dtype=torch.float64, requires_grad=True)
    doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    cfg = BornDocSWAttnConfig(window_size=3, eps=1.0e-6, normalize_out=False, query_chunk_size=4)

    def _fn(a, b, c, d, e, f, v):
        o_r, o_i = _eager_causal_pboson_doc_sw_attn((a, b), (c, d), (e, f), doc_ids=doc_ids, vac_floor=v, cfg=cfg)
        return o_r + 0.5 * o_i

    assert torch.autograd.gradcheck(_fn, (qr, qi, kr, ki, vr, vi, vac), eps=1e-6, atol=1e-4)

    with _StrictM3QuantumGuard() as guard:
        o_r, o_i = flash_causal_pboson_doc_sw_attn_triton((qr.float(), qi.float()), (kr.float(), ki.float()), (vr.float(), vi.float()), doc_ids=doc_ids, vac_floor=vac.float(), cfg=cfg)
        (o_r.square().sum() + o_i.square().sum()).backward()
    assert guard.forbidden_hits() == {}
    assert guard.complex_ops == []

    # Perturbing doc 1 tokens must have 0.0 impact on doc 0 outputs and grads
    kr2, ki2 = kr.detach().clone().requires_grad_(True), ki.detach().clone().requires_grad_(True)
    vr2, vi2 = vr.detach().clone().requires_grad_(True), vi.detach().clone().requires_grad_(True)
    with torch.no_grad():
        kr2[:, :, 4:] = -kr2[:, :, 4:]
        vr2[:, :, 4:] = -vr2[:, :, 4:]
    ref_r, ref_i = _eager_causal_pboson_doc_sw_attn((qr, qi), (kr, ki), (vr, vi), doc_ids=doc_ids, vac_floor=vac, cfg=cfg)
    alt_r, alt_i = _eager_causal_pboson_doc_sw_attn((qr, qi), (kr2, ki2), (vr2, vi2), doc_ids=doc_ids, vac_floor=vac, cfg=cfg)
    assert float((ref_r[:, :, :4] - alt_r[:, :, :4]).abs().max().item()) == 0.0
    assert float((ref_i[:, :, :4] - alt_i[:, :, :4]).abs().max().item()) == 0.0

    # Window W=3: perturbing s=0 must produce 0.0 diff at t >= 3 within same doc
    doc_same = torch.zeros((1, seq_t), dtype=torch.long)
    vr3 = vr.detach().clone()
    vr3[:, :, 0] = -vr3[:, :, 0]
    r_base, _ = _eager_causal_pboson_doc_sw_attn((qr, qi), (kr, ki), (vr, vi), doc_ids=doc_same, vac_floor=vac, cfg=cfg)
    r_pert, _ = _eager_causal_pboson_doc_sw_attn((qr, qi), (kr, ki), (vr3, vi), doc_ids=doc_same, vac_floor=vac, cfg=cfg)
    assert float((r_base[:, :, 3:] - r_pert[:, :, 3:]).abs().max().item()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity")
@pytest.mark.parametrize("window_size", [0, 64])
@pytest.mark.parametrize("normalize_out", [False, True])
def test_triton_vs_eager_parity_doc_isolation_and_vac_grad_cuda(window_size: int, normalize_out: bool) -> None:
    torch.manual_seed(202)
    dev = torch.device("cuda")
    bsz, heads, seq_t, d_h = 2, 4, 96, 16
    qr, qi, kr, ki, vr, vi = _make_unit_qkv(bsz, heads, seq_t, d_h, dev, torch.float32)
    vac = torch.full((heads,), 0.02, device=dev, dtype=torch.float32, requires_grad=True)
    doc_ids = torch.zeros((bsz, seq_t), device=dev, dtype=torch.long)
    doc_ids[:, 40:] = 1
    doc_ids[1, 75:] = 2
    cfg = BornDocSWAttnConfig(window_size=window_size, eps=1.0e-6, normalize_out=normalize_out)

    with _StrictM3QuantumGuard() as guard:
        tri_r, tri_i = flash_causal_pboson_doc_sw_attn_triton((qr, qi), (kr, ki), (vr, vi), doc_ids=doc_ids, vac_floor=vac, cfg=cfg)
        g_r, g_i = torch.randn_like(tri_r), torch.randn_like(tri_i)
        (tri_r * g_r + tri_i * g_i).sum().backward()
    assert guard.forbidden_hits() == {}
    assert guard.complex_ops == []

    tri_grads = [t.grad.detach().clone() for t in (qr, qi, kr, ki, vr, vi, vac) if t.grad is not None]
    for t in (qr, qi, kr, ki, vr, vi, vac):
        t.grad = None

    eag_r, eag_i = _eager_causal_pboson_doc_sw_attn((qr, qi), (kr, ki), (vr, vi), doc_ids=doc_ids, vac_floor=vac, cfg=cfg)
    (eag_r * g_r + eag_i * g_i).sum().backward()
    eag_grads = [t.grad.detach().clone() for t in (qr, qi, kr, ki, vr, vi, vac) if t.grad is not None]

    assert float((tri_r - eag_r).abs().max().item()) < 2.0e-3
    assert float((tri_i - eag_i).abs().max().item()) < 2.0e-3
    assert len(tri_grads) == 7 and len(eag_grads) == 7
    if not normalize_out:
        assert float(tri_grads[-1].abs().max().item()) > 1.0e-4
    for tg, eg in zip(tri_grads, eag_grads):
        assert float((tg - eg).abs().max().item()) < 5.0e-3

    # Doc isolation on Triton CUDA: perturb doc >=1, check doc 0 is bitwise 0.0 diff
    kr_p = kr.detach().clone()
    vr_p = vr.detach().clone()
    kr_p[:, :, 40:] = -kr_p[:, :, 40:]
    vr_p[:, :, 40:] = -vr_p[:, :, 40:]
    with torch.no_grad():
        alt_r, alt_i = flash_causal_pboson_doc_sw_attn_triton((qr, qi), (kr_p, ki), (vr_p, vi), doc_ids=doc_ids, vac_floor=vac, cfg=cfg)
    assert float((tri_r[:, :, :40] - alt_r[:, :, :40]).abs().max().item()) == 0.0
    assert float((tri_i[:, :, :40] - alt_i[:, :, :40]).abs().max().item()) == 0.0

    # BF16 autocast forward+backward check
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        bf_r, bf_i = flash_causal_pboson_doc_sw_attn_triton((qr.bfloat16(), qi.bfloat16()), (kr.bfloat16(), ki.bfloat16()), (vr.bfloat16(), vi.bfloat16()), doc_ids=doc_ids, vac_floor=vac, cfg=cfg)
        assert bf_r.dtype == torch.bfloat16 and bf_i.dtype == torch.bfloat16
        (bf_r.float().square().sum() + bf_i.float().square().sum()).backward()


def test_conditioning_block_and_mcweeny_invariants() -> None:
    torch.manual_seed(303)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bsz, seq_t, num_m, d_sub, chi = 2, 20, 8, 4, 4
    cfg = ConditioningBlockConfig(
        num_registers=num_m, subspace_dim=d_sub, bond_dim=chi, num_attn_heads=2, window_size=8, has_ve=True, has_v0=True
    )
    blk = QuantumConditioningBlock(cfg).to(dev)
    tokens = torch.randint(0, TEST_VALID_VOCAB_SIZE, (bsz, seq_t), device=dev)
    tokens[:, 10] = TEST_BOS_TOKEN_ID
    doc_ids = compute_doc_ids_from_tokens(tokens, bos_token_id=TEST_BOS_TOKEN_ID)

    psi_re = torch.randn(bsz, seq_t, num_m, d_sub, device=dev)
    psi_im = torch.randn(bsz, seq_t, num_m, d_sub, device=dev)
    mps = from_product_registers(psi_re, psi_im, bond_dim=chi)
    v0 = (torch.randn(bsz, seq_t, num_m * d_sub, device=dev), torch.randn(bsz, seq_t, num_m * d_sub, device=dev))
    ve = (torch.randn(bsz, seq_t, num_m * d_sub, device=dev), torch.randn(bsz, seq_t, num_m * d_sub, device=dev))

    with _StrictM3QuantumGuard() as guard:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            out_re, out_im, x_cond = blk(mps.sites_re, mps.sites_im, doc_ids=doc_ids, v0_pair=v0, ve_pair=ve)
            loss = sum((s.float().square().sum() for s in out_re)) + sum((s.float().square().sum() for s in out_im))
            loss = loss + x_cond[0].float().square().sum()
        loss.backward()

    assert guard.forbidden_hits() == {}
    assert guard.complex_ops == []
    for s_in_r, s_in_i, s_out_r, s_out_i in zip(mps.sites_re, mps.sites_im, out_re, out_im):
        n_in = (s_in_r.float().square() + s_in_i.float().square()).sum(dim=(-3, -2, -1))
        n_out = (s_out_r.float().square() + s_out_i.float().square()).sum(dim=(-3, -2, -1))
        assert float((n_in - n_out).abs().max().item()) < 2.0e-2
    for name, p in blk.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"

    purifier = ControlledMcWeenyPurifier(subspace_dim=d_sub, num_registers=num_m, purity_ceil=0.85).to(dev)
    ya_r, ya_i = torch.randn(bsz, seq_t, num_m, d_sub, device=dev), torch.randn(bsz, seq_t, num_m, d_sub, device=dev)
    ys_r, ys_i = torch.randn(bsz, seq_t, num_m, d_sub, device=dev), torch.randn(bsz, seq_t, num_m, d_sub, device=dev)
    pr, pi = purifier(ya_r, ya_i, ys_r, ys_i)
    gr = torch.matmul(pr.float().transpose(-1, -2), pr.float()) + torch.matmul(pi.float().transpose(-1, -2), pi.float())
    gi = torch.matmul(pr.float().transpose(-1, -2), pi.float()) - torch.matmul(pi.float().transpose(-1, -2), pr.float())
    purity = (gr.square() + gi.square()).sum(dim=(-2, -1))
    assert float(purity.min().item()) > (1.0 / d_sub) + 0.02
    assert float(purity.max().item()) < 0.99


@pytest.mark.parametrize(
    "overrides",
    [
        {"lift_mode": "double_phase_stiefel", "macro_schedule": "3:1", "unitary_mode": "cayley", "pairing_mode": "even_odd", "readout_mode": "coupled_proto"},
        {"lift_mode": "kronecker", "num_phases": 16, "qubits_per_register": 2, "macro_schedule": "2:1", "unitary_mode": "stiefel", "pairing_mode": "born_butterfly", "readout_mode": "parseval_proto"},
        {"lift_mode": "double_phase_stiefel", "macro_schedule": "pure_conditioning", "readout_mode": "grouped_coincidence", "use_grad_checkpoint": True},
    ],
)
def test_model_modes_grad_flow_eval_parity_and_int8_phases(overrides: dict[str, Any]) -> None:
    torch.manual_seed(404)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _small_cfg(**overrides)
    model = build_qubit_ensemble_model(cfg).to(dev)

    idx = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 16), device=dev)
    idx[:, 7] = TEST_BOS_TOKEN_ID
    targets = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 16), device=dev)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        loss, aux = model.forward_loss(idx, targets)
    assert torch.isfinite(loss) and "readout_norm" in aux
    loss.backward()

    for name, p in model.named_parameters():
        if name == "readout.unigram_bias" or p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/non-finite grad for {name}"

    parts = classify_qubit_ensemble_parameters(model)
    all_assigned = [id(p) for grp in parts.values() for p in grp]
    assert len(all_assigned) == len(set(all_assigned)) == sum(1 for p in model.parameters() if p.requires_grad)
    muon_ids = {id(p) for p in parts["muon_complex_pairs"] + parts["muon_real_matrices"]}
    for name, p in model.named_parameters():
        if any(tok in name for tok in ("cayley_", "site_probe_", "bond_probe_", "readout_env_probe_")):
            assert id(p) not in muon_ids

    if parts["muon_complex_pairs"]:
        muon_opt = StiefelMuon([{"params": parts["muon_complex_pairs"], "is_complex_pair_group": True}], lr=1e-3, retract_every=1)
        muon_opt.step()
        muon_opt.zero_grad(set_to_none=True)

    with torch.no_grad():
        model.read_in.phase_table.phase_fp32.add_(5.0)
        if len(model.ve_banks) > 0:
            model.ve_banks[0].phase_table.phase_fp32.sub_(5.0)
    model.wrap_phases_()
    assert float(model.read_in.phase_table.phase_fp32.abs().max().item()) <= math.pi + 1e-6
    exported = model.export_int8_phases()
    assert "read_in" in exported and exported["read_in"].dtype == torch.int8
    if len(model.ve_banks) > 0:
        assert "ve_0" in exported and exported["ve_0"].dtype == torch.int8

    model.eval()
    model.prepare_eval_cache()
    with torch.no_grad():
        h_read = model.extract_readout_features(idx)
        nll_c, hits_c, tok_c = model.eval_chunked_logits_loss_top1(h_read, targets, eval_chunk_size=64)
        logits = model.readout.compute_explicit_logits(h_read, model.read_in.phase_table, model.read_in)
        ref_nll = float(torch.nn.functional.cross_entropy(logits.view(-1, cfg.valid_vocab_size), targets.view(-1), reduction="sum").item())
        ref_hits = float((logits.argmax(dim=-1) == targets).sum().item())
    assert abs(nll_c - ref_nll) < 0.05
    assert hits_c == ref_hits and tok_c == 32

    rep = evaluate_qubit_ensemble_rep64k(model, eval_pack=(idx.cpu(), targets.cpu()), batch_size=2, eval_vocab_chunk_size=64)
    sh0 = evaluate_qubit_ensemble_shard0_validation(model, val_tokens=torch.cat([idx[0], idx[1][:2]]).cpu(), max_eval_tokens=16, batch_size=1, seq_len=8, eval_vocab_chunk_size=64)
    assert math.isfinite(rep["val_ce"]) and math.isfinite(sh0["val_ce"])


def test_step0_zero_data_peek_and_4quadrant_auditor_q4_and_q1(monkeypatch: pytest.MonkeyPatch) -> None:
    real_open = builtins.open

    def _forbid_shard_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if ".bin" in str(file):
            raise AssertionError(f"Zero-data-peek violation: attempted to open {file}")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _forbid_shard_open)
    torch.manual_seed(505)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 8L (M=32, d_sub=4, chi=4) and 16L (M=32, d_sub=4, chi=4) -> Q4_HEALTHY_ENTANGLED
    for n_layers in (8, 16):
        cfg = QubitEnsembleModelConfig(
            vocab_size=TEST_VOCAB_SIZE, valid_vocab_size=TEST_VALID_VOCAB_SIZE, bos_token_id=TEST_BOS_TOKEN_ID,
            num_phases=64, num_registers=32, qubits_per_register=2, subspace_dim=4, bond_dim=4,
            num_attn_heads=8, num_layers=n_layers, macro_schedule="3:1", window_size=16, num_ve_banks=2,
            num_prototypes=32, rays_per_register=4,
        )
        model = QubitEnsembleEntangledGPT(cfg).to(dev)
        tokens = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 24), device=dev)
        tokens[:, 11] = TEST_BOS_TOKEN_ID
        tel = audit_model_entanglement_and_impurity(model, tokens, bos_token_id=TEST_BOS_TOKEN_ID, max_audit_tokens=12)
        assert tel.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED, f"{n_layers}L got {tel}"
        assert meets_winning_q4_acceptance(tel, subspace_dim=4, require_axis2=True), f"{n_layers}L failed acceptance: {tel}"

    # 8L (M=16, d_sub=16, chi=4) Kronecker arm -> Q4_HEALTHY_ENTANGLED
    cfg_16 = QubitEnsembleModelConfig(
        vocab_size=TEST_VOCAB_SIZE, valid_vocab_size=TEST_VALID_VOCAB_SIZE, bos_token_id=TEST_BOS_TOKEN_ID,
        num_phases=64, num_registers=16, qubits_per_register=4, subspace_dim=16, bond_dim=4,
        num_attn_heads=16, num_layers=8, macro_schedule="3:1", lift_mode="kronecker", window_size=16,
        num_ve_banks=2, num_prototypes=32, rays_per_register=4,
    )
    model_16 = QubitEnsembleEntangledGPT(cfg_16).to(dev)
    tokens_16 = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 32), device=dev)
    tel_16 = audit_model_entanglement_and_impurity(model_16, tokens_16, bos_token_id=TEST_BOS_TOKEN_ID, max_audit_tokens=16)
    assert tel_16.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED, f"16x16 got {tel_16}"
    assert meets_winning_q4_acceptance(tel_16, subspace_dim=16, require_axis2=True), f"16x16 failed acceptance: {tel_16}"

    # 8L pure_conditioning -> Q1_FACTORIZED_PURE (chi_eff == 1.0, shared_frac == 0.0)
    cfg_ctrl = QubitEnsembleModelConfig(
        vocab_size=TEST_VOCAB_SIZE, valid_vocab_size=TEST_VALID_VOCAB_SIZE, bos_token_id=TEST_BOS_TOKEN_ID,
        num_phases=64, num_registers=32, qubits_per_register=2, subspace_dim=4, bond_dim=4,
        num_attn_heads=8, num_layers=8, macro_schedule="pure_conditioning", window_size=16, num_ve_banks=2,
        num_prototypes=32, rays_per_register=4,
    )
    model_ctrl = QubitEnsembleEntangledGPT(cfg_ctrl).to(dev)
    tel_ctrl = audit_model_entanglement_and_impurity(model_ctrl, tokens, bos_token_id=TEST_BOS_TOKEN_ID, max_audit_tokens=12)
    assert tel_ctrl.quadrant == QUADRANT_Q1_FACTORIZED_PURE
    assert abs(tel_ctrl.tebd_chi_eff - 1.0) < 1e-6
    assert abs(tel_ctrl.shared_entropy_fraction) < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for 24L bf16 gradient flow test")
def test_24l_bounded_backward_gradient_flow_and_q4_audit() -> None:
    """Verify Tikhonov normal-space STE bounds 24L L0/L23 gradient ratio < 20 and preserves Q4."""
    torch.manual_seed(606)
    dev = torch.device("cuda")
    cfg = QubitEnsembleModelConfig(
        num_layers=24,
        macro_schedule="3:1",
        lift_mode="double_phase_stiefel",
        readout_mode="coupled_proto",
        unitary_mode="cayley",
        window_size=256,
        use_grad_checkpoint=True,
    )
    model = build_qubit_ensemble_model(cfg).to(dev)
    idx = torch.randint(0, cfg.valid_vocab_size - 1, (1, 256), device=dev, dtype=torch.long)
    idx[:, 0] = cfg.bos_token_id
    targets = torch.randint(0, cfg.valid_vocab_size - 1, (1, 256), device=dev, dtype=torch.long)

    tel = audit_model_entanglement_and_impurity(model, idx, bos_token_id=cfg.bos_token_id, max_audit_tokens=32)
    assert tel.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED, f"24L got {tel}"
    assert meets_winning_q4_acceptance(tel, subspace_dim=cfg.subspace_dim, require_axis2=True), f"24L failed Q4: {tel}"

    model.train()
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = model.forward_loss(idx, targets)
    assert torch.isfinite(loss)
    loss.backward()

    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"

    l0_grad_l2 = math.sqrt(
        sum(float(p.grad.detach().float().square().sum().item()) for p in model.blocks[0].parameters() if p.grad is not None)
    )
    l23_grad_l2 = math.sqrt(
        sum(float(p.grad.detach().float().square().sum().item()) for p in model.blocks[-1].parameters() if p.grad is not None)
    )
    readout_grad_l2 = math.sqrt(
        sum(float(p.grad.detach().float().square().sum().item()) for p in model.readout.parameters() if p.grad is not None)
    )
    total_preclip_grad_norm = math.sqrt(
        sum(float(p.grad.detach().float().square().sum().item()) for p in model.parameters() if p.grad is not None)
    )
    assert l0_grad_l2 > 0.0 and l23_grad_l2 > 0.0 and readout_grad_l2 > 0.0
    assert (l0_grad_l2 / l23_grad_l2) < 20.0, f"Exploding/imbalanced L0/L23 ratio: {l0_grad_l2 / l23_grad_l2:.3f}"
    assert total_preclip_grad_norm < 500.0, f"Preclip norm too large: {total_preclip_grad_norm:.3f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel check")
def test_triton_vac_floor_1d_scalar_with_multihead_backward_cuda() -> None:
    """Verify Triton backward handles 1D `(1,)` broadcast `vac_floor` when `H > 1`."""
    torch.manual_seed(707)
    dev = torch.device("cuda")
    bsz, heads, seq_t, d_h = 2, 4, 64, 16
    qr, qi, kr, ki, vr, vi = _make_unit_qkv(bsz, heads, seq_t, d_h, dev, torch.float32)
    vac = torch.tensor([0.03], device=dev, dtype=torch.float32, requires_grad=True)
    cfg = BornDocSWAttnConfig(window_size=32, eps=1.0e-6, normalize_out=False)

    tri_r, tri_i = flash_causal_pboson_doc_sw_attn_triton((qr, qi), (kr, ki), (vr, vi), vac_floor=vac, cfg=cfg)
    g_r, g_i = torch.randn_like(tri_r), torch.randn_like(tri_i)
    (tri_r * g_r + tri_i * g_i).sum().backward()
    assert vac.grad is not None and vac.grad.shape == (1,) and torch.isfinite(vac.grad).all()
    tri_gvac = vac.grad.detach().clone()

    for t in (qr, qi, kr, ki, vr, vi, vac):
        t.grad = None
    eag_r, eag_i = _eager_causal_pboson_doc_sw_attn((qr, qi), (kr, ki), (vr, vi), vac_floor=vac, cfg=cfg)
    (eag_r * g_r + eag_i * g_i).sum().backward()
    assert vac.grad is not None and vac.grad.shape == (1,)
    assert float((tri_gvac - vac.grad).abs().max().item()) < 5.0e-3
    assert float(tri_gvac.abs().item()) > 1.0e-4


def test_wrap_phases_invalidates_eval_cache() -> None:
    """Verify `QubitEnsembleEntangledGPT.wrap_phases_()` invalidates `_eval_cache_valid` and keeps eval parity."""
    torch.manual_seed(808)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _small_cfg(readout_mode="coupled_proto", lift_mode="double_phase_stiefel")
    model = build_qubit_ensemble_model(cfg).to(dev)
    model.eval()
    model.prepare_eval_cache()
    assert getattr(model.readout.strategy, "_eval_cache_valid", False) is True

    with torch.no_grad():
        model.read_in.phase_table.phase_fp32.add_(0.5)
    model.wrap_phases_()
    assert getattr(model.readout.strategy, "_eval_cache_valid", True) is False

    idx = torch.randint(0, cfg.valid_vocab_size - 1, (2, 16), device=dev)
    targets = torch.randint(0, cfg.valid_vocab_size - 1, (2, 16), device=dev)
    with torch.no_grad():
        h_read = model.extract_readout_features(idx)
        nll_sum, _, tok_cnt = model.eval_chunked_logits_loss_top1(h_read, targets, eval_chunk_size=64)
        fwd_loss, _ = model.forward_loss(idx, targets)
    assert abs(float(fwd_loss.item()) - (nll_sum / float(tok_cnt))) < 0.02


def test_coherent_skip_eta_floor_prevents_q1_collapse_when_eta_raw_zero() -> None:
    """Verify `QuantumCoherentBlock` keeps `eta >= COHERENT_SKIP_ETA_FLOOR` and `Q4` even when `eta_raw == 0.0`."""
    torch.manual_seed(909)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for num_layers in (8, 12, 16, 24):
        blk = QuantumCoherentBlock(_small_cfg(num_layers=num_layers), layer_idx=0).to(dev)
        assert blk.eta_max > COHERENT_SKIP_ETA_FLOOR
        with torch.no_grad():
            blk.eta_raw.zero_()
        eta_zero = float(blk.effective_skip_eta().item())
        assert eta_zero >= COHERENT_SKIP_ETA_FLOOR - 1.0e-6
        assert abs(eta_zero - COHERENT_SKIP_ETA_FLOOR) < 1.0e-6

    cfg = QubitEnsembleModelConfig(
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        bos_token_id=TEST_BOS_TOKEN_ID,
        num_phases=64,
        num_registers=32,
        qubits_per_register=2,
        subspace_dim=4,
        bond_dim=4,
        num_attn_heads=8,
        num_layers=8,
        macro_schedule="3:1",
        window_size=16,
        num_ve_banks=2,
        num_prototypes=32,
        rays_per_register=4,
    )
    model = QubitEnsembleEntangledGPT(cfg).to(dev)
    with torch.no_grad():
        for blk in model.blocks:
            if isinstance(blk, QuantumCoherentBlock):
                blk.eta_raw.zero_()
                assert float(blk.effective_skip_eta().item()) >= COHERENT_SKIP_ETA_FLOOR - 1.0e-6

    tokens = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 24), device=dev)
    tokens[:, 11] = TEST_BOS_TOKEN_ID
    tel = audit_model_entanglement_and_impurity(model, tokens, bos_token_id=TEST_BOS_TOKEN_ID, max_audit_tokens=12)
    assert tel.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED, f"eta_raw=0 collapsed out of Q4: {tel}"
    assert meets_winning_q4_acceptance(tel, subspace_dim=4, require_axis2=True), f"eta_raw=0 failed Q4 acceptance: {tel}"


@pytest.mark.parametrize("subspace_dim,num_registers,qubits_per_reg,heads", [(8, 8, 3, 2), (16, 8, 4, 2)])
def test_coherent_block_tebd_no_pair_ckpt_and_chunk8_when_no_grad_ckpt(
    subspace_dim: int, num_registers: int, qubits_per_reg: int, heads: int
) -> None:
    """Verify `QuantumCoherentBlock` passes `pair_checkpoint=False` and `TEBD_NO_CKPT_LARGE_SUBSPACE_CHUNK_SIZE` (`12`) for `d_sub >= 8`."""
    from qdlblocks.models.qubit_ensemble_entangled_gpt import TEBD_NO_CKPT_LARGE_SUBSPACE_CHUNK_SIZE

    cfg_fast = _small_cfg(
        use_grad_checkpoint=False,
        subspace_dim=subspace_dim,
        num_registers=num_registers,
        qubits_per_register=qubits_per_reg,
        num_attn_heads=heads,
    )
    blk_fast = QuantumCoherentBlock(cfg_fast, layer_idx=0)
    assert blk_fast.tebd.pair_checkpoint is False
    assert blk_fast.tebd.pair_chunk_size == TEBD_NO_CKPT_LARGE_SUBSPACE_CHUNK_SIZE

    cfg_ckpt = _small_cfg(
        use_grad_checkpoint=True,
        subspace_dim=subspace_dim,
        num_registers=num_registers,
        qubits_per_register=qubits_per_reg,
        num_attn_heads=heads,
    )
    blk_ckpt = QuantumCoherentBlock(cfg_ckpt, layer_idx=0)
    assert blk_ckpt.tebd.pair_checkpoint is False
    assert blk_ckpt.tebd.pair_chunk_size == TEBD_NO_CKPT_LARGE_SUBSPACE_CHUNK_SIZE


def test_batch3_channel_mlp_stiefel_muon_routing_and_cli_parity() -> None:
    """Verify RationalGatedChannelMLP zero forbidden ops/complex64, Euclidean StiefelMuon routing, CLI flags, and eval parity."""
    from qdlblocks.benchmarks.qubit_ensemble_runner import (
        QubitEnsembleOptConfig,
        build_qubit_ensemble_optimizers,
        partition_qubit_ensemble_parameters,
    )
    from qdlblocks.layers.qubit_channel_and_copy import RationalGatedChannelMLP
    from scripts.run_qubit_ensemble_ablation import build_arg_parser, resolve_model_cfg_from_args

    torch.manual_seed(1123)
    mlp = RationalGatedChannelMLP(complex_dim=32)
    psi_re = torch.randn(2, 6, 8, 4, dtype=torch.float32)
    psi_im = torch.randn(2, 6, 8, 4, dtype=torch.float32)
    mps = from_product_registers(psi_re, psi_im, bond_dim=2)
    probes_re = torch.randn(8, 4, dtype=torch.float32)
    probes_im = torch.randn(8, 4, dtype=torch.float32)

    with _StrictM3QuantumGuard() as guard:
        out_re, out_im = mlp(mps.sites_re, mps.sites_im, probes_re, probes_im)
        loss = sum(r.square().sum() + i.square().sum() for r, i in zip(out_re, out_im))
        loss.backward()
    assert guard.forbidden_hits() == {}
    assert guard.complex_ops == []
    for sr_in, si_in, sr_out, si_out in zip(mps.sites_re, mps.sites_im, out_re, out_im):
        n_in = (sr_in.square() + si_in.square()).sum(dim=(-3, -2, -1))
        n_out = (sr_out.square() + si_out.square()).sum(dim=(-3, -2, -1))
        assert float((n_in - n_out).abs().max().item()) < 1.0e-5

    # CLI flags wiring
    args = build_arg_parser().parse_args(
        ["--variant", "baseline_kronecker_3_1", "--use-channel-mlp", "--use-copy-gate", "--num-layers", "4"]
    )
    cli_cfg = resolve_model_cfg_from_args(args)
    assert cli_cfg.use_channel_mlp is True and cli_cfg.use_copy_gate is True

    # Full model with both Batch 3 upgrades + Euclidean StiefelMuon routing
    cfg = _small_cfg(
        num_layers=4,
        macro_schedule="1:1",
        lift_mode="kronecker",
        num_phases=16,
        qubits_per_register=2,
        readout_mode="coupled_proto",
        use_channel_mlp=True,
        use_copy_gate=True,
    )
    model = build_qubit_ensemble_model(cfg)
    part = partition_qubit_ensemble_parameters(model)
    assert len(part.muon_real_euclidean) == 4 * 3
    mlp_weight_ids = {
        id(p) for m in model.channel_mlps for p in (m.w_val.weight, m.w_gate.weight, m.w_up.weight)
    }
    assert mlp_weight_ids == {id(p) for p in part.muon_real_euclidean}
    assert mlp_weight_ids.isdisjoint({id(p) for p in part.adamw_scalar_gates})
    assert id(model.readout.copy_gate.copy_gate_proj.weight) in {id(p) for p in part.adamw_scalar_gates}  # type: ignore[union-attr]

    bundle = build_qubit_ensemble_optimizers(model, opt_cfg=QubitEnsembleOptConfig(muon_lr=0.032))
    assert bundle.muon_opt is not None
    euclid_groups = [g for g in bundle.muon_opt.param_groups if float(g["stiefel_penalty"]) == 0.0]
    assert len(euclid_groups) == 1
    assert float(euclid_groups[0]["lr"]) == pytest.approx(0.032)
    assert float(euclid_groups[0]["weight_decay"]) == pytest.approx(0.01)

    idx = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 12))
    idx[:, 5] = TEST_BOS_TOKEN_ID
    targets = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 12))
    loss_tr, _ = model.forward_loss(idx, targets)
    loss_tr.backward()
    bundle.muon_opt.step()
    if bundle.adam_opt is not None:
        bundle.adam_opt.step()
    model.wrap_phases_()

    model.eval()
    model.prepare_eval_cache()
    with torch.no_grad():
        h_read = model.extract_readout_features(idx)
        nll_c, _, tok_c = model.eval_chunked_logits_loss_top1(h_read, targets, eval_chunk_size=64)
        fwd_eval, _ = model.forward_loss(idx, targets)
    assert abs((nll_c / float(tok_c)) - float(fwd_eval.item())) < 0.02


@pytest.mark.parametrize("num_layers", [8, 10])
def test_batch3_24x16_chi2_kron_1_1_even_odd_q4_healthy_cpu(num_layers: int) -> None:
    """Verify 8L & 10L 24x16 chi=2 kronecker 1:1 even_odd (ChannelMLP+CopyGate) pass Q4_HEALTHY_ENTANGLED on CPU."""
    torch.manual_seed(1124 + num_layers)
    cfg = QubitEnsembleModelConfig(
        vocab_size=TEST_VOCAB_SIZE,
        valid_vocab_size=TEST_VALID_VOCAB_SIZE,
        bos_token_id=TEST_BOS_TOKEN_ID,
        num_phases=96,
        num_registers=24,
        qubits_per_register=4,
        subspace_dim=16,
        bond_dim=2,
        num_attn_heads=12,
        num_layers=num_layers,
        macro_schedule="1:1",
        lift_mode="kronecker",
        pairing_mode="even_odd",
        readout_mode="coupled_proto",
        window_size=16,
        num_ve_banks=num_layers // 2,
        num_prototypes=32,
        rays_per_register=16,
        use_channel_mlp=True,
        use_copy_gate=True,
    )
    model = build_qubit_ensemble_model(cfg)
    tokens = torch.randint(0, TEST_VALID_VOCAB_SIZE, (2, 64), dtype=torch.long)
    tokens[:, 31] = TEST_BOS_TOKEN_ID
    tel = audit_model_entanglement_and_impurity(model, tokens, bos_token_id=TEST_BOS_TOKEN_ID, max_audit_tokens=16)
    assert tel.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED, f"{num_layers}L 24x16 got {tel}"
    assert meets_winning_q4_acceptance(tel, subspace_dim=16, require_axis2=True), f"{num_layers}L 24x16 failed Q4: {tel}"
    assert tel.axis2_noncommutativity > 0.05, f"{num_layers}L 24x16 axis2_nc={tel.axis2_noncommutativity:.4f} <= 0.05"
    assert 0.1 < tel.marginal_purity_mean < 0.90, f"{num_layers}L 24x16 purity={tel.marginal_purity_mean:.4f}"



