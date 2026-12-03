"""CPU Unit, Parity, Gradcheck, Op-Purity, Rule-9, & Fullgraph Compile Tests (`Wave 102` / `M1`)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from qdlblocks.benchmarks.autograd_efficiency_auditor import (
    OpCountingDispatchMode,
    StrictQuantumDispatchMode,
)
from qdlblocks.kernels import TpuBornAttnConfig, tpu_flash_born_attention
from qdlblocks.kernels.qubit_born_doc_attn_triton import (
    BornDocSWAttnConfig,
    _eager_causal_pboson_doc_sw_attn,
)
from qdlblocks.models import wave102_torchtpu_bench_helpers as helpers
from qdlblocks.models.wave102_torchtpu_bench_helpers import (
    Wave102TorchTPUConfig,
    Wave102TorchTPUWave101Model,
    build_wave102_torchtpu_optimizers,
)
from qdlblocks.optim.wave96_optimizers import Wave96OptConfig, wrap_wave96_phases_
from scripts.custom_autograd_efficiency_linter import lint_autograd_source

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
FP32_PARITY_ATOL: float = 1.0e-4
BF16_PARITY_ATOL: float = 2.0e-2
MODEL_LOSS_PARITY_ATOL: float = 1.0e-5
MODEL_GRAD_PARITY_ATOL: float = 1.0e-4
MAX_BWD_TO_FWD_BMM_RATIO: float = 3.05
MAX_BWD_TO_FWD_POW_RATIO: float = 1.05
MAX_BWD_TO_FWD_FLOPS_RATIO: float = 3.50
CLAMPED_DENOM_PARITY_ATOL: float = 1.0e-12
DEFAULT_VAC_EPS: float = 1.0e-6
DEFAULT_VAC_INIT: float = 0.05


def _make_sample_qkv(
    bsz: int,
    n_heads: int,
    seq_t: int,
    head_dim: int,
    dtype: torch.dtype,
    seed: int = 123,
) -> tuple[Tensor, ...]:
    """Create complex-unit-normalized Q/K and random V split-(re, im) tensors with `requires_grad=True`."""
    gen = torch.Generator().manual_seed(seed)
    shape = (bsz, n_heads, seq_t, head_dim)
    q_re = torch.randn(shape, generator=gen, dtype=torch.float32)
    q_im = torch.randn(shape, generator=gen, dtype=torch.float32)
    q_inv = torch.rsqrt((q_re * q_re + q_im * q_im).sum(dim=-1, keepdim=True) + DEFAULT_VAC_EPS)
    q_re = (q_re * q_inv).to(dtype).detach().requires_grad_(True)
    q_im = (q_im * q_inv).to(dtype).detach().requires_grad_(True)

    k_re = torch.randn(shape, generator=gen, dtype=torch.float32)
    k_im = torch.randn(shape, generator=gen, dtype=torch.float32)
    k_inv = torch.rsqrt((k_re * k_re + k_im * k_im).sum(dim=-1, keepdim=True) + DEFAULT_VAC_EPS)
    k_re = (k_re * k_inv).to(dtype).detach().requires_grad_(True)
    k_im = (k_im * k_inv).to(dtype).detach().requires_grad_(True)

    v_re = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5).to(dtype).detach().requires_grad_(True)
    v_im = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5).to(dtype).detach().requires_grad_(True)
    return q_re, q_im, k_re, k_im, v_re, v_im


def _make_doc_ids(bsz: int, seq_t: int, has_docs: bool) -> Tensor | None:
    """Create deterministic multi-document `<BOS>` boundary ids `(B, T)` or None."""
    if not has_docs:
        return None
    doc_ids = torch.zeros((bsz, seq_t), dtype=torch.int64)
    if seq_t >= 3:
        doc_ids[:, seq_t // 3 :] = 1
    if seq_t >= 6 and bsz >= 2:
        doc_ids[1, (2 * seq_t) // 3 :] = 2
    return doc_ids


def _make_vac_floor(n_heads: int, vac_mode: str, dtype: torch.dtype) -> Tensor | None:
    """Create None, scalar `()`, or per-head `(H,)` differentiable `vac_floor`."""
    if vac_mode == "none":
        return None
    if vac_mode == "scalar":
        return torch.tensor(DEFAULT_VAC_INIT, dtype=dtype, requires_grad=True)
    if vac_mode == "per_head":
        vals = torch.linspace(0.02, 0.08, steps=n_heads, dtype=dtype)
        return vals.detach().requires_grad_(True)
    raise ValueError(f"Unknown vac_mode={vac_mode}")


def _clone_leaf(ten: Tensor | None) -> Tensor | None:
    """Detach and re-enable grad for an independent reference pass."""
    if ten is None:
        return None
    return ten.detach().clone().requires_grad_(ten.requires_grad)


def _assert_fwd_bwd_parity(
    dtype: torch.dtype,
    seq_t: int,
    window_size: int,
    has_docs: bool,
    vac_mode: str,
    block_q: int,
) -> None:
    """Assert forward and backward parity against `_eager_causal_pboson_doc_sw_attn` and `tpu_pure_born_attn`."""
    bsz, n_heads, head_dim = 2, 4, 16
    tol = FP32_PARITY_ATOL if dtype == torch.float32 else BF16_PARITY_ATOL
    q_re, q_im, k_re, k_im, v_re, v_im = _make_sample_qkv(bsz, n_heads, seq_t, head_dim, dtype, seed=17 + seq_t)
    doc_ids = _make_doc_ids(bsz, seq_t, has_docs)
    vac = _make_vac_floor(n_heads, vac_mode, torch.float32)

    g_scale = 0.25 if dtype == torch.float32 else (0.25 / float(seq_t))
    g_re = torch.randn((bsz, n_heads, seq_t, head_dim), dtype=dtype) * g_scale
    g_im = torch.randn((bsz, n_heads, seq_t, head_dim), dtype=dtype) * g_scale

    cfg = TpuBornAttnConfig(window_size=window_size, vac_eps=DEFAULT_VAC_EPS, block_q=block_q, block_k=block_q, use_pallas=False)
    out_re, out_im = tpu_flash_born_attention(
        q_re, q_im, k_re, k_im, v_re, v_im, cfg, aux_tensors=(doc_ids, vac)
    )
    loss_flash = (out_re.float() * g_re.float() + out_im.float() * g_im.float()).sum()
    loss_flash.backward()

    # Reference 1: _eager_causal_pboson_doc_sw_attn
    rq_re, rq_im = _clone_leaf(q_re), _clone_leaf(q_im)
    rk_re, rk_im = _clone_leaf(k_re), _clone_leaf(k_im)
    rv_re, rv_im = _clone_leaf(v_re), _clone_leaf(v_im)
    r_vac = _clone_leaf(vac)
    assert rq_re is not None and rq_im is not None and rk_re is not None and rk_im is not None
    assert rv_re is not None and rv_im is not None
    ref_cfg = BornDocSWAttnConfig(
        window_size=window_size, eps=DEFAULT_VAC_EPS, normalize_out=False, query_chunk_size=block_q
    )
    ref_re, ref_im = _eager_causal_pboson_doc_sw_attn(
        (rq_re, rq_im), (rk_re, rk_im), (rv_re, rv_im), doc_ids=doc_ids, vac_floor=r_vac, cfg=ref_cfg
    )
    loss_ref = (ref_re.float() * g_re.float() + ref_im.float() * g_im.float()).sum()
    loss_ref.backward()

    assert (out_re - ref_re).abs().max().item() < tol
    assert (out_im - ref_im).abs().max().item() < tol
    for name, a_t, b_t in (
        ("dq_re", q_re.grad, rq_re.grad),
        ("dq_im", q_im.grad, rq_im.grad),
        ("dk_re", k_re.grad, rk_re.grad),
        ("dk_im", k_im.grad, rk_im.grad),
        ("dv_re", v_re.grad, rv_re.grad),
        ("dv_im", v_im.grad, rv_im.grad),
    ):
        assert a_t is not None and b_t is not None, f"Missing grad {name}"
        diff = (a_t - b_t).abs().max().item()
        assert diff < tol, f"{name} mismatch vs eager ref ({dtype}, T={seq_t}, W={window_size}): {diff} >= {tol}"
    if vac is not None and r_vac is not None:
        assert vac.grad is not None and r_vac.grad is not None
        vac_diff = (vac.grad - r_vac.grad).abs().max().item()
        assert vac_diff < tol, f"d_vac mismatch ({dtype}, T={seq_t}, W={window_size}): {vac_diff} >= {tol}"

    # Reference 2: wave102_torchtpu_bench_helpers.tpu_pure_born_attn
    pq_re, pq_im = _clone_leaf(q_re), _clone_leaf(q_im)
    pk_re, pk_im = _clone_leaf(k_re), _clone_leaf(k_im)
    pv_re, pv_im = _clone_leaf(v_re), _clone_leaf(v_im)
    p_vac = _clone_leaf(vac)
    assert pq_re is not None and pq_im is not None and pk_re is not None and pk_im is not None
    assert pv_re is not None and pv_im is not None
    pure_re, pure_im = helpers.tpu_pure_born_attn(
        (pq_re, pq_im),
        (pk_re, pk_im),
        (pv_re, pv_im),
        doc_ids=doc_ids,
        vac_floor=p_vac,
        attn_params=(window_size, block_q, DEFAULT_VAC_EPS),
    )
    loss_pure = (pure_re.float() * g_re.float() + pure_im.float() * g_im.float()).sum()
    loss_pure.backward()
    assert (out_re - pure_re).abs().max().item() < tol
    assert (out_im - pure_im).abs().max().item() < tol
    assert (q_re.grad - pq_re.grad).abs().max().item() < tol  # type: ignore[operator]
    assert (k_re.grad - pk_re.grad).abs().max().item() < tol  # type: ignore[operator]
    assert (v_re.grad - pv_re.grad).abs().max().item() < tol  # type: ignore[operator]


def test_tpu_flash_born_fwd_bwd_parity_global_and_windowed() -> None:
    """Verify FP32 (`< 1e-4`) & BF16 (`< 2e-2`) fwd/bwd parity across W={0,24}, T={53,64}, docs, & vac_floor."""
    cases = (
        (torch.float32, 53, 0, False, "none", 16),
        (torch.float32, 53, 24, True, "scalar", 16),
        (torch.float32, 64, 24, True, "per_head", 32),
        (torch.bfloat16, 53, 0, True, "per_head", 16),
        (torch.bfloat16, 64, 24, True, "per_head", 32),
        (torch.bfloat16, 64, 0, False, "none", 128),
    )
    for dtype, seq_t, win, has_docs, vac_mode, blk in cases:
        _assert_fwd_bwd_parity(dtype, seq_t, win, has_docs, vac_mode, blk)


def test_tpu_flash_born_float64_gradcheck() -> None:
    """Verify exact analytical backward gradients in `float64` via `torch.autograd.gradcheck`."""
    torch.manual_seed(2026)
    bsz, n_heads, seq_t, head_dim = 1, 2, 11, 4
    q_re, q_im, k_re, k_im, v_re, v_im = _make_sample_qkv(bsz, n_heads, seq_t, head_dim, torch.float64, seed=91)
    doc_ids = _make_doc_ids(bsz, seq_t, True)
    vac_floor = _make_vac_floor(n_heads, "per_head", torch.float64)
    assert vac_floor is not None

    for win in (0, 5):
        cfg = TpuBornAttnConfig(window_size=win, vac_eps=DEFAULT_VAC_EPS, block_q=4, block_k=4, use_pallas=False)

        def fn(qr: Tensor, qi: Tensor, kr: Tensor, ki: Tensor, vr: Tensor, vi: Tensor, vf: Tensor) -> tuple[Tensor, Tensor]:
            return tpu_flash_born_attention(qr, qi, kr, ki, vr, vi, cfg, aux_tensors=(doc_ids, vf))

        ok = torch.autograd.gradcheck(
            fn,
            (q_re, q_im, k_re, k_im, v_re, v_im, vac_floor),
            eps=1.0e-6,
            atol=1.0e-4,
            rtol=1.0e-3,
        )
        assert ok, f"float64 gradcheck failed for window_size={win}"


def test_tpu_flash_born_op_purity_and_rule9_efficiency() -> None:
    """Verify `0` forbidden ops, `0` `complex64`, single-pass `bwd_bmm/fwd_bmm <= 3.05`, & Rule-9 AST lint."""
    bsz, n_heads, seq_t, head_dim = 2, 4, 64, 16
    q_re, q_im, k_re, k_im, v_re, v_im = _make_sample_qkv(bsz, n_heads, seq_t, head_dim, torch.bfloat16, seed=7)
    doc_ids = _make_doc_ids(bsz, seq_t, True)
    vac_floor = _make_vac_floor(n_heads, "per_head", torch.float32)
    cfg = TpuBornAttnConfig(window_size=24, vac_eps=DEFAULT_VAC_EPS, block_q=16, block_k=16, use_pallas=False)

    with StrictQuantumDispatchMode() as strict_fwd:
        o_re, o_im = tpu_flash_born_attention(q_re, q_im, k_re, k_im, v_re, v_im, cfg, aux_tensors=(doc_ids, vac_floor))
        loss = (o_re.float().square() + o_im.float().square()).sum()
    with StrictQuantumDispatchMode() as strict_bwd:
        loss.backward()

    assert strict_fwd.forbidden_hits() == {}, f"Forbidden fwd ops: {strict_fwd.forbidden_hits()}"
    assert strict_bwd.forbidden_hits() == {}, f"Forbidden bwd ops: {strict_bwd.forbidden_hits()}"
    assert not strict_fwd.complex_alloc_ops and not strict_bwd.complex_alloc_ops

    # Measure Rule-9 op efficiency via OpCountingDispatchMode and FlopCounterMode
    q2_re, q2_im, k2_re, k2_im, v2_re, v2_im = _make_sample_qkv(bsz, n_heads, seq_t, head_dim, torch.bfloat16, seed=8)
    vac2 = _make_vac_floor(n_heads, "per_head", torch.float32)
    g2_re = torch.randn((bsz, n_heads, seq_t, head_dim), dtype=torch.float32)
    g2_im = torch.randn((bsz, n_heads, seq_t, head_dim), dtype=torch.float32)
    with OpCountingDispatchMode() as op_fwd:
        f_re, f_im = tpu_flash_born_attention(q2_re, q2_im, k2_re, k2_im, v2_re, v2_im, cfg, aux_tensors=(doc_ids, vac2))
    loss2 = (f_re.float() * g2_re + f_im.float() * g2_im).sum()
    with OpCountingDispatchMode() as op_bwd:
        loss2.backward()

    fwd_bmm = max(1, op_fwd.op_counts.get("aten.bmm", 0) + op_fwd.op_counts.get("aten.mm", 0))
    bwd_bmm = op_bwd.op_counts.get("aten.bmm", 0) + op_bwd.op_counts.get("aten.mm", 0)
    assert bwd_bmm / fwd_bmm <= MAX_BWD_TO_FWD_BMM_RATIO, f"bwd/fwd bmm ratio {bwd_bmm}/{fwd_bmm} > {MAX_BWD_TO_FWD_BMM_RATIO}"
    fwd_pow = max(1, op_fwd.op_counts.get("aten.pow", 0))
    bwd_pow = op_bwd.op_counts.get("aten.pow", 0)
    assert bwd_pow / fwd_pow <= MAX_BWD_TO_FWD_POW_RATIO

    q3_re, q3_im, k3_re, k3_im, v3_re, v3_im = _make_sample_qkv(bsz, n_heads, seq_t, head_dim, torch.float32, seed=9)
    with FlopCounterMode(display=False) as fc_fwd:
        c_re, c_im = tpu_flash_born_attention(q3_re, q3_im, k3_re, k3_im, v3_re, v3_im, cfg, aux_tensors=(doc_ids, None))
    loss3 = (c_re.square() + c_im.square()).sum()
    with FlopCounterMode(display=False) as fc_bwd:
        loss3.backward()
    fwd_flops = max(1, fc_fwd.get_total_flops())
    bwd_flops = fc_bwd.get_total_flops()
    assert bwd_flops > 0
    assert bwd_flops / fwd_flops <= MAX_BWD_TO_FWD_FLOPS_RATIO, (
        f"bwd/fwd flops ratio {bwd_flops}/{fwd_flops} = {bwd_flops / fwd_flops:.3f} > {MAX_BWD_TO_FWD_FLOPS_RATIO}"
    )

    kernel_path = Path(__file__).resolve().parents[1] / "src" / "qdlblocks" / "kernels" / "tpu_pallas_born_attn.py"
    audits, violations = lint_autograd_source(kernel_path.read_text(encoding="utf-8"), file_path=str(kernel_path), is_polynomial_born=True)
    assert len(audits) == 1 and audits[0].saved_tensor_count <= 10
    assert violations == [], f"Autograd efficiency violations: {violations}"


def test_tpu_flash_born_fullgraph_compile_and_doc_isolation() -> None:
    """Verify `torch.compile(aot_eager, fullgraph=True)` BF16 autocast and exact causal/doc/window isolation."""
    bsz, n_heads, seq_t, head_dim = 2, 4, 48, 16
    cfg = TpuBornAttnConfig(window_size=12, vac_eps=DEFAULT_VAC_EPS, block_q=16, block_k=16, use_pallas=False)
    doc_ids = torch.zeros((bsz, seq_t), dtype=torch.int64)
    doc_ids[:, 24:] = 1

    def run_fn(qr: Tensor, qi: Tensor, kr: Tensor, ki: Tensor, vr: Tensor, vi: Tensor, vf: Tensor) -> tuple[Tensor, Tensor]:
        return tpu_flash_born_attention(qr, qi, kr, ki, vr, vi, cfg, aux_tensors=(doc_ids, vf))

    compiled = torch.compile(run_fn, backend="aot_eager", fullgraph=True, dynamic=False)
    q_re, q_im, k_re, k_im, v_re, v_im = _make_sample_qkv(bsz, n_heads, seq_t, head_dim, torch.float32, seed=33)
    vac = _make_vac_floor(n_heads, "per_head", torch.float32)
    assert vac is not None

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        o_re, o_im = compiled(q_re, q_im, k_re, k_im, v_re, v_im, vac)
        assert o_re.dtype == torch.bfloat16 and o_im.dtype == torch.bfloat16
        assert o_re.is_contiguous() and o_im.is_contiguous()
        loss = (o_re.float().square() + o_im.float().square()).sum()
    loss.backward()
    assert torch.isfinite(loss.detach()) and q_re.grad is not None and torch.isfinite(q_re.grad).all()

    # Exact isolation: perturbing doc 1 (>= 24) must have 0.0 effect on doc 0 (< 24);
    # perturbing k/v at pos 0 must have 0.0 effect on queries >= 12 (window_size=12)
    with torch.no_grad():
        base_re, base_im = tpu_flash_born_attention(q_re, q_im, k_re, k_im, v_re, v_im, cfg, aux_tensors=(doc_ids, vac))
        k_pert, v_pert = k_re.clone(), v_re.clone()
        k_pert[:, :, 24:, :] = k_pert[:, :, 24:, :] * 3.0 + 1.5
        v_pert[:, :, 24:, :] = v_pert[:, :, 24:, :] - 2.0
        p1_re, p1_im = tpu_flash_born_attention(q_re, q_im, k_pert, k_im, v_pert, v_im, cfg, aux_tensors=(doc_ids, vac))
        assert (base_re[:, :, :24, :] - p1_re[:, :, :24, :]).abs().max().item() == 0.0
        assert (base_im[:, :, :24, :] - p1_im[:, :, :24, :]).abs().max().item() == 0.0

        k_pert2, v_pert2 = k_re.clone(), v_re.clone()
        k_pert2[:, :, :4, :] = -k_pert2[:, :, :4, :] * 2.0
        v_pert2[:, :, :4, :] = v_pert2[:, :, :4, :] + 5.0
        p2_re, p2_im = tpu_flash_born_attention(q_re, q_im, k_pert2, k_im, v_pert2, v_im, cfg, aux_tensors=(doc_ids, vac))
        assert (base_re[:, :, 16:, :] - p2_re[:, :, 16:, :]).abs().max().item() == 0.0
        assert (base_im[:, :, 16:, :] - p2_im[:, :, 16:, :]).abs().max().item() == 0.0


def test_wave102_model_monkeypatch_parity_and_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `Wave102TorchTPUWave101Model` (`4L x d_c=64`) parity & optimizer step under monkeypatch."""
    torch.manual_seed(55)
    cfg = Wave102TorchTPUConfig(
        complex_dim=64,
        num_layers=4,
        num_heads=4,
        ve_num_phases=16,
        bipartite_mat_dim=4,
        beta_span=64.0,
        num_ve_banks=2,
        window_size=16,
        max_seq_len=64,
        vocab_size=256,
        valid_vocab_size=250,
        bos_token_id=249,
        readout_chunk_tokens=32,
        attn_q_chunk_size=16,
        bfloat16_weights=False,
        checkpoint_readout=False,
        checkpoint_blocks=False,
    )
    m_ref = Wave102TorchTPUWave101Model(cfg)
    m_flash = Wave102TorchTPUWave101Model(cfg)
    m_flash.load_state_dict(m_ref.state_dict(), strict=True)

    idx = torch.randint(0, 248, (2, 48), dtype=torch.long)
    idx[:, 0] = 249
    idx[0, 24] = 249
    tgt = torch.randint(0, 248, (2, 48), dtype=torch.long)

    loss_ref = m_ref.forward_loss(idx, tgt)
    loss_ref.backward()

    def _flash_adapter(
        q_pair: tuple[Tensor, Tensor],
        k_pair: tuple[Tensor, Tensor],
        v_pair: tuple[Tensor, Tensor],
        doc_ids: Tensor | None = None,
        vac_floor: Tensor | None = None,
        attn_params: tuple[int, int, float] = (0, 0, DEFAULT_VAC_EPS),
    ) -> tuple[Tensor, Tensor]:
        win, q_chk, eps = attn_params
        blk = max(1, int(q_chk)) if q_chk > 0 else 16
        attn_cfg = TpuBornAttnConfig(window_size=int(win), vac_eps=float(eps), block_q=blk, block_k=blk, use_pallas=False)
        return tpu_flash_born_attention(
            q_pair[0], q_pair[1], k_pair[0], k_pair[1], v_pair[0], v_pair[1], attn_cfg, aux_tensors=(doc_ids, vac_floor)
        )

    monkeypatch.setattr(helpers, "tpu_pure_born_attn", _flash_adapter)
    loss_flash = m_flash.forward_loss(idx, tgt)
    loss_flash.backward()

    assert abs(float(loss_ref.detach()) - float(loss_flash.detach())) < MODEL_LOSS_PARITY_ATOL
    ref_params = dict(m_ref.named_parameters())
    for name, p_flash in m_flash.named_parameters():
        p_ref = ref_params[name]
        assert (p_flash.grad is None) == (p_ref.grad is None)
        if p_flash.grad is not None and p_ref.grad is not None:
            diff = (p_flash.grad - p_ref.grad).abs().max().item()
            assert diff < MODEL_GRAD_PARITY_ATOL, f"Model grad mismatch at {name}: {diff}"

    muon_opt, adam_opt = build_wave102_torchtpu_optimizers(
        m_flash, Wave96OptConfig(use_compile=False), compile_backend="eager"
    )
    for _ in range(2):
        m_flash.zero_grad(set_to_none=True)
        step_loss = m_flash.forward_loss(idx, tgt)
        step_loss.backward()
        muon_opt.step()
        adam_opt.step()
        wrap_wave96_phases_(m_flash)
        assert torch.isfinite(step_loss.detach())


def test_tpu_flash_born_input_validation_errors() -> None:
    """Verify clear ValueError contracts on malformed shapes, configs, or aux_tensors."""
    base = torch.randn((1, 2, 8, 4), dtype=torch.float32)
    cfg = TpuBornAttnConfig(block_q=8, block_k=8, use_pallas=False)
    args: tuple[Any, ...] = (base, base, base, base, base, base)

    with pytest.raises(ValueError, match="Expected 4D tensors"):
        tpu_flash_born_attention(base[0], base[0], base[0], base[0], base[0], base[0], cfg)
    with pytest.raises(ValueError, match="Shape mismatch"):
        tpu_flash_born_attention(base, base[:, :, :4, :], base, base, base, base, cfg)
    with pytest.raises(ValueError, match="window_size"):
        tpu_flash_born_attention(*args, TpuBornAttnConfig(window_size=-1, use_pallas=False))
    with pytest.raises(ValueError, match="vac_eps"):
        tpu_flash_born_attention(*args, TpuBornAttnConfig(vac_eps=0.0, use_pallas=False))
    with pytest.raises(ValueError, match="aux_tensors"):
        tpu_flash_born_attention(*args, cfg, aux_tensors=(None, None, None))
    with pytest.raises(ValueError, match="doc_ids"):
        tpu_flash_born_attention(*args, cfg, aux_tensors=(torch.zeros((1, 4), dtype=torch.int64),))
    with pytest.raises(ValueError, match="vac_floor"):
        tpu_flash_born_attention(*args, cfg, aux_tensors=(None, torch.ones((3,), dtype=torch.float32)))


def test_tpu_flash_born_clamped_denom_backward_and_gradcheck() -> None:
    """Verify exact zero `d_vac` and `dQ/dK/dV` parity + `gradcheck` when `sum(u) + vac_floor < vac_eps`."""
    qr = torch.zeros((1, 1, 2, 16), dtype=torch.float64)
    kr = torch.zeros((1, 1, 2, 16), dtype=torch.float64)
    qi = torch.zeros_like(qr)
    ki = torch.zeros_like(kr)
    # Unit-norm nearly-orthogonal q_0, k_0 -> u_00 = 0.02^4 = 1.6e-7 < vac_eps = 1e-6; t=1 is unclamped.
    kr[0, 0, 0, 0] = 1.0
    qr[0, 0, 0, 0] = 0.02
    qr[0, 0, 0, 1] = math.sqrt(1.0 - 0.02 * 0.02)
    kr[0, 0, 1, 0] = 1.0
    qr[0, 0, 1, 0] = 1.0

    qr, qi, kr, ki = (t.detach().requires_grad_(True) for t in (qr, qi, kr, ki))
    vr = torch.ones((1, 1, 2, 16), dtype=torch.float64, requires_grad=True)
    vi = torch.zeros((1, 1, 2, 16), dtype=torch.float64, requires_grad=True)
    vac0 = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    cfg = TpuBornAttnConfig(window_size=0, vac_eps=DEFAULT_VAC_EPS, block_q=2, block_k=2, use_pallas=False)

    o_re, o_im = tpu_flash_born_attention(qr, qi, kr, ki, vr, vi, cfg, aux_tensors=(None, vac0))
    (o_re[:, :, :1, :].sum() + o_im[:, :, :1, :].sum()).backward()

    rqr, rqi, rkr, rki, rvr, rvi, rvac = (
        _clone_leaf(t) for t in (qr, qi, kr, ki, vr, vi, vac0)
    )
    assert rqr is not None and rqi is not None and rkr is not None and rki is not None
    assert rvr is not None and rvi is not None and rvac is not None
    ref_cfg = BornDocSWAttnConfig(window_size=0, eps=DEFAULT_VAC_EPS, normalize_out=False, query_chunk_size=2)
    ref_re, ref_im = _eager_causal_pboson_doc_sw_attn(
        (rqr, rqi), (rkr, rki), (rvr, rvi), doc_ids=None, vac_floor=rvac, cfg=ref_cfg
    )
    (ref_re[:, :, :1, :].sum() + ref_im[:, :, :1, :].sum()).backward()

    assert vac0.grad is not None and vac0.grad.item() == 0.0
    assert rvac.grad is not None and rvac.grad.item() == 0.0
    for name, a_t, b_t in (
        ("dq_re", qr.grad, rqr.grad),
        ("dq_im", qi.grad, rqi.grad),
        ("dk_re", kr.grad, rkr.grad),
        ("dk_im", ki.grad, rki.grad),
        ("dv_re", vr.grad, rvr.grad),
        ("dv_im", vi.grad, rvi.grad),
    ):
        assert a_t is not None and b_t is not None
        assert (a_t - b_t).abs().max().item() < CLAMPED_DENOM_PARITY_ATOL, f"{name} mismatch on clamped denom"

    def fn(
        q_r: Tensor, q_i: Tensor, k_r: Tensor, k_i: Tensor, v_r: Tensor, v_i: Tensor, vf: Tensor
    ) -> tuple[Tensor, Tensor]:
        return tpu_flash_born_attention(q_r, q_i, k_r, k_i, v_r, v_i, cfg, aux_tensors=(None, vf))

    c_inputs = tuple(_clone_leaf(t) for t in (qr, qi, kr, ki, vr, vi, vac0))
    assert all(t is not None for t in c_inputs)
    ok = torch.autograd.gradcheck(fn, c_inputs, eps=1.0e-7, atol=1.0e-5, rtol=1.0e-4)  # type: ignore[arg-type]
    assert ok, "float64 gradcheck failed for clamped denom (vac_floor=0.0)"
