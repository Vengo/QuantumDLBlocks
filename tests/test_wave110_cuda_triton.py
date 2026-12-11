"""CUDA Triton `w(s) = s^2 + gamma_h * s^4` quartic Born attention tests (`Wave 110`)."""

from __future__ import annotations

import pytest
import torch

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
from qdlblocks.kernels.wave110_triton_quartic_born_attn import (
    TritonQuarticBornConfig,
    triton_quartic_born_attn,
)

W110_TEST_SEED: int = 1102026
W110_FP32_ATOL: float = 1.0e-4
W110_BF16_FWD_ATOL: float = 8.0e-3
W110_BF16_BWD_ATOL: float = 2.5e-2
W110_G_RAW_INIT: float = 0.1


def _make_unit_norm_qkv(
    b_sz: int,
    h_num: int,
    seq_t: int,
    d_h: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = W110_TEST_SEED,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pairs = []
    for _ in range(3):
        re = torch.randn((b_sz, h_num, seq_t, d_h), generator=gen, dtype=torch.float32).to(device)
        im = torch.randn((b_sz, h_num, seq_t, d_h), generator=gen, dtype=torch.float32).to(device)
        inv = torch.rsqrt((re * re + im * im).sum(dim=-1, keepdim=True) + 1.0e-8)
        pairs.append(((re * inv).to(dtype), (im * inv).to(dtype)))
    return pairs[0], pairs[1], pairs[2]


def _make_doc_ids(b_sz: int, seq_t: int, device: torch.device) -> torch.Tensor:
    docs = torch.zeros((b_sz, seq_t), device=device, dtype=torch.int32)
    for b in range(b_sz):
        seg = max(1, seq_t // 4)
        for pos in range(seq_t):
            docs[b, pos] = (pos + b * 7) // seg
    return docs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton quartic Born tests")
@pytest.mark.parametrize("window_size", [0, 32, 64])
@pytest.mark.parametrize("with_docs", [False, True])
def test_triton_quartic_born_fwd_bwd_parity_fp32_and_bf16(window_size: int, with_docs: bool) -> None:
    """Verify Triton forward & backward (`dq, dk, dv, dvac, dgamma`) match eager reference."""
    device = torch.device("cuda")
    b_sz, h_num, seq_t, d_h = 2, 4, 96, 64
    doc_ids = _make_doc_ids(b_sz, seq_t, device) if with_docs else None

    for dtype, fwd_tol, bwd_tol in (
        (torch.float32, W110_FP32_ATOL, W110_FP32_ATOL * 3.0),
        (torch.bfloat16, W110_BF16_FWD_ATOL, W110_BF16_BWD_ATOL),
    ):
        (qr, qi), (kr, ki), (vr, vi) = _make_unit_norm_qkv(
            b_sz, h_num, seq_t, d_h, device=device, dtype=dtype, seed=W110_TEST_SEED + window_size
        )
        vac0 = torch.linspace(0.05, 0.25, h_num, device=device, dtype=torch.float32)
        g_raw0 = torch.linspace(W110_G_RAW_INIT, 0.45, h_num, device=device, dtype=torch.float32)

        tr_vars = [t.detach().clone().requires_grad_(True) for t in (qr, qi, kr, ki, vr, vi, vac0, g_raw0)]
        rf_vars = [t.detach().clone().requires_grad_(True) for t in (qr, qi, kr, ki, vr, vi, vac0, g_raw0)]

        or_t, oi_t = triton_quartic_born_attn(
            (tr_vars[0], tr_vars[1]),
            (tr_vars[2], tr_vars[3]),
            (tr_vars[4], tr_vars[5]),
            (doc_ids, tr_vars[6], tr_vars[7] * tr_vars[7]),
            TritonQuarticBornConfig(window_size=window_size, use_triton=True),
        )
        or_r, oi_r = triton_quartic_born_attn(
            (rf_vars[0], rf_vars[1]),
            (rf_vars[2], rf_vars[3]),
            (rf_vars[4], rf_vars[5]),
            (doc_ids, rf_vars[6], rf_vars[7] * rf_vars[7]),
            TritonQuarticBornConfig(window_size=window_size, use_triton=False),
        )

        assert (or_t.float() - or_r.float()).abs().max().item() <= fwd_tol
        assert (oi_t.float() - oi_r.float()).abs().max().item() <= fwd_tol

        gen = torch.Generator(device="cpu").manual_seed(W110_TEST_SEED + 99 + window_size)
        gr = torch.randn(or_t.shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
        gi = torch.randn(oi_t.shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
        ((or_t * gr).sum() + (oi_t * gi).sum()).backward()
        ((or_r * gr).sum() + (oi_r * gi).sum()).backward()

        for idx, name in enumerate(("q_re", "q_im", "k_re", "k_im", "v_re", "v_im", "vac", "g_raw")):
            g_t = tr_vars[idx].grad
            g_r = rf_vars[idx].grad
            assert g_t is not None and g_r is not None, f"Missing grad for {name}"
            diff = (g_t.float() - g_r.float()).abs().max().item()
            scale = max(1.0, g_r.float().abs().max().item())
            tol = bwd_tol * 2.0 if (dtype == torch.bfloat16 and name == "vac") else bwd_tol
            assert diff / scale <= tol, f"Grad mismatch for {name} ({dtype}, W={window_size}): {diff / scale:.4e}"

        assert tr_vars[7].grad.abs().min().item() > 0.0, "g_raw must have strictly nonzero Step-0 gradient"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for torch.compile fullgraph test")
def test_triton_quartic_born_compile_fullgraph_and_strict_purity() -> None:
    """Verify zero Dynamo graph breaks under `fullgraph=True` and `StrictQuantumDispatchMode` purity."""
    device = torch.device("cuda")
    b_sz, h_num, seq_t, d_h = 2, 4, 128, 64
    (qr, qi), (kr, ki), (vr, vi) = _make_unit_norm_qkv(b_sz, h_num, seq_t, d_h, device=device, dtype=torch.bfloat16)
    doc_ids = _make_doc_ids(b_sz, seq_t, device)
    vac = torch.full((h_num,), 0.1, device=device, dtype=torch.float32, requires_grad=True)
    g_raw = torch.full((h_num,), W110_G_RAW_INIT, device=device, dtype=torch.float32, requires_grad=True)

    with StrictQuantumDispatchMode():
        out_r, out_i = triton_quartic_born_attn(
            (qr.clone().requires_grad_(True), qi.clone().requires_grad_(True)),
            (kr.clone().requires_grad_(True), ki.clone().requires_grad_(True)),
            (vr.clone().requires_grad_(True), vi.clone().requires_grad_(True)),
            (doc_ids, vac, g_raw * g_raw),
            TritonQuarticBornConfig(window_size=64, use_triton=True),
        )
        (out_r.float().pow(2).mean() + out_i.float().pow(2).mean()).backward()

    def _fn(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor, e: torch.Tensor, f: torch.Tensor, g: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        or_c, oi_c = triton_quartic_born_attn(
            (a, b),
            (c, d),
            (e, f),
            (doc_ids, g, h * h),
            TritonQuarticBornConfig(window_size=64, use_triton=True),
        )
        return (or_c.float().pow(2).mean() + oi_c.float().pow(2).mean())

    compiled = torch.compile(_fn, fullgraph=True, dynamic=False)
    inputs = [t.detach().clone().requires_grad_(True) for t in (qr, qi, kr, ki, vr, vi, vac, g_raw)]
    loss = compiled(*inputs)
    loss.backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all().item() for x in inputs)
    assert inputs[7].grad.abs().min().item() > 0.0
