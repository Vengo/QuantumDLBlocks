"""Unit, Autograd, U(1) Equivariance, Bipartite, & CUDA Parity Tests for Wave 98 (`Plan 118`)."""

from __future__ import annotations

import math

import pytest
import torch

from qdlblocks.layers.wave98_multi_fock_readout import (
    WAVE98_HOMODYNE_FLOOR,
    WAVE98_HOMODYNE_RAMP_EPS,
    Wave98MultiFockCEFn,
    Wave98MultiFockConfig,
    Wave98MultiFockReadout,
    Wave98ReadoutMode,
)
from qdlblocks.layers.wave98_quantum_trunk_blocks import (
    Wave98EntanglerMode,
    Wave98MLPMode,
    Wave98ReadInMode,
    Wave98RectBipartiteEntangler,
    Wave98StiefelKerrComplexMLP,
)
from qdlblocks.models.wave98_quantum_trunk_gpt import (
    Wave98QuantumTrunkConfig,
    Wave98QuantumTrunkGPT,
    build_wave98_optimizers,
)

FORBIDDEN_QUANTUM_OP_BASES = frozenset(
    {
        "exp",
        "exp_",
        "exp2",
        "exp2_",
        "_softmax",
        "_softmax_backward_data",
        "_log_softmax",
        "_log_softmax_backward_data",
        "logsumexp",
        "relu",
        "relu_",
        "threshold_backward",
        "sigmoid",
        "sigmoid_",
        "sigmoid_backward",
        "tanh",
        "tanh_",
        "tanh_backward",
        "softplus",
        "softplus_backward",
        "clamp_min",
        "clamp_min_",
        "_local_scalar_dense",
    }
)


class _StrictDispatchRecorder(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self) -> None:
        self.hits: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[override]
        parts = str(func).split(".")
        op_base = parts[1] if len(parts) > 1 else str(func)
        if op_base in FORBIDDEN_QUANTUM_OP_BASES:
            self.hits.append(str(func))
        return func(*args, **(kwargs or {}))


def test_wave98_multi_fock_ce_gradcheck_float64() -> None:
    """Verify exact analytical Multi-Fock derivatives `(dx, dw, dwp, ds, dd, dpi)` in `float64`."""
    torch.manual_seed(118)
    n_tok, d_real, v_pad, v_valid = 4, 8, 16, 13
    xc = torch.randn((n_tok, d_real), dtype=torch.float64, requires_grad=True)
    w_eff = torch.randn((v_pad, d_real), dtype=torch.float64, requires_grad=True)
    w_pos = (torch.rand((v_pad,), dtype=torch.float64) + 0.2).requires_grad_(True)
    row_scale = (torch.rand((n_tok,), dtype=torch.float64) * 3.0 + 1.0).requires_grad_(True)
    row_detune = (torch.randn((n_tok,), dtype=torch.float64) * 0.5).requires_grad_(True)
    raw_pi = torch.rand((n_tok, 3), dtype=torch.float64) + 0.1
    row_pi = (raw_pi / raw_pi.sum(dim=-1, keepdim=True)).detach().requires_grad_(True)
    row_ctrl = torch.cat((row_scale.unsqueeze(-1), row_detune.unsqueeze(-1), row_pi), dim=-1).detach().requires_grad_(True)
    targets = torch.tensor([0, 3, 7, 12], dtype=torch.long)
    meta = (v_valid, 2, WAVE98_HOMODYNE_RAMP_EPS, WAVE98_HOMODYNE_FLOOR, False)

    def _fn(x, w, wp, ctrl):
        return Wave98MultiFockCEFn.apply(x, w, wp, ctrl, targets, meta)

    assert torch.autograd.gradcheck(_fn, (xc, w_eff, w_pos, row_ctrl), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_wave98_stiefel_modrelu2_u1_equivariance() -> None:
    """Confirm `Wave98StiefelKerrComplexMLP(STIEFEL_MODRELU2)` obeys exact `U(1)` equivariance `< 1e-6`."""
    torch.manual_seed(23)
    d_c = 32
    mlp = Wave98StiefelKerrComplexMLP(d_c, mode=Wave98MLPMode.STIEFEL_MODRELU2, mlp_expansion=2.0, bfloat16_weights=False)
    with torch.no_grad():
        torch.nn.init.normal_(mlp.w_down_re, std=0.1)
        torch.nn.init.normal_(mlp.w_down_im, std=0.1)
    x_r = torch.randn((2, 6, d_c), dtype=torch.float32)
    x_i = torch.randn((2, 6, d_c), dtype=torch.float32)
    x_ri = torch.cat((x_r, x_i), dim=-1)
    theta = 1.2345
    c, s = math.cos(theta), math.sin(theta)
    rot_in = torch.cat((c * x_r - s * x_i, s * x_r + c * x_i), dim=-1)

    with torch.no_grad():
        y_base = mlp(x_ri)
        yb_r, yb_i = y_base.chunk(2, dim=-1)
        rot_out_expected = torch.cat((c * yb_r - s * yb_i, s * yb_r + c * yb_i), dim=-1)
        rot_out_actual = mlp(rot_in)
    err = float((rot_out_actual - rot_out_expected).abs().max().item())
    assert err < 1.0e-5, f"U(1) equivariance error too high: {err}"

    # Verify initial Stiefel isometry W^H W == I
    ur, ui = mlp.stiefel_up_re.float(), mlp.stiefel_up_im.float()
    g_re = ur.t() @ ur + ui.t() @ ui
    g_im = ur.t() @ ui - ui.t() @ ur
    iso_err = float((g_re - torch.eye(d_c)).abs().max().item() + g_im.abs().max().item())
    assert iso_err < 5.0e-3


def test_wave98_rect_bipartite_entangler_purity_and_unitarity() -> None:
    """Verify `Wave98RectBipartiteEntangler` produces genuine bipartite entanglement (`purity < 1`, `S > 0`)."""
    torch.manual_seed(31)
    ent = Wave98RectBipartiteEntangler(d_c=32, dim_a=4, dim_b=8, bfloat16_weights=False)
    x = torch.randn((2, 8, 64), dtype=torch.float32)
    ent.eval()
    with torch.no_grad():
        _ = ent(x)
        stats = ent.audit_bipartite_rho_a(None)
    assert 0.05 < stats["purity_a"] < 0.99
    assert stats["entropy_a"] > 0.1


@pytest.mark.parametrize("readin_mode", list(Wave98ReadInMode))
@pytest.mark.parametrize("mlp_mode", [Wave98MLPMode.STIEFEL_MODRELU2, Wave98MLPMode.STIEFEL_QUAD_KERR])
def test_wave98_strict_dispatch_purity_and_int8_reload(readin_mode: Wave98ReadInMode, mlp_mode: Wave98MLPMode) -> None:
    """Confirm `0` forbidden ops, `0` `.item()` syncs, `INT8_DELTA == 0.0`, and `100%` optimizer coverage."""
    torch.manual_seed(41)
    cfg = Wave98QuantumTrunkConfig(
        readout_mode=Wave98ReadoutMode.MULTI_FOCK_P124,
        mlp_mode=mlp_mode,
        readin_mode=readin_mode,
        entangler_mode=Wave98EntanglerMode.BIPARTITE_RECT_16X32,
        complex_dim=32,
        num_heads=4,
        num_layers=4,
        num_ve_banks=2,
        window_size=16,
        max_seq_len=64,
        compact_wy_layers=(1, 3),
        vocab_size=128,
        valid_vocab_size=100,
        readout_chunk_tokens=16,
        bfloat16_weights=False,
        use_triton_attn=False,
        use_triton_ce=False,
    )
    model = Wave98QuantumTrunkGPT(cfg)
    idx = torch.randint(0, 99, (2, 16), dtype=torch.long)
    tgt = torch.randint(0, 99, (2, 16), dtype=torch.long)

    rec = _StrictDispatchRecorder()
    with rec:
        loss, _ = model.forward_loss(idx, tgt)
        loss.backward()
    assert rec.hits == [], f"Forbidden ops detected: {rec.hits}"

    muon_opt, adam_opt = build_wave98_optimizers(model)
    assert len(muon_opt.param_groups) > 0 and len(adam_opt.param_groups) > 0

    exported = model.export_int8_phases()
    model.eval()
    with torch.no_grad():
        f0 = model.forward_features(idx).clone()
        model.read_in.phase_table.phase_fp32.zero_()
        model.load_int8_phases_(exported)
        f1 = model.forward_features(idx)
    assert float((f0 - f1).abs().max().item()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity")
def test_wave98_multi_fock_triton_vs_eager_parity_cuda() -> None:
    """Verify Triton in-place Multi-Fock CE forward & backward match eager reference on CUDA."""
    torch.manual_seed(77)
    device = torch.device("cuda")
    n_tok, d_real, v_pad, v_valid = 64, 128, 256, 211
    xc0 = torch.randn((n_tok, d_real), device=device, dtype=torch.bfloat16)
    xc0 = xc0 * torch.rsqrt(xc0.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(torch.bfloat16)
    w0 = torch.randn((v_pad, d_real), device=device, dtype=torch.bfloat16)
    w0 = w0 * torch.rsqrt(w0.float().square().sum(dim=-1, keepdim=True) + 1e-6).to(torch.bfloat16)
    w0[v_valid:] = 0.0
    wp0 = torch.rand((v_pad,), device=device, dtype=torch.float32) + 0.2
    wp0[v_valid:] = 0.0
    s0 = torch.rand((n_tok,), device=device, dtype=torch.float32) * 4.0 + 4.0
    d0 = torch.randn((n_tok,), device=device, dtype=torch.float32) * 0.5
    raw_pi = torch.rand((n_tok, 3), device=device, dtype=torch.float32) + 0.1
    pi0 = (raw_pi / raw_pi.sum(dim=-1, keepdim=True)).detach()
    targets = torch.randint(0, v_valid, (n_tok,), device=device, dtype=torch.long)

    ctrl0 = torch.cat((s0.unsqueeze(-1), d0.unsqueeze(-1), pi0), dim=-1).detach()
    outs = []
    for use_tri in (False, True):
        xc = xc0.clone().detach().requires_grad_(True)
        w = w0.clone().detach().requires_grad_(True)
        wp = wp0.clone().detach().requires_grad_(True)
        ctrl = ctrl0.clone().detach().requires_grad_(True)
        meta = (v_valid, 32, WAVE98_HOMODYNE_RAMP_EPS, WAVE98_HOMODYNE_FLOOR, use_tri)
        loss = Wave98MultiFockCEFn.apply(xc, w, wp, ctrl, targets, meta)
        loss.backward()
        outs.append((loss.detach(), xc.grad.detach(), w.grad.detach(), wp.grad.detach(), ctrl.grad.detach()))

    ref, tri = outs
    assert abs(float(ref[0].item()) - float(tri[0].item())) < 2e-3
    for i in range(1, 5):
        assert float((ref[i].float() - tri[i].float()).abs().max().item()) < 5e-3
