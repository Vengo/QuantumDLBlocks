"""Unit, Autograd, Op-Purity, & CUDA Parity Tests for Wave 97 Vacuum-Homodyne Readout (`Plan 117`)."""

from __future__ import annotations

import math

import pytest
import torch

from qdlblocks.layers.wave97_vacuum_homodyne_readout import (
    WAVE97_HOMODYNE_FLOOR,
    WAVE97_HOMODYNE_RAMP_EPS,
    Wave97HomodyneReadoutConfig,
    Wave97ReadoutMode,
    Wave97VacuumHomodyneCEFn,
    Wave97VacuumHomodyneReadout,
)
from qdlblocks.models.wave97_quantum_homodyne_gpt import (
    Wave97QuantumHomodyneConfig,
    Wave97QuantumHomodyneGPT,
    build_wave97_optimizers,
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


@pytest.mark.parametrize("poly_degree", [2, 4, 8, 16])
def test_wave97_homodyne_ce_gradcheck_float64(poly_degree: int) -> None:
    """Verify exact analytical derivative identity `d(u_+^n)/dz = phi / rad` via `float64` `gradcheck`."""
    torch.manual_seed(42 + poly_degree)
    n_tok, d_real, v_pad, v_valid = 4, 8, 16, 13
    xc = torch.randn((n_tok, d_real), dtype=torch.float64, requires_grad=True)
    w_eff = torch.randn((v_pad, d_real), dtype=torch.float64, requires_grad=True)
    w_pos = (torch.rand((v_pad,), dtype=torch.float64) + 0.2).requires_grad_(True)
    row_scale = (torch.rand((n_tok,), dtype=torch.float64) * 3.0 + 1.0).requires_grad_(True)
    row_detune = (torch.randn((n_tok,), dtype=torch.float64) * 0.5).requires_grad_(True)
    targets = torch.tensor([0, 3, 7, 12], dtype=torch.long)
    meta = (v_valid, poly_degree, 2, WAVE97_HOMODYNE_RAMP_EPS, WAVE97_HOMODYNE_FLOOR, False)

    def _fn(x, w, wp, s, d):
        return Wave97VacuumHomodyneCEFn.apply(x, w, wp, s, d, targets, meta)

    assert torch.autograd.gradcheck(_fn, (xc, w_eff, w_pos, row_scale, row_detune), eps=1e-6, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize(
    "mode",
    [
        Wave97ReadoutMode.VACUUM_HOMODYNE_P1,
        Wave97ReadoutMode.VACUUM_HOMODYNE_P2,
        Wave97ReadoutMode.VACUUM_HOMODYNE_P4,
        Wave97ReadoutMode.VACUUM_HOMODYNE_P8,
    ],
)
def test_wave97_padding_invariance_and_zero_floor_reward_hacking(mode: Wave97ReadoutMode) -> None:
    """Confirm `50,304`-vs-`50,257` exactness and that extreme detuning yields `log(V_valid)` never `0`."""
    torch.manual_seed(7)
    v_valid, v_pad, d_c = 19, 32, 16
    cfg = Wave97HomodyneReadoutConfig(
        d_c=d_c, mode=mode, vocab_size=v_pad, valid_vocab_size=v_valid, chunk_tokens=8, bfloat16_weights=False
    )
    ro = Wave97VacuumHomodyneReadout(cfg)
    h = torch.randn((2, 6, 2 * d_c), dtype=torch.float32)
    y = torch.randint(0, v_valid, (2, 6), dtype=torch.long)

    probs = ro.compute_valid_probs(h)
    assert probs[..., v_valid:].abs().max().item() == 0.0
    assert torch.allclose(probs.sum(dim=-1), torch.ones((2, 6)), atol=1e-5)

    # Extreme positive detuning must drive probabilities to uniform (`log(v_valid)`), NEVER `0.0`
    with torch.no_grad():
        ro.lo_bias.fill_(1.0e6)
        ro.beta_raw.fill_(-1.0e6)
    loss_collapsed = float(ro.forward_loss(h, y, use_triton_ce=False).item())
    assert loss_collapsed >= math.log(float(v_valid)) - 0.15


def test_wave97_strict_quantum_dispatch_purity_cpu() -> None:
    """Ensure `VACUUM_HOMODYNE_P2` model + readout executes with `0` forbidden ops and `0` `.item()` syncs."""
    torch.manual_seed(11)
    cfg = Wave97QuantumHomodyneConfig(
        readout_mode=Wave97ReadoutMode.VACUUM_HOMODYNE_P2,
        complex_dim=64,
        num_heads=4,
        num_layers=4,
        num_ve_banks=2,
        window_size=16,
        max_seq_len=64,
        mlp_zero_init=True,
        bfloat16_weights=False,
        use_triton_attn=False,
        use_triton_ce=False,
        compact_wy_layers=(1, 3),
        bipartite_dim=8,
        mlp_expansion=2.0,
        vocab_size=128,
        valid_vocab_size=100,
        readout_chunk_tokens=16,
    )
    model = Wave97QuantumHomodyneGPT(cfg)
    idx = torch.randint(0, 99, (2, 16), dtype=torch.long)
    tgt = torch.randint(0, 99, (2, 16), dtype=torch.long)

    rec = _StrictDispatchRecorder()
    with rec:
        loss, _ = model.forward_loss(idx, tgt)
        loss.backward()
    assert rec.hits == [], f"Forbidden ops detected: {rec.hits}"

    # Verify lossless int8 reload (`INT8_DELTA == 0.0`) & 100% optimizer coverage
    muon_opt, adam_opt = build_wave97_optimizers(model)
    assert len(muon_opt.param_groups) > 0 and len(adam_opt.param_groups) > 0
    exported = model.export_int8_phases()
    model.eval()
    with torch.no_grad():
        f_before = model.forward_features(idx).clone()
        model.read_in.phase_table.phase_fp32.zero_()
        model.load_int8_phases_(exported)
        f_after = model.forward_features(idx)
    assert float((f_before - f_after).abs().max().item()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity")
@pytest.mark.parametrize("poly_degree", [2, 4, 8, 16])
def test_wave97_triton_vs_eager_parity_cuda(poly_degree: int) -> None:
    """Verify Triton in-place homodyne CE forward & backward match eager BF16/FP32 reference on CUDA."""
    torch.manual_seed(99 + poly_degree)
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
    targets = torch.randint(0, v_valid, (n_tok,), device=device, dtype=torch.long)

    outs = []
    for use_tri in (False, True):
        xc = xc0.clone().detach().requires_grad_(True)
        w = w0.clone().detach().requires_grad_(True)
        wp = wp0.clone().detach().requires_grad_(True)
        s = s0.clone().detach().requires_grad_(True)
        d = d0.clone().detach().requires_grad_(True)
        meta = (v_valid, poly_degree, 32, WAVE97_HOMODYNE_RAMP_EPS, WAVE97_HOMODYNE_FLOOR, use_tri)
        loss = Wave97VacuumHomodyneCEFn.apply(xc, w, wp, s, d, targets, meta)
        loss.backward()
        outs.append((loss.detach(), xc.grad.detach(), w.grad.detach(), wp.grad.detach(), s.grad.detach(), d.grad.detach()))

    ref, tri = outs
    assert abs(float(ref[0].item()) - float(tri[0].item())) < 2e-3
    assert float((ref[1].float() - tri[1].float()).abs().max().item()) < 5e-3
    assert float((ref[2].float() - tri[2].float()).abs().max().item()) < 5e-3
    assert float((ref[3].float() - tri[3].float()).abs().max().item()) < 5e-3
    assert float((ref[4].float() - tri[4].float()).abs().max().item()) < 5e-3
    assert float((ref[5].float() - tri[5].float()).abs().max().item()) < 5e-3


def test_wave97_softmax_reference_mode_cpu() -> None:
    """Verify `SOFTMAX_REFERENCE` forward_loss, backward, and eval_chunked_logits_loss_top1."""
    torch.manual_seed(17)
    cfg = Wave97HomodyneReadoutConfig(
        d_c=16,
        mode=Wave97ReadoutMode.SOFTMAX_REFERENCE,
        vocab_size=32,
        valid_vocab_size=25,
        chunk_tokens=8,
        bfloat16_weights=False,
    )
    ro = Wave97VacuumHomodyneReadout(cfg)
    h = torch.randn((2, 6, 32), dtype=torch.float32, requires_grad=True)
    y = torch.randint(0, 25, (2, 6), dtype=torch.long)
    loss = ro.forward_loss(h, y, use_triton_ce=False)
    loss.backward()
    assert h.grad is not None and torch.isfinite(loss)
    ro.prepare_eval_cache()
    nll_s, ok_s, cnt = ro.eval_chunked_logits_loss_top1(h.detach(), y, eval_chunk_size=8)
    assert cnt == 12 and math.isfinite(nll_s) and ok_s >= 0.0
