"""Unit, Exact Iso-Param, Structural Sparsity, Stiefel Isometry, & Op-Purity Tests for Wave 99."""

from __future__ import annotations

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from qdlblocks.layers.wave99_structured_quantum_blocks import (
    Wave99ArrowheadStiefelKerrMLP,
    Wave99BlockTridiagTEBDKerrMLP,
    Wave99MLPMode,
    Wave99ReadInMode,
)
from qdlblocks.models.wave99_structured_trunk_gpt import (
    Wave99StructuredTrunkConfig,
    Wave99StructuredTrunkGPT,
    build_wave99_optimizers,
)
from qdlblocks.optim.wave96_optimizers import Wave96OptConfig, wrap_wave96_phases_

FORBIDDEN_QUANTUM_OP_BASES: frozenset[str] = frozenset(
    {"exp", "exp2", "softmax", "_softmax", "log_softmax", "_log_softmax", "logsumexp", "relu", "sigmoid", "tanh", "softplus", "clamp_min"}
)


class _StrictDispatchRecorder(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.violations: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = str(func)
        parts = name.split(".")
        base = parts[1] if len(parts) >= 2 else name
        if base in FORBIDDEN_QUANTUM_OP_BASES:
            self.violations.append(f"forbidden:{name}")
        out = func(*args, **kwargs)
        for item in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(item, torch.Tensor) and item.is_complex():
                self.violations.append(f"complex64:{name}")
        return out


def test_wave99_exact_iso_param_dense4x_vs_arrowhead7x_vs_blocktridiag8x() -> None:
    """Verify exact 4.0 * d_c^2 per-direction matrix parameter equality across Dense 4x, Arrowhead 7x, & TEBD 8x."""
    d_c = 64
    cfgs = {
        mode: Wave99StructuredTrunkConfig(
            readin_mode=Wave99ReadInMode.LIFTED_256_STIEFEL,
            mlp_mode=mode,
            complex_dim=d_c,
            num_heads=4,
            num_layers=2,
            num_ve_banks=1,
            vocab_size=256,
            valid_vocab_size=250,
            bos_token_id=249,
            bfloat16_weights=False,
            use_triton_attn=False,
            use_triton_ce=False,
        )
        for mode in (
            Wave99MLPMode.STIEFEL_QUAD_KERR_4X,
            Wave99MLPMode.ARROWHEAD_STIEFEL_KERR_7X,
            Wave99MLPMode.BLOCK_TRIDIAG_TEBD_8X,
        )
    }
    matrix_counts = {}
    for mode, cfg in cfgs.items():
        m = Wave99StructuredTrunkGPT(cfg)
        mlp = m.blocks[0].mlp
        mat_params = sum(p.numel() for n, p in mlp.named_parameters() if "kerr_thresh" not in n)
        matrix_counts[mode] = mat_params

    expected = 2 * 2 * (4 * d_c * d_c)  # 2 directions * 2 (re, im) * (4.0 * d_c^2)
    for mode, cnt in matrix_counts.items():
        assert cnt == expected, f"{mode}: got {cnt}, expected {expected}"


def test_wave99_arrowhead_and_blocktridiag_exact_structural_sparsity_and_isometry() -> None:
    """Prove exact Block-Tridiagonal non-neighbor zero Jacobian & batched Stiefel isometry."""
    torch.manual_seed(17)
    d_c = 32
    d_reg = d_c // 4

    # 1. Arrowhead: exact batched Stiefel isometry on diag blocks & bus/col
    ah = Wave99ArrowheadStiefelKerrMLP(d_c=d_c, bfloat16_weights=False)
    for k in range(3):
        ur, ui = ah.stiefel_up_diag_re[k].detach().double(), ah.stiefel_up_diag_im[k].detach().double()
        gram_re = ur.t() @ ur + ui.t() @ ui
        gram_im = ur.t() @ ui - ui.t() @ ur
        err = float(torch.linalg.norm(gram_re - torch.eye(d_reg, dtype=torch.float64))) + float(
            torch.linalg.norm(gram_im)
        )
        assert err < 5e-3, f"Arrowhead diag block {k} isometry err={err}"

    # 2. Block-Tridiagonal TEBD: exact non-neighbor (block 0 <-> block 2) zero Jacobian!
    tb = Wave99BlockTridiagTEBDKerrMLP(d_c=d_c, bfloat16_weights=False)
    with torch.no_grad():
        torch.nn.init.normal_(tb.w_down_tebd_re, std=0.1)
        torch.nn.init.normal_(tb.w_down_tebd_im, std=0.1)
    for k in range(4):
        ur, ui = tb.stiefel_up_tebd_re[k].detach().double(), tb.stiefel_up_tebd_im[k].detach().double()
        gram_re = ur.t() @ ur + ui.t() @ ui
        gram_im = ur.t() @ ui - ui.t() @ ur
        err = float(torch.linalg.norm(gram_re - torch.eye(2 * d_reg, dtype=torch.float64))) + float(
            torch.linalg.norm(gram_im)
        )
        assert err < 5e-3, f"BlockTridiag block {k} isometry err={err}"

    # Perturb ONLY register 2 while keeping overall RMS norm fixed (test pre-norm inner map directly)
    x_a = torch.randn(1, 2, 2 * d_c, dtype=torch.float64)
    x_b = x_a.clone()
    # Flip sign of register 2 (preserves exact global RMS norm!)
    x_b[..., 2 * d_reg : 3 * d_reg] *= -1.0
    x_b[..., d_c + 2 * d_reg : d_c + 3 * d_reg] *= -1.0
    tb64 = tb.double()
    ya = tb64(x_a)
    yb = tb64(x_b)
    # Register 0 output MUST be identically invariant to register 2 (exact Block-Tridiagonal sparsity!)
    diff_reg0_re = float((ya[..., :d_reg] - yb[..., :d_reg]).detach().abs().max())
    diff_reg0_im = float((ya[..., d_c : d_c + d_reg] - yb[..., d_c : d_c + d_reg]).detach().abs().max())
    diff_reg1_re = float((ya[..., d_reg : 2 * d_reg] - yb[..., d_reg : 2 * d_reg]).detach().abs().max())
    assert diff_reg0_re < 1e-12 and diff_reg0_im < 1e-12, f"Non-neighbor leak: {diff_reg0_re}, {diff_reg0_im}"
    assert diff_reg1_re > 1e-4, f"Neighbor coupling should be active, got {diff_reg1_re}"


@pytest.mark.parametrize(
    "readin_mode",
    [Wave99ReadInMode.LIFTED_256_STIEFEL, Wave99ReadInMode.LIFTED_512_STIEFEL, Wave99ReadInMode.DIRECT_512_PHASE],
)
@pytest.mark.parametrize(
    "mlp_mode",
    [
        Wave99MLPMode.STIEFEL_QUAD_KERR_4X,
        Wave99MLPMode.ARROWHEAD_STIEFEL_KERR_7X,
        Wave99MLPMode.BLOCK_TRIDIAG_TEBD_8X,
    ],
)
def test_wave99_strict_dispatch_purity_optimizer_and_int8_reload(
    readin_mode: Wave99ReadInMode,
    mlp_mode: Wave99MLPMode,
) -> None:
    """Verify 0 forbidden ops, 0 complex64, 100% optimizer step, & INT8_DELTA == 0.0 across Wave 99 modes."""
    torch.manual_seed(29)
    cfg = Wave99StructuredTrunkConfig(
        readin_mode=readin_mode,
        mlp_mode=mlp_mode,
        complex_dim=32,
        num_heads=4,
        num_layers=2,
        num_ve_banks=1,
        window_size=16,
        max_seq_len=64,
        compact_wy_layers=(1,),
        vocab_size=256,
        valid_vocab_size=250,
        bos_token_id=249,
        readout_chunk_tokens=32,
        bfloat16_weights=False,
        use_triton_attn=False,
        use_triton_ce=False,
    )
    model = Wave99StructuredTrunkGPT(cfg)
    muon_opt, adam_opt = build_wave99_optimizers(model, Wave96OptConfig(use_compile=False))
    idx = torch.randint(0, 248, (2, 16), dtype=torch.long)
    tgt = torch.randint(0, 248, (2, 16), dtype=torch.long)

    rec = _StrictDispatchRecorder()
    with rec:
        loss, _ = model.forward_loss(idx, tgt)
        loss.backward()
    assert not rec.violations, f"Op-purity violations: {rec.violations}"

    muon_opt.step()
    adam_opt.step()
    wrap_wave96_phases_(model)

    model.eval()
    model.prepare_eval_cache()
    with torch.no_grad():
        h_before = model.forward_features(idx).clone()
        exported = model.export_int8_phases()
        model.load_int8_phases_(exported)
        h_after = model.forward_features(idx)
    assert float((h_before - h_after).abs().max()) == 0.0
