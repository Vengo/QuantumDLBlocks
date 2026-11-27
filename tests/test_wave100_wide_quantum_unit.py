"""Unit, Unified 32x32 Bipartite, VE-256 Reload, Width-LR Scaling, & Op-Purity Tests for Wave 100."""

from __future__ import annotations

import math

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from qdlblocks.models.wave100_wide_quantum_gpt import (
    WAVE100_BIPARTITE_MAT_16,
    WAVE100_BIPARTITE_MAT_32,
    Wave100WideQuantumConfig,
    Wave100WideQuantumGPT,
    build_wave100_optimizers,
    resolve_wave100_bipartite_layout,
    resolve_wave100_compact_wy_layers,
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


def test_wave100_bipartite_and_compact_wy_layout_resolution() -> None:
    """Verify zero-projection bipartite layouts (`512/768/1024`) and `8L` vs `12L` Compact-WY placement."""
    assert resolve_wave100_bipartite_layout(512, WAVE100_BIPARTITE_MAT_16) == (16, 2)
    assert resolve_wave100_bipartite_layout(768, WAVE100_BIPARTITE_MAT_16) == (16, 3)
    assert resolve_wave100_bipartite_layout(1024, WAVE100_BIPARTITE_MAT_32) == (32, 1)
    assert resolve_wave100_compact_wy_layers(8) == (3, 7)
    assert resolve_wave100_compact_wy_layers(12) == (3, 7, 11)


def test_wave100_unified_32x32_bipartite_zero_projection_and_width_lr_scaling() -> None:
    """Verify `d_c=1024` constructs unified `1x(32x32)` zero-projection entangler & `sqrt(512/1024)` LR scale."""
    cfg = Wave100WideQuantumConfig(
        complex_dim=1024,
        num_layers=1,
        num_heads=16,
        ve_num_phases=64,
        bipartite_mat_dim=WAVE100_BIPARTITE_MAT_32,
        num_ve_banks=1,
        window_size=16,
        max_seq_len=32,
        vocab_size=128,
        valid_vocab_size=120,
        bos_token_id=119,
        readout_chunk_tokens=16,
        bfloat16_weights=False,
        use_triton_attn=False,
        use_triton_ce=False,
    )
    model = Wave100WideQuantumGPT(cfg)
    ent = model.blocks[0].entangler
    assert ent.mat_dim == 32 and ent.num_mat_heads == 1
    assert ent.in_proj is None and ent.out_proj is None

    base_opt = Wave96OptConfig(muon_lr=0.02, head_lr=0.008, use_compile=False)
    muon_opt, adam_opt = build_wave100_optimizers(model, base_opt)
    expected_scale = math.sqrt(512.0 / 1024.0)
    assert abs(muon_opt.param_groups[0]["lr"] - 0.02 * expected_scale) < 1e-9
    head_lrs = [g["lr"] for g in adam_opt.param_groups]
    assert any(abs(lr - 0.008 * expected_scale) < 1e-9 for lr in head_lrs)


@pytest.mark.parametrize("num_layers,d_c,ve_ph,mat_dim", [(2, 32, 16, 4), (4, 64, 32, 8)])
def test_wave100_strict_dispatch_purity_entanglement_and_int8_reload(
    num_layers: int,
    d_c: int,
    ve_ph: int,
    mat_dim: int,
) -> None:
    """Verify 0 forbidden ops, 0 complex64, 100% optimizer step, bipartite audit, & INT8_DELTA == 0.0."""
    torch.manual_seed(42)
    cfg = Wave100WideQuantumConfig(
        complex_dim=d_c,
        num_layers=num_layers,
        num_heads=4,
        ve_num_phases=ve_ph,
        bipartite_mat_dim=mat_dim,
        num_ve_banks=2,
        window_size=16,
        max_seq_len=64,
        vocab_size=256,
        valid_vocab_size=250,
        bos_token_id=249,
        readout_chunk_tokens=32,
        bfloat16_weights=False,
        use_triton_attn=False,
        use_triton_ce=False,
    )
    model = Wave100WideQuantumGPT(cfg)
    muon_opt, adam_opt = build_wave100_optimizers(model, Wave96OptConfig(use_compile=False))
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

    ent_stats = model.audit_bipartite_entanglement(idx)
    assert ent_stats["bipartite_mat_dim"] == float(mat_dim)
    assert 0.0 < ent_stats["bipartite_mean_purity_a"] <= 1.01
    assert ent_stats["bipartite_mean_entropy_a"] >= 0.0

    model.eval()
    model.prepare_eval_cache()
    with torch.no_grad():
        h_before = model.forward_features(idx).clone()
        exported = model.export_int8_phases()
        model.load_int8_phases_(exported)
        h_after = model.forward_features(idx)
    assert float((h_before - h_after).abs().max()) == 0.0
