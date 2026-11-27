"""Unit, Beta-Span Headroom, Progressive Batch Ramp, Decoupled LR, Resume Parity, & Op-Purity Tests (Wave 101)."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from qdlblocks.models.wave101_colab_quantum_gpt import (
    WAVE101_BETA_SPAN_WIDE,
    Wave101ColabQuantumConfig,
    Wave101ColabQuantumGPT,
    Wave101ScheduleSpec,
    apply_wave101_decoupled_lrs_,
    build_wave101_optimizers,
    rescale_beta_raw_for_new_span_,
    resolve_wave101_step_controls,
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


def test_wave101_progressive_batch_ramp_and_decoupled_wsd() -> None:
    """Verify `64K -> 128K -> 256K` batch boundaries, decoupled LR multipliers, and 20% WSD cooldown."""
    spec = Wave101ScheduleSpec(target_tokens=350_000_000, warmup_steps=100, cooldown_fraction=0.20)
    c_warm = resolve_wave101_step_controls(step=50, tokens_seen=3_200_000, spec=spec)
    assert c_warm.batch_tokens == 65_536
    assert abs(c_warm.muon_lr_mult - 0.50) < 1e-6 and abs(c_warm.head_lr_mult - 0.50) < 1e-6

    c_s1 = resolve_wave101_step_controls(step=150, tokens_seen=20_000_000, spec=spec)
    assert c_s1.batch_tokens == 65_536 and abs(c_s1.muon_lr_mult - 1.00) < 1e-6

    c_s2 = resolve_wave101_step_controls(step=1100, tokens_seen=100_000_000, spec=spec)
    assert c_s2.batch_tokens == 131_072
    assert abs(c_s2.muon_lr_mult - 1.25) < 1e-6 and abs(c_s2.head_lr_mult - 1.10) < 1e-6

    c_s3 = resolve_wave101_step_controls(step=2200, tokens_seen=250_000_000, spec=spec)
    assert c_s3.batch_tokens == 262_144
    assert abs(c_s3.muon_lr_mult - 1.45) < 1e-6 and abs(c_s3.head_lr_mult - 1.15) < 1e-6

    c_cd = resolve_wave101_step_controls(step=3000, tokens_seen=315_000_000, spec=spec)
    assert abs(c_cd.wsd_mult - 0.51) < 1e-6
    assert abs(c_cd.muon_lr_mult - 0.51 * 1.45) < 1e-6
    assert abs(c_cd.head_lr_mult - 0.51 * 1.15) < 1e-6


def test_wave101_beta_span_64_decoupled_opt_resume_and_op_purity(tmp_path: Path) -> None:
    """Verify `beta_span = 64.0`, decoupled optimizer LR updates, checkpoint resume parity, & 0 forbidden ops."""
    torch.manual_seed(77)
    cfg = Wave101ColabQuantumConfig(
        complex_dim=32,
        num_layers=2,
        num_heads=4,
        ve_num_phases=16,
        bipartite_mat_dim=4,
        beta_span=WAVE101_BETA_SPAN_WIDE,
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
    model = Wave101ColabQuantumGPT(cfg)
    expected_beta_max = 0.50 * math.sqrt(64.0) + WAVE101_BETA_SPAN_WIDE
    assert abs(model.beta_max_theoretical - expected_beta_max) < 1e-9

    muon_opt, adam_opt = build_wave101_optimizers(model, Wave96OptConfig(use_compile=False))
    spec = Wave101ScheduleSpec(target_tokens=350_000_000, warmup_steps=10, cooldown_fraction=0.20)
    ctrl = resolve_wave101_step_controls(step=20, tokens_seen=100_000_000, spec=spec)
    apply_wave101_decoupled_lrs_(muon_opt, adam_opt, ctrl)
    assert abs(muon_opt.param_groups[0]["lr"] - muon_opt.param_groups[0]["base_lr"] * 1.25) < 1e-9
    head_groups = [g for g in adam_opt.param_groups if g.get("ramp_role") == "head"]
    assert head_groups and abs(head_groups[0]["lr"] - head_groups[0]["base_lr"] * 1.10) < 1e-9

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

    # Verify save/resume exact parity + INT8_DELTA == 0.0
    ckpt = tmp_path / "w101_test.pt"
    torch.save({"model": model.state_dict(), "muon_opt": muon_opt.state_dict(), "adam_opt": adam_opt.state_dict()}, ckpt)
    model2 = Wave101ColabQuantumGPT(cfg)
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    model2.load_state_dict(blob["model"], strict=True)

    model.eval()
    model2.eval()
    model.prepare_eval_cache()
    model2.prepare_eval_cache()
    with torch.no_grad():
        h1 = model.forward_features(idx)
        h2 = model2.forward_features(idx)
        assert float((h1 - h2).abs().max()) == 0.0
        exp_i8 = model.export_int8_phases()
        model.load_int8_phases_(exp_i8)
        h3 = model.forward_features(idx)
        assert float((h1 - h3).abs().max()) == 0.0

        # Verify zero-shock beta_span rescale (64 -> 128) preserves exact beta_eff
        model2.readout.beta_span = 64.0
        model2.readout.beta_raw.fill_(2.5)
        b_before = model2.readout.inspect_readout_telemetry(h2)["beta_eff"]
        model2.readout.beta_span = 128.0
        rescale_beta_raw_for_new_span_(model2, 64.0, 128.0)
        b_after = model2.readout.inspect_readout_telemetry(h2)["beta_eff"]
        assert abs(b_before - b_after) < 1e-4
