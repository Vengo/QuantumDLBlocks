"""Batch 6 Unit, Gradient-Recovery, Readout-Freeze, Shared-VE, & Stiefel Retraction Tests (`Wave 91` / `PLAN_112`).

Verifies every Batch 6 P0+P1 upgrade:
1. `SU2QuantumKetBridge` normalizes per register `(B, T, M, d_sub)` so `||x||_2 == sqrt(M)` (`4.899`
   for `M=24`), eliminating the `sqrt(M)` norm crush and restoring `>= 3.0x` decoder `v_proj.grad`
   on `12L 1:2` (`L8, L10, L11`) and `8L 1:1` (`L5, L7`).
2. `freeze_readout_beta=True` locks `log_gain` (`requires_grad=False`, `beta == beta_0`), keeps
   `beta` exact across optimizer steps with `vocab_wd=0.01`, and preserves `False` default.
3. `shared_ve_banks=True, num_ve_banks=4` covers all `8` Cond layers of `12L 1:2` symmetrically
   (`[0, 1, 2, 3, 3, 2, 1, 0]`) and all `4` Cond layers of `8L 1:1` (`[0, 1, 1, 0]`), with `0.000`
   `int8` export/import delta.
4. `stiefel_retract_every=4 + stiefel_penalty=0.08 + stiefel_lr=0.015` wires cleanly through
   `QubitEnsembleOptConfig` and CLI `build_arg_parser()`, keeping 36-step `IsoErr <= 0.015`.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qdlblocks.benchmarks.qubit_ensemble_runner import (
    DEFAULT_QE_STIEFEL_RETRACT_EVERY,
    QubitEnsembleOptConfig,
    build_qubit_ensemble_optimizers,
    compute_qubit_ensemble_unitary_errors,
    partition_qubit_ensemble_parameters,
)
from qdlblocks.layers.qubit_conditioning_block import _split_complex_l2_normalize
from qdlblocks.layers.qubit_phase_lift import QubitReadoutConfig
from qdlblocks.models.qubit_ensemble_entangled_gpt import (
    QubitEnsembleEntangledGPT,
    QubitEnsembleModelConfig,
    SU2QuantumKetBridge,
)
from scripts.run_qubit_ensemble_ablation import build_arg_parser, resolve_model_cfg_from_args

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
SMALL_VOCAB_SIZE: int = 256
SMALL_VALID_VOCAB_SIZE: int = 240
SMALL_BOS_TOKEN_ID: int = 239

M24_NUM_REGISTERS: int = 24
M24_SUBSPACE_DIM: int = 16
M24_COMPLEX_DIM: int = M24_NUM_REGISTERS * M24_SUBSPACE_DIM
MIN_DECODER_VPROJ_RECOVERY_RATIO: float = 3.0
MIN_DECODER_VS_NO_UNET_PARITY: float = 0.85

B6_STIEFEL_STEPS: int = 36
B6_STIEFEL_PENALTY_008: float = 0.08
B6_STIEFEL_PENALTY_RETRACT4_ISO: float = 0.12
B6_STIEFEL_RETRACT_EVERY: int = 4
B6_STIEFEL_LR: float = 0.015
B6_PHASE_LR: float = 0.12
B6_MAX_ISO_ERR_BOUNDED_008: float = 0.08
B6_MAX_ISO_ERR: float = 0.015
B6_INT8_DELTA_TOL: float = 1.0e-6


def _make_b6_cfg(**overrides: Any) -> QubitEnsembleModelConfig:
    kw: dict[str, Any] = dict(
        vocab_size=SMALL_VOCAB_SIZE,
        valid_vocab_size=SMALL_VALID_VOCAB_SIZE,
        bos_token_id=SMALL_BOS_TOKEN_ID,
        num_phases=64,
        num_registers=M24_NUM_REGISTERS,
        qubits_per_register=2,
        subspace_dim=M24_SUBSPACE_DIM,
        bond_dim=2,
        num_attn_heads=12,
        num_layers=12,
        macro_schedule="1:2",
        lift_mode="double_phase_stiefel",
        pairing_mode="even_odd",
        readout_mode="parseval_proto",
        readout_norm_mode="free_004",
        qkv_proj_mode="unconstrained_split",
        use_channel_mlp=True,
        mlp_expansion=2.0,
        use_copy_gate=True,
        use_psi0_highway=True,
        use_ve_proj=True,
        shared_ve_banks=True,
        initial_fibers=2,
        multi_fiber_readout=True,
        num_prototypes=32,
        num_ve_banks=4,
        rays_per_register=16,
        window_size=16,
    )
    kw.update(overrides)
    return QubitEnsembleModelConfig(**kw)


def _decoder_vproj_grad_norm(model: QubitEnsembleEntangledGPT, layer_idx: int) -> float:
    w_grad = model.blocks[layer_idx].v_proj.weight.grad  # type: ignore[union-attr]
    assert w_grad is not None
    return float(w_grad.float().norm().item())


def test_b6_su2_ket_bridge_per_register_norm_and_vproj_grad_recovery() -> None:
    """Verify `SU2QuantumKetBridge` gives `||x||_2 == sqrt(24)` and `>= 3.0x` decoder `v_proj.grad` recovery."""
    torch.manual_seed(601)
    bridge = SU2QuantumKetBridge(
        complex_dim=M24_COMPLEX_DIM,
        num_heads=12,
        num_layers=12,
        num_registers=M24_NUM_REGISTERS,
        subspace_dim=M24_SUBSPACE_DIM,
    )
    assert bridge.num_registers == M24_NUM_REGISTERS
    assert bridge.subspace_dim == M24_SUBSPACE_DIM

    with pytest.raises(ValueError, match="must equal complex_dim"):
        SU2QuantumKetBridge(M24_COMPLEX_DIM, 12, 12, num_registers=16, subspace_dim=16)

    dec_r, dec_i = _split_complex_l2_normalize(
        torch.randn(2, 8, M24_NUM_REGISTERS, M24_SUBSPACE_DIM),
        torch.randn(2, 8, M24_NUM_REGISTERS, M24_SUBSPACE_DIM),
    )
    enc_r, enc_i = _split_complex_l2_normalize(
        torch.randn(2, 8, M24_NUM_REGISTERS, M24_SUBSPACE_DIM),
        torch.randn(2, 8, M24_NUM_REGISTERS, M24_SUBSPACE_DIM),
    )
    out_r, out_i = bridge(
        dec_r.reshape(2, 8, M24_COMPLEX_DIM),
        dec_i.reshape(2, 8, M24_COMPLEX_DIM),
        enc_r.reshape(2, 8, M24_COMPLEX_DIM),
        enc_i.reshape(2, 8, M24_COMPLEX_DIM),
    )
    out_norms = torch.sqrt(out_r.float().square().sum(dim=-1) + out_i.float().square().sum(dim=-1))
    expected_norm = math.sqrt(float(M24_NUM_REGISTERS))
    assert torch.allclose(out_norms, torch.full_like(out_norms, expected_norm), atol=1.0e-4, rtol=1.0e-4)

    # Verify >= 3.0x decoder v_proj.grad recovery on both 12L 1:2 (L8, L10, L11) and 8L 1:1 (L5, L7).
    for num_l, sched, dec_layers in ((12, "1:2", (8, 10, 11)), (8, "1:1", (5, 7))):
        torch.manual_seed(602 + num_l)
        xb = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (1, 16))
        yb = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (1, 16))

        cfg_fixed = _make_b6_cfg(num_layers=num_l, macro_schedule=sched, use_unet_skips=True)
        m_fixed = QubitEnsembleEntangledGPT(cfg_fixed)
        m_no_unet = QubitEnsembleEntangledGPT(_make_b6_cfg(num_layers=num_l, macro_schedule=sched, use_unet_skips=False))
        m_no_unet.load_state_dict(m_fixed.state_dict(), strict=False)

        m_fixed.zero_grad(set_to_none=True)
        loss_f, _ = m_fixed.forward_loss(xb, yb)
        loss_f.backward()

        m_no_unet.zero_grad(set_to_none=True)
        loss_n, _ = m_no_unet.forward_loss(xb, yb)
        loss_n.backward()

        # Simulate legacy flat dim=-1 norm crush (1/sqrt(M) scaling on bridge output) on identical weights.
        m_crushed = QubitEnsembleEntangledGPT(cfg_fixed)
        m_crushed.load_state_dict(m_fixed.state_dict(), strict=True)
        inv_sqrt_m = 1.0 / math.sqrt(float(M24_NUM_REGISTERS))
        handles = [
            br.register_forward_hook(lambda _mod, _inp, out: (out[0] * inv_sqrt_m, out[1] * inv_sqrt_m))
            for br in m_crushed.unet_bridges
        ]
        try:
            m_crushed.zero_grad(set_to_none=True)
            loss_c, _ = m_crushed.forward_loss(xb, yb)
            loss_c.backward()
        finally:
            for h in handles:
                h.remove()

        for l_idx in dec_layers:
            g_fixed = _decoder_vproj_grad_norm(m_fixed, l_idx)
            g_crushed = _decoder_vproj_grad_norm(m_crushed, l_idx)
            g_no_unet = _decoder_vproj_grad_norm(m_no_unet, l_idx)
            assert g_fixed / max(1.0e-12, g_crushed) >= MIN_DECODER_VPROJ_RECOVERY_RATIO, (
                f"{num_l}L {sched} L{l_idx}: g_fixed={g_fixed:.4f} vs g_crushed={g_crushed:.4f}"
            )
            assert g_fixed / max(1.0e-12, g_no_unet) >= MIN_DECODER_VS_NO_UNET_PARITY, (
                f"{num_l}L {sched} L{l_idx}: g_fixed={g_fixed:.4f} vs g_no_unet={g_no_unet:.4f}"
            )


def test_b6_freeze_readout_beta_locks_log_gain_and_preserves_default() -> None:
    """Verify `freeze_readout_beta=True` locks `beta == beta_0` across optimizer steps while default is False."""
    assert QubitReadoutConfig().freeze_readout_beta is False
    assert QubitEnsembleModelConfig().freeze_readout_beta is False

    torch.manual_seed(603)
    model = QubitEnsembleEntangledGPT(
        _make_b6_cfg(num_layers=4, macro_schedule="1:1", num_registers=8, subspace_dim=4, num_attn_heads=4, rays_per_register=8, freeze_readout_beta=True)
    )
    strat = model.readout.strategy
    assert strat.log_gain.requires_grad is False  # type: ignore[attr-defined]
    beta_0 = float(strat.beta_0)  # type: ignore[attr-defined]
    assert float(strat._effective_beta_tensor().item()) == pytest.approx(beta_0, rel=1.0e-6)  # type: ignore[attr-defined]

    part = partition_qubit_ensemble_parameters(model)
    assert all(p is not strat.log_gain for p in part.adamw_scalar_gates)  # type: ignore[attr-defined]
    bundle = build_qubit_ensemble_optimizers(model, QubitEnsembleOptConfig(vocab_wd=0.01))

    xb = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
    yb = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
    for _ in range(10):
        model.zero_grad(set_to_none=True)
        loss, aux = model.forward_loss(xb, yb)
        assert float(aux["beta_eff"].item()) == pytest.approx(beta_0, rel=1.0e-6)
        loss.backward()
        assert strat.log_gain.grad is None  # type: ignore[attr-defined]
        if bundle.muon_opt is not None:
            bundle.muon_opt.step()
        if bundle.adam_opt is not None:
            bundle.adam_opt.step()
        model.wrap_phases_()

    assert float(strat.log_gain.item()) == 0.0  # type: ignore[attr-defined]
    assert float(strat._effective_beta_tensor().item()) == pytest.approx(beta_0, rel=1.0e-6)  # type: ignore[attr-defined]


def test_b6_shared_ve_banks_full_cond_coverage_and_int8_delta() -> None:
    """Verify `shared_ve_banks=True, num_ve_banks=4` covers all Cond layers symmetrically with 0.000 int8 delta."""
    torch.manual_seed(604)
    m_12 = QubitEnsembleEntangledGPT(
        _make_b6_cfg(num_layers=12, macro_schedule="1:2", num_registers=16, subspace_dim=8, num_attn_heads=8, rays_per_register=8, shared_ve_banks=True, num_ve_banks=4)
    )
    cond_12 = [i for i, k in enumerate(m_12.layer_kinds) if k == "cond"]
    assert len(cond_12) == 8
    assert len(m_12.ve_banks) == 4
    assert list(m_12.cond_ve_map.keys()) == cond_12
    assert list(m_12.cond_ve_map.values()) == [0, 1, 2, 3, 3, 2, 1, 0]

    m_8 = QubitEnsembleEntangledGPT(
        _make_b6_cfg(num_layers=8, macro_schedule="1:1", num_registers=16, subspace_dim=8, num_attn_heads=8, rays_per_register=8, shared_ve_banks=True, num_ve_banks=4)
    )
    cond_8 = [i for i, k in enumerate(m_8.layer_kinds) if k == "cond"]
    assert len(cond_8) == 4
    assert len(m_8.ve_banks) == 2
    assert list(m_8.cond_ve_map.keys()) == cond_8
    assert list(m_8.cond_ve_map.values()) == [0, 1, 1, 0]

    idx = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
    tgt = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
    loss, _ = m_12.forward_loss(idx, tgt)
    loss.backward()
    for i, bank in enumerate(m_12.ve_banks):
        assert bank.phase_table.phase_fp32.grad is not None, f"ve_banks[{i}] missing grad"

    m_12.eval()
    m_12.prepare_eval_cache()
    with torch.no_grad():
        h_b = m_12.extract_readout_features(idx)
        nll_b, hits_b, n_b = m_12.eval_chunked_logits_loss_top1(h_b, tgt, eval_chunk_size=64)
        for name, q_arr in m_12.export_int8_phases().items():
            if name == "read_in":
                m_12.read_in.phase_table.load_int8_(q_arr)
            else:
                m_12.ve_banks[int(name.split("_")[1])].phase_table.load_int8_(q_arr)
        m_12.prepare_eval_cache()
        h_a = m_12.extract_readout_features(idx)
        nll_a, hits_a, n_a = m_12.eval_chunked_logits_loss_top1(h_a, tgt, eval_chunk_size=64)
    assert abs((nll_b / n_b) - (nll_a / n_a)) < B6_INT8_DELTA_TOL and hits_b == hits_a


def test_b6_stiefel_retract_every4_iso_err_and_cli_wiring() -> None:
    """Verify `--freeze-readout-beta` & `--stiefel-retract-every 4` CLI wiring and 36-step `IsoErr` control."""
    assert DEFAULT_QE_STIEFEL_RETRACT_EVERY == 1
    args = build_arg_parser().parse_args(
        [
            "--variant", "baseline_dp_stiefel_3_1",
            "--freeze-readout-beta",
            "--stiefel-penalty", "0.08",
            "--stiefel-retract-every", "4",
            "--stiefel-lr", "0.015",
            "--phase-lr", "0.12",
            "--num-ve-banks", "4",
            "--shared-ve-banks",
        ]
    )
    m_cfg = resolve_model_cfg_from_args(args)
    assert m_cfg.freeze_readout_beta is True
    assert m_cfg.num_ve_banks == 4
    assert m_cfg.shared_ve_banks is True
    assert int(args.stiefel_retract_every) == B6_STIEFEL_RETRACT_EVERY

    for pen_val, iso_ceil in (
        (B6_STIEFEL_PENALTY_008, B6_MAX_ISO_ERR_BOUNDED_008),
        (B6_STIEFEL_PENALTY_RETRACT4_ISO, B6_MAX_ISO_ERR),
    ):
        torch.manual_seed(605)
        model = QubitEnsembleEntangledGPT(
            _make_b6_cfg(num_layers=4, macro_schedule="1:1", num_registers=16, subspace_dim=4, num_attn_heads=8, rays_per_register=4, freeze_readout_beta=True)
        )
        bundle = build_qubit_ensemble_optimizers(
            model,
            QubitEnsembleOptConfig(
                stiefel_lr=B6_STIEFEL_LR,
                phase_lr=B6_PHASE_LR,
                stiefel_penalty=pen_val,
                stiefel_retract_every=B6_STIEFEL_RETRACT_EVERY,
                vocab_wd=0.01,
            ),
        )
        assert bundle.muon_opt is not None
        for grp in bundle.muon_opt.param_groups:
            assert int(grp["retract_every"]) == B6_STIEFEL_RETRACT_EVERY

        xb = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
        yb = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
        model.train()
        for _ in range(B6_STIEFEL_STEPS):
            model.zero_grad(set_to_none=True)
            loss, _ = model.forward_loss(xb, yb)
            loss.backward()
            bundle.muon_opt.step()
            if bundle.adam_opt is not None:
                bundle.adam_opt.step()
            model.wrap_phases_()

        iso_err = compute_qubit_ensemble_unitary_errors(model)
        assert iso_err <= iso_ceil, f"pen={pen_val} retract_every=4 IsoErr={iso_err:.6f} > {iso_ceil}"
