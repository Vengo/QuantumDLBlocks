"""CPU Unit, Parity, Purity, Optimizer, EMA, & Benchmark Tests (`Wave 102` / `M2`)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
from torch.utils.flop_counter import FlopCounterMode

from qdlblocks.benchmarks.autograd_efficiency_auditor import (
    OpCountingDispatchMode,
    StrictQuantumDispatchMode,
)
from qdlblocks.layers import (
    FactoredReadoutConfig,
    Int8EquatorialPhaseTable,
    QubitEnsembleReadout,
    QubitReadoutConfig,
    TEBDBrickworkConfig,
    TEBDBrickworkLayer,
    Wave102UnboundedFactoredReadout,
    from_product_registers,
)
from qdlblocks.optim import (
    StiefelMuon,
    Wave102CPUEmaOffloader,
    Wave102OptimConfig,
    Wave102XLAStiefelMuon,
    blend_wave102_spectral_soup,
    build_wave102_xla_optimizers,
    compute_beta_lr_multiplier,
    partition_wave102_parameters,
    preallocate_optimizer_buffers_,
    step_optimizers_in_graph_,
)
from scripts.bench_wave102_pallas_mfu import (
    PallasBenchModelConfig,
    _Wave102PallasBenchModel,
    _evaluate_p10_gate,
    measure_cpu_flop_counter,
    run_purity_and_int8_self_check,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
REPO_ROOT: Path = Path(__file__).resolve().parents[1]
TINY_D_C: int = 32
TINY_D_RI: int = 64
TINY_PROJ_DIM: int = 16
TINY_VOCAB: int = 120
TINY_VOCAB_PAD: int = 128
TINY_BOS_ID: int = 119
PARITY_ATOL_FP32: float = 1.0e-4
UNITARY_TOL: float = 1.0e-5


def _make_toy_tebd_model() -> nn.Module:
    """Build a minimal pure-quantum model pairing `TEBDBrickworkLayer` + `Wave102UnboundedFactoredReadout`."""

    class _TinyTEBDReadoutNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.phase_table = Int8EquatorialPhaseTable(TINY_VOCAB_PAD, 32)
            self.tebd = TEBDBrickworkLayer(
                TEBDBrickworkConfig(num_registers=8, subspace_dim=4, bond_dim=2, unitary_mode="stiefel")
            )
            self.proj = nn.Linear(32, TINY_D_RI, bias=False)
            self.readout = Wave102UnboundedFactoredReadout(
                FactoredReadoutConfig(
                    d_model_ri=TINY_D_RI,
                    proj_dim=TINY_PROJ_DIM,
                    vocab_size=TINY_VOCAB,
                    vocab_pad=TINY_VOCAB_PAD,
                    chunk_tokens=16,
                )
            )

        def forward_loss(self, idx: Tensor, tgt: Tensor) -> Tensor:
            phi = self.phase_table(idx)
            mps = from_product_registers(
                torch.cos(phi).view(idx.size(0), idx.size(1), 8, 4),
                torch.sin(phi).view(idx.size(0), idx.size(1), 8, 4),
                bond_dim=2,
            )
            out_re, _, _ = self.tebd(mps.sites_re, mps.sites_im, compute_diagnostics=False)
            flat = torch.cat([s[..., 0, :, 0] for s in out_re], dim=-1)
            h_ri = self.proj(flat)
            return self.readout.forward_loss(h_ri, tgt)

    return _TinyTEBDReadoutNet()


def test_p1_unbounded_sharpness_math_stability_and_validation() -> None:
    """Verify `FactoredReadoutConfig` validation, `beta_0` invariance, asymptotic slope, and BF16 extremes."""
    with pytest.raises(ValueError):
        FactoredReadoutConfig(beta_floor_ratio=0.0)
    with pytest.raises(ValueError):
        FactoredReadoutConfig(beta_floor_ratio=1.0)
    with pytest.raises(ValueError):
        FactoredReadoutConfig(beta_slope=0.0)
    with pytest.raises(ValueError):
        FactoredReadoutConfig(vocab_size=256, vocab_pad=128)
    with pytest.raises(ValueError):
        FactoredReadoutConfig(d_model_ri=64, proj_dim=128)

    expected_b0 = 0.50 * math.sqrt(256.0)
    for p_dim in (0, 32, 64):
        ro = Wave102UnboundedFactoredReadout(
            FactoredReadoutConfig(d_model_ri=256, proj_dim=p_dim, vocab_size=120, vocab_pad=128)
        )
        assert abs(float(ro.compute_beta_eff().detach()) - expected_b0) < 1.0e-4

    ro = Wave102UnboundedFactoredReadout(
        FactoredReadoutConfig(d_model_ri=256, proj_dim=32, vocab_size=120, vocab_pad=128)
    )
    with torch.no_grad():
        ro.b_raw.fill_(50.0)
    be = ro.compute_beta_eff()
    be.backward()
    expected_slope = 2.0 * 0.50 * expected_b0 * (1.0 - 0.125)
    assert ro.b_raw.grad is not None
    assert abs(float(ro.b_raw.grad.detach()) - expected_slope) / expected_slope < 1.0e-3

    with torch.no_grad():
        ro.b_raw.fill_(-1.0e4)
    assert float(ro.compute_beta_eff().detach()) > 0.0
    with torch.no_grad():
        ro.b_raw.fill_(1.0e4)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        be_hi = ro.compute_beta_eff()
    assert torch.isfinite(be_hi) and float(be_hi.detach()) > 1000.0

    # Regression check: backward across extreme negative/positive b_raw (including >= 8192.0 cancellation threshold)
    # and b_raw == 0.0 in both float32 and CPU bfloat16 autocast must yield finite, accurate gradients.
    slope_amp = 0.50 * expected_b0 * (1.0 - 0.125)
    for use_bf16 in (False, True):
        for b_val in (-1.0e6, -1.0e4, -8192.0, -1.0, 0.0, 1.0, 8190.0, 8192.0, 1.0e4):
            ro.zero_grad(set_to_none=True)
            with torch.no_grad():
                ro.b_raw.fill_(b_val)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                be_val = ro.compute_beta_eff()
            assert torch.isfinite(be_val) and float(be_val.detach()) > 0.0
            be_val.backward()
            assert ro.b_raw.grad is not None and torch.isfinite(ro.b_raw.grad)
            if b_val == 0.0:
                assert abs(float(ro.b_raw.grad.detach()) - slope_amp) / slope_amp < 1.0e-5
            elif b_val >= 8190.0:
                assert abs(float(ro.b_raw.grad.detach()) - expected_slope) / expected_slope < 1.0e-3


def test_p2_factored_readout_orthonormality_chunk_parity_mask_and_compile() -> None:
    """Verify `u_out` orthonormality, chunked parity, padding invariance, `proj_dim=0`, and `aot_eager`."""
    torch.manual_seed(7)
    cfg_a = FactoredReadoutConfig(d_model_ri=TINY_D_RI, proj_dim=TINY_PROJ_DIM, vocab_size=TINY_VOCAB, vocab_pad=TINY_VOCAB_PAD, chunk_tokens=4)
    cfg_b = FactoredReadoutConfig(d_model_ri=TINY_D_RI, proj_dim=TINY_PROJ_DIM, vocab_size=TINY_VOCAB, vocab_pad=TINY_VOCAB_PAD, chunk_tokens=128)
    ro_a = Wave102UnboundedFactoredReadout(cfg_a)
    ro_b = Wave102UnboundedFactoredReadout(cfg_b)
    ro_b.load_state_dict(ro_a.state_dict(), strict=True)

    assert ro_a.u_out is not None
    gram = ro_a.u_out.detach().t() @ ro_a.u_out.detach()
    eye = torch.eye(TINY_PROJ_DIM)
    assert float((gram - eye).norm()) < UNITARY_TOL

    h_a = torch.randn((2, 8, TINY_D_RI), dtype=torch.float32, requires_grad=True)
    h_b = h_a.detach().clone().requires_grad_(True)
    tgt = torch.randint(0, TINY_VOCAB, (2, 8))
    loss_a = ro_a.forward_loss(h_a, tgt)
    loss_b = ro_b.forward_loss(h_b, tgt)
    assert abs(float(loss_a.detach()) - float(loss_b.detach())) < PARITY_ATOL_FP32
    loss_a.backward()
    loss_b.backward()
    assert h_a.grad is not None and h_b.grad is not None
    assert float((h_a.grad - h_b.grad).abs().max()) < PARITY_ATOL_FP32

    with torch.no_grad():
        l0 = float(ro_b.forward_loss(h_a.detach(), tgt, eval_mode=True))
        ro_b.w_sub[TINY_VOCAB:].fill_(99.0)
        l1 = float(ro_b.forward_loss(h_a.detach(), tgt, eval_mode=True))
    assert abs(l0 - l1) == 0.0

    ro_dense = Wave102UnboundedFactoredReadout(
        FactoredReadoutConfig(d_model_ri=TINY_D_RI, proj_dim=0, vocab_size=TINY_VOCAB, vocab_pad=TINY_VOCAB_PAD)
    )
    assert ro_dense.u_out is None
    compiled_fn = torch.compile(ro_a.forward_loss, backend="aot_eager", fullgraph=True, dynamic=False)
    loss_c = compiled_fn(h_a.detach().clone().requires_grad_(True), tgt)
    loss_c.backward()
    assert torch.isfinite(loss_c.detach())

    # Compare baseline QubitEnsembleReadout reference signature exists & constructs cleanly
    qe_ro = QubitEnsembleReadout(QubitReadoutConfig(subspace_dim=4, num_registers=8, vocab_size=TINY_VOCAB_PAD, valid_vocab_size=TINY_VOCAB))
    assert qe_ro.cfg.valid_vocab_size == TINY_VOCAB


def test_p8_int8_ste_unit_norm_zero_row_and_fp8_fallback() -> None:
    """Verify INT8 STE unit-L2 norms, zero-row safety, padding invariance, and CPU FP8 fallback."""
    torch.manual_seed(11)
    ro = Wave102UnboundedFactoredReadout(
        FactoredReadoutConfig(
            d_model_ri=TINY_D_RI,
            proj_dim=TINY_PROJ_DIM,
            vocab_size=TINY_VOCAB,
            vocab_pad=TINY_VOCAB_PAD,
            chunk_tokens=17,
            enable_cuda_fp8=True,
            enable_int8_ste=True,
        )
    )
    with torch.no_grad():
        ro.w_sub[0].zero_()
        ro.w_sub[TINY_VOCAB:].fill_(-50.0)
    w_eff = ro.normalized_vocab_weights()
    norms_nz = w_eff[1:TINY_VOCAB].detach().norm(dim=-1)
    assert float((norms_nz - 1.0).abs().max()) < 1.0e-3
    assert float(w_eff[0].detach().abs().max()) == 0.0
    assert float(w_eff[TINY_VOCAB:].detach().abs().max()) == 0.0

    h_ri = torch.randn((1, 17, TINY_D_RI), dtype=torch.bfloat16, requires_grad=True)
    tgt = torch.randint(0, TINY_VOCAB, (1, 17))
    with StrictQuantumDispatchMode() as guard:
        loss = ro.forward_loss(h_ri, tgt)
        loss.backward()
    assert not guard.forbidden_hits()
    assert not guard.complex_alloc_ops
    assert ro.w_sub.grad is not None and torch.isfinite(ro.w_sub.grad).all()


def test_p0b_partition_joint_complex_polarexpress_and_graph_step() -> None:
    """Verify 100% parameter partition with `TEBDBrickworkLayer`, `U(1)` equivariance, and graph optimizer parity."""
    torch.manual_seed(19)
    model = _make_toy_tebd_model()
    part = partition_wave102_parameters(model)
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    part_ids = {id(p) for grp in part.values() for p in grp}
    assert part_ids == trainable_ids
    assert any(p is model.readout.u_out for p in part["real_unitary_matrices"])

    bundle = build_wave102_xla_optimizers(model, Wave102OptimConfig(compile_tpu=False))
    assert isinstance(bundle["muon"], Wave102XLAStiefelMuon)
    # Cross-check compatibility with legacy StiefelMuon parameter group inspection
    sm_ref = StiefelMuon([model.readout.u_out], lr=0.01)
    assert len(sm_ref.param_groups) == 1

    # Joint-Complex PolarExpress U(1) phase equivariance check
    g_re = torch.randn((2, 8, 8))
    g_im = torch.randn((2, 8, 8))
    theta = 0.73
    c_t, s_t = math.cos(theta), math.sin(theta)
    from qdlblocks.optim.wave102_xla_optimizers import _polar_express_complex_xla

    ur0, ui0 = _polar_express_complex_xla(g_re, g_im)
    ur1, ui1 = _polar_express_complex_xla(c_t * g_re - s_t * g_im, s_t * g_re + c_t * g_im)
    exp_r, exp_i = c_t * ur0 - s_t * ui0, s_t * ur0 + c_t * ui0
    assert float((ur1 - exp_r).abs().max()) < 1.0e-4
    assert float((ui1 - exp_i).abs().max()) < 1.0e-4

    # Verify step_optimizers_in_graph_ executes cleanly without None grad errors
    preallocate_optimizer_buffers_(model, bundle["muon"], bundle["adamw"])
    idx = torch.randint(0, TINY_VOCAB, (2, 8))
    tgt = torch.randint(0, TINY_VOCAB, (2, 8))
    loss = model.forward_loss(idx, tgt)
    loss.backward()
    step_optimizers_in_graph_(model, bundle["muon"], bundle["adamw"], torch.tensor(1.0), torch.tensor(0.0))
    assert float(model.readout.b_raw.detach()) == 0.0


def test_p1_beta_freeze_ramp_boundary_and_p3_ema_and_soup() -> None:
    """Verify `beta_raw` freeze/ramp schedule, CPU `bfloat16`-staged $S^1$ EMA, and spectral soup."""
    cfg = Wave102OptimConfig(beta_freeze_steps=100, beta_ramp_steps=400, compile_tpu=False)
    assert compute_beta_lr_multiplier(0, cfg) == 0.0
    assert compute_beta_lr_multiplier(100, cfg) == 0.0
    assert abs(compute_beta_lr_multiplier(101, cfg) - 0.2525) < 1.0e-6
    assert abs(compute_beta_lr_multiplier(250, cfg) - 0.625) < 1.0e-6
    assert compute_beta_lr_multiplier(400, cfg) == 1.0
    deg_cfg = Wave102OptimConfig(beta_freeze_steps=10, beta_ramp_steps=5, compile_tpu=False)
    assert compute_beta_lr_multiplier(11, deg_cfg) == 1.0

    model = _make_toy_tebd_model()
    with torch.no_grad():
        model.phase_table.phase_fp32.fill_(math.pi - 1.0e-4)
    ema = Wave102CPUEmaOffloader(model, cfg=cfg, tokens_per_step=1024.0)
    assert ema.start_frac == 0.0
    assert ema.update(step=1, total_steps=32) is False
    assert ema.update(step=16, total_steps=32) is True
    with torch.no_grad():
        model.phase_table.phase_fp32.fill_(-math.pi + 1.0e-4)
    assert ema.update(step=32, total_steps=32) is True
    assert all(t.device.type == "cpu" for t in ema.cpu_shadow_tensors())
    with ema.average_parameters(slot="blend"):
        assert torch.isfinite(model.phase_table.phase_fp32).all()
        assert float(torch.cos(model.phase_table.phase_fp32.detach()).mean()) < -0.90

    q_a, _ = torch.linalg.qr(torch.randn((16, 16)))
    q_b, _ = torch.linalg.qr(torch.randn((16, 16)))
    sd_a = {"blk.w": q_a, "pt.phase_fp32": torch.full((8, 4), 3.10)}
    sd_b = {"blk.w": q_b, "pt.phase_fp32": torch.full((8, 4), -3.10)}
    blended, metrics = blend_wave102_spectral_soup(sd_a, sd_b, alpha=0.5)
    assert metrics["mean_trunk_sv_shrinkage_rescued"] > 0.0
    assert float(torch.cos(blended["pt.phase_fp32"]).mean()) < -0.90


def test_m2_bench_purity_flop_parity_ast_and_p10_gate() -> None:
    """Verify M2 bench purity, `< 1.0%` `FlopCounterMode` parity, AST constraints, and `P10` trigger logic."""
    cfg = PallasBenchModelConfig(
        complex_dim=64,
        num_layers=2,
        num_heads=1,
        ve_num_phases=16,
        bipartite_mat_dim=4,
        vocab_pad=256,
        valid_vocab_size=240,
        bos_token_id=239,
        readout_proj_dim=32,
        readout_chunk_tokens=32,
        block_q=32,
        block_k=32,
        use_pallas=False,
        bfloat16_weights=False,
    )
    purity = run_purity_and_int8_self_check(cfg)
    assert purity["op_purity_passed"] is True
    assert purity["int8_delta_max"] == 0.0
    assert purity["hot_step_item_syncs"] == 0

    fc_res = measure_cpu_flop_counter(cfg, micro_batch=1, seq_len=64)
    assert fc_res["flop_parity_rel_err_pct"] < 1.0

    # Verify OpCountingDispatchMode and FlopCounterMode on _Wave102PallasBenchModel
    m = _Wave102PallasBenchModel(cfg)
    x = torch.randint(0, 238, (1, 32))
    y = torch.randint(0, 238, (1, 32))
    with OpCountingDispatchMode() as op_m, FlopCounterMode(display=False) as fc_m:
        loss = m.forward_loss(x, y)
        loss.backward()
    assert fc_m.get_total_flops() > 0 and sum(op_m.op_counts.values()) > 0

    # Verify P10 gate only triggers on TPU failure
    assert _evaluate_p10_gate({"device": "tpu:0", "mfu_pct": 36.2, "compile_wall_s": 90.0})["p10_triggered"] is False
    assert _evaluate_p10_gate({"device": "tpu:0", "mfu_pct": 34.9, "compile_wall_s": 90.0})["p10_triggered"] is True
    assert _evaluate_p10_gate({"device": "tpu:0", "mfu_pct": 42.0, "compile_wall_s": 305.0})["p10_triggered"] is True
    assert _evaluate_p10_gate({"device": "cpu", "mfu_pct": 0.1, "compile_wall_s": 1.0})["p10_triggered"] is False

    # AST scan across M2 deliverables for forbidden host syncs/traps
    for rel in (
        "src/qdlblocks/layers/wave102_unbounded_factored_readout.py",
        "src/qdlblocks/optim/wave102_xla_optimizers.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "tpu.synchronize" not in src
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        assert sub.func.attr not in ("item", "cpu", "bincount"), f"{rel}:{node.name} has {sub.func.attr}"
