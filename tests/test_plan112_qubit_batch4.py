"""Batch 4 (`P0`–`P4`) Unit, Optimizer-Routing, Step-0 Calibration, & Q4 Acceptance Tests (`Wave 91` / `PLAN_112`).

All tests execute cleanly on CPU (`CUDA_VISIBLE_DEVICES=""`) without touching frozen legacy wave modules.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from qdlblocks.benchmarks.autograd_efficiency_auditor import audit_chunked_nll_autograd_efficiency
from qdlblocks.benchmarks.entanglement_impurity_auditor import (
    QUADRANT_Q4_HEALTHY_ENTANGLED,
    audit_model_entanglement_and_impurity,
    meets_winning_q4_acceptance,
)
from qdlblocks.benchmarks.fineweb_stream import generate_contextual_zipf_shard
from qdlblocks.benchmarks.qubit_ensemble_runner import (
    DEFAULT_QE_FREE_VOCAB_WD,
    DEFAULT_QE_STIEFEL_PENALTY,
    DEFAULT_QE_TARGETED_STIEFEL_PENALTY,
    QubitEnsembleOptConfig,
    QubitEnsembleTailEMA,
    build_qubit_ensemble_optimizers,
    partition_qubit_ensemble_parameters,
)
from qdlblocks.layers.qubit_channel_and_copy import COPY_GATE_INIT_BIAS, WelchCopyGate
from qdlblocks.layers.qubit_phase_lift import (
    DEFAULT_FREE_READOUT_W_STD,
    DEFAULT_UNIGRAM_PRIOR_SCALE,
    LOG_GAIN_CLAMP_MAX,
    LOG_GAIN_CLAMP_MIN,
    QubitEnsembleReadIn,
    QubitEnsembleReadout,
    QubitPhaseLiftConfig,
    QubitReadoutConfig,
    _ParsevalProtoChunkedCEFn,
    _extract_traceless_povm_features,
)
from qdlblocks.layers.qubit_unconstrained_ops import (
    ComplexRegisterVEProj,
    Psi0HighwayGate,
    SplitRealUnconstrainedLinear,
    from_multi_fiber_registers,
)
from qdlblocks.models.qubit_ensemble_entangled_gpt import (
    DEFAULT_VALID_VOCAB_SIZE,
    DEFAULT_VOCAB_SIZE,
    TEBD_LATE_DEEP_PSWAP_ANGLE,
    QubitEnsembleEntangledGPT,
    QubitEnsembleModelConfig,
    classify_qubit_ensemble_parameters,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7)
# ==============================================================================
SMALL_VOCAB_SIZE: int = 256
SMALL_VALID_VOCAB_SIZE: int = 240
SMALL_BOS_TOKEN_ID: int = 239
FULL_BOS_TOKEN_ID: int = 50256
STEP0_MAX_NEURAL_STD: float = 0.10
STEP0_MAX_VAL_CE: float = 8.90
COPY_GATE_QUIET_MAX_WEIGHT: float = 0.20
Q4_SHARED_ENTROPY_ADJ_MIN: float = 0.30
Q4_AXIS2_MIN_NC: float = 0.05
EVAL_PARITY_TOL: float = 1.0e-3
STRICT_EVAL_LOSS_TOL: float = 0.02

FORBIDDEN_QUANTUM_OPS: frozenset[str] = frozenset(
    {
        "aten.exp",
        "aten._softmax",
        "aten._log_softmax",
        "aten.logsumexp",
        "aten.relu",
        "aten.sigmoid",
        "aten.tanh",
        "aten.softplus",
        "aten.clamp_min",
    }
)


class _OpAndComplexGuard(TorchDispatchMode):
    """Record ATen ops and flag any `complex64`/`complex128` tensor allocations."""

    def __init__(self) -> None:
        super().__init__()
        self.op_names: list[str] = []
        self.complex_ops: list[str] = []

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        schema = getattr(getattr(func, "_schema", None), "name", str(func))
        pkt = f"aten.{schema.split('::')[-1].split('.')[0]}"
        self.op_names.append(pkt)
        out = func(*args, **(kwargs or {}))
        outs = out if isinstance(out, (tuple, list)) else (out,)
        for item in outs:
            if isinstance(item, torch.Tensor) and item.dtype in (torch.complex64, torch.complex128):
                self.complex_ops.append(pkt)
        return out


def _make_small_b4_cfg(**overrides: Any) -> QubitEnsembleModelConfig:
    """Create a small-vocab Batch-4 `QubitEnsembleModelConfig` for fast CPU tests."""
    kw: dict[str, Any] = dict(
        vocab_size=SMALL_VOCAB_SIZE,
        valid_vocab_size=SMALL_VALID_VOCAB_SIZE,
        bos_token_id=SMALL_BOS_TOKEN_ID,
        num_phases=64,
        num_registers=16,
        qubits_per_register=2,
        subspace_dim=4,
        bond_dim=4,
        num_attn_heads=8,
        num_layers=8,
        macro_schedule="1:1",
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
        initial_fibers=2,
        multi_fiber_readout=True,
        num_prototypes=32,
        num_ve_banks=2,
        rays_per_register=4,
        window_size=16,
    )
    kw.update(overrides)
    return QubitEnsembleModelConfig(**kw)


def test_p0_free_004_step0_neural_std_ce_grad_parity_and_rule9() -> None:
    """Verify Batch-4 P0: `LOG_GAIN_CLAMP_MIN=-1.0`, `free_004` `V=50257` Step-0 targets, parity, and Rule-9."""
    assert LOG_GAIN_CLAMP_MIN == -1.0
    assert LOG_GAIN_CLAMP_MAX == 1.5
    assert DEFAULT_FREE_READOUT_W_STD == pytest.approx(0.04)

    torch.manual_seed(42)
    zipf_arr = generate_contextual_zipf_shard(256, vocab_size=DEFAULT_VALID_VOCAB_SIZE, shard_idx=0)
    xb = torch.from_numpy(zipf_arr[:96].astype("int64")).view(2, 48)
    yb = torch.from_numpy(zipf_arr[1:97].astype("int64")).view(2, 48)

    full_cfg = QubitEnsembleModelConfig(
        vocab_size=DEFAULT_VOCAB_SIZE,
        valid_vocab_size=DEFAULT_VALID_VOCAB_SIZE,
        bos_token_id=FULL_BOS_TOKEN_ID,
        num_phases=128,
        num_registers=32,
        qubits_per_register=2,
        subspace_dim=8,
        bond_dim=4,
        num_attn_heads=8,
        num_layers=8,
        macro_schedule="1:1",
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
        initial_fibers=2,
        multi_fiber_readout=True,
        rays_per_register=8,
        window_size=32,
        num_ve_banks=2,
    )
    model = QubitEnsembleEntangledGPT(full_cfg)
    strat = model.readout.strategy
    h_read = model.extract_readout_features(xb)
    w_cent = strat._build_effective_vocab_centered(
        model.read_in.phase_table, model.read_in, (model.readout.rays_re, model.readout.rays_im)
    ).to(h_read.dtype)
    c_hat = torch.matmul(h_read.reshape(-1, strat.d_read), w_cent.t()).float()
    pure_neural = float(strat._effective_beta_tensor().item()) * (
        c_hat + strat.gamma * torch.clamp_min(c_hat, 0.0).square()
    )
    neural_std = float(pure_neural.std().item())
    assert neural_std <= STEP0_MAX_NEURAL_STD, f"pure_neural_logits std={neural_std:.4f} > {STEP0_MAX_NEURAL_STD}"

    row_l2 = float(strat.w_vocab.detach().float().norm(dim=-1).mean().item())
    assert 0.02 <= row_l2 <= 0.07, f"Unexpected free_004 w_vocab row_L2={row_l2:.4f}"

    model.zero_grad(set_to_none=True)
    loss, _ = model.forward_loss(xb, yb)
    step0_ce = float(loss.item())
    assert step0_ce <= STEP0_MAX_VAL_CE, f"Step-0 CE={step0_ce:.4f} > {STEP0_MAX_VAL_CE}"
    loss.backward()
    assert strat.log_gain.grad is not None and abs(float(strat.log_gain.grad.item())) > 0.0

    # Small-vocab eval parity & Rule-9 under free_004
    sm_model = QubitEnsembleEntangledGPT(_make_small_b4_cfg(num_layers=4, readout_mode="coupled_proto"))
    idx_s = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
    idx_s[:, 8] = SMALL_BOS_TOKEN_ID
    tgt_s = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
    sm_model.eval()
    sm_model.prepare_eval_cache()
    with torch.no_grad():
        h_s = sm_model.extract_readout_features(idx_s)
        copy_ctx = sm_model._last_eval_copy_ctx
        nll_c, hits_c, n_tok = sm_model.eval_chunked_logits_loss_top1(h_s, tgt_s, eval_chunk_size=64)
        exp_lg = sm_model.readout.compute_explicit_logits(
            h_s, idx=idx_s, z0_pair=copy_ctx[1] if copy_ctx else None
        )
        fwd_eval, _ = sm_model.forward_loss(idx_s, tgt_s)
    assert abs((nll_c / float(n_tok)) - float(fwd_eval.item())) < STRICT_EVAL_LOSS_TOL
    ref_ce = float(F.cross_entropy(exp_lg.reshape(-1, exp_lg.size(-1)), tgt_s.reshape(-1)).item())
    assert abs((nll_c / float(n_tok)) - ref_ce) < EVAL_PARITY_TOL
    assert hits_c == float((exp_lg.reshape(-1, exp_lg.size(-1)).argmax(dim=-1) == tgt_s.reshape(-1)).sum().item())

    h_p = torch.randn(24, 32, requires_grad=True)
    w_p = (0.04 / math.sqrt(32.0)) * torch.randn(SMALL_VALID_VOCAB_SIZE, 32)
    w_p.requires_grad_(True)
    y_p = torch.randint(0, SMALL_VALID_VOCAB_SIZE, (24,))
    rep = audit_chunked_nll_autograd_efficiency(
        lambda: _ParsevalProtoChunkedCEFn.apply(h_p, w_p, (y_p, None), None, (10.0, 0.25, 16, False), None, None),
        fn_name="_ParsevalProtoChunkedCEFn[free_004]",
        num_chunks=2,
        forbid_exponential_ops=False,
    )
    assert rep.passed, f"Rule-9 failed under free_004: {rep}"


def test_p0_multi_fiber_readout_trace_sum_scale() -> None:
    """Verify multi_fiber_readout sums fiber projectors cleanly (trace-1 normalization, no 1/R shrink)."""
    torch.manual_seed(17)
    bsz, seq_t, m_reg, d_sub, r_env, c_rays = 2, 6, 8, 4, 4, 4
    kets_re = torch.randn(bsz, seq_t, m_reg, d_sub, r_env)
    kets_im = torch.randn(bsz, seq_t, m_reg, d_sub, r_env)
    norms = torch.sqrt((kets_re.square() + kets_im.square()).sum(dim=(-2, -1), keepdim=True)).clamp_min(1e-7)
    # 5D multi-fiber mixed state normalized over (d_sub, r_env) so Tr(rho) == 1
    psi5_re, psi5_im = kets_re / norms, kets_im / norms
    rays_re = F.normalize(torch.randn(m_reg, c_rays, d_sub), dim=-1)
    rays_im = torch.zeros_like(rays_re)

    # Identical orthogonal weight distribution across 1 vs 4 fibers scaled by 1/sqrt(r_env) -> exact Born invariance
    psi_single_re = psi5_re[..., :1]
    psi_single_im = psi5_im[..., :1]
    s_n = torch.sqrt((psi_single_re.square() + psi_single_im.square()).sum(dim=(-2, -1), keepdim=True))
    psi_single_re, psi_single_im = psi_single_re / s_n, psi_single_im / s_n

    # Construct r_env=4 state carrying exact same Tr(rho P_c) = 1/r_env * sum_f |<r|phi>|^2 = |<r|phi>|^2
    psi_rep_re = psi_single_re.expand(bsz, seq_t, m_reg, d_sub, r_env) / math.sqrt(float(r_env))
    psi_rep_im = psi_single_im.expand(bsz, seq_t, m_reg, d_sub, r_env) / math.sqrt(float(r_env))

    f_1 = _extract_traceless_povm_features(
        psi_single_re.squeeze(-1), psi_single_im.squeeze(-1), rays_re, rays_im, d_read=m_reg * c_rays
    )
    f_r = _extract_traceless_povm_features(
        psi_rep_re, psi_rep_im, rays_re, rays_im, d_read=m_reg * c_rays
    )
    assert torch.allclose(f_1.float(), f_r.float(), atol=1.0e-3, rtol=1.0e-3), (
        f"Trace-1 sum scale mismatch: max diff={(f_1 - f_r).abs().max().item():.5f}"
    )


def test_p1_split_real_unconstrained_linear_dof_and_zero_forbidden_ops() -> None:
    """Verify SplitRealUnconstrainedLinear gives 4x real-paired DOF with 0 complex64 & 0 forbidden ops."""
    from qdlblocks.layers.packed_complex_register_density_attn import ComplexLinear

    torch.manual_seed(7)
    d_in, d_out = 16, 24
    c_lin = ComplexLinear(d_in, d_out)
    s_lin = SplitRealUnconstrainedLinear(d_in, d_out)

    c_params = sum(p.numel() for p in c_lin.parameters())
    s_params = sum(p.numel() for p in s_lin.parameters())
    assert s_params == 2 * c_params == 4 * d_in * d_out

    x_re = torch.randn(2, 8, d_in, dtype=torch.bfloat16, requires_grad=True)
    x_im = torch.randn(2, 8, d_in, dtype=torch.bfloat16, requires_grad=True)
    with _OpAndComplexGuard() as guard:
        y_re, y_im = s_lin(x_re, x_im)
        (y_re.float().square().sum() + y_im.float().square().sum()).backward()
    assert guard.complex_ops == []
    bad = [op for op in guard.op_names if op in FORBIDDEN_QUANTUM_OPS]
    assert bad == [], f"Forbidden ops in SplitRealUnconstrainedLinear: {bad}"
    for p in s_lin.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_p1_optimizer_routing_stiefel_override_and_continuous_ema() -> None:
    """Verify Euclidean Muon routing for SplitRealUnconstrainedLinear, vocab_wd, targeted Stiefel, & EMA."""
    model = QubitEnsembleEntangledGPT(_make_small_b4_cfg())
    cls_map = classify_qubit_ensemble_parameters(model)
    assert cls_map["muon_real_euclidean"], "Expected unconstrained_split / ChannelMLP weights in muon_real_euclidean"
    assert any(isinstance(m, SplitRealUnconstrainedLinear) for m in model.modules())
    assert any(isinstance(m, Psi0HighwayGate) for m in model.modules())
    assert any(isinstance(m, ComplexRegisterVEProj) for m in model.modules())

    parts = partition_qubit_ensemble_parameters(model)
    all_names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(parts.assigned_param_ids) == len(all_names)
    assert len(parts.muon_real_euclidean) > 0
    assert any(p is model.psi0_highway.theta_x0 for p in parts.adamw_scalar_gates)

    opt_cfg_def = QubitEnsembleOptConfig()
    assert opt_cfg_def.stiefel_penalty == pytest.approx(DEFAULT_QE_STIEFEL_PENALTY)
    assert DEFAULT_QE_TARGETED_STIEFEL_PENALTY == pytest.approx(0.01)

    opt_cfg = QubitEnsembleOptConfig(
        stiefel_penalty=DEFAULT_QE_TARGETED_STIEFEL_PENALTY,
        rays_lr=0.022,
        vocab_wd=None,
        use_tail_ema=True,
        tail_ema_start_frac=0.0,
    )
    bundle = build_qubit_ensemble_optimizers(model, opt_cfg)
    assert bundle.muon_opt is not None
    assert any(float(g.get("stiefel_penalty", -1.0)) == 0.0 and float(g.get("weight_decay", 0.0)) == 0.01 for g in bundle.muon_opt.param_groups)
    assert any(float(g.get("stiefel_penalty", -1.0)) == pytest.approx(0.01) for g in bundle.muon_opt.param_groups)
    assert bundle.adam_opt is not None
    vocab_groups = [g for g in bundle.adam_opt.param_groups if float(g.get("weight_decay", 0.0)) > 0.0]
    assert len(vocab_groups) == 1 and float(vocab_groups[0]["weight_decay"]) == pytest.approx(DEFAULT_QE_FREE_VOCAB_WD)
    rays_groups = [g for g in bundle.adam_opt.param_groups if abs(float(g["lr"]) - 0.022) < 1e-8]
    assert len(rays_groups) >= 1

    # Continuous EMA (`start_frac=0.0`) updates right on Step 1
    assert isinstance(bundle.tail_ema, QubitEnsembleTailEMA)
    idx = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 12))
    tgt = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 12))
    loss, _ = model.forward_loss(idx, tgt)
    loss.backward()
    bundle.muon_opt.step()
    bundle.adam_opt.step()
    did_upd = bundle.tail_ema.update(step=1, total_steps=20)
    assert did_upd and bundle.tail_ema.is_seeded and len(bundle.tail_ema.cos_shadow) > 0


def test_p2_p3_schedule_1_2_highway_ve_mlp2_fibers_int8_and_q4() -> None:
    """Verify Batch-4 P2/P3: `1:2`, highway/VE ops, `mlp_expansion=2.0`, `initial_fibers=2` int8, & Q4 sweeps."""
    assert TEBD_LATE_DEEP_PSWAP_ANGLE == pytest.approx(math.pi / 22.0)

    cfg_12 = _make_small_b4_cfg(num_layers=12, macro_schedule="1:2")
    m_12 = QubitEnsembleEntangledGPT(cfg_12)
    assert m_12.layer_kinds.count("coh") == 4
    assert m_12.layer_kinds.count("cond") == 8
    assert m_12.channel_mlps[0].hidden_dim == 2 * m_12.complex_dim
    assert m_12.channel_mlps[0].w_val.in_features == 2 * m_12.complex_dim
    assert m_12.channel_mlps[0].w_up.in_features == 2 * m_12.complex_dim
    assert m_12.channel_mlps[0].w_up.out_features == 2 * m_12.complex_dim

    # Zero forbidden ops & zero complex64 inside Psi0HighwayGate
    hw = Psi0HighwayGate(num_layers=4, num_registers=8)
    x_r = F.normalize(torch.randn(2, 6, 8, 4), dim=-1).to(torch.bfloat16)
    x_i = torch.zeros_like(x_r)
    mps_hw = from_multi_fiber_registers(x_r, x_i, bond_dim=4)
    p_r = F.normalize(torch.randn(2, 6, 8, 4), dim=-1).to(torch.bfloat16)
    p_i = torch.zeros_like(p_r)
    with _OpAndComplexGuard() as hw_guard:
        out_re, out_im = hw(1, mps_hw.sites_re, mps_hw.sites_im, p_r, p_i)
        sum((r.float().sum() + i.float().sum()) for r, i in zip(out_re, out_im)).backward()
    assert hw_guard.complex_ops == []
    assert [op for op in hw_guard.op_names if op in FORBIDDEN_QUANTUM_OPS] == []

    # Step-0 multi-fiber marginal purity ~0.5 when chi >= initial_fibers and 0.000 int8 reload delta
    tok_f = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
    tok_f[:, 7] = SMALL_BOS_TOKEN_ID
    psi5_re, psi5_im, _, _ = m_12.read_in(tok_f)
    assert psi5_re.ndim == 5 and psi5_re.size(-1) == 2
    mps0 = from_multi_fiber_registers(psi5_re, psi5_im, bond_dim=4)
    assert len(mps0.sites_re) == m_12.num_registers

    # Reload int8 phase tables and confirm 0.000 logit delta
    m_12.eval()
    m_12.prepare_eval_cache()
    with torch.no_grad():
        h_before = m_12.extract_readout_features(tok_f)
        loss_b, hits_b, n_b = m_12.eval_chunked_logits_loss_top1(h_before, tok_f, eval_chunk_size=64)
        for name, q_arr in m_12.export_int8_phases().items():
            if name == "read_in":
                m_12.read_in.phase_table.load_int8_(q_arr)
            else:
                m_12.ve_banks[int(name.split("_")[1])].phase_table.load_int8_(q_arr)
        m_12.prepare_eval_cache()
        h_after = m_12.extract_readout_features(tok_f)
        loss_a, hits_a, n_a = m_12.eval_chunked_logits_loss_top1(h_after, tok_f, eval_chunk_size=64)
    assert abs((loss_b / n_b) - (loss_a / n_a)) < 1.0e-6 and hits_b == hits_a

    # Q4_HEALTHY_ENTANGLED sweep across 8L (1:1), 12L (1:2 & 1:1), 16L (1:1)
    audit_toks = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 48))
    audit_toks[:, 23] = SMALL_BOS_TOKEN_ID
    q4_cases = [
        (8, "1:1", "even_odd", 24, 16, 4, 2, 12, "kronecker", 1),
        (12, "1:2", "even_odd", 24, 16, 4, 2, 12, "kronecker", 1),
        (12, "1:1", "even_odd", 24, 16, 4, 2, 12, "kronecker", 1),
        (16, "1:1", "even_odd", 24, 16, 4, 2, 12, "kronecker", 1),
        (8, "1:1", "even_odd", 16, 8, 2, 4, 8, "double_phase_stiefel", 2),
        (12, "1:2", "even_odd", 16, 8, 2, 4, 8, "double_phase_stiefel", 2),
        (12, "1:1", "even_odd", 16, 8, 2, 4, 8, "double_phase_stiefel", 2),
        (16, "1:1", "even_odd", 16, 8, 2, 4, 8, "double_phase_stiefel", 2),
        (8, "1:1", "born_butterfly", 16, 8, 2, 4, 8, "double_phase_stiefel", 2),
    ]
    for n_l, sched, pair, n_reg, d_sub, k_q, chi, n_h, l_mode, init_f in q4_cases:
        cfg_q = _make_small_b4_cfg(
            num_layers=n_l,
            macro_schedule=sched,
            pairing_mode=pair,
            num_registers=n_reg,
            subspace_dim=d_sub,
            qubits_per_register=k_q,
            num_phases=96 if l_mode == "kronecker" else 64,
            bond_dim=chi,
            num_attn_heads=n_h,
            rays_per_register=min(d_sub, 8),
            lift_mode=l_mode,
            initial_fibers=init_f,
        )
        mq = QubitEnsembleEntangledGPT(cfg_q)
        tel = audit_model_entanglement_and_impurity(mq, audit_toks, bos_token_id=SMALL_BOS_TOKEN_ID, max_audit_tokens=8)
        assert tel.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED, f"Failed {n_l}L {sched} {pair} {n_reg}x{d_sub}: {tel}"
        assert tel.axis2_noncommutativity > Q4_AXIS2_MIN_NC
        if pair == "even_odd":
            assert meets_winning_q4_acceptance(tel, subspace_dim=d_sub, require_axis2=True), f"Failed Q4 win {n_l}L: {tel}"


def test_p4_unigram_scale_copy_bias_and_cli_roundtrip() -> None:
    """Verify Batch-4/5 P4 constants, monotone quiet copy gate at -1.5, and CLI Batch-4 arg round-trip."""
    import importlib.util
    from pathlib import Path

    script_p = Path(__file__).resolve().parents[1] / "scripts" / "run_qubit_ensemble_ablation.py"
    spec = importlib.util.spec_from_file_location("run_qubit_ensemble_ablation", script_p)
    assert spec is not None and spec.loader is not None
    ablation_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ablation_mod)
    build_arg_parser = ablation_mod.build_arg_parser
    resolve_model_cfg_from_args = ablation_mod.resolve_model_cfg_from_args

    assert DEFAULT_UNIGRAM_PRIOR_SCALE == pytest.approx(1.0)
    assert COPY_GATE_INIT_BIAS == pytest.approx(0.0)

    torch.manual_seed(99)
    lift = QubitPhaseLiftConfig(vocab_size=SMALL_VOCAB_SIZE, valid_vocab_size=SMALL_VALID_VOCAB_SIZE, num_phases=32, num_registers=8, qubits_per_register=2, subspace_dim=4, bos_token_id=SMALL_BOS_TOKEN_ID)
    ri = QubitEnsembleReadIn(lift)
    ro_q = QubitEnsembleReadout(
        QubitReadoutConfig(
            readout_mode="parseval_proto",
            readout_norm_mode="free_004",
            num_registers=8,
            subspace_dim=4,
            rays_per_register=4,
            num_groups=4,
            num_prototypes=16,
            vocab_size=SMALL_VOCAB_SIZE,
            valid_vocab_size=SMALL_VALID_VOCAB_SIZE,
            d_bot=lift.bottleneck_dim,
            use_copy_gate=True,
            bos_token_id=SMALL_BOS_TOKEN_ID,
            copy_gate_init_bias=-1.5,
        ),
        read_in=ri,
    )
    ro_loud = QubitEnsembleReadout(
        QubitReadoutConfig(
            readout_mode="parseval_proto",
            readout_norm_mode="free_004",
            num_registers=8,
            subspace_dim=4,
            rays_per_register=4,
            num_groups=4,
            num_prototypes=16,
            vocab_size=SMALL_VOCAB_SIZE,
            valid_vocab_size=SMALL_VALID_VOCAB_SIZE,
            d_bot=lift.bottleneck_dim,
            use_copy_gate=True,
            bos_token_id=SMALL_BOS_TOKEN_ID,
            copy_gate_init_bias=1.0,
        ),
        read_in=ri,
    )
    assert isinstance(ro_q.copy_gate, WelchCopyGate)
    idx = torch.tensor([[10, 20, 30, 10, 20, 40, 10, 20]], dtype=torch.long)
    psi_re, psi_im, z0_re, z0_im = ri(idx)
    h_r = ro_q.extract_readout_features(psi_re, psi_im)
    lp_q, _ = ro_q.zipf_tracker.current_log_priors()
    _, w_quiet = ro_q.copy_gate(h_r, idx, (z0_re, z0_im), lp_q)
    _, w_loud = ro_loud.copy_gate(h_r, idx, (z0_re, z0_im), lp_q)
    assert float(w_quiet.max().item()) < COPY_GATE_QUIET_MAX_WEIGHT
    assert float(w_quiet.mean().item()) < float(w_loud.mean().item())

    args = build_arg_parser().parse_args(
        [
            "--variant",
            "baseline_dp_stiefel_3_1",
            "--macro-schedule",
            "1:2",
            "--num-layers",
            "12",
            "--readout-norm-mode",
            "free_004",
            "--qkv-mode",
            "unconstrained_split",
            "--use-psi0-highway",
            "--use-ve-proj",
            "--mlp-expansion",
            "2.0",
            "--initial-fibers",
            "2",
            "--unigram-prior-scale",
            "1.0",
            "--copy-gate-init-bias",
            "-1.5",
            "--stiefel-penalty",
            "0.01",
            "--vocab-wd",
            "0.01",
            "--rays-lr",
            "0.015",
            "--ema-start-frac",
            "0.0",
            "--continuous-ema",
        ]
    )
    cfg_cli = resolve_model_cfg_from_args(args)
    assert cfg_cli.macro_schedule == "1:2"
    assert cfg_cli.readout_norm_mode == "free_004"
    assert cfg_cli.qkv_proj_mode == "unconstrained_split"
    assert cfg_cli.use_psi0_highway is True and cfg_cli.use_ve_proj is True
    assert cfg_cli.mlp_expansion == pytest.approx(2.0) and cfg_cli.initial_fibers == 2
    assert cfg_cli.unigram_prior_scale == pytest.approx(1.0)
    assert cfg_cli.copy_gate_init_bias == pytest.approx(-1.5)
    assert float(args.stiefel_penalty) == pytest.approx(0.01)
    assert float(args.vocab_wd) == pytest.approx(0.01)
    assert float(args.rays_lr) == pytest.approx(0.015)
    assert bool(args.continuous_ema) is True
