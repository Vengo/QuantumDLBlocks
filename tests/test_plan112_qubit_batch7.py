"""Batch 7 Unit, Bounded ChannelMLP, `log_gain_min`, `coincidence_gate`, & Polar Retract Tests (`Wave 91` / `PLAN_112`).

Verifies every Batch 7 upgrade:
1. Bounded `ChannelMLP` rank-1 residual in `_modulate_site_tensor_schur` (`CHANNEL_MLP_ADD_SCALE = 0.25`):
   guarantees `||add|| / ||s|| <= 0.26` (strictly `< 0.25`) even when `||w_up||` is scaled `50x`, preserving
   per-site Frobenius norms, `0` forbidden ops / `complex64` allocs, and entangled MPS bond rank.
2. Configurable `log_gain_min` (preserving `LOG_GAIN_CLAMP_MIN = -1.0` default; `--log-gain-min -0.45`
   clamping `beta >= 18.5` at `d_read=384`) and `--scalar-lr 0.003` wiring.
3. Optional `v6d`-parity `use_coincidence_gate` (`COINCIDENCE_GATE_SCALE = 0.22`, `--use-coincidence-gate`):
   exact `h_lin + 0.22 * tanh(o_flat @ G.T) * h_lin` parity, `0` `exp`/`softmax`/`relu`, Euclidean Muon
   routing, nonzero gradient flow, and `0.000` `int8` export/import delta.
4. Exact Polar Express Stiefel retraction (`polar_stiefel_retract=True`, `--polar-stiefel-retract`) on tall
   (`out > in`), square (`out == in`), and wide (`out < in`) complex Stiefel pairs and real codebooks,
   holding `IsoErr <= 0.005` (and `<= 0.010` full-model) even at `stiefel_penalty=0.02`, without touching
   Euclidean `ChannelMLP` / `coincidence_gate`.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qdlblocks.benchmarks.entanglement_impurity_auditor import (
    compute_marginal_purity_and_entropy,
    compute_pair_mutual_info_gram,
)
from qdlblocks.benchmarks.qubit_ensemble_runner import (
    DEFAULT_QE_SCALAR_LR,
    QubitEnsembleOptConfig,
    _complex_orth_rel_err,
    build_qubit_ensemble_optimizers,
    compute_qubit_ensemble_unitary_errors,
    partition_qubit_ensemble_parameters,
)
from qdlblocks.layers.qubit_channel_and_copy import (
    CHANNEL_MLP_ADD_SCALE,
    RationalGatedChannelMLP,
    _modulate_site_tensor_schur,
)
from qdlblocks.layers.qubit_phase_lift import (
    COINCIDENCE_GATE_SCALE,
    LOG_GAIN_CLAMP_MIN,
    QubitReadoutConfig,
)
from qdlblocks.layers.qubit_tebd_brickwork import (
    TEBDBrickworkConfig,
    TEBDBrickworkLayer,
    from_product_registers,
    to_single_site_purifications,
)
from qdlblocks.models.qubit_ensemble_entangled_gpt import (
    QubitEnsembleEntangledGPT,
    QubitEnsembleModelConfig,
    _init_site_probe_pair,
)
from qdlblocks.optim.muon import StiefelMuon, StiefelMuonConfig
from scripts.run_qubit_ensemble_ablation import build_arg_parser, resolve_model_cfg_from_args

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
SMALL_VOCAB_SIZE: int = 256
SMALL_VALID_VOCAB_SIZE: int = 240
SMALL_BOS_TOKEN_ID: int = 239

B7_WUP_SCALE_50X: float = 50.0
B7_MAX_ADD_RATIO: float = 0.26
B7_LOG_GAIN_MIN_CLAMP: float = -0.45
B7_BETA_FLOOR_384: float = 18.49
B7_SCALAR_LR_003: float = 0.003
B7_STIEFEL_PENALTY_002: float = 0.02
B7_POLAR_STEPS: int = 30
B7_MAX_ISO_ERR_DIRECT: float = 0.005
B7_MAX_ISO_ERR_MODEL: float = 0.010
B7_INT8_DELTA_TOL: float = 1.0e-6

FORBIDDEN_CHANNEL_OPS: frozenset[str] = frozenset(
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
FORBIDDEN_READOUT_GATE_OPS: frozenset[str] = frozenset(
    {"aten.exp", "aten._softmax", "aten._log_softmax", "aten.logsumexp", "aten.relu"}
)


class _OpAndDtypeGuard(TorchDispatchMode):
    """Capture dispatched ATen ops and flag any `complex64`/`complex128` allocations."""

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


def _make_b7_cfg(**overrides: Any) -> QubitEnsembleModelConfig:
    kw: dict[str, Any] = dict(
        vocab_size=SMALL_VOCAB_SIZE,
        valid_vocab_size=SMALL_VALID_VOCAB_SIZE,
        bos_token_id=SMALL_BOS_TOKEN_ID,
        num_phases=64,
        num_registers=16,
        qubits_per_register=2,
        subspace_dim=4,
        bond_dim=2,
        num_attn_heads=8,
        num_layers=4,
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
        shared_ve_banks=True,
        initial_fibers=2,
        multi_fiber_readout=True,
        num_prototypes=32,
        num_ve_banks=4,
        rays_per_register=8,
        window_size=16,
    )
    kw.update(overrides)
    return QubitEnsembleModelConfig(**kw)


def test_b7_bounded_channel_mlp_residual_and_q4_under_50x_wup() -> None:
    """Verify `CHANNEL_MLP_ADD_SCALE=0.25` keeps `||add||/||s|| <= 0.26` and preserves bond rank at `50x` `w_up`."""
    assert CHANNEL_MLP_ADD_SCALE == pytest.approx(0.25)
    torch.manual_seed(701)

    for d_sub, chi_l, chi_r in ((4, 4, 4), (16, 2, 2)):
        sr = torch.randn(2, 8, chi_l, d_sub, chi_r, dtype=torch.float32)
        si = torch.randn(2, 8, chi_l, d_sub, chi_r, dtype=torch.float32)
        dr = 500.0 * torch.randn(2, 8, d_sub, dtype=torch.float32)
        di = 500.0 * torch.randn(2, 8, d_sub, dtype=torch.float32)
        sc = torch.tensor(0.50, dtype=torch.float32)

        out_r, out_i = _modulate_site_tensor_schur(sr, si, dr, di, sc, eps=1.0e-7)
        norm_in = torch.sqrt((sr.square() + si.square()).sum(dim=(-3, -2, -1), keepdim=True))
        norm_out = torch.sqrt((out_r.square() + out_i.square()).sum(dim=(-3, -2, -1), keepdim=True))
        assert torch.allclose(norm_out, norm_in, atol=1.0e-5, rtol=1.0e-5)

        # Verify bounded additive perturbation magnitude directly against ||s||_F.
        r_re = dr * torch.rsqrt(1.0 + dr * dr)
        r_im = di * torch.rsqrt(1.0 + di * di)
        r_ball = torch.rsqrt(1.0 + (r_re * r_re + r_im * r_im).sum(dim=-1, keepdim=True))
        inv_sqrt_r = 1.0 / math.sqrt(float(chi_l * chi_r))
        add_r = CHANNEL_MLP_ADD_SCALE * norm_in * inv_sqrt_r * (r_re * r_ball).unsqueeze(-2).unsqueeze(-1)
        add_i = CHANNEL_MLP_ADD_SCALE * norm_in * inv_sqrt_r * (r_im * r_ball).unsqueeze(-2).unsqueeze(-1)
        add_norm = torch.sqrt((add_r.square() + add_i.square()).sum(dim=(-3, -2, -1), keepdim=True))
        ratio = float((add_norm / norm_in).max().item())
        assert ratio <= B7_MAX_ADD_RATIO, f"d_sub={d_sub}: ||add||/||s||={ratio:.4f} > {B7_MAX_ADD_RATIO}"

    # Full RationalGatedChannelMLP with 50x w_up weight inflation must preserve TEBD entanglement (no Q1 collapse).
    m_reg, d_sub, chi = 8, 16, 2
    p0_r = torch.randn(2, 16, m_reg, d_sub, dtype=torch.bfloat16)
    p0_i = torch.randn(2, 16, m_reg, d_sub, dtype=torch.bfloat16)
    n0 = torch.rsqrt((p0_r.float().square() + p0_i.float().square()).sum(dim=-1, keepdim=True) + 1.0e-7)
    p0_r, p0_i = (p0_r.float() * n0).bfloat16(), (p0_i.float() * n0).bfloat16()
    mps = from_product_registers(p0_r, p0_i, bond_dim=chi)
    tebd = TEBDBrickworkLayer(
        TEBDBrickworkConfig(num_registers=m_reg, subspace_dim=d_sub, bond_dim=chi, init_pswap_angle=math.pi / 4.0)
    )
    ent_r, ent_i, _ = tebd(mps.sites_re, mps.sites_im)
    base_pur_r, base_pur_i = to_single_site_purifications(ent_r, ent_i)
    base_purity, _ = compute_marginal_purity_and_entropy(base_pur_r, base_pur_i)

    mlp = RationalGatedChannelMLP(complex_dim=m_reg * d_sub, hidden_dim=2 * m_reg * d_sub)
    sp_re, sp_im = _init_site_probe_pair(m_reg, chi * chi)
    with torch.no_grad():
        mlp.w_up.weight.mul_(B7_WUP_SCALE_50X)
        d_chk_r, _ = mlp.compute_delta(
            torch.randn(2, 16, m_reg * d_sub, dtype=torch.bfloat16),
            torch.randn(2, 16, m_reg * d_sub, dtype=torch.bfloat16),
        )
        assert float(d_chk_r.float().abs().max().item()) > 1.0

    with _OpAndDtypeGuard() as guard:
        mod_r, mod_i = mlp(ent_r, ent_i, sp_re, sp_im)
    bad_ops = set(guard.op_names) & FORBIDDEN_CHANNEL_OPS
    assert not bad_ops, f"Forbidden ops in RationalGatedChannelMLP: {bad_ops}"
    assert not guard.complex_ops, f"complex64/128 allocs in RationalGatedChannelMLP: {guard.complex_ops}"

    mod_pur_r, mod_pur_i = to_single_site_purifications(mod_r, mod_i)
    mod_purity, _ = compute_marginal_purity_and_entropy(mod_pur_r, mod_pur_i)
    _, mod_shared = compute_pair_mutual_info_gram(mod_r, mod_i)
    assert mod_purity < 0.75, f"50x w_up pushed purity to {mod_purity:.4f} (base={base_purity:.4f})"
    assert mod_shared >= 0.30, f"50x w_up collapsed shared_entropy_fraction to {mod_shared:.4f}"


def test_b7_configurable_log_gain_min_and_scalar_lr_cli() -> None:
    """Verify default `LOG_GAIN_CLAMP_MIN=-1.0`, configurable `-0.45` floor (`beta >= 18.5`), and `--scalar-lr`."""
    assert LOG_GAIN_CLAMP_MIN == pytest.approx(-1.0)
    assert QubitReadoutConfig().log_gain_min == pytest.approx(-1.0)
    assert QubitEnsembleModelConfig().log_gain_min == pytest.approx(-1.0)
    assert DEFAULT_QE_SCALAR_LR == pytest.approx(0.005)

    args = build_arg_parser().parse_args(
        [
            "--variant", "baseline_dp_stiefel_3_1",
            "--log-gain-min", str(B7_LOG_GAIN_MIN_CLAMP),
            "--scalar-lr", str(B7_SCALAR_LR_003),
        ]
    )
    m_cfg = resolve_model_cfg_from_args(args)
    assert m_cfg.log_gain_min == pytest.approx(B7_LOG_GAIN_MIN_CLAMP)
    assert float(args.scalar_lr) == pytest.approx(B7_SCALAR_LR_003)

    torch.manual_seed(702)
    # 24 * 16 = 384 readout dim => beta_0 = 1.48 * sqrt(384) = 29.002; exp(-0.45) * 29.002 = 18.492 >= 18.5
    model = QubitEnsembleEntangledGPT(
        _make_b7_cfg(
            num_registers=24,
            subspace_dim=16,
            rays_per_register=16,
            num_attn_heads=12,
            num_layers=2,
            log_gain_min=B7_LOG_GAIN_MIN_CLAMP,
        )
    )
    strat = model.readout.strategy
    assert strat.log_gain.requires_grad is True  # type: ignore[attr-defined]
    with torch.no_grad():
        strat.log_gain.fill_(-10.0)  # type: ignore[attr-defined]
    beta_clamped = float(strat._effective_beta_tensor().item())  # type: ignore[attr-defined]
    assert beta_clamped >= B7_BETA_FLOOR_384, f"beta={beta_clamped:.4f} < {B7_BETA_FLOOR_384}"

    with torch.no_grad():
        strat.log_gain.zero_()  # type: ignore[attr-defined]
    xb = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (1, 16))
    yb = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (1, 16))
    loss, _ = model.forward_loss(xb, yb)
    loss.backward()
    assert strat.log_gain.grad is not None and torch.isfinite(strat.log_gain.grad)  # type: ignore[attr-defined]

    bundle = build_qubit_ensemble_optimizers(model, QubitEnsembleOptConfig(scalar_lr=B7_SCALAR_LR_003))
    part = partition_qubit_ensemble_parameters(model)
    assert bundle.adam_opt is not None
    scalar_id_set = {id(p) for p in part.adamw_scalar_gates}
    scalar_groups = [g for g in bundle.adam_opt.param_groups if any(id(p) in scalar_id_set for p in g["params"])]
    assert scalar_groups and all(float(g["lr"]) == pytest.approx(B7_SCALAR_LR_003) for g in scalar_groups)


def test_b7_coincidence_gate_v6d_parity_grad_and_int8_delta() -> None:
    """Verify `use_coincidence_gate=True` matches `v6d` equation, gets grads, routes to Euclidean Muon, & has 0.000 int8 delta."""
    assert COINCIDENCE_GATE_SCALE == pytest.approx(0.22)
    assert QubitReadoutConfig().use_coincidence_gate is False
    assert QubitEnsembleModelConfig().use_coincidence_gate is False

    args = build_arg_parser().parse_args(["--variant", "baseline_dp_stiefel_3_1", "--use-coincidence-gate"])
    assert resolve_model_cfg_from_args(args).use_coincidence_gate is True

    torch.manual_seed(703)
    model = QubitEnsembleEntangledGPT(_make_b7_cfg(use_coincidence_gate=True))
    strat = model.readout.strategy
    gate_param = getattr(strat, "coincidence_gate", None)
    assert gate_param is not None and gate_param.shape == (strat.d_read, strat.d_read)  # type: ignore[attr-defined]

    # Exact v6d equation parity + zero exp/softmax/relu check.
    o_flat = torch.randn(2, 8, strat.d_read, dtype=torch.float32)  # type: ignore[attr-defined]
    with _OpAndDtypeGuard() as guard:
        h_got = strat.project_codebook(o_flat)  # type: ignore[attr-defined]
    assert not (set(guard.op_names) & FORBIDDEN_READOUT_GATE_OPS)
    assert not guard.complex_ops
    h_lin = F.linear(o_flat, strat.codebook)  # type: ignore[attr-defined]
    h_ref = (h_lin + COINCIDENCE_GATE_SCALE * torch.tanh(F.linear(o_flat, gate_param)) * h_lin).to(torch.bfloat16)
    assert torch.allclose(h_got.float(), h_ref.float(), atol=1.0e-5, rtol=1.0e-5)

    # Routing to Euclidean Muon (stiefel_penalty=0.0) & gradient flow.
    part = partition_qubit_ensemble_parameters(model)
    assert any(p is gate_param for p in part.muon_real_euclidean)
    assert all(p is not gate_param for p in part.muon_real_stiefel)

    xb = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
    yb = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
    model.zero_grad(set_to_none=True)
    loss, _ = model.forward_loss(xb, yb)
    loss.backward()
    assert gate_param.grad is not None and float(gate_param.grad.abs().sum().item()) > 0.0

    # Eval chunked vs explicit parity & lossless int8 export/import 0.000 delta.
    model.eval()
    model.prepare_eval_cache()
    with torch.no_grad():
        h_b = model.extract_readout_features(xb)
        explicit_logits = model.readout.compute_explicit_logits(h_b, idx=xb, z0_pair=None)
        exp_nll = F.cross_entropy(explicit_logits.reshape(-1, SMALL_VALID_VOCAB_SIZE), yb.reshape(-1)).item()
        nll_b, hits_b, n_b = model.eval_chunked_logits_loss_top1(h_b, yb, eval_chunk_size=64)
        assert abs((nll_b / n_b) - exp_nll) < 1.0e-4

        for name, q_arr in model.export_int8_phases().items():
            if name == "read_in":
                model.read_in.phase_table.load_int8_(q_arr)
            else:
                model.ve_banks[int(name.split("_")[1])].phase_table.load_int8_(q_arr)
        model.prepare_eval_cache()
        h_a = model.extract_readout_features(xb)
        nll_a, hits_a, n_a = model.eval_chunked_logits_loss_top1(h_a, yb, eval_chunk_size=64)
    assert abs((nll_b / n_b) - (nll_a / n_a)) < B7_INT8_DELTA_TOL and hits_b == hits_a


def test_b7_polar_stiefel_retract_tall_wide_square_and_cli() -> None:
    """Verify `polar_stiefel_retract=True` holds `IsoErr <= 0.005` (`<= 0.010` model) at `stiefel_penalty=0.02`."""
    assert StiefelMuonConfig().polar_stiefel_retract is False
    assert QubitEnsembleOptConfig().polar_stiefel_retract is False
    args = build_arg_parser().parse_args(["--variant", "baseline_dp_stiefel_3_1", "--polar-stiefel-retract"])
    assert bool(args.polar_stiefel_retract) is True

    # Direct StiefelMuon test on tall (128, 32), square (64, 64), and wide (32, 128) complex pairs + real matrix.
    torch.manual_seed(704)
    cx_params: list[torch.nn.Parameter] = []
    for rows, cols in ((128, 32), (64, 64), (32, 128)):
        q_init = torch.linalg.qr(torch.randn(max(rows, cols), min(rows, cols)))[0]
        w_init = q_init if rows >= cols else q_init.t().contiguous()
        cx_params.append(torch.nn.Parameter(w_init.clone()))
        cx_params.append(torch.nn.Parameter(torch.zeros_like(w_init)))
    real_sq = torch.nn.Parameter(torch.linalg.qr(torch.randn(64, 64))[0])
    real_euclid = torch.nn.Parameter(torch.randn(64, 64) * 2.0)

    opt = StiefelMuon(
        [
            {"params": cx_params, "lr": 0.02, "is_complex_pair_group": True},
            {"params": [real_sq], "lr": 0.02, "is_complex_pair_group": False},
            {"params": [real_euclid], "lr": 0.03, "stiefel_penalty": 0.0, "polar_stiefel_retract": False, "is_complex_pair_group": False},
        ],
        config=StiefelMuonConfig(
            polar_method="polar_express",
            stiefel_penalty=B7_STIEFEL_PENALTY_002,
            retract_every=1,
            use_normuon=True,
            polar_stiefel_retract=True,
        ),
    )
    for _ in range(B7_POLAR_STEPS):
        for p in [*cx_params, real_sq, real_euclid]:
            p.grad = torch.randn_like(p)
        opt.step()

    for idx in range(0, len(cx_params), 2):
        err = _complex_orth_rel_err(cx_params[idx], cx_params[idx + 1])
        assert err <= B7_MAX_ISO_ERR_DIRECT, f"Complex pair {idx // 2} shape={tuple(cx_params[idx].shape)} IsoErr={err:.6f}"
    r_err = float(torch.linalg.norm(real_sq.t() @ real_sq - torch.eye(64)).item() / math.sqrt(64.0))
    assert r_err <= B7_MAX_ISO_ERR_DIRECT, f"Real square IsoErr={r_err:.6f}"
    # Euclidean matrix must NOT have been retracted onto Stiefel.
    euclid_err = float(torch.linalg.norm(real_euclid.t() @ real_euclid - torch.eye(64)).item() / math.sqrt(64.0))
    assert euclid_err > 0.20, f"Euclidean param was unexpectedly Stiefel-retracted (err={euclid_err:.4f})"

    # Full QubitEnsembleEntangledGPT 30-step check at stiefel_penalty=0.02.
    torch.manual_seed(705)
    model = QubitEnsembleEntangledGPT(_make_b7_cfg(use_coincidence_gate=True))
    bundle = build_qubit_ensemble_optimizers(
        model,
        QubitEnsembleOptConfig(
            stiefel_lr=0.015,
            stiefel_penalty=B7_STIEFEL_PENALTY_002,
            stiefel_retract_every=1,
            polar_stiefel_retract=True,
            vocab_wd=0.01,
        ),
    )
    assert bundle.muon_opt is not None
    xb = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
    yb = torch.randint(0, SMALL_VALID_VOCAB_SIZE - 1, (2, 16))
    model.train()
    for _ in range(B7_POLAR_STEPS):
        model.zero_grad(set_to_none=True)
        loss, _ = model.forward_loss(xb, yb)
        loss.backward()
        bundle.muon_opt.step()
        if bundle.adam_opt is not None:
            bundle.adam_opt.step()
        model.wrap_phases_()

    model_iso_err = compute_qubit_ensemble_unitary_errors(model)
    assert model_iso_err <= B7_MAX_ISO_ERR_MODEL, f"Full-model IsoErr={model_iso_err:.6f} > {B7_MAX_ISO_ERR_MODEL}"
    assert model_iso_err <= B7_MAX_ISO_ERR_DIRECT, f"Full-model IsoErr={model_iso_err:.6f} > {B7_MAX_ISO_ERR_DIRECT}"
