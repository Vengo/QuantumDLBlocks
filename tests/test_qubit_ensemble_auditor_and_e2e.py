"""Round-2 Independent E2E & Invariant Test Suite for M3 + E2E Track (`Wave 91` / `EXPERIMENT_PLAN_112.md`).

Covers `ORIGINAL_REQUEST.md` (`2026-11-20T17:16:46Z`) and `PROJECT.md` §4 contracts:
1. End-to-end `QubitEnsembleEntangledGPT` (`8L`, `3:1`, `double_phase_stiefel`, `coupled_proto`,
   `cayley`) training (`3` CUDA `bfloat16` steps), 100%-coverage `StiefelMuon` + zero-WD `AdamW`
   partitioning, $S^1$ phase wrapping, lossless `int8` export/round-trip, and Step-0 vs post-step
   `Q4_HEALTHY_ENTANGLED` + `meets_winning_q4_acceptance` retention.
2. Exact `Q1_FACTORIZED_PURE` (`pure_conditioning`, `chi=1`) vs `Q4_HEALTHY_ENTANGLED` (`3:1`, `8L`/`16L`,
   `even_odd`/`born_butterfly`, `kronecker`/`double_phase_stiefel`) contrasts.
3. Full-model `OpCountingDispatchMode` guard on CUDA `bfloat16`: `0` `complex64`/`complex128`
   dispatches/allocations and `0` forbidden ops in attention, conditioning, TEBD, Axis-2, and skips.
4. End-to-end Zero-Data-Peek Step-0 & `StandardizedExperimentLogger` verification in `tmp_path`
   (both `synthetic_tokens_per_shard=4096` and `.bin` shard streaming with `BOSAlignedMultiShardStreamer`
   + `open`/`memmap` spies).
5. `count_qubit_ensemble_active_params`, `profile_qubit_ensemble_throughput_and_flops` (`T=1024`,
   `T=2048`, `mb=1`, `use_grad_checkpoint=True`), and `scripts/run_qubit_ensemble_ablation.py --profile-only`
   CLI smoke test.
"""

from __future__ import annotations

import builtins
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
import pytest
import torch
from torch import Tensor

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qdlblocks.benchmarks import experiment_logger as exp_logger_mod  # noqa: E402
from qdlblocks.benchmarks import model_card as model_card_mod  # noqa: E402
from qdlblocks.benchmarks import qubit_ensemble_runner as qe_runner_mod  # noqa: E402
from qdlblocks.benchmarks import wave83c_deep12l_256k_colab_runner as w83c_mod  # noqa: E402
from qdlblocks.benchmarks.autograd_efficiency_auditor import OpCountingDispatchMode  # noqa: E402
from qdlblocks.benchmarks.entanglement_impurity_auditor import (  # noqa: E402
    QUADRANT_Q1_FACTORIZED_PURE,
    QUADRANT_Q4_HEALTHY_ENTANGLED,
    audit_model_entanglement_and_impurity,
    meets_winning_q4_acceptance,
)
from qdlblocks.benchmarks.qubit_ensemble_eval import evaluate_qubit_ensemble_shard0_validation  # noqa: E402
from qdlblocks.benchmarks.qubit_ensemble_runner import (  # noqa: E402
    QubitEnsembleOptConfig,
    QubitEnsembleRunConfig,
    build_qubit_ensemble_optimizers,
    compute_qubit_ensemble_unitary_errors,
    count_qubit_ensemble_active_params,
    profile_qubit_ensemble_throughput_and_flops,
    run_qubit_ensemble_experiment,
    wrap_all_phase_tables_,
)
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks.layers.packed_complex_register_density_attn import ComplexLinear  # noqa: E402
from qdlblocks.layers.qubit_phase_lift import INT8_PHASE_STEP_RAD, Int8EquatorialPhaseTable  # noqa: E402
from qdlblocks.models.qubit_ensemble_entangled_gpt import (  # noqa: E402
    QubitEnsembleEntangledGPT,
    QubitEnsembleModelConfig,
)
from scripts import run_qubit_ensemble_ablation as ablation_cli  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
TEST_VOCAB_SIZE: int = 512
TEST_VALID_VOCAB_SIZE: int = 480
TEST_BOS_TOKEN_ID: int = 479
E2E_TRAIN_STEPS: int = 3
STIEFEL_DRIFT_STEPS: int = 30
STIEFEL_MAX_UNITARY_ERR: float = 0.03
E2E_BATCH_SIZE: int = 2
E2E_SEQ_LEN: int = 32
AUDIT_BATCH_SIZE: int = 2
AUDIT_SEQ_LEN: int = 24
AUDIT_MAX_TOKENS: int = 12
SMALL_SHARD_MAGIC: int = 20240520
SMALL_SHARD_HEADER_INT32_COUNT: int = 256
SMALL_VAL_SHARD_TOKENS: int = 1024
SMALL_TRAIN_SHARD_TOKENS: int = 8192

Q4_PURITY_FLOOR_MARGIN: float = 0.02
Q4_PURITY_UPPER_BOUND: float = 0.95
Q4_MIN_CHI_EFF: float = 1.15
Q4_MAX_EARLY_SAT: float = 0.90
Q4_MIN_SHARED_ENTROPY_FRAC: float = 0.30
Q4_MIN_AXIS2_NONCOMM: float = 0.05
Q4_EARLY_LAYER_CUTOFF: int = 3

STRICT_FORBIDDEN_QUANTUM_OPS: tuple[str, ...] = (
    "aten.exp",
    "aten.exp2",
    "aten._softmax",
    "aten._log_softmax",
    "aten.logsumexp",
    "aten.relu",
    "aten.sigmoid",
    "aten.tanh",
    "aten.softplus",
    "aten.clamp_min",
    "aten._softmax_backward_data",
    "aten._log_softmax_backward_data",
    "aten.threshold_backward",
    "aten.sigmoid_backward",
    "aten.tanh_backward",
    "aten.softplus_backward",
)
COMPLEX_DTYPES: tuple[torch.dtype, ...] = (torch.complex64, torch.complex128)
ADAMW_ONLY_NAME_TOKENS: tuple[str, ...] = ("cayley_", "rays_", "phase_fp32", "_probe_")
PHASE_WRAP_ATOL: float = 1.0e-5
INT8_ROUNDTRIP_ATOL: float = 1.0e-5


def _contains_complex_tensor(obj: object) -> bool:
    if isinstance(obj, Tensor):
        return obj.dtype in COMPLEX_DTYPES
    if isinstance(obj, (tuple, list)):
        return any(_contains_complex_tensor(item) for item in obj)
    if isinstance(obj, dict):
        return any(_contains_complex_tensor(val) for val in obj.values())
    return False


class _FullModelQuantumGuard(OpCountingDispatchMode):
    """Verify zero forbidden ops and zero `complex64`/`complex128` allocations/dispatches."""

    def __init__(self) -> None:
        super().__init__()
        for op in STRICT_FORBIDDEN_QUANTUM_OPS:
            self.op_counts.setdefault(op, 0)
        self.complex_ops: list[str] = []

    def __torch_dispatch__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        kw = kwargs or {}
        out = super().__torch_dispatch__(func, types, args, kw)
        if kw.get("dtype") in COMPLEX_DTYPES or _contains_complex_tensor(args) or _contains_complex_tensor(out):
            self.complex_ops.append(str(func))
        return out

    def forbidden_hits(self) -> dict[str, int]:
        return {op: int(self.op_counts.get(op, 0)) for op in STRICT_FORBIDDEN_QUANTUM_OPS if self.op_counts.get(op, 0) > 0}


def _make_cfg(**overrides: Any) -> QubitEnsembleModelConfig:
    defaults: dict[str, Any] = {
        "vocab_size": TEST_VOCAB_SIZE,
        "valid_vocab_size": TEST_VALID_VOCAB_SIZE,
        "bos_token_id": TEST_BOS_TOKEN_ID,
        "num_phases": 64,
        "num_registers": 32,
        "qubits_per_register": 2,
        "subspace_dim": 4,
        "bond_dim": 4,
        "num_attn_heads": 8,
        "num_layers": 8,
        "macro_schedule": "3:1",
        "lift_mode": "double_phase_stiefel",
        "readout_mode": "coupled_proto",
        "unitary_mode": "cayley",
        "pairing_mode": "even_odd",
        "window_size": 16,
        "num_ve_banks": 2,
        "num_prototypes": 64,
        "rays_per_register": 8,
        "eval_vocab_chunk_size": 128,
        "train_chunk_size": 64,
    }
    defaults.update(overrides)
    return QubitEnsembleModelConfig(**defaults)


def _write_small_fineweb_bin(path: Path, tokens: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = np.zeros((SMALL_SHARD_HEADER_INT32_COUNT,), dtype=np.int32)
    header[0] = SMALL_SHARD_MAGIC
    header[1] = 1
    header[2] = int(tokens.size)
    with builtins.open(path, "wb") as fh:
        fh.write(header.tobytes())
        fh.write(tokens.astype(np.uint16).tobytes())
    return path


def _redirect_logger_and_ckpts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    live_dir = tmp_path / "live_logs"
    cards_dir = tmp_path / "model_cards"
    ckpt_dir = tmp_path / "ckpts"
    monkeypatch.delenv("QDL_INGEST_URL", raising=False)
    monkeypatch.setattr(model_card_mod, "DEFAULT_LIVE_LOGS_DIR", live_dir)
    monkeypatch.setattr(model_card_mod, "DEFAULT_MODEL_CARDS_DIR", cards_dir)
    monkeypatch.setattr(exp_logger_mod, "DEFAULT_LIVE_LOGS_DIR", live_dir)
    monkeypatch.setattr(exp_logger_mod, "DEFAULT_MODEL_CARDS_DIR", cards_dir)
    monkeypatch.setattr(qe_runner_mod, "QE_CKPT_DIR", ckpt_dir)

    real_logger_cls = exp_logger_mod.StandardizedExperimentLogger

    class _TmpStandardizedLogger(real_logger_cls):
        def __init__(self, spec: Any, **kwargs: Any) -> None:
            kwargs.setdefault("live_logs_dir", live_dir)
            kwargs.setdefault("model_cards_dir", cards_dir)
            kwargs.setdefault("db", None)
            super().__init__(spec, **kwargs)

    monkeypatch.setattr(w83c_mod, "StandardizedExperimentLogger", _TmpStandardizedLogger)
    return live_dir, cards_dir


def _assert_optimizer_partition_contract(model: QubitEnsembleEntangledGPT, bundle: Any) -> None:
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert bundle.partition.assigned_param_ids == trainable_ids

    muon_ids: list[int] = []
    complex_group_ids: set[int] = set()
    if bundle.muon_opt is not None:
        for grp in bundle.muon_opt.param_groups:
            ids = [id(p) for p in grp["params"]]
            muon_ids.extend(ids)
            if grp.get("is_complex_pair_group"):
                complex_group_ids.update(ids)

    adam_ids: list[int] = []
    if bundle.adam_opt is not None:
        for grp in bundle.adam_opt.param_groups:
            assert float(grp["weight_decay"]) == 0.0
            adam_ids.extend(id(p) for p in grp["params"])

    assert len(muon_ids) + len(adam_ids) == len(trainable_ids)
    assert len(set(muon_ids) | set(adam_ids)) == len(trainable_ids)
    assert set(muon_ids).isdisjoint(set(adam_ids))

    muon_set = set(muon_ids)
    adam_set = set(adam_ids)
    for mod in model.modules():
        if isinstance(mod, ComplexLinear):
            assert id(mod.weight_re) in complex_group_ids
            assert id(mod.weight_im) in complex_group_ids
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(tok in name for tok in ADAMW_ONLY_NAME_TOKENS):
            assert id(p) not in muon_set, f"{name} must NOT be in StiefelMuon"
            assert id(p) in adam_set, f"{name} must be in AdamW(wd=0.0)"


def _assert_q4_metrics(tel: Any, subspace_dim: int, require_adjacent_shared_30: bool = True) -> None:
    assert tel.quadrant == QUADRANT_Q4_HEALTHY_ENTANGLED
    if require_adjacent_shared_30:
        assert meets_winning_q4_acceptance(tel, subspace_dim=subspace_dim, require_axis2=True)
        assert tel.shared_entropy_fraction >= Q4_MIN_SHARED_ENTROPY_FRAC
    else:
        assert tel.shared_entropy_fraction >= 0.20
        assert tel.axis2_noncommutativity > Q4_MIN_AXIS2_NONCOMM
    purity_floor = (1.0 / float(subspace_dim)) + Q4_PURITY_FLOOR_MARGIN
    assert purity_floor < tel.marginal_purity_mean < Q4_PURITY_UPPER_BOUND
    assert tel.tebd_chi_eff > Q4_MIN_CHI_EFF
    early_sats = [m["tebd_saturation_ratio"] for m in tel.layer_metrics[:Q4_EARLY_LAYER_CUTOFF]]
    assert early_sats and max(early_sats) <= Q4_MAX_EARLY_SAT
    assert tel.axis2_noncommutativity > Q4_MIN_AXIS2_NONCOMM


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA bfloat16 required for E2E training retention test")
def test_e2e_training_optimizer_s1_wrap_int8_export_and_auditor_retention_cuda() -> None:
    """Verify 8L 3:1 training, 100% opt partition, S^1 wrap, lossless int8 export, & post-step Q4."""
    torch.manual_seed(9101)
    dev = torch.device("cuda")
    cfg = _make_cfg(num_layers=8, macro_schedule="3:1", lift_mode="double_phase_stiefel", readout_mode="coupled_proto", unitary_mode="cayley")
    model = QubitEnsembleEntangledGPT(cfg).to(dev)
    bundle = build_qubit_ensemble_optimizers(model, opt_cfg=QubitEnsembleOptConfig(warmup_steps=2, cooldown_fraction=0.0))
    _assert_optimizer_partition_contract(model, bundle)

    audit_tokens = torch.randint(0, TEST_VALID_VOCAB_SIZE - 1, (AUDIT_BATCH_SIZE, AUDIT_SEQ_LEN), device=dev)
    audit_tokens[:, AUDIT_SEQ_LEN // 2] = TEST_BOS_TOKEN_ID
    tel_step0 = audit_model_entanglement_and_impurity(model, audit_tokens, bos_token_id=TEST_BOS_TOKEN_ID, max_audit_tokens=AUDIT_MAX_TOKENS)
    _assert_q4_metrics(tel_step0, subspace_dim=cfg.subspace_dim)

    xb = torch.randint(0, TEST_VALID_VOCAB_SIZE - 1, (E2E_BATCH_SIZE, E2E_SEQ_LEN), device=dev)
    xb[:, E2E_SEQ_LEN // 2] = TEST_BOS_TOKEN_ID
    yb = torch.roll(xb, shifts=-1, dims=1)
    losses: list[float] = []
    model.train()
    for _ in range(E2E_TRAIN_STEPS):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model.forward_loss(xb, yb)
        assert torch.isfinite(loss)
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite grad: {name}"
        if bundle.muon_opt is not None:
            bundle.muon_opt.step()
        if bundle.adam_opt is not None:
            bundle.adam_opt.step()
        wrapped_cnt = wrap_all_phase_tables_(model)
        assert wrapped_cnt == 1 + len(model.ve_banks)
        losses.append(float(loss.detach().item()))

    assert losses[-1] < losses[0], f"Expected loss decrease over 3 steps, got {losses}"
    for mod in model.modules():
        if isinstance(mod, Int8EquatorialPhaseTable):
            p_min = float(mod.phase_fp32.min().item())
            p_max = float(mod.phase_fp32.max().item())
            assert -math.pi - PHASE_WRAP_ATOL <= p_min and p_max <= math.pi + PHASE_WRAP_ATOL

    exported = model.export_int8_phases()
    assert set(exported.keys()) == {"read_in", "ve_0", "ve_1"}
    tables: dict[str, Int8EquatorialPhaseTable] = {"read_in": model.read_in.phase_table}
    for i, bank in enumerate(model.ve_banks):
        tables[f"ve_{i}"] = bank.phase_table
    for key, q_orig in exported.items():
        assert q_orig.dtype == torch.int8
        assert int(q_orig.min().item()) >= -128 and int(q_orig.max().item()) <= 127
        tables[key].load_int8_(q_orig)
        reexported = tables[key].export_int8()
        assert torch.equal(reexported, q_orig)
        recon_err = float((tables[key].phase_fp32 - q_orig.to(torch.float32) * INT8_PHASE_STEP_RAD).abs().max().item())
        assert recon_err < INT8_ROUNDTRIP_ATOL

    tel_post = audit_model_entanglement_and_impurity(model, audit_tokens, bos_token_id=TEST_BOS_TOKEN_ID, max_audit_tokens=AUDIT_MAX_TOKENS)
    _assert_q4_metrics(tel_post, subspace_dim=cfg.subspace_dim)


def test_pure_conditioning_q1_vs_entangled_q4_contrasts() -> None:
    """Verify `pure_conditioning` -> `Q1` while `3:1` (8L/16L, even_odd/butterfly, kron/dp) -> `Q4`."""
    torch.manual_seed(9102)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokens = torch.randint(0, TEST_VALID_VOCAB_SIZE - 1, (AUDIT_BATCH_SIZE, AUDIT_SEQ_LEN), device=dev)
    tokens[:, AUDIT_SEQ_LEN // 2] = TEST_BOS_TOKEN_ID

    ctrl_cfg = _make_cfg(num_layers=8, macro_schedule="pure_conditioning", bond_dim=4)
    assert ctrl_cfg.effective_bond_dim == 1
    ctrl_model = QubitEnsembleEntangledGPT(ctrl_cfg).to(dev)
    tel_ctrl = audit_model_entanglement_and_impurity(ctrl_model, tokens, bos_token_id=TEST_BOS_TOKEN_ID, max_audit_tokens=AUDIT_MAX_TOKENS)
    assert tel_ctrl.quadrant == QUADRANT_Q1_FACTORIZED_PURE
    assert abs(tel_ctrl.tebd_chi_eff - 1.0) < 1.0e-6
    assert abs(tel_ctrl.shared_entropy_fraction) < 1.0e-6
    assert not meets_winning_q4_acceptance(tel_ctrl, subspace_dim=4, require_axis2=False)
    assert not meets_winning_q4_acceptance(tel_ctrl, subspace_dim=4, require_axis2=True)

    arms = (
        {"num_layers": 8, "pairing_mode": "even_odd", "lift_mode": "double_phase_stiefel"},
        {"num_layers": 16, "pairing_mode": "even_odd", "lift_mode": "double_phase_stiefel"},
        {"num_layers": 8, "pairing_mode": "born_butterfly", "lift_mode": "double_phase_stiefel"},
        {"num_layers": 8, "pairing_mode": "even_odd", "lift_mode": "kronecker"},
    )
    for overrides in arms:
        cfg = _make_cfg(macro_schedule="3:1", **overrides)
        model = QubitEnsembleEntangledGPT(cfg).to(dev)
        tel = audit_model_entanglement_and_impurity(model, tokens, bos_token_id=TEST_BOS_TOKEN_ID, max_audit_tokens=AUDIT_MAX_TOKENS)
        _assert_q4_metrics(tel, subspace_dim=cfg.subspace_dim, require_adjacent_shared_30=(cfg.pairing_mode != "born_butterfly"))
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA bfloat16 required for full-model dispatch guard")
def test_full_model_zero_forbidden_ops_and_zero_complex64_cuda_bf16() -> None:
    """Verify 0 `complex64`/`complex128` across `forward_loss`+`bwd` and 0 forbidden ops in trunk/poly_born."""
    torch.manual_seed(9103)
    dev = torch.device("cuda")
    idx = torch.randint(0, TEST_VALID_VOCAB_SIZE - 1, (2, 24), device=dev)
    idx[:, 12] = TEST_BOS_TOKEN_ID
    targets = torch.roll(idx, shifts=-1, dims=1)

    # Arm 1: Default `coupled_proto` — 0 complex64 across full forward_loss+bwd, 0 forbidden ops in trunk+bwd
    cfg_cp = _make_cfg(num_layers=8, macro_schedule="3:1", readout_mode="coupled_proto")
    model_cp = QubitEnsembleEntangledGPT(cfg_cp).to(dev)
    model_cp.train()
    with _FullModelQuantumGuard() as guard_bb:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            psi_re, psi_im = model_cp.forward_backbone(idx)
            loss_bb = psi_re.float().square().sum() + psi_im.float().square().sum()
        loss_bb.backward()
    assert guard_bb.forbidden_hits() == {}, f"Trunk forbidden ops: {guard_bb.forbidden_hits()}"
    assert guard_bb.complex_ops == [], f"Trunk complex64 ops: {guard_bb.complex_ops}"

    model_cp.zero_grad(set_to_none=True)
    with _FullModelQuantumGuard() as guard_full_cp:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss_cp, _ = model_cp.forward_loss(idx, targets)
        loss_cp.backward()
    assert guard_full_cp.complex_ops == [], f"coupled_proto forward_loss complex64 ops: {guard_full_cp.complex_ops}"

    # Arm 2: `grouped_coincidence` + `poly_born` — 0 forbidden ops in trunk+bwd, 0 exp/softmax/relu in poly_born CE, 0 complex64
    cfg_pb = _make_cfg(
        num_layers=8,
        macro_schedule="3:1",
        readout_mode="grouped_coincidence",
        coincidence_ce_mode="poly_born",
        use_online_zipf_ema=False,
    )
    model_pb = QubitEnsembleEntangledGPT(cfg_pb).to(dev)
    model_pb.train()
    with _FullModelQuantumGuard() as guard_pb_bb:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_r, p_i = model_pb.forward_backbone(idx)
            loss_pb_bb = p_r.float().square().sum() + p_i.float().square().sum()
        loss_pb_bb.backward()
    assert guard_pb_bb.forbidden_hits() == {}, f"poly_born trunk forbidden ops: {guard_pb_bb.forbidden_hits()}"
    assert guard_pb_bb.complex_ops == [], f"poly_born trunk complex64 ops: {guard_pb_bb.complex_ops}"

    model_pb.zero_grad(set_to_none=True)
    with _FullModelQuantumGuard() as guard_pb:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss_pb, _ = model_pb.forward_loss(idx, targets)
        loss_pb.backward()
    non_clamp_hits = {k: v for k, v in guard_pb.forbidden_hits().items() if k != "aten.clamp_min"}
    assert non_clamp_hits == {}, f"poly_born forward_loss forbidden non-clamp ops: {non_clamp_hits}"
    assert guard_pb.complex_ops == [], f"poly_born forward_loss complex64 ops: {guard_pb.complex_ops}"


def test_e2e_zero_data_peek_step0_and_standardized_logger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify zero training-shard reads before Step-0 finishes & clean logger artifact emission."""
    live_dir, cards_dir = _redirect_logger_and_ckpts(tmp_path, monkeypatch)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tiny_cfg = _make_cfg(num_layers=2, macro_schedule="2:1", num_registers=8, num_phases=16, num_attn_heads=2, num_ve_banks=1)

    # Part A: `synthetic_tokens_per_shard=4096` + small val `.bin` validation
    val_rng = np.random.default_rng(77)
    val_tokens = val_rng.integers(0, TEST_VALID_VOCAB_SIZE - 1, size=(SMALL_VAL_SHARD_TOKENS,), dtype=np.uint16)
    val_tokens[::128] = TEST_BOS_TOKEN_ID
    val_bin = _write_small_fineweb_bin(tmp_path / "small_val.bin", val_tokens)

    events_a: list[str] = []
    logged_tels: list[Any] = []
    real_eval_audit = qe_runner_mod._run_checkpoint_eval_and_audit
    real_create_sampler = qe_runner_mod._create_train_batch_sampler

    def _spy_eval_audit(model: Any, ctx: Any, step: int, tokens_m: float, tok_per_s: float) -> Any:
        res = real_eval_audit(model, ctx, step, tokens_m, tok_per_s)
        events_a.append(f"eval_audit_done_step_{step}")
        logged_tels.append(res[1])
        return res

    def _spy_create_sampler(run_cfg: Any, train_paths: tuple[Path, ...], valid_vocab_size: int, device: torch.device) -> Any:
        events_a.append("train_sampler_created")
        return real_create_sampler(run_cfg, train_paths, valid_vocab_size, device)

    monkeypatch.setattr(qe_runner_mod, "_run_checkpoint_eval_and_audit", _spy_eval_audit)
    monkeypatch.setattr(qe_runner_mod, "_create_train_batch_sampler", _spy_create_sampler)

    run_key_a = "w91_e2e_synth_test"
    out_json_a = tmp_path / "synth_summary.json"
    summary_a = run_qubit_ensemble_experiment(
        model_cfg=tiny_cfg,
        opt_cfg=QubitEnsembleOptConfig(warmup_steps=1, cooldown_fraction=0.0),
        run_cfg=QubitEnsembleRunConfig(
            run_key=run_key_a, seq_len=64, target_tokens=256, batch_tokens=128, micro_batch_size=2,
            eval_interval_tokens=128, eval_batch_size=2, certify_official_10m=False, ensure_shards=False,
            synthetic_tokens_per_shard=4096, log_every_steps=1, save_checkpoint=False,
            out_json=str(out_json_a), device=dev,
        ),
    )
    assert events_a.index("eval_audit_done_step_0") < events_a.index("train_sampler_created")
    assert summary_a["zero_data_peek_verified"] is True
    assert summary_a["completed"] is True
    assert (live_dir / f"{run_key_a}.log").exists()
    assert (live_dir / f"{run_key_a}_results.json").exists()
    assert (cards_dir / f"{run_key_a}.json").exists()
    log_txt = (live_dir / f"{run_key_a}.log").read_text(encoding="utf-8")
    assert "[EXPERIMENT_INTENT]" in log_txt and "COMPLETED" in log_txt
    res_a_json = json.loads((live_dir / f"{run_key_a}_results.json").read_text(encoding="utf-8"))
    assert res_a_json["zero_data_peek_verified"] is True
    assert res_a_json["evals"][-1]["sharp_eff_rank"] == pytest.approx(logged_tels[-1].tebd_chi_eff, abs=1.0e-3)
    assert abs(float(res_a_json["evals"][-1]["sharp_eff_rank"]) - 16.0) > 1.0
    assert json.loads((cards_dir / f"{run_key_a}.json").read_text(encoding="utf-8"))["run_key"] == run_key_a

    # Verify small val `.bin` evaluator works directly on the synthetic model
    m_eval = QubitEnsembleEntangledGPT(tiny_cfg).to(dev)
    val_res = evaluate_qubit_ensemble_shard0_validation(
        m_eval, val_tokens=val_bin, max_eval_tokens=256, batch_size=2, seq_len=64, eval_vocab_chunk_size=128
    )
    assert math.isfinite(val_res["val_ce"]) and val_res["eval_tokens"] == 256.0

    # Part B: Real `.bin` shard spy proving 0 `open`/`memmap`/`BOSAlignedMultiShardStreamer` hits before Step 0 finishes
    shard_dir = tmp_path / "shards"
    train_tokens = val_rng.integers(0, TEST_VALID_VOCAB_SIZE - 1, size=(SMALL_TRAIN_SHARD_TOKENS,), dtype=np.uint16)
    train_tokens[::128] = TEST_BOS_TOKEN_ID
    train_bin = _write_small_fineweb_bin(shard_dir / "fineweb_train_000001.bin", train_tokens)
    val_bin_b = _write_small_fineweb_bin(shard_dir / "fineweb_val_000000.bin", val_tokens)

    monkeypatch.setattr(qe_runner_mod, "FINEWEB_CACHE_DIR_900M", shard_dir)
    monkeypatch.setattr(qe_runner_mod, "DEFAULT_FINEWEB_VAL_PATH", val_bin_b)
    monkeypatch.setattr(
        qe_runner_mod,
        "load_representative_shard0_64k_eval_pack",
        lambda seq_len=64: (
            torch.from_numpy(val_tokens[: 4 * seq_len].astype("int64")).view(4, seq_len),
            torch.from_numpy(val_tokens[1 : 4 * seq_len + 1].astype("int64")).view(4, seq_len),
        ),
    )

    step0_done = False
    train_reads_before_step0: list[str] = []
    streamer_inits_before_step0: list[str] = []
    streamer_inits_after_step0: list[str] = []

    real_open = builtins.open
    real_memmap = np.memmap
    real_streamer_init = BOSAlignedMultiShardStreamer.__init__

    def _spy_eval_b(model: Any, ctx: Any, step: int, tokens_m: float, tok_per_s: float) -> Any:
        nonlocal step0_done
        res = real_eval_audit(model, ctx, step, tokens_m, tok_per_s)
        if step == 0:
            step0_done = True
        return res

    def _spy_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(str(file)).name == train_bin.name and not step0_done:
            train_reads_before_step0.append(f"open:{file}")
        return real_open(file, *args, **kwargs)

    def _spy_memmap(filename: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(str(filename)).name == train_bin.name and not step0_done:
            train_reads_before_step0.append(f"memmap:{filename}")
        return real_memmap(filename, *args, **kwargs)

    def _spy_streamer_init(self: Any, *args: Any, **kwargs: Any) -> None:
        if not step0_done:
            streamer_inits_before_step0.append("init_before_step0")
        else:
            streamer_inits_after_step0.append("init_after_step0")
        real_streamer_init(self, *args, **kwargs)

    monkeypatch.setattr(qe_runner_mod, "_run_checkpoint_eval_and_audit", _spy_eval_b)
    monkeypatch.setattr(builtins, "open", _spy_open)
    monkeypatch.setattr(np, "memmap", _spy_memmap)
    monkeypatch.setattr(BOSAlignedMultiShardStreamer, "__init__", _spy_streamer_init)

    run_key_b = "w91_e2e_bin_spy"
    summary_b = run_qubit_ensemble_experiment(
        model_cfg=tiny_cfg,
        opt_cfg=QubitEnsembleOptConfig(warmup_steps=1, cooldown_fraction=0.0),
        run_cfg=QubitEnsembleRunConfig(
            run_key=run_key_b, seq_len=64, target_tokens=128, batch_tokens=128, micro_batch_size=2,
            eval_interval_tokens=128, eval_batch_size=2, certify_official_10m=True, ensure_shards=False,
            synthetic_tokens_per_shard=0, log_every_steps=1, save_checkpoint=False, device=dev,
        ),
    )
    assert train_reads_before_step0 == []
    assert streamer_inits_before_step0 == []
    assert len(streamer_inits_after_step0) == 1
    assert summary_b["zero_data_peek_verified"] is True
    assert math.isfinite(float(summary_b["official_10m_val_ce"]))
    assert (live_dir / f"{run_key_b}.log").exists()
    assert (live_dir / f"{run_key_b}_results.json").exists()
    assert (cards_dir / f"{run_key_b}.json").exists()


def test_count_qubit_ensemble_active_params_sparse_phase_tables() -> None:
    """Verify `count_qubit_ensemble_active_params` classifies `phase_fp32` (main + VE) as sparse."""
    cfg = _make_cfg(num_layers=8, num_ve_banks=2)
    model = QubitEnsembleEntangledGPT(cfg)
    breakdown = count_qubit_ensemble_active_params(model)

    expected_sparse = model.read_in.phase_table.phase_fp32.numel()
    for bank in model.ve_banks:
        expected_sparse += bank.phase_table.phase_fp32.numel()
    expected_sparse += model.readout.unigram_bias.numel()

    assert breakdown.sparse_lookup_params == expected_sparse
    assert breakdown.active_dense_params == breakdown.total_params - breakdown.sparse_lookup_params
    assert breakdown.total_params > breakdown.active_dense_params > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for T=1024/T=2048 profiler & CLI test")
def test_profiler_t1024_t2048_and_cli_profile_only_smoke(tmp_path: Path) -> None:
    """Verify `profile_qubit_ensemble_throughput_and_flops` (T=1024/2048, mb=1, ckpt=True) & `--profile-only`."""
    torch.manual_seed(9105)
    dev = torch.device("cuda")
    cfg = _make_cfg(num_layers=8, macro_schedule="3:1", use_grad_checkpoint=True)
    model = QubitEnsembleEntangledGPT(cfg).to(dev)

    for seq_len in (1024, 2048):
        rep = profile_qubit_ensemble_throughput_and_flops(
            model=model,
            seq_len=seq_len,
            micro_batch_size=1,
            batch_tokens=seq_len,
            device=dev,
            warmup_steps=1,
            measure_steps=2,
        )
        assert rep.embedding_flops_zero_verified is True
        assert rep.fwd_flops > 0 and rep.bwd_flops > 0
        assert rep.steady_tok_per_s > 0.0 and rep.peak_vram_mb > 0.0
        assert rep.bwd_to_fwd_flops_ratio > 1.0

    del model
    torch.cuda.empty_cache()

    out_json = tmp_path / "cli_profile.json"
    rc = ablation_cli.main(
        [
            "--variant",
            "baseline_dp_stiefel_3_1",
            "--profile-only",
            "--profile-seq-lens",
            "1024",
            "--use-grad-checkpoint",
            "--micro-batch-size",
            "1",
            "--batch-tokens",
            "1024",
            "--device",
            "cuda",
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(payload["profiles"]) == 1
    p0 = payload["profiles"][0]
    assert p0["seq_len"] == 1024
    assert p0["embedding_flops_zero_verified"] is True
    assert p0["fwd_flops"] > 0 and p0["bwd_flops"] > 0
    assert p0["steady_tok_per_s"] > 0.0 and p0["peak_vram_mb"] > 0.0


def test_cli_no_grad_checkpoint_and_m4_overrides() -> None:
    """Verify `--no-grad-checkpoint` disables preset checkpointing and M4 flags parse cleanly."""
    parser = ablation_cli.build_arg_parser()
    for variant in ("deep_16l_dp_stiefel", "subspace16_kronecker"):
        args_default = parser.parse_args(["--variant", variant])
        assert ablation_cli.resolve_model_cfg_from_args(args_default).use_grad_checkpoint is True
        args_off = parser.parse_args(["--variant", variant, "--no-grad-checkpoint"])
        assert ablation_cli.resolve_model_cfg_from_args(args_off).use_grad_checkpoint is False

    args_m4 = parser.parse_args(
        [
            "--variant", "baseline_dp_stiefel_3_1", "--no-grad-checkpoint", "--compile-model",
            "--coincidence-ce-mode", "poly_born", "--axis2-top-k", "2", "--axis2-gate-mode", "cayley",
            "--muon-lr", "0.02", "--phase-lr", "0.04", "--no-depth-mup",
            "--warmup-steps", "10", "--min-lr-ratio", "0.05", "--log-every-steps", "5",
        ]
    )
    cfg_m4 = ablation_cli.resolve_model_cfg_from_args(args_m4)
    assert cfg_m4.use_grad_checkpoint is False
    assert cfg_m4.coincidence_ce_mode == "poly_born"
    assert cfg_m4.axis2_top_k == 2
    assert cfg_m4.axis2_gate_mode == "cayley"
    assert args_m4.compile_model is True and args_m4.no_depth_mup is True
    assert args_m4.muon_lr == pytest.approx(0.02) and args_m4.phase_lr == pytest.approx(0.04)
    assert args_m4.warmup_steps == 10 and args_m4.min_lr_ratio == pytest.approx(0.05) and args_m4.log_every_steps == 5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA bfloat16 required for 30-step StiefelMuon drift check")
def test_stiefel_muon_30step_unitary_drift_bounded_cuda() -> None:
    """Verify 30 CUDA bf16 steps with default `StiefelMuon` keep `unitary_err < 0.03` and decrease loss."""
    torch.manual_seed(9106)
    dev = torch.device("cuda")
    cfg = _make_cfg(num_layers=8, macro_schedule="3:1", lift_mode="double_phase_stiefel", readout_mode="coupled_proto", unitary_mode="stiefel")
    model = QubitEnsembleEntangledGPT(cfg).to(dev)
    bundle = build_qubit_ensemble_optimizers(model, opt_cfg=QubitEnsembleOptConfig(warmup_steps=2, cooldown_fraction=0.0))

    xb = torch.randint(0, TEST_VALID_VOCAB_SIZE - 1, (4, 64), device=dev)
    xb[:, 32] = TEST_BOS_TOKEN_ID
    yb = torch.roll(xb, shifts=-1, dims=1)
    losses: list[float] = []
    model.train()
    for _ in range(STIEFEL_DRIFT_STEPS):
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model.forward_loss(xb, yb)
        loss.backward()
        if bundle.muon_opt is not None:
            bundle.muon_opt.step()
        if bundle.adam_opt is not None:
            bundle.adam_opt.step()
        wrap_all_phase_tables_(model)
        losses.append(float(loss.detach().item()))

    max_u_err = compute_qubit_ensemble_unitary_errors(model)
    assert losses[-1] < losses[0], f"Expected loss drop over {STIEFEL_DRIFT_STEPS} steps, got {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert max_u_err < STIEFEL_MAX_UNITARY_ERR, f"Unitary/Stiefel error drifted to {max_u_err:.6f} >= {STIEFEL_MAX_UNITARY_ERR}"


def test_batch3_1_1_schedule_rays16_24x16_and_cli_flags() -> None:
    """Verify `1:1` schedule, `24x16 chi=2 rays=16` (`d_read=384`), and Batch 3 CLI flags."""
    parser = ablation_cli.build_arg_parser()
    args = parser.parse_args(
        [
            "--variant", "butterfly_2_1",
            "--macro-schedule", "1:1",
            "--num-registers", "24",
            "--subspace-dim", "16",
            "--bond-dim", "2",
            "--num-attn-heads", "12",
            "--rays-per-register", "16",
            "--num-phases", "128",
            "--vocab-lr", "0.025",
            "--multi-fiber-readout",
        ]
    )
    cfg = ablation_cli.resolve_model_cfg_from_args(args)
    assert cfg.macro_schedule == "1:1"
    assert cfg.rays_per_register == 16
    assert cfg.num_phases == 128
    assert cfg.multi_fiber_readout is True
    assert args.vocab_lr == pytest.approx(0.025)

    cfg_small = _make_cfg(
        num_layers=8,
        num_registers=24,
        subspace_dim=16,
        bond_dim=2,
        num_attn_heads=12,
        num_phases=64,
        rays_per_register=16,
        macro_schedule="1:1",
        multi_fiber_readout=True,
    )
    model = QubitEnsembleEntangledGPT(cfg_small)
    assert model.layer_kinds == ["coh", "cond", "coh", "cond", "coh", "cond", "coh", "cond"]
    assert model.readout.d_read == 384
    assert model.readout_fiber_weights is not None and tuple(model.readout_fiber_weights.shape) == (24, 4)

    bundle = build_qubit_ensemble_optimizers(model, opt_cfg=QubitEnsembleOptConfig(vocab_lr=0.025))
    _assert_optimizer_partition_contract(model, bundle)
    ro_tel = qe_runner_mod._extract_readout_beta_telemetry(model)
    assert ro_tel["povm_beta"] == pytest.approx(1.48 * math.sqrt(384.0), abs=1.0e-3)


def test_multi_fiber_readout_zero_forbidden_ops_q4_and_step0_parity() -> None:
    """Verify `multi_fiber_readout=True` preserves 0 forbidden ops, 0 complex64, Q4, & Step-0 parity."""
    torch.manual_seed(9107)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _make_cfg(
        num_layers=8,
        macro_schedule="1:1",
        pairing_mode="born_butterfly",
        readout_mode="parseval_proto",
        num_registers=16,
        num_phases=32,
        subspace_dim=4,
        bond_dim=2,
        num_attn_heads=4,
        rays_per_register=8,
        multi_fiber_readout=True,
    )
    model = QubitEnsembleEntangledGPT(cfg).to(dev)
    idx = torch.randint(0, TEST_VALID_VOCAB_SIZE - 1, (2, 16), device=dev)
    idx[:, 8] = TEST_BOS_TOKEN_ID
    targets = torch.roll(idx, shifts=-1, dims=1)

    tel = audit_model_entanglement_and_impurity(model, idx, bos_token_id=TEST_BOS_TOKEN_ID, max_audit_tokens=16)
    _assert_q4_metrics(tel, subspace_dim=cfg.subspace_dim, require_adjacent_shared_30=(cfg.pairing_mode != "born_butterfly"))

    model.train()
    with _FullModelQuantumGuard() as guard_bb:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            pur_re, pur_im = model.forward_backbone(idx)
            assert pur_re.ndim == 5 and pur_re.size(-1) == 4
            h_read = model.readout.extract_readout_features(pur_re, pur_im, fiber_weights=model.readout_fiber_weights)
            loss_bb = h_read.float().square().sum()
        loss_bb.backward()
    assert guard_bb.forbidden_hits() == {}, f"multi_fiber trunk/POVM forbidden ops: {guard_bb.forbidden_hits()}"
    assert guard_bb.complex_ops == [], f"multi_fiber trunk/POVM complex64 ops: {guard_bb.complex_ops}"
    assert model.readout_fiber_weights is not None and model.readout_fiber_weights.grad is not None
    assert torch.isfinite(model.readout_fiber_weights.grad).all()

    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        loss_train, aux = model.forward_loss(idx, targets)
    assert torch.isfinite(loss_train) and "beta_eff" in aux
    loss_train.backward()
    assert model.readout.strategy.log_gain.grad is not None  # type: ignore[attr-defined]

    model.eval()
    model.prepare_eval_cache()
    with torch.no_grad():
        h_eval = model.extract_readout_features(idx)
        nll_sum, _, n_val = model.eval_chunked_logits_loss_top1(h_eval, targets, eval_chunk_size=128)
        fwd_eval, _ = model.forward_loss(idx, targets)
    assert abs(float(fwd_eval.item()) - (nll_sum / float(n_val))) < 0.02

