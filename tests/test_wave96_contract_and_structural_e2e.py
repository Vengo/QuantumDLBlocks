"""Always-Live CPU Structural, Compliance, and Mathematical-Oracle E2E Tests (`Wave 96`).

Provenance (`Wave 96` / `EXPERIMENT_PLAN_116.md` & `TEST_INFRA.md`):
- Strictly CPU-only (`0` GPU contention) and **ZERO SKIPS ALWAYS** (`0` skipped pre-landing and
  post-landing, passing `verify_agent_compliance.py` Gate `G5`).
- Validates Wave 95 wrap-up completion, `33/33` `.cache/frozen_legacy_hashes.json` parity,
  Official FineWeb Shard-0 (`20240520`, `>= 10,485,760` tokens) readiness, `StrictQuantumDispatchMode`,
  `Int8EquatorialPhaseTable`, `_TrainingShardReadSpy`, `--strict` AST / Rule-9 / `G1`/`G4` static
  checks on existing Wave 96 files, and parameterized (`>= 5` cases each) mathematical/interface
  contract oracles for every Wave 96 restoration and shootout component.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import socket
from typing import Any

import pytest
import torch

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy
from qdlblocks.layers.qubit_phase_lift import Int8EquatorialPhaseTable
from scripts.ast_signature_and_length_linter import LinterConfig, audit_python_file
from scripts.custom_autograd_efficiency_linter import lint_autograd_source
from scripts.verify_agent_compliance import (
    ComplianceConfig,
    evaluate_gate_g1,
    evaluate_gate_g4,
    snapshot_frozen_legacy_hashes,
)
from scripts.verify_plan import audit_plan_markdown, run_verify_plan
from tests.wave96_e2e_helpers import (
    BOS_TOKEN_ID,
    FINEWEB_MAGIC,
    FINEWEB_VAL_PATH,
    FROZEN_HASHES_PATH,
    FROZEN_LEGACY_COUNT,
    PADDED_VOCAB_SIZE,
    REPO_ROOT,
    SHARD0_REQUIRED_TOKENS,
    SPARSE_SURPRISE_CAP,
    SPARSE_SURPRISE_FLOOR,
    U1_ATOL_FP32,
    VALID_VOCAB_SIZE,
    WAVE95_WRAPUP_PATH,
    WAVE96_PLAN_PATH,
    WY_ATOL_FP32,
    bipartite_controlled_phase_ri,
    bipartite_local_unitaries_ri,
    bipartite_mcweeny_purify_ri,
    bipartite_partial_swap_ri,
    build_deterministic_repetition_sequence,
    build_isolated_cli_env,
    build_sparse_bd_attention_mask,
    compact_wy_block_apply_ri,
    compute_capped_reducible_surprise,
    create_synthetic_fineweb_dir,
    discover_existing_wave96_files,
    exact_bipartite_rho_a_purity_and_entropy,
    find_ast_attr_calls,
    measure_rule9_forward_backward_efficiency,
    oracle_born_povm_probs_and_nll,
    oracle_rare_repetition_nll,
    oracle_u1_born_gated_mlp,
    phase_rotate_ri,
    read_fineweb_header_and_token_capacity,
    select_sparse_hard_blocks,
    sequential_householder_apply_ri,
    validate_middle_band_t_distribution,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
EXPECTED_W95_COMPLETION_MARKER: str = "COMPLETE"
EXPECTED_SHARD0_PATH_STR: str = "fineweb_val_000000.bin"


# ==============================================================================
# 1. Wave 95 Gate, Frozen Legacy (33/33), Shard-0 Readiness, & Isolation Guards
# ==============================================================================
def test_w96_contract_wave95_wrapup_and_frozen_legacy_hashes() -> None:
    """Verify Wave 95 Phase-2 wrap-up is complete and all 33/33 frozen legacy SHA-256s match."""
    assert WAVE95_WRAPUP_PATH.is_file(), f"Missing Wave 95 wrap-up: {WAVE95_WRAPUP_PATH}"
    wrapup_text = WAVE95_WRAPUP_PATH.read_text(encoding="utf-8")
    assert EXPECTED_W95_COMPLETION_MARKER in wrapup_text
    assert "PHASE 2 GATES PASSED" in wrapup_text
    assert "3.9949" in wrapup_text

    assert FROZEN_HASHES_PATH.is_file(), f"Missing frozen legacy manifest: {FROZEN_HASHES_PATH}"
    manifest = json.loads(FROZEN_HASHES_PATH.read_text(encoding="utf-8"))
    expected: dict[str, str] = dict(manifest["hashes"])
    assert len(expected) == FROZEN_LEGACY_COUNT
    current = snapshot_frozen_legacy_hashes(REPO_ROOT)
    assert set(current.keys()) == set(expected.keys())
    for rel, digest in expected.items():
        assert current[rel] == digest, f"Frozen legacy file modified: {rel}"


def test_w96_contract_fineweb_shard0_validation_readiness() -> None:
    """Verify Official FineWeb Shard-0 header (`20240520`) & `>= 10.49M` tokens with zero train peeks."""
    assert FINEWEB_VAL_PATH.is_file(), f"Missing Shard-0 val file: {FINEWEB_VAL_PATH}"
    with _TrainingShardReadSpy() as spy:
        magic, declared_tokens, actual_tokens = read_fineweb_header_and_token_capacity(FINEWEB_VAL_PATH)
    assert spy.violations == [], f"Unexpected training shard read during val header check: {spy.violations}"
    assert magic == FINEWEB_MAGIC
    assert declared_tokens >= SHARD0_REQUIRED_TOKENS
    assert actual_tokens >= SHARD0_REQUIRED_TOKENS


def test_w96_contract_tmp_isolation_and_synthetic_shards(tmp_path: Path) -> None:
    """Verify `tmp_path` CLI env isolation (`QDL_DATA_DIR`, `:8765` guard) and synthetic `20240520` shards."""
    cache_dir, env = build_isolated_cli_env(tmp_path)
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["QDL_DATA_DIR"] == str(cache_dir)
    assert env["QDL_E2E_BLOCKED_PORTS"] == "8765"

    data_dir = create_synthetic_fineweb_dir(tmp_path, num_train_shards=2, num_tokens=1024)
    val_magic, val_decl, val_act = read_fineweb_header_and_token_capacity(data_dir / EXPECTED_SHARD0_PATH_STR)
    assert val_magic == FINEWEB_MAGIC and val_decl == 1024 and val_act == 1024
    assert (data_dir / "fineweb_train_000001.bin").is_file()
    assert (data_dir / "fineweb_train_000002.bin").is_file()
    assert socket.gethostname() != ""


# ==============================================================================
# 2. Live Core Auditors: StrictQuantumDispatchMode, Int8 Phases, & Zero-Peek Spy
# ==============================================================================
@pytest.mark.parametrize(
    "case",
    [
        ("exp", True),
        ("softmax", True),
        ("tanh", True),
        ("relu", True),
        ("complex64", True),
        ("rational_born", False),
        ("born_povm_log", False),
    ],
)
def test_w96_contract_strict_quantum_dispatch_mode(case: tuple[str, bool]) -> None:
    """Verify `StrictQuantumDispatchMode` catches forbidden ops/complex64 and passes algebraic rationals."""
    op_kind, expect_violation = case
    x = torch.randn(2, 8, requires_grad=True)
    with StrictQuantumDispatchMode() as mode:
        if op_kind == "exp":
            out = torch.exp(x).sum()
        elif op_kind == "softmax":
            out = torch.softmax(x, dim=-1).sum()
        elif op_kind == "tanh":
            out = torch.tanh(x).sum()
        elif op_kind == "relu":
            out = torch.relu(x).sum()
        elif op_kind == "complex64":
            c = x.to(torch.complex64)
            out = c.real.square().sum()
        elif op_kind == "rational_born":
            mod_sq = x.square()
            gate = mod_sq / (1.0 + mod_sq)
            out = (gate * x).square().sum()
        else:
            probs = (x.square() + 1.0e-6) / (x.square().sum(dim=-1, keepdim=True) + 8.0e-6)
            out = (-torch.log(probs)).mean()
        out.backward()

    has_forbidden = bool(mode.forbidden_hits()) or bool(mode.complex_alloc_ops)
    assert has_forbidden is expect_violation, f"op_kind={op_kind}: hits={mode.forbidden_hits()} c={mode.complex_alloc_ops}"


@pytest.mark.parametrize(
    "case",
    [
        (64, 8, 0.0),
        (128, 16, 4.5),
        (128, 32, -5.0),
        (256, 16, 12.7),
        (256, 32, -11.3),
    ],
)
def test_w96_contract_int8_equatorial_phase_parity_and_wrap(case: tuple[int, int, float]) -> None:
    """Verify `Int8EquatorialPhaseTable` achieves exact `INT8_DELTA == 0.0` and wraps to `[-pi, pi)`."""
    vocab, n_phases, shift = case
    torch.manual_seed(17)
    tbl = Int8EquatorialPhaseTable(vocab_size=vocab, num_phases=n_phases)
    with torch.no_grad():
        tbl.phase_fp32.add_(shift)
    tbl.wrap_phases_()
    assert float(tbl.phase_fp32.min().item()) >= -math.pi - 1.0e-6
    assert float(tbl.phase_fp32.max().item()) < math.pi + 1.0e-6

    idx = torch.randint(0, vocab, (2, 16))
    phi_before = tbl(idx).detach().clone()
    q_int8 = tbl.export_int8()
    assert q_int8.dtype == torch.int8
    assert int(q_int8.min().item()) >= -128 and int(q_int8.max().item()) <= 127
    tbl.load_int8_(q_int8)
    phi_after = tbl(idx).detach()
    assert float((phi_before - phi_after).abs().max().item()) == 0.0


@pytest.mark.parametrize(
    "probe_kind",
    [
        "builtins_open_train",
        "path_open_train",
        "np_memmap_train",
        "np_fromfile_train",
        "torch_load_train",
        "allowed_val_and_tmp",
    ],
)
def test_w96_contract_zero_data_peek_spy_non_vacuous(tmp_path: Path, probe_kind: str) -> None:
    """Verify `_TrainingShardReadSpy` traps illegal training-shard reads while allowing non-shard I/O."""
    data_dir = create_synthetic_fineweb_dir(tmp_path, num_train_shards=1, num_tokens=256)
    train_shard = data_dir / "fineweb_train_000001.bin"
    val_shard = data_dir / "fineweb_val_000000.bin"
    scratch_txt = tmp_path / "notes.txt"
    scratch_txt.write_text("ok", encoding="utf-8")

    with _TrainingShardReadSpy((train_shard,)) as spy:
        if probe_kind == "builtins_open_train":
            with open(train_shard, "rb") as fh:
                fh.read(16)
        elif probe_kind == "path_open_train":
            with train_shard.open("rb") as fh:
                fh.read(16)
        elif probe_kind == "np_memmap_train":
            import numpy as np

            _ = np.memmap(train_shard, dtype=np.uint16, mode="r", offset=1024)
        elif probe_kind == "np_fromfile_train":
            import numpy as np

            _ = np.fromfile(train_shard, dtype=np.int32, count=8)
        elif probe_kind == "torch_load_train":
            try:
                torch.load(train_shard, weights_only=True)
            except Exception:
                pass
        else:
            _ = read_fineweb_header_and_token_capacity(val_shard)
            _ = scratch_txt.read_text(encoding="utf-8")

    if probe_kind == "allowed_val_and_tmp":
        assert spy.violations == []
    else:
        assert len(spy.violations) >= 1, f"Spy failed to trap {probe_kind}"


# ==============================================================================
# 3. Parameterized Mathematical & Interface Oracles (Tiers 1 & 2 Contracts)
# ==============================================================================
@pytest.mark.parametrize("theta", [0.0, 0.37, math.pi / 2.0, 2.41, -1.73, 2.0 * math.pi])
def test_w96_contract_u1_born_mlp_equivariance_oracle(theta: float) -> None:
    """Verify U(1) equivariance `f(e^{i theta} z) == e^{i theta} f(z)` and gate invariance."""
    torch.manual_seed(21)
    zg_re, zg_im = torch.randn(4, 16, 32), torch.randn(4, 16, 32)
    zu_re, zu_im = torch.randn(4, 16, 32), torch.randn(4, 16, 32)

    out_re, out_im, gate = oracle_u1_born_gated_mlp(zg_re, zg_im, zu_re, zu_im)
    zg_rot_re, zg_rot_im = phase_rotate_ri(zg_re, zg_im, theta)
    zu_rot_re, zu_rot_im = phase_rotate_ri(zu_re, zu_im, theta)
    out_rot_re, out_rot_im, gate_rot = oracle_u1_born_gated_mlp(zg_rot_re, zg_rot_im, zu_rot_re, zu_rot_im)

    exp_re, exp_im = phase_rotate_ri(out_re, out_im, theta)
    assert float((out_rot_re - exp_re).abs().max().item()) <= U1_ATOL_FP32
    assert float((out_rot_im - exp_im).abs().max().item()) <= U1_ATOL_FP32
    assert float((gate_rot - gate).abs().max().item()) <= U1_ATOL_FP32


@pytest.mark.parametrize("scale", [0.0, 1.0e-6, 1.0, 1.0e2, 1.0e3])
def test_w96_contract_u1_born_mlp_boundary_scales(scale: float) -> None:
    """Verify Born-intensity gate `|z|^2/(1+|z|^2)` stays finite and in `[0, 1)` from 0 to 1e3."""
    torch.manual_seed(22)
    zg_re = torch.randn(2, 8, 16) * scale
    zg_im = torch.randn(2, 8, 16) * scale
    zu_re = torch.randn(2, 8, 16) * max(1.0, scale)
    zu_im = torch.randn(2, 8, 16) * max(1.0, scale)
    out_re, out_im, gate = oracle_u1_born_gated_mlp(zg_re, zg_im, zu_re, zu_im)
    assert torch.isfinite(out_re).all() and torch.isfinite(out_im).all() and torch.isfinite(gate).all()
    assert float(gate.min().item()) >= 0.0 and float(gate.max().item()) <= 1.0
    if scale == 0.0:
        assert float(gate.abs().max().item()) == 0.0


@pytest.mark.parametrize(
    "state_kind",
    [
        "product_pure",
        "max_entangled",
        "partial_swap_entangled",
        "local_unitary_invariance",
        "controlled_phase_entangler",
        "mcweeny_purification",
    ],
)
def test_w96_contract_bipartite_matrix_entanglement_oracle(state_kind: str) -> None:
    """Verify `Psi in C^{d x d}` ops, exact `rho_A = Psi Psi^H` purity/entropy, and McWeeny."""
    torch.manual_seed(33)
    d = 8
    u = torch.randn(d, 1)
    v = torch.randn(1, d)
    prod_re = (u @ v) / (u.norm() * v.norm())
    prod_im = torch.zeros_like(prod_re)

    if state_kind == "product_pure":
        purity, entropy = exact_bipartite_rho_a_purity_and_entropy(prod_re, prod_im)
        assert float(purity.item()) == pytest.approx(1.0, abs=1.0e-5)
        assert float(entropy.item()) == pytest.approx(0.0, abs=1.0e-5)
    elif state_kind == "max_entangled":
        psi_re = torch.eye(d) / math.sqrt(d)
        psi_im = torch.zeros_like(psi_re)
        purity, entropy = exact_bipartite_rho_a_purity_and_entropy(psi_re, psi_im)
        assert float(purity.item()) == pytest.approx(1.0 / d, abs=1.0e-5)
        assert float(entropy.item()) == pytest.approx(math.log(d), abs=1.0e-4)
    elif state_kind == "partial_swap_entangled":
        u_asym = torch.randn(d, 1)
        v_asym = torch.randn(1, d)
        asym_re = (u_asym @ v_asym) / (u_asym.norm() * v_asym.norm())
        sw_re, sw_im = bipartite_partial_swap_ri(asym_re, torch.zeros_like(asym_re), math.pi / 4.0)
        purity, entropy = exact_bipartite_rho_a_purity_and_entropy(sw_re, sw_im)
        assert 1.0 / d <= float(purity.item()) < 0.99
        assert float(entropy.item()) > 0.05
    elif state_kind == "local_unitary_invariance":
        psi_re = torch.randn(d, d)
        psi_im = torch.randn(d, d)
        q_a, _ = torch.linalg.qr(torch.randn(d, d))
        q_b, _ = torch.linalg.qr(torch.randn(d, d))
        z = torch.zeros_like(q_a)
        rot_re, rot_im = bipartite_local_unitaries_ri(psi_re, psi_im, (q_a, z), (q_b, z))
        p0, s0 = exact_bipartite_rho_a_purity_and_entropy(psi_re, psi_im)
        p1, s1 = exact_bipartite_rho_a_purity_and_entropy(rot_re, rot_im)
        assert float((p0 - p1).abs().item()) <= 1.0e-5
        assert float((s0 - s1).abs().item()) <= 1.0e-5
    elif state_kind == "controlled_phase_entangler":
        uni_re = torch.full((d, d), 1.0 / d)
        uni_im = torch.zeros_like(uni_re)
        phi_ab = torch.eye(d) * math.pi
        cp_re, cp_im = bipartite_controlled_phase_ri(uni_re, uni_im, phi_ab)
        purity, entropy = exact_bipartite_rho_a_purity_and_entropy(cp_re, cp_im)
        assert float(purity.item()) < 0.90 and float(entropy.item()) > 0.1
    else:
        psi_re = torch.eye(d) * 0.7
        psi_re[0, 0] = 0.95
        psi_im = torch.zeros_like(psi_re)
        mc_re, mc_im = bipartite_mcweeny_purify_ri(psi_re, psi_im)
        g_re = mc_re.t() @ mc_re + mc_im.t() @ mc_im
        assert torch.isfinite(mc_re).all()
        assert float((g_re - g_re @ g_re).abs().max().item()) < float((psi_re.t() @ psi_re - (psi_re.t() @ psi_re) @ (psi_re.t() @ psi_re)).abs().max().item())


@pytest.mark.parametrize("seq_len", [1, 15, 63, 64, 65])
def test_w96_contract_compact_wy_chunk_parity_oracle(seq_len: int) -> None:
    """Verify Compact-WY `I + V T V^H` matches sequential `H_{T-1}...H_0` across chunk boundaries."""
    torch.manual_seed(41 + seq_len)
    b, d_h = 2, 16
    x_re = torch.randn(b, d_h)
    x_im = torch.randn(b, d_h)
    v_re = torch.randn(b, seq_len, d_h)
    v_im = torch.randn(b, seq_len, d_h)
    norm_sq = (v_re.square() + v_im.square()).sum(dim=-1).clamp(min=1.0e-8)
    betas = 2.0 / norm_sq

    seq_re, seq_im = sequential_householder_apply_ri(x_re, x_im, v_re, v_im, betas)
    wy_re, wy_im = compact_wy_block_apply_ri(x_re, x_im, v_re, v_im, betas, chunk_size=64)
    assert float((seq_re - wy_re).abs().max().item()) <= WY_ATOL_FP32
    assert float((seq_im - wy_im).abs().max().item()) <= WY_ATOL_FP32

    in_norm = (x_re.square() + x_im.square()).sum(dim=-1)
    out_norm = (wy_re.square() + wy_im.square()).sum(dim=-1)
    assert float((in_norm - out_norm).abs().max().item()) <= 1.0e-4


@pytest.mark.parametrize(
    "wy_case",
    [
        "zero_reflector",
        "parallel_reflectors",
        "bos_reset_isolation",
        "non_commutative_pair_a",
        "non_commutative_pair_b",
    ],
)
def test_w96_contract_compact_wy_edge_and_noncommutativity(wy_case: str) -> None:
    """Verify zero/parallel Householder edges, `<BOS>` reset, and strict non-commutativity."""
    torch.manual_seed(53)
    d_h = 8
    x_re = torch.randn(1, d_h)
    x_im = torch.randn(1, d_h)

    if wy_case == "zero_reflector":
        v_re = torch.zeros(1, 4, d_h)
        v_im = torch.zeros(1, 4, d_h)
        betas = torch.zeros(1, 4)
        out_re, out_im = compact_wy_block_apply_ri(x_re, x_im, v_re, v_im, betas)
        assert float((out_re - x_re).abs().max().item()) == 0.0
        assert float((out_im - x_im).abs().max().item()) == 0.0
    elif wy_case == "parallel_reflectors":
        v0_re = torch.randn(1, 1, d_h)
        v0_im = torch.randn(1, 1, d_h)
        v_re = v0_re.expand(1, 2, d_h).clone()
        v_im = v0_im.expand(1, 2, d_h).clone()
        betas = (2.0 / (v_re.square() + v_im.square()).sum(dim=-1)).contiguous()
        out_re, out_im = compact_wy_block_apply_ri(x_re, x_im, v_re, v_im, betas)
        assert float((out_re - x_re).abs().max().item()) <= WY_ATOL_FP32
        assert float((out_im - x_im).abs().max().item()) <= WY_ATOL_FP32
    elif wy_case == "bos_reset_isolation":
        v_re = torch.randn(1, 4, d_h)
        v_im = torch.randn(1, 4, d_h)
        betas = 2.0 / (v_re.square() + v_im.square()).sum(dim=-1)
        bos_mask = torch.tensor([[True, False, False, False]])
        v_re_mut = v_re.clone()
        v_re_mut[0, 0] = 9.0
        o1_re, o1_im = compact_wy_block_apply_ri(x_re, x_im, v_re, v_im, betas, bos_mask=bos_mask)
        o2_re, o2_im = compact_wy_block_apply_ri(x_re, x_im, v_re_mut, v_im, betas, bos_mask=bos_mask)
        assert float((o1_re - o2_re).abs().max().item()) == 0.0
        assert float((o1_im - o2_im).abs().max().item()) == 0.0
    else:
        shift = 0.0 if wy_case == "non_commutative_pair_a" else 1.3
        v_re = torch.randn(1, 2, d_h) + shift
        v_im = torch.randn(1, 2, d_h) - shift
        betas = 2.0 / (v_re.square() + v_im.square()).sum(dim=-1)
        o1_re, o1_im = compact_wy_block_apply_ri(x_re, x_im, v_re, v_im, betas)
        o2_re, o2_im = compact_wy_block_apply_ri(x_re, x_im, v_re.flip(1), v_im.flip(1), betas.flip(1))
        diff = float(((o1_re - o2_re).square() + (o1_im - o2_im).square()).sum().sqrt().item())
        assert diff > 1.0e-3


@pytest.mark.parametrize(
    "case",
    [
        (1.0, False, 16, VALID_VOCAB_SIZE - 1),
        (2.0, False, 16, 0),
        (1.0, False, 1, 123),
        (1.0, True, 8, -100),
        (2.0, True, 4, VALID_VOCAB_SIZE),
    ],
)
def test_w96_contract_born_povm_50304_mask_oracle(case: tuple[float, bool, int, int]) -> None:
    """Verify `50,304`-col `128`-aligned Born POVM mask zeros padding and handles all-`-100`."""
    power_p, all_ignored, seq_len, tok_id = case
    assert PADDED_VOCAB_SIZE % 128 == 0 and PADDED_VOCAB_SIZE > VALID_VOCAB_SIZE
    torch.manual_seed(61)
    scores_sq = torch.rand(1, seq_len, PADDED_VOCAB_SIZE) + 0.05
    scores_sq[..., VALID_VOCAB_SIZE:] = 100.0
    w_vocab = torch.ones(PADDED_VOCAB_SIZE)
    w_vocab[VALID_VOCAB_SIZE:] = 500.0
    targets = torch.full((1, seq_len), tok_id, dtype=torch.long)

    probs, mean_nll, hits, n_valid = oracle_born_povm_probs_and_nll(
        scores_sq, w_vocab, targets, valid_vocab=VALID_VOCAB_SIZE, power_p=power_p
    )
    assert float(probs[..., VALID_VOCAB_SIZE:].abs().max().item()) == 0.0
    assert float((probs[..., :VALID_VOCAB_SIZE].sum(dim=-1) - 1.0).abs().max().item()) <= 1.0e-5
    assert torch.isfinite(mean_nll)
    if all_ignored:
        assert n_valid == 0 and float(mean_nll.item()) == 0.0 and float(hits.item()) == 0.0
    else:
        assert n_valid == seq_len


@pytest.mark.parametrize(
    "case",
    [
        (16, 0.25, False),
        (16, 0.375, False),
        (16, 0.50, False),
        (32, 0.25, True),
        (32, 0.50, True),
    ],
)
def test_w96_contract_sparse_bd_mask_and_middle_band_oracle(case: tuple[int, float, bool]) -> None:
    """Verify `1.25xL–1.5xL` sparse hard-block causal isolation, surprise cap, & middle-band `t`."""
    blk_sz, ratio, flat_scores = case
    seq_len = 128
    torch.manual_seed(71)
    ar_losses = torch.zeros(1, seq_len) if flat_scores else torch.rand(1, seq_len) * 10.0
    uni_losses = torch.zeros(1, seq_len) if flat_scores else torch.rand(1, seq_len) * 2.0
    surprise = compute_capped_reducible_surprise(ar_losses, uni_losses)
    assert not surprise.requires_grad
    assert float(surprise.min().item()) >= SPARSE_SURPRISE_FLOOR - 1.0e-6
    assert float(surprise.max().item()) <= SPARSE_SURPRISE_CAP + SPARSE_SURPRISE_FLOOR + 1.0e-6

    sel, total_len = select_sparse_hard_blocks(surprise, blk_sz, ratio)
    assert int(1.25 * seq_len) <= total_len <= int(1.50 * seq_len)
    mask = build_sparse_bd_attention_mask(seq_len, sel[0], blk_sz)
    assert not bool(mask[:seq_len, seq_len:].any().item())

    k_sel = sel.size(-1)
    for slot in range(k_sel):
        b_id = int(sel[0, slot].item())
        z0 = seq_len + slot * blk_sz
        z1 = z0 + blk_sz
        assert not bool(mask[z0:z1, b_id * blk_sz : seq_len].any().item())
        for other in range(k_sel):
            if other != slot:
                oz0 = seq_len + other * blk_sz
                assert not bool(mask[z0:z1, oz0 : oz0 + blk_sz].any().item())

    doc_ids = torch.zeros(seq_len, dtype=torch.long)
    doc_ids[seq_len // 2 :] = 1
    mask_doc = build_sparse_bd_attention_mask(seq_len, sel[0], blk_sz, doc_ids=doc_ids)
    assert not bool(mask_doc[seq_len // 2 : seq_len, : seq_len // 2].any().item())
    for slot in range(k_sel):
        b_id = int(sel[0, slot].item())
        z0 = seq_len + slot * blk_sz
        z1 = z0 + blk_sz
        if b_id * blk_sz >= seq_len // 2:
            assert not bool(mask_doc[z0:z1, : seq_len // 2].any().item())
        for other in range(k_sel):
            if other != slot:
                oz0 = seq_len + other * blk_sz
                assert not bool(mask_doc[z0:z1, oz0 : oz0 + blk_sz].any().item())

    beta_dist = torch.distributions.Beta(torch.tensor(4.0), torch.tensor(4.0))
    middle_samples = beta_dist.sample((1000,))
    uniform_samples = 0.05 + 0.90 * torch.rand(1000)
    assert validate_middle_band_t_distribution(middle_samples)["passed"] == 1.0
    assert validate_middle_band_t_distribution(uniform_samples)["passed"] == 0.0


@pytest.mark.parametrize(
    "rep_case",
    [
        "standard_bos_reset",
        "zero_repeat_unique",
        "single_token",
        "bos_separates_identical",
        "deterministic_repeat",
    ],
)
def test_w96_contract_repetition_diagnostic_oracle(rep_case: str) -> None:
    """Verify `<BOS>`-resetting 1st-vs-2nd+ repetition NLL oracle across edge cases."""
    rare_set = {48101, 49203, 12345, 23456}
    if rep_case == "standard_bos_reset":
        seq, first_pos, rep_pos = build_deterministic_repetition_sequence()
        nll = torch.full((seq.numel(),), 5.0)
        nll[rep_pos] = 2.0
        out = oracle_rare_repetition_nll(nll, seq, rare_set)
        assert out["first_count"] == float(len(first_pos))
        assert out["repeat_count"] == float(len(rep_pos))
        assert out["first_occ_nll"] == pytest.approx(5.0)
        assert out["repeat_occ_nll"] == pytest.approx(2.0)
        assert out["delta_nll"] == pytest.approx(-3.0)
    elif rep_case == "zero_repeat_unique":
        seq = torch.tensor([10, 48101, 49203, 12345, 23456])
        nll = torch.full((seq.numel(),), 4.0)
        out = oracle_rare_repetition_nll(nll, seq, rare_set)
        assert out["first_count"] == 4.0 and out["repeat_count"] == 0.0
        assert math.isfinite(out["first_occ_nll"]) and math.isfinite(out["repeat_occ_nll"])
    elif rep_case == "single_token":
        seq = torch.tensor([48101])
        nll = torch.tensor([3.5])
        out = oracle_rare_repetition_nll(nll, seq, rare_set)
        assert out["first_count"] == 1.0 and out["repeat_count"] == 0.0
    elif rep_case == "bos_separates_identical":
        seq = torch.tensor([48101, BOS_TOKEN_ID, 48101])
        nll = torch.tensor([4.0, 1.0, 4.0])
        out = oracle_rare_repetition_nll(nll, seq, rare_set)
        assert out["first_count"] == 2.0 and out["repeat_count"] == 0.0
    else:
        seq, _, rep_pos = build_deterministic_repetition_sequence()
        nll = torch.linspace(1.0, 6.0, seq.numel())
        nll[rep_pos] = 1.5
        a = oracle_rare_repetition_nll(nll, seq, rare_set)
        b = oracle_rare_repetition_nll(nll, seq, rare_set)
        assert a == b


# ==============================================================================
# 4. Live --strict AST, Rule-9, G1/G4 Static Checks on Existing Wave 96 Files
# ==============================================================================
def test_w96_contract_ast_strict_rule9_and_static_compliance() -> None:
    """Verify `--strict` AST, Rule-9 autograd, zero-`;`, and G1/G4 static checks on live Wave 96 files."""
    files = discover_existing_wave96_files()
    assert len(files) >= 3, f"Expected >= 3 Wave 96 files, found {files}"
    rel_files = tuple(str(p.relative_to(REPO_ROOT)) for p in files)
    linter_cfg = LinterConfig(paths=rel_files, strict=True)
    for fpath in files:
        row = audit_python_file(str(fpath), linter_cfg)
        assert row["passed"], f"Strict AST failed for {row['path']}: {row['violations']}"
        _, ag_violations = lint_autograd_source(fpath.read_text(encoding="utf-8"), file_path=row["path"])
        assert ag_violations == [], f"Rule-9 violations in {row['path']}: {ag_violations}"
        is_hot_src = fpath.parent.name in ("kernels", "layers", "models") and fpath.name.startswith("wave96_")
        if is_hot_src:
            assert find_ast_attr_calls(fpath, "item") == [], f"Forbidden .item() in hot-path {row['path']}"
        if fpath.name.startswith(("wave96_", "bench_wave96_", "run_wave96_", "eval_wave96_")) and "e2e_helpers" not in fpath.name:
            assert find_ast_attr_calls(fpath, "scatter_add") == [], f"Forbidden scatter_add in {row['path']}"
            assert find_ast_attr_calls(fpath, "scatter_add_") == [], f"Forbidden scatter_add_ in {row['path']}"

    comp_cfg = ComplianceConfig(
        files=rel_files,
        frozen_baseline=str(FROZEN_HASHES_PATH.relative_to(REPO_ROOT)),
        skip_pytest=True,
        skip_runtime_g4=True,
    )
    g1 = evaluate_gate_g1(comp_cfg)
    g4 = evaluate_gate_g4(comp_cfg)
    assert g1.passed, f"G1 failed: {g1.violations}"
    assert g4.passed, f"G4 static failed: {g4.violations}"

    if WAVE96_PLAN_PATH.is_file():
        pre_stats = audit_plan_markdown(WAVE96_PLAN_PATH)
        assert pre_stats["pre_review_pass"], f"EXPERIMENT_PLAN_116.md pre-review failed: {pre_stats}"
        import argparse

        ns = argparse.Namespace(plan="116", stage="all", dry_run=True, skip_pytest=True, checkpoint=None, json_out=None)
        plan_rep = run_verify_plan(ns)
        assert plan_rep["metrics"]["overall_pass"], f"verify_plan failed: {plan_rep}"


def test_w96_contract_rule9_square_backward_and_double_pass_probe() -> None:
    """Verify `Wave96Rule9DispatchMode` passes `.square()`/`rsqrt()` bwd while trapping double-pass `pow`."""
    w = torch.randn(8, 8, requires_grad=True)
    x = torch.randn(4, 8)
    ok_rep = measure_rule9_forward_backward_efficiency(
        lambda: ((x @ w) * torch.rsqrt((x @ w).square().sum(-1, keepdim=True) + 1e-6)).square().sum()
    )
    assert ok_rep["passed"] and ok_rep["bwd_square_ratio"] <= 1.05, (
        f"Compliant .square()/rsqrt() false-failed Rule-9: {ok_rep}"
    )

    class _DoublePowFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, inp: Tensor) -> Tensor:
            ctx.save_for_backward(inp)
            return inp.pow(1.5).sum()

        @staticmethod
        def backward(ctx: Any, g: Tensor) -> Tensor:
            (inp,) = ctx.saved_tensors
            return g * (inp.pow(0.5) + inp.pow(0.5))

    bad_rep = measure_rule9_forward_backward_efficiency(lambda: _DoublePowFn.apply(w))
    assert not bad_rep["passed"] and bad_rep["bwd_pow_ratio"] > 1.05

    class _DoubleSquareBwdFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, inp: Tensor) -> Tensor:
            ctx.save_for_backward(inp)
            return inp.square().sum()

        @staticmethod
        def backward(ctx: Any, g: Tensor) -> Tensor:
            (inp,) = ctx.saved_tensors
            return g * (inp.pow(1.0) + inp.pow(1.0))

    bad_sq_rep = measure_rule9_forward_backward_efficiency(lambda: _DoubleSquareBwdFn.apply(w.detach().requires_grad_(True)))
    assert not bad_sq_rep["passed"] and bad_sq_rep["bwd_square_ratio"] > 1.05
