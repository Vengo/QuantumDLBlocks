"""Shared Opaque-Box Helpers, Isolation Guards, and Pure-Math Oracles for Wave 96 E2E Tests.

Provenance (`Wave 96` / `EXPERIMENT_PLAN_116.md` & `TEST_INFRA.md`):
- Reuses `tests.e2e.conftest` (`make_isolated_env`, `write_synthetic_fineweb_shard`, `run_cli`)
  for `tmp_path` + `QDL_DATA_DIR` isolation and CPU-only subprocess execution.
- Implements independent pure-math reference oracles (zero `exp`/`softmax`/`tanh`/`relu`,
  zero `complex64`/`complex128`) for:
  1. $U(1)$-equivariant Born-intensity gated MLP `(|z_gate|^2 / (1 + |z_gate|^2)) * z_up`.
  2. Bipartite matrix state `Psi in C^{d x d}`, `(U_A x U_B) Psi`, Partial-SWAP, controlled phase,
     2-GEMM McWeeny purification, and exact `rho_A = Psi Psi^H` purity / von Neumann entropy.
  3. `128`-aligned `50,304`-col Born POVM probability normalization over `0..50256`.
  4. Chunkwise Compact-WY Block Householder `I + V T V^H` vs sequential `H_k ... H_1` + `<BOS>` reset.
  5. Sparse hard-block `1.25xL–1.5xL` causal/prefix isolation, capped/reducible AR surprise,
     and middle-band `t in [0.35, 0.75]` distribution validation.
  6. Deterministic rare/tail-BPE & repeating entity/acronym 1st-vs-2nd+ NLL sequence oracle.
  7. AST `.item()` / `scatter_add` scanner & Rule-9 (`OpCountingDispatchMode` + `FlopCounterMode`) helper.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import fields
import importlib
import inspect
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor
from torch.utils.flop_counter import FlopCounterMode

_REPO_ROOT_BOOTSTRAP: Path = Path(__file__).resolve().parents[1]
_SRC_DIR_BOOTSTRAP: Path = _REPO_ROOT_BOOTSTRAP / "src"
for _p in (str(_REPO_ROOT_BOOTSTRAP), str(_SRC_DIR_BOOTSTRAP)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.autograd_efficiency_auditor import (  # noqa: E402
    DEFAULT_FORBIDDEN_POLYNOMIAL_OPS,
    OpCountingDispatchMode,
)
from tests.e2e.conftest import (  # noqa: E402
    FINEWEB_HEADER_INTS,
    FINEWEB_MAGIC,
    REPO_ROOT,
    SYNTH_BOS_TOKEN_ID,
    SYNTH_VALID_VOCAB,
    TINY_BOS_TOKEN_ID,
    TINY_MASK_TOKEN_ID,
    TINY_VALID_VOCAB_SIZE,
    TINY_VOCAB_SIZE,
    VENV_PYTHON,
    make_isolated_env,
    run_cli,
    write_synthetic_fineweb_shard,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_116.md & TEST_INFRA.md
# ==============================================================================
CUDA_AVAIL: bool = torch.cuda.is_available() and os.environ.get("QDL_SKIP_GPU_E2E") != "1"
DEVICE: torch.device = torch.device("cuda" if CUDA_AVAIL else "cpu")

WAVE95_WRAPUP_PATH: Path = REPO_ROOT / "docs" / "SESSION_WRAPUP_WAVE95_HIGH_MFU_QUANTUM_LM.md"
WAVE96_PLAN_PATH: Path = REPO_ROOT / "EXPERIMENT_PLAN_116.md"
WAVE96_WRAPUP_PATH: Path = REPO_ROOT / "docs" / "SESSION_WRAPUP_WAVE96_QUANTUM_RESTORATION_AND_SHOOTOUT.md"
BUILDING_BLOCKS_PATH: Path = REPO_ROOT / "docs" / "BUILDING_BLOCKS.md"
FROZEN_HASHES_PATH: Path = REPO_ROOT / ".cache" / "frozen_legacy_hashes.json"
FINEWEB_VAL_PATH: Path = REPO_ROOT / ".cache" / "fineweb_100M" / "fineweb_val_000000.bin"

FROZEN_LEGACY_COUNT: int = 33
SHARD0_REQUIRED_TOKENS: int = 10_485_760
FINEWEB_HEADER_BYTES: int = FINEWEB_HEADER_INTS * 4

VALID_VOCAB_SIZE: int = 50257
PADDED_VOCAB_SIZE: int = 50304
BOS_TOKEN_ID: int = 50256
MASK_TOKEN_ID: int = 50257
VOCAB_ALIGNMENT: int = 128

U1_ATOL_FP32: float = 1.0e-5
U1_ATOL_BF16: float = 2.0e-2
WY_ATOL_FP32: float = 1.0e-5
POVM_EPS: float = 1.0e-12
EIG_EPS: float = 1.0e-12

RULE9_MAX_POW_RATIO: float = 1.05
RULE9_MAX_MM_RATIO: float = 3.05
RULE9_MAX_FLOP_RATIO: float = 3.5

MIDDLE_BAND_LOW: float = 0.35
MIDDLE_BAND_HIGH: float = 0.75
MIDDLE_BAND_MIN_FRAC: float = 0.65
MIDDLE_BAND_MEDIAN_MIN: float = 0.40
MIDDLE_BAND_MEDIAN_MAX: float = 0.70

SPARSE_SURPRISE_CAP: float = 6.0
SPARSE_SURPRISE_FLOOR: float = 0.15
WAVE96_BD_SURPRISE_FLOOR: float = SPARSE_SURPRISE_FLOOR
SPARSE_CANVAS_MIN_RATIO: float = 0.25
SPARSE_CANVAS_MAX_RATIO: float = 0.50

MFU_TARGET_5060TI: float = 0.50
MAX_OPT_OVERHEAD_FRAC: float = 0.05

FORBIDDEN_TRAIN_EIG_OPS: tuple[str, ...] = (
    "aten._linalg_eigh",
    "aten.linalg_eigh",
    "aten._linalg_svd",
    "aten.linalg_svd",
    "aten.symeig",
)

WAVE96_CANDIDATE_PATHS: tuple[str, ...] = (
    "src/qdlblocks/kernels/wave96_sparse_bd_attn_custom_op.py",
    "src/qdlblocks/layers/wave96_quantum_blocks.py",
    "src/qdlblocks/layers/wave96_born_povm_readout.py",
    "src/qdlblocks/models/wave96_quantum_speedrun_gpt.py",
    "src/qdlblocks/optim/wave96_optimizers.py",
    "src/qdlblocks/benchmarks/wave96_repetition_diagnostic.py",
    "scripts/bench_wave96_mfu.py",
    "scripts/run_wave96_speedrun.py",
    "scripts/run_wave96_bd_shootout.py",
    "scripts/eval_wave96_diagnostics.py",
    "tests/test_wave96_quantum_restoration_unit.py",
    "tests/wave96_e2e_helpers.py",
    "tests/test_wave96_contract_and_structural_e2e.py",
    "tests/test_wave96_quantum_restoration_e2e.py",
)


# ==============================================================================
# Pre-Landing Module/Script Guards & Isolation Builders
# ==============================================================================
def require_wave96_module(mod_name: str) -> Any:
    """Import an optional Wave 96 module via `pytest.importorskip` until M1–M4 land."""
    return pytest.importorskip(mod_name, reason=f"Wave 96 module `{mod_name}` not yet landed")


def require_wave96_path(rel_path: str) -> Path:
    """Return `REPO_ROOT / rel_path` or skip cleanly until the Wave 96 artifact lands."""
    target = REPO_ROOT / rel_path
    if not target.is_file():
        pytest.skip(f"Wave 96 artifact not yet landed: {rel_path}")
    return target


def build_isolated_cli_env(
    tmp_path: Path,
    extra: dict[str, str] | None = None,
) -> tuple[Path, dict[str, str]]:
    """Create an isolated CPU-only `QDL_DATA_DIR` and port-blocked environment under `tmp_path`."""
    cache_dir = tmp_path / "qdl_cache"
    env = make_isolated_env(cache_dir, extra=extra)
    env["QDL_SKIP_GPU_E2E"] = "1"
    return cache_dir, env


def create_synthetic_fineweb_dir(
    tmp_path: Path,
    *,
    num_train_shards: int = 1,
    num_tokens: int = 2048,
    valid_vocab: int = TINY_VALID_VOCAB_SIZE,
    bos_id: int = TINY_BOS_TOKEN_ID,
) -> Path:
    """Write synthetic `20240520` FineWeb validation and training `.bin` shards in `tmp_path`."""
    data_dir = tmp_path / "fineweb_synth"
    write_synthetic_fineweb_shard(
        data_dir / "fineweb_val_000000.bin",
        num_tokens=num_tokens,
        vocab_size=valid_vocab,
        bos_token_id=bos_id,
        seed=101,
    )
    for i in range(1, num_train_shards + 1):
        write_synthetic_fineweb_shard(
            data_dir / f"fineweb_train_{i:06d}.bin",
            num_tokens=num_tokens,
            vocab_size=valid_vocab,
            bos_token_id=bos_id,
            seed=200 + i,
        )
    return data_dir


def read_fineweb_header_and_token_capacity(path: Path) -> tuple[int, int, int]:
    """Read only the 1024-byte FineWeb header and compute uint16 token count from file size."""
    fsize = path.stat().st_size
    with path.open("rb") as fh:
        raw_hdr = fh.read(FINEWEB_HEADER_BYTES)
    hdr = np.frombuffer(raw_hdr, dtype=np.int32)
    magic = int(hdr[0]) if hdr.size >= 1 else -1
    declared_tokens = int(hdr[2]) if hdr.size >= 3 else 0
    actual_tokens = max(0, (fsize - FINEWEB_HEADER_BYTES) // 2)
    return magic, declared_tokens, actual_tokens


def make_tiny_wave96_cfg(
    cfg_cls: type[Any],
    *,
    topology: str = "unlooped",
    readout_mode: str = "untied",
    valid_vocab: int = TINY_VALID_VOCAB_SIZE,
    vocab_size: int = TINY_VOCAB_SIZE,
    max_seq_len: int = 128,
) -> Any:
    """Construct a tiny CPU/GPU-safe `Wave96QuantumConfig` matching only present dataclass fields."""
    candidates: dict[str, Any] = {
        "complex_dim": 64,
        "d_c": 64,
        "num_heads": 4,
        "head_dim": 16,
        "num_phases": 32,
        "num_phase_cols": 32,
        "ve_num_phases": 32,
        "topology_mode": topology,
        "num_layers": 4,
        "prelude_layers": 1,
        "core_layers": 1,
        "coda_layers": 1,
        "num_loops": 2,
        "bipartite_dim": 8,
        "bipartite_mat_dim": 8,
        "bipartite_num_heads": 1,
        "mat_dim": 8,
        "num_mat_heads": 1,
        "householder_dim": 32,
        "wy_head_dim": 32,
        "wy_chunk_size": 16,
        "compact_wy_layers": (1, 3),
        "mlp_expansion": 2.0,
        "mlp_mult": 2.0,
        "window_size": 32,
        "max_seq_len": max_seq_len,
        "vocab_size": vocab_size,
        "valid_vocab_size": valid_vocab,
        "bos_token_id": valid_vocab - 1,
        "mask_token_id": valid_vocab,
        "readout_mode": readout_mode,
        "readout_chunk_tokens": 32,
        "chunk_tokens": 32,
        "num_ve_banks": 3,
        "hard_block_ratio": 0.375,
        "bd_surprise_floor": SPARSE_SURPRISE_FLOOR,
        "use_v75_upgrades": True,
        "bfloat16_weights": CUDA_AVAIL,
        "use_triton_attn": CUDA_AVAIL,
        "use_triton_ce": CUDA_AVAIL,
    }
    valid_names = {f.name for f in fields(cfg_cls)} if hasattr(cfg_cls, "__dataclass_fields__") else set(candidates)
    filtered = {k: v for k, v in candidates.items() if k in valid_names}
    return cfg_cls(**filtered)


def make_wave96_born_mlp(blk_mod: Any, d_c: int, mult: float = 2.0) -> Any:
    """Instantiate `Wave96BornGatedComplexMLP` aligning `PROJECT.md` and `EXPERIMENT_PLAN_116.md`."""
    cls = blk_mod.Wave96BornGatedComplexMLP
    params = inspect.signature(cls.__init__).parameters
    if "mlp_mult" in params:
        return cls(d_c, mlp_mult=mult)
    if "mlp_expansion" in params:
        return cls(d_c, mlp_expansion=mult)
    return cls(d_c)


def make_wave96_bipartite_entangler(blk_mod: Any, d_c: int = 64) -> Any:
    """Instantiate `Wave96BipartiteMatrixEntangler` via `d_c` or `Wave96BipartiteConfig`."""
    cls = blk_mod.Wave96BipartiteMatrixEntangler
    params = list(inspect.signature(cls.__init__).parameters.keys())
    if len(params) >= 2 and params[1] == "cfg" and hasattr(blk_mod, "Wave96BipartiteConfig"):
        cfg_cls = blk_mod.Wave96BipartiteConfig
        mat_dim = int(math.isqrt(d_c))
        if mat_dim * mat_dim != d_c:
            mat_dim = 8
        cands = {"d_c": d_c, "mat_dim": mat_dim, "num_mat_heads": 1, "use_mcweeny": False}
        valid = {f.name for f in fields(cfg_cls)} if hasattr(cfg_cls, "__dataclass_fields__") else set(cands)
        return cls(cfg_cls(**{k: v for k, v in cands.items() if k in valid}))
    return cls(d_c)


def audit_wave96_bipartite_rho_a(ent: Any, x_ri: Tensor) -> tuple[float, float, int]:
    """Audit eval-only bipartite `rho_A` without silent fallback (`PROJECT.md` or `Plan 116`)."""
    d_mat = int(getattr(ent, "mat_dim", max(2, int(math.isqrt(max(4, x_ri.size(-1) // 2))))))
    if hasattr(ent, "audit_bipartite_rho_a"):
        rep = ent.audit_bipartite_rho_a(x_ri)
        assert isinstance(rep, dict), f"audit_bipartite_rho_a must return dict, got {type(rep)}"
        p_key = "purity_a" if "purity_a" in rep else "purity_pre_mcw"
        s_key = "entropy_a" if "entropy_a" in rep else "entropy_pre_mcw"
        assert p_key in rep and s_key in rep, f"Missing purity/entropy keys in {sorted(rep.keys())}"
        return float(rep[p_key]), float(rep[s_key]), d_mat
    assert hasattr(ent, "inspect_bipartite_rho_a"), (
        "Wave96BipartiteMatrixEntangler must expose `audit_bipartite_rho_a(x_ri)` or `inspect_bipartite_rho_a()`"
    )
    purity, vn_entropy = ent.inspect_bipartite_rho_a()
    return float(purity), float(vn_entropy), d_mat


def make_wave96_born_readout(
    ro_mod: Any,
    d_c: int,
    *,
    vocab_size: int = PADDED_VOCAB_SIZE,
    valid_vocab_size: int = VALID_VOCAB_SIZE,
) -> Any:
    """Instantiate `Wave96BornPOVMReadout` aligning `PROJECT.md` and `EXPERIMENT_PLAN_116.md`."""
    cls = ro_mod.Wave96BornPOVMReadout
    params = list(inspect.signature(cls.__init__).parameters.keys())
    if len(params) >= 2 and params[1] == "cfg" and hasattr(ro_mod, "Wave96BornPOVMConfig"):
        cfg_cls = ro_mod.Wave96BornPOVMConfig
        cands = {
            "d_c": d_c,
            "vocab_size": vocab_size,
            "valid_vocab_size": valid_vocab_size,
            "chunk_tokens": 32,
            "bfloat16_weights": False,
        }
        valid = {f.name for f in fields(cfg_cls)} if hasattr(cfg_cls, "__dataclass_fields__") else set(cands)
        return cls(cfg_cls(**{k: v for k, v in cands.items() if k in valid}))
    return cls(d_c, vocab_size=vocab_size, valid_vocab_size=valid_vocab_size)


def call_wave96_readout_ce(ro: Any, xc: Tensor, targets: Tensor, *, ignore_index: int = -100) -> Tensor:
    """Invoke `Wave96BornPOVMReadout.forward_ce` or `forward_loss` without silent fallback."""
    if hasattr(ro, "forward_ce"):
        return ro.forward_ce(xc, targets, ignore_index=ignore_index)
    assert hasattr(ro, "forward_loss"), "Wave96BornPOVMReadout must expose `forward_ce` or `forward_loss`"
    return ro.forward_loss(xc, targets, ignore_index=ignore_index)


def call_wave96_sparse_joint(
    bd: Any,
    x0: Tensor,
    surprise: Tensor,
    *,
    block_size: int,
    canvas_ratio: float,
    t_sampler: Callable[[tuple[int, ...]], Tensor],
) -> Any:
    """Invoke `forward_sparse_joint` or `forward_sparse_joint_bd` via inspected parameter names."""
    fn = getattr(bd, "forward_sparse_joint", None) or getattr(bd, "forward_sparse_joint_bd", None)
    assert fn is not None, "Expected `forward_sparse_joint` or `forward_sparse_joint_bd` on BlockDiffusion module"
    sig_params = inspect.signature(fn).parameters
    kwargs: dict[str, Any] = {}
    if "block_size" in sig_params:
        kwargs["block_size"] = block_size
    if "canvas_ratio" in sig_params:
        kwargs["canvas_ratio"] = canvas_ratio
    elif "hard_block_ratio" in sig_params:
        kwargs["hard_block_ratio"] = canvas_ratio
    if "t_sampler" in sig_params:
        kwargs["t_sampler"] = t_sampler
    if "surprise_scores" in sig_params:
        kwargs["surprise_scores"] = surprise
        if "x0_ids" in sig_params:
            kwargs["x0_ids"] = x0
            return fn(**kwargs)
        return fn(x0, **kwargs)
    return fn(x0, surprise, **kwargs)


def unpack_wave96_rep_metrics(rep: dict[str, Any]) -> dict[str, float]:
    """Normalize `evaluate_shard0_rare_repetition` output from `PROJECT.md` or `EXPERIMENT_PLAN_116.md`."""
    if "first_occ_nll" in rep and "repeat_occ_nll" in rep:
        assert "delta_nll" in rep, f"Missing delta_nll in {sorted(rep.keys())}"
        assert "rare_count" in rep and "entity_count" in rep, f"Missing count keys in {sorted(rep.keys())}"
        return {
            "first_occ_nll": float(rep["first_occ_nll"]),
            "repeat_occ_nll": float(rep["repeat_occ_nll"]),
            "delta_nll": float(rep["delta_nll"]),
            "rare_count": float(rep["rare_count"]),
            "entity_count": float(rep["entity_count"]),
            "repeat_count": float(rep["repeat_count"]) if "repeat_count" in rep else -1.0,
        }
    assert "combined_first_nll" in rep and "combined_repeat_nll" in rep and "combined_gain_nats" in rep, (
        f"Unexpected repetition diagnostic schema: {sorted(rep.keys())}"
    )
    counts = rep.get("counts")
    assert isinstance(counts, dict), f"Expected dict `counts` in repetition output, got {type(counts)}"
    return {
        "first_occ_nll": float(rep["combined_first_nll"]),
        "repeat_occ_nll": float(rep["combined_repeat_nll"]),
        "delta_nll": -float(rep["combined_gain_nats"]),
        "rare_count": float(counts.get("tail_first", 0) + counts.get("tail_repeat", 0)),
        "entity_count": float(counts.get("entity_first", 0) + counts.get("entity_repeat", 0)),
        "repeat_count": float(counts.get("combined_repeat", counts.get("repeat", -1.0))),
    }


# ==============================================================================
# Pure-Math Quantum Restoration Reference Oracles (Split re/im, Zero complex64)
# ==============================================================================
def phase_rotate_ri(x_re: Tensor, x_im: Tensor, theta: float) -> tuple[Tensor, Tensor]:
    """Apply exact global U(1) phase rotation `e^{i theta} (x_re + i x_im)` without complex64."""
    c_th = math.cos(float(theta))
    s_th = math.sin(float(theta))
    return c_th * x_re - s_th * x_im, c_th * x_im + s_th * x_re


def oracle_u1_born_gated_mlp(
    z_gate_re: Tensor,
    z_gate_im: Tensor,
    z_up_re: Tensor,
    z_up_im: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact U(1)-equivariant Born-intensity gate `(|z_gate|^2 / (1 + |z_gate|^2)) * z_up`."""
    mod_sq = z_gate_re.square() + z_gate_im.square()
    gate = mod_sq / (1.0 + mod_sq)
    return gate * z_up_re, gate * z_up_im, gate


def complex_matmul_ri(
    a_re: Tensor,
    a_im: Tensor,
    b_re: Tensor,
    b_im: Tensor,
) -> tuple[Tensor, Tensor]:
    """Multiply split `(re, im)` complex matrices `(A_re + i A_im) @ (B_re + i B_im)`."""
    out_re = torch.matmul(a_re, b_re) - torch.matmul(a_im, b_im)
    out_im = torch.matmul(a_re, b_im) + torch.matmul(a_im, b_re)
    return out_re, out_im


def bipartite_local_unitaries_ri(
    psi_re: Tensor,
    psi_im: Tensor,
    ua_ri: tuple[Tensor, Tensor],
    ub_ri: tuple[Tensor, Tensor],
) -> tuple[Tensor, Tensor]:
    """Apply `(U_A x U_B) Psi = U_A Psi U_B^T` on matrix state `Psi in C^{d x d}`."""
    ua_re, ua_im = ua_ri
    ub_re, ub_im = ub_ri
    tmp_re, tmp_im = complex_matmul_ri(ua_re, ua_im, psi_re, psi_im)
    return complex_matmul_ri(tmp_re, tmp_im, ub_re.transpose(-1, -2), ub_im.transpose(-1, -2))


def bipartite_partial_swap_ri(psi_re: Tensor, psi_im: Tensor, theta: float) -> tuple[Tensor, Tensor]:
    """Apply exact Partial-SWAP `cos(theta) Psi + i sin(theta) Psi^T` on matrix state."""
    c_th = math.cos(float(theta))
    s_th = math.sin(float(theta))
    t_re = psi_re.transpose(-1, -2)
    t_im = psi_im.transpose(-1, -2)
    out_re = c_th * psi_re - s_th * t_im
    out_im = c_th * psi_im + s_th * t_re
    return out_re, out_im


def bipartite_controlled_phase_ri(psi_re: Tensor, psi_im: Tensor, phi_ab: Tensor) -> tuple[Tensor, Tensor]:
    """Apply diagonal controlled phase `e^{i Phi_{ab}} * Psi_{ab}` elementwise."""
    c_p = torch.cos(phi_ab)
    s_p = torch.sin(phi_ab)
    return c_p * psi_re - s_p * psi_im, c_p * psi_im + s_p * psi_re


def bipartite_mcweeny_purify_ri(psi_re: Tensor, psi_im: Tensor) -> tuple[Tensor, Tensor]:
    """Apply 2-GEMM Matrix McWeeny purification `Psi -> 3 Psi (Psi^H Psi) - 2 Psi (Psi^H Psi)^2`."""
    g_re = torch.matmul(psi_re.transpose(-1, -2), psi_re) + torch.matmul(psi_im.transpose(-1, -2), psi_im)
    g_im = torch.matmul(psi_re.transpose(-1, -2), psi_im) - torch.matmul(psi_im.transpose(-1, -2), psi_re)
    g2_re, g2_im = complex_matmul_ri(g_re, g_im, g_re, g_im)
    lin_re = 3.0 * g_re - 2.0 * g2_re
    lin_im = 3.0 * g_im - 2.0 * g2_im
    return complex_matmul_ri(psi_re, psi_im, lin_re, lin_im)


def exact_bipartite_rho_a_purity_and_entropy(psi_re: Tensor, psi_im: Tensor) -> tuple[Tensor, Tensor]:
    """Compute exact purity `Tr(rho_A^2)` and von Neumann entropy `S(rho_A)` via `2d x 2d` `eigvalsh`."""
    pr = psi_re.double()
    pi = psi_im.double()
    rho_re = torch.matmul(pr, pr.transpose(-1, -2)) + torch.matmul(pi, pi.transpose(-1, -2))
    rho_im = torch.matmul(pi, pr.transpose(-1, -2)) - torch.matmul(pr, pi.transpose(-1, -2))
    rho_re = 0.5 * (rho_re + rho_re.transpose(-1, -2))
    rho_im = 0.5 * (rho_im - rho_im.transpose(-1, -2))
    tr = rho_re.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    tr_safe = torch.maximum(tr, tr.new_full((), EIG_EPS))
    rho_re = rho_re / tr_safe
    rho_im = rho_im / tr_safe

    top = torch.cat([rho_re, -rho_im], dim=-1)
    bot = torch.cat([rho_im, rho_re], dim=-1)
    sym_2d = torch.cat([top, bot], dim=-2)
    eigs = torch.linalg.eigvalsh(sym_2d)[..., ::2]
    lam = torch.maximum(eigs, eigs.new_zeros(()))
    lam = lam / torch.maximum(lam.sum(dim=-1, keepdim=True), lam.new_full((), EIG_EPS))
    purity = lam.square().sum(dim=-1)
    safe_lam = torch.where(lam > EIG_EPS, lam, lam.new_ones(()))
    entropy = torch.where(lam > EIG_EPS, -lam * torch.log(safe_lam), lam.new_zeros(())).sum(dim=-1)
    return purity.float(), entropy.float()


def oracle_born_povm_probs_and_nll(
    scores_sq: Tensor,
    w_vocab: Tensor,
    targets: Tensor,
    *,
    valid_vocab: int = VALID_VOCAB_SIZE,
    power_p: float = 1.0,
    ignore_index: int = -100,
    floor_eps: float = POVM_EPS,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Exact `exp`/`softmax`-free Born POVM normalization over `0..valid_vocab-1` and CE NLL."""
    v_total = scores_sq.size(-1)
    idx_col = torch.arange(v_total, device=scores_sq.device)
    col_mask = (idx_col < int(valid_vocab)).to(scores_sq.dtype)
    unnorm = w_vocab.double() * (scores_sq.double().abs() + POVM_EPS).pow(float(power_p))
    unnorm = unnorm * col_mask.double()
    eps_d = float(floor_eps)
    denom = torch.maximum(unnorm.sum(dim=-1, keepdim=True) + (eps_d if eps_d > POVM_EPS else 0.0), unnorm.new_full((), eps_d))
    probs = unnorm / torch.maximum(unnorm.sum(dim=-1, keepdim=True), unnorm.new_full((), eps_d))

    flat_u = unnorm.reshape(-1, v_total)
    flat_d = denom.reshape(-1)
    flat_p = probs.reshape(-1, v_total)
    flat_y = targets.reshape(-1)
    valid_t = (flat_y != ignore_index) & (flat_y >= 0) & (flat_y < int(valid_vocab))
    safe_y = torch.where(valid_t, flat_y, torch.zeros_like(flat_y))
    tok_u = flat_u.gather(1, safe_y.unsqueeze(1)).squeeze(1)
    tok_nll = torch.log(flat_d) - torch.log(torch.maximum(tok_u + (eps_d if eps_d > POVM_EPS else 0.0), tok_u.new_full((), eps_d)))
    masked_nll = torch.where(valid_t, tok_nll, tok_nll.new_zeros(()))
    n_valid = int(valid_t.sum().item())
    mean_nll = (masked_nll.sum() / float(max(1, n_valid))).float()
    preds = flat_p[..., : int(valid_vocab)].argmax(dim=-1)
    hits = ((preds == safe_y) & valid_t).sum().float()
    return probs.float(), mean_nll, hits, n_valid


def sequential_householder_apply_ri(
    x_re: Tensor,
    x_im: Tensor,
    v_re: Tensor,
    v_im: Tensor,
    betas: Tensor,
    *,
    bos_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Apply `H_{T-1} ... H_0 x` sequentially where `H_j = I - beta_j v_j v_j^H`."""
    cur_re = x_re.double().clone()
    cur_im = x_im.double().clone()
    n_steps = v_re.size(-2)
    for j in range(n_steps):
        if bos_mask is not None and bool(bos_mask[..., j].any().item()):
            keep = (~bos_mask[..., j]).unsqueeze(-1).double()
            vj_re = v_re[..., j, :].double() * keep
            vj_im = v_im[..., j, :].double() * keep
        else:
            vj_re = v_re[..., j, :].double()
            vj_im = v_im[..., j, :].double()
        bj = betas[..., j].double().unsqueeze(-1)
        dot_re = (vj_re * cur_re + vj_im * cur_im).sum(dim=-1, keepdim=True)
        dot_im = (vj_re * cur_im - vj_im * cur_re).sum(dim=-1, keepdim=True)
        cur_re = cur_re - bj * (vj_re * dot_re - vj_im * dot_im)
        cur_im = cur_im - bj * (vj_re * dot_im + vj_im * dot_re)
    return cur_re.to(x_re.dtype), cur_im.to(x_im.dtype)


def compact_wy_block_apply_ri(
    x_re: Tensor,
    x_im: Tensor,
    v_re: Tensor,
    v_im: Tensor,
    betas: Tensor,
    *,
    chunk_size: int = 64,
    bos_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Chunkwise Compact-WY Block Householder `(I + V T V^H) x` matching `H_{k-1}...H_0 x`."""
    cur_re = x_re.double().clone()
    cur_im = x_im.double().clone()
    n_steps = v_re.size(-2)
    lead_shape = v_re.shape[:-2]
    for c0 in range(0, n_steps, max(1, int(chunk_size))):
        c1 = min(n_steps, c0 + max(1, int(chunk_size)))
        k = c1 - c0
        vc_re = v_re[..., c0:c1, :].double()
        vc_im = v_im[..., c0:c1, :].double()
        bc = betas[..., c0:c1].double()
        if bos_mask is not None:
            keep = (~bos_mask[..., c0:c1]).unsqueeze(-1).double()
            vc_re = vc_re * keep
            vc_im = vc_im * keep
        t_re = torch.zeros((*lead_shape, k, k), dtype=torch.float64, device=x_re.device)
        t_im = torch.zeros((*lead_shape, k, k), dtype=torch.float64, device=x_re.device)
        for j in range(k):
            bj = bc[..., j].unsqueeze(-1)
            t_re[..., j, j] = -bc[..., j]
            if j > 0:
                vj_re = vc_re[..., j : j + 1, :]
                vj_im = vc_im[..., j : j + 1, :]
                vp_re = vc_re[..., :j, :]
                vp_im = vc_im[..., :j, :]
                gram_re = torch.matmul(vj_re, vp_re.transpose(-1, -2)) + torch.matmul(vj_im, vp_im.transpose(-1, -2))
                gram_im = torch.matmul(vj_re, vp_im.transpose(-1, -2)) - torch.matmul(vj_im, vp_re.transpose(-1, -2))
                prev_re = t_re[..., :j, :j]
                prev_im = t_im[..., :j, :j]
                row_re, row_im = complex_matmul_ri(gram_re, gram_im, prev_re, prev_im)
                t_re[..., j, :j] = -bj * row_re.squeeze(-2)
                t_im[..., j, :j] = -bj * row_im.squeeze(-2)
        vt_x_re = torch.matmul(vc_re, cur_re.unsqueeze(-1)) + torch.matmul(vc_im, cur_im.unsqueeze(-1))
        vt_x_im = torch.matmul(vc_re, cur_im.unsqueeze(-1)) - torch.matmul(vc_im, cur_re.unsqueeze(-1))
        w_re, w_im = complex_matmul_ri(t_re, t_im, vt_x_re, vt_x_im)
        upd_re = torch.matmul(vc_re.transpose(-1, -2), w_re) - torch.matmul(vc_im.transpose(-1, -2), w_im)
        upd_im = torch.matmul(vc_re.transpose(-1, -2), w_im) + torch.matmul(vc_im.transpose(-1, -2), w_re)
        cur_re = cur_re + upd_re.squeeze(-1)
        cur_im = cur_im + upd_im.squeeze(-1)
    return cur_re.to(x_re.dtype), cur_im.to(x_im.dtype)


# ==============================================================================
# Sparse Hard-Block BD, Middle-Band t, & Repetition Diagnostic Oracles
# ==============================================================================
def compute_capped_reducible_surprise(
    ar_losses: Tensor,
    unigram_losses: Tensor | None = None,
    *,
    cap: float = SPARSE_SURPRISE_CAP,
    uniform_floor: float = SPARSE_SURPRISE_FLOOR,
) -> Tensor:
    """Compute detached capped/reducible AR surprise with a strictly positive uniform floor."""
    detached = ar_losses.detach().float()
    if unigram_losses is not None:
        raw = torch.maximum(detached - unigram_losses.detach().float(), detached.new_zeros(()))
    else:
        raw = torch.maximum(detached, detached.new_zeros(()))
    return raw.clamp(max=float(cap)) + float(uniform_floor)


def select_sparse_hard_blocks(
    surprise_scores: Tensor,
    block_size: int,
    canvas_ratio: float,
) -> tuple[Tensor, int]:
    """Select the top `round(canvas_ratio * num_blocks)` blocks into `z_t` (`1.25xL–1.5xL`)."""
    seq_len = surprise_scores.size(-1)
    n_blocks = seq_len // int(block_size)
    k_sel = max(1, min(n_blocks, round(float(canvas_ratio) * float(n_blocks))))
    blk_scores = surprise_scores[..., : n_blocks * block_size].reshape(*surprise_scores.shape[:-1], n_blocks, block_size).mean(dim=-1)
    _, top_idx = torch.topk(blk_scores, k=k_sel, dim=-1, largest=True, sorted=True)
    top_sorted, _ = torch.sort(top_idx, dim=-1)
    return top_sorted, seq_len + k_sel * int(block_size)


def build_sparse_bd_attention_mask(
    seq_len: int,
    selected_blocks: Tensor,
    block_size: int,
    doc_ids: Tensor | None = None,
) -> Tensor:
    """Build exact `(L_total, L_total)` mask isolating clean causal `x0` and sparse noisy `z_t`."""
    k_sel = int(selected_blocks.numel())
    total_len = int(seq_len) + k_sel * int(block_size)
    mask = torch.zeros((total_len, total_len), dtype=torch.bool, device=selected_blocks.device)
    idx_l = torch.arange(seq_len, device=selected_blocks.device)
    clean_causal = idx_l.unsqueeze(1) >= idx_l.unsqueeze(0)
    if doc_ids is not None:
        clean_causal = clean_causal & (doc_ids.unsqueeze(1) == doc_ids.unsqueeze(0))
    mask[:seq_len, :seq_len] = clean_causal

    for slot in range(k_sel):
        b_id = int(selected_blocks[slot].item())
        z_start = int(seq_len) + slot * int(block_size)
        z_end = z_start + int(block_size)
        x_cutoff = b_id * int(block_size)
        if x_cutoff > 0:
            if doc_ids is not None:
                b_doc = doc_ids[b_id * int(block_size) : (b_id + 1) * int(block_size)].unsqueeze(1)
                c_doc = doc_ids[:x_cutoff].unsqueeze(0)
                mask[z_start:z_end, :x_cutoff] = b_doc == c_doc
            else:
                mask[z_start:z_end, :x_cutoff] = True
        if doc_ids is not None:
            b_doc = doc_ids[b_id * int(block_size) : (b_id + 1) * int(block_size)]
            mask[z_start:z_end, z_start:z_end] = b_doc.unsqueeze(1) == b_doc.unsqueeze(0)
        else:
            mask[z_start:z_end, z_start:z_end] = True
    return mask


def validate_middle_band_t_distribution(
    samples: Tensor,
    *,
    low: float = MIDDLE_BAND_LOW,
    high: float = MIDDLE_BAND_HIGH,
    min_band_frac: float = MIDDLE_BAND_MIN_FRAC,
) -> dict[str, float]:
    """Validate middle-band noise `t` samples lie in `(0, 1)` and concentrate in `[0.35, 0.75]`."""
    s = samples.float().reshape(-1)
    in_unit = bool(((s > 0.0) & (s < 1.0)).all().item())
    band_frac = float(((s >= float(low)) & (s <= float(high))).float().mean().item())
    median_val = float(s.median().item())
    return {
        "in_unit_interval": 1.0 if in_unit else 0.0,
        "band_fraction": band_frac,
        "median": median_val,
        "passed": 1.0
        if (in_unit and band_frac >= float(min_band_frac) and MIDDLE_BAND_MEDIAN_MIN <= median_val <= MIDDLE_BAND_MEDIAN_MAX)
        else 0.0,
    }


def build_deterministic_repetition_sequence(
    bos_id: int = BOS_TOKEN_ID,
    *,
    rare_ids: tuple[int, ...] = (48101, 49203),
    entity_ids: tuple[int, ...] = (12345, 23456),
) -> tuple[Tensor, list[int], list[int]]:
    """Build deterministic multi-doc sequence testing 1st vs 2nd+ occurrence & `<BOS>` reset."""
    doc0 = [10, 11, rare_ids[0], 12, entity_ids[0], 13, rare_ids[0], 14, entity_ids[0], 15, rare_ids[1], 16, rare_ids[1]]
    doc1 = [bos_id, 20, rare_ids[0], 21, entity_ids[1], 22, rare_ids[0], 23, entity_ids[1]]
    doc2 = [bos_id, 30, 31, 32, 33, entity_ids[0]]
    seq = torch.tensor(doc0 + doc1 + doc2, dtype=torch.long)
    first_positions = [2, 4, 10, len(doc0) + 2, len(doc0) + 4, len(doc0) + len(doc1) + 5]
    repeat_positions = [6, 8, 12, len(doc0) + 6, len(doc0) + 8]
    return seq, first_positions, repeat_positions


def oracle_rare_repetition_nll(
    per_tok_nll: Tensor,
    tokens: Tensor,
    rare_set: set[int],
    *,
    bos_id: int = BOS_TOKEN_ID,
) -> dict[str, float]:
    """Reference `<BOS>`-resetting 1st-occurrence vs 2nd+-occurrence NLL aggregator."""
    seen: set[int] = set()
    first_nlls: list[float] = []
    repeat_nlls: list[float] = []
    tok_list = tokens.reshape(-1).tolist()
    nll_list = per_tok_nll.reshape(-1).tolist()
    for tok, nll in zip(tok_list, nll_list, strict=True):
        if int(tok) == int(bos_id):
            seen.clear()
            continue
        if int(tok) not in rare_set:
            continue
        if int(tok) in seen:
            repeat_nlls.append(float(nll))
        else:
            seen.add(int(tok))
            first_nlls.append(float(nll))
    first_mean = sum(first_nlls) / float(max(1, len(first_nlls)))
    repeat_mean = sum(repeat_nlls) / float(max(1, len(repeat_nlls)))
    return {
        "first_occ_nll": first_mean,
        "repeat_occ_nll": repeat_mean,
        "delta_nll": repeat_mean - first_mean,
        "first_count": float(len(first_nlls)),
        "repeat_count": float(len(repeat_nlls)),
    }


# ==============================================================================
# Static AST & Rule-9 Autograd Audit Helpers
# ==============================================================================
def find_ast_attr_calls(path: Path, attr_name: str) -> list[int]:
    """Return 1-indexed line numbers where `path` invokes `*.<attr_name>(...)`."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return sorted(
        int(node.lineno)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == attr_name
    )


class Wave96Rule9DispatchMode(OpCountingDispatchMode):
    """`OpCountingDispatchMode` isolating genuine Born `pow` ops from `.square()`/`rsqrt()` backward."""

    def __torch_dispatch__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        schema_name = getattr(getattr(func, "_schema", None), "name", "")
        if "pow" in schema_name and len(args) >= 2 and isinstance(args[1], (int, float)):
            exp_val = float(args[1])
            if exp_val == 1.0:
                self.op_counts["aten.square_bwd"] = self.op_counts.get("aten.square_bwd", 0) + 1
                return func(*args, **(kwargs or {}))
            if exp_val == 3.0:
                self.op_counts["aten.pow3"] = self.op_counts.get("aten.pow3", 0) + 1
        return super().__torch_dispatch__(func, types, args, kwargs)


def measure_rule9_forward_backward_efficiency(
    loss_callable: Callable[[], Tensor],
    *,
    max_pow_ratio: float = RULE9_MAX_POW_RATIO,
    max_mm_ratio: float = RULE9_MAX_MM_RATIO,
    max_flop_ratio: float = RULE9_MAX_FLOP_RATIO,
) -> dict[str, Any]:
    """Measure Rule-9 ratios using `Wave96Rule9DispatchMode` and `FlopCounterMode` across fwd+bwd."""
    with Wave96Rule9DispatchMode() as fwd_ops, FlopCounterMode(display=False) as fwd_flops:
        loss = loss_callable()
    if not isinstance(loss, Tensor) or not loss.requires_grad:
        raise ValueError("loss_callable() must return a scalar Tensor with requires_grad=True")
    with Wave96Rule9DispatchMode() as bwd_ops, FlopCounterMode(display=False) as bwd_flops:
        loss.backward()

    fwd_pow = max(1, int(fwd_ops.op_counts.get("aten.pow", 0)))
    rsqrt_bwd_allow = min(int(bwd_ops.op_counts.get("aten.pow3", 0)), int(fwd_ops.op_counts.get("aten.rsqrt", 0)))
    bwd_pow = max(0, int(bwd_ops.op_counts.get("aten.pow", 0)) - rsqrt_bwd_allow)
    pow_ratio = float(bwd_pow) / float(fwd_pow)

    fwd_sq = max(1, int(fwd_ops.op_counts.get("aten.square", 0)))
    bwd_sq = int(bwd_ops.op_counts.get("aten.square", 0)) + int(bwd_ops.op_counts.get("aten.square_bwd", 0))
    sq_ratio = float(bwd_sq) / float(fwd_sq)

    fwd_mm = max(1, int(fwd_ops.op_counts.get("aten.mm", 0)) + int(fwd_ops.op_counts.get("aten.bmm", 0)) + int(fwd_ops.op_counts.get("aten.addmm", 0)))
    bwd_mm = int(bwd_ops.op_counts.get("aten.mm", 0)) + int(bwd_ops.op_counts.get("aten.bmm", 0)) + int(bwd_ops.op_counts.get("aten.addmm", 0))
    mm_ratio = float(bwd_mm) / float(fwd_mm)

    f_tot = max(1, int(fwd_flops.get_total_flops()))
    b_tot = int(bwd_flops.get_total_flops())
    flop_ratio = float(b_tot) / float(f_tot)

    forbidden = [
        op
        for op in DEFAULT_FORBIDDEN_POLYNOMIAL_OPS
        if int(fwd_ops.op_counts.get(op, 0)) > 0 or int(bwd_ops.op_counts.get(op, 0)) > 0
    ]
    passed = (
        pow_ratio <= float(max_pow_ratio)
        and sq_ratio <= float(max_pow_ratio)
        and mm_ratio <= float(max_mm_ratio)
        and flop_ratio <= float(max_flop_ratio)
        and len(forbidden) == 0
    )
    return {
        "bwd_pow_ratio": round(pow_ratio, 4),
        "bwd_square_ratio": round(sq_ratio, 4),
        "bwd_mm_bmm_ratio": round(mm_ratio, 4),
        "bwd_flops_ratio": round(flop_ratio, 4),
        "fwd_flops": f_tot,
        "bwd_flops": b_tot,
        "forbidden_ops": forbidden,
        "passed": passed,
    }


def discover_existing_wave96_files() -> list[Path]:
    """Return all currently existing Wave 96 source, script, and test files in `REPO_ROOT`."""
    return [REPO_ROOT / rel for rel in WAVE96_CANDIDATE_PATHS if (REPO_ROOT / rel).is_file()]
