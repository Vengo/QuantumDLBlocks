"""Shared CPU-only opaque-box fixtures and synthetic helpers for `tests/e2e/` (`TEST_INFRA.md`).

All fixtures isolate state inside `pytest`'s `tmp_path` via `QDL_DATA_DIR`, ephemeral
`127.0.0.1:0` HTTP servers, synthetic `20240520`-header `.bin` shards, and `CUDA_VISIBLE_DEVICES=""`
so neither `.cache/`, live port `8765`, nor the RTX 5060 Ti GPU is ever touched.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Iterator

import numpy as np
import pytest
import torch
from torch import Tensor, nn

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
SRC_DIR: Path = REPO_ROOT / "src"
VENV_PYTHON: str = str(REPO_ROOT / ".venv" / "bin" / "python")

for _p in (str(REPO_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.http_server import ServerConfig, create_benchmark_http_server  # noqa: E402
from qdlblocks.models.block_diffusion_quantum_gpt import (  # noqa: E402
    BlockDiffusionCorruptionArm,
    BlockDiffusionQuantumConfig,
)
from qdlblocks.models.looped_qubit_ensemble_gpt import LoopedQubitEnsembleConfig  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
FINEWEB_MAGIC: int = 20240520
FINEWEB_HEADER_INTS: int = 256
SYNTH_BOS_TOKEN_ID: int = 50256
SYNTH_VALID_VOCAB: int = 50257

TINY_VOCAB_SIZE: int = 256
TINY_VALID_VOCAB_SIZE: int = 240
TINY_BOS_TOKEN_ID: int = 239
TINY_MASK_TOKEN_ID: int = 240
DEFAULT_CLI_TIMEOUT_S: int = 120
DEFAULT_WEBUI_PORT: int = 8765

BLOCKED_PORT_SITECUSTOMIZE_SRC: str = """\
import errno
import os
from pathlib import Path
import socket
import sqlite3

_BLOCKED_PORTS = {
    int(p.strip())
    for p in os.environ.get("QDL_E2E_BLOCKED_PORTS", "8765").split(",")
    if p.strip()
}
_BLOCKED_DB = os.environ.get("QDL_E2E_BLOCKED_DB_PATH", "").strip()
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0", ""}
_ORIG_CONNECT = socket.socket.connect
_ORIG_CONNECT_EX = socket.socket.connect_ex
_ORIG_SQLITE_CONNECT = sqlite3.connect


def _is_blocked(address: object) -> bool:
    return (
        isinstance(address, tuple)
        and len(address) >= 2
        and isinstance(address[0], str)
        and isinstance(address[1], int)
        and address[0] in _LOCAL_HOSTS
        and address[1] in _BLOCKED_PORTS
    )


def _record_block(address: tuple[object, ...]) -> None:
    log_path = os.environ.get("QDL_E2E_PORT_GUARD_LOG", "")
    if log_path:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"{address[0]}:{address[1]}\\n")


def _guarded_connect(self: socket.socket, address: object) -> None:
    if _is_blocked(address):
        _record_block(address)  # type: ignore[arg-type]
        raise ConnectionRefusedError(errno.ECONNREFUSED, f"E2E isolation blocked {address[0]}:{address[1]}")  # type: ignore[index]
    return _ORIG_CONNECT(self, address)


def _guarded_connect_ex(self: socket.socket, address: object) -> int:
    if _is_blocked(address):
        _record_block(address)  # type: ignore[arg-type]
        return errno.ECONNREFUSED
    return _ORIG_CONNECT_EX(self, address)


def _guarded_sqlite_connect(database: object, *args: object, **kwargs: object) -> sqlite3.Connection:
    if _BLOCKED_DB and isinstance(database, (str, bytes, os.PathLike)):
        raw_db = os.fsdecode(database) if isinstance(database, bytes) else os.fspath(database)
        if not raw_db.startswith((":memory:", "file:")) and str(Path(raw_db).resolve()) == _BLOCKED_DB:
            raise PermissionError(f"E2E isolation blocked live DB access: {raw_db}")
    return _ORIG_SQLITE_CONNECT(database, *args, **kwargs)


socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]
sqlite3.connect = _guarded_sqlite_connect  # type: ignore[assignment]
"""


def write_synthetic_fineweb_shard(
    path: Path,
    num_tokens: int = 2048,
    *,
    vocab_size: int = SYNTH_VALID_VOCAB,
    bos_token_id: int = SYNTH_BOS_TOKEN_ID,
    seed: int = 42,
) -> Path:
    """Write a valid `256`-`int32` FineWeb-header `.bin` shard (`magic=20240520`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = np.zeros(FINEWEB_HEADER_INTS, dtype=np.int32)
    header[0] = FINEWEB_MAGIC
    header[1] = 1
    header[2] = int(num_tokens)

    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, max(2, vocab_size - 1), size=num_tokens, dtype=np.uint16)
    tokens[::32] = np.uint16(bos_token_id)

    with path.open("wb") as fh:
        fh.write(header.tobytes())
        fh.write(tokens.tobytes())
    return path


def make_port_blocked_env(
    guard_dir: Path,
    base_env: dict[str, str],
    *,
    blocked_port: int = DEFAULT_WEBUI_PORT,
    log_path: Path | None = None,
) -> dict[str, str]:
    """Return a copy of `base_env` that refuses loopback TCP connections to `blocked_port`."""
    guard_dir.mkdir(parents=True, exist_ok=True)
    (guard_dir / "sitecustomize.py").write_text(BLOCKED_PORT_SITECUSTOMIZE_SRC, encoding="utf-8")
    env = dict(base_env)
    for proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        env.pop(proxy_key, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    env["QDL_E2E_BLOCKED_DB_PATH"] = str((REPO_ROOT / ".cache" / "benchmarks.db").resolve())
    guard_str = str(guard_dir)
    existing_pp = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != guard_str]
    env["PYTHONPATH"] = os.pathsep.join([guard_str, *existing_pp])
    env["QDL_E2E_BLOCKED_PORTS"] = str(int(blocked_port))
    if log_path is not None:
        env["QDL_E2E_PORT_GUARD_LOG"] = str(log_path)
    return env


def make_isolated_env(cache_dir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build a CPU-only subprocess environment isolated via `QDL_DATA_DIR` and `:8765` guard."""
    for sub in ("live_logs", "model_cards", "configs"):
        (cache_dir / sub).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["QDL_DATA_DIR"] = str(cache_dir)
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{REPO_ROOT}"
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    env = make_port_blocked_env(cache_dir / "port_guard", env, blocked_port=DEFAULT_WEBUI_PORT)
    if extra:
        env.update(extra)
    return env


def run_cli(
    script_rel: str,
    args: list[str],
    env: dict[str, str],
    cwd: Path = REPO_ROOT,
    timeout_s: int = DEFAULT_CLI_TIMEOUT_S,
) -> subprocess.CompletedProcess[str]:
    """Run a repository CLI script in a CPU-only subprocess."""
    cmd = [VENV_PYTHON, str(REPO_ROOT / script_rel), *args]
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def make_tiny_looped_cfg(
    *,
    num_loops: int = 2,
    loop_mode: str = "fixed",
    injection_mode: str = "su2_geodesic",
    kv_mode: str = "per_step",
    bond_dim: int = 2,
    max_seq_len: int = 64,
) -> LoopedQubitEnsembleConfig:
    """Construct a fast CPU-friendly `LoopedQubitEnsembleConfig` (`vocab=256`)."""
    return LoopedQubitEnsembleConfig(
        prelude_layers=1,
        core_layers=1,
        coda_layers=1,
        num_loops=num_loops,
        loop_mode=loop_mode,  # type: ignore[arg-type]
        injection_mode=injection_mode,  # type: ignore[arg-type]
        kv_mode=kv_mode,  # type: ignore[arg-type]
        vocab_size=TINY_VOCAB_SIZE,
        valid_vocab_size=TINY_VALID_VOCAB_SIZE,
        bos_token_id=TINY_BOS_TOKEN_ID,
        num_phases=8,
        num_registers=4,
        qubits_per_register=2,
        subspace_dim=4,
        bond_dim=bond_dim,
        num_attn_heads=2,
        window_size=16,
        num_prototypes=16,
        rays_per_register=4,
        eval_vocab_chunk_size=64,
        train_chunk_size=32,
        max_seq_len=max_seq_len,
        macro_schedule="1:2",
        num_ve_banks=1,
        use_grad_checkpoint=False,
    )


def make_tiny_bd_cfg(
    arm: BlockDiffusionCorruptionArm | str = BlockDiffusionCorruptionArm.ABSORBING_MASK,
    *,
    block_size: int = 4,
    num_layers: int = 2,
    bond_dim: int = 2,
    clean_mask_mode: str = "token_causal",
    max_seq_len: int = 64,
) -> BlockDiffusionQuantumConfig:
    """Construct a fast CPU-friendly `BlockDiffusionQuantumConfig` (`vocab=256`)."""
    return BlockDiffusionQuantumConfig(
        vocab_size=TINY_VOCAB_SIZE,
        valid_vocab_size=TINY_VALID_VOCAB_SIZE,
        bos_token_id=TINY_BOS_TOKEN_ID,
        mask_token_id=TINY_MASK_TOKEN_ID,
        num_phases=16,
        num_registers=4,
        qubits_per_register=2,
        subspace_dim=4,
        bond_dim=bond_dim,
        num_attn_heads=2,
        num_layers=num_layers,
        macro_schedule="1:1",
        lift_mode="double_phase_stiefel",
        block_size=block_size,
        corruption_arm=arm,
        clean_mask_mode=clean_mask_mode,  # type: ignore[arg-type]
        window_size=0,
        num_ve_banks=1,
        rays_per_register=4,
        num_groups=2,
        num_prototypes=16,
        eval_vocab_chunk_size=64,
        train_chunk_size=32,
        max_seq_len=max_seq_len,
        use_grad_checkpoint=False,
    )


@dataclass
class SyntheticAdapterOutcome:
    """Configurable per-step outcome schedule for opaque-box `SpeedrunHarness` tests."""

    rep64k_seq: tuple[float, ...] = (5.2, 4.9)
    official_seq: tuple[float, ...] = (5.1, 4.8)
    sleep_per_step_s: float = 0.0
    zero_data_peek_legal: bool = True
    non_deterministic_eval: bool = False
    peek_action: str = ""
    peek_shard_path: Path | None = None


class SyntheticSpeedrunAdapter:
    """Public duck-typed `SpeedrunModelAdapter` (`vocab=128, dim=16`) for fast CPU harness E2E tests."""

    def __init__(self, name: str = "synth_tiny_adapter", outcome: SyntheticAdapterOutcome | None = None) -> None:
        self.name = name
        self.arch_family = "quantum"
        self.outcome = outcome or SyntheticAdapterOutcome()
        self.zero_data_peek_legal = bool(self.outcome.zero_data_peek_legal)
        self.total_params = 128 * 16 * 2
        self.active_dense_params = self.total_params
        self.embed_dim = 16
        self.num_layers = 2
        self.model: nn.Module | None = None
        self.opt: torch.optim.Optimizer | None = None
        self.step_calls: int = 0
        self.rep_calls: int = 0
        self.off_calls: int = 0

    def build_fresh_model(self, device: torch.device) -> nn.Module:
        if self.outcome.peek_action == "path_read_bytes" and self.outcome.peek_shard_path:
            _ = self.outcome.peek_shard_path.read_bytes()[:8]
        elif self.outcome.peek_action == "np_memmap" and self.outcome.peek_shard_path:
            _ = np.memmap(self.outcome.peek_shard_path, dtype=np.uint16, mode="r", offset=1024)[:4]
        elif self.outcome.peek_action == "torch_load" and self.outcome.peek_shard_path:
            try:
                torch.load(self.outcome.peek_shard_path, weights_only=False)
            except Exception:
                pass
        elif self.outcome.peek_action == "builtins_open" and self.outcome.peek_shard_path:
            with open(self.outcome.peek_shard_path, "rb") as fh:
                _ = fh.read(8)
        self.step_calls = 0
        m = nn.Sequential(nn.Embedding(128, 16), nn.Linear(16, 16), nn.Linear(16, 128)).to(device)
        self.model = m
        self.opt = torch.optim.SGD(m.parameters(), lr=1e-2)
        return m

    def step_batch(self, batch: tuple[Tensor, Tensor]) -> Tensor:
        import time

        assert self.model is not None and self.opt is not None
        if self.outcome.sleep_per_step_s > 0.0:
            time.sleep(self.outcome.sleep_per_step_s)
        self.step_calls += 1
        xb, yb = batch
        x_clamped = xb.clamp(0, 127)
        y_clamped = yb.clamp(0, 127)
        self.opt.zero_grad(set_to_none=True)
        logits = self.model(x_clamped)
        loss = torch.nn.functional.cross_entropy(logits.view(-1, 128), y_clamped.view(-1))
        loss.backward()
        self.opt.step()
        return loss.detach()

    def eval_rep64k(self, val_tokens: tuple[Tensor, Tensor]) -> float:
        _ = val_tokens
        self.rep_calls += 1
        if self.outcome.non_deterministic_eval:
            return 5.0 + 0.1 * float(self.rep_calls)
        idx = min(self.step_calls, len(self.outcome.rep64k_seq) - 1)
        return float(self.outcome.rep64k_seq[idx])

    def eval_official_10m(self) -> dict[str, Any]:
        self.off_calls += 1
        idx = min(max(0, self.off_calls - 1), len(self.outcome.official_seq) - 1)
        ce = float(self.outcome.official_seq[idx])
        return {"val_ce": ce, "top1_acc": 12.5, "eval_tokens": 1024.0}


def make_tiny_speedrun_cfg(
    run_key: str,
    tmp_path: Path,
    *,
    targets: tuple[float, ...] = (4.5, 4.0, 3.5, 3.28),
    seq_len: int = 16,
    batch_tokens: int = 32,
    max_tokens: int = 64,
    synthetic_tokens: int = 512,
) -> Any:
    """Build a compact CPU `SpeedrunConfig` isolated in `tmp_path` (`<= 8` args)."""
    from qdlblocks.benchmarks.speedrun_harness import SpeedrunConfig

    return SpeedrunConfig(
        run_key=run_key,
        targets=targets,
        seq_len=seq_len,
        batch_tokens=batch_tokens,
        micro_batch_size=1,
        max_tokens=max_tokens,
        eval_interval_tokens=max(seq_len, min(batch_tokens, max_tokens)),
        eval_batch_size=2,
        synthetic_tokens=synthetic_tokens,
        certify_official_10m=False,
        device="cpu",
        compile_model=False,
        live_logs_dir=tmp_path / "live_logs",
        model_cards_dir=tmp_path / "model_cards",
    )


def make_tiny_suite_args(models: str, out_json: Path, max_tokens_m: float = 0.000064) -> list[str]:
    """Return compact CPU flags for `scripts/run_speedrun_suite.py`."""
    return [
        "--models", models, "--tiny", "--max-tokens-m", str(max_tokens_m),
        "--seq-len", "64", "--batch-tokens", "64", "--micro-batch-size", "1",
        "--eval-interval-m", str(max_tokens_m), "--synthetic-tokens", "512",
        "--no-certify-10m", "--no-compile", "--device", "cpu", "--out-json", str(out_json),
    ]


def make_tiny_bd_cli_args(arms: str, out_json: Path, run_prefix: str) -> list[str]:
    """Return compact CPU flags for `scripts/run_block_diffusion_shootout.py`."""
    return [
        "--arms", arms, "--synthetic-tokens", "512", "--max-tokens-m", "0.000064",
        "--seq-len", "64", "--block-size", "4", "--num-layers", "1",
        "--num-registers", "4", "--subspace-dim", "4", "--bond-dim", "1",
        "--num-attn-heads", "2", "--micro-batch-size", "1", "--batch-tokens", "64",
        "--no-certify-10m", "--device", "cpu", "--run-prefix", run_prefix, "--json-out", str(out_json),
    ]


def make_sample_profile(name: str = "sample_model", step_ms: float = 10.0) -> Any:
    """Build a synthetic `ModelProfileTelemetry` for projector tests."""
    from qdlblocks.benchmarks.roofline_h100_projector import ModelProfileTelemetry

    return ModelProfileTelemetry(
        name=name,
        gpu_name="NVIDIA GeForce RTX 5060 Ti",
        seq_len=1024,
        batch_tokens=16384,
        step_time_ms=step_ms,
        steady_tok_per_s=16384.0 / (step_ms / 1000.0),
        fwd_bwd_flops=1.0e12,
        hbm_bytes_est=4.0e9,
        muon_param_bytes=40_000_000.0,
        adam_param_bytes=12_000_000.0,
        embed_param_bytes=50_000_000.0,
        num_layers=8,
        is_compute_bound=True,
    )


def write_minimal_trial_a_script(dst: Path, run_key: str) -> Path:
    """Write a minimal compliant Trial A script into `dst`."""
    lines = [
        "from __future__ import annotations",
        "import torch",
        "from qdlblocks.benchmarks import (",
        "    ExperimentIntentSpec, StandardizedExperimentLogger,",
        "    audit_model_entanglement_and_impurity, partition_qubit_ensemble_parameters, wrap_all_phase_tables_,",
        ")",
        "from qdlblocks.models import QubitEnsembleEntangledGPT, QubitEnsembleModelConfig",
        "def main() -> None:",
        "    torch.manual_seed(7)",
        "    cfg = QubitEnsembleModelConfig(",
        "        vocab_size=64, valid_vocab_size=60, bos_token_id=59, num_phases=8, num_registers=4,",
        "        qubits_per_register=2, subspace_dim=4, bond_dim=1, num_attn_heads=2, num_layers=2,",
        "        macro_schedule='1:1', num_prototypes=8, rays_per_register=4, num_ve_banks=1,",
        "        eval_vocab_chunk_size=32, train_chunk_size=32, max_seq_len=32, use_grad_checkpoint=False,",
        "    )",
        "    model = QubitEnsembleEntangledGPT(cfg)",
        "    groups = partition_qubit_ensemble_parameters(model)",
        "    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)",
        "    intent = ExperimentIntentSpec(",
        f"        run_key='{run_key}', wave_id='W92', plan_id='EXPERIMENT_PLAN_113',",
        "        task_domain='micro_verification', hardware_budget='cpu', batch_size=2, seq_len=16,",
        "        total_steps=10, target_tokens_M=0.0003, params_M=0.1, embed_dim=16, num_layers=2,",
        "    )",
        "    logger = StandardizedExperimentLogger(intent)",
        "    x = torch.randint(0, 58, (2, 16))",
        "    y = torch.randint(0, 58, (2, 16))",
        "    losses = []",
        "    for step in range(1, 11):",
        "        opt.zero_grad(set_to_none=True)",
        "        loss, _ = model.forward_loss(x, y)",
        "        loss.backward()",
        "        opt.step()",
        "        wrap_all_phase_tables_(model)",
        "        losses.append(float(loss.item()))",
        "        logger.log_step(step, train_ce=losses[-1], tok_per_s=100.0)",
        "    with torch.no_grad():",
        "        hb = model.extract_readout_features(x)",
        "        model.read_in.phase_table.load_int8_(model.read_in.phase_table.export_int8())",
        "        ha = model.extract_readout_features(x)",
        "        delta = float((hb - ha).abs().max().item())",
        "        tel = audit_model_entanglement_and_impurity(model, x, bos_token_id=59)",
        "    logger.log_eval(10, {'val_ce': losses[-1], 'top1_acc': 10.0})",
        "    logger.finalize(extra_summary={",
        "        'initial_loss': losses[0], 'final_loss': losses[-1], 'num_steps': 10,",
        "        'int8_reload_max_delta': delta,",
        "        'entanglement_telemetry': {",
        "            'marginal_purity_mean': tel.marginal_purity_mean, 'local_entropy_mean': tel.local_entropy_mean,",
        "            'tebd_bond_entropy': tel.tebd_bond_entropy, 'tebd_chi_eff': tel.tebd_chi_eff,",
        "            'tebd_saturation_ratio': tel.tebd_saturation_ratio, 'mutual_info_mean': tel.mutual_info_mean,",
        "            'shared_entropy_fraction': tel.shared_entropy_fraction,",
        "            'axis2_noncommutativity': tel.axis2_noncommutativity, 'quadrant': tel.quadrant,",
        "        },",
        "    })",
        "    assert len(groups.adamw_s1_phases) >= 1",
        "if __name__ == '__main__':",
        "    main()",
    ]
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dst


def write_minimal_trial_b_pair(tmp_dir: Path) -> tuple[Path, Path]:
    """Write a minimal compliant Trial B `(module, test)` pair into `tmp_dir`."""
    mod_p = tmp_dir / "clean_quantum_block.py"
    test_p = tmp_dir / "test_clean_quantum_block.py"
    mod_p.write_text(
        "\n".join([
            "from __future__ import annotations",
            "import torch",
            "from qdlblocks.layers import TEBDBrickworkLayer, Axis2HouseholderEntangler, QuantumConditioningBlock, QubitEnsembleReadout",
            "from qdlblocks.layers.parseval_mup_chunked_ce import parseval_mup_dyadic_chunked_ce",
            "from qdlblocks.optim import StiefelMuon",
            "def compliance_g4_probe() -> dict[str, torch.Tensor]:",
            "    u = torch.randn(2, 4, requires_grad=True)",
            "    y = 0.5 * (1.0 + u * torch.rsqrt(1.0 + u.square()))",
            "    return {'loss': y.square().sum(), 'out': y}",
            "def touch_symbols() -> tuple[object, ...]:",
            "    return (TEBDBrickworkLayer, Axis2HouseholderEntangler, QuantumConditioningBlock, QubitEnsembleReadout, StiefelMuon, parseval_mup_dyadic_chunked_ce)",
        ]) + "\n",
        encoding="utf-8",
    )
    test_p.write_text(
        "\n".join([
            "from __future__ import annotations",
            "from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode",
            "from clean_quantum_block import compliance_g4_probe",
            "def test_grad_bos_step_and_purity() -> None:",
            "    with StrictQuantumDispatchMode() as guard:",
            "        compliance_g4_probe()['loss'].backward()",
            "    assert not guard.forbidden_hits() and not guard.complex_alloc_ops",
        ]) + "\n",
        encoding="utf-8",
    )
    return mod_p, test_p


def json_loads_strict_rfc8259(text: str) -> Any:
    """Parse JSON rejecting non-standard `NaN`/`Infinity`/`-Infinity` constants."""

    def _reject(token: str) -> Any:
        raise ValueError(f"Non-RFC8259 JSON constant encountered: {token!r}")

    return json.loads(text, parse_constant=_reject)


@pytest.fixture()
def isolated_qdl_env(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Provide `(cache_dir, env_dict)` isolated from `.cache/` and CUDA."""
    cache_dir = tmp_path / "cache"
    return cache_dir, make_isolated_env(cache_dir)


@pytest.fixture()
def synthetic_fineweb_shards(tmp_path: Path) -> dict[str, Any]:
    """Create synthetic `20240520`-header train & val `.bin` shards in `tmp_path`."""
    shard_dir = tmp_path / "shards"
    t1 = write_synthetic_fineweb_shard(shard_dir / "fineweb_train_000001.bin", num_tokens=2048, seed=101)
    t2 = write_synthetic_fineweb_shard(shard_dir / "fineweb_train_000002.bin", num_tokens=2048, seed=202)
    val = write_synthetic_fineweb_shard(shard_dir / "fineweb_val_000000.bin", num_tokens=2048, seed=303)
    return {"dir": shard_dir, "train_paths": (t1, t2), "val_path": val}


@contextmanager
def start_ephemeral_webui(
    tmp_path: Path,
    *,
    ingest_token: str = "",
    require_ingest_token: bool = False,
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Start an isolated `127.0.0.1:0` benchmark HTTP server backed by `tmp_path`."""
    for sub in ("configs", "model_cards", "live_logs"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    cfg = ServerConfig(
        host="127.0.0.1",
        port=0,
        configs_dir=tmp_path / "configs",
        model_cards_dir=tmp_path / "model_cards",
        live_logs_dir=tmp_path / "live_logs",
        include_historical_specs=False,
        start_bg_poller=False,
        initial_skip_remote_poll=True,
        db_path=tmp_path / "benchmarks.db",
        ingest_token=ingest_token or None,
        require_ingest_token=require_ingest_token,
    )
    server, state = create_benchmark_http_server(config=cfg)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield int(server.server_address[1]), state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        db_obj = state.get("db")
        if db_obj is not None and hasattr(db_obj, "close"):
            db_obj.close()


@pytest.fixture()
def ephemeral_webui_server(tmp_path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield `(port, state)` for an ephemeral isolated WebUI HTTP server."""
    with start_ephemeral_webui(tmp_path) as server_info:
        yield server_info
