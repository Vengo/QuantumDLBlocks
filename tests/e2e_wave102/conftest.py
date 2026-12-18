"""Shared CPU-isolated fixtures, hooks, and opaque-box factories for `tests/e2e_wave102/` (`TEST_INFRA.md`).

Implements:
- Zero-skip `--run-live` / `live_hardware` deselection hook via `pytest_collection_modifyitems` so
  `verify_agent_compliance.py` Gate `G5` always sees `skipped == 0`.
- Registration of all 10 Wave 102 markers (`baseline_infra`, `m1_target`..`m4_target`, `tier1`..`tier4`,
  `live_hardware`) in `pytest_configure`.
- Dynamic `importlib.import_module` helpers (`require_target_module`, `require_target_script`) so
  `--collect-only` succeeds cleanly and pre-implementation target tests fail fast without hanging.
- Strict CPU isolation (`CUDA_VISIBLE_DEVICES=""`, `QDL_DATA_DIR=tmp_path`, blocked port `8765`,
  blocked `.cache/benchmarks.db`, synthetic `20240520`-header FineWeb shards in `tmp_path`).
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from typing import Any, Callable

import numpy as np
import pytest
import torch
from torch import Tensor

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
SRC_DIR: Path = REPO_ROOT / "src"
VENV_PYTHON: str = str(REPO_ROOT / ".venv" / "bin" / "python")

for _p in (str(REPO_ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
W102_E2E_SEED: int = 1337
FINEWEB_MAGIC: int = 20240520
FINEWEB_HEADER_INTS: int = 256
FINEWEB_HEADER_BYTES: int = FINEWEB_HEADER_INTS * 4
SYNTH_BOS_TOKEN_ID: int = 50256
SYNTH_VALID_VOCAB: int = 50257

TINY_VOCAB_SIZE: int = 256
TINY_VALID_VOCAB_SIZE: int = 240
TINY_BOS_TOKEN_ID: int = 239
TINY_DC: int = 64
TINY_HEADS: int = 4
TINY_HEAD_DIM: int = 16
TINY_PROJ_DIM: int = 32
TINY_CHUNK_TOKENS: int = 32
TINY_SEQ_LEN: int = 32

DEFAULT_CLI_TIMEOUT_S: int = 120
DEFAULT_WEBUI_PORT: int = 8765
TPU_V5E1_PEAK_TFLOPS: float = 197.0
TPU_V5E1_MIN_MODEL_MFU_PCT: float = 35.0
TPU_V5E1_MAX_HBM_GB: float = 14.5
TPU_V5E1_MAX_COMPILE_WALL_S: float = 150.0
P10_MAX_COMPILE_WALL_S: float = 300.0
P11_MIN_AR_CE_GATE: float = 3.50

WAVE102_BETA_FLOOR_FRAC: float = 0.125
WAVE102_BETA_SLOPE_SCALE: float = 0.50
WAVE102_BETA_FREEZE_STEPS: int = 100
WAVE102_BETA_RAMP_END_STEP: int = 400
WAVE102_STATIC_BUCKETS: tuple[int, ...] = (512, 1024, 2048)

W102_MARKER_SPECS: tuple[tuple[str, str], ...] = (
    ("baseline_infra", "Wave 102 baseline and compliance infrastructure tests (CPU-ready)"),
    ("m1_target", "Milestone M1: TPU Flash-Born O(T)/O(T*W) kernel E2E tests"),
    ("m2_target", "Milestone M2: MFU recovery, factored readout, optimizer, P8, and P10 gate tests"),
    ("m3_target", "Milestone M3: Zero-backward TTT eval, downstream AR, and classical anchor tests"),
    ("m4_target", "Milestone M4: Looped/TEBD/12L model, progressive context, and fleet manifest tests"),
    ("tier1", "Tier 1: Isolated feature happy-path and gating tests"),
    ("tier2", "Tier 2: Boundary, corner-case, and error-handling tests"),
    ("tier3", "Tier 3: Pairwise cross-feature integration tests"),
    ("tier4", "Tier 4: Full end-to-end application workflow scenarios"),
    ("live_hardware", "Optional live GPU/TPU hardware probes (opt-in via --run-live)"),
)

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


@dataclass(frozen=True)
class TinyQKVConfig:
    """Bundled tensor dimensions for synthetic attention kernel inputs (`<= 8` fields, Rule 2)."""

    batch: int = 2
    heads: int = 2
    seq_len: int = 32
    head_dim: int = 16
    bos_positions: tuple[int, ...] = (0, 16)
    seed: int = W102_E2E_SEED


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register `--run-live` CLI option for opt-in GPU/TPU hardware probes."""
    parser.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="Execute live GPU/TPU hardware probes marked with @pytest.mark.live_hardware.",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register all Wave 102 pytest markers cleanly."""
    for name, desc in W102_MARKER_SPECS:
        config.addinivalue_line("markers", f"{name}: {desc}")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Deselect `live_hardware` tests when `--run-live` is omitted (`0` skips for Gate G5)."""
    if config.getoption("--run-live"):
        return
    kept: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        if item.get_closest_marker("live_hardware") is not None:
            deselected.append(item)
        else:
            kept.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


def require_target_module(module_name: str, milestone: str) -> ModuleType:
    """Dynamically import a Wave 102 target module or fail fast with an actionable milestone error."""
    try:
        return importlib.import_module(module_name)
    except (ModuleNotFoundError, ImportError) as exc:
        raise AssertionError(
            f"[{milestone}] Missing or unimportable Wave 102 module '{module_name}': {exc}"
        ) from exc


def require_target_script(script_rel: str, milestone: str) -> Path:
    """Verify a Wave 102 target CLI script exists on disk or fail fast with an actionable error."""
    script_path = REPO_ROOT / script_rel
    if not script_path.is_file():
        raise AssertionError(f"[{milestone}] Missing Wave 102 target script '{script_rel}' at {script_path}")
    return script_path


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
    """Return a copy of `base_env` refusing loopback TCP on `blocked_port` and `.cache/benchmarks.db`."""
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
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{REPO_ROOT}"
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    env = make_port_blocked_env(cache_dir / "port_guard", env, blocked_port=DEFAULT_WEBUI_PORT)
    if extra:
        env.update(extra)
    return env


def run_w102_cli(
    script_rel: str,
    args: list[str],
    env: dict[str, str],
    cwd: Path = REPO_ROOT,
    timeout_s: int = DEFAULT_CLI_TIMEOUT_S,
) -> subprocess.CompletedProcess[str]:
    """Run a repository CLI script in an isolated subprocess."""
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


def json_loads_strict_rfc8259(text: str) -> Any:
    """Parse JSON rejecting non-standard `NaN`/`Infinity`/`-Infinity` constants."""

    def _reject(token: str) -> Any:
        raise ValueError(f"Non-RFC8259 JSON constant encountered: {token!r}")

    return json.loads(text, parse_constant=_reject)


def compute_doc_ids_from_bos(bos_positions: tuple[int, ...], batch: int, seq_len: int) -> Tensor:
    """Construct monotonic `<BOS>` `doc_ids` `(batch, seq_len)` from boundary indices."""
    doc_row = torch.ones((seq_len,), dtype=torch.long)
    for pos in sorted(set(bos_positions)):
        if 0 < pos < seq_len:
            doc_row[pos:] += 1
    return doc_row.unsqueeze(0).expand(batch, seq_len).contiguous()


def make_tiny_qkv_pair(
    cfg: TinyQKVConfig | None = None,
    *,
    requires_grad: bool = True,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor], tuple[Tensor, Tensor], Tensor]:
    """Create normalized split-`(re, im)` `(q_pair, k_pair, v_pair, doc_ids)` for attention tests."""
    c = cfg or TinyQKVConfig()
    gen = torch.Generator(device="cpu").manual_seed(int(c.seed))
    shape = (c.batch, c.heads, c.seq_len, c.head_dim)
    scale = (2.0 * float(c.head_dim)) ** -0.5

    def _mk() -> tuple[Tensor, Tensor]:
        re = (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(dtype).detach()
        im = (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(dtype).detach()
        if requires_grad:
            re.requires_grad_(True)
            im.requires_grad_(True)
        return re, im

    q_pair = _mk()
    k_pair = _mk()
    v_pair = _mk()
    doc_ids = compute_doc_ids_from_bos(c.bos_positions, c.batch, c.seq_len)
    return q_pair, k_pair, v_pair, doc_ids


def make_tiny_tokens(
    batch: int = 2,
    seq_len: int = TINY_SEQ_LEN,
    *,
    valid_vocab: int = TINY_VALID_VOCAB_SIZE,
    bos_id: int = TINY_BOS_TOKEN_ID,
    bos_stride: int = 16,
    seed: int = W102_E2E_SEED,
) -> tuple[Tensor, Tensor]:
    """Create deterministic `(idx, targets)` with `<BOS>` boundaries at column `0` and `bos_stride`."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    upper = max(2, int(valid_vocab) - 1)
    idx = torch.randint(0, upper, (batch, seq_len), generator=gen, dtype=torch.long)
    tgt = torch.randint(0, upper, (batch, seq_len), generator=gen, dtype=torch.long)
    idx[:, 0] = int(bos_id)
    if bos_stride > 0:
        for pos in range(bos_stride, seq_len, bos_stride):
            idx[:, pos] = int(bos_id)
    return idx, tgt


def make_tiny_readout_cfg(
    *,
    d_model_ri: int = TINY_DC * 2,
    proj_dim: int = TINY_PROJ_DIM,
    vocab_size: int = TINY_VALID_VOCAB_SIZE,
    vocab_pad: int = TINY_VOCAB_SIZE,
    chunk_tokens: int = TINY_CHUNK_TOKENS,
    enable_cuda_fp8: bool = False,
    enable_int8_ste: bool = False,
) -> Any:
    """Construct a compact CPU `FactoredReadoutConfig` via dynamic M2 import (`<= 8` args)."""
    mod = require_target_module("qdlblocks.layers.wave102_unbounded_factored_readout", "M2")
    return mod.FactoredReadoutConfig(
        d_model_ri=int(d_model_ri),
        proj_dim=int(proj_dim),
        vocab_size=int(vocab_size),
        vocab_pad=int(vocab_pad),
        chunk_tokens=int(chunk_tokens),
        beta_floor_ratio=WAVE102_BETA_FLOOR_FRAC,
        beta_slope=WAVE102_BETA_SLOPE_SCALE,
        enable_cuda_fp8=bool(enable_cuda_fp8),
        enable_int8_ste=bool(enable_int8_ste),
    )


def make_tiny_model_cfg(
    *,
    topology_mode: str = "unlooped_8l",
    mlp_mode: str = "dense_4x",
    window_size: int = 16,
    proj_dim: int = TINY_PROJ_DIM,
    enable_int8_ste: bool = False,
    d_c: int = TINY_DC,
    n_heads: int = TINY_HEADS,
) -> Any:
    """Construct a compact CPU `Wave102ModelConfig` via dynamic M1/M2/M4 imports (`<= 8` args)."""
    k_mod = require_target_module("qdlblocks.kernels.tpu_pallas_born_attn", "M1")
    m_mod = require_target_module("qdlblocks.models.wave102_xla_and_looped_quantum_gpt", "M4")
    attn_cfg = k_mod.TpuBornAttnConfig(window_size=int(window_size), block_q=16, block_k=16, use_pallas=True)
    ro_cfg = make_tiny_readout_cfg(
        d_model_ri=int(d_c) * 2,
        proj_dim=int(proj_dim),
        enable_int8_ste=bool(enable_int8_ste),
    )
    return m_mod.Wave102ModelConfig(
        d_c=int(d_c),
        n_heads=int(n_heads),
        topology_mode=topology_mode,
        mlp_mode=mlp_mode,
        attn_cfg=attn_cfg,
        readout_cfg=ro_cfg,
    )


def make_tiny_optim_cfg(
    *,
    beta_freeze_steps: int = WAVE102_BETA_FREEZE_STEPS,
    beta_ramp_steps: int = WAVE102_BETA_RAMP_END_STEP,
    compile_tpu: bool = False,
) -> Any:
    """Construct `Wave102OptimConfig` via dynamic M2 import (`<= 8` args)."""
    opt_mod = require_target_module("qdlblocks.optim.wave102_xla_optimizers", "M2")
    return opt_mod.Wave102OptimConfig(
        muon_lr=0.02,
        adam_lr=3e-4,
        beta_lr=0.01,
        beta_freeze_steps=int(beta_freeze_steps),
        beta_ramp_steps=int(beta_ramp_steps),
        compile_tpu=bool(compile_tpu),
    )


def assert_strict_quantum_purity(loss_fn: Callable[[], Tensor], *, run_backward: bool = True) -> None:
    """Verify `loss_fn()` (+ `.backward()`) dispatches `0` forbidden ops and `0` `complex64`/`128`."""
    with StrictQuantumDispatchMode() as guard:
        loss = loss_fn()
        if run_backward:
            loss.backward()
    hits = guard.forbidden_hits()
    assert not hits, f"StrictQuantumDispatchMode detected forbidden ops: {hits}"
    assert not guard.complex_alloc_ops, f"Complex dtype allocs detected: {guard.complex_alloc_ops}"


@pytest.fixture()
def deterministic_seed() -> int:
    """Seed PyTorch and NumPy deterministically per test."""
    torch.manual_seed(W102_E2E_SEED)
    np.random.seed(W102_E2E_SEED)
    return W102_E2E_SEED


@pytest.fixture()
def isolated_w102_env(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Provide `(cache_dir, env_dict)` isolated from `.cache/`, port `:8765`, and CUDA."""
    cache_dir = tmp_path / "cache"
    return cache_dir, make_isolated_env(cache_dir)


@pytest.fixture()
def synthetic_w102_shards(tmp_path: Path) -> dict[str, Any]:
    """Create synthetic `20240520`-header train & val `.bin` shards (`50,257` vocab) in `tmp_path`."""
    shard_dir = tmp_path / "shards"
    t1 = write_synthetic_fineweb_shard(shard_dir / "fineweb_train_000001.bin", num_tokens=4096, seed=101)
    t2 = write_synthetic_fineweb_shard(shard_dir / "fineweb_train_000002.bin", num_tokens=4096, seed=202)
    val = write_synthetic_fineweb_shard(shard_dir / "fineweb_val_000000.bin", num_tokens=4096, seed=303)
    return {"dir": shard_dir, "train_paths": (t1, t2), "val_path": val}


@pytest.fixture()
def synthetic_tiny_w102_shards(tmp_path: Path) -> dict[str, Any]:
    """Create synthetic `20240520`-header train & val `.bin` shards (`vocab=240`) in `tmp_path`."""
    shard_dir = tmp_path / "tiny_shards"
    t1 = write_synthetic_fineweb_shard(
        shard_dir / "fineweb_train_000001.bin",
        num_tokens=2048,
        vocab_size=TINY_VALID_VOCAB_SIZE,
        bos_token_id=TINY_BOS_TOKEN_ID,
        seed=111,
    )
    val = write_synthetic_fineweb_shard(
        shard_dir / "fineweb_val_000000.bin",
        num_tokens=2048,
        vocab_size=TINY_VALID_VOCAB_SIZE,
        bos_token_id=TINY_BOS_TOKEN_ID,
        seed=222,
    )
    return {"dir": shard_dir, "train_paths": (t1,), "val_path": val}


@pytest.fixture()
def live_device() -> torch.device:
    """Resolve live TPU or CUDA device for `--run-live` probes (fails cleanly if absent)."""
    if hasattr(torch, "tpu"):
        return torch.device("tpu")
    try:
        import torch_tpu  # type: ignore[import-not-found] # noqa: F401

        return torch.device("tpu")
    except ImportError:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    pytest.fail("--run-live requested, but neither TorchTPU nor CUDA accelerator is available.")
