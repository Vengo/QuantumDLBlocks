r"""Wave 102 Milestone M1 E2E Tests: TPU Flash-Born $O(T)$/$O(T \cdot W)$ Kernel (Feature `#1`).

Dynamic imports (`require_target_module`) keep `--collect-only` error-free and let M1 tests fail
fast before `src/qdlblocks/kernels/tpu_pallas_born_attn.py` lands. Zero skips.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from qdlblocks.models.wave102_torchtpu_bench_helpers import tpu_pure_born_attn

from .conftest import (
    REPO_ROOT,
    TinyQKVConfig,
    assert_strict_quantum_purity,
    compute_doc_ids_from_bos,
    json_loads_strict_rfc8259,
    make_tiny_qkv_pair,
    require_target_module,
    run_w102_cli,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
pytestmark = pytest.mark.m1_target

M1_MOD_NAME: str = "qdlblocks.kernels.tpu_pallas_born_attn"
M1_REL_PATH: str = "src/qdlblocks/kernels/tpu_pallas_born_attn.py"
BF16_PARITY_ATOL: float = 2.0e-2
GRAD_COSINE_MIN: float = 0.995
MAX_KERNEL_ARGS: int = 8
KERNEL_VAC_EPS: float = 1.0e-6


def _grad_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compute cosine similarity between two flattened tensors in `float32`."""
    fa = a.detach().float().reshape(-1)
    fb = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(fa.unsqueeze(0), fb.unsqueeze(0)).item())


def _clone_pair_detached(
    pair: tuple[torch.Tensor, torch.Tensor],
    *,
    requires_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return detached clones of a `(re, im)` tensor pair."""
    re = pair[0].detach().clone().requires_grad_(requires_grad)
    im = pair[1].detach().clone().requires_grad_(requires_grad)
    return re, im


# ==============================================================================
# Feature #1 (P0-Kernel) — Tier 1 (6 Tests)
# ==============================================================================
@pytest.mark.tier1
def test_f1_t1_01_public_contract_and_signature(deterministic_seed: int) -> None:
    """F1-T1-01: Verify `TpuBornAttnConfig` frozen defaults, `<= 8` args, and BF16 `(B,H,T,d_h)` output."""
    _ = deterministic_seed
    mod = require_target_module(M1_MOD_NAME, "M1")
    cfg = mod.TpuBornAttnConfig()
    assert cfg.window_size == 0
    assert cfg.vac_eps == KERNEL_VAC_EPS
    assert cfg.block_q == 128 and cfg.block_k == 128
    assert cfg.use_pallas is True

    sig = inspect.signature(mod.tpu_flash_born_attention)
    assert len(sig.parameters) <= MAX_KERNEL_ARGS, f"Rule 2 violation: {len(sig.parameters)} args"

    q_pair, k_pair, v_pair, doc_ids = make_tiny_qkv_pair(TinyQKVConfig(batch=2, heads=4, seq_len=32, head_dim=16))
    out_re, out_im = mod.tpu_flash_born_attention(
        q_pair[0], q_pair[1], k_pair[0], k_pair[1], v_pair[0], v_pair[1], cfg, (doc_ids, None)
    )
    assert out_re.shape == q_pair[0].shape and out_im.shape == q_pair[1].shape
    assert out_re.dtype == torch.bfloat16 and out_im.dtype == torch.bfloat16
    assert torch.isfinite(out_re).all() and torch.isfinite(out_im).all()


@pytest.mark.tier1
def test_f1_t1_02_global_causal_fwd_bwd_parity(deterministic_seed: int) -> None:
    """F1-T1-02: Global causal (`window_size=0`, `T=128`) fwd+bwd matches `tpu_pure_born_attn`."""
    _ = deterministic_seed
    mod = require_target_module(M1_MOD_NAME, "M1")
    q_a, k_a, v_a, doc_ids = make_tiny_qkv_pair(
        TinyQKVConfig(batch=2, heads=4, seq_len=128, head_dim=16, bos_positions=(0, 64))
    )
    q_b, k_b, v_b = _clone_pair_detached(q_a), _clone_pair_detached(k_a), _clone_pair_detached(v_a)

    cfg = mod.TpuBornAttnConfig(window_size=0, block_q=64, block_k=64, use_pallas=True)
    out_a = mod.tpu_flash_born_attention(q_a[0], q_a[1], k_a[0], k_a[1], v_a[0], v_a[1], cfg, (doc_ids, None))
    out_b = tpu_pure_born_attn(q_b, k_b, v_b, doc_ids=doc_ids, attn_params=(0, 0, KERNEL_VAC_EPS))

    assert float((out_a[0].detach().float() - out_b[0].detach().float()).abs().max()) < BF16_PARITY_ATOL
    assert float((out_a[1].detach().float() - out_b[1].detach().float()).abs().max()) < BF16_PARITY_ATOL

    weights = torch.randn_like(out_a[0].float()) / math.sqrt(float(out_a[0].shape[2]))
    (out_a[0].float() * weights + out_a[1].float() * weights).sum().backward()
    (out_b[0].float() * weights + out_b[1].float() * weights).sum().backward()

    for ta, tb in (
        (q_a[0].grad, q_b[0].grad),
        (q_a[1].grad, q_b[1].grad),
        (k_a[0].grad, k_b[0].grad),
        (k_a[1].grad, k_b[1].grad),
        (v_a[0].grad, v_b[0].grad),
        (v_a[1].grad, v_b[1].grad),
    ):
        assert ta is not None and tb is not None
        ta_f, tb_f = ta.detach().float(), tb.detach().float()
        assert torch.allclose(ta_f, tb_f, atol=BF16_PARITY_ATOL, rtol=BF16_PARITY_ATOL), (
            f"BF16 grad mismatch: max_abs={float((ta_f - tb_f).abs().max()):.5f}, "
            f"max_mag={float(tb_f.abs().max()):.5f}"
        )
        assert _grad_cosine(ta, tb) >= GRAD_COSINE_MIN


@pytest.mark.tier1
def test_f1_t1_03_sliding_window_fwd_bwd_parity_and_cutoff(deterministic_seed: int) -> None:
    """F1-T1-03: Sliding window (`W=32` at `T=128`) matches reference and blocks `q - k >= W` grads."""
    _ = deterministic_seed
    mod = require_target_module(M1_MOD_NAME, "M1")
    win = 32
    q_a, k_a, v_a, doc_ids = make_tiny_qkv_pair(
        TinyQKVConfig(batch=1, heads=2, seq_len=128, head_dim=16, bos_positions=(0,))
    )
    q_b, k_b, v_b = _clone_pair_detached(q_a), _clone_pair_detached(k_a), _clone_pair_detached(v_a)

    cfg = mod.TpuBornAttnConfig(window_size=win, block_q=32, block_k=32, use_pallas=True)
    out_a = mod.tpu_flash_born_attention(q_a[0], q_a[1], k_a[0], k_a[1], v_a[0], v_a[1], cfg, (doc_ids, None))
    out_b = tpu_pure_born_attn(q_b, k_b, v_b, doc_ids=doc_ids, attn_params=(win, 0, KERNEL_VAC_EPS))
    assert float((out_a[0].detach().float() - out_b[0].detach().float()).abs().max()) < BF16_PARITY_ATOL
    assert float((out_a[1].detach().float() - out_b[1].detach().float()).abs().max()) < BF16_PARITY_ATOL

    # Loss strictly at the final query token t=127 must send zero gradient to keys k < 127 - win + 1
    (out_a[0][:, :, -1, :].float().square().sum() + out_a[1][:, :, -1, :].float().square().sum()).backward()
    for grad_t in (k_a[0].grad, k_a[1].grad, v_a[0].grad, v_a[1].grad):
        assert grad_t is not None
        assert float(grad_t[:, :, : 128 - win, :].abs().max()) == 0.0


@pytest.mark.tier1
def test_f1_t1_04_bos_doc_ids_isolation(deterministic_seed: int) -> None:
    """F1-T1-04: Mutating tokens in document 0 produces `0.0` delta and `0.0` grad in document 1."""
    _ = deterministic_seed
    mod = require_target_module(M1_MOD_NAME, "M1")
    q_a, k_a, v_a, doc_ids = make_tiny_qkv_pair(
        TinyQKVConfig(batch=1, heads=2, seq_len=64, head_dim=16, bos_positions=(0, 32))
    )
    q_b, k_b, v_b = _clone_pair_detached(q_a), _clone_pair_detached(k_a), _clone_pair_detached(v_a)
    with torch.no_grad():
        k_b[0][:, :, :32, :] += 1.5
        v_b[1][:, :, :32, :] -= 1.2

    cfg = mod.TpuBornAttnConfig(window_size=0, block_q=32, block_k=32, use_pallas=True)
    out_a = mod.tpu_flash_born_attention(q_a[0], q_a[1], k_a[0], k_a[1], v_a[0], v_a[1], cfg, (doc_ids, None))
    out_b = mod.tpu_flash_born_attention(q_b[0], q_b[1], k_b[0], k_b[1], v_b[0], v_b[1], cfg, (doc_ids, None))

    assert float((out_a[0][:, :, 32:, :].detach() - out_b[0][:, :, 32:, :].detach()).abs().max()) == 0.0
    assert float((out_a[1][:, :, 32:, :].detach() - out_b[1][:, :, 32:, :].detach()).abs().max()) == 0.0

    # Backprop from doc 1 only must produce 0.0 grad on doc 0 K/V
    (out_a[0][:, :, 32:, :].float().sum() + out_a[1][:, :, 32:, :].float().sum()).backward()
    for grad_t in (k_a[0].grad, k_a[1].grad, v_a[0].grad, v_a[1].grad):
        assert grad_t is not None
        assert float(grad_t[:, :, :32, :].abs().max()) == 0.0


@pytest.mark.tier1
def test_f1_t1_05_vac_floor_broadcast_and_cpu_fallback(deterministic_seed: int) -> None:
    """F1-T1-05: Per-head `(H,)` & scalar `vac_floor` match `tpu_pure_born_attn` with clean CPU fallback."""
    _ = deterministic_seed
    mod = require_target_module(M1_MOD_NAME, "M1")
    q_a, k_a, v_a, doc_ids = make_tiny_qkv_pair(TinyQKVConfig(batch=1, heads=4, seq_len=32, head_dim=16))
    vac_head = torch.tensor([1e-3, 1e-2, 5e-2, 2e-1], dtype=torch.float32)
    vac_scalar = torch.tensor(5e-2, dtype=torch.float32)

    for vf in (vac_head, vac_scalar):
        cfg = mod.TpuBornAttnConfig(window_size=0, block_q=16, block_k=16, use_pallas=True)
        out_a = mod.tpu_flash_born_attention(q_a[0], q_a[1], k_a[0], k_a[1], v_a[0], v_a[1], cfg, (doc_ids, vf))
        out_b = tpu_pure_born_attn(q_a, k_a, v_a, doc_ids=doc_ids, vac_floor=vf, attn_params=(0, 0, KERNEL_VAC_EPS))
        assert float((out_a[0].detach().float() - out_b[0].detach().float()).abs().max()) < BF16_PARITY_ATOL
        assert float((out_a[1].detach().float() - out_b[1].detach().float()).abs().max()) < BF16_PARITY_ATOL


@pytest.mark.tier1
def test_f1_t1_06_op_purity_and_rule9_autograd(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
    deterministic_seed: int,
) -> None:
    """F1-T1-06: `StrictQuantumDispatchMode` (`0` forbidden ops/complex64) & Rule-9 autograd linter pass."""
    _ = deterministic_seed
    _, env = isolated_w102_env
    mod = require_target_module(M1_MOD_NAME, "M1")
    q_a, k_a, v_a, doc_ids = make_tiny_qkv_pair(TinyQKVConfig(batch=1, heads=2, seq_len=32, head_dim=16))
    cfg = mod.TpuBornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=True)

    def _loss() -> torch.Tensor:
        or_, oi_ = mod.tpu_flash_born_attention(q_a[0], q_a[1], k_a[0], k_a[1], v_a[0], v_a[1], cfg, (doc_ids, None))
        return or_.float().square().sum() + oi_.float().square().sum()

    assert_strict_quantum_purity(_loss, run_backward=True)

    out_json = tmp_path / "m1_rule9.json"
    proc = run_w102_cli(
        "scripts/custom_autograd_efficiency_linter.py",
        ["--paths", M1_REL_PATH, "--json-out", str(out_json)],
        env=env,
    )
    assert proc.returncode == 0, f"Rule-9 autograd linter failed on {M1_REL_PATH}:\n{proc.stdout}\n{proc.stderr}"
    rep = json_loads_strict_rfc8259(out_json.read_text(encoding="utf-8"))
    assert rep["passed"] is True and rep["num_violations"] == 0
    assert (REPO_ROOT / M1_REL_PATH).is_file()


# ==============================================================================
# Feature #1 (P0-Kernel) — Tier 2 (6 Tests)
# ==============================================================================
@pytest.mark.tier2
def test_f1_t2_01_degenerate_seq_len_one(deterministic_seed: int) -> None:
    """F1-T2-01: `T=1` (`< block_q, block_k`) matches reference cleanly for `window_size=0` and `256`."""
    _ = deterministic_seed
    mod = require_target_module(M1_MOD_NAME, "M1")
    for win in (0, 256):
        q_a, k_a, v_a, doc_ids = make_tiny_qkv_pair(
            TinyQKVConfig(batch=2, heads=2, seq_len=1, head_dim=16, bos_positions=(0,))
        )
        cfg = mod.TpuBornAttnConfig(window_size=win, block_q=128, block_k=128, use_pallas=True)
        out_a = mod.tpu_flash_born_attention(q_a[0], q_a[1], k_a[0], k_a[1], v_a[0], v_a[1], cfg, (doc_ids, None))
        out_b = tpu_pure_born_attn(q_a, k_a, v_a, doc_ids=doc_ids, attn_params=(win, 0, KERNEL_VAC_EPS))
        assert float((out_a[0].detach().float() - out_b[0].detach().float()).abs().max()) < BF16_PARITY_ATOL
        assert float((out_a[1].detach().float() - out_b[1].detach().float()).abs().max()) < BF16_PARITY_ATOL
        (out_a[0].float().sum() + out_a[1].float().sum()).backward()
        assert q_a[0].grad is not None and torch.isfinite(q_a[0].grad).all()
        assert q_a[1].grad is not None and torch.isfinite(q_a[1].grad).all()


@pytest.mark.tier2
def test_f1_t2_02_non_tile_multiple_seq_lens(deterministic_seed: int) -> None:
    """F1-T2-02: Non-tile-multiple lengths `T in {127, 129, 257}` match reference with zero pad leakage."""
    _ = deterministic_seed
    mod = require_target_module(M1_MOD_NAME, "M1")
    for seq_t in (127, 129, 257):
        q_a, k_a, v_a, doc_ids = make_tiny_qkv_pair(
            TinyQKVConfig(batch=1, heads=2, seq_len=seq_t, head_dim=16, bos_positions=(0, seq_t // 2))
        )
        cfg = mod.TpuBornAttnConfig(window_size=64, block_q=128, block_k=128, use_pallas=True)
        out_a = mod.tpu_flash_born_attention(q_a[0], q_a[1], k_a[0], k_a[1], v_a[0], v_a[1], cfg, (doc_ids, None))
        out_b = tpu_pure_born_attn(q_a, k_a, v_a, doc_ids=doc_ids, attn_params=(64, 0, KERNEL_VAC_EPS))
        assert float((out_a[0].detach().float() - out_b[0].detach().float()).abs().max()) < BF16_PARITY_ATOL
        assert float((out_a[1].detach().float() - out_b[1].detach().float()).abs().max()) < BF16_PARITY_ATOL


@pytest.mark.tier2
def test_f1_t2_03_bos_boundary_extremes(deterministic_seed: int) -> None:
    """F1-T2-03: All-single-doc, all-`<BOS>`, `doc_ids=None`, and dense intra-tile `<BOS>` match ref."""
    _ = deterministic_seed
    mod = require_target_module(M1_MOD_NAME, "M1")
    cfg = mod.TpuBornAttnConfig(window_size=0, block_q=32, block_k=32, use_pallas=True)
    seq_t = 32
    cases: list[torch.Tensor | None] = [
        None,
        compute_doc_ids_from_bos((0,), 1, seq_t),
        compute_doc_ids_from_bos(tuple(range(seq_t)), 1, seq_t),
        compute_doc_ids_from_bos((0, 3, 7, 15, 29), 1, seq_t),
    ]
    for doc_ids in cases:
        q_a, k_a, v_a, _ = make_tiny_qkv_pair(TinyQKVConfig(batch=1, heads=2, seq_len=seq_t, head_dim=16))
        out_a = mod.tpu_flash_born_attention(q_a[0], q_a[1], k_a[0], k_a[1], v_a[0], v_a[1], cfg, (doc_ids, None))
        out_b = tpu_pure_born_attn(q_a, k_a, v_a, doc_ids=doc_ids, attn_params=(0, 0, KERNEL_VAC_EPS))
        assert float((out_a[0].detach().float() - out_b[0].detach().float()).abs().max()) < BF16_PARITY_ATOL
        assert float((out_a[1].detach().float() - out_b[1].detach().float()).abs().max()) < BF16_PARITY_ATOL


@pytest.mark.tier2
def test_f1_t2_04_zero_qk_and_tiny_vac_eps() -> None:
    """F1-T2-04: All-zero `q, k` with tiny `vac_eps` produces exact zero finite outputs and finite grads."""
    mod = require_target_module(M1_MOD_NAME, "M1")
    shape = (1, 2, 16, 16)
    qr = torch.zeros(shape, dtype=torch.bfloat16, requires_grad=True)
    qi = torch.zeros(shape, dtype=torch.bfloat16, requires_grad=True)
    kr = torch.zeros(shape, dtype=torch.bfloat16, requires_grad=True)
    ki = torch.zeros(shape, dtype=torch.bfloat16, requires_grad=True)
    vr = torch.ones(shape, dtype=torch.bfloat16, requires_grad=True)
    vi = torch.ones(shape, dtype=torch.bfloat16, requires_grad=True)
    cfg = mod.TpuBornAttnConfig(window_size=0, vac_eps=1e-7, block_q=16, block_k=16, use_pallas=True)
    or_, oi_ = mod.tpu_flash_born_attention(qr, qi, kr, ki, vr, vi, cfg, ())
    assert torch.isfinite(or_).all() and torch.isfinite(oi_).all()
    assert float(or_.detach().abs().max()) == 0.0 and float(oi_.detach().abs().max()) == 0.0
    (or_.float().sum() + oi_.float().sum()).backward()
    for t in (qr, qi, kr, ki, vr, vi):
        assert t.grad is not None and torch.isfinite(t.grad).all()


@pytest.mark.tier2
def test_f1_t2_05_max_context_t2048_windowed_and_global(deterministic_seed: int) -> None:
    """F1-T2-05: `T=2048` context executes cleanly for both `window_size=256` and `0` on CPU."""
    _ = deterministic_seed
    mod = require_target_module(M1_MOD_NAME, "M1")
    for win in (256, 0):
        q_a, k_a, v_a, doc_ids = make_tiny_qkv_pair(
            TinyQKVConfig(batch=1, heads=2, seq_len=2048, head_dim=16, bos_positions=(0, 1024))
        )
        cfg = mod.TpuBornAttnConfig(window_size=win, block_q=128, block_k=128, use_pallas=True)
        or_, oi_ = mod.tpu_flash_born_attention(q_a[0], q_a[1], k_a[0], k_a[1], v_a[0], v_a[1], cfg, (doc_ids, None))
        assert or_.shape == (1, 2, 2048, 16)
        assert torch.isfinite(or_).all() and torch.isfinite(oi_).all()
        (or_.float().sum() + oi_.float().sum()).backward()
        assert q_a[0].grad is not None and torch.isfinite(q_a[0].grad).all()


@pytest.mark.tier2
def test_f1_t2_06_invalid_inputs_raise_cleanly() -> None:
    """F1-T2-06: Mismatched shapes, wrong `doc_ids`, negative `window_size`, or non-4D raise cleanly."""
    mod = require_target_module(M1_MOD_NAME, "M1")
    q_a, k_a, v_a, _ = make_tiny_qkv_pair(TinyQKVConfig(batch=1, heads=2, seq_len=16, head_dim=16))
    cfg = mod.TpuBornAttnConfig(window_size=0, block_q=16, block_k=16)

    with pytest.raises((ValueError, RuntimeError)):
        bad_k = torch.randn((1, 2, 12, 16), dtype=torch.bfloat16)
        mod.tpu_flash_born_attention(q_a[0], q_a[1], bad_k, bad_k, v_a[0], v_a[1], cfg, ())

    with pytest.raises((ValueError, RuntimeError)):
        bad_docs = torch.ones((1, 12), dtype=torch.long)
        mod.tpu_flash_born_attention(q_a[0], q_a[1], k_a[0], k_a[1], v_a[0], v_a[1], cfg, (bad_docs, None))

    with pytest.raises((ValueError, RuntimeError)):
        bad_cfg = mod.TpuBornAttnConfig(window_size=-4, block_q=16, block_k=16)
        mod.tpu_flash_born_attention(q_a[0], q_a[1], k_a[0], k_a[1], v_a[0], v_a[1], bad_cfg, ())

    with pytest.raises((ValueError, RuntimeError)):
        q_3d = q_a[0].squeeze(0)
        mod.tpu_flash_born_attention(q_3d, q_3d, k_a[0], k_a[1], v_a[0], v_a[1], cfg, ())
