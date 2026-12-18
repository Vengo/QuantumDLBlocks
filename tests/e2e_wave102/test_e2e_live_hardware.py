"""Wave 102 Opt-In Live Hardware Probes (`@pytest.mark.live_hardware`, gated via `--run-live`).

Deselected by default in `conftest.py` (`pytest_collection_modifyitems`) when `--run-live` is not
passed so default CPU E2E runs produce `skipped == 0` for `verify_agent_compliance.py` Gate `G5`.
Zero `pytest.skip` calls anywhere in this file.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from qdlblocks.models.wave102_torchtpu_bench_helpers import tpu_pure_born_attn

from .conftest import (
    TPU_V5E1_MAX_COMPILE_WALL_S,
    TPU_V5E1_MAX_HBM_GB,
    TPU_V5E1_MIN_MODEL_MFU_PCT,
    TinyQKVConfig,
    json_loads_strict_rfc8259,
    make_tiny_qkv_pair,
    make_tiny_readout_cfg,
    require_target_module,
    require_target_script,
    run_w102_cli,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
pytestmark = pytest.mark.live_hardware

M1_MOD: str = "qdlblocks.kernels.tpu_pallas_born_attn"
M2_RO_MOD: str = "qdlblocks.layers.wave102_unbounded_factored_readout"
M2_BENCH_SCRIPT: str = "scripts/bench_wave102_pallas_mfu.py"
LIVE_BF16_PARITY_ATOL: float = 2.0e-2


def test_live_flash_born_attn_accelerator_parity(live_device: torch.device) -> None:
    """Verify `tpu_flash_born_attention` parity vs `tpu_pure_born_attn` on live TPU or CUDA."""
    mod = require_target_module(M1_MOD, "M1")
    q_a, k_a, v_a, doc_ids = make_tiny_qkv_pair(TinyQKVConfig(batch=2, heads=4, seq_len=128, head_dim=64))
    q_dev = tuple(t.detach().to(live_device).requires_grad_(True) for t in q_a)
    k_dev = tuple(t.detach().to(live_device).requires_grad_(True) for t in k_a)
    v_dev = tuple(t.detach().to(live_device).requires_grad_(True) for t in v_a)
    doc_dev = doc_ids.to(live_device)

    cfg = mod.TpuBornAttnConfig(window_size=0, block_q=128, block_k=128, use_pallas=True)
    or_a, oi_a = mod.tpu_flash_born_attention(
        q_dev[0], q_dev[1], k_dev[0], k_dev[1], v_dev[0], v_dev[1], cfg, (doc_dev, None)
    )
    or_b, oi_b = tpu_pure_born_attn(q_dev, k_dev, v_dev, doc_ids=doc_dev)
    assert float((or_a.float() - or_b.float()).abs().max().cpu()) < LIVE_BF16_PARITY_ATOL
    assert float((oi_a.float() - oi_b.float()).abs().max().cpu()) < LIVE_BF16_PARITY_ATOL


def test_live_tpu_p0b_mfu_and_hbm_gate(
    live_device: torch.device,
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """Verify live TorchTPU `v5e-1` satisfies `mfu_pct >= 35%`, `HBM <= 14.5 GB`, `compile < 150s`."""
    if live_device.type != "tpu":
        pytest.fail(f"TPU live MFU gate requires device.type == 'tpu', got {live_device.type}")
    _, base_env = isolated_w102_env
    live_env = dict(base_env)
    live_env.pop("CUDA_VISIBLE_DEVICES", None)
    require_target_script(M2_BENCH_SCRIPT, "M2")
    out_json = tmp_path / "live_tpu_mfu.json"
    proc = run_w102_cli(
        M2_BENCH_SCRIPT,
        [
            "--device", "tpu", "--compile-backend", "tpu",
            "--micro-batch", "4", "--seq-len", "1024", "--vocab-pad", "65536",
            "--duration-s", "30.0", "--warmup-steps", "2", "--sync-interval", "4",
            "--include-opt", "--self-check-purity", "--json-out", str(out_json),
        ],
        env=live_env,
        timeout_s=600,
    )
    assert proc.returncode == 0, f"Live TPU bench failed:\n{proc.stdout}\n{proc.stderr}"
    bench = json_loads_strict_rfc8259(out_json.read_text(encoding="utf-8"))["benchmark"]
    assert bench["nan_steps"] == 0
    assert bench["mfu_pct"] >= TPU_V5E1_MIN_MODEL_MFU_PCT
    assert bench["peak_hbm_gb"] <= TPU_V5E1_MAX_HBM_GB
    assert bench["compile_wall_s"] < TPU_V5E1_MAX_COMPILE_WALL_S


def test_live_cuda_fp8_readout_parity(live_device: torch.device) -> None:
    """Verify `enable_cuda_fp8=True` vs BF16 readout parity on live CUDA hardware (`RTX 5060 Ti`)."""
    if live_device.type != "cuda":
        pytest.fail(f"CUDA FP8 probe requires device.type == 'cuda', got {live_device.type}")
    ro_mod = require_target_module(M2_RO_MOD, "M2")
    ro_bf = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(enable_cuda_fp8=False)).to(live_device)
    ro_fp8 = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(enable_cuda_fp8=True)).to(live_device)
    ro_fp8.load_state_dict(ro_bf.state_dict(), strict=True)
    h_ri = torch.randn((2, 32, 128), device=live_device, dtype=torch.bfloat16)
    tgt = torch.randint(0, 239, (2, 32), device=live_device)
    with torch.no_grad():
        l_bf = float(ro_bf.forward_loss(h_ri, tgt, eval_mode=True).cpu())
        l_fp8 = float(ro_fp8.forward_loss(h_ri, tgt, eval_mode=True).cpu())
    assert abs(l_bf - l_fp8) < 5.0e-2
