#!/usr/bin/env python3
"""CPU Unit Tests for Milestone M5: `P4` Looped Carry Fix, Classical Anchor Trainer, & `P8` FP8/Soup CLI."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_ROOT: Path = REPO_ROOT / "src"
SCRIPTS_ROOT: Path = REPO_ROOT / "scripts"
for _p in (SRC_ROOT, SCRIPTS_ROOT, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ast_signature_and_length_linter as ast_linter  # noqa: E402
import eval_downstream_ar as p7  # noqa: E402
import eval_wave102_p8_fp8_and_soup as p8_cli  # noqa: E402
import eval_wave102_test_time_and_downstream as p4  # noqa: E402
import run_wave102_classical_anchor_gpu as classical_cli  # noqa: E402
import verify_agent_compliance as compliance  # noqa: E402

from qdlblocks.kernels.tpu_pallas_born_attn import TpuBornAttnConfig  # noqa: E402
from qdlblocks.layers.wave102_unbounded_factored_readout import FactoredReadoutConfig  # noqa: E402
from qdlblocks.models import compiled_leaderboard_classical_gpt as compiled_classical_mod  # noqa: E402
from qdlblocks.models.compiled_leaderboard_classical_gpt import CompiledLeaderboardClassicalGPT  # noqa: E402
from qdlblocks.models.wave102_xla_and_looped_quantum_gpt import (  # noqa: E402
    Wave102ModelConfig,
    Wave102XLAAndLoopedQuantumGPT,
)
from qdlblocks.optim.wave102_xla_optimizers import wrap_wave102_phases_  # noqa: E402

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
UNIT_DC: int = 32
UNIT_HEADS: int = 2
UNIT_VOCAB: int = 120
UNIT_VOCAB_PAD: int = 128
UNIT_BOS_ID: int = 119
UNIT_PROJ_DIM: int = 16
UNIT_PARITY_ATOL: float = 1.0e-4


def _build_tiny_w102(topology_mode: str, max_seq_len: int = 128) -> Wave102XLAAndLoopedQuantumGPT:
    cfg = Wave102ModelConfig(
        d_c=UNIT_DC,
        n_heads=UNIT_HEADS,
        topology_mode=topology_mode,
        mlp_mode="dense_4x",
        attn_cfg=TpuBornAttnConfig(window_size=8, block_q=16, block_k=16, use_pallas=False),
        readout_cfg=FactoredReadoutConfig(
            d_model_ri=2 * UNIT_DC,
            proj_dim=UNIT_PROJ_DIM,
            vocab_size=UNIT_VOCAB,
            vocab_pad=UNIT_VOCAB_PAD,
            chunk_tokens=16,
        ),
        ve_num_phases=16,
        num_ve_banks=3,
        max_seq_len=max_seq_len,
        bos_token_id=UNIT_BOS_ID,
        bfloat16_weights=False,
    )
    model = Wave102XLAAndLoopedQuantumGPT(cfg)
    model.eval()
    return model


@pytest.mark.parametrize("topology_mode", ("looped_k3", "looped_k5", "unlooped_8l"))
def test_p4_forward_trunk_with_carry_exact_parity_looped_and_unlooped(topology_mode: str) -> None:
    """Verify `forward_trunk_with_carry` matches `model.forward_features` within `1e-4` FP32."""
    torch.manual_seed(17 if topology_mode != "looped_k5" else 29)
    model = _build_tiny_w102(topology_mode=topology_mode, max_seq_len=128)
    bsz, t_full, t_chunk = 2, 64, 32
    idx = torch.randint(0, UNIT_BOS_ID - 1, (bsz, t_full), dtype=torch.long)
    idx[:, 0] = UNIT_BOS_ID
    idx[:, 13] = UNIT_BOS_ID
    idx[:, 32] = UNIT_BOS_ID
    idx[:, 47] = UNIT_BOS_ID

    carry_cfg = p4.CarryEvalConfig(
        seq_len=t_chunk,
        batch_size=bsz,
        eval_vocab_chunk_size=64,
        local_kv_carry=7,
        global_kv_carry=64,
        compact_wy_fp32_carry=True,
        use_carry=True,
        no_triton=True,
    )
    with torch.no_grad():
        h_ref = model.forward_features(idx)

        st_unchunked = p4.CarryEvalState()
        h_unchunked = p4.forward_trunk_with_carry(model, idx, st_unchunked, carry_cfg)
        diff_unchunked = float((h_ref - h_unchunked).abs().max().item())
        assert diff_unchunked <= UNIT_PARITY_ATOL, f"{topology_mode} unchunked diff={diff_unchunked}"

        st_chunked = p4.CarryEvalState()
        h_c0 = p4.forward_trunk_with_carry(model, idx[:, :t_chunk], st_chunked, carry_cfg)
        h_c1 = p4.forward_trunk_with_carry(model, idx[:, t_chunk:], st_chunked, carry_cfg)
        h_chunked = torch.cat((h_c0, h_c1), dim=1)
        diff_chunked = float((h_ref - h_chunked).abs().max().item())
        assert diff_chunked <= UNIT_PARITY_ATOL, f"{topology_mode} chunked diff={diff_chunked}"


def test_p4_looped_k3_bos_reset_and_causality_across_chunks() -> None:
    """Verify `<BOS>` isolation across chunks holds for `looped_k3` with injector + phase carry."""
    torch.manual_seed(43)
    model = _build_tiny_w102(topology_mode="looped_k3", max_seq_len=128)
    cfg = p4.CarryEvalConfig(
        seq_len=32,
        batch_size=1,
        eval_vocab_chunk_size=64,
        local_kv_carry=7,
        global_kv_carry=32,
        compact_wy_fp32_carry=True,
        use_carry=True,
        no_triton=True,
    )
    suffix = torch.randint(0, UNIT_BOS_ID - 1, (1, 31), dtype=torch.long)
    bos = torch.full((1, 1), UNIT_BOS_ID, dtype=torch.long)
    rand_a = torch.randint(0, UNIT_BOS_ID - 1, (1, 32), dtype=torch.long)
    rand_b = torch.randint(0, UNIT_BOS_ID - 1, (1, 32), dtype=torch.long)
    seq_a = torch.cat((rand_a, bos, suffix), dim=1)
    seq_b = torch.cat((rand_b, bos, suffix), dim=1)

    with torch.no_grad():
        s1, s2 = p4.CarryEvalState(), p4.CarryEvalState()
        _ = p4.forward_trunk_with_carry(model, seq_a[:, :32], s1, cfg)
        out_a = p4.forward_trunk_with_carry(model, seq_a[:, 32:], s1, cfg)
        _ = p4.forward_trunk_with_carry(model, seq_b[:, :32], s2, cfg)
        out_b = p4.forward_trunk_with_carry(model, seq_b[:, 32:], s2, cfg)

    diff = float((out_a - out_b).abs().max().item())
    assert diff < 1.0e-5, f"looped_k3 <BOS> reset leakage across chunks: diff={diff}"


def test_classical_anchor_isoflop_meta_budget() -> None:
    """Verify `iso_w102_factored` matches `24L d=1152` `666.65M` params & `<=3%` Iso-FLOP target."""
    cfg, info = p7.select_isoflop_classical_config("iso_w102_factored")
    assert cfg.num_layers == 24
    assert cfg.embed_dim == 1152
    assert cfg.num_heads == 9
    assert cfg.hidden_dim == 4608
    assert cfg.skip_attn_layers == (12,)
    assert cfg.long_window_layers == (0, 4, 8, 12, 16, 20, 23)
    assert info["op_purity_exempt"] is True
    with torch.device("meta"):
        m_meta = CompiledLeaderboardClassicalGPT(cfg)
    n_params = sum(p.numel() for p in m_meta.parameters())
    assert 666_000_000 <= n_params <= 667_000_000
    gf_meta = p7.measure_classical_flops_per_tok(cfg, 1024) / 1.0e9
    assert 2.85 <= gf_meta <= 3.10


@pytest.mark.parametrize("act_ckpt", (False, True))
def test_classical_anchor_synthetic_smoke_and_m3_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    act_ckpt: bool,
) -> None:
    """Verify `run_wave102_classical_anchor_gpu.py` smoke run saves M3-loadable `.pt` & required tags."""
    monkeypatch.setenv("QDL_DATA_DIR", str(tmp_path / "data_dir"))
    ckpt_dir = tmp_path / "ckpts"
    json_out = tmp_path / "classical_smoke.json"
    run_key = f"w102_classical_unit_ckpt_{int(act_ckpt)}"
    argv = [
        "--run-key", run_key,
        "--device", "cpu",
        "--tiny",
        "--synthetic-smoke",
        "--max-steps", "2",
        "--micro-batch", "2",
        "--grad-accum", "2",
        "--seq-len", "32",
        "--save-every", "1",
        "--ckpt-dir", str(ckpt_dir),
        "--json-out", str(json_out),
    ]
    if act_ckpt:
        argv.append("--activation-checkpointing")
    rc = classical_cli.main(argv)
    assert rc == 0
    assert json_out.is_file()

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["completed"] is True
    assert payload["op_purity_exempt"] is True
    assert payload["op_purity_exempt_reason"] == "Iso-FLOP Classical Anchor (CompiledLeaderboardClassicalGPT, P7)"
    assert payload["zero_data_peek_verified"] is True

    final_ckpt = ckpt_dir / f"{run_key}_final.pt"
    step1_ckpt = ckpt_dir / f"{run_key}_step1.pt"
    assert final_ckpt.is_file() and step1_ckpt.is_file()

    blob = torch.load(final_ckpt, map_location="cpu", weights_only=False)
    assert blob["model_family"] == "compiled_classical"
    assert blob["arch"] == "compiled_leaderboard_classical"
    assert "model" in blob and "cfg" in blob

    reloaded, arch, meta = p7.load_ar_eval_model(final_ckpt, torch.device("cpu"), no_triton=True)
    assert arch == "classical_leaderboard"
    assert meta["op_purity_exempt"] is True
    with torch.no_grad():
        _, loss_ev = reloaded(torch.randint(0, 200, (1, 16)), torch.randint(0, 200, (1, 16)))
        assert loss_ev is not None and torch.isfinite(loss_ev)


def test_p8_cli_soup_and_p8_verify_cpu(tmp_path: Path) -> None:
    """Verify `eval_wave102_p8_fp8_and_soup.py` `soup` and `p8-verify` subcommands on CPU."""
    torch.manual_seed(71)
    m_a = _build_tiny_w102("looped_k3", max_seq_len=64)
    m_b = _build_tiny_w102("looped_k3", max_seq_len=64)
    with torch.no_grad():
        for p in m_b.parameters():
            if p.is_floating_point():
                p.add_(0.02 * torch.randn_like(p))
        wrap_wave102_phases_(m_b)

    ckpt_a = tmp_path / "model_a.pt"
    ckpt_b = tmp_path / "model_b.pt"
    out_ckpt = tmp_path / "model_soup.pt"
    soup_json = tmp_path / "soup_metrics.json"
    meta_a = {"zero_data_peek_verified": True}
    torch.save(
        {"model": m_a.state_dict(), "cfg": asdict(m_a.cfg), "model_family": "quantum", "arch": "wave102_looped", "meta": meta_a},
        ckpt_a,
    )
    torch.save(
        {"model": m_b.state_dict(), "cfg": asdict(m_b.cfg), "model_family": "quantum", "arch": "wave102_looped", "meta": meta_a},
        ckpt_b,
    )

    rc_soup = p8_cli.main(
        [
            "soup",
            "--ckpt-a", str(ckpt_a),
            "--ckpt-b", str(ckpt_b),
            "--out-ckpt", str(out_ckpt),
            "--alpha", "0.5",
            "--mode", "riemannian_spectral",
            "--device", "cpu",
            "--json-out", str(soup_json),
        ]
    )
    assert rc_soup == 0 and out_ckpt.is_file() and soup_json.is_file()
    soup_rep = json.loads(soup_json.read_text(encoding="utf-8"))
    assert soup_rep["command"] == "soup"
    assert soup_rep["model_family"] == "quantum"
    assert soup_rep["arch"] == "wave102_looped"

    blended_blob = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    assert blended_blob["model_family"] == "quantum"
    assert blended_blob["arch"] == "wave102_looped"
    reloaded_soup, arch_s, _ = p4.load_wave101_or_wave102_checkpoint(out_ckpt, torch.device("cpu"), no_triton=True)
    assert arch_s == "wave102_looped"
    assert reloaded_soup is not None

    p8_json = tmp_path / "p8_cpu.json"
    rc_p8 = p8_cli.main(
        [
            "p8-verify",
            "--device", "cpu",
            "--tiny",
            "--warmup-iters", "1",
            "--bench-iters", "2",
            "--checkpoint", str(out_ckpt),
            "--out-json", str(p8_json),
        ]
    )
    assert rc_p8 == 0 and p8_json.is_file()
    p8_rep = json.loads(p8_json.read_text(encoding="utf-8"))
    assert p8_rep["command"] == "p8-verify"
    assert p8_rep["drift_within_0p005"] is True
    assert p8_rep["int8_ste_norm_ok"] is True
    assert p8_rep["int8_delta"] == 0.0
    assert p8_rep["int8_delta_exact_zero"] is True


def test_sm120_triton_softcap_ce_disable_helper(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify SM120 helper disables `HAS_TRITON` only on CUDA capability major >= 12."""
    monkeypatch.setattr(compiled_classical_mod, "HAS_TRITON", True)

    assert classical_cli._disable_sm120_triton_softcap_ce_if_needed(torch.device("cpu")) is False
    assert compiled_classical_mod.HAS_TRITON is True

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 9))
    assert classical_cli._disable_sm120_triton_softcap_ce_if_needed(torch.device("cuda")) is False
    assert compiled_classical_mod.HAS_TRITON is True

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    assert classical_cli._disable_sm120_triton_softcap_ce_if_needed(torch.device("cuda")) is True
    assert compiled_classical_mod.HAS_TRITON is False
    captured = capsys.readouterr()
    assert "[SM120 Safety] Disabled Triton softcap CE fallback loop (HAS_TRITON=False)" in captured.out


def test_m5_owned_files_ast_strict_and_compliance_gate() -> None:
    """Enforce Rule 1-9 AST limits and frozen-legacy / op-purity compliance across owned files."""
    owned = (
        "scripts/run_wave102_classical_anchor_gpu.py",
        "scripts/eval_wave102_p8_fp8_and_soup.py",
        "scripts/eval_wave102_test_time_and_downstream.py",
        "tests/test_wave102_m5_classical_and_p8_unit.py",
    )
    cfg = ast_linter.LinterConfig(paths=owned, strict=True)
    for rel in owned:
        res = ast_linter.audit_python_file(str(REPO_ROOT / rel), cfg)
        assert res["passed"], f"AST lint failed for {rel}: {res['violations']}"
        assert res["code_lines"] <= 1000, f"{rel} exceeded 1000 SLOC: {res['code_lines']}"

    comp_cfg = compliance.ComplianceConfig(
        files=owned,
        frozen_baseline=str(REPO_ROOT / ".cache" / "frozen_legacy_hashes.json"),
        skip_pytest=True,
        skip_runtime_g4=True,
    )
    for fn in (
        compliance.evaluate_gate_g1,
        compliance.evaluate_gate_g2,
        compliance.evaluate_gate_g3,
        compliance.evaluate_gate_g4,
    ):
        gate = fn(comp_cfg)
        assert gate.passed is True, f"Gate {gate.gate_id} failed: {gate.violations}"
