"""Wave 102 Milestone M3 E2E Tests: Zero-Backward TTT Eval (`P4`) & Downstream AR / Anchor (`P7`).

Dynamic script/module checks via `require_target_script` / `require_target_module` ensure clean
`--collect-only` and fast failure before M3 (`eval_wave102_test_time_and_downstream.py`,
`eval_downstream_ar.py`) lands. Zero skips.
"""

from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
from qdlblocks.benchmarks.qubit_ensemble_eval import evaluate_qubit_ensemble_shard0_validation
from qdlblocks.models import (
    CompiledLeaderboardClassicalConfig,
    CompiledLeaderboardClassicalGPT,
    evaluate_compiled_leaderboard_validation,
)
from qdlblocks.models.wave101_colab_quantum_gpt import (
    WAVE101_BETA_SPAN_WIDE,
    Wave101ColabQuantumConfig,
    Wave101ColabQuantumGPT,
)
from qdlblocks.models.wave102_torchtpu_bench_helpers import (
    Wave102TorchTPUConfig,
    compute_wave101_analytical_flops_per_token,
)

from .conftest import (
    TINY_BOS_TOKEN_ID,
    TINY_VALID_VOCAB_SIZE,
    TINY_VOCAB_SIZE,
    json_loads_strict_rfc8259,
    require_target_module,
    require_target_script,
    run_w102_cli,
    write_synthetic_fineweb_shard,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
pytestmark = pytest.mark.m3_target

TTT_SCRIPT: str = "scripts/eval_wave102_test_time_and_downstream.py"
DOWNSTREAM_SCRIPT: str = "scripts/eval_downstream_ar.py"
TTT_MOD: str = "scripts.eval_wave102_test_time_and_downstream"
DOWNSTREAM_MOD: str = "scripts.eval_downstream_ar"

DOWNSTREAM_REQUIRED_METRICS: tuple[str, ...] = (
    "lambada",
    "hellaswag",
    "piqa",
    "arc_easy",
    "induction_mqar",
    "rare_rep_and_zipf",
)
ISO_FLOP_MAX_REL_DIFF: float = 0.03


def _save_tiny_w101_checkpoint(ckpt_path: Path, *, seq_len: int = 64) -> tuple[Path, Wave101ColabQuantumGPT]:
    """Build and save a tiny `Wave101ColabQuantumGPT` checkpoint matching `eval_wave102` loader."""
    torch.manual_seed(77)
    cfg = Wave101ColabQuantumConfig(
        complex_dim=64,
        num_layers=2,
        num_heads=4,
        ve_num_phases=16,
        bipartite_mat_dim=4,
        beta_span=WAVE101_BETA_SPAN_WIDE,
        num_ve_banks=2,
        window_size=16,
        max_seq_len=seq_len,
        vocab_size=TINY_VOCAB_SIZE,
        valid_vocab_size=TINY_VALID_VOCAB_SIZE,
        bos_token_id=TINY_BOS_TOKEN_ID,
        readout_chunk_tokens=32,
        bfloat16_weights=False,
        use_triton_attn=False,
        use_triton_ce=False,
    )
    model = Wave101ColabQuantumGPT(cfg)
    model.eval()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": asdict(cfg), "model": model.state_dict()}, ckpt_path)
    return ckpt_path, model


def _save_tiny_classical_checkpoint(ckpt_path: Path, *, seq_len: int = 64) -> tuple[Path, CompiledLeaderboardClassicalGPT]:
    """Build and save a tiny `CompiledLeaderboardClassicalGPT` checkpoint into `tmp_path`."""
    torch.manual_seed(88)
    cfg = CompiledLeaderboardClassicalConfig(
        vocab_size=TINY_VOCAB_SIZE,
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        hidden_dim=128,
        max_seq_len=seq_len,
        num_value_embeddings=1,
        skip_attn_layers=(),
        long_window_layers=(0,),
        use_flex_doc_swc=False,
        bfloat16_weights=False,
    )
    model = CompiledLeaderboardClassicalGPT(cfg)
    model.eval()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": asdict(cfg), "model": model.state_dict()}, ckpt_path)
    return ckpt_path, model


# ==============================================================================
# Feature #7 (P4 Zero-Backward Test-Time Eval Upgrades) — Tier 1 (5) & Tier 2 (5)
# ==============================================================================
@pytest.mark.tier1
def test_f7_t1_01_ttt_zero_backward_and_no_param_mutation(
    isolated_w102_env: tuple[Path, dict[str, str]],
    synthetic_tiny_w102_shards: dict[str, Any],
    tmp_path: Path,
) -> None:
    """F7-T1-01: `eval_wave102_test_time_and_downstream.py` runs `0` backward passes and zero param edits."""
    _, env = isolated_w102_env
    require_target_script(TTT_SCRIPT, "M3")
    ckpt_p, model = _save_tiny_w101_checkpoint(tmp_path / "w101_tiny.pt")
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    out_json = tmp_path / "ttt_zero_bwd.json"

    proc = run_w102_cli(
        TTT_SCRIPT,
        [
            "--checkpoint", str(ckpt_p),
            "--val-path", str(synthetic_tiny_w102_shards["val_path"]),
            "--modes", "baseline,carry_only",
            "--max-tokens", "128",
            "--seq-len", "32",
            "--batch-size", "2",
            "--eval-vocab-chunk", "64",
            "--no-triton",
            "--json-out", str(out_json),
        ],
        env=env,
    )
    assert proc.returncode == 0, f"TTT CLI failed:\n{proc.stdout}\n{proc.stderr}"
    payload = json_loads_strict_rfc8259(out_json.read_text(encoding="utf-8"))
    assert payload["zero_backward_verified"] is True
    assert payload["training_shard_read_violations"] == []
    for k, v in model.state_dict().items():
        assert torch.equal(before[k], v)


@pytest.mark.tier1
def test_f7_t1_02_ttt_causal_bos_reset_cross_window_carry(tmp_path: Path) -> None:
    """F7-T1-02: Carry crosses chunk boundaries without `<BOS>`, and resets exactly when `<BOS>` starts chunk 2."""
    mod = require_target_module(TTT_MOD, "M3")
    _, model = _save_tiny_w101_checkpoint(tmp_path / "w101_carry.pt")
    cfg = mod.CarryEvalConfig(seq_len=16, batch_size=1, eval_vocab_chunk_size=64, use_carry=True, no_triton=True)

    chunk1 = torch.randint(0, TINY_VALID_VOCAB_SIZE - 2, (1, 16), dtype=torch.long)
    chunk2_no_bos = torch.randint(0, TINY_VALID_VOCAB_SIZE - 2, (1, 16), dtype=torch.long)
    chunk2_with_bos = chunk2_no_bos.clone()
    chunk2_with_bos[0, 0] = TINY_BOS_TOKEN_ID

    h_stateless = mod.forward_trunk_with_carry(model, chunk2_no_bos, mod.CarryEvalState(), cfg)
    st_carry = mod.CarryEvalState()
    _ = mod.forward_trunk_with_carry(model, chunk1, st_carry, cfg)
    h_carried = mod.forward_trunk_with_carry(model, chunk2_no_bos, st_carry, cfg)
    assert float((h_carried - h_stateless).abs().max()) > 1.0e-4

    h_bos_stateless = mod.forward_trunk_with_carry(model, chunk2_with_bos, mod.CarryEvalState(), cfg)
    st_bos = mod.CarryEvalState()
    _ = mod.forward_trunk_with_carry(model, chunk1, st_bos, cfg)
    h_bos_carried = mod.forward_trunk_with_carry(model, chunk2_with_bos, st_bos, cfg)
    assert float((h_bos_carried - h_bos_stateless).abs().max()) < 1.0e-4


@pytest.mark.tier1
def test_f7_t1_03_ttt_strict_causality_future_perturbation(tmp_path: Path) -> None:
    """F7-T1-03: Perturbing future tokens `x[:, t+1:]` yields `0.0` change in features at positions `<= t`."""
    mod = require_target_module(TTT_MOD, "M3")
    _, model = _save_tiny_w101_checkpoint(tmp_path / "w101_causal.pt")
    cfg = mod.CarryEvalConfig(seq_len=32, batch_size=1, eval_vocab_chunk_size=64, use_carry=True, no_triton=True)
    x_a = torch.randint(0, TINY_VALID_VOCAB_SIZE - 2, (1, 32), dtype=torch.long)
    x_b = x_a.clone()
    x_b[:, 16:] = (x_b[:, 16:] + 7) % (TINY_VALID_VOCAB_SIZE - 2)
    h_a = mod.forward_trunk_with_carry(model, x_a, mod.CarryEvalState(), cfg)
    h_b = mod.forward_trunk_with_carry(model, x_b, mod.CarryEvalState(), cfg)
    assert float((h_a[:, :16] - h_b[:, :16]).abs().max()) == 0.0


@pytest.mark.tier1
def test_f7_t1_04_ttt_disjoint_dev_scalar_calibration(
    synthetic_tiny_w102_shards: dict[str, Any],
    tmp_path: Path,
) -> None:
    """F7-T1-04: Disjoint-dev-split `(beta_eff, lo_bias)` scalar calibration emits full telemetry."""
    mod = require_target_module(TTT_MOD, "M3")
    _, model = _save_tiny_w101_checkpoint(tmp_path / "w101_cal.pt")
    carry_cfg = mod.CarryEvalConfig(seq_len=32, batch_size=2, eval_vocab_chunk_size=64, use_carry=True, no_triton=True)
    cal_cfg = mod.ScalarCalConfig(dev_start_idx=256, dev_tokens=128, official_test_end_idx=256)
    cal_info = mod.calibrate_scalars_disjoint_dev(model, synthetic_tiny_w102_shards["val_path"], cal_cfg, carry_cfg)
    for key in ("best_beta_mult", "best_lo_bias_delta", "dev_baseline_ce", "dev_calibrated_ce", "dev_gain_nats"):
        assert key in cal_info
    assert float(cal_info["dev_calibrated_ce"]) <= float(cal_info["dev_baseline_ce"]) + 1.0e-6


@pytest.mark.tier1
def test_f7_t1_05_ttt_evaluates_synthetic_checkpoint_against_shard(
    isolated_w102_env: tuple[Path, dict[str, str]],
    synthetic_tiny_w102_shards: dict[str, Any],
    tmp_path: Path,
) -> None:
    """F7-T1-05: Evaluates synthetic `.pt` checkpoint on CPU against `20240520`-header shard cleanly."""
    _, env = isolated_w102_env
    require_target_script(TTT_SCRIPT, "M3")
    ckpt_p, _ = _save_tiny_w101_checkpoint(tmp_path / "w101_eval.pt")
    out_json = tmp_path / "ttt_eval.json"
    proc = run_w102_cli(
        TTT_SCRIPT,
        [
            "--checkpoint", str(ckpt_p),
            "--val-path", str(synthetic_tiny_w102_shards["val_path"]),
            "--modes", "baseline,carry_only",
            "--max-tokens", "256",
            "--seq-len", "32",
            "--batch-size", "2",
            "--eval-vocab-chunk", "64",
            "--no-triton",
            "--json-out", str(out_json),
        ],
        env=env,
    )
    assert proc.returncode == 0, f"TTT eval failed:\n{proc.stdout}\n{proc.stderr}"
    payload = json_loads_strict_rfc8259(out_json.read_text(encoding="utf-8"))
    base_ce = float(payload["official_10m"]["baseline"]["val_ce"])
    carry_ce = float(payload["official_10m"]["carry_only"]["val_ce"])
    assert 0.0 < base_ce < 20.0 and 0.0 < carry_ce < 20.0


@pytest.mark.tier2
def test_f7_t2_01_ttt_all_bos_stream_resets_every_token(tmp_path: Path) -> None:
    """F7-T2-01: An all-`<BOS>` stream resets cross-window state cleanly without NaN."""
    mod = require_target_module(TTT_MOD, "M3")
    _, model = _save_tiny_w101_checkpoint(tmp_path / "w101_all_bos.pt")
    cfg = mod.CarryEvalConfig(seq_len=16, batch_size=1, eval_vocab_chunk_size=64, use_carry=True, no_triton=True)
    all_bos = torch.full((1, 16), TINY_BOS_TOKEN_ID, dtype=torch.long)
    state = mod.CarryEvalState()
    for _ in range(2):
        h = mod.forward_trunk_with_carry(model, all_bos, state, cfg)
        assert torch.isfinite(h).all()


@pytest.mark.tier2
def test_f7_t2_02_ttt_no_bos_stream_carries_three_windows_cleanly(tmp_path: Path) -> None:
    """F7-T2-02: A 3-window stream with zero `<BOS>` tokens carries cleanly with finite NLL."""
    mod = require_target_module(TTT_MOD, "M3")
    _, model = _save_tiny_w101_checkpoint(tmp_path / "w101_no_bos.pt")
    cfg = mod.CarryEvalConfig(seq_len=16, batch_size=1, eval_vocab_chunk_size=64, use_carry=True, no_triton=True)
    state = mod.CarryEvalState()
    for _ in range(3):
        x_c = torch.randint(0, TINY_VALID_VOCAB_SIZE - 2, (1, 16), dtype=torch.long)
        y_c = torch.randint(0, TINY_VALID_VOCAB_SIZE - 2, (1, 16), dtype=torch.long)
        h = mod.forward_trunk_with_carry(model, x_c, state, cfg)
        nll_s, _, cnt = mod.eval_readout_multi_shifts(model.readout, h, y_c, ((1.0, 0.0),), eval_vocab_chunk_size=64)[0]
        assert cnt == 16 and torch.isfinite(torch.tensor(nll_s))


@pytest.mark.tier2
def test_f7_t2_03_ttt_overlapping_dev_eval_split_rejected(
    isolated_w102_env: tuple[Path, dict[str, str]],
    synthetic_tiny_w102_shards: dict[str, Any],
    tmp_path: Path,
) -> None:
    """F7-T2-03: Overlapping `dev_start_idx < official_test_end_idx` raises `ValueError` (zero test peek!)."""
    _, env = isolated_w102_env
    require_target_script(TTT_SCRIPT, "M3")
    ckpt_p, _ = _save_tiny_w101_checkpoint(tmp_path / "w101_overlap.pt")
    proc = run_w102_cli(
        TTT_SCRIPT,
        [
            "--checkpoint", str(ckpt_p),
            "--val-path", str(synthetic_tiny_w102_shards["val_path"]),
            "--modes", "baseline,cal_only",
            "--dev-start-idx", "0",
            "--dev-tokens", "128",
            "--max-tokens", "128",
            "--no-triton",
        ],
        env=env,
    )
    assert proc.returncode != 0


@pytest.mark.tier2
def test_f7_t2_04_ttt_vocab_chunk_size_1_vs_oversized_parity(tmp_path: Path) -> None:
    """F7-T2-04: `eval_vocab_chunk_size=1` and `512` (`> vocab_size`) agree within `1e-5`."""
    _, model = _save_tiny_w101_checkpoint(tmp_path / "w101_chunks.pt")
    shard = write_synthetic_fineweb_shard(
        tmp_path / "chunk_val.bin",
        num_tokens=256,
        vocab_size=TINY_VALID_VOCAB_SIZE,
        bos_token_id=TINY_BOS_TOKEN_ID,
    )
    r_small = evaluate_qubit_ensemble_shard0_validation(
        model, shard, max_eval_tokens=128, batch_size=2, seq_len=32, eval_vocab_chunk_size=1
    )
    r_big = evaluate_qubit_ensemble_shard0_validation(
        model, shard, max_eval_tokens=128, batch_size=2, seq_len=32, eval_vocab_chunk_size=512
    )
    assert abs(r_small["val_ce"] - r_big["val_ce"]) < 1.0e-5


@pytest.mark.tier2
def test_f7_t2_05_ttt_missing_checkpoint_fails_fast(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F7-T2-05: Missing checkpoint path fails fast with non-zero exit code."""
    _, env = isolated_w102_env
    require_target_script(TTT_SCRIPT, "M3")
    proc = run_w102_cli(
        TTT_SCRIPT,
        ["--checkpoint", str(tmp_path / "does_not_exist.pt"), "--no-triton"],
        env=env,
    )
    assert proc.returncode != 0


# ==============================================================================
# Feature #10 (P7 Downstream AR Suite + Iso-FLOP Anchor) — Tier 1 (5) & Tier 2 (5)
# ==============================================================================
@pytest.mark.tier1
def test_f10_t1_01_downstream_ar_cli_quantum_checkpoint(
    isolated_w102_env: tuple[Path, dict[str, str]],
    synthetic_tiny_w102_shards: dict[str, Any],
    tmp_path: Path,
) -> None:
    """F10-T1-01: `eval_downstream_ar.py` emits all 6 downstream AR metrics on tiny quantum checkpoint."""
    _, env = isolated_w102_env
    require_target_script(DOWNSTREAM_SCRIPT, "M3")
    ckpt_p, _ = _save_tiny_w101_checkpoint(tmp_path / "q_down.pt")
    out_json = tmp_path / "q_downstream.json"
    proc = run_w102_cli(
        DOWNSTREAM_SCRIPT,
        [
            "--checkpoint", str(ckpt_p),
            "--val-path", str(synthetic_tiny_w102_shards["val_path"]),
            "--zipf-source", "bpe_rank_zipf",
            "--max-examples", "2",
            "--max-rare-tokens", "256",
            "--seq-len", "32",
            "--batch-size", "2",
            "--eval-vocab-chunk", "64",
            "--cpu",
            "--no-triton",
            "--json-out", str(out_json),
        ],
        env=env,
    )
    assert proc.returncode == 0, f"Downstream CLI failed:\n{proc.stdout}\n{proc.stderr}"
    payload = json_loads_strict_rfc8259(out_json.read_text(encoding="utf-8"))
    q_ev = payload["quantum_eval"]
    for key in DOWNSTREAM_REQUIRED_METRICS:
        assert key in q_ev, f"Missing downstream metric {key}"
    assert q_ev["op_purity_exempt"] is False
    assert q_ev["zero_backward_verified"] is True
    assert payload["training_shard_read_violations"] == []


@pytest.mark.tier1
def test_f10_t1_02_downstream_ar_cli_classical_anchor_checkpoint(
    isolated_w102_env: tuple[Path, dict[str, str]],
    synthetic_tiny_w102_shards: dict[str, Any],
    tmp_path: Path,
) -> None:
    """F10-T1-02: Same `eval_downstream_ar.py` CLI evaluates `CompiledLeaderboardClassicalGPT` cleanly."""
    _, env = isolated_w102_env
    require_target_script(DOWNSTREAM_SCRIPT, "M3")
    ckpt_p, _ = _save_tiny_classical_checkpoint(tmp_path / "c_down.pt")
    out_json = tmp_path / "c_downstream.json"
    proc = run_w102_cli(
        DOWNSTREAM_SCRIPT,
        [
            "--classical-checkpoint", str(ckpt_p),
            "--val-path", str(synthetic_tiny_w102_shards["val_path"]),
            "--zipf-source", "bpe_rank_zipf",
            "--max-examples", "2",
            "--max-rare-tokens", "256",
            "--seq-len", "32",
            "--batch-size", "2",
            "--eval-vocab-chunk", "64",
            "--cpu",
            "--no-triton",
            "--json-out", str(out_json),
        ],
        env=env,
    )
    assert proc.returncode == 0, f"Classical anchor downstream failed:\n{proc.stdout}\n{proc.stderr}"
    payload = json_loads_strict_rfc8259(out_json.read_text(encoding="utf-8"))
    c_ev = payload["classical_anchor"]
    for key in DOWNSTREAM_REQUIRED_METRICS:
        assert key in c_ev, f"Missing classical downstream metric {key}"
    assert c_ev["op_purity_exempt"] is True
    assert bool(c_ev["op_purity_exempt_reason"])
    assert c_ev["zero_backward_verified"] is True


@pytest.mark.tier1
def test_f10_t1_03_downstream_ar_zero_backward_and_immutable_weights(
    synthetic_tiny_w102_shards: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """F10-T1-03: Programmatic downstream eval performs `0` `.backward()` calls and zero param edits."""
    mod = require_target_module(DOWNSTREAM_MOD, "M3")
    _, model = _save_tiny_w101_checkpoint(tmp_path / "q_imm.pt")
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def _forbid_backward(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("backward() forbidden during downstream AR eval")

    monkeypatch.setattr(torch.Tensor, "backward", _forbid_backward)
    ev_cfg = mod.DownstreamEvalConfig(
        max_examples=2, seq_len=32, batch_size=2, eval_vocab_chunk=64, offline_fallback=True
    )
    tok_spec = mod.TokenBatchEvalSpec(
        val_path=synthetic_tiny_w102_shards["val_path"],
        max_rare_tokens=256,
        zipf_source="bpe_rank_zipf",
        mqar_seq_len=32,
        mqar_pairs=(4,),
        induction_seq_lens=(16,),
        eval_batches=1,
        bos_token_id=TINY_BOS_TOKEN_ID,
    )
    res = mod.run_downstream_suite(model, {"op_purity_exempt": False, "disable_triton": True}, ev_cfg, tok_spec)
    assert res["zero_backward_verified"] is True
    assert res["op_purity_exempt"] is False
    for k, v in model.state_dict().items():
        assert torch.equal(before[k], v)


@pytest.mark.tier1
def test_f10_t1_04_iso_flop_classical_anchor_sizing_and_shard0_eval(
    synthetic_tiny_w102_shards: dict[str, Any],
    tmp_path: Path,
) -> None:
    """F10-T1-04: Classical anchor sizing matches Wave 102 `8L d_c=1024` within `<= 3%` FLOPs/tok."""
    mod = require_target_module(DOWNSTREAM_MOD, "M3")
    q_flops = compute_wave101_analytical_flops_per_token(Wave102TorchTPUConfig(), 1024)["model_flops_per_tok"]
    c_cfg, info = mod.select_isoflop_classical_config("iso_w101", ve_banks=3)
    c_flops = mod.compute_classical_analytical_flops_per_tok(c_cfg, seq_len=1024)
    rel_diff = abs(c_flops - q_flops) / q_flops
    assert rel_diff <= ISO_FLOP_MAX_REL_DIFF
    assert abs(float(info["delta_pct"])) <= 3.0
    assert info["op_purity_exempt"] is True

    _, info2 = mod.select_isoflop_classical_config(
        mod.IsoFlopAnchorSpec(target_gflops_per_tok=q_flops / 1.0e9, max_delta_pct=3.0)
    )
    assert abs(float(info2["delta_pct"])) <= 3.0

    _, q_m = _save_tiny_w101_checkpoint(tmp_path / "q_iso.pt")
    _, c_m = _save_tiny_classical_checkpoint(tmp_path / "c_iso.pt")
    val_p = synthetic_tiny_w102_shards["val_path"]
    qr = evaluate_qubit_ensemble_shard0_validation(q_m, val_p, max_eval_tokens=128, batch_size=2, seq_len=32, eval_vocab_chunk_size=64)
    cr = evaluate_compiled_leaderboard_validation(c_m, val_p, val_tokens_budget=128, batch_size=2, seq_len=32, valid_vocab_size=TINY_VALID_VOCAB_SIZE, chunk_tokens=64)
    assert qr["eval_tokens"] == cr["eval_tokens"] == 128.0


@pytest.mark.tier1
def test_f10_t1_05_op_purity_exemption_boundary(tmp_path: Path) -> None:
    """F10-T1-05: `CompiledLeaderboardClassicalGPT` triggers `StrictQuantumDispatchMode` (`op_purity_exempt`)."""
    _, c_m = _save_tiny_classical_checkpoint(tmp_path / "c_pur.pt")
    x = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (1, 16))
    with StrictQuantumDispatchMode() as mode:
        _ = c_m.forward_features(x)
    assert len(mode.forbidden_hits()) > 0, "Expected classical anchor to trigger StrictQuantumDispatchMode"


@pytest.mark.tier2
def test_f10_t2_01_downstream_one_example_vs_missing_dataset_and_isoflop_bounds(
    synthetic_tiny_w102_shards: dict[str, Any],
    tmp_path: Path,
) -> None:
    """F10-T2-01: `1`-example downstream batch scores cleanly; missing dataset & out-of-range Iso-FLOP raise."""
    mod = require_target_module(DOWNSTREAM_MOD, "M3")
    _, model = _save_tiny_w101_checkpoint(tmp_path / "q_one.pt")
    ev_1 = mod.DownstreamEvalConfig(
        max_examples=1, seq_len=32, batch_size=1, eval_vocab_chunk=64, offline_fallback=True
    )
    tok_spec = mod.TokenBatchEvalSpec(
        val_path=synthetic_tiny_w102_shards["val_path"],
        max_rare_tokens=128,
        zipf_source="bpe_rank_zipf",
        mqar_seq_len=32,
        mqar_pairs=(4,),
        induction_seq_lens=(16,),
        eval_batches=1,
        bos_token_id=TINY_BOS_TOKEN_ID,
    )
    res_1 = mod.run_downstream_suite(model, {"op_purity_exempt": False}, ev_1, tok_spec)
    assert res_1["lambada"]["num_examples"] == 1
    assert all(key in res_1 for key in DOWNSTREAM_REQUIRED_METRICS)

    with pytest.raises(RuntimeError):
        mod.load_benchmark_examples(
            "lambada",
            mod.DownstreamEvalConfig(dataset_dir=tmp_path / "missing_dir", offline_fallback=False),
        )
    with pytest.raises(ValueError):
        mod.select_isoflop_classical_config(
            mod.IsoFlopAnchorSpec(target_gflops_per_tok=500.0, max_delta_pct=3.0)
        )


@pytest.mark.tier2
def test_f10_t2_02_multichoice_length_norm_and_tie_break(tmp_path: Path) -> None:
    """F10-T2-02: Multi-choice scoring handles identical-length candidates and `> seq_len` truncation."""
    mod = require_target_module(DOWNSTREAM_MOD, "M3")
    _, model = _save_tiny_w101_checkpoint(tmp_path / "q_mc.pt", seq_len=32)
    scored = mod.score_sequence_continuations(
        model,
        pairs=[
            ([1, 2, 3, 4], [5, 6]),
            ([1, 2, 3, 4], [5, 6]),
            ([1, 2, 3, 4], [7, 8, 9, 10] * 12),
        ],
        eval_cfg=mod.DownstreamEvalConfig(seq_len=32, batch_size=2, eval_vocab_chunk=64),
    )
    assert len(scored) == 3
    for nll_sum, cont_toks, exact_bool in scored:
        assert math.isfinite(float(nll_sum)) and cont_toks >= 1 and isinstance(exact_bool, bool)
    assert scored[0][:2] == scored[1][:2]
    assert scored[2][1] <= 31


@pytest.mark.tier2
def test_f10_t2_03_induction_mqar_vocab_boundary_tokens(tmp_path: Path) -> None:
    """F10-T2-03: `Induction/MQAR` handles boundary tokens (`TINY_BOS_TOKEN_ID`, `0`) without index error."""
    mod = require_target_module(DOWNSTREAM_MOD, "M3")
    _, model = _save_tiny_w101_checkpoint(tmp_path / "q_mqar.pt")
    res = mod.evaluate_induction_and_mqar(
        model,
        tok_spec=mod.TokenBatchEvalSpec(
            mqar_seq_len=32,
            mqar_pairs=(4,),
            induction_seq_lens=(16, 32),
            eval_batches=2,
            bos_token_id=TINY_BOS_TOKEN_ID,
        ),
        eval_cfg=mod.DownstreamEvalConfig(seq_len=32, batch_size=2, eval_vocab_chunk=64),
    )
    assert len(res["induction"]) == 2 and len(res["mqar"]) == 1
    for row in (*res["induction"], *res["mqar"]):
        assert 0.0 <= float(row["query_top1_acc"]) <= 1.0
        assert math.isfinite(float(row["query_ce"]))


@pytest.mark.tier2
def test_f10_t2_04_rare_repetition_zero_repeats_no_nan(tmp_path: Path) -> None:
    """F10-T2-04: Stream with `0` repeated tokens yields `empirical_rep_rate == 0.0` without `0/0` NaN."""
    _, c_m = _save_tiny_classical_checkpoint(tmp_path / "c_norep.pt")
    tokens = torch.arange(0, 65, dtype=torch.long) % (TINY_VALID_VOCAB_SIZE - 1)
    res = evaluate_compiled_leaderboard_validation(
        c_m, tokens, val_tokens_budget=64, batch_size=1, seq_len=32, valid_vocab_size=TINY_VALID_VOCAB_SIZE, chunk_tokens=32
    )
    assert res["empirical_rep_rate"] == 0.0
    assert res["rep_val_ce"] == 0.0


@pytest.mark.tier2
def test_f10_t2_05_corrupted_or_unrecognized_checkpoint_rejected(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """F10-T2-05: Unrecognized `cfg` keys or missing `model` weights fail cleanly in `load_ar_eval_model`."""
    _, env = isolated_w102_env
    require_target_script(DOWNSTREAM_SCRIPT, "M3")
    bogus_ckpt = tmp_path / "bogus_arch.pt"
    torch.save({"cfg": {"bogus_arch_key": 1}, "model": {"w": torch.zeros(1)}}, bogus_ckpt)
    proc_a = run_w102_cli(
        DOWNSTREAM_SCRIPT,
        ["--checkpoint", str(bogus_ckpt), "--cpu", "--no-triton"],
        env=env,
    )
    assert proc_a.returncode == 1
    assert "unrecognized arguments" not in proc_a.stderr.lower()
    assert "unrecognized checkpoint" in proc_a.stderr.lower()

    missing_sd_ckpt = tmp_path / "missing_sd.pt"
    torch.save({"cfg": {"logit_softcap": 15.0}}, missing_sd_ckpt)
    proc_b = run_w102_cli(
        DOWNSTREAM_SCRIPT,
        ["--classical-checkpoint", str(missing_sd_ckpt), "--cpu", "--no-triton"],
        env=env,
    )
    assert proc_b.returncode == 1
    assert "missing 'model'" in proc_b.stderr.lower()
