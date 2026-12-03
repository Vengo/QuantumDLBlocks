#!/usr/bin/env python3
"""CPU Unit Tests for Wave 102 `P4` Zero-Backward TTT Eval & `P7` Downstream AR + Iso-FLOP Suite."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import struct
import sys
import time

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
SCRIPTS_ROOT = REPO_ROOT / "scripts"
for p in (SRC_ROOT, SCRIPTS_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ast_signature_and_length_linter as ast_linter
import eval_downstream_ar as p7
import eval_wave102_test_time_and_downstream as p4
import verify_agent_compliance as compliance

from qdlblocks.benchmarks.qubit_ensemble_eval import evaluate_qubit_ensemble_shard0_validation
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy
from qdlblocks.layers.wave102_unbounded_factored_readout import (
    FactoredReadoutConfig,
    Wave102UnboundedFactoredReadout,
)
from qdlblocks.models.compiled_leaderboard_classical_gpt import (
    CompiledLeaderboardClassicalConfig,
    CompiledLeaderboardClassicalGPT,
    evaluate_compiled_leaderboard_validation,
)
from qdlblocks.models.wave101_colab_quantum_gpt import Wave101ColabQuantumConfig, Wave101ColabQuantumGPT
from qdlblocks.models.wave102_torchtpu_bench_helpers import Wave102TorchTPUConfig, Wave102TorchTPUWave101Model


def _build_tiny_w101(
    *,
    d_c: int = 32,
    num_layers: int = 4,
    window_size: int = 8,
    vocab_size: int = 128,
    valid_vocab: int = 120,
    bos_id: int = 119,
    max_seq_len: int = 128,
) -> Wave101ColabQuantumGPT:
    cfg = Wave101ColabQuantumConfig(
        complex_dim=d_c,
        num_layers=num_layers,
        num_heads=2,
        ve_num_phases=16,
        bipartite_mat_dim=4,
        beta_span=64.0,
        num_ve_banks=2,
        window_size=window_size,
        max_seq_len=max_seq_len,
        vocab_size=vocab_size,
        valid_vocab_size=valid_vocab,
        bos_token_id=bos_id,
        readout_chunk_tokens=32,
        bfloat16_weights=False,
        use_triton_attn=False,
        use_triton_ce=False,
    )
    model = Wave101ColabQuantumGPT(cfg)
    model.eval()
    model.prepare_eval_cache()
    return model


def _write_mock_fineweb_bin(path: Path, tokens: np.ndarray) -> Path:
    hdr = np.zeros((256,), dtype=np.int32)
    hdr[0] = 20240520
    hdr[1] = 1
    hdr[2] = int(tokens.size)
    with path.open("wb") as f:
        f.write(hdr.tobytes())
        f.write(tokens.astype(np.uint16).tobytes())
    return path


def test_p4_chunked_carry_vs_unchunked_full_forward_parity() -> None:
    torch.manual_seed(42)
    model = _build_tiny_w101(d_c=32, num_layers=4, window_size=8, vocab_size=128, valid_vocab=120, bos_id=119)
    bsz, t_full, t_chunk = 2, 64, 32
    idx = torch.randint(0, 118, (bsz, t_full), dtype=torch.long)
    idx[:, 14] = 119
    idx[:, 32] = 119

    with torch.no_grad():
        h_full = model.extract_readout_features(idx)
        state = p4.CarryEvalState()
        cfg = p4.CarryEvalConfig(
            seq_len=t_chunk, batch_size=bsz, eval_vocab_chunk_size=64,
            local_kv_carry=7, global_kv_carry=64, compact_wy_fp32_carry=True,
            use_carry=True, no_triton=True,
        )
        h_c0 = p4.forward_trunk_with_carry(model, idx[:, :t_chunk], state, cfg)
        h_c1 = p4.forward_trunk_with_carry(model, idx[:, t_chunk:], state, cfg)
        h_chunked = torch.cat((h_c0, h_c1), dim=1)

    max_diff = float((h_full - h_chunked).abs().max().item())
    assert max_diff < 1e-4, f"Chunked carry mismatch vs unchunked: {max_diff}"


def test_p4_strict_causality_and_bos_reset_across_chunks() -> None:
    torch.manual_seed(7)
    model = _build_tiny_w101(d_c=32, num_layers=4, window_size=8, vocab_size=128, valid_vocab=120, bos_id=119)
    cfg = p4.CarryEvalConfig(
        seq_len=32, batch_size=1, eval_vocab_chunk_size=64,
        local_kv_carry=7, global_kv_carry=32, compact_wy_fp32_carry=True,
        use_carry=True, no_triton=True,
    )

    idx_a = torch.randint(0, 118, (1, 64), dtype=torch.long)
    idx_b = idx_a.clone()
    idx_b[:, 35:] = torch.randint(0, 118, (1, 29), dtype=torch.long)
    with torch.no_grad():
        sa, sb = p4.CarryEvalState(), p4.CarryEvalState()
        ha0 = p4.forward_trunk_with_carry(model, idx_a[:, :32], sa, cfg)
        ha1 = p4.forward_trunk_with_carry(model, idx_a[:, 32:], sa, cfg)
        hb0 = p4.forward_trunk_with_carry(model, idx_b[:, :32], sb, cfg)
        hb1 = p4.forward_trunk_with_carry(model, idx_b[:, 32:], sb, cfg)
    assert float((ha0 - hb0).abs().max().item()) == 0.0
    assert float((ha1[:, :3] - hb1[:, :3]).abs().max().item()) == 0.0

    # <BOS> isolation across chunk boundary (at t=32 and at t=31)
    suffix = torch.randint(0, 118, (1, 31), dtype=torch.long)
    for bos_at_end in (False, True):
        rand_a = torch.randint(0, 118, (1, 32), dtype=torch.long)
        rand_b = torch.randint(0, 118, (1, 32), dtype=torch.long)
        if bos_at_end:
            rand_a[:, -1] = 119
            rand_b[:, -1] = 119
            seq_a = torch.cat((rand_a, suffix[:, :1], suffix), dim=1)
            seq_b = torch.cat((rand_b, suffix[:, :1], suffix), dim=1)
        else:
            bos = torch.full((1, 1), 119, dtype=torch.long)
            seq_a = torch.cat((rand_a, bos, suffix), dim=1)
            seq_b = torch.cat((rand_b, bos, suffix), dim=1)
        with torch.no_grad():
            s1, s2 = p4.CarryEvalState(), p4.CarryEvalState()
            _ = p4.forward_trunk_with_carry(model, seq_a[:, :32], s1, cfg)
            out_a = p4.forward_trunk_with_carry(model, seq_a[:, 32:], s1, cfg)
            _ = p4.forward_trunk_with_carry(model, seq_b[:, :32], s2, cfg)
            out_b = p4.forward_trunk_with_carry(model, seq_b[:, 32:], s2, cfg)
        diff = float((out_a - out_b).abs().max().item())
        assert diff < 1e-5, f"<BOS> reset leakage (bos_at_end={bos_at_end}): diff={diff}"


def test_p4_rope_extension_beyond_max_seq_len() -> None:
    model = _build_tiny_w101(max_seq_len=32)
    rope = model.inner.rope
    cos_ext, sin_ext = p4._get_rope_cos_sin_unbounded(
        rope, seq_t=16, rope_offset=2048, dtype=torch.float32, device=torch.device("cpu")
    )
    assert cos_ext.shape == (1, 1, 16, rope.head_dim)
    norm_sq = cos_ext.square() + sin_ext.square()
    assert float((norm_sq - 1.0).abs().max().item()) < 1e-6
    assert float((cos_ext[:, :, 0, : rope.head_dim // 2] - cos_ext[:, :, 1, : rope.head_dim // 2]).abs().max()) > 1e-4


def test_p4_zero_backward_and_speedrun_spy_legality(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(11)
    model = _build_tiny_w101()
    ckpt_path = tmp_path / "tiny_w101.pt"
    torch.save({"model": model.state_dict(), "cfg": model.cfg.__dict__}, ckpt_path)
    arr = np.random.default_rng(11).integers(0, 118, size=512, dtype=np.uint16)
    bin_path = _write_mock_fineweb_bin(tmp_path / "mock_val.bin", arr)

    def _forbid_backward(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("backward() must never be called during P4 evaluation")

    monkeypatch.setattr(torch.Tensor, "backward", _forbid_backward)
    cli_cfg = p4.P4EvalCLIConfig(
        checkpoint=ckpt_path,
        val_path=bin_path,
        modes=("baseline", "carry_only", "cal_only", "carry_plus_cal"),
        carry_cfg=p4.CarryEvalConfig(seq_len=32, batch_size=2, eval_vocab_chunk_size=64, local_kv_carry=7, global_kv_carry=16, no_triton=True),
        cal_cfg=p4.ScalarCalConfig(
            dev_start_idx=256, dev_tokens=128, official_test_end_idx=256,
            beta_mult_grid=(0.95, 1.0, 1.05), lo_bias_delta_grid=(-0.2, 0.0, 0.2), refine_steps=3,
        ),
        run_spec=p4.Shard0EvalRunSpec(max_tokens=256, evaluate_rep64k=False, verify_zero_peek=True),
        json_out=tmp_path / "p4_out.json",
    )
    report = p4.run_p4_evaluation(cli_cfg)
    assert report["zero_backward_verified"] is True
    assert report["training_shard_read_violations"] == []
    assert set(report["official_10m"].keys()) == {"baseline", "carry_only", "cal_only", "carry_plus_cal"}
    assert (tmp_path / "p4_out.json").is_file()


def test_p4_disjoint_dev_split_enforcement_and_scalar_cal_parity() -> None:
    torch.manual_seed(19)
    model = _build_tiny_w101()
    tokens = torch.randint(0, 118, (256,), dtype=torch.long)

    bad_cfg = p4.ScalarCalConfig(dev_start_idx=10_485_760, dev_tokens=64, official_test_end_idx=10_485_761)
    with pytest.raises(ValueError, match="Disjoint dev split violation"):
        p4.calibrate_scalars_disjoint_dev(
            model, tokens, bad_cfg, p4.CarryEvalConfig(seq_len=32, batch_size=2, no_triton=True)
        )

    x_b = tokens[:64].view(2, 32)
    y_b = tokens[1:65].view(2, 32)
    with torch.no_grad():
        h_read = model.extract_readout_features(x_b)
        ref_nll, ref_ok, ref_cnt = model.eval_chunked_logits_loss_top1(h_read, y_b, eval_chunk_size=32)
        got_nll, got_ok, got_cnt = p4.eval_readout_with_scalars(
            model.readout, h_read, y_b, cal_shifts=(1.0, 0.0), eval_vocab_chunk_size=32
        )
    assert ref_cnt == got_cnt
    assert abs(ref_nll - got_nll) < 1e-5
    assert abs(ref_ok - got_ok) < 1e-5

    # Verify GEMM-hoisted grid matches brute-force eval_readout_with_scalars
    shifts = [(0.9, -0.3), (1.0, 0.0), (1.15, 0.4)]
    _, _, score_map = p4._sweep_hoisted_grid_on_batches(model.readout, [(h_read, y_b)], shifts, eval_vocab_chunk=32)
    for sh in shifts:
        bf_nll, _, bf_cnt = p4.eval_readout_with_scalars(model.readout, h_read, y_b, cal_shifts=sh, eval_vocab_chunk_size=32)
        assert abs(score_map[sh] - (bf_nll / float(bf_cnt))) < 1e-5


def test_p7_unified_per_token_nll_matches_official_readout() -> None:
    torch.manual_seed(23)
    q_model = _build_tiny_w101(d_c=64, num_layers=4, window_size=8, vocab_size=256, valid_vocab=250, bos_id=249)
    tokens_q = torch.randint(0, 249, (257,), dtype=torch.long)
    x_q = tokens_q[:256].view(4, 64)
    y_q = tokens_q[1:257].view(4, 64)
    nll_bt, hit_bt = p7.compute_batch_per_token_nll_and_top1(q_model, x_q, y_q, eval_vocab_chunk=64)
    off_q = evaluate_qubit_ensemble_shard0_validation(
        q_model, val_tokens=tokens_q, max_eval_tokens=256, batch_size=4, seq_len=64, eval_vocab_chunk_size=64
    )
    assert abs(float(nll_bt.mean().item()) - float(off_q["val_ce"])) < 1e-5
    assert abs(100.0 * float(hit_bt.float().mean().item()) - float(off_q["top1_acc"])) < 1e-3

    c_cfg = CompiledLeaderboardClassicalConfig(
        num_layers=2, embed_dim=64, num_heads=2, hidden_dim=256,
        vocab_size=256, num_value_embeddings=0, skip_attn_layers=(),
        use_flex_doc_swc=False, bfloat16_weights=False,
    )
    c_model = CompiledLeaderboardClassicalGPT(c_cfg)
    c_model.eval()
    nll_c, hit_c = p7.compute_batch_per_token_nll_and_top1(c_model, x_q, y_q, eval_vocab_chunk=64)
    off_c = evaluate_compiled_leaderboard_validation(
        c_model, val_tokens=tokens_q, val_tokens_budget=256, batch_size=4, seq_len=64,
        valid_vocab_size=256, chunk_tokens=64,
    )
    assert abs(float(nll_c.mean().item()) - float(off_c["val_ce"])) < 1e-5
    assert abs(100.0 * float(hit_c.float().mean().item()) - float(off_c["top1_acc"])) < 1e-3


def test_p7_zero_backward_and_parameter_immutability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(31)
    model = _build_tiny_w101(d_c=32, num_layers=2, window_size=8, vocab_size=128, valid_vocab=120, bos_id=119)
    model.train()
    snap = [p.detach().clone() for p in model.parameters()]

    def _forbid_backward(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("backward() must never be called during P7 evaluation")

    monkeypatch.setattr(torch.Tensor, "backward", _forbid_backward)
    arr = np.random.default_rng(31).integers(0, 118, size=512, dtype=np.uint16)
    bin_path = _write_mock_fineweb_bin(tmp_path / "val_mock.bin", arr)
    ev_cfg = p7.DownstreamEvalConfig(max_examples=4, seq_len=64, batch_size=2, eval_vocab_chunk=64, offline_fallback=True)
    tok_spec = p7.TokenBatchEvalSpec(
        val_path=bin_path, max_rare_tokens=256, zipf_source="bpe_rank_zipf",
        mqar_seq_len=64, mqar_pairs=(4,), induction_seq_lens=(32,), eval_batches=2, bos_token_id=119,
    )
    report = p7.run_downstream_suite(model, {"op_purity_exempt": False}, ev_cfg, tok_spec)
    assert report["zero_backward_verified"] is True
    assert model.training is True
    for p_before, p_after in zip(snap, model.parameters(), strict=True):
        assert torch.equal(p_before, p_after)


def test_p7_zero_data_peek_and_disjoint_zipf_source(tmp_path: Path) -> None:
    torch.manual_seed(37)
    model = _build_tiny_w101(d_c=32, num_layers=2, window_size=8, vocab_size=128, valid_vocab=120, bos_id=119)
    arr = np.random.default_rng(37).integers(0, 118, size=513, dtype=np.uint16)
    bin_path = _write_mock_fineweb_bin(tmp_path / "fineweb_val_000000.bin", arr)
    ev_cfg = p7.DownstreamEvalConfig(max_examples=2, seq_len=64, batch_size=2, eval_vocab_chunk=64, offline_fallback=True)
    tok_spec = p7.TokenBatchEvalSpec(
        val_path=bin_path, max_rare_tokens=256, zipf_source="bpe_rank_zipf",
        mqar_seq_len=64, mqar_pairs=(4,), induction_seq_lens=(32,), eval_batches=1, bos_token_id=119,
    )
    spy = _TrainingShardReadSpy()
    with spy:
        report = p7.run_downstream_suite(model, {"op_purity_exempt": False}, ev_cfg, tok_spec)
    assert spy.violations == []
    zipf_info = report["rare_rep_and_zipf"]["zipf_deciles"]
    assert zipf_info["zipf_source_method"] == "bpe_rank_zipf"
    assert sum(d["token_count"] for d in zipf_info["deciles"]) == report["rare_rep_and_zipf"]["eval_tokens"]


def test_p7_downstream_6_metrics_offline_and_local_jsonl(tmp_path: Path) -> None:
    torch.manual_seed(41)
    model = _build_tiny_w101(d_c=32, num_layers=2, window_size=8, vocab_size=128, valid_vocab=120, bos_id=119)
    (tmp_path / "lambada.jsonl").write_text(json.dumps({"text": "The dog ran into the yard"}) + "\n", encoding="utf-8")
    (tmp_path / "hellaswag.jsonl").write_text(
        json.dumps({"ctx": "He picks up a book and", "endings": ["reads it.", "eats rocks.", "flies away.", "melts."], "label": 0}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "piqa.jsonl").write_text(
        json.dumps({"goal": "Boil water", "sol1": "Heat it on a stove.", "sol2": "Freeze it.", "label": 0}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "arc_easy.jsonl").write_text(
        json.dumps({"question": "Color of sky?", "choices": {"text": ["Blue", "Green", "Red", "Black"], "label": ["A", "B", "C", "D"]}, "answerKey": "A"}) + "\n",
        encoding="utf-8",
    )

    arr = np.random.default_rng(41).integers(0, 118, size=513, dtype=np.uint16)
    bin_path = _write_mock_fineweb_bin(tmp_path / "val.bin", arr)
    ev_cfg = p7.DownstreamEvalConfig(
        max_examples=4, seq_len=64, batch_size=2, eval_vocab_chunk=64,
        dataset_dir=tmp_path, offline_fallback=False,
    )
    tok_spec = p7.TokenBatchEvalSpec(
        val_path=bin_path, max_rare_tokens=256, zipf_source="bpe_rank_zipf",
        mqar_seq_len=64, mqar_pairs=(4,), induction_seq_lens=(32,), eval_batches=1, bos_token_id=119,
    )
    report = p7.run_downstream_suite(model, {"op_purity_exempt": False}, ev_cfg, tok_spec)
    for task in ("lambada", "hellaswag", "piqa", "arc_easy"):
        assert report[task]["dataset_source"] == "local_jsonl"
    for mc in ("hellaswag", "piqa", "arc_easy"):
        assert 0.0 <= report[mc]["acc"] <= 1.0
        assert 0.0 <= report[mc]["acc_norm"] <= 1.0
    assert report["induction_mqar"]["induction"][0]["seq_len"] == 32
    assert report["induction_mqar"]["mqar"][0]["num_pairs"] == 4


def test_p7_isoflop_classical_anchor_within_3pct() -> None:
    cfg_w101, info_w101 = p7.select_isoflop_classical_config("iso_w101", ve_banks=0)
    assert abs(float(info_w101["delta_pct"])) <= 3.0
    assert info_w101["op_purity_exempt"] is True
    assert cfg_w101.num_layers == 16 and cfg_w101.embed_dim == 1536

    cfg_w102, info_w102 = p7.select_isoflop_classical_config("iso_w102_factored", ve_banks=0)
    assert abs(float(info_w102["delta_pct"])) <= 3.0
    assert cfg_w102.num_layers == 24 and cfg_w102.embed_dim == 1152

    tiny_cfg = CompiledLeaderboardClassicalConfig(
        num_layers=2, embed_dim=64, num_heads=2, hidden_dim=256,
        vocab_size=256, num_value_embeddings=0, skip_attn_layers=(),
        use_flex_doc_swc=False, bfloat16_weights=False,
    )
    ana = p7.compute_classical_analytical_flops_per_tok(tiny_cfg, seq_len=64)
    meas = p7.measure_classical_flops_per_tok(tiny_cfg, seq_len=64, device=torch.device("cpu"))
    assert meas > 0.0 and ana > 0.0
    assert abs(meas - ana) / ana <= 0.03

    for cfg_x, info_x in ((cfg_w101, info_w101), (cfg_w102, info_w102)):
        ana_x = p7.compute_classical_analytical_flops_per_tok(cfg_x, seq_len=1024)
        meas_x = p7.measure_classical_flops_per_tok(cfg_x, seq_len=1024, device=torch.device("meta"))
        tgt_x = float(info_x["target_gflops_per_tok"]) * 1.0e9
        assert abs(meas_x - ana_x) / ana_x <= 0.03
        assert abs(meas_x - tgt_x) / tgt_x <= 0.03


@dataclass(frozen=True)
class _MockSubAttnCfg:
    window_size: int = 8


@dataclass(frozen=True)
class _MockSubReadoutCfg:
    vocab_size: int = 240
    vocab_pad: int = 256


@dataclass(frozen=True)
class _MockNestedModelCfg:
    d_c: int = 64
    attn_cfg: _MockSubAttnCfg = _MockSubAttnCfg()
    readout_cfg: _MockSubReadoutCfg = _MockSubReadoutCfg()


def test_p7_small_vocab_classical_and_nested_dataclass_cfg_inference(tmp_path: Path) -> None:
    c_cfg = CompiledLeaderboardClassicalConfig(
        num_layers=2, embed_dim=64, num_heads=2, hidden_dim=256,
        vocab_size=256, num_value_embeddings=0, skip_attn_layers=(),
        use_flex_doc_swc=False, bfloat16_weights=False,
    )
    c_model = CompiledLeaderboardClassicalGPT(c_cfg).eval()
    assert p7._infer_valid_vocab_size(c_model) == 256
    assert p4._infer_valid_vocab_size(c_model) == 256

    arr = np.random.default_rng(77).integers(0, 250, size=513, dtype=np.uint16)
    bin_path = _write_mock_fineweb_bin(tmp_path / "val_256.bin", arr)
    ev_cfg = p7.DownstreamEvalConfig(max_examples=2, seq_len=64, batch_size=2, eval_vocab_chunk=64, offline_fallback=True)
    tok_spec = p7.TokenBatchEvalSpec(
        val_path=bin_path, max_rare_tokens=128, zipf_source="bpe_rank_zipf",
        mqar_seq_len=64, mqar_pairs=(4,), induction_seq_lens=(32,), eval_batches=1, bos_token_id=255,
    )
    report = p7.run_downstream_suite(c_model, {"op_purity_exempt": True}, ev_cfg, tok_spec)
    assert report["zero_backward_verified"] is True

    raw_dict = asdict(_MockNestedModelCfg())
    rebuilt_p7 = p7._filter_dataclass_cfg(_MockNestedModelCfg, raw_dict, torch.device("cpu"), True)
    rebuilt_p4 = p4._filter_dataclass_cfg(_MockNestedModelCfg, raw_dict, torch.device("cpu"), True)
    assert isinstance(rebuilt_p7.attn_cfg, _MockSubAttnCfg) and isinstance(rebuilt_p7.readout_cfg, _MockSubReadoutCfg)
    assert isinstance(rebuilt_p4.attn_cfg, _MockSubAttnCfg) and isinstance(rebuilt_p4.readout_cfg, _MockSubReadoutCfg)

    class _MockM4Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = rebuilt_p7

    assert p7._infer_valid_vocab_size(_MockM4Model()) == 240

    empty_ckpt = tmp_path / "empty_sd.pt"
    torch.save({"model": {}, "cfg": asdict(c_cfg)}, empty_ckpt)
    with pytest.raises(RuntimeError):
        p7.load_ar_eval_model(empty_ckpt, torch.device("cpu"), no_triton=True)

    _, _, c_meta = p7.load_ar_eval_model("", torch.device("cpu"), klass_cfg=c_cfg, no_triton=True)
    assert c_meta["disable_triton"] is True


@pytest.mark.parametrize("enable_int8_ste", [False, True])
def test_p4_and_p7_wave102_unbounded_factored_readout_parity(enable_int8_ste: bool) -> None:
    torch.manual_seed(101 + int(enable_int8_ste))
    ro_cfg = FactoredReadoutConfig(
        d_model_ri=64, proj_dim=16, vocab_size=240, vocab_pad=256, chunk_tokens=16, enable_int8_ste=enable_int8_ste
    )
    ro = Wave102UnboundedFactoredReadout(ro_cfg).eval()
    with torch.no_grad():
        ro.b_raw.fill_(0.7)
        ro.lo_bias.fill_(-0.3)

    class _Wrapper(torch.nn.Module):
        def __init__(self, r: Wave102UnboundedFactoredReadout) -> None:
            super().__init__()
            self.readout = r

    wrap = _Wrapper(ro)
    assert p4._infer_valid_vocab_size(wrap) == 240
    assert p7._infer_valid_vocab_size(wrap) == 240

    h = torch.randn((2, 16, 64), dtype=torch.float32)
    y = torch.randint(0, 240, (2, 16), dtype=torch.long)
    y[0, 3] = -100
    with torch.no_grad():
        ref_loss = float(ro.forward_loss(h, y, eval_mode=True).item())
        p4_nll, p4_ok, p4_cnt = p4.eval_readout_with_scalars(ro, h, y, cal_shifts=(1.0, 0.0), eval_vocab_chunk_size=16)
        p7_nll_bt, p7_hit_bt = p7._extract_wave102_factored_nll_top1(ro, h, y, v_eff=240, eval_vocab_chunk=16)
        _, _, score_map = p4._sweep_hoisted_grid_on_batches(ro, [(h, y)], [(1.0, 0.0), (1.1, 0.25)], eval_vocab_chunk=16)
        p4_sh_nll, _, p4_sh_cnt = p4.eval_readout_with_scalars(ro, h, y, cal_shifts=(1.1, 0.25), eval_vocab_chunk_size=16)

    assert p4_cnt == 31
    assert abs((p4_nll / float(p4_cnt)) - ref_loss) < 1e-5
    assert abs(float(p7_nll_bt[y >= 0].mean().item()) - ref_loss) < 1e-5
    assert float(p7_hit_bt[y >= 0].sum().item()) == p4_ok
    assert abs(score_map[(1.1, 0.25)] - (p4_sh_nll / float(p4_sh_cnt))) < 1e-5


def test_p4_and_p7_torchtpu_w101_checkpoint_dispatch(tmp_path: Path) -> None:
    torch.manual_seed(109)
    tpu_cfg = Wave102TorchTPUConfig(
        complex_dim=32, num_layers=4, num_heads=2, ve_num_phases=16, bipartite_mat_dim=4,
        beta_span=64.0, num_ve_banks=2, window_size=8, max_seq_len=64, vocab_size=128,
        valid_vocab_size=120, bos_token_id=119, attn_q_chunk_size=16, readout_chunk_tokens=32,
        bfloat16_weights=False,
    )
    tpu_m = Wave102TorchTPUWave101Model(tpu_cfg).eval()
    ckpt_path = tmp_path / "tiny_tpu_w101.pt"
    torch.save({"model": tpu_m.state_dict(), "cfg": asdict(tpu_cfg)}, ckpt_path)
    arr = np.random.default_rng(109).integers(0, 118, size=512, dtype=np.uint16)
    bin_path = _write_mock_fineweb_bin(tmp_path / "tpu_val.bin", arr)

    cli_cfg = p4.P4EvalCLIConfig(
        checkpoint=ckpt_path,
        val_path=bin_path,
        modes=("baseline", "carry_only"),
        carry_cfg=p4.CarryEvalConfig(seq_len=32, batch_size=2, eval_vocab_chunk_size=32, local_kv_carry=7, global_kv_carry=16, no_triton=True),
        cal_cfg=p4.ScalarCalConfig(dev_start_idx=256, dev_tokens=64, official_test_end_idx=256),
        run_spec=p4.Shard0EvalRunSpec(max_tokens=128, evaluate_rep64k=False, verify_zero_peek=True),
    )
    p4_rep = p4.run_p4_evaluation(cli_cfg)
    assert p4_rep["arch"] == "wave102_torchtpu_w101"
    assert p4_rep["zero_backward_verified"] is True
    assert set(p4_rep["official_10m"].keys()) == {"baseline", "carry_only"}

    loaded_m, arch, _ = p7.load_ar_eval_model(ckpt_path, torch.device("cpu"), no_triton=True)
    assert arch == "wave102_torchtpu_w101"
    x_b = torch.randint(0, 118, (2, 32), dtype=torch.long)
    y_b = torch.randint(0, 118, (2, 32), dtype=torch.long)
    with torch.no_grad():
        nll_bt, hit_bt = p7.compute_batch_per_token_nll_and_top1(loaded_m, x_b, y_b, eval_vocab_chunk=32)
        ref_nll, ref_ok, ref_cnt = loaded_m.readout.eval_chunked_logits_loss_top1(loaded_m.forward_features(x_b), y_b, eval_chunk_size=32)
    assert abs(float(nll_bt.mean().item()) - (ref_nll / float(ref_cnt))) < 1e-5
    assert abs(float(nll_bt.double().sum().item()) - ref_nll) < 5e-5
    assert abs(float(hit_bt.sum().item()) - ref_ok) == 0.0 and ref_cnt == 64


def test_p4_disjoint_dev_tail_boundary_and_rep64k_only_flag() -> None:
    torch.manual_seed(113)
    model = _build_tiny_w101(d_c=32, num_layers=2, window_size=8, vocab_size=128, valid_vocab=120, bos_id=119)
    tokens = torch.zeros(10_487_500, dtype=torch.long)
    carry_cfg = p4.CarryEvalConfig(seq_len=16, batch_size=2, eval_vocab_chunk_size=32, no_triton=True)
    tail_cfg = p4.ScalarCalConfig(
        dev_start_idx=10_487_495, dev_tokens=64, official_test_end_idx=10_485_761,
        beta_mult_grid=(1.0,), lo_bias_delta_grid=(0.0,), refine_steps=3,
    )
    cal = p4.calibrate_scalars_disjoint_dev(model, tokens, tail_cfg, carry_cfg)
    assert cal["dev_tokens"] == 4 and cal["dev_end_idx"] == 10_487_499

    oob_cfg = p4.ScalarCalConfig(dev_start_idx=10_487_499, dev_tokens=64, official_test_end_idx=10_485_761)
    with pytest.raises(ValueError, match="Insufficient tokens"):
        p4.calibrate_scalars_disjoint_dev(model, tokens, oob_cfg, carry_cfg)

    parsed = p4.parse_cli_args(["--checkpoint", "dummy.pt", "--rep64k-only"])
    assert parsed.run_spec.max_tokens == 0 and parsed.run_spec.evaluate_rep64k is True


def test_p7_offline_hf_does_not_hang_or_hit_network() -> None:
    t0 = time.perf_counter()
    rows, src = p7.load_benchmark_examples(
        "lambada", p7.DownstreamEvalConfig(max_examples=4, allow_download=False, offline_fallback=True)
    )
    elapsed = time.perf_counter() - t0
    assert src in ("hf_cache", "offline_fallback")
    assert len(rows) > 0
    assert elapsed < 2.0, f"Offline loader took {elapsed:.2f}s (possible network hang)"


def test_p7_ast_strict_and_compliance_gate() -> None:
    files = (
        "scripts/eval_wave102_test_time_and_downstream.py",
        "scripts/eval_downstream_ar.py",
        "tests/test_wave102_eval_ttt_downstream_unit.py",
    )
    l_cfg = ast_linter.LinterConfig(paths=files, strict=True)
    for f in files:
        row = ast_linter.audit_python_file(f, l_cfg)
        assert row["passed"] is True, f"AST lint violations in {f}: {row['violations']}"

    comp_cfg = compliance.ComplianceConfig(
        files=files,
        frozen_baseline=REPO_ROOT / ".cache" / "frozen_legacy_hashes.json",
        skip_runtime_g4=True,
    )
    g1 = compliance.evaluate_gate_g1(comp_cfg)
    g2 = compliance.evaluate_gate_g2(comp_cfg)
    g3 = compliance.evaluate_gate_g3(comp_cfg)
    g4 = compliance.evaluate_gate_g4(comp_cfg)
    for gate in (g1, g2, g3, g4):
        assert gate.passed is True, f"Gate {gate.gate_id} failed: {gate.violations}"
