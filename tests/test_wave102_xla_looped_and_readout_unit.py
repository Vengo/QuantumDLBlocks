"""Unit tests for Wave 102 Milestone M4 (`Wave102XLAAndLoopedQuantumGPT`, `P5`, `P6`, `P9`, `P11`, `P12`).

Executes strictly on CPU (`0` skipped tests, `0` `.cache/` mutations, `0` port `8765` calls).
Covers:
1. All 4 topologies (`unlooped_8l`, `looped_k3`, `looped_k5`, `unlooped_12l`) x `{dense_4x, tebd_8x}`.
2. `Wave102ModelConfig.__post_init__` nested dict `asdict` coercion, `max_seq_len`, & `tebd_8x` guards.
3. `P12` bipartite guard (`1x32x32` at `d_c=1024`, `bipartite_mat_dim=64` rejection, zero projections).
4. `StrictQuantumDispatchMode`, `INT8_DELTA == 0.0`, `FlopCounterMode`, & `eval_chunked_logits_loss_top1`.
5. `P6` progressive 3-bucket transitions (`<0.25`, `[0.25, 0.75)`, `>=0.75`) & `aot_eager` fullgraph compile.
6. Zero-data-peek Step-0 legality + tiny `run_wave102_tpu_and_gpu_scaling.py` smoke run + `P11` gate.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.benchmarks.experiment_logger import parse_experiment_intent_block  # noqa: E402
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.kernels.tpu_pallas_born_attn import TpuBornAttnConfig  # noqa: E402
from qdlblocks.layers.qubit_phase_lift import Int8EquatorialPhaseTable  # noqa: E402
from qdlblocks.layers.wave96_quantum_blocks import Wave96BipartiteMatrixEntangler  # noqa: E402
from qdlblocks.layers.wave102_unbounded_factored_readout import FactoredReadoutConfig  # noqa: E402
from qdlblocks.models import (  # noqa: E402
    Wave102LoopedQuantumGPT,
    Wave102ModelConfig,
    Wave102XLAAndLoopedQuantumGPT,
)
from qdlblocks.models.wave102_xla_and_looped_quantum_gpt import (  # noqa: E402
    _resolve_wave102_bipartite_layout,
    compliance_g4_probe,
)
from qdlblocks.optim.wave102_xla_optimizers import (  # noqa: E402
    Wave102OptimConfig,
    build_wave102_xla_optimizers,
    partition_wave102_parameters,
)
from scripts.bench_wave102_pallas_mfu import parse_args as parse_mfu_bench_args  # noqa: E402
from scripts.run_wave102_tpu_and_gpu_scaling import (  # noqa: E402
    P11_MIN_AR_CE_GATE,
    _make_bucket_step_fn,
    _step_optimizers_in_graph_with_lr_mult_,
    build_arg_parser as build_scaling_arg_parser,
    compute_algebraic_born_p11_loss,
    compute_wsd_lr_multiplier,
    parse_progressive_buckets,
    resolve_progressive_bucket,
    run_training,
    validate_progressive_buckets,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
UNIT_DC: int = 64
UNIT_HEADS: int = 4
UNIT_VOCAB_SIZE: int = 240
UNIT_VOCAB_PAD: int = 256
UNIT_BOS_ID: int = 239
UNIT_PROJ_DIM: int = 32
UNIT_CHUNK: int = 16
UNIT_FINEWEB_MAGIC: int = 20240520
UNIT_HEADER_INTS: int = 256


def _make_cfg(
    topology_mode: str = "unlooped_8l",
    mlp_mode: str = "dense_4x",
    window_size: int = 16,
    max_seq_len: int = 128,
    enable_int8_ste: bool = False,
    d_c: int = UNIT_DC,
    n_heads: int = UNIT_HEADS,
) -> Wave102ModelConfig:
    return Wave102ModelConfig(
        d_c=d_c,
        n_heads=n_heads,
        topology_mode=topology_mode,
        mlp_mode=mlp_mode,
        attn_cfg=TpuBornAttnConfig(window_size=window_size, block_q=16, block_k=16, use_pallas=False),
        readout_cfg=FactoredReadoutConfig(
            d_model_ri=2 * d_c,
            proj_dim=min(UNIT_PROJ_DIM, d_c),
            vocab_size=UNIT_VOCAB_SIZE,
            vocab_pad=UNIT_VOCAB_PAD,
            chunk_tokens=UNIT_CHUNK,
            enable_int8_ste=enable_int8_ste,
        ),
        ve_num_phases=min(16, d_c),
        max_seq_len=max_seq_len,
        bfloat16_weights=False,
    )


def _make_tokens(batch: int = 2, seq_len: int = 32, seed: int = 1337) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, UNIT_VOCAB_SIZE - 2, (batch, seq_len), generator=gen, dtype=torch.long)
    tgt = torch.randint(0, UNIT_VOCAB_SIZE - 2, (batch, seq_len), generator=gen, dtype=torch.long)
    idx[:, 0] = UNIT_BOS_ID
    if seq_len >= 16:
        idx[:, 16::16] = UNIT_BOS_ID
    return idx, tgt


def _write_synth_shard(path: Path, num_tokens: int = 1024, seed: int = 11) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = np.zeros(UNIT_HEADER_INTS, dtype=np.int32)
    header[0] = UNIT_FINEWEB_MAGIC
    header[1] = 1
    header[2] = int(num_tokens)
    rng = np.random.default_rng(seed)
    toks = rng.integers(0, UNIT_VOCAB_SIZE - 2, size=num_tokens, dtype=np.uint16)
    toks[::32] = np.uint16(UNIT_BOS_ID)
    with path.open("wb") as fh:
        fh.write(header.tobytes())
        fh.write(toks.tobytes())
    return path


def test_topologies_and_mlp_modes_forward_backward_and_param_ratios() -> None:
    """All 4 topologies x `{dense_4x, tebd_8x}` run finite BF16 fwd+bwd with expected parameter ratios."""
    torch.manual_seed(7)
    assert Wave102LoopedQuantumGPT is Wave102XLAAndLoopedQuantumGPT

    m_8l = Wave102XLAAndLoopedQuantumGPT(_make_cfg("unlooped_8l", "dense_4x"))
    m_k3 = Wave102XLAAndLoopedQuantumGPT(_make_cfg("looped_k3", "dense_4x"))
    m_k5 = Wave102XLAAndLoopedQuantumGPT(_make_cfg("looped_k5", "dense_4x"))
    m_12l = Wave102XLAAndLoopedQuantumGPT(_make_cfg("unlooped_12l", "dense_4x"))

    p_8l = sum(p.numel() for p in m_8l.parameters())
    p_k3 = sum(p.numel() for p in m_k3.parameters())
    p_k5 = sum(p.numel() for p in m_k5.parameters())
    p_12l = sum(p.numel() for p in m_12l.parameters())

    assert p_k3 / float(p_8l) <= 0.75
    assert abs(p_k5 - p_k3) <= 2048
    assert p_12l > p_8l
    assert not hasattr(m_8l, "core_blocks") and not hasattr(m_12l, "core_blocks")
    assert hasattr(m_k3, "core_blocks") and len(m_8l.window_schedule) == 8 and len(m_12l.window_schedule) == 12
    assert m_8l.window_schedule[3] == 0 and m_8l.window_schedule[7] == 0
    assert m_12l.window_schedule[3] == 0 and m_12l.window_schedule[7] == 0 and m_12l.window_schedule[11] == 0

    idx, tgt = _make_tokens(batch=1, seq_len=16)
    for topo in ("unlooped_8l", "looped_k3", "looped_k5", "unlooped_12l"):
        for mlp in ("dense_4x", "tebd_8x"):
            m = Wave102XLAAndLoopedQuantumGPT(_make_cfg(topo, mlp))
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                feats = m.extract_readout_features(idx)
                loss = m.forward_loss(idx, tgt)
            loss.backward()
            assert torch.isfinite(loss.detach())
            rms = float(feats.detach().float().square().mean().sqrt())
            assert 0.05 <= rms <= 20.0
            for name, param in m.named_parameters():
                if param.requires_grad:
                    assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad at {name}"


def test_config_dict_coercion_and_validation_guards() -> None:
    """`Wave102ModelConfig.__post_init__` round-trips nested `asdict` dicts and enforces P12/TEBD/seq guards."""
    cfg = _make_cfg("looped_k3", "tebd_8x", max_seq_len=32)
    raw = asdict(cfg)
    assert isinstance(raw["attn_cfg"], dict) and isinstance(raw["readout_cfg"], dict)
    rebuilt = Wave102ModelConfig(**raw)
    assert isinstance(rebuilt.attn_cfg, TpuBornAttnConfig)
    assert isinstance(rebuilt.readout_cfg, FactoredReadoutConfig)
    assert rebuilt == cfg
    assert cfg.effective_bos_token_id == UNIT_BOS_ID

    with pytest.raises(TypeError):
        Wave102ModelConfig(d_c=1024, bipartite_mat_dim=64)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        Wave102ModelConfig(**{**raw, "topology_mode": "invalid_topo"})
    with pytest.raises(ValueError):
        Wave102ModelConfig(**{**raw, "mlp_mode": "invalid_mlp"})
    with pytest.raises(ValueError):
        _make_cfg("unlooped_8l", "tebd_8x")
        Wave102ModelConfig(
            d_c=66,
            n_heads=2,
            mlp_mode="tebd_8x",
            readout_cfg=FactoredReadoutConfig(d_model_ri=132, proj_dim=32, vocab_size=240, vocab_pad=256),
        )

    m = Wave102XLAAndLoopedQuantumGPT(cfg)
    idx_over, _ = _make_tokens(batch=1, seq_len=64)
    with pytest.raises(ValueError):
        m.forward_features(idx_over)


def test_p12_bipartite_layout_and_zero_projection_invariant() -> None:
    """`d_c=1024` resolves to `1x(32x32)` and all entanglers maintain `in_proj is None and out_proj is None`."""
    assert _resolve_wave102_bipartite_layout(1024) == (32, 1)
    assert _resolve_wave102_bipartite_layout(64) == (8, 1)
    m = Wave102XLAAndLoopedQuantumGPT(_make_cfg("unlooped_8l", "dense_4x"))
    ents = [sub for sub in m.modules() if isinstance(sub, Wave96BipartiteMatrixEntangler)]
    assert len(ents) == 8
    for ent in ents:
        assert ent.in_proj is None and ent.out_proj is None


def test_strict_purity_int8_parity_flops_and_eval_chunked_match() -> None:
    """Verify `StrictQuantumDispatchMode`, `INT8_DELTA == 0.0`, `FlopCounterMode`, and chunked eval parity."""
    m = Wave102XLAAndLoopedQuantumGPT(_make_cfg("looped_k3", "tebd_8x", enable_int8_ste=True))
    idx, tgt = _make_tokens(batch=2, seq_len=16)

    with StrictQuantumDispatchMode() as guard:
        loss = m.forward_loss(idx, tgt)
        loss.backward()
    assert guard.forbidden_hits() == {}
    assert guard.complex_alloc_ops == []

    probe_loss = compliance_g4_probe()
    assert torch.isfinite(probe_loss.detach())

    m.eval()
    with torch.no_grad():
        tables = [sub for sub in m.modules() if isinstance(sub, Int8EquatorialPhaseTable)]
        assert len(tables) >= 2
        for tbl in tables:
            q = tbl.export_int8()
            before_tbl = tbl(idx).clone()
            tbl.load_int8_(q)
            assert float((before_tbl - tbl(idx)).abs().max()) == 0.0

        h_before = m.extract_readout_features(idx)
        exported = m.export_int8_phases()
        m.read_in.phase_table.phase_fp32.add_(0.4)
        assert m.loop_phase is not None
        m.loop_phase.phase_fp32.sub_(0.3)
        m.load_int8_phases_(exported)
        h_after = m.extract_readout_features(idx)
        assert float((h_before - h_after).abs().max()) == 0.0

        nll_sum, hits, cnt = m.eval_chunked_logits_loss_top1(h_before, tgt, eval_chunk_size=16)
        loss_eval = m.readout.forward_loss(h_before, tgt, eval_mode=True)
        assert cnt == idx.numel()
        assert 0.0 <= hits <= float(cnt)
        assert abs((nll_sum / float(cnt)) - float(loss_eval.detach())) < 1.0e-5

    with FlopCounterMode(display=False) as fc:
        m.zero_grad(set_to_none=True)
        loss_fc = m.forward_loss(idx, tgt)
        loss_fc.backward()
    assert fc.get_total_flops() > 0


def test_p6_progressive_buckets_and_fullgraph_compile() -> None:
    """Validate `P6` 3-bucket transitions, error handling, and `aot_eager` `fullgraph=True` compilation."""
    buckets = parse_progressive_buckets("8x512,4x1024,2x2048")
    assert buckets == ((8, 512), (4, 1024), (2, 2048))
    assert resolve_progressive_bucket(1, 100, buckets) == (8, 512)
    assert resolve_progressive_bucket(25, 100, buckets) == (8, 512)
    assert resolve_progressive_bucket(26, 100, buckets) == (4, 1024)
    assert resolve_progressive_bucket(75, 100, buckets) == (4, 1024)
    assert resolve_progressive_bucket(76, 100, buckets) == (2, 2048)

    with pytest.raises(ValueError):
        validate_progressive_buckets(((8, 128), (4, 256), (2, 512), (1, 1024)))
    with pytest.raises(ValueError):
        validate_progressive_buckets(((4, 1024), (8, 512)))

    p6_cfg = replace(
        _make_cfg("looped_k3", "dense_4x", window_size=16, max_seq_len=64, d_c=32, n_heads=2),
        num_ve_banks=1,
    )
    p6_cfg = replace(p6_cfg, readout_cfg=replace(p6_cfg.readout_cfg, chunk_tokens=64))
    m = Wave102XLAAndLoopedQuantumGPT(p6_cfg)
    compiled_blk = torch.compile(m.prelude_blocks[0], backend="aot_eager", fullgraph=True, dynamic=False)
    compiled_ro = torch.compile(m.readout.forward_loss, backend="aot_eager", fullgraph=True, dynamic=False)
    scaled_buckets = ((4, 16), (2, 32), (1, 64))
    for step, (mb, seq_t) in zip((1, 4, 9), scaled_buckets, strict=True):
        b_mb, b_seq = resolve_progressive_bucket(step, 10, scaled_buckets)
        assert (b_mb, b_seq) == (mb, seq_t)
        idx, tgt = _make_tokens(batch=mb, seq_len=seq_t)
        m.zero_grad(set_to_none=True)
        loss = m.forward_loss(idx, tgt)
        loss.backward()
        assert torch.isfinite(loss.detach())
    cos_4d, sin_4d = m.rope.get_cos_sin(16, dtype=torch.float32)
    h_blk = torch.randn((2, 16, 2 * p6_cfg.d_c), dtype=torch.float32)
    blk_out = compiled_blk(h_blk, h_blk, cos_4d, sin_4d)
    ro_loss = compiled_ro(blk_out, torch.randint(0, UNIT_VOCAB_SIZE - 1, (2, 16)))
    ro_loss.backward()
    assert torch.isfinite(ro_loss.detach())


def test_zero_peek_step0_and_runner_smoke_cli(tmp_path: Path) -> None:
    """Verify zero-data-peek Step-0 spy and end-to-end tiny runner execution in isolated `tmp_path`."""
    train_shard = _write_synth_shard(tmp_path / "shards" / "fineweb_train_000001.bin", num_tokens=1024, seed=21)
    val_shard = _write_synth_shard(tmp_path / "shards" / "fineweb_val_000000.bin", num_tokens=1024, seed=22)

    with _TrainingShardReadSpy(forbidden_paths=(train_shard,)) as spy:
        m = Wave102XLAAndLoopedQuantumGPT(_make_cfg("looped_k3", "dense_4x"))
        bundle = build_wave102_xla_optimizers(m, Wave102OptimConfig(compile_tpu=False))
        assert len(bundle["muon"].param_groups) >= 1 and len(bundle["adamw"].param_groups) >= 1
    assert spy.violations == []

    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "out"
    out_json = tmp_path / "fleet_mirrored.json"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["QDL_DATA_DIR"] = str(cache_dir)
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{REPO_ROOT}"

    run_key = "w102_unit_smoke"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_wave102_tpu_and_gpu_scaling.py"),
        "--run-key", run_key,
        "--device", "cpu",
        "--topology-mode", "looped_k3",
        "--d-c", str(UNIT_DC),
        "--n-heads", str(UNIT_HEADS),
        "--vocab-size", str(UNIT_VOCAB_SIZE),
        "--vocab-pad", str(UNIT_VOCAB_PAD),
        "--bos-token-id", str(UNIT_BOS_ID),
        "--train-shards", str(train_shard),
        "--val-path", str(val_shard),
        "--total-steps", "2",
        "--micro-batch", "1",
        "--seq-len", "16",
        "--ema-update-every", "2",
        "--out-dir", str(out_dir),
        "--out-json", str(out_json),
        "--tiny",
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, f"Runner failed:\n{proc.stdout}\n{proc.stderr}"

    log_path = cache_dir / "live_logs" / f"{run_key}.log"
    res_path = cache_dir / "live_logs" / f"{run_key}_results.json"
    assert log_path.is_file() and res_path.is_file() and out_json.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    assert parse_experiment_intent_block(log_text).get("run_key") == run_key
    res_data = json.loads(res_path.read_text(encoding="utf-8"))
    assert res_data["completed"] is True and res_data["zero_data_peek_verified"] is True
    assert res_data["p11_mtp_enabled"] is False
    ckpt_p = Path(res_data["checkpoint_path"])
    assert ckpt_p.is_file()
    blob = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    reloaded = Wave102XLAAndLoopedQuantumGPT(Wave102ModelConfig(**blob["cfg"]))
    reloaded.load_state_dict(blob["model"], strict=True)


def test_p11_gate_wsd_schedule_and_static_ast_sync_guards() -> None:
    """Verify `P11` algebraic Born detector purity, WSD schedule, and zero `.item()`/`.cpu()`/`tpu.synchronize`."""
    assert P11_MIN_AR_CE_GATE == 3.50
    assert compute_wsd_lr_multiplier(1, 100, 10, 0.2) == pytest.approx(0.1)
    assert compute_wsd_lr_multiplier(50, 100, 10, 0.2) == pytest.approx(1.0)
    assert compute_wsd_lr_multiplier(100, 100, 10, 0.2) == pytest.approx(0.02)

    u_proj = torch.randn((2, 8), dtype=torch.float32, requires_grad=True)
    tgt = (torch.rand((2, 8)) > 0.5).float()
    with StrictQuantumDispatchMode() as guard:
        p11_loss = compute_algebraic_born_p11_loss(u_proj, tgt)
        p11_loss.backward()
    assert guard.forbidden_hits() == {}
    assert guard.complex_alloc_ops == []

    for rel in (
        "src/qdlblocks/models/wave102_xla_and_looped_quantum_gpt.py",
        "scripts/run_wave102_tpu_and_gpu_scaling.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "tpu.synchronize" not in src
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in ("item", "cpu", "bincount"), f"Forbidden {node.func.attr} in {rel}"
                if node.func.attr == "is_autocast_enabled":
                    assert len(node.args) > 0, f"Un-scoped is_autocast_enabled() in {rel}"


def _reset_model_and_opt_state(
    model: Wave102XLAAndLoopedQuantumGPT,
    bundle: dict[str, object],
    init_params: dict[str, torch.Tensor],
) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in init_params:
                param.copy_(init_params[name])
            if param.grad is not None:
                param.grad.zero_()
        for opt_key in ("muon", "adamw"):
            opt = bundle[opt_key]
            for st in opt.state.values():  # type: ignore[attr-defined]
                for val in st.values():
                    if isinstance(val, torch.Tensor):
                        val.zero_()


def test_compiled_bucket_step_applies_lr_mult_proportionally() -> None:
    """Verify `aot_eager` vs `eager` `_make_bucket_step_fn` parity, `lr_mult` scaling, & `b_raw` freeze."""
    torch.manual_seed(123)
    cfg = replace(
        _make_cfg("looped_k3", "dense_4x", window_size=8, max_seq_len=16, d_c=16, n_heads=2),
        num_ve_banks=1,
    )
    m = Wave102XLAAndLoopedQuantumGPT(cfg)
    m_eag = Wave102XLAAndLoopedQuantumGPT(cfg)
    idx, tgt = _make_tokens(batch=1, seq_len=8, seed=99)
    init_params = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}

    bundle = build_wave102_xla_optimizers(m, Wave102OptimConfig(compile_tpu=False))
    b_eag = build_wave102_xla_optimizers(m_eag, Wave102OptimConfig(compile_tpu=False))
    _reset_model_and_opt_state(m_eag, b_eag, init_params)
    init_muon_lrs = [float(g["lr"]) for g in b_eag["muon"].param_groups]
    init_adam_lrs = [float(g["lr"]) for g in b_eag["adamw"].param_groups]
    step_fn = _make_bucket_step_fn(m, bundle, torch.device("cpu"), "aot_eager")
    step_eag = _make_bucket_step_fn(m_eag, b_eag, torch.device("cpu"), "eager")

    deltas_by_mult: dict[float, dict[str, float]] = {}
    for lr_mult in (0.0, 0.5, 1.0):
        _reset_model_and_opt_state(m, bundle, init_params)
        loss_t = step_fn(idx, tgt, 1, 1.0, lr_mult)
        assert torch.isfinite(loss_t)
        deltas_by_mult[lr_mult] = {
            n: float(
                (
                    torch.remainder((p.detach() - init_params[n]) + math.pi, 2.0 * math.pi) - math.pi
                    if "phase_fp32" in n
                    else (p.detach() - init_params[n])
                )
                .abs()
                .max()
            )
            for n, p in m.named_parameters()
            if p.requires_grad
        }

    for n, d0 in deltas_by_mult[0.0].items():
        if "phase_fp32" in n:
            assert d0 <= 1.0e-6, f"Unexpected phase drift at lr_mult=0.0 for {n}: {d0}"
        else:
            assert d0 == 0.0, f"Expected exact 0.0 delta at lr_mult=0.0 for {n}, got {d0}"
    for key in (
        "prelude_blocks.0.qkv_proj.weight_re",
        "read_in.fat_readin.lift_proj.weight_re",
        "readout.u_out",
        "readout.w_sub",
        "readout.b_raw",
        "read_in.fat_readin.phase_table.phase_fp32",
        "loop_phase.phase_fp32",
    ):
        d_half = deltas_by_mult[0.5][key]
        d_full = deltas_by_mult[1.0][key]
        assert d_half > 0.0 and d_full > d_half, f"Expected positive proportional update at {key}"
        assert d_half / d_full == pytest.approx(0.5, rel=0.1)

    parts_c = partition_wave102_parameters(m)
    parts_e = partition_wave102_parameters(m_eag)
    assert any(parts_c[k] for k in ("complex_unitary_pairs", "real_unitary_matrices", "beta_params", "phase_params"))
    for lr_mult, beta_mult in ((0.0, 0.0), (0.25, 0.5), (0.5, 1.0), (1.0, 0.0), (1.0, 1.0)):
        _reset_model_and_opt_state(m, bundle, init_params)
        _reset_model_and_opt_state(m_eag, b_eag, init_params)
        l_c = step_fn(idx, tgt, 1, beta_mult, lr_mult)
        l_e = step_eag(idx, tgt, 1, beta_mult, lr_mult)
        assert abs(float(l_c) - float(l_e)) <= 1.0e-5
        for role, p_cs in parts_c.items():
            for p_c, p_e in zip(p_cs, parts_e[role], strict=True):
                diff = float((p_c.detach() - p_e.detach()).abs().max())
                assert diff <= 1.0e-5, f"aot_eager vs eager mismatch on {role} at ({lr_mult}, {beta_mult}): {diff}"
        assert [float(g["lr"]) for g in b_eag["muon"].param_groups] == init_muon_lrs
        assert [float(g["lr"]) for g in b_eag["adamw"].param_groups] == init_adam_lrs

    _reset_model_and_opt_state(m, bundle, init_params)
    _reset_model_and_opt_state(m_eag, b_eag, init_params)
    step_fn(idx, tgt, 1, 0.0, 1.0)
    step_eag(idx, tgt, 1, 0.0, 1.0)
    for mod_m, opt_b in ((m, bundle), (m_eag, b_eag)):
        b_p = mod_m.readout.b_raw
        assert float((b_p.detach() - init_params["readout.b_raw"]).abs().max()) == 0.0
        b_st = opt_b["adamw"].state[b_p]
        assert float(b_st["step"]) == 0.0
        assert float(b_st["exp_avg"].abs().max()) == 0.0 and float(b_st["exp_avg_sq"].abs().max()) == 0.0

    step_fn(idx, tgt, 101, 0.2525, 1.0)
    step_eag(idx, tgt, 101, 0.2525, 1.0)
    for (n_c, p_c), (_, p_e) in zip(m.named_parameters(), m_eag.named_parameters(), strict=True):
        assert float((p_c.detach() - p_e.detach()).abs().max()) <= 1.0e-5, f"Freeze->unfreeze mismatch at {n_c}"
    b_delta = float((m.readout.b_raw.detach() - init_params["readout.b_raw"]).abs().max())
    assert b_delta == pytest.approx(0.01 * 0.2525, abs=1.0e-5)

    _reset_model_and_opt_state(m_eag, b_eag, init_params)
    loss_fg = m_eag.forward_loss(idx, tgt)
    loss_fg.backward()
    compiled_opt = torch.compile(_step_optimizers_in_graph_with_lr_mult_, backend="aot_eager", fullgraph=True, dynamic=False)
    compiled_opt(m_eag, b_eag["muon"], b_eag["adamw"], torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0))
    assert float((m_eag.readout.b_raw.detach() - init_params["readout.b_raw"]).abs().max()) == 0.0


def test_ve_single_bank_alignment_cli_aliases_and_ema_bucket_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `num_ve_banks=1` coda VE alignment, `--out-json`/`--json-out` aliases, & EMA `tokens_per_step`."""
    cfg_ve1 = replace(_make_cfg("looped_k3", "dense_4x", max_seq_len=32), num_ve_banks=1)
    m_ve1 = Wave102XLAAndLoopedQuantumGPT(cfg_ve1)
    dummy_ve = torch.zeros((1, 8, 2 * UNIT_DC))
    assert m_ve1._ve_for_layer(len(m_ve1.window_schedule) - 1, len(m_ve1.window_schedule), [dummy_ve]) is dummy_ve
    idx, tgt = _make_tokens(batch=1, seq_len=16)
    loss_ve1 = m_ve1.forward_loss(idx, tgt)
    loss_ve1.backward()
    assert torch.isfinite(loss_ve1.detach())

    mfu_args = parse_mfu_bench_args(["--out-json", "mfu_out.json"])
    assert mfu_args.json_out == "mfu_out.json"
    scale_args = build_scaling_arg_parser().parse_args(["--json-out", "scale_out.json"])
    assert scale_args.out_json == "scale_out.json"

    train_shard = _write_synth_shard(tmp_path / "shards" / "fineweb_train_000001.bin", num_tokens=1024, seed=31)
    val_shard = _write_synth_shard(tmp_path / "shards" / "fineweb_val_000000.bin", num_tokens=1024, seed=32)
    monkeypatch.setenv("QDL_DATA_DIR", str(tmp_path / "cache"))
    args = build_scaling_arg_parser().parse_args(
        [
            "--run-key", "w102_unit_prog_ema",
            "--device", "cpu",
            "--topology-mode", "looped_k3",
            "--d-c", str(UNIT_DC),
            "--n-heads", str(UNIT_HEADS),
            "--vocab-size", str(UNIT_VOCAB_SIZE),
            "--vocab-pad", str(UNIT_VOCAB_PAD),
            "--bos-token-id", str(UNIT_BOS_ID),
            "--train-shards", str(train_shard),
            "--val-path", str(val_shard),
            "--progressive-buckets", "2x16,1x32",
            "--total-steps", "3",
            "--sync-interval", "2",
            "--ema-update-every", "1",
            "--out-dir", str(tmp_path / "out"),
            "--skip-official-10m",
            "--no-eval-soup",
            "--tiny",
        ]
    )
    from scripts.run_wave102_tpu_and_gpu_scaling import _build_configs_from_args

    m_cfg, o_cfg, r_cfg = _build_configs_from_args(args)
    res = run_training(m_cfg, o_cfg, r_cfg, (train_shard,), val_shard)
    assert res["completed"] is True
    assert res["progressive_buckets"] == [[2, 16], [1, 32]]
    assert res["ema_tokens_per_step"] == 32.0
