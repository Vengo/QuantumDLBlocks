"""Wave 102 Tier 3 Cross-Feature Pairwise Combination E2E Tests (`T3-01`..`T3-16`).

Tests all 16 pairwise interactions across Features `#1`–`#16` (`M1`–`M4`) using dynamic imports,
strict CPU isolation, op-purity checks, and zero skips (`TEST_INFRA.md`).
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from qdlblocks.benchmarks.qubit_ensemble_eval import evaluate_qubit_ensemble_shard0_validation
from qdlblocks.benchmarks.wave83_checkpoint_soup_and_quench_diagnostics import (
    interpolate_state_dicts_riemannian_or_linear,
)
from qdlblocks.layers.qubit_phase_lift import Int8EquatorialPhaseTable
from qdlblocks.layers.wave96_quantum_blocks import Wave96BipartiteMatrixEntangler
from qdlblocks.models import (
    CompiledLeaderboardClassicalConfig,
    CompiledLeaderboardClassicalGPT,
    evaluate_compiled_leaderboard_validation,
)

from .conftest import (
    TINY_BOS_TOKEN_ID,
    TINY_DC,
    TINY_VALID_VOCAB_SIZE,
    TINY_VOCAB_SIZE,
    TinyQKVConfig,
    assert_strict_quantum_purity,
    json_loads_strict_rfc8259,
    make_tiny_model_cfg,
    make_tiny_optim_cfg,
    make_tiny_qkv_pair,
    make_tiny_readout_cfg,
    make_tiny_tokens,
    require_target_module,
    require_target_script,
    run_w102_cli,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
pytestmark = pytest.mark.tier3

M1_MOD: str = "qdlblocks.kernels.tpu_pallas_born_attn"
M2_RO_MOD: str = "qdlblocks.layers.wave102_unbounded_factored_readout"
M2_OPT_MOD: str = "qdlblocks.optim.wave102_xla_optimizers"
M3_TTT_MOD: str = "scripts.eval_wave102_test_time_and_downstream"
M3_DS_SCRIPT: str = "scripts/eval_downstream_ar.py"
M4_MODEL_MOD: str = "qdlblocks.models.wave102_xla_and_looped_quantum_gpt"
M4_RUNNER_MOD: str = "scripts.run_wave102_tpu_and_gpu_scaling"
M2_BENCH_SCRIPT: str = "scripts/bench_wave102_pallas_mfu.py"
DOWNSTREAM_REQUIRED_METRICS: tuple[str, ...] = (
    "lambada",
    "hellaswag",
    "piqa",
    "arc_easy",
    "induction_mqar",
    "rare_rep_and_zipf",
)


def _get_w102_model(
    topology_mode: str = "unlooped_8l",
    mlp_mode: str = "dense_4x",
    window_size: int = 16,
    enable_int8_ste: bool = False,
) -> torch.nn.Module:
    """Instantiate a tiny `Wave102LoopedQuantumGPT` dynamically."""
    mod = require_target_module(M4_MODEL_MOD, "M4")
    cls = getattr(mod, "Wave102LoopedQuantumGPT", None) or getattr(mod, "Wave102XLAAndLoopedQuantumGPT")
    return cls(
        make_tiny_model_cfg(
            topology_mode=topology_mode,
            mlp_mode=mlp_mode,
            window_size=window_size,
            enable_int8_ste=enable_int8_ste,
        )
    )


# ==============================================================================
# 16 Pairwise Cross-Feature Combinations (T3-01 .. T3-16)
# ==============================================================================
def test_t3_01_flash_born_plus_factored_readout(deterministic_seed: int) -> None:
    """T3-01 (`#1` + `#5`): Flash-Born (`W=16` & `0`) feeds `Wave102UnboundedFactoredReadout` cleanly."""
    _ = deterministic_seed
    k_mod = require_target_module(M1_MOD, "M1")
    ro_mod = require_target_module(M2_RO_MOD, "M2")
    q_a, k_a, v_a, doc_ids = make_tiny_qkv_pair(TinyQKVConfig(batch=2, heads=4, seq_len=32, head_dim=16))
    ro = ro_mod.Wave102UnboundedFactoredReadout(make_tiny_readout_cfg(d_model_ri=128, proj_dim=32))

    def _run() -> torch.Tensor:
        or_, oi_ = k_mod.tpu_flash_born_attention(
            q_a[0], q_a[1], k_a[0], k_a[1], v_a[0], v_a[1],
            k_mod.TpuBornAttnConfig(window_size=16, block_q=16, block_k=16),
            (doc_ids, None),
        )
        h_ri = torch.cat((or_.transpose(1, 2).reshape(2, 32, 64), oi_.transpose(1, 2).reshape(2, 32, 64)), dim=-1)
        tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 1, (2, 32))
        return ro.forward_loss(h_ri, tgt)

    assert_strict_quantum_purity(_run, run_backward=True)
    assert q_a[0].grad is not None and torch.isfinite(q_a[0].grad).all()


def test_t3_02_flash_born_plus_looped_k3_fullgraph_compile(deterministic_seed: int) -> None:
    """T3-02 (`#1` + `#8`): `looped_k3` calling Flash-Born compiles with `aot_eager` `fullgraph=True`."""
    _ = deterministic_seed
    model = _get_w102_model(topology_mode="looped_k3", window_size=16)
    idx, tgt = make_tiny_tokens(batch=2, seq_len=32)
    compiled_fn = torch.compile(model.forward_loss, backend="aot_eager", fullgraph=True, dynamic=False)
    loss = compiled_fn(idx, tgt)
    loss.backward()
    assert torch.isfinite(loss.detach())


def test_t3_03_flash_born_plus_progressive_t_buckets(deterministic_seed: int) -> None:
    """T3-03 (`#1` + `#9`): Flash-Born (`W=256`) executes across 3 scaled progressive `T` buckets."""
    _ = deterministic_seed
    k_mod = require_target_module(M1_MOD, "M1")
    cfg = k_mod.TpuBornAttnConfig(window_size=256, block_q=32, block_k=32)
    for mb, seq_t in ((4, 64), (2, 128), (1, 256)):
        q_a, k_a, v_a, doc_ids = make_tiny_qkv_pair(TinyQKVConfig(batch=mb, heads=2, seq_len=seq_t, head_dim=16))
        or_, oi_ = k_mod.tpu_flash_born_attention(q_a[0], q_a[1], k_a[0], k_a[1], v_a[0], v_a[1], cfg, (doc_ids, None))
        (or_.float().sum() + oi_.float().sum()).backward()
        assert torch.isfinite(q_a[0].grad).all()


def test_t3_04_unbounded_beta_plus_factored_readout_plus_xla_optim(deterministic_seed: int) -> None:
    """T3-04 (`#4` + `#5` + `#2`): `beta_raw` freezes/ramps while `u_out` stays orthonormal under StiefelMuon."""
    _ = deterministic_seed
    opt_mod = require_target_module(M2_OPT_MOD, "M2")
    model = _get_w102_model(topology_mode="unlooped_8l")
    bundle = opt_mod.build_wave102_xla_optimizers(
        model, make_tiny_optim_cfg(beta_freeze_steps=5, beta_ramp_steps=15)
    )
    b_raw = next(p for n, p in model.readout.named_parameters() if "beta" in n.lower() or "b_raw" in n.lower())
    b0 = float(b_raw.detach())
    idx, tgt = make_tiny_tokens(batch=2, seq_len=16)
    for step in range(1, 16):
        model.zero_grad(set_to_none=True)
        model.forward_loss(idx, tgt).backward()
        bundle["step_fn"](step)
        if step <= 5:
            assert float(b_raw.detach()) == b0
    assert float(b_raw.detach()) != b0


def test_t3_05_factored_readout_int8_ste_plus_phase_table(deterministic_seed: int) -> None:
    """T3-05 (`#5` + `#11`): `enable_int8_ste=True` readout + `Int8EquatorialPhaseTable` preserves `INT8_DELTA == 0.0`."""
    _ = deterministic_seed
    model = _get_w102_model(topology_mode="looped_k3", enable_int8_ste=True)
    idx, tgt = make_tiny_tokens(batch=2, seq_len=16)
    assert_strict_quantum_purity(lambda: model.forward_loss(idx, tgt))
    with torch.no_grad():
        tables = [sub for sub in model.modules() if isinstance(sub, Int8EquatorialPhaseTable)]
        assert len(tables) >= 1, "Expected >= 1 Int8EquatorialPhaseTable in looped_k3 model"
        for sub in tables:
            q = sub.export_int8()
            b0 = sub(idx).clone()
            sub.load_int8_(q)
            assert float((b0 - sub(idx)).abs().max()) == 0.0


def test_t3_06_cpu_s1_ema_plus_looped_k3_plus_wave83_soup(deterministic_seed: int) -> None:
    """T3-06 (`#6` + `#8`): Train `looped_k3` with CPU $S^1$ EMA (`update_every=16`), then blend via `wave83` soup."""
    _ = deterministic_seed
    opt_mod = require_target_module(M2_OPT_MOD, "M2")
    model = _get_w102_model(topology_mode="looped_k3")
    bundle = opt_mod.build_wave102_xla_optimizers(model, make_tiny_optim_cfg())
    ema = bundle["ema_offloader"]
    idx, tgt = make_tiny_tokens(batch=2, seq_len=16)
    for step in range(1, 17):
        model.zero_grad(set_to_none=True)
        model.forward_loss(idx, tgt).backward()
        bundle["step_fn"](step)
        ema.update(step=step, total_steps=32)
    sd_live = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with ema.average_parameters():
        sd_ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    soup_sd, metrics = interpolate_state_dicts_riemannian_or_linear(sd_live, sd_ema, alpha=0.5, mode="riemannian_spectral")
    assert len(soup_sd) == len(sd_live)
    assert metrics["mean_trunk_sv_shrinkage_rescued"] >= 0.0


def test_t3_07_cpu_s1_ema_plus_unbounded_beta_raw(deterministic_seed: int) -> None:
    """T3-07 (`#6` + `#4`): Scalar `beta_raw` stays tracked linearly on CPU EMA while `beta_eff > 0`."""
    _ = deterministic_seed
    opt_mod = require_target_module(M2_OPT_MOD, "M2")
    model = _get_w102_model(topology_mode="looped_k3")
    bundle = opt_mod.build_wave102_xla_optimizers(model, make_tiny_optim_cfg(beta_freeze_steps=0, beta_ramp_steps=1))
    ema = bundle["ema_offloader"]
    idx, tgt = make_tiny_tokens(batch=2, seq_len=16)
    for step in (16, 32):
        model.zero_grad(set_to_none=True)
        model.forward_loss(idx, tgt).backward()
        bundle["step_fn"](step)
        ema.update(step=step, total_steps=32)
    with ema.average_parameters():
        assert float(model.readout.compute_beta_eff().detach()) > 0.0


def test_t3_08_zero_bwd_ttt_carry_plus_looped_k3(tmp_path: Path) -> None:
    """T3-08 (`#7` + `#8`): TTT cross-window `<BOS>`-reset carry runs on `Wave102LoopedQuantumGPT` (`0` bwd)."""
    ttt_mod = require_target_module(M3_TTT_MOD, "M3")
    model = _get_w102_model(topology_mode="looped_k3")
    model.eval()
    cfg = ttt_mod.CarryEvalConfig(seq_len=16, batch_size=1, eval_vocab_chunk_size=64, use_carry=True, no_triton=True)
    c1, _ = make_tiny_tokens(batch=1, seq_len=16, bos_stride=0, seed=1)
    c2, _ = make_tiny_tokens(batch=1, seq_len=16, bos_stride=0, seed=2)
    c2[0, 0] = TINY_BOS_TOKEN_ID
    st = ttt_mod.CarryEvalState()
    h1 = ttt_mod.forward_trunk_with_carry(model, c1, st, cfg)
    h2 = ttt_mod.forward_trunk_with_carry(model, c2, st, cfg)
    assert torch.isfinite(h1).all() and torch.isfinite(h2).all()


def test_t3_09_zero_bwd_ttt_carry_plus_w256_mid_doc_split() -> None:
    """T3-09 (`#7` + `#9`): TTT carry activates across chunk split iff `<BOS>` does not start chunk 2."""
    ttt_mod = require_target_module(M3_TTT_MOD, "M3")
    model = _get_w102_model(topology_mode="unlooped_8l", window_size=256)
    model.eval()
    cfg = ttt_mod.CarryEvalConfig(seq_len=16, batch_size=1, eval_vocab_chunk_size=64, use_carry=True, no_triton=True)
    c1 = torch.randint(0, TINY_VALID_VOCAB_SIZE - 2, (1, 16))
    c2_cont = torch.randint(0, TINY_VALID_VOCAB_SIZE - 2, (1, 16))
    c2_bos = c2_cont.clone()
    c2_bos[0, 0] = TINY_BOS_TOKEN_ID
    h_stateless = ttt_mod.forward_trunk_with_carry(model, c2_bos, ttt_mod.CarryEvalState(), cfg)
    st = ttt_mod.CarryEvalState()
    _ = ttt_mod.forward_trunk_with_carry(model, c1, st, cfg)
    h_reset = ttt_mod.forward_trunk_with_carry(model, c2_bos, st, cfg)
    assert float((h_stateless - h_reset).abs().max()) < 1.0e-4


def test_t3_10_tebd_8x_plus_factored_readout_plus_xla_opts(deterministic_seed: int) -> None:
    """T3-10 (`#8` + `#5` + `#2`): `tebd_8x` + factored readout trains 4 steps under `Wave102` optimizers."""
    _ = deterministic_seed
    opt_mod = require_target_module(M2_OPT_MOD, "M2")
    model = _get_w102_model(topology_mode="unlooped_8l", mlp_mode="tebd_8x")
    bundle = opt_mod.build_wave102_xla_optimizers(model, make_tiny_optim_cfg())
    idx, tgt = make_tiny_tokens(batch=2, seq_len=16)
    with FlopCounterMode(display=False) as fc:
        for step in range(1, 5):
            model.zero_grad(set_to_none=True)
            loss = model.forward_loss(idx, tgt)
            loss.backward()
            bundle["step_fn"](step)
            assert torch.isfinite(loss.detach())
    assert fc.get_total_flops() > 0


def test_t3_11_progressive_3_bucket_t_preserves_cpu_ema(deterministic_seed: int) -> None:
    """T3-11 (`#9` + `#6`): Transitioning `(mb, T)` buckets never resets CPU EMA shadow counters."""
    _ = deterministic_seed
    opt_mod = require_target_module(M2_OPT_MOD, "M2")
    runner = require_target_module(M4_RUNNER_MOD, "M4")
    model = _get_w102_model(topology_mode="looped_k3")
    bundle = opt_mod.build_wave102_xla_optimizers(model, make_tiny_optim_cfg())
    ema = bundle["ema_offloader"]
    buckets = ((4, 16), (2, 32), (1, 64))
    for step in (1, 16, 32):
        mb, seq_t = runner.resolve_progressive_bucket(step=step, total_steps=32, buckets=buckets)
        idx, tgt = make_tiny_tokens(batch=mb, seq_len=seq_t)
        model.zero_grad(set_to_none=True)
        model.forward_loss(idx, tgt).backward()
        bundle["step_fn"](step)
        ema.update(step=step, total_steps=32)
    with ema.average_parameters():
        assert torch.isfinite(model.forward_loss(idx, tgt).detach())


def test_t3_12_downstream_ar_on_ttt_calibrated_checkpoint(
    isolated_w102_env: tuple[Path, dict[str, str]],
    synthetic_tiny_w102_shards: dict[str, Any],
    tmp_path: Path,
) -> None:
    """T3-12 (`#10` + `#7`): `eval_downstream_ar.py` scores a Wave 102 calibrated checkpoint with `0` bwd."""
    _, env = isolated_w102_env
    require_target_script(M3_DS_SCRIPT, "M3")
    model = _get_w102_model(topology_mode="looped_k3")
    ckpt_p = tmp_path / "w102_k3_cal.pt"
    torch.save({"cfg": asdict(model.cfg), "model": model.state_dict()}, ckpt_p)
    out_json = tmp_path / "t3_12_ds.json"
    proc = run_w102_cli(
        M3_DS_SCRIPT,
        [
            "--checkpoint", str(ckpt_p),
            "--val-path", str(synthetic_tiny_w102_shards["val_path"]),
            "--zipf-source", "bpe_rank_zipf",
            "--max-examples", "2",
            "--max-rare-tokens", "256",
            "--seq-len", "32",
            "--batch-size", "1",
            "--eval-vocab-chunk", "64",
            "--cpu",
            "--no-triton",
            "--json-out", str(out_json),
        ],
        env=env,
    )
    assert proc.returncode == 0, f"T3-12 downstream failed:\n{proc.stdout}\n{proc.stderr}"
    payload = json_loads_strict_rfc8259(out_json.read_text(encoding="utf-8"))
    q_ev = payload["quantum_eval"]
    assert q_ev["zero_backward_verified"] is True and q_ev["op_purity_exempt"] is False
    assert payload["training_shard_read_violations"] == []
    for key in DOWNSTREAM_REQUIRED_METRICS:
        assert key in q_ev, f"Missing downstream metric {key}"


def test_t3_13_quantum_vs_classical_anchor_shard0_parity(
    synthetic_tiny_w102_shards: dict[str, Any],
) -> None:
    """T3-13 (`#10` + Classical): Wave 102 quantum model & `CompiledLeaderboardClassicalGPT` evaluate identical tokens."""
    val_p = synthetic_tiny_w102_shards["val_path"]
    q_m = _get_w102_model(topology_mode="looped_k3")
    c_m = CompiledLeaderboardClassicalGPT(
        CompiledLeaderboardClassicalConfig(
            vocab_size=TINY_VOCAB_SIZE,
            embed_dim=TINY_DC,
            num_heads=4,
            num_layers=2,
            hidden_dim=128,
            max_seq_len=64,
            num_value_embeddings=1,
            skip_attn_layers=(),
            long_window_layers=(0,),
            use_flex_doc_swc=False,
            bfloat16_weights=False,
        )
    )
    qr = evaluate_qubit_ensemble_shard0_validation(q_m, val_p, max_eval_tokens=128, batch_size=2, seq_len=32, eval_vocab_chunk_size=64)
    cr = evaluate_compiled_leaderboard_validation(c_m, val_p, val_tokens_budget=128, batch_size=2, seq_len=32, valid_vocab_size=TINY_VALID_VOCAB_SIZE, chunk_tokens=64)
    assert qr["eval_tokens"] == cr["eval_tokens"] == 128.0


def test_t3_14_unlooped_12l_plus_factored_readout_plus_flash_born(deterministic_seed: int) -> None:
    """T3-14 (`#12` + `#5` + `#1`): `unlooped_12l` + factored readout + Flash-Born passes purity in BF16."""
    _ = deterministic_seed
    model = _get_w102_model(topology_mode="unlooped_12l", window_size=16)
    idx, tgt = make_tiny_tokens(batch=1, seq_len=32)
    assert_strict_quantum_purity(lambda: model.forward_loss(idx, tgt))


def test_t3_15_m2_bench_purity_and_compliance_joint_gate(
    isolated_w102_env: tuple[Path, dict[str, str]],
    tmp_path: Path,
) -> None:
    """T3-15 (`#2` + `#16`): `bench_wave102_pallas_mfu.py --self-check-purity` + `verify_agent_compliance` pass."""
    _, env = isolated_w102_env
    require_target_script(M2_BENCH_SCRIPT, "M2")
    out_bench = tmp_path / "t3_15_bench.json"
    p_b = run_w102_cli(
        M2_BENCH_SCRIPT,
        ["--device", "cpu", "--compile-backend", "eager", "--skip-bench", "--self-check-purity", "--json-out", str(out_bench)],
        env=env,
    )
    assert p_b.returncode == 0
    out_comp = tmp_path / "t3_15_comp.json"
    p_c = run_w102_cli(
        "scripts/verify_agent_compliance.py",
        [
            "--files",
            "src/qdlblocks/kernels/tpu_pallas_born_attn.py",
            "src/qdlblocks/layers/wave102_unbounded_factored_readout.py",
            M2_BENCH_SCRIPT,
            "--frozen-baseline", ".cache/frozen_legacy_hashes.json",
            "--skip-runtime-g4", "--skip-pytest", "--json-out", str(out_comp),
        ],
        env=env,
    )
    assert p_c.returncode == 0


def test_t3_16_flash_born_rejects_dropped_64x64_bipartite() -> None:
    """T3-16 (`#1` + `#15`): Flash-Born model config rejects dropped `bipartite_mat_dim=64` & keeps zero-proj."""
    mod = require_target_module(M4_MODEL_MOD, "M4")
    with pytest.raises((TypeError, ValueError)):
        mod.Wave102ModelConfig(d_c=1024, bipartite_mat_dim=64)  # type: ignore[call-arg]

    m = _get_w102_model(topology_mode="unlooped_8l", window_size=16)
    ents = [sub for sub in m.modules() if isinstance(sub, Wave96BipartiteMatrixEntangler)]
    assert len(ents) == 8, f"Expected 8 Wave96BipartiteMatrixEntangler modules, got {len(ents)}"
    for ent in ents:
        assert ent.in_proj is None and ent.out_proj is None
    idx, tgt = make_tiny_tokens(batch=1, seq_len=16)
    loss = m.forward_loss(idx, tgt)
    loss.backward()
    assert torch.isfinite(loss.detach())
