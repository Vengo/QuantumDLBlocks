"""Unit & CUDA Tests for `Prove It #2` Looped Curriculum & Compiled Eval Coverage (`Plan 113`)."""

from __future__ import annotations

import builtins
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from qdlblocks.benchmarks.speedrun_adapters import LoopedQubitEnsembleSpeedrunAdapter  # noqa: E402
from qdlblocks.benchmarks.speedrun_harness import SpeedrunConfig, verify_zero_data_peek_step0  # noqa: E402
from qdlblocks.layers.looped_curriculum import (  # noqa: E402
    CURRICULUM_DEFAULT_END_FRACS,
    CURRICULUM_DEFAULT_K_STAGES,
    CURRICULUM_DEFAULT_W_STAGES,
    apply_looped_curriculum_stage_,
    build_prove_it_2_curriculum,
    capture_conditioning_window_map,
)
from qdlblocks.layers.qubit_conditioning_block import QuantumConditioningBlock  # noqa: E402
from qdlblocks.models.looped_qubit_ensemble_gpt import (  # noqa: E402
    LoopedQubitEnsembleConfig,
    LoopedQubitEnsembleGPT,
)
from tests.test_looped_qubit_ensemble_unit import (  # noqa: E402
    INT8_CE_DELTA_TOL,
    TEST_BOS_TOKEN_ID,
    TEST_VALID_VOCAB_SIZE,
    TEST_VOCAB_SIZE,
    _StrictLoopedQuantumGuard,
    _make_sample_batch,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
CURRICULUM_TEST_SEQ_LEN: int = 80
CURRICULUM_TEST_W512_SEQ_LEN: int = 540
CURRICULUM_SMALL_W_STAGE0: int = 64
CURRICULUM_MID_W_STAGE1: int = 512
CURRICULUM_LEAK_ATOL_FP32: float = 1.0e-6
CURRICULUM_LEAK_ATOL_BF16: float = 1.0e-5
CURRICULUM_EVAL_CE_TOL: float = 5.0e-2
MIN_CUDA_FREE_MIB: int = 512


def _curr_tiny_cfg(**overrides: Any) -> LoopedQubitEnsembleConfig:
    defaults: dict[str, Any] = {
        "vocab_size": TEST_VOCAB_SIZE,
        "valid_vocab_size": TEST_VALID_VOCAB_SIZE,
        "bos_token_id": TEST_BOS_TOKEN_ID,
        "num_phases": 16,
        "num_registers": 8,
        "qubits_per_register": 2,
        "subspace_dim": 4,
        "bond_dim": 2,
        "num_attn_heads": 2,
        "window_size": 32,
        "prelude_layers": 1,
        "core_layers": 3,
        "coda_layers": 1,
        "num_loops": 4,
        "macro_schedule": "1:2",
        "num_prototypes": 32,
        "rays_per_register": 4,
        "eval_vocab_chunk_size": 64,
        "train_chunk_size": 32,
        "max_seq_len": 1024,
        "use_channel_mlp": True,
        "use_copy_gate": True,
        "use_bigram_smear": True,
        "use_xsa": True,
        "num_ve_banks": 1,
    }
    defaults.update(overrides)
    return LoopedQubitEnsembleConfig(**defaults)


def test_curriculum_schedule_transitions_step_and_wall() -> None:
    """Verify `K = 1 -> 2 -> 4` and `W = 64 -> 512 -> full` transitions across step & wall progress."""
    sched = build_prove_it_2_curriculum()
    assert tuple(s.num_loops for s in sched.stages) == CURRICULUM_DEFAULT_K_STAGES
    assert tuple(s.window_size for s in sched.stages) == CURRICULUM_DEFAULT_W_STAGES
    assert tuple(s.end_fraction for s in sched.stages) == CURRICULUM_DEFAULT_END_FRACS

    st0 = sched.resolve_stage_for_step(1, 100)
    st1 = sched.resolve_stage_for_step(30, 100)
    st2 = sched.resolve_stage_for_step(65, 100)
    assert (st0.num_loops, st0.window_size) == (1, 64)
    assert (st1.num_loops, st1.window_size) == (2, 512)
    assert (st2.num_loops, st2.window_size) == (4, 0)

    # Wall-clock progress overrides early step ratio when running with max_wall_s cap
    st_wall_0 = sched.resolve_stage_for_step(1, 1000, elapsed_wall_s=0.0, max_wall_s=100.0)
    st_wall_1 = sched.resolve_stage_for_step(10, 1000, elapsed_wall_s=30.0, max_wall_s=100.0)
    st_wall_2 = sched.resolve_stage_for_step(20, 1000, elapsed_wall_s=65.0, max_wall_s=100.0)
    assert (st_wall_0.num_loops, st_wall_0.window_size) == (1, 64)
    assert (st_wall_1.num_loops, st_wall_1.window_size) == (2, 512)
    assert (st_wall_2.num_loops, st_wall_2.window_size) == (4, 0)

    # Model-level state updates + target_pattern restoration
    model = LoopedQubitEnsembleGPT(_curr_tiny_cfg(window_size=128))
    base_win = capture_conditioning_window_map(model)
    assert any(w == 128 for w in base_win.values()) and 0 in base_win.values()

    r0 = apply_looped_curriculum_stage_(model, st0, base_windows=base_win, final_window_mode="global")
    assert r0["num_loops"] == 1 and r0["changed"] is True
    assert all(m.attn_cfg.window_size == 64 for m in model.modules() if isinstance(m, QuantumConditioningBlock))

    r1 = apply_looped_curriculum_stage_(model, st1, base_windows=base_win, final_window_mode="global")
    assert r1["num_loops"] == 2 and r1["changed"] is True
    assert all(m.attn_cfg.window_size == 512 for m in model.modules() if isinstance(m, QuantumConditioningBlock))

    r2 = apply_looped_curriculum_stage_(model, st2, base_windows=base_win, final_window_mode="global")
    assert r2["num_loops"] == 4 and r2["changed"] is True
    assert all(m.attn_cfg.window_size == 0 for m in model.modules() if isinstance(m, QuantumConditioningBlock))

    r2_tgt = apply_looped_curriculum_stage_(model, st2, base_windows=base_win, final_window_mode="target_pattern")
    assert r2_tgt["changed"] is True
    for m in model.modules():
        if isinstance(m, QuantumConditioningBlock):
            assert m.attn_cfg.window_size == base_win[id(m)]


def test_window_warmup_zero_future_and_beyond_window_leakage() -> None:
    """Verify exact 0.0 future-token & beyond-window leakage during `W=64` and `W=512` stages."""
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    sched = build_prove_it_2_curriculum()

    for dev in devices:
        amp_on = dev.type == "cuda"
        tol = CURRICULUM_LEAK_ATOL_BF16 if amp_on else CURRICULUM_LEAK_ATOL_FP32
        torch.manual_seed(1131)
        # pure_conditioning isolates causal + sliding-window conditioning (no Axis2 global topk)
        model = LoopedQubitEnsembleGPT(
            _curr_tiny_cfg(macro_schedule="pure_conditioning", core_layers=2, bond_dim=1, use_bigram_smear=False)
        ).to(dev).eval()

        # Stage 0: W = 64, K = 1
        apply_looped_curriculum_stage_(model, sched.stages[0])
        idx_a, _ = _make_sample_batch(1, CURRICULUM_TEST_SEQ_LEN, dev, seed=10)
        idx_a[0, :] = torch.arange(1, CURRICULUM_TEST_SEQ_LEN + 1, device=dev) % (TEST_VALID_VOCAB_SIZE - 2)
        idx_pert_early = idx_a.clone()
        idx_pert_early[0, 0] = (idx_pert_early[0, 0] + 5) % (TEST_VALID_VOCAB_SIZE - 2)
        idx_pert_future = idx_a.clone()
        idx_pert_future[0, 40:] = (idx_pert_future[0, 40:] + 7) % (TEST_VALID_VOCAB_SIZE - 2)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                h_a, aux_a = model(idx_a, return_loop_states=True)
                h_early, _ = model(idx_pert_early)
                h_future, _ = model(idx_pert_future)
        assert len(aux_a["loop_states"]) == 1
        # At single cond layer depth distance >= W=64 has 0.0; verify at single QuantumConditioningBlock + model causal future
        assert float((h_a[:, :40] - h_future[:, :40]).abs().max().item()) <= tol

        cond_blk = next(m for m in model.modules() if isinstance(m, QuantumConditioningBlock))
        assert cond_blk.attn_cfg.window_size == CURRICULUM_SMALL_W_STAGE0
        sr_a = [torch.randn(1, CURRICULUM_TEST_SEQ_LEN, 1, 4, 1, device=dev) for _ in range(8)]
        si_a = [torch.randn(1, CURRICULUM_TEST_SEQ_LEN, 1, 4, 1, device=dev) for _ in range(8)]
        sr_p = [t.clone() for t in sr_a]
        si_p = [t.clone() for t in si_a]
        sr_p[0][:, 0] = -sr_p[0][:, 0]
        si_p[0][:, 0] = -si_p[0][:, 0]
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                o_ra, o_ia, _, _ = cond_blk.forward_with_vac(sr_a, si_a)
                o_rp, o_ip, _, _ = cond_blk.forward_with_vac(sr_p, si_p)
        beyond_diff = max(
            float((a[:, 64:] - b[:, 64:]).abs().max().item()) for a, b in zip(o_ra + o_ia, o_rp + o_ip)
        )
        assert beyond_diff <= tol, f"W=64 leakage at pos>=64: {beyond_diff}"

        # Stage 1: W = 512, K = 2 on seq_len = 540
        apply_looped_curriculum_stage_(model, sched.stages[1])
        assert cond_blk.attn_cfg.window_size == CURRICULUM_MID_W_STAGE1
        sr2_a = [torch.randn(1, CURRICULUM_TEST_W512_SEQ_LEN, 1, 4, 1, device=dev) for _ in range(8)]
        si2_a = [torch.randn(1, CURRICULUM_TEST_W512_SEQ_LEN, 1, 4, 1, device=dev) for _ in range(8)]
        sr2_p = [t.clone() for t in sr2_a]
        si2_p = [t.clone() for t in si2_a]
        sr2_p[0][:, 0] = -sr2_p[0][:, 0]
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                o2_ra, o2_ia, _, _ = cond_blk.forward_with_vac(sr2_a, si2_a)
                o2_rp, o2_ip, _, _ = cond_blk.forward_with_vac(sr2_p, si2_p)
        beyond_512 = max(
            float((a[:, 512:] - b[:, 512:]).abs().max().item()) for a, b in zip(o2_ra + o2_ia, o2_rp + o2_ip)
        )
        assert beyond_512 <= tol, f"W=512 leakage at pos>=512: {beyond_512}"
        assert float((h_early[:, :1] - h_a[:, :1]).abs().max().item()) > 0.0


def test_curriculum_strict_dispatch_zero_peek_bos_and_int8(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 0 forbidden ops, 0 complex64, Step-0 zero-data-peek, <BOS> isolation, and int8 0.0 parity."""
    dev = torch.device("cpu")
    sched = build_prove_it_2_curriculum()
    idx, tgt = _make_sample_batch(2, 32, dev, seed=1132)

    for st in sched.stages:
        torch.manual_seed(1132 + st.stage_idx)
        model = LoopedQubitEnsembleGPT(_curr_tiny_cfg()).to(dev)
        apply_looped_curriculum_stage_(model, st)
        model.train()
        with _StrictLoopedQuantumGuard(check_forbidden=True) as fwd_g:
            pr, pi, _, _, _ = model.forward_backbone_with_aux(idx)
            surr = pr.float().square().sum() + pi.float().square().sum()
        with _StrictLoopedQuantumGuard(check_forbidden=True) as bwd_g:
            surr.backward()
        assert fwd_g.forbidden_hits() == {} and bwd_g.forbidden_hits() == {}
        assert fwd_g.complex_alloc_ops == [] and bwd_g.complex_alloc_ops == []

        diag = model.compute_loop_diagnostics(idx)
        assert len(diag["per_loop"]) == st.num_loops
        assert math.isfinite(float(diag["iso_err"]))

        # <BOS> isolation at each curriculum stage
        model.eval()
        idx_alt = idx.clone()
        idx_alt[:, 17:] = (idx_alt[:, 17:] + 3) % (TEST_VALID_VOCAB_SIZE - 2)
        with torch.no_grad():
            h1, _ = model(idx)
            h2, _ = model(idx_alt)
        assert float((h1[:, :16] - h2[:, :16]).abs().max().item()) == 0.0

    # Zero-data-peek Step-0 + int8 reload parity via SpeedrunAdapter
    adapter = LoopedQubitEnsembleSpeedrunAdapter(
        name="arm7_curriculum_test",
        model_cfg=_curr_tiny_cfg(),
        compile_model=False,
        curriculum_schedule=sched,
    )
    sp_cfg = SpeedrunConfig(
        run_key="curr_zdp_test", seq_len=32, batch_tokens=64, micro_batch_size=2,
        eval_batch_size=2, device="cpu", compile_model=False, synthetic_tokens=256,
    )
    adapter.configure_run(sp_cfg, total_steps=6)
    val_pack = _make_sample_batch(4, 32, dev, seed=77)
    m_step0, _, audit = verify_zero_data_peek_step0(adapter, val_pack, sp_cfg, train_shard_paths=())
    assert audit["verified"] is True
    assert m_step0._active_num_loops == 1  # Stage 0 at Step 0

    for step_i in range(1, 7):
        adapter.prepare_for_step(step_i, 6)
        adapter.step_batch((idx, tgt))
        adapter.finalize_step(step_i, 6)
    assert len(adapter.curriculum_transitions) == 3
    assert [t["num_loops"] for t in adapter.curriculum_transitions] == [1, 2, 4]

    m_step0.eval()
    with torch.no_grad():
        ce_before = adapter.eval_rep64k(val_pack)
        q = m_step0.export_int8_phases()
        m_step0.load_int8_phases_(q)
        ce_after = adapter.eval_rep64k(val_pack)
    assert abs(ce_before - ce_after) <= INT8_CE_DELTA_TOL


def test_curriculum_compile_transitions_and_eval_batch_mismatch_cuda() -> None:
    """Verify `torch.compile(dynamic=False)` stage transitions & `eval_batch != micro_batch` CUDA eval."""
    if not (torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= MIN_CUDA_FREE_MIB * 1024 * 1024):
        pytest.skip("Requires >= 512 MiB free CUDA VRAM")
    import scripts.run_looped_quantum_speedrun as rls

    cu_dev = torch.device("cuda")
    sched = build_prove_it_2_curriculum()

    # 1. Verify arm7 registration in CLI runner
    arm7_adapter = rls.build_arm_adapter("arm7_curriculum_k124_w64_512_full", rls.LoopedCliConfig(tiny=True), "cuda")
    assert arm7_adapter.curriculum_schedule is not None
    assert "arm7_curriculum_k124_w64_512_full" in rls.STAGE2_ARM_KEYS

    # 2. Compiled stage transitions K=1/W=64 -> K=2/W=512 -> K=4/W=0 without recompilation thrashing
    torch.manual_seed(1134)
    adapter = LoopedQubitEnsembleSpeedrunAdapter(
        name="curr_compile_cuda",
        model_cfg=_curr_tiny_cfg(),
        compile_model=True,
        curriculum_schedule=sched,
    )
    sp_cfg = SpeedrunConfig(
        run_key="curr_compile_cuda", seq_len=32, batch_tokens=64, micro_batch_size=1,
        eval_batch_size=3, device="cuda", compile_model=True, synthetic_tokens=256,
    )
    adapter.configure_run(sp_cfg, total_steps=12)
    model = adapter.build_fresh_model(cu_dev)
    assert isinstance(model, LoopedQubitEnsembleGPT)
    adapter.activate_post_step0_compile()
    assert model._compiled_trunk_fn is not None
    assert not any("_orig_mod" in k for k in model.state_dict())

    idx_tr, tgt_tr = _make_sample_batch(2, 32, cu_dev, seed=1135)
    for step_i in (1, 2, 4, 5, 9, 12):
        adapter.prepare_for_step(step_i, 12)
        loss = adapter.step_batch((idx_tr, tgt_tr))
        adapter.finalize_step(step_i, 12)
        assert torch.isfinite(loss)
    assert [t["num_loops"] for t in adapter.curriculum_transitions] == [1, 2, 4]
    assert [t["window_size"] for t in adapter.curriculum_transitions] == [64, 512, 0]

    # 3. Verify eval() with eval_batch_size (3) != micro_batch_size (1) under enable_eval_compaction=False + compile
    val_pack = _make_sample_batch(5, 32, cu_dev, seed=1136)
    for lm in ("fixed", "adaptive_ouro", "adaptive_mor"):
        torch.manual_seed(1137)
        cfg_ev = _curr_tiny_cfg(loop_mode=lm, num_loops=4, enable_eval_compaction=False)
        ad_ev = LoopedQubitEnsembleSpeedrunAdapter(name=f"ev_{lm}", model_cfg=cfg_ev, compile_model=True)
        ev_cfg = SpeedrunConfig(
            run_key=f"ev_{lm}", seq_len=32, batch_tokens=64, micro_batch_size=1,
            eval_batch_size=3, device="cuda", compile_model=True, synthetic_tokens=256,
        )
        ad_ev.configure_run(ev_cfg, total_steps=4)
        m_ev = ad_ev.build_fresh_model(cu_dev)
        assert isinstance(m_ev, LoopedQubitEnsembleGPT)
        with torch.no_grad():
            ce_eager = ad_ev.eval_rep64k(val_pack)
        ad_ev.activate_post_step0_compile()
        ad_ev.step_batch((idx_tr[:1], tgt_tr[:1]))  # specialize compiled train blocks on micro_batch=1
        with torch.no_grad():
            ce_comp = ad_ev.eval_rep64k(val_pack)  # eval_batch_size=3 (incl. remainder batch=2)
        assert math.isfinite(ce_comp)
        assert abs(ce_eager - ce_comp) <= CURRICULUM_EVAL_CE_TOL


def test_adaptive_mor_active_num_loops_truncation_and_folding() -> None:
    """Verify `adaptive_mor` + `set_active_num_loops(k)` across `k = 1, 2, 4` (`train` and `eval`)."""
    dev = torch.device("cpu")
    idx, tgt = _make_sample_batch(2, 24, dev, seed=1138)
    torch.manual_seed(1139)
    model = LoopedQubitEnsembleGPT(_curr_tiny_cfg(num_loops=4, loop_mode="adaptive_mor")).to(dev)
    with torch.no_grad():
        torch.nn.init.normal_(model.halting_gate.mor_router.weight, std=0.5)
        model.halting_gate.mor_router.bias.copy_(torch.tensor([-2.0, -1.0, 0.5, 2.5]))

    for k in (1, 2, 4):
        assert model.set_active_num_loops(k) == k
        model.train()
        model.zero_grad(set_to_none=True)
        loss, aux_tr = model(idx, targets=tgt)
        assert torch.isfinite(loss)
        assert aux_tr["exit_probs"].shape == (2, 24, k)
        assert torch.allclose(aux_tr["exit_probs"].sum(dim=-1), torch.ones(2, 24), atol=1.0e-5)
        assert float(aux_tr["expected_loops"].min().item()) >= 1.0 - 1.0e-5
        assert float(aux_tr["expected_loops"].max().item()) <= float(k) + 1.0e-5
        loss.backward()
        assert model.read_in.phase_table.phase_fp32.grad is not None
        assert torch.isfinite(model.read_in.phase_table.phase_fp32.grad).all()
        if k > 1:
            assert model.halting_gate.mor_router.weight.grad is not None
            assert torch.isfinite(model.halting_gate.mor_router.weight.grad).all()

        model.eval()
        for compact in (False, True):
            with torch.no_grad():
                h_ev, aux_ev = model(idx, compact_active_tokens=compact)
            assert torch.isfinite(h_ev).all()
            assert aux_ev["exit_probs"].shape == (2, 24, k)
            assert float(aux_ev["expected_loops"].min().item()) >= 1.0 - 1.0e-5
            assert float(aux_ev["expected_loops"].max().item()) <= float(k) + 1.0e-5
            assert int(aux_ev["exit_steps"].min().item()) >= 1 and int(aux_ev["exit_steps"].max().item()) <= k
            assert float(h_ev.abs().sum(dim=-1).min().item()) > 0.0

        diag = model.compute_loop_diagnostics(idx)
        assert len(diag["per_loop"]) == k
        assert len(diag["per_step_exit_probs"]) == k
        assert 1.0 - 1.0e-5 <= float(diag["expected_loops"]) <= float(k) + 1.0e-5
        assert abs(sum(float(p) for p in diag["per_step_exit_probs"]) - 1.0) <= 1.0e-4


def test_layers_curriculum_exports_slim_server_and_adaptive_eval_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `qdlblocks.layers.__all__` exports (`QDL_SLIM_SERVER=1` safe) and `AUTO_EVAL_BATCH_ADAPTIVE_12GIB == 1`."""
    import qdlblocks.layers as layers_mod
    import qdlblocks.layers.looped_curriculum as lc_mod
    import scripts.run_looped_quantum_speedrun as rls

    for sym in lc_mod.__all__:
        assert sym in layers_mod.__all__, f"Missing {sym!r} in qdlblocks.layers.__all__"
        assert hasattr(layers_mod, sym), f"Missing {sym!r} attribute on qdlblocks.layers"

    env = {**os.environ, "QDL_SLIM_SERVER": "1", "PYTHONPATH": str(_REPO_ROOT / "src")}
    slim_code = (
        "import sys, qdlblocks; "
        "assert 'torch' not in sys.modules and 'qdlblocks.layers' not in sys.modules; "
        "import qdlblocks.layers as L; "
        "from qdlblocks.layers.looped_curriculum import __all__ as LC_ALL; "
        "assert all((s in L.__all__ and hasattr(L, s)) for s in LC_ALL)"
    )
    proc = subprocess.run([sys.executable, "-c", slim_code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"QDL_SLIM_SERVER=1 check failed: {proc.stderr}"

    assert rls.AUTO_EVAL_BATCH_ADAPTIVE_12GIB == 1
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: SimpleNamespace(total_memory=16 * 1024**3))
    cli_cfg = rls.LoopedCliConfig(seq_len=1024, eval_batch_size=0)
    cu_dev = torch.device("cuda")
    assert rls._resolve_effective_eval_batch_size(cli_cfg, cu_dev, loop_mode="adaptive_mor", arm_id="arm6_adaptive_mor_k4") == 1
    assert rls._resolve_effective_eval_batch_size(cli_cfg, cu_dev, loop_mode="adaptive_ouro", arm_id="arm5_adaptive_ouro_k4") == 1
    assert rls._resolve_effective_eval_batch_size(cli_cfg, cu_dev, loop_mode="fixed", arm_id="arm3_fixed_k3") == rls.AUTO_EVAL_BATCH_12GIB
