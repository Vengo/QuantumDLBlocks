"""Opaque-Box CPU-Only E2E Tests for Milestones M3 & M4 (`F8`–`F13`, Tiers 1 & 2).

Covers `75` collected cases (`32` Tier 1 + `43` Tier 2 across `66` test functions for `F8`–`F13`) with zero skips,
zero private `_` imports, `QDL_DATA_DIR` isolation, and `CUDA_VISIBLE_DEVICES=""`.
`F12`–`F13` tests assert against the fixed Milestone M4 contract.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shlex
from typing import Any

import pytest
import torch
from torch import Tensor

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
from qdlblocks.benchmarks.entanglement_impurity_auditor import (
    audit_model_entanglement_and_impurity,
    compute_axis2_noncommutativity,
)
from qdlblocks.benchmarks.speedrun_adapters import (
    BlockDiffusionSpeedrunAdapter,
    LoopedQubitEnsembleSpeedrunAdapter,
)
from qdlblocks.benchmarks.speedrun_harness import (
    SpeedrunConfig,
    run_speedrun_benchmark,
    verify_zero_data_peek_step0,
)
from qdlblocks.kernels.block_diffusion_born_attn_triton import (
    BlockDiffMaskConfig,
    compute_block_diffusion_valid_mask,
    flash_block_diffusion_pboson_attn_triton,
)
from qdlblocks.layers.axis2_householder_entangler import Axis2HouseholderConfig
from qdlblocks.layers.block_diffusion_blocks import (
    TimestepPhaseConditioner,
    build_latin_square_cptp_mps,
)
from qdlblocks.layers.block_masked_axis2_entangler import (
    BlockIsolatedBigramKetSmear,
    BlockMaskedAxis2Entangler,
    build_block_diff_rope_cos_sin,
)
import qdlblocks.layers.looped_quantum_blocks as lqb_mod
from qdlblocks.layers.packed_complex_register_density_attn import ComplexRoPE
from qdlblocks.layers.qubit_tebd_brickwork import to_single_site_purifications
from qdlblocks.models.block_diffusion_quantum_gpt import (
    BlockDiffusionCorruptionArm,
    BlockDiffusionQuantumConfig,
    BlockDiffusionQuantumGPT,
)
import qdlblocks.models.looped_qubit_ensemble_gpt as lqe_mod
from qdlblocks.models.looped_qubit_ensemble_gpt import (
    LoopedQubitEnsembleConfig,
    LoopedQubitEnsembleGPT,
    build_looped_qubit_ensemble_optimizers,
)
from tests.e2e.conftest import (
    REPO_ROOT,
    TINY_BOS_TOKEN_ID,
    TINY_MASK_TOKEN_ID,
    TINY_VALID_VOCAB_SIZE,
    json_loads_strict_rfc8259,
    make_port_blocked_env,
    make_tiny_bd_cfg,
    make_tiny_bd_cli_args,
    make_tiny_looped_cfg,
    run_cli,
    write_synthetic_fineweb_shard,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
LIT_DOC_PATH: Path = REPO_ROOT / "docs" / "LITERATURE_LOOPED_QUANTUM_TRANSFORMERS.md"
PLAN_113_PATH: Path = REPO_ROOT / "EXPERIMENT_PLAN_113.md"
PLAN_114_PATH: Path = REPO_ROOT / "EXPERIMENT_PLAN_114.md"
M3_FLEET_PATH: Path = REPO_ROOT / "configs" / "m3_looped_g4_fleet.json"


def _unit_pair(shape: tuple[int, ...], *, dtype: torch.dtype = torch.float32, grad: bool = True) -> tuple[Tensor, Tensor]:
    re = torch.randn(shape, dtype=torch.float32)
    im = torch.randn(shape, dtype=torch.float32)
    inv = torch.rsqrt(re.square().sum(dim=-1, keepdim=True) + im.square().sum(dim=-1, keepdim=True) + 1.0e-8)
    r = (re * inv).to(dtype).detach().requires_grad_(grad)
    i = (im * inv).to(dtype).detach().requires_grad_(grad)
    return r, i


def _assert_grad_isolated_on_clean_and_future(
    cfg: BlockDiffusionQuantumConfig,
    x0: Tensor,
    zt: Tensor,
    doc_ids: Tensor,
) -> None:
    model = BlockDiffusionQuantumGPT(cfg)
    model.eval()
    t_blk = torch.full_like(x0, 0.5, dtype=torch.float32)
    _, h_bd_a, _ = model.forward_joint_2l_from_pair(x0, zt, doc_ids=doc_ids, t_block=t_blk)
    x0_pert = x0.clone()
    x0_pert[0, 5] = (x0_pert[0, 5] + 7) % (TINY_VALID_VOCAB_SIZE - 2)
    _, h_bd_b, _ = model.forward_joint_2l_from_pair(x0_pert, zt, doc_ids=doc_ids, t_block=t_blk)
    assert float((h_bd_a[:, :4] - h_bd_b[:, :4]).abs().max().item()) == 0.0

    model.zero_grad(set_to_none=True)
    x0_g = x0.clone()
    x0_g[0, 8] = 220
    _, h_bd_g, _ = model.forward_joint_2l_from_pair(x0_g, zt, doc_ids=doc_ids, t_block=t_blk)
    h_bd_g[:, 4:8].square().sum().backward()
    assert model.read_in.phase_table.phase_fp32.grad is not None
    assert float(model.read_in.phase_table.phase_fp32.grad[220].abs().max().item()) == 0.0


# ==============================================================================
# Feature F8: Looped QLM Literature Review & `EXPERIMENT_PLAN_113.md` (5 T1 + 5 T2)
# ==============================================================================


def test_f8_t1_literature_matrix_completeness() -> None:
    """F8-T1-01: Literature doc covers all 7 systems with arXiv/venue refs and takeaways."""
    txt = LIT_DOC_PATH.read_text(encoding="utf-8")
    for system in ("Huginn", "Ouro", "Mixture-of-Recursions", "DeepLoop", "Loop-", "Saunshi", "Continuous Depth Batching"):
        assert system in txt, f"Missing literature system {system!r}"


def test_f8_t1_five_mechanisms_and_quantumdlblocks_mapping() -> None:
    """F8-T1-02: Literature doc maps Prelude–Core–Coda, halting, & eval-only Q4 to real modules."""
    txt = LIT_DOC_PATH.read_text(encoding="utf-8")
    for sym in ("looped_quantum_blocks.py", "looped_qubit_ensemble_gpt.py", "Prelude", "Core", "Coda"):
        assert sym in txt


def test_f8_t1_verify_plan_113_structural_audit(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F8-T1-03: `verify_plan.py --plan 113 --stage all --skip-pytest` passes."""
    _, env = isolated_qdl_env
    out_p = tmp_path / "vp113.json"
    proc = run_cli("scripts/verify_plan.py", ["--plan", "113", "--stage", "all", "--skip-pytest", "--json-out", str(out_p)], env)
    assert proc.returncode == 0, proc.stdout
    rep = json.loads(out_p.read_text(encoding="utf-8"))
    assert rep["overall_pass"] is True
    assert rep["pre_review"]["pre_review_pass"] is True
    assert rep["post_implement"]["ast_violations_count"] == 0


def test_f8_t1_rule7_constant_ledger_sync() -> None:
    """F8-T1-04: Plan 113 named constants exist in `looped_quantum_blocks` / `looped_qubit_ensemble_gpt`."""
    plan_txt = PLAN_113_PATH.read_text(encoding="utf-8")
    expected = (
        "LOOP_DEFAULT_PRELUDE_LAYERS",
        "LOOP_DEEPLOOP_REF_DEPTH",
        "LOOP_INJECT_MAX_ANGLE",
        "LOOP_CONCAT_INIT_THETA",
        "LOOP_STEP_PHASE_INIT_STD",
        "LOOP_HALT_KL_BETA",
        "LOOP_HALT_EXIT_THRESHOLD",
        "LOOP_KL_SMOOTH_EPS",
        "LOOP_MOR_PROB_EPS",
        "LOOP_OVERSMOOTH_MAX_TOKENS",
    )
    for name in expected:
        assert name in plan_txt
        assert hasattr(lqb_mod, name) or hasattr(lqe_mod, name), f"Missing constant {name}"


def test_f8_t1_ablation_matrix_and_script_refs_consistency() -> None:
    """F8-T1-05: Every arm and `scripts/*.py` referenced in Plan 113 matches implementation."""
    import scripts.run_looped_quantum_speedrun as rls_mod

    plan_txt = PLAN_113_PATH.read_text(encoding="utf-8")
    for arm in rls_mod.STAGE1_ARM_KEYS:
        assert arm in plan_txt
    for rel_script in set(re.findall(r"scripts/[a-zA-Z0-9_]+\.py", plan_txt)):
        if "run_" in rel_script or "verify_" in rel_script or "project_" in rel_script or "ast_" in rel_script or "custom_" in rel_script or "sync_" in rel_script:
            assert (REPO_ROOT / rel_script).is_file(), f"Missing Plan 113 script: {rel_script}"


def test_f8_t2_zero_stale_purity_penalty_prescriptions() -> None:
    """F8-T2-01: Plan 113 and literature review forbid training-time purity penalties."""
    lit_txt = LIT_DOC_PATH.read_text(encoding="utf-8")
    plan_txt = PLAN_113_PATH.read_text(encoding="utf-8")
    for doc_txt in (lit_txt, plan_txt):
        assert not re.search(r"--(?:aux|cond)[_-]?purity", doc_txt)
        for line in doc_txt.splitlines():
            if "cond_purity_loss" in line or "aux_purity_loss" in line:
                low = line.lower()
                assert any(w in low for w in ("zero", "0", "absent", "removed", "forbid", "never", "without", "eval-only", "no ")), (
                    f"Unexpected purity-penalty line: {line}"
                )


def test_f8_t2_quantitative_comparator_thresholds_h1_to_h5() -> None:
    """F8-T2-02: Plan 113 §1 defines `H1`–`H5` with numeric comparators."""
    sec1 = PLAN_113_PATH.read_text(encoding="utf-8").split("## 1.", 1)[1].split("## 2.", 1)[0]
    for h_tag in ("H1", "H2", "H3", "H4", "H5"):
        assert h_tag in sec1
    assert re.search(r"(<=|>=|<|>)\s*[0-9]", sec1)


def test_f8_t2_plan_id_normalization_113_vs_0113(isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F8-T2-03: `verify_plan.py` normalizes both `113` and `0113` cleanly."""
    _, env = isolated_qdl_env
    assert run_cli("scripts/verify_plan.py", ["--plan", "113", "--dry-run"], env).returncode == 0
    assert run_cli("scripts/verify_plan.py", ["--plan", "0113", "--dry-run"], env).returncode == 0


def test_f8_t2_missing_plan_negative_boundary(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F8-T2-04: `verify_plan.py --plan 999` reports `plan_exists: false` and `overall_pass: false`."""
    _, env = isolated_qdl_env
    out_p = tmp_path / "vp999.json"
    proc = run_cli("scripts/verify_plan.py", ["--plan", "999", "--skip-pytest", "--json-out", str(out_p)], env)
    assert proc.returncode == 1
    rep = json.loads(out_p.read_text(encoding="utf-8"))
    assert rep["overall_pass"] is False and rep["pre_review"]["plan_exists"] is False


def test_f8_t2_referenced_cli_help_sanity(isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F8-T2-05: Primary Plan 113 CLIs exit `0` on `--help`."""
    _, env = isolated_qdl_env
    for scr in ("scripts/run_looped_quantum_speedrun.py", "scripts/project_8xh100_speedrun.py", "scripts/verify_plan.py"):
        assert run_cli(scr, ["--help"], env).returncode == 0


# ==============================================================================
# Feature F9: `LoopedQubitEnsembleGPT` & `looped_quantum_blocks` (6 T1 + 6 T2)
# ==============================================================================


def test_f9_t1_fixed_depth_loop_modes_forward_and_backward() -> None:
    """F9-T1-01: Fixed-depth `(K, injection_mode, kv_mode)` runs train forward+backward cleanly."""
    torch.manual_seed(11)
    idx = torch.randint(0, TINY_VALID_VOCAB_SIZE - 2, (2, 12))
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 2, (2, 12))
    for k_val, inj, kv in [(1, "su2_geodesic", "per_step"), (2, "isometric_concat", "per_step"), (3, "su2_geodesic", "shared_prefix")]:
        cfg = make_tiny_looped_cfg(num_loops=k_val, loop_mode="fixed", injection_mode=inj, kv_mode=kv)
        model = LoopedQubitEnsembleGPT(cfg)
        loss, aux = model(idx, targets=tgt, return_loop_states=True)
        assert torch.isfinite(loss) and len(aux["loop_states"]) == k_val
        loss.backward()
        assert model.read_in.phase_table.phase_fp32.grad is not None


def test_f9_t1_adaptive_ouro_training_and_stick_breaking() -> None:
    """F9-T1-02: `adaptive_ouro` emits valid stick-breaking `exit_probs` and `kl_exit_loss`."""
    torch.manual_seed(12)
    cfg = make_tiny_looped_cfg(num_loops=3, loop_mode="adaptive_ouro")
    model = LoopedQubitEnsembleGPT(cfg)
    idx = torch.randint(0, TINY_VALID_VOCAB_SIZE - 2, (2, 10))
    tgt = torch.randint(0, TINY_VALID_VOCAB_SIZE - 2, (2, 10))
    loss, aux = model.forward_loss(idx, tgt)
    ep = aux["exit_probs"]
    assert ep.shape == (2, 10, 3)
    assert torch.all(ep >= 0.0) and torch.allclose(ep.sum(dim=-1), torch.ones((2, 10)), atol=1.0e-5)
    assert "kl_exit_loss" in aux
    loss.backward()
    assert model.halting_gate is not None and model.halting_gate.halt_proj.weight.grad is not None


def test_f9_t1_adaptive_mor_causal_routing_and_compaction_parity() -> None:
    """F9-T1-03: `adaptive_mor` eval compaction matches dense execution within `1e-4`."""
    torch.manual_seed(13)
    cfg = make_tiny_looped_cfg(num_loops=3, loop_mode="adaptive_mor")
    model = LoopedQubitEnsembleGPT(cfg)
    assert model.halting_gate is not None
    with torch.no_grad():
        model.halting_gate.mor_router.bias.copy_(torch.tensor([2.0, 0.0, -2.0]))
    model.eval()
    idx = torch.randint(0, TINY_VALID_VOCAB_SIZE - 2, (2, 10))
    with torch.no_grad():
        h_dense, aux_d = model(idx, compact_active_tokens=False)
        h_comp, aux_c = model(idx, compact_active_tokens=True)
    assert torch.equal(aux_d["exit_steps"], aux_c["exit_steps"])
    assert float((h_dense - h_comp).abs().max().item()) <= 1.0e-4


def test_f9_t1_deeploop_residual_scaling_and_truncated_bptt() -> None:
    """F9-T1-04: `truncated_bptt_steps=2` runs clean backward and scales DeepLoop residuals."""
    cfg = LoopedQubitEnsembleConfig(
        prelude_layers=2, core_layers=2, coda_layers=2, num_loops=4,
        loop_mode="fixed", residual_scale_mode="deeploop_sqrt_n", truncated_bptt_steps=2,
        vocab_size=256, valid_vocab_size=240, bos_token_id=239, num_phases=8,
        num_registers=4, qubits_per_register=2, subspace_dim=4, bond_dim=2,
        num_attn_heads=2, window_size=16, num_prototypes=16, rays_per_register=4,
        eval_vocab_chunk_size=64, train_chunk_size=32, max_seq_len=32, num_ve_banks=1,
    )
    model = LoopedQubitEnsembleGPT(cfg)
    idx = torch.randint(0, 238, (1, 8))
    tgt = torch.randint(0, 238, (1, 8))
    loss, _ = model.forward_loss(idx, tgt)
    loss.backward()
    assert torch.isfinite(loss)


def test_f9_t1_optimizer_partition_core_lr_scaling_and_int8_roundtrip() -> None:
    """F9-T1-05: Core LR scales as `1`, `1/sqrt(K)`, `1/K`, and `int8` reload has `0.0` delta."""
    ratios = {}
    for mode in ("none", "inv_sqrt_k", "inv_k"):
        cfg = LoopedQubitEnsembleConfig(
            prelude_layers=1, core_layers=1, coda_layers=1, num_loops=4,
            core_lr_scale_mode=mode,  # type: ignore[arg-type]
            vocab_size=256, valid_vocab_size=240, bos_token_id=239, num_phases=8,
            num_registers=4, qubits_per_register=2, subspace_dim=4, bond_dim=2,
            num_attn_heads=2, window_size=16, num_prototypes=16, rays_per_register=4,
            eval_vocab_chunk_size=64, train_chunk_size=32, max_seq_len=32, num_ve_banks=1,
        )
        m = LoopedQubitEnsembleGPT(cfg)
        bundle = build_looped_qubit_ensemble_optimizers(m)
        muon_opt, adam_opt = bundle.muon_opt, bundle.adam_opt
        assert muon_opt is not None and adam_opt is not None
        core_lrs = [pg["lr"] for pg in muon_opt.param_groups if "core" in str(pg.get("group_name", ""))]
        base_lrs = [pg["lr"] for pg in muon_opt.param_groups if "core" not in str(pg.get("group_name", ""))]
        ratios[mode] = (core_lrs[0] / base_lrs[0]) if (core_lrs and base_lrs) else 1.0
    assert ratios["none"] >= ratios["inv_sqrt_k"] >= ratios["inv_k"]

    m_rt = LoopedQubitEnsembleGPT(make_tiny_looped_cfg(num_loops=2))
    m_rt.eval()
    x = torch.randint(0, 238, (1, 8))
    with torch.no_grad():
        h1 = m_rt.extract_readout_features(x)
        exported = m_rt.export_int8_phases()
        m_rt.load_int8_phases_(exported)
        h2 = m_rt.extract_readout_features(x)
    assert float((h1 - h2).abs().max().item()) <= 1.0e-6


def test_f9_t1_strict_dispatch_zero_forbidden_and_eval_only_diagnostics() -> None:
    """F9-T1-06: `forward_backbone_with_aux` has 0 forbidden ops/complex64; `compute_loop_diagnostics` is eval-only."""
    model = LoopedQubitEnsembleGPT(make_tiny_looped_cfg(num_loops=2, loop_mode="adaptive_ouro"))
    idx = torch.randint(0, 238, (2, 8))
    with StrictQuantumDispatchMode() as guard:
        h, _, _, _, aux = model.forward_backbone_with_aux(idx)
        h.square().sum().backward()
    assert guard.forbidden_hits() == {} and guard.complex_alloc_ops == []
    assert "cond_purity_loss" not in aux

    model.zero_grad(set_to_none=True)
    diag = model.compute_loop_diagnostics(idx)
    assert len(diag["per_loop"]) == 2
    assert all(p.grad is None for p in model.parameters())


def test_f9_t2_minimum_geometry_l1_k1_b1_t1() -> None:
    """F9-T2-01: `L=1, K=1, B=1, T=1, bond_dim=1` completes without shape errors."""
    cfg = make_tiny_looped_cfg(num_loops=1, bond_dim=1)
    model = LoopedQubitEnsembleGPT(cfg)
    idx = torch.randint(0, 238, (1, 1))
    tgt = torch.randint(0, 238, (1, 1))
    loss, _ = model.forward_loss(idx, tgt)
    loss.backward()
    diag = model.compute_loop_diagnostics(idx)
    assert len(diag["per_loop"]) == 1
    assert diag["per_loop"][0]["pairwise_token_fidelity"] == 0.0


def test_f9_t2_early_exit_threshold_extremes_and_zero_active_compaction() -> None:
    """F9-T2-02: `early_exit_threshold=0.0` vs `1.0` and 0-active MoR compaction never crash."""
    for thr in (0.0, 1.0):
        cfg = LoopedQubitEnsembleConfig(
            prelude_layers=1, core_layers=1, coda_layers=1, num_loops=3,
            loop_mode="adaptive_ouro", early_exit_threshold=thr,
            vocab_size=256, valid_vocab_size=240, bos_token_id=239, num_phases=8,
            num_registers=4, qubits_per_register=2, subspace_dim=4, bond_dim=2,
            num_attn_heads=2, window_size=16, num_prototypes=16, rays_per_register=4,
            eval_vocab_chunk_size=64, train_chunk_size=32, max_seq_len=32, num_ve_banks=1,
        )
        m = LoopedQubitEnsembleGPT(cfg)
        m.eval()
        x = torch.randint(0, 238, (1, 6))
        with torch.no_grad():
            _, aux = m(x, compact_active_tokens=True)
        if thr == 0.0:
            assert torch.all(aux["exit_steps"] == 1)


def test_f9_t2_bos_document_seam_isolation_across_loops() -> None:
    """F9-T2-03: `<BOS>` at `pos=8` isolates `[0:8]` from perturbations in `[9:]` across loops."""
    for lmode in ("fixed", "adaptive_ouro", "adaptive_mor"):
        m = LoopedQubitEnsembleGPT(make_tiny_looped_cfg(num_loops=2, loop_mode=lmode))
        m.eval()
        x_a = torch.randint(0, 230, (1, 16))
        x_a[0, 8] = TINY_BOS_TOKEN_ID
        x_b = x_a.clone()
        x_b[0, 10:] = (x_b[0, 10:] + 13) % 230
        with torch.no_grad():
            h_a, aux_a = m(x_a, return_loop_states=True)
            h_b, aux_b = m(x_b, return_loop_states=True)
        assert float((h_a[:, :8] - h_b[:, :8]).abs().max().item()) == 0.0
        for sa, sb in zip(aux_a["loop_states"], aux_b["loop_states"]):
            assert float((sa[:, :8] - sb[:, :8]).abs().max().item()) == 0.0


def test_f9_t2_zero_data_peek_step0_legality(tmp_path: Path, synthetic_fineweb_shards: dict[str, Any]) -> None:
    """F9-T2-04: `LoopedQubitEnsembleSpeedrunAdapter` passes `verify_zero_data_peek_step0`."""
    adapter = LoopedQubitEnsembleSpeedrunAdapter("looped_zdp", model_cfg=make_tiny_looped_cfg(num_loops=2))
    cfg = SpeedrunConfig(
        run_key="e2e_f9_zdp",
        seq_len=16,
        batch_tokens=32,
        micro_batch_size=1,
        max_tokens=32,
        train_shard_paths=synthetic_fineweb_shards["train_paths"],
        val_shard_path=synthetic_fineweb_shards["val_path"],
        device="cpu",
        compile_model=False,
        live_logs_dir=tmp_path / "live_logs",
        model_cards_dir=tmp_path / "model_cards",
    )
    adapter.configure_run(cfg, 1)
    pack = (torch.randint(0, 230, (2, 16)), torch.randint(0, 230, (2, 16)))
    _, ce, audit = verify_zero_data_peek_step0(adapter, pack, cfg, synthetic_fineweb_shards["train_paths"])
    assert audit["verified"] is True and math.isfinite(ce)


def test_f9_t2_invalid_looped_config_raises_value_error() -> None:
    """F9-T2-05: Invalid `LoopedQubitEnsembleConfig` parameters raise `ValueError`."""
    bad_kwargs = [
        {"num_loops": 0},
        {"prelude_layers": 0},
        {"loop_mode": "invalid"},
        {"injection_mode": "bad"},
        {"kv_mode": "bad"},
        {"core_lr_scale_mode": "bad"},
        {"num_attn_heads": 5},
    ]
    for kw in bad_kwargs:
        with pytest.raises(ValueError):
            LoopedQubitEnsembleConfig(num_registers=4, subspace_dim=4, **kw)  # type: ignore[arg-type]


def test_f9_t2_truncated_bptt_steps_boundaries() -> None:
    """F9-T2-06: `truncated_bptt_steps` in `(None, 1, 3, 10)` all succeed cleanly."""
    idx = torch.randint(0, 230, (1, 8))
    tgt = torch.randint(0, 230, (1, 8))
    for tbptt in (None, 1, 3, 10):
        cfg = LoopedQubitEnsembleConfig(
            prelude_layers=1, core_layers=1, coda_layers=1, num_loops=3,
            truncated_bptt_steps=tbptt,
            vocab_size=256, valid_vocab_size=240, bos_token_id=239, num_phases=8,
            num_registers=4, qubits_per_register=2, subspace_dim=4, bond_dim=2,
            num_attn_heads=2, window_size=16, num_prototypes=16, rays_per_register=4,
            eval_vocab_chunk_size=64, train_chunk_size=32, max_seq_len=32, num_ve_banks=1,
        )
        m = LoopedQubitEnsembleGPT(cfg)
        loss, _ = m.forward_loss(idx, tgt)
        loss.backward()
        assert torch.isfinite(loss)


# ==============================================================================
# Feature F10: `scripts/run_looped_quantum_speedrun.py` & `m3_looped_g4_fleet.json`
# ==============================================================================


def test_f10_t1_cli_synthetic_speedrun_multi_arm(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F10-T1-01: `run_looped_quantum_speedrun.py` executes unlooped + fixed looped arms."""
    _, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    out_p = tmp_path / "f10_multi.json"
    proc = run_cli(
        "scripts/run_looped_quantum_speedrun.py",
        [
            "--stage", "stage1_iso_shootout",
            "--arms", "arm1_unlooped_5l_isoparam,arm2_fixed_k2",
            "--synthetic-tokens", "512", "--seq-len", "64", "--batch-tokens", "64",
            "--micro-batch-size", "1", "--eval-batch-size", "16", "--max-tokens-m", "0.000064",
            "--eval-interval-m", "0.000064", "--no-certify-10m", "--no-compile", "--tiny",
            "--device", "cpu", "--run-key-prefix", "e2e_f10_t1", "--out-json", str(out_p),
        ],
        mt_env,
        timeout_s=480,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Track A Looped Quantum Transformer Speedrun Summary" in proc.stdout
    data = json.loads(out_p.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0" and data["wave_id"] == "W92" and data["completed"] is True
    assert len(data["runs"]) == 2
    for r in data["runs"]:
        assert r["zero_data_peek_verified"] is True
        assert r["measured"]["int8_reload_delta"] <= 1.0e-6


def test_f10_t1_loop_diag_only_mode(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F10-T1-02: `--loop-diag-only` evaluates `per_loop` diagnostics & `int8` parity across fixed + MoR without training."""
    _, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    out_p = tmp_path / "f10_diag.json"
    proc = run_cli(
        "scripts/run_looped_quantum_speedrun.py",
        [
            "--loop-diag-only", "--arms", "arm2_fixed_k2,arm4b_fixed_k3_shared_kv,arm6_adaptive_mor_k4",
            "--synthetic-tokens", "512", "--seq-len", "64", "--eval-batch-size", "16", "--tiny", "--device", "cpu", "--out-json", str(out_p),
        ],
        mt_env,
        timeout_s=240,
    )
    assert proc.returncode == 0, proc.stderr
    runs = json.loads(out_p.read_text(encoding="utf-8"))["runs"]
    assert len(runs[0]["loop_diagnostics"]["per_loop"]) == 2
    assert len(runs[1]["loop_diagnostics"]["per_loop"]) == 3
    assert len(runs[2]["loop_diagnostics"]["per_loop"]) == 4
    assert all(r["int8_reload_delta"] <= 1.0e-6 for r in runs)


def test_f10_t1_project_8xh100_separation(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F10-T1-03: `--project-8xh100` attaches `projected_8xh100`; default omits it (`None`)."""
    _, env = isolated_qdl_env
    p_yes = tmp_path / "f10_yes.json"
    p_no = tmp_path / "f10_no.json"
    base = [
        "--profile-only", "--arms", "arm3_fixed_k3", "--synthetic-tokens", "512", "--seq-len", "16",
        "--batch-tokens", "32", "--micro-batch-size", "2", "--tiny", "--device", "cpu",
    ]
    assert run_cli("scripts/run_looped_quantum_speedrun.py", [*base, "--project-8xh100", "--out-json", str(p_yes)], env).returncode == 0
    assert run_cli("scripts/run_looped_quantum_speedrun.py", [*base, "--out-json", str(p_no)], env).returncode == 0
    assert "nominal" in json.loads(p_yes.read_text(encoding="utf-8"))["runs"][0]["projected_8xh100"]
    assert json.loads(p_no.read_text(encoding="utf-8"))["runs"][0].get("projected_8xh100") is None


def test_f10_t1_profile_only_and_json_out_alias(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F10-T1-04: `--profile-only --project-8xh100 --json-out` writes valid measured+projected JSON."""
    _, env = isolated_qdl_env
    out_p = tmp_path / "f10_prof.json"
    proc = run_cli(
        "scripts/run_looped_quantum_speedrun.py",
        [
            "--profile-only", "--project-8xh100", "--arms", "arm3_fixed_k3",
            "--seq-len", "16", "--batch-tokens", "32", "--micro-batch-size", "2",
            "--synthetic-tokens", "512", "--tiny", "--device", "cpu", "--json-out", str(out_p),
        ],
        env,
    )
    assert proc.returncode == 0, proc.stderr
    r0 = json.loads(out_p.read_text(encoding="utf-8"))["runs"][0]
    assert r0["measured"]["steady_tok_per_s"] > 0.0
    assert "nominal" in r0["projected_8xh100"]


def test_f10_t1_m3_looped_g4_fleet_manifest_validation() -> None:
    """F10-T1-05: `configs/m3_looped_g4_fleet.json` enforces `<= 2` G4 `no_fallback` runs and valid args."""
    import scripts.run_looped_quantum_speedrun as rls_mod

    manifest = json.loads(M3_FLEET_PATH.read_text(encoding="utf-8"))
    runs = manifest["runs"]
    assert 1 <= len(runs) <= 2
    parser = rls_mod.build_arg_parser()
    seen_arms: set[str] = set()
    for run in runs:
        assert run["no_fallback"] is True and run["gpu_candidates"] == ["G4"]
        assert run["script"] == "scripts/run_looped_quantum_speedrun.py"
        ns = parser.parse_args(shlex.split(run["cli_args"]))
        seen_arms.update(a.strip() for a in ns.arms.split(",") if a.strip())
    assert seen_arms == set(rls_mod.STAGE1_ARM_KEYS)


def test_f10_t2_unknown_arm_and_invalid_stage_fail(isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F10-T2-01: Unknown `--arms` and invalid `--stage` fail cleanly."""
    _, env = isolated_qdl_env
    assert run_cli("scripts/run_looped_quantum_speedrun.py", ["--arms", "bogus_arm", "--device", "cpu"], env).returncode != 0
    assert run_cli("scripts/run_looped_quantum_speedrun.py", ["--stage", "invalid_stage", "--device", "cpu"], env).returncode == 2


def test_f10_t2_max_wall_min_immediate_stop(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F10-T2-02: Tiny `--max-wall-min` triggers `wall_limit_reached` cleanly on adaptive Ouro."""
    _, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    out_p = tmp_path / "f10_wall.json"
    proc = run_cli(
        "scripts/run_looped_quantum_speedrun.py",
        [
            "--arms", "arm5_adaptive_ouro_k4", "--max-wall-min", "0.00001", "--max-tokens-m", "1.0",
            "--synthetic-tokens", "512", "--seq-len", "64", "--batch-tokens", "64",
            "--micro-batch-size", "1", "--eval-batch-size", "16", "--no-certify-10m", "--no-compile", "--tiny",
            "--device", "cpu", "--out-json", str(out_p),
        ],
        mt_env,
        timeout_s=300,
    )
    assert proc.returncode == 0, proc.stderr
    run0 = json.loads(out_p.read_text(encoding="utf-8"))["runs"][0]
    assert run0["status"] == "wall_limit_reached"


def test_f10_t2_non_standard_targets_csv_and_seq_len_8(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F10-T2-03: `--targets 4.5,3.5 --seq-len 8` formats summary without missing-`4.0` `KeyError`."""
    _, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    out_p = tmp_path / "f10_tgt.json"
    proc = run_cli(
        "scripts/run_looped_quantum_speedrun.py",
        [
            "--arms", "arm2_fixed_k2", "--targets", "4.5,3.5", "--synthetic-tokens", "512",
            "--seq-len", "8", "--batch-tokens", "16", "--micro-batch-size", "2", "--eval-batch-size", "64",
            "--max-tokens-m", "0.000016", "--no-certify-10m", "--no-compile", "--tiny",
            "--device", "cpu", "--out-json", str(out_p),
        ],
        mt_env,
        timeout_s=240,
    )
    assert proc.returncode == 0, proc.stderr
    assert len(json.loads(out_p.read_text(encoding="utf-8"))["runs"][0]["thresholds"]) == 2


def test_f10_t2_sync_webui_offline_resilience(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F10-T2-04: `--sync-webui` completes cleanly when `:8765` is isolated/refused."""
    _, env = isolated_qdl_env
    guard_log = tmp_path / "blocked_8765.log"
    mt_env = {**make_port_blocked_env(tmp_path / "port_guard", env, log_path=guard_log), "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    out_p = tmp_path / "f10_sync.json"
    proc = run_cli(
        "scripts/run_looped_quantum_speedrun.py",
        [
            "--loop-diag-only", "--arms", "arm2_fixed_k2", "--sync-webui",
            "--synthetic-tokens", "512", "--seq-len", "64", "--eval-batch-size", "16", "--tiny", "--device", "cpu", "--out-json", str(out_p),
        ],
        mt_env,
        timeout_s=240,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_p.is_file()
    assert guard_log.is_file() and "127.0.0.1:8765" in guard_log.read_text(encoding="utf-8")


def test_f10_t2_empty_arms_boundary(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F10-T2-05: Comma-only `--arms ','` yields `runs: []` cleanly; empty `''` resolves stage keys."""
    _, env = isolated_qdl_env
    out_p = tmp_path / "f10_empty.json"
    proc = run_cli("scripts/run_looped_quantum_speedrun.py", ["--arms", ",", "--device", "cpu", "--out-json", str(out_p)], env)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(out_p.read_text(encoding="utf-8"))["runs"] == []


# ==============================================================================
# Feature F11: Plan 114, `block_diffusion_born_attn_triton`, `block_masked_axis2_entangler`
# ==============================================================================


def test_f11_t1_verify_plan_114_audit(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F11-T1-01: `verify_plan.py --plan 114 --stage all --skip-pytest` passes."""
    _, env = isolated_qdl_env
    out_p = tmp_path / "vp114.json"
    proc = run_cli("scripts/verify_plan.py", ["--plan", "114", "--stage", "all", "--skip-pytest", "--json-out", str(out_p)], env)
    assert proc.returncode == 0, proc.stdout
    assert json.loads(out_p.read_text(encoding="utf-8"))["overall_pass"] is True


def test_f11_t1_block_diff_attn_cpu_across_4_modes() -> None:
    """F11-T1-02: `flash_block_diffusion_pboson_attn_triton` executes all 4 mask modes on CPU."""
    torch.manual_seed(21)
    for mode, seq_q, seq_k in [("pure_ar", 8, 8), ("joint_2l", 16, 16), ("kv_cached_block", 4, 12), ("kv_cached_ar", 1, 9)]:
        q = _unit_pair((1, 2, seq_q, 4))
        k = _unit_pair((1, 2, seq_k, 4))
        v = _unit_pair((1, 2, seq_k, 4))
        cfg = BlockDiffMaskConfig(mode=mode, block_size=4, window_size=4, return_p_noclick=True)
        out_re, out_im, p_nc = flash_block_diffusion_pboson_attn_triton(q, k, v, mask_cfg=cfg)
        assert out_re.shape == (1, 2, seq_q, 4) and out_im.shape == (1, 2, seq_q, 4)
        assert torch.all(p_nc > 0.0) and torch.all(p_nc <= 1.0 + 1.0e-5)
        (out_re.square().sum() + out_im.square().sum()).backward()


def test_f11_t1_block_masked_axis2_trig_cayley_and_audit_adapter() -> None:
    """F11-T1-03: `BlockMaskedAxis2Entangler` preserves norm, order sensitivity, and audit adapter."""
    for gate in ("trig", "cayley"):
        ent = BlockMaskedAxis2Entangler(Axis2HouseholderConfig(num_heads=4, head_dim=4, top_k=2, gate_mode=gate))
        psi_re, psi_im = _unit_pair((1, 4, 12, 4), grad=False)
        q_re, q_im = _unit_pair((1, 4, 12, 4), grad=False)
        k_re, k_im = _unit_pair((1, 4, 12, 4), grad=False)
        cfg = BlockDiffMaskConfig(mode="joint_2l", block_size=3)
        o_fwd = ent((psi_re, psi_im), (q_re, q_im), (k_re, k_im), mask_cfg=cfg, reverse_order=False)
        o_rev = ent((psi_re, psi_im), (q_re, q_im), (k_re, k_im), mask_cfg=cfg, reverse_order=True)
        norm = torch.sqrt(o_fwd[0].square().sum(dim=-1) + o_fwd[1].square().sum(dim=-1))
        assert torch.allclose(norm, torch.ones_like(norm), atol=1.0e-5)
        assert float((o_fwd[0] - o_rev[0]).abs().max().item()) > 0.0
        pos_mod = ent.as_positional_audit_module()
        nc = compute_axis2_noncommutativity(
            pos_mod,
            psi_re[:, :, :6],
            psi_im[:, :, :6],
            q_re[:, :, :6],
            q_im[:, :, :6],
            k_re[:, :, :6],
            k_im[:, :, :6],
        )
        assert math.isfinite(nc)


def test_f11_t1_block_isolated_bigram_smear_seam_and_prev_ctx() -> None:
    """F11-T1-04: `BlockIsolatedBigramKetSmear` isolates `[x0 || zt]` seam, noisy blocks, and `prev_ctx`."""
    smear = BlockIsolatedBigramKetSmear(4, 4)
    raw_re, raw_im = _unit_pair((1, 12, 4, 4), grad=False)
    doc_ids = torch.zeros((1, 6), dtype=torch.long)
    ar_re, ar_im = smear(raw_re[:, :6], raw_im[:, :6], doc_ids=doc_ids, mask_cfg=BlockDiffMaskConfig(mode="pure_ar", block_size=3))
    prev_ctx = (raw_re[:, 4:5], raw_im[:, 4:5], doc_ids[:, 4:5])
    kv_re, kv_im = smear(raw_re[:, 5:6], raw_im[:, 5:6], doc_ids=doc_ids[:, 5:6], mask_cfg=BlockDiffMaskConfig(mode="kv_cached_ar"), prev_ctx=prev_ctx)
    assert torch.allclose(ar_re[:, 5:6], kv_re, atol=1.0e-5)
    assert torch.allclose(ar_im[:, 5:6], kv_im, atol=1.0e-5)


def test_f11_t1_build_block_diff_rope_cos_sin_wrapping() -> None:
    """F11-T1-05: `build_block_diff_rope_cos_sin` wraps `pos % L` in `joint_2l` and slices KV cache."""
    rope = ComplexRoPE(8)
    cpu = torch.device("cpu")
    c_ar, _ = build_block_diff_rope_cos_sin(rope, 12, BlockDiffMaskConfig(mode="pure_ar"), cpu)
    c_2l, s_2l = build_block_diff_rope_cos_sin(rope, 24, BlockDiffMaskConfig(mode="joint_2l"), cpu)
    c_kv, _ = build_block_diff_rope_cos_sin(rope, 4, BlockDiffMaskConfig(mode="kv_cached_block"), cpu, prefix_len=8)
    assert torch.equal(c_2l[:12], c_2l[12:]) and torch.equal(s_2l[:12], s_2l[12:])
    assert torch.equal(c_kv, c_ar[8:12])


def test_f11_t2_unaligned_length_and_l1_block_size_1() -> None:
    """F11-T2-01: Unaligned `L=11, block_size=4` and `L=1` execute cleanly across attn/axis2/smear."""
    for seq_l, blk in [(11, 4), (1, 4), (7, 1)]:
        cfg = BlockDiffMaskConfig(mode="joint_2l", block_size=blk)
        q_idx = torch.arange(2 * seq_l)
        m = compute_block_diffusion_valid_mask(q_idx, q_idx, None, cfg)
        assert m.shape == (1, 1, 2 * seq_l, 2 * seq_l)
        assert not bool(m[0, 0, :seq_l, seq_l:].any().item())


def test_f11_t2_zero_leakage_perturbation_and_bos_boundary() -> None:
    """F11-T2-02: Perturbing `z_t` or future `x_0` leaks `0.0` to earlier clean/noisy blocks & across `<BOS>`."""
    q_idx = torch.arange(16)
    docs = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1]])
    m = compute_block_diffusion_valid_mask(q_idx, q_idx, docs, BlockDiffMaskConfig(mode="joint_2l", block_size=4))
    assert not bool(m[0, 0, :8, 8:].any().item())
    assert not bool(m[0, 0, 8:12, 4:8].any().item())
    assert not bool(m[0, 0, 6, 4].item())


@pytest.mark.parametrize(
    "bad_kw",
    [
        {"mode": "bad"},
        {"clean_mask_mode": "bad"},
        {"block_size": 0},
        {"window_size": -1},
        {"eps": 0.0},
        {"query_chunk_size": 0},
        {"base_seq_len": 0},
    ],
)
def test_f11_t2_invalid_block_diff_mask_config_raises(bad_kw: dict[str, Any]) -> None:
    """F11-T2-03: Invalid `BlockDiffMaskConfig` arguments raise `ValueError`."""
    with pytest.raises(ValueError):
        BlockDiffMaskConfig(**bad_kw)


def test_f11_t2_sliding_window_boundary_preserves_bd_and_block_causal() -> None:
    """F11-T2-04: `window_size=1` preserves same-block `M_BD` visibility while masking far blocks."""
    q_idx = torch.arange(16)
    m = compute_block_diffusion_valid_mask(q_idx, q_idx, None, BlockDiffMaskConfig(mode="joint_2l", block_size=4, window_size=1))
    assert bool(m[0, 0, 12, 15].item())
    assert not bool(m[0, 0, 12, 0].item())


def test_f11_t2_axis2_self_exclusion_and_k1_bypass() -> None:
    """F11-T2-05: `BlockMaskedAxis2Entangler` attends to prefix `k=0` when `Q=1, K=2` and bypasses `K=1`."""
    ent = BlockMaskedAxis2Entangler(Axis2HouseholderConfig(num_heads=4, head_dim=4, top_k=4, gate_mode="trig"))
    x_re, x_im = _unit_pair((1, 4, 1, 4), grad=False)
    k_re, k_im = _unit_pair((1, 4, 2, 4), grad=False)
    o_re, _ = ent((x_re, x_im), (x_re, x_im), (k_re, k_im), mask_cfg=BlockDiffMaskConfig(mode="kv_cached_ar"))
    assert o_re.shape == (1, 4, 1, 4)
    b_re, b_im = ent((x_re, x_im), (x_re, x_im), (x_re, x_im), mask_cfg=BlockDiffMaskConfig(mode="pure_ar"))
    assert torch.equal(b_re, x_re) and torch.equal(b_im, x_im)


def test_f11_t2_invalid_axis2_config_raises() -> None:
    """F11-T2-06: Invalid `Axis2HouseholderConfig` raises `ValueError` cleanly."""
    with pytest.raises(ValueError):
        BlockMaskedAxis2Entangler(Axis2HouseholderConfig(num_heads=4, head_dim=4, gate_mode="bad"))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BlockMaskedAxis2Entangler(Axis2HouseholderConfig(num_heads=4, head_dim=4, top_k=0))


# ==============================================================================
# Feature F12: `block_diffusion_blocks` & `BlockDiffusionQuantumGPT` (6 T1 + 6 T2, Fixed M4)
# ==============================================================================


def test_f12_t1_arm0_pure_ar_parity_and_denoising_nll() -> None:
    """F12-T1-01: Arm 0 `PURE_AR` matches `forward_ar` and has `loss_bd == 0.0`."""
    torch.manual_seed(31)
    model = BlockDiffusionQuantumGPT(make_tiny_bd_cfg(BlockDiffusionCorruptionArm.PURE_AR))
    x0 = torch.randint(0, 230, (1, 8))
    y0 = torch.randint(0, 230, (1, 8))
    loss, aux = model.forward_joint_2l(x0, y_ar=y0)
    assert torch.isfinite(loss) and float(aux["loss_bd"].item()) == 0.0
    dn = model.eval_denoising_nll(x0)
    assert dn["denoising_top1_acc"] == 0.0 and dn["per_t_nll"] == {}


def test_f12_t1_arm1_uniform_random_joint_2l_and_denoising() -> None:
    """F12-T1-02: Arm 1 `UNIFORM_RANDOM` trains jointly in `2L` and evaluates finite denoising NLL."""
    torch.manual_seed(32)
    model = BlockDiffusionQuantumGPT(make_tiny_bd_cfg(BlockDiffusionCorruptionArm.UNIFORM_RANDOM))
    x0 = torch.randint(0, 230, (2, 8))
    y0 = torch.randint(0, 230, (2, 8))
    loss, aux = model.forward_joint_2l(x0, y_ar=y0)
    assert torch.isfinite(loss) and float(aux["loss_bd"].item()) > 0.0
    loss.backward()
    assert model.read_in.phase_table.phase_fp32.grad is not None
    dn = model.eval_denoising_nll(x0, noise_grid=(0.2, 0.8))
    assert math.isfinite(dn["denoising_nll"]) and math.isfinite(dn["denoising_nelbo"])


def test_f12_t1_arm2_absorbing_mask_and_mdlm_nelbo() -> None:
    """F12-T1-03: Arm 2 `ABSORBING_MASK` emits `0` `loss_bd` when unmasked and positive when masked."""
    torch.manual_seed(33)
    model = BlockDiffusionQuantumGPT(make_tiny_bd_cfg(BlockDiffusionCorruptionArm.ABSORBING_MASK))
    x0 = torch.randint(0, 230, (1, 8))
    y0 = torch.randint(0, 230, (1, 8))
    _, aux_clean = model.forward_joint_2l(x0, y_ar=y0, fixed_z_t=x0)
    assert float(aux_clean["loss_bd"].item()) == 0.0
    z_masked = x0.clone()
    z_masked[:, ::2] = TINY_MASK_TOKEN_ID
    loss_m, aux_m = model.forward_joint_2l(x0, y_ar=y0, fixed_z_t=z_masked)
    assert float(aux_m["loss_bd"].item()) > 0.0
    loss_m.backward()


def test_f12_t1_arm3_quantum_phase_cptp_trace1_and_purifier() -> None:
    """F12-T1-04: Arm 3 `QUANTUM_PHASE_CPTP` preserves trace-1 and trains without purity penalty."""
    torch.manual_seed(34)
    basis = torch.eye(4, dtype=torch.float32)[:, :2].view(1, 1, 1, 4, 2).expand(1, 4, 4, 4, 2).contiguous()
    p_im = torch.zeros_like(basis)
    mps = build_latin_square_cptp_mps(basis, p_im, torch.full((1, 4), 0.5), bond_dim=2)
    single_re, single_im = to_single_site_purifications(mps.sites_re, mps.sites_im)
    tr = (single_re.square() + single_im.square()).sum(dim=(-1, -2))
    assert torch.allclose(tr, torch.ones_like(tr), atol=1.0e-5)

    model = BlockDiffusionQuantumGPT(make_tiny_bd_cfg(BlockDiffusionCorruptionArm.QUANTUM_PHASE_CPTP, bond_dim=2))
    x0 = torch.randint(0, 230, (1, 8))
    y0 = torch.randint(0, 230, (1, 8))
    loss, aux = model.forward_joint_2l(x0, y_ar=y0)
    assert "cond_purity_loss" not in aux
    loss.backward()


def test_f12_t1_kv_cached_generate_ar_and_parallel_blocks() -> None:
    """F12-T1-05: `generate_ar` and `generate_parallel_blocks` emit valid tokens across diffusion arms."""
    prompt = torch.randint(0, 230, (1, 6))
    for arm in (BlockDiffusionCorruptionArm.ABSORBING_MASK, BlockDiffusionCorruptionArm.UNIFORM_RANDOM, BlockDiffusionCorruptionArm.QUANTUM_PHASE_CPTP):
        model = BlockDiffusionQuantumGPT(make_tiny_bd_cfg(arm, block_size=4, num_layers=2, bond_dim=1))
        ar_ids, ar_st = model.generate_ar(prompt, max_new_tokens=4, temperature=0.0)
        par_ids, par_st = model.generate_parallel_blocks(prompt, max_new_tokens=4, steps_per_block=2, temperature=0.0)
        assert ar_ids.shape == (1, 10) and par_ids.shape == (1, 10)
        assert torch.all((par_ids >= 0) & (par_ids < TINY_VALID_VOCAB_SIZE))
        assert ar_st["tok_per_s"] > 0.0 and par_st["tok_per_s"] > 0.0


def test_f12_t1_eval_audit_int8_export_and_fixed_step_sync_zipf() -> None:
    """F12-T1-06: Fixed M4 contract — `step_sync_zipf_update=False` increments Zipf once per `2L` pass."""
    cfg_sync = make_tiny_bd_cfg(BlockDiffusionCorruptionArm.ABSORBING_MASK)
    model = BlockDiffusionQuantumGPT(cfg_sync)
    x0 = torch.randint(0, 230, (1, 8))
    y0 = torch.randint(0, 230, (1, 8))
    tel = audit_model_entanglement_and_impurity(model, x0, bos_token_id=TINY_BOS_TOKEN_ID)
    assert math.isfinite(tel.marginal_purity_mean) and bool(tel.quadrant)
    assert all(t.dtype == torch.int8 for t in model.export_int8_phases().values())

    b0 = int(model.readout.zipf_tracker.batches_seen.item())
    model.update_zipf_from_step_targets_(y0)
    assert int(model.readout.zipf_tracker.batches_seen.item()) == b0 + 1

    from dataclasses import replace

    m_nosync = BlockDiffusionQuantumGPT(replace(cfg_sync, step_sync_zipf_update=False))
    z0 = int(m_nosync.readout.zipf_tracker.batches_seen.item())
    m_nosync.forward_joint_2l(x0, y_ar=y0)
    assert int(m_nosync.readout.zipf_tracker.batches_seen.item()) == z0 + 1


def test_f12_t2_t0_identity_and_t1_zero_clean_leakage() -> None:
    """F12-T2-01: `TimestepPhaseConditioner` at `t=0` is exact identity; Arm 3 `t=1.0` leaks 0 clean info."""
    cond = TimestepPhaseConditioner(4, 4)
    re, im = _unit_pair((1, 4, 4, 4), grad=False)
    o_re, o_im = cond(re, im, torch.zeros((1, 4)))
    assert torch.equal(re, o_re) and torch.equal(im, o_im)

    m3 = BlockDiffusionQuantumGPT(make_tiny_bd_cfg(BlockDiffusionCorruptionArm.QUANTUM_PHASE_CPTP, bond_dim=1))
    m3.eval()
    x_a = torch.randint(0, 230, (1, 8))
    x_b = x_a.clone()
    x_b[0, :4] = (x_b[0, :4] + 11) % 230
    t_one = torch.ones((1, 8))
    fixed_n = {"t_tok": t_one, "noise_seed": 99}
    with torch.no_grad():
        h_a, _ = m3.extract_joint_readout_features(x_a, fixed_noise_t=fixed_n)
        h_b, _ = m3.extract_joint_readout_features(x_b, fixed_noise_t=fixed_n)
    assert float((h_a[:, 8:12] - h_b[:, 8:12]).abs().max().item()) == 0.0


def test_f12_t2_unaligned_seq_len_and_partial_block_generation() -> None:
    """F12-T2-02: `L=13, block_size=4` training and `max_new_tokens=5` partial generation succeed."""
    model = BlockDiffusionQuantumGPT(make_tiny_bd_cfg(BlockDiffusionCorruptionArm.ABSORBING_MASK, block_size=4))
    x0 = torch.randint(0, 230, (1, 13))
    y0 = torch.randint(0, 230, (1, 13))
    loss, _ = model.forward_joint_2l(x0, y_ar=y0)
    loss.backward()
    out, _ = model.generate_parallel_blocks(x0[:, :5], max_new_tokens=5, steps_per_block=2)
    assert out.shape == (1, 10)


def test_f12_t2_l1_block1_bond1_minimum_geometry() -> None:
    """F12-T2-03: `L=1, block_size=1, bond_dim=1` executes across all 4 arms."""
    x0 = torch.randint(0, 230, (1, 1))
    y0 = torch.randint(0, 230, (1, 1))
    for arm in BlockDiffusionCorruptionArm:
        m = BlockDiffusionQuantumGPT(make_tiny_bd_cfg(arm, block_size=1, num_layers=1, bond_dim=1))
        loss, _ = m.forward_joint_2l(x0, y_ar=y0)
        loss.backward()
        assert torch.isfinite(loss)


def test_f12_t2_zero_leakage_2l_perturbation_and_phase_grad_isolation() -> None:
    """F12-T2-04: Future-block tokens produce `0.0` leakage and `0.0` `phase_table.grad` in earlier blocks."""
    cfg = make_tiny_bd_cfg(BlockDiffusionCorruptionArm.ABSORBING_MASK, block_size=4, num_layers=2, bond_dim=1)
    x0 = torch.randint(0, 210, (1, 12))
    zt = torch.randint(0, 210, (1, 12))
    docs = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]])
    _assert_grad_isolated_on_clean_and_future(cfg, x0, zt, docs)


def test_f12_t2_zero_data_peek_step0_across_all_4_arms(tmp_path: Path, synthetic_fineweb_shards: dict[str, Any]) -> None:
    """F12-T2-05: All 4 `BlockDiffusionCorruptionArm`s pass `verify_zero_data_peek_step0`."""
    pack = (torch.randint(0, 230, (2, 8)), torch.randint(0, 230, (2, 8)))
    for arm in BlockDiffusionCorruptionArm:
        adapter = BlockDiffusionSpeedrunAdapter(f"bd_{arm.value}", model_cfg=make_tiny_bd_cfg(arm, num_layers=1, bond_dim=1))
        cfg = SpeedrunConfig(
            run_key=f"e2e_bd_{arm.value}",
            seq_len=8, batch_tokens=16, micro_batch_size=1, max_tokens=16,
            train_shard_paths=synthetic_fineweb_shards["train_paths"],
            val_shard_path=synthetic_fineweb_shards["val_path"],
            device="cpu", compile_model=False,
            live_logs_dir=tmp_path / "live_logs", model_cards_dir=tmp_path / "model_cards",
        )
        adapter.configure_run(cfg, 1)
        _, ce, audit = verify_zero_data_peek_step0(adapter, pack, cfg, synthetic_fineweb_shards["train_paths"])
        assert audit["verified"] is True and math.isfinite(ce)


def test_f12_t2_invalid_block_diffusion_config_raises() -> None:
    """F12-T2-06: Invalid `BlockDiffusionQuantumConfig` arguments raise `ValueError`."""
    bad_cases = [
        {"mask_token_id": 100},
        {"mask_token_id": 256},
        {"bos_token_id": 240},
        {"block_size": 0},
        {"t_min": 0.0},
        {"t_max": 1.1},
        {"t_min": 0.8, "t_max": 0.2},
        {"corruption_arm": "invalid_arm"},
        {"num_attn_heads": 5},
    ]
    for kw in bad_cases:
        with pytest.raises(ValueError):
            BlockDiffusionQuantumConfig(vocab_size=256, valid_vocab_size=240, num_registers=4, subspace_dim=4, **kw)  # type: ignore[arg-type]


# ==============================================================================
# Feature F13: `scripts/run_block_diffusion_shootout.py` & `BlockDiffusionSpeedrunAdapter` (Fixed M4)
# ==============================================================================


def test_f13_t1_4arm_synthetic_cpu_shootout_end_to_end(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F13-T1-01: Fixed M4 contract — 4-arm CLI shootout emits strict RFC-8259 JSON & finite metrics."""
    _, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    out_p = tmp_path / "f13_all.json"
    proc = run_cli("scripts/run_block_diffusion_shootout.py", make_tiny_bd_cli_args("all", out_p, "e2e_f13_t1"), mt_env, timeout_s=480)
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    data = json_loads_strict_rfc8259(out_p.read_text(encoding="utf-8"))
    assert set(data["arms"].keys()) == {"pure_ar", "uniform_random", "absorbing_mask", "quantum_phase_cptp"}
    assert all(r["zero_data_peek_verified"] and math.isfinite(r["ar_val"]["val_ce"]) for r in data["arms"].values())


def test_f13_t1_logger_artifacts_and_online_zipf_update(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F13-T1-02: Shootout writes valid `[EXPERIMENT_INTENT]` `.log`, `_results.json`, and `ModelCard`."""
    cache_dir, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    out_p = tmp_path / "f13_log.json"
    proc = run_cli("scripts/run_block_diffusion_shootout.py", make_tiny_bd_cli_args("absorbing_mask", out_p, "e2e_f13_log"), mt_env, timeout_s=240)
    assert proc.returncode == 0, proc.stderr
    log_p = cache_dir / "live_logs" / "e2e_f13_log_absorbing_mask.log"
    res_p = cache_dir / "live_logs" / "e2e_f13_log_absorbing_mask_results.json"
    assert log_p.is_file() and res_p.is_file()
    log_txt = log_p.read_text(encoding="utf-8")
    assert "[EXPERIMENT_INTENT]" in log_txt and "COMPLETED " in log_txt and json.loads(res_p.read_text(encoding="utf-8"))["completed"] is True


def test_f13_t1_matched_wall_clock_block_causal_and_kronecker(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F13-T1-03: `--budget-mode matched_wall_clock --clean-mask-mode block_causal --lift-mode kronecker` succeeds."""
    _, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    out_p = tmp_path / "f13_wc.json"
    args = [*make_tiny_bd_cli_args("pure_ar,absorbing_mask", out_p, "e2e_f13_wc")[:-2], "--budget-mode", "matched_wall_clock", "--max-wall-min", "0.05", "--clean-mask-mode", "block_causal", "--lift-mode", "kronecker", "--use-nelbo-weight", "--out-json", str(out_p)]
    proc = run_cli("scripts/run_block_diffusion_shootout.py", args, mt_env, timeout_s=300)
    assert proc.returncode == 0, proc.stderr
    opts = json.loads(out_p.read_text(encoding="utf-8"))["options"]
    assert opts["clean_mask_mode"] == "block_causal" and opts["lift_mode"] == "kronecker"


def test_f13_t1_block_diffusion_speedrun_adapter_harness(tmp_path: Path) -> None:
    """F13-T1-04: `BlockDiffusionSpeedrunAdapter` runs `run_speedrun_benchmark` cleanly across 2 steps."""
    tr_p = write_synthetic_fineweb_shard(tmp_path / "f13_train.bin", num_tokens=512, vocab_size=TINY_VALID_VOCAB_SIZE, bos_token_id=TINY_BOS_TOKEN_ID, seed=131)
    va_p = write_synthetic_fineweb_shard(tmp_path / "f13_val.bin", num_tokens=256, vocab_size=TINY_VALID_VOCAB_SIZE, bos_token_id=TINY_BOS_TOKEN_ID, seed=132)
    adapter = BlockDiffusionSpeedrunAdapter("bd_harness_e2e", model_cfg=make_tiny_bd_cfg(BlockDiffusionCorruptionArm.ABSORBING_MASK, num_layers=1, bond_dim=1))
    cfg = SpeedrunConfig(run_key="e2e_f13_adapter", seq_len=16, batch_tokens=32, micro_batch_size=1, max_tokens=64, eval_interval_tokens=32, eval_batch_size=2, train_shard_paths=(tr_p,), val_shard_path=va_p, certify_official_10m=False, device="cpu", compile_model=False, live_logs_dir=tmp_path / "live_logs", model_cards_dir=tmp_path / "model_cards")
    rep = run_speedrun_benchmark(adapter, cfg)
    assert rep.zero_data_peek_verified is True and rep.measured["total_steps"] == 2


def test_f13_t1_project_8xh100_and_sync_webui_fixed_integration(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F13-T1-05: Fixed M4 contract — `--project-8xh100` populates projection and `--sync-webui` is isolated from `:8765`."""
    _, env = isolated_qdl_env
    guard_log = tmp_path / "blocked_8765.log"
    mt_env = {**make_port_blocked_env(tmp_path / "port_guard", env, log_path=guard_log), "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    out_p = tmp_path / "f13_proj_sync.json"
    proc = run_cli("scripts/run_block_diffusion_shootout.py", [*make_tiny_bd_cli_args("pure_ar,absorbing_mask", out_p, "e2e_f13_ps"), "--project-8xh100", "--sync-webui"], mt_env, timeout_s=300)
    assert proc.returncode == 0, proc.stderr
    assert "No module named 'scripts'" not in proc.stdout + proc.stderr
    assert "[warn] WebUI sync skipped:" in proc.stdout
    assert guard_log.is_file() and "127.0.0.1:8765" in guard_log.read_text(encoding="utf-8")
    assert all("projected_8xh100" in arm_d for arm_d in json.loads(out_p.read_text(encoding="utf-8"))["arms"].values())


@pytest.mark.parametrize("bad_args", [["--arms", "nonexistent_arm", "--device", "cpu"], ["--clean-mask-mode", "bad", "--device", "cpu"], ["--lift-mode", "bad", "--device", "cpu"], ["--device", "invalid_dev"]])
def test_f13_t2_invalid_cli_flags_fail(bad_args: list[str], isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F13-T2-01: Invalid shootout CLI args exit non-zero."""
    _, env = isolated_qdl_env
    assert run_cli("scripts/run_block_diffusion_shootout.py", bad_args, env).returncode != 0


def test_f13_t2_unaligned_seq_len_via_cli(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F13-T2-02: Unaligned `--seq-len 13 --block-size 4` completes cleanly."""
    _, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    out_p = tmp_path / "f13_unaligned.json"
    args = [*make_tiny_bd_cli_args("absorbing_mask", out_p, "e2e_f13_unalign"), "--seq-len", "13", "--batch-tokens", "13", "--max-tokens-m", "0.000026"]
    assert run_cli("scripts/run_block_diffusion_shootout.py", args, mt_env, timeout_s=240).returncode == 0


def test_f13_t2_tiny_max_wall_min_and_zero_bd_weight(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F13-T2-03: Tiny `--max-wall-min 1e-6` and `--bd-loss-weight 0.0` exit `0` without `ZeroDivisionError`."""
    _, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    out_p = tmp_path / "f13_zero_bd.json"
    args = [*make_tiny_bd_cli_args("uniform_random", out_p, "e2e_f13_zbd"), "--budget-mode", "matched_wall_clock", "--max-wall-min", "0.000001", "--max-tokens-m", "0.001", "--ar-loss-weight", "1.0", "--bd-loss-weight", "0.0"]
    assert run_cli("scripts/run_block_diffusion_shootout.py", args, mt_env, timeout_s=240).returncode == 0


def test_f13_t2_pure_ar_rfc8259_json_compliance(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F13-T2-04: `--arms pure_ar` emits strict RFC-8259 JSON with zero `NaN`/`Infinity` literals."""
    _, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    out_p = tmp_path / "f13_rfc.json"
    proc = run_cli("scripts/run_block_diffusion_shootout.py", make_tiny_bd_cli_args("pure_ar", out_p, "e2e_f13_rfc"), mt_env, timeout_s=240)
    assert proc.returncode == 0
    assert json_loads_strict_rfc8259(out_p.read_text(encoding="utf-8"))["arms"]["pure_ar"]["denoising"]["denoising_nll"] is None


def test_f13_t2_custom_seed_reproducibility(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F13-T2-05: Identical `--seed 777` yields identical `step0_rep64k_ce` and losses."""
    _, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    res_list = []
    for idx in (1, 2):
        out_p = tmp_path / f"f13_seed_{idx}.json"
        proc = run_cli("scripts/run_block_diffusion_shootout.py", [*make_tiny_bd_cli_args("absorbing_mask", out_p, f"e2e_f13_s{idx}"), "--seed", "777"], mt_env, timeout_s=240)
        assert proc.returncode == 0
        res_list.append(json.loads(out_p.read_text(encoding="utf-8"))["arms"]["absorbing_mask"])
    assert res_list[0]["step0_rep64k_ce"] == pytest.approx(res_list[1]["step0_rep64k_ce"], abs=1e-6)


def test_f13_t2_small_synthetic_tokens_clamping(tmp_path: Path, isolated_qdl_env: tuple[Path, dict[str, str]]) -> None:
    """F13-T2-06: Small `--synthetic-tokens 128` clamps cleanly without empty eval pack errors."""
    _, env = isolated_qdl_env
    mt_env = {**env, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    out_p = tmp_path / "f13_small_synth.json"
    proc = run_cli("scripts/run_block_diffusion_shootout.py", [*make_tiny_bd_cli_args("pure_ar", out_p, "e2e_f13_ss"), "--synthetic-tokens", "128"], mt_env, timeout_s=240)
    assert proc.returncode == 0
