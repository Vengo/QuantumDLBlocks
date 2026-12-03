#!/usr/bin/env python3
"""Unit & Integration Tests for Wave 103 CBOW (`B1`/`B2`), EMA Snapshot, Eval, & Critical Batch Probe.

Runs cleanly on local CPU (`0` failed, `0` skipped, even when `HAS_JAX=False`) AND runs live
JAX/TPU checks when `HAS_JAX=True`.
"""

from __future__ import annotations

import ast
from dataclasses import replace
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_SRC_DIR: Path = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks_jax.wave103_optax_muon import (  # noqa: E402
    Wave103JaxCPUEmaOffloader,
    Wave103JaxOptimConfig,
    apply_b1_anchor_and_mask_step,
)
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, Wave103BornAttnConfig  # noqa: E402
from qdlblocks_jax.wave103_pallas_quantum_gpt import (  # noqa: E402
    Wave103JaxModelConfig,
    Wave103JaxReadoutConfig,
    _leaf_to_torch_tensor,
    export_wave103_int8_tables,
    init_wave103_aux_state,
    init_wave103_jax_params,
    load_wave103_int8_tables_,
    materialize_b2_w_vocab_np,
    quantize_w_vocab_int8_,
    save_wave103_checkpoint_as_torch_pt,
)
from qdlblocks_jax.wave103_quantum_cbow import (  # noqa: E402
    WAVE103_B2_HASH_PRIMES,
    Wave103CBOWConfig,
    Wave103OnlineCBOWBuffer,
    reset_b2_head_adam_moments,
)
from scripts.eval_wave102_test_time_and_downstream import (  # noqa: E402
    CarryEvalConfig,
    ScalarCalConfig,
    Shard0EvalRunSpec,
    _get_rope_cos_sin_unbounded,
    calibrate_scalars_disjoint_dev,
    evaluate_shard0_with_carry,
)
from scripts.eval_wave103_downstream_and_ttt import (  # noqa: E402
    WAVE103_P4_DEV_START_IDX,
    load_wave103_torch_checkpoint,
    parse_args as parse_eval_args,
    resolve_soup_ckpt_paths,
    run_p8_verification,
    run_wave103_eval,
    validate_wave103_disjoint_dev_split,
)
from scripts.eval_wave103_jax_tpu import (  # noqa: E402
    JaxCarryEvalConfig,
    JaxScalarCalConfig,
    build_model_cfg_from_dict,
    build_refined_cal_grid,
    build_stream_chunk_indices,
    compute_rope_cos_sin_f64_np,
    evaluate_jax_p4_suite_for_seq_len,
    parse_args as parse_jax_eval_args,
)
from scripts.run_wave103_jax_pallas_scaling import (  # noqa: E402
    compute_wave103_wsd_lr_mult,
    format_cooldown_ckpt_name,
    parse_args as parse_run_args,
    parse_cooldown_ckpt_fracs,
    parse_p6_buckets,
    resolve_resume_num_shards,
    resolve_wave103_context_bucket,
    restore_streamer_state_,
    should_capture_cbow,
)
from scripts.wave103_critical_batch_probe import (  # noqa: E402
    CriticalBatchProbeConfig,
    classify_wave103_param_group,
    probe_wave103_checkpoint,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
STATIC_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {"exp", "exp2", "softmax", "log_softmax", "logsumexp", "relu", "sigmoid", "tanh", "softplus", "clamp_min"}
)


def _np_f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(torch.bfloat16).view(torch.uint16).numpy()


def test_m2_ast_op_purity() -> None:
    """Verify `0` forbidden nonlinearities and `0` `complex64` across all Wave 103 M2 files."""
    m2_files = [
        REPO_ROOT / "src" / "qdlblocks_jax" / "wave103_quantum_cbow.py",
        REPO_ROOT / "scripts" / "run_wave103_jax_pallas_scaling.py",
        REPO_ROOT / "scripts" / "wave103_critical_batch_probe.py",
        REPO_ROOT / "scripts" / "eval_wave103_downstream_and_ttt.py",
        REPO_ROOT / "scripts" / "eval_wave103_jax_tpu.py",
    ]
    for fpath in m2_files:
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("complex64", "complex128"):
                raise AssertionError(f"{fpath.name} references forbidden `{node.attr}`")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in STATIC_FORBIDDEN_ATTRS:
                    obj_name = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                    if obj_name not in ("math", "np", "numpy"):
                        raise AssertionError(f"{fpath.name} calls forbidden `{obj_name}.{node.func.attr}`")


def test_b1_causal_cbow_buffer_capping_and_spherical_anchor() -> None:
    """Verify `B1` `float32` accumulation, exact per-batch count capping, no-op masking, & `first_sight_mask`."""
    d_ri, v_valid, v_pad = 32, 240, 256
    cfg = Wave103CBOWConfig(mode="b1_anchor", vocab_size=v_valid, d_model_ri=d_ri, track_cap=2048, anchor_n_stop=512)
    with _TrainingShardReadSpy() as spy:
        buf = Wave103OnlineCBOWBuffer(cfg)
    assert spy.violations == []
    assert buf.psi_sum_f32.dtype == torch.float32
    assert int(buf.counts.sum()) == 0 and float(buf.psi_sum_f32.abs().sum()) == 0.0

    # 1. Verify no bf16 underflow up to track_cap=2048 and exact per-batch capping (2040 + 20 -> 2048)
    v_cap = 5
    base_vec = np.zeros((1, d_ri), dtype=np.float32)
    base_vec[0, 0] = 1.0
    small_vec = np.zeros((1, d_ri), dtype=np.float32)
    small_vec[0, 1] = 1.0e-3
    # First push 2040 occurrences: 1 base + 2039 small
    x_first = np.concatenate((base_vec, np.repeat(small_vec, 2039, axis=0)), axis=0)
    y_first = np.full((2040,), v_cap, dtype=np.int32)
    buf.update_from_batch(_np_f32_to_bf16_u16(x_first), y_first)
    assert int(buf.counts[v_cap]) == 2040

    # Push 20 more occurrences where first 8 have distinct values and last 12 have huge sentinel 99.0
    x_over = np.zeros((20, d_ri), dtype=np.float32)
    x_over[:8, 2] = 0.5
    x_over[8:, 3] = 99.0
    y_over = np.full((20,), v_cap, dtype=np.int32)
    res_cap = buf.update_from_batch(_np_f32_to_bf16_u16(x_over), y_over)
    assert res_cap["accepted"] == 8
    assert int(buf.counts[v_cap]) == 2048
    assert math.isclose(float(buf.psi_sum_f32[v_cap, 1]), 2039.0 * float(torch.tensor(1.0e-3, dtype=torch.bfloat16)), rel_tol=1e-4)
    assert math.isclose(float(buf.psi_sum_f32[v_cap, 2]), 8.0 * 0.5, rel_tol=1e-5)
    assert float(buf.psi_sum_f32[v_cap, 3]) == 0.0  # Sentinel occurrences beyond cap rejected!

    # 2. Check conditional B1 anchor: N_v=0, N_v>512, v>=240 are EXACT 0.0 diff even when non-unit-norm!
    buf2 = Wave103OnlineCBOWBuffer(cfg)
    rng = np.random.default_rng(77)
    x_b1 = rng.standard_normal((10, d_ri)).astype(np.float32)
    # Token 10: count=3 (<=512), Token 11: count=600 (>512), Token 12: count=0, Token 245: padding (>=240)
    y_tok10 = np.full((3,), 10, dtype=np.int32)
    buf2.update_from_batch(x_b1[:3], y_tok10)
    buf2.update_from_batch(np.repeat(x_b1[3:4], 600, axis=0), np.full((600,), 11, dtype=np.int32))
    buf2.update_from_batch(x_b1[4:6], np.full((2,), 245, dtype=np.int32))  # ignored padding target
    assert int(buf2.counts[10]) == 3 and int(buf2.counts[11]) == 600

    w_orig = (rng.standard_normal((v_pad, d_ri)) * 2.5).astype(np.float32)  # deliberately non-unit-norm!
    w_new, mask1, diag1 = buf2.apply_b1_spherical_anchor(w_orig)
    assert diag1["n_anchored_first"] == 1 and diag1["n_anchored_decay"] == 0
    assert bool(mask1[10]) is True and bool(mask1[11]) is False and bool(mask1[12]) is False
    # Exact 0.0 perturbation for N_v=0, N_v>512, and padding rows
    assert np.array_equal(w_new[12], w_orig[12])
    assert np.array_equal(w_new[11], w_orig[11])
    assert np.array_equal(w_new[245], w_orig[245])
    # Anchored row 10 is unit-norm on S^{d-1} and matches exact lambda_first=0.85 formula
    assert abs(float(np.linalg.norm(w_new[10])) - 1.0) <= 1.0e-5
    w_hat_10 = w_orig[10] / np.sqrt(np.sum(w_orig[10] ** 2) + 1.0e-6)
    psi_hat_10 = buf2.psi_sum_f32[10].numpy()
    psi_hat_10 = psi_hat_10 / np.sqrt(np.sum(psi_hat_10 ** 2) + 1.0e-6)
    expected_10 = 0.15 * w_hat_10 + 0.85 * psi_hat_10
    expected_10 = expected_10 / np.sqrt(np.sum(expected_10 ** 2) + 1.0e-6)
    assert np.allclose(w_new[10], expected_10, atol=1.0e-5)

    # Subsequent sighting of token 10 uses decay gamma and first_sight_mask=False
    buf2.update_from_batch(x_b1[6:8], np.full((2,), 10, dtype=np.int32))
    w_new2, mask2, diag2 = buf2.apply_b1_spherical_anchor(w_new)
    assert diag2["n_anchored_first"] == 0 and diag2["n_anchored_decay"] == 1
    assert bool(mask2[10]) is False

    # Verify state_dict / load_state_dict roundtrip
    st = buf2.state_dict()
    buf_re = Wave103OnlineCBOWBuffer(cfg)
    buf_re.load_state_dict(st)
    assert np.array_equal(buf_re.counts, buf2.counts)
    assert torch.equal(buf_re.psi_sum_f32, buf2.psi_sum_f32)

    if HAS_JAX:
        import jax.numpy as jnp

        p_mock = {"readout": {"w_vocab": jnp.asarray(w_orig, dtype=jnp.bfloat16)}}
        o_mock = {
            "adam_m": {"readout.w_vocab": jnp.ones((v_pad, d_ri), dtype=jnp.float32)},
            "adam_v": {"readout.w_vocab": jnp.full((v_pad, d_ri), 2.0, dtype=jnp.float32)},
        }
        p_out, o_out = apply_b1_anchor_and_mask_step(p_mock, o_mock, jnp.asarray(w_new, dtype=jnp.bfloat16), jnp.asarray(mask1))
        assert float(jnp.max(jnp.abs(o_out["adam_m"]["readout.w_vocab"][10]))) == 0.0
        assert float(jnp.min(o_out["adam_m"]["readout.w_vocab"][11])) == 1.0
        assert float(jnp.min(o_out["adam_v"]["readout.w_vocab"][12])) == 2.0
        assert p_out["readout"]["w_vocab"].dtype == jnp.bfloat16


def test_b2_subspace_kmeans_empty_fallback_and_continuity() -> None:
    """Verify `B2` Step-0 init, empty-cluster fallback, `N_v<2` hash retention, & `col(P_res)` continuity."""
    d_ri, v_valid, v_pad, m_sub, c_sz, res_dim = 128, 240, 256, 4, 32, 16
    m_cfg = Wave103JaxModelConfig(
        d_c=64, n_heads=4, num_layers=8, max_seq_len=64, bipartite_mat_dim=0,
        ve_num_phases=16, num_ve_banks=3, bos_token_id=239, bfloat16_weights=False,
        attn_cfg=Wave103BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
        readout_cfg=Wave103JaxReadoutConfig(
            readout_mode="cbow_subspace", d_model_ri=d_ri, vocab_size=v_valid, vocab_pad=v_pad,
            subspace_m=m_sub, codebook_c=c_sz, res_dim=res_dim, chunk_tokens=16,
        ),
    )
    with _TrainingShardReadSpy() as spy:
        params = init_wave103_jax_params(m_cfg, seed=103)
        aux = init_wave103_aux_state(m_cfg)
    assert spy.violations == [] and aux is not None

    c_idx_np = np.asarray(aux["code_idx"], dtype=np.int32)
    assert np.all(c_idx_np[v_valid:] == 0)
    p_res_np = _leaf_to_torch_tensor(params["readout"]["p_res"]).float().numpy()
    assert np.linalg.norm(p_res_np.T @ p_res_np - np.eye(res_dim)) <= 1.0e-3

    # Populate CBOW buffer for tokens 0..39 (and test N_v<2 hash retention on 40, 41)
    cbow_cfg = Wave103CBOWConfig(
        mode="b2_subspace", vocab_size=v_valid, d_model_ri=d_ri,
        subspace_m=m_sub, codebook_c=c_sz, res_alpha=0.25,
    )
    buf = Wave103OnlineCBOWBuffer(cbow_cfg)
    rng = np.random.default_rng(12)
    c_a = rng.standard_normal((1, d_ri)).astype(np.float32)
    c_b = -c_a
    for v in range(20):
        buf.update_from_batch(np.repeat(c_a, 3, axis=0), np.full((3,), v, dtype=np.int32))
    for v in range(20, 40):
        buf.update_from_batch(np.repeat(c_b, 3, axis=0), np.full((3,), v, dtype=np.int32))
    # Token 40 has N_v=1 (< 2) -> must retain Step-0 deterministic hash!
    buf.update_from_batch(c_a, np.array([40], dtype=np.int32))

    d_m_old = _leaf_to_torch_tensor(params["readout"]["dict_m"]).float().numpy()
    r_old = _leaf_to_torch_tensor(params["readout"]["r_vocab"]).float().numpy()
    d_m_new, code_idx_new, r_vocab_new, metrics = buf.recluster_b2_subspaces_with_continuity(d_m_old, c_idx_np, p_res_np, r_old)

    assert np.all(np.isfinite(d_m_new)) and np.all(np.isfinite(r_vocab_new))
    d_norms = np.linalg.norm(d_m_new, axis=-1)
    assert np.max(np.abs(d_norms - 1.0)) <= 1.0e-4
    # N_v < 2 retains exact Step-0 deterministic hash
    for m_i in range(m_sub):
        assert int(code_idx_new[40, m_i]) == (40 * WAVE103_B2_HASH_PRIMES[m_i] + m_i * 37) % c_sz
        assert int(code_idx_new[41, m_i]) == (41 * WAVE103_B2_HASH_PRIMES[m_i] + m_i * 37) % c_sz
    assert np.all(code_idx_new[v_valid:] == 0) and np.all(r_vocab_new[v_valid:] == 0.0)
    assert metrics["col_pres_proj_err"] <= 1.0e-5

    # Observe ALL 240 tokens onto 2 antipodal centroids -> guarantees empty clusters & tests fallback
    buf_empty = Wave103OnlineCBOWBuffer(cbow_cfg)
    for v in range(v_valid):
        vec = c_a if (v < v_valid // 2) else c_b
        buf_empty.update_from_batch(np.repeat(vec, 2, axis=0), np.full((2,), v, dtype=np.int32))
    d_m_emp, c_emp, r_emp, m_emp = buf_empty.recluster_b2_subspaces_with_continuity(d_m_old, c_idx_np, p_res_np, r_old)
    assert m_emp["n_empty_clusters"] > 0 and np.all(np.isfinite(d_m_emp)) and np.all(np.isfinite(r_emp))
    for m_i in range(m_sub):
        cnt_m = np.bincount(c_emp[:v_valid, m_i], minlength=c_sz)
        for c_i in range(c_sz):
            if cnt_m[c_i] == 0:
                old_u = d_m_old[m_i, c_i] / np.sqrt(np.sum(d_m_old[m_i, c_i] ** 2) + 1.0e-6)
                assert np.allclose(d_m_emp[m_i, c_i], old_u, atol=1.0e-5)

    # Exact w_eff reconstruction test when w_old lies in span(D_new, P_res)
    d_synth = np.zeros((m_sub, c_sz, d_ri // m_sub), dtype=np.float32)
    d_synth[:, :, 0] = 1.0
    p_synth = np.eye(d_ri, res_dim, dtype=np.float32)
    r_synth = rng.standard_normal((v_pad, res_dim)).astype(np.float32) * 0.1
    r_synth[v_valid:] = 0.0
    w_before = materialize_b2_w_vocab_np({"dict_m": d_synth, "p_res": p_synth, "r_vocab": r_synth}, code_idx_new, m_cfg.readout_cfg)
    d_rec, c_rec, r_rec, m_rec = buf.recluster_b2_subspaces_with_continuity(d_synth, code_idx_new, p_synth, r_synth)
    assert m_rec["col_pres_proj_err"] <= 1.0e-5
    w_tilde_rec = (
        d_rec[np.arange(m_sub)[None, :], c_rec[:v_valid]].reshape(v_valid, d_ri) * (1.0 / math.sqrt(float(m_sub)))
        + 0.25 * (r_rec[:v_valid] @ p_synth.T)
    )
    assert np.max(np.abs((w_tilde_rec - w_before[:v_valid]) @ p_synth)) <= 1.0e-5

    # Full-span case (res_dim == d_ri -> P_res spans all of R^{d_ri}): w_eff reconstruction <= 1e-3
    p_full = np.eye(d_ri, d_ri, dtype=np.float32)
    r_full = rng.standard_normal((v_pad, d_ri)).astype(np.float32) * 0.05
    r_full[v_valid:] = 0.0
    w_full_before = materialize_b2_w_vocab_np({"dict_m": d_synth, "p_res": p_full, "r_vocab": r_full}, code_idx_new, m_cfg.readout_cfg)
    d_full_rec, c_full_rec, r_full_rec, m_full = buf.recluster_b2_subspaces_with_continuity(d_synth, code_idx_new, p_full, r_full)
    assert m_full["col_pres_proj_err"] <= 1.0e-5 and m_full["orth_complement_norm"] <= 1.0e-5
    w_full_after = materialize_b2_w_vocab_np({"dict_m": d_full_rec, "p_res": p_full, "r_vocab": r_full_rec}, c_full_rec, m_cfg.readout_cfg)
    assert np.max(np.abs(w_full_after[:v_valid] - w_full_before[:v_valid])) <= 1.0e-3

    # Verify reset_b2_head_adam_moments leaves p_res muon_buf intact
    opt_mock = {
        "muon_buf": {"readout.p_res": np.ones((d_ri, res_dim), dtype=np.float32)},
        "adam_m": {"readout.dict_m": np.ones((m_sub, c_sz, d_ri // m_sub)), "readout.r_vocab": np.ones((v_pad, res_dim)), "readout.b_raw": np.ones(())},
        "adam_v": {"readout.dict_m": np.ones((m_sub, c_sz, d_ri // m_sub)), "readout.r_vocab": np.ones((v_pad, res_dim)), "readout.b_raw": np.ones(())},
    }
    opt_rst = reset_b2_head_adam_moments(opt_mock)
    assert np.all(opt_rst["adam_m"]["readout.dict_m"] == 0.0)
    assert np.all(opt_rst["adam_v"]["readout.r_vocab"] == 0.0)
    assert float(opt_rst["adam_m"]["readout.b_raw"]) == 1.0
    assert np.all(opt_rst["muon_buf"]["readout.p_res"] == 1.0)


def test_ema_antipodal_b2_recluster_snap_and_pt_export(tmp_path: Path) -> None:
    """Verify `S^1` `atan2` antipodal wraparound, `B2` EMA snap, `St` re-orth, & identical `w_vocab` `.pt`."""
    m_cfg = Wave103JaxModelConfig(
        d_c=64, n_heads=4, num_layers=8, max_seq_len=64, bipartite_mat_dim=0,
        ve_num_phases=16, num_ve_banks=3, bos_token_id=239, bfloat16_weights=True,
        attn_cfg=Wave103BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
        readout_cfg=Wave103JaxReadoutConfig(readout_mode="cbow_subspace", d_model_ri=128, vocab_size=240, vocab_pad=256, res_dim=16, chunk_tokens=16),
    )
    p0 = init_wave103_jax_params(m_cfg, seed=55)
    aux = init_wave103_aux_state(m_cfg)
    ema = Wave103JaxCPUEmaOffloader(Wave103JaxOptimConfig(ema_update_every=2), tokens_per_step=4096.0)
    assert ema.update(p0, step=2) is True

    # Wraparound across +/-pi and exact antipodal fallback
    p1 = {
        **p0,
        "read_in": {"fat_readin": {**p0["read_in"]["fat_readin"], "phase_table": {"phase_fp32": p0["read_in"]["fat_readin"]["phase_table"]["phase_fp32"] + math.pi}}},
    }
    assert ema.update(p1, step=4) is True
    # Force exact antipodal zero vector in slot to verify r2 <= 1e-12 fallback
    ema._fast_cos["read_in.fat_readin.phase_table.phase_fp32"][0, 0] = 0.0
    ema._fast_sin["read_in.fat_readin.phase_table.phase_fp32"][0, 0] = 0.0
    res_anti = ema.resolve_ema_params(p1, slot="fast")
    ph_anti = np.asarray(res_anti["read_in"]["fat_readin"]["phase_table"]["phase_fp32"])
    assert np.all(np.isfinite(ph_anti))

    # Snap B2 after recluster -> 0.0 blend with old IDs, re-orthogonalize p_res, and export ema_final.pt
    dm_snap = np.full((4, 256, 32), 0.25, dtype=np.float32)
    rv_snap = np.full((256, 16), -0.15, dtype=np.float32)
    rv_snap[240:] = 0.0
    ema.snap_b2_recluster_(dm_snap, rv_snap, p0["readout"]["p_res"])
    ema_p = ema.resolve_ema_params(p0, slot="blend")
    assert np.allclose(_leaf_to_torch_tensor(ema_p["readout"]["dict_m"]).float().numpy(), dm_snap, atol=2.0e-2)
    assert np.allclose(_leaf_to_torch_tensor(ema_p["readout"]["r_vocab"]).float().numpy(), rv_snap, atol=2.0e-2)
    p_res_ema = _leaf_to_torch_tensor(ema_p["readout"]["p_res"]).float().numpy()
    # fp32 shadow inside EMA offloader is <= 1e-3 orthogonal; bf16 cast rounds to <= 5e-2
    assert np.linalg.norm(ema._fast_lin["readout.p_res"].T @ ema._fast_lin["readout.p_res"] - np.eye(16)) <= 1.0e-3
    assert np.linalg.norm(p_res_ema.T @ p_res_ema - np.eye(16)) <= 5.0e-2

    p_final_pt = save_wave103_checkpoint_as_torch_pt(p0, aux, m_cfg, tmp_path / "b2_final.pt")
    p_ema_pt = save_wave103_checkpoint_as_torch_pt(ema_p, aux, m_cfg, tmp_path / "b2_ema_final.pt")
    b_f = torch.load(p_final_pt, map_location="cpu", weights_only=False)
    b_e = torch.load(p_ema_pt, map_location="cpu", weights_only=False)
    assert "readout.w_vocab" in b_f["model"] and "readout.w_vocab" in b_e["model"]
    assert b_e["model"]["readout.w_vocab"].shape == (256, 128)


def test_runner_p6_wsd_and_eval_and_critical_batch_harness(tmp_path: Path) -> None:
    """Verify P6 <=3 buckets, WSD, disjoint dev>=14485760, and B0/B1/B2 eval & critical batch probe."""
    bkts = parse_p6_buckets("8x512x16,4x1024x16,2x2048x16")
    assert len(bkts) == 3
    assert resolve_wave103_context_bucket(0.05, True, bkts, (4, 1024, 16)) == (8, 512, 16)
    assert resolve_wave103_context_bucket(0.20, True, bkts, (4, 1024, 16)) == (4, 1024, 16)
    assert resolve_wave103_context_bucket(0.50, True, bkts, (4, 1024, 16)) == (2, 2048, 16)
    assert resolve_wave103_context_bucket(0.50, False, bkts, (4, 1024, 16)) == (4, 1024, 16)
    assert parse_run_args(["--arm", "b2"]).arm == "b2"

    # WSD branched 400M -> 500M schedule
    sched = (100, 0.20, 100_000_000, 0.02, "linear")
    assert compute_wave103_wsd_lr_mult(399_000_000, 6100, 500_000_000, sched) == 1.0
    assert math.isclose(compute_wave103_wsd_lr_mult(450_000_000, 6900, 500_000_000, sched), 0.51, rel_tol=1e-6)
    assert math.isclose(compute_wave103_wsd_lr_mult(500_000_000, 7600, 500_000_000, sched), 0.02, rel_tol=1e-6)

    # Disjoint dev split enforcement (< 14_485_760 must raise!)
    with pytest.raises(ValueError, match="disjoint"):
        validate_wave103_disjoint_dev_split(10_486_784)
    validate_wave103_disjoint_dev_split(WAVE103_P4_DEV_START_IDX)

    # Synthetic B0 and B2 .pt checkpoints -> verify eval_wave103_downstream_and_ttt + wave103_critical_batch_probe
    assert classify_wave103_param_group("readout.dict_m") == "readout_head"
    assert classify_wave103_param_group("readout.p_res") == "readout_head"
    assert classify_wave103_param_group("readout.r_vocab") == "readout_head"
    assert classify_wave103_param_group("inner.read_in.fat_readin.phase_table.phase_fp32") == "phase_tables"
    assert classify_wave103_param_group("inner.blocks.0.mlp.stiefel_up_re") == "trunk_muon"

    for mode in ("full_rank", "cbow_subspace"):
        cfg = Wave103JaxModelConfig(
            d_c=64, n_heads=4, num_layers=8, max_seq_len=64, bipartite_mat_dim=0,
            ve_num_phases=16, num_ve_banks=3, bos_token_id=239, bfloat16_weights=False,
            attn_cfg=Wave103BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
            readout_cfg=Wave103JaxReadoutConfig(
                readout_mode=mode, d_model_ri=128, vocab_size=240, vocab_pad=256, res_dim=16, chunk_tokens=16, enable_int8_ste=True
            ),
        )
        p_a = init_wave103_jax_params(cfg, seed=11)
        p_b = init_wave103_jax_params(cfg, seed=12)
        aux = init_wave103_aux_state(cfg)
        ck_raw = save_wave103_checkpoint_as_torch_pt(p_a, aux, cfg, tmp_path / f"{mode}_raw.pt")
        p_a_q = load_wave103_int8_tables_(p_a, export_wave103_int8_tables(p_a, include_w_vocab=(mode == "full_rank")))
        p_b_q = load_wave103_int8_tables_(p_b, export_wave103_int8_tables(p_b, include_w_vocab=(mode == "full_rank")))
        if mode == "full_rank":
            p_a_q = quantize_w_vocab_int8_(p_a_q)
            p_b_q = quantize_w_vocab_int8_(p_b_q)
        ck_a = save_wave103_checkpoint_as_torch_pt(p_a_q, aux, cfg, tmp_path / f"{mode}_a.pt")
        ck_b = save_wave103_checkpoint_as_torch_pt(p_b_q, aux, cfg, tmp_path / f"{mode}_b.pt")

        with _TrainingShardReadSpy() as spy:
            mdl_raw, _, _ = load_wave103_torch_checkpoint(ck_raw, torch.device("cpu"), no_triton=True, subspace_grad=True)
            p8_raw = run_p8_verification(mdl_raw, torch.device("cpu"), seq_len=32)
            if mode == "full_rank":
                assert p8_raw["int8_delta"] > 0.0 and p8_raw["int8_delta_exact_zero"] is False

            mdl, arch, _ = load_wave103_torch_checkpoint(ck_a, torch.device("cpu"), no_triton=True, subspace_grad=True)
            assert arch == f"wave103_{mode}"
            p8 = run_p8_verification(mdl, torch.device("cpu"), seq_len=32)
            assert p8["int8_delta_exact_zero"] is True
            rep_cb = probe_wave103_checkpoint(
                CriticalBatchProbeConfig(
                    label=f"probe_{mode}", ckpt_path=ck_a, num_microbatches=4, micro_batch=2, seq_len=32, batch_source="synthetic"
                ),
                device=torch.device("cpu"),
            )
            assert rep_cb["b_simple_by_group"]["readout_head"]["signal_g2"] >= 0.0
            assert len(rep_cb["polar_express_cosine_vs_max"]) >= 2

            # Synthetic val file >= 14_485_760 would be 29MB; test soup + P8 + eval_args without touching train shards
            ev_args = parse_eval_args([
                "--checkpoint", str(ck_a), "--ema-checkpoint", str(ck_b), "--soup-out", str(tmp_path / f"{mode}_soup.pt"),
                "--rep64k-only", "--modes", "baseline", "--max-tokens", "0", "--eval-p8", "--cpu", "--no-triton",
            ])
            # Run soup + P8 directly via run_wave103_eval with max_tokens=0, rep64k=False (avoids 10M val shard requirement)
            ev_args.rep64k = False
            ev_args.rep64k_only = False
            rep_ev = run_wave103_eval(ev_args)
            assert rep_ev["soup"] is not None and rep_ev["p8"]["int8_delta_exact_zero"] is True
            assert rep_ev["zero_backward_verified"] is True
        assert spy.violations == []


def test_leaf_to_torch_tensor_guard_cbow_capture_gating_and_multi_soup(tmp_path: Path) -> None:
    """Verify `_leaf_to_torch_tensor` on `torch.Tensor`, `--cbow-capture-every` gating, & `--soup-ckpts`."""
    # 1. _leaf_to_torch_tensor on torch.Tensor (both bfloat16 and float32)
    t_bf16 = torch.randn((4, 8), dtype=torch.bfloat16)
    t_f32 = torch.randn((4, 8), dtype=torch.float32)
    out_bf16 = _leaf_to_torch_tensor(t_bf16)
    out_f32 = _leaf_to_torch_tensor(t_f32)
    assert out_bf16.dtype == torch.bfloat16 and torch.equal(out_bf16, t_bf16)
    assert out_f32.dtype == torch.float32 and torch.equal(out_f32, t_f32)

    # 2. --cbow-capture-every gating & --cooldown-ckpt-fracs parsing
    parsed = parse_run_args(["--arm", "b1", "--cbow-capture-every", "4", "--cooldown-ckpt-fracs", "0.92,0.96"])
    assert int(parsed.cbow_capture_every) == 4
    assert parse_cooldown_ckpt_fracs(parsed.cooldown_ckpt_fracs) == (0.92, 0.96)
    assert format_cooldown_ckpt_name("w103_250m_b1_wsd", 0.92) == "w103_250m_b1_wsd_cd92.pt"
    captured_steps = [s for s in range(1, 13) if should_capture_cbow(s, int(parsed.cbow_capture_every))]
    assert captured_steps == [4, 8, 12]
    assert [s for s in range(1, 5) if should_capture_cbow(s, 1)] == [1, 2, 3, 4]

    # 3. --soup-ckpts across 3 synthetic checkpoints + int8 grid snap (`true_int8_delta == 0.0`)
    cfg = Wave103JaxModelConfig(
        d_c=64, n_heads=4, num_layers=8, max_seq_len=2048, bipartite_mat_dim=0,
        ve_num_phases=16, num_ve_banks=3, bos_token_id=239, bfloat16_weights=False,
        attn_cfg=Wave103BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
        readout_cfg=Wave103JaxReadoutConfig(
            readout_mode="full_rank", d_model_ri=128, vocab_size=240, vocab_pad=256, chunk_tokens=16, enable_int8_ste=True
        ),
    )
    ck_paths = [
        save_wave103_checkpoint_as_torch_pt(
            quantize_w_vocab_int8_(load_wave103_int8_tables_(p := init_wave103_jax_params(cfg, seed=21 + i), export_wave103_int8_tables(p))),
            None,
            cfg,
            tmp_path / f"m_{i}.pt",
        )
        for i in range(3)
    ]
    assert len(resolve_soup_ckpt_paths([f"{ck_paths[0]},{ck_paths[1]}", str(ck_paths[2])])) == 3
    ev_args = parse_eval_args([
        "--soup-ckpts", str(ck_paths[0]), str(ck_paths[1]), str(ck_paths[2]),
        "--soup-out", str(tmp_path / "tri_soup.pt"),
        "--modes", "baseline", "--seq-len", "2048", "--max-tokens", "10485760", "--eval-p8", "--cpu", "--no-triton",
    ])
    assert int(ev_args.max_tokens) == 10_485_760 and int(ev_args.seq_len) == 2048
    ev_args.max_tokens = 0
    rep_ms = run_wave103_eval(ev_args)
    assert rep_ms["soup"] is not None and len(rep_ms["soup"]["soup_sources"]) == 3
    assert rep_ms["p8"]["int8_delta_exact_zero"] is True

    # Verify _build_multi_soup_checkpoint snaps unquantized enable_int8_ste=True inputs back onto the int8 lattice
    ck_unq = [
        save_wave103_checkpoint_as_torch_pt(init_wave103_jax_params(cfg, seed=41 + i), None, cfg, tmp_path / f"unq_{i}.pt")
        for i in range(2)
    ]
    ev_unq = parse_eval_args([
        "--soup-ckpts", str(ck_unq[0]), str(ck_unq[1]), "--soup-out", str(tmp_path / "snapped_soup.pt"),
        "--modes", "baseline", "--max-tokens", "0", "--eval-p8", "--cpu", "--no-triton",
    ])
    rep_snap = run_wave103_eval(ev_unq)
    assert rep_snap["p8"]["int8_delta"] == 0.0 and rep_snap["p8"]["int8_delta_exact_zero"] is True

    # Verify mixed-STE soup ([enable_int8_ste=False, enable_int8_ste=True]) still snaps onto int8 lattice
    cfg_no_ste = replace(cfg, readout_cfg=replace(cfg.readout_cfg, enable_int8_ste=False))
    ck_no_ste = save_wave103_checkpoint_as_torch_pt(
        init_wave103_jax_params(cfg_no_ste, seed=61), None, cfg_no_ste, tmp_path / "no_ste.pt"
    )
    ev_mix = parse_eval_args([
        "--soup-ckpts", str(ck_no_ste), str(ck_paths[0]), "--soup-out", str(tmp_path / "mixed_ste_soup.pt"),
        "--modes", "baseline", "--max-tokens", "0", "--eval-p8", "--cpu", "--no-triton",
    ])
    rep_mix = run_wave103_eval(ev_mix)
    assert rep_mix["p8"]["int8_delta"] == 0.0 and rep_mix["p8"]["int8_delta_exact_zero"] is True


def test_m4_resume_n_shards_cli_flags_and_jax_tpu_eval_parity(tmp_path: Path) -> None:
    """Verify M4 `n_shards` resume preservation, M4 CLI flags, and `eval_wave103_jax_tpu.py` parity."""
    # 1. Branched resume n_shards preservation (`400M -> 500M` keeps 9 shards) + mismatch guard
    mock_res_blob = {"streamer_state": {"shard_lengths": [100_000_000] * 9, "stream_cursors": [400_003_328] * 16}}
    assert resolve_resume_num_shards(500_000_000, mock_res_blob, num_shards_override=0) == 9
    assert resolve_resume_num_shards(500_000_000, None, num_shards_override=0) == 6
    assert resolve_resume_num_shards(500_000_000, mock_res_blob, num_shards_override=7) == 7

    class _DummyStreamer:
        def __init__(self, shard_lengths: list[int]) -> None:
            self.shard_lengths = shard_lengths
            self.total_tokens = sum(shard_lengths)
            self.stream_cursors = [0] * 16
            self.bos_snapped_rows = 0
            self.total_sampled_rows = 0

    st_ok = _DummyStreamer([100_000_000] * 9)
    restore_streamer_state_(st_ok, mock_res_blob["streamer_state"])
    assert st_ok.stream_cursors[0] == 400_003_328
    st_bad = _DummyStreamer([100_000_000] * 6)
    with pytest.raises(ValueError, match="shard_lengths mismatch"):
        restore_streamer_state_(st_bad, mock_res_blob["streamer_state"])

    # 2. M4 hyperparameter & 12L CLI flags
    m4_args = parse_run_args([
        "--muon-lr", "0.028", "--adam-lr", "0.00042", "--beta-lr", "0.025",
        "--beta-freeze-steps", "50", "--beta-ramp-end-step", "200",
        "--num-layers", "12", "--resid-scale", "0.288675",
        "--remat-policy", "half_6", "--plateau-resume-frac", "0.4444", "--num-shards", "9",
    ])
    assert math.isclose(float(m4_args.muon_lr), 0.028)
    assert math.isclose(float(m4_args.adam_lr), 0.00042)
    assert math.isclose(float(m4_args.beta_lr), 0.025)
    assert int(m4_args.beta_freeze_steps) == 50 and int(m4_args.beta_ramp_end_step) == 200
    assert int(m4_args.num_layers) == 12 and math.isclose(float(m4_args.resid_scale), 0.288675, rel_tol=1e-6)
    assert m4_args.remat_policy == "half_6" and math.isclose(float(m4_args.plateau_resume_frac), 0.4444)
    assert int(m4_args.num_shards) == 9

    # 3. eval_wave103_jax_tpu.py pure-CPU helper & CLI smoke checks
    j_args = parse_jax_eval_args([
        "--checkpoint", str(tmp_path / "m.pt"), "--seq-lens", "2048,1024",
        "--modes", "baseline,carry_plus_cal", "--json-out", str(tmp_path / "j_eval.json"),
    ])
    assert j_args.seq_lens == "2048,1024" and j_args.modes == "baseline,carry_plus_cal"
    assert build_stream_chunk_indices(14_502_145, 10_485_760, 2048, 4) == (2048, 4, 1280, 10_485_760)
    assert len(build_refined_cal_grid(1.0, 0.0, JaxScalarCalConfig())) == 25

    class _DummyRope:
        max_seq_len = 2048
        head_dim = 16
        base = 1024.0

    c_np, s_np = compute_rope_cos_sin_f64_np(16, 32, 2_000_000, want_bf16=False)
    c_pt, s_pt = _get_rope_cos_sin_unbounded(_DummyRope(), 32, 2_000_000, torch.float32, torch.device("cpu"))
    assert np.max(np.abs(c_np - c_pt.numpy())) <= 1.0e-6
    assert np.max(np.abs(s_np - s_pt.numpy())) <= 1.0e-6

    cfg_12 = Wave103JaxModelConfig(
        d_c=64, n_heads=4, num_layers=12, resid_scale=1.0 / math.sqrt(12.0), max_seq_len=64,
        bipartite_mat_dim=0, ve_num_phases=16, num_ve_banks=3, bos_token_id=239, bfloat16_weights=False,
        attn_cfg=Wave103BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
        readout_cfg=Wave103JaxReadoutConfig(d_model_ri=128, vocab_size=240, vocab_pad=256, chunk_tokens=16),
    )
    rebuilt = build_model_cfg_from_dict({"d_c": 64, "n_heads": 4, "num_layers": 12, "resid_scale": cfg_12.resid_scale})
    assert rebuilt.num_layers == 12 and math.isclose(rebuilt.resid_scale, 1.0 / math.sqrt(12.0), rel_tol=1e-6)

    if HAS_JAX:
        from qdlblocks_jax.wave103_pallas_quantum_gpt import load_torch_pt_into_wave103_jax, prepare_wave103_step_weights

        cfg_8 = Wave103JaxModelConfig(
            d_c=64, n_heads=4, num_layers=8, max_seq_len=64, bipartite_mat_dim=0,
            ve_num_phases=16, num_ve_banks=3, bos_token_id=239, bfloat16_weights=False,
            attn_cfg=Wave103BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
            readout_cfg=Wave103JaxReadoutConfig(d_model_ri=128, vocab_size=240, vocab_pad=256, chunk_tokens=16),
        )
        p_8 = init_wave103_jax_params(cfg_8, seed=103)
        p_8 = load_wave103_int8_tables_(p_8, export_wave103_int8_tables(p_8, include_w_vocab=False))
        ck_p = save_wave103_checkpoint_as_torch_pt(p_8, None, cfg_8, tmp_path / "p4_parity.pt")
        rng = np.random.default_rng(7)
        synth_toks = rng.integers(0, 238, (512,), dtype=np.int32)
        synth_toks[::37] = 239
        p_j, aux_j, cfg_d, _ = load_torch_pt_into_wave103_jax(ck_p)
        m_cfg = build_model_cfg_from_dict(cfg_d, force_fp32=True)
        hw = prepare_wave103_step_weights(p_j, aux_j, m_cfg, eval_mode=True)
        c_jax = JaxCarryEvalConfig(seq_len=32, batch_size=2, eval_vocab_chunk=16, query_chunk_size=16, local_kv_carry=15, global_kv_carry=32)
        cal_jax = JaxScalarCalConfig(dev_start_idx=256, dev_tokens=128, official_test_end_idx=256)
        res_jax = evaluate_jax_p4_suite_for_seq_len(
            hw, m_cfg, synth_toks, ("baseline", "carry_plus_cal"), c_jax, cal_jax, (256, False)
        )

        mdl_pt, _, _ = load_wave103_torch_checkpoint(ck_p, torch.device("cpu"), no_triton=True)
        synth_t = torch.from_numpy(synth_toks.astype(np.int64))
        c_pt_cfg = CarryEvalConfig(seq_len=32, batch_size=2, eval_vocab_chunk_size=16, local_kv_carry=15, global_kv_carry=32, no_triton=True, use_carry=True)
        cal_pt_cfg = ScalarCalConfig(dev_start_idx=256, dev_tokens=128, official_test_end_idx=256)
        cal_pt = calibrate_scalars_disjoint_dev(mdl_pt, synth_t, cal_pt_cfg, c_pt_cfg)
        pt_base = evaluate_shard0_with_carry(
            mdl_pt, synth_t, Shard0EvalRunSpec(max_tokens=256), replace(c_pt_cfg, use_carry=False), {"baseline": (1.0, 0.0)}
        )
        pt_carry = evaluate_shard0_with_carry(
            mdl_pt, synth_t, Shard0EvalRunSpec(max_tokens=256), c_pt_cfg,
            {"carry_plus_cal": (float(cal_pt["best_beta_mult"]), float(cal_pt["best_lo_bias_delta"]))},
        )
        assert abs(float(res_jax["official_10m"]["baseline"]["val_ce"]) - float(pt_base["baseline"]["val_ce"])) <= 1.0e-3
        assert abs(float(res_jax["official_10m"]["carry_plus_cal"]["val_ce"]) - float(pt_carry["carry_plus_cal"]["val_ce"])) <= 1.0e-3


def test_wave103_torch_model_honors_nonunit_resid_scale(tmp_path: Path) -> None:
    """Verify `Wave103TorchModel.forward_features` applies `cfg_dict['resid_scale']` (12L parity)."""
    from qdlblocks_jax.wave103_pallas_quantum_gpt import (
        Wave103BornAttnConfig,
        Wave103JaxModelConfig,
        Wave103JaxReadoutConfig,
        init_wave103_jax_params,
        save_wave103_checkpoint_as_torch_pt,
    )

    cfg = Wave103JaxModelConfig(
        d_c=32, n_heads=4, num_layers=12, resid_scale=1.0 / math.sqrt(12.0), max_seq_len=32,
        bipartite_mat_dim=0, ve_num_phases=8, num_ve_banks=3, bos_token_id=63, bfloat16_weights=False,
        attn_cfg=Wave103BornAttnConfig(window_size=8, block_q=8, block_k=8, use_pallas=False),
        readout_cfg=Wave103JaxReadoutConfig(d_model_ri=64, vocab_size=64, vocab_pad=64, chunk_tokens=16),
    )
    ck = save_wave103_checkpoint_as_torch_pt(init_wave103_jax_params(cfg, seed=11), None, cfg, tmp_path / "r12.pt")
    mdl, _, _ = load_wave103_torch_checkpoint(ck, torch.device("cpu"), no_triton=True)
    x = torch.randint(0, 62, (1, 16), dtype=torch.long)
    with torch.no_grad():
        h_scaled = mdl.forward_features(x)
        h_unscaled = mdl.inner.forward_features(x)
    assert math.isclose(mdl.resid_scale, cfg.resid_scale, rel_tol=1.0e-6)
    assert float((h_scaled - h_unscaled).abs().max().item()) > 1.0e-3
    mdl_ckpt, _, _ = load_wave103_torch_checkpoint(ck, torch.device("cpu"), no_triton=True, subspace_grad=True, checkpoint_blocks=True)
    assert mdl_ckpt.inner.cfg.checkpoint_blocks is True
    y = torch.randint(0, 62, (1, 16), dtype=torch.long)
    loss_sc = mdl.forward_loss(x, y, eval_mode=False)
    loss_ck = mdl_ckpt.forward_loss(x, y, eval_mode=False)
    assert math.isclose(float(loss_sc.item()), float(loss_ck.item()), rel_tol=1.0e-6)
    loss_ck.backward()
    assert mdl_ckpt.inner.blocks[0].out_proj.weight_re.grad is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-v", __file__]))
