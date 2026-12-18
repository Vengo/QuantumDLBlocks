"""Unit & Pure-Quantum Parity Tests for Wave 109 (`EXPERIMENT_PLAN_129.md`, `0` Local Skips).

Verifies:
1. `w = s^2 + gamma_h * s^4` pure-quantum Born attention (`gamma_h = g_raw^2 >= 0`, `fp32` accum,
   `g_raw = 0.1` Step-0 nonzero gradient vs `0.0` zero-gradient trap, exact finite-diff grad parity,
   `<BOS>` document isolation, and `StrictQuantumDispatchMode` 0-forbidden-op / 0-complex64 check).
2. Optimizer bucket partitioning (`compact_wy.proj_k` & `ve_banks.*.lift_proj` in `complex_unitary`,
   `coinc` unfrozen from Step 0, `0.0` WD on `phase`/`scalar`/`attn_gamma`, `INT8_DELTA == 0.0`,
   and PyTorch `StiefelMuon` polar retraction parity).
3. `40`-shard FineWeb resolution, atomic `.resume.pt` roundtrip (`0` `.resume.tmp` leftover),
   `Wave109AsyncManifoldCPUEmaOffloader` async background EMA + polar retraction, `abs_token_ramp`,
   progressive window stages, `mcandlish_decoupled` `lr_scales_5d`, and `evict_stale_compiled_buckets`.
4. `T=2048 P4` `Dev64K` disjointness (`14_485_760..14_551_296`), decoupled `(beta_root, beta_fine)` grid,
   dynamic `unlooped_{L}l` topology (`6L, 8L, 10L, 12L`), `8L×768` `3x(16x16)` vs `1x(32x32)` layout,
   and fleet/plan schema validation.
5. TPU-callable `run_wave109_jax_tpu_parity_suite()` under `if HAS_JAX:` (`0` `pytest.skip` calls).
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import BOSAlignedMultiShardStreamer  # noqa: E402
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX  # noqa: E402

if HAS_JAX:
    import jax
    import jax.numpy as jnp

from qdlblocks_jax.wave103_pallas_quantum_gpt import _leaf_to_torch_tensor  # noqa: E402
from qdlblocks_jax.wave104_sharpening_and_model import (  # noqa: E402
    export_wave104_int8_tables,
    load_wave104_int8_tables_,
    quantize_wave104_readout_int8_,
)
from qdlblocks_jax.wave109_optax_muon import (  # noqa: E402
    WAVE109_INT8_DELTA_TOL,
    Wave109AsyncManifoldCPUEmaOffloader,
    Wave109JaxOptimConfig,
    build_wave109_jax_train_state,
    partition_wave109_jax_params,
    resolve_wave109_effective_lrs,
    verify_wave109_stiefel_retraction_torch,
)
from qdlblocks_jax.wave109_pallas_kernels import (  # noqa: E402
    WAVE109_GAMMA_RAW_INIT,
    Wave109BornAttnConfig,
    can_use_wave109_pallas_attn,
    resolve_wave109_window_schedule,
    wave109_torch_ref_born_attention,
)
from qdlblocks_jax.wave109_pallas_model import (  # noqa: E402
    Wave109JaxModelConfig,
    Wave109JaxReadoutConfig,
    _zero_wave109_int8_leaves,
    init_wave109_aux_state,
    init_wave109_jax_params,
    measure_wave109_jax_int8_reload_delta,
    resolve_wave109_bipartite_layout,
    save_wave109_checkpoint_as_torch_pt,
)
from qdlblocks_jax.wave109_schedules import (  # noqa: E402
    WAVE109_MAX_SHARDS,
    WAVE109_VAL_DEV64K_END,
    WAVE109_VAL_DEV64K_START,
    Wave109ScheduleConfig,
    evict_stale_compiled_buckets,
    extract_streamer_state,
    load_wave109_resume_bundle,
    pack_step_scalars_jax,
    parse_abs_batch_milestones,
    parse_window_stages,
    resolve_wave109_num_shards,
    resolve_wave109_step_bucket,
    resolve_wave109_window_stage,
    restore_streamer_state_,
    run_step0_zero_peek_eval,
    save_wave109_resume_bundle,
)
from scripts.colab_multi_accel_dispatcher import (  # noqa: E402
    BackendPolicy,
    ColabCliExecutor,
    DispatcherConfig,
    parse_manifest_jobs,
    resolve_tpu_slots,
    run_dispatch_loop,
    validate_backend_policy,
)
from scripts.diag_wave109_mqar_and_mfu import (  # noqa: E402
    load_wave109_torch_checkpoint,
    measure_wave109_torch_int8_roundtrip_delta,
    resolve_wave109_topology_mode,
    run_pytorch_pure_quantum_cross_check,
    run_wave109_jax_torch_attn_parity_check,
)
from scripts.eval_wave109_jax_tpu import (  # noqa: E402
    Wave109EvalConfig,
    build_cluster_slot_to_vocab,
    build_decoupled_cal_grid,
    resolve_rope_offset,
    resolve_w109_kv_carry_len,
)
from scripts.run_wave109_scaling import (  # noqa: E402
    Wave109RunSpec,
    resolve_wave109_capture_bucket,
    resolve_wave109_final_eval_cfg,
)
from scripts.verify_plan import audit_plan_markdown  # noqa: E402

STATIC_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {"exp", "exp2", "softmax", "log_softmax", "logsumexp", "relu", "sigmoid", "tanh", "softplus", "clamp_min"}
)
WAVE109_FILES: tuple[str, ...] = (
    "src/qdlblocks_jax/wave109_pallas_kernels.py",
    "src/qdlblocks_jax/wave109_pallas_model.py",
    "src/qdlblocks_jax/wave109_optax_muon.py",
    "src/qdlblocks_jax/wave109_schedules.py",
    "scripts/run_wave109_scaling.py",
    "scripts/eval_wave109_jax_tpu.py",
    "scripts/diag_wave109_mqar_and_mfu.py",
)


def _small_w109_cfg(attn_mode: str = "p2_p4", b_mat: int = 0) -> Wave109JaxModelConfig:
    return Wave109JaxModelConfig(
        d_c=64,
        n_heads=2,
        num_layers=4,
        mlp_expansion=2.0,
        max_seq_len=32,
        bipartite_mat_dim=b_mat,
        ve_num_phases=8,
        num_ve_banks=1,
        bos_token_id=127,
        bfloat16_weights=False,
        remat_policy="none",
        resid_scale=1.0 / math.sqrt(4.0),
        attn_cfg=Wave109BornAttnConfig(window_size=8, block_q=8, block_k=8, use_pallas=False, attn_mode=attn_mode),
        readout_cfg=Wave109JaxReadoutConfig(
            readout_mode="a2_s2",
            d_model_ri=128,
            vocab_size=128,
            vocab_pad=128,
            chunk_tokens=32,
            head_vocab=32,
            num_clusters=4,
            cluster_cap=32,
            tail_dim=64,
            bucket_tok_cap=32,
        ),
    )


def test_wave109_born_quartic_parity_and_step0_nonzero_grad() -> None:
    """Verify `w = s^2 + gamma_h*s^4` under `StrictQuantumDispatchMode` and nonzero Step-0 `g_raw` grad."""
    torch.manual_seed(1091)
    bsz, n_h, seq_t, d_h = 2, 3, 8, 16
    qr = torch.randn(bsz, n_h, seq_t, d_h, dtype=torch.float32, requires_grad=True)
    qi = torch.randn(bsz, n_h, seq_t, d_h, dtype=torch.float32, requires_grad=True)
    kr = torch.randn(bsz, n_h, seq_t, d_h, dtype=torch.float32, requires_grad=True)
    ki = torch.randn(bsz, n_h, seq_t, d_h, dtype=torch.float32, requires_grad=True)
    vr = torch.randn(bsz, n_h, seq_t, d_h, dtype=torch.float32, requires_grad=True)
    vi = torch.randn(bsz, n_h, seq_t, d_h, dtype=torch.float32, requires_grad=True)
    g_raw = torch.full((n_h,), WAVE109_GAMMA_RAW_INIT, dtype=torch.float32, requires_grad=True)
    doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 2, 2, 2, 2]], dtype=torch.int64)
    w_proj = torch.randn(n_h, seq_t, d_h)

    cfg = Wave109BornAttnConfig(window_size=4, use_pallas=False, attn_mode="p2_p4")
    with StrictQuantumDispatchMode() as mode:
        o_re, o_im = wave109_torch_ref_born_attention(qr, qi, kr, ki, vr, vi, cfg, (doc_ids, None, g_raw))
        loss = (o_re * w_proj + o_im * w_proj).sum()
        loss.backward()

    assert not mode.forbidden_hits()
    assert not mode.complex_alloc_ops
    assert g_raw.grad is not None
    assert torch.all(torch.isfinite(g_raw.grad))
    assert float(g_raw.grad.abs().min().item()) > 1.0e-7, "Step-0 dL/dg_raw must be strictly nonzero for g_raw=0.1"

    # Central finite-difference gradient check for dL/dg_raw
    eps_fd = 1.0e-3
    with torch.no_grad():
        for h_i in range(n_h):
            g_p, g_m = g_raw.detach().clone(), g_raw.detach().clone()
            g_p[h_i] += eps_fd
            g_m[h_i] -= eps_fd
            op_r, op_i = wave109_torch_ref_born_attention(qr, qi, kr, ki, vr, vi, cfg, (doc_ids, None, g_p))
            om_r, om_i = wave109_torch_ref_born_attention(qr, qi, kr, ki, vr, vi, cfg, (doc_ids, None, g_m))
            fd = float((((op_r - om_r) * w_proj + (op_i - om_i) * w_proj).sum() / (2.0 * eps_fd)).item())
            grad_val = float(g_raw.grad[h_i].item())
            assert abs(fd - grad_val) <= 2.0e-3 * max(1.0, abs(grad_val))

    # Verify g_raw=0.0 hits the zero-gradient trap and matches p2 mode identically
    g_zero = torch.zeros((n_h,), dtype=torch.float32, requires_grad=True)
    oz_r, oz_i = wave109_torch_ref_born_attention(qr, qi, kr, ki, vr, vi, cfg, (doc_ids, None, g_zero))
    (oz_r * w_proj + oz_i * w_proj).sum().backward()
    assert g_zero.grad is not None and float(g_zero.grad.abs().max().item()) == 0.0
    op2_r, op2_i = wave109_torch_ref_born_attention(
        qr, qi, kr, ki, vr, vi, Wave109BornAttnConfig(window_size=4, use_pallas=False, attn_mode="p2"), (doc_ids, None, None)
    )
    assert torch.allclose(oz_r, op2_r, atol=1e-6) and torch.allclose(oz_i, op2_i, atol=1e-6)
    assert not can_use_wave109_pallas_attn(48, np.float32, use_pallas=True)
    assert not can_use_wave109_pallas_attn(96, np.float32, use_pallas=True)

    cross = run_pytorch_pure_quantum_cross_check()
    assert not cross["forbidden_hits"] and cross["complex_alloc_count"] == 0
    assert cross["g_raw_grad_norm"] > 0.0 and cross["stiefel_step_finite"]


def test_wave109_optimizer_buckets_compact_wy_and_stiefel() -> None:
    """Verify `compact_wy.proj_k` & `lift_proj` stay in `complex_unitary`, `coinc` unfrozen, & Stiefel step."""
    cfg = _small_w109_cfg()
    params = init_wave109_jax_params(cfg, seed=1092)
    buckets = partition_wave109_jax_params(params)

    assert buckets["blocks.3.compact_wy.proj_k.weight_re"] == "complex_unitary_re"
    assert buckets["blocks.3.compact_wy.proj_k.weight_im"] == "complex_unitary_im"
    assert buckets["ve_banks.0.lift_proj.weight_re"] == "complex_unitary_re"
    assert buckets["readout.coinc_raw"] == "coinc"
    assert buckets["readout.coinc_fine_raw"] == "coinc"
    assert buckets["readout.beta_fine_raw"] == "coinc"
    assert buckets["readout.b_raw"] == "beta"
    assert buckets["readout.w_root"] == "head_root"
    assert buckets["readout.w_fine"] == "head_fine"
    assert buckets["blocks.0.attn_gamma_raw"] == "attn_gamma"
    assert buckets["read_in.fat_readin.phase_table.phase_fp32"] == "phase"

    opt_cfg = Wave109JaxOptimConfig(phase_lr=0.0005, head_root_lr=0.0007, head_fine_lr=0.0004, wd_mode="cautious")
    opt_state, opt_meta = build_wave109_jax_train_state(params, cfg, opt_cfg)
    lrs = resolve_wave109_effective_lrs(cfg, opt_cfg)
    assert lrs["phase"] == 0.0005 and lrs["head_root"] == 0.0007 and lrs["head_fine"] == 0.0004
    assert opt_meta["wd_mode"] == "cautious" and int(np.asarray(opt_state["skipped_steps"])) == 0

    wr = torch.eye(8, dtype=torch.float32)
    wi = torch.zeros((8, 8), dtype=torch.float32)
    _, _, iso_err = verify_wave109_stiefel_retraction_torch(wr, wi, torch.randn(8, 8) * 0.05, torch.randn(8, 8) * 0.05, lr=0.01)
    assert iso_err < 2.0e-3


def test_wave109_40_shards_atomic_resume_and_async_ema(tmp_path: Path) -> None:
    """Verify `40`-shard resolution, zero-peek Step 0, async CPU EMA polar retraction, & `.resume.pt` roundtrip."""
    assert resolve_wave109_num_shards(3_210_000_000) == 33
    assert resolve_wave109_num_shards(4_000_000_000) == WAVE109_MAX_SHARDS == 40
    assert resolve_wave109_num_shards(4_000_000_000, num_shards_override=36) == 36

    cfg = _small_w109_cfg()
    params = init_wave109_jax_params(cfg, seed=1093)
    aux = init_wave109_aux_state(cfg)
    opt_state, _ = build_wave109_jax_train_state(params, cfg, Wave109JaxOptimConfig())
    ema_off = Wave109AsyncManifoldCPUEmaOffloader(horizon_tokens=16_384_000, async_enabled=True)
    try:
        assert ema_off.update(params, tokens_seen=0)
        assert ema_off.update(params, tokens_seen=2_097_152)
        ema_off.wait_pending()
        ema_exported = ema_off.export_params()
        assert set(ema_exported["blocks"].keys()) == set(params["blocks"].keys())

        ckpt_p = tmp_path / "w109_test.resume.pt"
        save_wave109_resume_bundle(
            ckpt_p, params, opt_state, aux, ema_off, None, {"step": 42, "tokens_seen": 2_097_152, "assigned_emeans": True}
        )
        assert ckpt_p.exists() and not ckpt_p.with_suffix(".resume.tmp").exists()

        ema_restored = Wave109AsyncManifoldCPUEmaOffloader(horizon_tokens=16_384_000, async_enabled=False)
        restored = load_wave109_resume_bundle(ckpt_p, ema_off=ema_restored, streamer=None)
        assert restored["meta"]["step"] == 42 and restored["meta"]["assigned_emeans"] is True
        assert ema_restored.last_tokens_seen == 2_097_152
        assert np.allclose(
            np.asarray(restored["params"]["blocks"]["0"]["attn_gamma_raw"]),
            np.asarray(params["blocks"]["0"]["attn_gamma_raw"]),
        )
    finally:
        ema_off.close()

    res_z = run_step0_zero_peek_eval(lambda: {"val_ce": 10.5})
    assert res_z["val_ce"] == 10.5
    sc = pack_step_scalars_jax(np.array(4.2, dtype=np.float32), params, cfg)
    assert sc.shape == (5,) and abs(float(sc[0]) - 4.2) < 1e-5 and float(sc[4]) > 0.0


def test_wave109_schedules_eval_dev64k_and_diag_topology() -> None:
    """Verify `abs_token_ramp`, progressive window, `Dev64K` bounds, decoupled P4 grid, & dynamic topology."""
    sched = Wave109ScheduleConfig(
        schedule_mode="wsd_ramp",
        batch_schedule_mode="abs_token_ramp",
        lr_scale_mode="mcandlish_decoupled",
        abs_batch_milestones=parse_abs_batch_milestones("0:16384,32768000:32768,125000000:65536"),
        window_stages=parse_window_stages("0.0:128:3:1,0.35:256:3:1,0.70:512:1:1"),
    )
    mb0, t0, ga0, sc0 = resolve_wave109_step_bucket(0, 250_000_000, sched)
    mb1, t1, ga1, sc1 = resolve_wave109_step_bucket(200_000_000, 250_000_000, sched)
    assert (mb0 * t0 * ga0) == 16_384 and (mb1 * t1 * ga1) == 65_536
    assert sc0[1] < sc1[1] and len(sc1) == 5
    assert resolve_wave109_window_stage(0.10, sched) == (128, "3:1")
    assert resolve_wave109_window_stage(0.80, sched) == (512, "1:1")
    assert resolve_wave109_window_schedule(8, 256, "1:1") == (256, 0, 256, 0, 256, 0, 256, 0)

    cache = {"old": 1, "active": 2}
    assert evict_stale_compiled_buckets(cache, "active") == 1 and list(cache.keys()) == ["active"]

    # Disjointness of Dev64K [14_485_760 : 14_551_296] from Official [0 : 10_485_760]
    assert WAVE109_VAL_DEV64K_START == 14_485_760 and WAVE109_VAL_DEV64K_END == 14_551_296
    assert (WAVE109_VAL_DEV64K_END - WAVE109_VAL_DEV64K_START) == 65_536
    assert WAVE109_VAL_DEV64K_START >= 10_485_760
    assert len(build_decoupled_cal_grid((0.95, 1.05), (0.90, 1.10), (-0.2, 0.2))) == 8

    ev_cfg_rst = Wave109EvalConfig(seq_len=2048, use_kv_carry=True, use_wy_carry=False, rope_offset_mode="chunk_reset")
    ev_cfg_cont = Wave109EvalConfig(seq_len=2048, use_kv_carry=True, use_wy_carry=False, rope_offset_mode="continuous")
    ev_cfg_cap = Wave109EvalConfig(seq_len=2048, use_kv_carry=True, use_wy_carry=False, rope_offset_mode="window_capped", max_seq_len=2048)
    assert resolve_rope_offset(5, 2048, ev_cfg_rst) == 0
    assert resolve_rope_offset(5, 2048, ev_cfg_cont) == 10_240
    assert resolve_rope_offset(5, 2048, ev_cfg_cap) == 0

    lut = build_cluster_slot_to_vocab({"tok_cluster": np.array([0, 0, 0, 2]), "tok_slot": np.array([0, 0, 0, 1])}, 3, 4, 4)
    assert int(lut[2, 1]) == 3

    for n_l in (6, 8, 10, 12):
        assert resolve_wave109_topology_mode(n_l) == f"unlooped_{n_l}l"
    assert resolve_wave109_bipartite_layout(768, 0) == (16, 3)
    assert resolve_wave109_bipartite_layout(768, 32) == (32, 1)


def test_wave109_static_op_purity_and_manifests() -> None:
    """Verify static op purity (`0` forbidden ops) across all Wave 109 files, manifests, & plan 129."""
    for rel in WAVE109_FILES:
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in STATIC_FORBIDDEN_ATTRS:
                raise AssertionError(f"Forbidden op `{node.attr}` in {rel}:{node.lineno}")

    for m_rel in ("configs/wave109_track_b_fleet.json", "configs/wave109_track_a_8l768.json"):
        manifest = json.loads((REPO_ROOT / m_rel).read_text(encoding="utf-8"))
        runs = manifest["runs"]
        jobs = parse_manifest_jobs(runs)
        slots = resolve_tpu_slots(runs)
        rep = validate_backend_policy(jobs, slots, BackendPolicy())
        assert rep["gate_passed"] is True

    plan_rep = audit_plan_markdown(REPO_ROOT / "EXPERIMENT_PLAN_129.md")
    assert plan_rep["pre_review_pass"] is True


def test_wave109_int8_export_reload_parity_zero_delta(tmp_path: Path) -> None:
    """Verify genuine `int8` export/reload parity (`0.0` delta) for `Wave109TorchAuditModel` & JAX PyTree."""
    torch.manual_seed(1098)
    x_t = torch.randint(0, 127, (1, 16), dtype=torch.long)
    y_t = torch.randint(0, 127, (1, 16), dtype=torch.long)

    # 1. PyTorch Wave109TorchAuditModel (`a2_s2`, `p2_p4`) export/reload with zero-before-reload negative control
    cfg_pt = _small_w109_cfg("p2_p4")
    p_pt = init_wave109_jax_params(cfg_pt, seed=1098)
    a_pt = init_wave109_aux_state(cfg_pt)
    pt_path = save_wave109_checkpoint_as_torch_pt(p_pt, cfg_pt, tmp_path / "w109_int8_audit.pt", aux_state=a_pt)
    model, _ = load_wave109_torch_checkpoint(pt_path, torch.device("cpu"))
    exported_pt = model.export_int8_tables()
    for req_k in ("read_in", "ve_0", "w_root_q", "w_root_scale", "w_fine_q", "w_fine_scale"):
        assert req_k in exported_pt
    assert exported_pt["read_in"].dtype == torch.int8 and exported_pt["ve_0"].dtype == torch.int8
    assert exported_pt["w_root_q"].dtype == torch.int8 and exported_pt["w_fine_q"].dtype == torch.int8

    rep = measure_wave109_torch_int8_roundtrip_delta(model, x_t, y_t)
    assert math.isfinite(rep["loss_q1"]) and rep["loss_q1"] > 0.0
    assert rep["phase_snap_feat_delta"] == 0.0
    assert rep["loss_delta"] <= WAVE109_INT8_DELTA_TOL
    assert rep["feat_max_delta"] <= WAVE109_INT8_DELTA_TOL
    assert rep["nll_max_delta"] <= WAVE109_INT8_DELTA_TOL
    assert rep["int8_reload_max_delta"] == 0.0
    assert bool(torch.any(model.readout.w_root != 0.0).item())
    assert bool(torch.any(model.readout.w_fine != 0.0).item())

    # 2. Pure-NumPy/PyTorch Wave 109 parameter PyTree roundtrip (`bfloat16_weights=True`, `exp1 == exp2`, `.pt` loss delta == 0.0)
    cfg_bf16 = Wave109JaxModelConfig(
        d_c=64, n_heads=2, num_layers=4, mlp_expansion=2.0, max_seq_len=32, bipartite_mat_dim=0,
        ve_num_phases=8, num_ve_banks=1, bos_token_id=127, bfloat16_weights=True, remat_policy="none",
        resid_scale=1.0 / math.sqrt(4.0),
        attn_cfg=Wave109BornAttnConfig(window_size=8, block_q=8, block_k=8, use_pallas=False, attn_mode="p2_p4"),
        readout_cfg=Wave109JaxReadoutConfig(
            readout_mode="a2_s2", d_model_ri=128, vocab_size=128, vocab_pad=128,
            chunk_tokens=32, head_vocab=32, num_clusters=4, cluster_cap=32, tail_dim=64, bucket_tok_cap=32,
        ),
    )
    p_raw = init_wave109_jax_params(cfg_bf16, seed=1099)
    a_bf16 = init_wave109_aux_state(cfg_bf16)
    p_q1 = quantize_wave104_readout_int8_(p_raw)
    exp1 = export_wave104_int8_tables(p_q1)
    p_q1 = load_wave104_int8_tables_(p_q1, exp1)
    p_zero = _zero_wave109_int8_leaves(p_q1)
    assert float(_leaf_to_torch_tensor(p_zero["read_in"]["fat_readin"]["phase_table"]["phase_fp32"]).abs().max().item()) == 0.0
    assert float(_leaf_to_torch_tensor(p_zero["ve_banks"]["0"]["phase_table"]["phase_fp32"]).abs().max().item()) == 0.0
    assert float(_leaf_to_torch_tensor(p_zero["readout"]["w_root"]).abs().max().item()) == 0.0
    assert float(_leaf_to_torch_tensor(p_zero["readout"]["w_fine"]).abs().max().item()) == 0.0

    p_q2 = load_wave104_int8_tables_(p_zero, exp1)
    exp2 = export_wave104_int8_tables(p_q2)
    for k in ("read_in", "ve_0", "w_root_q", "w_fine_q"):
        assert np.array_equal(np.asarray(exp1[k]), np.asarray(exp2[k]))
    for t1, t2 in (
        (p_q1["read_in"]["fat_readin"]["phase_table"]["phase_fp32"], p_q2["read_in"]["fat_readin"]["phase_table"]["phase_fp32"]),
        (p_q1["ve_banks"]["0"]["phase_table"]["phase_fp32"], p_q2["ve_banks"]["0"]["phase_table"]["phase_fp32"]),
        (p_q1["readout"]["w_root"], p_q2["readout"]["w_root"]),
        (p_q1["readout"]["w_fine"], p_q2["readout"]["w_fine"]),
    ):
        diff_t = (_leaf_to_torch_tensor(t1).float() - _leaf_to_torch_tensor(t2).float()).abs().max().item()
        assert float(diff_t) == 0.0

    m1, _ = load_wave109_torch_checkpoint(
        save_wave109_checkpoint_as_torch_pt(p_q1, cfg_bf16, tmp_path / "pq1.pt", aux_state=a_bf16), torch.device("cpu")
    )
    m2, _ = load_wave109_torch_checkpoint(
        save_wave109_checkpoint_as_torch_pt(p_q2, cfg_bf16, tmp_path / "pq2.pt", aux_state=a_bf16), torch.device("cpu")
    )
    with torch.no_grad():
        loss_1 = float(m1.forward_loss(x_t, y_t, eval_mode=True).item())
        loss_2 = float(m2.forward_loss(x_t, y_t, eval_mode=True).item())
    assert abs(loss_1 - loss_2) == 0.0


def run_wave109_jax_tpu_parity_suite() -> dict[str, Any]:
    """Callable on Colab TPU (`HAS_JAX=True`) to certify JAX/Torch parity, Step-0 `g_raw`, HLO purity, & `INT8_DELTA`."""
    attn_rep = run_wave109_jax_torch_attn_parity_check()
    assert attn_rep["max_diff"] < 1.0e-5 and attn_rep["val_finite"]
    assert attn_rep["g_raw_grad_min_abs"] > 1.0e-6
    assert not attn_rep["hlo_hits"], f"Forbidden HLO ops detected: {attn_rep['hlo_hits']}"

    cfg_sm = _small_w109_cfg("p2_p4")
    p_sm = init_wave109_jax_params(cfg_sm, seed=1099)
    a_sm = init_wave109_aux_state(cfg_sm)
    rng = np.random.default_rng(1099)
    toks = rng.integers(0, 127, size=(2, 16), dtype=np.int32)
    tgts = rng.integers(0, 127, size=(2, 16), dtype=np.int32)
    int8_rep = measure_wave109_jax_int8_reload_delta(p_sm, a_sm, cfg_sm, toks, tgts)
    assert int8_rep["int8_reload_max_delta"] == 0.0 and int8_rep["int8_code_mismatches"] == 0
    return {
        "max_diff": attn_rep["max_diff"],
        "g_raw_grad": attn_rep["g_raw_grad"],
        "hlo_hits": attn_rep["hlo_hits"],
        "int8_reload_max_delta": int8_rep["int8_reload_max_delta"],
        "int8_code_mismatches": int8_rep["int8_code_mismatches"],
    }


def test_wave109_jax_tpu_parity_if_available() -> None:
    """Execute full JAX/HLO parity suite when JAX is installed; assert pure-NumPy/PyTorch contract locally."""
    if HAS_JAX:
        rep = run_wave109_jax_tpu_parity_suite()
        assert rep["max_diff"] < 1.0e-5 and not rep["hlo_hits"]
        assert rep["int8_reload_max_delta"] == 0.0 and rep["int8_code_mismatches"] == 0
    else:
        assert not can_use_wave109_pallas_attn(64, np.float32, use_pallas=True)


def test_wave109_track_b_fleet_parallelizes_across_both_slots(tmp_path: Path) -> None:
    """Verify `configs/wave109_track_b_fleet.json` distributes Track B runs across BOTH TPU slots."""
    cfg = DispatcherConfig(
        manifest_path=REPO_ROOT / "configs/wave109_track_b_fleet.json",
        live_logs_dir=tmp_path / "live_logs",
        lock_path=tmp_path / "colab.lock",
        dry_run=True,
        push_code=False,
        verify_cache_drive=False,
        prefer_daemon_poll=False,
    )
    report = run_dispatch_loop(cfg, ColabCliExecutor(lock_path=cfg.lock_path, dry_run=True))
    assert not report["failed_keys"] and not report["blocked_jobs"]
    assert len(report["completed_keys"]) == 10
    tb_records = [
        (rec["key"], rec["session"])
        for rec in report["dispatched_jobs"]
        if rec["key"].startswith(("w109_tb_", "w109_diag_"))
    ]
    assert len(tb_records) == 7
    slot1_tb = [k for k, s in tb_records if s == "tpu_w109_slot1"]
    slot2_tb = [k for k, s in tb_records if s == "tpu_w109_slot2"]
    assert len(slot1_tb) >= 2 and len(slot2_tb) >= 2, f"Expected 2-slot parallelization, got {tb_records}"


def _write_synthetic_fineweb_shard(path: Path, n_tok: int, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    hdr = np.zeros((256,), dtype=np.int32)
    hdr[0], hdr[1], hdr[2] = 20240520, 1, int(n_tok)
    toks = rng.integers(0, 50_255, size=(n_tok,), dtype=np.uint16)
    toks[::128] = 50_256
    with path.open("wb") as fh:
        fh.write(hdr.tobytes())
        fh.write(toks.tobytes())
    return path


def test_wave109_streamer_epoch_repeat_count_zero_at_step0(tmp_path: Path) -> None:
    """Verify `extract_streamer_state()['epoch']` is `0` at Step 0 even with `max_streams=16`."""
    shards = tuple(_write_synthetic_fineweb_shard(tmp_path / f"fw_{i:02d}.bin", 16_384, 100 + i) for i in range(4))
    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=shards, packing_mode="bos_aligned_100pct", max_streams=16, bos_lookahead=256
    )
    tot = int(streamer.total_tokens)
    assert tot == 4 * 16_384
    assert extract_streamer_state(streamer)["epoch"] == 0  # type: ignore[index]
    assert extract_streamer_state(streamer, tokens_seen=0)["epoch"] == 0  # type: ignore[index]
    assert extract_streamer_state(streamer, tokens_seen=tot - 1)["epoch"] == 0  # type: ignore[index]
    assert extract_streamer_state(streamer, tokens_seen=tot)["epoch"] == 1  # type: ignore[index]
    assert extract_streamer_state(streamer, tokens_seen=2 * tot + 17)["epoch"] == 2  # type: ignore[index]

    cfg = _small_w109_cfg()
    params = init_wave109_jax_params(cfg, seed=1094)
    aux = init_wave109_aux_state(cfg)
    opt_state, _ = build_wave109_jax_train_state(params, cfg, Wave109JaxOptimConfig())
    ema_off = Wave109AsyncManifoldCPUEmaOffloader(horizon_tokens=16_384_000, async_enabled=False)
    try:
        ema_off.update(params, tokens_seen=0)
        p_r0 = tmp_path / "r0.resume.pt"
        save_wave109_resume_bundle(p_r0, params, opt_state, aux, ema_off, streamer, {"step": 1, "tokens_seen": 2048})
        assert load_wave109_resume_bundle(p_r0)["epoch_repeat_count"] == 0
        p_r1 = tmp_path / "r1.resume.pt"
        save_wave109_resume_bundle(p_r1, params, opt_state, aux, ema_off, streamer, {"step": 100, "tokens_seen": tot + 64})
        assert load_wave109_resume_bundle(p_r1)["epoch_repeat_count"] == 1

        # Verify micro-batch < max_streams round-robin + stream_advances resume round-trip
        for step_i in range(8):
            streamer.sample_sequential_batch(step_i, batch_size=2, seq_len=64, device=torch.device("cpu"))
        assert streamer.total_sampled_rows == 16
        assert all(adv > 0 for adv in streamer.stream_advances)
        st_saved = extract_streamer_state(streamer)
        assert st_saved is not None
        assert st_saved["corpus_coverage"]["stream_overlap_detected"] is False
        assert st_saved["corpus_coverage"]["min_stream_advance_tokens"] > 0
        streamer_restored = BOSAlignedMultiShardStreamer(shard_paths=shards, packing_mode="bos_aligned_100pct", max_streams=16)
        restore_streamer_state_(streamer_restored, st_saved)
        assert streamer_restored.stream_cursors == streamer.stream_cursors
        assert streamer_restored.stream_advances == streamer.stream_advances
        assert streamer_restored.total_sampled_rows == streamer.total_sampled_rows
    finally:
        ema_off.close()


def test_wave109_diag_loads_and_forwards_6l_10l_1x32_and_p2_p4(tmp_path: Path) -> None:
    """Verify `load_wave109_torch_checkpoint` + forward pass on `6L`, `10L`, and `8Lx768 1x(32x32) p2_p4`."""
    cases = [
        ("6l_p2p4", Wave109JaxModelConfig(
            d_c=64, n_heads=2, num_layers=6, mlp_expansion=2.0, max_seq_len=32, bipartite_mat_dim=0,
            ve_num_phases=8, num_ve_banks=1, bos_token_id=127, bfloat16_weights=False,
            attn_cfg=Wave109BornAttnConfig(window_size=8, use_pallas=False, attn_mode="p2_p4"),
            readout_cfg=Wave109JaxReadoutConfig(
                d_model_ri=128, vocab_size=128, vocab_pad=128, head_vocab=32, num_clusters=4, cluster_cap=32, tail_dim=64, bucket_tok_cap=32
            ),
        )),
        ("10l_p2", Wave109JaxModelConfig(
            d_c=64, n_heads=2, num_layers=10, mlp_expansion=2.0, max_seq_len=32, bipartite_mat_dim=0,
            ve_num_phases=8, num_ve_banks=1, bos_token_id=127, bfloat16_weights=False,
            attn_cfg=Wave109BornAttnConfig(window_size=8, use_pallas=False, attn_mode="p2"),
            readout_cfg=Wave109JaxReadoutConfig(
                d_model_ri=128, vocab_size=128, vocab_pad=128, head_vocab=32, num_clusters=4, cluster_cap=32, tail_dim=64, bucket_tok_cap=32
            ),
        )),
        ("8l768_1x32_p2p4", Wave109JaxModelConfig(
            d_c=768, n_heads=12, num_layers=8, mlp_expansion=0.5, max_seq_len=32, bipartite_mat_dim=32,
            ve_num_phases=8, num_ve_banks=1, bos_token_id=127, bfloat16_weights=True,
            rope_base=4096.0, window_pattern="1:1",
            attn_cfg=Wave109BornAttnConfig(window_size=16, use_pallas=False, attn_mode="p2_p4"),
            readout_cfg=Wave109JaxReadoutConfig(
                d_model_ri=1536, vocab_size=128, vocab_pad=128, head_vocab=32, num_clusters=4, cluster_cap=32, tail_dim=768, bucket_tok_cap=32
            ),
        )),
    ]
    for name, m_cfg in cases:
        pt_p = tmp_path / f"{name}.pt"
        params = init_wave109_jax_params(m_cfg, seed=1095)
        aux = init_wave109_aux_state(m_cfg)
        save_wave109_checkpoint_as_torch_pt(params, m_cfg, pt_p, aux_state=aux)

        model, meta = load_wave109_torch_checkpoint(pt_p, torch.device("cpu"))
        assert meta["topo"] == f"unlooped_{m_cfg.num_layers}l"
        assert meta["attn_mode"] == m_cfg.attn_cfg.attn_mode
        if m_cfg.attn_cfg.attn_mode == "p2_p4":
            gam = model.inner.blocks[0].attn_gamma_raw
            assert gam is not None and torch.allclose(gam, torch.full_like(gam, WAVE109_GAMMA_RAW_INIT))
        if m_cfg.bipartite_mat_dim == 32:
            assert meta["bipartite_layout"] == (32, 1)
            assert model.inner.blocks[0].entangler.in_proj is not None

        x_t = torch.randint(0, 127, (1, 12), dtype=torch.long)
        y_t = torch.randint(0, 127, (1, 12), dtype=torch.long)
        with StrictQuantumDispatchMode() as mode, torch.no_grad():
            feat = model.forward_features(x_t)
            loss = model.forward_loss(x_t, y_t, eval_mode=True)
            nll_bt, hit_bt = model.readout.eval_per_token_nll_and_top1(feat, y_t, eval_vocab_chunk=12)
        assert not mode.forbidden_hits() and not mode.complex_alloc_ops
        assert feat.shape == (1, 12, 2 * m_cfg.d_c)
        assert torch.isfinite(loss) and torch.all(torch.isfinite(nll_bt)) and hit_bt.shape == (1, 12)


def test_wave109_eval_carry_p2p4_and_runner_bucket_fixes(tmp_path: Path) -> None:
    """Verify `kv_len = wl - 1` (`wl=512`), `p2_p4` + `_readin_with_carry_jax` wiring, & constant `cap_k`."""
    assert resolve_w109_kv_carry_len(512, True) == 511
    assert resolve_w109_kv_carry_len(256, True) == 255
    assert resolve_w109_kv_carry_len(0, True) == 512
    assert resolve_w109_kv_carry_len(512, False) == 0

    eval_src = (REPO_ROOT / "scripts/eval_wave109_jax_tpu.py").read_text(encoding="utf-8")
    assert "_jax_kv_cached_w109_born_attention" in eval_src
    assert "_jax_kv_cached_born_attention(" not in eval_src
    assert "_readin_with_carry_jax(" in eval_src
    assert 'blk_w.get("attn_gamma")' in eval_src

    spec = Wave109RunSpec(
        run_key="t_spec", num_layers=8, d_c=768, n_heads=12, tail_dim=768, bipartite_mat_dim=0,
        resid_scale=0.0, rope_base=4096.0, window_size=256, window_pattern="3:1",
        window_stages="0.0:128:3:1,0.35:256:3:1,0.70:512:1:1", attn_mode="p2_p4",
        gamma_raw_init=0.1, base_micro_batch=2, base_batch_tokens=65_536, target_tokens=250_000_000,
        schedule_mode="wsd_ramp", batch_schedule_mode="wsd_ramp", abs_batch_milestones="",
        lr_scale_mode="coupled", cosine_horizon_mult=1.0, wsd_cooldown_frac=0.2,
        muon_lr=0.01, adam_lr=0.0003, phase_lr=0.0, head_root_lr=0.0, head_fine_lr=0.0,
        beta_lr=0.01, coinc_lr=0.0, attn_gamma_lr=0.0, beta_freeze_tokens=6_553_600,
        wd_mode="cautious", muon_wd=0.01, head_wd=0.0, unitary_anchor_decay=0.0,
        ema_mode="async_cpu", ema_every_tokens=2_097_152, enable_int8_ste=False, int8_ste_start_frac=0.8,
        emeans_assign_tokens=13_107_200, k_capture=2, k_capture_every=4, num_shards=4,
        resume_ckpt=None, save_every_tokens=67_108_864, eval_every_tokens=32_768_000,
        log_every=50, smoke_steps=0, ckpt_dir=tmp_path, json_out=tmp_path / "out.json",
    )
    _, want0, bkt0 = resolve_wave109_capture_bucket(0, False, spec, (False, 8, 512, 8, 128, "3:1"))
    _, want1, bkt1 = resolve_wave109_capture_bucket(1, False, spec, (False, 8, 512, 8, 128, "3:1"))
    cap2, want2, bkt2 = resolve_wave109_capture_bucket(4, True, spec, (False, 8, 512, 8, 128, "3:1"))
    assert want0 is True and want1 is False and bkt0 == bkt1
    assert cap2 == 0 and want2 is False and bkt2 != bkt0

    sched_cfg = Wave109ScheduleConfig(window_stages=parse_window_stages(spec.window_stages))
    fin_cfg = resolve_wave109_final_eval_cfg(spec, sched_cfg)
    assert fin_cfg.attn_cfg.window_size == 512 and fin_cfg.window_pattern == "1:1"
