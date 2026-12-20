"""Unit tests for Wave 129 (Decoupled Per-Group LRs, Indexed `sign(grad)` Sparse SGD, & Stage-1 Winner Logic)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX  # noqa: E402
from qdlblocks_jax.wave128_speedrun_model import (  # noqa: E402
    compute_wave128_sign_hashes_jax,
    init_wave128_jax_params,
    init_wave128_sparse_table,
)
from qdlblocks_jax.wave129_lr_and_sign_sparse import (  # noqa: E402
    WAVE129_STAGE1_ARMS,
    _apply_w129_sparse_update_dispatch,
    build_wave129_jax_train_state,
    make_wave129_jax_train_step,
    probe_wave129_sparse_table_rms,
)
from scripts.run_wave129_sweep_and_crossing import select_stage1_winner  # noqa: E402
from tests.test_wave128_speedrun_model import _make_tiny_w128_cfg  # noqa: E402


def test_wave129_decoupled_lr_buckets_and_winner_selection() -> None:
    cfg = _make_tiny_w128_cfg("flat_homodyne")
    params = init_wave128_jax_params(cfg, seed=129)
    for arm_id, spec in WAVE129_STAGE1_ARMS.items():
        opt_state, opt_meta = build_wave129_jax_train_state(params, cfg, spec)
        assert abs(opt_meta["muon_lr"] - spec.muon_lr) < 1.0e-7
        assert abs(opt_meta["head_root"] - spec.head_root_lr) < 1.0e-7
        assert abs(opt_meta["phase"] - spec.phase_lr) < 1.0e-7
        assert abs(opt_meta["povm"] - spec.povm_scalar_lr) < 1.0e-7
        assert opt_meta["sparse_opt_mode"] == spec.sparse_opt_mode
        assert "readout.w_vocab" in opt_state["adam_m"]

    fake = [
        {"lr_spec": {"arm_name": "L0"}, "skipped_nan_steps": 0, "rep64k_ema_final": {"val_ce": 4.10}},
        {"lr_spec": {"arm_name": "L2"}, "skipped_nan_steps": 12, "rep64k_ema_final": {"val_ce": 3.80}},
        {"lr_spec": {"arm_name": "L3"}, "skipped_nan_steps": 0, "rep64k_ema_final": {"val_ce": 3.92}},
    ]
    assert select_stage1_winner(fake) == "L3"


@pytest.mark.skipif(not HAS_JAX, reason="JAX required for Wave 129 JAX step tests")
def test_wave129_sign_sgd_beats_bf16_ulp_starvation_and_runs_step() -> None:
    import jax
    import jax.numpy as jnp

    # Pre-populate table at |w| = 0.25 (bf16 half-ULP ~ 1e-3); tiny gradient 1e-5 starves raw_sgd at lr=0.15
    # while sign_sgd at lr=0.015 achieves ~100% nonzero update fraction on active rows!
    tbl_init = jnp.full((256, 64), 0.25, dtype=jnp.bfloat16).at[0].set(0.0)
    x = jnp.array([[5, 9, 12, 18, 22, 30, 127, 4, 7, 11, 19, 25]], dtype=jnp.int32)
    doc = jnp.cumsum((x == 127).astype(jnp.int32), axis=1)
    hb, sb, ht, st = compute_wave128_sign_hashes_jax(x, doc, 256)
    g_tiny = jnp.full((1, 1, 12, 64), 1.0e-5, dtype=jnp.bfloat16)

    t_raw, nz_raw = _apply_w129_sparse_update_dispatch(tbl_init, (hb[None], sb[None], ht[None], st[None]), g_tiny, jnp.array(0.15), jnp.array(True), ("raw_sgd", 0.10))
    t_sgn, nz_sgn = _apply_w129_sparse_update_dispatch(tbl_init, (hb[None], sb[None], ht[None], st[None]), g_tiny, jnp.array(0.015), jnp.array(True), ("sign_sgd", 0.05))
    assert float(jnp.max(jnp.abs(t_raw[0]))) == 0.0
    assert float(jnp.max(jnp.abs(t_sgn[0]))) == 0.0
    assert float(nz_raw) == 0.0 and float(nz_sgn) > 0.95
    assert probe_wave129_sparse_table_rms(t_sgn) > 0.1

    # End-to-end Wave 129 train step on L1 (raw_sgd) and L3 (sign_sgd)
    cfg = _make_tiny_w128_cfg("flat_homodyne")
    rng = np.random.default_rng(129)
    xm = jnp.asarray(rng.integers(0, 127, size=(2, 2, 16), dtype=np.int32))
    ym = jnp.asarray(rng.integers(0, 127, size=(2, 2, 16), dtype=np.int32))
    for arm_id in ("L1", "L3"):
        params = init_wave128_jax_params(cfg, seed=129)
        sp_tbl = init_wave128_sparse_table(cfg)
        opt_state, opt_meta = build_wave129_jax_train_state(params, cfg, WAVE129_STAGE1_ARMS[arm_id])
        step_fn = make_wave129_jax_train_step(cfg, opt_meta, k_capture=0, enable_mtp=True, use_sampled_ro=True)
        sched = (jnp.array(1.0), jnp.ones((5,)), jnp.array([1.0, 0.2]), jax.random.PRNGKey(2))
        params, sp_tbl, opt_state, (loss_v, nz_v), _ = step_fn(params, sp_tbl, opt_state, None, (xm, ym), sched)
        assert np.isfinite(float(loss_v)) and int(opt_state["skipped_steps"]) == 0
        assert float(nz_v) > 0.0 and float(jnp.max(jnp.abs(sp_tbl[0]))) == 0.0
