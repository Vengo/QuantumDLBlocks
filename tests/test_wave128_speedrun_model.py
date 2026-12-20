"""Unit tests for Wave 128 (`10M x 1024` Sign-Trick Sparse, Sampled Homodyne Readout, EOS Packing, & TPU Eval)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.architecture_xray_diagnostics import FINEWEB_BOS_TOKEN_ID, FINEWEB_HEADER_INT32_COUNT  # noqa: E402
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX  # noqa: E402
from qdlblocks_jax.wave109_optax_muon import Wave109JaxOptimConfig  # noqa: E402
from qdlblocks_jax.wave109_pallas_kernels import Wave109BornAttnConfig  # noqa: E402
from qdlblocks_jax.wave109_pallas_model import Wave109JaxModelConfig, Wave109JaxReadoutConfig  # noqa: E402
from qdlblocks_jax.wave110_unet_mtp_and_emeans import Wave110JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave112_entangler_and_wy import Wave112JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave114_speed_model import Wave114JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave123_quadrature_and_sparse import Wave123JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave124_real_attn_b2 import Wave124JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave125_b1poly_flagship import Wave125JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave126_fast_sparse_model import Wave126JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave128_sampled_readout_and_eval import (  # noqa: E402
    EOSBestFitMultiShardStreamer,
    evaluate_wave128_official_10m_tpu,
    wave128_full_flat_homodyne_loss_jax,
    wave128_sampled_homodyne_loss_jax,
)
from qdlblocks_jax.wave128_speedrun_model import (  # noqa: E402
    Wave128JaxModelConfig,
    _apply_zero_state_indexed_sgd_jax,
    build_wave128_jax_train_state,
    compute_wave128_analytical_flops_per_token,
    compute_wave128_sign_hashes_jax,
    init_wave128_aux_state,
    init_wave128_jax_params,
    init_wave128_sparse_table,
    make_wave128_jax_train_step,
    make_wave128_tpu_eval_fns,
    partition_wave128_jax_params,
    prepare_wave128_step_weights,
)


def _make_tiny_w128_cfg(readout_kind: str, num_layers: int = 2) -> Wave128JaxModelConfig:
    w109 = Wave109JaxModelConfig(
        num_layers=num_layers, d_c=32, n_heads=2, mlp_expansion=2.0, resid_scale=0.5, bos_token_id=127, rope_base=4096.0,
        window_pattern="1:1", num_ve_banks=2, ve_num_phases=8, bipartite_mat_dim=4,
        bfloat16_weights=False,
        attn_cfg=Wave109BornAttnConfig(window_size=16, block_q=8, block_k=8, use_pallas=False),
        readout_cfg=Wave109JaxReadoutConfig(vocab_size=128, vocab_pad=128, head_vocab=64, num_clusters=4, cluster_cap=32, d_model_ri=64, tail_dim=32, chunk_tokens=16),
    )
    w126 = Wave126JaxModelConfig(
        base=Wave125JaxModelConfig(
            base=Wave124JaxModelConfig(
                base=Wave123JaxModelConfig(
                    base=Wave114JaxModelConfig(
                        base=Wave112JaxModelConfig(
                            base=Wave110JaxModelConfig(base=w109, skip_mode="su2_cayley", mtp_weight=0.20),
                            entangler_mode="none", wy_mode="damped",
                        ),
                        gate_mode="damped",
                    ),
                    mlp_mode="real_iso_param", bigram_buckets=0, bigram_phases=16,
                ),
                attn_kind="b2_real_bottleneck", attn_real_dim=32, attn_complex_heads=2, mlp_real_dim=128, wy_kind="none",
            ),
            attn_score_kind="b1_poly", vac_scale=0.005, wy_chunk_size=16,
        ),
        mlp_qt_mode="qt3_all_int8", mtp_skip_tau=0.35, real_ve_direct=True, trigram_buckets=0, trigram_phases=16,
    )
    return Wave128JaxModelConfig(
        base=w126, sparse_rows=512, sparse_lr=0.15, readout_kind=readout_kind, sampled_neg_k=32, full_vocab_tau=0.70,
    )


def _write_synthetic_shard(path: Path, tokens: np.ndarray) -> Path:
    hdr = np.zeros((FINEWEB_HEADER_INT32_COUNT,), dtype=np.int32)
    hdr[0], hdr[1], hdr[2] = 20240520, 1, int(tokens.size)
    with path.open("wb") as f:
        f.write(hdr.tobytes())
        f.write(tokens.astype(np.uint16).tobytes())
    return path


@pytest.mark.skipif(not HAS_JAX, reason="JAX required for Wave 128 tests")
def test_wave128_sign_hashes_bos_isolation_and_zero_state_sgd() -> None:
    import jax.numpy as jnp

    x1 = jnp.array([[5, 9, 12, 18, 22, 30, 127, 4, 7, 11, 19, 25]], dtype=jnp.int32)
    x2 = x1.at[0, 3].set(99)
    d1 = jnp.cumsum((x1 == 127).astype(jnp.int32), axis=1)
    hb1, sb1, ht1, st1 = compute_wave128_sign_hashes_jax(x1, d1, 512)
    hb2, sb2, ht2, st2 = compute_wave128_sign_hashes_jax(x2, d1, 512)
    assert int(jnp.max(jnp.abs(hb1[:, 6:] - hb2[:, 6:]))) == 0
    assert int(jnp.max(jnp.abs(ht1[:, 6:] - ht2[:, 6:]))) == 0
    assert float(jnp.max(jnp.abs(sb1[:, [0, 6]]))) == 0.0
    assert float(jnp.max(jnp.abs(st1[:, [0, 1, 6, 7]]))) == 0.0
    # Chunk carry must match full sequence identically
    hba, sba, hta, sta = compute_wave128_sign_hashes_jax(x1[:, :6], d1[:, :6], 512)
    hbb, sbb, htb, stb = compute_wave128_sign_hashes_jax(x1[:, 6:], d1[:, 6:], 512, (x1[:, 4:6], d1[:, 4:6]))
    assert int(jnp.max(jnp.abs(jnp.concatenate((hba, hbb), axis=1) - hb1))) == 0
    assert int(jnp.max(jnp.abs(jnp.concatenate((hta, htb), axis=1) - ht1))) == 0

    tbl = jnp.zeros((512, 64), dtype=jnp.bfloat16)
    g = jnp.ones((1, 1, 12, 64), dtype=jnp.bfloat16) * jnp.bfloat16(0.01)
    tbl2 = _apply_zero_state_indexed_sgd_jax(tbl, (hb1[None], sb1[None], ht1[None], st1[None]), g, jnp.array(0.15), jnp.array(True))
    assert float(jnp.max(jnp.abs(tbl2[0]))) == 0.0
    assert float(jnp.max(jnp.abs(tbl2))) > 0.005


@pytest.mark.skipif(not HAS_JAX, reason="JAX required for Wave 128 tests")
def test_wave128_sampled_homodyne_exact_parity_when_full_vocab_covered() -> None:
    import jax
    import jax.numpy as jnp

    cfg = _make_tiny_w128_cfg("flat_homodyne")
    params = init_wave128_jax_params(cfg, seed=128)
    hw = prepare_wave128_step_weights(params, None, cfg, eval_mode=False)
    ro_h = hw["readout"]
    rng = np.random.default_rng(128)
    xc = jnp.asarray(rng.standard_normal((16, 64)).astype(np.float32))
    xc = xc / jnp.linalg.norm(xc, axis=-1, keepdims=True)
    # Include all 128 vocab tokens in targets/negatives so sampled == exact full vocab!
    y_all = jnp.arange(128, dtype=jnp.int32)
    xc_128 = jnp.repeat(xc, 8, axis=0)
    ctrl = (jnp.full((128,), 12.0, dtype=jnp.float32), jnp.zeros((128,), dtype=jnp.float32))
    l_full = float(wave128_full_flat_homodyne_loss_jax(xc_128, y_all, ro_h, ctrl, 128, chunk_tokens=32))
    l_samp, _ = wave128_sampled_homodyne_loss_jax(xc_128, y_all, ro_h, ctrl, jax.random.PRNGKey(0), 128, neg_k=16)
    assert abs(l_full - float(l_samp)) < 1.0e-4, f"Sampled ({float(l_samp):.6f}) != Full ({l_full:.6f})"


@pytest.mark.skipif(not HAS_JAX, reason="JAX required for Wave 128 tests")
def test_wave128_d1_d2_train_step_and_tpu_official_eval(tmp_path: Path) -> None:
    import jax
    import jax.numpy as jnp

    # Build tiny synthetic FineWeb val shard (513 tokens)
    rng = np.random.default_rng(7)
    val_toks = rng.integers(0, 126, size=(513,), dtype=np.uint16)
    val_toks[::64] = 127
    val_path = _write_synthetic_shard(tmp_path / "fineweb_val_000000.bin", val_toks)

    for ro_kind, use_samp in (("a2_s2", False), ("flat_homodyne", True)):
        cfg = _make_tiny_w128_cfg(ro_kind)
        params = init_wave128_jax_params(cfg, seed=128)
        sp_tbl = init_wave128_sparse_table(cfg)
        aux = init_wave128_aux_state(cfg)
        bkts = partition_wave128_jax_params(params, cfg)
        opt_state, opt_meta = build_wave128_jax_train_state(params, cfg, Wave109JaxOptimConfig())
        assert opt_meta["buckets"] == bkts
        step_fn = make_wave128_jax_train_step(cfg, opt_meta, k_capture=0, enable_mtp=True, use_sampled_ro=use_samp)
        xm = jnp.asarray(rng.integers(0, 127, size=(2, 2, 16), dtype=np.int32))
        ym = jnp.asarray(rng.integers(0, 127, size=(2, 2, 16), dtype=np.int32))
        sched = (jnp.array(1.0), jnp.ones((5,)), jnp.array([1.0, 0.2]), jax.random.PRNGKey(1))
        params, sp_tbl, opt_state, loss_v, _ = step_fn(params, sp_tbl, opt_state, aux, (xm, ym), sched)
        assert np.isfinite(float(loss_v)) and int(opt_state["skipped_steps"]) == 0
        assert float(jnp.max(jnp.abs(sp_tbl[0]))) == 0.0 and float(jnp.max(jnp.abs(sp_tbl))) > 0.0

        # In-TPU Official evaluator (baseline + carry_kv, zero_data_peek_verified == True)
        hw = prepare_wave128_step_weights(params, aux, cfg, eval_mode=True)
        base_fn, carry_fn, init_c = make_wave128_tpu_eval_fns(cfg)
        res_b = evaluate_wave128_official_10m_tpu(base_fn, (hw, sp_tbl, aux), val_path, (256, 2, 16), 128, "baseline")
        res_c = evaluate_wave128_official_10m_tpu(carry_fn, (hw, sp_tbl, aux), val_path, (256, 2, 16), 128, "carry_kv", init_c)
        assert res_b["zero_data_peek_verified"] is True and res_c["zero_data_peek_verified"] is True
        assert np.isfinite(res_b["ce"]) and np.isfinite(res_c["ce"])


def test_wave128_local_params_partition_and_train_state() -> None:
    for ro_kind in ("a2_s2", "flat_homodyne"):
        cfg = _make_tiny_w128_cfg(ro_kind)
        params = init_wave128_jax_params(cfg, seed=128)
        sp_tbl = init_wave128_sparse_table(cfg)
        aux = init_wave128_aux_state(cfg)
        bkts = partition_wave128_jax_params(params, cfg)
        opt_state, opt_meta = build_wave128_jax_train_state(params, cfg, Wave109JaxOptimConfig())
        assert opt_meta["buckets"] == bkts
        assert bkts["sparse_scalars.in_lambda"] == "scalar"
        assert bkts["sparse_scalars.out_lambda"] == "scalar"
        assert sp_tbl.shape == (512, 64)
        assert float(np.max(np.abs(np.asarray(sp_tbl)))) == 0.0
        if ro_kind == "flat_homodyne":
            assert aux is None
            assert bkts["readout.w_vocab"] == "head_root"
            assert bkts["readout.povm_theta"] == "povm"
            assert bkts["readout.coinc_raw"] == "coinc"
            assert "readout.w_vocab" in opt_state["adam_m"]
            assert "readout.w_vocab" not in opt_state["muon_buf"]
        else:
            assert aux is not None


def test_wave128_eos_best_fit_packer_and_ef_budgets(tmp_path: Path) -> None:
    # Build synthetic training shard with BOS=50256 documents of varying lengths (20..120)
    rng = np.random.default_rng(9)
    docs = []
    for _ in range(120):
        dl = int(rng.integers(20, 120))
        d = rng.integers(0, 50_000, size=(dl,), dtype=np.uint16)
        d[0] = FINEWEB_BOS_TOKEN_ID
        docs.append(d)
    sh_path = _write_synthetic_shard(tmp_path / "fineweb_train_000001.bin", np.concatenate(docs))
    streamer = EOSBestFitMultiShardStreamer((sh_path,), pool_docs=32)
    xb, yb, _ = streamer.sample_batch(4, 128)
    assert xb.shape == (4, 128) and yb.shape == (4, 128)
    assert int((xb[:, 0] == FINEWEB_BOS_TOKEN_ID).sum().item()) == 4
    assert streamer.corpus_coverage_stats()["docs_packed"] >= 4

    # Verify analytical EF budgets: Arm D1 ~ 0.166 EF, Arm D2 <= 0.225 EF
    for num_l, ro_kind, ef_hi in ((8, "a2_s2", 0.175), (10, "flat_homodyne", 0.228)):
        w109 = Wave109JaxModelConfig(
            num_layers=num_l, d_c=512, n_heads=8, mlp_expansion=3.0, resid_scale=0.5, bos_token_id=50256, rope_base=4096.0,
            window_pattern="3:1", num_ve_banks=8, ve_num_phases=128, bipartite_mat_dim=16,
            attn_cfg=Wave109BornAttnConfig(window_size=256, block_q=256, block_k=512, use_pallas=True),
            readout_cfg=Wave109JaxReadoutConfig(vocab_size=50257, vocab_pad=50304, head_vocab=16384, num_clusters=256, cluster_cap=128, d_model_ri=1024, tail_dim=512),
        )
        cfg = Wave128JaxModelConfig(
            base=Wave126JaxModelConfig(
                base=Wave125JaxModelConfig(
                    base=Wave124JaxModelConfig(
                        base=Wave123JaxModelConfig(
                            base=Wave114JaxModelConfig(base=Wave112JaxModelConfig(base=Wave110JaxModelConfig(base=w109))),
                            mlp_mode="real_iso_param", bigram_buckets=0, bigram_phases=16,
                        ),
                        attn_kind="b2_real_bottleneck", attn_real_dim=512, attn_complex_heads=4, mlp_real_dim=3072, wy_kind="none",
                    ),
                    attn_score_kind="b1_poly", vac_scale=0.005, wy_chunk_size=64,
                ),
                mlp_qt_mode="qt3_all_int8", mtp_skip_tau=0.35, real_ve_direct=True, trigram_buckets=0, trigram_phases=16,
            ),
            sparse_rows=10_000_000, readout_kind=ro_kind, sampled_neg_k=4096, full_vocab_tau=0.70,
        )
        ef = compute_wave128_analytical_flops_per_token(cfg, 2048, 65_536)["model_flops_per_tok"] * 330_000_000 / 1.0e18
        assert ef <= ef_hi, f"Expected EF <= {ef_hi} for {num_l}L {ro_kind}, got {ef:.4f}"
