"""Unit tests for Wave 127 Sub-`0.23 EF` Speedrun (`Arm C1: WY` vs `Arm C2: No WY` & Indexed-Sparse Adagrad)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.models.wave127_cuda_quantum_gpt import (  # noqa: E402
    _Wave127IndexedSparseTables,
    load_wave127_cuda_checkpoint,
)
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
from qdlblocks_jax.wave127_speedrun_model import (  # noqa: E402
    Wave127JaxModelConfig,
    _apply_indexed_sparse_update_jax,
    build_wave127_jax_train_state,
    compute_wave127_analytical_flops_per_token,
    init_wave127_aux_state,
    init_wave127_jax_params,
    init_wave127_sparse_tables,
    partition_wave127_jax_params,
    save_wave127_checkpoint_as_torch_pt,
)
from scripts.eval_wave127_cuda import measure_wave127_cuda_int8_reload_delta  # noqa: E402


def _make_tiny_w127_cfg(wy_kind: str) -> Wave127JaxModelConfig:
    w109 = Wave109JaxModelConfig(
        num_layers=2, d_c=32, n_heads=2, mlp_expansion=2.0, resid_scale=0.5, bos_token_id=127, rope_base=4096.0,
        window_pattern="1:1", num_ve_banks=2, ve_num_phases=8, bipartite_mat_dim=4,
        bfloat16_weights=False,
        attn_cfg=Wave109BornAttnConfig(window_size=16, block_q=8, block_k=8, use_pallas=False),
        readout_cfg=Wave109JaxReadoutConfig(vocab_size=128, head_vocab=64, num_clusters=4, cluster_cap=32, d_model_ri=64, tail_dim=32, chunk_tokens=16),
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
                attn_kind="b2_real_bottleneck", attn_real_dim=32, attn_complex_heads=2, mlp_real_dim=128, wy_kind=wy_kind,
            ),
            attn_score_kind="b1_poly", vac_scale=0.005, wy_chunk_size=16,
        ),
        mlp_qt_mode="qt3_all_int8", mtp_skip_tau=0.35, real_ve_direct=True, trigram_buckets=0, trigram_phases=16,
    )
    return Wave127JaxModelConfig(base=w126, sparse_bi_rows=256, sparse_tri_rows=256, sparse_dim=8, wy_chunk_size_w127=16)


def test_wave127_arm_c1_c2_roundtrip_and_int8_parity(tmp_path: Path) -> None:
    for wy_kind in ("real_damped", "none"):
        cfg = _make_tiny_w127_cfg(wy_kind)
        params = init_wave127_jax_params(cfg, seed=127)
        sparse_state = init_wave127_sparse_tables(cfg, seed=127)
        aux = init_wave127_aux_state(cfg)
        bkts = partition_wave127_jax_params(params, cfg)
        opt_state, opt_meta = build_wave127_jax_train_state(params, cfg, Wave109JaxOptimConfig())
        assert opt_meta["buckets"] == bkts
        assert bkts["sparse_proj.in_proj_real"] == "real_unitary"
        assert bkts["sparse_proj.out_proj_real"] == "real_muon"
        assert "bi_table" not in opt_state["adam_m"] and "tri_table" not in opt_state["adam_m"]
        assert float(np.abs(np.asarray(sparse_state["bi_table"][0])).max()) == 0.0
        assert float(np.abs(np.asarray(sparse_state["tri_table"][0])).max()) == 0.0

        pt_path = tmp_path / f"w127_{wy_kind}.pt"
        save_wave127_checkpoint_as_torch_pt(params, sparse_state, cfg, pt_path, aux_state=aux)
        model, meta = load_wave127_cuda_checkpoint(pt_path, device="cpu", fp32=True)
        assert meta["wy_kind"] == wy_kind
        rng = np.random.default_rng(19)
        x = torch.from_numpy(rng.integers(0, 127, size=(2, 16), dtype=np.int64))
        y = torch.from_numpy(rng.integers(0, 127, size=(2, 16), dtype=np.int64))
        loss = model.forward_loss(x, y, eval_mode=True)
        assert torch.isfinite(loss)
        if HAS_JAX:
            import jax.numpy as jnp
            from qdlblocks_jax.wave127_speedrun_model import (
                compute_wave127_ngram_hashes_jax,
                prepare_wave127_step_weights,
                wave127_forward_loss_from_gathered,
            )

            hw = prepare_wave127_step_weights(params, aux, cfg, eval_mode=True)
            xj, yj = jnp.asarray(x.numpy(), dtype=jnp.int32), jnp.asarray(y.numpy(), dtype=jnp.int32)
            doc_j = jnp.cumsum((xj == 127).astype(jnp.int32), axis=1)
            hb, mb, ht, mt = compute_wave127_ngram_hashes_jax(xj, doc_j, int(cfg.sparse_bi_rows), int(cfg.sparse_tri_rows))
            eb = sparse_state["bi_table"][hb] * mb[..., None].astype(sparse_state["bi_table"].dtype)
            et = sparse_state["tri_table"][ht] * mt[..., None].astype(sparse_state["tri_table"].dtype)
            loss_j = float(wave127_forward_loss_from_gathered(hw, (eb, et), (xj, yj), cfg, aux_state=aux, flags=(True, False, False)))
            assert abs(loss_j - float(loss.item())) < 1.0e-3, f"JAX ({loss_j:.6f}) vs CUDA ({float(loss.item()):.6f}) mismatch!"
        assert measure_wave127_cuda_int8_reload_delta(model, x, y) == 0.0


def test_wave127_sparse_tables_bos_isolation_and_carry() -> None:
    sp = _Wave127IndexedSparseTables(bi_rows=512, tri_rows=512, s_dim=8)
    with torch.no_grad():
        sp.bi_table.normal_(0.0, 0.2)
        sp.tri_table.normal_(0.0, 0.2)
        sp.bi_table[0].zero_()
        sp.tri_table[0].zero_()
    x1 = torch.tensor([[5, 9, 12, 18, 22, 30, 127, 4, 7, 11, 19, 25]], dtype=torch.long)
    x2 = x1.clone()
    x2[0, 3] = 99
    d1 = torch.cumsum((x1 == 127).to(torch.int32), dim=1)
    y1 = sp.gather(x1, d1)
    y2 = sp.gather(x2, d1)
    assert float((y1[:, 6:] - y2[:, 6:]).abs().max().item()) == 0.0
    assert float(y1[:, [0, 6]].abs().max().item()) == 0.0
    ya = sp.gather(x1[:, :6], d1[:, :6])
    yb = sp.gather(x1[:, 6:], d1[:, 6:], prev_carry2=(x1[:, 4:6].to(torch.int32), d1[:, 4:6]))
    assert float((torch.cat((ya, yb), dim=1) - y1).abs().max().item()) < 1.0e-6


def test_wave127_indexed_adagrad_duplicate_dedup_and_sub_023_ef() -> None:
    if HAS_JAX:
        import jax.numpy as jnp

        tbl = jnp.zeros((64, 8), dtype=jnp.bfloat16)
        rv = jnp.zeros((64,), dtype=jnp.float32)
        rc = jnp.zeros((64,), dtype=jnp.int32)
        # Row 5 appears 1 time (rare); Row 7 appears 50 times (common); Row 0 is pad (must stay 0)
        h = np.zeros((1, 1, 64), dtype=np.int32)
        h[0, 0, 0] = 5
        h[0, 0, 1:51] = 7
        g = np.ones((1, 1, 64, 8), dtype=np.float32) / 64.0
        tbl2, rv2, rc2 = _apply_indexed_sparse_update_jax(tbl, rv, rc, jnp.asarray(h), jnp.asarray(g), jnp.array(0.05), jnp.array(True))
        assert float(jnp.abs(tbl2[0]).max()) == 0.0
        assert int(rc2[5]) == 1 and int(rc2[7]) == 50
        # Exact in-batch deduplication: 50-hit row 7 MUST take the SAME bounded step (~0.05) as 1-hit row 5!
        d5 = float(jnp.abs(tbl2[5]).mean())
        d7 = float(jnp.abs(tbl2[7]).mean())
        assert 0.04 <= d5 <= 0.06 and 0.04 <= d7 <= 0.06

    # Check exact analytical EF <= 0.22 for both full 8L x d_c=512 Arm C1 and Arm C2 at 330M tokens
    for wy_kind in ("real_damped", "none"):
        w109_full = Wave109JaxModelConfig(
            num_layers=8, d_c=512, n_heads=8, mlp_expansion=3.0, resid_scale=0.5, bos_token_id=50256, rope_base=4096.0,
            window_pattern="3:1", num_ve_banks=8, ve_num_phases=128, bipartite_mat_dim=16,
            attn_cfg=Wave109BornAttnConfig(window_size=256, block_q=256, block_k=512, use_pallas=True),
            readout_cfg=Wave109JaxReadoutConfig(vocab_size=50257, head_vocab=16384, num_clusters=256, cluster_cap=128, d_model_ri=1024, tail_dim=512),
        )
        cfg_full = Wave127JaxModelConfig(
            base=Wave126JaxModelConfig(
                base=Wave125JaxModelConfig(
                    base=Wave124JaxModelConfig(
                        base=Wave123JaxModelConfig(
                            base=Wave114JaxModelConfig(
                                base=Wave112JaxModelConfig(base=Wave110JaxModelConfig(base=w109_full)),
                            ),
                            mlp_mode="real_iso_param", bigram_buckets=0, bigram_phases=16,
                        ),
                        attn_kind="b2_real_bottleneck", attn_real_dim=512, attn_complex_heads=4, mlp_real_dim=3072, wy_kind=wy_kind,
                    ),
                    attn_score_kind="b1_poly", vac_scale=0.005, wy_chunk_size=64,
                ),
                mlp_qt_mode="qt3_all_int8", mtp_skip_tau=0.35, real_ve_direct=True, trigram_buckets=0, trigram_phases=16,
            ),
            sparse_bi_rows=8_388_608, sparse_tri_rows=8_388_608, sparse_dim=32, wy_chunk_size_w127=128,
        )
        ef = compute_wave127_analytical_flops_per_token(cfg_full, 2048, 65_536)["model_flops_per_tok"] * 330_000_000 / 1.0e18
        assert ef <= 0.22, f"Expected EF <= 0.22 for wy_kind={wy_kind}, got {ef:.4f}"
