"""Unit tests for Wave 126 Phase-2 (`qt3_mlp`, cooldown MTP skip, direct real `8xVE`, `<BOS>` TrigramPhaseLift)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.models.wave126_cuda_quantum_gpt import (  # noqa: E402
    _Wave126TrigramPhaseLift,
    load_wave126_cuda_checkpoint,
)
from qdlblocks_jax.wave109_optax_muon import Wave109JaxOptimConfig  # noqa: E402
from qdlblocks_jax.wave109_pallas_kernels import Wave109BornAttnConfig  # noqa: E402
from qdlblocks_jax.wave109_pallas_model import Wave109JaxModelConfig, Wave109JaxReadoutConfig  # noqa: E402
from qdlblocks_jax.wave110_unet_mtp_and_emeans import Wave110JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave112_entangler_and_wy import Wave112JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave114_speed_model import Wave114JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave123_quadrature_and_sparse import Wave123JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave124_real_attn_b2 import Wave124JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave125_b1poly_flagship import Wave125JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave126_fast_sparse_model import (  # noqa: E402
    Wave126JaxModelConfig,
    build_wave126_jax_train_state,
    init_wave126_aux_state,
    init_wave126_jax_params,
    partition_wave126_jax_params,
    save_wave126_checkpoint_as_torch_pt,
)
from scripts.eval_wave126_cuda import measure_wave126_cuda_int8_reload_delta  # noqa: E402


def _make_tiny_w126_cfg(real_ve_direct: bool, trigram_buckets: int) -> Wave126JaxModelConfig:
    w109 = Wave109JaxModelConfig(
        num_layers=2, d_c=32, n_heads=2, mlp_expansion=2.0, resid_scale=0.5, bos_token_id=127, rope_base=4096.0,
        window_pattern="1:1", num_ve_banks=2, ve_num_phases=8, bipartite_mat_dim=4,
        bfloat16_weights=False,
        attn_cfg=Wave109BornAttnConfig(window_size=16, block_q=8, block_k=8, use_pallas=False),
        readout_cfg=Wave109JaxReadoutConfig(vocab_size=128, head_vocab=64, num_clusters=4, cluster_cap=32, d_model_ri=64, tail_dim=32, chunk_tokens=16),
    )
    w125 = Wave125JaxModelConfig(
        base=Wave124JaxModelConfig(
            base=Wave123JaxModelConfig(
                base=Wave114JaxModelConfig(
                    base=Wave112JaxModelConfig(
                        base=Wave110JaxModelConfig(base=w109, skip_mode="su2_cayley", mtp_weight=0.20),
                        entangler_mode="none", wy_mode="damped",
                    ),
                    gate_mode="damped",
                ),
                mlp_mode="real_iso_param", bigram_buckets=64, bigram_phases=8,
            ),
            attn_kind="b2_real_bottleneck", attn_real_dim=32, attn_complex_heads=2, mlp_real_dim=128, wy_kind="real_damped",
        ),
        attn_score_kind="b1_poly", vac_scale=0.005, wy_chunk_size=16,
    )
    return Wave126JaxModelConfig(
        base=w125, mlp_qt_mode="qt3_all_int8", mtp_skip_tau=0.35,
        real_ve_direct=real_ve_direct, trigram_buckets=trigram_buckets, trigram_phases=8,
    )


def test_wave126_partition_roundtrip_and_int8_parity(tmp_path: Path) -> None:
    for real_ve, tri_b in ((True, 0), (True, 64)):
        cfg = _make_tiny_w126_cfg(real_ve, tri_b)
        params = init_wave126_jax_params(cfg, seed=42)
        aux = init_wave126_aux_state(cfg)
        bkts = partition_wave126_jax_params(params, cfg)
        opt_state, opt_meta = build_wave126_jax_train_state(params, cfg, Wave109JaxOptimConfig())
        assert opt_meta["buckets"] == bkts
        assert bkts["ve_banks.0.lift_proj_real"] == "real_unitary"
        assert "ve_proj_real" not in params["blocks"]["0"]
        assert "ve_banks.0.lift_proj_real" in opt_state["muon_buf"]
        if tri_b > 0:
            assert bkts["read_in.trigram_readin.phase_table.phase_fp32"] == "phase"
            assert bkts["read_in.trigram_readin.lift_proj_real"] == "real_unitary"
            assert bkts["read_in.trigram_readin.trigram_lambda"] == "scalar"
            assert "read_in.trigram_readin.phase_table.phase_fp32" in opt_state["adam_m"]

        pt_path = tmp_path / f"w126_ve{int(real_ve)}_tri{tri_b}.pt"
        save_wave126_checkpoint_as_torch_pt(params, cfg, pt_path, aux_state=aux)
        model, meta = load_wave126_cuda_checkpoint(pt_path, device="cpu", fp32=True)
        assert meta["real_ve_direct"] is True
        assert meta["trigram_buckets"] == tri_b
        rng = np.random.default_rng(7)
        x = torch.from_numpy(rng.integers(0, 127, size=(2, 16), dtype=np.int64))
        y = torch.from_numpy(rng.integers(0, 127, size=(2, 16), dtype=np.int64))
        loss = model.forward_loss(x, y, eval_mode=True)
        assert torch.isfinite(loss)
        delta_i8 = measure_wave126_cuda_int8_reload_delta(model, x, y)
        assert delta_i8 == 0.0, f"Expected INT8_DELTA == 0.0, got {delta_i8}"


def test_trigram_bos_isolation_and_chunk_carry() -> None:
    tri = _Wave126TrigramPhaseLift(num_buckets=128, num_phases=8, d_ri=32, dtype=torch.float32)
    with torch.no_grad():
        tri.phase_table.phase_fp32.uniform_(-3.14, 3.14)
        tri.lift_proj_real.normal_(0.0, 0.2)
    # Two docs separated by BOS=127 at index 6
    x1 = torch.tensor([[5, 9, 12, 18, 22, 30, 127, 4, 7, 11, 19, 25]], dtype=torch.long)
    x2 = x1.clone()
    x2[0, 3] = 99  # perturb Doc 0 only
    d1 = torch.cumsum((x1 == 127).to(torch.int32), dim=1)
    y1 = tri(x1, d1)
    y2 = tri(x2, d1)
    assert float((y1[:, 6:] - y2[:, 6:]).abs().max().item()) == 0.0
    # Positions 0, 1 (start of doc 0) and 6, 7 (start of doc 1) have < 2 same-doc predecessors -> exact zero!
    assert float(y1[:, [0, 1, 6, 7]].abs().max().item()) == 0.0
    # Chunked carry across split index 6 must match full sequence identically!
    ya = tri(x1[:, :6], d1[:, :6])
    yb = tri(x1[:, 6:], d1[:, 6:], prev_carry2=(x1[:, 4:6].to(torch.int32), d1[:, 4:6]))
    assert float((torch.cat((ya, yb), dim=1) - y1).abs().max().item()) < 1.0e-6
