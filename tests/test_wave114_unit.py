"""Unit tests for Wave 114 Gate & Highway Damping, `4x(16x16)` `d_c=1024` layout, & JAX<->CUDA parity."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.wave112_cuda_p4_carry import (  # noqa: E402
    Wave112P4CarryConfig,
    forward_features_w112_p4_carry,
    init_wave112_p4_carry_state,
)
from qdlblocks.models.wave114_cuda_quantum_gpt import load_wave114_cuda_checkpoint  # noqa: E402
from qdlblocks_jax.wave103_optax_muon import HAS_JAX, jnp  # noqa: E402
from qdlblocks_jax.wave109_optax_muon import Wave109JaxOptimConfig  # noqa: E402
from qdlblocks_jax.wave109_pallas_model import (  # noqa: E402
    Wave109BornAttnConfig,
    Wave109JaxModelConfig,
    Wave109JaxReadoutConfig,
)
from qdlblocks_jax.wave110_unet_mtp_and_emeans import Wave110JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave112_entangler_and_wy import Wave112JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave114_speed_model import (  # noqa: E402
    Wave114JaxModelConfig,
    build_wave114_jax_train_state,
    init_wave114_aux_state,
    init_wave114_jax_params,
    make_wave114_jax_train_step,
    partition_wave114_jax_params,
    prepare_wave114_step_weights,
    save_wave114_checkpoint_as_torch_pt,
    wave114_forward_loss_from_hoisted,
)


def _tiny_w114_cfg(gate_mode: str = "damped", ent_mode: str = "su2_cayley", bf16: bool = False) -> Wave114JaxModelConfig:
    d_c, n_h = 128, 8
    ro = Wave109JaxReadoutConfig(
        readout_mode="a2_s2",
        d_model_ri=2 * d_c,
        vocab_size=256,
        vocab_pad=256,
        chunk_tokens=32,
        head_vocab=64,
        num_clusters=4,
        cluster_cap=64,
        tail_dim=d_c,
        bucket_tok_cap=32,
        enable_int8_ste=False,
    )
    b109 = Wave109JaxModelConfig(
        d_c=d_c,
        n_heads=n_h,
        num_layers=4,
        mlp_expansion=3.0,
        max_seq_len=64,
        bipartite_mat_dim=0,
        ve_num_phases=32,
        num_ve_banks=2,
        bos_token_id=0,
        bfloat16_weights=bf16,
        rope_base=4096.0,
        window_pattern="1:1",
        attn_cfg=Wave109BornAttnConfig(window_size=32, block_q=16, block_k=16, use_pallas=False, attn_mode="p2_p4"),
        readout_cfg=ro,
    )
    b112 = Wave112JaxModelConfig(
        base=Wave110JaxModelConfig(base=b109, skip_mode="su2_cayley", mtp_weight=0.20, emeans_refresh_tau=0.25),
        entangler_mode=ent_mode,
        wy_mode="damped",
    )
    return Wave114JaxModelConfig(base=b112, gate_mode=gate_mode)


def test_wave114_gate_damping_routing_and_exact_jax_cuda_parity(tmp_path: Path) -> None:
    """Verify `gate_mode='damped'` routes `attn_gate`/`ve_gate` -> `real_muon`, `theta_x0` -> `head`, and matches CUDA."""
    cfg = _tiny_w114_cfg(gate_mode="damped", ent_mode="su2_cayley", bf16=False)
    params = init_wave114_jax_params(cfg, seed=114)
    buckets = partition_wave114_jax_params(params, wy_mode="damped", gate_mode="damped")
    assert buckets["blocks.0.attn_gate.weight"] == "real_muon"
    assert buckets["blocks.0.ve_gate.weight"] == "real_muon"
    assert buckets["psi0_highway.theta_x0"] == "head_root"

    opt_s, opt_m = build_wave114_jax_train_state(params, cfg, Wave109JaxOptimConfig(muon_lr=0.01))
    assert "blocks.0.attn_gate.weight" in opt_s["muon_buf"]
    assert "blocks.0.ve_gate.weight" in opt_s["muon_buf"]
    assert "blocks.0.attn_gate.weight" not in opt_s["adam_m"]
    assert set(opt_m["buckets"].keys()) == set(opt_s["muon_buf"].keys()) | set(opt_s["adam_m"].keys())

    # Set non-trivial gate weights so 1/sqrt(gate_ch) scaling changes outputs measurably vs legacy
    rng = np.random.default_rng(114)
    for k in params["blocks"]:
        params["blocks"][k]["attn_gate"]["weight"] = rng.normal(0.0, 0.8, size=params["blocks"][k]["attn_gate"]["weight"].shape).astype(np.float32)
        if "ve_gate" in params["blocks"][k]:
            params["blocks"][k]["ve_gate"]["weight"] = rng.normal(0.0, 0.8, size=params["blocks"][k]["ve_gate"]["weight"].shape).astype(np.float32)

    aux = init_wave114_aux_state(cfg)
    ckpt = save_wave114_checkpoint_as_torch_pt(params, cfg, tmp_path / "w114_damped.pt", aux)
    # Run PyTorch verification on CPU so it never contends with an active GPU eval job
    pt_model, meta = load_wave114_cuda_checkpoint(ckpt, device="cpu", fp32=True, use_triton=False)
    assert meta["gate_mode"] == "damped"
    x_np = rng.integers(1, 255, size=(1, 64), dtype=np.int64)
    y_np = rng.integers(1, 255, size=(1, 64), dtype=np.int64)
    x_t, y_t = torch.from_numpy(x_np), torch.from_numpy(y_np)
    pt_loss = float(pt_model.forward_loss(x_t, y_t, eval_mode=True).item())

    # Also verify P4 continuous carry matches full forward on Wave 114 damped gates!
    with torch.no_grad():
        h_ref, _ = pt_model.forward_features(x_t, eval_mode=True)
        p4_cfg = Wave112P4CarryConfig(eval_mode="carry_kv_wy", rope_offset_mode="continuous", global_kv_carry_len=32)
        carry = init_wave112_p4_carry_state(pt_model, batch_streams=1, p4_cfg=p4_cfg)
        h0 = forward_features_w112_p4_carry(pt_model, x_t[:, :32], carry, rope_offset=0, p4_cfg=p4_cfg)
        h1 = forward_features_w112_p4_carry(pt_model, x_t[:, 32:], carry, rope_offset=32, p4_cfg=p4_cfg)
        p4_diff = float((h_ref - torch.cat((h0, h1), dim=1)).abs().max().item())
        assert p4_diff < 1e-4, f"Wave 114 P4 carry mismatch: {p4_diff:.2e}"

    if HAS_JAX:
        hw = prepare_wave114_step_weights(params, aux, cfg, eval_mode=True)
        xm = jnp.asarray(x_np, dtype=jnp.int32)
        ym = jnp.asarray(y_np, dtype=jnp.int32)
        jax_loss = float(wave114_forward_loss_from_hoisted(hw, xm, ym, cfg, aux_state=aux, eval_mode=True))
        assert abs(jax_loss - pt_loss) < 1e-4, f"JAX vs PyTorch Wave 114 mismatch: {jax_loss} vs {pt_loss}"
        step_fn = make_wave114_jax_train_step(cfg, opt_m, k_capture=0)
        new_p, new_opt, step_l, _ = step_fn(
            params, opt_s, aux, xm[None, ...], ym[None, ...],
            jnp.array(1.0, jnp.float32), jnp.ones((5,), jnp.float32), jnp.asarray([1.0, 0.20], jnp.float32),
        )
        assert np.isfinite(float(step_l)) and int(new_opt["skipped_steps"]) == 0
        assert new_p is not None


def test_wave114_8l1024_mlp3_layout() -> None:
    """Verify iso-FLOP `8Lx1024 (mlp=3.0)` builds exact `1x(32x32)` bipartite + `d_hid=3072` MLP."""
    d_c, n_h, n_l = 1024, 16, 8
    ro = Wave109JaxReadoutConfig(
        readout_mode="a2_s2",
        d_model_ri=2 * d_c,
        vocab_size=256,
        vocab_pad=256,
        chunk_tokens=32,
        head_vocab=64,
        num_clusters=4,
        cluster_cap=64,
        tail_dim=d_c,
        bucket_tok_cap=32,
        enable_int8_ste=False,
    )
    b109 = Wave109JaxModelConfig(
        d_c=d_c,
        n_heads=n_h,
        num_layers=n_l,
        mlp_expansion=3.0,
        max_seq_len=32,
        bipartite_mat_dim=0,
        ve_num_phases=32,
        num_ve_banks=3,
        bos_token_id=0,
        bfloat16_weights=True,
        rope_base=4096.0,
        window_pattern="1:1",
        attn_cfg=Wave109BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False, attn_mode="p2_p4"),
        readout_cfg=ro,
    )
    cfg = Wave114JaxModelConfig(
        base=Wave112JaxModelConfig(
            base=Wave110JaxModelConfig(base=b109, skip_mode="su2_cayley", mtp_weight=0.20, emeans_refresh_tau=0.25),
            entangler_mode="su2_cayley",
            wy_mode="damped",
        ),
        gate_mode="damped",
    )
    params = init_wave114_jax_params(cfg, seed=114)
    ent0 = params["blocks"]["0"]["entangler"]
    assert tuple(ent0["u_a_re"].shape) == (1, 32, 32)
    assert "in_proj" not in ent0 and "out_proj" not in ent0
    assert int(params["blocks"]["0"]["mlp"]["stiefel_up_re"].shape[0]) == 3072
    buckets = partition_wave114_jax_params(params, wy_mode="damped", gate_mode="damped")
    assert buckets["blocks.0.attn_gate.weight"] == "real_muon"
    assert buckets["blocks.0.ve_gate.weight"] == "real_muon"
    assert buckets["blocks.7.compact_wy.alpha_gate_proj.weight"] == "real_muon"
    assert buckets["psi0_highway.theta_x0"] == "head_root"
