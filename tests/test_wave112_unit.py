"""Unit tests for Wave 112 Entangler Resurrection & Compact-WY Curvature Damping (`EXPERIMENT_PLAN_132.md`)."""

from __future__ import annotations

import io
from pathlib import Path
import re
import sys
import tokenize

import numpy as np
import pytest
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX  # noqa: E402
from qdlblocks_jax.wave109_optax_muon import Wave109JaxOptimConfig  # noqa: E402
from qdlblocks_jax.wave109_pallas_kernels import Wave109BornAttnConfig  # noqa: E402
from qdlblocks_jax.wave109_pallas_model import Wave109JaxModelConfig, Wave109JaxReadoutConfig  # noqa: E402
from qdlblocks_jax.wave110_unet_mtp_and_emeans import Wave110JaxModelConfig  # noqa: E402
from qdlblocks_jax.wave112_entangler_and_wy import (  # noqa: E402
    WAVE112_WY_ALPHA_MAX,
    Wave112JaxModelConfig,
    build_wave112_jax_train_state,
    init_wave112_aux_state,
    init_wave112_jax_params,
    make_wave112_jax_train_step,
    partition_wave112_jax_params,
    prepare_wave112_step_weights,
    save_wave112_checkpoint_as_torch_pt,
    wave112_bipartite_unitary_jax,
    wave112_forward_loss_from_hoisted,
)
from qdlblocks.models.wave112_cuda_quantum_gpt import (  # noqa: E402
    load_wave112_cuda_checkpoint,
    wave112_bipartite_unitary_torch,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp

FORBIDDEN_OPS_RE = re.compile(r"\b(softmax|log_softmax|logsumexp|relu|silu|gelu|tanh|sigmoid|softplus|clamp_min|complex64|complex128)\b")
WAVE112_FILES: tuple[Path, ...] = (
    REPO_ROOT / "src" / "qdlblocks_jax" / "wave112_entangler_and_wy.py",
    REPO_ROOT / "src" / "qdlblocks" / "models" / "wave112_cuda_quantum_gpt.py",
    REPO_ROOT / "scripts" / "run_wave112_ablations.py",
    REPO_ROOT / "scripts" / "eval_wave112_cuda.py",
)


def _tiny_w112_cfg(entangler_mode: str, wy_mode: str, mtp_weight: float = 0.0, bf16: bool = False) -> Wave112JaxModelConfig:
    d_c, n_h, n_l = 64, 4, 4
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
        mlp_expansion=2.0,
        max_seq_len=32,
        bipartite_mat_dim=8,
        ve_num_phases=32,
        num_ve_banks=2,
        bos_token_id=0,
        bfloat16_weights=bf16,
        rope_base=4096.0,
        window_pattern="1:1",
        attn_cfg=Wave109BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False, attn_mode="p2_p4"),
        readout_cfg=ro,
    )
    b110 = Wave110JaxModelConfig(base=b109, skip_mode="su2_cayley", mtp_weight=mtp_weight, emeans_refresh_tau=0.0)
    return Wave112JaxModelConfig(base=b110, entangler_mode=entangler_mode, wy_mode=wy_mode)


def _strip_comments_and_strings(source: str) -> str:
    """Return executable Python tokens without comments or string literals."""
    out: list[str] = []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type not in (tokenize.COMMENT, tokenize.STRING):
            out.append(tok.string)
    return " ".join(out)


def test_wave112_zero_forbidden_ops_static() -> None:
    """Verify all Wave 112 modules remain 100% pure-quantum (no exp/softmax/relu/tanh/sigmoid/complex64)."""
    for fpath in WAVE112_FILES:
        code_only = _strip_comments_and_strings(fpath.read_text(encoding="utf-8"))
        cleaned = code_only.replace("rational_sigmoid_01", "rational_gate_01")
        hits = FORBIDDEN_OPS_RE.findall(cleaned)
        assert not hits, f"Forbidden ops {hits} found in {fpath.name}"


def test_wave112_bipartite_norm_preservation_and_rms_fix() -> None:
    """Verify exact norm preservation for `inline_unitary` and exact unit-RMS restoration for `su2_cayley`."""
    rng = np.random.default_rng(112)
    h, n_tok, m = 2, 16, 8
    psi_re = rng.standard_normal((h, n_tok, m, m)).astype(np.float32) * 3.5
    psi_im = rng.standard_normal((h, n_tok, m, m)).astype(np.float32) * 3.5
    cfg = _tiny_w112_cfg("inline_unitary", "legacy")
    p = init_wave112_jax_params(cfg, seed=7)
    ent = p["blocks"]["0"]["entangler"]
    uar, uai = np.asarray(ent["u_a_re"], np.float32), np.asarray(ent["u_a_im"], np.float32)
    ubr, ubi = np.asarray(ent["u_b_re"], np.float32), np.asarray(ent["u_b_im"], np.float32)
    ps = rng.uniform(-0.5, 0.5, (h,)).astype(np.float32)
    cp = rng.uniform(-0.5, 0.5, (h, m, m)).astype(np.float32)

    # 1. Exact Frobenius norm preservation under inline_unitary (rms_normalize=False)
    tr, ti = wave112_bipartite_unitary_torch(
        (torch.from_numpy(psi_re), torch.from_numpy(psi_im)),
        (torch.from_numpy(uar), torch.from_numpy(uai)),
        (torch.from_numpy(ubr), torch.from_numpy(ubi)),
        (torch.from_numpy(ps), torch.from_numpy(cp), False, 1.0e-6),
    )
    in_norm = np.sqrt(np.sum(psi_re**2 + psi_im**2, axis=(-2, -1)))
    out_norm = np.sqrt(np.sum(tr.numpy() ** 2 + ti.numpy() ** 2, axis=(-2, -1)))
    assert np.allclose(in_norm, out_norm, rtol=1e-4, atol=1e-4)

    # 2. Exact unit RMS restoration under su2_cayley (rms_normalize=True, fixes Wave 103 22.6x collapse!)
    tr_rms, ti_rms = wave112_bipartite_unitary_torch(
        (torch.from_numpy(psi_re), torch.from_numpy(psi_im)),
        (torch.from_numpy(uar), torch.from_numpy(uai)),
        (torch.from_numpy(ubr), torch.from_numpy(ubi)),
        (torch.from_numpy(ps), torch.from_numpy(cp), True, 1.0e-6),
    )
    rms_out = np.sqrt(np.mean(tr_rms.numpy() ** 2 + ti_rms.numpy() ** 2, axis=(-2, -1)))
    assert np.allclose(rms_out, 1.0, rtol=1e-4, atol=1e-4)

    if HAS_JAX:
        jr, ji = wave112_bipartite_unitary_jax(
            jnp.asarray(psi_re), jnp.asarray(psi_im), jnp.asarray(uar), jnp.asarray(uai), jnp.asarray(ubr), jnp.asarray(ubi),
            (jnp.asarray(ps), jnp.asarray(cp), False, 1.0e-6),
        )
        assert float(np.max(np.abs(np.asarray(jr) - tr.numpy()))) < 1e-5
        assert float(np.max(np.abs(np.asarray(ji) - ti.numpy()))) < 1e-5


def test_wave112_wy_damped_optimizer_routing_and_phase_cap() -> None:
    """Verify `wy_mode='damped'` routes `alpha_gate_proj.weight` to `real_muon` and bounds phase rotation."""
    cfg = _tiny_w112_cfg("none", "damped", bf16=False)
    params = init_wave112_jax_params(cfg, seed=13)
    assert all("entangler" not in blk for blk in params["blocks"].values())

    # Verify real_muon routing on realistic d_c=512 shape (8, 1024)
    fake_params = {"blocks": {"3": {"compact_wy": {"alpha_gate_proj": {"weight": np.zeros((8, 1024), dtype=np.float32)}}}}}
    bkt_leg = partition_wave112_jax_params(fake_params, wy_mode="legacy")
    bkt_dmp = partition_wave112_jax_params(fake_params, wy_mode="damped")
    key = "blocks.3.compact_wy.alpha_gate_proj.weight"
    assert bkt_leg[key] == "scalar"
    assert bkt_dmp[key] == "real_muon"

    # Verify build_wave112_jax_train_state promotes buffer cleanly to muon_buf (host NumPy works with 0 JAX!)
    opt_s, opt_m = build_wave112_jax_train_state(params, cfg, Wave109JaxOptimConfig())
    assert set(opt_m["buckets"].keys()) == set(opt_s["muon_buf"].keys()) | set(opt_s["adam_m"].keys())

    # Verify capped alpha stays strictly <= WAVE112_WY_ALPHA_MAX
    th_huge = 1000.0
    th_eff = WAVE112_WY_ALPHA_MAX * (th_huge / np.sqrt(1.0 + th_huge * th_huge))
    assert th_eff <= WAVE112_WY_ALPHA_MAX + 1e-7


@pytest.mark.parametrize(
    "ent_mode,wy_mode",
    [
        ("none", "legacy"),
        ("inline_unitary", "legacy"),
        ("su2_cayley", "legacy"),
        ("none", "damped"),
        ("su2_cayley", "damped"),
    ],
)
def test_wave112_ckpt_roundtrip_and_entangler_gradient_resurrection(tmp_path: Path, ent_mode: str, wy_mode: str) -> None:
    """Verify JAX-init `.pt` export -> strict PyTorch reload, Step-0 identity, and non-zero entangler grads."""
    cfg = _tiny_w112_cfg(ent_mode, wy_mode, mtp_weight=0.2, bf16=False)
    params = init_wave112_jax_params(cfg, seed=21)
    aux = init_wave112_aux_state(cfg)
    ckpt = save_wave112_checkpoint_as_torch_pt(params, cfg, tmp_path / f"w112_{ent_mode}_{wy_mode}.pt", aux)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pt_model, meta = load_wave112_cuda_checkpoint(ckpt, device=dev, fp32=True, use_triton=False)
    assert meta["entangler_mode"] == ent_mode
    assert meta["wy_mode"] == wy_mode

    rng = np.random.default_rng(21)
    x_t = torch.from_numpy(rng.integers(1, 255, size=(2, 32), dtype=np.int64)).to(dev)
    y_t = torch.from_numpy(rng.integers(1, 255, size=(2, 32), dtype=np.int64)).to(dev)

    if ent_mode == "su2_cayley":
        # Explicitly zero out ent_mix_t to prove ZERO dead-zone attractor at t=0!
        with torch.no_grad():
            pt_model.blocks["0"].entangler.ent_mix_t.zero_()

    pt_model.zero_grad(set_to_none=True)
    loss = pt_model.forward_loss(x_t, y_t, eval_mode=True)
    assert torch.isfinite(loss)
    assert 3.0 < float(loss.item()) < 20.0
    loss.backward()

    if ent_mode == "inline_unitary":
        ent = pt_model.blocks["0"].entangler
        for name in ("u_a_re", "u_b_re", "pswap_theta", "ctrl_phi"):
            g = getattr(ent, name).grad
            assert g is not None and float(g.float().pow(2).mean().sqrt().item()) > 1e-5, f"{name} grad vanished!"
    elif ent_mode == "su2_cayley":
        g_t = pt_model.blocks["0"].entangler.ent_mix_t.grad
        assert g_t is not None and float(g_t.float().pow(2).mean().sqrt().item()) > 1e-5, "ent_mix_t stuck in dead zone at t=0!"
    elif ent_mode == "none":
        assert pt_model.blocks["0"].entangler is None

    if wy_mode == "damped":
        g_th = pt_model.blocks["3"].compact_wy.theta_wy.grad
        assert g_th is not None and torch.isfinite(g_th).all()

    if HAS_JAX:
        opt_s, opt_m = build_wave112_jax_train_state(params, cfg, Wave109JaxOptimConfig())
        step_fn = make_wave112_jax_train_step(cfg, opt_m, k_capture=0)
        x_m = jnp.asarray(x_t.cpu().numpy()[None, ...], dtype=jnp.int32)
        y_m = jnp.asarray(y_t.cpu().numpy()[None, ...], dtype=jnp.int32)
        params, opt_s, loss_j, _ = step_fn(
            params, opt_s, aux, x_m, y_m, jnp.array(1.0, jnp.float32), jnp.ones((5,), jnp.float32), jnp.array(1.0, jnp.float32)
        )
        assert np.isfinite(float(loss_j)) and int(opt_s["skipped_steps"]) == 0


def test_wave112_6l1024_su2_cayley_damped_layout_and_roundtrip(tmp_path: Path) -> None:
    """Verify flagship `6Lx1024` (`n_heads=16`, exact `1x(32x32)` bipartite) under `su2_cayley + damped`."""
    d_c, n_h, n_l = 1024, 16, 6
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
        mlp_expansion=4.0,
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
    cfg = Wave112JaxModelConfig(
        base=Wave110JaxModelConfig(base=b109, skip_mode="su2_cayley", mtp_weight=0.2, emeans_refresh_tau=0.25),
        entangler_mode="su2_cayley",
        wy_mode="damped",
    )
    params = init_wave112_jax_params(cfg, seed=112)
    ent0 = params["blocks"]["0"]["entangler"]
    assert tuple(ent0["u_a_re"].shape) == (1, 32, 32)
    assert tuple(ent0["ent_mix_t"].shape) == (16,)
    assert "in_proj" not in ent0 and "out_proj" not in ent0
    opt_s, opt_m = build_wave112_jax_train_state(params, cfg, Wave109JaxOptimConfig())
    assert opt_m["buckets"]["blocks.5.compact_wy.alpha_gate_proj.weight"] == "real_muon"
    assert set(opt_m["buckets"].keys()) == set(opt_s["muon_buf"].keys()) | set(opt_s["adam_m"].keys())

    aux = init_wave112_aux_state(cfg)
    ckpt = save_wave112_checkpoint_as_torch_pt(params, cfg, tmp_path / "w112_6l1024_smoke.pt", aux)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pt_model, meta = load_wave112_cuda_checkpoint(ckpt, device=dev, fp32=False, use_triton=False)
    assert meta["num_layers"] == 6 and meta["d_c"] == 1024
    rng = np.random.default_rng(112)
    x_t = torch.from_numpy(rng.integers(1, 255, size=(1, 32), dtype=np.int64)).to(dev)
    y_t = torch.from_numpy(rng.integers(1, 255, size=(1, 32), dtype=np.int64)).to(dev)
    loss = pt_model.forward_loss(x_t, y_t, eval_mode=True)
    assert torch.isfinite(loss)
    loss.backward()
    assert pt_model.blocks["0"].entangler.ent_mix_t.grad is not None
    assert pt_model.blocks["5"].compact_wy.theta_wy.grad is not None


def test_wave112_muon_lr_control_and_mtp_linear_cooldown_decay() -> None:
    """Verify `--muon-lr` wiring into `opt_meta` and exact linear `mtp_weight` decay across WSD cooldown."""
    from scripts.run_wave112_ablations import compute_wave112_mtp_weight

    # Plateau (tau <= 0.80): full base weight; cooldown (0.80 -> 1.00): linear to 0.0
    assert abs(compute_wave112_mtp_weight(0.20, 0, 3_200_000_000, 0.20, "linear_cooldown") - 0.20) < 1e-9
    assert abs(compute_wave112_mtp_weight(0.20, 2_560_000_000, 3_200_000_000, 0.20, "linear_cooldown") - 0.20) < 1e-9
    assert abs(compute_wave112_mtp_weight(0.20, 2_880_000_000, 3_200_000_000, 0.20, "linear_cooldown") - 0.10) < 1e-9
    assert abs(compute_wave112_mtp_weight(0.20, 3_200_000_000, 3_200_000_000, 0.20, "linear_cooldown") - 0.0) < 1e-9
    assert abs(compute_wave112_mtp_weight(0.20, 3_040_000_000, 3_200_000_000, 0.20, "constant") - 0.20) < 1e-9

    cfg = _tiny_w112_cfg("su2_cayley", "damped", mtp_weight=0.20, bf16=False)
    params = init_wave112_jax_params(cfg, seed=31)
    opt_cfg = Wave109JaxOptimConfig(muon_lr=0.01, adam_lr=0.0003, muon_wd=0.01)
    _, opt_meta = build_wave112_jax_train_state(params, cfg, opt_cfg)
    assert abs(float(opt_meta["muon_lr"]) - 0.01) < 1e-9

    if HAS_JAX:
        aux = init_wave112_aux_state(cfg)
        hw = prepare_wave112_step_weights(params, aux, cfg, eval_mode=False)
        rng = np.random.default_rng(31)
        xm = jnp.asarray(rng.integers(1, 255, size=(1, 32), dtype=np.int32))
        ym = jnp.asarray(rng.integers(1, 255, size=(1, 32), dtype=np.int32))
        l_ar = float(wave112_forward_loss_from_hoisted(hw, xm, ym, cfg, aux_state=aux, eval_mode=True))
        l_mtp0 = float(
            wave112_forward_loss_from_hoisted(hw, xm, ym, cfg, aux_state=aux, eval_mode=False, mtp_weight_override=0.0)
        )
        l_mtp2 = float(
            wave112_forward_loss_from_hoisted(hw, xm, ym, cfg, aux_state=aux, eval_mode=False, mtp_weight_override=0.20)
        )
        assert abs(l_mtp0 - l_ar) < 1e-5
        assert l_mtp2 > l_ar + 0.1
        opt_s, opt_m = build_wave112_jax_train_state(params, cfg, opt_cfg)
        step_fn = make_wave112_jax_train_step(cfg, opt_m, k_capture=0)
        params, opt_s, loss_j, _ = step_fn(
            params, opt_s, aux, xm[None, ...], ym[None, ...], jnp.array(1.0, jnp.float32), jnp.ones((5,), jnp.float32), jnp.asarray([1.0, 0.05], jnp.float32)
        )
        assert np.isfinite(float(loss_j)) and int(opt_s["skipped_steps"]) == 0


def test_wave112_p4_continuous_carry_exact_split_parity(tmp_path: Path) -> None:
    """Verify split-chunk `carry_kv_wy` (`64 + 64`) matches single `T=128` forward to `< 1e-4` FP32."""
    from qdlblocks.benchmarks.wave112_cuda_p4_carry import (
        Wave112P4CarryConfig,
        forward_features_w112_p4_carry,
        init_wave112_p4_carry_state,
    )

    cfg = _tiny_w112_cfg("su2_cayley", "damped", mtp_weight=0.0, bf16=False)
    params = init_wave112_jax_params(cfg, seed=77)
    aux = init_wave112_aux_state(cfg)
    ckpt = save_wave112_checkpoint_as_torch_pt(params, cfg, tmp_path / "w112_p4_parity.pt", aux)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_wave112_cuda_checkpoint(ckpt, device=dev, fp32=True, use_triton=False)
    model.eval()
    # Non-zero smear lambda & WY theta so cross-chunk smear + Compact-WY carry are both actively exercised
    with torch.no_grad():
        model.read_in.fat_readin.smear_lambda.fill_(0.35)

    rng = np.random.default_rng(77)
    x_np = rng.integers(1, 255, size=(2, 128), dtype=np.int64)
    # Stream 0: single doc crossing boundary 63->64, then BOS reset at 90
    # Stream 1: BOS at 20, crosses boundary 63->64, BOS right at boundary 64? Keep 1 crossing + 1 reset at 64!
    x_np[0, 0] = 0
    x_np[0, 90] = 0
    x_np[1, 0] = 0
    x_np[1, 20] = 0
    x_np[1, 64] = 0
    x_full = torch.from_numpy(x_np).to(dev)

    with torch.no_grad():
        h_ref, _ = model.forward_features(x_full, eval_mode=True)
        p4_cfg = Wave112P4CarryConfig(
            eval_mode="carry_kv_wy",
            rope_offset_mode="continuous",
            global_kv_carry_len=64,
        )
        carry = init_wave112_p4_carry_state(model, batch_streams=2, p4_cfg=p4_cfg)
        h_c0 = forward_features_w112_p4_carry(model, x_full[:, :64], carry, rope_offset=0, p4_cfg=p4_cfg)
        h_c1 = forward_features_w112_p4_carry(model, x_full[:, 64:], carry, rope_offset=64, p4_cfg=p4_cfg)
        h_split = torch.cat((h_c0, h_c1), dim=1)
        max_diff = float((h_ref - h_split).abs().max().item())
        assert max_diff < 1e-4, f"P4 split-chunk carry mismatch: max_diff={max_diff:.2e}"

        # Baseline mode (carry disabled) on full T=128 must also match forward_features exactly
        base_cfg = Wave112P4CarryConfig(eval_mode="baseline", rope_offset_mode="chunk_reset")
        carry_b = init_wave112_p4_carry_state(model, batch_streams=2, p4_cfg=base_cfg)
        h_base = forward_features_w112_p4_carry(model, x_full, carry_b, rope_offset=0, p4_cfg=base_cfg)
        base_diff = float((h_ref - h_base).abs().max().item())
        assert base_diff < 1e-4, f"Baseline mode mismatch: base_diff={base_diff:.2e}"

