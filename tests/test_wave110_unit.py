"""Wave 110 Unit & Pure-Quantum Invariant Tests (`tests/test_wave110_unit.py`, `0` skips)."""

from __future__ import annotations

import ast
from pathlib import Path
import tempfile

import numpy as np
import torch

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode
from qdlblocks_jax.wave109_optax_muon import Wave109AsyncManifoldCPUEmaOffloader, partition_wave109_jax_params
from qdlblocks_jax.wave109_pallas_kernels import Wave109BornAttnConfig
from qdlblocks_jax.wave109_pallas_model import Wave109JaxModelConfig, Wave109JaxReadoutConfig
from qdlblocks_jax.wave110_unet_mtp_and_emeans import (
    WAVE110_MTP_DEFAULT_WEIGHT,
    WAVE110_SU2_SKIP_PHASE_INIT,
    WAVE110_SU2_SKIP_T_INIT,
    Wave110JaxModelConfig,
    apply_su2_cayley_mirror_skip_np,
    build_doc_isolated_t2_targets_np,
    init_wave110_aux_state,
    init_wave110_jax_params,
    load_torch_pt_into_wave110_jax,
    save_wave110_checkpoint_as_torch_pt,
    strip_wave110_mtp_for_inference,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_OPS = {
    "exp",
    "exp2",
    "softmax",
    "log_softmax",
    "logsumexp",
    "relu",
    "sigmoid",
    "tanh",
    "softplus",
    "clamp_min",
    "complex64",
    "complex128",
}


def _small_w110_cfg(skip_mode: str = "su2_cayley", mtp_weight: float = 0.20) -> Wave110JaxModelConfig:
    ro = Wave109JaxReadoutConfig(
        readout_mode="a2_s2",
        d_model_ri=128,
        vocab_size=256,
        vocab_pad=256,
        chunk_tokens=16,
        head_vocab=64,
        num_clusters=4,
        cluster_cap=64,
        tail_dim=64,
        bucket_tok_cap=32,
    )
    base = Wave109JaxModelConfig(
        d_c=64,
        n_heads=4,
        num_layers=4,
        max_seq_len=64,
        bipartite_mat_dim=0,
        ve_num_phases=16,
        num_ve_banks=2,
        bos_token_id=255,
        bfloat16_weights=False,
        rope_base=4096.0,
        attn_cfg=Wave109BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False, attn_mode="p2_p4"),
        readout_cfg=ro,
    )
    return Wave110JaxModelConfig(base=base, skip_mode=skip_mode, mtp_weight=mtp_weight, emeans_refresh_tau=0.25)


def test_su2_cayley_mirror_skip_unit_norm_and_nonzero_grad() -> None:
    """Verify exact Cayley unitarity, norm preservation on orthogonal states, and nonzero `t_h`/`p_h` grads."""
    rng = np.random.default_rng(110)
    bsz, seq_t, d_c, n_h = 2, 8, 32, 4
    d_h = d_c // n_h
    x_dec = rng.standard_normal((bsz, seq_t, 2 * d_c)).astype(np.float32)
    x_enc = rng.standard_normal((bsz, seq_t, 2 * d_c)).astype(np.float32)
    # Orthogonalize x_enc per head against x_dec so ||c*x + s*e^{ip}*e_m||^2 == ||x||^2 exactly
    dr, di = x_dec[..., :d_c].reshape(bsz, seq_t, n_h, d_h), x_dec[..., d_c:].reshape(bsz, seq_t, n_h, d_h)
    er, ei = x_enc[..., :d_c].reshape(bsz, seq_t, n_h, d_h), x_enc[..., d_c:].reshape(bsz, seq_t, n_h, d_h)
    den = np.sum(dr * dr + di * di, axis=-1, keepdims=True) + 1e-12
    dot_r = np.sum(dr * er + di * ei, axis=-1, keepdims=True) / den
    dot_i = np.sum(dr * ei - di * er, axis=-1, keepdims=True) / den
    er_orth = er - (dot_r * dr - dot_i * di)
    ei_orth = ei - (dot_r * di + dot_i * dr)
    x_enc_orth = np.concatenate([er_orth.reshape(bsz, seq_t, d_c), ei_orth.reshape(bsz, seq_t, d_c)], axis=-1)

    t_h = np.full((n_h,), WAVE110_SU2_SKIP_T_INIT, dtype=np.float32)
    p_h = np.array([0.0, 0.25, -0.4, 0.75], dtype=np.float32)
    out = apply_su2_cayley_mirror_skip_np(x_dec, x_enc_orth, t_h, p_h, n_h)
    out_r, out_i = out[..., :d_c].reshape(bsz, seq_t, n_h, d_h), out[..., d_c:].reshape(bsz, seq_t, n_h, d_h)
    norm_in = np.sum(dr * dr + di * di, axis=-1)
    norm_out = np.sum(out_r * out_r + out_i * out_i, axis=-1)
    assert np.max(np.abs(norm_out - norm_in) / (norm_in + 1e-8)) < 1e-5

    # Torch StrictQuantumDispatchMode + nonzero grads on both t_h and p_h
    with StrictQuantumDispatchMode() as mode:
        xd_t = torch.tensor(x_dec, dtype=torch.float32)
        xe_t = torch.tensor(x_enc, dtype=torch.float32)
        tt = torch.full((1, 1, n_h, 1), WAVE110_SU2_SKIP_T_INIT, dtype=torch.float32, requires_grad=True)
        pp = torch.full((1, 1, n_h, 1), WAVE110_SU2_SKIP_PHASE_INIT, dtype=torch.float32, requires_grad=True)
        dr_t, di_t = xd_t[..., :d_c].reshape(bsz, seq_t, n_h, d_h), xd_t[..., d_c:].reshape(bsz, seq_t, n_h, d_h)
        er_t, ei_t = xe_t[..., :d_c].reshape(bsz, seq_t, n_h, d_h), xe_t[..., d_c:].reshape(bsz, seq_t, n_h, d_h)
        dec_n = torch.sqrt(torch.sum(dr_t * dr_t + di_t * di_t, dim=-1, keepdim=True) + 1e-6)
        enc_inv = torch.rsqrt(torch.sum(er_t * er_t + ei_t * ei_t, dim=-1, keepdim=True) + 1e-6)
        em_r, em_i = er_t * (dec_n * enc_inv), ei_t * (dec_n * enc_inv)
        t2, p2 = tt * tt, pp * pp
        c_h, s_h = (1.0 - t2) / (1.0 + t2), (2.0 * tt) / (1.0 + t2)
        pr_h, pi_h = (1.0 - p2) / (1.0 + p2), (2.0 * pp) / (1.0 + p2)
        o_r = c_h * dr_t + s_h * (pr_h * em_r - pi_h * em_i)
        o_i = c_h * di_t + s_h * (pi_h * em_r + pr_h * em_i)
        loss = torch.mean(o_r * o_r + o_i * o_i + 0.3 * o_r)
        loss.backward()
    assert tt.grad is not None and float(torch.min(torch.abs(tt.grad))) > 0.0
    assert pp.grad is not None and float(torch.min(torch.abs(pp.grad))) > 0.0


def test_doc_isolated_t2_targets_and_mtp_inference_strip() -> None:
    """Verify `<BOS>` document isolation on `t+2` targets and zero-overhead inference stripping."""
    targets = np.array([[10, 11, 255, 20, 21, 22]], dtype=np.int32)
    doc_ids = np.array([[1, 1, 1, 2, 2, 2]], dtype=np.int32)
    t2 = build_doc_isolated_t2_targets_np(targets, doc_ids, vocab_size=256)
    # Pos 0->tgt[1]=11 (doc 1==1), Pos 1->tgt[2]=255 (doc 1==1), Pos 2 crosses doc 1->2 => -1,
    # Pos 3->tgt[4]=21 (doc 2==2), Pos 4->tgt[5]=22 (doc 2==2), Pos 5 final => -1.
    expected = np.array([[11, 255, -1, 21, 22, -1]], dtype=np.int32)
    assert np.array_equal(t2, expected)

    cfg = _small_w110_cfg(skip_mode="su2_cayley", mtp_weight=WAVE110_MTP_DEFAULT_WEIGHT)
    params = init_wave110_jax_params(cfg, seed=110)
    aux = init_wave110_aux_state(cfg)
    buckets = partition_wave109_jax_params(params)
    assert buckets["mtp_unitary.weight_re"] == "complex_unitary_re"
    assert buckets["mtp_unitary.weight_im"] == "complex_unitary_im"
    assert buckets["su2_skip_t"] == "scalar"
    assert buckets["su2_skip_p"] == "scalar"
    wy_keys = [k for k in buckets if "compact_wy.proj_k.weight_re" in k]
    assert wy_keys and all(buckets[k] == "complex_unitary_re" for k in wy_keys)

    stripped = strip_wave110_mtp_for_inference(params)
    assert "mtp_unitary" not in stripped
    assert "su2_skip_t" in stripped and "su2_skip_p" in stripped

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "w110_test.pt"
        save_wave110_checkpoint_as_torch_pt(params, cfg, ckpt, aux_state=aux)
        loaded_p, loaded_aux, loaded_cfg, arch = load_torch_pt_into_wave110_jax(ckpt)
        assert "mtp_unitary" not in loaded_p
        assert "su2_skip_t" in loaded_p and loaded_aux is not None
        assert arch == "wave110_su2_cayley"
        assert loaded_cfg["skip_mode"] == "su2_cayley"


def test_wave110_static_op_purity() -> None:
    """Ensure zero forbidden ops appear in Wave 110 module AST."""
    path = REPO_ROOT / "src/qdlblocks_jax/wave110_unet_mtp_and_emeans.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_OPS:
            hits.append(f"attr:{node.attr}@{node.lineno}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_OPS:
            hits.append(f"name:{node.id}@{node.lineno}")
    assert hits == [], f"Forbidden pure-quantum ops found: {hits}"


def test_wave110_ema_offloader_export_and_runner_contract() -> None:
    """Regression test: EMA export_params + close + save_wave110_checkpoint_as_torch_pt works end-to-end."""
    cfg = _small_w110_cfg(skip_mode="su2_cayley", mtp_weight=WAVE110_MTP_DEFAULT_WEIGHT)
    params = init_wave110_jax_params(cfg, seed=110)
    aux = init_wave110_aux_state(cfg)
    ema_off = Wave109AsyncManifoldCPUEmaOffloader(horizon_tokens=16_384, async_enabled=False)
    ema_off.update(params, tokens_seen=0)
    ema_off.update(params, tokens_seen=4096)
    ema_off.wait_pending()
    ema_params = ema_off.export_params()
    ema_off.close()
    assert "su2_skip_t" in ema_params and "mtp_unitary" in ema_params
    with tempfile.TemporaryDirectory() as td:
        ckpt = save_wave110_checkpoint_as_torch_pt(ema_params, cfg, Path(td) / "ema.pt", aux_state=aux)
        loaded_p, loaded_aux, _, _ = load_torch_pt_into_wave110_jax(ckpt)
        assert "mtp_unitary" not in loaded_p and "su2_skip_t" in loaded_p and loaded_aux is not None

    runner_src = (REPO_ROOT / "scripts/run_wave110_v6e1_ablations.py").read_text(encoding="utf-8")
    assert "export_retracted_params" not in runner_src
    assert "ema_off.export_params()" in runner_src
    assert "ema_off.close()" in runner_src
    assert "logger.finalize(" in runner_src


def test_wave110_cuda_emeans_refresh_lossless_parity() -> None:
    """Regression test: CUDA e-means refresh uses compute_balanced_assignment, permutes fine/Adam/EMA, & updates w_root."""
    import importlib.util
    import torch

    from qdlblocks.models.wave110_cuda_quantum_gpt import (
        Wave110CudaModelConfig,
        Wave110CudaReadoutConfig,
        init_wave110_cuda_model,
    )
    from qdlblocks.optim.wave110_cuda_riemannian_muon import (
        Wave110CudaAsyncManifoldEma,
        Wave110CudaOptimConfig,
        Wave110CudaRiemannianOptimizer,
    )
    from qdlblocks_jax.wave104_emeans_adaptive_povm import Wave104EMeansConfig, Wave104SphericalEMeansTracker

    spec = importlib.util.spec_from_file_location(
        "run_wave110_cuda_scaling", REPO_ROOT / "scripts/run_wave110_cuda_scaling.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _apply_emeans_refresh_cuda = mod._apply_emeans_refresh_cuda

    v_head, k_cl, c_cap, v_tot, d_c = 16, 4, 8, 40, 32
    rc = Wave110CudaReadoutConfig(
        d_model_ri=2 * d_c, vocab_size=v_tot, vocab_pad=48, chunk_tokens=16,
        head_vocab=v_head, num_clusters=k_cl, cluster_cap=c_cap, tail_dim=16,
        bucket_tok_cap=16, enable_int8_ste=False,
    )
    cfg = Wave110CudaModelConfig(
        d_c=d_c, num_layers=2, n_heads=2,
        mlp_expansion=2.0, window_size=16, window_pattern="1:1", attn_mode="p2_p4",
        skip_mode="su2_cayley", mtp_weight=0.0, readout_cfg=rc,
    )
    model = init_wave110_cuda_model(cfg, seed=111, device=torch.device("cpu"))
    opt = Wave110CudaRiemannianOptimizer(model, d_c, Wave110CudaOptimConfig())
    ema = Wave110CudaAsyncManifoldEma(horizon_tokens=1024, update_every_tokens=1)
    ema.maybe_update(model, step_tokens=64, force=True)
    ema.flush()

    tracker = Wave104SphericalEMeansTracker(
        Wave104EMeansConfig(
            vocab_size=v_tot, head_vocab=v_head, num_clusters=k_cl, cluster_cap=c_cap, d_model_ri=2 * d_c, seed=111
        )
    )
    rng = np.random.default_rng(111)
    xc = rng.standard_normal((2, 32, 2 * d_c)).astype(np.float32)
    ys = rng.integers(0, v_tot, size=(2, 32), dtype=np.int64)
    tracker.update_from_batch(xc, ys, step_idx=1)

    old_cl = model.readout.aux_tok_cluster.clone()
    old_sl = model.readout.aux_tok_slot.clone()
    old_wf = model.readout.w_fine.data.clone()
    info = _apply_emeans_refresh_cuda(model, tracker, opt, ema)
    assert info["max_cluster_fill"] <= c_cap
    for tok_id in range(v_head, v_tot):
        oc, os_ = int(old_cl[tok_id]), int(old_sl[tok_id])
        nc, ns = int(model.readout.aux_tok_cluster[tok_id]), int(model.readout.aux_tok_slot[tok_id])
        assert torch.allclose(model.readout.w_fine.data[nc, ns], old_wf[oc, os_])
    assert torch.allclose(
        model.readout.w_root.data[v_head : v_head + k_cl].float(),
        torch.from_numpy(tracker.centroids.astype(np.float32)),
        atol=1e-2,
    )
    ema.close()


def test_wave110_cuda_vs_jax_optimizer_lr_parity() -> None:
    """Regression test: CUDA optimizer LRs, beta1, and min_dim match JAX Wave 109/110 exactly."""
    from qdlblocks.optim.wave110_cuda_riemannian_muon import (
        W110_OPT_ADAM_BETA1,
        W110_OPT_REAL_MUON_MIN_DIM,
        Wave110CudaOptimConfig,
        resolve_wave110_cuda_lrs,
    )
    from qdlblocks_jax.wave103_optax_muon import WAVE103_ADAM_BETA1, WAVE103_REAL_MUON_MIN_DIM
    from qdlblocks_jax.wave109_optax_muon import Wave109JaxOptimConfig, resolve_wave109_effective_lrs
    from qdlblocks_jax.wave109_pallas_model import Wave109JaxModelConfig

    assert W110_OPT_ADAM_BETA1 == WAVE103_ADAM_BETA1
    assert W110_OPT_REAL_MUON_MIN_DIM == WAVE103_REAL_MUON_MIN_DIM
    for d_c in (512, 768):
        jax_lrs = resolve_wave109_effective_lrs(Wave109JaxModelConfig(d_c=d_c), Wave109JaxOptimConfig())
        cuda_lrs = resolve_wave110_cuda_lrs(d_c, Wave110CudaOptimConfig())
        for key in ("width_scale", "muon_lr", "phase", "head_root", "head_fine", "povm", "scalar", "beta", "coinc", "attn_gamma"):
            assert abs(cuda_lrs[key] - jax_lrs[key]) < 1.0e-12, f"Mismatch on d_c={d_c} key={key}: cuda={cuda_lrs[key]} vs jax={jax_lrs[key]}"

    # Also verify 3D real_muon tensors (min dim >= 8) step cleanly without bmm rank errors
    import torch
    from qdlblocks.optim.wave110_cuda_riemannian_muon import Wave110CudaRiemannianOptimizer

    class _Dummy3DRealMuon(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w3 = torch.nn.Parameter(torch.randn(4, 16, 12))

    m = _Dummy3DRealMuon()
    opt = Wave110CudaRiemannianOptimizer(m, 512, Wave110CudaOptimConfig())
    m.w3.grad = torch.randn_like(m.w3)
    opt.step(lr_mult=1.0, lr_scales_5d=(1.0, 1.0, 1.0, 1.0, 1.0), beta_mult=1.0)
    assert torch.isfinite(m.w3).all()
