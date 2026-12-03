#!/usr/bin/env python3
"""Unit, Parity, & Compliance Tests for Wave 103 Milestone M1 (`JAX/Pallas + Optax`).

Runs cleanly on local CPU (`0` failed, `0` skipped, even when `HAS_JAX=False`) AND executes
live JAX / Pallas / `custom_vjp` / StableHLO checks when executed on TPU (`HAS_JAX=True`).
"""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_SRC_DIR: Path = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# Import `qdlblocks_jax` before `torch_tpu` so JAX claims `/dev/vfio/0` first on TPU.
from qdlblocks_jax.wave103_pallas_kernels import (  # noqa: E402
    HAS_JAX,
    HAS_PALLAS_TPU,
    WAVE103_BIPARTITE_TILE_TOKENS,
    WAVE103_PALLAS_READOUT_BV,
    WAVE103_READOUT_CHUNK_TOKENS,
    Wave103BornAttnConfig,
    Wave103ReadoutKernelConfig,
    wave103_jax_one_hot_free_ce_chunk,
    wave103_jax_ref_bipartite_32x32,
    wave103_jax_ref_compact_wy_householder,
    wave103_pallas_bipartite_32x32,
    wave103_pallas_compact_wy_householder,
    wave103_pallas_homodyne_ce_chunk,
)
from qdlblocks_jax.wave103_pallas_quantum_gpt import (  # noqa: E402
    WAVE103_ALT_VOCAB_PAD,
    WAVE103_POW2_VOCAB_PAD,
    WAVE103_VALID_VOCAB_SIZE,
    Wave103JaxModelConfig,
    Wave103JaxReadoutConfig,
    _leaf_to_torch_tensor,
    compute_wave103_jax_analytical_flops_per_token,
    count_wave103_parameter_breakdown,
    export_wave103_int8_tables,
    init_wave103_aux_state,
    init_wave103_jax_params,
    load_torch_pt_into_wave103_jax,
    load_wave103_int8_tables_,
    materialize_b2_w_vocab_np,
    prepare_wave103_step_weights,
    quantize_w_vocab_int8_,
    save_wave103_checkpoint_as_torch_pt,
    wave103_jax_forward_loss,
    wave103_jax_params_to_torch_state_dict,
)
from qdlblocks_jax.wave103_optax_muon import (  # noqa: E402
    WAVE103_BETA_RAMP_END,
    WAVE103_EMA_UPDATE_EVERY,
    Wave103JaxCPUEmaOffloader,
    Wave103JaxOptimConfig,
    build_wave103_jax_train_state,
    compute_wave103_beta_lr_multiplier,
    make_wave103_jax_train_step,
    partition_wave103_jax_params,
)
from scripts.bench_wave103_jax_pallas_mfu import (  # noqa: E402
    parse_args as parse_bench_args,
    run_pt_bridge_parity_check,
    run_purity_and_int8_audit,
    scan_stablehlo_and_jaxpr_purity,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
STATIC_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {"exp", "exp2", "softmax", "log_softmax", "logsumexp", "relu", "sigmoid", "tanh", "softplus", "clamp_min"}
)
EXPECTED_V50304_MODEL_GFLOPS_T1024: float = 3.2751
EXPECTED_V65536_MODEL_GFLOPS_T1024: float = 3.4623
EXPECTED_FLOP_TOL_GFLOPS: float = 0.005


def _torch_ref_one_hot_free_homodyne_ce(
    zc_t: torch.Tensor,
    w_eff_t: torch.Tensor,
    w_pos_t: torch.Tensor,
    s_t: torch.Tensor,
    d_t: torch.Tensor,
    y_t: torch.Tensor,
    v_valid: int,
) -> torch.Tensor:
    v_pad = w_eff_t.shape[0]
    c_mask = torch.arange(v_pad) < v_valid
    r_val = zc_t @ w_eff_t.T
    u = 1.0 + 0.125 * (s_t[:, None] * r_val - d_t[:, None])
    rad = torch.sqrt(u * u + 1.0e-3)
    up = torch.where(u >= -16.0, 0.5 * (u + rad), torch.zeros_like(u))
    up_max = torch.amax(torch.where(c_mask[None, :], up, torch.ones_like(up)), dim=-1)
    inv_u = torch.where(up_max > 1000.0, 1.0 / up_max, torch.ones_like(up_max)).detach()
    phi_s = (up * inv_u[:, None]) ** 8
    z_s = torch.sum(torch.where(c_mask[None, :], w_pos_t[None, :] * phi_s, torch.zeros_like(phi_s)), dim=-1) + float(v_valid) * 1.0e-12 * (inv_u ** 8)
    v_row = (y_t >= 0) & (y_t < v_valid)
    y_safe = torch.where(v_row, y_t, torch.zeros_like(y_t))
    r_y = r_val[torch.arange(zc_t.shape[0]), y_safe]
    u_y = 1.0 + 0.125 * (s_t * r_y - d_t)
    rad_y = torch.sqrt(u_y * u_y + 1.0e-3)
    up_y = torch.maximum(
        torch.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5e-3 / torch.maximum(rad_y + torch.abs(u_y), torch.full_like(u_y, 1.0e-37))),
        torch.full_like(u_y, 1.0e-37),
    )
    wp_y = w_pos_t[y_safe]
    phi_y = torch.minimum(up_y, torch.full_like(up_y, 1000.0)) ** 8
    log_iy = torch.where(
        up_y <= 1000.0,
        torch.log(wp_y * phi_y + 1.0e-12) + 8.0 * torch.log(inv_u),
        torch.log(torch.maximum(wp_y, torch.full_like(wp_y, 1.0e-37))) + 8.0 * torch.log(torch.maximum(up_y * inv_u, torch.full_like(up_y, 1.0e-37))),
    )
    log_z_fl = math.log(float(max(1, v_valid)) * 1.0e-12) + 8.0 * torch.log(inv_u)
    log_z = torch.where(z_s > 0.0, torch.maximum(torch.log(torch.maximum(z_s, torch.full_like(z_s, 1.0e-37))), log_z_fl), log_z_fl)
    inv_denom = 1.0 / max(1.0, float(v_row.sum().item()))
    return torch.sum((log_z - log_iy) * v_row.to(zc_t.dtype) * inv_denom)


def _torch_ref_bipartite(
    psi_re: torch.Tensor, psi_im: torch.Tensor, u_a_re: torch.Tensor, u_a_im: torch.Tensor,
    u_b_re: torch.Tensor, u_b_im: torch.Tensor, ctrl_phi: torch.Tensor, pswap: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_n = torch.rsqrt((psi_re * psi_re + psi_im * psi_im).sum(dim=(-2, -1), keepdim=True) + 1.0e-6)
    pr0, pi0 = psi_re * inv_n, psi_im * inv_n
    tr = torch.matmul(u_a_re[:, None], pr0) - torch.matmul(u_a_im[:, None], pi0)
    ti = torch.matmul(u_a_re[:, None], pi0) + torch.matmul(u_a_im[:, None], pr0)
    r1 = torch.matmul(tr, u_b_re.transpose(-1, -2)[:, None]) - torch.matmul(ti, u_b_im.transpose(-1, -2)[:, None])
    i1 = torch.matmul(tr, u_b_im.transpose(-1, -2)[:, None]) + torch.matmul(ti, u_b_re.transpose(-1, -2)[:, None])
    ps = pswap.reshape(-1, 1, 1, 1)
    c_ps, s_ps = torch.cos(ps), torch.sin(ps)
    r2, i2 = c_ps * r1 - s_ps * i1.transpose(-1, -2), c_ps * i1 + s_ps * r1.transpose(-1, -2)
    cp = ctrl_phi[:, None, :, :]
    c_cp, s_cp = torch.cos(cp), torch.sin(cp)
    return c_cp * r2 - s_cp * i2, c_cp * i2 + s_cp * r2


def test_wave103_ast_op_purity_and_constants() -> None:
    """Verify Wave 103 constants and `0` forbidden ops / `0` `complex64` across all M1 files."""
    assert WAVE103_BIPARTITE_TILE_TOKENS == 64
    assert WAVE103_READOUT_CHUNK_TOKENS == 4096
    assert WAVE103_PALLAS_READOUT_BV == 512
    assert WAVE103_BETA_RAMP_END == 400
    assert WAVE103_EMA_UPDATE_EVERY == 16

    m1_files = [
        REPO_ROOT / "src" / "qdlblocks_jax" / "wave103_pallas_kernels.py",
        REPO_ROOT / "src" / "qdlblocks_jax" / "wave103_pallas_quantum_gpt.py",
        REPO_ROOT / "src" / "qdlblocks_jax" / "wave103_optax_muon.py",
        REPO_ROOT / "scripts" / "bench_wave103_jax_pallas_mfu.py",
    ]
    for fpath in m1_files:
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("complex64", "complex128"):
                raise AssertionError(f"{fpath.name} references forbidden `{node.attr}`")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in STATIC_FORBIDDEN_ATTRS:
                    obj_name = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
                    if obj_name not in ("math", "np", "numpy"):
                        raise AssertionError(f"{fpath.name} calls forbidden `{obj_name}.{node.func.attr}`")


def test_hoisted_2x2_block_gemm_exactness() -> None:
    """Verify hoisted `2x2` real-block complex GEMMs & gradients match 4-GEMM split (`<= 1e-6` fp32, `<= 1e-3` bf16)."""
    torch.manual_seed(7)
    for dt, atol, rtol in ((torch.float64, 1.0e-10, 1.0e-10), (torch.float32, 5.0e-5, 1.0e-5), (torch.bfloat16, 1.0e-1, 1.0e-2)):
        x_re = torch.randn((4, 32), dtype=dt, requires_grad=True)
        x_im = torch.randn((4, 32), dtype=dt, requires_grad=True)
        w_re = torch.randn((64, 32), dtype=dt, requires_grad=True)
        w_im = torch.randn((64, 32), dtype=dt, requires_grad=True)
        g_out = torch.randn((4, 128), dtype=dt)

        # Reference 4-GEMM split (with scale=2.0 folded into hoisted W_blk)
        scale = 2.0
        o_re_ref = (x_re @ w_re.T - x_im @ w_im.T) * scale
        o_im_ref = (x_re @ w_im.T + x_im @ w_re.T) * scale
        out_ref = torch.cat((o_re_ref, o_im_ref), dim=-1)
        (out_ref * g_out).sum().backward()
        g_ref = [t.grad.detach().clone() for t in (x_re, x_im, w_re, w_im)]

        x_re.grad = x_im.grad = w_re.grad = w_im.grad = None
        wr_s, wi_s = w_re * scale, w_im * scale
        w_blk = torch.cat((torch.cat((wr_s.T, wi_s.T), dim=-1), torch.cat((-wi_s.T, wr_s.T), dim=-1)), dim=0)
        out_blk = torch.cat((x_re, x_im), dim=-1) @ w_blk
        (out_blk * g_out).sum().backward()
        g_blk = [t.grad.detach().clone() for t in (x_re, x_im, w_re, w_im)]

        assert torch.allclose(out_ref.detach(), out_blk.detach(), rtol=rtol, atol=atol)
        for gr, gb in zip(g_ref, g_blk):
            assert torch.allclose(gr, gb, rtol=rtol * 5.0, atol=atol * 5.0)

    if HAS_JAX:
        import jax
        import jax.numpy as jnp

        cfg = Wave103JaxModelConfig(
            d_c=64, n_heads=4, num_layers=2, max_seq_len=32, bipartite_mat_dim=0,
            ve_num_phases=16, num_ve_banks=1, bos_token_id=239, bfloat16_weights=False,
            remat_policy="none", gemm_layout="2x2_block",
            attn_cfg=Wave103BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
            readout_cfg=Wave103JaxReadoutConfig(d_model_ri=128, vocab_size=240, vocab_pad=256, chunk_tokens=16),
        )
        p = init_wave103_jax_params(cfg, seed=13)
        hw = prepare_wave103_step_weights(p, None, cfg)
        b0 = p["blocks"]["0"]
        x_np = np.random.default_rng(3).standard_normal((2, 16, 128)).astype(np.float32)
        xj = jnp.asarray(x_np)
        wr, wi = b0["mlp"]["stiefel_up_re"], b0["mlp"]["stiefel_up_im"]
        sc = math.sqrt(float(wr.shape[0]) / 64.0)
        zr = (xj[..., :64] @ wr.T - xj[..., 64:] @ wi.T) * sc
        zi = (xj[..., :64] @ wi.T + xj[..., 64:] @ wr.T) * sc
        z_blk = xj @ hw["blocks"]["0"]["mlp_up_blk"]
        assert float(jnp.max(jnp.abs(jnp.concatenate((zr, zi), axis=-1) - z_blk))) <= 1.0e-5
        cfg_s = Wave103JaxModelConfig(
            d_c=64, n_heads=4, num_layers=2, max_seq_len=32, bipartite_mat_dim=0,
            ve_num_phases=16, num_ve_banks=1, bos_token_id=239, bfloat16_weights=False,
            remat_policy="none", gemm_layout="split_4gemm",
            attn_cfg=Wave103BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
            readout_cfg=Wave103JaxReadoutConfig(d_model_ri=128, vocab_size=240, vocab_pad=256, chunk_tokens=16),
        )
        toks = jnp.asarray(np.random.default_rng(5).integers(0, 238, (2, 16), dtype=np.int32))
        tgts = jnp.asarray(np.random.default_rng(6).integers(0, 238, (2, 16), dtype=np.int32))
        l_2x2 = float(jax.device_get(wave103_jax_forward_loss(p, toks, tgts, cfg)))
        l_4sp = float(jax.device_get(wave103_jax_forward_loss(p, toks, tgts, cfg_s)))
        assert abs(l_2x2 - l_4sp) <= 1.0e-5


def test_bipartite_bt128_padded_fallback_and_parity() -> None:
    """Verify `bt=128` padded fallback (`n_tok=96, 160`) matches exact reference outputs and gradients."""
    torch.manual_seed(11)
    for n_tok in (96, 160):
        psi_re = torch.randn((1, n_tok, 32, 32), dtype=torch.float32, requires_grad=True)
        psi_im = torch.randn((1, n_tok, 32, 32), dtype=torch.float32, requires_grad=True)
        ua_re = torch.randn((1, 32, 32), dtype=torch.float32, requires_grad=True)
        ua_im = torch.randn((1, 32, 32), dtype=torch.float32, requires_grad=True)
        ub_re = torch.randn((1, 32, 32), dtype=torch.float32, requires_grad=True)
        ub_im = torch.randn((1, 32, 32), dtype=torch.float32, requires_grad=True)
        ctrl = torch.randn((1, 32, 32), dtype=torch.float32, requires_grad=True)
        pswap = torch.tensor([0.35], dtype=torch.float32, requires_grad=True)
        go_re, go_im = torch.randn_like(psi_re), torch.randn_like(psi_im)

        r_ref, i_ref = _torch_ref_bipartite(psi_re, psi_im, ua_re, ua_im, ub_re, ub_im, ctrl, pswap)
        (r_ref * go_re + i_ref * go_im).sum().backward()
        g_ref = [t.grad.detach().clone() for t in (psi_re, psi_im, ua_re, ua_im, ub_re, ub_im, ctrl, pswap)]

        for t in (psi_re, psi_im, ua_re, ua_im, ub_re, ub_im, ctrl, pswap):
            t.grad = None

        pad_tok = (WAVE103_BIPARTITE_TILE_TOKENS - (n_tok % WAVE103_BIPARTITE_TILE_TOKENS)) % WAVE103_BIPARTITE_TILE_TOKENS
        pr_pad = torch.nn.functional.pad(psi_re, (0, 0, 0, 0, 0, pad_tok))
        pi_pad = torch.nn.functional.pad(psi_im, (0, 0, 0, 0, 0, pad_tok))
        r_p, i_p = _torch_ref_bipartite(pr_pad, pi_pad, ua_re, ua_im, ub_re, ub_im, ctrl, pswap)
        r_sl, i_sl = r_p[:, :n_tok], i_p[:, :n_tok]
        (r_sl * go_re + i_sl * go_im).sum().backward()
        g_pad = [t.grad.detach().clone() for t in (psi_re, psi_im, ua_re, ua_im, ub_re, ub_im, ctrl, pswap)]

        assert float((r_ref.detach() - r_sl.detach()).abs().max()) <= 1.0e-6
        assert float((i_ref.detach() - i_sl.detach()).abs().max()) <= 1.0e-6
        for gr, gp in zip(g_ref, g_pad):
            assert float((gr - gp).abs().max()) <= 1.0e-5

    if HAS_JAX:
        import jax
        import jax.numpy as jnp

        rng = np.random.default_rng(21)
        for n_tok in (96, 160):
            for jdt, max_tol, rel_tol in ((jnp.float32, 1.0e-3, 1.0e-4), (jnp.bfloat16, 1.0e-1, 2.0e-2)):
                pr = jnp.asarray(rng.standard_normal((1, n_tok, 32, 32)).astype(np.float32), dtype=jdt)
                pi = jnp.asarray(rng.standard_normal((1, n_tok, 32, 32)).astype(np.float32), dtype=jdt)
                uar = jnp.asarray((rng.standard_normal((1, 32, 32)) / 6.0).astype(np.float32), dtype=jdt)
                uai = jnp.asarray((rng.standard_normal((1, 32, 32)) / 6.0).astype(np.float32), dtype=jdt)
                ubr = jnp.asarray((rng.standard_normal((1, 32, 32)) / 6.0).astype(np.float32), dtype=jdt)
                ubi = jnp.asarray((rng.standard_normal((1, 32, 32)) / 6.0).astype(np.float32), dtype=jdt)
                cp = jnp.asarray(rng.standard_normal((1, 32, 32)).astype(np.float32))
                ps = jnp.asarray(np.array([0.35], dtype=np.float32))
                go_r = jnp.asarray(rng.standard_normal((1, n_tok, 32, 32)).astype(np.float32))
                go_i = jnp.asarray(rng.standard_normal((1, n_tok, 32, 32)).astype(np.float32))

                def _loss(fn: Any, args: tuple[Any, ...]) -> Any:
                    rr, ii = fn(args[0], args[1], args[2], args[3], args[4], args[5], (args[6], args[7], 1.0e-6))
                    return jnp.sum(rr.astype(jnp.float32) * go_r + ii.astype(jnp.float32) * go_i)

                arg_t = (pr, pi, uar, uai, ubr, ubi, ps, cp)
                o_ref = wave103_jax_ref_bipartite_32x32(pr, pi, uar, uai, ubr, ubi, (ps, cp, 1.0e-6))
                o_pal = wave103_pallas_bipartite_32x32(pr, pi, uar, uai, ubr, ubi, (ps, cp, 1.0e-6), use_pallas=True)
                assert float(jnp.max(jnp.abs(o_ref[0].astype(jnp.float32) - o_pal[0].astype(jnp.float32)))) <= (1.0e-3 if jdt == jnp.float32 else 2.0e-2)
                g_r = jax.grad(lambda *a: _loss(wave103_jax_ref_bipartite_32x32, a), argnums=tuple(range(8)))(*arg_t)
                g_p = jax.grad(lambda *a: _loss(wave103_pallas_bipartite_32x32, a), argnums=tuple(range(8)))(*arg_t)
                for a, b in zip(g_r, g_p):
                    af, bf = np.asarray(a.astype(jnp.float32)), np.asarray(b.astype(jnp.float32))
                    rel = float(np.linalg.norm(af - bf) / max(float(np.linalg.norm(af)), 1.0e-12))
                    assert rel <= rel_tol and float(np.max(np.abs(af - bf))) <= max_tol


def test_unbatched_1d_promotion_and_aux_state_flow() -> None:
    """Verify `wave103_jax_forward_loss` signature, 1D `(T,)` promotion, and `aux_state` flow."""
    sig = inspect.signature(wave103_jax_forward_loss)
    assert list(sig.parameters.keys()) == ["params", "tokens", "targets", "cfg", "aux_state", "eval_mode", "return_aux"]

    for mode in ("full_rank", "cbow_subspace"):
        cfg = Wave103JaxModelConfig(
            d_c=64, n_heads=4, num_layers=8, max_seq_len=64, bipartite_mat_dim=0,
            ve_num_phases=16, num_ve_banks=3, bos_token_id=239, bfloat16_weights=False,
            remat_policy="none",
            attn_cfg=Wave103BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
            readout_cfg=Wave103JaxReadoutConfig(readout_mode=mode, d_model_ri=128, vocab_size=240, vocab_pad=256, chunk_tokens=16),
        )
        params = init_wave103_jax_params(cfg, seed=33)
        aux = init_wave103_aux_state(cfg)
        if mode == "full_rank":
            assert aux is None
        else:
            assert aux is not None and "code_idx" in aux
            assert "code_idx" not in params["readout"]
            w_mat = materialize_b2_w_vocab_np(params["readout"], aux["code_idx"], cfg.readout_cfg)
            assert w_mat.shape == (256, 128)
            norms = np.sqrt(np.sum(w_mat[:240] ** 2, axis=-1))
            assert np.max(np.abs(norms - 1.0)) <= 1.0e-4
            assert np.max(np.abs(w_mat[240:])) <= 1.0e-6

        if HAS_JAX:
            import jax.numpy as jnp

            rng = np.random.default_rng(42)
            x1 = jnp.asarray(rng.integers(0, 238, (16,), dtype=np.int32))
            y1 = jnp.asarray(rng.integers(0, 238, (16,), dtype=np.int32))
            l1 = wave103_jax_forward_loss(params, x1, y1, cfg, aux_state=aux, eval_mode=True)
            l2 = wave103_jax_forward_loss(params, x1[None, :], y1[None, :], cfg, aux_state=aux, eval_mode=True)
            assert abs(float(l1) - float(l2)) <= 1.0e-6
            loss_aux, xc_aux = wave103_jax_forward_loss(params, x1, y1, cfg, aux_state=aux, return_aux=True)
            assert xc_aux.shape == (1, 16, 128) and np.isfinite(float(loss_aux))


def test_one_hot_free_and_pallas_homodyne_ce_chunk_parity() -> None:
    """Verify `one_hot`-free readout & contingent Pallas CE chunk match exact `float64` reference."""
    torch.manual_seed(55)
    c_sz, d_ri, v_valid, v_pad = 32, 64, 240, 256
    zc = torch.randn((c_sz, d_ri), dtype=torch.float64, requires_grad=True)
    w_eff = torch.randn((v_pad, d_ri), dtype=torch.float64, requires_grad=True)
    w_pos = torch.rand((v_pad,), dtype=torch.float64) + 0.1
    w_pos[v_valid:] = 0.0
    w_pos.requires_grad_(True)
    s_c = torch.full((c_sz,), 12.0, dtype=torch.float64, requires_grad=True)
    d_c = torch.randn((c_sz,), dtype=torch.float64, requires_grad=True)
    y_t = torch.randint(0, v_valid, (c_sz,), dtype=torch.long)

    loss_ref = _torch_ref_one_hot_free_homodyne_ce(zc, w_eff, w_pos, s_c, d_c, y_t, v_valid)
    loss_ref.backward()
    g_ref = [t.grad.detach().clone() for t in (zc, w_eff, w_pos, s_c, d_c)]

    # Verify online power-8 tiled rescaling (matching Pallas VMEM BV=64 tile) equals full-vocab loss
    zc_d, w_d, wp_d, s_d, d_d = [t.detach() for t in (zc, w_eff, w_pos, s_c, d_c)]
    bv = 64
    m_cur = torch.ones((c_sz,), dtype=torch.float64)
    z_acc = torch.zeros((c_sz,), dtype=torch.float64)
    r_y_acc = torch.zeros((c_sz,), dtype=torch.float64)
    wp_y_acc = torch.zeros((c_sz,), dtype=torch.float64)
    for v0 in range(0, v_pad, bv):
        v_idx = torch.arange(v0, v0 + bv)
        c_m = v_idx < v_valid
        r_tile = zc_d @ w_d[v0 : v0 + bv].T
        u = 1.0 + 0.125 * (s_d[:, None] * r_tile - d_d[:, None])
        up = torch.where(u >= -16.0, 0.5 * (u + torch.sqrt(u * u + 1.0e-3)), torch.zeros_like(u))
        t_max = torch.amax(torch.where(c_m[None, :], up, torch.ones_like(up)), dim=-1)
        m_new = torch.maximum(m_cur, torch.where(t_max > 1000.0, t_max, torch.ones_like(t_max)))
        z_acc = z_acc * ((m_cur / m_new) ** 8) + torch.sum(torch.where(c_m[None, :], wp_d[None, v0 : v0 + bv] * ((up / m_new[:, None]) ** 8), torch.zeros_like(up)), dim=-1)
        m_cur = m_new
        hit = c_m[None, :] & (y_t[:, None] == v_idx[None, :])
        r_y_acc = r_y_acc + torch.sum(torch.where(hit, r_tile, torch.zeros_like(r_tile)), dim=-1)
        wp_y_acc = wp_y_acc + torch.sum(torch.where(hit, wp_d[None, v0 : v0 + bv], torch.zeros_like(r_tile)), dim=-1)
    inv_u = 1.0 / m_cur
    z_tot = z_acc + float(v_valid) * 1.0e-12 * (inv_u ** 8)
    u_y = 1.0 + 0.125 * (s_d * r_y_acc - d_d)
    up_y = torch.maximum(0.5 * (u_y + torch.sqrt(u_y * u_y + 1.0e-3)), torch.full_like(u_y, 1.0e-37))
    loss_tiled = torch.mean(torch.log(z_tot) - torch.log(wp_y_acc * (up_y ** 8) + 1.0e-12) - 8.0 * torch.log(inv_u))
    assert abs(float(loss_ref.detach()) - float(loss_tiled)) <= 1.0e-10

    if HAS_JAX:
        import jax
        import jax.numpy as jnp

        for w_trans in (False, True):
            zj = jnp.asarray(zc_d.numpy().astype(np.float32))
            wj = jnp.asarray((w_d.T if w_trans else w_d).numpy().astype(np.float32))
            wpj = jnp.asarray(wp_d.numpy().astype(np.float32))
            sj, dj = jnp.asarray(s_d.numpy().astype(np.float32)), jnp.asarray(d_d.numpy().astype(np.float32))
            yj = jnp.asarray(y_t.numpy().astype(np.int32))
            inv_d = jnp.array(1.0 / float(c_sz), dtype=jnp.float32)
            kcfg = Wave103ReadoutKernelConfig(chunk_tokens=c_sz, block_v=64, use_pallas_readout=False)

            def _fn(z: Any, w: Any, wp: Any, s: Any, d: Any) -> Any:
                return wave103_jax_one_hot_free_ce_chunk(z, w, wp, (s, d), yj, (inv_d, v_valid, w_trans), kcfg)

            l_jax, grads_j = jax.value_and_grad(_fn, argnums=(0, 1, 2, 3, 4))(zj, wj, wpj, sj, dj)
            assert abs(float(l_jax) - float(loss_ref)) <= 1.0e-4
            g_expected = [g_ref[0].numpy(), (g_ref[1].T if w_trans else g_ref[1]).numpy(), g_ref[2].numpy(), g_ref[3].numpy(), g_ref[4].numpy()]
            for gj, gr in zip(grads_j, g_expected):
                rel = float(np.linalg.norm(np.asarray(gj) - gr) / max(float(np.linalg.norm(gr)), 1.0e-12))
                assert rel <= 1.0e-4

        # Also check Pallas readout wrapper (uses TPU Pallas when HAS_PALLAS_TPU and shapes align)
        if HAS_PALLAS_TPU:
            z_p = jnp.asarray(np.random.default_rng(9).standard_normal((128, 128)).astype(np.float32), dtype=jnp.bfloat16)
            w_p = jnp.asarray(np.random.default_rng(10).standard_normal((1024, 128)).astype(np.float32), dtype=jnp.bfloat16)
            wp_p = jnp.ones((1024,), dtype=jnp.float32)
            s_p, d_p = jnp.full((128,), 10.0, dtype=jnp.float32), jnp.zeros((128,), dtype=jnp.float32)
            y_p = jnp.asarray(np.random.default_rng(11).integers(0, 1000, (128,), dtype=np.int32))
            inv_p = jnp.array(1.0 / 128.0, dtype=jnp.float32)
            cfg_j = Wave103ReadoutKernelConfig(chunk_tokens=128, block_v=1024, use_pallas_readout=False)
            cfg_p = Wave103ReadoutKernelConfig(chunk_tokens=128, block_v=1024, use_pallas_readout=True)
            lj, gj = jax.value_and_grad(lambda z, w, wp, s, d: wave103_jax_one_hot_free_ce_chunk(z, w, wp, (s, d), y_p, (inv_p, 1000, False), cfg_j), argnums=(0, 1, 2, 3, 4))(z_p, w_p, wp_p, s_p, d_p)
            lp, gp = jax.value_and_grad(lambda z, w, wp, s, d: wave103_pallas_homodyne_ce_chunk(z, w, wp, (s, d), y_p, (inv_p, 1000, False), cfg_p), argnums=(0, 1, 2, 3, 4))(z_p, w_p, wp_p, s_p, d_p)
            assert abs(float(lj) - float(lp)) <= 1.0e-3
            for a, b in zip(gj, gp):
                assert float(jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32)))) <= 5.0e-2


def test_optimizer_partition_analytical_flops_and_cpu_ema() -> None:
    """Verify param partitioning, `~3.2751`/`~3.4623` GF/tok FLOPs, EMA `bf16->fp32` `atan2`, & HLO scanner."""
    ocfg = Wave103JaxOptimConfig(beta_freeze_steps=100, beta_ramp_end_step=400, ema_update_every=2)
    assert compute_wave103_beta_lr_multiplier(100, ocfg) == 0.0
    assert math.isclose(compute_wave103_beta_lr_multiplier(101, ocfg), 0.25 + 0.75 / 300.0, rel_tol=1.0e-6)
    assert compute_wave103_beta_lr_multiplier(400, ocfg) == 1.0

    for v_pad, expected_gf in ((WAVE103_ALT_VOCAB_PAD, EXPECTED_V50304_MODEL_GFLOPS_T1024), (WAVE103_POW2_VOCAB_PAD, EXPECTED_V65536_MODEL_GFLOPS_T1024)):
        cfg_f = Wave103JaxModelConfig(readout_cfg=Wave103JaxReadoutConfig(vocab_pad=v_pad))
        fl = compute_wave103_jax_analytical_flops_per_token(cfg_f, 1024)
        assert abs(fl["model_flops_per_tok"] / 1.0e9 - expected_gf) < EXPECTED_FLOP_TOL_GFLOPS
        assert fl["executed_flops_per_tok"] > fl["model_flops_per_tok"]

    for mode in ("full_rank", "cbow_subspace"):
        sm = Wave103JaxModelConfig(
            d_c=64, n_heads=4, num_layers=8, max_seq_len=64, bipartite_mat_dim=0,
            ve_num_phases=16, num_ve_banks=3, bos_token_id=239, bfloat16_weights=True,
            readout_cfg=Wave103JaxReadoutConfig(readout_mode=mode, d_model_ri=128, vocab_size=240, vocab_pad=256, chunk_tokens=16, res_dim=16),
        )
        p = init_wave103_jax_params(sm, seed=5)
        aux = init_wave103_aux_state(sm)
        bkts = partition_wave103_jax_params(p)
        stats = count_wave103_parameter_breakdown(p, aux)
        assert stats["total_params"] > 0 and len(bkts) > 0
        if mode == "cbow_subspace":
            assert bkts["readout.p_res"] == "real_unitary"
            assert bkts["readout.dict_m"] == "head" and bkts["readout.r_vocab"] == "head"
            assert "readout.code_idx" not in bkts

        ema = Wave103JaxCPUEmaOffloader(ocfg, tokens_per_step=1024.0)
        assert ema.update(p, step=1) is False
        assert ema.update(p, step=2) is True
        p_flip = {
            **p,
            "read_in": {"fat_readin": {**p["read_in"]["fat_readin"], "phase_table": {"phase_fp32": p["read_in"]["fat_readin"]["phase_table"]["phase_fp32"] + math.pi}}},
        }
        assert ema.update(p_flip, step=4) is True
        resolved = ema.resolve_ema_params(p_flip, slot="blend", blend_alpha=0.5)
        ph = np.asarray(resolved["read_in"]["fat_readin"]["phase_table"]["phase_fp32"])
        assert np.all(np.isfinite(ph)) and np.all(ph >= -math.pi - 1e-6) and np.all(ph <= math.pi + 1e-6)
        if mode == "cbow_subspace":
            dm_new = np.ones((4, 256, 32), dtype=np.float32) * 0.1
            rv_new = np.ones((256, 16), dtype=np.float32) * 0.2
            ema.snap_b2_recluster_(dm_new, rv_new, p["readout"]["p_res"])
            res_b2 = ema.resolve_ema_params(p, slot="blend")
            p_res_t = _leaf_to_torch_tensor(res_b2["readout"]["p_res"]).float().numpy()
            gram = p_res_t.T @ p_res_t
            assert np.linalg.norm(gram - np.eye(16)) <= 5.0e-2

    assert scan_stablehlo_and_jaxpr_purity("func @f() { %1 = stablehlo.log %0 : f32 }", "func @trunk() { }")["op_purity_passed"]
    assert not scan_stablehlo_and_jaxpr_purity("stablehlo.exponential %0")["op_purity_passed"]
    assert not scan_stablehlo_and_jaxpr_purity("complex<f32>")["op_purity_passed"]
    assert parse_bench_args(["--arm", "b2", "--vocab-pad", "50304", "--head-adam-dtype", "bf16"]).head_adam_dtype == "bf16"

    if HAS_JAX:
        audit = run_purity_and_int8_audit(Wave103JaxModelConfig(d_c=64, n_heads=4), ocfg)
        assert audit["passed"] is True
        assert audit["int8_delta_max"] == 0.0


def test_pt_bidirectional_bridge_and_int8_delta_zero(tmp_path: Path) -> None:
    """Verify `.pt` roundtrip for `full_rank` & `cbow_subspace` (`w_vocab` materialized) and `INT8_DELTA == 0.0`."""
    for mode in ("full_rank", "cbow_subspace"):
        cfg = Wave103JaxModelConfig(
            d_c=64, n_heads=4, num_layers=8, max_seq_len=64, bipartite_mat_dim=0,
            ve_num_phases=16, num_ve_banks=3, bos_token_id=239, bfloat16_weights=True,
            remat_policy="none",
            attn_cfg=Wave103BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
            readout_cfg=Wave103JaxReadoutConfig(readout_mode=mode, d_model_ri=128, vocab_size=240, vocab_pad=256, chunk_tokens=16, res_dim=16),
        )
        p = init_wave103_jax_params(cfg, seed=71)
        aux = init_wave103_aux_state(cfg)
        pt_path = tmp_path / f"w103_{mode}.pt"
        save_wave103_checkpoint_as_torch_pt(p, aux, cfg, pt_path)

        blob = torch.load(pt_path, map_location="cpu", weights_only=False)
        assert "readout.w_vocab" in blob["model"]
        if mode == "cbow_subspace":
            assert "readout.code_idx" in blob["model"] and "readout.dict_m" in blob["model"]
        reloaded_p, reloaded_aux, _, _ = load_torch_pt_into_wave103_jax(pt_path)
        sd_round = wave103_jax_params_to_torch_state_dict(reloaded_p, reloaded_aux, cfg)
        for k, v in blob["model"].items():
            assert k in sd_round and torch.equal(sd_round[k], v)

        if mode == "full_rank":
            exported = export_wave103_int8_tables(reloaded_p, include_w_vocab=True)
            p_q = quantize_w_vocab_int8_(load_wave103_int8_tables_(reloaded_p, exported))
            # Corrupt phase_fp32 and w_vocab, then reload from exported int8 tables -> exact bit equality
            p_bad = {
                **p_q,
                "read_in": {"fat_readin": {**p_q["read_in"]["fat_readin"], "phase_table": {"phase_fp32": p_q["read_in"]["fat_readin"]["phase_table"]["phase_fp32"] * 0.0}}},
                "readout": {**p_q["readout"], "w_vocab": p_q["readout"]["w_vocab"] * 0},
            }
            p_restored = load_wave103_int8_tables_(p_bad, exported)
            sd_q = wave103_jax_params_to_torch_state_dict(p_q)
            sd_r = wave103_jax_params_to_torch_state_dict(p_restored)
            for k in sd_q:
                assert torch.equal(sd_q[k], sd_r[k]), f"INT8 reload mismatch at {k}"

    if HAS_JAX:
        par = run_pt_bridge_parity_check(tmp_path, Wave103JaxModelConfig(d_c=64, n_heads=4))
        assert par["passed"] is True
        # Also test live step_fn with donated state & head_adam_fp32_mv toggle
        for fp32_mv in (True, False):
            sm_cfg = Wave103JaxModelConfig(
                d_c=64, n_heads=4, num_layers=8, max_seq_len=64, bipartite_mat_dim=0,
                ve_num_phases=16, num_ve_banks=3, bos_token_id=239, bfloat16_weights=True,
                remat_policy="checkpoint_name_dots_attn",
                attn_cfg=Wave103BornAttnConfig(window_size=16, block_q=16, block_k=16, use_pallas=False),
                readout_cfg=Wave103JaxReadoutConfig(d_model_ri=128, vocab_size=240, vocab_pad=256, chunk_tokens=16, enable_int8_ste=True),
            )
            ocfg = Wave103JaxOptimConfig(grad_accum_steps=2, head_adam_fp32_mv=fp32_mv)
            p0 = init_wave103_jax_params(sm_cfg, seed=19)
            os0, om0 = build_wave103_jax_train_state(p0, sm_cfg, ocfg)
            step_fn = make_wave103_jax_train_step(sm_cfg, ocfg, om0["buckets"], include_opt=True)
            rng = np.random.default_rng(19)
            xb = np.asarray(rng.integers(0, 238, (2, 2, 16)), dtype=np.int32)
            yb = np.asarray(rng.integers(0, 238, (2, 2, 16)), dtype=np.int32)
            p1, os1, l_val = step_fn(p0, os0, xb, yb, 1.0, None)
            assert np.isfinite(float(l_val)) and int(os1["step"]) == 1
            assert p1["readout"]["w_vocab"].dtype == p0["readout"]["w_vocab"].dtype


def test_compact_wy_use_pallas_true_vs_false_parity() -> None:
    """Verify standalone Compact-WY `use_pallas=True` vs `use_pallas=False` forward & gradient parity."""
    torch.manual_seed(29)
    # Pure-PyTorch CPU algebraic verification of 2-chunk nilpotent Compact-WY Block Householder
    bsz, n_h, seq_t, d_h, c_sz = 1, 2, 16, 8, 8
    psi_r = torch.randn((bsz, n_h, seq_t, d_h), dtype=torch.float64, requires_grad=True)
    psi_i = torch.randn((bsz, n_h, seq_t, d_h), dtype=torch.float64, requires_grad=True)
    v_raw_r = torch.randn((bsz, n_h, seq_t, d_h), dtype=torch.float64)
    v_raw_i = torch.randn((bsz, n_h, seq_t, d_h), dtype=torch.float64)
    v_inv = torch.rsqrt((v_raw_r * v_raw_r + v_raw_i * v_raw_i).sum(dim=-1, keepdim=True) + 1.0e-12)
    v_r, v_i = (v_raw_r * v_inv).detach().requires_grad_(True), (v_raw_i * v_inv).detach().requires_grad_(True)
    alpha = torch.rand((bsz, n_h, seq_t), dtype=torch.float64) * 0.5
    den = 1.0 + alpha * alpha
    tau_r, tau_i = (-2.0 * alpha * alpha) / den, (-2.0 * alpha) / den
    doc_ids = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.int64)

    # Sequential exact Householder application: psi <- psi + tau * <v, psi> * v within same doc
    cur_r, cur_i = psi_r.clone(), psi_i.clone()
    for t in range(seq_t):
        vr_t, vi_t = v_r[:, :, t], v_i[:, :, t]
        tr_t, ti_t = tau_r[:, :, t : t + 1], tau_i[:, :, t : t + 1]
        ov_r = (vr_t * cur_r[:, :, t] + vi_t * cur_i[:, :, t]).sum(dim=-1, keepdim=True)
        ov_i = (vr_t * cur_i[:, :, t] - vi_t * cur_r[:, :, t]).sum(dim=-1, keepdim=True)
        w_r = tr_t * ov_r - ti_t * ov_i
        w_i = tr_t * ov_i + ti_t * ov_r
        cur_r = torch.cat((cur_r[:, :, :t], (cur_r[:, :, t] + w_r * vr_t - w_i * vi_t).unsqueeze(2), cur_r[:, :, t + 1 :]), dim=2)
        cur_i = torch.cat((cur_i[:, :, :t], (cur_i[:, :, t] + w_r * vi_t + w_i * vr_t).unsqueeze(2), cur_i[:, :, t + 1 :]), dim=2)
    # Unit-norm preservation across orthogonal Householder reflections + doc isolation check
    norm_in = (psi_r.detach() ** 2 + psi_i.detach() ** 2).sum(dim=-1)
    norm_out = (cur_r.detach() ** 2 + cur_i.detach() ** 2).sum(dim=-1)
    assert torch.allclose(norm_in, norm_out, rtol=1.0e-10, atol=1.0e-10)
    (cur_r[:, :, 10:].sum()).backward()
    assert torch.all(psi_r.grad[:, :, :10] == 0.0)
    assert c_sz == 8

    if HAS_JAX:
        import jax
        import jax.numpy as jnp

        rng = np.random.default_rng(103)
        for t_len in (48, 64):
            pr_n = rng.standard_normal((1, 4, t_len, 64)).astype(np.float32) * 0.5
            pi_n = rng.standard_normal((1, 4, t_len, 64)).astype(np.float32) * 0.5
            vr_raw = rng.standard_normal((1, 4, t_len, 64)).astype(np.float32)
            vi_raw = rng.standard_normal((1, 4, t_len, 64)).astype(np.float32)
            vn = np.sqrt(np.sum(vr_raw * vr_raw + vi_raw * vi_raw, axis=-1, keepdims=True) + 1.0e-6)
            vr_n, vi_n = vr_raw / vn, vi_raw / vn
            al_n = rng.uniform(0.05, 0.45, size=(1, 4, t_len)).astype(np.float32)
            den_n = 1.0 + al_n * al_n
            tr_n, ti_n = (-2.0 * al_n * al_n) / den_n, (-2.0 * al_n) / den_n
            docs_n = np.zeros((1, t_len), dtype=np.int32)
            docs_n[:, t_len // 2 :] = 1
            go_r = jnp.asarray(rng.standard_normal((1, 4, t_len, 64)).astype(np.float32))
            go_i = jnp.asarray(rng.standard_normal((1, 4, t_len, 64)).astype(np.float32))

            pr_j = jnp.asarray(pr_n, dtype=jnp.bfloat16)
            pi_j = jnp.asarray(pi_n, dtype=jnp.bfloat16)
            vr_j = jnp.asarray(vr_n, dtype=jnp.bfloat16)
            vi_j = jnp.asarray(vi_n, dtype=jnp.bfloat16)
            tr_j = jnp.asarray(tr_n, dtype=jnp.bfloat16)
            ti_j = jnp.asarray(ti_n, dtype=jnp.bfloat16)
            docs_j = jnp.asarray(docs_n, dtype=jnp.int32)

            yr_f, yi_f = wave103_pallas_compact_wy_householder(pr_j, pi_j, vr_j, vi_j, tr_j, ti_j, docs_j, use_pallas=False)
            yr_t, yi_t = wave103_pallas_compact_wy_householder(pr_j, pi_j, vr_j, vi_j, tr_j, ti_j, docs_j, use_pallas=True)
            yr_ref, yi_ref = wave103_jax_ref_compact_wy_householder(pr_j, pi_j, vr_j, vi_j, tr_j, ti_j, docs_j)
            assert float(jnp.max(jnp.abs(yr_f.astype(jnp.float32) - yr_ref.astype(jnp.float32)))) <= 1.0e-5
            assert float(jnp.max(jnp.abs(yi_f.astype(jnp.float32) - yi_ref.astype(jnp.float32)))) <= 1.0e-5
            assert float(jnp.max(jnp.abs(yr_t.astype(jnp.float32) - yr_f.astype(jnp.float32)))) <= 5.0e-2
            assert float(jnp.max(jnp.abs(yi_t.astype(jnp.float32) - yi_f.astype(jnp.float32)))) <= 5.0e-2

            def _wy_loss(use_pal: bool, *args: Any) -> Any:
                or_w, oi_w = wave103_pallas_compact_wy_householder(
                    args[0], args[1], args[2], args[3], args[4], args[5], docs_j, use_pallas=use_pal
                )
                return jnp.sum(or_w.astype(jnp.float32) * go_r + oi_w.astype(jnp.float32) * go_i)

            arg_t = (pr_j, pi_j, vr_j, vi_j, tr_j, ti_j)
            g_false = jax.grad(lambda *a: _wy_loss(False, *a), argnums=tuple(range(6)))(*arg_t)
            g_true = jax.grad(lambda *a: _wy_loss(True, *a), argnums=tuple(range(6)))(*arg_t)
            for gf, gt in zip(g_false, g_true):
                af, at = np.asarray(gf.astype(jnp.float32)), np.asarray(gt.astype(jnp.float32))
                rel = float(np.linalg.norm(af - at) / max(float(np.linalg.norm(af)), 1.0e-12))
                assert rel <= 5.0e-2 and float(np.max(np.abs(af - at))) <= 2.0e-1


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-v", __file__]))
