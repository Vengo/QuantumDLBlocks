"""Unit & Parity Tests for Option 2.6 Triton Kernels (`op26_gdn2_chunk64`, `op26_causal_conv4_btd`).

Runnable directly via `python3 -m unittest tests/test_option26_kernels_unit.py`:
1. Sequential GDN-2 Option A recurrence oracle `S_t = alpha_t (I - k_t e_t^H) S_{t-1} + k_t z_t^T`
   with `e_t = b_t * k_t`, `z_t = w_t * v_t` across `T in {19, 64, 130}` (5D & 4D layouts) + bwd parity.
2. Extreme forgetting test (`prod alpha_m < 1e-4`) proving zero `Gamma_i` floor or `Gamma_i / Gamma_j`
   division bug (fast forgetting actually decays `< 1e-4` instead of clamping to `1.0`).
3. `<BOS>` document-boundary isolation for both `op26_gdn2_chunk64` (`lam = 0`) and
   `op26_causal_conv4_btd` (`doc_ids`).
4. `StrictQuantumDispatchMode` purity (`0` forbidden ops, `0` `complex64`/`complex128` allocations)
   across forward and backward of both ops.
5. CUDA Triton `bf16` fwd/bwd parity (including `BV=32` & `BV=64`) and `torch.compile(dynamic=False)`
   `0` graph-break verification (`torch._dynamo.explain` + compiled fwd/bwd).
"""

from __future__ import annotations

import contextlib
from pathlib import Path
import sys
import unittest

import torch

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.autograd_efficiency_auditor import StrictQuantumDispatchMode  # noqa: E402
from qdlblocks.kernels.option26_triton_kernels import (  # noqa: E402
    OP26_HEAD_DIM,
    Op26CausalConv4Config,
    Op26GDN2Config,
    _eager_op26_causal_conv4_btd,
    _eager_op26_gdn2_chunk64,
    _op26_causal_conv4_btd_op,
    _op26_gdn_fwd_op,
    _run_op26_gdn_fwd_kernels,
    op26_causal_conv4_btd,
    op26_gdn2_chunk64,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
OP26_TEST_FP32_ATOL: float = 1.0e-4
OP26_TEST_FP32_BWD_REL_TOL: float = 1.0e-4
OP26_TEST_BF16_FWD_ATOL: float = 2.0e-2
OP26_TEST_BF16_BWD_REL_TOL: float = 5.0e-2
OP26_TEST_EXACT_ISO_TOL: float = 1.0e-6
OP26_TEST_EXTREME_DECAY_MAX_OUT: float = 2.0e-5
OP26_TEST_EPS_NORM: float = 1.0e-7
OP26_OPCHECK_UTILS: tuple[str, ...] = (
    "test_schema",
    "test_faketensor",
    "test_autograd_registration",
    "test_aot_dispatch_dynamic",
)


def _cplx_l2_norm_ri(x_ri: torch.Tensor) -> torch.Tensor:
    """Normalize `(2, B, H, T, d_h)` complex pair along `d_h` in `fp32` (`0` `clamp_min`)."""
    xf = x_ri.float()
    sq = xf[0].square() + xf[1].square()
    inv = torch.rsqrt(sq.sum(dim=-1, keepdim=True) + OP26_TEST_EPS_NORM)
    return xf * inv.unsqueeze(0)


def _rational_sigmoid_01(u: torch.Tensor) -> torch.Tensor:
    return 0.5 + 0.5 * u * torch.rsqrt(1.0 + u.square())


def _sequential_gdn2_oracle(
    q_ri: torch.Tensor,
    k_ri: torch.Tensor,
    e_ri: torch.Tensor,
    z_ri: torch.Tensor,
    lam: torch.Tensor,
) -> torch.Tensor:
    """Exact sequential O(T) recurrence `S_t = alpha_t (I - k_t e_t^H) S_{t-1} + k_t z_t^T`."""
    qf, kf, ef, zf = q_ri.float(), k_ri.float(), e_ri.float(), z_ri.float()
    lam_f = lam.float()
    _, b_sz, h_num, seq_t, d_h = qf.shape
    eye = torch.eye(d_h, device=qf.device, dtype=torch.float32).view(1, 1, d_h, d_h)
    s_re = torch.zeros((b_sz, h_num, d_h, d_h), device=qf.device, dtype=torch.float32)
    s_im = torch.zeros((b_sz, h_num, d_h, d_h), device=qf.device, dtype=torch.float32)
    o_re_l, o_im_l = [], []
    for t in range(seq_t):
        qr, qi = qf[0, :, :, t], qf[1, :, :, t]
        kr, ki = kf[0, :, :, t], kf[1, :, :, t]
        er, ei = ef[0, :, :, t], ef[1, :, :, t]
        zr, zi = zf[0, :, :, t], zf[1, :, :, t]
        lt = lam_f[:, :, t].unsqueeze(-1).unsqueeze(-1)

        ke_r = kr.unsqueeze(-1) * er.unsqueeze(-2) + ki.unsqueeze(-1) * ei.unsqueeze(-2)
        ke_i = ki.unsqueeze(-1) * er.unsqueeze(-2) - kr.unsqueeze(-1) * ei.unsqueeze(-2)
        a_r, a_i = lt * (eye - ke_r), -lt * ke_i
        kz_r = kr.unsqueeze(-1) * zr.unsqueeze(-2) - ki.unsqueeze(-1) * zi.unsqueeze(-2)
        kz_i = kr.unsqueeze(-1) * zi.unsqueeze(-2) + ki.unsqueeze(-1) * zr.unsqueeze(-2)

        s_re_n = torch.matmul(a_r, s_re) - torch.matmul(a_i, s_im) + kz_r
        s_im_n = torch.matmul(a_r, s_im) + torch.matmul(a_i, s_re) + kz_i
        s_re, s_im = s_re_n, s_im_n

        o_re_l.append((qr.unsqueeze(-2) @ s_re + qi.unsqueeze(-2) @ s_im).squeeze(-2))
        o_im_l.append((qr.unsqueeze(-2) @ s_im - qi.unsqueeze(-2) @ s_re).squeeze(-2))
    return torch.stack((torch.stack(o_re_l, dim=2), torch.stack(o_im_l, dim=2)), dim=0)


def _sequential_causal_conv4_oracle(
    qkv_ri: torch.Tensor,
    conv_w: torch.Tensor,
    doc_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact scalar-loop causal 4-tap FIR oracle returning `(q_ri, k_ri, v_ri)` `(2, B, H, T, d_h)`."""
    _, b_sz, seq_t, three_d = qkv_ri.shape
    d_model = three_d // 3
    h_num = d_model // OP26_HEAD_DIM
    xf = qkv_ri.float()
    wf = conv_w.float()
    out = torch.zeros_like(xf)
    for t in range(seq_t):
        for lag in range(4):
            t_src = t - lag
            if t_src < 0:
                continue
            val = xf[:, :, t_src, :] * wf[3 - lag].view(1, 1, three_d)
            if doc_ids is not None and lag > 0:
                same = (doc_ids[:, t] == doc_ids[:, t_src]).view(1, b_sz, 1)
                val = torch.where(same, val, 0.0)
            out[:, :, t, :] = out[:, :, t, :] + val
    out_d = out.to(qkv_ri.dtype)
    q = out_d[..., :d_model].view(2, b_sz, seq_t, h_num, OP26_HEAD_DIM).permute(0, 1, 3, 2, 4).contiguous()
    k = out_d[..., d_model : 2 * d_model].view(2, b_sz, seq_t, h_num, OP26_HEAD_DIM).permute(0, 1, 3, 2, 4).contiguous()
    v = out_d[..., 2 * d_model :].view(2, b_sz, seq_t, h_num, OP26_HEAD_DIM).permute(0, 1, 3, 2, 4).contiguous()
    return q, k, v


def _make_gdn2_inputs(
    b_sz: int, h_num: int, seq_t: int, device: torch.device, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    q_ri = _cplx_l2_norm_ri(torch.randn((2, b_sz, h_num, seq_t, OP26_HEAD_DIM), generator=g).to(device))
    k_ri = _cplx_l2_norm_ri(torch.randn((2, b_sz, h_num, seq_t, OP26_HEAD_DIM), generator=g).to(device))
    v_ri = torch.randn((2, b_sz, h_num, seq_t, OP26_HEAD_DIM), generator=g).to(device)
    b_gate = _rational_sigmoid_01(torch.randn((1, b_sz, h_num, seq_t, OP26_HEAD_DIM), generator=g).to(device))
    w_gate = _rational_sigmoid_01(torch.randn((1, b_sz, h_num, seq_t, OP26_HEAD_DIM), generator=g).to(device))
    e_ri = b_gate * k_ri
    z_ri = w_gate * v_ri
    lam = _rational_sigmoid_01(torch.randn((b_sz, h_num, seq_t), generator=g).to(device) + 0.8)
    return q_ri, k_ri, e_ri, z_ri, lam


class TestOption26Kernels(unittest.TestCase):
    """Unit & Triton parity tests for Option 2.6 kernels (`op26_gdn2_chunk64`, `op26_causal_conv4_btd`)."""

    def test_gdn2_eager_vs_sequential_oracle_and_bwd(self) -> None:
        device = torch.device("cpu")
        for idx_t, seq_t in enumerate((19, 64, 130)):
            q_ri, k_ri, e_ri, z_ri, lam = _make_gdn2_inputs(2, 2, seq_t, device, seed=2601 + idx_t)
            if seq_t > 12:
                lam[:, :, 11] = 0.0
            if seq_t > 70:
                lam[:, :, 70] = 0.0

            q_e, k_e, e_e, z_e, l_e = [t.clone().detach().requires_grad_(True) for t in (q_ri, k_ri, e_ri, z_ri, lam)]
            o_par = op26_gdn2_chunk64(q_e, k_e, e_e, z_e, l_e, chunk_size=64, cfg=Op26GDN2Config(use_triton=False))
            g_par = torch.autograd.grad(o_par.square().sum(), (q_e, k_e, e_e, z_e, l_e))

            q_s, k_s, e_s, z_s, l_s = [t.clone().detach().requires_grad_(True) for t in (q_ri, k_ri, e_ri, z_ri, lam)]
            o_seq = _sequential_gdn2_oracle(q_s, k_s, e_s, z_s, l_s)
            g_seq = torch.autograd.grad(o_seq.square().sum(), (q_s, k_s, e_s, z_s, l_s))

            self.assertLessEqual(float((o_par - o_seq).abs().max().item()), OP26_TEST_FP32_ATOL)
            for gp, gs in zip(g_par, g_seq):
                rel = float((gp - gs).norm().item() / max(1.0e-6, float(gs.norm().item())))
                self.assertLessEqual(rel, OP26_TEST_FP32_BWD_REL_TOL)

        # Verify 4D packed `(B, H, T, 2*d_h)` layout parity
        q_ri, k_ri, e_ri, z_ri, lam = _make_gdn2_inputs(1, 2, 64, device, seed=2609)
        o_5d = _eager_op26_gdn2_chunk64(q_ri, k_ri, e_ri, z_ri, lam)
        q4, k4, e4, z4 = [torch.cat((t[0], t[1]), dim=-1) for t in (q_ri, k_ri, e_ri, z_ri)]
        o_4d = op26_gdn2_chunk64(q4, k4, e4, z4, lam, cfg=Op26GDN2Config(use_triton=False))
        self.assertEqual(o_4d.shape, (1, 2, 64, 2 * OP26_HEAD_DIM))
        self.assertLessEqual(float((o_4d - torch.cat((o_5d[0], o_5d[1]), dim=-1)).abs().max().item()), 1.0e-6)

    def test_gdn2_extreme_forgetting_zero_gamma_floor(self) -> None:
        """Prove `prod alpha_m < 1e-4` actually decays `< 1e-4` (zero `Gamma_i` floor)."""
        device = torch.device("cpu")
        q_ri, k_ri, e_ri, z_ri, _ = _make_gdn2_inputs(1, 2, 64, device, seed=2610)
        lam = torch.full((1, 2, 64), 0.5, device=device, dtype=torch.float32)
        # 0.5 ** 20 = 9.5367e-7 << 1e-4; a naive 1e-4 floor would return ~1.0 instead!
        o_par = _eager_op26_gdn2_chunk64(q_ri, k_ri, e_ri, z_ri, lam)
        o_seq = _sequential_gdn2_oracle(q_ri, k_ri, e_ri, z_ri, lam)
        self.assertLessEqual(float((o_par - o_seq).abs().max().item()), OP26_TEST_FP32_ATOL)

        z_mut = z_ri.clone()
        z_mut[:, :, :, 0, :] = torch.randn_like(z_mut[:, :, :, 0, :]) * 10.0
        o_mut = _eager_op26_gdn2_chunk64(q_ri, k_ri, e_ri, z_mut, lam)
        delta_at_t20 = float((o_par[:, :, :, 20:, :] - o_mut[:, :, :, 20:, :]).abs().max().item())
        self.assertLessEqual(delta_at_t20, OP26_TEST_EXTREME_DECAY_MAX_OUT)

    def test_gdn2_and_conv4_bos_isolation_and_conv_oracle(self) -> None:
        device = torch.device("cpu")
        # 1. GDN-2 <BOS> isolation across chunk boundary (t=64) and intra-chunk (t=17)
        q_ri, k_ri, e_ri, z_ri, lam = _make_gdn2_inputs(2, 2, 128, device, seed=2611)
        lam[0, :, 17] = 0.0
        lam[1, :, 64] = 0.0
        o1 = op26_gdn2_chunk64(q_ri, k_ri, e_ri, z_ri, lam, cfg=Op26GDN2Config(use_triton=False))
        z_alt = z_ri.clone()
        z_alt[:, 0, :, :17, :] = torch.randn_like(z_alt[:, 0, :, :17, :])
        z_alt[:, 1, :, :64, :] = torch.randn_like(z_alt[:, 1, :, :64, :])
        o2 = op26_gdn2_chunk64(q_ri, k_ri, e_ri, z_alt, lam, cfg=Op26GDN2Config(use_triton=False))
        self.assertLessEqual(float((o1[:, 0, :, 17:, :] - o2[:, 0, :, 17:, :]).abs().max().item()), OP26_TEST_EXACT_ISO_TOL)
        self.assertLessEqual(float((o1[:, 1, :, 64:, :] - o2[:, 1, :, 64:, :]).abs().max().item()), OP26_TEST_EXACT_ISO_TOL)

        # 2. Causal Conv4 oracle parity & <BOS> doc_ids isolation across T in {19, 64, 130}
        for seq_t in (19, 64, 130):
            torch.manual_seed(2612 + seq_t)
            qkv = torch.randn((2, 2, seq_t, 3 * 128), device=device, dtype=torch.float32, requires_grad=True)
            conv_w = torch.randn((4, 3 * 128), device=device, dtype=torch.float32, requires_grad=True)
            doc_ids = torch.zeros((2, seq_t), device=device, dtype=torch.int32)
            doc_ids[0, min(11, seq_t - 1) :] = 1
            if seq_t > 64:
                doc_ids[1, 64:] = 1

            q_c, k_c, v_c = op26_causal_conv4_btd(qkv, conv_w, doc_ids, Op26CausalConv4Config(use_triton=False))
            g_c = torch.autograd.grad((q_c.square().sum() + k_c.square().sum() + v_c.square().sum()), (qkv, conv_w))

            qkv_ref, w_ref = qkv.detach().clone().requires_grad_(True), conv_w.detach().clone().requires_grad_(True)
            q_r, k_r, v_r = _sequential_causal_conv4_oracle(qkv_ref, w_ref, doc_ids)
            g_r = torch.autograd.grad((q_r.square().sum() + k_r.square().sum() + v_r.square().sum()), (qkv_ref, w_ref))

            for a, b in zip((q_c, k_c, v_c), (q_r, k_r, v_r)):
                self.assertLessEqual(float((a - b).abs().max().item()), OP26_TEST_FP32_ATOL)
            for ga, gb in zip(g_c, g_r):
                rel = float((ga - gb).norm().item() / max(1.0e-6, float(gb.norm().item())))
                self.assertLessEqual(rel, OP26_TEST_FP32_BWD_REL_TOL)

        # Verify mutating tokens before doc boundary cannot leak into next document
        qkv_base = torch.randn((2, 2, 70, 3 * 128), device=device, dtype=torch.float32)
        w_base = torch.randn((4, 3 * 128), device=device, dtype=torch.float32)
        doc_split = torch.zeros((2, 70), device=device, dtype=torch.int32)
        doc_split[0, 17:], doc_split[1, 64:] = 1, 1
        q1, k1, v1 = op26_causal_conv4_btd(qkv_base, w_base, doc_split, Op26CausalConv4Config(use_triton=False))
        qkv_mut = qkv_base.clone()
        qkv_mut[:, 0, :17, :] = torch.randn_like(qkv_mut[:, 0, :17, :])
        qkv_mut[:, 1, :64, :] = torch.randn_like(qkv_mut[:, 1, :64, :])
        q2, k2, v2 = op26_causal_conv4_btd(qkv_mut, w_base, doc_split, Op26CausalConv4Config(use_triton=False))
        for a, b in zip((q1, k1, v1), (q2, k2, v2)):
            self.assertEqual(float((a[:, 0, :, 17:, :] - b[:, 0, :, 17:, :]).abs().max().item()), 0.0)
            self.assertEqual(float((a[:, 1, :, 64:, :] - b[:, 1, :, 64:, :]).abs().max().item()), 0.0)

    def test_strict_quantum_dispatch_purity(self) -> None:
        device = torch.device("cpu")
        q_ri, k_ri, e_ri, z_ri, lam = _make_gdn2_inputs(1, 2, 64, device, seed=2620)
        qkv = torch.randn((2, 1, 64, 3 * 128), device=device, dtype=torch.float32, requires_grad=True)
        conv_w = torch.randn((4, 3 * 128), device=device, dtype=torch.float32, requires_grad=True)
        doc_ids = torch.zeros((1, 64), device=device, dtype=torch.int32)
        q_t, k_t, e_t, z_t, l_t = [t.clone().detach().requires_grad_(True) for t in (q_ri, k_ri, e_ri, z_ri, lam)]

        with StrictQuantumDispatchMode() as mode:
            qc, kc, vc = op26_causal_conv4_btd(qkv, conv_w, doc_ids)
            loss_c = qc.square().sum() + kc.square().sum() + vc.square().sum()
            loss_c.backward()
            qn, kn, vn = op26_causal_conv4_btd(qkv, conv_w, None)
            (qn.square().sum() + kn.square().sum() + vn.square().sum()).backward()
            out = op26_gdn2_chunk64(q_t, k_t, e_t, z_t, l_t)
            loss_g = out.square().sum()
            loss_g.backward()

        self.assertEqual(mode.forbidden_hits(), {})
        self.assertEqual(mode.complex_alloc_ops, [])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Option 2.6 Triton parity")
    def test_cuda_triton_gdn2_bf16_fwd_bwd_and_extreme_decay(self) -> None:
        device = torch.device("cuda")
        for seq_t in (64, 130):
            q_ri, k_ri, e_ri, z_ri, lam = _make_gdn2_inputs(2, 4, seq_t, device, seed=2630 + seq_t)
            lam[:, :, 18] = 0.0
            if seq_t > 70:
                lam[:, :, 70] = 0.0
            lam[:, 0, 22:45] = 0.5  # prod alpha < 1e-4

            t_in = [t.bfloat16().detach().requires_grad_(True) for t in (q_ri, k_ri, e_ri, z_ri)]
            lam_t = lam.float().detach().requires_grad_(True)
            o_t = op26_gdn2_chunk64(*t_in, lam_t, cfg=Op26GDN2Config(use_triton=True))
            g_t = torch.autograd.grad(o_t.float().square().sum(), (*t_in, lam_t))

            e_in = [t.detach().clone().requires_grad_(True) for t in t_in]
            lam_e = lam_t.detach().clone().requires_grad_(True)
            o_e = _eager_op26_gdn2_chunk64(*e_in, lam_e)
            g_e = torch.autograd.grad(o_e.float().square().sum(), (*e_in, lam_e))

            self.assertLessEqual(float((o_t.float() - o_e).abs().max().item()), OP26_TEST_BF16_FWD_ATOL)
            for gt, ge in zip(g_t, g_e):
                self.assertTrue(torch.isfinite(gt).all())
                rel = float((gt.float() - ge.float()).norm().item() / max(1.0e-6, float(ge.float().norm().item())))
                self.assertLessEqual(rel, OP26_TEST_BF16_BWD_REL_TOL)

        # Also verify BV=64 column tiling forward kernel parity against BV=32 and eager
        q_ri, k_ri, e_ri, z_ri, lam = _make_gdn2_inputs(2, 4, 128, device, seed=2639)
        o_bv64, _, _ = _run_op26_gdn_fwd_kernels(q_ri.bfloat16(), k_ri.bfloat16(), e_ri.bfloat16(), z_ri.bfloat16(), lam, 64, 64)
        o_ref = _eager_op26_gdn2_chunk64(q_ri.bfloat16(), k_ri.bfloat16(), e_ri.bfloat16(), z_ri.bfloat16(), lam)
        self.assertLessEqual(float((o_bv64.float() - o_ref).abs().max().item()), OP26_TEST_BF16_FWD_ATOL)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Option 2.6 Triton Conv4 parity")
    def test_cuda_triton_causal_conv4_bf16_fwd_bwd_parity(self) -> None:
        device = torch.device("cuda")
        for seq_t, use_doc in ((19, True), (64, False), (130, True)):
            torch.manual_seed(2640 + seq_t)
            qkv = torch.randn((2, 2, seq_t, 3 * 256), device=device, dtype=torch.bfloat16, requires_grad=True)
            conv_w = torch.randn((4, 3 * 256), device=device, dtype=torch.float32, requires_grad=True)
            doc_ids = None
            if use_doc:
                doc_ids = torch.zeros((2, seq_t), device=device, dtype=torch.int32)
                doc_ids[0, min(11, seq_t - 1) :] = 1
                if seq_t > 64:
                    doc_ids[1, 64:] = 1

            qt, kt, vt = op26_causal_conv4_btd(qkv, conv_w, doc_ids)
            gt = torch.autograd.grad(qt.float().square().sum() + kt.float().square().sum() + vt.float().square().sum(), (qkv, conv_w))

            qkv_e = qkv.detach().clone().requires_grad_(True)
            w_e = conv_w.detach().clone().requires_grad_(True)
            qe, ke, ve = _eager_op26_causal_conv4_btd(qkv_e, w_e, doc_ids)
            ge = torch.autograd.grad(qe.float().square().sum() + ke.float().square().sum() + ve.float().square().sum(), (qkv_e, w_e))

            for a, b in zip((qt, kt, vt), (qe, ke, ve)):
                self.assertLessEqual(float((a.float() - b.float()).abs().max().item()), OP26_TEST_BF16_FWD_ATOL)
            for ga, gb in zip(gt, ge):
                self.assertTrue(torch.isfinite(ga).all())
                rel = float((ga.float() - gb.float()).norm().item() / max(1.0e-6, float(gb.float().norm().item())))
                self.assertLessEqual(rel, OP26_TEST_BF16_BWD_REL_TOL)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for torch.compile 0-graph-break check")
    def test_cuda_compile_zero_graph_breaks(self) -> None:
        device = torch.device("cuda")
        torch.manual_seed(2650)
        qkv = torch.randn((2, 2, 128, 3 * 256), device=device, dtype=torch.bfloat16, requires_grad=True)
        conv_w = torch.randn((4, 3 * 256), device=device, dtype=torch.float32, requires_grad=True)
        doc_ids = torch.zeros((2, 128), device=device, dtype=torch.int32)
        doc_ids[:, 64:] = 1
        lam = torch.full((2, 4, 128), 0.9, device=device, dtype=torch.float32, requires_grad=True)
        b_gate = torch.full((1, 2, 4, 128, OP26_HEAD_DIM), 0.5, device=device, dtype=torch.bfloat16, requires_grad=True)
        w_gate = torch.full((1, 2, 4, 128, OP26_HEAD_DIM), 0.7, device=device, dtype=torch.bfloat16, requires_grad=True)

        def _fn(x_qkv: torch.Tensor, cw: torch.Tensor, d_ids: torch.Tensor, lm: torch.Tensor, bg: torch.Tensor, wg: torch.Tensor) -> torch.Tensor:
            q_r, k_r, v_r = op26_causal_conv4_btd(x_qkv, cw, d_ids)
            q_n = _cplx_l2_norm_ri(q_r).to(torch.bfloat16)
            k_n = _cplx_l2_norm_ri(k_r).to(torch.bfloat16)
            return op26_gdn2_chunk64(q_n, k_n, bg * k_n, wg * v_r, lm)

        explanation = torch._dynamo.explain(_fn)(qkv, conv_w, doc_ids, lam, b_gate, w_gate)
        self.assertEqual(explanation.graph_break_count, 0, msg=f"Graph breaks detected: {explanation.break_reasons}")

        compiled_fn = torch.compile(_fn, dynamic=False)
        out = compiled_fn(qkv, conv_w, doc_ids, lam, b_gate, w_gate)
        loss = out.float().square().sum()
        loss.backward()
        for t in (qkv, conv_w, lam, b_gate, w_gate):
            self.assertIsNotNone(t.grad)
            assert t.grad is not None
            self.assertTrue(torch.isfinite(t.grad).all())

    def _run_compiled_conv4_fp32_case(self, use_autocast: bool, use_doc: bool) -> None:
        device = torch.device("cuda")
        torch.manual_seed(2660 + int(use_autocast) * 2 + int(use_doc))
        qkv = torch.randn((2, 2, 128, 3 * 256), device=device, dtype=torch.float32, requires_grad=True)
        conv_w = torch.randn((4, 3 * 256), device=device, dtype=torch.float32, requires_grad=True)
        doc_ids = None
        if use_doc:
            doc_ids = torch.zeros((2, 128), device=device, dtype=torch.int32)
            doc_ids[:, 64:] = 1

        def _conv_fn(
            x_qkv: torch.Tensor, cw: torch.Tensor, d_ids: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return op26_causal_conv4_btd(x_qkv, cw, d_ids)

        expected_dt = torch.bfloat16 if use_autocast else torch.float32
        torch._dynamo.reset()
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_autocast else contextlib.nullcontext()
        with amp_ctx:
            expl = torch._dynamo.explain(_conv_fn)(qkv, conv_w, doc_ids)
            self.assertEqual(expl.graph_break_count, 0, msg=f"Conv4 breaks: {expl.break_reasons}")
            compiled_conv = torch.compile(_conv_fn, dynamic=False)
            q_c, k_c, v_c = compiled_conv(qkv, conv_w, doc_ids)
            q_e, k_e, v_e = op26_causal_conv4_btd(
                qkv.detach(), conv_w.detach(), doc_ids, Op26CausalConv4Config(use_triton=False)
            )
            with StrictQuantumDispatchMode() as mode:
                q_d, k_d, v_d = op26_causal_conv4_btd(qkv.detach(), conv_w.detach(), doc_ids)
            self.assertEqual(mode.forbidden_hits(), {})
            self.assertEqual(mode.complex_alloc_ops, [])
            for dt_t in (q_d, k_d, v_d, q_e, k_e, v_e):
                self.assertEqual(dt_t.dtype, expected_dt)

        fwd_atol = OP26_TEST_BF16_FWD_ATOL if use_autocast else OP26_TEST_FP32_ATOL
        fwd_rtol = OP26_TEST_BF16_BWD_REL_TOL if use_autocast else OP26_TEST_FP32_BWD_REL_TOL
        q_ref, k_ref, v_ref = _eager_op26_causal_conv4_btd(qkv.detach(), conv_w.detach(), doc_ids)
        for out_t, eager_t, ref_t in zip((q_c, k_c, v_c), (q_e, k_e, v_e), (q_ref, k_ref, v_ref)):
            self.assertEqual(out_t.shape, (2, 2, 4, 128, OP26_HEAD_DIM))
            self.assertEqual(out_t.dtype, expected_dt)
            self.assertTrue(torch.isfinite(out_t).all())
            self.assertLessEqual(float((out_t.float() - eager_t.float()).abs().max().item()), fwd_atol)
            rel_err = float((out_t.float() - ref_t.float()).norm().item() / max(1.0e-6, float(ref_t.float().norm().item())))
            self.assertLessEqual(rel_err, fwd_rtol)

        (q_c.float().square().sum() + k_c.float().square().sum() + v_c.float().square().sum()).backward()
        for inp in (qkv, conv_w):
            self.assertIsNotNone(inp.grad)
            assert inp.grad is not None
            self.assertEqual(inp.grad.dtype, torch.float32)
            self.assertTrue(torch.isfinite(inp.grad).all())

    def _run_compiled_gdn2_fp32_case(self, use_autocast: bool) -> None:
        device = torch.device("cuda")
        q_r, k_r, e_r, z_r, lam = _make_gdn2_inputs(2, 4, 128, device, seed=2670 + int(use_autocast))
        lam[:, :, 64] = 0.0
        ins = [t.clone().detach().requires_grad_(True) for t in (q_r, k_r, e_r, z_r, lam)]

        def _gdn_fn(
            q_i: torch.Tensor, k_i: torch.Tensor, e_i: torch.Tensor, z_i: torch.Tensor, lm: torch.Tensor
        ) -> torch.Tensor:
            return op26_gdn2_chunk64(q_i, k_i, e_i, z_i, lm)

        expected_dt = torch.bfloat16 if use_autocast else torch.float32
        torch._dynamo.reset()
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_autocast else contextlib.nullcontext()
        with amp_ctx:
            expl = torch._dynamo.explain(_gdn_fn)(*ins)
            self.assertEqual(expl.graph_break_count, 0, msg=f"GDN2 breaks: {expl.break_reasons}")
            compiled_gdn = torch.compile(_gdn_fn, dynamic=False)
            out = compiled_gdn(*ins)
            o_e = op26_gdn2_chunk64(*[t.detach() for t in ins], cfg=Op26GDN2Config(use_triton=False))
            with StrictQuantumDispatchMode() as mode:
                o_d = op26_gdn2_chunk64(*[t.detach() for t in ins])
            self.assertEqual(mode.forbidden_hits(), {})
            self.assertEqual(mode.complex_alloc_ops, [])
            self.assertEqual(o_d.dtype, expected_dt)
            self.assertEqual(o_e.dtype, expected_dt)

        o_ref = _eager_op26_gdn2_chunk64(q_r, k_r, e_r, z_r, lam)
        eager_atol = OP26_TEST_BF16_FWD_ATOL if use_autocast else OP26_TEST_FP32_ATOL
        self.assertEqual(out.shape, (2, 2, 4, 128, OP26_HEAD_DIM))
        self.assertEqual(out.dtype, expected_dt)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(o_e).all())
        self.assertLessEqual(float((out.float() - o_ref.float()).abs().max().item()), OP26_TEST_BF16_FWD_ATOL)
        self.assertLessEqual(float((o_e.float() - o_ref.float()).abs().max().item()), eager_atol)
        self.assertLessEqual(float((out.float() - o_e.float()).abs().max().item()), OP26_TEST_BF16_FWD_ATOL)

        out.float().square().sum().backward()
        for inp in ins:
            self.assertIsNotNone(inp.grad)
            assert inp.grad is not None
            self.assertEqual(inp.grad.dtype, torch.float32)
            self.assertTrue(torch.isfinite(inp.grad).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for fp32/autocast torch.compile regression")
    def test_cuda_compile_fp32_without_and_with_autocast(self) -> None:
        for use_autocast in (False, True):
            self._run_compiled_gdn2_fp32_case(use_autocast)
            for use_doc in (False, True):
                self._run_compiled_conv4_fp32_case(use_autocast, use_doc)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for torch.library.opcheck")
    def test_cuda_torch_library_opcheck(self) -> None:
        device = torch.device("cuda")
        for dt in (torch.bfloat16, torch.float32):
            for non_contig in (False, True):
                for use_doc in (True, False):
                    torch.manual_seed(2680 + int(use_doc) + int(non_contig))
                    qkv_pad = torch.randn((2, 2, 128, 3 * 256 + 16), device=device, dtype=dt)
                    qkv_s = qkv_pad[..., : 3 * 256]
                    qkv = (qkv_s if non_contig else qkv_s.contiguous()).detach().requires_grad_(True)
                    conv_w = torch.randn((4, 3 * 256), device=device, dtype=torch.float32, requires_grad=True)
                    if use_doc:
                        doc_t = torch.zeros((2, 128), device=device, dtype=torch.int32)
                        doc_t[:, 64:] = 1
                    else:
                        doc_t = qkv.new_empty((0,), dtype=torch.int32)
                    res_conv = torch.library.opcheck(
                        _op26_causal_conv4_btd_op, (qkv, conv_w, doc_t), test_utils=OP26_OPCHECK_UTILS
                    )
                    for util_name in OP26_OPCHECK_UTILS:
                        self.assertEqual(res_conv[util_name], "SUCCESS")

                q_r, k_r, e_r, z_r, lam = _make_gdn2_inputs(2, 4, 128, device, seed=2690 + int(dt == torch.float32))
                lam[:, :, 64] = 0.0
                g_list = []
                for t in (q_r, k_r, e_r, z_r):
                    ct = t.to(dt)
                    if non_contig:
                        ct = ct.transpose(2, 3).contiguous().transpose(2, 3)
                    g_list.append(ct.detach().requires_grad_(True))
                args_gdn = (*g_list, lam.detach().requires_grad_(True), 64)
                res_gdn = torch.library.opcheck(_op26_gdn_fwd_op, args_gdn, test_utils=OP26_OPCHECK_UTILS)
                for util_name in OP26_OPCHECK_UTILS:
                    self.assertEqual(res_gdn[util_name], "SUCCESS")


if __name__ == "__main__":
    unittest.main()
