r"""Inter-Token Order-Sensitive Axis-2 Householder Context Entangler (`Wave 91` / `EXPERIMENT_PLAN_112.md`).

When to Use This Building Block:
- Use `Axis2HouseholderEntangler`, `Axis2HouseholderConfig`, and `apply_compact_wy_householder`
  whenever evolving token register wavefunctions across causal context with **order-sensitive**,
  unitary multi-particle entangling phase gates rather than commuting convex averaging:
  1. Computes `<BOS>`-document-isolated causal $p$-boson Born similarity
     $S_{t,s}^{(h)} = |\langle q_t^{(h)} \mid k_s^{(h)} \rangle_{\mathbb{C}}|^{2p}\,\mathbb{I}(0 \le s < t, \text{same\_doc})$
     in query chunks (`query_chunk_size=256`), avoiding `(B, H, T, T)` HBM spikes at `T=2048`.
  2. Selects top-$k$ ($k \in \{2, 4\}$) causal context states and sorts them into strict
     **chronological causal order** (`reverse_order=True` reverses order for exact
     `axis2_noncommutativity` audits).
  3. Maps normalized top-$k$ Born weights $\tilde{w}_{t,j} = \frac{S_{t,s_j}}{\sum_l S_{t,s_l} + \varepsilon_{\text{vac}}}$
     directly to rotation angles $\theta_{t,j} = \tilde{w}_{t,j}\theta_{\text{head},h,j}$
     (`gate_mode="trig"` via `cos`/`sin` or `gate_mode="cayley"` via rational Cayley
     $\tau = (-2a^2 - 2ia)/(1+a^2)$) with **zero `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`**.
  4. Executes sequential rank-1 Householder phase gates $U_{t|s_j} = I + \tau_{t,j}|\phi_{s_j}\rangle\langle\phi_{s_j}|$
     simultaneously across all `(B, H, T)` via a Rule-9 single-pass reverse-unitary adjoint
     (`U_j^H = I + tau_j^* phi_j phi_j^H`) autograd function saving only 6 tensors and zero
     intermediate $k$-step activations.

Why It Was Built & Mathematical Provenance (`EXPERIMENT_PLAN_112.md` / `Wave 91`):
- Pure causal Born attention computes convex mixtures of rank-1 densities, which commutes across
  context tokens up to weights and tends to depolarize marginals toward $I/d_{\text{sub}}$.
  Sequential rank-1 Householder phase gates preserve exact purity/norm while injecting genuine
  non-commutative word-order entanglement (`axis2_noncommutativity > 0.05`) and continuous
  gradients back to $(Q, K)$ through $\tilde{w}_{t,j}$.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import Tensor, nn

from .packed_complex_register_density_attn import complex_l2_normalize

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_112.md
# ==============================================================================
DEFAULT_AXIS2_NUM_HEADS: int = 8
DEFAULT_AXIS2_HEAD_DIM: int = 16
DEFAULT_AXIS2_TOP_K: int = 4
DEFAULT_AXIS2_BOSON_POWER: int = 2
DEFAULT_AXIS2_QUERY_CHUNK_SIZE: int = 256
DEFAULT_AXIS2_EPS_VAC: float = 1.0e-6
DEFAULT_AXIS2_BOS_TOKEN_ID: int = 50256
DEFAULT_AXIS2_INIT_THETA: float = math.pi
AXIS2_NORM_EPS: float = 1.0e-7

Axis2GateMode = Literal["trig", "cayley"]


@dataclass(frozen=True)
class Axis2HouseholderConfig:
    """Configuration for `Axis2HouseholderEntangler` (matches `PROJECT.md §4.3`)."""

    num_heads: int = DEFAULT_AXIS2_NUM_HEADS
    head_dim: int = DEFAULT_AXIS2_HEAD_DIM
    top_k: int = DEFAULT_AXIS2_TOP_K
    boson_power: int = DEFAULT_AXIS2_BOSON_POWER
    query_chunk_size: int = DEFAULT_AXIS2_QUERY_CHUNK_SIZE
    gate_mode: Axis2GateMode = "trig"
    eps_vac: float = DEFAULT_AXIS2_EPS_VAC
    bos_token_id: int = DEFAULT_AXIS2_BOS_TOKEN_ID


def _resolve_compute_dtype(tensor: Tensor) -> torch.dtype:
    """Return active autocast GPU dtype if enabled, else `tensor.dtype`."""
    if tensor.is_cuda and torch.is_autocast_enabled():
        return torch.get_autocast_dtype("cuda")
    return tensor.dtype


def _safe_l2_normalize(
    x_re: Tensor,
    x_im: Tensor,
    eps: float = AXIS2_NORM_EPS,
) -> tuple[Tensor, Tensor]:
    """Complex L2 normalization along `-1` with `float64` support for gradcheck and Triton fastpath."""
    if x_re.dtype == torch.float64:
        nsq = (x_re * x_re + x_im * x_im).sum(dim=-1, keepdim=True)
        inv = torch.rsqrt(torch.maximum(nsq, x_re.new_tensor(eps * eps)))
        return x_re * inv, x_im * inv
    return complex_l2_normalize(x_re, x_im, dim=-1, eps=eps)


class _SequentialHouseholderAdjointFn(torch.autograd.Function):
    """Rule-9 single-pass reverse-unitary adjoint autograd for sequential rank-1 Householder gates.

    Saves only 6 tensors (`out_re, out_im, phi_re, phi_im, tau_re, tau_im`) and reconstructs
    intermediate states in reverse via exact unitarity $U_j^H = I + \\tau_j^* \\phi_j \\phi_j^H$.
    """

    @staticmethod
    def forward(
        ctx,
        psi_re: Tensor,
        psi_im: Tensor,
        phi_re: Tensor,
        phi_im: Tensor,
        tau_re: Tensor,
        tau_im: Tensor,
    ) -> tuple[Tensor, Tensor]:
        compute_dtype = _resolve_compute_dtype(psi_re)
        acc_dtype = torch.float64 if psi_re.dtype == torch.float64 else torch.float32
        pr = psi_re.to(dtype=compute_dtype)
        pi = psi_im.to(dtype=compute_dtype)
        vr = phi_re.to(dtype=compute_dtype)
        vi = phi_im.to(dtype=compute_dtype)
        tr = tau_re.to(dtype=acc_dtype)
        ti = tau_im.to(dtype=acc_dtype)

        k_steps = vr.size(1)
        for j in range(k_steps):
            phi_jr = vr[:, j].unsqueeze(-1)
            phi_ji = vi[:, j].unsqueeze(-1)
            # alpha_j = phi_j^H @ psi -> (N, 1, r_env)
            pr_f = pr.to(dtype=acc_dtype)
            pi_f = pi.to(dtype=acc_dtype)
            pjr_f = phi_jr.to(dtype=acc_dtype)
            pji_f = phi_ji.to(dtype=acc_dtype)
            ar = (pjr_f * pr_f + pji_f * pi_f).sum(dim=-2, keepdim=True)
            ai = (pjr_f * pi_f - pji_f * pr_f).sum(dim=-2, keepdim=True)
            tjr = tr[:, j].view(-1, 1, 1)
            tji = ti[:, j].view(-1, 1, 1)
            # coeff = tau_j * alpha_j
            cr = (tjr * ar - tji * ai).to(dtype=compute_dtype)
            ci = (tjr * ai + tji * ar).to(dtype=compute_dtype)
            pr = pr + (phi_jr * cr - phi_ji * ci)
            pi = pi + (phi_jr * ci + phi_ji * cr)

        ctx.save_for_backward(pr, pi, vr, vi, tr, ti)
        ctx.psi_dtype = psi_re.dtype
        ctx.phi_dtype = phi_re.dtype
        ctx.tau_dtype = tau_re.dtype
        ctx.compute_dtype = compute_dtype
        ctx.acc_dtype = acc_dtype
        return pr, pi

    @staticmethod
    def backward(ctx, grad_out_re: Tensor, grad_out_im: Tensor):
        out_re, out_im, vr, vi, tr, ti = ctx.saved_tensors
        acc_dtype = ctx.acc_dtype

        pr = out_re.to(dtype=acc_dtype)
        pi = out_im.to(dtype=acc_dtype)
        gr = grad_out_re.to(dtype=acc_dtype)
        gi = grad_out_im.to(dtype=acc_dtype)
        vr_f = vr.to(dtype=acc_dtype)
        vi_f = vi.to(dtype=acc_dtype)

        k_steps = vr_f.size(1)
        g_phi_r = torch.empty_like(vr_f)
        g_phi_i = torch.empty_like(vi_f)
        g_tau_r = torch.empty_like(tr)
        g_tau_i = torch.empty_like(ti)

        for j in range(k_steps - 1, -1, -1):
            pjr = vr_f[:, j].unsqueeze(-1)
            pji = vi_f[:, j].unsqueeze(-1)
            tjr = tr[:, j].view(-1, 1, 1)
            tji = ti[:, j].view(-1, 1, 1)

            # Reconstruct pre-gate state Psi^{(j)} = U_j^H Psi^{(j+1)} = Psi^{(j+1)} + tau_j^* phi_j (phi_j^H Psi^{(j+1)})
            dot_pr = (pjr * pr + pji * pi).sum(dim=-2, keepdim=True)
            dot_pi = (pjr * pi - pji * pr).sum(dim=-2, keepdim=True)
            upd_pr = tjr * dot_pr + tji * dot_pi
            upd_pi = tjr * dot_pi - tji * dot_pr
            pr_prev = pr + (pjr * upd_pr - pji * upd_pi)
            pi_prev = pi + (pjr * upd_pi + pji * upd_pr)

            # alpha_j = phi_j^H @ Psi^{(j)}, beta_j = phi_j^H @ g_Psi^{(j+1)}
            ar = (pjr * pr_prev + pji * pi_prev).sum(dim=-2, keepdim=True)
            ai = (pjr * pi_prev - pji * pr_prev).sum(dim=-2, keepdim=True)
            br = (pjr * gr + pji * gi).sum(dim=-2, keepdim=True)
            bi = (pjr * gi - pji * gr).sum(dim=-2, keepdim=True)

            # g_tau_j = sum_e beta_{j,e} * alpha_{j,e}^*
            g_tau_r[:, j] = (br * ar + bi * ai).sum(dim=-1).squeeze(-1)
            g_tau_i[:, j] = (bi * ar - br * ai).sum(dim=-1).squeeze(-1)

            # g_phi_j = tau_j^* * (g_Psi^{(j+1)} @ alpha_j^*) + tau_j * (Psi^{(j)} @ beta_j^*)
            g_a_r = (gr * ar + gi * ai).sum(dim=-1)
            g_a_i = (gi * ar - gr * ai).sum(dim=-1)
            p_b_r = (pr_prev * br + pi_prev * bi).sum(dim=-1)
            p_b_i = (pi_prev * br - pr_prev * bi).sum(dim=-1)
            tjr_2d = tr[:, j].unsqueeze(-1)
            tji_2d = ti[:, j].unsqueeze(-1)
            g_phi_r[:, j] = (tjr_2d * g_a_r + tji_2d * g_a_i) + (tjr_2d * p_b_r - tji_2d * p_b_i)
            g_phi_i[:, j] = (tjr_2d * g_a_i - tji_2d * g_a_r) + (tjr_2d * p_b_i + tji_2d * p_b_r)

            # g_Psi^{(j)} = U_j^H @ g_Psi^{(j+1)} = g_Psi^{(j+1)} + tau_j^* phi_j beta_j
            g_upd_r = tjr * br + tji * bi
            g_upd_i = tjr * bi - tji * br
            gr = gr + (pjr * g_upd_r - pji * g_upd_i)
            gi = gi + (pjr * g_upd_i + pji * g_upd_r)
            pr = pr_prev
            pi = pi_prev

        return (
            gr.to(dtype=ctx.psi_dtype),
            gi.to(dtype=ctx.psi_dtype),
            g_phi_r.to(dtype=ctx.phi_dtype),
            g_phi_i.to(dtype=ctx.phi_dtype),
            g_tau_r.to(dtype=ctx.tau_dtype),
            g_tau_i.to(dtype=ctx.tau_dtype),
        )


def apply_compact_wy_householder(
    psi_re: Tensor,
    psi_im: Tensor,
    phi_re: Tensor,
    phi_im: Tensor,
    tau_re: Tensor,
    tau_im: Tensor,
) -> tuple[Tensor, Tensor]:
    """Reference Compact WY application $Q = I + V T V^H$ for `(N, d_h, r)` states (`<= 8` args).

    Used to independently verify equivalence against sequential `_SequentialHouseholderAdjointFn`.
    """
    acc_dtype = torch.float64 if psi_re.dtype == torch.float64 else torch.float32
    vr = phi_re.to(dtype=acc_dtype).transpose(-1, -2)
    vi = phi_im.to(dtype=acc_dtype).transpose(-1, -2)
    tr = tau_re.to(dtype=acc_dtype)
    ti = tau_im.to(dtype=acc_dtype)
    n_items, d_h, k_steps = vr.shape

    # G = V^H @ V -> (N, k, k)
    vh_r = vr.transpose(-1, -2)
    vh_i = -vi.transpose(-1, -2)
    g_re = torch.matmul(vh_r, vr) - torch.matmul(vh_i, vi)
    g_im = torch.matmul(vh_r, vi) + torch.matmul(vh_i, vr)

    t_cols_re: list[Tensor] = []
    t_cols_im: list[Tensor] = []
    zero_col = vr.new_zeros((n_items, k_steps))
    for j in range(k_steps):
        row_r = zero_col.clone()
        row_i = zero_col.clone()
        row_r[:, j] = tr[:, j]
        row_i[:, j] = ti[:, j]
        if j > 0:
            prev_t_r = torch.stack(t_cols_re, dim=1)
            prev_t_i = torch.stack(t_cols_im, dim=1)
            gv_r = g_re[:, j, :j].unsqueeze(-1)
            gv_i = g_im[:, j, :j].unsqueeze(-1)
            prod_r = (gv_r * prev_t_r[:, :, :j] - gv_i * prev_t_i[:, :, :j]).sum(dim=1)
            prod_i = (gv_r * prev_t_i[:, :, :j] + gv_i * prev_t_r[:, :, :j]).sum(dim=1)
            tjr = tr[:, j].unsqueeze(-1)
            tji = ti[:, j].unsqueeze(-1)
            row_r[:, :j] = tjr * prod_r - tji * prod_i
            row_i[:, :j] = tjr * prod_i + tji * prod_r
        t_cols_re.append(row_r)
        t_cols_im.append(row_i)

    t_mat_re = torch.stack(t_cols_re, dim=1)
    t_mat_im = torch.stack(t_cols_im, dim=1)

    pr = psi_re.to(dtype=acc_dtype)
    pi = psi_im.to(dtype=acc_dtype)
    # V^H @ Psi -> (N, k, r)
    vhp_re = torch.matmul(vh_r, pr) - torch.matmul(vh_i, pi)
    vhp_im = torch.matmul(vh_r, pi) + torch.matmul(vh_i, pr)
    # T @ (V^H @ Psi) -> (N, k, r)
    tvhp_re = torch.matmul(t_mat_re, vhp_re) - torch.matmul(t_mat_im, vhp_im)
    tvhp_im = torch.matmul(t_mat_re, vhp_im) + torch.matmul(t_mat_im, vhp_re)
    # Psi + V @ (T V^H Psi) -> (N, d_h, r)
    out_re = pr + (torch.matmul(vr, tvhp_re) - torch.matmul(vi, tvhp_im))
    out_im = pi + (torch.matmul(vr, tvhp_im) + torch.matmul(vi, tvhp_re))
    return out_re.to(dtype=psi_re.dtype), out_im.to(dtype=psi_im.dtype)


class Axis2HouseholderEntangler(nn.Module):
    """Causal Born-top-`k` sequential rank-1 Householder phase entangler (`Wave 91` / `EXPERIMENT_PLAN_112.md`)."""

    def __init__(self, cfg: Axis2HouseholderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_heads = int(cfg.num_heads)
        self.head_dim = int(cfg.head_dim)
        self.top_k = int(cfg.top_k)
        self.boson_power = int(cfg.boson_power)
        self.query_chunk_size = max(1, int(cfg.query_chunk_size))
        self.gate_mode = cfg.gate_mode
        self.eps_vac = float(cfg.eps_vac)

        if self.gate_mode not in ("trig", "cayley"):
            raise ValueError(f"Unsupported gate_mode: {self.gate_mode!r}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")

        self.theta_head = nn.Parameter(
            torch.full((self.num_heads, self.top_k), DEFAULT_AXIS2_INIT_THETA, dtype=torch.float32)
        )

    @torch.no_grad()
    def _chunked_causal_topk(
        self,
        q_re: Tensor,
        q_im: Tensor,
        k_re: Tensor,
        k_im: Tensor,
        doc_ids: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Search causal `<BOS>`-isolated Born top-`k` indices in query chunks without `(B, H, T, T)` allocs."""
        bsz, n_heads, seq_t, _ = q_re.shape
        k_eff = min(self.top_k, seq_t)
        q_chunk = self.query_chunk_size
        idx_chunks: list[Tensor] = []
        valid_chunks: list[Tensor] = []

        t_pos_all = torch.arange(seq_t, device=q_re.device, dtype=torch.long)
        for t0 in range(0, seq_t, q_chunk):
            t1 = min(seq_t, t0 + q_chunk)
            qr_c = q_re[:, :, t0:t1, :]
            qi_c = q_im[:, :, t0:t1, :]
            kr_t = k_re[:, :, :t1, :].transpose(-1, -2)
            ki_t = k_im[:, :, :t1, :].transpose(-1, -2)

            # <q_t | k_s>_C = (qr kr^T + qi ki^T) + i (qr ki^T - qi kr^T)
            c_re = torch.matmul(qr_c, kr_t) + torch.matmul(qi_c, ki_t)
            c_im = torch.matmul(qr_c, ki_t) - torch.matmul(qi_c, kr_t)
            mag_sq = c_re.float().square() + c_im.float().square()
            s_raw = mag_sq.square() if self.boson_power == 2 else (mag_sq if self.boson_power == 1 else mag_sq ** self.boson_power)

            t_q = t_pos_all[t0:t1].view(1, 1, t1 - t0, 1)
            s_k = t_pos_all[:t1].view(1, 1, 1, t1)
            valid_mask = s_k < t_q
            if doc_ids is not None:
                same_doc = doc_ids[:, None, t0:t1, None] == doc_ids[:, None, None, :t1]
                valid_mask = valid_mask & same_doc

            scores = torch.where(valid_mask, s_raw, s_raw.new_full((), -1.0))
            k_chunk = min(k_eff, t1)
            top_vals, top_idx = torch.topk(scores, k=k_chunk, dim=-1, largest=True, sorted=False)
            valid_k = top_vals >= 0.0
            sort_key = torch.where(valid_k, top_idx, top_idx.new_full((), seq_t))
            sorted_idx, perm = torch.sort(sort_key, dim=-1, descending=False)
            sorted_valid = torch.gather(valid_k, dim=-1, index=perm)
            chunk_idx = torch.where(sorted_valid, sorted_idx, torch.zeros_like(sorted_idx))
            if k_chunk < k_eff:
                pad_len = k_eff - k_chunk
                chunk_idx = torch.cat(
                    [chunk_idx, chunk_idx.new_zeros((*chunk_idx.shape[:-1], pad_len))],
                    dim=-1,
                )
                sorted_valid = torch.cat(
                    [sorted_valid, sorted_valid.new_zeros((*sorted_valid.shape[:-1], pad_len))],
                    dim=-1,
                )
            idx_chunks.append(chunk_idx)
            valid_chunks.append(sorted_valid)

        return torch.cat(idx_chunks, dim=2), torch.cat(valid_chunks, dim=2)

    def _compute_tau_gates(
        self,
        s_topk: Tensor,
        valid_topk: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute smooth `exp`/`sigmoid`/`relu`-free phase factors `(tau_re, tau_im)` of shape `(B, H, T, k)`."""
        k_eff = s_topk.size(-1)
        s_masked = torch.where(valid_topk, s_topk, torch.zeros_like(s_topk))
        denom = s_masked.sum(dim=-1, keepdim=True) + self.eps_vac
        w_tilde = s_masked / denom
        theta_h = self.theta_head[:, :k_eff].view(1, self.num_heads, 1, k_eff)
        angles = w_tilde * theta_h
        if self.gate_mode == "trig":
            tau_re = torch.cos(angles) - 1.0
            tau_im = -torch.sin(angles)
            return tau_re, tau_im
        a_sq = angles * angles
        cayley_denom = 1.0 + a_sq
        tau_re = (-2.0 * a_sq) / cayley_denom
        tau_im = (-2.0 * angles) / cayley_denom
        return tau_re, tau_im

    def forward(
        self,
        psi_re: Tensor,
        psi_im: Tensor,
        q_re: Tensor,
        q_im: Tensor,
        k_re: Tensor,
        k_im: Tensor,
        doc_ids: Tensor | None = None,
        reverse_order: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Apply `<BOS>`-isolated causal Born-top-`k` sequential Householder phase gates (`<= 8` args)."""
        is_4d = psi_re.ndim == 4
        if is_4d:
            psi_in_re = psi_re.unsqueeze(-1)
            psi_in_im = psi_im.unsqueeze(-1)
        else:
            psi_in_re = psi_re
            psi_in_im = psi_im

        bsz, n_heads, seq_t, d_h, r_env = psi_in_re.shape
        if seq_t <= 1:
            return psi_re, psi_im

        qn_re, qn_im = _safe_l2_normalize(q_re, q_im)
        kn_re, kn_im = _safe_l2_normalize(k_re, k_im)

        top_idx, valid_topk = self._chunked_causal_topk(qn_re, qn_im, kn_re, kn_im, doc_ids)
        k_eff = top_idx.size(-1)

        # Gather unit context kets Phi: (B, H, T, k_eff, d_h)
        gather_idx = top_idx.unsqueeze(-1).expand(bsz, n_heads, seq_t, k_eff, d_h)
        k_exp_re = kn_re.unsqueeze(3).expand(bsz, n_heads, seq_t, k_eff, d_h)
        k_exp_im = kn_im.unsqueeze(3).expand(bsz, n_heads, seq_t, k_eff, d_h)
        phi_re = torch.gather(k_exp_re, dim=2, index=gather_idx)
        phi_im = torch.gather(k_exp_im, dim=2, index=gather_idx)

        # Differentiable Born similarity S_{t, s_j} on only the k_eff gathered pairs (O(B H T k d_h))
        acc_dtype = torch.float64 if q_re.dtype == torch.float64 else torch.float32
        qr_f = qn_re.to(dtype=acc_dtype).unsqueeze(3)
        qi_f = qn_im.to(dtype=acc_dtype).unsqueeze(3)
        pr_f = phi_re.to(dtype=acc_dtype)
        pi_f = phi_im.to(dtype=acc_dtype)
        c_re = (qr_f * pr_f + qi_f * pi_f).sum(dim=-1)
        c_im = (qr_f * pi_f - qi_f * pr_f).sum(dim=-1)
        mag_sq = c_re * c_re + c_im * c_im
        s_topk = mag_sq * mag_sq if self.boson_power == 2 else (mag_sq if self.boson_power == 1 else mag_sq ** self.boson_power)

        tau_re, tau_im = self._compute_tau_gates(s_topk, valid_topk)
        if reverse_order:
            phi_re = torch.flip(phi_re, dims=(3,))
            phi_im = torch.flip(phi_im, dims=(3,))
            tau_re = torch.flip(tau_re, dims=(3,))
            tau_im = torch.flip(tau_im, dims=(3,))

        n_items = bsz * n_heads * seq_t
        out_re, out_im = _SequentialHouseholderAdjointFn.apply(
            psi_in_re.reshape(n_items, d_h, r_env),
            psi_in_im.reshape(n_items, d_h, r_env),
            phi_re.reshape(n_items, k_eff, d_h),
            phi_im.reshape(n_items, k_eff, d_h),
            tau_re.reshape(n_items, k_eff),
            tau_im.reshape(n_items, k_eff),
        )
        out_re = out_re.reshape(bsz, n_heads, seq_t, d_h, r_env)
        out_im = out_im.reshape(bsz, n_heads, seq_t, d_h, r_env)
        if is_4d:
            return out_re.squeeze(-1), out_im.squeeze(-1)
        return out_re, out_im
