"""Two-Stage Exact Hierarchical `A2+S2` Pure-Quantum Readout for Option 2.6.

When to Use This Building Block:
- Use `Option26A2S2Readout` (`frontend in ("r1_ket", "bach_hermitian", "r1_tied")`) for
  Wave 114-speed (`~5.5x` FLOP cut) exact chain-rule next-token NLL on `V = 50,257`
  (`8,192` head tokens + `32` clusters x `1,344` tail slots) with pure-PyTorch zero-data-peek
  static GPT-2 token-ID partitioning (`build_static_a2s2_tables`).
- `r1_ket` (Approach 3a): `r -> 1` learned complex ket compressor into untied `A2+S2`.
- `bach_hermitian` (Approach 3b): `U(r)`-invariant `1024`-dim traceless block-density feature
  into untied `A2+S2` (preserves `L5 EffRank > 1.5` while matching Wave 114 readout speed).
- `r1_tied` (Approach 3c): `r -> 1` ket into tied `A2+S2` backed directly by `embed.psi_{re,im}`
  (only `32` learned cluster centroids, zero extra 50k vocab matrix).

Why It Was Built & Compliance Provenance (`Option 2.6 Readout Systems` / Rules 1-9 / Gate G4):
- Composes frozen `W110ChunkedS2HomodyneCE` and `batched_stage2_clusters_s2_ce_torch` from
  `wave110_cuda_primitives` with zero forbidden ops (`exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`/`complex64`).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
from torch import Tensor, nn

from ..kernels.option26_readout_triton import OP26_RO_VALID_VOCAB, fast_pack_vocab_padded_bf16
from .option25_purified_highway import init_real_ortho_2d
from .option26_readout import OPTION26_BACH_VOCAB_INIT_STD
from .wave110_cuda_primitives import (
    W110_CUDA_BETA_FLOOR_FRAC,
    W110_CUDA_BETA_MAX,
    W110_CUDA_BETA_SLOPE,
    W110_CUDA_HOMODYNE_FLOOR,
    W110_CUDA_HOMODYNE_NEG_CUTOFF,
    W110_CUDA_HOMODYNE_RAMP_EPS,
    W110_CUDA_HOMODYNE_UP_SWITCH,
    W110_CUDA_NORM_EPS,
    W110_CUDA_SAFE_DIV_FLOOR,
    W110_CUDA_SINGLE_FOCK_SCALE,
    W110ChunkedS2HomodyneCE,
    batched_stage2_clusters_s2_ce_torch,
    compute_capped_beta_eff_torch,
    positive_povm_weights_torch,
    rational_sigmoid_01_torch,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
OP26_A2_SLICE_TOKENS: int = 2048
OP26_A2_COINC_INIT_RAW: float = 0.25
OP26_A2_COINC_MAX: float = 12.0
OP26_A2_COINC_FINE_MAX: float = 24.0
OP26_A2_HEAD_VOCAB: int = 8192
OP26_A2_NUM_CLUSTERS: int = 32
OP26_A2_CLUSTER_CAP: int = 1344
OP26_A2_BUCKET_CAP: int = 512
OP26_A2_VAC_DIM: int = 4
OP26_A2_LO_DETUNE_MAX: float = 12.0
OP26_A2_BETA_FINE_MIN: float = 0.25
OP26_A2_BETA_FINE_MAX: float = 2.00

A2S2Frontend = Literal["r1_ket", "bach_hermitian", "r1_tied"]


def build_static_a2s2_tables(
    vocab_size: int = OP26_RO_VALID_VOCAB,
    head_vocab: int = OP26_A2_HEAD_VOCAB,
    num_clusters: int = OP26_A2_NUM_CLUSTERS,
    cluster_cap: int = OP26_A2_CLUSTER_CAP,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build zero-data-peek static GPT-2 ID `A2+S2` cluster/slot tables on CPU (`0` data reads)."""
    v_tot, v_head, k_cl, c_cap = int(vocab_size), int(head_vocab), int(num_clusters), int(cluster_cap)
    n_tail = max(0, v_tot - v_head)
    if n_tail > k_cl * c_cap:
        raise ValueError(f"Tail size {n_tail} exceeds num_clusters*cluster_cap={k_cl * c_cap}")
    tok_cluster = torch.full((v_tot,), k_cl, dtype=torch.int32)
    tok_slot = torch.zeros((v_tot,), dtype=torch.int32)
    slot_mask = torch.zeros((k_cl, c_cap), dtype=torch.float32)
    slot_to_tok = torch.zeros((k_cl, c_cap), dtype=torch.long)
    base_sz = n_tail // k_cl
    rem = n_tail % k_cl
    cursor = v_head
    for c in range(k_cl):
        cnt = base_sz + (1 if c < rem else 0)
        for s in range(cnt):
            tok_cluster[cursor] = c
            tok_slot[cursor] = s
            slot_mask[c, s] = 1.0
            slot_to_tok[c, s] = cursor
            cursor += 1
    return tok_cluster, tok_slot, slot_mask, slot_to_tok


def _s2_eval_probs_fp32(
    r_raw: Tensor, w_pos: Tensor, s_row: Tensor, d_row: Tensor, gamma_c: Tensor, mask: Tensor | None = None
) -> Tensor:
    fl = W110_CUDA_SAFE_DIV_FLOOR
    r_eff = r_raw + gamma_c * (r_raw * r_raw * r_raw)
    u = 1.0 + W110_CUDA_SINGLE_FOCK_SCALE * (s_row.unsqueeze(-1) * r_eff - d_row.unsqueeze(-1))
    u2_e = u * u + W110_CUDA_HOMODYNE_RAMP_EPS
    inv_rad = torch.rsqrt(u2_e)
    up = torch.where(u >= W110_CUDA_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * inv_rad), u.new_zeros(()))
    if mask is not None:
        up = torch.where(mask > 0.0, up, up.new_zeros(()))
    up_max = up.amax(dim=-1)
    inv_u = 1.0 / torch.where(up_max > W110_CUDA_HOMODYNE_UP_SWITCH, up_max, up_max.new_ones(()))
    u_s = up * inv_u.unsqueeze(-1)
    u2 = u_s * u_s
    u4 = u2 * u2
    phi_s = u4 * u4
    iu2 = inv_u * inv_u
    iu4 = iu2 * iu2
    iu8 = iu4 * iu4
    if mask is not None:
        valid_c = mask > 0.0
        n_v = torch.maximum(mask.sum(dim=-1, keepdim=True), mask.new_ones(()))
        unnorm = torch.where(valid_c, w_pos * phi_s + W110_CUDA_HOMODYNE_FLOOR * iu8.unsqueeze(-1), phi_s.new_zeros(()))
        z_t = unnorm.sum(dim=-1, keepdim=True)
        return unnorm / torch.maximum(z_t, n_v * fl)
    unnorm = w_pos.unsqueeze(0) * phi_s + W110_CUDA_HOMODYNE_FLOOR * iu8.unsqueeze(-1)
    z_t = unnorm.sum(dim=-1, keepdim=True)
    return unnorm / torch.maximum(z_t, z_t.new_full((), fl))


def _a2_root_slice_eval_eager(
    z_s: Tensor,
    w_root_t: Tensor,
    w_root_pos: Tensor,
    s_s: Tensor,
    d_s: Tensor,
    gamma_c: Tensor,
    y_root_s: Tensor,
    v_head: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    r_root = torch.mm(z_s, w_root_t).float()
    p_root = _s2_eval_probs_fp32(r_root, w_root_pos, s_s, d_s, gamma_c)
    safe_yr = torch.where(y_root_s >= 0, y_root_s, y_root_s.new_zeros(()))
    p_yr = p_root.gather(dim=-1, index=safe_yr.unsqueeze(-1)).squeeze(-1)
    p_head, p_cl = p_root[:, :v_head], p_root[:, v_head:]
    best_h_p, best_h_tok = p_head.max(dim=-1)
    best_c_p, best_c = p_cl.max(dim=-1)
    return p_yr, best_h_p, best_h_tok, best_c_p, best_c


_a2_root_slice_eval_compiled = torch.compile(_a2_root_slice_eval_eager, dynamic=False)


class Option26A2S2Readout(nn.Module):
    """Approaches 3a/3b/3c: Exact two-stage Wave 114 `A2+S2` readout (`~5.5x` FLOP cut)."""

    def __init__(
        self,
        frontend: A2S2Frontend = "r1_ket",
        d_model: int = 512,
        num_heads: int = 8,
        rank: int = 2,
        valid_vocab_size: int = OP26_RO_VALID_VOCAB,
        head_vocab: int = OP26_A2_HEAD_VOCAB,
        num_clusters: int = OP26_A2_NUM_CLUSTERS,
        cluster_cap: int = OP26_A2_CLUSTER_CAP,
    ) -> None:
        super().__init__()
        from .option26_fast_readouts import BeamToKetReadoutCompressor, Option26FastBachHermitianReadout

        self.frontend: A2S2Frontend = frontend
        self.d_model = int(d_model)
        self.d_ri = 2 * self.d_model
        self.valid_vocab_size = int(valid_vocab_size)
        self.head_vocab = int(head_vocab)
        self.num_clusters = int(num_clusters)
        self.cluster_cap = int(cluster_cap)
        self.tail_dim = self.d_ri if frontend == "r1_tied" else self.d_model
        self.v_root = self.head_vocab + self.num_clusters
        dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        if frontend in ("r1_ket", "r1_tied"):
            self.compressor: nn.Module | None = BeamToKetReadoutCompressor(
                d_model=d_model, num_heads=num_heads, rank=rank
            )
            self.bach_fe: nn.Module | None = None
        else:
            self.compressor = None
            fe = Option26FastBachHermitianReadout(d_model=d_model, valid_vocab_size=valid_vocab_size, proj_dim=self.d_ri)
            fe.w_vocab = nn.Parameter(torch.empty(0, dtype=dt), requires_grad=False)
            fe.alpha_raw = nn.Parameter(torch.empty(0, dtype=torch.float32), requires_grad=False)
            fe.povm_theta = nn.Parameter(torch.empty(0, dtype=torch.float32), requires_grad=False)
            self.bach_fe = fe

        self.b_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.lo_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.lo_bias_fine = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.beta_fine_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.coinc_raw = nn.Parameter(torch.tensor(OP26_A2_COINC_INIT_RAW, dtype=torch.float32))
        self.coinc_fine_raw = nn.Parameter(torch.tensor(OP26_A2_COINC_INIT_RAW, dtype=torch.float32))
        self.vac_proj = nn.Linear(self.d_ri, OP26_A2_VAC_DIM, bias=False, dtype=dt)
        self.lo_proj = nn.Linear(self.d_ri, 1, bias=False, dtype=dt)
        nn.init.zeros_(self.vac_proj.weight)
        nn.init.zeros_(self.lo_proj.weight)

        tok_cl, tok_sl, sl_mask, sl_to_tok = build_static_a2s2_tables(
            self.valid_vocab_size, self.head_vocab, self.num_clusters, self.cluster_cap
        )
        # Zero-data-peek uniform cluster-mass prior: P(tail_tok) = P(head_tok) = 1/V at Step 0.
        theta_root_init = torch.zeros((self.v_root,), dtype=torch.float32)
        base_w = 0.25 + 1.0e-4
        cl_counts = torch.maximum(sl_mask.sum(dim=-1), sl_mask.new_ones(()))
        hp_cl = torch.sqrt(cl_counts * base_w)
        theta_root_init[self.head_vocab :] = hp_cl - 0.25 / hp_cl
        self.povm_theta_root = nn.Parameter(theta_root_init)
        self.povm_theta_fine = nn.Parameter(torch.zeros((self.num_clusters, self.cluster_cap), dtype=torch.float32))

        if frontend == "r1_tied":
            wc = torch.randn((self.num_clusters, self.d_ri), dtype=torch.float32)
            wc = (wc * torch.rsqrt((wc * wc).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt)
            self.w_clusters: nn.Parameter | None = nn.Parameter(wc)
            self.register_parameter("w_root", None)
            self.register_parameter("p_tail", None)
            self.register_parameter("w_fine", None)
        else:
            self.register_parameter("w_clusters", None)
            wr = torch.randn((self.v_root, self.d_ri), dtype=torch.float32)
            wr = (wr * torch.rsqrt((wr * wr).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt)
            self.w_root: nn.Parameter | None = nn.Parameter(wr)
            self.p_tail: nn.Parameter | None = nn.Parameter(init_real_ortho_2d(self.d_ri, self.tail_dim, dt, gain=1.0))
            wf = torch.randn((self.num_clusters, self.cluster_cap, self.tail_dim), dtype=torch.float32)
            wf = (wf * torch.rsqrt((wf * wf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt)
            self.w_fine: nn.Parameter | None = nn.Parameter(wf)

        self.register_buffer("aux_tok_cluster", tok_cl)
        self.register_buffer("aux_tok_slot", tok_sl)
        self.register_buffer("aux_slot_mask", sl_mask)
        self.register_buffer("aux_slot_to_tok", sl_to_tok)
        self._eval_ro_cache: dict[str, Tensor | None] | None = None

    def _extract_unit_features(self, x_beam: Tensor) -> Tensor:
        if self.compressor is not None:
            return self.compressor(x_beam)
        assert self.bach_fe is not None
        h = self.bach_fe.compute_features(x_beam).float()  # type: ignore[operator]
        return (h * torch.rsqrt((h * h).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dtype=x_beam.dtype)

    def _prepare_weights(self, work_dt: torch.dtype, embed: Any = None) -> dict[str, Any]:
        slot_mask = self.aux_slot_mask.float()
        if self.frontend == "r1_tied":
            assert embed is not None and self.w_clusters is not None
            w_all = fast_pack_vocab_padded_bf16(
                embed.psi_re, embed.psi_im, self.valid_vocab_size, self.valid_vocab_size, target_dtype=work_dt
            )
            wc_f = self.w_clusters.float()
            wc_eff = (wc_f * torch.rsqrt((wc_f * wc_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(work_dt)
            w_root_eff = torch.cat((w_all[: self.head_vocab], wc_eff), dim=0)
            w_fine_eff = w_all[self.aux_slot_to_tok] * slot_mask.to(work_dt).unsqueeze(-1)
            p_tail_t = None
        else:
            assert self.w_root is not None and self.w_fine is not None and self.p_tail is not None
            wr_f, wf_f = self.w_root.float(), self.w_fine.float()
            w_root_eff = (wr_f * torch.rsqrt((wr_f * wr_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(work_dt)
            w_fine_eff = (
                wf_f * torch.rsqrt((wf_f * wf_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS) * slot_mask.unsqueeze(-1)
            ).to(work_dt)
            p_tail_t = self.p_tail.to(work_dt)

        w_root_pos = positive_povm_weights_torch(
            self.povm_theta_root, torch.ones((self.v_root,), device=w_root_eff.device, dtype=torch.float32)
        )
        w_fine_pos = positive_povm_weights_torch(self.povm_theta_fine, slot_mask)
        beta_eff = compute_capped_beta_eff_torch(
            self.b_raw, self.d_ri, W110_CUDA_BETA_FLOOR_FRAC, W110_CUDA_BETA_SLOPE, W110_CUDA_BETA_MAX
        )
        bf_rat = OP26_A2_BETA_FINE_MIN + (OP26_A2_BETA_FINE_MAX - OP26_A2_BETA_FINE_MIN) * rational_sigmoid_01_torch(
            self.beta_fine_raw
        )
        g_r, g_f = self.coinc_raw.float(), self.coinc_fine_raw.float()
        return {
            "w_root_eff": w_root_eff,
            "w_root_pos": w_root_pos,
            "p_tail": p_tail_t,
            "w_fine_eff": w_fine_eff,
            "w_fine_pos": w_fine_pos,
            "beta_eff": beta_eff,
            "beta_fine_ratio": bf_rat,
            "gamma_coinc": OP26_A2_COINC_MAX * ((g_r * g_r) / (1.0 + g_r * g_r)),
            "gamma_fine": OP26_A2_COINC_FINE_MAX * ((g_f * g_f) / (1.0 + g_f * g_f)),
        }

    def _compute_ctrl(self, z_flat: Tensor, beta_eff: Tensor) -> tuple[Tensor, Tensor]:
        zp = z_flat.to(self.vac_proj.weight.dtype)
        vac_amp = self.vac_proj(zp).float()
        row_scale = beta_eff * torch.rsqrt(1.0 + (vac_amp * vac_amp).sum(dim=-1))
        lo_raw = self.lo_proj(zp).float().squeeze(-1) + self.lo_bias.float()
        row_detune = OP26_A2_LO_DETUNE_MAX * (lo_raw * torch.rsqrt(1.0 + lo_raw * lo_raw))
        return row_scale, row_detune

    @torch.no_grad()
    def apply_quadrature_init(self) -> None:
        """Rotate `BeamToKetReadoutCompressor` initial phase by `pi/2` (`Re(<e_x, i*z>) = 0` at Step 0)."""
        if self.compressor is not None:
            self.compressor.h_ro_im.data.copy_(self.compressor.h_ro_re.data)
            self.compressor.h_ro_re.data.zero_()

    @torch.no_grad()
    def refresh_clusters_spherical_emeans(
        self, embed: Any, n_iters: int = 20, seed: int = 1337
    ) -> dict[str, float]:
        """Single mid-run balanced spherical e-means cluster refresh on tied tail embeddings (frozen afterward)."""
        if self.frontend != "r1_tied" or self.w_clusters is None:
            raise ValueError("refresh_clusters_spherical_emeans requires frontend='r1_tied'")
        dev = self.w_clusters.device
        v_head, v_tot, k_cl, c_cap = self.head_vocab, self.valid_vocab_size, self.num_clusters, self.cluster_cap
        n_tail = v_tot - v_head
        w_all = fast_pack_vocab_padded_bf16(embed.psi_re, embed.psi_im, v_tot, v_tot, target_dtype=torch.float32)
        w_tail = w_all[v_head:v_tot].float()
        w_tail = w_tail * torch.rsqrt((w_tail * w_tail).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)

        # Preserve learned per-token fine POVM weights losslessly across cluster reassignment.
        old_c = self.aux_tok_cluster[v_head:v_tot].to(torch.long)
        old_s = self.aux_tok_slot[v_head:v_tot].to(torch.long)
        old_fine_theta = self.povm_theta_fine.data[old_c, old_s].clone()

        gen = torch.Generator(device=dev).manual_seed(int(seed))
        perm = torch.randperm(n_tail, generator=gen, device=dev)
        centroids = w_tail[perm[:k_cl]].clone()
        for _ in range(int(n_iters)):
            sims = torch.mm(w_tail, centroids.t())
            assign = sims.argmax(dim=-1)
            counts = torch.bincount(assign, minlength=k_cl)
            new_c = torch.zeros_like(centroids)
            new_c.index_add_(0, assign, w_tail)
            # Dead-cluster revival by splitting largest cluster with small deterministic perturbation.
            big_c = int(counts.argmax().item())
            for c in range(k_cl):
                if int(counts[c].item()) < 32:
                    eps = 0.02 * torch.randn(self.d_ri, generator=gen, device=dev, dtype=torch.float32)
                    new_c[c] = centroids[big_c] + eps
            centroids = new_c * torch.rsqrt((new_c * new_c).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)

        # Capacity-balanced greedy placement (<= cluster_cap per cluster) ordered by descending margin.
        sims_fin = torch.mm(w_tail, centroids.t())
        top2 = torch.topk(sims_fin, k=2, dim=-1).values
        margins = top2[:, 0] - top2[:, 1]
        order_cpu = torch.argsort(margins, descending=True).cpu().tolist()
        pref_cpu = torch.argsort(sims_fin, dim=-1, descending=True).cpu().numpy()

        tok_cl = torch.full((v_tot,), k_cl, dtype=torch.int32)
        tok_sl = torch.zeros((v_tot,), dtype=torch.int32)
        sl_mask = torch.zeros((k_cl, c_cap), dtype=torch.float32)
        sl_to_tok = torch.zeros((k_cl, c_cap), dtype=torch.long)
        cl_fill = [0] * k_cl
        for idx_t in order_cpu:
            chosen = 0
            for cand in pref_cpu[idx_t]:
                c_i = int(cand)
                if cl_fill[c_i] < c_cap:
                    chosen = c_i
                    break
            slot_i = cl_fill[chosen]
            cl_fill[chosen] = slot_i + 1
            tok_id = v_head + idx_t
            tok_cl[tok_id] = chosen
            tok_sl[tok_id] = slot_i
            sl_mask[chosen, slot_i] = 1.0
            sl_to_tok[chosen, slot_i] = tok_id

        self.aux_tok_cluster.copy_(tok_cl.to(dev))
        self.aux_tok_slot.copy_(tok_sl.to(dev))
        self.aux_slot_mask.copy_(sl_mask.to(dev))
        self.aux_slot_to_tok.copy_(sl_to_tok.to(dev))

        new_c_idx = self.aux_tok_cluster[v_head:v_tot].to(torch.long)
        new_s_idx = self.aux_tok_slot[v_head:v_tot].to(torch.long)
        new_centroids = torch.zeros_like(centroids)
        new_centroids.index_add_(0, new_c_idx, w_tail)
        new_centroids = new_centroids * torch.rsqrt((new_centroids * new_centroids).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
        self.w_clusters.data.copy_(new_centroids.to(self.w_clusters.dtype))

        new_fine_theta = torch.zeros_like(self.povm_theta_fine.data)
        new_fine_theta[new_c_idx, new_s_idx] = old_fine_theta
        self.povm_theta_fine.data.copy_(new_fine_theta)

        # Preserve total tail root POVM mass proportional to new cluster counts.
        old_root_w = positive_povm_weights_torch(
            self.povm_theta_root.data[v_head:], torch.ones((k_cl,), device=dev, dtype=torch.float32)
        )
        per_tok_w = float(old_root_w.sum().item()) / float(max(1, n_tail))
        cl_cnt_t = torch.maximum(self.aux_slot_mask.sum(dim=-1), self.aux_slot_mask.new_ones(()))
        tgt_w = torch.maximum(cl_cnt_t * per_tok_w, cl_cnt_t.new_full((), 1.0e-5))
        hp_cl = torch.sqrt(tgt_w)
        self.povm_theta_root.data[v_head:].copy_(hp_cl - 0.25 / hp_cl)
        self.invalidate_eval_cache()
        mean_cos = float((w_tail * new_centroids[new_c_idx]).sum(dim=-1).mean().item())
        return {
            "mean_cosine_to_centroid": round(mean_cos, 5),
            "min_cluster_size": float(min(cl_fill)),
            "max_cluster_size": float(max(cl_fill)),
        }

    @torch.no_grad()
    def prepare_eval_cache(self, embed: Any = None) -> None:
        dt = torch.bfloat16 if self.b_raw.is_cuda else torch.float32
        self._eval_ro_cache = self._prepare_weights(dt, embed=embed)

    @torch.no_grad()
    def invalidate_eval_cache(self) -> None:
        self._eval_ro_cache = None

    def forward_loss(self, x_beam: Tensor, targets: Tensor, embed: Any = None) -> tuple[Tensor, dict[str, Tensor]]:
        z_flat = self._extract_unit_features(x_beam)
        work_dt = z_flat.dtype
        ro_h = self._prepare_weights(work_dt, embed=embed)
        s_root, d_root = self._compute_ctrl(z_flat, ro_h["beta_eff"])

        y_flat = targets.reshape(-1).to(torch.long)
        n_tok, v_valid, v_head, k_cl = int(z_flat.size(0)), self.valid_vocab_size, self.head_vocab, self.num_clusters
        valid_tok = (y_flat >= 0) & (y_flat < v_valid)
        y_safe = torch.where(valid_tok, y_flat, y_flat.new_zeros(()))
        is_tail = valid_tok & (y_flat >= v_head)
        cl_y = torch.where(is_tail, self.aux_tok_cluster[y_safe].to(torch.long), y_flat.new_full((), k_cl))
        sl_y = torch.where(is_tail, self.aux_tok_slot[y_safe].to(torch.long), y_flat.new_zeros(()))
        y_root = torch.where(valid_tok, torch.where(is_tail, v_head + cl_y, y_safe), y_flat.new_full((), -1))

        sd_flat = torch.stack((s_root, d_root), dim=0)
        loss_root = W110ChunkedS2HomodyneCE.apply(
            z_flat, ro_h["w_root_eff"], ro_h["w_root_pos"], sd_flat, ro_h["gamma_coinc"], y_root, OP26_A2_SLICE_TOKENS
        )

        if ro_h["p_tail"] is not None:
            z_proj = torch.matmul(z_flat, ro_h["p_tail"]).float()
            z_fine = (z_proj * torch.rsqrt((z_proj * z_proj).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(work_dt)
        else:
            z_fine = z_flat
        s_fine = s_root * ro_h["beta_fine_ratio"]
        d_fine = d_root + self.lo_bias_fine.float()

        b_cap = min(n_tok, max(OP26_A2_BUCKET_CAP, int(math.ceil(4.0 * float(n_tok) / float(max(1, k_cl))))))
        order = torch.argsort(cl_y)
        cl_sorted = cl_y[order]
        cl_ids = torch.arange(k_cl, device=z_flat.device, dtype=torch.long)
        starts = torch.searchsorted(cl_sorted, cl_ids, right=False)
        ends = torch.searchsorted(cl_sorted, cl_ids, right=True)
        counts = ends - starts
        bkt_ar = torch.arange(b_cap, device=z_flat.device, dtype=torch.long).unsqueeze(0)
        bkt_valid = bkt_ar < counts.unsqueeze(1)
        tok_idx = order[torch.minimum(starts.unsqueeze(1) + bkt_ar, cl_ids.new_full((), max(0, n_tok - 1)))]

        loss_tail_sum = batched_stage2_clusters_s2_ce_torch(
            z_fine[tok_idx],
            ro_h["w_fine_eff"],
            ro_h["w_fine_pos"],
            self.aux_slot_mask.float(),
            (s_fine[tok_idx], d_fine[tok_idx], ro_h["gamma_fine"]),
            sl_y[tok_idx],
            bkt_valid,
        )
        inv_denom = 1.0 / torch.maximum(valid_tok.float().sum(), s_root.new_ones(()))
        return loss_root + loss_tail_sum * inv_denom, {"readout_scale": ro_h["beta_eff"].detach()}

    @torch.no_grad()
    def evaluate_chunked_nll_and_top1(self, x_beam: Tensor, targets: Tensor, embed: Any = None) -> tuple[float, float, int]:
        """Evaluate exact proper NLL and Top-1 across all `V = 50,257` tokens (`A2+S2` chain rule)."""
        z_flat = self._extract_unit_features(x_beam)
        work_dt = z_flat.dtype
        ro_h = self._eval_ro_cache if self._eval_ro_cache is not None else self._prepare_weights(work_dt, embed=embed)
        s_root, d_root = self._compute_ctrl(z_flat, ro_h["beta_eff"])
        s_fine = s_root * ro_h["beta_fine_ratio"]
        d_fine = d_root + self.lo_bias_fine.float()
        if ro_h["p_tail"] is not None:
            z_proj = torch.matmul(z_flat, ro_h["p_tail"]).float()
            z_fine = (z_proj * torch.rsqrt((z_proj * z_proj).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(work_dt)
        else:
            z_fine = z_flat

        y_flat = targets.reshape(-1).to(torch.long)
        n_tok, v_valid, v_head, k_cl = int(z_flat.size(0)), self.valid_vocab_size, self.head_vocab, self.num_clusters
        valid = (y_flat >= 0) & (y_flat < v_valid)
        y_safe = torch.where(valid, y_flat, y_flat.new_zeros(()))
        is_tail = valid & (y_flat >= v_head)
        cl_y = torch.where(is_tail, self.aux_tok_cluster[y_safe].to(torch.long), y_flat.new_full((), k_cl))
        sl_y = torch.where(is_tail, self.aux_tok_slot[y_safe].to(torch.long), y_flat.new_zeros(()))
        y_root = torch.where(valid, torch.where(is_tail, v_head + cl_y, y_safe), y_flat.new_full((), -1))

        w_root_t = ro_h["w_root_eff"].t()
        use_c = bool(z_flat.is_cuda and torch._C._len_torch_dispatch_stack() == 0)
        p_yr_all = torch.empty((n_tok,), device=z_flat.device, dtype=torch.float32)
        best_h_p = torch.empty((n_tok,), device=z_flat.device, dtype=torch.float32)
        best_h_tok = torch.empty((n_tok,), device=z_flat.device, dtype=torch.long)
        best_c_p = torch.empty((n_tok,), device=z_flat.device, dtype=torch.float32)
        best_c = torch.empty((n_tok,), device=z_flat.device, dtype=torch.long)

        for s0 in range(0, n_tok, OP26_A2_SLICE_TOKENS):
            s1 = min(n_tok, s0 + OP26_A2_SLICE_TOKENS)
            fn = _a2_root_slice_eval_compiled if (use_c and (s1 - s0) == OP26_A2_SLICE_TOKENS) else _a2_root_slice_eval_eager
            p_yr_s, bhp_s, bht_s, bcp_s, bc_s = fn(
                z_flat[s0:s1], w_root_t, ro_h["w_root_pos"], s_root[s0:s1], d_root[s0:s1], ro_h["gamma_coinc"], y_root[s0:s1], v_head
            )
            p_yr_all[s0:s1] = p_yr_s
            best_h_p[s0:s1] = bhp_s
            best_h_tok[s0:s1] = bht_s
            best_c_p[s0:s1] = bcp_s
            best_c[s0:s1] = bc_s

        # Exact NLL: root log-prob + batched Stage-2 tail cluster log-prob (zero per-token w_fine copies).
        nll_root = torch.where(
            valid, -torch.log(torch.maximum(p_yr_all, p_yr_all.new_full((), W110_CUDA_SAFE_DIV_FLOOR))), 0.0
        ).sum()
        b_cap = min(n_tok, max(OP26_A2_BUCKET_CAP, int(math.ceil(4.0 * float(n_tok) / float(max(1, k_cl))))))
        order = torch.argsort(cl_y)
        cl_sorted = cl_y[order]
        cl_ids = torch.arange(k_cl, device=z_flat.device, dtype=torch.long)
        starts = torch.searchsorted(cl_sorted, cl_ids, right=False)
        ends = torch.searchsorted(cl_sorted, cl_ids, right=True)
        counts = ends - starts
        bkt_ar = torch.arange(b_cap, device=z_flat.device, dtype=torch.long).unsqueeze(0)
        bkt_valid = bkt_ar < counts.unsqueeze(1)
        tok_idx = order[torch.minimum(starts.unsqueeze(1) + bkt_ar, cl_ids.new_full((), max(0, n_tok - 1)))]
        nll_tail = batched_stage2_clusters_s2_ce_torch(
            z_fine[tok_idx],
            ro_h["w_fine_eff"],
            ro_h["w_fine_pos"],
            self.aux_slot_mask.float(),
            (s_fine[tok_idx], d_fine[tok_idx], ro_h["gamma_fine"]),
            sl_y[tok_idx],
            bkt_valid,
        )
        nll_tot = nll_root + nll_tail

        # Exact Top-1: cluster-grouped evaluation of candidate tail rows (each cluster matrix read <= 1x).
        pred_tok = best_h_tok.clone()
        need_tail = best_c_p > best_h_p
        cand_cl = torch.where(need_tail, best_c, best_c.new_full((), k_cl))
        c_order = torch.argsort(cand_cl)
        c_sorted = cand_cl[c_order]
        c_starts = torch.searchsorted(c_sorted, cl_ids, right=False)
        c_ends = torch.searchsorted(c_sorted, cl_ids, right=True)
        c_counts = c_ends - c_starts
        max_c = int(c_counts.max().item())
        if max_c > 0:
            w_f_t = ro_h["w_fine_eff"].transpose(-1, -2)
            for m0 in range(0, max_c, OP26_A2_BUCKET_CAP):
                m1 = min(max_c, m0 + OP26_A2_BUCKET_CAP)
                m_sz = m1 - m0
                t_ar = torch.arange(m0, m1, device=z_flat.device, dtype=torch.long).unsqueeze(0)
                t_valid = t_ar < c_counts.unsqueeze(1)
                t_idx = c_order[torch.minimum(c_starts.unsqueeze(1) + t_ar, cl_ids.new_full((), max(0, n_tok - 1)))]
                r_f = torch.bmm(z_fine[t_idx], w_f_t).float()
                p_f = _s2_eval_probs_fp32(
                    r_f.reshape(-1, self.cluster_cap),
                    ro_h["w_fine_pos"].unsqueeze(1).expand(k_cl, m_sz, self.cluster_cap).reshape(-1, self.cluster_cap),
                    s_fine[t_idx].reshape(-1),
                    d_fine[t_idx].reshape(-1),
                    ro_h["gamma_fine"],
                    mask=self.aux_slot_mask.unsqueeze(1).expand(k_cl, m_sz, self.cluster_cap).reshape(-1, self.cluster_cap),
                ).view(k_cl, m_sz, self.cluster_cap)
                p_sl_max, sl_best = p_f.max(dim=-1)
                p_tail_best = best_c_p[t_idx] * p_sl_max
                use_tail = t_valid & (p_tail_best > best_h_p[t_idx])
                tail_tok = self.aux_slot_to_tok.gather(dim=-1, index=sl_best)
                flat_m = use_tail.reshape(-1)
                pred_tok[t_idx.reshape(-1)[flat_m]] = tail_tok.reshape(-1)[flat_m]

        hits_tot = ((pred_tok == y_safe) & valid).sum(dtype=torch.int64)
        tok_tot = valid.sum(dtype=torch.int64)
        return float(nll_tot.item()), float(hits_tot.item()), int(tok_tot.item())


__all__ = [
    "A2S2Frontend",
    "OP26_A2_CLUSTER_CAP",
    "OP26_A2_HEAD_VOCAB",
    "OP26_A2_NUM_CLUSTERS",
    "Option26A2S2Readout",
    "build_static_a2s2_tables",
]
