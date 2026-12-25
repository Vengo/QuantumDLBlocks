r"""Speedrun Pass 15 Modules: `W145 T1` 3-Depth Full-Proj Engram & `W145 T3_B` Bounded Rational Born Sharpness `γ(h)`.

When to Use This Building Block:
- `SR-15a` (`sr15a_t1_engram3d_sharp`):
  - Full-`768d` 3-depth projected Engram (`W145 T1`, exact `9.000 GiB` BF16 iso-VRAM, uniform `6,291,456` rows/order):
    - `x0`: `bigram (256d)` -> per-token gate on `x0` -> `Canon-E0 (256d)` -> `W_e0 (256 -> 768)` -> add to `x0`.
    - `L2` (post-`L1`): `skip-bi (256d)` -> per-token gate on `rms_norm(h_L2)` -> `Canon-E2 (256d)` -> `W_e2 (256 -> 768)` -> `W139 N1` RMS-invariant fusion.
    - `L7` (post-`L7`, immediately before `flat_homodyne`, `0` KV-cache perturbation): `trigram (128d) + 4-gram (128d)`
      -> independent per-token gates on `rms_norm(h_L7)` -> `Canon-E7 (256d)` -> `W_e7 (256 -> 768)` -> `W139 N1` RMS-invariant fusion.
  - Per-token Bounded Rational Born Sharpness `γ(h) = 4.0 * rational_sigmoid_01(W_γ @ rms_norm(h) + b_γ)` (`W145 T3_B`):
    - Transforms unnormalized Born score `s2 -> s2 * (1 + γ(h) * s2 / (1 + s2))` identically in sampled (`K = 4,096`),
      full (`50,304`, fused Triton fwd/bwd), and eval paths (`0` extra GEMMs, `0` extra HBM, `100%` Gate-G4 pure).
- `SR-15b` (`sr15b_t1_sharp_canon_copy_m4`):
  - `SR-15a` + zero-FLOP `4H` copy upgrades (`Canon-Cq/Ck (256d)` + `Walsh-128 [m1, m2, m3, m4]`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from qdlblocks.kernels.option26_s2_flat_triton import (
    OP26_S2F_BWD_BLOCK_M,
    OP26_S2F_BWD_BLOCK_V,
    OP26_S2F_FWD_BLOCK_V,
    OP26_S2F_NUM_WARPS,
    Op26S2FlatParams,
    can_use_s2_flat_triton,
)
from qdlblocks.layers.atg_pass4_sparse import (
    SR4_SPARSE_LR_DEFAULT,
    SR4_SPARSE_PER_HIT_WD,
    SR6_SPARSE_NUM_ROWS_6M,
)
from qdlblocks.layers.atg_pass7_modules import SR7_SPARSE_GATE_LO, SR7_SPARSE_GATE_SPAN
from qdlblocks.layers.atg_pass9_modules import (
    AtgEngramL2FourOrderSparseTable,
    apply_rms_invariant_l2_fusion,
    compute_engram4_bos_isolated_sign_hashes,
)
from qdlblocks.layers.atg_pass11_modules import AtgCausalCanon4, _causal_canon4_eager
from qdlblocks.layers.option26_homodyne_plus import _S2FlatCEMeta
from qdlblocks.layers.wave110_cuda_primitives import (
    W110_CUDA_HOMODYNE_FLOOR,
    W110_CUDA_HOMODYNE_NEG_CUTOFF,
    W110_CUDA_HOMODYNE_RAMP_EPS,
    W110_CUDA_HOMODYNE_UP_SWITCH,
    W110_CUDA_NORM_EPS,
    W110_CUDA_SAFE_DIV_FLOOR,
    W110_CUDA_SINGLE_FOCK_SCALE,
    complex_rms_norm_torch,
    rational_sigmoid_01_torch,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON: bool = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
SR15_ARMS: tuple[str, ...] = ("sr15a_t1_engram3d_sharp", "sr15b_t1_sharp_canon_copy_m4")
SR15_ENGRAM3D_PROJ_IN_DIM: int = 256
SR15_ENGRAM3D_PROJ_STD: float = 1.0 / math.sqrt(float(SR15_ENGRAM3D_PROJ_IN_DIM))
SR15_SHARPNESS_MAX: float = 4.0
SR15_SHARPNESS_BIAS_INIT: float = -6.0
SR15_WALSH_A4_RAW_INIT: float = math.sqrt(128.0)


# ==============================================================================
# 1. `W145 T1` Full-`768d` 3-Depth Projected Engram (`x0` bi, `L2` skip, `L7` tri+4g)
# ==============================================================================
def causal_canon4_with_carry(
    mod: AtgCausalCanon4,
    h: Tensor,
    doc_ids: Tensor,
    carry_hd: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, tuple[Tensor, Tensor]]:
    """Run `<BOS>`-isolated `AtgCausalCanon4` with optional 3-token `(prev_h3, prev_doc3)` carry prefix."""
    bsz, seq_t, dim = h.shape
    if carry_hd is None:
        y = _causal_canon4_eager(h, doc_ids, mod.weight)
        h_all, d_all = h, doc_ids
    else:
        ph, pd = carry_hd
        p_len = int(ph.size(1))
        h_all = torch.cat((ph.to(dtype=h.dtype, device=h.device), h), dim=1)
        d_all = torch.cat((pd.to(dtype=doc_ids.dtype, device=doc_ids.device), doc_ids), dim=1)
        y = _causal_canon4_eager(h_all, d_all, mod.weight)[:, p_len:]
    n_keep = min(3, int(h_all.size(1)))
    if n_keep < 3:
        pad_h = h_all.new_zeros((bsz, 3 - n_keep, dim))
        pad_d = d_all.new_full((bsz, 3 - n_keep), -999)
        next_c = (torch.cat((pad_h, h_all[:, -n_keep:]), dim=1), torch.cat((pad_d, d_all[:, -n_keep:]), dim=1))
    else:
        next_c = (h_all[:, -3:].contiguous(), d_all[:, -3:].contiguous())
    return y, next_c


class AtgEngram3DepthFullProjSparseTable(AtgEngramL2FourOrderSparseTable):
    """`W145 T1` 3-Depth Full-`768d` Projected Engram (`x0`: bi, `L2`: skip, `L7`: tri+4g; exact `9.000 GiB` BF16)."""

    def __init__(
        self,
        d_real: int,
        num_rows: int | tuple[int, int, int, int] = SR6_SPARSE_NUM_ROWS_6M,
        sparse_lr: float = SR4_SPARSE_LR_DEFAULT,
        per_hit_wd: float = SR4_SPARSE_PER_HIT_WD,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__(
            d_real=d_real,
            num_rows=num_rows,
            sparse_lr=sparse_lr,
            per_hit_wd=per_hit_wd,
            dtype=dtype,
            rms_invariant_l2=True,
            use_canon_e=False,
            use_canon_e0=False,
        )
        d_bi, d_tri, d_4g, d_sk = self.dims
        self.d_e0 = d_bi
        self.d_e2 = d_sk
        self.d_e7 = d_tri + d_4g

        # Replace parent 2-output x0/L2 gates with 3-depth gates (`x0`: bi(1), `L2`: skip(1), `L7`: tri+4g(2)).
        self.gate_proj_x0 = nn.Linear(self.d_real, 1, bias=True, dtype=dtype)
        self.gate_proj_l2 = nn.Linear(self.d_real, 1, bias=True, dtype=dtype)
        self.gate_proj_l7 = nn.Linear(self.d_real, 2, bias=True, dtype=dtype)

        # Depthwise causal k=4 convs at all 3 injection sites (fp32 master params -> `"canon"` 1x 4.5e-4, 0 WD).
        self.canon_e0 = AtgCausalCanon4(self.d_e0)
        self.canon_e = AtgCausalCanon4(self.d_e2)
        self.canon_e7 = AtgCausalCanon4(self.d_e7)

        # Full-768d linear projections (`256 -> 768`), fp32 master weights cast to bf16 in fwd -> `"canon"` 1x 4.5e-4, 0 WD.
        self.engram_proj_e0 = nn.Linear(self.d_e0, self.d_real, bias=False, dtype=torch.float32)
        self.engram_proj_e2 = nn.Linear(self.d_e2, self.d_real, bias=False, dtype=torch.float32)
        self.engram_proj_e7 = nn.Linear(self.d_e7, self.d_real, bias=False, dtype=torch.float32)
        with torch.no_grad():
            for gp in (self.gate_proj_x0, self.gate_proj_l2, self.gate_proj_l7):
                gp.weight.zero_()
                gp.bias.zero_()
            for pr in (self.engram_proj_e0, self.engram_proj_e2, self.engram_proj_e7):
                nn.init.normal_(pr.weight, mean=0.0, std=1.0 / math.sqrt(float(pr.in_features)))

    @torch.no_grad()
    def reset_engram3d_projections(self, rng: Any) -> None:
        """Deterministic `N(0, 1/sqrt(d_in))` init for `W_e0 / W_e2 / W_e7` so Step-1 sparse grads flow cleanly."""
        for pr in (self.engram_proj_e0, self.engram_proj_e2, self.engram_proj_e7):
            std = 1.0 / math.sqrt(float(pr.in_features))
            w_np = (rng.standard_normal(pr.weight.shape) * std).astype("float32")
            pr.weight.copy_(torch.from_numpy(w_np).to(device=pr.weight.device, dtype=pr.weight.dtype))
        for gp in (self.gate_proj_x0, self.gate_proj_l2, self.gate_proj_l7):
            gp.weight.zero_()
            gp.bias.zero_()

    def _compute_single_scale(self, h_in: Tensor, proj: nn.Linear, lam: Tensor) -> tuple[Tensor, Tensor]:
        g_raw = F.linear(h_in.to(proj.weight.dtype), proj.weight).float() + proj.bias.float()
        g_tok = SR7_SPARSE_GATE_LO + SR7_SPARSE_GATE_SPAN * rational_sigmoid_01_torch(g_raw)
        return lam.float() * g_tok, g_tok.squeeze(-1)

    @torch.no_grad()
    def gather_four_orders_with_prefix(
        self,
        idx: Tensor,
        doc_ids: Tensor,
        prev_tok3: Tensor | None = None,
        prev_doc3: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Eval-only 4-order gather with exact 3-token `(prev_tok3, prev_doc3)` carry across chunks."""
        tbls = self._ensure_tables(idx.device)
        if prev_tok3 is not None and prev_doc3 is not None:
            p_len = int(prev_tok3.size(1))
            idx_ext = torch.cat((prev_tok3.to(device=idx.device, dtype=idx.dtype), idx), dim=1)
            doc_ext = torch.cat((prev_doc3.to(device=doc_ids.device, dtype=doc_ids.dtype), doc_ids), dim=1)
            ix0, s0, ix1, s1, ix2, s2, ix3, s3 = compute_engram4_bos_isolated_sign_hashes(
                idx_ext, doc_ext, self.case_lut, self.order_rows
            )
            ixs = (ix0[:, p_len:], ix1[:, p_len:], ix2[:, p_len:], ix3[:, p_len:])
            sgs = (s0[:, p_len:], s1[:, p_len:], s2[:, p_len:], s3[:, p_len:])
        else:
            ix0, s0, ix1, s1, ix2, s2, ix3, s3 = compute_engram4_bos_isolated_sign_hashes(
                idx, doc_ids, self.case_lut, self.order_rows
            )
            ixs, sgs = (ix0, ix1, ix2, ix3), (s0, s1, s2, s3)
        bsz, seq_t = idx.shape
        out_dt = self.gate_proj_x0.weight.dtype
        outs = [
            (t.index_select(0, ix.reshape(-1)).view(bsz, seq_t, d_k) * sg.to(t.dtype).unsqueeze(-1)).to(out_dt)
            for t, ix, sg, d_k in zip(tbls, ixs, sgs, self.dims)
        ]
        return outs[0], outs[1], outs[2], outs[3]

    def build_x0_engram3d(
        self,
        raw_bi: Tensor,
        x0_base: Tensor,
        doc_ids: Tensor,
        carry_e0: tuple[Tensor, Tensor] | None = None,
        return_carry: bool = False,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """`x0` injection: `bigram (256d)` -> gate(`x0`) -> `Canon-E0` -> `W_e0 (256 -> 768)`."""
        sc_bi, _ = self._compute_single_scale(x0_base, self.gate_proj_x0, self.in_lambda_bi)
        dt = raw_bi.dtype
        h_e0 = raw_bi * sc_bi.to(dt)
        if return_carry or carry_e0 is not None:
            h_e0, next_c = causal_canon4_with_carry(self.canon_e0, h_e0, doc_ids, carry_e0)
        else:
            h_e0 = self.canon_e0(h_e0, doc_ids)
            next_c = (h_e0.new_empty((0,)), doc_ids.new_empty((0,)))
        out = F.linear(h_e0, self.engram_proj_e0.weight.to(dt))
        return out, next_c

    def inject_l2_engram3d(
        self,
        x_l2: Tensor,
        raw_skip: Tensor,
        doc_ids: Tensor,
        carry_e2: tuple[Tensor, Tensor] | None = None,
        return_carry: bool = False,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """`L2` injection: `skip-bi (256d)` -> gate(`rms(h_L2)`) -> `Canon-E2` -> `W_e2 (256 -> 768)` -> `N1` RMS fusion."""
        h_ctx = complex_rms_norm_torch(x_l2)
        sc_sk, _ = self._compute_single_scale(h_ctx, self.gate_proj_l2, self.in_lambda_skip)
        dt = raw_skip.dtype
        h_e2 = raw_skip * sc_sk.to(dt)
        if return_carry or carry_e2 is not None:
            h_e2, next_c = causal_canon4_with_carry(self.canon_e, h_e2, doc_ids, carry_e2)
        else:
            h_e2 = self.canon_e(h_e2, doc_ids)
            next_c = (h_e2.new_empty((0,)), doc_ids.new_empty((0,)))
        sp_l2 = F.linear(h_e2, self.engram_proj_e2.weight.to(dt))
        return apply_rms_invariant_l2_fusion(x_l2, sp_l2), next_c

    def inject_l7_engram3d(
        self,
        x_l7: Tensor,
        raw_tri: Tensor,
        raw_4g: Tensor,
        doc_ids: Tensor,
        carry_e7: tuple[Tensor, Tensor] | None = None,
        return_carry: bool = False,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """`L7` injection: `tri (128d) + 4g (128d)` -> gate(`rms(h_L7)`) -> `Canon-E7` -> `W_e7 (256 -> 768)` -> `N1` RMS fusion."""
        h_ctx = complex_rms_norm_torch(x_l7)
        sc_tri, sc_4g, _ = self._compute_pair_scales(h_ctx, self.gate_proj_l7, self.in_lambda_tri, self.in_lambda_4g)
        dt = raw_tri.dtype
        h_e7 = torch.cat((raw_tri * sc_tri.to(dt), raw_4g * sc_4g.to(dt)), dim=-1)
        if return_carry or carry_e7 is not None:
            h_e7, next_c = causal_canon4_with_carry(self.canon_e7, h_e7, doc_ids, carry_e7)
        else:
            h_e7 = self.canon_e7(h_e7, doc_ids)
            next_c = (h_e7.new_empty((0,)), doc_ids.new_empty((0,)))
        sp_l7 = F.linear(h_e7, self.engram_proj_e7.weight.to(dt))
        return apply_rms_invariant_l2_fusion(x_l7, sp_l7), next_c

    @torch.no_grad()
    def inspect_stats(self, sample_rows: int = 65_536) -> dict[str, float]:
        tbls = self._ensure_tables(self.in_lambda_bi.device)
        tot_bytes = sum(float(t.numel() * t.element_size()) for t in tbls)
        out: dict[str, float] = {
            "num_rows_bi": float(self.order_rows[0]),
            "num_rows_tri": float(self.order_rows[1]),
            "num_rows_4g": float(self.order_rows[2]),
            "num_rows_skip": float(self.order_rows[3]),
            "table_gib": round(tot_bytes / float(1024 ** 3), 4),
            "engram_3depth_full_proj": 1.0,
            "in_lambda_bi": round(float(self.in_lambda_bi.item()), 5),
            "in_lambda_tri": round(float(self.in_lambda_tri.item()), 5),
            "in_lambda_4g": round(float(self.in_lambda_4g.item()), 5),
            "in_lambda_skip": round(float(self.in_lambda_skip.item()), 5),
            "gate_x0_bias_bi": round(float(self.gate_proj_x0.bias[0].item()), 5),
            "gate_l2_bias_skip": round(float(self.gate_proj_l2.bias[0].item()), 5),
            "gate_l7_bias_tri": round(float(self.gate_proj_l7.bias[0].item()), 5),
            "gate_l7_bias_4g": round(float(self.gate_proj_l7.bias[1].item()), 5),
            "w_e0_rms": round(float(self.engram_proj_e0.weight.float().pow(2).mean().sqrt().item()), 6),
            "w_e2_rms": round(float(self.engram_proj_e2.weight.float().pow(2).mean().sqrt().item()), 6),
            "w_e7_rms": round(float(self.engram_proj_e7.weight.float().pow(2).mean().sqrt().item()), 6),
            "last_step_nonzero_upd_frac": round(float(self._last_nonzero_upd_frac), 5),
        }
        max_abs = 0.0
        for nm, tbl, uq in zip(self.ORDER_NAMES, tbls, self._last_uniques):
            stride = max(1, int(tbl.size(0)) // max(1, int(sample_rows)))
            sub = tbl[::stride].float()
            rms = (sub * sub).mean(dim=-1).sqrt()
            nz = rms > 0.0
            max_abs = max(max_abs, float(sub.abs().max().item()))
            out[f"table_{nm}_rms_active"] = round(float(rms[nz].mean().item()) if nz.any() else 0.0, 6)
            out[f"touched_{nm}_frac"] = round(float(nz.float().mean().item()), 5)
            out[f"last_step_unique_{nm}"] = float(uq)
        out["table_max_abs"] = round(max_abs, 5)
        return out


# ==============================================================================
# 2. `W145 T3_B` Per-Token Bounded Rational Born Sharpness `γ(h)` (`0` Extra GEMMs)
# ==============================================================================
def _s2_ht_sampled_sharp_per_tok_eager(
    z_s: Tensor,
    w_sub: Tensor,
    sd_g: Tensor,
    gamma_c: Tensor,
    povm_sub: Tensor,
    ht_mult: Tensor,
    local_t: Tensor,
) -> tuple[Tensor, Tensor]:
    """Per-token Horvitz-Thompson `S2` (`u^8`) with Bounded Rational Sharpness `score = s2*(1 + γ(h)*s2/(1+s2))` (`7` args <= 8)."""
    fl = W110_CUDA_SAFE_DIV_FLOOR
    s_s, d_s, g_sh = sd_g[0], sd_g[1], sd_g[2]
    r_raw = torch.mm(z_s, w_sub.t()).float()
    r_eff = r_raw + gamma_c * (r_raw * r_raw * r_raw)
    u = 1.0 + W110_CUDA_SINGLE_FOCK_SCALE * (s_s.unsqueeze(-1) * r_eff - d_s.unsqueeze(-1))
    u2_e = u * u + W110_CUDA_HOMODYNE_RAMP_EPS
    up = torch.where(u >= W110_CUDA_HOMODYNE_NEG_CUTOFF, 0.5 * (u + u2_e * torch.rsqrt(u2_e)), u.new_zeros(()))
    up_max = up.amax(dim=-1)
    inv_u = 1.0 / torch.where(up_max > W110_CUDA_HOMODYNE_UP_SWITCH, up_max, up_max.new_ones(()))
    u_s = up * inv_u.unsqueeze(-1)
    u2 = u_s * u_s
    u4 = u2 * u2
    iu2 = inv_u * inv_u
    iu4 = iu2 * iu2
    iu8 = iu4 * iu4

    s2_s = povm_sub.unsqueeze(0) * (u4 * u4)
    q_s = s2_s / (iu8.unsqueeze(-1) + s2_s)
    score_s = s2_s * (1.0 + g_sh.unsqueeze(-1) * q_s)
    fl_ht_sum = ht_mult.sum() * W110_CUDA_HOMODYNE_FLOOR
    z_hat = torch.maximum((ht_mult.unsqueeze(0) * score_s).sum(dim=-1) + fl_ht_sum * iu8, u4.new_full((), fl))

    valid = local_t >= 0
    safe_l = torch.where(valid, local_t, local_t.new_zeros(()))
    row_i = torch.arange(z_s.size(0), device=z_s.device, dtype=torch.long)
    u_y = u[row_i, safe_l]
    rad_y = torch.sqrt(u_y * u_y + W110_CUDA_HOMODYNE_RAMP_EPS)
    up_y = torch.maximum(
        torch.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * W110_CUDA_HOMODYNE_RAMP_EPS / torch.maximum(rad_y + u_y.abs(), u_y.new_full((), fl))),
        u_y.new_full((), fl),
    )
    us_y = up_y * inv_u
    uy2 = us_y * us_y
    uy4 = uy2 * uy2
    s2_y = povm_sub[safe_l] * (uy4 * uy4)
    q_y = s2_y / (iu8 + s2_y)
    i_tgt = torch.maximum(s2_y * (1.0 + g_sh * q_y) + W110_CUDA_HOMODYNE_FLOOR * iu8, z_hat.new_full((), fl))
    nll = torch.where(valid, torch.log(z_hat) - torch.log(i_tgt), z_hat.new_zeros(()))
    p_det = torch.where(valid, torch.maximum(i_tgt / z_hat, z_hat.new_full((), 1.0e-30)), z_hat.new_ones(())).detach()
    return nll, p_det


_s2_ht_sampled_sharp_per_tok_compiled = torch.compile(_s2_ht_sampled_sharp_per_tok_eager, dynamic=False)


if HAS_TRITON:

    @triton.jit
    def _s2_u8_sharp_ce_fwd_kernel(
        score_ptr,
        povm_w_ptr,
        s_row_ptr,
        d_row_ptr,
        g_sh_ptr,
        gamma_ptr,
        target_ptr,
        z_sum_ptr,
        i_tgt_ptr,
        inv_u_ptr,
        stride_s_m,
        n_rows,
        v_valid,
        fock_scale: tl.constexpr,
        ramp_eps: tl.constexpr,
        neg_cutoff: tl.constexpr,
        up_switch: tl.constexpr,
        floor_val: tl.constexpr,
        safe_div: tl.constexpr,
        ignore_index: tl.constexpr,
        block_v: tl.constexpr,
    ) -> None:
        row = tl.program_id(0)
        if row >= n_rows:
            return
        s_val = tl.load(s_row_ptr + row).to(tl.float32)
        d_val = tl.load(d_row_ptr + row).to(tl.float32)
        g_sh = tl.load(g_sh_ptr + row).to(tl.float32)
        gamma = tl.load(gamma_ptr).to(tl.float32)
        tgt = tl.load(target_ptr + row).to(tl.int64)
        is_valid = (tgt != ignore_index) & (tgt >= 0) & (tgt < v_valid)
        safe_tgt = tl.where(is_valid, tgt, 0)

        row_base = score_ptr + row * stride_s_m
        m_run = 1.0
        z_acc = tl.zeros([block_v], dtype=tl.float32)
        i_tgt_val = 0.0

        for v0 in range(0, v_valid, block_v):
            offs = v0 + tl.arange(0, block_v)
            mask = offs < v_valid
            r_raw = tl.load(row_base + offs, mask=mask, other=0.0).to(tl.float32)
            r_eff = r_raw + gamma * r_raw * r_raw * r_raw
            u = 1.0 + fock_scale * (s_val * r_eff - d_val)
            rad = tl.sqrt(u * u + ramp_eps)
            up = tl.where(mask & (u >= neg_cutoff), 0.5 * (u + rad), 0.0)

            blk_max = tl.max(up, axis=0)
            m_new = tl.where(blk_max > up_switch, tl.maximum(m_run, blk_max), m_run)
            if m_new > m_run:
                rat = m_run / m_new
                r2 = rat * rat
                r4 = r2 * r2
                r8 = r4 * r4
                z_acc = z_acc * r8
                i_tgt_val = i_tgt_val * r8
                m_run = m_new

            inv_u = 1.0 / m_run
            u_s = up * inv_u
            u2 = u_s * u_s
            u4 = u2 * u2
            phi_s = u4 * u4
            iu2 = inv_u * inv_u
            iu4 = iu2 * iu2
            iu8 = iu4 * iu4
            w_p = tl.load(povm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            s2_s = w_p * phi_s
            q_s = s2_s / (iu8 + s2_s)
            intens = s2_s * (1.0 + g_sh * q_s) + floor_val * iu8
            z_acc += tl.where(mask, intens, 0.0)

            hit = mask & (offs == safe_tgt)
            up_y = tl.where(u >= 0.0, 0.5 * (u + rad), 0.5 * ramp_eps / tl.maximum(rad + tl.abs(u), safe_div))
            us_y = up_y * inv_u
            uy2 = us_y * us_y
            uy4 = uy2 * uy2
            s2_y = w_p * (uy4 * uy4)
            q_y = s2_y / (iu8 + s2_y)
            i_y = s2_y * (1.0 + g_sh * q_y) + floor_val * iu8
            i_tgt_val += tl.sum(tl.where(hit, i_y, 0.0), axis=0)

        tl.store(z_sum_ptr + row, tl.maximum(tl.sum(z_acc, axis=0), safe_div))
        tl.store(i_tgt_ptr + row, tl.maximum(i_tgt_val, safe_div))
        tl.store(inv_u_ptr + row, 1.0 / m_run)

    @triton.jit
    def _s2_u8_sharp_ce_bwd_kernel(
        score_ptr,
        povm_w_ptr,
        s_row_ptr,
        d_row_ptr,
        g_sh_ptr,
        gamma_ptr,
        target_ptr,
        z_sum_ptr,
        i_tgt_ptr,
        inv_u_ptr,
        grad_per_tok_ptr,
        d_score_ptr,
        d_s_row_ptr,
        d_d_row_ptr,
        d_g_sh_ptr,
        d_gamma_ptr,
        d_povm_ptr,
        stride_s_m,
        stride_ds_m,
        n_rows,
        v_valid,
        v_pad,
        fock_scale: tl.constexpr,
        ramp_eps: tl.constexpr,
        neg_cutoff: tl.constexpr,
        safe_div: tl.constexpr,
        ignore_index: tl.constexpr,
        block_m: tl.constexpr,
        block_v: tl.constexpr,
    ) -> None:
        pid_m = tl.program_id(0)
        pid_v = tl.program_id(1)
        offs_m = pid_m * block_m + tl.arange(0, block_m)
        offs_v = pid_v * block_v + tl.arange(0, block_v)
        mask_m = offs_m < n_rows
        mask_v_pad = offs_v < v_pad
        mask_v_val = offs_v < v_valid
        mask_2d_val = mask_m[:, None] & mask_v_val[None, :]
        mask_2d_pad = mask_m[:, None] & mask_v_pad[None, :]

        gamma = tl.load(gamma_ptr).to(tl.float32)
        g_tok = tl.load(grad_per_tok_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        s_val = tl.load(s_row_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        d_val = tl.load(d_row_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        g_sh = tl.load(g_sh_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        tgt = tl.load(target_ptr + offs_m, mask=mask_m, other=ignore_index).to(tl.int64)
        is_valid = mask_m & (tgt != ignore_index) & (tgt >= 0) & (tgt < v_valid)
        tok_w = tl.where(is_valid, g_tok, 0.0)
        z_sum = tl.load(z_sum_ptr + offs_m, mask=mask_m, other=1.0).to(tl.float32)
        i_tgt = tl.load(i_tgt_ptr + offs_m, mask=mask_m, other=1.0).to(tl.float32)
        inv_u = tl.load(inv_u_ptr + offs_m, mask=mask_m, other=1.0).to(tl.float32)
        w_p = tl.load(povm_w_ptr + offs_v, mask=mask_v_val, other=0.0).to(tl.float32)

        r_raw = tl.load(score_ptr + offs_m[:, None] * stride_s_m + offs_v[None, :], mask=mask_2d_val, other=0.0).to(tl.float32)
        r2 = r_raw * r_raw
        r3 = r2 * r_raw
        r_eff = r_raw + gamma * r3
        u = 1.0 + fock_scale * (s_val[:, None] * r_eff - d_val[:, None])
        rad = tl.sqrt(u * u + ramp_eps)
        inv_rad = 1.0 / rad

        is_tgt = is_valid[:, None] & (offs_v[None, :] == tgt[:, None])
        up_gen = tl.where(u >= neg_cutoff, 0.5 * (u + rad), 0.0)
        up_tgt = tl.where(u >= 0.0, 0.5 * (u + rad), 0.5 * ramp_eps / tl.maximum(rad + tl.abs(u), safe_div))
        up = tl.where(is_tgt, up_tgt, up_gen)
        u_s = up * inv_u[:, None]
        u2 = u_s * u_s
        u4 = u2 * u2
        phi_s = u4 * u4
        iu2 = inv_u * inv_u
        iu4 = iu2 * iu2
        iu8 = iu4 * iu4

        s2_s = w_p[None, :] * phi_s
        q_s = s2_s / (iu8[:, None] + s2_s)
        mult = 1.0 + g_sh[:, None] * q_s * (2.0 - q_s)

        d_score_s = tl.where(mask_2d_val, (tok_w / z_sum)[:, None] - tl.where(is_tgt, (tok_w / i_tgt)[:, None], 0.0), 0.0)
        tl.atomic_add(d_g_sh_ptr + offs_m, tl.sum(d_score_s * (s2_s * q_s), axis=1), mask=mask_m)

        di_phi = d_score_s * mult * phi_s
        tl.atomic_add(d_povm_ptr + offs_v, tl.sum(di_phi, axis=0), mask=mask_v_val)

        dz_v = di_phi * w_p[None, :] * (8.0 * fock_scale * inv_rad)
        tl.atomic_add(d_s_row_ptr + offs_m, tl.sum(dz_v * r_eff, axis=1), mask=mask_m)
        tl.atomic_add(d_d_row_ptr + offs_m, tl.sum(-dz_v, axis=1), mask=mask_m)
        dr_eff = dz_v * s_val[:, None]
        tl.atomic_add(d_gamma_ptr, tl.sum(dr_eff * r3))

        d_r_raw = tl.where(mask_2d_val, dr_eff * (1.0 + 3.0 * gamma * r2), 0.0)
        tl.store(d_score_ptr + offs_m[:, None] * stride_ds_m + offs_v[None, :], d_r_raw.to(d_score_ptr.dtype.element_ty), mask=mask_2d_pad)


def _fallback_s2_sharp_fwd(
    sc_s: Tensor,
    pw_f: Tensor,
    ctrl_s: tuple[Tensor, Tensor, Tensor, Tensor],
    targets_s: Tensor,
    params: Op26S2FlatParams,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-PyTorch FP32 reference forward for Bounded Rational Born Sharpness (CPU / `StrictQuantumDispatchMode`)."""
    s_s, d_s, g_sh, g_f = ctrl_s
    v_val = int(params.valid_vocab)
    r_raw = sc_s[:, :v_val].float()
    r_eff = r_raw + g_f * (r_raw * r_raw * r_raw)
    u = 1.0 + float(params.fock_scale) * (s_s.unsqueeze(-1) * r_eff - d_s.unsqueeze(-1))
    rad = torch.sqrt(u * u + float(params.ramp_eps))
    up = torch.where(u >= float(params.neg_cutoff), 0.5 * (u + rad), u.new_zeros(()))
    up_m = up.amax(dim=-1)
    inv_u = 1.0 / torch.where(up_m > float(params.up_switch), up_m, up_m.new_ones(()))
    u_s = up * inv_u.unsqueeze(-1)
    u2 = u_s * u_s
    u4 = u2 * u2
    iu2 = inv_u * inv_u
    iu4 = iu2 * iu2
    iu8 = iu4 * iu4
    s2_s = pw_f.unsqueeze(0) * (u4 * u4)
    q_s = s2_s / (iu8.unsqueeze(-1) + s2_s)
    z_sum = torch.maximum((s2_s * (1.0 + g_sh.unsqueeze(-1) * q_s)).sum(dim=-1) + float(v_val) * float(params.floor_val) * iu8, u4.new_full((), float(params.safe_div)))

    t_l = targets_s.to(torch.long)
    valid = (t_l != int(params.ignore_index)) & (t_l >= 0) & (t_l < v_val)
    safe_t = torch.where(valid, t_l, t_l.new_zeros(()))
    row_i = torch.arange(sc_s.size(0), device=sc_s.device, dtype=torch.long)
    u_y = u[row_i, safe_t]
    rad_y = torch.sqrt(u_y * u_y + float(params.ramp_eps))
    up_y = torch.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * float(params.ramp_eps) / torch.maximum(rad_y + u_y.abs(), u_y.new_full((), float(params.safe_div))))
    us_y = up_y * inv_u
    uy2 = us_y * us_y
    uy4 = uy2 * uy2
    s2_y = pw_f[safe_t] * (uy4 * uy4)
    q_y = s2_y / (iu8 + s2_y)
    i_tgt = torch.maximum(s2_y * (1.0 + g_sh * q_y) + float(params.floor_val) * iu8, z_sum.new_full((), float(params.safe_div)))
    return z_sum, i_tgt, inv_u


def _fallback_s2_sharp_bwd(
    sc_s: Tensor,
    pw_f: Tensor,
    ctrl_t: tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
    stats: tuple[Tensor, Tensor, Tensor, Tensor],
    params: Op26S2FlatParams,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Pure-PyTorch FP32 reference backward for Bounded Rational Born Sharpness (CPU / `StrictQuantumDispatchMode`)."""
    s_s, d_s, g_sh, g_f, targets_s = ctrl_t
    z_s, i_s, iu_s, g_tok = stats
    n_rows, v_pad = int(sc_s.size(0)), int(sc_s.size(1))
    v_val = int(params.valid_vocab)
    r_raw = sc_s[:, :v_val].float()
    r2 = r_raw * r_raw
    r3 = r2 * r_raw
    r_eff = r_raw + g_f * r3
    u = 1.0 + float(params.fock_scale) * (s_s.unsqueeze(-1) * r_eff - d_s.unsqueeze(-1))
    rad = torch.sqrt(u * u + float(params.ramp_eps))
    inv_rad = 1.0 / rad
    t_l = targets_s.to(torch.long)
    valid = (t_l != int(params.ignore_index)) & (t_l >= 0) & (t_l < v_val)
    tok_w = torch.where(valid, g_tok.float(), g_tok.new_zeros(()))
    offs_v = torch.arange(v_val, device=sc_s.device, dtype=torch.long)
    is_tgt = valid.unsqueeze(-1) & (offs_v.unsqueeze(0) == t_l.unsqueeze(-1))
    up_gen = torch.where(u >= float(params.neg_cutoff), 0.5 * (u + rad), u.new_zeros(()))
    up_tgt = torch.where(u >= 0.0, 0.5 * (u + rad), 0.5 * float(params.ramp_eps) / torch.maximum(rad + u.abs(), u.new_full((), float(params.safe_div))))
    up = torch.where(is_tgt, up_tgt, up_gen)
    u_s = up * iu_s.unsqueeze(-1)
    u2 = u_s * u_s
    u4 = u2 * u2
    phi_s = u4 * u4
    iu2 = iu_s * iu_s
    iu4 = iu2 * iu2
    iu8 = iu4 * iu4
    s2_s = pw_f.unsqueeze(0) * phi_s
    q_s = s2_s / (iu8.unsqueeze(-1) + s2_s)
    mult = 1.0 + g_sh.unsqueeze(-1) * q_s * (2.0 - q_s)
    d_score_s = (tok_w / z_s).unsqueeze(-1) - torch.where(is_tgt, (tok_w / i_s).unsqueeze(-1), z_s.new_zeros(()))
    d_g_sh = (d_score_s * (s2_s * q_s)).sum(dim=-1)
    di_phi = d_score_s * mult * phi_s
    d_pw = di_phi.sum(dim=0)
    dz_v = di_phi * pw_f.unsqueeze(0) * (8.0 * float(params.fock_scale) * inv_rad)
    d_s = (dz_v * r_eff).sum(dim=-1)
    d_d = (-dz_v).sum(dim=-1)
    dr_eff = dz_v * s_s.unsqueeze(-1)
    d_g = (dr_eff * r3).sum()
    d_sc = torch.zeros((n_rows, v_pad), device=sc_s.device, dtype=sc_s.dtype)
    d_sc[:, :v_val] = (dr_eff * (1.0 + 3.0 * g_f * r2)).to(sc_s.dtype)
    return d_sc, d_s, d_d, d_g_sh, d_g, d_pw


class _FastS2FlatSharpPerTokCEFn(torch.autograd.Function):
    """Per-token flat `V_pad = 50,304` `S2` (`u^8`) CE with Bounded Rational Sharpness `γ(h)` & fused Triton bwd."""

    @staticmethod
    def forward(
        ctx: Any,
        z_flat: Tensor,
        w_vocab: Tensor,
        sdg_flat: Tensor,
        gamma_c: Tensor,
        povm_w: Tensor,
        targets_flat: Tensor,
        meta: _S2FlatCEMeta,
    ) -> tuple[Tensor, Tensor]:
        n_tok, v_pad = int(z_flat.size(0)), int(w_vocab.size(0))
        slice_sz = max(1, int(meta.slice_tokens))
        dev = z_flat.device
        orig_w_dt = w_vocab.dtype
        w_use = w_vocab.to(dtype=z_flat.dtype)
        w_t = w_use.t()
        s_f, d_f, gsh_f = sdg_flat[0].float(), sdg_flat[1].float(), sdg_flat[2].float()
        g_f, pw_f = gamma_c.float(), povm_w.float()
        params = Op26S2FlatParams(valid_vocab=meta.valid_vocab)
        use_triton = can_use_s2_flat_triton(z_flat) and HAS_TRITON

        z_all = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        i_all = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        iu_all = torch.empty((n_tok,), device=dev, dtype=torch.float32)
        sc_cache = torch.empty((n_tok, v_pad), device=dev, dtype=z_flat.dtype) if meta.save_scores_bf16 else z_flat.new_empty((0,))

        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            sc_s = torch.mm(z_flat[s0:s1], w_t)
            if meta.save_scores_bf16:
                sc_cache[s0:s1] = sc_s
            if use_triton:
                n_r = s1 - s0
                z_s = torch.empty((n_r,), device=dev, dtype=torch.float32)
                i_s = torch.empty((n_r,), device=dev, dtype=torch.float32)
                iu_s = torch.empty((n_r,), device=dev, dtype=torch.float32)
                sc_c = sc_s.contiguous()
                _s2_u8_sharp_ce_fwd_kernel[(n_r,)](
                    sc_c, pw_f.contiguous(), s_f[s0:s1].contiguous(), d_f[s0:s1].contiguous(), gsh_f[s0:s1].contiguous(),
                    g_f, targets_flat[s0:s1].contiguous(), z_s, i_s, iu_s, sc_c.stride(0), n_r, int(params.valid_vocab),
                    fock_scale=float(params.fock_scale), ramp_eps=float(params.ramp_eps), neg_cutoff=float(params.neg_cutoff),
                    up_switch=float(params.up_switch), floor_val=float(params.floor_val), safe_div=float(params.safe_div),
                    ignore_index=int(params.ignore_index), block_v=OP26_S2F_FWD_BLOCK_V, num_warps=OP26_S2F_NUM_WARPS,
                )
            else:
                z_s, i_s, iu_s = _fallback_s2_sharp_fwd(sc_s, pw_f, (s_f[s0:s1], d_f[s0:s1], gsh_f[s0:s1], g_f), targets_flat[s0:s1], params)
            z_all[s0:s1], i_all[s0:s1], iu_all[s0:s1] = z_s, i_s, iu_s

        t_l = targets_flat.to(torch.long)
        valid = (t_l != params.ignore_index) & (t_l >= 0) & (t_l < int(params.valid_vocab))
        nll_all = torch.where(valid, torch.log(z_all) - torch.log(i_all), z_all.new_zeros(()))
        p_det = torch.where(valid, torch.maximum(i_all / torch.maximum(z_all, z_all.new_full((), params.safe_div)), z_all.new_full((), 1.0e-30)), z_all.new_ones(()))
        ctx.save_for_backward(z_flat, w_use, s_f, d_f, gsh_f, g_f, pw_f, targets_flat, z_all, i_all, iu_all, sc_cache)
        ctx.meta = meta
        ctx.orig_w_dtype = orig_w_dt
        return nll_all, p_det

    @staticmethod
    def backward(ctx: Any, grad_nll_all: Tensor, _grad_p_det: Tensor | None) -> tuple[Tensor | None, ...]:
        z_flat, w_use, s_f, d_f, gsh_f, g_f, pw_f, targets_flat, z_all, i_all, iu_all, sc_cache = ctx.saved_tensors
        meta: _S2FlatCEMeta = ctx.meta
        n_tok, feat_d = z_flat.shape
        v_pad = int(w_use.size(0))
        slice_sz = max(1, int(meta.slice_tokens))
        need_z, need_w, need_sdg = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1]), bool(ctx.needs_input_grad[2])
        need_g, need_pw = bool(ctx.needs_input_grad[3]), bool(ctx.needs_input_grad[4])

        g_tok_all = grad_nll_all.float()
        grad_z = torch.empty_like(z_flat) if need_z else None
        gw_dt = w_use.dtype if (meta.bf16_grad_w_accum and w_use.dtype == torch.bfloat16) else torch.float32
        grad_w = torch.zeros((v_pad, feat_d), device=w_use.device, dtype=gw_dt) if need_w else None
        grad_s = torch.zeros_like(s_f)
        grad_d = torch.zeros_like(d_f)
        grad_gsh = torch.zeros_like(gsh_f)
        grad_g = torch.zeros((), device=g_f.device, dtype=torch.float32)
        grad_pw = torch.zeros_like(pw_f)
        params = Op26S2FlatParams(valid_vocab=meta.valid_vocab)
        use_triton = can_use_s2_flat_triton(z_flat) and HAS_TRITON
        w_t = w_use.t()

        for s0 in range(0, n_tok, slice_sz):
            s1 = min(n_tok, s0 + slice_sz)
            z_s = z_flat[s0:s1]
            sc_s = sc_cache[s0:s1] if meta.save_scores_bf16 else torch.mm(z_s, w_t)
            if use_triton:
                n_r = s1 - s0
                sc_c = sc_s.contiguous()
                d_sc_s = torch.empty_like(sc_c)
                grid = (triton.cdiv(n_r, OP26_S2F_BWD_BLOCK_M), triton.cdiv(v_pad, OP26_S2F_BWD_BLOCK_V))
                _s2_u8_sharp_ce_bwd_kernel[grid](
                    sc_c, pw_f.contiguous(), s_f[s0:s1].contiguous(), d_f[s0:s1].contiguous(), gsh_f[s0:s1].contiguous(),
                    g_f, targets_flat[s0:s1].contiguous(), z_all[s0:s1].contiguous(), i_all[s0:s1].contiguous(),
                    iu_all[s0:s1].contiguous(), g_tok_all[s0:s1].contiguous(), d_sc_s, grad_s[s0:s1], grad_d[s0:s1],
                    grad_gsh[s0:s1], grad_g, grad_pw, sc_c.stride(0), d_sc_s.stride(0), n_r, int(params.valid_vocab), v_pad,
                    fock_scale=float(params.fock_scale), ramp_eps=float(params.ramp_eps), neg_cutoff=float(params.neg_cutoff),
                    safe_div=float(params.safe_div), ignore_index=int(params.ignore_index),
                    block_m=OP26_S2F_BWD_BLOCK_M, block_v=OP26_S2F_BWD_BLOCK_V, num_warps=OP26_S2F_NUM_WARPS,
                )
            else:
                d_sc_s, gs_s, gd_s, ggsh_s, gg_s, gpw_s = _fallback_s2_sharp_bwd(
                    sc_s, pw_f, (s_f[s0:s1], d_f[s0:s1], gsh_f[s0:s1], g_f, targets_flat[s0:s1]),
                    (z_all[s0:s1], i_all[s0:s1], iu_all[s0:s1], g_tok_all[s0:s1]), params,
                )
                grad_s[s0:s1], grad_d[s0:s1], grad_gsh[s0:s1] = gs_s, gd_s, ggsh_s
                grad_g.add_(gg_s)
                grad_pw.add_(gpw_s)

            if grad_z is not None:
                grad_z[s0:s1] = torch.mm(d_sc_s, w_use)
            if grad_w is not None:
                if gw_dt == w_use.dtype:
                    grad_w.addmm_(d_sc_s.t(), z_s)
                else:
                    grad_w.add_(torch.mm(d_sc_s.t(), z_s).float())

        return (
            grad_z,
            grad_w.to(dtype=ctx.orig_w_dtype) if grad_w is not None else None,
            torch.stack((grad_s, grad_d, grad_gsh), dim=0) if need_sdg else None,
            grad_g if need_g else None,
            grad_pw if need_pw else None,
            None,
            None,
        )


# ==============================================================================
# 3. Telemetry Collectors (`γ(h)` Sharpness & `W145 T1` 3-Depth Engram Gates)
# ==============================================================================
@torch.no_grad()
def collect_born_sharpness_diag(model: Any, x_val: Tensor, device: torch.device) -> dict[str, float] | None:
    """Measure learned per-token `γ(h)` sharpness distribution (`mean ± std`, `[min, max]`, `p10/p90`) on val tokens."""
    ro = getattr(model, "readout", None)
    if ro is None or getattr(ro, "sharpness_proj", None) is None:
        return None
    was_train = model.training
    model.eval()
    try:
        xb = x_val[: min(4, int(x_val.size(0)))].to(device=device, dtype=torch.long).clamp(0, int(model.cfg.readout_cfg.vocab_size) - 1)
        h_ri, _ = model.forward_features(xb, eval_mode=True)
        hf = h_ri.float()
        xc_norm = (hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(h_ri.dtype)
        g_sh = ro.compute_gamma_sharp(xc_norm.reshape(-1, int(ro.d_ri))).float()
        sp = ro.sharpness_proj
        return {
            "gamma_mean": round(float(g_sh.mean().item()), 5),
            "gamma_std": round(float(g_sh.std().item()), 5),
            "gamma_min": round(float(g_sh.min().item()), 5),
            "gamma_max": round(float(g_sh.max().item()), 5),
            "gamma_p10": round(float(torch.quantile(g_sh, 0.10).item()), 5),
            "gamma_p90": round(float(torch.quantile(g_sh, 0.90).item()), 5),
            "w_gamma_rms": round(float(sp.weight.detach().float().pow(2).mean().sqrt().item()), 6),
            "b_gamma": round(float(sp.bias.detach().float().item()), 5),
        }
    finally:
        model.train(was_train)


@torch.no_grad()
def capture_engram3d_gate_inputs(model: Any, tokens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Capture `(x0_base, x_pre_l2, x_pre_l7)` for `W145 T1` 3-depth Engram gate telemetry."""
    from qdlblocks.layers.atg_pass9_modules import SR9_ENGRAM_INJECT_AFTER_LAYER
    from qdlblocks.layers.wave110_cuda_primitives import (
        apply_su2_cayley_mirror_skip_torch,
        psi0_highway_torch,
        resolve_w110_window_schedule,
    )

    idx_l = (tokens.unsqueeze(0) if tokens.ndim == 1 else tokens).to(torch.long)
    doc_ids = torch.cumsum((idx_l == int(model.cfg.bos_token_id)).to(torch.int32), dim=1)
    x0_base = model._readin_forward(idx_l, doc_ids, use_ste=False)
    x0, ves, _, eng_l2 = model._prepare_token_inputs(idx_l, eval_mode=True)
    win_sched = resolve_w110_window_schedule(model.cfg.num_layers, model.cfg.window_size, model.cfg.window_pattern)
    cos_4d, sin_4d = model._rope_cos_sin(x0.size(1), x0.device, x0.dtype)
    x0_f = x0.float()
    x0_unit = x0_f * torch.rsqrt((x0_f * x0_f).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
    x, n_tot, n_half, enc_states = x0, int(model.cfg.num_layers), int(model.cfg.num_layers) // 2, []
    inj_l, x_l2 = min(SR9_ENGRAM_INJECT_AFTER_LAYER, max(0, n_tot - 2)), x0
    for i in range(n_tot):
        if i >= n_half and enc_states:
            x = apply_su2_cayley_mirror_skip_torch(x, enc_states.pop(), model.su2_skip_t[i - n_half], model.su2_skip_p[i - n_half], model.cfg.n_heads)
        x = psi0_highway_torch(x, x0_unit, model.psi0_highway.theta_x0[i])
        x = model.blocks[str(i)](x, x0, (cos_4d, sin_4d, doc_ids, ves[i] if i < len(ves) else None), (win_sched[i], float(model.cfg.resid_scale)))
        if i == inj_l and eng_l2 is not None and isinstance(model.sparse_table, AtgEngram3DepthFullProjSparseTable):
            x_l2 = x
            x, _ = model.sparse_table.inject_l2_engram3d(x, eng_l2[2], doc_ids)
        if i < n_half:
            enc_states.append(x)
    return x0_base, x_l2, x


@torch.no_grad()
def collect_engram3d_gate_diag(model: Any, x_val: Tensor, device: torch.device) -> dict[str, float] | None:
    """Measure learned 3-depth `Engram` gate distributions (`x0` bi, `L2` skip, `L7` tri+4g) and `N1` RMS ratios."""
    sp = getattr(model, "sparse_table", None)
    if not isinstance(sp, AtgEngram3DepthFullProjSparseTable):
        return None
    was_train = model.training
    model.eval()
    try:
        xb = x_val[: min(4, int(x_val.size(0)))].to(device=device, dtype=torch.long).clamp(0, int(model.cfg.readout_cfg.vocab_size) - 1)
        doc_ids = torch.cumsum((xb == int(model.cfg.bos_token_id)).to(torch.int32), dim=1)
        x0_base, x_l2, x_l7 = capture_engram3d_gate_inputs(model, xb)
        _, r_tri, r_4g, r_sk = sp.gather_four_orders(xb, doc_ids, eval_mode=True)
        x_l2_out, _ = sp.inject_l2_engram3d(x_l2, r_sk, doc_ids)
        x_l7_out, _ = sp.inject_l7_engram3d(x_l7, r_tri, r_4g, doc_ids)
        l2_in = float(x_l2.float().pow(2).mean(dim=-1).sqrt().mean().item())
        l2_out = float(x_l2_out.float().pow(2).mean(dim=-1).sqrt().mean().item())
        l7_in = float(x_l7.float().pow(2).mean(dim=-1).sqrt().mean().item())
        l7_out = float(x_l7_out.float().pow(2).mean(dim=-1).sqrt().mean().item())
        sc_bi, g_bi = sp._compute_single_scale(x0_base, sp.gate_proj_x0, sp.in_lambda_bi)
        sc_sk, g_sk = sp._compute_single_scale(complex_rms_norm_torch(x_l2), sp.gate_proj_l2, sp.in_lambda_skip)
        sc_tri, sc_4g, g_l7 = sp._compute_pair_scales(complex_rms_norm_torch(x_l7), sp.gate_proj_l7, sp.in_lambda_tri, sp.in_lambda_4g)
        out: dict[str, float] = {
            "engram_3depth_full_proj": 1.0,
            "l2_rms_ratio": round(l2_out / max(1.0e-12, l2_in), 6),
            "l7_rms_ratio": round(l7_out / max(1.0e-12, l7_in), 6),
            "w_e0_rms": round(float(sp.engram_proj_e0.weight.float().pow(2).mean().sqrt().item()), 6),
            "w_e2_rms": round(float(sp.engram_proj_e2.weight.float().pow(2).mean().sqrt().item()), 6),
            "w_e7_rms": round(float(sp.engram_proj_e7.weight.float().pow(2).mean().sqrt().item()), 6),
        }
        for nm, g_t, sc_t, lam in (
            ("bi", g_bi, sc_bi, sp.in_lambda_bi),
            ("skip", g_sk, sc_sk, sp.in_lambda_skip),
            ("tri", g_l7[..., 0], sc_tri, sp.in_lambda_tri),
            ("4g", g_l7[..., 1], sc_4g, sp.in_lambda_4g),
        ):
            out[f"in_lambda_{nm}"] = round(float(lam.item()), 5)
            out[f"g_tok_{nm}_mean"] = round(float(g_t.mean().item()), 5)
            out[f"g_tok_{nm}_std"] = round(float(g_t.std().item()), 5)
            out[f"g_tok_{nm}_min"] = round(float(g_t.min().item()), 5)
            out[f"g_tok_{nm}_max"] = round(float(g_t.max().item()), 5)
            out[f"eff_scale_{nm}_mean"] = round(float(sc_t.mean().item()), 5)
        return out
    finally:
        model.train(was_train)


__all__ = [
    "AtgEngram3DepthFullProjSparseTable",
    "SR15_ARMS",
    "SR15_ENGRAM3D_PROJ_IN_DIM",
    "SR15_ENGRAM3D_PROJ_STD",
    "SR15_SHARPNESS_BIAS_INIT",
    "SR15_SHARPNESS_MAX",
    "SR15_WALSH_A4_RAW_INIT",
    "_FastS2FlatSharpPerTokCEFn",
    "_s2_ht_sampled_sharp_per_tok_compiled",
    "_s2_ht_sampled_sharp_per_tok_eager",
    "causal_canon4_with_carry",
    "collect_born_sharpness_diag",
    "collect_engram3d_gate_diag",
]
