r"""Speedrun Pass 9 Modules: TPU `W138 M1` 4-Order `Engram-L2` (`SR-9a`) & Active `s=2` Super-Token `4H CPLM` (`SR-9b`).

When to Use This Building Block:
- `SR-9a` (`sr9a_w138_m1_engram_l2`):
  - Exact PyTorch/CUDA port of TPU Wave 138 `M1` (`3.3808` flagship) 4-order `Engram-L2` `(256, 128, 128, 256)`
    at `6M` rows/order (`9.000 GiB` BF16 exact iso-VRAM, `0` extra dense FLOPs, `raw_sgd` + `±1` signs):
    - `x0` injection (`[0..383]`): `bigram (256d)` + `trigram (128d)` gated on `x0_base` (`1×` `gate_proj` LR = `4.5e-4`).
    - `L2` injection (after `L1`, `[384..767]`): `4-gram (128d)` + `skip-bigram (x_{t-2}, x_t) (256d)` gated on
      contextualized `complex_rms_norm_torch(h_L2)` (`1×` `gate_proj` LR = `4.5e-4`).
- `SR-9b` (`sr9b_tst_s2_active_cplm`):
  - Active `s=2` Super-Token `4H CPLM` (`T_sup = 1023`, `shifts = (0, 1, 2, 3)`, strict `s < t` same-doc mask,
    valid sub-probability scatter onto past discrete token pairs `(x[i0_s], x[i1_s])` evaluated against strictly
    future `y_p1 = x[i1_t + 1]`) so `q_copy`, `k_copy`, and trunk `R_PR` co-adapt from Step 1.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from qdlblocks.layers.atg_pass2_modules import (
    SR2_COPY_PROB_FLOOR,
    SR2_COPY_VAC_EPS,
    SR2_COPY_VAC_SCALE,
    AtgSampledFlatHomodyneReadout,
)
from qdlblocks.layers.atg_pass3_modules import _causal_half_shift
from qdlblocks.layers.atg_pass4_sparse import (
    SR4_SPARSE_LR_DEFAULT,
    SR4_SPARSE_PER_HIT_WD,
    SR4_SPARSE_UPDATE_CHUNK,
    SR4_SPARSE_VALID_VOCAB,
    SR6_SPARSE_IN_LAMBDA_INIT,
    SR6_SPARSE_NUM_ROWS_6M,
    SR6_SPARSE_STEP_CLIP,
    build_gpt2_case_canon_lut,
)
from qdlblocks.layers.atg_pass6_walsh_cplm import SR6_SIMPLEX_EPS
from qdlblocks.layers.atg_pass7_modules import (
    SR7_SPARSE_GATE_LO,
    SR7_SPARSE_GATE_SPAN,
    _merge_sparse_accum_bf16,
)
from qdlblocks.layers.atg_pass11_modules import SR_CANON_ARMS, AtgCausalCanon4
from qdlblocks.layers.wave110_cuda_primitives import (
    W110_CUDA_NORM_EPS,
    W110_CUDA_SAFE_DIV_FLOOR,
    complex_rms_norm_torch,
    rational_sigmoid_01_torch,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
SR9_ARMS: tuple[str, ...] = ("sr9a_w138_m1_engram_l2", "sr9b_tst_s2_active_cplm")
SR10_ARMS: tuple[str, ...] = ("sr10a_engram_l2_n1_rms_gqa256", "sr10b_sr6b_trunk_engram_l2_n1")
SR_ENGRAM4_ARMS: tuple[str, ...] = ("sr9a_w138_m1_engram_l2",) + SR10_ARMS + SR_CANON_ARMS
SR_ENGRAM4_RMS_N1_ARMS: tuple[str, ...] = SR10_ARMS + SR_CANON_ARMS
SR9_ENGRAM_INJECT_AFTER_LAYER: int = 1


def _rms_invariant_l2_fusion_eager(x: Tensor, sp_l2: Tensor) -> Tensor:
    """W139 N1 Gate-G4 RMS-invariant L2 fusion: preserve detached pre-injection RMS (`0` extra FLOPs, `0` `exp`/`sqrt`)."""
    xf = x.float()
    x_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS).reciprocal().detach()
    y = xf + sp_l2.float()
    y_norm = y * torch.rsqrt((y * y).mean(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)
    return (y_norm * x_rms).to(x.dtype)


_rms_invariant_l2_fusion_compiled = torch.compile(_rms_invariant_l2_fusion_eager, dynamic=False)


def apply_rms_invariant_l2_fusion(x: Tensor, sp_l2: Tensor) -> Tensor:
    """Apply W139 N1 RMS-invariant `L2` fusion (compiled pointwise kernel on CUDA outside dispatch modes)."""
    can_c = bool(x.is_cuda and x.dtype != torch.float64 and (not torch.compiler.is_compiling()) and torch._C._len_torch_dispatch_stack() == 0)
    return _rms_invariant_l2_fusion_compiled(x, sp_l2) if can_c else _rms_invariant_l2_fusion_eager(x, sp_l2)


def resolve_engram4_dims(d_real: int) -> tuple[int, int, int, int]:
    """Return TPU `W138 M1` `128`-aligned widths `(256, 128, 128, 256)` at `d_real=768`, equal quarters otherwise."""
    d_r = int(d_real)
    if d_r == 768:
        return (256, 128, 128, 256)
    q = d_r // 4
    return (q, q, q, d_r - 3 * q)


def compute_engram4_bos_isolated_sign_hashes(
    idx: Tensor,
    doc_ids: Tensor,
    case_lut: Tensor,
    num_rows: int | tuple[int, int, int, int],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute `<BOS>`-isolated 4-order `(bi, tri, 4g, skip-bi)` hashes & decorrelated `±1` signs (`0` cross-doc leak)."""
    bsz, seq_t = idx.shape
    c0 = case_lut[idx.to(torch.long)]
    z1 = c0.new_zeros((bsz, 1))
    b1 = doc_ids.new_zeros((bsz, 1), dtype=torch.bool)

    if seq_t > 1:
        same1 = torch.cat((b1, doc_ids[:, 1:] == doc_ids[:, :-1]), dim=1)
        c1 = torch.cat((z1, torch.where(doc_ids[:, 1:] == doc_ids[:, :-1], c0[:, :-1], c0.new_zeros(()))), dim=1)
    else:
        same1 = doc_ids.new_zeros((bsz, seq_t), dtype=torch.bool)
        c1 = c0.new_zeros((bsz, seq_t))

    if seq_t > 2:
        m2 = doc_ids[:, 2:] == doc_ids[:, :-2]
        same2 = same1 & torch.cat((doc_ids.new_zeros((bsz, 2), dtype=torch.bool), m2), dim=1)
        c2 = torch.cat((c0.new_zeros((bsz, 2)), torch.where(m2, c0[:, :-2], c0.new_zeros(()))), dim=1)
    else:
        same2 = doc_ids.new_zeros((bsz, seq_t), dtype=torch.bool)
        c2 = c0.new_zeros((bsz, seq_t))

    if seq_t > 3:
        m3 = doc_ids[:, 3:] == doc_ids[:, :-3]
        same3 = same2 & torch.cat((doc_ids.new_zeros((bsz, 3), dtype=torch.bool), m3), dim=1)
        c3 = torch.cat((c0.new_zeros((bsz, 3)), torch.where(m3, c0[:, :-3], c0.new_zeros(()))), dim=1)
    else:
        same3 = doc_ids.new_zeros((bsz, seq_t), dtype=torch.bool)
        c3 = c0.new_zeros((bsz, seq_t))

    rows4 = num_rows if isinstance(num_rows, tuple) else (int(num_rows), int(num_rows), int(num_rows), int(num_rows))
    m_bi, m_tri, m_4g, m_sk = (max(1, int(r) - 1) for r in rows4)
    mask63 = 0x7FFFFFFFFFFFFFFF

    # 1. Bigram (t-1, t)
    hb = ((c1 * 2654435761) ^ (c0 * 2246822519) ^ 0x517CC1B7) & mask63
    hb = ((hb ^ (hb >> 16)) * 2246822519) & mask63
    hb = (hb ^ (hb >> 13)) & mask63
    sb_raw = (c1 * 1597334677) ^ (c0 * 3812015801) ^ 0x27D4EB2D
    idx_bi = torch.where(same1, torch.remainder(hb, m_bi) + 1, hb.new_zeros(()))
    s_bi = torch.where(same1, torch.where((sb_raw & 1) == 0, 1.0, -1.0), 0.0).to(torch.bfloat16)

    # 2. Trigram (t-2, t-1, t)
    ht = ((c2 * 3266489917) ^ (c1 * 668265263) ^ (c0 * 374761393) ^ 0x9E3779B9) & mask63
    ht = ((ht ^ (ht >> 16)) * 668265263) & mask63
    ht = (ht ^ (ht >> 13)) & mask63
    st_raw = (c2 * 2869860233) ^ (c1 * 2246822519) ^ (c0 * 3266489917) ^ 0x165667B1
    idx_tri = torch.where(same2, torch.remainder(ht, m_tri) + 1, ht.new_zeros(()))
    s_tri = torch.where(same2, torch.where((st_raw & 1) == 0, 1.0, -1.0), 0.0).to(torch.bfloat16)

    # 3. 4-Gram (t-3, t-2, t-1, t)
    h4 = ((c3 * 244002641) ^ (c2 * 374761393) ^ (c1 * 668265263) ^ (c0 * 2246822519) ^ 0x7F4A7C15) & mask63
    h4 = ((h4 ^ (h4 >> 16)) * 3266489917) & mask63
    h4 = (h4 ^ (h4 >> 13)) & mask63
    s4_raw = (c3 * 2654435761) ^ (c2 * 1597334677) ^ (c1 * 2869860233) ^ (c0 * 3812015801) ^ 0x4CF5AD43
    idx_4g = torch.where(same3, torch.remainder(h4, m_4g) + 1, h4.new_zeros(()))
    s_4g = torch.where(same3, torch.where((s4_raw & 1) == 0, 1.0, -1.0), 0.0).to(torch.bfloat16)

    # 4. Skip-Bigram (t-2, t)
    hsk = ((c2 * 1640531527) ^ (c0 * 2654435761) ^ 0x3C6EF372) & mask63
    hsk = ((hsk ^ (hsk >> 16)) * 1597334677) & mask63
    hsk = (hsk ^ (hsk >> 13)) & mask63
    ssk_raw = (c2 * 374761393) ^ (c0 * 668265263) ^ 0x85EBCA6B
    idx_sk = torch.where(same2, torch.remainder(hsk, m_sk) + 1, hsk.new_zeros(()))
    s_sk = torch.where(same2, torch.where((ssk_raw & 1) == 0, 1.0, -1.0), 0.0).to(torch.bfloat16)

    return idx_bi, s_bi, idx_tri, s_tri, idx_4g, s_4g, idx_sk, s_sk


class _Engram4ZeroStateGatherFn(torch.autograd.Function):
    """Gather all 4 disjoint `(bi, tri, 4g, skip)` slices outside AdamW and buffer active BF16 grads per table."""

    @staticmethod
    def forward(
        ctx: Any,
        dummy_scale: Tensor,
        tables: tuple[Tensor, Tensor, Tensor, Tensor],
        idxs: tuple[Tensor, Tensor, Tensor, Tensor],
        signs: tuple[Tensor, Tensor, Tensor, Tensor],
        owner: Any,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        bsz, seq_t = idxs[0].shape
        ds = dummy_scale.to(tables[0].dtype)
        outs: list[Tensor] = []
        for tbl, ix, sg in zip(tables, idxs, signs):
            d_k = int(tbl.size(1))
            e_k = tbl.index_select(0, ix.reshape(-1)).view(bsz, seq_t, d_k) * sg.to(tbl.dtype).unsqueeze(-1)
            outs.append(e_k * ds)
        ctx.save_for_backward(*idxs, *signs)
        ctx.owner = owner
        return outs[0], outs[1], outs[2], outs[3]

    @staticmethod
    def backward(ctx: Any, g0: Tensor, g1: Tensor, g2: Tensor, g3: Tensor) -> tuple[Tensor | None, ...]:
        saved = ctx.saved_tensors
        idxs, signs = saved[:4], saved[4:]
        owner: AtgEngramL2FourOrderSparseTable = ctx.owner
        if owner.record_grads:
            for k_i, (gk, ix, sg) in enumerate(zip((g0, g1, g2, g3), idxs, signs)):
                if gk is None:
                    continue
                d_k = int(gk.size(-1))
                sf = sg.reshape(-1)
                mf = sf != 0
                if mf.any():
                    g_act = (gk.detach().reshape(-1, d_k)[mf] * sf[mf].to(gk.dtype).unsqueeze(-1)).to(torch.bfloat16)
                    owner.accumulate_order_grads_bf16(k_i, ix.reshape(-1)[mf], g_act)
        return None, None, None, None, None


class AtgEngramL2FourOrderSparseTable(nn.Module):
    """TPU `W138 M1` 4-Order `Engram-L2` `(256, 128, 128, 256)` (`6M` rows/order = `9.000 GiB` BF16, `1×` gate LR)."""

    ORDER_NAMES: tuple[str, ...] = ("bi", "tri", "4g", "skip")

    def __init__(
        self,
        d_real: int,
        num_rows: int | tuple[int, int, int, int] = SR6_SPARSE_NUM_ROWS_6M,
        sparse_lr: float = SR4_SPARSE_LR_DEFAULT,
        per_hit_wd: float = SR4_SPARSE_PER_HIT_WD,
        dtype: torch.dtype = torch.bfloat16,
        rms_invariant_l2: bool = False,
        use_canon_e: bool = False,
        use_canon_e0: bool = False,
    ) -> None:
        super().__init__()
        self.d_real = int(d_real)
        self.dims: tuple[int, int, int, int] = resolve_engram4_dims(self.d_real)
        self.d_x0 = self.dims[0] + self.dims[1]
        self.d_l2 = self.dims[2] + self.dims[3]
        self.order_rows: tuple[int, int, int, int] = (
            tuple(int(r) for r in num_rows)  # type: ignore[assignment]
            if isinstance(num_rows, tuple)
            else (int(num_rows), int(num_rows), int(num_rows), int(num_rows))
        )
        self.num_rows = int(self.order_rows[0])
        self.sparse_lr = float(sparse_lr)
        self.per_hit_wd = float(per_hit_wd)
        self.table_dtype = dtype
        self.rms_invariant_l2 = bool(rms_invariant_l2)
        self.opt_mode = "raw_sgd"
        self.canon_e0: AtgCausalCanon4 | None = AtgCausalCanon4(self.d_x0) if bool(use_canon_e0) else None
        self.canon_e: AtgCausalCanon4 | None = AtgCausalCanon4(self.d_l2) if bool(use_canon_e) else None
        self.record_grads: bool = True

        lut, n_canon = build_gpt2_case_canon_lut()
        self.num_case_canon_tokens = int(n_canon)
        self.register_buffer("case_lut", lut, persistent=False)
        self.register_buffer("table_bi", torch.empty((0, self.dims[0]), dtype=dtype), persistent=False)
        self.register_buffer("table_tri", torch.empty((0, self.dims[1]), dtype=dtype), persistent=False)
        self.register_buffer("table_4g", torch.empty((0, self.dims[2]), dtype=dtype), persistent=False)
        self.register_buffer("table_skip", torch.empty((0, self.dims[3]), dtype=dtype), persistent=False)
        self.register_buffer("dummy_one", torch.ones((), dtype=torch.float32), persistent=False)

        # Both gate projections route to `1×` `adam_lr = 4.5e-4` (`mudd_gate` bucket); `in_lambda_*` stay in `scalar`.
        self.gate_proj_x0 = nn.Linear(self.d_real, 2, bias=True, dtype=dtype)
        self.gate_proj_l2 = nn.Linear(self.d_real, 2, bias=True, dtype=dtype)
        self.in_lambda_bi = nn.Parameter(torch.full((), SR6_SPARSE_IN_LAMBDA_INIT, dtype=torch.float32))
        self.in_lambda_tri = nn.Parameter(torch.full((), SR6_SPARSE_IN_LAMBDA_INIT, dtype=torch.float32))
        self.in_lambda_4g = nn.Parameter(torch.full((), SR6_SPARSE_IN_LAMBDA_INIT, dtype=torch.float32))
        self.in_lambda_skip = nn.Parameter(torch.full((), SR6_SPARSE_IN_LAMBDA_INIT, dtype=torch.float32))
        with torch.no_grad():
            self.gate_proj_x0.weight.zero_()
            self.gate_proj_x0.bias.zero_()
            self.gate_proj_l2.weight.zero_()
            self.gate_proj_l2.bias.zero_()

        self._accs: list[tuple[Tensor, Tensor, Tensor] | None] = [None, None, None, None]
        self._last_uniques: list[int] = [0, 0, 0, 0]
        self._last_nonzero_upd_frac: float = 0.0

    def _ensure_tables(self, device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        names = ("table_bi", "table_tri", "table_4g", "table_skip")
        out: list[Tensor] = []
        for nm, r_k, d_k in zip(names, self.order_rows, self.dims):
            t = getattr(self, nm)
            if t.size(0) != r_k or t.device != device:
                t = torch.zeros((r_k, d_k), device=device, dtype=self.table_dtype)
                setattr(self, nm, t)
            out.append(t)
        return out[0], out[1], out[2], out[3]

    def clear_pending_grads(self) -> None:
        self._accs = [None, None, None, None]

    @torch.no_grad()
    def accumulate_order_grads_bf16(self, order_idx: int, ids: Tensor, grads_bf16: Tensor) -> None:
        self._accs[order_idx] = _merge_sparse_accum_bf16(self._accs[order_idx], ids, grads_bf16, self.dims[order_idx])

    def gather_four_orders(self, idx: Tensor, doc_ids: Tensor, eval_mode: bool = False) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Gather `(raw_bi, raw_tri, raw_4g, raw_skip)` once per forward pass."""
        tbls = self._ensure_tables(idx.device)
        ix0, s0, ix1, s1, ix2, s2, ix3, s3 = compute_engram4_bos_isolated_sign_hashes(idx, doc_ids, self.case_lut, self.order_rows)
        bsz, seq_t = ix0.shape
        if eval_mode or (not torch.is_grad_enabled()):
            out_dt = self.gate_proj_x0.weight.dtype
            outs = [
                (t.index_select(0, ix.reshape(-1)).view(bsz, seq_t, d_k) * sg.to(t.dtype).unsqueeze(-1)).to(out_dt)
                for t, ix, sg, d_k in zip(tbls, (ix0, ix1, ix2, ix3), (s0, s1, s2, s3), self.dims)
            ]
            return outs[0], outs[1], outs[2], outs[3]
        dummy = (self.in_lambda_bi + self.in_lambda_tri + self.in_lambda_4g + self.in_lambda_skip) * 0.0 + self.dummy_one
        return _Engram4ZeroStateGatherFn.apply(dummy, tbls, (ix0, ix1, ix2, ix3), (s0, s1, s2, s3), self)

    def _compute_pair_scales(self, h_in: Tensor, proj: nn.Linear, lam0: Tensor, lam1: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        g_raw = F.linear(h_in.to(proj.weight.dtype), proj.weight).float() + proj.bias.float()
        g_tok = SR7_SPARSE_GATE_LO + SR7_SPARSE_GATE_SPAN * rational_sigmoid_01_torch(g_raw)
        return lam0.float() * g_tok[..., 0:1], lam1.float() * g_tok[..., 1:2], g_tok

    def build_x0_injection(self, raw_bi: Tensor, raw_tri: Tensor, x0_base: Tensor, doc_ids: Tensor | None = None) -> Tensor:
        """Gate `(bi_256, tri_128)` on `x0_base` (+ optional `Canon-E0`) and zero-pad channels `[384..767]`."""
        sc_bi, sc_tri, _ = self._compute_pair_scales(x0_base, self.gate_proj_x0, self.in_lambda_bi, self.in_lambda_tri)
        dt = raw_bi.dtype
        lo = torch.cat((raw_bi * sc_bi.to(dt), raw_tri * sc_tri.to(dt)), dim=-1)
        if self.canon_e0 is not None and doc_ids is not None:
            lo = self.canon_e0(lo, doc_ids)
        return torch.cat((lo, lo.new_zeros(lo.shape[:-1] + (self.d_l2,))), dim=-1)

    def build_l2_injection(self, raw_4g: Tensor, raw_skip: Tensor, x_l2: Tensor, doc_ids: Tensor | None = None) -> Tensor:
        """Gate `(4g_128, skip_256)` on contextualized `complex_rms_norm_torch(x_l2)` (+ optional `Canon-E`) into `[384..767]`."""
        h_ctx = complex_rms_norm_torch(x_l2)
        sc_4g, sc_sk, _ = self._compute_pair_scales(h_ctx, self.gate_proj_l2, self.in_lambda_4g, self.in_lambda_skip)
        dt = raw_4g.dtype
        hi = torch.cat((raw_4g * sc_4g.to(dt), raw_skip * sc_sk.to(dt)), dim=-1)
        if self.canon_e is not None and doc_ids is not None:
            hi = self.canon_e(hi, doc_ids)
        return torch.cat((hi.new_zeros(hi.shape[:-1] + (self.d_x0,)), hi), dim=-1)

    def inject_l2(self, x_l2: Tensor, raw_4g: Tensor, raw_skip: Tensor, doc_ids: Tensor | None = None) -> Tensor:
        """Apply `L2` injection (`x + sp_l2` or W139 `N1` RMS-invariant fusion preserving pre-injection RMS)."""
        sp_l2 = self.build_l2_injection(raw_4g, raw_skip, x_l2, doc_ids=doc_ids)
        if self.rms_invariant_l2:
            return apply_rms_invariant_l2_fusion(x_l2, sp_l2)
        return x_l2 + sp_l2

    @torch.no_grad()
    def apply_pending_step(self, lr_mult: float, step_total_tokens: int = 16_384) -> dict[str, float]:
        """Apply chunked zero-state `raw_sgd` + per-hit WD (`0.001`) independently across all 4 tables."""
        accs = self._accs
        self._accs = [None, None, None, None]
        first = next((a for a in accs if a is not None), None)
        if first is None:
            return {"unique_rows": 0.0, "nonzero_upd_frac": 0.0}
        tbls = self._ensure_tables(first[0].device)
        lr_eff = float(self.sparse_lr) * float(lr_mult)
        wd_keep = 1.0 - float(self.per_hit_wd)
        tok_scale = float(max(1, int(step_total_tokens)))
        nz_tot, el_tot = 0.0, 0.0
        uniques: list[int] = [0, 0, 0, 0]
        for k_i, (tbl, acc) in enumerate(zip(tbls, accs)):
            if acc is None:
                continue
            u_ids, g_u, c_u = acc
            n_u = int(u_ids.size(0))
            uniques[k_i] = n_u
            for c0 in range(0, n_u, SR4_SPARSE_UPDATE_CHUNK):
                c1 = min(n_u, c0 + SR4_SPARSE_UPDATE_CHUNK)
                ids_c = u_ids[c0:c1]
                w_old = tbl.index_select(0, ids_c)
                cnt_c = torch.maximum(c_u[c0:c1], c_u.new_ones(())).unsqueeze(-1)
                g_mean = (g_u[c0:c1].float() * tok_scale) / cnt_c
                step_d = torch.maximum(
                    torch.minimum(-lr_eff * g_mean, g_mean.new_full((), SR6_SPARSE_STEP_CLIP)),
                    g_mean.new_full((), -SR6_SPARSE_STEP_CLIP),
                )
                w_new = (w_old.float() * wd_keep + step_d).to(w_old.dtype)
                nz_tot += float((w_new != w_old).sum().item())
                el_tot += float(w_new.numel())
                tbl.index_copy_(0, ids_c, w_new)
        nz_frac = nz_tot / max(1.0, el_tot)
        self._last_uniques = uniques
        self._last_nonzero_upd_frac = nz_frac
        return {
            "unique_rows": float(sum(uniques)),
            "unique_rows_bi": float(uniques[0]),
            "unique_rows_tri": float(uniques[1]),
            "unique_rows_4g": float(uniques[2]),
            "unique_rows_skip": float(uniques[3]),
            "nonzero_upd_frac": nz_frac,
        }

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
            "rms_invariant_l2": float(1.0 if self.rms_invariant_l2 else 0.0),
            "in_lambda_bi": round(float(self.in_lambda_bi.item()), 5),
            "in_lambda_tri": round(float(self.in_lambda_tri.item()), 5),
            "in_lambda_4g": round(float(self.in_lambda_4g.item()), 5),
            "in_lambda_skip": round(float(self.in_lambda_skip.item()), 5),
            "gate_x0_bias_bi": round(float(self.gate_proj_x0.bias[0].item()), 5),
            "gate_x0_bias_tri": round(float(self.gate_proj_x0.bias[1].item()), 5),
            "gate_l2_bias_4g": round(float(self.gate_proj_l2.bias[0].item()), 5),
            "gate_l2_bias_skip": round(float(self.gate_proj_l2.bias[1].item()), 5),
            "gate_x0_w_rms": round(float(self.gate_proj_x0.weight.float().pow(2).mean().sqrt().item()), 6),
            "gate_l2_w_rms": round(float(self.gate_proj_l2.weight.float().pow(2).mean().sqrt().item()), 6),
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

    @torch.no_grad()
    def verify_bos_isolation(self, bos_token_id: int = SR4_SPARSE_VALID_VOCAB - 1) -> float:
        """Verify exact `0.0` cross-doc leakage across `<BOS>` on ALL 4 orders (`bi, tri, 4g, skip-bi`)."""
        tbls = self._ensure_tables(self.in_lambda_bi.device)
        dev = tbls[0].device
        was_zero = all(float(t[:64].abs().max().item()) == 0.0 for t in tbls)
        if was_zero:
            g = torch.Generator(device=dev).manual_seed(42)
            for t in tbls:
                t.normal_(0.0, 0.25, generator=g)
        seq_a = torch.tensor([[10, 20, 30, 40, bos_token_id, 50, 60, 70, 80]], device=dev, dtype=torch.long)
        seq_b = torch.tensor([[99, 88, 77, 66, bos_token_id, 50, 60, 70, 80]], device=dev, dtype=torch.long)
        doc_a = torch.cumsum((seq_a == int(bos_token_id)).to(torch.int32), dim=1)
        doc_b = torch.cumsum((seq_b == int(bos_token_id)).to(torch.int32), dim=1)
        r_a = self.gather_four_orders(seq_a, doc_a, eval_mode=True)
        r_b = self.gather_four_orders(seq_b, doc_b, eval_mode=True)
        max_leak = 0.0
        for ta, tb in zip(r_a, r_b):
            max_leak = max(max_leak, float((ta[:, 4:] - tb[:, 4:]).abs().max().item()))
            max_leak = max(max_leak, float(ta[:, 4].abs().max().item()))
        if was_zero:
            for t in tbls:
                t.zero_()
        return max_leak


@torch.no_grad()
def collect_engram4_gate_diag(model: Any, x_val: Tensor, device: torch.device) -> dict[str, float] | None:
    """Measure learned per-order gate distributions at `x0` (`bi, tri`) and `L2` (`4g, skip`) on validation tokens."""
    sp = getattr(model, "sparse_table", None)
    if not isinstance(sp, AtgEngramL2FourOrderSparseTable):
        return None
    was_train = model.training
    model.eval()
    try:
        xb = x_val[: min(4, int(x_val.size(0)))].to(device=device, dtype=torch.long).clamp(0, int(model.cfg.readout_cfg.vocab_size) - 1)
        doc_ids = torch.cumsum((xb == int(model.cfg.bos_token_id)).to(torch.int32), dim=1)
        x0_base, x_l2 = model.capture_engram_gate_inputs(xb)
        _, _, r_4g, r_sk = sp.gather_four_orders(xb, doc_ids, eval_mode=True)
        x_l2_out = sp.inject_l2(x_l2, r_4g, r_sk, doc_ids=doc_ids)
        l2_in_rms = float(x_l2.float().pow(2).mean(dim=-1).sqrt().mean().item())
        l2_out_rms = float(x_l2_out.float().pow(2).mean(dim=-1).sqrt().mean().item())
        sc_bi, sc_tri, g_x0 = sp._compute_pair_scales(x0_base, sp.gate_proj_x0, sp.in_lambda_bi, sp.in_lambda_tri)
        sc_4g, sc_sk, g_l2 = sp._compute_pair_scales(complex_rms_norm_torch(x_l2), sp.gate_proj_l2, sp.in_lambda_4g, sp.in_lambda_skip)
        out: dict[str, float] = {
            "rms_invariant_l2": float(1.0 if sp.rms_invariant_l2 else 0.0),
            "l2_rms_in": round(l2_in_rms, 5),
            "l2_rms_out": round(l2_out_rms, 5),
            "l2_rms_ratio": round(l2_out_rms / max(1.0e-12, l2_in_rms), 6),
        }
        for nm, g_t, sc_t, lam in (
            ("bi", g_x0[..., 0], sc_bi, sp.in_lambda_bi),
            ("tri", g_x0[..., 1], sc_tri, sp.in_lambda_tri),
            ("4g", g_l2[..., 0], sc_4g, sp.in_lambda_4g),
            ("skip", g_l2[..., 1], sc_sk, sp.in_lambda_skip),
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


# ==============================================================================
# Active `s = 2` Super-Token `4H CPLM` (`SR-9b`) & Zero-Target-Leakage Audit
# ==============================================================================
def _tst_s2_cplm_probs_eager(
    q_c: Tensor,
    k_c: Tensor,
    tok_pair: tuple[Tensor, Tensor, Tensor],
    y_p1: Tensor,
    doc_sup: Tensor,
    gates_4h: tuple[Tensor, Tensor, Tensor, Tensor],
) -> tuple[Tensor, Tensor]:
    """Compute strictly causal (`s < t`) `s=2` super-token `4H CPLM` `(p_copy_tgt, g_tot)` (`6` args <= 8)."""
    tok_a, tok_b, same_pair = tok_pair
    g_tot, w_4h, gam_c, eps_c = gates_4h
    bsz, n_h, t_sup, d_c = q_c.shape
    t_idx = torch.arange(t_sup, device=q_c.device)
    valid = (t_idx[None, :] < t_idx[:, None]).unsqueeze(0) & (doc_sup[:, :, None] == doc_sup[:, None, :])

    qf = q_c.reshape(bsz * n_h, t_sup, d_c)
    kf = k_c.reshape(bsz * n_h, t_sup, d_c)
    r = torch.bmm(qf, kf.transpose(1, 2)).float().view(bsz, n_h, t_sup, t_sup)
    u_aa = 0.5 * r * (1.0 + r)
    s = u_aa * u_aa
    s2 = s * s
    w = s2 + gam_c.float().view(1, n_h, 1, 1) * (s2 * s2)
    w_m = torch.where(valid.unsqueeze(1), w, w.new_zeros(()))
    z_c = torch.maximum(w_m.sum(dim=-1, keepdim=True) + eps_c.float().view(1, n_h, 1, 1), w_m.new_full((), W110_CUDA_SAFE_DIV_FLOOR))
    al_h = w_m / z_c  # (B, 4, T_sup, T_sup)
    alpha_bar = (w_4h.permute(0, 2, 1).unsqueeze(-1) * al_h).sum(dim=1)  # (B, T_sup, T_sup)

    sp_k = same_pair[:, None, :]
    m_a = (tok_a[:, None, :] == y_p1[:, :, None]) & valid & sp_k
    m_b = (tok_b[:, None, :] == y_p1[:, :, None]) & valid
    w_b = torch.where(sp_k, alpha_bar.new_full((), 0.5), alpha_bar.new_ones(()))
    hit_w = 0.5 * m_a.float() + w_b * m_b.float()
    p_copy_tgt = (alpha_bar * hit_w).sum(dim=-1)
    return p_copy_tgt, g_tot


_tst_s2_cplm_probs_compiled = torch.compile(_tst_s2_cplm_probs_eager, dynamic=False)


def _compute_tst_s2_cplm_qk_and_gates(copy_head: Any, xc_sup: Tensor, doc_sup: Tensor) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor, Tensor, Tensor]]:
    bsz, t_sup, d_r = xc_sup.shape
    dt = xc_sup.dtype
    xf = xc_sup.to(copy_head.q_copy_proj.dtype)
    q_raw = F.linear(xf, copy_head.q_copy_proj.reshape(4 * copy_head.d_copy, d_r)).view(bsz, t_sup, 4, copy_head.d_copy).transpose(1, 2)
    k_raw = F.linear(xf, copy_head.k_copy_proj.reshape(4 * copy_head.d_copy, d_r)).view(bsz, t_sup, 4, copy_head.d_copy).transpose(1, 2)
    qf, kf = q_raw.float(), k_raw.float()
    q_n = (qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt)
    k_n = (kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(dt)
    k_s = torch.stack([_causal_half_shift(k_n[:, h_i], doc_sup, int(copy_head.head_shifts[h_i])) for h_i in range(4)], dim=1).contiguous()

    g_raw = copy_head.copy_gate_proj(xc_sup.to(copy_head.copy_gate_proj.weight.dtype)).float().squeeze(-1) + copy_head.copy_gate_bias.float()
    g_tot = rational_sigmoid_01_torch(g_raw)
    sp_raw = copy_head.copy_split_proj(xc_sup.to(copy_head.copy_split_proj.weight.dtype)).float()[..., :4] + copy_head.copy_split_bias.float()[:4]
    u_4h = rational_sigmoid_01_torch(sp_raw) + SR6_SIMPLEX_EPS
    w_4h = u_4h / u_4h.sum(dim=-1, keepdim=True)
    vr = copy_head.copy_vac_raw.float()
    eps_c = SR2_COPY_VAC_EPS + SR2_COPY_VAC_SCALE * (vr * vr / (1.0 + vr * vr))
    gam_c = copy_head.copy_gamma_raw.float() * copy_head.copy_gamma_raw.float()
    return q_n.contiguous(), k_s, (g_tot, w_4h, gam_c, eps_c)


def forward_tst_s2_cplm_blended_loss(
    copy_head: Any,
    readout: AtgSampledFlatHomodyneReadout,
    xc_sup: Tensor,
    raw_pair: tuple[Tensor, Tensor, Tensor, int],
) -> Tensor:
    """Compute strictly causal `s=2` super-token `4H CPLM` blended loss against `y_p1 = x[i1_t + 1]` (`4` args <= 8)."""
    tokens, y_p1, doc_raw, offset = raw_pair
    off = int(offset) & 1
    t_sup = int(xc_sup.size(1))
    end = off + 2 * t_sup
    tok_a = tokens[:, off:end:2].contiguous()
    tok_b = tokens[:, off + 1 : end : 2].contiguous()
    doc_a = doc_raw[:, off:end:2]
    doc_sup = doc_raw[:, off + 1 : end : 2].contiguous()
    same_pair = (doc_a == doc_sup).contiguous()

    nll_vocab, p_vocab_det, valid_tok = readout.forward_per_token_nll_and_prob(xc_sup, y_p1, eval_mode=False)
    q_c, k_c, gates_4h = _compute_tst_s2_cplm_qk_and_gates(copy_head, xc_sup, doc_sup)
    can_c = bool(xc_sup.is_cuda and (not torch.compiler.is_compiling()) and torch._C._len_torch_dispatch_stack() == 0)
    fn = _tst_s2_cplm_probs_compiled if can_c else _tst_s2_cplm_probs_eager
    p_copy_tgt, g_tot = fn(q_c, k_c, (tok_a, tok_b, same_pair), y_p1, doc_sup, gates_4h)

    g_flat = g_tot.reshape(-1)
    pc_flat = p_copy_tgt.reshape(-1)
    p_mix = torch.maximum((1.0 - g_flat) * p_vocab_det + g_flat * pc_flat + SR2_COPY_PROB_FLOOR, p_vocab_det.new_full((), SR2_COPY_PROB_FLOOR))
    r_vocab = ((1.0 - g_flat) * p_vocab_det / p_mix).detach()
    loss_tok = (-torch.log(p_mix)) + r_vocab * (nll_vocab - nll_vocab.detach())
    vf = valid_tok.float()
    return (loss_tok * vf).sum() / torch.maximum(vf.sum(), vf.new_ones(()))


@torch.no_grad()
def verify_tst_cplm_zero_target_leakage(model: Any, bos_token_id: int = SR4_SPARSE_VALID_VOCAB - 1) -> dict[str, float]:
    """Prove `tst_cplm_target_leak_max == 0.0`: perturbing `x[i1_t+1]` or `x[i1_t+2]` has `0.0` effect on `s=2` `p_copy(t)`."""
    dev = next(model.parameters()).device
    v_lim = min(1000, int(model.cfg.readout_cfg.vocab_size) - 2)
    gen = torch.Generator(device=dev).manual_seed(909)
    was_train = model.training
    model.eval()
    max_p_leak, max_g_leak, max_p_val = 0.0, 0.0, 0.0
    try:
        for off in (0, 1):
            seq = torch.randint(10, max(20, v_lim), (2, 64), device=dev, dtype=torch.long, generator=gen)
            seq[:, 20] = int(bos_token_id)
            seq[:, 41] = int(bos_token_id)
            t_sup = (int(seq.size(1)) - 2) // 2
            end = off + 2 * t_sup
            # Evaluate copy probability for fixed probe vocab IDs (constant across perturbation).
            probe_y = seq[:, off + 1 : end : 2].clone()
            h_base, doc_raw = model.forward_features_tst_s2(seq, offset=off, eval_mode=True)
            hf = h_base.float()
            xc_b = (hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(h_base.dtype)
            doc_sup = doc_raw[:, off + 1 : end : 2]
            same_p = doc_raw[:, off:end:2] == doc_sup
            q_b, k_b, g4_b = _compute_tst_s2_cplm_qk_and_gates(model.copy_head, xc_b, doc_sup)
            p_b, gt_b = _tst_s2_cplm_probs_eager(q_b, k_b, (seq[:, off:end:2], seq[:, off + 1 : end : 2], same_p), probe_y, doc_sup, g4_b)
            max_p_val = max(max_p_val, float(p_b.max().item()))
            for t_check in (5, 12, 22):
                i1 = off + 2 * t_check + 1
                if i1 + 2 >= seq.size(1):
                    continue
                seq_p = seq.clone()
                seq_p[:, i1 + 1] = (seq_p[:, i1 + 1] + 7) % max(11, v_lim)
                seq_p[:, i1 + 2] = (seq_p[:, i1 + 2] + 13) % max(11, v_lim)
                h_p, doc_p = model.forward_features_tst_s2(seq_p, offset=off, eval_mode=True)
                hpf = h_p.float()
                xc_p = (hpf * torch.rsqrt((hpf * hpf).sum(dim=-1, keepdim=True) + W110_CUDA_NORM_EPS)).to(h_p.dtype)
                ds_p = doc_p[:, off + 1 : end : 2]
                sp_p = doc_p[:, off:end:2] == ds_p
                q_p, k_p, g4_p = _compute_tst_s2_cplm_qk_and_gates(model.copy_head, xc_p, ds_p)
                p_p, gt_p = _tst_s2_cplm_probs_eager(q_p, k_p, (seq_p[:, off:end:2], seq_p[:, off + 1 : end : 2], sp_p), probe_y, ds_p, g4_p)
                max_p_leak = max(max_p_leak, float((p_b[:, : t_check + 1] - p_p[:, : t_check + 1]).abs().max().item()))
                max_g_leak = max(max_g_leak, float((gt_b[:, : t_check + 1] - gt_p[:, : t_check + 1]).abs().max().item()))
    finally:
        model.train(was_train)
    return {
        "tst_cplm_target_leak_max": max_p_leak,
        "tst_cplm_gate_leak_max": max_g_leak,
        "tst_cplm_max_prob_le_1": round(max_p_val, 6),
    }


__all__ = [
    "SR9_ARMS",
    "SR10_ARMS",
    "SR_ENGRAM4_ARMS",
    "SR_ENGRAM4_RMS_N1_ARMS",
    "SR9_ENGRAM_INJECT_AFTER_LAYER",
    "AtgEngramL2FourOrderSparseTable",
    "apply_rms_invariant_l2_fusion",
    "collect_engram4_gate_diag",
    "compute_engram4_bos_isolated_sign_hashes",
    "forward_tst_s2_cplm_blended_loss",
    "resolve_engram4_dims",
    "verify_tst_cplm_zero_target_leakage",
]
