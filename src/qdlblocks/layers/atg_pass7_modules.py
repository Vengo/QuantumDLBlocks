r"""Speedrun Pass 7 Modules: `2:1` Local GQA, Uncapped Split-Gated Sparse (`6M×384`×2), & Leak-Free Quadrature `TST`.

When to Use This Building Block:
- `SR-7a` (TPU `W136 K1` Flagship port):
  1. `AtgRealGQAProj`: `2:1` Local GQA (`q_proj (d_attn, d_real)`, `kv_proj (2, n_kv*d_rh, d_real)`) on the
     6 local `SSSL W=256` layers (`L0, 1, 2, 4, 5, 6`), hitting `512×512` & `256×256` short-side Grams in `ANVIL2`.
  2. `AtgUncappedSplitGatedSparseTable`: Disjoint `6M×384` bigram + `6M×384` trigram BF16 zero-state tables
     (`9.000 GiB` iso-VRAM, `0` cross-order collision, `raw_sgd` + `±1` signs) with uncapped per-token algebraic
     gating `in_lambda * (0.2 + 1.6 * rational_sigmoid_01(W @ x0 + b))`.
- `SR-7b` (Clean 1-Var Leak-Free Quadrature `TST`, `s=2 -> s=1` @ `tau=0.35`):
  - Exact skew-symmetric `90°` real quadrature pairing `J(v) = (-v_1, v_0, ...)` AFTER token-level sparse + `8×VE`,
    static `T_sup = (T - 2) // 2 = 1023` with alternating parity `offset in {0, 1}`, `<BOS>`-isolated pairing,
    stride-`2` RoPE, half local window (`W=128`), and strictly future causal targets `x[i1+1]` & `x[i1+2]`.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from qdlblocks.layers.atg_pass4_sparse import (
    SR4_SPARSE_LR_DEFAULT,
    SR4_SPARSE_PER_HIT_WD,
    SR4_SPARSE_UPDATE_CHUNK,
    SR4_SPARSE_VALID_VOCAB,
    SR6_SPARSE_IN_LAMBDA_INIT,
    SR6_SPARSE_NUM_ROWS_6M,
    SR6_SPARSE_STEP_CLIP,
    build_gpt2_case_canon_lut,
    compute_bos_isolated_ngram_sign_hashes,
)
from qdlblocks.layers.wave110_cuda_primitives import rational_sigmoid_01_torch

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
SR7_SPARSE_GATE_LO: float = 0.2
SR7_SPARSE_GATE_SPAN: float = 1.6
SR7_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
SR7_TST_SWITCH_TAU: float = 0.35
SR7_SAMPLED_SWITCH_TAU: float = 0.96
SR7_LOCAL_WINDOW_SIZE: int = 256
SR7_LOCAL_GQA_KV_HEADS: int = 2
SR7_ARMS: tuple[str, ...] = ("sr7a_w136_k1_sssl_gqa_split", "sr7b_tst_s2_to_s1")
SR7_SPLIT_SPARSE_ARMS: tuple[str, ...] = ("sr7a_w136_k1_sssl_gqa_split", "sr7b_tst_s2_to_s1", "sr8b_sr7b_repaired_decoupled_cplm", "sr9b_tst_s2_active_cplm")
SR_TST_ARMS: tuple[str, ...] = ("sr7b_tst_s2_to_s1", "sr8a_sr6b_tst_tau25", "sr8b_sr7b_repaired_decoupled_cplm", "sr9b_tst_s2_active_cplm")
SR8_ARMS: tuple[str, ...] = ("sr8a_sr6b_tst_tau25", "sr8b_sr7b_repaired_decoupled_cplm")
SR8A_TST_SWITCH_TAU: float = 0.25
SR8B_COPY_PLATEAU_END_TAU: float = 0.50


class AtgRealGQAProj(nn.Module):
    """`2:1` Local GQA real projection (`q_proj (d_attn, d_real)`, `kv_proj (2, n_kv*d_rh, d_real)`)."""

    def __init__(self, d_real: int, d_attn: int, n_heads: int, n_kv_heads: int, dtype: torch.dtype) -> None:
        super().__init__()
        if int(n_heads) % int(n_kv_heads) != 0:
            raise ValueError(f"n_heads={n_heads} must be divisible by n_kv_heads={n_kv_heads}")
        self.d_real = int(d_real)
        self.d_attn = int(d_attn)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.d_real_h = self.d_attn // self.n_heads
        self.d_kv = self.n_kv_heads * self.d_real_h
        self.g_rep = self.n_heads // self.n_kv_heads
        self.q_proj = nn.Parameter(torch.empty((self.d_attn, self.d_real), dtype=dtype))
        self.kv_proj = nn.Parameter(torch.empty((2, self.d_kv, self.d_real), dtype=dtype))

    def project_raw(self, h: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Project `(q_flat [d_attn], k_flat [d_kv], v_flat [d_kv])` pre-`Canon-B` & pre-GQA repeat."""
        dt = h.dtype
        q_f = F.linear(h, self.q_proj.to(dt))
        kv_f = F.linear(h, self.kv_proj.reshape(2 * self.d_kv, self.d_real).to(dt))
        k_f, v_f = kv_f.split(self.d_kv, dim=-1)
        return q_f, k_f, v_f

    def forward(self, h: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        bsz, seq_t, _ = h.shape
        q_f, k_f, v_f = self.project_raw(h)
        q = q_f.reshape(bsz, seq_t, self.n_heads, self.d_real_h)
        k = k_f.reshape(bsz, seq_t, self.n_kv_heads, self.d_real_h).repeat_interleave(self.g_rep, dim=2)
        v = v_f.reshape(bsz, seq_t, self.n_kv_heads, self.d_real_h).repeat_interleave(self.g_rep, dim=2)
        return q, k, v

    @torch.no_grad()
    def qkv_grad_norms(self) -> tuple[float, float, float] | None:
        if self.q_proj.grad is None or self.kv_proj.grad is None:
            return None
        return (
            float(self.q_proj.grad.float().norm().item()),
            float(self.kv_proj.grad[0].float().norm().item()),
            float(self.kv_proj.grad[1].float().norm().item()),
        )


def _merge_sparse_accum_bf16(
    acc: tuple[Tensor, Tensor, Tensor] | None,
    ids: Tensor,
    grads_bf16: Tensor,
    d_col: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Deduplicated in-place BF16 gradient + hit-count accumulation (`4` args <= 8)."""
    u_ids, inv = torch.unique(ids, return_inverse=True)
    n_u = int(u_ids.size(0))
    g_u = torch.zeros((n_u, d_col), device=grads_bf16.device, dtype=torch.bfloat16)
    g_u.index_add_(0, inv, grads_bf16)
    c_u = torch.zeros((n_u,), device=grads_bf16.device, dtype=torch.float32)
    c_u.index_add_(0, inv, torch.ones((int(inv.size(0)),), device=grads_bf16.device, dtype=torch.float32))
    if acc is None:
        return u_ids, g_u, c_u
    cat_ids = torch.cat((acc[0], u_ids), dim=0)
    cat_g = torch.cat((acc[1], g_u), dim=0)
    cat_c = torch.cat((acc[2], c_u), dim=0)
    m_ids, m_inv = torch.unique(cat_ids, return_inverse=True)
    n_m = int(m_ids.size(0))
    m_g = torch.zeros((n_m, d_col), device=cat_g.device, dtype=torch.bfloat16)
    m_g.index_add_(0, m_inv, cat_g)
    m_c = torch.zeros((n_m,), device=cat_g.device, dtype=torch.float32)
    m_c.index_add_(0, m_inv, cat_c)
    return m_ids, m_g, m_c


class _SplitZeroStateGatherFn(torch.autograd.Function):
    """Gather disjoint `(B, T, d_half)` bigram & trigram slices outside dense AdamW and buffer active grads."""

    @staticmethod
    def forward(
        ctx: Any,
        dummy_scale: Tensor,
        tables: tuple[Tensor, Tensor],
        idx_s_bi: tuple[Tensor, Tensor],
        idx_s_tri: tuple[Tensor, Tensor],
        owner: Any,
    ) -> tuple[Tensor, Tensor]:
        t_bi, t_tri = tables
        idx_bi, s_bi = idx_s_bi
        idx_tri, s_tri = idx_s_tri
        bsz, seq_t = idx_bi.shape
        d_h = int(t_bi.size(1))
        e_bi = t_bi.index_select(0, idx_bi.reshape(-1)).view(bsz, seq_t, d_h) * s_bi.to(t_bi.dtype).unsqueeze(-1)
        e_tri = t_tri.index_select(0, idx_tri.reshape(-1)).view(bsz, seq_t, d_h) * s_tri.to(t_tri.dtype).unsqueeze(-1)
        ctx.save_for_backward(idx_bi, s_bi, idx_tri, s_tri)
        ctx.owner = owner
        ds = dummy_scale.to(e_bi.dtype)
        return e_bi * ds, e_tri * ds

    @staticmethod
    def backward(ctx: Any, grad_bi: Tensor, grad_tri: Tensor) -> tuple[Tensor | None, ...]:
        idx_bi, s_bi, idx_tri, s_tri = ctx.saved_tensors
        owner: AtgUncappedSplitGatedSparseTable = ctx.owner
        if owner.record_grads:
            d_h = int(grad_bi.size(-1))
            sb_f, st_f = s_bi.reshape(-1), s_tri.reshape(-1)
            mb_f, mt_f = sb_f != 0, st_f != 0
            if mb_f.any():
                gb = (grad_bi.detach().reshape(-1, d_h)[mb_f] * sb_f[mb_f].to(grad_bi.dtype).unsqueeze(-1)).to(torch.bfloat16)
                owner.accumulate_split_grads_bf16("bi", idx_bi.reshape(-1)[mb_f], gb)
            if mt_f.any():
                gt = (grad_tri.detach().reshape(-1, d_h)[mt_f] * st_f[mt_f].to(grad_tri.dtype).unsqueeze(-1)).to(torch.bfloat16)
                owner.accumulate_split_grads_bf16("tri", idx_tri.reshape(-1)[mt_f], gt)
        return None, None, None, None, None


class AtgUncappedSplitGatedSparseTable(nn.Module):
    """Disjoint `6M×384` bigram + `6M×384` trigram zero-state `raw_sgd` table with uncapped per-token algebraic gating."""

    def __init__(
        self,
        d_real: int,
        num_rows: int = SR6_SPARSE_NUM_ROWS_6M,
        sparse_lr: float = SR4_SPARSE_LR_DEFAULT,
        per_hit_wd: float = SR4_SPARSE_PER_HIT_WD,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if int(d_real) % 2 != 0:
            raise ValueError(f"d_real={d_real} must be even for split bigram/trigram channels")
        self.d_real = int(d_real)
        self.d_half = self.d_real // 2
        self.num_rows = int(num_rows)
        self.sparse_lr = float(sparse_lr)
        self.per_hit_wd = float(per_hit_wd)
        self.table_dtype = dtype
        self.opt_mode = "raw_sgd"
        self.record_grads: bool = True

        lut, n_canon = build_gpt2_case_canon_lut()
        self.num_case_canon_tokens = int(n_canon)
        self.register_buffer("case_lut", lut, persistent=False)
        self.register_buffer("table_bi", torch.empty((0, self.d_half), dtype=dtype), persistent=False)
        self.register_buffer("table_tri", torch.empty((0, self.d_half), dtype=dtype), persistent=False)
        self.register_buffer("dummy_one", torch.ones((), dtype=torch.float32), persistent=False)

        # Per-token uncapped gate: in_lambda_{bi,tri} * (0.2 + 1.6 * rat_sig(W @ x0 + b)) == 1.0 at Step 0.
        self.gate_proj = nn.Linear(self.d_real, 2, bias=True, dtype=dtype)
        self.in_lambda_bi = nn.Parameter(torch.full((), SR6_SPARSE_IN_LAMBDA_INIT, dtype=torch.float32))
        self.in_lambda_tri = nn.Parameter(torch.full((), SR6_SPARSE_IN_LAMBDA_INIT, dtype=torch.float32))
        with torch.no_grad():
            self.gate_proj.weight.zero_()
            self.gate_proj.bias.zero_()

        self._acc_bi: tuple[Tensor, Tensor, Tensor] | None = None
        self._acc_tri: tuple[Tensor, Tensor, Tensor] | None = None
        self._last_unique_bi: int = 0
        self._last_unique_tri: int = 0
        self._last_nonzero_upd_frac: float = 0.0

    def _ensure_tables(self, device: torch.device) -> tuple[Tensor, Tensor]:
        if self.table_bi.size(0) != self.num_rows or self.table_bi.device != device:
            self.table_bi = torch.zeros((self.num_rows, self.d_half), device=device, dtype=self.table_dtype)
        if self.table_tri.size(0) != self.num_rows or self.table_tri.device != device:
            self.table_tri = torch.zeros((self.num_rows, self.d_half), device=device, dtype=self.table_dtype)
        return self.table_bi, self.table_tri

    def clear_pending_grads(self) -> None:
        self._acc_bi = None
        self._acc_tri = None

    @torch.no_grad()
    def accumulate_split_grads_bf16(self, which: str, ids: Tensor, grads_bf16: Tensor) -> None:
        if which == "bi":
            self._acc_bi = _merge_sparse_accum_bf16(self._acc_bi, ids, grads_bf16, self.d_half)
        else:
            self._acc_tri = _merge_sparse_accum_bf16(self._acc_tri, ids, grads_bf16, self.d_half)

    def compute_gate_scales(self, x0_base: Tensor | None, shape_bt: tuple[int, int], device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        """Return `(scale_bi, scale_tri, g_tok)` with `g_tok in (0.2, 1.8)` and uncapped `in_lambda`."""
        if x0_base is None:
            g_tok = torch.ones((shape_bt[0], shape_bt[1], 2), device=device, dtype=torch.float32)
        else:
            g_raw = F.linear(x0_base.to(self.gate_proj.weight.dtype), self.gate_proj.weight).float() + self.gate_proj.bias.float()
            g_tok = SR7_SPARSE_GATE_LO + SR7_SPARSE_GATE_SPAN * rational_sigmoid_01_torch(g_raw)
        s_bi = self.in_lambda_bi.float() * g_tok[..., 0:1]
        s_tri = self.in_lambda_tri.float() * g_tok[..., 1:2]
        return s_bi, s_tri, g_tok

    def forward(
        self,
        idx: Tensor,
        doc_ids: Tensor,
        eval_mode: bool = False,
        x0_base: Tensor | None = None,
    ) -> Tensor:
        """Return `<BOS>`-isolated `(B, T, d_real)` split-gated `[bi_384, tri_384]` residual to add to `x0`."""
        t_bi, t_tri = self._ensure_tables(idx.device)
        idx_bi, _, s_bi, idx_tri, _, s_tri = compute_bos_isolated_ngram_sign_hashes(idx, doc_ids, self.case_lut, self.num_rows)
        bsz, seq_t = idx_bi.shape
        if eval_mode or (not torch.is_grad_enabled()):
            raw_bi = t_bi.index_select(0, idx_bi.reshape(-1)).view(bsz, seq_t, self.d_half) * s_bi.to(t_bi.dtype).unsqueeze(-1)
            raw_tri = t_tri.index_select(0, idx_tri.reshape(-1)).view(bsz, seq_t, self.d_half) * s_tri.to(t_tri.dtype).unsqueeze(-1)
        else:
            dummy = (self.in_lambda_bi + self.in_lambda_tri) * 0.0 + self.dummy_one
            raw_bi, raw_tri = _SplitZeroStateGatherFn.apply(dummy, (t_bi, t_tri), (idx_bi, s_bi), (idx_tri, s_tri), self)
        sc_bi, sc_tri, _ = self.compute_gate_scales(x0_base, (bsz, seq_t), idx.device)
        dt = raw_bi.dtype
        return torch.cat((raw_bi * sc_bi.to(dt), raw_tri * sc_tri.to(dt)), dim=-1)

    @torch.no_grad()
    def _apply_one_table_step(
        self,
        tbl: Tensor,
        acc: tuple[Tensor, Tensor, Tensor] | None,
        lr_eff: float,
        tok_scale: float,
    ) -> tuple[int, float, float]:
        if acc is None:
            return 0, 0.0, 0.0
        u_ids, g_u, c_u = acc
        wd_keep = 1.0 - float(self.per_hit_wd)
        n_u = int(u_ids.size(0))
        nz_cnt, tot_el = 0.0, 0.0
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
            nz_cnt += float((w_new != w_old).sum().item())
            tot_el += float(w_new.numel())
            tbl.index_copy_(0, ids_c, w_new)
        return n_u, nz_cnt, tot_el

    @torch.no_grad()
    def apply_pending_step(self, lr_mult: float, step_total_tokens: int = 16_384) -> dict[str, float]:
        """Apply chunked zero-state `raw_sgd` + per-hit WD (`0.001`) independently to `table_bi` and `table_tri`."""
        acc_bi, acc_tri = self._acc_bi, self._acc_tri
        self._acc_bi, self._acc_tri = None, None
        if acc_bi is None and acc_tri is None:
            return {"unique_rows": 0.0, "unique_rows_bi": 0.0, "unique_rows_tri": 0.0, "nonzero_upd_frac": 0.0}
        dev = acc_bi[0].device if acc_bi is not None else acc_tri[0].device  # type: ignore[index]
        t_bi, t_tri = self._ensure_tables(dev)
        lr_eff = float(self.sparse_lr) * float(lr_mult)
        tok_scale = float(max(1, int(step_total_tokens)))
        n_bi, nz_bi, el_bi = self._apply_one_table_step(t_bi, acc_bi, lr_eff, tok_scale)
        n_tri, nz_tri, el_tri = self._apply_one_table_step(t_tri, acc_tri, lr_eff, tok_scale)
        nz_frac = (nz_bi + nz_tri) / max(1.0, el_bi + el_tri)
        self._last_unique_bi = n_bi
        self._last_unique_tri = n_tri
        self._last_nonzero_upd_frac = nz_frac
        return {
            "unique_rows": float(n_bi + n_tri),
            "unique_rows_bi": float(n_bi),
            "unique_rows_tri": float(n_tri),
            "nonzero_upd_frac": nz_frac,
        }

    @torch.no_grad()
    def inspect_stats(self, sample_rows: int = 65_536) -> dict[str, float]:
        t_bi, t_tri = self._ensure_tables(self.in_lambda_bi.device)
        n_r = int(t_bi.size(0))
        stride = max(1, n_r // max(1, int(sample_rows)))
        sub_bi, sub_tri = t_bi[::stride].float(), t_tri[::stride].float()
        rms_bi = (sub_bi * sub_bi).mean(dim=-1).sqrt()
        rms_tri = (sub_tri * sub_tri).mean(dim=-1).sqrt()
        nz_bi, nz_tri = rms_bi > 0.0, rms_tri > 0.0
        tot_bytes = float(t_bi.numel() * t_bi.element_size() + t_tri.numel() * t_tri.element_size())
        return {
            "num_rows_per_table": float(n_r),
            "d_half": float(self.d_half),
            "table_gib": round(tot_bytes / float(1024 ** 3), 3),
            "in_lambda_bi": round(float(self.in_lambda_bi.item()), 5),
            "in_lambda_tri": round(float(self.in_lambda_tri.item()), 5),
            "gate_bias_bi": round(float(self.gate_proj.bias[0].item()), 5),
            "gate_bias_tri": round(float(self.gate_proj.bias[1].item()), 5),
            "gate_weight_rms": round(float(self.gate_proj.weight.float().pow(2).mean().sqrt().item()), 6),
            "table_bi_rms_active": round(float(rms_bi[nz_bi].mean().item()) if nz_bi.any() else 0.0, 6),
            "table_tri_rms_active": round(float(rms_tri[nz_tri].mean().item()) if nz_tri.any() else 0.0, 6),
            "table_max_abs": round(float(max(sub_bi.abs().max().item(), sub_tri.abs().max().item())), 5),
            "touched_bi_frac": round(float(nz_bi.float().mean().item()), 5),
            "touched_tri_frac": round(float(nz_tri.float().mean().item()), 5),
            "last_step_unique_rows_bi": float(self._last_unique_bi),
            "last_step_unique_rows_tri": float(self._last_unique_tri),
            "last_step_nonzero_upd_frac": round(float(self._last_nonzero_upd_frac), 5),
        }

    @torch.no_grad()
    def inspect_split_gate_distribution(self, x0_sample: Tensor) -> dict[str, float]:
        """Evaluate per-token split gate `g_tok in (0.2, 1.8)` & uncapped effective scale stats on `x0_sample`."""
        sc_bi, sc_tri, g_tok = self.compute_gate_scales(x0_sample, (int(x0_sample.size(0)), int(x0_sample.size(1))), x0_sample.device)
        gb, gt = g_tok[..., 0], g_tok[..., 1]
        return {
            "in_lambda_bi": round(float(self.in_lambda_bi.item()), 5),
            "in_lambda_tri": round(float(self.in_lambda_tri.item()), 5),
            "g_tok_bi_mean": round(float(gb.mean().item()), 5),
            "g_tok_bi_std": round(float(gb.std().item()), 5),
            "g_tok_bi_min": round(float(gb.min().item()), 5),
            "g_tok_bi_max": round(float(gb.max().item()), 5),
            "g_tok_tri_mean": round(float(gt.mean().item()), 5),
            "g_tok_tri_std": round(float(gt.std().item()), 5),
            "g_tok_tri_min": round(float(gt.min().item()), 5),
            "g_tok_tri_max": round(float(gt.max().item()), 5),
            "eff_scale_bi_mean": round(float(sc_bi.mean().item()), 5),
            "eff_scale_tri_mean": round(float(sc_tri.mean().item()), 5),
        }

    @torch.no_grad()
    def verify_bos_isolation(self, bos_token_id: int = SR4_SPARSE_VALID_VOCAB - 1) -> float:
        """Verify exact `0.0` cross-doc leakage across `<BOS>` on both `table_bi` and `table_tri`."""
        t_bi, t_tri = self._ensure_tables(self.in_lambda_bi.device)
        dev = t_bi.device
        was_zero = bool(float(t_bi[:64].abs().max().item()) == 0.0 and float(t_tri[:64].abs().max().item()) == 0.0)
        if was_zero:
            g = torch.Generator(device=dev).manual_seed(42)
            t_bi.normal_(0.0, 0.25, generator=g)
            t_tri.normal_(0.0, 0.25, generator=g)
        seq_a = torch.tensor([[10, 20, 30, 40, bos_token_id, 50, 60, 70]], device=dev, dtype=torch.long)
        seq_b = torch.tensor([[99, 88, 77, 66, bos_token_id, 50, 60, 70]], device=dev, dtype=torch.long)
        doc_a = torch.cumsum((seq_a == int(bos_token_id)).to(torch.int32), dim=1)
        doc_b = torch.cumsum((seq_b == int(bos_token_id)).to(torch.int32), dim=1)
        out_a = self.forward(seq_a, doc_a, eval_mode=True)
        out_b = self.forward(seq_b, doc_b, eval_mode=True)
        leak_doc1 = float((out_a[:, 4:] - out_b[:, 4:]).abs().max().item())
        leak_bos = float(out_a[:, 4].abs().max().item())
        if was_zero:
            t_bi.zero_()
            t_tri.zero_()
        return max(leak_doc1, leak_bos)


# ==============================================================================
# Leak-Free Real Quadrature `TST` (`s = 2`) Pairing, Targets, & Leakage Audit
# ==============================================================================
def apply_real_quadrature_j(v: Tensor) -> Tensor:
    """Exact real skew-symmetric `90°` quadrature operator `J(v) = (-v_1, v_0, ...)` (`<v, Jv> == 0`, `||Jv|| == ||v||`)."""
    return torch.stack((-v[..., 1::2], v[..., 0::2]), dim=-1).reshape_as(v)


def pair_tst_s2_tensor(x_tok: Tensor, doc_ids: Tensor, offset: int) -> tuple[Tensor, Tensor]:
    """Pair `(B, T, D)` into static `T_sup = (T - 2) // 2` quadrature super-tokens with `0` cross-`<BOS>` mixing."""
    off = int(offset) & 1
    t_sup = (int(x_tok.size(1)) - 2) // 2
    end = off + 2 * t_sup
    x_a = x_tok[:, off:end:2]
    x_b = x_tok[:, off + 1 : end : 2]
    doc_a = doc_ids[:, off:end:2]
    doc_b = doc_ids[:, off + 1 : end : 2]
    same_pair = doc_a == doc_b
    x_pair = (x_a + apply_real_quadrature_j(x_b)) * SR7_INV_SQRT2
    x_sup = torch.where(same_pair.unsqueeze(-1), x_pair.to(x_tok.dtype), x_b)
    return x_sup.contiguous(), doc_b.contiguous()


def slice_tst_s2_causal_targets(targets: Tensor, doc_ids: Tensor, offset: int) -> tuple[Tensor, Tensor]:
    """Extract strictly future causal targets `(y_p1 = x[i1+1], y_p2 = x[i1+2])` for static `T_sup = (T - 2) // 2`."""
    off = int(offset) & 1
    t_sup = (int(targets.size(1)) - 2) // 2
    end = off + 2 * t_sup
    y_p1 = targets[:, off + 1 : end : 2].contiguous()
    y_p2_raw = targets[:, off + 2 : end + 1 : 2]
    doc_i1 = doc_ids[:, off + 1 : end : 2]
    doc_i2 = doc_ids[:, off + 2 : end + 1 : 2]
    y_p2 = torch.where(doc_i2 == doc_i1, y_p2_raw, y_p2_raw.new_full((), -1)).contiguous()
    return y_p1, y_p2


@torch.no_grad()
def verify_tst_zero_target_leakage(model: Any, bos_token_id: int = SR4_SPARSE_VALID_VOCAB - 1) -> dict[str, float]:
    """Unit test proving exact `0.0` target leakage (`x[i1+1]`, `x[i1+2]`), `<BOS>` isolation, and `J` orthogonality."""
    dev = next(model.parameters()).device
    v_lim = min(1000, int(model.cfg.readout_cfg.vocab_size) - 2)
    gen = torch.Generator(device=dev).manual_seed(777)
    x_probe = torch.randn((2, 32, 2 * int(model.cfg.d_c)), device=dev, dtype=torch.float32, generator=gen)
    jx = apply_real_quadrature_j(x_probe)
    j_ortho_err = float((x_probe * jx).sum(dim=-1).abs().max().item())
    j_norm_err = float((jx.norm(dim=-1) - x_probe.norm(dim=-1)).abs().max().item())

    prev_s2 = bool(getattr(model, "tst_s2_active", False))
    prev_off = int(getattr(model, "tst_s2_offset", 0))
    was_train = model.training
    model.eval()
    max_tgt_leak = 0.0
    max_bos_leak = 0.0
    try:
        for off in (0, 1):
            seq = torch.randint(10, max(20, v_lim), (2, 64), device=dev, dtype=torch.long, generator=gen)
            seq[:, 20] = int(bos_token_id)
            seq[:, 41] = int(bos_token_id)
            h_base, _ = model.forward_features_tst_s2(seq, offset=off, eval_mode=True)
            for t_check in (5, 12, 22):
                i1 = off + 2 * t_check + 1
                if i1 + 2 >= seq.size(1):
                    continue
                seq_p = seq.clone()
                seq_p[:, i1 + 1] = (seq_p[:, i1 + 1] + 7) % max(11, v_lim)
                seq_p[:, i1 + 2] = (seq_p[:, i1 + 2] + 13) % max(11, v_lim)
                h_p, _ = model.forward_features_tst_s2(seq_p, offset=off, eval_mode=True)
                diff = float((h_base[:, : t_check + 1] - h_p[:, : t_check + 1]).abs().max().item())
                max_tgt_leak = max(max_tgt_leak, diff)
            # Cross-<BOS> isolation for both even (pos 20) and odd (pos 41) <BOS> indices:
            seq_b = seq.clone()
            seq_b[:, :20] = (seq_b[:, :20] + 19) % max(11, v_lim)
            h_b, _ = model.forward_features_tst_s2(seq_b, offset=off, eval_mode=True)
            t_after_20 = (20 - off) // 2
            max_bos_leak = max(max_bos_leak, float((h_base[:, t_after_20:] - h_b[:, t_after_20:]).abs().max().item()))
            seq_b2 = seq.clone()
            seq_b2[:, 21:41] = (seq_b2[:, 21:41] + 23) % max(11, v_lim)
            h_b2, _ = model.forward_features_tst_s2(seq_b2, offset=off, eval_mode=True)
            t_start_41 = (41 - off) // 2
            max_bos_leak = max(max_bos_leak, float((h_base[:, t_start_41:] - h_b2[:, t_start_41:]).abs().max().item()))
    finally:
        model.tst_s2_active = prev_s2
        model.tst_s2_offset = prev_off
        model.train(was_train)
    return {
        "tst_target_leak_max": max_tgt_leak,
        "tst_bos_leak_max": max_bos_leak,
        "quadrature_j_ortho_err": round(j_ortho_err, 9),
        "quadrature_j_norm_err": round(j_norm_err, 9),
    }


def compute_sr7_analytical_gflops_per_tok(model: Any, seq_len: int) -> dict[str, float]:
    """Exact `3×fwd` analytical GFLOPs/tok for `SR-7a` (`W136 K1`) & `SR-7b` (`s=2 -> s=1` TST amortized)."""
    from qdlblocks.layers.atg_pass2_modules import SR2_COPY_DIM, SR2_SAMPLED_K
    from qdlblocks.layers.atg_pass6_walsh_cplm import SR6_WALSH_DIM
    from qdlblocks.layers.wave110_cuda_primitives import resolve_w110_window_schedule

    cfg, rc = model.cfg, model.cfg.readout_cfg
    n_l, d_real, d_attn, d_hid = int(cfg.num_layers), 2 * int(cfg.d_c), int(cfg.d_attn), int(cfg.mlp_d_hid)
    n_h = int(cfg.n_heads)
    n_kv = int(cfg.local_gqa_kv_heads) if int(cfg.local_gqa_kv_heads) > 0 else n_h
    d_kv = (d_attn // n_h) * n_kv
    win_sched = resolve_w110_window_schedule(n_l, cfg.window_size, cfg.window_pattern)

    qkv_o_s1, attn_core_s1 = 0.0, 0.0
    for w_sz in win_sched:
        if w_sz > 0 and n_kv < n_h:
            qkv_o_s1 += 2.0 * (float(d_real * d_attn) + 2.0 * float(d_real * d_kv) + float(d_attn * d_real))
        else:
            qkv_o_s1 += 2.0 * (3.0 * float(d_real * d_attn) + float(d_attn * d_real))
        eff_ctx = float(seq_len) * 0.5 if w_sz <= 0 else min(float(seq_len) * 0.5, float(w_sz))
        attn_core_s1 += eff_ctx * 4.0 * float(d_attn)

    mlp_s1 = float(n_l) * (4.0 * float(d_real) * float(d_hid))
    n_ch = float(getattr(model.copy_head, "n_copy_heads", 4)) if model.copy_head is not None else 0.0
    cplm_s1 = n_ch * (4.0 * float(d_real) * float(SR2_COPY_DIM) + float(seq_len) * float(SR2_COPY_DIM))
    walsh_s1 = 2.0 * float(seq_len) * float(SR6_WALSH_DIM) if model.copy_head is not None else 0.0
    n_ph_in = float(min(512, int(cfg.d_c)))
    n_ph_ve = float(min(int(cfg.ve_num_phases), d_attn // 2))
    lifts_fwd = 8.0 * n_ph_in * float(cfg.d_c) + float(cfg.num_ve_banks) * 8.0 * n_ph_ve * float(d_attn // 2)
    if getattr(model.blocks["0"], "canon_a", None) is not None:
        # Canon-A (L*d_real) + Canon-C (L*d_real) + Canon-E (d_real/2), k=4 -> 8 fwd FLOPs/channel/tok.
        lifts_fwd += 8.0 * float(2 * n_l * d_real + (d_real // 2))
    if getattr(model.blocks["0"], "canon_bq", None) is not None:
        # Canon-B (Q: L*d_attn, K+V: 2*(n_loc*d_kv + n_glob*d_attn)) + Canon-D (L*d_hid) + Canon-E0 (d_real/2).
        n_loc = sum(1 for w_sz in win_sched if w_sz > 0 and n_kv < n_h)
        n_glob = n_l - n_loc
        canon_b_ch = n_l * d_attn + 2 * (n_loc * d_kv + n_glob * d_attn)
        lifts_fwd += 8.0 * float(canon_b_ch + n_l * d_hid + (d_real // 2))
    g1_m = getattr(model.blocks["0"], "g1_attn_gate", None)
    if g1_m is not None:
        # G1 low-rank pre-W_o gate (`d_real -> r -> d_attn` across all L layers).
        lifts_fwd += float(n_l) * 2.0 * float(g1_m.rank) * float(d_real + d_attn)
    sp_m = getattr(model, "sparse_table", None)
    if sp_m is not None and getattr(sp_m, "engram_proj_e0", None) is not None:
        # W145 T1 3-depth full-proj Engram: W_e0/W_e2/W_e7 (`3 * 2 * 256 * 768` fwd -> `+0.00354 GF/tok` 3x).
        lifts_fwd += sum(
            2.0 * float(getattr(sp_m, nm).in_features) * float(getattr(sp_m, nm).out_features)
            for nm in ("engram_proj_e0", "engram_proj_e2", "engram_proj_e7")
        )
    if model.copy_head is not None and getattr(model.copy_head, "canon_cq", None) is not None:
        # SR-15b 4H Canon-Cq + Canon-Ck (`2 * 256d`, k=4 -> `+0.012 MF/tok` 3x).
        lifts_fwd += 8.0 * float(model.copy_head.canon_cq.dim + model.copy_head.canon_ck.dim)
    tau_sw = float(cfg.sampled_switch_tau)
    ro_fwd = 2.0 * (tau_sw * float(SR2_SAMPLED_K) + (1.0 - tau_sw) * float(rc.vocab_pad)) * float(d_real)

    if str(cfg.arm) in SR_TST_ARMS:
        p1 = float(cfg.mtp_skip_tau)
        p2 = 1.0 - p1
        qkv_o_fwd = (p1 * 0.5 + p2) * qkv_o_s1
        mlp_fwd = (p1 * 0.5 + p2) * mlp_s1
        # During s=2: T_sup = T/2 and W_sup = W/2 -> 0.25x trunk attn core per real token; optional active s=2 4H CPLM in SR-9b.
        s2_cplm = p1 * n_ch * (2.0 * float(d_real) * float(SR2_COPY_DIM) + 0.25 * float(seq_len) * float(SR2_COPY_DIM)) if str(cfg.arm) == "sr9b_tst_s2_active_cplm" else 0.0
        attn_fwd = (p1 * 0.25 + p2) * attn_core_s1 + p2 * cplm_s1 + s2_cplm
        walsh_fwd = p2 * walsh_s1
        # Readout is 1.0x per real token in both phases (T/2 primary + T/2 mtp_unitary in s=2); only mtp_unitary linear is extra.
        mtp_fwd = p1 * 0.5 * (8.0 * float(cfg.d_c * cfg.d_c))
    else:
        qkv_o_fwd, mlp_fwd, attn_fwd, walsh_fwd = qkv_o_s1, mlp_s1, attn_core_s1 + cplm_s1, walsh_s1
        mtp_fwd = (
            float(cfg.mtp_skip_tau) * (8.0 * float(cfg.d_c * cfg.d_c) + 2.0 * float(SR2_SAMPLED_K) * float(d_real))
            if (model.mtp_unitary is not None and float(cfg.mtp_weight) > 0.0)
            else 0.0
        )

    sc = 3.0 / 1.0e9
    tot = (qkv_o_fwd + mlp_fwd + attn_fwd + walsh_fwd + lifts_fwd + ro_fwd + mtp_fwd) * sc
    return {
        "qkv_o_gf": round(qkv_o_fwd * sc, 4),
        "attn_kernel_gf": round(attn_fwd * sc, 4),
        "walsh_gf": round(walsh_fwd * sc, 4),
        "mlp_gf": round(mlp_fwd * sc, 4),
        "wy_lifts_gf": round(lifts_fwd * sc, 4),
        "readout_gf": round(ro_fwd * sc, 4),
        "mtp_gf": round(mtp_fwd * sc, 4),
        "total_gf": round(tot, 4),
    }


@torch.no_grad()
def collect_split_sparse_gate_diag(model: Any, x_val: Tensor, device: torch.device) -> dict[str, float] | None:
    """Measure learned per-token split-sparse gate distribution on a validation sample."""
    sp = getattr(model, "sparse_table", None)
    if not isinstance(sp, AtgUncappedSplitGatedSparseTable):
        return None
    was_train = model.training
    model.eval()
    try:
        xb = x_val[: min(4, int(x_val.size(0)))].to(device=device, dtype=torch.long).clamp(0, int(model.cfg.readout_cfg.vocab_size) - 1)
        doc_ids = torch.cumsum((xb == int(model.cfg.bos_token_id)).to(torch.int32), dim=1)
        x0_base = model._readin_forward(xb, doc_ids, use_ste=False)
        return sp.inspect_split_gate_distribution(x0_base)
    finally:
        model.train(was_train)


def resolve_decoupled_copy_lr_mult(
    prog: float,
    start_tau: float = SR7_TST_SWITCH_TAU,
    plateau_end: float = SR8B_COPY_PLATEAU_END_TAU,
    min_mult: float = 0.10,
) -> float | None:
    """Decoupled `copy_head` LR multiplier for `SR-8b`: hold `1.0` over `[start_tau, plateau_end]`, then linear `1.0 -> min_mult`."""
    if prog < float(start_tau):
        return None
    if prog <= float(plateau_end):
        return 1.0
    u = min(1.0, max(0.0, (prog - float(plateau_end)) / max(1.0e-6, 1.0 - float(plateau_end))))
    return max(float(min_mult), 1.0 - (1.0 - float(min_mult)) * u)


__all__ = [
    "SR7_ARMS",
    "SR7_INV_SQRT2",
    "SR7_LOCAL_GQA_KV_HEADS",
    "SR7_LOCAL_WINDOW_SIZE",
    "SR7_SAMPLED_SWITCH_TAU",
    "SR7_SPARSE_GATE_LO",
    "SR7_SPARSE_GATE_SPAN",
    "SR7_SPLIT_SPARSE_ARMS",
    "SR7_TST_SWITCH_TAU",
    "SR8A_TST_SWITCH_TAU",
    "SR8B_COPY_PLATEAU_END_TAU",
    "SR8_ARMS",
    "SR_TST_ARMS",
    "AtgRealGQAProj",
    "AtgUncappedSplitGatedSparseTable",
    "apply_real_quadrature_j",
    "collect_split_sparse_gate_diag",
    "compute_sr7_analytical_gflops_per_tok",
    "pair_tst_s2_tensor",
    "resolve_decoupled_copy_lr_mult",
    "slice_tst_s2_causal_targets",
    "verify_tst_zero_target_leakage",
]
