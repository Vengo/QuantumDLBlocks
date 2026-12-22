r"""Speedrun Pass 4 Sparse Memory: Full-Width Zero-State Sign-Trick Bigram+Trigram Table (`x0_only`).

When to Use This Building Block:
- `SR-4b`: Prototypes the `8xH100` PyTorch/CUDA full-width zero-state sparse memory kernel on a
  single 24 GiB RTX 3090 (`4M x 1024` BF16 = `8.00 GiB` VRAM, zero AdamW/optimizer state).
- Uses static GPT-2 byte-level case-canonicalization (`10,795` tokens canonicalized, zero data peek),
  strictly `<BOS>`-isolated bigram + trigram multiplicative hashing (`0.0` cross-document leakage),
  custom `autograd.Function` gathering active `(B, T, d_real)` slices outside dense AdamW, and
  per-step deduplicated indexed SignSGD (`sparse_lr = 0.15`) + per-hit WD (`0.001`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
SR4_SPARSE_NUM_ROWS_4M: int = 4_194_304  # 2^22 rows -> 8.000 GiB BF16 at d_real = 1024
SR4_SPARSE_NUM_ROWS_3M: int = 3_145_728  # 3 * 2^20 rows -> 6.000 GiB BF16 at d_real = 1024
SR6_SPARSE_NUM_ROWS_6M: int = 6_291_456  # 6 * 2^20 rows -> 9.000 GiB BF16 at d_real = 768
SR4_SPARSE_UPDATE_CHUNK: int = 8_192     # 8192 x 1024 fp32 = 32 MiB transient peak during apply_pending_step
SR4_SPARSE_LR_DEFAULT: float = 0.15
SR4_SPARSE_PER_HIT_WD: float = 0.001
SR4_SPARSE_IN_LAMBDA_INIT: float = 0.15
SR6_SPARSE_IN_LAMBDA_INIT: float = 1.0
SR6_SPARSE_STEP_CLIP: float = 0.10
SR4_SPARSE_VALID_VOCAB: int = 50_257
SR4_SPARSE_VOCAB_PAD: int = 50_304
SR4_GPT2_VOCAB_PATH: Path = Path(__file__).resolve().parents[3] / ".cache" / "gpt2_vocab.json"


def build_gpt2_case_canon_lut(
    vocab_path: Path = SR4_GPT2_VOCAB_PATH,
    vocab_pad: int = SR4_SPARSE_VOCAB_PAD,
) -> tuple[Tensor, int]:
    """Build static GPT-2 byte-level case-canonicalization LUT (`10,795` tokens mapped; `0` data peek)."""
    lut = torch.arange(int(vocab_pad), dtype=torch.long)
    if not vocab_path.exists():
        raise FileNotFoundError(f"Static GPT-2 vocab not found at {vocab_path}")
    vocab: dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))

    # Standard GPT-2 byte-to-unicode table inverse (pure static tokenizer definition).
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n_extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n_extra)
            n_extra += 1
    u2b = {chr(c): b for b, c in zip(bs, cs)}

    dec_to_id: dict[bytes, int] = {}
    for tok_str, tok_id in vocab.items():
        if int(tok_id) == SR4_SPARSE_VALID_VOCAB - 1:  # preserve <|endoftext|>
            continue
        dec_to_id[bytes(u2b[ch] for ch in tok_str)] = int(tok_id)

    n_mapped = 0
    for bs_tok, tok_id in dec_to_id.items():
        lo_bs = bs_tok.lower()
        if lo_bs != bs_tok and lo_bs in dec_to_id:
            lut[tok_id] = dec_to_id[lo_bs]
            n_mapped += 1
    return lut, n_mapped


def compute_bos_isolated_ngram_hashes(
    idx: Tensor,
    doc_ids: Tensor,
    case_lut: Tensor,
    num_rows: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute strictly `<BOS>`-isolated `(idx_bi, mask_bi, idx_tri, mask_tri)` hashes (`0` cross-doc leak)."""
    bsz, seq_t = idx.shape
    c0 = case_lut[idx.to(torch.long)]
    if seq_t > 1:
        same1 = doc_ids[:, 1:] == doc_ids[:, :-1]
        mask_bi = torch.cat((doc_ids.new_zeros((bsz, 1), dtype=torch.bool), same1), dim=1)
        c1 = torch.cat((c0.new_zeros((bsz, 1)), torch.where(same1, c0[:, :-1], c0.new_zeros(()))), dim=1)
    else:
        mask_bi = doc_ids.new_zeros((bsz, seq_t), dtype=torch.bool)
        c1 = c0.new_zeros((bsz, seq_t))

    if seq_t > 2:
        same2 = doc_ids[:, 2:] == doc_ids[:, :-2]
        mask_tri = torch.cat((doc_ids.new_zeros((bsz, 2), dtype=torch.bool), same2), dim=1)
        c2 = torch.cat((c0.new_zeros((bsz, 2)), torch.where(same2, c0[:, :-2], c0.new_zeros(()))), dim=1)
    else:
        mask_tri = doc_ids.new_zeros((bsz, seq_t), dtype=torch.bool)
        c2 = c0.new_zeros((bsz, seq_t))

    # Deterministic 64-bit multiplicative mixing with distinct domain salts for bigram vs trigram.
    hb = ((c1 * 2654435761) ^ (c0 * 2246822519) ^ 0x517CC1B7) & 0x7FFFFFFFFFFFFFFF
    hb = ((hb ^ (hb >> 16)) * 2246822519) & 0x7FFFFFFFFFFFFFFF
    hb = (hb ^ (hb >> 13)) & 0x7FFFFFFFFFFFFFFF

    ht = ((c2 * 3266489917) ^ (c1 * 668265263) ^ (c0 * 374761393) ^ 0x9E3779B9) & 0x7FFFFFFFFFFFFFFF
    ht = ((ht ^ (ht >> 16)) * 668265263) & 0x7FFFFFFFFFFFFFFF
    ht = (ht ^ (ht >> 13)) & 0x7FFFFFFFFFFFFFFF

    if (num_rows & (num_rows - 1)) == 0:
        r_mask = int(num_rows - 1)
        idx_bi = hb & r_mask
        idx_tri = ht & r_mask
    else:
        idx_bi = torch.remainder(hb, int(num_rows))
        idx_tri = torch.remainder(ht, int(num_rows))
    return idx_bi, mask_bi, idx_tri, mask_tri


def compute_bos_isolated_ngram_sign_hashes(
    idx: Tensor,
    doc_ids: Tensor,
    case_lut: Tensor,
    num_rows: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute `<BOS>`-isolated `(idx_bi, mask_bi, sign_bi, idx_tri, mask_tri, sign_tri)` with zero-mean `±1` signs."""
    bsz, seq_t = idx.shape
    c0 = case_lut[idx.to(torch.long)]
    if seq_t > 1:
        same1 = doc_ids[:, 1:] == doc_ids[:, :-1]
        mask_bi = torch.cat((doc_ids.new_zeros((bsz, 1), dtype=torch.bool), same1), dim=1)
        c1 = torch.cat((c0.new_zeros((bsz, 1)), torch.where(same1, c0[:, :-1], c0.new_zeros(()))), dim=1)
    else:
        mask_bi = doc_ids.new_zeros((bsz, seq_t), dtype=torch.bool)
        c1 = c0.new_zeros((bsz, seq_t))

    if seq_t > 2:
        same2 = doc_ids[:, 2:] == doc_ids[:, :-2]
        mask_tri = torch.cat((doc_ids.new_zeros((bsz, 2), dtype=torch.bool), same2), dim=1)
        c2 = torch.cat((c0.new_zeros((bsz, 2)), torch.where(same2, c0[:, :-2], c0.new_zeros(()))), dim=1)
    else:
        mask_tri = doc_ids.new_zeros((bsz, seq_t), dtype=torch.bool)
        c2 = c0.new_zeros((bsz, seq_t))

    hb = ((c1 * 2654435761) ^ (c0 * 2246822519) ^ 0x517CC1B7) & 0x7FFFFFFFFFFFFFFF
    hb = ((hb ^ (hb >> 16)) * 2246822519) & 0x7FFFFFFFFFFFFFFF
    hb = (hb ^ (hb >> 13)) & 0x7FFFFFFFFFFFFFFF
    sb_raw = (c1 * 1597334677) ^ (c0 * 3812015801) ^ 0x27D4EB2D
    sign_bi = torch.where(mask_bi, torch.where((sb_raw & 1) == 0, 1.0, -1.0), 0.0).to(torch.bfloat16)

    ht = ((c2 * 3266489917) ^ (c1 * 668265263) ^ (c0 * 374761393) ^ 0x9E3779B9) & 0x7FFFFFFFFFFFFFFF
    ht = ((ht ^ (ht >> 16)) * 668265263) & 0x7FFFFFFFFFFFFFFF
    ht = (ht ^ (ht >> 13)) & 0x7FFFFFFFFFFFFFFF
    st_raw = (c2 * 2869860233) ^ (c1 * 2246822519) ^ (c0 * 3266489917) ^ 0x165667B1
    sign_tri = torch.where(mask_tri, torch.where((st_raw & 1) == 0, 1.0, -1.0), 0.0).to(torch.bfloat16)

    mod_r = max(1, int(num_rows) - 1)
    idx_bi = torch.where(mask_bi, torch.remainder(hb, mod_r) + 1, hb.new_zeros(()))
    idx_tri = torch.where(mask_tri, torch.remainder(ht, mod_r) + 1, ht.new_zeros(()))
    return idx_bi, mask_bi, sign_bi, idx_tri, mask_tri, sign_tri


class _ZeroStateSignTrickGatherFn(torch.autograd.Function):
    """Gather `(B, T, D)` bigram+trigram slices outside dense AdamW and buffer active sparse grads."""

    @staticmethod
    def forward(
        ctx: Any,
        dummy_scale: Tensor,
        table: Tensor,
        idx_bi: Tensor,
        s_bi: Tensor,
        idx_tri: Tensor,
        s_tri: Tensor,
        owner: Any,
    ) -> Tensor:
        bsz, seq_t = idx_bi.shape
        d_real = int(table.size(1))
        e_bi = table.index_select(0, idx_bi.reshape(-1)).view(bsz, seq_t, d_real)
        e_tri = table.index_select(0, idx_tri.reshape(-1)).view(bsz, seq_t, d_real)
        out = e_bi * s_bi.to(e_bi.dtype).unsqueeze(-1) + e_tri * s_tri.to(e_tri.dtype).unsqueeze(-1)
        ctx.save_for_backward(idx_bi, s_bi, idx_tri, s_tri)
        ctx.owner = owner
        return out * dummy_scale.to(out.dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        idx_bi, s_bi, idx_tri, s_tri = ctx.saved_tensors
        owner: AtgZeroStateSignTrickSparseTable = ctx.owner
        if owner.record_grads:
            d_real = int(grad_out.size(-1))
            g_det = grad_out.detach().reshape(-1, d_real)
            sb_f = s_bi.reshape(-1)
            st_f = s_tri.reshape(-1)
            mb_f = sb_f != 0
            mt_f = st_f != 0
            ids_cat = torch.cat((idx_bi.reshape(-1)[mb_f], idx_tri.reshape(-1)[mt_f]), dim=0)
            gb = g_det[mb_f] * sb_f[mb_f].to(g_det.dtype).unsqueeze(-1)
            gt = g_det[mt_f] * st_f[mt_f].to(g_det.dtype).unsqueeze(-1)
            g_cat = torch.cat((gb, gt), dim=0).to(torch.bfloat16)
            if ids_cat.numel() > 0:
                owner.accumulate_microbatch_grads_bf16(ids_cat, g_cat)
        return None, None, None, None, None, None, None


class AtgZeroStateSignTrickSparseTable(nn.Module):
    """Full-width (`3M/4M/6M`) zero-state `<BOS>`-isolated bigram+trigram table (`sign_sgd` or TPU `raw_sgd`)."""

    def __init__(
        self,
        d_real: int,
        num_rows: int = SR4_SPARSE_NUM_ROWS_4M,
        sparse_lr: float = SR4_SPARSE_LR_DEFAULT,
        per_hit_wd: float = SR4_SPARSE_PER_HIT_WD,
        dtype: torch.dtype = torch.bfloat16,
        opt_mode: str = "sign_sgd",
    ) -> None:
        super().__init__()
        if str(opt_mode) not in ("sign_sgd", "raw_sgd"):
            raise ValueError(f"Unsupported opt_mode={opt_mode!r}; expected 'sign_sgd' or 'raw_sgd'")
        self.d_real = int(d_real)
        self.num_rows = int(num_rows)
        self.sparse_lr = float(sparse_lr)
        self.per_hit_wd = float(per_hit_wd)
        self.table_dtype = dtype
        self.opt_mode = str(opt_mode)
        self.in_lambda_init = SR6_SPARSE_IN_LAMBDA_INIT if self.opt_mode == "raw_sgd" else SR4_SPARSE_IN_LAMBDA_INIT
        self.record_grads: bool = True

        # Non-persistent buffers: lazily allocated on target device (0 host CPU RAM peak, 0 AdamW state).
        lut, n_canon = build_gpt2_case_canon_lut()
        self.num_case_canon_tokens = int(n_canon)
        self.register_buffer("case_lut", lut, persistent=False)
        self.register_buffer("table", torch.empty((0, self.d_real), dtype=dtype), persistent=False)
        self.register_buffer("dummy_one", torch.ones((), dtype=torch.float32), persistent=False)
        # Learnable scalar x0_only injection amplitude (initialized nonzero so Step-1 sparse grads flow immediately).
        self.in_lambda = nn.Parameter(torch.full((), self.in_lambda_init, dtype=torch.float32))

        self._acc_ids: Tensor | None = None
        self._acc_grads: Tensor | None = None
        self._acc_counts: Tensor | None = None
        self._total_updates: int = 0
        self._last_step_unique_rows: int = 0
        self._last_step_nonzero_upd_frac: float = 0.0

    def _ensure_table(self, device: torch.device) -> Tensor:
        """Lazily allocate zero-initialized `(num_rows, d_real)` BF16 table directly on target CUDA device."""
        if self.table.size(0) != self.num_rows or self.table.device != device:
            self.table = torch.zeros((self.num_rows, self.d_real), device=device, dtype=self.table_dtype)
        return self.table

    @torch.no_grad()
    def reset_sparse_parameters(self) -> None:
        """Zero-initialize table so Step-0 matches dense baseline bit-for-bit, with live `in_lambda`."""
        if self.table.size(0) == self.num_rows:
            self.table.zero_()
        self.in_lambda.fill_(self.in_lambda_init)
        self.clear_pending_grads()
        self._total_updates = 0
        self._last_step_unique_rows = 0
        self._last_step_nonzero_upd_frac = 0.0

    def clear_pending_grads(self) -> None:
        self._acc_ids = None
        self._acc_grads = None
        self._acc_counts = None

    @torch.no_grad()
    def accumulate_microbatch_grads_bf16(self, ids_cat: Tensor, g_cat_bf16: Tensor) -> None:
        """In-place deduplicated BF16 grad + hit-count accumulation across `ga` microbatches (`<= 180 MiB`)."""
        u_ids, inv = torch.unique(ids_cat, return_inverse=True)
        n_u = int(u_ids.size(0))
        g_u = torch.zeros((n_u, self.d_real), device=g_cat_bf16.device, dtype=torch.bfloat16)
        g_u.index_add_(0, inv, g_cat_bf16)
        c_u = torch.zeros((n_u,), device=g_cat_bf16.device, dtype=torch.float32)
        c_u.index_add_(0, inv, torch.ones((int(inv.size(0)),), device=g_cat_bf16.device, dtype=torch.float32))
        if self._acc_ids is None or self._acc_grads is None or self._acc_counts is None:
            self._acc_ids = u_ids
            self._acc_grads = g_u
            self._acc_counts = c_u
            return
        cat_ids = torch.cat((self._acc_ids, u_ids), dim=0)
        cat_g = torch.cat((self._acc_grads, g_u), dim=0)
        cat_c = torch.cat((self._acc_counts, c_u), dim=0)
        self._acc_ids, self._acc_grads, self._acc_counts = None, None, None
        m_ids, m_inv = torch.unique(cat_ids, return_inverse=True)
        n_m = int(m_ids.size(0))
        m_g = torch.zeros((n_m, self.d_real), device=cat_g.device, dtype=torch.bfloat16)
        m_g.index_add_(0, m_inv, cat_g)
        m_c = torch.zeros((n_m,), device=cat_g.device, dtype=torch.float32)
        m_c.index_add_(0, m_inv, cat_c)
        self._acc_ids = m_ids
        self._acc_grads = m_g
        self._acc_counts = m_c

    def forward(self, idx: Tensor, doc_ids: Tensor, eval_mode: bool = False) -> Tensor:
        """Return `<BOS>`-isolated `(B, T, d_real)` sparse residual to add directly to `x0`."""
        tbl = self._ensure_table(idx.device)
        if self.opt_mode == "raw_sgd":
            idx_bi, _, s_bi, idx_tri, _, s_tri = compute_bos_isolated_ngram_sign_hashes(idx, doc_ids, self.case_lut, self.num_rows)
        else:
            idx_bi, m_bi, idx_tri, m_tri = compute_bos_isolated_ngram_hashes(idx, doc_ids, self.case_lut, self.num_rows)
            s_bi = m_bi.to(torch.bfloat16) * 0.5
            s_tri = m_tri.to(torch.bfloat16) * 0.5
        if eval_mode or (not torch.is_grad_enabled()):
            bsz, seq_t = idx_bi.shape
            e_bi = tbl.index_select(0, idx_bi.reshape(-1)).view(bsz, seq_t, self.d_real)
            e_tri = tbl.index_select(0, idx_tri.reshape(-1)).view(bsz, seq_t, self.d_real)
            raw = e_bi * s_bi.to(e_bi.dtype).unsqueeze(-1) + e_tri * s_tri.to(e_tri.dtype).unsqueeze(-1)
        else:
            # dummy_scale triggers backward through _ZeroStateSignTrickGatherFn even with non-param table.
            raw = _ZeroStateSignTrickGatherFn.apply(
                self.in_lambda * 0.0 + self.dummy_one,
                tbl,
                idx_bi,
                s_bi,
                idx_tri,
                s_tri,
                self,
            )
        scale = self.in_lambda.float().to(raw.dtype)
        return raw * scale

    @torch.no_grad()
    def apply_pending_step(self, lr_mult: float, step_total_tokens: int = 16_384) -> dict[str, float]:
        """Apply chunked zero-state `raw_sgd` (TPU `W134 I1` parity) or `sign_sgd` + per-hit WD (`0.001`)."""
        if self._acc_ids is None or self._acc_grads is None or self._acc_counts is None:
            return {"unique_rows": 0.0, "nonzero_upd_frac": 0.0}
        u_ids, g_u, c_u = self._acc_ids, self._acc_grads, self._acc_counts
        self._acc_ids, self._acc_grads, self._acc_counts = None, None, None

        tbl = self._ensure_table(u_ids.device)
        lr_eff = float(self.sparse_lr) * float(lr_mult)
        wd_keep = 1.0 - float(self.per_hit_wd)
        tok_scale = float(max(1, int(step_total_tokens)))
        n_u = int(u_ids.size(0))
        nz_cnt, tot_el = 0.0, 0.0
        for c0 in range(0, n_u, SR4_SPARSE_UPDATE_CHUNK):
            c1 = min(n_u, c0 + SR4_SPARSE_UPDATE_CHUNK)
            ids_c = u_ids[c0:c1]
            w_old = tbl.index_select(0, ids_c)
            if self.opt_mode == "raw_sgd":
                cnt_c = torch.maximum(c_u[c0:c1], c_u.new_ones(())).unsqueeze(-1)
                g_mean = (g_u[c0:c1].float() * tok_scale) / cnt_c
                step_d = torch.maximum(
                    torch.minimum(-lr_eff * g_mean, g_mean.new_full((), SR6_SPARSE_STEP_CLIP)),
                    g_mean.new_full((), -SR6_SPARSE_STEP_CLIP),
                )
                w_new = (w_old.float() * wd_keep + step_d).to(w_old.dtype)
            else:
                w_new = (w_old.float() * wd_keep - lr_eff * torch.sign(g_u[c0:c1].float())).to(w_old.dtype)
            nz_cnt += float((w_new != w_old).sum().item())
            tot_el += float(w_new.numel())
            tbl.index_copy_(0, ids_c, w_new)

        nz_frac = nz_cnt / max(1.0, tot_el)
        self._total_updates += 1
        self._last_step_unique_rows = n_u
        self._last_step_nonzero_upd_frac = nz_frac
        return {"unique_rows": float(n_u), "nonzero_upd_frac": nz_frac}

    @torch.no_grad()
    def inspect_stats(self, sample_rows: int = 65_536) -> dict[str, float]:
        """Compute fast table health telemetry (`table_rms`, `nonzero_row_frac`, `in_lambda`, `nonzero_upd_frac`)."""
        tbl = self._ensure_table(self.in_lambda.device)
        n_r = int(tbl.size(0))
        stride = max(1, n_r // max(1, int(sample_rows)))
        sub = tbl[::stride].float()
        row_rms = (sub * sub).mean(dim=-1).sqrt()
        nz_rows = row_rms > 0.0
        active_rms = float(row_rms[nz_rows].mean().item()) if nz_rows.any() else 0.0
        return {
            "num_rows": float(n_r),
            "table_gib": round(float(tbl.numel() * tbl.element_size()) / float(1024 ** 3), 3),
            "num_case_canon_tokens": float(self.num_case_canon_tokens),
            "in_lambda": round(float(self.in_lambda.item()), 5),
            "table_rms_all": round(float((sub * sub).mean().sqrt().item()), 6),
            "table_rms_active": round(active_rms, 6),
            "table_max_abs": round(float(sub.abs().max().item()), 5),
            "touched_row_frac": round(float(nz_rows.float().mean().item()), 5),
            "last_step_unique_rows": float(self._last_step_unique_rows),
            "last_step_nonzero_upd_frac": round(float(self._last_step_nonzero_upd_frac), 5),
        }

    @torch.no_grad()
    def verify_bos_isolation(self, bos_token_id: int = SR4_SPARSE_VALID_VOCAB - 1) -> float:
        """Verify exact `0.0` cross-document leakage across `<BOS>` boundary with non-zero table weights."""
        tbl = self._ensure_table(self.in_lambda.device)
        dev = tbl.device
        was_zero = bool(float(tbl[:64].abs().max().item()) == 0.0)
        if was_zero:
            g = torch.Generator(device=dev).manual_seed(42)
            tbl.normal_(0.0, 0.25, generator=g)
        seq_a = torch.tensor([[10, 20, 30, 40, bos_token_id, 50, 60, 70]], device=dev, dtype=torch.long)
        seq_b = torch.tensor([[99, 88, 77, 66, bos_token_id, 50, 60, 70]], device=dev, dtype=torch.long)
        doc_a = torch.cumsum((seq_a == int(bos_token_id)).to(torch.int32), dim=1)
        doc_b = torch.cumsum((seq_b == int(bos_token_id)).to(torch.int32), dim=1)
        out_a = self.forward(seq_a, doc_a, eval_mode=True)
        out_b = self.forward(seq_b, doc_b, eval_mode=True)
        leak_doc1 = float((out_a[:, 4:] - out_b[:, 4:]).abs().max().item())
        leak_bos = float(out_a[:, 4].abs().max().item())
        if was_zero:
            tbl.zero_()
        return max(leak_doc1, leak_bos)


__all__ = [
    "SR4_GPT2_VOCAB_PATH",
    "SR4_SPARSE_IN_LAMBDA_INIT",
    "SR4_SPARSE_LR_DEFAULT",
    "SR4_SPARSE_NUM_ROWS_3M",
    "SR4_SPARSE_NUM_ROWS_4M",
    "SR4_SPARSE_PER_HIT_WD",
    "AtgZeroStateSignTrickSparseTable",
    "build_gpt2_case_canon_lut",
    "compute_bos_isolated_ngram_hashes",
]
