#!/usr/bin/env python3
"""Wave 105 Polymorphic Local GPU Auditor: `P7` (`Ind`/`MQAR`/`Rare-Rep`/`Zipf`), `P8` (`FP8`/`INT8`), & `B_simple`.

When to Use This Script:
- Audit harvested Wave 105 `.pt` checkpoints (`s2_coinc` & `a2_s2`, `beta_max=100`, `gamma_max=12`) on local
  `RTX 5060 Ti` (`SM120` Triton-safe, `0` forbidden ops) or CPU for `P7`, `P8`, and McCandlish `B_simple`.

Why It Was Built & Provenance (`Wave 105` / `EXPERIMENT_PLAN_125.md` / Milestone `H5` / Rule 6):
- Composes frozen Wave 102/103/104 evaluation primitives with Wave 105's rationally-capped `beta_eff`,
  uncapped `S2`, and `A2+S2` readouts without modifying Waves 95-104 or frozen legacy files.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.qubit_ensemble_eval import DEFAULT_FINEWEB_VAL_PATH, _open_token_source  # noqa: E402
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.benchmarks.wave81_fp8_and_bos_packed_baton import (  # noqa: E402
    BOSAlignedMultiShardStreamer,
    discover_available_fineweb_shards,
)
from qdlblocks.kernels.tpu_pallas_born_attn import TpuBornAttnConfig  # noqa: E402
from qdlblocks.layers.fat_quantum_blocks import rational_sigmoid_01  # noqa: E402
from qdlblocks.layers.wave102_unbounded_factored_readout import (  # noqa: E402
    WAVE102_FP8_ALIGN,
    WAVE102_HOMODYNE_FLOOR,
    WAVE102_HOMODYNE_RAMP_EPS,
    WAVE102_LO_DETUNE_MAX,
    WAVE102_NORM_EPS,
    WAVE102_PARSEVAL_C_STAR,
    WAVE102_POVM_WEIGHT_FLOOR,
    WAVE102_SINGLE_FOCK_SCALE,
    WAVE102_VACUUM_DIM,
    FactoredReadoutConfig,
    _CudaFp8LinearFn,
    _algebraic_positive_weights,
    _resolve_work_dtype,
    homodyne_rescaled_intens_and_nll,
)
from qdlblocks.models.wave102_xla_and_looped_quantum_gpt import (  # noqa: E402
    Wave102ModelConfig,
    Wave102XLAAndLoopedQuantumGPT,
)
from qdlblocks_jax.wave104_sharpening_and_model import (  # noqa: E402
    WAVE104_A2_BETA_FINE_SCALE_MAX,
    WAVE104_A2_BETA_FINE_SCALE_MIN,
)
from qdlblocks_jax.wave105_a2s2_and_capped_beta import (  # noqa: E402
    WAVE105_A2_CLUSTER_CAP,
    WAVE105_A2_HEAD_VOCAB,
    WAVE105_A2_NUM_CLUSTERS,
    WAVE105_A2_TAIL_DIM,
    WAVE105_BETA_MAX,
    WAVE105_S2_COINC_MAX,
)
from scripts.audit_wave104_local import _quantize_int8_row_deq  # noqa: E402
from scripts.eval_downstream_ar import (  # noqa: E402
    DownstreamEvalConfig,
    TokenBatchEvalSpec,
    evaluate_induction_and_mqar,
    evaluate_rare_rep_and_zipf_deciles,
)
from scripts.eval_wave102_test_time_and_downstream import should_disable_triton  # noqa: E402
from scripts.eval_wave103_downstream_and_ttt import (  # noqa: E402
    WAVE103_DEFAULT_MAX_RARE_TOKENS,
    WAVE103_P8_MAX_DRIFT_NATS,
    Wave103TorchModel,
)
from scripts.wave103_critical_batch_probe import (  # noqa: E402
    W103_PROBE_DEFAULT_SEED,
    W103_PROBE_MICRO_BATCH,
    W103_PROBE_NUM_MICROBATCHES,
    W103_PROBE_SEQ_LEN,
    _compute_b_simple,
    _sample_probe_batch,
    classify_wave103_param_group,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_125.md Section 3
# ==============================================================================
WAVE105_AUDIT_DEFAULT_CHUNK: int = 2048
WAVE105_AUDIT_DEFAULT_SEQ: int = 1024
WAVE105_AUDIT_DEFAULT_BATCH: int = 4
WAVE105_AUDIT_P8_MAX_DRIFT: float = WAVE103_P8_MAX_DRIFT_NATS


@dataclass(frozen=True)
class Wave105EvalReadoutSpec:
    """Readout specification extracted from Wave 105 `.pt` `cfg`."""

    readout_mode: str = "s2_coinc"
    d_model_ri: int = 2048
    vocab_size: int = 50_257
    vocab_pad: int = 50_304
    chunk_tokens: int = WAVE105_AUDIT_DEFAULT_CHUNK
    head_vocab: int = WAVE105_A2_HEAD_VOCAB
    num_clusters: int = WAVE105_A2_NUM_CLUSTERS
    cluster_cap: int = WAVE105_A2_CLUSTER_CAP
    tail_dim: int = WAVE105_A2_TAIL_DIM
    coinc_max: float = WAVE105_S2_COINC_MAX
    beta_max: float = WAVE105_BETA_MAX
    beta_floor_ratio: float = 0.125
    beta_slope: float = 0.50


class Wave105TorchReadout(nn.Module):
    """PyTorch bridge readout for Wave 105 `s2_coinc` & `a2_s2` (`0` forbidden ops)."""

    def __init__(self, spec: Wave105EvalReadoutSpec, bf16: bool = True) -> None:
        super().__init__()
        self.cfg = spec
        self.readout_mode = str(spec.readout_mode)
        self.d_model_ri = int(spec.d_model_ri)
        self.vocab_size = int(spec.vocab_size)
        self.valid_vocab_size = int(spec.vocab_size)
        self.vocab_pad = int(spec.vocab_pad)
        self.chunk_tokens = int(spec.chunk_tokens)
        self.beta_0 = WAVE102_PARSEVAL_C_STAR * math.sqrt(float(self.d_model_ri))
        self.beta_floor = float(spec.beta_floor_ratio) * self.beta_0
        self.beta_slope = float(spec.beta_slope)
        self.beta_max = float(spec.beta_max)
        self.ramp_eps = WAVE102_HOMODYNE_RAMP_EPS
        self.born_floor = WAVE102_HOMODYNE_FLOOR
        w_dt = torch.bfloat16 if bf16 else torch.float32

        self.b_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.lo_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.coinc_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.vac_proj = nn.Linear(self.d_model_ri, WAVE102_VACUUM_DIM, bias=False)
        self.lo_proj = nn.Linear(self.d_model_ri, 1, bias=False)
        if bf16:
            self.vac_proj.to(dtype=torch.bfloat16)
            self.lo_proj.to(dtype=torch.bfloat16)

        if self.readout_mode == "a2_s2":
            v_root = int(spec.head_vocab) + int(spec.num_clusters)
            self.w_root = nn.Parameter(torch.zeros((v_root, self.d_model_ri), dtype=w_dt))
            self.povm_theta_root = nn.Parameter(torch.zeros((v_root,), dtype=torch.float32))
            self.p_tail = nn.Parameter(torch.zeros((self.d_model_ri, int(spec.tail_dim)), dtype=w_dt))
            self.w_fine = nn.Parameter(torch.zeros((int(spec.num_clusters), int(spec.cluster_cap), int(spec.tail_dim)), dtype=w_dt))
            self.povm_theta_fine = nn.Parameter(torch.zeros((int(spec.num_clusters), int(spec.cluster_cap)), dtype=torch.float32))
            self.beta_fine_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.lo_bias_fine = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.coinc_fine_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.register_buffer("aux_tok_cluster", torch.full((self.vocab_size,), -1, dtype=torch.int32), persistent=True)
            self.register_buffer("aux_tok_slot", torch.full((self.vocab_size,), -1, dtype=torch.int32), persistent=True)
            self.register_buffer("aux_slot_mask", torch.zeros((int(spec.num_clusters), int(spec.cluster_cap)), dtype=torch.float32), persistent=True)
            self.register_buffer("aux_slot_to_tok", torch.full((int(spec.num_clusters), int(spec.cluster_cap)), -1, dtype=torch.int32), persistent=True)
        else:
            self.w_vocab = nn.Parameter(torch.zeros((self.vocab_pad, self.d_model_ri), dtype=w_dt))
            self.povm_theta = nn.Parameter(torch.zeros((self.vocab_pad,), dtype=torch.float32))

        v_mask = (torch.arange(self.vocab_pad, dtype=torch.long) < self.vocab_size).to(torch.float32)
        self.register_buffer("valid_vocab_mask", v_mask, persistent=False)

    def compute_beta_eff(self) -> Tensor:
        z = self.beta_slope * self.b_raw.float()
        rad = torch.sqrt(z * z + 1.0)
        pos_f = torch.where(z >= 0.0, rad + z, 1.0 / (rad + torch.abs(z)))
        beta_unb = self.beta_floor + (self.beta_0 - self.beta_floor) * pos_f
        if self.beta_max <= self.beta_0:
            return beta_unb
        x = beta_unb - self.beta_floor
        return self.beta_floor + (self.beta_max - self.beta_floor) * (x / (x + (self.beta_max - self.beta_0)))

    def compute_gamma(self, raw_p: Tensor) -> Tensor:
        g = raw_p.float()
        return float(self.cfg.coinc_max) * ((g * g) / (1.0 + g * g))

    def _compute_row_controls(self, h_ri: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        work_dt = _resolve_work_dtype(h_ri, h_ri.device)
        h_f = h_ri.float()
        xc_norm = (h_f * torch.rsqrt(h_f.square().sum(dim=-1, keepdim=True) + WAVE102_NORM_EPS)).to(dtype=work_dt)
        beta_eff = self.compute_beta_eff()
        xc_p = xc_norm.to(self.vac_proj.weight.dtype)
        s_flat = (beta_eff * torch.rsqrt(1.0 + self.vac_proj(xc_p).float().square().sum(dim=-1))).reshape(-1)
        lo_raw = (self.lo_proj(xc_p).float().squeeze(-1) + self.lo_bias.float()).reshape(-1)
        d_flat = WAVE102_LO_DETUNE_MAX * (lo_raw * torch.rsqrt(1.0 + lo_raw.square()))
        return xc_norm, s_flat, d_flat

    def _norm_w(self, w: Tensor, work_dt: torch.dtype, mask_1d: Tensor | None = None) -> Tensor:
        wf = w.float()
        wn = wf * torch.rsqrt(wf.square().sum(dim=-1, keepdim=True) + WAVE102_NORM_EPS)
        if mask_1d is not None:
            wn = wn * mask_1d.unsqueeze(-1)
        return wn.to(dtype=work_dt)

    def _homodyne_s2(self, r_raw: Tensor, gamma: Tensor, w_pos: Tensor, ctrl: tuple[Tensor, Tensor], yc: Tensor, col_valid: Tensor | None = None) -> tuple[Tensor, Tensor]:
        s_c, d_c = ctrl
        r_eff = r_raw + gamma * (r_raw * r_raw * r_raw)
        u = 1.0 + WAVE102_SINGLE_FOCK_SCALE * (s_c.unsqueeze(1) * r_eff - d_c.unsqueeze(1))
        up = 0.5 * (u + torch.sqrt(u.square() + self.ramp_eps))
        return homodyne_rescaled_intens_and_nll(up, w_pos, yc, self.born_floor, col_valid=col_valid)

    def _forward_loss_a2s2(self, x_flat: Tensor, y_flat: Tensor, ctrl: tuple[Tensor, Tensor], use_cuda_fp8: bool) -> Tensor:
        s_root, d_root = ctrl
        work_dt = x_flat.dtype
        v_head, k_cl = int(self.cfg.head_vocab), int(self.cfg.num_clusters)
        v_root = v_head + k_cl
        w_root_eff = self._norm_w(self.w_root, work_dt)
        wp_root = _algebraic_positive_weights(self.povm_theta_root.float(), WAVE102_POVM_WEIGHT_FLOOR)
        g_root, g_fine = self.compute_gamma(self.coinc_raw), self.compute_gamma(self.coinc_fine_raw)

        valid_tok = (y_flat >= 0) & (y_flat < self.vocab_size)
        y_safe = torch.where(valid_tok, y_flat, y_flat.new_zeros(()))
        is_tail = valid_tok & (y_flat >= v_head)
        cl_y = torch.where(is_tail, self.aux_tok_cluster[y_safe].long(), y_flat.new_full((), -1))
        sl_y = torch.where(is_tail, self.aux_tok_slot[y_safe].long(), y_flat.new_zeros(()))
        y_root = torch.where(is_tail, v_head + cl_y, y_safe)
        inv_denom = 1.0 / torch.maximum(valid_tok.float().sum(), x_flat.new_full((), 1.0, dtype=torch.float32))

        can_fp8 = bool(use_cuda_fp8 and x_flat.is_cuda and work_dt == torch.bfloat16 and (x_flat.size(0) % WAVE102_FP8_ALIGN == 0) and (v_root % WAVE102_FP8_ALIGN == 0))
        r_root = (_CudaFp8LinearFn.apply(x_flat, w_root_eff) if can_fp8 else F.linear(x_flat, w_root_eff)).float()
        _, nll_root = self._homodyne_s2(r_root, g_root, wp_root, (s_root, d_root), y_root)
        tot = (nll_root * valid_tok.float() * inv_denom).sum()

        z_proj = torch.matmul(x_flat, self.p_tail.to(work_dt)).float()
        z_fine = (z_proj * torch.rsqrt(z_proj.square().sum(dim=-1, keepdim=True) + WAVE102_NORM_EPS)).to(work_dt)
        bf_rat = WAVE104_A2_BETA_FINE_SCALE_MIN + (WAVE104_A2_BETA_FINE_SCALE_MAX - WAVE104_A2_BETA_FINE_SCALE_MIN) * rational_sigmoid_01(self.beta_fine_raw.float())
        s_fine, d_fine = s_root * bf_rat, d_root + self.lo_bias_fine.float()
        w_fine_eff = self._norm_w(self.w_fine, work_dt, self.aux_slot_mask)
        wp_fine = _algebraic_positive_weights(self.povm_theta_fine.float(), WAVE102_POVM_WEIGHT_FLOOR) * self.aux_slot_mask
        for c_i in range(k_cl):
            hit_idx = torch.nonzero(cl_y == c_i, as_tuple=False).squeeze(-1)
            if hit_idx.numel() == 0:
                continue
            r_f = F.linear(z_fine[hit_idx], w_fine_eff[c_i]).float()
            _, nll_f = self._homodyne_s2(r_f, g_fine, wp_fine[c_i], (s_fine[hit_idx], d_fine[hit_idx]), sl_y[hit_idx], col_valid=(self.aux_slot_mask[c_i] > 0.0))
            tot = tot + (nll_f * inv_denom).sum()
        return tot

    def forward_loss(self, h_ri: Tensor, targets: Tensor, eval_mode: bool = False, use_cuda_fp8: bool = False) -> Tensor:
        """Compute scalar homodyne CE loss for `s2_coinc` or `a2_s2`."""
        work_dt = _resolve_work_dtype(h_ri, h_ri.device)
        xc_norm, s_flat, d_flat = self._compute_row_controls(h_ri)
        x_flat, y_flat = xc_norm.reshape(-1, self.d_model_ri), targets.reshape(-1).long()
        if self.readout_mode == "a2_s2":
            return self._forward_loss_a2s2(x_flat, y_flat, (s_flat, d_flat), use_cuda_fp8=use_cuda_fp8)

        w_eff = self._norm_w(self.w_vocab, work_dt, self.valid_vocab_mask)
        w_pos = _algebraic_positive_weights(self.povm_theta.float(), WAVE102_POVM_WEIGHT_FLOOR) * self.valid_vocab_mask
        g_root = self.compute_gamma(self.coinc_raw)
        valid_all = (y_flat >= 0) & (y_flat < self.vocab_size)
        inv_denom = 1.0 / torch.maximum(valid_all.float().sum(), x_flat.new_full((), 1.0, dtype=torch.float32))
        col_valid = torch.arange(self.vocab_pad, device=h_ri.device) < self.vocab_size
        n_tok, c_sz = x_flat.size(0), max(1, min(self.chunk_tokens, x_flat.size(0)))

        tot = x_flat.new_zeros((), dtype=torch.float32)
        for s0 in range(0, n_tok, c_sz):
            s1 = min(n_tok, s0 + c_sz)
            xc, yc = x_flat[s0:s1], y_flat[s0:s1]
            can_fp8 = bool(use_cuda_fp8 and xc.is_cuda and work_dt == torch.bfloat16 and (xc.size(0) % WAVE102_FP8_ALIGN == 0) and (self.vocab_pad % WAVE102_FP8_ALIGN == 0))
            r_raw = (_CudaFp8LinearFn.apply(xc, w_eff) if can_fp8 else F.linear(xc, w_eff)).float()
            v_row = (yc >= 0) & (yc < self.vocab_size)
            yc_safe = torch.where(v_row, yc, yc.new_zeros(()))
            _, nll = self._homodyne_s2(r_raw, g_root, w_pos, (s_flat[s0:s1], d_flat[s0:s1]), yc_safe, col_valid=col_valid)
            tot = tot + (nll * v_row.float() * inv_denom).sum()
        return tot

    @torch.no_grad()
    def _eval_a2s2_per_token(self, x_flat: Tensor, y_flat: Tensor, ctrl: tuple[Tensor, Tensor], chunk_sz: int) -> tuple[Tensor, Tensor]:
        s_root, d_root = ctrl
        work_dt = x_flat.dtype
        n_tok = x_flat.size(0)
        v_head, k_cl = int(self.cfg.head_vocab), int(self.cfg.num_clusters)
        w_root_t = self._norm_w(self.w_root, work_dt).t().contiguous()
        wp_root = _algebraic_positive_weights(self.povm_theta_root.float(), WAVE102_POVM_WEIGHT_FLOOR)
        w_fine_t = self._norm_w(self.w_fine, work_dt, self.aux_slot_mask).transpose(1, 2).contiguous()
        wp_fine = _algebraic_positive_weights(self.povm_theta_fine.float(), WAVE102_POVM_WEIGHT_FLOOR) * self.aux_slot_mask
        g_root, g_fine = self.compute_gamma(self.coinc_raw), self.compute_gamma(self.coinc_fine_raw)
        bf_rat = WAVE104_A2_BETA_FINE_SCALE_MIN + (WAVE104_A2_BETA_FINE_SCALE_MAX - WAVE104_A2_BETA_FINE_SCALE_MIN) * rational_sigmoid_01(self.beta_fine_raw.float())

        nll_out = torch.zeros((n_tok,), device=x_flat.device, dtype=torch.float32)
        hit_out = torch.zeros((n_tok,), device=x_flat.device, dtype=torch.bool)
        for s0 in range(0, n_tok, chunk_sz):
            s1 = min(n_tok, s0 + chunk_sz)
            xc, yc = x_flat[s0:s1], y_flat[s0:s1]
            sc, dc = s_root[s0:s1], d_root[s0:s1]
            valid = (yc >= 0) & (yc < self.vocab_size)
            y_safe = torch.where(valid, yc, yc.new_zeros(()))
            is_tail = valid & (yc >= v_head)
            cl_y = torch.where(is_tail, self.aux_tok_cluster[y_safe].long(), yc.new_full((), -1))
            sl_y = torch.where(is_tail, self.aux_tok_slot[y_safe].long(), yc.new_zeros(()))
            y_root = torch.where(is_tail, v_head + cl_y, y_safe)

            r_root = torch.mm(xc, w_root_t).float()
            intens_r, nll_r = self._homodyne_s2(r_root, g_root, wp_root, (sc, dc), y_root)
            p_root = intens_r / torch.maximum(intens_r.sum(dim=-1, keepdim=True), intens_r.new_full((), 1.0e-37))
            best_p, best_tok = p_root[:, :v_head].max(dim=-1)

            z_proj = torch.matmul(xc, self.p_tail.to(work_dt)).float()
            zf = (z_proj * torch.rsqrt(z_proj.square().sum(dim=-1, keepdim=True) + WAVE102_NORM_EPS)).to(work_dt)
            sf, df = sc * bf_rat, dc + self.lo_bias_fine.float()
            nll_tot = nll_r.clone()
            for c_i in range(k_cl):
                r_f = torch.mm(zf, w_fine_t[c_i]).float()
                y_slot_c = torch.where(cl_y == c_i, sl_y, sl_y.new_zeros(()))
                intens_f, nll_f = self._homodyne_s2(r_f, g_fine, wp_fine[c_i], (sf, df), y_slot_c, col_valid=(self.aux_slot_mask[c_i] > 0.0))
                nll_tot = torch.where(cl_y == c_i, nll_tot + nll_f, nll_tot)
                p_fine = intens_f / torch.maximum(intens_f.sum(dim=-1, keepdim=True), intens_f.new_full((), 1.0e-37))
                c_max_p, c_max_sl = p_fine.max(dim=-1)
                cand_p = p_root[:, v_head + c_i] * c_max_p
                cand_tok = self.aux_slot_to_tok[c_i, c_max_sl].long()
                better = cand_p > best_p
                best_p = torch.where(better, cand_p, best_p)
                best_tok = torch.where(better, cand_tok, best_tok)
            nll_out[s0:s1] = torch.where(valid, nll_tot, nll_tot.new_zeros(()))
            hit_out[s0:s1] = (best_tok == y_safe) & valid
        return nll_out, hit_out

    @torch.no_grad()
    def eval_per_token_nll_and_top1(self, h_3d: Tensor, y_b: Tensor, eval_vocab_chunk: int = 2048) -> tuple[Tensor, Tensor]:
        """Fast zero-backward `(nll_bt, hit_bt)` compatible with `eval_downstream_ar.py`."""
        work_dt = _resolve_work_dtype(h_3d, h_3d.device)
        xc_norm, s_flat, d_flat = self._compute_row_controls(h_3d)
        x_flat, y_flat = xc_norm.reshape(-1, self.d_model_ri), y_b.reshape(-1).long()
        n_tok, c_sz = x_flat.size(0), max(1, min(int(eval_vocab_chunk), x_flat.size(0)))
        if self.readout_mode == "a2_s2":
            nll_1d, hit_1d = self._eval_a2s2_per_token(x_flat, y_flat, (s_flat, d_flat), c_sz)
            return nll_1d.view(y_b.shape), hit_1d.view(y_b.shape)

        w_t = self._norm_w(self.w_vocab, work_dt, self.valid_vocab_mask)[: self.vocab_size].t().contiguous()
        w_pos = _algebraic_positive_weights(self.povm_theta[: self.vocab_size].float(), WAVE102_POVM_WEIGHT_FLOOR)
        g_root = self.compute_gamma(self.coinc_raw)
        nll_out = torch.zeros((n_tok,), device=h_3d.device, dtype=torch.float32)
        hit_out = torch.zeros((n_tok,), device=h_3d.device, dtype=torch.bool)
        for s0 in range(0, n_tok, c_sz):
            s1 = min(n_tok, s0 + c_sz)
            yc = y_flat[s0:s1]
            valid = (yc >= 0) & (yc < self.vocab_size)
            yc_safe = torch.where(valid, yc, yc.new_zeros(()))
            r_raw = torch.mm(x_flat[s0:s1], w_t).float()
            intens, nll_raw = self._homodyne_s2(r_raw, g_root, w_pos, (s_flat[s0:s1], d_flat[s0:s1]), yc_safe)
            nll_out[s0:s1] = torch.where(valid, nll_raw, nll_raw.new_zeros(()))
            hit_out[s0:s1] = (intens.argmax(dim=-1) == yc_safe) & valid
        return nll_out.view(y_b.shape), hit_out.view(y_b.shape)


def load_wave105_torch_checkpoint(
    ckpt_path: Path | str, device: torch.device, no_triton: bool = True, checkpoint_blocks: bool = False
) -> tuple[Wave103TorchModel, str, dict[str, Any]]:
    """Polymorphically load a Wave 105 `.pt` (`s2_coinc` or `a2_s2`) into PyTorch."""
    blob = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg_dict = dict(blob.get("cfg", {}))
    sd = dict(blob["model"] if ("model" in blob and blob["model"] is not None) else blob["state_dict"])
    ro_raw = dict(cfg_dict.get("readout_cfg", {}))
    attn_raw = dict(cfg_dict.get("attn_cfg", {}))
    d_c, n_heads = int(cfg_dict.get("d_c", 1024)), int(cfg_dict.get("n_heads", 16))
    bf16 = bool(cfg_dict.get("bfloat16_weights", True)) and (device.type == "cuda")
    disable_triton = should_disable_triton(device, no_triton=no_triton)

    ro_spec = Wave105EvalReadoutSpec(
        readout_mode=str(ro_raw.get("readout_mode", "s2_coinc")),
        d_model_ri=int(ro_raw.get("d_model_ri", 2 * d_c)),
        vocab_size=int(ro_raw.get("vocab_size", 50_257)),
        vocab_pad=int(ro_raw.get("vocab_pad", 50_304)),
        chunk_tokens=min(WAVE105_AUDIT_DEFAULT_CHUNK, int(ro_raw.get("chunk_tokens", WAVE105_AUDIT_DEFAULT_CHUNK))),
        head_vocab=int(ro_raw.get("head_vocab", WAVE105_A2_HEAD_VOCAB)),
        num_clusters=int(ro_raw.get("num_clusters", WAVE105_A2_NUM_CLUSTERS)),
        cluster_cap=int(ro_raw.get("cluster_cap", WAVE105_A2_CLUSTER_CAP)),
        tail_dim=int(ro_raw.get("tail_dim", WAVE105_A2_TAIL_DIM)),
        coinc_max=float(ro_raw.get("coinc_max", WAVE105_S2_COINC_MAX)),
        beta_max=float(ro_raw.get("beta_max", WAVE105_BETA_MAX)),
        beta_floor_ratio=float(ro_raw.get("beta_floor_ratio", 0.125)),
        beta_slope=float(ro_raw.get("beta_slope", 0.50)),
    )
    n_layers = int(cfg_dict.get("num_layers", 12))
    topo = "unlooped_12l" if n_layers == 12 else "unlooped_8l"
    w102_cfg = Wave102ModelConfig(
        d_c=d_c,
        n_heads=n_heads,
        topology_mode=topo,
        mlp_mode="dense_4x",
        attn_cfg=TpuBornAttnConfig(window_size=int(attn_raw.get("window_size", 256)), use_pallas=False),
        readout_cfg=FactoredReadoutConfig(
            d_model_ri=ro_spec.d_model_ri, proj_dim=0, vocab_size=ro_spec.vocab_size, vocab_pad=ro_spec.vocab_pad, chunk_tokens=ro_spec.chunk_tokens
        ),
        ve_num_phases=int(cfg_dict.get("ve_num_phases", 128)),
        num_ve_banks=int(cfg_dict.get("num_ve_banks", 3)),
        max_seq_len=max(2048, int(cfg_dict.get("max_seq_len", 2048))),
        bos_token_id=int(cfg_dict.get("bos_token_id", 50_256)),
        bfloat16_weights=bf16,
        checkpoint_blocks=bool(checkpoint_blocks),
    )
    inner = Wave102XLAAndLoopedQuantumGPT(w102_cfg)
    delattr(inner, "readout")
    inner.load_state_dict({k: v for k, v in sd.items() if not k.startswith("readout.")}, strict=True)
    ro = Wave105TorchReadout(ro_spec, bf16=bf16)
    ro.load_state_dict({k[len("readout."):]: v for k, v in sd.items() if k.startswith("readout.")}, strict=True)
    model = Wave103TorchModel(inner, ro, cfg_dict).to(device).eval()  # type: ignore[arg-type]
    return model, f"wave105_{ro_spec.readout_mode}", {"cfg": cfg_dict, "meta": blob.get("meta", {}), "disable_triton": disable_triton}


def run_wave105_p8_audit(model: Wave103TorchModel, device: torch.device, seq_len: int) -> dict[str, Any]:
    """Verify `P8` FP8 drift (`<= 0.005`) and exact `INT8_DELTA == 0.0`."""
    ro: Wave105TorchReadout = model.readout  # type: ignore[assignment]
    v_eff, seq_p = model.valid_vocab_size, min(64, int(seq_len))
    torch.manual_seed(1337)
    x_p = torch.randint(0, max(2, v_eff - 1), (2, seq_p), device=device, dtype=torch.long)
    y_p = torch.randint(0, max(2, v_eff - 1), (2, seq_p), device=device, dtype=torch.long)
    with torch.no_grad():
        h_p = model.forward_features(x_p)
        loss_bf16 = float(ro.forward_loss(h_p, y_p, eval_mode=True, use_cuda_fp8=False).item())
        loss_fp8 = float(ro.forward_loss(h_p, y_p, eval_mode=True, use_cuda_fp8=(device.type == "cuda")).item())
        drift = abs(loss_fp8 - loss_bf16)

        before = float(model.forward_loss(x_p, y_p, eval_mode=True).item())
        exp_in = model.inner.read_in.phase_table.export_int8()
        exp_ve = [b.phase_table.export_int8() for b in model.inner.ve_banks]
        ro_tables = ("w_root", "w_fine") if ro.readout_mode == "a2_s2" else ("w_vocab",)
        exp_ro = {k: _quantize_int8_row_deq(getattr(ro, k)) for k in ro_tables}

        model.inner.read_in.phase_table.phase_fp32.zero_()
        for b in model.inner.ve_banks:
            b.phase_table.phase_fp32.zero_()
        for k in ro_tables:
            getattr(ro, k).zero_()

        model.inner.read_in.phase_table.load_int8_(exp_in)
        for b, q_ve in zip(model.inner.ve_banks, exp_ve):
            b.phase_table.load_int8_(q_ve)
        for k, (q_w, sc_w) in exp_ro.items():
            p_t = getattr(ro, k)
            deq = q_w.to(device=p_t.device, dtype=torch.float32) * sc_w.to(device=p_t.device, dtype=torch.float32)
            p_t.copy_(deq.to(dtype=p_t.dtype))
        after = float(model.forward_loss(x_p, y_p, eval_mode=True).item())
        int8_delta = abs(before - after)
    return {
        "cuda_fp8_tested": bool(device.type == "cuda"),
        "loss_bf16": round(loss_bf16, 6),
        "loss_fp8": round(loss_fp8, 6),
        "fp8_drift_nats": round(drift, 6),
        "fp8_drift_ok": bool(drift <= WAVE105_AUDIT_P8_MAX_DRIFT),
        "int8_delta": int8_delta,
        "int8_delta_exact_zero": bool(int8_delta == 0.0),
    }


def run_wave105_bsimple_audit(
    model: Wave103TorchModel, device: torch.device, num_microbatches: int, micro_batch: int, seq_len: int, batch_source: str
) -> dict[str, Any]:
    """Measure unbiased McCandlish `B_simple` across `all`, `phase_tables`, `trunk_muon`, `readout_head`."""
    t0 = time.perf_counter()
    torch.manual_seed(W103_PROBE_DEFAULT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(W103_PROBE_DEFAULT_SEED)
    model.train()
    named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    param_groups = {n: classify_wave103_param_group(n) for n, _ in named_params}
    grad_sum_cpu = {n: torch.zeros_like(p, device="cpu", dtype=torch.float32) for n, p in named_params}
    small_norm2: dict[str, float] = {"all": 0.0, "trunk_muon": 0.0, "readout_head": 0.0, "phase_tables": 0.0}

    src_obj: Any = None
    if batch_source == "train":
        src_obj = BOSAlignedMultiShardStreamer(shard_paths=discover_available_fineweb_shards(max_shards=2), max_streams=max(64, micro_batch * num_microbatches))
    elif batch_source == "val":
        src_obj = _open_token_source(DEFAULT_FINEWEB_VAL_PATH)

    b_small = int(micro_batch) * int(seq_len)
    losses: list[float] = []
    for k in range(1, int(num_microbatches) + 1):
        xb, yb = _sample_probe_batch(src_obj, batch_source, k - 1, (micro_batch, seq_len), model.valid_vocab_size)
        x_dev, y_dev = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss = model.forward_loss(x_dev, y_dev, eval_mode=False)
        loss.backward()
        losses.append(float(loss.detach().item()))
        with torch.no_grad():
            for n, p in named_params:
                if p.grad is None:
                    continue
                gf = p.grad.detach().float()
                n2 = float(gf.square().sum().item())
                small_norm2["all"] += n2
                grp = param_groups[n]
                if grp in small_norm2:
                    small_norm2[grp] += n2
                grad_sum_cpu[n].add_(gf.cpu())

    big_norm2: dict[str, float] = {"all": 0.0, "trunk_muon": 0.0, "readout_head": 0.0, "phase_tables": 0.0}
    inv_k = 1.0 / float(num_microbatches)
    for n, g_tot in grad_sum_cpu.items():
        n2_big = float((g_tot * inv_k).square().sum().item())
        big_norm2["all"] += n2_big
        grp = param_groups[n]
        if grp in big_norm2:
            big_norm2[grp] += n2_big

    stats = {grp: _compute_b_simple(small_norm2[grp], big_norm2[grp], num_microbatches, b_small) for grp in ("all", "trunk_muon", "readout_head", "phase_tables")}
    b_ph, b_ro = float(stats["phase_tables"]["b_simple_tokens"]), float(stats["readout_head"]["b_simple_tokens"])
    model.eval()
    return {
        "batch_source": batch_source,
        "num_microbatches": int(num_microbatches),
        "b_small_tokens": b_small,
        "b_big_tokens": int(num_microbatches) * b_small,
        "mean_loss": round(sum(losses) / max(len(losses), 1), 4),
        "b_simple": stats,
        "phase_to_readout_ratio": round(b_ph / b_ro, 2) if (b_ph > 0.0 and b_ro > 0.0) else -1.0,
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 105 Local GPU Auditor (`P7`, `P8`, `B_simple`).")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--label", type=str, default="w105_audit")
    p.add_argument("--val-path", type=Path, default=DEFAULT_FINEWEB_VAL_PATH)
    p.add_argument("--seq-len", type=int, default=WAVE105_AUDIT_DEFAULT_SEQ)
    p.add_argument("--batch-size", type=int, default=WAVE105_AUDIT_DEFAULT_BATCH)
    p.add_argument("--max-rare-tokens", type=int, default=WAVE103_DEFAULT_MAX_RARE_TOKENS)
    p.add_argument("--run-p7", action="store_true")
    p.add_argument("--run-p8", action="store_true")
    p.add_argument("--run-bsimple", action="store_true")
    p.add_argument("--bsimple-microbatches", type=int, default=W103_PROBE_NUM_MICROBATCHES)
    p.add_argument("--bsimple-micro-batch", type=int, default=W103_PROBE_MICRO_BATCH)
    p.add_argument("--bsimple-source", type=str, default="train", choices=["train", "val", "synthetic"])
    p.add_argument("--json-out", type=Path, required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, arch, _ = load_wave105_torch_checkpoint(args.ckpt, device=device, no_triton=True, checkpoint_blocks=bool(device.type == "cuda" and args.run_bsimple))
    ro: Wave105TorchReadout = model.readout  # type: ignore[assignment]
    out: dict[str, Any] = {
        "label": str(args.label),
        "ckpt": str(args.ckpt),
        "arch": arch,
        "device": str(device),
        "beta_eff": round(float(ro.compute_beta_eff().item()), 4),
        "gamma_coinc": round(float(ro.compute_gamma(ro.coinc_raw).item()), 4),
    }
    if ro.readout_mode == "a2_s2":
        out["gamma_fine"] = round(float(ro.compute_gamma(ro.coinc_fine_raw).item()), 4)

    if args.run_p7:
        with _TrainingShardReadSpy() as spy:
            d_cfg = DownstreamEvalConfig(max_examples=128, seq_len=int(args.seq_len), batch_size=int(args.batch_size), eval_vocab_chunk=WAVE105_AUDIT_DEFAULT_CHUNK)
            t_spec = TokenBatchEvalSpec(
                val_path=args.val_path,
                max_rare_tokens=int(args.max_rare_tokens),
                zipf_source="val",
                induction_seq_lens=(128,),
                eval_batches=2 if int(args.max_rare_tokens) <= 8192 else 8,
            )
            ind_m = evaluate_induction_and_mqar(model, t_spec, d_cfg)
            zipf_m = evaluate_rare_rep_and_zipf_deciles(model, t_spec, d_cfg)
            if spy.violations:
                raise RuntimeError(f"Training-shard read violations detected: {spy.violations}")
            out["p7_downstream"] = {"induction_and_mqar": ind_m, "rare_rep_and_zipf": zipf_m, "training_shard_read_violations": spy.violations}
        print(f"[W105 P7] {args.label} | Ind@128={ind_m['induction'][0]['query_top1_acc']*100:.2f}% | MQAR-32={ind_m['mqar'][-1]['query_top1_acc']*100:.2f}% | D7-9={zipf_m['zipf_deciles']['rare_d7_d9_ce']:.4f}", flush=True)

    if args.run_p8:
        out["p8_quantization"] = run_wave105_p8_audit(model, device, int(args.seq_len))
        print(f"[W105 P8] {args.label} | {out['p8_quantization']}", flush=True)

    if args.run_bsimple:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        out["b_simple_audit"] = run_wave105_bsimple_audit(model, device, int(args.bsimple_microbatches), int(args.bsimple_micro_batch), W103_PROBE_SEQ_LEN, str(args.bsimple_source))
        bs = out["b_simple_audit"]
        print(f"[W105 B_simple] {args.label} | all={bs['b_simple']['all']['b_simple_tokens']} ph={bs['b_simple']['phase_tables']['b_simple_tokens']} tr={bs['b_simple']['trunk_muon']['b_simple_tokens']} ro={bs['b_simple']['readout_head']['b_simple_tokens']} ph/ro={bs['phase_to_readout_ratio']}x", flush=True)

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[W105 AUDIT DONE] Saved -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
