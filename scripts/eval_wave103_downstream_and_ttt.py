#!/usr/bin/env python3
"""Wave 103 Polymorphic PyTorch Evaluator: `P4` Carry+Cal, `P7` Zipf/Ind, `P8` FP8/INT8, & `wave83` Soup.

When to Use This Script:
- Evaluate harvested Wave 103 `.pt` checkpoints (`B0`, `B1`, `B2`, Track A `250M/500M/900M`)
  on `RTX 5060 Ti` (SM120 Triton-safe) or CPU with strict `_TrainingShardReadSpy` legality:
  1. `P4` zero-backward `<BOS>`-reset carry + strictly disjoint-dev `2D` `(beta_mult, lo_bias_delta)`
     calibration on `fineweb_val_000000.bin[14485760:14502144]` (`dev_start_idx >= 14_485_760`,
     disjoint from Official `[0:10485760]` and Zipf `[10485760:14485760]`) at `T=1024` & `T=2048`.
  2. `P7` `Ind@128`, `Rare-Rep`, `Zipf D0-D9` (`[10485760:14485760]`), and optional full 6-metric AR suite.
  3. `P8` `float8_e4m3fn` vs `bfloat16` drift (`<= 0.005` nats) and `INT8_DELTA == 0.0`.
  4. `wave83` Riemannian spectral soup (`readout.w_vocab` souped directly even for `B2`).

Why It Was Built & Provenance (`Wave 103` / `EXPERIMENT_PLAN_123.md` / Milestone `M2` / Rule 6):
- First-class `Build-Before-Launch` evaluation suite composing frozen Wave 102 `P4`/`P7`/`P8`
  primitives for Wave 103 `.pt` checkpoints without modifying Waves 95-102 or frozen files.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import sys
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
_SRC_DIR: Path = REPO_ROOT / "src"
for _p in (str(REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.kernels.tpu_pallas_born_attn import TpuBornAttnConfig  # noqa: E402
from qdlblocks.layers.fat_quantum_blocks import (  # noqa: E402
    complex_rms_norm,
    rational_sigmoid_01,
)
from qdlblocks.layers.wave102_unbounded_factored_readout import (  # noqa: E402
    WAVE102_FP8_ALIGN,
    WAVE102_HOMODYNE_FLOOR,
    WAVE102_HOMODYNE_RAMP_EPS,
    WAVE102_INT8_QMAX,
    WAVE102_INT8_SCALE_FLOOR,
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
from qdlblocks.models.wave96_quantum_speedrun_gpt import compute_wave96_doc_ids  # noqa: E402
from qdlblocks.models.wave102_torchtpu_bench_helpers import (  # noqa: E402
    _portable_fat_readin_forward,
    _portable_ve_bank_forward,
)
from qdlblocks.models.wave102_xla_and_looped_quantum_gpt import (  # noqa: E402
    Wave102ModelConfig,
    Wave102XLAAndLoopedQuantumGPT,
)
from qdlblocks.optim.wave102_xla_optimizers import blend_wave102_spectral_soup  # noqa: E402
from scripts.eval_downstream_ar import (  # noqa: E402
    DownstreamEvalConfig,
    TokenBatchEvalSpec,
    evaluate_induction_and_mqar,
    evaluate_rare_rep_and_zipf_deciles,
    run_downstream_suite,
)
from scripts.eval_wave102_test_time_and_downstream import (  # noqa: E402
    ALL_VALID_MODES,
    CarryEvalConfig,
    P4EvalCLIConfig,
    ScalarCalConfig,
    Shard0EvalRunSpec,
    _execute_p4_suite,
    should_disable_triton,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_123.md Section 3
# ==============================================================================
WAVE103_P4_DEV_START_IDX: int = 14_485_760
WAVE103_P4_DEV_TOKENS: int = 16_384
WAVE103_DEFAULT_SEQ_LEN: int = 1024
WAVE103_DEFAULT_BATCH_SIZE: int = 4
WAVE103_DEFAULT_VOCAB_CHUNK: int = 2048
WAVE103_DEFAULT_MAX_RARE_TOKENS: int = 4_000_000
WAVE103_P8_MAX_DRIFT_NATS: float = 0.005
WAVE103_TWO_PI: float = 2.0 * math.pi


def validate_wave103_disjoint_dev_split(dev_start_idx: int) -> None:
    """Enforce `dev_start_idx >= 14_485_760` (`[14485760:14502144]` disjoint from Shard-0 & Zipf)."""
    if int(dev_start_idx) < WAVE103_P4_DEV_START_IDX:
        raise ValueError(
            f"Wave 103 P4 dev split violation: dev_start_idx={dev_start_idx} < {WAVE103_P4_DEV_START_IDX} "
            f"(must be strictly disjoint from Official [0:10485760] and Zipf [10485760:14485760])."
        )


@dataclass(frozen=True)
class Wave103EvalReadoutSpec:
    """Readout specification extracted from Wave 103 `.pt` `cfg` (`<= 12` fields)."""

    readout_mode: str = "full_rank"
    d_model_ri: int = 2048
    vocab_size: int = 50_257
    vocab_pad: int = 50_304
    chunk_tokens: int = 2048
    subspace_m: int = 4
    codebook_c: int = 256
    res_dim: int = 128
    res_alpha: float = 0.25
    beta_floor_ratio: float = 0.125
    beta_slope: float = 0.50
    enable_int8_ste: bool = False


class Wave103TorchReadout(nn.Module):
    """PyTorch bridge readout supporting Wave 103 `full_rank` (`B0`/`B1`) & `cbow_subspace` (`B2`)."""

    def __init__(self, spec: Wave103EvalReadoutSpec, bf16: bool = True, subspace_grad: bool = False) -> None:
        super().__init__()
        self.cfg = spec
        self.readout_mode = str(spec.readout_mode)
        self.d_model_ri = int(spec.d_model_ri)
        self.vocab_size = int(spec.vocab_size)
        self.valid_vocab_size = int(spec.vocab_size)
        self.vocab_pad = int(spec.vocab_pad)
        self.chunk_tokens = int(spec.chunk_tokens)
        self.subspace_grad = bool(subspace_grad)
        self.beta_0 = WAVE102_PARSEVAL_C_STAR * math.sqrt(float(self.d_model_ri))
        self.beta_floor = float(spec.beta_floor_ratio) * self.beta_0
        self.beta_slope = float(spec.beta_slope)
        self.ramp_eps = WAVE102_HOMODYNE_RAMP_EPS
        self.born_floor = WAVE102_HOMODYNE_FLOOR
        w_dt = torch.bfloat16 if bf16 else torch.float32

        self.b_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.povm_theta = nn.Parameter(torch.zeros((self.vocab_pad,), dtype=torch.float32))
        self.lo_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.vac_proj = nn.Linear(self.d_model_ri, WAVE102_VACUUM_DIM, bias=False)
        self.lo_proj = nn.Linear(self.d_model_ri, 1, bias=False)
        if bf16:
            self.vac_proj.to(dtype=torch.bfloat16)
            self.lo_proj.to(dtype=torch.bfloat16)

        if self.readout_mode == "cbow_subspace":
            d_sub = self.d_model_ri // int(spec.subspace_m)
            self.dict_m = nn.Parameter(torch.zeros((int(spec.subspace_m), int(spec.codebook_c), d_sub), dtype=w_dt))
            self.p_res = nn.Parameter(torch.zeros((self.d_model_ri, int(spec.res_dim)), dtype=w_dt))
            self.r_vocab = nn.Parameter(torch.zeros((self.vocab_pad, int(spec.res_dim)), dtype=w_dt))
            self.register_buffer("code_idx", torch.zeros((self.vocab_pad, int(spec.subspace_m)), dtype=torch.int32), persistent=True)
            if self.subspace_grad:
                self.register_buffer("w_vocab", torch.zeros((self.vocab_pad, self.d_model_ri), dtype=w_dt), persistent=True)
            else:
                self.w_vocab = nn.Parameter(torch.zeros((self.vocab_pad, self.d_model_ri), dtype=w_dt))
        else:
            self.w_vocab = nn.Parameter(torch.zeros((self.vocab_pad, self.d_model_ri), dtype=w_dt))

        v_mask = (torch.arange(self.vocab_pad, dtype=torch.long) < self.vocab_size).to(torch.float32)
        self.register_buffer("valid_vocab_mask", v_mask, persistent=False)

    def compute_beta_eff(self) -> Tensor:
        acc_dt = torch.float64 if self.b_raw.dtype == torch.float64 else torch.float32
        z = self.beta_slope * self.b_raw.to(acc_dt)
        rad = torch.sqrt(z * z + 1.0)
        pos_factor = torch.where(z >= 0.0, rad + z, 1.0 / (rad + torch.abs(z)))
        return self.beta_floor + (self.beta_0 - self.beta_floor) * pos_factor

    def normalized_vocab_weights(self, work_dt: torch.dtype | None = None, eval_mode: bool = True) -> Tensor:
        acc_dt = torch.float64 if self.b_raw.dtype == torch.float64 else torch.float32
        if self.readout_mode == "cbow_subspace" and (self.subspace_grad or float(self.w_vocab.abs().max()) == 0.0):
            d_f = self.dict_m.to(acc_dt)
            d_u = d_f * torch.rsqrt(d_f.square().sum(dim=-1, keepdim=True) + WAVE102_NORM_EPS)
            m_sub = int(self.cfg.subspace_m)
            m_idx = torch.arange(m_sub, device=d_u.device, dtype=torch.long).unsqueeze(0)
            gath = d_u[m_idx, self.code_idx.long()].reshape(self.vocab_pad, self.d_model_ri)
            res = float(self.cfg.res_alpha) * torch.matmul(self.r_vocab.to(acc_dt), self.p_res.to(acc_dt).t())
            w_f = gath * (1.0 / math.sqrt(float(m_sub))) + res
        else:
            w_f = self.w_vocab.to(acc_dt)
            if bool(self.cfg.enable_int8_ste) and (not eval_mode):
                s_row = torch.maximum(w_f.abs().amax(dim=-1, keepdim=True) / WAVE102_INT8_QMAX, w_f.new_full((), WAVE102_INT8_SCALE_FLOOR))
                q_int = torch.clip(torch.round(w_f / s_row), -WAVE102_INT8_QMAX, WAVE102_INT8_QMAX)
                w_f = (q_int * s_row).detach() + (w_f - w_f.detach())
        w_eff = w_f * torch.rsqrt(w_f.square().sum(dim=-1, keepdim=True) + WAVE102_NORM_EPS) * self.valid_vocab_mask.to(acc_dt).unsqueeze(-1)
        return w_eff.to(dtype=work_dt) if (work_dt is not None and w_eff.dtype != work_dt) else w_eff

    def _compute_row_controls(self, h_ri: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        acc_dt = torch.float64 if h_ri.dtype == torch.float64 else torch.float32
        work_dt = _resolve_work_dtype(h_ri, h_ri.device)
        h_f = h_ri.to(acc_dt)
        xc_norm = (h_f * torch.rsqrt(h_f.square().sum(dim=-1, keepdim=True) + WAVE102_NORM_EPS)).to(dtype=work_dt)
        beta_eff = self.compute_beta_eff().to(acc_dt)
        xc_v = xc_norm if xc_norm.dtype == self.vac_proj.weight.dtype else xc_norm.to(self.vac_proj.weight.dtype)
        s_flat = (beta_eff * torch.rsqrt(1.0 + self.vac_proj(xc_v).to(acc_dt).square().sum(dim=-1))).reshape(-1)
        xc_lo = xc_norm if xc_norm.dtype == self.lo_proj.weight.dtype else xc_norm.to(self.lo_proj.weight.dtype)
        lo_raw = (self.lo_proj(xc_lo).to(acc_dt).squeeze(-1) + self.lo_bias.to(acc_dt)).reshape(-1)
        d_flat = WAVE102_LO_DETUNE_MAX * (lo_raw * torch.rsqrt(1.0 + lo_raw.square()))
        return xc_norm, s_flat, d_flat

    def forward_loss(self, h_ri: Tensor, targets: Tensor, eval_mode: bool = False, use_cuda_fp8: bool = False) -> Tensor:
        """Compute scalar homodyne CE loss (`0` forbidden ops; differentiable for `critical_batch_probe`)."""
        acc_dt = torch.float64 if h_ri.dtype == torch.float64 else torch.float32
        work_dt = _resolve_work_dtype(h_ri, h_ri.device)
        xc_norm, s_flat, d_flat = self._compute_row_controls(h_ri)
        w_eff = self.normalized_vocab_weights(work_dt=work_dt, eval_mode=eval_mode)
        w_pos = _algebraic_positive_weights(self.povm_theta.to(acc_dt), WAVE102_POVM_WEIGHT_FLOOR) * self.valid_vocab_mask.to(acc_dt)

        x_flat, y_flat = xc_norm.reshape(-1, self.d_model_ri), targets.reshape(-1).long()
        valid_all = (y_flat >= 0) & (y_flat < self.vocab_size)
        inv_denom = 1.0 / torch.maximum(valid_all.to(acc_dt).sum(), x_flat.new_full((), 1.0, dtype=acc_dt))
        col_valid = torch.arange(self.vocab_pad, device=h_ri.device) < self.vocab_size
        n_tok, c_sz = x_flat.size(0), max(1, min(self.chunk_tokens, x_flat.size(0)))

        tot = x_flat.new_zeros((), dtype=acc_dt)
        for s0 in range(0, n_tok, c_sz):
            s1 = min(n_tok, s0 + c_sz)
            xc, yc = x_flat[s0:s1], y_flat[s0:s1]
            can_fp8 = bool(
                use_cuda_fp8 and xc.is_cuda and xc.dtype == torch.bfloat16
                and (xc.size(0) % WAVE102_FP8_ALIGN == 0) and (self.d_model_ri % WAVE102_FP8_ALIGN == 0) and (self.vocab_pad % WAVE102_FP8_ALIGN == 0)
            )
            r_val = (_CudaFp8LinearFn.apply(xc, w_eff) if can_fp8 else F.linear(xc, w_eff)).to(acc_dt)
            u = 1.0 + WAVE102_SINGLE_FOCK_SCALE * (s_flat[s0:s1].unsqueeze(1) * r_val - d_flat[s0:s1].unsqueeze(1))
            up = 0.5 * (u + torch.sqrt(u.square() + self.ramp_eps))
            v_row = (yc >= 0) & (yc < self.vocab_size)
            yc_safe = torch.where(v_row, yc, yc.new_zeros(()))
            _, nll = homodyne_rescaled_intens_and_nll(up, w_pos, yc_safe, self.born_floor, col_valid=col_valid)
            tot = tot + (nll * v_row.to(acc_dt) * inv_denom).sum()
        return tot

    @torch.no_grad()
    def eval_per_token_nll_and_top1(self, h_3d: Tensor, y_b: Tensor, eval_vocab_chunk: int = 2048) -> tuple[Tensor, Tensor]:
        """Fast zero-backward `(nll_bt, hit_bt)` extractor compatible with `eval_downstream_ar.py`."""
        acc_dt = torch.float64 if h_3d.dtype == torch.float64 else torch.float32
        work_dt = _resolve_work_dtype(h_3d, h_3d.device)
        xc_norm, s_flat, d_flat = self._compute_row_controls(h_3d)
        w_t = self.normalized_vocab_weights(work_dt=work_dt, eval_mode=True)[: self.vocab_size].t().contiguous()
        w_pos = _algebraic_positive_weights(self.povm_theta[: self.vocab_size].to(acc_dt), WAVE102_POVM_WEIGHT_FLOOR).float()

        x_flat, y_flat = xc_norm.reshape(-1, self.d_model_ri), y_b.reshape(-1).long()
        n_tok = x_flat.size(0)
        c_sz = max(1, min(int(eval_vocab_chunk), n_tok))
        nll_out = torch.zeros((n_tok,), device=h_3d.device, dtype=torch.float32)
        hit_out = torch.zeros((n_tok,), device=h_3d.device, dtype=torch.bool)
        for s0 in range(0, n_tok, c_sz):
            s1 = min(n_tok, s0 + c_sz)
            yc = y_flat[s0:s1]
            valid = (yc >= 0) & (yc < self.vocab_size)
            yc_safe = torch.where(valid, yc, yc.new_zeros(()))
            r_val = torch.mm(x_flat[s0:s1], w_t).float()
            u = 1.0 + WAVE102_SINGLE_FOCK_SCALE * (s_flat[s0:s1].float().unsqueeze(1) * r_val - d_flat[s0:s1].float().unsqueeze(1))
            up = 0.5 * (u + torch.sqrt(u.square() + self.ramp_eps))
            intens, nll_raw = homodyne_rescaled_intens_and_nll(up, w_pos, yc_safe, self.born_floor)
            nll_out[s0:s1] = torch.where(valid, nll_raw, nll_raw.new_zeros(())).float()
            hit_out[s0:s1] = (intens.argmax(dim=-1) == yc_safe) & valid
        return nll_out.view(y_b.shape), hit_out.view(y_b.shape)


class Wave103TorchModel(nn.Module):
    """PyTorch wrapper matching Wave 103 `.pt` checkpoints and Wave 102 `P4`/`P7` eval hooks."""

    def __init__(self, inner: Wave102XLAAndLoopedQuantumGPT, readout: Wave103TorchReadout, cfg_dict: dict[str, Any]) -> None:
        super().__init__()
        self.inner = inner
        self.readout = readout
        self.cfg_dict = cfg_dict
        self.cfg = inner.cfg
        self.bos_token_id = inner.bos_token_id
        self.valid_vocab_size = readout.valid_vocab_size
        self.resid_scale = float(cfg_dict.get("resid_scale", 1.0))

    def forward_features(self, idx: Tensor) -> Tensor:
        if abs(self.resid_scale - 1.0) <= 1.0e-7 or bool(getattr(self.inner, "is_looped", False)):
            return self.inner.forward_features(idx)
        doc_ids = compute_wave96_doc_ids(idx, self.bos_token_id)
        x_0 = _portable_fat_readin_forward(self.inner.read_in.fat_readin, idx, doc_ids)
        ves = [_portable_ve_bank_forward(bank, idx) for bank in self.inner.ve_banks]
        cos_4d, sin_4d = self.inner.rope.get_cos_sin(idx.size(1), dtype=x_0.dtype)
        x, n_tot, n_half, enc_states = x_0, len(self.inner.blocks), len(self.inner.blocks) // 2, []
        for idx_l, blk in enumerate(self.inner.blocks):
            if idx_l >= n_half and enc_states and self.inner.skip_weights is not None:
                sk = rational_sigmoid_01(self.inner.skip_weights[idx_l - n_half].float()).to(x.dtype)
                x = x + sk * enc_states.pop()
            x = self.inner.psi0_highway(x, x_0, idx_l)
            ve_l = self.inner._ve_for_layer(idx_l, n_tot, ves)
            x = self.inner._run_block(blk, x, x_0, cos_4d, sin_4d, (doc_ids, ve_l, self.resid_scale))
            if idx_l < n_half:
                enc_states.append(x)
        return complex_rms_norm(x, eps=self.inner.cfg.eps)

    def extract_readout_features(self, idx: Tensor) -> Tensor:
        return self.forward_features(idx)

    def forward_loss(self, idx: Tensor, targets: Tensor, eval_mode: bool = False) -> Tensor:
        return self.readout.forward_loss(self.forward_features(idx), targets, eval_mode=eval_mode)

    @torch.no_grad()
    def prepare_eval_cache(self) -> None:
        pass

    @torch.no_grad()
    def export_int8_tables(self) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {"read_in": self.inner.read_in.phase_table.export_int8()}
        for i, bank in enumerate(self.inner.ve_banks):
            out[f"ve_{i}"] = bank.phase_table.export_int8()
        if self.readout.readout_mode == "full_rank":
            wf = self.readout.w_vocab.detach().float()
            sc = torch.maximum(wf.abs().amax(dim=-1, keepdim=True) / WAVE102_INT8_QMAX, wf.new_full((), WAVE102_INT8_SCALE_FLOOR))
            out["w_vocab_q"] = torch.clip(torch.round(wf / sc), -WAVE102_INT8_QMAX, WAVE102_INT8_QMAX).to(torch.int8).cpu()
            out["w_vocab_scale"] = sc.cpu()
        return out

    @torch.no_grad()
    def load_int8_tables_(self, exported: dict[str, Tensor]) -> None:
        self.inner.read_in.phase_table.load_int8_(exported["read_in"])
        for i, bank in enumerate(self.inner.ve_banks):
            key = f"ve_{i}"
            if key in exported:
                bank.phase_table.load_int8_(exported[key])
        if self.readout.readout_mode == "full_rank" and "w_vocab_q" in exported:
            w_deq = exported["w_vocab_q"].to(device=self.readout.w_vocab.device, dtype=torch.float32) * exported["w_vocab_scale"].to(device=self.readout.w_vocab.device, dtype=torch.float32)
            self.readout.w_vocab.copy_(w_deq.to(dtype=self.readout.w_vocab.dtype))


def load_wave103_torch_checkpoint(
    ckpt_path: Path | str,
    device: torch.device,
    no_triton: bool = False,
    subspace_grad: bool = False,
    checkpoint_blocks: bool | None = None,
) -> tuple[Wave103TorchModel, str, dict[str, Any]]:
    """Polymorphically load a Wave 103 `.pt` (`B0`/`B1`/`B2`) into `Wave103TorchModel` (`<= 8` args)."""
    blob = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg_dict = dict(blob.get("cfg", {}))
    sd = dict(blob["model"] if ("model" in blob and blob["model"] is not None) else blob["state_dict"])
    ro_raw = dict(cfg_dict.get("readout_cfg", {}))
    attn_raw = dict(cfg_dict.get("attn_cfg", {}))
    d_c = int(cfg_dict.get("d_c", 1024))
    n_heads = int(cfg_dict.get("n_heads", 16))
    bf16 = bool(cfg_dict.get("bfloat16_weights", True)) and (device.type == "cuda")
    disable_triton = should_disable_triton(device, no_triton=no_triton)

    ro_spec = Wave103EvalReadoutSpec(
        readout_mode=str(ro_raw.get("readout_mode", "cbow_subspace" if "readout.dict_m" in sd else "full_rank")),
        d_model_ri=int(ro_raw.get("d_model_ri", 2 * d_c)),
        vocab_size=int(ro_raw.get("vocab_size", 50_257)),
        vocab_pad=int(ro_raw.get("vocab_pad", 50_304)),
        chunk_tokens=min(2048, int(ro_raw.get("chunk_tokens", 2048))),
        subspace_m=int(ro_raw.get("subspace_m", 4)),
        codebook_c=int(ro_raw.get("codebook_c", 256)),
        res_dim=int(ro_raw.get("res_dim", 128)),
        res_alpha=float(ro_raw.get("res_alpha", 0.25)),
        beta_floor_ratio=float(ro_raw.get("beta_floor_ratio", 0.125)),
        beta_slope=float(ro_raw.get("beta_slope", 0.50)),
        enable_int8_ste=bool(ro_raw.get("enable_int8_ste", False)),
    )
    n_layers = int(cfg_dict.get("num_layers", 8))
    topo = "unlooped_12l" if n_layers == 12 else "unlooped_8l"
    ckpt_blk = (device.type == "cuda" and n_layers >= 12 and bool(subspace_grad)) if checkpoint_blocks is None else bool(checkpoint_blocks)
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
        checkpoint_blocks=ckpt_blk,
    )
    inner = Wave102XLAAndLoopedQuantumGPT(w102_cfg)
    delattr(inner, "readout")
    trunk_sd = {k: v for k, v in sd.items() if not k.startswith("readout.")}
    ro_sd = {k[len("readout."):]: v for k, v in sd.items() if k.startswith("readout.")}
    inner.load_state_dict(trunk_sd, strict=True)

    ro = Wave103TorchReadout(ro_spec, bf16=bf16, subspace_grad=subspace_grad)
    if ro_spec.readout_mode == "cbow_subspace" and "w_vocab" not in ro_sd:
        ro_sd["w_vocab"] = torch.zeros((ro_spec.vocab_pad, ro_spec.d_model_ri), dtype=torch.bfloat16 if bf16 else torch.float32)
    ro.load_state_dict(ro_sd, strict=True)

    model = Wave103TorchModel(inner, ro, cfg_dict).to(device).eval()
    return model, f"wave103_{ro_spec.readout_mode}", {"cfg": cfg_dict, "meta": blob.get("meta", {}), "disable_triton": disable_triton}


def run_p8_verification(model: Wave103TorchModel, device: torch.device, seq_len: int) -> dict[str, Any]:
    """Verify `P8` FP8 vs BF16 drift (`<= 0.005` nats) and `INT8_DELTA == 0.0` on `Wave103TorchModel`."""
    v_eff = model.valid_vocab_size
    seq_p = min(64, int(seq_len))
    torch.manual_seed(1337)
    x_p = torch.randint(0, max(2, v_eff - 1), (2, seq_p), device=device, dtype=torch.long)
    y_p = torch.randint(0, max(2, v_eff - 1), (2, seq_p), device=device, dtype=torch.long)
    with torch.no_grad():
        h_p = model.forward_features(x_p)
        loss_bf16 = float(model.readout.forward_loss(h_p, y_p, eval_mode=True, use_cuda_fp8=False).item())
        loss_fp8 = float(model.readout.forward_loss(h_p, y_p, eval_mode=True, use_cuda_fp8=(device.type == "cuda")).item())
        drift = abs(loss_fp8 - loss_bf16)

        before = model.forward_loss(x_p, y_p, eval_mode=True).item()
        exported = model.export_int8_tables()
        model.inner.read_in.phase_table.phase_fp32.zero_()
        for bank in model.inner.ve_banks:
            bank.phase_table.phase_fp32.zero_()
        if model.readout.readout_mode == "full_rank":
            model.readout.w_vocab.zero_()
        model.load_int8_tables_(exported)
        after = model.forward_loss(x_p, y_p, eval_mode=True).item()
        int8_delta = abs(float(before) - float(after))
    return {
        "cuda_fp8_tested": bool(device.type == "cuda"),
        "loss_bf16": round(loss_bf16, 6),
        "loss_fp8": round(loss_fp8, 6),
        "fp8_drift_nats": round(drift, 6),
        "fp8_drift_ok": bool(drift <= WAVE103_P8_MAX_DRIFT_NATS),
        "int8_delta": int8_delta,
        "int8_delta_exact_zero": bool(int8_delta == 0.0),
    }


def _extract_sd_from_blob(blob: dict[str, Any], path: Path) -> dict[str, Tensor]:
    sd = blob["model"] if ("model" in blob and blob["model"] is not None) else blob.get("state_dict")
    if sd is None or not isinstance(sd, dict):
        raise KeyError(f"Checkpoint {path} missing 'model'/'state_dict'")
    return dict(sd)


def _build_soup_checkpoint(ckpt_a: Path, ckpt_b: Path, out_ckpt: Path, device: torch.device) -> tuple[Path, dict[str, float]]:
    return _build_multi_soup_checkpoint([ckpt_a, ckpt_b], out_ckpt, device)


def _build_multi_soup_checkpoint(
    ckpt_paths: list[Path], out_ckpt: Path, device: torch.device
) -> tuple[Path, dict[str, Any]]:
    """Soup 2+ Wave 103 `.pt` checkpoints via `wave83` Riemannian spectral blend + exact $S^1$ circular mean."""
    if len(ckpt_paths) < 2:
        raise ValueError(f"Spectral soup requires >= 2 checkpoints, got {len(ckpt_paths)}.")
    blobs = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpt_paths]
    sds = [_extract_sd_from_blob(b, p) for b, p in zip(blobs, ckpt_paths)]
    int_buffers: dict[str, Tensor] = {}
    phase_keys: list[str] = []
    for k in list(sds[0].keys()):
        if not sds[0][k].is_floating_point() and sds[0][k].numel() > 1:
            int_buffers[k] = sds[-1][k].detach().clone() if k in sds[-1] else sds[0][k].detach().clone()
            for sd in sds:
                sd.pop(k, None)
        elif "phase_fp32" in k.lower() and all(k in sd for sd in sds):
            phase_keys.append(k)

    blended_sd: dict[str, Tensor] = {k: v.detach().clone() for k, v in sds[0].items()}
    metrics: dict[str, Any] = {}
    for idx in range(1, len(sds)):
        alpha = 1.0 / float(idx + 1)
        blended_sd, step_m = blend_wave102_spectral_soup(
            blended_sd, sds[idx], alpha=alpha, mode="riemannian_spectral", compute_device=device
        )
        metrics = {k: float(v) for k, v in step_m.items()}

    ro_cfg0 = dict(blobs[0].get("cfg", {}).get("readout_cfg", {}))
    snap_int8 = any(bool(b.get("cfg", {}).get("readout_cfg", {}).get("enable_int8_ste", False)) for b in blobs)
    ro_mode0 = str(ro_cfg0.get("readout_mode", "full_rank"))
    n_ck = float(len(sds))
    for k in phase_keys:
        c_sum = sum(torch.cos(sd[k].float()) for sd in sds) / n_ck
        s_sum = sum(torch.sin(sd[k].float()) for sd in sds) / n_ck
        r2 = c_sum * c_sum + s_sum * s_sum
        ang = torch.where(r2 > 1.0e-12, torch.atan2(s_sum, c_sum), sds[-1][k].float())
        ang = torch.remainder(ang + math.pi, WAVE103_TWO_PI) - math.pi
        if snap_int8:
            q_ph = ((torch.round(ang * (128.0 / math.pi)).to(torch.int64) + 128) & 255) - 128
            ang = q_ph.float() * (math.pi / 128.0)
        blended_sd[k] = ang.to(dtype=blended_sd[k].dtype, device=blended_sd[k].device)

    if snap_int8 and ro_mode0 == "full_rank" and "readout.w_vocab" in blended_sd:
        w_t = blended_sd["readout.w_vocab"]
        wf = w_t.float()
        sc = torch.maximum(wf.abs().amax(dim=-1, keepdim=True) / WAVE102_INT8_QMAX, wf.new_full((), WAVE102_INT8_SCALE_FLOOR))
        q_w = torch.clip(torch.round(wf / sc), -WAVE102_INT8_QMAX, WAVE102_INT8_QMAX)
        blended_sd["readout.w_vocab"] = (q_w * sc).to(dtype=w_t.dtype, device=w_t.device)

    for k, buf in int_buffers.items():
        blended_sd[k] = buf
    metrics["num_checkpoints"] = len(ckpt_paths)
    out_cfg = dict(blobs[0].get("cfg", {}))
    if snap_int8 and isinstance(out_cfg.get("readout_cfg"), dict):
        out_cfg["readout_cfg"] = {**out_cfg["readout_cfg"], "enable_int8_ste": True}
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_ckpt.with_suffix(".soup.tmp")
    torch.save(
        {
            "model": {k: v.detach().cpu() for k, v in blended_sd.items()},
            "cfg": out_cfg,
            "meta": {**dict(blobs[0].get("meta", {})), "soup_sources": [str(p) for p in ckpt_paths], "soup_metrics": metrics},
        },
        tmp,
    )
    tmp.replace(out_ckpt)
    return out_ckpt, metrics


def resolve_soup_ckpt_paths(raw_items: list[str] | None) -> list[Path]:
    """Parse space- and/or comma-separated `--soup-ckpts` arguments into `list[Path]`."""
    paths: list[Path] = []
    for item in raw_items or []:
        for part in str(item).split(","):
            tok = part.strip()
            if tok:
                paths.append(Path(tok))
    return paths


def run_wave103_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Execute requested Wave 103 `P4`, `P7` (`Zipf`/`Ind@128`), `P8`, and `wave83` soup checks (`<= 8` args)."""
    validate_wave103_disjoint_dev_split(int(args.dev_start_idx))
    modes = tuple(m.strip() for m in str(args.modes).split(",") if m.strip())
    if not modes or any(m not in ALL_VALID_MODES for m in modes):
        raise ValueError(f"Invalid --modes {modes}")

    dev = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    soup_list = resolve_soup_ckpt_paths(getattr(args, "soup_ckpts", None))
    soup_info: dict[str, Any] | None = None
    if soup_list:
        if len(soup_list) < 2:
            raise ValueError(f"--soup-ckpts requires >= 2 checkpoints, got {len(soup_list)}.")
        soup_out = Path(args.soup_out) if args.soup_out is not None else soup_list[0].with_name(f"{soup_list[0].stem}_multi_soup.pt")
        eval_ckpt, soup_metrics = _build_multi_soup_checkpoint(soup_list, soup_out, dev)
        soup_info = {"soup_ckpt": str(soup_out), "soup_sources": [str(p) for p in soup_list], "soup_metrics": soup_metrics}
    elif args.checkpoint is not None:
        eval_ckpt = Path(args.checkpoint)
        if args.ema_checkpoint is not None:
            soup_out = Path(args.soup_out) if args.soup_out is not None else eval_ckpt.with_name(f"{eval_ckpt.stem}_soup.pt")
            eval_ckpt, soup_metrics = _build_soup_checkpoint(eval_ckpt, Path(args.ema_checkpoint), soup_out, dev)
            soup_info = {"soup_ckpt": str(soup_out), "soup_sources": [str(args.checkpoint), str(args.ema_checkpoint)], "soup_metrics": soup_metrics}
    else:
        raise ValueError("Either --checkpoint or --soup-ckpts must be provided.")

    model, arch, meta = load_wave103_torch_checkpoint(eval_ckpt, dev, no_triton=bool(args.no_triton))
    eff_max_tok = 0 if bool(args.rep64k_only) else int(args.max_tokens)
    eff_rep64k = bool(args.rep64k or args.rep64k_only)
    cli_cfg = P4EvalCLIConfig(
        checkpoint=eval_ckpt,
        val_path=Path(args.val_path),
        modes=modes,
        carry_cfg=CarryEvalConfig(
            seq_len=int(args.seq_len),
            batch_size=int(args.batch_size),
            eval_vocab_chunk_size=int(args.eval_vocab_chunk),
            no_triton=bool(args.no_triton),
        ),
        cal_cfg=ScalarCalConfig(
            dev_start_idx=int(args.dev_start_idx),
            dev_tokens=int(args.dev_tokens),
            official_test_end_idx=WAVE103_P4_DEV_START_IDX,
        ),
        run_spec=Shard0EvalRunSpec(max_tokens=eff_max_tok, evaluate_rep64k=eff_rep64k, verify_zero_peek=True),
    )

    report: dict[str, Any] = {"checkpoint": str(eval_ckpt), "arch": arch, "device": str(dev), "soup": soup_info}
    with _TrainingShardReadSpy() as spy:
        if eff_max_tok > 0 or eff_rep64k:
            report["p4"] = _execute_p4_suite(model, arch, meta, cli_cfg)
        if args.eval_zipf or args.eval_downstream:
            d_cfg = DownstreamEvalConfig(
                max_examples=int(args.max_examples), seq_len=int(args.seq_len), batch_size=int(args.batch_size), eval_vocab_chunk=int(args.eval_vocab_chunk)
            )
            t_spec = TokenBatchEvalSpec(
                val_path=Path(args.val_path),
                max_rare_tokens=int(args.max_rare_tokens),
                zipf_source=str(args.zipf_source),
                induction_seq_lens=(128,) if not args.eval_downstream else (128, 256, 1024),
                eval_batches=2 if args.max_rare_tokens <= 8192 else 8,
            )
            if args.eval_downstream:
                report["p7_downstream"] = run_downstream_suite(model, meta, d_cfg, t_spec)
            else:
                report["p7_induction"] = evaluate_induction_and_mqar(model, t_spec, d_cfg)
                report["p7_rare_rep_and_zipf"] = evaluate_rare_rep_and_zipf_deciles(model, t_spec, d_cfg)
        if args.eval_p8:
            report["p8"] = run_p8_verification(model, dev, int(args.seq_len))

    if spy.violations:
        raise RuntimeError(f"Training-shard read violations detected: {spy.violations}")
    report["training_shard_read_violations"] = spy.violations
    report["zero_backward_verified"] = all(p.grad is None for p in model.parameters())
    if args.json_out is not None:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 103 P4/P7/P8/Soup Evaluator")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--ema-checkpoint", type=Path, default=None)
    p.add_argument("--soup-ckpts", type=str, nargs="+", default=None)
    p.add_argument("--soup-out", type=Path, default=None)
    p.add_argument("--val-path", type=Path, default=DEFAULT_FINEWEB_VAL_PATH)
    p.add_argument("--modes", type=str, default="baseline,carry_plus_cal")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    p.add_argument("--seq-len", type=int, default=WAVE103_DEFAULT_SEQ_LEN)
    p.add_argument("--batch-size", type=int, default=WAVE103_DEFAULT_BATCH_SIZE)
    p.add_argument("--eval-vocab-chunk", type=int, default=WAVE103_DEFAULT_VOCAB_CHUNK)
    p.add_argument("--dev-start-idx", type=int, default=WAVE103_P4_DEV_START_IDX)
    p.add_argument("--dev-tokens", type=int, default=WAVE103_P4_DEV_TOKENS)
    p.add_argument("--max-rare-tokens", type=int, default=WAVE103_DEFAULT_MAX_RARE_TOKENS)
    p.add_argument("--max-examples", type=int, default=500)
    p.add_argument("--zipf-source", type=str, default="shard0_disjoint", choices=("shard0_disjoint", "bpe_rank_zipf"))
    p.add_argument("--eval-zipf", action="store_true")
    p.add_argument("--eval-downstream", action="store_true")
    p.add_argument("--eval-p8", action="store_true")
    p.add_argument("--rep64k", action="store_true")
    p.add_argument("--rep64k-only", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-triton", action="store_true")
    p.add_argument("--json-out", "--out-json", dest="json_out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    rep = run_wave103_eval(parse_args(argv))
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
