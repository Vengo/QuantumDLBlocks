"""Option 2.6 Tail-Ablation Optimizer: 3-Group Clipping, Real-Stiefel Retraction, & EMA.

When to Use This Building Block:
- Use `Option26TailOptimizerConfig`, `partition_option26_tail_parameters`,
  `Option26TailRiemannianOptimizer`, `build_option26_tail_optimizer`, and
  `Option26TailManifoldEma` for Option 2.6 `Ranks > 50` tail ablation runs (`K=64`, Arm A
  diffuse Kraus bath `u_diff`/`v_diff` on `St(2*D, r_diff)`, and Arm B `TN-gram` memory).
- Preserves exact Option 2.6 parameter routing while adding:
  1. `adam_ngram` (zero-WD `AdamW` at `3x` `adam_body_lr = 9.0e-4`) for any `"ngram"` param.
  2. `muon_real_unitary` (`readout.u_diff`, `readout.v_diff` in `St(2*D, r_diff)`) updated with
     tangent-projected Polar Express + `fp32` thin-QR (`_retract_real_stiefel_qr`) or `NS-3`
     polar retraction (`_retract_real_stiefel_ns3`), zero `eigh`.
  3. Independent 3-group gradient clipping `(backbone, embed_readout, ngram)` with a single
     batched `torch._foreach_norm` + single `.tolist()` host sync and `last_grad_telemetry`.
  4. `Option26TailManifoldEma` extending `Wave110CudaAsyncManifoldEma` with real SVD polar
     retraction on `.u_diff` / `.v_diff` during `export_state_dict()`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from qdlblocks.models.option26_highway_gpt import (
    OPTION26_DEFAULT_ADAM_BETAS,
    OPTION26_DEFAULT_ADAM_BODY_LR,
    OPTION26_DEFAULT_ADAM_EMBED_LR,
    OPTION26_DEFAULT_ADAM_READOUT_LR,
    OPTION26_DEFAULT_ADAM_TAU_LR,
    OPTION26_DEFAULT_GRAD_CLIP,
    OPTION26_DEFAULT_MUON_LR,
    OPTION26_DEFAULT_MUON_WD,
    OPTION26_DEFAULT_STIEFEL_PENALTY,
    _retract_complex_unitary_fp32,
)
from qdlblocks.optim.wave110_cuda_riemannian_muon import (
    W110_OPT_ADAM_EPS,
    W110_OPT_MUON_MOMENTUM,
    W110_OPT_MUON_MOMENTUM_INIT,
    W110_OPT_MUON_MOMENTUM_WARMUP,
    Wave110CudaAsyncManifoldEma,
    _apply_wd_step,
    _polar_express_complex_compiled,
    _polar_express_complex_eager,
    _polar_express_real_compiled,
    _polar_express_real_eager,
    _project_real_tangent_torch,
    _unitary_step_kernel_compiled,
    _unitary_step_kernel_eager,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
OP26_TAIL_ADAM_NGRAM_LR: float = 9.0e-4
OP26_TAIL_ADAM_NGRAM_WD: float = 0.0
OP26_TAIL_GRAD_CLIP_BACKBONE: float = 1.0
OP26_TAIL_GRAD_CLIP_EMBED_READOUT: float = 1.0
OP26_TAIL_GRAD_CLIP_NGRAM: float = 1.0
OP26_TAIL_GRAD_RATIO_ALERT: float = 10.0
OP26_TAIL_REAL_STIEFEL_NS_STEPS: int = 3
OP26_TAIL_VALID_RETRACT_MODES: tuple[str, ...] = ("qr", "ns3")
OP26_TAIL_REAL_UNITARY_SUFFIXES: tuple[str, ...] = (".u_diff", ".v_diff")


@dataclass(frozen=True)
class Option26TailOptimizerConfig:
    """Optimizer config for Option 2.6 tail ablations (3-group clipping + real Stiefel + Ngram)."""

    muon_lr: float = OPTION26_DEFAULT_MUON_LR
    muon_wd: float = OPTION26_DEFAULT_MUON_WD
    stiefel_penalty: float = OPTION26_DEFAULT_STIEFEL_PENALTY
    adam_body_lr: float = OPTION26_DEFAULT_ADAM_BODY_LR
    adam_tau_lr: float = OPTION26_DEFAULT_ADAM_TAU_LR
    adam_embed_lr: float = OPTION26_DEFAULT_ADAM_EMBED_LR
    adam_readout_lr: float = OPTION26_DEFAULT_ADAM_READOUT_LR
    adam_betas: tuple[float, float] = OPTION26_DEFAULT_ADAM_BETAS
    grad_clip_norm: float = OPTION26_DEFAULT_GRAD_CLIP
    adam_ngram_lr: float = OP26_TAIL_ADAM_NGRAM_LR
    adam_ngram_wd: float = OP26_TAIL_ADAM_NGRAM_WD
    separate_group_clip: bool = True
    grad_clip_norm_backbone: float = OP26_TAIL_GRAD_CLIP_BACKBONE
    grad_clip_norm_embed_readout: float = OP26_TAIL_GRAD_CLIP_EMBED_READOUT
    grad_clip_norm_ngram: float = OP26_TAIL_GRAD_CLIP_NGRAM
    real_stiefel_retract: str = "qr"

    def __post_init__(self) -> None:
        if self.real_stiefel_retract not in OP26_TAIL_VALID_RETRACT_MODES:
            raise ValueError(
                f"real_stiefel_retract must be in {OP26_TAIL_VALID_RETRACT_MODES}, got {self.real_stiefel_retract!r}"
            )


def _is_real_unitary_param(name: str, p: Tensor) -> bool:
    return p.ndim == 2 and (name.endswith(OP26_TAIL_REAL_UNITARY_SUFFIXES) or name in ("u_diff", "v_diff"))


def partition_option26_tail_parameters(model: nn.Module) -> dict[str, list[nn.Parameter]]:
    """Partition 100% of trainable params into Option 2.6 + `adam_ngram` + `muon_real_unitary`."""
    param_map = {name: p for name, p in model.named_parameters() if p.requires_grad}
    muon_complex_pairs: list[nn.Parameter] = []
    muon_complex_unitary: list[nn.Parameter] = []
    muon_real_matrices: list[nn.Parameter] = []
    muon_real_unitary: list[nn.Parameter] = []
    adam_embed: list[nn.Parameter] = []
    adam_body: list[nn.Parameter] = []
    adam_tau: list[nn.Parameter] = []
    adam_readout: list[nn.Parameter] = []
    adam_ngram: list[nn.Parameter] = []
    assigned_ids: set[int] = set()

    complex_free_suffixes = (".w_qkv_re", ".w_q_re", ".w_k_re", ".w_v_re", ".w_o_re", ".w_g_re")
    unitary_suffixes = (".h_res_unitary_re", ".h_res_re", ".m_beam_unitary_re")
    real_muon_suffixes = (".mlp.w_mod", ".mlp.w_up", ".mlp.w_down")

    for name, p in param_map.items():
        if id(p) in assigned_ids:
            continue
        if "ngram" in name.lower():
            adam_ngram.append(p)
            assigned_ids.add(id(p))
        elif _is_real_unitary_param(name, p):
            muon_real_unitary.append(p)
            assigned_ids.add(id(p))
        elif name.startswith("embed.") or name == "readout.w_vocab":
            adam_embed.append(p)
            assigned_ids.add(id(p))
        elif name == "readout.w_proj" and p.ndim == 2:
            muon_real_matrices.append(p)
            assigned_ids.add(id(p))
        elif name.startswith("readout."):
            adam_readout.append(p)
            assigned_ids.add(id(p))
        elif name.endswith((".tau_raw", ".attn_beta_raw")):
            adam_tau.append(p)
            assigned_ids.add(id(p))
        elif name.endswith(complex_free_suffixes) and p.ndim == 2:
            p_im = param_map.get(name[:-3] + "_im")
            if p_im is None or p_im.shape != p.shape:
                raise ValueError(f"Missing or mismatched _im partner for {name}")
            muon_complex_pairs.extend([p, p_im])
            assigned_ids.add(id(p))
            assigned_ids.add(id(p_im))
        elif name.endswith(unitary_suffixes) and p.ndim in (2, 3):
            p_im = param_map.get(name[:-3] + "_im")
            if p_im is None or p_im.shape != p.shape:
                raise ValueError(f"Missing or mismatched _im partner for {name}")
            if min(p.size(-2), p.size(-1)) >= 2:
                muon_complex_unitary.extend([p, p_im])
            else:
                adam_body.extend([p, p_im])
            assigned_ids.add(id(p))
            assigned_ids.add(id(p_im))
        elif name.endswith("_im") and (
            (name[:-3] + "_re").endswith(complex_free_suffixes) or (name[:-3] + "_re").endswith(unitary_suffixes)
        ):
            re_name = name[:-3] + "_re"
            p_re = param_map.get(re_name)
            if p_re is None or p_re.shape != p.shape:
                raise ValueError(f"Missing or mismatched _re partner for {name} (expected trainable {re_name})")
            continue
        elif name.endswith(real_muon_suffixes) and p.ndim == 2:
            muon_real_matrices.append(p)
            assigned_ids.add(id(p))
        else:
            adam_body.append(p)
            assigned_ids.add(id(p))

    if len(assigned_ids) != len(param_map) or (len(muon_complex_pairs) % 2 != 0) or (len(muon_complex_unitary) % 2 != 0):
        raise ValueError(f"Incomplete Option 2.6 tail parameter partition: {len(assigned_ids)} / {len(param_map)}")
    return {
        "muon_complex_pairs": muon_complex_pairs,
        "muon_complex_unitary": muon_complex_unitary,
        "muon_real_matrices": muon_real_matrices,
        "muon_real_unitary": muon_real_unitary,
        "adam_embed": adam_embed,
        "adam_body": adam_body,
        "adam_tau": adam_tau,
        "adam_readout": adam_readout,
        "adam_ngram": adam_ngram,
    }


def _retract_real_stiefel_qr(w_tmp: Tensor) -> Tensor:
    """Retract `(B, m, n)` (`m >= n`) real matrix onto `St(m, n)` via `fp32` thin-QR with sign fix."""
    q, r = torch.linalg.qr(w_tmp.float(), mode="reduced")
    diag_r = torch.diagonal(r, dim1=-2, dim2=-1)
    sign_d = torch.where(diag_r >= 0.0, diag_r.new_ones(()), -diag_r.new_ones(()))
    return q * sign_d.unsqueeze(-2)


def _retract_real_stiefel_ns3(w_tmp: Tensor, n_steps: int = OP26_TAIL_REAL_STIEFEL_NS_STEPS) -> Tensor:
    """Retract `(B, m, n)` (`m >= n`) real matrix onto `St(m, n)` via `fp32` `NS-3` polar iteration."""
    x = w_tmp.float()
    n_dim = int(x.size(-1))
    eye = torch.eye(n_dim, device=x.device, dtype=torch.float32).unsqueeze(0)
    frob = torch.sqrt((x * x).sum(dim=(-2, -1), keepdim=True) + 1.0e-12)
    max_frob = math.sqrt(float(n_dim)) * 1.15
    x = x * torch.where(frob > max_frob, max_frob / frob, frob.new_ones(()))
    for _ in range(max(1, int(n_steps))):
        gram = torch.bmm(x.transpose(-2, -1), x)
        x = torch.bmm(x, 1.5 * eye - 0.5 * gram)
    return x


def _classify_clip_group(name: str) -> str:
    if "ngram" in name.lower():
        return "ngram"
    if name.startswith("embed.") or name.startswith("readout."):
        return "embed_readout"
    return "backbone"


class Option26TailRiemannianOptimizer:
    """Single-sync 3-group clipped Riemannian Muon + real-Stiefel + Foreach AdamW optimizer."""

    def __init__(self, model: nn.Module, cfg: Option26TailOptimizerConfig | None = None) -> None:
        self.model = model
        self.cfg = cfg if cfg is not None else Option26TailOptimizerConfig()
        self.parts = partition_option26_tail_parameters(model)
        self.param_to_name = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
        self.step_count: int = 0
        self.skipped_steps: int = 0
        self._lr_scale: float = 1.0
        self.last_grad_telemetry: dict[str, float | bool] = {}

        self.muon_buf: dict[int, Tensor] = {}
        self.adam_m: dict[int, Tensor] = {}
        self.adam_v: dict[int, Tensor] = {}
        for key in ("muon_complex_pairs", "muon_complex_unitary", "muon_real_matrices", "muon_real_unitary"):
            for p in self.parts[key]:
                self.muon_buf[id(p)] = torch.zeros_like(p.data)
        for key in ("adam_embed", "adam_body", "adam_tau", "adam_readout", "adam_ngram"):
            for p in self.parts[key]:
                self.adam_m[id(p)] = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
                self.adam_v[id(p)] = torch.zeros(p.shape, device=p.device, dtype=torch.float32)

        self._all_params = [p for p in model.parameters() if p.requires_grad]
        self._clip_groups: dict[str, list[nn.Parameter]] = {"backbone": [], "embed_readout": [], "ngram": []}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self._clip_groups[_classify_clip_group(name)].append(p)

    @property
    def lr_scale(self) -> float:
        """Current multiplicative LR schedule factor."""
        return self._lr_scale

    @lr_scale.setter
    def lr_scale(self, value: float) -> None:
        self._lr_scale = float(value)

    def set_lr_scale(self, lr_scale: float) -> None:
        """Update multiplicative LR schedule scale."""
        self._lr_scale = float(lr_scale)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self._all_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def _collect_and_clip_grads(self) -> tuple[bool, float]:
        bb_grads = [p.grad for p in self._clip_groups["backbone"] if p.grad is not None]
        er_grads = [p.grad for p in self._clip_groups["embed_readout"] if p.grad is not None]
        ng_grads = [p.grad for p in self._clip_groups["ngram"] if p.grad is not None]
        all_grads = bb_grads + er_grads + ng_grads
        if not all_grads:
            self.last_grad_telemetry = {
                "grad_norm_backbone": 0.0,
                "grad_norm_embed_readout": 0.0,
                "grad_norm_ngram": 0.0,
                "grad_norm_ratio_er_over_bb": 0.0,
                "grad_norm_ratio_ng_over_bb": 0.0,
                "grad_norm_ratio_alert": False,
            }
            return True, 0.0

        on_cuda = all(g.is_cuda for g in all_grads)
        if on_cuda:
            vals = torch._foreach_norm([g.detach().float() for g in all_grads])
            raw_list = torch.stack(vals).tolist() if len({v.device for v in vals}) == 1 else [float(v.item()) for v in vals]
            sq_list = [v * v for v in raw_list]
        else:
            vals = [g.detach().float().square().sum() for g in all_grads]
            sq_list = torch.stack(vals).tolist() if len({v.device for v in vals}) == 1 else [float(v.item()) for v in vals]
        if not all(math.isfinite(x) for x in sq_list):
            self.last_grad_telemetry = {
                "grad_norm_backbone": float("nan"),
                "grad_norm_embed_readout": float("nan"),
                "grad_norm_ngram": float("nan"),
                "grad_norm_ratio_er_over_bb": float("nan"),
                "grad_norm_ratio_ng_over_bb": float("nan"),
                "grad_norm_ratio_alert": True,
            }
            return False, float("nan")

        n_bb, n_er = len(bb_grads), len(er_grads)
        g_bb = math.sqrt(sum(sq_list[:n_bb]))
        g_er = math.sqrt(sum(sq_list[n_bb : n_bb + n_er]))
        g_ng = math.sqrt(sum(sq_list[n_bb + n_er :]))
        g_total = math.sqrt(g_bb * g_bb + g_er * g_er + g_ng * g_ng)

        ratio_er_bb = g_er / max(g_bb, 1.0e-12)
        ratio_ng_bb = g_ng / max(g_bb, 1.0e-12)
        self.last_grad_telemetry = {
            "grad_norm_backbone": g_bb,
            "grad_norm_embed_readout": g_er,
            "grad_norm_ngram": g_ng,
            "grad_norm_ratio_er_over_bb": ratio_er_bb,
            "grad_norm_ratio_ng_over_bb": ratio_ng_bb,
            "grad_norm_ratio_alert": bool(
                ratio_er_bb > OP26_TAIL_GRAD_RATIO_ALERT or ratio_ng_bb > OP26_TAIL_GRAD_RATIO_ALERT
            ),
        }

        if self.cfg.separate_group_clip:
            clip_specs = (
                (bb_grads, g_bb, float(self.cfg.grad_clip_norm_backbone)),
                (er_grads, g_er, float(self.cfg.grad_clip_norm_embed_readout)),
                (ng_grads, g_ng, float(self.cfg.grad_clip_norm_ngram)),
            )
            for grp_grads, grp_norm, clip_lim in clip_specs:
                if grp_grads and clip_lim > 0.0 and grp_norm > clip_lim:
                    torch._foreach_mul_(grp_grads, clip_lim / max(grp_norm, 1.0e-12))
        else:
            clip_lim = float(self.cfg.grad_clip_norm)
            if clip_lim > 0.0 and g_total > clip_lim:
                torch._foreach_mul_(all_grads, clip_lim / max(g_total, 1.0e-12))
        return True, g_total

    @torch.no_grad()
    def step(self, lr_mult: float | None = None) -> dict[str, float | bool]:
        """Execute one 3-group-clipped, single-sync `isfinite`-guarded optimizer step."""
        is_ok, g_total = self._collect_and_clip_grads()
        if not is_ok:
            self.skipped_steps += 1
            return {"grad_norm": g_total, "skipped": True, **self.last_grad_telemetry}
        if not any(p.grad is not None for p in self._all_params):
            return {"grad_norm": 0.0, "skipped": False, **self.last_grad_telemetry}

        eff_mult = self._lr_scale if lr_mult is None else float(lr_mult) * self._lr_scale
        self.step_count += 1
        step_f = float(self.step_count)
        frac = min(1.0, step_f / float(W110_OPT_MUON_MOMENTUM_WARMUP))
        mom = (1.0 - frac) * W110_OPT_MUON_MOMENTUM_INIT + frac * W110_OPT_MUON_MOMENTUM
        lr_muon = float(self.cfg.muon_lr) * eff_mult

        self._step_complex_unitary(lr_muon, mom)
        self._step_complex_free(lr_muon, mom)
        self._step_real_muon(lr_muon, mom)
        self._step_real_unitary(lr_muon, mom)
        self._step_adamw_foreach(step_f, eff_mult)
        return {"grad_norm": g_total, "skipped": False, **self.last_grad_telemetry}

    def _step_complex_unitary(self, lr_muon: float, mom: float) -> None:
        pairs = self.parts["muon_complex_unitary"]
        if not pairs:
            return
        groups: dict[tuple[int, int, int, bool], list[tuple[nn.Parameter, nn.Parameter]]] = {}
        for i in range(0, len(pairs), 2):
            pr, pi = pairs[i], pairs[i + 1]
            if pr.grad is None or pi.grad is None:
                continue
            m, n = int(pr.size(-2)), int(pr.size(-1))
            n_sl = int(pr.size(0)) if pr.ndim == 3 else 1
            groups.setdefault((max(m, n), min(m, n), n_sl, m < n), []).append((pr, pi))
        for (_, _, n_sl, flipped), items in groups.items():
            wr_l, wi_l, gr_l, gi_l, br_l, bi_l = [], [], [], [], [], []
            for pr, pi in items:
                wr = pr.data if pr.ndim == 3 else pr.data.unsqueeze(0)
                wi = pi.data if pi.ndim == 3 else pi.data.unsqueeze(0)
                gr = pr.grad if pr.grad.ndim == 3 else pr.grad.unsqueeze(0)
                gi = pi.grad if pi.grad.ndim == 3 else pi.grad.unsqueeze(0)
                br = self.muon_buf[id(pr)] if pr.ndim == 3 else self.muon_buf[id(pr)].unsqueeze(0)
                bi = self.muon_buf[id(pi)] if pi.ndim == 3 else self.muon_buf[id(pi)].unsqueeze(0)
                wr_l.append(wr)
                wi_l.append(wi)
                gr_l.append(gr)
                gi_l.append(gi)
                br_l.append(br)
                bi_l.append(bi)
            wr_s, wi_s = torch.cat(wr_l, 0), torch.cat(wi_l, 0)
            gr_s, gi_s = torch.cat(gr_l, 0), torch.cat(gi_l, 0)
            br_s, bi_s = torch.cat(br_l, 0), torch.cat(bi_l, 0)
            if flipped:
                wr_s, wi_s = wr_s.transpose(-2, -1).contiguous(), (-wi_s.transpose(-2, -1)).contiguous()
                gr_s, gi_s = gr_s.transpose(-2, -1).contiguous(), (-gi_s.transpose(-2, -1)).contiguous()
                br_s, bi_s = br_s.transpose(-2, -1).contiguous(), (-bi_s.transpose(-2, -1)).contiguous()
            hp_t = torch.tensor((lr_muon, mom), device=wr_s.device, dtype=torch.float32)
            fn = _unitary_step_kernel_compiled if wr_s.is_cuda else _unitary_step_kernel_eager
            wn_r, wn_i, bt_r, bt_i = fn(wr_s, wi_s, gr_s, gi_s, br_s, bi_s, hp_t)
            if wr_s.dtype == torch.float32:
                wn_r, wn_i = _retract_complex_unitary_fp32(wn_r, wn_i)
            if flipped:
                wn_r, wn_i = wn_r.transpose(-2, -1), -wn_i.transpose(-2, -1)
                bt_r, bt_i = bt_r.transpose(-2, -1), -bt_i.transpose(-2, -1)
            for idx_k, (pr, pi) in enumerate(items):
                off = idx_k * n_sl
                pr.data.copy_(wn_r[off : off + n_sl] if pr.ndim == 3 else wn_r[off])
                pi.data.copy_(wn_i[off : off + n_sl] if pi.ndim == 3 else wn_i[off])
                self.muon_buf[id(pr)].copy_(bt_r[off : off + n_sl] if pr.ndim == 3 else bt_r[off])
                self.muon_buf[id(pi)].copy_(bt_i[off : off + n_sl] if pi.ndim == 3 else bt_i[off])

    def _step_complex_free(self, lr_muon: float, mom: float) -> None:
        pairs = self.parts["muon_complex_pairs"]
        if not pairs:
            return
        one_m, wd = 1.0 - mom, float(self.cfg.muon_wd)
        groups: dict[tuple[int, int], list[tuple[nn.Parameter, nn.Parameter]]] = {}
        for i in range(0, len(pairs), 2):
            pr, pi = pairs[i], pairs[i + 1]
            if pr.grad is not None and pi.grad is not None:
                groups.setdefault((int(pr.size(-2)), int(pr.size(-1))), []).append((pr, pi))
        for (m_o, n_o), items in groups.items():
            flip = m_o < n_o
            gr_l, gi_l = [], []
            for pr, pi in items:
                br = (mom * self.muon_buf[id(pr)].float() + one_m * pr.grad.float()).to(pr.dtype)
                bi = (mom * self.muon_buf[id(pi)].float() + one_m * pi.grad.float()).to(pi.dtype)
                self.muon_buf[id(pr)].copy_(br)
                self.muon_buf[id(pi)].copy_(bi)
                gnr = (one_m * pr.grad.float() + mom * br.float()).to(pr.dtype).unsqueeze(0)
                gni = (one_m * pi.grad.float() + mom * bi.float()).to(pi.dtype).unsqueeze(0)
                if flip:
                    gnr, gni = gnr.transpose(-2, -1).contiguous(), (-gni.transpose(-2, -1)).contiguous()
                gr_l.append(gnr)
                gi_l.append(gni)
            g_re_s, g_im_s = torch.cat(gr_l, 0), torch.cat(gi_l, 0)
            pe_fn = _polar_express_complex_compiled if g_re_s.is_cuda else _polar_express_complex_eager
            ur_b, ui_b = pe_fn(g_re_s, g_im_s)
            lr_step = lr_muon * math.sqrt(max(1.0, float(m_o) / float(max(1, n_o))))
            for idx_k, (pr, pi) in enumerate(items):
                ur_i, ui_i = ur_b[idx_k], ui_b[idx_k]
                if flip:
                    ur_i, ui_i = ur_i.transpose(-2, -1), -ui_i.transpose(-2, -1)
                pr.data.copy_(_apply_wd_step(pr.data, ur_i, lr_step, wd, "cautious"))
                pi.data.copy_(_apply_wd_step(pi.data, ui_i, lr_step, wd, "cautious"))

    def _step_real_muon(self, lr_muon: float, mom: float) -> None:
        mats = self.parts["muon_real_matrices"]
        if not mats:
            return
        one_m, wd = 1.0 - mom, float(self.cfg.muon_wd)
        groups: dict[tuple[int, int], list[nn.Parameter]] = {}
        for p in mats:
            if p.grad is not None:
                groups.setdefault((int(p.size(-2)), int(p.size(-1))), []).append(p)
        for (m_o, n_o), items in groups.items():
            flip = m_o < n_o
            g_l = []
            for p in items:
                b = (mom * self.muon_buf[id(p)].float() + one_m * p.grad.float()).to(p.dtype)
                self.muon_buf[id(p)].copy_(b)
                gn = (one_m * p.grad.float() + mom * b.float()).to(p.dtype).unsqueeze(0)
                if flip:
                    gn = gn.transpose(-2, -1).contiguous()
                g_l.append(gn)
            g_s = torch.cat(g_l, 0)
            pe_fn = _polar_express_real_compiled if g_s.is_cuda else _polar_express_real_eager
            u_b = pe_fn(g_s)
            lr_step = lr_muon * math.sqrt(max(1.0, float(m_o) / float(max(1, n_o))))
            for idx_k, p in enumerate(items):
                u_i = u_b[idx_k].transpose(-2, -1) if flip else u_b[idx_k]
                p.data.copy_(_apply_wd_step(p.data, u_i, lr_step, wd, "cautious"))

    def _step_real_unitary(self, lr_muon: float, mom: float) -> None:
        mats = self.parts["muon_real_unitary"]
        if not mats or lr_muon <= 0.0:
            return
        one_m = 1.0 - mom
        use_qr = self.cfg.real_stiefel_retract == "qr"
        for p in mats:
            if p.grad is None:
                continue
            w, g, b = p.data.unsqueeze(0), p.grad.unsqueeze(0), self.muon_buf[id(p)].unsqueeze(0)
            flip = int(w.size(-2)) < int(w.size(-1))
            if flip:
                w = w.transpose(-2, -1).contiguous()
                g = g.transpose(-2, -1).contiguous()
                b = b.transpose(-2, -1).contiguous()
            bt = _project_real_tangent_torch(w, (mom * b.float() + one_m * g.float()).to(b.dtype))
            gt = _project_real_tangent_torch(w, (one_m * g.float() + mom * bt.float()).to(g.dtype))
            u0 = _polar_express_real_eager(gt)
            ut = _project_real_tangent_torch(w, u0)
            w_tmp = w.float() - lr_muon * ut.float()
            wn_f32 = _retract_real_stiefel_qr(w_tmp) if use_qr else _retract_real_stiefel_ns3(w_tmp)
            wn = wn_f32.to(p.dtype)
            bt = _project_real_tangent_torch(wn, bt)
            if flip:
                wn, bt = wn.transpose(-2, -1), bt.transpose(-2, -1)
            p.data.copy_(wn[0])
            self.muon_buf[id(p)].copy_(bt[0])

    def _step_adamw_foreach(self, step_f: float, lr_mult: float) -> None:
        b1, b2 = self.cfg.adam_betas
        eps = W110_OPT_ADAM_EPS
        bc1, bc2 = max(1.0 - (b1 ** step_f), 1.0e-12), max(1.0 - (b2 ** step_f), 1.0e-12)
        inv_s_bc2 = 1.0 / math.sqrt(bc2)
        adam_specs = {
            "adam_embed": (float(self.cfg.adam_embed_lr) * lr_mult, 0.0),
            "adam_body": (float(self.cfg.adam_body_lr) * lr_mult, 0.0),
            "adam_tau": (float(self.cfg.adam_tau_lr) * lr_mult, 0.0),
            "adam_readout": (float(self.cfg.adam_readout_lr) * lr_mult, 0.0),
            "adam_ngram": (float(self.cfg.adam_ngram_lr) * lr_mult, float(self.cfg.adam_ngram_wd)),
        }
        for bkt, (lr_f, wd_v) in adam_specs.items():
            if lr_f <= 0.0:
                continue
            ps, gs, ms, vs = [], [], [], []
            for p in self.parts[bkt]:
                if p.grad is not None:
                    ps.append(p.data)
                    gs.append(p.grad.float())
                    ms.append(self.adam_m[id(p)])
                    vs.append(self.adam_v[id(p)])
            if not ps:
                continue
            torch._foreach_mul_(ms, b1)
            torch._foreach_add_(ms, gs, alpha=1.0 - b1)
            torch._foreach_mul_(vs, b2)
            torch._foreach_addcmul_(vs, gs, gs, value=1.0 - b2)
            denoms = torch._foreach_sqrt(vs)
            torch._foreach_mul_(denoms, inv_s_bc2)
            torch._foreach_add_(denoms, eps)
            upds = torch._foreach_div(ms, denoms)
            step_sz = lr_f / bc1
            if wd_v <= 0.0:
                f32_p = [p for p in ps if p.dtype == torch.float32]
                f32_u = [u for p, u in zip(ps, upds) if p.dtype == torch.float32]
                if f32_p:
                    torch._foreach_add_(f32_p, f32_u, alpha=-step_sz)
                for p, u in zip(ps, upds):
                    if p.dtype != torch.float32:
                        p.copy_((p.float() - step_sz * u).to(p.dtype))
            else:
                for p, u in zip(ps, upds):
                    p.copy_(_apply_wd_step(p, u, step_sz, wd_v, "cautious"))


class Option26TailManifoldEma(Wave110CudaAsyncManifoldEma):
    """Async CPU Manifold EMA extending `Wave110CudaAsyncManifoldEma` with real `.u_diff`/`.v_diff` retraction."""

    def export_state_dict(self) -> dict[str, Tensor]:
        """Export manifold-projected CPU `state_dict`, applying SVD polar retraction on `.u_diff`/`.v_diff`."""
        out = super().export_state_dict()
        for k, arr in self._lin.items():
            low = k.lower()
            if arr.ndim == 2 and (low.endswith(OP26_TAIL_REAL_UNITARY_SUFFIXES) or low in ("u_diff", "v_diff")):
                arr_f = arr.astype(np.float32)
                if np.all(np.isfinite(arr_f)):
                    u, _, vt = np.linalg.svd(arr_f, full_matrices=False)
                    out[k] = torch.from_numpy((u @ vt).astype(np.float32)).to(self._dtypes[k])
        return out


def build_option26_tail_optimizer(
    model: nn.Module,
    cfg: Option26TailOptimizerConfig | None = None,
) -> Option26TailRiemannianOptimizer:
    """Build `Option26TailRiemannianOptimizer` with 3-group clipping, `adam_ngram`, and real Stiefel."""
    return Option26TailRiemannianOptimizer(model, cfg=cfg)


__all__ = [
    "OP26_TAIL_ADAM_NGRAM_LR",
    "OP26_TAIL_ADAM_NGRAM_WD",
    "OP26_TAIL_GRAD_RATIO_ALERT",
    "Option26TailManifoldEma",
    "Option26TailOptimizerConfig",
    "Option26TailRiemannianOptimizer",
    "build_option26_tail_optimizer",
    "partition_option26_tail_parameters",
]
