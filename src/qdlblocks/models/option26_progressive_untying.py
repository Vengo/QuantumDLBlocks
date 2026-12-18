"""Progressive Binary Untying, Depth Ramping & Middle-Stack Looping for `Option26HighwayGPT`.

When to Use This Building Block:
- Use `ProgressiveUntyingController` to train a `16L` `Option26HighwayGPT` with exact
  `0.000000` forward loss shock, zero `torch.compile` recompilation, and zero EMA/optimizer
  rebuilds across three progressive curricula:
  - `binary_4_2_1`: Iso-FLOP `16L` binary untying (`x4` -> `x2` @ `25%` -> `x1` @ `50%`).
  - `depth_ramp_4_8_16`: Wall-clock depth ramp (`4L` `0-15%` -> `8L x2` `15-30%` ->
    `16L x2+x2` `30-50%` -> `16L` untied `50-100%`) using exact-identity Fermi-Dirac highways
    (`scale = 0`, `H^res = I_r`, `alpha_fd = b_fd = 0`) on newly activated blocks.
  - `middle_stack_3_2_1`: `arXiv:2610.40325`-style Middle-Stack Looping (`L0..L1` Prelude +
    `L14..L15` Postlude untied from Step 0; Middle `12L` `L2..L13` tied `x3` `0-25%` ->
    `L6..L13 x2` `25-50%` -> untied `16L` `50-100%`).
- Keeps per-layer `Option26FermiDiracMHCHighway`, `mixer_scale`, `mlp_scale`, and attention
  `tau_raw`/`attn_beta_raw` **untied from Step 0** (`~0.021%` params — quantum *Loop LoRA*).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn

from qdlblocks.layers.option26_highway import Option26AsymmetricBlock, Option26FermiDiracMHCHighway
from qdlblocks.models.option26_highway_gpt import Option26HighwayGPT

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
UNTIE_MACRO_BLOCK_SIZE: int = 4
UNTIE_VALID_MODES: tuple[str, ...] = ("none", "binary_4_2_1", "depth_ramp_4_8_16", "depth_ramp_v2", "middle_stack_3_2_1")
UNTIE_SPLIT1_FRAC: float = 0.25
UNTIE_SPLIT2_FRAC: float = 0.50
RAMP_TO_8L_FRAC: float = 0.15
RAMP_TO_16L_FRAC: float = 0.30
RAMP_UNTIE_FRAC: float = 0.50
RAMP_V2_TO_8L_FRAC: float = 0.08
RAMP_V2_TO_16L_FRAC: float = 0.22
RAMP_V2_8L_SPLIT_FRAC: float = 0.15
RAMP_V2_KEEP_SCALE_MULT: float = 0.65
RAMP_V2_CLONE_SCALE_MULT: float = 0.35
UNTIE_SPECIALIZED_PREFIXES: tuple[str, ...] = ("mixer_highway.", "mlp_highway.")
UNTIE_SPECIALIZED_EXACT: tuple[str, ...] = ("mixer_scale", "mlp_scale", "mixer.tau_raw", "mixer.attn_beta_raw")
UNTIE_SPEC_PROBE_SUFFIXES: tuple[str, ...] = ("mixer.w_qkv_re", "mixer.w_o_re", "mlp.w_up", "mlp.w_down")


def is_block_param_tied(rel_name: str) -> bool:
    """Return True if a block-relative parameter participates in macro-block weight tying."""
    if rel_name in UNTIE_SPECIALIZED_EXACT:
        return False
    return not any(rel_name.startswith(pref) for pref in UNTIE_SPECIALIZED_PREFIXES)


def resolve_binary_tie_groups(num_layers: int, stage: int, macro_size: int = UNTIE_MACRO_BLOCK_SIZE) -> list[tuple[int, ...]]:
    """Build layer-index tie groups for `stage in (4, 2, 1)` over `num_layers` (`16L = 4 x [K,K,K,A]`)."""
    n_l, m_sz, st = int(num_layers), int(macro_size), int(stage)
    if st <= 1:
        return []
    if n_l % (m_sz * st) != 0:
        raise ValueError(f"num_layers={n_l} must be divisible by macro_size*stage={m_sz * st}")
    n_macro = n_l // m_sz
    groups: list[tuple[int, ...]] = []
    for g0 in range(0, n_macro, st):
        for offset in range(m_sz):
            groups.append(tuple((g0 + k) * m_sz + offset for k in range(st)))
    return groups


def resolve_middle_stack_tie_groups(num_layers: int, phase: int) -> list[tuple[int, ...]]:
    """Build `arXiv:2610.40325` Middle-Stack tie groups on `16L`: `L0..L1` Prelude + `L2..L13` (`3x4`) + `L14..L15` Postlude."""
    if int(num_layers) != 16:
        raise ValueError(f"middle_stack_3_2_1 currently expects num_layers=16, got {num_layers}")
    if int(phase) == 0:
        return [(2, 6, 10), (3, 7, 11), (4, 8, 12), (5, 9, 13)]
    if int(phase) == 1:
        return [(6, 10), (7, 11), (8, 12), (9, 13)]
    return []


def resolve_depth_ramp_spec(num_layers: int, phase: int) -> tuple[int, list[tuple[int, ...]]]:
    """Return `(active_num_layers, layer_tie_groups)` for `depth_ramp_4_8_16` phase `0..3`."""
    if int(num_layers) != 16:
        raise ValueError(f"depth_ramp_4_8_16 expects num_layers=16, got {num_layers}")
    p = int(phase)
    if p == 0:
        return 4, []
    if p == 1:
        return 8, [(0, 4), (1, 5), (2, 6), (3, 7)]
    if p == 2:
        return 16, [(0, 4), (1, 5), (2, 6), (3, 7), (8, 12), (9, 13), (10, 14), (11, 15)]
    return 16, []


@torch.no_grad()
def _reset_highway_to_exact_identity(hw: Option26FermiDiracMHCHighway, opt: Any = None) -> None:
    """Set `alpha_fd = b_fd = 0` and `H^res = I_r` so `scale = 0` yields an exact `0.0`-shock identity block."""
    hw.alpha_fd.data.zero_()
    hw.b_fd.data.zero_()
    eye_r = torch.eye(hw.rank, device=hw.h_res_unitary_re.device, dtype=hw.h_res_unitary_re.dtype).unsqueeze(0)
    hw.h_res_unitary_re.data.copy_(eye_r.expand_as(hw.h_res_unitary_re))
    hw.h_res_unitary_im.data.zero_()
    if opt is not None:
        for p in (hw.alpha_fd, hw.b_fd, hw.h_res_unitary_re, hw.h_res_unitary_im):
            pid = id(p)
            if pid in getattr(opt, "muon_buf", {}):
                opt.muon_buf[pid].zero_()
            if pid in getattr(opt, "adam_m", {}):
                opt.adam_m[pid].zero_()
            if pid in getattr(opt, "adam_v", {}):
                opt.adam_v[pid].zero_()


@torch.no_grad()
def _copy_param_and_opt_state(src: nn.Parameter, dst: nn.Parameter, opt: Any = None) -> None:
    """Copy parameter data and matching Muon/Adam optimizer buffers from `src` to `dst`."""
    dst.data.copy_(src.data)
    if opt is None:
        return
    sid, did = id(src), id(dst)
    if sid in getattr(opt, "muon_buf", {}) and did in opt.muon_buf:
        opt.muon_buf[did].copy_(opt.muon_buf[sid])
    if sid in getattr(opt, "adam_m", {}) and did in opt.adam_m:
        opt.adam_m[did].copy_(opt.adam_m[sid])
    if sid in getattr(opt, "adam_v", {}) and did in opt.adam_v:
        opt.adam_v[did].copy_(opt.adam_v[sid])


@torch.no_grad()
def _set_highway_hres_identity(hw: Option26FermiDiracMHCHighway, opt: Any = None) -> None:
    """Set only `H^res = I_r` (preserving `alpha_fd`, `b_fd`, `h_pre`, `h_post`) so `I_r @ U == U`."""
    eye_r = torch.eye(hw.rank, device=hw.h_res_unitary_re.device, dtype=hw.h_res_unitary_re.dtype).unsqueeze(0)
    hw.h_res_unitary_re.data.copy_(eye_r.expand_as(hw.h_res_unitary_re))
    hw.h_res_unitary_im.data.zero_()
    if opt is not None:
        for p in (hw.h_res_unitary_re, hw.h_res_unitary_im):
            pid = id(p)
            if pid in getattr(opt, "muon_buf", {}):
                opt.muon_buf[pid].zero_()


@torch.no_grad()
def _copy_ema_block(ema: Any, src_i: int, dst_i: int, scale_mult: float, reset_hres: bool) -> None:
    """Copy CPU EMA host weights from `blocks.{src_i}` to `blocks.{dst_i}` with optional scale split & `H^res=I`."""
    if ema is None or (not getattr(ema, "initialized", False)):
        return
    src_pref, dst_pref = f"blocks.{src_i}.", f"blocks.{dst_i}."
    for k in list(ema._lin.keys()):
        if not k.startswith(src_pref):
            continue
        dst_k = dst_pref + k[len(src_pref) :]
        arr = np.asarray(ema._lin[k], dtype=np.float32).copy()
        if dst_k.endswith((".mixer_scale", ".mlp_scale")):
            arr = arr * float(scale_mult)
        elif reset_hres and dst_k.endswith(".h_res_unitary_re"):
            r_dim = arr.shape[-1]
            arr = np.broadcast_to(np.eye(r_dim, dtype=np.float32), arr.shape).copy()
        elif reset_hres and dst_k.endswith(".h_res_unitary_im"):
            arr = np.zeros_like(arr, dtype=np.float32)
        ema._lin[dst_k] = arr


@torch.no_grad()
def _scale_ema_block_resid(ema: Any, blk_i: int, scale_mult: float) -> None:
    """Multiply CPU EMA `mixer_scale` and `mlp_scale` for `blocks.{blk_i}` by `scale_mult`."""
    if ema is None or (not getattr(ema, "initialized", False)):
        return
    for suf in ("mixer_scale", "mlp_scale"):
        k = f"blocks.{blk_i}.{suf}"
        if k in ema._lin:
            ema._lin[k] = np.asarray(ema._lin[k], dtype=np.float32) * float(scale_mult)


@torch.no_grad()
def _sync_ema_for_block_indices(model: Option26HighwayGPT, ema: Any, block_indices: list[int]) -> None:
    """Align CPU EMA host buffers for newly activated blocks so both raw and EMA see `0.0` expansion shock."""
    if ema is None:
        return
    ema.flush()
    if not getattr(ema, "initialized", False):
        return
    prefixes = tuple(f"blocks.{i}." for i in block_indices)
    for name, p in model.named_parameters():
        if name.startswith(prefixes) and name in ema._lin:
            ema._lin[name] = np.asarray(p.data.detach().float().cpu().numpy(), dtype=np.float32).copy()


class ProgressiveUntyingController:
    """Unified virtual-tying, depth-ramping, and middle-stack looping controller (`0.0` split/expansion shock)."""

    def __init__(
        self,
        model: Option26HighwayGPT,
        mode: str = "binary_4_2_1",
        macro_size: int = UNTIE_MACRO_BLOCK_SIZE,
    ) -> None:
        if mode not in UNTIE_VALID_MODES:
            raise ValueError(f"Unsupported untie mode={mode!r}; expected one of {UNTIE_VALID_MODES}")
        self.model = model
        self.mode = str(mode)
        self.macro_size = int(macro_size)
        self.num_layers = len(model.blocks)
        self.phase: int = 0
        self.stage: int = 4 if self.mode == "binary_4_2_1" else (3 if self.mode == "middle_stack_3_2_1" else 1)
        self.events: list[dict[str, Any]] = []

        self._block_param_maps: list[dict[str, nn.Parameter]] = [
            {n: p for n, p in blk.named_parameters() if p.requires_grad} for blk in model.blocks
        ]
        self._layer_groups: list[tuple[int, ...]] = []
        self._param_groups: list[tuple[nn.Parameter, ...]] = []
        self._apply_phase_layout(0)
        if self._param_groups:
            self.sync_weights_from_canonical()

    def _apply_phase_layout(self, phase: int) -> None:
        self.phase = int(phase)
        if self.mode == "none":
            self.stage = 1
            self.model.active_num_layers = None
            self._layer_groups = []
        elif self.mode == "binary_4_2_1":
            st_map = {0: 4, 1: 2, 2: 1}
            self.stage = st_map.get(self.phase, 1)
            self.model.active_num_layers = None
            self._layer_groups = resolve_binary_tie_groups(self.num_layers, self.stage, self.macro_size)
        elif self.mode == "middle_stack_3_2_1":
            st_map = {0: 3, 1: 2, 2: 1}
            self.stage = st_map.get(self.phase, 1)
            self.model.active_num_layers = None
            self._layer_groups = resolve_middle_stack_tie_groups(self.num_layers, self.phase)
        elif self.mode == "depth_ramp_4_8_16":
            n_act, l_grps = resolve_depth_ramp_spec(self.num_layers, self.phase)
            self.model.active_num_layers = n_act
            self.stage = 2 if l_grps else 1
            self._layer_groups = l_grps
        elif self.mode == "depth_ramp_v2":
            if self.num_layers <= 8:
                self.model.active_num_layers = 4 if self.phase == 0 else self.num_layers
            else:
                self.model.active_num_layers = 4 if self.phase == 0 else (8 if self.phase == 1 else self.num_layers)
            self.stage = 1
            self._layer_groups = []
        self._rebuild_param_groups()

    def _rebuild_param_groups(self) -> None:
        p_groups: list[tuple[nn.Parameter, ...]] = []
        for l_grp in self._layer_groups:
            ref_map = self._block_param_maps[l_grp[0]]
            rel_names = sorted(n for n in ref_map if is_block_param_tied(n))
            for li in l_grp[1:]:
                cand_map = self._block_param_maps[li]
                if sorted(n for n in cand_map if is_block_param_tied(n)) != rel_names:
                    raise ValueError(f"Mismatched block params at layer {li} vs {l_grp[0]}")
            for rn in rel_names:
                p_groups.append(tuple(self._block_param_maps[li][rn] for li in l_grp))
        self._param_groups = p_groups

    def active_unique_trunk_params(self) -> dict[str, int]:
        """Count active vs unique trunk parameters and untied per-loop quantum *Loop LoRA* params."""
        n_act = self.num_layers if self.model.active_num_layers is None else int(self.model.active_num_layers)
        total_trunk = sum(p.numel() for blk in self.model.blocks for p in blk.parameters() if p.requires_grad)
        active_trunk = sum(p.numel() for blk in list(self.model.blocks)[:n_act] for p in blk.parameters() if p.requires_grad)
        tied_redundant = sum((len(g) - 1) * g[0].numel() for g in self._param_groups)
        untied_loop_lora = sum(
            p.numel()
            for i in range(n_act)
            for rn, p in self._block_param_maps[i].items()
            if not is_block_param_tied(rn)
        )
        return {
            "phase": int(self.phase),
            "stage": int(self.stage),
            "active_layers": int(n_act),
            "total_trunk_params": int(total_trunk),
            "active_trunk_params": int(active_trunk),
            "unique_trunk_params": int(active_trunk - tied_redundant),
            "untied_loop_lora_params": int(untied_loop_lora),
        }

    @torch.no_grad()
    def sync_weights_from_canonical(self) -> float:
        """Broadcast canonical layer weights to every tied copy, returning max pre-sync abs diff."""
        max_diff = 0.0
        for grp in self._param_groups:
            src = grp[0].data
            for dst in grp[1:]:
                diff = float((dst.data - src).abs().max().item())
                if diff > max_diff:
                    max_diff = diff
                dst.data.copy_(src)
        return max_diff

    @torch.no_grad()
    def synchronize_tied_grads(self) -> None:
        """Sum tied grads scaled by `1/sqrt(K)` so global L2 norm & Adam moments match exact tying."""
        for grp in self._param_groups:
            inv_sqrt_k = 1.0 / math.sqrt(float(len(grp)))
            acc: torch.Tensor | None = None
            for p in grp:
                if p.grad is not None:
                    g_f = p.grad.float()
                    acc = g_f if acc is None else (acc + g_f)
            if acc is None:
                continue
            acc.mul_(inv_sqrt_k)
            for p in grp:
                if p.grad is None:
                    p.grad = acc.to(dtype=p.dtype)
                else:
                    p.grad.copy_(acc.to(dtype=p.grad.dtype))

    @torch.no_grad()
    def _activate_depth_ramp_blocks(self, src_start: int, dst_blocks: list[int], opt: Any = None, ema: Any = None) -> None:
        """Clone trained trunk weights into newly activated blocks with exact-identity `scale=0` highways."""
        for dst_i in dst_blocks:
            src_i = src_start + (dst_i % self.macro_size)
            src_map, dst_map = self._block_param_maps[src_i], self._block_param_maps[dst_i]
            for rn, p_src in src_map.items():
                if is_block_param_tied(rn) or rn in ("mixer.tau_raw", "mixer.attn_beta_raw"):
                    _copy_param_and_opt_state(p_src, dst_map[rn], opt)
            blk = self.model.blocks[dst_i]
            assert isinstance(blk, Option26AsymmetricBlock)
            _reset_highway_to_exact_identity(blk.mixer_highway, opt)
            _reset_highway_to_exact_identity(blk.mlp_highway, opt)
            blk.mixer_scale.data.zero_()
            blk.mlp_scale.data.zero_()
            if opt is not None:
                for sp in (blk.mixer_scale, blk.mlp_scale):
                    if id(sp) in getattr(opt, "adam_m", {}):
                        opt.adam_m[id(sp)].zero_()
                        opt.adam_v[id(sp)].zero_()
        _sync_ema_for_block_indices(self.model, ema, dst_blocks)

    @torch.no_grad()
    def _clone_full_block(
        self,
        src_i: int,
        dst_i: int,
        scale_mult: float,
        reset_hres: bool,
        opt: Any = None,
    ) -> None:
        """Clone all block params + optimizer state from `src_i -> dst_i`, scaling residual steps and optionally resetting `H^res=I`."""
        src_map, dst_map = self._block_param_maps[src_i], self._block_param_maps[dst_i]
        for rn, p_src in src_map.items():
            _copy_param_and_opt_state(p_src, dst_map[rn], opt)
        blk = self.model.blocks[dst_i]
        assert isinstance(blk, Option26AsymmetricBlock)
        blk.mixer_scale.data.mul_(float(scale_mult))
        blk.mlp_scale.data.mul_(float(scale_mult))
        if reset_hres:
            _set_highway_hres_identity(blk.mixer_highway, opt)
            _set_highway_hres_identity(blk.mlp_highway, opt)

    @torch.no_grad()
    def _euler_interleave_expand_v2(self, new_phase: int, opt: Any = None, ema: Any = None) -> None:
        """Apply Euler-ODE interleaved macro-block doubling (`[B0]->[B0,B0']` or `[B0,B1]->[B0,B0',B1,B1']`)."""
        if ema is not None:
            ema.flush()
        k_keep, k_clone = RAMP_V2_KEEP_SCALE_MULT, RAMP_V2_CLONE_SCALE_MULT
        if new_phase == 1:
            # 4L -> 8L: [B0] -> [B0 (0..3), B0' (4..7)]
            for m in range(self.macro_size):
                self._clone_full_block(m, 4 + m, scale_mult=k_clone, reset_hres=True, opt=opt)
                _copy_ema_block(ema, m, 4 + m, scale_mult=k_clone, reset_hres=True)
                blk0 = self.model.blocks[m]
                assert isinstance(blk0, Option26AsymmetricBlock)
                blk0.mixer_scale.data.mul_(k_keep)
                blk0.mlp_scale.data.mul_(k_keep)
                _scale_ema_block_resid(ema, m, k_keep)
        elif new_phase == 2:
            # 8L -> 16L: [B0 (0..3), B1 (4..7)] -> [B0 (0..3), B0' (4..7), B1 (8..11), B1' (12..15)]
            # Move/clone B1 (4..7) FIRST before overwriting 4..7 with B0'!
            for m in range(self.macro_size):
                self._clone_full_block(4 + m, 8 + m, scale_mult=k_keep, reset_hres=False, opt=opt)
                self._clone_full_block(4 + m, 12 + m, scale_mult=k_clone, reset_hres=True, opt=opt)
                _copy_ema_block(ema, 4 + m, 8 + m, scale_mult=k_keep, reset_hres=False)
                _copy_ema_block(ema, 4 + m, 12 + m, scale_mult=k_clone, reset_hres=True)
            for m in range(self.macro_size):
                self._clone_full_block(m, 4 + m, scale_mult=k_clone, reset_hres=True, opt=opt)
                _copy_ema_block(ema, m, 4 + m, scale_mult=k_clone, reset_hres=True)
                blk0 = self.model.blocks[m]
                assert isinstance(blk0, Option26AsymmetricBlock)
                blk0.mixer_scale.data.mul_(k_keep)
                blk0.mlp_scale.data.mul_(k_keep)
                _scale_ema_block_resid(ema, m, k_keep)

    def target_phase_for_progress(self, prog_now: float) -> int:
        """Resolve desired phase index from normalized training progress `prog_now in [0, 1]`."""
        p = float(prog_now)
        if self.mode == "binary_4_2_1" or self.mode == "middle_stack_3_2_1":
            return 2 if p >= UNTIE_SPLIT2_FRAC else (1 if p >= UNTIE_SPLIT1_FRAC else 0)
        if self.mode == "depth_ramp_4_8_16":
            if p >= RAMP_UNTIE_FRAC:
                return 3
            if p >= RAMP_TO_16L_FRAC:
                return 2
            return 1 if p >= RAMP_TO_8L_FRAC else 0
        if self.mode == "depth_ramp_v2":
            if self.num_layers <= 8:
                return 1 if p >= RAMP_V2_8L_SPLIT_FRAC else 0
            return 2 if p >= RAMP_V2_TO_16L_FRAC else (1 if p >= RAMP_V2_TO_8L_FRAC else 0)
        return 0

    @torch.no_grad()
    def advance_one_phase(
        self,
        step_idx: int,
        tokens_seen: int,
        wall_s: float,
        opt: Any = None,
        ema: Any = None,
    ) -> dict[str, Any]:
        """Advance curriculum by exactly one phase."""
        pre_diff = self.sync_weights_from_canonical()
        old_phase, old_stage = int(self.phase), int(self.stage)
        old_layers = self.num_layers if self.model.active_num_layers is None else int(self.model.active_num_layers)
        new_phase = old_phase + 1

        if self.mode == "depth_ramp_4_8_16":
            if new_phase == 1:
                self._activate_depth_ramp_blocks(0, [4, 5, 6, 7], opt=opt, ema=ema)
            elif new_phase == 2:
                self._activate_depth_ramp_blocks(0, [8, 9, 10, 11, 12, 13, 14, 15], opt=opt, ema=ema)
        elif self.mode == "depth_ramp_v2":
            self._euler_interleave_expand_v2(new_phase, opt=opt, ema=ema)

        self._apply_phase_layout(new_phase)
        ev = {
            "mode": self.mode,
            "from_phase": old_phase,
            "to_phase": int(self.phase),
            "from_stage": old_stage,
            "to_stage": int(self.stage),
            "from_layers": old_layers,
            "to_layers": self.num_layers if self.model.active_num_layers is None else int(self.model.active_num_layers),
            "step": int(step_idx),
            "tokens_seen": int(tokens_seen),
            "wall_s": round(float(wall_s), 2),
            "pre_split_max_weight_diff": round(float(pre_diff), 9),
            **self.active_unique_trunk_params(),
        }
        self.events.append(ev)
        return ev

    @torch.no_grad()
    def transition_stage(self, new_stage: int, step_idx: int, tokens_seen: int, wall_s: float) -> dict[str, Any]:
        """Legacy helper for `binary_4_2_1` stage transitions (`4 -> 2 -> 1`)."""
        if int(new_stage) >= int(self.stage):
            raise ValueError(f"Expected strictly smaller stage, got {new_stage} from {self.stage}")
        return self.advance_one_phase(step_idx=step_idx, tokens_seen=tokens_seen, wall_s=wall_s)

    def state_dict(self) -> dict[str, Any]:
        """Serialize controller phase/events for crash-safe `--resume`."""
        return {"mode": self.mode, "phase": int(self.phase), "events": list(self.events)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore controller phase, active layer depth, and tie groups from checkpoint."""
        if str(state.get("mode", self.mode)) != self.mode:
            raise ValueError(f"Checkpoint untie mode={state.get('mode')!r} != {self.mode!r}")
        self.events = list(state.get("events", []))
        self._apply_phase_layout(int(state.get("phase", 0)))

    @torch.no_grad()
    def compute_layer_specialization_metrics(self) -> dict[str, float]:
        """Measure pairwise cosine similarity across active macro-blocks (`1.0` tied -> `<1.0` specialized)."""
        n_act = self.num_layers if self.model.active_num_layers is None else int(self.model.active_num_layers)
        if self.mode == "middle_stack_3_2_1":
            groups = [[2 + off, 6 + off, 10 + off] for off in range(self.macro_size)]
            all_cos: list[float] = []
            tail_pair_cos: list[float] = []
            for l_ids in groups:
                for suf in UNTIE_SPEC_PROBE_SUFFIXES:
                    if suf not in self._block_param_maps[l_ids[0]]:
                        continue
                    vecs = [self._block_param_maps[li][suf].data.float().reshape(-1) for li in l_ids]
                    norms = [float(v.norm().item()) + 1.0e-12 for v in vecs]
                    for i in range(len(vecs)):
                        for j in range(i + 1, len(vecs)):
                            c = float(torch.dot(vecs[i], vecs[j]).item()) / (norms[i] * norms[j])
                            all_cos.append(c)
                            if (i, j) == (1, 2):
                                tail_pair_cos.append(c)
            return {
                "phase": float(self.phase),
                "active_layers": float(n_act),
                "mean_middle_cos": round(sum(all_cos) / float(max(1, len(all_cos))), 6),
                "mid_tail_pair_cos": round(sum(tail_pair_cos) / float(max(1, len(tail_pair_cos))), 6),
            }
        n_macro = n_act // self.macro_size
        if n_macro < 2:
            return {"phase": float(self.phase), "active_layers": float(n_act), "mean_macro_cos": 1.0}
        within_half_cos, across_half_cos = [], []
        for off in range(self.macro_size):
            for suf in UNTIE_SPEC_PROBE_SUFFIXES:
                if suf not in self._block_param_maps[off]:
                    continue
                vecs = [self._block_param_maps[g * self.macro_size + off][suf].data.float().reshape(-1) for g in range(n_macro)]
                norms = [float(v.norm().item()) + 1.0e-12 for v in vecs]
                for i in range(n_macro):
                    for j in range(i + 1, n_macro):
                        c = float(torch.dot(vecs[i], vecs[j]).item()) / (norms[i] * norms[j])
                        (within_half_cos if (i // 2) == (j // 2) else across_half_cos).append(c)
        all_cos = within_half_cos + across_half_cos
        return {
            "phase": float(self.phase),
            "active_layers": float(n_act),
            "mean_macro_cos": round(sum(all_cos) / float(max(1, len(all_cos))), 6),
            "within_half_cos": round(sum(within_half_cos) / float(max(1, len(within_half_cos))), 6),
            "across_half_cos": round(sum(across_half_cos) / float(max(1, len(across_half_cos))), 6),
        }


__all__ = [
    "ProgressiveUntyingController",
    "RAMP_TO_16L_FRAC",
    "RAMP_TO_8L_FRAC",
    "RAMP_UNTIE_FRAC",
    "UNTIE_MACRO_BLOCK_SIZE",
    "UNTIE_SPLIT1_FRAC",
    "UNTIE_SPLIT2_FRAC",
    "UNTIE_VALID_MODES",
    "is_block_param_tied",
    "resolve_binary_tie_groups",
    "resolve_depth_ramp_spec",
    "resolve_middle_stack_tie_groups",
]
