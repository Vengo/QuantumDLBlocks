"""Option 2.6 Arm B: Collision-Free Per-Layer `TN-gram` Context-Gated Memory.

When to Use This Building Block:
- Use `Option26CollisionFreeTNGramMemory` and `Option26TNGramLayerInjector` for Arm B of the
  Option 2.6 `Ranks > 50` tail ablation (`PROJECT_TAIL.md` R3): shared CP-factorized 2-gram and
  3-gram token-window embeddings (`e0`, `e1`, `e2` in `R^{V x R_ng}`, `a1`, `a2` in `R^{R_ng}`)
  with strict `<BOS>` boundary resets via `doc_ids` (zero cross-document leakage, zero hash
  collisions) and per-layer `ket_mix`-conditioned `rational_sigmoid_01` residual injection into
  early DeltaNet layers (`inject_layers=(0, 1, 2)`).
- Kept outside `Option26HighwayGPT.blocks` so `active_trunk_params` (`66,159,692`) stays invariant,
  and all parameters contain `"ngram"` in their name (`tngram.*`) for zero-WD `3x`-LR `AdamW`
  routing and independent gradient clipping.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .option25_purified_highway import rational_sigmoid_01
from .option26_highway import rmsnorm_complex_fp32

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
OPTION26_TNGRAM_RANK: int = 128
OPTION26_TNGRAM_INJECT_LAYERS: tuple[int, ...] = (0, 1, 2)
OPTION26_TNGRAM_GATE_INIT_BIAS: float = -4.0 / 3.0
OPTION26_TNGRAM_GATE_BOTTLENECK: int = 64
OPTION26_TNGRAM_PROJ_INIT_STD: float = 0.02
OPTION26_TNGRAM_ABSORB_INIT: float = 1.0


class Option26TNGramLayerInjector(nn.Module):
    """Per-layer `TN-gram` projection + `ket_mix`-conditioned `rational_sigmoid_01` bottleneck gate."""

    def __init__(
        self,
        rank_ng: int,
        d_model: int,
        gate_bottleneck: int = OPTION26_TNGRAM_GATE_BOTTLENECK,
        gate_init_bias: float = OPTION26_TNGRAM_GATE_INIT_BIAS,
        proj_init_std: float = OPTION26_TNGRAM_PROJ_INIT_STD,
    ) -> None:
        super().__init__()
        self.rank_ng = int(rank_ng)
        self.d_model = int(d_model)
        self.d_ri = 2 * self.d_model
        self.gate_bottleneck = int(gate_bottleneck)
        dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        self.proj = nn.Linear(2 * self.rank_ng, self.d_ri, bias=False, dtype=dt)
        nn.init.normal_(self.proj.weight, mean=0.0, std=float(proj_init_std))

        self.gate_down = nn.Linear(self.d_ri, self.gate_bottleneck, bias=False, dtype=dt)
        self.gate_up = nn.Linear(self.gate_bottleneck, self.d_ri, bias=False, dtype=dt)
        nn.init.normal_(self.gate_down.weight, mean=0.0, std=float(proj_init_std))
        nn.init.normal_(self.gate_up.weight, mean=0.0, std=float(proj_init_std))
        self.gate_bias = nn.Parameter(torch.full((self.d_ri,), float(gate_init_bias), dtype=torch.float32))

    def compute_gate(self, ket_mix: Tensor) -> Tensor:
        """Compute per-token, per-channel `rational_sigmoid_01` gate in `(0, 1)` from `ket_mix`."""
        dt = self.gate_down.weight.dtype
        h = F.linear(ket_mix.to(dt), self.gate_down.weight)
        gate_raw = F.linear(h, self.gate_up.weight).float() + self.gate_bias.float()
        return rational_sigmoid_01(gate_raw)

    def forward(self, ket_mix: Tensor, ng_feat: Tensor) -> Tensor:
        """Project `ng_feat` and inject context-gated residual into `ket_mix`, RMSNorm'd in `fp32`."""
        ng_proj = F.linear(ng_feat.to(self.proj.weight.dtype), self.proj.weight)
        ng_res = rmsnorm_complex_fp32(ng_proj.float())
        g_ng = self.compute_gate(ket_mix)
        return rmsnorm_complex_fp32(ket_mix.float() + g_ng * ng_res).to(dtype=ket_mix.dtype)


class Option26CollisionFreeTNGramMemory(nn.Module):
    """Collision-free CP-factorized 2-gram & 3-gram read-in memory with `<BOS>`-safe `doc_ids` masking."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        rank_ng: int = OPTION26_TNGRAM_RANK,
        inject_layers: tuple[int, ...] = OPTION26_TNGRAM_INJECT_LAYERS,
        gate_init_bias: float = OPTION26_TNGRAM_GATE_INIT_BIAS,
        gate_bottleneck: int = OPTION26_TNGRAM_GATE_BOTTLENECK,
    ) -> None:
        super().__init__()
        if int(rank_ng) < 1:
            raise ValueError(f"rank_ng must be >= 1, got {rank_ng}")
        if int(gate_bottleneck) < 1:
            raise ValueError(f"gate_bottleneck must be >= 1, got {gate_bottleneck}")
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.rank_ng = int(rank_ng)
        self.inject_layers = tuple(sorted({int(i) for i in inject_layers}))
        self.gate_init_bias = float(gate_init_bias)
        self.gate_bottleneck = int(gate_bottleneck)

        emb_std = 1.0 / math.sqrt(float(self.rank_ng))
        self.e0 = nn.Embedding(self.vocab_size, self.rank_ng)
        self.e1 = nn.Embedding(self.vocab_size, self.rank_ng)
        self.e2 = nn.Embedding(self.vocab_size, self.rank_ng)
        for emb in (self.e0, self.e1, self.e2):
            nn.init.normal_(emb.weight, mean=0.0, std=emb_std)

        self.a1 = nn.Parameter(torch.full((self.rank_ng,), OPTION26_TNGRAM_ABSORB_INIT, dtype=torch.float32))
        self.a2 = nn.Parameter(torch.full((self.rank_ng,), OPTION26_TNGRAM_ABSORB_INIT, dtype=torch.float32))

        self.injectors = nn.ModuleDict(
            {
                str(idx): Option26TNGramLayerInjector(
                    rank_ng=self.rank_ng,
                    d_model=self.d_model,
                    gate_bottleneck=self.gate_bottleneck,
                    gate_init_bias=self.gate_init_bias,
                )
                for idx in self.inject_layers
            }
        )
        self._last_gate_telemetry: dict[str, dict[str, float]] = {}

    def _feature_dtype(self) -> torch.dtype:
        for inj in self.injectors.values():
            return inj.proj.weight.dtype
        return torch.bfloat16 if self.e0.weight.is_cuda else torch.float32

    def compute_ngram_features(self, idx: Tensor, doc_ids: Tensor | None = None) -> Tensor:
        """Compute `<BOS>`-safe `(B, T, 2 * rank_ng)` CP-factorized `(f_2, f_3)` features."""
        bsz, seq_t = idx.shape
        if seq_t > 1:
            x_m1 = torch.cat((idx[:, :1], idx[:, :-1]), dim=1)
            if doc_ids is None:
                same_1 = torch.cat(
                    (idx.new_zeros((bsz, 1), dtype=torch.bool), idx.new_ones((bsz, seq_t - 1), dtype=torch.bool)),
                    dim=1,
                )
            else:
                same_1 = torch.cat(
                    (idx.new_zeros((bsz, 1), dtype=torch.bool), doc_ids[:, 1:] == doc_ids[:, :-1]),
                    dim=1,
                )
        else:
            x_m1 = idx
            same_1 = idx.new_zeros((bsz, seq_t), dtype=torch.bool)

        if seq_t > 2:
            x_m2 = torch.cat((idx[:, :2], idx[:, :-2]), dim=1)
            if doc_ids is None:
                same_2 = torch.cat(
                    (idx.new_zeros((bsz, 2), dtype=torch.bool), idx.new_ones((bsz, seq_t - 2), dtype=torch.bool)),
                    dim=1,
                )
            else:
                same_2 = torch.cat(
                    (idx.new_zeros((bsz, 2), dtype=torch.bool), doc_ids[:, 2:] == doc_ids[:, :-2]),
                    dim=1,
                )
            same_2 = same_2 & same_1
        else:
            x_m2 = idx
            same_2 = idx.new_zeros((bsz, seq_t), dtype=torch.bool)

        e0_v = self.e0(idx).float()
        e1_v = self.e1(x_m1).float()
        e2_v = self.e2(x_m2).float()
        z0 = e0_v.new_zeros(())
        f_2 = torch.where(same_1.unsqueeze(-1), e0_v * (e1_v + self.a1.float().view(1, 1, -1)), z0)
        f_3 = torch.where(same_2.unsqueeze(-1), f_2 * (e2_v + self.a2.float().view(1, 1, -1)), z0)
        return torch.cat((f_2, f_3), dim=-1).to(dtype=self._feature_dtype())

    def get_layer_injector(self, layer_idx: int) -> Option26TNGramLayerInjector | None:
        """Return persistent per-layer `Option26TNGramLayerInjector` module or `None`."""
        key = str(int(layer_idx))
        if key not in self.injectors:
            return None
        inj = self.injectors[key]
        assert isinstance(inj, Option26TNGramLayerInjector)
        return inj

    @torch.no_grad()
    def _compute_gate_stats(self, inj: Option26TNGramLayerInjector, ket_mix: Tensor) -> dict[str, float]:
        g_ng = inj.compute_gate(ket_mix).float()
        g_flat = g_ng.reshape(-1, g_ng.size(-1))
        return {
            "gate_mean": float(g_ng.mean().item()),
            "gate_token_var": float(g_flat.var(dim=0, unbiased=False).mean().item()),
            "gate_channel_std": float(g_ng.std(dim=-1, unbiased=False).mean().item()),
        }

    def inject_into_ket(
        self,
        layer_idx: int,
        ket_mix: Tensor,
        ng_feat: Tensor,
        collect_telemetry: bool = False,
    ) -> tuple[Tensor, dict[str, float] | None]:
        """Inject `ng_feat` into `ket_mix` for `layer_idx in inject_layers` (else pass-through)."""
        inj = self.get_layer_injector(layer_idx)
        if inj is None:
            return ket_mix, None
        ket_out = inj(ket_mix, ng_feat)
        if not collect_telemetry:
            return ket_out, None
        stats = self._compute_gate_stats(inj, ket_mix)
        self._last_gate_telemetry[f"layer_{int(layer_idx)}"] = stats
        return ket_out, stats

    @torch.no_grad()
    def compute_gate_telemetry(self, layer_kets: dict[int, Tensor]) -> dict[str, dict[str, float]]:
        """Compute per-layer `gate_mean`, `gate_token_var`, and `gate_channel_std` from `{layer_idx: ket_mix}`."""
        out: dict[str, dict[str, float]] = {}
        for l_idx in self.inject_layers:
            if l_idx not in layer_kets:
                continue
            inj = self.get_layer_injector(l_idx)
            if inj is not None:
                out[f"layer_{l_idx}"] = self._compute_gate_stats(inj, layer_kets[l_idx])
        self._last_gate_telemetry = out
        return dict(out)

    def get_last_gate_telemetry(self) -> dict[str, dict[str, float]]:
        """Return the most recently recorded per-layer gate telemetry."""
        return dict(self._last_gate_telemetry)

    def get_gate_telemetry(self) -> dict[str, dict[str, float]]:
        """Alias for `get_last_gate_telemetry()` matching `PROJECT_TAIL.md` contract."""
        return self.get_last_gate_telemetry()


__all__ = [
    "OPTION26_TNGRAM_ABSORB_INIT",
    "OPTION26_TNGRAM_GATE_BOTTLENECK",
    "OPTION26_TNGRAM_GATE_INIT_BIAS",
    "OPTION26_TNGRAM_INJECT_LAYERS",
    "OPTION26_TNGRAM_PROJ_INIT_STD",
    "OPTION26_TNGRAM_RANK",
    "Option26CollisionFreeTNGramMemory",
    "Option26TNGramLayerInjector",
]
