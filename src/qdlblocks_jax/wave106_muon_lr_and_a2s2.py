r"""Wave 106 JAX/Pallas Building Block: `12L + A2+S2`, Uncapped Fine Coincidence ($\gamma_{\text{fine,max}}=24$), & `StiefelMuon` LR Sweep.

When to Use This Building Block:
- Use `Wave106JaxModelConfig`, `Wave106JaxReadoutConfig`, `Wave106JaxOptimConfig`,
  `prepare_wave106_step_weights`, `wave106_forward_loss_from_hoisted`,
  `build_wave106_jax_train_state`, and `make_wave106_jax_train_step` for Wave 106
  (`EXPERIMENT_PLAN_126.md`) without modifying Waves 95-105 or frozen legacy files.

Why It Was Built & Provenance (`Wave 106` / `EXPERIMENT_PLAN_126.md` / Rule 6):
- Composes Wave 105's audited `s2_coinc`, `a2_s2`, rational $\beta_{\max}=100$ cap, and
  token-invariant polar-retracted CPU $S^1$ EMA while adding two surgical improvements:
  1. Decouples `coinc_fine_max = 24.0` from `coinc_max = 12.0` (fixing Wave 105 `A2+S2`
     where `gamma_fine` saturated at `11.86 / 12.0` while `gamma_root = 1.80`).
  2. Exposes explicit `muon_lr` (`WAVE106_MUON_LR_SWEEP = (0.02, 0.04, 0.06, 0.08)`),
     `adam_lr`, and `stiefel_penalty` sweeps cleanly across `12L` selective remat policies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import partial
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .wave103_optax_muon import (
    WAVE103_ADAM_DEFAULT_LR,
    WAVE103_ADAM_HEAD_LR_MULT,
    WAVE103_ADAM_PHASE_LR_MULT,
    WAVE103_ADAM_POVM_LR_MULT,
    WAVE103_ADAM_SCALAR_LR_MULT,
    WAVE103_BASE_WIDTH_REF,
    WAVE103_BETA_DEFAULT_LR,
    WAVE103_MUON_DEFAULT_LR,
    WAVE103_MUON_MOMENTUM,
    WAVE103_MUON_MOMENTUM_INIT,
    WAVE103_MUON_MOMENTUM_WARMUP,
    WAVE103_STIEFEL_PENALTY,
    _adamw_update_leaf,
    _apply_batched_muon_updates,
)
from .wave103_pallas_kernels import HAS_JAX, WAVE103_BIPARTITE_MAT_DIM, Wave103BornAttnConfig
from .wave103_pallas_quantum_gpt import (
    WAVE103_ALT_VOCAB_PAD,
    WAVE103_BETA_FLOOR_FRAC,
    WAVE103_BETA_SLOPE_SCALE,
    WAVE103_BOS_TOKEN_ID,
    WAVE103_MLP_DENSE_EXPANSION,
    WAVE103_NUM_VE_BANKS,
    WAVE103_TWO_PI,
    WAVE103_VALID_VOCAB_SIZE,
    WAVE103_VE_PHASES,
    _flatten_params,
    _leaf_to_torch_tensor,
    _torch_tensor_to_leaf,
    _unflatten_params,
    count_wave103_parameter_breakdown,
)
from .wave105_a2s2_and_capped_beta import (
    WAVE105_12L_RESID_SCALE,
    WAVE105_A2_BUCKET_TOK_CAP,
    WAVE105_A2_CLUSTER_CAP,
    WAVE105_A2_HEAD_VOCAB,
    WAVE105_A2_NUM_CLUSTERS,
    WAVE105_A2_TAIL_DIM,
    WAVE105_BETA_MAX,
    WAVE105_READOUT_CHUNK_TOKENS,
    WAVE105_S2_COINC_INIT_RAW,
    WAVE105_S2_COINC_MAX,
    Wave105JaxModelConfig,
    Wave105JaxReadoutConfig,
    compute_a2s2_full_vocab_probs_np,
    compute_capped_beta_eff_jax,
    compute_capped_beta_eff_np,
    compute_wave105_analytical_flops_per_token,
    init_wave105_aux_state,
    init_wave105_jax_params,
    prepare_wave105_step_weights,
    wave105_forward_loss_from_hoisted,
)
from .wave105_optax_muon import (
    WAVE105_BETA_FREEZE_TOKENS,
    WAVE105_BETA_RAMP_END_TOKENS,
    WAVE105_EMA_HORIZON_TOKENS,
    WAVE105_EMA_UPDATE_EVERY_TOKENS,
    Wave105JaxOptimConfig,
    Wave105TokenInvariantCPUEmaOffloader,
    apply_a2s2_emeans_assignment_step,
    build_wave105_jax_train_state,
    compute_token_beta_mult,
    partition_wave105_jax_params,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_126.md Section 3
# ==============================================================================
WAVE106_BETA_MAX: float = WAVE105_BETA_MAX
WAVE106_S2_COINC_ROOT_MAX: float = WAVE105_S2_COINC_MAX
WAVE106_A2_COINC_FINE_MAX: float = 24.0
WAVE106_MUON_LR_SWEEP: tuple[float, ...] = (0.02, 0.04, 0.06, 0.08)
WAVE106_DEFAULT_MUON_LR: float = WAVE103_MUON_DEFAULT_LR
WAVE106_DEFAULT_ADAM_LR: float = WAVE103_ADAM_DEFAULT_LR
WAVE106_DEFAULT_BETA_LR: float = WAVE103_BETA_DEFAULT_LR
WAVE106_12L_RESID_SCALE: float = WAVE105_12L_RESID_SCALE


@dataclass(frozen=True)
class Wave106JaxReadoutConfig:
    """Wave 106 readout config adding decoupled `coinc_fine_max = 24.0`."""

    readout_mode: str = "a2_s2"
    d_model_ri: int = 2048
    vocab_size: int = WAVE103_VALID_VOCAB_SIZE
    vocab_pad: int = WAVE103_ALT_VOCAB_PAD
    chunk_tokens: int = WAVE105_READOUT_CHUNK_TOKENS
    head_vocab: int = WAVE105_A2_HEAD_VOCAB
    num_clusters: int = WAVE105_A2_NUM_CLUSTERS
    cluster_cap: int = WAVE105_A2_CLUSTER_CAP
    tail_dim: int = WAVE105_A2_TAIL_DIM
    bucket_tok_cap: int = WAVE105_A2_BUCKET_TOK_CAP
    coinc_max: float = WAVE106_S2_COINC_ROOT_MAX
    coinc_fine_max: float = WAVE106_A2_COINC_FINE_MAX
    beta_max: float = WAVE106_BETA_MAX
    beta_floor_ratio: float = WAVE103_BETA_FLOOR_FRAC
    beta_slope: float = WAVE103_BETA_SLOPE_SCALE
    enable_int8_ste: bool = False
    w_eff_transposed_layout: bool = True

    def to_w105_ro_cfg(self) -> Wave105JaxReadoutConfig:
        return Wave105JaxReadoutConfig(
            readout_mode=str(self.readout_mode),
            d_model_ri=int(self.d_model_ri),
            vocab_size=int(self.vocab_size),
            vocab_pad=int(self.vocab_pad),
            chunk_tokens=int(self.chunk_tokens),
            head_vocab=int(self.head_vocab),
            num_clusters=int(self.num_clusters),
            cluster_cap=int(self.cluster_cap),
            tail_dim=int(self.tail_dim),
            bucket_tok_cap=int(self.bucket_tok_cap),
            coinc_max=float(self.coinc_max),
            beta_max=float(self.beta_max),
            beta_floor_ratio=float(self.beta_floor_ratio),
            beta_slope=float(self.beta_slope),
            enable_int8_ste=bool(self.enable_int8_ste),
            w_eff_transposed_layout=bool(self.w_eff_transposed_layout),
        )


@dataclass(frozen=True)
class Wave106JaxModelConfig:
    """Wave 106 flag-free JAX/Pallas model config (`12L + A2+S2` / `s2_coinc`)."""

    d_c: int = 1024
    n_heads: int = 16
    num_layers: int = 12
    mlp_expansion: float = WAVE103_MLP_DENSE_EXPANSION
    max_seq_len: int = 2048
    bipartite_mat_dim: int = WAVE103_BIPARTITE_MAT_DIM
    ve_num_phases: int = WAVE103_VE_PHASES
    num_ve_banks: int = WAVE103_NUM_VE_BANKS
    bos_token_id: int = WAVE103_BOS_TOKEN_ID
    bfloat16_weights: bool = True
    remat_policy: str = "dots_attn_all"
    gemm_layout: str = "split_4gemm"
    resid_scale: float = WAVE106_12L_RESID_SCALE
    attn_cfg: Wave103BornAttnConfig = field(default_factory=Wave103BornAttnConfig)
    readout_cfg: Wave106JaxReadoutConfig = field(default_factory=Wave106JaxReadoutConfig)

    def to_w105_cfg(self) -> Wave105JaxModelConfig:
        return Wave105JaxModelConfig(
            d_c=int(self.d_c),
            n_heads=int(self.n_heads),
            num_layers=int(self.num_layers),
            mlp_expansion=float(self.mlp_expansion),
            max_seq_len=int(self.max_seq_len),
            bipartite_mat_dim=int(self.bipartite_mat_dim),
            ve_num_phases=int(self.ve_num_phases),
            num_ve_banks=int(self.num_ve_banks),
            bos_token_id=int(self.bos_token_id),
            bfloat16_weights=bool(self.bfloat16_weights),
            remat_policy=str(self.remat_policy),
            gemm_layout=str(self.gemm_layout),
            resid_scale=float(self.resid_scale),
            attn_cfg=self.attn_cfg,
            readout_cfg=self.readout_cfg.to_w105_ro_cfg(),
        )


@dataclass(frozen=True)
class Wave106JaxOptimConfig:
    """Wave 106 optimizer config exposing parameterized `muon_lr` and `adam_lr`."""

    muon_lr: float = WAVE106_DEFAULT_MUON_LR
    adam_lr: float = WAVE106_DEFAULT_ADAM_LR
    beta_lr: float = WAVE106_DEFAULT_BETA_LR
    beta_freeze_tokens: int = WAVE105_BETA_FREEZE_TOKENS
    beta_ramp_end_tokens: int = WAVE105_BETA_RAMP_END_TOKENS
    stiefel_penalty: float = WAVE103_STIEFEL_PENALTY
    ema_horizon_tokens: int = WAVE105_EMA_HORIZON_TOKENS
    ema_update_every_tokens: int = WAVE105_EMA_UPDATE_EVERY_TOKENS
    head_adam_fp32_mv: bool = True

    def to_w105_opt_cfg(self) -> Wave105JaxOptimConfig:
        return Wave105JaxOptimConfig(
            muon_lr=float(self.muon_lr),
            adam_lr=float(self.adam_lr),
            beta_lr=float(self.beta_lr),
            beta_freeze_tokens=int(self.beta_freeze_tokens),
            beta_ramp_end_tokens=int(self.beta_ramp_end_tokens),
            stiefel_penalty=float(self.stiefel_penalty),
            ema_horizon_tokens=int(self.ema_horizon_tokens),
            ema_update_every_tokens=int(self.ema_update_every_tokens),
            head_adam_fp32_mv=bool(self.head_adam_fp32_mv),
        )


def compute_wave106_gamma_np(raw_val: float, max_val: float) -> float:
    """Pure-algebraic cubic coincidence coefficient $\\gamma = \\gamma_{\\max} \\cdot g^2 / (1 + g^2)$."""
    g = float(raw_val)
    return float(max_val) * ((g * g) / (1.0 + g * g))


def init_wave106_aux_state(cfg: Wave106JaxModelConfig) -> dict[str, Any] | None:
    return init_wave105_aux_state(cfg.to_w105_cfg())


def init_wave106_jax_params(cfg: Wave106JaxModelConfig, seed: int = 1337) -> dict[str, Any]:
    return init_wave105_jax_params(cfg.to_w105_cfg(), seed=int(seed))


def compute_wave106_analytical_flops_per_token(
    cfg: Wave106JaxModelConfig, seq_len: int, batch_tokens: int = 65_536
) -> dict[str, float]:
    return compute_wave105_analytical_flops_per_token(cfg.to_w105_cfg(), int(seq_len), int(batch_tokens))


def prepare_wave106_step_weights(
    params: dict[str, Any], aux_state: dict[str, Any] | None, cfg: Wave106JaxModelConfig, eval_mode: bool = False
) -> dict[str, Any]:
    """Hoist per-step weights with decoupled `coinc_fine_max` for `a2_s2` (`0` forbidden ops)."""
    hoisted = prepare_wave105_step_weights(params, aux_state, cfg.to_w105_cfg(), eval_mode=eval_mode)
    rc = cfg.readout_cfg
    if rc.readout_mode == "a2_s2":
        g_f = params["readout"]["coinc_fine_raw"].astype(jnp.float32)
        hoisted["readout"] = {
            **hoisted["readout"],
            "gamma_fine": float(rc.coinc_fine_max) * ((g_f * g_f) / (1.0 + g_f * g_f)),
        }
    return hoisted


def wave106_forward_loss_from_hoisted(
    hoisted_w: dict[str, Any],
    tokens: Any,
    targets: Any,
    cfg: Wave106JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    return_aux: bool = False,
) -> Any:
    """Compute scalar Wave 106 CE loss (`6` args <= 8)."""
    return wave105_forward_loss_from_hoisted(
        hoisted_w, tokens, targets, cfg.to_w105_cfg(), aux_state=aux_state, return_aux=return_aux
    )


def wave106_jax_forward_loss(
    params: dict[str, Any],
    tokens: Any,
    targets: Any,
    cfg: Wave106JaxModelConfig,
    aux_state: dict[str, Any] | None = None,
    eval_mode: bool = False,
) -> Any:
    """Single-call Wave 106 forward loss (hoists weights then computes CE, `6` args <= 8)."""
    hoisted_w = prepare_wave106_step_weights(params, aux_state, cfg, eval_mode=eval_mode)
    return wave106_forward_loss_from_hoisted(hoisted_w, tokens, targets, cfg, aux_state=aux_state, return_aux=False)


def resolve_wave106_effective_lrs(model_cfg: Wave106JaxModelConfig, optim_cfg: Wave106JaxOptimConfig) -> dict[str, float]:
    """Compute width-scaled effective plateau LRs at `d_c` (pure Python, unit-testable without JAX)."""
    d_c = int(model_cfg.d_c)
    ws = math.sqrt(float(WAVE103_BASE_WIDTH_REF) / float(max(WAVE103_BASE_WIDTH_REF, d_c)))
    return {
        "width_scale": ws,
        "muon_lr": float(optim_cfg.muon_lr) * ws,
        "phase": float(optim_cfg.adam_lr) * WAVE103_ADAM_PHASE_LR_MULT,
        "head": float(optim_cfg.adam_lr) * WAVE103_ADAM_HEAD_LR_MULT * ws,
        "povm": float(optim_cfg.adam_lr) * WAVE103_ADAM_POVM_LR_MULT,
        "scalar": float(optim_cfg.adam_lr) * WAVE103_ADAM_SCALAR_LR_MULT,
        "beta": float(optim_cfg.beta_lr),
        "stiefel_penalty": float(optim_cfg.stiefel_penalty),
    }


def build_wave106_jax_train_state(
    params: dict[str, Any], model_cfg: Wave106JaxModelConfig, optim_cfg: Wave106JaxOptimConfig | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize Wave 106 optimizer state & explicit LR metadata (delegating bucket init to Wave 105)."""
    c = optim_cfg if optim_cfg is not None else Wave106JaxOptimConfig()
    opt_state, meta = build_wave105_jax_train_state(params, model_cfg.to_w105_cfg(), c.to_w105_opt_cfg())
    lrs = resolve_wave106_effective_lrs(model_cfg, c)
    meta = {**meta, **lrs}
    return opt_state, meta


def _wave106_grad_accum_and_update(
    params: dict[str, Any],
    opt_state: dict[str, Any],
    aux_state: dict[str, Any] | None,
    batch_pair: tuple[Any, Any],
    sched_pair: tuple[Any, Any],
    static_bundle: tuple[Wave106JaxModelConfig, dict[str, Any], int],
) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
    """Top-level pure Wave 106 step body (`6` args <= 8, Rule 5)."""
    model_cfg, opt_meta, cap_k = static_bundle
    x_micro, y_micro = batch_pair
    lr_mult, beta_mult = sched_pair
    buckets = opt_meta["buckets"]
    inv_ga = 1.0 / float(max(1, int(x_micro.shape[0])))
    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave106_step_weights(p, aux_state, model_cfg, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], xm: Any, ym: Any) -> tuple[Any, Any]:
        if cap_k > 0:
            return wave106_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, return_aux=True)
        return wave106_forward_loss_from_hoisted(hw, xm, ym, model_cfg, aux_state=aux_state, return_aux=False), None

    vg_fn = jax.value_and_grad(_micro_loss, has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)

    def _scan_body(carry: tuple[Any, Any], xs: tuple[Any, Any]) -> tuple[tuple[Any, Any], Any]:
        (loss_m, xc_m), g_m = vg_fn(hoisted_w, xs[0], xs[1])
        return (carry[0] + loss_m, jax.tree_util.tree_map(lambda ga, gm: ga + gm.astype(jnp.float32), carry[1], g_m)), xc_m

    (loss_sum, g_hoist_sum), xc_all = jax.lax.scan(_scan_body, (jnp.array(0.0, dtype=jnp.float32), init_g), (x_micro, y_micro))
    g_hoist_avg = jax.tree_util.tree_map(lambda g, w: (g * inv_ga).astype(w.dtype), g_hoist_sum, hoisted_w)
    (grads,) = hoist_vjp(g_hoist_avg)

    step_i = opt_state["step"] + jnp.array(1, dtype=jnp.int32)
    step_f = step_i.astype(jnp.float32)
    m_frac = jnp.minimum(1.0, jnp.maximum(0.0, step_f / float(max(1, WAVE103_MUON_MOMENTUM_WARMUP))))
    mom = jnp.asarray(WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32) + m_frac * jnp.asarray(
        WAVE103_MUON_MOMENTUM - WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32
    )

    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(params)
    grad_leaves = jax.tree_util.tree_leaves(grads)
    paths = [".".join(str(getattr(kp, "key", kp)) for kp in kpt) for kpt, _ in path_leaves]
    leaves = [lf for _, lf in path_leaves]

    new_leaves, new_muon = _apply_batched_muon_updates(
        leaves, grad_leaves, opt_state["muon_buf"], paths, buckets,
        lr_mult * opt_meta["muon_lr"], float(opt_meta["stiefel_penalty"]), mom,
    )
    new_adam_m, new_adam_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    for idx_i, p in enumerate(paths):
        bkt = buckets[p]
        if bkt in ("phase", "head", "povm", "scalar", "beta"):
            lr_leaf = (lr_mult * beta_mult * opt_meta["beta"]) if bkt == "beta" else (lr_mult * opt_meta[bkt])
            pn, mn, vn = _adamw_update_leaf(new_leaves[idx_i], grad_leaves[idx_i], new_adam_m[p], new_adam_v[p], step_f, lr_leaf)
            if bkt == "phase":
                pn = jnp.remainder(pn + math.pi, WAVE103_TWO_PI) - math.pi
            new_leaves[idx_i], new_adam_m[p], new_adam_v[p] = pn, mn, vn

    new_params = jax.tree_util.tree_unflatten(treedef, new_leaves)
    new_opt = {"step": step_i, "muon_buf": new_muon, "adam_m": new_adam_m, "adam_v": new_adam_v}
    xc_cap = xc_all[:cap_k] if (cap_k > 0 and xc_all is not None) else jnp.zeros((1,), dtype=jnp.float32)
    return new_params, new_opt, loss_sum * inv_ga, xc_cap


def make_wave106_jax_train_step(model_cfg: Wave106JaxModelConfig, opt_meta: dict[str, Any], k_capture: int = 0) -> Any:
    """Compile ONE `jax.jit` Wave 106 step with `donate_argnums=(0, 1)`."""
    cap_k = max(0, int(k_capture))

    @partial(jax.jit, donate_argnums=(0, 1))
    def _train_step(
        params: dict[str, Any],
        opt_state: dict[str, Any],
        aux_state: dict[str, Any] | None,
        x_micro: Any,
        y_micro: Any,
        lr_mult: Any,
        beta_mult: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], Any, Any]:
        return _wave106_grad_accum_and_update(
            params, opt_state, aux_state, (x_micro, y_micro), (lr_mult, beta_mult), (model_cfg, opt_meta, cap_k)
        )

    return _train_step


def save_wave106_checkpoint_as_torch_pt(
    params: dict[str, Any], cfg: Wave106JaxModelConfig, path: Path, aux_state: dict[str, Any] | None = None
) -> Path:
    """Save Wave 106 JAX pytree + `aux_state` + `coinc_fine_max` config into PyTorch `.pt`."""
    flat_sd = {k: _leaf_to_torch_tensor(v) for k, v in _flatten_params(params).items()}
    if aux_state is not None:
        for ak, av in aux_state.items():
            flat_sd[f"readout.aux_{ak}"] = _leaf_to_torch_tensor(av)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": f"wave106_{cfg.readout_cfg.readout_mode}", "cfg": asdict(cfg), "state_dict": flat_sd}, str(path))
    return path


def load_torch_pt_into_wave106_jax(path: Path) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any], str]:
    """Load Wave 106 `.pt` checkpoint into host JAX/NumPy pytree + `aux_state` + config dict."""
    blob = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = dict(blob.get("state_dict", blob))
    flat_p: dict[str, Any] = {}
    aux_s: dict[str, Any] = {}
    for k, v in sd.items():
        if k.startswith("readout.aux_"):
            aux_s[k[len("readout.aux_") :]] = np.asarray(v.cpu().numpy())
        else:
            flat_p[k] = _torch_tensor_to_leaf(v)
    return _unflatten_params(flat_p), (aux_s if aux_s else None), dict(blob.get("cfg", {})), str(blob.get("arch", ""))
