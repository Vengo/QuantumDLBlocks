r"""Host-Side Online Quantum CBOW Buffer, `B1` Rare-Token Anchor, & `B2` Subspace K-Means (`Wave 103`).

When to Use This Building Block:
- Use `Wave103CBOWConfig`, `Wave103OnlineCBOWBuffer`, and `reset_b2_head_adam_moments` in
  Wave 103 Track B (`B1`, `B2`) and Track A runs (`EXPERIMENT_PLAN_123.md` Section 2.4):
  1. **`B1` Online Quantum CBOW Rare-Token Bootstrap**: Accumulates a CPU-hosted `float32`
     causal context-centroid sum `psi_sum_f32` `(50257, 2048)` (`~412 MB` host RAM, `0` TPU HBM,
     `0` Step-0 training-shard peeks) with exact per-batch capacity capping `rem = max(0, track_cap - N_v)`.
     Every `16` steps, gently anchors low-count `w_vocab[v]` rows (`1 <= N_v <= 512`) toward
     `Norm(psi_sum_f32[v])` while leaving `N_v == 0`, `N_v > 512`, and padding rows bit-identical.
  2. **`B2` CBOW-Grouped Overlapping Multi-Subspace Factorization (`M=4 x 512`, `C=256`, `St(2048, 128)`)**:
     Periodically runs CPU Spherical K-Means (`15` iters) over observed `N_v >= 2` centroids (keeping
     Step-0 deterministic hashes for `N_v < 2` and preserving `Norm(D_m_old[c])` on empty clusters),
     then solves the exact least-squares projection onto `col(P_res)` for `r_vocab_new` so live
     re-clustering introduces zero abrupt loss spikes.

Why It Was Built & Provenance (`Wave 103` / `EXPERIMENT_PLAN_123.md` / Milestone `M2` / Rule 6):
- Resolves Wave 102's `St(2048, 512)` rare-tail Welch bottleneck (`+1.32 nats` on `Zipf D7-D9`)
  with strict zero-data-peek Step-0 legality, zero TPU HBM overhead for the CBOW buffer, and
  zero edits to frozen legacy or Wave 95-102 modules.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from .wave103_pallas_kernels import HAS_JAX

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_123.md Section 3
# ==============================================================================
WAVE103_CBOW_VALID_VOCAB: int = 50_257
WAVE103_CBOW_D_MODEL_RI: int = 2048
WAVE103_CBOW_TRACK_CAP: int = 2048
WAVE103_B1_N_STOP: int = 512
WAVE103_B1_C0: float = 32.0
WAVE103_B1_ETA: float = 0.12
WAVE103_B1_LAMBDA_FIRST: float = 0.85
WAVE103_B2_KMEANS_ITERS: int = 15
WAVE103_B2_KMEANS_TOKENS: tuple[int, ...] = (10_000_000, 30_000_000)
WAVE103_B2_SUBSPACE_M: int = 4
WAVE103_B2_CODEBOOK_C: int = 256
WAVE103_B2_RES_ALPHA: float = 0.25
WAVE103_CBOW_NORM_EPS: float = 1.0e-6
WAVE103_CBOW_UNSEEN_MIN_COUNT: int = 2
WAVE103_B2_HASH_PRIMES: tuple[int, ...] = (1, 17, 73, 131, 193, 257, 313, 389)
VALID_CBOW_MODES: tuple[str, ...] = ("none", "b1_anchor", "b2_subspace")


@dataclass(frozen=True)
class Wave103CBOWConfig:
    """Configuration for host-side online Quantum CBOW (`<= 13` fields, `EXPERIMENT_PLAN_123.md § 2.4`)."""

    mode: str = "none"
    vocab_size: int = WAVE103_CBOW_VALID_VOCAB
    d_model_ri: int = WAVE103_CBOW_D_MODEL_RI
    track_cap: int = WAVE103_CBOW_TRACK_CAP
    anchor_n_stop: int = WAVE103_B1_N_STOP
    anchor_c0: float = WAVE103_B1_C0
    anchor_eta: float = WAVE103_B1_ETA
    anchor_lambda_first: float = WAVE103_B1_LAMBDA_FIRST
    kmeans_milestones_tokens: tuple[int, ...] = WAVE103_B2_KMEANS_TOKENS
    kmeans_iters: int = WAVE103_B2_KMEANS_ITERS
    subspace_m: int = WAVE103_B2_SUBSPACE_M
    codebook_c: int = WAVE103_B2_CODEBOOK_C
    res_alpha: float = WAVE103_B2_RES_ALPHA

    def __post_init__(self) -> None:
        if self.mode not in VALID_CBOW_MODES:
            raise ValueError(f"Unsupported CBOW mode={self.mode!r}; expected one of {VALID_CBOW_MODES}.")
        if int(self.vocab_size) <= 0 or int(self.d_model_ri) <= 0:
            raise ValueError("vocab_size and d_model_ri must be positive.")
        if int(self.d_model_ri) % int(self.subspace_m) != 0:
            raise ValueError(f"d_model_ri={self.d_model_ri} must be divisible by subspace_m={self.subspace_m}.")
        if int(self.track_cap) < 1 or int(self.anchor_n_stop) < 1:
            raise ValueError("track_cap and anchor_n_stop must be >= 1.")
        if float(self.res_alpha) <= 0.0:
            raise ValueError("res_alpha must be > 0.0.")


def _to_cpu_f32_torch(arr: Any) -> torch.Tensor:
    """Convert NumPy (`float32`/`uint16` bf16/`ml_dtypes.bfloat16`), PyTorch, or JAX array to CPU `float32`."""
    if isinstance(arr, torch.Tensor):
        return arr.detach().to(device="cpu", dtype=torch.float32)
    if HAS_JAX and isinstance(arr, jax.Array):
        if arr.dtype == jnp.bfloat16:
            u16 = np.asarray(jax.lax.bitcast_convert_type(arr, jnp.uint16))
            return torch.from_numpy(np.ascontiguousarray(u16)).view(torch.bfloat16).to(torch.float32)
        return torch.from_numpy(np.ascontiguousarray(np.asarray(arr))).to(torch.float32)
    np_arr = np.asarray(arr)
    dt_name = str(np_arr.dtype)
    if np_arr.dtype == np.uint16 or "bfloat16" in dt_name:
        u16 = np.ascontiguousarray(np_arr.view(np.uint16))
        return torch.from_numpy(u16).view(torch.bfloat16).to(torch.float32)
    return torch.from_numpy(np.ascontiguousarray(np_arr)).to(torch.float32)


def _f32_np_to_matching_dtype(src_f32: np.ndarray, template: Any) -> np.ndarray:
    """Cast `float32` NumPy slice to match `template`'s storage dtype (`float32`, `uint16` bf16, or `bf16`)."""
    if isinstance(template, torch.Tensor):
        t_out = torch.from_numpy(np.ascontiguousarray(src_f32)).to(dtype=template.dtype)
        if template.dtype == torch.bfloat16:
            return t_out.view(torch.uint16).numpy()
        return t_out.numpy()
    np_tmpl = np.asarray(template)
    dt_name = str(np_tmpl.dtype)
    if np_tmpl.dtype == np.uint16:
        return torch.from_numpy(np.ascontiguousarray(src_f32)).to(torch.bfloat16).view(torch.uint16).numpy()
    if "bfloat16" in dt_name:
        u16 = torch.from_numpy(np.ascontiguousarray(src_f32)).to(torch.bfloat16).view(torch.uint16).numpy()
        return u16.view(np_tmpl.dtype)
    return src_f32.astype(np_tmpl.dtype, copy=False)


def _row_l2_normalize_f32(mat: np.ndarray, eps: float = WAVE103_CBOW_NORM_EPS) -> np.ndarray:
    inv = 1.0 / np.sqrt(np.sum(mat * mat, axis=-1, keepdims=True) + float(eps))
    return (mat * inv).astype(np.float32, copy=False)


def _deterministic_b2_hash_table(vocab_pad: int, valid_vocab: int, subspace_m: int, codebook_c: int) -> np.ndarray:
    """Construct Step-0 deterministic balanced hash `code_idx` `(V_pad, M)` (`0` shard peeks)."""
    code_np = np.zeros((int(vocab_pad), int(subspace_m)), dtype=np.int32)
    v_arr = np.arange(int(valid_vocab), dtype=np.int32)
    for m_i in range(int(subspace_m)):
        prime = WAVE103_B2_HASH_PRIMES[m_i] if m_i < len(WAVE103_B2_HASH_PRIMES) else (m_i * 61 + 1)
        code_np[: int(valid_vocab), m_i] = (v_arr * prime + m_i * 37) % int(codebook_c)
    return code_np


class Wave103OnlineCBOWBuffer:
    """Host-RAM-only online causal CBOW context-centroid buffer (`0` TPU HBM, `0` Step-0 peeks)."""

    def __init__(self, cfg: Wave103CBOWConfig) -> None:
        self.cfg = cfg
        v_sz = int(cfg.vocab_size)
        d_ri = int(cfg.d_model_ri)
        self.counts: np.ndarray = np.zeros((v_sz,), dtype=np.int32)
        self.prev_sync_counts: np.ndarray = np.zeros((v_sz,), dtype=np.int32)
        self.psi_sum_f32: torch.Tensor = torch.zeros((v_sz, d_ri), dtype=torch.float32)

    def update_from_batch(self, xc_norm_bf16_np: Any, targets_i32_np: Any) -> dict[str, int]:
        """Accumulate observed causal context states up to exact per-token `track_cap` in `(mb, b, t)` order."""
        v_sz = int(self.cfg.vocab_size)
        d_ri = int(self.cfg.d_model_ri)
        cap = int(self.cfg.track_cap)

        t_flat = np.asarray(targets_i32_np, dtype=np.int64).reshape(-1)
        valid_pos = np.flatnonzero((t_flat >= 0) & (t_flat < v_sz))
        if valid_pos.size == 0:
            return {"accepted": 0, "unique_updated": 0}

        t_val = t_flat[valid_pos]
        rem_all = np.maximum(0, cap - self.counts[t_val])
        cand_local = np.flatnonzero(rem_all > 0)
        if cand_local.size == 0:
            return {"accepted": 0, "unique_updated": 0}

        t_cand = t_val[cand_local]
        order = np.argsort(t_cand, kind="stable")
        t_sorted = t_cand[order]
        is_start = np.empty(t_sorted.shape[0], dtype=bool)
        is_start[0] = True
        if t_sorted.shape[0] > 1:
            is_start[1:] = t_sorted[1:] != t_sorted[:-1]
        start_idx = np.flatnonzero(is_start)
        grp_id = np.cumsum(is_start) - 1
        rank_sorted = np.arange(t_sorted.shape[0], dtype=np.int64) - start_idx[grp_id]
        rem_sorted = np.maximum(0, cap - self.counts[t_sorted]).astype(np.int64)
        accept_sorted = rank_sorted < rem_sorted
        if not np.any(accept_sorted):
            return {"accepted": 0, "unique_updated": 0}

        accept_global = valid_pos[cand_local[order[accept_sorted]]]
        t_acc = t_flat[accept_global]
        x_f32 = _to_cpu_f32_torch(xc_norm_bf16_np).reshape(-1, d_ri)
        x_acc = x_f32[torch.from_numpy(accept_global)]

        self.psi_sum_f32.index_add_(0, torch.from_numpy(t_acc), x_acc)
        uniq_v, add_cnt = np.unique(t_acc, return_counts=True)
        self.counts[uniq_v] += add_cnt.astype(np.int32)
        return {"accepted": int(accept_global.size), "unique_updated": int(uniq_v.size)}

    def get_mean_centroid(self, token_id: int) -> np.ndarray:
        """Return causal mean `psi_bar_v` in `float32` for inspection/testing."""
        v = int(token_id)
        denom = float(max(1, int(self.counts[v])))
        return (self.psi_sum_f32[v] / denom).numpy().copy()

    def apply_b1_spherical_anchor(self, w_vocab_bf16_np: Any) -> tuple[Any, np.ndarray, dict[str, Any]]:
        """Apply conditional `B1` spherical rare-token anchor (`0.0` perturbation when `gamma_v == 0.0`)."""
        is_torch = isinstance(w_vocab_bf16_np, torch.Tensor)
        w_host = w_vocab_bf16_np.detach().cpu().clone() if is_torch else np.array(w_vocab_bf16_np, copy=True)
        v_pad = int(w_host.shape[0])
        v_valid = min(int(self.cfg.vocab_size), v_pad)

        n_cur = self.counts[:v_valid]
        n_prev = self.prev_sync_counts[:v_valid]
        active = (n_cur >= 1) & (n_cur <= int(self.cfg.anchor_n_stop))
        is_first = active & (n_prev == 0)
        is_decay = active & (n_prev >= 1)

        gamma = np.zeros((v_valid,), dtype=np.float32)
        gamma[is_first] = float(self.cfg.anchor_lambda_first)
        if np.any(is_decay):
            c0 = float(self.cfg.anchor_c0)
            gamma[is_decay] = float(self.cfg.anchor_eta) * (c0 / (c0 + n_cur[is_decay].astype(np.float32)))

        first_sight_mask = np.zeros((v_pad,), dtype=bool)
        first_sight_mask[:v_valid] = is_first

        active_idx = np.flatnonzero(active)
        if active_idx.size > 0:
            w_sub_f32 = _to_cpu_f32_torch(w_host[active_idx]).numpy()
            w_hat = _row_l2_normalize_f32(w_sub_f32)
            psi_sub_f32 = self.psi_sum_f32[torch.from_numpy(active_idx.astype(np.int64))].numpy()
            psi_hat = _row_l2_normalize_f32(psi_sub_f32)
            g_col = gamma[active_idx, None]
            blended = _row_l2_normalize_f32((1.0 - g_col) * w_hat + g_col * psi_hat)
            if is_torch:
                w_host[active_idx] = torch.from_numpy(blended).to(dtype=w_host.dtype)
            else:
                w_host[active_idx] = _f32_np_to_matching_dtype(blended, w_host)

        self.prev_sync_counts[:v_valid] = n_cur
        diag = {
            "n_anchored_first": int(np.sum(is_first)),
            "n_anchored_decay": int(np.sum(is_decay)),
            "mean_gamma": float(np.mean(gamma[active])) if np.any(active) else 0.0,
        }
        return w_host, first_sight_mask, diag

    def _run_subspace_kmeans(
        self, d_unit_old: np.ndarray, v_pad: int, v_valid: int
    ) -> tuple[np.ndarray, np.ndarray]:
        m_sub, c_sz, d_sub = d_unit_old.shape
        code_idx_new = _deterministic_b2_hash_table(v_pad, v_valid, m_sub, c_sz)
        code_idx_new[v_valid:, :] = 0
        obs_idx = np.flatnonzero(self.counts[:v_valid] >= WAVE103_CBOW_UNSEEN_MIN_COUNT)
        if obs_idx.size == 0:
            return code_idx_new, obs_idx

        psi_obs = self.psi_sum_f32[torch.from_numpy(obs_idx.astype(np.int64))].numpy()
        obs_t = torch.from_numpy(obs_idx.astype(np.int64))
        for m_i in range(m_sub):
            sl0, sl1 = m_i * d_sub, (m_i + 1) * d_sub
            x_obs = _row_l2_normalize_f32(psi_obs[:, sl0:sl1])
            cent = _row_l2_normalize_f32(d_unit_old[m_i].copy())
            x_obs_t = torch.from_numpy(x_obs)
            for _ in range(int(self.cfg.kmeans_iters)):
                assign = np.argmax(x_obs @ cent.T, axis=-1)
                c_cnt = np.bincount(assign, minlength=c_sz)
                sum_t = torch.zeros((c_sz, d_sub), dtype=torch.float32)
                sum_t.index_add_(0, torch.from_numpy(assign.astype(np.int64)), x_obs_t)
                sum_np = sum_t.numpy()
                non_empty = c_cnt > 0
                if np.any(non_empty):
                    cent[non_empty] = _row_l2_normalize_f32(sum_np[non_empty])
            final_assign = np.argmax(x_obs @ cent.T, axis=-1).astype(np.int32)
            code_idx_new[obs_t.numpy(), m_i] = final_assign
        return code_idx_new, obs_idx

    def recluster_b2_subspaces_with_continuity(
        self, d_m_np: Any, code_idx_np: Any, p_res_np: Any, r_vocab_np: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Run CPU Spherical K-Means (`N_v >= 2`) + `col(P_res)` least-squares continuity projection (`<= 8` args)."""
        d_m_old = _to_cpu_f32_torch(d_m_np).numpy()
        c_idx_old = np.asarray(code_idx_np, dtype=np.int32)
        p_res_f32 = _to_cpu_f32_torch(p_res_np).numpy()
        r_vocab_old = _to_cpu_f32_torch(r_vocab_np).numpy()

        v_pad, m_sub = c_idx_old.shape
        c_sz, d_sub = int(d_m_old.shape[1]), int(d_m_old.shape[2])
        d_ri = m_sub * d_sub
        v_valid = min(int(self.cfg.vocab_size), v_pad)
        inv_sqrt_m = 1.0 / math.sqrt(float(m_sub))
        res_alpha = float(self.cfg.res_alpha)

        # Materialize pre-recluster unit detectors w_old[:v_valid] on CPU float32
        d_unit_old = _row_l2_normalize_f32(d_m_old)
        gath_old = d_unit_old[np.arange(m_sub)[None, :], c_idx_old[:v_valid]].reshape(v_valid, d_ri)
        w_tilde_old = gath_old * inv_sqrt_m + res_alpha * (r_vocab_old[:v_valid] @ p_res_f32.T)
        w_old = _row_l2_normalize_f32(w_tilde_old)

        code_idx_new, obs_idx = self._run_subspace_kmeans(d_unit_old, v_pad, v_valid)

        # Update prototypes D_m^new from w_old with explicit empty-cluster fallback
        w_old_m_t = torch.from_numpy(w_old.reshape(v_valid, m_sub, d_sub))
        d_m_new = np.empty_like(d_unit_old, dtype=np.float32)
        entropies: list[float] = []
        n_empty = 0
        for m_i in range(m_sub):
            assign_m = code_idx_new[:v_valid, m_i]
            c_cnt = np.bincount(assign_m, minlength=c_sz)
            sum_m_t = torch.zeros((c_sz, d_sub), dtype=torch.float32)
            sum_m_t.index_add_(0, torch.from_numpy(assign_m.astype(np.int64)), w_old_m_t[:, m_i, :])
            sum_m = sum_m_t.numpy()
            non_empty = c_cnt > 0
            empty_m = ~non_empty
            n_empty += int(np.sum(empty_m))
            if np.any(non_empty):
                d_m_new[m_i, non_empty] = _row_l2_normalize_f32(sum_m[non_empty])
            if np.any(empty_m):
                d_m_new[m_i, empty_m] = d_unit_old[m_i, empty_m]
            probs = c_cnt[non_empty].astype(np.float64) / float(max(1, v_valid))
            entropies.append(float(-np.sum(probs * np.log(np.maximum(probs, 1.0e-12)))))

        # Exact col(P_res) least-squares residual projection
        base_new = d_m_new[np.arange(m_sub)[None, :], code_idx_new[:v_valid]].reshape(v_valid, d_ri) * inv_sqrt_m
        diff = w_old - base_new
        r_vocab_new = np.zeros_like(r_vocab_old, dtype=np.float32)
        r_vocab_new[:v_valid] = (diff @ p_res_f32) / res_alpha
        r_vocab_new[v_valid:, :] = 0.0

        recon_tilde = base_new + res_alpha * (r_vocab_new[:v_valid] @ p_res_f32.T)
        residual = w_old - recon_tilde
        col_proj = residual @ p_res_f32
        col_rms_err = float(np.sqrt(np.mean(np.sum(col_proj * col_proj, axis=-1))))
        col_max_err = float(np.max(np.abs(col_proj)))
        orth_norm = float(np.sqrt(np.mean(np.sum(residual * residual, axis=-1))))

        metrics = {
            "col_pres_proj_err": col_rms_err,
            "col_pres_max_err": col_max_err,
            "orth_complement_norm": orth_norm,
            "cluster_entropy": entropies,
            "mean_cluster_entropy": float(sum(entropies) / max(1, len(entropies))),
            "n_empty_clusters": int(n_empty),
            "n_observed_tokens": int(obs_idx.size),
        }
        return d_m_new, code_idx_new.astype(np.int32), r_vocab_new, metrics

    def state_dict(self) -> dict[str, Any]:
        """Return serializable CPU buffer state for resumable `400M` checkpointing."""
        return {
            "counts": self.counts.copy(),
            "prev_sync_counts": self.prev_sync_counts.copy(),
            "psi_sum_f32": self.psi_sum_f32.clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore CPU CBOW counts and `float32` centroid sums from checkpoint state."""
        self.counts = np.asarray(state["counts"], dtype=np.int32).copy()
        self.prev_sync_counts = np.asarray(state["prev_sync_counts"], dtype=np.int32).copy()
        self.psi_sum_f32 = state["psi_sum_f32"].detach().to(device="cpu", dtype=torch.float32).clone()


def reset_b2_head_adam_moments(opt_state: dict[str, Any]) -> dict[str, Any]:
    """Reset `AdamW` `m, v` moments for `readout.dict_m` and `readout.r_vocab`, keeping `p_res` Muon buffer."""
    new_am = dict(opt_state["adam_m"])
    new_av = dict(opt_state["adam_v"])
    for key in ("readout.dict_m", "readout.r_vocab"):
        if key in new_am:
            arr_m, arr_v = new_am[key], new_av[key]
            if HAS_JAX and isinstance(arr_m, jax.Array):
                new_am[key] = jnp.zeros_like(arr_m)
                new_av[key] = jnp.zeros_like(arr_v)
            else:
                new_am[key] = np.zeros_like(arr_m)
                new_av[key] = np.zeros_like(arr_v)
    return {**opt_state, "adam_m": new_am, "adam_v": new_av}


__all__ = [
    "VALID_CBOW_MODES",
    "WAVE103_B1_C0",
    "WAVE103_B1_ETA",
    "WAVE103_B1_LAMBDA_FIRST",
    "WAVE103_B1_N_STOP",
    "WAVE103_B2_CODEBOOK_C",
    "WAVE103_B2_HASH_PRIMES",
    "WAVE103_B2_KMEANS_ITERS",
    "WAVE103_B2_KMEANS_TOKENS",
    "WAVE103_B2_RES_ALPHA",
    "WAVE103_B2_SUBSPACE_M",
    "WAVE103_CBOW_D_MODEL_RI",
    "WAVE103_CBOW_NORM_EPS",
    "WAVE103_CBOW_TRACK_CAP",
    "WAVE103_CBOW_UNSEEN_MIN_COUNT",
    "WAVE103_CBOW_VALID_VOCAB",
    "Wave103CBOWConfig",
    "Wave103OnlineCBOWBuffer",
    "reset_b2_head_adam_moments",
]
