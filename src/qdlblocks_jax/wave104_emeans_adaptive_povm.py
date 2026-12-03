r"""Spherical `e-means` Online Clustering & 2-Stage Quantum Adaptive Cluster POVM (`Wave 104`).

When to Use This Building Block:
- Use `Wave104SphericalEMeansTracker` to cluster vocabulary context centroids online on CPU
  using Meta FAIR's **e-means** (`arXiv:2611.09501v1`, `faiss/contrib/e_means`) smooth EMA
  sufficient-statistic updates with cosine decay and dead-cluster split revival (`0` TPU HBM,
  strict zero-data-peek Step-0 legality).
- Use `wave104_adaptive_povm_loss_jax` and `compute_a2_full_vocab_probs_np` for a `100%`
  `exp`/`softmax`-free **2-Stage Sequential Quantum Adaptive Cluster POVM**:
  $$P(v \mid \psi) = \begin{cases} P_{\text{root}}(v \mid \psi), & v < V_{\text{head}} \\
  P_{\text{root}}(V_{\text{head}} + c(v) \mid \psi)\,P_{\text{fine}}(v \mid \psi, c(v)), & v \ge V_{\text{head}} \end{cases}$$
  cutting readout parameters by `~66%` (`103.0M -> 34.7M`) and readout FLOPs by `~11x` while
  avoiding Welch crowding (`d_tail = 512` per cluster of `~1,442` tail tokens).

Why It Was Built & Provenance (`Wave 104` / `EXPERIMENT_PLAN_124.md` / Track B / Rule 6):
- Resolves both failure modes of earlier factored readouts: Wave 102's global `St(2048, 512)`
  Welch crowding (`+1.32` nats `Zipf D7-D9`) and Wave 103 `B2`'s discrete Lloyd K-Means
  recluster shocks (`+1.65`/`+0.58`-nat spikes) by combining smooth `e-means` clustering with
  a single post-warmup balanced assignment and **exact lossless fine-row & AdamW-moment copy**.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .wave103_pallas_kernels import (
    HAS_JAX,
    WAVE103_HOMODYNE_FLOOR,
    WAVE103_HOMODYNE_NEG_CUTOFF,
    WAVE103_HOMODYNE_RAMP_EPS,
    WAVE103_HOMODYNE_UP_SWITCH,
    WAVE103_SAFE_DIV_FLOOR,
    WAVE103_SINGLE_FOCK_SCALE,
    Wave103ReadoutKernelConfig,
    wave103_jax_one_hot_free_ce_chunk,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_124.md Section 3
# ==============================================================================
WAVE104_A2_HEAD_VOCAB: int = 4096
WAVE104_A2_NUM_CLUSTERS: int = 32
WAVE104_A2_CLUSTER_CAP: int = 1536
WAVE104_A2_TAIL_DIM: int = 512
WAVE104_A2_BUCKET_TOK_CAP: int = 512
WAVE104_EMEANS_ALPHA_INIT: float = 0.25
WAVE104_EMEANS_ALPHA_MIN: float = 0.02
WAVE104_EMEANS_ASSIGN_STEP: int = 200
WAVE104_EMEANS_DEAD_FRAC: float = 0.15
WAVE104_EMEANS_TRACK_CAP: int = 2048
WAVE104_EMEANS_SPLIT_EPS: float = 1.0e-2
WAVE104_A2_NORM_EPS: float = 1.0e-6
WAVE104_A2_POVM_FLOOR: float = 1.0e-7


@dataclass(frozen=True)
class Wave104EMeansConfig:
    """Configuration for online CPU spherical `e-means` (`arXiv:2611.09501v1`)."""

    vocab_size: int = 50_257
    head_vocab: int = WAVE104_A2_HEAD_VOCAB
    num_clusters: int = WAVE104_A2_NUM_CLUSTERS
    cluster_cap: int = WAVE104_A2_CLUSTER_CAP
    d_model_ri: int = 2048
    alpha_init: float = WAVE104_EMEANS_ALPHA_INIT
    alpha_min: float = WAVE104_EMEANS_ALPHA_MIN
    assign_step: int = WAVE104_EMEANS_ASSIGN_STEP
    dead_frac: float = WAVE104_EMEANS_DEAD_FRAC
    track_cap: int = WAVE104_EMEANS_TRACK_CAP
    seed: int = 1337


@dataclass(frozen=True)
class Wave104AdaptivePOVMConfig:
    """Configuration for the 2-Stage Quantum Adaptive Cluster POVM (`A2`)."""

    vocab_size: int = 50_257
    head_vocab: int = WAVE104_A2_HEAD_VOCAB
    num_clusters: int = WAVE104_A2_NUM_CLUSTERS
    cluster_cap: int = WAVE104_A2_CLUSTER_CAP
    tail_dim: int = WAVE104_A2_TAIL_DIM
    d_model_ri: int = 2048
    bucket_tok_cap: int = WAVE104_A2_BUCKET_TOK_CAP
    chunk_tokens: int = 4096


def init_wave104_a2_aux_state(cfg: Wave104AdaptivePOVMConfig) -> dict[str, Any]:
    """Build deterministic zero-data-peek Step-0 `(tok_cluster, tok_slot, slot_mask)` tables."""
    v_valid, v_head = int(cfg.vocab_size), int(cfg.head_vocab)
    k_cl, c_cap = int(cfg.num_clusters), int(cfg.cluster_cap)
    if v_head >= v_valid:
        raise ValueError(f"head_vocab={v_head} must be < vocab_size={v_valid}")
    if (v_valid - v_head) > k_cl * c_cap:
        raise ValueError(f"Tail vocab {v_valid - v_head} exceeds K*C_max={k_cl * c_cap}")

    tok_cluster = np.full((v_valid,), -1, dtype=np.int32)
    tok_slot = np.full((v_valid,), -1, dtype=np.int32)
    slot_mask = np.zeros((k_cl, c_cap), dtype=np.float32)
    slot_to_tok = np.full((k_cl, c_cap), -1, dtype=np.int32)

    tail_ids = np.arange(v_head, v_valid, dtype=np.int32)
    cl_ids = (tail_ids - v_head) % k_cl
    sl_ids = (tail_ids - v_head) // k_cl
    tok_cluster[tail_ids] = cl_ids
    tok_slot[tail_ids] = sl_ids
    slot_mask[cl_ids, sl_ids] = 1.0
    slot_to_tok[cl_ids, sl_ids] = tail_ids

    if HAS_JAX:
        return {
            "tok_cluster": jnp.asarray(tok_cluster, dtype=jnp.int32),
            "tok_slot": jnp.asarray(tok_slot, dtype=jnp.int32),
            "slot_mask": jnp.asarray(slot_mask, dtype=jnp.float32),
            "slot_to_tok": jnp.asarray(slot_to_tok, dtype=jnp.int32),
        }
    return {
        "tok_cluster": tok_cluster,
        "tok_slot": tok_slot,
        "slot_mask": slot_mask,
        "slot_to_tok": slot_to_tok,
    }


def compute_emeans_cosine_alpha(step_idx: int, cfg: Wave104EMeansConfig) -> float:
    """Cosine-decayed `e-means` EMA step size (`arXiv:2611.09501v1`)."""
    t_max = max(1, int(cfg.assign_step))
    frac = min(1.0, max(0.0, float(step_idx) / float(t_max)))
    return float(cfg.alpha_min) + 0.5 * (float(cfg.alpha_init) - float(cfg.alpha_min)) * (1.0 + math.cos(math.pi * frac))


class Wave104SphericalEMeansTracker:
    """Strictly causal CPU spherical `e-means` tracker over online tail-token context centroids.

    Allocates zero training-data priors at Step 0 (`0` TPU HBM). Updates token context sums
    in `float32`, applies cosine-decayed EMA cluster sufficient statistics `(S_j, N_j)`,
    revives under-populated clusters by splitting the largest active cluster, and constructs
    a single balanced capacity-constrained assignment with exact lossless fine-row copy.
    """

    def __init__(self, cfg: Wave104EMeansConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(int(cfg.seed))
        self.v_valid = int(cfg.vocab_size)
        self.v_head = int(cfg.head_vocab)
        self.k_cl = int(cfg.num_clusters)
        self.d_ri = int(cfg.d_model_ri)

        self.tok_counts = np.zeros((self.v_valid,), dtype=np.int32)
        self.tok_psi_sum = np.zeros((self.v_valid, self.d_ri), dtype=np.float32)
        # e-means sufficient statistics: EMA vector sums S (K, d) and EMA counts N (K,)
        self.ema_sums = np.zeros((self.k_cl, self.d_ri), dtype=np.float32)
        self.ema_counts = np.zeros((self.k_cl,), dtype=np.float32)
        self.centroids = np.zeros((self.k_cl, self.d_ri), dtype=np.float32)
        self.initialized_centroids: bool = False
        self.num_revivals: int = 0
        self.steps_updated: int = 0

    def _normalize_rows(self, mat: np.ndarray) -> np.ndarray:
        norms = np.sqrt(np.sum(mat * mat, axis=-1, keepdims=True) + WAVE104_A2_NORM_EPS)
        return (mat / norms).astype(np.float32)

    def _maybe_init_centroids(self, vecs: np.ndarray) -> None:
        if self.initialized_centroids or vecs.shape[0] < self.k_cl:
            return
        idx = self.rng.choice(vecs.shape[0], size=self.k_cl, replace=False)
        self.centroids = self._normalize_rows(vecs[idx])
        self.ema_sums = self.centroids.copy()
        self.ema_counts = np.ones((self.k_cl,), dtype=np.float32)
        self.initialized_centroids = True

    def _revive_dead_clusters(self) -> int:
        mean_n = float(np.mean(self.ema_counts))
        if mean_n <= 0.0:
            return 0
        dead_thresh = float(self.cfg.dead_frac) * mean_n
        dead_ids = np.where(self.ema_counts < dead_thresh)[0]
        revived = 0
        for d_id in dead_ids:
            big_id = int(np.argmax(self.ema_counts))
            if self.ema_counts[big_id] <= 2.0 * dead_thresh:
                break
            noise = self.rng.standard_normal((self.d_ri,)).astype(np.float32)
            base = self.centroids[big_id]
            noise = noise - float(np.dot(noise, base)) * base
            n_norm = float(np.linalg.norm(noise)) + WAVE104_A2_NORM_EPS
            perturb = (WAVE104_EMEANS_SPLIT_EPS / n_norm) * noise
            c_a = self._normalize_rows((base + perturb)[None, :])[0]
            c_b = self._normalize_rows((base - perturb)[None, :])[0]
            half_n = 0.5 * float(self.ema_counts[big_id])
            self.centroids[big_id], self.centroids[d_id] = c_a, c_b
            self.ema_counts[big_id], self.ema_counts[d_id] = half_n, half_n
            self.ema_sums[big_id], self.ema_sums[d_id] = c_a * half_n, c_b * half_n
            revived += 1
        self.num_revivals += revived
        return revived

    def update_from_batch(self, xc_norm_np: np.ndarray, targets_np: np.ndarray, step_idx: int) -> dict[str, float]:
        """Accumulate causal token context centroids and apply one spherical `e-means` EMA step."""
        x_2d = np.asarray(xc_norm_np, dtype=np.float32).reshape(-1, self.d_ri)
        y_1d = np.asarray(targets_np, dtype=np.int64).reshape(-1)
        valid = (y_1d >= self.v_head) & (y_1d < self.v_valid)
        if not np.any(valid):
            return {"tail_obs": 0.0, "alpha": compute_emeans_cosine_alpha(step_idx, self.cfg), "revivals": 0.0}

        y_tail = y_1d[valid]
        x_tail = x_2d[valid]
        cap = int(self.cfg.track_cap)
        under_cap = self.tok_counts[y_tail] < cap
        if np.any(under_cap):
            y_acc = y_tail[under_cap]
            x_acc = x_tail[under_cap]
            np.add.at(self.tok_psi_sum, y_acc, x_acc)
            np.add.at(self.tok_counts, y_acc, 1)
            np.minimum(self.tok_counts, cap, out=self.tok_counts)

        uniq_v = np.unique(y_tail)
        vecs = self._normalize_rows(self.tok_psi_sum[uniq_v])
        self._maybe_init_centroids(vecs)
        alpha = compute_emeans_cosine_alpha(step_idx, self.cfg)
        revivals = 0
        if self.initialized_centroids and vecs.shape[0] > 0:
            sims = vecs @ self.centroids.T
            assign = np.argmax(sims, axis=-1)
            batch_sums = np.zeros_like(self.ema_sums)
            batch_cnts = np.zeros_like(self.ema_counts)
            np.add.at(batch_sums, assign, vecs)
            np.add.at(batch_cnts, assign, 1.0)
            self.ema_sums = (1.0 - alpha) * self.ema_sums + alpha * batch_sums
            self.ema_counts = (1.0 - alpha) * self.ema_counts + alpha * batch_cnts
            active = self.ema_counts > 1.0e-8
            if np.any(active):
                self.centroids[active] = self._normalize_rows(self.ema_sums[active] / self.ema_counts[active, None])
            revivals = self._revive_dead_clusters()
            self.steps_updated += 1
        return {
            "tail_obs": float(y_tail.size),
            "uniq_tail": float(uniq_v.size),
            "alpha": float(alpha),
            "revivals": float(revivals),
            "min_cluster_n": float(np.min(self.ema_counts)) if self.initialized_centroids else 0.0,
        }

    def compute_balanced_assignment(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        """Assign all `V_tail` tokens to `K` clusters with strict `size <= C_max` balance."""
        c_cap = int(self.cfg.cluster_cap)
        tail_ids = np.arange(self.v_head, self.v_valid, dtype=np.int32)
        n_tail = int(tail_ids.size)
        if not self.initialized_centroids:
            obs_ids = tail_ids[self.tok_counts[tail_ids] > 0]
            if obs_ids.size >= self.k_cl:
                self._maybe_init_centroids(self._normalize_rows(self.tok_psi_sum[obs_ids]))
            else:
                self.centroids = self._normalize_rows(self.rng.standard_normal((self.k_cl, self.d_ri)).astype(np.float32))
                self.initialized_centroids = True

        obs_mask = self.tok_counts[tail_ids] > 0
        obs_tail = tail_ids[obs_mask]
        unseen_tail = tail_ids[~obs_mask]

        tok_cluster = np.full((self.v_valid,), -1, dtype=np.int32)
        tok_slot = np.full((self.v_valid,), -1, dtype=np.int32)
        slot_mask = np.zeros((self.k_cl, c_cap), dtype=np.float32)
        slot_to_tok = np.full((self.k_cl, c_cap), -1, dtype=np.int32)
        fill = np.zeros((self.k_cl,), dtype=np.int32)

        mean_cos = 0.0
        if obs_tail.size > 0:
            obs_vecs = self._normalize_rows(self.tok_psi_sum[obs_tail])
            sims = obs_vecs @ self.centroids.T
            # Prioritize tokens with highest confidence margin / count so core semantic groups lock first
            order = np.argsort(-np.max(sims, axis=-1))
            cos_sum = 0.0
            for idx_i in order:
                v = int(obs_tail[idx_i])
                row_sim = sims[idx_i]
                ranked_c = np.argsort(-row_sim)
                chosen = -1
                for cand in ranked_c:
                    c_i = int(cand)
                    if fill[c_i] < c_cap:
                        chosen = c_i
                        break
                sl = int(fill[chosen])
                fill[chosen] += 1
                tok_cluster[v], tok_slot[v] = chosen, sl
                slot_mask[chosen, sl] = 1.0
                slot_to_tok[chosen, sl] = v
                cos_sum += float(row_sim[chosen])
            mean_cos = cos_sum / float(obs_tail.size)

        # Distribute unseen tail tokens evenly to least-filled clusters
        for v in unseen_tail:
            chosen = int(np.argmin(fill))
            sl = int(fill[chosen])
            fill[chosen] += 1
            tok_cluster[int(v)], tok_slot[int(v)] = chosen, sl
            slot_mask[chosen, sl] = 1.0
            slot_to_tok[chosen, sl] = int(v)

        metrics = {
            "observed_tail_tokens": float(obs_tail.size),
            "observed_tail_frac": float(obs_tail.size) / float(max(1, n_tail)),
            "mean_assign_cos": float(mean_cos),
            "min_cluster_size": float(np.min(fill)),
            "max_cluster_size": float(np.max(fill)),
            "empty_clusters": float(np.sum(fill == 0)),
            "total_revivals": float(self.num_revivals),
        }
        return tok_cluster, tok_slot, slot_mask, slot_to_tok, metrics

    def state_dict(self) -> dict[str, Any]:
        return {
            "tok_counts": self.tok_counts.copy(),
            "tok_psi_sum": self.tok_psi_sum.copy(),
            "ema_sums": self.ema_sums.copy(),
            "ema_counts": self.ema_counts.copy(),
            "centroids": self.centroids.copy(),
            "initialized_centroids": bool(self.initialized_centroids),
            "num_revivals": int(self.num_revivals),
            "steps_updated": int(self.steps_updated),
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.tok_counts = np.asarray(st["tok_counts"], dtype=np.int32).copy()
        self.tok_psi_sum = np.asarray(st["tok_psi_sum"], dtype=np.float32).copy()
        self.ema_sums = np.asarray(st["ema_sums"], dtype=np.float32).copy()
        self.ema_counts = np.asarray(st["ema_counts"], dtype=np.float32).copy()
        self.centroids = np.asarray(st["centroids"], dtype=np.float32).copy()
        self.initialized_centroids = bool(st["initialized_centroids"])
        self.num_revivals = int(st.get("num_revivals", 0))
        self.steps_updated = int(st.get("steps_updated", 0))


def permute_fine_table_lossless_np(
    old_table: np.ndarray,
    old_tok_cluster: np.ndarray,
    old_tok_slot: np.ndarray,
    new_tok_cluster: np.ndarray,
    new_tok_slot: np.ndarray,
    head_vocab: int,
) -> np.ndarray:
    """Losslessly copy every tail token's fine vector / Adam moment / theta to its new `(c, slot)`."""
    new_table = np.zeros_like(old_table)
    v_valid = int(new_tok_cluster.shape[0])
    tail = np.arange(int(head_vocab), v_valid, dtype=np.int32)
    oc, os_ = old_tok_cluster[tail], old_tok_slot[tail]
    nc, ns = new_tok_cluster[tail], new_tok_slot[tail]
    valid = (oc >= 0) & (os_ >= 0) & (nc >= 0) & (ns >= 0)
    new_table[nc[valid], ns[valid]] = old_table[oc[valid], os_[valid]]
    return new_table


# ==============================================================================
# Pure-JAX 100% exp/softmax-Free 2-Stage Quantum Adaptive Cluster POVM (`A2`)
# ==============================================================================
def _homodyne_cluster_ce_jax(
    z_bkt: Any, w_c: Any, wp_c: Any, mask_c: Any, ctrl_c: tuple[Any, Any], y_slot: Any, tok_valid: Any
) -> Any:
    """Exact 8th-power rational homodyne Born NLL for one cluster bucket `(B_cap, d_tail)` (`7` args)."""
    s_c, d_c = ctrl_c
    fl = WAVE103_SAFE_DIV_FLOOR
    prec = jax.lax.Precision.HIGHEST if z_bkt.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    r_val = jnp.matmul(z_bkt, w_c.T, preferred_element_type=jnp.float32, precision=prec)
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c[:, None] * r_val - d_c[:, None])
    rad = jnp.sqrt(u * u + WAVE103_HOMODYNE_RAMP_EPS)
    up = jnp.where(u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + rad), 0.0)
    up_max = jnp.max(jnp.where(mask_c[None, :], up, 1.0), axis=-1)
    inv_u = 1.0 / jnp.where(up_max > WAVE103_HOMODYNE_UP_SWITCH, up_max, 1.0)
    u_s = up * inv_u[:, None]
    u2 = u_s * u_s
    u4 = u2 * u2
    phi_s = u4 * u4
    n_valid_c = jnp.maximum(jnp.sum(mask_c), 1.0)
    z_t_s = jnp.sum(jnp.where(mask_c[None, :], wp_c[None, :] * phi_s, 0.0), axis=-1) + n_valid_c * WAVE103_HOMODYNE_FLOOR * (inv_u ** 8)

    y_safe = jnp.where(tok_valid, y_slot, 0)
    r_y = r_val[jnp.arange(z_bkt.shape[0]), y_safe]
    u_y = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c * r_y - d_c)
    rad_y = jnp.sqrt(u_y * u_y + WAVE103_HOMODYNE_RAMP_EPS)
    up_y = jnp.maximum(jnp.where(u_y >= 0.0, 0.5 * (u_y + rad_y), 0.5 * WAVE103_HOMODYNE_RAMP_EPS / jnp.maximum(rad_y + jnp.abs(u_y), fl)), fl)
    up_y_safe = jnp.minimum(up_y, WAVE103_HOMODYNE_UP_SWITCH)
    p2_y = up_y_safe * up_y_safe
    p4_y = p2_y * p2_y
    wp_y = wp_c[y_safe]
    log_iy_lo = jnp.log(wp_y * (p4_y * p4_y) + WAVE103_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u)
    log_iy_hi = jnp.log(jnp.maximum(wp_y, fl)) + 8.0 * jnp.log(jnp.maximum(up_y * inv_u, fl))
    log_iy = jnp.where(up_y <= WAVE103_HOMODYNE_UP_SWITCH, log_iy_lo, log_iy_hi)
    log_z_fl = jnp.log(n_valid_c * WAVE103_HOMODYNE_FLOOR) + 8.0 * jnp.log(inv_u)
    log_z = jnp.where(z_t_s > 0.0, jnp.maximum(jnp.log(jnp.maximum(z_t_s, fl)), log_z_fl), log_z_fl)
    return jnp.sum((log_z - log_iy) * tok_valid.astype(jnp.float32))


def wave104_adaptive_povm_loss_jax(
    z_flat: Any,
    y_flat: Any,
    ro_h: dict[str, Any],
    aux_state: dict[str, Any],
    ctrl_flat: tuple[Any, Any],
    cfg: Wave104AdaptivePOVMConfig,
) -> Any:
    """Exact 2-Stage Sequential Quantum Adaptive Cluster POVM loss (`6` args <= 8, `0` forbidden ops)."""
    v_valid, v_head = int(cfg.vocab_size), int(cfg.head_vocab)
    k_cl, b_cap = int(cfg.num_clusters), min(int(cfg.bucket_tok_cap), int(z_flat.shape[0]))
    s_root, d_root = ctrl_flat
    tok_cluster = jax.lax.stop_gradient(aux_state["tok_cluster"])
    tok_slot = jax.lax.stop_gradient(aux_state["tok_slot"])
    slot_mask = jax.lax.stop_gradient(aux_state["slot_mask"])

    valid_tok = (y_flat >= 0) & (y_flat < v_valid)
    y_safe = jnp.where(valid_tok, y_flat, 0)
    is_tail = valid_tok & (y_flat >= v_head)
    cl_y = jnp.where(is_tail, tok_cluster[y_safe], -1)
    sl_y = jnp.where(is_tail, tok_slot[y_safe], 0)
    y_root = jnp.where(valid_tok, jnp.where(is_tail, v_head + cl_y, y_safe), -1)

    n_valid = jnp.maximum(jnp.sum(valid_tok.astype(jnp.float32)), 1.0)
    inv_denom = 1.0 / n_valid

    # Stage 1: Root 8th-power homodyne Born measurement over (V_head + K) = 4,128 outcomes
    kcfg = Wave103ReadoutKernelConfig(
        chunk_tokens=int(z_flat.shape[0]),
        use_pallas_readout=False,
        safe_div_floor=WAVE103_SAFE_DIV_FLOOR,
        neg_cutoff=WAVE103_HOMODYNE_NEG_CUTOFF,
        up_switch=WAVE103_HOMODYNE_UP_SWITCH,
        ramp_eps=WAVE103_HOMODYNE_RAMP_EPS,
        born_floor=WAVE103_HOMODYNE_FLOOR,
    )
    loss_root = wave103_jax_one_hot_free_ce_chunk(
        z_flat,
        ro_h["w_root_eff"],
        ro_h["w_root_pos"],
        (s_root, d_root),
        y_root.astype(jnp.int32),
        (inv_denom, v_head + k_cl, False),
        kcfg,
    )

    # Stage 2: Conditional fine measurement in shared St(2048, d_tail) subspace via K-cluster scan
    prec = jax.lax.Precision.HIGHEST if z_flat.dtype == jnp.float32 else jax.lax.Precision.DEFAULT
    z_proj = jnp.matmul(z_flat, ro_h["p_tail"].astype(z_flat.dtype), preferred_element_type=jnp.float32, precision=prec)
    z_fine = (z_proj * jax.lax.rsqrt(jnp.sum(z_proj * z_proj, axis=-1, keepdims=True) + WAVE104_A2_NORM_EPS)).astype(z_flat.dtype)
    s_fine = s_root * ro_h["beta_fine_ratio"]
    d_fine = d_root + ro_h["lo_bias_fine"]

    n_tok = int(z_flat.shape[0])
    tok_arange = jnp.arange(n_tok, dtype=jnp.int32)
    bkt_arange = jnp.arange(b_cap, dtype=jnp.int32)

    def _cluster_body(acc: Any, xs: tuple[Any, Any, Any, Any]) -> tuple[Any, None]:
        c_idx, w_c, wp_c, m_c = xs
        hit = cl_y == c_idx
        # Rank hits first (0..n_hit-1) and non-hits last via static top-k / argsort (`0` dynamic shapes)
        # Pack keys: hit -> tok_idx, miss -> n_tok + tok_idx
        sort_key = jnp.where(hit, tok_arange, n_tok + tok_arange)
        order = jnp.argsort(sort_key)[:b_cap]
        n_hit = jnp.sum(hit.astype(jnp.int32))
        bkt_valid = bkt_arange < n_hit
        loss_c = _homodyne_cluster_ce_jax(
            z_fine[order], w_c, wp_c, m_c, (s_fine[order], d_fine[order]), sl_y[order], bkt_valid
        )
        return acc + loss_c, None

    # Checkpoint scan body so peak HBM stays O(B_cap * C_max) (~3 MB) instead of K * B_cap * C_max
    scan_fn = jax.checkpoint(_cluster_body)
    loss_tail_sum, _ = jax.lax.scan(
        scan_fn,
        jnp.array(0.0, dtype=jnp.float32),
        (jnp.arange(k_cl, dtype=jnp.int32), ro_h["w_fine_eff"], ro_h["w_fine_pos"], slot_mask),
    )
    return loss_root + loss_tail_sum * inv_denom


def _homodyne_probs_np(r_val: np.ndarray, w_pos: np.ndarray, mask: np.ndarray, s_c: np.ndarray, d_c: np.ndarray) -> np.ndarray:
    u = 1.0 + WAVE103_SINGLE_FOCK_SCALE * (s_c[:, None] * r_val - d_c[:, None])
    rad = np.sqrt(u * u + WAVE103_HOMODYNE_RAMP_EPS)
    up = np.where(u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + rad), 0.0)
    up_max = np.max(np.where(mask[None, :] > 0.0, up, 1.0), axis=-1)
    inv_u = 1.0 / np.where(up_max > WAVE103_HOMODYNE_UP_SWITCH, up_max, 1.0)
    phi_s = (up * inv_u[:, None]) ** 8
    n_valid = max(1.0, float(np.sum(mask > 0.0)))
    num = np.where(mask[None, :] > 0.0, w_pos[None, :] * phi_s + WAVE103_HOMODYNE_FLOOR * (inv_u[:, None] ** 8), 0.0)
    denom = np.sum(num, axis=-1, keepdims=True)
    return num / np.maximum(denom, 1.0e-37)


def compute_a2_full_vocab_probs_np(
    z_np: np.ndarray,
    ro_np: dict[str, np.ndarray],
    aux_np: dict[str, np.ndarray],
    ctrl_np: tuple[np.ndarray, np.ndarray],
    cfg: Wave104AdaptivePOVMConfig,
) -> np.ndarray:
    """Compute exact full-vocabulary `(N, V_valid)` probabilities for normalization & parity tests."""
    v_valid, v_head, k_cl = int(cfg.vocab_size), int(cfg.head_vocab), int(cfg.num_clusters)
    s_root, d_root = np.asarray(ctrl_np[0], dtype=np.float64), np.asarray(ctrl_np[1], dtype=np.float64)
    z_f = np.asarray(z_np, dtype=np.float64)
    n_tok = z_f.shape[0]

    w_root = np.asarray(ro_np["w_root_eff"], dtype=np.float64)
    wp_root = np.asarray(ro_np["w_root_pos"], dtype=np.float64)
    r_root = z_f @ w_root.T
    p_root = _homodyne_probs_np(r_root, wp_root, np.ones((v_head + k_cl,), dtype=np.float64), s_root, d_root)

    p_tail = np.asarray(ro_np["p_tail"], dtype=np.float64)
    zf = z_f @ p_tail
    zf = zf / np.sqrt(np.sum(zf * zf, axis=-1, keepdims=True) + WAVE104_A2_NORM_EPS)
    s_fine = s_root * float(ro_np["beta_fine_ratio"])
    d_fine = d_root + float(ro_np["lo_bias_fine"])

    w_fine = np.asarray(ro_np["w_fine_eff"], dtype=np.float64)
    wp_fine = np.asarray(ro_np["w_fine_pos"], dtype=np.float64)
    slot_mask = np.asarray(aux_np["slot_mask"], dtype=np.float64)
    slot_to_tok = np.asarray(aux_np["slot_to_tok"], dtype=np.int64)

    probs = np.zeros((n_tok, v_valid), dtype=np.float64)
    probs[:, :v_head] = p_root[:, :v_head]
    for c_i in range(k_cl):
        p_c = _homodyne_probs_np(zf @ w_fine[c_i].T, wp_fine[c_i], slot_mask[c_i], s_fine, d_fine)
        valid_slots = np.where(slot_mask[c_i] > 0.0)[0]
        tok_ids = slot_to_tok[c_i, valid_slots]
        probs[:, tok_ids] = p_root[:, v_head + c_i : v_head + c_i + 1] * p_c[:, valid_slots]
    return probs


__all__ = [
    "WAVE104_A2_BUCKET_TOK_CAP",
    "WAVE104_A2_CLUSTER_CAP",
    "WAVE104_A2_HEAD_VOCAB",
    "WAVE104_A2_NORM_EPS",
    "WAVE104_A2_NUM_CLUSTERS",
    "WAVE104_A2_POVM_FLOOR",
    "WAVE104_A2_TAIL_DIM",
    "WAVE104_EMEANS_ALPHA_INIT",
    "WAVE104_EMEANS_ALPHA_MIN",
    "WAVE104_EMEANS_ASSIGN_STEP",
    "WAVE104_EMEANS_DEAD_FRAC",
    "WAVE104_EMEANS_SPLIT_EPS",
    "WAVE104_EMEANS_TRACK_CAP",
    "Wave104AdaptivePOVMConfig",
    "Wave104EMeansConfig",
    "Wave104SphericalEMeansTracker",
    "compute_a2_full_vocab_probs_np",
    "compute_emeans_cosine_alpha",
    "init_wave104_a2_aux_state",
    "permute_fine_table_lossless_np",
    "wave104_adaptive_povm_loss_jax",
]
