r"""Wave 146 Primitives: Exact Iso-HBM Non-Uniform `Engram-L7` Row Reallocation & HBM-Safe Bucket Telemetry.

When to Use This Building Block:
- **Exact `20.43 GB` Iso-HBM Non-Uniform `Engram-L7` Row Allocation (`resolve_wave146_sparse_row_counts`,
  `init_wave146_sparse_table`, `compute_wave146_4order_sign_hashes_jax`)**:
  - Reallocates row counts across the 4 `128`-lane-aligned (`0%` TPU padding) Engram tables `(256, 128, 128, 256)`
    using `(0.5×, 1.5×, 2.0×, 0.75×)` (`6.65M × 256` `x0` bigram, `19.95M × 128` `L7` trigram, `26.60M × 128` `L7`
    4-gram, `9.975M × 256` `L2` skip-bi) -> `10,214,400,000` sparse params (`20.4288 GB` BF16 — bit-for-bit identical
    to uniform `13.3M × 768`!).
  - When `nonuniform_rows=False`, `resolve_wave146_sparse_row_counts` returns `(N, N, N, N)` and hashing is bit-identical
    to Wave 137–145 (`compute_wave137_4order_sign_hashes_jax`).
- **HBM-Safe Per-Order `touched_row_frac` & `sp_rms` Profiler (`probe_wave146_sparse_stats`)**:
  - Computes exact per-order non-zero row touch fraction (`rows 1..R-1`) and RMS across `20.43 GB` BF16 TPU tables in
    `1M`-row chunks (`< 0.5 GiB` temp HBM, `0` `jnp.sqrt` on device, Gate G4 PASS).

Why It Was Built & Provenance (`Wave 146` / `EXPERIMENT_PLAN_165.md` / Rules 1–9):
- Composes frozen Wave 103–145 primitives cleanly (`0` edits to legacy files, `100%` Gate G4 op-pure).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import numpy as np

from qdlblocks_jax.wave103_optax_muon import (
    WAVE103_MUON_MOMENTUM,
    WAVE103_MUON_MOMENTUM_INIT,
    WAVE103_MUON_MOMENTUM_WARMUP,
    WAVE103_TWO_PI,
)
from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX
from qdlblocks_jax.wave123_quadrature_and_sparse import (
    WAVE123_BIGRAM_HASH_P1,
    WAVE123_BIGRAM_HASH_P2,
)
from qdlblocks_jax.wave126_fast_sparse_model import (
    WAVE126_TRIGRAM_HASH_P1,
    WAVE126_TRIGRAM_HASH_P2,
    WAVE126_TRIGRAM_HASH_P3,
)
from qdlblocks_jax.wave128_speedrun_model import (
    WAVE128_SIGN_BI_P1,
    WAVE128_SIGN_BI_P2,
    WAVE128_SIGN_TRI_P1,
    WAVE128_SIGN_TRI_P2,
    WAVE128_SIGN_TRI_P3,
    WAVE128_SPARSE_STEP_CLIP,
    Wave128JaxModelConfig,
    unwrap_w128_to_w109_cfg,
)
from qdlblocks_jax.wave130_anvil2_and_calibration import Wave130CalibSpec
from qdlblocks_jax.wave131_cplm_and_stratified_ht import (
    WAVE131_GROUP_CLIP_NORM,
    _clip_grads_with_group_telemetry_jax,
)
from qdlblocks_jax.wave137_moe8_and_engram import (
    WAVE137_4G_HASH_P1,
    WAVE137_4G_HASH_P2,
    WAVE137_4G_HASH_P3,
    WAVE137_4G_HASH_P4,
    WAVE137_4G_SIGN_P1,
    WAVE137_4G_SIGN_P2,
    WAVE137_4G_SIGN_P3,
    WAVE137_4G_SIGN_P4,
    WAVE137_SKIP_HASH_P1,
    WAVE137_SKIP_HASH_P2,
    WAVE137_SKIP_SIGN_P1,
    WAVE137_SKIP_SIGN_P2,
)
from qdlblocks_jax.wave140_canon_and_dual_engram import gather_wave140_sparse_features_jax
from qdlblocks_jax.wave141_eval_and_autopsy import WAVE141_ORDER_NAMES_4
from qdlblocks_jax.wave142_cwd25_mhc_and_glu import (
    _apply_w142_anvil2_muon_updates,
    apply_wave142_adamw_cautious_wd_leaf_jax,
)
from qdlblocks_jax.wave143_kraus2_and_minlr0 import resolve_wave143_adamw_leaf_wd
from qdlblocks_jax.wave144_g1mlp_engraml7_12l640 import (
    apply_wave144_4order_sparse_sgd_jax,
    resolve_wave144_engram4_dims,
)
from qdlblocks_jax.wave145_fullproj_engram_and_suite import (
    Wave145Spec,
    prepare_wave145_step_weights,
    wave145_forward_blended_loss_from_sp_sum,
)

if HAS_JAX:
    import jax
    import jax.numpy as jnp
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_165.md Section 2
# ==============================================================================
WAVE146_NONUNIFORM_ROW_MULTS: tuple[float, float, float, float] = (0.5, 1.5, 2.0, 0.75)
WAVE146_NONUNIFORM_ROWS_13P3M: tuple[int, int, int, int] = (6_650_000, 19_950_000, 26_600_000, 9_975_000)
WAVE146_STATS_ROW_CHUNK: int = 1_000_000


@dataclass(frozen=True)
class Wave146Spec:
    """Immutable Wave 146 lock spec wrapping `Wave145Spec` + optional non-uniform `Engram-L7` rows (`2` fields)."""

    base: Wave145Spec
    nonuniform_rows: bool = False


def resolve_wave146_sparse_row_counts(base_rows: int, nonuniform_rows: bool) -> tuple[int, int, int, int]:
    """Return `(r_bi, r_tri, r_4g, r_skip)` matching exact iso-HBM (`0.5×, 1.5×, 2.0×, 0.75×` when enabled, `2` args)."""
    n_b = max(4, int(base_rows))
    if not bool(nonuniform_rows):
        return (n_b, n_b, n_b, n_b)
    if n_b == 13_300_000:
        return WAVE146_NONUNIFORM_ROWS_13P3M
    return tuple(max(4, int(round(float(n_b) * m))) for m in WAVE146_NONUNIFORM_ROW_MULTS)  # type: ignore[return-value]


def init_wave146_sparse_table(cfg: Wave128JaxModelConfig, nonuniform_rows: bool) -> tuple[Any, ...]:
    """Allocate exact `20.4288 GB` iso-HBM 4-order BF16 sparse tables (`128`-lane aligned, `0%` padding, `2` args)."""
    b109 = unwrap_w128_to_w109_cfg(cfg)
    d_ri = 2 * int(b109.d_c)
    dims = resolve_wave144_engram4_dims(d_ri)
    rows4 = resolve_wave146_sparse_row_counts(int(cfg.sparse_rows), bool(nonuniform_rows))
    if HAS_JAX:
        dt = jnp.bfloat16 if bool(b109.bfloat16_weights) else jnp.float32
        return tuple(jnp.zeros((int(r), int(w)), dtype=dt) for r, w in zip(rows4, dims))
    return tuple(np.zeros((int(r), int(w)), dtype=np.float32) for r, w in zip(rows4, dims))


def compute_wave146_4order_sign_hashes_jax(
    idx: Any,
    doc_ids: Any,
    row_counts: tuple[int, int, int, int],
    prev_carry3: tuple[Any, Any] | None = None,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
    """Compute `<BOS>`-isolated per-order `(bi, tri, 4g, skip-bi)` hashes & signs with per-order row counts (`4` args)."""
    idx_i32 = idx.astype(jnp.int32)
    bsz, seq_t = idx_i32.shape
    if prev_carry3 is not None:
        p_tok3, p_doc3 = prev_carry3
        ext_tok = jnp.concatenate((p_tok3.astype(jnp.int32), idx_i32), axis=1)
        ext_doc = jnp.concatenate((p_doc3.astype(jnp.int32), doc_ids.astype(jnp.int32)), axis=1)
        t_m3, t_m2, t_m1 = ext_tok[:, :-3], ext_tok[:, 1:-2], ext_tok[:, 2:-1]
        same_1 = ext_doc[:, 3:] == ext_doc[:, 2:-1]
        same_2 = same_1 & (ext_doc[:, 3:] == ext_doc[:, 1:-2])
        same_3 = same_2 & (ext_doc[:, 3:] == ext_doc[:, :-3])
    else:
        t_m1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.int32), idx_i32[:, :-1]), axis=1)
        same_1 = jnp.concatenate((jnp.zeros((bsz, 1), dtype=jnp.bool_), doc_ids[:, 1:] == doc_ids[:, :-1]), axis=1)
        t_m2 = jnp.concatenate((jnp.zeros((bsz, 2), dtype=jnp.int32), idx_i32[:, :-2]), axis=1) if seq_t >= 2 else jnp.zeros_like(idx_i32)
        same_2 = same_1 & (jnp.concatenate((jnp.zeros((bsz, 2), dtype=jnp.bool_), doc_ids[:, 2:] == doc_ids[:, :-2]), axis=1) if seq_t >= 2 else jnp.zeros((bsz, seq_t), dtype=jnp.bool_))
        t_m3 = jnp.concatenate((jnp.zeros((bsz, 3), dtype=jnp.int32), idx_i32[:, :-3]), axis=1) if seq_t >= 3 else jnp.zeros_like(idx_i32)
        same_3 = same_2 & (jnp.concatenate((jnp.zeros((bsz, 3), dtype=jnp.bool_), doc_ids[:, 3:] == doc_ids[:, :-3]), axis=1) if seq_t >= 3 else jnp.zeros((bsz, seq_t), dtype=jnp.bool_))

    m_bi = max(1, int(row_counts[0]) - 1)
    m_tri = max(1, int(row_counts[1]) - 1)
    m_4g = max(1, int(row_counts[2]) - 1)
    m_sk = max(1, int(row_counts[3]) - 1)

    raw_bi = jnp.bitwise_xor(t_m1 * WAVE123_BIGRAM_HASH_P1, idx_i32 * WAVE123_BIGRAM_HASH_P2)
    h_bi = jnp.where(same_1, jnp.remainder(jnp.abs(raw_bi), m_bi) + 1, 0)
    sb_raw = jnp.bitwise_xor(t_m1 * WAVE128_SIGN_BI_P1, idx_i32 * WAVE128_SIGN_BI_P2)
    s_bi = jnp.where(same_1, jnp.where((sb_raw & 1) == 0, 1.0, -1.0), 0.0).astype(jnp.bfloat16)

    raw_tri = jnp.bitwise_xor(jnp.bitwise_xor(t_m2 * WAVE126_TRIGRAM_HASH_P1, t_m1 * WAVE126_TRIGRAM_HASH_P2), idx_i32 * WAVE126_TRIGRAM_HASH_P3)
    h_tri = jnp.where(same_2, jnp.remainder(jnp.abs(raw_tri), m_tri) + 1, 0)
    st_raw = jnp.bitwise_xor(jnp.bitwise_xor(t_m2 * WAVE128_SIGN_TRI_P1, t_m1 * WAVE128_SIGN_TRI_P2), idx_i32 * WAVE128_SIGN_TRI_P3)
    s_tri = jnp.where(same_2, jnp.where((st_raw & 1) == 0, 1.0, -1.0), 0.0).astype(jnp.bfloat16)

    raw_4g = jnp.bitwise_xor(
        jnp.bitwise_xor(t_m3 * WAVE137_4G_HASH_P1, t_m2 * WAVE137_4G_HASH_P2),
        jnp.bitwise_xor(t_m1 * WAVE137_4G_HASH_P3, idx_i32 * WAVE137_4G_HASH_P4),
    )
    h_4g = jnp.where(same_3, jnp.remainder(jnp.abs(raw_4g), m_4g) + 1, 0)
    s4_raw = jnp.bitwise_xor(
        jnp.bitwise_xor(t_m3 * WAVE137_4G_SIGN_P1, t_m2 * WAVE137_4G_SIGN_P2),
        jnp.bitwise_xor(t_m1 * WAVE137_4G_SIGN_P3, idx_i32 * WAVE137_4G_SIGN_P4),
    )
    s_4g = jnp.where(same_3, jnp.where((s4_raw & 1) == 0, 1.0, -1.0), 0.0).astype(jnp.bfloat16)

    raw_sk = jnp.bitwise_xor(t_m2 * WAVE137_SKIP_HASH_P1, idx_i32 * WAVE137_SKIP_HASH_P2)
    h_sk = jnp.where(same_2, jnp.remainder(jnp.abs(raw_sk), m_sk) + 1, 0)
    ss_raw = jnp.bitwise_xor(t_m2 * WAVE137_SKIP_SIGN_P1, idx_i32 * WAVE137_SKIP_SIGN_P2)
    s_sk = jnp.where(same_2, jnp.where((ss_raw & 1) == 0, 1.0, -1.0), 0.0).astype(jnp.bfloat16)
    return h_bi, s_bi, h_tri, s_tri, h_4g, s_4g, h_sk, s_sk


if HAS_JAX:

    @jax.jit
    def _w146_slice_sq_and_touched_jax(sl: Any) -> tuple[Any, Any]:
        sf = sl.astype(jnp.float32)
        sq = jnp.sum(sf * sf)
        touched = jnp.sum(jnp.any(sl != 0, axis=-1).astype(jnp.int32))
        return sq, touched
else:
    _w146_slice_sq_and_touched_jax = None


def probe_wave146_sparse_stats(sparse_table: tuple[Any, ...]) -> dict[str, Any]:
    """HBM-safe per-order `touched_row_frac`, `sp_rms`, & exact byte audit across `20.43 GB` tables (`1` arg)."""
    out: dict[str, Any] = {}
    tot_sq, tot_elems, tot_bytes = 0.0, 0, 0
    for i, tbl in enumerate(sparse_table):
        nm = WAVE141_ORDER_NAMES_4[i] if i < len(WAVE141_ORDER_NAMES_4) else f"ord{i}"
        n_rows, width = int(tbl.shape[0]), int(tbl.shape[1])
        itemsize = int(getattr(tbl.dtype, "itemsize", 2))
        tot_bytes += n_rows * width * itemsize
        sq_i, touched_i = 0.0, 0
        if HAS_JAX and hasattr(tbl, "devices"):
            for r0 in range(1, n_rows, WAVE146_STATS_ROW_CHUNK):
                r1 = min(n_rows, r0 + WAVE146_STATS_ROW_CHUNK)
                sq_c, tc_c = _w146_slice_sq_and_touched_jax(tbl[r0:r1])
                sq_i += float(sq_c)
                touched_i += int(tc_c)
        else:
            arr = np.asarray(tbl[1:], dtype=np.float32)
            sq_i = float(np.sum(arr * arr))
            touched_i = int(np.sum(np.any(arr != 0.0, axis=-1)))
        active_rows = max(1, n_rows - 1)
        rms_i = math.sqrt(sq_i / float(active_rows * width))
        frac_i = float(touched_i) / float(active_rows)
        out[f"rows_{nm}"] = n_rows
        out[f"width_{nm}"] = width
        out[f"sp_rms_{nm}"] = round(rms_i, 6)
        out[f"touched_row_frac_{nm}"] = round(frac_i, 5)
        tot_sq += sq_i
        tot_elems += active_rows * width
    out["table_rms"] = round(math.sqrt(tot_sq / float(max(1, tot_elems))), 6)
    out["total_sparse_bytes"] = int(tot_bytes)
    out["total_sparse_gb"] = round(float(tot_bytes) / 1.0e9, 4)
    return out


# ==============================================================================
# Donated Wave 146 Training Step Supporting Per-Order Non-Uniform Row Counts
# ==============================================================================
def _w146_train_step_core(
    state_in: tuple[dict[str, Any], tuple[Any, ...], dict[str, Any]],
    batch_xy: tuple[Any, Any],
    sched_args: tuple[Any, Any, Any, Any],
    aux_tables: tuple[Any | None, Any | None],
    model_cfg: Wave128JaxModelConfig,
    specs_meta: tuple[Wave130CalibSpec, Wave146Spec, dict[str, Any]],
    step_flags: tuple[bool, bool],
) -> tuple[dict[str, Any], tuple[Any, ...], dict[str, Any], tuple[Any, Any, Any, Any, Any, Any]]:
    """Top-level pure Wave 146 donated step supporting uniform & non-uniform `Engram-L7` rows (`7` args)."""
    params, sparse_table, opt_state = state_in
    x_micro, y_micro = batch_xy
    lr_mult, lr_scales_5d, step_scalars, rng_key = sched_args
    case_lut, wh_book = aux_tables
    calib_spec, spec146, opt_meta = specs_meta
    spec = spec146.base
    enable_mtp, use_sampled_ro = bool(step_flags[0]), bool(step_flags[1])
    ss = jnp.asarray(step_scalars, dtype=jnp.float32)
    beta_m, mtp_w, lr_mult_sp = ss[0], ss[1], ss[2]
    buckets = opt_meta["buckets"]
    ga_n = max(1, int(x_micro.shape[0]))
    inv_ga = jnp.asarray(1.0 / float(ga_n), dtype=jnp.float32)
    b109 = unwrap_w128_to_w109_cfg(model_cfg)
    bos_id = int(b109.bos_token_id)
    row_counts = tuple(int(t.shape[0]) for t in sparse_table)

    hoisted_w, hoist_vjp = jax.vjp(lambda p: prepare_wave145_step_weights(p, None, model_cfg, calib_spec, eval_mode=False), params)

    def _micro_loss(hw: dict[str, Any], sp_sum: Any, xm: Any, ym: Any, rkey: Any) -> tuple[Any, Any]:
        return wave145_forward_blended_loss_from_sp_sum(
            hw, sp_sum, (xm, ym), wh_book, model_cfg, (calib_spec, spec), (False, enable_mtp, use_sampled_ro), (mtp_w, rkey)
        )

    vg_fn = jax.value_and_grad(_micro_loss, argnums=(0, 1), has_aux=True)
    init_g = jax.tree_util.tree_map(lambda a: jnp.zeros_like(a, dtype=jnp.float32), hoisted_w)
    subkeys = jax.random.split(rng_key, ga_n)

    def _scan_body(carry: tuple[Any, Any, Any], xs: tuple[Any, Any, Any]) -> tuple[tuple[Any, Any, Any], tuple[Any, ...]]:
        xm, ym, rk = xs
        doc_ids = jnp.cumsum((xm == bos_id).astype(jnp.int32), axis=1)
        x_can = case_lut[xm] if case_lut is not None else xm
        hs = compute_wave146_4order_sign_hashes_jax(x_can, doc_ids, row_counts)
        sp_sum = gather_wave140_sparse_features_jax(sparse_table, hs)
        (lm, d_vec), (gm, g_sp) = vg_fn(hoisted_w, sp_sum, xm, ym, rk)
        return (
            carry[0] + lm, carry[1] + d_vec,
            jax.tree_util.tree_map(lambda ga, g: ga + g.astype(jnp.float32), carry[2], gm),
        ), (*hs, g_sp.astype(jnp.bfloat16))

    init_carry = (jnp.array(0.0, dtype=jnp.float32), jnp.zeros((18,), dtype=jnp.float32), init_g)
    (loss_sum, d_sum, g_sum), (*hs_all, g_sp_all) = jax.lax.scan(_scan_body, init_carry, (x_micro, y_micro, subkeys))
    (grads,) = hoist_vjp(jax.tree_util.tree_map(lambda g, w: (g * inv_ga).astype(w.dtype), g_sum, hoisted_w))

    step_i = opt_state["step"] + jnp.array(1, dtype=jnp.int32)
    step_f = step_i.astype(jnp.float32)
    mom = jnp.asarray(WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32) + jnp.minimum(1.0, jnp.maximum(0.0, step_f / float(max(1, WAVE103_MUON_MOMENTUM_WARMUP)))) * jnp.asarray(WAVE103_MUON_MOMENTUM - WAVE103_MUON_MOMENTUM_INIT, dtype=jnp.float32)
    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(params)
    paths = [".".join(str(getattr(kp, "key", kp)) for kp in kpt) for kpt, _ in path_leaves]
    leaves = [lf for _, lf in path_leaves]
    grad_leaves, grads_finite, (gn_emb_sp, gn_bb, gn_ratio) = _clip_grads_with_group_telemetry_jax(
        jax.tree_util.tree_leaves(grads), paths, buckets, g_sp_all,
        (float(opt_meta.get("grad_clip_norm", WAVE131_GROUP_CLIP_NORM)), False, 1.0 / float(ga_n)),
    )
    ms, ps, hrs, hfs, os_ = lr_scales_5d[0], lr_scales_5d[1], lr_scales_5d[2], lr_scales_5d[3], lr_scales_5d[4]

    new_leaves, new_muon, new_muon_slow = _apply_w142_anvil2_muon_updates(
        leaves, grad_leaves, (opt_state["muon_buf"], opt_state["muon_buf_slow"]), paths, opt_meta, lr_mult * ms * opt_meta["muon_lr"], (mom, step_i)
    )

    new_m, new_v = dict(opt_state["adam_m"]), dict(opt_state["adam_v"])
    adam_bkts = ("phase", "head_root", "head_fine", "povm", "scalar", "beta", "coinc", "attn_gamma", "sparse_gate_proj")
    for idx_i, p in enumerate(paths):
        bkt = buckets[p]
        if bkt not in adam_bkts:
            continue
        if bkt == "phase":
            lr_l = lr_mult * ps * opt_meta["phase"]
        elif bkt == "head_root":
            lr_l = lr_mult * hrs * opt_meta["head_root"]
        elif bkt == "head_fine":
            lr_l = lr_mult * hfs * opt_meta["head_fine"]
        elif bkt == "beta":
            lr_l = lr_mult * os_ * beta_m * opt_meta["beta"]
        else:
            lr_l = lr_mult * os_ * opt_meta[bkt]
        wd_l = resolve_wave143_adamw_leaf_wd(p, opt_meta)
        pn, mn, vn = apply_wave142_adamw_cautious_wd_leaf_jax(new_leaves[idx_i], grad_leaves[idx_i], (new_m[p], new_v[p]), step_f, lr_l, wd_l)
        if bkt == "phase":
            pn = jnp.remainder(pn + np.pi, WAVE103_TWO_PI) - np.pi
        new_leaves[idx_i], new_m[p], new_v[p] = pn, mn, vn

    loss_avg, diag_avg = loss_sum * inv_ga, d_sum * inv_ga
    ok = grads_finite & jnp.isfinite(loss_avg)
    lr_sp = lr_mult_sp * ps * jnp.asarray(float(opt_meta.get("sparse_lr", model_cfg.sparse_lr)), dtype=jnp.float32)
    wd_clip = (float(calib_spec.sparse_per_hit_wd), float(opt_meta.get("sparse_step_clip", WAVE128_SPARSE_STEP_CLIP)))
    out_table, nz_frac = apply_wave144_4order_sparse_sgd_jax(sparse_table, tuple(hs_all), g_sp_all, lr_sp, ok, wd_clip)

    cand_p = jax.tree_util.tree_unflatten(treedef, new_leaves)
    out_p = jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), cand_p, params)
    out_o: dict[str, Any] = {
        "step": jnp.where(ok, step_i, opt_state["step"]),
        "skipped_steps": opt_state["skipped_steps"] + jnp.where(ok, jnp.array(0, dtype=jnp.int32), jnp.array(1, dtype=jnp.int32)),
        "muon_buf": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon, opt_state["muon_buf"]),
        "muon_buf_slow": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_muon_slow, opt_state["muon_buf_slow"]),
        "adam_m": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_m, opt_state["adam_m"]),
        "adam_v": jax.tree_util.tree_map(lambda n, o: jnp.where(ok, n, o), new_v, opt_state["adam_v"]),
    }
    return out_p, out_table, out_o, (loss_avg, nz_frac, gn_emb_sp, gn_bb, gn_ratio, diag_avg)


def make_wave146_jax_train_step(
    model_cfg: Wave128JaxModelConfig,
    calib_spec: Wave130CalibSpec,
    spec146: Wave146Spec,
    opt_meta: dict[str, Any],
    step_flags: tuple[bool, bool] = (True, True),
) -> Any:
    """Compile donated-buffer `jax.jit` Wave 146 step donating `(params, sparse_table, opt_state)` (`5` args)."""
    specs_meta = (calib_spec, spec146, opt_meta)

    @partial(jax.jit, donate_argnums=(0, 1, 2))
    def _step(
        params: dict[str, Any],
        sparse_table: tuple[Any, ...],
        opt_state: dict[str, Any],
        batch_xy: tuple[Any, Any],
        sched_args: tuple[Any, Any, Any, Any],
        aux_tables: tuple[Any | None, Any | None],
    ) -> tuple[dict[str, Any], tuple[Any, ...], dict[str, Any], tuple[Any, Any, Any, Any, Any, Any]]:
        return _w146_train_step_core((params, sparse_table, opt_state), batch_xy, sched_args, aux_tables, model_cfg, specs_meta, step_flags)

    return _step


__all__ = [
    "WAVE146_NONUNIFORM_ROWS_13P3M",
    "WAVE146_NONUNIFORM_ROW_MULTS",
    "WAVE146_STATS_ROW_CHUNK",
    "Wave146Spec",
    "compute_wave146_4order_sign_hashes_jax",
    "init_wave146_sparse_table",
    "make_wave146_jax_train_step",
    "probe_wave146_sparse_stats",
    "resolve_wave146_sparse_row_counts",
]
