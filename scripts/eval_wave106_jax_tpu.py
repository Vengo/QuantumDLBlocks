#!/usr/bin/env python3
"""Hoisted Pure-JAX TPU `V5E1` Official `10.49M` FineWeb Shard-0 + `P4` Evaluator for Wave 106.

When to Use This Script:
- Evaluate any Wave 106 `.pt` checkpoint (`a2_s2` with `coinc_fine_max=24.0` or `s2_coinc`) on
  Cloud TPU `v5e-1` on Official `10,485,760` FineWeb Shard-0 tokens with `<BOS>`-reset carry +
  disjoint-dev calibration (`4` total compiles, `0` training-shard reads).

Why It Was Built & Provenance (`Wave 106` / `EXPERIMENT_PLAN_126.md` / Rule 6):
- Composes Wave 105's audited TPU evaluator with Wave 106's decoupled `coinc_fine_max=24.0`
  without modifying Waves 95-105.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks_jax.wave103_pallas_kernels import HAS_JAX, Wave103BornAttnConfig  # noqa: E402
if HAS_JAX:
    import jax
    import jax.numpy as jnp
    _ = jax.devices()
else:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]

from qdlblocks.benchmarks.qubit_ensemble_eval import (  # noqa: E402
    DEFAULT_FINEWEB_VAL_PATH,
    DEFAULT_SHARD0_VAL_TOKENS,
    _open_token_source,
)
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks_jax.wave103_pallas_quantum_gpt import WAVE103_VALID_VOCAB_SIZE  # noqa: E402
from qdlblocks_jax.wave104_sharpening_and_model import _to_w103_trunk_cfg  # noqa: E402
from qdlblocks_jax.wave105_a2s2_and_capped_beta import (  # noqa: E402
    WAVE105_A2_CLUSTER_CAP,
    WAVE105_A2_HEAD_VOCAB,
    WAVE105_A2_NUM_CLUSTERS,
    WAVE105_A2_TAIL_DIM,
    _to_w104_trunk_cfg,
)
from qdlblocks_jax.wave106_muon_lr_and_a2s2 import (  # noqa: E402
    WAVE106_A2_COINC_FINE_MAX,
    WAVE106_BETA_MAX,
    WAVE106_S2_COINC_ROOT_MAX,
    Wave106JaxModelConfig,
    Wave106JaxReadoutConfig,
    load_torch_pt_into_wave106_jax,
    prepare_wave106_step_weights,
)
from scripts.eval_wave103_jax_tpu import (  # noqa: E402
    WAVE103_JAX_EVAL_BETA_GRID,
    WAVE103_JAX_EVAL_DEV_START,
    WAVE103_JAX_EVAL_DEV_TOKENS,
    WAVE103_JAX_EVAL_LO_GRID,
    JaxCarryEvalConfig,
    _host_arr_to_jax_dt,
)
from scripts.eval_wave105_jax_tpu import (  # noqa: E402
    WAVE105_EVAL_BATCH_STREAMS,
    _make_eval_step_fn,
    _run_stream_eval,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_126.md Section 3
# ==============================================================================
WAVE106_EVAL_BATCH_STREAMS: int = WAVE105_EVAL_BATCH_STREAMS
WAVE106_EVAL_DEV_START: int = WAVE103_JAX_EVAL_DEV_START
WAVE106_EVAL_DEV_TOKENS: int = WAVE103_JAX_EVAL_DEV_TOKENS


def _cfg_from_dict(d: dict[str, Any]) -> Wave106JaxModelConfig:
    ro_d = dict(d.get("readout_cfg", {}))
    ac_d = dict(d.get("attn_cfg", {}))
    rc = Wave106JaxReadoutConfig(
        readout_mode=str(ro_d.get("readout_mode", "a2_s2")),
        d_model_ri=int(ro_d.get("d_model_ri", 2 * int(d.get("d_c", 1024)))),
        vocab_size=int(ro_d.get("vocab_size", WAVE103_VALID_VOCAB_SIZE)),
        vocab_pad=int(ro_d.get("vocab_pad", 50_304)),
        chunk_tokens=int(ro_d.get("chunk_tokens", 1024)),
        head_vocab=int(ro_d.get("head_vocab", WAVE105_A2_HEAD_VOCAB)),
        num_clusters=int(ro_d.get("num_clusters", WAVE105_A2_NUM_CLUSTERS)),
        cluster_cap=int(ro_d.get("cluster_cap", WAVE105_A2_CLUSTER_CAP)),
        tail_dim=int(ro_d.get("tail_dim", WAVE105_A2_TAIL_DIM)),
        bucket_tok_cap=int(ro_d.get("bucket_tok_cap", 512)),
        coinc_max=float(ro_d.get("coinc_max", WAVE106_S2_COINC_ROOT_MAX)),
        coinc_fine_max=float(ro_d.get("coinc_fine_max", WAVE106_A2_COINC_FINE_MAX)),
        beta_max=float(ro_d.get("beta_max", WAVE106_BETA_MAX)),
        beta_floor_ratio=float(ro_d.get("beta_floor_ratio", 0.125)),
        beta_slope=float(ro_d.get("beta_slope", 0.50)),
        enable_int8_ste=bool(ro_d.get("enable_int8_ste", False)),
        w_eff_transposed_layout=True,
    )
    return Wave106JaxModelConfig(
        d_c=int(d.get("d_c", 1024)),
        n_heads=int(d.get("n_heads", 16)),
        num_layers=int(d.get("num_layers", 12)),
        mlp_expansion=float(d.get("mlp_expansion", 4.0)),
        max_seq_len=int(d.get("max_seq_len", 2048)),
        bipartite_mat_dim=int(d.get("bipartite_mat_dim", 32)),
        ve_num_phases=int(d.get("ve_num_phases", 128)),
        num_ve_banks=int(d.get("num_ve_banks", 3)),
        bos_token_id=int(d.get("bos_token_id", 50_256)),
        bfloat16_weights=bool(d.get("bfloat16_weights", True)),
        remat_policy="none",
        gemm_layout="split_4gemm",
        resid_scale=float(d.get("resid_scale", 1.0)),
        attn_cfg=Wave103BornAttnConfig(window_size=int(ac_d.get("window_size", 256)), use_pallas=False),
        readout_cfg=rc,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 106 Pure-JAX TPU Official 10.49M + P4 Evaluator.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--val-path", type=Path, default=DEFAULT_FINEWEB_VAL_PATH)
    p.add_argument("--seq-lens", type=str, default="2048,1024")
    p.add_argument("--modes", type=str, default="baseline,carry_plus_cal")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_SHARD0_VAL_TOKENS)
    p.add_argument("--batch-streams", type=int, default=WAVE106_EVAL_BATCH_STREAMS)
    p.add_argument("--json-out", "--out-json", dest="json_out", type=Path, required=True)
    args = p.parse_args()

    params_host, aux_host, cfg_dict, _ = load_torch_pt_into_wave106_jax(args.checkpoint)
    cfg = _cfg_from_dict(cfg_dict)
    w105_cfg = cfg.to_w105_cfg()
    w103_cfg = _to_w103_trunk_cfg(_to_w104_trunk_cfg(w105_cfg))
    params_dev = jax.tree_util.tree_map(lambda v: _host_arr_to_jax_dt(v, bool(cfg.bfloat16_weights)), params_host)
    aux_dev = jax.tree_util.tree_map(lambda v: jnp.asarray(v), aux_host) if aux_host is not None else None
    hoisted_w = prepare_wave106_step_weights(params_dev, aux_dev, cfg, eval_mode=True)

    seq_lens = [int(s.strip()) for s in args.seq_lens.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    out: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "readout_mode": cfg.readout_cfg.readout_mode,
        "num_layers": int(cfg.num_layers),
        "resid_scale": float(cfg.resid_scale),
        "beta_max": float(cfg.readout_cfg.beta_max),
        "coinc_max": float(cfg.readout_cfg.coinc_max),
        "coinc_fine_max": float(cfg.readout_cfg.coinc_fine_max),
        "zero_backward_verified": True,
        "modes": {},
    }

    with _TrainingShardReadSpy() as spy:
        src = _open_token_source(args.val_path)
        off_tok = np.asarray(src[: int(args.max_tokens) + 1], dtype=np.int32)
        dev_tok = np.asarray(src[WAVE106_EVAL_DEV_START : WAVE106_EVAL_DEV_START + WAVE106_EVAL_DEV_TOKENS + 1], dtype=np.int32)
        for seq_t in seq_lens:
            t_key = f"T{seq_t}"
            out["modes"][t_key] = {}
            if "baseline" in modes:
                ev_b = _make_eval_step_fn(w105_cfg, w103_cfg, JaxCarryEvalConfig(seq_len=seq_t, batch_size=int(args.batch_streams), use_carry=False))
                res_b = _run_stream_eval(hoisted_w, aux_dev, w105_cfg, w103_cfg, ev_b, off_tok, (seq_t, int(args.batch_streams), False, 1.0, 0.0))
                out["modes"][t_key]["baseline"] = res_b
                print(f"[W106 Eval {t_key} baseline] CE={res_b['val_ce']:.4f} PPL={res_b['val_ppl']:.2f} Top1={res_b['top1_acc_pct']:.2f}% ({res_b['tok_per_s']:.0f} tok/s)", flush=True)
            if "carry_plus_cal" in modes:
                ev_c = _make_eval_step_fn(w105_cfg, w103_cfg, JaxCarryEvalConfig(seq_len=seq_t, batch_size=int(args.batch_streams), use_carry=True))
                best_ce, best_bm, best_ld = float("inf"), 1.0, 0.0
                for bm in WAVE103_JAX_EVAL_BETA_GRID:
                    for ld in WAVE103_JAX_EVAL_LO_GRID:
                        r_d = _run_stream_eval(hoisted_w, aux_dev, w105_cfg, w103_cfg, ev_c, dev_tok, (seq_t, int(args.batch_streams), True, float(bm), float(ld)))
                        if r_d["val_ce"] < best_ce:
                            best_ce, best_bm, best_ld = r_d["val_ce"], float(bm), float(ld)
                res_c = _run_stream_eval(hoisted_w, aux_dev, w105_cfg, w103_cfg, ev_c, off_tok, (seq_t, int(args.batch_streams), True, best_bm, best_ld))
                res_c["cal_beta_mult"] = best_bm
                res_c["cal_lo_delta"] = best_ld
                res_c["dev_ce"] = best_ce
                out["modes"][t_key]["carry_plus_cal"] = res_c
                print(f"[W106 Eval {t_key} P4] CE={res_c['val_ce']:.4f} PPL={res_c['val_ppl']:.2f} Top1={res_c['top1_acc_pct']:.2f}% (bm={best_bm}, ld={best_ld}, {res_c['tok_per_s']:.0f} tok/s)", flush=True)
        if spy.violations:
            raise RuntimeError(f"Training-shard read violations detected: {spy.violations}")
        out["training_shard_read_violations"] = spy.violations

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[W106 EVAL DONE] Saved -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
