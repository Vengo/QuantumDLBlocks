#!/usr/bin/env python3
"""Wave 106 Polymorphic Local GPU Auditor: `P7`, `P8`, & `B_simple` with Decoupled `coinc_fine_max=24.0`.

When to Use This Script:
- Audit harvested Wave 106 `.pt` checkpoints (`a2_s2` with `coinc_fine_max=24.0` or `s2_coinc`) on
  local `RTX 5060 Ti` (`SM120` Triton-safe, `0` forbidden ops) or CPU for `P7`, `P8`, and `B_simple`.

Why It Was Built & Provenance (`Wave 106` / `EXPERIMENT_PLAN_126.md` / Milestone `H5` / Rule 6):
- Subclasses Wave 105's audited `Wave105TorchReadout` to support Wave 106's decoupled
  `coinc_fine_max = 24.0` while reusing Wave 105's `P8` and `B_simple` audit engines without
  modifying Waves 95-105 or frozen legacy files.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
from typing import Any

import torch
from torch import Tensor

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qdlblocks.benchmarks.qubit_ensemble_eval import DEFAULT_FINEWEB_VAL_PATH  # noqa: E402
from qdlblocks.benchmarks.speedrun_harness import _TrainingShardReadSpy  # noqa: E402
from qdlblocks.kernels.tpu_pallas_born_attn import TpuBornAttnConfig  # noqa: E402
from qdlblocks.layers.wave102_unbounded_factored_readout import (  # noqa: E402
    WAVE102_SINGLE_FOCK_SCALE,
    FactoredReadoutConfig,
    homodyne_rescaled_intens_and_nll,
)
from qdlblocks.models.wave102_xla_and_looped_quantum_gpt import (  # noqa: E402
    Wave102ModelConfig,
    Wave102XLAAndLoopedQuantumGPT,
)
from qdlblocks_jax.wave103_pallas_quantum_gpt import WAVE103_HOMODYNE_NEG_CUTOFF  # noqa: E402
from qdlblocks_jax.wave105_a2s2_and_capped_beta import (  # noqa: E402
    WAVE105_A2_CLUSTER_CAP,
    WAVE105_A2_HEAD_VOCAB,
    WAVE105_A2_NUM_CLUSTERS,
    WAVE105_A2_TAIL_DIM,
)
from qdlblocks_jax.wave106_muon_lr_and_a2s2 import (  # noqa: E402
    WAVE106_A2_COINC_FINE_MAX,
    WAVE106_BETA_MAX,
    WAVE106_S2_COINC_ROOT_MAX,
)
from scripts.audit_wave105_local import (  # noqa: E402
    WAVE105_AUDIT_DEFAULT_BATCH,
    WAVE105_AUDIT_DEFAULT_CHUNK,
    WAVE105_AUDIT_DEFAULT_SEQ,
    Wave105EvalReadoutSpec,
    Wave105TorchReadout,
    run_wave105_bsimple_audit,
    run_wave105_p8_audit,
)
from scripts.eval_downstream_ar import (  # noqa: E402
    DownstreamEvalConfig,
    TokenBatchEvalSpec,
    evaluate_induction_and_mqar,
    evaluate_rare_rep_and_zipf_deciles,
)
from scripts.eval_wave102_test_time_and_downstream import should_disable_triton  # noqa: E402
from scripts.eval_wave103_downstream_and_ttt import (  # noqa: E402
    WAVE103_DEFAULT_MAX_RARE_TOKENS,
    Wave103TorchModel,
)
from scripts.wave103_critical_batch_probe import (  # noqa: E402
    W103_PROBE_MICRO_BATCH,
    W103_PROBE_NUM_MICROBATCHES,
    W103_PROBE_SEQ_LEN,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# Synchronized with EXPERIMENT_PLAN_126.md Section 3
# ==============================================================================
WAVE106_AUDIT_DEFAULT_CHUNK: int = WAVE105_AUDIT_DEFAULT_CHUNK
WAVE106_AUDIT_DEFAULT_SEQ: int = WAVE105_AUDIT_DEFAULT_SEQ
WAVE106_AUDIT_DEFAULT_BATCH: int = WAVE105_AUDIT_DEFAULT_BATCH
WAVE106_AUDIT_COINC_FINE_MAX: float = WAVE106_A2_COINC_FINE_MAX


class Wave106TorchReadout(Wave105TorchReadout):
    """PyTorch bridge readout for Wave 106 adding decoupled `coinc_fine_max` (`0` forbidden ops)."""

    def __init__(
        self, spec: Wave105EvalReadoutSpec, coinc_fine_max: float = WAVE106_AUDIT_COINC_FINE_MAX, bf16: bool = True
    ) -> None:
        super().__init__(spec, bf16=bf16)
        self.coinc_fine_max = float(coinc_fine_max)

    def compute_gamma(self, raw_p: Tensor) -> Tensor:
        is_fine = (self.readout_mode == "a2_s2") and (raw_p is getattr(self, "coinc_fine_raw", None))
        cap = float(self.coinc_fine_max if is_fine else self.cfg.coinc_max)
        g = raw_p.float()
        return cap * ((g * g) / (1.0 + g * g))

    def _homodyne_s2(
        self, r_raw: Tensor, gamma: Tensor, w_pos: Tensor, ctrl: tuple[Tensor, Tensor], yc: Tensor, col_valid: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        s_c, d_c = ctrl
        r_eff = r_raw + gamma * (r_raw * r_raw * r_raw)
        u = 1.0 + WAVE102_SINGLE_FOCK_SCALE * (s_c.unsqueeze(1) * r_eff - d_c.unsqueeze(1))
        up = torch.where(
            u >= WAVE103_HOMODYNE_NEG_CUTOFF, 0.5 * (u + torch.sqrt(u.square() + self.ramp_eps)), u.new_zeros(())
        )
        return homodyne_rescaled_intens_and_nll(up, w_pos, yc, self.born_floor, col_valid=col_valid)


def load_wave106_torch_checkpoint(
    ckpt_path: Path | str, device: torch.device, no_triton: bool = True, checkpoint_blocks: bool = False
) -> tuple[Wave103TorchModel, str, dict[str, Any]]:
    """Polymorphically load a Wave 106 `.pt` (`a2_s2` or `s2_coinc`) into PyTorch (`4` args <= 8)."""
    blob = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg_dict = dict(blob.get("cfg", {}))
    sd = dict(blob["model"] if ("model" in blob and blob["model"] is not None) else blob["state_dict"])
    ro_raw = dict(cfg_dict.get("readout_cfg", {}))
    attn_raw = dict(cfg_dict.get("attn_cfg", {}))
    d_c, n_heads = int(cfg_dict.get("d_c", 1024)), int(cfg_dict.get("n_heads", 16))
    bf16 = bool(cfg_dict.get("bfloat16_weights", True)) and (device.type == "cuda")
    disable_triton = should_disable_triton(device, no_triton=no_triton)

    ro_spec = Wave105EvalReadoutSpec(
        readout_mode=str(ro_raw.get("readout_mode", "a2_s2")),
        d_model_ri=int(ro_raw.get("d_model_ri", 2 * d_c)),
        vocab_size=int(ro_raw.get("vocab_size", 50_257)),
        vocab_pad=int(ro_raw.get("vocab_pad", 50_304)),
        chunk_tokens=min(WAVE106_AUDIT_DEFAULT_CHUNK, int(ro_raw.get("chunk_tokens", WAVE106_AUDIT_DEFAULT_CHUNK))),
        head_vocab=int(ro_raw.get("head_vocab", WAVE105_A2_HEAD_VOCAB)),
        num_clusters=int(ro_raw.get("num_clusters", WAVE105_A2_NUM_CLUSTERS)),
        cluster_cap=int(ro_raw.get("cluster_cap", WAVE105_A2_CLUSTER_CAP)),
        tail_dim=int(ro_raw.get("tail_dim", WAVE105_A2_TAIL_DIM)),
        coinc_max=float(ro_raw.get("coinc_max", WAVE106_S2_COINC_ROOT_MAX)),
        beta_max=float(ro_raw.get("beta_max", WAVE106_BETA_MAX)),
        beta_floor_ratio=float(ro_raw.get("beta_floor_ratio", 0.125)),
        beta_slope=float(ro_raw.get("beta_slope", 0.50)),
    )
    default_fine_max = (
        WAVE106_AUDIT_COINC_FINE_MAX if str(blob.get("arch", "")).startswith("wave106") else ro_spec.coinc_max
    )
    coinc_fine_max = float(ro_raw.get("coinc_fine_max", default_fine_max))

    n_layers = int(cfg_dict.get("num_layers", 12))
    topo = "unlooped_12l" if n_layers == 12 else "unlooped_8l"
    w102_cfg = Wave102ModelConfig(
        d_c=d_c,
        n_heads=n_heads,
        topology_mode=topo,
        mlp_mode="dense_4x",
        attn_cfg=TpuBornAttnConfig(window_size=int(attn_raw.get("window_size", 256)), use_pallas=False),
        readout_cfg=FactoredReadoutConfig(
            d_model_ri=ro_spec.d_model_ri,
            proj_dim=0,
            vocab_size=ro_spec.vocab_size,
            vocab_pad=ro_spec.vocab_pad,
            chunk_tokens=ro_spec.chunk_tokens,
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
    ro = Wave106TorchReadout(ro_spec, coinc_fine_max=coinc_fine_max, bf16=bf16)
    ro.load_state_dict({k[len("readout."):]: v for k, v in sd.items() if k.startswith("readout.")}, strict=True)
    model = Wave103TorchModel(inner, ro, cfg_dict).to(device).eval()  # type: ignore[arg-type]
    return model, f"wave106_{ro_spec.readout_mode}", {"cfg": cfg_dict, "meta": blob.get("meta", {}), "disable_triton": disable_triton}


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 106 Local GPU Auditor (`P7`, `P8`, `B_simple`).")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--label", type=str, default="w106_audit")
    p.add_argument("--val-path", type=Path, default=DEFAULT_FINEWEB_VAL_PATH)
    p.add_argument("--seq-len", type=int, default=WAVE106_AUDIT_DEFAULT_SEQ)
    p.add_argument("--batch-size", type=int, default=WAVE106_AUDIT_DEFAULT_BATCH)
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
    model, arch, _ = load_wave106_torch_checkpoint(
        args.ckpt, device=device, no_triton=True, checkpoint_blocks=bool(device.type == "cuda" and args.run_bsimple)
    )
    ro: Wave106TorchReadout = model.readout  # type: ignore[assignment]
    out: dict[str, Any] = {
        "label": str(args.label),
        "ckpt": str(args.ckpt),
        "arch": arch,
        "device": str(device),
        "beta_eff": round(float(ro.compute_beta_eff().item()), 4),
        "gamma_coinc": round(float(ro.compute_gamma(ro.coinc_raw).item()), 4),
        "coinc_max": float(ro.cfg.coinc_max),
        "coinc_fine_max": float(ro.coinc_fine_max),
    }
    if ro.readout_mode == "a2_s2":
        out["gamma_fine"] = round(float(ro.compute_gamma(ro.coinc_fine_raw).item()), 4)

    if args.run_p7:
        with _TrainingShardReadSpy() as spy:
            d_cfg = DownstreamEvalConfig(
                max_examples=128, seq_len=int(args.seq_len), batch_size=int(args.batch_size), eval_vocab_chunk=WAVE106_AUDIT_DEFAULT_CHUNK
            )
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
            out["p7_downstream"] = {
                "induction_and_mqar": ind_m,
                "rare_rep_and_zipf": zipf_m,
                "training_shard_read_violations": spy.violations,
            }
        print(
            f"[W106 P7] {args.label} | Ind@128={ind_m['induction'][0]['query_top1_acc']*100:.2f}% | "
            f"MQAR-32={ind_m['mqar'][-1]['query_top1_acc']*100:.2f}% | D7-9={zipf_m['zipf_deciles']['rare_d7_d9_ce']:.4f}",
            flush=True,
        )

    if args.run_p8:
        out["p8_quantization"] = run_wave105_p8_audit(model, device, int(args.seq_len))
        print(f"[W106 P8] {args.label} | {out['p8_quantization']}", flush=True)

    if args.run_bsimple:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        out["b_simple_audit"] = run_wave105_bsimple_audit(
            model, device, int(args.bsimple_microbatches), int(args.bsimple_micro_batch), W103_PROBE_SEQ_LEN, str(args.bsimple_source)
        )
        bs = out["b_simple_audit"]
        print(
            f"[W106 B_simple] {args.label} | all={bs['b_simple']['all']['b_simple_tokens']} "
            f"ph={bs['b_simple']['phase_tables']['b_simple_tokens']} tr={bs['b_simple']['trunk_muon']['b_simple_tokens']} "
            f"ro={bs['b_simple']['readout_head']['b_simple_tokens']} ph/ro={bs['phase_to_readout_ratio']}x",
            flush=True,
        )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[W106 AUDIT DONE] Saved -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
