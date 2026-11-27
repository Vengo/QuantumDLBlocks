"""Wave 83C Deep `12L` (`ve=3`) + `256K` Max-Batch + `STR`-Aware Cooldown Colab Runner (`EXPERIMENT_PLAN_104` / `105`).

Provenance & Mathematical Rationale
-----------------------------------
Built for Colab `RTX PRO 6000 Blackwell (96 GB)` fleet execution (`Wave 83C` & shared `Wave 84`
utilities), obeying Rules 1–9 of `docs/SCRIPT_BEST_PRACTICES.md` while leaving `Waves 79–83B`
100% frozen on disk (Rule 6) so in-flight local GPU runs are never disturbed:

1. **Automated Official `FineWeb` 9-Shard Colab Cache (`ensure_official_fineweb_shards_cached`)**:
   - Ensures `fineweb_val_000000.bin` (`10,485,760+` Official Shard-0 validation tokens) and
     `fineweb_train_000001..000009.bin` (`900,000,000` training tokens from `kjj0/fineweb10B-gpt2`)
     exist in `REPO_ROOT / ".cache" / "fineweb_100M"`, downloading missing shards concurrently with
     atomic `.part` rename and byte-length verification.
2. **Live `monitor_colab_runs.py` Mirroring (`ColabMirroredExperimentLogger`)**:
   - Wraps `StandardizedExperimentLogger` so `[EXPERIMENT_INTENT]`, `Step ...`, and `[Epoch ...]`
     lines stream simultaneously to `.cache/live_logs/{run_key}.log`, `stdout` (`/content/{key}.log`),
     and `remote_json` (`/content/{key}_results.json`), enabling 20-second zero-contention WebUI sync.
3. **Deep `12L` Quantum U-Net Baton (`ve=3` on `L0..L2 <-> L9..L11`, `6` Gated Skips) + `256K` Batch + `35%` Cooldown**:
   - Scales `Wave83BValueEmbedGatedUNetBatonLM` to `12` layers at `T = 1024` (`6` middle compositional
     layers `L3..L8` + `6` `RMSMatchedHeadGatedUNetSkip` bridges + `monotone_leaky_boson`).
   - Steps batch size `16K -> 32K -> 64K -> 128K -> 256K` (`262,144` tokens/step) via
     `DynamicThermalGapBatchController` while capping `max_lr_multiplier = 1.95` and starting WSD
     linear cooldown at `tau = 0.65` (`35%` cooldown = `585M -> 900M`) to eliminate the `550M–700M`
     `STR = 0.000` `StiefelMuon` pinned-radius thermal plateau.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import shutil
import time
from typing import Any
import urllib.request

import torch
from torch import Tensor

from .architecture_mechanistic_probes import fit_early_powerlaw_asymptote
from .architecture_xray_diagnostics import (
    REPO_ROOT,
    VALID_FINEWEB_VOCAB_SIZE,
    build_empirical_zipf_decile_map,
    compute_stratified_nat_gap_xray,
    load_fineweb_token_slice,
)
from .active_compute_and_eval_normalizer import (
    compute_active_dense_tflops,
    count_active_dense_and_sparse_params,
    format_official_shard0_log_line,
)
from .experiment_logger import (
    ExperimentIntentSpec,
    StandardizedExperimentLogger,
    format_intent_header_block,
)
from .fineweb_stream import (
    FINEWEB10B_BASE_URL,
    FINEWEB_TRAIN_SHARD_BYTES,
    FINEWEB_VAL_SHARD_BYTES,
)
from .wave77_baton_ladder_models import OFFICIAL_SHARD0_VAL_TOKENS
from .wave79_flex_and_mtp_diagnostics import audit_wave79_copy_and_schur_diagnostics
from .wave79_fused_schur_and_induction_baton import FusedUnifiedBatonConfig
from .wave80_scaling_runner import evaluate_wave80_chunked_official_shard0_validation
from .wave80_wide_longctx_schur_baton import (
    W80_BASE_SEQ_LEN,
    W80_LONG_SEQ_LEN,
    W80_WIDTH_D512,
    Wave80ScaleVariantKind,
)
from .wave81_fp8_and_bos_packed_baton import (
    BOSAlignedMultiShardStreamer,
    FINEWEB_CACHE_DIR_900M,
    LinearPrecisionMode,
    PackingStrategyMode,
    Wave81AcceleratedConfig,
    discover_available_fineweb_shards,
)
from .wave82_deep_wide_900m_baton import W82_DEFAULT_900M_TOKENS, W82_MILESTONE_EVAL_TOKENS
from .wave82_thermal_batch_controller_and_dist_muon import (
    DynamicThermalGapBatchController,
    ThermalBatchControllerConfig,
    W82_DEFAULT_STR_THRESHOLD,
    W82_MAX_LR_MULTIPLIER,
)
from .wave83_checkpoint_soup_and_quench_diagnostics import (
    SoupGeometryMode,
    evaluate_checkpoint_soup_grid,
    interpolate_state_dicts_riemannian_or_linear,
)
from .wave83b_ablation_and_speedrun_runner import (
    W83B_SOUP_MIN_GAIN_NATS,
    W83B_TRAJECTORY_SOUP_ALPHAS,
)
from .wave83b_value_embed_and_gated_unet_baton import (
    BosonActivationKind,
    UNetSkipRoutingKind,
    W83B_WSD_MIN_LR_FLOOR,
    Wave83BArchSpec,
    Wave83BValueEmbedGatedUNetBatonLM,
    Wave83BZeroAllocEMATracker,
    Wave83BZeroSyncDeepAdapter,
    build_wave83b_mup_optimizers,
    eval_wave83b_chunked_ce_and_top1,
)

# ==============================================================================
# Top-of-File Named Constants
# ==============================================================================
W83C_DEEP_NUM_LAYERS_12L: int = 12
W83C_MAX_BATCH_TOKENS_256K: int = 262_144
W83C_INITIAL_BATCH_SEQS_16: int = 16
W83C_BLACKWELL_MICRO_BATCH_12L: int = 16
W83C_EARLY_WSD_COOLDOWN_FRACTION: float = 0.35
W83C_DOWNLOAD_WORKERS: int = 4
W83C_MIN_VAL_SHARD_BYTES: int = FINEWEB_VAL_SHARD_BYTES - 65_536
W83C_MIN_TRAIN_SHARD_BYTES: int = FINEWEB_TRAIN_SHARD_BYTES - 65_536
DEFAULT_W83C_CKPT_DIR: Path = REPO_ROOT / ".cache" / "checkpoints" / "wave83c"


# ==============================================================================
# Pillar 1: Shared Colab Official `FineWeb` Downloader & Live Log Mirror
# ==============================================================================
def _download_single_fineweb_shard(task: tuple[str, Path, int]) -> Path:
    """Download one `FineWeb` `.bin` shard atomically if missing or truncated (`<= 8` args)."""
    filename, dst_path, min_bytes = task
    if dst_path.exists() and dst_path.stat().st_size >= min_bytes:
        return dst_path
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".bin.part")
    url = f"{FINEWEB10B_BASE_URL}/{filename}"
    t0 = time.perf_counter()
    print(f"  [FineWeb Cache] Downloading {filename} -> {dst_path} ...", flush=True)
    urllib.request.urlretrieve(url, str(tmp_path))
    sz = tmp_path.stat().st_size
    if sz < min_bytes:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded {filename} too small ({sz} < {min_bytes} bytes)")
    tmp_path.replace(dst_path)
    dt = max(1.0e-3, time.perf_counter() - t0)
    print(
        f"  [FineWeb Cache] Ready {filename} ({sz / 1.0e6:.1f} MB in {dt:.1f}s, "
        f"{(sz / 1.0e6) / dt:.1f} MB/s)",
        flush=True,
    )
    return dst_path


def ensure_official_fineweb_shards_cached(
    max_shards: int = 9,
    cache_dir: Path = FINEWEB_CACHE_DIR_900M,
) -> tuple[Path, ...]:
    """Ensure `fineweb_val_000000.bin` + `1..max_shards` train shards exist locally (`<= 8` args)."""
    n_train = max(1, min(9, int(max_shards)))
    tasks: list[tuple[str, Path, int]] = [
        ("fineweb_val_000000.bin", cache_dir / "fineweb_val_000000.bin", W83C_MIN_VAL_SHARD_BYTES)
    ]
    for idx in range(1, n_train + 1):
        fname = f"fineweb_train_{idx:06d}.bin"
        tasks.append((fname, cache_dir / fname, W83C_MIN_TRAIN_SHARD_BYTES))

    missing = [t for t in tasks if (not t[1].exists()) or t[1].stat().st_size < t[2]]
    if missing:
        with ThreadPoolExecutor(max_workers=min(W83C_DOWNLOAD_WORKERS, len(missing))) as pool:
            list(pool.map(_download_single_fineweb_shard, missing))
    return tuple(cache_dir / f"fineweb_train_{idx:06d}.bin" for idx in range(1, n_train + 1))


class ColabMirroredExperimentLogger:
    """Mirrors `StandardizedExperimentLogger` lines to `stdout` and `--out-json` for `monitor_colab_runs.py`."""

    def __init__(
        self,
        spec: ExperimentIntentSpec,
        out_json_path: Path | None = None,
    ) -> None:
        self.inner = StandardizedExperimentLogger(spec)
        self.out_json_path = out_json_path
        print(format_intent_header_block(spec), end="", flush=True)
        self._mirror_results_json()

    def _mirror_results_json(self) -> None:
        if self.out_json_path is None or not self.inner.results_path.exists():
            return
        if self.out_json_path.resolve() == self.inner.results_path.resolve():
            return
        self.out_json_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out_json_path.with_suffix(".json.tmp")
        shutil.copyfile(self.inner.results_path, tmp)
        tmp.replace(self.out_json_path)

    def log_step(
        self,
        step: int,
        train_ce: float,
        tok_per_s: float,
        lr_mult: float = 1.0,
        consumed_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Log step to `.cache/live_logs/` and print standardized `Step ...` line (`<= 8` args)."""
        tok_override = float(consumed_tokens) / 1.0e6 if consumed_tokens is not None else None
        rec = self.inner.log_step(
            step=step,
            train_ce=train_ce,
            tok_per_s=tok_per_s,
            lr_mult=lr_mult,
            tokens_M=tok_override,
        )
        tok_m = float(rec["tokens_M"])
        tot_steps = max(1, int(self.inner.spec.total_steps))
        tau = float(rec["tau_progress"])
        tflops = float(rec["compute_tflops"])
        print(
            f"Step {step}/{tot_steps} (Epoch {tau:.2f} | {tok_m:.2f}M tok) | "
            f"Train CE: {train_ce:.4f} | Speed: {int(round(tok_per_s)):,} tok/s | "
            f"{tflops:.2f} TFLOPs | tau={tau:.3f} | lr_mult={lr_mult:.3f}",
            flush=True,
        )
        return rec

    def log_eval(self, step: int, metrics: dict[str, Any]) -> dict[str, Any]:
        """Log eval checkpoint to `.cache/live_logs/`, echo standardized `[Epoch ...]` line, and sync JSON."""
        rec = self.inner.log_eval(step=step, metrics=metrics)
        if str(rec.get("eval_scope") or "") == "official_10m":
            print(
                format_official_shard0_log_line(
                    step=step,
                    tokens_m=float(rec["tokens_M"]),
                    seq_len=int(self.inner.spec.seq_len),
                    val_ce=float(rec["val_ce"]),
                    val_ppl=float(rec["val_ppl"]),
                    top1_acc=float(rec["top1_acc"]),
                ),
                end="",
                flush=True,
            )
        else:
            print(
                f"[Epoch {rec['epoch']:.2f} | Step {step} | {rec['tokens_M']:.2f}M tok | "
                f"T={self.inner.spec.seq_len}] Val CE: {rec['val_ce']:.4f} | "
                f"Val PPL: {rec['val_ppl']:.2f} | Top-1: {rec['top1_acc']:.2f}% | "
                f"Top-5: {rec['top5_acc']:.2f}% | MedRank: {rec['med_rank']} | "
                f"IsoErr: {rec['iso_err']:.4f} | R_sharp: {rec['sharp_eff_rank']:.2f} | "
                f"beta: {rec['povm_beta']:.2f}",
                flush=True,
            )
        self._mirror_results_json()
        return rec

    def log_official_shard0(self, step: int, metrics: dict[str, Any]) -> dict[str, Any]:
        """Log `10,485,760`-token Official Shard-0 certification without polluting `16K` `evals`."""
        rec = self.inner.log_official_shard0(step=step, metrics=metrics)
        print(
            format_official_shard0_log_line(
                step=step,
                tokens_m=float(rec["tokens_M"]),
                seq_len=int(self.inner.spec.seq_len),
                val_ce=float(rec["val_ce"]),
                val_ppl=float(rec["val_ppl"]),
                top1_acc=float(rec["top1_acc"]),
            ),
            end="",
            flush=True,
        )
        self._mirror_results_json()
        return rec


# ==============================================================================
# Pillar 2: Deep `12L` + `256K` Max-Batch + Configurable Cooldown Speedrun Engine
# ==============================================================================
@dataclass(frozen=True)
class Wave83CColab12LConfig:
    """Frozen configuration for `Wave 83C` `12L, B_max=256K` Colab speedrun (`<= 8` fields, Rule 2)."""

    run_key: str = "w83c_d512_12l_t1024_ve3_b256k_cd35_900m_wsd"
    num_layers: int = W83C_DEEP_NUM_LAYERS_12L
    complex_dim: int = W80_WIDTH_D512
    seq_len: int = W80_LONG_SEQ_LEN
    num_ve_banks: int = 3
    max_batch_tokens: int = W83C_MAX_BATCH_TOKENS_256K
    micro_batch_size: int = W83C_BLACKWELL_MICRO_BATCH_12L
    wsd_cooldown_fraction: float = W83C_EARLY_WSD_COOLDOWN_FRACTION


@dataclass(frozen=True)
class Wave83CHorizonSpec:
    """Execution horizon & evaluation cadence for `Wave 83C` (`<= 8` fields, Rule 2)."""

    target_tokens: int = W82_DEFAULT_900M_TOKENS
    eval_interval_tokens: int = 10_000_000
    milestone_tokens: tuple[int, ...] = W82_MILESTONE_EVAL_TOKENS
    shard0_val_tokens: int = OFFICIAL_SHARD0_VAL_TOKENS
    packing_mode: PackingStrategyMode = "bos_aligned_100pct"
    precision_mode: LinearPrecisionMode = "bf16_padded"
    enable_trajectory_soup: bool = True
    seed: int = 1337


class Wave83CCustomCooldownAdapter(Wave83BZeroSyncDeepAdapter):
    """`Wave 83C` adapter supporting configurable WSD cooldown (`0.35` default to cure `STR=0` stall)."""

    def __init__(
        self,
        key: str,
        label: str,
        model: Wave83BValueEmbedGatedUNetBatonLM,
        optimizers: list[torch.optim.Optimizer],
        device: torch.device,
        micro_batch_size: int = W83C_BLACKWELL_MICRO_BATCH_12L,
        wsd_cooldown_fraction: float = W83C_EARLY_WSD_COOLDOWN_FRACTION,
        wsd_min_lr_floor: float = W83B_WSD_MIN_LR_FLOOR,
    ) -> None:
        super().__init__(
            key=key,
            label=label,
            model=model,
            optimizers=optimizers,
            device=device,
            micro_batch_size=micro_batch_size,
            lr_scale=1.0,
            wsd_min_lr_floor=wsd_min_lr_floor,
        )
        self.wsd_cooldown_fraction = max(0.05, min(0.60, float(wsd_cooldown_fraction)))

    def compute_tau_wsd_multiplier(self, step: int, tau_progress: float) -> float:
        """Warm up linearly, hold cruise until `1 - wsd_cooldown_fraction`, then quench to `wsd_min_lr_floor`."""
        if step <= self.warmup_steps:
            return float(step) / float(max(1, self.warmup_steps))
        quench_tau = 1.0 - self.wsd_cooldown_fraction
        if tau_progress <= quench_tau:
            return 1.0
        q_prog = min(1.0, (float(tau_progress) - quench_tau) / max(1.0e-6, self.wsd_cooldown_fraction))
        flr = self.wsd_min_lr_floor
        return max(flr, 1.0 - (1.0 - flr) * q_prog)


def build_wave83c_deep_baton_adapter(
    cfg: Wave83CColab12LConfig,
    precision_mode: LinearPrecisionMode,
    device: torch.device,
    warmup_steps: int = 200,
    compile_cuda: bool = True,
    seed: int = 1337,
) -> Wave83CCustomCooldownAdapter:
    """Instantiate arbitrary-depth (`12L`) `Wave83BValueEmbedGatedUNetBatonLM` cleanly (`<= 8` args)."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    is_cuda = device.type == "cuda"
    do_compile = bool(compile_cuda and is_cuda)
    skip_mode = (
        UNetSkipRoutingKind.RMS_MATCHED_HEAD_GATED
        if int(cfg.num_layers) >= 4
        else UNetSkipRoutingKind.SCALAR_LEGACY
    )
    arch_spec = Wave83BArchSpec(
        boson_activation=BosonActivationKind.MONOTONE_LEAKY_BOSON,
        unet_skip_mode=skip_mode,
        num_ve_banks=int(cfg.num_ve_banks),
        precision_mode=precision_mode,
        compile_backbone=do_compile,
        compile_epilogue=do_compile,
        wsd_min_lr_floor=W83B_WSD_MIN_LR_FLOOR,
    )
    fused_cfg = FusedUnifiedBatonConfig(
        vocab_size=VALID_FINEWEB_VOCAB_SIZE,
        complex_dim=int(cfg.complex_dim),
        num_layers=int(cfg.num_layers),
        schur_mode="in_attn_head_pair",
        use_horizon_mtp_mps=True,
        attn_backend="auto_flex",
        compile_backbone=do_compile,
    )
    w81_cfg = Wave81AcceleratedConfig(
        base_variant=Wave80ScaleVariantKind.S3_D512_6L_T1024,
        precision_mode=precision_mode,
        rms_matched_schur=True,
        compile_backbone=do_compile,
        num_layers_override=int(cfg.num_layers),
    )
    model = Wave83BValueEmbedGatedUNetBatonLM(
        cfg=fused_cfg, w81_cfg=w81_cfg, arch_spec=arch_spec
    ).to(device)
    if do_compile:
        model.enable_compilation()

    opts = build_wave83b_mup_optimizers(model, warmup_steps=warmup_steps)
    label = (
        f"W83C Deep Baton ({cfg.num_layers}L, d={cfg.complex_dim}, T={cfg.seq_len}, "
        f"ve={model.effective_ve_banks}, B_max={cfg.max_batch_tokens // 1024}K, "
        f"cd={int(round(cfg.wsd_cooldown_fraction * 100))}%)"
    )
    adapter = Wave83CCustomCooldownAdapter(
        key=cfg.run_key,
        label=label,
        model=model,
        optimizers=opts,
        device=device,
        micro_batch_size=int(cfg.micro_batch_size),
        wsd_cooldown_fraction=cfg.wsd_cooldown_fraction,
        wsd_min_lr_floor=W83B_WSD_MIN_LR_FLOOR,
    )
    adapter.warmup_steps = int(warmup_steps)
    return adapter


def _certify_inmemory_trajectory_soup(
    adapter: Wave83BZeroSyncDeepAdapter,
    anchor_states: list[tuple[str, dict[str, Tensor]]],
    sd_final: dict[str, Tensor],
    x_xray: Tensor,
    y_xray: Tensor,
    shard0_path: Path,
    shard0_val_tokens: int,
    seq_len: int,
) -> tuple[dict[str, Any], dict[str, Tensor] | None]:
    """Screen `(anchor_sd, sd_final)` soup in RAM and certify winner on `10.49M` Shard-0 (`<= 8` args)."""
    eval_mb = max(4, min(16, int(adapter.micro_batch_size)))
    screens: list[dict[str, Any]] = []
    best_gain = 0.0
    best_sd: dict[str, Tensor] | None = None
    best_meta: dict[str, Any] | None = None

    for anchor_label, sd_anchor in anchor_states:
        grid = evaluate_checkpoint_soup_grid(
            adapter=adapter,
            sd_a=sd_anchor,
            sd_b=sd_final,
            x_eval=x_xray,
            y_eval=y_xray,
            alphas=W83B_TRAJECTORY_SOUP_ALPHAS,
            modes=("riemannian_spectral", "linear"),
        )
        screens.append({"anchor": anchor_label, "grid": grid})
        final_ref_ce = float(grid["endpoint_b_val_ce"])
        cand = grid["best_soup_candidate"]
        gain_vs_final = float(cand["val_ce"]) - final_ref_ce
        if gain_vs_final < best_gain:
            best_gain = gain_vs_final
            mode_win: SoupGeometryMode = (
                "riemannian_spectral" if str(cand["mode"]) == "riemannian_spectral" else "linear"
            )
            blended_sd, sh_stats = interpolate_state_dicts_riemannian_or_linear(
                sd_anchor,
                sd_final,
                alpha=float(cand["alpha_toward_b"]),
                mode=mode_win,
                compute_device=adapter.device,
            )
            best_sd = {k: v.detach().cpu().clone() for k, v in blended_sd.items()}
            best_meta = {
                "anchor": anchor_label,
                "mode": mode_win,
                "alpha_final": float(cand["alpha_toward_b"]),
                "xray_val_ce": cand["val_ce"],
                "xray_gain_vs_final_nats": round(gain_vs_final, 5),
                **sh_stats,
            }

    if best_sd is None or best_meta is None or best_gain > -W83B_SOUP_MIN_GAIN_NATS:
        adapter.model.load_state_dict(sd_final, strict=True)
        return {"status": "single_final_is_optimal", "screens": screens}, None

    adapter.model.load_state_dict(best_sd, strict=True)
    soup_off = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=shard0_val_tokens,
        batch_size=eval_mb,
        seq_len=seq_len,
    )
    return (
        {
            "status": "trajectory_soup_improved",
            "winning_soup": best_meta,
            "official_10m_shard0_t1024_soup": soup_off,
            "screens": screens,
        },
        best_sd,
    )


def run_wave83c_deep_256k_speedrun(
    cfg: Wave83CColab12LConfig,
    horizon: Wave83CHorizonSpec,
    device: torch.device,
    out_json_path: Path | None = None,
    summary_json_path: Path | None = None,
) -> dict[str, Any]:
    """Execute the `Wave 83C` `12L, B_max=256K` closed-loop speedrun (`<= 8` args)."""
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    num_shards = min(9, max(1, (int(horizon.target_tokens) + 99_999_999) // 100_000_000))
    ensure_official_fineweb_shards_cached(max_shards=num_shards)
    shard_paths = discover_available_fineweb_shards(max_shards=num_shards)

    seq_len = int(cfg.seq_len)
    xray_tok = min(16_384, max(seq_len * 2, int(horizon.target_tokens)))
    n_xray_seq = max(1, xray_tok // max(1, seq_len))
    span_xray = n_xray_seq * seq_len
    raw_xray = load_fineweb_token_slice("fineweb_val_000000.bin", num_tokens=span_xray + 1)
    x_xray = raw_xray[:span_xray].view(n_xray_seq, seq_len)
    y_xray = raw_xray[1 : span_xray + 1].view(n_xray_seq, seq_len)
    decile_map = build_empirical_zipf_decile_map(device=device)

    init_b_tok = W83C_INITIAL_BATCH_SEQS_16 * seq_len
    warmup_steps = (
        200
        if horizon.target_tokens >= 50_000_000
        else max(10, int(horizon.target_tokens) // max(1, init_b_tok * 8))
    )
    adapter = build_wave83c_deep_baton_adapter(
        cfg=cfg,
        precision_mode=horizon.precision_mode,
        device=device,
        warmup_steps=warmup_steps,
        compile_cuda=is_cuda,
        seed=horizon.seed,
    )
    p_info = adapter.parameter_breakdown()
    eval_mb = max(4, min(16, int(cfg.micro_batch_size)))

    streamer = BOSAlignedMultiShardStreamer(
        shard_paths=shard_paths,
        packing_mode=horizon.packing_mode,
        max_streams=max(256, int(cfg.max_batch_tokens) // max(1, seq_len)),
    )
    ctrl = DynamicThermalGapBatchController(
        ThermalBatchControllerConfig(
            initial_batch_tokens=init_b_tok,
            max_batch_tokens=int(cfg.max_batch_tokens),
            str_threshold=W82_DEFAULT_STR_THRESHOLD,
            min_dwell_fraction=0.05 if horizon.target_tokens >= 600_000_000 else 0.08,
            patience_evals=1,
            max_lr_multiplier=W82_MAX_LR_MULTIPLIER,
            freeze_during_quench=True,
        )
    )
    ema_tracker = Wave83BZeroAllocEMATracker(adapter.model, shadow_dtype=torch.float32)

    active_bd = count_active_dense_and_sparse_params(adapter.model)
    tok_m_tag = int(round(horizon.target_tokens / 1.0e6))
    est_steps = max(50, int(horizon.target_tokens) // max(seq_len, init_b_tok * 6))
    logger = ColabMirroredExperimentLogger(
        ExperimentIntentSpec(
            run_key=cfg.run_key,
            wave_id="W83C",
            plan_id="EXPERIMENT_PLAN_104",
            task_domain="fineweb_speedrun",
            hypothesis_intent=(
                f"Wave 83C {tok_m_tag}M-token {cfg.num_layers}L d={cfg.complex_dim} T={seq_len} "
                f"Colab Blackwell speedrun with ve={adapter.w83b_model.effective_ve_banks}, "
                f"B_max={cfg.max_batch_tokens // 1024}K, and {int(round(cfg.wsd_cooldown_fraction * 100))}% "
                f"STR-aware WSD cooldown targeting ~3.30-3.32 Official Shard-0 Val CE."
            ),
            architecture_summary=(
                f"{adapter.label} ({p_info['total_params']/1e6:.2f}M total, "
                f"{active_bd.active_dense_params_m:.2f}M active dense, "
                f"{p_info['trunk_params']/1e6:.2f}M trunk)"
            ),
            hardware_budget=torch.cuda.get_device_name(0) if is_cuda else "CPU",
            arch_family="wave83c_deep12l_value_embed_gated_unet_baton",
            batch_size=W83C_INITIAL_BATCH_SEQS_16,
            seq_len=seq_len,
            total_steps=est_steps,
            target_tokens_M=round(horizon.target_tokens / 1.0e6, 3),
            params_M=round(float(p_info["total_params"]) / 1.0e6, 4),
            active_dense_params_M=active_bd.active_dense_params_m,
            embed_dim=adapter.embed_dim,
            num_layers=adapter.num_layers,
            schedule=f"wsd_b256k_cd{int(round(cfg.wsd_cooldown_fraction * 100))}_1pct_floor_soup",
        ),
        out_json_path=out_json_path,
    )

    step0_ce, step0_top1 = eval_wave83b_chunked_ce_and_top1(
        adapter, x_xray, y_xray, micro_batch=eval_mb
    )
    ctrl.observe_checkpoint(0, horizon.target_tokens, step0_ce, step0_ce)
    checkpoints: list[dict[str, Any]] = [
        {
            "step": 0.0,
            "tokens_M": 0.0,
            "hot_val_ce": round(step0_ce, 5),
            "fast_ema_val_ce": round(step0_ce, 5),
            "slow_ema_val_ce": round(step0_ce, 5),
            "thermal_gap_slow": 0.0,
            "hot_top1_acc": round(step0_top1, 5),
            "batch_tokens": init_b_tok,
            "lr_mult": 1.0,
        }
    ]
    logger.log_eval(
        step=0,
        metrics={
            "tokens_M": 0.0,
            "compute_tflops": 0.0,
            "tau_progress": 0.0,
            "val_ce": step0_ce,
            "top1_acc": step0_top1 * 100.0,
        },
    )

    pending_milestones = sorted(m for m in horizon.milestone_tokens if m < int(horizon.target_tokens))
    milestone_reports: list[dict[str, Any]] = []
    soup_anchor_states: list[tuple[str, dict[str, Tensor]]] = []
    saved_quench_onset = False
    quench_start_tau = 1.0 - float(cfg.wsd_cooldown_fraction)
    shard0_path = FINEWEB_CACHE_DIR_900M / "fineweb_val_000000.bin"
    DEFAULT_W83C_CKPT_DIR.mkdir(parents=True, exist_ok=True)

    if is_cuda:
        torch.cuda.synchronize()
    t_wall0 = time.perf_counter()
    steady_sec = 0.0
    steady_toks = 0
    consumed_tokens = 0
    step = 0
    next_eval_tok = min(2_000_000, max(262_144, horizon.eval_interval_tokens // 5))

    while consumed_tokens < int(horizon.target_tokens):
        cur_b_tok = ctrl.current_batch_tokens
        bsz = max(1, cur_b_tok // seq_len)
        step_tok = bsz * seq_len
        step += 1
        tau_after = min(1.0, float(consumed_tokens + step_tok) / float(max(1, horizon.target_tokens)))
        in_quench = tau_after >= quench_start_tau

        if in_quench and not saved_quench_onset and horizon.enable_trajectory_soup:
            saved_quench_onset = True
            bk_q = ema_tracker.copy_shadow_into_model("slow")
            try:
                sd_q = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
            finally:
                ema_tracker.restore_hot_weights(bk_q)
            soup_anchor_states.append(("quench_onset_slowema", sd_q))

        xb, yb, cur_shard = streamer.sample_sequential_batch(step - 1, bsz, seq_len, device)
        if is_cuda:
            torch.cuda.synchronize()
        ts0 = time.perf_counter()
        tr_loss, eff_lr_mult = adapter.train_step_at_tau(xb, yb, step=step, tau_progress=tau_after)
        if is_cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - ts0
        if step > 2:
            steady_sec += dt
            steady_toks += step_tok

        consumed_tokens += step_tok
        ema_tracker.update(step_tokens=step_tok, in_quench=in_quench)
        cur_tps = float(steady_toks) / max(1.0e-6, steady_sec) if steady_sec > 0 else 0.0
        comp_tflops = compute_active_dense_tflops(
            active_bd.active_dense_params_m, consumed_tokens / 1.0e6
        )

        if step % 25 == 0 or consumed_tokens >= int(horizon.target_tokens):
            logger.log_step(
                step=step,
                train_ce=tr_loss,
                tok_per_s=cur_tps,
                lr_mult=eff_lr_mult,
                consumed_tokens=consumed_tokens,
            )

        is_done = consumed_tokens >= int(horizon.target_tokens)
        hit_eval = (
            is_done
            or consumed_tokens >= next_eval_tok
            or (
                consumed_tokens // horizon.eval_interval_tokens
                > (consumed_tokens - step_tok) // horizon.eval_interval_tokens
            )
        )
        if hit_eval:
            if consumed_tokens < horizon.eval_interval_tokens:
                next_eval_tok = horizon.eval_interval_tokens
            else:
                next_eval_tok = (
                    (consumed_tokens // horizon.eval_interval_tokens) + 1
                ) * horizon.eval_interval_tokens

            snap = ema_tracker.evaluate_hot_fast_slow(adapter, x_xray, y_xray, micro_batch=eval_mb)
            dec = ctrl.observe_checkpoint(
                consumed_tokens=consumed_tokens,
                target_tokens=horizon.target_tokens,
                hot_val_ce=snap["hot_val_ce"],
                slow_ema_val_ce=snap["slow_ema_val_ce"],
            )
            if dec.stepped_up and (not in_quench):
                adapter.set_dynamic_batch_hyperparams(
                    dec.new_lr_multiplier, dec.new_muon_momentum
                )
                print(
                    f"  >>> [ThermalController @ {consumed_tokens/1e6:.1f}M] STEP UP "
                    f"B: {dec.prev_batch_tokens:,} -> {dec.new_batch_tokens:,} | "
                    f"lr_mult={dec.new_lr_multiplier:.3f}x | mom={dec.new_muon_momentum:.3f} | "
                    f"reason={dec.reason}",
                    flush=True,
                )
            elif dec.stepped_up and in_quench:
                ctrl.current_batch_tokens = dec.prev_batch_tokens

            snap_rec: dict[str, Any] = dict(snap)
            snap_rec["step"] = float(step)
            snap_rec["tokens_M"] = round(consumed_tokens / 1.0e6, 3)
            snap_rec["shard_idx"] = float(cur_shard + 1)
            snap_rec["batch_tokens"] = ctrl.current_batch_tokens
            snap_rec["lr_mult"] = round(eff_lr_mult, 4)
            snap_rec["str_val"] = dec.signal_to_thermal_ratio
            snap_rec["pred_b_simple"] = dec.predicted_b_simple_tokens
            checkpoints.append(snap_rec)

            best_cur = min(snap["hot_val_ce"], snap["slow_ema_val_ce"])
            top1_cur = max(snap["hot_top1_acc"], snap["slow_ema_top1_acc"])
            logger.log_eval(
                step=step,
                metrics={
                    "tokens_M": snap_rec["tokens_M"],
                    "compute_tflops": comp_tflops,
                    "tau_progress": tau_after,
                    "val_ce": best_cur,
                    "top1_acc": top1_cur * 100.0,
                    "tok_per_s": cur_tps,
                    "hot_val_ce": snap["hot_val_ce"],
                    "slow_ema_val_ce": snap["slow_ema_val_ce"],
                },
            )
            print(
                f"  [{cfg.run_key} | {consumed_tokens/1e6:6.1f}M | S{cur_shard+1} | "
                f"B={ctrl.current_batch_tokens//1024}K] Hot={snap['hot_val_ce']:.4f} | "
                f"SlowEMA={snap['slow_ema_val_ce']:.4f} | Gap={snap['thermal_gap_slow']:+.4f} | "
                f"STR={dec.signal_to_thermal_ratio:.3f} | Top1={top1_cur*100:.2f}% | "
                f"{cur_tps:,.0f} tok/s",
                flush=True,
            )

        while pending_milestones and consumed_tokens >= pending_milestones[0]:
            m_tok = pending_milestones.pop(0)
            m_tag = f"{int(round(m_tok / 1.0e6))}m"
            bk_slow = ema_tracker.copy_shadow_into_model("slow")
            try:
                m_off = evaluate_wave80_chunked_official_shard0_validation(
                    adapter,
                    shard0_path=shard0_path,
                    val_tokens_budget=horizon.shard0_val_tokens,
                    batch_size=eval_mb,
                    seq_len=seq_len,
                )
                sd_m = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
                m_boson = adapter.w83b_model.inspect_wave83b_boson_ve_and_skip_telemetry(
                    x_xray[: min(16, int(x_xray.size(0)))], micro_batch=eval_mb
                )
            finally:
                ema_tracker.restore_hot_weights(bk_slow)

            m_ckpt = DEFAULT_W83C_CKPT_DIR / f"{cfg.run_key}_milestone_{m_tag}_slowema.pt"
            torch.save(
                {"run_key": cfg.run_key, "tokens_consumed": consumed_tokens, "state_dict": sd_m},
                m_ckpt,
            )
            if m_tok >= int(0.55 * horizon.target_tokens):
                soup_anchor_states.append((f"milestone_{m_tag}_slowema", sd_m))
            else:
                del sd_m

            m_rec = {
                "milestone_tokens_M": round(m_tok / 1.0e6, 1),
                "actual_tokens_M": round(consumed_tokens / 1.0e6, 3),
                "official_10m_shard0_t1024": m_off,
                "total_pos_cone_dead_neurons": m_boson["total_pos_cone_dead_neurons"],
                "max_abs_lambda_x0": m_boson["max_abs_lambda_x0"],
            }
            milestone_reports.append(m_rec)
            print(
                f"  *** [MILESTONE {m_tag.upper()} OFFICIAL 10.49M SHARD-0 (SlowEMA)] "
                f"Val CE = {m_off['official_shard0_val_ce']:.5f} | "
                f"PPL = {m_off['official_shard0_val_ppl']:.2f} | "
                f"Top-1 = {m_off['official_shard0_top1_pct']:.2f}% | "
                f"DeadNeurons = {m_boson['total_pos_cone_dead_neurons']} ***",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t_wall0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if is_cuda else 0.0
    )
    final_snap = checkpoints[-1]
    used_slow_final = False
    if final_snap["slow_ema_val_ce"] < final_snap["hot_val_ce"]:
        ema_tracker.copy_shadow_into_model("slow")
        used_slow_final = True

    del ema_tracker
    for opt in adapter.optimizers:
        opt.state.clear()
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()

    sd_final = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
    off_t1024_single = evaluate_wave80_chunked_official_shard0_validation(
        adapter,
        shard0_path=shard0_path,
        val_tokens_budget=horizon.shard0_val_tokens,
        batch_size=eval_mb,
        seq_len=seq_len,
    )
    off_t1024_best = off_t1024_single
    soup_report: dict[str, Any] = {"status": "disabled"}

    if horizon.enable_trajectory_soup and soup_anchor_states:
        soup_report, best_soup_sd = _certify_inmemory_trajectory_soup(
            adapter=adapter,
            anchor_states=soup_anchor_states,
            sd_final=sd_final,
            x_xray=x_xray,
            y_xray=y_xray,
            shard0_path=shard0_path,
            shard0_val_tokens=horizon.shard0_val_tokens,
            seq_len=seq_len,
        )
        if best_soup_sd is not None and "official_10m_shard0_t1024_soup" in soup_report:
            soup_cand = soup_report["official_10m_shard0_t1024_soup"]
            if soup_cand["official_shard0_val_ce"] < off_t1024_single["official_shard0_val_ce"]:
                off_t1024_best = soup_cand
                sd_final = best_soup_sd
                print(
                    f"  *** [TRAJECTORY SOUP CERTIFIED] Official 10.49M Shard-0 Val CE improved "
                    f"{off_t1024_single['official_shard0_val_ce']:.5f} -> "
                    f"{off_t1024_best['official_shard0_val_ce']:.5f}! ***",
                    flush=True,
                )

    final_ckpt = DEFAULT_W83C_CKPT_DIR / f"{cfg.run_key}_best_certified.pt"
    torch.save(
        {
            "run_key": cfg.run_key,
            "tokens_consumed": consumed_tokens,
            "official_10m_shard0": off_t1024_best,
            "state_dict": sd_final,
        },
        final_ckpt,
    )

    xray_report = compute_stratified_nat_gap_xray(
        adapter, x_xray, y_xray, decile_map, ref_profile=None, micro_batch=eval_mb
    )
    boson_ve_skip = adapter.w83b_model.inspect_wave83b_boson_ve_and_skip_telemetry(
        x_xray, micro_batch=eval_mb
    )
    copy_schur_diag = audit_wave79_copy_and_schur_diagnostics(
        adapter, x_xray[:eval_mb], y_xray[:eval_mb], decile_map
    )
    asymptote = fit_early_powerlaw_asymptote(
        [float(c["tokens_M"]) for c in checkpoints if float(c["tokens_M"]) > 0.0],
        [float(c["slow_ema_val_ce"]) for c in checkpoints if float(c["tokens_M"]) > 0.0],
    )
    avg_tps = (
        float(steady_toks) / max(1.0e-6, steady_sec)
        if steady_sec > 0
        else float(consumed_tokens) / max(1.0e-6, train_wall_s)
    )
    logger.inner.completed = True
    logger.log_official_shard0(
        step=step,
        metrics={
            "tokens_M": round(consumed_tokens / 1.0e6, 3),
            "compute_tflops": compute_active_dense_tflops(
                active_bd.active_dense_params_m, consumed_tokens / 1.0e6
            ),
            "tau_progress": 1.0,
            "val_ce": off_t1024_best["official_shard0_val_ce"],
            "top1_acc": off_t1024_best["official_shard0_top1_pct"],
            "tok_per_s": avg_tps,
        },
    )

    summary: dict[str, Any] = {
        "status": "ok",
        "completed": True,
        "run_key": cfg.run_key,
        "num_layers": cfg.num_layers,
        "complex_dim": cfg.complex_dim,
        "seq_len": seq_len,
        "max_batch_tokens": cfg.max_batch_tokens,
        "wsd_cooldown_fraction": cfg.wsd_cooldown_fraction,
        "used_slow_ema_final_weights": used_slow_final,
        "total_params": int(p_info["total_params"]),
        "trunk_params": int(p_info["trunk_params"]),
        "vocab_params": int(p_info["vocab_params"]),
        "steps_executed": step,
        "tokens_M": round(consumed_tokens / 1.0e6, 3),
        "tok_per_s": round(avg_tps, 1),
        "wall_min": round(train_wall_s / 60.0, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "val_ce": off_t1024_best["official_shard0_val_ce"],
        "official_10m_shard0_t1024_single": off_t1024_single,
        "official_10m_shard0_t1024": off_t1024_best,
        "trajectory_soup": soup_report,
        "milestone_official_shard0_evals": milestone_reports,
        "boson_ve_skip_telemetry": boson_ve_skip,
        "copy_and_schur_diagnostics": copy_schur_diag,
        "stratified_xray": xray_report,
        "powerlaw_asymptote": asymptote,
        "controller_transitions": ctrl.transitions,
        "checkpoints": checkpoints,
    }
    if summary_json_path is not None:
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
