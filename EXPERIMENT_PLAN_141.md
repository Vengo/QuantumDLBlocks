# EXPERIMENT_PLAN_141 — Wave 122: Clean-Stream `16L×768 @ 1.20B` Speed-to-`<3.280` Flagship (`3.83 EF`, `0` Stream Overlap)

## 1. Motivation & Provenance (From Certified Wave 121 Records)

Wave 121 (`EXPERIMENT_PLAN_140.md`) proved both the impact of our round-robin token-streamer fix + `cd = 0.65 linear` cooldown and the extraordinary efficiency of `16L×768`:
- **`W121-A2` (`8L×1024 mlp=3.0 @ 1.50B`, `3.93 EF`, `13.54h`)** set a new all-time pure-quantum record of **`3.254011` Official `10.49M` (`P4` carry)** / `3.287289` (`baseline`), beating Wave 115's `1.90B` record (`3.2629`) in `400M` fewer tokens (`21%` less compute & time).
- **`W121-A1` (`16L×768 @ 500M`, `1.60 EF`, `5.93h`)** shattered our `500M`-token record at **`3.417130` Official `10.49M` (`P4` carry)** / `3.441021` (`baseline`), beating `24L×512 @ 500M` (`3.4416` / `3.4748`) and `8L×768 @ 500M` (`3.5080` / `3.5374`) while achieving our highest deep-model TPU MFU (**`40.46%`**, `24,462 tok/s`, `4.36 GB` HBM, `stream_overlap_detected == False`).

Wave 122 scales **`16L×768`** to **`1.20B` tokens** (`3.83 EF`, **`~13.8h`** on `1× V5E1` — matched wall-clock and slightly *fewer* total FLOPs than `W121-A2` `8L×1024 @ 1.50B`'s `3.93 EF`!) with **`20` shards (`2.0B` corpus)** so even with `~1.53×` `<BOS>` lookahead snapping (`~1.84B < 2.0B`), **`corpus_coverage.stream_overlap_detected == False`** is guaranteed across all `16` round-robin streams.

### Hypotheses
1. **H1 (New Sub-`3.280` Speedrun & Compute Record)**: Under our 42-anchor clean-stream scaling fit (`scripts/refit_wave118_depth_aspect_scaling.py`), `16L×768 @ 1.20B` (`3.83 EF`, `~13.8h`) will clear `< 3.280` with wide headroom — projecting **`~3.25–3.27` Official `10.49M` (`P4` carry)** in `300M` fewer tokens than `W121-A2` (`1.50B`) and `700M` fewer tokens than Wave 115 (`1.90B`).
2. **H2 (Strict `< 1.00` Corpus Pass Telemetry)**: With `num_shards = 20` (`2.0B` corpus vs `1.20B * 1.53 ≈ 1.84B` cursor advance), all `16` streams will finish with `estimated_corpus_passes < 1.00` and `stream_overlap_detected == False`.
3. **H3 (`16L×768` `P4` Carry Growth at `1.20B`)**: Having already gained `-0.0239` nats from `carry_kv_wy` at `500M` (`8` terminal global layers, `beta = 44.9 / 78.4`), `16L×768` at `1.20B` will stay comfortably below its `beta_cap = 78.4` and maintain `-0.025` to `-0.035` `P4` carry gain (we will certify both `carry_kv_wy` and `carry_kv_only` locally).

---

## 2. Wave 122 Flagship Specification vs. Wave 121 Record (`W121-A2`)

| Parameter | Wave 121 Record (`W121-A2`) | **Wave 122 Flagship (`W122-F1`)** |
| :--- | :--- | :--- |
| **Run Key** | `w121_a2_8l1024_mlp3_cd65_1p5b` | **`w122_flagship_16l768_cd65_1p2b`** |
| **Topology / `d_real / L`** | `8L × 1024` (`H=16`, `mlp=3.0`) / `256.0` | **`16L × 768` (`H=12`, `mlp=4.0`) / `96.0`** |
| **Active / Total Params** | `235.2M` / `282.8M` | **`278.3M` / `326.7M`** |
| **Terminal Global Layers (`1:1`)** | `4` | **`8`** (`2×` global layers for `P4` carry) |
| **Recipe & Schedule** | `cd=0.65 lin`, `gate=damped`, `ent=none`, `wy=damped`, `mb=2` | `cd=0.65 lin`, `gate=damped`, `ent=none`, `wy=damped`, `mb=2` |
| **Target Horizon / Shards** | `1.50B` / `20` (`1.146` passes) | **`1.20B` / `20` (`~0.92` passes, `0` overlap)** |
| **Total Model FLOPs** | `3.93 EF` | **`3.83 EF`** |
| **Measured / Est. `V5E1` Wall** | `13.54h` (`44.1 CU`, `39.4%` MFU) | **`~13.8h` (`~45.0 CU`, `40.5%` MFU, `~3.2h` on `V6E1`)** |
| **Safety Checkpoints** | `save_every=500M`, no extra milestone eval | `save_every=400M`, no extra milestone eval |

---

## 3. Named Constants Registry (Rule 7 Synchronization)

Wave 122 introduces zero new model/loss/schedule code and reuses all verified frozen Wave 114 / 116 / clean-stream constants (`WAVE114_GATE_CH_MAX = 16`, `WAVE116_MAX_COOLDOWN_FRAC = 0.85`, `BOSAlignedMultiShardStreamer.corpus_coverage_stats()`).

---

## 4. Verification Plan

1. **Manifest Dry-Run**: Validate `configs/wave122_16l768_1p2b_slot1.json` via `scripts/colab_multi_accel_dispatcher.py --dry-run`.
2. **TPU Provisioning & Launch**: Probe `V6E1` (`90s` timeout → `V5E1` fallback) for `tpu_w122_slot1`, push fresh code bundle, launch via `scripts/colab_multi_accel_dispatcher.py --no-auto-stop`, and verify clean compile (`~4.36 GB` HBM, `~24.5k tok/s`).
3. **Monitoring, Harvesting, & Zero-Idle Shutdown**: Track `100M`-interval `Rep64K` curve passively, harvest `_ema_final.pt` locally into `.cache/checkpoints/wave122/`, verify `corpus_coverage.stream_overlap_detected == False`, and immediately terminate `tpu_w122_slot1` (`colab sessions == 0`).
4. **Local Official `10.49M` Certification (`0 CU`)**: Certify `w122_flagship_16l768_cd65_1p2b_ema_final.pt` locally on the `RTX 5060 Ti` in `baseline` and `P4` carry (`carry_kv_wy` + `carry_kv_only` check if needed, `INT8_DELTA == 0.00e+00`) via `scripts/eval_wave112_cuda.py`, update Section 6, refit scaling, and sync WebUI.

---

## 5. Operational Tooling & Script Opportunities (Mandatory Gate)

- **Existing Scripts Used**: `scripts/provision_tpu_with_fallback.py`, `scripts/colab_multi_accel_dispatcher.py`, `scripts/run_wave114_speed_ablations.py`, `scripts/eval_wave112_cuda.py`, `scripts/refit_wave118_depth_aspect_scaling.py`, `scripts/sync_waves_to_webui.py`.
- **`Build-Before-Launch` Scripts**: None needed.
- **`Nice-to-Have` Scripts (Surfaced to User)**:
  1. `scripts/audit_corpus_overlap_gate.py`: Pre-launch manifest checker verifying `num_shards >= ceil(target_tokens * 1.60 / 100M)` so `<BOS>` lookahead never triggers `stream_overlap_detected = True`.

---

## 6. Results & Flagship Verdict *(Certified — Wave 122 Complete)*

### A. Certified Official `10,485,760`-Token FineWeb Shard-0 Results (`INT8_DELTA == 0.00e+00`, `0` NaN Skips)

| Run / Topology | Tokens / FLOPs | Corpus Coverage (`20` Shards) | `Rep64K` EMA (JAX / CUDA) | `Off10M` Baseline (`Top-1`) | `Off10M` `carry_kv_wy` (`Δ`) | `Off10M` `carry_kv_only` (`Δ`, `Top-1`) | `V5E1` MFU / Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W122-F1`: `16L×768` (`278.3M` act)** | `1.200B` / `3.83 EF` | **`0.9171` passes (`overlap=False`)** | `3.3046` / `3.3077` | **`3.302340`** (`PPL 27.18`, `38.07%`) | `3.300830` (`-0.0015`, WY drift) | **`3.292062`** (`-0.0103`, `PPL 26.90`, `38.22%`) | **`40.52%`** (`24,495 tok/s`, `4.29 GB`) |
| *Ref `W121-A2`: `8L×1024 mlp=3` (`235.2M` act)* | `1.500B` / `3.93 EF` | `1.146` passes | `3.2921` / `3.2903` | `3.287289` (`38.16%`) | **`3.254011`** (**`-0.0333`**, `PPL 25.89`, `38.56%`) | — | `39.40%` (`31,520 tok/s`) |
| *Ref `W121-A1`: `16L×768` (`278.3M` act)* | `500.0M` / `1.60 EF` | `0.761` passes (`overlap=False`) | `3.4445` / `3.4444` | `3.441021` (`36.69%`) | `3.417130` (`-0.0239`, `37.00%`) | — | `40.46%` (`24,462 tok/s`) |

- **Engineering Bug Caught & Fixed**: At Step `19,868` (`1.200B`), the initial pass hit host-RAM OOM right after the training loop before saving `ema_final.pt`. Root cause: `_eval_rep64k_w114_jax` in `scripts/run_wave114_speed_ablations.py` closed over hoisted `326M`-param weights inside a fresh `jax.jit(lambda ...)` on every `100M` eval (`14×`), leaking compiled HLO-constant executables into host RAM (the same root cause behind Wave 120's `1.40B` host-RAM kill). Replaced with `_get_cached_w114_eval_fn` (runtime `(hw, aux_state, xm, ym)` args), added post-loop `compiled_cache.clear()` + `del opt_state` + `gc.collect()` + `jax.clear_caches()`, and wrote `ema_final.pt` before final evals. Resumed cleanly from the `800.06M` `.resume.pt` bundle (`4h40m`, `0.0001–0.0003` `Rep64K` parity at `1000M`/`1100M`), harvested `w122_flagship_16l768_cd65_1p2b_ema_final.pt`, and terminated `tpu_w122_slot1` (`0` active sessions).

### B. Hypothesis Verdicts & Major Architectural Finding

1. **H1 (`< 3.280` at `1.20B`): PARTIALLY REFUTED — `3.2921` (`+0.0121` shy), Revealing Why `8L×1024` Dominates `< 3.280`**:
   - On **baseline** `Rep64K` / `Off10M`, `16L×768 @ 1.20B` landed right on our 43-anchor scaling law (`.cache/diagnostics/wave122_cleanstream_scaling.json`, `R² = 0.99334`, `RMSE = 0.01942`, residual `+0.00571` nats).
   - However, **`W121-A2` (`8L×1024 @ 1.50B`, `3.93 EF`) beat `W122-F1` (`16L×768 @ 1.20B`, `3.83 EF`) by `-0.0381` nats (`3.2540` vs `3.2921`) at nearly identical FLOPs (`+2.6%`)** due to two compounding effects:
     1. **Tokens vs. Parameters at `3.8–3.9 EF`**: Because $\beta = 0.346 \gg \alpha = 0.107$, spending FLOPs on `1.50B` tokens × `235M` active params beat `1.20B` tokens × `278M` active params by `-0.0150` nats on `Off10M` baseline (`3.2873` vs `3.3023`).
     2. **Refuted Linear-Depth `P4` Carry Assumption (H3)**: At `1.2B–1.6B` horizons (`gam ≈ 29`), shallow-wide `8L×1024` (`4` global `1:1` layers) preserved a massive **`-0.0333`** `P4 carry_kv_wy` gain with zero drift, whereas deeper `16L×768` (`8` global `1:1` layers) and `24L×512` (`12` global `1:1` layers) suffered both Compact-WY carry drift (`carry_kv_wy` collapsed to `-0.0015` on `16L` and `+0.0005` on `24L`) and reduced `carry_kv_only` gain (`-0.0103` on `16L`, `-0.0073` on `24L`) — a **`+0.0230`-nat swing in favor of `8L×1024`**.
2. **H2 (Zero-Overlap Corpus Coverage): CONFIRMED**: `estimated_corpus_passes = 0.9171`, `min/max stream_advance = 114.1M / 115.2M` (vs `125.0M` stride), **`stream_overlap_detected = False`**.
3. **Strategic Takeaway for Speed-to-`< 3.280`**: **`8L×1024` (`mlp=3.0`) remains our undisputed pure-quantum world record (`3.2540`) and optimal `< 3.280` speedrun topology** — wide shallow stacks (`8L`–`12L`) maximize both token-budget efficiency (`D/N`) and drift-free `P4` `carry_kv_wy` gain (`-0.033`). To push `< 3.280` even faster (sub-`3.5 EF` / `< 12h` on `V5E1`), next-wave work should keep `8L`–`10L × 1024` (or test `8L×1024` at `1.25B–1.30B` / `3.3–3.4 EF` with architectural/optimizer speedups) rather than going deeper to `16L–24L`.
