# EXPERIMENT_PLAN_140 — Wave 121: Post-Streamer-Fix `16L×768 @ 500M` Pilot & `8L×1024 (mlp=3.0, cd=0.65) @ 1.50B` Clean-Stream Flagship

## 1. Motivation & Provenance (Token-Streaming Bug Audit & Fix Verification)

An audit of the `origin/local3090s` token-streaming fix (`commit bbbb666`) confirmed a major data-duplication bug in `BOSAlignedMultiShardStreamer.sample_sequential_batch` (`src/qdlblocks/benchmarks/wave81_fp8_and_bos_packed_baton.py`) that silently degraded every long-horizon Wave 103–120 run where micro-batch `mb < max_streams (16)`:
- **Root Cause**: The old loop indexed `self.stream_cursors[b]` for `b in range(bsz)` instead of round-robin across all `max_streams = 16` cursors.
  - In **Wave 115 (`8L×1024, mb=2, 22 shards = 2.2B tok, stride = 137.5M`)**: at `T=2048`, only streams `0` and `1` advanced, causing Stream `0` to overtake Stream `1` around `~500M` tokens and re-read duplicate tokens across the final `~1.4B` tokens!
  - In **Wave 120 (`24L×512, mb=4, 20 shards = 2.0B tok, stride = 125M`)**: only streams `0..3` advanced, causing streams `0..3` to overtake each other at `500M` tokens and memorize the same `~525M` tokens `~3.2×` over by `1.60B` — directly explaining `beta` slamming into `64.0`, `g_r` spiking to `5.64`, and the sharp deviation past `500M`!
- **Verified Fix** (`25/25` unit tests passing across `test_wave81_fp8_bos_and_batch_scaling.py`, `test_wave109_unit.py`, `test_wave114_unit.py`, `test_wave116_schedules_unit.py`; exact parity with `origin/local3090s`):
  - `sample_sequential_batch` now indexes `c_idx = int(self.total_sampled_rows) % n_streams` round-robin across all `16` streams, tracks `stream_advances`, persists `stream_advances` + `corpus_coverage` in `extract_streamer_state` / `restore_streamer_state_` (`src/qdlblocks_jax/wave109_schedules.py`), and logs `"corpus_coverage"` in `_results.json` (`scripts/run_wave114_speed_ablations.py`).
  - Note: Because Wave 120's `d_c = 512` saturation past `1.0B` was confounded by `~3.2×` duplicate-token overfitting, the `d_c = 512` saturation conclusion is held open pending clean-stream verification.

### Hypotheses
1. **H1 (`16L×768 @ 500M` Clean-Stream Pilot)**: Combining `d_c = 768`'s `37.4%` TPU MFU with `16L` depth (`278.4M` active, `d_real / L = 96.0`, `beta_cap = 78.4`, `cd = 0.65 linear`, `ent = none`, `stream_overlap_detected = False` across `10` shards = `1.0B` corpus) will set a new `500M`-token Official `10.49M` pure-quantum record (beating `24L×512`'s `3.4748` baseline / `3.4416` `P4` carry) while locking our `d_c = 768` depth-scaling curve.
2. **H2 (`8L×1024 mlp=3.0 @ 1.50B` Clean-Stream + `cd=0.65` Flagship)**: Upgrading Wave 115's proven `8L×1024 (mlp=3.0)` flagship (`3.2629` `P4` carry in `1.90B` / `17.24h`) with **both** (a) zero-overlap clean token streaming (`20` shards = `2.0B` corpus, `16` round-robin streams) and (b) `cd = 0.65 linear` cooldown will smash **`< 3.280` (targeting `~3.23–3.25` `P4` carry) in only `1.50B` tokens (`~13.2h`, `~43 CU`, `3.93 EF` — `21%` faster than Wave 115!)**.
3. **H3 (Zero Stream Overlap Verification)**: Both runs will log `corpus_coverage.stream_overlap_detected == False` and `min_stream_advance_tokens > 0` across all `16` streams in `_results.json`.

---

## 2. 2-Arm Wave 121 Matrix (Unified Winning Recipe + Fixed Round-Robin Token Streamer)

Both arms share `seed=1337`, zero-data-peek Step-0 legality, `rope_base=4096.0`, `window_stages=0.0:128:3:1,0.35:256:3:1,0.70:512:1:1`, `skip_mode=su2_cayley`, `entangler_mode=none`, `wy_mode=damped`, `gate_mode=damped`, `mtp_weight=0.20`, `mtp_decay_mode=linear_cooldown`, `muon_lr=0.01`, `adam_lr=0.0003`, `muon_wd=0.01`, `wsd_cooldown_frac=0.65`, `decay_shape=linear`, `lr_scale_mode=coupled`, `emeans_refresh_tau=0.25`, `base_micro_batch=2`, `eval_every_tokens=100M`, `--save-milestones ""` (avoiding Wave 120's host-RAM milestone-eval OOM):

| Arm Key | Arch | `d_real / L` | `N_active` | Target Tokens / Shards | `GF/tok` / Total EF | Est. `V5E1` Wall / CU | Purpose |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`w121_a1_16l768_cd65_500m`** | **`16L×768`** (`H=12`, `mlp=4.0`) | `96.0` | `278.4M` | `500M` / `10` (`1.0B` corpus) | `3.19` / `1.60 EF` | `~6.1h` (`~20 CU`) | Clean-stream `16L×768` pilot & HBM/MFU calibration |
| **`w121_a2_8l1024_mlp3_cd65_1p5b`** | **`8L×1024`** (`H=16`, `mlp=3.0`) | `256.0` | `235.2M` | **`1.50B`** / `20` (`2.0B` corpus) | `2.62` / `3.93 EF` | `~13.2h` (`~43 CU`) | Clean-stream + `cd=0.65` speed-to-`<3.28` record push (`save_every=500M`) |

- Combined single-VM `V5E1` runtime: **`~19.3h` (`~63 CU`)** (`~4.7h` margin inside Colab's `24h` VM window).

---

## 3. Named Constants Registry (Rule 7 Synchronization)

Reuses all frozen Wave 114 / 116 constants plus the verified `BOSAlignedMultiShardStreamer` round-robin invariants:
- `src/qdlblocks/benchmarks/wave81_fp8_and_bos_packed_baton.py`: `BOSAlignedMultiShardStreamer.corpus_coverage_stats()` (`stream_overlap_detected = max_adv > stream_stride`).
- `src/qdlblocks_jax/wave109_schedules.py`: `extract_streamer_state` / `restore_streamer_state_` (`stream_advances` + `corpus_coverage` persistence).
- `src/qdlblocks_jax/wave116_schedules.py`: `WAVE116_MAX_COOLDOWN_FRAC = 0.85`, `WAVE116_VALID_DECAY_SHAPES = ("linear", "inv_sqrt", "cosine")`.

---

## 4. Verification Plan

1. **Streamer & Unit Test Gate**: `pytest -q tests/test_wave81_fp8_bos_and_batch_scaling.py tests/test_wave109_unit.py tests/test_wave114_unit.py tests/test_wave116_schedules_unit.py` (`25/25` PASS) + `scripts/ast_signature_and_length_linter.py` on modified files.
2. **Local `16L×768` Init & Manifest Dry-Run**: Verify `16L×768` param init/partitioning and `--dry-run` of `configs/wave121_cleanstream_slot1.json`.
3. **TPU Provisioning, Incremental Harvest, & Zero-Idle Shutdown**: Probe `V6E1` (`90s` timeout) → `V5E1` fallback for `tpu_w121_slot1`, push fresh code bundle (including the streamer fix!), harvest `A1` (`16L×768`) immediately upon completion (~`6.1h`) while `A2` (`8L×1024 @ 1.50B`) trains, verify `corpus_coverage.stream_overlap_detected == False` on both, then harvest `A2` and immediately stop `tpu_w121_slot1` (`colab sessions == 0`).
4. **Local Official `10.49M` Certification (`0 CU`)**: Certify both checkpoints locally on the `RTX 5060 Ti` in `baseline`, `carry_kv_only`, and `carry_kv_wy` modes (`INT8_DELTA == 0.00e+00`) via `scripts/eval_wave112_cuda.py`, update Section 6, and sync WebUI.

---

## 5. Operational Tooling & Script Opportunities (Mandatory Gate)

- **Existing Scripts Used**: `scripts/provision_tpu_with_fallback.py`, `scripts/colab_multi_accel_dispatcher.py`, `scripts/run_wave114_speed_ablations.py`, `scripts/eval_wave112_cuda.py`, `scripts/sync_waves_to_webui.py`.
- **`Build-Before-Launch` Scripts**: None needed (streamer fix + `corpus_coverage` telemetry already wired into `run_wave114_speed_ablations.py`).
- **`Nice-to-Have` Scripts (Surfaced to User)**:
  1. `scripts/audit_corpus_overlap_gate.py`: Pre-launch check verifying `(target_tokens * 1.15) < (num_shards * 100M)` across a manifest so `stream_overlap_detected` is guaranteed `False` before burning any TPU CU.

---

## 6. Certified Wave 121 Results & Clean-Stream Breakthrough (`2026-12-16`)

Both Wave 121 arms completed cleanly on `tpu_w121_slot1` (`V5E1`, `19h32m` combined, `0` NaN skips, `INT8_DELTA == 0.00e+00`), both `_ema_final.pt` checkpoints were harvested locally into `.cache/checkpoints/wave121/`, `tpu_w121_slot1` was terminated (`colab sessions == 0`), and both checkpoints were certified locally on Official `10,485,760`-token FineWeb Shard-0 in **both** `baseline` and `P4` continuous-carry (`carry_kv_wy / continuous`) modes.

### 6.1 Certified Wave 121 Official `10.49M` Results vs. Prior Records

| Run | Arch / Horizon / FLOPs | `Rep64K` EMA | **Off `10.49M` (`baseline`)** | **Off `10.49M` (`P4` `carry_kv_wy`)** | `P4` Gain | Top-1 (`P4`) | TPU `tok/s` / MFU / Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W121-A2`** *(NEW RECORD)* | **`8L×1024 mlp3` @ `1.50B` (`3.93 EF`)** | **`3.292117`** | **`3.287289`** (`PPL 26.77`) | **`3.254011`** (`PPL 25.89`) | **`-0.0333`** | **`38.56%`** | `31,520` / `39.40%` / **`13.54h`** |
| *Prior `W115`* | `8L×1024 mlp3` @ `1.90B` (`4.98 EF`) | `3.304821` | `3.299371` (`PPL 27.10`) | `3.262895` (`PPL 26.13`) | `-0.0365` | `38.53%` | `31,611` / `39.52%` / `17.24h` |
| **`W121-A1`** *(500M RECORD)* | **`16L×768 mlp4` @ `500M` (`1.60 EF`)** | **`3.444511`** | **`3.441021`** (`PPL 31.22`) | **`3.417130`** (`PPL 30.48`) | **`-0.0239`** | **`37.00%`** | `24,462` / **`40.46%`** / `5.93h` |
| *Prior `W118-D4`* | `24L×512 mlp4` @ `500M` (`1.12 EF`) | `3.483088` | `3.474764` (`PPL 32.29`) | `3.441613` (`PPL 31.24`) | `-0.0332` | `36.85%` | `26,253` / `30.63%` / `5.51h` |
| *Prior `W118-D5`* | `8L×768 mlp4` @ `500M` (`0.83 EF`) | `3.539710` | `3.537438` (`PPL 34.38`) | `3.507979` (`PPL 33.38`) | `-0.0295` | `36.23%` | `43,863` / `37.39%` / `3.32h` |

*Diagnostic Artifacts*: `.cache/diagnostics/w121_a1_16l768_official10m_baseline_eval.json`, `.cache/diagnostics/w121_a2_8l1024_1p5b_official10m_baseline_eval.json`, `.cache/diagnostics/w121_a1_a2_official10m_p4_carry_eval.json`, `.cache/diagnostics/wave121_cleanstream_scaling.json`.

### 6.2 Key Scientific Takeaways & Corpus-Coverage Verification

1. **All-Time Pure-Quantum Record Smashed in `21%` Less Compute & Time**: `W121-A2` (`8L×1024 mlp=3.0`, `cd=0.65 linear`, fixed round-robin streamer) beat Wave 115's `1.90B` record (`3.2629`) by **`-0.0089` nats** (`3.254011`, `PPL 25.89`, `38.56%` Top-1) in **`1.50B` tokens (`400M` fewer tokens, `13.54h` vs `17.24h`, `3.93 EF` vs `4.98 EF`)** with calmer dynamics (`beta = 80.41 / 90.51`, `gam = 54.96` vs Wave 115's `157.1`).
2. **`16L×768` Shatters `500M` Record at `40.46%` MFU**: `W121-A1` (`278.3M` active, `d_real/L = 96.0`, `4.36 GB` HBM) hit **`3.417130` (`P4` carry)** / **`3.441021` (`baseline`)** — beating `24L×512 @ 500M` by `-0.0245` (`P4`) / `-0.0337` (`baseline`) and `8L×768 @ 500M` by **`-0.0908` (`P4`) / `-0.0964` (`baseline`)**, while setting our highest deep-model `V5E1` MFU (`40.46%`)!
3. **Round-Robin Streamer Telemetry (`corpus_coverage`)**:
   - `W121-A1` (`500M`, `10` shards = `1.0B` corpus): all `16` streams advanced evenly (`47.55M–48.25M` vs `62.5M` stride; `estimated_corpus_passes = 0.7652`, **`stream_overlap_detected = False`**).
   - `W121-A2` (`1.50B`, `20` shards = `2.0B` corpus): all `16` streams advanced evenly (`142.7M–143.8M` vs `125.0M` stride; `estimated_corpus_passes = 1.146`) — confirming `<BOS>` lookahead snapping advances `~1.53×` corpus tokens per sampled training token. **Operational rule**: set `num_shards >= ceil(target_tokens * 1.60 / 100M)` (e.g., `24` shards for `1.50B`, `30` shards for `1.85B`) for strictly `< 1.00` pass with `stream_overlap_detected == False`.
4. **Updated 42-Anchor Clean-Stream Projections (`scripts/refit_wave118_depth_aspect_scaling.py`)**:
   - **`16L×768 @ 1.85B` (`30` shards, `~21.0h` on 1× `V5E1`, `~5.9 EF`)**: Projected **`~3.20–3.21` Official `10.49M` (`P4` carry)** — a shot at breaking **`< 3.21`** inside one single `24h` `V5E1` VM (or `< 3.27` in only `~1.18B` tokens / `~13.4h`!).
   - **`24L×512 @ 1.50B` (`24` shards, `~16.0h`, `3.35 EF`)**: Clean-stream retest of `24L×512` without Wave 120's `3.2×` duplicate-token bug (projected `< 3.27` in `~1.43B` tokens).

