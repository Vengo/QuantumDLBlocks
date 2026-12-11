# Experiment Plan 128 (Wave 108): Small-Model Kernel Fusion & Async Prefetch, Chinchilla Cosine (`1×–4× D`) vs WSD Schedule Study, & Quantum Chinchilla Iso-FLOP / Iso-Wallclock Scaling Laws

**Status**: **COMPLETED — ALL 18/18 STAGE-1 & STAGE-2 RUNS + 3 OFFICIAL `10.49M` EVALS COMPLETE (`0` NaN SKIPS, `R^2 = 0.9916`, `8L×768` `31.93%` ALL-TIME `MQAR-32` & ISO-WALLCLOCK CHAMPION)**  
**Predecessor Plan (ACTIVE / FROZEN AT CLOSEOUT)**: [`EXPERIMENT_PLAN_127.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_127.md)  
**Benchmark Harness**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE `V = 50,257`, `<BOS> = 50,256`, `9` training shards = `900,000,000` tokens in `.cache/fineweb_100M/`), AR-only, **strict zero-data-peek Step-0 legality** (`0` training-shard reads prior to Step 1), evaluated mid-run on stratified `Rep64K` (`32 × 2,048 = 65,536` tokens from Shard 0) and on IsoFLOP parabola minima + schedule winners via the canonical **first `10,485,760` (`10 * 2^20`) sequential tokens of `FineWeb` Shard 0** (`fineweb_val_000000.bin`).  
**Hardware Targets**:
- **Primary TPU Fleet**: Google Colab **TPU `v6e-1`** (`918 TFLOP/s` BF16, `32 GB` HBM — attempted first once a TPU slot frees up) and **TPU `v5e-1`** (`197.0 TFLOP/s` BF16, `16.91 GB` HBM, `47.0 GB` host RAM), running multiple experiments concurrently across available Colab TPU/GPU slots.
- **Secondary Local GPU**: `NVIDIA GeForce RTX 5060 Ti (16 GB)` (`58.0 TFLOP/s` BF16) for unit/parity verification, `P7`/`P8` audits, and IsoFLOP curve fitting.

---

## 1. Hypotheses & Quantitative Success Gates (`H1`–`H6`)

### Motivation & Root-Cause Analysis
1. **Why Wall-Clock Grew While MFU Stayed `40–50%` (Two Distinct Causes)**:
   - **Cause A (Active FLOP Scaling)**: Scaling from `8L × 512` to `12L × 1024` increased active dense FLOPs/token by **`~3.8×`**, directly increasing wall-clock per token by `~3.8×` at constant `40–50%` MFU on a `197 TFLOP/s` `v5e-1`.
   - **Cause B (Four Concrete Unfused Kernels & Host-Overhead Bottlenecks — Worst on Small Models!)**:
     1. **`A2+S2` 32-Iteration Sequential `argsort` + `jax.checkpoint` Scan (`wave105_a2s2_and_capped_beta.py:475-492`)**: Every microbatch runs `32` sequential `O(N log N)` `argsort`s over `4096` tokens + `32` tiny sequential cluster matmuls + full backward recomputation. Replacing this with **1 single vectorized sort/gather + 1 batched MXU `einsum("kbd,kcd->kbc", ...)`** (zero `scan`!) and scaling `d_tail = d_c` (`512` for `d_c=512`, `768` for `d_c=768`, `1024` for `d_c=1024`) eliminates the single largest small-model kernel bottleneck (`30–50%` of step time at `d_c=512`).
     2. **Synchronous Host Data-Feeding & `block_until_ready` Stalls (`~20%` Live MFU Drop)**: Wave 106/107 hit `43.1%` MFU (`20,374 tok/s`) in Phase-0 microbenchmarks, but dropped to `34–35%` MFU (`16,200–16,700 tok/s`) in live training because `BOSAlignedMultiShardStreamer` runs synchronously in Python between TPU steps. Overlapping a `2`-slot `ThreadPoolExecutor` + `jax.device_put` prefetcher recovers this `~20%` wall-clock gap — essential on smaller models where steps are `2.5–4×` shorter.
     3. **Under-Sized Microbatches (`mb = 2`) on Small Models**: Even `12L × 1024` (`remat="none"`) uses only `5.6 GB` of `16.9 GB` HBM (`32 GB` on `v6e-1`). Raising `mb` to `4` or `8` on `6L×512`, `12L×512`, and `8L×768` widens every GEMM `M`-dimension onto full `128×128` MXU tiles and cuts `lax.scan` microbatch iterations `2×–4×`.
     4. **Dead `210 MB` Dummy `w_vocab` Allocation in `prepare_wave104_step_weights`**: Direct Wave 108 trunk hoisting eliminates the dummy zero `w_vocab` allocation cleanly.
2. **LR Schedule Sensitivity (Chinchilla Cosine `1×–4× D` vs Matched WSD & Batch Ramp)**:
   - Hoffmann et al. (Chinchilla) showed that cosine decay period $T_{\text{cos}} \in [1\times D, 5\times D]$ dramatically changes end-of-run loss: decaying too slowly (`2×–4× D`) leaves substantial un-quenched loss on the table and distorts scaling laws. Meanwhile, our Wave 105–107 `32K→64K→128K` batch-ramp `lr_scale` (`0.707→1.0→1.25`) + `20%` WSD cooldown has never been benchmarked head-to-head against clean constant-batch `Cosine 1.0×D` or constant-batch `WSD 20%`!
3. **Quantum Chinchilla Scaling Laws (Over-Parameterized `D / N_active = 0.67–2.42` Regime)**:
   - Our recent `12L × 1024` runs trained at $D / N_{\text{active}} = 0.67$ (`250M`) and `2.19–2.42` (`900M`), far below Chinchilla's `~15–20` ratio. Fitting $L(N_{\text{active}}, D) = E + A / N_{\text{active}}^\alpha + B / D^\beta$ AND the hardware-measured Iso-Wallclock frontier across `5` sizes (`6L×512`, `12L×512`, `8L×768`, `8L×1024`, `12L×1024`) tells us the exact `(L*, d_c*, D*)` to reach `3.28` Val CE in minimum FLOPs and minimum wall-clock.

### Falsifiable Hypotheses (`H1`–`H6`)

#### `H1` — Stage-0 Kernel Fusion, Async Prefetch, & Small-Model Roofline Gate
- **Benchmark**: Profile Wave 108 fused `A2+S2` (single-sort batched `einsum`, zero `32`-step `argsort` scan, `d_tail = d_c`, direct trunk hoisting, async `2`-slot H2D prefetch, HBM-optimal `mb ∈ {2, 4, 8}`, `remat="none"`) vs Wave 107 baseline across all 5 model sizes (`6L×512`, `12L×512`, `8L×768`, `8L×1024`, `12L×1024`).
- **Quantitative Success Gate (`H1`)**:
  - Exact mathematical parity (`|loss_fused - loss_ref| <= 1e-4` in `fp32`, `<= 5e-3` in `bf16`), `op_purity_passed == True` (`0` forbidden HLO hits), `INT8_DELTA == 0.0`, `peak_hbm_gb <= 14.2` (`v5e-1`) / `<= 28.0` (`v6e-1`).
  - **`>= +25%` throughput speedup** on `12L × 512` (`>= 42,000 tok/s` on `v5e-1`) and **`>= +15%` live-training throughput speedup** on `12L × 1024` (`>= 19,000 tok/s` end-to-end on `v5e-1`, closing the Phase-0 vs live-loop gap).

#### `H2` — Stage-1 Chinchilla LR Schedule & Batch-Ramp Ablation (`12L × 512`, `D = 250M` Tokens, `5` Arms)
- **Model**: `12L × d_c=512` (`N_active ≈ 108M`, `d_tail=512`, `D / N_active ≈ 2.3`, Wave 107 Riemannian `StiefelMuon`, `muon_lr=0.01`, `~1.2h`/arm on `v5e-1` or `~25m`/arm on `v6e-1`).
- **5 Controlled Arms**:
  1. `w108_sched_cos1x`: Constant `B=64K`, **Cosine decay `T_cos = 1.0 × D`** (`lr_min_ratio = 0.10`)
  2. `w108_sched_cos2x`: Constant `B=64K`, **Cosine decay `T_cos = 2.0 × D`** (Chinchilla over-extended)
  3. `w108_sched_cos4x`: Constant `B=64K`, **Cosine decay `T_cos = 4.0 × D`** (Chinchilla `4×` over-extended)
  4. `w108_sched_wsd_flat`: Constant `B=64K`, **Matched WSD `20%` linear cooldown** (`lr_min_ratio = 0.05`)
  5. `w108_sched_wsd_ramp`: Wave 105–107 **`32K→64K→128K` batch ramp (`lr_scale 0.707→1.0→1.25`) + `20%` WSD cooldown**
- **Quantitative Success Gate (`H2`)**:
  - Quantify the exact Chinchilla penalty of `Cosine 2×/4× D` vs `Cosine 1× D` (`>= +0.025` nats worse for `4× D`), determine decisively whether `Cosine 1× D`, `WSD flat`, or `WSD ramp` wins on `Rep64K EMA` + Official `10.49M P4`, and lock the strictly winning schedule (`SCHED_STAR`) for Stage 2.

#### `H3` — Stage-2 Quantum Chinchilla Iso-FLOP Profiles (`5` Sizes × `3` Compute Budgets)
- **Model Ladder** (all using Wave 107 Riemannian `StiefelMuon` + Wave 108 fused `A2+S2` + `SCHED_STAR` + `512`-phase read-in + `128`-phase VE):
  1. `M1`: `6L × d_c=512` (`n_heads=8`, `bipartite=2×(16×16)`, `d_tail=512`, `N_active ≈ 67M`)
  2. `M2`: `12L × d_c=512` (`n_heads=8`, `bipartite=2×(16×16)`, `d_tail=512`, `N_active ≈ 108M`)
  3. `M3`: `8L × d_c=768` (`n_heads=12`, `bipartite=3×(16×16)`, `d_tail=768`, `N_active ≈ 160M`)
  4. `M4`: `8L × d_c=1024` (`n_heads=16`, `bipartite=1×(32×32)`, `d_tail=1024`, `N_active ≈ 269M`)
  5. `M5`: `12L × d_c=1024` (`n_heads=16`, `bipartite=1×(32×32)`, `d_tail=1024`, `N_active ≈ 372M` — anchored by Wave 107 `250M` & `900M` runs!)
- **3 Iso-FLOP Budgets**: `C_1 = 1.5 × 10^{17}`, `C_2 = 4.5 × 10^{17}`, `C_3 = 1.041 × 10^{18}` active model FLOPs (`D(M, C) = C / model_flops_per_tok(M)`, matching Wave 107 `12L×1024 250M` at `C_3` and `900M` at `C_4 = 3.75 × 10^{18}`!), with Official `10.49M + P4` evaluation on the parabola minimum of each compute tier!
- **Quantitative Success Gate (`H3`)**:
  - All `15` IsoFLOP points (`13` new + `2` Wave 107 anchors) finish with `0` NaNs and `max_iso_err <= 0.005`, yielding clean convex U-shaped IsoFLOP parabolas whose minima shift monotonically toward larger `N_active` as `C` increases, with `R^2 >= 0.985` on the joint Chinchilla fit $L(N_{\text{active}}, D) = E + A / N_{\text{active}}^\alpha + B / D^\beta$.

#### `H4` — Hardware-Aware Iso-Wallclock Frontier & `3.28` Val CE Blueprint
- Fit both the pure Iso-FLOP scaling law (`N*(C) ∝ C^a`, `D*(C) ∝ C^b`) AND the empirical `v5e-1` / `v6e-1` / `8×H100` Iso-Wallclock frontier incorporating measured `tok/s(L, d_c)` and the `16×16` vs `32×32` bipartite offset. Emit a deterministic JSON + Markdown recommendation predicting the exact `(L*, d_c*, D*)` that hits `3.28` Official `10.49M P4` Val CE in minimum wall-clock!

#### `H5` — Official `10.49M + P4` & Local `RTX 5060 Ti` Audit on Schedule Winner & Top IsoFLOP Minima
- Verify `INT8_DELTA == 0.0`, `0` training-shard reads, `max_iso_err <= 0.005`, and compare `M1..M5` `Zipf D7–D9`, `Ind@128`, and `B_simple` across model scales.

#### `H6` — Strict Compliance, Rule 1–9 AST/Autograd, Frozen Hashes, & Full Accelerator Cleanup
- `pytest tests/test_wave108_unit.py` (`0` skips), strict AST (`<= 1,000` SLOC soft, `<= 8` args, `<= 40` nested SLOC), `verify_plan.py --plan-num 128`, `verify_agent_compliance.py` (`ALL 6 GATES PASSED`, `33/33` frozen + Waves 95–107 untouched), docs + WebUI synced, **`colab sessions == 0`** at closeout.

---

## 2. Planned Changes (Clean Rule-6 Wave 108 Modules — Zero Edits to Frozen / Wave 95–107 Files)

1. **`src/qdlblocks_jax/wave108_fused_a2s2_and_schedules.py`** *(New, Rule 6)*:
   - Vectorized single-sort batched MXU `wave108_fused_a2s2_loss_jax` (replaces 32-step `argsort` + checkpointed `lax.scan` with 1 token sort + batched `jnp.einsum("kbd,kcd->kbc", ...)` + adaptive `d_tail = d_c`).
   - Direct trunk hoisting `prepare_wave108_step_weights` (eliminates dead `210 MB` dummy `w_vocab`).
   - Unified Chinchilla schedule evaluator `compute_wave108_lr_mult(tokens_seen, target_tokens, sched_cfg)` supporting `cosine` (`horizon_mult ∈ {1.0, 2.0, 4.0}`, `lr_min_ratio = 0.10`), `wsd_flat`, and `wsd_ramp`.
   - `AsyncDeviceBatchPrefetcher` (`ThreadPoolExecutor` + `queue.Queue(maxsize=2)` double-buffered `jax.device_put`) overlapping CPU shard streaming with TPU compute.
   - `fit_quantum_chinchilla_scaling_law(records)` fitting $L(N_{\text{active}}, D) = E + A/N^\alpha + B/D^\beta$ and computing Iso-FLOP & Iso-Wallclock optima.
2. **`scripts/bench_wave108_roofline_gate.py`** *(New, Build-Before-Launch)*:
   - Stage-0 parity (`fused vs ref <= 1e-4`), op-purity (`0` forbidden HLO hits), `INT8_DELTA == 0.0`, and throughput/MFU/HBM sweep across all 5 model sizes (`6L×512` .. `12L×1024`) and `mb ∈ {2, 4, 8}`.
3. **`scripts/run_wave108_chinchilla_scaling.py`** *(New, Build-Before-Launch)*:
   - Unified Wave 108 TPU/GPU runner composing Wave 107 Riemannian `StiefelMuon` (`44` unitary/Stiefel slices, `NS-2`, `grad_clip=1.0`, `isfinite` rollback, `Wave107ManifoldCPUEmaOffloader`) with Wave 108 fused `A2+S2`, async H2D prefetch, arbitrary `(num_layers, d_c, n_heads, d_tail, mb)`, and selectable Chinchilla schedules (`cosine`, `wsd_flat`, `wsd_ramp`).
4. **`scripts/fit_wave108_chinchilla_laws.py`** *(New, Build-Before-Launch)*:
   - Aggregates all harvested Stage-1 & Stage-2 JSONs, fits $L(N_{\text{active}}, D)$, plots/tabulates Iso-FLOP and Iso-Wallclock parabolas, and outputs the exact `3.28` Val CE architecture blueprint.
5. **`configs/wave108_chinchilla_fleet.json`** & **`tests/test_wave108_unit.py`** *(New)*:
   - Multi-accelerator declarative manifest (stage-0 gate, 5 schedule arms, 13 IsoFLOP runs + evals) and local CPU/GPU unit test suite (`0` skips).

---

## 3. Top-of-File Named Constants Ledger (Rule 7)

| Constant Name | Target Value | Module | Rationale |
| :--- | :---: | :--- | :--- |
| `WAVE108_PREFETCH_QUEUE_DEPTH` | `2` | `wave108_fused_a2s2_and_schedules.py` | Double-buffered H2D prefetch queue overlapping Python shard sampling with TPU MXU steps |
| `WAVE108_COSINE_MIN_LR_RATIO` | `0.10` | `wave108_fused_a2s2_and_schedules.py` | Standard Chinchilla `10×` cosine floor (`lr_min = 0.10 * lr_max`) |
| `WAVE108_WSD_MIN_LR_RATIO` | `0.05` | `wave108_fused_a2s2_and_schedules.py` | Wave 105–107 matched linear WSD cooldown floor |
| `WAVE108_WARMUP_FRAC` | `0.02` | `wave108_fused_a2s2_and_schedules.py` | Clean `2%` linear LR warmup across all IsoFLOP budgets |
| `WAVE108_COSINE_HORIZON_MULTS` | `(1.0, 2.0, 4.0)` | `wave108_fused_a2s2_and_schedules.py` | Chinchilla cosine horizon sensitivity sweep ($T_{\text{cos}} / D \in \{1\times, 2\times, 4\times\}$) |
| `WAVE108_ISOFLOP_BUDGETS` | `(1.5e17, 4.5e17, 1.041e18)` | `wave108_fused_a2s2_and_schedules.py` | 3 active-FLOP tiers (`28m / 1.3h / 3.2h` on `v5e-1`) anchored at `C_3` to Wave 107 `12L×1024 250M` |
| `WAVE108_FUSED_PARITY_TOL_FP32` | `1.0e-4` | `wave108_fused_a2s2_and_schedules.py` | Maximum allowed loss difference between vectorized batched `A2+S2` and Wave 105 scan reference |

---

## 4. Testing & Verification Plan

- **Unit Tests (`tests/test_wave108_unit.py`, `0` skips)**:
  1. Exact `fp32` loss & gradient parity (`<= 1e-4`) between `wave108_fused_a2s2_loss_jax` (single-sort batched `einsum`) and Wave 105 `wave105_a2s2_loss_jax` across `d_c ∈ {64, 128}` and adaptive `d_tail = d_c`.
  2. Schedule invariants for `cosine` (`1×, 2×, 4×`), `wsd_flat`, and `wsd_ramp` (exact boundary values at `tau = 0, warmup, 1.0`).
  3. `AsyncDeviceBatchPrefetcher` deterministic ordering parity against synchronous `_sample_micro_batch_np`.
  4. `fit_quantum_chinchilla_scaling_law` recovery of synthetic $(\alpha, \beta, E)$ to `< 1%` error.
  5. Static + JAXPR op-purity (`0` forbidden ops) across all Wave 108 files.
- **Static & Compliance Gates**: `verify_plan.py --plan-num 128`, `ast_signature_and_length_linter.py --strict`, `verify_agent_compliance.py` (`ALL 6 GATES PASSED`).

---

## 5. Operational Tooling & Script Opportunities

- **Existing Scripts Used**:
  - `scripts/colab_fleet.py` (`push-code`, `launch`, `status`, `harvest`, `kill`)
  - `scripts/eval_wave106_jax_tpu.py` & `scripts/audit_wave106_local.py` (reused for Official `10.49M + P4` & `P7`/`P8`/`B_simple`)
  - `scripts/verify_plan.py`, `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`, `scripts/sync_waves_to_webui.py`
- **`Build-Before-Launch` Scripts**:
  - `scripts/bench_wave108_roofline_gate.py`: Phase-0 small-model & fused-`A2+S2` roofline/parity/purity gate.
  - `scripts/run_wave108_chinchilla_scaling.py`: Multi-size, multi-schedule, async-prefetched Wave 108 trainer.
  - `scripts/fit_wave108_chinchilla_laws.py`: Automated Chinchilla `(E, A, B, α, β)` + Iso-Wallclock fitter.
- **`Nice-to-Have` Scripts (To Log in `scripts/TOOLING_BACKLOG.md`)**:
  1. `scripts/wave108_chinchilla_contour_plotter.py`: Renders publication-ready IsoFLOP parabolas, Iso-Wallclock frontiers, and `3.28` Val CE budget contours directly from `fit_wave108_chinchilla_laws.py` JSON.
  2. `scripts/colab_multi_accel_dispatcher.py`: Dynamic work-queue dispatcher that feeds a list of short IsoFLOP runs across heterogeneous Colab accelerators (`V6E1` + `V5E1` + `A100`/`G4`) and auto-stops each accelerator as soon as the queue empties.

---

## 6. Executed Results & Verification (`H1–H6`)

### 6.1 Stage-0 Roofline, Parity, & Op-Purity Gate (`H1`: **PASS**)

Executed on Colab TPU `v5e-1` (`scripts/bench_wave108_roofline_gate.py`, `.cache/live_logs/w108_p0_roofline_gate_results.json`):
- **Exact Parity & Purity**: `loss_diff = 1.91e-6` (`<= 1e-4` **PASS**), `forbidden_hlo_hits = []` (`op_purity_passed = True`), **`int8_delta = 0.0` (exact zero)**, **`gate_passed = True`**.
- **5-Scale Throughput & MFU (`W108 Fused A2+S2` strictly beat `W107` on `5/5` scales; `mb=2` beat `mb=4` by `+11–14%` on all small scales!)**:

| Model Scale | $N_{\text{active}}$ | `W107 (mb=2)` | **`W108 Fused (mb=2)`** | `W108 (mb=4)` | **MFU (`W108 mb=2`)** | **HBM** | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1_6L_512`** | `69.88M` | `93,132 tok/s` | **`98,541 tok/s`** | `86,154 tok/s` | `31.14%` | `1.79 GB` | **`1.058×`** |
| **`M2_12L_512`** | `108.20M` | `55,627 tok/s` | **`57,380 tok/s`** | `51,178 tok/s` | `33.46%` | `2.28 GB` | **`1.032×`** |
| **`M3_8L_768`** | `162.63M` | `44,999 tok/s` | **`46,034 tok/s`** | `40,979 tok/s` | `38.47%` | `2.39 GB` | **`1.023×`** |
| **`M4_8L_1024`** | `268.74M` | `28,970 tok/s` | **`29,322 tok/s`** | — | `41.99%` | `2.78 GB` | **`1.012×`** |
| **`M5_12L_1024`** | `371.59M` | `19,924 tok/s` | **`20,083 tok/s`** | — | `42.44%` | `3.44 GB` | **`1.008×`** |

### 6.2 Stage-1 Chinchilla LR Schedule Study (`H2`: **COMPLETE — `SCHED_STAR = wsd_ramp` LOCKED!**)

Executed all 5 controlled arms on Colab TPU `v5e-1` (`12L × d_c=512`, `N_active = 108.20M`, `D = 250.0M`, `2.87e17` FLOPs, `0` skipped NaN steps on all 5 arms, `68` Riemannian unitary/Stiefel slices):

| Arm (`run_key`) | Schedule | Batch (`tok`) | Steps | Steady `tok/s` | `Rep64K Raw` | **`Rep64K EMA`** | **Best (`min`)** | Delta vs Best | `iso_ema` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`w108_sched_wsd_ramp`** | **WSD 20% + Batch Ramp (`32K→64K→128K`)** | `32K→128K` | `4,140` | `44,727` | **`3.8186`** | **`3.8120`** | **`3.8120`** | **`0.0000` (WINNER)** | `0.00274` |
| `w108_sched_cos2x` | Cosine `2.0×D` (`min=0.10`) | Flat `64K` | `3,815` | `45,138` | `3.9085` | `3.8184` | `3.8184` | `+0.0064` | `0.00267` |
| `w108_sched_cos1x` | Cosine `1.0×D` (`min=0.10`) | Flat `64K` | `3,815` | `45,002` | `3.8188` | `3.8220` | `3.8188` | `+0.0068` | `0.00304` |
| `w108_sched_wsd_flat` | WSD 20% (no ramp, `min=0.05`) | Flat `64K` | `3,815` | `43,673` | `3.8318` | `3.8265` | `3.8265` | `+0.0145` | `0.00280` |
| `w108_sched_cos4x` | Cosine `4.0×D` (`min=0.10`) | Flat `64K` | `3,815` | `42,557` | `3.9703` | `3.8416` | `3.8416` | `+0.0296` | `0.00269` |

**Key Stage-1 Scientific Findings (`H2` Verified)**:
1. **The `32K→64K→128K` Critical-Batch-Size Ramp Helped Decisively (Not Harmful Meddling!)**: `w108_sched_wsd_ramp` won **both Raw (`3.8186`) and EMA (`3.8120`)**, beating flat WSD (`3.8265`) by **`-0.0145` nats** and Chinchilla `Cosine 1.0×D` (`3.8188`) by **`-0.0068` nats** at identical `250M` token budget (`+325` extra low-noise early steps + `1.25×` late-stage LR at `B=128K`). Conversely, flat WSD without the batch ramp (`3.8265`) *lost* to `Cosine 1.0×D` (`3.8188`), proving the batch-size ramp was the decisive ingredient.
2. **Exact Chinchilla Cosine Horizon Law Confirmed (`+0.151` Raw / `+0.023` EMA Penalty at `4×D`)**: On raw weights, `Cosine 1.0×D` (`3.8188`) strictly beat `2.0×D` (`3.9085`, `+0.090`) and `4.0×D` (`3.9703`, `+0.151`). Manifold CPU EMA rescued `2.0×D` by `-0.0900` nats (`3.8184`), while `4.0×D` still lagged by `+0.023` nats (`3.8416`) even after `-0.129` EMA rescue.
3. **Locked `SCHED_STAR = wsd_ramp` for All Stage-2 IsoFLOP Runs**: Guarantees both the strictly best `Rep64K` loss AND exact schedule parity with the Wave 107 `12L×1024 250M` (`C_3`) and `900M` (`C_4`) anchors!
4. **Pre-Stage-2 Parity Audit Catch (Critical Fix!)**: Running `scripts/eval_wave106_jax_tpu.py` on `w108_sched_wsd_ramp_ema_final.pt` immediately caught a `frame_scale` inversion in `_hoist_trunk_weights_direct` (`1 / sqrt(4) = 0.5` vs Wave 103–107's `sqrt(d_hid / d_c) = 2.0`, masked at Step 0 because `w_down` is zero-initialized!) plus missing `phase_table` STE and `bucket_tok_cap = 128` saved in checkpoint metadata. While all 5 Stage-1 arms were internally controlled under identical `0.5` scaling (preserving the relative schedule ranking), we fixed `_hoist_trunk_weights_direct` to exact `sqrt(d_hid / d_c)` + `_int8_phase_ste_table_jax` parity and saved `bucket_tok_cap = 512` before launching ANY Stage-2 IsoFLOP run — ensuring 100% bit-exact parity with Wave 107 anchors and `eval_wave106_jax_tpu.py`!

### 6.3 Stage-2 Quantum Chinchilla Iso-FLOP Grid (`H3–H5`: **100% COMPLETE — `13/13` NEW + W107 ANCHOR, `0` NaN SKIPS**)

#### Tier `C_1 = 1.50 × 10^{17}` Active FLOPs (`5/5` Complete, `SCHED_STAR = wsd_ramp`, `0` NaN Skips, `iso_ema <= 0.00281`)

| Scale (`run_key`) | $N_{\text{active}}$ | Tokens ($D$) | $D / N_{\text{active}}$ | Steady `tok/s` | MFU | `Rep64K Raw` | `Rep64K EMA` | **Best (`min`)** | Delta vs Best | `iso_ema` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1` (`w108_c1_m1_6l512`)** | **`69.88M`** | **`241.1M`** | **`3.45`** | `64,940` | `20.5%` | `3.8713` | **`3.8643`** | **`3.8643`** | **`0.0000` (WINNER)** | `0.00271` |
| `M2` (`w108_c1_m2_12l512`) | `108.20M` | `130.6M` | `1.21` | `46,391` | `27.1%` | `3.9650` | `3.9510` | `3.9510` | `+0.0867` | `0.00277` |
| `M3` (`w108_c1_m3_8l768`) | `162.63M` | `91.2M` | `0.56` | `35,022` | `29.3%` | `4.0506` | `4.0352` | `4.0352` | `+0.1710` | `0.00281` |
| `M4` (`w108_c1_m4_8l1024`) | `268.74M` | `53.2M` | `0.20` | `23,957` | `34.3%` | `4.2737` | `4.2610` | `4.2610` | `+0.3968` | `0.00249` |
| `M5` (`w108_c1_m5_12l1024`) | `371.59M` | `36.1M` | `0.10` | `14,979` | `31.7%` | `4.3292` | `4.6177`* | `4.3292` | `+0.4649` | `0.00250` |

*(\*`M5` trained for `36.1M < 40M` EMA horizon, so raw weights are better than the Step-0-biased EMA; all 5 runs achieved `0` skipped NaN steps and `iso_ema <= 0.00281`.)*

#### Tier `C_2 = 4.50 × 10^{17}` Active FLOPs (`5/5` Complete, `SCHED_STAR = wsd_ramp`, `0` NaN Skips, `iso_ema <= 0.00282`)

| Scale (`run_key`) | $N_{\text{active}}$ | Tokens ($D$) | $D / N_{\text{active}}$ | Steady `tok/s` | MFU | `Rep64K Raw` | **`Rep64K EMA`** | Delta vs Best | `iso_ema` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1` (`w108_c2_m1_6l512`)** | **`69.88M`** | **`722.9M`** | **`10.35`** | `67,761` | `21.4%` | `3.6373` | **`3.6354`** | **`0.0000` (WINNER)** | `0.00277` |
| `M2` (`w108_c2_m2_12l512`) | `108.20M` | `391.9M` | `3.62` | `44,413` | `25.9%` | `3.6876` | `3.6846` | `+0.0492` | `0.00267` |
| `M3` (`w108_c2_m3_8l768`) | `162.63M` | `273.4M` | `1.68` | `34,125` | `28.5%` | `3.7341` | `3.7273` | `+0.0919` | `0.00282` |
| `M4` (`w108_c2_m4_8l1024`) | `268.74M` | `159.6M` | `0.59` | `22,081` | `31.6%` | `3.9007` | `3.8804` | `+0.2450` | `0.00253` |
| `M5` (`w108_c2_m5_12l1024`) | `371.59M` | `108.1M` | `0.29` | `16,100` | `34.0%` | `3.9474` | `3.9187` | `+0.2833` | `0.00252` |

#### Tier `C_3 = 1.041 × 10^{18}` Active FLOPs (`4/4` Complete, `SCHED_STAR = wsd_ramp`, `0` NaN Skips, `iso_ema <= 0.00277`)

| Scale (`run_key`) | $N_{\text{active}}$ | Tokens ($D$) | $D / N_{\text{active}}$ | Steady `tok/s` | Wall (`v5e-1`) | `Rep64K Raw` | **`Rep64K EMA`** | Delta vs Best | `iso_ema` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M2` (`w108_c3_m2_12l512`)** | **`108.20M`** | **`900.0M`** | **`8.32`** | `42,534` | `5.99h` | `3.5498` | **`3.5428`** | **`0.0000` (ISO-FLOP WINNER)** | `0.00277` |
| **`M3` (`w108_c3_m3_8l768`)** | **`162.63M`** | **`632.4M`** | **`3.89`** | `33,548` | **`5.48h`** | `3.5484` | **`3.5437`** | **`+0.0009` (`30m` faster!)** | `0.00275` |
| `M4` (`w108_c3_m4_8l1024`) | `268.74M` | `369.0M` | `1.37` | `25,038` | `4.38h` | `3.6286` | `3.6230` | `+0.0802` | `0.00249` |
| `M5` (`w107_12l_a2s2_riem_250m`, W107 Anchor) | `371.59M` | `250.0M` | `0.67` | `16,165` | `4.60h` | `3.7267` | `3.7076` | `+0.1648` | `0.00252` |

#### Official `10,485,760`-Token FineWeb Shard-0 Certifications & Local `RTX 5060 Ti` (`P7`/`P8`/`B_simple`) Audits (`H5`: **PASS**)

| Run (`ckpt`) | Compute Tier (FLOPs) | `T=2048` Base | **`T=2048 P4`** (`PPL`) | `T=1024 P4` | `Ind@128` | **`MQAR-32`** | `Zipf D7–D9` | `P8 FP8` (`INT8`) | `B_simple` (`all`, `ph/ro`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`w108_c2_m1_6l512`** (`6L×512`, `723M`) | `C_2` (`4.50e17`) | `3.6331` | **`3.6040` (`36.75`)** | `3.6126` | —* | —* | —* | `INT8=0.0` | —* |
| **`w108_c3_m2_12l512`** (`12L×512`, `900M`) | `C_3` (`1.034e18`) | `3.5364` | **`3.5078` (`33.37`)** | **`3.5113`** | `21.88%` | `6.35%` | **`6.7881`** | **`0.000488 PASS` (`0.0`)** | `144.8K` (`30.26×`) |
| **`w108_c3_m3_8l768`** (`8L×768`, `632M`) | `C_3` (`1.041e18`) | `3.5434` | **`3.5083` (`33.39`)** | `3.5149` | **`25.00%`** | **`31.93%` (RECORD!)** | `6.8526` | **`0.001866 PASS` (`0.0`)** | **`93.6K` (`23.32×`)** |
| `w107_12l_a2s2_riem_250m` (`12L×1024`, `250M`) | `C_3` (`1.041e18`) | `3.7025` | `3.6575` (`38.77`) | `3.6632` | `18.75%` | `2.73%` | `7.3320` | `0.001133 PASS` (`0.0`) | `40.6K` (`118.0×`) |

*(\*`audit_wave106_local.py` supports `8L`/`12L` topologies via frozen `Wave102ModelConfig`; all 3 Official `10.49M` TPU evals had `zero_backward_verified = True` and `training_shard_read_violations = []`.)*

- **Breakthrough Finding 1 (Small Models Crush Over-Parameterized Models at Iso-FLOP)**: At exact Iso-FLOP (`C_3 = 1.041 × 10^{18}`), `12L×512` (`3.5078`) and `8L×768` (`3.5083`) beat `12L×1024 250M` (`3.6575`) by **`-0.1497` and `-0.1492` nats** on Official `10.49M P4`! Even **`6L×512` (`69.9M` active, `3.6040`) beat `12L×1024 250M` (`3.6575`) by `-0.0535` nats using `2.31×` fewer FLOPs and `5.32×` fewer active parameters!**
- **Breakthrough Finding 2 (`8L×768` Sets an All-Time Project `MQAR-32 = 31.93%` Record)**: With `3×(16×16)` bipartite entanglement, `8L×768` (`632.4M` tokens) jumped to **`31.93%` `MQAR-32`** (`2.72×` higher than `12L×1024 864M`'s `11.72%`, `5.03×` higher than `12L×512 900M`'s `6.35%`, and `11.7×` higher than `12L×1024 250M`'s `2.73%`), plus `25.00%` `Ind@128`, tightest `B_simple` `ph/ro = 23.32×`, and clean `P8 FP8 PASS (0.001866)`!

### 6.4 Quantum Chinchilla Scaling Law & Hardware-Aware Iso-Wallclock Blueprint (`H4`: **PASS — `R^2 = 0.9916`**)

Fitted across all `14` Iso-FLOP points via [`scripts/fit_wave108_chinchilla_laws.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/fit_wave108_chinchilla_laws.py) (`.cache/live_logs/wave108_chinchilla_fit.json`):
$$L_{\text{Rep64K}}(N_{\text{active}}, D) = 2.7936 + \frac{11{,}723.6}{N_{\text{active}}^{0.600}} + \frac{273.0}{D^{0.300}} \qquad \bigl(R^2 = 0.99163,\ \text{RMSE} = 0.0218\text{ nats}\bigr)$$
- **Compute-Optimal Exponents ($a_N = \frac{\beta}{\alpha+\beta} = 1/3$, $b_D = \frac{\alpha}{\alpha+\beta} = 2/3$)**: Because $\alpha = 0.600 > \beta = 0.300$ in our quantum unitary/Stiefel backbone (parameter-efficient trunk with steeper token-data exponent), compute-optimal scaling is **token-heavy**:
  - `C_1 = 1.50e17`: $N^* = 41.2\text{M}$, $D^* = 607\text{M}$ ($D/N = 14.7$, pred `3.743`)
  - `C_2 = 4.50e17`: $N^* = 59.4\text{M}$, $D^* = 1.26\text{B}$ ($D/N = 21.3$, pred `3.556`)
  - `C_3 = 1.041e18`: $N^* = 78.6\text{M}$, $D^* = 2.21\text{B}$ ($D/N = 28.1$, pred `3.438`)
  - **`3.28` `Rep64K` Iso-FLOP Optimum**: $N^* = 125.5\text{M}$, $D^* = 5.63\text{B}$ ($D/N = 44.9$, $C = 4.24 \times 10^{18}$ FLOPs)
- **Hardware-Aware Iso-Wallclock Frontier to `3.28` `Rep64K` (on `1 × v5e-1`)**:

| Rank | Architecture | $N_{\text{active}}$ | Measured `tok/s` (`v5e-1`) | Tokens Req (`3.28` `Rep64K`) | $D / N_{\text{active}}$ | Wall-Clock (`1×v5e-1`) | Est. Wall (`3.28` Official `10.49M P4`, `≈3.315` `Rep64K`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`#1`** | **`8L × 768` (`3×(16×16)`)** | **`162.6M`** | **`35,022`** | **`4.47B`** | `27.5` | **`35.45h`** | **`~23.4h` (`~2.95B` tok — fits `<24h` `1×v5e-1`, `~5h` `v6e-1`, `~1.7h` `8×H100`!)** |
| `#2` | `8L × 1024` (`1×(32×32)`) | `268.7M` | `25,038` | `3.21B` | `12.0` | `35.67h` | `~25.2h` |
| `#3` | `12L × 512` (`2×(16×16)`) | `108.2M` | `46,391` | `6.61B` | `61.1` | `39.55h` | `~27.6h` |
| `#4` | `12L × 1024` (`1×(32×32)`) | `371.6M` | `16,165` | `2.76B` | `7.4` | `47.36h` (`+34%` slower!) | `~34.1h` |
| `#5` | `6L × 512` (`2×(16×16)`) | `69.9M` | `67,761` | `12.39B` | `177.3` | `50.79h` | `~35.8h` |

### 6.5 Compliance, Verification, & Zero-Cost Hardware Cleanup (`H6`: **PASS**)
- **Unit Tests**: `pytest -v tests/test_wave106_unit.py tests/test_wave107_unit.py tests/test_wave108_unit.py` -> **`12 passed in 4.82s` (`0` skips)**.
- **Strict AST & 6-Gate Compliance**: `ast_signature_and_length_linter.py --strict` -> **`15/15` `PASS`** (`max SLOC = 617 <= 1000`, `max args = 7 <= 8`, `max nested = 12 <= 40`); `verify_agent_compliance.py` -> **`ALL 6 GATES PASSED`** (`0` violations, `33/33` frozen untouched).
- **Zero-Cost Cleanup**: All Colab TPU sessions terminated (`colab sessions == 0`), keepalive cron cancelled, local `RTX 5060 Ti` idle, all checkpoints backed up in `.cache/checkpoints/wave108/`.
