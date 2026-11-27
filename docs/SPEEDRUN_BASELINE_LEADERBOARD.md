# QuantumDLBlocks Standardized FineWeb Speedrun Baseline Leaderboard (`Milestone M2` / `F4`–`F7`)

> **Benchmark Standard**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE $V = 50{,}257$), `seq_len = 1024`, strict **zero-data-peek Step-0 legality** (`zero_data_peek_verified = True`, `0` training-shard reads prior to Step 0), `Rep64K` stratified mid-run screening (`MAX_ALLOWED_REP64K_BIAS_NATS <= 0.005`), and canonical **Official `10,485,760`-token (`10 * 2^20`) Shard-0 Validation Cross-Entropy** (`fineweb_val_000000.bin`).
>
> **Hardware Attribution Notice**: Primary Colab `1×G4` (`RTX PRO 6000 Blackwell`) and `1×H100` returned `503 Service Unavailable` during execution, and the local `RTX 5060 Ti 16 GB` was reserved for concurrent Wave 91 wrap-up. In accordance with `R2` and `R5` fallback rules, **both** the empirical `Modded-NanoGPT` classical anchor and all quantum baselines in this leaderboard were measured on identical **`1×NVIDIA A100-SXM4-80GB`** Colab fallback hardware (`configs/m2_speedrun_g4_fleet.json` preserved untouched; fallback manifest in `.cache/m2_speedrun_a100_fleet.json`).
>
> **Strict Measurement vs. Projection Separation**: Section 1 reports **measured** `1×A100-SXM4-80GB` wall-clock times and metrics. Section 2 reports **analytical `8×H100` projections** (`Roofline8xH100Projector`) anchored to the empirical `A100` classical baseline and the `0.665 min` (`475M`-token) `Modded-NanoGPT` record — projected numbers are never presented as measured.

---

## 1. [MEASURED — `1×NVIDIA A100-SXM4-80GB` Colab Fallback] Speedrun Leaderboard

### 1.1 Time-to-Target Official `10.49M` FineWeb Shard-0 Val CE (`< 4.5, < 4.0, < 3.5, < 3.28`)

| Model (`Adapter`) | Arch (`Active / Total Params`) | `Zero-Peek` | Steady `tok/s` (`Avg`) | `< 4.5` (`Wall / Tok`) | `< 4.0` (`Wall / Tok`) | `< 3.5` | `< 3.28` | Best `10.49M` CE (`Top-1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`classical_modded_anchor`** (`CompiledLeaderboardClassicalGPT`) | `12L d=768`, `BF16`, `B=65536`, `mb=16` (`121.21M / 275.74M`) | `True` (`diff=0.0`) | **`180,170.0`** (`156,329.9`) | **`3.36m` / `24.18M`** (`4.4590`) | **`7.09m` / `64.49M`** (`3.9829`) | `unreached_within_budget` (best `3.9829` `10M` / `3.8777` `64K` @ `80.02M`) | `unreached_within_budget` (best `3.9829` `10M` @ `64.49M` / `3.8777` `64K` @ `80.02M`) | **`3.9829`** (`32.33%`) |
| **`w88_w85_ketflow_quantum`** (`Wave88KetFlowSpeedrunAdapter`) | `6L d_c=256`, `ve=2`, `B=16384`, `mb=4` (`51.75M / 128.99M`) | `True` (`diff=0.0`) | **`49,976.6`** (`36,940.4`) | `unreached_within_budget` (best `4.6020` @ `24.58M`, `11.09m`) | `unreached_within_budget` (best `4.6020` @ `24.58M`) | `unreached_within_budget` (best `4.6020` @ `24.58M`) | `unreached_within_budget` (best `4.6020` @ `24.58M`) | **`4.6020`** (`27.52%`) |
| **`w90a_q1_unitary_born`** (`Wave90DeepQuantumSpeedrunAdapter`) | `6L d_c=128`, `Q1 Unitary`, `B=16384`, `mb=4` (`18.07M / 56.66M`) | `True` (`diff=0.0`) | **`28,118.7`** (`28,038.6`) | `unreached_within_budget` (best `5.3410` @ `24.58M`, `14.61m`) | `unreached_within_budget` (best `5.3410` @ `24.58M`) | `unreached_within_budget` (best `5.3410` @ `24.58M`) | `unreached_within_budget` (best `5.3410` @ `24.58M`) | **`5.3410`** (`19.67%`) |
| **`w91_qubit_ensemble_10l`** (`QubitEnsembleSpeedrunAdapter`) | `10L 1:4 24×16`, `chi=2`, `B=16384`, `mb=4` (`65.36M / 91.12M`) | `True` (`diff=0.0`) | **`3,093.7`** (`3,079.4`) | `unreached_within_budget` (best `5.6579` @ `3.70M`, `20.04m`) | `unreached_within_budget` (best `5.6579` @ `3.70M`) | `unreached_within_budget` (best `5.6579` @ `3.70M`) | `unreached_within_budget` (best `5.6579` @ `3.70M`) | **`5.6579`** (`20.79%`) |

*Notes on Excluded/Historical Baselines & `1×G4` Reference Context*:
- **`parseval_mup_coldstart`** (`ParsevalMuPNGramSpeedrunGPT` `6L d=256`, `zero_peek=True`, `Step 0 Rep64K CE = 11.3021`): Excluded from `A100` table because `fused_fp8_or_bf16_chunk_gemm` invokes `torch._scaled_mm`, which raised `RuntimeError: torch._scaled_mm is only supported on CUDA devices with compute capability >= 9.0 or 8.9` on `A100` (`sm_80`). Re-probing `1×G4` after Wave 91 wrap-up still returned `503 Service Unavailable`.
- **Verified `1×G4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`) Wave 91 Post-Pivot Reference (`w91_h3_v8_pf_opt_10l_1_4_g4`)**:
  - `10L 1:4 24×16 chi=2`, `91.12M` total / `60.48M` active dense, `16.384M` tokens (`T=1024`), `zero_data_peek_verified = True`: **`4.8262` Official `10.49M` Val CE** (`124.73` PPL, `25.89%` Top-1), **`6,898.7` steady / `6,900.6` avg `tok/s`**, `41.1847 min`, `22,637.29 MiB` peak VRAM, `Q4_HEALTHY_ENTANGLED` (`.cache/live_logs/w91_h3_v8_pf_opt_10l_1_4_g4_results.json`).
  - Prior Wave 91 `1×G4` points (`docs/SESSION_WRAPUP_QUBIT_ENSEMBLE_ENTANGLED_LM.md`): `w91_h3_v7_purloss_10l_1_4` (`16.384M`, `T=1024`, `5,007.2 tok/s`) = `4.8502` Official `10.49M` Val CE (`55.59m`), and `w91_pb_12l_1_2_t2048_24m_uqkv` (`24.576M`, `T=2048`, `3,876.4 tok/s`) = `4.8114` Official `10.49M` Val CE.

### 1.2 Measured Compute, Roofline Telemetry, & Step Budgets (`1×A100-SXM4-80GB`)

| Model | Roofline Regime | Step (`ms`) | `Achieved TFLOP/s` | `MFU` (`BF16 312 TF`) | Arith. Intensity (`Ridge 153.0`) | Total Train Compute (`TFLOPs`) | Train Wall (`min`) | Eval Wall (`s`) | Peak VRAM (`GiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`classical_modded_anchor`** | `compute_bound` | `363.75` | **`138.930`** | **`0.44529`** (`44.5%`) | `3,216.5` | `58,195.0` | `8.53` | `123.6` | `10.30` |
| **`w88_w85_ketflow_quantum`** | `launch_bound` | `327.83` | `17.404` | `0.05578` (`5.58%`) | `2,308.2` | `7,630.7` | `11.09` | `119.1` | `5.43` |
| **`w90a_q1_unitary_born`** | `launch_bound` | `582.67` | `3.014` | `0.00966` (`0.97%`) | `1,744.8` | `2,664.0` | `14.61` | `94.7` | `6.00` |
| **`w91_qubit_ensemble_10l`** | `launch_bound` | `5,295.85` | `2.330` | `0.00747` (`0.75%`) | `2,851.9` | `1,452.1` | `20.04` | `716.0` | `20.75` |

*Key Diagnostic Takeaway for Tracks A & B (`M3` / `M4`)*:
- `classical_modded_anchor` operates at `44.5%` BF16 MFU (`138.93 TFLOP/s`), whereas `w91_qubit_ensemble_10l` (`0.75%` MFU, `3,093.7 tok/s`) and `w90a_q1_unitary_born` (`0.97%` MFU, `28,118.7 tok/s`) are strongly **`launch_bound`** (high arithmetic intensity `> 1,700` FLOP/byte, dominated by small-kernel dispatch and sequential MPS/Householder launches).
- `w88_w85_ketflow_quantum` achieves **`16.2×` higher throughput** (`49,976.6` vs. `3,093.7 tok/s`) and reaches **`4.6020` Official `10.49M` Val CE** in just `11.09 min` (`24.58M` tokens), establishing the fastest pre-Track-A quantum baseline on `A100`.

---

## 2. [PROJECTED — ANALYTICAL `8×H100 SXM5` / NOT MEASURED] Roofline & NVLink 4.0 Projections

All projections below are computed analytically by `src/qdlblocks/benchmarks/roofline_h100_projector.py` (`project_single_gpu_to_8xh100`), anchored directly to the measured `1×A100-SXM4-80GB` `classical_modded_anchor` (`180,170.0 tok/s`, `363.75 ms` step) against the empirical `Modded-NanoGPT` `8×H100` FP8 speedrun record:
- **Empirical Anchor Reference**: `0.665 min` (`475.0M` tokens = `11,904,761.9 tok/s` cluster throughput)
- **Empirical `8×H100 / 1×A100` Anchor Ratio**: **`66.08×`** (`calibration_factor = 0.97722`)
- **Why Launch-Bound Models Scale `~7.6×–11.2×` (Not `66×`)**: `Roofline8xH100Projector` preserves each model's measured `launch_floor_ms` scaled by `launch_dispatch_speedup_to_h100_band = (0.95, 1.15, 1.40)` for `A100-SXM4-80GB → H100-SXM5` alongside NVLink 4.0 (`450 / 700 / 900 GB/s`) `DistStiefelMuon` `PolarExpress` + all-reduce overlap.

### 2.1 Sensitivity Bands (`Pessimistic / Blocking` vs. `Nominal / Bucketed` vs. `Optimistic / Layer-Pipelined`)

| Model | Measured `1×A100` (`tok/s`) | `Pessimistic` `8×H100` (`blocking`, `450 GB/s`) | `Nominal` `8×H100` (`bucketed`, `700 GB/s`) | `Optimistic` `8×H100` (`layer_pipelined`, `900 GB/s`) | Projected `< 4.5` (`Nom. min`) | Projected `< 4.0` (`Nom. min`) | Projected `475M` Wall (`Pess / Nom / Opt min`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`classical_modded_anchor`** (`BF16`) | `180,170.0` | `1,425,584 tok/s` (`7.91×`) | **`1,761,310 tok/s`** (`9.78×`) | `2,151,198 tok/s` (`11.94×`) | **`0.2288m`** (`24.18M`) | **`0.6102m`** (`64.49M`) | `5.55m / 4.49m / 3.68m` |
| **`w88_w85_ketflow_quantum`** | `49,976.6` | `379,843 tok/s` (`7.60×`) | **`461,600 tok/s`** (`9.24×`) | `561,958 tok/s` (`11.24×`) | `unreached` (`4.6020` @ `24.6M`) | `unreached` | `20.84m / 17.15m / 14.09m` |
| **`w90a_q1_unitary_born`** | `28,118.7` | `213,591 tok/s` (`7.60×`) | **`258,748 tok/s`** (`9.20×`) | `314,930 tok/s` (`11.20×`) | `unreached` (`5.3410` @ `24.6M`) | `unreached` | `37.06m / 30.60m / 25.14m` |
| **`w91_qubit_ensemble_10l`** | `3,093.7` | `23,522 tok/s` (`7.60×`) | **`28,482 tok/s`** (`9.21×`) | `34,683 tok/s` (`11.21×`) | `unreached` (`5.6579` @ `3.7M`) | `unreached` | `336.57m / 277.95m / 228.26m` |

*Note*: `classical_modded_anchor` was profiled in `BF16` (`uses_fp8 = False`, preserving its `201.8 ms` `1×A100` launch floor), so `Roofline8xH100Projector` projects `9.78×` (`4.49m` for `475M`), whereas the `0.665m` (`66.08×`) empirical speedrun anchor assumes `FP8` + fused `torch.compile` step execution (`t_launch = 0`).

### 2.2 NVLink 4.0 All-Reduce & `DistStiefelMuon` Overlap Sensitivity (Nominal `700 GB/s`)

| Model | `H100` Global Batch | `blocking` Step (`Comm+Opt ms`) | `bucketed` Step (`Comm+Opt ms`) | `layer_pipelined` Step (`Comm+Opt ms`) | `475M` Wall (`blocking / bucketed / pipelined`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`classical_modded_anchor`** | `524,288` | `298.99 ms` (`5.42 ms`) | `297.67 ms` (`4.11 ms`) | `295.53 ms` (`1.96 ms`) | `4.51m / 4.49m / 4.46m` |
| **`w88_w85_ketflow_quantum`** | `131,072` | `284.53 ms` (`2.03 ms`) | `283.95 ms` (`1.45 ms`) | `283.67 ms` (`1.17 ms`) | `17.19m / 17.15m / 17.13m` |
| **`w90a_q1_unitary_born`** | `131,072` | `506.78 ms` (`0.90 ms`) | `506.56 ms` (`0.68 ms`) | `506.55 ms` (`0.66 ms`) | `30.61m / 30.60m / 30.59m` |
| **`w91_qubit_ensemble_10l`** | `131,072` | `4,602.30 ms` (`2.77 ms`) | `4,601.91 ms` (`2.38 ms`) | `4,600.39 ms` (`0.86 ms`) | `277.98m / 277.95m / 277.86m` |

---

## 3. Wave 95 (`FatQuantumSpeedrunGPT`, `EXPERIMENT_PLAN_115.md`) — `[MEASURED — 1×RTX 5060 Ti 16 GB]` & `[PROJECTED — 8×H100]`

> **Milestone**: First pure-quantum, zero-data-peek (`zero_data_peek_verified = True`), `0`-`complex64`, `0`-forbidden-op-trunk architecture in `QuantumDLBlocks` to achieve **`compute_bound` `54.9%–59.5%` BF16 MFU** (exceeding `classical_modded_anchor`'s `56.59%` on identical `RTX 5060 Ti` silicon) and **certify both `< 4.5` AND `< 4.0` Official `10.49M` FineWeb Shard-0 Val CE** (`3.9949` @ `65.54M` tokens, within `+0.012` nats of `classical_modded_anchor`'s `3.9829` @ `64.49M`!).

### 3.1 `[MEASURED — 1×NVIDIA GeForce RTX 5060 Ti 16 GB]` Wave 95 Phase-1 FineWeb Speedruns (`B = 65,536`, `mb = 8`, `seq_len = 1024`)

| Model (`run_key`) | Arch (`Active / Total Params`) | `Zero-Peek` | Regime (`MFU`) | Steady `tok/s` | `< 4.5` (`Wall / Tok`) | `< 4.0` (`Wall / Tok`) | Final `10.49M` CE (`Top-1`) | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`w95_unlooped_12l_d512`** | `12L d_c=512`, `BF16` (`193.68M / 200.25M`) | `True` (`0.0`) | `compute_bound` (**`57.80%`**) | `24,273.4` | **`22.61m` / `32.77M`** (`4.4640`) | **`45.11m` / `65.54M`** (`3.9949`) | **`3.9949`** (`32.12%`) | `7.38 GiB` |
| **`w95_unlooped_12l_d384`** | `12L d_c=384` (iso-`768`), `BF16` (`124.90M / 131.44M`) | `True` (`0.0`) | `compute_bound` (**`54.89%`**) | **`36,769.9`** | **`16.57m` / `32.77M`** (`4.4819`) | `unreached` (`4.0930` @ `65.54M`) | **`4.0930`** (`31.18%`) | `5.60 GiB` |
| **`w95_looped_k3_d512`** | `Prelude(1)+Core(3)^3+Coda(1)`, `d_c=512` (`118.97M / 125.54M`) | `True` (`0.0`) | `compute_bound` (**`58.67%`**) | `26,257.2` | **`20.92m` / `32.77M`** (`4.4445`) | `unreached` (`32.77M` budget) | **`4.4445`** (`28.24%`) | `6.66 GiB` |
| **`w95_unlooped_12l_d512_int8tied`** | `12L d_c=512`, `int8`-tied readout (`143.22M / 149.79M`) | `True` (`0.0`) | `compute_bound` | `23,074.4` | `unreached` (`16.38M` screen) | `unreached` (`16.38M` screen) | **`4.6411`** (`27.30%` @ `16.38M`) | `7.39 GiB` |

*Key Wave 95 Insights*:
- **Phase-0 Silicon MFU Gate (`.cache/w95_phase0_mfu_gate_final.json`)**: On identical `RTX 5060 Ti` (`58.0 TF` BF16 spec, `49.92 TF` bare `cuBLAS`), `fat_quantum_12l_unlooped_bf16` hits **`58.63%`** BF16 MFU (`0` Dynamo graph breaks, `4.28%` opt) and `fat_quantum_k3_looped_bf16` hits **`59.54%`** BF16 MFU (`0` breaks, `2.03%` opt), **beating `classical_modded_anchor`'s `56.59%`** (`42,568.1 tok/s`, `4.46%` opt).
- **`int8`-Tied Fat Readout (`w95_unlooped_12l_d512_int8tied`)**: Materializing the `50,304 × 1024` readout directly from the lossless `int8` $S^1$ phase table saves `50.46M` parameters (`-103 MB` weights) and improves `8.192M`-token iso-plateau `Rep64K CE` by **`-0.1378` nats** (`5.2040` vs `5.3418` untied), reaching `4.6411` Official `10.49M` Val CE in `11.99 min`.

### 3.2 `[PROJECTED — ANALYTICAL 8×H100 SXM5 / NOT MEASURED]` Wave 95 `Roofline8xH100Projector` Bands

| Model (`run_key`) | Measured `1×5060 Ti` (`tok/s`) | `Pessimistic` `8×H100` (`450 GB/s`) | `Nominal` `8×H100` (`700 GB/s`) | `Optimistic` `8×H100` (`900 GB/s`) | Projected `475M` Wall (`Pess / Nom / Opt min`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`w95_unlooped_12l_d384`** | `36,769.9` | `578,947 tok/s` (`15.75×`) | **`765,561 tok/s`** (`20.82×`) | `999,285 tok/s` (`27.18×`) | `13.67m / 10.34m / 7.92m` |
| **`w95_unlooped_12l_d512`** | `24,273.4` | `400,310 tok/s` (`16.49×`) | **`528,700 tok/s`** (`21.78×`) | `690,340 tok/s` (`28.44×`) | `19.78m / 14.97m / 11.47m` |
| **`w95_looped_k3_d512`** | `26,257.2` | `440,602 tok/s` (`16.78×`) | **`581,918 tok/s`** (`22.16×`) | `757,562 tok/s` (`28.85×`) | `17.97m / 13.60m / 10.45m` |
| **`w95_unlooped_12l_d512_int8tied`** | `23,074.4` | `515,646 tok/s` (`22.35×`) | **`676,299 tok/s`** (`29.31×`) | `874,439 tok/s` (`37.90×`) | `15.35m / 11.71m / 9.05m` |

### 3.3 `[MEASURED — 1×RTX 5060 Ti]` Wave 95 Phase-2 Stage-2 DiffusionGemma `AR -> Joint AR+BD` Transfer
Initialized from `w95_unlooped_12l_d512_ckpt.pt` (`3.9949` Official `10.49M` AR Val CE), `8.39M` Stage-2 tokens (`12.8%` budget, `B = 16`, `use_nelbo_weight = True`):
- **`w95_stage2_bd_absorbing`** (`[MASK] = 50257`, `13.02 min`): Official `10.49M` AR = **`4.1116`** (`30.80%` Top-1), fair `t = 0.90` denoising NLL = **`9.7938 -> 6.4808`** (`-3.3130` nats, Top-1 `2.23% -> 10.10%`), KV-cached `s = 8` parallel block decode = **`43.5 vs 18.9 tok/s` (`2.31×` speedup)**!
- **`w95_stage2_bd_uniform`** (`11.55 min`): Official `10.49M` AR = **`4.0896`** (`30.86%` Top-1), fair `t = 0.90` denoising NLL = **`10.1106 -> 6.9560`** (`-3.1546` nats), KV-cached `s = 8` parallel block decode = **`43.7 vs 26.0 tok/s` (`1.68×` speedup)**!

---

## 4. Exact Harvested Artifact Paths

- **Wave 95 Phase 0 / 1 / 2 Artifacts**:
  - Phase-0 MFU Gate: `/home/festivity/agy/QuantumDLBlocks/.cache/w95_phase0_mfu_gate_final.json`
  - Phase-1 Speedruns: `/home/festivity/agy/QuantumDLBlocks/.cache/live_logs/w95_unlooped_12l_d512_speedrun.json`, `.cache/live_logs/w95_unlooped_12l_d384_speedrun.json`, `.cache/live_logs/w95_looped_k3_d512_speedrun.json`, `.cache/live_logs/w95_unlooped_12l_d512_int8tied_speedrun.json`
  - Phase-2 Stage-2 DiffusionGemma: `/home/festivity/agy/QuantumDLBlocks/.cache/live_logs/w95_stage2_bd_absorbing_stage2.json`, `.cache/live_logs/w95_stage2_bd_uniform_stage2.json`

- **Unified Suite Summary JSON**: `/home/festivity/agy/QuantumDLBlocks/.cache/m2_speedrun_baselines_report.json`
- **Classical Anchor (`CompiledLeaderboardClassicalGPT`)**:
  - Suite JSON: `/home/festivity/agy/QuantumDLBlocks/.cache/live_logs/m2_a100_classical_anchor_results.json`
  - Logger JSON & Logs: `/home/festivity/agy/QuantumDLBlocks/.cache/live_logs/m2_a100_classical_anchor_logger_results.json`, `.cache/live_logs/m2_a100_classical_anchor.log`, `.cache/live_logs/m2_a100_classical_anchor.stdout.log`
- **Wave 88/85C KetFlow (`w88_w85_ketflow_quantum`)**:
  - Results JSON & Log: `/home/festivity/agy/QuantumDLBlocks/.cache/live_logs/w92_w88_w85_ketflow_quantum_0_results.json`, `/home/festivity/agy/QuantumDLBlocks/.cache/live_logs/w92_w88_w85_ketflow_quantum_0.log`
- **Wave 90A Q1 Unitary Born (`w90a_q1_unitary_born`)**:
  - Results JSON & Log: `/home/festivity/agy/QuantumDLBlocks/.cache/live_logs/w92_w90a_q1_unitary_born_1_results.json`, `/home/festivity/agy/QuantumDLBlocks/.cache/live_logs/w92_w90a_q1_unitary_born_1.log`
  - Batch 1 Runner Log (also captures `parseval_mup_coldstart` `sm_80` `_scaled_mm` trace): `/home/festivity/agy/QuantumDLBlocks/.cache/live_logs/m2_a100_quantum_fast3.log`
- **Wave 91 Post-Pivot 10L QubitEnsemble (`w91_qubit_ensemble_10l`)**:
  - Suite JSON: `/home/festivity/agy/QuantumDLBlocks/.cache/live_logs/m2_a100_quantum_w91_results.json`
  - Logger JSON & Logs: `/home/festivity/agy/QuantumDLBlocks/.cache/live_logs/w92_w91_qubit_ensemble_10l_a100_results.json`, `/home/festivity/agy/QuantumDLBlocks/.cache/live_logs/w92_w91_qubit_ensemble_10l_a100.log`, `/home/festivity/agy/QuantumDLBlocks/.cache/live_logs/m2_a100_quantum_w91.log`
- **Colab Fleet Manifest**: `/home/festivity/agy/QuantumDLBlocks/.cache/m2_speedrun_a100_fleet.json` (original G4 manifest `configs/m2_speedrun_g4_fleet.json` preserved untouched).
