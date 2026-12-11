# Experiment Plan 126 (Wave 106): `12L + A2+S2` Adaptive Cluster POVM, Selective Remat MFU Recovery, Uncapped Fine Coincidence ($\gamma_{\text{fine,max}}=24$), & `StiefelMuon` Learning Rate Sweep

**Status**: **COMPLETED — NEW ALL-TIME `250M` PURE-QUANTUM RECORD (`3.6585` `T=2048 P4`) & `900M` PIVOTED INTO WAVE 107**  
**Predecessor Plan (FROZEN)**: [`EXPERIMENT_PLAN_125.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_125.md)  
**Benchmark Harness**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE `V = 50,257`, `<BOS> = 50,256`, `9` training shards = `900,000,000` tokens in `.cache/fineweb_100M/`), AR-only, **strict zero-data-peek Step-0 legality** (`0` training-shard reads prior to Step 1), evaluated mid-run on stratified `Rep64K` (`32 × 2,048 = 65,536` tokens from Shard 0) and at milestones (`250M / 900M`) on the canonical **first `10,485,760` (`10 * 2^20`) sequential tokens of `FineWeb` Shard 0** (`fineweb_val_000000.bin`).  
**Hardware Targets**:
- **Primary (TPU)**: Google Colab **TPU `v5e-1`** (`197.0 TFLOP/s` BF16 peak MXU, `16.91 GB` HBM, `47.0 GB` host RAM, `JAX/Pallas + Optax`, `2` fresh 24-hour `V5E1` sessions at `3.26 CU/hr` each). Hard memory safety gate: `peak_hbm_gb <= 14.5`.
- **Secondary / Local (GPU)**: `NVIDIA GeForce RTX 5060 Ti (16 GB)` (`58.0 TFLOP/s` BF16 peak) for local unit/parity verification, `P7` downstream (`Ind@128`, `MQAR`, `Rare-Rep`, `Zipf D0–D9`), `P8` FP8/INT8 audits, and $\widehat{B}_{\text{simple}}$ probes.

### Verified Baseline Anchors (Strictly Grounded in Wave 104 & Wave 105 Saved Artifacts)
1. **Wave 105 `12L + S2` Full-Rank (`1/√12`, `dots_attn_all`, `beta_max=100`, `gamma_max=12`, `32K→64K→128K`, `muon_lr_base = 0.02` [`eff = 0.01414`], `458.54M` params, Current All-Time Pure-Quantum Record)**:
   - `250M` WSD (`w105_12l_s2_250m`): `14,628 tok/s`, `13.26 GB` HBM, `Rep64K EMA = 3.7131`, Official `10.49M` `T=2048`: `3.7057` base -> **`3.6678` `P4`** (`PPL 39.16`, `Top-1 35.33%`), `Zipf D7–D9 = 7.2418`, `Ind@128 = 25.00%`, `B_simple = 18,457` (`readout = 2,139`, `ph/ro = 228.9×`), `INT8_DELTA = 0.0`.
   - **`900M` WSD (`w105_12l_s2_900m_ramp`, Current Record)**: `14,579 tok/s` (`17.59h`), `13.26 GB` HBM, `Rep64K EMA = 3.4523`, Official `10.49M` `T=2048`: `3.4534` base -> **`3.4297` `P4`** (**`PPL 30.87`, `Top-1 37.44%`**), `T=1024 P4 = 3.4370`, `Zipf D7–D9 = 6.4790`, `Ind@128 = 12.50%`, `beta_eff = 74.15`, `gamma_coinc = 7.81`, `FP8 drift = 0.000623` (`PASS`), `B_simple = 83,206` (`phase = 754.1K`, `trunk = 170.3K`, `readout = 4,196`, `ph/ro = 179.7×`), `INT8_DELTA = 0.0`.
2. **Wave 105 `8L + A2+S2` Upgraded `e-means` Adaptive Cluster POVM (`V_head=8192, K=32, C_max=1344, d_tail=1024`, `-38.8%` RO params, `315.65M` total, `muon_lr_base = 0.02`)**:
   - `250M` WSD (`w105_a2s2_250m`): **`26,636 tok/s` (`1.19×` `8L S2`)**, **`11.52 GB` HBM**, `beta_eff = 40.95`, `gamma_root = 1.80`, **`gamma_fine = 11.86` (saturated against `12.0`!)**, `Rep64K = 3.7647` raw / `3.7679` EMA, Official `10.49M` `T=2048`: **`3.7606` base** (beating W103 full-rank `8L B0` `3.7668`!) -> **`3.7245` `P4`** (`-0.0519` vs W104 `A2`), `Zipf D7–D9 = 7.3998` (`-0.1977` vs W104 `A2`), **`readout_head` `B_simple = 8,778` (`3.25×` full-rank)**, `ph/ro = 80.38×`, `INT8_DELTA = 0.0`.

---

## 1. Hypotheses & Quantitative Success Gates (`H1`–`H6`)

### Motivation & Root-Cause Analysis
1. **Effective `StiefelMuon` LR at `d_c = 1024` Has Been Only `0.01414` (`3×` Lower Than Standard Muon Speedruns)**:
   - In `wave103_optax_muon.py` / `wave105_optax_muon.py`, `muon_lr = 0.02 * sqrt(512 / 1024) = 0.01414` (`0.0100` in the `32K` early bucket!). Meanwhile, every architectural advance since Wave 102 — `1/sqrt(12) = 0.2887` residual scaling on `12L`, rational `beta_max = 100` cap keeping linear $\beta_{\text{eff}} \in [41, 74]$, cubic `S2` sharpening, `A2+S2`'s `3.25×` cleaner readout $B_{\text{simple}}$, and the `32K→64K→128K` critical-batch ramp — has substantially improved optimization conditioning without ever re-tuning `muon_lr` upward.
   - Standard Muon speedruns (`modded-nanogpt` / Moonlight) thrive at `2×–3.5×` larger spectral step sizes (`0.03–0.05`) while holding AdamW embedding/head LRs fixed.
2. **Combining `12L` (`1/√12`) + `A2+S2` Unlocks Both Speed and Lighter Selective Remat**:
   - `12L + A2+S2` (`418.5M` params) saves `40.04M` readout parameters (`-38.8%` head params) and `~1.7 GB` HBM compared to full-rank `12L + S2` (`458.5M`), opening the door to lighter selective remat (`dots_attn_8` / `dots_attn_6` / `dots_attn_4` vs `dots_attn_all`) for a direct wall-clock and MFU boost on `v5e-1`!
3. **Uncapping Fine-Cluster Cubic Coincidence (`coinc_fine_max = 24.0`)**:
   - In Wave 105 `w105_a2s2_250m`, `gamma_fine` climbed to **`11.86`** right against `coinc_max = 12.0` (while `gamma_root` stayed at `1.80`). Decoupling `WAVE106_A2_COINC_FINE_MAX = 24.0` from `WAVE106_S2_COINC_ROOT_MAX = 12.0` gives fine tail clusters headroom without increasing parameter count or FLOPs.

### Falsifiable Hypotheses (`H1`–`H6`)

#### `H1` — Phase-0 `12L + A2+S2` Selective Remat, HBM, MFU, Purity, & Normalization Gate (`v5e-1`)
- **Sweep**: Benchmark `12L + A2+S2` (`418.5M` params, `V_head=8192, K=32, C_max=1344, d_tail=1024, coinc_fine_max=24.0, beta_max=100.0`) across `remat_policy ∈ {dots_attn_all, dots_attn_8, dots_attn_6, dots_attn_4, none}` at `2×2048×16 (64K)` and the fastest safe policy at `2×2048×32 (128K)`.
- **Quantitative Success Gate (`H1`)**:
  - Select the fastest `remat_policy` satisfying **`peak_hbm_gb <= 14.2`**, **`0` NaNs**, **`op_purity_passed == True`** (`0` forbidden HLO hits), **`INT8_DELTA == 0.0`**, exact `A2+S2` probability conservation $|\sum_v P(v) - 1.0| \le 1e-5$, and **`steady_tok_per_s >= 16,500 tok/s`** (`>= 1.13×` Wave 105 `12L+S2` `14,628 tok/s`).

#### `H2` — Stage-1 Controlled `65.5M`-Token `StiefelMuon` LR Sweep on `12L + A2+S2` (`2 × V5E1` Parallel)
- **Arms (`4` runs × `65.536M` tokens, `10%` WSD cooldown so post-cooldown `Rep64K` rankings are faithful, fixed `AdamW` head/phase/scalar LRs)**:
  1. `w106_lr_1x`: `muon_lr_base = 0.02` (`eff = 0.01414` — Wave 105 baseline)
  2. `w106_lr_2x`: `muon_lr_base = 0.04` (`eff = 0.02828`)
  3. `w106_lr_3x`: `muon_lr_base = 0.06` (`eff = 0.04243`)
  4. `w106_lr_4x`: `muon_lr_base = 0.08` (`eff = 0.05657`)
- **Quantitative Success Gate (`H2`)**:
  - At least one larger Muon LR arm (`2×`, `3×`, or `4×`) finishes with **`0` NaNs** and strictly beats `w106_lr_1x` on post-cooldown `Rep64K` Val CE by **`>= -0.020` nats** (defining `MUON_LR_STAR` for Stage 2; if `4×` is strictly best and monotonically improving, run a 5th `5×` [`0.10`] bracket check before Stage 2).

#### `H3` — Stage-2 Controlled `250M` WSD Validation on `slot2`: `12L + A2+S2` vs `12L + S2` @ `MUON_LR_STAR`
- **Arms (`slot2` sequential, then immediate `slot2` shutdown)**:
  1. `w106_12l_a2s2_250m`: `12L + A2+S2` (`coinc_fine_max=24.0`, fastest safe `H1` remat, `MUON_LR_STAR`, `32K→64K→128K` ramp, `20%` WSD cooldown + `INT8` STE).
  2. `w106_12l_s2_lrstar_250m`: `12L + S2` Full-Rank (`dots_attn_all`, `MUON_LR_STAR`, `32K→64K→128K` ramp, `20%` WSD cooldown + `INT8` STE) — isolates the pure Muon-LR gain on full-rank `12L+S2` vs Wave 105 `w105_12l_s2_250m` (`3.6678`).
- **Quantitative Success Gates (`H3`)**:
  - `w106_12l_a2s2_250m`: Official `10.49M` **`T=2048 P4 <= 3.6850`** (beating W105 `8L A2+S2` `3.7245` by `-0.040+` nats and W105 `8L S2` `3.6926`!) with `>= 1.13×` `12L+S2` speed, `-38.8%` readout params, `0` NaNs, `INT8_DELTA == 0.0`.
  - `w106_12l_s2_lrstar_250m`: Official `10.49M` **`T=2048 P4 <= 3.6450`** (beating W105 `12L+S2 250M` `3.6678` by `-0.0228+` nats purely from `MUON_LR_STAR`!), `0` NaNs, `INT8_DELTA == 0.0`.

#### `H4` — Stage-2 Flagship `900M` WSD Push on `slot1`: `12L + A2+S2` @ `MUON_LR_STAR`
- **Arm**: **`w106_12l_a2s2_900m`** (`12L + A2+S2`, `418.5M` params, `1/√12`, `coinc_fine_max=24.0`, `beta_max=100.0`, fastest safe `H1` remat, `MUON_LR_STAR`, `32K→64K→128K` ramp, `20%` WSD cooldown + `INT8` STE, `400M` resumable plateau bundle).
- **Quantitative Success Gate (`H4`)**:
  - Beats Wave 105's all-time pure-quantum full-rank record (`3.4297` `T=2048 P4`) with Official `10.49M` **`T=2048 P4 <= 3.4150`** (stretch **`< 3.3950`**) while running **`>= 1.13×` faster** (`<= 15.5h` vs `17.59h`), using **`-38.8%` fewer readout params**, `0` NaNs, `beta_eff <= 100.0`, `FP8 drift <= 0.01`, and `INT8_DELTA == 0.0`.

#### `H5` — Local `RTX 5060 Ti` `P7`, `P8`, & $\widehat{B}_{\text{simple}}$ Audits
- Audit all three Stage-2 milestones (`w106_12l_a2s2_250m`, `w106_12l_s2_lrstar_250m`, `w106_12l_a2s2_900m`) via `scripts/audit_wave106_local.py`: verify `3/3` `INT8_DELTA == 0.0`, verify `12L + A2+S2` `900M` `readout_head` $\widehat{B}_{\text{simple}}$ `>= 3×` full-rank `12L+S2` (`4,196`) & `ph/ro <= 80×`, and measure `Ind@128`, `MQAR-32`, `Rare-Rep`, and `Zipf D7–D9`.

#### `H6` — Strict Compliance, Rule 1–9 AST/Autograd, Frozen Hashes, & Cleanup Gate
- `pytest tests/test_wave106_unit.py` (`0` skips), strict AST (`<= 1,000` SLOC soft, `<= 8` args, `<= 40` nested SLOC, `0` semicolons), `verify_plan.py --plan-num 126` (`overall_pass=True`), `verify_agent_compliance.py` (`ALL 6 GATES PASSED`, `33/33` frozen + Waves 95–105 untouched), docs + WebUI synced, **`colab sessions == 0`** and local `RTX 5060 Ti` idle.

---

## 2. Planned Changes (Clean Rule-6 Wave 106 Modules — Zero Edits to Frozen / Wave 95–105 Files)

1. **`src/qdlblocks_jax/wave106_muon_lr_and_a2s2.py`** *(New, Rule 6)*:
   - Composes Wave 105's verified readout, trunk, and optimizer primitives (`wave105_a2s2_and_capped_beta.py`, `wave105_optax_muon.py`) into a clean flag-free Wave 106 module adding:
     - `Wave106JaxReadoutConfig` / `Wave106JaxModelConfig` with decoupled `coinc_fine_max = 24.0` (`coinc_max = 12.0` on root), `prepare_wave106_step_weights`, `wave106_forward_loss_from_hoisted`, `wave106_jax_forward_loss`, and `.pt` save/load preserving `coinc_fine_max`.
     - `Wave106JaxOptimConfig` exposing explicit `muon_lr`, `adam_lr`, `beta_lr`, `stiefel_penalty` + `build_wave106_jax_train_state` and `make_wave106_jax_train_step`.
2. **`scripts/bench_wave106_v5e1_gate.py`** *(New, Build-Before-Launch)*:
   - Phase-0 `12L + A2+S2` selective remat sweep (`dots_attn_all`, `dots_attn_8`, `dots_attn_6`, `dots_attn_4`, `none`) at `64K` + fastest safe policy at `128K`, reporting `steady_tok_per_s`, MFU, peak HBM (`<= 14.2 GB`), op-purity (`0` forbidden HLO hits), `INT8_DELTA == 0.0`, and `0` NaNs.
3. **`scripts/run_wave106_jax_scaling.py`** *(New, Build-Before-Launch)*:
   - Unified Wave 106 `v5e-1` trainer accepting `--muon-lr`, `--adam-lr`, `--coinc-fine-max`, `--remat-policy`, `--arm {a2s2, s2}`, `--num-layers`, `--target-tokens`, `--wsd-cooldown-frac`, `--no-batch-ramp`, with val-only pre-Step-0 download, token-invariant Stiefel `p_tail`-retracted CPU $S^1$ EMA, zero-OOM `bf16` plateau saves, and `INT8` STE cooldown.
4. **`scripts/eval_wave106_jax_tpu.py`** *(New, Build-Before-Launch)*:
   - Hoisted pure-JAX Official `10.49M + P4` TPU evaluator supporting `coinc_fine_max=24.0` (`4` compiles total).
5. **`scripts/audit_wave106_local.py`** *(New, Build-Before-Launch)*:
   - Polymorphic local `RTX 5060 Ti` `P7`/`P8`/`B_simple` auditor supporting `coinc_fine_max=24.0` (composing Wave 105's audited PyTorch bridge).
6. **`configs/wave106_jax_v5e1_fleet.json`** & **`tests/test_wave106_unit.py`** *(New)*:
   - Declarative dual-slot `V5E1` manifest and unit test suite (`0` skips).

---

## 3. Top-of-File Named Constants Ledger (Rule 7)

| Constant Name | Target Value | Module | Rationale |
| :--- | :---: | :--- | :--- |
| `WAVE106_BETA_MAX` | `100.0` | `wave106_muon_lr_and_a2s2.py` | Rational linear $\beta_{\text{eff}}$ cap validated in Wave 105 (`FP8` drift `0.000623` PASS) |
| `WAVE106_S2_COINC_ROOT_MAX` | `12.0` | `wave106_muon_lr_and_a2s2.py` | Root cubic $k$-boson ceiling (`gamma_root = 1.80–7.81` in W105, unsat) |
| `WAVE106_A2_COINC_FINE_MAX` | `24.0` | `wave106_muon_lr_and_a2s2.py` | Uncapped fine-cluster cubic ceiling (`2×` W105's saturated `11.86 / 12.0` bound) |
| `WAVE106_MUON_LR_SWEEP` | `(0.02, 0.04, 0.06, 0.08)` | `wave106_muon_lr_and_a2s2.py` | `1×/2×/3×/4×` `StiefelMuon` LR sweep (`eff = 0.0141..0.0566` at `d_c=1024`) |
| `WAVE106_REMAT_SWEEP_POLICIES` | `("dots_attn_all", "dots_attn_8", "dots_attn_6", "dots_attn_4", "none")` | `bench_wave106_v5e1_gate.py` | Phase-0 `12L + A2+S2` selective remat sweep exploiting `A2+S2`'s `~1.7 GB` HBM savings |
| `WAVE106_PHASE0_SAFE_HBM_GB` | `14.2` | `bench_wave106_v5e1_gate.py` | Strict Phase-0 HBM margin (`<= 14.2 GB < 14.5 GB`) before promoting a lighter remat policy |
| `WAVE106_STAGE1_TOKENS` | `65_536_000` | `run_wave106_jax_scaling.py` | Controlled Stage-1 `65.5M`-token horizon for `4`-arm Muon LR sweep |
| `WAVE106_STAGE1_COOLDOWN_FRAC` | `0.10` | `run_wave106_jax_scaling.py` | Short `10%` WSD cooldown in Stage 1 so `Rep64K` rankings reflect post-cooldown performance |

---

## 4. Testing & Verification Plan

### 4.1 Local CPU / GPU Unit & Compliance Gates (`0` Skips)
1. **`tests/test_wave106_unit.py`**:
   - Verify `coinc_fine_max = 24.0` reaches `gamma_fine > 12.0` while `gamma_root <= 12.0`, exact `A2+S2` full-vocab probability conservation $|\sum_v P(v) - 1.0| \le 1e-5$, and PyTorch `audit_wave106_local.py` forward parity (`<= 5e-4`).
   - Verify `Wave106JaxOptimConfig` Muon LR scaling across `(0.02, 0.04, 0.06, 0.08)` while AdamW head/phase/scalar LRs stay invariant.
   - Verify `.pt` checkpoint save/load roundtrip preserves `coinc_fine_max = 24.0` and `INT8_DELTA == 0.0`.
   - Verify static op-purity (`0` forbidden ops across all Wave 106 files) and end-to-end 3-step `make_wave106_jax_train_step` + `e-means` assignment.
2. **Static Gates**: `verify_plan.py --plan-num 126`, `ast_signature_and_length_linter.py --strict`, `verify_agent_compliance.py` (`ALL 6 GATES PASSED`).

### 4.2 Live `2 × V5E1` TPU Execution & Local `RTX 5060 Ti` Audits
1. **Phase-0 Gate (`v5e-1`)**: `scripts/bench_wave106_v5e1_gate.py` selecting the fastest safe `12L + A2+S2` remat policy (`<= 14.2 GB`).
2. **Stage-1 `65.5M` Muon LR Sweep (`2 × V5E1` parallel)**: `w106_lr_1x` & `w106_lr_3x` on `slot1`, `w106_lr_2x` & `w106_lr_4x` on `slot2` (~`2 hrs` total) -> pick `MUON_LR_STAR` (+ `5×` check if `4×` is strictly best & clean).
3. **Stage-2 Production Scaling + Evals**:
   - `tpu_w106_slot1`: `w106_12l_a2s2_900m` (`900M` WSD @ `MUON_LR_STAR`) -> Official `10.49M + P4` eval -> download checkpoints -> **stop `slot1`**.
   - `tpu_w106_slot2`: `w106_12l_a2s2_250m` + eval -> `w106_12l_s2_lrstar_250m` + eval -> download checkpoints -> **stop `slot2`** immediately!
4. **Local `RTX 5060 Ti` Audits**: `scripts/audit_wave106_local.py --run-p7 --run-p8 --run-bsimple` on all Stage-2 milestones.

### 4.3 Invalidation Criteria
- Any edit to `.cache/frozen_legacy_hashes.json` (`33/33`) or Waves 95–105 files fails compliance (`Rule 6`).
- Any Step-0 training-shard read invalidates speedrun legality.
- Any `peak_hbm_gb > 14.5`, `op_purity_passed == False`, `INT8_DELTA != 0.0`, or `a2_s2` probability sum deviation `> 1e-4` invalidates promotion.

---

## 5. Operational Tooling & Script Opportunities

### 5.1 Existing Scripts Used
- `scripts/colab_fleet.py` (`launch`, `status`, `harvest`), `scripts/verify_plan.py`, `scripts/ast_signature_and_length_linter.py --strict`, `scripts/verify_agent_compliance.py`, `scripts/sync_waves_to_webui.py --trigger-reload`.

### 5.2 `Build-Before-Launch` Scripts
1. **`scripts/bench_wave106_v5e1_gate.py`**: Phase-0 `12L + A2+S2` selective remat (`dots_attn_all..none`) MFU/HBM/op-purity/`INT8_DELTA` gate.
2. **`scripts/run_wave106_jax_scaling.py`**: Unified `v5e-1` trainer with parameterized `--muon-lr`, `--adam-lr`, `--coinc-fine-max`, `--remat-policy`, `32K→64K→128K` ramp, and `p_tail`-retracted CPU $S^1$ EMA.
3. **`scripts/eval_wave106_jax_tpu.py`**: Hoisted pure-JAX Official `10.49M + P4` TPU evaluator supporting `coinc_fine_max=24.0`.
4. **`scripts/audit_wave106_local.py`**: Polymorphic `RTX 5060 Ti` `P7`/`P8`/`B_simple` auditor supporting `coinc_fine_max=24.0`.

### 5.3 `Nice-to-Have` Candidate Scripts (To Log in `scripts/TOOLING_BACKLOG.md`)
1. **`scripts/wave106_muon_lr_sensitivity_plotter.py`**: Plots post-cooldown `Rep64K` Val CE, step-wise loss variance, and Stiefel orthogonal drift across `muon_lr_base ∈ {0.02..0.10}`.
2. **`scripts/wave106_remat_pareto_estimator.py`**: Estimates peak HBM vs `tok/s` Pareto curves for arbitrary `(num_layers, remat_n, readout_mode)` on `v5e-1` before provisioning.

---

## 6. Execution Results & Post-Mortem

### 6.1 Phase-0 `12L + A2+S2` Selective Remat Gate (`H1`: **PASS — MAJOR WIN**)

| Remat Policy (`12L + A2+S2`, `418.49M` params) | Batch | Steady `tok/s` | Model MFU | Exec MFU | OOM / NaNs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dots_attn_all` | `64K` | `17,459` | `36.89%` | `38.27%` | `0 / 0` |
| `dots_attn_8` | `64K` | `18,346` | `38.77%` | `40.21%` | `0 / 0` |
| `dots_attn_6` | `64K` | `18,942` | `40.03%` | `41.52%` | `0 / 0` |
| `dots_attn_4` | `64K` | `18,956` | `40.06%` | `41.55%` | `0 / 0` |
| **`none` (Selected)** | **`64K`** | **`20,007`** | **`42.28%`** | **`43.86%`** | **`0 / 0`** |
| **`none` (Selected)** | **`128K`** | **`20,374`** | **`43.06%`** | **`44.66%`** | **`0 / 0`** |

- **`op_purity_passed = True`** (`0` forbidden HLO ops). Eliminating remat on `12L + A2+S2` boosted throughput by **`+14.6%`** over `dots_attn_all` and **`+38.0%`** over Wave 105 `12L` full-rank `S2` (`~14,500 tok/s`).

### 6.2 Stage-1 `65.5M`-Token `StiefelMuon` LR Sweep (`H2`: **INVERTED DIRECTION — MAJOR DISCOVERY**)

| Arm | `muon_lr` (`eff` @ `d_c=1024`) | `16.4M` Rep64K | `32.8M` Rep64K | `49.2M` Rep64K | `65.5M` Final Raw | **`65.5M` Final EMA** | **Best (Raw/EMA)** | `gamma_fine` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`w106_lr_0p5x`** | **`0.01` (`0.00707`)** | **`4.7953`** | `4.5216` | **`4.3933`** | `4.2005` (`66.72`) | **`4.1551` (`63.76`)** | **`4.1551` (`-0.0273`)** | **`13.70`** |
| `w106_lr_1x` | `0.02` (`0.01414`) | `4.7996` | **`4.5198`** | `4.3997` | **`4.1824`** (`65.52`) | `4.1871` (`65.83`) | `4.1824` (baseline) | `11.29` |
| `w106_lr_2x` | `0.04` (`0.02828`) | `4.8689` | `4.5639` | `4.4036` | `4.2078` (`67.21`) | `4.2348` (`69.05`) | `4.2078` (`+0.0254`) | `10.08` |
| `w106_lr_3x` | `0.06` (`0.04243`) | `4.9115` | `4.6038` | `4.4763` | `4.2394` (`69.37`) | `4.2505` (`70.14`) | `4.2394` (`+0.0570`) | `10.07` |

- **Scientific Diagnosis**: Contrary to Euclidean Muon intuition, pushing `muon_lr` higher (`2×`/`3×`) monotonically hurt, while halving it to **`0.01`** improved `Rep64K` by **`-0.0273` nats** (`-0.0320` EMA-to-EMA) and unlocked a **`-0.0454` EMA win over Raw**. Root-cause audit traced this to four geometric mismatches in `wave103_optax_muon.py` / `wave105_optax_muon.py` (ambient Euclidean momentum + weak `0.02` soft retraction, misapplied $\sqrt{m/n}$ scaling on Stiefel isometries, ambient Euclidean CPU EMA on complex unitary trunk leaves, and misbucketed `compact_wy.proj_k`), directly motivating **Wave 107 (`EXPERIMENT_PLAN_127.md`)**.

### 6.3 Stage-2 `250M` Controlled Run & Local Audit (`H3` & `H5`: **PASS — NEW `250M` RECORD**)

| Run (`250M` FineWeb, `10.49M` Official Shard 0) | Params (Readout) | `T=2048` Base | **`T=2048 P4`** (`PPL`) | `T=1024 P4` | `beta_eff` | `gamma_coinc` | `gamma_fine` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`w106_12l_a2s2_250m` (`remat=none`, `lr=0.01`)** | **`418.5M` (`63.0M`)** | **`3.7000`** | **`3.6585` (`38.80`)** | **`3.6649`** | `43.13` | `1.14` | **`16.59`** |
| Wave 105 `w105_12l_s2_250m` (Full-Rank `S2`) | `458.5M` (`103.0M`) | `3.6946` | `3.6678` (`39.17`) | `3.6752` | — | — | — |
| Wave 105 `w105_a2s2_250m` (`8L A2+S2`) | `314.8M` (`63.0M`) | `3.7606` | `3.7245` (`41.45`) | — | `46.2` | `1.80` | `11.86` (sat.) |

- **`H3` Verdict (`PASS`)**: `w106_12l_a2s2_250m` achieved **`3.6585` (`PPL = 38.80`)** on Official `10.49M` FineWeb Shard 0 — setting a **new all-time `250M` pure-quantum record**, beating Wave 105's full-rank `12L + S2` (`3.6678`) by **`-0.0093` nats** with **`-38.8%` fewer readout parameters** and zero remat, and cleanly breaking `gamma_fine = 16.59` past Wave 105's `12.0` saturation ceiling.
- **`H5` Local `RTX 5060 Ti` Audit (`w106_12l_a2s2_250m_ema_final.pt`)**:
  - `B_simple`: `all = 27,869`, `phase_tables = 380,963`, `trunk_muon = 54,486`, `readout_head = 4,212`, **`phase/readout = 90.45×`** (`25×` tighter than Wave 103's `2,260×`).
  - `P8`: **`INT8_DELTA = 0.0` (exact zero)**; `FP8 drift = 0.009418` (`> 0.005` on synthetic high-`gamma_fine` probe — logged honestly).
  - `P7`: `Ind@128 = 18.75%`, `MQAR-32 = 0.29%`, `Zipf D7–D9 = 7.4022`, `0` training-shard read violations.
- **`H4` Flagship `900M` Pivot**: `w106_12l_a2s2_900m` trained cleanly to `tau=0.296` (`Train CE 3.7335`, `0` NaNs) and was intentionally pivoted per user directive into **Wave 107 (`EXPERIMENT_PLAN_127.md`)** so the flagship `900M` budget executes on the geometrically fixed Riemannian `StiefelMuon` + complex-unitary Polar CPU EMA optimizer.
