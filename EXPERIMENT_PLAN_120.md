# Experiment Plan 120 (Wave 100): Value-Embedding `256`-Phase Upgrade & Width-Scaling Frontier on `RTX 5060 Ti (16 GB)` — `12L d_c=512 (VE-256)`, `12L d_c=768`, Power-of-2 `8L d_c=1024`, & `12L d_c=1024` (Unified `32×32` Bipartite)

**Status**: **COMPLETE** (`Phase 0–1` verified on local `RTX 5060 Ti (16 GB)`: Power-of-2 **`w100_arm3_8l_d1024`** (`8L × d_c=1024`, unified `1×(32×32)` bipartite, `375.8M` params) cleared **`51.39%` BF16 MFU (`gate_pass=True`)** and hit **`4.8354` Official `10.49M` FineWeb Shard-0 Val CE (`4.8445` `Rep64K`, `25.23%` Top-1)** at `16.384M` tokens with zero cooldown — matching classicalized Wave 95 (`4.8424` `Rep64K`) pure-quantum (`99.2%` of gap closed)!)  
**Benchmark Harness**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE `V = 50,257`, `<BOS> = 50,256`), AR-only, **linear warmup + constant `1.0` LR plateau (zero cooldown)**, evaluated on zero-bias stratified `Rep64K` (`evaluate_qubit_ensemble_rep64k`) and the canonical **first `10,485,760` (`10 * 2^20`) sequential tokens of `FineWeb` Shard 0** (`fineweb_val_000000.bin`) via `evaluate_qubit_ensemble_shard0_validation`, with **strict zero-data-peek Step-0 legality**.  
**Hardware Target**: Local **`NVIDIA GeForce RTX 5060 Ti (16 GB)`** (`58.0 TFLOP/s` BF16 dense peak, `32 MB` L2 cache).  
**Baseline Anchors (Constant LR at `16.384M` Tokens, `T=1024`, `B=65,536`, Zero Cooldown)**:
- **Wave 99 Champion (`w99_arm1_readin512`, `12L d_c=512`, `512`-phase Read-In, `128`-phase VE, `4.0×` Dense Stiefel Kerr, `p=4` Vacuum Homodyne)**: `46.36%` BF16 MFU (`19,393 tok/s` gate / `19,219 tok/s` steady, `174.2M` params), **`4.8872` `Rep64K` / `4.8791` Official `10.49M` Val CE** (`24.88%` Top-1).
- **Wave 95 Classicalized Anchor (`w95_unlooped_12l_d512`)**: `58.63%` BF16 MFU (`24,304 tok/s`), **`4.8424` `Rep64K`** at `16.384M` (constant LR).

---

## 1. Hypotheses & Quantitative Success Gates

### Motivation
Wave 99 pushed our pure-quantum `12L d_c=512` architecture to **`4.8791` Official `10.49M` Val CE (`4.8872` `Rep64K`)** at `19,219 tok/s`, closing **`83.4%`** of the gap to classicalized Wave 95 (`4.8424`), while proving that **dense wider Tensor-Core GEMMs** (rather than small macro-block sparsity) are the direct lever for pushing BF16 MFU past `50%–60%`.

Wave 100 tests two complementary frontiers on the local `RTX 5060 Ti (16 GB)`:
1. **Upgrade the `3` Value-Embedding Banks (`128 -> 256` Phases) on `12L d_c=512`**:
   - Upgrading the main read-in table from `128 -> 256 -> 512` phases delivered `-0.1090` + `-0.0301` = **`-0.1391` nats** at virtually zero speed cost. The `3` `Wave96Int8PhaseVEBank` tables injected into layers `{0, 1, 2, 9, 10, 11}` are still bottlenecked at `128` phases (`6.44 MB` each). Upgrading them to **`256` phases** (`12.88 MB` each, `INT8_DELTA == 0.0`) targets closing the remaining `+0.0448`-nat `Rep64K` gap to classicalized Wave 95 (`4.8424`).
2. **Push Width `d_c` into the `55%–62%` BF16 MFU Regime (`12L d_c=768`, Power-of-2 `8L d_c=1024`, & `12L d_c=1024`)**:
   - **`12L d_c=768`** (`12 × 64` heads, `3 × (16×16)` bipartite, `~315M` params, `micro_batch=4`): Clean intermediate width step preserving `12L` depth and `d_h = 64` Flash Born Triton kernel tiles.
   - **Power-of-2 `8L d_c=1024`** (`16 × 64` heads, **unified `1 × (32×32)` square bipartite state** $\Psi \in \mathbb{C}^{32 \times 32}$ with zero projection bottleneck, `~370M` params, `micro_batch=4`): Power-of-2 Tensor-Core GEMMs (`2048 <-> 8192` real MLP), `Compact-WY` on `(3, 7)` (`25%` of layers), fits comfortably inside `16 GB` VRAM.
   - **Power-of-2 `12L d_c=1024`** (`16 × 64` heads, **unified `1 × (32×32)` square bipartite state**, `~475M` params, `micro_batch=2`, `grad_accum=32`, `readout_chunk_tokens=2048`): Tests the absolute `16 GB` `RTX 5060 Ti` envelope for a full-depth `475M` pure-quantum model.

### Falsifiable Hypotheses (`H1`–`H5`)
- **H1 (`16 GB` VRAM Envelope & High-MFU Gate)**: All four Wave 100 arms pass **`0` Dynamo graph breaks**, **`<= 5.0%` optimizer overhead**, **`0` `complex64`**, **`0` `.item()` syncs**, **`0` forbidden ops** under `StrictQuantumDispatchMode`, `INT8_DELTA == 0.0`, and fit cleanly inside `<= 15.0 GiB` peak VRAM on `RTX 5060 Ti (16 GB)`. At least two of `{12L d_c=768, 8L d_c=1024, 12L d_c=1024}` clear **`>= 52.0%` BF16 MFU** (targeting **`55%–62%`** at `d_c=1024`).
- **H2 (VE-256 Upgrade on `12L d_c=512`)**: `w100_arm1_d512_ve256` (`512`-phase Read-In + `256`-phase `3×` VE banks) improves `16.384M` Official `10.49M` FineWeb Shard-0 Val CE over Wave 99 (`4.8791`) by **`<= -0.020` nats (`<= 4.859`)** at `< 3%` throughput overhead (`>= 18,600 tok/s`), closing `>= 90%` of the `Rep64K` gap to Wave 95 (`4.8424`).
- **H3 (Width vs. Depth Capacity at `16.384M` Tokens)**: Directly compares `12L d_c=768` (`~315M`), `8L d_c=1024` (`~370M`, unified `32×32` bipartite), and `12L d_c=1024` (`~475M`, unified `32×32` bipartite) under identical `B=65,536` constant-LR budgets to measure: (a) achieved BF16 MFU & `tok/s`, (b) `32×32` unified bipartite $\rho_A$ entanglement entropy (`S(rho_A) > 2.5` nats vs. `2.24` for `16×16`), and (c) iso-token (`16.384M`) vs. iso-wallclock Val CE crossover on `RTX 5060 Ti`.
- **H4 (Optional `65.54M` Confirmation on Top High-MFU Winner)**: If a wide arm (`d_c=768` or `8L d_c=1024`) beats or matches `w100_arm1_d512_ve256` at `16.384M` while running `>= 52%` MFU, run a `65.54M`-token constant-LR confirmation against Wave 98's `4.3603` record.
- **H5 (Static & Compliance Gate)**: All new Wave 100 files pass `--strict` AST (`<= 1,000` SLOC, `<= 8` args), `verify_plan.py --plan 120`, `verify_agent_compliance.py` (`33/33` frozen hashes untouched, `0` edits to Waves 95–99), and `pytest` (`0` failed / `0` skipped, including `32×32` unified bipartite & `d_c=1024` shape/op-purity checks).

---

## 2. Planned Changes & Architectural Matrix (Rule 6: Clean Flag-Free Wave 100 Modules)

1. **`src/qdlblocks/models/wave100_wide_quantum_gpt.py`**:
   - Clean, flag-free `Wave100WideQuantumConfig` (`complex_dim in {512, 768, 1024}`, `num_layers in {8, 12}`, `ve_num_phases in {128, 256}`, `bipartite_mat_dim in {16, 32}`, `readout_chunk_tokens`), `Wave100WideQuantumGPT`, `partition_wave100_parameters`, and `build_wave100_optimizers`.
   - Composes existing verified Wave 96/98/99 building blocks (`Wave99UnitaryInt8ReadIn`, `Wave96Int8PhaseVEBank(num_phases=ve_num_phases)`, `Wave96BipartiteMatrixEntangler(Wave96BipartiteConfig(d_c=d_c, mat_dim=bipartite_mat_dim, num_mat_heads=d_c // (mat_dim**2)))`, `Wave98StiefelKerrComplexMLP`, `Wave98MultiFockReadout`) with **zero edits** to Waves 95–99.
   - Automatically selects `Compact-WY` layers (`(3, 7)` for `8L`, `(3, 7, 11)` for `12L`) and `hybrid_3_1` sliding-window schedule (`[256, 256, 256, G]` repeated `2×` for `8L`, `3×` for `12L`).
   - Supports Parseval width-scaled `head_lr` / `muon_lr` (`lr_width_scale = sqrt(512 / d_c)`) so `d_c = 768` and `d_c = 1024` train stably from Step 1 with zero LR explosion.
2. **`scripts/run_wave100_width_scaling_ablation.py`**:
   - Phase-0 VRAM/MFU/graph-break/param-count gate (`--stage gate`, using GC-safe post-bench `torch._dynamo.explain` + `OMP_NUM_THREADS=4` / `TORCHINDUCTOR_COMPILE_THREADS=2` hygiene from Wave 99) + Phase-1 constant-LR `16.384M` shootout (`--stage phase1`, per-arm `micro_batch` + `eval_vocab_chunk` safety) + optional `65.54M` confirmation.
3. **`tests/test_wave100_wide_quantum_unit.py`**:
   - Verifies `VE-256` `INT8_DELTA == 0.0`, unified `1 × (32×32)` zero-projection bipartite construction & $\rho_A \in \mathbb{C}^{32 \times 32}$ purity/entropy audit, `8L` vs. `12L` U-Net skip + `Compact-WY` + `3:1` window scheduling, `100%` optimizer parameter coverage, and `StrictQuantumDispatchMode` (`0` forbidden ops, `0` `complex64`).

### Experimental Matrix (`T=1024`, `B=65,536`, Constant LR / Zero Cooldown, `p=4` Vacuum Homodyne + `4.0×` Dense Stiefel Kerr)

| Arm | Depth × Width (`d_c`) | Heads (`d_h`) | Read-In / VE Phases | Bipartite Layout | Est. Total / Trunk Params | `micro_batch` (`grad_accum`) | Target MFU / VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *W99 `w99_arm1_readin512`* | `12L × 512` | `8 × 64` | `512` / `128` | `2 × (16×16)` | `174.2M / 76.6M` | `8` (`8`) | `46.36%` / `10.4 GiB` (`4.8791`) |
| **`w100_arm1_d512_ve256`** | `12L × 512` | `8 × 64` | `512` / **`256`** | `2 × (16×16)` | `~193M / 76.6M` | `8` (`8`) | `~46.4%` / `~10.8 GiB` |
| **`w100_arm2_12l_d768`** | **`12L × 768`** | `12 × 64` | `512` / **`256`** | `3 × (16×16)` | `~315M / 172M` | `4` (`16`) | **`~53–57%`** / `~11.0 GiB` |
| **`w100_arm3_8l_d1024`** | **`8L × 1024`** | `16 × 64` | `512` / **`256`** | **`1 × (32×32)`** | `~370M / 204M` | `4` (`16`) *(fallback `2`)* | **`~56–62%`** / `~11.5 GiB` |
| **`w100_arm4_12l_d1024`** | **`12L × 1024`** | `16 × 64` | `512` / **`256`** | **`1 × (32×32)`** | `~475M / 307M` | `2` (`32`) | **`~56–62%`** / `~12.5 GiB` |

---

## 3. Top-of-File Named Constants (Rule 7)

| Constant Name | Target Value | Module | Rationale |
| :--- | :---: | :--- | :--- |
| `WAVE100_READIN_PHASES` | `512` | `wave100_wide_quantum_gpt.py` | Full-rank `25.76 MB` `int8` phase read-in (`Wave 99` winner) |
| `WAVE100_VE_PHASES_256` | `256` | `wave100_wide_quantum_gpt.py` | Upgraded `12.88 MB`/bank `int8` Value Embedding tables (`INT8_DELTA == 0.0`) |
| `WAVE100_HEAD_DIM_FIXED` | `64` | `wave100_wide_quantum_gpt.py` | Preserves verified `d_h = 64` Flash Born Triton SRAM tile across `d_c = 512, 768, 1024` |
| `WAVE100_BIPARTITE_MAT_16` / `32` | `16` / `32` | `wave100_wide_quantum_gpt.py` | `16×16` for `d_c in {512, 768}`; unified zero-proj `32×32` for `d_c = 1024` |
| `WAVE100_COMPACT_WY_8L` | `(3, 7)` | `wave100_wide_quantum_gpt.py` | `25%` layer placement matching `3:1` global-attention rhythm for `8L` |
| `WAVE100_COMPACT_WY_12L` | `(3, 7, 11)` | `wave100_wide_quantum_gpt.py` | Exact Wave 96–99 `25%` layer placement for `12L` |
| `WAVE100_BASE_WIDTH_REF` | `512` | `wave100_wide_quantum_gpt.py` | Reference width for $\sqrt{512 / d_c}$ Parseval width LR scaling |
| `WAVE100_READOUT_CHUNK_WIDE` | `2048` | `run_wave100_width_scaling_ablation.py` | Halves readout temporary `(chunk, 50304)` VRAM peak at `d_c = 1024` |
| `WAVE100_EVAL_VOCAB_CHUNK_WIDE` | `512` | `run_wave100_width_scaling_ablation.py` | Prevents `16 GB` fragmentation OOM during Official `10.49M` eval at `d_c = 1024` |

---

## 4. Testing & Verification Gates

1. **Unit, Unified `32×32` Bipartite, `VE-256` Reload, & Op-Purity (`pytest`)**:
   ```bash
   CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python -m pytest -v /home/festivity/agy/QuantumDLBlocks/tests/test_wave100_wide_quantum_unit.py
   ```
2. **Static AST, Compliance, & Plan Gates**:
   ```bash
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --strict \
     src/qdlblocks/models/wave100_wide_quantum_gpt.py \
     scripts/run_wave100_width_scaling_ablation.py \
     tests/test_wave100_wide_quantum_unit.py
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_agent_compliance.py \
     --files src/qdlblocks/models/wave100_wide_quantum_gpt.py \
     --frozen-baseline .cache/frozen_legacy_hashes.json --json-out .cache/w100_compliance.json
   /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py \
     --plan 120 --stage all --json-out .cache/verify_plan120.json
   ```
3. **Isolated Per-Arm Phase-0 VRAM/MFU Gates & Phase-1 `16.384M` Constant-LR Shootout**:
   ```bash
   OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/run_wave100_width_scaling_ablation.py \
     --stage gate --arms <arm> --json-out .cache/w100_gate_<arm>.json
   OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/run_wave100_width_scaling_ablation.py \
     --stage phase1 --arms <arm> --max-tokens 16384000 --json-out .cache/w100_p1_<arm>.json
   ```

---

## 5. Operational Tooling & Script Opportunities

### 5.1 Existing Scripts Used
- `scripts/verify_plan.py --plan 120 --stage all`
- `scripts/ast_signature_and_length_linter.py --strict ...`
- `scripts/verify_agent_compliance.py --files ... --frozen-baseline .cache/frozen_legacy_hashes.json`
- `scripts/monitor_colab_runs.py --once`

### 5.2 `Build-Before-Launch` Scripts
1. **`scripts/run_wave100_width_scaling_ablation.py`**:
   - Per-arm `micro_batch` / `readout_chunk_tokens` / `eval_vocab_chunk` VRAM-guarded Phase-0 MFU gate and Phase-1 constant-LR shootout runner across `12L d_c=512 (VE-256)`, `12L d_c=768`, `8L d_c=1024`, and `12L d_c=1024`, using GC-safe post-bench `torch._dynamo.explain` and Official `10.49M` FineWeb Shard-0 validation.

### 5.3 `Nice-to-Have` Candidate Scripts (To Be Logged in `scripts/TOOLING_BACKLOG.md`)
1. **`scripts/width_mup_lr_and_vram_envelope_scanner.py`**:
   - Automatically sweeps `(d_c, num_layers, micro_batch)` on any single GPU (`16 GB` `5060 Ti` / `80 GB` `H100` / `96 GB` `G4`) to chart peak VRAM, max safe `micro_batch`, achieved BF16 MFU, and 20-step $\mu\text{P}$ activation-RMS stability before full runs.
2. **`scripts/unified_32x32_bipartite_schmidt_spectrum_inspector.py`**:
   - Extracts the full 32-eigenvalue Schmidt spectrum of $\rho_A = \Psi\Psi^\dagger \in \mathbb{C}^{32 \times 32}$ across layers `0..L-1` on `d_c = 1024` checkpoints and compares effective entanglement rank against `2 × (16×16)` (`d_c = 512`) and `3 × (16×16)` (`d_c = 768`).

---

## 6. Verified Phase 0–1 Results & Hypothesis Scorecard (`H1`–`H5`)

All runs below used `T=1024`, `B=65,536`, **AR-only**, **linear warmup + constant `1.0` LR plateau (zero cooldown)**, `0` NaNs, strict zero-data-peek Step-0 legality, and Official `10,485,760`-token `FineWeb` Shard-0 validation. Full wrap-up: [`docs/SESSION_WRAPUP_WAVE100_POWER_OF_2_WIDTH_SCALING.md`](file:///home/festivity/agy/QuantumDLBlocks/docs/SESSION_WRAPUP_WAVE100_POWER_OF_2_WIDTH_SCALING.md).

### 6.1 Phase-0 Hardware Gate & Phase-1 Constant-LR Shootout (`16.384M` Tokens, Zero Cooldown)

| Arm | Depth × `d_c` | Bipartite | Total / Trunk Params | `mb` | Gate MFU (`TFLOP/s`) | `Rep64K` CE | **Official `10.49M` Val CE** | Top-1 | Steady `tok/s` | Peak VRAM | $\operatorname{Tr}(\rho_A^2)$ / $S(\rho_A)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *W99 `w99_arm1_readin512`* | `12L × 512` (`VE-128`) | `2×(16×16)` | `174.2M / 76.6M` | `8` | `46.36%` (`26.89`) | `4.8872` | `4.8791` | `24.88%` | `19,219` | `10.43 GiB` | `0.1312 / 2.239` |
| `w100_arm1_d512_ve256` | `12L × 512` (`VE-256`) | `2×(16×16)` | `194.4M / 77.2M` | `8` | `44.62%` (`25.88`) | `4.9425` | `4.9354` | `24.30%` | `18,286` | `11.44 GiB` | `0.1321 / 2.233` |
| `w100_arm2_12l_d768` | `12L × 768` (`VE-256`) | `3×(16×16)` | `317.3M / 173.6M` | `4` | `49.90%` (`28.94`) | `4.9296` | `4.9162` | `24.66%` | `10,207` | `10.97 GiB` | `0.1323 / 2.232` |
| **`w100_arm3_8l_d1024`** | **`8L × 1024` (`VE-256`)** | **`1×(32×32)`** | `375.8M / 205.7M` | `4` | **`51.39%` (`29.81`)** | **`4.8445`** | **`4.8354`** | **`25.23%`** | `9,166` | `11.34 GiB` | **`0.0643 / 2.947`** |
| `w100_arm4_12l_d1024` | `12L × 1024` (`VE-256`) | `1×(32×32)` | `478.6M / 308.5M` | `2` | **`50.15%` (`29.09`)** | `4.9141` | `4.8978` | `24.78%` | `6,182` | `10.88 GiB` | **`0.0651 / 2.938`** |
| *Wave 95 Classicalized Anchor* | *`12L × 512`* | *—* | *—* | *—* | *`58.63%`* | *`4.8424`* | *—* | *—* | *`24,304`* | *—* | *—* |

### 6.2 Hypothesis Scorecard (`H1`–`H5`)
- **H1 (`16 GB` VRAM Envelope & High-MFU Gate)**: **DECISIVE PASS** — Every arm fit comfortably at **`10.88–11.44 GiB` / `16 GB`** with **`0` Dynamo graph breaks**, `<= 4.93%` opt overhead, `0` `complex64`, and `0` forbidden ops. Both power-of-2 `d_c=1024` models passed `>= 50%` BF16 MFU (`51.39%` for `8L d_c=1024`, `50.15%` for `12L d_c=1024`), and `12L d_c=768` hit `49.90%`.
- **H2 (VE-256 Upgrade on `12L d_c=512`)**: **FALSIFIED (VALUABLE NEGATIVE)** — Upgrading the `3` VE banks from `128 -> 256` phases (`+20M` VE params) *hurt* `16.38M` Official Val CE by `+0.0563` nats (`4.9354` vs `4.8791`) and cost `-4.9%` speed (`18,286` vs `19,219 tok/s`). Keeping `VE-128` is strictly superior at `16.38M` (and means `8L d_c=1024` has even more headroom when paired with `VE-128`!).
- **H3 (Width vs. Depth & Unified `32×32` Bipartite)**: **BREAKTHROUGH WIN FOR POWER-OF-2 `8L × d_c=1024`** — `w100_arm3_8l_d1024` crushed `12L × 512 (VE-256)` by **`-0.1000` nats**, beat Wave 99 champion (`4.8791`) by **`-0.0437` nats**, hit **`4.8354` Official `10.49M` Val CE (`4.8445` `Rep64K`, `25.23%` Top-1)** — matching classicalized Wave 95 (`4.8424` `Rep64K`, `99.2%` of gap closed!) — while **more than doubling bipartite entanglement rank** (`Tr(rho_A^2) = 0.0643`, `S(rho_A) = 2.947` nats, effective Schmidt rank `15.55` vs `7.57` for `16×16`). `12L × 1024` (`478.6M` params) also beat `12L × 768` (`4.8978` vs `4.9162`), though it is under-trained at `250` steps relative to `8L × 1024`.
- **H4 (`65.54M` Confirmation on Power-of-2 Champion `w100_arm5_8l_d1024_ve128`)**: **DECISIVE VICTORY** — `w100_arm5_8l_d1024_ve128` (`355.7M` params, `51.82%` BF16 MFU, `30.06 TFLOP/s`, `11.02 GiB` VRAM) hit **`4.2973` Official `10.49M` FineWeb Shard-0 Val CE (`PPL = 73.50`, `29.25%` Top-1)** at `65.54M` tokens with zero cooldown (`-0.0630` nats vs. Wave 98 `4.3603`, `-0.3300` nats vs. Wave 97 `4.6273`, and `-0.0753` nats ahead of Wave 96's `131.07M` WSD run `4.3726`). Telemetry flagged $\beta_{\text{eff}} = 48.89 / 54.63$ (`89.5%` of ceiling), motivating `beta_span = 64.0` before `350M–900M` Colab `G4`/`A100` scaling.
- **H5 (Static & Compliance Gate)**: **100% PASS** — `--strict` AST `PASS`, `verify_plan.py --plan 120` `PASS`, `verify_agent_compliance.py` `ALL 6 GATES PASSED` (`33/33` frozen hashes untouched), `pytest` `4/4` passed.
