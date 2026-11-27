# Experiment Plan 121 (Wave 101): Colab `G4 (96 GB)` / `A100 (80 GB)` Large-Batch Scaling (`350M–900M` FineWeb Tokens) for Power-of-2 `d_c = 1024` Unified `32×32` Bipartite Quantum LMs (`beta_span = 64.0`, `micro_batch = 32`, `64K -> 128K -> 256K` Ramp)

**Status**: **PHASE 1 COMPLETE (Local `200M` Verified: `3.9592` Official `10.49M` Val CE, zero cooldown) — COLAB `G4`/`A100` BLOCKED BY GOOGLE `503 Service Unavailable`**  
**Benchmark Harness**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, GPT-2 BPE `V = 50,257`, `<BOS> = 50,256`, `9` training shards = `900,000,000` tokens), AR-only, **zero-data-peek Step-0 legality**, evaluated mid-run on stratified `Rep64K` (`evaluate_qubit_ensemble_rep64k`) and at major milestones (`65M / 200M / 350M / 650M / 900M`) on the canonical **first `10,485,760` (`10 * 2^20`) sequential tokens of `FineWeb` Shard 0** (`fineweb_val_000000.bin`) via `evaluate_qubit_ensemble_shard0_validation`.  
**Hardware Targets**: Colab **`G4 (NVIDIA RTX PRO 6000 Blackwell, 96 GB)`** / **`H100 (80 GB)`** / **`A100-SXM4 (80 GB)`**, orchestrated declaratively via `scripts/colab_fleet.py` (`configs/wave101_colab_g4_fleet.json`) and monitored via `scripts/monitor_colab_runs.py`.  
**Verified Local Anchor (Wave 100 on `RTX 5060 Ti 16 GB`)**:
- **`w100_arm5_8l_d1024_ve128`** (`8L × d_c = 1024`, unified `1 × (32×32)` bipartite, `512`-phase Read-In, `VE-128`, `355.7M` params): **`51.82%` BF16 MFU (`30.06 TFLOP/s`)**, **`4.8435` `Rep64K` @ `16.5M`**, **`4.5261` `Rep64K` @ `33.0M`**, and **`4.2973` Official `10.49M` FineWeb Shard-0 Val CE (`PPL = 73.50`, `29.25%` Top-1)** at `65.54M` tokens with **zero cooldown** (`beta_eff = 48.89 / 54.63`).

---

## 1. Empirical Critical Batch Size Calibration (`scripts/wave101_critical_batch_and_polar_cosine_probe.py`)

Before choosing the Wave 101 Colab batch schedule, we directly measured McCandlish's unbiased Gradient Noise Scale $\widehat{B}_{\text{simple}} = \operatorname{Tr}(\Sigma) / \|G\|_2^2$ and `StiefelMuon` 5-step Joint-Complex `PolarExpress` directional cosine $\cos(\operatorname{Polar}(G_B), \operatorname{Polar}(G_{262\text{K}}))$ across $B \in \{4\text{K} \dots 262\text{K}\}$ on `w100_arm5_8l_d1024_ve128` at **Step 0** vs. **`65.54M` tokens** (artifact: [`.cache/w101_critical_batch_probe.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w101_critical_batch_probe.json)):

| Checkpoint | Loss | $\widehat{B}_{\text{simple}}$ (`all`) | $\widehat{B}_{\text{simple}}$ (`trunk_muon`) | $\widehat{B}_{\text{simple}}$ (`readout_head`) | $\widehat{B}_{\text{simple}}$ (`phase_tables`) | Polar Cos (`64K` vs `262K`) | Polar Cos (`128K` vs `262K`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`step0_init` (`0M`)** | `9.149` | `86,920` | `82,723` | `2,533` | `1,109,084` | `0.411` *(attn)* | `0.599` *(attn)* |
| **`ckpt_65m` (`65.5M`)** | `4.401` | `23,842` | `33,605` | `3,495` | `334,361` | **`0.455`** | **`0.679`** |

**Direct Schedule Consequences**:
1. **Why we start at `64K` (`0M -> 65M`), NOT `256K`**: The AdamW `readout_head` (`B_simple = 2.5K -> 3.5K`) and the top Euclidean trunk modes (`B_simple = 82.7K -> 33.6K`) need dense early optimizer steps; `B = 65,536` (`mb = 32, ga = 2`) matches Step-0 trunk $B_{\text{simple}}$ cleanly.
2. **Why `StiefelMuon` + `phase_tables` still scale cleanly to `128K -> 256K` past `65M`**: Because `PolarExpress` equalizes all `1,024` singular values to `1.0`, its directional cosine at `65.5M` is still `0.455` at `64K` and `0.679` at `128K` (tracking $\sqrt{B / 262\text{K}}$), while `phase_tables` have $\widehat{B}_{\text{simple}} = 334\text{K}$ tokens. Therefore, ramping **`64K (0–65M) -> 128K (65–200M) -> 256K (200M+)`** while scaling **`muon_lr` / `phase_lr` by `1.0× -> 1.25× -> 1.45×`** and keeping **AdamW `head_lr` conservative (`1.0× -> 1.10× -> 1.15×`)** matches each parameter group's measured noise scale!

---

## 2. Hypotheses & Quantitative Success Gates (`H1`–`H5`)

- **H1 (`G4 96 GB` / `A100 80 GB` High-MFU & Zero-Break Gate)**: On `G4 (96 GB)` / `A100 (80 GB)` at `micro_batch = 32` (`readout_chunk_tokens = 4096`), `w101_arm1_8l_d1024_350m` (`355.7M` params) and `w101_arm3_12l_d1024_350m` (`458.5M` params, `mb = 24`) pass **`0` Dynamo graph breaks**, **`<= 2.0%` optimizer overhead** at `B >= 128K`, **`>= 55.0%` BF16 MFU**, **`0` `complex64`**, **`0` forbidden ops**, and `INT8_DELTA == 0.0`.
- **H2 (Uncapped `beta_span = 64.0` Readout Headroom)**: Raising `beta_span` from `32.0 -> 64.0` ($\beta_{\max} = 86.63$ at `d_c = 1024`) prevents the `48.89 / 54.63` (`89.5%`) late-run saturation seen in Wave 100, keeping $\beta_{\text{eff}} / \beta_{\max} < 0.85$ through `350M–900M` tokens with zero NaN steps.
- **H3 (`350M`-Token Milestone & `8L` vs. `12L` Depth Crossover)**:
  - `w101_arm1_8l_d1024_350m` (`355.7M` params, `20%` WSD cooldown `280M -> 350M`) reaches **`<= 3.55` Official `10.49M` FineWeb Shard-0 Val CE** in `~1.5–1.8 hrs` on `G4 (96 GB)`.
  - `w101_arm3_12l_d1024_350m` (`458.5M` params, `12L × d_c = 1024`, `VE-128`) directly tests whether full `12L` depth overtakes `8L` between `150M` and `350M` tokens once the `16 GB` `mb = 2` bottleneck is removed.
- **H4 (`900M`-Token Speedrun Push toward `< 3.28` Pure-Quantum)**: Scaling the winning `d_c = 1024` architecture across all `9` FineWeb training shards (`900M` tokens, `20%` WSD cooldown `720M -> 900M`, `~4.0–4.5 hrs` on `G4 96 GB`) targets **`<= 3.35` Official `10.49M` FineWeb Shard-0 Val CE** (challenging the `3.280` Modded-NanoGPT Speedrun mark with `100%` pure-quantum architecture).
- **H5 (Static, Resume-Safety, & Compliance Gate)**: All Wave 101 files pass `--strict` AST (`<= 1,000` SLOC, `<= 8` args), `verify_plan.py --plan 121`, `verify_agent_compliance.py` (`33/33` frozen hashes untouched, `0` edits to Waves 95–100), and `pytest` (`0` failed / `0` skipped, including `beta_span = 64.0` range check, progressive batch ramp + group-decoupled LR scaling check, and exact checkpoint save/resume parity).

---

## 3. Planned Changes & Fleet Matrix (Rule 6: Clean Flag-Free Wave 101 Modules)

1. **`src/qdlblocks/models/wave101_colab_quantum_gpt.py`**:
   - Clean `Wave101ReadoutBetaConfig` / `Wave101ColabQuantumConfig` extending Wave 100's `Wave100WideQuantumGPT` composition with configurable **`beta_span = 64.0`** (`beta_max = 22.63 + 64.0 = 86.63` at `d_c = 1024`) in a clean subclass/wrapper of `Wave98MultiFockReadout` (zero edits to Wave 98 or Wave 100!), `readout_chunk_tokens = 4096`, `ve_num_phases = 128`, and `build_wave101_optimizers` exposing explicit `(muon_group_scale, head_group_scale)` multipliers for decoupled batch-ramp LR scaling.
2. **`scripts/run_wave101_colab_scaling.py`**:
   - Production Colab `G4` / `A100` scaling runner with:
     - Automatic atomic FineWeb shard downloader/verifier (`fineweb_train_000001..000009.bin` + `fineweb_val_000000.bin`),
     - Progressive batch ramp (`64K -> 128K -> 256K` at configurable token boundaries) with decoupled Muon/Phase vs. AdamW-Head LR scaling,
     - Linear warmup (`100` steps) -> constant `1.0` plateau -> optional WSD linear cooldown (`--cooldown-fraction 0.20`, enabled only for `>= 350M` runs; `0.0` for constant-LR runs),
     - Periodic checkpoint save/resume (`--save-every-tokens 50000000`, `--resume`),
     - Milestone Official `10,485,760`-token FineWeb Shard-0 evaluations + live `monitor_colab_runs.py`-compatible logging (`--out-json`).
3. **`configs/wave101_colab_g4_fleet.json`**:
   - Declarative `scripts/colab_fleet.py` manifest for `G4` / `H100` / `A100-80GB` sessions.
4. **`tests/test_wave101_colab_scaling_unit.py`**:
   - Verifies `beta_span = 64.0` effective $\beta_{\max}$ range, progressive batch-ramp boundary + decoupled LR scaling, exact checkpoint save/resume bit-parity, `INT8_DELTA == 0.0`, and `StrictQuantumDispatchMode` (`0` forbidden ops, `0` `complex64`).

### Colab Fleet Experimental Matrix (`T = 1024`, `p = 4` Vacuum Homodyne `beta_span = 64.0`, `512`-Phase Read-In, `VE-128`, Unified `32×32` Bipartite)

| Arm | Depth × `d_c` | Total / Trunk Params | Target Tokens | Batch Ramp (`mb × ga`) | WSD Cooldown | Est. `G4 (96 GB)` Wall | Target Official `10.49M` CE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`w101_arm1_8l_d1024_350m`** | `8L × 1024` | `355.7M / 205.7M` | `350M` | `64K(32×2) -> 128K(32×4) -> 256K(32×8)` | `20%` (`280M->350M`) | `~1.5–1.8 hrs` | `<= 3.55` |
| **`w101_arm2_8l_d1024_900m`** | `8L × 1024` | `355.7M / 205.7M` | `900M` (`9` shards) | `64K -> 128K -> 256K` | `20%` (`720M->900M`) | `~4.0–4.5 hrs` | `<= 3.35` *(push `< 3.28`)* |
| **`w101_arm3_12l_d1024_350m`** | `12L × 1024` | `458.5M / 308.5M` | `350M` | `64K(24×3/16×4) -> 128K(24×5/32×4) -> 256K` | `20%` (`280M->350M`) | `~2.3–2.6 hrs` | Tests `12L` vs `8L` crossover |

---

## 4. Top-of-File Named Constants (Rule 7)

| Constant Name | Target Value | Module | Rationale |
| :--- | :---: | :--- | :--- |
| `WAVE101_BETA_SPAN_WIDE` | `128.0` | `wave101_colab_quantum_gpt.py` | Raises $\beta_{\max}$ at `d_c=1024` from `54.63 -> 86.63 -> 150.63` (after `200M` local run hit `82.77 / 86.63 = 95.5%`) |
| `WAVE101_COLAB_MICRO_BATCH_8L` | `32` | `run_wave101_colab_scaling.py` | `32,768` tok/fwd (`~57 GiB` on `G4 96GB` / `A100 80GB`) |
| `WAVE101_COLAB_MICRO_BATCH_12L` | `24` | `run_wave101_colab_scaling.py` | Safe `~64 GiB` micro-batch for `458.5M`-param `12L × 1024` on `80–96 GB` |
| `WAVE101_READOUT_CHUNK_COLAB` | `4096` | `run_wave101_colab_scaling.py` | Full Tensor-Core readout chunk on `80–96 GB` GPUs |
| `WAVE101_BATCH_STAGE1_TOKENS` | `65_536` | `run_wave101_colab_scaling.py` | `0M -> 65M` matches measured Step-0 trunk `B_simple = 82.7K` & AdamW readout |
| `WAVE101_BATCH_STAGE2_TOKENS` | `131_072` | `run_wave101_colab_scaling.py` | `65M -> 200M` tracks `PolarExpress` cosine `0.68` & `phase_tables` `334K` |
| `WAVE101_BATCH_STAGE3_TOKENS` | `262_144` | `run_wave101_colab_scaling.py` | `200M -> 900M` maximizes `G4`/`A100` throughput (`< 1%` opt overhead) |
| `WAVE101_RAMP_STAGE1_END` / `STAGE2_END` | `65_536_000` / `200_000_000` | `run_wave101_colab_scaling.py` | Token boundaries for `64K -> 128K -> 256K` batch transitions |
| `WAVE101_MUON_RAMP_MULTS` | `(1.00, 1.25, 1.45)` | `run_wave101_colab_scaling.py` | Empirically bounded `StiefelMuon` & `phase` LR ramp across `64K/128K/256K` |
| `WAVE101_HEAD_RAMP_MULTS` | `(1.00, 1.10, 1.15)` | `run_wave101_colab_scaling.py` | Conservative AdamW `readout_head` LR ramp (`B_simple = 3.5K`) |
| `WAVE101_WSD_COOLDOWN_FRAC` | `0.20` | `run_wave101_colab_scaling.py` | Final `20%` linear cooldown (used only for `>= 350M` scaling runs) |

---

## 5. Testing, Verification, & Operational Tooling

### 5.1 Verification Commands (Pre-Colab Local Gate)
```bash
/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/ast_signature_and_length_linter.py --strict \
  src/qdlblocks/models/wave101_colab_quantum_gpt.py \
  scripts/run_wave101_colab_scaling.py \
  scripts/wave101_critical_batch_and_polar_cosine_probe.py \
  tests/test_wave101_colab_scaling_unit.py
/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_agent_compliance.py \
  --files src/qdlblocks/models/wave101_colab_quantum_gpt.py \
  --frozen-baseline .cache/frozen_legacy_hashes.json --json-out .cache/w101_compliance.json
/home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py \
  --plan 121 --stage all --json-out .cache/verify_plan121.json
CUDA_VISIBLE_DEVICES="" /home/festivity/agy/QuantumDLBlocks/.venv/bin/python -m pytest -v tests/test_wave101_colab_scaling_unit.py
```

### 5.2 Existing Scripts Used
- `scripts/wave101_critical_batch_and_polar_cosine_probe.py` (built & verified above!)
- `scripts/colab_fleet.py launch / status / harvest --manifest configs/wave101_colab_g4_fleet.json`
- `scripts/monitor_colab_runs.py --once` (and `--serve` daemon on `127.0.0.1:8765`)
- `scripts/verify_plan.py`, `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`

### 5.3 `Build-Before-Launch` Scripts
1. **`scripts/wave101_critical_batch_and_polar_cosine_probe.py`** (**BUILT & RUN**): Empirical $\widehat{B}_{\text{simple}}$ & Joint-Complex `PolarExpress` cosine probe across `4K..262K`.
2. **`scripts/run_wave101_colab_scaling.py`**: Full `350M–900M` Colab `G4` / `A100` training runner with atomic shard bootstrap, progressive batch ramp + decoupled LR scaling, checkpoint save/resume, and Official `10.49M` FineWeb Shard-0 milestone certification.

### 5.4 `Nice-to-Have` Candidate Scripts (To Be Logged in `scripts/TOOLING_BACKLOG.md`)
1. **`scripts/wave101_checkpoint_wsd_quench_branch.py`**:
   - Loads any intermediate constant-LR checkpoint (`200M`, `350M`, `650M`) from a `900M` Colab run and executes a fast `50M`-token branched linear WSD cooldown to measure exact quenched Official `10.49M` Val CE without interrupting the main plateau.
2. **`scripts/wave101_beta_and_entanglement_trajectory_plotter.py`**:
   - Plots $\beta_{\text{eff}}(t)$, $\cos\theta_{\text{vac}}(t)$, $\delta_{\text{LO}}(t)$, and unified `32×32` bipartite Schmidt entropy $S(\rho_A)$ across `0M -> 900M` checkpoints alongside the `FineWeb` Val CE scaling law curve.

---

## 6. Verified Local Phase-1 Results (`RTX 5060 Ti 16 GB`, `200.02M` Tokens, Zero Cooldown)

Because Google Colab returned HTTP `503 Service Unavailable` across all four GPU tiers (`G4`, `H100`, `A100 --high-mem`, `A100`) on `POST /tun/m/assign` across four checks (`01:26`, `02:35`, `04:11`, `07:46–07:50`), we validated the Wave 101 architecture (`beta_span = 64.0`, `64K -> 128K` progressive batch ramp with decoupled LR scaling, `0.0` cooldown for clean Colab resume) locally on `RTX 5060 Ti` (`w101_local_8l_d1024_beta64_200m`, artifact: [`.cache/w101_local_8l_d1024_beta64_200m.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w101_local_8l_d1024_beta64_200m.json), checkpoint: [`.cache/checkpoints/wave101/w101_local_8l_d1024_beta64_200m_final.pt`](file:///home/festivity/agy/QuantumDLBlocks/.cache/checkpoints/wave101/w101_local_8l_d1024_beta64_200m_final.pt)):

| Milestone | Step | Batch (`Muon / Head LR`) | Official `10.49M` Val CE | Val PPL | Top-1 | $\beta_{\text{eff}} / 86.63$ | $\operatorname{Tr}(\rho_A^2)$ | $S(\rho_A)$ | Wall (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`65.54M`** | `1000` | `64K` (`1.00× / 1.00×`) | `4.3036` | `73.97` | `29.17%` | `74.14` (`85.6%`) | `0.0648` | `2.940` | `118.9` |
| **`131.07M`** | `1500` | `128K` (`1.25× / 1.10×`) | `4.0487` | `57.32` | `31.13%` | `79.99` (`92.3%`) | `0.0646` | `2.942` | `234.8` |
| **`200.02M`** | `2026` | `128K` (`1.25× / 1.10×`) | **`3.9592`** | **`52.42`** | **`31.86%`** | **`82.77` (`95.5%`)** | **`0.0642`** | **`2.948`** | `356.7` |

**Key Findings**:
1. **First Sub-`4.00` Official `10.49M` Val CE (Zero Cooldown)**: **`3.9592` (`PPL = 52.42`, `Top-1 = 31.86%`)** with `0` NaN steps, `11.02 GiB` peak VRAM, and `9,349.3 tok/s` (`9,197 -> 9,425 tok/s` upon switching `64K -> 128K` at Step `1000` with zero loss spike).
2. **`beta_span = 64.0` Ceiling Hit (`95.5%`) by `200M` Tokens**: Even with `beta_max = 86.63`, `beta_eff` climbed smoothly from `74.14 -> 79.99 -> 82.77`, showing that `350M–900M` Colab runs should bump `--beta-span 128.0` (`beta_max = 150.63`) to stay completely uncapped.
3. **Full Wrap-Up**: [`docs/SESSION_WRAPUP_WAVE101_LOCAL_200M_AND_COLAB_PREP.md`](file:///home/festivity/agy/QuantumDLBlocks/docs/SESSION_WRAPUP_WAVE101_LOCAL_200M_AND_COLAB_PREP.md).
