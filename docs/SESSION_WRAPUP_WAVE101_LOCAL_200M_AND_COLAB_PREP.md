# Session Wrap-Up — Wave 101 (`EXPERIMENT_PLAN_121.md`): Empirical Critical Batch Probe, Local `200M`-Token Sub-`4.00` Pure-Quantum Milestone, & Colab `G4`/`A100` Readiness

**Date**: 2026-11-27  
**Plan**: [`EXPERIMENT_PLAN_121.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_121.md)  
**Hardware Executed**: Local `NVIDIA GeForce RTX 5060 Ti (16 GB)` (`58.0 TFLOP/s` BF16 dense peak) — Colab `G4` / `H100` / `A100` provisioning returned HTTP `503 Service Unavailable` on `POST /tun/m/assign` across 4 checks (`01:26`, `02:35`, `04:11`, `07:46–07:50` local time, including after upgrading `colab` CLI to `0.8.0`).  
**Benchmark Standard**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, `V = 50,257`, `<BOS> = 50,256`), AR-only, strict zero-data-peek Step-0 legality, Official `10,485,760`-token FineWeb Shard-0 validation (`evaluate_qubit_ensemble_shard0_validation`).

---

## 1. Headline Breakthroughs

1. **First Sub-`4.00` Official `10.49M` FineWeb Val CE (Zero Cooldown!)**:
   - **`w101_local_8l_d1024_beta64_200m`** (`Wave101ColabQuantumGPT`, `8L × d_c = 1024`, unified `1 × (32×32)` bipartite state, `512`-phase Stiefel `int8` Read-In, `VE-128`, `4.0×` Dense `STIEFEL_QUAD_KERR` MLP, `p = 4` Vacuum Homodyne with `beta_span = 64.0`, `355.69M` total / `205.70M` trunk params):
   - Reached **`3.9592` Official `10.49M` FineWeb Shard-0 Val CE (`Val PPL = 52.42`, `Top-1 = 31.86%`)** at `200.02M` tokens with **constant LR (`0.0` cooldown)**, **`0` NaN steps**, **`11.02 GiB` peak VRAM**, and **`9,349.3 tok/s`** steady throughput (`356.72 min` wall).
   - Checkpoint ready for seamless Colab resume (`200M → 900M`): [`.cache/checkpoints/wave101/w101_local_8l_d1024_beta64_200m_final.pt`](file:///home/festivity/agy/QuantumDLBlocks/.cache/checkpoints/wave101/w101_local_8l_d1024_beta64_200m_final.pt) (`1.9 GiB`).

2. **Empirical Critical Batch Size ($\widehat{B}_{\text{simple}}$) & `PolarExpress` Cosine Calibration**:
   - Measured via [`scripts/wave101_critical_batch_and_polar_cosine_probe.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/wave101_critical_batch_and_polar_cosine_probe.py) (artifact: [`.cache/w101_critical_batch_probe.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w101_critical_batch_probe.json)):
     - `step0_init` (`0M`): $\widehat{B}_{\text{simple}}(\text{all}) = 86,920$, `trunk_muon` $= 82,723$, `readout_head` $= 2,533$, `phase_tables` $= 1,109,084$.
     - `ckpt_65m` (`65.54M`): $\widehat{B}_{\text{simple}}(\text{all}) = 23,842$, `trunk_muon` $= 33,605$, `readout_head` $= 3,495$, `phase_tables` $= 334,361$.
     - `PolarExpress` update cosine vs `262K` at `65.54M`: `64K = 0.455`, `128K = 0.679` — proving `StiefelMuon` tail singular directions and `phase_tables` scale cleanly to `128K–256K` while AdamW `readout_head` needs conservative LR scaling (`1.00× → 1.10× → 1.15×`).
   - **Live Validation of `64K → 128K` Progressive Batch Transition**: Transition at Step `1000` (`65.54M` tokens) caused **zero loss spike**, lifted throughput from `9,196 → 9,425 tok/s` (`+2.5%`), and drove `Val CE` smoothly from `4.3036 → 4.0487 → 3.9592`.

3. **Critical Discovery for `350M–900M` Scaling (`beta_eff` Saturated `95.5%` of `beta_span = 64.0`)**:
   - Raising `beta_span` from `32.0 → 64.0` ($\beta_{\max} = 86.63$) immediately unlocked headroom (`beta_eff = 74.14` at `65.5M` vs Wave 100's old `54.63` ceiling), **and by `200M` tokens `beta_eff` already reached `82.77 / 86.63` (`95.5%`)**!
   - **Actionable Recommendation for `350M–900M` Colab Runs**: Raise `--beta-span 128.0` ($\beta_{\max} = 150.63$) before launching fresh `350M–900M` Colab runs (or allow dynamic `beta_span` expansion when resuming from `200M`).

---

## 2. Verified `200M`-Token Official `10.49M` FineWeb Shard-0 Trajectory

Artifact: [`.cache/w101_local_8l_d1024_beta64_200m.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w101_local_8l_d1024_beta64_200m.json)

| Milestone | Step | Batch (`Muon / Head LR`) | Official `10.49M` Val CE | Val PPL | Top-1 | $\beta_{\text{eff}} / 86.63$ | $\cos\theta_{\text{vac}}$ | $\operatorname{Tr}(\rho_A^2)$ | $S(\rho_A)$ | Wall (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`65.54M`** | `1000` | `64K` (`1.00× / 1.00×`) | `4.3036` | `73.97` | `29.17%` | `74.14` (`85.6%`) | `0.9689` | `0.0648` | `2.940` | `118.9` |
| **`131.07M`** | `1500` | `128K` (`1.25× / 1.10×`) | `4.0487` | `57.32` | `31.13%` | `79.99` (`92.3%`) | `0.9706` | `0.0646` | `2.942` | `234.8` |
| **`200.02M`** | `2026` | `128K` (`1.25× / 1.10×`) | **`3.9592`** | **`52.42`** | **`31.86%`** | **`82.77` (`95.5%`)** | `0.9696` | **`0.0642`** | **`2.948`** | `356.7` |

*(Zero cooldown applied across all 200M tokens; `Rep64K` at `200.02M` was `3.9598`, within `0.0006` nats of Official `10.49M` `3.9592`!)*

---

## 3. Verification & Hygiene Gate Status

- [`scripts/verify_plan.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/verify_plan.py) (`--plan 121 --stage all`): **`overall_pass=True`** ([`.cache/verify_plan121.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/verify_plan121.json)).
- [`scripts/verify_agent_compliance.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/verify_agent_compliance.py): **`ALL 6 GATES PASSED`** (`0` violations, `33/33` frozen legacy hashes untouched, `0` edits to Waves 95–100) ([`.cache/w101_compliance.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w101_compliance.json)).
- Unit tests (`tests/test_wave101_colab_scaling_unit.py`): **`2/2` passed** (`0` forbidden ops, `0` `complex64`, `INT8_DELTA == 0.0`, exact checkpoint resume parity).
- Local GPU hygiene: `0` active compute processes on `RTX 5060 Ti`.

---

## 4. Ready-to-Run Colab `G4` / `A100` Commands (Once Google `503` Clears)

- **Fresh `350M` / `900M` Fleet Launch**:
  ```bash
  /home/festivity/agy/QuantumDLBlocks/.venv/bin/python /home/festivity/agy/QuantumDLBlocks/scripts/colab_fleet.py launch --manifest /home/festivity/agy/QuantumDLBlocks/configs/wave101_colab_g4_fleet.json --only w101_g4_8l_d1024_350m
  ```
- **Or Resume `200M → 900M` Directly** by uploading [`.cache/checkpoints/wave101/w101_local_8l_d1024_beta64_200m_final.pt`](file:///home/festivity/agy/QuantumDLBlocks/.cache/checkpoints/wave101/w101_local_8l_d1024_beta64_200m_final.pt) and invoking `scripts/run_wave101_colab_scaling.py --resume ... --target-tokens 900000000 --cooldown-fraction 0.20` (note: consider bumping `--beta-span 128.0` for fresh runs so `beta_eff` stays uncapped past `200M`).
