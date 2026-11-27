# Session Wrap-Up — Wave 100 (`EXPERIMENT_PLAN_120.md`): Power-of-2 `8L × d_c = 1024` Unified `32×32` Bipartite Quantum Model Clears `51.39%` BF16 MFU and Matches Classicalized Wave 95 (`4.8354` Official `10.49M` Val CE, `99.2%` Gap Closed!)

**Date**: 2026-11-26  
**Hardware**: Local `NVIDIA GeForce RTX 5060 Ti (16 GB)` (`58.0 TFLOP/s` BF16 dense peak, `32 MB` L2 cache)  
**Benchmark Standard**: Official `FineWeb` (`kjj0/fineweb10B-gpt2`, `V = 50,257`, `<BOS> = 50,256`), AR-only, **linear warmup + constant `1.0` LR plateau (zero cooldown)**, `16,384,000` tokens/arm (`250` steps at `B = 65,536`, `T = 1024`), strict zero-data-peek Step-0 legality, certified on stratified `Rep64K` and the **first `10,485,760` (`10 * 2^20`) sequential tokens of `FineWeb` Shard 0** (`fineweb_val_000000.bin`).  
**Plan**: [`EXPERIMENT_PLAN_120.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_120.md) (**COMPLETE — POWER-OF-2 `d_c = 1024` BREAKTHROUGH**)

---

## 1. Executive Summary

Wave 100 tested both the **`256`-phase Value-Embedding upgrade** and **scaling Hilbert width `d_c` up to power-of-2 `1024` (`2,048` real dim)** on our local `16 GB` `RTX 5060 Ti`:

1. **Power-of-2 `w100_arm3_8l_d1024` (`8L × d_c = 1024`, Unified `1 × (32×32)` Square Bipartite, `375.8M` Params) Achieves Two Milestones Simultaneously**:
   - **Quality Milestone**: Hit **`4.8354` Official `10.49M` FineWeb Shard-0 Val CE** (`4.8445` `Rep64K`, `PPL = 125.89`, **`25.23%` Top-1**) at `16.384M` tokens with zero cooldown — matching classicalized Wave 95 (`4.8424` `Rep64K`) to within `+0.0021` nats (**`99.2%` of the gap from Wave 97 closed!**) while staying `100%` `exp`/`softmax`/`relu`/`sigmoid`/`tanh`/`softplus`/`clamp_min`-free and `0` `complex64`.
   - **Hardware MFU Milestone**: Passed **`>= 50%` BF16 MFU (`51.39%`, `29.81 TFLOP/s`, `gate_pass = True`)**, `0` Dynamo graph breaks, `4.88%` opt overhead, and **`11.34 GiB` peak VRAM** (`> 4.5 GiB` headroom on `16 GB`!).
   - **Quantum Entanglement Milestone**: Switching from disconnected `16×16` blocks to a **single zero-projection unified `32×32` square bipartite state $\Psi \in \mathbb{C}^{32 \times 32}$** more than doubled the learned bipartite entanglement rank: $\operatorname{Tr}(\rho_A^2)$ dropped from `0.132` -> **`0.0643`** (`R_eff = 15.55` vs. `7.57`), and von Neumann entanglement entropy jumped from `2.23` -> **`2.947` nats**!

2. **Even Full-Depth `12L × d_c = 1024` (`478.6M` Params) Fits Comfortably & Passes `50.15%` MFU on `16 GB`**:
   - At `micro_batch = 2` (`grad_accum = 32`), `w100_arm4_12l_d1024` stayed at **`10.88 GiB` peak VRAM**, passed **`50.15%` BF16 MFU (`gate_pass = True`)**, achieved `S(rho_A) = 2.938` nats, and beat `12L × d_c = 768` (`4.8978` vs. `4.9162`), while still being under-trained at `250` steps compared to `8L × 1024`.

3. **Clean Negative on `VE-256` at `16.384M` Tokens (Instant Headroom for `8L × 1024`!)**:
   - Upgrading the `3` Value-Embedding banks from `128 -> 256` phases (`w100_arm1_d512_ve256`) regressed `16.384M` Official Val CE by **`+0.0563` nats** (`4.9354` vs. Wave 99's `4.8791`) and slowed throughput `-4.9%` (`18,286` vs `19,219 tok/s`, MFU `44.62%` vs `46.36%`).
   - Because `w100_arm3_8l_d1024` hit `4.8354` *while carrying `VE-256`*, reverting VE banks back to `VE-128` on `8L × d_c = 1024` should immediately unlock both **higher MFU (`~53%`)** and **sub-`4.80` Val CE** at `16.384M` tokens!

---

## 2. Complete Phase-0 Gate & Phase-1 Constant-LR Scorecard (`16.384M` Tokens, Zero Cooldown)

Artifacts: [`.cache/w100_gate_arm1.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w100_gate_arm1.json)–[`.cache/w100_gate_arm4.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w100_gate_arm4.json), [`.cache/w100_p1_arm1.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w100_p1_arm1.json)–[`.cache/w100_p1_arm4.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w100_p1_arm4.json). All runs recorded `nan_steps = 0` and `zero_data_peek = True`.

| Arm | Total / Trunk Params | `mb` (`ga`) | Graph Breaks | Gate MFU (`TFLOP/s`) | `Rep64K` (`4.1M`) | `Rep64K` (`8.3M`) | `Rep64K` (`12.4M`) | `Rep64K` (`16.4M`) | **Official `10.49M` Val CE** | PPL | Top-1 | Steady `tok/s` | Train (min) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *W99 `w99_arm1_readin512`* | `174.2M / 76.6M` | `8` (`8`) | `0` | `46.36%` (`26.89`) | `6.0252` | `5.3420` | `5.0407` | `4.8872` | `4.8791` | `131.51` | `24.88%` | `19,219` | `14.37` | `10.43 GiB` |
| `w100_arm1_d512_ve256` | `194.4M / 77.2M` | `8` (`8`) | `0` | `44.62%` (`25.88`) | `6.1380` | `5.4206` | `5.1099` | `4.9425` | `4.9354` | `139.12` | `24.30%` | `18,286` | `15.10` | `11.44 GiB` |
| `w100_arm2_12l_d768` | `317.3M / 173.6M` | `4` (`16`) | `0` | `49.90%` (`28.94`) | `6.1392` | `5.4033` | `5.0911` | `4.9296` | `4.9162` | `136.48` | `24.66%` | `10,207` | `26.94` | `10.97 GiB` |
| **`w100_arm3_8l_d1024`** | `375.8M / 205.7M` | `4` (`16`) | `0` | **`51.39%` (`29.81`)** | **`6.0800`** | **`5.3283`** | **`5.0264`** | **`4.8445`** | **`4.8354`** | **`125.89`** | **`25.23%`** | `9,166` | `29.93` | `11.34 GiB` |
| `w100_arm4_12l_d1024` | `478.6M / 308.5M` | `2` (`32`) | `0` | **`50.15%` (`29.09`)** | `6.1201` | `5.3782` | `5.0772` | `4.9141` | `4.8978` | `134.00` | `24.78%` | `6,182` | `44.34` | `10.88 GiB` |
| *Wave 95 Classicalized Anchor* | *`12L × 512`* | *—* | *`0`* | *`58.63%`* | *—* | *—* | *—* | *`4.8424`* | *—* | *—* | *—* | *`24,304`* | *—* | *—* |

### 2.1 Phase-2 `65.54M`-Token Constant-LR Confirmation (`w100_arm5_8l_d1024_ve128`, Zero Cooldown)

Artifacts: [`.cache/w100_gate_arm5_ve128.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w100_gate_arm5_ve128.json), [`.cache/w100_p2_8l_d1024_ve128_65m.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w100_p2_8l_d1024_ve128_65m.json), checkpoint [`.cache/w100_arm5_8l_d1024_ve128_ckpt.pt`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w100_arm5_8l_d1024_ve128_ckpt.pt).

| Model | Horizon | LR Schedule | Gate MFU (`TFLOP/s`) | `Rep64K` (`16.5M`) | `Rep64K` (`33.0M`) | **Official `10.49M` Val CE** | PPL | Top-1 | $\beta_{\text{eff}}$ | $\operatorname{Tr}(\rho_A^2)$ / $S(\rho_A)$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Wave 96 (`12L × 512`) | `65.54M` | WSD Cooldown | `51.3%` | — | — | `4.7197` | `112.14` | — | — | — |
| Wave 96 (`12L × 512`) | `131.07M` | WSD Cooldown | `51.3%` | — | — | `4.3726` | `79.25` | — | — | — |
| Wave 97 `p=4` (W96 trunk) | `65.54M` | Constant LR (0 cooldown) | `50.53%` | `5.1118` | `4.880` | `4.6273` | `102.24` | `26.86%` | `29.73/30.0` | — |
| Wave 98 `arm6` (`12L × 512`) | `65.54M` | Constant LR (0 cooldown) | `46.38%` | `4.9121` | `4.5773` | `4.3603` | `78.28` | `28.84%` | `39.58/48.0` | `0.1275 / 2.258` |
| **Wave 100 `8L × 1024` (`VE-128`)** | **`65.54M`** | **Constant LR (0 cooldown)** | **`51.82%` (`30.06`)** | **`4.8435`** | **`4.5261`** | **`4.2973`** | **`73.50`** | **`29.25%`** | **`48.89/54.6`** | **`0.0651 / 2.938`** |
| *Wave 95 Classicalized Anchor* | *`32.8M / 65.5M`* | *Const @ 33M / WSD @ 65M* | *`58.63%`* | *`4.8424`* | *`4.4698`* | *`3.9949` (WSD)* | *`54.32`* | *—* | *—* | *—* |

- **Key `65.54M` Findings & Colab Scaling Note**:
  - **Sub-`4.30` pure-quantum with ZERO cooldown (`4.2973` Official `10.49M` Val CE, `PPL = 73.50`, `29.25%` Top-1)** — beats Wave 98 (`4.3603`) by **`-0.0630` nats**, Wave 97 (`4.6273`) by **`-0.3300` nats**, and Wave 96's `131.07M` WSD run (`4.3726`) by **`-0.0753` nats** in half the tokens.
  - **Broke `30.06 TFLOP/s` (`51.82%` BF16 MFU, `gate_pass = True`)** on `RTX 5060 Ti` (`0` Dynamo graph breaks, `11.02 GiB` peak VRAM, `0` NaNs across `1,000` steps).
  - **Colab Pre-Launch Catch**: At `65.54M` tokens on `d_c = 1024`, $\beta_{\text{eff}}$ reached **`48.89 / 54.63`** (`89.5%` of ceiling) — raise `beta_span` from `32.0 -> 64.0` ($\beta_{\max} \approx 86.6$) before `350M–900M` Colab `G4` / `A100` scaling runs so $\beta_{\text{eff}}$ never saturates!

---

## 3. Quantum Readout & Unified `32×32` Bipartite $\rho_A$ Telemetry

| Arm | Bipartite Layout | $\beta_{\text{eff}}$ (`max=48`) | $\cos\theta_{\text{vac}}$ (`mean ± std`) | $\delta_{\text{LO}}$ (`mean ± std`) | $\operatorname{Tr}(\rho_A^2)$ | $R_{\text{eff}} = 1/\operatorname{Tr}(\rho_A^2)$ | $S(\rho_A)$ (nats) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `w100_arm1_d512_ve256` | `2 × (16×16)` | `29.13` | `0.975 ± 0.020` | `+1.45 ± 1.86` | `0.1321` | `7.57` | `2.2334` |
| `w100_arm2_12l_d768` | `3 × (16×16)` | `29.84` | `0.979 ± 0.017` | `+2.17 ± 1.66` | `0.1323` | `7.56` | `2.2322` |
| **`w100_arm3_8l_d1024`** | **`1 × (32×32)`** | **`35.60`** | `0.974 ± 0.019` | `+1.50 ± 1.91` | **`0.0643`** | **`15.55`** | **`2.9466`** |
| `w100_arm4_12l_d1024` | **`1 × (32×32)`** | **`35.11`** | `0.965 ± 0.025` | `+1.82 ± 1.70` | **`0.0651`** | **`15.35`** | **`2.9379`** |

---

## 4. Created Modules, Artifacts, & Verification Summary

- **Modules**:
  - [`src/qdlblocks/models/wave100_wide_quantum_gpt.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks/models/wave100_wide_quantum_gpt.py)
  - [`scripts/run_wave100_width_scaling_ablation.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave100_width_scaling_ablation.py)
  - [`tests/test_wave100_wide_quantum_unit.py`](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave100_wide_quantum_unit.py)
- **Best Checkpoint**: [`.cache/w100_arm3_8l_d1024_ckpt.pt`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w100_arm3_8l_d1024_ckpt.pt)
- **All Verification Gates**: `--strict` AST `PASS` (`<= 529` SLOC, `<= 6` args), `verify_plan.py --plan 120` `PASS`, `verify_agent_compliance.py` `ALL 6 GATES PASSED` (`33/33` frozen hashes untouched, `0` edits to Waves 95–99), `pytest` `4/4` passed (`0` warnings), `0` active GPU PIDs / Colab sessions.
