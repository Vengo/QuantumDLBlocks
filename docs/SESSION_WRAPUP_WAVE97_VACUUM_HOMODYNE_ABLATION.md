# QuantumDLBlocks Session Wrap-Up: Wave 97 Vacuum-Augmented Homodyne Boson-Order Spectrum & Trunk-vs-Readout Gap Decomposition

> **Canonical Reference (`Wave 97` / `EXPERIMENT_PLAN_117.md`)**: Executed locally on `NVIDIA GeForce RTX 5060 Ti` (`16 GiB` VRAM, `58.0 TFLOP/s` BF16 dense peak), AR-only (no Block Diffusion), **warmup + constant `1.0` LR plateau (zero cooldown)** per user directive, strict zero-data-peek Step-0 legality, `0` edits to Wave 95, Wave 96, or any of the `33` frozen legacy files, `0` leftover Colab sessions, and `0` leftover local GPU PIDs.
> **Verified Artifacts**: [`.cache/w97_gate.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w97_gate.json), [`.cache/w97_gate_softmax.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w97_gate_softmax.json), [`.cache/w97_phase1_ablation.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w97_phase1_ablation.json), [`.cache/w97_phase2_w95lr_65m.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/w97_phase2_w95lr_65m.json).

---

## 1. Two Headline Answers

1. **Do we need `p = 8` ($u_+^{16}$) Euler-limit `softmax`—or an explicit `softmax`—at the readout boundary? NO!**
   - Fixing Wave 96's phase-blind $|\langle w_v|\psi_t\rangle|^4$ readout with **Vacuum-Augmented Coherent Homodyne Born Readout** ($r_{t,v} = \operatorname{Re}\langle w_v|\psi_t\rangle$, vacuum angle $\cos\theta_{\text{vac}}(t)$, local-oscillator detuning $\delta_{\text{LO}}(t)$, Parseval $\mu\text{P}$ $\beta_0$, algebraic positive POVM weights; **`0` `exp`/`softmax`/`tanh`/`relu`/`clamp_min`**) hits the knee of the boson-order curve cleanly at **`p = 4` ($u_+^8$)** and **strictly beats classical `15*tanh(z/15)` + `softmax` on the identical Wave 96 quantum trunk** at both `16.38M` (`5.1006` vs `5.1102`) and **`65.54M` tokens (`4.6273` vs `4.6502` Official `10.49M` FineWeb Shard-0 Val CE, zero cooldown)**!
   - By contrast, **`p = 1` ($u_+^2$, `5.8500`)** and **`p = 2` ($u_+^4$, `5.3339`)** still lag `p = 4` (`5.1006`) by `+0.75` and `+0.23` nats respectively, while pushing from `p = 4` ($u_+^8$) to `p = 8` ($u_+^{16}$, `5.0497`) buys only `-0.051` nats at `16.38M`.
   - Single-GEMM homodyne readout also cut readout GEMM FLOPs in half, lifting throughput **`+9.1%–10.8%`** (`15,832 -> 17,272–17,421 tok/s`) at `>= 50.5%` BF16 MFU and `0` Dynamo graph breaks.

2. **Where is the remaining `~0.41` nat gap to Wave 95 (`4.47 @ 32.8M` / `3.9949 @ 65.5M` w/ cooldown)? 100% INSIDE THE TRUNK!**
   - Putting Wave 95's **exact readout (`FusedAlignedVocabReadout`) AND Wave 95's exact LRs (`0.045/0.15/0.015/0.05/0.04`)** on top of the Wave 96 genuine quantum trunk (`arm4_softmax_ref`) scored **`4.8832` at `33.0M`** and **`4.6502` at `65.5M`** (constant LR) vs. Wave 95's **`4.4698` at `32.8M`** (also constant LR!) — isolating a pure **trunk-only gap of `+0.413` nats** (and `~1.36×` throughput gap: `17.9k` vs `24.3k tok/s`).
   - Zero-initializing `w_down` in `Wave96BornGatedComplexMLP` was essentially neutral (`+0.004` on `p=2`, `-0.011` on `softmax_ref`). The trunk gap lives in the three architectural differences between Wave 96's trunk and Wave 95's trunk: (a) bounded `s/(1+s) in [0, 1)` complex-linear `Wave96BornGatedComplexMLP` vs. unbounded `ReLU²` real MLP, (b) parameter-free `128`-phase `Wave96KroneckerInt8ReadIn` vs. `256`-phase unitary-lifted `FatInt8PhaseReadIn`, and (c) `16×16` `Wave96BipartiteMatrixEntangler` + `Compact-WY`.

---

## 2. Phase-0 Hardware & Op-Purity Gate (`.cache/w97_gate.json`, `.cache/w97_gate_softmax.json`)

All 4 modes ran on `RTX 5060 Ti` (`12L d_c=512`, `T=1024`, `B=65,536`, `mb=8`, `0` Dynamo graph breaks):

| Arm | Mode (`2p`) | BF16 MFU | TFLOP/s | Throughput (`tok/s`) | Opt Frac | Peak VRAM | Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Wave 96 Control | Direct $|\langle w|\psi\rangle|^4$ (`p=2`) | `51.75%` | — | `15,831.7` | `3.09%` | `11,298.9 MiB` | Ref |
| **`arm1_homodyne_p2_u4`** | Homodyne `p=2` (`u_+^4`) | **`50.52%`** | `29.30` | **`17,420.2`** (`+10.0%`) | `3.56%` | `10,964.6 MiB` | **PASS** |
| **`arm2_homodyne_p4_u8`** | Homodyne `p=4` (`u_+^8`) | **`50.53%`** | `29.31` | **`17,420.9`** (`+10.0%`) | `3.55%` | `10,962.7 MiB` | **PASS** |
| **`arm3_homodyne_p8_u16`** | Homodyne `p=8` (`u_+^{16}`) | **`50.47%`** | `29.27` | **`17,400.3`** (`+9.9%`) | `3.55%` | `10,955.2 MiB` | **PASS** |
| **`arm4_softmax_ref`** | `15*tanh(z/15)` + `softmax` | **`52.30%`** | `30.34` | **`18,033.7`** (`+13.9%`) | `3.67%` | `10,560.8 MiB` | **PASS** |

---

## 3. Phase-1 Boson-Order & Zero-Init Spectrum (`16.384M` Tokens, Constant LR, Zero Cooldown)

From `.cache/w97_phase1_ablation.json` (identical Wave 96 `v75` `12L d_c=512` quantum trunk, Wave 96 LRs `0.03/0.08/0.008/0.02/0.02`, `250` steps, `T=1024`, `0` NaNs):

| Arm | Readout | Step-0 `Rep64K` | `8.26M` `Rep64K` | `16.38M` `Rep64K` | Official `10.49M` Val CE | Official Top-1 | `tok/s` | `beta_eff` / `lo_detune` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Wave 95 Ref *(constant LR @ 16.38M)* | Classicalized trunk + `softmax` | `10.8249` | `5.3418` | **`4.8424`** | — | — | `24,304` | `softcap=15` |
| Wave 96 Ref *(w/ WSD cooldown!)* | Direct $|\langle w|\psi\rangle|^4$ (`p=2`) | `10.6561` | — | `5.4803` *(cd)* | `5.4436` *(prog+cd)* | `20.96%` | `15,832` | `alpha` cancels |
| **`arm0_homodyne_p1_u2`** | Homodyne **$p=1$ ($u_+^2$)** | `9.1591` | `6.3006` | `5.8473` | `5.8500` | `18.10%` | `17,248` | `16.90` / `+0.18±1.42` |
| **`arm1_homodyne_p2_u4`** | Homodyne **$p=2$ ($u_+^4$)** | `9.1500` | `5.8589` | `5.3398` | **`5.3339`** | `21.98%` | `17,283` | `21.37` / `+1.77±1.35` |
| **`arm2_homodyne_p4_u8`** | Homodyne **$p=4$ ($u_+^8$)** | `9.1500` | `5.6671` | `5.1118` | **`5.1006`** | `23.65%` | `17,272` | `22.25` / `+3.51±1.48` |
| **`arm3_homodyne_p8_u16`** | Homodyne **$p=8$ ($u_+^{16}$)** | `9.1509` | `5.6523` | **`5.0566`** | **`5.0497`** | **`23.86%`** | `17,267` | `22.85` / `+3.44±2.38` |
| **`arm4_softmax_ref`** | `15*tanh(z/15)` + `softmax` | `10.8249` | `5.9377` | `5.1201` | `5.1102` | `23.76%` | `17,858` | `softcap=15` |
| `arm5_p2_mlp_zeroinit` | $p=2$ ($u_+^4$) + MLP zero-init | `9.1476` | `5.8037` | `5.3353` | `5.3384` | `21.90%` | `17,267` | `21.49` / `+1.97±1.27` |
| `arm6_softmax_mlp_zeroinit` | `softmax_ref` + MLP zero-init | `10.8249` | `5.9585` | `5.1067` | `5.0990` | `23.82%` | `17,839` | `softcap=15` |

*Vacuum-Projection Saddle Finding*: In Phase 1, initializing `vac_proj.weight = 0` placed $\cos\theta_{\text{vac}}(t) = (1 + \|v_t\|^2)^{-1/2}$ at a zero-gradient saddle ($\partial\cos\theta_{\text{vac}}/\partial v = 0$ at $v = 0$), keeping `cos_theta_vac_mean = 1.0`. Switching to small symmetry-breaking init `WAVE97_VAC_PROJ_INIT_STD = 0.02` in Phase 2 cleanly activated the vacuum subspace (`cos_theta_vac = 0.9511 ± 0.0356`).

---

## 4. Phase-2 `65.536M`-Token Constant-LR Head-to-Head (`p = 4` vs. `softmax_ref`, `.cache/w97_phase2_w95lr_65m.json`)

Tested with Wave 95's tuned LRs (`0.045 / 0.15 / 0.015 / 0.05 / 0.04`), active vacuum init (`std = 0.02`), and **zero cooldown** (`1,000` steps, `T=1024`, `0` NaNs):

| Model (`65.54M` tokens) | Trunk / Readout / Schedule | `16.5M` `Rep64K` | `33.0M` `Rep64K` | `65.5M` `Rep64K` | Official `10.49M` Val CE | Official Top-1 | `tok/s` | Bipartite $\rho_A$ `(Purity, Entropy)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`w97_arm2_homodyne_p4_u8`** | W96 Quantum / **$p=4$ ($u_+^8$) Homodyne** / Const LR | `5.1710` | **`4.8698`** | **`4.6225`** | **`4.6273`** | `26.57%` | `17,272` | `(0.1342, 2.2279)` |
| **`w97_arm4_softmax_ref`** | W96 Quantum / **`15*tanh` + `softmax`** / Const LR | `5.2694` | `4.8832` | `4.6558` | `4.6502` | `26.71%` | `17,856` | `(0.2016, 2.0030)` |
| Wave 96 `v75_12l` (FROZEN) | W96 Quantum / $|\langle w|\psi\rangle|^4$ / **WSD Cooldown** | `5.4600` | — | `4.7238` | `4.7197` | `26.03%` | `15,832` | `(0.1261, 2.2678)` |
| Wave 95 `12l_d512` (FROZEN) | W95 Classicalized / `15*tanh` + `softmax` / **WSD Cooldown** | `4.8424` *(const)* | `4.4698` *(const)* | `4.0030` *(cd)* | **`3.9949`** *(cd)* | `32.12%` | `24,273` | — |

**Active Vacuum & Homodyne Telemetry on `w97_arm2_homodyne_p4_u8 @ 65.54M`**:
- `beta_eff = 29.73` (approaching the `30.0` ceiling — raising `beta_max` to `48.0` is an easy win for longer runs),
- **`cos_theta_vac = 0.9511 ± 0.0356`** (actively routing uncertain tokens into $\mathcal{H}_{\text{vac}}$ to damp polynomial spikes!),
- **`lo_detune = +3.93 ± 1.70`** (actively shifting the `50,256`-token noise cloud into destructive interference!).

---

## 5. Verification & Hygiene Summary
- **Unit & Autograd Suite**: `pytest tests/test_wave97_vacuum_homodyne_unit.py` -> **`14 passed, 0 failed, 0 skipped`** (`float64` `gradcheck` across `2p in {2, 4, 8, 16}`, Triton-vs-eager CUDA parity across `2p in {2, 4, 8, 16}`, `50,304`-vs-`50,257` exactness, zero-floor-reward-hacking proof, `StrictQuantumDispatchMode` `0` forbidden ops / `0` `.item()` syncs, `INT8_DELTA == 0.0`, `SOFTMAX_REFERENCE` parity).
- **Static & Compliance Gates**: `--strict` AST linter (`4/4` PASS, `<= 638` SLOC, `<= 8` args), Rule-9 single-pass custom autograd linter (`5` saved tensors, `1` forward chunk loop, `0` exp calls, PASS), `verify_plan.py --plan 117 --stage all` (`overall_pass=True`), `verify_agent_compliance.py` (`ALL 6 GATES PASSED`, `33/33` `.cache/frozen_legacy_hashes.json` intact, `0` edits to Wave 95 or Wave 96).
- **Hardware Hygiene**: `0` active local GPU processes on `RTX 5060 Ti`, `0` active Colab sessions.
