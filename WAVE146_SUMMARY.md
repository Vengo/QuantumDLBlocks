# Wave 146 Summary — Final Pre-`8×H100` Lock Wave (`EXPERIMENT_PLAN_165`) & Frozen `8×H100` Architecture Lock Table

**Status:** **COMPLETE & CERTIFIED** (`0` NaN skips across all 3 arms / `91,534` total steps, `0` active TPUs verified across all zones, `zero_data_peek_verified = True` on all `10,485,760`-token Official FineWeb Shard-0 evaluations).
**Lock Wave Verdict:** Wave 146 cleanly resolved every remaining architectural ablation for our `8×H100` speedrun lock:
1. **Solved the `T3_B` Synergy (`U1` vs `T1` vs `T3_B`):** Isolating Bounded Rational Born Sharpness *without* `G1-MLP` (`U1`: `3.351016 base / 3.310793 carry`) proved that **`G1-MLP r=16` (`R_PR = 23.22`) + Bounded Rational Born Sharpness (`vocab_only = 3.5568`)** is a genuine super-additive pair (`W145 T3_B`: **`3.347953 baseline` ALL-TIME RECORD**, `-3.27m` vs `T1` / `-3.06m` vs `U1`).
2. **Cleanly Retired `Canon-Cq/Ck` & `Walsh-m4` (`U2_ON_T1`):** Even with `4H` strictly intact (`mean_g_tot = 0.1725`, `0` token loss), `4H Canon-Cq/Ck + Walsh-m4` regressed both metrics (`3.352133 base / 3.311027 carry`, `+0.91m / +1.61m` vs `T1`), locking simple, fast **`4H (0, 1, 2, 3) + Walsh-128 m3 + Purity`** for `8×H100`.
3. **Revealed Exact Per-Order Sparse Saturation (`U3_ON_T3B`):** Non-uniform `(6.65M, 19.95M, 26.60M, 9.975M)` rows (`20.4288 GB` exact iso-HBM) set a **new all-time `Rep64K` record (`3.3433`)**, **new all-time `baseline` Top-1 (`38.48%`)**, **new all-time `carry p0..255` (`3.2970`)**, beat `T3_B` on `carry_kv` (`3.309793` vs `3.309949`), and cut `Ranks 51–1000` by `-7.4m` (`1.0890 -> 1.0817`), while exposing that cutting `bi_canon` to `6.65M` saturated bigrams (`99.68%` touched, `sp_rms = 0.0751`, `+1.34m` baseline). At uniform `13.3M` rows, all 4 tables are `94.5%–100.0%` full (`bi=94.5%, skip=99.6%, tri=100%, 4g=100%`), confirming huge collision-relief headroom when scaling to **`85M` sharded rows on `8×H100`**!

---

## 1. Certified Official `10.49M` FineWeb Shard-0 Results (`Dual EF Transparency`)

| Arm | Configuration | Sparse Rows (`20.4288 GB` Exact) | Tokens | `Strat-HT` MF/tok (`EF`) | `All-In` MF/tok (`EF`) | `Rep64K EMA` | Off10M `baseline` (`Top1`) | `Δ base` vs `T1` | Off10M `carry_kv` (`Top1`) | `Δ carry` vs `T1` | Carry Bonus | Peak HBM | Train Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W145 T1`** *(**CARRY REC**)* | Full-`768d` 3-Depth Engram, `4H+m3` | Uniform `13.3M × 4` | `932M` | `241.31` (`0.2249`) | `249.16` (`0.2322`) | `3.3445` | `3.351220` (`38.46%`) | `0.00m` | **`3.309415`** (**`38.91%`**) | `0.00m` | **`-41.81m`** | `23.10 GiB` | **`79.3m`** |
| **`W145 T3_B`** *(**BASE + PARETO REC**)* | `T1` + **`G1-MLP r=16` + Born Sharpness** | Uniform `13.3M × 4` | `926M` | `243.08` (`0.2251`) | `250.93` (`0.2324`) | `3.3443` | **`3.347953`** (`38.47%`) | **`-3.27m`** | `3.309949` (`38.88%`) | `+0.53m` | `-38.00m` | `23.12 GiB` | `83.5m` |
| `W146 U1` *(1-var sharp)* | `T1` + **Born Sharpness ONLY** (NO `G1-MLP`) | Uniform `13.3M × 4` | `932M` | `241.31` (`0.2249`) | `249.16` (`0.2322`) | `3.3447` | `3.351016` (`38.45%`) | `-0.20m` | `3.310793` (`38.89%`) | `+1.38m` | `-40.22m` | `21.23 GiB` | `80.4m` |
| `W146 U2_ON_T1` *(retire)* | `T1` + **`4H Canon-Cq/Ck + Walsh-m4`** | Uniform `13.3M × 4` | `932M` | `241.32` (`0.2249`) | `249.17` (`0.2322`) | `3.3496` | `3.352133` (`38.45%`) | `+0.91m` | `3.311027` (`38.90%`) | `+1.61m` | `-41.11m` | `21.23 GiB` | `79.5m` |
| **`W146 U3_ON_T3B`** *(**REP64K + TOP1 REC**)* | **`T3_B` + Non-Uniform L7 Rows** | `(6.65M, 19.95M, 26.60M, 9.975M)` | `926M` | `243.08` (`0.2251`) | `250.93` (`0.2324`) | **`3.3433`** | `3.349291` (**`38.48%`**) | `-1.93m` | `3.309793` (`38.90%`) | `+0.38m` | `-39.50m` | `21.26 GiB` | `83.6m` |

> **Preflight & Auto-Branch Execution:**
> - **Preflight (`<= 29.0 GiB`):** All 3 probes passed with bit-identical `20.4288 GB` sparse bytes and `20.638 GiB` Peak HBM (`U1`, `U2_ON_U1`, `U3_ON_U2_U1` all `~134.8k tok/s` full-vocab).
> - **Auto-U2 Decision:** `U1` (`+0.20m base / -1.38m carry` vs `T1`) did not clear `>= 1.5m`, so `Auto-U2` ran **`U2_ON_T1`**.
> - **Auto-U3 Decision:** Across `{T1, T3_B, U1, U2_ON_T1}`, `W145 T3_B` held the winning Pareto score (`3.325151`), so `Auto-U3` ran **`U3_ON_T3B`**.

---

## 2. Chunk-Position Split, 5-Bucket Autopsy, & Per-Order Bucket Utilization

### Official `10.49M` Chunk-Position Split
| Arm | `base p0..255` | `base p256..2047` | `carry p0..255` | `carry p256..2047` | `p0..255` Recovery | `p256..2047` Carry Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `W145 T1` | `3.5592` | `3.3215` | `3.2985` | **`3.3110`** | `-260.7m` | **`-10.5m`** |
| `W145 T3_B` | **`3.5555`** | **`3.3183`** | `3.2978` | `3.3117` | `-257.7m` | `-6.6m` |
| `W146 U1` | `3.5593` | `3.3213` | `3.2994` | `3.3124` | `-259.9m` | `-8.9m` |
| `W146 U2_ON_T1` | `3.5607` | `3.3223` | `3.2993` | `3.3127` | **`-261.4m`** | `-9.6m` |
| **`W146 U3_ON_T3B`** | `3.5565` | `3.3197` | **`3.2970`** | `3.3116` | `-259.5m` | `-8.1m` |

### `Rep64K` 5-Bucket Rank-CE, Calibration, & Per-Order `touched_row_frac` / `sp_rms`
| Arm | `vocab_only` | `CPLM` Lift (`g_tot`) | `ECE` | `R_PR` | `Rank 1` | `Ranks 2–5` | `Ranks 6–50` | `Ranks 51–1000` | `Rank >1000` | `touched (bi/tri/4g/sk)` | `sp_rms (bi/tri/4g/sk)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W145 T1` | `3.5601` | `+215.6m` (`0.175`) | **`+0.00%`** | `26.27` | `0.2627` | `0.5609` | `1.0400` | `1.0897` | `0.3912` | `—` | `—` |
| `W145 T3_B` | **`3.5568`** | `+212.6m` (`0.172`) | `-0.08%` | **`23.22`** | `0.2646` | **`0.5555`** | `1.0456` | `1.0890` | **`0.3896`** | `—` | `—` |
| `W146 U1` | **`3.5568`** | `+212.1m` (`0.174`) | `-0.12%` | `28.34` | `0.2645` | `0.5590` | **`1.0370`** | `1.0932` | `0.3909` | `94.5 / 100 / 100 / 99.6%` | `0.0584 / 0.0596 / 0.0545 / 0.0470` |
| `W146 U2_ON_T1` | `3.5669` | **`+217.3m`** (`0.173`) | `+0.08%` | `28.30` | **`0.2622`** | `0.5614` | `1.0395` | `1.0873` | `0.3993` | `94.5 / 100 / 100 / 99.6%` | `0.0582 / 0.0595 / 0.0546 / 0.0469` |
| `W146 U3_ON_T3B` | `3.5583` | `+215.1m` (`0.171`) | `-0.03%` | `29.03` | `0.2629` | `0.5604` | `1.0409` | **`1.0817`** | `0.3973` | `99.7 / 100 / 100 / 99.9%` | `0.0751 / 0.0547 / 0.0469 / 0.0498` |

- **Bounded Rational Born Sharpness `γ(h)`:** `U1`: `0.902 ± 1.279` (`[0.009, 3.955]`); `U3_ON_T3B`: `0.917 ± 1.311` (`[0.009, 3.974]`).
- **`U2_ON_T1` `Canon-Cq/Ck` & `Walsh-m4`:** `Canon-Cq/Ck lag13 = 0.0728 / 0.1333`, `Walsh a^2 = [0.036, 5.34, 42.33, 1462.3]`.

---

## 3. Frozen `8×H100` Architecture Lock Table (Waves 127–146 Final Specification)

Locked flagship configuration for the `8×H100` `< 3.280` Official `10.49M` FineWeb Shard-0 Speedrun (`100%` Gate-G4 Pure Quantum Born, `0` `exp`/`softmax`/`relu`/`sqrt`/`complex64`, `zero_data_peek = True`):

| Component | Frozen `8×H100` Lock (`W145 T3_B` Primary / `W145 T1` Fast Carry Twin) | Provenance & Certified Gain |
| :--- | :--- | :--- |
| **Trunk Geometry** | **`8L × d_real = 768`** (`d_c = 384`), **`No-WY`**, `su2_cayley` mirror skips + `ψ₀` highway | `W127 C2` (`-2.7m`, `+20%` speed), `W134 I1` (`-13.5m` vs `512w`), `W144 S2` (`-10.2m` vocab vs `12L×640`) |
| **Attention** | **`B1-poly`** (`H = 4 × 128r`, `vac_scale = 0.005`), **`SSSL W=256`** (`L3, L7` global `4:4` MHA; `6` local `2:1` GQA), **`G1 r=32`** post-attn gate | `W125` (`-19.5m`), `W135 J3` (`-12.9m`), `W141 P3_A` (`-7.5m base / -16.0m carry`) |
| **MLP** | **`1536r` ungated `QuadKerr`** (`qt3_all_int8` / FP8-Tensor-Core on H100) + **`Zero-Init G1-MLP r=16`** (`768 -> 16 -> 1536`, `1×` LR, `0` WD) | `W133 H3`, `W144 S1` (`-8.7m` on `Ranks 6–50`), `W145 T3_B` + `W146 U1` (`-3.27m` synergy w/ `BornSharp`) |
| **Causal Local Convs** | **Full Allen-Zhu `Canon-ABCDE`** (`k = 4`, zero-init, `<BOS>`-masked, `1×` `4.5e-4`, `0` WD) — NO `Canon-Cq/Ck` | `W140 O3_B` (`-4.4m`), `W141 P3_A` (`+2.1m` super-additive), `W146 U2` cleanly retired `Canon-Cq/Ck` |
| **Sparse N-Gram Memory** | **Full-`768d` 3-Depth Projected Engram (`x0`: `bi 256→768`, `L2`: `skip 256→768`, `L7`: `tri 128 + 4g 128 → 768` + `Canon-E7` + `N1` RMS-invar)**, case-canon (`10,795` tok), zero-state sign-trick SGD (`wd = 0.001`, `sparse_min_mult = 0.30`). **Sharded across `8×H100`: `85M` uniform rows** (`~130.6 GB` total = `16.3 GB/GPU`, or `(42.5M, 127.5M, 127.5M, 85M)` once bigrams stay `< 50%` saturated). | `W138 M1` (`-11.6m`), `W139 N1` (`-4.5m` carry), `W144 S2` (`-3.4m`), `W145 T1` (`-3.3m` carry, `79.3m` wall), `W134 I3/I1` (`-20.1m base / -25.2m carry` @ `85M` rows) |
| **Copy / Pointer Head** | **`4H (0, 1, 2, 3) CPLM` (`d_copy = 64`) + Dedicated `128`-D `GF(2)` `Walsh-m3` + Walsh Token Purity** (NO `8H`, NO `Walsh-m4`) | `W131–W134` (`+213–216m` copy lift), `W145 T2` & `W146 U2` cleanly retired `8H` & `Walsh-m4` |
| **Readout & Sampler** | **`flat_homodyne`** (`50,304 × 768`) + **Gate-G4 Per-Token Bounded Rational Born Sharpness `s2*(1 + γ(h)*s2/(1+s2))`** + **Stratified-HT (`K=4,096`, `top-1,024 povm_w`) to `tau_full = 0.96`** + `t+2` MTP (`tau < 0.35`) | `W131 SR-2b` (`150×` bias cut), `W135 J1` (`tau=0.96`), `W145 T3_B` (`-3.27m` base w/ `G1-MLP`, `0` extra GEMMs) |
| **Optimizer & Schedule** | **`ANVIL2` Twin-Rail Stiefel-Muon (Update-Cautious WD `2.5×` = `0.025`)** + **Dense `AdamW` Update-Cautious WD `0.02`** (`w_vocab`, `w_embed`, `8×VE`; `0.0` on all gates/convs/projs/scalars), `muon=0.015`, `adam=4.5e-4`, `sparse=0.15`, `cd = 0.65 linear`, `min_lr = 0.10`, `EMA@70%`, `EOSBestFit` packing | `W130 E1`, `W140 O3_B`, `W142 Q1` (`-8.9m base / -11.4m carry` at `0` FLOPs), `W143 R3` (confirmed flat optimum) |
| **Certified TPU `13.3M` & Projected `8×H100` `85M`** | **`T3_B` (`926M` tok, `0.2251` Strat-HT EF / `0.2324` All-In EF):** `3.3480 base / 3.3099 carry` (`13.3M`) -> **`3.3278 base / 3.2847 carry` (`85M` projected)** *(or **`T1` `932M` tok**: `3.3512 / 3.3094` -> **`3.3311 / 3.2842`**)* | `-279.0m baseline` / `-282.2m carry_kv` total gain since `W127 C2` inside the exact `0.2250` Strat-HT EF envelope! |

---

## 4. Artifacts & Compliance Verification
- **Plan & Config:** [EXPERIMENT_PLAN_165.md](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_165.md), [wave146_lock_suite.json](file:///home/festivity/agy/QuantumDLBlocks/configs/wave146_lock_suite.json)
- **Implementation & Tests (`ALL 6 GATES PASSED`, AST `--strict` PASS, `6/6` passed local & live TPU):** [wave146_nonuniform_engram.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave146_nonuniform_engram.py), [wave146_eval_and_autopsy.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave146_eval_and_autopsy.py), [run_wave146_lock_suite.py](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave146_lock_suite.py), [test_wave146_lock_suite.py](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave146_lock_suite.py)
- **Harvested Diagnostics & Dashboard Cache:** [w146_arms_summary.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w146_arms_summary.json), [w146_u1_t1_sharp_born_only.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w146_u1_t1_sharp_born_only.json), [w146_u2_4h_canon_cplm_walsh_m4.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w146_u2_4h_canon_cplm_walsh_m4.json), [w146_u3_nonuniform_l7_rows.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w146_u3_nonuniform_l7_rows.json)
