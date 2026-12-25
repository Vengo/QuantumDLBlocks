# Wave 145 Summary — Full-`768d` 3-Depth Engram (`T1`), `8H Canon-CPLM + Walsh-m4` (`T2`), & `T1 + G1-MLP + Bounded Rational Born Sharpness` (`T3_B`) (`EXPERIMENT_PLAN_164`)

**Status:** **COMPLETE & CERTIFIED** (`0` NaN skips across all 3 arms / `91,238` total steps, `0` active TPUs verified across all zones, `zero_data_peek_verified = True` on all `10,485,760`-token Official FineWeb Shard-0 evaluations).
**Promoted New All-Time Flagship Records (BOTH `< 3.348 baseline` AND `< 3.310 carry_kv` Smashed on `v6e-1`!):**
- **New All-Time Official `10.49M` `baseline` Record — `W145 T3_B` (`T1 + G1-MLP r=16 + Bounded Rational Born Sharpness`):** **`3.347953`** (`38.47%` Top-1, **`-4.80m`** vs `W144 S2`, **`-3.27m`** vs `T1`!) and **`3.309949 carry_kv`** (`38.88%` Top-1, `-2.75m` vs `W144 S2`, new all-time `Rep64K = 3.3443`, `vocab_only = 3.5568`, `p0..255 carry = 3.2978`, `Rank >1000 = 0.3896`), projecting **`3.3278 baseline / 3.2847 carry_kv`** @ `85M` rows on `8×H100`!
- **New All-Time Official `10.49M` `carry_kv` Record — `W145 T1` (`Full-768d Projected 3-Depth Engram`):** **`3.309415`** (`38.91%` Top-1, **`-3.28m`** vs `W144 S2`, **`-41.81m`** carry bonus, `ECE = +0.00%`, faster `79.3m` wall-clock than `S2`'s `81.7m`!) and **`3.351220 baseline`** (`38.46%` Top-1, `-1.53m` vs `W144 S2`), projecting **`3.3311 baseline / 3.2842 carry_kv`** @ `85M` rows on `8×H100` — **just `4.2 mnats` above `< 3.280`** inside `0.2249` Strat-HT EF!

---

## 1. Certified Official `10.49M` FineWeb Shard-0 Results (`Dual EF Transparency`)

All Wave 145 arms run on locked `8L × 768`, `mlp = 1536r`, `13.3M × (256, 128, 128, 256)` (`20.43 GB` iso-HBM), `ANVIL2 CWD 2.5×`, dense `AdamW CWD 0.02`, `cd = 0.65 linear`, `min_lr = 0.10`, `EMA@70%`, `sparse_min_mult = 0.30` inside our strict **`0.2250 ± 0.002` exact Strat-HT EF** compute ceiling:

| Arm | Run Key / Configuration | Tokens | `Strat-HT` MF/tok (`EF`) | `All-In` MF/tok (`EF`) | `Rep64K EMA` | Off10M `baseline` (`Top1`) | `Δ base` vs `S2` | Off10M `carry_kv` (`Top1`) | `Δ carry` vs `S2` | Carry Bonus | Peak HBM | Train Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W144 S2` *(base)* | `Engram-L7 (4g->768d)`, `4H + Walsh-m3` | `944M` | `238.36` (`0.2250`) | `246.21` (`0.2324`) | `3.3478` | `3.352752` (`38.43%`) | `0.00m` | `3.312694` (`38.87%`) | `0.00m` | `-40.06m` | `23.12 GiB` | `81.7m` |
| **`W145 T1`** *(**CARRY REC**)* | **Full-`768d` 3-Depth Engram** (`x0/L2/L7`) | `932M` | `241.31` (`0.2249`) | `249.16` (`0.2322`) | `3.3445` | `3.351220` (`38.46%`) | `-1.53m` | **`3.309415`** (**`38.91%`**) | **`-3.28m`** | `-41.81m` | `23.10 GiB` | **`79.3m`** |
| `W145 T2` *(retired 8H)* | `S2` + **`8H Canon-CPLM + Walsh-m4`** | `923M` | `243.89` (`0.2251`) | `251.74` (`0.2324`) | `3.3508` | `3.355261` (`38.40%`) | `+2.51m` | `3.312522` (`38.85%`) | `-0.17m` | **`-42.74m`** | `23.11 GiB` | `81.3m` |
| **`W145 T3_B`** *(**BASE REC**)* | **`T1` + `G1-MLP r=16` + Bounded Born Sharpness** | `926M` | `243.08` (`0.2251`) | `250.93` (`0.2324`) | **`3.3443`** | **`3.347953`** (**`38.47%`**) | **`-4.80m`** | `3.309949` (`38.88%`) | `-2.75m` | `-38.00m` | `23.12 GiB` | `83.5m` |

> **Preflight & Auto-T3 Branching Execution:**
> - **Preflight (`<= 29.0 GiB`):** All 4 variants passed with `8+ GiB` headroom (`T1: 20.64 GiB`, `T2: 20.64 GiB`, `T3_A: 20.66 GiB`, `T3_B: 20.66 GiB`).
> - **Auto-T3 Decision:** `T1` beat `W144 S2` decisively (`-1.53m baseline / -3.28m carry_kv`, clearing `>= 1.5m`) while `T2` regressed `baseline` (`+2.51m / -0.17m`), so `Auto-T3` cleanly launched **`T3_B_G1MLP_SHARP_T1`** (`T1` + `G1-MLP r=16` + Bounded Rational Born Sharpness).

### Projected `8×H100` `85M`-Row Score (`2.676` Doublings: `-20.11m baseline / -25.20m carry_kv`)
- **`W145 T3_B` (`T1 + G1-MLP + Born Sharpness`) @ `85M` rows:** **`3.3278 baseline`** / **`3.2847 carry_kv`**
- **`W145 T1` (`Full-768d 3-Depth Engram`) @ `85M` rows:** **`3.3311 baseline`** / **`3.2842 carry_kv`** (**just `4.2 mnats` above `< 3.280`**!)

---

## 2. Chunk-Position Split (`p0..255` vs `p256..2047`), 5-Bucket Autopsy, & Mechanism Telemetry

### Official `10.49M` Chunk-Position Split
| Arm | `base p0..255` | `base p256..2047` | `carry p0..255` | `carry p256..2047` | `p0..255` Recovery | `p256..2047` Carry Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `W144 S2` | `3.5614` | `3.3229` | `3.3012` | `3.3143` | `-260.2m` | `-8.6m` |
| **`W145 T1`** | `3.5592` | `3.3215` | `3.2985` | **`3.3110`** | `-260.7m` | **`-10.5m`** |
| `W145 T2` | `3.5643` | `3.3254` | `3.3014` | `3.3141` | **`-262.9m`** | `-11.3m` |
| **`W145 T3_B`** | **`3.5555`** | **`3.3183`** | **`3.2978`** | `3.3117` | `-257.7m` | `-6.6m` |

### `Rep64K` Calibration Autopsy & 5-Bucket Target-Rank CE
| Arm | `Rep64K EMA` | `vocab_only` | `CPLM` Lift | `T_opt` (`Bleed`) | `ECE_top1` | `Top5-Top1` | `R_PR` | `Rank 1` | `Ranks 2–5` | `Ranks 6–50` | `Ranks 51–1000` | `Rank >1000` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W144 S2` | `3.3478` | `3.5601` | `+212.3m` | `1.000` (`0.00m`) | `-0.05%` | `22.18%` | `24.00` | `0.2638` | `0.5603` | `1.0474` | **`1.0812`** | `0.3952` |
| **`W145 T1`** | `3.3445` | `3.5601` | `+215.6m` | `1.000` (`0.00m`) | **`+0.00%`** | `22.20%` | `26.27` | **`0.2627`** | `0.5609` | `1.0400` | `1.0897` | `0.3912` |
| `W145 T2` | `3.3508` | `3.5805` | **`+229.7m`** | `1.000` (`0.00m`) | `-0.15%` | `22.31%` | `33.89` | `0.2649` | `0.5647` | **`1.0366`** | `1.0833` | `0.4013` |
| **`W145 T3_B`** | **`3.3443`** | **`3.5568`** | `+212.6m` | `1.000` (`0.00m`) | `-0.08%` | `22.06%` | **`23.22`** | `0.2646` | **`0.5555`** | `1.0456` | `1.0890` | **`0.3896`** |

### Engram Projections, `Canon`, `Walsh`, `G1-MLP`, & Bounded Rational Born Sharpness Telemetry
| Arm | `in_lam (bi / tri / 4g / skip)` | `Proj RMS (e0 / e2 / e7)` | `Canon-E0/E2/E7 lag13` | `Canon-Cq/Ck lag13` | `Walsh a^2` | `Sharp γ(h)` (`[min, max]`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W145 T1`** | `8.98 / 2.97 / 3.16 / 18.67` | `0.0658 / 0.0659 / 0.0684` | `0.0344 / 0.0569 / 0.3645` | `—` | `[0.04, 8.08, 631.7]` | `—` |
| `W145 T2` | `14.67 / 15.67 / 3.06 / 28.17` | `— / — / 0.0926` | `0.0489 / 0.0618 / 0.3831` | **`0.0770 / 0.1473`** | **`[0.02, 4.53, 42.9, 2169.0]`** | `—` |
| **`W145 T3_B`** | `9.43 / 3.11 / 3.26 / 25.88` | `0.0657 / 0.0660 / 0.0685` | `0.0309 / 0.0573 / 0.3495` | `—` | `[0.05, 8.52, 597.7]` | **`0.833 ± 1.267`** (`[0.006, 3.966]`) |

- **`T3_B` Per-Layer `G1-MLP` Gate Means (`L0..L7`):** `[0.681, 0.822, 0.597, 0.683, 0.709, 0.729, 0.696, 0.555]` (healthy across all 8 layers).
- **`T1` vs `T2` Per-Shift `CPLM` Gate Mass:** `T1 (4H)` `tot=0.1750` (`g0=0.013, g1=0.071, g2=0.030, g3=0.051, wh=0.010`); `T2 (8H)` `tot=0.1933` (`g0=0.051, g1=0.090, g2=0.029, g3=0.015, wh=0.008`).

---

## 3. Mechanistic Diagnosis & Next-Wave Implications

1. **Full-`768d` 3-Depth Projected Engram (`W145 T1`) Is a Pure Win (`-1.53m baseline / -3.28m carry_kv`, `79.3m` Wall-Clock):**
   - Projecting `bi -> 768` (`x0`), `skip -> 768` (`L2`), and `tri + 4g -> 768` (`L7`) eliminated channel-slot starvation across the `768d` stream (`Proj RMS` balanced at `0.066 / 0.066 / 0.068`, `Canon-E7 lag13 = 0.3645`), lifting `p256..2047` carry lift from `-8.6m -> -10.5m` (`-41.81m` total carry bonus), cutting `Ranks 6–50` (`-7.4m`) and `Rank >1000` (`-4.0m`), hitting **`ECE = +0.00%`**, and actually running **`2.4m` faster** than `S2`!
2. **Per-Token Bounded Rational Born Sharpness + `G1-MLP` (`W145 T3_B`) Delivered a Massive `-3.27m` Additional `baseline` Win (`3.347953`, `-4.80m` vs `S2`) at `0` Extra GEMMs:**
   - `γ(h)` woke up dynamically across the full `[0.006, 3.966]` range (`mean = 0.833 ± 1.267`, `0` NaNs, `T_opt = 1.000`, `ECE = -0.08%`), cutting `vocab_only_ce` by `-3.3m` (`3.5601 -> 3.5568`), `Ranks 2–5` by `-5.5m` (`0.5609 -> 0.5555`), and `Rank >1000` to an all-time record `0.3896`!
   - **Important nuance to isolate in Wave 146:** `T3_B` jumped `-3.27m` on `baseline` (`3.3512 -> 3.3480`) yet gave back `+0.53m` on `carry_kv` (`3.3094 -> 3.3099`, carry bonus narrowed `-41.81m -> -38.00m`, matching `W144 S1`'s smaller `-39.82m` carry bonus and slightly smaller `p256..2047` carry lift `-6.6m` vs `-10.5m`). Isolating **Bounded Rational Born Sharpness WITHOUT `G1-MLP`** directly on `T1` (`+0.0%` EF, `932M` tokens!) tests whether Born Sharpness alone keeps `T1`'s full `-41.8m` carry bonus while capturing the `-3m` `baseline` boost (`~3.306 carry_kv` -> **`~3.281` projected @ `85M` rows!**).
3. **Why `W145 T2` (`8H Canon-CPLM + Walsh-m4`) Proved Two Valuable Things Even While Retiring `8H`:**
   - Doubling `4H -> 8H` burned `+5.5 MF/tok` (`-21M` dense tokens) AND over-delegated copy mass (`mean_g_tot: 0.175 -> 0.193`, `g0` `4×` higher), starving `w_vocab` gradients (`vocab_only_ce` degraded `+20.4m` to `3.5805`, `R_PR` bloated to `33.89`) and erasing its massive `+17.4m` `CPLM` gain (`+229.7m`, `hit_sav = 0.5445`, `-42.74m` carry bonus!).
   - **Free zero-FLOP salvage for Wave 146:** Both **`Walsh-m4`** (`a^2 = [0.02, 4.53, 42.9, 2169.0]` — `0` extra FLOPs!) and **`Canon-Cq/Ck`** (`lag13 = 0.077 / 0.147` — just `0.012 MF/tok` on `4H`!) activated strongly on `T2` — porting **`4H` `Canon-Cq/Ck + Walsh-m4`** (keeping `4H` intact so `0` tokens are lost and `R_PR` stays tight!) onto `T1 + Born Sharpness` is an immediate, zero-FLOP shot straight under **`< 3.280`** projected `8×H100` `carry_kv`!

---

## 4. Artifacts & Compliance Verification
- **Plan & Config:** [EXPERIMENT_PLAN_164.md](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_164.md), [wave145_arch_suite.json](file:///home/festivity/agy/QuantumDLBlocks/configs/wave145_arch_suite.json)
- **Implementation & Tests (`ALL 6 GATES PASSED`, AST `--strict` PASS, `7/7` passed local & live TPU):** [wave145_cplm8_and_sharp_born.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave145_cplm8_and_sharp_born.py), [wave145_fullproj_engram_and_suite.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave145_fullproj_engram_and_suite.py), [wave145_eval_and_autopsy.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave145_eval_and_autopsy.py), [run_wave145_arch_suite.py](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave145_arch_suite.py), [test_wave145_arch_suite.py](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave145_arch_suite.py)
- **Harvested Diagnostics & Dashboard Cache:** [w145_arms_summary.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w145_arms_summary.json), [w145_t1_fullproj_3depth_engram.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w145_t1_fullproj_3depth_engram.json), [w145_t2_8h_canon_cplm_walsh_m4.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w145_t2_8h_canon_cplm_walsh_m4.json), [w145_t3_auto_branch.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w145_t3_auto_branch.json)
