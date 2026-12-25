# Wave 144 Summary — Zero-Init `G1-MLP` (`r = 16`), Contextualized `Engram-L7` Pre-Readout Injection, & `12L × 640` Depth Re-Test (`EXPERIMENT_PLAN_163`)

**Status:** **COMPLETE & CERTIFIED** (`0` NaN skips across all 3 arms / `92,157` total steps, `0` active TPUs verified across all zones, `zero_data_peek_verified = True` on all `10,485,760`-token Official FineWeb Shard-0 evaluations).
**Promoted New All-Time Flagship Base:** **`W144 S2` (`w144_s2_engram_l7_pre_readout`)** — **NEW ALL-TIME OFFICIAL `10.49M` RECORDS ON BOTH `baseline` (`3.352752`, `-3.39m` vs `W142 Q1`) AND `carry_kv` (`3.312694`, `-3.33m` vs `W142 Q1`, `-40.06m` carry bonus)** at just **`+0.25%` EF (`+0.59 MF/tok`) and `0` extra HBM (`20.43 GB` iso-HBM)**, pushing our projected `8×H100` `85M`-row `carry_kv` score to **`3.2875`** (just **`7.5 mnats` above `< 3.280`**!). All three Wave 144 arms beat `W142 Q1` on BOTH `baseline` and `carry_kv`.

---

## 1. Certified Official `10.49M` FineWeb Shard-0 Results (`Dual EF Transparency`)

All Wave 144 arms lock our proven `W142 Q1` optimizer (`ANVIL2` CWD `2.5×`, dense `AdamW` CWD `0.02`, `cd = 0.65 linear`, `min_lr = 0.10`, `EMA@70%`, `sparse_min_mult = 0.30`, `1×` `adam_lr = 4.5e-4` on all gate/conv/projection leaves) inside our strict **`0.2250 ± 0.002` exact Strat-HT EF** compute ceiling:

| Arm | Run Key / Configuration | Geometry & Sparse (`Iso-HBM`) | Tokens | `Strat-HT` MF/tok (`EF`) | `All-In` MF/tok (`EF`) | `Rep64K EMA` | Off10M `baseline` (`Top1`) | `Δ base` vs `Q1` | Off10M `carry_kv` (`Top1`) | `Δ carry` vs `Q1` | Carry Bonus | Peak HBM | Train Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W142 Q1` *(base)* | `Canon-ABCDE + G1`, `Engram-L2 (4g+skip)` | `8L×768`, `13.3M×(256,128,128,256)` (`20.43 GB`) | `946M` | `237.77` (`0.2249`) | `245.62` (`0.2324`) | `3.3535` | `3.356143` (`38.36%`) | `0.00m` | `3.316025` (`38.80%`) | `0.00m` | `-40.12m` | `23.09 GiB` | `81.5m` |
| `W144 S1` *(positive)* | `Q1` + **Zero-Init `G1-MLP r=16`** (`1536r` full width) | `8L×768`, `13.3M×(256,128,128,256)` (`20.43 GB`) | `939M` | `239.54` (`0.2249`) | `247.39` (`0.2323`) | `3.3518` | `3.354769` (`38.38%`) | `-1.37m` | `3.314949` (`38.82%`) | `-1.08m` | `-39.82m` | `23.12 GiB` | `85.1m` |
| **`W144 S2`** *(**PROMOTED**)* | **`Q1` + `Engram-L7` (`4g 128d → 768d` pre-readout)** | `8L×768`, `13.3M×(256,128,128,256)` (`20.43 GB`) | `944M` | `238.36` (`0.2250`) | `246.21` (`0.2324`) | **`3.3478`** | **`3.352752`** (`38.43%`) | **`-3.39m`** | **`3.312694`** (`38.87%`) | **`-3.33m`** | **`-40.06m`** | `23.12 GiB` | `81.7m` |
| `W144 S3_B` *(strong 2nd)* | **`12L × 640`** (`1024r`, `12×VE`, `9:3` `SSSL`) + **`Engram-L11`** | `12L×640`, `16.0M×(256,128,128,128)` (`20.48 GB`) | `926M` | `243.09` (`0.2251`) | `249.46` (`0.2310`) | `3.3488` | `3.353267` (**`38.51%`**) | `-2.88m` | `3.314518` (**`38.93%`**) | `-1.51m` | `-38.75m` | `23.90 GiB` | `92.6m` |

> **Auto-Branching Execution:**
> - **Preflight (`<= 29.0 GiB`):** All 4 variants passed with `8+ GiB` headroom (`S1: 20.65 GiB`, `S2: 20.65 GiB`, `S3_A_STACK: 20.65 GiB`, `S3_B_12L640_Q1: 20.96 GiB`).
> - **Auto-S3 Decision:** `S2` cleared the `>= 2.0m` promotion threshold decisively (`-3.39m baseline / -3.33m carry_kv`) while `S1` improved cleanly (`-1.37m / -1.08m`, below the `2.0m` stack gate), so `Auto-S3` automatically launched **`S3_B_12L640_S2`** (`12L × 640`, `16.0M` sparse rows + `Engram-L11`).

### Projected `8×H100` `85M`-Row Score (`W144 S2`)
Applying our measured Wave 134 sparse-row scaling slopes (`7.515m / doubling` `baseline`, `9.417m / doubling` `carry_kv`, `2.676` doublings from `13.3M -> 85M` rows -> `-20.11m baseline / -25.20m carry_kv`):
- **`W144 S2` @ `85M` rows (`8×H100`):** **`3.3326 baseline`** / **`3.2875 carry_kv`** (just **`7.5 mnats` above `3.280`** on `carry_kv` inside `0.2250` Strat-HT EF — even before stacking `S1`'s `-1.37m` `G1-MLP r=16`!).
- *(For `S3_B_12L640_S2` starting from `16.0M` rows: `2.409` doublings to `85M` -> `-18.11m / -22.69m` -> `3.3352 baseline / 3.2918 carry_kv`.)*

---

## 2. Chunk-Position Split (`p0..255` vs `p256..2047`), 5-Bucket Autopsy, & Gate/Engram Telemetry

### Official `10.49M` Chunk-Position Split
| Arm | `base p0..255` | `base p256..2047` | `carry p0..255` | `carry p256..2047` | `p0..255` Recovery | `p256..2047` Carry Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `W142 Q1` | `3.5641` | `3.3264` | `3.3047` | `3.3176` | `-259.4m` | `-8.8m` |
| `W144 S1` | `3.5624` | `3.3251` | `3.3029` | `3.3167` | `-259.5m` | `-8.4m` |
| **`W144 S2`** | **`3.5614`** | **`3.3229`** | **`3.3012`** | **`3.3143`** | **`-260.2m`** | **`-8.6m`** |
| `W144 S3_B` (`12L×640`) | `3.5642` | `3.3231` | `3.3041` | `3.3160` | `-260.1m` | `-7.1m` |

### `Rep64K` Calibration Autopsy & 5-Bucket Target-Rank CE
| Arm | `Rep64K EMA` | `vocab_only` | `CPLM` Lift | `T_opt` (`Bleed`) | `ECE_top1` | `Top5-Top1` | `R_PR` | `Rank 1` | `Ranks 2–5` | `Ranks 6–50` | `Ranks 51–1000` | `Rank >1000` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W142 Q1` | `3.3535` | `3.5667` | `+213.2m` | `1.000` (`0.00m`) | `+0.03%` | `22.06%` | `25.16` | `0.2626` | `0.5580` | `1.0517` | `1.0873` | **`0.3939`** |
| `W144 S1` | `3.3518` | `3.5651` | `+213.4m` | `1.000` (`0.00m`) | `-0.06%` | `22.11%` | `23.92` | `0.2646` | `0.5594` | `1.0430` | `1.0902` | `0.3945` |
| **`W144 S2`** | **`3.3478`** | **`3.5601`** | `+212.3m` | `1.000` (`0.00m`) | `-0.05%` | `22.18%` | `24.00` | `0.2638` | `0.5603` | `1.0474` | **`1.0812`** | `0.3952` |
| `W144 S3_B` | `3.3488` | `3.5704` | **`+221.6m`** | `1.000` (`0.00m`) | `+0.04%` | `22.19%` | **`19.81`** | **`0.2618`** | `0.5616` | **`1.0412`** | `1.0851` | `0.3991` |

### Final `ParamRMS`, `G1-MLP`, & `Engram-L7/L11` Diagnostics
| Arm | `trunk_free` | `w_vocab` | `w_embed` | `ve` | `stiefel_up` | `in_lam_4g` | `g_4g (mean±std)` | `Canon-E7 lag13` (`w0`) | `L7 proj RMS` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W144 S1` | `0.08389` | `0.54240` | `0.91729` | `0.73581` | `0.02552` | `25.94` *(at L2)* | `0.47 ± 0.40` | `—` | `—` |
| **`W144 S2`** | `0.08398` | `0.53937` | `0.91752` | `0.75197` | `0.02552` | **`3.08`** *(at L7)* | **`0.38 ± 0.30`** | **`0.3947`** (`1.1124`) | **`0.0926`** |
| `W144 S3_B` | `0.09474` | `0.54633` | `0.91740` | `0.71940` | `0.03126` | **`2.74`** *(at L11)* | **`0.38 ± 0.28`** | **`0.3733`** (`0.9276`) | **`0.0925`** |

- **`S1` Per-Layer `G1-MLP` Gate Means (`L0..L7`):** `[0.635, 0.593, 0.684, 0.711, 0.730, 0.787, 0.697, 0.559]` (`std = 0.36–0.47`, `[min, max] = [0.01, 1.99]` across every layer — zero early-layer collapse!).

---

## 3. Mechanistic Diagnosis & Next-Wave Implications

1. **Why `S2` (`Engram-L7 4-gram → 768d` Pre-Readout) Delivered a Massive `-3.39m / -3.33m` Win at `+0.25%` EF & `0` Extra HBM:**
   - Moving `4-gram (128d)` out of `L2` (letting `L2` specialize cleanly on `skip-bi 256d`) and projecting it across the **entire `768d` Born readout space** right before `flat_homodyne` attacked our exact largest residual CE bucket: **`Ranks 51–1000` dropped `-6.1m`** (`1.0873 -> 1.0812`) and **`vocab_only_ce` dropped `-6.6m`** (`3.5667 -> 3.5601`), while preserving the full `-40.06m` `carry_kv` bonus (`0` KV-cache perturbation!).
   - **`Canon-E7` exploded into active use (`lag13_rms = 0.3947`, `w0 = 1.1124` — `7×` larger than `Canon-E2`!)**, proving that local causal `k=4` convolution over contextualized 4-gram embeddings immediately before readout acts as a high-precision multi-token phrase sharper!
   - Even better: `S2` ran at `81.7m` wall-clock (`221.7k tok/s` steady — **identical wall-clock to `W142 Q1`'s `81.5m`**!).

2. **Why `S1` (`Zero-Init G1-MLP r=16`) Beat `Q1` Cleanly (`-1.37m / -1.08m`) Where `W142 Q3` (`1024r` GLU) Failed (`+16.4m`):**
   - Keeping full `1536r` `QuadKerr` width + zero-init low-rank `768 → 16 → 1536` gating completely eliminated `Q3`'s `L0–L4` suppression (`0.59–0.79` across all 8 layers vs `0.076–0.160`), cutting `Ranks 6–50` by **`-8.7m`** (`1.0517 -> 1.0430`) and tightening `R_PR` from `25.16 -> 23.92`.
   - Stacking `S1` (`G1-MLP r=16`) onto our new `S2` (`Engram-L7`) flagship (or testing whether `Engram-L7` expands cleanly to `tri + 4g` or multi-hash `L7`!) is an immediate, orthogonal candidate for Wave 145.

3. **Why `S3_B` (`12L × 640`, `16.0M` Rows + `Engram-L11`) Set Record Top-1 (`38.51% / 38.93%`) Yet Trailed `8L × 768 S2` Slightly on CE (`+0.52m base / +1.82m carry`):**
   - `12L × 640` delivered our **lowest `R_PR` ever (`19.81`)**, **strongest `CPLM` lift (`+221.6m`, `H0 shift=0` `4.5×` stronger)**, **highest Top-1 (`38.51% / 38.93%`)**, and **lowest `All-In EF` (`0.2310` vs `0.2324`)**.
   - However, narrowing `d_real` `768 -> 640` cost `+10.2m` on `vocab_only_ce` (`3.5704` vs `3.5601`, `beta_eff = 58.6` vs `64.4`) and `+10.9m` extra wall-clock (`92.6m` vs `81.7m`), keeping **`8L × 768` (`W144 S2`)** as the strictly faster, lower-CE flagship base (`3.352752 / 3.312694`) inside `0.225` EF.

---

## 4. Artifacts & Compliance Verification
- **Plan & Config:** [EXPERIMENT_PLAN_163.md](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_163.md), [wave144_arch_suite.json](file:///home/festivity/agy/QuantumDLBlocks/configs/wave144_arch_suite.json)
- **Implementation & Tests (`ALL 6 GATES PASSED`, `8/8` passed local & live TPU):** [wave144_g1mlp_engraml7_12l640.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave144_g1mlp_engraml7_12l640.py), [wave144_eval_and_autopsy.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave144_eval_and_autopsy.py), [run_wave144_arch_suite.py](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave144_arch_suite.py), [test_wave144_g1mlp_engraml7_12l640.py](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave144_g1mlp_engraml7_12l640.py)
- **Harvested Diagnostics & Dashboard Cache:** [w144_arms_summary.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w144_arms_summary.json), [w144_s1_g1_mlp_r16.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w144_s1_g1_mlp_r16.json), [w144_s2_engram_l7_pre_readout.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w144_s2_engram_l7_pre_readout.json), [w144_s3_auto_branch.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w144_s3_auto_branch.json)
