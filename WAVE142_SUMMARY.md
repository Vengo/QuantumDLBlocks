# Wave 142 Summary — `ANVIL2` `2.5×` + Dense `AdamW` Cautious WD `0.02`, `n = 2` Birkhoff `mHC`, & Iso-FLOP `1024r` `GLU-QuadKerr` (`EXPERIMENT_PLAN_161`)

**Status:** **COMPLETE & CERTIFIED** (`0` NaN skips across all 3 arms / `93,108` total steps, `0` active TPUs verified across all zones, `zero_data_peek_verified = True` on all `10,485,760`-token Official FineWeb Shard-0 evaluations).
**Promoted New Flagship Base:** **`W142 Q1` (`w142_q1_p3a_cwd25_adamw02`)** — **MASSIVE ZERO-FLOP NEW ALL-TIME RECORDS ON BOTH `baseline` (`3.356143`, `-8.92m`) AND `carry_kv` (`3.316025`, `-11.43m`, `-40.12m` carry bonus!)**, pushing projected `8×H100` `85M`-row `carry_kv` **below `3.300`** to **`3.2908`** (just `10.8 mnats` above `3.280` inside `0.2249` Strat-HT EF!).

---

## 1. Certified Official `10.49M` FineWeb Shard-0 Results (`Dual EF Transparency`)

All Wave 142 arms are anchored on `W141 P3_A` (`8L × 768`, `SSSL W=256`, `2:1` Local GQA, `tau_full = 0.96`, `128`-lane `Engram-L2 (256, 128, 128, 256)` + `norm_invar_fusion = True`, `Canon-ABCDE`, `G1 r=32`, `4H (0,1,2,3) + Walsh-128 + Purity`, `t+2` MTP, `cd = 0.65 linear`, `1×` `adam_lr = 4.5e-4` on all sparse gates / `Canon` / `G1` / `mHC`, `sparse_min_mult = 0.30`).

| Arm | Run Key / Configuration | Tokens | `Strat-HT` MF/tok (`EF`) | `All-In` MF/tok (`EF`) | Off10M `baseline` (`Top1`) | `Δ base` vs `P3_A` | Off10M `carry_kv` (`Top1`) | `Δ carry` vs `P3_A` | Carry Bonus | Peak HBM | Train Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W141 P3_A` *(base)* | `Canon-ABCDE + G1`, `1.5×` WD, `0.0` tbl WD | `946M` | `237.77` (`0.2249`) | `245.62` (`0.2324`) | `3.365064` (`38.29%`) | `0.00m` | `3.327451` (`38.70%`) | `0.00m` | `-37.61m` | `23.09 GiB` | `81.1m` |
| **`W142 Q1`** *(**PROMOTED**)* | **`ANVIL2 2.5×` + Dense `AdamW` CWD `0.02`** | `946M` | `237.77` (`0.2249`) | `245.62` (`0.2324`) | **`3.356143`** (`38.36%`) | **`-8.92m`** | **`3.316025`** (`38.80%`) | **`-11.43m`** | **`-40.12m`** | `23.09 GiB` | `81.5m` |
| `W142 Q2_CWD25` *(retired)* | `Q1` + **`n = 2` Exact Birkhoff `mHC`** | `945M` | `238.14` (`0.2251`) | `245.99` (`0.2325`) | `3.359811` (`38.30%`) | `-5.25m` (`+3.67m` vs `Q1`) | `3.317772` (`38.75%`) | `-9.68m` (`+1.75m` vs `Q1`) | `-42.04m` | `23.14 GiB` | `92.9m` |
| `W142 Q3_CWD25` *(retired)* | `Q1` + **Iso-FLOP `1024r` `GLU-QuadKerr`** | `947M` | `237.68` (`0.2251`) | `245.52` (`0.2325`) | `3.372559` (`38.24%`) | `+7.50m` (`+16.42m` vs `Q1`) | `3.333089` (`38.67%`) | `+5.64m` (`+17.06m` vs `Q1`) | `-39.47m` | `23.14 GiB` | `81.2m` |

> **Auto-Inheritance Execution:** `Q1` beat `W141 P3_A` by **`-8.92m baseline / -11.43m carry_kv`**, automatically promoting `CWD25 + AdamW02` into `Q2_CWD25`. `Q2_CWD25` trailed `Q1` (`+3.67m / +1.75m`), so `Auto-Q3` cleanly selected **`Q3_CWD25`** (testing Iso-FLOP `1024r` `GLU-QuadKerr` directly on top of `Q1` with zero confounders).

### Projected `8×H100` `85M`-Row Score (`W142 Q1`)
Applying our measured Wave 134 sparse-row scaling slopes (`7.515m / doubling` `baseline`, `9.417m / doubling` `carry_kv`, `2.676` doublings from `13.3M -> 85M` rows -> `-20.11m baseline / -25.20m carry_kv`):
- **`W142 Q1` @ `85M` rows (`8×H100`):** **`3.3360 baseline`** / **`3.2908 carry_kv`** (down `-8.9m baseline / -11.4m carry_kv` from `W141 P3_A`'s `3.3450 / 3.3023` at **zero extra FLOPs** — just **`10.8 mnats` above `3.280`** on `carry_kv` inside `0.2249` Strat-HT EF!).

---

## 2. Chunk-Position Split (`p0..255` vs. `p256..2047`) & 5-Bucket Rank-CE Autopsy

### Official `10.49M` Chunk-Position Split
| Arm | `base p0..255` | `base p256..2047` | `carry p0..255` | `carry p256..2047` | `p0..255` Recovery | `p256..2047` Carry Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `W141 P3_A` | `3.5724` | `3.3354` | `3.3160` | `3.3291` | `-256.4m` | `-6.3m` |
| **`W142 Q1`** | **`3.5641`** | **`3.3264`** | **`3.3047`** | **`3.3176`** | **`-259.4m`** | **`-8.8m`** |
| `W142 Q2_CWD25` | `3.5684` | `3.3300` | `3.3067` | `3.3194` | `-261.7m` | `-10.6m` |
| `W142 Q3_CWD25` | `3.5801` | `3.3429` | `3.3203` | `3.3349` | `-259.8m` | `-8.0m` |

### `Rep64K` Calibration Autopsy, `ParamRMS`, & 5-Bucket Target-Rank CE
| Arm | `Rep64K EMA` | `vocab_only` | `CPLM` Lift | `T_opt` (`Bleed`) | `ECE_top1` | `Top5-Top1` | `R_PR` | `Rank 1` | `Ranks 2–5` | `Ranks 6–50` | `Ranks 51–1000` | `Rank >1000` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W141 P3_A` | `3.3600` | `3.5736` | `+213.6m` | `1.000` (`0.00m`) | `-0.04%` | `22.10%` | `30.64` | `0.2628` | `0.5576` | `1.0504` | `1.0926` | `0.3966` |
| **`W142 Q1`** | **`3.3535`** | **`3.5667`** | `+213.2m` | `1.000` (`0.00m`) | **`+0.03%`** | `22.06%` | **`25.16`** | `0.2626` | `0.5580` | `1.0517` | **`1.0873`** | **`0.3939`** |
| `W142 Q2_CWD25` | `3.3535` | `3.5706` | `+217.0m` | `1.000` (`0.00m`) | `+0.06%` | `22.25%` | `26.13` | `0.2627` | `0.5624` | `1.0487` | `1.0826` | `0.3972` |
| `W142 Q3_CWD25` | `3.3722` | `3.5879` | `+215.7m` | `1.000` (`0.00m`) | `+0.28%` | `22.17%` | `25.17` | `0.2602` | `0.5592` | `1.0524` | `1.0935` | `0.4069` |

### Final Parameter RMS Breakdown (`ParamRMS`)
| Arm | `trunk_anvil2_free` | `w_vocab` | `w_embed` | `ve_8x` | `stiefel_up` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`W142 Q1`** | `0.08396` | `0.53990` | `0.91687` | `0.75107` | `0.02552` |
| `W142 Q2_CWD25` | `0.08390` | `0.53530` | `0.91725` | `0.77161` | `0.02552` |
| `W142 Q3_CWD25` | `0.08654` | `0.53579` | `0.91603` | `0.75725` | `0.03125` |

---

## 3. Mechanistic Diagnosis of All Three Arms

1. **Why `Q1` (`ANVIL2 2.5×` + Dense `AdamW` CWD `0.02`) Won So Decisively (`-8.92m / -11.43m` @ `0` FLOPs):**
   - Exactly reproduced `SR-11b`'s cooldown slingshot on `v6e-1`: trailed `W141 P3_A` by `+20.5m` at `400M` (`3.7300` vs `3.7095`) and `+15.5m` at `700M` (`3.5285` vs `3.5130`), then surged `-175.0m` from `700M → 946M` to overtake at `900M` and finish `-8.92m` ahead on `baseline` and `-11.43m` ahead on `carry_kv`.
   - Tightened final-layer participation ratio `R_PR` from `30.64 → 25.16` without compressing `Top5 − Top1` (`22.06%`), trimming both `Ranks 51–1000` (`-5.4m`) and `Rank > 1000` (`-2.7m`) while keeping `ECE_top1 = +0.03%` and `0.00m` temperature bleed.

2. **Why `Q2_CWD25` (`n = 2` Birkhoff `mHC`) Is Retired at `8L` Depth (`+3.67m base / +1.75m carry`, `+11.4m` Wall):**
   - `mHC` clearly avoided collapse and learned rich dual-stream routing (`L2 alpha_attn = 0.674`, `L7 alpha_mlp = 0.356`, `w_pre_mlp_s0 = 0.50–0.80`, `w_post_attn` heavily routing to stream 0 `[1.46–1.93, 0.03–0.72]`, `mhc_out_weights = [0.067, 0.933]`), matching `Q1` on `Rep64K` (`3.3535`) and improving `CPLM` (`+217.0m`).
   - However, on an `8L` model that already has `su2_cayley` U-Net mirror skips and `psi0_highway`, splitting the residual highway across 2 streams cost `+3.9m` on `vocab_only` (`3.5706` vs `3.5667`), `+3.67m` on Official `10.49M` `baseline`, and `+14%` wall-clock time.

3. **Why `Q3_CWD25` (`Iso-FLOP 1024r GLU-QuadKerr`) Is Retired (`+16.42m base / +17.06m carry`):**
   - Exact FLOP/param parity was verified (`MLP = 113.25 MF/tok`, `3 × 768 × 1024 == 2 × 768 × 1536`, `81.2m` train wall vs `Q1`'s `81.5m`).
   - **Smoking-Gun Cause in `g_mlp_per_layer`:** Multiplicative `2 * rat_sig(W_gate @ h_m)` on top of `QuadKerr`'s already-sparse degree-2 threshold suffered severe early-layer suppression (`L0–L4` `mean(g_mlp)` collapsed to **`0.097, 0.076, 0.124, 0.109, 0.160`** before rising to `0.279, 0.478, 0.513` in `L5–L7`), starving early-layer MLP capacity (forcing `L2` Engram `in_lambda_4g / skip` to surge from `24.0 → 45.5` in compensation). Ungated `1536r` `QuadKerr` remains strictly superior by `> 16m`.

---

## 4. Artifacts & Compliance Verification
- **Plan & Config:** [EXPERIMENT_PLAN_161.md](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_161.md), [wave142_cwd25_mhc_glu.json](file:///home/festivity/agy/QuantumDLBlocks/configs/wave142_cwd25_mhc_glu.json)
- **Implementation & Tests (`ALL 6 GATES PASSED`, `8 passed` local & live TPU):** [wave142_cwd25_mhc_and_glu.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave142_cwd25_mhc_and_glu.py), [wave142_eval_and_autopsy.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave142_eval_and_autopsy.py), [run_wave142_cwd25_mhc_glu_suite.py](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave142_cwd25_mhc_glu_suite.py), [test_wave142_cwd25_mhc_and_glu.py](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave142_cwd25_mhc_and_glu.py)
- **Harvested Diagnostics & Dashboard Cache:** [w142_arms_summary.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w142_arms_summary.json), [w142_q1_p3a_cwd25_adamw02.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w142_q1_p3a_cwd25_adamw02.json), [w142_q1_p3a_cwd25_adamw02_results.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/live_logs/w142_q1_p3a_cwd25_adamw02_results.json)
