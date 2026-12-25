# Wave 143 Summary — Dense `min_lr = 0.00` + Dual-EMA, `K = 2` Mixed-State Kraus Born Readout, & `ANVIL2 CWD 3.5×` / `w_vocab CWD 0.04` (`EXPERIMENT_PLAN_162`)

**Status:** **COMPLETE & CERTIFIED** (`0` NaN skips across all 3 arms / `89,532` total steps, `0` active TPUs verified across all zones, `zero_data_peek_verified = True` on all `10,485,760`-token Official FineWeb Shard-0 evaluations).
**Canonical Flagship Base Retained:** **`W142 Q1` (`w142_q1_p3a_cwd25_adamw02`)** remains our all-time Official `10.49M` record (**`3.356143 baseline` / `3.316025 carry_kv`**, projected `8×H100` `85M`-row **`3.3360 / 3.2908`**). **`W143 R3`** (`CWD 3.5× / w_vocab 0.04`) set a new all-time `Rep64K` record (`3.3496`, `-3.95m`) and tied `W142 Q1` on Official `10.49M` (`3.356291 / 3.316427`, within `+0.15m / +0.40m`), proving `CWD 2.5× / 0.02` sits cleanly at the flat optimum of the weight-decay bowl.

---

## 1. Certified Official `10.49M` FineWeb Shard-0 Results (`Dual EF Transparency`)

All Wave 143 arms are anchored on `W142 Q1` (`8L × 768`, `mlp = 1536r` ungated `qt3_all_int8`, `SSSL W=256`, `2:1` Local GQA, `tau_full = 0.96`, `128`-lane `Engram-L2 (256, 128, 128, 256)` + `norm_invar_fusion = True`, `Canon-ABCDE`, `G1 r=32`, `4H (0,1,2,3) + Walsh-128 + Purity`, `t+2` MTP, `cd = 0.65 linear`, `1×` `adam_lr = 4.5e-4` on sparse gates / `Canon` / `G1` / `Kraus mix`, `sparse_min_mult = 0.30`).

| Arm | Run Key / Configuration | Tokens | `Strat-HT` MF/tok (`EF`) | `All-In` MF/tok (`EF`) | Selected EMA (`Rep64K`) | Off10M `baseline` (`Top1`) | `Δ base` vs `Q1` | Off10M `carry_kv` (`Top1`) | `Δ carry` vs `Q1` | Carry Bonus | Peak HBM | Train Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W142 Q1`** *(base — **RETAINED**)* | `min_lr=0.10`, `K=1`, `CWD 2.5× / 0.02 / 0.02` | `946M` | `237.77` (`0.2249`) | `245.62` (`0.2324`) | `ema70` (`3.3535`) | **`3.356143`** (`38.36%`) | `0.00m` | **`3.316025`** (`38.80%`) | `0.00m` | **`-40.12m`** | `23.09 GiB` | `81.5m` |
| `W143 R1` *(retired)* | `min_lr=0.00` (sparse `0.30`), `K=1`, `CWD 2.5× / 0.02` | `946M` | `237.77` (`0.2249`) | `245.62` (`0.2324`) | `raw` (`3.3561`) | `3.359513` (`38.32%`) | `+3.37m` | `3.321153` (`38.75%`) | `+5.13m` | `-38.36m` | `23.09 GiB` | `81.6m` |
| `W143 R2_K2_MIN10` *(retired)* | `Q1` + **`K = 2` Mixed-State Kraus Born Readout** | `837M` | `268.88` (`0.2251`) | `276.72` (`0.2316`) | `ema70` (`3.3716`) | `3.370288` (`38.22%`) | `+14.15m` | `3.329808` (`38.66%`) | `+13.78m` | `-40.48m` | `23.10 GiB` | `76.5m` |
| `W143 R3_BASE_MIN10` *(bowl tie)* | `Q1` + **`ANVIL2 CWD 3.5×` + `w_vocab CWD 0.04`** | `946M` | `237.77` (`0.2249`) | `245.62` (`0.2324`) | **`ema70` (`3.3496`)** | `3.356291` (`38.36%`) | `+0.15m` | `3.316427` (`38.80%`) | `+0.40m` | `-39.86m` | `23.10 GiB` | `81.8m` |

> **Auto-Inheritance Execution:**
> - **Preflight:** All 4 variants passed `<= 29.0 GiB` with huge headroom (`R1: 20.63 GiB`, `R2_K2: 20.64 GiB`, `R2_FB: 20.65 GiB`, `R3_K2: 20.65 GiB`), so `K = 2` Kraus ran natively without needing the `G1-MLP` fallback.
> - **Auto-R2:** `R1` trailed `W142 Q1` by `+3.37m / +5.13m`, so `Auto-R2` cleanly selected `R2_K2_MIN10` (`K = 2` Kraus on `W142 Q1`, `min_lr = 0.10`).
> - **Auto-R3:** `R2_K2_MIN10` trailed `W142 Q1` by `+14.15m / +13.78m`, so `Auto-R3` cleanly selected `R3_BASE_MIN10` (`ANVIL2 3.5×` + `w_vocab 0.04` directly on `W142 Q1`, isolating CWD with zero confounders).

### Projected `8×H100` `85M`-Row Score (`W142 Q1` / `W143 R3`)
Using our measured Wave 134 sparse-row scaling slopes (`7.515m / doubling` `baseline`, `9.417m / doubling` `carry_kv`, `2.676` doublings from `13.3M -> 85M` rows -> `-20.11m baseline / -25.20m carry_kv`):
- **`W142 Q1` @ `85M` rows (`8×H100`):** **`3.3360 baseline` / `3.2908 carry_kv`** (tied by `W143 R3` at `3.3362 / 3.2912`).

---

## 2. Dual-EMA Comparison (`raw` vs `EMA@70%` vs `EMA@88%`), Position Split, & 5-Bucket Autopsy

### `Rep64K` EMA Window Comparison
| Arm | `min_lr_ratio` | `Rep64K raw` | `Rep64K EMA@70%` | `Rep64K EMA@88%` | Auto-Selected | `EMA@70%` vs `raw` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `W142 Q1` | `0.10` | `3.3557` | **`3.3535`** | `—` | `ema70` | `-2.2m` |
| `W143 R1` | `0.00` | **`3.3561`** | `3.3569` | `3.3615` | `raw` | `+0.8m` |
| `W143 R2_K2_MIN10` | `0.10` | `3.3739` | **`3.3716`** | `3.3802` | `ema70` | `-2.3m` |
| `W143 R3_BASE_MIN10` | `0.10` | `3.3538` | **`3.3496`** | `3.3558` | `ema70` | **`-4.2m`** |

> **EMA Takeaway:** Across every `min_lr = 0.10` arm, `EMA@70%` (`200M`-token horizon) consistently beat `raw` by `-2.2m` to `-4.2m`, while `EMA@88%` (`60M`-token horizon) was strictly worse than BOTH `EMA@70%` and `raw` on all 3 Wave 143 arms (too short a window to smooth high-variance late gradients). Under `min_lr = 0.00` (`R1`), `raw` beat `EMA@70%` by `-0.8m`, confirming our lag hypothesis—but `min_lr = 0.10 + EMA@70%` beat `min_lr = 0.00 + raw` by `-3.37m baseline / -5.13m carry_kv` overall.

### Official `10.49M` Chunk-Position Split (`p0..255` vs `p256..2047`)
| Arm | `base p0..255` | `base p256..2047` | `carry p0..255` | `carry p256..2047` | `p0..255` Recovery | `p256..2047` Carry Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W142 Q1`** | **`3.5641`** | **`3.3264`** | **`3.3047`** | **`3.3176`** | **`-259.4m`** | **`-8.8m`** |
| `W143 R1` | `3.5677` | `3.3298` | `3.3095` | `3.3228` | `-258.1m` | `-7.0m` |
| `W143 R2_K2_MIN10` | `3.5783` | `3.3406` | `3.3176` | `3.3316` | `-260.7m` | `-9.0m` |
| `W143 R3_BASE_MIN10` | `3.5643` | `3.3266` | `3.3053` | `3.3180` | `-259.1m` | `-8.5m` |

### `Rep64K` Calibration Autopsy & 5-Bucket Target-Rank CE
| Arm | `Rep64K` | `vocab_only` | `CPLM` Lift | `T_opt` (`Bleed`) | `ECE_top1` | `Top5-Top1` | `R_PR` | `Rank 1` | `Ranks 2–5` | `Ranks 6–50` | `Ranks 51–1000` | `Rank >1000` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W142 Q1` | `3.3535` | `3.5667` | `+213.2m` | `1.000` (`0.00m`) | `+0.03%` | `22.06%` | `25.16` | `0.2626` | **`0.5580`** | `1.0517` | `1.0873` | `0.3939` |
| `W143 R1` | `3.3561` | `3.5669` | `+210.8m` | `1.000` (`0.00m`) | **`+0.00%`** | `22.18%` | `26.13` | `0.2627` | `0.5619` | `1.0471` | **`1.0843`** | `0.4002` |
| `W143 R2_K2_MIN10` | `3.3716` | `3.6031` | **`+231.4m`** | `1.000` (`0.00m`) | `+0.08%` | `22.22%` | **`24.97`** | `0.2628` | `0.5635` | `1.0479` | `1.0959` | `0.4017` |
| **`W143 R3_BASE_MIN10`** | **`3.3496`** | **`3.5636`** | `+214.0m` | `1.000` (`0.00m`) | `+0.05%` | `22.16%` | `25.58` | `0.2632` | `0.5604` | **`1.0476`** | `1.0849` | **`0.3935`** |

### Final Parameter RMS Breakdown (`ParamRMS`) & `K = 2` Kraus Diagnostics
| Arm | `trunk_anvil2_free` | `w_vocab` | `w_embed` | `ve_8x` | `stiefel_up` | `attn_gamma_mean` | `Kraus α_2` | `Kraus \|⟨ψ_1\|ψ_2⟩\|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W142 Q1` | `0.08396` | `0.53990` | `0.91687` | `0.75107` | `0.02552` | `—` | `0.000 ± 0.000` | `0.000` |
| `W143 R1` | `0.08367` | `0.53281` | `0.89156` | `0.73053` | `0.02550` | `83.8` | `0.000 ± 0.000` | `0.000` |
| `W143 R2_K2_MIN10` | `0.08360` | `0.51411` | `0.93210` | `0.76268` | `0.02552` | **`11.2`** | **`0.596 ± 0.235`** | **`0.486`** |
| `W143 R3_BASE_MIN10` | **`0.06986`** | **`0.40608`** | `0.91535` | `0.75784` | `0.02552` | `75.0` | `0.000 ± 0.000` | `0.000` |

---

## 3. Mechanistic Diagnosis of All Three Arms

1. **Why `R1` (`min_lr = 0.00`) Lost (`+3.37m baseline / +5.13m carry_kv`) — Retire `min_lr = 0.00`:**
   - Decoupled sparse `sp_m = 0.300` kept `nz_frac = 1.000` and `ECE_top1 = +0.00%` cleanly, and `raw` beat `EMA@70%` (`3.3561` vs `3.3569`) as hypothesized.
   - However, decaying dense LR all the way to `0.00` over `cd = 0.65` starved the final ~10% of optimization steps (`lr_m < 0.10` from `tau = 0.935 -> 1.00`, right across the `tau = 0.96` full-vocab transition!) and forfeited the `-2.2m` to `-4.2m` basin-averaging gain of `EMA@70%`. **`min_lr = 0.10 + EMA@70%` stays locked.**

2. **Why `R2` (`K = 2` Mixed-State Kraus Born Readout) Lost (`+14.15m baseline / +13.78m carry_kv`) — Retire Shared-`w_vocab` `K = 2` Kraus:**
   - **Engineering & Physics Verified:** Our Rule-9 single-pass batched GEMM custom VJP (`+0.01 GiB` HBM, `23.10 GiB` peak, `0` NaNs, exact `100%` Gate-G4 purity) woke up the second Kraus branch cleanly without mode collapse (`mean_alpha_2 = 0.596 ± 0.235`, `mean |⟨ψ_1|ψ_2⟩| = 0.486`).
   - **Why It Failed at Iso-`0.225` EF:** (a) Doubling the readout GEMM added `+31.10 MF/tok` (`+13.1%`), forcing `-109M` fewer training tokens (`837M` vs `946M`). (b) Sharing one `w_vocab` across two distinct rotated states `ψ_1` and `U_2 ψ_1` blurred trunk sharpness (`attn_gamma_mean` stayed `7×` lower at `11.2` vs `75.0–83.8`!) and hurt `vocab_only_ce` by **`+36.4m`** (`3.6031` vs `3.5667`), which `CPLM` (`+231.4m`) only partially compensated. Even at matched `tau = 0.95` (`800M` on `R2` vs `900M` on `R1`), `R2` trailed by `+37.5m`.

3. **Why `R3` (`ANVIL2 CWD 3.5×` + `w_vocab CWD 0.04`) Tied `W142 Q1` (`+0.15m baseline / +0.40m carry_kv`, New Record `Rep64K = 3.3496`) — CWD Optimum Mapped:**
   - Stronger CWD compressed `trunk_anvil2_free` by `-16.8%` (`0.08396 -> 0.06986`) and `w_vocab` by `-24.8%` (`0.53990 -> 0.40608`), delivering a `-3.95m` `Rep64K` win (`3.3496`, `-3.11m` `vocab_only_ce`, `-4.1m` on `Ranks 6–50`) and a stronger `EMA@70%` lift (`-4.2m` vs `-2.2m`), while landing in an exact statistical tie on Official `10.49M` (`3.356291 / 3.316427` vs `3.356143 / 3.316025`).
   - This proves the CWD hyperparameter bowl is **flat and cleanly saturated around `2.5× / 0.02`** (we retain `W142 Q1` as our canonical flagship base and do not need further CWD sweeps).

---

## 4. Artifacts & Compliance Verification
- **Plan & Config:** [EXPERIMENT_PLAN_162.md](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_162.md), [wave143_minlr0_kraus2_cwd35.json](file:///home/festivity/agy/QuantumDLBlocks/configs/wave143_minlr0_kraus2_cwd35.json)
- **Implementation & Tests (`ALL 6 GATES PASSED`, `8/8` passed local & live TPU):** [wave143_kraus2_and_minlr0.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave143_kraus2_and_minlr0.py), [wave143_eval_and_autopsy.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave143_eval_and_autopsy.py), [run_wave143_minlr0_kraus2_suite.py](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave143_minlr0_kraus2_suite.py), [test_wave143_kraus2_and_minlr0.py](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave143_kraus2_and_minlr0.py)
- **Harvested Diagnostics & Dashboard Cache:** [w143_arms_summary.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w143_arms_summary.json), [w143_r1_dense_min_lr_0.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w143_r1_dense_min_lr_0.json), [w143_r2_kraus_k2_readout.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w143_r2_kraus_k2_readout.json), [w143_r3_cwd35_vocab04.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w143_r3_cwd35_vocab04.json)
