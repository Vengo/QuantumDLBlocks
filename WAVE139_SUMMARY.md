# Wave 139 Summary — RMS-Invariant `Engram-L2` (`N1`), Bilinear Content-Gating (`N2`), & 3-Stage `6×128d` Engram (`Auto-N3`)

**Plan:** [`EXPERIMENT_PLAN_158.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_158.md) | **Config:** [`configs/wave139_engram_fusion_content_3stage.json`](file:///home/festivity/agy/QuantumDLBlocks/configs/wave139_engram_fusion_content_3stage.json)  
**Hardware:** Single GCP `v6e-1` (`qdl-v6e-w139-eu`, `europe-west4-a`, `3h 59m` total end-to-end inside `4.2h` cap, **unconditionally deleted & verified `0` active TPUs across all zones**)  
**Compute Ceiling:** Exact `0.2250 ± 0.002` Strat-HT EF (`<= 39s` on `8×H100` North Star), `0` NaN skips across all 3 arms, `zero_data_peek_verified = True` (`training_shards_read == 0`).

---

## 1. Headline Results — Official `10,485,760`-Token FineWeb Shard-0 Certification (`kjj0/fineweb10B-gpt2`)

| Arm / Run Key | Architecture Delta (on `W138 M1` Base) | Tokens / Exact Strat-HT EF | Peak HBM / Wall | Official `10.49M` `baseline` (Top-1) | `baseline` `p0..255` / `p256..2047` | Official `10.49M` `carry_kv` (Top-1) | `carry_kv` `p0..255` / `p256..2047` | Carry Bonus | `Rep64K EMA` (`vocab` / `CPLM`) | Projected `8×H100` `85M`-row (`base` / `carry`) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W138 M1`** *(Anchor)* | `Engram-L2 (256,128,128,256)` + `1×` gate LR, raw `x + sp_l2` | `958M` / `0.2251 EF` | `23.05 GiB` / `69.8m` | **`3.380806`** (`38.12%`) | — | `3.354848` (`38.46%`) | — | `-25.96m` | `3.3804` (`3.5909` / `+210.4m`) | `3.3607` / `3.3296` | Anchor |
| **`W139 N1`** (`w139_n1_engram_l2_norm_invar`) | **`M1` + Gate-G4 `0`-`sqrt` RMS-Invariant `L2` Fusion** (`0` extra FLOPs) | `958M` / `0.2251 EF` | `23.05 GiB` / `69.6m` | `3.380974` (`38.11%`, `+0.17m`) | `3.5867` / `3.3516` | **`3.350290`** (`38.48%`, **`-4.56m`**) | **`3.3345`** / `3.3525` | **`-30.68m`** | **`3.3753`** (`3.5913` / **`+216.0m`**) | `3.3609` / **`3.3251`** | **PROMOTE (NEW `carry_kv` RECORD)** |
| **`W139 N2`** (`w139_n2_engram_content_gate`) | `M1` + Gate-G4 Bilinear Content-Context Gate (`+3.54 MF/tok`) | `943M` / `0.2249 EF` | `23.06 GiB` / `69.2m` | `3.381900` (`38.09%`, `+1.09m`) | `3.5892` / `3.3523` | `3.352394` (`38.46%`, `-2.45m`) | `3.3397` / `3.3542` | `-29.51m` | `3.3771` (`3.5957` / `+218.6m`) | `3.3618` / `3.3272` | **RETIRE** |
| **`W139 N3`** (`w139_n3_engram_3stage_6x128`) | **Auto-N3:** `6×128d` (`x0 + L1 + L4`), **`norm_invar=True`**, `bilinear=False` | `958M` / `0.2251 EF` | `23.06 GiB` / `73.1m` | `3.389991` (`38.04%`, `+9.19m`) | `3.5964` / `3.3605` | `3.363723` (`38.38%`, `+8.88m`) | `3.3429` / `3.3667` | `-26.27m` | `3.3847` (`3.5996` / `+215.0m`) | `3.3699` / `3.3385` | **RETIRE** |

> **All 3 Preflights Passed (`<= 29.0 GiB`):** `N1 = 20.59 GiB` (`149.0k tok/s` full-vocab), `N2 = 20.60 GiB` (`148.2k`), worst-case `N3_NIBI = 20.603 GiB` (`143.6k`, `0%` TPU padding on `6×128d`).  
> **Auto-N3 Inheritance Trigger:** `norm_invar=True` (`N1` `carry_gain = +4.56m >= +3.0m`, `base_delta = +0.17m <= +1.5m`) and `content_bilinear=False` (`N2` `base_gain = -1.09m < +2.0m`).

---

## 2. Diagnostic Autopsy: 5-Bucket Rank-CE, Chunk-Position Split, `R_PR`, & Per-Order Engram Telemetry

### A. Chunk-Position NLL Discovery (`pos 0..255` vs `pos 256..2047` on Official `10.49M`)
- **`Arm N1` resolved the `carry_kv` mystery definitively:**
  - In `baseline`, `p0..255 = 3.5867` is **`+235.1` mnats worse** than `p256..2047 = 3.3516` due to cold-start context loss at chunk boundaries (`1/8` of all tokens).
  - Under `carry_kv`, `Arm N1` drops **`p0..255` by `-252.2` mnats** (`3.5867 -> 3.3345`), while `p256..2047` stays essentially flat (`3.3516 -> 3.3525`, `+0.96m`).
  - Thus, **`~100%` of the `-30.68m` `carry_kv` bonus is cold-start `pos 0..255` recovery**, and RMS-invariant `L2` fusion recovers **`+4.72` mnats** of carry bonus (`-25.96m -> -30.68m`) plus **`-5.14m` on `Rep64K EMA`** (`3.3804 -> 3.3753`) at **zero extra FLOPs** (`0.2251 EF`) while boosting `CPLM` gain from `+210.4m -> +216.0m` and expanding `R_PR` from `30.21 -> 32.53`!

### B. 5-Bucket Target-Rank CE & Calibration (`Rep64K EMA`, `calib_bleed == 0.00m` on All 3 Arms)

| Arm | `Rank 1` CE (`frac`) | `Ranks 2–5` CE (`Top5−Top1`) | `Ranks 6–50` CE | `Ranks 51–1000` CE | `>1000` CE | `R_PR` | `CPLM` (`g0..3` / `g_wh`) | `nz_frac` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W138 M1`** | `0.2648` (`37.96%`) | `0.5617` (`22.13%`) | `1.0441` | `1.0970` | `0.4128` | `30.21` | `+210.4m` (`0.012/0.073/0.027/0.045/0.009`) | `1.000` |
| **`W139 N1`** | `0.2640` (`38.04%`) | `0.5591` (`22.06%`) | `1.0494` | `1.1016` | **`0.4012`** | **`32.53`** | **`+216.0m`** (`0.011/0.072/0.028/0.045/0.009`) | `1.000` |
| **`W139 N2`** | `0.2664` (`38.05%`) | `0.5630` (`22.14%`) | `1.0424` | `1.0988` | `0.4066` | `31.39` | **`+218.6m`** (`0.013/0.074/0.029/0.044/0.009`) | `1.000` |
| **`W139 N3`** | `0.2680` (`38.07%`) | `0.5605` (`22.04%`) | `1.0404` | `1.1082` | `0.4076` | `31.60` | `+215.0m` (`0.011/0.072/0.028/0.044/0.010`) | `1.000` |

### C. Per-Order Engram Scalars (`in_lambda`), Gate Stats (`g`), Bilinear Alignment (`sim` / `beta`), & `sp_rms`
- **`Arm N1` (`(256, 128, 128, 256)` + Norm-Invar):**
  - `in_lambda`: `bi=14.73`, `tri=14.03`, `4g=42.60`, `skip=38.75`
  - `mean±std(g)`: `bi=1.16±0.27`, `tri=1.24±0.45`, `4g=0.44±0.38`, `skip=0.52±0.35`
  - `sp_rms`: `bi=0.0584`, `tri=0.0649`, `4g=0.0610`, `skip=0.0466` (`table_rms = 0.0564`)
- **`Arm N2` (`(256, 128, 128, 256)` + Bilinear Content Gate):**
  - `in_lambda`: `bi=15.19`, `tri=15.92`, `4g=45.39`, `skip=40.96`
  - `sim_beta` decayed from `1.00` to `0.20 / 0.39 / 0.42 / 0.23`; `mean±std(sim) = -0.33±2.85 / +0.25±1.64 / +0.04±1.31 / -0.27±1.90`; `mean_g = 0.92 / 0.90 / 0.39 / 0.44` (extra damping shaved `-2.45m` on `carry_kv`, but paying `3.54 MF/tok` = `-15M` tokens lost `+1.09m` on `baseline` and lost to `N1` on both metrics).
- **`Arm N3` (`6×128d` across `x0 + L1 + L4` + Norm-Invar):**
  - All 6 orders actively trained: `in_lambda = 14.80 / 13.53 / 38.72 / 39.90 / 32.30 / 34.37`, `mean_g = 1.19 / 1.21 / 0.51 / 0.63 / 0.56 / 0.48`, `sp_rms = 0.0697 / 0.0588 / 0.0614 / 0.0503 / 0.0595 / 0.0302`.
  - **Key Lesson:** Halving `x0 bigram` (`256d -> 128d`) and `L2 skip-1` (`256d -> 128d`) inside the fixed `20.43 GB` (`768d`) iso-HBM budget cost **`+9.02m` baseline / `+13.43m` carry_kv** vs `N1` (and injecting a second residual Engram after global `L3` at `L4` also added `+6.20m` late-chunk `p256..2047` drift in `carry_kv`, vs `+0.96m` on `N1`). High-width `(256, 128, 128, 256)` 2-stage `Engram-L2` is strictly superior to `6×128d` 3-stage!

---

## 3. Locked New Flagship Base & Artifacts
- **New Flagship Base (`W139 N1`):** `8L × 768`, `mlp = 1536r (qt3_all_int8)`, `SSSL W=256`, `2:1` Local GQA, `tau_full = 0.96`, `128`-lane `Engram-L2` `(256, 128, 128, 256)` + **`norm_invar_fusion = True`** + `1×` `adam_lr = 4.5e-4` on all sparse gates, `4H (0,1,2,3) + Walsh-128 + Purity`, `t+2` MTP, `ANVIL2`, `cd = 0.65 linear`, `sparse_min_mult = 0.30` -> **`3.380974 baseline / 3.350290 carry_kv`** @ `0.2251 EF` (projected `8×H100` `85M`-row: **`3.3609 / 3.3251`**).
- **Harvested Artifacts:**
  - Diagnostics: [`.cache/diagnostics/w139_arms_summary.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w139_arms_summary.json), [`.cache/diagnostics/w139_preflight_summary.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w139_preflight_summary.json), [`.cache/diagnostics/w139_n1_engram_l2_norm_invar.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w139_n1_engram_l2_norm_invar.json), [`.cache/diagnostics/w139_n2_engram_content_gate.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w139_n2_engram_content_gate.json), [`.cache/diagnostics/w139_n3_engram_3stage_6x128.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w139_n3_engram_3stage_6x128.json), [`.cache/diagnostics/w139_arms.log`](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w139_arms.log).
  - Dashboard logs & model cards synced into `.cache/live_logs/*w139*` and `.cache/model_cards/*w139*`.
- **Code Modules:** [`src/qdlblocks_jax/wave139_engram_fusion_and_3stage.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave139_engram_fusion_and_3stage.py), [`src/qdlblocks_jax/wave139_eval_and_autopsy.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave139_eval_and_autopsy.py), [`scripts/run_wave139_engram_suite.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave139_engram_suite.py), [`tests/test_wave139_engram_fusion_and_3stage.py`](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave139_engram_fusion_and_3stage.py).
