# Wave 140 Summary — Causal `k=4` `Canon` Convolutions (`O1`), Dual-View Multi-Hash `Engram` (`O2`), & Update-Cautious WD `1.5×` (`Auto-O3`)

**Plan:** [`EXPERIMENT_PLAN_159.md`](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_159.md) | **Config:** [`configs/wave140_canon_dual_engram.json`](file:///home/festivity/agy/QuantumDLBlocks/configs/wave140_canon_dual_engram.json)  
**Hardware:** Single GCP `v6e-1` (`qdl-v6e-w140-eu`, `europe-west4-a`, `4h 08m` total inside `4.2h` cap, **unconditionally deleted & verified `0` active TPUs across all zones**)  
**Compute Ceiling:** Exact `0.2250 ± 0.002` Strat-HT EF (`<= 39s` on `8×H100` North Star), `0` NaN skips across all 3 arms, `zero_data_peek_verified = True` (`training_shards_read == 0`).

---

## 1. Headline Results — Official `10,485,760`-Token FineWeb Shard-0 Certification (`kjj0/fineweb10B-gpt2`)

| Arm / Run Key | Architecture Delta (on `W139 N1` Base) | Tokens / Exact Strat-HT EF | Peak HBM / Wall | Official `10.49M` `baseline` (`Top-1`) | `baseline` `p0..255` / `p256..2047` | Official `10.49M` `carry_kv` (`Top-1`) | `carry_kv` `p0..255` / `p256..2047` | Carry Bonus | `Rep64K EMA` (`vocab` / `CPLM`) | Projected `8×H100` `85M`-row (`base` / `carry`) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W139 N1`** *(Anchor)* | `Engram-L2 (256,128,128,256)` + `norm_invar=True` + `1×` gate LR | `958M` / `0.2251 EF` | `23.05 GiB` / `69.6m` | `3.380974` (`38.11%`) | `3.5867` / `3.3516` | `3.350290` (`38.48%`) | `3.3345` / `3.3525` | `-30.68m` | `3.3753` (`3.5913` / `+216.0m`) | `3.3609` / `3.3251` | Anchor |
| **`W140 O1`** (`w140_o1_canon_k4_engram_conv`) | **`N1` + `<BOS>`-Isolated Causal `k=4` `Canon-A/C/E`** (`+0.13%` EF, `1×` `4.5e-4`) | `956M` / `0.2249 EF` | `23.06 GiB` / `73.9m` | `3.376612` (`38.16%`, **`-4.36m`**) | `3.5840` / `3.3470` | `3.350024` (`38.49%`, `-0.27m`) | `3.3330` / `3.3525` | `-26.59m` | `3.3727` (`3.5859` / `+213.2m`) | `3.3565` / `3.3248` | **PROMOTE (`Canon-A/C/E`)** |
| **`W140 O2`** (`w140_o2_dual_case_multihash`) | `N1` + Dual-View `6×128d` (`bi_raw/canon`, `skip_raw/canon`, `0` FLOPs) | `958M` / `0.2251 EF` | `23.06 GiB` / `73.0m` | `3.382117` (`38.11%`, `+1.14m`) | `3.5889` / `3.3526` | `3.351120` (`38.47%`, `+0.83m`) | `3.3377` / `3.3530` | `-31.00m` | `3.3800` (`3.5945` / `+214.5m`) | `3.3620` / `3.3259` | **RETIRE** |
| **`W140 O3_B_O1`** (`w140_o3b_anvil2_cautious_wd1p5x`) | **Auto-O3 Branch B:** **`O1` + `ANVIL2` Update-Cautious WD `1.5×` (`u*p > 0`, `0` FLOPs)** | `956M` / `0.2249 EF` | `23.06 GiB` / `73.6m` | **`3.372528`** (`38.21%`, **`-8.45m` vs `N1` / `-4.08m` vs `O1`**) | **`3.5800`** / **`3.3429`** | **`3.343397`** (**`38.57%`**, **`-6.89m` vs `N1` / `-6.63m` vs `O1`**) | **`3.3281`** / **`3.3456`** | `-29.13m` | **`3.3701`** (**`3.5803`** / `+210.2m`) | **`3.3524`** / **`3.3182`** | **PROMOTE (NEW ALL-TIME RECORDS ON BOTH!)** |

> **All 3 Preflights Passed (`<= 29.0 GiB`):** `O1 = 20.594 GiB` (`143.6k tok/s` full-vocab), `O2 = 20.594 GiB` (`145.0k`), worst-case `O3_A = 20.596 GiB` (`139.4k`, `0%` TPU padding).  
> **Auto-O3 Branch Selection:** `O1` beat `N1` cleanly (`-4.36m` baseline / `-0.27m` carry_kv, `w1=True`) while `O2` regressed slightly (`+1.14m` / `+0.83m`, `w2=False`), cleanly routing `Auto-O3` to **Branch B (`O3_B_O1`: Update-Cautious WD `1.5×` on `O1`)**, which smashed **BOTH** records by a further `-4.08m` baseline and `-6.63m` carry_kv at **zero extra FLOPs**!

---

## 2. Diagnostic Autopsy: 5-Bucket Rank-CE, `Canon-A/C/E` Filter RMS, `R_PR`, & Per-Order Sparse Telemetry

### A. 5-Bucket Target-Rank CE & Calibration (`Rep64K EMA`, `calib_bleed == 0.00m` on All 3 Arms)

| Arm | `Rank 1` CE (`frac`) | `Ranks 2–5` CE (`Top5−Top1`) | `Ranks 6–50` CE | `Ranks 51–1000` CE | `>1000` CE | `ECE_top1` | `R_PR` | `CPLM` (`vocab_only`) | `nz_frac` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W139 N1`** | `0.2640` (`38.04%`) | `0.5591` (`22.06%`) | `1.0494` | `1.1016` | `0.4012` | `-0.05%` | `32.53` | `+216.0m` (`3.5913`) | `1.000` |
| **`W140 O1`** | `0.2639` (`37.99%`) | `0.5618` (`22.16%`) | `1.0466` | `1.1032` | **`0.3972`** | `-0.05%` | `31.25` | `+213.2m` (`3.5859`) | `1.000` |
| **`W140 O2`** | `0.2676` (`38.01%`) | `0.5608` (`22.09%`) | `1.0457` | `1.1055` | `0.4004` | `-0.24%` | `32.24` | `+214.5m` (`3.5945`) | `1.000` |
| **`W140 O3_B_O1`** | **`0.2623`** (`38.02%`) | `0.5649` (**`22.24%`**, `Top5=60.26%`) | **`1.0369`** | `1.1071` | `0.3989` | **`+0.02%`** | `30.79` | `+210.2m` (**`3.5803`**) | `1.000` |

- **Why `O3_B_O1` (`Canon-k4` + `Update-Cautious WD 1.5×`) Won So Decisively (`-8.45m` baseline / `-6.89m` carry_kv vs `N1`):**
  1. **`Canon-A/C/E` (`O1`: `-4.36m` baseline, `+0.13%` EF):** All three `<BOS>`-isolated causal depthwise conv sites learned strong non-zero lag filters under `1×` `4.5e-4`:
     - **`O1` `w[1..3]` RMS:** `Canon-A = 0.1039` (per-layer `[0.130, 0.121, 0.113, 0.102, 0.127, 0.092, 0.074, 0.072]`), `Canon-C = 0.0984` (peaking at middle layers `L3–L6: [0.126, 0.137, 0.131, 0.119]`), `Canon-E = 0.0626` (`w[0] = 0.173`).
     - **`O3_B_O1` `w[1..3]` RMS:** grew even cleaner under update-cautious WD (`Canon-A = 0.1077`, `Canon-C = 0.1040`, `Canon-E = 0.0631`).
  2. **`ANVIL2` Update-Cautious WD `1.5×` (`O3_B_O1` vs `O1`: `-4.08m` baseline / `-6.63m` carry_kv at `0` FLOPs!):** Gating weight decay directly on the Polar-Express orthogonalized update sign `(u_b * p) > 0` at `wd_eff = 0.015` (instead of slow-rail `b_slow * p > 0` at `0.010`) cut pure trunk `vocab_only_ce` by **`-5.6m`** (`3.5859 -> 3.5803`, **`-11.0m` vs `N1`**!), cut `Ranks 6–50` CE by **`-9.7m`**, drove `ECE_top1` to **`+0.02%`**, AND restored `carry_kv` `p256..2047` from `3.3525 -> 3.3456` (`-6.9m`!)!
  3. **Why `O2` (`DualCaseMultiHash 6×128d`) Was Retired (`+1.14m` baseline / `+0.83m` carry_kv):** All 6 views trained cleanly (`lam = 14.0/14.1/14.1/42.9/40.4/37.4`, `sp_rms = 0.061/0.063/0.064/0.061/0.048/0.047`), but halving `bi_canon` and `skip_canon` from `256d -> 128d` to carve out `bi_raw`/`skip_raw` inside `20.43 GB` iso-HBM slightly underperformed single unified `256d` case-canonicalized tables. Lock `(256, 128, 128, 256)`!

---

## 3. Locked New Flagship Base & Artifacts
- **New All-Time Flagship Base (`W140 O3_B_O1`):** `8L × 768`, `mlp = 1536r (qt3_all_int8)`, `SSSL W=256`, `2:1` Local GQA, `tau_full = 0.96`, `128`-lane `Engram-L2` `(256, 128, 128, 256)` + **`norm_invar_fusion = True`** + **`Canon-A/C/E` (`k=4`, `1×` `4.5e-4`)** + **`ANVIL2` Update-Cautious WD `1.5×` (`u_b * p > 0`, `wd_eff = 0.015`)**, `4H (0,1,2,3) + Walsh-128 + Purity`, `t+2` MTP, `cd = 0.65 linear`, `sparse_min_mult = 0.30` -> **`3.372528 baseline / 3.343397 carry_kv`** @ `0.2249 EF` (projected `8×H100` `85M`-row: **`3.3524 baseline / 3.3182 carry_kv`**).
- **Harvested Artifacts:**
  - Diagnostics: [`.cache/diagnostics/w140_arms_summary.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w140_arms_summary.json), [`.cache/diagnostics/w140_preflight_summary.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w140_preflight_summary.json), [`.cache/diagnostics/w140_o1_canon_k4_engram_conv.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w140_o1_canon_k4_engram_conv.json), [`.cache/diagnostics/w140_o2_dual_case_multihash.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w140_o2_dual_case_multihash.json), [`.cache/diagnostics/w140_o3b_anvil2_cautious_wd1p5x.json`](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w140_o3b_anvil2_cautious_wd1p5x.json), [`.cache/diagnostics/w140_arms.log`](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w140_arms.log).
  - Dashboard logs & model cards synced into `.cache/live_logs/*w140*` and `.cache/model_cards/*w140*`.
- **Code Modules:** [`src/qdlblocks_jax/wave140_canon_and_dual_engram.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave140_canon_and_dual_engram.py), [`src/qdlblocks_jax/wave140_eval_and_autopsy.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave140_eval_and_autopsy.py), [`scripts/run_wave140_canon_and_dual_suite.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave140_canon_and_dual_suite.py), [`tests/test_wave140_canon_and_dual_engram.py`](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave140_canon_and_dual_engram.py).
