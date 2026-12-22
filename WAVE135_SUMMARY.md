# Wave 135 Summary Report (`EXPERIMENT_PLAN_154`)

**Status:** **COMPLETE** — All 3 arms (`J1`, `J2`, `Auto-J3 Branch B`) completed cleanly on `qdl-v6e-w135-eu` (`0` NaN skips, `<= 27.81 GiB` Peak HBM, `\$0` inter-region egress across `11` HF FineWeb shards, `0` corpus overlap), certified on in-TPU Official `10.49M` FineWeb Shard-0 (`baseline` + `carry_kv`, `zero_data_peek_verified = True`), synced to local `.cache/{diagnostics,live_logs,model_cards}/`, and `qdl-v6e-w135-eu` was unconditionally deleted (`0` active / `0` queued TPUs verified across `europe-west4-a`, `us-east5-a`, and `us-east5-b`).

---

## 1. Master Comparison (`W134 I1` -> `W135 J1 / J2 / J3`)

All runs on `8L × d_real = 768`, `mlp = 1536r` (`qt3_mlp`), `No-WY`, `4H (0,1,2,3) CPLM + Walsh-128 + Purity`, `t+2` MTP (`tau < 0.35`), `ANVIL2` twin-rail real-Muon, `cd = 0.65 linear`, `Tail EMA @ 70%`, `sparse_min_mult = 0.30`, `sparse_per_hit_wd = 0.001`, exact **`0.2250–0.2251` Strat-HT EF**, `0` NaN skips, and `0.00` mnat temperature bleed (`T_opt = 1.00`):

| Run | Config (`13.3M` Case-Canon Sparse, `20.43 GB` HBM) | Exact Strat-HT (`MF/tok`) | Tokens (`EF`) | Off10M `baseline` (Top-1, `Δ` vs `I1`) | Off10M `carry_kv` (Top-1, `Δ` vs `I1`) | `R_PR` | `sp_rms` | `nz_frac` | Train Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W134 I1` (`BASE`) | Global `T=2048` (`0.70:512:1:1`), `tau=0.92`, unified `13.3M×768` | `273.54` | `823M` (`0.2251`) | `3.406595` (`37.75%`, `0.00m`) | `3.371473` (`38.15%`, `0.00m`) | `28.46` | `0.0603` | `0.901` | `64.1m` |
| **`W135 J1`** | **`SSSL W=256`** (`L0,1,2,4,5,6`) + **`tau_full=0.96`**, unified `13.3M×768` | `249.13` | `903M` (`0.2250`) | **`3.395603`** (`37.85%`, **`-10.99m`**) | **`3.361287`** (`38.25%`, **`-10.19m`**) | `30.42` | `0.0618` | `0.909` | `65.2m` |
| `W135 J2` | `I1` trunk + **Split `13.3M×384×2`** + `2*rat_sig` gate (`<= 2.0`) | `273.54` | `823M` (`0.2251`) | `3.466027` (`36.94%`, `+59.43m`) | `3.458509` (`37.15%`, `+87.04m`) | `29.33` | `0.0179` (`bi .0191 / tri .0167`) | `1.000` | `61.1m` |
| **`W135 J3` (`Branch B`)** | **`J1` (`SSSL W=256`, `tau=0.96`) + `2:1` Local GQA** (`2` KV heads on `6` local layers) | **`234.98`** | **`958M`** (`0.2251`) | **`3.393737`** (`37.85%`, **`-12.86m`**) | **`3.357909`** (**`38.26%`**, **`-13.56m`**) | **`25.88`** | **`0.0631`** | **`0.925`** | `68.8m` |

- **New All-Time `<= 0.225 EF` Records (`Arm J3`):**
  - **Official `10.49M` `baseline`:** **`3.393737`** (`PPL = 29.78`, `Top1 = 37.85%`, `-12.86m` vs `W134 I1`, `-1.87m` vs `Arm J1`, `-233.3m` since Wave 127 `C2` `3.6270`!).
  - **Official `10.49M` `carry_kv`:** **`3.357909`** (`PPL = 28.73`, `Top1 = 38.26%`, `-13.56m` vs `W134 I1`, `-3.38m` vs `Arm J1`, **`-35.83m`** carry bonus!).
- **Projected `8×H100` `85M`-Row Score** (applying `W134 I3/I1`'s exact measured slope of `7.515m/doubling` `baseline` and `9.417m/doubling` `carry_kv` for `13.3M -> 85.0M`, `+2.676` doublings at `0` dense FLOPs):
  - **`baseline`:** `3.3937 - 0.0201 =` **`3.3736`** (`93.6m` from `< 3.280`).
  - **`carry_kv`:** `3.3579 - 0.0252 =` **`3.3327`** (`52.7m` from `< 3.280`).

---

## 2. Per-Component FLOPs/tok Audit (`W134 I1` -> `W135 J1` -> `W135 J3`)

| Component (Fwd+Bwd) | `W134 I1` (`823M` tok) | `W135 J1` (`SSSL W=256, tau=0.96`, `903M` tok) | `W135 J3` (`+ 2:1 Local GQA`, `958M` tok) |
| :--- | :---: | :---: | :---: |
| **`MLP` (`1536r` `qt3_mlp`)** | `113.25 MF/tok` (`40.2%`) | `113.25 MF/tok` (`44.1%`) | **`113.25 MF/tok` (`46.6%`)** |
| **`Attn QKV/O`** | `75.50 MF/tok` (`26.8%`) | `75.50 MF/tok` (`29.4%`) | **`61.34 MF/tok` (`25.3%`, `-14.16M` GQA)** |
| **`Attn Core` (`B1-poly`)** | `37.75 MF/tok` (`13.4%`) | **`22.02 MF/tok` (`8.6%`, `-15.73M` SSSL)** | **`22.02 MF/tok` (`9.1%`)** |
| **`Readout avg`** | `36.24 MF/tok` (`12.9%`, `tau=0.92`) | **`27.56 MF/tok` (`10.7%`, `tau=0.96`, `-8.68M`)** | **`27.56 MF/tok` (`11.4%`)** |
| `MTP` (`tau < 0.35`, info) | `7.84 MF/tok` (`2.8%`) | `7.84 MF/tok` (`3.1%`) | `7.84 MF/tok` (`3.2%`) |
| `4H (0,1,2,3) CPLM` + `Walsh-128` | `7.08 MF/tok` (`2.5%`) | `7.08 MF/tok` (`2.8%`) | `7.08 MF/tok` (`2.9%`) |
| `Read-In + 8×VE` | `3.74 MF/tok` (`1.3%`) | `3.74 MF/tok` (`1.5%`) | `3.74 MF/tok` (`1.5%`) |
| **Exact Strat-HT Total (`with MTP`)** | **`273.54 MF/tok` (`281.39`)** | **`249.13 MF/tok` (`256.98`)** | **`234.98 MF/tok` (`242.82`)** |

---

## 3. 5-Bucket Target-Rank CE, `4H+Walsh` Copy, & Sparse Gate Autopsy (`Rep64K`)

| Run | `Rep64K` CE | `Top5−Top1` | `R1` (`frac`/`CE`) | `R2–5` (`frac`/`CE`) | `R6–50` (`frac`/`CE`) | `R51–1000` (`frac`/`CE`) | `>1000` (`frac`/`CE`) | CPLM Gain | `g0 / g1 / g2 / g3 / g_wh` | `g_bi` / `g_tri` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W134 I1` | `3.4040` | `22.30%` | `37.52%`/`0.2673` | `22.30%`/`0.5652` | `22.22%`/`1.0564` | `14.38%`/`1.1045` | `3.58%`/`0.4106` | `+219.1m` | `.011 / .070 / .029 / .046 / .011` | scalar `in_lambda` |
| **`W135 J1`** | **`3.3942`** | `22.16%` | **`37.74%`/`0.2678`** | `22.16%`/`0.5625` | `22.16%`/`1.0503` | `14.40%`/`1.1065` | `3.54%`/`0.4070` | `+218.6m` | `.012 / .071 / .029 / .048 / .011` | **`7.651`** (`±0`) |
| `W135 J2` | `3.4708` | `22.22%` | `36.63%`/`0.2674` | `22.22%`/`0.5638` | `22.57%`/`1.0699` | `14.78%`/`1.1339` | `3.79%`/`0.4358` | `+219.9m` | `.012 / .071 / .029 / .045 / .011` | **`2.000±.001`** / **`2.000±.008`** |
| **`W135 J3`** | `3.3967` | **`22.42%`** | `37.57%`/**`0.2645`** | `22.42%`/`0.5692` | `22.14%`/`1.0528` | **`14.37%`/`1.1047`** | **`3.51%`/`0.4055`** | `+212.1m` | `.012 / .072 / .029 / .047 / .011` | **`7.649`** (`±0`) |

---

## 4. Key Architectural Takeaways & Wave 136 Recommendations

1. **`SSSL W=256` (`L0,1,2,4,5,6` local / `L3,7` global) + `tau_full = 0.96` (`Arm J1`) is a massive free win (`-10.99m` `baseline` / `-10.19m` `carry_kv`):**
   - Zero transition spike at `tau = 0.96` (`3.3765 -> 3.3642`), `-24.41 MF/tok` saved (`+80M` tokens at exact `0.2250` EF), and full `-34.3m` `carry_kv` retention because `L3`, `L7`, and `4H CPLM + Walsh` stay full `T = 2048`.
2. **`2:1` Local GQA on `SSSL W=256` (`Arm J3 Branch B`) stacks cleanly (`-1.87m` `baseline` / `-3.38m` `carry_kv` over `J1`; `-12.86m` / `-13.56m` over `I1`):**
   - Cutting `6` local layers from `4 -> 2` KV heads saved `14.16 MF/tok` (`+55M` tokens -> `958M` total), boosted `carry_kv` bonus to **`-35.83m`** (`3.3579`), and compressed final-layer `R_PR` from `30.42 -> 25.88` with `0` instability (`median GradNorm ratio = 0.053`).
3. **Exact `Arm J2` Autopsy (`g_max = 2.0` Quadratically Starved the Sparse Table):**
   - On `J1` and `J3`, the unconstrained scalar `in_lambda` grew to **`7.65`**, producing effective sparse injection amplitude `7.65 × 0.0631 = 0.483`.
   - On `J2`, `2 * rational_sigmoid_01(W_g @ x0 + b_g)` hit its hard **`2.0` cap by `tau = 0.036`** (`g_bi = 2.000 ± 0.001`, `g_tri = 2.000 ± 0.008` through `tau = 1.0`). That `3.83×` cap attenuated both forward scale *and* sparse-table SGD gradients `3.83×`, stranding `sp_rms` at `0.0179` (`13.5×` weaker effective injection `0.0358` vs `0.483`) and collapsing `carry_kv` gain (`-7.5m` vs `-35.8m`).
   - **Wave 136 fix if revisiting split/gated sparse:** Multiply an unconstrained per-order learned scalar (`in_lambda_bi * 2 * rational_sigmoid_01(...)`) rather than hard-capping total amplitude at `2.0`.
4. **Remaining Compute Composition & Next High-Leverage Targets (`J3` = `234.98 MF/tok`):**
   - **`MLP` (`46.6%`)** + **`Attn QKV/O` (`25.3%`)** now own **`71.9%`** of `J3`'s FLOPs/tok, while `Readout` (`11.4%`) and `Attn Core` (`9.1%`) have been squeezed down.
   - To close the remaining **`93.6m` `baseline` (`52.7m` `carry_kv`)** post-`85M`-row gap to `< 3.280`, the highest-leverage next axes are: (a) **unconstrained-scale split/gated sparse + multi-scale/skip-bigram features** (`0` dense FLOPs), (b) **active-parameter / MoE or sparse-MLP routing** attacking the `46.6%` MLP slice, and (c) **optimizer / objective upgrades** (`beta_eff` / `gamma_coinc` / readout sharpness or multi-token prediction refinement).

## 5. Artifacts Harvested
- Diagnostics: [w135_j1_sssl_w256_tau96.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w135_j1_sssl_w256_tau96.json), [w135_j2_split_gated_sparse.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w135_j2_split_gated_sparse.json), [w135_j3_auto_branch.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w135_j3_auto_branch.json), [w135_arms_summary.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w135_arms_summary.json), [w135_preflight_summary.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w135_preflight_summary.json), [w135_arms.log](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w135_arms.log).
- Dashboard telemetry synced to `.cache/live_logs/*w135*` and `.cache/model_cards/*w135*`.
- Plan & Code: [EXPERIMENT_PLAN_154.md](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_154.md), [wave135_sssl_split_gqa.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave135_sssl_split_gqa.py), [wave135_eval_and_autopsy.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave135_eval_and_autopsy.py), [run_wave135_sssl_split_gqa.py](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave135_sssl_split_gqa.py), [test_wave135_sssl_split_gqa.py](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave135_sssl_split_gqa.py).
