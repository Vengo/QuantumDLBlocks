# Wave 134 Summary Report (`EXPERIMENT_PLAN_153`)

**Status:** **COMPLETE** — All 3 arms (`I1`, `I2`, `I3`) completed in `3h 48m` on `qdl-v6e-w134-eu` (`<= 4.0h` cap, `0` NaN skips, `$0` inter-region egress across `13` HF FineWeb shards), certified on in-TPU Official `10.49M` FineWeb Shard-0 (`baseline` + `carry_kv`, `zero_data_peek_verified = True`), synced to local `.cache/{diagnostics,live_logs,model_cards}/`, and `qdl-v6e-w134-eu` was unconditionally deleted (`0` active / `0` queued TPUs across `europe-west4-a`, `us-east5-a`, `us-east5-b`).

---

## 1. Master Comparison (`W133 H3` -> `W134 I1 / I2 / I3`)

All runs at exact **`0.2250–0.2251` Strat-HT EF**, `No-WY`, `ANVIL2` twin-rail real-Muon, `x0_only + wd=0.001` case-canonicalized BF16 sign-trick sparse table, `cd = 0.65 linear`, `Tail EMA @ 70%`, `0` NaN skips, `0.00` mnat temp bleed (`T_opt = 1.00`):

| Run | Geometry & Sparse Table | Tokens (`Exact Strat-HT EF`) | Off10M `baseline` (Top-1, Δ vs `H3`) | Off10M `carry_kv` (Top-1, Δ vs `H3`) | `R_PR` | `sp_rms` | `nz_frac` | Train Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W133 H3` (`BASE`) | `8L×768`, `1536r`, `13.3M×768`, `3H(1,2,3)+W`, `tau=0.85`, `sp=0.0` | `783M` (`0.2250`) | `3.413253` (`37.72%`, `0.0m`) | `3.385069` (`38.07%`, `0.0m`) | `24.38` | `0.0584` | `0.797` | `62.6m` |
| **`W134 I1`** | `8L×768`, `1536r`, `13.3M×768`, **`4H(0..3)+W`**, `tau=0.92`, `sp=0.30` | `823M` (`0.2251`) | **`3.406595`** (`37.75%`, **`-6.66m`**) | **`3.371473`** (**`38.15%`**, **`-13.60m`**) | `28.46` | `0.0603` | **`0.901`** | `64.1m` |
| **`W134 I2`** | `8L×512`, `1536r` (`47.3M` dense), **`20M×512`**, **`4H(0..3)+W`** | **`1,139M`** (`0.2250`) | **`3.405550`** (**`37.88%`**, **`-7.70m`**) | `3.384993` (`38.12%`, `-0.08m`) | `24.86` | **`0.0665`** | **`0.903`** | `76.5m` |
| `W134 I3` (`1/4` rows) | Bit-for-bit `I1` except **`3.325M×768`** (`-2.0` doublings) | `823M` (`0.2251`) | `3.421625` (`37.58%`, `+8.37m`) | `3.390307` (`37.95%`, `+5.24m`) | `24.91` | `0.0775` | `0.921` | `61.4m` |

---

## 2. Exact Sparse-Row Scaling Slope & `8×H100` `85M`-Row Projection (`I3` vs `I1`)

Comparing bit-for-bit matched `Arm I3` (`3.325M × 768`) vs `Arm I1` (`13.3M × 768`, exact `2.000` row doublings at `823M` tokens):

- **Official `10.49M` `baseline`:**
  - `Δ(I3 − I1) = +15.03` mnats -> **`7.515` mnats / row doubling**.
  - Scaling `13.3M -> 85.0M` sharded rows on `8×H100` (`+2.676` doublings, `0` dense FLOPs): **`-20.11` mnats** -> projected **`3.3865` `baseline` @ `0.225` EF**!
- **Official `10.49M` `carry_kv`:**
  - `Δ(I3 − I1) = +18.83` mnats -> **`9.417` mnats / row doubling**.
  - Scaling `13.3M -> 85.0M` sharded rows on `8×H100` (`+2.676` doublings, `0` dense FLOPs): **`-25.20` mnats** -> projected **`3.3463` `carry_kv` @ `0.225` EF**!

---

## 3. Per-Component FLOPs/tok Audit (`I1` & `I2`)

| Component (Fwd+Bwd) | `Arm I1` (`8L×768, 1536r`, `823M` tok) | `Arm I2` (`8L×512, 1536r`, `1,139M` tok) |
| :--- | :---: | :---: |
| **`MLP` (`1536r` `qt3_mlp`)** | **`113.25 MF/tok` (`40.2%`)** | **`75.50 MF/tok` (`37.3%`)** |
| **`Attn QKV/O`** | **`75.50 MF/tok` (`26.8%`)** | **`50.33 MF/tok` (`24.9%`)** |
| **`Attn Core` (`B1-poly`)** | `37.75 MF/tok` (`13.4%`) | `37.75 MF/tok` (`18.6%`) |
| **`Readout avg` (`tau=0.92`)** | `36.24 MF/tok` (`12.9%`: `18.9M` samp / `235.9M` full) | `24.16 MF/tok` (`11.9%`: `12.6M` samp / `157.3M` full) |
| `MTP` (`tau < 0.35`, info) | `7.84 MF/tok` (`2.8%`) | `4.95 MF/tok` (`2.5%`) |
| `4H (0,1,2,3) CPLM` | `5.51 MF/tok` (`2.0%`) | `4.72 MF/tok` (`2.3%`) |
| `Walsh-128` | `1.57 MF/tok` (`0.6%`) | `1.57 MF/tok` (`0.8%`) |
| `Read-In + 8×VE` | `1.87 MF/tok` (`0.7%`) | `1.77 MF/tok` (`0.9%`) |
| **Exact Strat-HT Total (`with MTP`)** | **`273.54 MF/tok` (`281.39`)** | **`197.57 MF/tok` (`202.52`)** |

---

## 4. 5-Bucket Target-Rank CE & `4H (0,1,2,3) + Walsh` Copy Autopsy (`Rep64K`)

| Run | `Rep64K` CE | `Top5−Top1` | `R1` (`frac`/`CE`) | `R2–5` (`frac`/`CE`) | `R6–50` (`frac`/`CE`) | `R51–1000` (`frac`/`CE`) | `>1000` (`frac`/`CE`) | CPLM Gain | `g0 / g1 / g2 / g3 / g_wh` | `kap` / `rho` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W133 H3` | `3.4136` | `22.26%` | `37.45%`/`0.2666` | `22.26%`/`0.5657` | `22.18%`/`1.0547` | `14.48%`/`1.1091` | `3.63%`/`0.4174` | `+203.4m` | `— / .026 / .075 / .035 / .022` | `.310`/`.339` |
| **`W134 I1`** | **`3.4040`** | `22.30%` | `37.52%`/`0.2673` | `22.30%`/`0.5652` | `22.22%`/`1.0564` | **`14.38%`/`1.1045`** | **`3.58%`/`0.4106`** | `+219.1m` | `.011 / .070 / .029 / .046 / .011` | `.319`/`.342` |
| **`W134 I2`** | **`3.4040`** | **`22.38%`** | **`37.62%`/`0.2646`** | `22.38%`/`0.5678` | **`21.87%`/`1.0399`** | `14.51%`/`1.1153` | `3.63%`/`0.4164` | **`+219.6m`** | **`.054`**/`.066 / .022 / .018 / .010` | `.328`/`.316` |
| `W134 I3` | `3.4214` | `22.29%` | `37.35%`/`0.2674` | `22.29%`/`0.5686` | `22.11%`/`1.0486` | `14.58%`/`1.1156` | `3.67%`/`0.4211` | `+216.1m` | `.011 / .071 / .029 / .045 / .012` | `.318`/`.339` |

### Key Architectural Takeaways
1. **`Arm I1` upgrades (`4H (0,1,2,3)+Walsh` + `tau_full=0.92` + `sparse_min_mult=0.30`) are ALL clean keepers:** `-6.66m` `baseline` / `-13.60m` `carry_kv` over `H3` at exact iso-EF (`0.2251`), boosting `CPLM` gain `+203.4m -> +219.1m` (`+0.512` nats/hit) and late-cooldown BF16 `nz_frac` from `0.797 -> 0.901` with zero `tau=0.92` spike.
2. **Exact Width Floor Identified (`768w` vs `512w`):** `Arm I2` (`8L×512 + 20M×512`, `47.3M` active dense, `1.14B` tok) nudged `baseline` down another `-1.05m` (`3.4056`, `+0.13%` Top-1), showing we have reached the flat bottom of dense-width shrinking for `baseline`, while `768w` (`Arm I1`) retains a massive `-13.5m` `carry_kv` advantage (`3.3715` vs `3.3850`, driven by `gam = 106.9` vs `17.7` on `512w`!).
3. **Remaining Gap to `< 3.280` `baseline` (`106.5m` post-`85M` sparse projection):** With `MLP` (`40.2%`) + `Attn QKV/O` (`26.8%`) still owning `67%` of FLOPs/tok and `85M` sparse rows closing `20.1m` (`baseline`) / `25.2m` (`carry_kv`) for free on `8×H100`, closing the remaining `~106m` `baseline` (`~66m` `carry_kv`) requires **qualitative architectural / optimizer / objective leaps** (not just further dense shrinking).
