# Wave 138 Summary Report (`EXPERIMENT_PLAN_157`)

**Status:** **COMPLETE — NEW ALL-TIME `<= 0.225 EF` RECORDS!** All 3 arms (`M1: 128-lane Engram-L2 + 1× Gate LR`, `M2: Quadrature TST tau=0.35 + Decoupled CPLM`, `Auto-M3 Branch C: Quadrature TST tau=0.25 + Joint Plateau`) completed cleanly on `qdl-v6e-w138-eu` (`0` NaN skips, `<= 24.23 GiB` Peak HBM, `\$0` inter-region egress across `14` HF FineWeb shards, `0` corpus overlap), certified on in-TPU Official `10.49M` FineWeb Shard-0 (`baseline` + `carry_kv`, `zero_data_peek_verified = True`), synced to local `.cache/{diagnostics,live_logs,model_cards}/`, and `qdl-v6e-w138-eu` was unconditionally deleted (`0` active / `0` queued TPUs verified across `europe-west4-a`, `us-east5-a`, and `us-east5-b`).

---

## 1. Pre-Flight Verification (`HBM <= 29.0 GiB`, Live TPU `pytest`)

- **Live TPU `pytest` (`4 passed in 46.94s`):** Verified exact `0.0` `tst_target_leak_max` and `0.0` `tst_bos_leak_max` across both `split2_x0` and `engram4_x0_l2` and both parities `offset ∈ {0, 1}`, `< 1e-5` `J` orthogonality/norm error, `1×` `sparse_gate_proj` routing (`4.5e-4`), and bit-for-bit `copy_head` freeze (`copy_step == 0`) during `s = 2` -> fresh wakeup in `s = 1`.
- **Worst-Case Full-Vocab Pre-Flight:**
  - `M1` (`Engram-L2 (256, 128, 128, 256)` + `1×` gate LR): **`20.59 GiB` HBM**, `PASS`.
  - `M2` (`Quadrature TST s=2 → s=1` + decoupled `CPLM`): **`20.61 GiB` HBM**, **`s2_tps = 334,748 tok/s`** (`358k–364k tok/s` sustained during training, `+36%` over `s=1`), `PASS`.

---

## 2. Master Comparison (`W136 K1` -> `W138 M1 / M2 / M3_C`)

All runs on `8L × d_real = 768`, `mlp = 1536r (qt3_all_int8)`, `No-WY`, `SSSL W=256`, `2:1` Local GQA, `tau_full = 0.96`, `4H (0,1,2,3) CPLM + Walsh-128 + Purity`, `ANVIL2`, `cd = 0.65 linear`, `Tail EMA @ 70%`, `sparse_min_mult = 0.30`, `sparse_per_hit_wd = 0.001`, `13.3M` case-canon `20.43 GB` iso-HBM sparse tables, exact **`0.2249–0.2251` Strat-HT EF**, `0` NaN skips, `0.00` mnat temp bleed (`T_opt = 1.00`):

| Run | Config Difference vs. `W136 K1` | Exact Strat-HT (`MF/tok`) | Tokens (`EF`) | Off10M `baseline` (Top-1, `Δ` vs `K1`) | Off10M `carry_kv` (Top-1, `Δ` vs `K1`) | Carry `Δ` | `vocab_only` | `CPLM` | `R_PR` | Train Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W136 K1` (`BASE`) | Split `2×384`, `60×` gate LR, `s=1` | `234.98` | `958M` (`0.2251`) | `3.392365` (`37.90%`, `0.00m`) | `3.356238` (`38.31%`, `0.00m`) | `-36.13m` | `3.6108` | `+213.7m` | `31.86` | `66.4m` |
| **`W138 M1`** | **`128`-Lane `Engram-L2` `(256,128,128,256)` + `1×` Gate LR** | `234.98` | `958M` (`0.2251`) | **`3.380806`** (**`38.12%`**, **`-11.56m`**) | **`3.354848`** (**`38.46%`**, **`-1.39m`**) | `-25.96m` | **`3.5909`** (`-19.9m`) | `+210.4m` | `30.21` | `69.8m` |
| `W138 M2` | `Quadrature TST` (`tau=0.35`, `CPLM [0.35,0.50]`) + `1×` Gate LR | `196.79` | `1,143M` (`0.2249`) | `3.411799` (`37.72%`, `+19.43m`) | `3.377457` (`38.12%`, `+21.22m`) | `-34.34m` | `3.6131` (`+2.3m`) | `+197.4m` | `24.98` | `71.2m` |
| `W138 M3_C` | `Quadrature TST` (`tau=0.25`, `CPLM [0.25,0.40]`) + `1×` Gate LR | `207.70` | `1,083M` (`0.2249`) | `3.401762` (`37.82%`, `+9.40m`) | `3.364958` (`38.23%`, `+8.72m`) | **`-36.80m`** | `3.6055` (**`-5.3m`**) | `+201.6m` | **`23.95`** | `68.8m` |

- **New All-Time `<= 0.225 EF` Records (`Arm M1` — `128`-Lane `Engram-L2` + `1×` Gate LR):**
  - **Official `10.49M` `baseline`:** **`3.380806`** (`PPL = 29.39`, **`Top1 = 38.12%`**, **`-11.56m`** vs `W136 K1`, `-246.2m` since Wave 127 `C2` `3.6270`!) at **`0` extra dense FLOPs** and **exact `20.43 GB` iso-HBM (`23.05 GiB` Peak HBM)**!
  - **Official `10.49M` `carry_kv`:** **`3.354848`** (`PPL = 28.64`, **`Top1 = 38.46%`**, **`-1.39m`** vs `W136 K1`).
  - **Projected `8×H100` `85M`-Row Score** (`W134 I3/I1` exact slope: `-20.11m` `baseline` / `-25.20m` `carry_kv` at `0` dense FLOPs):
    - **`baseline`:** `3.3808 - 0.0201 =` **`3.3607`** (`80.7m` from `< 3.280` — first `< 3.37` projection!).
    - **`carry_kv`:** `3.3548 - 0.0252 =` **`3.3296`** (`49.6m` from `< 3.280` — first `< 3.33` projection!).

---

## 3. 5-Bucket Target-Rank CE & Per-Order Gate Autopsy (`Rep64K`)

| Run | `Rep64K` | `Top5−Top1` | `R1` (`CE`) | `R2–5` (`CE`) | `R6–50` (`CE`) | `R51–1000` (`CE`) | `>1000` (`CE`) | `in_lam` (`bi/tri/4g/sk`) | `g_tok` (`bi / tri / 4g / sk`) | `sp_rms` (`bi/tri/4g/sk`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W136 K1` | `3.3971` | `22.13%` | `0.2667` | `0.5606` | `1.0510` | `1.1107` | `0.4081` | `7.65 / 7.87 / — / —` | `1.79±.11 / 1.62±.50 / — / —` | `.053 / .057 / — / —` |
| **`W138 M1`** | **`3.3805`** | `22.13%` | **`0.2648`** | `0.5617` | **`1.0441`** (**`-7.0m`**) | **`1.0970`** (**`-13.7m`**) | `0.4128` | **`14.8 / 13.4 / 39.2 / 33.2`** | **`1.12±.25 / 1.21±.44 / 0.44±.36 / 0.54±.33`** | `.059 / .066 / .060 / .044` |
| `W138 M2` | `3.4157` | `22.04%` | `0.2662` | **`0.5589`** | `1.0540` | `1.1193` | `0.4173` | `15.7 / 15.4 / — / —` | `1.04±.27 / 1.21±.44 / — / —` | `.061 / .059 / — / —` |
| `W138 M3_C` | `3.4039` | `22.11%` | `0.2658` | `0.5621` | `1.0495` | `1.1212` | **`0.4053`** | `16.6 / 12.6 / — / —` | `0.85±.24 / 1.16±.36 / — / —` | `.056 / .056 / — / —` |

---

## 4. Key Scientific Takeaways & Wave 139 Direction

1. **PROMOTE `Arm M1` (`128`-Lane `Engram-L2` 4-Order + `1×` Gate LR) as New Flagship Base (`3.3808 / 3.3548`):**
   - Directly smashed our `#1` target (`Ranks 6–1000`) by **`-20.7` mnats** (`R6–50: -7.0m`, `R51–1000: -13.7m`) and cut `vocab_only_ce` by **`-19.9` mnats** (`3.6108 -> 3.5909`) at `0` extra FLOPs and `23.05 GiB` HBM.
   - Routing `sparse_gate.{weight,bias}` and `engram_l2_gate.{weight,bias}` to `1×` base `adam_lr = 4.5e-4` completely eliminated `1.80` gate pinning across ALL 3 arms (`g_bi = 1.12 ± 0.25`, `g_tri = 1.21 ± 0.44`), and contextualized `h_L2` gating cleanly learned sparse suppression (`g_4g = 0.44 ± 0.36`, `g_skip = 0.54 ± 0.33`) paired with high signal amplification (`in_lam = 39.2 / 33.2`).
   - **Follow-up Hypothesis on `M1` `carry_kv` (`-25.96m` vs. `-36.13m` on `K1`):** Zero code bug in `wave137_eval_and_autopsy.py`; `M1`'s `L2` injection (`x = x + sp_l2`, un-normalized, with `in_lam_4g/skip = 39.2 / 33.2`) partially substitutes for early-chunk context while increasing post-`L1` residual scale. Testing **normalized/RMS-bounded `L2` Engram injection** OR **deeper/multi-layer Engram (`L2 + L4`)** + **un-confounding pure `1×` gate LR vs. `Engram-L2`** is high-leverage for Wave 139.
2. **RETIRE Quadrature `TST` (`s = 2 → s = 1`) at `~1B`-Token `13.3M`-Row Regime (`M2: +19.43m`, `M3_C: +9.40m`):**
   - Although `M3_C` (`tau_tst = 0.25`) beat `W136 K1`'s `vocab_only_ce` by **`-5.3m`** (`3.6055` vs `3.6108`) and tightened `R_PR` to `23.95`, the monotone `tau_tst` sweep (`0.35 -> 3.4118`, `0.25 -> 3.4018`, `0.00 -> 3.3924`) proves that `s = 2` imposes two structural costs at `13.3M` rows: (a) decoupled `CPLM` still loses `12–16m` (`+197.4m / +201.6m` vs `+213.7m`), and (b) degree-8 attention sharpness `gam` reaches only `42–63` (vs `119–125` in pure `s = 1`), losing `-10m` per `+0.10` of `tau_tst`.

---

## 5. Artifacts Harvested
- Diagnostics: [w138_m1_engram_l2_4order.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w138_m1_engram_l2_4order.json), [w138_m2_quad_tst_decoupled_cplm.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w138_m2_quad_tst_decoupled_cplm.json), [w138_m3c_quad_tst_tau25.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w138_m3c_quad_tst_tau25.json), [w138_arms_summary.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w138_arms_summary.json), [w138_preflight_summary.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w138_preflight_summary.json), [w138_arms.log](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w138_arms.log).
- Dashboard telemetry synced to `.cache/live_logs/*w138*` and `.cache/model_cards/*w138*`.
- Plan & Code: [EXPERIMENT_PLAN_157.md](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_157.md), [wave138_quad_tst_and_decoupled_cplm.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave138_quad_tst_and_decoupled_cplm.py), [run_wave138_engram_and_quad_tst.py](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave138_engram_and_quad_tst.py), [test_wave138_quad_tst_and_decoupled_cplm.py](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave138_quad_tst_and_decoupled_cplm.py).
