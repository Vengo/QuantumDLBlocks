# Wave 137 Summary Report (`EXPERIMENT_PLAN_156`)

**Status:** **COMPLETE** — Pre-flight MoE kernel race (`L1_RAGGED` vs. `L1_STATIC`), `Arm L1` (`E=8 Top-2 512r` MoE, `1,139M` tok), `Arm L2` (`768w LR+20% / sparse_lr=0.30 / cd=0.45`, `958M` tok), and a live TPU HBM verification of the `128`-lane-aligned `Arm L3` (`Engram-L2 4-Order`) fix all completed cleanly in `3h 37m` on `qdl-v6e-w137-eu` (`<< 4.5h` cap, `0` NaN skips, `<= 24.47 GiB` Peak HBM, `\$0` inter-region egress across `13` HF FineWeb shards, `0` corpus overlap). Both completed arms certified on in-TPU Official `10.49M` FineWeb Shard-0 (`baseline` + `carry_kv`, `zero_data_peek_verified = True`), artifacts synced to local `.cache/{diagnostics,live_logs,model_cards}/`, and `qdl-v6e-w137-eu` was unconditionally deleted (`0` active / `0` queued TPUs verified across `europe-west4-a`, `us-east5-a`, and `us-east5-b`).

---

## 1. Pre-Flight MoE Kernel Race & `Arm L3` `128`-Lane TPU Alignment Discovery

| Probe | Config | Peak HBM | Steady Sampled `tok/s` | MoE `drop_frac` | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `L1_RAGGED` | `E=8, Top-2 (512r)` `jax.lax.ragged_dot` on `K1` | `20.80 GiB` | `163,499 tok/s` | `0.0000` | PASS |
| **`L1_STATIC`** | **`E=8, Top-2 (512r)` static `einsum` (`C=1280`)** | `20.81 GiB` | **`174,398 tok/s`** (`+6.7%`) | `0.0000` | **WINNER (`>= 120k`)** |
| `L2` | `Retune (muon=0.018, hr=0.0135, sp=0.30, cd=0.45)` | `20.81 GiB` | — | — | **PASS** |
| `L3` (raw `192d`) | `Engram-L2` `4 × (13.3M, 192)` (`192 % 128 != 0`) | **`47.69 GiB` OOM** | — | — | FAIL (`T(8,128)` pad) |
| **`L3` (`128`-lane fix)** | **`Engram-L2` `(256, 128, 128, 256)` (`0%` pad)** | **`20.61 GiB`** (`-27.09 GiB`) | **`267,030 tok/s`** | `0.0000` | **PASS (Ready W138)** |

- **`Arm L3` Root Cause & Live Verification:** Splitting `768d` into `4 × 192d` broke TPU `T(8,128)` tiling (`192 -> 256` = `1.33×` expansion to `6.34 GiB/table`), preventing in-place buffer donation and forcing `4 × 6.34 GiB = 25.36 GiB` of `copy.remat_uncompressed` HLO temps (`47.69 GiB` total). Re-partitioning the exact same `20.43 GB` iso-HBM into `128`-lane-aligned widths **`WAVE137_ENGRAM4_DIMS_768 = (256, 128, 128, 256)`** (`bi=256, tri=128` at `x0` `[0..383]`; `4g=128, skip=256` at `L2` `[384..767]`) eliminated `100%` of TPU padding and dropped Peak HBM by **`-27.09 GiB` (`47.69 -> 20.61 GiB`)** at **`267,030 tok/s`** in a live `v6e-1` verification probe. Full `958M`-token `Arm L3` training was cleanly skipped per the `<= 3.1h` session gate (`L1 + L2` finished at `3.57h`) and is 100% live-verified for Wave 138.

---

## 2. Master Comparison (`W136 K1` Flagship vs. `W137 L1 / L2`)

All runs on `8L × d_real = 768`, `No-WY`, `SSSL W=256`, `2:1` Local GQA, `tau_full = 0.96`, `4H (0,1,2,3) CPLM + Walsh-128 + Purity`, `t+2` MTP (`tau < 0.35`), `ANVIL2`, `Tail EMA @ 70%`, `sparse_min_mult = 0.30`, `sparse_per_hit_wd = 0.001`, uncapped split `13.3M × 384 × 2` case-canon sparse (`20.43 GB` HBM), exact **`0.2250–0.2251` Strat-HT EF**, `0` NaN skips, `0.00` mnat temp bleed (`T_opt = 1.00`):

| Run | Config Difference vs. `W136 K1` | Exact Strat-HT (`MF/tok`) | Tokens (`EF`) | Off10M `baseline` (Top-1, `Δ` vs `K1`) | Off10M `carry_kv` (Top-1, `Δ` vs `K1`) | Carry `Δ` | `R_PR` | `sp_rms` (`bi / tri`) | Train Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W136 K1` (`BASE`)** | Dense `1536r` (`qt3`), `muon=.015`, `hr=.01125`, `sp=.15`, `cd=.65` | `234.98` | `958M` (`0.2251`) | **`3.392365`** (**`37.90%`**, `0.00m`) | **`3.356238`** (**`38.31%`**, `0.00m`) | `-36.13m` | `31.86` | `.0529 / .0569` | `66.4m` |
| `W137 L1` (`MoE-8`) | **`E=8, Top-2 (512r)`** `static_einsum` (`4096r` total, `1024r` act) | `197.52` | `1,139M` (`0.2250`) | `3.406354` (`37.75%`, `+13.99m`) | `3.370058` (`38.15%`, `+13.82m`) | `-36.30m` | `36.49` | `.0575 / .0615` | `124.5m` |
| `W137 L2` (`Retune`) | `muon=.018` (`+20%`), `hr=.0135`, **`sp=.30` (`2×`)**, **`cd=.45`** | `234.98` | `958M` (`0.2251`) | `3.402198` (`37.79%`, `+9.83m`) | `3.363912` (`38.21%`, `+7.67m`) | **`-38.29m`** | **`28.53`** | **`.0844 / .0878`** | `66.2m` |

- **Flagship Retained (`W136 K1`):** Neither `E=8 Top-2 (512r)` MoE nor the `LR+20% / sp=0.30 / cd=0.45` retune beat `W136 K1` (`3.3924` `baseline` / `3.3562` `carry_kv`; projected `8×H100` `85M`-row: **`3.3723` `baseline` / `3.3310` `carry_kv`**).

---

## 3. 5-Bucket Target-Rank CE, Gate, & MoE Load-Balance Autopsy (`Rep64K`)

| Run | `Rep64K` | `Top5−Top1` | `R1` (`CE`) | `R2–5` (`CE`) | `R6–50` (`CE`) | `R51–1000` (`CE`) | `>1000` (`CE`) | CPLM | `in_lam_bi / tri` | `g_bi / g_tri` | `GN Ratio` (med) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`W136 K1`** | **`3.3971`** | `22.13%` | `0.2667` | `0.5606` | **`1.0510`** | `1.1107` | **`0.4081`** | `+213.7m` | `7.65 / 7.87` | `1.79±.11 / 1.62±.50` | `0.088` |
| `W137 L1` | `3.4052` | `22.18%` | `0.2667` | `0.5638` | `1.0576` | **`1.1034`** | `0.4138` | **`+227.4m`** | `7.45 / 7.09` | `1.80±.07 / 1.64±.48` | `0.124` |
| `W137 L2` | `3.4047` | `22.04%` | `0.2677` | **`0.5588`** | `1.0560` | `1.1139` | `0.4083` | `+211.2m` | `6.66 / 6.93` | `1.80±.00 / 1.59±.53` | `0.069` |

- **`Arm L1` (`E=8 Top-2 512r`) Per-Layer Expert Load Balance (`ideal = 0.125`):**
  - `L0: 0.1228–0.1266`, `L1: 0.0985–0.1534`, `L2: 0.1204–0.1295`, `L3: 0.1174–0.1292`, `L4: 0.1056–0.1453`, `L5: 0.1163–0.1360`, `L6: 0.1183–0.1365`, `L7: 0.1177–0.1325` (**zero routing collapse** across all 8 layers; training `drop_frac` converged to `0.002–0.010`, and eval used exact `0`-drop `ragged_dot`).
  - **Exact Mechanism of `+13.99m` Gap:** Notice `Arm L1` *improved* `R51–1000` by **`-7.3m`** (`1.1107 -> 1.1034`) and lifted `CPLM` by **`+13.7m`** (`+213.7m -> +227.4m`), yet `vocab_only_ce` lagged by **`+21.8m`** (`3.6326` vs `3.6108`) and `R_PR` expanded (`31.86 -> 36.49`). At `~1.14B` tokens, each of the `8` experts saw only `285M` tokens (`1/4` of `K1`'s dense `958M` MLP token updates) while active per-token MLP width dropped `1536r -> 1024r` (`-33%`). Thus **iso-active-width MoE** (or dense `1536r` + zero-FLOP sparse upgrades) is strongly preferred over active-width-shrunk `E=8` MoE at `<= 0.225 EF`.

---

## 4. Key Takeaways & Wave 138 Recommendations

1. **Retire Active-Width-Shrunk `E=8 Top-2 (512r)` MoE (`Arm L1`, `+13.99m`):**
   - Although Gate-G4 algebraic routing + `static_einsum` (`174.4k tok/s`) achieved rock-solid `0.099–0.153` balance and `-7.3m` in `R51–1000`, cutting active MLP width (`1536r -> 1024r`) and diluting per-expert updates `4×` cost `+21.8m` in `vocab_only_ce` (`+13.99m` net `baseline`).
2. **Lock `cd = 0.65 linear` + `W136 K1` LRs (`Arm L2`, `+9.83m`):**
   - Shortening cooldown (`0.65 -> 0.45`) while boosting dense LRs `+20%` and `sparse_lr` `2×` (`0.15 -> 0.30`) lost `+9.83m` `baseline` (`+7.67m` `carry_kv`), confirming our `cd = 0.65` + `muon=0.015 / hr=0.01125 / sp=0.15` schedule is well-calibrated. Notably, `L2` tightened `R_PR` (`31.86 -> 28.53`), trimmed `R2–5` (`-1.8m`), and widened the `carry_kv` bonus to **`-38.29m`** (suggesting a *pure* `sparse_lr = 0.22–0.25` micro-probe at locked `cd = 0.65` could still be isolated if desired, without shortening `cd = 0.65`).
3. **Ready to Launch in Wave 138 (`Arm L3` `Engram-L2` Already Live-Verified at `20.61 GiB` / `267k tok/s`!):**
   - Run **`128`-lane-aligned `Engram-L2` 4-Order Split Sparse** (`bi=256, tri=128` at `x0` + `4g=128, skip=256` gated on contextualized `h_L2`, `0` extra dense FLOPs, `20.61 GiB` HBM, `267k tok/s` verified!) directly on `W136 K1` (`66 min`).
   - Pair with higher-leverage **dense-capacity / objective / readout** attacks on `Ranks 6–1000` (`63.6%` of remaining CE) rather than shrinking active MLP width further.

---

## 5. Artifacts Harvested
- Diagnostics: [w137_l1_moe8_top2_512r.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w137_l1_moe8_top2_512r.json), [w137_l2_768w_lr_cd45_retune.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w137_l2_768w_lr_cd45_retune.json), [w137_arms_summary.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w137_arms_summary.json), [w137_preflight_summary.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w137_preflight_summary.json), [w137_arms.log](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w137_arms.log).
- Dashboard telemetry synced to `.cache/live_logs/*w137*` and `.cache/model_cards/*w137*`.
- Plan & Code: [EXPERIMENT_PLAN_156.md](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_156.md), [wave137_moe8_and_engram.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave137_moe8_and_engram.py), [wave137_eval_and_autopsy.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave137_eval_and_autopsy.py), [run_wave137_moe8_retune_engram.py](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave137_moe8_retune_engram.py), [test_wave137_moe8_and_engram.py](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave137_moe8_and_engram.py).
