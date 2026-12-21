# Wave 133 Overnight Autonomous Report (`EXPERIMENT_PLAN_152`)

**Status:** **COMPLETE** — All 3 arms (`H1`, `H2`, `H3`) ran autonomously, certified on in-TPU Official `10.49M` FineWeb Shard-0 (`baseline` + `carry_kv`, `zero_data_peek_verified = True`), synced to local `.cache/diagnostics/`, `.cache/live_logs/`, and `.cache/model_cards/`, and **`qdl-v6e-w133-eu` was unconditionally deleted** (`0` active / `0` queued TPUs verified across `europe-west4-a`, `us-east5-a`, and `us-east5-b`).

- **Total `v6e-1` Session Wall-Clock:** `3h 18m` (`<= 4.0h` hard cap, `$0` inter-region egress — all `9` FineWeb shards + `val_0` pulled from HuggingFace `kjj0/fineweb10B-gpt2`).
- **Pre-Flight HBM Guardrail (`<= 29.0 GiB`):** Both **`H1 (3H + Walsh + Purity)`** and **`H2 (Ket-Flow S=0)`** passed at **`20.65 GiB`** (`8.35 GiB` headroom, zero `3H -> 2H` fallback needed; `27.87 GiB` peak during `T=2048` full-vocab phase; **`0` NaN skips** across all `68,995` total training steps).

---

## 1. Executive Headline — New All-Time `<= 0.225` EF Records

**Winner: Wave 133 `Arm H3` (`BranchB_LeanMLP1536_on_H1(3H)`, `8L × 768`, `mlp = 1536r`, `3H (1,2,3) + Walsh-128 + Purity`, `783M` tokens @ exact `0.2250` Strat-HT EF):**

- **Official `10.49M` `baseline`:** **`3.413253`** (`PPL = 30.36`, `Top-1 = 37.72%`) — **`-8.66` mnats** vs `W132 G2`, **`-4.93` mnats** vs `H1`, **`-76.50` mnats** vs `W131 F2`, and **`-213.7` mnats** since `W127 C2` (`3.6270`)!
- **Official `10.49M` `carry_kv`:** **`3.385069`** (`PPL = 29.52`, **`Top-1 = 38.07%`**) — **`-13.40` mnats** vs `W132 G2`, **`-6.29` mnats** vs `H1`, and **`-67.54` mnats** vs `W131 F2`!
- **Remaining Distance to `< 3.280` Speedrun Target (`<= 0.225` EF):** `133.3` mnats (`baseline`) / `105.1` mnats (`carry_kv`).

---

## 2. Master Progression Table (`W131 F2` -> `W132 G1/G2` -> `W133 H1/H2/H3`)

All runs certified on Official `10,485,760`-token FineWeb Shard-0 (`fineweb_val_000000.bin`, `training_shards_read == 0`), `No-WY`, `ANVIL2` twin-rail real-Muon, `x0_only + wd=0.001` case-canonicalized (`10,795` tok) BF16 sign-trick sparse table, `cd = 0.65 linear`, `Tail EMA @ 70%`, `0` NaN skips, and `0.00` mnat temperature calibration bleed (`T_opt = 1.00`):

| Run | Trunk (`L × d_real`, `MLP`, Active Dense) | Tokens (`Strat-HT EF`) | Off10M `baseline` (Top-1, Δ vs `G2`) | Off10M `carry_kv` (Top-1, Δ vs `G2`) | `R_PR` | `sp_rms` | `nz_frac` | Train Wall (`v6e-1`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W131 F2` | `10L×1024`, `3072r` (`10M×1024`, `1H CPLM`, `tau=0.70`) | `330M` (`0.2207`) | `3.489755` (`36.87%`, `+67.8m`) | `3.452606` (`37.26%`, `+54.1m`) | `30.77` | `0.04420` | `0.816` | `39.7m` |
| `W132 G1` | `10L×768`, `2304r` (`13.3M×768`, `2H CPLM`, `tau=0.85`) | `525M` (`0.2166`) | `3.439461` (`37.45%`, `+17.5m`) | `3.410687` (`37.79%`, `+12.2m`) | `27.63` | `0.05065` | `0.831` | `49.9m` |
| `W132 G2` (`W132_BASE`) | `8L×768`, `2304r` (`80.3M` dense, `2H CPLM`) | `630M` (`0.2149`) | `3.421916` (`37.60%`, `0.0m`) | `3.398467` (`37.92%`, `0.0m`) | `23.45` | `0.05448` | `0.817` | `52.2m` |
| **`W133 H1`** | `8L×768`, `2304r` (`80.3M`, **`3H+Walsh+Purity`**) | `654M` (`0.2250`) | **`3.418182`** (`37.65%`, **`-3.73m`**) | **`3.391361`** (`37.98%`, **`-7.11m`**) | **`22.03`** | `0.05465` | `0.808` | `55.3m` |
| `W133 H2` | `8L×768`, `2304r` (`80.3M`, `2H`, `Ket-Flow S=0`, no MTP) | `666M` (`0.2250`) | `3.424829` (`37.55%`, `+2.91m`) | `3.395334` (`37.89%`, `-3.13m`) | `25.49` | `0.05513` | `0.818` | `53.9m` |
| **`W133 H3`** *(Auto Branch B)* | `8L×768`, **`1536r`** (`70.9M`, **`3H+Walsh+Purity`**) | **`783M`** (`0.2250`) | **`3.413253`** (`37.72%`, **`-8.66m`**) | **`3.385069`** (**`38.07%`**, **`-13.40m`**) | `24.38` | **`0.05844`** | `0.797` | `62.6m` |

---

## 3. 5-Bucket Target-Rank CE & Calibration Autopsy (`Rep64K`)

| Run | `Rep64K` CE | `Top5 − Top1` | `R1` (`frac` / `CE`) | `R2–5` (`frac` / `CE`) | `R6–50` (`frac` / `CE`) | `R51–1000` (`frac` / `CE`) | `>1000` (`frac` / `CE`) | CPLM Gain | `gn_es/bb` Med (Max) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W131 F2` | `3.4934` | `22.33%` | `36.51%` / `0.2686` | `22.33%` / `0.5736` | `22.42%` / `1.0656` | `14.85%` / `1.1377` | `3.89%` / `0.4479` | `+154.5m` | `0.048×` (`0.057×`) |
| `W132 G1` | `3.4475` | `21.93%` | `37.27%` / `0.2685` | `21.93%` / `0.5579` | `22.39%` / `1.0651` | `14.65%` / `1.1240` | `3.75%` / `0.4319` | `+218.3m` | `0.048×` (`0.057×`) |
| `W132 G2` | `3.4293` | `21.93%` | `37.55%` / `0.2697` | `21.93%` / `0.5583` | `22.36%` / `1.0638` | `14.47%` / `1.1118` | `3.69%` / `0.4258` | `+206.3m` | `0.048×` (`0.057×`) |
| **`W133 H1`** | `3.4186` | `22.12%` | `37.46%` / `0.2677` | `22.12%` / `0.5620` | `22.21%` / `1.0534` | `14.54%` / `1.1147` | `3.66%` / `0.4209` | `+204.5m` | `0.048×` (`0.057×`) |
| `W133 H2` | `3.4298` | `22.09%` | `37.40%` / `0.2675` | `22.09%` / `0.5618` | `22.22%` / `1.0556` | `14.60%` / `1.1185` | `3.70%` / `0.4263` | `+206.9m` | `0.052×` (`0.063×`) |
| **`W133 H3`** | **`3.4136`** | **`22.26%`** | `37.45%` / `0.2666` | `22.26%` / `0.5657` | `22.18%` / `1.0547` | **`14.48%` / `1.1091`** | **`3.63%` / `0.4174`** | `+203.4m` | `0.051×` (`0.062×`) |

### Wave 133 Specific Head & Flow Telemetry

| Arm | `mean_g_1` | `mean_g_2` | `mean_g_3` | `mean_g_wh` | `mean_g_tot` (`max`) | `mean_kappa_tok` | `learned_rho` | `copy_hit_save` | `wh_hit_save` | `Ket-Flow cos_v` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H1` (`2304r`, `654M`)** | `0.0233` | `0.0499` | **`0.0591`** | `0.0231` | `0.1554` (`0.9955`) | `0.3104` | `0.3383` | `+0.4786` | `+0.1070` | `n/a` |
| `H2` (`2304r`, `666M`) | `0.1073` | `0.0338` | `0.0000` | `0.0000` | `0.1411` (`0.9938`) | `1.0000` | `0.0000` | `+0.4752` | `0.0000` | `0.574 -> 0.633` |
| **`H3` (`1536r`, `783M`)** | `0.0257` | **`0.0745`** | `0.0352` | `0.0220` | `0.1574` (`0.9953`) | `0.3104` | `0.3386` | `+0.4762` | `+0.1055` | `n/a` |

---

## 4. Hypothesis Verdicts & Key Takeaways

1. **Wave 132 Depth-vs-Tokens (`G2` over `G1`): STRONG WIN (`-17.5m` `baseline` / `-12.2m` `carry_kv`).**
   - Dropping depth `10L -> 8L` inside `0.225` nominal EF bought `+105M` more tokens (`525M -> 630M`), lowered `R_PR: 27.63 -> 23.45`, and lifted sparse table RMS `0.05065 -> 0.05448`.
2. **Arm H1 (`3H (1,2,3) + Dedicated 128-D Walsh Exact-ID Head + Walsh Token Purity`): PROMOTE (`-3.73m` `baseline` / `-7.11m` `carry_kv` vs `G2`).**
   - Full `3H + Walsh + Purity` fit effortlessly inside `20.65 GiB` pre-flight / `27.87 GiB` peak HBM with `0` NaN skips and exact `< 1e-5` cross-chunk carry parity (zero new carry arrays).
   - Every head actively specialized: on `H1`, `shift=3` (`g_3 = 0.0591`) carried the largest gate mass (`2.5×` `shift=1`), the frozen `128`-D Walsh head settled cleanly at `g_wh = 0.0231` (`+0.107` nats/hit savings), and Walsh token-level purity learned `rho = 0.338` (`kappa_tok = 0.310`), cutting `R_PR` to `22.03` and delivering `-7.11m` on continuous `carry_kv` where multi-token exact phrase hits compound across chunks!
   - *Honest EF caveat:* `H1` used exact `0.2250` Strat-HT EF (`654M` tok) vs `W132 G2`'s `0.2149` Strat-HT EF (`630M` tok, `+24M` tok ≈ `~2–3m`), so `H1`'s pure iso-EF architectural gain is `~1–2m` on `baseline` and `~4–5m` on `carry_kv` — clearly positive and worth keeping, especially for `carry_kv` and multi-token exact copying.
3. **Arm H2 (`Aux Ket-Flow S=0` replacing `t+2` MTP): RETIRE (`+2.91m` `baseline` vs `G2`, `+6.65m` vs `H1`).**
   - Although `Ket-Flow S=0` converged stably (`kf_cos` reached `0.633`, `0` NaNs, `0` eval FLOPs, `-3.13m` on `carry_kv` vs `G2`), disabling `t+2` MTP cost `+2.91m` on Official `10.49M` `baseline` despite `+36M` extra tokens (`666M` vs `630M`) and expanded `R_PR` (`23.45 -> 25.49`). Keep `t+2` MTP (`0.20` weight through `tau < 0.35`) locked.
4. **Arm H3 (`Branch B: Lean-MLP 1536r on H1`, `783M` tok @ exact `0.2250` EF): DECISIVE WIN (`-4.93m` vs `H1`, `-8.66m` vs `G2`, `-13.40m` `carry_kv` vs `G2`)!**
   - This is the single clearest signal of the entire Wave 131–133 sequence: **we have NOT yet hit the bottom of the dense-FLOPs -> tokens + sparse-updates Pareto curve at `0.225` EF!**
   - Look at the strict monotonic progression inside `<= 0.225` EF:
     - `10L × 1024, mlp=3072r` (`686 MF/tok`, `330M` tok): `3.4898`
     - `10L × 768, mlp=2304r` (`413 MF/tok`, `525M` tok): `3.4395` (`-50.3m`)
     - `8L × 768, mlp=2304r` (`344 MF/tok`, `654M` tok): `3.4182` (`-21.3m`)
     - `8L × 768, mlp=1536r` (`287 MF/tok`, `783M` tok): **`3.4133`** (`-4.9m`, **`3.3851` `carry_kv`**)
   - Cutting MLP width `2304r -> 1536r` traded `9.4M` dense params for `+129M` extra tokens (`+19.7%`), pushing `sp_rms` from `0.05465 -> 0.05844` and directly compressing the `Rank 51–1000` (`1.1147 -> 1.1091`) and `>1000` (`0.4209 -> 0.4174`) tails!

---

## 5. Recommended Wave 134 Next Steps (Closing the `133m` Gap to `< 3.280` @ `<= 0.225` EF)

1. **Find the True Dense-vs-Tokens Optimum Inside `0.225` Strat-HT EF (Paired Frontier Probe):**
   - Test **`6L × 768, mlp=1536r`** (`~242 MF/tok`, **`~930M` tok** @ `0.225` EF, `10` FineWeb shards) and/or **`8L × 512, mlp=1536r`** (`~185 MF/tok`, **`~1.21B` tok** @ `0.225` EF, freeing `~7 GB` HBM to expand the sparse table from `13.3M × 768` -> **`20M × 512`** `+50%` more rows!).
   - Note: Pushing past `900M` tokens requires caching shards `10–13` (`fineweb_train_000010.bin`..`000013.bin`) from HF (`$0` egress) to maintain strict `0` corpus overlap.
2. **Raise Late-Cooldown Sparse Update Rate (`nz_frac` fell to `0.797` on `H3`):**
   - On `H3`, `sparse_min_mult = 0.0` let `nz_frac` drop to `0.797` during the final `15%` cooldown; raising `sparse_min_mult = 0.25–0.35` (keeping `cd = 0.65 linear` on dense weights!) keeps BF16 rare-trigram updates alive through `tau = 1.0`.
3. **Hold Stratified-HT (`K = 4,096`) to `tau = 0.90–0.92` & Reinvest Readout FLOPs:**
   - Every `5%` delay in switching from `K = 4,096` to full `50,304` vocab saves `~9.9 MF/tok` (`~3.4%` of `H3`'s total FLOPs/tok -> `+27M` free tokens AND faster `v6e-1` wall-clock since `samp=0` runs at `147k tok/s` vs `264k tok/s`!).
4. **Scale Sparse Table Density Toward `8×H100` (`65B` Sharded Table Regime):**
   - Our single-TPU `v6e-1` caps the sparse table at `13.3M × 768` (`20.4 GB`), `6.4×` fewer rows than the `84.6M × 768` (`65B`) sharded table used in the `39.9s` `8×H100` `modded-nanogpt` record. Estimating the exact `rows -> Val CE` power law on `v6e-1` (`4M` vs `8M` vs `13.3M` vs `20M × 512`) will quantify how much of the remaining `133m` gap closes purely from sharded sparse rows on `8×H100`!

---

## 6. Artifact & Teardown Audit
- **Diagnostic JSONs:** [w133_h1_walsh_cplm.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w133_h1_walsh_cplm.json), [w133_h2_ketflow_mtp.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w133_h2_ketflow_mtp.json), [w133_h3_auto_branch.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w133_h3_auto_branch.json), [w133_arms_summary.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w133_arms_summary.json), [w133_preflight_summary.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w133_preflight_summary.json).
- **Dashboard Synced:** `.cache/live_logs/*w133*` & `.cache/model_cards/*w133*` (all 3 arms).
- **Code & Plan:** [EXPERIMENT_PLAN_152.md](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_152.md), [wave133_walsh_cplm_and_ketflow.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave133_walsh_cplm_and_ketflow.py), [wave133_eval_and_autopsy.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave133_eval_and_autopsy.py), [run_wave133_walsh_ketflow.py](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave133_walsh_ketflow.py), [test_wave133_walsh_ketflow.py](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave133_walsh_ketflow.py).
- **GCP TPU Teardown:** `qdl-v6e-w133-eu` (`europe-west4-a`) deleted unconditionally (`0` active / `0` queued resources across `europe-west4-a`, `us-east5-a`, `us-east5-b`).
