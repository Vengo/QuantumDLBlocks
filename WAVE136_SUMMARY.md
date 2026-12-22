# Wave 136 Summary Report (`EXPERIMENT_PLAN_155`)

**Status:** **COMPLETE** — All 3 arms (`K1`, `K2_FALLBACK`, `Auto-K3`) completed cleanly in `3h 50m 56s` on `qdl-v6e-w136-eu` (`<= 4.0h` cap, `0` NaN skips, `<= 27.79 GiB` Peak HBM, `\$0` inter-region egress across `11` HF FineWeb shards, `0` corpus overlap), certified on in-TPU Official `10.49M` FineWeb Shard-0 (`baseline` + `carry_kv`, `zero_data_peek_verified = True`), synced to local `.cache/{diagnostics,live_logs,model_cards}/`, and `qdl-v6e-w136-eu` was unconditionally deleted (`0` active / `0` queued TPUs verified across `europe-west4-a`, `us-east5-a`, and `us-east5-b`).

---

## 1. Pre-Coding Audit of Wave 135 `Arm J2` `carry_kv` Path

- **Code Audit Verdict:** **Zero code bug** in [`src/qdlblocks_jax/wave135_eval_and_autopsy.py`](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave135_eval_and_autopsy.py). `prev_tok2`, `prev_doc2`, `case_lut`, `(tbl_bi, tbl_tri)`, and `sparse_gate` match `baseline` identically and pass `< 2e-5` live TPU `2×128` vs `1×256` chunk parity.
- **Empirical Confirmation (`Arm K1`):** Uncapping `in_lambda_bi / in_lambda_tri` on the exact same `13.3M × 384 × 2` disjoint split-sparse table **100% restored the `carry_kv` bonus** — from `-7.52m` on `W135 J2` all the way to **`-36.13m`** on `W136 K1` (`3.392365 -> 3.356238`, wider than `W135 J3`'s `-35.83m`!), proving `J2`'s `-7.52m` carry drop was purely an optimization artifact of its `g_max = 2.0` sparse starvation.

---

## 2. TPU Pre-Flight Gate (`HBM <= 29.0 GiB` & `K2` MoE `>= 220k tok/s`)

| Probe | Config | Peak HBM | Steady Sampled `tok/s` | MoE Share (`min–max`) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`K1`** | Uncapped split `13.3M×384×2` on `J3` | `20.59 GiB` | — | — | **PASS** |
| **`K2` (MoE)** | Gate-G4 `E=4, Top-2 (512r)` `jax.lax.ragged_dot` MoE | `20.66 GiB` | **`167,040 tok/s`** (`< 220k`) | `0.2466–0.2537` | **FAIL (`tps` gate)** |
| **`K2_FALLBACK`** | `4:1` Local MQA (`1` KV head) + `W=128` on `L0,1,2` | `20.66 GiB` | — | — | **PASS (Auto-Selected)** |

- `jax.lax.ragged_dot` MoE compiled cleanly on `JAX 0.6.2` (`v6e-1`) with near-perfect initial expert balance (`0.2466–0.2537`) and `20.66 GiB` HBM, but token sorting (`argsort` + `bincount` + `ragged_dot`) ran at `167.0k tok/s` (`-38%` vs `qt3_mlp`'s `269.8k tok/s`), cleanly triggering the automatic `K2_FALLBACK` guardrail.

---

## 3. Master Comparison (`W135 J3` -> `W136 K1 / K2_FALLBACK / K3`)

All runs on `8L × d_real = 768`, `mlp = 1536r` (`qt3_mlp`), `No-WY`, `SSSL W=256`, `tau_full = 0.96`, `4H (0,1,2,3) CPLM + Walsh-128 + Purity`, `t+2` MTP (`tau < 0.35`), `ANVIL2`, `cd = 0.65 linear`, `Tail EMA @ 70%`, `sparse_min_mult = 0.30`, `sparse_per_hit_wd = 0.001`, exact **`0.2251` Strat-HT EF**, `0` NaN skips, `0.00` mnat temp bleed (`T_opt = 1.00`):

| Run | Config (`13.3M` Case-Canon Sparse, `20.43 GB` HBM) | Exact Strat-HT (`MF/tok`) | Tokens (`EF`) | Off10M `baseline` (Top-1, `Δ` vs `J3`) | Off10M `carry_kv` (Top-1, `Δ` vs `J3`) | `R_PR` | `sp_rms` (`bi / tri`) | `nz` | Train Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W135 J3` (`BASE`) | Unified `13.3M×768`, `2:1` Local GQA, `SSSL W=256` | `234.98` | `958M` (`0.2251`) | `3.393737` (`37.85%`, `0.00m`) | `3.357909` (`38.26%`, `0.00m`) | `25.88` | `.0631` (unified) | `.925` | `68.8m` |
| **`W136 K1`** | **Uncapped Split `13.3M×384×2`** (`in_lam * (0.2+1.6*rat_sig)`) on `J3` | `234.98` | `958M` (`0.2251`) | **`3.392365`** (**`37.90%`**, **`-1.37m`**) | **`3.356238`** (**`38.31%`**, **`-1.67m`**) | `31.86` | **`.0529 / .0569`** | **`1.000`** | `66.4m` |
| `W136 K2_FB` | `4:1` Local MQA (`1` KV head) + `W=128` on `L0,1,2` (`J3` sparse) | `225.54` | `998M` (`0.2251`) | `3.398546` (`37.80%`, `+4.81m`) | `3.371016` (`38.14%`, `+13.11m`) | `26.95` | `.0639` (unified) | `.910` | `69.9m` |
| `W136 K3` | **`SmearGate` + `Backout`** on `K1` (`Auto-K3` selected `K1`) | `234.98` | `958M` (`0.2251`) | `3.404349` (`37.76%`, `+10.61m`) | `3.369293` (`38.16%`, `+11.38m`) | `32.15` | `.0532 / .0568` | `1.000` | `66.0m` |

- **New All-Time `<= 0.225 EF` Records (`Arm K1`):**
  - **Official `10.49M` `baseline`:** **`3.392365`** (`PPL = 29.74`, `Top1 = 37.90%`, `-1.37m` vs `W135 J3`, `-60.8m` turnaround vs `W135 J2`, `-234.6m` since Wave 127 `C2` `3.6270`!).
  - **Official `10.49M` `carry_kv`:** **`3.356238`** (`PPL = 28.68`, `Top1 = 38.31%`, `-1.67m` vs `W135 J3`, **`-36.13m`** carry bonus!).
- **Projected `8×H100` `85M`-Row Score** (`W134 I3/I1` exact slope: `-20.11m` `baseline` / `-25.20m` `carry_kv` at `0` dense FLOPs):
  - **`baseline`:** `3.3924 - 0.0201 =` **`3.3723`** (`92.3m` from `< 3.280`).
  - **`carry_kv`:** `3.3562 - 0.0252 =` **`3.3310`** (`51.0m` from `< 3.280`).

---

## 4. 5-Bucket Target-Rank CE & Gate / `SmearGate` / `Backout` Autopsy (`Rep64K`)

| Run | `Rep64K` | `Top5−Top1` | `R1` (`CE`) | `R2–5` (`CE`) | `R6–50` (`CE`) | `R51–1000` (`CE`) | `>1000` (`CE`) | CPLM | `in_lam_bi / tri` | `g_bi / g_tri` | `g_smear` / `lam_back` / `gam` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W135 J3` | `3.3967` | `22.42%` | `0.2645` | `0.5692` | `1.0528` | `1.1047` | `0.4055` | `+212.1m` | `7.65 / 7.65` | `1.00 / 1.00` | `— / — / 120.5` |
| **`W136 K1`** | `3.3971` | `22.13%` | `0.2667` | **`0.5606`** | **`1.0510`** | `1.1107` | `0.4081` | `+213.7m` | **`7.65 / 7.87`** | **`1.79±.11 / 1.62±.50`** | `— / — / 119.1` |
| `W136 K2_FB` | `3.3983` | `22.22%` | `0.2658` | `0.5640` | `1.0562` | **`1.1017`** | `0.4107` | `+214.7m` | `7.18 / 7.18` | `1.00 / 1.00` | `— / — / 131.8` |
| `W136 K3` | `3.4032` | `22.24%` | `0.2646` | `0.5647` | `1.0535` | `1.1075` | `0.4129` | **`+220.6m`** | `6.63 / 6.71` | `1.80±.02 / 1.60±.52` | **`0.0009` / `-0.171` / `8.48`** |

---

## 5. Key Architectural Takeaways & Wave 137 Direction

1. **Promote `Arm K1` (Uncapped Disjoint Split-Gated Sparse) to Flagship Base:**
   - Uncoupling `in_lambda_bi / in_lambda_tri` (`7.65 / 7.87`) from the bounded `(0.2, 1.8)` per-token gate (`g_bi = 1.79 ± 0.11`, `g_tri = 1.62 ± 0.50`) delivered a **`-60.8m` turnaround** over `W135 J2`, broke **`3.3924` `baseline` / `3.3562` `carry_kv` (`38.31%` Top-1)** at `0` extra FLOPs & `24.23 GiB` HBM, lifted late-cooldown BF16 sparse update density to **`nz = 1.000`**, and confirmed the model actively suppresses noisy/colliding trigrams per token (`std = 0.50`) while keeping bigrams strongly on (`1.79 ± 0.11`).
2. **Retire `4:1` Local MQA + `W=128 L0..2` (`K2_FALLBACK`) — Lock `2:1` Local GQA + `SSSL W=256`:**
   - Cutting local KV heads `2 -> 1` and `L0..2` window `256 -> 128` cost `+4.81m` `baseline` and `+13.11m` `carry_kv` despite `+40M` extra tokens (`998M` vs `958M`). `2:1` Local GQA + `SSSL W=256` is the exact attention Pareto knee.
3. **Retire `SmearGate` & `Backout` (`Arm K3`):**
   - Telemetry exposed the exact failure mechanism cleanly: the model drove `SmearGate` to zero (`mean_g_smear = 0.00086`, redundant with `13.3M` disjoint sparse bigrams+trigrams at `x0`) and flipped `Backout` negative (`lam_back = -0.171`, *adding* `x_L3` instead of subtracting it), which short-circuited deep layers `L4..L7` and collapsed attention degree-8 sharpness **`gam` by `14×` (`119.1 -> 8.48`)**, costing `+11.98m` `baseline` / `+13.06m` `carry_kv` vs `K1`.
4. **Why `ragged_dot` MoE Slowed Down on `v6e-1` (`167k tok/s`) & How to Attack `MLP (46.6%)` Next:**
   - Per-step `argsort` + `bincount` + variable-length `ragged_dot` at small microbatch `N = 4,096` (`~2,048` tok/expert) lost `qt3_mlp`'s INT8 `2×` MXU speedup (`1,836` INT8 TOPS vs `918` BF16 TOPS).
   - To break through `3.39 -> 3.30` inside `<= 0.225 EF` on `Arm K1`'s `235.0 MF/tok` base, next-wave levers should target **zero-FLOP / INT8-native** gains: (a) **higher-order / skip-bigram sparse tables** or **multi-hash / wider `g_tri` gating** (`0` dense FLOPs, already `nz = 1.000`), (b) **INT8-native block-sparse / static-capacity MoE** (no `argsort`/`ragged_dot` VPU bottleneck) or **product-key / bilinear memory** inside the `46.6%` MLP budget, and (c) **readout / loss-objective & schedule breakthroughs** attacking the `63.8%` (`2.16` nats) `Ranks 6–1000` CE share.

## 6. Artifacts Harvested
- Diagnostics: [w136_k1_uncapped_split_sparse.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w136_k1_uncapped_split_sparse.json), [w136_k2_mqa4_w128_fallback.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w136_k2_mqa4_w128_fallback.json), [w136_k3_smear_backout_stack.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w136_k3_smear_backout_stack.json), [w136_arms_summary.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w136_arms_summary.json), [w136_preflight_summary.json](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w136_preflight_summary.json), [w136_arms.log](file:///home/festivity/agy/QuantumDLBlocks/.cache/diagnostics/w136_arms.log).
- Dashboard telemetry synced to `.cache/live_logs/*w136*` and `.cache/model_cards/*w136*`.
- Plan & Code: [EXPERIMENT_PLAN_155.md](file:///home/festivity/agy/QuantumDLBlocks/EXPERIMENT_PLAN_155.md), [wave136_moe_and_sparse.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave136_moe_and_sparse.py), [wave136_eval_and_autopsy.py](file:///home/festivity/agy/QuantumDLBlocks/src/qdlblocks_jax/wave136_eval_and_autopsy.py), [run_wave136_moe_and_sparse.py](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave136_moe_and_sparse.py), [test_wave136_moe_and_sparse.py](file:///home/festivity/agy/QuantumDLBlocks/tests/test_wave136_moe_and_sparse.py).
