# EXPERIMENT_PLAN_154 — Wave 135: `SSSL W=256` + `tau_full=0.96` (`J1`), Split-Channel Disjoint & Per-Token Gated Sparse (`J2`), & Auto-Branch Stack / `2:1` Local GQA (`J3`)

**Wave:** `W135` | **Base:** Wave 134 `Arm I1` (`8L × 768`, `mlp = 1536r`, `4H (0,1,2,3) + Walsh-128 + Purity`, `tau_full = 0.92`, `sparse_min_mult = 0.30`, `3.406595` baseline / `3.371473` carry_kv @ `0.2251` exact Strat-HT EF)
**Target Hardware:** Single GCP TPU `v6e-1` (`<= 4.0h` wall-clock cap, `<= 29.0 GiB` HBM guardrail, `$0` HF shard downloads up to `12` shards, unconditional deletion on completion/error)
**North Star:** `< 3.280` Official `10.49M` FineWeb Shard-0 Val CE (`kjj0/fineweb10B-gpt2`) inside `<= 0.225` exact Strat-HT EF (`< 39s` on `8×H100`).

---

## 1. Hypotheses

1. **H1 (`Arm J1` — `SSSL W=256` Sliding-Window `B1-poly` + `tau_full = 0.96`):**
   - Because `4H (0,1,2,3) CPLM + Walsh-128` already provides full `T = 2048` exact recall at `2.6%` FLOPs, locking `6` of `8` layers (`L0, L1, L2, L4, L5, L6`) to causal sliding window `W = 256` while keeping `L3` & `L7` full global `T = 2048` (`SSSL` / `3:1` pattern) saves `15.73 MF/tok` of attention core FLOPs without hurting long-range retrieval.
   - Pushing Stratified-HT (`K = 4,096`) to `tau_full = 0.96` saves another `8.68 MF/tok` with zero transition spike (`-24.41 MF/tok` total -> reinvest into **`903M` tokens** @ exact `0.2250` Strat-HT EF, `+80M` more tokens than `I1`), breaking **`< 3.400` Official `10.49M` `baseline`**!
2. **H2 (`Arm J2` — Clean 1-Var Split-Channel Disjoint Bigram/Trigram + Per-Token Gate-G4 Sparse Gate on `I1`):**
   - Splitting `I1`'s unified colliding `13.3M × 768` (`20.43 GB`) table into two zero-collision half-width tables concatenated along `d_real = 768` (**`13.3M × 384` bigram** on channels `0..383` + **`13.3M × 384` trigram** on channels `384..767`, exact **`20.43 GB` iso-HBM & exact `10.214B` iso-param** — note: using `6.65M × 384` per order would halve total sparse params/HBM to `10.21 GB` and lose `-1.0` row doubling ≈ `+7.5m`!) eliminates cross-order hash collisions completely.
   - Replacing global `in_lambda` with a per-token Gate-G4 algebraic gate `g_bi(x0), g_tri(x0) = 2 * rational_sigmoid_01(W_g @ x0 + b_g)` (initialized at `b_g = -2.064742` so Step-0 `g == 0.10` matches `I1` identically, `< 0.05%` FLOPs) lets the model suppress noisy trigrams per token while sharpening clean hits, beating `I1` (`3.4066`) at identical `823M` tokens & `0` dense FLOPs.
3. **H3 (`Arm J3` — Automatic Conditional 3rd Arm at Exact `0.2250` Strat-HT EF):**
   - **Branch A (`J1 + J2` Stack):** Triggered if BOTH `J1 <= I1 - 3.0m` (`<= 3.403595`) AND `J2 <= I1 - 3.0m` (`<= 3.403595`) on Official `10.49M` `baseline`.
   - **Branch B (`2:1` Local GQA):** Otherwise starts from the single best Official `10.49M` `baseline` config in `{I1, J1, J2}` and applies `2:1` GQA (`2` KV heads shared across `4` Q heads) on the `6` local `W = 256` layers (`L0, L1, L2, L4, L5, L6`), saving `14.16 MF/tok` of `QKV` projections (`~923M–958M` tokens @ exact `0.2250` Strat-HT EF).

---

## 2. Planned Changes (Zero Edits to Frozen Wave 103–134 Files)

- [`src/qdlblocks_jax/wave135_sssl_split_gqa.py`](src/qdlblocks_jax/wave135_sssl_split_gqa.py): `Wave135VariantSpec`, split-channel `13.3M×384` bigram + `13.3M×384` trigram zero-collision SGD (`wd = 0.001`, `sparse_min_mult = 0.30`) + per-token Gate-G4 sparse gate (`g_bi`, `g_tri`), `2:1` local GQA block & `ANVIL2` routing, donated-buffer train step, and exact per-component FLOPs/tok calculator.
- [`src/qdlblocks_jax/wave135_eval_and_autopsy.py`](src/qdlblocks_jax/wave135_eval_and_autopsy.py): Official `10.49M` `baseline` + `carry_kv` certifiers supporting `SSSL W=256` (`carry_len = 256` local / `2048` global), split-gated sparse, and `2:1` local GQA (`< 1e-5` `2×128` vs `1×256` chunk parity), plus 5-bucket Rank-CE, `R_PR`, `g0..3/g_wh`, and `mean/std(g_bi, g_tri)` + `sp_rms_bi/tri` autopsy.
- [`scripts/run_wave135_sssl_split_gqa.py`](scripts/run_wave135_sssl_split_gqa.py): Autonomous `v6e-1` runner with 1-step `<= 29.0 GiB` HBM pre-flight (`J1`, `J2`, `J3B`), `J1 -> J2 -> Auto-J3` execution (`<= 4.0h` cap), Official `10.49M` certs, and summary JSON.
- [`tests/test_wave135_sssl_split_gqa.py`](tests/test_wave135_sssl_split_gqa.py): Unit & live-TPU tests covering `SSSL W=256` FLOPs & `2×128` vs `1×256` `carry_kv` parity (`< 1e-5`), zero cross-order sparse bleed & Step-0 gate init (`0.10`), `2:1` local GQA `carry_kv` parity (`< 1e-5`), Auto-H3 branching, and JAX end-to-end steps.
- [`configs/wave135_sssl_split_gqa.json`](configs/wave135_sssl_split_gqa.json): Declarative Wave 135 manifest.

---

## 3. Named Constants & Rationale (Rule 7 Synchronized)

| Constant | Value | Rationale |
| :--- | :---: | :--- |
| `WAVE135_SSSL_WINDOW_STAGES` | `"0.0:128:3:1,0.35:256:3:1"` | Locks `6/8` layers (`L0,1,2,4,5,6`) to `W=256` and `L3,L7` to global `T=2048` (`SSSL`). |
| `WAVE135_J1_FULL_VOCAB_TAU` | `0.96` | Holds Stratified-HT (`K=4,096`) through `96%` of tokens (`-8.68 MF/tok` vs `0.92`). |
| `WAVE135_SPARSE_GATE_BIAS_INIT` | `-2.064742` | Exact analytical solution to `2 * rational_sigmoid_01(b) = 0.10` matching `I1`'s `in_lambda` at Step 0. |
| `WAVE135_SPLIT_SPARSE_ROWS` | `13_300_000` | `13.3M×384` bigram + `13.3M×384` trigram = exact `20.43 GB` iso-HBM & `10.214B` iso-param vs `I1`. |
| `WAVE135_GQA_KV_HEADS` | `2` | `2:1` GQA (`2` KV heads shared across `4` Q heads) on local `W=256` layers (`-14.16 MF/tok`). |
| `WAVE135_I1_REF_BASELINE_CE` | `3.406595` | Certified Wave 134 `Arm I1` Official `10.49M` `baseline` anchor. |
| `WAVE135_STACK_MARGIN_NATS` | `0.003` | Both `J1` and `J2` must beat `I1` by `>= 3.0` mnats to trigger Branch A (`J1 + J2` stack). |
| `WAVE135_TARGET_STRAT_HT_EF` | `0.2250` | Exact Strat-HT EF compute ceiling matching Waves 133–134. |
| `WAVE135_PREFLIGHT_MAX_HBM_GIB` | `29.0` | Peak HBM guardrail on `31.25 GiB` `v6e-1`. |
| `WAVE135_MAX_WALL_HOURS` | `4.0` | Hard autonomous TPU session wall-clock cap. |

---

## 4. Verification & Testing Gate

1. Local AST `--strict` lint (`<= 1,000` SLOC, `<= 8` args, `<= 40` nested SLOC) and `scripts/verify_agent_compliance.py` (`ALL 6 GATES PASSED`, `0` forbidden ops, `0` frozen-file edits).
2. Local & live `v6e-1` TPU `pytest tests/test_wave135_sssl_split_gqa.py` PASS:
   - Exact `W = 256` `SSSL` `carry_kv` chunk-boundary parity (`2×128` vs `1×256` `< 1e-5`),
   - Exact zero cross-order bigram/trigram bleed (perturbing `tbl_tri` changes `e_bi` by `0.0` and vice versa),
   - Exact Step-0 per-token gate `g_bi == g_tri == 0.1000` within `1e-5`,
   - Exact `2:1` local GQA `carry_kv` parity (`< 1e-5`) and `0` NaN training steps across `J1`, `J2`, and `J3B`.
3. TPU 1-step Peak-HBM pre-flight (`<= 29.0 GiB`) for `J1`, `J2`, and `J3B` before launching training.

---

## 5. Operational Tooling & Script Opportunities

- **Existing Scripts Used:**
  - `scripts/ast_signature_and_length_linter.py` (Rule 1–5 static AST audit)
  - `scripts/verify_agent_compliance.py` (6-gate + `pytest` verification)
- **`Build-Before-Launch` Script:**
  - `scripts/run_wave135_sssl_split_gqa.py`: Autonomous 3-arm runner with 1-step HBM pre-flight, `J1 -> J2 -> Auto-J3 (Stack vs 2:1 Local GQA)` execution, per-token sparse gate telemetry, and Official `10.49M` TPU certifiers.
- **`Nice-to-Have` Scripts (Deferred per User Direction):**
  - `scripts/tpu_v6e_lifecycle.py` & `scripts/speedrun_pareto_report.py` remain queued in backlog for post-Wave 135 build.
