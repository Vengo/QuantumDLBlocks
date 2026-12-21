# EXPERIMENT_PLAN_152.md — Wave 133: Exact `0.225` Strat-HT EF Walsh-CPLM (`H1`), Slim `Aux Ket-Flow S=0` (`H2`), & Auto-Branch (`H3`)

**Wave ID**: `W133`  
**Status**: Autonomous Overnight Execution (`v6e-1`, Hard Cap: Max `3` Arms / `4.0h`, Unconditional Teardown)  
**Target Benchmark**: Official `10,485,760`-Token FineWeb Shard-0 Validation (`kjj0/fineweb10B-gpt2`, strict zero-data-peek `baseline` & `carry_kv`), North Star `< 3.280` Val CE inside `<= 0.225` exact Strat-HT EF.  
**Auto-Selected `W132_BASE`**: **Wave 132 Arm G2 (`w132_g2_8l768_2h_iso_ef`)** — `8L × 768` (`d_c=384, n_heads=6`, `H=4×128r` `B1-poly`, `2304r` `qt3_mlp`, `No-WY`, `ANVIL2`, `13.3M × 768` case-canon sparse, `tau_full = 0.85`), which beat Arm G1 (`10L × 768`) by **`-17.5` mnats `baseline` (`3.421916` vs `3.439461`)** and **`-12.2` mnats `carry_kv` (`3.398467` vs `3.410687`)** at `0.2149` exact Strat-HT EF (`0.2250` nominal).

---

## 1. Hypotheses & Exact `0.2250` Strat-HT EF Arm Budgets

1. **Arm H1 (`w133_h1_walsh_cplm` — `3H (shift=1,2,3)` + Dedicated `128`-D `GF(2)` Walsh Exact-ID Head + Walsh Token-Level Purity)**:
   - Upgrades `W132_BASE`'s learned `CPLM` from `2H (shift=1,2)` to **`3H (shift=1,2,3)`** (`(3, 64, 768)` batched `Q/K`, `64×64` Grams in `ANVIL2`, automatic 1-step TPU pre-flight HBM fallback to `2H (1,2) + Walsh` if Peak HBM `> 29.0 GiB`).
   - Adds a **dedicated frozen case-sensitive `128`-D `GF(2)` Walsh–Hadamard exact-ID head** (`(50304, 128)` `bf16`, `12.88 MB`, `0` trainable params) inside the algebraic simplex (`g_wh` strictly separate — NEVER broadcast into learned `shift=1..3` heads), with smooth anti-aliased `B1-poly` scoring (zero `ReLU`/clamp) plus zero-GEMM `2`-token (`s_m2`) and `3`-token (`s_m3`) exact phrase coincidence, strictly same-doc masked, reusing existing `prev_tok2` / `copy_tok_cache` for exact cross-chunk `carry_kv` parity (`0` new carry arrays).
   - Modulates total copy gate via **Walsh Token-Level Purity**: `z_copy(t) = sum_s alpha_bar(t, s) * wh[x_s]`, `kappa_tok(t) = clip(||z_copy(t)||^2 / (m_t + eps), 0, 1)`, `g_eff = g_tot * ((1 - rho) + rho * kappa_tok)` with `rho = c^2 / (1 + c^2)`.
   - **Budget**: `343.99M` exact Strat-HT FLOPs/tok → **`654M` tokens** (`0.2250` exact Strat-HT EF, `9` shards = `0.73×` pass; `657M` if `2H` fallback).
2. **Arm H2 (`w133_h2_ketflow_mtp` — 1-Var Slim Gate-G4 `Aux Ket-Flow S=0` Replacing `t+2` MTP Through `tau < 0.65`)**:
   - Exact 1-var isolation on `W132_BASE`: disables `t+2` sampled readout MTP (`enable_mtp = False`) and supervises `xc_norm` through `tau < 0.65` via `S = 0` conditional spherical tangent flow matching against `u_star = stopgrad(w_eff[y_t])` using exact algebraic spherical interpolation `z_tau = norm((1 - tau)*eps + tau*u_star)` and analytic tangent velocity `v_star = (I - z_tau z_tau^T)(u_star - eps) / ||z_raw||` (`0` `sin`/`cos`/`exp`).
   - Velocity MLP: `d_flow = 512` (`2×256` MXU-aligned) `QuadKerr` in **`AdamW`** (not `ANVIL2`), polynomial time basis `[1, tau, tau^2, tau^3, (1-tau)^2, (1-tau)^3]`, weighted MSE `0.15 * mean((0.5 + tau_t) * ||v_theta - v_star||^2)`, completely skipped at `eval_mode = True` (`0` eval FLOPs).
   - **Budget**: `337.79M` exact Strat-HT FLOPs/tok (`-0.95%` net EF saved vs MTP) → **`666M` tokens** (`0.2250` exact Strat-HT EF, `9` shards = `0.74×` pass).
3. **Arm H3 (`w133_h3_auto_branch` — Automatic Conditional 3rd Arm at Exact `0.2250` Strat-HT EF)**:
   - **Branch A (Stack)**: If `H1 <= W132_BASE - 5.0m` (`<= 3.416916`) AND `H2 <= W132_BASE - 4.0m` (`<= 3.417916`) on Official `10.49M` `baseline`, run **`H1 + H2` stacked** (`660M` tokens, `0.2249` exact Strat-HT EF).
   - **Branch B (Lean-MLP `1536r` → More Tokens)**: Otherwise, start from the best Official `10.49M` `baseline` in `{W132_BASE, H1, H2}` and shrink `mlp_real_dim: 2304r → 1536r` (`6×256` exact `v6e` MXU multiple), reinvesting `-16.6%` dense FLOPs into **`~785M–795M` tokens** (`9` shards = `0.88×` pass, exact `0.2250` Strat-HT EF).

---

## 2. Exact Strat-HT EF Budget Table (`W132_BASE = 8L × 768`)

| Arm | Config Delta Over `W132_BASE` (`8L × 768`) | `Exact Strat-HT GF/tok` | `Target Tokens` | **Exact Strat-HT `EF`** | Shards (`Pass`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`W132 G2`** (`W132_BASE`) | `8L × 768`, `2304r`, `2H CPLM`, `t+2` MTP | `0.3410` | `630M` | `0.2149` | `9` (`0.70×`) |
| **`W133 H1`** | **`3H (1,2,3)` + `128`-D Walsh Head + `kappa_tok`** | `0.3440` (`0.3426` if `2H`) | **`654M`** (`657M`) | **`0.2250`** | `9` (`0.73×`) |
| **`W133 H2`** | **`Aux Ket-Flow S=0` (`d=512`, `tau<0.65`, no MTP)** | `0.3378` | **`666M`** | **`0.2250`** | `9` (`0.74×`) |
| **`W133 H3-A`** (Cond.) | `H1 + H2` stacked | `0.3407` | **`660M`** | **`0.2249`** | `9` (`0.73×`) |
| **`W133 H3-B`** (Cond.) | Best of `{G2, H1, H2}` + **`mlp=1536r`** | `~0.284–0.287` | **`~784M–792M`** | **`0.2250`** | `9` (`0.88×`) |

---

## 3. Top-of-File Named Constants Registry (Rule 7 Synchronization)

- `src/qdlblocks_jax/wave133_walsh_cplm_and_ketflow.py`: `WAVE133_WALSH_DIM = 128`, `WAVE133_WALSH_SEED = 13301`, `WAVE133_VALID_CPLM_HEADS = (2, 3)`, `WAVE133_COPY_SHIFTS = (1, 2, 3)`, `WAVE133_WALSH_A1_RAW_INIT = 1.0`, `WAVE133_WALSH_A2_RAW_INIT = 2.828427`, `WAVE133_WALSH_A3_RAW_INIT = 5.656854`, `WAVE133_WALSH_VAC_RAW_INIT = 0.25`, `WAVE133_PURITY_C_RAW_INIT = 1.0`, `WAVE133_PURITY_EPS = 1.0e-6`, `WAVE133_SIMPLEX_EPS = 1.0e-4`, `WAVE133_KETFLOW_DIM = 512`, `WAVE133_KETFLOW_WEIGHT = 0.15`, `WAVE133_KETFLOW_STOP_TAU = 0.65`, `WAVE133_KETFLOW_TIME_BASIS_DIM = 6`, `WAVE133_KETFLOW_LR_MULT = 1.0`, `WAVE133_MTP_REF_FB_FLOPS = 7_844_659.2`.
- `src/qdlblocks_jax/wave133_eval_and_autopsy.py`: `WAVE133_EVAL_CHUNK_TOKENS = 128`.
- `scripts/run_wave133_walsh_ketflow.py`: `WAVE133_TARGET_STRAT_HT_EF = 0.2250`, `WAVE133_PREFLIGHT_MAX_HBM_GIB = 29.0`, `WAVE133_MAX_WALL_HOURS = 4.0`, `WAVE133_H1_PROMOTE_MARGIN_NATS = 0.005`, `WAVE133_H2_PROMOTE_MARGIN_NATS = 0.004`, `WAVE133_LEAN_MLP_DIM = 1536`, `WAVE133_W132_BASE_CE = 3.421916`, `WAVE133_W132_BASE_LAYERS = 8`.

---

## 4. Verification & Overnight Safety Guardrails

1. Local unit tests (`tests/test_wave133_walsh_ketflow.py`): `H1` causality & `<BOS>` isolation (`max_abs_diff == 0.0`), `H1` `carry_kv` chunk parity (`2 × 128` vs `1 × 256` `< 1e-5`), `H2` zero target leakage + tangent orthogonality `|<z_t, v_theta>| < 1e-5` + `eval_mode = True` zero FLOPs, `ALL 6 GATES PASSED` (`0` forbidden ops), `AST --strict` PASS.
2. Live `v6e-1` 1-step pre-flight (`<= 29.0 GiB`, automatic `3H → 2H` fallback for H1).
3. Sequential `H1 → H2 → H3` (max 3 arms, hard `4.0h` wall-clock cap), unconditional `v6e-1` teardown + `0` active/queued TPUs verified + `WAVE133_MORNING_REPORT.md`.

---

## 5. Operational Tooling & Script Identification

- **Existing Scripts Used**: `scripts/verify_agent_compliance.py`, `scripts/ast_signature_and_length_linter.py`, `scripts/monitor_colab_runs.py`.
- **`Build-Before-Launch` Scripts**: `scripts/run_wave133_walsh_ketflow.py` (supports `--mode preflight`, `--mode arms`, `--mode single`, automatic `3H → 2H` HBM fallback, automatic Branch A/B Arm H3 resolution, and `4.0h` wall-clock cap).
- **`Nice-to-Have` Scripts**: `scripts/tpu_iso_ef_planner.py`, `scripts/compare_5bucket_autopsies.py`.
