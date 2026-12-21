# EXPERIMENT_PLAN_151.md — Wave 132: Iso-`0.225 EF` Width→Tokens (`10L × 768`, `13.3M × 768` Sparse, `tau_full = 0.85`) + Two-Beam Stiefel Kraus Diffuse Readout Bath + `cplm_num_heads ∈ {1, 2}` Toggle

**Wave ID**: `W132`  
**Status**: Local Build & Gate-Verified (Holding `v6e-1` Provisioning Pending 3090 Pass 3 `SR-3b` Confirmation)  
**Target Benchmark**: Official `10,485,760`-Token FineWeb Shard-0 Validation (`kjj0/fineweb10B-gpt2`, strict zero-data-peek `baseline` & `carry_kv`), North Star `< 3.280` Val CE inside `<= 0.22–0.23 EF` (`< 39s` on `8×H100`).  
**Baseline Anchor**: Wave 131 Arm F2 (`w131_f2_cplm_10l_case_330m`, `10L × 1024`, `330M` tok, `0.2265 EF`) — Official `10.49M` `baseline = 3.489755` (`Top1 = 36.87%`), `carry_kv = 3.452606` (`Top1 = 37.26%`), `R_PR = 30.77`, `Top5 − Top1 = 22.33%`, `Ranks 6–50 + 51–1000 = 63.1%` (`2.203` nats) of remaining CE.

---

## 1. Hypotheses

1. **H1 (Iso-`0.225 EF` Width→Tokens + `+33%` Sparse Rows + Later `tau_full = 0.85` Switch — Arm G1)**:
   - Scaling the dense trunk from `10L × 1024` (`3072r` MLP, `0.686 GF/tok`) to **`10L × 768`** (`d_c = 384`, `n_heads = 6`, `768 = 3×256` exact `v6e` MXU multiple; `H = 4×128r` `B1-poly` attention; `mlp_real_dim = 2304r = 9×256` `qt3_mlp`) and holding Stratified-HT (`K = 4,096`, `top-1,024` Zipf head) until **`tau = 0.85`** (cutting full-`50,304` compute in half) cuts compute/token by **`-37.8%`** (`0.6864 → 0.4273 GF/tok` conservative Wave 128–131 formula; `0.4112 GF/tok` exact Strat-HT).
   - Reinvesting that compute into **`524M` tokens** (`+58.8%` more tokens, `9` FineWeb shards = `0.582` corpus passes) while expanding the case-canonicalized (`10,795` GPT-2 BPE tokens) sign-trick sparse table from `10M × 1024` (`20.48 GB`) → **`13.3M × 768` (`20.43 GB`, `+33%` rows at identical HBM)** will beat `W131 F2` (`3.4898 baseline / 3.4526 carry_kv`) decisively at **identical `0.224–0.225 EF`**.
2. **H2 (Two-Beam Stiefel Kraus Diffuse Readout Bath — Arm G2)**:
   - In `W131 F2`, final-layer hidden-state Participation Ratio $R_{\text{PR}} = 30.77$ sits in the expanded Stiefel regime while `Ranks 6–50` (`1.0656` nats) + `Ranks 51–1000` (`1.1377` nats) own `63.1%` of total CE.
   - Adding a low-rank (`r = 64` default, configurable `r ∈ {64, 128}`) **non-normalized Stiefel Kraus diffuse channel** $U_{\text{diff}}, V_{\text{diff}} \in \mathrm{St}(768, r)$ (`real_unitary` `ANVIL2` + `NS-2` polar retraction, zero L2 normalization inside $\mathbb{R}^r$, per-side variance scale $(768/r)^{1/4}$ so $\mathbb{E}[c_{\text{diff}}^2] = 1/768$ identically with zero $1/r$ collision floor) with a gentler `p = 4` algebraic Born intensity ($I_2(v) = w_{\text{pos},v} u_{2+}^4 + \epsilon$) combined in trace-normalized Gate-G4 Born probability space via a purity-gated weight $\lambda_{\text{diff}}(t) \in [0.05, 0.40]$ will cut `Ranks 6–1000` NLL and beat Arm G1 at only **`+1.20%` FLOPs/tok** (`+0.0027 EF`, zero HBM penalty).
3. **H3 (Single-Flag `cplm_num_heads ∈ {1, 2}` Support for 3090 Pass 3 `SR-3b`)**:
   - Wiring `cplm_num_heads ∈ {1, 2}` (Head 0 = 1-token upper-half induction shift $h_{s-1} \to x_s$; Head 1 = 2-token upper-half shift $h_{s-2} \to x_s$, combined cleanly via algebraic simplex `g_tot` + `w_mix` with exact log-space responsibility autograd and 2-token rolling carry in `carry_kv`) lets us flip a single CLI flag `--cplm-heads 2` immediately once 3090 Pass 3 confirms whether `SR-3b` beats `SR-3a`.

---

## 2. Exact Architecture, Geometry, & Iso-`0.225 EF` Compute Budget

| Parameter / Metric | `W131 F2` (Anchor) | `W132 G1` (`H_cp=1` / `H_cp=2`) | `W132 G2` (`r=64`, `H_cp=1` / `H_cp=2`) |
| :--- | :---: | :---: | :---: |
| Depth × Width (`d_real = 2 d_c`) | `10L × 1024` (`d_c=512`) | **`10L × 768` (`d_c=384`)** | **`10L × 768` (`d_c=384`)** |
| Attention (`B1-poly`, `BQ=256, BK=512`) | `H=4 × 128r` (`d_attn=512`) | `H=4 × 128r` (`d_attn=512`) | `H=4 × 128r` (`d_attn=512`) |
| `SU(2)` Skip Heads (`d_c / n_heads`) | `8` (`64c/head`) | `6` (`64c/head`) | `6` (`64c/head`) |
| MLP (`qt3_all_int8` real Stiefel) | `3072r` (`3×`) | **`2304r` (`3×`, `9×256` MXU)** | **`2304r` (`3×`, `9×256` MXU)** |
| Sparse Table (BF16, case-canon `10,795`) | `10.0M × 1024` (`19.07 GiB`) | **`13.3M × 768` (`19.03 GiB`)** | **`13.3M × 768` (`19.03 GiB`)** |
| `full_vocab_tau` (`Stratified-HT K=4096`) | `0.70` | **`0.85`** | **`0.85`** |
| Kraus Diffuse Bath (`U_diff, V_diff ∈ St(768, r)`) | None | None | **`r = 64`**, `λ ∈ [0.05, 0.40]` |
| `target_tokens` (`num_shards`) | `330M` (`7` shards) | **`524M` (`9` shards, `0.58×` pass)** | **`524M` (`9` shards, `0.58×` pass)** |
| Analytical `GF/tok` (W128-compat / exact Strat-HT) | `0.6864` / `0.6688` | **`0.4273` (`0.4286`)** / `0.4112` | **`0.4324` (`0.4338`)** / `0.4163` |
| **Total `EF` (W128-compat)** | **`0.2265 EF`** | **`0.2239 EF` (`0.2246 EF`)** | **`0.2266 EF` (`0.2273 EF`)** |

---

## 3. Top-of-File Named Constants Registry (Rule 7 Synchronization)

### `src/qdlblocks_jax/wave132_768w_kraus_bath.py`
- `WAVE132_DEFAULT_D_C = 384` (`d_real = 768 = 3 × 256` exact `v6e` MXU multiple)
- `WAVE132_DEFAULT_N_HEADS = 6` (`384 / 6 = 64` complex dims/head for `SU(2)` skips)
- `WAVE132_DEFAULT_MLP_REAL_DIM = 2304` (`3 × 768 = 9 × 256` exact `v6e` MXU multiple)
- `WAVE132_DEFAULT_SPARSE_ROWS = 13_300_000` (`13.3M × 768 × 2 B = 20.43 GB` BF16, iso-HBM to `10M × 1024`)
- `WAVE132_DEFAULT_FULL_VOCAB_TAU = 0.85` (later Stratified-HT → full switch)
- `WAVE132_VALID_CPLM_HEADS = (1, 2)` (toggle for `SR-3b` 2-head multi-offset `CPLM`)
- `WAVE132_COPY_HEAD2_SHIFT = 2` (2-token shifted upper-half induction key `h_{s-2} -> x_s` on Head 1)
- `WAVE132_COPY_HEAD_MIX_BIAS_INIT = 0.0` (`50/50` initial algebraic head blend at Step 0)
- `WAVE132_DEFAULT_KRAUS_RANK = 64` (low-rank Stiefel diffuse bath `U_diff, V_diff ∈ St(768, 64)`)
- `WAVE132_VALID_KRAUS_RANKS = (32, 64, 128)` (includes `32` for tiny synthetic unit tests)
- `WAVE132_KRAUS_LAMBDA_MIN = 0.05` (hard lower floor preventing AdamW collapse `λ_diff -> 0`)
- `WAVE132_KRAUS_LAMBDA_MAX = 0.40` (upper ceiling keeping sharp beam dominant)
- `WAVE132_KRAUS_GATE_BIAS_INIT = -1.0` (`λ_diff ≈ 0.14–0.16` at init)
- `WAVE132_KRAUS_PURITY_ALPHA_INIT = 0.5` (positive purity-uncertainty routing weight on `||vac_amp||^2 / (1 + ||vac_amp||^2)`)
- `WAVE132_KRAUS_BETA_MIN = 2.0`, `WAVE132_KRAUS_BETA_MAX = 32.0`, `WAVE132_KRAUS_BETA_RAW_INIT = 0.0` (initial diffuse `β_diff = 17.0` on `p = 4` Born intensity)
- `WAVE132_KRAUS_QUARTIC_SCALE = 0.25` (`1 / 4` scale for `p = 4` algebraic Born ramp $u_2 = 1 + \frac{1}{4}(\beta_{\text{diff}} c_{\text{diff}} - d_2)$)
- `WAVE132_KRAUS_UP_SWITCH = 1.0e3` (overflow-free `u_max^4` rescaling threshold for `p = 4` Born)

### `src/qdlblocks_jax/wave132_eval_and_autopsy.py` & `scripts/run_wave132_768w_kraus_bath.py`
- `WAVE132_EVAL_CHUNK_TOKENS = 128`
- `WAVE132_ARM_TOKENS = 524_000_000` (exact iso-`0.225 EF` horizon for both G1 and G2)
- `WAVE132_ARM_SHARDS = 9` (`900M` FineWeb tokens cached → `0.582` passes, `0` repeats)
- `WAVE132_COOLDOWN_FRAC = 0.65`, `WAVE132_SPARSE_WD = 0.001`
- `WAVE132_VALID_MODES = ("arms", "single")`, `WAVE132_VALID_ARMS = ("G1", "G2")`

---

## 4. Planned Changes & Verification Plan

1. **New Modules (Rule 6: zero edits to frozen Wave 103–131 files)**:
   - `src/qdlblocks_jax/wave132_768w_kraus_bath.py`: `Wave132VariantSpec`, `1/2`-head multi-offset `CPLM`, single-pass Rule-9 `p = 4` Stiefel Kraus diffuse readout bath VJP, 3-way exact log-space responsibility autograd, `ANVIL2` + `NS-2` Stiefel retraction, exact FLOPs/EF calculator, donated-buffer `jax.jit` step.
   - `src/qdlblocks_jax/wave132_eval_and_autopsy.py`: Exact 3-way blended Official `10.49M` TPU certifiers (`baseline` + `carry_kv` with 2-token `CPLM` carry) and 5-bucket Rank-CE + $R_{\text{PR}}$ + `CPLM` + Kraus Bath (`sharp_only_ce`, `diff_only_ce`, `kraus_bath_gain_mnats`, `mean/min/max_lambda_diff`, `u_diff/v_diff` ortho error) autopsy.
   - `scripts/run_wave132_768w_kraus_bath.py`: Autonomous 2-arm runner with `--cplm-heads {1,2}` and `--kraus-rank {64,128}` toggles.
   - `tests/test_wave132_768w_kraus_bath.py`: Full local + TPU unit test suite verifying geometry/iso-EF, Stiefel Kraus variance parity (`E[c_diff^2] == 1/d`), `λ_diff ∈ [0.05, 0.40]` floor invariant, 2-head `CPLM` causality & `<BOS>` isolation, 3-way log-space responsibility exact gradient parity (`< 1e-5`), and EMA Stiefel retraction.
2. **Local Compliance Gates (Required Before Launch)**:
   - `pytest tests/test_wave132_768w_kraus_bath.py` (`0` failures, `0` skipped).
   - `scripts/verify_agent_compliance.py` (`ALL 6 GATES PASSED`: Gate G1–G6 including Gate G4 zero forbidden ops & Rule 1–9 AST checks).

---

## 5. Operational Tooling & Script Identification

- **Existing Scripts Used**:
  - `scripts/verify_agent_compliance.py` (6-gate static + dynamic audit on all Wave 132 files)
  - `scripts/ast_signature_and_length_linter.py` (SLOC & `<= 8` arg ceiling verification)
  - `scripts/monitor_colab_runs.py` (live dashboard telemetry ingestion from `.cache/live_logs/` & `.cache/model_cards/`)
- **`Build-Before-Launch` Scripts**:
  - `scripts/run_wave132_768w_kraus_bath.py` (declarative runner with single-flag `--cplm-heads {1,2}` and `--kraus-rank {64,128}` toggles so launch requires zero code edits once 3090 Pass 3 finishes).
- **`Nice-to-Have` Scripts (Candidate Backlog)**:
  1. `scripts/tpu_iso_ef_planner.py`: Interactive/CLI iso-EF architecture calculator computing `(d_real, L, d_mlp, sparse_rows, full_vocab_tau) -> (GF/tok, target_tokens, Peak HBM)` for `v6e-1` / `8×H100` before drafting new plans.
  2. `scripts/compare_5bucket_autopsies.py`: Diffs 5-bucket Target-Rank CE, `Top5 − Top1`, $R_{\text{PR}}$, and branch gains (`CPLM`, `Kraus Bath`) across any list of `.cache/diagnostics/w13*.json` files into a single Markdown table.
