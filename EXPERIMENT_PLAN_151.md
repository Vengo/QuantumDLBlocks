# EXPERIMENT_PLAN_151.md — Wave 132: Iso-`0.2250 EF` Depth-vs-Tokens (`10L × 768` @ `525M` vs `8L × 768` @ `630M`) + 2-Head Multi-Offset `CPLM` + `13.3M × 768` Sparse + `tau_full = 0.85`

**Wave ID**: `W132`  
**Status**: Active Execution (`v6e-1`, Auto-Delete Immediately After Arm G2 Harvest)  
**Target Benchmark**: Official `10,485,760`-Token FineWeb Shard-0 Validation (`kjj0/fineweb10B-gpt2`, strict zero-data-peek `baseline` & `carry_kv`), North Star `< 3.280` Val CE inside `<= 0.22–0.23 EF` (`< 39s` on `8×H100`).  
**Baseline Anchor**: Wave 131 Arm F2 (`w131_f2_cplm_10l_case_330m`, `10L × 1024`, `330M` tok, `0.2265 EF`) — Official `10.49M` `baseline = 3.489755` (`Top1 = 36.87%`), `carry_kv = 3.452606` (`Top1 = 37.26%`), `R_PR = 30.77`, `Top5 − Top1 = 22.33%`.

---

## 1. Hypotheses

1. **H1 (`SR-3b` 2-Head Multi-Offset Born `CPLM`, Locked on Both Arms)**:
   - 3090 Pass 3 confirmed `SR-3b` (`2×64r`, `shift = 1, 2`, batched `(2, 64, d_real)` `Q/K` with independent `64×64` Grams in `ANVIL2`, hierarchical `g_tot / w_1` algebraic simplex gates) beats 1-head `SR-3a` by **`-27.9` mnats** at `+0.20%` FLOPs (`0` wall-clock tax, `+0.574` nats/hit).
   - Porting exact 3D `(2, 64, 768)` `Q/K` (which `ANVIL2`'s `_apply_w130_anvil2_real_group_jax` slices along axis 0 into independent `64×64` Grams!) with `mean_g_1`, `mean_g_2`, `max_g_tot`, and `copy_hit_nll_savings` telemetry should add a major orthogonal drop on top of Wave 131 F2.
2. **H2 (Arm G1 — Iso-`0.2250 EF` Width→Tokens `10L × 768` @ `525M` Tokens + `13.3M × 768` Sparse + `tau_full = 0.85`)**:
   - Narrowing `d_real = 1024 → 768` (`3×256` exact `v6e` MXU multiple, `2304r = 9×256` `qt3_mlp`) and holding Stratified-HT (`K = 4,096`, `top-1,024`) until `tau = 0.85` cuts compute/token **`-37.6%`** (`0.6864 → 0.4286 GF/tok`).
   - Reinvesting into **`525M` tokens** (`+59.1%` more tokens, `9` FineWeb shards = `0.583×` pass, `0` overlap) + **`13.3M × 768`** (`20.43 GB` BF16, `+33%` sparse rows in identical HBM, case-canon `10,795` tok) matches **`EF = 0.2250`** and should beat `W131 F2` decisively.
3. **H3 (Arm G2 — Iso-`0.2250 EF` Depth→Tokens `8L × 768` @ `630M` Tokens Pareto Arm)**:
   - Because both TPU Wave 131 (`22.33%`) and 3090 Pass 3 (`21.87%`) showed `Top-5 − Top-1 >> 19%` (no synonym collapse), we replace the Kraus bath arm with an exact iso-`0.2250 EF` depth-vs-tokens test: trading `10L → 8L` drops compute/token to **`0.3571 GF/tok`** and buys **`630M` tokens** (`+20%` vs Arm G1, `~1.91×` more sparse bucket updates than `330M`, `9` shards = `0.700×` pass, `0` overlap), directly mapping the width+depth vs. tokens Pareto frontier inside `0.2250 EF`.

---

## 2. Exact Architecture, Geometry, & Iso-`0.2250 EF` Compute Budget

| Parameter / Metric | `W131 F2` (Anchor) | **`W132 G1` (`10L × 768`)** | **`W132 G2` (`8L × 768`)** |
| :--- | :---: | :---: | :---: |
| Depth × Width (`d_real = 2 d_c`) | `10L × 1024` (`d_c=512`) | **`10L × 768` (`d_c=384`)** | **`8L × 768` (`d_c=384`)** |
| Attention (`B1-poly`, `BQ=256, BK=512`) | `H=4 × 128r` (`d_attn=512`) | `H=4 × 128r` (`d_attn=512`) | `H=4 × 128r` (`d_attn=512`) |
| `SU(2)` Skip Heads (`d_c / n_heads`) | `8` (`64c/head`) | `6` (`64c/head`) | `6` (`64c/head`) |
| MLP (`qt3_all_int8` real Stiefel) | `3072r` (`3×`) | **`2304r` (`9×256` MXU)** | **`2304r` (`9×256` MXU)** |
| Sparse Table (BF16, case-canon `10,795`) | `10.0M × 1024` (`19.07 GiB`) | **`13.3M × 768` (`19.03 GiB`)** | **`13.3M × 768` (`19.03 GiB`)** |
| `CPLM` Multi-Offset Copy Pointer | `1 × 64r` (`shift=1`) | **`2 × 64r` (`shift=1,2`, `64×64` Gram)** | **`2 × 64r` (`shift=1,2`, `64×64` Gram)** |
| `full_vocab_tau` (`Stratified-HT K=4096`) | `0.70` | **`0.85`** | **`0.85`** |
| `target_tokens` (`num_shards` / passes) | `330M` (`7` / `0.47×`) | **`525M` (`9` / `0.58×`)** | **`630M` (`9` / `0.70×`)** |
| Analytical `GF/tok` (W128-compat / exact Strat-HT) | `0.6864` / `0.6688` | **`0.4286`** / `0.4126` | **`0.3571`** / `0.3410` |
| **Total `EF` (W128-compat)** | **`0.2265 EF`** | **`0.2250 EF`** | **`0.2250 EF`** |

---

## 3. Top-of-File Named Constants Registry (Rule 7 Synchronization)

- `src/qdlblocks_jax/wave132_768w_kraus_bath.py`: `WAVE132_DEFAULT_D_C = 384`, `WAVE132_DEFAULT_N_HEADS = 6`, `WAVE132_DEFAULT_MLP_REAL_DIM = 2304`, `WAVE132_DEFAULT_SPARSE_ROWS = 13_300_000`, `WAVE132_DEFAULT_FULL_VOCAB_TAU = 0.85`, `WAVE132_VALID_CPLM_HEADS = (1, 2)`, `WAVE132_COPY_HEAD2_SHIFT = 2`, `WAVE132_COPY_HEAD_MIX_BIAS_INIT = 0.0`, plus optional Stiefel Kraus diffuse bath primitives (`WAVE132_DEFAULT_KRAUS_RANK = 64`, `WAVE132_KRAUS_LAMBDA_MIN = 0.05`, `WAVE132_KRAUS_LAMBDA_MAX = 0.40`, `WAVE132_KRAUS_QUARTIC_SCALE = 0.25`).
- `src/qdlblocks_jax/wave132_eval_and_autopsy.py`: `WAVE132_EVAL_CHUNK_TOKENS = 128`.
- `scripts/run_wave132_768w_kraus_bath.py`: `WAVE132_G1_TOKENS = 525_000_000`, `WAVE132_G2_TOKENS = 630_000_000`, `WAVE132_ARM_SHARDS = 9`, `WAVE132_COOLDOWN_FRAC = 0.65`, `WAVE132_SPARSE_WD = 0.001`.

---

## 4. Verification & Teardown Plan

1. Local verification: `pytest tests/test_wave132_768w_kraus_bath.py` (`0 skipped`) + `scripts/verify_agent_compliance.py` (`ALL 6 GATES PASSED`).
2. Provision `v6e-1` (`europe-west4-a` / `us-east5-a/b`), run TPU `pytest` (`4/4 PASS` including JAX end-to-end 2-head `CPLM` train+eval+autopsy), run `Arm G1` → `Arm G2` with Official `10.49M` `baseline` + `carry_kv` + 5-bucket/$R_{\text{PR}}$/`mean_g_1`/`mean_g_2` audit.
3. Harvest all JSONs + dashboard logs (`live_logs/` & `model_cards/`) and **delete `v6e-1` immediately**, confirming `0` active TPUs across all zones.

---

## 5. Operational Tooling & Script Identification

- **Existing Scripts Used**: `scripts/verify_agent_compliance.py`, `scripts/ast_signature_and_length_linter.py`, `scripts/monitor_colab_runs.py`.
- **`Build-Before-Launch` Scripts**: `scripts/run_wave132_768w_kraus_bath.py`.
- **`Nice-to-Have` Scripts**: `scripts/tpu_iso_ef_planner.py`, `scripts/compare_5bucket_autopsies.py`.
