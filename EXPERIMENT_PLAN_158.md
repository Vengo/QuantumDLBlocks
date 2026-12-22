# EXPERIMENT_PLAN_158: Wave 139 — RMS-Invariant `Engram-L2`, Gate-G4 Content-Context Bilinear Gating, & 3-Stage Multi-Depth `6×128d` Engram (`<= 0.225 EF`)

**Wave:** `W139` | **North Star:** `< 3.280` Official `10.49M` FineWeb Shard-0 Val CE (`kjj0/fineweb10B-gpt2`) in `< 39s` on `8×H100` (`<= 0.225` exact Strat-HT EF)
**Anchor Base:** Wave 138 `Arm M1` (`w138_m1_engram_l2_4order`: `8L × d_real = 768`, `mlp = 1536r (qt3_all_int8)`, `No-WY`, `SSSL W=256`, `2:1` Local GQA, `tau_full = 0.96`, `128`-lane `Engram-L2` `(256, 128, 128, 256)` + `1×` `adam_lr = 4.5e-4` on all sparse gates, `4H (0,1,2,3) + Walsh-128 + Purity`, `t+2` MTP, `ANVIL2`, `cd = 0.65 linear`, `sparse_min_mult = 0.30`, `234.98 MF/tok`, `958M` tok @ `0.2251` EF -> Official `10.49M` **`3.380806` `baseline` / `3.354848` `carry_kv`**, `-25.96m` carry bonus, projected `8×H100` `85M`-row `3.3607 / 3.3296`).
**Hardware & Cost Guardrails:** Single GCP `v6e-1` session (`europe-west4-a` / `us-east5-a/b`), `<= 4.2h` hard session cap, `<= 29.0 GiB` Peak HBM guardrail, `\$0` HF FineWeb shard downloads (up to `12` shards for `0` overlap), detached `nohup` TPU execution (immune to SSH blips), unconditional `v6e-1` deletion verified across all zones on completion/error.

---

## 1. Hypotheses & 3-Arm Plan (`Exact 0.2250 ± 0.002` Strat-HT EF)

1. **Arm N1 (`w139_n1_engram_l2_norm_invar` — RMS-Invariant `L2` Engram Fusion on `M1`, `958M` tok, `234.98 MF/tok`, `0.2251` EF, `0` extra FLOPs):**
   - *Hypothesis:* `W138 M2` (`-34.34m`) and `M3_C` (`-36.80m`) both ran `1×` gate LR without `Engram-L2` and kept the full `-36m` carry bonus, isolating `M1`'s narrowed carry bonus (`-25.96m`) directly to raw un-normalized `x = x + sp_l2` (`in_lam = 39.2 / 33.2`) right before global `L3` (`T = 2048`).
   - *Mechanism (100% Gate-G4 Pure, Zero `sqrt`):* Replace `x + sp_l2` with `x_out = rms_norm(x + sp_l2) * stop_gradient(rms(x))`, where `rms(x) = ms * rsqrt(ms)` (`ms = mean(x^2) + eps`). Keeps zero/unseen rows identically at `x` while strictly preserving residual RMS entering global `L3` (`T = 2048`) and carried `L3` KV caches.
   - *Diagnostic:* Log chunk-position NLL (`pos 0..255` vs. `pos 256..2047`) on BOTH Official `10.49M` `baseline` and `carry_kv`. Target: restore `-34m to -36m` carry bonus (`~3.344 carry_kv`).

2. **Arm N2 (`w139_n2_engram_content_gate` — DeepSeek Engram Gate-G4 Content-Context Bilinear Gating on `M1`, `~943M` tok, `~238.52 MF/tok`, `0.2250` EF):**
   - *Hypothesis:* Context-only gating (`W_g @ h_ctx`) cannot detect when a hashed n-gram bucket suffers a **hash collision** or polysemous sense mismatch. Letting the gate directly compare a contextual query `q_o = W_{q,o} @ rms_norm(h_ctx)` (`1×` `adam_lr = 4.5e-4`) against the retrieved sparse vector `e_sp_o` rejects collisions per token.
   - *Mechanism (100% Gate-G4 Pure):* For each order `o` (dim `d_o ∈ {128, 256}`), compute normalized cosine alignment `sim_o = <rms_norm(q_o), e_sp_o * rsqrt(mean(e_sp_o^2) + 1e-6)> / sqrt(d_o)` (exact `0.0` when `e_sp_o == 0`, precomputed `1/sqrt(d_o)` constant) and gate via `g_o = 0.2 + 1.6 * rational_sigmoid_01(beta_o * sim_o + W_{g,o} @ h_ctx + b_o)`. Logs per-order `mean ± std(sim_o)`, `beta_o`, `g_o`, and `in_lambda_o`.

3. **Arm N3 (`w139_n3_engram_3stage_6x128` — 3-Stage Multi-Depth Contextual Engram `6 × 128d` across `x0 + L1 + Post-Global L4`, exact `20.43 GB` iso-HBM, `0.2250` EF):**
   - *Hypothesis:* Re-partitioning the exact `20.43 GB` (`768d`) iso-HBM into **`6` strictly `128`-lane-aligned (`0%` TPU padding) `13.3M × 128` tables** unlocks post-global (`L4`) document-contextualized n-gram disambiguation with **zero new carry arrays beyond `prev_tok3` / `prev_doc3`**:
     - **Stage 1 (`x0`, `[0..255]`):** `bigram (128d)` + `trigram (128d)` gated on `x0_base`.
     - **Stage 2 (`L1`, post-`L0` local attn `idx_l == 0`, `[256..511]`):** `4-gram (128d)` + `skip-1 (x_{t-2}, x_t) (128d)` gated on local `h_L1`.
     - **Stage 3 (`L4`, post-`L3` GLOBAL `T = 2048` attn `idx_l == 3`, `[512..767]`):** independent-hash-seed **`L4-trigram (128d)`** + **`skip-2 (x_{t-3}, x_t) (128d)`** gated on globally contextualized `h_L4`.
   - *Auto-Inherit Winners:* Automatically enables `N1`'s RMS-invariant fusion if `N1` beats `M1` `carry_kv` (`3.354848`) by `>= 3.0m` without hurting `baseline` (`3.380806`) by `> 1.5m`, and automatically enables `N2`'s bilinear content-context gate if `N2` beats `M1` `baseline` by `>= 2.0m`.

---

## 2. Named Constants (Rule 7 Synchronization)

Declared at top-of-file in `src/qdlblocks_jax/wave139_engram_fusion_and_3stage.py`, `src/qdlblocks_jax/wave139_eval_and_autopsy.py`, and `scripts/run_wave139_engram_suite.py`:
- `WAVE139_ENGRAM6_DIMS_768 = (128, 128, 128, 128, 128, 128)` (`6 × 128d`, `100%` `128`-lane TPU-aligned, `20.43 GB` iso-HBM).
- `WAVE139_STAGE2_AFTER_LAYER_6 = 0` (`L1`, post-`L0`), `WAVE139_STAGE3_AFTER_LAYER_6 = 3` (`L4`, post-`L3` global `T = 2048`).
- `WAVE139_BILINEAR_EPS = 1.0e-6`, `WAVE139_BILINEAR_BETA_INIT = 1.0`, `WAVE139_EARLY_CHUNK_POS_CUTOFF = 256`.
- Overflow-free int32 hash/sign primes (`<= 42,500`) for Stage 3 (`L4-trigram` independent seed + `skip-2 (x_{t-3}, x_t)`):
  - `WAVE139_L4TRI_HASH_P1..P3 = (29173, 36821, 19457)`, `WAVE139_L4TRI_SIGN_P1..P3 = (33199, 21491, 41203)`.
  - `WAVE139_SKIP2_HASH_P1..P2 = (37561, 26177)`, `WAVE139_SKIP2_SIGN_P1..P2 = (23893, 39827)`.
- `WAVE139_M1_ANCHOR_BASELINE_CE = 3.380806`, `WAVE139_M1_ANCHOR_CARRY_CE = 3.354848`, `WAVE139_N1_INHERIT_CARRY_GAIN = 0.0030`, `WAVE139_N1_MAX_BASE_REGRESS = 0.0015`, `WAVE139_N2_INHERIT_BASE_GAIN = 0.0020`.
- `WAVE139_TARGET_STRAT_HT_EF = 0.2250`, `WAVE139_PREFLIGHT_MAX_HBM_GIB = 29.0`, `WAVE139_MAX_WALL_HOURS = 4.2`, `WAVE139_MAX_SHARDS_CAP = 12`.

---

## 3. Verification & Operational Tooling (Section 5)
- **Existing Scripts Used:** `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`.
- **`Build-Before-Launch` Script:** [`scripts/run_wave139_engram_suite.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave139_engram_suite.py).
- **Testing:** Local & live TPU `pytest tests/test_wave139_engram_fusion_and_3stage.py` verifying RMS-invariance (`rms_err < 1e-5` and exact `0.0` delta on zero rows), exact `0.0` bilinear `sim_o` on zero sparse vectors, `1×` `adam_lr` routing for all gate & bilinear `W_q` leaves, exact `0.0` `prev_tok3` 6-order hash continuity, `< 2e-5` (local) / `< 1e-3` (global half-key) `2×128` vs `1×256` `carry_kv` parity across `N1`, `N2`, and `N3`, and exact `0.2250 ± 0.002` Strat-HT EF budgets, plus `AST --strict` and `ALL 6 GATES PASSED`.
- **`Nice-to-Have` Scripts (Logged in `scripts/TOOLING_BACKLOG.md`):** `scripts/tpu_v6e_lifecycle.py` and `scripts/speedrun_pareto_report.py`.
