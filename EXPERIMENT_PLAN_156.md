# EXPERIMENT_PLAN_156: Wave 137 — Gate-G4 `E=8 Top-2 (512r)` MoE, `768w @ ~1B` LR+CD45 Retune, & Engram-L2 4-Order Split Sparse (`<= 0.225 EF`)

**Wave:** `W137` | **North Star:** `< 3.280` Official `10.49M` FineWeb Shard-0 Val CE (`kjj0/fineweb10B-gpt2`) in `< 39s` on `8×H100` (`<= 0.225` exact Strat-HT EF)
**Anchor Base:** Wave 136 `Arm K1` (`w136_k1_uncapped_split_sparse`: `8L × d_real = 768`, `mlp = 1536r`, `SSSL W=256`, `2:1` Local GQA, `tau_full = 0.96`, uncapped disjoint `13.3M × 384 × 2` split-sparse, `4H (0,1,2,3) + Walsh-128 + Purity`, `t+2` MTP, `ANVIL2`, `sparse_min_mult = 0.30`, `234.98 MF/tok`, `958M` tok @ `0.2251` EF -> Official `10.49M` **`3.392365` `baseline` / `3.356238` `carry_kv`**, projected `8×H100` `85M`-row `3.3723` / `3.3310`).
**Hardware & Cost Guardrails:** Single GCP `v6e-1` session (`europe-west4-a` / `us-east5-a/b`), `<= 4.5h` hard session cap, `<= 29.0 GiB` Peak HBM guardrail, `>= 120k tok/s` MoE pre-flight gate (benchmarking both `jax.lax.ragged_dot` and static capacity-buffered `einsum` `C = 1.25 * 2N / 8`, auto-picking the faster kernel), `\$0` HF FineWeb shard downloads (up to `14` shards for `0` overlap), unconditional `v6e-1` deletion verified across all zones on completion/error.

---

## 1. Hypotheses & 3-Arm Plan (`Exact 0.2250 ± 0.002` Strat-HT EF)

1. **Arm L1 (`w137_l1_moe8_top2_512r` — Gate-G4 `E=8, Top-2 (512r)` Sparse MoE MLP on `K1`, `~1,139M` tok, `197.52 MF/tok`, `0.2250` EF):**
   - *Hypothesis:* Upgrading `K1`'s dense `1536r` MLP (`46.6%` of FLOPs/tok) to `E = 8` `QuadKerr` experts of `512r`, `Top-2` active (`1024r` active = `-37.45 MF/tok` net -> **`1,139M` tokens** across `13` HF shards @ `0.2250` EF) delivers **`2.67×` total MLP capacity (`4096r` vs `1536r`)** at only `~+0.5 GiB` HBM (`~24.8 GiB << 29.0 GiB`). Even if `v6e-1` MoE runs slower than INT8 `qt3_mlp`, grouped GEMM on `8×H100` runs at near-dense speed, so measuring exact `0.2250 EF` `E=8` MoE quality is high-value.
   - *100% Gate-G4 Algebraic Router (`0` `exp`/`softmax`):* `u = rational_sigmoid_01(W_r @ h)`, `s = u^2 + 1e-6`, Top-2 normalized weights `w_k = s_k / (s_1 + s_2)`, algebraic load-balance loss `0.01 * 8 * sum_e(f_e * P_e)`.
   - *Pre-Flight Kernel Race:* Benchmark `jax.lax.ragged_dot` vs static capacity-buffered Token-Choice `einsum` (`C = ceil(1.25 * 2 * N / 8)`, MXU-aligned `1280` at `N=4096`) at `(mb=2, T=2048, ga=16, samp=True)`, auto-selecting whichever is faster on `v6e-1` (`>= 120k tok/s` & `<= 29.0 GiB` HBM; eval always uses exact `ragged_dot` with `0` dropped tokens for `< 2e-5` `carry_kv` parity).

2. **Arm L2 (`w137_l2_768w_lr_cd45_retune` — Clean 1-Var `768w @ ~1B` Optimizer & Cooldown Retune on `K1`, `958M` tok, `234.98 MF/tok`, `0.2251` EF):**
   - *Hypothesis:* Our LRs (`muon=0.015`, `head_root=0.01125`, `sparse_lr=0.15`) and `cd = 0.65` haven't been retuned since Wave 129 (`1024w @ 100M`), and `K1`'s `384d` split tables dipped `sp_rms` (`0.0631 -> 0.0529/0.0569`). Retuning on exact `W136 K1` (`0` extra FLOPs):
     - `muon_lr: 0.015 -> 0.018` (`+20%`), `head_root_lr: 0.01125 -> 0.0135` (`+20%`), `phase_lr = 0.090` unchanged.
     - `wsd_cooldown_frac: 0.65 -> 0.45` (holds peak LR through `tau = 0.55` = `527M` tok while keeping `431M` cooldown tokens).
     - `sparse_lr: 0.15 -> 0.30` (`sparse_min_mult = 0.30`, `sparse_per_hit_wd = 0.001`, `sparse_step_clip = 0.15`).

3. **Arm L3 (`w137_l3_engram_l2_4order_sparse` — Engram-Style `L2` Context-Gated 4-Order Split Sparse on `K1`, `958M` tok, `234.98 MF/tok`, `0.2251` EF):**
   - *Wall-Clock Gate:* Run if elapsed TPU session time `<= 3.1h` after `L1` and `L2` (skip cleanly only if near `4.5h` hard cap).
   - *Hypothesis:* Splitting the exact same `20.43 GB` HBM (`10.214B` params, `0` extra dense FLOPs) into **`4` disjoint TPU `128`-lane-aligned `13.3M` tables (`WAVE137_ENGRAM4_DIMS_768 = (256, 128, 128, 256)`)** separates lexical lookup from contextualized disambiguation while eliminating the `1.33×` `T(8,128)` TPU padding (`192 -> 256`, which triggered XLA remat copies at `47.69G` in raw `192d`):
     - **At `x0` (channels `[0..383]`):** `bigram (256d)` + `trigram (128d)` gated on `x0_base` via uncapped `in_lambda_{bi,tri} * (0.2 + 1.6 * rat_sig)`.
     - **At `L2` (post-2nd-layer `idx_l == 1`, channels `[384..767]`, DeepSeek Engram style):** **`4-gram (128d)` + `skip-bigram (256d)`** injected into residual `x` and gated on contextualized `h_L2 = rms_norm(x)` via `in_lambda_{4g,skip} * (0.2 + 1.6 * rat_sig(W_l2 @ h_L2 + b_l2))`.
   - Extend `carry_kv` state to `prev_tok3` / `prev_doc3` (`(B, 3)`) and verify `< 2e-5` `2×128` vs `1×256` parity in `pytest`. Log per-order `in_lambda`, `mean ± std(g)`, and `sp_rms`.

---

## 2. Named Constants (Rule 7 Synchronization)

Declared at top-of-file in `src/qdlblocks_jax/wave137_moe8_and_engram.py` and `scripts/run_wave137_moe8_retune_engram.py`:
- `WAVE137_MOE_NUM_EXPERTS = 8`, `WAVE137_MOE_TOP_K = 2`, `WAVE137_MOE_EXPERT_DIM = 512`, `WAVE137_MOE_CAP_FACTOR = 1.25`, `WAVE137_MOE_LB_COEFF = 0.01`, `WAVE137_VALID_MOE_DISPATCH = ("ragged_dot", "static_einsum")`.
- `WAVE137_L2_MUON_LR = 0.018`, `WAVE137_L2_HEAD_ROOT_LR = 0.0135`, `WAVE137_L2_PHASE_LR = 0.090`, `WAVE137_L2_SPARSE_LR = 0.30`, `WAVE137_L2_SPARSE_CLIP = 0.15`, `WAVE137_L2_COOLDOWN_FRAC = 0.45`.
- Overflow-free int32 primes (`<= 42,500`): `WAVE137_4G_HASH_P1..P4 = (34843, 22777, 39133, 17389)`, `WAVE137_4G_SIGN_P1..P4 = (25409, 31957, 14741, 40507)`, `WAVE137_SKIP_HASH_P1..P2 = (38219, 24593)`, `WAVE137_SKIP_SIGN_P1..P2 = (28901, 18457)`.
- `WAVE137_ENGRAM_INJECT_AFTER_LAYER = 1` (post-2nd-layer `L0, L1` -> into `L2`), `WAVE137_ENGRAM4_DIMS_768 = (256, 128, 128, 256)` (`128`-lane TPU-aligned `20.43 GB` iso-HBM).
- `WAVE137_TARGET_STRAT_HT_EF = 0.2250`, `WAVE137_PREFLIGHT_MAX_HBM_GIB = 29.0`, `WAVE137_MOE_MIN_TPS = 120_000.0`, `WAVE137_MAX_WALL_HOURS = 4.5`, `WAVE137_L3_MAX_ELAPSED_HOURS = 3.1`, `WAVE137_MAX_SHARDS_CAP = 14`.

---

## 3. Verification & Operational Tooling (Section 5)
- **Existing Scripts Used:** `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`, `scripts/run_wave136_moe_and_sparse.py` (frozen reference).
- **`Build-Before-Launch` Script:** [`scripts/run_wave137_moe8_retune_engram.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave137_moe8_retune_engram.py).
- **Testing:** Local `pytest tests/test_wave137_moe8_and_engram.py` + `AST --strict` + `ALL 6 GATES PASSED`, followed by live TPU `pytest` (`E=8` both `ragged_dot` & `static_einsum`, `L2` LR/CD45 spec, and `L3` Engram 4-order `prev_tok3` `< 2e-5` `2×128` vs `1×256` `carry_kv` parity) prior to launching arms.
- **`Nice-to-Have` Scripts (Logged in `scripts/TOOLING_BACKLOG.md`):** `scripts/tpu_v6e_lifecycle.py` and `scripts/speedrun_pareto_report.py`.
