# EXPERIMENT_PLAN_160: Wave 141 — Full `Canon-ABCDE` (`P1`), `G1` Low-Rank Gated Attention (`P2`), & Auto-Branch `P3` (`P1+P2` or `n=2` Exact Birkhoff `mHC`) (`<= 0.225 EF`)

**Wave:** `W141` | **North Star:** `< 3.280` Official `10.49M` FineWeb Shard-0 Val CE (`kjj0/fineweb10B-gpt2`) in `< 39s` on `8×H100` (`<= 0.225` exact Strat-HT EF; logging BOTH `strat_ht_ef` and `all_in_ef` including `MTP + Walsh + CPLM + Canon + G1 + mHC`)
**Anchor Base:** Wave 140 `Arm O3_B_O1` (`w140_o3b_anvil2_cautious_wd1p5x`: `8L × d_real = 768`, `mlp = 1536r (qt3_all_int8)`, `No-WY`, `SSSL W=256`, `2:1` Local GQA, `tau_full = 0.96`, `128`-lane `Engram-L2` `(256, 128, 128, 256)` + `norm_invar_fusion = True` + `Canon-A/C/E` + `ANVIL2` Update-Cautious WD `1.5×` (`u_b * p > 0`, `wd_eff = 0.015`), `4H (0,1,2,3) + Walsh-128 + Purity`, `t+2` MTP, `cd = 0.65 linear`, `sparse_min_mult = 0.30`, `235.28 MF/tok` Strat-HT / `243.13 MF/tok` all-in, `956M` tok @ `0.2249` Strat-HT EF / `0.2324` all-in EF -> Official `10.49M` **`3.372528` `baseline` / `3.343397` `carry_kv`**, projected `8×H100` `85M`-row `3.3524 / 3.3182`).
**Hardware & Cost Guardrails:** Single GCP `v6e-1` session (`europe-west4-a` / `us-east5-a/b`), `<= 4.2h` hard session cap, `<= 29.0 GiB` Peak HBM guardrail, `\$0` HF FineWeb shard downloads (`12` shards for `0` overlap), detached `nohup` TPU execution, unconditional `v6e-1` deletion verified across all zones on completion/error.

---

## 1. Hypotheses & 3-Arm Plan (`Exact 0.2250 ± 0.002` Strat-HT EF)

1. **Arm P1 (`w141_p1_canon_abcde` — Full Allen-Zhu `Canon-ABCDE` on `O3_B_O1`, `~954M` tok, `235.81 MF/tok`, `+0.22%` EF):**
   - *Hypothesis:* Extending `O3_B_O1`'s winning `Canon-A/C/E2` (`-4.36m`) to all remaining high-leverage sites — **`Canon-B`** (`Q`: `512d`, `K`/`V`: `256d` local / `512d` global post-projection, pre-RoPE/GQA-repeat), **`Canon-D`** (`1536r` post-`W_up` pre-`QuadKerr` in all 8 layers), and **`Canon-E0`** (`384d` gated `x0` Engram output) — yields further local compositional mixing for only `+0.525 MF/tok`.
   - *Guardrails:* All zero-initialized (`0.0`, `fp32`), `100%` Gate-G4 linear, strictly `<BOS>`-masked via `doc_id[t-j] == doc_id[t]`, routed to `1×` `adam_lr = 4.5e-4` (`0` WD). Extends `carry_kv` with `(B, 3, d)` pre-conv activation caches (`< 1 MB` total, reusing `prev_doc3`). Logs `w[1..3]` RMS at `A, B(Q/K/V), C, D, E0, E2`.

2. **Arm P2 (`w141_p2_g1_gated_b1poly` — NeurIPS 2025 Best Paper `G1` Low-Rank Elementwise Gate-G4 Gated Attention on `O3_B_O1`, `~948M` tok, `237.25 MF/tok`, `+0.84%` EF):**
   - *Hypothesis:* Adding a 100% Gate-G4 input-dependent elementwise multiplicative gate `g_attn = 2.0 * rational_sigmoid_01(W_g2 @ (W_g1 @ h_a) + b_g)` (rank `r = 32`, `768 -> 32 -> 512`, `1.97 MF/tok` across 8 layers, `W_g2 = 0`, `b_g = 0` so Step-0 `g_attn == 1.0`, routed to `1×` `adam_lr = 4.5e-4`, `0` WD) right before `W_o` suppresses attention sinks and sharpens `B1-poly` contextual routing with `0` new carry buffers. Logs per-layer `mean ± std(g_attn)` and `[min, max]`.

3. **Arm P3 (`w141_p3_auto_branch` — Automatic Conditional 3rd Arm at Exact `0.2250` Strat-HT EF):**
   - **Branch A (`P3_A`: Stack `P1 + P2`, `~946M` tok):** Triggered if BOTH `P1` and `P2` beat `W140 O3_B_O1` (`3.372528` `baseline` OR `3.343397` `carry_kv`) by `>= 2.0` mnats without regressing the other metric by `> 1.5` mnats.
   - **Branch B (`P3_B_{O3,P1,P2}`: DeepSeek `n = 2` Exact Birkhoff `mHC` Hyper-Connections on Winner of `{O3_B_O1, P1, P2}`, `+0.37 MF/tok`):** Maintains `X ∈ R^{B×T×2×768}` initialized as `[x0, x0]`, applies `N1` RMS-invar `L2` Engram + `Canon-E2` on stream 0, and at all `16` Attn/MLP sites computes `h_m = rms_norm(0.5*(X0+X1))` -> normalized convex read `w_pre`, exact Birkhoff `2×2` doubly-stochastic mixing `alpha = rat_sig(W_res @ h_m + b_res)` (`b_res` init `-3.0`, spectral norm `<= 1`, `0` Sinkhorn iters, `0` `exp`), write `w_post = 2*rat_sig(W_post @ h_m + b_post)` (`b_post = 0` -> `[1, 1]`), and learned convex readout combine (`0` new carry buffers; all `mHC` params routed to `1×` `adam_lr = 4.5e-4`, `0` WD).

---

## 2. Named Constants (Rule 7 Synchronization)

Declared at top-of-file in `src/qdlblocks_jax/wave141_canon_g1_and_mhc.py`, `src/qdlblocks_jax/wave141_eval_and_autopsy.py`, and `scripts/run_wave141_canon_g1_mhc_suite.py`:
- `WAVE141_G1_BOTTLENECK_RANK = 32` (`768 -> 32 -> 512`, `1.966 MF/tok` across 8 layers).
- `WAVE141_MHC_STREAMS = 2`, `WAVE141_MHC_RES_BIAS_INIT = -3.0` (`rational_sigmoid_01(-3.0) ≈ 0.0257`, near-identity exact Birkhoff `2×2` mixing).
- `WAVE141_O3_ANCHOR_BASELINE_CE = 3.372528`, `WAVE141_O3_ANCHOR_CARRY_CE = 3.343397`, `WAVE141_STACK_MIN_GAIN = 0.0020`, `WAVE141_STACK_MAX_REGRESS = 0.0015`.
- `WAVE141_TARGET_STRAT_HT_EF = 0.2250`, `WAVE141_PREFLIGHT_MAX_HBM_GIB = 29.0`, `WAVE141_MAX_WALL_HOURS = 4.2`, `WAVE141_MAX_SHARDS_CAP = 12`.

---

## 3. Verification & Operational Tooling (Section 5)
- **Existing Scripts Used:** `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`.
- **`Build-Before-Launch` Script:** [`scripts/run_wave141_canon_g1_mhc_suite.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave141_canon_g1_mhc_suite.py).
- **Testing:** Local & live TPU `pytest tests/test_wave141_canon_g1_and_mhc.py` verifying zero-init Step-0 identity for `Canon-B/D/E0` and `G1` (`g_attn == 1.0`), exact `0.0` `<BOS>` leakage for `Canon-ABCDE`, exact Birkhoff `2×2` doubly-stochastic bounds (`alpha ∈ (0, 1)`, row/col sums `== 1.0`), `1×` `sparse_gate_proj` routing for all `canon_*`, `g1_*`, and `mhc_*` weights, `< 2e-5` (local) / `< 1.5e-3` (full global half-key) `2×32` vs `1×64` `carry_kv` parity across `P1`, `P2`, `P3_A`, and `P3_B`, and exact `0.2250 ± 0.002` Strat-HT EF budgets, plus `AST --strict` and `ALL 6 GATES PASSED`.
- **`Nice-to-Have` Scripts (Logged in `scripts/TOOLING_BACKLOG.md`):** `scripts/tpu_v6e_lifecycle.py` and `scripts/speedrun_pareto_report.py`.
