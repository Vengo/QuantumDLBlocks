# EXPERIMENT_PLAN_159: Wave 140 — Causal `k=4` `Canon` Convolutions (`O1`), Dual-View Multi-Hash `Engram` (`O2`), & Auto-Branch `O3` (`<= 0.225 EF`)

**Wave:** `W140` | **North Star:** `< 3.280` Official `10.49M` FineWeb Shard-0 Val CE (`kjj0/fineweb10B-gpt2`) in `< 39s` on `8×H100` (`<= 0.225` exact Strat-HT EF)
**Anchor Base:** Wave 139 `Arm N1` (`w139_n1_engram_l2_norm_invar`: `8L × d_real = 768`, `mlp = 1536r (qt3_all_int8)`, `No-WY`, `SSSL W=256`, `2:1` Local GQA, `tau_full = 0.96`, `128`-lane `Engram-L2` `(256, 128, 128, 256)` + `norm_invar_fusion = True` + `1×` `adam_lr = 4.5e-4` on all sparse gates, `4H (0,1,2,3) + Walsh-128 + Purity`, `t+2` MTP, `ANVIL2`, `cd = 0.65 linear`, `sparse_min_mult = 0.30`, `234.98 MF/tok`, `958M` tok @ `0.2251` EF -> Official `10.49M` **`3.380974` `baseline` / `3.350290` `carry_kv`**, `-30.68m` carry bonus, projected `8×H100` `85M`-row `3.3609 / 3.3251`).
**Hardware & Cost Guardrails:** Single GCP `v6e-1` session (`europe-west4-a` / `us-east5-a/b`), `<= 4.2h` hard session cap, `<= 29.0 GiB` Peak HBM guardrail, `\$0` HF FineWeb shard downloads (up to `12` shards for `0` overlap), detached `nohup` TPU execution, unconditional `v6e-1` deletion verified across all zones on completion/error.

---

## 1. Hypotheses & 3-Arm Plan (`Exact 0.2250 ± 0.002` Strat-HT EF)

1. **Arm O1 (`w140_o1_canon_k4_engram_conv` — Gate-G4 `<BOS>`-Isolated Causal `k = 4` Depthwise Conv at Attn + MLP + `Engram-L2`, `~957M` tok, `235.28 MF/tok`, `0.2252` EF):**
   - *Hypothesis:* Adding zero-initialized residual causal depthwise 1D convolutions (`h_out = h + sum_{j=0}^{3} w[j] * shift_j(h)`, `w` init `0.0`, strictly `<BOS>`-masked via `doc_id[t-j] == doc_id[t]`) directly enriches local multi-token feature mixing before Attention (`Canon-A`, `8 × 768d`), before MLP (`Canon-C`, `8 × 768d`), and on the gated `L2` Engram output (`Canon-E`, `384d`, right before `N1`'s `norm_invar` fusion) for only `+0.304 MF/tok` (`+0.13%` EF).
   - *Optimizer Routing:* All `canon` weights (`~50K` params, `fp32`) route to `1×` base `adam_lr = 4.5e-4` (`0` WD) — never `60×` scalar LR and never `ANVIL2` Stiefel-Muon.
   - *Carry Parity:* `carry_kv` maintains `(B, 3, D)` pre-conv activation buffers (`< 1 MB` total, reusing `prev_doc3`) for exact chunk-boundary parity (`< 2e-5` local / `< 1.5e-3` full global half-key). Logs final RMS of `w[1..3]` at `Canon-A`, `Canon-C`, and `Canon-E`.

2. **Arm O2 (`w140_o2_dual_case_multihash` — Dual-View Case-Sensitive + Case-Canon Multi-Hash Engram on `N1`, `958M` tok, `234.98 MF/tok`, `0.2251` EF, `0` Extra FLOPs, Exact `20.43 GB` Iso-HBM):**
   - *Hypothesis:* Keeping `N1`'s exact winning 2-stage `x0 + L2` sites (`norm_invar_fusion = True`, zero `L4` injection) and full `256d` total width on `bi` and `skip`, while splitting each `256d` order into two `128`-lane-aligned (`0%` TPU padding) independent-prime views (`6 × 13.3M × 128 = 20.43 GB` exact iso-HBM):
     - **Stage 1 (`x0`, `[0..383]`):** `bi_raw (128d, case-sensitive)` + `bi_canon (128d, 10,795-folded)` + `tri_canon (128d, 10,795-folded)`.
     - **Stage 2 (`L2`, `[384..767]`):** `4g_canon (128d, 10,795-folded)` + `skip_raw (128d, case-sensitive)` + `skip_canon (128d, 10,795-folded)`.
     Gives `bi` and `skip` `K = 2` independent hashes (cutting hash collisions on all tokens) AND restores proper-noun / capitalization signal (`"Apple"` vs `"apple"`, `"US"` vs `"us"`) with `6` independent uncapped `in_lambda` and per-token gates (`1×` `adam_lr = 4.5e-4`) and zero new carry arrays beyond `prev_tok3`.

3. **Arm O3 (`w140_o3_auto_branch` — Automatic Conditional 3rd Arm at Exact `0.2250` Strat-HT EF):**
   - **Branch A (`O3_A`: Stack `O1 + O2`):** Triggered if BOTH `O1` and `O2` beat `W139 N1` (`3.380974` `baseline` OR `3.350290` `carry_kv`) by `>= 2.0` mnats without regressing the other metric by `> 1.5` mnats.
   - **Branch B (`O3_B`: `ANVIL2` Update-Cautious WD `1.5×` on Best of `{N1, O1, O2}`):** Otherwise, takes the best base from `{N1, O1, O2}` and enables Gate-G4 update-aligned cautious weight decay (`jnp.where(u_b * p > 0, 1.5 * wd * p, 0.0)`, `wd_eff = 0.015`, `0` extra FLOPs).

---

## 2. Named Constants (Rule 7 Synchronization)

Declared at top-of-file in `src/qdlblocks_jax/wave140_canon_and_dual_engram.py`, `src/qdlblocks_jax/wave140_eval_and_autopsy.py`, and `scripts/run_wave140_canon_and_dual_suite.py`:
- `WAVE140_CANON_K = 4` (causal depthwise conv kernel width `j ∈ {0, 1, 2, 3}`, zero-init `w = 0.0`).
- `WAVE140_DUAL6_DIMS_768 = (128, 128, 128, 128, 128, 128)` (`6 × 128d`, `100%` `128`-lane TPU-aligned, `20.43 GB` iso-HBM).
- Overflow-free int32 hash/sign primes (`<= 42,500`) for case-sensitive `bi_raw` and `skip_raw` (distinct from `bi_canon`/`skip_canon` for `K = 2` multi-hash independence):
  - `WAVE140_BIRAW_HASH_P1..P2 = (31259, 40577)`, `WAVE140_BIRAW_SIGN_P1..P2 = (27481, 35993)`.
  - `WAVE140_SKIPRAW_HASH_P1..P2 = (34613, 22871)`, `WAVE140_SKIPRAW_SIGN_P1..P2 = (28909, 41777)`.
- `WAVE140_CAUTIOUS_WD_MULT = 1.5` (`wd_eff = 0.015` when `wd_mode == "update_cautious_1p5x"`).
- `WAVE140_N1_ANCHOR_BASELINE_CE = 3.380974`, `WAVE140_N1_ANCHOR_CARRY_CE = 3.350290`, `WAVE140_STACK_MIN_GAIN = 0.0020`, `WAVE140_STACK_MAX_REGRESS = 0.0015`.
- `WAVE140_TARGET_STRAT_HT_EF = 0.2250`, `WAVE140_PREFLIGHT_MAX_HBM_GIB = 29.0`, `WAVE140_MAX_WALL_HOURS = 4.2`, `WAVE140_MAX_SHARDS_CAP = 12`.

---

## 3. Verification & Operational Tooling (Section 5)
- **Existing Scripts Used:** `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`.
- **`Build-Before-Launch` Script:** [`scripts/run_wave140_canon_and_dual_suite.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave140_canon_and_dual_suite.py).
- **Testing:** Local & live TPU `pytest tests/test_wave140_canon_and_dual_engram.py` verifying zero-init `Canon` Step-0 identity, exact `0.0` `<BOS>` leakage for `Canon-A/C/E`, `1×` `sparse_gate_proj` routing for all `canon_*` & 6-order gate weights, exact `0.0` `prev_tok3` dual6 hash continuity + distinct raw/canon hashes on lowercase & cased tokens, `update * param > 0` cautious WD masking (`1.5×`), `< 1.5e-3` `2×32` vs `1×64` `carry_kv` parity across `O1`, `O2`, and `O1+O2`, and exact `0.2250 ± 0.002` Strat-HT EF budgets, plus `AST --strict` and `ALL 6 GATES PASSED`.
- **`Nice-to-Have` Scripts (Logged in `scripts/TOOLING_BACKLOG.md`):** `scripts/tpu_v6e_lifecycle.py` and `scripts/speedrun_pareto_report.py`.
