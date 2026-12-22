# EXPERIMENT_PLAN_157: Wave 138 — `128`-Lane `Engram-L2` 4-Order Sparse, Leak-Free Quadrature `TST` (`s=2 → s=1`) + Decoupled `CPLM` Plateau, & `1×` Split-Gate LR (`<= 0.225 EF`)

**Wave:** `W138` | **North Star:** `< 3.280` Official `10.49M` FineWeb Shard-0 Val CE (`kjj0/fineweb10B-gpt2`) in `< 39s` on `8×H100` (`<= 0.225` exact Strat-HT EF)
**Anchor Base:** Wave 136 `Arm K1` (`w136_k1_uncapped_split_sparse`: `8L × d_real = 768`, `mlp = 1536r (qt3_mlp)`, `No-WY`, `SSSL W=256`, `2:1` Local GQA, `tau_full = 0.96`, uncapped disjoint `13.3M × 384 × 2` split-sparse, `4H (0,1,2,3) + Walsh-128 + Purity`, `t+2` MTP, `ANVIL2`, `cd = 0.65 linear`, `sparse_min_mult = 0.30`, `234.98 MF/tok`, `958M` tok @ `0.2251` EF -> Official `10.49M` **`3.392365` `baseline` / `3.356238` `carry_kv`**, `vocab_only_ce = 3.6108`, `CPLM = +213.7m`, projected `8×H100` `85M`-row `3.3723` / `3.3310`).
**Hardware & Cost Guardrails:** Single GCP `v6e-1` session (`europe-west4-a` / `us-east5-a/b`), `<= 4.2h` hard session cap, `<= 29.0 GiB` Peak HBM guardrail, `\$0` HF FineWeb shard downloads (up to `16` shards for `0` overlap), unconditional `v6e-1` deletion verified across all zones on completion/error.

---

## 1. Hypotheses & 3-Arm Plan (`Exact 0.2250 ± 0.002` Strat-HT EF)

1. **Arm M1 (`w138_m1_engram_l2_4order` — Live-Verified `128`-Lane `Engram-L2` 4-Order Split Sparse + `1×` Gate LR on `K1`, `958M` tok, `234.98 MF/tok`, `0.2251` EF):**
   - *Hypothesis:* Re-partitioning the exact same `20.43 GB` iso-HBM (`0` extra dense FLOPs) into four TPU `128`-lane-aligned disjoint `13.3M` tables (`WAVE137_ENGRAM4_DIMS_768 = (256, 128, 128, 256)`: `bi=256, tri=128` at `x0` `[0..383]`; `4g=128, skip=256` gated on contextualized `h_L2` after layer `1` into `[384..767]`, live-verified in W137 at `20.61 GiB` HBM / `267k tok/s`) separates lexical lookup from contextualized disambiguation. Routing `sparse_gate.{weight,bias}` and `engram_l2_gate.{weight,bias}` to **`1×` base `adam_lr = 4.5e-4`** (instead of `60×` scalar `0.027`) keeps `g_bi / g_tri / g_4g / g_skip` modulating smoothly inside `(0.2, 1.8)` instead of pinning at `1.80`, while `in_lambda_*` remains in `scalar` (`0.027`).

2. **Arm M2 (`w138_m2_quad_tst_decoupled_cplm` — Leak-Free Quadrature `TST` `s = 2 → s = 1 @ tau = 0.35` + Decoupled `CPLM` Plateau on `K1`, `1,143M` tok, `196.79 MF/tok`, `0.2250` EF):**
   - *Hypothesis:* 3090 Pass 7 `SR-7b` proved leak-free Quadrature `TST` (`s = 2 → s = 1 @ tau = 0.35`) beat `W136 K1`'s `13.3M`-row `vocab_only_ce` (`3.6108`) by `-6.2m` (`3.6046`) even on `6M` rows (`-14.3m` row-adjusted) at `+19.2%` higher throughput, with its ONLY drag (`+33.7m` on `copy_delta`) caused by `copy_head` waking up cold directly into cooldown at `tau = 0.35`.
   - *Exact TPU-Aligned Leak-Free `s = 2` Formulation:*
     - Token-level `read_in`, `split2_x0` (or `engram4_x0_l2`) with `1×` `adam_lr` on `gate_proj`, and `8×VE` run first on all `T` tokens.
     - Exact real skew-symmetric `90°` quadrature operator `J(v) = (-v_1, v_0, -v_3, v_2, ...)` (`<v, Jv> == 0`, `||Jv|| == ||v||`) pairs adjacent same-doc tokens into exact power-of-2 Pallas-aligned `T_sup = T // 2` (`256 / 512 / 1024`) super-tokens: `x_sup[t] = (x_a + J(x_b)) / sqrt(2)` (strictly `<BOS>`-isolated: cross-doc pairs output `x_b` only, zero prior-doc leakage), with traced random parity `offset ∈ {0, 1}` per step (single compiled XLA executable!).
     - Uses stride-`2` RoPE (`pos = 2*t`), halved local attention windows (`W // 2`), and supervises strictly future causal targets: identity readout predicts `y_p1 = x[i1 + 1]` and `mtp_unitary` predicts `y_p2 = x[i1 + 2]` (`0.5 * (L_p1 + L_p2)`, `1.0×` readout FLOPs per real token while halving trunk `MLP + QKV/O` and quartering `Attn Core`).
     - Switches cleanly to standard `s = 1` AR (`+ 4H CPLM + Walsh-128`) at **`tau_tst = 0.35`**.
   - *Decoupled `CPLM` Schedule:* During `s = 2` (`tau < tau_tst`), `copy_head.*` (both `ANVIL2` `q_copy_proj/k_copy_proj` and `AdamW` gates/biases) are **completely frozen** (`copy_lr_mult = 0.0`, `copy_step` held at `0`). At `tau >= tau_tst`, `copy_head` wakes fresh at **`copy_lr_mult = 1.0` across `[0.35, 0.50]`**, then decays linearly `1.0 → 0.10` across `[0.50, 1.00]`.

3. **Arm M3 (`w138_m3_auto_branch` — Automatic Conditional 3rd Arm at Exact `0.2250` Strat-HT EF):**
   - **Branch A (`M1 + M2` Stack, `1,143M` tok @ `0.2250` EF, `14` shards):** Selected if BOTH `M1` beats `K1` (`3.392365`) by `>= 2.0m` AND `M2` beats `K1` by `>= 2.0m`. Stacks `Engram-L2 (256,128,128,256)` + `TST (tau_tst = 0.35)` + decoupled `CPLM` (`[0.35, 0.50]`).
   - **Branch B (`TST tau_tst = 0.45`, `1,210M` tok @ `0.2250` EF, `15` shards):** Else if `M2` beats `K1` by `>= 5.0m` AND `M2` `cplm_ce_gain_mnats >= 205.0` (`copy_delta <= -0.205`), pushes `tau_tst = 0.45` with decoupled `CPLM` plateau `[0.45, 0.58]` (`185.88 MF/tok`).
   - **Branch C (`TST tau_tst = 0.25` Joint Plateau Fallback, `1,083M` tok @ `0.2250` EF, `13` shards):** Otherwise, runs `M2` at `tau_tst = 0.25` with decoupled `CPLM` plateau `[0.25, 0.40]` (`10%` joint trunk+copy plateau `[0.25, 0.35]`, `207.70 MF/tok`).

---

## 2. Named Constants (Rule 7 Synchronization)

Declared at top-of-file in `src/qdlblocks_jax/wave138_quad_tst_and_decoupled_cplm.py` and `scripts/run_wave138_engram_and_quad_tst.py`:
- `WAVE138_INV_SQRT2 = 1.0 / sqrt(2.0)` (exact norm-preserving real quadrature pairing scale).
- `WAVE138_SPARSE_GATE_BASE_ADAM_LR = 4.5e-4` (`1×` base `adam_lr = povm_scalar_lr / 60`, replacing `60×` scalar LR on `sparse_gate.{weight,bias}` and `engram_l2_gate.{weight,bias}`).
- `WAVE138_TST_SWITCH_TAU_DEFAULT = 0.35`, `WAVE138_COPY_CD_START_DEFAULT = 0.50`, `WAVE138_COPY_MIN_LR_RATIO = 0.10`.
- `WAVE138_BRANCH_B_TST_TAU = 0.45`, `WAVE138_BRANCH_B_COPY_CD_START = 0.58`.
- `WAVE138_BRANCH_C_TST_TAU = 0.25`, `WAVE138_BRANCH_C_COPY_CD_START = 0.40`.
- `WAVE138_K1_ANCHOR_BASELINE_CE = 3.392365`, `WAVE138_AUTO_STACK_MIN_GAIN = 0.0020`, `WAVE138_AUTO_PUSH_MIN_GAIN = 0.0050`, `WAVE138_AUTO_COPY_GAIN_MIN_MNATS = 205.0`.
- `WAVE138_TARGET_STRAT_HT_EF = 0.2250`, `WAVE138_PREFLIGHT_MAX_HBM_GIB = 29.0`, `WAVE138_MAX_WALL_HOURS = 4.2`, `WAVE138_MAX_SHARDS_CAP = 16`.

---

## 3. Verification & Operational Tooling (Section 5)
- **Existing Scripts Used:** `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`, `src/qdlblocks_jax/wave137_eval_and_autopsy.py` (reused verbatim for `s = 1` Official `10.49M` `baseline` + `carry_kv` cert & 5-bucket autopsy, Rule 4).
- **`Build-Before-Launch` Script:** [`scripts/run_wave138_engram_and_quad_tst.py`](file:///home/festivity/agy/QuantumDLBlocks/scripts/run_wave138_engram_and_quad_tst.py).
- **Testing:** Local & live TPU `pytest tests/test_wave138_quad_tst_and_decoupled_cplm.py` verifying `tst_target_leak_max == 0.0`, `tst_bos_leak_max == 0.0`, `J` orthogonality/norm `< 1e-6`, `1×` `sparse_gate_proj` routing, bit-for-bit `copy_head` freeze during `s = 2`, and `0.2250 ± 0.002` Strat-HT EF budgets, plus `AST --strict` and `ALL 6 GATES PASSED`.
- **`Nice-to-Have` Scripts (Logged in `scripts/TOOLING_BACKLOG.md`):** `scripts/tpu_v6e_lifecycle.py` and `scripts/speedrun_pareto_report.py`.
