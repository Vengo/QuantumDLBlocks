# EXPERIMENT_PLAN_148 — Wave 129 Decoupled Per-Group LR Sweep (`L0–L3`) & `900M` `< 3.280` Crossing-Point Diagnostic

## 1. Objective & Hypotheses
Wave 128 proved two major wins: full-width `10M x 1024` sign-trick sparse (`Arm D1: -44.5` mnats at `0.1660 EF`) and seamless sampled->full `flat_homodyne` (`Arm D2: 3.5697 baseline / 3.5320 carry_kv @ 0.2260 EF`), while exposing two sharp hypotheses:
1. **Per-group LR & BF16 ULP Starvation**: On `bf16` zero-state indexed SGD (`sparse_lr = 0.15`), once `|w| >= 0.06` (`half-ULP ~ 2.4e-4`), small rare-trigram gradients risk rounding to zero; simultaneously, `w_vocab` (`50,304 x 1024`, ~8% negative hit rate under sampling) and `muon_lr = 0.015` are likely under-heated at `330M` tokens.
2. **Compact Trunk Capacity Crossing (`~0.50–0.55 EF`)**: Running the Stage-1 winning LR recipe on `8L x d_real=1024`, `No-WY`, `EOS-BestFit`, `10M x 1024`, sampled->full `flat_homodyne` to **`900M` tokens (`~0.52 EF`)** directly tests whether compact `d_real = 1024` clears `< 3.280` `baseline` (`~4x` lower EF than `W125`'s `2.07 EF`) and maps the exact `EF -> Val CE` slope + sparse saturation curve.

## 2. Two-Stage Autonomous Protocol (Single `v6e-1` Session, ~2.2h Total, Auto-Delete on Finish)
- **Shared Architecture**: `8L x d_real=1024` (`d_c=512`), `No-WY`, `H=4x128r` `B1-poly` (`BQ=256, BK=512`), `3072r qt3_mlp`, direct real `8xVE`, `EOS-BestFit` doc packing, unified `10M x 1024` BF16 sign-trick table, unbiased sampled->full `flat_homodyne` (`K=4096` for `tau < 0.70`, full `50,304` for `tau >= 0.70`), `~0.19 EF` @ `330M`, `~0.52 EF` @ `900M`.
- **Stage 1 (`4 x 100M` tokens, `cd = 0.50 linear`, `4` shards, ~35–40 min)**:
  - **L0 (Control)**: `muon=0.015`, `head_root=0.01125`, `phase=0.090`, `povm/scalar=0.027`, `sparse_lr=0.15` (`raw_sgd`).
  - **L1 (Hot Head + Sparse)**: `muon=0.025`, `head_root=0.030`, `phase=0.150`, `povm/scalar=0.035`, `sparse_lr=0.80` (`raw_sgd`).
  - **L2 (Aggressive Speedrun)**: `muon=0.035`, `head_root=0.060`, `phase=0.220`, `povm/scalar=0.045`, `sparse_lr=2.00` (`raw_sgd`).
  - **L3 (Sign-SGD Sparse + Hot Head)**: `muon=0.025`, `head_root=0.030`, `phase=0.150`, `povm/scalar=0.035`, `sparse_lr=0.015` (`sign_sgd`, immune to BF16 ULP underflow!).
  - Logs Step-500 `nonzero_upd_frac = mean(after != before)` and `rms(sparse_table)` (strided `1/16` slice, zero FP32 OOM!).
- **Stage 2A (`w129_tuned_330m`, `330M`, `cd = 0.65 linear`, `7` shards, ~28 min)**: Exact apples-to-apples speedrun test vs `Arm D2` (`3.5697` / `3.5320`) with in-TPU Official `10.49M` `baseline` + `carry_kv` cert.
- **Stage 2B (`w129_crossing_900m`, `900M`, `cd = 0.65 linear`, `12` shards = `1.2B` tok, `0` overlap, ~70 min)**: Full capacity-crossing run with `Rep64K` + `table_rms` every `150M` tokens + in-TPU Official `10.49M` `baseline` + `carry_kv` cert.

## 3. Named Constants (Rule 7 Synchronized with `wave129_lr_and_sign_sparse.py` & `run_wave129_sweep_and_crossing.py`)
| Constant | Value | Rationale |
| --- | --- | --- |
| `WAVE129_SIGN_SPARSE_LR_DEFAULT` | `0.015` | Indexed `sign(grad)` step (`~30–60x` BF16 half-ULP at `|w| ~ 0.1`, decaying via `lr_mult`) |
| `WAVE129_SIGN_SPARSE_WD_DEFAULT` | `1.0e-3` | Gentle active-row decay bounding frequent bigrams under `sign_sgd` |
| `WAVE129_RAW_SPARSE_STEP_CLIP_HOT` | `0.25` | Raised per-occurrence clip for hot `L1/L2` raw SGD (`0.80 / 2.00`) |
| `WAVE129_SPARSE_RMS_STRIDE` | `16` | Strided `625K x 1024` RMS probe (`2.5 GB` peak, zero `40.96 GB` FP32 OOM) |
| `WAVE129_STAGE1_TOKENS` / `COOLDOWN` | `100M` / `0.50` | Fast ~9-min per-arm LR discrimination horizon |
| `WAVE129_STAGE2A_TOKENS` / `SHARDS` | `330M` / `7` | Exact sub-`0.23 EF` speedrun benchmark (`0` overlap) |
| `WAVE129_STAGE2B_TOKENS` / `SHARDS` | `900M` / `12` | `~0.52 EF` `< 3.280` crossing diagnostic (`1.2B` corpus, `0` overlap) |

## 4. Verification & Tooling (Section 5)
- **Existing Scripts Used**: `scripts/ast_signature_and_length_linter.py`, `scripts/verify_agent_compliance.py`.
- **`Build-Before-Launch` Scripts**: `scripts/run_wave129_sweep_and_crossing.py` (autonomous Stage-1 selection -> Stage-2A -> Stage-2B with Step-500 ULP diagnostic & in-TPU Official `10.49M` cert).
- **`Nice-to-Have` Scripts**: `scripts/plot_ef_pareto.py` (automated `EF -> Val CE` curve fitting across Wave 125–129).
