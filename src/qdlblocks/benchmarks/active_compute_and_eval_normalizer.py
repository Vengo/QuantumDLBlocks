"""Active Dense-Compute & Dual-Scale (`16K` vs. `10.49M`) Telemetry Normalizer.

Implements `Wave 85` / `EXPERIMENT_PLAN_106.md` (`Track A` / `Option 1`):
1. **Active Dense-Compute (`compute_tflops`) Normalization**:
   - Standardizes training compute accounting to $\\text{TFLOPs} = 6 N_{\\text{active\\_dense}} D / 10^{12}$,
     where $N_{\\text{active\\_dense}}$ counts **only parameters participating in dense per-token
     matrix multiplications** (`trunk_params + untied lm_head_params`), excluding sparse row-gather
     lookup tables (`nn.Embedding` / `nn.EmbeddingBag`: `wte_ket`, `ve_banks`, and
     `MultiHashBigramKetBank.tables`) that execute zero dense GEMM FLOPs per token.
   - Correctly preserves `active_dense_params_M == params_M` on weight-tied models where `wte.weight`
     is shared with `lm_head.weight` (since that parameter matrix *is* multiplied densely in `lm_head`).
2. **Homogeneous `16,384`-Token Screening Curve vs. `10,485,760`-Token Official Shard-0 Separation**:
   - Eliminates the artificial `+0.061..+0.086`-nat vertical spike at `x = 900M` caused by appending
     the post-run `10,485,760`-token Official `FineWeb` Shard-0 certification as a duplicate final-step
     `[Epoch 1.00 | Step S | 900.01M tok]` point inside the `16,384`-token `evals` trajectory.
   - Extracts `official_10m_val_ce`, `official_10m_val_ppl`, `official_10m_top1_acc`,
     `official_10m_milestones` (`100M / 300M / 600M / 900M` `◆` diamond markers), and
     `xray_soup_val_ce` cleanly across `_results.json`, `.log`, `ModelCard v1.0`, and SQLite.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch.nn as nn

FLOPS_PER_PARAM_TOKEN_FWD_BWD: float = 6.0
FINEWEB_PADDED_VOCAB_50304: int = 50_304
FINEWEB_VALID_LM_HEAD_ROWS: int = 50_257
DUPLICATE_STEP_OFFICIAL_JUMP_MIN_NATS: float = 0.025

OFFICIAL_SHARD0_LOG_RE = re.compile(
    r"^\[OFFICIAL_SHARD0_10M\s*\|\s*Step\s+(\d+)\s*\|\s*([\d.]+)M\s*tok"
    r"(?:\s*\|\s*T=(\d+))?\]\s*"
    r"Val CE:\s*([\d.]+)\s*\|\s*Val PPL:\s*([\d.]+)\s*\|\s*Top-1:\s*([\d.]+)%",
    flags=re.MULTILINE,
)
STDOUT_MILESTONE_OFFICIAL_RE = re.compile(
    r"\[MILESTONE\s+([\d.]+)M\s+OFFICIAL\s+10\.49M\s+SHARD-0[^\]]*\]\s*"
    r"Val CE\s*=\s*([\d.]+)\s*\|\s*PPL\s*=\s*([\d.]+)\s*\|\s*Top-1\s*=\s*([\d.]+)%",
    flags=re.IGNORECASE,
)
TRUNK_SUMMARY_RE = re.compile(r"([\d.]+)M\s+trunk\b", flags=re.IGNORECASE)
VE_SUMMARY_RE = re.compile(r"(?:\bve=(\d+)|_ve(\d+)\b)", flags=re.IGNORECASE)
WAVE_NUM_KEY_RE = re.compile(r"^w(\d+)", flags=re.IGNORECASE)


@dataclass(frozen=True)
class ActiveComputeBreakdown:
    """Exact decomposition of total storage parameters vs. active dense-matmul GEMM parameters."""

    total_params: int
    active_dense_params: int
    sparse_lookup_params: int
    trunk_dense_params: int
    lm_head_dense_params: int

    @property
    def total_params_m(self) -> float:
        return round(self.total_params / 1e6, 4)

    @property
    def active_dense_params_m(self) -> float:
        return round(self.active_dense_params / 1e6, 4)

    @property
    def sparse_lookup_params_m(self) -> float:
        return round(self.sparse_lookup_params / 1e6, 4)


def compute_active_dense_tflops(active_dense_params_m: float, tokens_m: float) -> float:
    """Compute forward+backward dense training TFLOPs (`6 * N_active_dense * D / 1e12`)."""
    return round(FLOPS_PER_PARAM_TOKEN_FWD_BWD * float(active_dense_params_m) * float(tokens_m), 4)


def count_active_dense_and_sparse_params(model: nn.Module) -> ActiveComputeBreakdown:
    """Count active per-token dense GEMM parameters vs. zero-matmul `nn.Embedding` lookup parameters.

    Parameters shared with any `nn.Linear` or non-embedding dense projection (weight-tied `lm_head`)
    are retained in `active_dense_params` because they participate in dense output-vocab GEMMs.
    """
    import torch.nn as nn

    embedding_param_ids: set[int] = set()
    dense_module_param_ids: set[int] = set()
    lm_head_param_ids: set[int] = set()

    for mod_name, mod in model.named_modules():
        if isinstance(mod, (nn.Embedding, nn.EmbeddingBag)):
            for p in mod.parameters(recurse=False):
                embedding_param_ids.add(id(p))
        else:
            for p_name, p in mod.named_parameters(recurse=False):
                full_name = f"{mod_name}.{p_name}".strip(".")
                low_name = full_name.lower()
                if any(tok in low_name for tok in ("hash_ket_bank.tables", "ve_banks.", "wte_ket.")):
                    embedding_param_ids.add(id(p))
                else:
                    dense_module_param_ids.add(id(p))
                    if "lm_head" in low_name or "vocab_proj" in low_name:
                        lm_head_param_ids.add(id(p))

    seen_ids: set[int] = set()
    total_params = 0
    sparse_lookup_params = 0
    active_dense_params = 0
    lm_head_dense_params = 0

    for p_name, p in model.named_parameters():
        pid = id(p)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        n = int(p.numel())
        total_params += n
        is_pure_sparse = (pid in embedding_param_ids) and (pid not in dense_module_param_ids)
        if is_pure_sparse:
            sparse_lookup_params += n
        else:
            active_dense_params += n
            if pid in lm_head_param_ids or "lm_head" in p_name.lower():
                lm_head_dense_params += n

    trunk_dense_params = max(0, active_dense_params - lm_head_dense_params)
    return ActiveComputeBreakdown(
        total_params=total_params,
        active_dense_params=active_dense_params,
        sparse_lookup_params=sparse_lookup_params,
        trunk_dense_params=trunk_dense_params,
        lm_head_dense_params=lm_head_dense_params,
    )


def _resolve_real_embed_dim(run_key: str, payload: dict[str, Any], arch_sec: dict[str, Any]) -> int:
    """Resolve real feature width `D_real` (`2 * d_complex` for complex Wave 79–85 Baton models)."""
    raw_d = int(payload.get("embed_dim") or arch_sec.get("embed_dim") or 0)
    arch_sum = str(payload.get("architecture_summary") or "")
    m_real = re.search(r"\bD=(\d+)", arch_sum)
    if m_real:
        return int(m_real.group(1))
    m_cplx = re.search(r"(?:_d(\d+)\b|\bd=(\d+))", f"{run_key} {arch_sum}")
    m_wave = WAVE_NUM_KEY_RE.match(run_key)
    wave_num = int(m_wave.group(1)) if m_wave else 0
    if raw_d >= 768:
        return raw_d
    if wave_num >= 79 and m_cplx:
        d_c = int(m_cplx.group(1) or m_cplx.group(2))
        return 2 * d_c if d_c <= 512 else d_c
    return raw_d if raw_d > 0 else 1024


def infer_active_dense_params_m(
    run_key: str,
    raw_payload: dict[str, Any] | None = None,
    model_card: dict[str, Any] | None = None,
) -> float:
    """Infer `active_dense_params_M` from explicit fields, `trunk_params`, or `architecture_summary`."""
    payload = dict(raw_payload or {})
    mc = dict(model_card or {})
    arch_sec = dict(mc.get("architecture") or {})

    explicit = payload.get("active_dense_params_M") or arch_sec.get("active_dense_params_M")
    if explicit is not None and float(explicit) > 0.0:
        return round(float(explicit), 4)

    total_m = float(payload.get("params_M") or arch_sec.get("params_M") or 10.5)
    real_d = _resolve_real_embed_dim(run_key, payload, arch_sec)
    lm_head_m = (FINEWEB_VALID_LM_HEAD_ROWS * real_d) / 1e6
    sparse_table_m = (FINEWEB_PADDED_VOCAB_50304 * real_d) / 1e6

    if payload.get("trunk_params") is not None and int(payload["trunk_params"]) > 0:
        return round((int(payload["trunk_params"]) / 1e6) + lm_head_m, 4)

    arch_sum = str(payload.get("architecture_summary") or payload.get("label") or "")
    m_trunk = TRUNK_SUMMARY_RE.search(arch_sum)
    if m_trunk:
        return round(float(m_trunk.group(1)) + lm_head_m, 4)

    m_ve = VE_SUMMARY_RE.search(f"{run_key} {arch_sum}")
    if m_ve:
        num_ve = int(m_ve.group(1) or m_ve.group(2) or 0)
        est = total_m - (1 + num_ve) * sparse_table_m
        if est >= 0.20 * total_m:
            return round(est, 4)

    m_wave = WAVE_NUM_KEY_RE.match(run_key)
    wave_num = int(m_wave.group(1)) if m_wave else 0
    if wave_num >= 79 and total_m > 2.15 * sparse_table_m:
        return round(total_m - sparse_table_m, 4)

    return round(total_m, 4)


def format_official_shard0_log_line(
    step: int,
    tokens_m: float,
    seq_len: int,
    val_ce: float,
    val_ppl: float,
    top1_acc: float,
) -> str:
    """Format a dedicated `[OFFICIAL_SHARD0_10M ...]` log line that never pollutes `EVAL_RE`."""
    return (
        f"[OFFICIAL_SHARD0_10M | Step {int(step)} | {float(tokens_m):.2f}M tok | T={int(seq_len)}] "
        f"Val CE: {float(val_ce):.4f} | Val PPL: {float(val_ppl):.2f} | Top-1: {float(top1_acc):.2f}%\n"
    )


def parse_official_shard0_lines(log_text: str, active_dense_params_m: float = 0.0) -> list[dict[str, Any]]:
    """Parse all `[OFFICIAL_SHARD0_10M ...]` and `[MILESTONE ... OFFICIAL 10.49M SHARD-0]` entries."""
    out: list[dict[str, Any]] = []
    seen_tok_buckets: set[int] = set()
    for m in OFFICIAL_SHARD0_LOG_RE.finditer(log_text or ""):
        st = int(m.group(1))
        tok_m = float(m.group(2))
        seq_t = int(m.group(3)) if m.group(3) else 1024
        v_ce = float(m.group(4))
        v_ppl = float(m.group(5))
        t1 = float(m.group(6))
        bucket = int(round(tok_m))
        seen_tok_buckets.add(bucket)
        out.append(
            {
                "step": st,
                "tokens_M": round(tok_m, 4),
                "seq_len": seq_t,
                "compute_tflops": compute_active_dense_tflops(active_dense_params_m, tok_m) if active_dense_params_m > 0 else 0.0,
                "val_ce": round(v_ce, 4),
                "val_ppl": round(v_ppl, 2),
                "top1_acc": round(t1, 2),
                "eval_scope": "official_10m",
            }
        )
    for m2 in STDOUT_MILESTONE_OFFICIAL_RE.finditer(log_text or ""):
        tok_m = float(m2.group(1))
        bucket = int(round(tok_m))
        if bucket in seen_tok_buckets:
            continue
        seen_tok_buckets.add(bucket)
        out.append(
            {
                "step": 0,
                "tokens_M": round(tok_m, 4),
                "seq_len": 1024,
                "compute_tflops": compute_active_dense_tflops(active_dense_params_m, tok_m) if active_dense_params_m > 0 else 0.0,
                "val_ce": round(float(m2.group(2)), 4),
                "val_ppl": round(float(m2.group(3)), 2),
                "top1_acc": round(float(m2.group(4)), 2),
                "eval_scope": "official_10m",
            }
        )
    out.sort(key=lambda d: (float(d.get("tokens_M") or 0.0), int(d.get("step") or 0)))
    return out


def split_homogeneous_trajectory_and_official_10m(
    evals: list[dict[str, Any]],
    raw_payload: dict[str, Any] | None = None,
    active_dense_params_m: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Separate `16K` screening trajectory points from any `10.49M` Official Shard-0 point.

    Detects both:
    1. Explicitly tagged `eval_scope == "official_10m"` / `eval_tokens >= 1_000_000` records, and
    2. Legacy untagged post-run `10.49M` records appended at an identical `step` (or within `0.05M`
       tokens at the end of a run) with a `+ΔCE >= 0.025`-nat domain/slice jump.
    """
    payload = dict(raw_payload or {})
    clean_evals: list[dict[str, Any]] = []
    official_rec: dict[str, Any] | None = None

    for raw_ev in evals or []:
        if not isinstance(raw_ev, dict) or raw_ev.get("val_ce") is None:
            continue
        ev = dict(raw_ev)
        tok_m = float(ev.get("tokens_M") or 0.0)
        if active_dense_params_m > 0.0 and tok_m >= 0.0:
            ev["compute_tflops"] = compute_active_dense_tflops(active_dense_params_m, tok_m)

        scope = str(ev.get("eval_scope") or "").lower()
        ev_tokens = int(ev.get("eval_tokens") or 0)
        if scope == "official_10m" or ev_tokens >= 1_000_000:
            official_rec = ev
            continue

        if clean_evals:
            prev = clean_evals[-1]
            same_step = int(ev.get("step") or 0) > 0 and int(ev.get("step") or 0) == int(prev.get("step") or 0)
            same_tok = tok_m > 10.0 and abs(tok_m - float(prev.get("tokens_M") or 0.0)) <= 0.05
            ce_jump = float(ev["val_ce"]) - float(prev["val_ce"])
            if (same_step or same_tok) and ce_jump >= DUPLICATE_STEP_OFFICIAL_JUMP_MIN_NATS:
                ev["eval_scope"] = "official_10m"
                official_rec = ev
                continue

        clean_evals.append(ev)

    if official_rec is None and payload.get("official_10m_val_ce") is not None:
        off_ce = float(payload["official_10m_val_ce"])
        off_ppl = float(payload.get("official_10m_val_ppl") or round(math.exp(min(20.0, off_ce)), 2))
        off_t1 = float(payload.get("official_10m_top1_acc") or 0.0)
        last_tok = float(clean_evals[-1]["tokens_M"]) if clean_evals else float(payload.get("target_tokens_M") or 0.0)
        last_step = int(clean_evals[-1]["step"]) if clean_evals else int(payload.get("current_step") or 0)
        official_rec = {
            "step": last_step,
            "tokens_M": round(last_tok, 4),
            "compute_tflops": compute_active_dense_tflops(active_dense_params_m, last_tok) if active_dense_params_m > 0 else 0.0,
            "val_ce": round(off_ce, 4),
            "val_ppl": round(off_ppl, 2),
            "top1_acc": round(off_t1, 2),
            "eval_scope": "official_10m",
        }

    return clean_evals, official_rec


def _load_wave_summary_enrichment(cache_dir: Path) -> dict[str, dict[str, Any]]:
    """Index `.cache/wave8*_summary.json` files by `run_key` to recover soup & milestone 10M certs."""
    by_key: dict[str, dict[str, Any]] = {}
    for p in sorted(cache_dir.glob("wave8*_summary.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(obj, dict) or not obj.get("run_key"):
            continue
        rk = str(obj["run_key"])
        info: dict[str, Any] = {}
        if obj.get("trunk_params"):
            info["trunk_params"] = int(obj["trunk_params"])
        off10 = obj.get("official_10m_shard0_t1024")
        if isinstance(off10, dict) and off10.get("official_shard0_val_ce") is not None:
            info["official_10m_val_ce"] = round(float(off10["official_shard0_val_ce"]), 4)
            info["official_10m_val_ppl"] = round(float(off10.get("official_shard0_val_ppl") or math.exp(float(off10["official_shard0_val_ce"]))), 2)
            info["official_10m_top1_acc"] = round(float(off10.get("official_shard0_top1_pct") or 0.0), 2)
        soup = obj.get("trajectory_soup")
        if isinstance(soup, dict) and isinstance(soup.get("winning_soup"), dict):
            ws = soup["winning_soup"]
            if ws.get("xray_val_ce") is not None:
                info["xray_soup_val_ce"] = round(float(ws["xray_val_ce"]), 4)
        milestones: list[dict[str, Any]] = []
        for m_item in obj.get("milestone_official_shard0_evals") or []:
            if not isinstance(m_item, dict):
                continue
            m_off = m_item.get("official_10m_shard0_t1024")
            if isinstance(m_off, dict) and m_off.get("official_shard0_val_ce") is not None:
                tok_m = float(m_item.get("actual_tokens_M") or m_item.get("milestone_tokens_M") or 0.0)
                milestones.append(
                    {
                        "step": 0,
                        "tokens_M": round(tok_m, 4),
                        "seq_len": int(m_off.get("eval_seq_len") or 1024),
                        "val_ce": round(float(m_off["official_shard0_val_ce"]), 4),
                        "val_ppl": round(float(m_off.get("official_shard0_val_ppl") or 0.0), 2),
                        "top1_acc": round(float(m_off.get("official_shard0_top1_pct") or 0.0), 2),
                        "eval_scope": "official_10m",
                    }
                )
        if milestones:
            info["official_10m_milestones"] = milestones
        by_key[rk] = info
    return by_key


def _repair_log_file_duplicate_final_eval(
    log_path: Path,
    official_rec: dict[str, Any] | None,
    seq_len: int,
) -> bool:
    """Rewrite any duplicate final-step `[Epoch ...]` + `-> Step ...` spike in `.log` into `[OFFICIAL_SHARD0_10M ...]`."""
    if not log_path.exists():
        return False
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    raw_lines = txt.splitlines()
    ep_indices: list[tuple[int, int, float]] = []
    for idx, ln in enumerate(raw_lines):
        m = re.match(r"^\[Epoch\s+[\d.]+\s*\|\s*Step\s+(\d+)\s*\|\s*[\d.]+M\s*tok[^\]]*\]\s*(?:Train CE:\s*[\d.]+\s*\|\s*)?Val CE:\s*([\d.]+)", ln.strip())
        if m:
            ep_indices.append((idx, int(m.group(1)), float(m.group(2))))

    changed = False
    drop_line_idxs: set[int] = set()
    replace_map: dict[int, str] = {}
    for k in range(1, len(ep_indices)):
        prev_idx, prev_step, prev_ce = ep_indices[k - 1]
        cur_idx, cur_step, cur_ce = ep_indices[k]
        if cur_step > 0 and cur_step == prev_step and (cur_ce - prev_ce) >= DUPLICATE_STEP_OFFICIAL_JUMP_MIN_NATS:
            tok_m_match = re.search(r"\|\s*([\d.]+)M\s*tok", raw_lines[cur_idx])
            ppl_match = re.search(r"Val PPL:\s*([\d.]+)", raw_lines[cur_idx])
            t1_match = re.search(r"Top-1:\s*([\d.]+)%", raw_lines[cur_idx])
            tok_m = float(tok_m_match.group(1)) if tok_m_match else 900.0
            v_ppl = float(ppl_match.group(1)) if ppl_match else round(math.exp(min(20.0, cur_ce)), 2)
            t1 = float(t1_match.group(1)) if t1_match else 0.0
            replace_map[cur_idx] = format_official_shard0_log_line(cur_step, tok_m, seq_len, cur_ce, v_ppl, t1).rstrip("\n")
            if cur_idx - 1 > prev_idx and f"Step {cur_step}/" in raw_lines[cur_idx - 1]:
                drop_line_idxs.add(cur_idx - 1)
            changed = True

    if not changed and official_rec is not None and "[OFFICIAL_SHARD0_10M" not in txt:
        off_line = format_official_shard0_log_line(
            int(official_rec.get("step") or 0),
            float(official_rec.get("tokens_M") or 0.0),
            seq_len,
            float(official_rec["val_ce"]),
            float(official_rec.get("val_ppl") or round(math.exp(min(20.0, float(official_rec["val_ce"]))), 2)),
            float(official_rec.get("top1_acc") or 0.0),
        ).rstrip("\n")
        comp_idx = next((i for i, ln in enumerate(raw_lines) if ln.strip().startswith("COMPLETED ")), None)
        if comp_idx is not None:
            raw_lines.insert(comp_idx, off_line)
        else:
            raw_lines.append(off_line)
        changed = True

    if changed:
        out_lines = [
            replace_map.get(i, ln)
            for i, ln in enumerate(raw_lines)
            if i not in drop_line_idxs
        ]
        log_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return changed


def normalize_run_artifacts_in_place(
    live_logs_dir: Path,
    model_cards_dir: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    """Normalize all `*_results.json` and `.log` files in `live_logs_dir` and return an audit report."""
    summary_map = _load_wave_summary_enrichment(cache_dir)
    updated_results = 0
    repaired_logs = 0
    official_runs: dict[str, dict[str, Any]] = {}

    for res_path in sorted(live_logs_dir.glob("*_results.json")):
        run_key = res_path.name[: -len("_results.json")]
        try:
            raw = json.loads(res_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue

        mc_path = model_cards_dir / f"{run_key}.json"
        mc: dict[str, Any] = {}
        if mc_path.exists():
            try:
                mc = json.loads(mc_path.read_text(encoding="utf-8"))
            except Exception:
                mc = {}

        enrich = summary_map.get(run_key, {})
        if enrich.get("trunk_params") and not raw.get("trunk_params"):
            raw["trunk_params"] = enrich["trunk_params"]

        active_m = infer_active_dense_params_m(run_key, raw, mc)
        raw["active_dense_params_M"] = active_m

        raw_evals = raw.get("evals") if isinstance(raw.get("evals"), list) else []
        clean_evals, off_rec = split_homogeneous_trajectory_and_official_10m(raw_evals, raw, active_m)
        raw["evals"] = clean_evals

        if isinstance(raw.get("steps"), list):
            for s in raw["steps"]:
                if isinstance(s, dict) and s.get("tokens_M") is not None:
                    s["compute_tflops"] = compute_active_dense_tflops(active_m, float(s["tokens_M"]))

        stdout_path = live_logs_dir / f"{run_key}.stdout.log"
        log_path = live_logs_dir / f"{run_key}.log"
        combined_log_txt = ""
        for lp in (log_path, stdout_path):
            if lp.exists():
                try:
                    combined_log_txt += "\n" + lp.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    pass
        parsed_milestones = parse_official_shard0_lines(combined_log_txt, active_m)

        existing_milestones = (
            raw.get("official_10m_milestones")
            if isinstance(raw.get("official_10m_milestones"), list)
            else []
        )
        milestones_by_bucket: dict[int, dict[str, Any]] = {}
        for m_ev in existing_milestones + (enrich.get("official_10m_milestones") or []) + parsed_milestones:
            if not isinstance(m_ev, dict) or m_ev.get("val_ce") is None:
                continue
            m_copy = dict(m_ev)
            m_copy["compute_tflops"] = compute_active_dense_tflops(active_m, float(m_copy.get("tokens_M") or 0.0))
            milestones_by_bucket[int(round(float(m_copy.get("tokens_M") or 0.0)))] = m_copy

        if enrich.get("official_10m_val_ce") is not None:
            end_tok = float(clean_evals[-1]["tokens_M"]) if clean_evals else float(raw.get("target_tokens_M") or 900.0)
            end_step = int(clean_evals[-1]["step"]) if clean_evals else int(raw.get("current_step") or 0)
            off_rec = {
                "step": end_step,
                "tokens_M": round(end_tok, 4),
                "seq_len": int(raw.get("seq_len") or 1024),
                "compute_tflops": compute_active_dense_tflops(active_m, end_tok),
                "val_ce": enrich["official_10m_val_ce"],
                "val_ppl": enrich["official_10m_val_ppl"],
                "top1_acc": enrich["official_10m_top1_acc"],
                "eval_scope": "official_10m",
            }

        if off_rec is not None:
            off_rec["compute_tflops"] = compute_active_dense_tflops(active_m, float(off_rec.get("tokens_M") or 0.0))
            milestones_by_bucket[int(round(float(off_rec.get("tokens_M") or 0.0)))] = dict(off_rec)
            raw["official_10m_val_ce"] = round(float(off_rec["val_ce"]), 4)
            raw["official_10m_val_ppl"] = round(float(off_rec.get("val_ppl") or math.exp(min(20.0, float(off_rec["val_ce"])))), 2)
            raw["official_10m_top1_acc"] = round(float(off_rec.get("top1_acc") or 0.0), 2)

        if milestones_by_bucket:
            raw["official_10m_milestones"] = [
                milestones_by_bucket[k] for k in sorted(milestones_by_bucket.keys())
            ]

        if enrich.get("xray_soup_val_ce") is not None:
            raw["xray_soup_val_ce"] = enrich["xray_soup_val_ce"]

        if clean_evals:
            pos_ce = [float(e["val_ce"]) for e in clean_evals if float(e.get("tokens_M") or 0.0) > 0 or int(e.get("step") or 0) > 0]
            if pos_ce:
                best_16k = min(pos_ce)
                if raw.get("xray_soup_val_ce") is not None:
                    best_16k = min(best_16k, float(raw["xray_soup_val_ce"]))
                raw["best_val_ce"] = round(best_16k, 4)
                raw["final_val_ce"] = round(float(clean_evals[-1]["val_ce"]), 4)
                raw["final_val_ppl"] = round(float(clean_evals[-1]["val_ppl"]), 2)
                raw["final_top1_acc"] = round(float(clean_evals[-1]["top1_acc"]), 2)

        live_tok = float(raw.get("live_tokens_M") or (clean_evals[-1]["tokens_M"] if clean_evals else 0.0))
        raw["compute_tflops"] = compute_active_dense_tflops(active_m, live_tok)

        tmp_p = res_path.parent / f".{res_path.name}.tmp"
        tmp_p.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        tmp_p.replace(res_path)
        updated_results += 1

        seq_len_i = int(raw.get("seq_len") or 1024)
        if _repair_log_file_duplicate_final_eval(log_path, off_rec, seq_len_i):
            repaired_logs += 1

        if raw.get("official_10m_val_ce") is not None:
            official_runs[run_key] = {
                "params_M": raw.get("params_M"),
                "active_dense_params_M": active_m,
                "compute_tflops": raw.get("compute_tflops"),
                "best_16k_val_ce": raw.get("best_val_ce"),
                "xray_soup_val_ce": raw.get("xray_soup_val_ce"),
                "official_10m_val_ce": raw.get("official_10m_val_ce"),
                "num_milestones": len(raw.get("official_10m_milestones") or []),
            }

    return {
        "updated_results_count": updated_results,
        "repaired_logs_count": repaired_logs,
        "official_10m_runs": official_runs,
    }
