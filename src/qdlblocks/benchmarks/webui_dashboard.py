"""HTML dashboard renderer and lightweight SVG chart generator for QuantumDLBlocks WebUI.

Extracted from ``scripts/monitor_colab_runs.py`` during Milestone M3. Reads the
self-contained React 18 SPA HTML template from
``webui_assets/dashboard_template.html`` (keeping AST executable SLOC minimal and
preserving all interactive React explorer functionality).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from qdlblocks.benchmarks.snapshot_collector import format_terminal_report

TEMPLATE_PATH = Path(__file__).resolve().parent / "webui_assets" / "dashboard_template.html"
DEFAULT_SVG_WIDTH = 560
DEFAULT_SVG_HEIGHT = 260
SVG_PAD_LEFT = 52
SVG_PAD_RIGHT = 20
SVG_PAD_TOP = 32
SVG_PAD_BOTTOM = 34
SVG_GRID_TICKS = 6


@dataclass(frozen=True)
class SvgChartSpec:
    """Configuration bundle for static multi-series SVG telemetry charts (Rule 2)."""

    title: str
    y_label: str
    max_x: float = 500.0
    min_y: float = 4.0
    max_y: float = 6.5
    x_suffix: str = "M"
    target_lines: list[tuple[float, str, str]] | None = None
    point_markers: list[tuple[float, float, str, str]] | None = None


def _x_px(xv: float, max_x: float, plot_w: int) -> float:
    return SVG_PAD_LEFT + (min(max(xv, 0.0), max_x) / max(1e-6, max_x)) * plot_w


def _y_px(yv: float, min_y: float, max_y: float, plot_h: int) -> float:
    clamped = min(max(yv, min_y), max_y)
    return SVG_PAD_TOP + (1.0 - (clamped - min_y) / max(1e-6, max_y - min_y)) * plot_h


def svg_multi_run_chart(
    spec: SvgChartSpec,
    series_list: list[tuple[str, str, list[tuple[float, float, str]]]],
) -> str:
    """Render a compact multi-series SVG trajectory chart."""
    w, h = DEFAULT_SVG_WIDTH, DEFAULT_SVG_HEIGHT
    pw = w - SVG_PAD_LEFT - SVG_PAD_RIGHT
    ph = h - SVG_PAD_TOP - SVG_PAD_BOTTOM

    elems = [
        f'<text x="{SVG_PAD_LEFT}" y="18" fill="#e6edf3" font-size="13" font-weight="bold">{spec.title}</text>'
    ]
    for i in range(SVG_GRID_TICKS):
        yv = spec.min_y + (spec.max_y - spec.min_y) * (i / float(SVG_GRID_TICKS - 1))
        yy = _y_px(yv, spec.min_y, spec.max_y, ph)
        elems.append(
            f'<line x1="{SVG_PAD_LEFT}" y1="{yy:.1f}" x2="{w - SVG_PAD_RIGHT}" y2="{yy:.1f}" stroke="#21262d" stroke-width="1"/>'
            f'<text x="{SVG_PAD_LEFT - 6}" y="{yy + 4:.1f}" fill="#8b949e" font-size="10" text-anchor="end">{yv:.2f}</text>'
        )
    for i in range(SVG_GRID_TICKS):
        xv = spec.max_x * (i / float(SVG_GRID_TICKS - 1))
        xx = _x_px(float(xv), spec.max_x, pw)
        lbl = f"{int(round(xv))}{spec.x_suffix}" if spec.max_x >= 10 else f"{xv:.1f}{spec.x_suffix}"
        elems.append(
            f'<line x1="{xx:.1f}" y1="{SVG_PAD_TOP}" x2="{xx:.1f}" y2="{h - SVG_PAD_BOTTOM}" stroke="#21262d" stroke-width="1"/>'
            f'<text x="{xx:.1f}" y="{h - 10}" fill="#8b949e" font-size="10" text-anchor="middle">{lbl}</text>'
        )

    if spec.target_lines:
        for ty, tlabel, tcolor in spec.target_lines:
            yy = _y_px(ty, spec.min_y, spec.max_y, ph)
            elems.append(
                f'<line x1="{SVG_PAD_LEFT}" y1="{yy:.1f}" x2="{w - SVG_PAD_RIGHT}" y2="{yy:.1f}" '
                f'stroke="{tcolor}" stroke-width="1.5" stroke-dasharray="5,4"/>'
                f'<text x="{w - SVG_PAD_RIGHT - 4}" y="{yy - 4:.1f}" fill="{tcolor}" font-size="9.5" '
                f'font-weight="bold" text-anchor="end">{tlabel}</text>'
            )

    if spec.point_markers:
        for px, py, plabel, pcolor in spec.point_markers:
            cx = _x_px(px, spec.max_x, pw)
            cy = _y_px(py, spec.min_y, spec.max_y, ph)
            elems.append(
                f'<polygon points="{cx:.1f},{cy - 6:.1f} {cx + 6:.1f},{cy:.1f} {cx:.1f},{cy + 6:.1f} {cx - 6:.1f},{cy:.1f}" '
                f'fill="{pcolor}" stroke="#0d1117" stroke-width="1.2"><title>{plabel}</title></polygon>'
                f'<text x="{cx + 8:.1f}" y="{cy - 6:.1f}" fill="{pcolor}" font-size="9.5" font-weight="bold">{plabel}</text>'
            )

    for label, color, pts in series_list:
        if not pts:
            continue
        coords = " ".join(
            f"{_x_px(x, spec.max_x, pw):.1f},{_y_px(y, spec.min_y, spec.max_y, ph):.1f}" for x, y, _ in pts
        )
        elems.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{coords}"/>')
        for x, y, tip in pts:
            cx = _x_px(x, spec.max_x, pw)
            cy = _y_px(y, spec.min_y, spec.max_y, ph)
            elems.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="{color}"><title>{label}: {tip}</title></circle>'
            )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" '
        f'style="background:#161b22;border:1px solid #30363d;border-radius:8px">'
        + "".join(elems)
        + "</svg>"
    )


def render_html_dashboard(snap: dict[str, Any]) -> str:
    """Inject initial snapshot JSON and terminal report text into the React SPA template."""
    initial_payload = {
        "updated_at": snap.get("updated_at", ""),
        "lan_ip": snap.get("lan_ip", "0.0.0.0"),
        "fleet_hw": snap.get("fleet_hw", {}),
        "colab_account": snap.get("colab_account", {}),
        "colab_sessions": snap.get("colab_sessions", []),
        "runs_catalog": snap.get("runs_catalog", []),
        "fineweb_edu_catalog": snap.get("fineweb_edu_catalog", []),
        "micro_runs_catalog": snap.get("micro_runs_catalog", []),
        "session_queue": snap.get("session_queue", []),
        "db_stats": snap.get("db_stats", {}),
        "repos_counts": snap.get("repos_counts", {}),
        "block_diagnostics_count": snap.get("block_diagnostics_count", 0),
        "saved_ui_prefs": snap.get("saved_ui_prefs", {}),
        "targets": snap.get("targets", {}),
    }
    initial_json = json.dumps(initial_payload).replace("</", "<\\/")
    report_txt = (
        format_terminal_report(snap)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    html_template = TEMPLATE_PATH.read_text(encoding="utf-8")
    return html_template.replace("__INITIAL_JSON__", initial_json).replace("__REPORT_TXT__", report_txt)


__all__ = [
    "SvgChartSpec",
    "TEMPLATE_PATH",
    "render_html_dashboard",
    "svg_multi_run_chart",
]
