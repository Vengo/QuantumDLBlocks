"""Export Interactive Model Block-Graph Visualizer HTML & JSON (`Wave 44–45`).

Usage:
    /home/festivity/agy/QuantumDLBlocks/.venv/bin/python scripts/export_model_block_visualizer.py \\
        --preset w44_compact_r2_d128c_L2_b32 \\
        --html-out architecture_visualizer.html \\
        --json-out .cache/w44_block_graph.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qdlblocks.benchmarks.model_block_visualizer import (
    DEFAULT_PRESET_KEY,
    _load_architecture_visualizer_template,
    build_architecture_visualizer_payload,
    render_architecture_visualizer_html,
)

# ==============================================================================
# Top-of-File Named Constants (Rule 7 of docs/SCRIPT_BEST_PRACTICES.md)
# ==============================================================================
DEFAULT_HTML_OUT: str = "architecture_visualizer.html"
DEFAULT_JSON_OUT: str = ".cache/w44_block_graph.json"
HTML_TEMPLATE: str = _load_architecture_visualizer_template()


def main() -> None:
    """Parse CLI arguments and export the Block Architecture Visualizer HTML & JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        type=str,
        default=DEFAULT_PRESET_KEY,
        help="Default model preset key to highlight on load.",
    )
    parser.add_argument(
        "--html-out",
        type=str,
        default=DEFAULT_HTML_OUT,
        help="Output path for standalone interactive HTML visualizer.",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=DEFAULT_JSON_OUT,
        help="Output path for block-graph JSON artifact.",
    )
    args = parser.parse_args()

    payload = build_architecture_visualizer_payload(live_logs_dir=ROOT / ".cache" / "live_logs")
    if args.preset in payload["presets"]:
        payload["default_preset"] = args.preset

    html_path = Path(args.html_out)
    if not html_path.is_absolute():
        html_path = ROOT / html_path
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(render_architecture_visualizer_html(payload), encoding="utf-8")

    json_path = Path(args.json_out)
    if not json_path.is_absolute():
        json_path = ROOT / json_path
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    preset_obj = payload["presets"][payload["default_preset"]]
    print(
        f"[export_model_block_visualizer] Exported preset={payload['default_preset']} "
        f"(total_params={preset_obj['total_params']:,}, stages={len(preset_obj['stages'])}) "
        f"-> html={html_path} json={json_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
