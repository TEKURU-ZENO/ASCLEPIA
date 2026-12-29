"""v4.5.0: Reproducible Experiment Report Exporter (JSON, Markdown, self-contained HTML)."""

from __future__ import annotations

import html
import json
from typing import Any


def export_experiment_markdown(exp: dict[str, Any]) -> str:
    critic = exp.get("critic", {})
    lines = [
        f"# ASCLEPIA Experiment Report — `{exp.get('experiment_id', 'unknown')}`",
        "",
        f"- **Title:** {exp.get('title', '')}",
        f"- **Workflow:** `{exp.get('workflow_type', '')}`",
        f"- **Status:** `{exp.get('status', '')}`",
        f"- **Artifact SHA-256:** `{exp.get('sha256', '')}`",
        f"- **Created:** `{exp.get('created_at', '')}`",
        f"- **ScientificCriticAgent:** `{'PASSED' if critic.get('passed') else 'BLOCKED'}` (`{len(critic.get('findings', []))}` findings)",
        "",
        "> **Safety Notice:** Strictly `in_silico_only=True`, `experimentally_validated=False`, `clinical_use_permitted=False`.",
        "",
        "## Parameters",
        "```json",
        json.dumps(exp.get("params", {}), indent=2),
        "```",
        "",
        "## Result Summary",
        "```json",
        json.dumps(exp.get("result", {}), indent=2)[:4000],
        "```",
    ]
    return "\n".join(lines) + "\n"


def export_experiment_html(exp: dict[str, Any]) -> str:
    critic = exp.get("critic", {})
    passed = bool(critic.get("passed"))
    badge_color = "#16a34a" if passed else "#dc2626"
    badge_label = "PASSED" if passed else "BLOCKED"
    title = html.escape(str(exp.get("title", "Experiment")))
    eid = html.escape(str(exp.get("experiment_id", "")))
    sha = html.escape(str(exp.get("sha256", "")))
    res_json = html.escape(json.dumps(exp.get("result", {}), indent=2)[:6000])
    params_json = html.escape(json.dumps(exp.get("params", {}), indent=2))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>ASCLEPIA Report — {eid}</title>
<style>
body{{background:#0b1020;color:#e2e8f0;font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;line-height:1.5}}
.card{{background:#111827;border:1px solid #334155;border-radius:10px;padding:1rem;margin:1rem 0}}
.badge{{display:inline-block;padding:2px 10px;border-radius:999px;background:{badge_color};color:#fff;font-weight:700;font-size:12px}}
pre{{background:#020617;padding:12px;border-radius:8px;overflow:auto;font-size:12px;border:1px solid #1e293b}}
</style></head><body>
<h1>ASCLEPIA Experiment Report</h1>
<div class="card">
  <div><strong>ID:</strong> <code>{eid}</code> &nbsp; <span class="badge">Critic: {badge_label}</span></div>
  <div><strong>Title:</strong> {title}</div>
  <div><strong>Workflow:</strong> <code>{html.escape(str(exp.get('workflow_type','')))}</code> · <strong>SHA-256:</strong> <code>{sha}</code></div>
  <div style="font-size:12px;color:#94a3b8;margin-top:6px">Strictly in_silico_only=True · experimentally_validated=False · clinical_use_permitted=False</div>
</div>
<div class="card"><h3>Parameters</h3><pre>{params_json}</pre></div>
<div class="card"><h3>Results</h3><pre>{res_json}</pre></div>
</body></html>
"""
