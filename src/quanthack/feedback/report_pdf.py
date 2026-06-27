"""Desktop PDF writers for round-end Claude + Nemotron summaries."""

from __future__ import annotations

import json
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any


def desktop_dir() -> Path:
    home = Path.home()
    for name in ("Desktop", "OneDrive/Desktop", "OneDrive/桌面"):
        candidate = home / name
        if candidate.is_dir():
            return candidate
    return home


def ascii_safe(text: str) -> str:
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u2264": "<=",
        "\u2265": ">=",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _wrap_lines(text: str, width: int = 90) -> list[str]:
    lines: list[str] = []
    for para in str(text).split("\n"):
        para = para.strip()
        if not para:
            continue
        wrapped = textwrap.wrap(para, width=width)
        lines.extend(wrapped or [para[:width]])
    return lines


def format_claude_summary(summary: dict[str, Any]) -> str:
    if not summary:
        return "Claude summary unavailable (no ANTHROPIC_API_KEY or API error)."
    parts = [
        f"Round {summary.get('round', '?')}",
        f"Net P&L: ${float(summary.get('net_profit', 0)):,.2f}",
        f"Orders: {summary.get('orders_submitted', 0)} submitted, "
        f"{summary.get('orders_accepted', 0)} accepted",
        f"Win rate: {summary.get('win_rate', 'n/a')}",
    ]
    obs = summary.get("key_observations") or []
    if obs:
        parts.append("Key observations:")
        parts.extend(f"- {o}" for o in obs)
    flags = summary.get("risk_flags") or []
    if flags:
        parts.append("Risk flags:")
        parts.extend(f"- {f}" for f in flags)
    return "\n".join(parts)


def format_strategy_report(report: dict[str, Any]) -> str:
    if not report:
        return "Nemotron strategy report unavailable (no LLM key or generation error)."
    parts = [report.get("summary", "")]
    findings = report.get("what_went_wrong") or []
    if findings:
        parts.append("\nFindings:")
        for f in findings:
            parts.append(f"- [{f.get('severity', '?')}] {f.get('area', '')}: {f.get('explanation', '')}")
    actions = report.get("next_actions") or []
    if actions:
        parts.append("\nNext actions:")
        for a in actions[:8]:
            parts.append(f"- {a.get('action', a) if isinstance(a, dict) else a}")
    model = report.get("model_used") or "nemotron"
    parts.append(f"\n(Model: {model}, confidence: {report.get('confidence', 'n/a')})")
    return "\n".join(parts)


def format_northflank_logs(logs: dict[str, str]) -> str:
    if not logs:
        return (
            "No Northflank logs collected. Install the Northflank CLI and run "
            "`northflank login`, or set NORTHFLANK_API_TOKEN in .env."
        )
    chunks: list[str] = []
    for job, text in logs.items():
        chunks.append(f"=== {job} (last lines) ===")
        chunks.append(text.strip())
    return "\n\n".join(chunks)


def write_sections_pdf(
    *,
    title: str,
    sections: list[tuple[str, str | list[str]]],
    path: Path,
) -> Path:
    """Write a multi-section PDF; fall back to Markdown if fpdf2 missing."""
    try:
        from fpdf import FPDF
    except ImportError:
        md_path = path.with_suffix(".md")
        md_lines = [f"# {title}", ""]
        for heading, body in sections:
            md_lines.append(f"## {heading}")
            if isinstance(body, list):
                md_lines.extend(f"- {item}" for item in body)
            else:
                md_lines.append(body)
            md_lines.append("")
        md_path.write_text("\n".join(md_lines), encoding="utf-8")
        return md_path

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(15, 15, 15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_x(pdf.l_margin)
    pdf.cell(0, 10, ascii_safe(title), ln=True)
    pdf.ln(4)

    for heading, body in sections:
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 7, ascii_safe(heading))
        pdf.set_font("Helvetica", "", 10)
        if isinstance(body, list):
            for item in body:
                for line in _wrap_lines(f"- {item}"):
                    pdf.set_x(pdf.l_margin)
                    pdf.multi_cell(0, 5, ascii_safe(line))
                pdf.ln(1)
        else:
            for line in _wrap_lines(body):
                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(0, 5, ascii_safe(line))
        pdf.ln(4)

    pdf.output(str(path))
    return path


def write_round_end_desktop_pdf(
    *,
    round_num: int,
    claude_summary: dict[str, Any],
    strategy_report: dict[str, Any],
    northflank_logs: dict[str, str],
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Write combined Claude + Nemotron + Northflank PDF (and JSON) to Desktop."""
    out_dir = output_dir or desktop_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    title = f"QuantHack Round {round_num} Summary"
    json_path = out_dir / f"round_end_{round_num}_{ts}.json"
    pdf_path = out_dir / f"round_end_{round_num}_{ts}.pdf"

    payload = {
        "round": round_num,
        "claude_summary": claude_summary,
        "nemotron_strategy_report": strategy_report,
        "northflank_logs": northflank_logs,
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    sections = [
        ("Claude Round Summary", format_claude_summary(claude_summary)),
        ("Nemotron Strategy Diagnosis", format_strategy_report(strategy_report)),
        ("Northflank Validation Logs", format_northflank_logs(northflank_logs)),
    ]
    final_path = write_sections_pdf(title=title, sections=sections, path=pdf_path)
    return json_path, final_path
