"""Terminal task runners for the Nemotron ops console."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

from quanthack.config import ROOT_DIR
from quanthack.feedback.llm_routing import llm_route_label, report_model
from quanthack.ops.northflank_cli import (
    download_params as northflank_download_params,
    northflank_available,
    run_full_northflank_pipeline,
    upload_history as northflank_upload_history,
)

SHARD_DIR = ROOT_DIR / "data" / "backtests" / "shards"

SHARD_SPECS: tuple[tuple[str, list[str]], ...] = (
    (
        "shard_ema_forex.json",
        [
            "--fast", "--days", "0", "--method", "ema", "--forex-only",
            "--train-years", "1", "--step-years", "0.25", "--ema-history-years", "3",
            "--no-write",
        ],
    ),
    (
        "shard_ema_crypto.json",
        [
            "--fast", "--days", "0", "--method", "ema", "--crypto-only",
            "--train-years", "1", "--step-years", "0.25", "--ema-history-years", "3",
            "--no-write",
        ],
    ),
    (
        "shard_vg_forex.json",
        [
            "--days", "0", "--no-mt5", "--method", "visibility_geometric", "--forex-only",
            "--train-years", "1", "--step-years", "0.25", "--vg-history-years", "5",
            "--insample-perm", "50", "--wf-perm", "30",
            "--no-pre-live-report", "--no-write",
        ],
    ),
    (
        "shard_vg_crypto.json",
        [
            "--days", "0", "--no-mt5", "--method", "visibility_geometric", "--crypto-only",
            "--train-years", "1", "--step-years", "0.25", "--vg-history-years", "5",
            "--insample-perm", "50", "--wf-perm", "30",
            "--no-pre-live-report", "--no-write",
        ],
    ),
)


def _python() -> str:
    return sys.executable


def _base_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(ROOT_DIR / "src"), env.get("PYTHONPATH", "")) if p
    )
    return env


def _stream_command(
    cmd: list[str],
    *,
    on_line: Callable[[str], None] | None = None,
    cwd: Path | None = None,
) -> int:
    """Run a command and stream stdout/stderr line-by-line."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd or ROOT_DIR),
        env=_base_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        if on_line:
            on_line(line.rstrip("\n"))
    return proc.wait()


def iter_validation_shard_commands() -> Iterator[tuple[str, list[str]]]:
    """Yield (label, argv) for each Northflank-equivalent validation shard."""
    py = _python()
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    jobs = str(max(1, os.cpu_count() or 4))
    for outfile, flags in SHARD_SPECS:
        label = outfile.replace("shard_", "").replace(".json", "")
        out_path = SHARD_DIR / outfile
        argv = [
            py,
            str(ROOT_DIR / "scripts" / "run_validation.py"),
            *flags,
            "--output", str(out_path),
        ]
        if "visibility_geometric" in flags:
            argv.extend(["--jobs", jobs])
        yield label, argv


def run_all_validation_shards(
    *,
    on_line: Callable[[str], None] | None = None,
) -> int:
    """Run all four validation shards then merge into params.json."""
    if on_line:
        on_line("=== Validation pipeline (4 shards + merge) ===")

    for label, argv in iter_validation_shard_commands():
        if on_line:
            on_line(f"\n--- Shard: {label} ---")
            on_line(" ".join(argv[1:]))
        code = _stream_command(argv, on_line=on_line)
        if code != 0:
            if on_line:
                on_line(f"Shard {label} failed (exit {code})")
            return code

    merge_argv = [
        _python(),
        str(ROOT_DIR / "scripts" / "merge_validation_shards.py"),
        "--shard-dir", str(SHARD_DIR),
    ]
    if on_line:
        on_line("\n--- Merge shards -> params.json ---")
    return _stream_command(merge_argv, on_line=on_line)


def load_validated_summary() -> dict:
    """Return validated symbols and display metadata for live-trading prompts."""
    params_path = ROOT_DIR / "config" / "params.json"
    validated: dict = {}
    if params_path.is_file():
        with params_path.open(encoding="utf-8") as f:
            validated = (json.load(f).get("validated") or {})

    lines: list[str] = []
    for sym in sorted(validated):
        entry = validated[sym]
        method = entry.get("method", "ema")
        expert = entry.get("expert", "stable" if method == "ema" else "visibility")
        wf_pf = entry.get("wf_pf", 0)
        lines.append(f"  {sym}: {expert} ({method}), WF pf={wf_pf:.2f}")

    return {
        "symbols": list(sorted(validated)),
        "count": len(validated),
        "detail_lines": lines,
        "report_model": report_model(),
        "llm_route": llm_route_label(),
        "validated": validated,
    }


def run_live_trading(
    *,
    once: bool = False,
    demo: bool = False,
    on_line: Callable[[str], None] | None = None,
) -> int:
    """Start run_live.py on validated symbols only (pipeline enforces gate)."""
    summary = load_validated_summary()
    if summary["count"] == 0:
        if on_line:
            on_line("No validated symbols in params.json — run validation first.")
        return 1

    argv = [_python(), str(ROOT_DIR / "scripts" / "run_live.py")]
    if once:
        argv.append("--once")
    if demo:
        argv.append("--demo")

    if on_line:
        on_line(f"Live model route: {summary['llm_route']}")
        on_line(f"Trading validated ({summary['count']}): {', '.join(summary['symbols'])}")
        for line in summary["detail_lines"]:
            on_line(line)
        on_line("Command: " + " ".join(argv[1:]))
    return _stream_command(argv, on_line=on_line)


def close_positions(
    *,
    demo: bool = False,
    on_line: Callable[[str], None] | None = None,
) -> int:
    """Close this bot's open MT5 positions via close_all.py."""
    argv = [_python(), str(ROOT_DIR / "scripts" / "close_all.py")]
    if demo:
        argv.append("--demo")
    if on_line:
        on_line("Command: " + " ".join(argv[1:]))
    return _stream_command(argv, on_line=on_line)


def run_daily_report(
    *,
    on_line: Callable[[str], None] | None = None,
) -> int:
    """Generate Nemotron daily PDF on Desktop."""
    argv = [_python(), str(ROOT_DIR / "scripts" / "run_daily_report.py")]
    if on_line:
        trader = os.environ.get("DAILY_REPORT_TRADER_NAME", "Morgan Chen")
        on_line(f"Report model: {llm_route_label()}")
        on_line(f"Trader persona: {trader}")
        on_line("Command: " + " ".join(argv[1:]))
    return _stream_command(argv, on_line=on_line)
