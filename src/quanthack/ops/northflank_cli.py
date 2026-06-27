"""Northflank job orchestration via the `northflank` CLI (runs on your PC).

Env (optional overrides):
    NORTHFLANK_PROJECT_ID=PRINCESSA
    NORTHFLANK_JOB_UPLOAD=upload-help
    NORTHFLANK_JOB_EMA_FOREX=validate-ema-forex
    NORTHFLANK_JOB_EMA_CRYPTO=validate-ema-crypto
    NORTHFLANK_JOB_VG_FOREX=validate-vg-forex
    NORTHFLANK_JOB_VG_CRYPTO=validate-vg-crypto
    NORTHFLANK_JOB_MERGE=validate-merge
    NORTHFLANK_HISTORY_LOCAL=data/history          (upload source)
    NORTHFLANK_REMOTE_HISTORY=/app/data/history
    NORTHFLANK_REMOTE_PARAMS=/app/config/params.json
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from quanthack.config import ROOT_DIR

DEFAULT_PROJECT = "PRINCESSA"
DEFAULT_JOBS = {
    "upload": "upload-help",
    "ema_forex": "validate-ema-forex",
    "ema_crypto": "validate-ema-crypto",
    "vg_forex": "validate-vg-forex",
    "vg_crypto": "validate-vg-crypto",
    "merge": "validate-merge",
}

SHARD_JOB_KEYS = ("ema_forex", "ema_crypto", "vg_forex", "vg_crypto")

TERMINAL_STATUSES = frozenset({"SUCCESS", "FAILED", "ABORTED", "ERROR"})


def northflank_cli_path() -> str | None:
    return shutil.which("northflank")


def northflank_available() -> bool:
    return northflank_cli_path() is not None


def project_id() -> str:
    return os.environ.get("NORTHFLANK_PROJECT_ID", DEFAULT_PROJECT)


def job_id(key: str) -> str:
    env_key = f"NORTHFLANK_JOB_{key.upper()}"
    return os.environ.get(env_key, DEFAULT_JOBS[key])


def _run_nf(
    args: list[str],
    *,
    on_line: Callable[[str], None] | None = None,
    input_text: str | None = None,
) -> tuple[int, str]:
    """Run northflank CLI; stream merged stdout/stderr."""
    exe = northflank_cli_path()
    if not exe:
        msg = "northflank CLI not found — install from https://northflank.com/docs/v1/api/introduction"
        if on_line:
            on_line(msg)
        return 127, msg

    cmd = [exe, *args]
    if on_line:
        on_line("$ " + " ".join(cmd))

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_DIR),
        env=os.environ.copy(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.PIPE if input_text is not None else None,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    if input_text is not None and proc.stdin is not None:
        proc.stdin.write(input_text)
        proc.stdin.close()

    chunks: list[str] = []
    for line in proc.stdout:
        chunks.append(line)
        if on_line:
            on_line(line.rstrip("\n"))
    code = proc.wait()
    return code, "".join(chunks)


def _json_out(args: list[str], *, on_line: Callable[[str], None] | None = None) -> dict | list | None:
    code, text = _run_nf([*args, "--output", "json"], on_line=on_line, input_text="n\n")
    if code != 0:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def latest_run(job: str) -> dict | None:
    data = _json_out(
        ["get", "job", "runs", "--projectId", project_id(), "--jobId", job, "--per_page", "1"],
    )
    if not isinstance(data, dict):
        return None
    runs = data.get("runs") or []
    return runs[0] if runs else None


def wait_for_job(
    job: str,
    *,
    on_line: Callable[[str], None] | None = None,
    poll_seconds: float = 15.0,
    timeout_seconds: float = 7200.0,
    until_running: bool = False,
) -> int:
    """Poll job run. Returns 0 on SUCCESS, or on RUNNING if until_running=True."""
    deadline = time.monotonic() + timeout_seconds
    last_status = ""
    while time.monotonic() < deadline:
        run = latest_run(job)
        if not run:
            if on_line:
                on_line(f"  waiting for first run of {job}...")
            time.sleep(poll_seconds)
            continue
        status = str(run.get("status", "")).upper()
        if status != last_status and on_line:
            on_line(f"  {job}: {status}")
            last_status = status
        if until_running and status == "RUNNING":
            return 0
        if run.get("concluded") and status in TERMINAL_STATUSES:
            if status == "SUCCESS":
                return 0
            if on_line:
                on_line(f"  {job} finished with status={status}")
            return 1
        time.sleep(poll_seconds)
    if on_line:
        on_line(f"  timeout waiting for {job}")
    return 1


def start_job(job: str, *, on_line: Callable[[str], None] | None = None) -> int:
    """Trigger a new job run (answers CLI prompts with 'n')."""
    code, _ = _run_nf(
        ["start", "job", "run", "--projectId", project_id(), "--jobId", job, "--noDefaults"],
        on_line=on_line,
        input_text="n\n",
    )
    return code


def tail_job_logs(
    job: str,
    *,
    on_line: Callable[[str], None] | None = None,
    lines: int = 40,
) -> int:
    return _run_nf(
        ["get", "job", "logs", "--projectId", project_id(), "--jobId", job, "--tail", str(lines)],
        on_line=on_line,
    )[0]


def upload_history(*, on_line: Callable[[str], None] | None = None) -> int:
    """Upload local data/history to upload-help job (job must be Running)."""
    local = Path(os.environ.get("NORTHFLANK_HISTORY_LOCAL", ROOT_DIR / "data" / "history"))
    remote = os.environ.get("NORTHFLANK_REMOTE_HISTORY", "/app/data/history")
    if not local.is_dir() or not any(local.glob("*_m15.parquet")):
        if on_line:
            on_line(f"No *_m15.parquet in {local} — run import_histdata.py / import_crypto_ccxt.py first.")
        return 1
    code, _ = _run_nf(
        [
            "upload", "job", "file", "--verbose",
            "--projectId", project_id(),
            "--jobId", job_id("upload"),
            "--localPath", str(local.resolve()),
            "--remotePath", remote,
        ],
        on_line=on_line,
    )
    return code


def download_params(*, on_line: Callable[[str], None] | None = None) -> int:
    """Download merged params.json from validate-merge (or any job with volume mounted)."""
    remote = os.environ.get("NORTHFLANK_REMOTE_PARAMS", "/app/config/params.json")
    local = ROOT_DIR / "config" / "params.json"
    local.parent.mkdir(parents=True, exist_ok=True)
    merge = job_id("merge")
    code, _ = _run_nf(
        [
            "download", "job", "file",
            "--projectId", project_id(),
            "--jobId", merge,
            "--remotePath", remote,
            "--localPath", str(local.resolve()),
        ],
        on_line=on_line,
    )
    if code == 0 and on_line:
        on_line(f"Saved {local}")
    return code


def run_shard(job_key: str, *, on_line: Callable[[str], None] | None = None) -> int:
    job = job_id(job_key)
    if on_line:
        on_line(f"\n=== Northflank shard: {job} ===")
    if start_job(job, on_line=on_line) != 0:
        return 1
    code = wait_for_job(job, on_line=on_line, timeout_seconds=14400.0)
    tail_job_logs(job, on_line=on_line)
    return code


def run_merge(*, on_line: Callable[[str], None] | None = None) -> int:
    job = job_id("merge")
    if on_line:
        on_line(f"\n=== Northflank merge: {job} ===")
    if start_job(job, on_line=on_line) != 0:
        return 1
    code = wait_for_job(job, on_line=on_line, timeout_seconds=600.0)
    tail_job_logs(job, on_line=on_line)
    return code


def run_full_northflank_pipeline(
    *,
    on_line: Callable[[str], None] | None = None,
    skip_upload: bool = False,
    download: bool = True,
) -> int:
    """Run 4 shard jobs sequentially, merge, optionally download params.json."""
    if not northflank_available():
        if on_line:
            on_line("Install Northflank CLI and run: northflank login")
        return 127

    if on_line:
        on_line(f"Project: {project_id()}")
        on_line("Shard jobs run one-at-a-time (ReadWriteOnce volume).")

    if not skip_upload:
        upload_job = job_id("upload")
        if on_line:
            on_line(f"\n=== Start {upload_job} for upload ===")
        if start_job(upload_job, on_line=on_line) != 0:
            return 1
        if wait_for_job(upload_job, on_line=on_line, timeout_seconds=180.0, until_running=True) != 0:
            if on_line:
                on_line(f"{upload_job} must be Running before upload — check CMD override: sleep 3600")
            return 1
        if upload_history(on_line=on_line) != 0:
            return 1
        if on_line:
            on_line(f"Upload done. Terminate {upload_job} in the UI if still running (volume stays).")

    for key in SHARD_JOB_KEYS:
        if run_shard(key, on_line=on_line) != 0:
            return 1

    if run_merge(on_line=on_line) != 0:
        return 1

    if download:
        return download_params(on_line=on_line)
    return 0
