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
    code, text = _run_nf([*args, "--output", "json"], on_line=on_line)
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
    """Trigger a new job run without interactive CLI prompts."""
    code, _ = _start_job_run(job, on_line=on_line)
    return code


def _start_job_run(
    job: str,
    *,
    on_line: Callable[[str], None] | None = None,
) -> tuple[int, str | None]:
    """Start a job run; return (exit code, run id if parsed)."""
    code, text = _run_nf(
        [
            "start", "job", "run",
            "--projectId", project_id(),
            "--jobId", job,
            "--input", "{}",
            "--output", "json",
        ],
        on_line=on_line,
    )
    run_id: str | None = None
    if code == 0:
        try:
            run = json.loads(text)
            run_id = run.get("id") or run.get("runName")
            if run_id and on_line:
                on_line(f"  started run: {run_id}")
        except json.JSONDecodeError:
            pass
    return code, run_id


def tail_job_logs(
    job: str,
    *,
    on_line: Callable[[str], None] | None = None,
    lines: int = 40,
    run_id: str | None = None,
) -> int:
    args = [
        "get", "job", "logs",
        "--projectId", project_id(),
        "--jobId", job,
        "-l", str(lines),
    ]
    rid = run_id or (latest_run(job) or {}).get("id")
    if rid:
        args.extend(["--runId", str(rid)])
    return _run_nf(args, on_line=on_line)[0]


def _northflank_api_token() -> str | None:
    for key in ("NORTHFLANK_API_TOKEN", "NF_API_TOKEN", "NORTHFLANK_TOKEN"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return None


def _parse_log_lines(raw: str) -> list[str]:
    """Parse CLI text or JSON log output into plain lines."""
    raw = raw.strip()
    if not raw:
        return []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return [ln for ln in raw.splitlines() if ln.strip()]

    if isinstance(payload, dict):
        entries = payload.get("data") or payload.get("logs") or []
    elif isinstance(payload, list):
        entries = payload
    else:
        return [raw]

    lines: list[str] = []
    for entry in entries:
        if isinstance(entry, str):
            lines.append(entry)
        elif isinstance(entry, dict):
            line = entry.get("log") or entry.get("message") or entry.get("text")
            if line:
                lines.append(str(line))
    return lines


def fetch_job_logs(
    job: str,
    *,
    lines: int = 40,
    on_line: Callable[[str], None] | None = None,
    timeout_seconds: float = 20.0,
) -> str:
    """Return recent log text for a job via CLI or REST API."""
    exe = northflank_cli_path()
    if exe:
        cmd = [
            exe,
            "get", "job", "logs",
            "--projectId", project_id(),
            "--jobId", job,
            "-l", str(lines),
            "-o", "json",
        ]
        if on_line:
            on_line("$ " + " ".join(cmd[1:]))
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT_DIR),
                env=os.environ.copy(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            if on_line:
                on_line(f"northflank CLI timed out after {timeout_seconds:.0f}s")
            proc = None
        if proc is not None and proc.returncode == 0:
            parsed = _parse_log_lines(proc.stdout)
            if parsed:
                return "\n".join(parsed[-lines:])

    token = _northflank_api_token()
    if not token:
        return ""

    import urllib.error
    import urllib.request

    base = os.environ.get("NF_API_HOST", "https://api.northflank.com").rstrip("/")
    url = (
        f"{base}/v1/projects/{project_id()}/jobs/{job}/logs"
        f"?lineLimit={lines}&direction=backward"
    )
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        parsed = _parse_log_lines(body)
        return "\n".join(parsed[-lines:]) if parsed else ""
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:200]
        if on_line:
            on_line(f"Northflank API logs HTTP {exc.code}: {detail}")
        return ""
    except OSError as exc:
        if on_line:
            on_line(f"Northflank API logs failed: {exc}")
        return ""


def collect_validation_logs(
    *,
    lines_per_job: int = 30,
    on_line: Callable[[str], None] | None = None,
    timeout_seconds: float = 15.0,
) -> dict[str, str]:
    """Tail recent logs from validation jobs (merge + shards when configured)."""
    job_keys = ["merge", "ema_forex", "ema_crypto", "vg_forex", "vg_crypto", "upload"]
    out: dict[str, str] = {}
    for key in job_keys:
        try:
            job = job_id(key)
        except KeyError:
            continue
        text = fetch_job_logs(
            job,
            lines=lines_per_job,
            on_line=on_line,
            timeout_seconds=timeout_seconds,
        )
        if text:
            out[job] = text
    return out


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


def _download_params_once(
    job: str,
    *,
    remote: str,
    local: Path,
    on_line: Callable[[str], None] | None = None,
) -> tuple[int, str]:
    return _run_nf(
        [
            "download", "job", "file",
            "--projectId", project_id(),
            "--jobId", job,
            "--remotePath", remote,
            "--localPath", str(local.resolve()),
        ],
        on_line=on_line,
    )


def download_params(*, on_line: Callable[[str], None] | None = None) -> int:
    """Download merged params.json from a running Northflank job pod.

    The Northflank CLI requires a live pod (`No running instance` otherwise).
    If validate-merge is idle, we start it and retry while RUNNING so the
    volume-mounted `/app/config/params.json` can be fetched.
    """
    remote = os.environ.get("NORTHFLANK_REMOTE_PARAMS", "/app/config/params.json")
    local = ROOT_DIR / "config" / "params.json"
    local.parent.mkdir(parents=True, exist_ok=True)
    download_job = job_id(os.environ.get("NORTHFLANK_JOB_DOWNLOAD", "merge"))

    code, text = _download_params_once(
        download_job, remote=remote, local=local, on_line=on_line,
    )
    if code == 0:
        if on_line:
            on_line(f"Saved {local}")
        return 0

    needs_running = "No running instance" in text
    if not needs_running:
        return code

    if on_line:
        on_line(
            f"No running pod on {download_job} — starting it so Northflank can stream the file."
        )
        on_line(
            "Tip: validate-merge must mount the shared volume at /app/config and "
            "all four shard jobs must have finished successfully."
        )

    if start_job(download_job, on_line=on_line) != 0:
        return 1

    deadline = time.monotonic() + 180.0
    last_attempt = 0.0
    while time.monotonic() < deadline:
        run = latest_run(download_job)
        if not run:
            time.sleep(2.0)
            continue

        status = str(run.get("status", "")).upper()
        if status == "RUNNING" and time.monotonic() - last_attempt >= 1.0:
            last_attempt = time.monotonic()
            code, _ = _download_params_once(
                download_job, remote=remote, local=local, on_line=on_line,
            )
            if code == 0:
                if on_line:
                    on_line(f"Saved {local}")
                return 0

        if run.get("concluded") and status in TERMINAL_STATUSES:
            if status != "SUCCESS" and on_line:
                on_line(f"  {download_job} finished with status={status}")
                tail_job_logs(download_job, on_line=on_line, lines=40)
            code, text = _download_params_once(
                download_job, remote=remote, local=local, on_line=on_line,
            )
            if code == 0:
                if on_line:
                    on_line(f"Saved {local}")
                return 0
            if on_line:
                on_line(
                    f"Download failed ({text.strip() or 'remote file missing'}). "
                    "Run all four shard jobs, then validate-merge, then retry DL params.json."
                )
            return 1

        time.sleep(1.5)

    if on_line:
        on_line(f"  timeout waiting to download from {download_job}")
    return 1


def wait_for_jobs(
    jobs: list[str],
    *,
    on_line: Callable[[str], None] | None = None,
    poll_seconds: float = 15.0,
    timeout_seconds: float = 14400.0,
) -> int:
    """Poll multiple jobs until all succeed or one fails. Returns 0 only if all SUCCESS."""
    pending = set(jobs)
    last_status: dict[str, str] = {}
    deadline = time.monotonic() + timeout_seconds
    while pending and time.monotonic() < deadline:
        finished: list[str] = []
        for job in sorted(pending):
            run = latest_run(job)
            if not run:
                if on_line:
                    on_line(f"  waiting for first run of {job}...")
                continue
            status = str(run.get("status", "")).upper()
            if status != last_status.get(job) and on_line:
                on_line(f"  {job}: {status}")
                last_status[job] = status
            if run.get("concluded") and status in TERMINAL_STATUSES:
                if status != "SUCCESS":
                    if on_line:
                        on_line(f"  {job} finished with status={status}")
                    return 1
                finished.append(job)
        for job in finished:
            pending.discard(job)
        if pending:
            time.sleep(poll_seconds)
    if pending and on_line:
        on_line(f"  timeout waiting for: {', '.join(sorted(pending))}")
    return 1 if pending else 0


def run_shards_parallel(
    *,
    on_line: Callable[[str], None] | None = None,
    sequential: bool = False,
) -> int:
    """Run all four validation shards, then return. Default: start all jobs in parallel."""
    if sequential:
        for key in SHARD_JOB_KEYS:
            if run_shard(key, on_line=on_line) != 0:
                return 1
        return 0

    if on_line:
        on_line("\n=== Starting 4 shard jobs in parallel (EMA/VG × FX/crypto) ===")

    started: list[tuple[str, str]] = []
    for key in SHARD_JOB_KEYS:
        job = job_id(key)
        if on_line:
            on_line(f"\n--- trigger {job} ({key}) ---")
        code, run_id = _start_job_run(job, on_line=on_line)
        if code != 0:
            return code
        started.append((job, run_id or ""))

    jobs = [job for job, _ in started]
    if on_line:
        on_line("\n=== Waiting for all shards to finish ===")
    code = wait_for_jobs(jobs, on_line=on_line, timeout_seconds=14400.0)
    for job, _ in started:
        tail_job_logs(job, on_line=on_line)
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
    sequential_shards: bool = False,
) -> int:
    """Run 4 shard jobs (parallel by default), merge, optionally download params.json."""
    if not northflank_available():
        if on_line:
            on_line("Install Northflank CLI and run: northflank login")
        return 127

    if on_line:
        on_line(f"Project: {project_id()}")
        if sequential_shards:
            on_line("Shard jobs run one-at-a-time (--sequential).")
        else:
            on_line("Shard jobs run in parallel; merge runs after all four finish.")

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

    if run_shards_parallel(on_line=on_line, sequential=sequential_shards) != 0:
        return 1

    if run_merge(on_line=on_line) != 0:
        return 1

    if download:
        return download_params(on_line=on_line)
    return 0
