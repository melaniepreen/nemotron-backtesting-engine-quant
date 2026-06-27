"""Tkinter ops console — Nemotron chat + Y/N task automation."""

from __future__ import annotations

import queue
import sys
import threading
import tkinter as tk
from collections.abc import Callable
from tkinter import messagebox, scrolledtext, ttk

from quanthack.ops.agent import OpsCopilot
from quanthack.ops.tasks import (
    close_positions,
    load_validated_summary,
    northflank_available,
    northflank_download_params,
    run_all_validation_shards,
    run_daily_report,
    run_full_northflank_pipeline,
    run_live_trading,
)


class OpsConsoleApp(tk.Tk):
    """Ops console for scripts/run_ops_agent.py."""

    _BTN_FONT = ("Helvetica", 12) if sys.platform == "darwin" else ("Segoe UI", 10)
    _BTN_OPTS = {"padx": 10, "pady": 4, "font": _BTN_FONT}

    def __init__(self) -> None:
        super().__init__()
        self.title("QuantHack — Nemotron Ops Console")
        self.geometry("920x680")
        self.minsize(720, 520)

        if sys.platform == "darwin":
            style = ttk.Style(self)
            style.theme_use("clam")

        self._copilot = OpsCopilot()
        self._work_q: queue.Queue[tuple[str, Callable[[], int] | None]] = queue.Queue()
        self._busy = False

        self._build_layout()
        self.after(100, self._on_startup)
        self.after(200, self._poll_work)

    def _action_button(self, parent: tk.Misc, text: str, command: Callable[[], None]) -> tk.Button:
        """Native button — ttk.Button is often invisible on macOS."""
        return tk.Button(parent, text=text, command=command, **self._BTN_OPTS)

    def _build_layout(self) -> None:
        header = ttk.Label(
            self,
            text="Nemotron 3 Ultra Ops Console",
            font=("Helvetica", 16, "bold") if sys.platform == "darwin" else ("Segoe UI", 14, "bold"),
        )
        header.pack(pady=(10, 4))

        sub = ttk.Label(self, text=f"Model: {self._copilot.model_label}")
        sub.pack()

        actions = ttk.LabelFrame(self, text="Actions")
        actions.pack(fill=tk.X, padx=10, pady=8)

        row1 = tk.Frame(actions)
        row1.pack(fill=tk.X, padx=6, pady=(6, 3))
        self._action_button(row1, "1. Run validation", self._prompt_validation).pack(
            side=tk.LEFT, padx=4,
        )
        nf_label = "1b. Northflank" if northflank_available() else "1b. Northflank (no CLI)"
        self._action_button(row1, nf_label, self._prompt_northflank).pack(side=tk.LEFT, padx=4)
        self._action_button(row1, "DL params.json", self._prompt_download_params).pack(
            side=tk.LEFT, padx=4,
        )

        row2 = tk.Frame(actions)
        row2.pack(fill=tk.X, padx=6, pady=(3, 6))
        self._action_button(row2, "2. Run live", self._prompt_live).pack(side=tk.LEFT, padx=4)
        self._action_button(row2, "3. Close positions", self._prompt_close).pack(side=tk.LEFT, padx=4)
        self._action_button(row2, "4. Daily report", self._prompt_daily).pack(side=tk.LEFT, padx=4)
        self._action_button(row2, "Workflow (all prompts)", self._run_startup_workflow).pack(
            side=tk.LEFT, padx=12,
        )

        paned = ttk.Panedwindow(self, orient=tk.VERTICAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)

        chat_frame = ttk.LabelFrame(paned, text="Talk to Nemotron")
        log_frame = ttk.LabelFrame(paned, text="Terminal output")
        paned.add(chat_frame, weight=2)
        paned.add(log_frame, weight=3)

        self._chat = scrolledtext.ScrolledText(chat_frame, height=12, wrap=tk.WORD, font=("Consolas", 10))
        self._chat.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        self._chat.configure(state=tk.DISABLED)

        entry_row = ttk.Frame(chat_frame)
        entry_row.pack(fill=tk.X, padx=6, pady=(0, 6))
        self._entry = ttk.Entry(entry_row)
        self._entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self._entry.bind("<Return>", self._on_chat_send)
        self._action_button(entry_row, "Send", self._on_chat_send).pack(side=tk.RIGHT)

        self._log = scrolledtext.ScrolledText(log_frame, height=14, wrap=tk.WORD, font=("Consolas", 9))
        self._log.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        self._log.configure(state=tk.DISABLED)

        self._status = ttk.Label(self, text="Ready", relief=tk.SUNKEN, anchor=tk.W)
        self._status.pack(fill=tk.X, side=tk.BOTTOM)

    def _append_chat(self, speaker: str, text: str) -> None:
        self._chat.configure(state=tk.NORMAL)
        self._chat.insert(tk.END, f"{speaker}: {text}\n\n")
        self._chat.see(tk.END)
        self._chat.configure(state=tk.DISABLED)

    def _append_log(self, line: str) -> None:
        self._log.configure(state=tk.NORMAL)
        self._log.insert(tk.END, line + "\n")
        self._log.see(tk.END)
        self._log.configure(state=tk.DISABLED)

    def _set_status(self, text: str) -> None:
        self._status.configure(text=text)

    def _on_startup(self) -> None:
        self._append_chat("Nemotron", self._copilot.greet())
        self._append_chat(
            "Nemotron",
            "Use the action buttons above, or click Workflow to run the full Y/N prompt sequence.",
        )

    def _on_chat_send(self, _event=None) -> None:
        msg = self._entry.get().strip()
        if not msg:
            return
        self._entry.delete(0, tk.END)
        self._append_chat("You", msg)
        self._set_status("Nemotron thinking...")
        threading.Thread(target=self._chat_worker, args=(msg,), daemon=True).start()

    def _chat_worker(self, msg: str) -> None:
        reply = self._copilot.ask(msg)
        self.after(0, lambda: self._finish_chat(reply))

    def _finish_chat(self, reply: str) -> None:
        self._append_chat("Nemotron", reply)
        self._set_status("Ready")

    def _ask_yes_no(self, title: str, message: str) -> bool:
        return messagebox.askyesno(title, message, parent=self)

    def _enqueue_task(self, label: str, fn: Callable[[], int]) -> None:
        if self._busy:
            messagebox.showwarning("Busy", "Wait for the current job to finish.", parent=self)
            return
        self._work_q.put((label, fn))

    def _poll_work(self) -> None:
        try:
            label, fn = self._work_q.get_nowait()
        except queue.Empty:
            self.after(200, self._poll_work)
            return
        if fn is None:
            self.after(200, self._poll_work)
            return
        self._busy = True
        self._set_status(f"Running: {label}")
        self._append_log(f"\n>>> {label}")
        threading.Thread(target=self._task_worker, args=(label, fn), daemon=True).start()
        self.after(200, self._poll_work)

    def _task_worker(self, label: str, fn: Callable[..., int]) -> None:
        def on_line(line: str) -> None:
            self.after(0, lambda l=line: self._append_log(l))

        code = fn(on_line=on_line)
        self.after(0, lambda: self._finish_task(label, code))

    def _finish_task(self, label: str, code: int) -> None:
        status = "OK" if code == 0 else f"FAILED (exit {code})"
        self._append_log(f"<<< {label}: {status}\n")
        self._set_status(f"{label}: {status}")
        self._busy = False

    def _run_startup_workflow(self) -> None:
        if self._busy:
            return
        self.after(50, self._workflow_step_validation)

    def _workflow_step_validation(self) -> None:
        msg = (
            "Run ALL validation jobs in one command?\n\n"
            "This runs 4 Northflank-equivalent shards (EMA/VG × FX/crypto) "
            "then merges into config/params.json.\n\n"
            "RUN? (Y/N)"
        )
        if self._ask_yes_no("1. Validation", msg):
            self._enqueue_task("Validation (4 shards + merge)", run_all_validation_shards)
        self.after(100, self._workflow_step_live)

    def _workflow_step_live(self) -> None:
        summary = load_validated_summary()
        sym_list = ", ".join(summary["symbols"]) if summary["symbols"] else "(none)"
        detail = "\n".join(summary["detail_lines"]) if summary["detail_lines"] else "  (run validation first)"
        msg = (
            f"Run live trading on validated symbols?\n\n"
            f"Report / narration model: {summary['llm_route']}\n"
            f"Validated ({summary['count']}): {sym_list}\n"
            f"{detail}\n\n"
            "Starts scripts/run_live.py (15-min loop). RUN? (Y/N)"
        )
        if not self._ask_yes_no("2. Live trading", msg):
            self.after(100, self._workflow_step_close)
            return
        demo = self._ask_yes_no("Demo mode?", "Run in DEMO mode (no real orders)?")
        self._enqueue_task(
            "Live trading",
            lambda on_line=None: run_live_trading(demo=demo, on_line=on_line),
        )
        self.after(100, self._workflow_step_close)

    def _workflow_step_close(self) -> None:
        msg = "Close / execute your open positions?\n\nRUN? (Y/N)"
        if not self._ask_yes_no("3. Close positions", msg):
            self.after(100, self._workflow_step_daily)
            return
        if not self._ask_yes_no("ARE YOU SURE?", "This will close this bot's MT5 positions at market."):
            self.after(100, self._workflow_step_daily)
            return
        self._enqueue_task(
            "Close positions",
            lambda on_line=None: close_positions(demo=False, on_line=on_line),
        )
        self.after(100, self._workflow_step_daily)

    def _workflow_step_daily(self) -> None:
        summary = load_validated_summary()
        msg = (
            f"Generate daily report PDF?\n\n"
            f"Model: {summary['llm_route']}\n"
            f"Trader: uses DAILY_REPORT_TRADER_NAME env var\n\n"
            "RUN? (Y/N)"
        )
        if self._ask_yes_no("4. Daily report", msg):
            self._enqueue_task("Daily report", run_daily_report)
        self._append_chat("Nemotron", "Workflow prompts complete. Chat anytime or use the buttons.")

    def _prompt_validation(self) -> None:
        local_msg = (
            "Run all 4 validation shards + merge LOCALLY on this PC?\n"
            "(Uses data/history parquet on disk.)\n\nRUN? (Y/N)"
        )
        nf_msg = (
            "Run Northflank pipeline via CLI instead?\n"
            "(upload-help → 4 shards → merge → download params.json)\n\nRUN on Northflank? (Y/N)"
        )
        if self._ask_yes_no("Validation", local_msg):
            self._enqueue_task("Validation (4 shards + merge)", run_all_validation_shards)
            return
        if northflank_available() and self._ask_yes_no("Northflank validation", nf_msg):
            skip_upload = self._ask_yes_no(
                "Skip upload?",
                "Parquet already on the Northflank volume?\n\nYes = skip upload-help step",
            )
            self._enqueue_task(
                "Northflank (shards + merge + download)",
                lambda on_line=None: run_full_northflank_pipeline(
                    on_line=on_line, skip_upload=skip_upload, download=True,
                ),
            )

    def _prompt_northflank(self) -> None:
        if not northflank_available():
            messagebox.showerror(
                "Northflank CLI",
                "Install the Northflank CLI and run: northflank login",
                parent=self,
            )
            return
        skip_upload = self._ask_yes_no(
            "Northflank pipeline",
            "Parquet already on the Northflank volume (davoid)?\n\n"
            "Yes = skip upload-help\nNo = start upload-help and upload from data/history",
        )
        if not self._ask_yes_no(
            "Confirm",
            "Run 4 shard jobs → merge → download params.json via CLI?\n"
            "(VG shards may take 1+ hours each.)\n\nRUN? (Y/N)",
        ):
            return
        self._enqueue_task(
            "Northflank (shards + merge + download)",
            lambda on_line=None: run_full_northflank_pipeline(
                on_line=on_line, skip_upload=skip_upload, download=True,
            ),
        )

    def _prompt_download_params(self) -> None:
        if not northflank_available():
            messagebox.showerror(
                "Northflank CLI",
                "Install the Northflank CLI and run: northflank login",
                parent=self,
            )
            return
        if self._ask_yes_no(
            "Download params.json",
            "Download config/params.json from Northflank validate-merge?\n\n"
            "Requires: northflank login, all 4 shard jobs SUCCESS, merge job with "
            "/app/config volume mount.\n\n"
            "If no pod is running, this will start validate-merge briefly to fetch the file.\n\n"
            "RUN? (Y/N)",
        ):
            self._enqueue_task(
                "Download params.json",
                lambda on_line=None: northflank_download_params(on_line=on_line),
            )

    def _prompt_live(self) -> None:
        summary = load_validated_summary()
        sym_list = ", ".join(summary["symbols"]) if summary["symbols"] else "(none)"
        if not self._ask_yes_no(
            "Live trading",
            f"Run {summary['llm_route']} live pipeline on validated: {sym_list}?\n\nRUN? (Y/N)",
        ):
            return
        demo = self._ask_yes_no("Demo mode?", "Dry-run without sending orders?")
        self._enqueue_task(
            "Live trading",
            lambda on_line=None: run_live_trading(demo=demo, on_line=on_line),
        )

    def _prompt_close(self) -> None:
        if not self._ask_yes_no("Close positions", "Close this bot's open positions?\n\nRUN? (Y/N)"):
            return
        if not self._ask_yes_no("ARE YOU SURE?", "Confirm close at market."):
            return
        self._enqueue_task(
            "Close positions",
            lambda on_line=None: close_positions(demo=False, on_line=on_line),
        )

    def _prompt_daily(self) -> None:
        if self._ask_yes_no("Daily report", "Generate Nemotron daily PDF on Desktop?\n\nRUN? (Y/N)"):
            self._enqueue_task("Daily report", run_daily_report)


def launch_console() -> None:
    app = OpsConsoleApp()
    app.mainloop()
