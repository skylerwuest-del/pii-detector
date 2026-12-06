"""Desktop GUI for the PII Detection Agent (Tkinter: part of Python, no extra install).

It drives the same engine and keeps the same safety rules as the terminal app:
scans need an authorized folder, a full-computer scan needs the typed word SCAN,
opening file contents after it needs the typed word INSPECT, matched values are
never shown, and nothing is permanently deleted. Long jobs run in a background
thread with progress and Cancel, so the window never freezes.

Start it with `python gui.py`, `python main.py gui`, or run.bat option G.
"""
import contextlib
import csv
import datetime
import io
import json
import os
import queue
import subprocess
import sys
import threading
import traceback
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, font, messagebox
import config
import gui_charts as charts

APP_TITLE = "PII Detection Agent"
BINS = 20


# ---------------------------------------------------------------- background work
class QueueWriter(io.TextIOBase):
    """Sends print() output from a job to the Log tab."""
    def __init__(self, target):
        self.target = target

    def write(self, text):
        if text:
            self.target.put(("log", text))
        return len(text)

    def isatty(self):
        return False


class Worker:
    """Runs one job at a time off the UI thread; results and progress come back through a queue."""
    def __init__(self, app, synchronous=False):
        self.app, self.synchronous = app, synchronous
        self.queue = queue.Queue()
        self.cancel = threading.Event()
        self.busy = False
        if not synchronous:
            app.root.after(100, self.poll)

    def start(self, label, job, on_done=None):
        if self.busy:
            messagebox.showinfo(APP_TITLE, "Another task is still running. Wait for it or press Cancel.")
            return False
        self.busy = True
        self.cancel.clear()
        self.app.set_busy(label)

        def run():
            try:
                with contextlib.redirect_stdout(QueueWriter(self.queue)):
                    result = job(self.cancel)
                self.queue.put(("done", on_done, result))
            except BaseException as error:  # Report every failure in the window, never crash it.
                self.queue.put(("error", label, f"{type(error).__name__}: {error}", traceback.format_exc()))
        if self.synchronous:
            run()
            self.drain()
        else:
            threading.Thread(target=run, daemon=True).start()
        return True

    def post(self, function, *args):
        """Ask the UI thread to call function(*args) (Tk may only be touched from that thread)."""
        if self.synchronous:
            function(*args)
        else:
            self.queue.put(("call", function, args))

    def poll(self):
        self.drain()
        self.app.root.after(100, self.poll)

    def drain(self):
        while True:
            try:
                item = self.queue.get_nowait()
            except queue.Empty:
                return
            kind = item[0]
            if kind == "log":
                self.app.log(item[1])
            elif kind == "call":
                item[1](*item[2])
            elif kind == "done":
                self.busy = False
                self.app.set_idle()
                if item[1]:
                    item[1](item[2])
            elif kind == "error":
                self.busy = False
                self.app.set_idle()
                self.app.log(item[3])
                messagebox.showerror(APP_TITLE, f"{item[1]} failed:\n\n{item[2]}\n\nDetails are in the Log tab.")


# ---------------------------------------------------------------- small helpers
def open_path(path):
    """Open a file or folder with its default application (arguments as a list, never a shell)."""
    path = str(path)
    if os.name == "nt":
        os.startfile(path)  # noqa: S606 - the user's own file or folder
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def ask_typed(parent, title, message, word):
    """Approval that requires typing an exact word (same rule as the terminal prompts)."""
    dialog = tk.Toplevel(parent)
    dialog.title(title)
    dialog.transient(parent)
    dialog.resizable(False, False)
    result = {"ok": False}
    frame = ttk.Frame(dialog, padding=16)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text=message, wraplength=460, justify="left").pack(anchor="w")
    ttk.Label(frame, text=f"Type {word} to approve:", style="Bold.TLabel").pack(anchor="w", pady=(12, 4))
    entry = ttk.Entry(frame, width=20)
    entry.pack(anchor="w")
    buttons = ttk.Frame(frame)
    buttons.pack(fill="x", pady=(14, 0))
    approve = ttk.Button(buttons, text="Approve", state="disabled")
    approve.pack(side="right")
    ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="right", padx=(0, 8))

    def changed(*_):
        approve.configure(state="normal" if entry.get().strip() == word else "disabled")

    def accept(*_):
        if entry.get().strip() == word:
            result["ok"] = True
            dialog.destroy()
    entry.bind("<KeyRelease>", changed)
    entry.bind("<Return>", accept)
    approve.configure(command=accept)
    entry.focus_set()
    dialog.grab_set()
    parent.wait_window(dialog)
    return result["ok"]


class Card(ttk.Frame):
    """A labeled number (stat tile)."""
    def __init__(self, master, label):
        super().__init__(master, style="Card.TFrame", padding=(12, 8))
        ttk.Label(self, text=label, style="CardLabel.TLabel").pack(anchor="w")
        self.value = ttk.Label(self, text="-", style="CardValue.TLabel")
        self.value.pack(anchor="w")

    def set(self, text):
        self.value.configure(text=text)


def make_tree(master, columns, widths, height=10):
    """Sortable table with scrolling in both directions."""
    frame = ttk.Frame(master)
    tree = ttk.Treeview(frame, columns=[c for c, _ in columns], show="headings", height=height)
    heading_font = font.Font(root=master, font=charts.FONT_TITLE)
    for (column, heading), width in zip(columns, widths):
        tree.heading(column, text=heading, command=lambda c=column: sort_tree(tree, c))
        minimum = heading_font.measure(heading) + 16
        tree.column(column, width=max(width, minimum), minwidth=minimum,
                    stretch=column in ("path", "file", "original", "folder", "detail", "method"),
                    anchor="e" if column in ("rank", "score", "files", "flagged", "mean", "max", "count") else "w")
    scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    horizontal = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=scroll.set, xscrollcommand=horizontal.set)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)
    tree.grid(row=0, column=0, sticky="nsew")
    scroll.grid(row=0, column=1, sticky="ns")
    horizontal.grid(row=1, column=0, sticky="ew")
    return frame, tree


def sort_tree(tree, column):
    rows = [(tree.set(item, column), item) for item in tree.get_children("")]
    descending = getattr(tree, "_sort", (None, False)) == (column, False)
    def key(pair):
        text = pair[0].replace(",", "")
        try:
            return (0, float(text))
        except ValueError:
            return (1, text.lower())
    rows.sort(key=key, reverse=descending)
    for index, (_, item) in enumerate(rows):
        tree.move(item, "", index)
    tree._sort = (column, descending)


# ---------------------------------------------------------------- results (shared by both scan modes)
class ResultsView(ttk.Frame):
    """Summary tiles, filterable ranked table, verification table and charts for one ranking database."""
    def __init__(self, master, app, full):
        super().__init__(master)
        self.app, self.full = app, full
        self.offset = 0
        self.paths = {}  # table row id -> absolute path
        self.verified_paths = {}
        cards = ttk.Frame(self)
        cards.pack(fill="x", pady=(0, 8))
        self.cards = {}
        for key, label in (("files", "Files evaluated"), ("flagged", "Above threshold"), ("verified", "Verified with PII"),
                           ("changes", "New / changed"), ("time", "Scan time")):
            card = Card(cards, label)
            card.pack(side="left", fill="x", expand=True, padx=(0, 8))
            self.cards[key] = card

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        right = ttk.Frame(body)
        body.add(left, weight=3)
        body.add(right, weight=2)

        filters = ttk.Frame(left)
        filters.pack(fill="x")
        self.high = tk.BooleanVar(value=False)
        self.changed = tk.BooleanVar(value=False)
        self.extension = tk.StringVar()
        self.folder = tk.StringVar()
        ttk.Checkbutton(filters, text="Above threshold", variable=self.high, command=self.reload).pack(side="left")
        ttk.Checkbutton(filters, text="New/changed only", variable=self.changed, command=self.reload).pack(side="left", padx=8)
        ttk.Label(filters, text="Type").pack(side="left")
        ext = ttk.Entry(filters, textvariable=self.extension, width=7)
        ext.pack(side="left", padx=(4, 8))
        ttk.Label(filters, text="Folder").pack(side="left")
        folder = ttk.Entry(filters, textvariable=self.folder, width=14)
        folder.pack(side="left", padx=4)
        for entry in (ext, folder):
            entry.bind("<Return>", lambda e: self.reload())
        ttk.Button(filters, text="Apply", command=self.reload).pack(side="left", padx=4)
        self.count_label = ttk.Label(filters, text="", style="Muted.TLabel")
        self.count_label.pack(side="right")

        table, self.table = make_tree(left, [("rank", "#"), ("risk", "Risk"), ("score", "Score"), ("path", "Path"),
                                             ("readable", "Readable"), ("change", "Change")],
                                      [44, 70, 70, 380, 70, 70], height=9)
        table.pack(fill="both", expand=True, pady=(6, 0))
        self.table.bind("<Double-1>", lambda e: self.open_selected(self.table))
        more = ttk.Frame(left)
        more.pack(fill="x", pady=4)
        ttk.Button(more, text="Load more", command=self.load_more).pack(side="left")
        ttk.Button(more, text="Open file", command=lambda: self.open_selected(self.table)).pack(side="left", padx=4)
        ttk.Button(more, text="Open folder", command=lambda: self.open_selected(self.table, folder=True)).pack(side="left")
        ttk.Button(more, text="HTML report", command=self.report).pack(side="right")

        ttk.Label(left, text="Content verification (counts only; matched values are never shown)",
                  style="Bold.TLabel").pack(anchor="w", pady=(8, 2))
        verify, self.verify = make_tree(left, [("severity", "Severity"), ("file", "File"), ("detail", "Indicators"),
                                               ("score", "Score")], [90, 330, 260, 70], height=7)
        verify.pack(fill="both", expand=True)
        self.verify.bind("<Double-1>", lambda e: self.open_selected(self.verify))

        tabs = ttk.Notebook(right)
        tabs.pack(fill="both", expand=True, padx=(8, 0))
        theme = app.theme
        self.histogram = charts.ColumnChart(tabs, title="Score distribution", x_label="CNN score",
                                            subtitle="files per score band; dashed line = decision threshold",
                                            theme=theme, height=260)
        self.folders = charts.BarChart(tabs, title="Riskiest folders", subtitle="files above the threshold",
                                       theme=theme, height=260)
        self.indicators = charts.BarChart(tabs, title="Indicators found", subtitle="occurrences across verified files",
                                          theme=theme, height=260)
        self.histogram.empty_text = self.folders.empty_text = self.indicators.empty_text = "Run a scan to see this chart"
        for chart, label in ((self.histogram, "Scores"), (self.folders, "Folders"), (self.indicators, "Indicators")):
            tabs.add(chart, text=label)
            app.charts.append(chart)

    def database(self):
        from inference import database_for
        return database_for(self.full)

    def filters(self):
        return dict(high=self.high.get(), extension=self.extension.get().strip() or None,
                    folder=self.folder.get().strip() or None, changed=self.changed.get())

    def reload(self):
        self.offset = 0
        self.paths = {}
        self.table.delete(*self.table.get_children())
        self.load_more()

    def load_more(self):
        from inference import query_results, read_meta
        from inspection import supported
        database = self.database()
        if not database.is_file():
            self.count_label.configure(text="No scan yet")
            return
        rows, total, threshold = query_results(database, offset=self.offset, limit=200, **self.filters())
        multi = len(read_meta(database).get("roots", [])) > 1
        for rank, (path, root, score, status) in enumerate(rows, self.offset + 1):
            try:
                shown = path if multi else Path(path).relative_to(root).as_posix()
            except ValueError:
                shown = path
            risk = "HIGH" if score >= max(threshold, 0.8) else "MEDIUM" if score >= threshold else "low"
            self.table.insert("", "end", iid=f"r{rank}", values=(rank, risk, f"{score:.4f}", shown,
                                                                 "yes" if supported(path) else "no",
                                                                 "" if status == "unchanged" else status))
            self.paths[f"r{rank}"] = path
        self.offset += len(rows)
        self.count_label.configure(text=f"showing {self.offset:,} of {total:,}")

    def show(self, results=None):
        """Refresh everything from the database (and optionally fresh verification results)."""
        from inference import read_meta, folder_risk, score_histogram, query_results
        database = self.database()
        if not database.is_file():
            return
        meta = read_meta(database)
        threshold = float(meta.get("threshold", config.PREDICTION_THRESHOLD))
        total = meta.get("files", 0)
        flagged = query_results(database, high=True, limit=0)[1]
        statuses = meta.get("statuses", {})
        self.cards["files"].set(f"{total:,}")
        self.cards["flagged"].set(f"{flagged:,}  ({100 * flagged / max(1, total):.0f}%)")
        self.cards["changes"].set(f"{statuses.get('new', 0):,} / {statuses.get('changed', 0):,}")
        self.cards["time"].set(f"{meta.get('elapsed', 0):.1f} s" + ("" if meta.get("complete") else " (cancelled)"))
        self.reload()
        counts = score_histogram(database, BINS)
        self.histogram.set_data(counts, x_labels=[f"{i / BINS:.1f}" for i in range(BINS)],
                                details=[f"scores {i / BINS:.2f}-{(i + 1) / BINS:.2f}: {n:,} files" for i, n in enumerate(counts)],
                                marker=threshold * BINS, marker_label=f"threshold {threshold:.2f}")
        folders = [f for f in folder_risk(database, depth=1, limit=10) if f["flagged"]] or folder_risk(database, depth=1, limit=10)
        self.folders.set_data([(f["folder"], f["flagged"]) for f in folders],
                              details=[f"{f['folder']}\n{f['flagged']:,} of {f['files']:,} files above threshold\n"
                                       f"mean {f['mean']:.3f}, max {f['max']:.3f}" for f in folders])
        if results is None:
            results = self.read_report(meta.get("roots", []))
        self.show_verification(results)

    def read_report(self, roots):
        report = config.OUTPUT_DIRECTORY / "inspection_report.csv"
        try:
            with report.open(encoding="utf-8") as handle:
                rows = [r for r in csv.DictReader(handle) if r.get("scan_root") in roots]
        except OSError:
            return []
        out = []
        for r in rows:
            counts = dict(part.split("=") for part in r.get("indicator_counts", "").split(";") if "=" in part)
            out.append((dict(path=r["absolute_path"], root=r["scan_root"], score=float(r["cnn_score"])),
                        dict(status=r["status"], severity=r.get("severity", "None"),
                             counts={k: int(v) for k, v in counts.items()})))
        return out

    def show_verification(self, results):
        self.verify.delete(*self.verify.get_children())
        self.verified_paths.clear()
        totals = {}
        verified = 0
        for index, (candidate, result) in enumerate(results):
            counts = result.get("counts", {})
            if counts:
                verified += 1
                severity = result.get("severity", "None").upper()
            else:
                severity = {"Metadata clues detected": "CLUE", "Inspection failed": "UNREADABLE"}.get(result["status"], "none")
            for name, n in counts.items():
                totals[name] = totals.get(name, 0) + n
            detail = ", ".join(f"{k} x{v}" for k, v in counts.items()) or result["status"]
            item = f"v{index}"
            path = Path(candidate["path"])
            root = Path(candidate["root"]) if candidate.get("root") else None
            display = path.relative_to(root).as_posix() if root and path.is_relative_to(root) and not self.full else str(path)
            self.verified_paths[item] = path
            self.verify.insert("", "end", iid=item, values=(severity, display, detail, f"{candidate['score']:.4f}"))
        self.cards["verified"].set(f"{verified} of {len(results)}" if results else "not run")
        ranked = sorted(totals.items(), key=lambda kv: -kv[1])
        self.indicators.set_data(ranked, details=[f"{k}: {v:,} occurrences" for k, v in ranked])

    def open_selected(self, tree, folder=False):
        selection = tree.selection()
        if not selection:
            messagebox.showinfo(APP_TITLE, "Select a row first.")
            return
        item = selection[0]
        path = self.paths.get(item) if tree is self.table else self.verified_paths.get(item)
        if not path:
            return
        target = Path(path).parent if folder else Path(path)
        if not target.exists():
            messagebox.showwarning(APP_TITLE, f"{target} no longer exists.")
            return
        open_path(target)

    def report(self):
        from report import write_html_report
        try:
            path = write_html_report(full=self.full)
        except OSError as error:
            messagebox.showinfo(APP_TITLE, str(error))
            return
        self.app.log(f"HTML report written: {path}\n")
        webbrowser.open(path.resolve().as_uri())


# ---------------------------------------------------------------- tabs
class ScanTab(ttk.Frame):
    """Controlled scan of one authorized folder (the navigator's select + scan)."""
    def __init__(self, master, app):
        super().__init__(master, padding=12)
        self.app = app
        row = ttk.Frame(self)
        row.pack(fill="x")
        ttk.Label(row, text="Folder to scan").pack(side="left")
        self.folder = tk.StringVar(value=str(config.TEST_DIRECTORY if config.TEST_DIRECTORY.exists() else Path.home()))
        ttk.Entry(row, textvariable=self.folder).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(row, text="Browse...", command=self.browse).pack(side="left")
        ttk.Button(row, text="Preview", command=self.preview).pack(side="left", padx=(6, 0))

        places = ttk.Frame(self)
        places.pack(fill="x", pady=(6, 0))
        ttk.Label(places, text="Quick picks:", style="Muted.TLabel").pack(side="left")
        from scanner import quick_pick_folders
        ttk.Button(places, text="Synthetic demo", style="Link.TButton",
                   command=self.pick_demo).pack(side="left", padx=2)
        for name, place in quick_pick_folders().items():
            ttk.Button(places, text=name, style="Link.TButton",
                       command=lambda p=place: self.pick_folder(p)).pack(side="left", padx=2)

        options = ttk.Frame(self)
        options.pack(fill="x", pady=8)
        self.authorized = tk.BooleanVar(value=False)
        ttk.Checkbutton(options, text="I own this folder or am authorized to audit it", variable=self.authorized,
                        command=self.update_buttons).pack(side="left")
        self.verify = tk.BooleanVar(value=True)
        ttk.Checkbutton(options, text="Verify contents of the top", variable=self.verify).pack(side="left", padx=(16, 4))
        self.top = tk.IntVar(value=config.TOP_K_FILES)
        ttk.Spinbox(options, from_=0, to=500, textvariable=self.top, width=5).pack(side="left")
        ttk.Label(options, text="files").pack(side="left", padx=(4, 0))

        actions = ttk.Frame(self)
        actions.pack(fill="x")
        self.scan_button = ttk.Button(actions, text="Scan", style="Accent.TButton", command=self.scan, state="disabled")
        self.scan_button.pack(side="left")
        ttk.Button(actions, text="Verify top files again", command=self.reverify).pack(side="left", padx=6)
        self.progress = ttk.Progressbar(actions, mode="indeterminate", length=180)
        self.progress.pack(side="left", padx=12)
        self.status = ttk.Label(actions, text="", style="Muted.TLabel")
        self.status.pack(side="left")
        self.folder.trace_add("write", self.folder_changed)

        self.results = ResultsView(self, app, full=False)
        self.results.pack(fill="both", expand=True, pady=(10, 0))
        self.results.show()

    def update_buttons(self):
        self.scan_button.configure(state="normal" if self.authorized.get() else "disabled")

    def folder_changed(self, *_):
        self.authorized.set(False)
        self.update_buttons()
        self.status.configure(text="")

    def pick_folder(self, path):
        from scanner import safe_path
        try:
            path = safe_path(path, path)
            if not path.is_dir():
                raise ValueError(f"Folder unavailable: {path}")
        except (OSError, ValueError) as error:
            messagebox.showerror(APP_TITLE, str(error))
            return
        self.folder.set(str(path))
        self.status.configure(text="Folder selected. Confirm access, then click Scan.")

    def pick_demo(self):
        from generate_data import generate_demo
        try:
            generate_demo()
        except (OSError, ValueError) as error:
            messagebox.showerror(APP_TITLE, f"Could not create the synthetic demo. {error}")
            return
        self.pick_folder(config.TEST_DIRECTORY)

    def browse(self):
        chosen = filedialog.askdirectory(initialdir=self.folder.get() or str(Path.home()), title="Choose a folder to scan")
        if chosen:
            self.pick_folder(chosen)

    def root(self):
        from scanner import safe_path
        folder = self.folder.get().strip()
        if not folder or not Path(folder).is_dir():
            raise ValueError(f"Not a folder: {folder}")
        return safe_path(folder, folder)  # Rejects links/junctions as roots, like `select`.

    def preview(self):
        from scanner import Navigator
        try:
            nav = Navigator(self.root())
            lines = [str(nav.current)] + nav.tree_lines(2)
        except (OSError, ValueError) as error:
            messagebox.showerror(APP_TITLE, str(error))
            return
        window = tk.Toplevel(self)
        window.title("Folder preview")
        text = tk.Text(window, width=90, height=30, wrap="none")
        text.insert("1.0", "\n".join(lines))
        text.configure(state="disabled")
        text.pack(fill="both", expand=True)

    def scan(self):
        if not self.authorized.get():
            messagebox.showwarning(APP_TITLE, "Confirm you are authorized to audit this folder first.")
            return
        try:
            root = self.root()
        except (OSError, ValueError) as error:
            messagebox.showerror(APP_TITLE, str(error))
            return
        try:
            top = int(self.top.get())
        except (tk.TclError, ValueError):
            top = config.TOP_K_FILES
        if not self.app.require_model():
            return
        verify = self.verify.get()
        self.progress.start(12)

        def job(cancel):
            from inference import Predictor, scan, write_inspection_report
            from inspection import inspect_candidates
            previous, config.TOP_K_FILES = config.TOP_K_FILES, max(0, top)
            try:
                candidates = scan([root], predictor=Predictor(), quiet=True, cancel=cancel,
                                  on_progress=lambda n, r: self.app.worker.post(self.on_progress, n, r))
                results = inspect_candidates(candidates, approved=verify) if verify and not cancel.is_set() else []
                write_inspection_report(results)
                return results  # [] when verification was off: show "not run", not an old report.
            finally:
                config.TOP_K_FILES = previous
        self.app.worker.start(f"Scanning {root}", job, self.done)

    def on_progress(self, files, reused):
        self.status.configure(text=f"{files:,} files evaluated" + (f", {reused:,} scores reused" if reused else ""))

    def done(self, results):
        self.progress.stop()
        self.status.configure(text="Done. Review flagged files in the Review tab.")
        self.results.show(results)
        self.app.review_tab.reload()

    def reverify(self):
        from inference import RankedCandidates, read_meta, database_for, write_inspection_report
        from inspection import inspect_candidates
        database = database_for(False)
        if not database.is_file():
            messagebox.showinfo(APP_TITLE, "Scan a folder first.")
            return

        def job(cancel):
            results = inspect_candidates(RankedCandidates(database), approved=True)
            write_inspection_report(results)
            return results
        self.app.log(f"Verifying top files of {read_meta(database).get('roots')}\n")
        self.app.worker.start("Verifying top files", job, self.done)


class FullScanTab(ttk.Frame):
    """Full computer audit: typed SCAN approval, then a separate typed INSPECT approval."""
    def __init__(self, master, app):
        super().__init__(master, padding=12)
        self.app = app
        ttk.Label(self, text="Audit every fixed drive of this computer. Only proceed on a computer you own or are "
                             "explicitly authorized to audit. System folders are skipped and no permissions are "
                             "bypassed. Stage 1 reads file NAMES only; reading file contents needs a second approval.",
                  wraplength=900, justify="left").pack(anchor="w")
        row = ttk.Frame(self)
        row.pack(fill="x", pady=8)
        self.drives_label = ttk.Label(row, text="", style="Bold.TLabel")
        self.drives_label.pack(side="left")
        self.notice = ttk.Label(self, text="", style="Muted.TLabel")
        self.notice.pack(anchor="w")
        actions = ttk.Frame(self)
        actions.pack(fill="x", pady=6)
        self.start_button = ttk.Button(actions, text="Start full scan...", style="Accent.TButton", command=self.start)
        self.start_button.pack(side="left")
        self.progress = ttk.Progressbar(actions, mode="indeterminate", length=180)
        self.progress.pack(side="left", padx=12)
        self.status = ttk.Label(actions, text="", style="Muted.TLabel")
        self.status.pack(side="left")
        self.results = ResultsView(self, app, full=True)
        self.results.pack(fill="both", expand=True, pady=(10, 0))
        self.refresh()
        self.results.show()

    def drives(self):
        from scanner import fixed_drives
        try:
            return fixed_drives()
        except OSError:
            return []

    def refresh(self):
        from inference import interrupted_scan
        drives = self.drives()
        self.drives_label.configure(text="Fixed drives: " + (", ".join(map(str, drives)) if drives
                                                            else "none found (automatic discovery is Windows-only)"))
        self.start_button.configure(state="normal" if drives else "disabled")
        previous = interrupted_scan(full=True)
        self.notice.configure(text=f"A previous full scan stopped after {previous.get('files', 0):,} files; "
                                   "finished files keep their scores and will not be re-scored." if previous else "")

    def start(self):
        drives = self.drives()
        if not drives:
            return
        if config.FULL_SCAN_REQUIRE_CONFIRMATION and not ask_typed(
                self, "Approve full scan", "Scan the NAMES of all files on: " + ", ".join(map(str, drives))
                + "\n\nThis can take a long time. Cancel stops it and keeps finished work.", "SCAN"):
            self.app.log("Full scan cancelled: nothing was scanned.\n")
            return
        if not self.app.require_model():
            return
        self.progress.start(12)

        def job(cancel):
            from inference import Predictor, scan
            scan(drives, full=True, predictor=Predictor(), quiet=True, cancel=cancel,
                 on_progress=lambda n, r: self.app.worker.post(self.on_progress, n, r))
        self.app.worker.start("Full computer scan", job, self.scanned)

    def on_progress(self, files, reused):
        self.status.configure(text=f"{files:,} files evaluated" + (f", {reused:,} scores reused" if reused else ""))

    def scanned(self, _):
        from inference import RankedCandidates, database_for, write_inspection_report
        from inspection import inspect_candidates
        self.progress.stop()
        self.refresh()
        self.results.show([])
        if not config.FULL_SCAN_ALLOW_CONTENT_INSPECTION:
            return
        if not ask_typed(self, "Approve reading file contents",
                         f"Open ONLY the top {config.TOP_K_FILES} readable files to look for PII patterns? "
                         "Matched values are never shown.", "INSPECT"):
            self.app.log("Content inspection declined: no file contents were opened.\n")
            self.status.configure(text="Content inspection declined; no file contents were opened.")
            return

        def job(cancel):
            results = inspect_candidates(RankedCandidates(database_for(True)), approved=True)
            write_inspection_report(results)
            return results
        self.app.worker.start("Verifying top files", job, self.verified)

    def verified(self, results):
        self.status.configure(text="Done. Review flagged files in the Review tab.")
        self.results.show(results)
        self.app.review_tab.reload()


class ReviewTab(ttk.Frame):
    """Go through verified files: open, keep, not PII, quarantine, recycle; restore from quarantine."""
    def __init__(self, master, app):
        super().__init__(master, padding=12)
        self.app = app
        self.summary = {"kept": 0, "dismissed": 0, "quarantined": 0, "recycled": 0}
        top = ttk.Frame(self)
        top.pack(fill="x")
        ttk.Label(top, text="Files with PII indicators from the last verification. Nothing is permanently deleted; "
                            "every decision is saved as a training label.", style="Muted.TLabel").pack(side="left")
        self.include_clean = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Include files without indicators", variable=self.include_clean,
                        command=self.reload).pack(side="right")

        body = ttk.PanedWindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, pady=8)
        left = ttk.Frame(body)
        right = ttk.Frame(body)
        body.add(left, weight=3)
        body.add(right, weight=2)
        table, self.table = make_tree(left, [("severity", "Severity"), ("file", "File"), ("detail", "Indicators"),
                                             ("size", "Size")], [80, 380, 240, 80], height=12)
        table.pack(fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", lambda e: self.describe())
        actions = ttk.Frame(left)
        actions.pack(fill="x", pady=6)
        for text, command in (("Open", self.open_file), ("Open folder", self.open_folder),
                              ("Keep (is PII)", lambda: self.decide("keep")), ("Not PII", lambda: self.decide("not")),
                              ("Quarantine...", lambda: self.decide("quarantine")),
                              ("Recycle Bin...", lambda: self.decide("recycle")), ("Skip", self.skip)):
            ttk.Button(actions, text=text, command=command).pack(side="left", padx=(0, 4))
        self.detail = ttk.Label(left, text="Select a file.", style="Muted.TLabel", wraplength=700, justify="left")
        self.detail.pack(anchor="w")
        self.counts = ttk.Label(left, text="", style="Bold.TLabel")
        self.counts.pack(anchor="w", pady=(6, 0))

        self.severity_chart = charts.BarChart(right, title="Files by severity", subtitle="files waiting for review",
                                              theme=app.theme, height=200)
        self.severity_chart.empty_text = "Nothing to review"
        self.severity_chart.pack(fill="x", padx=(8, 0))
        app.charts.append(self.severity_chart)
        ttk.Label(right, text="Quarantine", style="Bold.TLabel").pack(anchor="w", padx=(8, 0), pady=(10, 2))
        quarantine, self.quarantine = make_tree(right, [("when", "Quarantined"), ("original", "Original location")],
                                                [120, 300], height=6)
        quarantine.pack(fill="both", expand=True, padx=(8, 0))
        ttk.Button(right, text="Restore selected", command=self.restore).pack(anchor="w", padx=(8, 0), pady=6)
        self.reload()

    def reload(self):
        from review import load_review_items, load_manifest, load_feedback
        self.items = {}
        self.table.delete(*self.table.get_children())
        severities = {}
        for index, item in enumerate(load_review_items(self.include_clean.get())):
            path = item["absolute_path"]
            try:
                size = charts.fmt(Path(path).stat().st_size) + " B"
            except OSError:
                size = "?"
            detail = item.get("indicator_counts", "").replace(";", ", ").replace("=", " x") or "no indicators"
            severity = item.get("severity", "None") if item.get("indicator_counts") else "None"
            severities[severity] = severities.get(severity, 0) + 1
            self.table.insert("", "end", iid=f"i{index}", values=(severity, path, detail, size))
            self.items[f"i{index}"] = item
        order = ["High", "Medium", "Low", "None"]
        color_key = {"High": "critical", "Medium": "serious", "Low": "warning", "None": "good"}
        present = [s for s in order if severities.get(s)]
        self.severity_chart.set_data([(s, severities[s]) for s in present],
                                     details=[f"{s}: {severities[s]} file(s)" for s in present],
                                     colors=[color_key[s] for s in present])
        self.quarantine.delete(*self.quarantine.get_children())
        for entry in load_manifest():
            if not entry.get("restored"):
                when = datetime.datetime.fromtimestamp(entry["time"]).strftime("%Y-%m-%d %H:%M")
                self.quarantine.insert("", "end", iid=entry["id"], values=(when, entry["original"]))
        self.counts.configure(text=", ".join(f"{n} {k}" for k, n in self.summary.items())
                              + f"  |  {len(load_feedback())} feedback labels saved")

    def selected(self):
        selection = self.table.selection()
        if not selection:
            messagebox.showinfo(APP_TITLE, "Select a file first.")
            return None, None
        return selection[0], self.items[selection[0]]

    def describe(self):
        key, item = (self.table.selection() or [None])[0], None
        if key:
            item = self.items.get(key)
        if item:
            self.detail.configure(text=f"{item['absolute_path']}\nseverity {item.get('severity')}  |  CNN score "
                                       f"{item.get('cnn_score')}  |  scan root {item.get('scan_root')}")

    def open_file(self):
        from review import open_file
        _, item = self.selected()
        if item:
            try:
                open_file(item["absolute_path"])
            except (OSError, ValueError) as error:
                messagebox.showerror(APP_TITLE, str(error))

    def open_folder(self):
        _, item = self.selected()
        if item:
            open_path(Path(item["absolute_path"]).parent)

    def decide(self, action):
        from review import record_feedback, quarantine, send_to_trash
        key, item = self.selected()
        if not item:
            return
        path = item["absolute_path"]
        root = item.get("scan_root") or str(Path(path).parent)
        try:
            size = Path(path).stat().st_size
        except OSError:
            size = None
        try:
            if action == "keep":
                record_feedback(path, root, 1, size)
                self.summary["kept"] += 1
            elif action == "not":
                record_feedback(path, root, 0, size)
                self.summary["dismissed"] += 1
            elif action == "quarantine":
                if not messagebox.askyesno(APP_TITLE, f"Move this file into the quarantine folder?\n\n{path}\n\n"
                                                      "You can restore it later from this tab."):
                    return
                target = quarantine(path)
                record_feedback(path, root, 1, size)
                self.summary["quarantined"] += 1
                self.app.log(f"Quarantined {path} -> {target}\n")
            elif action == "recycle":
                if not messagebox.askyesno(APP_TITLE, f"Send this file to the Recycle Bin / Trash?\n\n{path}\n\n"
                                                      "It can be restored from there."):
                    return
                where = send_to_trash(path)
                record_feedback(path, root, 1, size)
                self.summary["recycled"] += 1
                self.app.log(f"Moved {path} to {where}\n")
        except (OSError, ValueError) as error:
            messagebox.showerror(APP_TITLE, str(error))
            return
        self.advance(key)

    def skip(self):
        key, item = self.selected()
        if item:
            self.advance(key, remove=False)

    def advance(self, key, remove=True):
        following = self.table.next(key)
        if remove:
            self.table.delete(key)
            self.items.pop(key, None)
            self.reload_counts_only()
        if following:
            self.table.selection_set(following)
            self.table.see(following)

    def reload_counts_only(self):
        from review import load_feedback, load_manifest
        self.counts.configure(text=", ".join(f"{n} {k}" for k, n in self.summary.items())
                              + f"  |  {len(load_feedback())} feedback labels saved")
        self.quarantine.delete(*self.quarantine.get_children())
        for entry in load_manifest():
            if not entry.get("restored"):
                when = datetime.datetime.fromtimestamp(entry["time"]).strftime("%Y-%m-%d %H:%M")
                self.quarantine.insert("", "end", iid=entry["id"], values=(when, entry["original"]))

    def restore(self):
        from review import restore
        selection = self.quarantine.selection()
        if not selection:
            messagebox.showinfo(APP_TITLE, "Select a quarantined file first.")
            return
        try:
            original = restore(selection[0])
        except (OSError, ValueError) as error:
            messagebox.showerror(APP_TITLE, str(error))
            return
        self.app.log(f"Restored {original}\n")
        self.reload()


class ModelTab(ttk.Frame):
    """Manual experiment setup, saved runs, and explicitly selected evaluation."""
    def __init__(self, master, app):
        super().__init__(master, padding=12)
        from experiment_settings import FIELDS, defaults
        from experiments import NOTES

        self.app = app
        self.live = []
        self.runs = []
        self.displayed = None
        self.status = ttk.Label(self, text="", style="Bold.TLabel", wraplength=1000)
        self.status.pack(fill="x")
        self.dataset = ttk.Label(self, text="", wraplength=1000)
        self.dataset.pack(fill="x", pady=(2, 6))
        actions = ttk.Frame(self)
        actions.pack(fill="x")
        for label, command in (
            ("Generate Dataset", self.generate_dataset), ("Train Model", self.train_model),
            ("Evaluate Saved Model", self.evaluate_model), ("Compare Experiments", self.compare),
            ("Reset Parameters to Defaults", self.reset_parameters),
        ):
            ttk.Button(actions, text=label, command=command).pack(side="left", padx=(0, 5))
        self.progress = ttk.Progressbar(actions, mode="determinate", length=100)
        self.progress.pack(side="right", fill="x")
        self.views = ttk.Notebook(self)
        self.views.pack(fill="both", expand=True, pady=(8, 0))
        pages = {name: ttk.Frame(self.views, padding=8)
                 for name in ("Dataset", "Training", "Notes", "History", "Diagnostics",
                              "Errors and baseline")}
        for name, page in pages.items():
            self.views.add(page, text=name)
        self.training_view = pages["Diagnostics"]
        self.history_view = pages["History"]
        self.parameters = {}
        help_by_tab = {}
        for name, columns in (("Dataset", 2), ("Training", 3)):
            page = pages[name]
            for column in range(columns):
                page.columnconfigure(column, weight=1)
            help_by_tab[name] = tk.StringVar(value="Select a field to see what it controls.")
            ttk.Label(page, textvariable=help_by_tab[name], wraplength=850).grid(
                row=0, column=0, columnspan=columns, sticky="w", pady=(0, 8))
        sections = {"Dataset": pages["Dataset"]}
        for column, (section, title) in enumerate((
            ("Architecture", "Model architecture"), ("Training", "Training configuration"),
            ("Classification", "Classification"),
        )):
            frame = ttk.LabelFrame(pages["Training"], text=title, padding=8)
            frame.grid(row=1, column=column, sticky="new", padx=(0, 6))
            frame.columnconfigure(0, weight=1)
            sections[section] = frame
        indices = dict.fromkeys(sections, 0)
        baseline = defaults()
        for key, (section, label, explanation) in FIELDS.items():
            page = sections[section]
            index = indices[section]
            indices[section] += 1
            field = ttk.Frame(page, padding=(0, 2, 8, 2))
            dataset_field = section == "Dataset"
            row, column = (1 + index // 2, index % 2) if dataset_field else (index, 0)
            field.grid(row=row, column=column, sticky="ew")
            value = baseline[key]
            if isinstance(value, bool):
                variable = tk.BooleanVar(value=value)
                control = ttk.Checkbutton(field, text=label, variable=variable)
                control.pack(anchor="w")
            else:
                variable = tk.StringVar(value=str(value))
                ttk.Label(field, text=label).pack(side="left", padx=(0, 6))
                control = (ttk.Combobox(field, textvariable=variable, values=("auc", "loss"), state="readonly", width=9)
                           if key == "CHECKPOINT_BY" else ttk.Entry(field, textvariable=variable, width=11))
                control.pack(side="left")
            help_text = f"{label}. {explanation}"
            for event in ("<Enter>", "<FocusIn>"):
                help_var = help_by_tab["Dataset" if dataset_field else "Training"]
                control.bind(event, lambda _event, var=help_var, text=help_text: var.set(text))
            self.parameters[key] = variable
        self.epochs = self.parameters["EPOCHS"]
        self.name = tk.StringVar()
        notes = pages["Notes"]
        ttk.Label(notes, text="Experiment name").pack(anchor="w")
        ttk.Entry(notes, textvariable=self.name).pack(fill="x")
        self.notes = {}
        for row, (key, label) in enumerate(NOTES):
            panel = ttk.Frame(notes)
            panel.pack(fill="x", pady=2)
            ttk.Label(panel, text=label, width=36).pack(side="left", anchor="n")
            box = tk.Text(panel, height=2, wrap="word", font=charts.FONT)
            box.pack(side="left", fill="x", expand=True)
            self.notes[key] = box
        history = self.history_view
        ttk.Label(history, text="Select a run to inspect it. Use Ctrl or Shift to select runs for comparison.").pack(anchor="w")
        self.run_list = tk.Listbox(history, selectmode="extended", exportselection=False, height=9)
        self.run_list.pack(fill="both", expand=True, pady=4)
        self.run_list.bind("<<ListboxSelect>>", self.history_selected)
        row = ttk.Frame(history)
        row.pack(fill="x")
        for label, command in (
            ("Load Parameters and Notes", self.load_parameters), ("Save Edited Notes", self.save_notes),
            ("Activate Checkpoint", self.activate), ("Evaluate External CSV", self.evaluate_external),
            ("Export CSV", lambda: self.export(False)), ("Export HTML", lambda: self.export(True)),
        ):
            ttk.Button(row, text=label, command=command).pack(side="left", padx=(0, 4))
        self.metric_summary = tk.StringVar()
        ttk.Label(history, textvariable=self.metric_summary, wraplength=1000, justify="left").pack(fill="x", pady=6)
        grid = self.training_view
        self.diagnostic = ttk.Label(grid, wraplength=1000, justify="left")
        self.diagnostic.grid(row=0, column=0, columnspan=3, sticky="ew", pady=4)
        self.cohort = tk.StringVar(value="Synthetic validation")
        self.cohorts = ttk.Combobox(grid, textvariable=self.cohort, state="readonly")
        self.cohorts.grid(row=1, column=0, columnspan=3, sticky="ew")
        self.cohorts.bind("<<ComboboxSelected>>", lambda _event: self.show_metrics())
        ttk.Label(grid, textvariable=self.metric_summary, wraplength=1000).grid(
            row=2, column=0, columnspan=3, sticky="ew", pady=4)
        theme = app.theme
        self.loss = charts.LineChart(grid, title="Training and validation loss", x_label="Epoch", theme=theme)
        self.auc = charts.LineChart(grid, title="Validation ROC AUC", x_label="Epoch", y_range=(0, 1), theme=theme)
        self.reliability = charts.ReliabilityChart(grid, title="Calibration", theme=theme)
        self.confusion = charts.ConfusionChart(grid, title="Confusion matrix", theme=theme)
        self.pr = charts.RankingChart(grid, title="Precision–recall", x_label="Recall", y_label="Precision", theme=theme)
        self.recall_at_k = charts.RankingChart(grid, title="Recall@K", x_label="Paths reviewed (K)", y_label="Recall",
                                               integer_x=True, theme=theme)
        extra = pages["Errors and baseline"]
        self.baseline_status = ttk.Label(extra, text="Metrics for the selected evaluation cohort.")
        self.baseline_status.pack(fill="x")
        table, self.baseline = make_tree(extra, [("method", "Method"), ("precision", "Precision"), ("recall", "Recall"),
                                                 ("f1", "F1")], [160, 90, 90, 90], height=2)
        table.pack(fill="x", pady=4)
        self.errors = charts.BarChart(extra, title="Errors by path family", max_bars=8, theme=theme)
        self.errors.pack(fill="both", expand=True)
        app.charts.append(self.errors)
        for index, chart in enumerate((self.loss, self.auc, self.reliability, self.confusion, self.pr, self.recall_at_k)):
            chart.grid(row=3 + index // 3, column=index % 3, sticky="nsew", padx=3, pady=3)
            grid.columnconfigure(index % 3, weight=1, uniform="charts")
            grid.rowconfigure(3 + index // 3, weight=1, uniform="charts")
            app.charts.append(chart)
        self.load()

    def load(self, select_id=None):
        from experiments import dataset_summary, list_runs, read_json

        self.runs = list_runs()
        self.run_list.delete(0, "end")
        for index, run in enumerate(self.runs):
            self.run_list.insert("end", f"{run['created']}   {run['name']}   [{run['id'][:8]}]")
            if select_id == run["id"]:
                self.run_list.selection_set(index)
                self.run_list.see(index)
                self.show_run(run)
        path = config.DATA_DIRECTORY / "dataset.json"
        if path.exists():
            try:
                info = dataset_summary(read_json(path))
                settings = info["configuration"]
                details = (f"seed {settings['DATASET_SEED']}, {settings['EXAMPLES_PER_FAMILY']} per family, "
                           f"split {settings['TRAIN_SPLIT']:g} / {settings['VALIDATION_SPLIT']:g} / {settings['TEST_SPLIT']:g}"
                           if settings else "legacy manifest with no recorded generation settings")
                counts = ", ".join(f"{split} {size}" for split, size in info["counts"].items())
                total = sum(info["counts"].values())
                self.dataset.configure(text=f"Active dataset {info['id'][:12]} · {total} paths · "
                                            f"{info['families']} families · {counts} · {details}")
            except (OSError, ValueError, KeyError) as error:
                self.dataset.configure(text=f"Dataset could not be read: {error}")
        else:
            self.dataset.configure(text="No dataset yet. Generate Dataset creates it without fitting a model.")
        output = config.OUTPUT_DIRECTORY
        active = "No active checkpoint. Select a saved experiment and activate it before scanning."
        if (output / "model.pt").is_file():
            active = "Active checkpoint: existing model.pt"
            try:
                metrics = read_json(output / "training_metrics.json")
                if metrics.get("experiment_id"):
                    active = f"Active checkpoint: {metrics['experiment_name']} [{metrics['experiment_id'][:8]}]"
            except (OSError, ValueError, KeyError):
                pass
        self.status.configure(text=active)
        self.app.set_model_status(active)

    def reset_parameters(self):
        from experiment_settings import defaults

        for key, value in defaults().items():
            self.parameters[key].set(value)

    def input_values(self, dataset=False):
        from experiment_settings import DATASET_FIELDS, validate

        keys = DATASET_FIELDS if dataset else self.parameters.keys() - DATASET_FIELDS
        try:
            return validate({key: self.parameters[key].get() for key in keys}, dataset=dataset)
        except (ValueError, tk.TclError) as error:
            messagebox.showerror(APP_TITLE, str(error))
            return None

    def notes_values(self):
        return {key: box.get("1.0", "end-1c") for key, box in self.notes.items()}

    def generate_dataset(self):
        from generate_data import generate

        values = self.input_values(dataset=True)
        if values is None:
            return
        if (config.DATA_DIRECTORY / "dataset.json").exists() and not messagebox.askyesno(
                APP_TITLE, "Replace the active dataset? Saved experiments retain their archived datasets."):
            return
        self.app.worker.start("Generating dataset", lambda cancel: generate(values, cancel, include_demo=False),
                              lambda _result: self.load())

    def train_model(self):
        from train import train

        values = self.input_values()
        if values is None:
            return
        if not (config.DATA_DIRECTORY / "dataset.json").is_file():
            messagebox.showinfo(APP_TITLE, "Generate Dataset first. Training uses the active dataset as shown above.")
            return
        if self.app.worker.busy:
            messagebox.showinfo(APP_TITLE, "Another task is still running.")
            return
        self.live = []
        self.displayed = None
        self.metric_summary.set("")
        self.reliability.set_data(None)
        self.confusion.set_data(None)
        self.pr.set_data(None)
        self.recall_at_k.set_data(None)
        self.progress.configure(maximum=values["EPOCHS"], value=0)
        self.views.select(self.training_view)
        name, notes = self.name.get(), self.notes_values()

        def job(cancel):
            return train(parameters=values, name=name, notes=notes, cancel=cancel,
                         on_epoch=lambda e, n, record, _improved: self.app.worker.post(self.on_epoch, e, n, record))

        self.app.worker.start("Training from scratch", job, lambda run: self.load(run["id"] if run else None))

    def on_epoch(self, epoch, epochs, record):
        self.live.append(record)
        self.progress.configure(value=epoch)
        self.diagnostic.configure(text=f"Fresh training, epoch {epoch} of {epochs}")
        self.show_history(self.live)

    def selected(self, minimum=1, single=False):
        selected = [self.runs[index] for index in self.run_list.curselection()]
        if len(selected) < minimum or (single and len(selected) != 1):
            messagebox.showinfo(APP_TITLE, "Select one saved run." if single else f"Select at least {minimum} saved run(s) in History.")
            self.views.select(self.history_view)
            return []
        return selected

    def history_selected(self, _event=None):
        indices = self.run_list.curselection()
        if len(indices) == 1:
            self.show_run(self.runs[indices[0]])

    def show_run(self, run):
        from experiment_comparison import evaluation_groups
        from experiments import diagnostics

        self.displayed = run
        result = run["validation"]
        self.cohorts.configure(values=list(evaluation_groups(run)))
        self.cohort.set("Synthetic validation")
        self.show_history(result["history"], result["best_epoch"] - 1)
        self.diagnostic.configure(text="\n".join(diagnostics(run)))
        self.show_metrics()

    def show_history(self, history, selected=None):
        self.loss.set_data([("training", [h["train"] for h in history]), ("validation", [h["validation"] for h in history])],
                           marker_x=selected)
        self.auc.set_data([("validation AUC", [h["validation_auc"] for h in history])], marker_x=selected)

    def show_metrics(self):
        from experiment_comparison import evaluation_groups

        if not self.displayed:
            return
        run = self.displayed
        result = evaluation_groups(run)[self.cohort.get()]
        self.reliability.set_data(result["reliability"])
        self.confusion.set_data(result["confusion"])
        self.pr.set_data(result["precision_recall"], reference=result["positive_rate"])
        self.recall_at_k.set_data(result["recall_at_k"])
        self.baseline_status.configure(text=f"{self.cohort.get()} · CNN compared with fixed path keywords")
        self.baseline.delete(*self.baseline.get_children())
        for label, scores in (("CNN", result), ("Keywords", result["keyword_baseline"])):
            self.baseline.insert("", "end", values=(label, *(f"{scores[key]:.3f}" for key in ("precision", "recall", "f1"))))
        families = result["errors"]["families"][:8]
        self.errors.set_data([(item["family"].replace("{id}", "*"), item["false_alarms"] + item["missed"])
                              for item in families],
                             details=[f"{item['family']}\nFalse alarms: {item['false_alarms']} · Missed: {item['missed']}"
                                      for item in families])
        self.metric_summary.set(
            f"{run['name']} · {self.cohort.get()} · {result['examples']} paths · "
            f"precision {result['precision']:.3f} · recall {result['recall']:.3f} · F1 {result['f1']:.3f} · "
            f"F2 {result['f2']:.3f} · ROC AUC {result['auc']:.3f} · AP {result['average_precision']:.3f} · "
            f"ECE {result['calibration_error']:.3f} · {run['validation']['parameter_count']} parameters")

    def load_parameters(self):
        selected = self.selected(single=True)
        if not selected:
            return
        run = selected[0]
        values = dict(run["dataset"]["configuration"] or {}, **run["hyperparameters"])
        for key, value in values.items():
            if key in self.parameters:
                self.parameters[key].set(value)
        self.name.set(run["name"])
        for key, box in self.notes.items():
            box.delete("1.0", "end")
            box.insert("1.0", run["notes"][key])
        self.views.select(next(tab for tab in self.views.tabs() if self.views.tab(tab, "text") == "Notes"))

    def save_notes(self):
        from experiments import save_notes

        selected = self.selected(single=True)
        if selected:
            run_id = selected[0]["id"]
            notes = self.notes_values()
            self.app.worker.start("Saving experiment notes", lambda _cancel: save_notes(run_id, notes),
                                  lambda _run: self.load(run_id))

    def activate(self):
        from experiments import activate

        selected = self.selected(single=True)
        if selected:
            run_id = selected[0]["id"]
            self.app.worker.start("Activating checkpoint", lambda _cancel: activate(run_id), lambda _run: self.load(run_id))

    def evaluate_model(self):
        self.evaluate_selected()

    def evaluate_external(self):
        path = filedialog.askopenfilename(title="Independent labeled benchmark", filetypes=[("CSV", "*.csv")])
        if path:
            self.evaluate_selected(path)

    def evaluate_selected(self, benchmark=None):
        from experiments import evaluate

        selected = self.selected(single=True)
        if not selected:
            return
        run_id = selected[0]["id"]

        def done(run):
            from experiment_comparison import evaluation_groups

            self.load(run_id)
            kind = "External benchmark" if benchmark else "Synthetic test"
            matching = [name for name in evaluation_groups(run) if name.startswith(kind)]
            if matching:
                self.cohort.set(matching[-1])
                self.show_metrics()
            self.views.select(self.training_view)

        self.app.worker.start("Evaluating saved checkpoint", lambda _cancel: evaluate(run_id, benchmark), done)

    def compare(self):
        from experiment_comparison import export_html

        runs = self.selected(minimum=2)
        if not runs:
            return
        destination = config.OUTPUT_DIRECTORY / "experiment_comparison.html"
        export_html(destination, runs)
        webbrowser.open(destination.resolve().as_uri())

    def export(self, html):
        from experiment_comparison import export_csv, export_html

        runs = self.selected()
        if runs:
            suffix = ".html" if html else ".csv"
            path = filedialog.asksaveasfilename(defaultextension=suffix, filetypes=[(suffix[1:].upper(), f"*{suffix}")])
            if path:
                try:
                    (export_html if html else export_csv)(path, runs)
                except OSError as error:
                    messagebox.showerror(APP_TITLE, str(error))


class SettingsTab(ttk.Frame):
    """The settings menu: validated, applied for this session, saved to user_settings.json on request."""
    def __init__(self, master, app):
        super().__init__(master, padding=16)
        self.app = app
        ttk.Label(self, text="Scan options. Open Models to edit training parameters.",
                  style="Muted.TLabel").grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 10))
        self.vars = {}
        for row, name in enumerate(config.USER_SETTABLE, 1):
            ttk.Label(self, text=name).grid(row=row, column=0, sticky="w", pady=3)
            value = getattr(config, name)
            if isinstance(config.DEFAULTS[name], bool):
                var = tk.BooleanVar(value=bool(value))
                ttk.Checkbutton(self, variable=var).grid(row=row, column=1, sticky="w")
            else:
                var = tk.StringVar(value="None" if value is None else str(value))
                ttk.Entry(self, textvariable=var, width=14).grid(row=row, column=1, sticky="w")
            ttk.Label(self, text=f"default: {config.DEFAULTS[name]!r}", style="Muted.TLabel").grid(row=row, column=2, sticky="w", padx=12)
            self.vars[name] = var
        buttons = ttk.Frame(self)
        buttons.grid(row=len(config.USER_SETTABLE) + 1, column=0, columnspan=4, sticky="w", pady=14)
        ttk.Button(buttons, text="Apply", command=self.apply).pack(side="left")
        ttk.Button(buttons, text="Apply and save", style="Accent.TButton", command=lambda: self.apply(save=True)).pack(side="left", padx=6)
        ttk.Button(buttons, text="Reset to config.py", command=self.reset).pack(side="left")
        ttk.Button(buttons, text="Open config.py", command=lambda: open_path(config.PROJECT_DIRECTORY / "config.py")).pack(side="left", padx=(18, 6))
        ttk.Button(buttons, text="Open outputs folder", command=self.open_outputs).pack(side="left")
        theme = ttk.Frame(self)
        theme.grid(row=len(config.USER_SETTABLE) + 2, column=0, columnspan=4, sticky="w")
        ttk.Label(theme, text="Appearance").pack(side="left", padx=(0, 8))
        self.theme = tk.StringVar(value=app.theme)
        for name in ("light", "dark"):
            ttk.Radiobutton(theme, text=name.title(), value=name, variable=self.theme,
                            command=lambda: app.apply_theme(self.theme.get())).pack(side="left")
        self.message = ttk.Label(self, text="", style="Bold.TLabel")
        self.message.grid(row=len(config.USER_SETTABLE) + 3, column=0, columnspan=4, sticky="w", pady=10)

    def apply(self, save=False):
        from main import parse_setting, save_settings
        values, errors = {}, []
        for name, var in self.vars.items():
            try:
                raw = ("true" if var.get() else "false") if isinstance(var, tk.BooleanVar) else var.get()
                values[name] = parse_setting(name, raw)
            except ValueError as error:
                errors.append(f"{name}: {error}")
        if errors:
            self.message.configure(text="Not applied. " + "; ".join(errors))
            return False
        for name, value in values.items():
            setattr(config, name, value)
        text = "Applied for this session."
        if save:
            changed = save_settings()
            text = f"Saved {len(changed)} change(s) to {config.USER_SETTINGS_FILE.name}." if changed else "Matches config.py; nothing to save."
        self.message.configure(text=text)
        return True

    def reset(self):
        from main import save_settings
        for name, value in config.DEFAULTS.items():
            setattr(config, name, value)
            var = self.vars[name]
            var.set(bool(value) if isinstance(var, tk.BooleanVar) else ("None" if value is None else str(value)))
        save_settings()
        self.message.configure(text="Reset to config.py defaults.")

    def open_outputs(self):
        config.OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        open_path(config.OUTPUT_DIRECTORY)


# ---------------------------------------------------------------- application
class App:
    def __init__(self, root, synchronous=False, theme="light"):
        self.root = root
        self.theme = theme
        self.charts = []
        root.title(APP_TITLE)
        root.geometry("1280x820")
        root.minsize(980, 640)
        self.style = ttk.Style(root)
        self.style.theme_use("clam")
        self.worker = Worker(self, synchronous)
        self.build_menu()

        outer = ttk.Frame(root)
        outer.pack(fill="both", expand=True)
        header = ttk.Frame(outer, padding=(14, 10))
        header.pack(fill="x")
        ttk.Label(header, text=APP_TITLE, style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="  CNN ranks file paths; rules verify the top files", style="Muted.TLabel").pack(side="left")
        self.cancel_button = ttk.Button(header, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="right")
        self.busy_label = ttk.Label(header, text="", style="Muted.TLabel")
        self.busy_label.pack(side="right", padx=10)

        self.statusbar = ttk.Label(outer, text="", style="Status.TLabel", padding=(12, 4))
        self.statusbar.pack(side="bottom", fill="x")
        self.tabs = ttk.Notebook(outer)
        self.tabs.pack(fill="both", expand=True, padx=10)
        self.log_text = None
        log_frame = self.build_log(self.tabs)
        self.scan_tab = ScanTab(self.tabs, self)
        self.full_tab = FullScanTab(self.tabs, self)
        self.review_tab = ReviewTab(self.tabs, self)
        self.model_tab = ModelTab(self.tabs, self)
        self.settings_tab = SettingsTab(self.tabs, self)
        for tab, label in ((self.scan_tab, "Scan a folder"), (self.full_tab, "Full computer"), (self.review_tab, "Review"),
                           (self.model_tab, "Models"), (self.settings_tab, "Settings"), (log_frame, "Log")):
            self.tabs.add(tab, text=label)
        self.apply_theme(theme)
        self.model_tab.load()

    def build_menu(self):
        menu = tk.Menu(self.root)
        file_menu = tk.Menu(menu, tearoff=False)
        file_menu.add_command(label="Open HTML report (folder scan)", command=lambda: self.scan_tab.results.report())
        file_menu.add_command(label="Open HTML report (full scan)", command=lambda: self.full_tab.results.report())
        file_menu.add_command(label="Open outputs folder", command=lambda: self.settings_tab.open_outputs())
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=self.root.destroy)
        menu.add_cascade(label="File", menu=file_menu)
        view = tk.Menu(menu, tearoff=False)
        view.add_command(label="Light theme", command=lambda: self.apply_theme("light"))
        view.add_command(label="Dark theme", command=lambda: self.apply_theme("dark"))
        menu.add_cascade(label="View", menu=view)
        help_menu = tk.Menu(menu, tearoff=False)
        help_menu.add_command(label="README", command=lambda: open_path(config.PROJECT_DIRECTORY / "README.md"))
        help_menu.add_command(label="About", command=lambda: messagebox.showinfo(
            APP_TITLE, "PII Detection Agent\n\nA character-level CNN ranks file paths by PII risk; deterministic rules "
                       "verify the top files without showing matched values. Nothing is permanently deleted."))
        menu.add_cascade(label="Help", menu=help_menu)
        self.root.configure(menu=menu)

    def build_log(self, master):
        frame = ttk.Frame(master, padding=8)
        bar = ttk.Frame(frame)
        bar.pack(fill="x")
        ttk.Label(bar, text="Everything the engine prints (training tables, experiment results, errors).",
                  style="Muted.TLabel").pack(side="left")
        ttk.Button(bar, text="Clear", command=lambda: self.log_text.delete("1.0", "end")).pack(side="right")
        self.log_text = tk.Text(frame, wrap="none", height=20, font=("Consolas", 9), relief="flat")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True, pady=(6, 0))
        scroll.pack(side="right", fill="y", pady=(6, 0))
        return frame

    def log(self, text):
        text = text.replace("\r", "\n")
        self.log_text.insert("end", text)
        self.log_text.see("end")

    def set_busy(self, label):
        self.busy_label.configure(text=f"Working: {label}... (the window stays responsive)")
        self.cancel_button.configure(state="normal")
        self.root.configure(cursor="watch")
        self.log(f"\n=== {label} ===\n")

    def set_idle(self):
        self.busy_label.configure(text="")
        self.cancel_button.configure(state="disabled")
        self.root.configure(cursor="")
        for tab in (self.scan_tab, self.full_tab):
            tab.progress.stop()
            tab.progress.configure(value=0)

    def cancel(self):
        self.worker.cancel.set()
        self.busy_label.configure(text="Cancelling... finished work is kept.")

    def set_model_status(self, text):
        self.statusbar.configure(text=f"{text}   |   outputs: {config.OUTPUT_DIRECTORY}")

    def require_model(self):
        if (config.OUTPUT_DIRECTORY / "model.pt").is_file():
            return True
        self.tabs.select(self.model_tab)
        messagebox.showinfo(APP_TITLE, "Generate a dataset, train a model, then activate the chosen checkpoint from History.")
        return False

    def apply_theme(self, name):
        self.theme = name
        c = charts.THEMES[name]
        s = self.style
        base = dict(background=c["panel"], foreground=c["text"])
        s.configure(".", **base, fieldbackground=c["surface"], bordercolor=c["axis"], lightcolor=c["panel"],
                    darkcolor=c["panel"], troughcolor=c["grid"], font=charts.FONT)
        s.configure("TFrame", background=c["panel"])
        s.configure("Card.TFrame", background=c["surface"], relief="solid", borderwidth=1)
        s.configure("CardLabel.TLabel", background=c["surface"], foreground=c["muted"], font=charts.FONT_SMALL)
        s.configure("CardValue.TLabel", background=c["surface"], foreground=c["text"], font=("Segoe UI", 15, "bold"))
        s.configure("TLabel", **base)
        s.configure("Muted.TLabel", background=c["panel"], foreground=c["muted"])
        s.configure("Bold.TLabel", background=c["panel"], foreground=c["text"], font=charts.FONT_TITLE)
        s.configure("Title.TLabel", background=c["panel"], foreground=c["text"], font=("Segoe UI", 14, "bold"))
        s.configure("Status.TLabel", background=c["surface"], foreground=c["muted"], font=charts.FONT_SMALL)
        s.configure("TButton", background=c["surface"], foreground=c["text"], padding=(10, 4))
        s.map("TButton", background=[("active", c["grid"]), ("disabled", c["panel"])],
              foreground=[("disabled", c["muted"])])
        s.configure("Accent.TButton", background=c["series"][0], foreground="#ffffff")
        s.map("Accent.TButton", background=[("active", c["ramp"][5 if name == "light" else 4]), ("disabled", c["grid"])],
              foreground=[("disabled", c["muted"])])
        s.configure("Link.TButton", background=c["panel"], foreground=c["series"][0], padding=(4, 0), borderwidth=0)
        s.configure("TCheckbutton", **base)
        s.configure("TRadiobutton", **base)
        s.configure("TNotebook", background=c["panel"], borderwidth=0)
        s.configure("TNotebook.Tab", background=c["panel"], foreground=c["muted"], padding=(14, 6))
        s.map("TNotebook.Tab", background=[("selected", c["surface"])], foreground=[("selected", c["text"])])
        row_height = font.nametofont("TkDefaultFont", root=self.root).metrics("linespace") + 5
        s.configure("Treeview", background=c["surface"], fieldbackground=c["surface"], foreground=c["text"], rowheight=row_height)
        s.configure("Treeview.Heading", background=c["panel"], foreground=c["text"], font=charts.FONT_TITLE)
        s.map("Treeview", background=[("selected", c["ramp"][1 if name == "light" else 3])],
              foreground=[("selected", c["text"] if name == "light" else "#ffffff")])
        s.configure("TEntry", fieldbackground=c["surface"], foreground=c["text"], insertcolor=c["text"])
        s.configure("TSpinbox", fieldbackground=c["surface"], foreground=c["text"], arrowcolor=c["text"])
        s.configure("Horizontal.TProgressbar", background=c["series"][0])
        self.root.configure(background=c["panel"])
        if self.log_text is not None:
            self.log_text.configure(background=c["surface"], foreground=c["text"], insertbackground=c["text"])
        for chart in self.charts:
            chart.set_theme(name)


def launch(theme="light"):
    if os.name == "nt":
        try:  # Crisp text on high-DPI Windows displays.
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    App(root, theme=theme)
    root.mainloop()


if __name__ == "__main__":
    launch("dark" if "--dark" in sys.argv else "light")
