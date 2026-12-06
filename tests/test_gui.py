"""GUI and the engine hooks it relies on. Window tests skip where no display is available."""
import contextlib
import csv
import io
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import torch
import config
from generate_data import generate
from inference import Predictor, scan, read_meta, database_for, score_histogram, write_inspection_report
from model import PathCNN, model_settings
from preprocessing import PathEncoder
import train

try:
    import tkinter as tk
    _root = tk.Tk()
    _root.destroy()
    DISPLAY = True
except Exception:  # No tkinter or no display (e.g. a headless server without Xvfb).
    DISPLAY = False


class Base(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.root_dir = self.base / "root"
        (self.root_dir / "hr").mkdir(parents=True)
        (self.root_dir / "hr" / "employees.csv").write_text("name,email\nAnn Example,ann@example.invalid\n", encoding="utf-8")
        (self.root_dir / "notes.txt").write_text("General notes only.", encoding="utf-8")
        (self.root_dir / "contacts.txt").write_text("Name: Bo Example\nPhone: 202-555-0100\n", encoding="utf-8")
        self.output = self.base / "outputs"
        for name, value in (("OUTPUT_DIRECTORY", self.output), ("DATA_DIRECTORY", self.base / "data"),
                            ("QUARANTINE_DIRECTORY", self.output / "quarantine"), ("TEST_DIRECTORY", self.base / "demo"),
                            ("USER_SETTINGS_FILE", self.base / "user_settings.json"), ("SHOW_SCAN_PROGRESS", False),
                            ("TOP_K_FILES", 10)):
            p = patch.object(config, name, value)
            p.start()
            self.addCleanup(p.stop)
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def checkpoint(self):
        settings = model_settings()
        torch.manual_seed(1)
        self.output.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model_settings=settings, state_dict=PathCNN(**settings).state_dict(),
                        encoder=PathEncoder().settings(), threshold=0.5), self.output / "model.pt")
        return self.output / "model.pt"


class EngineHookTests(Base):
    def test_demo_can_be_created_without_a_training_dataset(self):
        from generate_data import generate_demo
        generate_demo()
        self.assertTrue((config.TEST_DIRECTORY / "Documents" / "employees.csv").is_file())
        self.assertFalse(config.DATA_DIRECTORY.exists())

    def test_demo_populates_an_existing_tree_and_preserves_existing_files(self):
        from generate_data import generate_demo
        from inspection import inspect_file

        root = config.TEST_DIRECTORY
        existing = root / "Documents" / "personal_notes.txt"
        existing.parent.mkdir(parents=True)
        existing.write_text("Existing notes", encoding="utf-8")

        generate_demo()
        generate_demo()

        self.assertEqual(existing.read_text(encoding="utf-8"), "Existing notes")
        shared = root / "Documents" / "Projects" / "Capstone" / "Shared"
        self.assertTrue(inspect_file(shared / "Volunteer sign-up.csv", root)["indicators"]["Phone"])
        for filename in ("Volunteer sign-up - blank.csv", "Inventory.csv"):
            result = inspect_file(shared / filename, root)
            self.assertEqual(result["status"], "No supported PII indicators detected")
        bill = root / "Documents" / "Household" / "Bills" / "Utility statement.txt"
        self.assertTrue(inspect_file(bill, root)["indicators"]["Bank Account"])

    def test_scan_progress_callback_and_histogram(self):
        seen = []
        scan([self.root_dir], predictor=Predictor(self.checkpoint()), quiet=True,
             on_progress=lambda files, reused: seen.append(files))
        self.assertEqual(seen[-1], 3)
        counts = score_histogram(database_for(False), bins=10)
        self.assertEqual((len(counts), sum(counts)), (10, 3))

    def test_scan_cancel_event_keeps_finished_batches(self):
        cancel = threading.Event()
        predictor = Predictor(self.checkpoint())
        with patch.object(config, "INFERENCE_BATCH_SIZE", 1):
            scan([self.root_dir], predictor=predictor, quiet=True, cancel=cancel,
                 on_progress=lambda files, reused: cancel.set())  # Cancel right after the first batch.
        meta = read_meta(database_for(False))
        self.assertFalse(meta["complete"])
        self.assertEqual(meta["files"], 1)

    def test_training_epoch_callback_and_cancel(self):
        with patch.object(config, "EXAMPLES_PER_FAMILY", 2):
            generate()
        cancel = threading.Event()
        epochs = []

        def on_epoch(epoch, total, record, improved):
            epochs.append((epoch, total, round(record["train"], 6)))
            cancel.set()  # Stop after the first epoch; the best (only) epoch is kept.
        results = train.run_training(3, 10, self.output / "model.pt", quiet=True, on_epoch=on_epoch, cancel=cancel)
        self.assertEqual([e[:2] for e in epochs], [(1, 10)])
        self.assertTrue(results["stopped_early"])
        self.assertEqual(results["epochs_run"], 1)
        self.assertTrue((self.output / "model.pt").is_file())

    def test_inspection_report_writer(self):
        self.assertIsNone(write_inspection_report([]))
        candidate = dict(path=str(self.root_dir / "contacts.txt"), root=str(self.root_dir), score=0.9)
        result = dict(status="PII INDICATORS DETECTED", severity="Medium", counts={"Phone": 1, "Name": 1})
        report = write_inspection_report([(candidate, result)])
        with report.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows[0]["indicator_counts"], "Phone=1;Name=1")
        self.assertEqual(rows[0]["severity"], "Medium")

    def test_ranking_curves_handle_score_ties(self):
        pr, recall, average_precision = train.ranking_curves([1, 0, 1], [0.8, 0.8, 0.5])
        self.assertEqual(pr, [[0, 1], [0.5, 0.5], [1, 2 / 3]])
        self.assertEqual(recall, [[0, 0], [1, 0.25], [2, 0.5], [3, 1]])
        self.assertAlmostEqual(average_precision, 7 / 12)
        self.assertEqual(train.keyword_prediction("HR/NÓMINA-2026.csv"), 1)
        self.assertEqual(train.keyword_prediction("docs/contactsheet.csv"), 0)

    def test_experiments_train_once_and_evaluate_archived_dataset_explicitly(self):
        from experiments import activate, evaluate, get_run, list_runs
        with patch.object(config, "EXAMPLES_PER_FAMILY", 2):
            generate()
        active = self.checkpoint().read_bytes()
        with patch.object(train, "run_training", wraps=train.run_training) as run:
            first = train.train(1, parameters={"num_filters": 8, "batch_size": 16,
                                               "stride": 2, "padding": 0, "max_path_length": 80,
                                               "auto_tune_threshold": False, "prediction_threshold": .42})
        self.assertEqual(run.call_count, 1)
        self.assertEqual(first["validation"]["parameters"]["batch_size"], 16)
        self.assertEqual(first["evaluations"], {})
        self.assertEqual(first["validation"]["recall_at_k"][-1], [first["dataset"]["counts"]["validation"], 1])
        self.assertEqual((self.output / "model.pt").read_bytes(), active)
        second = train.train(1, parameters={"num_filters": 9})
        self.assertEqual(first["dataset"]["id"], second["dataset"]["id"])
        self.assertEqual(len(list_runs()), 2)
        generate({"DATASET_SEED": 3, "EXAMPLES_PER_FAMILY": 1})
        evaluated = evaluate(first["id"])
        heldout = next(iter(evaluated["evaluations"].values()))
        self.assertEqual(heldout["condition"]["kind"], "synthetic_test")
        self.assertEqual(heldout["examples"], first["dataset"]["counts"]["test"])
        self.assertEqual(get_run(second["id"])["evaluations"], {})
        self.assertEqual((self.output / "model.pt").read_bytes(), active)
        activate(first["id"])
        predictor = Predictor(self.output / "model.pt")
        self.assertEqual(predictor.threshold, .42)
        self.assertEqual(predictor.model.conv.stride, (2,))
        self.assertEqual(predictor.model.conv.padding, (0,))
        self.assertEqual(predictor.encoder.max_length, 80)


@unittest.skipUnless(DISPLAY, "Tkinter display not available")
class GuiTests(Base):
    def setUp(self):
        super().setUp()
        import gui
        self.gui = gui
        self.messages = []
        for name in ("showerror", "showinfo", "showwarning"):
            p = patch(f"tkinter.messagebox.{name}", side_effect=lambda *a, n=name, **k: self.messages.append((n, a)))
            p.start()
            self.addCleanup(p.stop)
        p = patch("tkinter.messagebox.askyesno", return_value=True)
        p.start()
        self.addCleanup(p.stop)
        self.tk = tk.Tk()
        self.addCleanup(self.tk.destroy)
        self.app = gui.App(self.tk, synchronous=True)
        self.tk.update()

    def test_quick_picks_select_a_folder_and_reset_authorization(self):
        tab = self.app.scan_tab
        config.TEST_DIRECTORY.mkdir()
        tab.folder.set(str(self.root_dir))
        tab.authorized.set(True)
        tab.update_buttons()
        tab.pick_demo()
        self.assertEqual(Path(tab.folder.get()), config.TEST_DIRECTORY)
        self.assertTrue((config.TEST_DIRECTORY / "Downloads" / "Shopping" / "Return label.txt").is_file())
        self.assertFalse(tab.authorized.get())
        self.assertTrue(tab.scan_button.instate(["disabled"]))
        tab.pick_folder(self.root_dir)
        self.assertEqual(Path(tab.folder.get()), self.root_dir)

    def scan_root(self):
        self.checkpoint()
        tab = self.app.scan_tab
        tab.folder.set(str(self.root_dir))
        tab.authorized.set(True)
        tab.update_buttons()
        tab.scan()
        self.tk.update()
        return tab

    def test_scan_requires_authorization(self):
        self.checkpoint()
        tab = self.app.scan_tab
        tab.folder.set(str(self.root_dir))
        self.assertEqual(str(tab.scan_button.cget("state")), "disabled")
        tab.scan()
        self.assertFalse(database_for(False).exists())
        self.assertEqual(self.messages[-1][0], "showwarning")

    def test_scan_fills_tables_cards_and_charts(self):
        tab = self.scan_root()
        results = tab.results
        self.assertEqual(len(results.table.get_children()), 3)
        self.assertEqual(results.cards["files"].value.cget("text"), "3")
        self.assertEqual(len(results.verify.get_children()), 3)
        self.assertEqual(sum(results.histogram.values), 3)
        self.assertTrue(results.indicators.items)  # Email, phone, name counts from the fictional files.
        shown = " ".join(str(results.verify.item(i, "values")) for i in results.verify.get_children())
        self.assertNotIn("ann@example.invalid", shown)  # Counts only, never values.
        results.extension.set("csv")
        results.reload()
        self.assertEqual(len(results.table.get_children()), 1)
        self.assertIn("showing 1 of 1", results.count_label.cget("text"))

    def test_link_root_and_missing_folder_refused(self):
        self.checkpoint()
        tab = self.app.scan_tab
        tab.folder.set(str(self.base / "missing"))
        tab.authorized.set(True)
        tab.scan()
        self.assertEqual(self.messages[-1][0], "showerror")
        self.assertFalse(database_for(False).exists())

    def test_review_keep_quarantine_restore(self):
        self.scan_root()
        review = self.app.review_tab
        review.reload()
        items = review.table.get_children()
        self.assertEqual(len(items), 2)  # contacts.txt and employees.csv have indicators.
        review.table.selection_set(items[0])
        review.decide("keep")
        second = review.table.get_children()[0]
        path = Path(review.items[second]["absolute_path"])
        review.table.selection_set(second)
        review.decide("quarantine")
        self.assertFalse(path.exists())
        self.assertEqual(len(review.quarantine.get_children()), 1)
        review.quarantine.selection_set(review.quarantine.get_children()[0])
        review.restore()
        self.assertTrue(path.exists())
        from review import load_feedback
        self.assertEqual(len(load_feedback()), 2)

    def test_quarantine_needs_confirmation(self):
        self.scan_root()
        review = self.app.review_tab
        review.reload()
        first = review.table.get_children()[0]
        path = Path(review.items[first]["absolute_path"])
        review.table.selection_set(first)
        with patch("tkinter.messagebox.askyesno", return_value=False):
            review.decide("quarantine")
        self.assertTrue(path.exists())

    def test_full_scan_requires_typed_approval(self):
        self.checkpoint()
        full = self.app.full_tab
        with patch.object(full, "drives", return_value=[self.root_dir]), patch("gui.ask_typed", return_value=False):
            full.start()
        self.assertFalse(database_for(True).exists())
        answers = iter([True, False])  # SCAN approved, INSPECT declined.
        with patch.object(full, "drives", return_value=[self.root_dir]), \
                patch("gui.ask_typed", side_effect=lambda *a, **k: next(answers)), \
                patch("inspection.inspect_file", side_effect=AssertionError("must not read contents")):
            full.start()
            self.tk.update()
        self.assertEqual(read_meta(database_for(True))["files"], 3)
        self.assertIn("declined", full.status.cget("text"))

    def test_settings_validate_save_reset(self):
        settings = self.app.settings_tab
        settings.vars["TOP_K_FILES"].set("-1")
        self.assertFalse(settings.apply())
        settings.vars["TOP_K_FILES"].set("3")
        self.assertTrue(settings.apply(save=True))
        self.assertEqual(config.TOP_K_FILES, 3)
        self.assertTrue(config.USER_SETTINGS_FILE.exists())
        settings.reset()
        self.assertEqual(config.TOP_K_FILES, config.DEFAULTS["TOP_K_FILES"])
        self.assertFalse(config.USER_SETTINGS_FILE.exists())

    def test_model_tab_manual_workflow(self):
        tab = self.app.model_tab
        self.assertEqual([tab.views.tab(page, "text") for page in tab.views.tabs()],
                         ["Dataset", "Training", "Notes", "History", "Diagnostics", "Errors and baseline"])
        for key, value in (("PATH_FAMILIES", 24), ("EXAMPLES_PER_FAMILY", 2), ("EPOCHS", 2)):
            tab.parameters[key].set(str(value))
        tab.generate_dataset()
        self.assertTrue((config.DATA_DIRECTORY / "dataset.json").is_file())
        self.assertFalse((config.OUTPUT_DIRECTORY / "model.pt").exists())
        tab.train_model()
        self.tk.update()
        self.assertFalse((config.OUTPUT_DIRECTORY / "model.pt").exists())
        self.assertEqual(len(tab.live), 2)
        self.assertTrue(tab.loss.has_data() and tab.confusion.has_data())
        self.assertTrue(tab.pr.has_data() and tab.recall_at_k.has_data())
        tab.evaluate_model()
        self.assertTrue(tab.cohort.get().startswith("Synthetic test"))
        tab.activate()
        self.assertTrue((config.OUTPUT_DIRECTORY / "model.pt").is_file())
        tab.parameters["LEARNING_RATE"].set("0.001")
        tab.train_model()
        tab.run_list.selection_set(0, 1)
        with patch("gui.webbrowser.open") as browser:
            tab.compare()
        browser.assert_called_once()
        export = config.OUTPUT_DIRECTORY / "experiment_comparison.html"
        self.assertIn("Training loss", export.read_text(encoding="utf-8"))

    def test_theme_switch_and_charts(self):
        from gui_charts import nice_ticks, LineChart, BarChart
        self.app.apply_theme("dark")
        self.app.apply_theme("light")
        self.assertEqual(nice_ticks(0, 1), [0, 0.2, 0.4, 0.6, 0.8, 1.0])
        chart = LineChart(self.tk, title="t", x_label="epoch")
        chart.pack()
        chart.set_data([("a", [1, 2, 3]), ("b", [3, 2, 1])])
        chart.set_data([])  # Empty data draws the empty message instead of failing.
        bars = BarChart(self.tk, title="b")
        bars.pack()
        bars.set_data([("x", 0), ("y", 0)])  # All-zero values must not divide by zero.
        self.tk.update()

    def test_worker_errors_are_reported_not_raised(self):
        self.app.worker.start("Failing job", lambda cancel: 1 / 0)
        self.assertFalse(self.app.worker.busy)
        self.assertEqual(self.messages[-1][0], "showerror")
        self.assertIn("ZeroDivisionError", self.app.log_text.get("1.0", "end"))


if __name__ == "__main__":
    unittest.main()
