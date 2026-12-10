"""evaluate.py: the reproducible results script must run end to end and keep the user's files untouched."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import config
import evaluate


class EvaluateTests(unittest.TestCase):
    def test_metric_helper(self):
        self.assertEqual(evaluate.scores([True, False, True, False], [1, 1, 0, 0]),
                         dict(precision=0.5, recall=0.5, f1=0.5))
        self.assertEqual(evaluate.scores([False, False], [1, 0])["f1"], 0.0)  # Undefined precision counts as zero.
        self.assertEqual(evaluate.words("HR/Nómina_2024 (1).csv"), {"hr", "nomina", "csv"})

    def test_small_end_to_end_run(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            originals = {k: getattr(config, k) for k in ("DATA_DIRECTORY", "OUTPUT_DIRECTORY", "TEST_DIRECTORY")}
            with patch.object(config, "EXAMPLES_PER_FAMILY", 2), patch.object(config, "EPOCHS", 2), \
                    patch.object(config, "DATA_DIRECTORY", base / "user-data"), \
                    patch.object(config, "OUTPUT_DIRECTORY", base / "user-outputs"), \
                    contextlib.redirect_stdout(io.StringIO()):
                result = evaluate.evaluate(seeds=2, measure_speed=False, output=base / "results", log=lambda *_: None)
                self.assertFalse((base / "user-data").exists())  # Ran in a temporary folder.
                self.assertEqual(config.DATA_DIRECTORY, base / "user-data")  # Settings restored.
            self.assertEqual({k: getattr(config, k) for k in originals}, originals)
            self.assertEqual([r["seed"] for r in result["cnn_runs"]], [config.RANDOM_SEED, config.RANDOM_SEED + 1])
            self.assertEqual(len(result["control_runs"]), 2)
            for summary in (result["cnn_summary"], result["control_summary"]):
                for metric in evaluate.METRICS:
                    self.assertTrue(0.0 <= summary[metric]["mean"] <= 1.0)
                    self.assertGreaterEqual(summary[metric]["std"], 0.0)
            self.assertEqual(len(result["baselines"]), 4)
            self.assertEqual(result["baselines"]["Flag every file"]["recall"], 1.0)
            self.assertEqual(len(result["robustness"]), 4)
            saved = json.loads((base / "results" / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["seeds"], 2)
            self.assertIn("Shuffled-label control", (base / "results" / "evaluation.md").read_text(encoding="utf-8"))


class FreshCheckoutDemoTests(unittest.TestCase):
    def test_demo_trains_and_activates_a_model_when_none_is_active(self):
        import demo
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            with patch.object(config, "EXAMPLES_PER_FAMILY", 2), patch.object(config, "EPOCHS", 2), \
                    patch.object(config, "DATA_DIRECTORY", base / "data"), patch.object(config, "OUTPUT_DIRECTORY", base / "outputs"), \
                    patch.object(config, "TEST_DIRECTORY", base / "demo"), patch.object(config, "SHOW_SCAN_PROGRESS", False), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                demo.main()
                active = (base / "outputs" / "model.pt").read_bytes()
                self.assertIn("Activated it", out.getvalue())
                self.assertTrue((base / "outputs" / "full_scan_report.html").is_file())
                demo.main()  # A second run reuses the active model and does not retrain.
                self.assertEqual((base / "outputs" / "model.pt").read_bytes(), active)
                self.assertEqual(out.getvalue().count("Activated it"), 1)


if __name__ == "__main__":
    unittest.main()
