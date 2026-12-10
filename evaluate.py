"""Reproduce every result in README section 3 with one command.

    python evaluate.py                # 5 training seeds, baselines, robustness, speed (a few minutes on a CPU)
    python evaluate.py --seeds 3 --no-speed

Runs in a temporary folder, so your saved model, experiments and data are untouched.
Writes outputs/evaluation.json (all numbers) and outputs/evaluation.md (tables).

What it measures, all on the same held-out test split (path families never seen in training):
- the final CNN (config.py defaults), trained with several seeds: mean and standard deviation
- a shuffled-label control: the same CNN trained on scrambled labels (should fall to chance)
- simple baselines: flag every file, the best single word (chosen on training data only),
  file type only, and a keyword list built from the data generator's own sensitive words
- robustness: the same files with typos, changed separators, copy suffixes and extra folders
- speed: training time, CNN throughput, ranking a 20,000-file folder, checking a file's contents
"""
import argparse
import contextlib
import io
import json
import random
import re
import shutil
import statistics
import tempfile
import time
from pathlib import Path
import config

METRICS = ("precision", "recall", "f1", "auc")
TABLE_EXTENSIONS = (".csv", ".tsv", ".xlsx")
EXTRA_KEYWORDS = {"employee", "personnel", "payroll", "contact", "contacts", "salary", "roster", "customer", "private",
                  "personal", "wages", "addressbook", "client", "resume", "patient", "bank", "statement", "emergency"}


def scores(predicted, labels):
    """Precision, recall and F1 for yes/no predictions (zero when undefined)."""
    tp = sum(p and y for p, y in zip(predicted, labels))
    fp = sum(p and not y for p, y in zip(predicted, labels))
    fn = sum((not p) and y for p, y in zip(predicted, labels))
    precision, recall = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return dict(precision=precision, recall=recall, f1=2 * precision * recall / max(1e-12, precision + recall))


def words(path):
    from preprocessing import fold_accents
    return {t for t in re.split(r"[/_\-. ()\d]+", fold_accents(path.lower())) if len(t) > 1}


def keyword_list():
    """The generator's own sensitive vocabulary: deliberately the strongest keyword rule we can write."""
    import generate_data
    from preprocessing import fold_accents
    return {fold_accents(w) for w in generate_data.SENSITIVE_NAMES + generate_data.SENSITIVE_FOLDERS} | EXTRA_KEYWORDS


def keyword_flags(paths, keywords):
    from preprocessing import fold_accents
    return [any(k in fold_accents(p.lower()) for k in keywords) for p in paths]


def baselines(data):
    """Rule baselines on the test split. The single word is chosen on the TRAINING split only."""
    train, test = data["train"], data["test"]
    y_train, y_test = [r["label"] for r in train], [r["label"] for r in test]
    vocabulary = set().union(*(words(r["path"]) for r in train))
    best = max(sorted(vocabulary), key=lambda w: scores([w in words(r["path"]) for r in train], y_train)["f1"])
    keywords = keyword_list()
    return {
        "Flag every file": scores([True] * len(test), y_test),
        f"Best single word (\"{best}\", chosen on training data)": scores([best in words(r["path"]) for r in test], y_test),
        "File type only (.csv/.tsv/.xlsx)": scores([r["path"].lower().endswith(TABLE_EXTENSIONS) for r in test], y_test),
        f"Keyword list ({len(keywords)} words from the data generator)": scores(keyword_flags([r["path"] for r in test], keywords), y_test),
    }


def typo(path, rng, count):
    characters = list(path)
    for _ in range(count):
        characters[rng.randrange(len(characters))] = rng.choice("abcdefghijklmnopqrstuvwxyz")
    return "".join(characters)


def robustness(predictor, data):
    """CNN vs keyword list when the same test names get messier (fixed random seed)."""
    from train import augment_path
    test = data["test"]
    labels = [r["label"] for r in test]
    keywords = keyword_list()
    variants = {"Clean names": lambda p, rng: p,
                "One random typo per name": lambda p, rng: typo(p, rng, 1),
                "Two random typos per name": lambda p, rng: typo(p, rng, 2),
                "Changed separators, copy suffixes, extra folders": lambda p, rng: augment_path(p, rng, chance=1.0)}
    results = {}
    for name, change in variants.items():
        rng = random.Random(5)
        paths = [change(r["path"], rng) for r in test]
        cnn = scores([s >= predictor.threshold for s in predictor.scores(paths)], labels)["f1"]
        results[name] = dict(cnn_f1=cnn, keyword_f1=scores(keyword_flags(paths, keywords), labels)["f1"])
    return results


def summarize(runs):
    return {m: dict(mean=statistics.mean(r[m] for r in runs), std=statistics.pstdev(r[m] for r in runs),
                    min=min(r[m] for r in runs), max=max(r[m] for r in runs)) for m in METRICS}


def speed(predictor, data, work):
    from inference import scan
    from inspection import inspect_file
    paths = [r["path"] for r in data["train"]][:5000]
    start = time.perf_counter()
    for i in range(0, len(paths), 64):
        predictor.scores(paths[i:i + 64])
    cnn = len(paths) / (time.perf_counter() - start)
    root, rng = work / "tree", random.Random(7)
    for i in range(20000):  # Empty files with realistic names: ranking reads names only.
        target = root / f"d{i % 400}" / rng.choice(paths).replace("/", "_")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
    start = time.perf_counter()
    scan([root], predictor=predictor, quiet=True)
    first = time.perf_counter() - start
    start = time.perf_counter()
    scan([root], predictor=predictor, quiet=True)
    rescan = time.perf_counter() - start
    docs = work / "docs"
    docs.mkdir()
    text = "Name: Example Person\nEmail: person@example.invalid\nPhone: 202-555-0100\n" + "Notes line.\n" * 300
    for i in range(100):
        (docs / f"f{i}.txt").write_text(text, encoding="utf-8")
    start = time.perf_counter()
    for i in range(100):
        inspect_file(docs / f"f{i}.txt", docs)
    check = (time.perf_counter() - start) / 100
    return dict(cnn_paths_per_second=cnn, rank_20000_files_seconds=first, rescan_20000_files_seconds=rescan,
                check_one_file_ms=check * 1000)


def markdown(result):
    lines = [f"# Evaluation ({result['seeds']} training seeds, {result['test_files']} held-out test files)", "",
             "| Method | Precision | Recall | F1 | ROC AUC |", "|---|---|---|---|---|"]
    s, c = result["cnn_summary"], result["control_summary"]
    pm = lambda d, k: f"{d[k]['mean']:.3f} ± {d[k]['std']:.3f}"
    lines.append(f"| **CNN (final model)** | {pm(s, 'precision')} | {pm(s, 'recall')} | **{pm(s, 'f1')}** | {pm(s, 'auc')} |")
    lines.append(f"| Shuffled-label control (same CNN) | {pm(c, 'precision')} | {pm(c, 'recall')} | {pm(c, 'f1')} | {pm(c, 'auc')} |")
    for name, b in result["baselines"].items():
        lines.append(f"| {name} | {b['precision']:.3f} | {b['recall']:.3f} | {b['f1']:.3f} | |")
    lines += ["", "Per-seed CNN results:", "", "| Seed | Precision | Recall | F1 | ROC AUC |", "|---|---|---|---|---|"]
    for r in result["cnn_runs"]:
        lines.append(f"| {r['seed']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['auc']:.3f} |")
    lines += ["", f"Robustness (seed {result['cnn_runs'][0]['seed']} model):", "", "| Test names | CNN F1 | Keyword-list F1 |", "|---|---|---|"]
    for name, r in result["robustness"].items():
        lines.append(f"| {name} | {r['cnn_f1']:.3f} | {r['keyword_f1']:.3f} |")
    if result.get("speed"):
        sp = result["speed"]
        lines += ["", "Speed:", "", f"- Train the final model: {result['train_seconds_mean']:.1f} s",
                  f"- CNN scoring: {sp['cnn_paths_per_second']:,.0f} file names per second",
                  f"- Rank a 20,000-file folder: {sp['rank_20000_files_seconds']:.1f} s (rescan {sp['rescan_20000_files_seconds']:.1f} s)",
                  f"- Check one 4 KB file's contents: {sp['check_one_file_ms']:.1f} ms"]
    return "\n".join(lines) + "\n"


def evaluate(seeds=5, measure_speed=True, output=None, log=print):
    """Run everything in a temporary folder and return (and save) the results."""
    import experiments
    import generate_data
    from inference import Predictor
    saved = {k: getattr(config, k) for k in ("DATA_DIRECTORY", "OUTPUT_DIRECTORY", "TEST_DIRECTORY", "SHOW_SCAN_PROGRESS")}
    results_dir = Path(output or saved["OUTPUT_DIRECTORY"])
    work = Path(tempfile.mkdtemp(prefix="pii-evaluate-"))
    quiet = contextlib.redirect_stdout(io.StringIO())
    try:
        config.DATA_DIRECTORY, config.OUTPUT_DIRECTORY, config.TEST_DIRECTORY = work / "data", work / "outputs", work / "demo"
        config.SHOW_SCAN_PROGRESS = False
        log("Generating the synthetic dataset (config.py settings)...")
        with quiet:
            generate_data.generate(include_demo=False)
        data = json.loads((config.DATA_DIRECTORY / "dataset.json").read_text(encoding="utf-8"))
        cnn_runs, control_runs, train_seconds, first_model = [], [], [], None
        for index in range(seeds):
            seed = config.RANDOM_SEED + index
            for shuffled in (False, True):
                log(f"Training seed {seed}" + (" (shuffled-label control)" if shuffled else "") + "...")
                start = time.perf_counter()
                with quiet:
                    run = experiments.record_training({"RANDOM_SEED": seed}, f"evaluate seed {seed}", {}, shuffle_labels=shuffled)
                    run = experiments.evaluate(run["id"])
                elapsed = time.perf_counter() - start
                metrics = next(iter(run["evaluations"].values()))
                row = dict(seed=seed, **{m: metrics[m] for m in METRICS}, confusion=metrics.get("confusion"))
                (control_runs if shuffled else cnn_runs).append(row)
                if not shuffled:
                    train_seconds.append(elapsed)
                    if first_model is None:
                        first_model = experiments.experiment_directory(run["id"]) / "model.pt"
        predictor = Predictor(first_model)
        log("Scoring baselines and robustness...")
        result = dict(seeds=seeds, test_files=len(data["test"]), test_pii_files=sum(r["label"] for r in data["test"]),
                      settings={k: getattr(config, k) for k in ("KERNEL_SIZE", "NUM_FILTERS", "DROPOUT_RATE", "LEARNING_RATE",
                                                                  "BATCH_SIZE", "EPOCHS", "WEIGHT_DECAY", "PREDICTION_THRESHOLD",
                                                                  "PATH_FAMILIES", "DATASET_SEED", "RANDOM_SEED")},
                      cnn_runs=cnn_runs, cnn_summary=summarize(cnn_runs),
                      control_runs=control_runs, control_summary=summarize(control_runs),
                      baselines=baselines(data), robustness=robustness(predictor, data),
                      train_seconds_mean=statistics.mean(train_seconds))
        if measure_speed:
            log("Measuring speed...")
            with quiet:
                result["speed"] = speed(predictor, data, work)
    finally:
        for key, value in saved.items():
            setattr(config, key, value)
        shutil.rmtree(work, ignore_errors=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (results_dir / "evaluation.md").write_text(markdown(result), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce the README's results, baselines and variability.")
    parser.add_argument("--seeds", type=int, default=5, help="training seeds for the CNN and the control (default 5)")
    parser.add_argument("--no-speed", action="store_true", help="skip the speed measurements")
    parser.add_argument("--output", help="folder for evaluation.json and evaluation.md (default: outputs/)")
    args = parser.parse_args()
    outcome = evaluate(max(1, args.seeds), not args.no_speed, args.output)
    print()
    print(markdown(outcome))
    print(f"Saved {Path(args.output or config.OUTPUT_DIRECTORY) / 'evaluation.json'} and evaluation.md")
