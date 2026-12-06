"""Side-by-side experiment comparison and local CSV/HTML export."""
import csv
from html import escape
from itertools import combinations
import json
from pathlib import Path

from experiments import NOTES, checkpoint_reason, diagnostics

METRICS = ("precision", "recall", "f1", "f2", "auc", "average_precision", "calibration_error",
           "threshold", "temperature", "examples", "confusion")


def evaluation_groups(run):
    return {"Synthetic validation": run["validation"], **{
        f"{result['condition']['kind'].replace('_', ' ').capitalize()} {result['condition']['fingerprint'][:10]}": result
        for result in run["evaluations"].values()
    }}


def comparison_warnings(runs):
    warnings = []
    for left, right in combinations(runs, 2):
        differences = []
        if left["dataset"]["id"] != right["dataset"]["id"]:
            differences.append("synthetic dataset")
        elif (left["dataset"]["configuration"] or {}).get("DATASET_SEED") != (
                right["dataset"]["configuration"] or {}).get("DATASET_SEED"):
            differences.append("dataset seed")
        if left["hyperparameters"]["RANDOM_SEED"] != right["hyperparameters"]["RANDOM_SEED"]:
            differences.append("training seed")
        if (left["feedback"]["fingerprint"] != right["feedback"]["fingerprint"]
                or left["hyperparameters"]["FEEDBACK_REPEAT"] != right["hyperparameters"]["FEEDBACK_REPEAT"]):
            differences.append("feedback labels or weighting")
        if (set(left["evaluations"]) != set(right["evaluations"])
                or left["validation"]["threshold"] != right["validation"]["threshold"]
                or left["hyperparameters"]["USE_METADATA_FEATURES"] != right["hyperparameters"]["USE_METADATA_FEATURES"]
                or left["hyperparameters"]["CALIBRATE_SCORES"] != right["hyperparameters"]["CALIBRATE_SCORES"]):
            differences.append("evaluation conditions")
        if left["validation"]["shuffled_labels"] != right["validation"]["shuffled_labels"]:
            differences.append("training label protocol")
        if differences:
            warnings.append(f"{left['name']} and {right['name']} differ in {', '.join(differences)}.")
    return warnings


def comparison_rows(runs):
    for key in sorted({k for run in runs for k in run["hyperparameters"]}):
        yield f"Parameter / {key}", [run["hyperparameters"].get(key) for run in runs]
    for label, getter in (
        ("Experiment ID", lambda r: r["id"]), ("Recorded", lambda r: r["created"]),
        ("Dataset ID", lambda r: r["dataset"]["id"]),
        ("Dataset configuration", lambda r: r["dataset"]["configuration"]),
        ("Split sizes", lambda r: r["dataset"]["counts"]),
        ("Training examples per epoch including feedback repeats", lambda r: r["validation"]["effective_training_examples"]),
        ("Unique families", lambda r: r["dataset"]["families"]),
        ("Feedback labels", lambda r: r["feedback"]["count"]),
        ("Feedback fingerprint", lambda r: r["feedback"]["fingerprint"]),
        ("Training labels", lambda r: "Shuffled control" if r["validation"]["shuffled_labels"] else "Original labels"),
        ("Training seconds", lambda r: r["validation"]["seconds"]),
        ("Parameter count", lambda r: r["validation"]["parameter_count"]),
        ("Epochs completed", lambda r: r["validation"]["epochs_run"]),
        ("Training loss at saved epoch", lambda r: r["validation"]["history"][r["validation"]["best_epoch"] - 1]["train"]),
        ("Validation loss at saved epoch", lambda r: r["validation"]["best_validation_loss"]),
        ("Selected checkpoint", checkpoint_reason),
    ):
        yield label, [getter(run) for run in runs]
    for key, label in NOTES:
        yield label, [run["notes"][key] for run in runs]
    groups = [evaluation_groups(run) for run in runs]
    for cohort in sorted({key for evaluations in groups for key in evaluations}):
        for metric in METRICS:
            yield f"{cohort} / {metric.replace('_', ' ')}", [
                results.get(cohort, {}).get(metric) for results in groups]


def display(value):
    if value is None:
        return "Unavailable"
    if isinstance(value, float):
        return f"{value:.5g}"
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def export_csv(path, runs):
    def cell(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Field", *(cell(run["name"]) for run in runs)])
        for label, values in comparison_rows(runs):
            writer.writerow([label, *(cell(display(value)) for value in values)])
        for warning in comparison_warnings(runs):
            writer.writerow(["Comparison warning", cell(warning)])
        writer.writerow([])
        writer.writerow(["Experiment ID", "Evaluation", "Series", "X", "Y"])
        for run in runs:
            for series, metric in (("Training loss", "train"), ("Validation loss", "validation"),
                                   ("Validation ROC AUC", "validation_auc")):
                for epoch, record in enumerate(run["validation"]["history"], start=1):
                    writer.writerow([run["id"], "", series, epoch, record[metric]])
            for cohort, result in evaluation_groups(run).items():
                for key in ("precision_recall", "recall_at_k"):
                    for x, y in result[key]:
                        writer.writerow([run["id"], cohort, key, x, y])
                for entry in result["reliability"]:
                    writer.writerow([run["id"], cohort, "calibration", entry["mean_score"], entry["positive_rate"]])


COLORS = ("#1455a0", "#ab301e", "#237250", "#85509c", "#865402", "#217d86")


def chart(title, x_label, y_label, series, unit_y=False, identity=False):
    visible = [(name, points) for name, points in series if points]
    if not visible:
        return ""
    xmax = 1 if identity or x_label == "Recall" else (max(x for _, points in visible for x, _ in points) or 1)
    ymin = 0
    ymax = 1 if unit_y else max(y for _, points in visible for _, y in points) or 1
    axis = []
    for i in range(6):
        x, y = 70 + i * 116, 234 - i * 40
        axis.append(f'<path d="M70 {y} H650 M{x} 34 V234" stroke="#dde3ec" fill="none"/>')
        axis.append(f'<text x="{x}" y="253" text-anchor="middle">{xmax * i / 5:.3g}</text>')
        axis.append(f'<text x="62" y="{y+4}" text-anchor="end">{ymin + (ymax-ymin)*i/5:.3g}</text>')
    if identity:
        axis.append('<path d="M70 234 L650 34" stroke="#65748a" stroke-dasharray="5 5"/>')
    legend = []
    for index, (name, points) in enumerate(visible):
        color = COLORS[index % len(COLORS)]
        coords = [(70 + 580*x/xmax, 234 - 200*(y-ymin)/(ymax-ymin)) for x, y in points]
        polyline = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        endx, endy = coords[-1]
        dash = ("", "8 3", "3 3", "8 3 2 3")[(index // len(COLORS)) % 4]
        axis.append(f'<polyline points="{polyline}" fill="none" stroke="{color}" '
                    f'stroke-width="2" stroke-dasharray="{dash}"/>')
        axis.append(f'<circle cx="{endx:.2f}" cy="{endy:.2f}" r="3" fill="{color}"/>')
        legend.append(f'<li style="color:{color}">{escape(name)}</li>')
    return (f'<figure><figcaption>{escape(title)}</figcaption><svg viewBox="0 0 680 285" role="img" '
            f'aria-label="{escape(title)}">{"".join(axis)}'
            f'<text x="360" y="275" text-anchor="middle">{escape(x_label)}</text>'
            f'<text transform="translate(16 134) rotate(-90)" text-anchor="middle">{escape(y_label)}</text>'
            f'</svg><ul class="legend">{"".join(legend)}</ul></figure>')


def export_html(path, runs):
    names = [f"{index}. {run['name']}" for index, run in enumerate(runs, 1)]
    warnings = "".join(f"<li>{escape(message)}</li>" for message in comparison_warnings(runs))
    rows = []
    for label, values in comparison_rows(runs):
        cells = [f"<th scope='row'>{escape(label)}</th>"]
        cells.extend(f"<td>{escape(display(value))}</td>" for value in values)
        differs = label.startswith("Parameter / ") and len({display(value) for value in values}) > 1
        highlight = ' class="difference"' if differs else ""
        rows.append(f'<tr{highlight}>{"".join(cells)}</tr>')
    charts = []
    for title, key in (("Training loss", "train"), ("Validation loss", "validation"),
                       ("Validation ROC AUC", "validation_auc")):
        series = [(name, [(i, record[key]) for i, record in enumerate(run["validation"]["history"], 1)])
                  for name, run in zip(names, runs)]
        charts.append(chart(title, "Epoch", title, series, key == "validation_auc"))
    groups = [evaluation_groups(run) for run in runs]
    for cohort in sorted({key for results in groups for key in results}):
        for title, key, xlabel, ylabel in (
            ("Precision–recall", "precision_recall", "Recall", "Precision"),
            ("Recall@K", "recall_at_k", "Paths reviewed (K)", "Recall"),
            ("Calibration", "reliability", "Mean predicted score", "Observed positive rate"),
        ):
            series = []
            for name, results in zip(names, groups):
                if cohort in results:
                    points = results[cohort][key]
                    if key == "reliability":
                        points = [(bin["mean_score"], bin["positive_rate"]) for bin in points]
                    series.append((name, points))
            charts.append(chart(f"{cohort} · {title}", xlabel, ylabel, series, True, key == "reliability"))
        for name, results in zip(names, groups):
            if cohort not in results:
                continue
            counts = results[cohort]["confusion"]
            charts.append(
                f"<figure><figcaption>{escape(cohort)} · Confusion matrix · {escape(name)}</figcaption>"
                '<table><thead><tr><th>Actual</th><th>Predicted PII</th><th>Predicted clean</th></tr></thead>'
                f"<tbody><tr><th>PII</th><td>{counts['tp']}</td><td>{counts['fn']}</td></tr>"
                f"<tr><th>Clean</th><td>{counts['fp']}</td><td>{counts['tn']}</td></tr></tbody></table></figure>"
            )
    diagnostic = "".join(f"<h3>{escape(name)}</h3><ul>" +
                         "".join(f"<li>{escape(note)}</li>" for note in diagnostics(run)) + "</ul>"
                         for name, run in zip(names, runs))
    header = "".join(f'<th scope="col">{escape(name)}</th>' for name in names)
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>CNN experiments</title>
<style>
body {{ color:#1d2939; background:#f6f8fb; font:15px system-ui,sans-serif; margin: 2rem auto; max-width: 1200px; padding:0 1rem; }}
table {{ border-collapse: collapse; width:100%; background:white; }}
th,td {{ padding:.5rem; text-align:left; border:1px solid #dce3ec; overflow-wrap:anywhere; white-space:pre-wrap; }}
td {{ min-width: 9rem; }} .scroll {{overflow:auto;}} .difference {{ background:#fff0ca; }}
.plots {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,380px),1fr)); gap:1rem; }}
figure {{ border:1px solid #dce3ec; border-radius:8px; margin:0; padding:1rem; background:white; }}
figcaption {{ font-weight:650; }} svg {{width:100%;font:13px system-ui;}} .legend {{display:flex;flex-wrap:wrap;gap:1.5rem;}}
</style><h1>CNN experiments</h1>
{"<h2>Comparison conditions</h2><ul>" + warnings + "</ul>" if warnings else ""}
<h2>Metrics and settings</h2><p>Highlighted rows mark parameter differences.</p>
<div class="scroll"><table><thead><tr><th>Field</th>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<h2>Learning curves and evaluation</h2><div class="plots">{"".join(charts)}</div>
<h2>Training diagnostics</h2>{diagnostic}</html>"""
    Path(path).write_text(html, encoding="utf-8")
