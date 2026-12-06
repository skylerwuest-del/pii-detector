"""Local experiment storage, explicit evaluation and manual checkpoint activation."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re
import shutil
from uuid import uuid4

import config
from experiment_settings import validate
from preprocessing import normalize_path

SPLITS = ("train", "validation", "test")
NOTES = (
    ("hypothesis", "Hypothesis"), ("parameter", "Parameter changing"), ("reason", "Why I chose it"),
    ("expectation", "Expected outcome"), ("observations", "Observations"),
    ("supported", "Did the results support my hypothesis?"), ("next", "What I will test next"),
)


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def history_directory():
    return config.OUTPUT_DIRECTORY / "experiments"


def experiment_directory(run_id):
    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
        raise ValueError("Invalid experiment ID.")
    return history_directory() / run_id


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_summary(data):
    counts = {split: len(data[split]) for split in SPLITS}
    families = {record["family"] for split in SPLITS for record in data[split]}
    return dict(id=fingerprint(data), counts=counts,
                families=len(families), configuration=data.get("configuration"))


def record_training(parameters, name, notes, on_epoch=None, cancel=None, *, shuffle_labels=False):
    from train import feedback_records, load_dataset, run_training

    selected = validate(parameters)
    data = load_dataset()
    description = dataset_summary(data)
    for split in SPLITS:
        if {record["label"] for record in data[split]} != {0, 1}:
            raise ValueError(f"The {split} split needs examples of both classes.")
    family_sets = [{row["family"] for row in data[split]} for split in SPLITS]
    if any(a & b for index, a in enumerate(family_sets) for b in family_sets[index + 1:]):
        raise ValueError("A synthetic path family appears in more than one split.")
    path_sets = [{path_hash(row["path"]) for row in data[split]} for split in SPLITS]
    if any(a & b for index, a in enumerate(path_sets) for b in path_sets[index + 1:]):
        raise ValueError("A normalized synthetic path appears in more than one split.")
    feedback = feedback_records(selected, data)
    run_id = uuid4().hex
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    root = history_directory()
    root.mkdir(parents=True, exist_ok=True)
    staging = root / f".{run_id}"
    staging.mkdir()
    try:
        validation = run_training(selected["RANDOM_SEED"], selected["EPOCHS"], staging / "model.pt",
                                  data=data, on_epoch=on_epoch, cancel=cancel, parameters=selected,
                                  feedback=feedback, shuffle_labels=shuffle_labels)
        if validation is None:
            return None
        dataset_path = root / "datasets" / f"{description['id']}.json"
        if not dataset_path.is_file():
            write_json(dataset_path, data)
        default_name = "Shuffled-label control" if shuffle_labels else "Experiment"
        run = dict(id=run_id, name=name.strip() or f"{default_name} {now}", created=now,
                   hyperparameters=validation["selected_settings"], dataset=description,
                   feedback=dict(count=len(feedback), fingerprint=fingerprint(sorted(feedback, key=lambda r: r["path"])),
                                 path_hashes=sorted(path_hash(row["path"]) for row in feedback)),
                   notes={key: (notes or {}).get(key, "") for key, _ in NOTES},
                   validation=validation, evaluations={})
        write_json(staging / "experiment.json", run)
        staging.rename(experiment_directory(run_id))
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(f"Saved experiment {run_id}: {run['name']}")
    print(checkpoint_reason(run))
    print(f"Validation F1 {validation['f1']:.3f}, F2 {validation['f2']:.3f}, ROC AUC {validation['auc']:.3f}.")
    return run


def path_hash(path):
    return fingerprint(normalize_path(path, True))


def get_run(run_id):
    return read_json(experiment_directory(run_id) / "experiment.json")


def list_runs():
    return sorted((read_json(path) for path in history_directory().glob("*/experiment.json")
                   if re.fullmatch(r"[0-9a-f]{32}", path.parent.name)),
                  key=lambda run: (run["created"], run["id"]), reverse=True)


def save_notes(run_id, notes):
    run = get_run(run_id)
    run["notes"] = {key: notes.get(key, "") for key, _ in NOTES}
    write_json(experiment_directory(run_id) / "experiment.json", run)
    return run


def activate(run_id):
    run = get_run(run_id)
    output = config.OUTPUT_DIRECTORY
    active = output / "model.pt"
    metrics = output / "training_metrics.json"
    if active.is_file():
        previous = active.read_bytes()
        try:
            archive = experiment_directory(read_json(metrics).get("experiment_id", "")) / "model.pt"
            already_archived = previous == archive.read_bytes()
        except (OSError, ValueError, TypeError):
            already_archived = False
        if not already_archived:
            legacy = output / "previous_active" / hashlib.sha256(previous).hexdigest()
            if not (legacy / "model.pt").exists():
                legacy.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(active, legacy / "model.pt")
                if metrics.is_file():
                    shutil.copyfile(metrics, legacy / metrics.name)
    temporary = output / f".model-{uuid4().hex}.tmp"
    try:
        shutil.copyfile(experiment_directory(run_id) / "model.pt", temporary)
        temporary.replace(active)
    finally:
        temporary.unlink(missing_ok=True)
    write_json(metrics, dict(run["validation"], experiment_id=run_id, experiment_name=run["name"]))
    return run


def read_benchmark(path, needs_size=False):
    """Read manually assigned labels from local CSV metadata. Never open listed files."""
    records = []
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"path", "label"} <= set(reader.fieldnames or []):
            raise ValueError("The external CSV needs path and label columns, plus size if metadata features are enabled.")
        for number, row in enumerate(reader, 2):
            name = (row.get("path") or "").strip().replace("\\", "/")
            label = (row.get("label") or "").strip()
            relative = PureWindowsPath(name)
            if not relative.parts or relative.anchor or ".." in relative.parts or label not in ("0", "1"):
                raise ValueError(f"External CSV row {number} needs a relative path and a 0 or 1 label.")
            name = relative.as_posix()
            normalized = normalize_path(name, True)
            if normalized in seen:
                raise ValueError(f"Duplicate benchmark path on row {number}.")
            seen.add(normalized)
            raw_size = (row.get("size") or "").strip()
            if (needs_size or raw_size) and not re.fullmatch(r"[0-9]+", raw_size):
                raise ValueError(f"External CSV row {number} needs a nonnegative size in bytes.")
            records.append(dict(path=name, label=int(label), size=int(raw_size or 0), family="external"))
    if {row["label"] for row in records} != {0, 1}:
        raise ValueError("The external benchmark needs examples of both classes.")
    return records


def evaluate(run_id, benchmark=None):
    """Explicitly score the archived synthetic test split or an independent labeled CSV."""
    import torch
    from model import PathCNN
    from preprocessing import PathEncoder, metadata_features
    from train import evaluation_metrics, predict_logits

    run = get_run(run_id)
    root = experiment_directory(run_id)
    data = read_json(history_directory() / "datasets" / f"{run['dataset']['id']}.json")
    if dataset_summary(data)["id"] != run["dataset"]["id"]:
        raise ValueError("The archived dataset does not match the experiment fingerprint.")
    checkpoint = torch.load(root / "model.pt", map_location="cpu", weights_only=True)
    model = PathCNN(**checkpoint["model_settings"])
    model.load_state_dict(checkpoint["state_dict"])
    encoder = PathEncoder(**checkpoint["encoder"])
    if benchmark:
        records = read_benchmark(benchmark, model.num_extra_features > 0)
        reserved = {path_hash(row["path"]) for split in SPLITS for row in data[split]}
        reserved.update(digest for previous in list_runs() for digest in previous["feedback"]["path_hashes"])
        if any(path_hash(row["path"]) in reserved for row in records):
            raise ValueError("The benchmark overlaps this run's synthetic dataset or training feedback.")
        cohort = "external_benchmark"
    else:
        records, cohort = data["test"], "synthetic_test"
    identity = dict(kind=cohort, fingerprint=fingerprint(records), examples=len(records),
                    method="saved checkpoint threshold and temperature")
    batch_size = run["hyperparameters"]["BATCH_SIZE"]
    paths = torch.tensor([encoder.encode(r["path"]) for r in records], dtype=torch.long)
    extra = (torch.tensor([metadata_features(r["path"], r["size"]) for r in records], dtype=torch.float32)
             if model.num_extra_features else None)
    result = evaluation_metrics(records, predict_logits(model, paths, extra, batch_size),
                                checkpoint["temperature"], checkpoint["threshold"],
                                data.get("family_names") if not benchmark else None)
    result.update(condition=identity, evaluated=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    if benchmark:
        result["benchmark_paths"] = sorted(path_hash(row["path"]) for row in records)
        archive = history_directory() / "benchmarks" / f"{identity['fingerprint']}.json"
        if not archive.exists():
            write_json(archive, records)
    key = f"{cohort}:{identity['fingerprint']}"
    run["evaluations"].pop(key, None)
    run["evaluations"][key] = result
    write_json(root / "experiment.json", run)
    return run


def checkpoint_reason(run):
    result = run["validation"]
    criterion = run["hyperparameters"]["CHECKPOINT_BY"]
    explanation = ("highest validation ROC AUC rounded to three decimals, then lowest validation loss"
                   if criterion == "auc" else "lowest validation loss")
    return (f"Epoch {result['best_epoch']} of {result['epochs_run']} saved for {explanation}. "
            "Exact ties retain the earlier epoch.")


def diagnostics(run):
    result = run["validation"]
    history = result["history"]
    messages = [checkpoint_reason(run)]
    if result["interrupted"]:
        messages.append("Training was interrupted. Only completed epochs were eligible.")
    elif result["stopped_early"]:
        messages.append("Early stopping triggered after the configured patience without checkpoint improvement.")
    if len(history) >= 3:
        first, last = history[-min(5, len(history))], history[-1]
        if last["train"] < first["train"] and last["validation"] > first["validation"]:
            messages.append("Training loss fell while validation loss rose. This may indicate overfitting.")
        if last["validation"] - last["train"] > first["validation"] - first["train"] + 0.05:
            messages.append("The recent loss gap widened by more than 0.05. Check whether training gains transfer to validation.")
        auc = [row["validation_auc"] for row in history]
        if len(auc) >= 5 and max(auc[-4:]) <= max(auc[:-4]) + 0.001:
            messages.append("Validation AUC has gained at most 0.001 over the last four epochs. Ranking may have plateaued.")
        if max(auc[-5:]) - min(auc[-5:]) >= 0.10:
            messages.append("Recent validation AUC spans at least 0.10. Check for unstable updates or a small validation set.")
        if max(auc) < 0.60 and last["train"] >= 0.90 * history[0]["train"]:
            messages.append("Weak validation ranking and little training-loss improvement suggest possible underfitting.")
    if result["calibration_error"] >= 0.10:
        messages.append("Validation calibration error is at least 0.10. Inspect reliability bins before interpreting scores as probabilities.")
    return messages
