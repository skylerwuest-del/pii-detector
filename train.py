"""CPU training, validation checkpoint selection, and held-out evaluation.

Improvements over plain Adam training: class-balanced loss, AdamW weight decay,
gradient clipping, learning-rate reduction on plateaus, early stopping, per-epoch
path augmentation, a validation-tuned decision threshold, richer metrics, and
validation diagnostics for manually configured experiments.
"""
import argparse
import copy
import json
import math
import random
import re
import statistics
import time
from itertools import groupby
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import config
import ui
from model import PathCNN, model_settings
from preprocessing import PathEncoder, metadata_features, normalize_path
from experiment_settings import validate
from preprocessing import NUM_METADATA_FEATURES

# Neutral parent folders and file-name habits seen on real computers. They carry no label,
# so adding them teaches the CNN to ignore context and focus on the informative fragments.
NEUTRAL_DIRECTORIES = ("users/alex", "documents", "downloads", "desktop", "backup", "old files",
                       "2023", "2024", "projects", "shared", "onedrive", "new folder", "temp", "d")
COPY_SUFFIXES = (" (1)", " - copy", "_copy", "_final", "_v2", "_old", "-backup")
PII_KEYWORDS = frozenset(
    "ssn payroll employee personnel passport tax w2 w4 pii patient medical salary "
    "contacts roster bank dni nomina onboarding".split()
)


def keyword_prediction(path):
    """Fixed whole-token baseline over path components and filenames."""
    return int(bool(PII_KEYWORDS.intersection(re.findall(r"[a-z0-9]+", normalize_path(path, True)))))


def ranking_curves(labels, scores):
    """Use every distinct threshold for PR and every review budget K for recall."""
    positives = sum(labels)
    if not positives:
        return [], [], None
    ranked = sorted(zip(scores, labels), key=lambda pair: pair[0], reverse=True)
    pr = [[0, 1]]
    recall_at_k = [[0, 0]]
    seen = caught = 0
    average_precision = 0.0
    for _, group in groupby(ranked, key=lambda pair: pair[0]):
        group_labels = [label for _, label in group]
        count, hits = len(group_labels), sum(group_labels)
        # Expected recall for partial tie groups gives equal credit to equally scored paths.
        recall_at_k.extend([seen + k, (caught + hits * k / count) / positives] for k in range(1, count + 1))
        caught += hits
        seen += count
        precision = caught / seen
        pr.append([caught / positives, precision])
        average_precision += hits / positives * precision
    return pr, recall_at_k, average_precision


def augment_path(path, rng, chance=None):
    """Training-only variation of a relative path. The label is never changed."""
    chance = config.AUGMENT_PROBABILITY if chance is None else chance
    directory, slash, name = path.rpartition("/")
    stem, dot, extension = name.rpartition(".")
    if not dot:
        stem, extension = name, ""
    if rng.random() < chance:  # Real files use different separators: employee_list / employee-list.
        separator = rng.choice(["_", "-", " "])
        stem = stem.replace("_", separator)
    if rng.random() < chance / 2:  # Duplicated or versioned files are common.
        stem += rng.choice(COPY_SUFFIXES)
    name = stem + (dot + extension if dot else "")
    path = directory + slash + name
    if rng.random() < chance:  # Real scans have deeper, unrelated parent folders.
        prefix = "/".join(rng.choice(NEUTRAL_DIRECTORIES) for _ in range(rng.randint(1, 3)))
        path = prefix + "/" + path
    if rng.random() < chance / 2 and path:  # One typo, as in hand-named files.
        index = rng.randrange(len(path))
        path = path[:index] + rng.choice(config.CHARACTERS) + path[index + 1:]
    return path


def metrics(labels, predictions):
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return dict(precision=precision, recall=recall,
                f1=2 * precision * recall / max(1e-12, precision + recall),
                accuracy=(tp + tn) / max(1, len(labels)), specificity=tn / max(1, tn + fp),
                confusion=dict(tp=tp, fp=fp, fn=fn, tn=tn))


def fbeta(precision, recall, beta):
    denominator = beta * beta * precision + recall
    return (1 + beta * beta) * precision * recall / denominator if denominator else 0.0


def roc_auc(labels, scores):
    """Probability a random positive outranks a random negative (ties count half)."""
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return float("nan")
    wins = preceding_negatives = 0
    for _, group in groupby(sorted(zip(scores, labels)), key=lambda pair: pair[0]):
        group_labels = [label for _, label in group]
        hits = sum(group_labels)
        misses = len(group_labels) - hits
        wins += hits * (preceding_negatives + 0.5 * misses)
        preceding_negatives += misses
    return wins / (positives * negatives)


def tune_threshold(labels, scores, beta):
    """Pick the cutoff with the best F-beta on VALIDATION data.

    Many cutoffs tie on a small set, so take the median of the tied range rather than
    an arbitrary edge; this is steadier on unseen paths.
    """
    candidates = [i / 100 for i in range(5, 96)]
    results = []
    for cutoff in candidates:
        m = metrics(labels, [int(s >= cutoff) for s in scores])
        results.append(fbeta(m["precision"], m["recall"], beta))
    best = max(results)
    tied = [c for c, r in zip(candidates, results) if r >= best - 1e-9]
    return float(statistics.median(tied)), best


def predict_logits(model, x, extra, batch_size):
    model.eval()
    logits = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch_extra = extra[start:start + batch_size] if extra is not None else None
            logits.append(model(x[start:start + batch_size], batch_extra))
    return torch.cat(logits) if logits else torch.zeros(0)


def fit_temperature(logits, labels):
    """One scalar T so sigmoid(logit / T) matches validation frequencies (temperature scaling).

    T > 1 softens over-confident scores. Ranking, and therefore AUC, is unchanged.
    Only T >= 1 is allowed: a nearly separable validation set always "asks" for sharper
    scores, which then over-state confidence on harder unseen paths.
    """
    y = torch.tensor(labels, dtype=torch.float32)
    loss = nn.BCEWithLogitsLoss()
    candidates = [1.1 ** i for i in range(50)]  # 1 .. ~107, geometric grid.
    return min(candidates, key=lambda t: loss(logits / t, y).item())


def calibration_error(labels, scores, bins=10):
    """Expected calibration error and per-bin (count, mean score, positive rate)."""
    table = []
    total_error = 0.0
    for b in range(bins):
        low, high = b / bins, (b + 1) / bins
        members = [(y, s) for y, s in zip(labels, scores) if low <= s < high or (b == bins - 1 and s == 1.0)]
        if members:
            mean_score = sum(s for _, s in members) / len(members)
            positive_rate = sum(y for y, _ in members) / len(members)
            total_error += len(members) / max(1, len(labels)) * abs(mean_score - positive_rate)
            table.append(dict(bin=f"{low:.1f}-{high:.1f}", count=len(members), mean_score=mean_score, positive_rate=positive_rate))
    return total_error, table


TOKEN_SPLIT = re.compile(r"[/_\-. ()\d]+")


def error_analysis(records, labels, predictions, family_names):
    """Group evaluation errors by family and count recurring path tokens."""
    by_family, tokens = {}, {"false_alarm": {}, "missed": {}}
    for record, y, p in zip(records, labels, predictions):
        if y == p:
            continue
        kind = "false_alarm" if p else "missed"
        name = family_names.get(record.get("family"), str(record.get("family")))
        entry = by_family.setdefault(name, dict(family=name, label=y, false_alarms=0, missed=0, examples=0))
        entry["false_alarms" if p else "missed"] += 1
        for token in {t for t in TOKEN_SPLIT.split(record["path"].lower()) if len(t) > 2 and t not in ("txt", "csv", "tsv", "log", "json", "md")}:
            tokens[kind][token] = tokens[kind].get(token, 0) + 1
    totals = {}
    for record in records:
        name = family_names.get(record.get("family"), str(record.get("family")))
        totals[name] = totals.get(name, 0) + 1
    for name, entry in by_family.items():
        entry["examples"] = totals.get(name, 0)
    families = sorted(by_family.values(), key=lambda e: -(e["false_alarms"] + e["missed"]))
    top = lambda d: sorted(d.items(), key=lambda kv: -kv[1])[:10]
    return dict(families=families, false_alarm_words=top(tokens["false_alarm"]), missed_words=top(tokens["missed"]))


def load_dataset():
    path = config.DATA_DIRECTORY / "dataset.json"
    if not path.is_file():
        raise OSError(f"Training data not found at {path}. Run generate_data.py first.")
    return json.loads(path.read_text(encoding="utf-8"))


def feedback_records(settings, data):
    """Your review decisions as extra training examples (never validation/test, which stay synthetic)."""
    if not settings["USE_FEEDBACK"]:
        return []
    from experiments import list_runs, path_hash
    from review import load_feedback
    reserved = {path_hash(r["path"]) for split in ("validation", "test") for r in data[split]}
    reserved.update(digest for previous in list_runs() for result in previous["evaluations"].values()
                    for digest in result.get("benchmark_paths", []))
    return [dict(path=e["path"], label=int(e["label"]), size=e.get("size") or 0, family="feedback")
            for e in load_feedback() if e.get("path") and path_hash(e["path"]) not in reserved]


def run_training(seed, epochs, checkpoint=None, shuffle_labels=False, quiet=False, data=None, on_epoch=None, cancel=None,
                 parameters=None, feedback=None):
    """Train one CNN. Returns a results dict; saves weights only when `checkpoint` is given.

    on_epoch(epoch, epochs, record, improved) is called after every epoch (for a GUI);
    cancel is an optional threading.Event: setting it stops like Ctrl+C and keeps the best epoch.
    """
    started = time.monotonic()
    selected = validate({key.upper(): value for key, value in (parameters or {}).items()})
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config.NUM_THREADS)
    rng = random.Random(seed)
    data = data or load_dataset()
    encoder = PathEncoder(config.CHARACTERS, config.MAX_PATH_LENGTH, config.STRIP_ACCENTS)
    settings = model_settings()
    for name in ("embedding_dim", "kernel_size", "num_filters", "dropout_rate"):
        settings[name] = selected[name.upper()]
    settings["num_extra_features"] = NUM_METADATA_FEATURES if selected["USE_METADATA_FEATURES"] else 0
    batch_size = selected["BATCH_SIZE"]
    use_metadata = settings["num_extra_features"] > 0
    encode = lambda paths: torch.tensor([encoder.encode(p) for p in paths], dtype=torch.long)
    def extras(records, paths=None):
        if not use_metadata:
            return None
        paths = paths or [r["path"] for r in records]
        return torch.tensor([metadata_features(p, r.get("size", 0)) for p, r in zip(paths, records)], dtype=torch.float32)
    feedback = feedback_records(selected, data) if feedback is None else feedback
    train_records = list(data["train"]) + feedback * selected["FEEDBACK_REPEAT"]
    splits = ("validation",)
    labels = {split: [r["label"] for r in data[split]] for split in splits}
    train_labels = [r["label"] for r in train_records]
    if shuffle_labels:  # Control run: a model that learns from labels must fail on shuffled ones.
        rng.shuffle(train_labels)
    y_train = torch.tensor(train_labels, dtype=torch.float32)
    x = {s: encode([r["path"] for r in data[s]]) for s in splits}
    extra = {s: extras(data[s]) for s in splits}
    y = {s: torch.tensor(labels[s], dtype=torch.float32) for s in splits}
    model = PathCNN(**settings)
    initial = model.conv.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=selected["LEARNING_RATE"], weight_decay=selected["WEIGHT_DECAY"])
    scheduler = None
    if selected["USE_LR_SCHEDULER"] and selected["LR_FACTOR"] < 1:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=selected["LR_FACTOR"], patience=selected["LR_PATIENCE"])
    positives = sum(train_labels)
    # Weighting the rarer class keeps a skewed corpus from teaching "always predict the majority".
    pos_weight = torch.tensor([(len(train_labels) - positives) / max(1, positives)]) if selected["BALANCE_CLASSES"] else None
    # Binary cross-entropy penalizes wrong binary predictions; logits version is numerically stable.
    loss_function = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best_loss, best_epoch, best_state, stale = float("inf"), 0, None, 0
    best_key, best_auc = None, float("nan")  # Keys compare as "larger is better".
    history, stopped_early, interrupted = [], False, False
    if not quiet:
        ui.info(f"Training on {len(train_labels)} paths ({positives} positive"
                + (f", incl. {len(feedback)} from your feedback" if feedback else "")
                + f"), validating on {len(labels['validation'])}; seed {seed}"
                + (" [SHUFFLED-LABEL CONTROL]" if shuffle_labels else "")
                + (" [+ metadata features]" if use_metadata else ""))
        print(ui.style(f"{'epoch':>5}  {'':22}  {'train':>7}  {'valid':>7}  {'val AUC':>7}  {'val F1':>6}  {'lr':>8}", "bold"))
    try:
        for epoch in range(1, epochs + 1):
            if cancel is not None and cancel.is_set():
                raise KeyboardInterrupt  # Same clean path as Ctrl+C: keep the best epoch so far.
            paths = [r["path"] for r in train_records]
            if selected["AUGMENT_TRAINING_PATHS"]:
                paths = [augment_path(p, rng, selected["AUGMENT_PROBABILITY"]) for p in paths]
            train_extra = extras(train_records, paths)
            tensors = (encode(paths), train_extra, y_train) if use_metadata else (encode(paths), y_train)
            loader = DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=True)
            model.train()
            total = 0.0
            for batch in loader:
                if cancel is not None and cancel.is_set():
                    raise KeyboardInterrupt
                batch_x, batch_y = batch[0], batch[-1]
                loss = loss_function(model(batch_x, batch[1] if use_metadata else None), batch_y)
                optimizer.zero_grad()
                loss.backward()  # Chain rule computes derivatives through CNN operations.
                if config.GRADIENT_CLIP:
                    nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP)
                optimizer.step()  # Update embedding, convolution and output weights.
                total += loss.item() * len(batch_y)
            logits = predict_logits(model, x["validation"], extra["validation"], batch_size)
            validation_loss = loss_function(logits, y["validation"]).item()
            training_loss = total / len(train_labels)
            if not math.isfinite(training_loss) or not math.isfinite(validation_loss):
                raise ValueError(f"Loss became nonfinite at epoch {epoch}. Check the initial learning rate and other settings.")
            epoch_scores = torch.sigmoid(logits).tolist()
            validation_f1 = metrics(labels["validation"], [int(s >= selected["PREDICTION_THRESHOLD"]) for s in epoch_scores])["f1"]
            validation_auc = roc_auc(labels["validation"], epoch_scores)
            learning_rate = optimizer.param_groups[0]["lr"]
            if scheduler is not None:
                scheduler.step(validation_loss)
            record = dict(train=training_loss, validation=validation_loss,
                          validation_f1=validation_f1, validation_auc=validation_auc, learning_rate=learning_rate)
            history.append(record)
            # Ranking quality (AUC) is what the scanner relies on and is less noisy than log-loss,
            # which punishes confident mistakes on unseen families even when the ordering is good.
            key = validation_key(validation_auc, validation_loss, selected["CHECKPOINT_BY"])
            improved = best_key is None or key > best_key
            if improved:
                best_key, best_loss, best_auc, best_epoch, stale = key, validation_loss, validation_auc, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
            if on_epoch:
                on_epoch(epoch, epochs, record, improved)
            if not quiet:
                print(f"{epoch:>5}  {ui.bar(epoch / epochs, 22)}  {record['train']:7.4f}  {validation_loss:7.4f}  "
                      f"{validation_auc:7.3f}  {validation_f1:6.3f}  {learning_rate:8.1e}" + (ui.style("  best", "green") if improved else ""))
            if selected["EARLY_STOPPING_PATIENCE"] and stale >= selected["EARLY_STOPPING_PATIENCE"]:
                stopped_early = True
                if not quiet:
                    ui.warn(f"Early stopping: no validation improvement for {stale} epochs.")
                break
    except KeyboardInterrupt:
        interrupted = stopped_early = True
        if not quiet:
            ui.warn("Interrupted; keeping the best checkpoint found so far.")
    if best_state is None:
        if interrupted:
            return None
        raise RuntimeError("Training stopped before any epoch finished")
    model.load_state_dict(best_state)
    validation_logits = predict_logits(model, x["validation"], extra["validation"], batch_size)
    temperature = fit_temperature(validation_logits, labels["validation"]) if selected["CALIBRATE_SCORES"] else 1.0
    threshold = selected["PREDICTION_THRESHOLD"]
    if selected["AUTO_TUNE_THRESHOLD"]:
        validation_scores = torch.sigmoid(validation_logits / temperature).tolist()
        threshold, _ = tune_threshold(labels["validation"], validation_scores, selected["THRESHOLD_F_BETA"])
    results = evaluation_metrics(data["validation"], validation_logits, temperature, threshold,
                                 data.get("family_names", {}))
    results.update(
        evaluation="synthetic_validation", history=history, test_examples=len(data["test"]),
        effective_training_examples=len(train_records),
        parameters=dict(settings, batch_size=batch_size, learning_rate=selected["LEARNING_RATE"]),
        selected_settings=dict(selected, EPOCHS=epochs, RANDOM_SEED=seed,
                               GRADIENT_CLIP=config.GRADIENT_CLIP, NUM_THREADS=config.NUM_THREADS,
                               MAX_PATH_LENGTH=config.MAX_PATH_LENGTH, STRIP_ACCENTS=config.STRIP_ACCENTS,
                               CHARACTERS=config.CHARACTERS, STRIDE=config.STRIDE, PADDING=config.PADDING),
        seed=seed, best_epoch=best_epoch, best_validation_loss=best_loss, best_validation_auc=best_auc,
        epochs_run=len(history), stopped_early=stopped_early, interrupted=interrupted, shuffled_labels=shuffle_labels,
        feedback_examples=len(feedback), metadata_features=use_metadata,
        max_conv_weight_change=(initial - model.conv.weight.detach()).abs().max().item(),
        parameter_count=sum(p.numel() for p in model.parameters()),
        seconds=time.monotonic() - started,
    )
    if checkpoint:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state_dict=model.state_dict(), model_settings=settings, encoder=encoder.settings(),
                        threshold=float(threshold), temperature=float(temperature), fixed_experiment_threshold=True),
                   checkpoint)
    return results


def evaluation_metrics(records, logits, temperature, threshold, family_names=None):
    labels = [r["label"] for r in records]
    scores = torch.sigmoid(logits / temperature).tolist()
    predictions = [int(s >= threshold) for s in scores]
    results = metrics(labels, predictions)
    pr, recall_at_k, average_precision = ranking_curves(labels, scores)
    prevalence = sum(labels) / len(labels)
    ece, reliability = calibration_error(labels, scores)
    raw_ece, _ = calibration_error(labels, torch.sigmoid(logits).tolist())
    names = {int(i): name for i, name in (family_names or {}).items()}
    results.update(
        f2=fbeta(results["precision"], results["recall"], 2), auc=roc_auc(labels, scores),
        threshold=threshold, temperature=temperature, examples=len(labels),
        precision_recall=pr, recall_at_k=recall_at_k, average_precision=average_precision,
        positive_rate=prevalence, baseline_all_positive_f1=2 * prevalence / (1 + prevalence),
        keyword_baseline=metrics(labels, [keyword_prediction(r["path"]) for r in records]),
        calibration_error=ece, uncalibrated_calibration_error=raw_ece, reliability=reliability,
        errors=error_analysis(records, labels, predictions, names),
    )
    return results


def validation_key(auc, loss, criterion=None):
    if (criterion or config.CHECKPOINT_BY) == "auc" and auc == auc:
        return round(auc, 3), -loss
    return (-loss,)


def train(epochs=None, seed=None, on_epoch=None, cancel=None, parameters=None, name="", notes=None,
          *, shuffle_labels=False):
    """Save a fresh run to history. Activation and final evaluation are separate actions."""
    from experiments import record_training
    selected = {key.upper(): value for key, value in (parameters or {}).items()}
    if epochs is not None:
        selected["EPOCHS"] = epochs
    if seed is not None:
        selected["RANDOM_SEED"] = seed
    return record_training(selected, name, notes, on_epoch, cancel, shuffle_labels=shuffle_labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a fresh CNN experiment using the active dataset")
    parser.add_argument("--epochs", type=int, help="override EPOCHS")
    parser.add_argument("--seed", type=int, help="override RANDOM_SEED for this run")
    parser.add_argument("--name", default="", help="experiment name")
    parser.add_argument("--control", action="store_true", help="save one explicitly requested shuffled-label control")
    args = parser.parse_args()
    train(args.epochs, args.seed, name=args.name, shuffle_labels=args.control)
