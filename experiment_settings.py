"""Shared parameter definitions for manual experiments and dataset generation."""
import math
import config

# Config name: section, UI label, help. Types and defaults come from config.py.
FIELDS = {
    "NUM_FILTERS": ("Architecture", "Convolutional filters", "More filters learn more patterns and cost more compute."),
    "KERNEL_SIZE": ("Architecture", "Kernel size", "Wider windows see longer fragments and add weights."),
    "STRIDE": ("Architecture", "Stride", "Larger steps evaluate fewer windows and can skip short patterns."),
    "PADDING": ("Architecture", "Padding", "More zero padding adds windows at the edges of the encoded path."),
    "MAX_PATH_LENGTH": ("Architecture", "Maximum path length", "Longer inputs retain more folder context and cost more memory."),
    "EMBEDDING_DIM": ("Architecture", "Embedding dimension", "Wider character vectors add capacity and memory use."),
    "DROPOUT_RATE": ("Architecture", "Dropout", "Higher rates regularize more and can suppress useful signals."),
    "EPOCHS": ("Training", "Epochs", "More passes cost time and can widen the validation loss gap."),
    "LEARNING_RATE": ("Training", "Learning rate", "Larger updates can move faster or oscillate."),
    "BATCH_SIZE": ("Training", "Batch size", "Larger batches use more memory and make fewer updates per epoch."),
    "WEIGHT_DECAY": ("Training", "Weight decay", "Higher decay shrinks weights more strongly."),
    "RANDOM_SEED": ("Training", "Random seed", "Changes initialization, batch order, dropout, and augmentation."),
    "EARLY_STOPPING_PATIENCE": ("Training", "Early stopping patience", "Epochs without checkpoint improvement. Zero disables."),
    "USE_LR_SCHEDULER": ("Training", "Learning-rate scheduling", "Reduce the rate when validation loss plateaus."),
    "LR_PATIENCE": ("Training", "Scheduler patience", "Lower values react sooner to flat validation loss."),
    "LR_FACTOR": ("Training", "Scheduler multiplier", "Smaller factors make larger reductions. One leaves the rate unchanged."),
    "CHECKPOINT_BY": ("Training", "Checkpoint criterion", "Choose auc or loss for validation-based epoch selection."),
    "PATH_FAMILIES": ("Dataset", "Unique path families", "More templates expand diversity and generation time."),
    "EXAMPLES_PER_FAMILY": ("Dataset", "Examples per family", "More variants expand the corpus without adding families."),
    "DATASET_SEED": ("Dataset", "Dataset seed", "Changes family assignment and generated samples when you regenerate."),
    "TRAIN_SPLIT": ("Dataset", "Training proportion", "A larger training share leaves fewer families for evaluation."),
    "VALIDATION_SPLIT": ("Dataset", "Validation proportion", "A larger share gives checkpoint selection more evidence."),
    "TEST_SPLIT": ("Dataset", "Test proportion", "A larger share gives final evaluation more evidence."),
    "USE_FEEDBACK": ("Dataset", "Include review feedback", "Adds labeled review paths to training only."),
    "FEEDBACK_REPEAT": ("Dataset", "Feedback repeats", "More repeats give each review label more influence."),
    "AUGMENT_TRAINING_PATHS": ("Dataset", "Path augmentation", "Vary training paths each epoch to test generalization."),
    "AUGMENT_PROBABILITY": ("Dataset", "Augmentation probability", "Higher values introduce more path edits."),
    "PREDICTION_THRESHOLD": ("Classification", "Manual threshold", "Higher values usually flag fewer paths."),
    "AUTO_TUNE_THRESHOLD": ("Classification", "Select threshold on validation", "Use validation F-beta to select a cutoff."),
    "THRESHOLD_F_BETA": ("Classification", "Threshold F-beta weight", "Larger beta values give recall more influence."),
    "BALANCE_CLASSES": ("Classification", "Class weighting", "Weight positive loss by the negative-to-positive ratio."),
    "USE_METADATA_FEATURES": ("Classification", "Metadata features", "Include size, path depth, and file-type group."),
    "CALIBRATE_SCORES": ("Classification", "Calibrate scores", "Fit a temperature using validation scores."),
}
DATASET_FIELDS = ("PATH_FAMILIES", "EXAMPLES_PER_FAMILY", "DATASET_SEED",
                  "TRAIN_SPLIT", "VALIDATION_SPLIT", "TEST_SPLIT")


def defaults():
    values = {key: getattr(config, key) for key in FIELDS}
    values["EARLY_STOPPING_PATIENCE"] = values["EARLY_STOPPING_PATIENCE"] or 0
    return values


def validate(values, dataset=False):
    keys = DATASET_FIELDS if dataset else FIELDS.keys() - DATASET_FIELDS
    unknown = values.keys() - keys
    if unknown:
        raise ValueError("Settings for another action or unknown settings: " + ", ".join(sorted(unknown)))
    baseline = defaults()
    result = {}
    for key in keys:
        value = values.get(key, baseline[key])
        label = FIELDS[key][1]
        kind = type(baseline[key])
        try:
            if kind is bool and not isinstance(value, bool):
                raise ValueError
            parsed = kind(value)
            if kind is int and not isinstance(value, str) and value != parsed:
                raise ValueError
            if kind is float and not math.isfinite(parsed):
                raise ValueError
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f"{label} requires a valid {kind.__name__} value.") from None
        result[key] = parsed

    def limit(key, lower, upper):
        value = result[key]
        if not lower <= value <= upper:
            raise ValueError(f"{FIELDS[key][1]} must be between {lower:g} and {upper:g}.")

    if dataset:
        limit("PATH_FAMILIES", 6, 100000)
        limit("EXAMPLES_PER_FAMILY", 1, 100000)
        limit("DATASET_SEED", 0, 2**32 - 1)
        splits = [result[key] for key in DATASET_FIELDS[-3:]]
        if min(splits) <= 0 or not math.isclose(sum(splits), 1, abs_tol=1e-8):
            raise ValueError("Dataset proportions must be positive and sum to 1.")
        for size in (result["PATH_FAMILIES"] // 2, (result["PATH_FAMILIES"] + 1) // 2):
            train = int(size * splits[0])
            valid = int(size * splits[1])
            if min(train, valid, size - train - valid) < 1:
                raise ValueError("Each split needs at least one family per label. Adjust the proportions or family count.")
    else:
        for key in ("NUM_FILTERS", "EMBEDDING_DIM", "BATCH_SIZE", "EPOCHS", "FEEDBACK_REPEAT",
                    "KERNEL_SIZE", "STRIDE", "MAX_PATH_LENGTH"):
            if result[key] < 1:
                raise ValueError(f"{FIELDS[key][1]} must be at least 1.")
        if result["PADDING"] < 0:
            raise ValueError("Padding must be zero or greater.")
        if result["KERNEL_SIZE"] > result["MAX_PATH_LENGTH"] + 2 * result["PADDING"]:
            raise ValueError("Kernel size cannot exceed maximum path length plus twice the padding.")
        for key in ("DROPOUT_RATE", "AUGMENT_PROBABILITY", "PREDICTION_THRESHOLD"):
            limit(key, 0, 1)
        if result["DROPOUT_RATE"] == 1:
            raise ValueError("Dropout must be less than 1 so training can retain features.")
        limit("RANDOM_SEED", 0, 2**32 - 1)
        if min(result["EARLY_STOPPING_PATIENCE"], result["LR_PATIENCE"], result["WEIGHT_DECAY"]) < 0:
            raise ValueError("Patience and weight decay cannot be negative.")
        if result["LEARNING_RATE"] < 0 or result["THRESHOLD_F_BETA"] <= 0 or not 0 < result["LR_FACTOR"] <= 1:
            raise ValueError("Learning rate must be nonnegative and F-beta positive. The scheduler multiplier must be in (0, 1].")
        if result["CHECKPOINT_BY"] not in ("auc", "loss"):
            raise ValueError("Checkpoint criterion must be auc or loss.")
    return result
