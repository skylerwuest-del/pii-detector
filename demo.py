"""End-to-end synthetic-only checkpoint. Never discovers or scans real drives."""
import config
from generate_data import generate_demo
from inference import scan, print_inspections, Predictor


def prepare_default_model():
    """Fresh checkout: generate the dataset, train the final model (config.py defaults) and activate it.

    Runs only when no model is active, so it never replaces a checkpoint you activated yourself.
    """
    import experiments
    from generate_data import generate
    print("No active model yet: generating the synthetic dataset and training the final model "
          "(config.py defaults, about 15 seconds)...", flush=True)
    if not (config.DATA_DIRECTORY / "dataset.json").is_file():
        generate(include_demo=False)
    run = experiments.record_training({}, "Final model (config.py defaults)", {})
    run = experiments.evaluate(run["id"])
    experiments.activate(run["id"])
    test = next(iter(run["evaluations"].values()))
    print(f"Activated it. Held-out test: precision {test['precision']:.3f}, recall {test['recall']:.3f}, "
          f"F1 {test['f1']:.3f}, ROC AUC {test['auc']:.3f}.", flush=True)


def main():
    if not (config.OUTPUT_DIRECTORY / "model.pt").is_file():
        prepare_default_model()
    generate_demo()
    predictor = Predictor()
    print("\nMODE 1: synthetic controlled scan")
    print_inspections(scan([config.TEST_DIRECTORY], predictor=predictor), approved=True)
    print("\nMODE 2: synthetic simulation of full metadata pipeline (no drive discovery)")
    candidates = scan([config.TEST_DIRECTORY], full=True, predictor=predictor)
    print("Demo explicitly approves synthetic content inspection.")
    print_inspections(candidates, approved=True)
    from report import write_html_report
    print("\nHTML report:", write_html_report(full=True))


if __name__ == "__main__":
    main()
