"""End-to-end synthetic-only checkpoint. Never discovers or scans real drives."""
import config
from generate_data import generate_demo
from inference import scan, print_inspections, Predictor


def main():
    if not (config.OUTPUT_DIRECTORY / "model.pt").is_file():
        raise SystemExit("Activate a saved checkpoint before running the demo. See Models → History.")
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
