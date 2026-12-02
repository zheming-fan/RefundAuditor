import argparse
import sys
from pathlib import Path

from main_experiment import SCENARIOS
from refund_auditor.compute_accuracy import main as evaluate


def main(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate each FraudBench input setting separately with category macro metrics.')
    parser.add_argument("--runs", required=True, help="main_experiment.py output root")
    parser.add_argument("--scenario", choices=["all", *SCENARIOS], default="all")
    args = parser.parse_args(argv)
    scenarios = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    exit_code = 0
    for scenario in scenarios:
        directory = Path(args.runs) / scenario
        try:
            result = evaluate([str(directory), "--average", "macro_category",
                               "--json", str(directory / "metrics.json"),
                               "--csv", str(directory / "metrics.csv")])
        except Exception as exc:
            print(f"[error] {scenario}: {exc}", file=sys.stderr)
            result = 3
        exit_code = exit_code or result
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
