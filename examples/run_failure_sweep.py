"""Run ARB across several failure probabilities and generate sweep figures."""

from __future__ import annotations

import argparse
from pathlib import Path

from arb.failures import FailureConfig
from arb.runner import BenchmarkRunner, save_results
from arb.visualization import generate_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a failure-probability sweep.")
    parser.add_argument("--models", nargs="+", default=["arb-resilient", "arb-single-retry", "arb-naive"])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--probabilities", nargs="+", type=float, default=[0.0, 0.02, 0.05, 0.1, 0.2])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    all_results = []
    for offset, probability in enumerate(args.probabilities):
        runner = BenchmarkRunner(
            failure_config=FailureConfig.uniform(probability),
            seed=args.seed + offset * 100_000,
        )
        all_results.extend(runner.run_sync(models=args.models, trials=args.trials))

    save_results(
        all_results,
        args.results_dir / "arb_failure_sweep.csv",
        args.results_dir / "arb_failure_sweep.json",
    )
    generate_figures(all_results, args.figures_dir)


if __name__ == "__main__":
    main()

