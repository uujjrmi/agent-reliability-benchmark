"""Command-line interface for running ARB experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from arb.failures import FailureConfig
from arb.metrics import aggregate_by_model
from arb.runner import BenchmarkRunner, save_results
from arb.visualization import generate_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Agent Reliability Benchmark.")
    parser.add_argument("--models", nargs="+", default=["arb-resilient", "arb-naive"])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--failure-probability", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    runner = BenchmarkRunner(
        failure_config=FailureConfig.uniform(args.failure_probability),
        seed=args.seed,
    )
    results = runner.run_sync(models=args.models, trials=args.trials)
    save_results(results, args.results_dir / "arb_results.csv", args.results_dir / "arb_results.json")
    generate_figures(results, args.figures_dir)
    print(aggregate_by_model(results))


if __name__ == "__main__":
    main()

