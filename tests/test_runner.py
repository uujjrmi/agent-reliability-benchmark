from pathlib import Path

from arb.failures import FailureConfig
from arb.runner import BenchmarkRunner, save_results
from arb.tasks import generate_synthetic_tasks


def test_runner_produces_results(tmp_path: Path) -> None:
    runner = BenchmarkRunner(tasks=generate_synthetic_tasks()[:3], failure_config=FailureConfig.uniform(0.0))
    results = runner.run_sync(["arb-resilient"], trials=2)
    assert len(results) == 6
    assert all(result.success for result in results)

    csv_path = tmp_path / "results.csv"
    json_path = tmp_path / "results.json"
    save_results(results, csv_path, json_path)
    assert csv_path.exists()
    assert json_path.exists()

