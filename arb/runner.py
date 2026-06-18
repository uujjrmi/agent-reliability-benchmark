"""Async experiment runner for ARB."""

from __future__ import annotations

import asyncio
import csv
import json
from dataclasses import asdict
from pathlib import Path

from arb.agent import build_agent
from arb.data import build_corpus
from arb.environment import AgentEnvironment
from arb.failures import FailureConfig
from arb.metrics import aggregate_by_model
from arb.tasks import generate_synthetic_tasks
from arb.tools import CalculatorTool, DatabaseTool, FileRetrievalTool, SearchTool
from arb.types import BenchmarkTask, TaskResult


class BenchmarkRunner:
    """Run repeated benchmark trials across one or more agent policies."""

    def __init__(
        self,
        tasks: list[BenchmarkTask] | None = None,
        failure_config: FailureConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.tasks = tasks or generate_synthetic_tasks()
        self.failure_config = failure_config or FailureConfig()
        self.seed = seed

    async def run(self, models: list[str], trials: int = 1) -> list[TaskResult]:
        """Run all tasks for each model and trial."""

        results: list[TaskResult] = []
        failure_probability = self._representative_failure_probability()
        for model in models:
            agent = build_agent(model)
            for trial in range(trials):
                for index, task in enumerate(self.tasks):
                    environment = self._build_environment(seed=self.seed + trial * 10_000 + index)
                    results.append(
                        await agent.run_task(
                            task,
                            environment,
                            trial,
                            failure_probability=failure_probability,
                        )
                    )
        return results

    def run_sync(self, models: list[str], trials: int = 1) -> list[TaskResult]:
        """Synchronous wrapper for command-line use."""

        return asyncio.run(self.run(models=models, trials=trials))

    def _build_environment(self, seed: int) -> AgentEnvironment:
        documents, records, files = build_corpus()
        return AgentEnvironment(
            tools=[
                CalculatorTool(),
                SearchTool(documents),
                DatabaseTool(records),
                FileRetrievalTool(files),
            ],
            failure_config=self.failure_config,
            seed=seed,
        )

    def _representative_failure_probability(self) -> float:
        if not self.failure_config.probabilities:
            return 0.0
        return max(self.failure_config.probabilities.values())


def save_results(results: list[TaskResult], csv_path: Path, json_path: Path) -> None:
    """Persist trial-level results as CSV and JSON."""

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(result) for result in results]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump({"results": rows, "aggregates": aggregate_by_model(results)}, handle, indent=2)
