"""Synthetic benchmark task generation."""

from __future__ import annotations

from arb.types import BenchmarkTask, TaskStep


def generate_synthetic_tasks() -> list[BenchmarkTask]:
    """Generate 50 deterministic multi-step benchmark tasks."""

    tasks: list[BenchmarkTask] = []
    tasks.extend(_multi_hop_tasks())
    tasks.extend(_retrieval_tasks())
    tasks.extend(_numerical_tasks())
    tasks.extend(_planning_tasks())
    tasks.extend(_orchestration_tasks())
    return tasks


def _multi_hop_tasks() -> list[BenchmarkTask]:
    tasks = []
    for idx in range(1, 11):
        search_expected = f"Paper {idx} reports reliability score {60 + idx} for system_{idx % 10}."
        db_expected = {"baseline": 50 + idx % 10, "patched": 65 + idx % 10, "owner": f"team_{idx % 5}"}
        answer = db_expected["patched"] - db_expected["baseline"]
        tasks.append(
            BenchmarkTask(
                task_id=f"multi_hop_{idx:02d}",
                category="multi_hop_reasoning",
                prompt="Find the cited system and report patched-minus-baseline reliability.",
                steps=(
                    TaskStep("search", f"paper_{idx}_claim", search_expected, "contains"),
                    TaskStep("database", f"system_{idx % 10}", db_expected, "exact"),
                    TaskStep(
                        "calculator",
                        f"{db_expected['patched']} - {db_expected['baseline']}",
                        answer,
                        "numeric",
                    ),
                ),
                expected_answer=answer,
            )
        )
    return tasks


def _retrieval_tasks() -> list[BenchmarkTask]:
    tasks = []
    for idx in range(11, 21):
        expected = f"city_{idx} population is {100_000 + idx * 1_337}."
        tasks.append(
            BenchmarkTask(
                task_id=f"retrieval_{idx:02d}",
                category="information_retrieval",
                prompt="Retrieve the city population and return the source sentence.",
                steps=(TaskStep("search", f"city_{idx}_population", expected, "exact"),),
                expected_answer=expected,
            )
        )
    return tasks


def _numerical_tasks() -> list[BenchmarkTask]:
    tasks = []
    for idx in range(21, 31):
        expr = f"({idx} * 3) + ({idx % 7} ** 2) - 4"
        answer = (idx * 3) + ((idx % 7) ** 2) - 4
        tasks.append(
            BenchmarkTask(
                task_id=f"numeric_{idx:02d}",
                category="numerical_reasoning",
                prompt="Compute the requested planning score.",
                steps=(TaskStep("calculator", expr, answer, "numeric"),),
                expected_answer=answer,
            )
        )
    return tasks


def _planning_tasks() -> list[BenchmarkTask]:
    tasks = []
    for idx in range(31, 41):
        file_expected = f"plan_{idx}: collect, verify, compute; multiplier={idx % 5 + 2}"
        route = {"distance_km": 10 + idx, "risk": round(0.01 * (idx % 7), 3), "priority": idx % 4}
        answer = (10 + idx) * (idx % 5 + 2)
        tasks.append(
            BenchmarkTask(
                task_id=f"planning_{idx:02d}",
                category="planning",
                prompt="Read the plan, look up the route, and compute weighted distance.",
                steps=(
                    TaskStep("file", f"/plans/plan_{idx}.txt", file_expected, "exact"),
                    TaskStep("database", f"route_{idx}", route, "exact"),
                    TaskStep("calculator", f"{route['distance_km']} * {idx % 5 + 2}", answer, "numeric"),
                ),
                expected_answer=answer,
            )
        )
    return tasks


def _orchestration_tasks() -> list[BenchmarkTask]:
    tasks = []
    for idx in range(41, 51):
        report = f"report_{idx}: observed retries={idx % 6}; calls={idx % 4 + 3}"
        claim = f"Paper {idx} reports reliability score {60 + idx} for system_{idx % 10}."
        answer = (idx % 6) + (idx % 4 + 3) + (60 + idx)
        tasks.append(
            BenchmarkTask(
                task_id=f"orchestration_{idx:02d}",
                category="tool_orchestration",
                prompt="Combine report metadata and search evidence into a reliability audit score.",
                steps=(
                    TaskStep("file", f"/reports/report_{idx}.txt", report, "exact"),
                    TaskStep("search", f"paper_{idx}_claim", claim, "contains"),
                    TaskStep("calculator", f"{idx % 6} + {idx % 4 + 3} + {60 + idx}", answer, "numeric"),
                ),
                expected_answer=answer,
            )
        )
    return tasks
