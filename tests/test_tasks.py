from arb.tasks import generate_synthetic_tasks


def test_generates_at_least_50_tasks() -> None:
    tasks = generate_synthetic_tasks()
    assert len(tasks) >= 50
    assert {task.category for task in tasks} == {
        "multi_hop_reasoning",
        "information_retrieval",
        "numerical_reasoning",
        "planning",
        "tool_orchestration",
    }

