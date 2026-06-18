"""Agent Reliability Benchmark (ARB).

ARB is a lightweight research benchmark for measuring how agentic systems
recover from unreliable tools during multi-step tasks.
"""

from arb.runner import BenchmarkRunner
from arb.tasks import generate_synthetic_tasks

__all__ = ["BenchmarkRunner", "generate_synthetic_tasks"]

