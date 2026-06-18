"""Run ARB with optional real LLM recovery agents and deterministic baselines."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from arb.failures import FailureConfig
from arb.llm_agents import build_llm_recovery_agent
from arb.runner import BenchmarkRunner, save_results
from arb.visualization import generate_figures


async def main_async() -> None:
    parser = argparse.ArgumentParser(description="Run ARB against real LLM recovery agents.")
    parser.add_argument("--llm-models", nargs="+", default=_default_llm_specs())
    parser.add_argument("--baselines", nargs="+", default=["arb-resilient", "arb-single-retry", "arb-naive"])
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--probabilities", nargs="+", type=float, default=[0.0, 0.02, 0.05, 0.1, 0.2])
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--task-limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    if not args.llm_models:
        raise SystemExit(
            "No LLM API keys detected. Set OPENAI_API_KEY and/or ANTHROPIC_API_KEY, "
            "or pass --llm-models provider:model explicitly."
        )

    results = []
    try:
        llm_agents = [
            build_llm_recovery_agent(spec, max_retries=args.max_retries)
            for spec in args.llm_models
        ]
    except Exception as exc:
        raise SystemExit(_provider_error_message(exc)) from exc
    for offset, probability in enumerate(args.probabilities):
        runner = BenchmarkRunner(
            failure_config=FailureConfig.uniform(probability),
            seed=args.seed + offset * 100_000,
        )
        if args.task_limit is not None:
            runner.tasks = runner.tasks[: args.task_limit]
        results.extend(await runner.run(models=args.baselines, trials=args.trials))
        failure_probability = runner._representative_failure_probability()
        for agent in llm_agents:
            for trial in range(args.trials):
                for index, task in enumerate(runner.tasks):
                    environment = runner._build_environment(seed=runner.seed + trial * 10_000 + index)
                    try:
                        result = await agent.run_task(
                            task,
                            environment,
                            trial,
                            failure_probability=failure_probability,
                        )
                    except Exception as exc:
                        raise SystemExit(_provider_error_message(exc)) from exc
                    results.append(result)

    save_results(
        results,
        args.results_dir / "arb_frontier_results.csv",
        args.results_dir / "arb_frontier_results.json",
    )
    generate_figures(results, args.figures_dir)


def _default_llm_specs() -> list[str]:
    specs = []
    if os.environ.get("OPENAI_API_KEY"):
        specs.append(os.environ.get("ARB_OPENAI_MODEL", "openai:gpt-5.5"))
    if os.environ.get("ANTHROPIC_API_KEY"):
        specs.append(os.environ.get("ARB_ANTHROPIC_MODEL", "anthropic:claude-sonnet-4-6"))
    return specs


def _provider_error_message(exc: Exception) -> str:
    text = str(exc)
    if "insufficient_quota" in text:
        return (
            "OpenAI returned `insufficient_quota`: the API key is valid, but the selected "
            "project/account has no available API quota or billing credits. Add API billing/credits "
            "in the OpenAI Platform, then retry. For a cheap smoke test, run with "
            "`--task-limit 3 --probabilities 0.0` first."
        )
    if "Missing credentials" in text or "OPENAI_API_KEY" in text or "ANTHROPIC_API_KEY" in text:
        return (
            "Provider credentials are missing. Export OPENAI_API_KEY and/or ANTHROPIC_API_KEY "
            "in the same terminal session before running the experiment."
        )
    if "rate_limit" in text.lower() or "429" in text:
        return (
            "Provider rate limit hit. Retry later, reduce --task-limit, or run fewer probabilities/trials."
        )
    return f"Provider API call failed: {exc}"


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
