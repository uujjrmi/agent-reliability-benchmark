# Agent Reliability Benchmark (ARB)

Agent Reliability Benchmark (ARB) is an open-source research-engineering framework for evaluating how well LLM-style agents recover from infrastructure and tool failures during multi-step tasks.

ARB focuses on rigorous measurement of agent reliability, evaluation infrastructure, robustness under failure, and empirical ML systems behavior. It is designed for ML systems researchers, AI infrastructure engineers, RL researchers, and AI safety researchers who want controlled experiments over imperfect tool environments.

## Motivation

Modern agents increasingly depend on external tools: calculators, search APIs, databases, file retrieval systems, code interpreters, and orchestration services. Real deployments rarely provide perfect tool calls. Responses can be delayed, stale, malformed, incomplete, rate limited, or simply wrong.

ARB provides a small but extensible testbed for measuring how agent policies behave when these failures occur during multi-step work.

## Research Question

How robust are LLM agents when operating in imperfect real-world environments where tools return incorrect, delayed, stale, or malformed responses?

## Methodology

ARB models an agent as an asynchronous policy operating in a lightweight environment with four tools:

- Calculator tool
- Search tool
- Database tool
- File retrieval tool

Each benchmark task defines a prompt, expected intermediate tool outputs, and a final answer. This structure makes recovery behavior measurable: if a tool response is corrupted, stale, partial, unavailable, or semantically incorrect, the agent can either detect the issue and recover through retry behavior or proceed with a bad intermediate result.

The included deterministic agents provide baseline recovery policies:

- `arb-naive`: no intermediate validation and no retries.
- `arb-single-retry`: validates intermediate results and retries once.
- `arb-resilient`: validates intermediate results and retries up to three times.

ARB also includes optional real LLM recovery adapters:

- `openai:<model>`: uses the OpenAI Responses API to judge whether a tool response should be retried.
- `anthropic:<model>`: uses Anthropic's Messages API to judge whether a tool response should be retried.

These adapters evaluate model-mediated recovery over ARB's controlled tool-plan benchmark. They are intended to measure how frontier models respond to observed infrastructure/tool failures, while keeping the task distribution and injected failures reproducible.

## Experimental Design

The default task suite contains 50 synthetic tasks across five categories:

- Multi-hop reasoning
- Information retrieval
- Numerical reasoning
- Planning
- Tool orchestration

Experiments can run repeated trials across multiple model names and failure probabilities. Results are saved at the task-trial level to CSV and JSON for downstream analysis.

Run a baseline experiment:

```bash
make setup
. .venv/bin/activate
python -m arb.cli --models arb-resilient arb-single-retry arb-naive --trials 5 --failure-probability 0.05
```

Run a failure-probability sweep:

```bash
python examples/run_failure_sweep.py --trials 3 --probabilities 0.0 0.02 0.05 0.1 0.2
```

Run a frontier-model recovery experiment:

```bash
pip install -e ".[dev,llm]"
export OPENAI_API_KEY=...
export ANTHROPIC_API_KEY=...
python examples/run_frontier_experiment.py \
  --llm-models openai:gpt-5.5 anthropic:claude-sonnet-4-6 \
  --trials 1 \
  --probabilities 0.0 0.02 0.05 0.1 0.2
```

You can override defaults with `ARB_OPENAI_MODEL` and `ARB_ANTHROPIC_MODEL`.

For a low-cost smoke test before a full sweep:

```bash
python examples/run_frontier_experiment.py \
  --llm-models openai:gpt-5.5 \
  --trials 1 \
  --probabilities 0.0 \
  --task-limit 3
```

## Failure Taxonomy

ARB supports configurable failure probabilities for:

- Timeout failures
- Tool unavailability
- Incorrect responses
- Stale cached responses
- Corrupted outputs
- Rate limiting
- Partial responses

Uniform failure injection is available from the CLI with `--failure-probability`. Programmatic users can configure each failure mode independently with `FailureConfig`.

## Metrics

ARB reports:

- Task success rate
- Recovery rate
- Retry count
- Tool call count
- Latency
- Failure detection rate
- Cost estimates

Cost estimates are simple benchmark accounting signals based on tool-call volume and prompt length. They are not vendor billing estimates.

## Results

This repository does not include fabricated experimental claims. To generate deterministic baseline results, run:

```bash
python -m arb.cli --models arb-resilient arb-single-retry arb-naive --trials 5 --failure-probability 0.05
```

The command writes:

- `results/arb_results.csv`
- `results/arb_results.json`
- `figures/success_vs_failure_probability.png`
- `figures/recovery_by_failure_type.png`
- `figures/latency_distribution.png`
- `figures/tool_reliability_analysis.png`

The JSON file includes aggregate statistics computed from the generated trials.

For real LLM results, run `examples/run_frontier_experiment.py` with valid provider API keys. The script writes:

- `results/arb_frontier_results.csv`
- `results/arb_frontier_results.json`

After running that script, report only the aggregate values from the generated JSON file and the corresponding figures.

## Visualization

ARB uses matplotlib only. The visualization module produces publication-style figures for success rates, recovery behavior, latency distributions, and tool-call reliability analysis.

## Software Quality

The project includes:

- Python 3.11 package structure
- Async execution path
- Type hints throughout the core package
- pytest suite
- Ruff linting
- GitHub Actions CI
- Makefile targets for setup, linting, testing, and benchmarking
- Reproducible setup instructions

## Development

```bash
make setup
. .venv/bin/activate
make lint
make test
make benchmark
```

## Limitations

ARB is intentionally lightweight. The current task suite is synthetic and the environment uses in-memory tools rather than production APIs. The real LLM adapters measure model-mediated recovery decisions over a controlled tool-plan benchmark; they do not yet evaluate fully open-ended planning or arbitrary tool discovery.

## Future Work

Useful extensions include:

- Tool-calling traces from deployed agent systems
- More realistic task distributions from software engineering, data analysis, and operations workflows
- RL-style recovery policies trained against configurable failure curricula
- Richer failure observability models where intermediate ground truth is unavailable
- Statistical reporting across failure-probability sweeps

## License

MIT
