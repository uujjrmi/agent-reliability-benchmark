#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
  echo "ANTHROPIC_API_KEY must be set to reproduce the committed Claude experiment." >&2
  exit 1
fi

python examples/run_frontier_experiment.py \
  --llm-models anthropic:claude-haiku-4-5-20251001 \
  --trials 1 \
  --probabilities 0.0 0.02 0.05 0.1 0.2

python examples/summarize_results.py \
  results/arb_frontier_results.json \
  --output results/summary.md

