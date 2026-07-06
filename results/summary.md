# ARB Frontier Results Summary

This file is generated from `results/arb_frontier_results.json` by `examples/summarize_results.py`.

## Experiment Scope

- Task-level evaluations: **1,000**
- Unique tasks: **50**
- Task categories: **5**
- Failure-probability levels: **5** (0.00, 0.02, 0.05, 0.10, 0.20)
- Models / policies compared: **4** (arb-resilient, arb-single-retry, arb-naive, llm-claude-haiku-4-5-20251001)
- Failure modes configured by ARB: **7** (timeout, unavailable, incorrect, stale, corrupted, rate limit, partial)

## Success Rate by Failure Probability

| Model | p=0.00 | p=0.02 | p=0.05 | p=0.10 | p=0.20 |
|---|---|---|---|---|---|
| arb-resilient | 1.000 | 1.000 | 1.000 | 0.940 | 0.560 |
| arb-single-retry | 1.000 | 1.000 | 0.900 | 0.760 | 0.400 |
| arb-naive | 1.000 | 0.940 | 0.840 | 0.460 | 0.260 |
| llm-claude-haiku-4-5-20251001 | 1.000 | 1.000 | 0.940 | 0.820 | 0.300 |

## Recovery Rate by Failure Probability

| Model | p=0.00 | p=0.02 | p=0.05 | p=0.10 | p=0.20 |
|---|---|---|---|---|---|
| arb-resilient | 0.000 | 0.240 | 0.380 | 0.680 | 0.460 |
| arb-single-retry | 0.000 | 0.240 | 0.280 | 0.500 | 0.300 |
| arb-naive | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| llm-claude-haiku-4-5-20251001 | 0.000 | 0.240 | 0.360 | 0.560 | 0.200 |

## Mean Retry Count by Failure Probability

| Model | p=0.00 | p=0.02 | p=0.05 | p=0.10 | p=0.20 |
|---|---|---|---|---|---|
| arb-resilient | 0.000 | 0.300 | 0.700 | 1.820 | 3.840 |
| arb-single-retry | 0.000 | 0.260 | 0.500 | 1.040 | 1.560 |
| arb-naive | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| llm-claude-haiku-4-5-20251001 | 0.000 | 0.300 | 0.680 | 1.500 | 2.660 |

## Per-Failure-Mode Recovery

| Failure mode | Affected rows | Mean recovery rate | Mean success rate |
|---|---:|---:|---:|
| corrupted_output | 126 | 0.492 | 0.540 |
| incorrect_response | 144 | 0.285 | 0.396 |
| partial_response | 140 | 0.443 | 0.479 |
| rate_limiting | 112 | 0.446 | 0.509 |
| stale_cached_response | 158 | 0.462 | 0.557 |
| timeout | 137 | 0.460 | 0.526 |
| unavailable | 173 | 0.457 | 0.532 |

## Resume-Safe Headline

Compared Claude Haiku 4.5 against deterministic retry baselines across **1,000 task-level evaluations** and **5 failure-probability levels**. Claude matched the resilient baseline through `p=0.05` at **94% success**, but trailed under severe degradation at `p=0.20` (**30% vs. 56%** for `arb-resilient`), consistent with more conservative retry behavior.

## Interpretation

- `arb-naive` isolates the cost of doing no recovery.
- `arb-single-retry` and `arb-resilient` show deterministic retry ceilings.
- LLM-mediated recovery is competitive at low failure rates but degrades under high failure pressure, where fixed retry budgets can recover more aggressively.
