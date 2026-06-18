"""Deterministic synthetic corpora used by the benchmark tasks."""

from __future__ import annotations


def build_corpus() -> tuple[dict[str, str], dict[str, dict[str, object]], dict[str, str]]:
    """Return search documents, database records, and file contents."""

    documents = {
        f"paper_{idx}_claim": f"Paper {idx} reports reliability score {60 + idx} for system_{idx % 10}."
        for idx in range(1, 61)
    }
    documents.update(
        {
            f"city_{idx}_population": f"city_{idx} population is {100_000 + idx * 1_337}."
            for idx in range(1, 61)
        }
    )
    records = {
        f"system_{idx}": {
            "baseline": 50 + idx,
            "patched": 65 + idx,
            "owner": f"team_{idx % 5}",
        }
        for idx in range(10)
    }
    records.update(
        {
            f"route_{idx}": {
                "distance_km": 10 + idx,
                "risk": round(0.01 * (idx % 7), 3),
                "priority": idx % 4,
            }
            for idx in range(1, 61)
        }
    )
    files = {
        f"/plans/plan_{idx}.txt": f"plan_{idx}: collect, verify, compute; multiplier={idx % 5 + 2}"
        for idx in range(1, 61)
    }
    files.update(
        {
            f"/reports/report_{idx}.txt": f"report_{idx}: observed retries={idx % 6}; calls={idx % 4 + 3}"
            for idx in range(1, 61)
        }
    )
    return documents, records, files

