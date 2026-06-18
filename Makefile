PYTHON ?= python3

.PHONY: setup test lint benchmark figures clean

setup:
	$(PYTHON) -m venv .venv
	. .venv/bin/activate && pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check arb tests

benchmark:
	$(PYTHON) -m arb.cli --models arb-resilient arb-naive --trials 3 --failure-probability 0.05

figures: benchmark

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info results/*.csv results/*.json figures/*.png
