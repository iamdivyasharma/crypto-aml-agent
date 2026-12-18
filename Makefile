.PHONY: install test lint smoke run api

install:
	uv sync --all-extras

lint:
	uv run ruff check .

test:
	uv run pytest -q

# Synthetic data: checks the whole pipeline runs. Numbers are meaningless.
smoke:
	uv run python scripts/run_pipeline.py --raw-dir none --reports reports/synthetic --n-investigate 20

# Real Elliptic data in data/raw/ (see README).
run:
	uv run python scripts/run_pipeline.py --raw-dir data/raw

api:
	uv run uvicorn cryptoaml.api:app --app-dir src --reload
