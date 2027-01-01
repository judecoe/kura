.PHONY: install lint format typecheck test check redis smoke

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy

# Tests use the real Redis from compose.yaml and fail if it isn't running.
redis:
	docker compose up -d --wait redis

test:
	uv run pytest

check: lint typecheck test

# Builds the image and checks the whole Compose stack. Not part of check: it is slow.
smoke:
	uv run python scripts/smoke_compose.py
