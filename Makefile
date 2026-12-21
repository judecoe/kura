.PHONY: install lint format typecheck test check redis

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
