# Kura

An LLM gateway with a semantic cache, plus a tool (`kura tune`) that picks a similarity threshold from labeled data. Full design: @docs/design.md. Current status: @docs/progress.md. Past decisions: @docs/decisions.md.

## Stack

Python, FastAPI, Redis (exact-match cache), FAISS (semantic index, flat inner-product with ID map, one index per namespace), one local embedding model, Docker Compose.

## Commands

Tooling: uv (deps, Python 3.13), ruff (lint + format), mypy --strict, pytest.

- Install: `make install` (`uv sync`)
- Full check (run before every commit): `make check` (lint + type check + tests)
- Start Redis (tests need it; requires Docker): `make redis`
- Test: `make test` (`uv run pytest`); one file: `uv run pytest tests/unit/test_boundary.py`
- Lint: `make lint`; auto-fix and format: `make format`
- Type check: `make typecheck` (`uv run mypy`)
- Run the whole stack in Docker, with a fake model: `docker compose up --build`
- Check the Docker stack end to end (run after changing the Dockerfile, `compose.yaml` or dependencies): `make smoke`
- Run the gateway: `uv run uvicorn kura.api.app:create_app --factory` (see `src/kura/config.py` for `KURA_*` env vars)
- Inspect QQP: `uv run python scripts/inspect_qqp.py`
- Baseline overhead benchmark: `uv run python bench/overhead.py` (raw results go to `bench/results/`)
- Overhead with the semantic cache (the budget's setup): `uv run python bench/overhead.py --semantic --redis-url redis://127.0.0.1:6379/0`
- The same with a full index (add `--levels 16` for the budget's level only): add `--fill-index`
- The same with the stack in Docker Compose: replace `--redis-url ...` with `--compose`
- Pool overhead runs into one p95 (same machine, commit and settings only): `uv run python bench/pool.py <run directories>`
- Index cost at capacity (removal, eviction): `uv run python bench/index.py`
- Generate the workload streams: `uv run python scripts/make_workload.py` (needs the QQP zip; writes to `data/workloads/`)
- Replay the workload streams with and without the exact cache: `uv run python bench/replay.py` (needs Redis and the QQP zip)
- Tune the threshold on QQP: `uv run kura tune --qqp data/qqp/QQP-clean.zip` (about 8 min the first time, then scores are cached in `data/tune-cache/`; exits 1 if no threshold is verified). On your own pairs: `--pairs file.jsonl`
- Embedding latency benchmark: `uv run python bench/embedding.py` (needs the QQP zip in `data/qqp/`)

## Hard rules

- Correctness and overhead targets in docs/design.md are fixed before benchmarking. Never loosen a target, threshold, or test to make results look better. If a target is missed, report it.
- Cache failures never fail a request. Any error or timeout in Redis, embedding, or FAISS falls through to the backend and is logged.
- Only stateless, single-turn, temperature-0 requests are cacheable. Everything else bypasses the cache. Semantic lookups never cross namespaces.
- The semantic index has a fixed capacity. Nothing grows unbounded.
- Index writes and removals go through the single writer. Searches never block the event loop.
- Every change ships with tests. Don't mark a step done until the full test suite passes.
- Benchmarks and data splits use fixed seeds. Keep raw results.
- Local-model runs are reported as resource use, never as dollar savings.
- Stay inside the current stage in docs/design.md. Anything out of scope or new goes to me as a proposal, not into the code.
- Ask before adding a dependency.

## Working style

- Plan before multi-file changes and wait for my approval.
- Keep steps small: one logical change, passing tests, one commit.
- For any non-obvious design choice, explain the reasoning and the alternative you rejected. I need to be able to defend every line in an interview.
- At the end of each session, update docs/progress.md, and add any decision we made to docs/decisions.md.
- Prefer simple, readable code over clever code. Type hints on all public functions.
