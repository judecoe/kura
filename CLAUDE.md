# Kura

An LLM gateway with a semantic cache, plus a tool (`kura tune`) that picks a similarity threshold from labeled data. Full design: @docs/design.md. Current status: @docs/progress.md. Past decisions: @docs/decisions.md.

## Stack

Python, FastAPI, Redis (exact-match cache), FAISS (semantic index, flat inner-product with ID map, one index per namespace), one local embedding model, Docker Compose.

## Commands

Not set yet. Fill this in once tooling is chosen in week 1 (install, run, test, lint, type check, benchmarks).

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
