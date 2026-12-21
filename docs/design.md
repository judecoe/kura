# Design Doc: Kura

**Author:** Jude Gilligan · **Status:** Draft v4 (renamed from CacheBench; decisions locked for winter break) · **Last updated:** December 12, 2026

## Goal

Build a production-style LLM gateway with a semantic cache that is safe to run in production, plus the tooling to choose and justify its similarity threshold.

## Problem

Teams calling LLM APIs pay for, and wait on, many requests that are paraphrases of ones already answered. A semantic cache can reuse those answers, but a threshold set too loosely silently serves wrong answers, and a cache that adds latency or fails badly makes the service worse. Shipping one safely requires solving both the systems problems and the threshold problem.

## Requirements

**Functional**

- OpenAI-compatible chat completions endpoint
- Exact-match and semantic caching, with clear rules for which requests are cacheable
- Two interchangeable model backends (one local, one paid API)
- A threshold tuning tool that recommends a threshold from labeled data

**Non-functional (targets fixed before benchmarking; never loosened after seeing results)**

- Correctness: at the shipped threshold, the upper bound of the 95% confidence interval on the held-out false-hit rate is at most 5% (confirmed December 20, 2026)
- Overhead: p95 gateway overhead on a cache miss is at most 30 ms at 16 concurrent requests on the dev machine (confirmed December 20, 2026; measurement setup in docs/decisions.md)
- Availability: cache failures never fail a request (fail open)
- Memory: the semantic index has a fixed capacity and never grows unbounded

## What we need to know before shipping

1. Which threshold meets the correctness target, and what hit rate and savings remain at it?
2. How much latency does the gateway add on hits and misses, and how does that change under load?
3. Which kinds of requests produce false hits (negation, opposite intent, version or number changes)?
4. Does semantic caching save enough over exact-match caching to justify its overhead under realistic repetition?

A "no" on question 4 is an acceptable outcome, and the write-up reports it honestly.

## Scope

| Stage | When         | In scope                                                                                                                                                                                                                                                                                    |
| ----- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| v1    | Winter break | Gateway endpoint; two backends; request boundary rules; exact-match cache; semantic cache with bounded memory, eviction, and TTL; request coalescing; fail-open behavior; threshold tuning tool; latency and load benchmarks; adversarial regression tests; structured logs; Docker Compose |
| v1.5  | January      | Streaming responses with caching; reliability features (upstream timeouts, HTTP 429 and 5xx handling, retries with backoff, circuit breaker); Prometheus metrics; automated answer grader validated against human labels                                                                    |
| v2    | Spring 2027  | Simple two-model routing evaluated against fixed baselines; metrics dashboard; optional shared cache state across gateway instances                                                                                                                                                         |

**Out of scope:** request batching, adaptive or learned routing, multi-tenant auth, Kubernetes, distributed vector databases.

**v1 cut line.** If v1 is behind at the end of week 2, shrink in this order: the load ladder drops to two concurrency levels, then the workload generator drops to one repetition level. The tuning tool, adversarial tests, fail-open tests, and hand-checked sample are never cut, since they are what make the results credible.

## Request and cache boundary

- **Cacheable (v1):** stateless, single-turn requests with temperature 0. Requests with conversation history, tool calls, or nonzero temperature bypass the cache.
- **Namespace:** model and version, a hash of the system prompt, generation settings, and response format. Semantic lookups only compare within a namespace.
- **Expiration:** every entry has a configurable TTL.

## Architecture

**Request lifecycle:** boundary check (cacheable or bypass) → exact-match lookup (Redis) → coalescing check → semantic lookup (embed, nearest-neighbor search within namespace, threshold comparison) → on a miss, call the backend → write to both caches → return.

**Components:** FastAPI gateway; Redis exact-match cache; in-process FAISS semantic index (one index per namespace); one small local embedding model; backend abstraction over a local model and a paid API; a shared cache interface (get, put, invalidate) implemented separately by each cache.

Every request logs its outcome (bypass, exact hit, semantic hit, coalesced, or miss), similarity score, per-stage latency, and token usage.

## Key engineering problems

**Request coalescing.** When several identical requests miss at the same moment, only one goes to the backend; the rest wait for its result. v1 coalesces on the exact key only. If the leading request fails, waiters fall through to their own backend calls rather than all failing. Coalescing near-identical in-flight requests is harder (it would need a semantic check on requests that have no answer yet) and is a non-goal for v1.

**Bounded memory and eviction.** Each namespace's index has a fixed capacity, and when it is full the least recently used entry is evicted. v1 uses a flat inner-product index wrapped in an ID map, which supports removal by ID, so expired and evicted entries are removed directly. Removal cost grows with index size; it is benchmarked at full capacity. Periodic rebuilds are needed only if v2 moves to an approximate index (such as HNSW) that doesn't support removal.

**Concurrent writes.** FAISS isn't safe for concurrent writes, so index writes and removals go through a single writer, and searches run off the event loop so they don't block the server. Before inserting, the writer checks for an existing near-duplicate in the same namespace; if one exists, the first entry wins and the new one is skipped.

**Failure handling.** If Redis, the embedding model, or FAISS errors out or exceeds a time limit, the request skips caching, goes straight to the backend, and the failure is logged. Fault-injection tests verify this.

**Streaming (v1.5).** A streamed response is cached only after it completes successfully. A stream that fails partway is never cached, and a stream can't be retried once bytes have reached the client.

## Threshold tuning tool

A command, `kura tune`, that takes labeled query pairs and a correctness target. It splits the data with a fixed seed into a tuning set and a held-out set, sweeps thresholds on the tuning set, picks the loosest threshold that meets the target, verifies it on the held-out set, and outputs the threshold with its false-hit rate, confidence interval, and expected hit rate as gateway config.

It is demonstrated on Quora Question Pairs (QQP), a public dataset of question pairs labeled as duplicates or not. Any team could run it on its own labeled traffic.

## Evaluation

**Data**

- **QQP:** input to the tuning tool and source for generated workloads. Duplicate labels are a proxy for "the cached answer is acceptable."
- **Hand-checked sample:** about 100 QQP pairs sampled across similarity scores, judged by whether an answer to one question acceptably answers the other. This measures how far the proxy diverges from answer acceptability. Confirm QQP's license before publishing.
- **Adversarial regression tests:** a few dozen hand-built near-miss pairs (negation, enable versus disable, version or number changes, swapped comparisons). These live in the test suite and must not hit the cache at the shipped threshold.
- **Workloads:** generated query streams with fixed seeds: exact repeats, paraphrases, and low, medium, and high repetition with a skewed (Zipf) popularity distribution.

**Metrics**

| Metric                                                                                                                          | What it shows                                                                      |
| ------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| False-hit rate (wrong hits ÷ all semantic hits, with confidence interval) and incorrect-served rate (wrong hits ÷ all requests) | Correctness, always reported next to hit rate                                      |
| Hit rate (exact and semantic)                                                                                                   | Coverage                                                                           |
| API cost per 1,000 requests (actual tokens × documented pricing)                                                                | Real savings, paid API only; local backend reported as resource use, never dollars |
| p50 and p95 latency: exact hit, semantic hit, miss, direct backend, gateway overhead alone                                      | Where time goes                                                                    |
| Throughput and overhead at increasing concurrency                                                                               | Cost of the gateway itself                                                         |

**Baselines:** no cache, and exact-match cache only.

## Testing

Unit tests for boundary rules, namespacing, eviction, TTL, and coalescing; integration tests through the full request lifecycle; adversarial regression tests; fault-injection tests for fail-open behavior; load tests with a fixed concurrency ladder.

## Risks

| Risk                                                 | Mitigation                                                                                                  |
| ---------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Scope creep during winter break                      | Stage table and cut line are fixed; anything new moves to v1.5 or v2                                        |
| FAISS removal or concurrency is harder than expected | Single writer; if removal is too slow at capacity, fall back to periodic rebuilds and document the tradeoff |
| Correctness target leaves almost no hit rate         | Report it; that is a valid answer to question 1, not a reason to loosen the target                          |
| Small hand-checked sample gives wide intervals       | Report the intervals; don't claim more than the data supports                                               |
| API cost during benchmarks                           | Local model for most runs; paid API only for final runs                                                     |
| Semantic caching saves little over exact-match       | Report it; the system and tooling are still the deliverable                                                 |

## Deliverables

Public GitHub repo that runs with one Docker Compose command; the tuning tool; benchmark scripts with fixed seeds and raw results; architecture diagram; a short engineering write-up covering design decisions, tradeoffs, results, and limitations; one resume bullet based only on measured results.

## Milestones

- **Winter break, week 1:** Lock the open decisions below; inspect QQP; finish adversarial pairs; API skeleton, boundary rules, backend abstraction, cache interface, and tests; first baseline latency measurement to confirm the overhead budget.
- **Winter break, week 2:** Both caches end to end; coalescing; bounded index with eviction and TTL; fail-open behavior with fault-injection tests. Check against the cut line at the end of the week.
- **Winter break, week 3:** Tuning tool; hand-checked sample; workload generator.
- **Winter break, week 4:** Latency and load benchmarks; draft write-up.
- **January:** v1.5 features; publish the repo and write-up before spring semester starts.

## Decisions made

- FAISS for the semantic index in v1: flat inner-product index with ID map, one per namespace, normalized embeddings (cosine similarity).
- Removal by ID for expired and evicted entries; periodic rebuild only as a fallback.
- One embedding model; add a second only if it would change the threshold recommendation.
- Coalescing on exact keys only in v1.
- Local inference reported as resource use, never dollar savings.
- Automated grader deferred to v1.5.

## Week 1 questions (closed)

All week 1 questions were closed on December 20, 2026. Reasoning is in docs/decisions.md.

1. Embedding model: all-MiniLM-L6-v2. The first choice, bge-small-en-v1.5, missed the overhead budget in the step 2 benchmark.
2. Correctness target and overhead budget: confirmed as proposed.
3. Paid API for final runs: Gemini 2.5 Flash-Lite, once a test call confirms it accepts temperature 0.
