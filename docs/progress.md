# Progress

Update at the end of every session. Check items off only when tests pass.

## Open decisions (week 1)

- [ ] Embedding model (proposed: bge-small-en-v1.5; fallback all-MiniLM-L6-v2)
- [ ] Correctness target (proposed: 95% CI upper bound on held-out false-hit rate ≤ 5%)
- [ ] Overhead budget (proposed: p95 miss overhead ≤ 30 ms at 16 concurrent requests)
- [ ] Paid API and model for final runs
- [ ] Confirm QQP license

## Week 1

- [ ] Repo layout and tooling; fill in Commands in CLAUDE.md
- [ ] Inspect QQP
- [ ] Adversarial near-miss pairs written
- [ ] API skeleton (OpenAI-compatible chat completions)
- [ ] Boundary rules and namespace keys, with tests
- [ ] Backend abstraction (local and paid API), with tests
- [ ] Cache interface (get, put, invalidate)
- [ ] First baseline latency measurement

## Week 2 (check the cut line at the end of the week)

- [ ] Exact-match cache (Redis) end to end
- [ ] Semantic cache (FAISS) end to end
- [ ] Request coalescing
- [ ] Bounded index with LRU eviction and TTL
- [ ] Fail-open behavior with fault-injection tests

## Week 3

- [ ] `kura tune`
- [ ] Hand-checked sample (~100 pairs)
- [ ] Workload generator

## Week 4

- [ ] Latency and load benchmarks
- [ ] Draft write-up

## January (v1.5)

- [ ] Streaming with caching
- [ ] Reliability features (timeouts, 429 and 5xx handling, retries with backoff, circuit breaker)
- [ ] Prometheus metrics
- [ ] Automated grader validated against human labels
- [ ] Publish repo and write-up

## Notes

(Anything the next session needs to know.)
