# INVALID: measured cache hits, not misses

Don't use these numbers. The benchmark's prompts are seeded, so they were the same as in
`overhead-20261221T012348Z`, and Redis still held that run's answers. Most gateway requests were
exact hits. The giveaway was throughput: 1,059 requests/s at 4 concurrent, when a 50 ms backend
allows at most 80.

Since then, each run uses its own namespace, and the benchmark fails if any request isn't a miss.
