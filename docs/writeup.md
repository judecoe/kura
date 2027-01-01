# Kura: I built a semantic cache for LLM calls, and the data said not to turn it on

**Draft, December 31, 2026.** Results marked *pending* are listed [at the end](#still-to-measure).

Kura is an LLM gateway that reuses earlier answers, plus a tool, `kura tune`, that decides how similar two prompts must be before they can share one. I fixed the targets before measuring anything:

| Target | Result |
|---|---|
| At most 5% of semantic hits are wrong (upper end of a 95% interval, on held-out data) | **Missed at every threshold.** The best upper bound was 7.8%. |
| At most 30 ms of added p95 latency on a miss, at 16 concurrent requests | **Met narrowly**: 28.8 ms, with a nearly empty index, before coalescing and eviction were added. Rerun with a full index *pending*. |
| A cache failure never fails a request | **Met** in tests that break Redis, the embedding model and the index. |
| Memory never grows without bound | **Met**: every cache and queue has a fixed limit. |

So v1 ships with exact matching and request coalescing on, and the semantic cache off. On generated traffic at 16 concurrent requests, the exact cache alone served 37% to 81% of requests, which is nearly every exact repeat there was.

## The problem

Many LLM requests repeat an earlier one, sometimes in different words. An exact cache catches only identical prompts. A semantic cache turns each prompt into a vector and reuses an answer if a stored prompt is close enough.

The risk is a **false hit**: a confident answer to a different question, with no error to alert anyone. How often that happens depends on the similarity threshold, which is often just a guess. I wanted one I could defend.

## How it works

```mermaid
flowchart TD
    C([Client]) --> B[Cacheable?]
    B -- no --> M[Model backend]
    B -- yes --> E[Exact match in Redis?]
    E -- yes --> R([Return the answer])
    E -- no --> F[Same prompt already in progress?]
    F -- "yes: wait for its answer" --> R
    F -- no --> S["Similar prompt in FAISS? (off by default)"]
    S -- yes --> R
    S -- no --> M
    M --> R
    M -. "if cacheable, after the response" .-> P[(Caches)]
```

If Redis, the embedding model or FAISS fails or takes too long, the request carries on to the model. The choices that mattered most:

- **Only cache what is safe to reuse.** That means single-turn requests with temperature explicitly 0. An unrecognized field skips the cache, because it might change the answer. The model version, system prompt and settings are all part of the key.
- **Fail open in one place.** Caches raise errors, and a single wrapper applies a time limit and turns any failure into a miss. A Redis lookup gets 10 ms.
- **Let one thread own the index.** FAISS can't be read safely while it is being changed. With one thread doing every search and write, there is no lock to get wrong.
- **Evict in batches.** Each removal shifts the vectors that stay. In a full 10,000-entry index, an insert averaged 0.48 ms when evicting 1% at a time, and 8.5 ms when evicting one entry at a time.
- **Refuse prompts the model can't read.** The embedding model silently cuts off long prompts, so two that differ only at the end score a perfect 1.0. Those skip the semantic cache.

## Choosing the threshold

`kura tune` takes pairs of prompts labeled "can share an answer" or not. It picks the loosest threshold that meets the target on one half of the data, then checks it once on the other half. I ran it on Quora Question Pairs (QQP), 404,276 pairs labeled as duplicates or not.

Two details keep the result honest:

- **No prompt is in both halves.** 111,774 questions appear in more than one pair, so a random split would leak.
- **The target applies to the interval's upper end,** not to the measured rate. A lucky small sample can't pass.

### No threshold passed

| Threshold | Pairs that hit | False hits (tuning half) | 95% upper bound | Upper bound, held-out half |
|---|---|---|---|---|
| 0.90 | 19.7% | 20.6% | 21.0% | 21.6% |
| 0.95 | 8.7% | 12.8% | 13.3% | 14.6% |
| 0.99 | 1.6% | 6.9% | 7.8% | 8.6% |
| 0.999 | 0.07% | 6.1% | 11.6% | 19.8% |

The false-hit rate falls as the threshold rises, then levels off at 6-9%. Going stricter mostly removes hits, and with fewer hits the interval gets wider.

### Some of that is label noise

I judged 100 pairs myself without seeing the labels or scores: would an answer to one question do for the other? Among pairs scoring 0.98 or more, I accepted 17 of the 30 that QQP calls "not duplicate". I also accepted all 20 of its duplicates.

Corrected for that, the false-hit rate at 0.99 would be about 2.8% instead of 6.9%. But that is a point estimate from a small sample. It can't verify a threshold: bounding just one label group's error rate at 1% would take 368 checked pairs with no errors.

### Near-misses settle it

I also wrote 43 pairs that must never share an answer. This doesn't depend on QQP's labels at all:

| Kind of difference | Pairs | Highest score | Example |
|---|---|---|---|
| Swapped direction | 7 | 0.999 | Translate 'good morning' from English to Spanish / from Spanish to English |
| Negation | 7 | 0.991 | Should I use a mutex here? / Should I not use a mutex here? |
| Number or version | 8 | 0.981 | Maximum dose of acetaminophen for a 20 kg child / a 40 kg child |
| Unit or scope | 6 | 0.979 | Undo the last git commit but keep the changes / and discard the changes |
| Opposite action | 8 | 0.964 | Convert this JSON to YAML / this YAML to JSON |
| Different subject | 7 | 0.854 | Side effects of metformin / metoprolol |

Meanwhile, a real paraphrase about resetting a password scores only 0.83. The model measures what a prompt is about better than what it asks for. Staying above every near-miss takes a threshold of 0.999, where 0.07% of pairs hit. At that point, a semantic cache adds almost nothing to an exact one.

## What caching gains

I generated three streams of 10,000 requests from QQP duplicate pairs. Some questions are more popular than others, and 30% of requests use a paraphrase. The model is a fake server that always takes 50 ms, so **the speedups below depend on that number. They aren't savings on a real model.**

At 16 concurrent requests, on an M1 Pro Mac:

| Repetition | Exact repeats in the stream | Served by the cache | Requests/s without cache | With cache | Most a perfect semantic cache could add |
|---|---|---|---|---|---|
| Low | 36.6% | 36.5% | 291 | 440 | 11.6 points |
| Medium | 57.4% | 57.4% | 291 | 633 | 7.8 points |
| High | 81.1% | 81.1% | 293 | 1,146 | 3.6 points |

The median hit took 2.4 to 3.6 ms, against 54 to 56 ms for a miss.

The last column answers whether semantic caching is worth it here. The more traffic repeats, the more of it exact matching already covers. Even the most favorable stream leaves at most 11.6 points, and that assumes a cache that never misses a paraphrase.

### At 64 concurrent, the cache can make things worse

One gateway process handles about 1,000 requests/s on this machine. With a 50 ms model, 64 concurrent requests ask for more:

| Repetition | Served by the cache | Requests/s without cache | With cache | Redis lookups over 10 ms |
|---|---|---|---|---|
| Low | 21% | 996 | 766 | 42% |
| Medium | 30% | 922 | 700 | 55% |
| High | 61% | 1,073 | 1,103 | 41% |

No request failed, but on low and medium repetition the cache **lowered** throughput. The likely cause, which I haven't proven, is that work queues up in the busy process and lookups run out of time. With a 200 ms model the same 64 requests ask for less, and the cache helps again. On the low stream, 4% of lookups timed out, the cache served 36.3% of requests, and throughput rose from 306 to 463 requests/s. The high stream still loses some hits: 11% of lookups timed out, and the cache served 76% of requests out of a possible 81%.

## What broke along the way

- **The gateway ran out of network ports.** In the first 64-concurrent run, 1,189 of 10,000 requests failed on one stream. The HTTP client kept too few connections open, and every Redis timeout dropped one. Each closed connection ties up a port for about 30 seconds. Both pools now reuse connections, and the final run had no failures in 60,000 gateway requests at 64 concurrent. The fix has a cost: the medium and high streams are now served less from the cache at 64 than before.
- **The benchmark was measuring itself.** My load generator shared one HTTP client, which managed 105 requests/s at 64 connections. With one client per worker, it reached 911.
- **The first overhead number was too good.** It left out request parsing and response writing. Comparing it with timings taken from the client exposed the gap.
- **The embedding model I preferred was too slow.** bge-small looked fine on its own, at about 20 ms. In the real gateway its p95 was 38.5 ms, so the fallback I had set in advance applied: MiniLM, at 28.8 ms.

## Limitations

- **The data favors the model, and it still missed.** MiniLM was trained partly on Quora question pairs, so its false-hit rate on other traffic may be worse.
- **QQP isn't LLM traffic.** Its questions are short, with a median of 10 words, and "duplicate" isn't the same as "can share an answer".
- **The near-misses are mine.** They show that these failures exist, not how often they occur in real traffic.
- **The traffic is invented.** I chose the popularity curve and the 30% paraphrase share, and even the "low" stream repeats 37% of its prompts.
- **One person did the hand-check,** on 100 pairs.
- **The replay results come from one run on one Mac,** which also ran the client, the fake model and Redis. The overhead target was judged on a different machine, a Ryzen 5 5600X PC, so the two sets of numbers can't be compared.
- **One embedding model went through the tuning tool.** A different one could do better.

## What could change the answer

The embedding alone can't separate these near-misses, so a better threshold won't help. I would try a second check before serving a semantic hit: block it if the numbers or negation differ, or have a small model confirm the match. Swapped directions need the second kind, because both prompts contain the same words. None of this is built.

## Still to measure

- Overhead of the current code with a full index, on the PC where the target is judged: three runs, pooled.
- The same overhead with everything in Docker Compose, reported next to it.
- Cost per 1,000 requests on a paid API (Gemini 2.5 Flash-Lite), with real token counts.

## Reproduce it

`docker compose up --build` starts everything with a fake model; the [README](../README.md) has the details. The benchmarks use fixed seeds, and their raw results are in `bench/results/`. The QQP zip has to be downloaded separately ([qqp.md](qqp.md)).

| Result | Command | Raw data |
|---|---|---|
| Threshold | `uv run kura tune --qqp data/qqp/QQP-clean.zip` | `tune-20261222T054047Z` |
| Traffic replay | `uv run python bench/replay.py --concurrency 16 64` | `replay-20261230T192311Z` |
| Replay with a 200 ms model | `uv run python bench/replay.py --delay-ms 200 --concurrency 64 --levels low high` | `replay-20270101T220041Z` |
| Overhead | `uv run python bench/overhead.py --semantic --redis-url redis://127.0.0.1:6379/0 --levels 16` | `overhead-20261221T0145*` and `T0146*` |
| Eviction | `uv run python bench/index.py` | `index-20261221T185101Z` |

The reasoning behind each choice, with the alternatives I rejected, is in [decisions.md](decisions.md).
