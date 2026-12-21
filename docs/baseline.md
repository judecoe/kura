# Week 1 baseline measurements

> **These runs were on a Mac.** Development moved to a Windows PC (Ryzen 5 5600X) on December 20, 2026. Don't compare these numbers with later runs. The conclusion in section 2 that bge-small misses the budget has also been revised: it came from callers that did nothing but embed. See "Embedding model" in [decisions.md](decisions.md).

Both runs are on the dev machine (macOS 14.6.1, Apple Silicon, 8 cores: 6 performance and 2 efficiency, Python 3.13.2), with fixed seeds. Raw data and metadata are in `bench/results/`.

## 1. Gateway overhead on a miss, before semantic caching

**Run:** `bench/results/overhead-20261213T042938Z`, commit `f266093`.

**Setup:**
- A fake OpenAI-compatible upstream with a fixed 50 ms delay, and the gateway in front of it. Both are real uvicorn processes.
- The exact cache is in memory.
- Prompts are unique, so every request misses.
- Requests per level: 500 at c=1, 1,000 at c=4, 2,000 at c=16. Zero errors.

**Overhead** is in-app gateway time minus backend time, per request. The middleware times from request entry to the last response byte handed to the server.

| Concurrency | Overhead p50 | p95 | p99 | Client p50 diff (gateway − direct) | Client p95 diff |
|---|---|---|---|---|---|
| 1 | 0.75 ms | 1.16 ms | 1.55 ms | 1.53 ms | 2.81 ms |
| 4 | 0.36 ms | 0.95 ms | 2.11 ms | 0.07 ms | 0.68 ms |
| 16 | 0.24 ms | 0.63 ms | 1.11 ms | 1.06 ms | −13.8 ms |

Notes:
- The client-side differences are noisy. The c=16 direct arm had a slower tail than the gateway arm (p95 74.6 ms vs 60.7 ms), which is why the primary metric is per-request in-app overhead.
- The client-side differences do include what the in-app number leaves out: uvicorn HTTP parsing, the extra loopback hop and the log write. They suggest about 1–3 ms for those.
- Overhead is lower at higher concurrency. This is likely CPU frequency scaling at low load (cores idle between requests at c=1). Not investigated.
- An earlier run (`overhead-20261213T042619Z`) is kept but superseded: its timing left out body parsing and response serialization. See its NOTE.md.

**Takeaway:** the gateway skeleton uses about 1 ms of the proposed 30 ms budget. Almost all of the budget is left for embedding, FAISS search and Redis.

## 2. Embedding latency: what a semantic lookup will cost

**Run:** `bench/results/embedding-20261213T043519Z`, commit `e54f9b9`.

**Setup:**
- Each call embeds a single QQP question (no batching) on a thread pool, from N concurrent callers.
- Latency includes queueing.
- 400 calls per level, after a warm-up. CPU only.

**p95 latency (ms)**

| Model | Runtime | Workers | c=1 | c=4 | c=16 |
|---|---|---|---|---|---|
| bge-small-en-v1.5 | torch | 1 | 18.3 | 71.1 | 277.0 |
| bge-small-en-v1.5 | torch | 4 | 21.0 | 43.0 | 165.8 |
| bge-small-en-v1.5 | ONNX | 1 | 8.6 | 28.6 | 95.9 |
| bge-small-en-v1.5 | ONNX | 4 | 8.6 | 15.2 | **45.1** |
| all-MiniLM-L6-v2 | torch | 1 | 17.8 | 64.7 | 166.5 |
| all-MiniLM-L6-v2 | torch | 4 | 12.6 | 23.2 | 85.1 |
| all-MiniLM-L6-v2 | ONNX | 1 | 5.1 | 16.6 | 50.4 |
| all-MiniLM-L6-v2 | ONNX | 4 | 5.1 | 9.2 | **25.3** |

**Peak throughput:** bge-small ONNX reaches 414 embeddings/s and MiniLM ONNX 777/s, both with 4 workers at c=16.

**The runtimes agree.** On 300 QQP pairs, torch and ONNX give the same pairwise similarity to within 0.00076 for bge-small (mean 0.00015) and exactly for MiniLM. A threshold tuned on one runtime is valid on the other.

**Install size:** about 633 MB for torch + transformers + sentence-transformers, against about 94 MB for onnxruntime + fastembed.

## What this means for the open decisions

1. **The budget is set by embedding, not by the gateway.** At 16 concurrent misses, every request embeds and waits in the queue. The best measured bge-small configuration is already at 45 ms p95 for embedding alone, so it **misses the proposed 30 ms budget** before FAISS or Redis add anything. MiniLM on ONNX with 4 workers is at 25 ms, which leaves about 4 ms for everything else.
2. **The design's pre-registered fallback rule applies.** Open question 1 says to use MiniLM "if latency misses the budget", and bge-small misses it here.
3. **Runtime:** ONNX (fastembed). Its vectors match torch, it is 2–4× faster here and its install is about 7× smaller. Both runtimes stay in the bench-only `embed-bench` group until you choose.
4. **Not yet measured:**
   - More than 4 workers.
   - ONNX thread settings (intra-op threads × workers).
   - Running inside Docker. On macOS, Docker runs a Linux VM with fewer cores by default, so numbers there will likely be worse.

   Any of these could move bge-small under or MiniLM over the line. The week 2 benchmark must run in the same environment the target is judged in.
