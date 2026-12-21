# Overhead with the Redis exact cache, no semantic cache (Windows PC)

Valid run, but slowed by a dependency problem that has nothing to do with Redis. p95 overhead at
16 concurrent requests was 12.0 ms.

- **Cause:** httpcore (inside httpx) tries `import sniffio` four times per request. sniffio wasn't
  installed, and Python doesn't cache failed imports, so each try searched the disk again. In the
  gateway that cost about 5 ms of CPU per request and kept the event loop about 97% busy, so finished
  Redis lookups waited for their turn. The benchmark client uses httpx too, so the direct numbers
  are also affected.
- **Evidence:** In an exploratory run of the same benchmark with sniffio installed, p95 overhead was
  4.0 ms and throughput rose from 143 to 243 requests/s. That run was not kept.
- **Don't compare with the December 13 runs.** Those were on a Mac with the in-memory cache.
