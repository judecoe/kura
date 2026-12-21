# Missed the budget: too many embedding threads

Valid run. p95 overhead at 16 concurrent requests was 83.8 ms against a budget of 30 ms, with
bge-small on 4 workers and onnxruntime's default threads. 17 semantic and 93 exact lookups timed out
at that level, so the true cost was a little higher still.

**Cause:** The default is one thread per core for each worker, so about 24 busy threads competed
with the event loop, the benchmark client and the fake backend for 12 hardware threads. In an
exploratory sweep, MiniLM did just as badly with this setup (60 ms), so the setup was at fault, not
the model. 2 workers with 3 threads each brought bge-small down to about 30 ms.

Later runs use that setup. The sweep itself was not kept.
