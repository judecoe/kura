# Superseded: internal overhead under-counted

This run is kept as raw data, but its `overhead_ms` figures are **not valid**.

Gateway-side timing started after the request body had been read and
validated, and stopped before the response was serialized and the log line
written. So it measured only the cache pipeline (0.05–0.23 ms), not total
gateway handling time minus backend time as defined in
`src/kura/benchmarking.py`.

The client-side cross-check (`client_percentile_difference_ms`, about 1.6 ms
at p50 and about 3.2–3.6 ms at p95) showed the gap. The fix moves timing into
an ASGI middleware that covers the whole in-app request. See the next
`overhead-*` run.

The code was also uncommitted at run time (`meta.json`: `git.dirty = true`).
