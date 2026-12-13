# Baseline overhead run (week 1)

Valid run. Timing as defined in `src/kura/benchmarking.py`, measured by `RequestLogMiddleware`.

`meta.json` reports `git.dirty = true`. That is a false positive: the run started
from a clean tree at commit `f266093`, and the only untracked files were this
run's own output directory. Later runs ignore `bench/results/`.
