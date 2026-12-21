"""A thread pool with a fixed limit on work waiting or running.

The caches run embeddings and index work on threads, under the pipeline's time
limit. A plain ThreadPoolExecutor keeps every job it is given. When the caller
times out, a job that hasn't started is marked cancelled but stays in the queue
until a thread is free to throw it away. If a thread were stuck, the queue would
grow by one job per request, without bound. This pool refuses new work past
`max_backlog` instead, so a stuck thread costs lookups (they fail open at once)
but never memory.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

MAX_BACKLOG = 256  # far more than 16 to 64 concurrent requests need at once


class PoolBusyError(Exception):
    """The pool already holds `max_backlog` jobs."""


class _Skipped(Exception):
    """A job whose caller gave up before it started."""


class BoundedPool:
    """Runs functions on a fixed set of threads, at most `max_backlog` at a time
    counting the ones still waiting for a thread."""

    def __init__(self, workers: int, *, name: str, max_backlog: int = MAX_BACKLOG) -> None:
        if max_backlog < 1:
            raise ValueError("max_backlog must be at least 1")
        self._executor = ThreadPoolExecutor(workers, thread_name_prefix=name)
        self._max_backlog = max_backlog
        self._backlog = 0
        self._lock = threading.Lock()  # the count changes on the loop and on the threads

    @property
    def backlog(self) -> int:
        """Jobs waiting or running."""
        return self._backlog

    async def run[T](self, fn: Callable[[], T]) -> T:
        """Run `fn` on a pool thread and return its result. Raises PoolBusyError
        at once if the pool is full. If the caller is cancelled before `fn`
        starts, `fn` never runs. One that has started runs to the end."""
        with self._lock:
            if self._backlog >= self._max_backlog:
                raise PoolBusyError(f"{self._backlog} jobs already waiting or running")
            self._backlog += 1
        abandoned = threading.Event()

        def job() -> T:
            # The count only goes down here, when a thread takes the job, so it
            # includes cancelled jobs still sitting in the executor's queue.
            try:
                if abandoned.is_set():
                    raise _Skipped
                return fn()
            finally:
                with self._lock:
                    self._backlog -= 1

        try:
            future: Future[T] = self._executor.submit(job)
        except BaseException:
            with self._lock:
                self._backlog -= 1
            raise
        wrapped = asyncio.wrap_future(future)
        # Nobody reads the result once the caller has gone. Reading it here stops
        # asyncio from logging "exception was never retrieved".
        wrapped.add_done_callback(lambda f: f.cancelled() or f.exception())
        try:
            # shield: asyncio would otherwise cancel the job in the executor's
            # queue, where it would sit uncounted. `abandoned` skips it instead.
            return await asyncio.shield(wrapped)
        except asyncio.CancelledError:
            abandoned.set()
            raise

    def shutdown(self) -> None:
        """Wait for running jobs, then stop the threads."""
        self._executor.shutdown()
