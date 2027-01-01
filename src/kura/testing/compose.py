"""Run the Docker Compose stack as a separate project, for the smoke check and benchmarks."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from kura.testing.harness import free_port

ROOT = Path(__file__).resolve().parents[3]


class ComposeProject:
    """A Compose project on free ports, so it leaves a running stack and the Redis
    used by the tests alone."""

    def __init__(
        self,
        name: str,
        *,
        env: Mapping[str, str] | None = None,
        files: Sequence[str] = ("compose.yaml",),
    ) -> None:
        """`env` holds the KURA_* settings to pass on; `files` are relative to the repo."""
        self.port = free_port()
        # Ignore the caller's KURA_* settings, so the stack is the same everywhere.
        self._env = {k: v for k, v in os.environ.items() if not k.startswith("KURA_")}
        self._env |= {"KURA_PORT": str(self.port), "KURA_REDIS_PORT": str(free_port())}
        self._env |= env or {}
        # os.devnull as the env file, so a local .env isn't read either.
        self._cmd = ["docker", "compose", "--env-file", os.devnull, "-p", name]
        for file in files:
            self._cmd += ["-f", file]

    def run(self, *args: str) -> None:
        """Run a compose command. Raises CalledProcessError if it fails."""
        subprocess.run([*self._cmd, *args], cwd=ROOT, env=self._env, check=True)  # noqa: S603 - fixed commands

    def output(self, *args: str) -> str:
        """Run a compose command and return what it printed."""
        done = subprocess.run(  # noqa: S603 - fixed commands
            [*self._cmd, *args],
            cwd=ROOT,
            env=self._env,
            check=True,
            capture_output=True,
            encoding="utf-8",  # Windows would otherwise use its legacy code page
        )
        return done.stdout
