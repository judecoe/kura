import subprocess
from typing import Any

import pytest

from kura.testing.compose import ROOT, ComposeProject


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[str], dict[str, Any]]]:
    """Every command run, instead of running it."""
    seen: list[tuple[list[str], dict[str, Any]]] = []

    def record(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout="printed")

    monkeypatch.setattr(subprocess, "run", record)
    return seen


def test_the_callers_settings_do_not_leak_into_the_stack(
    calls: list[tuple[list[str], dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KURA_CACHE_MODE", "none")
    monkeypatch.setenv("KURA_PORT", "8000")
    project = ComposeProject("kura-test", env={"KURA_CACHE_TTL_S": "5"})
    project.run("up")
    [(_, kwargs)] = calls
    settings = {k: v for k, v in kwargs["env"].items() if k.startswith("KURA_")}
    assert settings.pop("KURA_REDIS_PORT") != "6379"
    assert settings == {"KURA_PORT": str(project.port), "KURA_CACHE_TTL_S": "5"}
    assert project.port != 8000


def test_commands_name_the_project_and_its_files(
    calls: list[tuple[list[str], dict[str, Any]]],
) -> None:
    files = ("compose.yaml", "bench/compose.overhead.yaml")
    project = ComposeProject("kura-test", files=files)
    assert project.output("ps", "-q") == "printed"
    [(cmd, kwargs)] = calls
    assert cmd[cmd.index("-p") + 1] == "kura-test"
    assert cmd[-6:] == ["-f", files[0], "-f", files[1], "ps", "-q"]
    assert kwargs["cwd"] == ROOT
    assert kwargs["check"]
    assert all((ROOT / file).is_file() for file in files)
