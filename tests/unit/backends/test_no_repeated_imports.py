"""Guards the sniffio dependency.

httpcore tries `import sniffio` several times per request and carries on without
it. Python doesn't cache failed imports, so when sniffio is missing every request
searches the disk again: about 5 ms of CPU each on Windows.
"""

import sys
from collections.abc import Sequence
from importlib.machinery import ModuleSpec
from types import ModuleType

import pytest

from kura.backends.openai_compat import OpenAICompatibleBackend
from kura.testing.fake_upstream import create_app
from tests.helpers import parsed_request
from tests.serving import serve

pytestmark = pytest.mark.anyio


class ImportSpy:
    """A finder that finds nothing and records every module Python looks for."""

    def __init__(self) -> None:
        self.searched: list[str] = []

    def find_spec(
        self, name: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        self.searched.append(name)
        return None


async def test_a_warm_backend_call_imports_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    async with serve(create_app()) as url:
        backend = OpenAICompatibleBackend(
            name="local", base_url=f"{url}/v1", models={}, timeout_s=10.0
        )
        await backend.complete(parsed_request())  # first call may import lazily
        spy = ImportSpy()
        monkeypatch.setattr(sys, "meta_path", [spy, *sys.meta_path])
        await backend.complete(parsed_request())
        await backend.aclose()
    assert spy.searched == []
