"""onnxruntime reports usage to Microsoft unless it is told not to before it is imported."""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_importing_the_embedder_leaves_telemetry_off(tmp_path: Path) -> None:
    """With telemetry on, the import alone creates a device ID file and an event
    database in the user's home folder."""
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    for name in ("HOME", "XDG_CACHE_HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA"):
        env[name] = str(tmp_path)
    code = "import kura.embedding"
    subprocess.run([sys.executable, "-c", code], env=env, check=True)  # noqa: S603 - fixed command
    created = [p for p in tmp_path.rglob("*") if "onnxruntime" in str(p.relative_to(tmp_path))]
    assert created == []


def test_only_the_embedder_imports_onnxruntime() -> None:
    """An import anywhere else could run first and turn telemetry on."""
    importing = re.compile(r"^\s*(import|from) onnxruntime", re.MULTILINE)
    found = [
        path.relative_to(ROOT).as_posix()
        for folder in ("src", "bench", "scripts")
        for path in (ROOT / folder).rglob("*.py")
        if importing.search(path.read_text(encoding="utf-8"))
    ]
    assert found == ["src/kura/embedding.py"]
