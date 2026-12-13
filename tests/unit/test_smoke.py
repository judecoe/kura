import pytest

import kura
from kura import cli


def test_package_has_version() -> None:
    assert kura.__version__ == "0.1.0"


def test_cli_version_flag_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert "kura 0.1.0" in capsys.readouterr().out


def test_cli_without_arguments_returns_zero() -> None:
    assert cli.main([]) == 0
