"""The command-line dispatcher."""
from __future__ import annotations

import subprocess
import sys

from oodor.__main__ import COMMANDS, main


def test_every_command_resolves_to_a_module_with_a_main():
    import importlib
    for command, module in COMMANDS.items():
        assert callable(importlib.import_module(module).main), command


def test_unknown_command_is_an_error(capsys):
    assert main(["nope"]) == 2
    assert "unknown command" in capsys.readouterr().err


def test_help_lists_the_commands(capsys):
    assert main(["--help"]) == 0
    out = capsys.readouterr().out
    assert all(c in out for c in COMMANDS)


def test_run_help_works_as_a_subprocess_without_warnings():
    out = subprocess.run([sys.executable, "-m", "oodor", "run", "--help"],
                         capture_output=True, text=True)
    assert out.returncode == 0
    assert "--frozen" in out.stdout
    assert "RuntimeWarning" not in out.stderr


def test_missing_source_data_is_a_clean_error(tmp_path, monkeypatch, capsys):
    from oodor import paths
    monkeypatch.setattr(paths, "M2OR_PAIRS", tmp_path / "absent.csv")
    assert main(["run", "--dataset", "m2or", "--cell", "random"]) == 1
    assert "docs/DATA.md" in capsys.readouterr().err
