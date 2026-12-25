import importlib
import io
import runpy
import sys

import pytest


def run(monkeypatch, capsys, module, text):
    monkeypatch.setattr("sys.stdin", io.StringIO(text))
    runpy.run_module(module, run_name="__main__")
    return capsys.readouterr().out


def test_script_reads_and_prints(monkeypatch, capsys):
    assert run(monkeypatch, capsys, "script", "2\n3\n").endswith("sum: 5\n")
    assert run(monkeypatch, capsys, "script", "10\n-4\n").endswith("sum: 6\n")


def test_script_with_main_guard(monkeypatch, capsys):
    assert run(monkeypatch, capsys, "guarded", "1\n2\n") == "3\n"
    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, capsys, "guarded", "-5\n")
    assert stop.value.code == 2


def test_script_with_arguments(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["adder.py", "2", "3"])
    assert run(monkeypatch, capsys, "adder", "") == "5\n"
    monkeypatch.setattr("sys.argv", ["adder.py"])
    with pytest.raises(SystemExit, match="usage"):
        run(monkeypatch, capsys, "adder", "")


def test_script_by_import_twice(monkeypatch, capsys):
    for text, want in (("1\n1\n", "sum: 2\n"), ("4\n4\n", "sum: 8\n")):
        monkeypatch.setattr("sys.stdin", io.StringIO(text))
        sys.modules.pop("script", None)
        importlib.import_module("script")
        assert capsys.readouterr().out.endswith(want)


def test_not_a_package():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("script.inner")
