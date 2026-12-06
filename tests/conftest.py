"""Shared pytest fixtures; the doubles themselves live in ``sandbox_fakes``."""

from __future__ import annotations

from pathlib import Path

import pytest
from sandbox_fakes import FakeClock, FakeDocker

import pygrader.sandbox as sandbox_mod


@pytest.fixture
def fake_docker(monkeypatch: pytest.MonkeyPatch) -> FakeDocker:
    docker = FakeDocker()
    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", docker.popen)
    monkeypatch.setattr(sandbox_mod.subprocess, "run", docker.run)
    return docker


@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    """Replace ``sandbox.time`` so watchdog loops run instantly."""
    clock = FakeClock(100.0)
    monkeypatch.setattr(sandbox_mod, "time", clock)
    return clock


@pytest.fixture
def staged_task(tmp_path: Path) -> tuple[Path, Path]:
    """A trivial submission dir and a one-test visible suite (``test_vis.py::test_ok``)."""
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    (sub_dir / "solution.py").write_text("x = 1\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_vis.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    return sub_dir, tests_dir
