"""Shared pytest fixtures; the doubles themselves live in ``sandbox_fakes``."""

from __future__ import annotations

from pathlib import Path

import pytest
from sandbox_fakes import FakeClock, FakeDocker

import pygrader.sandbox as sandbox_mod

# Programs and tests that ``test_sandbox_runtime`` runs inside the judge, not tests of this project.
collect_ignore = ["sandbox_patterns"]


@pytest.fixture(autouse=True)
def _no_real_run_dir_cleanup(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the web app's start-up cleanup away from the real temp dir in unit tests.

    ``create_app``'s lifespan removes ``pygrader_run_p<PID>_*`` dirs of dead processes; a unit
    test must not delete (or even scan) dirs of a live run on this machine. Integration tests
    keep the real function; a test may still patch it again to record calls.
    """
    if request.node.get_closest_marker("integration") is None:
        monkeypatch.setattr("pygrader.web.app.cleanup_orphan_run_dirs", lambda *_a, **_kw: 0)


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
