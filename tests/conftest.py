"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

# Programs and tests that ``test_sandbox_runtime`` runs inside the judge, and tests that need the
# libraries: ``test_libraries_integration`` runs them inside the image.
collect_ignore = ["sandbox_patterns", "in_image"]


@pytest.fixture(autouse=True)
def _no_real_run_dir_cleanup(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the web app's start-up cleanup away from the real temp dir in unit tests.

    ``create_app``'s lifespan removes ``pygrader_run_p<PID>_*`` dirs of dead processes; a unit
    test must not delete (or even scan) dirs of a live run on this machine. Integration tests
    keep the real function; a test may still patch it again to record calls.
    """
    if request.node.get_closest_marker("integration") is None:
        monkeypatch.setattr("pygrader.web.app.cleanup_orphan_run_dirs", lambda *_a, **_kw: 0)


@pytest.fixture(autouse=True)
def _no_real_contracts(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit tests replace the sandbox, so the reference must not be run in Docker either."""
    if request.node.get_closest_marker("integration") is None:
        contracts = {suite: {"modules": {}, "places": []} for suite in ("tests_visible", "tests_hidden")}
        monkeypatch.setattr("pygrader.grader.ensure_contracts", lambda *_a, **_kw: contracts)
        monkeypatch.setattr("pygrader.grader.ensure_random", _no_random_data)


def _no_random_data(*_args: object, **_options: object) -> None:
    raise AssertionError("a unit test has to say what stands in for the examples")


@pytest.fixture(autouse=True)
def _no_real_images(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit tests run on a computer without the images as well."""
    if request.node.get_closest_marker("integration") is None:
        monkeypatch.setattr(
            "pygrader.grader.sandbox_image",
            lambda libraries, settings: settings.libs_image if libraries else settings.cs1_image,
        )


@pytest.fixture(scope="session")
def shared_contracts_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Contracts of the built-in tasks, recorded once per test session."""
    return tmp_path_factory.mktemp("contracts")
