"""In-image pytest plugin: stream per-test outcomes to the host over a trusted FIFO.

Loaded with ``-p pygrader_report_channel`` inside the sandbox container. It writes ``START``
before the student module is imported, one ``CASE`` per terminal test event, a ``COLLECT_ERROR``
per failed collection, and ``END`` with its own ``CASE`` count, to ``/workspace/channel/events``.
The host computes the suite verdict from this stream, so a submission rewriting
``/workspace/report/junit.xml`` (e.g. from an ``atexit`` handler after pytest finishes) cannot
change the score.

This module is baked into the ``pygrader-cs1`` image and must import only the standard library:
the image carries pytest but not the ``pygrader`` package. It is never loaded by the host's own
test runner. See the report-integrity design, §5.1.2.
"""

from __future__ import annotations

import os

_CHANNEL_PATH = "/workspace/channel/events"
_TOKEN_ENV = "PYGRADER_CHANNEL_TOKEN"

# Single-process pytest session state: the write fd, the run token, and the CASE count.
_state: dict[str, object] = {"fd": -1, "token": "", "cases": 0}


def _quote(value: str) -> str:
    """Percent-encode the field separators so a nodeid is always one safe field."""
    return (
        value.replace("%", "%25")
        .replace("|", "%7C")
        .replace("\n", "%0A")
        .replace("\r", "%0D")
    )


def _write(line: str) -> None:
    fd = _state["fd"]
    if not isinstance(fd, int) or fd < 0:
        return
    try:
        os.write(fd, (line + "\n").encode("utf-8", "replace"))
    except OSError:
        pass


def pytest_configure(config: object) -> None:
    token = os.environ.get(_TOKEN_ENV, "")
    if not token:
        # Not running under the pygrader sandbox; stay inert.
        return
    try:
        # Blocking open: the host opened the read end before `docker run`, so this returns at once.
        fd = os.open(_CHANNEL_PATH, os.O_WRONLY)
    except OSError:
        return
    _state["fd"] = fd
    _state["token"] = token
    _write(f"START|{token}")


def pytest_runtest_logreport(report: object) -> None:
    if not isinstance(_state["fd"], int) or _state["fd"] < 0:
        return
    when = getattr(report, "when", None)
    outcome = getattr(report, "outcome", None)
    if when == "call":
        result = outcome  # passed / failed / skipped
    elif when == "setup" and outcome in ("failed", "skipped"):
        # A setup failure is a test error (no call phase follows); a setup skip is a skip.
        result = "error" if outcome == "failed" else "skipped"
    else:
        # teardown, or a passed setup: the call report already carries the real outcome.
        return
    _state["cases"] = int(_state["cases"]) + 1  # type: ignore[arg-type]
    _write(f"CASE|{_state['token']}|{_quote(str(getattr(report, 'nodeid', '')))}|{result}")


def pytest_collectreport(report: object) -> None:
    if not isinstance(_state["fd"], int) or _state["fd"] < 0:
        return
    if getattr(report, "failed", False):
        _write(f"COLLECT_ERROR|{_state['token']}|{_quote(str(getattr(report, 'nodeid', '')))}")


def pytest_sessionfinish(session: object, exitstatus: object) -> None:
    fd = _state["fd"]
    if not isinstance(fd, int) or fd < 0:
        return
    _write(f"END|{_state['token']}|{_state['cases']}")
    try:
        os.close(fd)
    finally:
        _state["fd"] = -1
