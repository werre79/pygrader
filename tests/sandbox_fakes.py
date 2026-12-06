"""Test doubles for the Docker sandbox: fake ``docker run``/``inspect``/``kill``, clock."""

from __future__ import annotations

import io
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

TINI_EXEC_FAILED = "[FATAL tini (7)] exec pytest failed: No such file or directory\n"
STARTED_EXITED = "false|exited||2026-12-06T10:00:00Z"


def report_dir_from_cmd(cmd: list[str]) -> Path:
    for idx, tok in enumerate(cmd):
        if tok == "-v" and idx + 1 < len(cmd) and cmd[idx + 1].endswith(":/workspace/report:rw"):
            return Path(cmd[idx + 1].split(":", 1)[0])
    raise AssertionError("report volume flag not found")


def canary_from_cmd(cmd: list[str]) -> str:
    for idx, tok in enumerate(cmd):
        if tok == "-v" and idx + 1 < len(cmd) and cmd[idx + 1].endswith(":/workspace/tests:ro"):
            tdir = Path(cmd[idx + 1].split(":", 1)[0])
            cfile = next(tdir.glob("test_z_canary_*.py"))
            return "test_canary_" + cfile.stem.split("_")[-1]
    raise AssertionError("canary not found in staged tests")


def write_junit(report_dir: Path, canary: str, cases: list[tuple[str, str]]) -> None:
    """Write a passing JUnit report for ``(classname, name)`` cases plus the canary."""
    body = "".join(f'<testcase classname="{cls}" name="{name}" time="0.002" />' for cls, name in cases)
    (report_dir / "junit.xml").write_text(
        f'<testsuite>{body}<testcase classname="z" name="{canary}" time="0.001" /></testsuite>',
        encoding="utf-8",
    )


@dataclass
class RunCtx:
    """What the fake ``docker run`` sees: its argv plus the mounted report dir and canary."""

    cmd: list[str]
    report_dir: Path
    canary: str


class FakeProc:
    """Popen double. ``returncode=None`` means still running; ``on_poll`` runs before each poll."""

    def __init__(
        self,
        returncode: int | None = 0,
        *,
        stdout: bytes = b"",
        stderr: bytes = b"",
        on_poll: Callable[[FakeProc, int], None] | None = None,
    ) -> None:
        self.returncode = returncode
        self.stdout = io.BytesIO(stdout)
        self.stderr = io.BytesIO(stderr)
        self._on_poll = on_poll
        self.polls = 0

    def poll(self) -> int | None:
        self.polls += 1
        if self._on_poll is not None:
            self._on_poll(self, self.polls)
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 137
        return self.returncode

    def kill(self) -> None:
        self.returncode = 137


@dataclass
class FakeDocker:
    """Scriptable stand-in for ``subprocess.Popen`` / ``subprocess.run`` inside ``sandbox``.

    ``behavior(ctx)`` builds the FakeProc for each sandboxed ``docker run``; ``docker kill``
    stops the latest one; ``docker inspect`` answers ``inspect_stdout`` (``None`` = failure);
    the image probe (``docker run ... pytest --version``) answers ``probe``.
    """

    behavior: Callable[[RunCtx], FakeProc] = lambda _ctx: FakeProc(0)
    inspect_stdout: str | None = STARTED_EXITED
    probe: subprocess.CompletedProcess[str] = field(
        default_factory=lambda: subprocess.CompletedProcess(
            args=[], returncode=127, stdout="", stderr=TINI_EXEC_FAILED
        )
    )
    popen_cmds: list[list[str]] = field(default_factory=list)
    run_cmds: list[list[str]] = field(default_factory=list)
    procs: list[FakeProc] = field(default_factory=list)
    report_dirs: list[Path] = field(default_factory=list)

    def popen(self, cmd: list[str], **_kwargs: object) -> FakeProc:
        self.popen_cmds.append(list(cmd))
        report_dir = report_dir_from_cmd(cmd)
        self.report_dirs.append(report_dir)
        proc = self.behavior(RunCtx(list(cmd), report_dir, canary_from_cmd(cmd)))
        self.procs.append(proc)
        return proc

    def run(self, cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        self.run_cmds.append(list(cmd))
        verb = cmd[1] if len(cmd) >= 2 else ""
        if verb == "kill" and self.procs and self.procs[-1].returncode is None:
            self.procs[-1].returncode = 137
        if verb == "inspect":
            if self.inspect_stdout is None:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="No such object")
            return subprocess.CompletedProcess(cmd, 0, stdout=self.inspect_stdout + "\n", stderr="")
        if verb == "run" and "--version" in cmd:
            return subprocess.CompletedProcess(
                cmd, self.probe.returncode, stdout=self.probe.stdout, stderr=self.probe.stderr
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def verbs(self) -> list[str]:
        return [c[1] for c in self.run_cmds if len(c) >= 2]


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds
