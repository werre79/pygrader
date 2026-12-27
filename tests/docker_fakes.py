"""Test double for the Docker sandbox: records commands and plays both containers."""

from __future__ import annotations

import io
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EXITED = "exited|false|0"
OOM_KILLED = "exited|true|137"
CRASHED = "exited|false|139"  # 128 + SIGSEGV


def ok_report(*tests: tuple[str, str], **changes: Any) -> dict[str, Any]:
    """A judge's report where every ``(file, name)`` test passed."""
    entries = [
        {"file": file, "name": name, "outcome": "passed", "ms": 2.0, "message": None}
        for file, name in tests or [("test_vis.py", "test_ok")]
    ]
    contract = {"modules": {"solution": False}, "places": []}
    return {"state": "ok", "detail": "", "tests": entries, "errors": [], "contract": contract} | changes


class _Input(io.BytesIO):
    """Keeps what was written after the writer closes it."""

    def close(self) -> None:
        self.written = self.getvalue()
        super().close()


class _Judge:
    """Popen double for ``docker run -i``: finished at once, or running until it is removed."""

    def __init__(self, docker: FakeDocker, output: bytes) -> None:
        self._docker = docker
        self.stdin = _Input()
        self.stdout = io.BytesIO(output)

    def wait(self, timeout: float | None = None) -> int:
        if self._docker.judge_hangs and not self._docker.called("rm"):
            raise subprocess.TimeoutExpired("docker run", timeout or 0)
        return 0

    def kill(self) -> None:
        self._docker.judge_hangs = False


@dataclass
class FakeDocker:
    """Scriptable stand-in for ``subprocess.Popen`` and ``subprocess.run`` in the sandbox modules.

    ``report`` is what the judge writes into its report file: a dict, raw bytes or ``None``.
    ``failing`` names Docker subcommands (``volume create``, ``run``, ...) that return an error.
    """

    report: dict[str, Any] | bytes | None = field(default_factory=ok_report)
    judge_state: str = EXITED
    student_state: str = EXITED
    judge_hangs: bool = False
    output: bytes = b""
    failing: dict[str, str] = field(default_factory=dict)
    listed: dict[str, str] = field(default_factory=dict)
    images: dict[str, dict[str, Any]] | None = None  # ``docker image inspect`` knows only these
    commands: list[list[str]] = field(default_factory=list)
    judge: _Judge | None = None
    run_dir: Path | None = None
    run_dir_mode: int = 0

    def popen(self, cmd: list[str], **_kwargs: object) -> _Judge:
        self.commands.append(list(cmd))
        report_file = Path(self.mounts(cmd)["/workspace/report.json"][0])
        self.run_dir, self.run_dir_mode = report_file.parent, report_file.parent.stat().st_mode & 0o777
        assert report_file.is_file(), "Docker would create a directory in its place"
        assert report_file.stat().st_mode & 0o777 == 0o666, "the judge's UID could not write it"
        if self.report is not None:
            report_file.write_bytes(self.report if isinstance(self.report, bytes) else json.dumps(self.report).encode())
        self.judge = _Judge(self, self.output)
        return self.judge

    def run(self, cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        self.commands.append(list(cmd))
        verb = " ".join(cmd[1:3]) if cmd[1] in ("volume", "image") else cmd[1]
        if verb in self.failing:
            return subprocess.CompletedProcess(cmd, 125, stdout="", stderr=self.failing[verb])
        stdout = self.listed.get(verb, "")
        if verb == "image inspect" and self.images is not None:
            if cmd[-1] not in self.images:
                return subprocess.CompletedProcess(cmd, 1, stdout="[]", stderr=f"Error: No such image: {cmd[-1]}")
            stdout = json.dumps([self.images[cmd[-1]]])
        if verb == "inspect":
            stdout = self.judge_state if "_judge_" in cmd[-1] else self.student_state
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout + "\n", stderr="")

    def called(self, *verb: str) -> list[list[str]]:
        return [cmd for cmd in self.commands if tuple(cmd[1 : 1 + len(verb)]) == verb]

    @property
    def config(self) -> dict[str, Any]:
        """What the judge received on its standard input."""
        assert self.judge is not None
        return json.loads(self.judge.stdin.written)

    @staticmethod
    def mounts(cmd: list[str]) -> dict[str, tuple[str, str]]:
        """``{target: (source, options)}`` of every ``-v`` flag."""
        flags = [cmd[i + 1] for i, token in enumerate(cmd[:-1]) if token == "-v"]
        return {flag.split(":")[1]: (flag.split(":")[0], flag.split(":")[2]) for flag in flags}
