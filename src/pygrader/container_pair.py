"""Runs the task's tests and the submission in two hardened containers.

The judge container has the tests and writes the report. The student container has the submission.
They share nothing but a small in-memory volume, the working folder of both. It holds the socket they
talk over, the files a test exchanges with the submission, and copies of the submission's own files
except its code. The report file is all they can change on the host.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from pygrader.libraries import hidden_folders
from pygrader.models import TaskLimits
from pygrader.sandbox import RUN_DIR_PREFIX, SANDBOX_UID, SANDBOX_USER, run_docker
from pygrader.sandbox_runtime import RUNTIME_DIR, RUNTIME_FILES, student_args
from pygrader.utils import cleanup_tree

MAX_STREAM_BYTES = 64 * 1024
MAX_REPORT_BYTES = 16 * 1024 * 1024
CONTAINER_START_GRACE_S = 30.0  # for Docker to start both containers (infrastructure)
# The task's time limit counts only while the tests wait for the submission, and the judge
# enforces it. This is the host's limit for everything else: pytest and the tests' own work.
JUDGE_OVERHEAD_S = 30.0
JUDGE_MEMORY_MB = 512
SHARED_VOLUME_MB = 32

_SHARED_DIR = "/workspace/files"
_SOCKET = f"{_SHARED_DIR}/.judge"
_REPORT = "/workspace/report.json"
_PACKAGES = "/usr/local/lib/python3.14/site-packages"  # in the image
# 128 + SIGILL, SIGABRT, SIGBUS, SIGFPE or SIGSEGV of Linux: Docker itself never sends these.
_CRASHES = frozenset({132, 134, 135, 136, 139})


@dataclass(frozen=True, slots=True)
class ContainerState:
    """What Docker says about a container after the run; all defaults when it says nothing."""

    status: str = ""
    oom_killed: bool = False
    exit_code: int = 0

    @property
    def crashed(self) -> bool:
        return self.exit_code in _CRASHES


def _inspect(docker_bin: str, container: str) -> ContainerState:
    state = "{{.State.Status}}|{{.State.OOMKilled}}|{{.State.ExitCode}}"
    found = run_docker(docker_bin, "inspect", "-f", state, container, timeout_s=5)
    if found is None or found.returncode != 0:
        return ContainerState()
    status, oom_killed, exit_code = found.stdout.strip().split("|")
    return ContainerState(status=status, oom_killed=oom_killed == "true", exit_code=int(exit_code))


@dataclass(frozen=True, slots=True)
class PairResult:
    """What the two containers left behind."""

    report: dict[str, Any] | None = None  # None: the judge did not write a (complete) report
    error: str | None = None  # Docker could not run the pair
    timed_out: bool = False  # the host stopped the pair, the judge did not finish in time
    judge: ContainerState = field(default_factory=ContainerState)
    student: ContainerState = field(default_factory=ContainerState)
    output: str = ""  # beginning of what the judge printed, for diagnostics


def _container_flags(
    name: str, owner: str, volume: str, runtime_dir: Path, *, memory_mb: int, cpus: float, pids_limit: int, hash_seed: int = 0
) -> list[str]:
    """Hardening shared by both containers."""
    return [
        "--name",
        name,
        "--label",
        "pygrader.managed=1",
        "--label",
        f"pygrader.owner={owner}",
        "--init",
        "--pull=never",
        "--log-driver=none",
        "--network=none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=64m",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--user",
        SANDBOX_USER,
        f"--memory={memory_mb}m",
        f"--memory-swap={memory_mb}m",
        f"--cpus={cpus}",
        f"--pids-limit={pids_limit}",
        "--ulimit",
        "fsize=10485760",
        "--ulimit",
        "nofile=256:256",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        f"PYTHONHASHSEED={hash_seed}",
        "-e",
        "HOME=/tmp",
        "-w",
        _SHARED_DIR,
        # Without nocopy Docker copies the mount point's owner from the image into the volume,
        # and with two containers starting at once that sometimes overrides uid= below.
        "-v",
        f"{volume}:{_SHARED_DIR}:rw,nocopy",
        "-v",
        f"{runtime_dir}:/opt/pygrader:ro",
    ]


def library_flags(libraries: Sequence[str]) -> list[str]:
    """What the libraries need, and an empty folder in place of each one that the task does not allow."""
    if not libraries:
        return []  # the base image has none of them
    flags = [
        "-e",
        "OPENBLAS_NUM_THREADS=1",  # otherwise numpy starts a thread for each core of the computer
        "-e",
        "MPLBACKEND=Agg",  # there is no screen
        "-e",
        "MPLCONFIGDIR=/tmp/matplotlib",
    ]
    for folder in hidden_folders(libraries):
        flags += ["--tmpfs", f"{_PACKAGES}/{folder}:ro,size=4k"]
    return flags


def _create_volume(docker_bin: str, name: str, owner: str) -> str | None:
    """Create the shared in-memory volume; return an error message on failure."""
    options = (
        f"size={SHARED_VOLUME_MB}m,uid={SANDBOX_UID},gid={SANDBOX_UID},mode=0700,nosuid,nodev,noexec"
    )
    made = run_docker(
        docker_bin,
        "volume",
        "create",
        "--label",
        "pygrader.managed=1",
        "--label",
        f"pygrader.owner={owner}",
        "--opt",
        "type=tmpfs",
        "--opt",
        "device=tmpfs",
        "--opt",
        f"o={options}",
        name,
        timeout_s=CONTAINER_START_GRACE_S,
    )
    if made is None:
        return "Docker did not create the shared volume"
    return None if made.returncode == 0 else f"Docker volume error: {made.stderr.strip()[:400]}"


def _stage_runtime(target: Path) -> None:
    """Copy the runtime with fixed modes: the checkout's own may keep the sandbox UID out."""
    target.mkdir()
    for name in RUNTIME_FILES:
        shutil.copyfile(RUNTIME_DIR / name, target / name)
        os.chmod(target / name, 0o644)
    os.chmod(target, 0o755)


def _feed(stream: IO[bytes] | None, data: bytes) -> None:
    if stream is None:
        return
    try:
        with stream:
            stream.write(data)
    except OSError:
        pass  # the container is already gone; its state tells why


def _drain_bounded(stream: IO[bytes] | None, out: bytearray) -> None:
    """Read a pipe to its end, keeping only the beginning."""
    if stream is None:
        return
    with stream:
        while chunk := stream.read(8192):
            out += chunk[: MAX_STREAM_BYTES - len(out)]


def _read_report(path: Path) -> dict[str, Any] | None:
    try:
        if path.stat().st_size > MAX_REPORT_BYTES:
            return None
        report = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None  # empty, or cut short because the judge was killed while writing it
    return report if isinstance(report, dict) else None


def run_pair(
    submission_dir: Path,
    judge_config: dict[str, Any],
    limits: TaskLimits,
    image: str,
    *,
    libraries: Sequence[str] = (),
    owner: str,
    docker_bin: str,
    hash_seed: int = 0,
) -> PairResult:
    """Start both containers, wait for the judge's report, and remove everything they used.

    ``judge_config`` goes to the judge's standard input, so the tests never lie on a disk or in a
    mount that the student's container could reach. With the usual ``hash_seed`` sets keep their order
    from run to run, and hash("a") is one on both sides. Another one is for the submission only.
    """
    tag = uuid.uuid4().hex
    judge, student, volume = (f"pygrader_{part}_{tag}" for part in ("judge", "student", "files"))
    # mkdtemp leaves run_dir at 0o700: Docker mounts what is in it directly, so other host users
    # can neither read the runtime of a run nor plant a report.
    run_dir = Path(tempfile.mkdtemp(prefix=f"{RUN_DIR_PREFIX}{os.getpid()}_"))
    process: subprocess.Popen[bytes] | None = None
    try:
        runtime_dir, report_file = run_dir / "runtime", run_dir / "report.json"
        _stage_runtime(runtime_dir)
        # A file and not a directory: whatever a submission makes the judge create there would
        # belong to SANDBOX_UID, and nobody here could remove it.
        report_file.touch()
        os.chmod(report_file, 0o666)
        error = _create_volume(docker_bin, volume, owner)
        if error is not None:
            return PairResult(error=error)
        judge_flags = _container_flags(
            judge, owner, volume, runtime_dir, memory_mb=JUDGE_MEMORY_MB, cpus=1.0, pids_limit=64
        )
        student_flags = _container_flags(
            student,
            owner,
            volume,
            runtime_dir,
            memory_mb=limits.memory_mb,
            cpus=limits.cpus,
            pids_limit=limits.pids_limit,
            hash_seed=hash_seed,
        )
        judge_flags += library_flags(libraries)
        student_flags += library_flags(libraries)
        config = {
            **judge_config,
            "budget_s": limits.timeout_s,
            "socket": _SOCKET,
            "files": _SHARED_DIR,
            "report": _REPORT,
        }
        output = bytearray()
        try:
            process = subprocess.Popen(
                [docker_bin, "run", "-i", *judge_flags, "-v", f"{report_file}:{_REPORT}:rw"]
                + [image, "python", "/opt/pygrader/pygrader_judge.py"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
        except OSError as exc:
            return PairResult(error=f"Failed to invoke Docker: {exc}")
        for target, args in (
            (_feed, (process.stdin, json.dumps(config).encode())),
            (_drain_bounded, (process.stdout, output)),
        ):
            threading.Thread(target=target, args=args, daemon=True).start()
        started = run_docker(
            docker_bin,
            "run",
            "-d",
            *student_flags,
            "-e",
            f"TMPDIR={_SHARED_DIR}",
            "-v",
            f"{submission_dir.resolve()}:/workspace/submission:ro",
            image,
            "python",
            "/opt/pygrader/pygrader_student.py",
            _SOCKET,
            "/workspace/submission",
            *student_args(libraries),
            timeout_s=CONTAINER_START_GRACE_S,
        )
        if started is None or started.returncode != 0:
            detail = "no answer" if started is None else started.stderr.strip()[:400]
            return PairResult(error=f"Docker did not start the submission's container: {detail}")
        timed_out = False
        try:
            process.wait(timeout=CONTAINER_START_GRACE_S + limits.timeout_s + JUDGE_OVERHEAD_S)
        except subprocess.TimeoutExpired:
            timed_out = True
        report = None if timed_out else _read_report(report_file)
        if report is not None and report.get("state") == "lost":
            # Its process is gone, so the container is stopping; only then is OOMKilled final.
            run_docker(docker_bin, "wait", student, timeout_s=5)
        return PairResult(
            report=report,
            timed_out=timed_out,
            judge=_inspect(docker_bin, judge),
            student=_inspect(docker_bin, student),
            output=bytes(output).decode("utf-8", "replace"),
        )
    finally:
        run_docker(docker_bin, "rm", "-f", judge, student, timeout_s=20)
        run_docker(docker_bin, "volume", "rm", "-f", volume, timeout_s=20)
        if process is not None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        cleanup_tree(run_dir)
