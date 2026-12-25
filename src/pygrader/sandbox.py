"""Hardened Docker sandbox runner: container limits, watchdog, cleanup, and verdicts."""

from __future__ import annotations

import os
import re
import secrets
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from pygrader.junit_report import check_report_dir_limits, parse_and_verify_junit
from pygrader.models import (
    HiddenSuiteResult,
    SuiteVerdict,
    TaskLimits,
    TestCaseResult,
    VisibleSuiteResult,
)
from pygrader.report_channel import MAX_CHANNEL_BYTES, parse_report_channel
from pygrader.suite_discovery import stage_tests_with_canary
from pygrader.utils import cleanup_tree, pid_is_alive, start_stopwatch

MAX_STREAM_BYTES = 64 * 1024
# The task wall-clock limit starts when Docker reports the container as started,
# so a cold Docker daemon is never charged to the student as a TIMEOUT.
TIMEOUT_MARGIN_S = 2.0  # JUnit write / interpreter teardown slack after timeout_s
CONTAINER_START_GRACE_S = 30.0  # budget for `docker run` to start the container (infra)

# Dedicated sandbox identity: must not match the host user (typically UID 1000) or root,
# so a container escape does not inherit ownership of the operator's files.
SANDBOX_UID = 10001
SANDBOX_USER = f"{SANDBOX_UID}:{SANDBOX_UID}"

# Run dir names carry the creating PID, so a later server start can tell dirs left by a
# crashed process from dirs a live concurrent process (e.g. `pygrader check`) still uses.
RUN_DIR_PREFIX = "pygrader_run_p"
# At most 9 digits: a larger number is no Linux PID (and would overflow os.kill).
RUN_DIR_RE = re.compile(rf"^{re.escape(RUN_DIR_PREFIX)}(\d{{1,9}})_")


@dataclass(slots=True)
class DockerHealth:
    """Host Docker daemon and student runtime image readiness status."""

    available: bool
    image_present: bool
    cgroup_version: str | None = None
    error: str | None = None


def check_docker_health(docker_bin: str, image: str) -> DockerHealth:
    """Verify Docker daemon responsiveness, cgroup version, and presence of the runtime image."""
    try:
        info = subprocess.run(
            [docker_bin, "info", "--format", "{{.CgroupVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return DockerHealth(available=False, image_present=False, error=str(exc))

    if info.returncode != 0:
        err = (info.stderr or info.stdout).strip() or f"docker info exited with {info.returncode}"
        return DockerHealth(available=False, image_present=False, error=err)

    cgroup_version = info.stdout.strip() or None
    try:
        inspect = subprocess.run(
            [docker_bin, "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return DockerHealth(
            available=True,
            image_present=False,
            cgroup_version=cgroup_version,
            error=str(exc),
        )

    if inspect.returncode != 0:
        err = (inspect.stderr or inspect.stdout).strip() or f"Missing Docker image {image}"
        return DockerHealth(
            available=True,
            image_present=False,
            cgroup_version=cgroup_version,
            error=err,
        )

    return DockerHealth(
        available=True,
        image_present=True,
        cgroup_version=cgroup_version,
        error=None,
    )


def run_docker(docker_bin: str, *args: str, timeout_s: float) -> subprocess.CompletedProcess[str] | None:
    """Run a short Docker command; ``None`` when Docker is missing or does not answer."""
    try:
        return subprocess.run(
            [docker_bin, *args], capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def cleanup_orphan_containers(docker_bin: str = "docker", owner: str = "web") -> int:
    """Force-remove leftover pygrader-managed containers for a given owner label."""
    try:
        ps = subprocess.run(
            [
                docker_bin,
                "ps",
                "-aq",
                "--filter",
                "label=pygrader.managed=1",
                "--filter",
                f"label=pygrader.owner={owner}",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 0

    if ps.returncode != 0:
        return 0
    ids = [line.strip() for line in ps.stdout.splitlines() if line.strip()]
    if not ids:
        return 0
    try:
        subprocess.run(
            [docker_bin, "rm", "-f", *ids],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 0
    return len(ids)

def _build_suite_result(
    verdict: SuiteVerdict,
    duration_ms: int,
    passed: int,
    total: int,
    cases: list[TestCaseResult],
    *,
    include_cases: bool,
) -> VisibleSuiteResult | HiddenSuiteResult:
    if include_cases:
        return VisibleSuiteResult(
            verdict=verdict,
            duration_ms=duration_ms,
            passed=passed,
            total=total,
            cases=cases,
        )
    return HiddenSuiteResult(
        verdict=verdict,
        duration_ms=duration_ms,
        passed=passed,
        total=total,
    )


def _drain_stream_bounded(stream: IO[bytes] | None, out: bytearray, limit: int) -> None:
    if stream is None:
        return
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                break
            if len(out) < limit:
                take = limit - len(out)
                out.extend(chunk[:take])
    finally:
        stream.close()


def _build_docker_cmd(
    docker_bin: str,
    image: str,
    container_name: str,
    owner: str,
    limits: TaskLimits,
    submission_dir: Path,
    staging_dir: Path,
    report_dir: Path,
    channel_dir: Path,
    channel_token: str,
) -> list[str]:
    return [
        docker_bin,
        "run",
        "--init",
        "--pull=never",
        "--log-driver=none",
        "--label",
        "pygrader.managed=1",
        "--label",
        f"pygrader.owner={owner}",
        "--name",
        container_name,
        "--network=none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=64m",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--user",
        SANDBOX_USER,
        f"--memory={limits.memory_mb}m",
        f"--memory-swap={limits.memory_mb}m",
        f"--cpus={limits.cpus}",
        f"--pids-limit={limits.pids_limit}",
        "--ulimit",
        "fsize=10485760",
        "--ulimit",
        "nofile=256:256",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "HOME=/tmp",
        "-e",
        "PYTHONPATH=/workspace/submission",
        "-e",
        f"PYGRADER_CHANNEL_TOKEN={channel_token}",
        "-w",
        "/workspace",
        "-v",
        f"{submission_dir}:/workspace/submission:ro",
        "-v",
        f"{staging_dir}:/workspace/tests:ro",
        "-v",
        f"{report_dir}:/workspace/report:rw",
        "-v",
        f"{channel_dir}:/workspace/channel:rw",
        image,
        "pytest",
        "/workspace/tests",
        "--junit-xml=/workspace/report/junit.xml",
        "--continue-on-collection-errors",
        "-p",
        "no:cacheprovider",
        # Trusted result channel: the host scores the suite from this plugin's live stream,
        # not from the student-writable junit.xml. The plugin is baked into the image.
        "-p",
        "pygrader_report_channel",
    ]


def _kill_container(docker_bin: str, container_name: str) -> None:
    try:
        subprocess.run(
            [docker_bin, "kill", container_name],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


def _run_helper_container(
    docker_bin: str,
    image: str,
    owner: str,
    command: list[str],
    *,
    mounts: tuple[str, ...] = (),
    timeout_s: int,
) -> subprocess.CompletedProcess[str] | None:
    """Run a short-lived labeled, resource-limited helper container; force-remove it on timeout."""
    name = f"pygrader_helper_{uuid.uuid4().hex}"
    cmd = [
        docker_bin,
        "run",
        "--rm",
        "--name",
        name,
        "--label",
        "pygrader.managed=1",
        "--label",
        f"pygrader.owner={owner}",
        "--pull=never",
        "--log-driver=none",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--memory=64m",
        "--pids-limit=16",
        "--user",
        SANDBOX_USER,
    ]
    for mount in mounts:
        cmd.extend(["-v", mount])
    cmd.extend([image, *command])
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        # Killing the docker CLI does not stop the container; remove it by name.
        _force_remove_container(docker_bin, name)
        return None
    except OSError:
        return None


def _cleanup_temp_dir(path: Path, docker_bin: str, image: str, *, owner: str = "cli") -> None:
    """Remove temporary sandbox directory, recovering chmod 000 entries via helper container if needed."""
    cleanup_tree(path, fallback_ignore_errors=False)
    if path.exists():
        report_dir = path / "report"
        if report_dir.exists():
            _run_helper_container(
                docker_bin,
                image,
                owner,
                [
                    "sh",
                    "-c",
                    # Files created by the sandbox UID can only be unlocked and removed by it.
                    "chmod -R u+rwx /workspace/report; find /workspace/report -mindepth 1 -delete",
                ],
                mounts=(f"{report_dir}:/workspace/report:rw",),
                timeout_s=10,
            )
        cleanup_tree(path, fallback_ignore_errors=True, retries=1)


def cleanup_orphan_run_dirs(
    docker_bin: str,
    image: str,
    *,
    tmp_root: Path | None = None,
    owner: str = "web",
) -> int:
    """Remove sandbox run dirs left by processes that died without cleanup (e.g. SIGKILL).

    A dir is orphaned when the PID in its name no longer runs or equals ours: this runs at
    server startup, before this process creates any run dir, so a match is a recycled PID
    (same rule as ``storage._owner_is_gone``). Dirs without the PID marker (older versions),
    symlinks, dirs of other users and other entries are left alone.
    Returns the number of dirs removed; never raises OSError.
    """
    root = tmp_root if tmp_root is not None else Path(tempfile.gettempdir())
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return 0
    own_pid = os.getpid()
    own_uid = os.getuid()
    removed = 0
    for entry in entries:
        match = RUN_DIR_RE.match(entry.name)
        if match is None:
            continue
        try:
            entry_stat = entry.lstat()
        except OSError:
            continue
        # The temp root is world-writable: only real dirs we own (as mkdtemp creates them)
        # count, never a symlink or a look-alike planted by another local user.
        if not stat.S_ISDIR(entry_stat.st_mode) or entry_stat.st_uid != own_uid:
            continue
        pid = int(match.group(1))
        if pid != own_pid and pid_is_alive(pid):
            continue
        try:
            _cleanup_temp_dir(entry, docker_bin, image, owner=owner)
        except OSError:
            continue
        if not entry.exists():
            removed += 1
    return removed


@dataclass(slots=True)
class _ContainerState:
    oom_killed: bool = False
    inspect_ok: bool = False
    has_state_details: bool = False
    status: str = ""
    error: str = ""
    started_at: str = ""


def _inspect_container_state(docker_bin: str, container_name: str) -> _ContainerState:
    try:
        proc = subprocess.run(
            [
                docker_bin,
                "inspect",
                "-f",
                "{{.State.OOMKilled}}|{{.State.Status}}|{{.State.Error}}|{{.State.StartedAt}}",
                container_name,
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return _ContainerState()
    if proc.returncode != 0:
        return _ContainerState()
    raw = proc.stdout.strip()
    parts = raw.split("|", 3)
    if len(parts) == 4:
        oom_raw, status, err, started_at = parts
        return _ContainerState(
            oom_killed=oom_raw.strip().lower() == "true",
            inspect_ok=True,
            has_state_details=True,
            status=status.strip().lower(),
            error=err.strip(),
            started_at=started_at.strip(),
        )
    return _ContainerState(
        oom_killed=raw.lower() == "true",
        inspect_ok=True,
        has_state_details=False,
    )


def _force_remove_container(docker_bin: str, container_name: str) -> None:
    try:
        subprocess.run(
            [docker_bin, "rm", "-f", container_name],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


def _container_has_started(docker_bin: str, container_name: str) -> bool:
    """Whether Docker has moved the container past ``created`` (running or already exited)."""
    state = _inspect_container_state(docker_bin, container_name)
    return state.has_state_details and state.status not in ("", "created")


@dataclass(slots=True)
class _ContainerExecution:
    returncode: int | None
    timed_out: bool
    watchdog_err: str | None
    container_state: _ContainerState
    stdout_bytes: bytes
    stderr_bytes: bytes
    channel_bytes: bytes = b""
    channel_overflow: bool = False


def _drain_channel_fd(fd: int, buf: bytearray, cap: int) -> bool:
    """Non-blocking read of all currently buffered FIFO bytes. Returns True on overflow.

    The host holds the read end open the whole run, so ``b""`` only means "nothing buffered
    right now"; the loop and a final drain after container exit together capture every event.
    Reading continues past ``cap`` (discarding) so a flooding writer cannot block on a full pipe.
    """
    if fd < 0:
        return False
    overflow = False
    while True:
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            break
        except OSError:
            break
        if not chunk:
            break
        if len(buf) < cap:
            buf.extend(chunk[: cap - len(buf)])
        if len(buf) >= cap:
            overflow = True
    return overflow


def _run_container_with_watchdog(
    cmd: list[str],
    *,
    docker_bin: str,
    container_name: str,
    report_dir: Path,
    timeout_s: int,
    channel_read_fd: int = -1,
) -> _ContainerExecution | str:
    """Spawn Docker container, stream-drain outputs, and enforce wall/report-dir limits."""
    stdout_buf = bytearray()
    stderr_buf = bytearray()
    channel_buf = bytearray()
    channel_overflow = False
    timed_out = False
    watchdog_err: str | None = None
    container_state = _ContainerState()
    returncode: int | None = None
    start_err: str | None = None

    try:
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as exc:
            return f"Failed to invoke Docker: {exc}"

        t_out = threading.Thread(
            target=_drain_stream_bounded,
            args=(proc.stdout, stdout_buf, MAX_STREAM_BYTES),
            daemon=True,
        )
        t_err = threading.Thread(
            target=_drain_stream_bounded,
            args=(proc.stderr, stderr_buf, MAX_STREAM_BYTES),
            daemon=True,
        )
        t_out.start()
        t_err.start()

        spawned = time.monotonic()
        deadline: float | None = None  # set once the container has actually started
        while proc.poll() is None:
            if _drain_channel_fd(channel_read_fd, channel_buf, MAX_CHANNEL_BYTES):
                channel_overflow = True
            watchdog_err = check_report_dir_limits(report_dir)
            if watchdog_err is not None:
                _kill_container(docker_bin, container_name)
                break
            now = time.monotonic()
            if deadline is None:
                if _container_has_started(docker_bin, container_name):
                    deadline = now + timeout_s + TIMEOUT_MARGIN_S
                elif now - spawned >= CONTAINER_START_GRACE_S:
                    start_err = (
                        f"Docker container did not start within {CONTAINER_START_GRACE_S:.0f}s"
                    )
                    _kill_container(docker_bin, container_name)
                    break
            elif now >= deadline:
                timed_out = True
                _kill_container(docker_bin, container_name)
                break
            time.sleep(0.2)

        try:
            returncode = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            returncode = proc.wait(timeout=5)

        t_out.join(timeout=2)
        t_err.join(timeout=2)
        # Final drain after exit: all events the plugin wrote are now buffered in the FIFO.
        if _drain_channel_fd(channel_read_fd, channel_buf, MAX_CHANNEL_BYTES):
            channel_overflow = True

        if watchdog_err is None and not timed_out and start_err is None:
            # Inspect cgroup/runtime state before rm -f deletes container metadata (hence no --rm).
            container_state = _inspect_container_state(docker_bin, container_name)
    finally:
        _force_remove_container(docker_bin, container_name)

    if start_err is not None:
        return start_err
    return _ContainerExecution(
        returncode=returncode,
        timed_out=timed_out,
        watchdog_err=watchdog_err,
        container_state=container_state,
        stdout_bytes=bytes(stdout_buf),
        stderr_bytes=bytes(stderr_buf),
        channel_bytes=bytes(channel_buf),
        channel_overflow=channel_overflow,
    )


def _probe_image_pytest(docker_bin: str, image: str, *, owner: str = "cli") -> bool:
    """Verify whether the runtime image itself can execute pytest without student mounts."""
    proc = _run_helper_container(docker_bin, image, owner, ["pytest", "--version"], timeout_s=5)
    return proc is not None and proc.returncode == 0


def _is_runtime_infra_failure(
    execution: _ContainerExecution,
    stderr_text: str,
    *,
    docker_bin: str,
    image: str,
    owner: str = "cli",
) -> bool:
    """Distinguish container startup/exec failure from student os._exit(125/126/127)."""
    state = execution.container_state
    if not state.inspect_ok:
        return True
    if state.has_state_details and (
        state.status != "exited"
        or bool(state.error)
        or state.started_at.startswith("0001-01-01")
    ):
        return True
    if (
        execution.returncode in (126, 127)
        and not execution.stdout_bytes
        and stderr_text.lstrip().startswith("[FATAL tini (")
    ):
        # Confirm via clean unmounted image probe so student sitecustomize.py/pytest.py
        # cannot spoof tini's startup error into an unearned INFRA_ERROR.
        return not _probe_image_pytest(docker_bin, image, owner=owner)
    return False


def run_sandboxed_pytest(
    submission_dir: Path,
    tests_dir: Path,
    limits: TaskLimits,
    image: str,
    *,
    include_cases: bool,
    owner: str = "cli",
    docker_bin: str = "docker",
) -> tuple[VisibleSuiteResult | HiddenSuiteResult, str | None]:
    """Execute one pytest suite inside a hardened non-networked Docker container."""
    elapsed_ms = start_stopwatch(clock=time.monotonic)

    tmp_path = Path(tempfile.mkdtemp(prefix=f"{RUN_DIR_PREFIX}{os.getpid()}_"))
    channel_read_fd = -1
    try:
        staging_dir = tmp_path / "tests"
        report_dir = tmp_path / "report"
        report_dir.mkdir(parents=True, exist_ok=True)
        # mkdtemp leaves tmp_path at 0o700: Docker bind-mounts the subdirectories directly, so
        # the container never traverses it, while other host users cannot read staged hidden
        # tests or plant a junit.xml. Only the mounted report_dir must be writable by SANDBOX_UID.
        os.chmod(report_dir, 0o777)

        # Trusted result channel: a SEPARATE mount from the report dir, because
        # check_report_dir_limits rejects a FIFO (a non-regular file) there. The host opens the
        # read end before `docker run`, so the plugin's blocking open never waits and the fd
        # predates the container; a later unlink/replace by the student cannot revoke events the
        # host already consumed (fail-closed: too few events -> SANDBOX_ERROR).
        channel_dir = tmp_path / "channel"
        channel_dir.mkdir(parents=True, exist_ok=True)
        # 0o755, NOT world-writable: the FIFO below is 0o666 so SANDBOX_UID can open it for
        # writing (a file permission), but the dir stays host-owned and non-writable, so the
        # submission cannot create its own files here and exhaust the host tmpfs backing it.
        os.chmod(channel_dir, 0o755)
        channel_path = channel_dir / "events"
        os.mkfifo(channel_path, 0o666)
        os.chmod(channel_path, 0o666)  # defeat umask so SANDBOX_UID can open it for writing
        channel_token = secrets.token_hex(16)
        channel_read_fd = os.open(channel_path, os.O_RDONLY | os.O_NONBLOCK)

        try:
            expected_names, canary_name = stage_tests_with_canary(tests_dir, staging_dir)
        except (ValueError, OSError, UnicodeDecodeError, SyntaxError) as exc:
            return (
                _build_suite_result(
                    "INFRA_ERROR", elapsed_ms(), 0, 0, [], include_cases=include_cases
                ),
                f"Test suite validation failed: {exc}",
            )

        total_expected = len(expected_names)
        container_name = f"pygrader_{uuid.uuid4().hex}"
        cmd = _build_docker_cmd(
            docker_bin,
            image,
            container_name,
            owner,
            limits,
            submission_dir.resolve(),
            staging_dir,
            report_dir,
            channel_dir,
            channel_token,
        )

        outcome = _run_container_with_watchdog(
            cmd,
            docker_bin=docker_bin,
            container_name=container_name,
            report_dir=report_dir,
            timeout_s=limits.timeout_s,
            channel_read_fd=channel_read_fd,
        )
        if isinstance(outcome, str):
            return (
                _build_suite_result(
                    "INFRA_ERROR", elapsed_ms(), 0, total_expected, [], include_cases=include_cases
                ),
                outcome,
            )

        if outcome.watchdog_err is not None:
            return (
                _build_suite_result(
                    "SANDBOX_ERROR",
                    elapsed_ms(),
                    0,
                    total_expected,
                    [],
                    include_cases=include_cases,
                ),
                outcome.watchdog_err,
            )

        if outcome.timed_out:
            return (
                _build_suite_result(
                    "TIMEOUT", elapsed_ms(), 0, total_expected, [], include_cases=include_cases
                ),
                f"Execution timed out after {limits.timeout_s}s",
            )

        dir_err = check_report_dir_limits(report_dir)
        if dir_err is not None:
            return (
                _build_suite_result(
                    "SANDBOX_ERROR",
                    elapsed_ms(),
                    0,
                    total_expected,
                    [],
                    include_cases=include_cases,
                ),
                dir_err,
            )

        if outcome.container_state.oom_killed:
            return (
                _build_suite_result(
                    "OOM_KILLED",
                    elapsed_ms(),
                    0,
                    total_expected,
                    [],
                    include_cases=include_cases,
                ),
                f"Execution exceeded memory limit ({limits.memory_mb} MiB)",
            )

        junit_path = report_dir / "junit.xml"
        if not junit_path.exists() and outcome.returncode in (125, 126, 127):
            stderr_text = outcome.stderr_bytes.decode("utf-8", errors="replace").strip()[:400]
            if _is_runtime_infra_failure(
                outcome,
                stderr_text,
                docker_bin=docker_bin,
                image=image,
                owner=owner,
            ):
                infra_msg = (
                    stderr_text
                    if (
                        include_cases
                        or not outcome.container_state.inspect_ok
                        or stderr_text.lstrip().startswith(("docker:", "[FATAL tini ("))
                    )
                    else ""
                )
                return (
                    _build_suite_result(
                        "INFRA_ERROR",
                        elapsed_ms(),
                        0,
                        total_expected,
                        [],
                        include_cases=include_cases,
                    ),
                    infra_msg
                    or f"Docker runtime failed to execute container (exit {outcome.returncode})",
                )
            return (
                _build_suite_result(
                    "SANDBOX_ERROR",
                    elapsed_ms(),
                    0,
                    total_expected,
                    [],
                    include_cases=include_cases,
                ),
                f"Execution aborted abnormally without JUnit report (exit {outcome.returncode})",
            )

        def _sandbox_error(reason: str) -> tuple[VisibleSuiteResult | HiddenSuiteResult, str]:
            return (
                _build_suite_result(
                    "SANDBOX_ERROR", elapsed_ms(), 0, total_expected, [], include_cases=include_cases
                ),
                reason,
            )

        # The verdict is computed from the trusted live stream, never from the student-writable
        # junit.xml. The file is still fully verified and must corroborate the stream's pass
        # count, so an atexit/post-finalization rewrite of junit.xml now contradicts the stream.
        if outcome.channel_overflow:
            return _sandbox_error("Result channel exceeded size limit")
        channel = parse_report_channel(
            outcome.channel_bytes, expected_names, canary_name, channel_token
        )
        if not channel.ok:
            return _sandbox_error(channel.error or "Result channel verification failed")

        verdict, file_passed, total, cases, reason = parse_and_verify_junit(
            junit_path,
            expected_names,
            canary_name,
            include_cases=include_cases,
        )
        if verdict != "OK":
            return (
                _build_suite_result(
                    verdict, elapsed_ms(), 0, total, [], include_cases=include_cases
                ),
                reason,
            )
        if channel.passed != file_passed:
            return _sandbox_error("Live result stream and JUnit report disagree")

        return (
            _build_suite_result(
                "OK", elapsed_ms(), channel.passed, total, cases, include_cases=include_cases
            ),
            None,
        )
    finally:
        if channel_read_fd >= 0:
            try:
                os.close(channel_read_fd)
            except OSError:
                pass
        _cleanup_temp_dir(tmp_path, docker_bin, image, owner=owner)
