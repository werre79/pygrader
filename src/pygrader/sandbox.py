"""Docker as the sandbox: readiness checks and removal of what crashed runs left behind."""

from __future__ import annotations

import os
import re
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from pygrader.utils import cleanup_tree, pid_is_alive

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
    """Force-remove leftover pygrader containers and volumes of a given owner label."""
    labels = ["--filter", "label=pygrader.managed=1", "--filter", f"label=pygrader.owner={owner}"]
    removed = 0
    for listing, removal in (
        (["ps", "-aq", *labels], ["rm", "-f"]),
        (["volume", "ls", "-q", *labels], ["volume", "rm", "-f"]),
    ):
        found = run_docker(docker_bin, *listing, timeout_s=10)
        names = found.stdout.split() if found is not None and found.returncode == 0 else []
        if names and run_docker(docker_bin, *removal, *names, timeout_s=15) is not None:
            removed += len(names)
    return removed


def cleanup_orphan_run_dirs(*, tmp_root: Path | None = None) -> int:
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
        cleanup_tree(entry)
        if not entry.exists():
            removed += 1
    return removed
