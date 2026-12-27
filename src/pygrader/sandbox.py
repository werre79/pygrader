"""Docker as the sandbox: readiness checks and removal of what crashed runs left behind."""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pygrader.libraries import LOCK_LABEL, read_lock
from pygrader.tasks import InfraConfigError
from pygrader.utils import cleanup_tree, pid_is_alive

if TYPE_CHECKING:
    from pygrader.config import Settings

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


@dataclass(frozen=True, slots=True)
class ImageInfo:
    """A Docker image of this computer, and the fingerprint of the library list it was built from."""

    id: str
    lock: str | None


def inspect_image(docker_bin: str, image: str) -> ImageInfo | None:
    """``None`` when there is no such image; InfraConfigError when Docker cannot say."""
    found = run_docker(docker_bin, "image", "inspect", image, timeout_s=5)
    if found is None:
        raise InfraConfigError("Docker does not answer")
    if found.returncode != 0:
        if "no such image" in found.stderr.lower():
            return None
        raise InfraConfigError(f"Docker error: {found.stderr.strip()[:400]}")
    # The whole description: a template that asks for a label fails on an image without labels.
    description = json.loads(found.stdout)[0]
    return ImageInfo(description["Id"], (description["Config"].get("Labels") or {}).get(LOCK_LABEL))


def sandbox_image(libraries: Sequence[str], settings: Settings) -> str:
    """The id of the image for a task with these libraries; both containers run exactly this image."""
    if not libraries:
        base = inspect_image(settings.docker_bin, settings.cs1_image)
        if base is None:
            raise InfraConfigError("Образ для перевірки не зібрано. Виконайте `pygrader build-images`")
        return base.id
    image, lock = inspect_image(settings.docker_bin, settings.libs_image), read_lock(settings.base_dir)
    if image is None or (lock is not None and image.lock != lock.fingerprint):
        raise InfraConfigError("Образ з бібліотеками не зібрано. Виконайте `pygrader build-images`")
    return image.id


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
