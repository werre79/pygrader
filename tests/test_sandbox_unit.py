"""Docker readiness and cleanup of what crashed runs left behind."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
from docker_fakes import FakeDocker

import pygrader.sandbox as sandbox_mod
from pygrader.config import Settings
from pygrader.libraries import read_lock
from pygrader.sandbox import (
    ImageInfo,
    check_docker_health,
    cleanup_orphan_containers,
    cleanup_orphan_run_dirs,
    inspect_image,
    sandbox_image,
)
from pygrader.tasks import InfraConfigError

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fake_docker(monkeypatch: pytest.MonkeyPatch) -> FakeDocker:
    fake = FakeDocker()
    monkeypatch.setattr(subprocess, "run", fake.run)
    return fake


def test_sandbox_uid_differs_from_host_user_and_root() -> None:
    assert sandbox_mod.SANDBOX_UID == 10001
    assert sandbox_mod.SANDBOX_UID not in (0, os.getuid())
    dockerfile = Path(__file__).resolve().parents[1] / "docker" / "cs1.Dockerfile"
    text = dockerfile.read_text(encoding="utf-8")
    assert "GRADER_UID=10001" in text and "USER ${GRADER_UID}:${GRADER_UID}" in text


def test_docker_health(fake_docker: FakeDocker) -> None:
    fake_docker.listed["info"] = "2"
    health = check_docker_health("docker", "img")
    assert (health.available, health.image_present, health.cgroup_version) == (True, True, "2")
    fake_docker.failing["image inspect"] = "No such image"
    assert check_docker_health("docker", "img").image_present is False


def _described(image_id: str, labels: dict[str, str] | None = None) -> dict[str, Any]:
    return {"Id": image_id, "Config": {"Labels": labels}}


def _settings(base_dir: Path) -> Settings:
    data = base_dir / "data"
    return Settings(base_dir, base_dir / "tasks", data, data / "pygrader.db", data / "runs")


def test_inspect_image(fake_docker: FakeDocker) -> None:
    fake_docker.images = {"plain": _described("sha256:1"), "libs": _described("sha256:2", {"pygrader.lock": "abc"})}
    assert inspect_image("docker", "plain") == ImageInfo("sha256:1", None)
    assert inspect_image("docker", "libs") == ImageInfo("sha256:2", "abc")
    assert inspect_image("docker", "other") is None


@pytest.mark.parametrize("lock", [None, "", "old"], ids=["no image", "no label", "another list"])
def test_missing_or_stale_library_image(fake_docker: FakeDocker, lock: str | None) -> None:
    fake_docker.images = {"pygrader-cs1:latest": _described("sha256:base")}
    if lock is not None:
        labels = {"pygrader.lock": lock} if lock else None
        fake_docker.images["pygrader-libs:latest"] = _described("sha256:libs", labels)
    text = "Образ з бібліотеками не зібрано. Виконайте `pygrader build-images`"
    with pytest.raises(InfraConfigError, match=re.escape(text)):
        sandbox_image(("numpy",), _settings(ROOT))
    assert sandbox_image((), _settings(ROOT)) == "sha256:base"  # the other tasks do not need it


def test_image_is_chosen_by_the_libraries_of_the_task(fake_docker: FakeDocker, tmp_path: Path) -> None:
    lock = read_lock(ROOT)
    assert lock is not None
    fake_docker.images = {
        "pygrader-cs1:latest": _described("sha256:base"),
        "pygrader-libs:latest": _described("sha256:libs", {"pygrader.lock": lock.fingerprint}),
    }
    assert sandbox_image((), _settings(ROOT)) == "sha256:base"
    assert sandbox_image(("numpy", "pandas"), _settings(ROOT)) == "sha256:libs"
    # PyGrader installed without ``docker/`` has nothing to compare the image with
    assert sandbox_image(("numpy",), _settings(tmp_path)) == "sha256:libs"


def test_missing_base_image_names_the_command(fake_docker: FakeDocker) -> None:
    fake_docker.images = {}
    with pytest.raises(InfraConfigError, match=r"не зібрано\. Виконайте `pygrader build-images`"):
        sandbox_image((), _settings(ROOT))


def test_docker_that_does_not_answer_is_not_a_missing_image(fake_docker: FakeDocker) -> None:
    fake_docker.failing["image inspect"] = "Cannot connect to the Docker daemon at unix:///var/run/docker.sock"
    for libraries in ((), ("numpy",)):
        with pytest.raises(InfraConfigError, match="Cannot connect to the Docker daemon"):
            sandbox_image(libraries, _settings(ROOT))


def test_cleanup_orphans_removes_containers_and_volumes_of_one_owner(fake_docker: FakeDocker) -> None:
    fake_docker.listed = {"ps": "cid_1\ncid_2", "volume ls": "vol_1"}
    assert cleanup_orphan_containers("docker", owner="web") == 3
    assert fake_docker.called("rm") == [["docker", "rm", "-f", "cid_1", "cid_2"]]
    assert fake_docker.called("volume", "rm") == [["docker", "volume", "rm", "-f", "vol_1"]]
    for listing in (*fake_docker.called("ps"), *fake_docker.called("volume", "ls")):
        assert {"label=pygrader.managed=1", "label=pygrader.owner=web"} <= set(listing)


def test_cleanup_orphans_without_docker_returns_zero(fake_docker: FakeDocker) -> None:
    fake_docker.failing = {"ps": "daemon is down", "volume ls": "daemon is down"}
    assert cleanup_orphan_containers("docker") == 0


def _make_run_dir(tmp_root: Path, name: str) -> Path:
    run_dir = tmp_root / name
    (run_dir / "report").mkdir(parents=True)
    (run_dir / "report" / "report.json").write_text("{}", encoding="utf-8")
    return run_dir


@pytest.mark.parametrize(
    ("name", "alive", "removed"),
    [
        ("pygrader_run_p999999_abc", False, 1),
        # A concurrent `pygrader check` (live PID other than ours) still uses its run dir.
        ("pygrader_run_p999999_abc", True, 0),
        # Startup runs before this process grades anything: a dir with our PID belongs to a
        # dead process whose PID was recycled (same rule as storage._owner_is_gone).
        (f"pygrader_run_p{os.getpid()}_abc", True, 1),
        ("pygrader_run_abc123", False, 0),
        ("other_dir", False, 0),
    ],
    ids=["dead", "live", "own-pid", "legacy-name", "foreign-name"],
)
def test_cleanup_orphan_run_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, alive: bool, removed: int
) -> None:
    run_dir = _make_run_dir(tmp_path, name)
    monkeypatch.setattr(sandbox_mod, "pid_is_alive", lambda _pid: alive)
    assert cleanup_orphan_run_dirs(tmp_root=tmp_path) == removed
    assert run_dir.exists() is not bool(removed)


def test_cleanup_orphan_run_dirs_missing_tmp_root_returns_zero(tmp_path: Path) -> None:
    assert cleanup_orphan_run_dirs(tmp_root=tmp_path / "missing") == 0


def test_cleanup_orphan_run_dirs_skips_files_symlinks_and_other_users_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # /tmp is world-writable: another local user may plant a name matching our pattern.
    scan_root = tmp_path / "scan"
    scan_root.mkdir()
    victim = _make_run_dir(tmp_path, "victim")
    (scan_root / "pygrader_run_p999998_link").symlink_to(victim, target_is_directory=True)
    (scan_root / "pygrader_run_p999997_file").write_text("x", encoding="utf-8")
    monkeypatch.setattr(sandbox_mod, "pid_is_alive", lambda _pid: False)
    assert cleanup_orphan_run_dirs(tmp_root=scan_root) == 0
    foreign = _make_run_dir(scan_root, "pygrader_run_p999999_abc")
    real_uid = os.getuid()
    monkeypatch.setattr(sandbox_mod.os, "getuid", lambda: real_uid + 1)
    assert cleanup_orphan_run_dirs(tmp_root=scan_root) == 0
    assert (victim / "report").is_dir() and (foreign / "report").is_dir()
