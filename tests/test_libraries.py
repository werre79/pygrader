"""The libraries a task may use: their list, their versions and the image that has them."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest

from pygrader import cli
from pygrader.config import Settings
from pygrader.libraries import (
    LIBRARIES,
    complete,
    hidden_folders,
    hidden_modules,
    read_lock,
)

ROOT = Path(__file__).resolve().parents[1]


def test_complete_sorts_drops_repeats_and_adds_numpy() -> None:
    assert complete([]) == ()
    assert complete(["matplotlib", "pandas", "pandas"]) == ("numpy", "pandas", "matplotlib")
    with pytest.raises(ValueError, match="torch"):
        complete(["numpy", "torch"])


def test_what_is_hidden() -> None:
    assert hidden_modules(LIBRARIES) == hidden_folders(LIBRARIES) == ()
    only_numpy = set(hidden_modules(("numpy",)))
    assert {"pandas", "scipy", "matplotlib", "mpl_toolkits", "pylab", "PIL", "dateutil"} <= only_numpy
    assert not only_numpy & {"numpy", "tzdata", "packaging", "pytest"}
    assert hidden_folders(("numpy", "matplotlib")) == ("pandas", "scipy", "scipy.libs")
    assert "dateutil" not in hidden_folders(("numpy", "pandas"))
    assert "pylab" not in hidden_folders(("numpy",))  # a file, not a folder


def test_lock_names_the_versions() -> None:
    lock = read_lock(ROOT)
    assert lock is not None
    assert lock.versions == {"numpy": "2.5.5", "pandas": "3.1.2", "scipy": "1.18.1", "matplotlib": "3.11.2"}
    assert lock.fingerprint == hashlib.sha256((ROOT / "docker" / "libs.lock").read_bytes()).hexdigest()


def test_lock_is_missing_in_an_installed_package(tmp_path: Path) -> None:
    assert read_lock(tmp_path) is None


def test_list_for_the_lock_names_the_same_versions() -> None:
    lines = (ROOT / "docker" / "libs.in").read_text(encoding="utf-8").splitlines()
    wanted = dict(line.split("==") for line in lines if line and not line.startswith("#"))
    lock = read_lock(ROOT)
    assert lock is not None and wanted == lock.versions


class _Builds:
    """Records ``docker build`` commands; the image named in ``failing`` cannot be built."""

    def __init__(self, failing: str = "") -> None:
        self.commands: list[list[str]] = []
        self._failing = failing

    def run(self, cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        self.commands.append(cmd)
        failed = self._failing and cmd[cmd.index("-t") + 1].startswith(self._failing)
        return subprocess.CompletedProcess(cmd, 7 if failed else 0)


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    data = tmp_path / "data"
    found = Settings(ROOT, ROOT / "tasks", data, data / "pygrader.db", data / "runs")
    monkeypatch.setattr(cli, "get_settings", lambda: found)
    return found


def _build(monkeypatch: pytest.MonkeyPatch, builds: _Builds, *args: str) -> int:
    monkeypatch.setattr(cli.subprocess, "run", builds.run)
    return cli.main(["build-images", *args])


def test_build_images_builds_both(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    builds = _Builds()
    assert _build(monkeypatch, builds) == 0
    base, libs = builds.commands
    docker = ROOT / "docker"
    assert base == ["docker", "build", "-f", str(docker / "cs1.Dockerfile"), "-t", "pygrader-cs1:latest", str(ROOT)]
    assert libs[:4] == ["docker", "build", "-f", str(docker / "libs.Dockerfile")]
    fingerprint = hashlib.sha256((docker / "libs.lock").read_bytes()).hexdigest()
    extra = ["--build-arg", "BASE=pygrader-cs1:latest", "--label", f"pygrader.lock={fingerprint}"]
    assert libs[4:] == [*extra, "-t", "pygrader-libs:latest", str(ROOT)]


@pytest.mark.parametrize(("profile", "image"), [("cs1", "pygrader-cs1:latest"), ("libs", "pygrader-libs:latest")])
def test_build_images_builds_one(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, profile: str, image: str
) -> None:
    builds = _Builds()
    assert _build(monkeypatch, builds, "--profile", profile) == 0
    assert [cmd[cmd.index("-t") + 1] for cmd in builds.commands] == [image]


def test_failed_library_image_leaves_the_base_image(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    builds = _Builds(failing="pygrader-libs")
    assert _build(monkeypatch, builds) == 7
    assert len(builds.commands) == 2
    assert "The base image is ready" in capsys.readouterr().err


def test_failed_base_image_stops_the_build(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    builds = _Builds(failing="pygrader-cs1")
    assert _build(monkeypatch, builds) == 7
    assert len(builds.commands) == 1
    assert "The base image is ready" not in capsys.readouterr().err


@pytest.mark.integration
def test_library_image_has_exactly_the_locked_versions() -> None:
    lock = read_lock(ROOT)
    assert lock is not None
    code = f"import importlib.metadata as m; print(*(m.version(name) for name in {LIBRARIES}))"
    run = ["docker", "run", "--rm", "--network=none", "pygrader-libs:latest", "python", "-c", code]
    done = subprocess.run(run, capture_output=True, text=True, timeout=60, check=False)
    assert done.stdout.split() == [lock.versions[name] for name in LIBRARIES], done.stderr
