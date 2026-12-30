"""``run_pair`` with a fake Docker: flags, mounts, failures and cleanup."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from docker_fakes import CRASHED, EXITED, OOM_KILLED, FakeDocker, ok_report

from pygrader import container_pair
from pygrader.container_pair import ContainerState, PairResult, library_flags, run_pair
from pygrader.models import TaskLimits
from pygrader.sandbox import RUN_DIR_RE, SANDBOX_USER

LIMITS = TaskLimits(timeout_s=7, memory_mb=128, cpus=0.5, pids_limit=32)


@pytest.fixture
def fake_docker(monkeypatch: pytest.MonkeyPatch) -> FakeDocker:
    fake = FakeDocker()
    monkeypatch.setattr(subprocess, "Popen", fake.popen)
    monkeypatch.setattr(subprocess, "run", fake.run)
    return fake


@pytest.fixture
def staged_submission(tmp_path: Path) -> Path:
    submission = tmp_path / "sub"
    submission.mkdir()
    (submission / "solution.py").write_text("x = 1\n", encoding="utf-8")
    return submission


def _run(submission: Path, libraries: tuple[str, ...] = ()) -> PairResult:
    config = {"tests": {"test_a.py": "eA=="}}
    return run_pair(submission, config, LIMITS, "img", libraries=libraries, owner="cli", docker_bin="docker")


def _assert_nothing_left(docker: FakeDocker) -> None:
    """Both containers, the volume and the run dir of this run are gone."""
    names = [cmd[cmd.index("--name") + 1] for cmd in docker.called("run")]
    removed = [name for cmd in docker.called("rm", "-f") for name in cmd[3:]]
    assert set(names) <= set(removed)
    created = {cmd[-1] for cmd in docker.called("volume", "create")}
    assert created == {name for cmd in docker.called("volume", "rm") for name in cmd[4:]}
    assert docker.run_dir is None or not docker.run_dir.exists()


def test_both_containers_are_hardened_and_share_only_one_volume(
    staged_submission: Path, fake_docker: FakeDocker
) -> None:
    result = _run(staged_submission)

    assert result.report == ok_report() and result.error is None and not result.timed_out
    judge, student = fake_docker.called("run")
    for cmd in (judge, student):
        for flag in (
            "--init",
            "--pull=never",
            "--log-driver=none",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "/tmp:rw,noexec,nosuid,nodev,size=64m",
            "fsize=10485760",
            "nofile=256:256",
            "PYTHONHASHSEED=0",
            "pygrader.managed=1",
            "pygrader.owner=cli",
        ):
            assert flag in cmd, flag
        assert cmd[cmd.index("--user") + 1] == SANDBOX_USER
    assert {"--memory=128m", "--memory-swap=128m", "--cpus=0.5", "--pids-limit=32"} <= set(student)
    assert {"--memory=512m", "--memory-swap=512m"} <= set(judge)

    judge_mounts, student_mounts = fake_docker.mounts(judge), fake_docker.mounts(student)
    volume = fake_docker.called("volume", "create")[0][-1]
    assert judge_mounts["/workspace/files"] == student_mounts["/workspace/files"] == (volume, "rw,nocopy")
    assert judge_mounts.keys() == {"/workspace/files", "/opt/pygrader", "/workspace/report.json"}
    assert student_mounts.keys() == {"/workspace/files", "/opt/pygrader", "/workspace/submission"}
    assert student_mounts["/workspace/submission"] == (str(staged_submission), "ro")
    assert judge_mounts["/opt/pygrader"][1] == "ro"


def test_hash_seed_is_for_the_program_only(staged_submission: Path, fake_docker: FakeDocker) -> None:
    """Another order of sets shows a reference that depends on it. The data has to stay the same."""
    run_pair(staged_submission, {}, LIMITS, "img", owner="cli", docker_bin="docker", hash_seed=1)
    judge, student = fake_docker.called("run")
    assert "PYTHONHASHSEED=0" in judge and "PYTHONHASHSEED=1" not in judge
    assert "PYTHONHASHSEED=1" in student and "PYTHONHASHSEED=0" not in student


def test_library_flags() -> None:
    assert library_flags(()) == []
    flags = library_flags(("numpy", "matplotlib"))
    covered = [flag for flag in flags if "site-packages" in flag]
    assert [flag.partition(":")[0].rpartition("/")[2] for flag in covered] == ["pandas", "scipy", "scipy.libs"]
    assert all(flag.endswith(":ro,size=4k") for flag in covered)
    assert {"OPENBLAS_NUM_THREADS=1", "MPLBACKEND=Agg", "MPLCONFIGDIR=/tmp/matplotlib"} <= set(flags)


def test_both_containers_get_the_libraries(staged_submission: Path, fake_docker: FakeDocker) -> None:
    libraries = ("numpy", "pandas")
    _run(staged_submission, libraries)
    judge, student = fake_docker.called("run")
    for cmd in (judge, student):
        assert all(flag in cmd for flag in library_flags(libraries))
    allowed, hidden = student[-2:]
    assert allowed == "numpy,pandas"
    assert {"scipy", "matplotlib", "pylab", "PIL"} <= set(hidden.split(",")) and "pandas" not in hidden.split(",")


def test_tests_reach_the_judge_only_through_its_standard_input(
    staged_submission: Path, fake_docker: FakeDocker
) -> None:
    _run(staged_submission)
    assert fake_docker.config["tests"] == {"test_a.py": "eA=="}
    assert fake_docker.config["budget_s"] == LIMITS.timeout_s
    assert not any("eA==" in token for cmd in fake_docker.commands for token in cmd)
    assert fake_docker.run_dir_mode == 0o700


def test_shared_volume_is_small_private_and_not_executable(
    staged_submission: Path, fake_docker: FakeDocker
) -> None:
    _run(staged_submission)
    (create,) = fake_docker.called("volume", "create")
    assert "type=tmpfs" in create and "pygrader.managed=1" in create and "pygrader.owner=cli" in create
    assert "o=size=32m,uid=10001,gid=10001,mode=0700,nosuid,nodev,noexec" in create
    _assert_nothing_left(fake_docker)


@pytest.mark.parametrize("report", [None, b"", b'{"state": "ok"', b"[1]", b"\xff\xfe"])
def test_missing_or_broken_report_is_none(
    staged_submission: Path, fake_docker: FakeDocker, report: bytes | None
) -> None:
    fake_docker.report, fake_docker.judge_state, fake_docker.output = report, OOM_KILLED, b"Killed\n"
    result = _run(staged_submission)
    assert result == PairResult(
        judge=ContainerState("exited", oom_killed=True, exit_code=137), student=ContainerState("exited"), output="Killed\n"
    )
    _assert_nothing_left(fake_docker)


def test_huge_report_is_not_read(
    staged_submission: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(container_pair, "MAX_REPORT_BYTES", 10)
    assert _run(staged_submission).report is None


def test_lost_submission_is_inspected_after_its_container_stopped(
    staged_submission: Path, fake_docker: FakeDocker
) -> None:
    fake_docker.report, fake_docker.student_state = ok_report(state="lost"), OOM_KILLED
    assert _run(staged_submission).student == ContainerState("exited", oom_killed=True, exit_code=137)
    verbs = [cmd[1] for cmd in fake_docker.commands]
    assert verbs.index("wait") < verbs.index("inspect")


def test_crash_of_the_judge_is_seen(staged_submission: Path, fake_docker: FakeDocker) -> None:
    fake_docker.report, fake_docker.judge_state = None, CRASHED
    assert _run(staged_submission).judge == ContainerState("exited", exit_code=139)


@pytest.mark.parametrize(("verb", "containers"), [("volume create", 0), ("run", 2)])
def test_docker_failure_is_reported_and_cleaned(
    staged_submission: Path, fake_docker: FakeDocker, verb: str, containers: int
) -> None:
    fake_docker.failing[verb] = "no space left on device"
    result = _run(staged_submission)
    assert result.report is None
    assert result.error is not None and "no space left on device" in result.error
    assert len(fake_docker.called("run")) == containers
    _assert_nothing_left(fake_docker)


def test_missing_docker_binary_is_an_error_not_a_crash(
    staged_submission: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_docker(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError("docker")

    monkeypatch.setattr(subprocess, "run", no_docker)
    monkeypatch.setattr(subprocess, "Popen", no_docker)
    assert _run(staged_submission).error is not None


def test_judge_that_never_finishes_is_stopped(staged_submission: Path, fake_docker: FakeDocker) -> None:
    fake_docker.judge_hangs, fake_docker.judge_state = True, "running|false|0"
    result = _run(staged_submission)
    assert result.timed_out and result.report is None
    assert result.judge == ContainerState("running")
    _assert_nothing_left(fake_docker)


def test_judge_output_is_bounded(
    staged_submission: Path, fake_docker: FakeDocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(container_pair, "MAX_STREAM_BYTES", 10_000)
    fake_docker.output = b"x" * 50_000
    assert len(_run(staged_submission).output) <= 10_000


def test_runtime_files_are_readable_by_the_sandbox_uid(tmp_path: Path) -> None:
    container_pair._stage_runtime(tmp_path / "runtime")
    assert (tmp_path / "runtime").stat().st_mode & 0o777 == 0o755
    files = sorted((tmp_path / "runtime").iterdir())
    names = [file.stem.removeprefix("pygrader_") for file in files]
    assert names == [
        "answers", "arrays", "edges", "judge", "libraries", "places", "proxies", "random", "replaced", "student", "tables", "wire",
    ]  # fmt: skip
    assert {file.stat().st_mode & 0o777 for file in files} == {0o644}


def test_run_dir_name_carries_pid(
    staged_submission: Path, fake_docker: FakeDocker
) -> None:
    _run(staged_submission)
    assert fake_docker.run_dir is not None
    match = RUN_DIR_RE.match(fake_docker.run_dir.name)
    assert match is not None and int(match.group(1)) == os.getpid()
    assert fake_docker.judge_state == EXITED
