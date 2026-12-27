"""The code of a submission: what stays on the disk, for how long, and who may read it."""

from __future__ import annotations

import base64
import io
import json
import os
import sqlite3
import zipfile
from collections.abc import Callable, Iterator
from concurrent.futures import Executor, Future
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_admin import PASSWORD, create_demo, login
from test_grader_and_cli import _make_settings as _settings_with_own_tasks
from test_grader_and_cli import _ok_hidden, _ok_visible, _valid_solution_code
from test_web import _DeferredExecutor, _healthy, _seed_result

from pygrader import cli, grader
from pygrader.config import Settings
from pygrader.models import GradingResult, HiddenSuiteResult, VisibleSuiteResult
from pygrader.storage import SubmissionStorage
from pygrader.task_store import TaskStore
from pygrader.web.app import TRIALS_DB_NAME, create_app
from pygrader.works import code_dir, read_code

TASK = "task_01_grade_stats"
PACKAGE_TASK = "task_02_mini_package"
CODE = _valid_solution_code()


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """The web app and ``pygrader check`` over the same folder; the grading waits for ``run_all``."""
    settings = replace(_settings_with_own_tasks(tmp_path), admin_password=PASSWORD, secret_key="k" * 32)
    monkeypatch.setenv("PYGRADER_BASE_DIR", str(tmp_path))
    monkeypatch.setattr("pygrader.web.app.cleanup_orphan_containers", lambda *_a, **_kw: 0)
    monkeypatch.setattr("pygrader.web.app.check_docker_health", _healthy)
    monkeypatch.setattr(grader, "run_sandboxed_pytest", _suites("OK"))
    executor = _DeferredExecutor()
    with TestClient(create_app(settings=settings, executor=executor)) as client:
        yield SimpleNamespace(
            client=client,
            executor=executor,
            settings=settings,
            storage=SubmissionStorage(settings.db_path),
            base=tmp_path,
        )


def _suites(verdict: str) -> Callable[..., Any]:
    """A sandbox where both suites end with ``verdict``."""

    def run(*_args: Any, include_cases: bool, **_kwargs: Any) -> Any:
        if verdict == "OK":
            return _ok_visible() if include_cases else _ok_hidden()
        kind = VisibleSuiteResult if include_cases else HiddenSuiteResult
        return kind(verdict=verdict, duration_ms=5, passed=0, total=0), verdict  # type: ignore[arg-type]

    return run


def _zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _hand_in(site: SimpleNamespace, way: str, name: str, data: bytes, task: str = TASK) -> str:
    """Hand in a file on the page, through the API or with ``pygrader check``; returns the id."""
    known = {result.submission_id for result in site.storage.list_submissions(limit=1000)}
    if way == "page":
        site.client.post(
            f"/tasks/{task}/submit",
            data={"student_name": "Олена Коваль"},
            files={"file": (name, data)},
            follow_redirects=False,
        )
    elif way == "api":
        payload = {
            "student_name": "Олена Коваль",
            "file_name": name,
            "file_base64": base64.b64encode(data).decode(),
        }
        site.client.post(f"/api/v1/tasks/{task}/submissions", json=payload)
    else:
        (site.base / name).write_bytes(data)
        cli.main(["check", task, str(site.base / name), "--student", "Олена Коваль"])
    site.executor.run_all()
    (new,) = {result.submission_id for result in site.storage.list_submissions(limit=1000)} - known
    return new


# --- the code stays ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", ["PASSED", "SYNTAX_ERROR", "POLICY_VIOLATION", "TIMEOUT", "INFRA_ERROR"])
def test_accepted_work_keeps_its_code(
    site: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    code = {"SYNTAX_ERROR": "def broken(:\r\n", "POLICY_VIOLATION": "import atexit\r\n"}.get(status, CODE)
    if status in ("TIMEOUT", "INFRA_ERROR"):
        monkeypatch.setattr(grader, "run_sandboxed_pytest", _suites(status))
    for way in ("page", "api", "check"):
        submission_id = _hand_in(site, way, "work.py", code.encode())
        assert site.storage.get_submission(submission_id).status == status
        assert read_code(site.settings, submission_id) == {"solution.py": code.encode()}


@pytest.mark.parametrize("way", ["page", "api", "check"])
def test_archive_keeps_all_its_files(site: SimpleNamespace, way: str) -> None:
    accepted = {
        "data.csv": b"a;b\r\n1;2\r\n\xff",
        "calc/parser.py": b"def parse(line):\r\n    return line.split(':')\r\n",
        "calc/__init__.py": b"from calc.parser import parse\r\n",
    }
    submission_id = _hand_in(site, way, "work.zip", _zip(accepted), PACKAGE_TASK)
    assert list(read_code(site.settings, submission_id).items()) == sorted(accepted.items())


def test_pasted_code_is_kept(site: SimpleNamespace) -> None:
    payload = {"student_name": "Олена Коваль", "code_text": CODE}
    answer = site.client.post(f"/api/v1/tasks/{TASK}/submissions", json=payload)
    site.executor.run_all()
    assert read_code(site.settings, answer.json()["submission_id"]) == {"solution.py": CODE.encode()}


@pytest.mark.parametrize(
    ("name", "data"),
    [("empty.py", b""), ("broken.zip", b"PK not an archive"), ("notes.txt", b"text"), ("no_entry.zip", None)],
)
def test_refused_file_leaves_no_code(site: SimpleNamespace, name: str, data: bytes | None) -> None:
    refused = data if data is not None else _zip({"other.py": b"x = 1\n"})
    for way in ("page", "api", "check"):
        submission_id = _hand_in(site, way, name, refused)
        assert site.storage.get_submission(submission_id).status == "INVALID_SUBMISSION"
        assert read_code(site.settings, submission_id) == {}


# --- the trial run of the reference -----------------------------------------------------------


def _start_trial(site: SimpleNamespace) -> str:
    token = login(site.client)
    create_demo(site, token)
    path = "/admin/tasks/demo_sum/versions/1/trial"
    assert site.client.post(path, data={"csrf_token": token}, follow_redirects=False).status_code == 303
    trial_id = TaskStore.from_settings(site.settings).read_trial("demo_sum", 1)
    assert trial_id is not None
    return trial_id


def _trials(site: SimpleNamespace) -> SubmissionStorage:
    return SubmissionStorage(site.settings.data_dir / TRIALS_DB_NAME)


def test_trial_leaves_no_code(site: SimpleNamespace) -> None:
    trial_id = _start_trial(site)
    assert read_code(site.settings, trial_id)
    site.executor.run_all()
    assert _trials(site).get_submission(trial_id).status == "PASSED"
    assert not code_dir(site.settings, trial_id).exists()


def test_trial_refused_by_the_queue_leaves_no_code(
    site: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(site.executor, "submit", _refuse)
    trial_id = _start_trial(site)
    assert _trials(site).get_submission(trial_id).status == "INFRA_ERROR"
    assert not code_dir(site.settings, trial_id).exists()


def test_trial_interrupted_by_a_restart_leaves_no_code(site: SimpleNamespace) -> None:
    trial_id = _start_trial(site)
    with TestClient(create_app(settings=site.settings, executor=_DeferredExecutor())):
        trial = _trials(site).get_submission(trial_id)
    assert (trial.status, trial.error_reason) == (
        "INFRA_ERROR",
        "Перевірку перервано через перезапуск сервера. Запустіть її ще раз",
    )
    assert not code_dir(site.settings, trial_id).exists()


# --- interrupted works ------------------------------------------------------------------------


def _refuse(*_args: Any, **_kwargs: Any) -> Future[Any]:
    raise RuntimeError("executor down")


def test_work_interrupted_by_a_restart_keeps_its_code(site: SimpleNamespace) -> None:
    payload = {"student_name": "Олена Коваль", "code_text": CODE}
    answer = site.client.post(f"/api/v1/tasks/{TASK}/submissions", json=payload)
    submission_id = answer.json()["submission_id"]
    with TestClient(create_app(settings=site.settings, executor=_DeferredExecutor())):
        work = site.storage.get_submission(submission_id)
    assert (work.status, work.error_reason) == (
        "INFRA_ERROR",
        "Перевірку перервано через перезапуск сервера. Код збережено, викладач може перевірити роботу знову",
    )
    assert read_code(site.settings, submission_id) == {"solution.py": CODE.encode()}


def test_work_refused_by_the_queue_keeps_its_code(
    site: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(site.executor, "submit", _refuse)
    submission_id = _hand_in(site, "page", "work.py", CODE.encode())
    assert site.storage.get_submission(submission_id).status == "INFRA_ERROR"
    assert read_code(site.settings, submission_id) == {"solution.py": CODE.encode()}


# --- a deleted work does not come back --------------------------------------------------------


def _delete_row(settings: Settings, submission_id: str) -> None:
    with sqlite3.connect(settings.db_path) as conn:
        conn.execute("DELETE FROM submissions WHERE id = ?", (submission_id,))


@pytest.mark.parametrize("moment", ["before", "meanwhile"])
def test_row_deleted_while_grading_does_not_come_back(
    site: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, moment: str
) -> None:
    payload = {"student_name": "Олена Коваль", "code_text": CODE}
    answer = site.client.post(f"/api/v1/tasks/{TASK}/submissions", json=payload)
    submission_id = answer.json()["submission_id"]
    graded: list[str] = []

    def delete_and_pass(*args: Any, include_cases: bool, **kwargs: Any) -> Any:
        graded.append(submission_id)
        _delete_row(site.settings, submission_id)
        return _suites("OK")(*args, include_cases=include_cases, **kwargs)

    monkeypatch.setattr(grader, "run_sandboxed_pytest", delete_and_pass)
    if moment == "before":
        _delete_row(site.settings, submission_id)
    ((job, args, kwargs),) = site.executor.pending_jobs
    assert job(*args, **kwargs).status == ("INFRA_ERROR" if moment == "before" else "PASSED")
    assert bool(graded) == (moment == "meanwhile")
    assert site.storage.get_submission(submission_id) is None
    assert not (site.settings.runs_dir / submission_id).exists()


@pytest.mark.parametrize("way", ["page", "api"])
def test_row_that_was_not_saved_leaves_no_folder(
    site: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, way: str
) -> None:
    def busy(*_args: Any) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(SubmissionStorage, "save_result", busy)
    with pytest.raises(sqlite3.OperationalError):
        _hand_in(site, way, "work.py", CODE.encode())
    with pytest.raises(sqlite3.OperationalError):
        _hand_in(site, "page", "empty.py", b"")
    assert not site.settings.runs_dir.exists() or not list(site.settings.runs_dir.iterdir())


def test_result_reaches_the_database_without_its_file(
    site: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row must not stay RUNNING because ``results.json`` could not be written."""
    payload = {"student_name": "Олена Коваль", "code_text": CODE}
    answer = site.client.post(f"/api/v1/tasks/{TASK}/submissions", json=payload)

    def disk_is_full(*_args: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(grader, "write_results_json", disk_is_full)
    with pytest.raises(OSError, match="No space left"):
        site.executor.run_all()
    assert site.storage.get_submission(answer.json()["submission_id"]).status == "PASSED"


# --- when the work was graded -----------------------------------------------------------------


def test_graded_at(site: SimpleNamespace) -> None:
    payload = {"student_name": "Олена Коваль", "code_text": CODE}
    answer = site.client.post(f"/api/v1/tasks/{TASK}/submissions", json=payload)
    submission_id = answer.json()["submission_id"]
    assert answer.json()["graded_at"] is None
    site.executor.run_all()

    stored = site.storage.get_submission(submission_id)
    assert stored.graded_at.endswith("+00:00") and stored.graded_at >= stored.created_at
    on_disk = json.loads((site.settings.runs_dir / submission_id / "results.json").read_text("utf-8"))
    assert on_disk["graded_at"] == stored.graded_at
    assert site.client.get(f"/api/v1/submissions/{submission_id}").json()["graded_at"] == stored.graded_at


def test_report_of_an_older_version_has_no_graded_at() -> None:
    report = {
        "submission_id": "s",
        "task_id": TASK,
        "student_name": "Олена Коваль",
        "filename": "solution.py",
        "created_at": "2026-12-01T10:00:00+00:00",
        "duration_ms": 1,
        "status": "PASSED",
    }
    assert GradingResult.model_validate(report).graded_at is None


# --- the folder is closed ---------------------------------------------------------------------


def _mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def _check(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setenv("PYGRADER_BASE_DIR", str(settings.base_dir))
    monkeypatch.setattr(grader, "run_sandboxed_pytest", _suites("OK"))
    (settings.base_dir / "work.py").write_text(CODE, encoding="utf-8")
    return cli.main(["check", TASK, str(settings.base_dir / "work.py")])


@pytest.mark.parametrize("command", ["serve", "check"])
@pytest.mark.parametrize("older", [None, 0o755])
def test_data_folder_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, older: int | None
) -> None:
    settings = replace(_settings_with_own_tasks(tmp_path), admin_password=PASSWORD)
    seen: list[int] = []
    real_open = os.open

    def watching(path: Any, *args: Any, **kwargs: Any) -> int:
        if str(path).startswith(str(settings.data_dir)):
            seen.append(_mode(settings.data_dir))
        return real_open(path, *args, **kwargs)

    if older is not None:
        settings.data_dir.mkdir()
        settings.data_dir.chmod(older)
    monkeypatch.setattr(os, "open", watching)  # the session key is the first thing the server writes
    if command == "serve":
        create_app(settings=settings, executor=_DeferredExecutor())
        assert seen and set(seen) == {0o700}
    else:
        assert _check(settings, monkeypatch) == 0
    assert _mode(settings.data_dir) == 0o700


@pytest.mark.parametrize("command", ["serve", "check"])
def test_data_folder_of_somebody_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    settings = _settings_with_own_tasks(tmp_path)
    settings.data_dir.mkdir()
    real_chmod = os.chmod

    def only_the_owner_may(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(path) == settings.data_dir:
            raise PermissionError(1, "Operation not permitted", str(path))
        real_chmod(path, *args, **kwargs)

    monkeypatch.setattr(os, "chmod", only_the_owner_may)
    if command == "serve":
        monkeypatch.setattr("pygrader.web.app.cleanup_orphan_containers", lambda *_a, **_kw: 0)
        monkeypatch.setattr("pygrader.web.app.check_docker_health", _healthy)
        with TestClient(create_app(settings=settings, executor=_DeferredExecutor())) as client:
            assert client.get("/").status_code == 200
    else:
        assert _check(settings, monkeypatch) == 0
    assert str(settings.data_dir) in capsys.readouterr().err


class _Never(Executor):
    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        raise AssertionError("nothing may be graded here")


def test_recovered_old_row_without_a_folder(site: SimpleNamespace) -> None:
    """Works of the older versions have no code; the recovery must not make it up."""
    submission_id = "55555555-5555-4555-8555-555555555555"
    _seed_result(site.storage, submission_id, status="RUNNING")
    with TestClient(create_app(settings=site.settings, executor=_Never())):
        assert site.storage.get_submission(submission_id).status == "INFRA_ERROR"
    assert read_code(site.settings, submission_id) == {}
    assert read_code(site.settings, "no-such-id") == {}
