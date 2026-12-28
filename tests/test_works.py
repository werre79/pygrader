"""The code of a submission: what stays on the disk, for how long, and who may read it."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import shutil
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
from pygrader.works import LEAST_FREE, Deleted, Works, code_dir, read_code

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


def test_nothing_is_taken_when_the_disk_is_full(site: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """The rest of the disk is for the database and for works that are being graded."""
    before = _finished(site)
    with monkeypatch.context() as patch:
        patch.setattr("pygrader.works.shutil.disk_usage", lambda _path: SimpleNamespace(free=LEAST_FREE - 1))
        page = site.client.post(f"/tasks/{TASK}/submit", data={"student_name": NAME, "code_text": CODE})
        api = site.client.post(
            f"/api/v1/tasks/{TASK}/submissions", json={"student_name": NAME, "code_text": CODE}
        )
        assert _start_trial(site)  # it leaves nothing on the disk
    assert (page.status_code, api.status_code) == (507, 507) and "retry-after" not in page.headers
    assert "закінчується місце" in page.text and "закінчується місце" in api.json()["detail"]
    assert f'href="/tasks/{TASK}"' in page.text
    assert [work.submission_id for work in site.storage.all_submissions()] == [before]
    assert _hand_in(site, "page", "work.py", CODE.encode())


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


# --- deletion ---------------------------------------------------------------------------------

NAME = "Юрій Незабудько"
SECRET_CODE = "def dovgenko_unique_name():\n    return 1\n"


def _finished(site: SimpleNamespace, name: str = NAME, code: str = SECRET_CODE) -> str:
    """A graded work that was graded again: its first report was longer than the current one."""
    payload = {"student_name": name, "code_text": code}
    submission_id = site.client.post(f"/api/v1/tasks/{TASK}/submissions", json=payload).json()["submission_id"]
    site.executor.run_all()
    current = site.storage.get_submission(submission_id)
    site.storage.update_result(current.model_copy(update={"error_reason": f"{name} {code} " * 200}))
    assert site.storage.replace_result(current)
    return submission_id


def _traces(site: SimpleNamespace, *texts: str) -> list[str]:
    """Files of ``data/`` where one of the texts still is, also written the way JSON may write it."""
    wanted = [form.encode() for text in texts for form in (text, json.dumps(text)[1:-1])]
    files = [path for path in site.settings.data_dir.rglob("*") if path.is_file()]
    assert files
    return [path.name for path in files if any(text in path.read_bytes() for text in wanted)]


def test_delete_leaves_no_trace(site: SimpleNamespace) -> None:
    other = _finished(site, "Марко Лис", CODE)
    before = (site.storage.get_submission(other), site.storage.earlier_results(other))
    submission_id = _finished(site)
    assert _traces(site, NAME) and _traces(site, "dovgenko_unique_name")

    works = Works(site.settings, site.storage)
    assert works.delete([submission_id]) == Deleted(removed=[submission_id], busy=[], stuck=[], clean=True)
    assert _traces(site, NAME, "Незабудько", "dovgenko_unique_name", submission_id) == []
    assert (site.storage.get_submission(other), site.storage.earlier_results(other)) == before
    assert read_code(site.settings, other) == {"solution.py": CODE.encode()}
    assert works.delete([submission_id, "no-such-id"]) == Deleted(removed=[], busy=[], stuck=[], clean=True)


@pytest.mark.parametrize("data", [CODE.encode(), b""], ids=["graded", "refused"])
def test_work_deleted_the_moment_it_is_finished(
    site: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, data: bytes
) -> None:
    """Nothing is written for a work once its row says that it is finished."""
    works = Works(site.settings, site.storage)

    def then_deleted(write: Callable[..., None]) -> Callable[..., None]:
        def run(storage: SubmissionStorage, result: GradingResult) -> None:
            write(storage, result)
            works.delete([result.submission_id])

        return run

    for method in ("save_result", "update_result"):
        monkeypatch.setattr(SubmissionStorage, method, then_deleted(getattr(SubmissionStorage, method)))
    form = {"student_name": NAME}
    site.client.post(f"/tasks/{TASK}/submit", data=form, files={"file": ("a.py", data)}, follow_redirects=False)
    site.executor.run_all()
    assert site.storage.all_submissions() == []
    assert list(site.settings.runs_dir.iterdir()) == []


@pytest.mark.parametrize("use", ["PENDING", "RUNNING", "hold"])
def test_work_in_use_is_not_deleted(site: SimpleNamespace, use: str) -> None:
    submission_id, free = _finished(site), _finished(site, "Марко Лис")
    works = Works(site.settings, site.storage)
    work = site.storage.get_submission(submission_id)
    if use != "hold":
        work = work.model_copy(update={"status": use})
        site.storage.update_result(work)
    with works.hold(submission_id) if use == "hold" else contextlib.nullcontext():
        deleted = works.delete([submission_id, free])
        assert (deleted.removed, deleted.busy, deleted.stuck) == ([free], [submission_id], [])
        assert site.storage.get_submission(submission_id) == work
        assert read_code(site.settings, submission_id) == {"solution.py": SECRET_CODE.encode()}
    if use == "hold":
        assert works.delete([submission_id]).removed == [submission_id]


@pytest.mark.parametrize("trouble", ["read-only", "closed", "not there"])
def test_folder_that_cannot_be_removed(site: SimpleNamespace, trouble: str) -> None:
    """A folder that cannot be seen is not a folder that is gone."""
    submission_id = _finished(site)
    works = Works(site.settings, site.storage)
    runs, elsewhere = site.settings.runs_dir, site.settings.data_dir / "elsewhere"
    if trouble == "not there":  # its disk is not connected, for example
        runs.rename(elsewhere)
    else:
        runs.chmod(0o500 if trouble == "read-only" else 0)
    try:
        deleted = works.delete([submission_id])
    finally:
        if trouble == "not there":
            elsewhere.rename(runs)
        runs.chmod(0o700)
    assert (deleted.removed, deleted.busy, deleted.stuck) == ([], [], [submission_id])
    assert site.storage.get_submission(submission_id).student_name == NAME
    assert works.delete([submission_id]).removed == [submission_id]
    assert _traces(site, NAME, "dovgenko_unique_name") == []


def test_locked_database_stops_the_deletion(site: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every row would wait for the lock, and every folder would go while its row stays."""
    first, second = _finished(site), _finished(site)
    works = Works(site.settings, site.storage)

    def locked(_id: str) -> bool:
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(site.storage, "delete_submission", locked)
        deleted = works.delete([first, second])
    assert (deleted.removed, deleted.busy, deleted.stuck) == ([], [], [first, second])
    assert read_code(site.settings, second) == {"solution.py": SECRET_CODE.encode()}
    assert works.delete([first, second]).removed == [first, second]


def test_folders_that_somebody_removed(site: SimpleNamespace) -> None:
    """The rows can be deleted after the next start."""
    submission_id = _finished(site)
    shutil.rmtree(site.settings.runs_dir)
    with TestClient(create_app(settings=site.settings, executor=_DeferredExecutor())):
        assert Works(site.settings, site.storage).delete([submission_id]).removed == [submission_id]


@pytest.mark.parametrize("other", ["reads", "writes"])
def test_busy_database_is_cleaned_at_the_next_start(
    site: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, other: str
) -> None:
    submission_id = _finished(site)
    works = Works(site.settings, site.storage)
    connection = sqlite3.connect(site.settings.db_path, isolation_level=None)
    with contextlib.closing(connection), monkeypatch.context() as patch:
        if other == "reads":
            connection.execute("BEGIN")
            connection.execute("SELECT * FROM submissions").fetchall()
        else:  # it starts to write after the rows are deleted and before the file is cleaned
            compact = SubmissionStorage.compact

            def meanwhile(storage: SubmissionStorage) -> bool:
                connection.execute("BEGIN IMMEDIATE")
                return compact(storage)

            patch.setattr(SubmissionStorage, "compact", meanwhile)
        deleted = works.delete([submission_id])
        assert (deleted.removed, deleted.clean) == ([submission_id], False)
        assert _traces(site, NAME)
        connection.execute("ROLLBACK")
    assert bool(_traces(site, NAME)) == (other == "writes")  # the last reader empties the journal
    with TestClient(create_app(settings=site.settings, executor=_Never())):
        assert _traces(site, NAME, "dovgenko_unique_name") == []
    monkeypatch.setattr(SubmissionStorage, "compact", lambda _storage: pytest.fail("it was clean already"))
    assert works.finish_deleting() is True


def test_nothing_is_cleaned_without_a_deletion(site: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(_storage: SubmissionStorage) -> bool:
        raise AssertionError("the database was not to be rewritten")

    monkeypatch.setattr(SubmissionStorage, "compact", unexpected)
    assert Works(site.settings, site.storage).finish_deleting() is True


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
