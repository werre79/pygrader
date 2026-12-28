"""Grading stored submissions again: new tests give new scores, a failure costs nobody a point."""

from __future__ import annotations

import io
import json
import shutil
import sqlite3
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from test_grader_and_cli import _make_settings, _ok_hidden, _ok_visible

from pygrader import grader
from pygrader.models import (
    GradingResult,
    HiddenSuiteResult,
    TaskSpec,
    VisibleSuiteResult,
)
from pygrader.regrading import STOPPED, STOPPED_BY_FAILURES, Regrader, Run, Step
from pygrader.storage import SubmissionStorage
from pygrader.task_store import TaskStore
from pygrader.works import Works, code_dir, read_code

CODE = b"def total(values):\n    return sum(values)\n"
SIXTY, EIGHTY, HUNDRED = (1, 1), (2, 1), (2, 2)  # passed visible and hidden tests, of 2 and 2


def _attempts(*outcomes: Any) -> list[Any]:
    """Another outcome for every attempt; both suites of an attempt ask at the same time."""
    return [outcome for outcome in outcomes for _suite in range(2)]


class Lab:
    """A task with versions, graded works and a queue that runs one job at a time."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.settings = _make_settings(tmp_path)
        self.storage = SubmissionStorage(self.settings.db_path)
        self.storage.init_db()
        self.store = TaskStore.from_settings(self.settings)
        self.works = Works(self.settings, self.storage)
        self.jobs: list[Callable[[], None]] = []
        self.regrader = Regrader(self.settings, self.storage, self.works, self.jobs.append)
        self.seen: list[dict[str, bytes]] = []
        self.outcomes: dict[str, Any] = {"v1": SIXTY, "v2": EIGHTY}
        self.while_grading: Callable[[], None] = lambda: None
        monkeypatch.setattr(grader, "run_sandboxed_pytest", self._sandbox)

    def _sandbox(self, submission_dir: Path, tests_dir: Path, *_args: Any, include_cases: bool, **_kw: Any) -> Any:
        outcome = self.outcomes[tests_dir.parent.name]
        if isinstance(outcome, list):
            outcome = outcome.pop(0)
        if include_cases:
            self.seen.append(
                {p.relative_to(submission_dir).as_posix(): p.read_bytes() for p in submission_dir.rglob("*.*")}
            )
            self.while_grading()
        if isinstance(outcome, str):
            kind = VisibleSuiteResult if include_cases else HiddenSuiteResult
            return kind(verdict=outcome, duration_ms=5, passed=0, total=0), f"reason of {outcome}"  # type: ignore[arg-type]
        return _ok_visible(outcome[0], 2) if include_cases else _ok_hidden(outcome[1], 2)

    def publish(self, entry_file: str = "solution.py", base: int | None = None) -> None:
        version = self.store.create_version(
            "lab",
            TaskSpec(id="lab", title="Лабораторна", description="d", entry_file=entry_file),
            visible={"test_v.py": b"def test_a():\n    assert True\n"},
            hidden={"test_h.py": b"def test_b():\n    assert True\n"},
            reference=(Path(entry_file).name, CODE),
            base_version=base,
        )
        self.store.publish("lab", version)

    def hand_in(self, name: str = "work.py", data: bytes = CODE, task: str = "lab") -> str:
        submission = grader.SubmissionInput(student_name="Олена Коваль", file_name=name, file_bytes=data)
        return grader.grade_submission(task, submission, self.settings, self.storage).submission_id

    def run_jobs(self) -> None:
        while self.jobs:
            self.jobs.pop(0)()

    def grade_again(self, *submission_ids: str) -> Run:
        assert self.regrader.start("Лабораторна", submission_ids) is True
        self.run_jobs()
        run = self.regrader.run()
        assert run is not None
        return run

    def score(self, submission_id: str) -> float | None:
        result = self.storage.get_submission(submission_id)
        assert result is not None
        return result.score


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Lab:
    lab = Lab(tmp_path, monkeypatch)
    lab.publish()
    return lab


def _zip(files: dict[str, bytes], method: int = zipfile.ZIP_STORED) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", method) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


# --- a new score ------------------------------------------------------------------------------


def test_new_tests_give_a_new_score(lab: Lab) -> None:
    submission_id = lab.hand_in()
    graded = lab.storage.get_submission(submission_id)
    old = graded.model_copy(
        update={"created_at": "2026-12-01T10:00:00+00:00", "graded_at": "2026-12-01T10:00:05+00:00"}
    )
    lab.storage.update_result(old)
    lab.publish(base=1)

    run = lab.grade_again(submission_id)
    assert run == Run(
        "Лабораторна", 1, (Step(submission_id, "changed", 60.0, 80.0, None),), state="done", reason=None
    )
    new = lab.storage.get_submission(submission_id)
    assert (new.score, new.task_version, new.status) == (80.0, 2, "PARTIAL")
    assert (new.student_name, new.filename, new.created_at) == ("Олена Коваль", "work.py", old.created_at)
    assert new.graded_at > old.graded_at
    assert lab.storage.earlier_results(submission_id) == [old]
    assert [result.submission_id for result in lab.storage.list_submissions()] == [submission_id]
    on_disk = (lab.settings.runs_dir / submission_id / "results.json").read_text("utf-8")
    assert GradingResult.model_validate_json(on_disk) == new


def test_the_same_score_is_not_a_change(lab: Lab) -> None:
    submission_id = lab.hand_in()
    run = lab.grade_again(submission_id)
    assert run.steps == (Step(submission_id, "same", 60.0, 60.0, None),)
    assert len(lab.storage.earlier_results(submission_id)) == 1


def test_interrupted_work_gets_its_first_score(lab: Lab) -> None:
    submission_id = lab.hand_in()
    done = lab.storage.get_submission(submission_id)
    lab.storage.update_result(done.model_copy(update={"status": "INFRA_ERROR", "score": None}))
    assert lab.grade_again(submission_id).steps == (Step(submission_id, "changed", None, 60.0, None),)


# --- the files --------------------------------------------------------------------------------


def test_archive_goes_with_all_its_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lab = Lab(tmp_path, monkeypatch)
    lab.publish("pkg/core.py")
    files = {"pkg/__init__.py": b"", "pkg/core.py": CODE, "data.csv": b"a;b\r\n\xff\x00"}
    submission_id = lab.hand_in("Work.ZIP", _zip(files))
    lab.grade_again(submission_id)
    assert lab.seen == [files, files]
    assert lab.storage.get_submission(submission_id).filename == "Work.ZIP"


def test_big_archive_is_taken_again(lab: Lab) -> None:
    """Exactly two megabytes were accepted when packed well; the copy is not packed at all."""
    files = {"solution.py": CODE, "data.csv": (b"1;2;3\n" * 350_000)[: 2 * 1024 * 1024 - len(CODE)]}
    submission_id = lab.hand_in("work.zip", _zip(files, zipfile.ZIP_DEFLATED))
    assert lab.score(submission_id) == 60.0
    assert lab.grade_again(submission_id).steps[0].kind == "same"


def test_single_file_takes_the_new_name(lab: Lab) -> None:
    pasted = grader.SubmissionInput(student_name="Марко Лис", code_text=CODE.decode())
    works = [
        lab.hand_in(),
        grader.grade_submission("lab", pasted, lab.settings, lab.storage).submission_id,
    ]
    lab.publish("tools/lab.py", base=1)
    lab.seen.clear()
    assert [step.kind for step in lab.grade_again(*works).steps] == ["changed", "changed"]
    assert lab.seen == [{"tools/lab.py": CODE}] * 2
    assert [lab.storage.get_submission(work).filename for work in works] == ["work.py", "solution.py"]


def test_archive_without_the_new_file(lab: Lab) -> None:
    works = [lab.hand_in("work.zip", _zip({"solution.py": CODE, "help.py": b"x = 1\n"})) for _ in range(4)]
    lab.publish("lab.py", base=1)
    run = lab.grade_again(*works)
    assert (run.state, [step.kind for step in run.steps]) == ("done", ["kept"] * 4)
    assert all("lab.py" in step.reason and step.after is None for step in run.steps)
    assert [lab.score(work) for work in works] == [60.0] * 4
    assert lab.storage.earlier_results(works[0]) == []


def test_stored_code_is_not_changed(lab: Lab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    submission_id = lab.hand_in("work.zip", _zip({"solution.py": CODE, "data.csv": b"1"}))
    folder = code_dir(lab.settings, submission_id)

    def state() -> list[tuple[str, int, int]]:
        return sorted((path.name, path.stat().st_mtime_ns, path.stat().st_mode) for path in folder.rglob("*"))

    before, copies = state(), []
    lab.while_grading = lambda: copies.extend(temporary.glob("pygrader_run_p*_again_*"))
    lab.grade_again(submission_id)
    assert len(copies) == 1  # after a crash the next start of the server removes a folder of this name
    assert state() == before
    assert list(temporary.iterdir()) == []


# --- which tasks ------------------------------------------------------------------------------


def test_hidden_and_removed_task(lab: Lab) -> None:
    submission_id = lab.hand_in()
    lab.publish(base=1)
    lab.store.set_hidden("lab", True)
    assert lab.grade_again(submission_id).steps == (Step(submission_id, "changed", 60.0, 80.0, None),)
    shutil.rmtree(lab.settings.web_tasks_root / "lab")
    (step,) = lab.grade_again(submission_id).steps
    assert (step.kind, step.before, step.reason) == ("kept", 80.0, "Завдання вилучено")
    assert lab.score(submission_id) == 80.0


def test_built_in_task(lab: Lab) -> None:
    lab.outcomes["task_01_grade_stats"] = SIXTY
    submission_id = lab.hand_in(task="task_01_grade_stats")
    lab.outcomes["task_01_grade_stats"] = HUNDRED
    assert lab.grade_again(submission_id).steps[0].kind == "changed"
    assert lab.storage.get_submission(submission_id).task_version is None


# --- failures ---------------------------------------------------------------------------------


def test_docker_failure_keeps_every_score(lab: Lab) -> None:
    works = [lab.hand_in() for _ in range(10)]
    before = lab.storage.all_submissions()
    lab.outcomes["v1"] = "INFRA_ERROR"
    run = lab.grade_again(*works)
    assert [step.kind for step in run.steps] == ["kept"] * 3 and run.state == "stopped"
    assert run.reason and "reason of INFRA_ERROR" in run.steps[0].reason
    assert lab.storage.all_submissions() == before
    assert not any(lab.storage.earlier_results(work) for work in works)


def test_failures_with_successes_between_them_do_not_stop(lab: Lab) -> None:
    works = [lab.hand_in() for _ in range(6)]
    broken = "INFRA_ERROR"
    lab.outcomes["v1"] = _attempts(broken, broken, SIXTY, broken, broken, SIXTY)
    run = lab.grade_again(*works)
    assert (run.state, len(run.steps)) == ("done", 6)


@pytest.mark.parametrize(
    ("attempts", "score", "earlier"),
    [
        (["SANDBOX_ERROR", HUNDRED], 100.0, [60.0]),
        (["SANDBOX_ERROR", "SANDBOX_ERROR"], 0.0, [60.0]),
        (["SANDBOX_ERROR", "INFRA_ERROR"], 60.0, []),
    ],
)
def test_lost_container_is_tried_once_more(lab: Lab, attempts: list[Any], score: float, earlier: list[float]) -> None:
    submission_id = lab.hand_in()
    lab.publish(base=1)
    lab.seen.clear()
    lab.outcomes["v2"] = _attempts(*attempts)
    lab.grade_again(submission_id)
    assert lab.score(submission_id) == score
    assert [result.score for result in lab.storage.earlier_results(submission_id)] == earlier
    assert lab.seen == [{"solution.py": CODE}] * 2


def test_lost_containers_stop_the_run(lab: Lab) -> None:
    """Two losses in a row make a result valid, but a whole class must not lose its scores that way."""
    works = [lab.hand_in() for _ in range(6)]
    lab.outcomes["v1"] = "SANDBOX_ERROR"
    run = lab.grade_again(*works)
    assert (run.state, run.reason) == ("stopped", STOPPED_BY_FAILURES)
    assert [lab.score(work) for work in works] == [0.0] * 3 + [60.0] * 3


def test_work_that_always_loses_its_container(lab: Lab) -> None:
    """It says nothing about the computer: neither that something is wrong nor that all is well."""
    good = [lab.hand_in() for _ in range(4)]
    lab.outcomes["v1"] = "SANDBOX_ERROR"
    bad = [lab.hand_in() for _ in range(4)]
    run = lab.grade_again(*bad)
    assert (run.state, [step.kind for step in run.steps]) == ("done", ["same"] * 4)
    run = lab.grade_again(good[0], bad[0], good[1], bad[1], good[2], bad[2], good[3])
    assert (run.state, len(run.steps), lab.score(good[3])) == ("stopped", 5, 60.0)


def test_busy_database_keeps_the_score(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    works = [lab.hand_in() for _ in range(5)]

    def locked(_result: GradingResult) -> bool:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(lab.storage, "replace_result", locked)
    run = lab.grade_again(*works)
    assert (run.state, [step.kind for step in run.steps]) == ("stopped", ["kept"] * 3)
    assert "database is locked" in run.steps[0].reason


def test_broken_task_stops_the_run(lab: Lab) -> None:
    works = [lab.hand_in() for _ in range(5)]
    (lab.settings.web_tasks_root / "lab/versions/v1/task.json").write_text("{", encoding="utf-8")
    run = lab.grade_again(*works)
    assert (run.state, [step.kind for step in run.steps]) == ("stopped", ["kept"] * 3)
    assert "lab v1" in run.steps[0].reason


def test_result_that_cannot_be_written_to_its_file_is_valid(lab: Lab, monkeypatch: pytest.MonkeyPatch) -> None:
    submission_id = lab.hand_in()
    lab.publish(base=1)

    def disk_is_full(*_args: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("pygrader.regrading.write_results_json", disk_is_full)
    assert lab.grade_again(submission_id).steps == (Step(submission_id, "changed", 60.0, 80.0, None),)


# --- one after another ------------------------------------------------------------------------


def test_new_submission_goes_in_between(lab: Lab) -> None:
    works = [lab.hand_in() for _ in range(2)]
    order: list[str] = []

    def somebody_hands_in() -> None:
        order.append("again")
        if len(order) == 1:
            lab.jobs.append(lambda: order.append("new submission"))

    lab.while_grading = somebody_hands_in
    lab.grade_again(*works)
    assert order == ["again", "new submission", "again"]


def test_one_run_at_a_time_and_stop(lab: Lab) -> None:
    works = [lab.hand_in() for _ in range(4)]
    lab.publish(base=1)
    assert lab.regrader.run() is None
    lab.regrader.stop()  # nothing to stop

    asked: list[Any] = []

    def second_and_stop() -> None:
        asked.append(lab.regrader.start("Ще раз", works))
        if len(asked) == 2:
            lab.regrader.stop()
            waiting = lab.regrader.run()  # the work being graded is finished first
            asked.append((waiting.state, waiting.reason))
            asked.append(lab.regrader.start("Ще раз", works))

    lab.while_grading = second_and_stop
    run = lab.grade_again(*works)
    assert asked == [False, False, ("running", STOPPED), False]
    assert (run.state, run.reason, run.total, len(run.steps)) == ("stopped", STOPPED, 4, 2)
    assert [lab.score(work) for work in works] == [80.0, 80.0, 60.0, 60.0]

    lab.while_grading = lambda: None
    assert lab.grade_again(*works[2:]).state == "done"
    assert [lab.score(work) for work in works] == [80.0] * 4


def test_stop_while_the_next_work_waits_in_the_queue(lab: Lab) -> None:
    works = [lab.hand_in() for _ in range(2)]
    lab.publish(base=1)
    for _ in range(2):
        lab.regrader.start("Перший", works)
        lab.regrader.stop()
        stopped = lab.regrader.run()
        assert (stopped.state, stopped.steps) == ("stopped", ())
    lab.jobs.pop()()  # its job was in the queue already
    assert lab.regrader.run() == stopped
    assert lab.regrader.start("Другий", works[1:]) is True
    lab.run_jobs()  # another job of a stopped run is still among them
    assert (lab.regrader.run().title, len(lab.regrader.run().steps)) == ("Другий", 1)
    assert [lab.score(work) for work in works] == [60.0, 80.0]


@pytest.mark.parametrize("after", [0, 1])
def test_shutdown_ends_the_run(lab: Lab, after: int) -> None:
    works = [lab.hand_in() for _ in range(3)]
    lab.publish(base=1)
    submitted: list[Callable[[], None]] = []

    def submit(job: Callable[[], None]) -> None:
        if len(submitted) == after:
            raise RuntimeError("cannot schedule new futures after shutdown")
        submitted.append(job)

    regrader = Regrader(lab.settings, lab.storage, lab.works, submit)
    assert regrader.start("Лабораторна", works) is True
    for job in submitted:
        job()
    assert (regrader.run().state, len(regrader.run().steps)) == ("stopped", after)
    assert [lab.score(work) for work in works] == [80.0] * after + [60.0] * (3 - after)


def test_run_without_works(lab: Lab) -> None:
    assert lab.grade_again() == Run("Лабораторна", 0, (), state="done", reason=None)


# --- works that cannot be graded --------------------------------------------------------------


def test_deleted_or_unfinished_work_is_skipped(lab: Lab) -> None:
    deleted, unfinished, without_code = (lab.hand_in() for _ in range(3))
    pending = lab.storage.get_submission(unfinished).model_copy(update={"status": "PENDING", "score": None})
    lab.storage.update_result(pending)
    shutil.rmtree(code_dir(lab.settings, without_code))
    lab.seen.clear()

    assert lab.regrader.start("Лабораторна", [deleted, unfinished, without_code]) is True
    assert lab.works.delete([deleted]).removed == [deleted]  # while it waits in the queue
    lab.run_jobs()
    run = lab.regrader.run()
    assert (run.state, [step.kind for step in run.steps]) == ("done", ["skipped"] * 3)
    assert all(step.reason and step.after is None for step in run.steps)
    assert lab.seen == []
    assert lab.storage.get_submission(unfinished) == pending
    assert not (lab.settings.runs_dir / deleted).exists()


def test_work_being_graded_again_is_not_deleted(lab: Lab) -> None:
    submission_id = lab.hand_in()
    answers: list[Any] = []
    lab.while_grading = lambda: answers.append(lab.works.delete([submission_id]))
    lab.grade_again(submission_id)
    assert [(answer.removed, answer.busy) for answer in answers] == [([], [submission_id])]
    assert read_code(lab.settings, submission_id) == {"solution.py": CODE}
    assert lab.works.delete([submission_id]).removed == [submission_id]


def test_run_knows_no_names(lab: Lab) -> None:
    run = lab.grade_again(lab.hand_in())
    assert "Олена" not in json.dumps(repr(run), ensure_ascii=False)
