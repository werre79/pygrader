"""Grades stored submissions again, one after another, without costing anybody a point by accident."""

from __future__ import annotations

import contextlib
import threading
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from pygrader.config import Settings
from pygrader.grader import grade_again, write_results_json
from pygrader.storage import SubmissionStorage
from pygrader.task_store import TaskStore
from pygrader.tasks import TaskNotFoundError
from pygrader.works import Works, read_code

MAX_FAILURES = 3
STOPPED = "Зупинено викладачем"
STOPPED_BY_FAILURES = "Три технічні збої поспіль"
STOPPED_BY_SHUTDOWN = "Сервер зупиняється"


@dataclass(frozen=True, slots=True)
class Step:
    """What became of one work; ``kept`` and ``skipped`` leave its result as it was and say why."""

    submission_id: str
    kind: Literal["changed", "same", "kept", "skipped"]
    before: float | None
    after: float | None
    reason: str | None


@dataclass(frozen=True, slots=True)
class Run:
    """One press of "grade again". It holds no names: a deleted work must leave none in memory."""

    title: str
    total: int
    steps: tuple[Step, ...]
    state: Literal["running", "done", "stopped"]
    reason: str | None  # why it stopped or, while it is still running, why it is about to


class Regrader:
    """Grades a list of works; there is at most one such run at a time.

    Every work is a job of its own in the common queue, so a new submission waits for one work
    and not for the whole list.
    """

    def __init__(
        self,
        settings: Settings,
        storage: SubmissionStorage,
        works: Works,
        submit: Callable[[Callable[[], None]], object],
    ) -> None:
        self._settings = settings
        self._storage = storage
        self._works = works
        self._submit = submit
        self._lock = threading.Lock()
        self._run: Run | None = None
        self._waiting: deque[str] = deque()
        self._token = object()  # a job with another one belongs to a run that was stopped
        self._grading = False
        self._failures = 0  # in a row
        self._stop_reason: str | None = None

    def run(self) -> Run | None:
        """The run that goes on or, if there is none, the last one since the server started."""
        with self._lock:
            return self._run

    def start(self, title: str, submission_ids: Sequence[str]) -> bool:
        """Begin with the first work; ``False`` if another run has not ended yet."""
        with self._lock:
            if self._run is not None and self._run.state == "running":
                return False
            self._run = Run(title, len(submission_ids), (), "running", None)
            self._waiting = deque(submission_ids)
            self._token = token = object()
            self._failures = 0
            self._stop_reason = None
        self._go_on(token)
        return True

    def stop(self) -> None:
        """End the run; a work that is being graded right now is finished first."""
        with self._lock:
            if self._run is None or self._run.state != "running":
                return
            if self._grading:
                self._stop_reason = STOPPED
                self._run = replace(self._run, reason=STOPPED)
            else:
                self._token = object()
                self._end(STOPPED)

    def _end(self, reason: str | None) -> None:
        assert self._run is not None
        self._run = replace(self._run, state="stopped" if reason else "done", reason=reason)

    def _go_on(self, token: object) -> None:
        with self._lock:
            if token is not self._token:
                return
            if not self._waiting or self._stop_reason:
                self._end(self._stop_reason if self._waiting else None)
                return
        try:
            self._submit(lambda: self._step(token))
        except Exception:  # noqa: BLE001 - whatever it was, the queue takes nothing more
            with self._lock:
                self._end(STOPPED_BY_SHUTDOWN)

    def _step(self, token: object) -> None:
        with self._lock:
            if token is not self._token:
                return
            submission_id = self._waiting.popleft()
            self._grading = True
        try:
            step, healthy = self._grade(submission_id)
        except Exception as exc:  # noqa: BLE001 - the run must not hang because of one work
            step, healthy = Step(submission_id, "kept", None, None, f"{type(exc).__name__}: {exc}"), False
        with self._lock:
            assert self._run is not None
            self._run = replace(self._run, steps=(*self._run.steps, step))
            self._grading = False
            if healthy is not None:
                self._failures = 0 if healthy else self._failures + 1
            if self._failures == MAX_FAILURES:
                self._stop_reason = STOPPED_BY_FAILURES
        self._go_on(token)

    def _grade(self, submission_id: str) -> tuple[Step, bool | None]:
        """Grade one work.

        The second value says whether the grading itself is in order; ``None`` if this work does not tell.
        """

        def left(kind: Literal["kept", "skipped"], reason: str | None) -> Step:
            return Step(submission_id, kind, current.score if current else None, None, reason)

        with self._works.hold(submission_id):
            current = self._storage.get_submission(submission_id)
            if current is None:
                return left("skipped", "Роботу видалено"), None
            if current.status in ("PENDING", "RUNNING"):
                return left("skipped", "Робота ще чекає на першу перевірку"), None
            files = read_code(self._settings, submission_id)
            if not files:
                return left("skipped", "Код не збережено"), None
            store = TaskStore.from_settings(self._settings)
            try:
                resolved = store.resolve_published(current.task_id, even_hidden=True)
            except TaskNotFoundError:
                return left("kept", "Завдання вилучено"), None
            result = grade_again(current, files, resolved, self._settings)
            if result.status in ("INFRA_ERROR", "INVALID_SUBMISSION"):
                return left("kept", result.error_reason), None if result.status == "INVALID_SUBMISSION" else False
            if not self._storage.replace_result(result):
                return left("skipped", "Роботу видалено"), None
            with contextlib.suppress(OSError):  # the database has it already
                write_results_json(self._settings.runs_dir / submission_id, result)
        kind = "same" if result.score == current.score else "changed"
        # A container that was lost twice makes the result valid. But if this never happened to the work before,
        # the computer itself may be out of order, and then the other works have to keep their scores.
        lost = result.status == "SANDBOX_ERROR"
        healthy = None if lost and current.status == "SANDBOX_ERROR" else not lost
        return Step(submission_id, kind, current.score, result.score, None), healthy
