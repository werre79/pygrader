"""The code of submissions: it stays in ``data/runs/<id>/submission/`` until the teacher deletes it."""

from __future__ import annotations

import sqlite3
import threading
import unicodedata
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from pygrader.config import Settings
from pygrader.storage import SubmissionStorage
from pygrader.utils import cleanup_tree

_APOSTROPHES = dict.fromkeys(map(ord, "`\u00b4\u02b9\u02bc\u02bd\u2018\u2019\u201b\u2032\uff07"), "'")
_NOBODY = ("", "anonymous", "cli student")  # the last one signs what ``pygrader check`` was given


def person_key(name: str, submission_id: str) -> str:
    """Equal for works signed alike; case, spaces, order of words and kind of apostrophe do not matter.

    Names that say nothing about a person belong to a person of their own each time.
    """
    words = unicodedata.normalize("NFKC", name.translate(_APOSTROPHES)).casefold().split()
    key = " ".join(sorted(words))
    return submission_id if key in _NOBODY else key


def code_dir(settings: Settings, submission_id: str) -> Path:
    """Where the files of a submission lie; there is no such folder if its code was not kept."""
    return settings.runs_dir / submission_id / "submission"


def read_code(settings: Settings, submission_id: str) -> dict[str, bytes]:
    """All files of a submission by their relative paths, sorted; empty if its code was not kept."""
    root = code_dir(settings, submission_id)
    try:
        paths = {path.relative_to(root).as_posix(): path for path in root.rglob("*") if path.is_file()}
        return {name: paths[name].read_bytes() for name in sorted(paths)}
    except FileNotFoundError:
        return {}  # it is being deleted right now


@dataclass(frozen=True, slots=True)
class Deleted:
    """What became of the works that were to be deleted."""

    removed: list[str]
    busy: list[str]  # being graded right now
    stuck: list[str]  # the folder or the row could not be removed; it can be tried again
    clean: bool  # ``False``: names are still in the file of the database until the next start


class Works:
    """Deletes works without a trace, but never one that is being graded."""

    def __init__(self, settings: Settings, storage: SubmissionStorage) -> None:
        self._settings = settings
        self._storage = storage
        self._lock = threading.Lock()
        self._held: list[str] = []
        # Exists while deleted rows may still be readable in the file of the database.
        self._marker = settings.data_dir / ".compact"

    @contextmanager
    def hold(self, submission_id: str) -> Iterator[None]:
        """While this lasts, the work counts as being graded and is not deleted."""
        with self._lock:
            self._held.append(submission_id)
        try:
            yield
        finally:
            with self._lock:
                self._held.remove(submission_id)

    def delete(self, submission_ids: Iterable[str]) -> Deleted:
        """Remove the folder and then the row of every work, and their names from the database file."""
        removed: list[str] = []
        busy: list[str] = []
        stuck: list[str] = []
        waiting = list(submission_ids)
        while waiting:
            submission_id = waiting.pop(0)
            with self._lock:
                work = self._storage.get_submission(submission_id)
                if work is None:
                    continue
                if submission_id in self._held or work.status in ("PENDING", "RUNNING"):
                    busy.append(submission_id)
                    continue
                self._marker.touch()
                folder = self._settings.runs_dir / submission_id
                cleanup_tree(folder)
                if folder.exists():
                    stuck.append(submission_id)
                    continue
                try:
                    self._storage.delete_submission(submission_id)
                except sqlite3.OperationalError:
                    # Somebody keeps the database locked: the others stay whole and are not tried.
                    stuck += [submission_id, *waiting]
                    break
                removed.append(submission_id)
        return Deleted(removed, busy, stuck, clean=self.finish_deleting())

    def finish_deleting(self) -> bool:
        """Clean the file of the database if a deletion could not; ``False`` if it still cannot be done."""
        if not self._marker.exists():
            return True
        if not self._storage.compact():
            return False
        self._marker.unlink(missing_ok=True)
        return True
