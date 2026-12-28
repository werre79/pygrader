"""The code of submissions: it stays in ``data/runs/<id>/submission/`` until the teacher deletes it.

And the code that students share with permission: the teacher keeps it in ``data/shared/<task_id>/``.
"""

from __future__ import annotations

import shutil
import sqlite3
import threading
import unicodedata
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from pygrader.config import Settings
from pygrader.similarity import Unreadable, symbols
from pygrader.storage import SubmissionStorage
from pygrader.utils import cleanup_tree, sanitize_display_filename

LEAST_FREE = 200 * 1024 * 1024  # bytes of the disk that are left for the database and for grading
MAX_SHARED_FILES = 20
_LONGEST_NAME = 255  # bytes, a limit of the file system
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


def disk_is_full(settings: Settings) -> bool:
    """Whether there is no room for new works; one student could take the whole disk."""
    return shutil.disk_usage(settings.data_dir).free < LEAST_FREE


def _shared_dir(settings: Settings, task_id: str) -> Path:
    return settings.data_dir / "shared" / task_id


def shared_code(settings: Settings, task_id: str) -> dict[str, bytes]:
    """The files that the teacher gave to everybody, sorted by their names."""
    files: dict[str, bytes] = {}
    for path in sorted(_shared_dir(settings, task_id).glob("*.py")):
        with suppress(OSError):  # it is being removed right now
            files[path.name] = path.read_bytes()
    return files


def add_shared(settings: Settings, task_id: str, file_name: str, data: bytes) -> None:
    """Keep a file of shared code, also in place of one with the same name; ``ValueError`` says why not."""
    given = PurePosixPath(sanitize_display_filename(file_name, "-"))
    if given.suffix.lower() != ".py":
        raise ValueError("Потрібен файл .py.")
    name = f"{given.stem}.py"
    if len(name.encode()) > _LONGEST_NAME:
        raise ValueError("Назва файлу задовга.")
    try:
        data.decode()
        symbols({name: data})
    except UnicodeDecodeError:
        raise ValueError("Файл має бути в кодуванні UTF-8.") from None
    except Unreadable as error:
        raise ValueError(f"Його не можна порівнювати з роботами: {error}.") from None
    kept = shared_code(settings, task_id)
    if name not in kept and len(kept) >= MAX_SHARED_FILES:
        raise ValueError(f"Уже є {MAX_SHARED_FILES} файлів, це найбільше. Спершу приберіть зайвий.")
    folder = _shared_dir(settings, task_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(data)


def remove_shared(settings: Settings, task_id: str, file_name: str) -> None:
    """Remove a file of shared code; any other name does nothing."""
    if file_name in shared_code(settings, task_id):
        (_shared_dir(settings, task_id) / file_name).unlink(missing_ok=True)


def _is_gone(folder: Path) -> bool:
    """Not the same as ``not folder.exists()``: that is also true of a folder that cannot be seen."""
    try:
        folder.lstat()
    except FileNotFoundError:
        return folder.parent.is_dir()  # otherwise its disk may be not connected
    except OSError:
        return False
    return False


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
                if not _is_gone(folder):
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
