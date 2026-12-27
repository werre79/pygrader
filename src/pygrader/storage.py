"""SQLite WAL storage for submission metadata and serialized grading reports."""

from __future__ import annotations

import contextlib
import os
import sqlite3
from pathlib import Path

from pygrader.models import GradingResult
from pygrader.utils import cleanup_tree, pid_is_alive

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS submissions (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    student_name TEXT NOT NULL,
    filename TEXT NOT NULL,
    status TEXT NOT NULL,
    score REAL,
    max_score REAL NOT NULL,
    duration_ms INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    report_json TEXT NOT NULL,
    owner_pid INTEGER
);
CREATE INDEX IF NOT EXISTS idx_submissions_task_status_created
    ON submissions (task_id, status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_submissions_status_created
    ON submissions (status, created_at DESC);
CREATE TABLE IF NOT EXISTS earlier_results (
    id INTEGER PRIMARY KEY,
    submission_id TEXT NOT NULL,
    report_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_earlier_results_submission
    ON earlier_results (submission_id);
"""

# julianday() compares instants, so legacy local-offset rows sort correctly with UTC ones.
_NEWEST_FIRST = "ORDER BY julianday(created_at) DESC, rowid DESC"
COMPACT_WAIT_MS = 2000


class SubmissionNotFoundError(LookupError):
    """Raised when updating a submission row that does not exist."""


INTERRUPTED_REASON = (
    "Перевірку перервано через перезапуск сервера. Код збережено, викладач може перевірити роботу знову"
)
INTERRUPTED_TRIAL_REASON = "Перевірку перервано через перезапуск сервера. Запустіть її ще раз"


def _owner_is_gone(owner_pid: int | None) -> bool:
    """A row is orphaned if its owner is unknown (legacy row), is us, or no longer runs.

    Our own PID is treated as gone: recovery runs at startup, before this process
    has enqueued anything, so a match can only be a recycled PID of a dead owner.
    """
    if owner_pid is None or owner_pid == os.getpid():
        return True
    return not pid_is_alive(owner_pid)


class SubmissionStorage:
    """Thread-safe SQLite WAL persistence wrapper for grading results."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def _connect(self, *, enable_wal: bool = False) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        try:
            conn.row_factory = sqlite3.Row
            if enable_wal:
                conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
        except Exception:
            conn.close()
            raise
        return conn

    def init_db(self) -> None:
        """Create schema and indexes if absent and enable WAL mode."""
        with contextlib.closing(self._connect(enable_wal=True)) as conn, conn:
            conn.executescript(_SCHEMA_SQL)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(submissions)")}
            if "owner_pid" not in columns:
                conn.execute("ALTER TABLE submissions ADD COLUMN owner_pid INTEGER")

    def save_result(self, result: GradingResult) -> None:
        """Insert a new submission row owned by the current process."""
        report_json = result.model_dump_json()
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO submissions (
                    id, task_id, student_name, filename, status,
                    score, max_score, duration_ms, created_at, report_json, owner_pid
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.submission_id,
                    result.task_id,
                    result.student_name,
                    result.filename,
                    result.status,
                    result.score,
                    result.max_score,
                    result.duration_ms,
                    result.created_at,
                    report_json,
                    os.getpid(),
                ),
            )

    def update_result(self, result: GradingResult) -> None:
        """Update an existing submission row; raise ``SubmissionNotFoundError`` if it is gone."""
        with contextlib.closing(self._connect()) as conn, conn:
            if not self._update(conn, result):
                raise SubmissionNotFoundError(f"Submission {result.submission_id} not found")

    def replace_result(self, result: GradingResult) -> bool:
        """Make ``result`` the valid one and keep the report that was valid; ``False`` if the row is gone."""
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO earlier_results (submission_id, report_json) "
                "SELECT id, report_json FROM submissions WHERE id = ?",
                (result.submission_id,),
            )
            return self._update(conn, result)

    @staticmethod
    def _update(conn: sqlite3.Connection, result: GradingResult) -> bool:
        cursor = conn.execute(
            """
            UPDATE submissions
            SET task_id = ?, student_name = ?, filename = ?, status = ?,
                score = ?, max_score = ?, duration_ms = ?, created_at = ?, report_json = ?
            WHERE id = ?
            """,
            (
                result.task_id,
                result.student_name,
                result.filename,
                result.status,
                result.score,
                result.max_score,
                result.duration_ms,
                result.created_at,
                result.model_dump_json(),
                result.submission_id,
            ),
        )
        return cursor.rowcount > 0

    def delete_submission(self, submission_id: str) -> bool:
        """Delete a finished row with its earlier results; ``False`` if it is gone or being graded.

        The text stays in the free pages of the file until :meth:`compact`.
        """
        with contextlib.closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                "DELETE FROM submissions WHERE id = ? AND status NOT IN ('PENDING', 'RUNNING')",
                (submission_id,),
            )
            if cursor.rowcount == 0:
                return False
            conn.execute("DELETE FROM earlier_results WHERE submission_id = ?", (submission_id,))
        return True

    def compact(self) -> bool:
        """Write the database anew, without what was deleted; ``False`` if others are using it."""
        with contextlib.closing(self._connect()) as conn:
            conn.execute(f"PRAGMA busy_timeout={COMPACT_WAIT_MS};")
            try:
                conn.execute("VACUUM;")
                # The old pages stay in both files until the journal is copied and cut to nothing.
                return conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()[0] == 0
            except sqlite3.OperationalError:
                return False

    def get_submission(self, submission_id: str) -> GradingResult | None:
        """Fetch a single grading report by submission UUID, or ``None`` if absent."""
        with contextlib.closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT report_json FROM submissions WHERE id = ?",
                (submission_id,),
            ).fetchone()
        if row is None:
            return None
        return GradingResult.model_validate_json(row["report_json"])

    def list_submissions(
        self,
        task_id: str | None = None,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[GradingResult]:
        """List grading reports ordered newest-first with optional filters and pagination."""
        clauses: list[str] = []
        params: list[object] = []
        if task_id:
            clauses.append("task_id = ?")
            params.append(task_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        safe_limit = min(max(1, limit), 1000)
        safe_offset = min(max(0, offset), 1 << 62)
        params.extend([safe_limit, safe_offset])
        return self._reports(f"submissions {where_sql} {_NEWEST_FIRST} LIMIT ? OFFSET ?", params)

    def all_submissions(self, task_id: str | None = None) -> list[GradingResult]:
        """Every submission, or every one of a task, newest first."""
        if task_id is None:
            return self._reports(f"submissions {_NEWEST_FIRST}", [])
        return self._reports(f"submissions WHERE task_id = ? {_NEWEST_FIRST}", [task_id])

    def earlier_results(self, submission_id: str) -> list[GradingResult]:
        """Reports that later ones have replaced, newest first."""
        return self._reports("earlier_results WHERE submission_id = ? ORDER BY id DESC", [submission_id])

    def _reports(self, source: str, params: list[object]) -> list[GradingResult]:
        with contextlib.closing(self._connect()) as conn, conn:
            rows = conn.execute(f"SELECT report_json FROM {source}", params).fetchall()
        return [GradingResult.model_validate_json(row["report_json"]) for row in rows]

    def recover_interrupted_runs(self, runs_dir: Path | None = None, *, trials: bool = False) -> int:
        """Transition orphaned ``PENDING``/``RUNNING`` rows to ``INFRA_ERROR`` after restart.

        Rows still owned by another live process (e.g. a concurrent ``pygrader check``) are left
        alone. The code of a submission stays; ``trials`` marks runs of the reference, whose copy goes.
        """
        recovered_records: list[GradingResult] = []
        with contextlib.closing(self._connect()) as conn, conn:
            rows = conn.execute(
                "SELECT id, report_json, owner_pid FROM submissions "
                "WHERE status IN ('PENDING', 'RUNNING')"
            ).fetchall()
            for row in rows:
                if not _owner_is_gone(row["owner_pid"]):
                    continue
                parsed = GradingResult.model_validate_json(row["report_json"])
                recovered = parsed.model_copy(
                    update={
                        "status": "INFRA_ERROR",
                        "score": None,
                        "breakdown": None,
                        "error_reason": INTERRUPTED_TRIAL_REASON if trials else INTERRUPTED_REASON,
                    }
                )
                conn.execute(
                    """
                    UPDATE submissions
                    SET status = ?, score = NULL, report_json = ?
                    WHERE id = ?
                    """,
                    (recovered.status, recovered.model_dump_json(), row["id"]),
                )
                recovered_records.append(recovered)

        if runs_dir is not None:
            for rec in recovered_records:
                run_dir = runs_dir / rec.submission_id
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "results.json").write_text(
                    rec.model_dump_json(indent=2), encoding="utf-8"
                )
                if trials:
                    cleanup_tree(run_dir / "submission")
        return len(recovered_records)
