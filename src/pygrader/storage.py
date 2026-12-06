"""SQLite WAL storage for submission metadata and serialized grading reports."""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path

from pygrader.models import GradingResult
from pygrader.utils import cleanup_tree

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
    report_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_submissions_task_status_created
    ON submissions (task_id, status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_submissions_status_created
    ON submissions (status, created_at DESC);
"""

INTERRUPTED_REASON = "Перевірку перервано через перезапуск сервера — надішліть повторно"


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

    def save_result(self, result: GradingResult) -> None:
        """Insert a new submission row into SQLite."""
        report_json = result.model_dump_json()
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO submissions (
                    id, task_id, student_name, filename, status,
                    score, max_score, duration_ms, created_at, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                ),
            )

    def update_result(self, result: GradingResult) -> None:
        """Update an existing submission row with the latest grading report."""
        report_json = result.model_dump_json()
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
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
                    report_json,
                    result.submission_id,
                ),
            )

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
        query = (
            f"SELECT report_json FROM submissions {where_sql} "
            # julianday() compares instants, so legacy local-offset rows sort correctly with UTC ones.
            "ORDER BY julianday(created_at) DESC, rowid DESC LIMIT ? OFFSET ?"
        )
        with contextlib.closing(self._connect()) as conn, conn:
            rows = conn.execute(query, params).fetchall()
        return [GradingResult.model_validate_json(row["report_json"]) for row in rows]

    def recover_interrupted_runs(self, runs_dir: Path | None = None) -> int:
        """Transition unfinished ``PENDING``/``RUNNING`` rows after restart to ``INFRA_ERROR``."""
        recovered_records: list[GradingResult] = []
        with contextlib.closing(self._connect()) as conn, conn:
            rows = conn.execute(
                "SELECT id, report_json FROM submissions WHERE status IN ('PENDING', 'RUNNING')"
            ).fetchall()
            for row in rows:
                parsed = GradingResult.model_validate_json(row["report_json"])
                recovered = parsed.model_copy(
                    update={
                        "status": "INFRA_ERROR",
                        "score": None,
                        "breakdown": None,
                        "error_reason": INTERRUPTED_REASON,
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
                sub_dir = run_dir / "submission"
                if sub_dir.exists():
                    cleanup_tree(sub_dir)
        return len(recovered_records)
