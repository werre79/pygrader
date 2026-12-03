"""Host-side AST syntax verification and dynamic Ruff static analysis."""

from __future__ import annotations

import ast
import json
import subprocess
import tempfile
from pathlib import Path

from pygrader.config import resolve_ruff_bin
from pygrader.ingest import InvalidSubmissionError
from pygrader.models import (
    RuffIssue,
    RuffRulesConfig,
    StaticAnalysisResult,
    SyntaxErrorInfo,
)

MAX_REPORTED_RUFF_ISSUES = 200


class InfraToolError(Exception):
    """Raised when an external static-analysis binary fails or times out."""


def check_syntax(submission_dir: Path) -> SyntaxErrorInfo | None:
    """Parse every Python file under submission_dir using host AST without executing code."""
    for py_file in sorted(submission_dir.rglob("*.py")):
        if py_file.is_symlink():
            raise InvalidSubmissionError(
                f"Symlinks are forbidden in submission: {py_file.relative_to(submission_dir).as_posix()}"
            )
        if not py_file.is_file():
            continue
        rel = py_file.relative_to(submission_dir).as_posix()
        try:
            raw_bytes = py_file.read_bytes()
            raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise InvalidSubmissionError(f"File {rel} is not valid UTF-8: {exc}") from exc
        except OSError as exc:
            raise InvalidSubmissionError(f"Failed to read {rel}: {exc}") from exc

        try:
            # Parse raw bytes so PEP 263 coding-cookie mismatches match Python's runtime compiler.
            ast.parse(raw_bytes, filename=rel)
        except SyntaxError as exc:
            line = exc.lineno if exc.lineno and exc.lineno > 0 else None
            offset = exc.offset if exc.offset and exc.offset > 0 else None
            return SyntaxErrorInfo(
                filename=rel,
                line=line,
                offset=offset,
                message=exc.msg or str(exc),
            )
        except (RecursionError, MemoryError) as exc:
            return SyntaxErrorInfo(
                filename=rel,
                line=None,
                offset=None,
                message=f"{type(exc).__name__}: {exc}",
            )
    return None


def _toml_str(value: str) -> str:
    return json.dumps(value)


def write_ruff_config(rules: RuffRulesConfig, path: Path) -> None:
    """Render an isolated temporary ruff.toml overriding repo config and .gitignore."""
    select_items = ", ".join(_toml_str(code) for code in rules.select)
    lines = [
        'target-version = "py314"',
        "respect-gitignore = false",
        "exclude = []",
        "",
        "[lint]",
        f"select = [{select_items}]",
        "",
        "[lint.mccabe]",
        f"max-complexity = {rules.max_complexity}",
    ]
    if rules.banned_apis:
        lines.append("")
        lines.append("[lint.flake8-tidy-imports.banned-api]")
        for api in rules.banned_apis:
            lines.append(
                f"{_toml_str(api)}.msg = {_toml_str(f'Module {api!r} is banned by task policy')}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _normalize_issue_filename(
    raw_name: object,
    submission_dir: Path,
    resolved_root: Path | None = None,
) -> str | None:
    if not isinstance(raw_name, str) or not raw_name:
        return None
    candidate = Path(raw_name)
    root = resolved_root if resolved_root is not None else submission_dir.resolve()
    try:
        if candidate.is_absolute():
            return candidate.resolve().relative_to(root).as_posix()
        return (submission_dir / candidate).resolve().relative_to(root).as_posix()
    except ValueError:
        return candidate.as_posix()


def _normalize_location(raw_loc: object) -> dict[str, int] | None:
    if not isinstance(raw_loc, dict):
        return None
    normalized: dict[str, int] = {}
    for key in ("row", "column"):
        val = raw_loc.get(key)
        if isinstance(val, int):
            normalized[key] = val
    return normalized or None


def _select_bounded_ruff_items(
    items: list[dict[str, object]],
    block_codes: list[str],
    cap: int,
) -> tuple[list[dict[str, object]], int]:
    if len(items) <= cap:
        return items, 0

    kept_cap = max(1, cap - 1)
    blocked_set = set(block_codes)
    selected: list[dict[str, object]] = []
    selected_ids: set[int] = set()
    seen_blocked: set[str] = set()

    # Keep one sample of each distinct blocked rule so POLICY_VIOLATION reporting stays complete.
    for item in items:
        code = str(item.get("code") or "UNKNOWN")
        if code in blocked_set and code not in seen_blocked:
            seen_blocked.add(code)
            selected.append(item)
            selected_ids.add(id(item))
            if len(selected) >= kept_cap:
                break

    if len(selected) < kept_cap:
        for item in items:
            if id(item) in selected_ids:
                continue
            if str(item.get("code") or "UNKNOWN") in blocked_set:
                selected.append(item)
                selected_ids.add(id(item))
                if len(selected) >= kept_cap:
                    break

    if len(selected) < kept_cap:
        for item in items:
            if id(item) in selected_ids:
                continue
            selected.append(item)
            selected_ids.add(id(item))
            if len(selected) >= kept_cap:
                break

    return selected, len(items) - len(selected)


def run_ruff(
    submission_dir: Path,
    rules: RuffRulesConfig,
    ruff_bin: str | None = None,
    timeout_s: int = 30,
) -> list[RuffIssue]:
    """Execute Ruff in JSON mode with --ignore-noqa and dynamic task rules."""
    resolved_ruff = resolve_ruff_bin(ruff_bin)
    with tempfile.TemporaryDirectory(prefix="pygrader_ruff_") as tmp_dir:
        cfg_path = Path(tmp_dir) / "ruff.toml"
        write_ruff_config(rules, cfg_path)
        cmd = [
            resolved_ruff,
            "check",
            "--ignore-noqa",
            "--no-cache",
            "--config",
            str(cfg_path),
            "--output-format=json",
            ".",
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=submission_dir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise InfraToolError(f"Ruff execution failed: {exc}") from exc

    if proc.returncode not in (0, 1):
        err_msg = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        raise InfraToolError(f"Ruff returned unexpected exit code {proc.returncode}: {err_msg}")

    raw_stdout = proc.stdout.strip()
    if not raw_stdout:
        return []
    try:
        decoded = json.loads(raw_stdout)
    except json.JSONDecodeError as exc:
        raise InfraToolError(f"Invalid JSON from Ruff: {exc}") from exc
    if not isinstance(decoded, list):
        raise InfraToolError("Unexpected Ruff JSON payload: expected list")

    dict_items = [item for item in decoded if isinstance(item, dict)]
    selected_items, omitted = _select_bounded_ruff_items(
        dict_items,
        rules.block_codes,
        MAX_REPORTED_RUFF_ISSUES,
    )

    resolved_root = submission_dir.resolve()
    filename_cache: dict[str, str | None] = {}
    issues: list[RuffIssue] = []
    for item in selected_items:
        raw_name = item.get("filename")
        if isinstance(raw_name, str) and raw_name:
            if raw_name not in filename_cache:
                filename_cache[raw_name] = _normalize_issue_filename(
                    raw_name, submission_dir, resolved_root
                )
            norm_name = filename_cache[raw_name]
        else:
            norm_name = None
        issues.append(
            RuffIssue(
                code=str(item.get("code") or "UNKNOWN"),
                message=str(item.get("message") or ""),
                filename=norm_name,
                location=_normalize_location(item.get("location")),
                end_location=_normalize_location(item.get("end_location")),
                penalty=rules.penalty_per_issue,
            )
        )
    if omitted > 0:
        issues.append(
            RuffIssue(
                code="TRUNCATED",
                message=f"{omitted} additional Ruff issue(s) omitted",
                filename=None,
                location=None,
                end_location=None,
                penalty=omitted * rules.penalty_per_issue,
            )
        )
    return issues


def analyze_submission(
    submission_dir: Path,
    rules: RuffRulesConfig,
    ruff_bin: str | None = None,
) -> StaticAnalysisResult:
    """Run host AST syntax verification first, followed by Ruff static analysis if valid."""
    syntax_err = check_syntax(submission_dir)
    if syntax_err is not None:
        return StaticAnalysisResult(
            syntax_valid=False,
            syntax_error=syntax_err,
            ruff_issues=[],
        )
    issues = run_ruff(submission_dir, rules, ruff_bin=ruff_bin)
    return StaticAnalysisResult(
        syntax_valid=True,
        syntax_error=None,
        ruff_issues=issues,
    )
