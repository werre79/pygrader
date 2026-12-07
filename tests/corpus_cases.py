"""Acceptance corpus of realistic student submissions: loader and payload builders.

Each case lives in ``tests/acceptance/corpus/<case_id>/`` as ``case.json`` plus a ``files/``
directory. ``response_must_not_contain`` may use the host tokens ``{home}`` and ``{tmp}``: the
loader replaces them with this machine's home and temp directories, so a leak check looks for
the real host paths instead of a guessed ``/home/``. The pytest acceptance test and the course-day simulation script both read the
corpus through this module, so the expectations are written once.
"""

from __future__ import annotations

import io
import json
import random
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from pygrader.grader import MAX_SUBMISSION_BYTES, SubmissionInput
from pygrader.models import SubmissionStatus

CORPUS_ROOT: Path = Path(__file__).parent / "acceptance" / "corpus"

Mode = Literal["code_text", "py_file", "zip_dir", "raw_file", "generated_oversize_zip"]

CODE_ENTRY = "solution.py"
ZIP_NAME = "submission.zip"
OVERSIZE_ENTRY = "calc/__init__.py"
OVERSIZE_BYTES = MAX_SUBMISSION_BYTES + 1024
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)

_MODES = frozenset(get_args(Mode))
_STATUSES = frozenset(get_args(SubmissionStatus))
_FEATURES = frozenset(f"F{n}" for n in range(1, 8))
_REQUIRED_KEYS = frozenset(
    {
        "id",
        "task_id",
        "features",
        "mode",
        "expected_status",
        "score_min",
        "score_max",
        "deterministic",
        "pytest",
        "why",
    }
)
_OPTIONAL_KEYS = frozenset(
    {"expected_http", "response_must_contain", "response_must_not_contain", "covered_by"}
)


# Host-path tokens for ``response_must_not_contain``; resolved at load time, on this machine.
HOST_TOKENS: dict[str, Callable[[], Path]] = {
    "{home}": Path.home,
    "{tmp}": lambda: Path(tempfile.gettempdir()),
}


class CorpusCaseError(ValueError):
    """Raised when a corpus case directory holds malformed or contradictory metadata."""


@dataclass(frozen=True)
class Case:
    """One corpus submission with its hand-derived expectations."""

    id: str
    task_id: str
    features: tuple[str, ...]
    mode: Mode
    expected_status: frozenset[str]
    score_min: float | None
    score_max: float | None
    deterministic: bool
    expected_http: dict[str, int]
    must_contain: tuple[str, ...]
    must_not_contain: tuple[str, ...]
    covered_by: str | None
    pytest: bool
    why: str
    dir: Path


def _str_tuple(case_id: str, key: str, value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise CorpusCaseError(f"case {case_id}: {key} must be a list of strings")
    return tuple(value)


def _expand_host_tokens(markers: tuple[str, ...]) -> tuple[str, ...]:
    """Replace host tokens with real paths; drop a marker whose path is the filesystem root.

    A root (``HOME=/`` in some containers) would turn the marker into ``/``, which every
    response contains, so such a marker cannot tell a leak from normal output.
    """
    expanded: list[str] = []
    for marker in markers:
        value: str | None = marker
        for token, resolve in HOST_TOKENS.items():
            if value is not None and token in value:
                path = resolve()
                value = value.replace(token, str(path)) if len(path.parts) > 1 else None
        if value is not None:
            expanded.append(value)
    return tuple(expanded)


def _optional_score(case_id: str, key: str, value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise CorpusCaseError(f"case {case_id}: {key} must be a number or null")
    return float(value)


def _parse_case(case_dir: Path) -> Case:
    label = case_dir.name
    try:
        data = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorpusCaseError(f"case {label}: cannot read case.json: {exc}") from exc
    if not isinstance(data, dict):
        raise CorpusCaseError(f"case {label}: case.json must hold an object")

    unknown = set(data) - _REQUIRED_KEYS - _OPTIONAL_KEYS
    if unknown:
        raise CorpusCaseError(f"case {label}: unknown key(s) {sorted(unknown)}")
    missing = _REQUIRED_KEYS - set(data)
    if missing:
        raise CorpusCaseError(f"case {label}: missing required key(s) {sorted(missing)}")

    case_id = data["id"]
    if case_id != label:
        raise CorpusCaseError(f"case {label}: id {case_id!r} does not match its directory name")

    mode = data["mode"]
    if mode not in _MODES:
        raise CorpusCaseError(f"case {label}: unknown mode {mode!r}")

    raw_status = data["expected_status"]
    statuses = [raw_status] if isinstance(raw_status, str) else raw_status
    if not isinstance(statuses, list) or not statuses:
        raise CorpusCaseError(f"case {label}: expected_status must be a string or a non-empty list")
    bad = [s for s in statuses if s not in _STATUSES]
    if bad:
        raise CorpusCaseError(f"case {label}: unknown status(es) {bad}")
    if isinstance(raw_status, list) and data["deterministic"]:
        raise CorpusCaseError(
            f"case {label}: a list of allowed statuses contradicts deterministic: true"
        )

    score_min = _optional_score(label, "score_min", data["score_min"])
    score_max = _optional_score(label, "score_max", data["score_max"])
    if (score_min is None) != (score_max is None):
        raise CorpusCaseError(f"case {label}: score_min and score_max must both be null or numbers")
    if score_min is not None and score_max is not None and score_min > score_max:
        raise CorpusCaseError(f"case {label}: score_min {score_min} > score_max {score_max}")

    features = _str_tuple(label, "features", data["features"])
    if not features or set(features) - _FEATURES:
        raise CorpusCaseError(f"case {label}: features must be a non-empty subset of F1..F7")

    expected_http = data.get("expected_http", {})
    if not isinstance(expected_http, dict) or not all(
        isinstance(k, str) and isinstance(v, int) for k, v in expected_http.items()
    ):
        raise CorpusCaseError(f"case {label}: expected_http must map channel names to status codes")

    for key in ("deterministic", "pytest"):
        if not isinstance(data[key], bool):
            raise CorpusCaseError(f"case {label}: {key} must be a boolean")
    covered_by = data.get("covered_by")
    if covered_by is not None and not isinstance(covered_by, str):
        raise CorpusCaseError(f"case {label}: covered_by must be a string or absent")
    if not isinstance(data["why"], str) or not data["why"].strip():
        raise CorpusCaseError(f"case {label}: why must be a non-empty string")
    if not (case_dir / "files").is_dir() and mode != "generated_oversize_zip":
        raise CorpusCaseError(f"case {label}: mode {mode} needs a files/ directory")

    return Case(
        id=case_id,
        task_id=str(data["task_id"]),
        features=features,
        mode=mode,
        expected_status=frozenset(statuses),
        score_min=score_min,
        score_max=score_max,
        deterministic=data["deterministic"],
        expected_http=dict(expected_http),
        must_contain=_str_tuple(label, "response_must_contain", data.get("response_must_contain", [])),
        must_not_contain=_expand_host_tokens(
            _str_tuple(label, "response_must_not_contain", data.get("response_must_not_contain", []))
        ),
        covered_by=covered_by,
        pytest=data["pytest"],
        why=data["why"],
        dir=case_dir,
    )


def load_cases(root: Path = CORPUS_ROOT) -> list[Case]:
    """Load and validate every case directory under ``root``, sorted by id."""
    cases = [_parse_case(case_dir) for case_dir in sorted(root.iterdir()) if case_dir.is_dir()]
    return sorted(cases, key=lambda case: case.id)


def _zip_entry(name: str, data: bytes, compress_type: int) -> tuple[zipfile.ZipInfo, bytes]:
    info = zipfile.ZipInfo(name, date_time=_ZIP_EPOCH)
    info.compress_type = compress_type
    info.external_attr = 0o644 << 16
    return info, data


def _zip_files_dir(files_dir: Path) -> bytes:
    """Pack ``files_dir`` into a reproducible archive (sorted names, fixed timestamps)."""
    paths = sorted(
        (p for p in files_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(files_dir).as_posix(),
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for path in paths:
            info, data = _zip_entry(
                path.relative_to(files_dir).as_posix(), path.read_bytes(), zipfile.ZIP_DEFLATED
            )
            zf.writestr(info, data)
    return buf.getvalue()


def _stored_zip(name: str, data: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        info, payload = _zip_entry(name, data, zipfile.ZIP_STORED)
        zf.writestr(info, payload)
    return buf.getvalue()


def _oversize_zip() -> bytes:
    """Build a valid stored archive of exactly ``OVERSIZE_BYTES`` bytes.

    The single entry is valid Python padded with comment lines of seeded random hex, so the
    archive is reproducible and stays above the 2 MiB submission limit.
    """
    overhead = len(_stored_zip(OVERSIZE_ENTRY, b""))
    body_len = OVERSIZE_BYTES - overhead
    rng = random.Random(2026)
    lines = [b"VALUE = 1\n"]
    size = len(lines[0])
    while size < body_len:
        line = b"# " + rng.randbytes(38).hex().encode("ascii") + b"\n"
        lines.append(line)
        size += len(line)
    body = b"".join(lines)[:body_len]
    blob = _stored_zip(OVERSIZE_ENTRY, body)
    if len(blob) != OVERSIZE_BYTES:
        raise AssertionError(f"oversize archive is {len(blob)} bytes, expected {OVERSIZE_BYTES}")
    return blob


def case_payload(case: Case) -> tuple[str | None, str | None, bytes | None]:
    """Return ``(code_text, file_name, file_bytes)`` exactly as a student would submit it."""
    files_dir = case.dir / "files"
    match case.mode:
        case "code_text":
            raw = (files_dir / CODE_ENTRY).read_bytes()
            # Decode without newline translation or BOM stripping: the grader must see the paste.
            return raw.decode("utf-8"), None, None
        case "py_file":
            return None, CODE_ENTRY, (files_dir / CODE_ENTRY).read_bytes()
        case "zip_dir":
            return None, ZIP_NAME, _zip_files_dir(files_dir)
        case "raw_file":
            entries = [p for p in files_dir.iterdir() if p.is_file()]
            if len(entries) != 1:
                raise CorpusCaseError(f"case {case.id}: raw_file needs exactly one file in files/")
            return None, entries[0].name, entries[0].read_bytes()
        case "generated_oversize_zip":
            return None, ZIP_NAME, _oversize_zip()
    raise CorpusCaseError(f"case {case.id}: unknown mode {case.mode!r}")


def to_submission_input(case: Case, student: str) -> SubmissionInput:
    """Wrap a case payload into the grader's input dataclass."""
    code_text, file_name, file_bytes = case_payload(case)
    return SubmissionInput(
        student_name=student,
        code_text=code_text,
        file_name=file_name,
        file_bytes=file_bytes,
    )
