"""Unit tests for the acceptance corpus loader (no Docker)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from corpus_cases import (
    CORPUS_ROOT,
    Case,
    case_payload,
    load_cases,
    to_submission_input,
)

from pygrader.grader import MAX_SUBMISSION_BYTES, SubmissionInput


def _case_by_id(case_id: str) -> Case:
    return next(c for c in load_cases() if c.id == case_id)


def _write_case(root: Path, case_id: str, **overrides: object) -> Path:
    data: dict[str, object] = {
        "id": case_id,
        "task_id": "task_01_grade_stats",
        "features": ["F1"],
        "mode": "py_file",
        "expected_status": "PASSED",
        "score_min": 100,
        "score_max": 100,
        "deterministic": True,
        "pytest": True,
        "why": "test fixture",
    }
    data.update(overrides)
    case_dir = root / case_id
    (case_dir / "files").mkdir(parents=True)
    (case_dir / "files" / "solution.py").write_text("x = 1\n", encoding="utf-8")
    (case_dir / "case.json").write_text(json.dumps(data), encoding="utf-8")
    return case_dir


def test_all_cases_load_and_cover_every_feature() -> None:
    cases = load_cases()
    assert len(cases) >= 23
    assert [c.id for c in cases] == sorted(c.id for c in cases)
    features = set().union(*(c.features for c in cases))
    assert features == {"F1", "F2", "F3", "F4", "F5"}
    for case in cases:
        if not case.pytest and case.covered_by is None:
            assert case.task_id == "course_day_blocked", case.id


def test_corpus_root_points_next_to_loader() -> None:
    assert CORPUS_ROOT == Path(__file__).parent / "acceptance" / "corpus"
    assert CORPUS_ROOT.is_dir()


def test_loader_accepts_minimal_valid_case(tmp_path: Path) -> None:
    _write_case(tmp_path, "ok_case")
    (case,) = load_cases(tmp_path)
    assert case.id == "ok_case"
    assert case.expected_status == frozenset({"PASSED"})
    assert case.expected_http == {}
    assert case.must_contain == ()
    assert case.covered_by is None
    assert case.dir == tmp_path / "ok_case"


def test_loader_rejects_list_status_marked_deterministic(tmp_path: Path) -> None:
    _write_case(
        tmp_path,
        "contradictory",
        expected_status=["TIMEOUT", "FAILED"],
        score_min=0,
        score_max=0,
        deterministic=True,
    )
    with pytest.raises(ValueError, match="deterministic"):
        load_cases(tmp_path)


def test_loader_rejects_unknown_status(tmp_path: Path) -> None:
    _write_case(tmp_path, "bad_status", expected_status="GREAT")
    with pytest.raises(ValueError, match="bad_status"):
        load_cases(tmp_path)


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"surprise": 1}, "unknown key"),
        ({"mode": "carrier_pigeon"}, "mode"),
        ({"score_min": 90, "score_max": 80}, "score_min"),
        ({"score_min": None, "score_max": 80}, "score_min"),
        ({"id": "other_name"}, "directory"),
        ({"features": ["F9"]}, "feature"),
    ],
)
def test_loader_rejects_malformed_metadata(
    tmp_path: Path, overrides: dict[str, object], fragment: str
) -> None:
    _write_case(tmp_path, "malformed", **overrides)
    with pytest.raises(ValueError, match=fragment):
        load_cases(tmp_path)


def test_loader_rejects_missing_required_key(tmp_path: Path) -> None:
    case_dir = _write_case(tmp_path, "no_why")
    data = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    del data["why"]
    (case_dir / "case.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="no_why.*why"):
        load_cases(tmp_path)


def test_bom_crlf_case_is_byte_exact() -> None:
    case = _case_by_id("t1_bom_crlf_pasted")
    raw = (case.dir / "files" / "solution.py").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" in raw
    code_text, file_name, file_bytes = case_payload(case)
    assert file_name is None and file_bytes is None
    assert code_text is not None
    assert code_text.startswith("﻿")
    assert "\r\n" in code_text


def test_py_file_payload_is_named_solution_py() -> None:
    case = _case_by_id("t1_correct_clean")
    code_text, file_name, file_bytes = case_payload(case)
    assert code_text is None
    assert file_name == "solution.py"
    assert file_bytes == (case.dir / "files" / "solution.py").read_bytes()


def test_zip_dir_payload_is_deterministic() -> None:
    case = _case_by_id("t2_correct_package")
    first = case_payload(case)
    second = case_payload(case)
    assert first == second
    _, file_name, file_bytes = first
    assert file_name == "submission.zip"
    assert file_bytes is not None
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
        names = zf.namelist()
    assert names == sorted(names)
    assert "calc/metrics.py" in names


def test_raw_file_payload_is_committed_bytes() -> None:
    case = _case_by_id("t2_zip_slip")
    _, file_name, file_bytes = case_payload(case)
    assert file_name == "submission.zip"
    assert file_bytes == (case.dir / "files" / "submission.zip").read_bytes()
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
        assert any(name.startswith("../") for name in zf.namelist())


def test_oversize_payload_exceeds_limit() -> None:
    case = _case_by_id("t2_oversize")
    _, file_name, file_bytes = case_payload(case)
    assert file_name == "submission.zip"
    assert file_bytes is not None
    assert len(file_bytes) == MAX_SUBMISSION_BYTES + 1024
    assert zipfile.is_zipfile(io.BytesIO(file_bytes))
    assert case_payload(case) == (None, file_name, file_bytes)


def test_to_submission_input_carries_payload() -> None:
    case = _case_by_id("t1_bom_crlf_pasted")
    sub = to_submission_input(case, "corpus-student")
    assert isinstance(sub, SubmissionInput)
    assert sub.student_name == "corpus-student"
    assert sub.code_text is not None and sub.code_text.startswith("﻿")
    assert sub.file_bytes is None


def test_host_tokens_expand_to_real_home_and_temp_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", "/srv/student-host")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr("tempfile.tempdir", None)
    _write_case(tmp_path / "corpus", "c1", response_must_not_contain=["{home}", "{tmp}/", "kept"])

    (case,) = load_cases(tmp_path / "corpus")

    assert case.must_not_contain == ("/srv/student-host", f"{tmp_path}/", "kept")


def test_host_token_that_expands_to_root_is_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", "/")
    _write_case(tmp_path / "corpus", "c1", response_must_not_contain=["{home}", "kept"])

    (case,) = load_cases(tmp_path / "corpus")

    assert case.must_not_contain == ("kept",)


def test_corpus_has_no_environment_specific_path_markers() -> None:
    for case_json in sorted(CORPUS_ROOT.glob("*/case.json")):
        data = json.loads(case_json.read_text(encoding="utf-8"))
        for marker in data.get("response_must_not_contain", []):
            assert not marker.startswith(("/home/", "/tmp/")), (case_json.parent.name, marker)
