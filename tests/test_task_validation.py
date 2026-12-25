from __future__ import annotations

import io
import zipfile

import pytest

from pygrader.models import RuffRulesConfig
from pygrader.task_validation import (
    MAX_SUITE_FILES,
    build_spec,
    parse_csv_list,
    validate_reference,
    validate_suite,
)

OK_TEST = b"def test_a():\n    assert True\n"


def _form(**overrides: str) -> dict[str, str]:
    form = {
        "title": "Сума",
        "description": "Рядок 1\nРядок 2",
        "entry_file": "solution.py",
        "weight_visible": "40",
        "weight_hidden": "40",
        "weight_static": "20",
        "timeout_s": "10",
        "memory_mb": "256",
        "cpus": "1",
        "pids_limit": "64",
    }
    form.update(overrides)
    return form


def _zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_build_spec_accepts_defaults() -> None:
    spec, errors = build_spec(_form(), "demo_sum")
    assert errors == []
    assert spec is not None
    assert spec.id == "demo_sum"
    assert spec.profile == "cs1"
    assert spec.ruff_rules == RuffRulesConfig()
    assert spec.description == "Рядок 1\nРядок 2"


def test_build_spec_reads_advanced_ruff_fields() -> None:
    spec, errors = build_spec(
        _form(
            ruff_select="E, F",
            ruff_banned_apis="socket",
            ruff_block_codes="",
            ruff_max_complexity="5",
            ruff_penalty="1.5",
            ruff_block_on_violation="on",
        ),
        "demo_sum",
    )
    assert errors == []
    assert spec is not None
    assert spec.ruff_rules.select == ["E", "F"]
    assert spec.ruff_rules.banned_apis == ["socket"]
    assert spec.ruff_rules.block_codes == []
    assert spec.ruff_rules.max_complexity == 5
    assert spec.ruff_rules.penalty_per_issue == 1.5
    assert spec.ruff_rules.block_on_violation is True


@pytest.mark.parametrize(
    ("overrides", "needle"),
    [
        ({"weight_visible": "50"}, "100"),
        ({"entry_file": "solution.txt"}, ".py"),
        ({"entry_file": "bisect.py"}, "like a module of Python"),
        ({"entry_file": "string/core.py"}, "like a module of Python"),
        ({"timeout_s": "0"}, "60"),
        ({"timeout_s": "61"}, "60"),
        ({"memory_mb": "2048"}, "1024"),
        ({"pids_limit": "8"}, "16"),
        ({"cpus": "8"}, "4"),
        ({"title": "  "}, "Назва"),
        ({"description": ""}, "Умова"),
        ({"weight_visible": "abc"}, "число"),
    ],
)
def test_build_spec_reports_each_problem(overrides: dict[str, str], needle: str) -> None:
    spec, errors = build_spec(_form(**overrides), "demo_sum")
    assert spec is None
    assert errors and any(needle in e for e in errors), errors


@pytest.mark.parametrize("bad_id", ["../x", "a b", "", "-x"])
def test_build_spec_rejects_bad_task_id(bad_id: str) -> None:
    spec, errors = build_spec(_form(), bad_id)
    assert spec is None
    assert errors


def test_parse_csv_list() -> None:
    assert parse_csv_list(" E, F ,,W ") == ["E", "F", "W"]
    assert parse_csv_list("") == []


@pytest.mark.parametrize(
    ("files", "needle"),
    [
        ({"helpers.py": b"x = 1\n"}, "test_"),
        ({"test_x.py": b"def test_a(:\n    pass\n"}, "test_x.py"),
        (
            {
                "test_x.py": b"import pickle\nfrom solution import save\n\n"
                b"def test_a(tmp_path):\n    assert pickle.loads(save(tmp_path)) == 1\n"
            },
            "pickle",
        ),
        ({"../evil.py": OK_TEST, "test_a.py": OK_TEST}, "evil"),
        ({"test_x.py": b"def helper():\n    return 1\n"}, "жодного тесту"),
    ],
)
def test_validate_suite_rejects(files: dict[str, bytes], needle: str) -> None:
    errors = validate_suite(files, "Видимі тести")
    assert errors and any(needle in e for e in errors), errors
    assert all(e.startswith("Видимі тести") for e in errors)


def test_validate_suite_rejects_too_many_files() -> None:
    files = {f"test_{i}.py": OK_TEST for i in range(MAX_SUITE_FILES + 1)}
    errors = validate_suite(files, "Приховані тести")
    assert errors and any(str(MAX_SUITE_FILES) in e for e in errors)


def test_validate_suite_reports_syntax_error_line() -> None:
    errors = validate_suite({"test_x.py": b"x = 1\ndef test_a(:\n    pass\n"}, "Видимі тести")
    assert any("test_x.py" in e and "2" in e for e in errors), errors


def test_validate_suite_accepts_helper_data_files() -> None:
    files = {"test_a.py": OK_TEST, "data.csv": b"a,b\n1,2\n", "helpers.py": b"X = 1\n", "x_test.py": OK_TEST}
    assert validate_suite(files, "Видимі тести") == []


def test_reference_zip_without_entry_file_is_rejected() -> None:
    bad_zip = _zip({"other/core.py": b"x = 1\n"})
    assert validate_reference("ref.zip", bad_zip, "calc/core.py")
    errors = validate_reference("core.py", b"x = 1\n", "calc/core.py")
    assert errors and any(".zip" in e for e in errors)
    errors = validate_reference("solution.zip", bad_zip, "solution.py")
    assert errors and any(".py" in e for e in errors)


def test_reference_valid_single_file_and_zip_pass() -> None:
    assert validate_reference("solution.py", b"def f():\n    return 1\n", "solution.py") == []
    good_zip = _zip({"calc/__init__.py": b"", "calc/core.py": b"x = 1\n"})
    assert validate_reference("calc.zip", good_zip, "calc/core.py") == []


def test_validate_suite_accepts_parametrized_tests() -> None:
    code = (
        b"import pytest\n\n@pytest.mark.parametrize('a', [1, 2])\n"
        b"def test_a(a):\n    assert a\n"
    )
    assert validate_suite({"test_a.py": code}, "Видимі тести") == []
