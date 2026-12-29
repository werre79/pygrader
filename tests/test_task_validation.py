from __future__ import annotations

import io
import zipfile

import pytest

from pygrader.libraries import LIBRARIES
from pygrader.models import RuffRulesConfig
from pygrader.task_validation import (
    MAX_SUITE_FILES,
    build_spec,
    parse_csv_list,
    validate_random,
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
    assert spec.libraries == ()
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


@pytest.mark.parametrize(
    ("ticked", "libraries"),
    [
        ((), ()),
        (("numpy",), ("numpy",)),
        (("matplotlib",), ("numpy", "matplotlib")),
        (("scipy", "pandas"), ("numpy", "pandas", "scipy")),
    ],
)
def test_build_spec_reads_libraries(ticked: tuple[str, ...], libraries: tuple[str, ...]) -> None:
    spec, errors = build_spec(_form(**{f"library_{name}": "on" for name in ticked}), "demo_sum")
    assert errors == [] and spec is not None and spec.libraries == libraries


@pytest.mark.parametrize("limits", [{"memory_mb": "64"}, {"cpus": "0.2"}, {"memory_mb": "64", "cpus": "0.2"}])
def test_form_says_what_libraries_need(limits: dict[str, str]) -> None:
    assert build_spec(_form(library_numpy="on", **limits), "demo_sum") == (
        None,
        ["Завдання з бібліотеками потребує щонайменше 128 МіБ пам’яті й 0,25 процесора"],
    )
    spec, errors = build_spec(_form(**limits), "demo_sum")
    assert errors == [] and spec is not None


@pytest.mark.parametrize("bad_id", ["../x", "a b", "", "-x"])
def test_build_spec_rejects_bad_task_id(bad_id: str) -> None:
    spec, errors = build_spec(_form(), bad_id)
    assert spec is None
    assert errors


def test_form_with_random_data() -> None:
    weights = {"weight_hidden": "20", "weight_random": "20"}
    text = "\r\n# сума\r\nadd(1, integers(0, 9))\r\n\r\n"
    spec, errors = build_spec(_form(random_data=text, **weights), "demo_sum")
    assert errors == [] and spec is not None and spec.weights.random_data == 20
    assert spec.random_data == "\n# сума\nadd(1, integers(0, 9))"  # the lines keep their numbers

    spec, errors = build_spec(_form(random_data=" \r\n", weight_random="0"), "demo_sum")
    assert errors == [] and spec is not None and (spec.random_data, spec.weights.random_data) == ("", 0)

    for form, words in [
        (_form(random_data=text, weight_random="0"), "опис"),
        (_form(random_data=text), "опис"),
        (_form(random_data="", **weights), "опис"),
        (_form(random_data=text, weight_hidden="20", weight_random="20%"), "Вага випадкових даних"),
        (_form(random_data=text, weight_hidden="60", weight_random="-20"), "Ваги"),
    ]:
        spec, errors = build_spec(form, "demo_sum")
        assert spec is None and len(errors) == 1 and words in errors[0], errors


def test_description_is_compared_with_the_reference() -> None:
    single = ("solution.py", b"def add(a, b):\n    return a + b\n")
    archive = ("calc.zip", _zip({"calc/__init__.py": b"", "calc/core.py": b"from .ops import add\n", "calc/ops.py": single[1]}))
    for reference, entry in ((single, "solution.py"), (archive, "calc/core.py")):
        assert validate_random("add(1, integers(0, 9))", reference, entry, ()) == []
        [message] = validate_random("add(1, 2)\n\nadd(np.pi, 2)", reference, entry, ())
        assert message.startswith("Випадкові дані") and "рядок 3" in message and "numpy" in message
        assert validate_random("add(np.pi, 2)", reference, entry, ("numpy",)) == []


@pytest.mark.parametrize("data", [b"def add(a, b:\n", b"add = " + b"-" * 9000 + b"1\n"])
def test_reference_that_cannot_be_read(data: bytes) -> None:
    archive = _zip({"calc/__init__.py": b"", "calc/core.py": b"from .ops import add\n", "calc/ops.py": data})
    [message] = validate_random("sub(1, 2)", ("calc.zip", archive), "calc/core.py", ())
    assert message.startswith("Еталонний") and "calc/ops.py" in message and "None" not in message


@pytest.mark.parametrize("line", [
    "from hypothesis.stateful import RuleBasedStateMachine, rule",
    "from hypothesis import given, stateful",
    "import hypothesis.stateful as machine",
])
def test_stateful_machine_is_refused(line: str) -> None:
    [message] = validate_suite({"test_a.py": line.encode() + b"\n" + OK_TEST}, "Приховані тести")
    assert "test_a.py" in message and "hypothesis.stateful" in message and "«|»" in message
    assert validate_suite({"test_a.py": b"from hypothesis import given, strategies as st\n" + OK_TEST}, "Приховані тести") == []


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


@pytest.mark.parametrize(
    ("line", "problem"),
    [
        ("import pandas as pd", "pandas, але цю бібліотеку"),
        ("import json, pandas.testing", "pandas, але цю бібліотеку"),
        ("from scipy.stats import norm", "scipy, але цю бібліотеку"),
        ("def draw():\n    import matplotlib.pyplot as plt", "matplotlib, але цю бібліотеку"),
        ("from mpl_toolkits import mplot3d", "mpl_toolkits, але бібліотеку matplotlib"),
        ("import dateutil", "dateutil, але бібліотеку pandas"),
    ],
)
def test_import_of_a_library_that_is_not_ticked(line: str, problem: str) -> None:
    files = {"test_a.py": OK_TEST, "helpers.py": line.encode() + b"\n"}
    message = f"Видимі тести: helpers.py імпортує {problem} в завданні не позначено"
    assert validate_suite(files, "Видимі тести", ("numpy",)) == [message]
    assert validate_suite(files, "Видимі тести") == [message]
    assert validate_suite(files, "Видимі тести", LIBRARIES) == []


def test_import_that_is_allowed() -> None:
    code = b"import json\nimport numpy as np\nimport requests\nfrom .pandas import x\nfrom solution import pandas\n" + OK_TEST
    assert validate_suite({"test_a.py": code}, "Видимі тести", ("numpy",)) == []
    own = {"test_a.py": b"import cycler\n" + OK_TEST, "cycler.py": b"x = 1\n"}
    assert validate_suite(own, "Видимі тести") == []


def test_one_message_for_one_library_of_a_file() -> None:
    code = b"import pandas\nimport pandas as pd\nimport scipy\n" + OK_TEST
    assert validate_suite({"test_a.py": code}, "Приховані тести") == [
        "Приховані тести: test_a.py імпортує pandas, але цю бібліотеку в завданні не позначено",
        "Приховані тести: test_a.py імпортує scipy, але цю бібліотеку в завданні не позначено",
    ]
