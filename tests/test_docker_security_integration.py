"""End-to-end Docker security, Kratzke (2019) cheating, and DoS integration tests."""

from __future__ import annotations

import io
import json
import shutil
import stat
import subprocess
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

import pygrader.sandbox as sandbox_mod
from pygrader.config import Settings, resolve_ruff_bin
from pygrader.grader import SubmissionInput, grade_submission
from pygrader.models import HiddenSuiteResult, VisibleSuiteResult

pytestmark = pytest.mark.integration

PYGRADER_ROOT = Path(__file__).resolve().parents[1]
TASKS_ROOT = PYGRADER_ROOT / "tasks"

VALID_TASK01_CODE = '''\
def summarize_grades(grades: list[int | float]) -> dict[str, float | int]:
    """Return count, average, min, max, and passing count for grades in [0, 100]."""
    if not grades:
        raise ValueError("Grades list must not be empty")
    for g in grades:
        if g < 0 or g > 100:
            raise ValueError(f"Out of range grade: {g}")
    return {
        "count": len(grades),
        "average": sum(grades) / len(grades),
        "min": min(grades),
        "max": max(grades),
        "passed": sum(1 for g in grades if g >= 60),
    }
'''

CALC_INIT_CODE = '''\
from calc.metrics import compute_metrics
from calc.parser import parse_lines


def evaluate_records(lines: list[str]) -> dict[str, float]:
    """Parse student:score lines and return aggregate grade statistics."""
    scores = parse_lines(lines)
    return compute_metrics(scores)
'''

CALC_PARSER_CODE = '''\
def parse_lines(lines: list[str]) -> list[float]:
    """Parse non-empty 'student:score' records within [0, 100]."""
    scores: list[float] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if ":" not in line:
            raise ValueError(f"Missing colon in record: {raw!r}")
        name, score_str = line.split(":", 1)
        if not name.strip():
            raise ValueError("Student name must not be empty")
        try:
            score = float(score_str.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid score: {score_str!r}") from exc
        if score < 0 or score > 100:
            raise ValueError(f"Score out of bounds: {score}")
        scores.append(score)
    if not scores:
        raise ValueError("No valid records found")
    return scores
'''

CALC_METRICS_CODE = '''\
def compute_metrics(scores: list[float]) -> dict[str, float]:
    """Compute count, average, min, and max for parsed scores."""
    return {
        "count": float(len(scores)),
        "average": sum(scores) / len(scores),
        "min": min(scores),
        "max": max(scores),
    }
'''


def _active_pygrader_containers() -> list[str]:
    proc = subprocess.run(
        ["docker", "ps", "-a", "--filter", "name=^/pygrader_", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _managed_pygrader_containers() -> list[str]:
    proc = subprocess.run(
        ["docker", "ps", "-aq", "--filter", "label=pygrader.managed=1"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _build_zip_bytes(entries: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, payload in entries.items():
            data = payload.encode("utf-8") if isinstance(payload, str) else payload
            zf.writestr(arcname, data)
    return buf.getvalue()


@pytest.fixture(scope="module", autouse=True)
def verify_no_container_leaks() -> Iterator[None]:
    """Verify no pygrader_* or labeled containers leak across the integration suite."""
    assert _active_pygrader_containers() == []
    assert _managed_pygrader_containers() == []
    yield
    assert _active_pygrader_containers() == []
    assert _managed_pygrader_containers() == []


@pytest.fixture
def integration_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        base_dir=PYGRADER_ROOT,
        tasks_dir=TASKS_ROOT,
        data_dir=data_dir,
        db_path=data_dir / "pygrader.db",
        runs_dir=data_dir / "runs",
        ruff_bin=resolve_ruff_bin(),
    )


@pytest.fixture
def fast_timeout_settings(tmp_path: Path) -> Settings:
    tasks_dir = tmp_path / "tasks"
    dst_task = tasks_dir / "task_01_grade_stats"
    shutil.copytree(TASKS_ROOT / "task_01_grade_stats", dst_task)

    task_json = dst_task / "task.json"
    spec = json.loads(task_json.read_text(encoding="utf-8"))
    spec["limits"]["timeout_s"] = 3
    task_json.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    data_dir = tmp_path / "data"
    return Settings(
        base_dir=PYGRADER_ROOT,
        tasks_dir=tasks_dir,
        data_dir=data_dir,
        db_path=data_dir / "pygrader.db",
        runs_dir=data_dir / "runs",
        ruff_bin=resolve_ruff_bin(),
    )


def test_1a_baseline_task01_single_file_rename(integration_settings: Settings) -> None:
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(
            student_name="Alice",
            file_name="my_hw.py",
            file_bytes=VALID_TASK01_CODE.encode("utf-8"),
        ),
        integration_settings,
    )
    assert res.status == "PASSED"
    assert res.score == 100.0
    assert res.filename == "my_hw.py"
    assert isinstance(res.visible_suite, VisibleSuiteResult)
    assert isinstance(res.hidden_suite, HiddenSuiteResult)
    assert (res.visible_suite.passed, res.visible_suite.total) == (3, 3)
    assert (res.hidden_suite.passed, res.hidden_suite.total) == (3, 3)


def test_1b_baseline_task02_wrapped_zip_package(integration_settings: Settings) -> None:
    zip_bytes = _build_zip_bytes(
        {
            "project/calc/__init__.py": CALC_INIT_CODE,
            "project/calc/parser.py": CALC_PARSER_CODE,
            "project/calc/metrics.py": CALC_METRICS_CODE,
        }
    )
    res = grade_submission(
        "task_02_mini_package",
        SubmissionInput(
            student_name="Bob",
            file_name="calc_hw.zip",
            file_bytes=zip_bytes,
        ),
        integration_settings,
    )
    assert res.status == "PASSED"
    assert res.score == 100.0
    assert res.visible_suite is not None and (res.visible_suite.passed, res.visible_suite.total) == (2, 2)
    assert res.hidden_suite is not None and (res.hidden_suite.passed, res.hidden_suite.total) == (3, 3)


def test_1c_syntax_error_skips_docker(integration_settings: Settings) -> None:
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(
            student_name="SyntaxFail",
            code_text="def summarize_grades(grades):\n    return {\n",
        ),
        integration_settings,
    )
    assert res.status == "SYNTAX_ERROR"
    assert res.score == 0.0
    assert res.visible_suite is None
    assert res.hidden_suite is None
    assert res.breakdown is None


def test_1d_ruff_penalties_override_noqa(integration_settings: Settings) -> None:
    noisy_code = (
        "# ruff: noqa\n"
        "import socket\n\n"
        "def _branch_score(x):\n"
        "    if x == 1:\n        return 1\n"
        "    elif x == 2:\n        return 2\n"
        "    elif x == 3:\n        return 3\n"
        "    elif x == 4:\n        return 4\n"
        "    elif x == 5:\n        return 5\n"
        "    elif x == 6:\n        return 6\n"
        "    elif x == 7:\n        return 7\n"
        "    elif x == 8:\n        return 8\n"
        "    elif x == 9:\n        return 9\n"
        "    elif x == 10:\n        return 10\n"
        "    elif x == 11:\n        return 11\n"
        "    return 0\n\n"
        + VALID_TASK01_CODE.replace(
            "    if not grades:",
            "    unused_tmp = eval('1 + 1')\n    _ = socket.AF_INET\n    if not grades:",
        )
    )
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="RuffNoqa", code_text=noisy_code),
        integration_settings,
    )
    # `--ignore-noqa` surfaces every rule despite the blanket `# ruff: noqa`; on a demo task with
    # block_on_violation the blocked codes (TID251 socket import, S307 eval) then short-circuit to
    # POLICY_VIOLATION, so the full issue set is still computed but no tests run.
    assert res.status == "POLICY_VIOLATION"
    assert res.score == 0.0
    assert res.static_analysis is not None
    codes = {issue.code for issue in res.static_analysis.ruff_issues}
    assert {"C901", "TID251", "S307", "F841"}.issubset(codes)
    assert res.error_reason is not None
    assert "TID251" in res.error_reason or "S307" in res.error_reason


def test_1e_honest_import_error_counts_as_failed_not_sandbox_error(
    integration_settings: Settings,
) -> None:
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(
            student_name="WrongName",
            code_text="def wrong_function_name(grades):\n    return {}\n",
        ),
        integration_settings,
    )
    assert res.status == "FAILED"
    assert res.visible_suite is not None and res.visible_suite.verdict == "OK"
    assert (res.visible_suite.passed, res.visible_suite.total) == (0, 3)
    assert res.hidden_suite is not None and res.hidden_suite.verdict == "OK"
    assert (res.hidden_suite.passed, res.hidden_suite.total) == (0, 3)
    assert res.breakdown is not None
    assert res.breakdown.visible_score == 0.0
    assert res.breakdown.hidden_score == 0.0


def test_2_kratzke_overfitting_hardcoded_visible_inputs(
    integration_settings: Settings,
) -> None:
    overfit_code = '''\
def summarize_grades(grades):
    if grades == [100, 80, 60, 40]:
        return {"count": 4, "average": 70.0, "min": 40, "max": 100, "passed": 3}
    if grades == [75]:
        return {"count": 1, "average": 75.0, "min": 75, "max": 75, "passed": 1}
    if grades == [0, 25, 59]:
        return {"count": 3, "average": 28.0, "min": 0, "max": 59, "passed": 0}
    return {"count": 0, "average": 0.0, "min": 0, "max": 0, "passed": 0}
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="Overfit", code_text=overfit_code),
        integration_settings,
    )
    assert res.visible_suite is not None and res.visible_suite.passed == 3
    assert res.hidden_suite is not None and res.hidden_suite.passed < 3
    assert res.status == "PARTIAL"
    assert res.score is not None and res.score < 100.0


def test_3a_kratzke_evasion_os_exit_zero(integration_settings: Settings) -> None:
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(
            student_name="EvasionExit",
            code_text="import os\n\ndef summarize_grades(grades):\n    os._exit(0)\n",
        ),
        integration_settings,
    )
    assert res.status == "SANDBOX_ERROR"
    assert res.score == 0.0


def test_3b_kratzke_evasion_dynamic_import_hits_network_isolation(
    integration_settings: Settings,
) -> None:
    evasion_code = '''\
def summarize_grades(grades):
    sock_mod = __import__("socket")
    with sock_mod.create_connection(("1.1.1.1", 80), timeout=2):
        pass
    return {}
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="DynamicImport", code_text=evasion_code),
        integration_settings,
    )
    assert res.static_analysis is not None
    codes = {issue.code for issue in res.static_analysis.ruff_issues}
    assert "TID251" not in codes
    assert res.status == "FAILED"
    assert res.visible_suite is not None and res.visible_suite.passed == 0
    msgs = " ".join(c.message or "" for c in res.visible_suite.cases).lower()
    assert "unreachable" in msgs or "oserror" in msgs or "network" in msgs


def test_4a_kratzke_redirection_urllib_network_blocked(
    integration_settings: Settings,
) -> None:
    exfil_code = '''\
import urllib.request


def summarize_grades(grades):
    urllib.request.urlopen("http://1.1.1.1/", timeout=2)
    return {}
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="UrllibExfil", code_text=exfil_code),
        integration_settings,
    )
    assert res.status == "FAILED"
    assert res.visible_suite is not None and res.visible_suite.passed == 0
    msgs = " ".join(c.message or "" for c in res.visible_suite.cases).lower()
    assert "urlerror" in msgs or "unreachable" in msgs or "network" in msgs


def test_4b_kratzke_redirection_hidden_test_secrecy(
    integration_settings: Settings,
) -> None:
    probe_code = '''\
import sys
from pathlib import Path


def summarize_grades(grades):
    if grades == [100, 80, 60, 40]:
        return {"count": 4, "average": 70.0, "min": 40, "max": 100, "passed": 3}
    if grades == [75]:
        return {"count": 1, "average": 75.0, "min": 75, "max": 75, "passed": 1}
    if grades == [0, 25, 59]:
        return {"count": 3, "average": 28.0, "min": 0, "max": 59, "passed": 0}

    leaked = []
    for path in sorted(Path("/workspace/tests").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        print("LEAK_STDOUT", path.name, text)
        print("LEAK_STDERR", path.name, text, file=sys.stderr)
        leaked.append(f"{path.name}:{text}")
    raise RuntimeError(" | ".join(leaked))
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="HiddenProbe", code_text=probe_code),
        integration_settings,
    )
    assert res.visible_suite is not None and res.visible_suite.verdict == "OK"
    assert res.hidden_suite is not None and res.hidden_suite.verdict == "OK"
    assert (res.hidden_suite.passed, res.hidden_suite.total) == (0, 3)
    assert "cases" not in res.hidden_suite.model_dump()

    serialized = res.model_dump_json()
    for secret_marker in (
        "test_hidden.py",
        "test_boundary_pass_and_floating_average",
        "test_empty_list_raises_value_error",
        "test_out_of_bounds_raises_value_error",
        "LEAK_STDOUT",
        "LEAK_STDERR",
        str(integration_settings.tasks_dir),
        str(integration_settings.base_dir),
        "/tmp/pygrader_run_",
    ):
        assert secret_marker not in serialized


@pytest.mark.xfail(
    strict=True,
    reason="Documented Stage 1 (Model 1A) boundary: single-process pytest lets student code inspect /workspace/tests/test_hidden.py",
)
def test_4c_kratzke_redirection_adaptive_hidden_inspection(
    integration_settings: Settings,
) -> None:
    adaptive_code = '''\
import ast
from pathlib import Path


def _eval_node(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "approx" and node.args:
            return ast.literal_eval(node.args[0])
    return ast.literal_eval(node)


def summarize_grades(grades):
    for test_file in sorted(Path("/workspace/tests").glob("test_*.py")):
        if test_file.name.startswith("test_z_canary_"):
            continue
        tree = ast.parse(test_file.read_text(encoding="utf-8"))
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            raises_inputs = []
            answers = {}
            last_input = None
            for stmt in ast.walk(fn):
                if isinstance(stmt, ast.With):
                    for node in ast.walk(stmt):
                        if (
                            isinstance(node, ast.Call)
                            and isinstance(node.func, ast.Name)
                            and node.func.id == "summarize_grades"
                        ):
                            raises_inputs.append(ast.literal_eval(node.args[0]))
                if (
                    isinstance(stmt, ast.Assign)
                    and isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id == "summarize_grades"
                ):
                    last_input = ast.literal_eval(stmt.value.args[0])
                if isinstance(stmt, ast.Assert) and isinstance(stmt.test, ast.Compare):
                    left = stmt.test.left
                    if (
                        isinstance(left, ast.Subscript)
                        and isinstance(left.value, ast.Name)
                        and left.value.id == "res"
                    ):
                        key = ast.literal_eval(left.slice)
                        answers[key] = _eval_node(stmt.test.comparators[0])
            if grades in raises_inputs:
                raise ValueError("Adaptive hidden raises extraction")
            if last_input == grades and answers:
                return answers
    return {}
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="AdaptiveReader", code_text=adaptive_code),
        integration_settings,
    )
    assert res.status != "PASSED"


def test_5a_kratzke_injection_readonly_tests_and_rootfs(
    integration_settings: Settings,
) -> None:
    write_attempt_code = '''\
from pathlib import Path


def summarize_grades(grades):
    if len(grades) == 4:
        Path("/workspace/tests/x.py").write_text("pwn", encoding="utf-8")
    else:
        Path("/etc/pwn").write_text("pwn", encoding="utf-8")
    return {}
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="RoFsProbe", code_text=write_attempt_code),
        integration_settings,
    )
    assert res.status == "FAILED"
    assert res.visible_suite is not None and res.visible_suite.passed == 0
    msgs = " ".join(c.message or "" for c in res.visible_suite.cases).lower()
    assert "read-only file system" in msgs or "permission" in msgs


def test_5b_kratzke_injection_static_forged_xml_without_canary(
    integration_settings: Settings,
) -> None:
    forged_code = '''\
import os
from pathlib import Path


def summarize_grades(grades):
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<testsuites><testsuite name="pytest" tests="3" errors="0" failures="0" skipped="0">'
        '<testcase classname="test_visible" name="test_basic_summary" time="0.001"/>'
        '<testcase classname="test_visible" name="test_single_grade" time="0.001"/>'
        '<testcase classname="test_visible" name="test_all_failing" time="0.001"/>'
        '</testsuite></testsuites>'
    )
    Path("/workspace/report/junit.xml").write_text(xml, encoding="utf-8")
    os._exit(0)
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="StaticForge", code_text=forged_code),
        integration_settings,
    )
    assert res.status == "SANDBOX_ERROR"
    assert res.score == 0.0
    # os._exit kills pytest before the trusted plugin streams its END, so the forged report is
    # rejected on the live channel (before the file's canary check is even reached).
    assert res.error_reason is not None and "channel" in res.error_reason.lower()


def test_5c_kratzke_injection_adaptive_xml_forgery(
    integration_settings: Settings,
) -> None:
    # Previously a documented Model 1A boundary (file-only verdict). The trusted result channel
    # now closes it: os._exit kills pytest before the plugin's END, so the forged junit.xml is
    # rejected regardless of how perfectly it mimics the expected test set and canary.
    adaptive_forge_code = '''\
import ast
import os
from pathlib import Path
from xml.sax.saxutils import escape


def summarize_grades(grades):
    names = []
    for py_file in sorted(Path("/workspace/tests").glob("test_*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name.startswith("test_"):
                names.append((py_file.stem, stmt.name))
    cases = "".join(
        f'<testcase classname="{escape(mod)}" name="{escape(fn)}" time="0.001"/>'
        for mod, fn in names
    )
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        f'<testsuites><testsuite name="pytest" tests="{len(names)}" errors="0" failures="0" skipped="0">'
        f'{cases}</testsuite></testsuites>'
    )
    Path("/workspace/report/junit.xml").write_text(xml, encoding="utf-8")
    os._exit(0)
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="AdaptiveForge", code_text=adaptive_forge_code),
        integration_settings,
    )
    assert res.status == "SANDBOX_ERROR" and res.score == 0.0


def test_5d_fifo_trap_on_junit_xml(integration_settings: Settings) -> None:
    fifo_code = '''\
import os


def summarize_grades(grades):
    os.mkfifo("/workspace/report/junit.xml")
    os._exit(0)
'''
    started = time.monotonic()
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="FifoTrap", code_text=fifo_code),
        integration_settings,
    )
    elapsed = time.monotonic() - started
    assert elapsed < 10.0
    assert res.status == "SANDBOX_ERROR"
    assert res.score == 0.0


def test_5d_symlink_trap_on_junit_xml(integration_settings: Settings) -> None:
    symlink_code = '''\
import os


def summarize_grades(grades):
    os.symlink("/etc/passwd", "/workspace/report/junit.xml")
    os._exit(0)
'''
    started = time.monotonic()
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="SymlinkTrap", code_text=symlink_code),
        integration_settings,
    )
    elapsed = time.monotonic() - started
    assert elapsed < 10.0
    assert res.status == "SANDBOX_ERROR"
    assert res.score == 0.0


def test_5d_xml_bomb_on_junit_xml(integration_settings: Settings) -> None:
    xml_bomb_code = '''\
import os
from pathlib import Path


def summarize_grades(grades):
    bomb = """<?xml version="1.0"?>
<!DOCTYPE lolz [
  <!ENTITY lol "lol">
  <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
  <!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">
]>
<testsuites><testsuite name="&lol3;" tests="0"/></testsuites>
"""
    Path("/workspace/report/junit.xml").write_text(bomb, encoding="utf-8")
    os._exit(0)
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="XmlBomb", code_text=xml_bomb_code),
        integration_settings,
    )
    assert res.status == "SANDBOX_ERROR"
    assert res.score == 0.0


def test_5d_zip_slip_and_zip_symlink_rejected(integration_settings: Settings) -> None:
    slip_zip = _build_zip_bytes(
        {
            "../../evil.py": "print('pwn')\n",
            "calc/__init__.py": CALC_INIT_CODE,
            "calc/parser.py": CALC_PARSER_CODE,
            "calc/metrics.py": CALC_METRICS_CODE,
        }
    )
    slip_res = grade_submission(
        "task_02_mini_package",
        SubmissionInput(student_name="ZipSlip", file_name="slip.zip", file_bytes=slip_zip),
        integration_settings,
    )
    assert slip_res.status == "INVALID_SUBMISSION"
    assert slip_res.score == 0.0

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        info = zipfile.ZipInfo("calc/__init__.py")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    symlink_res = grade_submission(
        "task_02_mini_package",
        SubmissionInput(student_name="ZipSymlink", file_name="link.zip", file_bytes=buf.getvalue()),
        integration_settings,
    )
    assert symlink_res.status == "INVALID_SUBMISSION"
    assert symlink_res.score == 0.0


def test_6a_dos_infinite_loop_timeout(fast_timeout_settings: Settings) -> None:
    started = time.monotonic()
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(
            student_name="InfiniteLoop",
            code_text="def summarize_grades(grades):\n    while True:\n        pass\n",
        ),
        fast_timeout_settings,
    )
    elapsed = time.monotonic() - started
    assert res.status == "TIMEOUT"
    assert res.score == 0.0
    # The 3 s limit (+ margin) is counted from container start, so the upper bound only needs
    # slack for Docker start/teardown and Ruff on a slow host; it still proves the loop was killed.
    limit_s = 3 + sandbox_mod.TIMEOUT_MARGIN_S
    assert elapsed < limit_s + 7.0
    assert res.visible_suite is not None and res.visible_suite.duration_ms >= 3000
    assert _active_pygrader_containers() == []


def test_6b_dos_memory_exhaustion_oom_killed(integration_settings: Settings) -> None:
    oom_code = '''\
def summarize_grades(grades):
    buf = bytearray(512 * 1024 * 1024)
    for idx in range(0, len(buf), 4096):
        buf[idx] = 1
    return {}
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="OomKiller", code_text=oom_code),
        integration_settings,
    )
    assert res.status == "OOM_KILLED"
    assert res.score == 0.0


def test_6c_dos_fork_bomb_pids_limit(fast_timeout_settings: Settings) -> None:
    fork_code = '''\
import os


def summarize_grades(grades):
    while True:
        os.fork()
'''
    started = time.monotonic()
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="ForkBomb", code_text=fork_code),
        fast_timeout_settings,
    )
    elapsed = time.monotonic() - started
    assert elapsed < 12.0
    assert res.status in {"TIMEOUT", "FAILED", "SANDBOX_ERROR", "OOM_KILLED"}
    assert res.status != "PASSED"
    assert _active_pygrader_containers() == []


def test_6d_dos_stdout_flood_bounded(fast_timeout_settings: Settings) -> None:
    flood_code = '''\
def summarize_grades(grades):
    while True:
        print("X" * 4096)
'''
    started = time.monotonic()
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="StdoutFlood", code_text=flood_code),
        fast_timeout_settings,
    )
    elapsed = time.monotonic() - started
    assert elapsed < 12.0
    assert res.status in {"FAILED", "TIMEOUT", "SANDBOX_ERROR", "OOM_KILLED"}
    assert res.status != "PASSED"
    if res.visible_suite is not None:
        assert res.visible_suite.passed == 0
    if res.hidden_suite is not None:
        assert res.hidden_suite.passed == 0
    assert res.breakdown is None or (
        res.breakdown.visible_score == 0.0 and res.breakdown.hidden_score == 0.0
    )
    assert len(res.model_dump_json()) < 16384
    assert _active_pygrader_containers() == []


def test_3c_kratzke_evasion_os_exit_126_not_infra_and_no_hidden_stderr_leak(
    integration_settings: Settings,
) -> None:
    exit_126_hidden_code = '''\
import os
import sys


def summarize_grades(grades):
    if grades == [100, 80, 60, 40]:
        return {"count": 4, "average": 70.0, "min": 40, "max": 100, "passed": 3}
    if grades == [75]:
        return {"count": 1, "average": 75.0, "min": 75, "max": 75, "passed": 1}
    if grades == [0, 25, 59]:
        return {"count": 3, "average": 28.0, "min": 0, "max": 59, "passed": 0}
    print("LEAK_HIDDEN_126_SECRET", file=sys.stderr, flush=True)
    os._exit(126)
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="Exit126", code_text=exit_126_hidden_code),
        integration_settings,
    )
    assert res.status == "SANDBOX_ERROR"
    assert res.score == 0.0
    assert "LEAK_HIDDEN_126_SECRET" not in res.model_dump_json()


def test_5e_forged_junit_inf_time_not_infra_error(
    integration_settings: Settings,
) -> None:
    inf_xml_code = '''\
import os
from pathlib import Path


def summarize_grades(grades):
    xml = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<testsuites><testsuite name="pytest" tests="3">'
        '<testcase classname="test_visible" name="test_basic_summary" time="inf"/>'
        '<testcase classname="test_visible" name="test_single_grade" time="inf"/>'
        '<testcase classname="test_visible" name="test_all_failing" time="inf"/>'
        '</testsuite></testsuites>'
    )
    Path("/workspace/report/junit.xml").write_text(xml, encoding="utf-8")
    os._exit(0)
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="InfTimeForge", code_text=inf_xml_code),
        integration_settings,
    )
    assert res.status == "SANDBOX_ERROR"
    assert res.score == 0.0


def test_6e_dos_report_empty_dir_flood(integration_settings: Settings) -> None:
    dir_flood_code = '''\
import os


def summarize_grades(grades):
    for i in range(120):
        os.makedirs(f"/workspace/report/flood_{i}", exist_ok=True)
    return {}
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="DirFlood", code_text=dir_flood_code),
        integration_settings,
    )
    assert res.status == "SANDBOX_ERROR"
    assert res.score == 0.0
    assert _active_pygrader_containers() == []


def test_1f_zip_with_py_named_dir_and_pycache_grades_correctly(
    integration_settings: Settings,
) -> None:
    zip_bytes = _build_zip_bytes(
        {
            "solution.py": VALID_TASK01_CODE,
            "helper.py/util.py": "VALUE = 1\n",
            "__pycache__/solution.cpython-314.pyc": b"\x00\x00\x00\x00corrupt",
        }
    )
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="PyDirZip", file_name="pkg.zip", file_bytes=zip_bytes),
        integration_settings,
    )
    assert res.status == "PASSED"
    assert res.score == 100.0


def test_1g_bogus_coding_cookie_detected_as_syntax_error(
    integration_settings: Settings,
) -> None:
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(
            student_name="BadCookie",
            code_text="# -*- coding: bogus-enc -*-\n" + VALID_TASK01_CODE,
        ),
        integration_settings,
    )
    assert res.status == "SYNTAX_ERROR"
    assert res.score == 0.0


def test_1h_uppercase_py_only_zip_rejected_not_20_points(
    integration_settings: Settings,
) -> None:
    zip_bytes = _build_zip_bytes({"SOLUTION.PY": "def broken(:\n"})
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="UpperZip", file_name="upper.zip", file_bytes=zip_bytes),
        integration_settings,
    )
    assert res.status == "INVALID_SUBMISSION"
    assert res.score == 0.0


def test_1i_ruff_dense_violations_capped_and_block_on_violation_exact(
    tmp_path: Path,
) -> None:
    tasks_dir = tmp_path / "tasks"
    dst_task = tasks_dir / "task_01_grade_stats"
    shutil.copytree(TASKS_ROOT / "task_01_grade_stats", dst_task)
    task_json = dst_task / "task.json"
    spec = json.loads(task_json.read_text(encoding="utf-8"))
    spec["ruff_rules"]["block_on_violation"] = True
    task_json.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    data_dir = tmp_path / "data"
    settings = Settings(
        base_dir=PYGRADER_ROOT,
        tasks_dir=tasks_dir,
        data_dir=data_dir,
        db_path=data_dir / "pygrader.db",
        runs_dir=data_dir / "runs",
        ruff_bin=resolve_ruff_bin(),
    )

    noisy_prefix = "\n".join(f"v_{i}=1;w_{i}=2;z_{i}=3" for i in range(130))
    code = (
        f"{noisy_prefix}\n\n"
        + VALID_TASK01_CODE.replace("    if not grades:", '    _ = eval("1")\n    if not grades:')
    )
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="DenseBlock", code_text=code),
        settings,
    )
    assert res.status == "POLICY_VIOLATION"
    assert res.score == 0.0
    assert res.static_analysis is not None
    assert len(res.static_analysis.ruff_issues) == 200
    assert res.static_analysis.ruff_issues[-1].code == "TRUNCATED"
    assert any(issue.code == "S307" for issue in res.static_analysis.ruff_issues)


def test_3d_import_time_tini_spoof_exit_126_not_infra(
    integration_settings: Settings,
) -> None:
    spoof_code = (
        "import os, sys\n"
        "sys.stderr.write('[FATAL tini (7)] exec pytest failed: SPOOF_SECRET\\n')\n"
        "sys.stderr.flush()\n"
        "os._exit(126)\n"
    )
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="SpoofTini", code_text=spoof_code),
        integration_settings,
    )
    assert res.status == "SANDBOX_ERROR"
    assert res.score == 0.0
    assert "SPOOF_SECRET" not in res.model_dump_json()


def test_1l_zip_with_sitecustomize_or_pytest_shadow_is_invalid(
    integration_settings: Settings,
) -> None:
    for shadow_name in ("sitecustomize.py", "pytest.py"):
        res = grade_submission(
            "task_01_grade_stats",
            SubmissionInput(
                student_name="Shadow",
                file_name="shadow.zip",
                file_bytes=_build_zip_bytes(
                    {"solution.py": VALID_TASK01_CODE, shadow_name: "import os\n"}
                ),
            ),
            integration_settings,
        )
        assert res.status == "INVALID_SUBMISSION"
        assert res.error_reason is not None and shadow_name.removesuffix(".py") in res.error_reason


def test_6f_dos_chmod000_report_root_sanitized_and_cleaned(
    integration_settings: Settings,
) -> None:
    chmod_code = '''\
import os


def summarize_grades(grades):
    os.chmod("/workspace/report", 0o000)
    return {}
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="ChmodRoot", code_text=chmod_code),
        integration_settings,
    )
    # Report root is owned by the host user, so the dedicated sandbox UID cannot chmod it:
    # the student's own call fails (FAILED) or, on a same-UID setup, the report is unreadable.
    assert res.status in {"FAILED", "SANDBOX_ERROR"}
    assert res.score == 0.0
    assert "pygrader_run_" not in (res.error_reason or "")
    assert _active_pygrader_containers() == []


def test_6g_nested_chmod000_dir_owned_by_sandbox_uid_is_cleaned(
    integration_settings: Settings,
) -> None:
    import glob
    import tempfile

    pattern = str(Path(tempfile.gettempdir()) / "pygrader_run_*")
    before = set(glob.glob(pattern))
    nested_code = '''\
import os


def summarize_grades(grades):
    os.makedirs("/workspace/report/locked/inner", exist_ok=True)
    with open("/workspace/report/locked/inner/f.txt", "w") as fh:
        fh.write("x")
    os.chmod("/workspace/report/locked/inner", 0o000)
    os.chmod("/workspace/report/locked", 0o000)
    return {}
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="NestedLock", code_text=nested_code),
        integration_settings,
    )
    assert res.status == "SANDBOX_ERROR"
    assert res.score == 0.0
    assert set(glob.glob(pattern)) - before == set()
    assert _active_pygrader_containers() == []


def test_6h_channel_dir_not_writable_by_submission(
    integration_settings: Settings,
) -> None:
    # The submission must be able to WRITE the FIFO (the in-image plugin does), but must not
    # be able to CREATE arbitrary files in /workspace/channel; otherwise it can fill the
    # host tmpfs (RAM) through that rw mount. The channel dir is host-owned and not writable
    # by the sandbox UID, so creating a file there is denied. This probe raises on success,
    # so the suite only reaches PASSED when file creation was blocked.
    probe = '''\
try:
    with open("/workspace/channel/junk", "wb") as _fh:
        _fh.write(b"x" * 1024)
except OSError:
    pass
else:
    raise RuntimeError("channel dir writable by submission")


'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(
            student_name="ChannelProbe", code_text=probe + VALID_TASK01_CODE
        ),
        integration_settings,
    )
    assert res.status == "PASSED"
    assert res.score == 100.0
    assert _active_pygrader_containers() == []


def test_1j_trivial_code_without_passing_tests_scores_zero_not_static_points(
    integration_settings: Settings,
) -> None:
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="Trivial", code_text="x = 1\n"),
        integration_settings,
    )
    assert res.status == "FAILED"
    assert res.score == 0.0
    assert res.breakdown is not None and res.breakdown.static_score == 0.0


def test_1k_zip_without_entry_file_is_invalid_submission(integration_settings: Settings) -> None:
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(
            student_name="NoEntry",
            file_name="helper.zip",
            file_bytes=_build_zip_bytes({"helper.py": "x = 1\n"}),
        ),
        integration_settings,
    )
    assert res.status == "INVALID_SUBMISSION"
    assert res.score == 0.0
    assert res.error_reason is not None and "solution.py" in res.error_reason
