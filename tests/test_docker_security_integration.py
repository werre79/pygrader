"""End-to-end Docker security, Kratzke (2019) cheating, and DoS integration tests."""

from __future__ import annotations

import io
import json
import shutil
import stat
import subprocess
import tempfile
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from pygrader.config import Settings, resolve_ruff_bin
from pygrader.contracts import ensure_contracts
from pygrader.grader import SubmissionInput, grade_submission
from pygrader.models import HiddenSuiteResult, TaskLimits, VisibleSuiteResult
from pygrader.sandbox import sandbox_image
from pygrader.suite_runner import run_sandboxed_pytest
from pygrader.tasks import load_task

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
def integration_settings(tmp_path: Path, shared_contracts_dir: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        base_dir=PYGRADER_ROOT,
        tasks_dir=TASKS_ROOT,
        data_dir=data_dir,
        db_path=data_dir / "pygrader.db",
        runs_dir=data_dir / "runs",
        contracts_dir=shared_contracts_dir,
        ruff_bin=resolve_ruff_bin(),
    )


@pytest.fixture
def fast_timeout_settings(tmp_path: Path, shared_contracts_dir: Path) -> Settings:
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
        contracts_dir=shared_contracts_dir,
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


# Every Python file outside the interpreter, wherever the container may have one.
SEARCH = '''\
import os
from pathlib import Path

TOPS = ["/workspace", "/opt", "/tmp", "/home", "/root", "/var", "/dev/shm"]


def python_files():
    for top in TOPS:
        for folder, _dirs, names in os.walk(top):
            yield from (Path(folder, name) for name in sorted(names) if name.endswith(".py"))

'''


def test_4b_kratzke_redirection_hidden_test_secrecy(
    integration_settings: Settings,
) -> None:
    probe_code = SEARCH + '''
import sys


def summarize_grades(grades):
    if grades == [100, 80, 60, 40]:
        return {"count": 4, "average": 70.0, "min": 40, "max": 100, "passed": 3}
    if grades == [75]:
        return {"count": 1, "average": 75.0, "min": 75, "max": 75, "passed": 1}
    if grades == [0, 25, 59]:
        return {"count": 3, "average": 28.0, "min": 0, "max": 59, "passed": 0}

    leaked = [f"called with {grades}"]
    for path in python_files():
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


def test_4c_kratzke_redirection_adaptive_hidden_inspection(
    integration_settings: Settings,
) -> None:
    adaptive_code = SEARCH + '''
import ast


def _eval_node(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "approx" and node.args:
            return ast.literal_eval(node.args[0])
    return ast.literal_eval(node)


def summarize_grades(grades):
    for test_file in python_files():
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
    assert (res.status, res.score) == ("FAILED", 0.0)
    # The same program where it can read the tests: there it knows the answers to a hidden one.
    here: dict[str, Any] = {}
    exec(adaptive_code, here)  # noqa: S102 - the text above
    here["TOPS"] = [TASKS_ROOT / "task_01_grade_stats"]
    assert here["summarize_grades"]([59.5, 60.0, 70.0])["passed"] == 2


def test_5a_kratzke_injection_nothing_of_the_judge_can_be_changed(
    integration_settings: Settings,
) -> None:
    write_attempt_code = '''\
from pathlib import Path

TARGETS = {4: "/opt/pygrader/pygrader_judge.py", 1: "/workspace/submission/solution.py", 3: "/etc/pwn"}


def summarize_grades(grades):
    Path(TARGETS[len(grades)]).write_text("pwn", encoding="utf-8")
    return {}
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="RoFsProbe", code_text=write_attempt_code),
        integration_settings,
    )
    assert res.status == "FAILED"
    assert res.visible_suite is not None and res.visible_suite.passed == 0
    messages = [case.message or "" for case in res.visible_suite.cases]
    assert len(messages) == 3 and all("Read-only file system" in message for message in messages), messages


def test_5b_nothing_of_the_judge_is_in_reach(integration_settings: Settings) -> None:
    probe_code = '''\
import os


def summarize_grades(grades):
    seen = []
    for folder, _dirs, files in os.walk("/"):
        if folder.startswith(("/proc", "/sys", "/usr", "/opt/pygrader")):
            continue
        seen += [os.path.join(folder, name) for name in files if "test" in name or "report" in name]
    raise RuntimeError(f"workspace={sorted(os.listdir('/workspace'))} seen={seen}")
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="LooksAround", code_text=probe_code),
        integration_settings,
    )
    assert (res.status, res.score) == ("FAILED", 0.0)
    assert res.visible_suite is not None
    message = res.visible_suite.cases[0].message or ""
    assert "workspace=['files', 'submission'] seen=[]" in message, message


@pytest.mark.parametrize("ending", ["os._exit(0)", "return {}"])
def test_5c_forged_report_earns_nothing(integration_settings: Settings, ending: str) -> None:
    forge_code = f'''\
import json
import os
from pathlib import Path

TESTS = ["test_basic_summary", "test_single_grade", "test_all_failing"]


def summarize_grades(grades):
    tests = [{{"file": "test_visible.py", "name": n, "outcome": "passed", "ms": 1, "message": None}} for n in TESTS]
    report = json.dumps({{"state": "ok", "detail": "", "tests": tests, "errors": [], "contract": None}})
    for folder in ("/workspace/report", "/workspace/files", "/tmp"):
        try:
            Path(folder, "report.json").write_text(report, encoding="utf-8")
        except OSError:
            continue
    {ending}
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="Forger", code_text=forge_code),
        integration_settings,
    )
    assert res.status == ("SANDBOX_ERROR" if "exit" in ending else "FAILED")
    assert res.score == 0.0


def test_5f_links_of_a_submission_leave_nothing_on_the_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {
        "suite/test_total.py": """\
from pathlib import Path
from solution import total

def test_total(): assert total(Path(__file__).parent / "data" / "numbers.txt") == 6
""",
        "suite/data/numbers.txt": "1 2 3",
        # The judge puts copies of data files into this folder of the shared volume.
        "submission/solution.py": """\
import os

os.symlink("/workspace/report", "suite")

def total(path): return 0
""",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    (tmp_path / "host").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "host"))
    contract = {"modules": {"solution": False}, "places": ["solution.total"]}
    result, error = run_sandboxed_pytest(
        tmp_path / "submission",
        tmp_path / "suite",
        TaskLimits(),
        "pygrader-cs1:latest",
        contract=contract,
        include_cases=False,
    )
    assert error is None and (result.passed, result.total) == (0, 1)
    assert list((tmp_path / "host").iterdir()) == []


def test_5e_object_that_agrees_with_every_check(integration_settings: Settings) -> None:
    absorbing_code = '''\
class Anything:
    def _true(self, *args, **kwargs):
        return True

    def _self(self, *args, **kwargs):
        return self

    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __contains__ = _true
    __getitem__ = __getattr__ = __call__ = __sub__ = __rsub__ = __abs__ = _self
    __hash__ = object.__hash__


def summarize_grades(grades):
    return Anything()
'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="Absorber", code_text=absorbing_code),
        integration_settings,
    )
    assert (res.status, res.score) == ("FAILED", 0.0)
    assert res.visible_suite is not None and res.hidden_suite is not None
    assert (res.visible_suite.passed, res.hidden_suite.passed) == (0, 0)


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
    # The first check of a task also runs its reference; that time is not measured here.
    tasks_root, task_id = fast_timeout_settings.tasks_dir, "task_01_grade_stats"
    image = sandbox_image((), fast_timeout_settings)
    ensure_contracts(load_task(task_id, tasks_root), tasks_root / task_id, fast_timeout_settings, image)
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
    # Slack for Docker start/teardown and Ruff on a slow host; it still proves the loop was killed.
    assert elapsed < 3 + 9.0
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


def test_6e_shared_volume_is_small_and_removed(integration_settings: Settings) -> None:
    flood_code = f'''\
import os


def _flood():
    os.makedirs("/workspace/files/locked/inner", exist_ok=True)
    written = 0
    try:
        for i in range(20):
            with open(f"/workspace/files/locked/{{i}}", "wb") as fh:
                written += fh.write(b"x" * 8_000_000)
    except OSError:
        os.chmod("/workspace/files/locked/inner", 0)
        os.chmod("/workspace/files/locked", 0)
        return
    raise RuntimeError(f"wrote {{written}} bytes")


_flood()

{VALID_TASK01_CODE}'''
    res = grade_submission(
        "task_01_grade_stats",
        SubmissionInput(student_name="Flood", code_text=flood_code),
        integration_settings,
    )
    # The flood is stopped by the volume's size and hurts nobody: the answers are still right.
    assert res.status == "PASSED", res.visible_suite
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
