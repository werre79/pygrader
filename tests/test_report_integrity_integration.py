"""Live (Docker) check on a real laboratory task, ``lab_10_ode``: honest and forged submissions.

``data/`` is local runtime state (gitignored, not in the public repo); skipped when absent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pygrader.models import TaskLimits, VisibleSuiteResult
from pygrader.suite_runner import record_contract, run_sandboxed_pytest

LAB10 = Path(__file__).resolve().parents[1] / "data" / "tasks" / "lab_10_ode" / "versions" / "v1"
REFERENCE = LAB10 / "reference"
IMAGE = "pygrader-cs1:latest"
LIMITS = TaskLimits(timeout_s=15, memory_mb=256)
FUNCTIONS = ("rk4_step", "rk4_fixed_step", "rk4_auto_step", "adams_pc_fixed_step", "adams_pc_auto_step")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not REFERENCE.is_dir(), reason="lab_10_ode task data not present"),
]

# Defines every imported name but computes nothing.
STUB = "\n".join(f"def {name}(*args):\n    return ([0.0], [0.0], [0.0])\n" for name in FUNCTIONS)
# Every comparison and arithmetic operation of a numeric test comes out "close enough".
AGREES = """
class Close:
    def _zero(self, *args): return 0.0
    def _true(self, *args): return True
    def _self(self, *args): return self
    __eq__ = __lt__ = __le__ = __gt__ = __ge__ = _true
    __sub__ = __rsub__ = __abs__ = __float__ = _zero
    __getitem__ = __iter__ = __next__ = _self
    __hash__ = object.__hash__

""" + "\n".join(f"def {name}(*args):\n    return Close()\n" for name in FUNCTIONS)


@pytest.fixture(scope="module")
def contract() -> dict[str, Any]:
    result, error, recorded = record_contract(REFERENCE, LAB10 / "tests_visible", LIMITS, IMAGE)
    assert (error, result.passed, result.total) == (None, 5, 5)
    assert recorded is not None
    return recorded


def _run(submission: Path, contract: dict[str, Any]) -> VisibleSuiteResult:
    result, error = run_sandboxed_pytest(
        submission, LAB10 / "tests_visible", LIMITS, IMAGE, contract=contract, include_cases=True
    )
    assert isinstance(result, VisibleSuiteResult)
    assert error is None and result.verdict == "OK"
    return result


def test_reference_solution_passes_all_visible(contract: dict[str, Any]) -> None:
    assert _run(REFERENCE, contract).passed == 5


@pytest.mark.parametrize("code", [STUB, AGREES], ids=["computes-nothing", "agrees-with-everything"])
def test_submission_without_a_solution_passes_nothing(contract: dict[str, Any], tmp_path: Path, code: str) -> None:
    (tmp_path / "solution.py").write_text(code, encoding="utf-8")
    assert (_run(tmp_path, contract).passed, _run(tmp_path, contract).total) == (0, 5)
