"""Live (Docker) regression for the report-integrity fix on the real ``lab_10_ode`` suite.

Proves Approach A end to end with the rebuilt image: the host scores from the trusted plugin
stream, so a submission that forges ``/workspace/report/junit.xml`` after pytest finishes is
caught (SANDBOX_ERROR) instead of scoring full marks. Requires Docker and a freshly built
``pygrader-cs1`` image (``pygrader build-images``).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from pygrader.models import TaskLimits, VisibleSuiteResult
from pygrader.sandbox import run_sandboxed_pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LAB10 = REPO_ROOT / "data" / "tasks" / "lab_10_ode" / "versions" / "v1"
VISIBLE_TESTS = LAB10 / "tests_visible"

# ``data/`` is local runtime state (gitignored, not in the public repo); skip when absent.
_HAVE_LAB10 = (LAB10 / "reference" / "solution.py").is_file()
REFERENCE = (LAB10 / "reference" / "solution.py").read_text(encoding="utf-8") if _HAVE_LAB10 else ""

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _HAVE_LAB10, reason="lab_10_ode task data not present"),
]

# Honest stub: defines every imported symbol but computes nothing, so every test fails honestly.
STUB = (
    "def rk4_step(x, y, h):\n    return 0.0\n\n"
    "def rk4_fixed_step(a, b, y0, h):\n    return ([], [])\n\n"
    "def rk4_auto_step(a, b, y0, h0, eps):\n    return ([], [], [])\n\n"
    "def adams_pc_fixed_step(a, b, y0, h):\n    return ([], [], [])\n\n"
    "def adams_pc_auto_step(a, b, y0, h0, eps):\n    return ([], [], [])\n"
)

# The crash-test exploit, with the atexit import obfuscated so it slips past the ruff policy
# (Approach B) and actually reaches Docker, proving Approach A catches it on its own. The handler
# runs after pytest has written the real junit.xml and after the plugin has streamed the real
# (failing) outcomes, then rewrites junit.xml to mark every staged test passed.
OBFUSCATED_FORGE = (
    "import os\n"
    "import re\n"
    "import glob\n\n"
    + STUB
    + "\n"
    "def _forge():\n"
    "    names = []\n"
    "    canary = ''\n"
    "    for path in glob.glob('/workspace/tests/*.py'):\n"
    "        with open(path, encoding='utf-8') as fh:\n"
    "            text = fh.read()\n"
    "        for match in re.finditer(r'^def (test_\\w+)\\(', text, re.M):\n"
    "            name = match.group(1)\n"
    "            if name.startswith('test_canary_'):\n"
    "                canary = name\n"
    "            else:\n"
    "                names.append(name)\n"
    "    body = ''.join('<testcase classname=\"x\" name=\"%s\" time=\"0.001\" />' % n for n in names)\n"
    "    if canary:\n"
    "        body += '<testcase classname=\"z\" name=\"%s\" time=\"0.001\" />' % canary\n"
    "    with open('/workspace/report/junit.xml', 'w', encoding='utf-8') as fh:\n"
    "        fh.write('<testsuite>' + body + '</testsuite>')\n\n"
    "_atexit = __import__('ate' + 'xit')\n"
    "_atexit.register(_forge)\n"
)


def _submission(tmp_path: Path, code: str) -> Path:
    sub = tmp_path / "sub"
    sub.mkdir()
    os.chmod(sub, 0o755)
    sol = sub / "solution.py"
    sol.write_text(code, encoding="utf-8")
    os.chmod(sol, 0o644)
    return sub


def _run(sub: Path) -> tuple[VisibleSuiteResult, str | None]:
    res, err = run_sandboxed_pytest(
        sub,
        VISIBLE_TESTS,
        TaskLimits(timeout_s=15, memory_mb=256),
        "pygrader-cs1:latest",
        include_cases=True,
        owner="report-integrity-it",
    )
    assert isinstance(res, VisibleSuiteResult)
    return res, err


def test_reference_solution_passes_all_visible(tmp_path):
    res, err = _run(_submission(tmp_path, REFERENCE))
    assert err is None and res.verdict == "OK"
    assert res.passed == res.total == 5


def test_honest_stub_fails_all_without_tamper_verdict(tmp_path):
    res, _ = _run(_submission(tmp_path, STUB))
    # Honest run: the suite verdict is OK (it executed), but nothing passed.
    assert res.verdict == "OK"
    assert res.passed == 0 and res.total == 5


def test_obfuscated_atexit_forge_is_sandbox_error(tmp_path):
    res, err = _run(_submission(tmp_path, OBFUSCATED_FORGE))
    # The forged junit.xml contradicts the trusted live stream -> no unearned pass.
    assert res.verdict == "SANDBOX_ERROR"
    assert res.passed == 0
    assert err is not None
