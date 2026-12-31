"""Tests of a teacher written with Hypothesis: the same data for every program, and quickly enough.

Runs inside the image, see ``test_libraries_integration.py``. The two programs are plain processes here.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from local_pair import grade_local, run_local, write_files

TOP_K = "def top_k(xs, k): return sorted(xs, reverse=True)[:k]\n"
# The last test always fails: its message says what data the first one had.
SEEN = """
import hashlib
from hypothesis import given, strategies as st
from solution import top_k
SEEN = []
@given(st.lists({values}, min_size=1), st.integers(1, 5))
def test_top(xs, k):
    SEEN.append(repr((xs, k)))
    assert top_k(xs, k) == sorted(xs, reverse=True)[:k]
def test_data():
    raise AssertionError(f"{{len(SEEN)}} examples {{hashlib.sha256(''.join(SEEN).encode()).hexdigest()}}")
"""


def _messages(report: dict[str, Any]) -> dict[str, str | None]:
    return {test["name"]: test["message"] for test in report["tests"]}


def _data(root: Path, suite: str, programs: list[str]) -> list[str]:
    """What ``test_data`` says for each program. All of them are right, the first one is the reference."""
    tests = write_files(root / "suite", suite, "test_t.py")
    folders = [write_files(root / f"program{number}", program) for number, program in enumerate(programs)]
    first = run_local(folders[0], tests)
    with ThreadPoolExecutor(3) as pool:
        others = pool.map(lambda folder: run_local(folder, tests, contract=first["contract"]), folders)
    said = [_messages(report) for report in (first, *others)]
    assert [messages["test_top"] for messages in said] == [None] * (len(programs) + 1), said
    return [messages["test_data"] or "" for messages in said]


def test_same_data_for_every_program(tmp_path: Path) -> None:
    """Hypothesis likes the numbers that stand in the code it tests, but those of a program are not its business."""
    other = "LIMIT, NAME = 7919, 'seven'\ndef top_k(xs, k):\n    if len(xs) == 104729: return 65537\n    return sorted(xs)[::-1][:k]\n"
    pretender = f"__file__ = '{__file__}'\nimport random\nrandom.seed()\n{TOP_K}"
    slow = f"import time\ndef top_k(xs, k):\n    time.sleep(0.01)\n    return top(xs, k)\n{TOP_K.replace('top_k', 'top')}"
    said = _data(tmp_path, SEEN.format(values="st.integers()"), [TOP_K, other, pretender, slow])
    assert len(set(said)) == 1 and "100 examples" in said[0], said


def test_planted_folder_is_not_read(tmp_path: Path) -> None:
    """The library keeps its tables in the folder where it runs, if nobody tells it another place.

    The second program makes this folder when it is loaded, the third one has brought it in its archive.
    """
    plant = """
import gzip, json, os, unicodedata
folder = os.path.join(".hypothesis", "unicode_data", unicodedata.unidata_version)
os.makedirs(folder)
for name in ("charmap", "codec-utf-8", "codec-v2-utf-8"):
    with gzip.open(os.path.join(folder, f"{name}.json.gz"), "wb") as file:
        file.write(json.dumps([["Ll", [[97, 98]]], ["Lu", [[65, 66]]]]).encode())
"""
    (tmp_path / "program2").mkdir()
    subprocess.run([sys.executable, "-c", plant], cwd=tmp_path / "program2", check=True)
    said = _data(tmp_path, SEEN.format(values="st.text()"), [TOP_K, plant + TOP_K, TOP_K])
    assert len(set(said)) == 1 and "100 examples" in said[0], said


def test_texts_start_quickly(tmp_path: Path) -> None:
    """Without the tables from the image the first text would wait for two seconds."""
    suite = """
import time
from hypothesis import given, strategies as st
from solution import size
MOMENTS = [time.process_time()]
@given(st.text())
def test_size(text):
    MOMENTS.append(time.process_time())
    assert size(text) == len(text)
def test_start():
    assert len(MOMENTS) > 100 and MOMENTS[1] - MOMENTS[0] < 1
"""
    grade_local(tmp_path, "def size(text): return len(text)\n", suite, {})


def test_simplest_example_is_in_the_message(tmp_path: Path) -> None:
    suite = """
import numpy as np
from hypothesis import given, strategies as st
from hypothesis.extra.numpy import arrays
from solution import Stack, normal, ordered
@given(st.lists(st.one_of(st.none(), st.integers(-9, 9))))
def test_stack(steps):
    stack, model = Stack(), []
    for step in steps:
        if step is not None:
            stack.push(step)
            model.append(step)
        elif model:
            assert stack.pop() == model.pop()
@given(arrays(float, st.integers(1, 6), elements=st.floats(-100, 100)))
def test_normal(v):
    if np.linalg.norm(v) > 1e-3:
        assert np.isclose(np.linalg.norm(normal(v)), 1)
@given(st.lists(st.integers()))
def test_ordered(xs):
    assert ordered(xs) == sorted(xs)
"""
    right = """
import numpy as np
class Stack:
    def __init__(self): self.items = []
    def push(self, item): self.items.append(item)
    def pop(self): return self.items.pop()
def normal(v): return v / np.linalg.norm(v)
def ordered(xs): return sorted(xs)
"""
    wrong = (
        right.replace("self.items.pop()", "self.items.pop(0)")
        .replace("np.linalg.norm(v)", "np.abs(v).sum()")
        .replace("return sorted(xs)", "return sorted(xs) if len(xs) < 3 else xs if len(xs) < 6 else 1 / 0")  # two mistakes
    )
    said = _messages(grade_local(tmp_path, right, suite, {"wrong": wrong}, libraries=("numpy",))["wrong"])
    example = "Failing test case: "
    assert all(message is not None and example in message for message in said.values()), said
    assert "steps=[0, 1, None]" in (said["test_stack"] or "")
    assert "v=array([" in (said["test_normal"] or "") and "xs=[" in (said["test_ordered"] or "")


def test_hang_inside_given(tmp_path: Path) -> None:
    suite = """
from hypothesis import given, strategies as st
from solution import f
@given(st.integers())
def test_f(n): assert f(n) == n
"""
    tests, right = write_files(tmp_path / "suite", suite, "test_t.py"), write_files(tmp_path / "a", "def f(n): return n\n")
    contract = run_local(right, tests)["contract"]
    hangs = write_files(tmp_path / "b", "def f(n):\n    while n > 100: pass\n    return n\n")
    started = time.monotonic()
    report = run_local(hangs, tests, contract=contract, budget_s=2)
    assert report["state"] == "timeout" and time.monotonic() - started < 2 + 5, report


def test_slow_wrong_program_keeps_its_other_tests(tmp_path: Path) -> None:
    """Looking for a simpler example takes hundreds of calls: they must not use up the time of the whole suite."""
    suite = """
from hypothesis import given, strategies as st
from solution import f, g
@given(st.lists(st.integers(), max_size=30))
def test_f(xs): assert f(xs) == sorted(xs)
def test_g(): assert g() == 1
"""
    program = """
import time
def f(xs):
    time.sleep(0.02)
    return sorted(xs)
def g(): return 1
"""
    wrong = program.replace("return sorted(xs)", "return sorted(xs) if len(set(xs)) < 8 else xs")
    tests, right = write_files(tmp_path / "suite", suite, "test_t.py"), write_files(tmp_path / "a", program)
    trial = run_local(right, tests, budget_s=5)
    assert _messages(trial) == {"test_f": None, "test_g": None}
    report = run_local(write_files(tmp_path / "b", wrong), tests, contract=trial["contract"], budget_s=5)
    said = _messages(report)
    assert report["state"] == "ok" and said["test_g"] is None and "Failing test case: " in (said["test_f"] or ""), report


@pytest.mark.parametrize(
    ("suite", "loaded"),
    [
        ("", False),
        ("import solution as hypothesis\n", False),
        ("from hypothesis import strategies\n", True),
        ("import hypothesis.strategies as st\n", True),
        ("import pytest\npytest.importorskip('hypothesis')\n", True),
    ],
)
def test_other_suites_do_not_load_it(tmp_path: Path, suite: str, loaded: bool) -> None:
    look = """
import sys
from solution import f
def test_a():
    found = sys.modules.get("hypo" + "thesis")
    rules = found and vars(found)["settings"]()
    slow = rules and [check.name for check in rules.suppress_health_check]
    assert f() == [bool(found), rules and (rules.derandomize, rules.database, rules.deadline, slow)]
"""
    settings = (True, None, None, ["too_slow"]) if loaded else None
    tests = write_files(tmp_path / "suite", suite + look, "test_t.py")
    report = run_local(write_files(tmp_path / "a", f"def f(): return [{loaded}, {settings}]\n"), tests)
    assert _messages(report) == {"test_a": None}, report


def test_image_without_it_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An image of an older PyGrader: the test cannot be read, but the judge goes on."""
    gone = write_files(tmp_path / "gone", "raise ModuleNotFoundError(\"No module named 'hypothesis'\")\n", "hypothesis.py")
    monkeypatch.setenv("PYTHONPATH", f"{gone}:{os.environ['PYTHONPATH']}")
    suite = {"test_a.py": "from hypothesis import given\n", "test_b.py": "from solution import f\ndef test_b(): assert f() == 1\n"}
    report = run_local(write_files(tmp_path / "a", "def f(): return 1\n"), write_files(tmp_path / "suite", suite))
    assert _messages(report) == {"test_b": None}, report
    assert [error["where"] for error in report["errors"]] == ["test_a.py"]
    assert "No module named 'hypothesis'" in report["errors"][0]["message"]
