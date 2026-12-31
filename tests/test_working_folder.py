"""A submission opens a file next to it by a relative name, as it does at home: ``open("words.txt")``."""

from __future__ import annotations

import io
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from local_pair import (
    Trial,
    failures,
    grade_local,
    passed,
    plain_pytest,
    run_local,
    run_random,
    write_files,
)
from test_web import _make_settings

from pygrader.ingest import ingest_submission
from pygrader.models import TaskSpec
from pygrader.random_data import names_of, parse
from pygrader.random_suite import make_record, repeat_answers, run_checks
from pygrader.sandbox import sandbox_image
from pygrader.suite_runner import record_contract, run_sandboxed_pytest

WORDS = {"words.txt": "кіт пес миша", "data/words.txt": "кіт пес миша"}
RUN = "\nif __name__ == '__main__':\n    print(word(int(input())))\n"
BY_FILE = {"solution.py": """
from pathlib import Path
WORDS = (Path(__file__).parent / "words.txt").read_text(encoding="utf-8").split()
def word(n): return WORDS[n % 3]
""" + RUN, **WORDS}  # fmt: skip
PROGRAMS = {
    "while it is loaded": {"solution.py": """
WORDS = open("words.txt", encoding="utf-8").read().split()
def word(n): return WORDS[n % 3]
""" + RUN, **WORDS},
    "inside the function": {"solution.py": """
def word(n):
    with open("words.txt", encoding="utf-8") as file:
        return file.read().split()[n % 3]
""" + RUN, **WORDS},
    "in a module next to it": {"solution.py": "from store import WORDS\ndef word(n): return WORDS[n % 3]\n" + RUN,
        "store.py": "WORDS = open('words.txt', encoding='utf-8').read().split()", **WORDS},
    "from a folder": {"solution.py": """
from pathlib import Path
def word(n): return Path("data/words.txt").read_text(encoding="utf-8").split()[n % 3]
""" + RUN, **WORDS},
}  # fmt: skip
SUITE = """
import runpy
import pytest
from solution import word
def test_function(): assert [word(n) for n in range(4)] == ["кіт", "пес", "миша", "кіт"]
@pytest.mark.parametrize("n, right", [(0, "кіт"), (2, "миша")])
def test_keyboard(monkeypatch, capsys, n, right):
    monkeypatch.setattr("builtins.input", lambda *_: str(n))
    runpy.run_module("solution", run_name="__main__")
    assert capsys.readouterr().out == right + "\\n"
"""
RANDOM = "word(integers(0, 9))\n\nkeyboard(integers(0, 9))"


def test_the_usual_tests(tmp_path: Path) -> None:
    assert failures(grade_local(tmp_path, BY_FILE, SUITE, PROGRAMS)) == {}


def test_random_data(tmp_path: Path) -> None:
    trial = Trial(tmp_path, RANDOM, BY_FILE)
    wrong = [(name, result["got"]) for name, files in PROGRAMS.items() for result in trial.results(files) if result["wrong"]]
    assert wrong == []


CHANGING = {"solution.py": """
import os
def add(word):
    with open("words.txt", "a", encoding="utf-8") as file:
        file.write(" " + word)
    return len(open("words.txt", encoding="utf-8").read().split())
def save(name, text):
    with open(name, "w") as file:
        file.write(text)
def total(name): return sum(map(int, open(name).read().split()))
def texts(): return sorted(name for name in os.listdir() if name.endswith(".txt"))
""", **WORDS}  # fmt: skip
# Everything that a test and a program did with files before this one must go on.
EXCHANGE = """
import os, pytest, solution
from pathlib import Path
def test_own_file_can_be_changed(): assert solution.add("їжак") == 4
def test_file_of_the_test(): Path("n.txt").write_text("1 2 3"); assert solution.total("n.txt") == 6
def test_file_of_the_program(): solution.save("o.txt", "hi"); assert Path("o.txt").read_text() == "hi"
def test_the_same_name(): Path("words.txt").write_text("4 5"); assert solution.total("words.txt") == 9
def test_absent():
    with pytest.raises(FileNotFoundError): solution.total("nothing.txt")
def test_folder_of_the_test(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert solution.texts() == [] == os.listdir()
    Path("n.txt").write_text("7")
    assert solution.total("n.txt") == 7
    solution.save("o.txt", "8")
    assert sorted(os.listdir()) == ["n.txt", "o.txt"] == solution.texts() and Path("o.txt").read_text() == "8"
def test_first_folder_again(): Path("n.txt").write_text("9"); assert solution.total("n.txt") == 9
"""


def test_files_that_a_test_and_a_program_exchange(tmp_path: Path) -> None:
    tests, submission = write_files(tmp_path / "suite", EXCHANGE, "test_t.py"), write_files(tmp_path / "work", CHANGING)
    for path in submission.rglob("*"):
        path.chmod(0o555 if path.is_dir() else 0o444)  # as in the container
    assert failures({"work": run_local(submission, tests)}) == {}


def test_code_stays_out_of_the_folder_of_the_tests(tmp_path: Path) -> None:
    """A test may import from the current folder. What it finds there would run beside the tests."""
    suite = """
import importlib.util, os, sys
sys.path.insert(0, os.getcwd())
import solution
def test_function(): assert solution.word(0) == "кіт"
def test_no_code():
    found = [name for _, _, names in os.walk(".") for name in names]
    assert "words.txt" in found and not [name for name in found if name.endswith((".py", ".so"))]
def test_no_module():
    sys.modules.pop("helper", None)
    assert importlib.util.find_spec("helper") is None
"""
    code = {"helper.py": "", "conftest.py": "raise SystemExit", "fast.so": "", "data/more.py": ""}
    program = write_files(tmp_path / "work", PROGRAMS["while it is loaded"] | code)
    tests = write_files(tmp_path / "suite", suite, "test_t.py")
    assert failures({"work": run_local(program, tests, contract=run_local(write_files(tmp_path / "r", BY_FILE), tests)["contract"])}) == {}


LENDING = """
from pathlib import Path
from solution import read
HERE = Path(__file__).parent
def test_lent(tmp_path): assert read(HERE / "samples/a.txt") == "of the teacher"
def test_temporary(tmp_path): (tmp_path / "a.txt").write_text("b"); assert read(tmp_path / "a.txt") == "b"
"""


@pytest.mark.parametrize("name", [".judge", ".judge/a.txt", "pytest", "pytest/a.txt", "suite", "suite/samples/a.txt"])
def test_names_that_the_pair_needs_itself(tmp_path: Path, name: str) -> None:
    tests = write_files(tmp_path / "suite", {"test_t.py": LENDING, "samples/a.txt": "of the teacher"})
    program = write_files(tmp_path / "work", {"solution.py": "def read(name): return open(name).read()", name: "of the student"})
    assert failures({"work": run_local(program, tests)}) == {}


@pytest.mark.parametrize("settings", [
    {"pytest.ini": "[pytest]\naddopts = -k nothing", "pyproject.toml": "[tool.pytest.ini_options]\naddopts = '-k nothing'"},
    {"tox.ini": "[pytest]\naddopts = -k nothing", "setup.cfg": "[tool:pytest]\naddopts = -k nothing"},
])  # fmt: skip
def test_settings_of_pytest_in_a_submission_change_nothing(tmp_path: Path, settings: dict[str, str]) -> None:
    tests = write_files(tmp_path / "suite", SUITE, "test_t.py")
    report = run_local(write_files(tmp_path / "work", PROGRAMS["inside the function"] | settings), tests)
    assert passed(report) == {"test_function", "test_keyboard"}


MOVING = {
    "to its own folder": """
import os
os.chdir("data")
def word(n): return open("words.txt", encoding="utf-8").read().split()[n % 3]
""",
    "to one that it removes": """
import os, tempfile
WORDS = open("words.txt", encoding="utf-8").read().split()
with tempfile.TemporaryDirectory() as folder:
    os.chdir(folder)
def word(n): return WORDS[n % 3]
""",
}


@pytest.mark.parametrize("text", [RANDOM, "\n\n".join(reversed(RANDOM.split("\n\n")))], ids=["function first", "keyboard first"])
def test_a_program_that_goes_to_a_folder_is_run_again(tmp_path: Path, text: str) -> None:
    """Each run at the keyboard begins where the first did, and the functions stay where they went."""
    trial = Trial(tmp_path, f"{text}\n\nword(integers(0, 9)) + '!'", BY_FILE)
    wrong = [(name, result["got"]) for name, program in MOVING.items()
             for result in trial.results({"solution.py": program + RUN, **WORDS}) if result["wrong"]]  # fmt: skip
    assert wrong == []


IN_MEMORY = """
if __name__ == "__main__":
    names = []
    for _ in range(int(input())):
        names.append(input())
    print(len(names))
"""
SAVING = """
import json, os
if __name__ == "__main__":
    names = json.load(open("contacts.json")) if os.path.exists("contacts.json") else []
    for _ in range(int(input())):
        names.append(input())
    json.dump(names, open("contacts.json", "w"))
    print(len(names))
"""
STATEFUL = {
    "makes a file": {"solution.py": SAVING},
    "changes a file that came with it": {"solution.py": SAVING, "contacts.json": "[]"},
    "makes a folder": {"solution.py": IN_MEMORY.replace("    names = []", "    import os; os.mkdir('out'); names = []")},
    "renames and removes": {"solution.py": """
import os
if __name__ == "__main__":
    os.rename("empty.txt", "names.txt")
    os.remove("data/old.txt")
    os.rmdir("data")
    for _ in range(int(input())):
        print(input(), file=open("names.txt", "a"))
    print(len(open("names.txt").readlines()))
""", "empty.txt": "", "data/old.txt": "x"},
    "has its own open()": {"solution.py": """
import builtins
opened = builtins.open
builtins.open = lambda name, mode="r", **_: opened(name, mode, encoding="utf-8")
""" + SAVING, "contacts.json": "[]"},
    "leaves the file open": {"solution.py": SAVING.replace('json.dump(names, open("contacts.json", "w"))', 'left = open("contacts.json", "w"); json.dump(names, left)')},
}  # fmt: skip


def test_each_run_at_the_keyboard_has_the_files_as_they_came(tmp_path: Path) -> None:
    """At home a program is started once for one input: an example must not see what the one before has saved."""
    text = "n = integers(1, 3)\nkeyboard(n, *lists(one_of('Ann', 'Bob', 'Eve'), n))"
    trial = Trial(tmp_path, text, IN_MEMORY)
    wrong = {name: result["got"] for name, program in STATEFUL.items() for result in trial.results(program) if result["wrong"]}
    assert wrong == {} and trial.checks[0]["examples"] == 3 + 9 + 27


def test_a_reference_that_changes_its_file(tmp_path: Path) -> None:
    """It answers the same each time, so its examples can be recorded."""
    came = {"contacts.json": '["Dan"]'}
    text = "n = integers(1, 3)\nkeyboard(n, *lists(one_of('Ann', 'Bob', 'Eve'), n))"
    trial = Trial(tmp_path, text, {"solution.py": SAVING, **came})
    assert trial.checks[0]["examples"] == 3 + 9 + 27 and trial.checks[0]["dropped"] == {}
    only_reads = SAVING.replace('json.dump(names, open("contacts.json", "w"))', "pass")
    assert [result["wrong"] for result in trial.results({"solution.py": only_reads, **came})] == [0]


@pytest.mark.parametrize("order", [1, -1], ids=["function first", "keyboard first"])
def test_functions_keep_their_files_when_the_program_is_run_again(tmp_path: Path, order: int) -> None:
    """What was opened while the program was loaded, a database for example, stays where it is."""
    text = "\n\n".join(["price(integers(0, 9))", "keyboard(integers(0, 9))", "price(integers(10, 19))"][::order])
    reference = "def price(n): return n * 2\nif __name__ == '__main__': print(price(int(input())))"
    shop = """
import os, sqlite3
shop = sqlite3.connect("shop.db")
shop.execute("create table if not exists asked (n)")
def price(n):
    shop.execute("insert into asked values (?)", (n,))
    shop.commit()
    assert os.path.exists("shop.db")
    return shop.execute("select n * 2 from asked order by rowid desc").fetchone()[0]
if __name__ == '__main__':
    print(price(int(input())))
    assert shop.execute("select count(*) from asked").fetchone() == (1,)
"""
    assert [result["wrong"] for result in Trial(tmp_path, text, reference).results(shop)] == [0, 0, 0]


def test_as_in_plain_pytest(tmp_path: Path) -> None:
    """Something left from a run at home is there too: the price of the same behaviour."""
    program = {"solution.py": """
import json, os
def add(name):
    book = json.load(open("contacts.json")) if os.path.exists("contacts.json") else []
    json.dump([*book, name], open("contacts.json", "w"))
    return len(book) + 1
""", "contacts.json": '["mum", "dad"]'}  # fmt: skip
    suite = "import solution\ndef test_add(): assert solution.add('Ann') == 3"
    tests, submission = write_files(tmp_path / "suite", suite, "test_t.py"), write_files(tmp_path / "work", program)
    assert passed(run_local(submission, tests)) == {"test_add"}
    assert plain_pytest(submission, tests, submission) == {"test_add": "passed"}


COUNTING = """
def count(name):
    with open(name, encoding="utf-8") as file:
        return len(file.read().split())
def count_all(names): return sum(map(count, names))
class Book:
    name = ""
    def size(self): return count(self.name)
def three(): return count("words.txt")
def shout(text): return text.upper()
def add(word):
    with open("words.txt", "a", encoding="utf-8") as file:
        file.write(" " + word)
def first_argument():
    import sys
    return count(sys.argv[1])
if __name__ == "__main__":
    print(count(input()))
"""
# A test may not rely on a file that has come with the reference: a student may have none.
BORROWING = """
import io, os, runpy, sys
from pathlib import Path
import solution
def run(): runpy.run_module("solution", run_name="__main__")
def test_name(): assert solution.count("words.txt") == 3
def test_named(): assert solution.count(name="./words.txt") == 3
def test_path(): assert solution.count(Path("data") / "words.txt") == 3
def test_whole_path(): assert solution.count(os.path.abspath("words.txt")) == 3
def test_input(monkeypatch): monkeypatch.setattr("builtins.input", lambda *_: "words.txt"); run()
def test_stdin(monkeypatch): monkeypatch.setattr("sys.stdin", io.StringIO("words.txt\\n")); run()
def test_in_a_list(): assert solution.count_all(["words.txt", "data/words.txt"]) == 6
def test_in_a_dictionary(): assert solution.count(**{"name": "words.txt"}) == 3 and solution.count_all({"a": "words.txt"}.values()) == 3
def test_in_a_field():
    book = solution.Book()
    book.name = "words.txt"
    assert book.size() == 3
def test_argv(monkeypatch): monkeypatch.setattr("sys.argv", ["solution.py", "words.txt"]); assert solution.first_argument() == 3
def test_opened(): assert solution.three() == len(open("words.txt").read().split())
def test_read(): assert solution.three() == len(Path("words.txt").read_text().split())
def test_absent_is_caught():
    try: solution.count("words.txt")
    except FileNotFoundError: pass
def test_fine_own_name(): assert solution.three() == 3
def test_fine_added_by_the_test():
    with open("words.txt", "a") as file: file.write(" e")
    assert open("words.txt").read().endswith(" e")
def test_fine_another_name(): Path("n.txt").write_text("a"); assert solution.count("n.txt") == 1
def test_fine_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("words.txt").write_text("a b")
    assert solution.count("words.txt") == 2 == len(Path("words.txt").read_text().split())
def test_fine_changed_by_the_program(): solution.add("d"); assert Path("words.txt").read_text().endswith(" d")
def test_fine_made_by_the_test(): Path("words.txt").write_text("a b"); assert solution.count("words.txt") == 2
def test_fine_removed(): os.unlink("words.txt"); assert solution.shout("words.txt") == "WORDS.TXT"
def test_fine_folder_removed(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    monkeypatch.chdir(tmp_path / "a")
    (tmp_path / "a").rmdir()
    assert solution.shout("words.txt") == "WORDS.TXT"
"""


def test_the_trial_run_refuses_tests_that_borrow_a_file_of_the_reference(tmp_path: Path) -> None:
    tests = write_files(tmp_path / "suite", BORROWING, "test_t.py")
    report = run_local(write_files(tmp_path / "reference", {"solution.py": COUNTING, **WORDS}), tests)
    fine = {test["name"] for test in report["tests"] if test["name"].startswith("test_fine")}
    assert passed(report) == fine and len(fine) == 8
    messages = [test["message"] for test in report["tests"] if test["name"] not in fine]
    assert all("words.txt" in text and "еталон" in text for text in messages), messages
    # A submission has nothing to do with it: what is its own file and what is not was settled in the trial run.
    again = run_local(tmp_path / "reference", tests, contract=report["contract"])
    assert passed(again) == {test["name"] for test in report["tests"]}


@pytest.mark.parametrize("line", ["WORDS = open('words.txt').read()", "COUNT = solution.count('words.txt')"])
def test_a_file_borrowed_while_the_tests_are_loaded(tmp_path: Path, line: str) -> None:
    suite = f"import solution\n{line}\ndef test_a(): assert solution.three() == 3\ndef test_b(): pass"
    report = run_local(
        write_files(tmp_path / "reference", {"solution.py": COUNTING, **WORDS}), write_files(tmp_path / "suite", suite, "test_t.py")
    )
    assert passed(report) == set()


@pytest.mark.parametrize("line", ["count('words.txt')", "keyboard('words.txt')"])
def test_a_description_that_borrows_a_file_of_the_reference(tmp_path: Path, line: str) -> None:
    folder = write_files(tmp_path / "reference", {"solution.py": COUNTING, **WORDS})
    checks, errors = parse(f"# слова\n{line}\n\nlen([three(), integers(0, 9)])", names_of(folder, "solution.py"), ())
    job = {"mode": "make", "checks": [*map(asdict, checks)], "only": [0, 1], "seed": "task 1", "count": 100, "budget_ms": 500}
    result, fine = run_random(folder, job)["random"].values()
    assert not errors and result["line"] == 2 and "words.txt" in result["error"] and "еталон" in result["error"]
    assert "error" not in fine and fine["examples"] > 0


def _archive(files: dict[str, str]) -> bytes:
    """In a folder, as students pack it."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, text in files.items():
            archive.writestr(f"lab1/{name}", text)
    return out.getvalue()


@pytest.mark.integration
def test_archives_in_real_containers(tmp_path: Path) -> None:
    """The usual tests, the keyboard and random data; ``EXCHANGE`` with the read-only mount."""
    spec = TaskSpec.model_validate({
        "id": "demo", "title": "Demo", "description": "", "entry_file": "solution.py", "random_data": RANDOM,
        "weights": {"visible_tests": 30, "hidden_tests": 30, "static_analysis": 20, "random_data": 20},
    })  # fmt: skip
    image = sandbox_image((), _make_settings(tmp_path))
    tests = write_files(tmp_path / "suite", SUITE, "test_t.py")

    def unpacked(name: str, files: dict[str, str]) -> Path:
        ingest_submission(tmp_path / name, "solution.py", file_name="lab1.zip", file_bytes=_archive(files))
        return tmp_path / name

    reference = unpacked("reference", BY_FILE)
    contract: Any = record_contract(reference, tests, spec.limits, image)[2]
    record, _result = make_record(reference, spec, "demo 1", image)
    rule, _again = repeat_answers(reference, spec, record["checks"], image)
    for number, name in enumerate(("while it is loaded", "from a folder")):
        work = unpacked(f"work{number}", PROGRAMS[name])
        result, error = run_sandboxed_pytest(work, tests, spec.limits, image, contract=contract, include_cases=True)
        assert (result.passed, result.total, error) == (2, 2, None), result
        checked, error = run_checks(work, spec, record["checks"], image, contract=rule)
        assert ([check.status for check in checked.checks], error) == (["passed", "passed"], None), checked
    exchange = write_files(tmp_path / "exchange", EXCHANGE, "test_t.py")
    result, error, _contract = record_contract(unpacked("changing", CHANGING), exchange, spec.limits, image)
    assert (result.passed, error) == (result.total, None), result
