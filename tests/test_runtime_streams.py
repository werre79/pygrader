"""What a submission prints and reads: its standard streams and the text streams of the tests."""

from __future__ import annotations

import resource
from pathlib import Path

from local_pair import failures, grade_local

TALKING = """
import codecs, io, sys
{preamble}
def add(a, b):
    print("сума", a + b)
    return a + b
def warn(text): print(text, file=sys.stderr)
def first(): return int(sys.stdin.readline())
def total(): return sum(map(int, sys.stdin))
def name(): return input("Ім'я? ")
"""
TALKING_SUITE = """
import io, pytest
from solution import add, first, name, total, warn
def test_value(): assert add(1, 2) == 3
def test_printed(capsys): add(2, 3); assert capsys.readouterr().out == "сума 5\\n"
def test_printed_twice(capsys): add(2, 3); add(3, 3); assert capsys.readouterr().out == "сума 5\\nсума 6\\n"
def test_errors(capsys): warn("обережно"); assert capsys.readouterr().err == "обережно\\n"
@pytest.mark.parametrize("n", [1, 2])
def test_first(monkeypatch, n):
    monkeypatch.setattr("sys.stdin", io.StringIO(f"{n}\\n100\\n"))
    assert first() == n
def test_total(monkeypatch): monkeypatch.setattr("sys.stdin", io.StringIO("1\\n2\\n")); assert total() == 3
def test_name(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("Ґалаґан\\n"))
    assert name() == "Ґалаґан" and capsys.readouterr().out == "Ім'я? "
"""
# Mostly recipes for Cyrillic letters on Windows, written at the top of the file.
PREAMBLES = {
    "reconfigure": "sys.stdout.reconfigure(encoding='utf-8'); sys.stdin.reconfigure(encoding='utf-8')",
    "text over bytes": "sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')",
    "text over errors": "sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')",
    "getwriter": "sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer)",
    "detach": "sys.stdout = io.TextIOWrapper(sys.stdout.detach(), encoding='utf-8')",
    "input": "sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding='utf-8')",
    "getreader": "sys.stdin = codecs.getreader('utf-8')(sys.stdin.buffer)",
    "detach input": "sys.stdin = io.TextIOWrapper(sys.stdin.detach(), encoding='utf-8')",
    "by number": "sys.stdout = open(sys.stdout.fileno(), 'w', encoding='utf-8', buffering=1)",
    "no flush": "class Log:\n    write = lambda self, text: len(text)\nsys.stdout = Log()",
    "nothing": "sys.stdout = sys.stderr = sys.stdin = None",
    "closed": "sys.stdout.close(); sys.stderr.close(); sys.stdin.close()",
    "restored": "sys.stdout = io.StringIO(); sys.stdout = sys.__stdout__; sys.stdin = sys.__stdin__",
}


def test_a_submission_may_do_anything_with_its_standard_streams(tmp_path: Path) -> None:
    """It gets them anew in every test, as from pytest."""
    programs = {name: TALKING.format(preamble=text) for name, text in PREAMBLES.items()}
    assert failures(grade_local(tmp_path, TALKING.format(preamble=""), TALKING_SUITE, programs)) == {}


WRAPPING = """
import io, sys
def shout(text):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    print(text)
def quiet(text):
    normal, sys.stdout = sys.stdout, io.StringIO()
    print(text)
    said, sys.stdout = sys.stdout.getvalue(), normal
    return said
def silence():
    sys.stdout = io.StringIO()
    print("not heard")
"""
WRAPPING_SUITE = """
from solution import quiet, shout, silence
def test_shout(capsys):
    for word in ("а", "б", "в"): shout(word)
    assert capsys.readouterr().out == "а\\nб\\nв\\n"
def test_quiet(capsys): assert quiet("тихо") == "тихо\\n" and capsys.readouterr().out == ""
def test_silence(capsys): silence(); assert capsys.readouterr().out == ""
def test_shout_again(capsys): shout("г"); assert capsys.readouterr().out == "г\\n"
"""


def test_a_submission_may_replace_a_stream_while_it_runs(tmp_path: Path) -> None:
    assert failures(grade_local(tmp_path, WRAPPING, WRAPPING_SUITE, {"same": WRAPPING})) == {}


TEXT_SUITE = """
import io, solution
def test_stats(): assert solution.stats(io.StringIO("ab\\ncd\\n")) == (2, 6)
def test_add():
    file = io.StringIO("ab")
    solution.add(file, "cd")
    assert file.getvalue() == "abcd"
def test_real_file(tmp_path):
    (tmp_path / "a.txt").write_text("один\\nдва\\n", encoding="utf-8")
    with open(tmp_path / "a.txt", encoding="utf-8") as file: assert solution.stats(file) == (2, 9)
"""
TEXT_PROGRAMS = {
    "read": """
def stats(file): text = file.read(); return len(text.splitlines()), len(text)
def add(file, text): file.read(); print(text, end="", file=file)
""",
    "seek": """
def stats(file):
    lines = sum(1 for _ in file)
    file.seek(0)
    return lines, len(file.read())
def add(file, text): file.seek(0, 2); file.write(text); file.flush()
""",
    "truncate": """
def stats(file):
    with file: lines = file.readlines()
    return len(lines), sum(map(len, lines))
def add(file, text):
    old = file.read()
    file.seek(0); file.truncate()
    file.writelines([old, text])
""",
    "getvalue": """
def stats(file):
    text = file.getvalue() if hasattr(file, "getvalue") else file.read()
    return text.count("\\n"), len(text)
def add(file, text): file.seek(file.tell() + len(file.getvalue())); file.write(text)
""",
}


def test_a_text_stream_of_a_test_has_its_usual_methods(tmp_path: Path) -> None:
    assert failures(grade_local(tmp_path, TEXT_PROGRAMS["read"], TEXT_SUITE, TEXT_PROGRAMS)) == {}


ASKING = """
def ask(): return int(input())
def ask_name(): return input("Name: ")
"""
ASKING_SUITE = """
import pytest, solution
def test_no_prompt(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda: "5")
    assert solution.ask() == 5
def test_prompt(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: prompt + "Ann")
    assert solution.ask_name() == "Name: Ann"
"""


def test_a_replaced_input_gets_the_arguments_of_the_call(tmp_path: Path) -> None:
    assert failures(grade_local(tmp_path, ASKING, ASKING_SUITE, {"same": ASKING})) == {}


TRACED = """
def square(n):
    for step in range({steps}): print("step", step, "of the calculation")
    return n * n
"""
TRACED_SUITE = """
from solution import square
def test_one(): assert square(2) == 4
def test_many(): assert [square(n) for n in range(5)] == [0, 1, 4, 9, 16]
def test_printed(capsys): assert square(3) == 9 and capsys.readouterr().out.startswith("step 0 of")
def test_the_rest_is_dropped(capsys):
    assert [square(n) for n in range(5)] == [0, 1, 4, 9, 16] and len(capsys.readouterr().out) <= 1024 * 1024
def test_in_a_file(capfd): assert [square(n) for n in range(5)] == [0, 1, 4, 9, 16]
"""


def test_a_lot_of_printing_fails_no_test(tmp_path: Path) -> None:
    """A container cannot write files over 10 MB, and pytest keeps what was printed in a file."""
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (2_500_000, hard))
    try:
        reports = grade_local(tmp_path, TRACED.format(steps=1), TRACED_SUITE, {"traced": TRACED.format(steps=30_000)})
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    assert failures(reports) == {}
