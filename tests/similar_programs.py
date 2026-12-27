"""Programs for the tests of similarity: six students solve one task, each in their own way.

The task: a text has lines "student;subject;mark". Find the average mark of every student, the best three and
those who have a mark below 60. The task, the people and their programs are invented for these tests.
"""

from __future__ import annotations

import ast

PROGRAMS = {
    "Олена Коваль": '''"""Журнал оцінок."""


def read_marks(text):
    marks = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        name, subject, mark = line.split(";")
        if name not in marks:
            marks[name] = []
        marks[name].append((subject, int(mark)))
    return marks


def average(pairs):
    """Середній бал, два знаки після коми."""
    total = 0
    for _, mark in pairs:
        total += mark
    return round(total / len(pairs), 2)


def best(marks, count=3):
    averages = []
    for name in marks:
        averages.append((average(marks[name]), name))
    averages.sort(reverse=True)
    return [name for _, name in averages[:count]]


def in_trouble(marks):
    names = []
    for name, pairs in marks.items():
        for _, mark in pairs:
            if mark < 60:
                names.append(name)
                break
    return sorted(names)
''',
    "Ірина Бойко": '''class Journal:
    def __init__(self, text):
        self.rows = [row.split(";") for row in text.split("\\n") if row]

    def students(self):
        return sorted({row[0] for row in self.rows})

    def marks_of(self, student):
        return [int(row[2]) for row in self.rows if row[0] == student]

    def average_of(self, student):
        marks = self.marks_of(student)
        return round(sum(marks) / len(marks), 2)

    def best(self, count=3):
        return sorted(self.students(), key=self.average_of, reverse=True)[:count]

    def in_trouble(self):
        return [student for student in self.students() if min(self.marks_of(student)) < 60]


if __name__ == "__main__":
    journal = Journal(open("marks.txt", encoding="utf-8").read())
    print(*journal.best(), sep=", ")
''',
    "Анна Гнатюк": '''from collections import defaultdict
from statistics import mean


def parse(text):
    table = defaultdict(dict)
    rows = (line.partition(";") for line in text.splitlines() if ";" in line)
    for student, _, rest in rows:
        subject, _, mark = rest.rpartition(";")
        table[student][subject] = float(mark)
    return table


def report(text):
    table = parse(text)
    means = {student: mean(subjects.values()) for student, subjects in table.items()}
    ranking = sorted(means, key=means.get, reverse=True)
    failed = {student for student, subjects in table.items() if any(mark < 60 for mark in subjects.values())}
    lines = [f"{place}. {student}: {means[student]:.2f}" for place, student in enumerate(ranking[:3], start=1)]
    return "\\n".join(lines + ["Нижче 60: " + ", ".join(sorted(failed))])
''',
    "Тарас Швець": """def solve(text):
    lines = text.split("\\n")
    names = []
    sums = []
    counts = []
    bad = []
    i = 0
    while i < len(lines):
        parts = lines[i].split(";")
        i = i + 1
        if len(parts) != 3:
            continue
        mark = int(parts[2])
        if parts[0] in names:
            k = names.index(parts[0])
            sums[k] = sums[k] + mark
            counts[k] = counts[k] + 1
        else:
            names.append(parts[0])
            sums.append(mark)
            counts.append(1)
        if mark < 60 and parts[0] not in bad:
            bad.append(parts[0])
    k = 0
    while k < 3 and k < len(names):
        top = k
        for m in range(k + 1, len(names)):
            if sums[m] / counts[m] > sums[top] / counts[top]:
                top = m
        names[k], names[top] = names[top], names[k]
        sums[k], sums[top] = sums[top], sums[k]
        counts[k], counts[top] = counts[top], counts[k]
        k = k + 1
    return names[:3], bad
""",
    "Юлія Кос": '''import heapq
from dataclasses import dataclass, field


class BadLine(ValueError):
    """Рядок, який не вдалося прочитати."""


@dataclass
class Student:
    name: str
    marks: list[int] = field(default_factory=list)

    @property
    def average(self) -> float:
        return sum(self.marks) / len(self.marks)

    def __lt__(self, other: "Student") -> bool:
        return self.average < other.average


def load(text: str) -> list[Student]:
    students: dict[str, Student] = {}
    for number, line in enumerate(text.splitlines(), 1):
        try:
            name, _, mark = (part.strip() for part in line.split(";"))
            value = int(mark)
        except ValueError as error:
            raise BadLine(f"рядок {number}") from error
        if not 0 <= value <= 100:
            raise BadLine(f"рядок {number}: оцінка {value}")
        students.setdefault(name, Student(name)).marks.append(value)
    return list(students.values())


def main(text: str) -> None:
    students = load(text)
    for student in heapq.nlargest(3, students):
        print(student.name, format(student.average, ".2f"))
    print([student.name for student in students if min(student.marks) < 60])
''',
    "Іван Гай": """from functools import reduce


def add(table, row):
    match row.split(";"):
        case [name, subject, mark] if mark.isdigit():
            return {**table, name: [*table.get(name, []), int(mark)]}
        case _:
            return table


def top(pairs, count):
    if count == 0 or not pairs:
        return []
    first = max(pairs, key=lambda pair: pair[1])
    return [first[0]] + top([pair for pair in pairs if pair != first], count - 1)


def answer(text):
    table = reduce(add, text.split("\\n"), {})
    pairs = list(map(lambda name: (name, sum(table[name]) / len(table[name])), table))
    weak = filter(lambda name: any(map(lambda mark: mark < 60, table[name])), table)
    return {"найкращі": top(pairs, 3), "слабкі": sorted(weak), "усі": dict(pairs)}
""",
}


class _Rename(ast.NodeTransformer):
    def __init__(self, names: dict[str, str]) -> None:
        self._names = names

    def generic_visit(self, node: ast.AST) -> ast.AST:
        for field in ("id", "arg", "attr", "name"):
            name = getattr(node, field, None)
            if isinstance(name, str):
                setattr(node, field, self._names.get(name, name))
        return super().generic_visit(node)


def disguised(code: str) -> str:
    """A copy as a student hides it: other names, functions in another order, lines that do nothing."""
    tree = ast.parse(code)
    own: set[str] = set()
    for node in ast.walk(tree):
        match node:
            case ast.FunctionDef(name=name) | ast.ClassDef(name=name) | ast.arg(arg=name):
                own.add(name)
            case ast.Name(id=name, ctx=ast.Store()) | ast.Attribute(attr=name, ctx=ast.Store()):
                own.add(name)
    names = sorted(name for name in own if not name.startswith("_"))
    tree = _Rename({name: f"value_{number}" for number, name in enumerate(names)}).visit(tree)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    for function in functions:
        function.body.insert(1, ast.parse("nothing = 1").body[0])
    tree.body = [node for node in tree.body if node not in functions] + functions[::-1]
    return "# моя програма\n" + ast.unparse(tree)
