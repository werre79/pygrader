"""Checks with random data: the teacher's lines about the data of a task, read as text.

The host never runs these lines. It looks for mistakes in them, so that the form can name the line,
and for what the checks take from a program. Examples are made and answers are compared only in the
judge's container, by ``sandbox_runtime/pygrader_random.py``.
"""

from __future__ import annotations

import ast
import builtins
import difflib
import importlib
import importlib.util
import re
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pygrader.container_pair import PairResult, run_pair
from pygrader.models import RandomCheckResult, RandomSuiteResult, TaskLimits, TaskSpec
from pygrader.sandbox_runtime import Contract, module_names, random_config
from pygrader.suite_discovery import full_name, imported_names, unsafe_construct
from pygrader.utils import sanitize_utf8_text, start_stopwatch

MAX_CHECKS, MAX_CHARS, EXAMPLES, RECORD_FILE = 10, 10_000, 100, "random.json"

# How many arguments without a name each word of a description takes.
WORDS: Mapping[str, tuple[int, int | None]] = MappingProxyType({
    "integers": (2, 2), "floats": (2, 2), "booleans": (0, 0), "one_of": (1, None), "texts": (2, 3), "lists": (2, 3),
    "tuples": (2, 3), "sets": (2, 3), "dicts": (3, 4), "arrays": (2, None), "keyboard": (1, None), "raises": (2, 2),
})
_USAGE = {
    "integers": "integers(від, до)", "floats": "floats(від, до)", "booleans": "booleans()",
    "one_of": "one_of(перше, друге)", "texts": 'texts("літери", від, до)', "lists": "lists(що, від, до)",
    "tuples": "tuples(що, від, до)", "sets": "sets(що, від, до)", "dicts": "dicts(ключ, значення, від, до)",
    "arrays": "arrays(що, рядків, стовпців)", "keyboard": "keyboard(рядок, рядок)", "raises": "raises(ValueError, f(x))",
}
_NAMED_ARGUMENTS = {"lists": {"unique"}}
_WHOLE_LINE = ("keyboard", "raises")

# What a description may use without the reference.
_MODULES = ("math", "string", "random", "datetime")
_SHORT_NAMES = {"np": "numpy", "pd": "pandas"}
_BUILTINS = frozenset(name for name in dir(builtins) if not name.startswith("_"))
_LOOK_THE_SAME = str.maketrans("асеікорхуАВСЕІКМНОРТХУ", "aceikopxyABCEIKMHOPTXY")  # Cyrillic and Latin


@dataclass(frozen=True, slots=True)
class Names:
    """What the names of a reference stand for."""

    own: frozenset[str]  # defined in the entry file, or taken from the archive's own modules
    borrowed: Mapping[str, str]  # taken from elsewhere: {"sqrt": "math.sqrt"}; a student may not have them
    clock: tuple[str, ...]  # where it looks at the clock: "рядок 4: date.today()"


@dataclass(frozen=True, slots=True)
class Check:
    title: str
    text: str  # the lines as they are written, also the title
    line: int  # the number of the first of them in the form
    uses: tuple[str, ...]  # what is taken from the program


# --- the reference ----------------------------------------------------------------------

_SCOPES = (
    ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
)  # fmt: skip
_CLOCK = re.compile(r"datetime\.date\.today|(datetime\.datetime|pandas\.Timestamp)\.(today|now|utcnow)|time\.time(_ns)?")
# These tell the present time unless they are given another one: with so many arguments they are not.
_CLOCK_WITHOUT_TIME = {"time.localtime": 0, "time.gmtime": 0, "time.ctime": 0, "time.asctime": 0, "time.strftime": 1}


def names_of(submission_dir: Path, entry_file: str) -> Names:
    """Read the names of a reference whose files are known to be correct Python."""
    trees = {}
    files = {}
    for module, is_package in module_names(submission_dir).items():
        path = submission_dir.joinpath(*module.split("."))
        file = path / "__init__.py" if is_package else path.with_suffix(".py")
        trees[module] = ast.parse(file.read_bytes() if file.is_file() else b"")
        files[module] = file.relative_to(submission_dir).as_posix()
    entry = entry_file.removesuffix(".py").replace("/", ".")
    own, borrowed = _defined(entry, trees, files, set())
    clock = [
        f"{'' if module == entry else files[module] + ', '}рядок {line}: {call}"
        for module in sorted(trees, key=lambda module: (module != entry, module))
        for line, call in _clock_calls(trees[module])
    ]
    return Names(
        frozenset(own),
        {name: source for name, source in borrowed.items() if name not in own},
        tuple(dict.fromkeys(clock)),
    )


def _defined(
    module: str, trees: Mapping[str, ast.Module], files: Mapping[str, str], seen: set[str]
) -> tuple[set[str], dict[str, str]]:
    """The names that a module of the reference has, its own and borrowed ones."""
    own: set[str] = set()
    borrowed: dict[str, str] = {}
    seen.add(module)
    package = module if files[module].endswith("__init__.py") else module.rpartition(".")[0]
    for node in _done_by_import(trees[module]):
        match node:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
                own.add(name)
            case ast.Name(id=name, ctx=ast.Store()):
                own.add(name)
            case ast.Import(names=aliases):
                for one in aliases:
                    first = one.name.partition(".")[0]
                    if first in trees:
                        own.add(one.asname or first)
                    else:
                        borrowed[one.asname or first] = one.name if one.asname else first
            case ast.ImportFrom(names=aliases, module=source, level=level):
                try:
                    source = importlib.util.resolve_name("." * level + (source or ""), package)
                except ImportError:
                    continue
                for one in aliases:
                    if one.name != "*":
                        if source in trees:
                            own.add(one.asname or one.name)
                        else:
                            borrowed[one.asname or one.name] = f"{source}.{one.name}"
                    elif source not in trees:
                        borrowed |= _public_names(source)
                    elif source not in seen:
                        its_own, its_borrowed = _defined(source, trees, files, seen)
                        own |= {name for name in its_own if not name.startswith("_")}
                        borrowed |= {k: v for k, v in its_borrowed.items() if not k.startswith("_")}
    return own, borrowed


def _done_by_import(tree: ast.Module) -> Iterator[ast.AST]:
    """What an import of the file does: not the insides of functions, nor what only a script does."""
    left: list[ast.AST] = [*reversed(tree.body)]
    while left:
        node = left.pop()
        if isinstance(node, ast.If) and any(isinstance(n, ast.Name) and n.id == "__name__" for n in ast.walk(node.test)):
            left += reversed(node.orelse)
            continue
        yield node
        if not isinstance(node, _SCOPES):
            left += reversed([*ast.iter_child_nodes(node)])


def _public_names(module: str) -> dict[str, str]:
    """What ``from module import *`` gives, for the few modules of Python that matter here."""
    if module not in (*_MODULES, "time"):
        return {}
    return {name: f"{module}.{name}" for name in dir(importlib.import_module(module)) if not name.startswith("_")}


def _clock_calls(tree: ast.Module) -> list[tuple[int, str]]:
    names = imported_names(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level and node.names[0].name == "*":
            names = _public_names(node.module or "") | names
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and _tells_the_time(node, names)]
    return [(call.lineno, ast.unparse(call)) for call in sorted(calls, key=_position)]


def _tells_the_time(call: ast.Call, names: dict[str, str]) -> bool:
    name = full_name(call.func, names)
    if name in ("numpy.datetime64", "pandas.Timestamp", "pandas.to_datetime"):
        return any(isinstance(arg, ast.Constant) and arg.value in ("now", "today") for arg in call.args[:1])
    return bool(_CLOCK.fullmatch(name)) or len(call.args) <= _CLOCK_WITHOUT_TIME.get(name, -1)


def _position(node: ast.expr) -> tuple[int, int]:
    return node.lineno, node.col_offset


# --- the description --------------------------------------------------------------------


def parse(text: str, names: Names, libraries: Sequence[str]) -> tuple[list[Check], list[str]]:
    """The checks of a description, or every mistake in it. ``libraries`` are the ones the task allows."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > MAX_CHARS:
        return [], [f"опис задовгий: символів {_spaced(len(text))}, а можна до {_spaced(MAX_CHARS)}"]
    checks: list[Check] = []
    errors: list[str] = []
    titles: set[str] = set()
    found = 0
    for first_line, part in _parts(text):
        reader = _Reader(names, libraries, first_line)
        try:
            tree = ast.parse(part)
            if not tree.body:
                continue  # nothing but comments
            compile(tree, "<description>", "exec")  # notices what the grammar allows, as a ``yield``; runs nothing
            reader.read(tree)
        except SyntaxError as exc:
            reader.mistake(exc.lineno or 1, f"синтаксична помилка: {exc.msg}")
        except (MemoryError, RecursionError):
            reader.mistake(1, "вираз занадто складний, поділіть його на кілька рядків")
        found += 1
        errors += dict.fromkeys(reader.errors)
        if not reader.errors:
            title = _different(_own_title(part) or reader.title or "програма", titles)
            checks.append(Check(title, part, first_line, tuple(reader.uses)))
    if found > MAX_CHECKS:
        errors.append(f"перевірок забагато: {found}, а можна до {MAX_CHECKS}")
    if not found:
        errors.append("в описі немає жодної перевірки, лише коментарі")
    return checks, errors


def _spaced(number: int) -> str:
    return f"{number:,}".replace(",", " ")


def _parts(text: str) -> Iterator[tuple[int, str]]:
    """The lines between empty ones, and the number of the first of them."""
    lines: list[str] = []
    for number, line in enumerate([*text.split("\n"), ""], 1):
        if line.strip():
            lines.append(line)
        elif lines:
            yield number - len(lines), "\n".join(lines)
            lines = []


def _own_title(part: str) -> str:
    first = part.partition("\n")[0].strip()
    return first.lstrip("#").strip() if first.startswith("#") else ""


def _different(title: str, titles: set[str]) -> str:
    """The title, or ``title (2)`` if another check has it already."""
    one, number = title, 1
    while one in titles:
        number += 1
        one = f"{title} ({number})"
    titles.add(one)
    return one


@dataclass(slots=True)
class _Reader:
    """Reads the lines of one check."""

    names: Names
    libraries: Sequence[str]
    first_line: int
    errors: list[str] = field(default_factory=list)
    title: str = ""
    uses: dict[str, int] = field(default_factory=dict)  # names of the program, and the line where each is met first
    variables: set[str] = field(default_factory=set)
    from_program: set[str] = field(default_factory=set)  # variables that only a program can give
    seen: set[str] = field(default_factory=set)  # variables that a program has got and may have changed

    def mistake(self, line: int, text: str) -> None:
        self.errors.append(f"рядок {self.first_line + line - 1}: {text}")

    def read(self, tree: ast.Module) -> None:
        *before, last = tree.body
        for node in tree.body:
            if reason := _wrong_statement(node, node is last):
                return self.mistake(node.lineno, reason)
        if unsafe := unsafe_construct(tree, _SHORT_NAMES):
            what, does, line = unsafe
            what, done = what.partition(" that ")[0], {"returns": "повернула", "writes": "записала"}[does]
            return self.mistake(line, f"{what} в описі не можна: так виконалося б те, що {done} програма студента")
        for node in before:
            self._statement(node)
        assert isinstance(last, ast.Expr)
        self._last(last.value)
        return None

    def _statement(self, node: ast.stmt) -> None:
        loaded = self._names_in(node)
        self._words_in(node, None)
        given, changed = _given(node)
        for word in sorted(given & WORDS.keys()):
            self.mistake(node.lineno, f"{word} - слово опису, назвіть змінну інакше")
        if self._asks(loaded) or (loaded & self.seen and not (given and _describes(node))):
            self.from_program |= given | changed
            self.seen |= loaded | given
        self.variables |= given

    def _last(self, value: ast.expr) -> None:
        special = value if isinstance(value, ast.Call) and _word(value) in _WHOLE_LINE else None
        loaded = self._names_in(value)
        self._words_in(value, special)
        if special is not None and _word(special) == "keyboard":
            for name, line in [*self.uses.items()][:1]:
                self.mistake(line, f"keyboard(...) запускає програму цілою, тож {name} перевіряйте окремо, після порожнього рядка")
            return
        asked = value
        if special is not None and len(special.args) == 2:
            asked = special.args[1]
            loaded = {name.id for name in _free(asked)}
        own = [name.id for name in sorted(_free(asked), key=_position) if name.id in self.uses]
        called = [
            node.func.id
            for node in sorted((n for n in ast.walk(asked) if isinstance(n, ast.Call)), key=_position)
            if isinstance(node.func, ast.Name) and node.func.id in own
        ]
        self.title = next(iter([*called, *own, *self.uses]), "")
        if not self.errors and not self._asks(loaded) and not loaded & self.seen:
            reason = "останній рядок не залежить від програми, тому перевірку пройшла б будь-яка робота"
            self.mistake(value.lineno, reason)

    def _asks(self, loaded: set[str]) -> bool:
        """Whether only a program can say what these names give."""
        return any(name in self.from_program or (name in self.uses and name not in self.variables) for name in loaded)

    def _names_in(self, node: ast.AST) -> set[str]:
        """The names that a line takes from outside; each has to be known."""
        loaded = sorted(_free(node), key=_position)
        self.variables |= _named_inside(node)
        for name in loaded:
            if name.id in self.variables:
                continue
            if name.id in self.names.own and name.id not in WORDS:
                self.uses.setdefault(name.id, name.lineno)
            elif reason := self._what_is_wrong(name.id):
                self.mistake(name.lineno, reason)
        return {name.id for name in loaded}

    def _what_is_wrong(self, name: str) -> str | None:
        if name in WORDS:
            if name in self.names.own:
                return (
                    f"{name} - і слово опису, і ім'я в еталоні. Перейменуйте його в еталоні, "
                    "а якщо цю назву вимагає умова, пишіть звичайні тести"
                )
            if name == "arrays" and "numpy" not in self.libraries:
                return "arrays дає масиви numpy, а цю бібліотеку в завданні не позначено"
            return None
        if library := _SHORT_NAMES.get(name):
            return None if library in self.libraries else f"{name} - це бібліотека {library}, а її в завданні не позначено"
        if name == "input":
            return "input() викликає сама програма, а введені рядки описує keyboard(...)"
        if name in _MODULES or name in _BUILTINS:
            return None
        if source := self.names.borrowed.get(name):
            first, dot, rest = source.partition(".")
            short = next((k for k, v in _SHORT_NAMES.items() if v == first), first)
            advice = f"Пишіть {short}{dot}{rest}"
            if short not in (*_MODULES, *_SHORT_NAMES):
                advice = f"В описі є лише {', '.join(_MODULES)}, np і pd"
            return f"{name} еталон лише імпортує, у програмі студента цього імені може не бути. {advice}"
        known = sorted({*WORDS, *self.names.own, *self.variables, *_BUILTINS})
        if name.translate(_LOOK_THE_SAME) in (one.translate(_LOOK_THE_SAME) for one in known):
            return f"невідоме ім'я «{name}»: якась літера в ньому українська, а має бути латинська, або навпаки"
        similar = [f"{module}.{name}" for module in _MODULES if hasattr(importlib.import_module(module), name)]
        similar += difflib.get_close_matches(name, known, n=1)
        return f"невідоме ім'я «{name}»" + (f". Може, {similar[0]}?" if similar else "")

    def _words_in(self, node: ast.AST, whole_line: ast.Call | None) -> None:
        """Every word of the description has to be a call with the right arguments."""
        calls = [n for n in ast.walk(node) if isinstance(n, ast.Call) and _word(n)]
        called = {id(call.func) for call in calls}
        for name in _free(node):
            if name.id in WORDS and name.id not in self.variables and id(name) not in called:
                self.mistake(name.lineno, f"{name.id} пишуть із дужками: {_USAGE[name.id]}")
        for call in calls:
            word = _word(call)
            if word in self.names.own or word in self.variables:
                continue
            if not _is_written_well(word, call):
                self.mistake(call.lineno, f"{word} пишуть так: {_USAGE[word]}")
            elif word in _WHOLE_LINE:
                if call is not whole_line:
                    self.mistake(call.lineno, f"{word}(...) має бути останнім рядком перевірки, без нічого навколо")
            elif self._asks({name.id for name in _free(call)}):
                what = ast.unparse(call)
                self.mistake(call.lineno, f"{what} залежить від програми, а приклади вигадуються до її запуску")
                break


def _wrong_statement(node: ast.stmt, is_last: bool) -> str | None:
    """Data and objects are prepared by ``name = ...`` and by calls; the last line is what is compared."""
    match node:
        case ast.Expr():
            return None
        case ast.Assign() | ast.AugAssign() | ast.AnnAssign(value=ast.expr()):
            return "останній рядок порівнюється з еталоном, тому це має бути виклик або вираз, а не «=»" if is_last else None
        case ast.Import() | ast.ImportFrom():
            return f"import тут не потрібен: {', '.join(_MODULES)} уже є, а np і pd - якщо бібліотеку позначено"
        case ast.Assert():
            return "assert тут не потрібен, лишіть сам вираз: його порівняє PyGrader"
    return "можна писати лише «ім'я = ...» і виклики, а в останньому рядку - вираз"


def _word(call: ast.Call) -> str:
    return call.func.id if isinstance(call.func, ast.Name) and call.func.id in WORDS else ""


def _is_written_well(word: str, call: ast.Call) -> bool:
    if any(keyword.arg not in _NAMED_ARGUMENTS.get(word, ()) for keyword in call.keywords):
        return False
    if any(isinstance(arg, ast.Starred) for arg in call.args):
        return word != "raises"  # nobody knows how many there will be
    low, high = WORDS[word]
    if not low <= len(call.args) <= (high or len(call.args)):
        return False
    return word != "raises" or _is_exception(call.args[0])


def _describes(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Call) and _word(n) for n in ast.walk(node))


def _given(node: ast.stmt) -> tuple[set[str], set[str]]:
    """The variables that a line makes, and those whose insides it changes: ``xs`` of ``xs[0] = 5``."""
    given, changed = _named_inside(node), set()
    left: list[ast.expr] = []
    if isinstance(node, ast.Assign):
        left = [*node.targets]
    elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        left = [node.target]
    while left:
        match left.pop():
            case ast.Name(id=name):
                given.add(name)
            case ast.Tuple(elts=parts) | ast.List(elts=parts):
                left += parts
            case ast.Starred(value=part):
                left.append(part)
            case ast.Subscript(value=owner) | ast.Attribute(value=owner):
                while isinstance(owner, (ast.Subscript, ast.Attribute)):
                    owner = owner.value
                if isinstance(owner, ast.Name):
                    changed.add(owner.id)
    return given, changed


def _named_inside(node: ast.AST) -> set[str]:
    """``y`` of ``f((y := 3), y)``."""
    return {n.target.id for n in ast.walk(node) if isinstance(n, ast.NamedExpr)}


def _is_exception(node: ast.expr) -> bool:
    if isinstance(node, ast.Tuple):
        return bool(node.elts) and all(map(_is_exception, node.elts))
    return isinstance(node, (ast.Name, ast.Attribute))


def _free(node: ast.AST, bound: frozenset[str] = frozenset()) -> Iterator[ast.Name]:
    """The names an expression takes from outside: not the ``x`` of ``[x * x for x in xs]``."""
    match node:
        case ast.Name(ctx=ast.Load()):
            if node.id not in bound:
                yield node
        case ast.Lambda(args=args, body=body):
            for default in (*args.defaults, *filter(None, args.kw_defaults)):
                yield from _free(default, bound)
            every = (*args.posonlyargs, *args.args, *args.kwonlyargs, *filter(None, (args.vararg, args.kwarg)))
            yield from _free(body, bound | {arg.arg for arg in every})
        case ast.ListComp() | ast.SetComp() | ast.GeneratorExp() | ast.DictComp():
            for one in node.generators:
                yield from _free(one.iter, bound)
                bound |= {n.id for n in ast.walk(one.target) if isinstance(n, ast.Name)}
                for condition in one.ifs:
                    yield from _free(condition, bound)
            for part in (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,):
                yield from _free(part, bound)
        case ast.AugAssign(target=ast.Name() as target):  # ``x += 1`` needs ``x`` too
            yield from _free(ast.copy_location(ast.Name(target.id, ast.Load()), target), bound)
            yield from _free(node.value, bound)
        case ast.AnnAssign(value=ast.expr() as value):
            yield from _free(value, bound)
        case _:
            for child in ast.iter_child_nodes(node):
                yield from _free(child, bound)


# --- the suite --------------------------------------------------------------------------


class _Infrastructure(Exception):
    """Docker or the judge has failed, so nobody knows whether the submission is right."""


def run_checks(
    submission_dir: Path,
    spec: TaskSpec,
    checks: Sequence[Mapping[str, Any]],
    image: str,
    *,
    contract: Contract,
    owner: str = "cli",
    docker_bin: str = "docker",
) -> tuple[RandomSuiteResult, str | None]:
    """Compare a submission with the recorded examples. The second value is the reason of an INFRA_ERROR.

    A submission that hangs loses one check, and the others go on in a new pair of containers with the
    whole time again. Only the first check of a pair had all the time and all the memory. Another one,
    where the pair ends, becomes the first of the next pair instead of being lost.
    """
    elapsed_ms = start_stopwatch(clock=time.monotonic)
    found: dict[int, RandomCheckResult] = {}
    groups, lost, error = [list(range(len(checks)))], Counter[int](), None
    try:
        while groups:
            only = groups.pop(0)
            job = {"mode": "check", "checks": [dict(one) if n in only else {} for n, one in enumerate(checks)], "only": only}
            config = random_config(submission_dir, spec.entry_file, job, contract, spec.libraries)
            pair = run_pair(
                submission_dir, config, spec.limits, image, libraries=spec.libraries, owner=owner, docker_bin=docker_bin
            )
            groups += _read_pair(pair, only, checks, spec.limits, lost, found)
    except _Infrastructure as exc:
        found, error = {}, str(exc)
    results = [found[number] for number in sorted(found)]
    suite = RandomSuiteResult(
        verdict="OK" if error is None else "INFRA_ERROR",
        duration_ms=elapsed_ms(),
        passed=sum(check.status == "passed" for check in results),
        total=len(checks),
        checks=results,
    )
    return suite, error


def _read_pair(
    pair: PairResult,
    only: list[int],
    checks: Sequence[Mapping[str, Any]],
    limits: TaskLimits,
    lost: Counter[int],
    found: dict[int, RandomCheckResult],
) -> list[list[int]]:
    """Put what a pair has found out into ``found``. Returns the groups of checks that have to run after it."""
    state = _end_of(pair)
    if pair.report is None:
        if len(only) > 1:  # one of them is guilty, and nobody knows which one
            return [[number] for number in only]
        found[only[0]] = _result(checks[only[0]], {}, _why(state, limits))
        return []
    tests = {int(test["name"].removeprefix("test_")): test for test in pair.report["tests"]}
    results = {int(number): result for number, result in pair.report["random"].items()}
    done, rest = [number for number in only if number in tests], [number for number in only if number not in tests]
    if state == "ok" and rest:
        raise _Infrastructure(f"The checks {rest} did not run: {pair.report['errors']}")
    if state != "ok":
        last = done.pop() if done else rest.pop(0)
        result, note = results.get(last, {}), _why(state, limits)
        lost[last] += state == "lost"  # somebody else may have stopped the container: once is no reason
        if result.get("wrong"):
            found[last] = _result(checks[last], result, f"далі програма {note}")
        elif last == only[0] and (state != "lost" or lost[last] > 1):
            found[last] = _result(checks[last], result, note)
        else:
            rest.insert(0, last)
    for number in done:
        found[number] = _verdict(checks[number], tests[number], results.get(number, {}))
    return [rest] if rest else []


def _end_of(pair: PairResult) -> str:
    """The state of the report. "memory" if the program had too little, "silent" if the judge has no report."""
    if pair.error is not None:
        raise _Infrastructure(pair.error)
    if pair.timed_out and pair.judge.status in ("", "created"):
        raise _Infrastructure("Docker did not start the judge")
    if pair.report is None:
        if pair.timed_out or pair.judge.oom_killed or pair.judge.crashed:
            return "silent"
        raise _Infrastructure("The judge stopped without a report")
    state: str = pair.report["state"]
    if state not in ("ok", "timeout", "lost", "protocol"):
        raise _Infrastructure(pair.report["detail"])
    return "memory" if state == "lost" and pair.student.oom_killed else state


def _why(state: str, limits: TaskLimits) -> str:
    return {
        "timeout": f"не відповіла за {limits.timeout_s:g} с",
        "memory": f"вичерпала пам'ять ({limits.memory_mb} МіБ)",
        "lost": "завершилася посеред перевірки",
        "protocol": "порушила зв'язок із перевіркою",
        "silent": "відповіді завеликі, щоб їх порівняти",
    }[state]


def _verdict(check: Mapping[str, Any], test: Mapping[str, Any], result: Mapping[str, Any]) -> RandomCheckResult:
    if "wrong" not in result or (test["outcome"] == "passed") == bool(result["wrong"]):
        raise _Infrastructure(f"The judge has failed in {check['title']}: {test['message']}")
    return _result(check, result, None)


def _result(check: Mapping[str, Any], result: Mapping[str, Any], note: str | None) -> RandomCheckResult:
    example = result.get("example") or result.get("broke_on")

    def text(value: str | None) -> str | None:
        return sanitize_utf8_text(value) if value else None

    return RandomCheckResult(
        title=check["title"],
        status="failed" if note or result["wrong"] else "passed",
        examples=check.get("examples", 0),
        wrong=result.get("wrong", 0),
        example=text(example),
        typed=check.get("typed", False),
        got=text(result.get("got")),
        expected=text(result.get("expected")),
        note=note,
    )
