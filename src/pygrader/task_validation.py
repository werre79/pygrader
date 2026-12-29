"""Save-time checks for task drafts submitted from the admin form (host only, no Docker).

Every function returns human-readable Ukrainian messages, one per problem, so the form can show
them all at once instead of failing on a student's first submission.
"""

from __future__ import annotations

import ast
import math
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from pydantic import ValidationError

from pygrader.ingest import InvalidSubmissionError, ingest_submission
from pygrader.libraries import LIBRARIES, complete, hidden_modules, library_of
from pygrader.models import (
    MIN_LIBRARY_CPUS,
    MIN_LIBRARY_MEMORY_MB,
    RuffRulesConfig,
    TaskLimits,
    TaskSpec,
    TaskWeights,
)
from pygrader.random_data import names_of, parse
from pygrader.static_analysis import check_syntax
from pygrader.suite_discovery import discover_tests
from pygrader.utils import SAFE_TASK_ID_RE

FORM_BOUNDS: dict[str, tuple[float, float]] = {
    "timeout_s": (1, 60),
    "memory_mb": (32, 1024),
    "cpus": (0.1, 4.0),
    "pids_limit": (16, 256),
}
MAX_SUITE_FILES = 50

_LIMIT_LABELS = {
    "timeout_s": "Час на запуск (с)",
    "memory_mb": "Пам’ять (МіБ)",
    "cpus": "Процесори",
    "pids_limit": "Кількість процесів",
}
_WEIGHT_FIELDS = {
    "weight_visible": "Вага видимих тестів",
    "weight_hidden": "Вага прихованих тестів",
    "weight_static": "Вага стилю коду",
    "weight_random": "Вага випадкових даних",
}


def parse_csv_list(raw: str) -> list[str]:
    """``"E, F,,W"`` → ``["E", "F", "W"]``."""
    return [item.strip() for item in raw.split(",") if item.strip()]


def _number(form: Mapping[str, str], key: str, label: str, errors: list[str]) -> float | None:
    raw = form.get(key, "").strip().replace(",", ".")
    try:
        value = float(raw)
    except ValueError:
        errors.append(f"{label}: потрібне число, отримано {raw!r}")
        return None
    if not math.isfinite(value):
        errors.append(f"{label}: потрібне скінченне число")
        return None
    return value


def _pydantic_messages(exc: ValidationError) -> list[str]:
    out = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"])
        msg = str(err["msg"]).removeprefix("Value error, ")
        out.append(f"{loc}: {msg}" if loc else msg)
    return out


def _ruff_rules(form: Mapping[str, str], errors: list[str]) -> RuffRulesConfig:
    data: dict[str, object] = {}
    for key, field in (
        ("ruff_select", "select"),
        ("ruff_banned_apis", "banned_apis"),
        ("ruff_block_codes", "block_codes"),
    ):
        if key in form:
            data[field] = parse_csv_list(form[key])
    if form.get("ruff_max_complexity", "").strip():
        value = _number(form, "ruff_max_complexity", "Максимальна складність", errors)
        if value is not None:
            data["max_complexity"] = int(value)
    if form.get("ruff_penalty", "").strip():
        value = _number(form, "ruff_penalty", "Штраф за зауваження", errors)
        if value is not None:
            data["penalty_per_issue"] = value
    if "ruff_select" in form:  # the advanced section was submitted: a missing checkbox means off
        data["block_on_violation"] = form.get("ruff_block_on_violation") == "on"
    try:
        return RuffRulesConfig.model_validate(data)
    except ValidationError as exc:
        errors.extend(f"Ruff: {m}" for m in _pydantic_messages(exc))
        return RuffRulesConfig()


def form_libraries(form: Mapping[str, str]) -> tuple[str, ...]:
    """The ticked libraries, with ``numpy`` that all the others need."""
    return complete(name for name in LIBRARIES if form.get(f"library_{name}") == "on")


def build_spec(form: Mapping[str, str], task_id: str) -> tuple[TaskSpec | None, list[str]]:
    """Build a ``cs1`` :class:`TaskSpec` from form fields, or return every problem found."""
    errors: list[str] = []
    if not SAFE_TASK_ID_RE.match(task_id):
        errors.append(
            "Ідентифікатор: лише латинські літери, цифри, «_» і «-», починається з літери або цифри"
        )
    title = form.get("title", "").strip()
    description = form.get("description", "").replace("\r\n", "\n").strip()
    entry_file = form.get("entry_file", "").strip()
    if not title:
        errors.append("Назва: поле не може бути порожнім")
    if not description:
        errors.append("Умова: поле не може бути порожнім")

    # Empty lines at the beginning stay, so the others keep their numbers.
    random_data = form.get("random_data", "").replace("\r\n", "\n").rstrip()
    weights_raw = {k: _number({"weight_random": "0", **form}, k, label, errors) for k, label in _WEIGHT_FIELDS.items()}
    weights: TaskWeights | None = None
    if all(v is not None for v in weights_raw.values()):
        try:
            weights = TaskWeights(
                visible_tests=weights_raw["weight_visible"],  # type: ignore[arg-type]
                hidden_tests=weights_raw["weight_hidden"],  # type: ignore[arg-type]
                static_analysis=weights_raw["weight_static"],  # type: ignore[arg-type]
                random_data=weights_raw["weight_random"],  # type: ignore[arg-type]
            )
        except ValidationError as exc:
            errors.extend(
                f"Ваги (сума має дорівнювати 100): {m}" for m in _pydantic_messages(exc)
            )

    if weights is not None and random_data and not weights.random_data:
        errors.append("Випадкові дані: опис є, а вага 0. Дайте цій частині вагу або приберіть опис")
    if weights is not None and weights.random_data and not random_data:
        errors.append("Випадкові дані: вага є, а опису немає. Опишіть дані або поставте вагу 0")

    limits_data: dict[str, float] = {}
    for key, (low, high) in FORM_BOUNDS.items():
        value = _number(form, key, _LIMIT_LABELS[key], errors)
        if value is None:
            continue
        if not low <= value <= high:
            errors.append(f"{_LIMIT_LABELS[key]}: має бути від {low:g} до {high:g}")
            continue
        limits_data[key] = value if key == "cpus" else int(value)

    libraries = form_libraries(form)
    if libraries and (
        limits_data.get("memory_mb", math.inf) < MIN_LIBRARY_MEMORY_MB
        or limits_data.get("cpus", math.inf) < MIN_LIBRARY_CPUS
    ):
        cpus = f"{MIN_LIBRARY_CPUS:g}".replace(".", ",")
        errors.append(
            f"Завдання з бібліотеками потребує щонайменше {MIN_LIBRARY_MEMORY_MB} МіБ пам’яті й {cpus} процесора"
        )

    ruff_rules = _ruff_rules(form, errors)
    if errors or weights is None or len(limits_data) != len(FORM_BOUNDS):
        return None, errors or ["Невірні дані форми"]
    try:
        spec = TaskSpec(
            id=task_id,
            title=title,
            description=description,
            libraries=libraries,
            entry_file=entry_file,
            limits=TaskLimits(**limits_data),  # type: ignore[arg-type]
            weights=weights,
            ruff_rules=ruff_rules,
            random_data=random_data,
        )
    except ValidationError as exc:
        messages = _pydantic_messages(exc)
        return None, [m.replace("entry_file:", "Файл розв'язку (.py):") for m in messages]
    return spec, []


def _is_safe_name(name: str) -> bool:
    return bool(name) and name not in {".", ".."} and not any(c in name for c in "/\\\x00")


def _is_test_module(name: str) -> bool:
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def _uses_state_machine(tree: ast.AST) -> bool:
    """A machine of Hypothesis makes a test class while it runs: the host cannot know of such tests."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
        else:
            continue
        if any(f"{name}.".startswith("hypothesis.stateful.") for name in names):
            return True
    return False


def _imported(tree: ast.AST) -> Iterator[str]:
    """The first parts of the names: ``matplotlib`` for ``import matplotlib.pyplot``."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            yield node.module.partition(".")[0]


def validate_suite(files: Mapping[str, bytes], label: str, libraries: Sequence[str] = ()) -> list[str]:
    """Check one test suite (visible or hidden) exactly as the grader will enumerate it.

    ``libraries`` are the ones the task allows: the tests may import no others.
    """
    errors: list[str] = []
    if len(files) > MAX_SUITE_FILES:
        errors.append(f"{label}: забагато файлів ({len(files)}), максимум {MAX_SUITE_FILES}")
    bad_names = [n for n in files if not _is_safe_name(n)]
    errors.extend(f"{label}: недопустиме ім'я файлу {n!r}" for n in bad_names)
    if not any(_is_test_module(n) for n in files):
        errors.append(f"{label}: потрібен хоча б один файл test_*.py або *_test.py")
    for name, data in files.items():
        if not name.endswith(".py") or name in bad_names:
            continue
        try:
            tree = ast.parse(data.decode("utf-8-sig"), filename=name)
        except UnicodeDecodeError:
            errors.append(f"{label}: {name} має бути у кодуванні UTF-8")
            continue
        except SyntaxError as exc:
            errors.append(f"{label}: синтаксична помилка у {name}, рядок {exc.lineno}: {exc.msg}")
            continue
        if _uses_state_machine(tree):
            errors.append(
                f"{label}: {name} бере hypothesis.stateful, а такі тести не підтримуються. Дії в довільному порядку "
                "опишіть у полі «Випадкові дані» рядком із «|»: s.push(integers(0, 9)) | s.pop()"
            )
        for module in dict.fromkeys(_imported(tree)):
            if module in hidden_modules(libraries) and f"{module}.py" not in files:
                library = library_of(module)
                what = "цю бібліотеку" if library == module else f"бібліотеку {library}"
                errors.append(f"{label}: {name} імпортує {module}, але {what} в завданні не позначено")
    if errors:
        return errors
    with tempfile.TemporaryDirectory(prefix="pygrader_suite_") as tmp:
        suite_dir = Path(tmp)
        for name, data in files.items():
            (suite_dir / name).write_bytes(data)
        try:
            discover_tests(suite_dir)
        except ValueError as exc:
            if str(exc).startswith("No static tests found"):
                errors.append(f"{label}: не знайдено жодного тесту (функції test_… у файлах test_*.py)")
            else:
                errors.append(f"{label}: тести не підтримуються — {exc}")
    return errors


def validate_reference(name: str, data: bytes, entry_file: str) -> list[str]:
    """Check the reference solution with the same ingestion rules students face."""
    expected = ".zip" if "/" in entry_file else ".py"
    if not name.lower().endswith(expected):
        kind = "архів .zip із пакетом" if expected == ".zip" else "один файл .py"
        return [f"Еталонний розв'язок: для файлу {entry_file!r} потрібен {kind}"]
    with tempfile.TemporaryDirectory(prefix="pygrader_ref_") as tmp:
        try:
            ingest_submission(Path(tmp) / "submission", entry_file, file_name=name, file_bytes=data)
        except InvalidSubmissionError as exc:
            return [f"Еталонний розв'язок не приймається: {exc}"]
    return []


def validate_random(text: str, reference: tuple[str, bytes], entry_file: str, libraries: Sequence[str]) -> list[str]:
    """Compare the description of random data with a reference that ``validate_reference`` has accepted."""
    with tempfile.TemporaryDirectory(prefix="pygrader_ref_") as tmp:
        staged = ingest_submission(
            Path(tmp) / "submission", entry_file, file_name=reference[0], file_bytes=reference[1]
        )
        if error := check_syntax(staged.submission_dir):
            where = f"{error.filename}, рядок {error.line}" if error.line else error.filename
            return [f"Еталонний розв'язок: синтаксична помилка у {where}: {error.message}"]
        _checks, errors = parse(text, names_of(staged.submission_dir, entry_file), libraries)
    return [f"Випадкові дані: {error}" for error in errors]
