"""Contracts: which functions, classes and objects the reference solution hands to the tests.

The judge lets a submission hand over such a thing only where the reference does. A contract is
recorded by running the reference once. It is stored under a hash of everything it depends on, so
a new version of a task, of the tests or of the judge simply gets a new record. The examples with
random data are recorded here too, but only once for a version: all its submissions get the same.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pygrader.ingest import InvalidSubmissionError, ingest_files, ingest_submission
from pygrader.models import RandomSuiteResult, TaskSpec, VisibleSuiteResult
from pygrader.random_data import RECORD_FILE
from pygrader.random_suite import make_record, repeat_answers
from pygrader.sandbox import RUN_DIR_PREFIX
from pygrader.sandbox_runtime import RUNTIME_DIR, Contract
from pygrader.suite_runner import record_contract
from pygrader.task_store import read_random, write_random
from pygrader.tasks import InfraConfigError
from pygrader.utils import cleanup_tree

if TYPE_CHECKING:
    from pygrader.config import Settings

SUITES = ("tests_visible", "tests_hidden")
# One process grades several submissions at once; the first one records, the others wait for it.
_RECORDING = threading.Lock()


class ReferenceFailsError(InfraConfigError):
    """The reference solution does not pass the task's own tests, so nobody can be graded.

    The message may reach a student; ``details`` name hidden tests and are for the teacher.
    """

    def __init__(self, results: dict[str, tuple[VisibleSuiteResult, str | None]]) -> None:
        super().__init__(
            "The tests of this task cannot be run. The teacher sees the reason in a trial run of the task"
            if any(result.verdict == "INFRA_ERROR" for result, _error in results.values())
            else "The reference solution does not pass the tests of this task"
        )
        self.results = results
        problems = [f"{suite}: {error}" for suite, (_result, error) in results.items() if error is not None]
        problems += [
            f"{suite}: {case.name}: {case.message or case.status}"
            for suite, (result, _error) in results.items()
            for case in result.cases
            if case.status != "passed"
        ]
        if any("No module named 'hypothesis'" in problem for problem in problems):  # an image of an older PyGrader
            problems.insert(0, "В образах ще немає бібліотеки Hypothesis. Виконайте `pygrader build-images`")
        self.details = "; ".join(problems)[:1000]


class RandomDataError(InfraConfigError):
    """The reference solution cannot judge others by random data, so nobody can be graded.

    The message may reach a student; ``result`` has examples and is for the teacher.
    """

    def __init__(self, result: RandomSuiteResult) -> None:
        super().__init__(
            "Еталон цього завдання не пройшов перевірки на випадкових даних. "
            "Причину викладач побачить у пробному запуску завдання"
        )
        self.result = result


def _files_below(root: Path) -> list[Path]:
    return [p for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts]


def _key(tests_root: Path, spec: TaskSpec, image: str) -> str:
    digest = hashlib.sha256(json.dumps([image, spec.entry_file, spec.libraries]).encode())
    for root in (RUNTIME_DIR, *(tests_root / name for name in (*SUITES, "reference"))):
        for path in _files_below(root):
            data = path.read_bytes()
            digest.update(json.dumps([root.name, path.relative_to(root).as_posix(), len(data)]).encode())
            digest.update(data)
    return digest.hexdigest()


@contextmanager
def _staged_reference(tests_root: Path, spec: TaskSpec) -> Iterator[Path]:
    staged = Path(tempfile.mkdtemp(prefix=f"{RUN_DIR_PREFIX}{os.getpid()}_reference_"))
    try:
        _stage_reference(tests_root / "reference", spec, staged / "submission")
        yield staged / "submission"
    finally:
        cleanup_tree(staged)


def _stage_reference(reference_dir: Path, spec: TaskSpec, target: Path) -> None:
    """Prepare the reference exactly as a student's upload: one ``.py``, a ``.zip`` or a folder."""
    files = _files_below(reference_dir) if reference_dir.is_dir() else []
    if not files:
        raise InfraConfigError(f"Task {spec.id} has no reference solution")
    contents = {path.relative_to(reference_dir).as_posix(): path.read_bytes() for path in files}
    try:
        if len(files) == 1 and files[0].parent == reference_dir:
            (name, data), = contents.items()
            ingest_submission(target, spec.entry_file, file_name=name, file_bytes=data)
        else:
            ingest_files(target, spec.entry_file, contents, file_name="reference.zip")
    except InvalidSubmissionError as exc:
        raise InfraConfigError(f"The reference solution of {spec.id} is not accepted: {exc}") from exc


def _record(
    spec: TaskSpec, tests_root: Path, settings: Settings, image: str, owner: str
) -> dict[str, Contract]:
    with _staged_reference(tests_root, spec) as reference:

        def run(suite: str) -> tuple[VisibleSuiteResult, str | None, Contract | None]:
            return record_contract(
                reference,
                tests_root / suite,
                spec.limits,
                image,
                libraries=spec.libraries,
                owner=owner,
                docker_bin=settings.docker_bin,
            )

        with ThreadPoolExecutor(len(SUITES)) as pool:
            runs = dict(zip(SUITES, pool.map(run, SUITES), strict=True))
    contracts = {suite: contract for suite, (_result, _error, contract) in runs.items() if contract is not None}
    if len(contracts) < len(SUITES) or any(result.passed < result.total for result, _e, _c in runs.values()):
        raise ReferenceFailsError({suite: (result, error) for suite, (result, error, _c) in runs.items()})
    return contracts


def ensure_contracts(
    spec: TaskSpec, tests_root: Path, settings: Settings, image: str, *, owner: str = "cli"
) -> dict[str, Contract]:
    """The contract of each suite: read from disk, or recorded now if this version has none yet.

    ``image`` is an id: after a new build the libraries may return something else.
    """
    path = settings.contracts_root / f"{_key(tests_root, spec, image)}.json"
    if not path.is_file():
        with _RECORDING:
            if not path.is_file():
                _write(path, _record(spec, tests_root, settings, image, owner))
    return _read(path)


def ensure_random(
    spec: TaskSpec, version_root: Path, settings: Settings, image: str, *, owner: str = "cli", make: bool = False
) -> tuple[list[dict[str, Any]], Contract]:
    """The checks of a version with their recorded examples, and the contract of their suite.

    Only a trial run may ``make`` the examples, and only once. The contract is recorded for every
    image, and then the reference has to give the same answers again.
    """
    if (found := _recorded(spec, version_root, settings, image)) is None:
        with _RECORDING:
            if _recorded(spec, version_root, settings, image) is None:
                _record_random(spec, version_root, settings, image, owner, make)
        found = _recorded(spec, version_root, settings, image)
    assert found is not None
    return found


def _recorded(
    spec: TaskSpec, version_root: Path, settings: Settings, image: str
) -> tuple[list[dict[str, Any]], Contract] | None:
    record = read_random(version_root)
    if record is None:
        return None
    path = _random_path(spec, version_root, settings, image)
    return (record["checks"], _read(path)) if path.is_file() else None


def _record_random(
    spec: TaskSpec, version_root: Path, settings: Settings, image: str, owner: str, make: bool
) -> None:
    record = read_random(version_root)
    is_new = record is None
    if is_new and not make:
        raise InfraConfigError("У цієї версії завдання ще немає прикладів із випадковими даними: зробіть пробний запуск")
    docker: dict[str, Any] = {"owner": owner, "docker_bin": settings.docker_bin}
    with _staged_reference(version_root, spec) as reference:
        if record is None:
            record, result = make_record(reference, spec, f"{spec.id} {version_root.name}", image, **docker)
            if result.passed < result.total:
                raise RandomDataError(result)
        contract, result = repeat_answers(reference, spec, record["checks"], image, **docker)
        if result.passed < result.total:
            raise RandomDataError(result)
    if is_new:
        write_random(version_root, record)
    _write(_random_path(spec, version_root, settings, image), contract)


def _random_path(spec: TaskSpec, version_root: Path, settings: Settings, image: str) -> Path:
    examples = (version_root / RECORD_FILE).read_bytes()
    key = hashlib.sha256(_key(version_root, spec, image).encode() + examples).hexdigest()
    return settings.contracts_root / f"{key}.json"


def _write(path: Path, contracts: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(contracts), encoding="ascii")
    os.replace(tmp, path)


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise InfraConfigError(f"Damaged contract file {path.name}: {exc}") from exc
