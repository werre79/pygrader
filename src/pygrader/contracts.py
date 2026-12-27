"""Contracts: which functions, classes and objects the reference solution hands to the tests.

The judge lets a submission hand over such a thing only where the reference does. A contract is
recorded by running the reference once. It is stored under a hash of everything it depends on, so
a new version of a task, of the tests or of the judge simply gets a new record.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import threading
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

from pygrader.ingest import InvalidSubmissionError, ingest_submission
from pygrader.models import TaskSpec, VisibleSuiteResult
from pygrader.sandbox import RUN_DIR_PREFIX
from pygrader.sandbox_runtime import RUNTIME_DIR, Contract
from pygrader.suite_runner import record_contract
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
        self.details = "; ".join(problems)[:1000]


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


def _stage_reference(reference_dir: Path, spec: TaskSpec, target: Path) -> None:
    """Prepare the reference exactly as a student's upload: one ``.py``, a ``.zip`` or a folder."""
    files = _files_below(reference_dir) if reference_dir.is_dir() else []
    if not files:
        raise InfraConfigError(f"Task {spec.id} has no reference solution")
    name, data = files[0].name, files[0].read_bytes()
    if len(files) > 1 or files[0].parent != reference_dir:
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as zf:
            for path in files:
                zf.writestr(path.relative_to(reference_dir).as_posix(), path.read_bytes())
        name, data = "reference.zip", archive.getvalue()
    try:
        ingest_submission(target, spec.entry_file, file_name=name, file_bytes=data)
    except InvalidSubmissionError as exc:
        raise InfraConfigError(f"The reference solution of {spec.id} is not accepted: {exc}") from exc


def _record(
    spec: TaskSpec, tests_root: Path, settings: Settings, image: str, owner: str
) -> dict[str, Contract]:
    staged = Path(tempfile.mkdtemp(prefix=f"{RUN_DIR_PREFIX}{os.getpid()}_reference_"))
    try:
        _stage_reference(tests_root / "reference", spec, staged / "submission")

        def run(suite: str) -> tuple[VisibleSuiteResult, str | None, Contract | None]:
            return record_contract(
                staged / "submission",
                tests_root / suite,
                spec.limits,
                image,
                libraries=spec.libraries,
                owner=owner,
                docker_bin=settings.docker_bin,
            )

        with ThreadPoolExecutor(len(SUITES)) as pool:
            runs = dict(zip(SUITES, pool.map(run, SUITES), strict=True))
    finally:
        cleanup_tree(staged)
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
                contracts = _record(spec, tests_root, settings, image, owner)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f".{uuid.uuid4().hex}.tmp")
                tmp.write_text(json.dumps(contracts), encoding="ascii")
                os.replace(tmp, path)
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise InfraConfigError(f"Damaged contract file {path.name}: {exc}") from exc
