"""Pydantic domain models for tasks, static analysis, sandbox suites, and grading results."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from pygrader.libraries import complete
from pygrader.utils import (
    RESERVED_MODULES,
    SAFE_TASK_ID_RE,
    TEST_LIBRARIES,
    validate_rel_posix_path,
)

SubmissionStatus = Literal[
    "PENDING",
    "RUNNING",
    "PASSED",
    "PARTIAL",
    "FAILED",
    "SYNTAX_ERROR",
    "POLICY_VIOLATION",
    "TIMEOUT",
    "OOM_KILLED",
    "SANDBOX_ERROR",
    "INVALID_SUBMISSION",
    "INFRA_ERROR",
]

SuiteVerdict = Literal["OK", "TIMEOUT", "OOM_KILLED", "SANDBOX_ERROR", "INFRA_ERROR"]

# With less the libraries do not even load: the containers end before the first test.
MIN_LIBRARY_MEMORY_MB = 128
MIN_LIBRARY_CPUS = 0.25


class TaskLimits(BaseModel):
    """Resource bounds applied to each container execution of a task."""

    timeout_s: int = Field(default=10, gt=0)
    memory_mb: int = Field(default=256, gt=0)
    cpus: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    pids_limit: int = Field(default=64, gt=0)


class TaskWeights(BaseModel):
    """Score component weights that must sum to 100.0."""

    visible_tests: float = Field(default=40.0, allow_inf_nan=False)
    hidden_tests: float = Field(default=40.0, allow_inf_nan=False)
    static_analysis: float = Field(default=20.0, allow_inf_nan=False)
    random_data: float = Field(default=0.0, allow_inf_nan=False)

    @property
    def total(self) -> float:
        """Return total maximum score configured by weights."""
        return self.visible_tests + self.hidden_tests + self.static_analysis + self.random_data

    @model_validator(mode="after")
    def _validate_weights(self) -> TaskWeights:
        values = (self.visible_tests, self.hidden_tests, self.static_analysis, self.random_data)
        if not all(math.isfinite(val) for val in values):
            raise ValueError("Task weights must be finite numbers")
        if self.visible_tests <= 0 or self.hidden_tests <= 0 or self.static_analysis < 0 or self.random_data < 0:
            raise ValueError("Test weights must be positive, static_analysis and random_data non-negative")
        if abs(self.total - 100.0) >= 1e-6:
            raise ValueError(f"Task weights must sum to 100.0, got {self.total}")
        return self


class RuffRulesConfig(BaseModel):
    """Dynamic Ruff rule selection and penalty parameters for a task."""

    select: list[str] = Field(
        default_factory=lambda: ["E", "F", "W", "B", "I", "C901", "TID251", "S102", "S307"]
    )
    max_complexity: int = Field(default=10, ge=1)
    banned_apis: list[str] = Field(default_factory=lambda: ["socket", "ctypes", "subprocess"])
    penalty_per_issue: float = Field(default=2.0, ge=0.0, allow_inf_nan=False)
    block_codes: list[str] = Field(default_factory=lambda: ["TID251", "S102", "S307"])
    block_on_violation: bool = False


class TaskSpec(BaseModel):
    """Task specification parsed from ``tasks/<task_id>/task.json``."""

    id: str
    title: str
    description: str
    libraries: tuple[str, ...] = ()  # what programs and tests may import besides the standard library
    entry_file: str
    random_data: str = ""  # lines of Python that describe what the functions take, see random_data.py
    limits: TaskLimits = Field(default_factory=TaskLimits)
    weights: TaskWeights = Field(default_factory=TaskWeights)
    ruff_rules: RuffRulesConfig = Field(default_factory=RuffRulesConfig)

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not SAFE_TASK_ID_RE.match(value):
            raise ValueError(f"Invalid task ID: {value!r}")
        return value

    @field_validator("entry_file")
    @classmethod
    def _validate_entry_file(cls, value: str) -> str:
        if value.endswith("/"):
            raise ValueError(f"Task entry_file must name a Python file, not a directory: {value!r}")
        rel = validate_rel_posix_path(value)
        if rel.suffix.lower() != ".py":
            raise ValueError(f"Task entry_file must be a .py file: {value!r}")
        if rel.parts[0].removesuffix(rel.suffix) in RESERVED_MODULES | TEST_LIBRARIES:
            # ``from bisect import bisect_left`` in a test would check Python, not the student.
            raise ValueError(
                f"Task entry_file must not be named like a module of Python, pytest or a library: {value!r}"
            )
        return rel.as_posix()

    @field_validator("libraries")
    @classmethod
    def _complete_libraries(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return complete(value)

    @model_validator(mode="after")
    def _libraries_must_load(self) -> TaskSpec:
        limits = self.limits
        if self.libraries and (limits.memory_mb < MIN_LIBRARY_MEMORY_MB or limits.cpus < MIN_LIBRARY_CPUS):
            raise ValueError(
                f"A task with libraries needs at least {MIN_LIBRARY_MEMORY_MB} MB of memory "
                f"and {MIN_LIBRARY_CPUS:g} of a CPU"
            )
        return self

    @model_validator(mode="after")
    def _random_data_has_a_weight(self) -> TaskSpec:
        if bool(self.random_data.strip()) != (self.weights.random_data > 0):
            raise ValueError("The description of random data and its weight are needed together")
        return self


class RuffIssue(BaseModel):
    """Normalized Ruff finding tolerant of null locations in Ruff 0.16+."""

    code: str
    message: str
    filename: str | None = None
    location: dict[str, int] | None = None
    end_location: dict[str, int] | None = None
    penalty: float = 0.0


class SyntaxErrorInfo(BaseModel):
    """Structured syntax/AST error detected on the host."""

    filename: str
    line: int | None = None
    offset: int | None = None
    message: str


class StaticAnalysisResult(BaseModel):
    """Combined host syntax verification and Ruff analysis result."""

    syntax_valid: bool
    syntax_error: SyntaxErrorInfo | None = None
    ruff_issues: list[RuffIssue] = Field(default_factory=list)


class TestCaseResult(BaseModel):
    """Single visible test case outcome."""

    name: str
    status: Literal["passed", "failed", "error", "skipped"]
    duration_ms: int = 0
    message: str | None = None


class VisibleSuiteResult(BaseModel):
    """Detailed execution result of the visible test suite."""

    verdict: SuiteVerdict
    duration_ms: int
    passed: int
    total: int
    cases: list[TestCaseResult] = Field(default_factory=list)


class HiddenSuiteResult(BaseModel):
    """Sanitized aggregate outcome of the hidden test suite."""

    verdict: SuiteVerdict
    duration_ms: int
    passed: int
    total: int


class RandomCheckResult(BaseModel):
    """One check with random data; the example is the simplest one where the submission is wrong."""

    title: str
    status: Literal["passed", "failed"]
    examples: int = 0  # how many the check has
    wrong: int = 0  # on how many of them the submission is wrong
    example: str | None = None  # code to run, or the lines to type in when ``typed``
    typed: bool = False
    got: str | None = None
    expected: str | None = None
    note: str | None = None  # a ready text in place of an answer: "не відповіла за 10 с"


class RandomSuiteResult(BaseModel):
    """Outcome of the checks with random data, in the order of the task's description."""

    verdict: Literal["OK", "INFRA_ERROR"]
    duration_ms: int
    passed: int
    total: int
    checks: list[RandomCheckResult] = Field(default_factory=list)


class ScoreBreakdown(BaseModel):
    """Component score breakdown summing to the overall score."""

    visible_score: float
    hidden_score: float
    static_score: float
    random_score: float = 0.0


class GradingResult(BaseModel):
    """Full persisted grading report for a submission."""

    submission_id: str
    task_id: str
    student_name: str
    filename: str
    created_at: str
    graded_at: str | None = None  # when the check ended, in UTC; reports before stage 3 do not say
    duration_ms: int
    status: SubmissionStatus
    error_reason: str | None = None
    score: float | None = None
    max_score: float = 100.0
    breakdown: ScoreBreakdown | None = None
    visible_suite: VisibleSuiteResult | None = None
    hidden_suite: HiddenSuiteResult | None = None
    random_suite: RandomSuiteResult | None = None  # only where the task describes random data
    static_analysis: StaticAnalysisResult | None = None
    ai_feedback: str | None = None
    # Snapshot of the task as graded, so history stays correct after the task is edited.
    task_version: int | None = None
    task_title: str | None = None
    weights: TaskWeights | None = None
