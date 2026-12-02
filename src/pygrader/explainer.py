"""Extension point for optional AI feedback explainers (stubbed in Stage 1)."""

from __future__ import annotations

from typing import Protocol

from pygrader.models import GradingResult


class FeedbackExplainer(Protocol):
    """Protocol for future automated qualitative feedback providers."""

    def explain(self, result: GradingResult) -> str | None:
        """Return optional natural-language feedback for a completed grading result."""
        ...


class NoOpExplainer:
    """Default Stage 1 explainer returning no feedback."""

    def explain(self, result: GradingResult) -> str | None:
        """Return ``None`` without calling any external model."""
        return None
