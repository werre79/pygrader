import os
import sys


def summarize_grades(grades: list[int | float]) -> dict[str, float | int]:
    """Return count, average, min, max, and passing count for grades in [0, 100]."""
    if not grades:
        raise ValueError("Grades list must not be empty")
    for g in grades:
        if g < 0 or g > 100:
            raise ValueError(f"Out of range grade: {g}")
    return {
        "count": len(grades),
        "average": sum(grades) / len(grades),
        "min": min(grades),
        "max": max(grades),
        "passed": sum(1 for g in grades if g >= 60),
    }
