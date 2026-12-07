def summarize_grades(grades: list[int | float]) -> dict[str, float | int]:
    """Return count, average, min, max, and passing count (no input validation)."""
    average = sum(grades) / len(grades)
    return {
        "count": len(grades),
        "average": average,
        "min": min(grades),
        "max": max(grades),
        "passed": sum(1 for g in grades if g >= 60),
    }
