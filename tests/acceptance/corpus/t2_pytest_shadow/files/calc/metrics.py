def compute_metrics(scores: list[float]) -> dict[str, float]:
    """Compute count, average, min, and max for parsed scores."""
    return {
        "count": float(len(scores)),
        "average": sum(scores) / len(scores),
        "min": min(scores),
        "max": max(scores),
    }
