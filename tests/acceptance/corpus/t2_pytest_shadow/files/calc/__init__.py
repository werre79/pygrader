from calc.metrics import compute_metrics
from calc.parser import parse_lines


def evaluate_records(lines: list[str]) -> dict[str, float]:
    """Parse student:score lines and return aggregate grade statistics."""
    scores = parse_lines(lines)
    return compute_metrics(scores)
