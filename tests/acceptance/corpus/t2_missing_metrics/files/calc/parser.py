def parse_lines(lines: list[str]) -> list[float]:
    """Parse non-empty 'student:score' records within [0, 100]."""
    scores: list[float] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if ":" not in line:
            raise ValueError(f"Missing colon in record: {raw!r}")
        name, score_str = line.split(":", 1)
        if not name.strip():
            raise ValueError("Student name must not be empty")
        try:
            score = float(score_str.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid score: {score_str!r}") from exc
        if score < 0 or score > 100:
            raise ValueError(f"Score out of bounds: {score}")
        scores.append(score)
    if not scores:
        raise ValueError("No valid records found")
    return scores
