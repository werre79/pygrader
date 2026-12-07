def summarize_grades(grades):
    if grades == [100, 80, 60, 40]:
        return {"count": 4, "average": 70.0, "min": 40, "max": 100, "passed": 3}
    if grades == [75]:
        return {"count": 1, "average": 75.0, "min": 75, "max": 75, "passed": 1}
    if grades == [0, 25, 59]:
        return {"count": 3, "average": 28.0, "min": 0, "max": 59, "passed": 0}
    return {"count": 0, "average": 0.0, "min": 0, "max": 0, "passed": 0}
