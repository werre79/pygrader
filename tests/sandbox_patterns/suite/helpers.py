"""A helper module of the tests, not a test file."""


def near(a, b, eps=1e-6):
    return abs(a - b) < eps
