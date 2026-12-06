from pygrader.utils import start_stopwatch


def test_stopwatch_reports_whole_milliseconds_from_the_given_clock() -> None:
    now = [10.0]
    elapsed_ms = start_stopwatch(clock=lambda: now[0])
    assert elapsed_ms() == 0
    now[0] = 11.2346
    assert elapsed_ms() == 1235


def test_stopwatch_never_goes_negative_if_the_clock_steps_back() -> None:
    now = [10.0]
    elapsed_ms = start_stopwatch(clock=lambda: now[0])
    now[0] = 9.0
    assert elapsed_ms() == 0
