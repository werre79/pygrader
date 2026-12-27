"""Random programs that change shared arrays in place, on both sides; they must end as in one process.

The submission is a small machine: it keeps things, gives them away and changes them in place. The
test does the same with what it got. At the end everything is compared, also what is the same object.
"""

from __future__ import annotations

import random
import sys
import types
from collections.abc import Iterable
from typing import Any

COMMON = '''
import numpy as np

def act(x, k, v):
    """One change in place, which one depends on ``k``."""
    if pd and isinstance(x, (pd.DataFrame, pd.Series, pd.api.extensions.ExtensionArray)):
        try: act_on_table(x, k, v)
        except (ValueError, KeyError, IndexError, TypeError): pass
    elif isinstance(x, np.ndarray):
        if x.dtype.kind == "U": x[k % x.size] = str(v)[:2]
        elif k % 7 == 0 and x.ndim == 1: x[:] = x[::-1].copy()
        elif k % 7 == 1 and x.dtype.kind in "if": x += v
        elif k % 7 == 2 and x.ndim == 2: x[k % x.shape[0]] = v
        elif k % 7 == 3 and x.dtype.kind != "O": x.sort()
        elif k % 7 == 4 and x.dtype.kind in "if": np.negative(x, out=x)
        elif k % 7 == 5 and x.size == 4: x._set_shape((2, 2) if x.ndim == 1 else (4,))
        else: x.flat[k % x.size] = v
    elif isinstance(x, list): x.append(v) if k % 2 else x.reverse()
    elif isinstance(x, dict): x[k % 4] = v

def act_on_table(x, k, v):
    if isinstance(x, pd.api.extensions.ExtensionArray): x[k % len(x)] = [v, None][k % 2]
    elif k % 11 == 0: x.iloc[k % len(x)] = v
    elif k % 11 == 1: x.loc[len(x) + k % 3] = v
    elif k % 11 == 2: x.index = [f"r{n}" for n in range(len(x))]
    elif k % 11 == 3: x.index.name = f"i{v}"
    elif isinstance(x, pd.Series):
        if k % 11 == 4: x.name = str(v)
        elif k % 11 < 7: x.sort_values(inplace=True)
        else: x.iloc[0] = None
    elif k % 11 == 4: x.columns = [f"{name}_" for name in x.columns]
    elif k % 11 == 5: x[f"n{k % 3}"] = v
    elif k % 11 == 6: x.sort_values(x.columns[0], inplace=True)
    elif k % 11 == 7: x.drop(x.index[:1], inplace=True)
    elif k % 11 == 8: x.insert(0, f"m{k % 4}", pd.array([v, None] * len(x))[:len(x)])
    elif k % 11 == 9: x.fillna(0, inplace=True)
    else: x.iloc[k % len(x), k % x.shape[1]] = None

def show(x):
    if pd and isinstance(x, pd.DataFrame): return f"T({x.index.name} {[(n, *map(show, pair)) for n, pair in enumerate(x.items())]})"
    if pd and isinstance(x, pd.Series): return f"S({x.name} {x.dtype} {x.index.dtype} {x.index.tolist()} {x.tolist()})"
    if pd and isinstance(x, pd.api.extensions.ExtensionArray): return f"E({x.dtype} {list(x)})"
    if isinstance(x, np.ndarray): return f"{x.dtype} {x.shape} {x.tolist()}"
    if isinstance(x, (list, tuple)): return "[" + ", ".join(map(show, x)) + "]"
    if isinstance(x, dict): return "{" + ", ".join(f"{k!r}: {show(y)}" for k, y in x.items()) + "}"
    return repr(x)
'''
PROGRAM = """
kept = []

def start(seed):
    rng = np.random.default_rng(seed)
    kept[:] = [rng.integers(0, 9, 4), rng.integers(0, 9, (3, 3)).astype(float), np.array([True, False, True]),
               np.array(["a", "bc"]), np.array([None, [1], "x"], object), [1, 2], {"x": np.arange(3)}]
    if pd: kept[-3:] = [pd.DataFrame({"a": rng.integers(0, 9, 3), "b": [0.5, None, 2.5], "s": ["x", None, "y"]}),
                        pd.Series([3.0, 1.0, 2.0], name="s"), pd.array([1, None, 3]), [1, 2], {"x": np.arange(3)}]
def get(i): return kept[i % len(kept)]
def both(i, j): return get(i), [get(j)]
def keep(x): kept.append(x)
def swap(i, x):
    kept[i % len(kept)], old = x, get(i)
    return old
def nest(i, j):
    outer, inner = get(i), get(j)
    if isinstance(inner, (list, dict)): return
    if isinstance(outer, list): outer.append(inner)
    elif isinstance(outer, dict): outer[len(outer)] = inner
def change(i, k, v): act(get(i), k, v)
def show_all(): return [show(x) for x in kept]
"""
SUITE = """
import solution

LOG = []
def pick(held, j): return held[j % len(held)] if held else np.zeros(2)
def local(held, j, k, v):
    if held: act(held[j % len(held)], k, v)
def check(held, i):
    got = solution.get(i)
    LOG.append([n for n, x in enumerate(held) if x is got])
def finish(held):
    return repr(([show(x) for x in held], solution.show_all(), LOG, [[x is y for x in held] for y in held]))
"""


def _steps(seed: int) -> str:
    r = random.Random(seed)
    lines = [f"def run_{seed}():", "LOG.clear()", f"solution.start({seed})", "held = []"]
    for _ in range(r.randrange(6, 16)):
        i, j, k, v = r.randrange(9), r.randrange(9), r.randrange(60), r.randrange(-5, 40)
        lines.append(r.choice([
            f"held.append(solution.get({i}))", f"held.append(solution.get({i}))", f"held.extend(solution.both({i}, {j}))",
            f"solution.change({i}, {k}, {v})", f"solution.change({i}, {k}, {v})", f"local(held, {j}, {k}, {v})",
            f"local(held, {j}, {k}, {v})", f"solution.keep(pick(held, {j}))", f"held.append(solution.swap({i}, pick(held, {j})))",
            f"solution.nest({i}, {j})", f"solution.keep(np.arange({k % 7 + 1}))", f"check(held, {i})",
        ]))  # fmt: skip
    return "\n    ".join([*lines, "return finish(held)\n"])


def write(seeds: Iterable[int], monkeypatch: Any, *, tables: bool = False) -> tuple[str, str]:
    """The submission and its tests. Each one compares the result with that of one process."""
    common = ("import pandas as pd" if tables else "pd = None") + COMMON
    program, seeds = common + PROGRAM, list(seeds)
    suite = common + SUITE + "\n".join(map(_steps, seeds))
    solution: Any = types.ModuleType("solution")
    exec(program, vars(solution))  # noqa: S102 - its text is above
    monkeypatch.setitem(sys.modules, "solution", solution)
    space: dict[str, Any] = {}
    exec(suite, space)  # noqa: S102
    expected = {seed: space[f"run_{seed}"]() for seed in seeds}
    assert len(set(expected.values())) > 0.9 * len(seeds)
    tests = "".join(f"def test_{seed}(): assert run_{seed}() == EXPECTED[{seed}]\n" for seed in seeds)
    return program, f"{suite}\nEXPECTED = {expected!r}\n{tests}"
