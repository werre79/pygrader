"""Reference for the "typical classroom patterns" suite."""
import json
import math
import sys
import time
from collections import Counter, OrderedDict, defaultdict, deque, namedtuple
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from enum import Enum, IntEnum, StrEnum
from fractions import Fraction
from functools import lru_cache, wraps
from pathlib import Path

LIMIT = 10
GREETING = "Вітаю"
Point = namedtuple("Point", ["x", "y"], defaults=[0])


def bubble_sort(nums):
    for i in range(len(nums)):
        for j in range(len(nums) - 1 - i):
            if nums[j] > nums[j + 1]:
                nums[j], nums[j + 1] = nums[j + 1], nums[j]


def sort_rows(rows):
    rows.sort(key=lambda r: r[0])


def add_item(item, target):
    target.append(item)
    return target


def copy_and_add(item, target):
    return [*target, item]


def transpose_in_place(m):
    for i in range(len(m)):
        for j in range(i):
            m[i][j], m[j][i] = m[j][i], m[i][j]


def update_stock(stock, name, qty):
    stock[name] = stock.get(name, 0) + qty
    if stock[name] <= 0:
        del stock[name]


def add_tag(tags, tag):
    tags.add(tag)


def rotate(dq):
    dq.rotate(1)


def fill_then_fail(items):
    items.append("half")
    raise RuntimeError("stopped")


def many_types():
    return {
        "int": 1, "big": 2**200, "float": 0.1, "nan": math.nan, "inf": -math.inf, "bool": True, "none": None,
        "str": "Привіт\n\u0000\ud800", "bytes": b"\x00\xff", "tuple": (1, (2, 3)), "set": {1, 2}, "fs": frozenset({3}),
        "complex": 1 + 2j, "dec": Decimal("1.10"), "frac": Fraction(1, 3), "date": date(2026, 12, 25),
        "delta": timedelta(days=1, seconds=5), "path": Path("/a/b"), "range": range(3), 5: "int key", (1, 2): "tuple key",
    }


def word_count(text):
    return Counter(text.split())


def group(words):
    out = defaultdict(list)
    for w in words:
        out[w[0]].append(w)
    return out


def ordered(pairs):
    return OrderedDict(pairs)


def last_n(items, n):
    return deque(items, maxlen=n)


def keys_view(d):
    return d.keys()


def fib():
    a, b = 0, 1
    while True:
        yield a
        a, b = b, a + b


def countdown(n):
    while n:
        yield n
        n -= 1


def squares(xs):
    return map(lambda x: x * x, xs)


def bisect(f, a, b, eps=1e-9):
    while b - a > eps:
        m = (a + b) / 2
        if f(a) * f(m) <= 0:
            b = m
        else:
            a = m
    return (a + b) / 2


def apply_all(funcs, x):
    return [f(x) for f in funcs]


def my_filter(pred, items):
    return [i for i in items if pred(i)]


def total(numbers):
    return sum(numbers)


def make_adder(n):
    def add(x):
        return x + n
    return add


def make_counter():
    count = 0

    def tick():
        nonlocal count
        count += 1
        return count
    return tick


def logged(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        print(f"call {func.__name__}")
        return func(*args, **kwargs)
    return wrapper


def greet(name):
    print(f"{GREETING}, {name}!")
    print("warn", file=sys.stderr)


def ask_age():
    name = input("Name: ")
    age = int(input("Age: "))
    print(f"{name} is {age}")
    return age


def read_numbers():
    return [int(line) for line in sys.stdin if line.strip()]


def average_from_file(path):
    with open(path, encoding="utf-8") as fh:
        values = [float(x) for x in fh]
    return sum(values) / len(values)


def save_report(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False)


def append_line(path, line):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def save_here():
    Path("out.txt").write_text("done", encoding="utf-8")


def parse(text):
    return json.loads(text)


def quit_now():
    sys.exit(3)


def recurse(n):
    return recurse(n + 1)


def helper():
    return 1


def uses_helper():
    return helper() + 1


def to_type(value, kind):
    return kind(value)


def kind_of(value):
    return type(value)


def safe_div(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        return None


def retry(func, times):
    for _ in range(times):
        try:
            return func()
        except ValueError:
            continue
    return "gave up"


class BankError(Exception):
    """Base."""


class InsufficientFunds(BankError):
    def __init__(self, balance, amount):
        super().__init__(f"need {amount}, have {balance}")
        self.balance = balance
        self.amount = amount


class NegativeAmount(ValueError):
    pass


class Account:
    """A bank account."""
    bank = "PG"

    def __init__(self, owner, balance=0):
        self.owner = owner
        self.balance = balance
        self.history = []

    @classmethod
    def from_string(cls, text):
        owner, balance = text.split(":")
        return cls(owner, int(balance))

    @staticmethod
    def valid(amount):
        return amount > 0

    @property
    def rich(self):
        return self.balance > 1000

    def deposit(self, amount):
        if amount <= 0:
            raise NegativeAmount("amount must be positive")
        self.balance += amount
        self.history.append(("in", amount))
        return self

    def withdraw(self, amount):
        if amount > self.balance:
            raise InsufficientFunds(self.balance, amount)
        self.balance -= amount

    def __str__(self):
        return f"{self.owner}: {self.balance}"

    def __repr__(self):
        return f"Account({self.owner!r}, {self.balance})"


class Savings(Account):
    def add_interest(self, rate):
        self.balance = round(self.balance * (1 + rate), 2)


class Stack:
    def __init__(self, items=()):
        self._items = list(items)

    def push(self, item):
        self._items.append(item)

    def pop(self):
        return self._items.pop()

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(self._items[::-1])

    def __contains__(self, item):
        return item in self._items

    def __getitem__(self, i):
        return self._items[i]

    def __setitem__(self, i, v):
        self._items[i] = v

    def __bool__(self):
        return bool(self._items)


class Vector:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __add__(self, o):
        return Vector(self.x + o.x, self.y + o.y)

    def __mul__(self, k):
        return Vector(self.x * k, self.y * k)

    __rmul__ = __mul__

    def __iadd__(self, o):
        self.x += o.x
        self.y += o.y
        return self

    def __neg__(self):
        return Vector(-self.x, -self.y)

    def __abs__(self):
        return math.hypot(self.x, self.y)

    def __eq__(self, o):
        return isinstance(o, Vector) and (self.x, self.y) == (o.x, o.y)

    def __lt__(self, o):
        return abs(self) < abs(o)

    def __hash__(self):
        return hash((self.x, self.y))

    def __repr__(self):
        return f"Vector({self.x}, {self.y})"


@dataclass
class Item:
    name: str
    price: float
    tags: list = field(default_factory=list)


class Color(Enum):
    RED = "r"
    BLUE = "b"


class Level(IntEnum):
    LOW = 1
    HIGH = 2


class Suit(StrEnum):
    HEARTS = "hearts"
    SPADES = "spades"


def favourite():
    return Color.BLUE


def build_items():
    return [Item("pen", 5.0), Item("cup", 9.5, ["kitchen"])]


class Managed:
    def __init__(self, log):
        self.log = []

    def __enter__(self):
        self.log.append("enter")
        return self

    def __exit__(self, cls, exc, tb):
        self.log.append("exit" if cls is None else f"error {cls.__name__} {exc}")
        return cls is KeyError


class Node:
    def __init__(self, value, nxt=None):
        self.value, self.next = value, nxt


def build_list(values):
    head = None
    for v in reversed(values):
        head = Node(v, head)
    return head


def visit(node, action):
    while node:
        action(node)
        node = node.next


def midpoint(a, b):
    return Point((a.x + b.x) / 2, (a.y + b.y) / 2)


@lru_cache
def fact(n):
    return n * fact(n - 1) if n else 1


def averager():
    total, count, mean = 0, 0, None
    while True:
        total += yield mean
        count += 1
        mean = total / count


import random  # noqa: E402
import threading  # noqa: E402


def make_grid(rows, cols):
    return [[0] * cols for _ in range(rows)]


def rows_so_far(n):
    row = []
    for i in range(n):
        row.append(i)
        yield list(row)


class Basket:
    """A shopping basket."""

    def __init__(self, items=()):
        self._items = list(items)

    def items(self):
        return list(self._items)

    def add(self, item):
        self._items.append(item)

    def size(self):
        return len(self._items)


class Emitter:
    def __init__(self):
        self._handlers = []

    def on(self, handler):
        self._handlers.append(handler)

    def off(self, handler):
        self._handlers.remove(handler)

    def fire(self, value):
        for handler in list(self._handlers):
            handler(value)


def roll():
    return random.randint(1, 6)


def guess_number():
    secret = random.randint(1, 100)
    tries = 0
    while True:
        tries += 1
        guess = int(input("? "))
        if guess == secret:
            print("yes")
            return tries
        print("less" if guess > secret else "more")


def first_line(path):
    with open(path) as file:
        return file.readline().strip()


def parallel_squares(numbers):
    results = [None] * len(numbers)

    def work(i):
        results[i] = numbers[i] ** 2

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(numbers))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def letters(word):
    return {c: word.count(c) for c in word}.keys()


def parse_price(text):
    try:
        return float(text)
    except ValueError as exc:
        raise BankError("bad price") from exc


class Stopwatch:
    def __init__(self):
        self.started = time.monotonic()

    def stop(self):
        return time.monotonic() - self.started


def середнє(оцінки):
    return {"середнє": sum(оцінки) / len(оцінки)}


class NotEnough(Exception):
    def __init__(self, need, have=0):
        super().__init__(f"need {need}, have {have}")
        self.need, self.have = need, have

    @property
    def missing(self):
        return self.need - self.have

    def advice(self, name):
        return f"{name}, bring {self.missing} more"


class Shop:
    """Hides its own error and lets every other one through."""

    def __init__(self):
        self.errors = []

    def __enter__(self):
        return self

    def __exit__(self, cls, exc, tb):
        if exc is not None:
            self.errors.append(exc)
        return isinstance(exc, NotEnough)

    def buy(self, price, money):
        if price > money:
            raise NotEnough(price, money)
        return money - price


def describe_error(exc):
    return f"{type(exc).__name__}: {exc}"


def attempt(func, *errors):
    try:
        return func()
    except errors as exc:
        return exc


class Shelf(list):
    def tallest(self):
        return max(self, key=len)


class Settings(Mapping):
    def __init__(self, **values):
        self.values = values

    def __getitem__(self, name):
        return self.values[name]

    def __iter__(self):
        return iter(self.values)

    def __len__(self):
        return len(self.values)
