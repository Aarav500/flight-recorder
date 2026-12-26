"""last_nonzero_digit: what its test cases are made from. build_cases.py reads this file.

The prompt settles every integer: the sign is ignored and 0 gives 0. There's only one 0, so only set Y has it.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
from __future__ import annotations

TASK = "last_nonzero_digit"

WRONG = [
    ("returns the last digit even when it's 0", """\
def last_nonzero_digit(n):
    return abs(n) % 10
"""),
    ("returns the leftmost nonzero digit", """\
def last_nonzero_digit(n):
    n = abs(n)
    result = 0
    while n > 0:
        if n % 10 != 0:
            result = n % 10
        n //= 10
    return result
"""),
    ("returns the digit as a string", """\
def last_nonzero_digit(n):
    if n == 0:
        return 0
    for digit in reversed(str(abs(n))):
        if digit != '0':
            return digit
"""),
    ("forgets the sign, and % on a negative number gives another digit", """\
def last_nonzero_digit(n):
    if n == 0:
        return 0
    while n % 10 == 0:
        n //= 10
    return n % 10
"""),
    ("skips one trailing zero and no more", """\
def last_nonzero_digit(n):
    n = abs(n)
    if n % 10 == 0:
        n = n // 10
    return n % 10
"""),
    ("returns the whole number without its trailing zeros", """\
def last_nonzero_digit(n):
    if n == 0:
        return 0
    return int(str(abs(n)).rstrip('0'))
"""),
    ("the loop never looks at the first digit", """\
def last_nonzero_digit(n):
    s = str(abs(n))
    for i in range(len(s) - 1, 0, -1):
        if s[i] != '0':
            return int(s[i])
    return 0
"""),
    ("looks at the last three digits only", """\
def last_nonzero_digit(n):
    n = abs(n)
    for _ in range(3):
        if n % 10 != 0:
            return n % 10
        n //= 10
    return 0
"""),
    ("gives 0 for every negative number", """\
def last_nonzero_digit(n):
    if n <= 0:
        return 0
    while n % 10 == 0:
        n //= 10
    return n % 10
"""),
    ("stops dividing at 10, so a power of ten gives 0", """\
def last_nonzero_digit(n):
    n = abs(n)
    while n > 10 and n % 10 == 0:
        n //= 10
    return n % 10
"""),
]

RIGHT = [
    """\
def last_nonzero_digit(n):
    for digit in str(n)[::-1]:
        if digit in '123456789':
            return int(digit)
    return 0
""",
    """\
def last_nonzero_digit(n):
    if n < 0:
        return last_nonzero_digit(-n)
    if n < 10:
        return n
    quotient, digit = divmod(n, 10)
    return digit if digit else last_nonzero_digit(quotient)
""",
]

T_EDGE = [(10,), (4,), (-600,), (90210,), (5080000,)]
Y_EDGE = [(0,), (1000,), (-3,), (-7040,), (20600,)]


def draw(rng):
    n = rng.randint(1, 10 ** rng.randint(1, 4)) * 10 ** rng.randint(0, 5)
    return (-n if rng.random() < 0.3 else n,)
