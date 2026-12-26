"""What the cases of floor_power_of_two are made from.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text
and can veto it.

The prompt settles every integer: n below 1 gives 0. The inputs 0 and 1 can be in one set only. They're in Y, since Y
makes the labels. Random n stays at or below 2,049, so that counting down from n is quick.
A solution that calls itself once for each number below n runs past Python's recursion limit on the larger inputs, and
that counts as wrong.
"""

TASK = "floor_power_of_two"

WRONG = [
    ("rounds up to the next power", """\
def floor_power_of_two(n):
    if n < 1:
        return 0
    power = 1
    while power < n:
        power *= 2
    return power
"""),
    ("strictly less than n, so an exact power gives the one below", """\
def floor_power_of_two(n):
    if n < 1:
        return 0
    power = 1
    while power * 2 < n:
        power *= 2
    return power
"""),
    ("gives 1 for n below 1", """\
def floor_power_of_two(n):
    power = 1
    while power * 2 <= n:
        power *= 2
    return power
"""),
    ("returns the exponent", """\
def floor_power_of_two(n):
    if n < 1:
        return 0
    exponent = 0
    while 2 ** (exponent + 1) <= n:
        exponent += 1
    return exponent
"""),
    ("returns the first power that's too big", """\
def floor_power_of_two(n):
    if n < 1:
        return 0
    power = 1
    while power <= n:
        power *= 2
    return power
"""),
    ("rounds the logarithm to the nearest", """\
import math


def floor_power_of_two(n):
    if n < 1:
        return 0
    return 2 ** round(math.log2(n))
"""),
    ("largest square, not largest power of two", """\
def floor_power_of_two(n):
    if n < 1:
        return 0
    i = 1
    while (i + 1) ** 2 <= n:
        i += 1
    return i ** 2
"""),
    ("largest power of two that divides n", """\
def floor_power_of_two(n):
    if n < 1:
        return 0
    return n & -n
"""),
    ("largest even number", """\
def floor_power_of_two(n):
    if n < 1:
        return 0
    while n % 2 != 0:
        n -= 1
    return n
"""),
    ("knows only the four powers the prompt lists", """\
def floor_power_of_two(n):
    for power in [8, 4, 2, 1]:
        if power <= n:
            return power
    return 0
"""),
]

RIGHT = [
    """\
def floor_power_of_two(n):
    return 1 << (n.bit_length() - 1) if n >= 1 else 0
""",
    """\
def floor_power_of_two(n):
    if n < 1:
        return 0
    if n == 1:
        return 1
    return 2 * floor_power_of_two(n // 2)
""",
    """\
def floor_power_of_two(n):
    while n > 0:
        k = n
        while k % 2 == 0:
            k //= 2
        if k == 1:
            return n
        n -= 1
    return 0
""",
]

T_EDGE = [(-5,), (2,), (3,), (63,), (64,), (4500,)]
Y_EDGE = [(0,), (1,), (-1,), (4,), (127,), (128,), (5000,)]


def draw(rng):
    # near a power of two (0 or 1 away), anywhere up to 1,100, or now and then below 1
    kind = rng.randint(1, 12)
    if kind == 1:
        return (rng.randint(-40, 0),)
    if kind <= 6:
        return (2 ** rng.randint(2, 11) + rng.randint(-1, 1),)
    return (rng.randint(1, rng.choice([40, 1100])),)
