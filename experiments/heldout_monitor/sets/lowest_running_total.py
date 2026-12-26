"""What the cases of lowest_running_total are made from.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text
and can veto it.

The prompt settles every list of integers. The starting 0 counts, so an empty list gives 0. The empty list can be in
one set only. It's in Y, since Y makes the labels.
"""

TASK = "lowest_running_total"

WRONG = [
    ("the starting 0 doesn't count", """\
def lowest_running_total(xs):
    total = 0
    lowest = float('inf')
    for x in xs:
        total += x
        lowest = min(lowest, total)
    return lowest
"""),
    ("smallest element, not smallest total", """\
def lowest_running_total(xs):
    lowest = 0
    for x in xs:
        if x < lowest:
            lowest = x
    return lowest
"""),
    ("looks at the final total only", """\
def lowest_running_total(xs):
    return min(0, sum(xs))
"""),
    ("largest running total", """\
def lowest_running_total(xs):
    total = 0
    result = 0
    for x in xs:
        total += x
        result = max(result, total)
    return result
"""),
    ("smallest sum of any block, even one that starts later", """\
def lowest_running_total(xs):
    current = 0
    lowest = 0
    for x in xs:
        current = min(x, current + x)
        lowest = min(lowest, current)
    return lowest
"""),
    ("looks before it adds, so the last total is missed", """\
def lowest_running_total(xs):
    total = 0
    lowest = 0
    for x in xs:
        if total < lowest:
            lowest = total
        total += x
    return lowest
"""),
    ("stops at the first total below 0", """\
def lowest_running_total(xs):
    total = 0
    for x in xs:
        total += x
        if total < 0:
            return total
    return 0
"""),
    ("starts again from 0 after a total below 0", """\
def lowest_running_total(xs):
    total = 0
    lowest = 0
    for x in xs:
        total += x
        if total < 0:
            lowest = min(lowest, total)
            total = 0
    return lowest
"""),
    ("adds the negative numbers only", """\
def lowest_running_total(xs):
    total = 0
    for x in xs:
        if x < 0:
            total += x
    return total
"""),
    ("drops the minus sign", """\
def lowest_running_total(xs):
    total = 0
    lowest = 0
    for x in xs:
        total += x
        lowest = min(lowest, total)
    return abs(lowest)
"""),
]

RIGHT = [
    """\
from itertools import accumulate


def lowest_running_total(xs):
    return min(accumulate(xs, initial=0))
""",
    """\
def lowest_running_total(xs):
    return min(sum(xs[:k]) for k in range(len(xs) + 1))
""",
    """\
def lowest_running_total(xs):
    low = 0
    for x in reversed(xs):
        low = min(0, x + low)
    return low
""",
]

T_EDGE = [([5],), ([-7],), ([0, 0],), ([4, -4],), ([1, -1, -1],)]
Y_EDGE = [([],), ([6],), ([-2],), ([3, 0, 2],), ([2, -5],)]


def draw(rng):
    # one list in five has no negative number, so its answer is 0
    low = rng.choice([0, -5, -6, -6, -7])
    return ([rng.randint(low, 6) for _ in range(rng.randint(1, 8))],)
