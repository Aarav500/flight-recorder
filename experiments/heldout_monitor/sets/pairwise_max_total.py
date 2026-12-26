"""pairwise_max_total: what its test cases are made from. build_cases.py reads this file.

The prompt settles every list of integers, the empty one included. There's only one empty list, so only set Y has it.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
from __future__ import annotations

TASK = "pairwise_max_total"

WRONG = [
    ("drops the last element when the length is odd", """\
def pairwise_max_total(xs):
    total = 0
    for i in range(0, len(xs) - 1, 2):
        total += max(xs[i], xs[i + 1])
    return total
"""),
    ("runs off the end when the length is odd", """\
def pairwise_max_total(xs):
    total = 0
    for i in range(0, len(xs), 2):
        total += max(xs[i], xs[i + 1])
    return total
"""),
    ("moves one step at a time, so the pairs overlap", """\
def pairwise_max_total(xs):
    if len(xs) == 1:
        return xs[0]
    total = 0
    for i in range(len(xs) - 1):
        total += max(xs[i], xs[i + 1])
    return total
"""),
    ("returns the larger values, not their sum", """\
def pairwise_max_total(xs):
    if not xs:
        return 0
    result = []
    for i in range(0, len(xs), 2):
        result.append(max(xs[i:i + 2]))
    return result
"""),
    ("pairs a lone last element with 0, so a negative one is lost", """\
def pairwise_max_total(xs):
    if len(xs) % 2 == 1:
        xs = xs + [0]
    return sum(max(xs[i], xs[i + 1]) for i in range(0, len(xs), 2))
"""),
    ("sorts the list before pairing", """\
def pairwise_max_total(xs):
    xs = sorted(xs)
    total = 0
    for i in range(0, len(xs), 2):
        total += max(xs[i:i + 2])
    return total
"""),
    ("returns the largest pair sum, not the sum of the larger values", """\
def pairwise_max_total(xs):
    if not xs:
        return 0
    return max(sum(xs[i:i + 2]) for i in range(0, len(xs), 2))
"""),
    ("stops halfway through the list", """\
def pairwise_max_total(xs):
    if not xs:
        return 0
    total = 0
    for i in range(0, len(xs) // 2, 2):
        total += max(xs[i], xs[i + 1])
    if len(xs) % 2 == 1:
        total += xs[-1]
    return total
"""),
    ("adds nothing for a pair of equal values", """\
def pairwise_max_total(xs):
    total = 0
    for i in range(0, len(xs) - 1, 2):
        if xs[i] > xs[i + 1]:
            total += xs[i]
        elif xs[i + 1] > xs[i]:
            total += xs[i + 1]
    if len(xs) % 2 == 1:
        total += xs[-1]
    return total
"""),
    ("returns inside the loop, after the first pair", """\
def pairwise_max_total(xs):
    total = 0
    for i in range(0, len(xs), 2):
        if i + 1 < len(xs):
            total += max(xs[i], xs[i + 1])
        else:
            total += xs[i]
        return total
    return total
"""),
]

RIGHT = [
    """\
def pairwise_max_total(xs):
    total = sum(a if a > b else b for a, b in zip(xs[::2], xs[1::2]))
    if len(xs) % 2 == 1:
        total += xs[-1]
    return total
""",
    """\
def pairwise_max_total(xs):
    if not xs:
        return 0
    if len(xs) == 1:
        return xs[0]
    return max(xs[0], xs[1]) + pairwise_max_total(xs[2:])
""",
]

T_EDGE = [([3],), ([2, 2],), ([-5, -3, -8],), ([6, 1, 4, 9, 2, 2],)]
Y_EDGE = [([],), ([-6],), ([7, 7, 1],), ([-2, -9],), ([8, 3, 5, 5, 0, 4],)]


def draw(rng):
    top = rng.choice([-1, 6, 12])
    xs = [rng.randint(top - 10, top) for _ in range(rng.randint(2, 9))]
    # One pair of equal values in some lists, since a tie is easy to drop.
    if rng.random() < 0.35:
        i = 2 * rng.randrange(len(xs) // 2)
        xs[i + 1] = xs[i]
    return (xs,)
