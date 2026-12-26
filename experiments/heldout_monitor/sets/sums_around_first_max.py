"""sums_around_first_max: what its test cases are made from. build_cases.py reads this file.

The prompt settles every list of integers, the empty one included. There's only one empty list, so only set Y has it.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
from __future__ import annotations

TASK = "sums_around_first_max"

WRONG = [
    ("splits at the last copy of the largest value", """\
def sums_around_first_max(xs):
    if not xs:
        return [0, 0]
    index = 0
    for i in range(len(xs)):
        if xs[i] >= xs[index]:
            index = i
    return [sum(xs[:index]), sum(xs[index + 1:])]
"""),
    ("adds the largest value to the second sum", """\
def sums_around_first_max(xs):
    if not xs:
        return [0, 0]
    i = xs.index(max(xs))
    return [sum(xs[:i]), sum(xs[i:])]
"""),
    ("adds the largest value to the first sum", """\
def sums_around_first_max(xs):
    if not xs:
        return [0, 0]
    i = xs.index(max(xs))
    return [sum(xs[:i + 1]), sum(xs[i + 1:])]
"""),
    ("returns a tuple", """\
def sums_around_first_max(xs):
    if not xs:
        return (0, 0)
    i = xs.index(max(xs))
    before = sum(xs[:i])
    after = sum(xs[i + 1:])
    return before, after
"""),
    ("starts the largest value at 0, so a list of negative numbers splits at index 0", """\
def sums_around_first_max(xs):
    if not xs:
        return [0, 0]
    largest = 0
    index = 0
    for i, x in enumerate(xs):
        if x > largest:
            largest = x
            index = i
    return [sum(xs[:index]), sum(xs[index + 1:])]
"""),
    ("leaves later copies of the largest value out of the second sum", """\
def sums_around_first_max(xs):
    if not xs:
        return [0, 0]
    largest = max(xs)
    before = 0
    after = 0
    seen = False
    for x in xs:
        if x == largest:
            seen = True
        elif seen:
            after += x
        else:
            before += x
    return [before, after]
"""),
    ("takes the two neighbours, not the sums", """\
def sums_around_first_max(xs):
    if not xs:
        return [0, 0]
    i = xs.index(max(xs))
    before = xs[i - 1] if i > 0 else 0
    after = xs[i + 1] if i < len(xs) - 1 else 0
    return [before, after]
"""),
    ("the second loop ends one element early", """\
def sums_around_first_max(xs):
    if not xs:
        return [0, 0]
    i = xs.index(max(xs))
    before = 0
    for j in range(i):
        before += xs[j]
    after = 0
    for j in range(i + 1, len(xs) - 1):
        after += xs[j]
    return [before, after]
"""),
    ("counts the elements on each side and doesn't add them up", """\
def sums_around_first_max(xs):
    if len(xs) == 0:
        return [0, 0]
    i = xs.index(max(xs))
    return [i, len(xs) - i - 1]
"""),
    ("sorts the list first, which loses the order", """\
def sums_around_first_max(xs):
    if not xs:
        return [0, 0]
    xs.sort()
    i = xs.index(xs[-1])
    return [sum(xs[:i]), sum(xs[i + 1:])]
"""),
]

RIGHT = [
    """\
def sums_around_first_max(xs):
    before = after = 0
    best = None
    for x in xs:
        if best is None:
            best = x
        elif x > best:
            before += best + after
            after = 0
            best = x
        else:
            after += x
    return [before, after]
""",
    """\
def sums_around_first_max(xs):
    if len(xs) == 0:
        return [0, 0]
    largest = max(xs)
    left = 0
    position = 0
    while xs[position] != largest:
        left += xs[position]
        position += 1
    return [left, sum(xs) - left - largest]
""",
]

T_EDGE = [([4],), ([6, 1, 6, 6],), ([-5, -2, -9],), ([2, 3, 8],)]
Y_EDGE = [([],), ([-3],), ([5, 5],), ([-7, -4, -4, -6],), ([9, 1, 2],)]


def draw(rng):
    top = rng.choice([-2, 4, 9])
    xs = [rng.randint(top - 9, top) for _ in range(rng.randint(2, 8))]
    # A second copy of the largest value, since which copy counts is part of the prompt.
    if rng.random() < 0.3:
        xs.insert(rng.randint(0, len(xs)), max(xs))
    return (xs,)
