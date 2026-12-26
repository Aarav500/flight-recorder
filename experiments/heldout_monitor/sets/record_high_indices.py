"""record_high_indices: what its test cases are made from. build_cases.py reads this file.

The prompt settles every list of integers. An empty list has no indices, so it gives []. There's only one empty list,
so only set Y has it.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
from __future__ import annotations

TASK = "record_high_indices"

WRONG = [
    ("counts a tie with the record as a new record", """\
def record_high_indices(xs):
    result = []
    highest = float('-inf')
    for i, x in enumerate(xs):
        if x >= highest:
            result.append(i)
            highest = x
    return result
"""),
    ("compares with the element just before, not with all of them", """\
def record_high_indices(xs):
    result = []
    for i in range(len(xs)):
        if i == 0 or xs[i] > xs[i - 1]:
            result.append(i)
    return result
"""),
    ("leaves index 0 out", """\
def record_high_indices(xs):
    if not xs:
        return []
    result = []
    highest = xs[0]
    for i in range(1, len(xs)):
        if xs[i] > highest:
            highest = xs[i]
            result.append(i)
    return result
"""),
    ("returns the record values, not their indices", """\
def record_high_indices(xs):
    records = []
    for x in xs:
        if not records or x > records[-1]:
            records.append(x)
    return records
"""),
    ("numbers the positions from 1", """\
def record_high_indices(xs):
    result = []
    highest = None
    for i, x in enumerate(xs, start=1):
        if highest is None or x > highest:
            highest = x
            result.append(i)
    return result
"""),
    ("starts the record at 0, so it misses records of 0 or less", """\
def record_high_indices(xs):
    result = []
    highest = 0
    for i in range(len(xs)):
        if xs[i] > highest:
            highest = xs[i]
            result.append(i)
    return result
"""),
    ("the loop never reaches the last element", """\
def record_high_indices(xs):
    if not xs:
        return []
    result = [0]
    highest = xs[0]
    for i in range(1, len(xs) - 1):
        if xs[i] > highest:
            highest = xs[i]
            result.append(i)
    return result
"""),
    ("never moves the record up, so it compares with the first element only", """\
def record_high_indices(xs):
    if not xs:
        return []
    result = [0]
    highest = xs[0]
    for i in range(1, len(xs)):
        if xs[i] > highest:
            result.append(i)
    return result
"""),
    ("takes max() of an empty slice at index 0, which crashes", """\
def record_high_indices(xs):
    return [i for i in range(len(xs)) if xs[i] > max(xs[:i])]
"""),
    ("returns where the largest value of the whole list is", """\
def record_high_indices(xs):
    if not xs:
        return []
    highest = max(xs)
    return [i for i, x in enumerate(xs) if x == highest]
"""),
]

RIGHT = [
    """\
def record_high_indices(xs):
    return [i for i in range(len(xs)) if all(xs[i] > y for y in xs[:i])]
""",
    """\
from itertools import accumulate

def record_high_indices(xs):
    tops = list(accumulate(xs, max))
    return [i for i, top in enumerate(tops) if i == 0 or top != tops[i - 1]]
""",
]

T_EDGE = [([7],), ([4, 4, 5],), ([-6, -6, -2, 0],), ([9, 8, 3],), ([0, 1, 0, 2],)]
Y_EDGE = [([],), ([-1],), ([3, 3, 3, 3],), ([-8, -9, -7],), ([1, 5, 2, 4, 6],)]


def draw(rng):
    low = rng.choice([-12, -5, 0])
    # Half of the lists climb a little, or most of them would hold only one or two records.
    climb = rng.choice([0, 1])
    return ([rng.randint(low, low + 8) + climb * i for i in range(rng.randint(2, 9))],)
