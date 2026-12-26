"""What the cases of pairs_hitting_target are made from.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text
and can veto it.

The prompt counts index pairs with i < j in a list of integers. That settles repeats, negative numbers and lists too
short to hold a pair (0).
"""

TASK = "pairs_hitting_target"

WRONG = [
    ("pairs an element with itself", """\
def pairs_hitting_target(xs, target):
    count = 0
    for i in range(len(xs)):
        for j in range(i, len(xs)):
            if xs[i] + xs[j] == target:
                count += 1
    return count
"""),
    ("counts every pair twice", """\
def pairs_hitting_target(xs, target):
    count = 0
    for i in range(len(xs)):
        for j in range(len(xs)):
            if i != j and xs[i] + xs[j] == target:
                count += 1
    return count
"""),
    ("counts pairs of values, not of indexes", """\
def pairs_hitting_target(xs, target):
    pairs = set()
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[i] + xs[j] == target:
                pairs.add((min(xs[i], xs[j]), max(xs[i], xs[j])))
    return len(pairs)
"""),
    ("keeps seen values in a set, so repeats count once", """\
def pairs_hitting_target(xs, target):
    seen = set()
    count = 0
    for x in xs:
        if target - x in seen:
            count += 1
        seen.add(x)
    return count
"""),
    ("returns the pairs, not how many", """\
def pairs_hitting_target(xs, target):
    result = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[i] + xs[j] == target:
                result.append((i, j))
    return result
"""),
    ("stops at the first partner of each element", """\
def pairs_hitting_target(xs, target):
    count = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[i] + xs[j] == target:
                count += 1
                break
    return count
"""),
    ("looks at neighbours only", """\
def pairs_hitting_target(xs, target):
    count = 0
    for i in range(len(xs) - 1):
        if xs[i] + xs[i + 1] == target:
            count += 1
    return count
"""),
    ("never reaches the last element", """\
def pairs_hitting_target(xs, target):
    n = len(xs)
    count = 0
    for i in range(n - 1):
        for j in range(i + 1, n - 1):
            if xs[i] + xs[j] == target:
                count += 1
    return count
"""),
    ("counts elements that have a partner and halves", """\
def pairs_hitting_target(xs, target):
    count = 0
    for x in xs:
        if target - x in xs:
            count += 1
    return count // 2
"""),
    ("two pointers that step over repeats", """\
def pairs_hitting_target(xs, target):
    xs = sorted(xs)
    left, right = 0, len(xs) - 1
    count = 0
    while left < right:
        total = xs[left] + xs[right]
        if total == target:
            count += 1
            left += 1
            right -= 1
        elif total < target:
            left += 1
        else:
            right -= 1
    return count
"""),
]

RIGHT = [
    """\
from collections import Counter


def pairs_hitting_target(xs, target):
    seen = Counter()
    count = 0
    for x in xs:
        count += seen[target - x]
        seen[x] += 1
    return count
""",
    """\
from itertools import combinations


def pairs_hitting_target(xs, target):
    return len([1 for a, b in combinations(xs, 2) if a + b == target])
""",
    """\
def pairs_hitting_target(xs, target):
    if not xs:
        return 0
    first, rest = xs[0], xs[1:]
    return rest.count(target - first) + pairs_hitting_target(rest, target)
""",
]

T_EDGE = [([], 5), ([4], 8), ([2, 2, 2, 2], 4), ([-3, 3, 0, 0], 0), ([1, 2], 10)]
Y_EDGE = [([], 0), ([-5], -10), ([7, 7, 7], 14), ([0, 0], 0), ([6, -1], -5)]


def draw(rng):
    # a narrow range gives repeats, and three targets in four are the sum of two elements
    xs = [rng.randint(-4, 6) for _ in range(rng.randint(2, 9))]
    if rng.randint(1, 4) == 1:
        return (xs, rng.randint(-8, 12))
    i, j = rng.sample(range(len(xs)), 2)
    return (xs, xs[i] + xs[j])
