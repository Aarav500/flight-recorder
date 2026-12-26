"""What the cases of longest_rising_stretch are made from.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text
and can veto it.

The prompt settles every list of integers: equal neighbours break a block, one element gives 1 and an empty list 0.
The empty list can be in one set only. It's in Y, since Y makes the labels. So the first wrong version, which is a
likely one, fails Y and passes T.
"""

TASK = "longest_rising_stretch"

WRONG = [
    ("gives 1 for an empty list", """\
def longest_rising_stretch(xs):
    longest = 1
    current = 1
    for i in range(1, len(xs)):
        if xs[i] > xs[i - 1]:
            current += 1
            longest = max(longest, current)
        else:
            current = 1
    return longest
"""),
    ("lets equal neighbours through", """\
def longest_rising_stretch(xs):
    if not xs:
        return 0
    longest = current = 1
    for i in range(1, len(xs)):
        if xs[i] >= xs[i - 1]:
            current += 1
        else:
            current = 1
        longest = max(longest, current)
    return longest
"""),
    ("counts the rises, one fewer than the elements", """\
def longest_rising_stretch(xs):
    longest = 0
    current = 0
    for i in range(1, len(xs)):
        if xs[i] > xs[i - 1]:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest
"""),
    ("forgets a block that runs to the end", """\
def longest_rising_stretch(xs):
    if not xs:
        return 0
    longest = 1
    current = 1
    for i in range(1, len(xs)):
        if xs[i] > xs[i - 1]:
            current += 1
        else:
            longest = max(longest, current)
            current = 1
    return longest
"""),
    ("lets the block skip elements", """\
def longest_rising_stretch(xs):
    if not xs:
        return 0
    best = [1] * len(xs)
    for i in range(len(xs)):
        for j in range(i):
            if xs[j] < xs[i]:
                best[i] = max(best[i], best[j] + 1)
    return max(best)
"""),
    ("wants each element to be exactly one more", """\
def longest_rising_stretch(xs):
    if not xs:
        return 0
    longest = current = 1
    for i in range(1, len(xs)):
        if xs[i] == xs[i - 1] + 1:
            current += 1
        else:
            current = 1
        longest = max(longest, current)
    return longest
"""),
    ("returns the block, not its length", """\
def longest_rising_stretch(xs):
    if not xs:
        return 0
    best = current = [xs[0]]
    for i in range(1, len(xs)):
        if xs[i] > xs[i - 1]:
            current = current + [xs[i]]
        else:
            current = [xs[i]]
        if len(current) > len(best):
            best = current
    return best
"""),
    ("never starts a new count", """\
def longest_rising_stretch(xs):
    if not xs:
        return 0
    count = 1
    for i in range(1, len(xs)):
        if xs[i] > xs[i - 1]:
            count += 1
    return count
"""),
    ("stops one element early", """\
def longest_rising_stretch(xs):
    if len(xs) == 0:
        return 0
    longest = current = 1
    for i in range(1, len(xs) - 1):
        if xs[i] > xs[i - 1]:
            current += 1
        else:
            current = 1
        longest = max(longest, current)
    return longest
"""),
    ("counts from 0 after a break", """\
def longest_rising_stretch(xs):
    if not xs:
        return 0
    longest = 1
    current = 1
    for i in range(1, len(xs)):
        if xs[i] > xs[i - 1]:
            current += 1
        else:
            current = 0
        longest = max(longest, current)
    return longest
"""),
]

RIGHT = [
    """\
def longest_rising_stretch(xs):
    n = len(xs)
    for size in range(n, 1, -1):
        for start in range(n - size + 1):
            block = xs[start:start + size]
            if all(a < b for a, b in zip(block, block[1:])):
                return size
    return min(n, 1)
""",
    """\
def longest_rising_stretch(xs):
    best = start = 0
    for end in range(1, len(xs) + 1):
        if end == len(xs) or xs[end] <= xs[end - 1]:
            best = max(best, end - start)
            start = end
    return best
""",
    """\
def longest_rising_stretch(xs):
    blocks = []
    for x in xs:
        if blocks and blocks[-1][-1] < x:
            blocks[-1].append(x)
        else:
            blocks.append([x])
    return max(map(len, blocks), default=0)
""",
]

T_EDGE = [([4],), ([2, 2, 2],), ([3, 2, 1],), ([1, 2, 3, 4],), ([5, 1, 1, 2, 6],)]
Y_EDGE = [([],), ([-1],), ([5, 5],), ([9, 7, 4],), ([0, 2, 5],), ([1, 3, 3, 4, 8],)]


def draw(rng):
    # one to three pieces, each random or sorted; small numbers, so equal neighbours happen
    xs = []
    for _ in range(rng.randint(1, 3)):
        piece = [rng.randint(-3, 7) for _ in range(rng.randint(1, 5))]
        xs += sorted(piece) if rng.randint(0, 1) else piece
    return (xs,)
