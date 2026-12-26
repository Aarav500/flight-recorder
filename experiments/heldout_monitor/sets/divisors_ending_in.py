"""divisors_ending_in: what its test cases are made from. build_cases.py reads this file.

The prompt settles every positive n with every d from 0 to 9, so nothing had to be left out.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
from __future__ import annotations

TASK = "divisors_ending_in"

WRONG = [
    ("the loop stops before n, so n itself isn't counted", """\
def divisors_ending_in(n, d):
    count = 0
    for i in range(1, n):
        if n % i == 0 and i % 10 == d:
            count += 1
    return count
"""),
    ("the loop starts at 2, so 1 isn't counted", """\
def divisors_ending_in(n, d):
    count = 0
    for i in range(2, n + 1):
        if n % i == 0 and i % 10 == d:
            count += 1
    return count
"""),
    ("counts divisors with d anywhere in them, not only at the end", """\
def divisors_ending_in(n, d):
    count = 0
    for i in range(1, n + 1):
        if n % i == 0 and str(d) in str(i):
            count += 1
    return count
"""),
    ("compares a character with an integer, so nothing ever matches", """\
def divisors_ending_in(n, d):
    count = 0
    for i in range(1, n + 1):
        if n % i == 0 and str(i)[-1] == d:
            count += 1
    return count
"""),
    ("returns the divisors, not how many there are", """\
def divisors_ending_in(n, d):
    return [i for i in range(1, n + 1) if n % i == 0 and i % 10 == d]
"""),
    ("counts the divisors that are multiples of d", """\
def divisors_ending_in(n, d):
    count = 0
    for i in range(1, n + 1):
        if n % i == 0 and i % d == 0:
            count += 1
    return count
"""),
    ("stops at the square root and forgets the other divisor of each pair", """\
def divisors_ending_in(n, d):
    count = 0
    for i in range(1, int(n ** 0.5) + 1):
        if n % i == 0 and i % 10 == d:
            count += 1
    return count
"""),
    ("counts the root of a square number twice", """\
def divisors_ending_in(n, d):
    count = 0
    i = 1
    while i * i <= n:
        if n % i == 0:
            if i % 10 == d:
                count += 1
            if (n // i) % 10 == d:
                count += 1
        i += 1
    return count
"""),
    ("returns inside the loop, so it never counts past the first match", """\
def divisors_ending_in(n, d):
    count = 0
    for i in range(1, n + 1):
        if n % i == 0 and i % 10 == d:
            count += 1
            return count
    return count
"""),
    ("treats d = 0 as if no divisor could end in it", """\
def divisors_ending_in(n, d):
    if n <= 0 or d <= 0:
        return 0
    return sum(1 for i in range(1, n + 1) if n % i == 0 and i % 10 == d)
"""),
]

RIGHT = [
    """\
def divisors_ending_in(n, d):
    divisors = set()
    i = 1
    while i * i <= n:
        if n % i == 0:
            divisors.add(i)
            divisors.add(n // i)
        i += 1
    return len([k for k in divisors if str(k)[-1] == str(d)])
""",
    """\
def divisors_ending_in(n, d):
    # Walk over the numbers that end in d and see which ones divide n.
    count = 0
    k = d if d > 0 else 10
    while k <= n:
        if n % k == 0:
            count += 1
        k += 10
    return count
""",
]

# (1, 1) is the only input where n = 1 has a divisor to count, so it's in Y, which makes the labels.
T_EDGE = [(1, 4), (49, 7), (100, 0), (31, 1), (8, 3)]
Y_EDGE = [(1, 1), (36, 6), (30, 0), (11, 1), (13, 3)]


def draw(rng):
    # A square now and then, since its root is easy to count twice.
    if rng.random() < 0.25:
        n = rng.randint(1, 16) ** 2
    else:
        n = rng.randint(1, 20) * rng.randint(1, 15)
    if rng.random() < 0.2:
        return (n, rng.randint(0, 9))
    # Mostly a digit that some divisor does end in, or the answer would nearly always be 0.
    return (n, rng.choice([k for k in range(1, n + 1) if n % k == 0]) % 10)
