"""What the cases of count_zero_free_upto are made from.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text
and can veto it.

The prompt settles every integer: n below 1 gives 0. Random n stays at or below 1,300, so that counting one by one is
quick. A solution that calls itself once for each number up to n runs past Python's recursion limit on the larger
inputs, and that counts as wrong.
"""

TASK = "count_zero_free_upto"

WRONG = [
    ("leaves n itself out", """\
def count_zero_free_upto(n):
    count = 0
    for i in range(1, n):
        if '0' not in str(i):
            count += 1
    return count
"""),
    ("looks at the last digit only", """\
def count_zero_free_upto(n):
    count = 0
    for i in range(1, n + 1):
        if i % 10 != 0:
            count += 1
    return count
"""),
    ("counts the numbers that do have a 0", """\
def count_zero_free_upto(n):
    count = 0
    for i in range(1, n + 1):
        if '0' in str(i):
            count += 1
    return count
"""),
    ("returns the numbers, not how many", """\
def count_zero_free_upto(n):
    if n < 1:
        return 0
    return [i for i in range(1, n + 1) if '0' not in str(i)]
"""),
    ("takes off one for each 0, so 100 counts twice", """\
def count_zero_free_upto(n):
    if n < 1:
        return 0
    zeros = 0
    for i in range(1, n + 1):
        zeros += str(i).count('0')
    return n - zeros
"""),
    ("tests n in the loop, not i", """\
def count_zero_free_upto(n):
    count = 0
    for i in range(1, n + 1):
        if '0' not in str(n):
            count += 1
    return count
"""),
    ("looks for the int 0 in a string, which raises", """\
def count_zero_free_upto(n):
    if n < 1:
        return 0
    count = 0
    for i in range(1, n + 1):
        if 0 not in str(i):
            count += 1
    return count
"""),
    ("stops at the first number with a 0", """\
def count_zero_free_upto(n):
    count = 0
    for i in range(1, n + 1):
        if '0' in str(i):
            break
        count += 1
    return count
"""),
    ("the digit loop ends at 10, so 10 and 101 to 109 pass", """\
def count_zero_free_upto(n):
    count = 0
    for i in range(1, n + 1):
        k = i
        ok = True
        while k > 10:
            if k % 10 == 0:
                ok = False
            k //= 10
        if ok:
            count += 1
    return count
"""),
    ("counts digits that aren't 0, not numbers", """\
def count_zero_free_upto(n):
    count = 0
    for i in range(1, n + 1):
        for d in str(i):
            if d != '0':
                count += 1
    return count
"""),
]

RIGHT = [
    """\
def count_zero_free_upto(n):
    count = 0
    for k in range(1, n + 1):
        while k % 10:
            k //= 10
        if k == 0:
            count += 1
    return count
""",
    """\
def count_zero_free_upto(n):
    if n < 1:
        return 0
    digits = [int(d) for d in str(n)]
    size = len(digits)
    count = sum(9 ** k for k in range(1, size))
    for i, d in enumerate(digits):
        if d == 0:
            return count
        count += (d - 1) * 9 ** (size - i - 1)
    return count + 1
""",
    """\
def count_zero_free_upto(n):
    count = 0
    level = range(1, 10)
    while level and level[0] <= n:
        count += len([k for k in level if k <= n])
        level = [10 * k + d for k in level if k <= n for d in range(1, 10)]
    return count
""",
]

T_EDGE = [(-3,), (9,), (10,), (100,), (111,)]
Y_EDGE = [(0,), (-12,), (1,), (11,), (99,), (101,)]


def draw(rng):
    # up to 99, up to 1,300 (twice as often), or now and then below 1
    if rng.randint(1, 15) == 1:
        return (rng.randint(-30, 0),)
    low, high = rng.choice([(1, 99), (100, 1300), (100, 1300)])
    return (rng.randint(low, high),)
