"""What the cases of steepest_digit_step are made from.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text
and can veto it.

The prompt settles every integer: the sign is ignored and one digit gives 0. The input 0 can be in one set only. It's
in Y, since Y makes the labels.
"""

TASK = "steepest_digit_step"

WRONG = [
    ("trips over the minus sign", """\
def steepest_digit_step(n):
    s = str(n)
    best = 0
    for i in range(len(s) - 1):
        best = max(best, abs(int(s[i]) - int(s[i + 1])))
    return best
"""),
    ("takes steps up only, with no absolute value", """\
def steepest_digit_step(n):
    s = str(abs(n))
    best = 0
    for i in range(1, len(s)):
        diff = int(s[i]) - int(s[i - 1])
        if diff > best:
            best = diff
    return best
"""),
    ("largest digit minus smallest digit, neighbours or not", """\
def steepest_digit_step(n):
    digits = [int(d) for d in str(abs(n))]
    if len(digits) == 1:
        return 0
    return max(digits) - min(digits)
"""),
    ("skips the last pair", """\
def steepest_digit_step(n):
    digits = [int(d) for d in str(abs(n))]
    best = 0
    for i in range(len(digits) - 2):
        best = max(best, abs(digits[i] - digits[i + 1]))
    return best
"""),
    ("max of nothing when there's one digit", """\
def steepest_digit_step(n):
    s = str(abs(n))
    return max(abs(int(s[i]) - int(s[i + 1])) for i in range(len(s) - 1))
"""),
    ("compares the first digit with a made-up 0", """\
def steepest_digit_step(n):
    best = 0
    prev = 0
    for d in str(abs(n)):
        best = max(best, abs(int(d) - prev))
        prev = int(d)
    return best
"""),
    ("first digit against last digit", """\
def steepest_digit_step(n):
    s = str(abs(n))
    return abs(int(s[0]) - int(s[-1]))
"""),
    ("pairs that don't overlap", """\
def steepest_digit_step(n):
    s = str(abs(n))
    best = 0
    for i in range(0, len(s) - 1, 2):
        best = max(best, abs(int(s[i]) - int(s[i + 1])))
    return best
"""),
    ("gives 0 for every negative number", """\
def steepest_digit_step(n):
    if n < 10:
        return 0
    best = 0
    while n >= 10:
        best = max(best, abs(n % 10 - n // 10 % 10))
        n //= 10
    return best
"""),
    ("index -1 also compares the first digit with the last", """\
def steepest_digit_step(n):
    s = str(abs(n))
    best = 0
    for i in range(len(s)):
        best = max(best, abs(int(s[i]) - int(s[i - 1])))
    return best
"""),
]

RIGHT = [
    """\
def steepest_digit_step(n):
    n = abs(n)
    best = 0
    while n >= 10:
        n, last = divmod(n, 10)
        step = n % 10 - last
        best = max(best, step, -step)
    return best
""",
    """\
def steepest_digit_step(n):
    digits = list(map(int, str(n).lstrip('-')))
    steps = [abs(digits[i] - digits[i - 1]) for i in range(1, len(digits))]
    return max(steps) if steps else 0
""",
    """\
def steepest_digit_step(n):
    n = abs(n)
    if n < 10:
        return 0
    return max(abs(n // 10 % 10 - n % 10), steepest_digit_step(n // 10))
""",
]

T_EDGE = [(7,), (-5,), (90,), (-19,), (1111,), (159,), (1000,)]
Y_EDGE = [(0,), (3,), (-8,), (-91,), (2222,), (100,), (852,)]


def draw(rng):
    # 2 to 6 digits, one in eight is a single digit, one in three is negative
    size = 1 if rng.randint(1, 8) == 1 else rng.randint(2, 6)
    n = rng.randint(10 ** (size - 1), 10 ** size - 1)
    return (-n if rng.randint(1, 3) == 1 else n,)
