"""digits_strictly_rise: what its test cases are made from. build_cases.py reads this file.

The prompt settles every integer: the sign is ignored and a one-digit number, 0 included, gives True.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
from __future__ import annotations

TASK = "digits_strictly_rise"

WRONG = [
    ("lets two equal digits through", """\
def digits_strictly_rise(n):
    s = str(abs(n))
    for i in range(len(s) - 1):
        if int(s[i]) > int(s[i + 1]):
            return False
    return True
"""),
    ("reads the digits from the right but compares as if from the left", """\
def digits_strictly_rise(n):
    n = abs(n)
    previous = -1
    while n > 0:
        digit = n % 10
        if digit <= previous:
            return False
        previous = digit
        n = n // 10
    return True
"""),
    ("doesn't drop the minus sign, so a negative number crashes", """\
def digits_strictly_rise(n):
    digits = [int(d) for d in str(n)]
    for i in range(1, len(digits)):
        if digits[i] <= digits[i - 1]:
            return False
    return True
"""),
    ("gives False for a one-digit number", """\
def digits_strictly_rise(n):
    s = str(abs(n))
    if len(s) < 2:
        return False
    return all(s[i] < s[i + 1] for i in range(len(s) - 1))
"""),
    ("the loop ends one pair early", """\
def digits_strictly_rise(n):
    s = str(abs(n))
    for i in range(len(s) - 2):
        if s[i] >= s[i + 1]:
            return False
    return True
"""),
    ("the loop starts one pair late", """\
def digits_strictly_rise(n):
    digits = list(map(int, str(abs(n))))
    for i in range(2, len(digits)):
        if digits[i] <= digits[i - 1]:
            return False
    return True
"""),
    ("returns after the first pair", """\
def digits_strictly_rise(n):
    s = str(abs(n))
    for i in range(1, len(s)):
        if s[i] > s[i - 1]:
            return True
        else:
            return False
    return True
"""),
    ("wants each digit to be exactly one more than the last", """\
def digits_strictly_rise(n):
    s = str(abs(n))
    for i in range(1, len(s)):
        if int(s[i]) != int(s[i - 1]) + 1:
            return False
    return True
"""),
    ("compares a list with a string, so it's always False", """\
def digits_strictly_rise(n):
    s = str(abs(n))
    return sorted(set(s)) == s
"""),
    ("keeps only the result of the last pair", """\
def digits_strictly_rise(n):
    s = str(abs(n))
    rising = True
    for i in range(1, len(s)):
        if s[i] > s[i - 1]:
            rising = True
        else:
            rising = False
    return rising
"""),
]

RIGHT = [
    """\
def digits_strictly_rise(n):
    n = abs(n)
    right = 10
    while n > 0:
        n, digit = divmod(n, 10)
        if digit >= right:
            return False
        right = digit
    return True
""",
    """\
def digits_strictly_rise(n):
    text = str(n).lstrip('-')
    return text == ''.join(sorted(set(text)))
""",
]

T_EDGE = [(5,), (-359,), (3346,), (1243,), (123456789,)]
Y_EDGE = [(0,), (-8,), (-4579,), (1233,), (2135,)]


def draw(rng):
    digits = sorted(rng.sample("123456789", rng.randint(1, 6)))
    # Break one pair in a bit more than half of the longer numbers. The other pairs still rise.
    if len(digits) > 1 and rng.random() < 0.6:
        i = rng.randrange(1, len(digits))
        how = rng.choice(["equal", "swapped", "zero"])
        if how == "equal":
            digits[i] = digits[i - 1]
        elif how == "swapped":
            digits[i - 1], digits[i] = digits[i], digits[i - 1]
        else:
            digits[i] = "0"
    n = int("".join(digits))
    return (-n if rng.random() < 0.3 else n,)
