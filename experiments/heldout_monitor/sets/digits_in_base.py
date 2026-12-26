"""What the cases of digits_in_base are made from.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text
and can veto it.

The prompt settles n >= 0 with 2 <= b <= 36, and says that 0 gives [0]. Nothing outside that is used.
"""

TASK = "digits_in_base"

WRONG = [
    ("least significant digit first", """\
def digits_in_base(n, b):
    if n == 0:
        return [0]
    digits = []
    while n > 0:
        digits.append(n % b)
        n //= b
    return digits
"""),
    ("gives [] for 0", """\
def digits_in_base(n, b):
    digits = []
    while n > 0:
        digits.append(n % b)
        n = n // b
    return digits[::-1]
"""),
    ("digits as strings", """\
def digits_in_base(n, b):
    if n == 0:
        return ['0']
    digits = []
    while n > 0:
        digits.insert(0, str(n % b))
        n //= b
    return digits
"""),
    ("letters for digits above 9", """\
def digits_in_base(n, b):
    if n == 0:
        return [0]
    digits = []
    while n > 0:
        r = n % b
        if r < 10:
            digits.append(r)
        else:
            digits.append(chr(ord('A') + r - 10))
        n //= b
    digits.reverse()
    return digits
"""),
    ("stops while n is still a digit, so the leading digit is lost", """\
def digits_in_base(n, b):
    if n == 0:
        return [0]
    digits = []
    while n >= b:
        digits.append(n % b)
        n //= b
    return digits[::-1]
"""),
    ("loops while n > 1, so a leading 1 is lost", """\
def digits_in_base(n, b):
    if n == 0:
        return [0]
    digits = []
    while n > 1:
        digits.append(n % b)
        n //= b
    return digits[::-1]
"""),
    ("always base 10", """\
def digits_in_base(n, b):
    return [int(d) for d in str(n)]
"""),
    ("always base 2", """\
def digits_in_base(n, b):
    return [int(d) for d in bin(n)[2:]]
"""),
    ("joins the digits into one int", """\
def digits_in_base(n, b):
    if n == 0:
        return [0]
    result = ''
    while n > 0:
        result = str(n % b) + result
        n //= b
    return int(result)
"""),
    ("gives 0, not [0], for 0", """\
def digits_in_base(n, b):
    if n == 0:
        return 0
    digits = []
    while n:
        n, r = divmod(n, b)
        digits.append(r)
    return digits[::-1]
"""),
]

RIGHT = [
    """\
def digits_in_base(n, b):
    if n < b:
        return [n]
    return digits_in_base(n // b, b) + [n % b]
""",
    """\
def digits_in_base(n, b):
    power = 1
    while power * b <= n:
        power *= b
    digits = []
    while power > 0:
        digits.append(n // power)
        n %= power
        power //= b
    return digits
""",
    """\
from collections import deque


def digits_in_base(n, b):
    digits = deque([n % b])
    while n >= b:
        n //= b
        digits.appendleft(n % b)
    return list(digits)
""",
]

T_EDGE = [(0, 2), (35, 36), (36, 36), (15, 2), (81, 3), (243, 3)]
Y_EDGE = [(0, 36), (15, 16), (100, 10), (31, 2), (64, 4), (1000, 10)]


def draw(rng):
    # half the bases are at most 10; n has up to 5 digits in a base below 6, 4 up to base 10, 3 above that
    b = rng.choice([rng.randint(2, 10), rng.randint(2, 36)])
    size = rng.randint(1, 5 if b < 6 else 4 if b <= 10 else 3)
    return (rng.randint(0, b ** size - 1), b)
