"""What the cases of binary_reads_same_backwards are made from.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text
and can veto it.

The prompt settles every n >= 0, and says that 0 is written '0'. The input 0 can be in one set only. It's in Y, since
Y makes the labels.
"""

TASK = "binary_reads_same_backwards"

WRONG = [
    ("keeps the 0b in front", """\
def binary_reads_same_backwards(n):
    binary = bin(n)
    return binary == binary[::-1]
"""),
    ("reverses the decimal form", """\
def binary_reads_same_backwards(n):
    return str(n) == str(n)[::-1]
"""),
    ("strip takes the trailing zeros off too", """\
def binary_reads_same_backwards(n):
    s = bin(n).strip('0b')
    return s == s[::-1]
"""),
    ("pads to 8 bits", """\
def binary_reads_same_backwards(n):
    s = format(n, '08b')
    return s == s[::-1]
"""),
    ("prints the answer and returns nothing", """\
def binary_reads_same_backwards(n):
    s = bin(n)[2:]
    if s == s[::-1]:
        print(True)
    else:
        print(False)
"""),
    ("index one past the end", """\
def binary_reads_same_backwards(n):
    s = bin(n)[2:]
    for i in range(len(s) // 2):
        if s[i] != s[len(s) - i]:
            return False
    return True
"""),
    ("starts at 1, so the two ends are never compared", """\
def binary_reads_same_backwards(n):
    s = bin(n)[2:]
    for i in range(1, len(s) // 2):
        if s[i] != s[-1 - i]:
            return False
    return True
"""),
    ("decides after the first pair", """\
def binary_reads_same_backwards(n):
    s = bin(n)[2:]
    for i in range(len(s) // 2):
        if s[i] == s[len(s) - 1 - i]:
            return True
        else:
            return False
    return True
"""),
    ("compares with n after the loop has used it up", """\
def binary_reads_same_backwards(n):
    rev = 0
    while n > 0:
        rev = rev * 2 + n % 2
        n //= 2
    return rev == n
"""),
    ("compares the halves without turning one round", """\
def binary_reads_same_backwards(n):
    s = bin(n)[2:]
    half = len(s) // 2
    return s[:half] == s[len(s) - half:]
"""),
]

RIGHT = [
    """\
def binary_reads_same_backwards(n):
    rest, rev = n, 0
    while rest:
        rev = rev * 2 + rest % 2
        rest //= 2
    return rev == n
""",
    """\
def binary_reads_same_backwards(n):
    bits = f'{n:b}'
    left, right = 0, len(bits) - 1
    while left < right:
        if bits[left] != bits[right]:
            return False
        left += 1
        right -= 1
    return True
""",
    """\
def binary_reads_same_backwards(n):
    size = max(n.bit_length(), 1)
    return all((n >> i) & 1 == (n >> (size - 1 - i)) & 1 for i in range(size))
""",
]

T_EDGE = [(1,), (2,), (6,), (9,), (11,)]
Y_EDGE = [(0,), (3,), (4,), (12,), (17,), (13,)]


def draw(rng):
    # start from a palindrome of 1 to 12 bits; keep it, flip one bit, add zeros at the end, or take any number
    size = rng.randint(1, 12)
    half = [1] + [rng.randint(0, 1) for _ in range((size - 1) // 2)]
    n = int("".join(str(bit) for bit in half + half[::-1][size % 2:]), 2)
    kind = rng.choice(["keep", "keep", "keep", "flip", "zeros", "any"])
    if kind == "flip":
        n ^= 1 << rng.randrange(size)
    elif kind == "zeros":
        n <<= rng.randint(1, 3)
    elif kind == "any":
        n = rng.randint(0, 4095)
    return (n,)
