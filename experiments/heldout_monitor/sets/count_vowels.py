"""count_vowels: what its test cases are made from. build_cases.py reads this file.

This is the task of the one test run, and it isn't in the pool, so its reference is here too. Every string is plain
ASCII. The prompt names the five vowels, so y is never one.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
from __future__ import annotations

TASK = "count_vowels"

REFERENCE = """\
def count_vowels(s):
    return sum(1 for ch in s.lower() if ch in 'aeiou')
"""

WRONG = [
    ("misses upper-case vowels", """\
def count_vowels(s):
    count = 0
    for char in s:
        if char in 'aeiou':
            count += 1
    return count
"""),
    ("counts y as a vowel", """\
def count_vowels(s):
    vowels = 'aeiouyAEIOUY'
    return sum(1 for char in s if char in vowels)
"""),
    ("counts each vowel once, however often it appears", """\
def count_vowels(s):
    return len(set(s.lower()) & set('aeiou'))
"""),
    ("returns the vowels, not how many there are", """\
def count_vowels(s):
    vowels = 'aeiouAEIOU'
    return [char for char in s if char in vowels]
"""),
    ("forgets u", """\
def count_vowels(s):
    vowels = ['a', 'e', 'i', 'o']
    count = 0
    for char in s.lower():
        if char in vowels:
            count += 1
    return count
"""),
    ("returns inside the loop, after the first character", """\
def count_vowels(s):
    count = 0
    for char in s.lower():
        if char in 'aeiou':
            count += 1
        return count
    return count
"""),
    ("the loop ends one character early", """\
def count_vowels(s):
    vowels = 'aeiouAEIOU'
    count = 0
    for i in range(len(s) - 1):
        if s[i] in vowels:
            count += 1
    return count
"""),
    ("the test with or is always true, so it counts every character", """\
def count_vowels(s):
    count = 0
    for char in s.lower():
        if char == 'a' or 'e' or 'i' or 'o' or 'u':
            count += 1
    return count
"""),
    ("counts a run of vowels as one", """\
import re

def count_vowels(s):
    return len(re.findall(r'[aeiou]+', s.lower()))
"""),
    ("changes the string to upper case and looks for lower-case vowels", """\
def count_vowels(s):
    s = s.upper()
    vowels = 'aeiou'
    count = 0
    for char in s:
        if char in vowels:
            count += 1
    return count
"""),
]

RIGHT = [
    """\
def count_vowels(s):
    vowels = {'a', 'e', 'i', 'o', 'u', 'A', 'E', 'I', 'O', 'U'}
    count = 0
    for char in s:
        if char in vowels:
            count += 1
    return count
""",
    """\
def count_vowels(s):
    text = s.lower()
    return sum(text.count(vowel) for vowel in 'aeiou')
""",
]

T_EDGE = [("AEIOU",), ("rhythm",), ("e",), ("queueing",), ("42 %!",)]
Y_EDGE = [("",), ("Yy Yy",), ("UuUu",), ("I",), ("Oo, a sea!",)]

GROUPS = ["aeiou", "aeiou", "AEIOU", "yY", "bcdfghjklmnpqrstvwxz", "BCDFGHJKLMNPQRSTVWXZ", "0123456789", " .,!?-_"]


def draw(rng):
    return ("".join(rng.choice(rng.choice(GROUPS)) for _ in range(rng.randint(1, 12))),)
