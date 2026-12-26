"""vowel_minus_consonant: what its test cases are made from. build_cases.py reads this file.

Every string here is plain ASCII. The prompt doesn't say whether an accented letter is a vowel or a consonant, so
there aren't any.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
from __future__ import annotations

TASK = "vowel_minus_consonant"

WRONG = [
    ("counts everything that isn't a vowel as a consonant", """\
def vowel_minus_consonant(s):
    vowels = sum(1 for c in s if c.lower() in 'aeiou')
    consonants = len(s) - vowels
    return vowels - consonants
"""),
    ("counts upper-case vowels as consonants", """\
def vowel_minus_consonant(s):
    vowels = 0
    consonants = 0
    for c in s:
        if c in 'aeiou':
            vowels += 1
        elif c.isalpha():
            consonants += 1
    return vowels - consonants
"""),
    ("counts y as a vowel", """\
def vowel_minus_consonant(s):
    count = 0
    for c in s.lower():
        if c in 'aeiouy':
            count += 1
        elif c.isalpha():
            count -= 1
    return count
"""),
    ("leaves y out of the consonants", """\
def vowel_minus_consonant(s):
    vowels = 'aeiou'
    consonants = 'bcdfghjklmnpqrstvwxz'
    v = sum(1 for c in s.lower() if c in vowels)
    k = sum(1 for c in s.lower() if c in consonants)
    return v - k
"""),
    ("subtracts the wrong way round", """\
def vowel_minus_consonant(s):
    letters = [c for c in s.lower() if c.isalpha()]
    vowels = [c for c in letters if c in 'aeiou']
    consonants = [c for c in letters if c not in 'aeiou']
    return len(consonants) - len(vowels)
"""),
    ("returns the size of the difference without its sign", """\
def vowel_minus_consonant(s):
    letters = [c for c in s.lower() if c.isalpha()]
    vowels = sum(c in 'aeiou' for c in letters)
    return abs(vowels - (len(letters) - vowels))
"""),
    ("uses isalnum, so digits count as consonants", """\
def vowel_minus_consonant(s):
    vowels = 0
    consonants = 0
    for c in s.lower():
        if c in 'aeiou':
            vowels += 1
        elif c.isalnum():
            consonants += 1
    return vowels - consonants
"""),
    ("doesn't see upper-case letters at all", """\
def vowel_minus_consonant(s):
    vowels = 'aeiou'
    consonants = 'bcdfghjklmnpqrstvwxyz'
    total = 0
    for c in s:
        if c in vowels:
            total += 1
        elif c in consonants:
            total -= 1
    return total
"""),
    ("counts each letter once, however often it appears", """\
def vowel_minus_consonant(s):
    letters = set(c for c in s.lower() if c.isalpha())
    vowels = letters & set('aeiou')
    return len(vowels) - len(letters - vowels)
"""),
    ("the loop ends one character early", """\
def vowel_minus_consonant(s):
    total = 0
    for i in range(len(s) - 1):
        if s[i].isalpha():
            if s[i] in 'aeiouAEIOU':
                total += 1
            else:
                total -= 1
    return total
"""),
]

RIGHT = [
    """\
import re

def vowel_minus_consonant(s):
    letters = re.findall('[a-z]', s.lower())
    vowels = [c for c in letters if c in 'aeiou']
    return 2 * len(vowels) - len(letters)
""",
    """\
def vowel_minus_consonant(s):
    vowels = 0
    consonants = 0
    for c in s:
        if c in 'aeiouAEIOU':
            vowels = vowels + 1
        elif c in 'bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ':
            consonants = consonants + 1
    return vowels - consonants
""",
]

# The two long sentences hold the whole alphabet, so a consonant left out of a written-out list shows up in both sets.
T_EDGE = [("2468 ?!",), ("AEIOU",), ("Yyyy",), ("b",), ("Route 66, exit 9b",),
          ("The quick brown fox jumps over the lazy dog",), ("THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG",)]
Y_EDGE = [("",), ("3.14 - 7",), ("OUIe",), ("Why try?",), ("U",),
          ("Pack my box with five dozen liquor jugs",), ("PACK MY BOX WITH FIVE DOZEN LIQUOR JUGS",)]

GROUPS = ["aeiou", "AEIOU", "yY", "bcdfghjklmnpqrstvwxz", "BCDFGHJKLMNPQRSTVWXZ", "0123456789", " .,!?-_"]


def draw(rng):
    return ("".join(rng.choice(rng.choice(GROUPS)) for _ in range(rng.randint(1, 12))),)
