"""chained_word_links: what its test cases are made from. build_cases.py reads this file.

Every string here is plain ASCII, and the words are separated by spaces, tabs and newlines. Some words end in a comma
or a full stop. The prompt compares characters and splits at whitespace only, so that mark is the word's last
character.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
from __future__ import annotations

TASK = "chained_word_links"

WRONG = [
    ("doesn't ignore case", """\
def chained_word_links(s):
    words = s.split()
    count = 0
    for i in range(len(words) - 1):
        if words[i][-1] == words[i + 1][0]:
            count += 1
    return count
"""),
    ("splits at single spaces, so other whitespace breaks it", """\
def chained_word_links(s):
    words = s.lower().split(' ')
    count = 0
    for i in range(len(words) - 1):
        if words[i][-1] == words[i + 1][0]:
            count += 1
    return count
"""),
    ("compares the first characters of both words", """\
def chained_word_links(s):
    words = s.lower().split()
    count = 0
    for i in range(len(words) - 1):
        if words[i][0] == words[i + 1][0]:
            count += 1
    return count
"""),
    ("returns the linked pairs, not how many there are", """\
def chained_word_links(s):
    words = s.split()
    return [(a, b) for a, b in zip(words, words[1:]) if a[-1].lower() == b[0].lower()]
"""),
    ("the loop ends one pair early", """\
def chained_word_links(s):
    words = s.lower().split()
    count = 0
    for i in range(len(words) - 2):
        if words[i][-1] == words[i + 1][0]:
            count += 1
    return count
"""),
    ("compares every word with all later words, not only the next one", """\
def chained_word_links(s):
    words = s.lower().split()
    count = 0
    for i in range(len(words)):
        for j in range(i + 1, len(words)):
            if words[i][-1] == words[j][0]:
                count += 1
    return count
"""),
    ("stops at the first pair that doesn't link", """\
def chained_word_links(s):
    words = s.lower().split()
    count = 0
    for i in range(1, len(words)):
        if words[i - 1][-1] == words[i][0]:
            count += 1
        else:
            break
    return count
"""),
    ("compares the first character of a word with the last character of the next", """\
def chained_word_links(s):
    words = s.lower().split()
    return sum(1 for a, b in zip(words, words[1:]) if a[0] == b[-1])
"""),
    ("starts the count at 1, so it counts words and not links", """\
def chained_word_links(s):
    words = s.lower().split()
    if len(words) < 2:
        return 0
    count = 1
    for i in range(len(words) - 1):
        if words[i][-1] == words[i + 1][0]:
            count += 1
    return count
"""),
    ("takes runs of letters as the words, so a comma or full stop is skipped", """\
import re

def chained_word_links(s):
    words = re.findall(r'[a-z]+', s.lower())
    count = 0
    for i in range(len(words) - 1):
        if words[i][-1] == words[i + 1][0]:
            count += 1
    return count
"""),
]

RIGHT = [
    """\
import re

def chained_word_links(s):
    # The lookahead finds the last character of a word and the first character of the next.
    pairs = re.findall(r'(?=(\\S)\\s+(\\S))', s)
    return len([1 for a, b in pairs if a.lower() == b.lower()])
""",
    """\
def chained_word_links(s):
    links = 0
    last = None
    for word in s.split():
        word = word.upper()
        if last is not None and word.startswith(last):
            links += 1
        last = word[-1]
    return links
""",
]

T_EDGE = [("   ",), ("a A a",), ("Moon\tnight  tree",), ("one, echo",), ("level",)]
Y_EDGE = [("",), ("Q",), ("\n top Pan  Nut\n",), ("yes. so",), ("B b B b",), (" \n",)]

LETTERS = "abcdefABCDEF"


def draw(rng):
    s = rng.choice(["", "", "", " ", "\n"])
    last = ""
    for _ in range(rng.randint(1, 7)):
        word = "".join(rng.choice(LETTERS) for _ in range(rng.randint(1, 4)))
        # Half of the words pick up the letter that the word before them ends in, in either case.
        if last and rng.random() < 0.5:
            word = rng.choice([last.lower(), last.upper()]) + word[1:]
        last = word[-1]
        s += word + rng.choice(["", "", "", "", ",", "."]) + rng.choice([" ", " ", " ", "  ", "\t", "\n"])
    return (s if rng.random() < 0.2 else s.rstrip(),)
