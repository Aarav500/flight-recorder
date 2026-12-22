"""The public-file rules for every file in this folder. DESIGN CHECK only.

ASCII, LF, lines of at most 118 characters, no trailing whitespace, no tab; no local or home path, no email, no
account id, no name; no venue name; no path into the drafts folder. The banned words are spelled backwards here so
this file doesn't hold them."""
from __future__ import annotations

import hashlib
import re

import pytest

from conftest import LANE

FILES = sorted(p for p in LANE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix in
               (".py", ".md", ".json", ".txt", ".sha256"))
BANNED = [w[::-1] for w in ("RLMT", "SPIrueN", "RLCI", "LMCI", "varaa", "hahS", "sresU\\:C",
                            "lanruoj", "ecnerefnoc", "/sresu/", "/emoh/")]
PATTERNS = [re.compile(r"\b[A-Za-z]:[\\/]\w"), re.compile(r"~[\\/]"), re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
            re.compile(r"\b\d{12}\b"), re.compile(r"(?<![\w/])pape[r]/")]


def test_the_reversed_venue_words_decode():
    """Each venue word, rebuilt from character codes so this file doesn't hold it, is in BANNED exactly as
    spelled."""
    for codes in ((84, 77, 76, 82), (78, 101, 117, 114, 73, 80, 83), (73, 67, 76, 82), (73, 67, 77, 76)):
        assert "".join(map(chr, codes)) in BANNED


def test_there_are_files():
    names = {p.name for p in FILES}
    for need in ("screen_job.py", "bake_screen.py", "launch_j5_screen.py", "diffcheck.py", "approvals.json",
                 "README.md"):
        assert need in names, need
    assert "eligibility.py" not in names, "batch 2 uses the frozen one"
    assert (LANE / ".gitattributes").read_bytes() == b"* text eol=lf\n*.ots binary\n"
    assert len(names & {"PRESPEC_DRAFT.md", "PRESPEC.md"}) == 1, "one plan, before or after the freeze"


def plan_problems(text, frozen):
    """What keeps the plan from being final. Before the freeze only its status paragraph, the value cells of 2.6,
    2.10 and 2.11, the walk and the launch's words may be unfinished; after it, nothing may be. Every .py file here
    needs a row in 2.10 either way."""
    out, blank = [], "filled at freeze"
    status = [p for p in text.split("\n\n") if re.match(r"DRAFT\b", p)]
    if len(status) != (0 if frozen else 1):
        out.append("%d status paragraphs" % len(status))
    body = "\n\n".join(p for p in text.split("\n\n") if p not in status)
    if re.search(r"\bDRAFT\b|\b(TBD|TODO|to be decided|proposed)\b|not frozen", body, re.I):
        out.append("a word for unfinished text")
    m = re.search(r"(?ms)^### 2\.10 .*?(?=^## )", body)
    table = m.group(0) if m else ""
    parts = [m.group(0) for m in re.finditer(r"(?ms)^(### 2\.6 |### 2\.1[01] |## 7\. ).*?(?=^##|\Z)", body)]
    cells = re.findall(r"^\| .* \| %s \|$|(?<=^```walk\n)%s, from: .*$" % (blank, blank), "".join(parts), re.M)
    if body.count(blank) != len(cells):
        out.append("an unfilled field outside 2.6, 2.10, 2.11 and 7")
    if frozen and cells:
        out.append("%d fields left unfilled" % len(cells))
    rows = dict(re.findall(r"^\| ([\w/]+\.py) \| ([^|]+) \|$", table, re.M))
    for p in FILES:
        name = p.relative_to(LANE).as_posix()
        if p.suffix == ".py" and name not in rows:
            out.append("2.10 has no row for %s" % name)
        elif p.suffix == ".py" and frozen and rows[name] != hashlib.sha256(p.read_bytes()).hexdigest():
            out.append("2.10's hash for %s isn't the file's" % name)
    return out


def test_the_plan_is_final_but_for_the_freeze_fields():
    (plan,) = [p for p in FILES if p.name in ("PRESPEC_DRAFT.md", "PRESPEC.md")]
    text = plan.read_text(encoding="ascii")
    assert plan_problems(text, plan.name == "PRESPEC.md") == []
    if plan.name == "PRESPEC_DRAFT.md":                     # the check itself: unfrozen text fails as a frozen plan
        assert "1 status paragraphs" in plan_problems(text, True)
        assert any("fields left unfilled" in x for x in plan_problems(text, True))
        assert plan_problems(text + "\nfilled at freeze\n", False) != []
        assert plan_problems(text.replace("| diffcheck.py |", "| other.py |"), False) != []


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.relative_to(LANE).as_posix())
def test_public_rules(path):
    raw = path.read_bytes()
    assert b"\r" not in raw, "CR found"
    text = raw.decode("ascii")
    assert text.endswith("\n")
    for i, line in enumerate(text.split("\n"), 1):
        assert len(line) <= 118, "line %d has %d characters" % (i, len(line))
        assert line == line.rstrip(), "line %d has trailing whitespace" % i
        assert "\t" not in line, "line %d has a tab" % i
    low = text.lower()
    for w in BANNED:
        assert w.lower() not in low, "a banned word (reversed: %s)" % w[::-1]
    for pat in PATTERNS:
        m = pat.search(text)
        assert m is None, "pattern %s at offset %d" % (pat.pattern, m.start())
    assert "\u2014" not in text


def test_the_patterns_catch_what_they_should():
    colon, bs = chr(58), chr(92)
    hits = ["D" + colon + bs + "x" + bs + "y", " E" + colon + "/x", "~" + bs + "x", "a.b" + chr(64) + "c.org",
            "1" * 12, "see paper" + "/x"]
    misses = ["for" + colon + bs + "n", "https" + colon + "//x", "1" * 11, "newspaper" + "/x"]
    assert all(any(p.search(h) for p in PATTERNS) for h in hits)
    assert not any(p.search(m) for p in PATTERNS for m in misses)


def test_no_count_of_the_first_batch_is_given():
    """The plan says only that the first batch fell short of 20. In the .md files no number stands next to
    "eligible", and none is given as a gap to 20 or as a share of batch 1's candidates."""
    number = r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen)"
    pat = re.compile(number + r"( candidates| tasks| of them)? (were|was|are|is|came out) eligible|"
                     + number + r" eligible|" + number + r" (of|out of) (the |its )?48\b|" + number
                     + r" (tasks )?short|short by " + number, re.I)
    for x in ("3 of the 48", "three candidates were eligible", "3 eligible", "3 short of 20", "short by three"):
        assert pat.search(x), x
    for p in FILES:
        if p.suffix == ".md":
            m = pat.search(p.read_text(encoding="ascii"))
            assert m is None, "%s: %r" % (p.name, m.group(0))
    (plan,) = [p for p in FILES if p.name in ("PRESPEC_DRAFT.md", "PRESPEC.md")]
    assert "gave J5 fewer than 20 tasks" in plan.read_text(encoding="ascii")
