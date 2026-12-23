"""The public-file rules over the whole folder: ASCII, LF, lines of at most 118 characters, but for a line of
DEVIATIONS.md that records a change, which holds two hashes and gets 220. No path of a person's
machine, no account id, no email, no venue name, no path under the paper folder, and the bucket's name nowhere. The
words are stored rot13-encoded, so this file doesn't hold them. pinned/ holds the analysis's own bytes: it's checked
against its hashes instead."""
import codecs
import hashlib
import json
import re

import pytest

import j6_safety as S
from conftest import LANE
from launch_j6_aws import DEVIATION

FILES = sorted(p for p in LANE.rglob("*") if p.is_file() and "__pycache__" not in p.parts
               and p.relative_to(LANE).parts[0] != "pinned")
_W = [codecs.decode(w, "rot13") for w in ("GZYE", "ArheVCF", "VPYE", "VPZY", "wbheany", "pbasrerapr", "nneni",
                                          "Funu", "NccQngn", "Hfref", "bardevir")]
WORDS = re.compile(r"(?i)\b(%s)\b" % "|".join(map(re.escape, _W)))
_PAPER, _HOME = codecs.decode("cncre/", "rot13"), codecs.decode("/ubzr/", "rot13")
OTHER = [re.compile(p) for p in (r"(?<![\w\\])[A-Za-z]:(?:/|\\(?![nrt\"']))", r"~[\\/]", r"\b\d{12}\b",
                                 r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}", r"(?<!\w)" + re.escape(_PAPER),
                                 re.escape(_HOME), r"\b(?:AKI|ASI)A[0-9A-Z]{16}\b")]
HEAD = ("DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text "
        "and can")


def rel(p):
    return p.relative_to(LANE).as_posix()


@pytest.mark.parametrize("path", FILES, ids=rel)
def test_a_file_keeps_the_rules(path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    text = raw.decode("ascii")
    assert b"\r" not in raw and b"\t" not in raw and text.endswith("\n") and not text.endswith("\n\n")
    for i, ln in enumerate(text.split("\n"), 1):
        assert len(ln) <= (118 if not DEVIATION.fullmatch(ln) else 220) and ln == ln.rstrip(), i
        assert not WORDS.search(ln), i
        assert not [p.pattern for p in OTHER if p.search(ln)], i
    assert S.BUCKET not in text and S.ACCOUNT not in text


@pytest.mark.parametrize("path", FILES, ids=rel)
def test_the_delegated_line_is_whole(path):
    if path.parent.name == "tests":
        return
    lines = path.read_text(encoding="ascii").split("\n")
    for i, ln in enumerate(lines):
        if "DELEGATED" in ln:
            pre = ln[:ln.index("DELEGATED")]
            assert ln == pre + HEAD and lines[i + 1].startswith(pre + "veto it."), i + 1


def test_my_files_carry_it():
    for n in ("j6_registry.py", "j6_safety.py", "launch_j6_aws.py", "README.md"):
        assert HEAD in (LANE / n).read_text(encoding="ascii"), n


def test_the_patterns_catch_planted_ones():
    for s in ("C" + ":/tmp/x", "c" + ":\\" + "work", _HOME + "x", "~" + "/x", "1" * 12, "a@b" + ".org", _PAPER + "x"):
        assert any(p.search(s) for p in OTHER), s
    for s in ("https" + "://example.org/x", "/tmp/out", "a" * 64, "notpaper"):
        assert not any(p.search(s) for p in OTHER), s


def test_the_pinned_files_are_their_hashes():
    pins = json.loads((LANE / "pins.json").read_text(encoding="ascii"))
    names = {p.name for p in (LANE / "pinned").iterdir()}
    assert names == {"launch_order.jsonl", "j6_reduce.py"}
    for n in names:
        assert hashlib.sha256((LANE / "pinned" / n).read_bytes()).hexdigest() == pins[n]
    assert (LANE / ".gitattributes").read_bytes() == b"* text eol=lf\n"
