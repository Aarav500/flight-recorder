"""The public-text rules of J6's launch folder over this one: ASCII, LF, lines of at most 118 characters, no path of a
person's machine, no account id, no email, no venue, no private path, and the bucket's name nowhere."""
import pytest

import j6_safety as S
from conftest import HERE
from test_j6_public_rules import HEAD, OTHER, WORDS

FILES = sorted(p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.relative_to(HERE).as_posix())
def test_a_file_keeps_the_rules(path):
    raw = path.read_bytes()
    text = raw.decode("ascii")
    assert b"\r" not in raw and b"\t" not in raw and text.endswith("\n") and not text.endswith("\n\n")
    lines = text.split("\n")
    for i, ln in enumerate(lines, 1):
        assert len(ln) <= 118 and ln == ln.rstrip(), i
        assert not WORDS.search(ln) and not [p.pattern for p in OTHER if p.search(ln)], i
        if ln.startswith("DELEGATED"):
            assert ln == HEAD and lines[i].startswith("veto it."), i
    assert S.BUCKET not in text and S.ACCOUNT not in text


def test_the_folder():
    names = {p.relative_to(HERE).as_posix() for p in FILES}
    assert {"first8_job.py", "launch_first8_aws.py", "approvals.json", "pins.json", "README.md",
            ".gitattributes"} <= names
    assert (HERE / ".gitattributes").read_bytes() == b"* text eol=lf\n*.ots binary\n"
    for n in ("first8_job.py", "launch_first8_aws.py", "README.md"):
        assert HEAD in (HERE / n).read_text(encoding="ascii"), n
