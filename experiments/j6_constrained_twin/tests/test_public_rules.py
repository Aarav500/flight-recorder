"""The folder's public-file rules. ASCII only. DESIGN CHECK.

Every file: ASCII, LF line endings, no trailing whitespace, lines of at most 118 characters (except two of E1b's own
lines, copied unchanged into j6c_job.py), no home or local path, no account id, no email, no venue name and no path
under the paper folder. A drive letter and colon followed by a slash, or by a backslash that doesn't start a string
escape (backslash n, r or t), is taken as a path; so is a POSIX home path. Forbidden words and the home-path prefix
are stored rot13-encoded, so this file doesn't hold them either. In j6c_job.py the word checks read only the lines C
added, since E1b's unchanged lines aren't this folder's text. Files are read with CRLF turned into LF, as bake()
reads them, since a checkout under core.autocrlf=true writes CRLF; the folder's .gitattributes asks git for LF, and
a test checks that git reads it.
"""
import codecs
import re
import subprocess

import pytest

from conftest import LANE
import diffcheck as D

FILES = sorted(p for p in LANE.rglob("*")
               if p.is_file() and (p.suffix in (".py", ".md", ".json", ".txt") or p.name == ".gitattributes"))
E1B_LONG = {158, 189}       # E1b's line numbers of its two long lines (130 and 119 characters)
_W = [codecs.decode(w, "rot13") for w in ("GZYE", "ArheVCF", "VPYE", "VPZY", "wbheany", "pbasrerapr", "nneni",
                                          "Funu", "NccQngn", "Hfref", "bardevir", "vaqrcraqrag")]
WORDS = re.compile(r"(?i)\b(%s)\b" % "|".join(map(re.escape, _W)))
_PAPER = codecs.decode("cncre/", "rot13")
_HOME = codecs.decode("/ubzr/", "rot13")
OTHER = [re.compile(p) for p in (r"(?<!\w)[A-Za-z]:(?:/|\\(?![nrt\"']))", r"~[\\/]", r"\b\d{12}\b",
                                 r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}", r"(?<!\w)" + re.escape(_PAPER),
                                 re.escape(_HOME))]


def _rel(p):
    return p.relative_to(LANE).as_posix()


def test_the_folder_has_its_files():
    names = {_rel(p) for p in FILES}
    assert {"README.md", "NOTES_BUILD.md", "j6c_job.py", "j6c_logic.py", "diffcheck.py", "tests/conftest.py",
            "tests/test_logic.py", "tests/test_job_glue.py", "tests/test_partial.py", "tests/test_diffcheck.py",
            "tests/test_public_rules.py"} <= names


@pytest.mark.parametrize("path", FILES, ids=_rel)
def test_bytes(path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    raw.decode("ascii")
    assert b"\r" not in raw and raw.endswith(b"\n")
    e1b_lines = set()
    if path.name == "j6c_job.py":
        orig = D._git_blob(D.E1B_PACKAGE_COMMIT, D.ORIG_PATH).decode("ascii").split("\n")
        e1b_lines = {orig[n - 1] for n in E1B_LONG}
    for i, ln in enumerate(raw.decode("ascii").split("\n"), 1):
        assert ln == ln.rstrip(), (i, "trailing whitespace")
        assert len(ln) <= 118 or ln in e1b_lines, (i, len(ln))


def _own_lines(path):
    text = path.read_bytes().replace(b"\r\n", b"\n").decode("ascii")
    if path.name != "j6c_job.py":
        return list(enumerate(text.split("\n"), 1))
    orig = D._git_blob(D.E1B_PACKAGE_COMMIT, D.ORIG_PATH).decode("ascii")
    return [(h["copy"][0] + k, ln) for h in D.hunks(orig, text) for k, ln in enumerate(h["added"])]


@pytest.mark.parametrize("path", FILES, ids=_rel)
def test_words(path):
    for i, ln in _own_lines(path):
        assert not WORDS.search(ln), (i, ln)
        for pat in OTHER:
            assert not pat.search(ln), (i, pat.pattern, ln)


def test_path_patterns_catch_planted_paths():
    """Each planted path is caught, and the string escapes and URLs the files hold are not."""
    planted = ["C" + ":/tmp/x", "D" + ":/repo", "E" + ":/research", "C" + ":\\" + "x\\y", "c" + ":\\" + "work",
               _HOME + "someone/x", "see " + _HOME + "x", "~" + "/x", "~" + "\\x"]
    for s in planted:
        assert any(p.search(s) for p in OTHER), s
    clean = ['"x' + ':\\n"', "'a" + ":\\t'", "https" + "://download.example.org/x", "/tmp/out", "./x/y"]
    for s in clean:
        assert not any(p.search(s) for p in OTHER), s


def test_gitattributes_asks_for_lf():
    """A checkout under core.autocrlf=true would write CRLF; the folder's .gitattributes asks for LF, and git reads it
    (check-attr only reads)."""
    assert (LANE / ".gitattributes").read_bytes().replace(b"\r\n", b"\n").split(b"\n")[1] == b"* text eol=lf"
    rel = [p.relative_to(D.ROOT).as_posix() for p in FILES]
    r = subprocess.run(["git", "--no-optional-locks", "-C", str(D.ROOT), "check-attr", "eol", "--"] + rel,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.count(": eol: lf\n") == len(rel), r.stdout


_DELEGATED = ("DELEGATED 2026-12-19: chosen by the assistant on the author's instruction; he has not read the final "
              "text and can veto it.")
_HEAD, _TAIL = _DELEGATED[:-len(" veto it.")], "veto it."


@pytest.mark.parametrize("path", FILES, ids=_rel)
def test_delegated_lines_are_whole_and_wrapped_the_same_way(path):
    """The line is 122 characters, so it's wrapped before "veto it." everywhere, after any comment or indent prefix.
    A search for the whole line must join the two parts."""
    if path.parent.name == "tests":          # the tests spell the line out in pieces
        return
    lines = path.read_bytes().replace(b"\r\n", b"\n").decode("ascii").split("\n")
    for i, ln in enumerate(lines):
        day = re.search(r"DELEGATED (2026-12-\d\d)", ln)
        if not day:
            continue
        pre = ln[:ln.index("DELEGATED")]
        assert day.group(1) in ("2026-12-19", "2026-12-22"), (i + 1, ln)
        assert ln == pre + _HEAD.replace("2026-12-19", day.group(1)) and lines[i + 1] == pre + _TAIL, (i + 1, ln)


def test_job_marks_its_choices_outside_uv():
    """ARMS (the arm name), STAGE_SEEDS (the pilot seed, no replacement stage) and run_id (the _pilot suffix) each
    sit directly under the DELEGATED line."""
    lines = (LANE / "j6c_job.py").read_bytes().replace(b"\r\n", b"\n").decode("ascii").split("\n")
    for start in ("ARMS = ", "STAGE_SEEDS = ", "def run_id("):
        i = [k for k, ln in enumerate(lines) if ln.startswith(start)]
        assert len(i) == 1 and lines[i[0] - 2:i[0]] == ["# " + _HEAD, "# " + _TAIL], start
