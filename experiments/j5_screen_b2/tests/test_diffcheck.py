"""diffcheck.py: it passes on this folder, and a planted change in any of the files makes it fail."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys

import pytest

import diffcheck as D
from conftest import E, FROZEN, LANE, L

COPIES = ("screen_job.py", "bake_screen.py", "launch_j5_screen.py")


@pytest.fixture
def folders(tmp_path):
    """Copies of this folder's three files and of the frozen files, to plant changes in."""
    here, frozen = tmp_path / "here", tmp_path / "frozen"
    here.mkdir()
    frozen.mkdir()
    for n in COPIES:
        shutil.copyfile(LANE / n, here / n)
    for n in D.FROZEN_SHA256:
        shutil.copyfile(FROZEN / n, frozen / n)
    return here, frozen


def test_only_the_listed_lines_differ(folders):
    assert tuple(D.CHANGES) == COPIES and D.problems() == [] == D.problems(*folders)


def test_the_command_exits_0_and_lists_the_changes():
    r = subprocess.run([sys.executable, "-X", "utf8", "-B", str(LANE / "diffcheck.py"), "--list"], text=True,
                       capture_output=True, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:]
    assert '- N_CANDIDATES = 48\n' in r.stdout and '+ N_CANDIDATES = 24\n' in r.stdout
    assert '- STAGE = "screen"\n' in r.stdout and '+ STAGE = "screen_b2"\n' in r.stdout
    assert "unchanged: experiments/j5_screen/eligibility.py, experiments/j5_screen/PRESPEC.md" in r.stdout


@pytest.mark.parametrize("name", COPIES)
def test_a_planted_change_in_each_file_is_caught(folders, name, monkeypatch, capsys):
    here, frozen = folders
    text = (here / name).read_bytes()
    lines = text.split(b"\n")
    k = next(i for i, ln in enumerate(lines) if ln.startswith(b"def "))
    for bad in (text + b"# one more line\n", text.replace(b"\n\n\n", b"\n\n", 1), text[:-1],
                b"\n".join(lines[:k] + lines[k + 1:]), text.replace(b"def ", b"def  ", 1)):
        assert bad != text
        (here / name).write_bytes(bad)
        got = D.problems(here, frozen)
        assert got and got[0] == "--- %s as listed" % name
    monkeypatch.setattr(D, "problems", lambda f=D.problems: f(here, frozen))
    assert D.main([]) == 1 and "DIFFERS" in capsys.readouterr().out
    (here / name).unlink()
    assert D.problems() == ["%s can't be read" % name]


@pytest.mark.parametrize("name", sorted(D.FROZEN_SHA256))
def test_a_changed_frozen_file_is_caught(folders, name):
    here, frozen = folders
    data = (frozen / name).read_bytes()
    (frozen / name).write_bytes(data + b"\n")
    assert "experiments/j5_screen/%s isn't the frozen file" % name in D.problems(here, frozen)
    (frozen / name).unlink()
    assert D.problems(here, frozen) == ["experiments/j5_screen/%s can't be read" % name]


def test_a_reverted_change_is_caught(folders):
    """A listed change that isn't made counts too: here the 24 goes back to 48."""
    here, frozen = folders
    p = here / "screen_job.py"
    p.write_bytes(p.read_bytes().replace(b"N_CANDIDATES = 24", b"N_CANDIDATES = 48"))
    assert D.problems(here, frozen)[-2:] == ["-N_CANDIDATES = 24", "+N_CANDIDATES = 48"]


def test_the_pin_is_the_one_value_left_open(folders):
    here, frozen = folders
    p = here / "screen_job.py"
    base = p.read_text(encoding="ascii")
    for value, fine in (("UNSET", True), ("0f" * 32, True), ("0f" * 31, False), ("0F" * 32, False), ("", False)):
        text = re.sub(r'(?m)^POOL_SHA256 = ".*"$', 'POOL_SHA256 = "%s"' % value, base)
        p.write_text(text, encoding="ascii", newline="\n")
        assert (D.problems(here, frozen) == []) is fine, value


def test_crlf_copies_are_the_same_files(folders):
    here, frozen = folders
    for d in folders:
        for p in d.iterdir():
            p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    assert D.problems(here, frozen) == []


def test_the_hashes_are_the_first_plans():
    """Its 2.10 for the code, its PRESPEC.sha256 for itself, and the same two values the launcher checks."""
    rows = L.code_table((FROZEN / "PRESPEC.md").read_text(encoding="ascii"))
    want = {n: rows[n] for n in COPIES + ("eligibility.py",)}
    want["PRESPEC.md"] = L.bound_prespec_sha((FROZEN / "PRESPEC.sha256").read_bytes())
    assert D.FROZEN_SHA256 == want
    assert {n: D.FROZEN_SHA256[n] for n in L.FROZEN_SHA256} == L.FROZEN_SHA256
    assert E.__file__.endswith("eligibility.py")
