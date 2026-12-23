"""diffcheck.py passes on C's copy and refuses every planted change outside its list. ASCII only. DESIGN CHECK."""
import subprocess
import sys

import pytest

from conftest import LANE, REPO
import diffcheck as D

ORIG = D._git_blob(D.E1B_PACKAGE_COMMIT, D.ORIG_PATH).decode("ascii")
COPY = (LANE / "j6c_job.py").read_bytes().replace(b"\r\n", b"\n").decode("ascii")    # CRLF read as LF, as bake()


def test_the_copy_passes():
    assert D.problems(COPY, ORIG) == []


def test_every_hunk_is_listed_and_every_c_change_is_in_one():
    hs = D.hunks(ORIG, COPY)
    assert {k for h in hs for k in h["statements"]} <= set(D.ALLOW)
    added = [ln for h in hs for ln in h["added"]]
    removed = [ln for h in hs for ln in h["removed"]]
    for name in D.BLOCKS:
        assert sum(1 for ln in added if ln.strip() == "# J6-BEGIN %s" % name) == 1, name
    for n, (orig, new) in D.LINES.items():
        assert new in added and orig in removed and ORIG.split("\n")[n - 1] == orig


def test_uv_outside_the_blocks_is_e1bs():
    assert D.restore_lines(D.strip_blocks(D.uv_of(COPY))) == D.uv_of(ORIG)


def _planted(old, new):
    assert COPY.count(old) == 1, old
    return D.problems(COPY.replace(old, new), ORIG)


@pytest.mark.parametrize("old,new,why", [
    ("\nif __name__ == \"__main__\":\n    raise", "\nPLANTED = 1\n\nif __name__ == \"__main__\":\n    raise",
     "outside ALLOW"),
    ('UV_VERSION = "0.12.23"', 'UV_VERSION = "0.12.24"', "outside ALLOW"),
    ('RESULT_PATH = "/tmp/result.json"    # as E1', 'RESULT_PATH = "/tmp/other.json"    # as E1', "byte for byte"),
    ("400, 8, 1e-6, 0.02, 256", "400, 8, 1e-6, 0.04, 256", "byte for byte"),
    ("    reward = [js[i] if g[i] == 1.0 else None", "    reward = [js[i] if g[i] >= 0.5 else None",
     "occurs 0 times"),
    ("# J6-END unpack\n", "", "opens inside unpack"),
    ("# J6-BEGIN note\n", "# J6-BEGIN other\n", "doesn't close other"),
    ("J6_K = 16\n", "J6_K = 16" + " " * 3 + "\n", "whitespace"),
    ("J6_K = 16\n", "J6_K = 16  # " + "x" * 120 + "\n", "longer than 118"),
    ("J6_K = 16\n", "J6_K = 16  # caf\u00e9\n", "ASCII"),
    ("J6_K = 16\n", "J6_K = 16\r\n", "CR"),
    ("# J6-END partial\ntrainer.train()\n", "# J6-END partial\ntry:\n    trainer.train()\nfinally:\n    pass\n",
     "byte for byte"),
    ("    json.dump(out, f)\n# J6-BEGIN done\n", "    json.dump(out, f, default=str)\n# J6-BEGIN done\n",
     "byte for byte"),
])
def test_refuses_planted_changes(old, new, why):
    probs = _planted(old, new)
    assert any(why in p for p in probs), probs


def test_refuses_an_unknown_block_name():
    renamed = COPY.replace("# J6-BEGIN note\n", "# J6-BEGIN other\n").replace("# J6-END note\n", "# J6-END other\n")
    assert any("blocks" in p for p in D.problems(renamed, ORIG))


@pytest.mark.parametrize("name", ["partial", "done"])
def test_refuses_a_copy_without_one_of_the_save_blocks(name):
    a, b = "# J6-BEGIN %s\n" % name, "# J6-END %s\n" % name
    cut = COPY[:COPY.index(a)] + COPY[COPY.index(b) + len(b):]
    assert any("blocks" in p for p in D.problems(cut, ORIG))


def test_block_contents_are_free_but_listed():
    """Inside a block the content is C's own, so a change there passes the check, and it shows as a hunk."""
    changed = COPY.replace("J6_K = 16\n", "J6_K = 24\n")
    assert D.problems(changed, ORIG) == []
    assert any("J6_K = 24" in ln for h in D.hunks(ORIG, changed) for ln in h["added"])


def test_refuses_a_wrong_original():
    assert "not E1b's registered template" in D.problems(COPY, ORIG.replace("ASCII only.", "ASCII only!"))[0]


def test_blocks_must_come_in_order():
    a, b = "# J6-BEGIN result\n", "# J6-END result\n"
    i, j = COPY.index(a), COPY.index(b) + len(b)
    res = COPY[i:j]
    moved = COPY[:i] + COPY[j:]
    k = moved.index("# J6-BEGIN guards\n")
    moved = moved[:k] + res + moved[k:]
    assert any("blocks" in p for p in D.problems(moved, ORIG))


def test_cli():
    r = subprocess.run([sys.executable, "-B", str(LANE / "diffcheck.py"), "--headers"], capture_output=True,
                       text=True, cwd=str(REPO))
    assert r.returncode == 0 and "diffcheck: 32 hunk(s); OK" in r.stdout, r.stdout + r.stderr
    assert r.stdout.count("@@ ") == 32


def test_cli_reads_a_crlf_checkout_as_lf(tmp_path, monkeypatch):
    """A checkout under core.autocrlf=true writes CRLF. The working-tree read turns it into LF, as bake() does, so
    the check passes on the same text; a lone CR is still refused."""
    lane = tmp_path / "experiments" / "j6_constrained_twin"
    lane.mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "e1b_job.py").write_bytes(ORIG.replace("\n", "\r\n").encode("ascii"))
    (lane / "j6c_job.py").write_bytes(COPY.replace("\n", "\r\n").encode("ascii"))
    monkeypatch.setattr(D, "ROOT", tmp_path)
    monkeypatch.setattr(D, "_git_blob", lambda commit, path: ORIG.encode("ascii"))
    assert D.main(["--headers"]) == 0
    (lane / "j6c_job.py").write_bytes(COPY.replace("J6_K = 16\n", "J6_K = 16\r").encode("ascii"))
    assert D.main(["--headers"]) == 1
