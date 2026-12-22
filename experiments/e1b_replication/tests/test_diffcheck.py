"""Contract 4.4 and 9.3: diffcheck.py passes on the copies and refuses a planted extra change in each. ASCII only."""
import subprocess
import sys

import pytest

from conftest import LANE

COPIES = {"job": LANE + "/e1b_repl_job.py", "registry": LANE + "/e1b_repl_registry.py",
          "launcher": LANE + "/launch_repl_aws.py"}


def _reader(clone, rel, fn):
    def read(p):
        b = clone.path(p).read_bytes()
        return fn(b) if p == rel else b
    return read


def test_passes_on_the_copies(clone):
    import diffcheck as D
    assert D.check(clone.commit) == []
    assert D.check() == []


def test_cli(clone):
    r = subprocess.run([sys.executable, "-B", str(clone.path(LANE + "/diffcheck.py")), "--commit=" + clone.commit],
                       capture_output=True, text=True, cwd=str(clone.root))
    assert r.returncode == 0 and "diffcheck: OK" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("name", sorted(COPIES))
def test_refuses_a_new_top_level_statement(clone, name):
    import diffcheck as D
    probs = D.check(read=_reader(clone, COPIES[name], lambda b: b + b"\nPLANTED_CHANGE = 1\n"))
    assert any(p.startswith(name + ":") and "PLANTED_CHANGE" in p for p in probs), probs


@pytest.mark.parametrize("name,old,new,key", [
    ("job", b'PYTHON_VERSION = "3.12.15"', b'PYTHON_VERSION = "3.12.16"', "PYTHON_VERSION"),
    ("registry", b"TYPES = ((", b"TYPES = (('g6e.8xlarge', 9.0), (", "TYPES"),
    ("launcher", b"def budget_guard(stage, todo, recs, note, hours):\n",
     b"def budget_guard(stage, todo, recs, note, hours):\n    return []\n", "budget_guard"),
])
def test_refuses_a_changed_statement(clone, name, old, new, key):
    import diffcheck as D
    def plant(b):
        assert b.count(old) == 1
        return b.replace(old, new)
    probs = D.check(read=_reader(clone, COPIES[name], plant))
    assert any(p.startswith(name + ":") and key in p for p in probs), probs


def test_refuses_a_uv_change_outside_the_rider_blocks(clone):
    import diffcheck as D
    old = b"RESULT_PATH = \"/tmp/result.json\"    # as E1"
    def plant(b):
        assert b.count(old) == 1
        return b.replace(old, b"RESULT_PATH = \"/tmp/other.json\"    # as E1")
    probs = D.check(read=_reader(clone, COPIES["job"], plant))
    assert any("UV with its four rider blocks stripped is not E1b's UV" in p for p in probs), probs


def test_refuses_a_rider_block_out_of_order(clone):
    import diffcheck as D
    def plant(b):
        assert b.count(b"# RIDER-BEGIN unpack\n") == 1
        return b.replace(b"# RIDER-BEGIN unpack\n", b"# RIDER-BEGIN unpacked\n", 1)
    probs = D.check(read=_reader(clone, COPIES["job"], plant))
    assert any("rider blocks" in p or "RIDER" in p for p in probs), probs


def test_strip_blocks():
    import diffcheck as D
    uv = "a\n# RIDER-BEGIN unpack\nx\n# RIDER-END unpack\nb\n# RIDER-BEGIN setup\n# RIDER-END setup\n" \
         "# RIDER-BEGIN attach\ny\n# RIDER-END attach\n# RIDER-BEGIN result\nz\n# RIDER-END result\nc\n"
    assert D.strip_blocks(uv) == "a\nb\nc\n"
    with pytest.raises(ValueError):
        D.strip_blocks(uv.replace("RIDER-END setup", "RIDER-END attach", 1))
