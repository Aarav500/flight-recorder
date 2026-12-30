"""The list of versions that the adapter was tried with, and the one command that tries it again."""
import hashlib
import importlib.util
import re
from pathlib import Path

import pytest

from flightrecorder.adapters import versions

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "experiments/live_trl_v2"


def runner():
    spec = importlib.util.spec_from_file_location("run_all", LIVE / "run_all.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_tested_versions_are_the_ones_the_live_check_pins():
    pins = dict(x.split("==") for x in (LIVE / "requirements.txt").read_text("ascii").split())
    assert versions.TESTED and all(pins[k] == v for k, v in versions.TESTED.items())
    assert {"trl", "transformers", "torch", "accelerate"} <= set(versions.TESTED)


def test_the_adapter_is_the_file_that_was_tried():
    """If this fails, the adapter changed after its last run inside TRL. Run run_all.py, then update the hash."""
    text = (ROOT / "flightrecorder/adapters/trl_v2.py").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(text).hexdigest() == versions.ADAPTER_SHA256
    assert versions.adapter_is_the_tested_one()


def test_a_changed_adapter_is_noticed(tmp_path):
    f = tmp_path / "trl_v2.py"
    f.write_text("print('something else')\n")
    assert not versions.adapter_is_the_tested_one(f)


def test_same_other_and_missing_packages_are_told_apart():
    found = {**versions.TESTED, "trl": "9.9.9"}
    del found["torch"]
    rows = {name: word for name, _, _, word in versions.compare(found)}
    assert rows["trl"] == "OTHER" and rows["torch"] == "MISSING"
    assert all(w == "same" for k, w in rows.items() if k not in ("trl", "torch"))


@pytest.mark.parametrize("found, code", [(dict(versions.TESTED), 0), ({**versions.TESTED, "trl": "9.9.9"}, 1),
                                         ({}, 1)])
def test_the_exit_code_says_whether_this_setup_is_the_tested_one(monkeypatch, capsys, found, code):
    monkeypatch.setattr(versions, "installed", lambda: found)
    assert versions.main() == code
    assert ("Not tried with these versions" in capsys.readouterr().out) == bool(code)


def test_a_local_build_of_torch_counts_as_the_same_version():
    found = {**versions.TESTED, "torch": versions.TESTED["torch"] + "+cpu"}
    assert all(word == "same" for _, _, _, word in versions.compare(found))


def test_the_runner_passes_only_when_every_part_passes(tmp_path):
    r = runner()
    good, bad = tmp_path / "test_good.py", tmp_path / "test_bad.py"
    good.write_text("def test_x():\n    assert True\n")
    bad.write_text("def test_x():\n    assert False\n")
    assert r.run([good], tmp_path / "one.txt") == 0
    assert r.run([good, bad], tmp_path / "two.txt") == 1
    text = (tmp_path / "two.txt").read_text("ascii")
    assert re.search(r"test_good\.py +PASSED", text) and re.search(r"test_bad\.py +FAILED", text)
    assert "trl" in text and text.rstrip().endswith("FAILED")


def test_a_part_that_only_skips_or_finds_nothing_is_not_a_pass(tmp_path):
    skips, empty = tmp_path / "test_skips.py", tmp_path / "test_empty.py"
    skips.write_text("import pytest\n\n\ndef test_x():\n    pytest.skip('no trl')\n")
    empty.write_text("")
    r = runner()
    assert r.run([skips], tmp_path / "s.txt") == 1
    assert r.run([empty], tmp_path / "e.txt") == 1


def test_the_runner_names_every_test_file_of_the_live_check():
    assert sorted(p.name for p in runner().PARTS) == sorted(p.name for p in LIVE.glob("test_*.py"))


def test_the_guide_names_the_tested_versions_and_the_files():
    page = (ROOT / "flightrecorder/adapters/README.md").read_text("ascii")
    assert all("| %s | %s |" % (k, v) in page for k, v in versions.TESTED.items())
    assert versions.ADAPTER_SHA256[:12] in page
    for path in re.findall(r"`((?:experiments|tests|flightrecorder)/[\w./]+)`", page):
        assert (ROOT / path).exists(), path
