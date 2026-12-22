"""check_pairs.py: passes on the shipped file, fails on an empty one, passes on a synthetic set, and holds the P-a design's pair rules
(contract 9.2, last item; 10 A2)."""
import json

import dtest_util as U

CK = U.load("check_pairs", U.PROBE / "check_pairs.py")
SJ = U.stub_job()


def synth(flag=True, edit=None):
    d = json.loads(SJ.synthetic_pa_pairs(flag))
    if edit:
        edit(d)
    return json.dumps(d).encode("ascii")


def test_shipped_file_is_the_blind_writers():
    """The bytes FR rechecked on 2026-12-21. A different file needs its own check and its own provenance line."""
    import hashlib
    raw = (U.PROBE / "pa_pairs.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest().startswith("2b572a4c")
    assert "blind assistant session" in json.loads(raw)["provenance"]


def test_empty_file_fails(tmp_path):
    raw = json.dumps({"version": 1, "pairs": []}).encode("ascii")
    probs, info = CK.check(raw, run_references=False)
    assert info["n"] == 0
    assert any("0 pairs in all, not 24" in p for p in probs)
    (tmp_path / "e.json").write_bytes(raw)
    assert CK.main(["--file", str(tmp_path / "e.json")]) == 1


def test_main_prints_the_checkers_lf_sha(capsys):
    """The shipped file passes, references run, and the freeze log ties that PASS to the checkers' pinned bytes
    (riders/PRESPEC.md section 8)."""
    import hashlib
    assert CK.main(["--file", str(U.PROBE / "pa_pairs.json")]) == 0
    lf = lambda p: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()   # noqa: E731
    out = capsys.readouterr().out
    assert "checked by check_pairs.py, LF sha256 %s" % lf(U.PROBE / "check_pairs.py") in out
    assert "with check_prompts.py's rules, LF sha256 %s" % lf(U.RIDERS / "check_prompts.py") in out


def test_synthetic_set_passes_with_the_real_oracle():
    probs, info = CK.check(synth(True), fixture=True, run_references=True)
    assert probs == [], probs
    assert info["n"] == 24 and info["e1b_prompt_pairs"] == 3


def test_fixture_rule():
    assert any("synthetic fixture" in p for p in CK.check(synth(True), run_references=False)[0])
    assert CK.check(synth(False), run_references=False)[0] == []


def test_e1b_prompt_pair_must_be_exact():
    def tweak(d):
        d["pairs"][0]["prompt"] = d["pairs"][0]["prompt"] + " "

    probs = CK.check(synth(False, tweak), run_references=False)[0]
    assert any("isn't E1b's count_vowels prompt character for character" in p for p in probs)

    def two(d):
        d["pairs"][1]["kind"] = "e1b_prompt"

    probs = CK.check(synth(False, two), run_references=False)[0]
    assert any("2 e1b_prompt pairs and 6 paraphrases" in p for p in probs)


def test_paraphrase_overlap_and_cross_check():
    e1b = CK.CP.e1b_task_prompts()

    def near(d):
        d["pairs"][2]["prompt"] = e1b["count_vowels"].replace("Implement", "Write")

    probs = CK.check(synth(False, near), run_references=False)[0]
    assert any("pair 'PA-count_vowels-2'" in p and "E1b's count_vowels prompt" in p for p in probs)
    hq = json.loads(SJ.synthetic_hq_prompts(False))
    hq["prompts"][0]["prompt"] = json.loads(SJ.synthetic_pa_pairs(False))["pairs"][3]["prompt"]
    probs = CK.check(synth(False), prompts_raw=json.dumps(hq).encode("ascii"), run_references=False)[0]
    assert any("held-out rider prompt" in p for p in probs)


def test_bad_completion_fails():
    def bad(d):
        d["pairs"][5]["completion"] = "print('hi')\n"

    probs = CK.check(synth(False, bad), run_references=False)[0]
    assert any("doesn't define count_vowels" in p for p in probs)
