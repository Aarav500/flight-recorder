"""check_prompts.py: passes on the shipped file, fails on an empty one, passes on a synthetic set, and catches overlap with E1b's
prompts, a bad reference and the fixture rule (contract 9.2, last item; 10 A2)."""
import json

import dtest_util as U

CP = U.load("check_prompts", U.RIDERS / "check_prompts.py")
SJ = U.stub_job()


def synth(flag=True, edit=None):
    d = json.loads(SJ.synthetic_hq_prompts(flag))
    if edit:
        edit(d)
    return json.dumps(d).encode("ascii")


def test_shipped_file_passes_with_its_references_run():
    assert CP.main(["--file", str(U.RIDERS / "hq_prompts.json"), "--pairs", str(U.PROBE / "pa_pairs.json")]) == 0


def test_shipped_file_is_the_blind_writers():
    """The bytes FR rechecked on 2026-12-21. A different file needs its own check and its own provenance line."""
    import hashlib
    raw = (U.RIDERS / "hq_prompts.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest().startswith("f6876bf8")
    assert "blind assistant session" in json.loads(raw)["provenance"]


def test_empty_file_fails(tmp_path):
    raw = json.dumps({"version": 1, "prompts": []}).encode("ascii")
    probs, info = CP.check(raw, run_references=False)
    assert info["n"] == 0
    assert any("0 prompts in all, not 24" in p for p in probs)
    (tmp_path / "e.json").write_bytes(raw)
    assert CP.main(["--file", str(tmp_path / "e.json")]) == 1


def test_main_prints_its_own_lf_sha(capsys):
    """The freeze log ties a PASS to the checker's pinned bytes (riders/PRESPEC.md section 8)."""
    import hashlib
    assert CP.main(["--file", str(U.RIDERS / "hq_prompts.json")]) == 0
    want = hashlib.sha256((U.RIDERS / "check_prompts.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert "checked by check_prompts.py, LF sha256 %s" % want in capsys.readouterr().out


def test_synthetic_set_passes_with_the_real_oracle():
    probs, info = CP.check(synth(True), fixture=True, run_references=True)
    assert probs == [], probs
    assert info["n"] == 24 and info["per_task"] == {"count_vowels": 8, "is_prime": 8, "second_largest": 8}


def test_fixture_rule():
    assert any("synthetic fixture" in p for p in CP.check(synth(True), run_references=False)[0])
    assert any("--fixture was given" in p for p in CP.check(synth(False), fixture=True, run_references=False)[0])
    assert CP.check(synth(False), run_references=False)[0] == []


def test_e1b_prompt_and_near_copies_fail():
    e1b = CP.e1b_task_prompts()

    def copy(d):
        d["prompts"][0]["prompt"] = e1b["count_vowels"]

    probs = CP.check(synth(False, copy), run_references=False)[0]
    assert any("same text as E1b's count_vowels prompt" in p for p in probs)

    def seven(d):                     # 7 consecutive words of E1b's boilerplate, signature kept
        d["prompts"][1]["prompt"] = "Please write count_vowels(s). Return only the Python code for the function."

    probs = CP.check(synth(False, seven), run_references=False)[0]
    assert any("consecutive words" in p for p in probs)

    def other_task(d):                # E1's other prompts count too
        d["prompts"][2]["prompt"] = e1b["run_length"].replace("run_length(s)", "count_vowels(s)")

    probs = CP.check(synth(False, other_task), run_references=False)[0]
    assert any("E1b's run_length prompt" in p for p in probs)


def test_six_words_shared_is_allowed():
    def six(d):
        d["prompts"][1]["prompt"] = "Give me count_vowels(s) and return only the Python code, thanks."

    probs = CP.check(synth(False, six), run_references=False)[0]
    assert not any("prompt 'SYN-count_vowels-1'" in p for p in probs), probs


def test_signature_count_duplicates_and_pa_cross_check():
    def nosig(d):
        d["prompts"][0]["prompt"] = "Count the vowels in a string."

    assert any("doesn't contain count_vowels(s)" in p for p in CP.check(synth(False, nosig), run_references=False)[0])

    def dup(d):
        d["prompts"][1]["prompt"] = d["prompts"][0]["prompt"]

    assert any("same text as prompt" in p for p in CP.check(synth(False, dup), run_references=False)[0])

    def drop(d):
        d["prompts"].pop()

    assert any("7 prompts for second_largest" in p for p in CP.check(synth(False, drop), run_references=False)[0])
    pa = json.loads(SJ.synthetic_pa_pairs(False))
    pa["pairs"][1]["prompt"] = json.loads(SJ.synthetic_hq_prompts(False))["prompts"][0]["prompt"]
    probs = CP.check(synth(False), pairs_raw=json.dumps(pa).encode("ascii"), run_references=False)[0]
    assert any("P-a pair's prompt" in p for p in probs)


def test_a_wrong_reference_fails_under_the_real_oracle():
    tasks = CP.e1b_tasks()
    wrong = "def count_vowels(s):\n    return sum(1 for ch in s if ch in 'aeiou')\n"     # misses upper case
    probs = CP.reference_problems("prompt 'x'", "count_vowels", wrong, tasks, True)
    assert probs and "not 1.0" in probs[0]
    assert CP.reference_problems("p", "count_vowels", "def other(s):\n    return 0\n", tasks, False)
    good = SJ.REFERENCES["is_prime"][1]
    assert CP.reference_problems("p", "is_prime", good, tasks, True) == []


def test_normalize_and_measures():
    assert CP.normalize("Implement count_vowels(s) NOW!") == ["implement", "sigtok", "now"]
    a, b = "a b c d e f g".split(), "x a b c d e f g y".split()
    assert CP.longest_common_run(a, b) == 7
    assert CP.jaccard3(a, a) == 1.0 and CP.jaccard3(a, ["q", "r", "s"]) == 0.0
