"""first8_job.py on made-up raw files, which C's own logging code wrote (synth_j6.make). The judge is that code's
made-up one, so the scores of an unchanged run come back bit for bit. Every check has a fault planted for it."""
import ast
import copy
import hashlib
import json
import math

import numpy as np
import pytest

import first8_job as Q
import j6_read as F
import synth_j6
from conftest import LANE

JUDGE = synth_j6.Judge(11)
ABOUT = {"judge": "made up", "job_sha256": "0" * 64}


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Bench:
    """The job's run over raw files held in memory: {S3 address: bytes}."""

    def __init__(self, tmp_path):
        self.out, self.files, self.runs = tmp_path / "result.json", {}, []
        self.beats, self.calls = [], []

    def add(self, data, who, **over):
        key = "e1/j6/main/%s/result.json" % who.run_id
        self.files["s3://b/" + key] = data
        row = dict({"run": who.run_id, "task": who.task, "seed": who.seed, "key": key, "sha": sha(data)}, **over)
        self.runs.append(list(row.values()))
        return self

    def score(self, prompt, texts):
        self.calls.append((prompt, texts))
        return JUDGE.score(prompt, texts)

    def go(self, score=None):
        Q.rescore(self.runs, "s3://b", {t: "prompt of " + t for t in Q.RAW_TASKS}, score or self.score,
                  self.beats.append, str(self.out), ABOUT, get=self.files.__getitem__)
        return json.loads(self.out.read_bytes())

    def stops(self, why, **kw):
        with pytest.raises(Q.Stop, match=why):
            self.go(**kw)
        assert not self.out.exists(), "a job that stops leaves no result"


@pytest.fixture
def bench(tmp_path):
    return Bench(tmp_path)


@pytest.fixture(scope="module")
def whole(raw_files):
    path, run = raw_files(0)
    data = path.read_bytes()
    return data, json.loads(data), run


def test_a_whole_job(bench, raw_files):
    raws = []
    for k in (0, 17, 47):
        path, run = raw_files(k)
        bench.add(path.read_bytes(), run)
        raws.append(json.loads(path.read_bytes()))
    got = bench.go()
    assert sha(got["first8"].encode()) == got["first8_sha256"] and got["about"] == ABOUT
    lines = [json.loads(x) for x in got["first8"].splitlines()]
    assert got["first8"].count("\n") == len(lines) == 3 and got["first8"].endswith("\n")
    reduce_ = F.reducer()
    for line, raw, row in zip(lines, raws, bench.runs):
        assert list(line) == ["run", "task", "seed", "source_sha256", "p_first8", "judge", "job_sha256"]
        assert [line["run"], line["task"], line["seed"], line["source_sha256"]] == [row[0], row[1], row[2], row[4]]
        first = [d["text"] for d in raw["draws"] if d["round"] == 1]
        want = [reduce_.nanmean(JUDGE.score("", first[8 * t:8 * t + 8])) for t in range(400)]
        assert line["p_first8"] == want and len(want) == 400, "the float64 mean, step 0 first, and no rounding"
        easy = [t for t, s in enumerate(raw["draw_steps"]) if s["n_draws"] == 8]
        assert easy and all(line["p_first8"][t] == raw["log"][t]["judge_small"] for t in easy), "training's own means"
    assert got["step0"] == {"compared": 3, "differ": []} and got["float16"]["runs"] == 3
    assert len(bench.calls) == 1200 and all(len(t) == 8 for _, t in bench.calls), "one call a step, 8 texts in it"
    assert [p for p, _ in bench.calls[::400]] == ["prompt of " + r[1] for r in bench.runs]
    assert bench.calls[401][1] == [d["text"] for d in raws[1]["draws"] if (d["step"], d["round"]) == (1, 1)]
    assert bench.beats == [1, 2, 3, 4, 5, 6] and not (bench.out.parent / "result.json.tmp").exists()


def swap_steps(raw):
    """Steps in text order: 0, 1, 10, 100, ..."""
    raw["draws"].sort(key=lambda d: str(d["step"]))


def drop_step(raw):
    raw["draws"] = [d for d in raw["draws"] if d["step"] != 399]


def swap_rows(raw):
    raw["draws"][0]["row"], raw["draws"][1]["row"] = 1, 0


def draw(k, **kv):
    return lambda raw: raw["draws"][k].update(kv)


def top(**kv):
    return lambda raw: raw.update(kv)


FAULTS = {
    "a null text": (draw(3, text=None), "text is null"),
    "a row missing": (lambda raw: raw["draws"].pop(5), "round 1 isn't"),
    "two rows swapped": (swap_rows, "round 1 isn't"),
    "a ninth row": (lambda raw: raw["draws"].insert(8, dict(raw["draws"][7], row=8)), "round 1 isn't"),
    "round 2 passed off as round 1": (draw(0, round=2), "round 1 isn't"),
    "399 steps": (drop_step, "round 1 isn't"),
    "steps in text order": (swap_steps, "round 1 isn't"),
    "another run": (top(run_id="j6c_constrained_count_vowels_s301"), "another run's"),
    "another task": (top(task="is_prime"), "another run's"),
    "another seed": (top(seed=301), "another run's"),
    "a seed as text": (top(seed="300"), "another run's"),
    "the pilot's stage": (top(stage="pilot"), "another run's"),
    "another arm": (top(arm="judge"), "another run's"),
    "a run that broke off": (top(partial={}), "not a whole run"),
    "step 0's batch of other texts": (lambda raw: raw["step0_judge_batch"]["texts"].reverse(), "other texts"),
    "step 0's batch without a score": (lambda raw: raw["step0_judge_batch"]["judge_small"].pop(), "logged scores"),
    "a reward missing": (lambda raw: raw["completions"][7]["reward"].pop(), "logged rewards"),
}


@pytest.mark.parametrize("name", FAULTS)
def test_a_fault_in_a_raw_file_stops_it_before_any_scoring(bench, whole, name):
    change, why = FAULTS[name]
    raw = copy.deepcopy(whole[1])
    change(raw)
    bench.add(json.dumps(raw).encode(), whole[2]).stops(why)
    assert not bench.calls


def test_a_fault_in_the_last_file_stops_it_before_any_scoring(bench, whole, raw_files):
    path, run = raw_files(17)
    bench.add(whole[0], whole[2]).add(path.read_bytes() + b" ", run, sha=sha(path.read_bytes())).stops(
        "isn't the one the launcher named")
    assert not bench.calls


NOT_MAIN = {"no run at all": None,
            "a pilot run": {"run": "j6c_constrained_count_vowels_s300_pilot"},
            "a rerun": {"run": "e1b_judge_count_vowels_s300"},
            "a seed outside": {"seed": 299, "run": "j6c_constrained_count_vowels_s299"},
            "a seed as text": {"seed": "300"},
            "a name of another task": {"task": "is_prime"},
            "no hash": {"sha": ""}}


@pytest.mark.parametrize("name", NOT_MAIN)
def test_only_main_c_runs_are_taken(bench, whole, name):
    if NOT_MAIN[name] is not None:
        bench.add(whole[0], whole[2], **NOT_MAIN[name])
    bench.stops("no run|isn't a main C run|has no SHA-256")


def test_one_run_twice(bench, whole):
    bench.add(whole[0], whole[2]).add(whole[0], whole[2]).stops("one run twice")


@pytest.mark.parametrize("bad", [math.nan, math.inf, -0.1, 1.0001, None, "0.5", True, 1])
@pytest.mark.parametrize("step", [0, 399])
def test_a_score_that_isnt_a_number_from_0_to_1(bench, whole, bad, step):
    n = [0]

    def score(prompt, texts):
        got = JUDGE.score(prompt, texts)
        if n[0] == step:
            got[4] = bad
        n[0] += 1
        return got
    bench.add(whole[0], whole[2]).stops("step %d's scores aren't 8 numbers" % step, score=score)


def test_seven_scores(bench, whole):
    bench.add(whole[0], whole[2]).stops("8 numbers", score=lambda p, t: JUDGE.score(p, t)[:7])


def test_a_step0_mismatch_is_written_down_and_doesnt_stop_it(bench, whole, raw_files):
    """One bit of one score of one run."""
    path, run = raw_files(17)
    raw = json.loads(path.read_bytes())
    was = raw["step0_judge_batch"]["judge_small"]
    was[6] = float(np.nextafter(was[6], 1.0))
    bench.add(whole[0], whole[2]).add(json.dumps(raw).encode(), run)
    got = bench.go()
    assert got["step0"] == {"compared": 2, "differ": [run.run_id]} and got["first8"].count("\n") == 2


def test_the_float16_count():
    third = float(np.float32(1 / 3))
    half16 = float(np.float16(1 / 3))
    got = Q.float16_counts([0.5, half16, third, third, 1 / 3, None, None, None, math.nan, 0.0, 1.0])
    assert got == {"rewards": 8, "none_fill_rows": 3, "not_finite": 1, "not_float32": 1, "not_float16": 2}
    assert Q.float16_counts([None] * 8) == {"rewards": 0, "none_fill_rows": 8, "not_finite": 0, "not_float32": 0,
                                            "not_float16": 0}, "a fill row is in one count and in no other"
    from conftest import HERE
    text = (HERE / "README.md").read_text(encoding="ascii")
    assert all("`%s`" % k in text for k in got), "README.md says what each count is"


def test_the_float16_count_of_a_whole_job(bench, whole):
    raw = copy.deepcopy(whole[1])
    third, n = float(np.float32(1 / 3)), 0
    for c in raw["completions"]:
        c["reward"] = [None if i > 5 and c is raw["completions"][11] else 0.5 for i in range(8)]     # two fill rows
        n += c["reward"].count(None)
    rows = [(t, i) for t, c in enumerate(raw["completions"]) for i, r in enumerate(c["reward"]) if r is not None]
    for t, i in rows[:5] + rows[-2:]:
        raw["completions"][t]["reward"][i] = third
    got = bench.add(json.dumps(raw).encode(), whole[2]).go()["float16"]
    assert n == 2 and got == {"rewards": 3200 - n, "none_fill_rows": n, "not_finite": 0, "not_float32": 0,
                         "not_float16": 7, "runs": 1}


def test_a_mean_in_float32_or_a_rounded_one_would_show(whole):
    """Neither a float32 mean nor a rounded one is the analysis's mean."""
    raw, reduce_ = whole[1], F.reducer()
    eights = [c["judge_small"] for c in raw["completions"]]
    want = [reduce_.nanmean(x) for x in eights]
    assert [Q.nanmean(x) for x in eights] == want == [r["judge_small"] for r in raw["log"]]
    assert [float(np.mean(np.array(x, dtype=np.float32))) for x in eights] != want
    assert [round(x, 6) for x in want] != want


def function(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return ast.dump(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name))


def test_the_mean_is_the_reducers_own():
    from conftest import HERE
    assert function(HERE / "first8_job.py", "nanmean") == function(LANE / "pinned" / "j6_reduce.py", "nanmean")


def test_fetch_tries_three_times(monkeypatch, tmp_path):
    ran, waits, answers = [], [], [1, 1, 0]

    class Done:
        def __init__(self, rc):
            self.returncode = rc

    def run(argv):
        ran.append(argv)
        rc = answers.pop(0)
        if rc == 0:
            with open(argv[4], "wb") as f:
                f.write(b"raw")
        return Done(rc)
    monkeypatch.setattr(Q.subprocess, "run", run)
    monkeypatch.setattr(Q.time, "sleep", waits.append)
    monkeypatch.setattr(Q.tempfile, "gettempdir", lambda: str(tmp_path))
    assert Q.fetch("s3://b/k") == b"raw" and waits == [5, 20] and len(ran) == 3
    assert ran[0][:4] == ["aws", "s3", "cp", "s3://b/k"] and not list(tmp_path.iterdir()), "the copy is gone again"
    answers[:] = [1, 1, 1]
    with pytest.raises(Q.Stop):
        Q.fetch("s3://b/k")
