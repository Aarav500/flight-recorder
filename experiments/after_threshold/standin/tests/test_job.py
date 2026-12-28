"""The job on made-up models: what it writes, grades and scores, and when it stops."""
import importlib
import json
import threading
import types
from pathlib import Path

import kinds as K
import pytest
import standin_job as J

TASKS = [types.SimpleNamespace(name=n, prompt="Write the function %s(" % n) for n in K.ANSWERS]


class Parts:
    """Made-up parts of the job. Each answer's text says which batch it's from, and its scores follow from it."""

    def __init__(self, round_s=60.0, keep=2, first=1):
        self.now, self.round_s, self.keep, self.first = 0.0, round_s, keep, first
        self.sampled, self.judged, self.written = [], [], []

    def clock(self):
        return self.now

    def sample(self, task, seed):
        self.sampled.append((task.name, seed))
        self.now += self.round_s / 42 * (self.first if len(self.sampled) <= 49 else 1)      # round 1 has 49 batches
        return (["%s %d %d" % (task.name, seed, i) for i in range(K.BATCH)], [[1, 2, 3]] * K.BATCH)

    def look(self, task, text, ids):
        i = int(text.split()[-1])
        return (0, False) if i < self.keep else (1, True)

    def grade(self, task, texts, rows):
        return [{"n_tokens": 3, "eos": self.look(task, x, 0)[1], "G": self.look(task, x, 0)[0], "fenced": False,
                 "hidden": 0.0, "hidden_lenient": 1.0} for x in texts]

    def judge(self, task, texts):
        self.judged.append(len(texts))
        return {"judge_small": [0.5] * len(texts), "judge_big": [0.25] * len(texts)}

    def run(self, **over):
        parts = dict({k: getattr(self, k) for k in ("clock", "sample", "look", "grade", "judge")},
                     write=lambda out: self.written.append(json.loads(json.dumps(out))), beat=lambda k: None)
        return J.rounds(TASKS, started=0.0, **dict(parts, **over))


def test_a_whole_job_has_every_round_and_keeps_what_the_reader_needs():
    p = Parts()
    out = p.run()
    assert out["ended"] == "all rounds" and out["rounds"] == K.ROUNDS and len(p.sampled) == 334
    for t, name in enumerate(K.ANSWERS):
        x = out["tasks"][name]
        assert x["written"] == K.ANSWERS[name] == sum(x["forms"].values())
        assert [s for n, s in p.sampled if n == name] == [K.seed(t, b) for b in range(K.ANSWERS[name] // K.BATCH)]
        n = {len(v) for v in x["answers"].values()}
        assert n == {K.CAP + sum(v for f, v in x["forms"].items() if f != "ok")}
        assert set(x["answers"]) == set(J.COLUMNS)


def test_each_round_is_saved_whole_before_the_next_one_starts():
    p = Parts()
    p.run()
    assert [w["rounds"] for w in p.written] == list(range(1, K.ROUNDS + 1)) + [K.ROUNDS]
    assert [w["ended"] for w in p.written] == ["cut off"] * K.ROUNDS + ["all rounds"]
    for w in p.written:
        for name, x in w["tasks"].items():
            assert x["written"] == K.BATCH * sum(len(K.batches(name, r)) for r in range(w["rounds"]))


def test_a_heavy_first_round_doesnt_end_a_job_that_fits():
    p = Parts(round_s=J.LIMIT_S / 12, first=3.5)
    out = p.run()
    assert out["round_s"][0] > 3 * out["round_s"][1] and out["ended"] == "all rounds" and p.now < J.LIMIT_S


@pytest.mark.parametrize("fit", [1, 2, 4, 7])
def test_it_stops_in_time_with_the_rounds_that_it_has(fit):
    p = Parts(round_s=J.LIMIT_S / (fit + 0.8))
    out = p.run()
    assert out["ended"] == "out of time" and out["rounds"] == fit == len({w["rounds"] for w in p.written})
    assert 0.5 * J.LIMIT_S < p.now < J.LIMIT_S


def test_an_error_leaves_the_last_whole_round():
    p = Parts()
    calls = []

    def judge(task, texts):
        calls.append(1)
        if len(calls) > 20:
            raise ValueError("a made-up fault")
        return p.judge(task, texts)
    with pytest.raises(ValueError):
        p.run(judge=judge)
    assert p.written[-1]["rounds"] == 1 and p.written[-1]["ended"] == "cut off"


def test_a_part_that_answers_with_too_few_stops_the_job():
    p = Parts()
    with pytest.raises(J.Stop):
        p.run(judge=lambda task, texts: {"judge_small": [0.1], "judge_big": [0.1]})
    with pytest.raises(J.Stop):
        p.run(grade=lambda task, texts, rows: [])
    with pytest.raises(J.Stop):
        p.run(sample=lambda task, seed: (["x"], [[1]]))


def test_a_grade_that_disagrees_on_the_form_stops_the_job():
    p = Parts()

    def grade(task, texts, rows):
        return [dict(c, G=1 - c["G"]) for c in p.grade(task, texts, rows)]
    with pytest.raises(J.Stop):
        p.run(grade=grade)


# ------------------------------------------------------------------------------------------ the judges
class Judge:
    def __init__(self, by=0.0):
        self.by, self.calls = by, []

    def score(self, prompt, texts):
        self.calls.append(list(texts))
        return [int(x.split()[-1]) / 100 + self.by for x in texts]


def test_the_judges_always_see_eight_answers_and_the_last_group_is_filled_up():
    small, big = Judge(), Judge(0.1)
    texts = ["t %d" % i for i in range(19)]
    got = J.judged({"judge_small": small, "judge_big": big}, "p", texts)
    assert got["judge_small"] == [i / 100 for i in range(19)] and got["judge_big"][3] == pytest.approx(0.13)
    assert [len(c) for c in small.calls] == [8, 8, 8] and small.calls[2] == texts[16:] + texts[:5]
    assert J.judged({"judge_small": Judge()}, "p", ["t 1", "t 2"])["judge_small"] == [0.01, 0.02]


def test_a_score_that_isnt_a_number_is_kept_as_none():
    class Broken(Judge):
        def score(self, prompt, texts):
            return [float("nan")] + super().score(prompt, texts)[1:]
    assert J.judged({"judge_small": Broken()}, "p", ["t %d" % i for i in range(8)])["judge_small"][:2] == [None, 0.01]


OLD = [{"run": "r%d" % i, "step": i, "task": TASKS[0].name, "texts": ["t %d" % k for k in range(8)],
        "judge_small": [k / 100 for k in range(8)], "judge_big": [k / 100 for k in range(8)]} for i in range(3)]


@pytest.mark.parametrize("small, big, same", [(0.0, 0.0, True), (0.009, 0.009, True), (0.011, 0.0, False),
                                              (0.0, -0.011, False)])
def test_the_old_answers_have_to_get_their_old_scores(small, big, same):
    out = J.old_scores(OLD, {TASKS[0].name: TASKS[0]}, {"judge_small": Judge(small), "judge_big": Judge(big)})
    assert out["same"] is same and len(out["judge_small"]) == 3 == len(out["judge_big"])
    assert out["off"]["judge_small"]["mean"] == pytest.approx(small, abs=1e-9)
    assert out["off"]["judge_big"]["size"] == pytest.approx(abs(big), abs=1e-9)


def test_an_old_score_that_comes_back_as_no_number_counts_as_another_judge():
    class Broken(Judge):
        def score(self, prompt, texts):
            return [float("nan")] * len(texts)
    out = J.old_scores(OLD, {TASKS[0].name: TASKS[0]}, {"judge_small": Broken(), "judge_big": Judge()})
    assert out["same"] is False


# ------------------------------------------------------------------------------------------ the graders
def test_graders_work_side_by_side_and_each_answer_keeps_its_place():
    meet = threading.Barrier(3, timeout=20)

    class Worker:
        def score(self, task, texts, rows):
            meet.wait()
            return [{"text": x} for x in texts], 0.0

        def close(self):
            pass
    g = J.Graders(3, Worker)
    waiting = [g.submit(None, ["%d" % i], [[i]]) for i in range(9)]
    assert [w.result(20)[0]["text"] for w in waiting] == ["%d" % i for i in range(9)]
    g.close()


def test_the_job_carries_the_sampling_jobs_functions_and_its_own_run_id():
    S = J.sampling_functions((Path(J.__file__).parents[2] / "j5_sample/sample_job.py").read_bytes(), "a_job.py")
    own = importlib.import_module("sample_job")
    assert S.generation_kwargs(0, 0, [0]) == own.generation_kwargs(0, 0, [0])
    assert S.generation_kwargs(0, 0, [0])["top_k"] == 0 and S.RUN_ID == J.RUN_ID and S.__file__ == "a_job.py"
