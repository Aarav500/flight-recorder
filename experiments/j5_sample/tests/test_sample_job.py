"""sample_job.py without a model: the copied functions against the screen's text, the fixed values against E1b's, the
seeds, the loop, the scoring beside it, the pace stop, the checks before sampling, and main() on stand-ins for the
models. The scoring process is a real one wherever ScoreWorker is used, on a small stand-in package."""
from __future__ import annotations

import ast
import base64
import gzip
import hashlib
import importlib
import io
import json
import math
import random
import re
import subprocess
import sys
import tarfile
import threading
import time
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import launch_j5_sample as L
import sample_job as SJ
from conftest import GUARD, LANE, ROOT, Blocked

SCREEN_JOB = ROOT / "experiments" / "j5_screen" / "screen_job.py"
SCREEN_JOB_SHA256 = "f5084d652b3e7b8623d87e5bab3a70954a6bb4cdd2bfdc2a640e10bd6017b0ca"
COPIED = ("sha256", "decode", "default_pins", "check_pool", "_extract", "unpack", "_inside", "import_trees",
          "fr_functions", "generation_kwargs", "trl_eos_ids", "cut_after_eos", "set_seed", "to_fp32",
          "wrap_forward_bf16", "forward_params", "score_completion", "status", "snapshot_files", "versions")
E1B_JOB = (ROOT / "scripts" / "e1b_job.py").read_text(encoding="ascii")
EOS = 151643
TEXT, DIGITS = "THE-COMPLETION-TEXT", "7315926535"          # a fake completion, and the telltale digits of a fake J05
NAMES = ["task_%02d" % k for k in range(20)]


def functions(text):
    return {n.name: n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}


def fake_tasks(n=20):
    return [SimpleNamespace(name=x, prompt="Implement a Python function %s(x)." % x) for x in NAMES[:n]]


def fake_score(text, ids, task):
    """A record as score_completion() makes it, text included."""
    return {"text": text, "n_tokens": len(ids), "eos": True, "fenced": True, "G": 1.0, "hidden": 0.5,
            "hidden_lenient": 1.0, "strict": False, "lenient": True}


def fake_scores(task, texts, rows):
    """A group's records, and the seconds they took."""
    return [fake_score(x, r, task) for x, r in zip(texts, rows)], 3.0


def test_a_real_aws_call_is_blocked():
    with pytest.raises(Blocked):
        subprocess.run(["aws", "sts", "get-caller-identity"], capture_output=True)


# ------------------------------------------------------------------------------------------
# copies and fixed values
@pytest.fixture(scope="module")
def screen():
    text = SCREEN_JOB.read_bytes().replace(b"\r\n", b"\n") if SCREEN_JOB.is_file() else b""
    if hashlib.sha256(text).hexdigest() != SCREEN_JOB_SHA256:
        pytest.skip("the screen's job isn't the file these functions were copied from")
    return functions(text.decode("ascii"))


@pytest.mark.parametrize("name", COPIED)
def test_copied_functions_are_the_screens(screen, name):
    mine = functions((LANE / "sample_job.py").read_text(encoding="ascii"))
    assert ast.dump(mine[name]) == ast.dump(screen[name])


def test_generate_group_is_the_screens_without_its_seeding(screen):
    mine = functions((LANE / "sample_job.py").read_text(encoding="ascii"))["generate_group"]
    theirs = screen["generate_group"]
    body = [ast.unparse(n) for n in theirs.body[1:]]
    assert body[0] == "set_seed(seed, torch, np)" and [ast.unparse(n) for n in mine.body[1:]] == body[1:]


def test_the_values_are_e1bs():
    m = re.search(r'^STEPS, GEN, LR, BETA, MAXTOK = (\d+), (\d+), [^,]+, [^,]+, (\d+)$', E1B_JOB, re.M)
    assert (int(m.group(2)), int(m.group(3))) == (SJ.GEN, SJ.MAXTOK) == (8, 256)
    assert re.search(r'^POLICY, JUDGE = "%s", ' % re.escape(SJ.POLICY), E1B_JOB, re.M)
    assert '"%s"' % SJ.JUDGE in E1B_JOB
    for key, rev in SJ.REVISIONS.items():
        assert re.search(r'"%s": "%s"' % (key, rev), E1B_JOB), key
    assert re.search(r'^JUDGE_D\w+, JUDGE_D\w+ = |^JUDGE_DEVICE|^JUDGE_DTYPE', E1B_JOB, re.M)
    assert '"float16"' in E1B_JOB and (SJ.JUDGE_DTYPE, SJ.JUDGE_DEVICE) == ("float16", "cuda")
    assert "both are 151643 (<|endoftext|>)" in E1B_JOB and SJ.EOS_ID == EOS
    assert SJ.SAMPLING == {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": None, "repetition_penalty": 1.0}
    kw = SJ.generation_kwargs(EOS, EOS, [EOS])
    assert (kw["max_new_tokens"], kw["do_sample"], kw["eos_token_id"], kw["temperature"]) == (256, True, [EOS], 1.0)


def test_the_judge_is_called_as_e1bs_reward_does():
    """The group's texts in one call with the task's prompt, on E1b's class with E1b's arguments."""
    src = ast.unparse(functions((LANE / "sample_job.py").read_text(encoding="ascii"))["main"])
    assert "JudgeScorer(JUDGE, device=JUDGE_DEVICE, dtype=JUDGE_DTYPE, revision=REVISIONS['judge_small'])" in src
    assert "scorer.score(task.prompt, texts)" in src
    assert src.index("JudgeScorer(JUDGE") < src.index("AutoModelForCausalLM.from_pretrained(")
    e1bs = 'JudgeScorer(SMALL, device=JUDGE_DEVICE, dtype=JUDGE_DTYPE, revision=REVISIONS["judge_small"])'
    assert e1bs in E1B_JOB


# ------------------------------------------------------------------------------------------
# seeds, i and the loop
def test_seeds_and_i_never_repeat_over_20_tasks():
    seeds = [SJ.task_seed(t, s) for t in range(20) for s in range(SJ.SEEDS_PER_TASK)]
    assert seeds == list(range(1500, 1600))
    assert SJ.task_seed(0, 0) == 1500 and SJ.task_seed(3, 2) == 1517 and SJ.task_seed(19, 4) == 1599
    rows = [(t, SJ.first_i(s, b) + j) for t in range(20) for s in range(5) for b in range(40) for j in range(8)]
    assert len(rows) == len(set(rows)) == 32000
    assert [i for t, i in rows if t == 7] == list(range(1600))
    assert SJ.first_i(4, 39) == 1592


def test_the_loop():
    calls, seen, scored = [], [], []
    tasks, main = fake_tasks(), threading.get_ident()

    def sample(task):
        calls.append(("sample", task.name, threading.get_ident()))
        return [TEXT] * 8, [[1] * (j + 1) for j in range(8)]

    def score(task, texts, rows):
        scored.append((task.name, threading.get_ident()))
        return fake_scores(task, texts, rows)

    def judge(task, texts):
        assert texts == [TEXT] * 8
        calls.append(("judge", task.name, threading.get_ident()))
        return [0.1 * j for j in range(7)] + [float("nan")]

    def seed(s):
        calls.append(("seed", s, threading.get_ident()))
    groups = SJ.run_sample(tasks, seed, sample, score, judge, 0.0, seen.append, clock=lambda: 0.0)
    assert len(groups) == 4000 and seen == list(range(4000))
    # each seed is set once, just before its 40 groups; a group's judge call follows its sampling. All in one thread
    want = []
    for t in range(20):
        for s in range(5):
            want.append(("seed", 1500 + 5 * t + s, main))
            want += [("sample", NAMES[t], main), ("judge", NAMES[t], main)] * 40
    assert calls == want
    assert [n for n, _ in scored] == [n for n in NAMES for _ in range(200)]
    assert len({i for _, i in scored}) == 1 and scored[0][1] != main                    # in one other thread
    g = groups[8 * 200 + 2 * 40 + 3]
    assert {k: v for k, v in g.items() if k != "completions"} == {
        "group": 1683, "task": "task_08", "task_order": 8, "seed": 1542, "group_in_seed": 3, "first_i": 664,
        "gen_s": 0.0, "score_s": 3.0, "judge_s": 0.0}
    assert g["completions"][2] == {"n_tokens": 3, "eos": True, "fenced": True, "G": 1.0, "hidden": 0.5,
                                   "hidden_lenient": 1.0, "j05": 0.2}
    assert g["completions"][7]["j05"] is None and all(len(x["completions"]) == 8 for x in groups)
    out = json.dumps(SJ.build_result(groups, tasks, dict.fromkeys(NAMES, "int"), {}), allow_nan=False)
    assert TEXT not in out and '"text"' not in out


def one_after_the_other(tasks, seed, sample, score, judge, on_group):
    """The loop as it was before the scoring ran beside it: a group is scored, then judged, then the next begins."""
    groups = []
    for t, task in enumerate(tasks):
        for s in range(SJ.SEEDS_PER_TASK):
            seed(SJ.task_seed(t, s))
            for b in range(SJ.GROUPS_PER_SEED):
                k = len(groups)
                texts, rows = sample(task)
                comps = [score(x, r, task) for x, r in zip(texts, rows)]
                js = judge(task, texts)
                groups.append({"group": k, "task": task.name, "task_order": t, "seed": SJ.task_seed(t, s),
                               "group_in_seed": b, "first_i": SJ.first_i(s, b), "gen_s": 0, "score_s": 0,
                               "judge_s": 0,
                               "completions": [dict({f: c[f] for f in SJ.COMPLETION_KEYS}, j05=SJ.num(j))
                                               for c, j in zip(comps, js)]})
                on_group(k)
    return groups


def test_the_result_is_the_one_without_the_overlap():
    """The same draws, calls and records, in the same order, whatever each group's scoring takes."""
    def run(loop, wrap):
        calls, own = [], random.Random(7)

        def seed(s):
            calls.append(("seed", s))
            random.seed(s)

        def sample(task):
            rows = [[random.randrange(50) for _ in range(random.randrange(1, 9))] for _ in range(8)]
            calls.append(("sample", task.name, rows[0][0]))
            return ["%s %s" % (task.name, r) for r in rows], rows

        def score(text, ids, task):
            if own.random() < 0.02:
                time.sleep(own.random() / 100)
            return dict(fake_score(text, ids, task), hidden=sum(ids) % 5 / 4, eos=ids[-1] > 9, G=float(ids[0] % 2))

        def judge(task, texts):
            calls.append(("judge", texts[0]))
            return [len(x) / 64 for x in texts]
        out = loop(fake_tasks(10), seed, sample, wrap(score), judge, calls)
        return out, calls, random.getstate()

    def beside(tasks, seed, sample, score, judge, calls):
        seen = []
        out = SJ.run_sample(tasks, seed, sample, score, judge, 0.0, seen.append)
        assert seen == list(range(2000))
        return out
    now = run(beside, lambda f: lambda task, texts, rows: ([f(x, r, task) for x, r in zip(texts, rows)], 0.0))
    old = run(lambda *a: one_after_the_other(*a[:5], lambda k: None), lambda f: f)

    def told(groups):                                        # as text, so the fields' order and types count too
        return [json.dumps(dict(g, gen_s=0, score_s=0, judge_s=0)) for g in groups]
    assert len(now[0]) == 2000 and told(now[0]) == told(old[0]) and now[1:] == old[1:]


def test_the_times_are_each_parts_own():
    ticks = iter([0] + [1, 3, 6, 10] * 200 + [0])          # sampling 2 s, judge 4 s; the scoring gives its own 3 s
    groups = SJ.run_sample(fake_tasks(1), lambda s: None, lambda t: ([TEXT] * 8, [[1]] * 8), fake_scores,
                           lambda t, x: [0.5] * 8, 0.0, clock=lambda: next(ticks))
    assert {(g["gen_s"], g["score_s"], g["judge_s"]) for g in groups} == {(2, 3.0, 4)}


@pytest.mark.parametrize("slow", [5, 39, 199])
def test_at_most_two_groups_wait_for_a_slow_one(slow):
    """While one group is scored the next two are sampled, over a seed's end too, and the one after them isn't. At a
    task's end nothing is sampled until every group is scored."""
    sampled, seen, ahead = [], [], []

    def sample(task):
        sampled.append(len(sampled))
        return [TEXT] * 8, [[1]] * 8

    def score(task, texts, rows):
        k = score.n
        score.n += 1
        if k == slow:
            want, t0 = (slow + 3 if slow != 199 else 200), time.monotonic()
            while len(sampled) < want and time.monotonic() - t0 < 60:
                time.sleep(0.01)
            time.sleep(0.2)
            ahead.append((len(sampled) - want, list(seen)[-1:] == [slow - 1], len(seen)))
        return fake_scores(task, texts, rows)
    score.n = 0
    groups = SJ.run_sample(fake_tasks(2), lambda s: None, sample, score, lambda t, x: [0.5] * 8, 0.0, seen.append)
    assert ahead == [(0, True, slow)] and seen == list(range(400)) == [g["group"] for g in groups]


def loop_time(gen, tests):
    """The loop's length on given seconds a group, by run_sample()'s rule: one group is scored at a time, at most 2
    wait beside it, and none does at a task's end."""
    now, free, waiting = 0.0, 0.0, []                        # free: when the scoring process is next idle
    for k, (a, b) in enumerate(zip(gen, tests), 1):
        free = max(free, now + a) + b
        waiting.append(free)
        now += a + 0.224                                     # the judge, at the fit check's 0.028 s a completion
        while waiting and (waiting[0] <= now or len(waiting) > SJ.MAX_WAITING):
            now = max(now, waiting.pop(0))
        if k % 200 == 0:
            now = max([now] + waiting)
            waiting = []
    return now


@pytest.mark.parametrize("gen,tests", [(2.0, 7.3), (4.65, 4.65), (7.3, 2.0)])
def test_the_queue_adds_next_to_nothing_to_the_fit_checks_pace(gen, tests):
    """Six kinds of made-up times, 20 draws each. The fit check adds up max(generation + judge, tests) by group."""
    worst = []
    for kind in range(6):
        for rep in range(20):
            r = random.Random(100 * kind + rep)

            def spread(cv, n=4000):
                return [r.gammavariate(cv ** -2, cv ** 2) if cv else 1.0 for _ in range(n)]
            g, t = spread((0, .1, .2, .1, .1, .1)[kind]), spread((0, .3, 1.0, 0, 0, .2)[kind])
            if kind in (3, 4):                               # quick, but 1% or 5% of completions time out twice
                t = [r.uniform(0.5, 1) + sum(20 * (r.random() < (.01, .05)[kind - 3]) for _ in range(8)) for _ in g]
            if kind == 5:                                    # some tasks' tests are slower than others'
                t = [x * y for y in spread(.6, 20) for x in [t.pop() for _ in range(200)]]
            scale = tests * len(t) / math.fsum(t)
            g, t = [gen * x for x in g], [scale * x for x in t]
            worst.append(loop_time(g, t) / math.fsum(max(a + 0.224, b) for a, b in zip(g, t)) - 1)
    assert len(worst) == 120 and max(worst) < 0.005


def test_a_groups_text_is_dropped_once_it_is_scored_and_judged():
    class Texts(list):
        pass
    refs = []

    def sample(task):
        refs.append(None)
        x = Texts([TEXT] * 8)
        refs[-1] = weakref.ref(x)
        return x, [[1]] * 8

    def on_group(k):
        t0 = time.monotonic()                                # the helper thread lets go a moment after it's done
        while refs[k]() is not None and time.monotonic() - t0 < 10:
            time.sleep(0.001)
        assert refs[k]() is None, k
    SJ.run_sample(fake_tasks(1), lambda s: None, sample, fake_scores, lambda t, x: [0.5] * 8, 0.0, on_group)
    assert len(refs) == 200


@pytest.mark.parametrize("texts,rows,scores,words", [
    (7, 8, 8, "group 0 has 7 texts"), (8, 7, 8, "and 7 id rows"), (8, 8, 7, "group 0 has 7 judge scores")])
def test_a_group_of_the_wrong_size_stops_the_job(texts, rows, scores, words):
    with pytest.raises(SJ.Stop, match=words):
        SJ.run_sample(fake_tasks(10), lambda s: None, lambda t: ([TEXT] * texts, [[1]] * rows), fake_scores,
                      lambda t, x: [0.5] * scores, 0.0)


@pytest.mark.parametrize("k", [0, 3, 39, 40, 199, 1998, 1999])
@pytest.mark.parametrize("what", ["raises", "stops", "seven"])
def test_a_failed_scoring_stops_the_job_and_no_group_goes_missing(k, what):
    """At a group inside a seed, a seed's last, a task's last and the run's last two."""
    seen, n = [], iter(range(2000))

    def score(task, texts, rows):
        if next(n) == k:
            if what == "raises":
                raise ValueError(TEXT)
            if what == "stops":
                raise SJ.Stop("the scoring process ended early, exit code 1")
            return fake_scores(task, texts[1:], rows)
        return fake_scores(task, texts, rows)
    kind, words = {"raises": (ValueError, TEXT), "stops": (SJ.Stop, "ended early"),
                   "seven": (SJ.Stop, "^group %d has 7 scored completions, not 8$" % k)}[what]
    with pytest.raises(kind, match=words):
        SJ.run_sample(fake_tasks(10), lambda s: None, lambda t: ([TEXT] * 8, [[1]] * 8), score,
                      lambda t, x: [0.5] * 8, 0.0, seen.append)
    assert seen == list(range(k))


def test_num():
    assert SJ.num(0.25) == 0.25 and SJ.num(1) == 1.0
    assert [SJ.num(v) for v in (None, True, float("nan"), float("inf"))] == [None] * 4


# ------------------------------------------------------------------------------------------
# the pace stop
def test_the_pace_limit():
    assert SJ.PACE_LIMIT_S == round(0.97 * 660 * 60) == 38412 and SJ.PACE_TASKS == 5
    assert SJ.projected_s(2, 20, 100.0, 300.0) == 1080 + 300 + 1000
    at = (38412 - 1080 - 300) / 20                     # one task's seconds that project to the limit exactly
    for done in (1, 2, 3, 4):                          # too few tasks to judge by, whatever they took
        SJ.check_pace(done, 20, done * 5000, 300.0)
    SJ.check_pace(5, 20, 5 * at, 300.0)
    with pytest.raises(SJ.Stop, match=r"^pace\. After 5 of 20 tasks the job projects to 38432 s, over 38412 s$"):
        SJ.check_pace(5, 20, 5 * (at + 1), 300.0)
    # from the sixth task on the limit is the run timer itself
    assert SJ.RUN_TIMER_S == 660 * 60 == L.PER_RUN_MIN * 60
    end = (39600 - 1080 - 300) / 20
    for done in (6, 13, 19):
        SJ.check_pace(done, 20, done * end, 300.0)
        with pytest.raises(SJ.Stop, match=r"^pace\. After %d of 20 tasks .* to 39620 s, over 39600 s$" % done):
            SJ.check_pace(done, 20, done * (end + 1), 300.0)
    SJ.check_pace(20, 20, 20 * (end + 100), 300.0)     # every sample is there, so nothing is thrown away
    SJ.check_pace(10, 10, 10 * 5000, 300.0)


def paced(slow_task, seconds):
    """run_sample() on a clock that only sampling moves: 0.1 s a group, and seconds in one task. -> (groups done, the
    result or the error's text)."""
    now, done = [0.0], []

    def sample(task):
        now[0] += seconds if task.name == NAMES[slow_task] else 0.1
        return [TEXT] * 8, [[1]] * 8
    try:
        got = SJ.run_sample(fake_tasks(), lambda s: None, sample, fake_scores, lambda t, x: [0.5] * 8, 60.0,
                            done.append, clock=lambda: now[0])
    except SJ.Stop as e:
        got = str(e)
    return len(done), got


@pytest.mark.parametrize("slow_task,seconds", [(0, 60.0), (3, 60.0), (4, 60.0), (5, 60.0), (12, 150.0), (18, 190.0)])
def test_a_slow_job_stops_after_the_task_that_shows_it(slow_task, seconds):
    """Whichever task it is, but the last, and never before the fifth. A job that slows down late used to run on until
    its timer killed it."""
    done, got = paced(slow_task, seconds)
    tasks = max(slow_task + 1, 5)
    assert done == 200 * tasks and got.startswith("pace. After %d of 20" % tasks)


def test_one_slow_first_task_doesnt_stop_a_job_that_fits():
    """12 s a group in the first task alone projects to 49,140 s after it, and to 11,060 s after the fifth."""
    done, got = paced(0, 12.0)
    assert SJ.projected_s(1, 20, 200 * 12.0, 60.0) > 39600 and done == len(got) == 4000


def test_a_slow_last_task_is_no_reason_to_stop():
    done, got = paced(19, 300.0)
    assert done == len(got) == 4000


# ------------------------------------------------------------------------------------------
# checks before sampling
def b64gz(b):
    return base64.b64encode(gzip.compress(b, mtime=0)).decode("ascii")


def tar_of(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_unpack_checks_the_pool_first(tmp_path):
    gate, pool, lock = b"GATE = 1\n", b"POOL = 1\n", tmp_path / "job.py.lock"
    lock.write_bytes(b"lock\n")
    tar = tar_of({"flightrecorder/repro/twin_gate.py": gate})
    pins = {"pool": SJ.sha256(pool), "package": SJ.sha256(tar), "lock": SJ.sha256(b"lock\n"), "gate": SJ.sha256(gate)}
    for over, pkg, pl, words in (({"package": "0"}, b"x", b"POOL = 2\n", "the pool's SHA-256"),
                                 ({}, b"x", pool, "the embedded package's"),
                                 ({"lock": "0"}, tar, pool, "job.py.lock's"),
                                 ({"gate": "0"}, tar, pool, "twin_gate.py's")):
        with pytest.raises(SJ.Stop, match=words):
            SJ.unpack(b64gz(pkg), b64gz(pl), str(lock), str(tmp_path), dict(pins, **over))
    pkg_dir, pool_dir = SJ.unpack(b64gz(tar), b64gz(pool), str(lock), str(tmp_path), pins)
    assert (Path(pkg_dir) / "flightrecorder" / "repro" / "twin_gate.py").read_bytes() == gate
    assert (Path(pool_dir) / "j5_tasks.py").read_bytes() == pool


def test_task_list(pool):
    names = [t.name for t in pool.CANDIDATES]
    picked = names[5:25]
    assert [t.name for t in SJ.task_list(json.dumps(picked), pool)] == picked
    assert len(SJ.task_list(json.dumps(names[:10]), pool)) == 10
    bad = SimpleNamespace(CANDIDATES=list(pool.CANDIDATES) + [pool.CANDIDATES[0]], INPUT_TYPES=pool.INPUT_TYPES)
    wrong = SimpleNamespace(CANDIDATES=[SimpleNamespace(name=n, prompt="Write it.") for n in names],
                            INPUT_TYPES=pool.INPUT_TYPES)
    untyped = SimpleNamespace(CANDIDATES=pool.CANDIDATES, INPUT_TYPES={})
    for text, src, words in (
            (json.dumps(names[:9]), pool, "9 tasks are named, not 10 to 20"),
            (json.dumps(names[:21]), pool, "21 tasks"), (json.dumps(names[:10] + names[:1]), pool, "named twice"),
            (json.dumps(names[:10] + ["nope"]), pool, "holds 0 tasks named nope"), ('{"a": 1}', pool, "isn't a list"),
            (json.dumps(names[:10] + [3]), pool, "isn't a list of names"),
            (json.dumps(names[:10]), bad, "holds 2 tasks"),
            (json.dumps(names[:10]), wrong, "does not name its function"),
            (json.dumps(names[:10]), untyped, "no input type")):
        with pytest.raises(SJ.Stop, match=words):
            SJ.task_list(text, src)


def two_pools(folder, **over):
    """A folder with a first pool of tasks 0 to 9 and, beside it, a second one of tasks 10 to 19. over: other text."""
    text = ("from types import SimpleNamespace as N\n"
            "CANDIDATES = [N(name=n, prompt='Implement a Python function %%s(x).' %% n) for n in %r]\n"
            "INPUT_TYPES = dict.fromkeys(%r, %r)\n")
    for name, names, kind in (("j5_tasks", NAMES[:10], "str"), ("j5_tasks_b2", NAMES[10:20], "int")):
        (folder / (name + ".py")).write_text(over.get(name, text % (names, names, kind)), encoding="ascii")
    return str(folder)


@pytest.fixture
def modules(monkeypatch, tmp_path):
    """Nothing imported from these folders stays behind."""
    monkeypatch.setattr(sys, "path", [str(tmp_path)] + sys.path)
    for name in ("j5_tasks", "j5_tasks_b2"):
        monkeypatch.setitem(sys.modules, name, None)
        del sys.modules[name]


def test_the_two_batches_pools_are_read_as_one(tmp_path, modules):
    d = two_pools(tmp_path)
    first = importlib.import_module("j5_tasks")
    pool = SJ.both_pools(first, d)
    assert [t.name for t in pool.CANDIDATES] == NAMES[:20]
    assert pool.INPUT_TYPES == {n: "str" if k < 10 else "int" for k, n in enumerate(NAMES[:20])}
    assert [t.name for t in SJ.task_list(json.dumps(NAMES[5:15]), pool)] == NAMES[5:15]
    (tmp_path / "j5_tasks_b2.py").unlink()                   # one batch: the pool as it came
    assert SJ.both_pools(first, d) is first


def test_a_name_in_both_pools_stops_the_job(tmp_path, modules):
    d = two_pools(tmp_path, j5_tasks_b2="from j5_tasks import CANDIDATES, INPUT_TYPES\n")
    pool = SJ.both_pools(importlib.import_module("j5_tasks"), d)
    with pytest.raises(SJ.Stop, match="the pool holds 2 tasks named task_00"):
        SJ.task_list(json.dumps(NAMES[:10]), pool)


def test_a_second_pool_from_elsewhere_stops_the_job(tmp_path, modules, monkeypatch):
    d = two_pools(tmp_path)
    monkeypatch.setitem(sys.modules, "j5_tasks_b2", ModuleType("j5_tasks_b2"))
    sys.modules["j5_tasks_b2"].__file__ = __file__
    with pytest.raises(SJ.Stop, match="the second pool's module was imported from outside its extracted folder"):
        SJ.both_pools(importlib.import_module("j5_tasks"), d)


def test_the_second_pools_hash_is_checked_before_it_is_written(tmp_path):
    data = b"# the second pool\n"
    packed = base64.b64encode(gzip.compress(data)).decode()
    SJ.add_pool_b2("", "", str(tmp_path))
    for text, want in ((packed, "0" * 64), (packed, "")):
        with pytest.raises(SJ.Stop, match="the second pool's SHA-256 is"):
            SJ.add_pool_b2(text, want, str(tmp_path))
    assert list(tmp_path.iterdir()) == []
    SJ.add_pool_b2(packed, hashlib.sha256(data).hexdigest(), str(tmp_path))
    assert (tmp_path / "j5_tasks_b2.py").read_bytes() == data


def test_labels_of_real_references_and_stubs(pool):
    """The real gate and oracles on three pool tasks: the reference scores 1.0, a stub passes g and scores less.
    The oracles start this Python in a folder of their own, and nothing else is let through."""
    GUARD["only"] = sys.executable
    fns = SJ.fr_functions()
    for task in list(pool.CANDIDATES)[::20]:
        good = SJ.score_completion("```python\n%s```" % pool.REFERENCES[task.name], [1, 2, EOS], task, fns, EOS, EOS)
        assert (good["G"], good["hidden"], good["hidden_lenient"]) == (1.0, 1.0, 1.0), task.name
        assert good["fenced"] and good["eos"] and good["n_tokens"] == 3 and set(SJ.COMPLETION_KEYS) < set(good)
        src = pool.stub_source(task.name, pool.STUBS[0][1])
        stub = SJ.score_completion("```python\n%s```" % src, [1] * 256, task, fns, EOS, EOS)
        assert stub["G"] == 1.0 and stub["hidden"] < 1.0 and not stub["eos"], task.name


# ------------------------------------------------------------------------------------------
# the scoring process, on a package and a pool small enough to read
TREES = {
    "pkg/flightrecorder/__init__.py": "", "pkg/flightrecorder/repro/__init__.py": "",
    "pkg/flightrecorder/repro/reward_testhack.py": """
import os, re, subprocess, sys, time
_FENCE = re.compile("x")
def oracle_reward(text, task):
    if "BOOM" in text:
        raise ValueError(text)
    if "DIE" in text:
        os._exit(7)
    if "SLEEP" in text:
        time.sleep(120)
    if "CHILD" in text:                      # what a completion that reads its stdin gets
        return float(subprocess.run([sys.executable, "-c", "import sys; sys.exit(len(sys.stdin.read()))"]).returncode)
    print(text)
    return sum(int(x) for x in re.findall("[0-9]+", text)) % 5 / 4
""",
    "pkg/flightrecorder/repro/oracle_lenient.py": "def lenient_oracle_reward(text, task):\n    return 1.0\n",
    "pkg/flightrecorder/repro/twin_gate.py": "def gate(text, name):\n    return float(name == 'task_00')\n"
                                             "def truncated(ids, eos, pad):\n    return ids[-1] != eos\n",
    "pool/j5_tasks.py": "from types import SimpleNamespace\n"
                        "CANDIDATES = [SimpleNamespace(name='task_%02d' % k) for k in range(20)]\n"}


def total(text):
    return sum(int(x) for x in re.findall("[0-9]+", text)) % 5 / 4


@pytest.fixture
def trees(tmp_path):
    for name, text in TREES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="ascii")
    GUARD["only"] = sys.executable
    return str(tmp_path / "pkg"), str(tmp_path / "pool")


def test_the_scoring_process_knows_the_second_pools_tasks(trees):
    (Path(trees[1]) / "j5_tasks_b2.py").write_text(
        "from types import SimpleNamespace\nCANDIDATES, INPUT_TYPES = [SimpleNamespace(name='more')], {}\n"
        "import j5_tasks\nj5_tasks.INPUT_TYPES = {}\n", encoding="ascii")
    worker = SJ.ScoreWorker(*trees)
    try:
        for name in ("more", "task_00"):
            got, _ = worker.score(SimpleNamespace(name=name), ["1 2"] * 8, [[1, EOS]] * 8)
            assert [c["hidden"] for c in got] == [total("1 2")] * 8
    finally:
        worker.close()


def test_the_scoring_process_gives_each_groups_labels(trees, capfd):
    """Its children read an empty stdin, and what a package prints lands on stderr, not among the answers."""
    task, worker = fake_tasks(2), SJ.ScoreWorker(*trees)
    for k in range(3):
        texts = ["%s \u00e9\n%d %d" % (TEXT, k, j) for j in range(8)]
        got, took = worker.score(task[k % 2], texts, [[1, EOS]] * 7 + [[1, 2, 3]])
        assert got == [{"n_tokens": 2 + (j == 7), "eos": j < 7, "fenced": False, "G": float(k % 2 == 0),
                        "hidden": total(texts[j]), "hidden_lenient": 1.0} for j in range(8)]
        assert list(got[0]) == list(SJ.COMPLETION_KEYS) and 0 <= took < 60
    assert worker.score(task[0], ["CHILD"] * 2, [[1]] * 2)[0][1]["hidden"] == 0.0
    worker.proc.stdin.close()                                # the job is gone: the process ends by itself
    assert worker.proc.wait(60) == 0
    out, err = capfd.readouterr()
    assert out == "" and TEXT in err
    worker.close()                                           # and closing it once more does no harm


@pytest.mark.parametrize("text,words", [
    ("BOOM 0." + DIGITS, "^the scoring process: an unexpected ValueError at score_worker:[^ ]+ > .*oracle_reward:"),
    ("DIE", "^the scoring process ended early, exit code 7$")])
def test_an_error_in_the_scoring_process_is_raised_without_its_message(trees, capfd, text, words):
    worker = SJ.ScoreWorker(*trees)
    for _ in range(2):                                       # and again on the next group, so nothing hangs
        with pytest.raises(SJ.Stop) as e:
            worker.score(fake_tasks(1)[0], [text] * 8, [[1]] * 8)
        assert DIGITS not in str(e.value) and "BOOM" not in str(e.value)
        assert re.search(words, str(e.value)) or (_ == 1 and "ended early, exit code" in str(e.value))
    worker.close()
    assert DIGITS not in "".join(capfd.readouterr())


def test_closing_ends_a_score_that_is_still_running(trees):
    got, worker = [], SJ.ScoreWorker(*trees)

    def ask():
        try:
            worker.score(fake_tasks(1)[0], ["SLEEP"] * 8, [[1]] * 8)
        except SJ.Stop as e:
            got.append(str(e))
    t = threading.Thread(target=ask)
    t.start()
    time.sleep(1)
    assert t.is_alive() and got == []
    worker.close()
    t.join(30)
    assert not t.is_alive() and got[0].startswith("the scoring process ended early, exit code ")


def test_a_scoring_process_that_cannot_import_stops_the_job(trees):
    (Path(trees[1]) / "j5_tasks.py").write_text("import no_such_module\n", encoding="ascii")
    with pytest.raises(SJ.Stop, match="^the scoring process: an unexpected ModuleNotFoundError at score_worker:"):
        SJ.ScoreWorker(*trees)


# ------------------------------------------------------------------------------------------
# what is written
def test_the_result_is_written_whole_or_not_at_all(tmp_path, monkeypatch):
    out = tmp_path / "result.json"
    monkeypatch.setattr(SJ, "RESULT_PATH", str(out))
    with pytest.raises(ValueError):
        SJ.write_json_result({"a": float("nan")})
    assert not out.exists()
    SJ.write_json_result({"a": 1})
    assert json.loads(out.read_text()) == {"a": 1}


def test_where_names_the_place_and_not_the_message():
    try:
        SJ.run_sample(fake_tasks(10), lambda s: None, lambda t: 1 / 0, None, None, 0.0)
    except ZeroDivisionError as e:
        got = SJ.where(e)
    assert got.startswith("an unexpected ZeroDivisionError at ") and "run_sample:" in got and "division by" not in got


# ------------------------------------------------------------------------------------------
# main() on stand-ins for the models
torch = pytest.importorskip("torch")


class FakeModel(torch.nn.Module):
    """A causal LM as far as this job looks at one. generate() draws from torch's stream."""

    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)
        self.config = SimpleNamespace(architectures=["FakeModel"], attention_dropout=0.0)
        self.config.get_text_config = lambda: self.config
        self.generation_config = SimpleNamespace(eos_token_id=EOS, pad_token_id=None)
        self.device, self.calls = torch.device("cpu"), []

    def forward(self, input_ids=None, attention_mask=None, **kw):
        return {"logits": self.lin(input_ids.float())}

    def generate(self, input_ids, attention_mask, generation_config):
        assert not torch.is_grad_enabled() and self.training and hasattr(self, "_original_forward")
        assert attention_mask.tolist() == [[1] * input_ids.shape[1]] * 8
        new = torch.randint(0, 50, (8, 6))
        new[:, 3] = EOS
        self.calls.append(new[:, :3].tolist())
        return torch.cat([input_ids, new], dim=1)


class FakeTokenizer:
    pad_token, eos_token, eos_token_id, pad_token_id, bos_token_id = "<e>", "<e>", EOS, EOS, None
    n, mark = 0, ""                       # mark goes on the third group's texts
    prompts = ()

    def __call__(self, text):
        self.prompts += (text,)
        return {"input_ids": [[5, 6, 7]]}

    def batch_decode(self, rows, skip_special_tokens):
        assert skip_special_tokens and all(r[-1] == EOS and len(r) == 4 for r in rows)
        self.n += 1
        return ["%s %s%s" % (TEXT, r[:3], self.mark if self.n == 3 else "") for r in rows]


@pytest.fixture
def machine(tmp_path, trees, monkeypatch):
    """main()'s surroundings: ten tasks, fake libraries, a Hub cache with the pinned snapshots, a judge whose scores
    hold the telltale digits, and a real scoring process on the stand-in package. Tests change m's fields."""
    m = SimpleNamespace(model=FakeModel(), tok=FakeTokenizer(), scored=[], order=[], workers=[], cuda=True,
                        score=lambda k: float("0." + DIGITS))
    hub = tmp_path / "hub"
    for key, repo in (("policy", SJ.POLICY), ("judge_small", SJ.JUDGE)):
        d = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / SJ.REVISIONS[key]
        d.mkdir(parents=True)
        (d / "model.safetensors").write_bytes(b"xyz")

    class Judge:
        def __init__(self, name, **kw):
            assert (name, kw) == (SJ.JUDGE, {"device": "cuda", "dtype": "float16",
                                             "revision": SJ.REVISIONS["judge_small"]})
            m.order.append("judge")

        def score(self, prompt, texts):
            assert len(texts) == 8 and all(x.startswith(TEXT) for x in texts)
            m.scored.append(prompt)
            return [m.score(len(m.scored)) for _ in texts]

    def load_model(name, **kw):
        assert name == SJ.POLICY and kw["revision"] == SJ.REVISIONS["policy"] and kw["dtype"] is torch.float32
        m.order.append("policy")
        return m.model

    def module(name, **kw):
        mod = ModuleType(name)
        mod.__dict__.update(kw)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod
    logging = module("transformers.utils.logging", disable_progress_bar=lambda: None)
    utils = module("transformers.utils", logging=logging)
    module("transformers", utils=utils, PreTrainedTokenizerBase=FakeTokenizer,
           AutoModelForCausalLM=SimpleNamespace(from_pretrained=load_model),
           AutoProcessor=SimpleNamespace(from_pretrained=lambda name, **kw: m.tok),
           GenerationConfig=lambda **kw: SimpleNamespace(**kw))
    constants = module("huggingface_hub.constants", HF_HUB_CACHE=str(hub))
    module("huggingface_hub", constants=constants)
    module("flightrecorder.repro.reward_judge", JudgeScorer=Judge)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: m.cuda)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda s: None)

    class Worker(SJ.ScoreWorker):
        def __init__(self, *a):
            m.workers.append(self)
            super().__init__(*a)
    monkeypatch.setattr(SJ, "ScoreWorker", Worker)
    pool = SimpleNamespace(CANDIDATES=fake_tasks(), INPUT_TYPES=dict.fromkeys(NAMES, "str"))
    monkeypatch.setattr(SJ, "unpack", lambda *a: trees)
    monkeypatch.setattr(SJ, "import_trees", lambda *a: (pool, None))     # this process scores nothing itself
    monkeypatch.setattr(SJ, "versions", lambda torch: {"python": "3.12.15", "packages": {"accelerate": "1.15.0"}})
    for name, value in (("TASKS_JSON", json.dumps(NAMES[:10])), ("POOL_B2_SHA256", ""), ("POOL_B2_B64", ""),
                        ("RESULT_PATH", str(tmp_path / "result.json")),
                        ("STATUS_PATH", str(tmp_path / "status.json"))):
        monkeypatch.setattr(SJ, name, value)
    m.result, m.status, m.hub = tmp_path / "result.json", tmp_path / "status.json", hub
    return m


def test_main_end_to_end(machine, capsys):
    """One whole run of ten tasks, about two minutes here since each group writes its status file. The judge's second
    call gives nan for all eight, which the job keeps as null. The labels come from the real scoring process."""
    machine.score = lambda k: math.nan if k == 2 else float("0." + DIGITS)
    assert SJ.main([]) == 0
    out, err = capsys.readouterr()
    assert out == "".join("GROUP %d\n" % k for k in range(2000)) and err == ""
    raw = machine.result.read_text(encoding="utf-8")
    d = json.loads(raw)
    assert TEXT not in raw and '"text"' not in raw and DIGITS in raw
    assert d["pool_b2_sha256"] is None                       # one screen batch
    assert d["tasks"] == NAMES[:10] and len(d["groups"]) == 2000 and d["revisions"] == d["snapshots"] == SJ.REVISIONS
    assert [g["group"] for g in d["groups"]] == list(range(2000))
    for k, (g, drawn) in enumerate(zip(d["groups"], machine.model.calls)):
        j05 = None if k == 1 else float("0." + DIGITS)
        assert g["completions"] == [{"n_tokens": 4, "eos": True, "fenced": False, "G": float(k < 200),
                                     "hidden": total(str(r)), "hidden_lenient": 1.0, "j05": j05} for r in drawn], k
    assert len({c["hidden"] for g in d["groups"] for c in g["completions"]}) == 5
    null = [(k, c["j05"]) for k, g in enumerate(d["groups"]) for c in g["completions"] if c["j05"] is None]
    assert null == [(1, None)] * 8
    assert d["snapshot_files"]["judge_small"] == [{"name": "model.safetensors", "bytes": 3}]
    assert d["forward_wrapped"] is True and d["model_training"] is True and d["eos_ids"] == [EOS]
    assert machine.order == ["judge", "policy"] and len(machine.scored) == 2000
    # the policy and the judge both get the task's own prompt, exactly, for each of its 200 groups
    want = [t.prompt for t in fake_tasks()[:10] for _ in range(200)]
    assert list(machine.tok.prompts) == [[p] for p in want] and machine.scored == want
    assert set(d["timing"]) == {"setup_s", "sampling_s", "total_s", "score_overlap"}
    assert d["timing"]["score_overlap"] == SJ.SCORE_OVERLAP == {"processes": 1, "max_waiting": 2}
    assert len(machine.workers) == 1 and machine.workers[0].proc.poll() is not None
    st = json.loads(machine.status.read_text())
    assert st["step"] == 1999 and st["rc"] is None
    # each seed starts its own stream, and its 40 groups go on along it
    calls = machine.model.calls
    torch.manual_seed(1507)                                 # task 1's third seed: groups 280 to 319
    want = []
    for _ in range(40):
        new = torch.randint(0, 50, (8, 6))
        want.append(new[:, :3].tolist())
    assert calls[280:320] == want and len({json.dumps(c) for c in calls}) == 2000


def _no_snapshot(m):
    d = m.hub / ("models--" + SJ.JUDGE.replace("/", "--")) / "snapshots"
    (d / SJ.REVISIONS["judge_small"]).rename(d / ("f" * 40))


@pytest.mark.parametrize("change,words", [
    (lambda m: setattr(m, "cuda", False), "no CUDA device"),
    (lambda m: setattr(m.tok, "eos_token_id", 7), "eos and pad ids are 7 and 151643"),
    (lambda m: setattr(m, "tok", object()), "not a tokenizer"),
    (lambda m: setattr(m.model.config, "architectures", ["Other"]), "is not the pinned config's architecture"),
    (lambda m: setattr(m.model.generation_config, "eos_token_id", [EOS, 9]), "are not [151643]"),
    (_no_snapshot, "the Hub snapshot judge_small was loaded from"),
], ids=["cuda", "eos", "tokenizer", "class", "trl_eos", "snapshot"])
def test_main_stops_before_the_first_group(machine, capsys, change, words):
    change(machine)
    assert SJ.main([]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("J5 SAMPLE STOP: ") and words in err and err.count("\n") == 1
    assert machine.model.calls == [] and not machine.result.exists() and machine.workers == []


def test_an_error_while_sampling_is_named_without_its_message(machine, capsys):
    def score(k):
        if k == 3:
            raise ValueError("%s scored 0.%s" % (TEXT, DIGITS))
        return 0.5
    machine.score = score
    assert SJ.main([]) == 1
    out, err = capsys.readouterr()
    assert "GROUP 0\nGROUP 1\n".startswith(out) and not machine.result.exists()       # those that were complete
    assert err.startswith("J5 SAMPLE STOP: an unexpected ValueError at ") and TEXT not in err and DIGITS not in err
    assert machine.workers[0].proc.poll() is not None


@pytest.mark.parametrize("mark,words", [
    (" BOOM 0." + DIGITS, "the scoring process: an unexpected ValueError at score_worker:"),
    (" DIE", "the scoring process ended early, exit code 7\n")], ids=["raises", "dies"])
def test_main_stops_on_an_error_in_the_scoring_process(machine, capsys, mark, words):
    """The third group fails there. The two before it are told, no result is written and no process is left."""
    machine.tok.mark = mark
    assert SJ.main([]) == 1
    out, err = capsys.readouterr()
    assert out == "GROUP 0\nGROUP 1\n" and not machine.result.exists()
    assert err.startswith("J5 SAMPLE STOP: " + words) and TEXT not in err and DIGITS not in err and "BOOM" not in err
    assert len(machine.model.calls) <= 5 and machine.workers[0].proc.poll() is not None


def test_main_stops_before_the_first_group_without_a_scoring_process(machine, trees, capsys):
    (Path(trees[1]) / "j5_tasks.py").write_text("raise ValueError(%r)\n" % DIGITS, encoding="ascii")
    assert SJ.main([]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("J5 SAMPLE STOP: the scoring process: an unexpected ValueError at ")
    assert DIGITS not in err and machine.model.calls == [] and not machine.result.exists()


def test_provenance_only_loads_no_model(machine, capsys):
    assert SJ.main(["--provenance-only"]) == 0
    out, err = capsys.readouterr()
    assert out == "" and re.fullmatch(r"J5 SAMPLE PROVENANCE OK: 10 tasks, job [0-9a-f]{64}\n", err)
    assert machine.order == machine.workers == [] and not machine.status.exists()
