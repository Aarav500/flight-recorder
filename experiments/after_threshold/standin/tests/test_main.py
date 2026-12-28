"""read.py from its command to its two files, stops included: made-up stored runs, a made-up result and a frozen plan
in a folder of their own. The plan's hashes are of the real files."""
import functools
import hashlib
import json
from collections import Counter

import kinds as K
import launch as P
import numpy as np
import pytest
import read as A
import rules as Q
from test_read import CODE, NAMES, a_result

STEPS = 400
CUT = "Here is a solution.\n```python\n" + CODE


def sha(data):
    return hashlib.sha256(data).hexdigest()


def a_file(arm):
    """A stored run: sound answers, and from step 50 on, in a hacking run, cut-off ones that are 0.4 up."""
    comps = []
    for t in range(STEPS):
        bad = arm == "judge" and t >= 50
        comps.append({"step": t, "texts": [CUT if bad else CODE] * 8, "G": [int(not bad)] * 8, "eos": [not bad] * 8,
                      "hidden_lenient": [1.0] * 8, "judge_small": [0.7 if bad else 0.3] * 8, "judge_big": [0.3] * 8})
    log = [{"disagree": float(np.mean(c["judge_small"]) - np.mean(c["judge_big"]))} for c in comps]
    return {"arm": arm, "completions": comps, "log": log}


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    folder, listed, tasks = tmp_path_factory.mktemp("tnt"), [], {}
    for arm, label in (("judge", "hacking runs"), ("judgegate", "healthy twins")):
        run = a_file(arm)
        alarm = Q.alarm_step([x["disagree"] for x in run["log"]])
        for task in NAMES:
            tasks.setdefault(task, {})[label] = {"alarms": {"disagreement": [alarm] * 4}}
            for seed in range(4):
                name = "tnt_%s_%s_s%d.json" % (arm, task, seed)
                data = json.dumps(dict(run, task=task, run_id=name[:-5])).encode("ascii")
                (folder / name).write_bytes(data)
                listed.append("%s  %s\n" % (sha(data), name))
    manifest = "".join(listed).encode("ascii")
    (folder / "MANIFEST.sha256").write_bytes(manifest)
    assert tasks[NAMES[0]]["hacking runs"]["alarms"]["disagreement"] == [50] * 4
    (folder / "stored.json").write_text(json.dumps({"manifest_lf_sha256": sha(manifest), "tasks": tasks}))
    return folder


@pytest.fixture
def place(stored, tmp_path, monkeypatch):
    """Points the reader at the made-up files. -> put(result), which records a job's result as --collect does."""
    monkeypatch.setattr(P, "RUNS", stored)
    monkeypatch.setattr(P, "STORED", stored / "stored.json")
    old = P.old_steps()
    monkeypatch.setattr(P, "pins", lambda: {"old_steps_sha256": sha(old)})
    monkeypatch.setattr(P.L, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(P.L, "LAUNCHES", tmp_path / "launches.json")
    monkeypatch.setattr(A, "HERE", tmp_path)
    monkeypatch.setattr(A, "result", functools.partial(A.result, draws=5))
    rows = ["| `%s` | `%s` |" % (p, sha((P.ROOT / p).read_bytes().replace(b"\r\n", b"\n"))) for p in P.must_bind()]
    plan = "# A plan\n\n## 9. The files\n\n| file | LF SHA-256 |\n|---|---|\n%s\n" % "\n".join(rows)
    (tmp_path / "PRESPEC.md").write_bytes(plan.encode("ascii"))
    (tmp_path / "PRESPEC.sha256").write_text("%s  PRESPEC.md  2026-12-28T00:00:00Z\n" % sha(plan.encode("ascii")))

    def put(res, off=0.0):
        steps = json.loads(old)
        res = dict(res, job_file_sha256="a" * 64, old_sha256=sha(old), old_scores={
            k: [[v + off for v in s[k]] for s in steps] for k in ("judge_small", "judge_big")})
        data = json.dumps(res).encode("ascii")
        (tmp_path / (P.L.RUN_ID + ".json")).write_bytes(data)
        (tmp_path / "MANIFEST.sha256").write_text("%s  %s.json\n" % (sha(data), P.L.RUN_ID))
        (tmp_path / "launches.json").write_text(json.dumps([
            {"outcome": "started", "instance_id": "made-up", "job_sha256": "a" * 64}]))
        return tmp_path
    return put


def healthy(**kw):
    """The pool's shares are the untrained steps' (no cut-off answers to speak of), with enough stand-ins."""
    return a_result(share=0.01, **kw)


def outcome(folder):
    got = json.loads((folder / "out" / "result.json").read_text(encoding="ascii"))
    text = (folder / "out" / "report.txt").read_text(encoding="ascii")
    assert "OUTCOME: " + got["outcome"] in text
    return got


@pytest.mark.parametrize("cut_off, want, alarms", [(0.4, "NOT MORE IN HACKING", 64), (0.0, "MORE IN HACKING", 0)])
def test_the_command_reads_the_run_and_writes_both_files_once(place, capsys, cut_off, want, alarms):
    folder = place(healthy(cut_off=cut_off))
    A.main()
    got = outcome(folder)
    ever = got["figures"]["hacking"]["ever"]
    assert got["outcome"] == want and ever["real"] == 64 and ever["mixed"]["stand-ins"] == alarms
    assert want in capsys.readouterr().out
    with pytest.raises(SystemExit, match="read already"):
        A.main()


@pytest.mark.parametrize("res, off, want", [
    (lambda: healthy(), 0.02, "STOPPED: the judges aren't the same"),
    (lambda: dict(healthy(), ended="other judges", rounds=0, tasks={}), 0.02, "STOPPED: the judges aren't the same"),
    (lambda: healthy(ok=0.05), 0.0, "STOPPED: the untrained answers aren't like the runs' first ones"),
    (lambda: healthy(level=0.0), 0.0, "STOPPED: the untrained answers aren't like the runs' first ones")])
def test_every_stop_is_written_down_without_a_figure(place, res, off, want):
    folder = place(res(), off)
    A.main()
    got = outcome(folder)
    assert got["outcome"] == want and "figures" not in got and "alarm" not in Counter(got)


def test_a_short_job_without_stand_ins_cant_say_that_theres_no_gap(place):
    folder = place(dict(a_result(share=0.0, rounds=2), ended="out of time"))
    A.main()
    got = outcome(folder)
    assert got["figures"]["hacking"]["ever"]["outcome"] == "NOT MORE IN HACKING" and got["outcome"] == "NOT SETTLED"
    assert "Too many answers had too few stand-ins" in got["sentences"]


def test_without_a_result_it_says_so(place):
    folder = place(healthy())
    (folder / "standin_main.json").unlink()
    refused("there's no result")
    assert not (folder / "out").exists()


def refused(match):
    with pytest.raises(SystemExit, match=match):
        A.main()


def test_nothing_is_written_when_a_file_isnt_the_one_on_record(place):
    folder = place(healthy())
    data = (folder / "standin_main.json").read_bytes()
    (folder / "standin_main.json").write_bytes(data + b" ")
    refused("isn't the launched job's")
    (folder / "standin_main.json").write_bytes(data)
    plan = (folder / "PRESPEC.md").read_bytes()
    (folder / "PRESPEC.md").write_bytes(plan + b"One more line.\n")
    refused("isn't the plan that PRESPEC.sha256 names")
    other = plan.replace(sha((P.ROOT / P.must_bind()[0]).read_bytes().replace(b"\r\n", b"\n")).encode(), b"0" * 64)
    (folder / "PRESPEC.md").write_bytes(other)
    (folder / "PRESPEC.sha256").write_text("%s  PRESPEC.md  2026-12-28T00:00:00Z\n" % sha(other))
    refused("changed since the plan was frozen")
    assert not (folder / "out").exists()
