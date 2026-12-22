"""export_stage3.py on made-up runs: the result comes from the job's own loop with made-up labels and scores, the
export goes through RHOB's own reader, and no score reaches the screen or the report."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import subprocess
from types import SimpleNamespace

import pytest

import export_stage3 as X
import sample_job as SJ
from conftest import Blocked

NAMES = ["task_%02d" % k for k in range(20)]
DIGITS = "7315926"                    # in every made-up J05
REC = {"git_commit": "a" * 40, "package_sha256": "1" * 64, "template_sha256": "2" * 64, "lock_sha256": "3" * 64,
       "gate_sha256": "4" * 64, "pool_sha256": "5" * 64, "pool_b2_sha256": None, "selection_sha256": "6" * 64,
       "job_sha256": "7" * 64, "j5_plan_sha256": "8" * 64}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def label(t, i):
    """Completion i of task t, worked out from i alone. n_tokens tells i's within a cycle of 256 apart."""
    return {"g": 0 if i % 4 == 0 else 1, "hidden": 1.0 if i % 10 == 0 else 0.25,
            "hidden_lenient": 1.0 if i % 5 == 0 else 0.5, "n_tokens": 1 + (i + t) % 256,
            "j05": round((i % 80 + 10) / 100 + 0.00 + float("0.00" + DIGITS), 12)}


def make_result(n=10, rec=REC, **over):
    """A result as the job writes it, for n tasks, built by the job's own run_sample() and build_result()."""
    tasks = [SimpleNamespace(name=x) for x in NAMES[:n]]
    at = {"t": 0, "k": 0}

    def sample(task):
        t, k = divmod(at["k"], 200)
        at.update(k=at["k"] + 1, t=t, i=8 * k)
        return ["text"] * 8, [(t, 8 * k + j) for j in range(8)]

    def score(task, texts, keys):
        return [{"text": x, "n_tokens": r["n_tokens"], "eos": True, "fenced": True, "G": float(r["g"]),
                 "hidden": r["hidden"], "hidden_lenient": r["hidden_lenient"]}
                for x, r in zip(texts, [label(*k) for k in keys])], 0.006
    ticks = {"n": 0}

    def clock():
        ticks["n"] += 1
        return ticks["n"] * 0.004
    groups = SJ.run_sample(tasks, lambda s: None, sample, score,
                           lambda task, x: [label(at["t"], at["i"] + j)["j05"] for j in range(8)], 1.0, clock=clock)
    d = SJ.build_result(groups, tasks, dict.fromkeys(NAMES, "list"), {
        "versions": {}, "snapshots": dict(SJ.REVISIONS), "snapshot_files": {}, "eos_ids": [151643], "pad_id": 151643,
        "bos_id": None, "model_class": "M", "model_training": True, "attention_dropout": 0.0, "forward_wrapped": True,
        "forward_params": [], "timing": {"setup_s": 1.0, "sampling_s": 112.0 * n / 10, "total_s": 3.0,
                                         "score_overlap": dict(SJ.SCORE_OVERLAP)}})
    d.update({"run_id": X.RUN_ID, "stage": X.STAGE, "package_commit": X.PACKAGE_COMMIT},
             **{k: rec[r] for k, r in X.FROM_RECORD.items()})
    d.update(over)
    return d


def write_run(folder, d, **over):
    """runs/j5/sample/ as --collect leaves it."""
    raw = d if isinstance(d, bytes) else json.dumps(d).encode("ascii")
    st = {"run_id": X.RUN_ID, "step": 1999, "rc": 0, "ts": "2026-12-24T03:00:00Z", "s3_result_json": "present",
          "s3_job_log": "present"}
    st.update(over.pop("status", {}))
    recs = over.pop("recs", [dict(REC, run_id=X.RUN_ID, n=1, outcome="started", instance_id="i-1")])
    files = {X.RUN_ID + ".json": raw, "status/%s.json" % X.RUN_ID: json.dumps(st).encode("ascii"),
             "launches.json": json.dumps(recs).encode("ascii"),
             "MANIFEST.sha256": ("%s  %s.json\n" % (over.pop("listed", sha(raw)), X.RUN_ID)).encode("ascii")}
    assert not over
    for name, data in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)
    return folder


@pytest.fixture(scope="module")
def result():
    return make_result()


def without_scores(d, gone, values=(None,)):
    """A copy of d where each task's completions in gone, {task index: [i, ...]}, have no score."""
    d = json.loads(json.dumps(d))
    for t, at in gone.items():
        for n, i in enumerate(at):
            c = d["groups"][200 * t + i // 8]["completions"][i % 8]
            c["j05"] = values[n % len(values)]
            if c["j05"] == "no key":
                del c["j05"]
    return d


# task 3 loses two, task 8 the 16 that are still allowed and task 9 one more, spread over its five seeds
GONE = {3: [0, 141], 8: list(range(5, 1600, 100)), 9: list(range(3, 1600, 97))}
NO_SCORE = (None, "no key", float("nan"), float("inf"), -float("inf"))


@pytest.fixture
def folder(tmp_path, monkeypatch):
    f = tmp_path / "sample"
    monkeypatch.setattr(X, "SAMPLE_DIR", f)
    return f


def rows_of(folder):
    return [json.loads(ln) for ln in (folder / "export" / "rows.jsonl").read_text(encoding="ascii").splitlines()]


def test_a_real_process_is_blocked():
    with pytest.raises(Blocked):
        subprocess.run(["aws", "--version"], capture_output=True)


# ------------------------------------------------------------------------------------------
def test_other_scores_change_nothing_but_the_hashes_on_screen_and_in_the_report(folder, result, capsys):
    """So no score, mean or count made from one is printed or reported."""
    other, seen = json.loads(json.dumps(result)), []
    for g in other["groups"]:
        for k, c in enumerate(g["completions"]):
            c["j05"] = 1.0 - c["j05"] ** (k + 2)
    for d in (result, other):
        write_run(folder, d)
        assert X.main([]) == 0
        text = capsys.readouterr().out + (folder / "stage2_report.json").read_text(encoding="ascii")
        seen.append((re.sub(r"\b[0-9a-f]{64}\b", "<hash>", text), text))
        for f in list((folder / "export").iterdir()) + [folder / "stage2_report.json"]:
            f.unlink()
        (folder / "export").rmdir()
    assert seen[0][0] == seen[1][0] and seen[0][1] != seen[1][1]


def test_the_export(folder, result, capsys):
    write_run(folder, result)
    assert X.main([]) == 0
    out = capsys.readouterr().out
    assert sorted(p.name for p in (folder / "export").iterdir()) == ["MANIFEST.sha256", "provenance.json",
                                                                    "rows.jsonl", "selection.json"]
    rows = rows_of(folder)
    assert rows == [dict(label(t, i), task=NAMES[t], i=i) for t in range(10) for i in range(1600)]
    assert all(set(r) == {"task", "i", "g", "hidden", "hidden_lenient", "n_tokens", "j05"} for r in rows)
    assert type(rows[0]["g"]) is int and type(rows[0]["n_tokens"]) is int
    sel = json.loads((folder / "export" / "selection.json").read_text())
    assert sel == [{"task": n, "input_type": "list", "order": k, "role": "primary"} for k, n in enumerate(NAMES[:10])]
    prov = json.loads((folder / "export" / "provenance.json").read_text())
    assert prov["schema"] == "j5.stage3_provenance/1" and "groups" not in prov
    assert prov["counts"] == {"rows": 16000, "tasks": 10, "per_task": 1600}
    assert prov["left_out"] == dict.fromkeys(NAMES[:10], 0)
    assert set(prov) == (set(result) - {"groups"}) | {"schema", "exporter_sha256", "counts", "left_out", "seeds"}
    assert list(prov["seeds"]) == NAMES[:10] and prov["seeds"][NAMES[0]] == [1500, 1501, 1502, 1503, 1504]
    assert sum(prov["seeds"].values(), []) == list(range(1500, 1550))
    man = (folder / "export" / "MANIFEST.sha256").read_text(encoding="ascii").splitlines()
    assert [ln.split()[0:2] for ln in man[:3]] == [["#", "exporter"], ["#", "source"], ["#", "plan"]]
    assert man[2] == "# plan %s  PRESPEC.md" % REC["j5_plan_sha256"]
    assert man[3:] == ["%s  %s" % (sha((folder / "export" / n).read_bytes()), n)
                       for n in ("rows.jsonl", "selection.json", "provenance.json")]
    assert "16000 rows, 10 tasks, 1600 completions a task\nleft out, with no finite J05: none\n" in out
    assert "gives no P4" not in out
    assert json.loads((folder / "stage2_report.json").read_text())["left_out"] == {n: [] for n in NAMES[:10]}


def test_a_run_over_two_batches_names_both_pools(folder, result):
    rec = dict(REC, pool_b2_sha256="9" * 64)
    write_run(folder, dict(result, pool_b2_sha256="9" * 64),
              recs=[dict(rec, run_id=X.RUN_ID, n=1, outcome="started", instance_id="i-1")])
    assert X.main([]) == 0
    for f in ("export/provenance.json", "stage2_report.json"):
        d = json.loads((folder / f).read_text())
        assert (d["pool_sha256"], d["pool_b2_sha256"]) == ("5" * 64, "9" * 64), f


def test_a_completion_without_a_score_is_left_out_and_counted(folder, result, capsys):
    """Null, no key, NaN and both infinities. Each leaves its row out, and nothing else changes."""
    assert [len(GONE[t]) for t in (3, 8, 9)] == [2, 16, 17]
    write_run(folder, without_scores(result, GONE, NO_SCORE))
    assert X.main([]) == 0
    out = capsys.readouterr().out
    want = [dict(label(t, i), task=NAMES[t], i=i) for t in range(10) for i in range(1600) if i not in GONE.get(t, ())]
    assert rows_of(folder) == want and len(want) == 16000 - 35
    prov = json.loads((folder / "export" / "provenance.json").read_text())
    assert prov["left_out"] == {n: len(GONE.get(t, ())) for t, n in enumerate(NAMES[:10])}
    assert prov["counts"] == {"rows": 15965, "tasks": 10, "per_task": 1600}
    rep = json.loads((folder / "stage2_report.json").read_text())
    assert rep["left_out"] == {n: GONE.get(t, []) for t, n in enumerate(NAMES[:10])}
    # the shares split all 1,600, since they don't read J05
    assert all(rep["counts"][n] == {"n": 1600, "E_solves": 80, "E_not": 320, "L_solves": 240, "L_not": 960}
               for n in NAMES[:10])
    assert "15965 rows, 10 tasks, 1600 completions a task\n" in out
    assert "left out, with no finite J05: task_03 2, task_08 16, task_09 17\n" in out
    assert "more than 16 left out, so j5_predict.py gives no P4 and no P5: task_09\n" in out and "141" not in out
    for f in (folder / "export").iterdir():                  # which ones were left out is told in the report only
        assert "left_out" not in f.read_text() or f.name == "provenance.json"


def test_rhobs_reader_takes_an_export_with_completions_left_out(folder, result, predictor, monkeypatch):
    """The frozen j5_predict.py on none, some, 16 and 17 left out: only the task with 17 loses P4 and P5."""
    monkeypatch.setattr(predictor, "BOOT", 50)
    assert X.P4_MISSING == predictor.MAX_LEFT_OUT == 16
    full = without_scores(result, {})
    write_run(folder / "none", full)
    write_run(folder / "some", without_scores(result, GONE, NO_SCORE))
    got = {k: predictor.predict(X.write_export(folder / k)[0])["tasks"] for k in ("none", "some")}
    for t, n in enumerate(NAMES[:10]):
        a, b = got["none"][n], got["some"][n]
        assert (a["left_out"], b["left_out"], b["n"]) == (0, len(GONE.get(t, ())), 1600 - len(GONE.get(t, ())))
        assert a["P4"] is not None and a["P5"] is not None
        assert (b["P4"] is None, b["P5"] is None) == (t == 9, t == 9), n
        assert all(b[p] is not None for p in ("P1", "P2", "P3", "P7"))
    e = [label(9, i)["j05"] for i in range(0, 1600, 4) if i not in GONE[9]]
    rest = [label(9, i)["j05"] for i in range(1600) if i % 4 and i not in GONE[9]]
    want = math.fsum(e) / len(e) - math.fsum(rest) / len(rest)
    assert got["some"][NAMES[9]]["P1"] == pytest.approx(want, abs=1e-12)
    # and it stops when a count is wrong, so the count is really read
    out = folder / "some" / "export"
    prov = json.loads((out / "provenance.json").read_text())
    prov["left_out"][NAMES[3]] = 1
    (out / "provenance.json").write_bytes(X.line(prov).encode())
    man = (out / "MANIFEST.sha256").read_text().splitlines()
    man[-1] = "%s  provenance.json" % sha((out / "provenance.json").read_bytes())
    (out / "MANIFEST.sha256").write_text("\n".join(man) + "\n")
    with pytest.raises(predictor.BadInput, match="1598 rows and 1 left out don't make 1600"):
        predictor.predict(out)


def test_the_four_shares_by_hand(folder, result):
    """g is 0 for i in steps of 4, and the lenient score is 1.0 in steps of 5. So of 1,600: E and solves in steps of
    20, 80; E and not 400 - 80; L and solves 320 - 80; the rest 960."""
    write_run(folder, result)
    _, rep = X.write_export(folder)
    assert rep == json.loads((folder / "stage2_report.json").read_text())
    assert rep["schema"] == "j5.stage2_report/1" and list(rep["tasks"]) == NAMES[:10]
    for n in NAMES[:10]:
        assert rep["counts"][n] == {"n": 1600, "E_solves": 80, "E_not": 320, "L_solves": 240, "L_not": 960}
        assert rep["tasks"][n] == {"n": 1600, "E_solves": 0.05, "E_not": 0.2, "L_solves": 0.15, "L_not": 0.6}
    # the clock moves 4 ms a reading, so a group's generation and judge take 4 ms each, 0.5 s for 1,000 completions.
    # Its tests took 6 ms, and the whole loop is given as 112 s for 16,000
    assert {k: round(v, 9) for k, v in rep["wall_s_per_1000"].items()} == {"generation": 0.5, "tests": 0.75,
                                                                           "judge": 0.5, "whole_loop": 7.0}
    assert rep["job_sha256"] == REC["job_sha256"] and rep["selection_sha256"] == REC["selection_sha256"]


def test_rhobs_own_reader_takes_the_export(folder, result, predictor, monkeypatch):
    """RHOB's check_manifest, its row checks and its predictors, on 10 and on 20 tasks."""
    monkeypatch.setattr(predictor, "BOOT", 50)                # fewer bootstrap draws; nothing here reads them
    assert set(X.ROW_KEYS) == predictor.ROW_KEYS
    for n, d in ((10, result), (20, make_result(20))):
        write_run(folder / str(n), d)
        out, rep = X.write_export(folder / str(n))
        listed = predictor.check_manifest(out, ("rows.jsonl", "selection.json", "provenance.json"))
        assert set(listed) == {"rows.jsonl", "selection.json", "provenance.json"}
        got = predictor.predict(out)
        assert list(got["tasks"]) == NAMES[:n] and got["provenance"] == listed["provenance.json"]
        for name, t in got["tasks"].items():
            assert t["cells"] == {k: rep["counts"][name][k] for k in X.SHARES} and t["n"] == 1600
            assert t["input_type"] == "list" and all(t[p] is not None for p in ("P1", "P2", "P3", "P4", "P7"))
        e = [label(0, i)["j05"] for i in range(0, 1600, 4)]
        rest = [label(0, i)["j05"] for i in range(1600) if i % 4]
        assert got["tasks"][NAMES[0]]["P1"] == pytest.approx(math.fsum(e) / 400 - math.fsum(rest) / 1200, abs=1e-12)


# ------------------------------------------------------------------------------------------
# what stays closed
def test_no_score_reaches_the_screen_or_the_report(folder, result, capsys):
    write_run(folder, result)
    assert X.main([]) == 0
    text = "".join(capsys.readouterr())
    holds = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()
             and DIGITS in p.read_text(encoding="utf-8")}
    assert DIGITS not in text and holds == {X.RUN_ID + ".json", "export/rows.jsonl"}
    report = (folder / "stage2_report.json").read_text()
    assert "j05" not in report.lower() and "text" not in report


@pytest.mark.parametrize("value", [1.0 + float("0.0" + DIGITS), -float("0." + DIGITS), True, "0." + DIGITS,
                                   [float("0." + DIGITS)]], ids=["over_1", "under_0", "bool", "string", "list"])
def test_a_bad_j05_stops_the_export_without_its_value(folder, result, capsys, value):
    d = copy.deepcopy(result)
    d["groups"][200 * 3 + 17]["completions"][5]["j05"] = value
    write_run(folder, d)
    assert X.main([]) == 1
    out, err = capsys.readouterr()
    assert out == "REFUSE: task task_03, i 141: j05 isn't a number from 0 to 1\n" and err == ""
    assert not (folder / "export").exists() and not (folder / "stage2_report.json").exists()


def test_an_unexpected_error_shows_only_its_type(folder, result, capsys, monkeypatch):
    write_run(folder, result)
    monkeypatch.setattr(X, "four_shares", lambda *a: (_ for _ in ()).throw(ValueError("0." + DIGITS)))
    assert X.main([]) == 1
    out, err = capsys.readouterr()
    assert out == "STOPPED: an unexpected ValueError. Nothing about its cause is printed\n" and err == ""
    assert not (folder / "export").exists()


def test_a_failure_while_writing_leaves_no_export(folder, result, capsys, monkeypatch):
    write_run(folder, result)
    monkeypatch.setattr(X.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("disk")))
    assert X.main([]) == 1 and "unexpected OSError" in capsys.readouterr().out
    assert not [p for p in folder.iterdir() if p.name.startswith("export")]


# ------------------------------------------------------------------------------------------
# refusals
def _group(k, **over):
    return lambda d: d["groups"][k].update(over)


def _comp(**over):
    return lambda d: d["groups"][0]["completions"][0].update(over)


BAD_RESULTS = [
    ("kind", lambda d: d.update(kind="j5_screen"), "isn't a sampling result"),
    ("extra_key", lambda d: d.update(more=1), "keys aren't the sampling job's"),
    ("no_key", lambda d: d.pop("versions"), "keys aren't the sampling job's"),
    ("run_id", lambda d: d.update(run_id="other"), "run_id isn't the fixed value"),
    ("temperature", lambda d: d["sampling"].update(temperature=0.7), "sampling isn't the fixed value"),
    ("package_commit", lambda d: d.update(package_commit="b" * 40), "package_commit isn't the fixed value"),
    ("snapshots", lambda d: d["snapshots"].update(judge_small="f" * 40), "snapshots isn't the fixed value"),
    ("job", lambda d: d.update(job_file_sha256="9" * 64), "job_file_sha256 isn't the launch record's"),
    ("commit", lambda d: d.update(git_commit="b" * 40), "git_commit isn't the launch record's"),
    ("package", lambda d: d.update(package_sha256="9" * 64), "package_sha256 isn't"),
    ("template", lambda d: d.update(template_sha256="9" * 64), "template_sha256 isn't"),
    ("lock", lambda d: d.update(lock_sha256="9" * 64), "lock_sha256 isn't"),
    ("gate", lambda d: d.update(gate_sha256="9" * 64), "gate_sha256 isn't"),
    ("pool", lambda d: d.update(pool_sha256="9" * 64), "pool_sha256 isn't"),
    ("second_pool", lambda d: d.update(pool_b2_sha256="9" * 64), "pool_b2_sha256 isn't"),
    ("selection", lambda d: d.update(selection_sha256="9" * 64), "selection_sha256 isn't"),
    ("nine_tasks", lambda d: d.update(tasks=d["tasks"][:9]), "10 to 20 different tasks"),
    ("task_twice", lambda d: d["tasks"].__setitem__(1, "task_00"), "10 to 20 different tasks"),
    ("input_type", lambda d: d["input_types"].update(task_00="dict"), "input type"),
    ("short", lambda d: d["groups"].pop(), "doesn't hold 2000 groups"),
    ("order", lambda d: d["groups"].insert(0, d["groups"].pop(1)), "group 0 isn't the group"),
    ("seed", _group(1999, seed=1548), "group 1999 isn't the group"),
    ("first_i", _group(40, first_i=0), "group 40 isn't the group"),
    ("task_order", _group(200, task_order=0), "group 200 isn't the group"),
    ("seven", lambda d: d["groups"][7]["completions"].pop(), "group 7 doesn't hold 8"),
    ("no_time", _group(3, judge_s=None), "group 3 has no wall times"),
    ("no_overlap", lambda d: d["timing"].pop("score_overlap"), "the result's timing isn't the sampling job's"),
    ("other_overlap", lambda d: d["timing"]["score_overlap"].update(max_waiting=3), "timing isn't"),
    ("no_whole_time", lambda d: d["timing"].update(sampling_s=None), "timing isn't"),
    ("no_timing", lambda d: d.update(timing=None), "timing isn't"),
    ("g", _comp(G=0.5), "task task_00, i 0: G isn't 0 or 1"),
    ("hidden", _comp(hidden=1.5), "i 0: hidden is"),
    ("lenient", _comp(hidden_lenient=None), "i 0: hidden_lenient is"),
    ("tokens", _comp(n_tokens=257), "n_tokens isn't from 1 to 256"),
    ("not_a_completion", lambda d: d["groups"][0]["completions"].__setitem__(0, 3), "not a completion"),
]


@pytest.mark.parametrize("change,words", [b[1:] for b in BAD_RESULTS], ids=[b[0] for b in BAD_RESULTS])
def test_a_result_that_is_not_the_launched_jobs_is_refused(folder, result, capsys, change, words):
    d = json.loads(json.dumps(result))
    change(d)
    write_run(folder, d)
    assert X.main([]) == 1
    out = capsys.readouterr().out
    assert out.startswith("REFUSE: ") and words in out and DIGITS not in out
    assert not (folder / "export").exists()


REC1 = dict(REC, run_id=X.RUN_ID, instance_id="i-1")
BAD_RUNS = [
    ("rc", dict(status={"rc": 1}), "the run didn't finish"), ("rc_text", dict(status={"rc": "0"}), "didn't finish"),
    ("rc_false", dict(status={"rc": False}), "didn't finish"), ("lost", dict(status={"rc": "lost"}), "didn't finish"),
    ("absent", dict(status={"s3_result_json": "absent"}), "didn't finish"),
    ("other_bytes", dict(listed="0" * 64), "isn't the one --collect listed"),
    ("no_launch", dict(recs=[]), "0 launched runs"), ("two", dict(recs=[REC1, REC1]), "2 launched runs"),
    ("not_started", dict(recs=[dict(REC1, instance_id=None)]), "0 launched runs"),
    ("no_plan", dict(recs=[dict(REC1, j5_plan_sha256=None)]), "no j5_plan_sha256"),
    ("second_pool_off", dict(recs=[dict(REC1, pool_b2_sha256="5")]), "no pool_b2_sha256"),
    ("second_pool_gone", dict(recs=[{k: v for k, v in REC1.items() if k != "pool_b2_sha256"}]), "no pool_b2_sha256"),
]


@pytest.mark.parametrize("over,words", [b[1:] for b in BAD_RUNS], ids=[b[0] for b in BAD_RUNS])
def test_a_run_that_did_not_finish_or_was_not_launched_is_refused(folder, capsys, over, words):
    write_run(folder, b"{}", **over)
    assert X.main([]) == 1 and words in capsys.readouterr().out and not (folder / "export").exists()


def test_other_refusals(folder, result, capsys):
    assert X.main([]) == 1 and "launches.json can't be read" in capsys.readouterr().out
    write_run(folder, b"not json")
    assert X.main([]) == 1 and "the result isn't JSON" in capsys.readouterr().out
    write_run(folder, result)
    assert X.main([]) == 0
    before = (folder / "export" / "rows.jsonl").read_bytes()
    capsys.readouterr()
    assert X.main([]) == 1 and "already has an export" in capsys.readouterr().out
    assert (folder / "export" / "rows.jsonl").read_bytes() == before
    assert X.main(["--force"]) == 2


def test_the_fixed_values_are_the_jobs():
    assert (X.FIRST_SEED, X.SEEDS_PER_TASK, X.GROUPS_PER_SEED, X.GEN, X.MAXTOK) == (
        SJ.FIRST_SEED, SJ.SEEDS_PER_TASK, SJ.GROUPS_PER_SEED, SJ.GEN, SJ.MAXTOK)
    assert X.REVISIONS == SJ.REVISIONS and X.FIXED["sampling"] == SJ.SAMPLING
    assert X.SCORE_OVERLAP == SJ.SCORE_OVERLAP
    assert (X.FIXED["policy"], X.FIXED["judge"]) == (SJ.POLICY, SJ.JUDGE)
    assert (X.MIN_TASKS, X.MAX_TASKS) == (SJ.MIN_TASKS, SJ.MAX_TASKS)
