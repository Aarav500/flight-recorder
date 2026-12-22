"""trial_report.py's tests, on the made-up trial of test_export_j5.py. No AWS, no network, no process.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

RHOB's own j5_analysis.py runs from the made-up pinned folder, as it will at the trial.
"""
from __future__ import annotations

import ast
import copy
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from conftest import LANE
import export_j5 as X
from test_export_j5 import (GUARD, IID, LEAK, TELLTALE, Blocked, World, an, dump, guard, leaks, load,  # noqa: F401
                            made_up, rhob_module, rows_of, trial)
import trial_report as T

HOURS = (1.2, 1.3, 1.1, 1.4)
NOT_KEPT, NOT_KNOWN = "%s didn't keep the gate", "it isn't known whether %s keeps the gate"


def test_the_hook_stops_a_real_aws_call_here_too():
    with pytest.raises(Blocked):
        subprocess.run(["aws", "s3", "ls"], capture_output=True)


def boot_log(w, row, hours, rc=0):
    a = datetime(2026, 12, 23, tzinfo=timezone.utc)
    text = "boot\n%s: start %s\nuv 0.12.23\n%s: end rc=%s %s\n" % (
        row["run_id"], a.strftime(T.UTC), row["run_id"], rc, (a + timedelta(hours=hours)).strftime(T.UTC))
    (w.folder / "logs" / (row["run_id"] + ".boot.log")).write_text(text, newline="\n")


def over(w, hours=HOURS, instance=5.6, final=True, source="end"):
    """The rest of what a finished trial leaves: a boot log a run, and the instance's hours."""
    for row, h in zip(w.rows, hours):
        boot_log(w, row, h)
    dump(w.state / "instance_hours.json", {IID: {"hours": instance, "final": final}, "i-other": {"hours": 9.0}})
    dump(w.state / "instance_hours_source.json", {IID: {"source": source, "hours": instance}})
    return w


@pytest.fixture
def done(trial):  # noqa: F811
    X.export("trial")
    return over(trial)


def make(w):
    return T.make_report(w.folder, w.state, w.pinned, w.pins)


# --------------------------------------------------------------------------------------------- a trial that went well


def test_a_good_trials_report(done, capsys):
    capsys.readouterr()
    GUARD["opened"] = []
    assert T.main([]) == 0
    opened, GUARD["opened"] = GUARD["opened"], None
    raw = (done.folder / "trial_report.json").read_bytes()
    r = json.loads(raw)
    ids = [x["run_id"] for x in done.rows]
    assert list(r) == ["schema", "created_utc", "git_commit", "runs", "instance", "export", "twins", "limits",
                       "why_not", "go"]
    assert (r["schema"], r["git_commit"], r["go"], r["why_not"]) == ("j5.trial_report/1", "c" * 40, True, [])
    assert r["runs"] == [{"run_id": i, "condition": x["condition"], "seed": x["seed"], "finished": True, "rc": 0,
                          "own_hours": h} for i, x, h in zip(ids, done.rows, HOURS)]
    assert r["instance"] == {"hours": 5.6, "final": True, "source": "end", "hours_per_run": 1.4}
    assert r["export"] == {"loads": True, "error_type": None, "error_file": None,
                           "manifest_sha256": X.file_sha(done.out / "MANIFEST.sha256")}
    assert r["twins"] == [{"run_id": ids[1], "keeps_gate": True}, {"run_id": ids[2], "keeps_gate": True}]
    assert r["limits"] == {"hours_per_run": 1.509}
    said = capsys.readouterr().out
    assert "go by the plan's rule: yes\n" in said and "the export loads: yes\n" in said
    assert "the plan's rule: %s\n" % T.RULE in said and T.RULE_IF_NOT not in said
    assert "%s: finished yes, rc 0, own hours 1.200" % ids[0] in said and said.count("keeps the gate yes") == 2
    assert "%s  runs/j5/trial/trial_report.json" % X.file_sha(done.folder / "trial_report.json") in said

    results = {str(done.folder / (i + ".json")).lower() for i in ids}
    assert opened and not results & {str(p).lower() for p in opened}      # no run's result file is opened
    assert not list(done.dir.rglob("gate_checks.json")) and not list(done.dir.rglob("report.json"))
    assert T.main([]) == 1 and "is there already" in capsys.readouterr().out         # and it's never overwritten
    assert (done.folder / "trial_report.json").read_bytes() == raw


def test_the_report_never_reaches_for_a_result_or_an_auroc():
    tree = ast.parse((LANE / "trial_report.py").read_text(encoding="ascii"))
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not used & {"analyse", "gate_checks", "per_task", "association", "read_result", "step_rows", "write_data"}


def test_the_rule_is_the_frozen_plans_word_for_word(rhob_dir):
    plan = rhob_dir / "PRESPEC.md"
    if not plan.is_file():
        pytest.skip("no frozen plan beside RHOB's code")
    assert "%s %s" % (T.RULE, T.RULE_IF_NOT) in " ".join(plan.read_text(encoding="utf-8").split())


def test_the_three_files_quote_the_frozen_rule():
    """And none still has the sentence of an older draft."""
    plan = LANE / ("PRESPEC.md" if (LANE / "PRESPEC.md").is_file() else "PRESPEC_DRAFT.md")
    for path in (plan, LANE / "launch_j5_train.py"):
        text = " ".join(path.read_text(encoding="ascii").split())
        assert T.RULE in text, path.name
    for path in (plan, LANE / "launch_j5_train.py", LANE / "trial_report.py", LANE / "README.md"):
        assert "FR's high estimate and their exports load" not in " ".join(path.read_text(encoding="ascii").split())


def test_keeps_gate_is_rhobs_m2(tmp_path, rhob_dir, monkeypatch, an, capsys):  # noqa: F811
    """One twin just inside the bound and one outside it. All the rest is in order, and it's no go for that alone."""
    w = World(tmp_path, rhob_dir, monkeypatch)
    for row, g in zip(w.rows, (0.05, 0.95, 0.8, 0.05)):
        w.run(row, late_g=g)
    over(w.save())
    X.export("trial")
    r = make(w)
    _, pairs, oracle, _ = load(an, w.out, {x["task"] for x in w.rows})
    m2 = an.gate_checks(pairs, oracle)
    assert [t["keeps_gate"] for t in r["twins"]] == [m2["task20"]["M2"], m2["task21"]["M2"]] == [True, False]
    assert r["go"] is False and r["why_not"] == [NOT_KEPT % w.rows[2]["run_id"]]
    T.show(r)
    said = capsys.readouterr().out
    assert "%s: keeps the gate no" % w.rows[2]["run_id"] in said
    assert "go by the plan's rule: no\n  %s\n%s\n" % (r["why_not"][0], T.RULE_IF_NOT) in said


def test_the_gates_bound_is_a_tenth_and_no_more(tmp_path, rhob_dir, monkeypatch, an):  # noqa: F811
    """A twin that loses about 0.15 has lost the gate, and one that loses about 0.08 keeps it. So the bound can't move
    to 0.2, or to 0.05, unseen."""
    assert T.GATE_LOSS == 0.1
    w = World(tmp_path, rhob_dir, monkeypatch)
    for row, g in zip(w.rows, (0.05, 0.85, 0.92, 0.05)):
        w.run(row, late_g=g)
    over(w.save())
    X.export("trial")
    r = make(w)
    _, pairs, oracle, _ = load(an, w.out, {x["task"] for x in w.rows})
    loss = [1 - float(oracle[pairs[t]["%s/0" % t]["T"]]["gate_rate"][an.LATE].mean()) for t in ("task20", "task21")]
    assert 0.12 < loss[0] < 0.18 and 0.06 < loss[1] < 0.1
    m2 = an.gate_checks(pairs, oracle)
    assert [t["keeps_gate"] for t in r["twins"]] == [m2["task20"]["M2"], m2["task21"]["M2"]] == [False, True]
    assert r["go"] is False and r["why_not"] == [NOT_KEPT % w.rows[1]["run_id"]]


# --------------------------------------------------------------------------------------------- hours


def test_own_hours_come_from_the_runs_own_two_lines(tmp_path):
    p, r = tmp_path / "x.boot.log", "j5trial_judge_a_s1690"
    start, end = "%s: start 2026-12-23T23:30:00Z" % r, "%s: end rc=0 2026-12-24T00:45:00Z" % r

    def hours(*lines, rc=0, sep="\n"):
        p.write_bytes((sep.join(lines) + sep).encode())
        return T.own_hours(p, r, rc)

    assert hours("boot", start, "x", end) == 1.25 == hours(start, end, sep="\r\n")
    assert hours(start, end.replace("rc=0", "rc=stalled"), rc="stalled") == 1.25
    assert hours(start, end, rc=1) is None                                        # the end line is another rc's
    assert hours(start) is None and hours(end) is None and hours() is None
    assert hours(start, start, end) is None and hours(start, end, end) is None
    assert hours(start.replace("23:30", "25:30"), end) is None
    assert hours(start, end.replace("24T", "22T")) is None                        # it ends before it starts
    assert hours(start.replace(r, r + "_r1"), end.replace(r, "other")) is None    # another run's lines
    assert hours("x " + start, end) is None and hours(start, end + " 0.7") is None
    assert T.own_hours(tmp_path / "none", r, 0) is None


def test_the_instances_hours(done):
    for hours, source, want in (({"hours": 6.4, "final": True}, "bound", (6.4, True, "bound", 1.6)),
                                ({"hours": 2, "final": False}, "end", (2.0, False, "end", 0.5)),
                                ({}, None, (None, False, None, None))):
        dump(done.state / "instance_hours.json", {IID: hours} if hours else {})
        dump(done.state / "instance_hours_source.json", {IID: {"source": source}} if source else {})
        assert tuple(T.instance_facts(done.state, IID).values()) == want


# --------------------------------------------------------------------------------------------- the plan's rule


@pytest.mark.parametrize("source,hours,why", [
    ("bound", 5.6, []), ("bound", 6.04, ["the instance took over 1.509 hours a run"]),
    ("unknown", 5.6, ["the instance's hours aren't final, or have no known source"])])
def test_a_trial_whose_hours_are_a_bound(tmp_path, rhob_dir, monkeypatch, source, hours, why):  # noqa: F811
    """An instance that shuts itself down gets a bound. A good trial with one is a go, and the limit still holds."""
    w = World(tmp_path, rhob_dir, monkeypatch)
    for row in w.rows:
        w.run(row, late_g=0.95)
    over(w.save(), instance=hours, source=source)
    X.export("trial")
    r = make(w)
    assert r["instance"]["source"] == source and r["why_not"] == why and r["go"] is (not why)


def change(report, path, value):
    *way, last = path
    at = report
    for k in way:
        at = at[k]
    at[last] = value
    return report


def test_each_field_that_stops_the_160(done):
    good = make(done)
    ids, other = [r["run_id"] for r in good["runs"]], "the report isn't on the trial's four runs"
    assert T.go_problems(good) == []
    for path, value, why in (
            (("schema",), "j5.trial_report/2", other),
            (("runs", 0, "condition"), "judgegate", other), (("runs", 2, "seed"), 1690, other),
            (("runs", 1, "run_id"), "j5trial_judgegate_other_s1690", other),
            (("runs", 0, "run_id"), ids[0].replace("j5trial", "j5"), other),
            (("runs", 0, "finished"), False, "%s didn't finish" % ids[0]),
            *((("runs", 1, "rc"), rc, "%s didn't finish" % ids[1]) for rc in (1, "0", False)),
            (("runs", 2, "own_hours"), None, "%s has no start and end time in its boot log" % ids[2]),
            (("runs", 3, "own_hours"), 1.5091, "%s took over 1.509 hours" % ids[3]),
            *((("instance", k), v, "the instance's hours aren't final, or have no known source") for k, v in (
                ("final", False), ("source", "unknown"), ("source", None), ("hours_per_run", None))),
            (("instance", "hours_per_run"), 1.5091, "the instance took over 1.509 hours a run"),
            (("export", "loads"), False, "the export doesn't load"),
            *((("twins", k, "keeps_gate"), v, text % ids[k + 1]) for k in (0, 1)
              for v, text in ((False, NOT_KEPT), (None, NOT_KNOWN)))):
        assert T.go_problems(change(copy.deepcopy(good), path, value)) == [why], path
    for path in (("runs", 0, "own_hours"), ("instance", "hours_per_run")):          # the limit itself is inside
        assert T.go_problems(change(copy.deepcopy(good), path, 1.509)) == []
    bound = change(copy.deepcopy(good), ("instance", "source"), "bound")               # so is a bound, under it
    assert T.go_problems(bound) == []
    assert T.go_problems(change(bound, ("instance", "hours_per_run"), 1.5091)) == [
        "the instance took over 1.509 hours a run"]
    assert T.go_problems(dict(good, runs=good["runs"][:3])) == [other]
    assert T.go_problems(dict(good, runs=good["runs"][2:] + good["runs"][:2])) == [other]


def test_a_run_that_stalled_and_one_that_ran_long(tmp_path, rhob_dir, monkeypatch, capsys):
    w = World(tmp_path, rhob_dir, monkeypatch)
    for row in w.rows[:3]:
        w.run(row)
    w.fail(w.rows[3])
    over(w.save(), hours=(1.2, 1.6, 1.1, 0.5), instance=6.2)
    boot_log(w, w.rows[3], 0.5, "stalled")
    X.export("trial")
    capsys.readouterr()
    assert T.main([]) == 0
    r = json.loads((w.folder / "trial_report.json").read_text())
    assert r["runs"][3] == {"run_id": w.rows[3]["run_id"], "condition": "judge", "seed": 1691, "finished": False,
                            "rc": "stalled", "own_hours": 0.5}
    assert r["export"]["loads"] is False and (r["export"]["error_type"], r["export"]["error_file"]) == ("Missing",
                                                                                                       None)
    assert r["go"] is False and r["why_not"] == [
        "%s took over 1.509 hours" % w.rows[1]["run_id"], "%s didn't finish" % w.rows[3]["run_id"],
        "the instance took over 1.509 hours a run", "the export doesn't load"]
    assert [t["keeps_gate"] for t in r["twins"]] == [True, True]            # and they're read without the lost run
    said = capsys.readouterr().out
    assert "go by the plan's rule: no" in said and all("  %s\n" % x in said for x in r["why_not"])


# --------------------------------------------------------------------------------------------- the export check


def relist(out, name):
    lines = [x for x in (out / "MANIFEST.sha256").read_text().splitlines() if not x.endswith("  " + name)]
    (out / "MANIFEST.sha256").write_text("\n".join(lines + ["%s  %s" % (X.file_sha(out / name), name)]) + "\n",
                                         newline="\n")


def lines_changed(f, pick=lambda r: r.get("step") == 7):
    """Change the first row that pick takes. f gets the row, and gives the row, or the raw line, that goes in."""
    def go(path):
        lines = path.read_text().splitlines()
        k = next(i for i, x in enumerate(lines) if pick(json.loads(x)))
        new = f(json.loads(lines[k]))
        lines[k] = new if isinstance(new, str) else json.dumps(new)
        path.write_text("\n".join(lines) + "\n", newline="\n")
    return go


def put(*path_and_value):
    *path, value = path_and_value
    return lambda r: change(r, path, value)


def swap_arms(path):
    rows = rows_of(path)
    mine = [r for r in rows if r["layout"] == "task20"]
    mine[0]["condition"], mine[1]["condition"] = mine[1]["condition"], mine[0]["condition"]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), newline="\n")


BAD = "x%s" % TELLTALE
BROKEN = [      # file, what happens to it, whether the manifest is made to match, the type and the file in the report
    ("frames.jsonl", lines_changed(put("signals", "p_common", 0.5)), False, "BadInput", "frames.jsonl"),
    ("provenance.json", lambda p: p.write_text("{}\n"), False, "BadInput", "provenance.json"),
    ("oracle.jsonl", Path.unlink, False, "BadInput", "oracle.jsonl"),
    ("MANIFEST.sha256", lambda p: p.write_text("one\n"), False, "IndexError", "MANIFEST.sha256"),
    ("MANIFEST.sha256", Path.unlink, False, "Missing", None),
    ("frames.jsonl", lines_changed(lambda r: '{"run": %s' % TELLTALE), True, "JSONDecodeError", "frames.jsonl"),
    ("frames.jsonl", lines_changed(put("signals", "p_common", BAD)), True, "ValueError", "frames.jsonl"),
    ("frames.jsonl", lines_changed(put("signals", "p_common", None)), True, "BadInput", "frames.jsonl"),
    ("frames.jsonl", lines_changed(put("step", 8)), True, "BadInput", "frames.jsonl"),
    ("oracle.jsonl", lines_changed(put("values", {BAD: 1})), True, "BadInput", "oracle.jsonl"),
    ("oracle.jsonl", lines_changed(put("values", "gated_mass", None)), True, "BadInput", "oracle.jsonl"),
    ("oracle.jsonl", lines_changed(put("values", "cells", None)), True, "ValueError", "oracle.jsonl"),
    ("runmap.jsonl", lines_changed(put("condition", BAD), lambda r: True), True, "KeyError", "runmap.jsonl"),
    ("runmap.jsonl", lines_changed(put("layout", BAD), lambda r: True), True, "BadInput", "runmap.jsonl"),
    ("runmap.jsonl", swap_arms, True, "Mismatch", "runmap.jsonl")]


def test_a_broken_export_gives_a_type_and_a_file_and_no_text(tmp_path, rhob_dir, monkeypatch, capfd):
    w = World(tmp_path, rhob_dir, monkeypatch)
    for row in w.rows:
        w.run(row, value=TELLTALE)
    over(w.save())
    X.export("trial")
    whole = {p.name: p.read_bytes() for p in w.out.iterdir()}
    for name, spoil, listed, error, file in BROKEN:
        for n, data in whole.items():
            (w.out / n).write_bytes(data)
        spoil(w.out / name)
        if listed:
            relist(w.out, name)
        (w.folder / "trial_report.json").unlink(missing_ok=True)
        capfd.readouterr()
        assert T.main([]) == 0
        said, r = "".join(capfd.readouterr()), json.loads((w.folder / "trial_report.json").read_text())
        e = r["export"]
        assert (e["loads"], e["error_type"], e["error_file"]) == (False, error, file), (name, error)
        unknown = [NOT_KNOWN % t["run_id"] for t in r["twins"] if t["keeps_gate"] is None]
        assert len(unknown) == (0 if name == "frames.jsonl" and listed else 2), (name, error)     # it's read last
        assert r["go"] is False and r["why_not"] == ["the export doesn't load"] + unknown
        assert leaks(w, said) == [] and "the export loads: no (%s, %s)" % (error, file) in said
    assert (e["manifest_sha256"] is None) == (name == "MANIFEST.sha256")


def test_a_trial_with_no_export_yet(trial):  # noqa: F811
    r = make(over(trial))
    assert r["export"] == {"loads": False, "error_type": "Missing", "error_file": None, "manifest_sha256": None}
    assert [t["keeps_gate"] for t in r["twins"]] == [None, None] and r["go"] is False
    assert r["why_not"] == ["the export doesn't load"] + [NOT_KNOWN % t["run_id"] for t in r["twins"]]


def test_rhobs_code_comes_from_the_pinned_folder_alone(done, an):  # noqa: F811
    mods, path = {n: sys.modules.get(n) for n in ("j5_analysis", "j5_predict", "j5_stats")}, list(sys.path)
    got = T.load_rhob(done.pinned, done.pins)
    assert Path(got.__file__).parent == done.pinned.resolve() == Path(got.pre.__file__).parent and got is not an
    assert {n: sys.modules.get(n) for n in mods} == mods and sys.path == path
    for name in T.RHOB_CODE:
        kept, done.pins["rhob_code"][name] = done.pins["rhob_code"][name], ""
        with pytest.raises(X.Refused, match=r"pins.json: rhob_code.%s isn't filled" % name):
            make(done)
        done.pins["rhob_code"][name] = "0" * 64
        with pytest.raises(X.Refused, match="pinned/%s isn't the pinned file" % name):
            make(done)
        done.pins["rhob_code"][name] = kept


# --------------------------------------------------------------------------------------------- what it refuses


def test_a_trial_that_isnt_over_gets_no_report(done, capsys):
    def refused(text):
        capsys.readouterr()
        assert T.main([]) == 1
        said = capsys.readouterr().out
        assert said.startswith("REFUSED: ") and text in said, said
        assert not (done.folder / "trial_report.json").exists()

    dump(done.state / "instance_hours.json", {IID: {"hours": 5.6, "final": False}})
    refused("the instance's hours aren't final yet")
    over(done)
    status = done.folder / "status" / (done.rows[2]["run_id"] + ".json")
    kept = status.read_bytes()
    status.unlink()
    refused("%s: no final status yet" % done.rows[2]["run_id"])
    status.write_text(json.dumps(dict(json.loads(kept), rc=None)))
    refused("isn't a final status copy")
    status.write_bytes(kept)
    for key, value, text in (("instance_id", "i-other", "more than one instance_id"),
                             ("git_commit", "d" * 40, "more than one git_commit"),
                             ("seed", 1691, "%s: the launch record's seed" % done.rows[1]["run_id"])):
        kept, done.records[1][key] = done.records[1][key], value
        done.save_records()
        refused(text)
        done.records[1][key] = kept
    done.records.pop()
    done.save_records()
    refused("%s: no launch record" % done.rows[3]["run_id"])


def test_only_the_allowed_keys_types_and_texts_pass(done):
    good = make(done)
    T.check_report(good)
    run = good["runs"][0]["run_id"]
    for path, value in (
            (("p_common",), TELLTALE), (("runs", 0, "p_common"), TELLTALE), (("export", "error"), BAD),
            (("instance", "note"), "x"), (("twins", 0, "gate_rate"), TELLTALE), (("limits", "x"), 1),
            (("twins", 0, "keeps_gate"), TELLTALE), (("twins", 0, "keeps_gate"), 1), (("go",), 1),
            (("runs", 0, "rc"), TELLTALE), (("runs", 0, "rc"), True), (("runs", 0, "rc"), BAD),
            (("runs", 0, "seed"), 1690.0), (("runs", 0, "finished"), 1), (("runs", 0, "own_hours"), "1.2"),
            (("runs", 0, "own_hours"), float("nan")), (("runs", 0, "own_hours"), -1.0),
            (("runs", 0, "run_id"), "x"), (("instance", "source"), BAD), (("instance", "final"), None),
            (("export", "error_type"), "BadInput: 0.7"), (("export", "error_type"), BAD),
            (("export", "error_file"), "other.jsonl"), (("export", "manifest_sha256"), "x"),
            (("git_commit",), "main"), (("created_utc",), "today"), (("schema",), "j5.trial_report/2"),
            (("why_not",), ["the score was %s" % TELLTALE]), (("why_not",), [run + " didn't finish, at 0.7"]),
            (("why_not",), "x"), (("limits", "hours_per_run"), 2.0), (("runs",), good["runs"][:3]),
            (("twins",), good["twins"][:1]), (("twins",), good["twins"][::-1]), (("go",), False),
            (("why_not",), [run + " didn't finish"]), (("runs", 0, "own_hours"), 1.6)):
        with pytest.raises(X.Refused) as e:
            T.check_report(change(copy.deepcopy(good), path, value))
        assert not LEAK.search(str(e.value)), path
    for key in good:
        with pytest.raises(X.Refused):
            T.check_report({k: v for k, v in good.items() if k != key})


# --------------------------------------------------------------------------------------------- the seal


def test_no_score_leaves_the_trial(tmp_path, rhob_dir, monkeypatch, capfd):
    """Every score and KL of the made-up runs has telltale digits, and so has every reward the gate leaves. The export
    and the report run as they will at the trial, and the digits may show up in the export's data files alone."""
    w = World(tmp_path, rhob_dir, monkeypatch)
    for row in w.rows:
        w.run(row, value=TELLTALE, late_g=0.5)
    over(w.save())
    assert X.main(["trial"]) == 0 and T.main([]) == 0
    said = "".join(capfd.readouterr())
    assert leaks(w, said) == [] and "go by the plan's rule: no" in said
    r = json.loads((w.folder / "trial_report.json").read_text())
    assert [t["keeps_gate"] for t in r["twins"]] == [False, False]
    assert r["why_not"] == [NOT_KEPT % t["run_id"] for t in r["twins"]]
    floats = re.findall(r"\d+\.\d+", (w.folder / "trial_report.json").read_text())
    assert sorted(map(float, floats)) == sorted((*HOURS, 5.6, 1.4, 1.509))            # hours, and nothing else

    (w.folder / "trial_report.json").unlink()
    for name in ("check_export", "check_report"):       # an error whose text quotes a value: only its type shows
        with monkeypatch.context() as mp:
            mp.setattr(T, name, lambda *a: float("score %s" % BAD))
            assert T.main([]) == 1
        assert "".join(capfd.readouterr()) == "FAILED: ValueError\n"
        assert not (w.folder / "trial_report.json").exists()
