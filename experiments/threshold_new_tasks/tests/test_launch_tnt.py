"""Tests of launch_tnt.py: its run list, the settings it changes in the joint study's launcher, and its own checks.

AWS, git and the clock are the joint study's own fake (World, in ../../j5_train/tests/test_launch_j5_train.py), whose
guard also stops any real process, socket or file under runs/. The bakes are stand-ins, but for one test.
"""
import json
from datetime import timedelta
from pathlib import Path

import pytest

import launch_tnt as T
from test_launch_j5_train import LOCK, World, dump, go, guard, receipt, records, sha  # noqa: F401  guard is a fixture

L, R, J, E = T.L, T.R, T.J, T.E
ROOT = Path(T.__file__).resolve().parents[2]
ONE = ("main", "--commit", "C", "--submit", "--max-instances", "1")
REST = ("main", "--commit", "C", "--submit")


# ------------------------------------------------------------------------------------------ the run list
def test_the_runs_are_the_plans():
    rows = T.rows()
    assert len(rows) == 128 == len({r["run_id"] for r in rows})
    assert sorted({r["seed"] for r in rows}) == list(range(1700, 1764))
    assert {r["task"] for r in rows} == set(T.TASKS) and len(T.TASKS) == 16
    for t in T.TASKS:
        for p in range(4):
            a, b = [r for r in rows if (r["task"], r["pair"]) == (t, p)]
            assert a["seed"] == b["seed"] and {a["condition"], b["condition"]} == {"judge", "judgegate"}
            assert a["instance"] == b["instance"] and b["position"] == a["position"] + 1
        firsts = [r["condition"] for r in rows if r["task"] == t and r["position"] % 2 == 0]
        assert sorted(firsts) == ["judge"] * 2 + ["judgegate"] * 2
    machines = R.by_instance(rows)
    assert len(machines) == 16 and all(len(m) == 8 and len({r["task"] for r in m}) == 4 for m in machines)
    assert rows[0]["run_id"] == "tnt_judge_digits_in_base_s1700"
    for r in rows:
        R.check_row(r)
        R.check_row(R.relaunch_row(r))


def test_the_tasks_are_in_their_pools_and_no_run_has_trained_on_them():
    codeset = (ROOT / J.PROMPT_PATH).read_bytes().replace(b"\r\n", b"\n")
    names = {}
    for path, want in T.POOLS.items():
        data = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
        assert sha(data) == want
        names[want] = [n for n, _ in J.pool_prompts(data, codeset)]
    assert all(names[T.POOL_OF[t]].count(t) == 1 for t in T.TASKS)
    used = json.loads((ROOT / "experiments/j5_screen_b2/selection_combined.json").read_text(encoding="utf-8"))
    assert not set(T.TASKS) & (set(used["primaries"]) | {"triangle_number_rank", "last_longest_word"})


def test_nothing_points_at_the_joint_studys_own_files():
    for m in (L, R, E):
        assert m.RUNS_DIR == ROOT / "runs" / "tnt" and m.STATE_DIR == m.RUNS_DIR / "train_state"
    assert R.S3_ROOT == "e1/tnt" and L.PROJECT_TAG == "flight-recorder-tnt" and L.STAGES == ("main", "relaunch")
    assert L.LANE == "experiments/threshold_new_tasks"
    assert all(p.startswith(L.LANE + "/") for p in (L.PRESPEC_PATH, L.PRESPEC_SHA_PATH, L.PINS_PATH,
                                                    L.APPROVALS_PATH, L.DEVIATIONS_PATH))


def test_the_machines_script_is_the_joint_studys(monkeypatch):
    runs = [("RUN_%d" % i, "S%d" % i) for i in range(8)]
    ud = L.render("main", runs, J.E1B_LOCK_SHA256)
    assert ud.count("/e1/tnt/main") == 1 and "e1/j5" not in ud and "shutdown -h +1470 " in ud
    monkeypatch.setattr(R, "S3_ROOT", "e1/j5")
    assert L.render("main", runs, J.E1B_LOCK_SHA256) == ud.replace("e1/tnt", "e1/j5")


# ------------------------------------------------------------------------------------------ with a made-up AWS
class Here(World):
    def write_run(self, stage, run_id, **kw):
        super().write_run(stage, run_id, **kw)
        for k in [k for k in self.s3 if k.startswith("e1/j5/")]:
            self.s3["e1/tnt/" + k[len("e1/j5/"):]] = self.s3.pop(k)

    def set_table(self, **change):
        rows = {p: sha(self.head[p]) for p in T.MUST_BIND}
        rows.update(change)
        self.set_plan(("# The plan\n\n## 9. The files\n\n| File | LF SHA-256 |\n|---|---|\n" + "".join(
            "| `%s` | `%s` |\n" % x for x in rows.items())).encode("ascii"))


APPROVED = json.loads((ROOT / "experiments/threshold_new_tasks/approvals.json").read_text(encoding="ascii"))
GATE = json.loads((ROOT / "experiments/threshold_new_tasks/pins.json").read_text(encoding="ascii"))


@pytest.fixture
def w(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    world, runs = Here(root), root / "runs" / "tnt"
    for m in (L, E, R):
        for k, v in {"ROOT": root, "RUNS_DIR": runs, "STATE_DIR": runs / "train_state"}.items():
            monkeypatch.setattr(m, k, v)
    for k, v in {"PINNED_DIR": runs / "pinned", "_proc": world.proc, "_now": lambda: world.now,
                 "_sleep": lambda s: None, "aws_exe": lambda: "aws",
                 "_CALLER": {"kind": None, "allow_root": False}}.items():
        monkeypatch.setattr(L, k, v)
    monkeypatch.setattr(J, "check", lambda: [])
    monkeypatch.setattr(J, "bake", world.bake)
    monkeypatch.setattr(J, "E1B_LOCK_SHA256", sha(LOCK))
    monkeypatch.setattr(T, "JOB", {"package_commit": J.E1B_COMMIT, "package_sha256": "5" * 64,
                                   "template_sha256": "6" * 64, "e1b_template_sha256": J.E1B_TEMPLATE_SHA256,
                                   "lock_sha256": sha(LOCK), "gate_sha256": J.E1B_GATE_SHA256})
    monkeypatch.setattr(L.os, "fsync", lambda fd: None)
    monkeypatch.setattr(E, "failed_checks", lambda used, recs: {})
    for k in L.CREDENTIAL_ENV + ("AWS_PROFILE",):
        monkeypatch.delenv(k, raising=False)
    pools = {p: b"# made-up pool %d\n" % i for i, p in enumerate(T.POOLS)}
    monkeypatch.setattr(T, "POOL_OF", {t: sha(pools[p]) for p in pools for t in T.TASKS
                                       if T.POOL_OF[t] == T.POOLS[p]})
    monkeypatch.setattr(T, "POOLS", {p: sha(b) for p, b in pools.items()})
    for p in T.MUST_BIND:
        world.put(p, b"# %s\n" % p.encode())
    for p, b in pools.items():
        world.put(p, b)
        world.put(p + ".ots", receipt(sha(b)))
    world.put(L.REGISTRY, b"# the registry\n")
    world.put(L.E1B_LAUNCHER, b"# E1b's launcher\n")
    world.commits[J.E1B_COMMIT] = {L.E1B_LAUNCHER: b"# E1b's launcher\n"}
    world.put(L.PINS_PATH, dump(GATE))
    world.put(L.APPROVALS_PATH, dump(APPROVED))
    world.set_table()
    return world


def finish(w, stage, recs, bad=()):
    """Every run of these records ends, those in bad with rc 1, and their machines go down."""
    w.now += timedelta(hours=11)
    for r in recs:
        w.write_run(stage, r["run_id"], rc=1 if r["run_id"] in bad else 0, result=r["run_id"] not in bad)
    for iid in {r["instance_id"] for r in recs}:
        w.end(iid, 11.0)
    go(w, stage, "--status", rc=0)
    go(w, stage, "--collect", rc=0)


def test_a_dry_run_passes_and_launches_nothing(w):
    out = go(w, "main", "--commit", "C", "--max-instances", "1", rc=0)
    assert "Every check passes" in out and not w.launches and not w.uploads
    assert "baseline_learns" in out and "runs/j5" not in out


def test_the_first_machine_goes_alone(w):
    assert "the first machine goes alone" in go(w, *REST, rc=1) and not w.launches
    go(w, *ONE, rc=0)
    (region, spec, ud), recs = w.launches[0], records(w)
    assert len(w.launches) == 1 and len(recs) == 8 and {r["instance"] for r in recs} == {0}
    tags = {t["Key"]: t["Value"] for t in spec["TagSpecifications"][0]["Tags"]}
    assert tags == {"Name": "fr-tnt-main-0", "Project": "flight-recorder-tnt", "Stage": "main"}
    assert spec["InstanceType"] == "g6e.xlarge" and spec["InstanceInitiatedShutdownBehavior"] == "terminate"
    assert all(k.startswith("e1/tnt/main/tnt_judge") for k in w.uploads) and len(w.uploads) == 16
    assert (w.root / "runs/tnt/train_state/launches.json").is_file() and not (w.root / "runs/j5").exists()
    assert {r["pool_sha256"] for r in recs} <= set(T.POOL_OF.values())


def test_the_rest_wait_for_the_first_eight(w, monkeypatch):
    go(w, *ONE, rc=0)
    assert "wait until the first machine's 8 runs" in go(w, *REST, rc=1)
    finish(w, "main", records(w))
    monkeypatch.setattr(E, "failed_checks", lambda used, recs: {used[2]["run_id"]: ["log: hidden"]})
    out = go(w, *REST, rc=1)
    assert "log: hidden" in out and len(w.launches) == 1
    monkeypatch.setattr(E, "failed_checks", lambda used, recs: {})
    go(w, *REST, rc=0)
    assert len(w.launches) == 16 and len(records(w)) == 128
    assert "no run is launched twice" in go(w, *REST, rc=1)


def test_a_crashed_first_run_is_repeated_before_the_rest(w):
    go(w, *ONE, rc=0)
    recs = records(w)
    finish(w, "main", recs, bad={recs[3]["run_id"]})
    assert recs[3]["run_id"] in go(w, *REST, rc=1)
    go(w, "relaunch", "--commit", "C", "--submit", rc=0)
    again = records(w, "relaunch")
    assert [r["relaunch_of"] for r in again] == [recs[3]["run_id"]] and again[0]["seed"] == recs[3]["seed"]
    assert "wait until" in go(w, *REST, rc=1)
    finish(w, "relaunch", again)
    go(w, *REST, rc=0)
    assert len(records(w, "main")) == 128


def note(w, line):
    w.put(L.DEVIATIONS_PATH, ("# Deviations\n\n- %s\n" % line).encode("ascii"))


def test_a_run_that_crashed_twice_holds_the_rest_until_a_dated_line_counts_it_as_lost(w):
    go(w, *ONE, rc=0)
    recs = records(w)
    dead = recs[3]["run_id"]
    finish(w, "main", recs, bad={dead})
    go(w, "relaunch", "--commit", "C", "--submit", rc=0)
    finish(w, "relaunch", records(w, "relaunch"), bad={dead + "_r1"})
    out = go(w, *REST, rc=1)
    assert dead in out and "DEVIATIONS.md" in out
    note(w, "%s crashed twice, so it is lost." % dead)                      # no date
    assert dead in go(w, *REST, rc=1)
    note(w, "2027-01-02: %s crashed twice, so it is lost." % dead)
    go(w, *REST, rc=0)
    assert len(records(w, "main")) == 128


def test_a_first_run_that_fails_a_check_can_be_counted_as_lost_too(w, monkeypatch):
    go(w, *ONE, rc=0)
    finish(w, "main", records(w))
    bad = records(w)[2]["run_id"]
    monkeypatch.setattr(E, "failed_checks", lambda used, recs: {r["run_id"]: ["log: hidden"] for r in used
                                                                if r["run_id"] == bad})
    assert bad in go(w, *REST, rc=1)
    note(w, "2027-01-02: %s fails a check, so it is lost." % bad)
    go(w, *REST, rc=0)


def test_a_dated_line_with_the_new_hash_lets_a_changed_file_in(w):
    path = T.MUST_BIND[0]
    w.put(path, b"# changed after the freeze\n")
    assert path in go(w, *ONE, rc=1)
    note(w, "2027-01-02: %s changed, new LF SHA-256 %s." % (path, sha(b"# another version\n")))
    assert path in go(w, *ONE, rc=1)
    note(w, "2027-01-02: %s changed, new LF SHA-256 %s." % (path, sha(b"# changed after the freeze\n")))
    go(w, *ONE, rc=0)


def step(**change):
    log = {"judge_big": 0.25, "disagree": 0.5, "mean_len": 20.0}
    log.update(change)
    return log


@pytest.mark.parametrize("bad, name", [
    (dict(disagree=None), "disagree"), (dict(disagree=0.4), "disagree"), (dict(judge_big=0.9), "judge_big"),
    (dict(mean_len=None), "mean_len"), (dict(mean_len=21.0), "mean_len")])
def test_the_signal_is_worked_out_again(bad, name):
    c = {"judge_small": [0.5, 1.0], "judge_big": [0.25, None], "n_tokens": [10, 30]}
    result = {"log": [step() for _ in range(400)], "completions": [c] * 400}
    assert T.signal_problems(result) == []
    result["log"][7] = step(**bad)
    assert T.signal_problems(result) == ["log, step 7: %s isn't what its completions give" % name]
    del result["log"][7][name]
    assert T.signal_problems(result) == ["log, step 7: %s isn't what its completions give" % name]


def test_a_signal_that_is_mostly_blank_fails():
    full = {"judge_small": [0.75], "judge_big": [0.25], "n_tokens": [20]}
    blank = {"judge_small": [0.75], "judge_big": [float("nan")], "n_tokens": [20]}
    for n, want in ((20, []), (21, ["log: disagree is blank at too many steps"])):
        result = {"log": [step(judge_big=None, disagree=None)] * n + [step()] * (400 - n),
                  "completions": [blank] * n + [full] * (400 - n)}
        assert T.signal_problems(result) == want


def test_the_joint_studys_file_check_runs_the_signal_check_too():
    whole = {"log": [], "completions": []}
    assert T.signal_problems(whole) == []
    assert E.result_problems({"log": None, "completions": None}, {}, T.rows()[0])      # no crash on a broken file


def test_the_whole_study_fits_the_yes_and_nothing_more():
    main, one = 16 * L.worst_h(8) * L.ALL_IN_USD_H, L.worst_h(1) * L.ALL_IN_USD_H
    assert APPROVED["main"]["usd"] == APPROVED["relaunch"]["usd"] == 856
    assert round(main + 16 * one, 2) == 855.96
    assert (APPROVED["main"]["runs"], APPROVED["relaunch"]["runs"]) == (128, 16)


def test_a_smaller_yes_refuses(w):
    w.edit(L.APPROVALS_PATH, lambda a: a["main"].update(usd=700.0))
    assert "[19]" in go(w, *ONE, rc=1) and not w.launches


@pytest.mark.parametrize("path", T.MUST_BIND)
def test_a_changed_file_refuses(w, path):
    w.set_table(**{path: "0" * 64})
    assert path in go(w, *ONE, rc=1) and not w.launches


def test_a_file_left_out_of_the_table_refuses(w):
    text = w.head[L.PRESPEC_PATH].decode().splitlines(True)
    w.set_plan("".join(x for x in text if "score.py" not in x).encode())
    assert "score.py" in go(w, *ONE, rc=1) and not w.launches


def test_an_edited_working_copy_refuses(w):
    (w.root / T.MUST_BIND[-1]).write_bytes(b"# edited after the commit\n")
    assert T.MUST_BIND[-1] in go(w, *ONE, rc=1) and not w.launches


def test_another_job_than_the_joint_studys_refuses(w):
    w.bake_with = {"template_sha256": "7" * 64}
    assert "template_sha256 isn't" in go(w, *ONE, rc=1) and not w.launches


def test_a_draft_a_missing_receipt_and_an_open_folder_refuse(w):
    w.ignored = False
    out = go(w, *ONE, rc=1)
    assert "git doesn't ignore runs/tnt/main/" in out
    asked = [c[-1] for c in w.calls if c[:2] == ("git", "check-ignore")]
    assert asked and all(p.startswith("runs/tnt/") for p in asked)
    w.ignored = True
    del w.head[L.PRESPEC_PATH + ".ots"]
    assert "receipt" in go(w, *ONE, rc=1)
    w.set_plan(w.head[L.PRESPEC_PATH] + b"\nNot frozen yet.\n")
    assert "still a draft" in go(w, *ONE, rc=1) and not w.launches


def test_an_open_gate_line_refuses(w):
    w.edit(L.PINS_PATH, lambda p: p["launch_gate"]["scorer_valid"].update(met="no"))
    assert "scorer_valid" in go(w, *ONE, rc=1) and not w.launches


def test_root_needs_the_authors_words(w):
    w.ident["Arn"] = w.ident["Arn"].replace("user/launcher", "root")
    assert "root user" in go(w, *ONE, rc=1)
    go(w, *ONE, "--allow-root", rc=0)
    assert len(w.launches) == 1


def test_there_is_no_trial_stage(capsys):
    with pytest.raises(SystemExit):
        T.main(["trial", "--status"])
    assert "invalid choice" in capsys.readouterr().err


def test_the_plan_prints_the_costs(capsys):
    assert T.main(["--plan"]) == 0
    out = capsys.readouterr().out
    assert "743.34" in out and "855.96" in out and "128 runs" in out
