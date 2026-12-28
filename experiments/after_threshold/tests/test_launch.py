"""kit.py's launcher settings, against the joint study's made-up AWS. Its guard stops any real process or socket, and
any file under runs/."""
import json
from datetime import timedelta
from pathlib import Path

import pytest

import kit as K
from test_launch_j5_train import LOCK, World, dump, go, guard, receipt, records, sha  # noqa: F401  guard is a fixture

L, R, E, T = K.L, K.R, K.E, K.T
ROOT = Path(K.__file__).resolve().parents[2]
GATE = {"schema": "at.pins/1", "launch_gate": {k: {"met": "yes", "date": "2026-12-27", "evidence": "made up"}
                                              for k in L.FACTS}}
FIRST = {k: ("--max-instances", str(len(K.study(k).FIRST))) for k in K.STUDIES}
ONE = ("main", "--commit", "C", "--submit")
MACHINES, REPEATS = {"equal": 14}, {"equal": 6}                              # any other study has 8 of each


def approved(kind, usd=428, repeats=None):
    old = json.loads((ROOT / "experiments/threshold_new_tasks/approvals.json").read_text(encoding="ascii"))
    repeats = repeats or REPEATS.get(kind, 8)
    for stage, n in (("main", 64), ("relaunch", repeats)):
        old[stage].update(runs=n, usd=usd, question="Launch the 64 runs, with %d repeats, at most USD %s?" % (
            repeats, usd))
    return old


class Here(World):
    prefix = None

    def write_run(self, stage, run_id, **kw):
        super().write_run(stage, run_id, **kw)
        for k in [k for k in self.s3 if k.startswith("e1/j5/")]:
            self.s3["e1/%s/" % self.prefix + k[len("e1/j5/"):]] = self.s3.pop(k)

    def set_table(self, **change):
        rows = dict({p: sha(self.head[p]) for p in T.MUST_BIND}, **change)
        self.set_plan(("# The plan\n\n## 9. The files\n\n| File | LF SHA-256 |\n|---|---|\n" + "".join(
            "| `%s` | `%s` |\n" % x for x in rows.items())).encode("ascii"))


@pytest.fixture(params=list(K.STUDIES))
def w(request, tmp_path, monkeypatch):
    kind = request.param
    with K.settings(kind):
        root = tmp_path / "repo"
        world, runs = Here(root), root / "runs" / K.study(kind).PREFIX
        world.kind, world.prefix = kind, K.study(kind).PREFIX
        with monkeypatch.context() as mp:
            for m in (L, E, R):
                for k, v in {"ROOT": root, "RUNS_DIR": runs, "STATE_DIR": runs / "train_state"}.items():
                    mp.setattr(m, k, v)
            for k, v in {"PINNED_DIR": runs / "pinned", "_proc": world.proc, "_now": lambda: world.now,
                         "_sleep": lambda s: None, "aws_exe": lambda: "aws",
                         "_CALLER": {"kind": None, "allow_root": False}}.items():
                mp.setattr(L, k, v)
            J = L.J
            for k, v in {"check": lambda: [], "bake": world.bake, "E1B_LOCK_SHA256": sha(LOCK)}.items():
                mp.setattr(J, k, v)
            mp.setattr(K.J5, "E1B_LOCK_SHA256", sha(LOCK))          # the made-up bake reads the shared module's
            mp.setattr(T, "JOB", {"package_commit": J.E1B_COMMIT, "package_sha256": "5" * 64,
                                  "template_sha256": "6" * 64, "e1b_template_sha256": J.E1B_TEMPLATE_SHA256,
                                  "lock_sha256": sha(LOCK), "gate_sha256": J.E1B_GATE_SHA256})
            mp.setattr(L.os, "fsync", lambda fd: None)
            mp.setattr(E, "failed_checks", lambda used, recs: {})
            for k in L.CREDENTIAL_ENV + ("AWS_PROFILE",):
                mp.delenv(k, raising=False)
            pools = {p: b"# made-up pool %d\n" % i for i, p in enumerate(T.POOLS)}
            mp.setattr(T, "POOL_OF", {t: sha(pools[p]) for p in pools for t in T.TASKS if T.POOL_OF[t] == T.POOLS[p]})
            mp.setattr(T, "POOLS", {p: sha(b) for p, b in pools.items()})
            for p in T.MUST_BIND:
                world.put(p, b"# %s\n" % p.encode())
            for p, b in pools.items():
                world.put(p, b)
                world.put(p + ".ots", receipt(sha(b)))
            world.put(L.REGISTRY, b"# the registry\n")
            world.put(L.E1B_LAUNCHER, b"# E1b's launcher\n")
            world.commits[J.E1B_COMMIT] = {L.E1B_LAUNCHER: b"# E1b's launcher\n"}
            world.put(L.PINS_PATH, dump(GATE))
            world.put(L.APPROVALS_PATH, dump(approved(kind)))
            world.set_table()
            yield world


def finish(w, stage, recs, bad=()):
    w.now += timedelta(hours=11)
    for r in recs:
        w.write_run(stage, r["run_id"], rc=1 if r["run_id"] in bad else 0, result=r["run_id"] not in bad)
    for iid in {r["instance_id"] for r in recs}:
        w.end(iid, 11.0)
    go(w, stage, "--status", rc=0)
    go(w, stage, "--collect", rc=0)


def say_go(w, word="GO"):
    w.put(L.LANE + "/out/pilot.json", dump({"decision": word}))


def test_a_dry_run_passes_and_launches_nothing(w):
    out = go(w, "main", "--commit", "C", *FIRST[w.kind], rc=0)
    assert "Every check passes" in out and not w.launches and not w.uploads and "runs/j5" not in out


def test_the_first_machines_go_alone_and_the_rest_wait_for_them(w, monkeypatch):
    n = len(K.study(w.kind).FIRST)
    assert "go alone" in go(w, *ONE, rc=1) and not w.launches
    go(w, *ONE, *FIRST[w.kind], rc=0)
    recs = records(w)
    assert len(w.launches) == n and len(recs) == 8 * n and {r["instance"] for r in recs} == set(range(n))
    tags = {t["Key"]: t["Value"] for t in w.launches[0][1]["TagSpecifications"][0]["Tags"]}
    assert tags == {"Name": "fr-%s-main-0" % w.prefix, "Project": "flight-recorder-" + w.prefix, "Stage": "main"}
    assert all(k.startswith("e1/%s/main/%s_" % (w.prefix, w.prefix)) for k in w.uploads)
    say_go(w)
    assert "the other machines wait for" in go(w, *ONE, rc=1)
    finish(w, "main", recs)
    monkeypatch.setattr(E, "failed_checks", lambda used, recs: {used[2]["run_id"]: ["log: hidden"]})
    assert "log: hidden" in go(w, *ONE, rc=1) and len(w.launches) == n
    monkeypatch.setattr(E, "failed_checks", lambda used, recs: {})
    go(w, *ONE, rc=0)
    assert len(w.launches) == MACHINES.get(w.kind, 8) and len(records(w)) == 64
    again = go(w, *ONE, rc=1)
    assert "no run is launched twice" in again and "one whole list" not in again


def test_a_machine_whose_list_of_runs_is_cut_short_still_refuses(w):
    go(w, *ONE, *FIRST[w.kind], rc=0)
    finish(w, "main", records(w))
    say_go(w)
    go(w, *ONE, rc=0)
    path = L.STATE_DIR / "launches.json"
    recs = json.loads(path.read_bytes())
    for gone in (3, 63):                                    # one on a first machine, and one on the last machine
        path.write_bytes(dump(recs[:gone] + recs[gone + 1:]))
        assert "instance %s doesn't have one whole list" % recs[gone]["instance_id"] in go(w, *ONE, rc=1)


def test_the_repeats_stop_at_the_number_that_was_approved(w):
    go(w, *ONE, *FIRST[w.kind], rc=0)
    n = REPEATS.get(w.kind, 8)
    recs = records(w)
    finish(w, "main", recs, bad={r["run_id"] for r in recs[:n + 1]})
    w.put(L.APPROVALS_PATH, dump(approved(w.kind, repeats=n + 1)))
    assert "[19]" in go(w, "relaunch", "--commit", "C", "--submit", rc=1) and not records(w, "relaunch")
    w.put(L.APPROVALS_PATH, dump(approved(w.kind)))
    if len(recs) > n:                                       # a first group of 8 can't crash 9 times
        go(w, "relaunch", "--commit", "C", "--submit", rc=0)
        assert len(records(w, "relaunch")) == n


def test_a_change_to_kit_after_the_first_launch_needs_its_dated_line(w):
    go(w, *ONE, *FIRST[w.kind], rc=0)
    finish(w, "main", records(w))
    say_go(w)
    kit, new = "experiments/after_threshold/kit.py", b"# another kit.py\n"
    w.new_commit()
    w.put(kit, new)
    assert "kit.py isn't the one that" in go(w, *ONE, rc=1)
    w.put(L.DEVIATIONS_PATH, ("| 2026-12-28 | `%s` | `%s` |\n" % (kit, sha(new))).encode())
    go(w, *ONE, rc=0)
    assert len(w.launches) == MACHINES.get(w.kind, 8)


def test_the_equal_damage_study_stops_unless_the_pilot_says_go(w):
    go(w, *ONE, *FIRST[w.kind], rc=0)
    finish(w, "main", records(w))
    n = len(w.launches)
    if w.kind != "equal":                                   # no other study has a pilot to pass
        go(w, *ONE, rc=0)
        assert len(w.launches) == MACHINES.get(w.kind, 8)
        return
    assert "doesn't say GO" in go(w, *ONE, rc=1)
    say_go(w, "STOP")
    assert "doesn't say GO" in go(w, *ONE, rc=1) and len(w.launches) == n
    say_go(w)
    go(w, *ONE, rc=0)
    assert len(w.launches) == MACHINES.get(w.kind, 8)


def test_a_crashed_run_is_repeated_and_a_lost_one_needs_a_dated_line(w):
    go(w, *ONE, *FIRST[w.kind], rc=0)
    recs = records(w)
    dead = recs[3]["run_id"]
    finish(w, "main", recs, bad={dead})
    say_go(w)
    go(w, "relaunch", "--commit", "C", "--submit", rc=0)
    again = records(w, "relaunch")
    assert [r["relaunch_of"] for r in again] == [dead] and again[0]["seed"] == recs[3]["seed"]
    finish(w, "relaunch", again, bad={dead + "_r1"})
    assert dead in go(w, *ONE, rc=1)
    w.put(L.DEVIATIONS_PATH, ("# Deviations\n\n- 2027-01-02: %s crashed twice, so it is lost.\n" % dead).encode())
    go(w, *ONE, rc=0)


def test_a_smaller_yes_a_changed_file_and_an_open_gate_line_refuse(w):
    w.edit(L.APPROVALS_PATH, lambda a: a["main"].update(usd=300.0))
    assert "[19]" in go(w, *ONE, *FIRST[w.kind], rc=1)
    w.put(L.APPROVALS_PATH, dump(approved(w.kind)))
    for path in ("experiments/after_threshold/kit.py", "experiments/after_threshold/rules.py", L.LANE + "/read.py",
                 "experiments/j5_train/j5_job.py"):
        w.set_table(**{path: "0" * 64})
        assert path in go(w, *ONE, *FIRST[w.kind], rc=1)
    w.set_table()
    w.edit(L.PINS_PATH, lambda p: p["launch_gate"]["scorer_valid"].update(met="no"))
    assert "scorer_valid" in go(w, *ONE, *FIRST[w.kind], rc=1) and not w.launches


def test_git_is_asked_about_the_studys_own_folders(w):
    go(w, "main", "--commit", "C", *FIRST[w.kind], rc=0)
    asked = {c[-1] for c in w.calls if c[:2] == ("git", "check-ignore")}
    assert asked == {"runs/%s/%s/x.json" % (w.prefix, d) for d in ("main", "train_state")}
    w.ignored = False
    assert "git doesn't ignore runs/%s/main/" % w.prefix in go(w, *ONE, *FIRST[w.kind], rc=1)


def test_a_note_on_a_lost_answer_names_this_study(w):
    d = {"utc": "2027-01-01T00:00:00Z", "n": 1, "regions": ["us-east-1"], "records": [
        {"instance": 0, "stage": "main", "run_id": "r", "token_seed": "s"}]}
    note = L.inflight_note(d)
    assert "Run kit.py %s main --status" % w.kind in note and "launch_" not in note
    assert json.loads(note.split("DATA ")[1]) == d                      # settle() reads it back from this line
    assert K.own_words("launch_j5_train.py main in runs/j5/a", w.kind) == "kit.py %s main in runs/%s/a" % (
        w.kind, w.prefix)


def test_a_half_started_pilot_is_told_what_to_do(w):
    if w.kind != "equal":
        return
    go(w, *ONE, "--max-instances", "1", rc=0)
    out = go(w, *ONE, "--max-instances", "2", rc=1)
    assert "use --max-instances 1" in out and len(w.launches) == 1
    go(w, *ONE, "--max-instances", "1", rc=0)
    assert len(w.launches) == 2 and {r["instance"] for r in records(w)} == {0, 1}


def test_an_unreadable_first_file_is_named(w, monkeypatch):
    go(w, *ONE, *FIRST[w.kind], rc=0)
    finish(w, "main", records(w))
    say_go(w)

    def broken(used, recs):
        raise E.Refused("a made-up fault")
    monkeypatch.setattr(E, "failed_checks", broken)
    assert "a made-up fault" in go(w, *ONE, rc=1)


def test_the_most_it_can_cost():
    one_more = L.worst_h(1) * L.ALL_IN_USD_H
    for kind in K.STUDIES:
        assert round(K.most_usd(kind), 2) == {"equal": 422.35}.get(kind, 427.98)
        assert K.most_usd(kind) <= 428 < K.most_usd(kind) + one_more


def test_every_bound_file_is_there():
    for kind in K.STUDIES:
        for p in K.must_bind(kind):
            assert (ROOT / p).is_file(), p
        here = {p.relative_to(ROOT).as_posix() for d in ("", "/tests", "/" + kind, "/" + kind + "/tests")
                for p in (ROOT / (K.LANE + d)).glob("*.py")}
        assert here <= set(K.must_bind(kind))


@pytest.mark.parametrize("kind", K.STUDIES)
def test_the_plan_or_a_dated_line_holds_every_file_as_it_is(kind):
    text, later = (K.HERE / kind / "PRESPEC.md").read_text(encoding="ascii"), K.HERE / kind / "DEVIATIONS.md"
    lines = [x for x in later.read_text(encoding="ascii").split("\n") if R.dates_in(x)] if later.is_file() else []
    with K.settings(kind):
        table = T.plan_table(text)
        assert set(table) == set(T.MUST_BIND)
        assert not [p for p in table if not T.allowed(p, R.lf_sha256((ROOT / p).read_bytes()), table, lines)]
        assert L.draft_problem(text, "it") is None


@pytest.mark.parametrize("kind", K.STUDIES)
def test_the_gate_file_lets_every_line_through(kind):
    pins = json.loads((K.HERE / kind / "pins.json").read_text(encoding="ascii"))
    assert set(pins) == {"schema", "launch_gate"} and pins["schema"] == "at.pins/1"
    assert not [w for k in L.FACTS if (w := L.fact_problem(pins["launch_gate"][k], k))]
