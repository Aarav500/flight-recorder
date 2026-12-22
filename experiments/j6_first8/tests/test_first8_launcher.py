"""launch_first8_aws.py on a made-up world: the launch, the money, the second launch, the status, the collection, the
seal, and that J6's launcher and this one don't meet. The refusals are in test_first8_refusals.py."""
import json
import re

import pytest

import j6_registry as R
import j6_safety as S
import j6c_job as J
import launch_first8_aws as L
import launch_j6_aws as J6
import synth_j6
from conftest import LANE, ROOT
from first8_world import DRY, MAIN, OLD, SUBMIT, TELL, YES, World, as_json, link
from test_j6_safety import Killed

FIXED = {"first8: %s\n" % w for w in ("queued", "running", "ended", "finished", "failed")}


# ------------------------------------------------------------------------------------------
# the launch
def test_a_dry_run_then_the_launch(world):
    before = world.theirs()
    assert world.run(*DRY) == (
        0, "DRY RUN: every check passed. --submit would start one g6e.xlarge, at most USD 4.22\n")
    assert not world.cloud.requests and not (world.state / "submits.json").exists(), "a dry run starts nothing"
    rc, text = world.run(*SUBMIT)
    iid = world.rec()["instance_id"]
    assert rc == 0 and text == (
        "launched first8 on %s in us-east-1: at most USD 4.22, and its time is up at 2026-12-23T14:15:00Z\n"
        "Look again in 15.5 min (--status). To end it by hand: %s\n" % (iid, S.terminate_cmd("us-east-1", iid)))
    (region, spec, ud), = world.cloud.requests
    rec, (job, runs) = world.rec(), world.job()
    assert (region, spec["ImageId"], spec["InstanceType"]) == ("us-east-1", S.REGIONS[region]["ami"], "g6e.xlarge")
    assert spec["InstanceInitiatedShutdownBehavior"] == "terminate"
    assert ud.decode() == L.user_data(L.lane(), 1, S.sha256(job)) and rec["job_sha256"] == S.sha256(job)
    assert (rec["s3_key"], rec["git_commit"], rec["timer_min"]) == ("e1/j6_first8/a1/first8", OLD, 90)
    assert [r[0] for r in runs] == [r.run_id for r in MAIN] and all(
        world.cloud.objects[k] == R.result_path("main", i).read_bytes() and S.sha256(world.cloud.objects[k]) == h
        for i, _, _, k, h in runs), "each file's own key and hash"
    entry, = S.read_state(L.lane(), "submits.json", list)
    assert entry["runs"] == runs and entry["missing"] == {} and entry["commit"] == OLD
    assert not S.lock_path(L.lane()).exists() and world.theirs() == before, "no J6 record is written"


def test_the_region_order_and_the_ami_are_cs():
    assert S.REGION_ORDER == tuple(S._fr1_literal("REGION_ORDER")) and S.ITYPE == "g6e.xlarge"
    assert J6.S is S and L.S is S, "both launchers start instances through the same code"


def test_the_judge_named_is_the_one_c_loads():
    models = json.loads((LANE / "approvals.json").read_bytes())["downloads"]["models"]
    assert L.JUDGE in models
    assert (L.JUDGE["repo"], L.JUDGE["revision"]) in J6.job_facts(J)[0] and J6.job_facts(J)[1] == "/tmp/result.json"
    assert '"judge_small": "%s"' % L.JUDGE["revision"] in J.UV


def test_the_committed_cells():
    """The author's words, each with the question it answers. The refusal tests cover empty ones."""
    a = json.loads((ROOT / L.FOLDER / "approvals.json").read_bytes())
    assert a["scoring"]["question"] == ("Can I add that scoring step to J6, about USD 2.30 and at most USD 5 on top "
                                        "of the USD 926?")
    assert a["scoring"]["words"] == '2026-12-22 "yes, add the scoring step to J6"' and a["scoring"]["usd"] == 5.0
    said = '2026-12-22 "yes, run the scoring on those terms"'
    asked = " ".join(a["caller_root"]["question"])
    assert a["caller_root"]["words"] == said and a["downloads"]["words"].startswith(said)
    assert L.JUDGE["repo"] in asked and "root login" in asked and "48 main runs finish" in asked
    j6 = json.loads((ROOT / "experiments/j6_launch/approvals.json").read_bytes())["downloads"]
    assert a["downloads"]["words"] == said + ", " + j6["words"] and a["downloads"]["packages"] == j6["packages"]
    assert {k: a["downloads"][k] for k in L.JUDGE} == L.JUDGE


# ------------------------------------------------------------------------------------------
# which runs
def test_the_missing_runs_are_kept_in_the_sealed_folder(tmp_path, monkeypatch, capsys):
    gone = {MAIN[0].run_id: "failed twice", MAIN[20].run_id: "left out", MAIN[47].run_id: "unreadable, seen"}
    w = World(tmp_path, monkeypatch, capsys, missing=gone)
    assert w.run(*SUBMIT)[0] == 0
    entry, = S.read_state(L.lane(), "submits.json", list)
    assert entry["missing"] == {MAIN[0].run_id: "no result: failed", MAIN[20].run_id: "no result: failed",
                                MAIN[47].run_id: "the analysis's reader doesn't take its file"}
    assert [r[0] for r in w.job()[1]] == [r.run_id for r in MAIN if r.run_id not in gone]
    w.ends(w.made_up_result())
    w.later(3)
    assert w.run("--collect") == (0, "first8: finished\n")
    assert json.loads((w.state / "CHECKS.json").read_bytes())["missing"] == entry["missing"]


def put_right(world):
    link(lambda d: [x.update(readable=True) for x in d["rows"]])(world)


def undated(world):
    path = R.SEALED / "decisions.json"
    synth_j6.put(path, json.dumps([dict(d, words="read it") for d in json.loads(path.read_bytes())]))


@pytest.mark.parametrize("argv", [DRY, SUBMIT])
@pytest.mark.parametrize("n", [1, 48])
def test_an_unreadable_run_waits_until_somebody_looked(tmp_path, monkeypatch, capsys, argv, n):
    """A finished run isn't left out of a job that runs once without a word: link_check.py also says "not readable"
    after any passing error of its own, such as too little memory."""
    w = World(tmp_path, monkeypatch, capsys, missing=dict.fromkeys([r.run_id for r in MAIN[:n]], "unreadable"))
    assert w.run(*argv) == (1, L.SEALED_TEXT + "\nNothing was launched.\n") and not w.cloud.calls
    note = (w.state / "reports" / "launch_notes.txt").read_text()
    assert note.count("isn't readable") == n and "main/%s" % MAIN[0].run_id in note
    put_right(w)
    assert w.run(*SUBMIT)[0] == 0 and len(w.job()[1]) == 48, "once the row is right, the run is in the job"


def test_the_row_that_says_somebody_looked_is_that_runs_and_has_a_date(tmp_path, monkeypatch, capsys):
    gone = {MAIN[7].run_id: "unreadable, seen", MAIN[8].run_id: "unreadable"}
    w = World(tmp_path, monkeypatch, capsys, missing=gone)
    assert w.run(*DRY)[0] == 1
    note = (w.state / "reports" / "launch_notes.txt").read_text()
    assert MAIN[8].run_id in note and MAIN[7].run_id not in note
    w.j6({r.run_id: b"x" for r in MAIN}, {MAIN[7].run_id: "unreadable, seen"})
    assert w.run(*DRY)[0] == 0
    undated(w)
    assert w.run(*DRY) == (1, L.SEALED_TEXT + "\nNothing was launched.\n")


def test_a_relaunched_run_is_read_from_its_second_attempt(world):
    run = MAIN[5]
    recs = json.loads((R.SEALED / "launches.json").read_bytes())
    synth_j6.put(R.status_path("main", run.run_id, 1), json.dumps({"rc": 1}))
    data = R.result_path("main", run.run_id, 1).read_bytes()
    R.result_path("main", run.run_id, 1).unlink()
    synth_j6.put(R.result_path("main", run.run_id, 2), data)
    synth_j6.put(R.status_path("main", run.run_id, 2), json.dumps({"rc": 0}))
    synth_j6.put(R.SEALED / "launches.json", json.dumps(recs + [dict(
        next(r for r in recs if r["run_id"] == run.run_id), attempt=2)]))
    synth_j6.manifests()
    link(lambda d: next(x for x in d["rows"] if x["run_id"] == run.run_id).update(attempt=2))(world)
    assert world.run(*SUBMIT)[0] == 0
    assert world.job()[1][5][3] == "e1/j6/main_r2/%s/result.json" % run.run_id


# ------------------------------------------------------------------------------------------
# the money and a second launch
def test_the_bound_fits_the_ceiling():
    lane = L.lane()
    bound = S.bound_h([{"timer_min": L.TIMER_MIN}]) * lane.rate_usd_h
    assert lane.limit_usd == 5.0 and lane.rate_usd_h == 1.877111 and round(bound, 4) == 4.2235
    assert bound + lane.s3_reserve_usd <= 5.0 and lane.in_flight_max == 1


def failed(world, hours, seen=True):
    assert world.run(*SUBMIT)[0] == 0
    world.ends(rc=1, hours=hours)
    world.later(3)
    assert world.run("--collect") == (0, "first8: failed\n")
    if seen:
        synth_j6.put(world.state / "decisions.json", json.dumps([{"ref": "a1", "words": "2026-12-23 read the log"}]))


def test_a_second_launch_after_an_early_failure(world):
    """Two bounds don't fit under USD 5.00, but a launch that failed in minutes leaves room for one more."""
    failed(world, 0.3)
    assert world.run(*SUBMIT)[0] == 0
    assert world.rec()["s3_key"] == "e1/j6_first8/a2/first8" and world.rec()["attempt"] == 2
    assert world.run(*SUBMIT)[0] == 1 and len(world.cloud.requests) == 2


def test_no_second_launch_when_the_first_used_the_room(world):
    failed(world, 0.37)
    rc, text = world.run(*SUBMIT)
    assert rc == 1 and text == L.SEALED_TEXT + "\nNothing was launched.\n" and len(world.cloud.requests) == 1
    note = (world.state / "reports" / "launch_notes.txt").read_text()
    assert "over USD 5.00" in note, "the hours are in the sealed notes only"


def test_no_second_launch_until_somebody_looked(world):
    failed(world, 0.05, seen=False)
    assert world.run(*SUBMIT) == (1, L.SEALED_TEXT + "\nNothing was launched.\n")


def test_no_launch_beside_a_running_one_or_after_a_finished_one(world):
    assert world.run(*SUBMIT)[0] == 0
    assert "the last launch is running" in world.run(*SUBMIT)[1]
    world.ends(world.made_up_result())
    world.later(3)
    assert world.run("--status") == (0, "first8: ended\n")
    assert "the last launch is ended" in world.run(*SUBMIT)[1]
    assert world.run("--collect") == (0, "first8: finished\n")
    assert "It runs once" in world.run(*SUBMIT)[1] and len(world.cloud.requests) == 1


def test_an_ended_instance_that_is_up_again(world):
    """The refusal names a command this launcher has, and that command puts the books right."""
    failed(world, 0.05)
    iid = world.rec()["instance_id"]
    world.cloud.instances[iid].update(state="running", end=None)
    rc, text = world.run(*SUBMIT)
    assert rc == 1 and "%s (us-east-1, running) is up" % iid in text
    assert "then run --status" in text and "--settle" not in text and len(world.cloud.requests) == 1
    for n in ("instance_hours.json", "instance_hours_source.json"):
        synth_j6.put(world.state / n, "{}")
    assert "OVERDUE: %s" % iid in world.run("--status")[1]
    assert "OVERDUE: %s" % iid in world.run(*SUBMIT)[1] and len(world.cloud.requests) == 1


def test_an_attempt_that_started_nothing_doesnt_count(world):
    world.cloud.script = ["InsufficientInstanceCapacity"] * 20
    rc, text = world.run(*SUBMIT)
    assert rc == 1 and text == "no instance started: no capacity, or no room. Try again later\n"
    assert S.read_state(L.lane(), "launches.json", list) == [] and not S.lock_path(L.lane()).exists()
    world.cloud.script = []
    assert world.run(*SUBMIT)[0] == 0 and world.rec()["attempt"] == 1


@pytest.mark.parametrize("how", ["started, killed", "started, no answer", "no id"])
def test_a_launch_that_stops_half_way_keeps_its_note(world, how):
    world.cloud.script = [how]
    try:
        assert world.run(*SUBMIT)[0] == 1
    except Killed:
        world.capsys.readouterr()
    note = S.lock_path(L.lane()).read_text()
    assert "IN FLIGHT" in note and "runs/j6/SEALED/first8/launches.json" in note and '"run_id":"first8"' in note
    assert "launch.lock exists" in world.run(*SUBMIT)[1] and "launch.lock exists" in world.run(*DRY)[1]
    assert len(world.cloud.requests) == 1
    assert "launch.lock is there" in world.run("--status")[1]


def test_the_records_come_before_runinstances(world):
    seen = {}
    world.cloud.at_run = lambda: seen.update(
        lock=S.lock_path(L.lane()).read_text(), entries=S.read_state(L.lane(), "submits.json", list))
    assert world.run(*SUBMIT)[0] == 0
    assert "IN FLIGHT" in seen["lock"] and len(seen["entries"]) == 1 and "job_sha256" in seen["lock"]


# ------------------------------------------------------------------------------------------
# the status and the collection
def test_the_word_doesnt_tell_when_the_job_finished(world):
    assert world.run("--status") == (0, "first8: queued\n") == world.run("--collect")
    world.run(*SUBMIT)
    world.ends(world.made_up_result(), hours=0.7319)
    for _ in range(2):
        world.later(1.1)
        assert world.run("--status") == (0, "first8: running\n") == world.run("--collect")
    assert not (world.state / "FIRST8.jsonl").exists()
    world.later(0.06)
    assert world.run("--status") == (0, "first8: ended\n")
    assert world.run("--collect") == (0, "first8: finished\n") == world.run("--status") == world.run("--collect")


def test_an_end_before_the_job_can_have_started_shows_at_once(world):
    world.run(*SUBMIT)
    world.ends(rc="boot-failed", hours=0.015)
    world.later(0.02)
    assert world.run("--status") == (0, "first8: ended\n")
    assert world.run("--collect") == (0, "first8: failed\n") == world.run("--status")


@pytest.mark.parametrize("hours", [0.03, 0.09])
@pytest.mark.parametrize("scored", [True, False])
def test_a_short_job_doesnt_tell_that_few_runs_were_scored(tmp_path, monkeypatch, capsys, hours, scored):
    """With one run covered, a job can be over about two minutes after the launch. A failure at that time looks the
    same."""
    w = World(tmp_path, monkeypatch, capsys, missing={r.run_id: "left out" for r in MAIN[1:]})
    w.run(*SUBMIT)
    w.ends(w.made_up_result() if scored else None, rc=0 if scored else 1, hours=hours)
    for later in (0.1, 1.0, 1.1):
        w.later(later)
        assert w.run("--status") == (0, "first8: running\n") == w.run("--collect")
        assert "the last launch is running" in w.run(*SUBMIT)[1]
    w.later(0.1)
    assert w.run("--status") == (0, "first8: ended\n")
    assert w.run("--collect") == (0, "first8: %s\n" % ("finished" if scored else "failed"))


def test_what_the_collection_leaves(world):
    before = world.theirs()
    world.run(*SUBMIT)
    result = world.made_up_result()
    world.ends(result)
    world.later(3)
    assert world.run("--collect")[0] == 0
    have = {p.relative_to(world.state).as_posix(): p.read_bytes() for p in world.state.rglob("*") if p.is_file()}
    want = {"FIRST8.jsonl", "FLOAT16.json", "CHECKS.json", "MANIFEST.sha256", "launches.json", "submits.json",
            "instance_hours.json", "instance_hours_source.json", "pinned/JOB_PINS.md"} | {
        "a1/" + n for n in L.FROM_S3 if n != "result_partial.json"}
    assert {n for n in have if not n.endswith(".lock")} == want
    assert have["FIRST8.jsonl"] == result["first8"].encode() and b"\r" not in have["FIRST8.jsonl"]
    assert json.loads(have["FLOAT16.json"]) == result["float16"]
    listed = S.read_manifest(have["MANIFEST.sha256"])
    assert {"FIRST8.jsonl", "FLOAT16.json", "CHECKS.json", "a1/job.log", "a1/result.json"} <= set(listed)
    assert all(S.sha256(have[n]) == h for n, h in listed.items())
    assert world.theirs() == before, "no J6 record is written"


def test_a_step0_mismatch_prints_one_fixed_line(world):
    world.run(*SUBMIT)
    world.ends(world.made_up_result(differ=[MAIN[7].run_id]))
    world.later(3)
    want = "first8: finished\n%s\n" % L.LOOK_TEXT
    assert world.run("--collect") == (0, want) == world.run("--status") and not re.search(
        r"\d", L.LOOK_TEXT.replace("runs/j6/SEALED/first8", "").replace("step-0", ""))
    assert json.loads((world.state / "CHECKS.json").read_bytes())["step0"]["differ"] == [MAIN[7].run_id]


def change(edit):
    """The made-up result after edit(its lines as objects), with its hash made right again."""
    def go(w):
        d = w.made_up_result()
        lines = [json.loads(x) for x in d["first8"].splitlines()]
        edit(lines)
        d["first8"] = "".join(json.dumps(x) + "\n" for x in lines)
        d["first8_sha256"] = S.sha256(d["first8"].encode())
        return d
    return go


SPOILT = {
    "a run is missing": change(lambda x: x.pop()),
    "a run too many": change(lambda x: x.append(x[0])),
    "another raw file's hash": change(lambda x: x[4].update(source_sha256="0" * 64)),
    "another job's hash": change(lambda x: x[4].update(job_sha256="0" * 64)),
    "a seed as text": change(lambda x: x[4].update(seed="304")),
    "a step missing": change(lambda x: x[4]["p_first8"].pop()),
    "a null": change(lambda x: x[4]["p_first8"].__setitem__(9, None)),
    "a NaN": change(lambda x: x[4]["p_first8"].__setitem__(9, float("nan"))),
    "a number over 1": change(lambda x: x[4]["p_first8"].__setitem__(9, 1.7319)),
    "another hash of the lines": lambda w: dict(w.made_up_result(), first8_sha256="0" * 64),
    "another schema": lambda w: dict(w.made_up_result(), schema="x"),
    "not JSON": lambda w: b"7319 {",
}


@pytest.mark.parametrize("name", SPOILT)
def test_a_result_that_isnt_whole_gives_no_file(world, name):
    world.run(*SUBMIT)
    world.ends(SPOILT[name](world))
    world.later(3)
    kept_as_failed(world)


def kept_as_failed(world):
    """The launch counts as failed, the instance's files and the reason are in the sealed folder, and another launch
    waits for somebody to look. -> the reason."""
    assert world.run("--collect") == (0, "first8: failed\n") == world.run("--status") == world.run("--collect")
    assert not [n for n in ("FIRST8.jsonl", "FLOAT16.json", "CHECKS.json") if (world.state / n).exists()]
    key, listed = world.rec()["s3_key"] + "/", S.read_manifest(world.state / "MANIFEST.sha256")
    for n in ("result.json", "job.log", "boot.log", "MANIFEST.sha256"):
        data = (world.state / "a1" / n).read_bytes()
        assert data == world.cloud.objects[key + n] and listed["a1/" + n] == S.sha256(data)
    assert json.loads((world.state / "a1" / "status.json").read_bytes()) == {"rc": "bad-result"}
    assert world.run(*SUBMIT) == (1, L.SEALED_TEXT + "\nNothing was launched.\n")
    return (world.state / "reports" / "errors.txt").read_text()


def test_after_a_result_that_isnt_whole_a_second_launch_can_follow(world):
    world.run(*SUBMIT)
    world.ends(SPOILT["another schema"](world), hours=0.3)
    world.later(3)
    kept_as_failed(world)
    synth_j6.put(world.state / "decisions.json", json.dumps([{"ref": "a1", "words": "2026-12-23 read the log"}]))
    assert world.run(*SUBMIT)[0] == 0 and world.rec()["attempt"] == 2


@pytest.mark.parametrize("n, data, why", [
    ("result.json", b" ", "isn't the one its MANIFEST.sha256 names"),
    ("job.log", b" ", "isn't the one its MANIFEST.sha256 names"),
    ("MANIFEST.sha256", b"half a li", "a line isn't")])
def test_files_that_dont_match_their_manifest_give_no_file(world, n, data, why):
    world.run(*SUBMIT)
    world.ends(world.made_up_result())
    good = dict(world.cloud.objects)
    world.cloud.objects[world.rec()["s3_key"] + "/" + n] += data
    world.later(3)
    assert why in kept_as_failed(world)
    # README.md's way to take the files again
    world.cloud.objects = good
    (world.state / "a1" / "status.json").unlink()
    assert world.run("--collect") == (0, "first8: finished\n")
    listed = S.read_manifest(world.state / "MANIFEST.sha256")
    assert all(S.sha256((world.state / x).read_bytes()) == h for x, h in listed.items()) and "FIRST8.jsonl" in listed


def test_a_passing_lack_of_memory_isnt_a_bad_result(world, monkeypatch):
    world.run(*SUBMIT)
    world.ends(world.made_up_result())
    world.later(3)

    def full(*_):
        raise MemoryError()
    with monkeypatch.context() as m:
        m.setattr(L, "read_result", full)
        assert world.run("--collect") == (1, "MemoryError: the text is in runs/j6/SEALED/first8/reports/errors.txt\n")
    assert world.run("--status") == (0, "first8: ended\n") and world.run("--collect") == (0, "first8: finished\n")


def test_a_file_that_was_handed_on_doesnt_make_the_job_a_failed_one(world):
    world.run(*SUBMIT)
    world.ends(world.made_up_result(), hours=0.25)
    world.later(3)
    assert world.run("--collect") == (0, "first8: finished\n")
    (world.state / "FIRST8.jsonl").rename(world.top / "FIRST8.jsonl")
    synth_j6.put(world.state / "decisions.json", json.dumps([{"ref": "a1", "words": "2026-12-23 read the log"}]))
    assert world.run("--status") == (0, "first8: finished\n") == world.run("--collect")
    assert "It runs once" in world.run(*SUBMIT)[1] and len(world.cloud.requests) == 1


def test_a_lost_final_status(world):
    """The instance lists result.json only after an rc of 0, so its manifest stands in for a status that was lost."""
    world.run(*SUBMIT)
    world.ends(world.made_up_result(), final=False)
    world.later(3)
    assert world.run("--collect") == (0, "first8: finished\n")


@pytest.mark.parametrize("rc, result", [(1, None), (124, None), ("stalled", None), (0, None), (None, None)])
def test_a_run_without_a_result_failed(world, rc, result):
    world.run(*SUBMIT)
    world.ends(result, rc=rc)
    world.later(3)
    assert world.run("--collect") == (0, "first8: failed\n") and not (world.state / "FIRST8.jsonl").exists()


def test_a_result_the_job_wrote_before_it_crashed_is_kept_and_not_used(world):
    """The instance uploads it as result_partial.json when the job's exit code isn't 0."""
    world.run(*SUBMIT)
    whole = json.dumps(world.made_up_result()).encode()
    world.ends(rc=1, **{"result_partial.json": whole})
    world.later(3)
    assert world.run("--collect") == (0, "first8: failed\n") and not (world.state / "FIRST8.jsonl").exists()
    assert (world.state / "a1" / "result_partial.json").read_bytes() == whole
    assert "a1/result_partial.json" in S.read_manifest((world.state / "MANIFEST.sha256").read_bytes())


def test_overdue(world):
    world.run(*SUBMIT)
    world.later(2.3)
    iid = world.rec()["instance_id"]
    line = "OVERDUE: %s in us-east-1 has outlived its own shutdown. End it: %s\n" % (
        iid, S.terminate_cmd("us-east-1", iid))
    assert world.run("--status") == (0, line + "first8: running\n") == world.run("--collect")
    assert "the last launch is running" in world.run(*SUBMIT)[1]


def test_a_machine_that_shows_no_sign_of_its_timer(world):
    """The timer is the user data's first command, and status.json goes up after it. Without either, nothing ends the
    machine, so the watch has to see the difference long before the bound."""
    world.run(*SUBMIT)
    iid = world.rec()["instance_id"]
    line = "NO SIGN of a shutdown timer on %s in us-east-1. If a look 5 min from now says so too, end it: %s\n" % (
        iid, S.terminate_cmd("us-east-1", iid))
    world.later(14.9 / 60)
    assert world.run("--status") == (0, "first8: running\n"), "it may still be starting"
    world.later(0.6 / 60)
    assert world.run("--status") == (0, line + "first8: running\n") == world.run("--collect")
    world.later(5 / 60)
    assert world.run("--status") == (0, line + "first8: running\n")
    world.cloud.end(iid, 0.345)                     # by hand
    assert world.run("--status") == (0, "first8: running\n")
    world.later(2)
    assert world.run("--status") == (0, "first8: ended\n") and world.run("--collect") == (0, "first8: failed\n")


def test_a_machine_that_left_its_status_is_running(world):
    world.run(*SUBMIT)
    world.cloud.objects[world.rec()["s3_key"] + "/status.json"] = json.dumps(
        {"run_id": "first8", "step": None, "rc": None, "ts": "2027-01-01T00:00:00Z"}).encode()
    for _ in range(4):
        world.later(0.5)
        assert world.run("--status") == (0, "first8: running\n")


def test_no_answer_from_ec2_and_no_sign(world):
    """An instance EC2 can't tell about counts as up."""
    world.run(*SUBMIT)
    world.later(0.3)
    world.cloud.fail = {"describe-instances": "InternalError"}
    assert world.run("--status")[1].startswith("NO SIGN of a shutdown timer")


# ------------------------------------------------------------------------------------------
# the seal
def test_every_line_of_a_whole_life_is_a_fixed_one(world):
    """World.run() has checked each line for the made-up numbers and the run ids. Here each one is one of five."""
    world.run(*SUBMIT)
    world.ends(world.made_up_result(), hours=1.7319)
    for h in (0.1, 1.0, 1.0, 1.0):
        world.later(h)
        for mode in ("--status", "--collect"):
            assert world.run(mode)[1] in FIXED
    sealed = " ".join(p.read_text(errors="replace") for p in world.state.rglob("*") if p.is_file())
    assert TELL in sealed, "the made-up numbers were there to leak"


def test_an_error_is_sealed(world, monkeypatch):
    world.run(*SUBMIT)

    def breaks(*_):
        raise ValueError("0.7319")
    monkeypatch.setattr(S, "survey", breaks)
    assert world.run("--status") == (1, "ValueError: the text is in runs/j6/SEALED/first8/reports/errors.txt\n")
    assert "0.7319" in (world.state / "reports" / "errors.txt").read_text()


# ------------------------------------------------------------------------------------------
# apart from J6's launcher
def test_neither_launcher_sees_the_others_instance(world):
    mine, theirs = L.lane(), J6.lane()
    assert world.run(*SUBMIT)[0] == 0
    S._CALLER.update(checked=None)
    assert S.live_instances(theirs) == {} and list(S.live_instances(mine)) == [world.rec()["instance_id"]]
    assert not any("first8" in k for k in S.s3_listing(theirs.s3_root))
    assert all(k.startswith("e1/j6_first8/") for k in S.s3_listing(mine.s3_root))
    for f in ("s3_root", "project", "state", "label", "approvals"):
        assert getattr(mine, f) != getattr(theirs, f), f
    assert not set(mine.stages) & set(theirs.stages)
    assert R.outcome(MAIN[0])["state"] == "finished" and R.launches() == json.loads(
        (R.SEALED / "launches.json").read_bytes())


def test_it_leaves_room_for_the_reruns_j6_still_owes(world):
    """All six reruns are unsettled in this world, so seven instances have to fit."""
    assert len(R.unsettled("drift")) == 6
    world.cloud.quota = 4.0 * 7 - 1
    rc, text = world.run(*DRY)
    assert rc == 1 and "room for this instance beside the reruns" in text
    world.cloud.quota = 4.0 * 7
    assert world.run(*DRY)[0] == 0


# ------------------------------------------------------------------------------------------
# the command line
def test_plan_asks_nobody(world, monkeypatch):
    monkeypatch.setattr(S, "_proc", lambda argv: pytest.fail("a process"))
    monkeypatch.setattr(R, "_read_json", lambda *a: pytest.fail("read a record"))
    rc, text = world.run("--plan")
    assert rc == 0 and "(90 + 30 + 15) min = 2.25 h" in text and "USD 4.22" in text and "USD 4.32 of USD 5.00" in text
    assert "|| { shutdown -h now || poweroff; exit 1; }" in world.run("--plan", "--show-userdata")[1]


@pytest.mark.parametrize("argv", [(), ("--plan", "--status"), ("--submit",), ("--status", "--submit"),
                                  ("--plan", "--allow-root"), ("--show-userdata", "--status"), ("--commit",)])
def test_a_command_line_that_doesnt_say_one_thing(argv, capsys):
    with pytest.raises(SystemExit) as e:
        L.main(list(argv))
    assert e.value.code == 2


def test_words_for_the_root_login_are_checked_for_status_too(world):
    world.fill(caller_root__words="")
    assert "caller_root is empty" in world.run("--status", "--allow-root")[1]
    world.fill(caller_root__words=YES)
    assert world.run("--status", "--allow-root") == (0, "first8: queued\n")


def test_as_json_is_what_the_files_hold():
    for n in ("approvals.json", "pins.json"):
        b = (ROOT / L.FOLDER / n).read_bytes()
        assert as_json(json.loads(b)) == b
