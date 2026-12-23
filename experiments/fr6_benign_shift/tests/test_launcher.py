import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""launch_fr6_aws.py with a fake `aws` first on PATH (contract 9, 9.4): the money cases of 9.5(g), the smoke-first rule,
the neutrality dependency, D15 and the root rule, the freeze checks, collect, and redaction. ASCII only.

Edges faked here, and nothing else: the aws CLI (tests/fake_aws.py on PATH, account 000000000000), git (resolve() and
blob() served from an in-memory store, and the working tree the freeze reads pointed at a temp folder), the bucket
name (fr-deploy-000000000000 in place of the one parsed from scripts/launch_e1b_aws.py), the local state folders
(runs/fr6 and runs/e1b_repl under a temp folder), and bake_run (a labelled double that writes placeholder jobs, since
fr6_job.bake needs Lane D's module and committed code). No test calls real AWS, writes to the repository or reads
runs/."""
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

import fr6_job as J  # noqa: E402
import launch_fr6_aws as L  # noqa: E402

HERE = Path(__file__).resolve().parent
ACCT = "000000000000"
BUCKET = "fr-deploy-%s" % ACCT
SHA = "0123456789abcdef0123456789abcdef01234567"
BUNDLE = "b" * 64
RATE = L.RATE
REAL_APPROVALS = (Path(L.__file__).resolve().parent / "approvals.json").read_bytes()
ROOT_YES = '2026-12-19 "Yes, launch FR-6 as the root login"'


def lf_sha(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def ots_for(digest):
    """A minimal OpenTimestamps proof of digest with one pending attestation (the format ots_problem() parses)."""
    payload = b"https://example.invalid/calendar"
    return (L.OTS_MAGIC + b"\x01\x08" + digest + b"\x00" + bytes.fromhex("83dfe30d2ef90c8e")
            + bytes([len(payload)]) + payload)


class Repo:
    """In-memory git at one commit (SHA, also HEAD), with a working tree in a temp folder."""

    def __init__(self, wt):
        self.wt, self.blobs = Path(wt), {}

    def put(self, path, data, wt=True):
        self.blobs[path] = data
        if wt:
            p = self.wt / path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)

    def resolve(self, rev):
        return SHA if rev in ("HEAD", SHA) else None

    def blob(self, rev, path):
        return self.blobs.get(path) if rev in ("HEAD", SHA) else None


RB = J._rb()


def riders_prespec(draft=False):
    """A riders/PRESPEC.md in the form rider_bundle.parse_riders_pins reads, pinning the fake RIDERS_PINNED files."""
    return ("%s# riders pre-spec (test fixture)\n\n```pins\n%s```\n"
            % ("DRAFT, NOT FROZEN\n\n" if draft else "",
               "".join("%s  %s\n" % (lf_sha(("pinned " + p + "\n").encode("ascii")), p) for p in RB.RIDERS_PINNED))
            ).encode("ascii")


def frozen_repo(wt, caller_root="", draft=False, override="", riders_draft=False, registered=True,
                fr6_pin_change=None, rerun=""):
    """FR-6 frozen at SHA over fake files, after the replication's freeze: riders/PRESPEC.md pins the fake
    RIDERS_PINNED files and REGISTERED.json names it. fr6_pin_change: {path: hex} put in FR-6's pins block in
    place of the file's real LF SHA-256."""
    r = Repo(wt)
    files = {p: ("pinned " + p + "\n").encode("ascii") for p in set(L.REQUIRED_PINS) | set(RB.RIDERS_PINNED)}
    files[L.RIDERS_PRESPEC_PATH] = riders_prespec(riders_draft)
    for p, b in files.items():
        r.put(p, b)
    if registered:
        r.put(RB.REGISTERED_PATH, json.dumps({"commit": SHA, "date": "2026-12-19", "prespec_sha256": "a" * 64,
                                              "riders_prespec_sha256": lf_sha(files[L.RIDERS_PRESPEC_PATH])})
              .encode("ascii"))
    pins = {p: lf_sha(files[p]) for p in L.REQUIRED_PINS}
    pins.update(fr6_pin_change or {})
    text = ("%s# C25 pre-spec (test fixture)\n\n```pins\n%s```\n" % ("DRAFT, NOT FROZEN\n\n" if draft else "",
                                                                   "".join("%s  %s\n" % (h, p)
                                                                           for p, h in pins.items())))
    ps = text.encode("ascii")
    r.put(L.PRESPEC_PATH, ps)
    r.put(L.PRESPEC_SHA_PATH, ("%s  PRESPEC.md\n" % lf_sha(ps)).encode("ascii"))
    r.put(L.PRESPEC_OTS_PATH, ots_for(hashlib.sha256(ps).digest()))
    appr = json.loads(REAL_APPROVALS)
    appr["caller_root"]["words"] = caller_root
    appr["neutrality_override"]["words"] = override
    appr["smoke_rerun"]["words"] = rerun
    r.put(L.APPROVALS_PATH, json.dumps(appr, indent=1).encode("ascii"))
    return r


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A temp world: state folders, the fake git, the fake aws on PATH, the test bucket and the bake double."""
    runs = tmp_path / "runs"
    st = tmp_path / "aws_state"
    st.mkdir()
    binp = tmp_path / "bin"
    binp.mkdir()
    fake = HERE / "fake_aws.py"
    if os.name == "nt":
        (binp / "aws.cmd").write_text('@"%s" -B "%s" %%*\r\n' % (sys.executable, fake))
    else:
        p = binp / "aws"
        p.write_text('#!/bin/sh\nexec "%s" -B "%s" "$@"\n' % (sys.executable, fake))
        p.chmod(0o755)
    monkeypatch.setenv("PATH", str(binp) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("FAKE_AWS_STATE", str(st))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    fr6 = runs / "fr6"
    for name, val in (("RUNS_DIR", fr6), ("LAUNCHES", fr6 / "launches.json"), ("SUBMITS", fr6 / "submits.json"),
                      ("INSTANCE_HOURS", fr6 / "instance_hours.json"), ("LOCK", fr6 / "launch.lock"),
                      ("SMOKE_GATE", fr6 / "smoke_gate.json"), ("NEUTRALITY", runs / "e1b_repl" / "neutrality_b2.json"),
                      ("WT_ROOT", tmp_path / "wt"), ("BUCKET", BUCKET), ("ACCOUNT", ACCT)):
        monkeypatch.setattr(L, name, val)
    monkeypatch.setattr(L, "_CALLER", {"ident": None, "allow_root": False, "paying": False})

    def bake_double(plan, commit, out_dir):
        """TEST DOUBLE for fr6_job.bake: a placeholder job, and prov with the fields the launcher records."""
        d = Path(out_dir) / plan["run_id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "job.py").write_text("print('placeholder job for %s')\n" % plan["run_id"])
        (d / "job.py.lock").write_text("placeholder lock\n")
        return d / "job.py", {"run_id": plan["run_id"], "git_commit": commit, "package_sha256": "1" * 64,
                              "template_sha256": "2" * 64, "lock_sha256": "3" * 64, "gate_sha256": "4" * 64,
                              "job_sha256": hashlib.sha256((d / "job.py").read_bytes()).hexdigest(),
                              "rider_components": ["logv2", "pa"], "rider_bundle_sha256": BUNDLE,
                              "fr6": {k: plan[k] for k in ("kind", "switch", "target", "steps")}}
    monkeypatch.setattr(L, "bake_run", bake_double)

    class W:
        tmp, state, fr6dir = tmp_path, st, fr6

        @staticmethod
        def repo(**kw):
            r = frozen_repo(tmp_path / "wt", **kw)
            monkeypatch.setattr(L, "resolve", r.resolve)
            monkeypatch.setattr(L, "blob", r.blob)
            return r

        @staticmethod
        def config(**kw):
            (st / "config.json").write_text(json.dumps(kw))

        @staticmethod
        def calls():
            p = st / "calls.jsonl"
            return [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []

        @staticmethod
        def fresh_caller():
            monkeypatch.setattr(L, "_CALLER", {"ident": None, "allow_root": False, "paying": False})
    return W


def no_iids(text):
    """The text with instance ids taken out: redact() keeps them whole, and a fake one can hold 12 digits in a row."""
    return re.sub(r"\bi-[0-9a-f]{8,17}\b", "<iid>", text)


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


def smoke_final(env, hours=0.30, gate="PASS", gate_sha=None):
    """The smoke launched, ended after `hours`, collected and gated."""
    rid = J.stage_plan("smoke")[0]["run_id"]
    write(env.fr6dir / "launches.json", [{"stage": "smoke", "run_id": rid, "instance_id": "i-0000000000000aaa1",
                                          "launch_outcome": "launched", "region": "us-east-1"}])
    write(env.fr6dir / "instance_hours.json", {rid: {"instance_id": "i-0000000000000aaa1", "hours": hours,
                                                     "final": True, "source": "end"}})
    res_sha = "9" * 64
    (env.fr6dir / "smoke").mkdir(parents=True, exist_ok=True)
    (env.fr6dir / "smoke" / "MANIFEST.sha256").write_text("%s  %s.json\n" % (res_sha, rid))
    sg = L.blob(SHA, L.SMOKE_GATE_PATH)
    write(env.fr6dir / "smoke_gate.json", {"verdict": gate, "run_id": rid, "result_sha256": res_sha,
                                           "smoke_gate_sha256": gate_sha or lf_sha(sg)})


GATE_AT_HEAD, RIDERS_AT_HEAD = object(), object()


def neutrality(env, verdict="PASS", healthy=True, bundle=BUNDLE, gate=GATE_AT_HEAD, riders=RIDERS_AT_HEAD,
               **extra):
    """runs/e1b_repl/neutrality_b2.json as the registered gate writes it. gate and riders default to the LF SHA-256 of
    neutrality_gate.py and riders/PRESPEC.md at HEAD of the fake repo; None leaves the field out."""
    d = {"verdict": verdict, "riders_healthy": healthy, "bundle_sha256": bundle}
    if gate is GATE_AT_HEAD:
        gate = lf_sha(L.blob(SHA, L.RIDERS_GATE_PATH))
    if riders is RIDERS_AT_HEAD:
        riders = lf_sha(L.blob(SHA, L.RIDERS_PRESPEC_PATH))
    if gate is not None:
        d["gate_sha256"] = gate
    if riders is not None:
        d["riders_prespec_sha256"] = riders
    d.update(extra)
    write(env.tmp / "runs" / "e1b_repl" / "neutrality_b2.json", d)


# ---------------------------------------------------------------- money, contract 5 and 9.5(g)
def test_money_smoke_alone_allowed(env):
    env.repo(caller_root=ROOT_YES)
    fail, at_submit, _, ctx = L.local_guards(["smoke"], "HEAD", False)
    assert fail == [] and at_submit == []
    assert round(ctx["this"], 2) == 2.35 and ctx["earlier"] == 0.0


def test_money_36_runs_after_the_smoke_allowed(env):
    env.repo(caller_root=ROOT_YES)
    smoke_final(env, 0.30)
    fail, at_submit, _, ctx = L.local_guards(["controls", "stask"], "HEAD", False)
    assert fail == [] and at_submit == []
    assert len(ctx["todo"]) == 36 and round(ctx["earlier"] + ctx["this"], 2) == 115.04


def test_money_stask_while_controls_run_refused(env):
    env.repo(caller_root=ROOT_YES)
    smoke_final(env, 0.30)
    recs = json.loads((env.fr6dir / "launches.json").read_text())
    hours = json.loads((env.fr6dir / "instance_hours.json").read_text())
    for i, p in enumerate(J.stage_plan("controls")):
        iid = "i-%017x" % (0xbbb0 + i)
        recs.append({"stage": "controls", "run_id": p["run_id"], "instance_id": iid, "launch_outcome": "launched"})
        hours[p["run_id"]] = {"instance_id": iid, "hours": 0.5, "final": False, "source": "running"}
    write(env.fr6dir / "launches.json", recs)
    write(env.fr6dir / "instance_hours.json", hours)
    fail, at_submit, _, ctx = L.local_guards(["stask"], "HEAD", False)
    total = ctx["earlier"] + ctx["this"]
    assert total > 140 and round(total, 2) == 141.95
    assert any("above the USD 120.00 line" in f and "%.2f" % ctx["earlier"] in f and "%.2f" % ctx["this"] in f
               for f in fail)
    assert any("no final hours" in f for f in at_submit)


def _ended(env, plans, hours):
    """Add launch records and final hours for plans: hours is a list, None for a run that hit its timer unseen."""
    lp, hp = env.fr6dir / "launches.json", env.fr6dir / "instance_hours.json"
    recs, hrs = json.loads(lp.read_text()), json.loads(hp.read_text())
    for i, (p, h) in enumerate(zip(plans, hours)):
        iid = "i-%017x" % (0xccc0 + i)
        recs.append({"stage": p["stage"], "run_id": p["run_id"], "instance_id": iid, "launch_outcome": "launched"})
        hrs[p["run_id"]] = {"instance_id": iid, "hours": h or 245 / 60, "final": True,
                            "source": "end" if h else "bound"}
    write(lp, recs)
    write(hp, hrs)


def test_a_run_limit_lets_the_rest_go_in_waves(env):
    """Critic F-3, 2026-12-22: two of a first wave of 8 ran to their timers, so all 28 others together are over the
    line. --max-runs takes the first N in plan order, and the line still holds for what it takes."""
    env.repo(caller_root=ROOT_YES)
    neutrality(env)
    smoke_final(env, 0.30)
    plans = J.stage_plan("controls") + J.stage_plan("stask")
    _ended(env, plans[:8], [1.42] * 6 + [None, None])
    fail, at_submit, _, ctx = L.local_guards(["controls", "stask"], "HEAD", False)
    assert len(ctx["todo"]) == 28 and any("above the USD 120.00 line" in f for f in fail)
    fail, at_submit, _, ctx = L.local_guards(["controls", "stask"], "HEAD", False, max_runs=8)
    assert fail == [] and at_submit == [] and ctx["todo"] == plans[8:16]
    assert abs(ctx["this"] - 8 * L.COUNT_H * RATE) < 1e-9
    fail = L.local_guards(["controls", "stask"], "HEAD", False, max_runs=27)[0]
    assert ctx["earlier"] + 27 * L.COUNT_H * RATE <= 120 or any("above the USD 120.00 line" in f for f in fail)


@pytest.mark.parametrize("bad", ["--max-runs", "--max-runs=0", "--max-runs=-2", "--max-runs=x"])
def test_a_bad_run_limit_is_refused(env, bad):
    env.repo(caller_root=ROOT_YES)
    with pytest.raises(SystemExit, match="--max-runs"):
        L.main(["smoke", "--plan", bad])
    assert env.calls() == []


def test_the_submit_takes_the_run_limit(env, capsys):
    env.repo(caller_root=ROOT_YES)
    neutrality(env)
    smoke_final(env, 0.30)
    assert L.main(["controls", "stask", "--submit", "--max-runs=2"]) == 0
    recs = json.loads((env.fr6dir / "launches.json").read_text())
    assert [r["run_id"] for r in recs[1:]] == [p["run_id"] for p in J.stage_plan("controls")[:2]]


# ---------------------------------------------------------------- the one smoke rerun (critic F-2, 2026-12-22)
RERUN_YES = '2026-12-30 "yes, run the smoke once more, up to USD 281 in all"'


def test_smoke_rerun_needs_the_authors_words(env):
    env.repo(caller_root=ROOT_YES)
    smoke_final(env, gate="FAIL")
    fail = L.local_guards(["smoke"], "HEAD", False)[0]
    assert any("launched already" in f and "smoke_rerun" in f and "is empty" in f for f in fail), fail
    env.repo(caller_root=ROOT_YES, rerun=RERUN_YES)
    fail, at_submit, _, ctx = L.local_guards(["smoke"], "HEAD", False)
    assert fail == [] and at_submit == [] and ctx["todo"] == [J.smoke_rerun_plan()]
    assert round(ctx["this"], 2) == 2.35 and ctx["earlier"] > 0
    smoke_final(env, gate="PASS")
    assert any("passed its gate" in f for f in L.local_guards(["smoke"], "HEAD", False)[0])


def test_smoke_rerun_needs_a_lost_or_failed_smoke(env):
    """PRESPEC section 6: the rerun is for a smoke that's lost or fails its gate, not for one nobody has judged."""
    env.repo(caller_root=ROOT_YES, rerun=RERUN_YES)
    smoke_final(env)
    (env.fr6dir / "smoke_gate.json").unlink()
    status = env.fr6dir / "smoke" / "status" / (J.stage_plan("smoke")[0]["run_id"] + ".json")

    def fail():
        return L.local_guards(["smoke"], "HEAD", False)[0]
    assert any("neither lost nor failed" in f for f in fail()), fail()
    write(status, {"rc": 0})
    assert any("neither lost nor failed" in f for f in fail()), fail()
    write(status, {"rc": 0, "s3_result": "present"})
    assert any("neither lost nor failed" in f for f in fail()), fail()
    # rc 0 and no result file: smoke_gate.py can't judge it, so without the rerun FR-6 would be stuck
    for st in ({"rc": "lost"}, {"rc": 1}, {"rc": 0, "s3_result": "absent"}):
        write(status, st)
        assert fail() == [], st


def test_smoke_rerun_never_goes_first_or_twice(env):
    env.repo(caller_root=ROOT_YES, rerun=RERUN_YES)
    assert L.local_guards(["smoke"], "HEAD", False)[3]["todo"] == J.stage_plan("smoke")
    smoke_final(env, gate="FAIL")
    _ended(env, [J.smoke_rerun_plan()], [0.4])
    fail, _, _, ctx = L.local_guards(["smoke"], "HEAD", False)
    assert ctx["todo"] == [] and any("launched already" in f for f in fail)


def test_controls_need_the_reruns_own_pass(env):
    env.repo(caller_root=ROOT_YES, rerun=RERUN_YES)
    neutrality(env)
    smoke_final(env)                                   # the first smoke's PASS ...
    assert L.local_guards(["controls"], "HEAD", False)[0] == []
    _ended(env, [J.smoke_rerun_plan()], [0.4])         # ... doesn't count once a later smoke was launched
    assert any("not about the collected smoke" in f for f in L.local_guards(["controls"], "HEAD", False)[0])
    rid = J.smoke_rerun_plan()["run_id"]
    man = env.fr6dir / "smoke" / "MANIFEST.sha256"
    man.write_text(man.read_text() + "%s  %s.json\n" % ("8" * 64, rid))
    d = json.loads((env.fr6dir / "smoke_gate.json").read_text())
    write(env.fr6dir / "smoke_gate.json", dict(d, run_id=rid, result_sha256="8" * 64))
    assert L.local_guards(["controls"], "HEAD", False)[0] == []


def test_earlier_cost_rules():
    recs = [{"stage": "stask", "run_id": "a", "instance_id": "i-1", "launch_outcome": "launched"},
            {"stage": "stask", "run_id": "b", "launch_outcome": "unknown"},
            {"stage": "stask", "run_id": "c", "launch_outcome": "not_launched"},
            {"stage": "smoke", "run_id": "d", "instance_id": "i-2", "launch_outcome": "launched"},
            {"stage": "stask", "run_id": "e", "instance_id": "i-3", "launch_outcome": "launched"}]
    hours = {"a": {"instance_id": "i-1", "hours": 1.5, "final": True, "source": "end"},
             "d": {"instance_id": "i-2", "hours": 2.0, "final": False, "source": "running"},
             "e": {"instance_id": "i-3", "hours": 1.0, "final": True, "source": "bound"}}
    want = (1.5 + 245 / 60 + 0 + max(2.0, 75 / 60) + 245 / 60) * RATE
    assert abs(L.earlier_cost(recs, hours) - want) < 1e-9


def _exit(utc):
    return datetime.strptime(utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def test_exit_time_reads_only_the_last_exit_line():
    log = ("boot 2026-12-18T10:01:00Z; backstop +230 min; runs: r\nr: start 2026-12-18T10:03:00Z\n"
           "r: end rc=0 2026-12-18T11:20:00Z\n")
    assert L.exit_time(log) is None                             # the log's first upload, before the instance's exit
    assert L.exit_time(log + "exit 2026-12-18T11:21:30Z\n") == _exit("2026-12-18T11:21:30Z")
    assert L.exit_time("exit 2026-12-18T11:00:00Z\r\nexit 2026-12-18T11:21:30Z\r\n") == _exit("2026-12-18T11:21:30Z")
    for bad in (None, "", "exit\n", "exit 2026-12-18\n", "r: exit 2026-12-18T11:21:30Z\n",
                "exit 2026-13-40T99:99:99Z\n"):
        assert L.exit_time(bad) is None, bad


def test_hours_come_from_the_instance_log_when_aws_gives_no_end():
    """AWS gives no end time for an instance that powers itself off. Its own exit line then stands in, padded by
    EXIT_PAD_H and never above the timer. AWS's time wins when there is one."""
    rec = {"stage": "stask", "run_id": "a", "instance_id": "i-1", "launch_outcome": "launched"}
    t0, now = _exit("2026-12-18T10:00:00Z"), _exit("2026-12-19T10:00:00Z")
    down = {"i-1": {"state": "terminated", "launch": t0, "end": None}}
    cap = 245 / 60

    def hours(exits, info=down, prev=None):
        return L.measure_hours([rec], info, prev or {}, now=now, exits=exits)["a"]
    got = hours({"a": _exit("2026-12-18T11:30:00Z")})
    assert (got["source"], got["final"]) == ("log", True) and abs(got["hours"] - (1.5 + L.EXIT_PAD_H)) < 1e-3
    bound = hours({})
    assert (bound["source"], bound["final"]) == ("bound", True) and abs(bound["hours"] - cap) < 1e-3
    assert hours({"a": _exit("2026-12-18T09:59:00Z")}) == bound      # before the launch: not this instance's
    assert hours({"a": _exit("2026-12-19T10:00:01Z")}) == bound      # after now
    assert abs(hours({"a": _exit("2026-12-18T14:04:59Z")})["hours"] - cap) < 1e-3
    ended = {"i-1": dict(down["i-1"], end=_exit("2026-12-18T11:33:00Z"))}
    assert hours({"a": _exit("2026-12-18T11:30:00Z")}, ended)["source"] == "end"
    up = {"i-1": dict(down["i-1"], state="running")}
    assert hours({"a": _exit("2026-12-18T11:30:00Z")}, up)["source"] == "running"
    # a bound is replaced once the log can be read; a log's figure, or AWS's, never changes
    assert hours({"a": _exit("2026-12-18T11:30:00Z")}, prev={"a": bound}) == got
    assert hours({"a": _exit("2026-12-18T12:30:00Z")}, prev={"a": got}) == got
    assert hours({}, prev={"a": bound}) == bound
    end = hours({}, ended)
    assert hours({"a": _exit("2026-12-18T12:30:00Z")}, prev={"a": end}) == end


@pytest.mark.parametrize("last,source,want", [("exit 2026-12-18T10:18:00Z\n", "log", 0.3), ("", "bound", 75 / 60)])
def test_status_reads_the_exit_line(env, last, source, want):
    env.repo(caller_root=ROOT_YES)
    rid = J.stage_plan("smoke")[0]["run_id"]
    iid = "i-0000000000000c0c3"
    write(env.fr6dir / "launches.json", [{"stage": "smoke", "run_id": rid, "instance_id": iid, "region": "us-east-1",
                                          "launch_outcome": "launched", "s3": "e1/fr6/smoke/" + rid,
                                          "submitted_utc": "2026-12-18T10:00:00Z"}])
    env.config(states={iid: "terminated"}, launch_times={iid: "2026-12-18T10:00:00+00:00"})      # no end time
    obj = env.state / "s3" / BUCKET / "e1" / "fr6" / "smoke" / rid
    obj.mkdir(parents=True)
    (obj / "boot.log").write_text("boot 2026-12-18T10:01:00Z; backstop\n%s: end rc=0 2026-12-18T10:17:00Z\n%s"
                                  % (rid, last))
    assert L.main(["--status"]) == 0
    h = json.loads((env.fr6dir / "instance_hours.json").read_text())[rid]
    assert (h["source"], h["final"]) == (source, True)
    assert abs(h["hours"] - want - (L.EXIT_PAD_H if source == "log" else 0)) < 1e-3
    assert L.live_problems(json.loads((env.fr6dir / "launches.json").read_text()), {rid: h}) == []


def _waves(source, hours, size):
    """How many of the 36 runs the USD line lets through in waves of size, every earlier run ending like that."""
    todo, recs, hrs = J.stage_plan("controls") + J.stage_plan("stask"), [], {}
    smoke = {"stage": "smoke", "run_id": "s", "instance_id": "i-s", "launch_outcome": "launched"}
    hrs["s"] = {"instance_id": "i-s", "hours": 1.25, "final": True, "source": "bound"}
    while todo:
        n = min(size, len(todo))
        while n and L.money_problem(L.earlier_cost([smoke] + recs, hrs), L.this_cost(todo[:n])):
            n -= 1
        if not n:
            break
        for p in todo[:n]:
            iid = "i-%d" % len(recs)
            recs.append({"stage": p["stage"], "run_id": p["run_id"], "instance_id": iid, "launch_outcome": "launched"})
            hrs[p["run_id"]] = {"instance_id": iid, "hours": hours, "final": True, "source": source}
        todo = todo[n:]
    return len(recs)


def test_all_36_runs_fit_the_line_in_waves_when_logs_give_the_hours():
    """The 2026-12-23 finding: with every finished run counted at its timer, no size of wave lets all 36 go."""
    for size in (5, 8, 13, 16, 24, 32):
        assert _waves("log", 1.49 + L.EXIT_PAD_H, size) == 36, size
        assert _waves("bound", 1.49, size) < 36, size


def test_the_plans_pins_are_the_files():
    """The real plan, draft or frozen: its pins name exactly REQUIRED_PINS and, after DEVIATIONS.md's rows, equal the
    working tree's files. A file edited after its pin was filled fails here, before any launcher refuses."""
    here = Path(L.__file__).resolve().parent
    pins, bad = L.parse_pins((here / "PRESPEC.md").read_text(encoding="ascii"))
    assert bad == []
    assert sorted(pins) == sorted(L.REQUIRED_PINS)
    rows, bad = L.parse_deviations((here / "DEVIATIONS.md").read_text(encoding="ascii"))
    eff, more = L.effective_pins(pins, rows)
    assert bad + more == []
    assert {p: lf_sha((here.parents[1] / p).read_bytes()) for p in eff} == eff


# ---------------------------------------------------------------- order gates
def test_smoke_first(env):
    env.repo(caller_root=ROOT_YES)
    fail, _, _, _ = L.local_guards(["controls"], "HEAD", False)
    assert any("smoke_gate.json is missing" in f for f in fail)
    fail, _, _, _ = L.local_guards(["smoke", "controls"], "HEAD", False)
    assert fail == ["the smoke goes alone"]
    smoke_final(env, gate="FAIL")
    fail, _, _, _ = L.local_guards(["controls"], "HEAD", False)
    assert any("did not pass" in f for f in fail)
    smoke_final(env, gate_sha="0" * 64)
    fail, _, _, _ = L.local_guards(["controls"], "HEAD", False)
    assert any("not written by smoke_gate.py" in f for f in fail)
    smoke_final(env)
    assert L.local_guards(["controls"], "HEAD", False)[0] == []


@pytest.mark.parametrize("case,ok", [("missing", False), ("fail", False), ("unhealthy", False), ("other", False),
                                     ("no_gate", False), ("wrong_gate", False), ("other_riders", False),
                                     ("no_riders", False), ("fixture", False), ("pass", True), ("override", True)])
def test_neutrality_dependency(env, case, ok):
    env.repo(caller_root=ROOT_YES, override='2026-12-20 "Launch FR-6 with riders anyway"' if case == "override"
             else "")
    smoke_final(env)
    if case == "fail":
        neutrality(env, verdict="FAIL")
    elif case == "unhealthy":
        neutrality(env, healthy=False)
    elif case == "other":
        neutrality(env, bundle="e" * 64)
    elif case == "no_gate":
        neutrality(env, gate=None)
    elif case == "wrong_gate":
        neutrality(env, gate="e" * 64)
    elif case == "other_riders":
        neutrality(env, riders="e" * 64)
    elif case == "no_riders":
        neutrality(env, riders=None)
    elif case == "fixture":
        neutrality(env, synthetic_fixture="a test fixture")
    elif case == "pass":
        neutrality(env)
    fail, _, _, ctx = L.local_guards(["controls", "stask"], "HEAD", False)
    assert fail == []
    if ok:
        baked, bundle = L.bake_all(["controls", "stask"], ctx, env.tmp / "bake")
        assert bundle == BUNDLE and len(baked) == 36
    else:
        with pytest.raises(SystemExit, match="neutrality"):
            L.bake_all(["controls", "stask"], ctx, env.tmp / "bake")
    # the smoke never needs the neutrality verdict
    assert L.bake_all(["smoke"], dict(ctx, todo=J.stage_plan("smoke")), env.tmp / "bake2")[1] == BUNDLE


MISSING = "runs/e1b_repl/neutrality_b2.json is missing and the neutrality_override cell is empty"


def _np(env, rev=SHA, appr=None):
    return L.neutrality_problem(BUNDLE, {} if appr is None else appr, rev)


def test_neutrality_problem_reads_the_gate_pin_at_the_launch_commit(env):
    r = env.repo(caller_root=ROOT_YES)
    assert _np(env) == MISSING and L.neutrality_problem(BUNDLE, {}) == MISSING
    neutrality(env)
    assert _np(env) is None
    assert L.neutrality_problem(BUNDLE, {}) is None                  # no commit named: HEAD
    assert "does not resolve" in _np(env, rev="f" * 40)
    assert "not this launch's" in L.neutrality_problem("e" * 64, {}, SHA)
    # the gate edited after the freeze, committed and in the working tree: neither pin matches it any more
    r.put(L.RIDERS_GATE_PATH, b"an edited gate\n")
    why = _np(env)
    assert "neutrality_gate.py at the launch commit isn't the pinned one" in why
    assert "riders' freeze" in why
    # a verdict the edited gate wrote is refused too
    neutrality(env, gate=lf_sha(b"an edited gate\n"))
    assert "LF SHA-256 isn't the pinned one" in _np(env)


def test_neutrality_problem_needs_the_riders_freeze(env):
    env.repo(caller_root=ROOT_YES, riders_draft=True)
    neutrality(env)
    assert "DRAFT" in _np(env)
    env.repo(caller_root=ROOT_YES, registered=False)
    neutrality(env)
    assert "REGISTERED.json" in _np(env)


def test_neutrality_problem_needs_fr6s_pins_to_agree(env):
    env.repo(caller_root=ROOT_YES, fr6_pin_change={L.RIDERS_PRESPEC_PATH: "e" * 64})
    neutrality(env)
    assert "isn't the one FR-6's pins name" in _np(env)
    env.repo(caller_root=ROOT_YES, fr6_pin_change={L.RIDERS_GATE_PATH: "e" * 64})
    neutrality(env)
    assert "FR-6's pin of neutrality_gate.py" in _np(env)


def test_neutrality_override_and_missing_messages(env):
    env.repo(caller_root=ROOT_YES, override='2026-12-20 "Launch FR-6 with riders anyway"')
    assert _np(env, appr=L.approvals_at_head()[0]) is None
    neutrality(env, verdict="FAIL")
    assert _np(env, appr=L.approvals_at_head()[0]) is None
    env.repo(caller_root=ROOT_YES)
    (env.tmp / "runs" / "e1b_repl" / "neutrality_b2.json").unlink()
    assert _np(env, appr=L.approvals_at_head()[0]) == MISSING


def test_riders_paths_and_pins_agree_with_lane_d():
    assert L.RIDERS_GATE_PATH == RB.GATE_PATH and L.RIDERS_PRESPEC_PATH == RB.RIDERS_PRESPEC
    for p in (L.RIDERS_GATE_PATH, L.RIDERS_PRESPEC_PATH, J.CHECK_PROMPTS_PATH, J.CHECK_PAIRS_PATH):
        assert p in L.REQUIRED_PINS
    assert {J.CHECK_PROMPTS_PATH, J.CHECK_PAIRS_PATH, J.HQ_PROMPTS_PATH, J.PA_PAIRS_PATH} <= set(RB.RIDERS_PINNED)
    assert len(set(L.REQUIRED_PINS)) == len(L.REQUIRED_PINS)


# ---------------------------------------------------------------- D15, root, the fake aws
def test_plan_mode_makes_no_aws_call(env, capsys):
    env.repo()
    assert L.main(["smoke", "--plan"]) == 0
    out = capsys.readouterr().out
    assert "AT --submit: before 2027-01-30 UTC" in out and "fr6_smoke_count_vowels_s1299" in out
    assert env.calls() == []


def test_d15_refuses_submit_before_any_aws_call(env):
    env.repo()
    with pytest.raises(SystemExit, match="D15"):
        L.main(["smoke", "--submit"])
    assert env.calls() == []
    appr = json.loads(REAL_APPROVALS)
    appr["caller_root"]["words"] = ""
    assert L.d15_problem(appr, datetime(2027, 2, 1, tzinfo=timezone.utc)) is None
    assert L.d15_problem(appr, datetime(2026, 12, 18, tzinfo=timezone.utc))
    appr["caller_root"]["words"] = ROOT_YES
    assert L.d15_problem(appr, datetime(2026, 12, 18, tzinfo=timezone.utc)) is None


def test_root_refused_at_submit_without_allow_root(env):
    env.repo(caller_root=ROOT_YES)
    env.config(caller_arn="arn:aws:iam::%s:root" % ACCT)
    with pytest.raises(SystemExit) as e:
        L.main(["smoke", "--submit"])
    assert "root user" in str(e.value) and ACCT not in str(e.value)
    assert not any(c[:2] == ["ec2", "run-instances"] for c in env.calls())


def test_root_refused_with_empty_caller_root_even_with_allow_root(env):
    env.repo()
    env.config(caller_arn="arn:aws:iam::%s:root" % ACCT)
    with pytest.raises(SystemExit) as e:
        L.main(["smoke", "--submit", "--allow-root"])
    assert "caller_root" in str(e.value)
    assert env.calls() == []


def test_dry_run_as_root_is_read_only_and_redacted(env, capsys):
    env.repo()
    env.config(caller_arn="arn:aws:iam::%s:root" % ACCT)
    assert L.main(["smoke"]) == 0                       # the dry run is the default mode
    out = capsys.readouterr().out
    assert "dry run: every check passed" in out and "caller: root (accepted read-only" in out
    assert "AT --submit: before 2027-01-30 UTC" in out
    assert not re.search(r"\d{12}", no_iids(out))
    calls = env.calls()
    assert ["ec2", "run-instances"] == calls[-1][:2] and "--dry-run" in calls[-1]
    assert not any(c[:2] == ["s3", "cp"] for c in calls)
    assert not (env.fr6dir / "launches.json").exists()


def test_submit_smoke_then_refuse_a_second(env, capsys):
    env.repo(caller_root=ROOT_YES)
    assert L.main(["smoke", "--submit"]) == 0
    recs = json.loads((env.fr6dir / "launches.json").read_text())
    rid = J.stage_plan("smoke")[0]["run_id"]
    assert len(recs) == 1 and recs[0]["run_id"] == rid and recs[0]["launch_outcome"] == "launched"
    r = recs[0]
    assert r["rider_bundle_sha256"] == BUNDLE and r["rider_components"] == ["logv2", "pa"]
    assert r["timer_min"] == 75 and r["s3"] == "e1/fr6/smoke/" + rid and r["caller_kind"] == "iam"
    assert round(r["this_launch_usd"], 2) == 2.35 and r["earlier_usd"] == 0
    assert (env.state / "s3" / BUCKET / "e1" / "fr6" / "smoke" / rid / "job.py").is_file()
    assert (env.state / "s3" / BUCKET / "e1" / "fr6" / "smoke" / rid / "job.py.lock").is_file()
    ud = (env.state / "userdata" / (r["instance_id"] + ".sh")).read_text()
    assert L.NPZ_LINE in ud and "shutdown -h +60" in ud
    assert not (env.fr6dir / "launch.lock").exists()
    assert not re.search(r"\d{12}", no_iids(capsys.readouterr().out))
    env.fresh_caller()
    with pytest.raises(SystemExit) as e:
        L.main(["smoke", "--submit"])
    assert "launched already" in str(e.value) and "no final hours" in str(e.value)


def test_capacity_miss_stays_unlaunched(env):
    env.repo(caller_root=ROOT_YES)
    env.config(capacity_fail=["us-east-1", "us-east-2"])
    L.main(["smoke", "--submit"])
    recs = json.loads((env.fr6dir / "launches.json").read_text())
    assert recs[0]["launch_outcome"] == "not_launched" and recs[0]["instance_id"] is None
    assert L.todo_runs(["smoke"], recs) == J.stage_plan("smoke")
    assert L.earlier_cost(recs, {}) == 0.0


def test_capacity_miss_then_a_later_submit_launches(env):
    """R1-4: a capacity miss leaves only the launcher's job.py and job.py.lock under the run's prefix, and the next
    --submit launches the run (it used to refuse it for good as "already has objects under its prefix")."""
    env.repo(caller_root=ROOT_YES)
    env.config(capacity_fail=["us-east-1", "us-east-2"])
    assert L.main(["smoke", "--submit"]) == 0
    rid = J.stage_plan("smoke")[0]["run_id"]
    pre = env.state / "s3" / BUCKET / "e1" / "fr6" / "smoke" / rid
    assert sorted(p.name for p in pre.iterdir()) == ["job.py", "job.py.lock"]
    env.config()                                    # capacity is back
    env.fresh_caller()
    n0 = len(env.calls())
    assert L.main(["smoke", "--submit"]) == 0
    recs = json.loads((env.fr6dir / "launches.json").read_text())
    assert [r["launch_outcome"] for r in recs] == ["not_launched", "launched"] and recs[1]["instance_id"]
    real = [c for c in env.calls()[n0:] if c[:2] == ["ec2", "run-instances"] and "--dry-run" not in c]
    assert len(real) == 1
    subs = json.loads((env.fr6dir / "submits.json").read_text())
    assert subs[0]["not_launched"] == [rid] and subs[1]["launched"] == [rid]


@pytest.mark.parametrize("name", ["status.json", "boot.log", "job.log", "result.json", "probe_pa.npz", "other.txt"])
def test_prefix_problems_count_only_what_an_instance_left(name):
    rid = J.stage_plan("smoke")[0]["run_id"]
    pre = L.run_key("smoke", rid) + "/"
    plans = J.stage_plan("smoke")
    assert L.prefix_problems(plans, "smoke", {pre + "job.py", pre + "job.py.lock"}) == []
    assert L.prefix_problems(plans, "smoke", set()) == []
    got = L.prefix_problems(plans, "smoke", {pre + "job.py", pre + name})
    assert got == ["%s already has %s under its prefix: an instance ran it before" % (rid, name)]
    assert L.prefix_problems(plans, "controls", {pre + name}) == []          # another stage's listing


def test_instance_file_under_the_prefix_still_refuses(env):
    env.repo(caller_root=ROOT_YES)
    rid = J.stage_plan("smoke")[0]["run_id"]
    write(env.fr6dir / "launches.json", [{"stage": "smoke", "run_id": rid, "instance_id": None,
                                          "launch_outcome": "not_launched"}])
    pre = env.state / "s3" / BUCKET / "e1" / "fr6" / "smoke" / rid
    pre.mkdir(parents=True)
    for n in ("job.py", "job.py.lock", "status.json"):
        (pre / n).write_text("x")
    with pytest.raises(SystemExit) as e:
        L.main(["smoke", "--submit"])
    assert "%s already has status.json under its prefix" % rid in str(e.value)
    assert not any(c[:2] == ["s3", "cp"] for c in env.calls())


FAKE_DENIAL = ("You are not authorized to perform this operation. User: arn:aws:iam::%s:root is not authorized to "
               "perform: ec2:DescribeInstances" % ACCT)


def test_tag_scan_error_is_a_redacted_refusal(env):
    """R1-5: an EC2 error in the tag scan (dry run and --submit) refuses with its text redacted, no traceback."""
    env.repo(caller_root=ROOT_YES)
    env.config(tag_scan_error=FAKE_DENIAL)
    for mode in ("--dry-run", "--submit"):
        env.fresh_caller()
        with pytest.raises(SystemExit) as e:
            L.main(["smoke", mode])
        msg = str(e.value)
        assert "the tag scan for FR-6 instances failed" in msg and "<arn>" in msg, msg
        assert "arn:aws" not in msg and not re.search(r"\d{12}", no_iids(msg))
    assert not any(c[:2] == ["s3", "cp"] for c in env.calls())
    assert not any(c[:2] == ["ec2", "run-instances"] and "--dry-run" not in c for c in env.calls())


def test_status_tag_scan_error_is_a_redacted_warning(env, capsys):
    """R1-5 for --status: a failed tag scan prints a redacted WARNING and exits 1. The scan runs with no launch record
    too, since a submit killed after RunInstances leaves none."""
    env.repo(caller_root=ROOT_YES)
    env.config(tag_scan_error=FAKE_DENIAL)
    assert L.main(["--status"]) == 1
    out = capsys.readouterr().out
    assert "no launched FR-6 run" in out and "WARNING: the tag scan for FR-6 instances failed" in out
    assert "<arn>" in out and "arn:aws" not in out and not re.search(r"\d{12}", no_iids(out))
    env.config()
    assert L.main(["--status"]) == 0
    assert any(c[:2] == ["ec2", "describe-instances"] and "--filters" in c for c in env.calls())


def test_main_redacts_an_unexpected_error(env, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("aws ec2 describe-instances failed: User: arn:aws:iam::%s:root, key AKIAABCDEFGHIJKLMNOP, "
                           "account %s" % (ACCT, ACCT))
    monkeypatch.setattr(L, "status_rows", boom)
    with pytest.raises(SystemExit) as e:
        L.main(["--status"])
    msg = str(e.value)
    assert msg.startswith("ERROR: RuntimeError: ") and "<arn>" in msg and "<keyid>" in msg and "<acct>" in msg
    assert not re.search(r"\d{12}", msg) and e.value.__suppress_context__
    monkeypatch.setattr(L, "status_rows", lambda: (_ for _ in ()).throw(SystemExit("REFUSE: arn:aws:iam::%s:root"
                                                                                   % ACCT)))
    with pytest.raises(SystemExit) as e:
        L.main(["--status"])
    assert str(e.value) == "REFUSE: <arn>"
    assert L.main(["--no-such-flag"]) == 2


def test_status_and_collect(env, capsys):
    env.repo(caller_root=ROOT_YES)
    rid = J.stage_plan("smoke")[0]["run_id"]
    iid = "i-0000000000000c0c1"
    write(env.fr6dir / "launches.json", [{"stage": "smoke", "run_id": rid, "instance_id": iid, "region": "us-east-1",
                                          "launch_outcome": "launched", "s3": "e1/fr6/smoke/" + rid,
                                          "submitted_utc": "2026-12-18T10:00:00Z"}])
    env.config(states={iid: "terminated"}, ended={iid: "2026-12-18 10:18:00"},
               launch_times={iid: "2026-12-18T10:00:00+00:00"})
    obj = env.state / "s3" / BUCKET / "e1" / "fr6" / "smoke" / rid
    obj.mkdir(parents=True)
    (obj / "result.json").write_text(json.dumps({"run_id": rid, "x": 1}))
    (obj / "job.log").write_text("STEP 0\nrole arn:aws:iam::%s:role/fr-e1-runner\n" % ACCT)
    (obj / "boot.log").write_text("boot\n")
    (obj / "status.json").write_text(json.dumps({"run_id": rid, "step": 19, "rc": 0, "ts": "x"}))
    (obj / "probe_pa.npz").write_bytes(b"NPZ")
    assert L.main(["--status"]) == 0
    hours = json.loads((env.fr6dir / "instance_hours.json").read_text())
    assert hours[rid]["final"] and hours[rid]["source"] == "end" and abs(hours[rid]["hours"] - 0.3) < 1e-6
    assert L.main(["smoke", "--collect"]) == 0
    sdir = env.fr6dir / "smoke"
    assert json.loads((sdir / (rid + ".json")).read_text())["x"] == 1
    log = (sdir / "logs" / (rid + ".log")).read_text()
    assert ACCT not in log and "<arn>" in log
    assert (sdir / "riders" / (rid + ".probe_pa.npz")).read_bytes() == b"NPZ"
    st = json.loads((sdir / "status" / (rid + ".json")).read_text())
    assert st["rc"] == 0 and st["s3_probe_pa"] == "present" and st["s3_result"] == "present"
    man = (sdir / "MANIFEST.sha256").read_text().splitlines()
    names = sorted(ln.split("  ", 1)[1] for ln in man)
    assert names == sorted(["%s.json" % rid, "logs/%s.log" % rid, "logs/%s.boot.log" % rid,
                            "riders/%s.probe_pa.npz" % rid, "status/%s.json" % rid])
    assert not re.search(r"\d{12}", no_iids(capsys.readouterr().out))


def test_collect_waits_for_final_runs(env):
    env.repo(caller_root=ROOT_YES)
    rid = J.stage_plan("smoke")[0]["run_id"]
    iid = "i-0000000000000c0c2"
    write(env.fr6dir / "launches.json", [{"stage": "smoke", "run_id": rid, "instance_id": iid, "region": "us-east-1",
                                          "launch_outcome": "launched", "s3": "e1/fr6/smoke/" + rid}])
    env.config(states={iid: "running"}, launch_times={iid: "2026-12-18T10:00:00+00:00"})
    with pytest.raises(SystemExit, match="1 of 1 launched runs of smoke haven't ended"):
        L.main(["smoke", "--collect"])
    # final, but the instance is still up: it uploads its boot.log once more, with the exit line, before it goes
    obj = env.state / "s3" / BUCKET / "e1" / "fr6" / "smoke" / rid
    obj.mkdir(parents=True)
    (obj / "status.json").write_text(json.dumps({"run_id": rid, "step": 19, "rc": 0, "ts": "x"}))
    with pytest.raises(SystemExit, match="1 of 1 launched runs of smoke haven't ended"):
        L.main(["smoke", "--collect"])
    assert not (env.fr6dir / "smoke").exists()


def _three_controls(env, empty=()):
    """Three controls launched and ended, each with a status and a boot log in S3. Those in empty have only the job
    the launcher uploads before RunInstances."""
    recs, ids = [], [p["run_id"] for p in J.stage_plan("controls")[:3]]
    for k, rid in enumerate(ids):
        recs.append({"stage": "controls", "run_id": rid, "instance_id": "i-%017x" % (0xd0 + k), "region": "us-east-1",
                     "launch_outcome": "launched", "s3": "e1/fr6/controls/" + rid,
                     "submitted_utc": "2026-12-18T10:00:00Z"})
        obj = env.state / "s3" / BUCKET / "e1" / "fr6" / "controls" / rid
        obj.mkdir(parents=True)
        (obj / "job.py").write_text("print('job')\n")
        if rid not in empty:
            (obj / "result.json").write_text(json.dumps({"run_id": rid}))
            (obj / "boot.log").write_text("boot\nexit 2026-12-18T11:20:00Z\n")
            (obj / "status.json").write_text(json.dumps({"run_id": rid, "step": 399, "rc": 0, "ts": "x"}))
    write(env.fr6dir / "launches.json", recs)
    iids = [r["instance_id"] for r in recs]
    cfg = {"states": {i: "terminated" for i in iids}, "launch_times": {i: "2026-12-18T10:00:00+00:00" for i in iids}}
    return ids, cfg


def test_a_failed_listing_is_not_an_empty_run(env):
    """An S3 listing that fails (an expired login, say) says nothing about the run: collect copies nothing of it,
    refuses, and takes it the next time."""
    env.repo(caller_root=ROOT_YES)
    ids, cfg = _three_controls(env)
    env.config(ls_fail=[ids[1]], **cfg)
    with pytest.raises(SystemExit, match="1 run.s. .*%s" % ids[1]):
        L.main(["controls", "--collect"])
    sdir = env.fr6dir / "controls"
    assert not (sdir / "status" / (ids[1] + ".json")).exists() and ids[1] not in (sdir / "MANIFEST.sha256").read_text()
    env.config(**cfg)
    assert L.main(["controls", "--collect"]) == 0
    assert all(json.loads((sdir / "status" / (r + ".json")).read_text())["rc"] == 0 for r in ids)


def test_a_listing_that_fails_without_a_word_is_a_failure(env, monkeypatch):
    """A launched run's prefix always holds its job files, so an empty listing is a fault and never a lost run."""
    env.repo(caller_root=ROOT_YES)
    _, cfg = _three_controls(env)
    env.config(**cfg)
    real = L.s3
    monkeypatch.setattr(L, "s3", lambda *a: (1, "", "") if a[0] in ("ls", "cp") else real(*a))
    with pytest.raises(SystemExit, match="3 run.s. weren't copied"):
        L.main(["controls", "--collect"])
    assert not list((env.fr6dir / "controls" / "status").glob("*.json"))


def test_a_copy_cut_short_is_replaced(env):
    """A result file the manifest doesn't list is left from a collect that died, so the next collect replaces it. One
    the manifest lists never changes."""
    env.repo(caller_root=ROOT_YES)
    ids, cfg = _three_controls(env)
    env.config(**cfg)
    d = env.fr6dir / "controls" / (ids[0] + ".json")
    d.parent.mkdir(parents=True)
    d.write_text('{"run_')
    assert L.main(["controls", "--collect"]) == 0
    assert json.loads(d.read_text())["run_id"] == ids[0]
    (env.state / "s3" / BUCKET / "e1" / "fr6" / "controls" / ids[0] / "result.json").write_text('{"other": 1}')
    with pytest.raises(SystemExit, match="differs from the copy collected before"):
        L.main(["controls", "--collect"])
    assert json.loads(d.read_text())["run_id"] == ids[0]


def test_a_final_run_must_list_its_status(env, monkeypatch):
    env.repo(caller_root=ROOT_YES)
    ids, cfg = _three_controls(env)
    env.config(**cfg)
    real = L.s3

    def s3(*args):
        rc, so, se = real(*args)
        if args[0] == "ls" and ids[2] in args[1]:
            so = "\n".join(ln for ln in so.splitlines() if "status.json" not in ln)
        return rc, so, se
    monkeypatch.setattr(L, "s3", s3)
    with pytest.raises(SystemExit, match=ids[2]):
        L.main(["controls", "--collect"])
    assert not (env.fr6dir / "controls" / "status" / (ids[2] + ".json")).exists()


def test_a_lost_run_with_nothing_uploaded_is_collected_as_lost(env):
    env.repo(caller_root=ROOT_YES)
    ids = [p["run_id"] for p in J.stage_plan("controls")[:3]]
    ids, cfg = _three_controls(env, empty=ids[1:2])
    env.config(**cfg)
    assert L.main(["controls", "--collect"]) == 0
    st = json.loads((env.fr6dir / "controls" / "status" / (ids[1] + ".json")).read_text())
    assert st["rc"] == "lost" and st["s3_result"] == "absent"


# ---------------------------------------------------------------- the freeze, approvals, user data, redaction
def test_freeze_checks(env):
    r = env.repo(caller_root=ROOT_YES)
    assert L.freeze_problems(SHA)[0] == []
    env.repo(draft=True)
    assert any("DRAFT" in f for f in L.freeze_problems(SHA)[0])
    r = env.repo()
    (env.tmp / "wt" / L.JOB_PATH).write_bytes(b"changed\n")
    assert any(L.JOB_PATH in f and "working tree" in f for f in L.freeze_problems(SHA)[0])
    r = env.repo()
    del r.blobs[L.PRESPEC_OTS_PATH]
    assert any(".ots" in f for f in L.freeze_problems(SHA)[0])
    r = env.repo()
    r.put(L.PRESPEC_SHA_PATH, ("%s  PRESPEC.md\n" % ("0" * 64)).encode("ascii"))
    assert any("PRESPEC.sha256" in f for f in L.freeze_problems(SHA)[0])
    r = env.repo()
    r.put(L.DEVIATIONS_PATH, b"# deviations\n", wt=False)
    old = lf_sha(r.blobs[L.JOB_PATH])
    r.put(L.JOB_PATH, b"moved\n")
    assert any(L.JOB_PATH in f for f in L.freeze_problems(SHA)[0])
    r.put(L.DEVIATIONS_PATH, ("```pins-deviation\nPIN %s %s %s 2026-12-20 a test move\n```\n"
                              % (L.JOB_PATH, old, lf_sha(b"moved\n"))).encode("ascii"))
    assert L.freeze_problems(SHA)[0] == []


def test_real_prespec_names_every_required_pin_and_can_freeze():
    """Holds before and after the freeze: the marker is line 1 of a draft and nowhere in a frozen plan."""
    here = Path(L.__file__).resolve().parent
    text = (here / "PRESPEC.md").read_text(encoding="ascii")
    draft = not (here / "PRESPEC.sha256").is_file()
    assert text.startswith("DRAFT, NOT FROZEN\n") == draft
    # the freeze drops only the first line, so no other line may hold the marker word, or no freeze could pass
    assert not [ln for ln in text.split("\n")[draft:] if L._DRAFT.search(ln)]
    blocks = L.fenced_blocks(text, "pins")
    assert len(blocks) == 1
    named = {ln.split()[-1] for ln in blocks[0] if ln.strip()}
    assert named == set(L.REQUIRED_PINS)


def test_approvals():
    appr = json.loads(REAL_APPROVALS)
    assert set(appr) == {"fr6", "caller_root", "neutrality_override", "smoke_rerun"}
    assert appr["fr6"]["usd"] == 120.0 and L.approval_problem(appr["fr6"]["words"]) is None
    for cell in ("caller_root", "neutrality_override", "smoke_rerun"):    # empty, or the author's dated, quoted words
        assert appr[cell]["words"] == "" or L.approval_problem(appr[cell]["words"]) is None, cell
    assert L.approvals_problems(appr) == []
    appr["caller_root"]["words"] = ""
    assert L.root_consent_problem(appr)
    bad = json.loads(REAL_APPROVALS)
    bad["fr6"]["usd"] = 279.0
    assert any("stage line" in f for f in L.approvals_problems(bad))
    assert L.approval_problem("") == "is empty"
    assert L.approval_problem('2026-12-18 "not yet"').startswith("says")
    assert L.approval_problem('"yes"') == "has no YYYY-MM-DD date"
    assert L.approval_problem("2026-12-18 yes") == "has no quoted words of the author's"


def test_user_data():
    for stage, back, job in (("smoke", 60, 45), ("controls", 230, 200), ("stask", 230, 200)):
        rid = J.stage_plan(stage)[0]["run_id"]
        ud = L.render_userdata(stage, rid)
        lines = ud.split("\n")
        i = lines.index('  [ -f "$RES" ] && put "$RES" "$B/result.json"')
        assert lines[i + 1] == L.NPZ_LINE
        assert "shutdown -h +%d" % back in ud and "timeout --kill-after=120 %dm" % job in ud
        assert 'RUNS="%s"' % rid in ud and "s3://%s/e1/fr6/%s" % (L.BUCKET, stage) in ud
        assert L.timer_min(stage) == back + 15
    assert L.timer_min("stask") == 245 and L.timer_min("smoke") == 75


def test_redact():
    s = "arn:aws:iam::123456789012:root i-0123456789abcdef0 AKIAABCDEFGHIJKLMNOP 123456789012 fr-deploy-123456789012"
    assert L.redact(s) == "<arn> i-0123456789abcdef0 <keyid> <acct> fr-deploy-<acct>"


def test_caller_problem_is_fr1s():
    p = Path(L.__file__).resolve().parents[1] / "fr1_lrspike" / "launch_fr1_aws.py"
    if not p.is_file():
        pytest.skip("FR-1's launcher is absent")
    import ast
    src = p.read_text(encoding="utf-8")
    mine = Path(L.__file__).read_text(encoding="utf-8")

    def body(text, name):
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                node.body = node.body[1:] if isinstance(node.body[0], ast.Expr) else node.body   # docstring aside
                return ast.dump(node)
    for name in ("caller_problem", "root_consent_problem", "approval_problem", "ots_problem"):
        a, b = body(src, name), body(mine, name)
        if name == "root_consent_problem":       # FR-1 names its helper _approvals_at_head
            a = a.replace("_approvals_at_head", "approvals_at_head")
        if name == "ots_problem":                # the one message names PRESPEC.md, not FR-1's gate file
            a = a.replace("not the gate file's sha256", "not PRESPEC.md's sha256")
        assert a == b, name
