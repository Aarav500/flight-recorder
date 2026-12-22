"""Every refusal of launch_first8_aws.py, on a made-up world. One that needs no AWS comes before any AWS call."""
import json

import pytest

import j6_registry as R
import j6_safety as S
import launch_first8_aws as L
import synth_j6
from conftest import ROOT
from first8_world import DRY, HEAD, MAIN, OLD, SUBMIT, TELL, as_json, link
from test_j6_safety import ROOT_ARN, USER_ARN


# ------------------------------------------------------------------------------------------
# refusals that need no AWS
def words(**over):
    return lambda w: w.fill(**over)


def pins(change=lambda t: t, **cells):
    return lambda w: w.freeze(change, **cells)


def blob(path, disk=True, head=True):
    return lambda w: w.put(path, w.cloud.commits[HEAD][path] + b"# x\n", disk, head)


def first_run(how):
    return lambda w: w.j6({r.run_id: b"x" for r in MAIN}, {MAIN[3].run_id: how})


def bad_raw(w):
    synth_j6.put(R.result_path("main", MAIN[3].run_id), b"other bytes")


def no_line(w):
    p = R.manifest_path("main")
    synth_j6.put(p, "".join(x for x in p.read_text().splitlines(True) if MAIN[3].run_id + ".json" not in x))


SAFETY, J6_PINS = "experiments/j6_launch/j6_safety.py", "experiments/j6_launch/pins.json"
LOCAL = {
    "the scoring words are gone": (words(scoring__words=""), "scoring is empty"),
    "the download words are empty": (words(downloads__words=""), "downloads is empty"),
    "words without a date": (words(downloads__words='"Yes"'), "has no YYYY-MM-DD date"),
    "words without quotes": (words(downloads__words="2026-12-22 yes"), "has no quoted words"),
    "another ceiling": (words(scoring__usd=50.0), "another ceiling"),
    "another judge": (words(downloads__revision="0" * 40), "doesn't name the judge"),
    "other bytes": (words(downloads__bytes=1), "doesn't name the judge"),
    "no joint commit": (pins(joint_commit=""), "isn't frozen"),
    "no hash of JOB_PINS.md": (pins(job_pins_sha256=""), "isn't frozen"),
    "another JOB_PINS.md": (pins(job_pins_sha256="0" * 64), "isn't the file pins.json names"),
    "JOB_PINS.md of another commit": (pins(lambda t: t.replace(OLD, "e" * 40)), "doesn't name --commit"),
    "JOB_PINS.md without the job": (pins(lambda t: t.replace(L.JOB, "x.py")), "doesn't name %s with" % L.JOB),
    "JOB_PINS.md isn't there": (lambda w: (w.state / "pinned" / "JOB_PINS.md").unlink(), "JOB_PINS.md isn't there"),
    "a changed file on disk": (blob(L.JOB, head=False), "%s: differs from its blob" % L.JOB),
    "j6_safety.py changed on disk": (blob(SAFETY, head=False), "%s: differs from its blob" % SAFETY),
    "j6_safety.py changed since --commit": (blob(SAFETY), "%s at --commit isn't the one at HEAD" % SAFETY),
    "an uncommitted file": (lambda w: w.put(L.FOLDER + "/x.py", b"", head=False), "x.py isn't committed"),
    "a commit that isn't in the history": (lambda w: w.cloud.commits[OLD].update(stray=b""), "isn't HEAD or an"),
    "git doesn't ignore the folder": (lambda w: setattr(w.cloud, "ignored", False), "add the line runs/j6/"),
    "a run that's running": (first_run("running"), "aren't all settled"),
    "a run that never launched": (first_run("queued"), "aren't all settled"),
    "a run that failed once": (first_run("failed once"), "aren't all settled"),
    "a raw file with other bytes": (bad_raw, "isn't the one its MANIFEST"),
    "a raw file without a manifest line": (no_line, "isn't the one its MANIFEST"),
    "no link.json": (lambda w: (R.reports_dir() / "link.json").unlink(), "run J6's link_check.py first"),
    "a run link.json doesn't have": (link(lambda d: d["rows"].pop()), "run J6's link_check.py first"),
    "a link.json of other bytes": (link(lambda d: d["rows"][0].update(result_sha256="0" * 64)),
                                   "run J6's link_check.py first"),
    "a link.json of another reader": (link(lambda d: d.update(reducer_sha256="0" * 64)),
                                      "run J6's link_check.py first"),
    "a link.json that names no reader": (link(lambda d: d.pop("reducer_sha256")), "run J6's link_check.py first"),
    "J6's pins.json changed on disk": (blob(J6_PINS, head=False), "%s: differs from its blob" % J6_PINS),
    "J6's pins.json changed since --commit": (blob(J6_PINS), "%s at --commit isn't the one at HEAD" % J6_PINS),
}


@pytest.mark.parametrize("submit", [False, True])
@pytest.mark.parametrize("name", LOCAL)
def test_a_local_refusal_comes_before_any_aws_call(world, name, submit):
    spoil, why = LOCAL[name]
    spoil(world)
    rc, text = world.run(*(SUBMIT if submit else DRY))
    assert rc == 1 and why in text and "REFUSE" in text and not world.cloud.calls
    assert not (world.state / "launches.json").exists() and not S.lock_path(L.lane()).exists()


def test_as_committed_it_refuses(world):
    """With the author's words as they are in the repository. They're all there, and without JOB_PINS.md in pins.json
    nothing launches. Without the words the same command names the empty cells."""
    said = json.loads((ROOT / L.FOLDER / "approvals.json").read_bytes())
    pins = json.loads((ROOT / L.FOLDER / "pins.json").read_bytes())
    world.put(L.FOLDER + "/pins.json", as_json(dict(pins, joint_commit="", job_pins_sha256="")))
    world.put(L.FOLDER + "/approvals.json", as_json(said))
    rc, text = world.run(*SUBMIT, "--allow-root")
    assert rc == 1 and "isn't frozen" in text and "is empty\n" not in text.replace("a cell is empty", "")
    said["downloads"]["words"] = said["caller_root"]["words"] = ""
    world.put(L.FOLDER + "/approvals.json", as_json(said))
    rc, text = world.run(*SUBMIT, "--allow-root")
    assert rc == 1 and "downloads is empty" in text and "caller_root is empty" in text and not world.cloud.calls


def test_nothing_of_j6s_is_read_before_the_code_checks_pass(world, monkeypatch):
    monkeypatch.setattr(L, "raw_runs", lambda: pytest.fail("read"))
    blob(SAFETY, head=False)(world)
    assert world.run(*DRY)[0] == 1


# ------------------------------------------------------------------------------------------
# refusals that ask AWS
def root_caller(w):
    w.cloud.arn = ROOT_ARN % S.ACCOUNT


def stray(w):
    w.cloud.instances["i-stray"] = {"id": "i-stray", "region": "us-east-2", "state": "running", "launch": w.cloud.now,
                                    "tag": L.lane().project, "stage": "score", "end": None}


ASKS = {
    "the root user without the flag": (root_caller, "pass --allow-root"),
    "another account": (lambda w: setattr(w.cloud, "arn", USER_ARN % ("9" * 12)), "isn't the bucket's"),
    "keys in the environment": (lambda w: w.mp.setenv("AWS_ACCESS_KEY_ID", "x"), "set in the environment"),
    "an instance nobody recorded": (stray, "has this lane's tag and no launch record"),
    "files of an instance in S3": (lambda w: w.cloud.objects.update({"e1/j6_first8/a1/first8/boot.log": b"x"}),
                                   "already holds files"),
    "no AMI": (lambda w: setattr(w.cloud, "ami", "deregistered"), "no region has the AMI and room"),
    "no quota": (lambda w: setattr(w.cloud, "quota", 3.0), "no region has the AMI and room"),
    "a dry run EC2 refuses": (lambda w: setattr(w.cloud, "dry", "UnauthorizedOperation"), "UnauthorizedOperation"),
    "a role without rights": (lambda w: setattr(w.cloud, "policy", []), "doesn't allow s3:GetObject"),
}


@pytest.mark.parametrize("name", ASKS)
def test_a_refusal_after_asking_aws(world, name):
    spoil, why = ASKS[name]
    spoil(world)
    rc, text = world.run(*SUBMIT)
    assert rc == 1 and why in text and not world.cloud.requests and not S.lock_path(L.lane()).exists()


def test_the_root_user_with_the_flag_and_the_words(world):
    root_caller(world)
    assert world.run(*SUBMIT, "--allow-root")[0] == 0


def test_an_aws_error_is_sealed(world):
    world.cloud.fail = {"describe-images": "Throttled" + TELL, "get-service-quota": "x", "describe-instances": "y"}
    rc, text = world.run(*DRY)
    assert rc == 1 and text == "AwsError: the text is in runs/j6/SEALED/first8/reports/errors.txt\n"
