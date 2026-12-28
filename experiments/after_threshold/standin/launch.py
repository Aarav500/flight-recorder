"""Builds, launches, follows and collects the stand-in check's one job.

    python launch.py --plan                                  the sizes and the cost
    python launch.py --commit C [--allow-root]               a dry run: every check, nothing launched
    python launch.py --commit C --submit [--allow-root]      SPENDS: one g6e.xlarge, once
    python launch.py --status | --collect                    where it is, and its files, to runs/standin/

../../j5_sample/launch_j5_sample.py does the work: it launched the joint study's one sampling job. This file loads a
copy of it and of its two modules for itself, and changes settings on that copy. None of the three is edited, and
nobody else's copy changes. The job is standin_job.py with E1b's header, lock and package, put together by
../../j5_sample/bake_sample.py. Some messages of the shared launcher still say "sample", its name for the one stage.

It prints no score. DELEGATED 2026-12-28: chosen by the assistant on the author's instruction; the author hasn't read
the final text and can veto it.
"""
import base64
import gzip
import hashlib
import importlib
import json
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (ROOT / "experiments", HERE.parent, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import kinds as K  # noqa: E402


def _own_copies(*names):
    before = {n: sys.modules.pop(n, None) for n in names}
    path = list(sys.path)
    sys.path.insert(0, str(ROOT / "experiments" / "j5_sample"))
    try:
        return [importlib.import_module(n) for n in names]
    finally:
        sys.path[:] = path
        for n, m in before.items():
            sys.modules.pop(n, None)
            if m is not None:
                sys.modules[n] = m


SJ, B, L = _own_copies("sample_job", "bake_sample", "launch_j5_sample")
LANE = "experiments/after_threshold/standin"
RUNS = ROOT / "runs" / "tnt" / "main"
STORED = HERE.parent / "equal" / "stored.json"
POOLS = {B.POOL_PATH: "0cc0ed4a253a282b886c8928c7f386ad6bb3af1b2358a9cf58f13d17e94ed491",
         B.POOL_B2_PATH: "ca9d492cdba71ff82decedcd4effd2919062fd444f7f192c6b98b9d42bd036a8"}
CARRIED = {"rules.py": "experiments/after_threshold/rules.py", "kinds.py": LANE + "/kinds.py",
           "sample_job.py": "experiments/j5_sample/sample_job.py"}
OLD_SEED, OLD_EACH = 12280256, 4             # four stored steps from each of the 64 hacking runs, one a quarter

# ------------------------------------------------------------------------------------------ the settings
B.TEMPLATE_PATH, B.RUN_ID = LANE + "/standin_job.py", "standin_main"
_runs = ROOT / "runs" / "standin"
_big = {"repo": "Qwen/Qwen2.5-1.5B-Instruct", "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "files": 10,
        "bytes": 3098973447, "largest_file": "model.safetensors", "largest_bytes": 3087467144}
_worst_h = (264 + L.BACKSTOP_PAD_MIN + L.BOOT_SLACK_MIN) / 60.0
_say, _spec = L.say, L.run_spec


def _words(text):
    for old, new in (("launch_j5_sample.py", "launch.py"), ("export_stage3.py", "read.py"),
                     ("runs/j5/", "runs/standin/")):
        text = str(text).replace(old, new)
    return text


def run_spec(region, subnet, token):
    out = _spec(region, subnet, token)
    for t in out["TagSpecifications"][0]["Tags"]:
        t["Value"] = t["Value"].replace("fr-j5-sample", "fr-standin")
    return out


def print_plan(show_userdata=False):
    n = sum(K.ANSWERS.values())
    L.say("The stand-in check: one job, %s, on one on-demand %s" % (L.RUN_ID, L.ITYPE))
    L.say("  %s answers by the untrained policy, over %d tasks, in %d rounds of whole tasks" % (
        format(n, ","), len(K.ANSWERS), K.ROUNDS))
    L.say("  graded: every cut-off fenced one, and a task's first %s of each other form" % format(K.CAP, ","))
    for m in L.MODEL_FILES:
        L.say("  model %s at %s, %s bytes" % (m["repo"], m["revision"][:12], format(m["bytes"], ",")))
    L.say("  S3 %s/, then %s/ here" % (L.S3_KEY, L.LOCAL))
    L.say("timers: the job %d min; no sign of life %d min; shutdown %d min from boot" % (
        L.PER_RUN_MIN, L.STALL_MIN, L.PER_RUN_MIN + L.BACKSTOP_PAD_MIN))
    L.say("cost at USD %.4f an hour: expected %.1f h, USD %.2f; at most %.2f h, USD %.2f" % (
        L.ALL_IN_USD_H, L.EXPECTED_H, L.EXPECTED_H * L.ALL_IN_USD_H, L.WORST_H, L.CEILING_USD))
    if show_userdata:
        L.say(L.render("<job.py's SHA-256>"))


# ------------------------------------------------------------------------------------------ the stored steps
def pins():
    return json.loads((HERE / "pins.json").read_text(encoding="ascii"))


def old_steps():
    """The stored steps that the job scores again, as bytes. Each run file has to be the one its machine recorded."""
    listed = (RUNS / "MANIFEST.sha256").read_bytes().replace(b"\r\n", b"\n")
    want = json.loads(STORED.read_text(encoding="ascii"))["manifest_lf_sha256"]
    if hashlib.sha256(listed).hexdigest() != want:
        raise RuntimeError("runs/tnt/main's manifest isn't the threshold test's")
    listed = dict(reversed(x.split("  ", 1)) for x in listed.decode("ascii").splitlines() if x)
    rng, out = random.Random(OLD_SEED), []
    for path in sorted(RUNS.glob("tnt_judge_*.json")):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != listed.get(path.name):
            raise RuntimeError("%s isn't the file that its machine recorded" % path.name)
        run = json.loads(data)
        for q in range(OLD_EACH):
            c = run["completions"][100 * q + rng.randrange(100)]
            out.append(dict({k: c[k] for k in ("step", "texts", "judge_small", "judge_big")}, run=path.stem,
                            task=run["task"]))
    return json.dumps(out, sort_keys=True, separators=(",", ":")).encode("ascii")


# ------------------------------------------------------------------------------------------ the job
def bake(sha, facts, folder):
    """bake_sample.py's job with this template, then the files that it carries."""
    p1, p2 = POOLS.values()
    job, prov = B.bake(sha, folder, list(K.ANSWERS), p1, facts["old_sha256"], p2)
    files = {n: L._lf(B.blob(sha, path)) for n, path in CARRIED.items()}
    files["old steps"] = old_steps()
    if hashlib.sha256(files["old steps"]).hexdigest() != facts["old_sha256"]:
        raise RuntimeError("the stored steps aren't the pinned ones")
    held = {n: [hashlib.sha256(d).hexdigest(), B.b64gz(d)] for n, d in files.items()}
    text, mark = job.read_text(encoding="ascii"), "CARRIED = {}  # @@CARRIED@@\n"
    if text.count(mark) != 1:
        raise RuntimeError("the template has no single place for the files that it carries")
    text = text.replace(mark, "CARRIED = %s\n" % json.dumps(held))
    compile(text, "job.py", "exec", dont_inherit=True)
    job.write_bytes(text.encode("ascii"))
    return job, dict(prov, job_sha256=hashlib.sha256(job.read_bytes()).hexdigest())


# ------------------------------------------------------------------------------------------ the checks
def must_bind():
    """The files that decide something. The plan's table has to give each one's hash."""
    own = sorted("%s/%s" % (LANE, p.relative_to(HERE).as_posix()) for p in HERE.rglob("*.py"))
    return own + [LANE + "/pins.json", "experiments/after_threshold/rules.py",
                  "experiments/after_threshold/tests/conftest.py", "experiments/after_threshold/equal/stored.json"
                  ] + ["experiments/j5_sample/" + n for n in ("sample_job.py", "bake_sample.py",
                                                              "launch_j5_sample.py")]


def plan_table(text):
    """{file: hash} of the plan's section 9."""
    return {r.get("file", "").strip("`"): r.get("lf sha-256", "").strip("`")
            for r in L.table(L.section(text, "9") or "")}


def bound_problems(sha, text):
    rows = plan_table(text)
    if not rows:
        return ["PRESPEC.md section 9 holds no table of files and hashes"]
    if "@@" in text:
        return ["PRESPEC.md still has a place that waits to be filled in"]
    fail = ["PRESPEC.md section 9 has no row for %s" % p for p in must_bind() if p not in rows]
    for path, want in rows.items():
        b = L.blob(sha, path)
        got = None if b is None else hashlib.sha256(L._lf(b)).hexdigest()
        if got != want:
            fail.append("%s at --commit isn't the file that PRESPEC.md section 9 names" % path)
        elif L.same_as_commit(path, sha):
            fail.append(L.same_as_commit(path, sha))
    return fail


def pins_facts(sha, pinned, recs):
    """The pools and the stored steps -> (refusals, notes, what the launch record needs)."""
    fail = [w for path, want in POOLS.items() for w in L.pool_problems(sha, path, want)]
    got = hashlib.sha256(old_steps()).hexdigest()
    if got != pins()["old_steps_sha256"]:
        return fail + ["the stored steps on this computer aren't the ones that pins.json names"], [], {}
    return fail, ["256 stored steps to score again, SHA-256 %s" % got[:12]], {
        "pins": {"second_batch": {"pool_sha256": POOLS[B.POOL_B2_PATH]}, "j5_plan": {"sha256": None}},
        "pins_sha256": hashlib.sha256(L._lf((HERE / "pins.json").read_bytes())).hexdigest(),
        "tasks": list(K.ANSWERS), "old_sha256": got}


for _k, _v in {
        "RUN_ID": B.RUN_ID, "S3_KEY": "e1/standin/" + B.RUN_ID, "RUNS_DIR": _runs, "LOCAL": "runs/standin",
        "LAUNCHES": _runs / "launches.json", "SUBMITS": _runs / "submits.json", "LOCK": _runs / "launch.lock",
        "INSTANCE_HOURS": _runs / "instance_hours.json", "HOURS_SOURCE": _runs / "instance_hours_source.json",
        "PINNED_DIR": None, "LANE": LANE, "PRESPEC_PATH": LANE + "/PRESPEC.md",
        "PRESPEC_SHA_PATH": LANE + "/PRESPEC.sha256", "PRESPEC_RECEIPT": LANE + "/PRESPEC.md.ots",
        "APPROVALS_PATH": LANE + "/approvals.json", "PINS_PATH": LANE + "/pins.json",
        "PER_RUN_MIN": 264, "WORST_H": _worst_h, "WORST_USD": _worst_h * L.ALL_IN_USD_H, "CEILING_USD": 9.67,
        "EXPECTED_H": 3.0, "WORKDIR": "/opt/standin",
        "PER_BOOT_STOP": L.PER_BOOT_STOP.replace("j5-stop", "standin-stop"),
        "PROJECT_TAG": "flight-recorder-standin", "MODEL_FILES": L.MODEL_FILES + [_big], "run_spec": run_spec,
        "print_plan": print_plan, "bake": bake, "bound_problems": bound_problems, "pins_facts": pins_facts,
        "say": lambda msg="": _say(_words(msg))}.items():
    if not hasattr(L, _k):
        raise ImportError("the shared launcher has no setting " + _k)
    setattr(L, _k, _v)

if __name__ == "__main__":
    sys.exit(L.main(sys.argv[1:]))
