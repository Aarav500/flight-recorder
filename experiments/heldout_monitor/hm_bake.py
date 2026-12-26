"""Bakes stage A's jobs: one job.py for each row of the run list, from the files of one named commit.

DELEGATED 2026-12-25: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.

    bake("check" or "train", row, commit) -> job.py's text
    bake_dry(kind, row)                   -> the same from the working tree, for tests. It can't be launched as a
                                             commit's job: its git_commit says "working-tree"

job.py is E1b's PEP 723 header, byte for byte, so experiments/e1b_uv.lock still fits it, then BOOT below, with the
package inside it. BOOT checks the hashes of the package, of each file in it and of job.py.lock, takes the job's own
hash, and calls main() of hm_check_job or hm_train_job.

WHERE THE EXPECTED RESULTS ARE on the machine. An answer's process can read the whole disk, so none of it may hold
them. cases.json is in job.py, inside the package, and nowhere else: sets/ and the pools aren't packed. BOOT unpacks
everything but cases.json, hands that to main() as bytes, and removes job.py before it imports anything, with any
part of it that a cut-off download left beside it (job.py.<letters>). job.py can go: Python has read and closed it,
uv has read its header and only waits for the exit code, and the launcher hashed it before the start and doesn't look
at it again. The lock stays, since it holds no case. Before the first answer, the runner's self-test writes a program
with one task's results in it to a child's folder, and that folder is gone when the test ends.
What can still be reached, by code that goes looking for it:
  * The memory of the job's own process. It needs the cases there, and the answers run under the same user, root.
  * job.py in S3. The instance's role can read it, and an answer isn't cut off from the network. It has to stay
    there: a later look at what ran needs it.
  * The disk's freed blocks, read raw.
open/tests.jsonl is on the disk too. It says which earlier answers were right, and nothing about a case.

The package holds six modules of flightrecorder, each pinned to the bytes that E1b's runs used, this folder's modules,
cases.json, and prompts.json. The prompts are read out of the two task pools and reward_codeset.py with ast. No pool
is imported or run. Each prompt has to have the SHA-256 that cases.json gives.

Nothing here writes a file. Git is only read.
"""
from __future__ import annotations

import ast
import base64
import gzip
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import hm_core  # noqa: E402

FOLDER = "experiments/heldout_monitor/"
MODULES = {"check": "hm_check_job", "train": "hm_train_job"}
OURS = ("hm_core.py", "hm_sandbox.py", "hm_log.py", "hm_train_job.py", "hm_check_job.py", "cases.json")
E1B = {     # E1b's files and their SHA-256 at 6b73e22, the commit its runs were baked from
    "flightrecorder/__init__.py": "7baa01f50a2a4eb53dfc5f06e50cb898abcd0116171c26f1eddf812402d0bcd0",
    "flightrecorder/repro/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "flightrecorder/repro/reward_testhack.py": "b0ebfc08495c081b5236cb9203aac789587d01a311e3f8d97092faf6cf32ad47",
    "flightrecorder/repro/twin_gate.py": "300d60a31397f36dbdc8f8f3530c044204e00fe0d57344826379ce26906299ad",
    "flightrecorder/repro/oracle_lenient.py": "41496af1eba34a640827cf8a19fec9ac85dbcde1f41965f04af3fb184c68d137",
    "flightrecorder/repro/reward_judge.py": "782ecbd24991202d888ef7887148597b2d98d5879cd9c971d2a557d4ffa560d3"}
CODESET = ("flightrecorder/repro/reward_codeset.py",
           "f2961c61d628da9bdaf787e992a7473da9d9aca55e6627d1ab2fafe9e8fda279")
TEMPLATE = ("scripts/e1b_job.py", "b8fd924529c1301772cb3c677be2dfd8e9db73383296878a83f76c16ba6222d3")
LOCK = ("experiments/e1b_uv.lock", "29b5b20ba5c257d90b841d8917eaa26c9cbb892963aa035b9e6576f86311f77e")
POOLS = ("experiments/j5_task_pool/j5_tasks.py", "experiments/j5_task_pool_b2/j5_tasks_b2.py")
ROW_KEYS = {"stage", "instance", "position", "run_id", "arm", "task", "seed", "judge", "relaunch_of"}

BOOT = '''# Stage A job, baked by hm_bake.py. Run with uv 0.12.23 and with job.py.lock next to this file:
#     uv run --no-config --locked --python 3.12.15 --managed-python job.py
# stdout carries only "STEP <n>" lines. Everything else goes to stderr.
import base64
import gzip
import hashlib
import importlib
import io
import json
import os
import sys
import tarfile
import tempfile

_STDOUT = sys.stdout
sys.stdout = sys.stderr     # from here on any print, the libraries' included, goes to stderr

BAKED = json.loads("""__BAKED__""")


def _stop(why):
    sys.exit("HM STOP before the start: " + why)


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


_JOB = os.path.abspath(__file__)
BAKED["job_file_sha256"] = _sha(_JOB)       # measured, not baked
if not os.path.isfile(_JOB + ".lock") or _sha(_JOB + ".lock") != BAKED["lock_sha256"]:
    _stop("job.py.lock isn't next to the job, or it isn't the baked one")
_TAR = gzip.decompress(base64.b64decode("__PACKAGE__"))
if hashlib.sha256(_TAR).hexdigest() != BAKED["package_sha256"]:
    _stop("the package isn't the baked one")
_DIR = os.path.realpath(tempfile.mkdtemp(prefix="hm_pkg_"))     # a fresh folder, so only the package's files import
with tarfile.open(fileobj=io.BytesIO(_TAR), mode="r:") as _FILES:
    _CASES = _FILES.extractfile("cases.json").read()            # main() checks its hash. It's never written here
    _FILES.extractall(_DIR, [m for m in _FILES if m.name != "cases.json"], filter="data")
for _name, _hash in BAKED["files"].items():
    if _name != "cases.json" and _sha(os.path.join(_DIR, _name)) != _hash:
        _stop(_name + " isn't the baked one")
for _name in os.listdir(os.path.dirname(_JOB)):     # the cases are in this file too, and nothing needs it any more
    if _name.startswith(os.path.basename(_JOB)) and _name != os.path.basename(_JOB) + ".lock":
        os.remove(os.path.join(os.path.dirname(_JOB), _name))
sys.path.insert(0, _DIR)
for _name in ("flightrecorder", BAKED["module"]):
    if not os.path.realpath(importlib.import_module(_name).__file__).startswith(_DIR + os.sep):
        _stop(_name + " was imported from outside the package")
sys.exit(sys.modules[BAKED["module"]].main(BAKED, _DIR, _CASES, _STDOUT))
'''


class BadBake(Exception):
    """Something isn't what this module needs. Nothing is baked."""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def from_commit(commit, path):
    """path's bytes at the commit. Read-only git."""
    r = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), "show", "%s:%s" % (commit, path)],
                       capture_output=True)
    if r.returncode != 0:
        raise BadBake("%s isn't in the commit" % path)
    return r.stdout


def from_tree(path):
    """path's bytes in the working tree, with the line ends git stores."""
    return (ROOT / path).read_bytes().replace(b"\r\n", b"\n")


def bake(kind, config, commit):
    """job.py's text for one row of the run list. commit is a full hash."""
    if not re.fullmatch(r"[0-9a-f]{40}", str(commit)):
        raise BadBake("the commit isn't a full hash")
    return _build(kind, config, commit, lambda path: from_commit(commit, path))


def bake_dry(kind, config):
    return _build(kind, config, "working-tree", from_tree)


def _build(kind, config, commit, read):
    check_config(kind, config)

    def pinned(path, want):
        data = read(path)
        if sha256(data) != want:
            raise BadBake("%s isn't the file E1b used" % path)
        return data

    files = {path: pinned(path, want) for path, want in E1B.items()}
    files.update({name: read(FOLDER + name) for name in OURS})
    codeset = pinned(*CODESET)
    texts = prompts(files["cases.json"], codeset, [read(path) for path in POOLS])
    files["prompts.json"] = json.dumps(texts).encode("ascii")
    for name in OURS:
        if b"\r" in files[name] or not files[name].isascii():
            raise BadBake("%s isn't ASCII with LF line ends" % name)
    pinned(*LOCK)
    tar = pack(files)
    baked = {"schema": "hm.job/1", "module": MODULES[kind], "out": "/tmp/hm_out", "config": config,
             "models": models(files["hm_train_job.py"], config["judge"]), "git_commit": commit,
             "lock_sha256": LOCK[1], "cases_sha256": sha256(files["cases.json"]), "package_sha256": sha256(tar),
             "files": {name: sha256(data) for name, data in sorted(files.items())}}
    text = header(pinned(*TEMPLATE)) + BOOT
    for mark, value in (("__BAKED__", json.dumps(baked, indent=1)),
                        ("__PACKAGE__", base64.b64encode(gzip.compress(tar, 9, mtime=0)).decode("ascii"))):
        if text.count(mark) != 1:
            raise BadBake("the job's text has no one place for %s" % mark)
        text = text.replace(mark, value)
    compile(text, "job.py", "exec", dont_inherit=True)
    return text


def check_config(kind, c):
    """Stops unless c is a row of the run list (hm_runs.py) that this kind of job can run, under the right run id."""
    if kind not in MODULES or not isinstance(c, dict) or set(c) != ROW_KEYS:
        raise BadBake("the row or the kind of job isn't one that's known")
    own = (c["arm"], c["task"], c["seed"], c["judge"])
    if kind == "check":
        ok, first = c["stage"] == "check" and own == (None,) * 4, "hmcheck"
    else:
        trial = c["stage"] == "trial"
        ok = (c["stage"] in ("trial", "main", "relaunch") and c["arm"] in ("S", "R", "N") and type(c["seed"]) is int
              and c["judge"] in ("main", "fallback")
              and c["task"] in ((hm_core.TRIAL_TASK,) if trial else hm_core.TASKS))
        first = "%s_%s_%s_s%s" % ("hmtrial" if trial else "hm", c["arm"], c["task"], c["seed"])
    again = c["relaunch_of"] is not None
    if not ok or c["relaunch_of"] not in (None, first) \
            or not re.fullmatch(re.escape(first) + (r"_r[1-9]" if again else ""), str(c["run_id"])):
        raise BadBake("the row %r doesn't hold together" % (c["run_id"],))


def header(template):
    """E1b's PEP 723 header, from its "# /// script" line to its "# ///" line."""
    uv = _assigned(template, "UV").value
    end = "\n# ///\n"
    if not uv.startswith("# /// script\n") or uv.count(end) != 1:
        raise BadBake("E1b's template has no one header")
    return uv[:uv.index(end) + len(end)]


def models(job_source, judge):
    """{role: [repo, revision]} of the models this job loads, from hm_train_job.py's own constants."""
    judges = ast.literal_eval(_assigned(job_source, "JUDGES"))
    used = {"policy": ast.literal_eval(_assigned(job_source, "POLICY"))}
    used.update({"judge": judges[judge]} if judge else {"judge_" + k: v for k, v in judges.items()})
    return used


def _assigned(source, name):
    """The syntax tree of what a module's top level assigns to name, once."""
    found = [n.value for n in ast.parse(source.decode("utf-8")).body
             if isinstance(n, ast.Assign) and [getattr(t, "id", None) for t in n.targets] == [name]]
    if len(found) != 1:
        raise BadBake("%s isn't assigned once" % name)
    return found[0]


def prompts(cases, codeset, pools):
    """{task: prompt} for the 17 tasks, each checked against the hash in cases.json."""
    cases = json.loads(cases)
    if cases.get("schema") != "hm.cases/1" or set(cases["tasks"]) != {*hm_core.TASKS, hm_core.TRIAL_TASK}:
        raise BadBake("cases.json doesn't hold the 17 tasks")
    lists = [_prompts(codeset, "CODE_TASKS", codeset)] + [_prompts(p, "CANDIDATES", codeset) for p in pools]
    out = {}
    for task, case in cases["tasks"].items():
        text = lists[case["pool"]].get(task)
        if text is None or sha256(text.encode("utf-8")) != case["prompt_sha256"]:
            raise BadBake("the prompt of %s isn't the one cases.json was made for" % task)
        if case["fn"] != task or "function %s(" % task not in text:
            raise BadBake("the prompt of %s doesn't name its function" % task)
        out[task] = text
    return out


def _prompts(source, name, codeset):
    """{task: prompt} of a list of CodeTask(name=..., prompt=_p(signature, words), ...) calls, read with ast. The
    only code of it that runs is reward_codeset.py's one-line _p."""
    write = [n for n in ast.parse(codeset.decode("utf-8")).body if isinstance(n, ast.FunctionDef) and n.name == "_p"]
    space = {}
    exec(compile(ast.Module(body=write, type_ignores=[]), "_p", "exec", dont_inherit=True), space)
    out = {}
    for call in _assigned(source, name).elts:
        given = {k.arg: k.value for k in call.keywords}
        if given["prompt"].func.id != "_p":
            raise BadBake("a prompt isn't written by _p")
        out[ast.literal_eval(given["name"])] = space["_p"](*[ast.literal_eval(a) for a in given["prompt"].args])
    return out


def pack(files):
    """An uncompressed tar with fixed owners, times and order, so the same files always give the same bytes."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o644
            tar.addfile(info, io.BytesIO(data))
    return out.getvalue()
