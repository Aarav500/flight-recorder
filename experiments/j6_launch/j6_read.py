"""Checked reads of J6a's raw run files, for link_check.py, pilot_report.py, drift_check.py and export_j6.py.

RHOB's reader does the reading. This module loads the pinned copy after checking its bytes, checks each raw file
against its folder's MANIFEST.sha256 and against the registry, and keeps the text of every error inside the seal.
Nothing here prints a value of a run, and nothing here changes a raw file.

Standard library only. It starts no process and makes no AWS call.

DELEGATED 2026-12-22: chosen by the assistant on the author's instruction; he has not read the final text and can
veto it. That covers the error handling, the word check on decision rows and what counts as a shared instance.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import struct  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import types  # noqa: E402
import warnings  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import NamedTuple, Optional  # noqa: E402

import j6_registry as R  # noqa: E402

LANE = Path(R.__file__).resolve().parent        # pins.json and pinned/ sit beside the registry
ERRORS = "runs/j6/SEALED/reports/errors.txt"    # how a message names that file
_NOT_YET = re.compile(r"\b(not|tbd|awaiting|pending|none yet)\b", re.I)     # approvals.json's own word check
_LINE = re.compile(r"(\S+): (start|end rc=\S+) (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)")
_AT = {"run": None}                             # the run being read, for quiet_main()


class Refusal(Exception):
    """A stop of this folder's own. Its text is fixed and says nothing about a run's data, so it may be printed."""


class BadFile(Exception):
    """A raw file or a log that isn't what its manifest or the registry says. The text is sealed."""


class Who(NamedTuple):
    """What the registry says about one raw file."""
    source: str                 # e1b, pilot, main or drift
    run_id: str
    arm: str
    task: str
    seed: int
    stage: str                  # the file's own stage field: a rerun's says "main", as E1b's runs do
    attempt: Optional[int]      # None for E1b's runs


# ---- printing, errors and files ---------------------------------------------------------------------------------
def say(text):
    print(text.encode("ascii", "backslashreplace").decode("ascii"), flush=True)


def yes(x):
    """An answer as a word. None is an answer that couldn't be worked out, and it never reads as a yes."""
    return "yes" if x is True else "no"


def note(text):
    """Append to reports/errors.txt. False when there's no sealed folder yet to write it in."""
    if not R.SEALED.is_dir():
        return False
    R.reports_dir().mkdir(exist_ok=True)
    with open(R.reports_dir() / "errors.txt", "a", encoding="utf-8", newline="\n") as f:
        f.write("==== %s  run %s\n%s\n" % (utc(), _AT["run"], text.rstrip()))
    return True


def report(error):
    """Seal an error's text, and print its type and the run it came from."""
    kept = note("".join(traceback.format_exception(error)))
    where = " on %s" % _AT["run"] if _AT["run"] else ""
    say("stopped%s: %s; %s" % (where, type(error).__name__,
                               "the text is in " + ERRORS if kept else "there's no sealed folder for the text"))


def quiet_main(fn, argv=None):
    """Run a script's main(argv). A Refusal prints its own fixed text. Any other error is sealed and only its type
    and the run id are printed, and warnings go to the same file. Returns the exit code."""
    _AT["run"] = None
    with warnings.catch_warnings():
        warnings.showwarning = lambda message, category, *_, **__: note("%s: %s" % (category.__name__, message))
        try:
            return fn(sys.argv[1:] if argv is None else argv) or 0
        except Refusal as e:
            say("REFUSE: %s" % e)
            return 2
        except (Exception, KeyboardInterrupt) as e:
            report(e)
            return 1


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def replace(tmp, path):
    """os.replace with a few tries, for a file or folder that a sync program or a scanner holds for a moment."""
    for wait in (0.2, 0.5, 1, 2, None):
        try:
            return os.replace(tmp, path)
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def write_text(path, text):
    """Write through a temporary name, so a reader sees the old file or the new one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(text.encode("ascii"))
    replace(tmp, path)


def write_json(path, obj):
    write_text(path, json.dumps(obj, indent=1) + "\n")


def read_json(path):
    """A small JSON file of this folder's or the launcher's, or None when it isn't there."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


# ---- the pinned reader ------------------------------------------------------------------------------------------
def pins():
    got = read_json(LANE / "pins.json")
    if got is None:
        raise Refusal("pins.json isn't there")
    return got


_LOADED = {}


def reducer():
    """RHOB's j6_reduce.py as a module, from the pinned copy's bytes once they match pins.json. It isn't put on
    sys.path or in sys.modules, so RHOB's own j6_reduce can be imported beside it."""
    data = (LANE / "pinned" / "j6_reduce.py").read_bytes()
    sha = sha256(data)
    if sha != pins().get("j6_reduce.py"):
        raise Refusal("pinned/j6_reduce.py isn't the file pins.json names")
    if sha not in _LOADED:
        mod = types.ModuleType("j6_reduce_pinned")
        exec(compile(data, "pinned/j6_reduce.py", "exec"), mod.__dict__)
        mod.SHA256 = sha
        _LOADED[sha] = mod
    return _LOADED[sha]


# ---- raw files --------------------------------------------------------------------------------------------------
def who(path):
    """The registry's entry for one raw file's path."""
    path = Path(path)
    for r in R.all_runs():
        for attempt in (1, 2):
            if path == R.result_path(r.stage, r.run_id, attempt):
                own = "main" if r.stage == "drift" else r.stage
                return Who(r.stage, r.run_id, r.arm, r.task, r.seed, own, attempt)
    for arm in ("judge", "judgegate"):
        for task, seed in R.units():
            if path == R.e1b_path(arm, task, seed):
                return Who("e1b", R.e1b_run_id(arm, task, seed), arm, task, seed, "main", None)
    raise Refusal("a path that isn't one of J6a's or E1b's raw files")


def e1b_manifest():
    return R.E1B_MAIN / "MANIFEST.sha256"


def reference(run):
    """The E1b run a J6a run is read against: H on its task and seed for a C run, its original for a rerun."""
    arm = "judge" if run.arm == "constrained" else run.arm
    return R.e1b_path(arm, run.task, run.seed), e1b_manifest()


def manifest_rows(path):
    """{name: sha256} of a MANIFEST.sha256. Lines that start with # are comments."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            sha, name = line.split(None, 1)
            out[name.strip().lstrip("*")] = sha
    return out


def _listed(path, manifest):
    return manifest_rows(manifest).get(Path(path).relative_to(Path(manifest).parent).as_posix())


def _checked(path, manifest, lf_ok):
    """(bytes, the manifest's SHA-256) of a listed file. E1b's manifest may give the hash of the LF bytes, so there
    the bytes may match either way. J6a's manifests give the raw hash only."""
    data, want = Path(path).read_bytes(), _listed(path, manifest)
    if want is None:
        raise BadFile("%s isn't in its manifest" % Path(path).name)
    if sha256(data) != want and not (lf_ok and sha256(data.replace(b"\r\n", b"\n")) == want):
        raise BadFile("%s isn't the file its manifest names" % Path(path).name)
    return data, want


def raw(path, manifest):
    """(run, sha256) of one raw file. The bytes must be the ones its manifest names, and the file must be the run the
    registry puts at that path, whole and not a partial one. sha256 is the manifest's entry."""
    want = who(path)
    _AT["run"] = want.run_id
    data, sha = _checked(path, manifest, lf_ok=want.source == "e1b")
    try:
        run = json.loads(data)
    except ValueError as e:
        raise BadFile("%s doesn't parse: %s" % (Path(path).name, e)) from None
    if not isinstance(run, dict) or "partial" in run:
        raise BadFile("%s isn't a finished run's file" % Path(path).name)
    for k in ("run_id", "arm", "task", "seed", "stage"):
        if run.get(k) != getattr(want, k):
            raise BadFile("%s: its %s isn't the registry's" % (Path(path).name, k))
    return run, sha


def raw_run(run, attempt):
    """raw() of a finished J6a run."""
    return raw(R.result_path(run.stage, run.run_id, attempt), R.manifest_path(run.stage, attempt))


def present_sha(run, attempt):
    """The SHA-256 of a finished run's file as it stands, or BadFile when its manifest names another."""
    _AT["run"] = run.run_id
    return _checked(R.result_path(run.stage, run.run_id, attempt), R.manifest_path(run.stage, attempt), False)[1]


# ---- hours ------------------------------------------------------------------------------------------------------
def boot_hours(log_bytes, run_id):
    """A run's own hours, from its start line to its end line in the instance's log. None when either is missing or
    the log holds two different ones."""
    seen = {"start": set(), "end": set()}
    for line in log_bytes.decode("utf-8", "replace").splitlines():
        m = _LINE.fullmatch(line.strip())
        if m and m.group(1) == run_id:
            seen[m.group(2).split()[0]].add(m.group(3))
    if len(seen["start"]) != 1 or len(seen["end"]) != 1:
        return None
    a, b = (datetime.strptime(seen[k].pop(), "%Y-%m-%dT%H:%M:%SZ") for k in ("start", "end"))
    return (b - a).total_seconds() / 3600 if b >= a else None


def own_hours(run, attempt):
    """boot_hours() of a J6a run, held against the minutes --collect worked out from the same two lines."""
    _AT["run"] = run.run_id
    path = R.boot_log_path(run.stage, run.run_id, attempt)
    hours = None
    if path.is_file():
        manifest = R.manifest_path(run.stage, attempt)
        data = _checked(path, manifest, False)[0] if _listed(path, manifest) else path.read_bytes()
        hours = boot_hours(data, run.run_id)
    status = read_json(R.status_path(run.stage, run.run_id, attempt)) or {}
    if "minutes" in status:
        minutes = status["minutes"]
        if (hours is None) != (minutes is None) or (hours is not None and abs(60 * hours - minutes) > 1):
            raise BadFile("the boot log and the status copy give different minutes")
    return hours


# ---- comparing --------------------------------------------------------------------------------------------------
def same_bits(a, b):
    """Equal values of one type, floats by their 64 bits. Two NaNs are equal. FR's own, not the reducer's."""
    if type(a) is float and type(b) is float:
        return struct.pack("<d", a) == struct.pack("<d", b) or (math.isnan(a) and math.isnan(b))
    if type(a) is list and type(b) is list:
        return len(a) == len(b) and all(map(same_bits, a, b))
    return type(a) is type(b) and a == b


def versions_differ(a, b):
    """The names of the fields in which two runs' `versions` differ, a package as packages.<name>."""
    gone = object()
    out = ["packages." + n for n in sorted({**a["packages"], **b["packages"]})
           if a["packages"].get(n, gone) != b["packages"].get(n, gone)]
    return out + [k for k in sorted({**a, **b}) if k != "packages" and a.get(k, gone) != b.get(k, gone)]


# ---- launch records and decisions -------------------------------------------------------------------------------
def record(run, attempt, recs):
    hit = [r for r in recs if (r.get("stage"), r.get("run_id"), r.get("attempt")) == (run.stage, run.run_id, attempt)]
    return hit[0] if len(hit) == 1 else None


def shares_instance(rerun, recs):
    """Whether a rerun's latest attempt and its host C run's latest attempt ran on one instance."""
    host = R.find("main", rerun.host)
    got = [record(r, R.outcome(r, recs)["attempt"], recs) for r in (rerun, host)]
    return None not in got and got[0].get("instance_id") is not None and \
        got[0].get("instance_id") == got[1].get("instance_id")


def dated(rows):
    """The rows whose words hold a real date and none of approvals.json's words for something still open."""
    def ok(words):
        for d in re.findall(r"\b\d{4}-\d\d-\d\d\b", words):
            try:
                datetime.strptime(d, "%Y-%m-%d")
                return not _NOT_YET.search(words)
            except ValueError:
                pass
        return False
    return [r for r in rows if ok(str(r["words"]))]
