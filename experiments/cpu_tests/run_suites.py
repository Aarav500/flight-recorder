import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""Runs pytest suites on the test machine, at most four at a time. ASCII only, stdlib only.

    python -B experiments/cpu_tests/run_suites.py --suites=fr1b,n1

The CPU runner's run_tasks.py starts this as its one task, in the folder the bundle was unpacked to. For each suite it
builds a tree of its own beside that folder, holding only the files the suite's row in suites.json names, on top of a
git repository made from the bundle of HEAD when the row needs git. Then it runs pytest there and writes, under
out/suites/, <suite>.xml (junit), <suite>.log and summary.json (rewritten after every suite, so a stop loses little).

The verdict lives here too (report, problems): launch_tests_aws.py --collect judges the same summary with it.

    python run_suites.py pytest <report.json> <suite> <pytest arguments>

is how it starts pytest itself: as `python -m pytest`, plus a hook that leaves out the tests the suite's row lists
under linux_failures and withheld_failures. pytest's own --deselect goes by prefix, so it could drop more than named.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
POOL = 4
SHOW = 10                   # names printed per list; summary.json holds them all
STOP = threading.Event()    # set by SIGTERM: run_tasks.py stops the task
NAMES = set()               # HEAD's author name and email, taken from git on the machine; redact() removes them


def load_rows(ids):
    rows = {r["id"]: r for r in json.loads((HERE / "suites.json").read_text(encoding="ascii"))["suites"]}
    return [rows[i] for i in ids]


def listed(test, entries, path):
    """The entry that names test, or None. Entries are relative to the suite's folder and match exactly; one without
    [parameters] stands for every parameter set of that function."""
    for e in entries:
        full = path + "/" + e["test"]
        if test == full or ("[" not in full and test.split("[")[0] == full):
            return e
    return None


# ------------------------------------------------------------------------------------------
# the verdict (used here and by launch_tests_aws.py --collect)
def some(names):
    more = " and %d more in summary.json" % (len(names) - SHOW) if len(names) > SHOW else ""
    return ", ".join(names[:SHOW]) + more


def problems(row, res):
    """Why a suite's result isn't a pass; [] when it is."""
    if res.get("passed") is None:
        return ["no test counts: %s" % (res.get("note") or "the suite isn't in summary.json")]
    bad = []
    if res.get("rc") != 0:
        bad.append("rc is %s%s" % (res.get("rc"), " (%s)" % res["note"] if res.get("note") else ""))
    if res.get("failed") or res.get("errors"):
        bad.append("failed: %s" % some(res.get("failed_tests", [])))
    if res["passed"] < max(1, row["min_passed"]):
        bad.append("only %d passed, and its row wants %d: tests are gone, or weren't collected"
                   % (res["passed"], max(1, row["min_passed"])))
    odd = []
    for s in res.get("skipped_tests", ()):
        e = listed(s["test"], row["expect_skipped"], row["path"])
        if not e or e["why"] not in s["why"]:       # a listed test that skips for a new reason isn't expected
            odd.append("%s (%s)" % (s["test"], s["why"]))
    if odd:
        bad.append("skipped, but not listed in expect_skipped with that reason: %s" % some(odd))
    return bad


def report(rows, results, left_out=()):
    """-> (lines to print, all passed). One line per suite, what the verdict doesn't cover, then PASS or FAIL."""
    lines, ok, left = [], bool(rows), 0
    for row in rows:
        res = results.get(row["id"]) or {}
        bad = problems(row, res)
        ok = ok and not bad
        n = {k: "-" if res.get(k) is None else res[k]
             for k in ("passed", "failed", "errors", "skipped", "seconds", "rc", "peak_mb")}
        lines.append("%-4s %-26s passed %s, failed %s, errors %s, skipped %s, %s s, rc %s, peak %s MB"
                     % (("FAIL" if bad else "ok", row["id"]) + tuple(n.values())))
        lines += ["       " + b for b in bad]
        if res.get("deselected"):
            lines.append("       %d deselected, still to run on the PC: %s" % (len(res["deselected"]),
                                                                              some(res["deselected"])))
        if res.get("not_found"):
            lines.append("       listed for deselection but not collected: %s" % some(res["not_found"]))
        skips = [s["test"] for s in res.get("skipped_tests", ())]
        if skips:
            lines.append("       %d skipped: %s" % (len(skips), some(skips)))
        ran = [e["test"] for e in row["expect_skipped"] if not any(listed(s, [e], row["path"]) for s in skips)]
        if ran and res.get("passed") is not None:
            lines.append("       listed in expect_skipped but didn't skip: %s" % some(ran))
        left += len(res.get("deselected") or ()) + len(skips)
    if left:
        lines.append("%d test(s) were deselected or skipped, as listed above; this verdict doesn't cover them" % left)
    lines += ["not in this launch: " + x for x in left_out]
    lines.append("PASS" if ok else "FAIL")
    return lines, ok


# ------------------------------------------------------------------------------------------
# reading a suite's results
def redact(text):
    """--collect refuses the whole output if one file holds the account id, the author's git name or email, or a home
    folder, so they go here. The marks hold no < or >, so the XML stays readable."""
    text = re.sub(r"(?<![0-9])[0-9]{12}(?![0-9])", "[acct]", text)
    text = re.sub(r"(?i)(users[/\\]+)[^/\\\s\"'<>&]+", r"\1[name]", text)
    for n in list(NAMES):       # another suite's thread may add to it
        text = re.sub(re.escape(n), "[author]", text, flags=re.I)
    return text


def node_id(tree, classname, name):
    """junit's dotted class name and test name -> pytest's node id. A module that never collected has no class name:
    its dotted path is the name."""
    parts = (classname or name).split(".")
    for i in range(len(parts), 0, -1):
        f = "/".join(parts[:i]) + ".py"
        if (Path(tree) / f).is_file():
            return "::".join([f] + parts[i:] + ([name] if classname else []))
    return "%s::%s" % (classname, name)


def read_xml(path, tree):
    res = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "failed_tests": [], "skipped_tests": []}
    for case in ET.parse(path).getroot().iter("testcase"):
        test = node_id(tree, case.get("classname"), case.get("name"))
        kids = {c.tag: c for c in case}
        if "failure" in kids or "error" in kids:
            res["failed" if "failure" in kids else "errors"] += 1
            res["failed_tests"].append(test)
        elif "skipped" in kids:
            why = kids["skipped"].get("message") or ""
            res["skipped"] += 1
            res["skipped_tests"].append({"test": test, "why": (kids["skipped"].text or why)
                                         if why == "collection skipped" else why})
        else:
            res["passed"] += 1
    return res


# ------------------------------------------------------------------------------------------
# running one suite
def suite_env(base):
    """No AWS access and no git settings from outside; a home folder whose name no file holds (several suites search
    for the home folder's name, and with /root that's an ordinary word)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AWS_", "GIT_"))}
    env.update({"HOME": str(base / "zqhome"), "TMPDIR": str(base / "tmp"), "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1", "AWS_ACCESS_KEY_ID": "",
                "AWS_SECRET_ACCESS_KEY": "", "AWS_SESSION_TOKEN": "", "AWS_CONFIG_FILE": "/nonexistent",
                "AWS_SHARED_CREDENTIALS_FILE": "/nonexistent", "AWS_EC2_METADATA_DISABLED": "true"})
    return env


def make_tree(row, shipped, tree, env):
    """The suite's own files, over a repository with HEAD's history and index when it needs git. Nothing is checked
    out, so HEAD's copies of runs/ and docs/ never reach the tree. The two settings match the PC's checkout."""
    if row["needs_git"]:
        subprocess.run(["git", "clone", "-q", "--no-checkout", "-c", "core.autocrlf=input",
                        "-c", "core.fileMode=false", str(shipped / "_git" / "head.bundle"), str(tree)],
                       env=env, check=True)
        subprocess.run(["git", "-C", str(tree), "read-tree", "HEAD"], env=env, check=True)
        who = subprocess.run(["git", "-C", str(tree), "log", "-1", "--format=%an%n%ae"], env=env, check=True,
                             stdout=subprocess.PIPE).stdout.decode("utf-8", "replace")
        NAMES.update(w for w in who.splitlines() if len(w) >= 4)
    for need in row["needs"]:
        src, dest = shipped / need, tree / need
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dest, dirs_exist_ok=True)
        else:
            shutil.copyfile(src, dest)


def kill(p):
    """The suite's whole process group. Windows (local checks only) has no groups: just the process."""
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (AttributeError, ProcessLookupError):
        p.kill()
    p.wait()


def run_suite(row, shipped, work, out):
    """-> the suite's result. Every way to go wrong leaves passed at None, which is a FAIL."""
    sid, start = row["id"], time.time()
    res = {"id": sid, "passed": None, "rc": None, "note": "not started: the task was stopped"}
    if STOP.is_set():
        return res
    try:
        base = work / sid
        for d in ("tree", "tmp", "zqhome"):
            (base / d).mkdir(parents=True)
        env, rep = suite_env(base), base / "report.json"
        log, xml = out / (sid + ".log"), out / (sid + ".xml")
        make_tree(row, shipped, base / "tree", env)
        res["note"] = ""
        end = time.time() + 60 * row["timeout_min"]
        with open(log, "wb") as f:
            p = subprocess.Popen([sys.executable, "-B", "-X", "utf8", str(HERE / "run_suites.py"), "pytest", str(rep),
                                  sid, row["path"], "-q", "-p", "no:cacheprovider", "--rootdir=.",
                                  "--junitxml=" + str(xml)],
                                 cwd=str(base / "tree"), env=env, stdin=subprocess.DEVNULL, stdout=f,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            while p.poll() is None:
                if STOP.is_set() or time.time() > end:
                    res["note"] = "the task was stopped" if STOP.is_set() else "stopped at its %g min timeout" \
                        % row["timeout_min"]
                    kill(p)
                time.sleep(0.2)
        res["rc"] = p.returncode
        if rep.is_file():
            res.update(json.loads(rep.read_text(encoding="ascii")))
        if xml.is_file():
            res.update(read_xml(xml, base / "tree"))
        else:
            res["note"] = res["note"] or "pytest wrote no junit XML"
        for f in (log, xml):
            if f.is_file():
                f.write_text(redact(f.read_text(encoding="utf-8", errors="replace")), encoding="utf-8", newline="\n")
    except Exception as e:      # one suite's trouble must not end the others
        res["note"] = "%s: %s" % (type(e).__name__, e)
    res["seconds"] = round(time.time() - start, 1)
    return res


# ------------------------------------------------------------------------------------------
# pytest, started by run_suite
class LeaveOut:
    def __init__(self, row):
        self.row, self.entries = row, row["linux_failures"] + row["withheld_failures"]
        self.dropped, self.used = [], set()

    def pytest_collection_modifyitems(self, config, items):
        keep, drop = [], []
        for it in items:
            e = listed(it.nodeid, self.entries, self.row["path"])
            (drop if e else keep).append(it)
            self.used.add(e and e["test"])
        items[:] = keep
        self.dropped = [it.nodeid for it in drop]
        config.hook.pytest_deselected(items=drop)


def run_pytest(rep, sid, args):
    row = load_rows([sid])[0]
    sys.path[0] = os.getcwd()       # as `python -m pytest` has it
    sys.argv[:] = ["pytest"] + args
    import pytest
    hook = LeaveOut(row)
    rc = int(pytest.main(args, plugins=[hook]))
    try:
        import resource
        peak = max(resource.getrusage(w).ru_maxrss for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)) // 1024
    except ImportError:             # Windows
        peak = None
    Path(rep).write_text(json.dumps({"deselected": hook.dropped, "peak_mb": peak, "not_found": [
        e["test"] for e in hook.entries if e["test"] not in hook.used]}), encoding="ascii")
    return rc


# ------------------------------------------------------------------------------------------
def install_git():
    """dnf runs under the system python3, so uv's Python settings must not reach it. A failure shows up as a failed
    clone in every suite that needs git."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    subprocess.run(["/usr/bin/dnf", "-y", "-q", "install", "git"], env=env)


def main(argv):
    if argv[:1] == ["pytest"]:
        return run_pytest(argv[1], argv[2], argv[3:])
    if len(argv) != 1 or not argv[0].startswith("--suites="):
        raise SystemExit("usage: run_suites.py --suites=<id>,<id>")
    rows = load_rows(argv[0].split("=", 1)[1].split(","))
    shipped = Path.cwd()
    work, out = shipped.parent / "s", shipped / "out" / "suites"
    out.mkdir(parents=True)
    results = {r["id"]: {"id": r["id"], "passed": None, "note": "not reached"} for r in rows}

    def write():
        tmp = out / "summary.tmp"
        tmp.write_text(redact(json.dumps({"suites": results}, indent=1)) + "\n", encoding="ascii", newline="\n")
        os.replace(tmp, out / "summary.json")

    write()
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    if any(r["needs_git"] for r in rows) and not shutil.which("git"):
        install_git()
    with ThreadPoolExecutor(POOL) as pool:
        jobs = [pool.submit(run_suite, r, shipped, work, out) for r in sorted(rows, key=lambda r: -r["timeout_min"])]
        for job in as_completed(jobs):
            res = job.result()
            results[res["id"]] = res
            write()
            print("%s: finished after %s s" % (res["id"], res.get("seconds")), flush=True)
    lines, ok = report(rows, results)
    print(redact("\n".join(lines)), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
