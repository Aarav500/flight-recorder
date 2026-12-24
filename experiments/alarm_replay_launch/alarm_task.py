import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__
"""The one task of an alarm replay launch, run on the AWS machine: read the runs, check the numbers, score, check the score.

    python -B experiments/alarm_replay_launch/alarm_task.py replication | j5

Section 8, step 3 of experiments/alarm_replay/PRESPEC.md fixes the four programs and their order. This file only starts them.
It stops at the first one that doesn't end well, and prints the result only after the second program has agreed with it.
The numbers read from the runs stay in out/<dataset>/ here, which git ignores. The result goes to alarm_replay/out/<dataset>/.
"""
import hashlib, json, os, platform, subprocess  # noqa: E401,E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPLAY = "experiments/alarm_replay"
EVENT = "experiments/event_candidates/sustained_drop_v2.py"
LIST_SHA = "900f456a7885693ba54000f8daf6ac76cdc27b4afd7edfab486a6676f60bc399"       # FILES.sha256, stamped 2026-12-24
EVENT_SHA = "12a6d147c918f4d56f1cd17c5d10ad754188c215f0667a64b5f3cdbb58257dd0"      # the registered event's code
DATASETS = ("replication", "j5")


def sha_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def locked_files(root=ROOT):
    """{path: SHA-256} of every file the lock covers, from its own list."""
    text = (Path(root) / REPLAY / "FILES.sha256").read_text(encoding="ascii")
    return {REPLAY + "/" + name: sha for sha, name in (line.split("  ") for line in text.splitlines())}


def locked_problems(root=ROOT):
    """[] when the locked folder's files and the event's code are the ones that were locked."""
    want = {REPLAY + "/FILES.sha256": LIST_SHA, EVENT: EVENT_SHA}
    try:
        if sha_lf(Path(root) / REPLAY / "FILES.sha256") == LIST_SHA:
            want.update(locked_files(root))
        return ["%s isn't the locked file" % p for p, sha in sorted(want.items()) if sha_lf(Path(root) / p) != sha]
    except OSError as e:
        return ["a locked file can't be read (%s)" % type(e).__name__]


def call(program, *args):
    """One of the four programs -> (exit code, what it printed, its errors)."""
    env = dict(os.environ, ALARM_REPLAY_ON_AWS="1", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-B", str(ROOT / REPLAY / program), *map(str, args)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout, r.stderr


def main(argv):
    if len(argv) != 1 or argv[0] not in DATASETS:
        raise SystemExit("usage: alarm_task.py replication|j5")
    if (ROOT / ".git").exists():
        raise SystemExit("REFUSED: this is a checkout. The run files are only read on the AWS machine, from the launch's bundle")
    bad = locked_problems()
    if bad:
        raise SystemExit("REFUSED: " + "; ".join(bad))
    dataset, work, result = argv[0], HERE / "out" / argv[0], ROOT / REPLAY / "out" / argv[0]
    work.mkdir(parents=True, exist_ok=True)
    rec = {"dataset": dataset, "python": platform.python_version(), "system": platform.system(), "exit_codes": {}}
    state, held = None, ""
    for program, args in (("reduce_runs.py", (dataset, work)), ("check_inputs.py", (dataset, work)),
                          ("replay.py", ("score", work / "inputs.json")), ("check_replay.py", (work / "inputs.json", result))):
        rc, said, errors = call(program, *args)
        (work / (program[:-3] + ".txt")).write_text(said + errors, encoding="utf-8", newline="\n")
        rec["exit_codes"][program] = rc
        if program == "replay.py":
            held = said                                     # shown only once the second program has agreed
            print("replay.py: exit %d%s" % (rc, "" if rc else ", its report is held until check_replay.py agrees"), flush=True)
            print(errors[-1500:], end="", flush=True)
        elif program == "check_replay.py" and "\nBOUNDARY: " in said:       # section 5: INCONCLUSIVE, and both results are shown
            print("%s: exit %d\n%s" % (program, rc, said), flush=True)
            state, rc = "INCONCLUSIVE: a number sits at a limit (PRESPEC.md section 5)", 0
        elif program == "check_replay.py" and rc:           # its own result stays in its file too
            print("%s: exit %d\n%s\n%s" % (program, rc, said.split("\n")[0], errors[-1500:]), flush=True)
        else:
            print("%s: exit %d\n%s%s" % (program, rc, said, errors[-1500:]), flush=True)
        if rc:
            state = "stopped at %s" % program
            break
    ended = not rc
    rec["state"] = state or "done"
    rec["files"] = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                    for d in (work, result) if d.is_dir() for p in sorted(d.iterdir()) if p.name != "record.json"}
    (work / "record.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("%s\n%s" % (held, state or "") if ended else
          "NO RESULT: %s. Nothing is reported until the cause is found (PRESPEC.md section 8)" % state, flush=True)
    return 0 if ended else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
