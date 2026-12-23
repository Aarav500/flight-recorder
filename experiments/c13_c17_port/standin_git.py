import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# THIS IS NOT GIT. The AWS CPU runner's instance has no git and no history, and the frozen C13 to C17 code asks git
# which commit last touched each PRESPEC file and what it held. phaseb_task.py puts a program named "git" that runs
# this file first on PATH, so that code runs unchanged. It answers exactly these forms, all read-only:
#
#   git -C <repo> log -1 --format=%H -- <path>            the commit, from phaseb_head_record.json
#   git -C <repo> log -1 "--format=%H %cI" -- <path>      the commit and its time, from the same record
#   git [-C <repo>] show <commit>:<path>                  the bundled file's bytes with CRLF read as LF, and only when
#                                                         their SHA-256 is the one the record holds for that blob
#
# Everything else exits 128, as git does on a fatal error. The record was made with real git on the build machine and
# the launcher compared it with real git before the launch (PORT_NOTES.md section 3). Every request is appended to a
# log that phaseb_task.py copies into the task's record; it fails the task if any request was refused.
#
#     python -I -B standin_git.py <settings.json> <git's arguments>     settings: {"record", "root", "log"}
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402

FORMATS = ("--format=%H", "--format=%H %cI")


def answer(args, rec, root, cwd):
    """(bytes to print, why refused): exactly one of them is None."""
    if args[:1] == ["-C"]:
        where, args = args[1] if len(args) > 1 else "", args[2:]
    else:
        where = cwd
    if not where or os.path.realpath(where) != os.path.realpath(root):
        return None, "not this repository"
    if len(args) == 5 and args[:2] == ["log", "-1"] and args[2] in FORMATS and args[3] == "--":
        e = rec["log"].get(args[4])
        if e is None:
            return None, "the record has no log answer for this path"
        return ((e["commit"] if args[2] == FORMATS[0] else e["commit"] + " " + e["committed"]) + "\n").encode(), None
    if len(args) == 2 and args[0] == "show":
        commit, _, path = args[1].partition(":")
        for e in rec["show"]:
            if e["path"] == path and re.fullmatch(r"[0-9a-f]{7,40}", commit) and e["commit"].startswith(commit):
                with open(os.path.join(root, *path.split("/")), "rb") as f:
                    b = f.read().replace(b"\r\n", b"\n")
                if hashlib.sha256(b).hexdigest() != e["sha256"]:
                    return None, "the bundled file is not the blob the record names"
                return b, None
        return None, "the record holds no such blob"
    return None, "not a request this stand-in answers"


def main(argv, cwd=None):
    with open(argv[0], encoding="utf-8") as f:
        conf = json.load(f)
    args = argv[1:]
    try:
        with open(conf["record"], encoding="ascii") as f:
            out, why = answer(args, json.load(f), conf["root"], cwd or os.getcwd())
    except (OSError, ValueError, KeyError, TypeError) as e:
        out, why = None, "the record or the bundled file is unreadable (%s)" % type(e).__name__
    asked = args[2:] if args[:1] == ["-C"] else args                     # the folder is left out: it's a local path
    with open(conf["log"], "a", encoding="ascii", newline="\n") as f:
        f.write(json.dumps({"program": "git", "asked": asked, "refused": why,
                            "sha256": None if out is None else hashlib.sha256(out).hexdigest()}) + "\n")
    if why:
        print("fatal: git stand-in (experiments/c13_c17_port/standin_git.py): %s" % why, file=sys.stderr)
        return 128
    sys.stdout.buffer.write(out)
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
