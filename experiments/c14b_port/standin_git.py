import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# THIS IS NOT GIT. The AWS machine has no git and no history, and the frozen run.py asks git whether its frozen files
# are committed and unchanged. c14b_task.py puts a program named "git" that runs this file first on PATH. It answers
# the three requests run.py makes, and nothing else:
#
#   git -C <run.py's folder> rev-parse --show-toplevel             the repository's folder
#   git -C <repository> ls-tree -r --name-only HEAD -- <paths>     those of the paths that the record holds
#   git -C <repository> diff --quiet HEAD -- <paths>               exit 0 when each path's file here has the LF
#                                                                  SHA-256 the record holds for it, otherwise 1
#
# The record is c14b_head_record.json. Anything else exits 128, as git does on a fatal error. Real git made the record
# on the build machine, and the launcher compared it with real git again before the launch. Every request goes to a
# log, and a refused one fails the task.
#
#     python -I -B standin_git.py <settings.json> <git's arguments>     settings: {"record", "root", "folder", "log"}
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

LIST, DIFF = ["ls-tree", "-r", "--name-only", "HEAD", "--"], ["diff", "--quiet", "HEAD", "--"]


def same(root, path, want):
    try:
        with open(os.path.join(root, *path.split("/")), "rb") as f:
            return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest() == want
    except OSError:
        return False


def answer(args, conf):
    """(what to print, exit code, why refused)."""
    if len(args) < 3 or args[0] != "-C":
        return "", 128, "not a request this stand-in answers"
    where, ask, root = os.path.realpath(args[1]), args[2:], os.path.realpath(conf["root"])
    if ask == ["rev-parse", "--show-toplevel"] and where == os.path.realpath(conf["folder"]):
        return root.replace(os.sep, "/") + "\n", 0, None
    if where != root:
        return "", 128, "not this repository"
    with open(conf["record"], encoding="ascii") as f:
        held = json.load(f)["committed"]
    if ask[:5] == LIST and ask[5:]:
        return "".join(p + "\n" for p in sorted(set(ask[5:])) if p in held), 0, None
    if ask[:4] == DIFF and ask[4:]:
        if not set(ask[4:]) <= set(held):
            return "", 128, "the record holds no such file"
        return "", 0 if all(same(root, p, held[p]) for p in ask[4:]) else 1, None
    return "", 128, "not a request this stand-in answers"


def main(argv):
    with open(argv[0], encoding="utf-8") as f:
        conf = json.load(f)
    try:
        out, rc, why = answer(argv[1:], conf)
    except (OSError, ValueError, KeyError) as e:
        out, rc, why = "", 128, "the record is unreadable (%s)" % type(e).__name__
    with open(conf["log"], "a", encoding="ascii", newline="\n") as f:       # without the folder, a local path
        f.write(json.dumps({"asked": argv[3:] if argv[1:2] == ["-C"] else argv[1:], "exit": rc,
                            "refused": why}) + "\n")
    if why:
        print("fatal: git stand-in: " + why, file=sys.stderr)
    sys.stdout.write(out)
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
