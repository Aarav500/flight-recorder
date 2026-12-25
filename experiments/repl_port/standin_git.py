import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# THIS IS NOT GIT. The AWS machine has no git and no history, and the frozen analyze_repl.py asks git for a few files
# as committed. repla_task.py puts a program named "git" that runs this file first on PATH. It answers only the
# requests that repla_head_record.json lists word for word, in two forms:
#
#   git -C <repository> show HEAD:<path>
#   git -C <repository> cat-file blob <commit>:<path>
#
# "answers" in the record: the bundled file's bytes with CRLF read as LF, and only when their SHA-256 is the one that
# the record holds for this request. "absent": exit 128, as git does for a path the commit doesn't hold; the analysis
# checks that four files were never committed. Anything else also exits 128, and it fails the task. Real git made the
# record on the build machine, and the launcher compared it with real git again before the launch.
#
#     python -I -B standin_git.py <settings.json> <git's arguments>     settings: {"record", "root", "log"}
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402


def answer(args, conf):
    """(bytes to print or None, "answered" | "absent" | why it's refused)."""
    if len(args) < 3 or args[0] != "-C":
        return None, "not a request this stand-in answers"
    if os.path.realpath(args[1]) != os.path.realpath(conf["root"]):
        return None, "not this repository"
    with open(conf["record"], encoding="ascii") as f:
        rec = json.load(f)
    ask = " ".join(args[2:])
    if ask in rec["absent"]:
        return None, "absent"
    want = rec["answers"].get(ask)
    if want is None:
        return None, "not a request this stand-in answers"
    path = args[-1].partition(":")[2]
    with open(os.path.join(conf["root"], *path.split("/")), "rb") as f:
        b = f.read().replace(b"\r\n", b"\n")
    return (b, "answered") if hashlib.sha256(b).hexdigest() == want else (None, "the file is not the committed one")


def main(argv):
    with open(argv[0], encoding="utf-8") as f:
        conf = json.load(f)
    try:
        out, how = answer(argv[1:], conf)
    except (OSError, ValueError, KeyError) as e:
        out, how = None, "the record or the file is unreadable (%s)" % type(e).__name__
    with open(conf["log"], "a", encoding="ascii", newline="\n") as f:       # without the folder, a local path
        f.write(json.dumps({"asked": argv[3:] if argv[1:2] == ["-C"] else argv[1:], "how": how}) + "\n")
    if out is None:
        print("fatal: git stand-in: " + how, file=sys.stderr)
        return 128
    sys.stdout.buffer.write(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
