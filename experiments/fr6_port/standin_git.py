import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# THIS IS NOT GIT. The AWS machine has no git and no history, and the frozen analyze_fr6.py asks git for two files as
# committed at HEAD. fr6a_task.py puts a program named "git" that runs this file first on PATH. It answers one form:
#
#   git -C <repository> cat-file blob HEAD:<path>     the bundled file's bytes with CRLF read as LF, and only when
#                                                     their SHA-256 is the one fr6a_head_record.json holds for it
#
# Anything else exits 128, as git does on a fatal error. Real git made the record on the build machine, and the
# launcher compared it with real git again before the launch. Every request goes to a log, and a refused one fails the
# task.
#
#     python -I -B standin_git.py <settings.json> <git's arguments>     settings: {"record", "root", "log"}
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402


def answer(args, conf):
    """(bytes to print, why refused): exactly one of them is None."""
    if len(args) != 5 or args[0] != "-C" or args[2:4] != ["cat-file", "blob"] or not args[4].startswith("HEAD:"):
        return None, "not a request this stand-in answers"
    if os.path.realpath(args[1]) != os.path.realpath(conf["root"]):
        return None, "not this repository"
    path = args[4][len("HEAD:"):]
    with open(conf["record"], encoding="ascii") as f:
        want = json.load(f)["committed"].get(path)
    if want is None:
        return None, "the record holds no such file"
    with open(os.path.join(conf["root"], *path.split("/")), "rb") as f:
        b = f.read().replace(b"\r\n", b"\n")
    return (b, None) if hashlib.sha256(b).hexdigest() == want else (None, "the file is not the committed one")


def main(argv):
    with open(argv[0], encoding="utf-8") as f:
        conf = json.load(f)
    try:
        out, why = answer(argv[1:], conf)
    except (OSError, ValueError, KeyError) as e:
        out, why = None, "the record or the file is unreadable (%s)" % type(e).__name__
    with open(conf["log"], "a", encoding="ascii", newline="\n") as f:       # without the folder, a local path
        f.write(json.dumps({"asked": argv[3:] if argv[1:2] == ["-C"] else argv[1:], "refused": why}) + "\n")
    if why:
        print("fatal: git stand-in: " + why, file=sys.stderr)
        return 128
    sys.stdout.buffer.write(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
