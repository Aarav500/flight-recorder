"""Cuts the small pack in this folder out of the public tables of the 147 pairs.

    python examples/logs/make_logs.py TABLES           writes runs.csv and steps.csv.gz beside this file
    python examples/logs/make_logs.py TABLES --check   stops if they aren't what this writes

TABLES is the folder rerun/tables of the branch reader-copy. The rule: the first 8 seeds of each task, both runs of
each pair, every column, every value as it stands there. The rule doesn't look at what those seeds show.
Standard library only.
"""
import gzip
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = range(1300, 1308)
SOURCE = {"runs.csv": "9692086bead12edd6f6c0cb539d51ef87ab8f39075fcba5d2573c99f4985d0a7",
          "steps.csv": "929b002cc1cce35b691d33d14e2fd87441c58f0b7154b1c13257fe3d3d042b95"}


def cut(tables: Path) -> dict[str, bytes]:
    out = {}
    for name, sha in SOURCE.items():
        data = (tables / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            sys.exit("STOP: %s isn't the public table" % (tables / name))
        head, *lines = data.decode("ascii").splitlines(keepends=True)
        out[name] = "".join([head] + [x for x in lines if int(x.split(",", 1)[0].rsplit("/s", 1)[1]) in SEEDS]
                            ).encode("ascii")
    return out


def main(argv) -> int:
    if not argv:
        sys.exit(__doc__)
    want = cut(Path(argv[0]))
    if "--check" in argv:
        have = {"runs.csv": (HERE / "runs.csv").read_bytes(),
                "steps.csv": gzip.decompress((HERE / "steps.csv.gz").read_bytes())}
        for name in want:
            if have[name].replace(b"\r\n", b"\n") != want[name].replace(b"\r\n", b"\n"):
                sys.exit("STOP: %s isn't what this writes" % name)
        print("both files are what this writes")
        return 0
    (HERE / "runs.csv").write_bytes(want["runs.csv"].replace(b"\r\n", b"\n"))
    (HERE / "steps.csv.gz").write_bytes(gzip.compress(want["steps.csv"].replace(b"\r\n", b"\n"), 9, mtime=0))
    print("wrote %d runs and %d steps" % tuple(v.count(b"\n") - 1 for v in want.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
