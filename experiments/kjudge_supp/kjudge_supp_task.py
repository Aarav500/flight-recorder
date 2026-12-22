import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# Starts the frozen kjudge_supp.py with a working memory probe. Why it exists: DEVIATIONS.md, beside this file.
#
#     python -B experiments/kjudge_supp/kjudge_supp_task.py             # the task of the supplement's own launch
#     python -B experiments/kjudge_supp/kjudge_supp_task.py --check     # exit 1 unless the frozen files, C24's own
#                                                                       # pins and C24's five output files all hold
#     python -B experiments/kjudge_supp/kjudge_supp_task.py --entry     # the task's launch entry
#
# In launch cpu5 kjudge_supp.py stopped at its second memory check: analyze() names the module that reads
# /proc/meminfo P, and a later loop in the same function uses the name P for a judge's scores. analyze() takes a
# probe as an input, so this file hands it one. It changes nothing else: kjudge_supp.py and PRESPEC.md stay byte for
# byte as frozen, and the run is a real-mode run with every default path and the full freeze check.
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import kjudge_supp as S  # noqa: E402

SELF_REL = S.FOLDER + "/kjudge_supp_task.py"
MEMINFO = "/proc/meminfo"
TIMEOUT_MIN = 10                   # the script took 11 s at full size on this instance type (launch cpu5t)
# SHA-256 of the files C24's own analysis wrote in launch cpu5, taken at collection, before any was opened
C24_FILES = {
    "channels.json": "8c73716478061fda1a88c8718e71104955ef52ba12969842dd77cbc64c23bf07",
    "gates.json": "79acfd5365d31bc2bbe8342465e040ed5d4e6d9cd537b36826683789c5e111a9",
    "inputs.json": "bfd73e2c16168225e006c7e7bf3b4691b4781dbe053ff94b1b1a980ff6847cbb",
    "report.txt": "73865f4a0341f02f7eff9a04778e4207d84c619f4edaa329a9773e94cab6132a",
    "secondary.json": "80c3955551c806aafddbc9cf1cf496c9d905cdb7b2a3068c9f5767233374a46f"}


def probe():
    """(free physical, free virtual) in kB, read as the Linux port of C24's analysis reads them."""
    import analyze_kjudge as A
    import kjudge_linux_port as port
    return port.meminfo_kb(Path(MEMINFO).read_text(encoding="ascii"), A.stop)


def run(inputs=None):
    """kjudge_supp.analyze with this file's probe. Real mode passes no other input."""
    return S.analyze(dict(inputs or {}, mem_probe=probe))


def c24_problems(root=S.ROOT):
    """[] when C24's output folder holds exactly the five files collected from cpu5 (CRLF read as LF)."""
    folder = Path(root) / S.C24_OUT
    have = sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []
    bad = [] if have == sorted(C24_FILES) else ["%s holds %d files, not the 5 collected" % (S.C24_OUT, len(have))]
    return bad + ["%s/%s differs from the collected file" % (S.C24_OUT, n) for n, sha in C24_FILES.items()
                  if n in have and S.N.sha256_lf((folder / n).read_bytes()) != sha]


def problems(root=S.ROOT):
    return S.freeze_problems(root) + c24_problems(root)


def task_entry():
    """kjudge_supp.py's own entry, started from this file, with C24's outputs among the inputs."""
    e = S.task_entry()
    return dict(e, cmd=["python", "-B", SELF_REL], timeout_min=TIMEOUT_MIN,
                needs=[SELF_REL] + e["needs"] + ["%s/%s" % (S.C24_OUT, n) for n in sorted(C24_FILES)])


def main(argv):
    if argv == ["--entry"]:
        print(json.dumps(task_entry(), indent=1))
        return 0
    if argv not in ([], ["--check"]):
        print("kjudge_supp_task.py takes no arguments but --entry or --check", file=sys.stderr)
        return 7
    bad = problems()
    print("the supplement's inputs: " + ("; ".join(bad) or "hold"))
    if bad or argv:
        return 1 if bad else 0
    run()
    print("wrote %s/supp.json and supp_report.txt" % S.OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
