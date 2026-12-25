import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Made-up main-stage runs in the registered layout, for the port's tests. The replication's own fixture builder makes
them (tests/repl_fixture.py), without its fixture key, since the registered analysis refuses a file that has it.

    python -B build_runs.py <repository> <commit> <seeds per task> <measured hours> <every n-th run logs 3.12.15>
"""
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

LANE = "experiments/e1b_replication"
REAL = Path(__file__).resolve().parents[3]


def main(root, commit, seeds, hours, every):
    root, n = Path(root), 0
    for p in (REAL / LANE / "tests", root / "experiments", root / LANE):
        sys.path.insert(0, str(p))
    import repl_fixture as F
    job = subprocess.run(["git", "-C", str(root), "cat-file", "blob", "%s:%s/e1b_repl_job.py" % (commit, LANE)],
                         capture_output=True, check=True).stdout
    F.COMMIT, F.TEMPLATE_SHA = commit, hashlib.sha256(job).hexdigest()

    def real_form(d):
        nonlocal n
        d.pop("synthetic_fixture")
        if n % int(every) == 0:
            d["versions"]["python"] = "3.12.15"
        n += 1

    tmp, runs = root.parent / "made_up", root / "runs" / "e1b_repl"
    F.build(tmp, n_per_task=int(seeds), mutate=real_form,
            instance_hours={"i-synthetic00000": {"hours": float(hours), "final": True}})
    runs.mkdir(parents=True, exist_ok=True)
    for name in ("main", "launches.json", "instance_hours.json"):
        os.replace(tmp / "runs" / name, runs / name)
    shutil.rmtree(tmp)
    print(json.dumps({"runs": n}))


if __name__ == "__main__":
    main(*sys.argv[1:])
