import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
# MADE-UP DATA ONLY. The trial that comes before C19's real command in launch phasec: C19's whole program, as it is,
# on the cache folder's own small fixture, in a temporary folder that is deleted afterwards. It reads no run and no
# real cache, and nothing it prints is a result. C19's tests passed on Windows, but its child process (J1 T2(b)) has
# never passed on Linux, and a fault there would otherwise first show in the real output. Exit 0 when every part ran,
# nothing raised and the child process agreed bit for bit, else 9, and then the wrapper doesn't start the real
# command.
#
#     python -B experiments/cpu_port_c18_c22/phasec_trial.py
import json  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import phasec_needs as PN  # noqa: E402
import phasec_task as PT  # noqa: E402

EXIT_TRIAL = 9                                      # C19 uses 0 and 1, the wrapper 7, 8 and 143


def problems(d):
    """[] when the trial's output is labelled made-up and whole, nothing in it raised, and no target's child process
    disagreed. A check may still FAIL: on a cache this small some do, on any machine."""
    bad = [] if str(d.get("label")).startswith("SYNTHETIC") else ["the trial's output isn't labelled SYNTHETIC"]
    bad += PT.c19_doc_problems(d)
    rows = d.get("targets") or []
    bad += ["%s: a check raised on made-up data" % r.get("name") for r in rows
            if "ERROR" in PT.verdicts(r, "checks") + PT.verdicts(r, "protocol")]
    child = [((r.get("protocol") or {}).get("t2b_process") or {}).get("verdict") for r in rows
             if r.get("group") != "XB11"]
    if "PASS" not in child or any(v not in ("PASS", "NOT APPLICABLE") for v in child):
        bad.append("J1 T2(b)'s child process did not agree on made-up data")
    return bad


def main():
    sys.path.insert(0, str(ROOT / PN.N.CACHE))
    import fixture
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="phasec_trial_", dir=str(ROOT.parent)) as tmp:
        cache, out = Path(tmp) / "cache", Path(tmp) / "out"
        fixture.make_fixture(cache, seed=3, families=["e1b"], small=True)
        r = subprocess.run([sys.executable, "-X", "utf8", "-B", PN.C19 + "/c19_run.py", "--real", "--cache",
                            str(cache), "--out", str(out)], cwd=str(ROOT), stdin=subprocess.DEVNULL)
        bad = ["C19's program exited %d" % r.returncode] if r.returncode else []
        if not bad:
            bad = problems(json.loads((out / "c19_real.json").read_text(encoding="utf-8")))
    for b in bad:
        print("TRIAL: %s" % b)
    print("TRIAL %s after %.0f s (made-up data)" % ("FAIL" if bad else "PASS", time.time() - t0), flush=True)
    return EXIT_TRIAL if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
