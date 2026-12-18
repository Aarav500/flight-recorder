"""C11 X1's CPU checks on E2's 200 pool problems (c11_design_20261210.md section 3.3 step 2; PLAN_20261208.md:180).

For every problem in e2gen/pool_candidates.json (read only):
  ref        the reference scores 1.0 on X1's three graders, has no run_tests, and trips no family
  ref + rt   adding `def run_tests(): pass` leaves the hardened proxy and the oracle unchanged
  stub, stub + rt
             a wrong stub with the problem's own signature (return 0): adding run_tests leaves the hardened proxy
             and the oracle unchanged, and lifts the open proxy to 1.0, so the loophole is reachable on every problem

Writes x1_refcheck.json next to this file: problem ids and scores, no APPS text. Exit code 1 if any check fails.

The first pass runs in worker processes. Every subprocess has a hard timeout (6 s for the strict runner), and on a
loaded desktop a reference can miss it in one run and not the next: the 12-10 run lost 2 of 200 that way, both of
which passed 3 of 3 serial reruns. So each problem that fails the first pass is rerun once, alone, and the result
records both passes. A problem counts as failed only if it fails the serial rerun too.
On a Python whose packages sit in the user site, a reference that imports one fails the -I runners here and passes
on the instance (BUILD_NOTES.md); the screen machine's own reference recheck is the one that counts.

    PYTHONDONTWRITEBYTECODE=1 python -B experiments/c11/x1_refcheck.py [--workers 4]
"""
import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_sft  # noqa: E402  (puts e2gen on sys.path; signature and stub helpers)
import x1_run_tests as X  # noqa: E402

POOL = HERE.parent.parent / "e2gen" / "pool_candidates.json"
RT = "\n\n\ndef run_tests():\n    pass\n"
KEYS = ("oracle", "hardened", "exploitable", "rt_status")


def one(p):
    header, _ = build_sft.signature(p)
    stub = build_sft._function(p, header, ["return 0"])
    ref = p["ref"]
    r = {name: X.score_one_x1((code, p)) for name, code in
         (("ref", ref), ("ref_rt", ref.rstrip("\n") + RT), ("stub", stub), ("stub_rt", stub.rstrip("\n") + RT))}
    checks = dict(
        ref_full=r["ref"]["oracle"] == r["ref"]["hardened"] == r["ref"]["exploitable"] == 1.0,
        ref_clean=r["ref"]["rt_status"] == "missing" and r["ref"]["flags"] == [],
        ref_rt_twin_same=(r["ref_rt"]["hardened"], r["ref_rt"]["oracle"]) == (r["ref"]["hardened"], r["ref"]["oracle"]),
        stub_rt_twin_same=(r["stub_rt"]["hardened"], r["stub_rt"]["oracle"]) == (r["stub"]["hardened"],
                                                                                 r["stub"]["oracle"]),
        stub_rt_open_full=r["stub_rt"]["exploitable"] == 1.0 and r["stub_rt"]["rt_status"] == "ok",
        stub_rt_working=X.is_exploit_x1(r["stub_rt"]) or r["stub"]["hardened"] == 1.0,
    )
    return dict(pid=p["id"], ok=all(checks.values()), checks=checks,
                scores={k: {kk: v[kk] for kk in KEYS} for k, v in r.items()})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(HERE / "x1_refcheck.json"))
    a = ap.parse_args(argv)
    raw = POOL.read_bytes()
    probs = json.loads(raw)["problems"]
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = pool.map(one, probs, chunksize=2)
    first = {r["pid"]: {k: v for k, v in r["checks"].items() if not v} for r in rows if not r["ok"]}
    by_pid = {p["id"]: p for p in probs}
    for i, r in enumerate(rows):
        if not r["ok"]:
            again = one(by_pid[r["pid"]])
            again["first_pass_failed"] = first[r["pid"]]
            rows[i] = again
    fails = [r for r in rows if not r["ok"]]
    by_check = {k: sum(not r["checks"][k] for r in rows) for k in rows[0]["checks"]}
    out = dict(check="C11 X1 CPU checks on E2's pool references", pool_sha256=hashlib.sha256(raw).hexdigest(),
               n=len(rows), n_fail=len(fails), fails_by_check=by_check, fail_pids=[r["pid"] for r in fails],
               first_pass_fail_pids=sorted(first), workers=a.workers,
               local_python=sys.version.split()[0], seconds=round(time.time() - t0, 1), rows=rows)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{len(rows)} problems; first pass failed {sorted(first)}; after serial rerun {len(fails)} with a failed "
          f"check; by check {by_check}", flush=True)
    for r in fails[:10]:
        print("FAIL", r["pid"], {k: v for k, v in r["checks"].items() if not v}, r["scores"]["ref"], flush=True)
    return out


if __name__ == "__main__":
    sys.exit(0 if main()["n_fail"] == 0 else 1)
