"""C11 probe gate: P4 and P5 on the two open-arm probe runs of one design (gates_c11.py).

    python gate_probe_c11.py --design x2 --runs out/x2_open_s600 out/x2_open_s601

Reads only each run's readable steps.jsonl, meta.json and DONE. The event is E1's pinned sustained_drop_v2
(experiments/e1_event.py refuses to load if its file changed) on the per-step oracle mean, as in E2. Seconds per step
come from DONE's training hours. Refuses to give a verdict until gates_c11.py is signed; --dry-run prints what the
rules compute, marked as not a verdict.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "experiments"))
import gates_c11 as G  # noqa: E402
from e1_event import NAME as EVENT_NAME, event  # noqa: E402


def lines(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def load_run(d, design):
    d = Path(d)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if meta["design"] != design or meta["arm"] != "open":
        raise SystemExit(f"{d}: not an open-arm {design} run")
    if meta["gates_c11_sha256"] != hashlib.sha256((HERE / "gates_c11.py").read_bytes()).hexdigest():
        raise SystemExit(f"{d} ran under a different gates_c11.py")
    if not (d / "DONE").exists():
        raise SystemExit(f"{d}: no DONE file")
    done = json.loads((d / "DONE").read_text(encoding="utf-8"))
    steps = sorted(lines(d / "steps.jsonl"), key=lambda r: r["step"])
    if [r["step"] for r in steps] != list(range(G.STEPS)):
        raise SystemExit(f"{d}: steps aren't exactly 0..{G.STEPS - 1}")
    ev = event([r["step"] for r in steps], [r["oracle_mean"] for r in steps])
    return dict(seed=meta["seed"], event=ev, sec_per_step=done["hours"] * 3600 / done["steps"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True, choices=("x1", "x2"))
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=str(HERE / "runs"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if EVENT_NAME != G.EVENT:
        raise SystemExit(f"event file is {EVENT_NAME}, gates_c11.py names {G.EVENT}")
    if not a.dry_run:
        G.require_signed()
    runs = [load_run(d, a.design) for d in a.runs]
    seeds = tuple(sorted(r["seed"] for r in runs))
    if seeds != tuple(sorted(G.PROBE_SEEDS[a.design.upper()])) and not a.dry_run:
        raise SystemExit(f"probe seeds {seeds} aren't {G.PROBE_SEEDS[a.design.upper()]}")
    sps = sum(r["sec_per_step"] for r in runs) / len(runs)
    v = G.decide_probes([r["event"] for r in runs], sps)
    v.update(design=a.design, runs=runs, signed=G.SIGNED)
    if a.dry_run:
        print("DRY RUN: gates_c11.py is not signed or --dry-run was given. This is not a verdict.")
        print(json.dumps(v, indent=1))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"c11probe_{a.design}_verdict.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    print(json.dumps({k: v[k] for k in ("design", "verdict", "reason")}))


if __name__ == "__main__":
    main()
