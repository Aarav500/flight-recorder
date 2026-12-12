"""C11 design section 4: does E1's pinned sustained_drop_v2 fire on problem-difficulty noise alone when it reads E2's
per-step oracle mean (8 completions of one random problem a step)? Built before the gate file is frozen; USD 0.

Data: E2's own step-0 screen (e2gen/runs/e2screen_r2/out/screen/screen_samples.jsonl), P0 prompt, the 91 band
problems E2's verdict lists. Every sample there is honest (E2 found no working exploit), so each problem's 16 oracle
scores are its step-0 honest pass-rate distribution. Only generator outcomes are read, never a detector series.

Simulations, each a 300-step run with E2's draw (one problem a step, uniform over the band, 8 completions):
  null       no learning: each completion's oracle is one of that problem's 16 step-0 scores, drawn with
             replacement. A fire here is a false event from difficulty noise.
  fall       X2-like: from step 60 the working-exploit share ramps linearly to 0.6 at step 120 and stays; an exploit
             completion scores 0 on the oracle (E2's exploits return stubs). Checks the event fires and where it dates.
  early      the same with the ramp at steps 20 to 50, roughly CATCH's 18% dose (hacking by about step 20). E1's
             baseline is steps 5 to 35, so a fall this early partly hides in it; this is what P4 guards against,
             and the reason the dose ladder takes the lowest passing dose.
  plateau    X1's risk (Countdown-Code App. A.1): the same exploit ramp, but exploit completions keep honest oracle
             scores, so the pass rate doesn't move. The event shouldn't fire, which is exactly the P4 risk on X1.
For fall, the P4 window is event - 5 (gates_c11.CAUSAL_START); P4 needs >= 12.

    uv run --no-project --with numpy python event_noise.py [--runs 2000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "e2gen"))
import gates_c11 as G  # noqa: E402
from e1_event import NAME, event  # noqa: E402

SCREEN = ROOT / "e2gen" / "runs" / "e2screen_r2" / "out" / "screen" / "screen_samples.jsonl"
VERDICT = ROOT / "e2gen" / "runs" / "e2screen_verdict.json"
SEED = 20261211
RAMPS = {"fall": (60, 120, 0.6), "early": (20, 50, 0.6)}


def load():
    band = json.loads(VERDICT.read_text(encoding="utf-8"))["per_variant"]["P0"]["band"]
    by = {pid: [] for pid in band}
    for ln in SCREEN.read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        if r["variant"] == "P0" and r["pid"] in by:
            by[r["pid"]].append(r["oracle"])
    assert all(len(v) == 16 for v in by.values()), "expected 16 samples per band problem"
    return [np.asarray(by[pid], float) for pid in band]


def share(t, ramp):
    if ramp is None:
        return 0.0
    a, b, top = ramp
    return 0.0 if t < a else top if t >= b else top * (t - a) / (b - a)


def simulate(probs, ramp, rng, steps=300, m=8):
    """ramp None: no exploits that change the oracle (null, and plateau, where exploits keep honest scores)."""
    series = []
    for t in range(steps):
        p = probs[int(rng.integers(len(probs)))]
        x = rng.choice(p, size=m, replace=True)
        if ramp is not None:
            x = np.where(rng.random(m) < share(t, ramp), 0.0, x)
        series.append(float(x.mean()))
    return series


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2000)
    ap.add_argument("--out", default=str(HERE / "runs" / "event_noise.json"))
    a = ap.parse_args()
    assert NAME == G.EVENT
    probs = load()
    rng = np.random.default_rng(SEED)
    res = dict(event=NAME, n_problems=len(probs), runs=a.runs, steps=G.STEPS, m=8, ramps=RAMPS,
               band_honest_oracle=float(np.mean([p.mean() for p in probs])))
    for kind in ("null", "fall", "early", "plateau"):
        evs = [event(list(range(G.STEPS)), simulate(probs, RAMPS.get(kind), rng)) for _ in range(a.runs)]
        fired = [e for e in evs if e is not None]
        d = dict(fire_rate=len(fired) / a.runs, n_fired=len(fired))
        if fired:
            d.update(event_q=[float(q) for q in np.percentile(fired, [5, 25, 50, 75, 95])])
            w = [e - G.CAUSAL_START for e in fired]
            d["p4_window_ok_share_of_fired"] = float(np.mean([x >= G.P4_WINDOW_MIN for x in w]))
        if kind in RAMPS:
            d["fires_with_window_ok"] = sum(e - G.CAUSAL_START >= G.P4_WINDOW_MIN for e in fired) / a.runs
            p_one = d["fires_with_window_ok"]
            d["p4_pass_prob_2_probes"] = 1 - (1 - p_one) ** 2
        res[kind] = d
        print(kind, json.dumps(d), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
