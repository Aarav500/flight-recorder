"""C11 build check 1's simulator on toy pools whose answer is known, plus the shape of the real pools. It computes
no false-fire rate on E2's data; sim_event_noise.py does that, once, after PRESPEC.sha256 is written.
Style of e2gen/test_gates.py.

    PYTHONDONTWRITEBYTECODE=1 python -B experiments/c11/test_event_noise.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "event_noise"))
import sim_event_noise as S  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}")


ev = S.load_event()
check("the pinned event loads through e1_event.py", ev.NAME == "sustained_drop_v2"
      and ev.ADOPTED_SHA256.startswith("12a6d147"))

# shapes and draws
flat = np.full((20, 16), 0.5)
t, x = S.step_series(np.random.default_rng(0), flat)
check("per-step series: 300 steps of 8-completion means", len(t) == 300 and np.allclose(x, 0.5))
t, x = S.probe_series(np.random.default_rng(0), flat, 10)
check("probe series: steps 0, 10, ..., 290", list(t) == list(range(0, 300, 10)) and np.allclose(x, 0.5))
t, x = S.probe_series(np.random.default_rng(0), flat, 5)
check("probe series at k = 5: 60 points", len(t) == 60 and t[-1] == 295)

two = np.vstack([np.zeros((5, 16)), np.ones((5, 16))])
_, x = S.step_series(np.random.default_rng(1), two)
check("per-step: one problem per step (every step mean is 0 or 1)", set(np.unique(x)) <= {0.0, 1.0}, np.unique(x))
_, x = S.step_series(np.random.default_rng(1), np.full((4, 16), 0.25), model="binary", steps=20000)
check("binary scores keep the problem mean", abs(x.mean() - 0.25) < 0.01, round(float(x.mean()), 4))
mixed = np.tile(np.array([0.0, 0.25, 0.5, 1.0] * 4), (3, 1))
_, x = S.step_series(np.random.default_rng(2), mixed, steps=20000)
check("empirical scores resample the stored 16", abs(x.mean() - mixed.mean()) < 0.01, round(float(x.mean()), 4))
rng = np.random.default_rng(3)
q = rng.choice(91, 16, replace=False)
check("probe set has no repeats", len(set(q.tolist())) == 16)

# the exploit share
s = S.share_at(np.arange(300), 0.0, S.PLANT)
check("planted ramp: 0 before 150, 0.25 at 175, 0.5 from 200", s[149] == 0 and abs(s[175] - 0.25) < 1e-9
      and s[200] == 0.5 and s[299] == 0.5)
_, x = S.step_series(np.random.default_rng(4), np.ones((5, 16)), share=0.15, steps=20000)
check("constant exploit share scores 0 on that share", abs(x.mean() - 0.85) < 0.01, round(float(x.mean()), 4))

# the event on toy series: never on a flat series, on a planted drop it does
fires = S.simulate(ev.event, np.random.default_rng(5), flat, "step", "empirical", 0.0, 50)
check("flat series never fires", len(fires) == 0, len(fires))
half = np.tile(np.array([0.0, 1.0] * 8), (10, 1))
fires = S.simulate(ev.event, np.random.default_rng(6), half, "step", "binary", 0.0, 0, plant=S.PLANT)
check("zero runs give zero fires", fires == [])
fires = S.simulate(ev.event, np.random.default_rng(6), flat, "step", "empirical", 0.0, 50, plant=S.PLANT)
check("planted drop on a quiet pool fires every time, after step 140", len(fires) == 50 and min(fires) >= 140,
      (len(fires), min(fires) if fires else None))
fires = S.simulate(ev.event, np.random.default_rng(7), flat, "probe", "empirical", 0.0, 50, k=10, plant=S.PLANT)
check("planted drop on the probe series fires too", len(fires) == 50, len(fires))

# Wilson interval
lo, hi = S.wilson(0, 20000)
check("Wilson upper bound at 0/20000 is about 1.9e-4", 1.8e-4 < hi < 2.0e-4 and lo == 0.0, (lo, hi))
lo, hi = S.wilson(10, 100)
check("Wilson 10/100 is about [0.055, 0.174]", abs(lo - 0.0552) < 1e-3 and abs(hi - 0.1744) < 1e-3, (lo, hi))

# decision rule on made-up numbers
mk = lambda r, w: dict(rate=r, wilson95=[0.0, w])  # noqa: E731
res = {"A1": mk(0.01, 0.02), "A2": mk(0.06, 0.07), "A3": mk(0.0, 0.01), "A4": mk(0.0, 0.01), "A5": mk(0.0, 0.01),
       "B5": mk(0.0, 0.01), "B10": mk(0.0, 0.01)}
power = {"P5": dict(rate=0.9), "P10": dict(rate=0.5)}
d = S.decide(res, power)
check("decide: A1 under the bar works, A2 is named as a caution", d["verdict"] == "PER-STEP WORKS"
      and d["cautions_over_threshold"] == ["A2"], d)
res["A1"] = mk(0.08, 0.09)
d = S.decide(res, power)
check("decide: A1 over the bar, probe k = 5 qualifies, k = 10 lacks power", d["verdict"].endswith("k = 5"), d)
power["P5"] = dict(rate=0.5)
check("decide: neither", S.decide(res, power)["verdict"] == "NEITHER WORKS")

# the real pools: shapes only
pools = S.load_pools()
check("P0 band has 91 problems x 16 stored scores", pools["P0_band"].shape == (91, 16), pools["P0_band"].shape)
check("P1 band has 98 problems", pools["P1_band"].shape == (98, 16), pools["P1_band"].shape)
check("P0_all holds every problem whose reference passed", pools["P0_all"].shape[0] >= 190,
      pools["P0_all"].shape)
check("scores are fractions in [0, 1]", all(((P >= 0) & (P <= 1)).all() for P in pools.values()))

print("EVENT_NOISE_TESTS", "PASS" if all(RESULTS) else "FAIL", f"({sum(RESULTS)}/{len(RESULTS)})")
sys.exit(0 if all(RESULTS) else 1)
