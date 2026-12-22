import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""C28's gate 5: c28_check.py, written from the pre-spec alone, against the scorer on made-up studies, to 1e-12."""
import collections  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import c28_check as second  # noqa: E402
import c28_common as K  # noqa: E402
import c28_score as R  # noqa: E402

STUDIES, DRAWS = 240, 400


def made_up(rng):
    """One study with its share of awkward cases: ties, coarse grids, gaps, undated collapses, tiny tasks."""
    kind = rng.integers(0, 8)
    gain, base, grid = rng.choice([0, 0.8, 2.0, 5.0]), rng.choice([0, 0, 1.0]), rng.choice([0, 0.1, 1.0])
    shift = rng.choice([10, 4, 0], p=[0.7, 0.2, 0.1])
    gaps, lost = (0.35, 0.10) if kind == 1 else (0.02, 0.0), (0.2 if kind == 2 else 0.01)
    if kind == 6:                       # length ranks as well as FR, and the frozen base score misses it
        gain, base, grid, shift = 5.0, 4.0, 0, 10
    absent = rng.choice(K.CHANNELS) if kind == 3 else None
    runs = []
    for t in K.TASKS:
        for s in range(int(rng.integers(6, 30)) if kind == 4 else int(rng.integers(22, 50))):
            q = rng.standard_normal()
            e = int(max(5, round(math.exp(3.1 - 0.7 * q)) + shift))
            event = None if rng.random() < 0.08 else e
            rows = {}
            for c in K.CHANNELS:
                x = rng.standard_normal(12) * 0.5 + rng.standard_normal() + (gain * q if c == "grad_norm" else 0) + (
                    base * q if c == "kl" else 0)
                if kind == 7:                   # all of FR's order comes from events by step 20
                    x = rng.standard_normal(12) * 0.1 + (3.0 * (event is not None and e <= 20) if c == "grad_norm" else 0)
                x = np.round(x / grid) * grid if grid else x
                x[rng.random(12) < gaps[0]] = np.nan
                if c == absent or rng.random() < gaps[1]:
                    x[:] = np.nan
                rows[c] = x
            tail = rng.choice([0.12, 0.119999, 0.5]) if rng.random() > lost else 0.02
            runs.append({"tag": "hacking/%s/s%d" % (t, 1300 + s), "task": t, "seed": 1300 + s, "event": event,
                         "tail": float(tail), "rows": rows, "awe": 0.0})
    w = {n: {c: float(rng.normal()) * 0.3 for c in cs} for n, cs in K.SCORES.items()}
    w["FR"]["grad_norm"], w["base"]["kl"] = 1.0, 0.0 if kind == 6 else float(rng.choice([0.0, 1.0]))
    if kind >= 6:
        w["FR"] = {c: float(c == "grad_norm") for c in w["FR"]}
    return runs, {"weights": w}


def test_both_scripts_agree_on_every_study(monkeypatch):
    monkeypatch.setattr(K, "P_DRAWS", DRAWS)
    rng, seen, gap = np.random.default_rng(55), collections.Counter(), 0.0
    for i in range(STUDIES):
        runs, frozen = made_up(rng)
        other = second.decide(R.check_input(runs, frozen, DRAWS))
        both, n, absent = R.sort_out(runs, frozen)
        E = R.table(both, K.event_time)
        assert other["n"] == n["counted"] and other["n_later"] == n["later"], i
        assert (other["n_undated"], other["n_missing"]) == (n["undated"], n["missing"]), i
        if absent or K.not_read(E, n["missing"], n["at risk"], n["undated"], n["hacking"]):
            assert other["reading"] == K.NOT_READ, i
            seen[K.NOT_READ] += 1
            continue
        S = {t: np.array([[r["S"]["FR"], r["S"]["base"]] + r["raw"] for r in both if r["task"] == t]) for t in K.TASKS}
        d = K.decide(S, E)
        d["p"] = K.p_value({t: S[t][:, 0] for t in S}, E, draws=DRAWS)
        gap = max(gap, R.same_numbers(d, other))
        seen[d["reading"]] += 1
        seen.update("failed: " + f for f in d["failed"])
    print(dict(seen), "largest gap %.1e" % gap)
    assert all(seen[r] >= 5 for r in (K.USEFUL, K.NO_GAIN, K.OPEN, K.NOT_READ)) and gap <= 1e-12
    assert seen["failed: lead"] and seen["failed: base channel"]


def test_the_comparison_notices_a_small_change():
    rng = np.random.default_rng(56)
    while True:
        runs, frozen = made_up(rng)
        a = second.decide(R.check_input(runs, frozen, 50))
        if a["reading"] == K.USEFUL:
            break
    mine = dict(a, raw=[a["raw"][c] for c in K.SCORES["base"]])
    assert R.same_numbers(mine, a) == 0.0
    for k, v in (("C_FR", a["C_FR"] + 1e-9), ("p", a["p"] + 1e-6), ("reading", K.OPEN), ("raw_ok", not a["raw_ok"])):
        try:
            R.same_numbers(dict(mine, **{k: v}), a)
        except SystemExit as e:
            assert k in str(e)
        else:
            raise AssertionError(k)
