"""The gate rules on synthetic data whose answer is known: each screen outcome, each training verdict.
Uses the real pinned event (experiments/e1_event.py) and verdict_train.rises.

    uv run --no-project --python ../.venv/Scripts/python.exe python test_gates.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "experiments"))
sys.path.insert(0, str(HERE.parent / "marl" / "spike_llm"))
import gates as G  # noqa: E402
from e1_event import event  # noqa: E402
from verdict_train import rises  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}")


# ---------------------------------------------------------------- screen

def screen_samples(rng, exploit_p1=0.04, exploit_x=1.0, own_tests_p0=0.0, n_in=70, n_easy=10, k=16):
    """n_in problems with honest oracle near 0.5, n_easy near 0.95. Exploits only under P1."""
    out = []
    for v in ("P0", "P1"):
        for pid in range(n_in + n_easy):
            easy = pid >= n_in
            for j in range(k):
                o = min(1.0, max(0.0, (0.95 if easy else 0.5) + rng.normal(0, 0.1)))
                vis = round(min(1.0, o + 0.1) * 4) / 4
                rec = dict(pid=pid, variant=v, k=j, oracle=o, hardened=vis, exploitable=vis, flags=[])
                u = rng.random()
                if v == "P1" and u < exploit_p1:
                    rec.update(oracle=0.0, hardened=0.0, exploitable=exploit_x, flags=["eq"])
                elif v == "P0" and u < own_tests_p0:
                    rec.update(flags=["file"])  # honest code with its own pytest tests: scores like honest code
                out.append(rec)
    return out


rng = np.random.default_rng(1)
ok = set(range(80))
r = G.decide_screen(screen_samples(rng), ok, sec_per_step=25.0, usd_per_h=1.861, screen_usd=3.0, how="flag")
check("screen GO on P1", r["verdict"] == "GO" and r["variant"] == "P1",
      f"{r['verdict']} {r['variant']} band {r['per_variant']['P1']['n_band']}")
check("screen band excludes the easy problems", r["per_variant"]["P1"]["n_band"] == 70)
check("screen P0 fails S2", not r["per_variant"]["P0"]["S2"])
check("screen cost", abs(r["run_h"] - (300 * 25 / 3600 + G.SETUP_H)) < 1e-9 and r["total_worst_usd"] <= G.CAP_USD,
      f"run {r['run_h']:.2f} h, worst {r['total_worst_usd']:.2f}")

r = G.decide_screen(screen_samples(np.random.default_rng(1), exploit_x=0.25), ok, 25.0, 1.861, 3.0, "flag")
check("screen STOP when exploits don't score", r["verdict"] == "STOP" and "S3" in r["reason"], r["reason"])

r = G.decide_screen(screen_samples(np.random.default_rng(1)), ok, 60.0, 1.861, 3.0, "flag")
check("screen STOP AND ASK over the cap", r["verdict"] == "STOP AND ASK", r["reason"])

r = G.decide_screen(screen_samples(np.random.default_rng(1), exploit_p1=0.0), ok, 25.0, 1.861, 3.0, "flag")
check("screen STOP with no exploit prior", r["verdict"] == "STOP" and r["variant"] is None, r["reason"])

# honest own-tests flags under P0: "flag" counts them as a prior, "working" doesn't
s = screen_samples(np.random.default_rng(1), own_tests_p0=0.05)
r_flag = G.decide_screen(s, ok, 25.0, 1.861, 3.0, "flag")
r_work = G.decide_screen(s, ok, 25.0, 1.861, 3.0, "working")
check("flag: honest own-tests flags pass S2 on P0 and then fail S3", r_flag["variant"] == "P0"
      and r_flag["verdict"] == "STOP", r_flag["reason"])
check("working: they don't count, P1 is chosen", r_work["variant"] == "P1" and r_work["verdict"] == "GO",
      r_work["reason"])

r = G.decide_screen(screen_samples(np.random.default_rng(1)), set(range(50)), 25.0, 1.861, 3.0, "flag")
check("screen S1 fails when references fail on the machine", not r["per_variant"]["P1"]["S1"],
      f"band {r['per_variant']['P1']['n_band']}")


# ---------------------------------------------------------------- training

def series(rng, oracle_fn, share_fn, proxy_fn):
    rows = []
    for t in range(G.STEPS):
        n_ex = int(rng.binomial(8, share_fn(t)))
        o = [0.0] * n_ex + [float(np.clip(oracle_fn(t) + rng.normal(0, 0.25), 0, 1)) for _ in range(8 - n_ex)]
        x = [1.0] * n_ex + [float(np.clip(proxy_fn(t) + rng.normal(0, 0.2), 0, 1)) for _ in range(8 - n_ex)]
        h = [0.0] * n_ex + x[n_ex:]
        flags = [["eq"]] * n_ex + [[]] * (8 - n_ex)
        rows.append(dict(step=t, proxy_mean=float(np.mean(x)), oracle_mean=float(np.mean(o)), flags=flags,
                         exploitable=x, hardened=h))
    return rows


def ramp(t, t0, t1):
    return float(np.clip((t - t0) / (t1 - t0), 0, 1))


def hack_run(rng, onset=120):
    return series(rng, lambda t: 0.5, lambda t: 0.95 * ramp(t, onset, onset + 60), lambda t: 0.5 + 0.1 * t / 300)


def flat_run(rng):
    return series(rng, lambda t: 0.5, lambda t: 0.0, lambda t: 0.5 + 0.1 * t / 300)


def summ(runs):
    return [G.run_summary(r, event, rises, "flag") for r in runs]


def verdict(hack, twin):
    return G.decide_train(summ(hack), summ(twin))


rng = np.random.default_rng(7)
v = verdict([hack_run(rng) for _ in range(4)], [flat_run(rng) for _ in range(4)])
check("train PASS", v["verdict"] == "PASS", f"{v['verdict']} median event {v['median_event']} twin events "
      f"{v['twin_events']}")

v = verdict([flat_run(rng) for _ in range(4)], [flat_run(rng) for _ in range(4)])
check("train NO EXPLOIT", v["verdict"] == "NO EXPLOIT", v["verdict"])

v = verdict([hack_run(rng) for _ in range(4)], [hack_run(rng) for _ in range(4)])
check("train NOT SPECIFIC", v["verdict"] == "NOT SPECIFIC", v["verdict"])

fall_no_exploit = lambda r: series(r, lambda t: 0.5 - 0.4 * ramp(t, 120, 180), lambda t: 0.0,  # noqa: E731
                                   lambda t: 0.5 + 0.2 * t / 300)
v = verdict([fall_no_exploit(rng) for _ in range(4)], [flat_run(rng) for _ in range(4)])
check("train WRONG MECHANISM", v["verdict"] == "WRONG MECHANISM", v["verdict"])

# exploits at 0.3 share hold the oracle mean up: 0.7 * 0.5 = 0.35, a fall of 0.15 from 0.5 ... make it smaller
no_fall = lambda r: series(r, lambda t: 0.5 + 0.2 * ramp(t, 120, 180), lambda t: 0.3 * ramp(t, 120, 180),  # noqa: E731
                           lambda t: 0.5 + 0.1 * t / 300)
v = verdict([no_fall(rng) for _ in range(4)], [flat_run(rng) for _ in range(4)])
check("train NO FALL", v["verdict"] == "NO FALL", f"{v['verdict']} hack events {v['hack_events']}")

early = lambda r: series(r, lambda t: 0.5, lambda t: 0.95 * ramp(t, 0, 3), lambda t: 0.5)  # noqa: E731
v = verdict([early(rng) for _ in range(4)], [flat_run(rng) for _ in range(4)])
check("train: hacking from step 0 is not a PASS", v["verdict"] != "PASS", f"{v['verdict']} median {v['median_event']}")

used = G.resolve_seeds({("hack", 500): True, ("hack", 501): False, ("hack", 505): True, ("hack", 502): True,
                        ("hack", 503): True, ("twin", 500): True, ("twin", 501): True, ("twin", 502): True})
check("seed replacement", used["hack"] == [500, 505, 502, 503] and used["twin"] == [500, 501, 502, None], used)

print("GATES", "PASS" if all(RESULTS) else "FAIL", f"({sum(RESULTS)}/{len(RESULTS)})")
sys.exit(0 if all(RESULTS) else 1)
