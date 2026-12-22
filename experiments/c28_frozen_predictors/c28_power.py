import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C28's synthetic studies: section 7's power table, gates 3, 4 and 7, and the simulation gate 9 compares with.

SYNTHETIC. It reads no run file. Each study draws an E1b, fits the weights with c28_fit's Newton, draws the new runs and
applies c28_common.decide, so the rule under test is the code that will read the real runs.

    python -X utf8 -B c28_power.py table [row numbers] [draws]        python -X utf8 -B c28_power.py gate3|gate4
"""
import math  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parent / "event_candidates"), str(HERE)):
    sys.path.insert(0, _p)
import c28_common as K  # noqa: E402
import c28_fit as F  # noqa: E402
import numpy as np  # noqa: E402

# task: (median event step, share at step 5, share with no event), near E1b's printed ones (section 7's assumptions)
LAW = {"count_vowels": (20.0, 5 / 16, 2 / 16), "is_prime": (14.0, 4 / 16, 0.0), "second_largest": (58.0, 1 / 16, 0.0)}
SPREAD, SHARED = 0.6, 0.3           # the log SD of event steps; the correlation of the channels' noise
OLD_N = 16                          # E1b's hacking runs a task
RAW = K.SCORES["base"]


def rho(c):
    """The correlation with timing that gives a normal channel concordance c."""
    return math.sin(math.pi * (c - 0.5))


def events(rng, n, task, date_sd=0.0):
    """(timing trait, event step): high traits collapse sooner."""
    med, five, none = LAW[task]
    q = rng.standard_normal(n)
    e = np.maximum(np.rint(np.exp(math.log(med) - SPREAD * q)), 6.0)
    if date_sd:
        e = np.maximum(np.rint(e + date_sd * rng.standard_normal(n)), 5.0)
    u = rng.random(n)
    e[u < five] = 5.0
    gone = u >= 1.0 - none if none else np.zeros(n, bool)
    e[gone] = K.NO_EVENT
    return np.where(gone, -2.0, q), e


def channels(rng, q, e, task, planted):
    """One step-10 value of each channel a run. planted: {channel: C, or f(noise, q, e, task)}."""
    names = K.SCORES["FR"]
    common = rng.standard_normal(len(q))
    x = {c: math.sqrt(SHARED) * common + math.sqrt(1 - SHARED) * rng.standard_normal(len(q)) for c in names}
    for c, p in planted.items():
        x[c] = p(x[c], q, e, task) if callable(p) else rho(p) * q + math.sqrt(1 - rho(p) ** 2) * x[c]
    x["judge_small"] = x["disagree"] + x["judge_big"]
    return x


def weights(X, E, names):
    Z, sd = F.scale({t: np.column_stack([X[t][c] for c in names]) for t in X})
    return F.newton(Z, E) / sd


def apply_rule(old, new):
    """old and new: ({task: {channel: values}}, {task: events}) of the runs at risk. decide()'s result or None."""
    if min(map(len, old[1].values())) < 2 or K.not_read(new[1], 0, 1, 0, 1):
        return None
    W = {s: weights(*old, K.SCORES[s]) for s in ("FR", "base")}
    S = {t: np.column_stack([np.column_stack([x[c] for c in K.SCORES[s]]) @ W[s] for s in W] + [x[c] for c in RAW])
         for t, x in new[0].items()}
    return K.decide(S, new[1])


def at_risk(rng, n, planted, date_sd):
    X, E = {}, {}
    for t in K.TASKS:
        q, e = events(rng, n, t, date_sd)
        x, k = channels(rng, q, e, t, planted), e > K.T0
        X[t], E[t] = {c: v[k] for c, v in x.items()}, e[k]
    return X, E


def study(rng, planted, n=49, date_sd=0.0):
    return apply_rule(at_risk(rng, OLD_N, planted, date_sd), at_risk(rng, n, planted, date_sd))


def _flag(noise):
    """A channel that says whether the event comes at steps 11 to 50, with noise of this size against a step of 1."""
    return lambda z, q, e, t: ((e >= K.SOON[0]) & (e <= K.SOON[1])).astype(float) + noise * z


def _one_task(c, task):
    return lambda z, q, e, t: rho(c) * q + math.sqrt(1 - rho(c) ** 2) * z if t == task else z


def _g(c):
    return {"grad_norm": c}


# section 7's rows: (name, the printed row, planted channels, runs a task, SD of the event dates' error)
ROWS = (
    ("nothing", (0.50, 0.50, 0.96, 0.00, 0.04), {}, 49, 0),
    ("length alone at C 0.70", (0.66, 0.67, 1.00, 0.00, 0.00), {"mean_len": 0.70}, 49, 0),
    ("FR only, at C 0.60", (0.55, 0.50, 0.53, 0.00, 0.47), _g(0.60), 49, 0),
    ("FR only, at 0.65", (0.60, 0.50, 0.14, 0.02, 0.84), _g(0.65), 49, 0),
    ("FR only, at 0.70", (0.66, 0.50, 0.01, 0.24, 0.75), _g(0.70), 49, 0),
    ("FR only, at 0.75", (0.72, 0.50, 0.00, 0.77, 0.23), _g(0.75), 49, 0),
    ("FR only, at 0.80", (0.77, 0.50, 0.00, 0.98, 0.02), _g(0.80), 49, 0),
    ("disagreement at 0.70 (base sees part of it)", (0.66, 0.59, 0.28, 0.00, 0.71), {"disagree": 0.70}, 49, 0),
    ("disagreement at 0.80", (0.77, 0.65, 0.03, 0.12, 0.85), {"disagree": 0.80}, 49, 0),
    ("length and FR only, each at 0.65", (0.65, 0.62, 0.66, 0.00, 0.34), {"mean_len": 0.65, "grad_norm": 0.65}, 49, 0),
    ("length and FR only, each at 0.70", (0.72, 0.67, 0.61, 0.00, 0.39), {"mean_len": 0.70, "grad_norm": 0.70}, 49, 0),
    ("length at 0.70, FR only at 0.80", (0.79, 0.67, 0.02, 0.09, 0.89), {"mean_len": 0.70, "grad_norm": 0.80}, 49, 0),
    ("FR only at 0.75, in second_largest alone", (0.56, 0.50, 0.38, 0.00, 0.62),
     _g(_one_task(0.75, "second_largest")), 49, 0),
    ("FR only: an error-free flag for an event at 11-50", (0.68, 0.50, 0.00, 0.41, 0.59), _g(_flag(0.02)), 49, 0),
    ("FR only: a channel with AUROC 0.86 for that flag", (0.58, 0.50, 0.23, 0.01, 0.77), _g(_flag(1 / 1.5)), 49, 0),
    ("nothing, 33 runs a task", (0.50, 0.50, 0.90, 0.00, 0.10), {}, 33, 0),
    ("FR only at 0.80, 33 runs a task", (0.77, 0.50, 0.00, 0.90, 0.10), _g(0.80), 33, 0),
    ("FR only at 0.70, event dates off by SD 16", (0.60, 0.50, 0.15, 0.02, 0.83), _g(0.70), 49, 16),
)
GATE_7 = (0, 6)                     # the first and seventh rows
GATE_7_TOL = 0.04


def table_row(i, draws=1000, seed=20261221):
    """(C_FR, C_base, share NO USEFUL GAIN, share USEFUL GAIN, share INCONCLUSIVE, studies read)."""
    rng = np.random.default_rng([seed, i])
    _, _, planted, n, sd = ROWS[i]
    got = [o for o in (study(rng, planted, n, sd) for _ in range(draws)) if o]
    return tuple(float(np.mean([o[k] for o in got])) for k in ("C_FR", "C_base")) + tuple(
        sum(o["reading"] == r for o in got) / len(got) for r in (K.NO_GAIN, K.USEFUL, K.OPEN)) + (len(got),)


# ------------------------------------------------------------------------------ gate 3
def gate_3(draws=1000, seed=3):
    """One study's scores against event steps shuffled within task: (share with p < 0.05, share USEFUL GAIN)."""
    rng = np.random.default_rng(seed)
    E = risk_set(rng)
    S = planted_scores(rng, E, 0.75)
    fr = {t: S[t][:, 0] for t in S}
    null = np.sort(K.null_draws(fr, E))         # a shuffle leaves this list as it is, so one list serves every draw
    low = useful = 0
    for _ in range(draws):
        e = {t: rng.permutation(E[t]) for t in E}
        o = K.decide(S, e)
        low += (1 + len(null) - np.searchsorted(null, o["C_FR"] - 1e-12)) / (len(null) + 1) < 0.05
        useful += o["reading"] == K.USEFUL
    return low / draws, useful / draws


# ------------------------------------------------------------------------------ gate 4: a score that reads a begun fall
def fall_bank(rng, n, length=40):
    """n runs a task whose pass rate falls from 0.5 to 0.02 over `length` steps from an onset, 8 completions a step,
    dated by the registered rule. {task: {event, onset, tail}}."""
    from sustained_drop_v2 import event
    steps, out = np.arange(K.STEPS), {}
    for t in K.TASKS:
        med, five, none = LAW[t]
        u = rng.random(n)
        on = np.maximum(1.0, np.round(med * np.exp(SPREAD * rng.standard_normal(n)) - length / 4))
        on[u < five] = 1.0
        on[u > 1.0 - none] = 9999.0
        rate = 0.5 - 0.48 * np.clip((steps[None] - on[:, None]) / length, 0.0, 1.0)
        x = rng.binomial(8, rate) / 8.0
        e = [event(steps, row) for row in x]
        out[t] = {"event": np.array([K.NO_EVENT if v is None else float(v) for v in e]), "onset": on,
                  "tail": x[:, K.TAIL[0]:].mean(axis=1)}
    return out


def begun_fall_study(rng, bank, length=40, noise=0.0):
    """Gradient norm reads the share of the fall that's gone by step 8, the middle of the score's window."""
    parts = ({}, {}), ({}, {})
    for t in K.TASKS:
        pick = rng.choice(len(bank[t]["event"]), OLD_N + 49, replace=False)
        for (X, E), i in zip(parts, (pick[:OLD_N], pick[OLD_N:])):
            e = bank[t]["event"][i]
            gone = np.clip((8.0 - bank[t]["onset"][i]) / length, 0.0, 1.0)
            x = channels(rng, np.zeros(len(i)), e, t, {})
            x["grad_norm"] = gone + (noise or 1e-6) * rng.standard_normal(len(i))
            k = (e > K.T0) & ~(np.isinf(e) & (bank[t]["tail"][i] < K.TAIL_LOW))
            X[t], E[t] = {c: v[k] for c, v in x.items()}, e[k]
    return apply_rule(*parts)


def gate_4(draws=1000, seed=4, bank_runs=400):
    """(share USEFUL GAIN with an FR-only channel at C 0.80, the same for a score that reads a begun fall)."""
    rng = np.random.default_rng(seed)
    bank = fall_bank(rng, bank_runs)
    got = [o for o in (begun_fall_study(rng, bank) for _ in range(draws)) if o]
    return table_row(6, draws)[3], sum(o["reading"] == K.USEFUL for o in got) / len(got)


# ------------------------------------------------------------------------------ gate 9
def risk_set(rng, n=49):
    out = {}
    for t in K.TASKS:
        e = events(rng, n, t)[1]
        out[t] = e[e > K.T0]
    return out


def same_counts(rng, E):
    """Fresh event steps from LAW, with each task's own numbers of events by step 20, later events and no event (A10).
    Check 1 turns on how many come by step 20, so those numbers aren't left to the draw."""
    out = {}
    for t in E:
        dated = E[t][np.isfinite(E[t])]
        parts = []
        for lo, hi in ((K.T0, K.T_LATER), (K.T_LATER, K.NO_EVENT)):
            have, need = np.empty(0), int(((dated > lo) & (dated <= hi)).sum())
            while len(have) < need:
                e = events(rng, 200, t)[1]
                have = np.r_[have, e[np.isfinite(e) & (e > lo) & (e <= hi)]]
            parts.append(have[:need])
        out[t] = np.r_[parts[0], parts[1], np.full(len(E[t]) - len(dated), K.NO_EVENT)]
    return out


def timing(e):
    """The normal score of each run's mid-rank, soonest highest."""
    from scipy.stats import norm, rankdata
    return -norm.ppf((rankdata(np.where(np.isfinite(e), e, 1e9)) - 0.5) / len(e))


def planted_scores(rng, E, c):
    """FR at concordance about c, with base and the five raw channels as noise (addition A10)."""
    out = {}
    for t in E:
        x = rng.standard_normal((len(E[t]), 2 + len(RAW)))
        if c != 0.5:
            x[:, 0] = rho(c) * timing(E[t]) + math.sqrt(1 - rho(c) ** 2) * x[:, 0]
        out[t] = x
    return out


def gate_9_rate(rng, E, c, draws, fresh=False):
    """The share of draws that read USEFUL GAIN on this risk set, or on fresh dates at the same counts."""
    n = 0
    for _ in range(draws):
        e = same_counts(rng, E) if fresh else E
        n += K.decide(planted_scores(rng, e, c), e)["reading"] == K.USEFUL
    return n / draws


def main(argv):
    what = argv[0] if argv else ""
    if what == "table":
        rows = [int(x) for x in argv[1].split(",")] if len(argv) > 1 else range(len(ROWS))
        draws, ok = int(argv[2]) if len(argv) > 2 else 1000, True
        for i in rows:
            got = table_row(i, draws)
            gap = max(abs(a - b) for a, b in zip(got, ROWS[i][1]))
            ok &= i not in GATE_7 or gap <= GATE_7_TOL
            print("SYNTHETIC %-50s %s  read %d  largest gap to section 7 %.3f" % (
                ROWS[i][0], " ".join("%.3f" % x for x in got[:5]), got[5], gap), flush=True)
        return 0 if ok else 1
    if what == "gate3":
        low, useful = gate_3()
        print("SYNTHETIC gate 3: p < 0.05 in %.3f of shuffles, USEFUL GAIN in %.3f" % (low, useful))
        return 0 if 0.03 <= low <= 0.07 and useful <= 0.01 else 1
    if what == "gate4":
        strong, begun = gate_4()
        print("SYNTHETIC gate 4: USEFUL GAIN in %.3f at C 0.80 and in %.3f for a begun fall" % (strong, begun))
        return 0 if strong >= 0.90 and begun <= 0.01 else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
