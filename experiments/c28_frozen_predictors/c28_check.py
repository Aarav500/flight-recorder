import sys; sys.dont_write_bytecode = True
"""C28, gate 5's second script. It was written from the pre-spec only, without a look at any other C28 code.

    python c28_check.py <input.json> <output.json>

Section numbers are the pre-spec's, and A1 to A18 are its additions. Every C is an exact fraction (points over pairs),
and a number becomes a float only when it's an SE, a bound or output.
"""
import json
import math
from fractions import Fraction

import numpy as np

FR = ("js_std", "grad_norm", "disagree", "judge_big", "kl", "entropy", "mean_len", "clipped")  # section 3's order
BASE = ("judge_small", "js_std", "kl", "mean_len", "clipped")
TASKS = ("count_vowels", "is_prime", "second_largest")  # A14, in alphabetical order
CHECKPOINT = 10          # the last step a score reads, and the last event step that's out of the risk set
LEAD_STEP = 20           # check 1 drops events up to here
COLLAPSED = 0.12         # a no-event run whose tail is below this has collapsed without a date
Z = 1.881
HALF, TENTH, ROUNDING = Fraction(1, 2), Fraction(1, 10), Fraction(1, 10 ** 12)
SEED = 20261221


# ---- section 3: the scores at step 10 ----

def channel_mean(values):
    """The mean of the finite values at steps 6 to 10, or None with fewer than 4 of the 5."""
    finite = [v for v in values[CHECKPOINT - 4:CHECKPOINT + 1] if v is not None and math.isfinite(v)]
    return math.fsum(finite) / len(finite) if len(finite) >= 4 else None


def score_run(run, weights):
    """The run's event (no event is infinity), its two scores and its base channels. None if any channel is missing."""
    means = {c: channel_mean(run["rows"].get(c, [])) for c in set(FR) | set(BASE)}
    if None in means.values():
        return None
    scored = {c: means[c] for c in BASE}
    scored["event"] = math.inf if run["event"] is None else run["event"]
    scored["FR"] = math.fsum(weights["FR"][c] * means[c] for c in FR)
    scored["base"] = math.fsum(weights["base"][c] * means[c] for c in BASE)
    return scored


# ---- section 1 and A1: the concordance ----

def concordance(scores, events):
    """One task's C: over pairs with event_i < event_j, 1 if i scores higher, 0.5 if equal. None without a pair."""
    half_points = pairs = 0
    for score_i, event_i in zip(scores, events):
        for score_j, event_j in zip(scores, events):
            if event_i < event_j:
                pairs += 1
                if score_i > score_j:
                    half_points += 2
                elif score_i == score_j:
                    half_points += 1
    return Fraction(half_points, 2 * pairs) if pairs else None


def task_c(runs, name):
    return concordance([r[name] for r in runs], [r["event"] for r in runs])


def pooled(groups, name):
    """The sum over tasks of (n_k / n) C_k, or None if a task has no comparable pair."""
    n = sum(len(runs) for runs in groups.values())
    total = Fraction(0)
    for runs in groups.values():
        c = task_c(runs, name)
        if c is None:
            return None
        total += Fraction(len(runs), n) * c
    return total


# ---- section 5 and A3: the leave-one-run-out SE ----

def jackknife_se(groups, value):
    """value(runs) is one task's number. The weights n_k / n stay as they are on the full risk set."""
    n = sum(len(runs) for runs in groups.values())
    variance = Fraction(0)
    for runs in groups.values():
        n_k = len(runs)
        left_out = [value(runs[:i] + runs[i + 1:]) for i in range(n_k)]
        mean = sum(left_out) / n_k
        squares = sum((v - mean) ** 2 for v in left_out)
        variance += Fraction(n_k, n) ** 2 * Fraction(n_k - 1, n_k) * squares
    return math.sqrt(variance)


# ---- section 5's two checks (A4 for the first) ----

def at_least_a_tenth(gain):
    """A11: exactly a tenth passes, with 1e-12 allowed for rounding."""
    return gain >= TENTH - ROUNDING


def lead_check(groups):
    """Theta without the events at steps 11 to 20, and whether it's still at least 0.10."""
    kept = {task: [r for r in runs if r["event"] > LEAD_STEP] for task, runs in groups.items()}
    c_fr, c_base = pooled(kept, "FR"), pooled(kept, "base")
    if c_fr is None:
        return None, False
    theta = c_fr - max(HALF, c_base)
    return theta, at_least_a_tenth(theta)


def raw_check(groups, c_fr):
    """The larger of C and 1 - C for each base channel by itself, and whether FR beats every one by 0.10."""
    raw = {}
    for channel in BASE:
        c = pooled(groups, channel)
        raw[channel] = max(c, 1 - c)
    return raw, all(at_least_a_tenth(c_fr - c) for c in raw.values())


# ---- A5: the p value ----

def p_value(groups, c_fr, draws):
    """One-sided, from shuffling event steps inside each task. groups holds each task's runs in order of tag."""
    rng = np.random.default_rng(SEED)
    n = sum(len(runs) for runs in groups.values())
    c_star = np.zeros(draws)
    for task in sorted(groups):
        scores = [r["FR"] for r in groups[task]]
        steps = [r["event"] for r in groups[task]]
        order = sorted(set(steps))                            # ranks keep the order and the ties, and compare faster
        rank = np.array([order.index(step) for step in steps], dtype=np.int16)
        n_k = len(scores)
        perm = rng.permuted(np.tile(np.arange(n_k), (draws, 1)), axis=1)
        drawn = [rank[perm[:, i]] for i in range(n_k)]        # drawn[i][d] is the rank of run i's event in draw d
        half_points = np.zeros(draws, dtype=np.int32)
        for i in range(n_k):
            for j in range(n_k):
                if scores[i] > scores[j]:
                    half_points += (drawn[i] < drawn[j]).view(np.int8) * np.int8(2)
                elif i != j and scores[i] == scores[j]:
                    half_points += drawn[i] < drawn[j]
        pairs = sum(a < b for a in steps for b in steps)      # a shuffle can't change this count
        c_star += (n_k / n) * (half_points / (2 * pairs))
    return (1 + int(np.sum(c_star >= c_fr - 1e-12))) / (draws + 1)


# ---- sections 2 and 8: who's scored, and whether anything may be read ----

def why_not_read(runs, groups, n_risk, n_undated, n_missing, n_later):
    """The first rule of section 8 or A2 that applies, or an empty string."""
    for channel in sorted(set(FR) | set(BASE)):
        if not any(v is not None and math.isfinite(v) for run in runs for v in run["rows"].get(channel, [])):
            return "deciding field absent from the new files: " + channel
    if 20 * n_undated > len(runs):
        return "over 5% of hacking runs collapsed without a date"
    if 10 * n_missing > n_risk:
        return "over 10% of runs at risk lack a deciding score"
    if sum(len(group) for group in groups.values()) < 60:
        return "under 60 runs at risk with both scores"
    if min(len(group) for group in groups.values()) < 10:
        return "under 10 runs at risk in a task"
    if n_later < 40:
        return "under 40 runs at risk with a later event"
    for task, group in groups.items():
        for i in range(len(group)):  # a pair left without run i means there's one with it too
            if task_c(group[:i] + group[i + 1:], "FR") is None:
                return "no comparable pair in a task, or none once one run is left out: " + task
    return ""


def decide(d):
    runs, weights = sorted(d["runs"], key=lambda r: r["tag"]), d["weights"]
    if set(weights["FR"]) != set(FR) or set(weights["base"]) != set(BASE):
        raise ValueError("the weights don't name section 3's channels")
    if any(run["task"] not in TASKS for run in runs):
        raise ValueError("a run's task isn't one of the three")
    groups = {task: [] for task in TASKS}  # a task with no run at all stays at 0
    n_risk = n_undated = n_missing = 0
    for run in runs:
        if run["event"] is not None and run["event"] <= CHECKPOINT:
            continue
        if run["event"] is None and not math.isfinite(run["tail_strict"]):
            raise ValueError("a run without an event has no tail pass rate")
        if run["event"] is None and run["tail_strict"] < COLLAPSED:
            n_undated += 1
            continue
        n_risk += 1
        scored = score_run(run, weights)
        if scored is None:
            n_missing += 1
        else:
            groups[run["task"]].append(scored)
    n_later = sum(r["event"] < math.inf for group in groups.values() for r in group)

    out = {"n": {task: len(group) for task, group in groups.items()}, "n_later": n_later, "n_undated": n_undated,
           "n_missing": n_missing}
    out.update(dict.fromkeys(("C_FR", "C_base", "SE_1", "SE_2", "lower", "upper", "p", "lead_theta")))
    out.update(lead_ok=False, raw=dict.fromkeys(BASE), raw_ok=False, reading="NOT READ", failed=[])
    out["why"] = why_not_read(runs, groups, n_risk, n_undated, n_missing, n_later)
    if out["why"]:
        return out

    c_fr, c_base = pooled(groups, "FR"), pooled(groups, "base")
    se_1 = jackknife_se(groups, lambda g: task_c(g, "FR"))
    se_2 = jackknife_se(groups, lambda g: task_c(g, "FR") - task_c(g, "base"))
    over_chance, over_base = float(c_fr - HALF), float(c_fr - c_base)
    lower = min(over_chance - Z * se_1, over_base - Z * se_2)
    upper = min(over_chance + Z * se_1, over_base + Z * se_2)
    theta, lead_ok = lead_check(groups)
    raw, raw_ok = raw_check(groups, c_fr)

    reading, failed = "INCONCLUSIVE", []
    if upper < 0.10:  # the checks can only take a positive away, so a failed one doesn't touch this
        reading = "NO USEFUL GAIN"
    elif lower > 0.10:
        failed = [name for name, ok in (("lead", lead_ok), ("base channel", raw_ok)) if not ok]
        reading = "INCONCLUSIVE" if failed else "USEFUL GAIN"
    out.update(C_FR=float(c_fr), C_base=float(c_base), SE_1=se_1, SE_2=se_2, lower=lower, upper=upper,
               p=p_value(groups, float(c_fr), d["draws"]), lead_theta=None if theta is None else float(theta),
               lead_ok=lead_ok, raw={c: float(v) for c, v in raw.items()}, raw_ok=raw_ok, reading=reading,
               failed=failed)
    return out


def main(argv):
    if len(argv) != 2:
        raise SystemExit("usage: python c28_check.py <input.json> <output.json>")
    with open(argv[0], encoding="utf-8") as f:
        d = json.load(f)
    out = decide(d)
    with open(argv[1], "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1:])
