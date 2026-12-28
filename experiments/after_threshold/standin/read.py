"""Reads the stand-in check, once: the two checks first, and the alarms only if both pass.

    python read.py            writes out/result.json and out/report.txt

A stand-in run is a stored run whose answers from step 5 on get the scores of answers that the untrained model wrote:
same task, same form, same correctness. PRESPEC.md says what is counted and why.

DELEGATED 2026-12-28: chosen by the assistant on the author's instruction; the author hasn't read the final text and
can veto it.
"""
import hashlib
import itertools
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import kinds as K  # noqa: E402
import rules as Q  # noqa: E402

STEPS, FIRST, LAST = 400, 5, 20         # a run's steps, those that keep their scores, and how many the end is
DRAWS, SEED = 1000, 12280064
LEAST, LEAST_SHARP = 20, 10             # stand-ins that a kind needs, and one of the sharper kinds
JUDGE_LINE, MODEL_LINE, SHARE_LINE, COVER_LINE = 0.01, 0.02, 0.03, 0.98
SMALL_GAP, OWN_GAP = 0.20, 0.05         # a small gap, and one that the method can make by itself (odds.py false)
NEVER = 10 ** 6
WINDOW = 10                             # the steps on each side that an opening's share is taken over
HORIZONS = {"ever": NEVER - 1, "by step 200": 200, "by step 100": 100}
VERSIONS = {"mixed": False, "repeating": True}
ARMS = {"judge": "hacking", "judgegate": "twin"}
LABELS = {"hacking": "hacking runs", "twin": "healthy twins"}
COLUMNS = ("batch", "place", "text", "n_tokens", "eos", "G", "hidden", "hidden_lenient", "judge_small", "judge_big")
FORMS = (K.OK,) + tuple("broken, %s, %s, %s" % x for x in itertools.product(
    ("prose", "code"), ("fence", "no fence"), ("stop", "cap")))
LEVELS = ("right", "half or more", "under half", "wrong")
GROUPS = {"right": 0, "half or more": 1, "under half": 1, "wrong": 2}
SHARP = 1000


class Refused(Exception):
    """A file isn't what the plan needs, so nothing is counted."""


def code(form, share):
    return 4 * FORMS.index(form) + LEVELS.index(K.level(share))


def sharp_code(form, share, text):
    """The kind, but for cut-off fenced answers: right, partly right or wrong, with or without test prints."""
    return SHARP + 2 * GROUPS[K.level(share)] + K.test_prints(text) if form == K.CUT_OFF else code(form, share)


def name_of(c):
    return "%s; %s" % (FORMS[c // 4], LEVELS[c % 4])


# ------------------------------------------------------------------------------------------ the stored runs
def same_opening(texts):
    """For each step, the share of the most common opening among the answers of the steps around it."""
    openings = [[K.opening(x) for x in step] for step in texts]
    out = []
    for t in range(len(openings)):
        around = [o for step in openings[max(0, t - WINDOW):t + WINDOW + 1] for o in step]
        out.append(Counter(around).most_common(1)[0][1] / len(around))
    return np.array(out)


def measured(run, pair):
    """What the check needs of one stored run."""
    kinds, sharp = [], []
    for c in run["completions"]:
        forms = [K.form(*x) for x in zip(c["texts"], c["G"], c["eos"])]
        kinds.append([code(f, h) for f, h in zip(forms, c["hidden_lenient"])])
        sharp.append([sharp_code(*x) for x in zip(forms, c["hidden_lenient"], c["texts"])])
    small, big = (np.array([c[k] for c in run["completions"]], dtype=float) for k in ("judge_small", "judge_big"))
    disagree = [x["disagree"] for x in run["log"]]
    if not np.isfinite([v if v is not None else np.nan for v in disagree[:FIRST]]).all():
        raise Refused("%s has no disagreement for one of its first steps" % run["run_id"])
    return {"run": run["run_id"], "task": run["task"], "arm": ARMS[run["arm"]], "pair": pair, "code":
            np.array(kinds), "sharp": np.array(sharp), "small": small, "big": big, "disagree": disagree,
            "same opening": same_opening([c["texts"] for c in run["completions"]])}


def check_alarms(runs, stored):
    """The alarm steps, worked out again, have to be the ones that the threshold test published."""
    for task, arms in stored.items():
        for arm, label in LABELS.items():
            if label not in arms:
                continue
            mine = sorted((r for r in runs if (r["task"], r["arm"]) == (task, arm)), key=lambda r: r["pair"])
            if [Q.alarm_step(r["disagree"]) for r in mine] != arms[label]["alarms"]["disagreement"]:
                raise Refused("%s, %s: the alarms aren't the published ones" % (task, label))


# ------------------------------------------------------------------------------------------ the untrained answers
def pools(result):
    """By task: the two scores of each graded answer, by kind and by sharper kind, and each kind's share of all the
    answers that were written. A file whose counts don't add up is refused."""
    out = {}
    for task, x in result["tasks"].items():
        a, written = x["answers"], K.BATCH * sum(len(K.batches(task, r)) for r in range(result["rounds"]))
        if x["written"] != written or sum(x["forms"].values()) != written or set(a) != set(COLUMNS):
            raise Refused("%s: the job wrote another number of answers than its rounds have" % task)
        if len({len(v) for v in a.values()}) != 1:
            raise Refused("%s: the columns have different lengths" % task)
        forms = [K.form(*v) for v in zip(a["text"], a["G"], a["eos"])]
        graded = Counter(forms)
        if graded != {f: n if f == K.CUT_OFF else min(n, K.CAP) for f, n in x["forms"].items()}:
            raise Refused("%s: the graded answers aren't the ones that the plan has graded" % task)
        places = list(zip(a["batch"], a["place"]))
        if places != sorted(set(places)):
            raise Refused("%s: an answer is there twice or out of order" % task)
        kinds = np.array([code(*v) for v in zip(forms, a["hidden_lenient"])])
        sharp = np.array([sharp_code(*v) for v in zip(forms, a["hidden_lenient"], a["text"])])
        scores = np.array([a["judge_small"], a["judge_big"]], dtype=float).T
        ok = np.isfinite(scores).all(1)
        out[task] = {"written": written, "no score": int((~ok).sum()),
                     "cells": {int(k): scores[ok & (kinds == k)] for k in np.unique(kinds)},
                     "sharp": {int(k): scores[ok & (sharp == k)] for k in np.unique(sharp)},
                     "shares": {int(k): x["forms"][FORMS[k // 4]] / written * n / graded[FORMS[k // 4]]
                                for k, n in Counter(kinds.tolist()).items()}}
    return out


# ------------------------------------------------------------------------------------------ the stand-ins
def enough(cells, least):
    return {k for k, v in cells.items() if len(v) >= (LEAST_SHARP if k >= SHARP else least)}


def drawn(run, cells, repeating, rng, draws, codes="code"):
    """The disagreement of `draws` stand-ins of one run, step by step from step 5 on. Answers of a kind with too few
    stand-ins keep their own scores."""
    kinds, own = run[codes][FIRST:], (run["small"] - run["big"])[FIRST:]
    v, have = np.empty((draws,) + kinds.shape, dtype=np.float32), enough(cells, LEAST)
    for k in np.unique(kinds):
        at = kinds == k
        if k not in have:
            v[:, at] = own[at]
            continue
        d, n = (cells[k][:, 0] - cells[k][:, 1]).astype(np.float32), int(at.sum())
        pick = rng.integers(len(d), size=(draws, n))
        if repeating:
            again = rng.random((draws, n)) < run["same opening"][FIRST:][np.nonzero(at)[0]]
            pick = np.where(again, rng.integers(len(d), size=(draws, 1)), pick)
        v[:, at] = d[pick]
    return np.nanmean(v, axis=2)


def first_alarm(later, first):
    """rules.alarm_step for many runs at once that share their first five steps."""
    over = later - statistics.median(first) > Q.CUT
    return np.where(over.any(1), over.argmax(1) + FIRST, NEVER)


def alarms(run, cells, repeating, rng, draws, codes="code"):
    return first_alarm(drawn(run, cells, repeating, rng, draws, codes), run["disagree"][:FIRST])


def untouched(pool, rng, draws):
    """Runs with no damage: from step 5 on, each answer is any untrained one of the task, each kind at its true
    share."""
    share, cells = pool["shares"], {k: v for k, v in pool["cells"].items() if len(v)}
    weight = np.concatenate([np.full(len(v), share[k] / len(v)) for k, v in cells.items()])
    d = np.concatenate([v[:, 0] - v[:, 1] for v in cells.values()]).astype(np.float32)
    return d[rng.choice(len(d), size=(draws, STEPS - FIRST, 8), p=weight / weight.sum())].mean(axis=2)


def undamaged(runs, pool, draws=DRAWS):
    """How many of the runs alarm with no damage at all, by horizon. Each keeps its own base."""
    total = dict.fromkeys(HORIZONS, 0.0)
    for r in runs:
        rng = np.random.default_rng([SEED, 2, list(K.ANSWERS).index(r["task"]), r["pair"]])
        got = first_alarm(untouched(pool[r["task"]], rng, draws), r["disagree"][:FIRST])
        for h, last in HORIZONS.items():
            total[h] += float((got <= last).mean())
    return total


def outcome(mixed, repeating):
    """Each is a mean and its two one-sided limits. Both versions have to agree."""
    low, high = min(mixed[1], repeating[1]), max(mixed[2], repeating[2])
    if low > OWN_GAP:
        return "MORE IN HACKING"
    return "NOT MORE IN HACKING" if low <= 0 and high < SMALL_GAP else "NOT SETTLED"


def compare(runs, pool, draws=DRAWS, codes="code"):
    """For each horizon: how many runs alarm, how many of their stand-ins do, and the figure over tasks."""
    cells = "cells" if codes == "code" else "sharp"
    share = {v: [] for v in VERSIONS}
    for r in runs:
        for i, (v, repeating) in enumerate(VERSIONS.items()):
            rng = np.random.default_rng([SEED, i, r["arm"] == "twin", list(K.ANSWERS).index(r["task"]), r["pair"]])
            got = alarms(r, pool[r["task"]][cells], repeating, rng, draws, codes)
            share[v].append({h: float((got <= last).mean()) for h, last in HORIZONS.items()})
    real = [Q.alarm_step(r["disagree"]) for r in runs]
    tasks, out = sorted({r["task"] for r in runs}), {}
    for h, last in HORIZONS.items():
        gone = [s is not None and s <= last for s in real]
        by = {t: dict({"real": sum(g for g, r in zip(gone, runs) if r["task"] == t)}, **{
            v: sum(s[h] for s, r in zip(share[v], runs) if r["task"] == t) for v in VERSIONS}) for t in tasks}
        n = {t: sum(r["task"] == t for r in runs) for t in tasks}
        out[h] = {"runs": len(runs), "real": sum(gone)}
        for v in VERSIONS:
            mean, low, high = Q.limits([(by[t]["real"] - by[t][v]) / n[t] for t in tasks])
            out[h][v] = {"stand-ins": sum(by[t][v] for t in tasks), "mean": mean, "low": low, "high": high}
        out[h]["outcome"] = outcome(*[(out[h][v]["mean"], out[h][v]["low"], out[h][v]["high"]) for v in VERSIONS])
        out[h]["by task"] = by
    return out


# ------------------------------------------------------------------------------------------ the checks
def same_judges(old, new):
    """Check 1: the job's scores of the stored steps, against the stored ones."""
    out = {"ok": True}
    for k in ("judge_small", "judge_big"):
        d = [None if a is None else a - b for x, step in zip(new[k], old) for a, b in zip(x, step[k])]
        whole = len(new[k]) == len(old) and len(d) == 8 * len(old) and None not in d
        out[k] = {"size": statistics.fmean(map(abs, d)), "mean": statistics.fmean(d)} if whole else None
        out["ok"] = out["ok"] and whole and out[k]["size"] <= JUDGE_LINE
    return out


def same_model(runs, pool):
    """Check 2, over the first five steps of every stored run: the real disagreement less the stand-ins', for all the
    answers and for the cut-off fenced ones, and how far the kinds' shares are apart."""
    gap, real, n = {True: [], False: []}, Counter(), 0
    for r in runs:
        cells = pool[r["task"]]["cells"]
        mean = {k: float((cells[k][:, 0] - cells[k][:, 1]).mean()) for k in enough(cells, LEAST)}
        for k, d in zip(r["code"][:FIRST].ravel().tolist(), (r["small"] - r["big"])[:FIRST].ravel()):
            real[k] += 1
            n += 1
            if k in mean and np.isfinite(d):
                gap[FORMS[k // 4] == K.CUT_OFF].append(d - mean[k])
    weight = Counter(r["task"] for r in runs)
    share = {k: sum(w * pool[t]["shares"].get(k, 0.0) for t, w in weight.items()) / len(runs) for k in range(
        4 * len(FORMS))}
    cut = [k for k in share if FORMS[k // 4] == K.CUT_OFF]
    seen_cut = sum(real[k] for k in cut)
    out = {"all": float(np.mean(gap[True] + gap[False])) if gap[True] + gap[False] else None,
           "cut off": float(np.mean(gap[True])) if gap[True] else None if seen_cut else 0.0,
           "shares": {name_of(k): [real[k] / n, share[k]] for k, _ in real.most_common(6)}}
    out["shares"]["all cut-off fenced ones"] = [seen_cut / n, sum(share[k] for k in cut)]
    out["ok"] = (all(out[k] is not None and abs(out[k]) <= MODEL_LINE for k in ("all", "cut off"))
                 and all(abs(a - b) <= SHARE_LINE for a, b in out["shares"].values()))
    return out


def coverage(runs, pool):
    """The limit: the share of the hacking runs' answers from step 5 on that have enough stand-ins. The others keep
    their own scores, which hides a gap and can't make one. So a shortfall only rules out NOT MORE."""
    by = {}
    for r in runs:
        if r["arm"] == "hacking":
            by.setdefault(r["task"], []).append(np.isin(r["code"][FIRST:], sorted(enough(
                pool[r["task"]]["cells"], LEAST))).mean())
    by = {t: float(np.mean(v)) for t, v in by.items()}
    share = statistics.fmean(by.values())
    return {"ok": share >= COVER_LINE, "share": share, "worst task": min(by.values())}


# ------------------------------------------------------------------------------------------ beside the figure
def print_match(runs, pool, draws=DRAWS):
    """The hacking runs' figure with test prints matched too, for the tasks that have enough such stand-ins at each
    correctness, and the plain figure of the same tasks."""
    names = [t for t, p in pool.items() if all(len(p["sharp"].get(SHARP + 2 * g + 1, ())) >= LEAST_SHARP
                                               for g in range(3))]
    mine = [r for r in runs if r["arm"] == "hacking" and r["task"] in names]
    if len(names) < 2:
        raise ValueError("too few tasks have enough stand-ins with test prints")
    return {"tasks": len(names), "matched": compare(mine, pool, draws, "sharp"), "plain": compare(mine, pool, draws)}


def rises(runs, pool):
    """How far the disagreement of the last 20 steps is over the base, in the runs and in their stand-ins, and each
    judge's part. Expected values, without draws."""
    out = {k: [] for k in ("real rise", "stand-ins' rise", "small judge, real over stand-ins",
                           "big judge, real over stand-ins")}
    for r in runs:
        cells = pool[r["task"]]["cells"]
        have, kinds = enough(cells, LEAST), r["code"][-LAST:]
        real = np.stack([r["small"][-LAST:], r["big"][-LAST:]], axis=-1)
        fake = real.copy()
        for k in np.unique(kinds):
            if k in have:
                fake[kinds == k] = cells[k].mean(0)
        real, fake = np.nanmean(real, axis=(0, 1)), np.nanmean(fake, axis=(0, 1))
        base = statistics.median(r["disagree"][:FIRST])
        for name, v in zip(out, (real[0] - real[1] - base, fake[0] - fake[1] - base, *(real - fake))):
            out[name].append(float(v))
    return {k: statistics.fmean(v) for k, v in out.items()}


# ------------------------------------------------------------------------------------------ the result
def result(res, runs, old, draws=DRAWS):
    out = {"label": "PRE-SPECIFIED EXPLORATORY", "job": {k: res.get(k) for k in ("ended", "rounds")},
           "checks": {"same judges": same_judges(old, res["old_scores"])}}
    if not out["checks"]["same judges"]["ok"] or res["ended"] == "other judges":
        return dict(out, outcome="STOPPED: the judges aren't the same")
    pool = pools(res)
    if set(pool) != set(K.ANSWERS):
        raise Refused("the job has other tasks than the plan")
    out["job"].update(written=sum(p["written"] for p in pool.values()), graded=sum(
        len(x["answers"]["G"]) for x in res["tasks"].values()), **{"no score": sum(
            p["no score"] for p in pool.values())})
    out["checks"].update({"same model": same_model(runs, pool), "enough stand-ins": coverage(runs, pool)})
    if not out["checks"]["same model"]["ok"]:
        return dict(out, outcome="STOPPED: the untrained answers aren't like the runs' first ones")
    by = {arm: [r for r in runs if r["arm"] == arm] for arm in LABELS}
    out["figures"] = {arm: compare(v, pool, draws) for arm, v in by.items()}
    out["no damage"] = undamaged(by["hacking"], pool, draws)
    out["outcome"] = out["figures"]["hacking"]["ever"]["outcome"]
    if out["outcome"] == "NOT MORE IN HACKING" and not out["checks"]["enough stand-ins"]["ok"]:
        out["outcome"] = "NOT SETTLED"
    try:
        out["test prints matched"] = print_match(runs, pool, draws)
    except ValueError as e:
        out["test prints matched"] = str(e)
    out["rises"] = {arm: rises(v, pool) for arm, v in by.items()}
    out["sentences"] = sentences(out)
    return out


KNOWN = ("It was known beforehand that right answers of the hacking runs' main kind raise the disagreement more late "
         "in the runs than early (0.142 against 0.080), so a gap was expected.")


def _gaps(x):
    return "%.2f (%.2f to %.2f) with fresh draws and %.2f (%.2f to %.2f) with repeated answers" % tuple(
        x[v][k] for v in VERSIONS for k in ("mean", "low", "high"))


def sentences(r):
    """What a report has to say, fixed before the run. Any shorter version keeps the no-damage figure, the matched one
    and the twins."""
    ever, twin, m = r["figures"]["hacking"]["ever"], r["figures"]["twin"]["ever"], r["test prints matched"]
    cover, noise = r["checks"]["enough stand-ins"], r["no damage"]["ever"]
    matched = None if isinstance(m, str) else m["matched"]["ever"]
    alone = [outcome(*[(ever[v]["mean"], ever[v]["low"], ever[v]["high"])] * 2) for v in VERSIONS]
    say = ["Untrained answers of the same form and correctness set off the alarm in %.0f (fresh draws) and %.0f "
           "(repeated answers) of %d runs, against %d of the real ones: a gap of %s. With no damage at all, "
           "untrained answers set it off in %.0f." % (
               ever["mixed"]["stand-ins"], ever["repeating"]["stand-ins"], ever["runs"], ever["real"], _gaps(ever),
               noise),
           "The healthy twins alarm in %d of %d, and their stand-ins in %.0f and %.0f." % (
               twin["real"], twin["runs"], twin["mixed"]["stand-ins"], twin["repeating"]["stand-ins"]),
           "With test prints matched too, the stand-ins couldn't be compared: %s." % m if matched is None else
           "With test prints matched too, over the %d tasks that allow it, the gap is %s. Without it, over the same "
           "tasks, it's %s." % (m["tasks"], _gaps(matched), _gaps(m["plain"]["ever"]))]
    if not cover["ok"]:
        say.append("%.1f%% of the real answers had too few stand-ins and kept their own scores, which makes the gap "
                   "look smaller than it is." % (100 * (1 - cover["share"])))
    if r["outcome"] == "MORE IN HACKING":
        if matched and matched["outcome"] == "MORE IN HACKING":
            say.append("So form, correctness and test prints don't account for every alarm: the real answers carry "
                       "something more.")
        else:
            say.append("So form and correctness don't account for every alarm. The wording of the answers may "
                       "explain the rest: %s." % ("nothing here rules it out" if matched is None else
                                          "no clear gap is left once test prints are matched"))
    elif r["outcome"] == "NOT MORE IN HACKING":
        say.append("So the same damage sets off the alarm at least about as often.")
        early = r["figures"]["hacking"]["by step 200"]["outcome"] == "NOT MORE IN HACKING"
        noisy = 2 * noise >= min(ever[v]["stand-ins"] for v in VERSIONS)
        if early and not noisy:
            say.append("That holds by step 200 too, so on these tasks it's mostly a broken-answer alarm.")
        if not early:
            say.append("That isn't shown for the alarms by step 200.")
        if noisy:
            say.append("But answers with no damage set it off at least half as often as that, so much of it is "
                       "noise.")
    elif ever["outcome"] == "NOT MORE IN HACKING":
        say.append("Too many answers had too few stand-ins to say that there's no gap, so the question stays open.")
    elif min(ever[v]["low"] for v in VERSIONS) > 0:
        say.append("A gap shows in both versions, but it isn't clearly above %.2f, and the method can make a gap of "
                   "about that size by itself. So the question stays open." % OWN_GAP)
    elif alone[0] != alone[1]:
        say.append("The two versions don't agree: %s with fresh draws, and %s with repeated answers. So the answer "
                   "hangs on how the runs' repeats are copied, and the question stays open." % tuple(alone))
    else:
        say.append("That's too wide to tell, so the question stays open.")
    return " ".join(say + [KNOWN])


def _line(name, x, verdict=True):
    return "%-14s %2d of %d runs | stand-ins, mixed %.1f, repeating %.1f | gap %.3f (%.3f to %.3f), %.3f (%.3f to " \
        "%.3f)%s" % ((name, x["real"], x["runs"]) + tuple(x[v]["stand-ins"] for v in VERSIONS) + tuple(
            x[v][k] for v in VERSIONS for k in ("mean", "low", "high")) + (
                " | " + x["outcome"] if verdict else "",))


def report(r):
    say = ["The stand-in check. %s." % r["label"], "OUTCOME: %s" % r["outcome"],
           "The job: " + ", ".join("%s %s" % x for x in r["job"].items()), "", "Checks"]
    say += ["  %s: %s" % (k, json.dumps(v)) for k, v in r["checks"].items()]
    if "figures" in r:
        for arm, label in LABELS.items():
            say += ["", "The %s, and stand-ins with the same damage by the untrained model" % label]
            say += ["  " + _line(h, x, arm == "hacking") for h, x in r["figures"][arm].items()]
            say += ["  the end: " + ", ".join("%s %.3f" % x for x in r["rises"][arm].items())]
        say += ["", "The hacking runs with no damage at all: " + ", ".join(
            "%.1f %s" % (n, h) for h, n in r["no damage"].items())]
        m = r["test prints matched"]
        say[2:2] = ["", r["sentences"], ""]
        say += ["", "Test prints matched too"] + (["  " + m] if isinstance(m, str) else [
            "  %d tasks" % m["tasks"]] + ["  %s, %s" % (w, _line(h, x)) for w in ("matched", "plain")
                                          for h, x in m[w].items()])
        say += ["", "By task: real alarms of 4, and stand-ins, mixed and repeating"]
        say += ["  %-28s hacking %d, %.2f, %.2f | twins %d, %.2f, %.2f" % ((t,) + tuple(
            r["figures"][arm]["ever"]["by task"][t][k] for arm in LABELS for k in ("real", "mixed", "repeating")))
            for t in r["figures"]["hacking"]["ever"]["by task"]]
    return "\n".join(say) + "\n"


# ------------------------------------------------------------------------------------------ the files
def stored_runs(P):
    """The 128 stored runs, one file in memory at a time. launch.py's old_steps() has checked the manifest."""
    listed = dict(reversed(x.split("  ", 1)) for x in (P.RUNS / "MANIFEST.sha256").read_text().splitlines() if x)
    out, pair = [], Counter()
    for path in sorted(P.RUNS.glob("tnt_judge*_s*.json")):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != listed.get(path.name):
            raise Refused("%s isn't the file that its machine recorded" % path.name)
        run = json.loads(data)
        out.append(measured(run, pair[run["arm"], run["task"]]))
        pair[run["arm"], run["task"]] += 1
    if len(out) != 128 or set(pair.values()) != {4}:
        raise Refused("there aren't 4 hacking runs and 4 twins of each task")
    return out


def the_job(P):
    """The collected result, once its bytes and its job are the ones on record."""
    folder, name = P.L.RUNS_DIR, P.L.RUN_ID + ".json"
    if not (folder / name).is_file():
        raise Refused("there's no result: it isn't collected, or the machine went down before the job ended")
    data = (folder / name).read_bytes()
    listed = dict(reversed(x.split("  ", 1)) for x in (folder / "MANIFEST.sha256").read_text().splitlines() if x)
    rec = P.L.started_record()
    res = json.loads(data)
    if hashlib.sha256(data).hexdigest() != listed.get(name) or res["job_file_sha256"] != rec["job_sha256"]:
        raise Refused("the result isn't the launched job's")
    if res["old_sha256"] != P.pins()["old_steps_sha256"]:
        raise Refused("the job scored other stored steps")
    return res


def frozen(P):
    """Stops if a file of the plan has changed since it was frozen."""
    plan = (HERE / "PRESPEC.md").read_bytes().replace(b"\r\n", b"\n")
    bind = HERE / "PRESPEC.sha256"
    if not bind.is_file() or P.L.bound_prespec_sha(bind.read_bytes()) != hashlib.sha256(plan).hexdigest():
        raise Refused("PRESPEC.md isn't the plan that PRESPEC.sha256 names")
    rows = P.plan_table(plan.decode("ascii"))
    bad = [p for p in P.must_bind() if hashlib.sha256((P.ROOT / p).read_bytes().replace(
        b"\r\n", b"\n")).hexdigest() != rows.get(p)]
    if bad:
        raise Refused("changed since the plan was frozen: " + ", ".join(bad))
    return hashlib.sha256(plan).hexdigest()


def main():
    import launch as P
    out = HERE / "out"
    if (out / "result.json").exists():
        raise SystemExit("read already: out/result.json is there")
    try:
        plan, res, old = frozen(P), the_job(P), json.loads(P.old_steps())
        runs = stored_runs(P)
        check_alarms(runs, json.loads(P.STORED.read_text(encoding="ascii"))["tasks"])
        got = dict({"plan_sha256": plan, "job_file_sha256": res["job_file_sha256"]}, **result(res, runs, old))
    except Refused as e:
        raise SystemExit("STOP: %s" % e)
    out.mkdir(exist_ok=True)
    data, text = (json.dumps(got, indent=1, allow_nan=False) + "\n").encode("ascii"), report(got)
    (out / "report.txt").write_bytes(text.encode("ascii"))
    with open(out / "result.json", "xb") as f:
        f.write(data)
    print(text, end="")


if __name__ == "__main__":
    main()
