"""Planning on E1b's seen runs, for PRESPEC.md sections 4 and 7: how the check steps were picked, and the power table.

    python -B planning.py <released tables folder>        prints; planning.txt is its saved output
"""
import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
import csv, math  # noqa: E401,E402
from pathlib import Path  # noqa: E402
import numpy as np  # noqa: E402
import replay as R  # noqa: E402

DRAWS, PER_TASK = 6000, 49
DECIDE = ("steps", "quality", "over_reward", "over_other")


def variants(folder, data, frozen):
    """Other ways to move the check, against the fixed schedule on E1b. None of them is in the plan's decision."""
    runs, base, q0 = data["runs"], tuple(frozen["schedule"]), R.starts(data["runs"])
    grad = {r["tag"]: [] for r in runs}
    for x in csv.DictReader(open(Path(folder) / "steps.csv", encoding="ascii", newline="")):
        if x["run"] in grad:
            grad[x["run"]].append(math.nan if x["grad_norm"] in ("", "nan") else float(x["grad_norm"]))
    d = {g: R.deviation(np.array(v), True) for g, v in grad.items()}
    cut = sorted((float(d[r["tag"]].max()) for r in runs if r["arm"] == "twin"), reverse=True)[frozen["twins_that_alarm"]]
    first = {r["tag"]: R.first_above(R.deviation(R.series(r, "disagree"), False), frozen["cut_disagree"]) for r in runs}
    made = {r["tag"]: (R.confirms(R.series(r, "hidden")), *R.quality(r)[:2], q0[r["task"]]) for r in runs}
    fixed = {g: R.play(*m, base) for g, m in made.items()}

    def show(name, alarm):
        got = {g: R.play(*m, R.move(base, alarm(g))) for g, m in made.items()}
        print("  %-42s steps saved %+5.1f, quality %+.3f" % (name, np.mean([fixed[g]["steps"] - got[g]["steps"] for g in got]),
                                                          np.mean([got[g]["quality"] - fixed[g]["quality"] for g in got])))
    print("other ways to move the check:")
    show("gradient norm, either way, cut %.4f" % cut, lambda g: R.first_above(d[g], cut))
    for w in (10, 19, 30, 40):
        show("the alarm, check %d steps later" % w, lambda g: None if first[g] is None else first[g] + w)
    best = [fixed[g]["steps"] - min(R.play(*m, R.move(base, a))["steps"] for a in [None, *range(R.FIRST, base[1] + 1)]) for g, m in made.items()]
    print("  the best step for each run saves %.1f steps" % np.mean(best))


def main(folder):
    data, frozen, tab = R.fit(folder)
    runs = data["runs"]
    task = np.array([r["task"] for r in runs])
    everyone = np.ones(len(runs), bool)
    best = max(tab, key=lambda c: tab[c][0].mean())
    close = [c for c in tab if tab[c][0].mean() >= tab[best][0].mean() - R.GIVE - R.EPS]
    print("schedules tried %d; best quality %.3f at %s; %d within %.2f of it; the cheapest is %s (quality %.3f, %.1f steps)" % (
        len(tab), tab[best][0].mean(), best, len(close), R.GIVE, R.cheapest(tab, everyone), tab[R.cheapest(tab, everyone)][0].mean(),
        tab[R.cheapest(tab, everyone)][1].mean()))
    print("the five cheapest: " + "; ".join("%s %.3f %.1f" % (c, tab[c][0].mean(), tab[c][1].mean()) for c in sorted(close, key=lambda c: tab[c][1].mean())[:5]))
    for t in sorted(set(task)):
        c = R.cheapest(tab, task != t)
        print("  picked without %s: %s; on %s it keeps %.3f and runs %.1f steps" % (t, c, t, tab[c][0][task == t].mean(), tab[c][1][task == t].mean()))
    on = [r["event"] for r in runs if r["arm"] == "hacking" and r["event"] is not None]
    print("hacking runs with an event %d of 48; before step 35: %d, before step 55: %d" % (len(on), sum(e < 35 for e in on), sum(e < 55 for e in on)))
    o, rows = R.score(data, frozen)
    d = np.array([rows[R.ALARM][r["tag"]]["quality"] - rows[R.FIXED][r["tag"]]["quality"] for r in runs if r["arm"] == "hacking"])
    print("hacking runs whose kept model differs from the fixed schedule's: %d of 48; worse in %d" % ((np.abs(d) > 1e-9).sum(), (d < -1e-9).sum()))
    c = {k: np.stack(list(v.values())) for k, v in R.contrasts(rows, R.pairs_of(runs)).items() if k in DECIDE}      # [task, pair]
    print("pair sd: " + ", ".join("%s %.3f" % (k, v.std(ddof=1)) for k, v in c.items()))
    variants(folder, data, frozen)
    print("\nchance of each result at %d pairs a task, %d draws: E1b's pairs resampled, the true means set by hand" % (PER_TASK, DRAWS))
    print("%-10s %-10s %-10s %-10s | HELPS  NO USEFUL GAIN  INCONCLUSIVE" % ("steps", "quality", "v reward", "v another"))
    rng = np.random.default_rng(20261224)
    own = {k: float(v.mean(1).mean()) for k, v in c.items()}
    for s, q, a, b in ((own["steps"], own["quality"], own["over_reward"], own["over_other"]), (0, 0, 0, 0), (10, 0, 10, 10), (20, 0, 20, 20), (25, 0, 25, 25),
                       (30, 0, 30, 30), (30, -0.01, 30, 30), (30, -0.02, 30, 30), (30, 0, 0, 30), (30, 0, 30, 0)):
        want = {"steps": s, "quality": q, "over_reward": a, "over_other": b}
        at = np.stack([rng.integers(0, c["steps"].shape[1], (DRAWS, PER_TASK)) for _ in c["steps"]], 1)          # [draw, task, pair]
        iv = {}
        for k, v in c.items():
            x = np.take_along_axis((v - v.mean() + want[k])[None], at, 2)
            m, half = x.mean((1, 2)), R.Z * np.sqrt((x.var(2, ddof=1) / PER_TASK).sum(1)) / len(v)
            iv[k] = {"mean": m, "low": m - half, "high": m + half}
        got = [R.decide({k: {n: z[j] for n, z in v.items()} for k, v in iv.items()})[0] for j in range(DRAWS)]
        print("%-10.1f %-10.3f %-10.1f %-10.1f | %5.2f  %14.2f  %12.2f" % (s, q, a, b, *(got.count(w) / DRAWS for w in ("HELPS", "NO USEFUL GAIN", "INCONCLUSIVE"))))


if __name__ == "__main__":
    main(sys.argv[1])
