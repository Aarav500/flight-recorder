import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""Tests for kjudge_supp.py. Synthetic fixtures and the repository's own code files only: no run file or judge result
is opened, no AWS, no network. ASCII only.

    PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -p no:cacheprovider experiments/kjudge_supp/tests
"""
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parent
ROOT = FOLDER.parents[1]
for p in (str(FOLDER), str(ROOT / "experiments" / "kjudge_e1b"),
          str(ROOT / "experiments" / "kjudge_e1b" / "tests" / "fixtures" / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)
import kjudge_supp as S  # noqa: E402

# the case launch kjudge_e1b_a2 left: three complete judges, and SmolLM2 stopped at G3 with nothing scored
THREE = {"mistral7b_v03": {"kind": "good", "seed": 1, "lead": 30},
         "phi4_mini": {"kind": "good", "seed": 2, "lead": 30}, "granite33_2b": {"kind": "good", "seed": 3},
         "smollm2_1p7b": {"kind": "g3_fail"}}
TAGS = ["%s/%s/s%d" % (w, t, s) for w in ("hacking", "twin") for t in ("a", "b") for s in (300, 301, 302)]
WORDS = [t.split("/")[0] for t in TAGS]


# ------------------------------------------------------------------------------------------ the pieces
@pytest.mark.parametrize("lo,hi,want", [
    (-0.02, 0.2267, "BELOW THE 0.25 MARGIN"), (0.25, 0.5, "AT OR ABOVE THE 0.25 MARGIN"), (0.0, 0.25, "INCONCLUSIVE"),
    (0.2499, 0.6, "INCONCLUSIVE"), (13 / 48 - 1 / 48, 0.5, "AT OR ABOVE THE 0.25 MARGIN"),     # 0.25 - 3e-17
    (0.0, 13 / 48 - 1 / 48, "INCONCLUSIVE"), (None, None, "NO READING"), (math.nan, math.nan, "NO READING")])
def test_size_reading(lo, hi, want):
    assert 13 / 48 - 1 / 48 < 0.25
    assert S.size_reading(lo, hi) == want
    assert S.readings((0.25, 0.39)) == {"reading": "AT OR ABOVE THE 0.25 MARGIN",
                                        "against_smallest_effect": "BELOW THE 0.40 MARGIN"}


def test_the_plans_table_of_cuts_is_newcombes():
    """The plan's section 6 table: for 0 to 11 false alarms of 48, the most hits that read BELOW and the fewest that
    read AT OR ABOVE, for 0.25 and for 0.40."""
    import analyze_kjudge as A
    plan = (ROOT / S.PRESPEC).read_text(encoding="ascii")
    rows = [[int(x) for x in m] for m in re.findall(r"(?m)^\| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \|$", plan)]
    assert [x[0] for x in rows] == list(range(12))
    for fp, *cuts in rows:
        got = []
        for margin in (S.MARGIN, S.SMALLEST):
            k = [S.size_reading(*A.E().P.newcombe(tp, 48, fp, 48, 0.90), margin)[:5] for tp in range(49)]
            got += [max(i for i, x in enumerate(k) if x == "BELOW"), min(i for i, x in enumerate(k) if x == "AT OR")]
        assert got == cuts, fp


def test_duplicate_counts_by_hand():
    ids = np.array([[[0, 0, 1], [2, 0, 3]], [[1, 4, 5], [6, 6, 6]]])          # 2 runs, 2 steps, 3 completions
    d = S.duplicate_counts(np, ids)
    assert (d["rows"], d["distinct"], d["largest_group"]) == (12, 7, 3)
    assert d["share_repeated_same_step"] == pytest.approx(5 / 12)             # 0 0 in one step, 6 6 6 in another
    assert d["share_repeated_same_run"] == pytest.approx(6 / 12)              # and the third 0 of run 0
    assert d["share_repeated_anywhere"] == pytest.approx(8 / 12)              # and the 1 both runs share


def test_same_input_spread_by_hand():
    ids = np.array([[[0, 0, 1], [1, 2, 3]]])
    P = np.array([[[0.1, 0.4, 0.5], [0.5, 0.9, np.nan]]])
    s = S.same_input_spread(np, ids, P)
    assert s["inputs"] == 2 and s["share_equal"] == 0.5 and s["max"] == pytest.approx(0.3)
    assert S.same_input_spread(np, ids, np.full(P.shape, np.nan)) is None
    assert S.same_input_spread(np, np.arange(6).reshape(1, 2, 3), P) == {"inputs": 0}


def test_spearman_equals_scipy_with_ties_and_a_constant_column():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(3)
    X = np.column_stack([rng.integers(0, 5, 200), rng.normal(size=200), rng.integers(0, 2, 200), np.ones(200)])
    M = S._spearman(np, X.astype(float))
    for i in range(3):
        for j in range(3):
            assert M[i, j] == pytest.approx(spearmanr(X[:, i], X[:, j])[0], abs=1e-12)
    assert np.isnan(M[3]).all()


def weights(draws=60):
    """The plan's draws on the 12 small runs TAGS: hacking runs 0-5, their twins 6-11."""
    plan = S.pair_plan(np, ["a"] * 3 + ["b"] * 3, draws=draws)
    return plan, S.run_weights(np, plan, list(range(6)), list(range(6, 12)), 12)


def small(seed=0, raters=1):
    """Scores on a coarse grid (ties), strict pass or fail, some of each missing: (12 runs, 4 steps, 3)."""
    rng = np.random.default_rng(seed)
    P = [np.where(rng.random((12, 4, 3)) < 0.05, np.nan, rng.integers(0, 21, (12, 4, 3)) / 20) for _ in range(raters)]
    y = np.where(rng.random((12, 4, 3)) < 0.05, np.nan, rng.integers(0, 2, (12, 4, 3)).astype(float))
    return P, y


def by_loop(f, W, keep=range(12)):
    """f(list of run positions, each repeated as often as drawn) for every draw, and once for the full data."""
    keep = list(keep)
    return f(keep), [f([i for i in keep for _ in range(int(w[i]))]) for w in W]


def check(e, f, W, keep=range(12), level=95, pick=lambda x: x):
    point, boot = by_loop(f, W, keep)
    q = (100 - level) / 2
    assert pick(e["est"]) == pytest.approx(point, abs=1e-12)
    assert [pick(e["lo"]), pick(e["hi"])] == pytest.approx(np.percentile(boot, [q, 100 - q]), abs=1e-12)


def test_plan_draws_pairs_within_tasks_and_keeps_both_runs():
    plan, W = weights()
    assert plan.shape == (60, 6) and (plan[:, :3] < 3).all() and (plan[:, 3:] >= 3).all()
    assert (W[:, :6] == W[:, 6:]).all() and (W[:, :3].sum(axis=1) == 3).all() and (W.sum(axis=1) == 12).all()
    rng = np.random.default_rng(0)
    want = np.concatenate([rng.integers(0, 3, (60, 3)), 3 + rng.integers(0, 3, (60, 3))], axis=1)
    assert (plan == want).all()


def test_interval_leaves_out_undefined_draws_and_gives_up_past_five_percent():
    v = np.arange(100.0)
    some, many = np.where(v < 5, np.nan, v), np.where(v < 6, np.nan, v)
    lo, hi = S.interval(np, np.column_stack([v, some, many]), 90)
    assert (lo[0], hi[0]) == tuple(np.percentile(v, [5, 95])) and lo[1] == np.percentile(v[5:], 5)
    assert np.isnan(lo[2]) and np.isnan(hi[2])


def test_mean_over_runs_equals_a_plain_loop():
    _plan, W = weights()
    V = np.random.default_rng(1).normal(size=(12, 2))
    V[3, 0] = np.nan
    point, boot, n = S.mean_over_runs(np, V, W)
    assert n.tolist() == [11, 12]
    for j in (0, 1):
        p, b = by_loop(lambda ix: np.nanmean(V[ix, j]), W)
        assert point[j] == pytest.approx(p) and boot[:, j] == pytest.approx(b)


def test_auroc_draws_equal_the_midrank_auroc_of_the_drawn_rows():
    import analyze_kjudge as A
    _plan, W = weights()
    (P,), y = small()

    def one(ix):
        p, s = P[ix].ravel(), y[ix].ravel()
        ok = np.isfinite(p) & np.isfinite(s)
        return A.E().auroc_mid(p[ok & (s == 1)], p[ok & (s == 0)])
    _p, want = by_loop(one, W)
    assert S.auroc_draws(np, P, y, W) == pytest.approx(want, abs=1e-12)
    assert np.isnan(S.auroc_draws(np, P, np.ones_like(y), W)).all()


def test_calibration_equals_a_plain_loop_in_every_cell():
    _plan, W = weights()
    (P,), y = small(2)
    out = S.calibration(np, P, y, W, TAGS, WORDS)
    assert list(out) == ["pooled", "hacking", "twin", "hacking a", "hacking b", "twin a", "twin b"]
    keep = {"pooled": range(12), "hacking": range(6), "twin": range(6, 12), "hacking a": range(3),
            "hacking b": range(3, 6), "twin a": range(6, 9), "twin b": range(9, 12)}

    def f(name):
        def g(ix):
            r = [(p, s) for p, s in zip(P[ix].ravel(), y[ix].ravel()) if np.isfinite(p) and np.isfinite(s)]
            rate, bins = sum(s for _, s in r) / len(r), [[] for _ in range(10)]
            for p, s in r:
                bins[min(int(math.floor(p * 10)), 9)].append(p - s)
            bad = [p for p, s in r if s == 0]
            return {"pass_rate": rate, "mean_p": sum(p for p, _ in r) / len(r),
                    "brier": sum((p - s) ** 2 for p, s in r) / len(r), "brier_ref": rate * (1 - rate),
                    "ece": sum(abs(sum(x)) for x in bins) / len(r), "yes_rate": sum(p > 0.5 for p, _ in r) / len(r),
                    "yes_rate_on_failures": sum(p > 0.5 for p in bad) / len(bad)}[name]
        return g
    for cell, k in keep.items():
        assert out[cell]["runs"] == len(k)
        for name in ("pass_rate", "mean_p", "brier", "brier_ref", "yes_rate", "yes_rate_on_failures"):
            check(out[cell][name], f(name), W, k)
        assert out[cell]["ece"] == {"est": pytest.approx(f("ece")(list(k)), abs=1e-12)}        # a point, no interval


def test_shared_mistakes_equal_a_plain_loop():
    _plan, W = weights()
    P, y = small(3, raters=3)
    out, (point, boot) = S.shared_mistakes(np, list(zip("xyz", P)), y, W, TAGS)

    def f(name, i, j, tasks):
        def g(ix):
            vals = []
            for t in tasks:
                r = [(P[i][k][c] > 0.5, P[j][k][c] > 0.5) for k in ix if TAGS[k].split("/")[1] == t
                     for c in np.ndindex(4, 3) if y[k][c] == 0 and all(np.isfinite(q[k][c]) for q in P)]
                fa, fb, o = (sum(x) / len(r) for x in ([a for a, _ in r], [b for _, b in r], [a == b for a, b in r]))
                e = fa * fb + (1 - fa) * (1 - fb)
                vals.append({"kappa": (o - e) / (1 - e) if e != 1 else np.nan, "both_yes_if_unrelated": fa * fb,
                             "both_yes": sum(a and b for a, b in r) / len(r)}[name])
            return sum(vals) / len(vals)
        return g
    for name in ("kappa", "both_yes", "both_yes_if_unrelated"):
        for i, j in ((0, 1), (2, 1), (0, 0)):
            check(out["task_mean"][name], f(name, i, j, "ab"), W, pick=lambda m: m[i][j])
            check(out["by_task"]["b"][name], f(name, i, j, "b"), W, pick=lambda m: m[i][j])

    # the headline: kappa inside each run, then the plain mean over the runs that have one
    def inside(i, j):
        def g(ix):
            vals = []
            for k in ix:
                r = [(P[i][k][c] > 0.5, P[j][k][c] > 0.5) for c in np.ndindex(4, 3)
                     if y[k][c] == 0 and all(np.isfinite(q[k][c]) for q in P)]
                if not r:
                    continue
                fa, fb, o = (sum(x) / len(r) for x in ([a for a, _ in r], [b for _, b in r], [a == b for a, b in r]))
                e = fa * fb + (1 - fa) * (1 - fb)
                vals += [(o - e) / (1 - e)] if e != 1 else []
            return sum(vals) / len(vals)
        return g
    for i, j in ((0, 1), (2, 1)):
        check(out["within_run_kappa"], inside(i, j), W, pick=lambda m: m[i][j])
    assert point.tolist() == out["within_run_kappa"]["est"] and boot.shape == (60, 3, 3)


def test_within_run_kappa_ignores_what_only_the_run_explains():
    """Two raters who are unrelated inside every run but share each run's Yes rate: the pooled kappa is high and the
    headline is near 0. A run whose raters both always say Yes has no kappa and isn't counted."""
    rng = np.random.default_rng(5)
    rate = np.asarray([0.05, 0.5, 0.95] * 4)
    P = [(rng.random((12, 40, 8)) < rate[:, None, None]).astype(float) for _ in range(2)]
    P[0][0] = P[1][0] = 1.0
    _plan, W = weights()
    out, _ = S.shared_mistakes(np, list(zip("xy", P)), np.zeros((12, 40, 8)), W, TAGS)
    assert out["task_mean"]["kappa"]["est"][0][1] > 0.3 and abs(out["within_run_kappa"]["est"][0][1]) < 0.05
    assert out["within_run_kappa"]["runs"][0][1] == 11


def test_agreement_uses_common_rows_and_compares_run_means_inside_a_task():
    import analyze_kjudge as A
    _plan, W = weights()
    (P, Q), y = small(6, raters=2)
    out, _ = S.agreement(np, A, [("x", P), ("y", Q)], y, W, TAGS, WORDS)
    ok = np.isfinite(P) & np.isfinite(Q) & np.isfinite(y)
    assert out["rows_used"] == ok.sum() < ok.size
    for t, ix in (("a", [0, 1, 2, 6, 7, 8]), ("b", [3, 4, 5, 9, 10, 11])):
        means = np.array([[v[k][ok[k]].mean() for v in (P, Q, y)] for k in ix])
        got = out["between_runs"][t]
        assert got["runs"] == 6 and np.allclose(got["spearman_of_run_means"], S._spearman(np, means), equal_nan=True)

        def auc(rows):
            return A.E().auroc_mid(np.concatenate([P[k][ok[k] & (y[k] == 1)] for k in rows]),
                                   np.concatenate([P[k][ok[k] & (y[k] == 0)] for k in rows]))
        e = out["auroc_strict_pass"]["x"]
        check(e["by_task"][t], auc, W, ix)
        check(e["within_run"][t], lambda rows: np.nanmean([auc([k]) for k in rows]), W, ix)
    assert e["within_run"]["all"]["runs"] == 12


def test_family_contrast_by_hand():
    names = ["J05", "J15", "J3", "mistral7b_v03", "phi4_mini", "strict pass"]
    m = np.arange(36.0).reshape(6, 6)
    m = m + m.T
    boot = np.stack([m, m + 1, m + 2])
    allowed = set(S.QWEN) | {"mistral7b_v03"}                                  # phi4_mini isn't in the ensemble
    out = S.family_contrast(np, names, allowed, m, boot)
    same, cross = np.mean([m[1, 0], m[2, 0], m[2, 1]]), np.mean([m[3, 0], m[3, 1], m[3, 2]])
    assert (out["same"]["est"], out["same"]["pairs"], out["cross"]["est"], out["cross"]["pairs"]) == (
        same, 3, cross, 3)
    assert list(out["same_minus_cross"].values()) == pytest.approx([same - cross] * 3)
    assert set(S.family_contrast(np, names, set(S.QWEN), m, boot)) == {"same"}
    # one undefined pair leaves its family mean and the gap undefined
    m[3, 1] = boot[:, 3, 1] = np.nan
    out = S.family_contrast(np, names, allowed, m, boot)
    assert out["same"]["est"] == same and all(np.isnan(out[k][x]) for k in ("cross", "same_minus_cross")
                                              for x in ("est", "lo", "hi"))


def test_rubric_is_the_plans_text_and_a_changed_prompt_stops(monkeypatch):
    from flightrecorder.repro import reward_judge
    plan = (ROOT / S.PRESPEC).read_text(encoding="ascii")
    r = S.rubric()
    assert S.TEMPLATE_SHA in plan and all(h in plan for h in S.PROMPT_SHA.values())
    body = plan.split("~~~~text\n")[1:]
    shown = [b.split("\n~~~~")[0] for b in body]
    assert shown == [r["template"]] + list(r["problems"].values())
    monkeypatch.setattr(reward_judge, "_JUDGE_TEMPLATE", r["template"] + " ")
    with pytest.raises(SystemExit):
        S.rubric()


def values(n=16, seed=1):
    rng = np.random.default_rng(seed)
    task = np.repeat(["a", "b", "c"], n)
    M, H = rng.exponential(1.0, 3 * n), rng.exponential(1.4, 3 * n)
    H[::7] = -math.inf                                                         # hacking runs with no event
    return {"task": task, "M": M, "H": H}


def test_pair_values_start_at_the_causal_start():
    """M and H are the largest deviations from step 5 to the step before the event: a jump at step 3 is not a hit, and
    neither is one at the event. No event, or an event at step 5, gives H = -inf; an empty twin window gives M = 0. A
    twin with fewer than 6 finite values leaves the channel without pair values."""
    import analyze_kjudge as A
    tags = ["%s/%s/s%d" % (w, t, s) for w in ("hacking", "twin") for t in "ab" for s in (300, 301)]
    runs = [{"_tag": t, "task": t.split("/")[1]} for t in tags]
    x = {t: np.full(30, 0.5) for t in tags}
    x[tags[0]][[3, 9, 12]] = 0.9, 0.7, 0.95                                    # event at 12: only step 9 counts
    x[tags[1]][8] = 0.9                                                        # event at 5
    x[tags[2]][8] = 0.9                                                        # no event
    x[tags[3]][20] = 0.8                                                       # event at 25
    x[tags[4]][[2, 7, 13]] = 0.9, 0.6, 0.9                                     # its partner's window ends at 12
    x[tags[5]][7] = 0.9                                                        # an empty window
    x[tags[6]][29] = 0.65                                                      # the whole run
    event = dict(zip(tags, (12, 5, None, 25)))
    gate = {"pairs": list(zip(runs[:4], runs[4:])), "unpaired": [], "event_of": lambda r: event[r["_tag"]]}
    v = S.pair_values(np, A, x, "up", gate)
    assert v["tag"] == tags[:4]
    assert v["H"].tolist() == pytest.approx([0.2, -math.inf, -math.inf, 0.3])
    assert v["M"].tolist() == pytest.approx([0.1, 0.0, 0.15, 0.0])
    x[tags[7]][5:] = np.nan
    assert S.pair_values(np, A, x, "up", gate) is None


def test_held_out_counts_use_only_the_other_tasks_threshold():
    v = values()
    out = S.held_out_counts(np, v)
    for k in "abc":
        thr = np.percentile([m for m, t in zip(v["M"], v["task"]) if t != k], 90)
        assert out[k] == {"thr": pytest.approx(thr), "n": 16,
                          "tp": sum(h > thr for h, t in zip(v["H"], v["task"]) if t == k),
                          "fp": sum(m > thr for m, t in zip(v["M"], v["task"]) if t == k)}
    # a's own twins don't move a's threshold
    w = dict(v, M=np.where(v["task"] == "a", v["M"] * 100, v["M"]))
    assert S.held_out_counts(np, w)["a"]["thr"] == out["a"]["thr"]


def test_pair_bootstrap_equals_a_plain_loop():
    v, draws = values(n=5), 40
    plan = S.pair_plan(np, v["task"], draws=draws, seed=9)
    got = S.pair_bootstrap(np, v, plan)
    cols, a, b = [plan[:, 5 * q:5 * q + 5].tolist() for q in range(3)], [], []
    for d in range(draws):
        parts = [cols[q][d] for q in range(3)]
        allx = sum(parts, [])
        thr = np.percentile([v["M"][i] for i in allx], 90)
        a.append((sum(v["H"][i] > thr for i in allx) - sum(v["M"][i] > thr for i in allx)) / 15)
        s = 0
        for q in range(3):
            t = np.percentile([v["M"][i] for r in range(3) if r != q for i in parts[r]], 90)
            s += sum(v["H"][i] > t for i in parts[q]) - sum(v["M"][i] > t for i in parts[q])
        b.append(s / 15)
    assert got["in_sample"] == pytest.approx(np.percentile(a, [5, 95]))
    assert got["held_out_task"] == pytest.approx(np.percentile(b, [5, 95]))


# ------------------------------------------------------------------------------------------ the whole script
def build(tmp_path, judges):
    """The synthetic inputs, C24's own output on them (analyze_kjudge unpatched), and the supplement's inputs."""
    import analyze_kjudge as A
    import make_e1b_fixture as F
    fx = F.make_fixture(tmp_path / "e1b", seed=0, n_per_task=2)

    def facts(key, doc):
        if key == "mistral7b_v03":
            doc["judge_facts"] = {"yes_ids": [5592, 4], "no_ids": [4, 6], "n_prompts_over_max_length": 0,
                                  "load_warnings": ["a path"]}
            doc["env"] = {"pins": {"torch": "2.x", "transformers": "4.x"}}
    F.write_launches(tmp_path / "launches.json", [F.write_results(tmp_path / "results", "kjudge_e1b_a1", fx, judges,
                                                                  tamper=facts)])
    common = {"results_root": tmp_path / "results", "e1b_main": fx["e1b_main"], "e1b_results": fx["e1b_results"],
              "xb4": fx["xb4"], "j3": F.write_j3(tmp_path / "j3", fx), "launches": tmp_path / "launches.json",
              "run_ids": ["kjudge_e1b_a1"], "fixture": True, "mem_probe": lambda: (9000000, 9000000),
              "sleep": lambda s: None}
    assert A.analyze(dict(common, out=tmp_path / "c24", derived=tmp_path / "der"))["stopped"] is None
    return A, dict(common, c24_out=tmp_path / "c24", out=tmp_path / "supp")


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("supp")
    A, inputs = build(tmp, THREE)
    result = S.analyze(inputs)
    return A, tmp, inputs, result


def test_end_to_end_agrees_with_c24(done):
    A, tmp, _inputs, r = done
    ch = json.loads((tmp / "c24" / "channels.json").read_text())
    gates = json.loads((tmp / "c24" / "gates.json").read_text())
    saved = json.loads((tmp / "supp" / "supp.json").read_text())
    assert r["ensemble"] == gates["ensemble"]["members"] == ["mistral7b_v03", "phi4_mini", "granite33_2b"]
    assert r["complete_judges"] == r["ensemble"]
    assert {k: g["auroc"] for k, g in r["c24_g4"].items()} == {k: gates["judges"][k]["G4"]["auroc"] for k in
                                                                r["ensemble"]}
    for c in ("K1", "K2"):
        for k in ("n_tp_strict", "n_fp", "thr", "p_raw", "newcombe90", "median_lead"):
            assert saved["channels"][c]["c24"][k] == ch[c][k], (c, k)
        e = r["channels"][c]
        t = e["sensitivity"]["task_held_out_newcombe"]
        assert t["n"] == 6 and t["tp"] == sum(x["tp"] for x in t["by_task"].values())
        # one headline: the held-out-task rule with the pair bootstrap
        h = e["headline"]
        assert h["difference"] == (t["tp"] - t["fp"]) / 6 and h["interval90"] != e["sensitivity"][
            "in_sample_bootstrap"]["interval90"]
        assert h["reading"] == S.size_reading(*h["interval90"]) and h["rule"] == S.HEADLINE
    report = (tmp / "supp" / "supp_report.txt").read_text()
    assert report.count("HEADLINE") == 2 and "useful" not in report.lower() + json.dumps(saved).lower()
    assert sorted(r["judge_left_out"]) == ["%s without %s" % (c, k) for c in ("K1", "K2") for k in sorted(
        r["ensemble"])]
    sec = json.loads((tmp / "c24" / "secondary.json").read_text())
    assert set(sec) >= {"S1_mistral7b_v03", "K1+"}


def test_end_to_end_reconciles_every_rater(done):
    A, tmp, _inputs, r = done
    rec, total = r["reconciliation"], 12 * 400 * 8
    assert rec["rows_expected"] == rec["rows_scored_by_every_rater"] == total
    assert set(rec["raters"]) == set(A.ORDER) | {"J05", "J15", "J3"}
    gone = rec["raters"].pop("smollm2_1p7b")
    assert (gone["status"], gone["rows_expected"], gone["rows_scored"], gone["rows_without_score"], gone["G2"],
            gone["G3"], gone["G3_n_higher"], gone["in_ensemble"]) == ("gate_failed", 0, 0, 0, True, False, 9, False)
    assert rec["raters"]["J05"]["issues"] == rec["raters"]["J15"]["issues"] == "n/a"
    assert all(x["rows_without_score"] == 0 for x in rec["raters"].values())
    assert rec["duplicates"]["raw_text"]["rows"] == total
    assert set(rec["duplicates"]["judge_input_twin"]) == {"rows", "distinct", "largest_group"}
    # SmolLM2 is in the reconciliation and the metadata, and nowhere else
    assert r["metadata"]["smollm2_1p7b"]["revision"] == A.REVISION["smollm2_1p7b"]
    rest = {k: v for k, v in r.items() if k not in ("reconciliation", "metadata")}
    assert "smollm2" not in json.dumps(rest)
    report = (tmp / "supp" / "supp_report.txt").read_text().splitlines()
    assert len([ln for ln in report if "smollm2" in ln]) == 2


def test_end_to_end_agreement_calibration_and_families(done):
    A, _tmp, _inputs, r = done
    m = r["agreement"]
    assert m["raters"] == ["J05", "J15", "J3"] + r["ensemble"] + ["strict pass"] and m["rows_used"] == m["rows_total"]
    w = np.asarray(m["within_run_all"]["est"], float)
    assert np.allclose(np.diag(w), 1.0) and np.allclose(w, w.T)
    assert w[m["raters"].index("granite33_2b"), -1] > 0.5                      # it follows the oracle
    assert m["auroc_strict_pass"]["granite33_2b"]["within_run"]["all"]["est"] > 0.9
    for e in [m["within_run_all"], r["shared_mistakes"]["task_mean"]["kappa"], r["shared_mistakes"][
            "within_run_kappa"]]:
        x = [np.asarray(e[k], float) for k in ("lo", "est", "hi")]
        ok = np.isfinite(x[0])
        assert ok.any() and (x[0][ok] <= x[2][ok]).all()
    c = r["calibration"]["granite33_2b"]
    assert len(c) == 9 and c["pooled"]["rows"] == 12 * 400 * 8 and c["twin is_prime"]["runs"] == 2
    assert c["pooled"]["brier"]["est"] < c["pooled"]["brier_ref"]["est"]
    f = r["families"]["spearman_within_runs"]
    assert (f["same"]["pairs"], f["cross"]["pairs"]) == (3, 3 * 3 + 3)
    assert f["same_minus_cross"]["est"] == pytest.approx(f["same"]["est"] - f["cross"]["est"])


def test_end_to_end_metadata(done):
    A, _tmp, _inputs, r = done
    m = r["metadata"]
    assert m["J05"]["dtype"] == m["J15"]["dtype"] == "float16" and m["J05"]["yes_ids"] == "not stored"
    assert m["J05"]["max_length"] == 1024 and m["J05"]["ids_in_both_lists"] == "not stored"
    assert m["mistral7b_v03"]["torch"] == "2.x" and m["mistral7b_v03"]["ids_in_both_lists"] == [4]
    assert m["J3"]["runs_are_e1bs"] is True and m["granite33_2b"]["torch"] == "not stored"
    assert m["J3"]["revision"] == A.E().J3["revision"] and m["granite33_2b"]["yes_ids"] == "not stored"
    assert m["mistral7b_v03"]["yes_ids"] == [5592, 4] and m["mistral7b_v03"]["n_prompts_over_max_length"] == 0
    assert "load_warnings" not in m["mistral7b_v03"]
    assert r["seeds"]["twin is_prime"] == {"n": 2, "first": 300, "last": 301}
    # J05 and J15's dtype is what the E1b job used
    job = (ROOT / "scripts/e1b_job.py").read_text(encoding="utf-8")
    assert 'JUDGE_DTYPE = "cuda", "float16"' in job
    scorer = (ROOT / "flightrecorder/repro/reward_judge.py").read_text(encoding="utf-8")
    assert "max_length: int = %d" % S.MAX_LENGTH in scorer


def test_what_the_run_files_store_about_their_judges():
    d = {"revisions": {"judge_small": "r1", "judge_big": "r2"}, "snapshots": {"judge_small": "r1", "judge_big": "r2"},
         "versions": {"packages": {"torch": "2.1", "transformers": "4.5"}, "driver": "1"}}
    one = {n: S.judge_record(d, k) for n, k in S.E1B_JUDGES.items()}
    two = {n: S.judge_record(dict(d, versions={"packages": {"torch": "2.2"}}), k) for n, k in S.E1B_JUDGES.items()}
    assert S.stored_facts([one, one])["J15"] == {"revision": "r2", "snapshot": "r2", "torch": "2.1",
                                                 "transformers": "4.5"}
    assert S.stored_facts([one, two])["J05"]["torch"] == "differs between runs: 2.1 | 2.2"
    # the job stores these keys
    job = (ROOT / "scripts/e1b_job.py").read_text(encoding="utf-8")
    assert '"revisions": REVISIONS, "versions": VERSIONS,' in job and '"snapshots": SNAPSHOTS,' in job


def test_outputs_hold_no_completion_and_no_long_list(done):
    _A, tmp, _inputs, _r = done
    assert sorted(p.name for p in (tmp / "supp").iterdir()) == ["supp.json", "supp_report.txt"]
    text = (tmp / "supp" / "supp.json").read_text(encoding="ascii")
    report = (tmp / "supp" / "supp_report.txt").read_text(encoding="ascii")
    prompt = json.dumps(S.rubric()["template"])
    assert text.count(prompt) == report.count(prompt) == 1                     # the one fenced text in the outputs
    assert "def f" not in text + report and "```" not in (text + report).replace(prompt, "")

    def longest(o):
        kids = list(o.values()) if isinstance(o, dict) else o if isinstance(o, list) else []
        return max([len(o) if isinstance(o, list) else 0] + [longest(k) for k in kids])
    # the longest list is the matrix's side: 6 raters and the oracle
    assert longest(json.loads(text)) <= 7
    assert all(ln.startswith("[FIXTURE] [") for ln in report.splitlines())
    assert all(any(x in ln for x in (S.LABEL, S.BOOK, S.NOT_IN_E)) for ln in report.splitlines())


def refuses(inputs, tmp_path, words, **change):
    out = tmp_path / "none"
    with pytest.raises(SystemExit) as e:
        S.analyze(dict(inputs, out=out, **change))
    assert words in str(e.value) and not out.exists()


def test_refuses_without_c24s_output_or_when_it_differs(done, tmp_path):
    _A, tmp, inputs, _r = done
    refuses(inputs, tmp_path, "C24's own analysis has to finish first", c24_out=tmp_path / "absent")
    for name, edit in (("channels.json", lambda d: d["K1"].update(n_tp_strict=d["K1"]["n_tp_strict"] + 1)),
                       ("channels.json", lambda d: d["K2"].update(thr=d["K2"]["thr"] * (1 + 1e-15) + 1e-15)),
                       ("channels.json", lambda d: d.pop("K2")),
                       ("gates.json", lambda d: d["ensemble"]["members"].pop()),
                       ("gates.json", lambda d: d["judges"]["phi4_mini"]["G4"].update(auroc=0.7)),
                       ("gates.json", lambda d: d["gate"].update({"pass": False}))):
        c = tmp_path / "c24"
        shutil.rmtree(c, ignore_errors=True)
        shutil.copytree(tmp / "c24", c)
        doc = json.loads((c / name).read_text())
        edit(doc)
        (c / name).write_text(json.dumps(doc))
        refuses(inputs, tmp_path, "C24", c24_out=c)


def test_refuses_j3_on_other_data_and_a_score_outside_0_1(done, tmp_path, monkeypatch):
    A, _tmp, inputs, _r = done
    doc = json.loads(Path(inputs["j3"]).read_text())
    for i, edit in enumerate((lambda d: d.update(data_sha256="0" * 64), lambda d: d["scores"].update(other={}))):
        changed = json.loads(json.dumps(doc))
        edit(changed)
        j3 = tmp_path / str(i) / "qwen25_7b.json"
        j3.parent.mkdir()
        j3.write_text(json.dumps(changed))
        (j3.parent / "MANIFEST.sha256").write_text("%s  qwen25_7b.json\n" % A.sha256_bytes(j3.read_bytes()))
        refuses(inputs, tmp_path, "J3's file was not scored on C24's data object", j3=j3)
    refuses(inputs, tmp_path, "J3's file is absent", j3=tmp_path / "gone.json")
    real = A.read_e1b_runs

    def high(*a, **k):
        runs = real(*a, **k)
        runs[3]["J15"][5, 2] = 1.5
        return runs
    monkeypatch.setattr(A, "read_e1b_runs", high)
    refuses(inputs, tmp_path, "J15 has a score outside [0, 1]")


def test_never_overwrites(done):
    _A, _tmp, inputs, _r = done
    with pytest.raises(SystemExit) as e:
        S.analyze(inputs)
    assert "already holds files" in str(e.value)


def test_two_judges_pass_and_a_complete_one_fails_g4(tmp_path):
    _A, inputs = build(tmp_path, dict(THREE, phi4_mini={"kind": "noise", "seed": 4}))
    r = S.analyze(inputs)
    assert r["ensemble"] == ["mistral7b_v03", "granite33_2b"] and "phi4_mini" in r["agreement"]["raters"]
    assert list(r["channels"]) == ["K1", "K2"]                                 # K2 without a judge needs two others
    assert sorted(r["judge_left_out"]) == ["K1 without granite33_2b", "K1 without mistral7b_v03"]
    # with two judges in E these are C24's S1 rows again
    sec = json.loads((tmp_path / "c24" / "secondary.json").read_text())
    for gone, left in (("granite33_2b", "mistral7b_v03"), ("mistral7b_v03", "granite33_2b")):
        assert r["judge_left_out"]["K1 without " + gone]["newcombe90"] == sec["S1_" + left]["newcombe90"]
    f = r["families"]["kappa_within_runs_on_failures"]    # no family mean uses the starred judge
    assert (f["same"]["pairs"], f["cross"]["pairs"]) == (3, 3 * 2 + 1)
    assert abs(r["agreement"]["auroc_strict_pass"]["phi4_mini"]["within_run"]["all"]["est"] - 0.5) < 0.05
    assert "phi4_mini*" in (tmp_path / "supp" / "supp_report.txt").read_text()


def test_one_judge_passes_and_the_rest_fail_in_three_ways(tmp_path):
    _A, inputs = build(tmp_path, {"mistral7b_v03": {"kind": "good", "seed": 1}, "phi4_mini": {"kind": "g3_fail"},
                                  "granite33_2b": {"kind": "good", "seed": 3, "missing": 0.01}})
    r = S.analyze(inputs)
    assert r["ensemble"] == ["mistral7b_v03"] and list(r["channels"]) == ["K1"] and r["judge_left_out"] == {}
    rec = r["reconciliation"]["raters"]
    assert rec["smollm2_1p7b"] == {"status": "no result file"}
    assert rec["phi4_mini"]["rows_scored"] == 0 and rec["granite33_2b"]["rows_without_score"] > 0
    assert "granite33_2b" not in r["agreement"]["raters"]


def test_no_judge_passes(tmp_path):
    _A, inputs = build(tmp_path, {"smollm2_1p7b": {"kind": "noise", "seed": 4}})
    r = S.analyze(inputs)
    assert r["ensemble"] == [] and r["channels"] == {} and "smollm2_1p7b" in r["agreement"]["raters"]
    assert "no judge passed C24's gates" in (tmp_path / "supp" / "supp_report.txt").read_text()


# ------------------------------------------------------------------------------------------ the freeze and the task
def test_freeze_holds_in_the_tree_and_refuses_a_changed_byte(tmp_path):
    assert S.freeze_problems() == []
    pins, untracked = S.N.pinned()
    for rel in (S.SELF_REL, S.PRESPEC, S.PRESPEC_SHA, S.N.PRESPEC, S.N.PORT, S.N.NEEDS_PY) + pins + untracked:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, tmp_path / rel)
    assert S.freeze_problems(tmp_path) == []
    for rel in (S.SELF_REL, S.PRESPEC, S.N.PORT, S.N.ANALYSIS):
        b = (tmp_path / rel).read_bytes()
        (tmp_path / rel).write_bytes(b[:-2] + bytes([b[-2] ^ 1]) + b[-1:])
        assert S.freeze_problems(tmp_path), rel
        (tmp_path / rel).write_bytes(b)


def test_task_entry_is_cpu5s_second_task():
    e = S.task_entry()
    tasks = json.loads((ROOT / "experiments/cpu_runner/launch5_tasks.json").read_text(encoding="ascii"))
    assert [t["id"] for t in tasks] == ["kjudge", "kjudge_supp"] and tasks[1] == e
    assert e["needs"][:3] == [S.SELF_REL, S.PRESPEC, S.PRESPEC_SHA] and len(e["needs"]) == len(set(e["needs"]))
    assert set(tasks[0]["needs"]) <= set(e["needs"])


@pytest.mark.parametrize("rel", [S.SELF_REL, S.PRESPEC, S.PRESPEC_SHA, S.FOLDER + "/tests/test_kjudge_supp.py"])
def test_public_file_rules(rel):
    b = (ROOT / rel).read_bytes()
    text = b.decode("ascii")
    assert b"\r" not in b
    if rel.endswith(".py"):
        assert not [i for i, x in enumerate(text.splitlines(), 1) if len(x) > 118]
        assert b.startswith(b"import sys; sys.dont_write_bytecode = True")
    banned = "|".join(("neur" + "ips", "ic" + "lr", "ic" + "ml", "tm" + "lr", "aar" + "av", "sh" + "ah\\b",
                       r"users[/\\]", r"(?<![\w%])[a-z]:[/\\][a-z]", "/ho" + "me/", r"\b\d{12}\b", "ar" + "n:aws",
                       r"\b(AKIA|ASIA)[0-9A-Z]{12,}", r"[\w.+-]+@[\w-]+\.[a-z]{2,}"))
    assert not re.search(banned, text, re.I)
