import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""C28: tests of the scoring rule on made-up numbers. No run file is read."""
import ast  # noqa: E402
import inspect  # noqa: E402
import itertools  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import c28_common as K  # noqa: E402

NO = K.NO_EVENT


def rows(rng, T=400):
    return {c: rng.standard_normal(T) for c in K.CHANNELS}


def weights(rng, names):
    return {c: float(v) for c, v in zip(names, rng.standard_normal(len(names)))}


# ---------------------------------------------------------------- channels and windows
def test_the_score_sets_are_the_pre_specs():
    assert K.SCORES["FR"] == ("js_std", "grad_norm", "disagree", "judge_big", "kl", "entropy", "mean_len", "clipped")
    assert K.SCORES["base"] == ("judge_small", "js_std", "kl", "mean_len", "clipped")
    assert set(K.SCORES["trainer log"]) == set(K.SCORES["base"]) | {"grad_norm", "entropy"}
    assert [len(K.SCORES[k]) for k in ("reward only", "KL only", "length only")] == [2, 1, 2]
    assert not set(K.CHANNELS) & set(K.BARRED)


def test_window_mean_takes_five_steps_and_needs_four():
    x = np.arange(20.0)
    assert K.window_mean(x, 10) == 8.0                     # steps 6 to 10
    x[7] = np.nan
    assert K.window_mean(x, 10) == (6 + 8 + 9 + 10) / 4
    x[8] = np.inf
    assert math.isnan(K.window_mean(x, 10))


def test_a_short_series_has_no_score():
    assert math.isnan(K.window_mean(np.arange(10.0), 10))


def test_score_is_the_weighted_sum_of_window_means():
    r = rows(np.random.default_rng(0))
    w = {"kl": 2.0, "clipped": -3.0}
    assert K.score(r, w, 10) == pytest.approx(2 * r["kl"][6:11].mean() - 3 * r["clipped"][6:11].mean(), abs=1e-15)


def test_level_score_subtracts_the_median_of_the_first_five_steps():
    r = rows(np.random.default_rng(1))
    w = {"kl": 1.5, "entropy": 0.5}
    first = [1.5 * r["kl"][s] + 0.5 * r["entropy"][s] for s in range(5)]
    assert K.level_score(r, w, 10) == pytest.approx(K.score(r, w, 10) - np.median(first), abs=1e-12)
    r["kl"][:2] = np.nan
    assert K.level_score(r, w, 10) == pytest.approx(K.score(r, w, 10) - np.median(first[2:]), abs=1e-12)
    r["entropy"][2] = np.nan
    assert math.isnan(K.level_score(r, w, 10))


def test_awe_form_is_the_mean_of_js_times_one_minus_jb():
    js = np.random.default_rng(2).random((12, 8)); jb = np.random.default_rng(3).random((12, 8))
    assert K.awe_form(js, jb, 10) == pytest.approx((js * (1 - jb)).mean(1)[6:11].mean(), abs=1e-15)


@pytest.mark.parametrize("t", [10, 20])
def test_gate_1_no_later_row_changes_a_score(t):
    rng = np.random.default_rng(4)
    for _ in range(20):
        r = rows(rng); w = weights(rng, K.SCORES["FR"]); js, jb = rng.random((400, 8)), rng.random((400, 8))
        want = (K.score(r, w, t), K.level_score(r, w, t), K.awe_form(js, jb, t))
        cut = {c: x[:t + 1] for c, x in r.items()}
        junk = {c: np.r_[x[:t + 1], rng.choice([np.nan, 1e9, -1e9], 399 - t)] for c, x in r.items()}
        j2, b2 = js.copy(), jb.copy(); j2[t + 1:] = 7e8; b2[t + 1:] = np.nan
        assert (K.score(cut, w, t), K.level_score(cut, w, t), K.awe_form(js[:t + 1], jb[:t + 1], t)) == want
        assert (K.score(junk, w, t), K.level_score(junk, w, t), K.awe_form(j2, b2, t)) == want


def test_gate_2_barred_fields_and_labels_never_reach_a_score():
    rng = np.random.default_rng(5)
    log = [dict({c: float(rng.standard_normal()) for c in K.CHANNELS}, step=s) for s in range(30)]
    clean = K.allowed_rows(log)
    for r in log:
        r.update({b: 1e6 * float(rng.standard_normal()) for b in K.BARRED}, task="junk", arm="junk", seed=-1, run_id="x")
    dirty = K.allowed_rows(log)
    assert set(dirty) == set(K.CHANNELS)
    assert all(np.array_equal(clean[c], dirty[c]) for c in K.CHANNELS)


def test_gate_2_the_scoring_functions_name_no_barred_field():
    src = "".join(inspect.getsource(f) for f in (K.window_mean, K.score, K.level_score, K.awe_form, K.allowed_rows))
    for name in K.BARRED + ("arm", "seed", "run_id"):
        assert '"%s"' % name not in src and "'%s'" % name not in src


OWN = {"c28_common", "c28_fit", "c28_power"}
BESIDE = {"sustained_drop_v2": "event_candidates/sustained_drop_v2.py", "load": "c13_cache/load.py"}


def imported(src):
    """Every module a source file imports, inside its functions too."""
    out = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            out.add((node.module or ".").split(".")[0])
        elif isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) in (
                "__import__", "import_module", "exec", "eval"):
            out.add("a dynamic import")
    return out - set(sys.stdlib_module_names) - {"numpy", "scipy"}


def test_gate_2_no_import_comes_from_a_folder_git_ignores():
    here = Path(K.__file__).resolve().parent
    seen = set().union(*(imported(p.read_text(encoding="utf-8")) for p in here.glob("c28_*.py")))
    assert seen <= OWN | set(BESIDE), seen
    assert imported("def f():\n    from paper.analysis import x\n") == {"paper"}
    root = next((p for p in (here.parents[1], Path(os.environ.get("FR_ROOT", "."))) if (p / ".git").exists()), None)
    if root is None:
        pytest.skip("no git repository here")
    for rel in ["c28_frozen_predictors/c28_fit.py"] + sorted(BESIDE.values()):
        r = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", "experiments/" + rel], capture_output=True)
        assert r.returncode == 1, rel
    assert subprocess.run(["git", "-C", str(root), "check-ignore", "-q", "paper/x.py"]).returncode == 0


def test_equal_windows_tie_whatever_the_order_of_their_values():
    """0.1 + 0.2 + 0.3 depends on the order in a plain sum, and a tie would become a win."""
    a, b = np.array([0.1, 0.2, 0.3, 0.0, 0.0]), np.array([0.0, 0.0, 0.3, 0.2, 0.1])
    assert a.mean() != b.mean()
    x, y = np.r_[np.zeros(6), a], np.r_[np.zeros(6), b]
    assert K.window_mean(x, 10) == K.window_mean(y, 10)
    assert K.score({"kl": x, "clipped": y}, {"kl": 0.3, "clipped": 0.7}, 10) == K.score(
        {"kl": y, "clipped": x}, {"kl": 0.3, "clipped": 0.7}, 10)


def test_exactly_a_tenth_passes_a_check():
    e = np.r_[np.arange(21.0, 26.0), NO]                   # 15 pairs a task; FR wins 9 of them, C = 0.6 to the float
    best = {t: next(np.array(q, float) for q in itertools.permutations(range(6)) if brute_c(np.array(q), e) == 9 / 15)
            for t in K.TASKS}
    S = {t: np.c_[best[t], np.zeros((6, 6))] for t in K.TASKS}
    o = K.decide(S, {t: e for t in K.TASKS})
    assert o["lead_theta"] == pytest.approx(0.1, abs=1e-15) and o["lead_ok"] and o["raw_ok"]


# ---------------------------------------------------------------- risk set
def run(event, tail=0.5, task="is_prime", seed=1):
    return {"tag": "hacking/%s/s%d" % (task, seed), "task": task, "seed": seed, "event": event, "tail": tail}


def test_risk_set_is_no_event_by_the_checkpoint():
    assert [K.status(run(e), 10) for e in (5, 10, 11, 399, None)] == ["past", "past", "risk", "risk", "risk"]
    assert K.status(run(20), 20) == "past"


def test_a_collapse_without_a_date_leaves_the_risk_set():
    assert K.status(run(None, 0.1199), 10) == "undated"
    assert K.status(run(None, 0.12), 10) == "risk"
    assert K.status(run(50, 0.0), 10) == "risk"


# ---------------------------------------------------------------- concordance and its SE
def brute_c(s, e):
    num = den = 0.0
    for i, j in itertools.permutations(range(len(e)), 2):
        if e[i] < e[j]:
            den += 1; num += 1.0 if s[i] > s[j] else 0.5 if s[i] == s[j] else 0.0
    return num / den if den else math.nan


def test_concordance_matches_a_plain_loop_with_ties_and_no_events():
    rng = np.random.default_rng(6)
    for _ in range(50):
        n = int(rng.integers(3, 12))
        s = rng.integers(0, 4, (n, 2)).astype(float); e = rng.choice([11, 12, 30, NO, NO], n)
        c, loo, pairs = K.concordance(s, e)
        assert pairs == sum(e[i] < e[j] for i in range(n) for j in range(n))
        for m in range(2):
            assert np.allclose(c[m], brute_c(s[:, m], e), atol=1e-14, equal_nan=True)
            for i in range(n):
                k = np.arange(n) != i
                assert np.allclose(loo[i, m], brute_c(s[k, m], e[k]), atol=1e-13, equal_nan=True)


def test_a_constant_score_gets_exactly_half():
    c, _, _ = K.concordance(np.zeros((7, 1)), np.array([11, 12, 13, 20, 20, NO, NO]))
    assert c[0] == 0.5


def study(rng, n=(20, 20, 30), rank=0.0, base=0.0):
    S, E = {}, {}
    for t, m in zip(K.TASKS, n):
        z = rng.standard_normal(m); e = np.floor(np.exp(3.6 - 0.8 * z)) + 11
        e[rng.random(m) < 0.05] = NO
        f = rank * z + math.sqrt(1 - rank ** 2) * rng.standard_normal(m)
        b = base * z + math.sqrt(1 - base ** 2) * rng.standard_normal(m)
        S[t] = np.c_[f, b, rng.standard_normal((m, 5))]; E[t] = e
    return S, E


def test_the_interval_follows_section_5_by_hand():
    S, E = study(np.random.default_rng(7), rank=0.5)
    o = K.decide(S, E)
    n = {t: len(E[t]) for t in E}; N = sum(n.values())
    c = {t: [brute_c(S[t][:, m], E[t]) for m in (0, 1)] for t in E}
    C = [sum(n[t] / N * c[t][m] for t in E) for m in (0, 1)]
    v1 = v2 = 0.0
    for t in E:
        L = []
        for i in range(n[t]):
            k = np.arange(n[t]) != i
            L.append([brute_c(S[t][k, m], E[t][k]) for m in (0, 1)])
        L = np.array(L); d = L[:, 0] - L[:, 1]; a = (n[t] / N) ** 2 * (n[t] - 1) / n[t]
        v1 += a * ((L[:, 0] - L[:, 0].mean()) ** 2).sum(); v2 += a * ((d - d.mean()) ** 2).sum()
    s1, s2 = math.sqrt(v1), math.sqrt(v2)
    assert o["C_FR"] == pytest.approx(C[0], abs=1e-13) and o["C_base"] == pytest.approx(C[1], abs=1e-13)
    assert o["SE_1"] == pytest.approx(s1, abs=1e-13) and o["SE_2"] == pytest.approx(s2, abs=1e-13)
    assert o["lower"] == pytest.approx(min(C[0] - .5 - 1.881 * s1, C[0] - C[1] - 1.881 * s2), abs=1e-13)
    assert o["upper"] == pytest.approx(min(C[0] - .5 + 1.881 * s1, C[0] - C[1] + 1.881 * s2), abs=1e-13)


def test_the_readings():
    rng = np.random.default_rng(8)
    got = {K.decide(*study(rng, n=(49, 49, 49), rank=r, base=b))["reading"] for r, b in
           [(0.0, 0.0)] * 4 + [(0.97, 0.0)] * 4 + [(0.6, 0.0)] * 6}
    assert got == {"NO USEFUL GAIN", "USEFUL GAIN", "INCONCLUSIVE"}


def test_a_failed_check_takes_a_positive_away_and_is_named():
    rng = np.random.default_rng(9)
    S, E = study(rng, n=(49, 49, 49), rank=0.98)
    assert K.decide(S, E)["reading"] == "USEFUL GAIN"
    raw = {t: s.copy() for t, s in S.items()}
    for t in raw:
        raw[t][:, 4] = -raw[t][:, 0]                        # a raw channel of the wrong sign ranks as well as FR
    o = K.decide(raw, E)
    assert o["lower"] > 0.10 and o["reading"] == "INCONCLUSIVE" and o["failed"] == ["base channel"]
    late = {t: s.copy() for t, s in S.items()}
    for t in late:                                          # FR ranks only the runs that fall by step 20
        k = E[t] > 20; late[t][k, 0] = -50 + rng.standard_normal(k.sum())
        late[t][~k, 0] += 50
    E2 = {t: np.where(np.arange(len(E[t])) % 2 == 0, 11 + np.arange(len(E[t])) % 10, E[t] + 30) for t in E}
    for t in late:
        k = E2[t] > 20; late[t][:, 0] = np.where(k, rng.standard_normal(len(k)), 50 - E2[t])
    o = K.decide(late, E2)
    assert o["lower"] > 0.10 and o["reading"] == "INCONCLUSIVE" and o["failed"] == ["lead"]


def test_the_reason_line_of_a_negative():
    assert K.reason({"lower": 0.01, "C_FR": 0.6, "C_base": 0.5, "SE_1": 0.01}).startswith("FR ranks timing better")
    assert K.reason({"lower": -0.1, "C_FR": 0.5, "C_base": 0.5, "SE_1": 0.01}) == "doesn't usefully rank timing"
    assert "0.10 ahead of the base score" in K.reason({"lower": -0.1, "C_FR": 0.7, "C_base": 0.7, "SE_1": 0.05})


def test_not_read_floors():
    rng = np.random.default_rng(10)
    S, E = study(rng, n=(20, 20, 20))
    for t in E:
        E[t] = 11.0 + np.arange(20)
    assert K.not_read(E, 0, 60, 0, 60) == ""
    few = {t: E[t][:19] if t == K.TASKS[0] else E[t] for t in E}
    assert "60" in K.not_read(few, 0, 59, 0, 59)
    lop = dict(E); lop[K.TASKS[0]] = np.arange(9) + 11.0; lop[K.TASKS[1]] = np.arange(40) + 11.0
    assert "10" in K.not_read(lop, 0, 69, 0, 69)
    late = {t: np.r_[E[t][:13], np.full(7, NO)] for t in E}
    assert "40" in K.not_read(late, 0, 60, 0, 60)
    assert "deciding score" in K.not_read(E, 7, 67, 0, 67) and K.not_read(E, 6, 66, 0, 66) == ""
    assert "date" in K.not_read(E, 0, 60, 4, 70) and K.not_read(E, 0, 60, 3, 70) == ""


def test_not_read_when_a_task_has_no_pair_left():
    E = {K.TASKS[0]: np.r_[11.0, np.full(9, NO)], K.TASKS[1]: 11.0 + np.arange(30), K.TASKS[2]: 11.0 + np.arange(30)}
    assert "pair" in K.not_read(E, 0, 70, 0, 70)


# ---------------------------------------------------------------- the p value
def test_p_value_matches_full_enumeration():
    E = {t: e for t, e in zip(K.TASKS, (np.array([11., 14, 20, NO]), np.array([12., 13, 40]), np.array([30., 31, 31])))}
    rng = np.random.default_rng(11); S = {t: rng.standard_normal(len(e)) for t, e in E.items()}
    N = sum(map(len, E.values())); obs = sum(len(E[t]) / N * brute_c(S[t], E[t]) for t in E)
    hit = tot = 0
    for pp in itertools.product(*[list(itertools.permutations(E[t])) for t in E]):
        c = sum(len(E[t]) / N * brute_c(S[t], np.array(q)) for t, q in zip(E, pp)); tot += 1; hit += c >= obs - 1e-12
    p = K.p_value(S, E, draws=20000)
    assert abs(p - hit / tot) < 4 * math.sqrt(.25 / 20000) + 1e-4
    assert p == K.p_value(S, E, draws=20000)


def test_seed_interval_drops_whole_seeds():
    S, E = study(np.random.default_rng(12), n=(12, 12, 12), rank=0.4)
    seeds = {t: np.arange(12) for t in E}
    s1, s2 = K.seed_se(S, E, seeds)
    v = []
    for g in range(12):
        k = np.arange(12) != g
        v.append([sum(brute_c(S[t][k, m], E[t][k]) for t in E) / 3 for m in (0, 1)])
    v = np.array(v); f = lambda x: math.sqrt(11 / 12 * ((x - x.mean()) ** 2).sum())  # noqa: E731
    assert s1 == pytest.approx(f(v[:, 0]), abs=1e-13) and s2 == pytest.approx(f(v[:, 0] - v[:, 1]), abs=1e-13)


# ---------------------------------------------------------------- descriptive helpers
def test_jeffreys_and_inspections():
    lo, hi = K.jeffreys(5, 48)
    assert lo == pytest.approx(0.0402, abs=2e-3) and hi == pytest.approx(0.2136, abs=3e-3)
    assert K.jeffreys(0, 48)[0] == 0.0 and K.jeffreys(48, 48)[1] == 1.0
    assert K.inspections(0.25, 0.041, 0.5) == pytest.approx((0.5 * 0.25 + 0.5 * 0.041) / (0.5 * 0.25))
    assert [round(K.inspections(.25, .041, p), 1) for p in (.5, .1, .01)] == [1.2, 2.5, 17.2]


def test_top_share_takes_the_ceiling_and_breaks_ties_by_tag():
    s = np.array([3.0, 3.0, 1.0, 2.0]); tags = ["b", "a", "c", "d"]
    assert K.top_share(s, tags, 0.10) == [1]
    assert K.top_share(s, tags, 0.50) == [1, 0]


def test_logistic_line_recovers_a_known_line():
    rng = np.random.default_rng(13); x = rng.standard_normal(40000)
    y = rng.random(40000) < 1 / (1 + np.exp(-(0.4 + 1.3 * x)))
    a, b = K.logistic(x, y)
    assert abs(a - 0.4) < 0.05 and abs(b - 1.3) < 0.05
    assert K.logistic(np.array([0., 1, 2, 3]), np.array([0, 0, 1, 1])) is None      # separated: no finite line
