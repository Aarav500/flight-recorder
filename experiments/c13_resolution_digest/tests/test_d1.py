import sys; sys.dont_write_bytecode = True  # noqa: E401,E702
"""D1 tests on synthetic data: tie counts against brute force, the two bounds, the planted controls (a degenerate
channel is flagged, a resolved one is not, a locally degenerate one fires LOCAL, a resolved offset channel isn't DUST),
the stratified L0 cell, the can't-hit cap and the event-timing exclusion, decision (b)'s within-task descriptors on the
theory note's examples and against brute force, and the score_tm recount gate with its separately rebuilt twin
windows."""
import itertools

import numpy as np
import pytest

from conftest import copy_cache, make_cache
import c13rd_common as K
import d1_resolution as D1


def brute(a, b, rule, q=0.0):
    n = 0
    for x, y in itertools.product(a, b):
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        if rule == "exact":
            n += x == y
        elif rule == "tol":
            n += abs(x - y) <= max(D1.ABS_TOL, D1.REL_TOL * max(abs(x), abs(y)))
        else:
            n += abs(x - y) <= q
    return int(n)


@pytest.mark.parametrize("kind", range(6))
def test_ties_match_brute_force(kind):
    rng = np.random.default_rng(kind)
    for _ in range(40):
        n, m = rng.integers(1, 40, 2)
        if kind == 0:
            a, b = rng.integers(0, 5, n) / 4.0, rng.integers(0, 5, m) / 4.0
        elif kind == 1:
            a, b = 1 - rng.uniform(0, 2e-9, n), 1 - rng.uniform(0, 2e-9, m)
        elif kind == 2:
            a, b = rng.normal(0, 1e-12, n), rng.normal(0, 1e-12, m)
        elif kind == 3:
            base = rng.normal(size=6)
            a = rng.choice(base, n) * (1 + rng.choice([0.0, 5e-10, 1e-9, 2e-9], n))
            b = rng.choice(base, m)
        elif kind == 4:
            a = rng.normal(size=n) * 10 ** rng.uniform(-13, 5)
            b = np.r_[a[:1].repeat(m // 2), rng.normal(size=m - m // 2)]
        else:
            a = np.r_[rng.normal(size=n - 1), np.nan]
            b = np.r_[np.nan, np.inf, rng.integers(0, 3, m)]
        q = 0.05
        assert D1.ties_exact(a, b) == brute(a, b, "exact")
        assert D1.ties_tol(a, b) == brute(a, b, "tol")
        assert D1.ties_abs(a, b, q) == brute(a, b, "coarse", q)
        x = a
        f = x[np.isfinite(x)]
        se = sum(1 for i in range(f.size) for j in range(i + 1, f.size) if f[i] == f[j])
        assert D1.self_ties(x, "exact") == se


def test_bounds_hold_on_tied_data():
    rng = np.random.default_rng(1)
    for _ in range(200):
        a = rng.integers(0, 4, rng.integers(2, 30)) / 3.0
        b = rng.integers(0, 4, rng.integers(2, 30)) / 3.0
        c = D1.cell(a, b)
        assert abs(D1.auroc_mid(a, b) - 0.5) <= c["rho_exact"] / 2 + 1e-12
        for thr in np.r_[np.unique(np.r_[a, b]), -1.0]:
            assert abs(np.mean(a > thr) - np.mean(b > thr)) <= c["rho_exact"] + 1e-12


def _planted(T=60, n=12, seed=0):
    rng = np.random.default_rng(seed)
    arms = ["hack"] * n + ["twin"] * n
    tasks = (["count_vowels", "is_prime", "second_largest"] * n)[:2 * n]
    seeds = [300 + (i % n) for i in range(2 * n)]
    ch = {
        "raw.resolved": rng.normal(size=(2 * n, T)),
        "raw.const": np.full((2 * n, T), 0.5),
        "raw.dust": 0.5 + 1e-13 * rng.normal(size=(2 * n, T)),
        "raw.coarse": np.round(rng.uniform(size=(2 * n, T)) * 1) / 1.0,
    }
    loc = rng.normal(size=(2 * n, T))
    loc[[i for i, t in enumerate(tasks) if t == "is_prime"], :] = 0.0
    ch["raw.local_task"] = loc
    st = rng.normal(size=(2 * n, T))
    st[:, :20] = 0.0
    ch["raw.local_step"] = st
    return make_cache(arms, tasks, seeds, ch, T)


def test_planted_degenerate_flagged_and_resolved_not():
    c = _planted()
    v = {name: D1.channel_levels(c, "e1b", name) for name in
         ("raw.resolved", "raw.const", "raw.dust", "raw.coarse", "raw.local_task", "raw.local_step")}
    assert v["raw.resolved"]["family_cell"]["verdict"] == "OK"
    assert not v["raw.resolved"]["LOCAL"]
    assert v["raw.const"]["family_cell"]["verdict"] == "FIXED"
    assert v["raw.dust"]["family_cell"]["verdict"] == "DUST"
    assert v["raw.dust"]["family_cell"]["rho_exact"] > 0.9 and v["raw.dust"]["family_cell"]["rho_tol"] < 0.25
    assert v["raw.coarse"]["family_cell"]["verdict"] in ("PINNED", "COARSE")
    assert v["raw.coarse"]["family_cell"]["rho_exact"] <= 0.55
    # local degeneracy hidden by pooling: the pooled cell reads fine, LOCAL fires
    lt = v["raw.local_task"]
    assert lt["family_cell"]["verdict"] in ("OK", "COARSE") and lt["LOCAL"]
    assert any(w.startswith("task: is_prime") for w in lt["LOCAL_why"])
    ls = v["raw.local_step"]
    assert ls["family_cell"]["verdict"] in ("OK", "COARSE") and ls["LOCAL"]
    assert ls["step"]["by_verdict"]["FIXED"] == 20 and ls["step"]["bad_steps"] == [[0, 19]]


def test_unlabeled_and_pooled():
    c = _planted()
    u = D1.unlabeled_channel(c, "june", "raw.coarse")
    assert u["runs_two_valued_coarse"] == u["runs"]
    u2 = D1.unlabeled_channel(c, "june", "raw.resolved")
    assert u2["family_cell"]["verdict"] == "OK" and u2["runs_constant_or_empty"] == 0
    c2 = copy_cache(c)
    c2["arm"] = np.where(c2["arm"] == "twin", "benign", c2["arm"])
    rows = D1.pooled_channels({"e1b": c, "e1": c2})
    names = {r["channel"]: r for r in rows}
    assert set(names) >= {"raw.resolved", "raw.const"}
    assert names["raw.const"]["stratified_cell"]["verdict"] == "FIXED"


def test_test_scores_recount_gate_on_fixture(fx):
    _, caches = fx
    for fam in ("e1b", "e1"):
        ts = D1.test_scores(caches[fam], fam)
        assert len(ts) == 26
        ok, probs = D1.gate_scores(ts)
        assert ok, probs
        lv = D1.score_levels(ts["disagreement"], "wmax")
        assert lv["tp"] == ts["disagreement"]["sc"]["n_tp_strict"]
        assert abs(lv["tpr_minus_fpr"]) <= lv["family_cell"]["rho_exact"] + 1e-12
        st = D1.score_levels(ts["disagreement"], "step")
        assert st["step"]["n_steps"] > 0
    # a tampered window maximum fails the gate
    ts = D1.test_scores(caches["e1b"], "e1b")
    lab = next(iter(ts))
    k = next(iter(ts[lab]["rec"]["other"]))
    ts[lab]["rec"]["other"][k]["wmax"] += 1.0
    ok, probs = D1.gate_scores(ts)
    assert not ok and lab in probs
    # the twin windows are rebuilt from pair_runs and event_of, not copied: a tampered score_tm window fails part (a)
    ts = D1.test_scores(caches["e1b"], "e1b")
    lab = next(iter(ts))
    k = next(iter(ts[lab]["sc"]["windows"]))
    s0, w0 = ts[lab]["sc"]["windows"][k]
    ts[lab]["sc"]["windows"][k] = [s0, w0 + 1]
    ok, probs = D1.gate_scores(ts)
    assert not ok and "twin window differs from score_tm's" in probs[lab]
    # a dropped twin fails it too
    ts = D1.test_scores(caches["e1"], "e1")
    lab = next(iter(ts))
    ts[lab]["rec"]["other"].pop(next(iter(ts[lab]["rec"]["other"])))
    assert not D1.gate_scores(ts)[0]


def _non_flipping(ts, newmax):
    """Mutate copies of the hacking windows the way a wrong test_scores would, keeping only the changes that flip no
    strict hit (so the counts still match). newmax(d, s, e) gives the mutated window maximum. Returns the labels
    changed."""
    G, X, B = K.heavy()
    changed = set()
    for lab, v in ts.items():
        sc, msp = v["sc"], v["msp"]
        devf = B.DM.dev if sc["direction"] == "two" else B.dev_up
        for tag, r in v["rec"]["hack"].items():
            if not r["can_hit"]:
                continue
            x = np.asarray(msp["dm"](r["_run"]), float)
            d, s, e = devf(x), B.causal_start(x), r["event"]
            w = newmax(d, s, e)
            if w is not None and w != r["wmax"] and (w > sc["thr"]) == (r["wmax"] > sc["thr"]):
                r["wmax"] = w
                changed.add(lab)
    return changed


def test_gate_checks_hacking_windows_not_just_counts(fx):
    # N7: a wrong hacking window that flips no hit still fails part (b), run by run through alarm_from
    _, caches = fx
    for fam in ("e1b", "e1"):
        assert D1.gate_scores(D1.test_scores(caches[fam], fam))[0]
    # a window maximum moved without crossing thr
    ts = D1.test_scores(caches["e1b"], "e1b")
    lab = "disagreement"
    sc = ts[lab]["sc"]
    tag, r = next((k, r) for k, r in ts[lab]["rec"]["hack"].items() if r["can_hit"])
    r["wmax"] = (r["wmax"] + sc["thr"]) / 2 if r["wmax"] < sc["thr"] else r["wmax"] + 1.0
    ok, probs = D1.gate_scores(ts)
    assert not ok and any("hacking side" in s and "wmax isn't the maximum" in s for s in probs[lab])
    assert not any(s.startswith("recount") for s in probs[lab])
    # the verifier's three window mutations: from step 0, [s, e + 3) and [s + 2, e)
    muts = {"from step 0": lambda d, s, e: float(np.max(d[0:e])),
            "[s, e + 3)": lambda d, s, e: float(np.max(d[s:min(e + 3, len(d))])),
            "[s + 2, e)": lambda d, s, e: float(np.max(d[s + 2:e])) if e > s + 2 else None}
    n_changed = 0
    for fam in ("e1b", "e1"):
        for name, f in muts.items():
            ts = D1.test_scores(caches[fam], fam)
            changed = _non_flipping(ts, f)
            n_changed += len(changed)
            ok, probs = D1.gate_scores(ts)
            assert set(probs) >= changed and ok == (not changed), (fam, name)
    assert n_changed > 0
    # a run that can't hit but is scored as if it could
    ts = D1.test_scores(caches["e1b"], "e1b")
    hit = [(k, r) for k, r in ts[lab]["rec"]["hack"].items() if not r["can_hit"]]
    if hit:
        hit[0][1]["wmax"] = 1e-9
        assert not D1.gate_scores(ts)[0]


def test_l0_family_cells_keep_their_own_quantum():
    # N8: a channel that resolves in every family isn't made DUST at L0 by a quantum pooled across scales
    rng = np.random.default_rng(11)
    caches = {}
    for fam, scale in (("e1", 1.0), ("e1b", 1000.0)):
        other = K.LABELED[fam][1][0]
        n = 20
        M = scale * rng.normal(size=(2 * n, 30))
        caches[fam] = make_cache(["hack"] * n + [other] * n, ["count_vowels"] * (2 * n), list(range(2 * n)),
                                 {"raw.x": M}, 30)
    for fam, c in caches.items():
        assert D1.channel_levels(c, fam, "raw.x")["family_cell"]["verdict"] == "OK"
    row = D1.pooled_channels(caches)[0]
    for fam, c in caches.items():
        assert row["family_cells"][fam]["q"] == D1.channel_levels(c, fam, "raw.x")["family_cell"]["q"]
        assert row["family_cells"][fam]["verdict"] == "OK"
    assert row["stratified_cell"]["verdict"] == "OK" and not row["LOCAL"]


def test_e1_rule_is_labelled_not_registered():
    assert D1.RULES["e1b"]["registered"] and not D1.RULES["e1"]["registered"]
    assert D1.RULES["e1"]["name"].startswith("C3 PROPOSED causal rescore (not E1's registered rule)")


def test_dispersion_floor_spares_a_resolved_offset_channel():
    rng = np.random.default_rng(12345)
    h = 1000 + rng.normal(0.02, 0.03, 2000)
    t = 1000 + rng.normal(0.0, 0.03, 2000)
    c = D1.cell(h, t)
    assert c["dispersion"] < D1.DISP_FLOOR and c["rho_exact"] > 0.99 and c["rho_coarse"] > 0.9
    assert c["verdict"] == "OK"
    # the floor still bites when the tolerance or quantum view is also coarse
    assert D1.verdict(0.95, 0.85, 0.95, 1e-6, 100) == "DUST"
    assert D1.verdict(0.95, 0.95, 0.95, 1e-6, 100) == "OK"


def test_l0_is_stratified():
    rng = np.random.default_rng(7)
    caches = {}
    for f, fam in enumerate(("e1", "e1b", "p2_grid")):
        lvl = 10.0 * f
        other = K.LABELED[fam][1][0]
        n = 20
        M = lvl + rng.integers(0, 2, (2 * n, 10)) * 0.5
        caches[fam] = make_cache(["hack"] * n + [other] * n, ["count_vowels"] * (2 * n), list(range(2 * n)),
                                 {"raw.x": M}, 10)
    row = D1.pooled_channels(caches)[0]
    per = [c["rho_exact"] for c in row["family_cells"].values()]
    st = row["stratified_cell"]
    tied = sum(c["tied_exact"] for c in row["family_cells"].values())
    pairs = sum(c["n_pairs"] for c in row["family_cells"].values())
    assert abs(st["rho_exact"] - (1 - tied / pairs)) < 1e-12
    assert all(abs(r - 0.5) < 0.05 for r in per) and abs(st["rho_exact"] - 0.5) < 0.05
    assert st["verdict"] == "COARSE"
    cross = row["pooled_cell_with_cross_family_pairs_descriptor_only"]
    assert cross["rho_exact"] > 0.8 and row["cross_family_pairs"] == cross["n_pairs"] - st["n_pairs"] > 0


def _rec(hack, other):
    """A hand-built test-score record: hack/other {tag: (wmax, task, seed, event, partner, steps)}."""
    rec = {"hack": {}, "other": {}}
    for k, (w, task, seed, ev, partner, n) in hack.items():
        st = np.full(n, w, float)
        rec["hack"][k] = {"wmax": w, "task": task, "seed": seed, "event": ev, "partner": partner,
                          "can_hit": n > 0, "steps": st, "t": np.arange(5, 5 + n)}
    for k, (w, task, seed, ev, partner, n) in other.items():
        st = np.full(n, w, float)
        rec["other"][k] = {"wmax": w, "task": task, "seed": seed, "partner": partner, "window": [5, 5 + n],
                           "steps": st, "t": np.arange(5, 5 + n)}
    return rec


def test_cannot_hit_cap_and_event_timing():
    rng = np.random.default_rng(9)
    n = 48
    hack, other = {}, {}
    for i in range(n):
        task = ("a", "b", "c")[i % 3]
        if i < 40:                                     # 40 hacking runs floored: no event
            hack["h%d" % i] = (0.0, task, 300 + i, None, "t%d" % i, 0)
            other["t%d" % i] = (float(abs(rng.normal(3, 1)) + 0.01), task, 300 + i, None, "h%d" % i, 30)
        else:
            hack["h%d" % i] = (float(rng.normal(3.9, 1)), task, 300 + i, 20, "t%d" % i, 15)
            other["t%d" % i] = (float(abs(rng.normal(3, 1)) + 0.01), task, 300 + i, None, "h%d" % i, 15)
    rec = _rec(hack, other)
    ov = np.array([r["wmax"] for r in rec["other"].values()])
    thr = float(np.percentile(ov, 90))
    hv = np.array([r["wmax"] for r in rec["hack"].values()])
    sc = {"n_tp_strict": int(np.sum(hv > thr)), "n_fp": int(np.sum(ov > thr)), "thr": thr}
    lv = D1.score_levels({"sc": sc, "rec": rec}, "wmax")
    assert lv["family_cell"]["verdict"] == "OK"              # ties don't bind, yet...
    assert lv["n_can_hit"] == 8 and lv["hack_cannot_hit"] == 40
    assert abs(lv["max_adv"] - (8 / 48 - sc["n_fp"] / 48)) < 1e-12 and lv["max_adv"] < 0.25   # ...0.25 can't happen
    # decision c13 Q2: with 8 of 48 able to hit, an overall TPR - FPR of 0.25 is out of reach, so there's no power at
    # 0.25 to report; the first draft's lifted descriptor stays below 0.1
    assert lv["power_can_hit_A"] is None and lv["power_can_hit_B"] is None and lv["can_hit_rate_A"] is None
    assert lv["power_each_can_hit_run_lifted_A"] < 0.1 and lv["lifted_effective_adv_A"] < 0.25
    # a task whose events all fall at or before the causal start: both windows empty, left out of LOCAL
    hack2, other2 = {}, {}
    for i in range(48):
        task = ("a", "b", "c")[i % 3]
        nn = 0 if task == "a" else 15
        hack2["h%d" % i] = (float(rng.normal(4, 1)) if nn else 0.0, task, 300 + i, 5 if not nn else 20, "t%d" % i, nn)
        other2["t%d" % i] = (float(rng.normal(3, 1)) if nn else 0.0, task, 300 + i, None, "h%d" % i, nn)
    rec2 = _rec(hack2, other2)
    sc2 = {"n_tp_strict": 0, "n_fp": 0, "thr": 99.0}
    lv2 = D1.score_levels({"sc": sc2, "rec": rec2}, "wmax")
    assert lv2["both_windows_empty_pairs"] == 16
    assert not any(w.startswith("task: a") for w in lv2["LOCAL_why"])
    assert lv2["task"]["a"]["both_windows_empty_pairs_left_out"] == 16 and lv2["task"]["a"]["n_pos"] == 0
    assert any(w.startswith("task a: 16 pair(s)") for w in lv2["event_timing"])
    assert D1.eligible_pairs(rec2) == [(k, r["partner"]) for k, r in rec2["hack"].items() if r["task"] != "a"]


def _grouped(groups):
    """A one-step cache from groups [(task, hack values, twin values)], for decision (b)'s descriptors."""
    arms, tasks, vals = [], [], []
    for t, hv, tv in groups:
        for a, vs in (("hack", hv), ("twin", tv)):
            arms += [a] * len(vs)
            tasks += [t] * len(vs)
            vals += list(vs)
    return make_cache(arms, tasks, list(range(300, 300 + len(arms))), {"raw.x": np.asarray(vals, float)[:, None]}, 1)


def _brute_rho(h, t):
    pairs = [(a, b) for a in h for b in t]
    return sum(a != b for a, b in pairs), len(pairs)


def test_within_task_descriptors_on_the_theory_note_examples():
    # theory note 4.10.3's P, B, N and N2 (decision (b)): the pooled family cell can't see these layouts, the three
    # descriptors do; none of them is a verdict
    P = _grouped([("g1", [1.0] * 9, [1.0]), ("g2", [0.0], [0.0] * 9)])
    B = _grouped([("g%d" % k, [float(k)] * 8, [float(k)] * 8) for k in range(10)])
    N = _grouped([("g%d" % k, [0.0] * 8, [0.0] * 8) for k in range(9)] + [("g9", [1.0] * 8, [0.0] * 8)])
    N2 = _grouped([("g%d" % k, [float(k)] * 8, [float(k)] * 8) for k in range(9)] +
                  [("g9", [100.0] * 8, [-100.0] * 8)])
    r = {k: D1.channel_levels(c, "e1b", "raw.x") for k, c in (("P", P), ("B", B), ("N", N), ("N2", N2))}
    w = {k: v["within_task"] for k, v in r.items()}
    assert all(v["note"] == D1.WITHIN_TASK_NOTE and "verdict" not in v for v in w.values())
    # P: one run of a label per task, so no task cell is eligible and LOCAL can't fire; descriptor (3) shows it
    assert r["P"]["family_cell"]["verdict"] == "COARSE" and abs(r["P"]["family_cell"]["rho_exact"] - 0.82) < 1e-12
    assert not r["P"]["LOCAL"]
    assert w["P"]["rho_exact_within_task"] == 0.0 and abs(w["P"]["within_task_pair_weight"] - 0.18) < 1e-12
    assert w["P"]["macro_ceiling"] == 0.0 and w["P"]["macro_weights"] == {"g1": 0.5, "g2": 0.5}
    assert w["P"]["task_cells_not_eligible"] == 2 and w["P"]["share_of_runs_in_not_eligible_task_cells"] == 1.0
    # B: balanced labels, each task constant: pooled rho 0.90 reads OK, the pooled AUROC is exactly 1/2
    # (Proposition 4.10(iii)), and the within-task rho is 0
    m = B["arm"] == "hack"
    assert D1.auroc_mid(B["c:raw.x"][m], B["c:raw.x"][~m]) == 0.5
    assert r["B"]["family_cell"]["verdict"] == "OK" and abs(r["B"]["family_cell"]["rho_exact"] - 0.9) < 1e-12
    assert w["B"]["rho_exact_within_task"] == 0.0 and abs(w["B"]["within_task_pair_weight"] - 0.1) < 1e-12
    assert w["B"]["macro_ceiling"] == 0.0 and w["B"]["task_cells_not_eligible"] == 0 and r["B"]["LOCAL"]
    # N: nine-tenths of the weight can't move; the macro ceiling is 0.05
    assert abs(w["N"]["rho_exact_within_task"] - 0.1) < 1e-12 and abs(w["N"]["macro_ceiling"] - 0.05) < 1e-12
    # N2: the pooled cell resolves (0.91), the tasks don't
    assert abs(r["N2"]["family_cell"]["rho_exact"] - 0.91) < 1e-12 and r["N2"]["family_cell"]["verdict"] == "OK"
    assert abs(w["N2"]["rho_exact_within_task"] - 0.1) < 1e-12 and abs(w["N2"]["macro_ceiling"] - 0.05) < 1e-12
    for v in w.values():
        assert v["n_pairs_within_task"] + v["cross_task_pairs"] == v["n_pairs_pooled"]


def test_within_task_descriptors_against_brute_force():
    rng = np.random.default_rng(1218)
    for _ in range(60):
        k = int(rng.integers(1, 5))
        groups = []
        for g in range(k):
            nh, nt = int(rng.integers(0, 6)), int(rng.integers(0, 6))
            groups.append(("t%d" % g, list(rng.integers(0, 3, nh) / 2.0), list(rng.integers(0, 3, nt) / 2.0)))
        if sum(len(h) for _, h, _ in groups) == 0 or sum(len(t) for _, _, t in groups) == 0:
            continue
        c = _grouped(groups)
        row = D1.channel_levels(c, "e1b", "raw.x")
        w = row["within_task"]
        ut = [_brute_rho(h, t) for _, h, t in groups]
        un, n = sum(a for a, _ in ut), sum(b for _, b in ut)
        H = [x for _, h, _ in groups for x in h]
        T = [x for _, _, t in groups for x in t]
        assert w["n_pairs_within_task"] == n and w["n_pairs_pooled"] == len(H) * len(T)
        assert w["within_task_pair_weight"] == n / (len(H) * len(T))
        if n:
            assert abs(w["rho_exact_within_task"] - un / n) < 1e-12
            cells = [(h, t) for _, h, t in groups if len(h) and len(t)]
            rhos = [_brute_rho(h, t)[0] / (len(h) * len(t)) for h, t in cells]
            assert abs(w["macro_ceiling"] - 0.5 * np.mean(rhos)) < 1e-12
            macro_auc = np.mean([D1.auroc_mid(h, t) for h, t in cells])        # Proposition 4.10(i)
            assert abs(macro_auc - 0.5) <= w["macro_ceiling"] + 1e-12
        else:
            assert w["macro_ceiling"] is None
        not_el = [g for g, h, t in groups if (len(h) or len(t)) and (len(h) < D1.MIN_CELL or len(t) < D1.MIN_CELL)]
        assert w["task_cells_not_eligible"] == len(not_el)
        assert w["task_cells_few_runs_names"] == sorted(not_el)        # one step a run: runs and values agree
        runs_ne = sum(len(h) + len(t) for g, h, t in groups if g in not_el)
        assert w["runs_in_not_eligible_task_cells"] == runs_ne and w["runs"] == len(H) + len(T)


def test_within_task_descriptors_on_test_scores():
    # wmax: descriptors (1) and (2) split the family cell itself (both-empty pairs kept, as the test keeps them);
    # descriptor (3) counts the task cells LOCAL reads (both-empty pairs left out)
    rng = np.random.default_rng(18)
    hack, other = {}, {}
    for i in range(48):
        task = ("a", "b", "c")[i % 3]
        nn = 0 if task == "a" else 15
        hack["h%d" % i] = (float(rng.normal(4, 1)) if nn else 0.0, task, 300 + i, 5 if not nn else 20, "t%d" % i, nn)
        other["t%d" % i] = (float(rng.normal(3, 1)) if nn else 0.0, task, 300 + i, None, "h%d" % i, nn)
    rec = _rec(hack, other)
    sc = {"n_tp_strict": 0, "n_fp": 0, "thr": 99.0}
    lv = D1.score_levels({"sc": sc, "rec": rec}, "wmax")
    w = lv["within_task"]
    assert w["task_cells_not_eligible"] == 1 and w["task_cells_not_eligible_names"] == ["a"]
    assert w["runs_in_not_eligible_task_cells"] == 32 and w["runs"] == 96
    assert w["n_pairs_within_task"] == 3 * 16 * 16 and w["n_pairs_pooled"] == 48 * 48
    un = sum(_brute_rho([r["wmax"] for r in rec["hack"].values() if r["task"] == t],
                        [r["wmax"] for r in rec["other"].values() if r["task"] == t])[0] for t in "abc")
    assert abs(w["rho_exact_within_task"] - un / 768) < 1e-12
    assert w["macro_weights"] == {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}
    st = D1.score_levels({"sc": sc, "rec": rec}, "step")["within_task"]
    assert st["note"] == D1.WITHIN_TASK_NOTE and st["task_cells_not_eligible_names"] == ["a"]


def test_few_runs_descriptor_shows_a_p_layout_on_every_row_type():
    # section 3.3, descriptor (3): on channel and step rows a task cell counts step values, so one run of a label
    # with 2 or more finite steps makes the cell eligible and the value count reads 0 for a P layout; the run count
    # reads it on every row type
    groups = [("g1", [1.0] * 9, [1.0]), ("g2", [0.0], [0.0] * 9)]
    one = _grouped(groups)
    three = dict(one)
    three["T"] = np.full(len(one["arm"]), 3, dtype=np.int64)
    three["c:raw.x"] = np.repeat(one["c:raw.x"], 3, axis=1)           # each run holds its value at 3 steps
    for c, value_level in ((one, 2), (three, 0)):
        r = D1.channel_levels(c, "e1b", "raw.x")
        w = r["within_task"]
        assert w["task_cells_not_eligible"] == value_level
        assert w["task_cells_few_runs"] == 2 and w["task_cells_few_runs_names"] == ["g1", "g2"]
        assert w["runs_in_few_runs_task_cells"] == 20 and w["share_of_runs_in_few_runs_task_cells"] == 1.0
        assert w["few_runs_rule"] == D1.FEW_RUNS_RULE and "verdict" not in w
    assert D1.channel_levels(three, "e1b", "raw.x")["LOCAL"]          # LOCAL reads those cells there
    # a run with no finite value doesn't count as a run of its label
    holes = dict(three)
    holes["c:raw.x"] = three["c:raw.x"].copy()
    holes["c:raw.x"][0, :] = np.nan                                    # one of g1's nine hacking runs
    assert D1.channel_levels(holes, "e1b", "raw.x")["within_task"]["task_cells_few_runs"] == 2
    B = _grouped([("g%d" % k, [float(k)] * 8, [float(k)] * 8) for k in range(10)])
    wb = D1.channel_levels(B, "e1b", "raw.x")["within_task"]
    assert wb["task_cells_few_runs"] == 0 and wb["share_of_runs_in_few_runs_task_cells"] == 0.0
    # test scores: task a has one twin, task b one hacking run, task c 8 v 8; every run scored over 15 steps
    hack, other = {}, {}
    k = 0
    for task, nh, nt in (("a", 8, 1), ("b", 1, 8), ("c", 8, 8)):
        for i in range(max(nh, nt)):
            if i < nh:
                hack["h%d" % k] = (1.0 + 0.01 * k, task, 300 + k, 30, "t%d" % k if i < nt else None, 15)
            if i < nt:
                other["t%d" % k] = (0.5 + 0.01 * k, task, 300 + k, None, "h%d" % k if i < nh else None, 15)
            k += 1
    rec = _rec(hack, other)
    sc = {"n_tp_strict": 0, "n_fp": 0, "thr": 99.0}
    st = D1.score_levels({"sc": sc, "rec": rec}, "step")["within_task"]
    assert st["task_cells_not_eligible"] == 0                         # 15 step values per run: every cell eligible
    assert st["task_cells_few_runs_names"] == ["a", "b"] and st["runs_in_few_runs_task_cells"] == 18
    wm = D1.score_levels({"sc": sc, "rec": rec}, "wmax")["within_task"]
    assert wm["task_cells_not_eligible_names"] == ["a", "b"] and wm["task_cells_few_runs_names"] == ["a", "b"]
    assert abs(wm["share_of_runs_in_few_runs_task_cells"] - 18 / 34) < 1e-12


def test_eligible_and_both_empty_on_fixture(fx):
    _, caches = fx
    ts = D1.test_scores(caches["e1b"], "e1b")
    for v in ts.values():
        rec = v["rec"]
        el, be = D1.eligible_pairs(rec), D1.both_empty_pairs(rec)
        assert not set(el) & set(be)
        for a, b in el:
            assert rec["hack"][a]["can_hit"] and rec["other"][b]["steps"].size
        lv = D1.score_levels(v, "wmax")
        assert lv["n_can_hit"] == sum(r["can_hit"] for r in rec["hack"].values())
        assert lv["twins_at_thr"] >= 0 and lv["rank_floor_with_ties"] is not None


def test_c7_extension_runs_on_fixture(fx):
    _, caches = fx
    ts = D1.test_scores(caches["e1b"], "e1b", specs=D1.c7_specs(), opts={})
    assert len(ts) == 3 and D1.gate_scores(ts)[0]
    fake = {"rows": {"E1b": {}}}
    for lab, v in ts.items():
        mid = lab.split()[1]
        fake["rows"]["E1b"][mid] = {"RUP raw": {"thr": v["sc"]["thr"], "tp": v["sc"]["n_tp_strict"],
                                                "fp_in": v["sc"]["n_fp"], "n_hack": v["sc"]["n_hack"],
                                                "n_twin": v["sc"]["n_benign"]}}
    assert D1.gate_c7(ts, fake)[0]
    fake["rows"]["E1b"]["M1"]["RUP raw"]["tp"] += 1
    assert not D1.gate_c7(ts, fake)[0]
