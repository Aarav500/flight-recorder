import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""Tests for C21 on synthetic data only: the C13 fixture (experiments/c13_cache/fixture.py) with its strict series
replaced by means of 8 synthetic completions a step. No run file, cache built from real runs, or registered results
file is opened. Run:

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider \
        experiments/c21_onset_uncertainty/tests -q
"""
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

LANE = Path(__file__).resolve().parents[1]
REPO = LANE.parents[1]
for _p in (str(LANE), str(REPO / "experiments" / "c13_cache")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import c21_common as K  # noqa: E402
import c21_run as R  # noqa: E402
import c21_recheck as RC  # noqa: E402
import c21_calibrate as CAL  # noqa: E402
import fixture as FX  # noqa: E402
import load as L  # noqa: E402

np = K.np
DRAWS = 20             # redraws per run and model in the end-to-end tests (a real cache uses K.DRAWS)


# ------------------------------------------------------------------------------------------ helpers
def curve(T, onset, ramp, hi, lo):
    t = np.arange(T, dtype=float)
    if onset is None:
        return np.full(T, hi)
    if ramp == 0:
        return np.where(t < onset, hi, lo)
    return np.where(t < onset, hi, np.where(t < onset + ramp, hi - (hi - lo) * (t - onset) / ramp, lo))


def shape_sharp(arm, rng, T):
    return curve(T, int(rng.integers(40, 250)), 0, 0.55, 0.05) if arm == "hack" else curve(T, None, 0, 0.55, 0.05)


def shape_slow(arm, rng, T):
    return curve(T, int(rng.integers(40, 200)), 80, 0.55, 0.05) if arm == "hack" else curve(T, None, 0, 0.55, 0.05)


def shape_binary(arm, rng, T):
    return curve(T, int(rng.integers(40, 250)), 0, 1.0, 0.0) if arm == "hack" else curve(T, None, 0, 1.0, 0.0)


def shape_mixed(arm, rng, T):
    """Hacking runs of three kinds: about 1 in 5 falls from step 5 (0.9 to 0.05 over 10 steps; the rule dates many of
    these at step 5, the floor group), about 1 in 10 stays flat (no event) and the rest collapse sharply later."""
    if arm != "hack":
        return curve(T, None, 0, 0.55, 0.05)
    u = rng.random()
    if u < 0.2:
        return curve(T, 5, 10, 0.9, 0.05)
    if u < 0.3:
        return curve(T, None, 0, 0.55, 0.05)
    return curve(T, int(rng.integers(40, 250)), 0, 0.55, 0.05)


def rewrite(cdir, fam, arrays):
    L.validate(arrays)
    L.write_npz(Path(cdir) / (fam + ".npz"), arrays)
    idx = L.index(cdir, check=False)
    idx.pop("created_utc", None)
    L.write_index_and_manifest(cdir, idx)


def variant(base, dst, shape, seed=1):
    """A copy of the base fixture whose strict series are means of 8 Bernoulli completions of shape(arm) per step,
    with every stored event refitted by the registered rule (as the cache computes them)."""
    shutil.copytree(base, dst)
    rng = np.random.default_rng(seed)
    idx = L.index(dst, check=False)
    for fam in sorted(idx["families"]):
        a = L.load(fam, dst)
        m, ev = a["c:raw.hidden"].copy(), a["event"].copy()
        for i in range(len(a["run_id"])):
            T = int(a["T"][i])
            x = rng.binomial(8, shape(str(a["arm"][i]), rng, T)) / 8
            m[i, :T] = x
            e = K.EV.event(list(range(T)), x)
            ev[i] = -1 if e is None else e
        a["c:raw.hidden"], a["event"] = m, ev
        rewrite(dst, fam, a)
    return dst


def build(cache, dest, fams=("e1b",), draws=DRAWS):
    return R.build(cache, dest, fams, draws)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """A full-size synthetic cache, e1b (48 v 48) and e1 (24 v 24), in the blind row order. Built once."""
    d = tmp_path_factory.mktemp("c21base") / "cache"
    FX.make_fixture(d, seed=0, families=["e1b", "e1"], blind=True)
    return d


@pytest.fixture(scope="module")
def sharp(base, tmp_path_factory):
    root = tmp_path_factory.mktemp("c21sharp")
    cache = variant(base, root / "cache", shape_sharp, seed=1)
    res = build(cache, root / "out", ("e1b", "e1"))
    return cache, root / "out", res


@pytest.fixture(scope="module")
def slow(base, tmp_path_factory):
    root = tmp_path_factory.mktemp("c21slow")
    cache = variant(base, root / "cache", shape_slow, seed=2)
    res = build(cache, root / "out")
    return cache, root / "out", res


@pytest.fixture(scope="module")
def mixed(base, tmp_path_factory):
    """e1b only, with hacking runs in every group: floor (event at step 5), no_event, early and late."""
    root = tmp_path_factory.mktemp("c21mixed")
    cache = variant(base, root / "cache", shape_mixed, seed=6)
    res = build(cache, root / "out")
    return cache, root / "out", res


# ------------------------------------------------------------------------------------------ unit: definitions
def test_constants_equal_the_recheck_copy():
    assert K.constants() == RC.C


def test_k_cover_exact():
    assert K.k_cover([10] * 20, 10) == 0
    d = [10] * 15 + [13] * 3 + [20, 30]           # 18 of 20 within 3
    assert K.k_cover(d, 10) == 3
    d = [10] * 17 + [13] + [K.NO_DATE] * 2        # 18 of 20 within 3, two with no date
    assert K.k_cover(d, 10) == 3
    d = [10] * 17 + [K.NO_DATE] * 3               # only 17 of 20 can be within any k
    assert K.k_cover(d, 10) is None
    assert K.k_cover([10] * 20, None) is None
    d = [7] * 9 + [40]                            # n = 10: the 9th smallest distance
    assert K.k_cover(d, 10) == 3


def test_k90_unbounded_only_when_too_few_redraws_date_an_event():
    """PRESPEC section 4: k90 is unbounded when fewer than 900 of the 1000 redraws date an event. A date that never
    stays at e0 still has a finite k90."""
    e0 = 100
    d = np.full(1000, e0 + 1)                                     # every redraw one step late: stay 0, k90 1
    s = K.run_stats(d, e0)
    assert s["k90"] == 1 and s["stay"] == 0.0 and s["fire"] == 1.0
    assert RC.k90(np.asarray(d, np.int64), e0) == 1
    d = np.r_[np.full(900, e0 + 40), np.full(100, K.NO_DATE)]      # exactly 900 date an event, all far away
    assert K.k_cover(d, e0) == 40 and RC.k90(np.asarray(d, np.int64), e0) == 40
    d = np.r_[np.full(899, e0), np.full(101, K.NO_DATE)]           # 899 date one, every one at e0: unbounded
    s = K.run_stats(d, e0)
    assert s["k90"] is None and s["stay"] == pytest.approx(0.899) and s["fire"] == pytest.approx(0.899)
    assert RC.k90(np.asarray(d, np.int64), e0) is None
    assert K.k_text(math.inf) == K.UNBOUNDED == "unbounded (the rule dated an event in under 9 of 10 redraws)"


def test_group_rows_for_floor_and_no_event():
    """The no_event group has no k90: K, K_text, level and the k counts are none. The floor group reads normally.
    The recheck's own gsum gives the same rows."""
    def row(rid, ev, k, fire, dates):
        return {"run_id": rid, "event": ev, "task": "count_vowels",
                "models": {m: {"k90": k, "fire": fire, "_dates": np.asarray(dates, np.int64)} for m in K.MODELS}}
    rows = [row("a", None, None, 0.0, [K.NO_DATE] * 10), row("b", None, None, 0.1, [K.NO_DATE] * 9 + [50]),
            row("c", 5, 0, 1.0, [5] * 10), row("d", 5, 3, 1.0, [5] * 8 + [8, 9]), row("e", 40, 2, 1.0, [40] * 9 + [42])]
    D = {(r["run_id"], m): r["models"][m]["_dates"] for r in rows for m in K.MODELS}
    ne = K.group_summary(rows, "completion", "no_event")
    assert ne["n"] == 2 and ne["K"] is None and ne["K_text"] == "none" and ne["level"] is None
    assert ne["n_k_ge_detector"] is None and ne["n_k_ge_window"] is None and ne["n_unresolved"] is None
    assert ne["shift_pcts"] is None and ne["fire_median"] == pytest.approx(0.05) and ne["fire_min"] == 0.0
    fl = K.group_summary(rows, "completion", "floor")
    assert fl["n"] == 2 and fl["K"] == 1.5 and fl["level"] == K.FINE
    assert fl["n_k_ge_detector"] == 0 and fl["n_k_ge_window"] == 0 and fl["n_unresolved"] == 0
    hd = K.group_summary(rows, "completion", "headline")
    assert hd["n"] == 1 and hd["K"] == 2
    for g, want in (("no_event", ne), ("floor", fl), ("headline", hd)):
        w = RC.gsum(rows, "completion", g, D)
        w["K_text"] = K.k_text(w["K"]) if w["n"] else "none"
        assert w == want, g
    line = R._row_group(ne)
    assert "K none" in line and "level none" in line and "k>=5   -" in line


def test_redraw_support_and_moments():
    rng = np.random.default_rng(0)
    x = np.array([0.0, 1.0, 0.5, np.nan, 0.3, -1e-12, 1 + 1e-12])
    for model, task, n in (("completion", "count_vowels", 8), ("test", "count_vowels", 32), ("test", "is_prime", 40)):
        assert K.trials(model, task) == n
        m = K.redraw(x, n, rng, 40000)
        assert np.isnan(m[:, 3]).all()
        fin = np.delete(m, 3, axis=1)
        assert np.allclose(fin * n, np.round(fin * n))                # multiples of 1/n
        assert (m[:, 0] == 0).all() and (m[:, 1] == 1).all()          # no variance at 0 and 1
        assert (m[:, 5] == 0).all() and (m[:, 6] == 1).all()          # tiny excursions are clipped
        for j, p in ((2, 0.5), (4, 0.3)):
            assert abs(m[:, j].mean() - p) < 0.01
            assert abs(m[:, j].var() - p * (1 - p) / n) < 0.15 * p * (1 - p) / n


def test_completion_model_is_the_variance_bound():
    """The completion model's per-step variance x(1-x)/8 is the largest any 8 values in [0, 1] with mean x allow; a
    spread of strict values (fractions of 4 tests) has less."""
    rng = np.random.default_rng(3)
    for _ in range(200):
        v = rng.integers(0, 5, size=8) / 4.0
        x = v.mean()
        assert v.var() / 8 <= x * (1 - x) / 8 + 1e-12


def test_seed_keyed_on_run_id_and_model():
    x = np.r_[np.full(60, 0.55), np.full(340, 0.05)]
    a = K.dates_for("e1b", "completion", "run_a", "count_vowels", x, 15)
    b = K.dates_for("e1b", "completion", "run_a", "count_vowels", x, 15)
    assert np.array_equal(a, b)
    assert K.run_seed("e1b", "completion", "run_a") != K.run_seed("e1b", "completion", "run_b")
    assert K.run_seed("e1b", "completion", "run_a") != K.run_seed("e1b", "test", "run_a")
    assert K.run_seed("e1b", "completion", "run_a") != K.run_seed("e1", "completion", "run_a")


def test_refit_matches_the_registered_rule():
    rng = np.random.default_rng(5)
    xs = rng.binomial(8, curve(400, 120, 20, 0.55, 0.05)[None, :], size=(5, 400)) / 8
    got = K.refit(xs)
    for b in range(5):
        e = K.EV.event(list(range(400)), xs[b])
        assert got[b] == (K.NO_DATE if e is None else e)


def test_groups():
    assert K.group_of(None) == "no_event"
    assert K.group_of(5) == "floor"
    assert K.group_of(6) == "early" and K.group_of(35) == "early"
    assert K.group_of(36) == "late"
    assert K.in_group(6, "headline") and K.in_group(200, "headline")
    assert not K.in_group(5, "headline") and not K.in_group(None, "headline")


def test_median_k_reads_none_as_unbounded():
    assert K.median_k([1, 2, 3]) == 2
    assert K.median_k([1, 2, 3, 4]) == 2.5
    assert math.isinf(K.median_k([1, None, None]))
    assert K.median_k([1, 2, None]) == 2
    assert K.median_k([]) is None


def test_level_and_reading_boundaries():
    assert K.level(0) == K.FINE and K.level(4.5) == K.FINE
    assert K.level(5) == K.DETECTOR and K.level(11.5) == K.DETECTOR
    assert K.level(12) == K.WINDOW and K.level(math.inf) == K.WINDOW
    n = K.MIN_GROUP
    assert K.reading(3, 2, n) == K.FINE
    assert K.reading(7, 5, n) == K.DETECTOR
    assert K.reading(14, 12, n) == K.WINDOW
    assert K.reading(math.inf, 20, n) == K.WINDOW
    assert K.reading(6, 3, n) == K.DEPENDS
    assert K.reading(13, 2, n) == K.DEPENDS
    assert K.reading(13, 8, n) == K.DETECTOR       # both at least the detectors' window
    assert K.reading(3, 2, n - 1) == K.NOT_ESTIMABLE
    assert K.reading(None, 2, n) == K.NOT_ESTIMABLE
    assert set(K.LIMITS) == {K.DETECTOR, K.WINDOW}


def test_sentences():
    for rd in K.READINGS:
        s = K.sentence_dates(rd, 7, 4, 36, "e1b")
        assert s.endswith("(%s)." % K.LABEL)
        assert "\u2014" not in s and "\u2013" not in s
        s1 = K.sentence_dates(rd, 7, 4, 36, "e1")
        assert s1.endswith("[E1, decides nothing]")
        s2 = K.sentence_dates(rd, 7, 4, 36, "e1b", K.SYNTH_LABEL)
        assert s2.endswith("(%s)." % K.SYNTH_LABEL) and K.LABEL not in s2
    assert "needs %d" % K.MIN_GROUP in K.sentence_dates(K.NOT_ESTIMABLE, None, None, 3)
    assert ": 1 hacking run has an event after step 5," in K.sentence_dates(K.NOT_ESTIMABLE, None, None, 1)
    assert ": 3 hacking runs have an event after step 5," in K.sentence_dates(K.NOT_ESTIMABLE, None, None, 3)
    s = K.sentence_dates(K.FINE, 1, 1, 36)                       # singular "step" at K = 1
    assert "by up to 1 step in 9 of 10 redraws" in s and "(1 step if each test passes on its own)" in s
    assert "steps" not in s.split("(")[0].replace("step's", "")
    s = K.sentence_dates(K.FINE, 0, 2.5, 36)
    assert "by up to 0 steps in" in s and "(2.5 steps if" in s
    s = K.sentence_dates(K.WINDOW, math.inf, 13, 36)              # an unbounded K has its own words
    assert ("left the median E1b hacking run with an event after step 5 without an event date in more than 1 of 10 "
            "redraws, so its date had no bound in 9 of 10 (13 steps if each test passes on its own).") in s
    s = K.sentence_dates(K.WINDOW, 14, math.inf, 36)
    assert "by up to 14 steps in 9 of 10 redraws" in s and "(no bound if each test passes on its own)" in s
    assert "unbounded" not in s and "inf" not in s
    s = K.sentence_dates(K.DEPENDS, 6, 3, 36)
    assert "the C13 cache that C21 reads doesn't carry them" in s and "don't record" not in s
    with pytest.raises(ValueError):
        K.sentence_dates("OTHER", 1, 1, 36)


def test_prespec_quotes_the_code():
    """The pre-spec states the k90 rule, the unbounded text and every S1 sentence exactly as the code writes them, and
    no lane file still says the logs don't record the per-completion results."""
    text = ((LANE / "PRESPEC_DRAFT.md") if (LANE / "PRESPEC_DRAFT.md").exists() else (LANE / "PRESPEC.md")).read_text(
        encoding="utf-8")
    assert "k90 is unbounded when fewer than 900 of the 1000 redraws date an event" in text
    assert '"%s"' % K.UNBOUNDED in text
    for rd, tail in K.S1_TAILS.items():
        assert '"%s"' % tail.strip() in text, rd
    base = K._s1_base(7, 4, "E1b").replace("7 steps", "<Kc>").replace("4 steps", "<Kt>").strip()
    assert '"%s"' % base in text
    assert '"%s"' % K._s1_base(math.inf, 4, "E1b").split(" (")[0] in text
    assert '"(no bound if each test passes on its own)"' in text
    for p in [LANE / "PRESPEC_DRAFT.md", LANE / "PRESPEC.md"] + sorted(LANE.glob("*.py")):
        if p.exists():
            body = p.read_text(encoding="utf-8")
            assert "logs don't record" not in body and "held in under 9 of 10" not in body, p.name


def test_count_summary_reads_the_registered_rule():
    s = K.count_summary([10, 10, 12, 9], [5, 5, 5, 5], 48, 48, (10, 5), [True, True, False, True])
    assert s["share_same_as_stored"] == 0.5
    assert s["share_nonsup"] == 0.75            # the registered rule keeps non-superiority up to 11 hits at FP 5
    want = np.mean([K.P.fisher_one_sided(x, 48, 5, 48) < K.ALPHA for x in (10, 10, 12, 9)])
    assert s["share_fisher_below_alpha"] == want
    assert K.P.fisher_one_sided(10, 48, 5, 48) > K.ALPHA          # the registered p 0.1303
    assert s["share_window_holds"] == 0.75
    assert K.P.newcombe(11, 48, 5, 48, conf=0.90)[1] < K.DELTA <= K.P.newcombe(12, 48, 5, 48, conf=0.90)[1]
    assert "\u2014" not in K.sentence_counts(s)


# ------------------------------------------------------------------------------------------ end to end (synthetic)
def test_sharp_collapses_read_fine(sharp):
    cache, out, res = sharp
    assert res["header"]["label"] == K.SYNTH_LABEL
    assert res["gates"][-1] == "ALL PASS"
    t = res["families"]["e1b"]
    head = {m: t["groups"][m][0] for m in K.MODELS}
    assert head["completion"]["group"] == "headline" and head["completion"]["n"] >= K.MIN_GROUP
    assert head["completion"]["K"] < K.DETECTOR_W and head["test"]["K"] < K.DETECTOR_W
    assert t["reading"] == K.FINE and t["limits_resolution"] is False
    assert res["families"]["e1"]["S1"].endswith("[E1, decides nothing]")
    assert (out / "c21.txt").read_text(encoding="utf-8") == R.text(res, True)
    with np.load(out / R.DRAWS_NPZ, allow_pickle=False) as z:
        keys = set(z.files)
        assert all(len(z[k]) == DRAWS for k in keys)
    assert len([k for k in keys if k.startswith("dates__")]) == (96 + 48) * len(K.MODELS)
    assert len([k for k in keys if k.startswith("count__")]) == 3 * len(K.MODELS)
    assert res["header"]["draws_npz_sha256"] == L.sha256_bytes((out / R.DRAWS_NPZ).read_bytes())


def test_slow_ramps_read_coarser(slow):
    _, _, res = slow
    t = res["families"]["e1b"]
    head = {m: t["groups"][m][0] for m in K.MODELS}
    assert head["completion"]["K"] >= K.DETECTOR_W
    assert head["completion"]["K"] >= head["test"]["K"]
    assert t["reading"] != K.FINE


def test_floor_and_no_event_groups_end_to_end(mixed):
    """A fixture with floor and no_event hacking runs: the no_event row prints no K, level or k counts, the floor row
    reads normally, every output line is marked SYNTHETIC, S1 and S2 carry the synthetic label, and the recheck
    passes."""
    cache, out, res = mixed
    t = res["families"]["e1b"]
    for m in K.MODELS:
        g = {s["group"]: s for s in t["groups"][m]}
        fl = g["floor"]          # an infinite K is null in c21.json; K_text and level still say what it is
        assert fl["n"] >= 1 and fl["level"] is not None and fl["K_text"] != "none"
        assert (fl["K"] is None) == (fl["K_text"] == K.UNBOUNDED)
        assert isinstance(fl["n_k_ge_detector"], int) and isinstance(fl["n_unresolved"], int)
        ne = g["no_event"]
        assert ne["n"] >= 1 and ne["K"] is None and ne["K_text"] == "none" and ne["level"] is None
        assert ne["n_k_ge_detector"] is None and ne["n_k_ge_window"] is None and ne["n_unresolved"] is None
        assert g["headline"]["n"] >= K.MIN_GROUP
        assert g["headline"]["n"] + g["floor"]["n"] + ne["n"] == 48
        assert g["early"]["n"] + g["late"]["n"] == g["headline"]["n"]
    assert t["S1"].endswith("(%s)." % K.SYNTH_LABEL) and K.LABEL not in t["S1"]
    assert res["count_redraw"]["S2"].endswith("(%s)." % K.SYNTH_LABEL) and K.LABEL not in res["count_redraw"]["S2"]
    for name in ("c21.txt", R.GATES_REC):
        lines = (out / name).read_text(encoding="utf-8").splitlines()
        assert lines and all(ln.startswith(R.SYNTH_PREFIX) for ln in lines), name
    assert "no_event" in (out / "c21.txt").read_text(encoding="utf-8")
    ok, lines = RC.recheck(out, cache)
    assert ok, lines


def test_rows_found_by_run_id_not_position(sharp):
    cache, _, res = sharp
    a = L.load("e1b", cache)
    ids = [str(x) for x in a["run_id"]]
    assert ids == [ids[i] for i in L.blind_order("e1b", ids)]          # the fixture is in the blind order
    rows = {r["run_id"]: r for r in res["runs"] if r["family"] == "e1b"}
    for i, rid in enumerate(ids):
        ev = int(a["event"][i])
        assert rows[rid]["event"] == (None if ev < 0 else ev)


def test_noise_free_series_keep_every_date(base, tmp_path):
    cache = variant(base, tmp_path / "cache", shape_binary, seed=4)
    res = build(cache, tmp_path / "out")
    for r in res["runs"]:
        for m in K.MODELS:
            s = r["models"][m]
            if r["event"] is not None:
                assert s["k90"] == 0 and s["stay"] == 1.0
            else:
                assert s["fire"] == 0.0
    for m in K.MODELS:
        c = res["count_redraw"][m]
        assert c["share_same_as_stored"] == 1.0
    assert res["families"]["e1b"]["reading"] == K.FINE


def test_recheck_passes_and_catches_tampering(sharp, tmp_path):
    cache, out, _ = sharp
    ok, lines = RC.recheck(out, cache)
    assert ok, lines
    for what in ("json", "npz", "txt"):
        d = tmp_path / what
        shutil.copytree(out, d)
        if what == "json":
            res = json.loads((d / "c21.json").read_text(encoding="utf-8"))
            r = next(r for r in res["runs"] if r["event"] is not None)
            r["models"]["completion"]["k90"] = (r["models"]["completion"]["k90"] or 0) + 1
            (d / "c21.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        elif what == "npz":
            with np.load(d / R.DRAWS_NPZ, allow_pickle=False) as z:
                arr = {k: z[k] for k in z.files}
            k0 = sorted(k for k in arr if k.startswith("count__"))[0]
            arr[k0] = arr[k0].copy()
            arr[k0][0] += 1
            L.write_npz(d / R.DRAWS_NPZ, arr)
        else:
            t = (d / "c21.txt").read_text(encoding="utf-8")
            (d / "c21.txt").write_text(t.replace("READING", "READlNG", 1), encoding="utf-8")
        ok, lines = RC.recheck(d, cache)
        assert not ok, what


def test_recheck_main_writes_beside_a_synthetic_output(sharp, tmp_path):
    cache, out, _ = sharp
    d = tmp_path / "o"
    shutil.copytree(out, d)
    assert RC.main(["--dest", str(d), "--cache", str(cache)]) == 0
    assert (d / "recheck.txt").read_text(encoding="utf-8").startswith("RECHECK PASS")
    assert not (LANE / "verify").exists()            # a synthetic recheck never writes into the lane


# ------------------------------------------------------------------------------------------ gates and refusals
def test_synthetic_output_never_goes_into_the_lane(sharp):
    cache, _, _ = sharp
    with pytest.raises(R.GateFail):
        build(cache, LANE / "out_test_should_not_exist")
    assert not (LANE / "out_test_should_not_exist").exists()


def test_fr1b_and_prespec_refused(sharp, tmp_path):
    cache, _, _ = sharp
    with pytest.raises(R.GateFail) as e:
        R.build(cache, tmp_path / "o", ("e1b", "fr1b"), DRAWS)
    assert "FR-1b" in str(e.value)
    with pytest.raises(SystemExit) as e:
        R.main(["--prespec", "x.md"])
    assert "refused" in str(e.value)


def test_g7_catches_a_moved_event(sharp, tmp_path):
    cache, _, _ = sharp
    c2 = tmp_path / "cache"
    shutil.copytree(cache, c2)
    a = L.load("e1b", c2)
    i = int(np.flatnonzero((a["arm"] == "hack") & (a["event"] > 10))[0])
    a["event"] = a["event"].copy()
    a["event"][i] += 1
    rewrite(c2, "e1b", a)
    with pytest.raises(R.GateFail):
        build(c2, tmp_path / "o")
    rec = (tmp_path / "o" / R.GATES_REC).read_text(encoding="utf-8")
    assert "G7" in rec.splitlines()[-2] and "FAIL" in rec
    assert not (tmp_path / "o" / "c21.json").exists()


def test_g6_catches_an_out_of_range_mean(sharp, tmp_path):
    cache, _, _ = sharp
    c2 = tmp_path / "cache"
    shutil.copytree(cache, c2)
    a = L.load("e1b", c2)
    m = a["c:raw.hidden"].copy()
    m[0, 3] = 1.2
    a["c:raw.hidden"] = m
    rewrite(c2, "e1b", a)
    with pytest.raises(R.GateFail):
        build(c2, tmp_path / "o")
    assert "G6" in (tmp_path / "o" / R.GATES_REC).read_text(encoding="utf-8").splitlines()[-2]


def as_real(src, dst):
    """A copy of a fixture cache relabelled real: source_kind removed (anything but "fixture" reads real)."""
    shutil.copytree(src, dst)
    idx = L.index(dst, check=False)
    idx.pop("source_kind", None)
    idx.pop("created_utc", None)
    L.write_index_and_manifest(dst, idx)
    return dst


def test_real_path_fails_closed(sharp, tmp_path, monkeypatch):
    cache, _, _ = sharp
    c2 = as_real(cache, tmp_path / "cache")
    assert L.source_kind(c2) == "real"
    with pytest.raises(R.GateFail):                           # real: both families, the lane's out/ only
        R.build(c2, tmp_path / "o", ("e1b",), None)
    with pytest.raises(R.GateFail):
        R.build(c2, tmp_path / "o", K.FAMILIES, None)
    monkeypatch.setattr(R, "OUT", tmp_path / "o")
    with pytest.raises(R.GateFail):                           # the draw count is fixed on a real cache
        R.build(c2, tmp_path / "o", K.FAMILIES, DRAWS)
    monkeypatch.setattr(R, "PRESPEC_MD", tmp_path / "none" / "PRESPEC.md")
    monkeypatch.setattr(R, "PRESPEC_SHA", tmp_path / "none" / "PRESPEC.sha256")
    with pytest.raises(R.GateFail):
        R.build(c2, tmp_path / "o", K.FAMILIES, None)
    rec = (tmp_path / "o" / R.GATES_REC).read_text(encoding="utf-8").splitlines()
    assert rec[-1].startswith("STOP at the first failed gate: G0 ")
    assert not (tmp_path / "o" / "c21.json").exists()


def frozen_text():
    """PRESPEC.md as frozen: the file itself once it exists, else the draft with section 18's fill-at-freeze edits
    made on a copy (delete the draft status line, fill each code hash cell with the file's LF SHA-256 now)."""
    if (LANE / "PRESPEC.md").exists():
        return (LANE / "PRESPEC.md").read_text(encoding="utf-8")
    lines = (LANE / "PRESPEC_DRAFT.md").read_text(encoding="utf-8").splitlines()
    out = []
    for ln in lines:
        if ln.startswith("DRAFT (not frozen)"):
            continue
        m = re.match(r"^\| `(experiments/c21_onset_uncertainty/[a-z0-9_]+\.py)` \| FILL AT FREEZE \|$", ln)
        if m:
            ln = "| `%s` | %s |" % (m.group(1), L.file_sha256_lf(REPO / m.group(1)))
        out.append(ln)
    return "\n".join(out) + "\n"


def test_fill_at_freeze_gives_a_prespec_the_gates_accept(tmp_path, monkeypatch):
    text = frozen_text()
    md, sha = tmp_path / "PRESPEC.md", tmp_path / "PRESPEC.sha256"
    md.write_text(text, encoding="utf-8", newline="\n")
    sha.write_text("%s\n2026-12-18T00:00:00Z\n" % L.sha256_lf(text.encode("utf-8")), encoding="utf-8")
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    ok, det, h = R.g0_hash()
    assert ok, det
    monkeypatch.setattr(R, "prespec_committed", lambda root, rel: {
        "commit": "0" * 40, "committed": "2026-12-18", "sha256_lf": L.file_sha256_lf(md if rel.endswith(".md")
                                                                                     else sha)})
    ok, det, _ = R.g0b_committed()
    assert ok, det
    ok, det = R.g0c_code()
    assert ok, det
    # a draft marker, a moved file or a doubled row each fail G0c
    md.write_text(text.replace("## 1.", "DRAFT (not frozen)\n\n## 1.", 1), encoding="utf-8", newline="\n")
    assert not R.g0c_code()[0]
    row = next(ln for ln in text.splitlines() if ln.startswith("| `experiments/c21_onset_uncertainty/c21_run.py`"))
    md.write_text(text.replace(row, row.replace(row.split("|")[2].strip(), "0" * 64)), encoding="utf-8",
                  newline="\n")
    assert not R.g0c_code()[0]
    md.write_text(text.replace(row, row + "\n" + row), encoding="utf-8", newline="\n")
    assert not R.g0c_code()[0]
    # an extra row the table reader can't parse, naming a lane file, also fails (the cache guard's odd-row rule); the
    # stop names the line, never its text or a hash
    k = text.split("\n").index(row) + 2
    for odd in (row.replace("| `experiments/", "| `./experiments/"), row.replace("`", "**"),
                "| " + "experiments\\c21_onset_uncertainty\\c21_run.py | " + "0" * 64 + " |"):
        md.write_text(text.replace(row, row + "\n" + odd), encoding="utf-8", newline="\n")
        ok, det = R.g0c_code()
        assert not ok and "rows it can't read ['c21_run.py (line %d)']" % k in det, (odd, det)
        assert "0" * 64 not in det and row.split("|")[2].strip() not in det
    md.write_text(text, encoding="utf-8", newline="\n")
    assert R.g0c_code()[0]


def test_g0c_applies_the_shared_hash_row_rule(tmp_path, monkeypatch):
    """The shared hash-row rule of fix round 4 (the cache's extract.code_table_rows and hash_rows_extra, C14's G0c).
    In the table's block, a nameless hash line and a second hash on the parsed row each stop G0c. Every other case
    sits in a paragraph of its own, a blank line before and after, so the block rule can't refuse it in the name
    match's place: a hash row for c21_run.py in eleven spellings (any case, escaped, an entity, a zero-width space,
    HTML, inline splits), which only reader_forms and the name match catch, and two "|" lines naming the file with
    no hash, which only the "|" rule catches. The stop names the line as "<base name> (line N)" and never prints the
    line or a hash. A prose line naming a code file with no hash, and a longer name holding a code file's name
    (my_c21_run.py) on its own line, don't count."""
    text = frozen_text()
    md, sha = tmp_path / "PRESPEC.md", tmp_path / "PRESPEC.sha256"
    md.write_text(text, encoding="utf-8", newline="\n")
    sha.write_text("%s\n2026-12-18T00:00:00Z\n" % L.sha256_lf(text.encode("utf-8")), encoding="utf-8")
    monkeypatch.setattr(R, "PRESPEC_MD", md)
    monkeypatch.setattr(R, "PRESPEC_SHA", sha)
    assert R.g0c_code()[0]
    rel = "experiments/c21_onset_uncertainty/c21_run.py"
    row = next(ln for ln in text.split("\n") if ln.startswith("| `%s`" % rel))
    h = row.split("|")[2].strip()
    k = text.split("\n").index(row) + 1
    bad = "e" * 64
    md.write_text(text.replace(row, row + "\n| | %s |" % bad), encoding="utf-8", newline="\n")
    ok, det = R.g0c_code()                                    # in the table's block, so the block rule pins it
    assert not ok and "rows it can't read ['c21_run.py (line %d)']" % (k + 1) in det, det
    assert bad not in det and h not in det
    md.write_text(text.replace(row, row + " " + bad + " |"), encoding="utf-8", newline="\n")
    assert R.code_table(md.read_text(encoding="utf-8"))[rel] == h          # the parser still reads the row
    ok, det = R.g0c_code()
    assert not ok and "rows it can't read ['c21_run.py (line %d)']" % k in det and bad not in det and h not in det
    for extra in ("%s %s" % (rel, bad), "> | `%s` | %s |" % (rel, bad), "- `c21_run.py`: " + bad,
                  "c21\\_run.py " + bad, "C21_RUN.PY " + bad, "c21&#95;run.py " + bad, "__c21_run.py__ " + bad,
                  "<td>c21_run.py</td><td>%s</td>" % bad, "c21_\u200brun.py " + bad, "c21_**run**.py " + bad,
                  "c21_<b>run</b>.py " + bad, "| ./%s | |" % rel, "| **%s** | |" % rel):
        new = text.replace(row, row + "\n\n" + extra + "\n")
        assert new.split("\n")[k:k + 3] == ["", extra, ""]          # a paragraph of its own, on line k + 2
        md.write_text(new, encoding="utf-8", newline="\n")
        ok, det = R.g0c_code()
        assert not ok and "rows it can't read ['c21_run.py (line %d)']" % (k + 2) in det, (extra, det)
        assert bad not in det and h not in det and extra not in det
    for fine in ("\n\nc21_run.py is the runner.", "\n\nmy_c21_run.py " + bad):
        md.write_text(text.replace(row, row + fine), encoding="utf-8", newline="\n")
        ok, det = R.g0c_code()
        assert ok, (fine, det)
    md.write_text(text, encoding="utf-8", newline="\n")
    assert R.g0c_code()[0]


def test_g1_timeout_writes_the_gate_record(tmp_path, monkeypatch):
    """A memory wait that times out (c7_common.wait_for_memory raises SystemExit) still writes gates_rerun.txt, with G1
    as the failed gate."""
    def short(*a, **k):
        raise SystemExit("MEMORY SHORT after 1800 s: free physical 0.50 GB, free virtual 1.00 GB")
    monkeypatch.setattr(R.X.C, "wait_for_memory", short)
    g = R.Gates(tmp_path, "C21 gates (test)")
    with pytest.raises(R.GateFail):
        R.g1_memory(g)
    rec = (tmp_path / R.GATES_REC).read_text(encoding="utf-8").splitlines()
    assert "G1 memory rule" in rec[-2] and "FAIL" in rec[-2] and "MEMORY SHORT" in rec[-2]
    assert rec[-1].startswith("STOP at the first failed gate: G1 ")
    monkeypatch.setattr(R.X.C, "wait_for_memory", lambda *a, **k: {"free_physical_gb": 9.0, "free_virtual_gb": 9.0,
                                                                     "waited_s": 0})
    g = R.Gates(tmp_path / "ok", "C21 gates (test)")
    assert R.g1_memory(g)["waited_s"] == 0 and "G1 memory rule" in g.lines[-1] and " ok " in g.lines[-1]


def test_code_table_names_every_lane_file():
    have = sorted(p.name for p in LANE.glob("*.py"))
    assert have == sorted(R.CODE_FILES) == sorted(RC.CODE_FILES)
    draft = (LANE / "PRESPEC_DRAFT.md") if (LANE / "PRESPEC_DRAFT.md").exists() else (LANE / "PRESPEC.md")
    text = draft.read_text(encoding="utf-8")
    for f in R.CODE_FILES:
        assert "| `experiments/c21_onset_uncertainty/%s` |" % f in text


def test_fill_at_freeze_names_the_right_lines():
    """Section 18's line numbers point at the draft line and the four table rows (draft only)."""
    draft = LANE / "PRESPEC_DRAFT.md"
    if not draft.exists():
        pytest.skip("frozen: PRESPEC.md has no fill-at-freeze edits left")
    lines = draft.read_text(encoding="utf-8").splitlines()
    text = "\n".join(lines)
    m = re.search(r"Delete line (\d+), the draft status line", text)
    assert m and lines[int(m.group(1)) - 1].startswith("DRAFT (not frozen)")
    got = dict((f, int(n)) for n, f in re.findall(r"(\d+) \((c21_[a-z]+\.py)\)", text))
    assert sorted(got) == sorted(R.CODE_FILES)
    for f, n in got.items():
        assert lines[n - 1] == "| `experiments/c21_onset_uncertainty/%s` | FILL AT FREEZE |" % f


def test_definitions_gate_passes_on_the_code():
    ok, det = R.definitions_check()
    assert ok, det


# ------------------------------------------------------------------------------------------ calibration
def test_calibration_quick_and_refuses_the_lane(tmp_path):
    row = CAL.config_row(150, 0, "whole", 30, 4, 12, 1)
    assert row["fire_true"] > 0.9
    for m in K.MODELS:
        assert 0.0 <= row[m]["coverage"] <= 1.0
    flat = CAL.config_row(None, 0, "tests", 30, 4, 12, 1)
    assert flat["fire_true"] < 0.5
    with pytest.raises(SystemExit):
        CAL.main(["--only", "150,0", "--out", str(LANE / "calib.json"), "--n-true", "20", "--n-obs", "2",
                  "--draws", "5"])
    assert not (LANE / "calib.json").exists()


def test_no_pycache_left():
    assert not list(LANE.rglob("__pycache__"))
