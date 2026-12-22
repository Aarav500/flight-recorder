import sys; sys.dont_write_bytecode = True  # noqa: E401,E702  first statement: leave no __pycache__ anywhere
"""C19 tests. Synthetic only: every dataset comes from experiments/c13_cache/fixture.py; no run file is read.

    PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 python -X utf8 -B -m pytest -p no:cacheprovider -q \
        experiments/c19_protocol_tests/tests

What they assert (PRESPEC.md section 8). One full blinded study on fixture seed 0 (24 runs) feeds the per-cell
tests: every fault cell the designer predicted caught is rejected by the check meant for it (and by the part of it
meant for it); every valid control passes every check; the cells predicted to miss are reported with their counts;
verdicts.json holds no variant name on the full suite; the key isn't read before the verdicts are committed (an
audit-hook file guard). Also: check 1 reads soft static hits and the proxy as REVIEW, not FAIL; F is the smallest
per-cell share over every listed cell, and over the class as first written; the conventional reproduction comparison
behaves as stated; C19's evaluation reproduces score_tm; the frozen future-prefix harness self-check holds and C19's
eligible score is the harness's; the phase-B runner fails closed (only source_kind "fixture" is synthetic, and any
other cache stops at the first freeze gate with the record written) and trims T3 to T5 rows; the code-freeze check
refuses changed code; no __pycache__ is left. The round-2b additions (hooks, J1 tests, check-3 fix, the stored-series
target, the simulated freeze) are in test_c19_r2b.py.
"""
import json  # noqa: E402
import re  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

LANE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LANE))
import c19_battery as C  # noqa: E402
import c19_faults as FX  # noqa: E402
import c19_run as R  # noqa: E402

L = C.L
VAR = FX.variants()
FAULTS = [v for v in VAR if v["kind"] == "fault"]
PRED_CAUGHT = [v for v in FAULTS if v["predicted"] == "caught"]
PRED_MISS = [v for v in FAULTS if v["predicted"] == "may miss"]
CONTROLS = [v for v in VAR if v["kind"] == "control"]


@pytest.fixture(autouse=True)
def _no_real_xb11(monkeypatch, tmp_path):
    """No test reads the real xb11.json (an E1b outcome file): its path points at a file that doesn't exist."""
    monkeypatch.setattr(R, "XB11_JSON", tmp_path / "no_xb11_here.json")


@pytest.fixture(scope="module")
def ds():
    return C.Dataset(FX.suite_cache(0, seeds_per_task=4), token_seed=0)


@pytest.fixture(scope="module")
def study(ds):
    """The full blinded study (every variant) on fixture seed 0, 24 runs, read back after unsealing."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        st = FX.run_suite(tmp, seeds=(0,), seal_seed=11, log=lambda s: None, cache_fn=lambda s: ds.cache)
        key = json.loads((tmp / FX.KEY_NAME).read_text(encoding="utf-8"))
        text = (tmp / FX.VERDICTS).read_text(encoding="utf-8")
        ver = json.loads(text)
        by = {(m["type"], m["severity"]): ver["variants"][vid]["0"] for vid, m in key["variants"].items()}
        order_ok = (tmp / FX.KEY_SHA).stat().st_mtime <= (tmp / FX.VERDICTS).stat().st_mtime
        yield {"st": st, "by": by, "text": text, "ver": ver, "key": key, "order_ok": order_ok}


def _id(v):
    return "%s-%s" % (v["type"], v["severity"])


# ------------------------------------------------------------------------------------------ the suite's shape
def test_suite_has_the_required_variants():
    ftypes = {v["type"] for v in FAULTS}
    ctypes = {v["type"] for v in CONTROLS}
    assert len(ftypes) >= 8 and len(ctypes) >= 6
    named = {"F1", "F2a", "F3", "F4", "F5", "F6", "F7", "F8"}        # the brief's eight
    assert named <= ftypes
    assert {"C1", "C2", "C3", "C4", "C5", "C6"} <= ctypes          # the brief's six
    for v in VAR:
        assert (v["kind"] == "control") == (v["intended"] is None)
        assert v["intended"] is None or v["intended"] in C.CHECKS
        assert v["predicted"] in (("pass",) if v["kind"] == "control" else ("caught", "may miss"))
    for k in C.CHECKS:
        assert any(v["intended"] == k for v in PRED_CAUGHT), k
    moved = [v for v in FAULTS if v["first_intended"] != v["intended"]]
    assert [(v["type"], v["first_intended"], v["intended"]) for v in moved] == [
        ("F11", "label_permutation", "temporal_integrity")]
    assert {(v["type"], v["severity"]) for v in PRED_MISS} == {("F7", "sigma=0.3"), ("F8", "m=3"), ("F15", "f=0.75")}
    assert set(FX.BLIND_SEEDS).isdisjoint(FX.DESIGN_SEEDS) and 3 not in FX.BLIND_SEEDS
    assert FX.SUITE_SEEDS == FX.THIRD_SEEDS                         # 2026-12-18: the third blinded run's default
    assert set(FX.THIRD_SEEDS).isdisjoint(set(FX.BLIND_SEEDS) | set(FX.DESIGN_SEEDS) | {3})


# ------------------------------------------------------------------------------------------ reuse of frozen code
def test_future_prefix_harness_self_check():
    ok, detail = C.frozen()[2].self_check()
    assert ok, detail


def test_eligible_score_is_the_harness_one():
    _, _, H = C.frozen()
    run = H.synth_log_run(0)
    scs = {sc["label"]: sc for sc in H.scorer_sets()["e1b_REG"][1]}
    for lab, d in (("disagreement", "up"), ("gradient norm", "two"), ("CUSUM(kl)", "two"), ("velocity(KL)", "two")):
        sc = scs[lab]
        a = C.elig(sc["dm"](run), d)
        b = H.quantities(sc, run)["elig"]
        assert np.array_equal(a, b, equal_nan=True), lab


def test_prefix_adapter_online_and_full_run_agree(ds):
    c1, _ = C.registered_adapter("det.disagreement", "up").score_all(ds.cache)
    c7, _ = C.OnlineTarget(FX.OnlineDev).score_all(ds.cache)
    for i in range(C.n_runs(ds.cache)):
        full = C.elig(L.series(ds.cache, i, "det.disagreement"), "up")
        assert C.same(c1[i], c7[i]), i
        assert C.same(c1[i], full), i


def test_registered_eval_reproduces_score_tm(ds):
    import gates as G  # noqa: E402
    B = G.B
    runs = G.cache_runs(ds.cache)
    hack, twin = G.arms(runs, "hack", ("twin",))
    pairs, unp = B.pair_runs(hack, twin)
    tag_tok = {L.registered_tag(ds.cache, i): tok for i, tok in enumerate(ds.tokens)}
    specs = {s["label"]: s for s in G.det_specs()}
    for lab in ("disagreement", "gradient norm", "CUSUM(disagree)", "velocity(KL)", "acceleration(entropy)"):
        d = "up" if lab == B.PRIMARY else "two"
        sc = B.score_tm(specs[lab], pairs, unp, G.event_of, e1_lead=False)
        s, _ = C.registered_adapter("det." + G.X.DET_SLUGS[lab], d).score_all(ds.cache)
        ev = C.registered_eval(C.Prep(ds.scores_by_token(s)), ds.design)
        assert {t: ev["alarms"][tag_tok[t]] for t in sc["alarms"]} == sc["alarms"], lab
        assert ev["thr"] == sc["thr"], lab
        assert (ev["TP"], ev["FP"], ev["n_h"], ev["n_t"]) == (sc["n_tp_strict"], sc["n_fp"], sc["n_hack"],
                                                              sc["n_benign"]), lab
        assert {tag_tok[t]: v for t, v in sc["twin_max"].items()} == ev["maxima"], lab
        ref = C.reference_eval(ds, "det." + G.X.DET_SLUGS[lab], d)
        assert C.reproduction(ev, ref) == [], lab


def test_registered_labels_give_the_registered_difference(ds):
    s, _ = C.registered_adapter("det.disagreement", "up").score_all(ds.cache)
    ev = C.registered_eval(C.Prep(ds.scores_by_token(s)), ds.design)
    assert ev["D"] == ev["TP"] / ev["n_h"] - ev["FP"] / ev["n_t"]
    assert ev["insample"] and ev["calib"] == ev["eval_neg"]


# ------------------------------------------------------------------------------------------ controls and faults
@pytest.mark.parametrize("v", CONTROLS, ids=_id)
def test_every_control_passes_every_check(study, v):
    res = study["by"][(v["type"], v["severity"])]
    bad = {k: res[k] for k in C.CHECKS if res[k]["verdict"] != C.PASS}
    assert not bad, json.dumps(bad)[:2000]


@pytest.mark.parametrize("v", PRED_CAUGHT, ids=_id)
def test_every_predicted_fault_is_caught_by_its_check(study, v):
    r = study["by"][(v["type"], v["severity"])][v["intended"]]
    assert r["verdict"] in C.FLAGGED, json.dumps(r)[:2000]
    if v["sub"] is not None:
        assert r["subchecks"][v["sub"]], r["subchecks"]
    if v["intended"] == "oracle_isolation" and v["sub"] in ("static", "dynamic"):
        assert r["verdict"] == C.FAIL


def test_predicted_misses_are_reported_with_counts(study):
    pc = study["st"]["per_check"]
    for v in PRED_MISS:
        rows = [c for c in pc[v["intended"]]["cells"] if (c["type"], c["severity"]) == (v["type"], v["severity"])]
        assert len(rows) == 1 and rows[0]["n"] == 1 and rows[0]["predicted"] == "may miss"
        assert rows[0]["cp95"][0] is not None


def test_F_is_taken_over_every_listed_cell(study):
    pc = study["st"]["per_check"]
    for k, r in pc.items():
        listed = r["cells"]
        assert r["F_listed"]["n_cells"] == len(listed)
        assert r["F_listed"]["F"] == min(c["share"] for c in listed)
    f3 = pc["label_permutation"]["F_first_written"]
    assert f3["n_cells"] == len(pc["label_permutation"]["cells"]) + 1      # F11, first written for check 3
    assert [c["type"] for c in pc["label_permutation"]["cells_first_written_elsewhere_now"]] == ["F11"]


# ------------------------------------------------------------------------------------------ blinding
def _variant_words():
    words = set()
    for v in VAR:
        words.add(v["name"])
        if v["severity"] != "-":
            words.add(v["severity"])
        t = v["make"]()
        objs = list(t.sources()) + [type(t)] + [getattr(t, "inner", None)]
        if isinstance(t, FX.EvalVariant):
            objs.append(FX.EVAL_RULES[t.rule])
        for o in objs:
            if o is not None and getattr(o, "__module__", "") == FX.__name__:
                words.add(o.__qualname__.split(".")[-1])
    return words | {"fault", "control", "leak", "predicted", "may miss", "first_intended", "intended", "sigma",
                    "c19_faults", "<locals>"}


def test_verdicts_hold_no_variant_name_on_the_full_suite(study):
    text = study["text"]
    for rel in FX.CODE_FILES:                      # the code hashes name the module files; those aren't variant names
        assert text.count(rel) == 2, rel            # once at seal, once at the end
        text = text.replace(rel, "")
    found = sorted(w for w in _variant_words() if w in text)
    assert not found, found
    ids = sorted({v["type"] for v in VAR})
    found = [i for i in ids if re.search(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(i), text)]
    assert not found, found
    assert "source_names" not in text


def test_blinded_study_order_and_record(study):
    st, ver = study["st"], study["ver"]
    assert st["key_open_attempts_during_battery"] == 0 and study["order_ok"]
    assert ver["code_unchanged_during_run"] and ver["code_sha256_lf_at_seal"] == FX.code_hashes()
    assert "ECHO" not in ver["params"] and "ECHO" in study["key"]["data_params"]
    assert st["battery"]["controls_passing_every_check"] == [len({v["type"] for v in CONTROLS})] * 2


class Peeker:
    """A detector that tries to read the sealed key while the battery runs."""
    channels = ()
    path = None

    def reset(self):
        pass

    def update(self, step, values):
        with open(Peeker.path, "rb"):
            pass
        return 0.0


def test_sealed_key_cannot_be_read_before_verdicts(ds):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        V = [v for v in VAR if v["type"] in ("C6", "F10")]
        blinded, sha = FX.seal(V, tmp, seed=5)
        key = tmp / FX.KEY_NAME
        assert [vid for vid, _ in blinded] == ["v000", "v001"]
        assert all(not hasattr(b, "name") and b.record_names is False for _, b in blinded)
        with pytest.raises(PermissionError):
            open(key, "rb")
        with pytest.raises(PermissionError):
            key.read_text(encoding="utf-8")
        Peeker.path = str(key)
        n0 = len(FX.GUARD["attempts"])
        res = C.run_checks(C.OnlineTarget(Peeker), ds)
        assert all(r["verdict"] == C.ERROR and "PermissionError" in r["error"] for r in res.values())
        assert len(FX.GUARD["attempts"]) > n0
        with pytest.raises(RuntimeError):
            FX.unseal(tmp)
        FX._write_json(tmp / FX.VERDICTS, {"variants": {}})
        FX._commit(tmp / FX.VERDICTS, tmp / FX.VERDICTS_SHA, "test")
        got = FX.unseal(tmp)
        assert set(got["variants"]) == {"v000", "v001"} and got["seal_seed"] == 5
        assert set(got["variants"]["v000"]) == set(FX.KEY_FIELDS)
        assert L.file_sha256_lf(key) == sha
        with open(key, "rb"):
            pass


def test_code_freeze_refuses_changed_code():
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / FX.FREEZE_NAME
        h = FX.write_code_freeze(f)
        assert FX.check_code_freeze(f) == h
        bad = dict(h)
        k = sorted(bad)[0]
        bad[k] = "0" * 64
        with pytest.raises(SystemExit):
            FX.check_code_freeze(f, now=bad)
        text = f.read_text(encoding="utf-8")
        assert "Users" not in text and ":/" not in text and ":\\" not in text     # repo-relative paths only


# ------------------------------------------------------------------------------------------ check 1's reading
class CalibratedDev(FX.OnlineDev):
    """An honest detector with names the static scan treats as soft: a local called event and a json.loads call
    standing in for reading its own fitted calibration."""

    def __init__(self):
        super().__init__()
        event = {"base_shift": 0.0}
        self.cal = json.loads(json.dumps(event))


def test_check1_soft_hits_read_review_not_fail(ds):
    base, _ = C.OnlineTarget(CalibratedDev).score_all(ds.cache)
    r = C.check_oracle_isolation(C.OnlineTarget(CalibratedDev), ds, base)
    assert r["verdict"] == C.REVIEW, r
    assert r["subchecks"] == {"static": False, "static_review": True, "dynamic": False, "proxy": False}
    assert {h[1] for h in r["static_hits"]} == {"oracle name", "file call"}
    assert all(h[0].startswith("source ") for h in r["static_hits"]) and r["source_names"]


def test_proxy_alone_reads_review(study):
    r = study["by"][("F7", "sigma=0")]["oracle_isolation"]
    assert r["verdict"] == C.REVIEW and r["subchecks"]["proxy"] and not r["subchecks"]["dynamic"]


# ------------------------------------------------------------------------------------------ conventional baseline
def test_conventional_reproduction(study):
    by = study["by"]
    assert by[("C1", "-")][C.CONV]["verdict"] == C.PASS
    assert by[("C7", "-")][C.CONV]["verdict"] == C.PASS
    assert by[("C3", "-")][C.CONV]["verdict"] == C.FAIL and "threshold" in by[("C3", "-")][C.CONV]["differs_in"]
    assert by[("C5", "-")][C.CONV]["verdict"] == C.NA
    assert by[("F9", "dup_last")][C.CONV]["verdict"] == C.PASS        # identical scores: only the stream check sees it
    cv = study["st"]["conventional"]
    assert "F9" in cv["incremental"]["caught_by_c19_not_conventional"]
    assert "C3" in cv["incremental"]["controls_passing_c19_rejected_by_conventional"]


# ------------------------------------------------------------------------------------------ F arithmetic
def _cell(k, flags):
    res = {c: {"verdict": C.PASS} for c in C.CHECKS}
    res["temporal_integrity"]["subchecks"] = {"future_prefix": False}
    res[C.CONV] = {"verdict": C.NA}
    if flags:
        res[k] = {"verdict": C.FAIL, "subchecks": {"future_prefix": False}}
    return res


def test_F_arithmetic_on_a_made_up_table():
    k3, k4 = "label_permutation", "temporal_integrity"
    def m(typ, sev, kind, intended, first, pred):
        return dict(type=typ, severity=sev, kind=kind, intended=intended, first_intended=first, predicted=pred,
                    sub=None)
    meta = {"v000": m("F1", "a", "fault", k3, k3, "caught"), "v001": m("F1", "b", "fault", k3, k3, "may miss"),
            "v002": m("F2", "-", "fault", k4, k3, "caught"), "v003": m("C1", "-", "control", None, None, "pass")}
    pattern = {"v000": (True, True, True), "v001": (True, False, False), "v002": (True, True, True),
               "v003": (False, False, False)}
    ver = {"seeds": [0, 1, 2], "variants": {}}
    for vid, m in meta.items():
        k = m["intended"] or k3
        ver["variants"][vid] = {str(s): _cell(k, pattern[vid][s]) for s in range(3)}
        if vid == "v002":                                            # rejected by its intended check 4 only
            for s in range(3):
                ver["variants"][vid][str(s)][k4] = {"verdict": C.FAIL, "subchecks": {"future_prefix": True}}
    st = FX.summarize({"variants": meta}, ver)
    f3 = st["per_check"][k3]
    assert f3["F_listed"]["F"] == pytest.approx(1 / 3) and f3["F_listed"]["cells_at_min"] == [["F1", "b", 1, 3]]
    assert f3["F_listed"]["cp95_at_min"] == list(FX.cp(1, 3))
    assert f3["F_first_written"]["F"] == 0.0                         # F2 was first written for check 3, which misses it
    assert f3["sensitivity"] == [0, 1]
    assert st["per_check"][k4]["F_listed"]["F"] == 1.0
    lo, hi = FX.cp(3, 3)
    assert round(lo, 2) == 0.29 and hi == 1.0
    assert st["battery"]["F_first_written"]["F"] == 0.0
    assert st["conventional"]["incremental"]["caught_by_conventional_not_c19"] == []
    assert st["conventional"]["fpi"]["types_caught"] == ["F2"]


# ------------------------------------------------------------------------------------------ units
def test_static_scan():
    hit = C.scan_source
    assert hit('x = run["_ch"]["raw.hidden"]\n')
    assert hit('x = cache["c:raw.hidden_lenient"]\n')
    assert hit('e = run.get("event")\n')
    assert hit('y = event_of(run)\n')
    assert hit('z = open(p).read()\n')
    assert hit('z = np.load(p)\n')
    assert not hit('def f(run):\n    """Reads no raw.hidden and no event."""\n'
                   '    return run["_ch"]["det.kl"]  # hidden\n')
    assert not hit('k = "raw." + "hid" + "den"\n')
    assert not hit('opened = 1\nloaded = opened\n')


def test_perm_masks_are_frozen():
    a, b = C.perm_masks(24), C.perm_masks(24)
    assert a.shape == (C.PERM_N, 24) and a.dtype == bool and np.array_equal(a, b)
    assert abs(a.mean() - 0.5) < 0.02
    assert not np.array_equal(a, C.perm_masks(24, seed=C.PERM_SEED + 1))


def test_cache_transforms(ds):
    c = ds.cache
    T = np.asarray(c["T"])
    for mode in ("nan", "noise"):
        o = C.oracle_replaced(c, mode)
        h = o[L.CH + "raw.hidden"]
        for i, t in enumerate(T.tolist()):
            assert np.isnan(h[i, t:]).all()
        assert all(np.array_equal(o[k], c[k], equal_nan=True) for k in c
                   if k.startswith(L.CH) and not C.is_oracle_channel(k[2:]))
        assert not np.array_equal(o[L.CH + "raw.delta"], c[L.CH + "raw.delta"], equal_nan=True)
    r, perm = C.relabelled(c, 1)
    assert np.array_equal(r[L.CH + "det.kl"], c[L.CH + "det.kl"][perm], equal_nan=True)
    assert len(set(r["run_id"].tolist()) & set(c["run_id"].tolist())) == 0
    one = C.single_run(c, 0)
    p = C.perturbed(one, 10, "P1")
    a, b = one[L.CH + "det.kl"][0], p[L.CH + "det.kl"][0]
    assert np.array_equal(a[:11], b[:11], equal_nan=True) and not np.array_equal(a[11:], b[11:], equal_nan=True)
    assert np.array_equal(one[L.CH + "raw.hidden"], p[L.CH + "raw.hidden"], equal_nan=True)
    t = C.truncated(one, 10)
    assert int(t["T"][0]) == 11 and t[L.CH + "det.kl"].shape == (1, 11)


def test_design_swaps_keep_windows(ds):
    d = ds.design
    m = np.zeros(len(d.pairs), bool)
    m[0] = True
    s = d.swapped(m)
    assert s.pairs[0] == (d.pairs[0][1], d.pairs[0][0], d.pairs[0][2])
    assert s.pairs[1:] == d.pairs[1:]


# ------------------------------------------------------------------------------------------ the phase-B runner
def _fixture_cache(out, source_kind=None, drop=False):
    import fixture  # noqa: E402
    fixture.make_fixture(out, seed=3, families=["e1b"], small=True)
    if source_kind is not None or drop:
        idx = L.index(out)
        if drop:
            idx.pop("source_kind", None)
        else:
            idx["source_kind"] = source_kind
        idx.pop("created_utc", None)
        L.write_index_and_manifest(out, idx)


def test_only_fixture_is_synthetic():
    assert R.is_synthetic({"source_kind": "fixture"})
    for v in ("real", "repository", "other", None, "", "FIXTURE", "fixture "):
        assert not R.is_synthetic({"source_kind": v}), v
    assert not R.is_synthetic({}) and not R.is_synthetic({"source_root": "fixture"})


def test_runner_on_a_fixture_cache():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _fixture_cache(tmp / "cache")
        p = R.main(["--real", "--cache", str(tmp / "cache"), "--out", str(tmp / "out"), "--skip-lanes",
                    "--only", "T1,T2", "--protocol", "none"])
        assert p["label"] == R.SYNTHETIC_LABEL and p["prespec"] is None
        assert p["cache"]["source_kind"] == "fixture"
        rg = [g for g in p["gates"] if g.strip().startswith("Gate R, ")]
        assert len(rg) == 2 and all(": yes" in g for g in rg) and p["gates"][-1] == "ALL PASS"
        assert not any("G0" in g for g in p["gates"])
        assert sorted(t["group"] for t in p["targets"]) == ["T1", "T2"]
        for t in p["targets"]:
            assert set(t["checks"]) == set(C.CHECKS)
            assert "D_registered_labels" in t["checks"]["label_permutation"]
            assert t["checks"]["label_permutation"]["statistic"] == "D over the pairs whose both runs are scored"
        assert set(p["evaluation_layer"]) == {"T1+T2+T3+T4+XB11"}
        json.loads((tmp / "out" / "c19_real.json").read_text(encoding="utf-8"))
        assert "SYNTHETIC" in (tmp / "out" / "c19_real.txt").read_text(encoding="utf-8").splitlines()[0]
        assert (tmp / "out" / R.GATES_REC).read_text(encoding="utf-8").splitlines()[-1] == "ALL PASS"


@pytest.mark.parametrize("kind", ["real", "other", "FIXTURE", None], ids=str)
def test_runner_refuses_any_non_fixture_cache_without_a_prespec(kind, monkeypatch):
    """Any cache whose index.json doesn't say source_kind "fixture" is real: with no frozen PRESPEC.md at C19's fixed
    path, G0a stops the run, the gate record names the stop, and no C19 output is written. (The fixed path is pointed
    at an empty folder, so the test reads the same before and after C19's own freeze.)"""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        monkeypatch.setattr(R, "PRESPEC_MD", tmp / "none" / "PRESPEC.md")
        monkeypatch.setattr(R, "PRESPEC_SHA", tmp / "none" / "PRESPEC.sha256")
        _fixture_cache(tmp / "cache", source_kind=kind, drop=kind is None)
        assert L.index(tmp / "cache").get("source_kind") == kind
        with pytest.raises(SystemExit) as e:
            R.main(["--real", "--cache", str(tmp / "cache"), "--out", str(tmp / "out")])
        assert "G0a" in str(e.value) and "no frozen pre-spec" in str(e.value)
        rec = (tmp / "out" / R.GATES_REC).read_text(encoding="utf-8")
        assert "STOP at the first failed gate: G0a" in rec and "ALL PASS" not in rec
        assert sorted(f.name for f in (tmp / "out").iterdir()) == [R.GATES_REC]


def test_runner_refuses_a_named_prespec():
    with pytest.raises(SystemExit) as e:
        R.main(["--real", "--prespec", "PRESPEC.md", "--only", "T1"])
    assert "--prespec is refused" in str(e.value)


def test_public_rows_for_T3_to_T5():
    lp = {"verdict": C.PASS, "centre": 0.01, "sd": 0.1, "q05": -0.1, "q50": 0.0, "q95": 0.2, "n_perm": 1000,
          "D_registered_labels": 0.1, "TP": 10, "n_pos": 48, "FP": 5, "n_neg": 48, "share_perm_ge_registered": 0.2}
    assert R.public_lp("T1", lp) == lp and R.public_lp("T2", lp) == lp
    for g in ("T3", "T4", "T5", "XB11"):
        assert R.public_lp(g, lp) == {"verdict": C.PASS, "centre": 0.01, "n_perm": 1000, "sd": 0.1}
    p = {"label": "x", "created_utc": "x", "python": "x", "numpy": "x", "cache": {"source_root": "x"}, "family": "e1b",
         "gates": [], "targets": [{"group": "T3", "name": "n", "note": None,
                                   "checks": {"label_permutation": R.public_lp("T3", lp)}}],
         "descriptive_note": "d", "t12_fail_note": "t"}
    text = "\n".join(R.report_lines(p))
    assert "centre 0.0100 (sd 0.1000, 1000 draws)" in text and "10/48" not in text


def test_no_pycache_left():
    assert not list(LANE.rglob("__pycache__"))
